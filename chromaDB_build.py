"""
JSONL 폴더 -> 라인 단위 chunking -> ChromaDB 신규 생성

  - 폴더 안의 *.jsonl 을 모두 읽고, '한 줄(line) = 한 chunk' 로 저장합니다.
  - 임베딩: jhgan/ko-sroberta-multitask (기존 RAG 코드와 동일한 모델·max_length=512·mean pooling)
  - 컬렉션 이름: InfoProcessing-Exam  (streamlit 앱의 COLLECTION_NAME 과 동일)
  - 기본 DB 경로: D:/2026-RAG/RAG/mychroma

사용:
  python chromaDB_build.py --folder ./data
  python chromaDB_build.py --folder ./data --append     # 기존 DB 삭제 없이 upsert

설치:
  pip install chromadb transformers torch
"""
import argparse
import json
import sys
import time
from pathlib import Path

# =========================
# 설정
# =========================
# DEFAULT_DB = "D:/2026-RAG/RAG/mychroma"
DEFAULT_DB = "./mychroma"
COLLECTION_NAME = "InfoProcessing-Exam"
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
MAX_LENGTH = 512
EMBED_BATCH = 32
# --text-key 를 주지 않을 때, 아래 키를 순서대로 찾아 본문으로 사용 (없으면 JSON 전체 문자열)
TEXT_KEYS = ("text", "content", "body", "page_content", "chunk", "조문내용", "내용", "본문")


# =========================
# 1) 임베딩 (기존 코드와 동일한 모델/방식)
# =========================
class Embedder:
    """ko-sroberta-multitask + mean pooling.
    기존 질의 코드는 텍스트를 1개씩(패딩 없이) 처리했으므로, 여기서는 배치 처리하되
    attention_mask 로 패딩을 제외하고 평균을 내서 '1개씩 처리한 결과'와 동일한 벡터가 되도록 한다.
    """

    def __init__(self, model_name: str = EMBED_MODEL_NAME, max_length: int = MAX_LENGTH):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def count_truncated(self, texts: list[str]) -> int:
        """max_length 를 넘어 잘리는 텍스트 개수"""
        ids = self.tokenizer(texts, truncation=False, add_special_tokens=True)["input_ids"]
        return sum(1 for x in ids if len(x) > self.max_length)

    def embed(self, texts: list[str]) -> list[list[float]]:
        torch = self.torch
        with torch.no_grad():
            tok = self.tokenizer(texts, return_tensors="pt", truncation=True,
                                 padding=True, max_length=self.max_length)
            hidden = self.model(**tok).last_hidden_state                 # (B, T, H)
            mask = tok["attention_mask"].unsqueeze(-1).to(hidden.dtype)  # (B, T, 1)
            vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return vec.tolist()


# =========================
# 2) JSONL 읽기 -> 라인 단위 chunk
# =========================
def read_lines(path: Path):
    """파일을 줄 단위로 읽는다 (utf-8-sig -> cp949 순으로 디코딩 시도)"""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").splitlines()


def to_metadata(record: dict, skip_key: str | None) -> dict:
    """ChromaDB metadata 는 str/int/float/bool 만 허용 -> 나머지는 변환 또는 제외"""
    meta = {}
    for k, v in record.items():
        if k == skip_key or v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            meta[k] = v
        else:                                   # list / dict -> JSON 문자열
            meta[k] = json.dumps(v, ensure_ascii=False)
    return meta


def extract_text(record, text_key: str | None) -> tuple[str, str | None]:
    """(본문, 본문으로 쓴 키) 반환"""
    if isinstance(record, dict):
        keys = (text_key,) if text_key else TEXT_KEYS
        for k in keys:
            v = record.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip(), k
        return json.dumps(record, ensure_ascii=False), None
    if isinstance(record, str):
        return record.strip(), None
    return json.dumps(record, ensure_ascii=False), None


def load_chunks(folder: Path, recursive: bool, text_key: str | None):
    """폴더의 모든 jsonl -> [(id, text, metadata), ...]"""
    pattern = "**/*.jsonl" if recursive else "*.jsonl"
    files = sorted(folder.glob(pattern))
    chunks, bad_lines, empty_lines = [], 0, 0
    used_keys = set()

    for fp in files:
        rel = str(fp.relative_to(folder)).replace("\\", "/")
        n_before = len(chunks)
        for lineno, line in enumerate(read_lines(fp), start=1):
            line = line.strip()
            if not line:
                empty_lines += 1
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                print(f"  [경고] JSON 오류 건너뜀: {rel}:{lineno}")
                continue

            text, used = extract_text(record, text_key)
            if not text:
                empty_lines += 1
                continue
            used_keys.add(used)

            meta = to_metadata(record, used) if isinstance(record, dict) else {}
            # 원본 레코드의 id 는 record_id 로 보존, Chroma id 는 '파일:줄번호' 로 전역 유일하게 부여
            if isinstance(record, dict) and "id" in record:
                meta["record_id"] = str(record["id"])
                meta.pop("id", None)
            meta["source_file"] = rel
            meta["line_no"] = lineno

            chunks.append((f"{rel}:{lineno:06d}", text, meta))
        print(f"  {rel}: {len(chunks) - n_before:,} chunks")

    return files, chunks, bad_lines, empty_lines, used_keys


# =========================
# 3) ChromaDB 생성
# =========================
def build(folder: str, db_path: str, collection_name: str, text_key: str | None,
          recursive: bool, append: bool, embedder=None):
    import chromadb

    folder_p = Path(folder).expanduser()
    if not folder_p.is_dir():
        sys.exit(f"[오류] 폴더가 없습니다: {folder_p}")

    print(f"[1/3] JSONL 읽는 중: {folder_p}")
    files, chunks, bad, empty, used_keys = load_chunks(folder_p, recursive, text_key)
    if not files:
        sys.exit("[오류] .jsonl 파일이 없습니다.")
    if not chunks:
        sys.exit("[오류] 읽은 chunk 가 없습니다.")
    print(f"  -> 파일 {len(files)}개, chunk {len(chunks):,}개 "
          f"(JSON 오류 {bad}줄, 빈 줄/빈 본문 {empty}줄)")
    print(f"  -> 본문으로 사용한 키: {sorted(k or '(JSON 전체)' for k in used_keys)}")

    print("[2/3] 임베딩 모델 로딩...")
    embedder = embedder or Embedder()
    n_trunc = embedder.count_truncated([c[1] for c in chunks]) if hasattr(embedder, "count_truncated") else 0
    if n_trunc:
        print(f"  [주의] {n_trunc:,}개 chunk 가 {MAX_LENGTH} 토큰을 넘어 뒤쪽이 잘려 임베딩됩니다 "
              f"(원문은 documents 에 전체 저장).")

    print(f"[3/3] ChromaDB 저장: {db_path}")
    Path(db_path).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=db_path)

    if not append:
        try:
            client.delete_collection(collection_name)
            print(f"  기존 컬렉션 '{collection_name}' 삭제 후 새로 생성")
        except Exception:
            pass            # 없으면 무시
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},     # 문장 임베딩에는 cosine 거리 권장
    )

    t0 = time.time()
    total = len(chunks)
    for i in range(0, total, EMBED_BATCH):
        batch = chunks[i:i + EMBED_BATCH]
        ids = [b[0] for b in batch]
        docs = [b[1] for b in batch]
        metas = [b[2] for b in batch]
        collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embedder.embed(docs))
        done = min(i + EMBED_BATCH, total)
        if (done // EMBED_BATCH) % 10 == 0 or done == total:
            print(f"  {done:,}/{total:,} ({done / total:.0%})  경과 {time.time() - t0:.0f}s")

    print(f"\n완료: 컬렉션 '{collection_name}' = {collection.count():,}개 문서  ->  {db_path}")
    return collection


def main():
    ap = argparse.ArgumentParser(description="JSONL(라인 단위) -> ChromaDB 생성")
    ap.add_argument("--folder", required=True, help="JSONL 파일이 있는 폴더")
    ap.add_argument("--db", default=DEFAULT_DB, help=f"ChromaDB 경로 (기본: {DEFAULT_DB})")
    ap.add_argument("--collection", default=COLLECTION_NAME, help=f"컬렉션 이름 (기본: {COLLECTION_NAME})")
    ap.add_argument("--text-key", default=None, help="본문으로 사용할 JSON 키 (미지정 시 자동 탐색)")
    ap.add_argument("--no-recursive", action="store_true", help="하위 폴더는 읽지 않음")
    ap.add_argument("--append", action="store_true", help="기존 컬렉션을 지우지 않고 upsert")
    a = ap.parse_args()
    build(a.folder, a.db, a.collection, a.text_key, not a.no_recursive, a.append)


if __name__ == "__main__":
    main()
