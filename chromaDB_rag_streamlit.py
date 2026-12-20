"""
정보처리기사 수험 도우미 RAG - Streamlit 앱
  (1) 💬 질문하기 : ChromaDB 검색 + LLM 답변 (chromaDB_RAG.py 기능)
  (2) 🛠 DB 구축  : JSONL -> 라인 단위 chunk -> ChromaDB 생성 (chromaDB_build.py 기능)

실행:
  pip install streamlit chromadb transformers torch openai python-dotenv
  streamlit run streamlit_app.py
"""
import json
import os
import tempfile
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="정보처리기사 수험 도우미", page_icon="📝", layout="wide")

# Streamlit Cloud(또는 로컬 .streamlit/secrets.toml)의 secrets 를 환경변수로 넘겨준다.
# OpenAI 클라이언트는 OPENAI_API_KEY / OPENAI_BASE_URL 환경변수를 읽는다.
try:
    for _k in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        if _k in st.secrets and not os.environ.get(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass  # secrets.toml 이 없으면 .env 사용

# =========================
# 0) 기본 설정 (기존 두 파일과 동일)
# =========================
DEFAULT_DB = "./mychroma"
COLLECTION_NAME = "InfoProcessing-Exam"
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
MAX_LENGTH = 512
EMBED_BATCH = 32
TEXT_KEYS = ("text", "content", "body", "page_content", "chunk", "조문내용", "내용", "본문")

DEFAULT_LLM_MODEL = "gpt-5.5"
DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://factchat-cloud.mindlogic.ai/v1/gateway")
DEFAULT_SYSTEM_PROMPT = (
    "당신은 정보처리기사 시험 수험 도우미입니다. "
    "질문과 관련되어 제공된 Context 내용을 근거로 수험생이 이해하기 쉽게 답변해 주세요. "
    "암기법이나 핵심 키워드가 있으면 함께 알려 주고, "
    "Context에 없는 내용은 추측하지 말고 자료에 없다고 답해 주세요."
)


# =========================
# 1) 임베딩 (build 코드의 Embedder 그대로 - 질의/저장 모두 같은 방식)
# =========================
class Embedder:
    """ko-sroberta-multitask + attention_mask 기반 mean pooling.
    질의 1개를 넣으면 패딩이 없으므로 기존 RAG 코드의 embed_text() 와 같은 벡터가 나온다."""

    def __init__(self, model_name: str = EMBED_MODEL_NAME, max_length: int = MAX_LENGTH):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def count_truncated(self, texts: list[str]) -> int:
        ids = self.tokenizer(texts, truncation=False, add_special_tokens=True)["input_ids"]
        return sum(1 for x in ids if len(x) > self.max_length)

    def embed(self, texts: list[str]) -> list[list[float]]:
        torch = self.torch
        with torch.no_grad():
            tok = self.tokenizer(texts, return_tensors="pt", truncation=True,
                                 padding=True, max_length=self.max_length)
            hidden = self.model(**tok).last_hidden_state
            mask = tok["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return vec.tolist()


# =========================
# 2) 캐시되는 리소스 (모델/DB/LLM 클라이언트는 한 번만 로드)
# =========================
@st.cache_resource(show_spinner="임베딩 모델 로딩 중... (처음 한 번만)")
def get_embedder() -> Embedder:
    return Embedder()


@st.cache_resource(show_spinner=False)
def get_chroma_client(db_path: str):
    import chromadb
    Path(db_path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=db_path)


@st.cache_resource(show_spinner=False)
def get_llm_client(base_url: str):
    from openai import OpenAI
    # API 키는 .env 의 OPENAI_API_KEY 를 사용
    return OpenAI(base_url=base_url or None)


def get_collection(db_path: str, name: str):
    """컬렉션이 없으면 None"""
    try:
        return get_chroma_client(db_path).get_collection(name=name)
    except Exception:
        return None


# =========================
# 3) JSONL -> chunk (build 코드와 동일 로직)
# =========================
def read_lines(path: Path):
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").splitlines()


def to_metadata(record: dict, skip_key):
    meta = {}
    for k, v in record.items():
        if k == skip_key or v is None:
            continue
        meta[k] = v if isinstance(v, (str, int, float, bool)) else json.dumps(v, ensure_ascii=False)
    return meta


def extract_text(record, text_key):
    if isinstance(record, dict):
        for k in ((text_key,) if text_key else TEXT_KEYS):
            v = record.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip(), k
        return json.dumps(record, ensure_ascii=False), None
    if isinstance(record, str):
        return record.strip(), None
    return json.dumps(record, ensure_ascii=False), None


def load_chunks(folder: Path, recursive: bool, text_key):
    files = sorted(folder.glob("**/*.jsonl" if recursive else "*.jsonl"))
    chunks, warnings, file_stats = [], [], []
    bad, empty, used_keys = 0, 0, set()

    for fp in files:
        rel = str(fp.relative_to(folder)).replace("\\", "/")
        n_before = len(chunks)
        for lineno, line in enumerate(read_lines(fp), start=1):
            line = line.strip()
            if not line:
                empty += 1
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                warnings.append(f"JSON 오류 건너뜀: {rel}:{lineno}")
                continue
            text, used = extract_text(record, text_key)
            if not text:
                empty += 1
                continue
            used_keys.add(used)
            meta = to_metadata(record, used) if isinstance(record, dict) else {}
            if isinstance(record, dict) and "id" in record:
                meta["record_id"] = str(record["id"])
                meta.pop("id", None)
            meta["source_file"] = rel
            meta["line_no"] = lineno
            chunks.append((f"{rel}:{lineno:06d}", text, meta))
        file_stats.append({"파일": rel, "chunk 수": len(chunks) - n_before})

    return files, chunks, bad, empty, used_keys, warnings, file_stats


def build_db(folder: Path, db_path: str, collection_name: str, text_key, recursive: bool, append: bool):
    """화면에 진행 상황을 표시하면서 DB 생성"""
    with st.status("ChromaDB 구축 중...", expanded=True) as status:
        st.write(f"**[1/3] JSONL 읽는 중:** `{folder}`")
        files, chunks, bad, empty, used_keys, warnings, file_stats = load_chunks(folder, recursive, text_key)
        if not files:
            status.update(label=".jsonl 파일이 없습니다.", state="error")
            return
        if not chunks:
            status.update(label="읽은 chunk 가 없습니다.", state="error")
            return
        st.dataframe(file_stats, use_container_width=True, hide_index=True)
        st.write(f"파일 {len(files)}개, chunk {len(chunks):,}개 (JSON 오류 {bad}줄, 빈 줄/빈 본문 {empty}줄)")
        st.write(f"본문으로 사용한 키: {sorted(k or '(JSON 전체)' for k in used_keys)}")
        for w in warnings[:20]:
            st.warning(w)
        if len(warnings) > 20:
            st.warning(f"... 외 {len(warnings) - 20}건")

        st.write("**[2/3] 임베딩 모델 준비**")
        embedder = get_embedder()
        n_trunc = embedder.count_truncated([c[1] for c in chunks])
        if n_trunc:
            st.warning(f"{n_trunc:,}개 chunk 가 {MAX_LENGTH} 토큰을 넘어 뒤쪽이 잘려 임베딩됩니다 "
                       f"(원문은 documents 에 전체 저장).")

        st.write(f"**[3/3] ChromaDB 저장:** `{db_path}`")
        client = get_chroma_client(db_path)
        if not append:
            try:
                client.delete_collection(collection_name)
                st.write(f"기존 컬렉션 '{collection_name}' 삭제 후 새로 생성")
            except Exception:
                pass
        collection = client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

        bar = st.progress(0.0, text="임베딩/저장 중...")
        t0, total = time.time(), len(chunks)
        for i in range(0, total, EMBED_BATCH):
            batch = chunks[i:i + EMBED_BATCH]
            docs = [b[1] for b in batch]
            collection.upsert(ids=[b[0] for b in batch], documents=docs,
                              metadatas=[b[2] for b in batch], embeddings=embedder.embed(docs))
            done = min(i + EMBED_BATCH, total)
            bar.progress(done / total, text=f"{done:,}/{total:,}  경과 {time.time() - t0:.0f}s")

        status.update(label=f"완료: '{collection_name}' = {collection.count():,}개 문서",
                      state="complete", expanded=False)
    st.success(f"컬렉션 '{collection_name}' 에 {collection.count():,}개 문서가 저장되었습니다.")


# =========================
# 4) RAG (chromaDB_RAG.py 와 동일 흐름)
# =========================
def retrieve(collection, question: str, k: int) -> list[dict]:
    result = collection.query(
        query_embeddings=get_embedder().embed([question]),
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"id": i, "content": t, "metadata": m, "distance": d}
        for i, t, m, d in zip(result["ids"][0], result["documents"][0],
                              result["metadatas"][0], result["distances"][0])
    ]


def rag_answer(collection, question: str, cfg: dict):
    docs = retrieve(collection, question, cfg["top_k"])
    context = "\n".join(d["content"] for d in docs)
    messages = [
        {"role": "system", "content": cfg["system_prompt"]},
        {"role": "user", "content": f"Question: {question}\nContext:\n{context}\nAnswer:"},
    ]
    response = get_llm_client(cfg["base_url"]).chat.completions.create(
        model=cfg["llm_model"], messages=messages, temperature=cfg["temperature"],
    )
    u = response.usage
    usage = {"input": u.prompt_tokens, "output": u.completion_tokens, "total": u.total_tokens} if u else None
    return response.choices[0].message.content, docs, usage


def show_sources(docs: list[dict]):
    with st.expander(f"📄 검색된 문서 {len(docs)}개"):
        for n, d in enumerate(docs, 1):
            sim = 1 - d["distance"]  # cosine 거리 -> 유사도
            st.markdown(f"**{n}. `{d['id']}`** · distance `{d['distance']:.4f}` (유사도 ≈ {sim:.3f})")
            st.write(d["content"])
            if d["metadata"]:
                st.json(d["metadata"], expanded=False)
            st.divider()


# =========================
# 5) 사이드바
# =========================
with st.sidebar:
    st.title("📝 정보처리기사 수험 도우미")
    page = st.radio("메뉴", ["💬 질문하기", "🛠 DB 구축"], label_visibility="collapsed")

    st.subheader("DB 설정")
    db_path = st.text_input("ChromaDB 경로", DEFAULT_DB)
    collection_name = st.text_input("컬렉션 이름", COLLECTION_NAME)
    col = get_collection(db_path, collection_name)
    if col is not None:
        st.success(f"문서 {col.count():,}개")
    else:
        st.warning("컬렉션이 없습니다. 'DB 구축'에서 먼저 만들어 주세요.")

    st.subheader("LLM 설정")
    llm_model = st.text_input("모델", DEFAULT_LLM_MODEL)
    base_url = st.text_input("Base URL", DEFAULT_BASE_URL)
    top_k = st.slider("검색 문서 수 (TOP_K)", 1, 10, 3)
    temperature = st.slider("temperature", 0.0, 1.0, 0.0, 0.1)
    system_prompt = st.text_area("시스템 프롬프트", DEFAULT_SYSTEM_PROMPT, height=120)
    if not os.environ.get("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY 가 없습니다. (.env 또는 secrets.toml 확인)")

cfg = dict(llm_model=llm_model, base_url=base_url, top_k=top_k,
           temperature=temperature, system_prompt=system_prompt)


# =========================
# 6) 페이지: 질문하기
# =========================
if page == "💬 질문하기":
    st.header("💬 정보처리기사 질문하기")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if st.button("대화 지우기", disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("docs"):
                show_sources(m["docs"])
            if m.get("usage"):
                st.caption(f"tokens: in {m['usage']['input']} / out {m['usage']['output']} "
                           f"/ total {m['usage']['total']}")

    if q := st.chat_input("예) 결합도 순서 알려줘 / 2NF와 3NF 차이는?", disabled=col is None):
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)

        with st.chat_message("assistant"):
            try:
                with st.spinner("검색하고 답변 생성 중..."):
                    answer, docs, usage = rag_answer(col, q, cfg)
                st.markdown(answer)
                show_sources(docs)
                if usage:
                    st.caption(f"tokens: in {usage['input']} / out {usage['output']} / total {usage['total']}")
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "docs": docs, "usage": usage})
            except Exception as e:
                st.error(f"오류: {e}")


# =========================
# 7) 페이지: DB 구축
# =========================
else:
    st.header("🛠 JSONL → ChromaDB 구축")
    st.caption("JSONL 한 줄 = chunk 1개. 임베딩은 jhgan/ko-sroberta-multitask (max_length 512, mean pooling).")

    source = st.radio("JSONL 가져오기", ["폴더 경로 입력", "파일 업로드"], horizontal=True)
    folder_input, uploads = None, None
    if source == "폴더 경로 입력":
        folder_input = st.text_input("JSONL 폴더 경로", "./data", help="예) ./data")
        recursive = st.checkbox("하위 폴더까지 읽기", value=True)
    else:
        uploads = st.file_uploader("JSONL 파일 (여러 개 가능)", type=["jsonl"], accept_multiple_files=True)
        recursive = False

    c1, c2 = st.columns(2)
    text_key = c1.text_input("본문 키 (비우면 자동 탐색)", "",
                             help=f"자동 탐색 순서: {', '.join(TEXT_KEYS)}").strip() or None
    append = c2.checkbox("기존 컬렉션 유지 (append/upsert)", value=False,
                         help="체크 해제 시 기존 컬렉션을 삭제하고 새로 만듭니다.")
    if not append and col is not None:
        st.warning(f"실행하면 기존 컬렉션 '{collection_name}' ({col.count():,}개 문서)이 삭제됩니다.")

    if st.button("🚀 DB 구축 시작", type="primary"):
        if source == "폴더 경로 입력":
            folder = Path(folder_input).expanduser()
            if not folder.is_dir():
                st.error(f"폴더가 없습니다: {folder}")
            else:
                build_db(folder, db_path, collection_name, text_key, recursive, append)
        elif not uploads:
            st.error("JSONL 파일을 업로드해 주세요.")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                for f in uploads:
                    (Path(tmp) / f.name).write_bytes(f.getvalue())
                build_db(Path(tmp), db_path, collection_name, text_key, False, append)
