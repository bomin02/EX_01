"""
정보처리기사 마크다운 문서 → 청크(JSON/JSONL) 변환 스크립트

사용법:
    python chunk_docs.py                       # docs/*.md 전부 처리
    python chunk_docs.py --input docs --out data/chunks.jsonl --max-chars 400

청킹 전략 (헤딩 기반 + 길이 제한):
  1) '#  과목', '## 단원', '### 개념' 헤딩으로 문서를 의미 단위로 자른다.
     → 개념 하나(### 섹션)가 기본 청크 1개
  2) 섹션이 max_chars보다 길면 문장 단위로 다시 나누고, 앞 청크의 마지막 문장을
     겹쳐(overlap) 넣어 문맥이 끊기지 않게 한다.
  3) 각 청크 본문 앞에 "[과목 > 단원 > 개념]" 경로를 붙인다.
     → 질문에 '스택'만 나와도 '2과목 자료구조' 맥락이 임베딩에 같이 담겨 검색 정확도가 올라간다.
"""
import argparse
import json
import re
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")
SENT_SPLIT_RE = re.compile(r"(?<=[.?!다])\s+")  # 한국어 '~다.' 포함 문장 경계


def parse_sections(md_text: str):
    """마크다운을 (과목, 단원, 개념, 본문) 섹션 리스트로 파싱"""
    h1 = h2 = h3 = ""
    buf, sections = [], []

    def flush():
        body = " ".join(line.strip() for line in buf if line.strip())
        if body:
            sections.append({"subject": h1, "chapter": h2, "title": h3, "body": body})
        buf.clear()

    for line in md_text.splitlines():
        m = HEADING_RE.match(line)
        if m:
            flush()
            level, text = len(m.group(1)), m.group(2).strip()
            if level == 1:
                h1, h2, h3 = text, "", ""
            elif level == 2:
                h2, h3 = text, ""
            else:
                h3 = text
        else:
            buf.append(line)
    flush()
    return sections


def split_long(body: str, max_chars: int, overlap_sents: int = 1):
    """긴 본문을 문장 단위로 max_chars 이하로 분할 (문장 overlap 적용)"""
    if len(body) <= max_chars:
        return [body]
    sents = [s for s in SENT_SPLIT_RE.split(body) if s]
    pieces, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s])) > max_chars:
            pieces.append(" ".join(cur))
            cur = cur[-overlap_sents:] if overlap_sents else []
        cur.append(s)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def build_chunks(md_path: Path, max_chars: int):
    sections = parse_sections(md_path.read_text(encoding="utf-8"))
    chunks = []
    for sec in sections:
        path = " > ".join(p for p in (sec["subject"], sec["chapter"], sec["title"]) if p)
        for i, piece in enumerate(split_long(sec["body"], max_chars)):
            chunks.append({
                "id": f"{md_path.stem}-{len(chunks):04d}",
                "text": f"[{path}]\n{piece}",   # 임베딩·검색 대상 본문 (TEXT_KEYS의 'text')
                "subject": sec["subject"],
                "chapter": sec["chapter"],
                "title": sec["title"],
                "part": i,
                "source": md_path.name,
            })
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="docs", help="마크다운 파일 또는 폴더")
    ap.add_argument("--out", default="data/chunks.jsonl")
    ap.add_argument("--max-chars", type=int, default=400,
                    help="청크 최대 글자 수 (ko-sroberta MAX_LENGTH 512 토큰 안에 들어가도록)")
    args = ap.parse_args()

    src = Path(args.input)
    files = sorted(src.glob("*.md")) if src.is_dir() else [src]
    all_chunks = []
    for f in files:
        all_chunks.extend(build_chunks(f, args.max_chars))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fp:
        for c in all_chunks:
            fp.write(json.dumps(c, ensure_ascii=False) + "\n")
    # JSON 배열 버전도 함께 저장 (빌드 스크립트가 .json을 읽는 경우 대비)
    out.with_suffix(".json").write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    lens = [len(c["text"]) for c in all_chunks]
    print(f"파일 {len(files)}개 → 청크 {len(all_chunks)}개 저장: {out}, {out.with_suffix('.json')}")
    print(f"청크 길이: 평균 {sum(lens)//len(lens)}자 / 최대 {max(lens)}자 / 최소 {min(lens)}자")


if __name__ == "__main__":
    main()
