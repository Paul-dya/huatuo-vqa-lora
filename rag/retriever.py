"""Lightweight clinical guideline chunker & TF-IDF retriever (zero external API required)."""

import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List


_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def chunk_markdown(text: str, max_chars: int = 450, overlap: int = 60) -> List[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: List[str] = []
    cur = ""
    for p in paragraphs:
        if cur and len(cur) + len(p) + 2 > max_chars:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n\n" + p if overlap > 0 else p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


class GuidelineRetriever:
    """In-memory TF-IDF cosine retriever over markdown clinical guidelines."""

    def __init__(self, docs_dir: Path):
        self.docs_dir = Path(docs_dir)
        self.chunks: List[Dict] = []
        self.idf: Dict[str, float] = {}
        self.doc_vecs: List[Dict[str, float]] = []
        self._build_index()

    def _build_index(self) -> None:
        self.chunks.clear()
        df: Counter = Counter()
        tokenized_chunks: List[List[str]] = []

        for path in sorted(self.docs_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            title = text.splitlines()[0].lstrip("# ").strip() if text else path.stem
            for idx, chunk in enumerate(chunk_markdown(text)):
                tokens = _tokenize(chunk)
                if not tokens:
                    continue
                self.chunks.append({
                    "source": path.name,
                    "title": title,
                    "chunk_id": idx,
                    "text": chunk,
                })
                tokenized_chunks.append(tokens)
                for tok in set(tokens):
                    df[tok] += 1

        n_docs = max(len(tokenized_chunks), 1)
        self.idf = {tok: math.log((n_docs + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}
        self.doc_vecs = [self._tfidf(toks) for toks in tokenized_chunks]

    def _tfidf(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        total = max(len(tokens), 1)
        vec = {tok: (cnt / total) * self.idf.get(tok, 1.0) for tok, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {tok: v / norm for tok, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        q_vec = self._tfidf(_tokenize(query))
        scored = []
        for chunk, d_vec in zip(self.chunks, self.doc_vecs):
            score = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            if score > 0:
                scored.append({**chunk, "score": round(float(score), 4)})
        scored.sort(key=lambda x: -x["score"])
        return scored[:top_k]
