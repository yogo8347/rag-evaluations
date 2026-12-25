"""Retrievers. BM25 is built in (no dependencies); embeddings are optional (pip install 'ragcheck[embed]').
Each retriever returns the top-k chunk indices and a `signal` in [0, 1] saying how well the best chunk matches the query;
that signal is what a chatbot can use to say "I don't know"."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .docs import Chunk, words

STOP = frozenset("a an the of to in on for and or is are was were be been it its this that these those with as by at from what which who whom how why when where does did do has have had not no".split())


def tokenize(text: str) -> list[str]:
    return [t for t in words(text) if t not in STOP]


class BM25:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.len = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = (self.len.mean() if len(self.len) else 0.0) or 1.0    # documents with no words must not divide by zero
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int):
        q = tokenize(query)
        scores = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            scores[i] = sum(self.idf[t] * d[t] * (self.k1 + 1) / (d[t] + norm) for t in q if t in d)
        order = np.argsort(-scores, kind="stable")[:k]
        # signal: share of the query's rare-word weight that the best chunk actually contains (0..1, comparable across queries)
        total = sum(self.idf.get(t, math.log(1 + len(self.docs) + 0.5)) for t in set(q))
        best = self.docs[order[0]] if len(order) else {}
        covered = sum(self.idf.get(t, 0.0) for t in set(q) if t in best)
        return [int(i) for i in order], (covered / total if total > 0 else 0.0)


class Embedding:
    name = "embed"

    def __init__(self, chunks: list[Chunk], model="sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("embedding retrieval needs sentence-transformers:  pip install 'ragcheck[embed]'") from exc
        self.model = SentenceTransformer(model)
        self.vecs = self.model.encode([c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False)

    def search(self, query: str, k: int):
        sims = self.vecs @ self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        order = np.argsort(-sims, kind="stable")[:k]
        return [int(i) for i in order], float(max(0.0, sims[order[0]]))


class Hybrid:
    """Reciprocal-rank fusion of two retrievers (default BM25 + embeddings): a chunk ranks high if EITHER finds it.
    Helps when questions reuse the document's words (keywords win) or paraphrase them (embeddings win).
    signal = mean of the two retrievers' signals."""
    name = "hybrid"

    def __init__(self, a, b, k0: int = 60, depth: int = 60):
        self.a, self.b, self.k0, self.depth = a, b, k0, depth

    def search(self, query: str, k: int):
        ra, sa = self.a.search(query, self.depth)
        rb, sb = self.b.search(query, self.depth)
        score: dict[int, float] = {}
        for ranked in (ra, rb):
            for rank, i in enumerate(ranked):
                score[i] = score.get(i, 0.0) + 1.0 / (self.k0 + rank + 1)
        return sorted(score, key=lambda i: (-score[i], i))[:k], (sa + sb) / 2


class Rerank:
    """Second stage: take the first retriever's top `depth` chunks and re-order them with a cross-encoder, which reads the
    question and each chunk together (slower, but it understands paraphrases that word matching and small embeddings miss).
    signal = the cross-encoder's score for its best chunk (a raw logit; only the ordering matters for abstention)."""

    def __init__(self, first, chunks: list[Chunk], depth: int = 20, model="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("reranking needs sentence-transformers:  pip install 'ragcheck[embed]'") from exc
        self.first, self.chunks, self.depth = first, chunks, depth
        self.model = CrossEncoder(model)
        self.name = f"{first.name}+rerank"

    def search(self, query: str, k: int):
        cand, _ = self.first.search(query, max(self.depth, k))
        scores = self.model.predict([(query, self.chunks[i].text) for i in cand], show_progress_bar=False)
        order = sorted(range(len(cand)), key=lambda j: (-float(scores[j]), j))
        return [cand[j] for j in order][:k], float(scores[order[0]])


def rerank_order(candidates: list[int], scores) -> list[int]:
    """Pure helper (kept for tests): candidate ids sorted by descending score, ties by original position."""
    return [candidates[j] for j in sorted(range(len(candidates)), key=lambda j: (-float(scores[j]), j))]


def build(kind: str, chunks: list[Chunk]):
    if kind in ("bm25+rerank", "hybrid+rerank"):
        return Rerank(build(kind.split("+")[0], chunks), chunks)
    if kind == "bm25":
        return BM25(chunks)
    if kind == "embed":
        return Embedding(chunks)
    if kind == "hybrid":
        return Hybrid(BM25(chunks), Embedding(chunks))
    raise ValueError(f"unknown retriever {kind!r} (use bm25, embed or hybrid)")
