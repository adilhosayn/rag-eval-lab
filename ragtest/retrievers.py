"""Lexical retrievers implemented from scratch: BM25, TF-IDF cosine, and a hybrid (reciprocal rank fusion)."""
from __future__ import annotations

import math
from collections import Counter

from .chunking import Chunk
from .text import terms


class BM25:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tfs = [Counter(terms(c.text)) for c in chunks]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(1, len(self.lens))
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = terms(query)
        scored = []
        for c, tf, ln in zip(self.chunks, self.tfs, self.lens):
            s = sum(self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * ln / self.avg))
                    for t in q if t in tf)
            if s > 0:
                scored.append((c, s))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


class TfIdf:
    name = "tfidf"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        tfs = [Counter(terms(c.text)) for c in chunks]
        df = Counter(t for tf in tfs for t in tf)
        n = len(chunks)
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self.vecs = [self._vec(tf) for tf in tfs]

    def _vec(self, tf: Counter) -> dict[str, float]:
        v = {t: (1 + math.log(c)) * self.idf.get(t, 0) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {t: x / norm for t, x in v.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = self._vec(Counter(terms(query)))
        scored = [(c, sum(w * v.get(t, 0) for t, w in q.items())) for c, v in zip(self.chunks, self.vecs)]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


class Hybrid:
    """Reciprocal rank fusion of BM25 and TF-IDF. Score is the TF-IDF cosine of the fused top hit, so the
    abstention threshold stays on a 0..1 scale."""
    name = "hybrid-rrf"

    def __init__(self, chunks: list[Chunk], k_rrf: int = 60):
        self.a, self.b, self.k_rrf = BM25(chunks), TfIdf(chunks), k_rrf

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        ra, rb = self.a.search(query, 20), self.b.search(query, 20)
        cos = {c.id: s for c, s in rb}
        fused: dict[str, float] = {}
        by_id = {}
        for ranking in (ra, rb):
            for rank, (c, _) in enumerate(ranking):
                fused[c.id] = fused.get(c.id, 0) + 1 / (self.k_rrf + rank + 1)
                by_id[c.id] = c
        order = sorted(fused, key=lambda i: -fused[i])[:k]
        return [(by_id[i], cos.get(i, 0.0)) for i in order]


RETRIEVERS = {"bm25": BM25, "tfidf": TfIdf, "hybrid-rrf": Hybrid}
