"""BM25 (Okapi) retriever written from scratch: no vector DB, no embeddings, fully explainable."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from rag.chunk import Chunk
from rag.text import tokenize


@dataclass
class Hit:
    chunk: Chunk
    score: float


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        # titles are indexed with the body so "Limites noturnos" matches a query about limits
        self.docs = [tokenize(f"{c.title} {c.text}") for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.avgdl = sum(map(len, self.docs)) / max(1, len(self.docs))
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query_tokens: list[str], i: int) -> float:
        tf, dl = self.tf[i], len(self.docs[i])
        s = 0.0
        for t in query_tokens:
            if t not in tf:
                continue
            f = tf[t]
            s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = tokenize(query)
        scored = [Hit(c, self.score(q, i)) for i, c in enumerate(self.chunks)]
        return [h for h in sorted(scored, key=lambda h: -h.score)[:k] if h.score > 0]
