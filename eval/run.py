"""Retrieval evaluation: Recall@k and MRR over hand-written questions.

    python -m eval.run
"""
from __future__ import annotations

import json
from pathlib import Path

from rag.bm25 import BM25
from rag.chunk import load_corpus


def evaluate(index: BM25, questions: list[dict], ks=(1, 3, 5)) -> dict:
    hits_at = {k: 0 for k in ks}
    rr, misses = 0.0, []
    for item in questions:
        ranked = [h.chunk.id for h in index.search(item["q"], k=max(ks))]
        rank = ranked.index(item["gold"]) + 1 if item["gold"] in ranked else None
        for k in ks:
            hits_at[k] += bool(rank and rank <= k)
        rr += 1 / rank if rank else 0
        if rank != 1:
            misses.append({"q": item["q"], "gold": item["gold"], "got": ranked[:3]})
    n = len(questions)
    return {**{f"recall@{k}": round(v / n, 3) for k, v in hits_at.items()},
            "mrr": round(rr / n, 3), "n": n, "misses": misses}


if __name__ == "__main__":
    qs = [json.loads(line) for line in Path("eval/questions.jsonl").read_text().splitlines() if line.strip()]
    print(json.dumps(evaluate(BM25(load_corpus()), qs), indent=2, ensure_ascii=False))
