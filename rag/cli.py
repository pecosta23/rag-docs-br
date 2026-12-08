"""Usage:
    python -m rag.cli search "pergunta"   # retrieval only, no API key needed
    python -m rag.cli ask "pergunta"      # retrieval + Claude with citations
"""
import sys

from dotenv import load_dotenv

from rag.answer import answer
from rag.bm25 import BM25
from rag.chunk import load_corpus


def main(argv: list[str]) -> None:
    load_dotenv()
    if len(argv) < 2 or argv[0] not in {"search", "ask"}:
        print(__doc__)
        return
    index = BM25(load_corpus())
    question = " ".join(argv[1:])
    hits = index.search(question)
    for h in hits:
        print(f"{h.score:6.2f}  {h.chunk.id:32} {h.chunk.title}")
    if argv[0] == "ask":
        a = answer(question, hits)
        print(f"\n{a.text}\n\ngrounded={a.grounded} citations={a.citations}")


if __name__ == "__main__":
    main(sys.argv[1:])
