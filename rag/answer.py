"""Grounded answer generation with mandatory citations."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

from rag.bm25 import Hit

SYSTEM = (
    "Você responde perguntas usando APENAS os trechos fornecidos. "
    "Cite a fonte de cada afirmação com o id entre colchetes, por exemplo [pix#limites-noturnos]. "
    "Se os trechos não contêm a resposta, diga exatamente: 'Não encontrei isso nos documentos.' "
    "Responda em português, de forma curta."
)
NOT_FOUND = "Não encontrei isso nos documentos."
CITATION = re.compile(r"\[([a-z0-9_-]+#[a-z0-9-]+)\]")


@dataclass
class Answer:
    text: str
    citations: list[str]
    grounded: bool          # every citation points at a retrieved chunk
    sources: list[str]


def build_prompt(question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(f"[{h.chunk.id}] ({h.chunk.title})\n{h.chunk.text}" for h in hits)
    return f"Trechos:\n\n{context}\n\nPergunta: {question}"


def check(text: str, hits: list[Hit]) -> Answer:
    cited = list(dict.fromkeys(CITATION.findall(text)))
    retrieved = [h.chunk.id for h in hits]
    grounded = text.strip() == NOT_FOUND or (bool(cited) and set(cited) <= set(retrieved))
    return Answer(text, cited, grounded, retrieved)


def answer(question: str, hits: list[Hit], client=None, model: str | None = None) -> Answer:
    if not hits:
        return Answer(NOT_FOUND, [], True, [])
    import anthropic
    client = client or anthropic.Anthropic()
    resp = client.messages.create(
        model=model or os.getenv("RAG_MODEL", "claude-sonnet-5-5"),
        max_tokens=800, system=SYSTEM,
        messages=[{"role": "user", "content": build_prompt(question, hits)}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    return check(text, hits)
