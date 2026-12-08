"""Split markdown documents into section-level chunks with stable ids."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str          # e.g. "pix#limites-noturnos"
    doc: str
    title: str       # "Document title > Section"
    text: str


def slugify(s: str) -> str:
    from rag.text import strip_accents
    return re.sub(r"[^a-z0-9]+", "-", strip_accents(s.lower())).strip("-")


def chunk_markdown(doc_id: str, md: str, max_chars: int = 1200) -> list[Chunk]:
    doc_title = ""
    sections: list[tuple[str, list[str]]] = []
    for line in md.splitlines():
        if line.startswith("# "):
            doc_title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif line.strip() and sections:
            sections[-1][1].append(line.strip())

    chunks = []
    for heading, lines in sections:
        body = " ".join(lines)
        # long sections are split on sentence boundaries so no chunk exceeds max_chars
        parts, cur = [], ""
        for sent in re.split(r"(?<=[.!?])\s+", body):
            if cur and len(cur) + len(sent) > max_chars:
                parts.append(cur)
                cur = ""
            cur = f"{cur} {sent}".strip()
        parts.append(cur)
        for i, part in enumerate(p for p in parts if p):
            suffix = f"-{i + 1}" if len(parts) > 1 else ""
            chunks.append(Chunk(f"{doc_id}#{slugify(heading)}{suffix}", doc_id,
                                f"{doc_title} > {heading}", part))
    return chunks


def load_corpus(folder: str | Path = "corpus") -> list[Chunk]:
    out: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.md")):
        out.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8")))
    return out
