import json
from pathlib import Path
from types import SimpleNamespace as NS

from eval.run import evaluate
from rag.answer import NOT_FOUND, answer, check
from rag.bm25 import BM25
from rag.chunk import chunk_markdown, load_corpus
from rag.text import tokenize

ROOT = Path(__file__).resolve().parents[1]


def test_tokenize_normalizes_accents_stopwords_and_suffixes():
    assert tokenize("A cobrança das dívidas") == tokenize("cobranca dividas")
    assert "de" not in tokenize("prazo de devolução")


def test_chunker_ids_are_stable_and_split_long_sections():
    md = "# Doc\n\n## Seção Única\n" + "Frase longa aqui. " * 200
    chunks = chunk_markdown("d", md, max_chars=500)
    assert len(chunks) > 1
    assert chunks[0].id == "d#secao-unica-1" and chunks[0].title == "Doc > Seção Única"
    assert all(len(c.text) <= 500 for c in chunks)


def test_bm25_finds_the_right_section():
    index = BM25(load_corpus(ROOT / "corpus"))
    assert index.search("limite pix noturno")[0].chunk.id == "pix#limites-noturnos"
    assert index.search("xyzzy inexistente") == []


def test_retrieval_quality_does_not_regress():
    qs = [json.loads(l) for l in (ROOT / "eval/questions.jsonl").read_text().splitlines() if l]
    m = evaluate(BM25(load_corpus(ROOT / "corpus")), qs)
    assert m["recall@5"] >= 0.95 and m["mrr"] >= 0.80, m


def test_grounding_check():
    hits = [NS(chunk=NS(id="pix#chaves"))]
    assert check("Até 20 chaves [pix#chaves].", hits).grounded
    assert not check("Até 20 chaves [lgpd#encarregado].", hits).grounded   # cites something not retrieved
    assert not check("Até 20 chaves.", hits).grounded                       # no citation
    assert check(NOT_FOUND, hits).grounded


def test_answer_without_hits_skips_the_llm():
    a = answer("qualquer coisa", hits=[], client=object())
    assert a.text == NOT_FOUND and a.grounded


def test_answer_with_fake_llm():
    index = BM25(load_corpus(ROOT / "corpus"))
    hits = index.search("quantas chaves pix pessoa juridica")
    fake = NS(messages=NS(create=lambda **kw: NS(content=[NS(type="text", text="Até 20 [pix#chaves].")])))
    a = answer("x", hits, client=fake, model="t")
    assert a.grounded and a.citations == ["pix#chaves"]
