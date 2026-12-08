# RAG Docs BR

![ci](https://github.com/pecosta23/rag-docs-br/actions/workflows/ci.yml/badge.svg)

Question answering over Brazilian regulation (LGPD, Pix, CDC, FIDC, MEI) with **mandatory citations**, a **grounding check** and a **retrieval evaluation set**. The retriever is BM25 written from scratch: no vector database and no black box, so every ranking can be explained.

```
corpus/*.md ──► section chunks (stable ids: pix#limites-noturnos)
                     │
question ──► PT-BR tokenizer (accents, stopwords, light stemming) ──► BM25 top-k
                     │
                     ▼
            Claude: "answer ONLY from these chunks, cite [id]"
                     │
                     ▼
     grounding check: every [id] cited must be a retrieved chunk
```

## Retrieval quality

20 hand-written questions, paraphrased on purpose so they do not copy the source wording (`eval/questions.jsonl`):

| Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|
| 0.80 | 0.95 | 1.00 | 0.877 |

```bash
python -m eval.run       # prints metrics and every miss
```

**What the misses show:** "Caí em um *golpe* no Pix" does not retrieve the section that says *fraude*. That is the classic limit of lexical search (synonyms). The next step is a **hybrid retriever** (BM25 + multilingual embeddings, fused with reciprocal rank), measured on this same eval set. The set was not tuned against: the numbers are reported as they came out.

## Guardrails

- The model must cite `[chunk-id]` for every claim; `check()` marks an answer **ungrounded** if it cites nothing or cites a chunk that was not retrieved.
- No retrieved chunk → the API is not called at all and the system answers "Não encontrei isso nos documentos."
- CI fails if Recall@5 drops below 0.95 or MRR below 0.80, so retrieval changes cannot silently regress.

## Run it

```bash
pip install -r requirements.txt
python -m rag.cli search "limite do pix à noite"          # no API key needed
cp .env.example .env                                      # ANTHROPIC_API_KEY
python -m rag.cli ask "Posso desistir de uma compra online?"
```

To use your own documents, drop markdown files in `corpus/` (`#` title, `##` sections).

## Stack

Python · BM25 (from scratch) · Anthropic SDK · pytest · GitHub Actions

> The corpus is a short paraphrased summary of public legislation, written for this demo. It is not legal advice.
