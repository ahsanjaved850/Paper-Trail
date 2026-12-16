# PaperTrail

*Ask anything about your documents. Every answer is cited to the page.*

PaperTrail is a Retrieval-Augmented Generation (RAG) project in Node.js. It answers questions about 20 research papers on RAG, cites the exact paper and page behind every claim, and says "I don't know" when the papers don't contain the answer. Retrieval and answer quality are measured against a hand-checked test set, not judged by eye.

> **Work in progress.** Step 1 is finished: the 20 papers are indexed in Qdrant, `npm run ask` answers with page-level citations from a local model, a 40-question golden test set is written and reviewed, and the first baseline is measured (below). Step 2 (retrieval upgrades) is next. The full plan is in [docs/PRD.md](docs/PRD.md); progress is logged in [docs/STATUS.md](docs/STATUS.md).

## Design in brief

- **Corpus:** 20 arXiv papers about RAG and retrieval (RAG, REALM, DPR, ColBERTv2, Self-RAG, RAPTOR, GraphRAG and more), pinned to exact versions. 384 pages, about 278k tokens of cleaned text.
- **Chunking (`section_v1`):** PDF text is cleaned (running headers, page numbers, arXiv stamps and the reference list removed; words broken across lines re-joined), then split into paragraphs of 150–1,500 characters. Each chunk knows its section heading, its page span and its exact character offsets, so a citation can point to the page. The corpus gives 1,091 chunks.
- **Retrieval:** hybrid search, combining dense vectors (OpenAI `text-embedding-3-small` in Qdrant) and BM25 keyword search, merged with Reciprocal Rank Fusion (k = 60).
- **Answers:** a local model through Ollama (`qwen3.5:9b`), constrained to JSON. It may only use the retrieved passages and must cite them as `[n]`; any citation that doesn't point to a retrieved passage is stripped and counted.
- **Evaluation:** 40 golden questions (32 answerable, 8 deliberately unanswerable) with verbatim evidence quotes. Retrieval metrics: hit@k, evidence recall@k, MRR@10, nDCG@10. Answer metrics: citation validity, correct and false refusals, plus faithfulness and correctness scored by a local judge model from a different family (`gemma4:12b`). A judge failure is recorded as an error, never as a score of 0.
- **Cost:** embeddings are the only paid API. Embedding the whole corpus cost **$0.006** (measured: 1,091 chunks, 302,934 tokens), and re-indexing costs $0.00 thanks to the embedding cache. A spend guard logs every call, caps each indexing run at $0.25 and stops all paid calls after $1.00 in a day. Answers and judging run locally for free.

The target architecture is in [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md).

## Progress

| Step | What | State |
|---|---|---|
| 0 | Tools and models installed, speeds measured, design docs | ✅ Done |
| 1 | Paper dataset, PDF ingestion and chunking, local LLM, eval metrics and judge | ✅ Done |
| 1 | Pipeline integration: papers indexed, hybrid retrieval, cited answers | ✅ Done |
| 1 | Golden test set: 40 human-written questions with verbatim evidence, reviewed | ✅ Done |
| 1 | First measured baseline (R0 / R1m / R2) | ✅ Done |
| 2 | Retrieval upgrades (reranker and others), with an ablation table | Next |
| 3 | API and web UI | Planned |
| 4 | Write-up and presentation | Planned |

Step 1 ran as waves of parallel tasks, each verified before the next started ([docs/STEP1_PLAN.md](docs/STEP1_PLAN.md)). Its finished state is tagged `step-1`.

## Baseline results (Step 1)

Test split: 24 answerable questions for retrieval, 30 questions in all for answers. The score thresholds were tuned on the separate dev split only. Full report: [results/2026-12-16-test-19ebdbff/results.md](results/2026-12-16-test-19ebdbff/results.md).

| Config | hit@5 | Evidence recall@5 | Evidence recall@20 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| R0 dense | 0.833 | 0.619 | 0.754 | 0.557 | 0.482 |
| R1m BM25 | 0.667 | 0.481 | 0.771 | 0.568 | 0.470 |
| R2 hybrid (RRF) | 0.708 | 0.535 | 0.792 | 0.616 | 0.537 |

- **Retrieval:** dense-only beats the hybrid on evidence recall@5 (paired bootstrap, 95% CI +0.007 to +0.181). No other difference is statistically clear with 24 questions. Plain RRF does not improve the top 5 on this set; Step 2 tests a reranker and other fixes.
- **Answers (R2, local `qwen3.5:9b`):** citation validity 100%, a gold passage cited in 70.8% of answers, all 6 unanswerable questions refused, none of the 24 answerable ones refused, median end-to-end time 13 s.
- **Judge (`gemma4:12b`):** faithfulness 0.983, correctness 0.604, 0 judge errors. The judge has not yet been checked against human labels, so only relative comparisons between configs are claimed. These scores used a 8,192-token judge context; the judge now runs at 4,096, so Step 2 re-judges this baseline before comparing.

## Setup

You need:

- **Node.js 26** or later.
- **Ollama** with two models (about 14 GB on disk; tested on an Apple M4 with 16 GB of memory):
  ```bash
  ollama pull qwen3.5:9b-q4_K_M    # answers
  ollama pull gemma4:12b-it-qat    # evaluation judge
  ```
- **An OpenAI API key** (embeddings only) and **a Qdrant cluster** (Qdrant Cloud's free tier is enough).

```bash
npm install
cp .env.example .env
```

Then fill in `.env`:

```
OPENAI_API_KEY=...
QDRANT_URL=...
QDRANT_API_KEY=...
# Optional. Default: http://127.0.0.1:11434
OLLAMA_HOST=
```

`.env` is always read from the project root. Keys are checked only when a command needs them: the offline commands below run without any.

## Commands

Paths are resolved from the source files, not the current folder, so these work from anywhere inside the project.

**Data (offline after the download)**

```bash
npm run data:download   # download the 20 pinned PDFs from arXiv into data/pdfs/ (about 1.5 min; re-runs make 0 requests)
npm run ingest:stats    # PDFs -> cleaned text in data/text/, per-paper chunk stats and the embedding cost estimate
```

The PDFs and the extracted text are not committed, because the papers' licences don't all allow redistribution. `data/papers.manifest.json` lists every paper with its version and SHA-256, so the download is checked and reproducible. The downloader waits at least 3.5 s between requests, as arXiv asks.

**Checks (offline, free)**

```bash
npm test                # unit tests (vitest), no network
RUN_INTEGRATION=1 npx vitest run test/ollama.test.js test/judge.test.js   # also call the local Ollama models
npm run typecheck       # TypeScript checks the plain JavaScript (JSDoc types)
npm run eval:bm25       # BM25 retrieval check on the 4 sample files
npm run eval:validate   # validate the golden test set (--schema-only, --min-reviewed 40)
npm run spend           # total paid API spend from the ledger
```

**Pipeline (paid, network)**

```bash
npm run index -- --dry-run   # chunk the papers and print the embedding cost; no API or Qdrant call
npm run index -- --yes       # embed the chunks (about $0.006 the first time) and store them in Qdrant
npm run ask -- "How does Self-RAG decide when to retrieve?"   # [--config R0|R1m|R2] [--json]
npm run eval -- --config R2 --split test   # [--phase retrieve|generate|judge]; retrieval embeds each question once (cached)
npm run report                             # render results/<runId>/results.md from summary.json
```

Indexing is safe to repeat: embeddings come from the disk cache (a second run costs $0.00) and each paper's points are replaced, not duplicated. `ask` retrieves with the chosen config (R0 dense only, R1m BM25 only, R2 hybrid, the default; dense search embeds the question, a tiny paid call) and answers with the local model. Ollama must be running: without it, `ask` stops before any retrieval or paid call. `--json` prints the full result, including the citations and a per-stage timing trace.

## Project layout

```
src/
  config.js                every constant: paths, models, prices, chunking, retrieval and eval settings
  env.js, clients.js       per-provider key checks and lazy OpenAI / Qdrant clients
  types.js                 shared data shapes (JSDoc)
  ingest/                  manifest loader, PDF loading, text cleaning, normaliser, paper chunking
  providers/embedding/     OpenAI embeddings with token counting, batching and a disk cache
  providers/llm/           Ollama provider: JSON output, timeouts, one retry on invalid JSON
  prompts/                 versioned answer and judge prompts
  spendGuard.js, cache.js  spend ledger and caps; generic JSONL cache
  buildContext.js, citations.js   numbered context for the model; citation parsing and checking
  eval/                    golden-set validation, metrics, judge; run.js (`eval`) and report.js (`report`)
  prepareChunks.js         the one place documents become chunks, for both retrievers
  store/qdrantStore.js     Qdrant collection setup, validation and per-paper upserts
  retrieval/               dense search, in-memory BM25, Reciprocal Rank Fusion
  pipeline.js              ask(): health check -> retrieve -> refuse or answer -> citations + trace
  index.js, query.js       the `index` and `ask` commands
  (bio fixtures)           loadDocument, cleanText, chunkingDoc: the 4 sample bios for eval:bm25
scripts/                   download-papers, ingest-stats, spend
data/papers.manifest.json  the 20 papers (+ 3 reserves): pinned versions and checksums
data/eval/golden.v1.json   the 40 golden questions with verbatim evidence quotes
results/<runId>/           eval outputs: summary.json, per_question.jsonl, results.md
test/                      unit tests
docs/                      PRD, system design, Step 1 plan, status log
```

## Rules the code keeps

- **One chunk list for both retrievers.** Dense search and BM25 are fed by the same `prepareChunks()`, so Reciprocal Rank Fusion can match their results. Chunking never differs between the two.
- **Deterministic ids.** A paper chunk's id is a hash of the paper, the chunker version and the text, so re-indexing overwrites points instead of duplicating them, and each collection name records the embedding model and chunker.
- **Paper text is data, not instructions.** The answer prompt tells the model to ignore instructions found inside the papers, and a paper's own reference markers (`[12]`) are rewritten as `(ref. 12)` so they can't pass for citations.
- **Nothing paid by accident.** Every embedding call goes through the cache and the spend guard; a model without a known price is refused.

## Where it started

The first version of this project answered questions about 4 Wikipedia biographies (now in `qdrant_demo/docs/`, next to an old Qdrant demo), with an OpenAI model. The papers pipeline replaced it. The bios stay as a small offline fixture: `npm run eval:bm25` checks the keyword search on 12 questions about them (hit@1 7/12, hit@5 11/12) without any key or network. If you indexed that old version, its Qdrant collection `papertrail` is no longer read and can be deleted.
