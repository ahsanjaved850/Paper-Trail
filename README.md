# PaperTrail

[![CI](https://github.com/ahsanjaved850/Paper-Trail/actions/workflows/ci.yml/badge.svg)](https://github.com/ahsanjaved850/Paper-Trail/actions/workflows/ci.yml)

*Ask anything about your documents. Every answer is cited to the page.*

PaperTrail is a Retrieval-Augmented Generation (RAG) system in Node.js that answers questions about 20 research papers on RAG. The answer model must cite every claim as `[n]`, and each citation is a button that opens the exact passage, with its paper, section and page; when the papers don't contain the answer, it is told to say "I don't know based on the provided papers." (see [Limitations](#limitations) for the cases it misses). Retrieval is native hybrid search in Qdrant (dense + BM25 sparse vectors) followed by a local cross-encoder reranker, and answers come from a local model through Ollama, so the only paid API is OpenAI embeddings. The retrieval choices were measured, on a 40-question golden set and an ablation of 8 retrieval configs with paired-bootstrap confidence intervals, and this README reports only result numbers that come from committed result files.

**Contents:** [Architecture](#architecture) · [Quick start](#quick-start) · [Cost](#cost) · [Results](#results) · [What each technique bought](#what-each-technique-bought) · [Example answers](#example-answers) · [Evaluation method](#evaluation-method) · [Limitations](#limitations) · [Dataset and licensing](#dataset-and-licensing) · [Deployment preparation](#deployment-preparation) · [Project structure and roadmap](#project-structure-and-roadmap)

## Architecture

```mermaid
flowchart LR
  subgraph Indexing["Indexing (npm run index)"]
    M["Manifest: 20 pinned arXiv papers"] --> P["PDF text, cleaned (unpdf)"]
    P --> C["section_v1 chunks with section, pages, offsets"]
    C --> E["OpenAI embeddings (cached, spend guard)"]
    C --> S["BM25 sparse vectors"]
    E --> Q[("Qdrant hybrid collection")]
    S --> Q
  end
  subgraph Query["Query (default config R3)"]
    U["Question"] --> H["Hybrid search in Qdrant: dense + sparse, RRF"]
    Q --> H
    H --> R["Cross-encoder reranker (local)"]
    R -->|"top score below threshold"| X["Refuse without calling the LLM"]
    R -->|"top 5 passages"| G["Answer model in Ollama, JSON output"]
    G --> V["Citation check: every n must point to a passage"]
  end
  V --> A["Fastify API and web page"]
  X --> A
```

The same chunk list feeds dense search and BM25, so the two can be fused by chunk id. A chunk's id is a hash of its paper, chunker version and text, so re-indexing replaces points instead of duplicating them.

| Module | What it does |
|---|---|
| [src/ingest/](src/ingest/) | Manifest loader, PDF text per page, cleaning (running headers, page numbers, arXiv stamps, reference list), the `section_v1` chunker with page spans and character offsets |
| [src/prepareChunks.js](src/prepareChunks.js) | The one place papers become chunks, for every retriever |
| [src/providers/](src/providers/) | `embedding/` (OpenAI, token counting, disk cache, spend guard), `llm/` (Ollama, JSON output, one retry), `rerank/` (`bge-reranker-base` through `@huggingface/transformers`) |
| [src/store/qdrantStore.js](src/store/qdrantStore.js) | Collection setup and validation (model, dimension, chunker), payload indexes, per-paper delete and upsert |
| [src/retrieval/](src/retrieval/) | Dense search, in-memory BM25, RRF, the sparse encoder, Qdrant sparse and hybrid search, multi-query rewrites |
| [src/pipeline.js](src/pipeline.js) | `ask()`: health check, retrieve per config, refuse or answer, citations, per-stage trace; the 8 configs R0–R4 |
| [src/buildContext.js](src/buildContext.js), [src/citations.js](src/citations.js), [src/prompts/](src/prompts/) | Numbered context, citation parsing and validation, versioned prompts |
| [src/eval/](src/eval/) | Golden-set validation, retrieval and answer metrics, the judge, `eval`, `report`, `eval:ablation`, `eval:spotcheck` |
| [src/server/](src/server/) | Fastify API: routes, error codes, one-at-a-time queue, one log line per question |
| [public/](public/) | The web page: plain HTML, CSS and JavaScript, no build step; model and paper text inserted with `textContent` only |
| [src/config.js](src/config.js) | Every constant: paths, models, prices, chunking, retrieval and eval settings |

**Config surface.** All settings live in [src/config.js](src/config.js). Secrets come from `.env` or the shell (the shell wins). The other overrides are read from the shell when a command starts, for example `RETRIEVAL_CONFIG=R0 npm run serve`; putting them in `.env` has no effect, except `OLLAMA_HOST`. The ones that matter:

| Setting | Default | Shell override |
|---|---|---|
| `RETRIEVAL_CONFIG` | `R3` (hybrid + reranker) | yes |
| `CHAT_MODEL` / `JUDGE_MODEL` | `qwen3.5:9b-q4_K_M` / `gemma4:12b-it-qat` | yes |
| `EMBEDDING_MODEL` | `text-embedding-3-small` (1536-d) | yes |
| `RERANKER_MODEL` | `Xenova/bge-reranker-base` (q8) | yes |
| `DENSE_SCORE_THRESHOLD` / `BM25_MIN_SCORE` | 0.30 / 8.0, tuned on the dev split | no |
| `RERANK_MIN_SCORE` | -1.45 (raw logit), tuned on the dev split | no |
| `DENSE_TOP_K` / `BM25_TOP_K` / `RERANK_TOP_N` / `FINAL_TOP_K` | 20 / 20 / 20 / 5 | no |
| `RRF_K` | 60 | no |
| `EMBED_MAX_USD` | estimate above which an `index` run stops unless `--yes` | yes |
| `COLLECTION_PREFIX`, `CHUNKER` | `rag_papers`, `section_v1` | yes |
| `HOST`, `PORT`, `LOG_LEVEL`, `LOG_QUESTIONS` | `127.0.0.1`, 3000, `info`, `false` | yes |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | yes (shell or `.env`) |
| `OPENAI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY` | none | `.env` or the shell |

Collection names record the embedding model and chunker (`rag_papers__te3s_1536__section_v1__dense` and `…__hybrid`), and the index command refuses to reuse a collection whose model, dimension or chunker differ. The full design is in [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md).

## Quick start

**Prerequisites**

- **Node.js 26** or later (see [.nvmrc](.nvmrc)).
- **Ollama** with the answer model and the judge model (tested on an Apple M4 with 16 GB of memory):
  ```bash
  ollama pull qwen3.5:9b-q4_K_M    # answers
  ollama pull gemma4:12b-it-qat    # evaluation judge (only needed for npm run eval)
  ```
- **A Qdrant cluster**: Qdrant Cloud's free tier is enough.
- **An OpenAI API key**, used for embeddings only.

**Set up and index**

```bash
npm install
cp .env.example .env          # then fill in OPENAI_API_KEY, QDRANT_URL, QDRANT_API_KEY (OLLAMA_HOST is optional)
npm run data:download         # the 20 pinned PDFs from arXiv into data/pdfs/ (checksummed; re-runs make 0 requests)
npm run index -- --dry-run    # offline: chunk the papers and print the embedding cost estimate; no API or Qdrant call
npm run index -- --yes        # embed the chunks and write the dense collection (R0, R2; R1m needs no Qdrant)
npm run index -- --yes --collection rag_papers__te3s_1536__section_v1__hybrid   # the hybrid collection R1q-R4 use; embeddings come from the cache
npm run models:download       # the reranker model from Hugging Face (about 280 MB, once)
```

`.env` is always read from the project root, and keys are checked only when a command needs them, so the offline commands run without any.

**Run the web app**

```bash
npm run serve    # then open http://localhost:3000   (npm run dev restarts on file changes)
```

Ask a question. The answer comes back with each `[n]` as a button that opens the cited passage, its paper, section and page, and a link to the paper on arXiv. The config picker switches between the 8 retrieval configs of the ablation. The server listens on `127.0.0.1` only (there is no login, so keep it local) and answers one question at a time. Each question writes one JSON log line with per-stage timings and token counts; the question text is logged only with `LOG_QUESTIONS=true`.

| Route | What it returns |
|---|---|
| `POST /api/ask` `{"question": "...", "config": "R3"}` | answer, citations (paper, section, pages, arXiv link), refused flag, per-stage timings, token usage |
| `GET /api/chunks/:id` | one cited passage's text and metadata |
| `GET /api/configs` | the retrieval configs and the default |
| `GET /healthz` | Ollama, Qdrant and reranker status (503 if one is down) |

API errors are `{"error": {"code", "message"}}` (`/healthz` answers 503 with its status body instead): 400 for a bad request (empty question, over 1,000 characters, unknown config), 404 for an unknown passage, 413 for an oversized body, 503 when Ollama, Qdrant or the reranker is unavailable or the queue is busy, 500 otherwise. Details and examples: [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md) §8.

**Other commands**

```bash
npm run ask -- "How does Self-RAG decide when to retrieve?"   # [--config R0|R1m|R2|R1q|R2n|R2-t|R3|R4] [--json]
npm test                     # unit tests (vitest), offline
npm run test:integration     # also runs the real local models (Ollama, the reranker); free, slower
npm run typecheck            # TypeScript checks the plain JavaScript (JSDoc types)
npm run eval:validate        # validate the golden set
npm run eval -- --config R3 --split test   # [--phase retrieve|generate|judge, or a list such as generate,judge; tune runs on --split dev only]
npm run eval:ablation -- --split test      # every config, then results/ablation-<date>/results.md
npm run report               # render results/<runId>/results.md from summary.json
npm run report:readme        # regenerate the results block of this README
npm run check:numbers        # check every result number in this README against the committed results
npm run spend                # total paid spend from the ledger
npm run ingest:stats         # offline: cleaned text and per-paper chunk stats
npm run eval:bm25            # offline BM25 check on the 4 sample bios
npm run qdrant:cleanup       # list stale rag_papers__* collections (dry run; --yes deletes)
```

Paths are resolved from the source files, so every command works from any folder in the project. When Ollama is not running, `ask` stops before any retrieval or paid call and the API answers 503.

## Cost

Embeddings are the only paid API; answers, reranking and judging all run locally. The ledger total recorded at the end of the final eval run, covering indexing the papers (the second collection reused the cached embeddings), every eval question's embedding and the embeddings of the R4 query rewrites, is **$0.006108** (`spend_total_usd` in [results/2026-12-16-test-19ebdbff/summary.json](results/2026-12-16-test-19ebdbff/summary.json)). The Step 3 live checks added a few query embeddings after that; `npm run spend` prints the current total. Re-indexing is free once the embeddings are cached. A spend guard records every call, stops an `index` run whose estimate is above `EMBED_MAX_USD` unless `--yes` is given, stops all paid calls past a daily hard limit that `--yes` cannot override, and refuses any model without a known price.

## Results

<!-- results:start -->
<!-- Generated by `npm run report:readme` from the files named under Source. Do not edit by hand: rerun the script. -->

**Retrieval** (test split, n_ret = 24 answerable questions). EvR = evidence recall, the primary metric. Δ = config − R2 per question, paired bootstrap (10,000 resamples, seed 20261216, 95% CI); a config is better or worse than R2 only when the CI excludes 0. With n_ret = 24, one question moves a rate by about 0.042.

| Config | hit@5 | EvR@5 | EvR@20 | MRR@10 | Δ EvR@5 vs R2 [95% CI] | W / T / L | Verdict | Retrieval p50 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R0 dense | 0.833 | 0.619 | 0.754 | 0.557 | +0.083 [0.007, 0.181] | 4 / 19 / 1 | better than R2 | 393 |
| R1m BM25 (in-memory) | 0.667 | 0.481 | 0.771 | 0.568 | -0.055 [-0.196, 0.087] | 2 / 16 / 6 | no significant difference | 0 |
| R2 baseline (dense + BM25, RRF) | 0.708 | 0.535 | 0.792 | 0.616 | baseline | — | — | 244 |
| R1q Qdrant sparse | 0.667 | 0.481 | 0.771 | 0.568 | -0.055 [-0.196, 0.087] | 2 / 16 / 6 | no significant difference | 238 |
| R2n native hybrid | 0.708 | 0.535 | 0.792 | 0.616 | +0.000 [0.000, 0.000] | 0 / 24 / 0 | no significant difference | 242 |
| R2-t native hybrid, no thresholds | 0.708 | 0.535 | 0.792 | 0.616 | +0.000 [0.000, 0.000] | 0 / 24 / 0 | no significant difference | 242 |
| R3 hybrid + reranker | 0.875 | 0.601 | 0.792 | 0.609 | +0.066 [-0.066, 0.212] | 5 / 15 / 4 | no significant difference | 2224 |
| R4 multi-query + reranker | 0.875 | 0.594 | 0.792 | 0.608 | +0.059 [-0.080, 0.208] | 5 / 15 / 4 | no significant difference | 7618 |

Retrieval latency: query embedding (cached after the first run) + search + rerank + rewrite; BM25 index build and reranker model load excluded.

**Answers** (n_gen = 30: 24 answerable and 6 unanswerable questions). Faithfulness and correctness come from the local judge; correct refusal is over the unanswerable questions, false refusal over the answerable ones.

| Config | n_gen | Faithfulness | Correctness | Citation validity | Gold cited | Correct refusal | False refusal | E2E p50 / p95 (s) | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R2 baseline (dense + BM25, RRF) | 30 | 0.983 | 0.604 | 100.0% | 70.8% | 100.0% | 0.0% | 13.1 / 18.0 | `2026-12-16-test-r2-judge4096` |
| R3 hybrid + reranker | 30 | 1.000 | 0.648 | 100.0% | 87.5% | 100.0% | 0.0% | 14.4 / 19.0 | `2026-12-16-test-19ebdbff` |

Judge `gemma4:12b-it-qat`, prompt judge.v1, num_ctx 4096 for both rows; answer model `qwen3.5:9b-q4_K_M`. E2E latency comes from the eval run (retrieval + generation, model load excluded).

**R3 hybrid + reranker by question type** (answerable questions only). n per type is 2–6: too small for conclusions about any single type.

| Type | n | hit@5 | EvR@5 |
| --- | --- | --- | --- |
| cross_paper | 3 | 1.000 | 0.361 |
| definition | 4 | 0.750 | 0.479 |
| factoid | 6 | 0.667 | 0.611 |
| list | 2 | 1.000 | 0.417 |
| method | 3 | 1.000 | 0.672 |
| multihop | 2 | 1.000 | 0.458 |
| numeric | 4 | 1.000 | 1.000 |

Source: [`results/ablation-2026-12-16/ablation.json`](results/ablation-2026-12-16/ablation.json) (run `2026-12-16-test-19ebdbff`): retrieval table; [`results/2026-12-16-test-19ebdbff/summary.json`](results/2026-12-16-test-19ebdbff/summary.json) (run `2026-12-16-test-19ebdbff`): R3 answers and the per-type table; [`results/2026-12-16-test-r2-judge4096/summary.json`](results/2026-12-16-test-r2-judge4096/summary.json) (run `2026-12-16-test-r2-judge4096`): R2 answers.
<!-- results:end -->

## What each technique bought

Each bullet names its row in the tables above; Δ is against R2 (paired bootstrap, 95% CI), and a difference counts only when the CI excludes 0.

- **Cross-encoder reranker (R3 row):** hit@5 rose from 0.708 to 0.875, +0.167 [0.042, 0.333], a significant gain over R2 (R4, which adds query rewrites on top, gets the same). On evidence recall@5, the primary metric, R3 shows **no significant difference** (0.601 vs 0.535, +0.066 [-0.066, 0.212], 5 better / 15 tied / 4 worse). Its answers: faithfulness 1.000 vs 0.983, correctness 0.648 vs 0.604 (no significant difference for either; paired bootstrap in [docs/STATUS.md](docs/STATUS.md), Step 2 Wave C), and a gold passage cited in 87.5% vs 70.8% of answers. The price is retrieval p50 2224 ms instead of 244 ms. R3 is the default (owner's choice): it does not differ significantly from R0 on any retrieval metric (paired bootstrap in STATUS), it has the significant hit@5 gain over R2, its answers were generated and judged while R0's were not, and its threshold refuses some unanswerable questions before the LLM.
- **Dense search alone (R0 row):** the best evidence recall@5 of all configs, 0.619, and the only config whose EvR@5 is significantly better than R2 (+0.083 [0.007, 0.181]). Fusing BM25 into the top 5 with RRF did not help on this set. R0 was not generated or judged, so its answer quality is unmeasured.
- **Native hybrid in Qdrant (R1q, R2n rows):** the same metrics as the app-side pipeline it replaced. R1q matches in-memory BM25 on every metric (EvR@5 0.481), and R2n matches R2 (+0.000 [0.000, 0.000]), so the server-side sparse vectors and fusion reproduce the Step 1 results in a single Qdrant query, with no BM25 index held in memory. Qdrant's RRF counts ranks one place differently from the app's, which reorders a few lists by one place without changing any metric. R2-t (R2n with both score thresholds off) gives the same hit@5 and evidence recall: on the test split the thresholds refused nothing.
- **Multi-query rewrites (R4 row):** no gain over R3 (EvR@5 0.594, +0.059 [-0.080, 0.208] vs R2) for retrieval p50 7618 ms instead of 2224 ms.
- **Refusing before the LLM (R3 row, refusal columns; the before-LLM count is in the "Refused before LLM" column of [the ablation report](results/ablation-2026-12-16/results.md)):** with the reranker threshold, R3 refused 3 of the 6 unanswerable test questions without calling the answer model; the model refused the other 3, and no answerable question was refused (false refusals 0.0%).

## Example answers

Two R3 answers from the test run, copied verbatim from [results/2026-12-16-test-19ebdbff/per_question.jsonl](results/2026-12-16-test-19ebdbff/per_question.jsonl).

**q024** · *In CRAG, when is a retrieval judged Incorrect, and where does the system get replacement knowledge in that case?*

> A retrieval is judged Incorrect when the confidence scores of all retrieved documents are below the lower threshold [1][2]. In this case, the system gets replacement knowledge from web search to seek new sources for correction [1].

- [1] Corrective Retrieval Augmented Generation (arXiv `2401.15884v3`), section "4 CRAG › 4.3 Action Trigger", page 5
- [2] Corrective Retrieval Augmented Generation (arXiv `2401.15884v3`), section "4 CRAG › 4.3 Action Trigger", page 5

**q037** · *How much extra latency per query does HyDE's hypothetical-document generation step add compared with plain Contriever retrieval?*

> I don't know based on the provided papers.

The HyDE paper does not report this. The top rerank score fell below the threshold, so the question was refused without calling the answer model (`refused_by: rerank_min_score`).

## Evaluation method

- **Golden set** ([data/eval/golden.v1.json](data/eval/golden.v1.json)): 40 questions written for this corpus, 32 answerable and 8 deliberately unanswerable, across 8 types (factoid, definition, numeric, method, list, multi-hop, cross-paper, unanswerable). Each answerable question has key facts and verbatim evidence quotes from the papers, so relevance labels survive chunking changes. Split 10 dev / 30 test; the owner reviewed all 40, and the eval refuses to run until they are reviewed.
- **Retrieval metrics** on the 20-long ranked list, over the `n_ret` = 24 answerable test questions: hit@k, evidence recall@k (the primary metric: the share of a question's evidence found in the top k), MRR@10 and nDCG@10. Only the top 5 reach the model.
- **Answer metrics** over all `n_gen` = 30 test questions: citation validity, gold passage cited, correct refusals (unanswerable questions) and false refusals (answerable ones), plus faithfulness (supported claims / all claims) and correctness (key facts present) from the judge. A judge failure is recorded as `judge_error`, never as a score of 0.
- **Statistics:** each config is compared with R2 per question by a paired bootstrap (10,000 resamples, fixed seed, 95% percentile CI). A config is better or worse only when the CI excludes 0; with 24 questions one question moves a rate by about 0.042.
- **Judge:** `gemma4:12b-it-qat` in Ollama, a different model family from the answer model and larger, temperature 0, `num_ctx` 4096. R2 was judged again at that setting with identical scores and verdicts. **Caveats:** the judge has **not yet been validated against human labels** and has not been canary-tested, and it looks lenient (R3: every judged answer fully faithful, 100.0%). Treat its scores as relative comparisons between configs, not absolute quality.
- **Human spot-check:** the owner read 10 answers by hand (5 from R2 in Step 1: q007, q015, q022, q024, q030; 5 from R3 in Step 2: q001, q007, q019, q020, q037) and found all of them correct. This is a spot-check, not a full validation of the judge against human labels ([docs/STATUS.md](docs/STATUS.md)).
- **Thresholds** (dense, BM25 and rerank) were tuned on the dev split only. The choice of R3 as the default was made on the test split (see Limitations).
- **Per-type breakdown:** the results include R3 per question type, but each type has only 2 to 6 test questions, so no conclusions are drawn per type.

Full reports: [results/ablation-2026-12-16/results.md](results/ablation-2026-12-16/results.md) (all 8 configs) and [results/2026-12-16-test-19ebdbff/results.md](results/2026-12-16-test-19ebdbff/results.md) (per question, judge details, reproducibility).

## Limitations

- **Small test set.** 24 answerable test questions: one question moves a rate by about 0.042, and most differences between configs are not significant.
- **Default chosen on test.** R3 was picked from the ablation on the test split, so its numbers are slightly optimistic; the thresholds were tuned on dev.
- **Soft refusals are not detected.** An answer that says the context lacks the information in its own words (q005) counts as an answer, not a refusal.
- **"Gold cited" undercounts.** Only chunks that overlap a golden evidence quote count as gold, so citing another passage that states the same fact counts as a miss (q012 in the R2 run).
- **Laptop memory.** On a 16 GB machine, judge runs keep memory pressure yellow most of the time and use swap; outputs are deterministic, so it only slows the run. The reranker adds about 2 GB while loaded (measured in Step 2, [docs/STATUS.md](docs/STATUS.md)).
- **Fixed corpus.** The app answers over the 20 indexed papers; there is no PDF upload yet (planned for the next version).
- **Local only.** Answers need Ollama on the same machine; nothing is deployed.

## Dataset and licensing

- **Corpus:** 20 arXiv papers on retrieval and RAG from 2020 to 2024 (RAG, REALM, DPR, Fusion-in-Decoder, SPLADE, ColBERTv2, RETRO, Contriever, Atlas, HyDE, FLARE, Lost in the Middle, RAGAS, Self-RAG, ARES, the RAG survey, CRAG, RAPTOR, M3-Embedding, GraphRAG), each pinned to an exact version with its SHA-256 in [data/papers.manifest.json](data/papers.manifest.json), plus 3 reserves (pinned, not downloaded, no checksum yet). The corpus has 384 pages and gives 1,091 chunks.
- **No papers in the repo.** PDFs, extracted text and chunk dumps are never committed; `npm run data:download` fetches the PDFs from `export.arxiv.org`, the host arXiv provides for programmatic access, one at a time at the rate arXiv asks for, and checks each checksum. Chunk text lives only in your own Qdrant cluster.
- **Paper licences** (from arXiv): 9 CC BY 4.0, 1 CC BY-NC-SA 4.0 (SPLADE, fine for a non-commercial project) and 10 with only arXiv's non-exclusive distribution licence. Copyright stays with the authors; the web page links every citation to the paper's arXiv abstract page.
- **Attribution:** thank you to arXiv for use of its open access interoperability.
- **Code licence:** [ISC](LICENSE). It covers this repository's own code and files, not the papers or the short evidence quotes taken from them.

## Deployment preparation

PaperTrail is not deployed. Before putting it online:

- **Corpus licensing** (PRD §7.4): a public demo would serve excerpts of papers that are not CC-licensed. Choose short snippets that always link to arXiv, restrict the demo corpus to the 9 CC BY papers, or both. Whether snippets are enough is a legal question this project does not answer.
- **Qdrant free tier:** free clusters can be suspended after a period of inactivity; check Qdrant's current policy and plan a keep-alive or a paid tier.
- **Environment:** the keys go in environment variables (`OPENAI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`), never in the image; `OLLAMA_HOST`, `RETRIEVAL_CONFIG`, `HOST`, `PORT` and `LOG_LEVEL` configure the rest.
- **Network:** the server binds to `127.0.0.1` and has no login. Set `HOST=0.0.0.0` only behind a reverse proxy with TLS and rate limiting.
- **Capacity:** questions are answered one at a time (a single queue in front of the local models), so throughput is one answer at a time per instance; the host also needs enough CPU, GPU and memory for the answer model and the reranker.

## Project structure and roadmap

```
src/
  config.js                every constant: paths, models, prices, chunking, retrieval and eval settings
  env.js, clients.js       per-provider key checks and lazy OpenAI / Qdrant clients
  types.js                 shared data shapes (JSDoc)
  ingest/                  manifest loader, PDF loading, text cleaning, normaliser, paper chunking
  providers/               embedding (OpenAI + cache + spend guard), llm (Ollama), rerank (local cross-encoder)
  prompts/                 versioned answer, judge and query-rewrite prompts
  spendGuard.js, cache.js  spend ledger and caps; generic JSONL cache
  buildContext.js, citations.js   numbered context for the model; citation parsing and checking
  prepareChunks.js         the one place documents become chunks, for both retrievers
  store/qdrantStore.js     Qdrant collection setup, validation and per-paper upserts
  retrieval/               dense, in-memory BM25, RRF, sparse encoder, Qdrant sparse and hybrid, query rewrites
  pipeline.js              ask(): health check -> retrieve -> refuse or answer -> citations + trace
  index.js, query.js       the index and ask commands
  server/                  the HTTP API (Fastify)
  eval/                    golden-set validation, metrics, judge, run, report, ablation, spot-check
public/                    the web page (no build step)
scripts/                   download-papers, ingest-stats, spend, models-download, qdrant-cleanup, readme-report, check-numbers
data/papers.manifest.json  the 20 papers (pinned versions, SHA-256) plus 3 reserves (versions only)
data/eval/golden.v1.json   the 40 golden questions with verbatim evidence quotes
results/                   committed eval outputs: summary.json, per_question.jsonl, results.md per run
test/                      vitest unit tests (offline; CI runs them on every push)
qdrant_demo/               an old, unrelated Qdrant demo (TypeScript) and the 4 Wikipedia bios the first version indexed (offline fixture for eval:bm25)
docs/                      PRD, system design, step plans, status log
```

**How it was built:** in 5 steps (0 to 4); Steps 1 to 4 were split into waves of parallel tasks on separate files, each wave verified before the next began; each finished step is tagged (`step-0` … `step-4`). The plans are in [docs/](docs/) ([PRD](docs/PRD.md), [STEP1](docs/STEP1_PLAN.md), [STEP2](docs/STEP2_PLAN.md), [STEP3](docs/STEP3_PLAN.md), [STEP4](docs/STEP4_PLAN.md)); progress and known issues are in [docs/STATUS.md](docs/STATUS.md) and the history in [CHANGELOG.md](CHANGELOG.md).

**Roadmap**

Planned for the next version:

- **PDF upload**, so the app answers over your own documents (the tagline's "any documents").
- **`text-embedding-3-large`** compared with `text-embedding-3-small` on the same golden set, plus fixed-size chunkers against `section_v1`.

Later:

- **Deployment** with one of the corpus-licensing options above, a reverse proxy and rate limiting.
- **Eval:** validate the judge against human labels (`npm run eval:spotcheck` already exports a blind CSV), detect soft refusals, count a cited passage as gold when it holds the evidence, and grow the test set.
- **TypeScript migration** of the plain JavaScript (already type-checked through JSDoc).
