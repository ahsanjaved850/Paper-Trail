# Changelog

All notable changes to PaperTrail, one entry per tag, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Dates come from `git log`. Measured results are copied from [docs/STATUS.md](docs/STATUS.md) and the committed files under `results/`; the full tables live there.

## [Unreleased]

### Changed

- Web page redesign (`public/`), same API and the same safety rules (text inserted with `textContent` only, arXiv-only links, nothing loaded from other origins):
  - starter questions that ask in one click, including an off-topic one that shows the refusal;
  - the Ask button and character counter inside the question box, a progress bar while answering;
  - the answer card repeats the question; refusals are shown as a callout headed "No answer in the papers"; sources are two-line cards (paper title, then section and pages);
  - time per stage (embed, retrieve, rerank, LLM) as a bar, with token counts;
  - the retrieval config picker folded into a collapsible control; `/` focuses the question box; a footer naming the stack.
- `test/ui.test.js`: 4 new tests (time breakdown, token counts, source cards); `npm test` 965 passed, 7 skipped.

## step-4 — 2026-12-16

Presentation: README rewrite with generated numbers, final STATUS, CHANGELOG and LICENSE ([docs/STEP4_PLAN.md](docs/STEP4_PLAN.md)). No pipeline change.

Commits:

- `ead9f2c` docs: README and evaluation write-up
- `af31734` docs: drop the judge-validation bullet from README limitations (tag `step-4`)

### Added

- `npm run report:readme`: regenerates the results block between `<!-- results:start -->` and `<!-- results:end -->` in `README.md` from committed results files only.
- `npm run check:numbers`: checks that every result number in `README.md` matches a committed results file.
- `LICENSE` (ISC, as `package.json` already said). The papers are not covered: they are never in the repo.
- `CHANGELOG.md` (this file).

### Changed

- `README.md` rewritten in the PRD's 12 sections, with the generated results block. The judge is reported as not yet validated against human labels. The screenshot comes later.
- `docs/STATUS.md` finalised: summary per step, then Done / Not done / Known issues, with resolved items moved under "Resolved".
- `docs/SYSTEM_DESIGN.md` §13 "Current state vs target" brought up to date.

## step-3 — 2026-12-16

Local HTTP API, web page with clickable citations, test gaps and CI ([docs/STEP3_PLAN.md](docs/STEP3_PLAN.md)).

Commits:

- `1bb942f` feat: Step 3 waves 0 and A (HTTP API, web page, test gaps, CI)
- `30f8c07` feat: HTTP API, chat UI with clickable citations, vitest suite and CI

### Added

- Fastify 5 API in `src/server/`, with `@fastify/static` 11 (not 9.x, which `npm audit` flags for two high-severity path advisories): `POST /api/ask`, `GET /api/chunks/:id`, `GET /api/configs`, `GET /healthz`, plus the page. One ask at a time; 503s name the failing provider (Ollama, Qdrant, reranker); one redacted pino trace line per ask.
- `npm run serve` / `npm run dev` on 127.0.0.1:3000, and `npm run test:integration`.
- Plain web page in `public/`: every `[n]` opens the cited passage in a side panel, with an "Open on arXiv" link. No HTML sinks, arXiv-only links, a strict Content-Security-Policy.
- The API contract in `src/types.js`; API constants in `src/config.js`.
- 36 tests for the gaps in the PRD's Step 3 test list.
- GitHub Actions CI on every push and pull request: `npm ci`, typecheck, tests, `eval:validate -- --schema-only`, `eval:bm25`. No secrets. `.nvmrc` pins Node 26.

### Fixed

- `vitest.config.js`: `RUN_INTEGRATION=0` or `=false` no longer runs the real-model tests; only `1` does.
- CI blocker: `ablation.main` takes an injectable golden gate, so its dry-run test no longer needs `data/text/`.
- The server log no longer includes the machine's hostname.

### Checks

- `npm test` 902 passed, 7 skipped; `RUN_INTEGRATION=1` integration 226/226. Live checks A3.1 to A3.9 pass, including the owner's browser checklist. CI green.

## step-2 — 2026-12-16

Native Qdrant hybrid search, a local cross-encoder reranker and the ablation table ([docs/STEP2_PLAN.md](docs/STEP2_PLAN.md)). Includes the untagged refactor `9f0d3af`, made after `step-1`.

Commits:

- `9f0d3af` refactor: flatten src/papertrail into src, move old demo to qdrant_demo
- `d60cb24` feat: Step 2 waves 0 and A (hybrid index, reranker, multi-query, cleanup)
- `9e55cb4` feat: Step 2 wave B (native hybrid configs, reranked retrieval, ablation tooling)
- `920b718` feat: native Qdrant hybrid search, cross-encoder reranker and ablation results

### Added

- BM25-TF sparse encoder (fnv1a32 indices, Qdrant applies IDF) and the hybrid collection `rag_papers__te3s_1536__section_v1__hybrid` (1,091 points, dense + sparse).
- Local reranker `Xenova/bge-reranker-base` q8 through `@huggingface/transformers` 4.3.2 (raw logit scores; p50 1,575 ms for 20 passages), with `npm run models:download`.
- Multi-query rewriter on qwen with a versioned prompt.
- Configs R1q (Qdrant sparse), R2n (one Qdrant query with RRF k = 60), R2-t (thresholds off), R3 (rerank the fused top 20) and R4 (R3 plus 3 rewrites). R0, R1m and R2 config hashes unchanged.
- `npm run eval:ablation`, `npm run qdrant:cleanup` (dry run by default, `items` and `testData` protected) and `npm run eval:spotcheck` (CSV export, `--blind`).

### Changed

- `src/papertrail/` flattened into `src/`; the old demo and the 4 bio fixtures moved to a top-level `qdrant_demo/` (`9f0d3af`).
- R2 re-judged at judge `num_ctx` 4096 (`results/2026-12-16-test-r2-judge4096/`): identical scores and verdicts on all 30 questions (faithfulness 0.983, correctness 0.604).
- `RERANK_MIN_SCORE` = -1.45, tuned on dev (`2026-12-16-dev-rerank-tune-7ca476f5`).
- Default config `RETRIEVAL_CONFIG` = R3 (owner's choice).

### Fixed

- The spot-check leak guard checks every retriever list, including the fused one.
- Reranker loading works offline around a `@huggingface/transformers` 4.3.2 tokenizer cache bug.
- 5 tests that pinned the old null `RERANK_MIN_SCORE` updated.

### Results (`results/ablation-2026-12-16/`, test split, n_ret 24)

- R3 vs R2: hit@5 0.875 vs 0.708 (+0.167 [0.042, 0.333]), R3's only significant gain (R4 gets the same). EvR@5 0.601 vs 0.535 (+0.066 [-0.066, 0.212]): no significant difference.
- R3 answers: faithfulness 1.000, correctness 0.648, gold cited 87.5%, 6/6 unanswerable refused, 0 false refusals.
- R1q and R2n reproduce R1m and R2. R4 (EvR@5 0.594) adds nothing over R3.

## step-1 — 2026-12-16

Paper corpus, local Ollama answers, golden set and the baseline evaluation ([docs/STEP1_PLAN.md](docs/STEP1_PLAN.md)). Waves 0 and A were committed on 2026-12-15, the rest on 2026-12-16; the tag is on `1bebd11`.

Commits:

- `9f2b7c7` feat: Step 1 wave 0 foundation (deps, config, env, shared types, normaliser)
- `4cac2e6` feat: Step 1 wave A (dataset, embeddings + spend, Ollama provider, eval metrics)
- `f4129a7` feat: Step 1 wave B (PDF ingest + section_v1 chunking, judge + generation checks)
- `e8c635d` docs: update README for the paper pipeline and Step 1 progress
- `0a07731` feat: Step 1 wave C (paper pipeline integration, golden set v1)
- `3917103` docs: threshold measurements for wave D, README and CLAUDE.md status
- `1bebd11` feat: paper corpus, Ollama generation, golden set and baseline evaluation

### Added

- Manifest of 20 pinned arXiv papers and a polite downloader (`npm run data:download`). PDFs stay out of git.
- PDF ingest with `unpdf`, text cleaning and `section_v1` chunking: 1,091 chunks with sections, page spans and char offsets.
- OpenAI embeddings with a JSONL cache, a spend guard and a ledger (`npm run spend`).
- Ollama answer provider (`qwen3.5:9b-q4_K_M`), numbered context, citation parsing, refusal without the LLM when nothing passes the thresholds.
- Manifest-driven indexing into Qdrant (`rag_papers__te3s_1536__section_v1__dense`) and `pipeline.ask()` with R0 (dense), R1m (in-memory BM25) and R2 (RRF).
- Golden set `data/eval/golden.v1.json`: 40 human-written questions, 8 unanswerable, every quote verbatim, all owner-approved.
- vitest unit tests (offline, `npm test`; real-model tests only with `RUN_INTEGRATION=1`) and `npm run ask`.
- Eval runner (`npm run eval`: retrieve, generate, judge, tune) and report (`npm run report`) with paired-bootstrap CIs; `gemma4:12b-it-qat` judge.

### Changed

- Judge `num_ctx` 8192 → 4096 (owner, after the baseline run; the Step 1 baseline was judged at 8192).
- Score thresholds tuned on dev only: dense 0.30, BM25 8.0 (`2026-12-16-dev-tune-a063672d`). The bio fixture keeps `LEGACY_BM25_MIN_SCORE` 5.5.

### Removed

- The old OpenAI answer path (`generateResponse.js`, `createEmbeddings.js`, `storeEmbedding.js`, `retrieveChunks.js` and the old retriever files).

### Fixed

- REALM's title was lost from its text; `cleanPdfText` now keeps one page-1 line that matches the manifest title.
- `tsconfig.json` `skipLibCheck`, because `unpdf`'s types reference an optional add-on.

### Results (`results/2026-12-16-test-19ebdbff/`, test split)

- EvR@5: R0 0.619, R1m 0.481, R2 0.535. R0 beats R2 (+0.083 [0.007, 0.181]); no other difference is clear.
- R2 answers: citation validity 100%, gold cited 70.8%, 6/6 unanswerable refused, 0/24 false refusals, faithfulness 0.983, correctness 0.604, 0 judge errors.
- Indexing cost $0.00606; a second run cost $0.00 (cache).

## step-0 — 2026-12-15

Prerequisites, plan and the cleaned-up starting code. Includes the history before the tag.

Commits:

- `a6472fb` Initial commit: hybrid RAG baseline and PRD
- `7d15fa5` Rename project to PaperTrail and add CLAUDE.md
- `456b4f4` chore: complete Step 0 prerequisites and add design docs

### Added

- Basic hybrid RAG baseline (dense Qdrant search + BM25, fused with RRF k = 60) and the `eval:bm25` script over 4 bio fixtures.
- `PRD.md` (later moved to `docs/`), `CLAUDE.md`, `docs/STATUS.md` and `docs/SYSTEM_DESIGN.md`.
- Ollama 0.40.22 with `qwen3.5:9b-q4_K_M` (answers, 18.29 tok/s) and `gemma4:12b-it-qat` (judge, 13.45 tok/s). Qdrant Cloud server v1.20.3 noted.
- `.gitignore` entries for corpus data, caches and eval scratch files.

### Changed

- Project renamed to PaperTrail: `src/basic-rag/` became `src/papertrail/`, and the npm package and Qdrant collection were renamed.

### Before the initial commit

A code review of the original basic RAG code; this work is already in `a6472fb`, so git history does not show it as separate changes.

- Central `config.js`, lazy env validation and clients, embedding batching, paths independent of the current folder.
- Retrieval quality: text cleaning, section-aware chunking, stemming and a BM25 minimum score. On the bio fixture BM25 hit@1 went from 6/12 to 7/12 and hit@5 from 9/12 to 11/12.
- Fixes: correct paragraph numbers in citations; idempotent `ensureCollection()`; deterministic point ids instead of `randomUUID`; a grounded prompt with an "I don't know" rule; deduplicated BM25 query terms; the `DOCMENTS_PATH` typo.
