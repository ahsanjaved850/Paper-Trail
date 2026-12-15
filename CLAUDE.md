# CLAUDE.md — PaperTrail

*Ask anything about your documents. Every answer is cited to the page.*

PaperTrail is a portfolio RAG project: hybrid retrieval with citations, backed by measured evaluation. The full plan is in [docs/PRD.md](docs/PRD.md). This file covers how to work in the repo and what has been done so far. **Last updated: 2026-12-15.**

## Hard rules

- **Never read, print or edit `.env`.** It holds real keys (`OPENAI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`). Only `.env.example`, with blank values, is committed.
- **No paid LLM calls.** OpenAI embeddings (`text-embedding-3-small`) are the only paid API the owner has approved. Answers and the eval judge will run on local Ollama models.
- **Ask before running anything that touches the network or costs money**: `npm run index` (OpenAI embeddings plus Qdrant writes), `npm run ask`, and `npm run data:download` (arXiv). Until task C1 lands, `ask` still runs the old pipeline, which calls the OpenAI Responses API for the answer: a paid LLM call. Local Ollama calls are free.
- **Commit and push only when the owner says so.** Before committing, check that `.env` isn't staged and scan the staged files for hardcoded keys.
- **Parallel work only in waves, on separate files.** Several terminals may work at once only on tasks from the same wave of a plan such as [docs/STEP1_PLAN.md](docs/STEP1_PLAN.md), and each edits only the files its task owns. Verify the whole wave (typecheck, tests, the wave's checks) before the next wave starts. Never let two agents edit the same file. Without such a plan, work in sequence.
- Keep the owner's personal details out of anything sent to outside services (User-Agents, URLs, payloads).

## Commands

```bash
npm install
npm run typecheck   # tsc --noEmit over src/, scripts/, test/ (allowJs + checkJs, strict: false)
npm test            # vitest, offline (test/**/*.test.js); one file: npx vitest run test/<file>
npm run eval:bm25   # local BM25 eval: hit@1 / hit@5 plus off-topic checks; no network
npm run index       # PAID + network: embed the docs and upsert them into Qdrant
npm run ask         # PAID + network until C1: the example question in src/papertrail/query.js
```

Also working: `npm run data:download` (network: arXiv; re-runs make 0 requests), `npm run spend` (ledger total), `npm run eval:validate [-- --schema-only] [--min-reviewed 40]`, `npm run ingest:stats` (offline: PDFs → `data/text/`, chunk stats, embedding cost estimate). Not written yet: `eval` and `report` (D). Run `node --check <file>` for a quick syntax check.

## Stack

- Node v26, ESM (`"type": "module"`), plain JavaScript type-checked by TypeScript 7 (`tsconfig.json`: `noEmit`, `strict: false`).
- `openai` 7.x for embeddings (and, until C1, the old answer path), `@qdrant/js-client-rest` 1.20 on Qdrant Cloud's free tier, `dotenv`, `ollama` (local LLMs), `unpdf` (PDF text), `zod` (structured output), `gpt-tokenizer` (token counts). Dev: `typescript` 7, `vitest` 5.
- Machine: Apple M4, 16 GB. Ollama 0.40.22 installed, with `qwen3.5:9b-q4_K_M` and `gemma4:12b-it-qat` pulled (speeds in [docs/STATUS.md](docs/STATUS.md)). Docker is not installed (it isn't needed).

## Layout

```
src/papertrail/         the pipeline (renamed from src/basic-rag/ on 2026-12-15)
  config.js             every constant: paths, collection naming, models, prices, chunking, retrieval and eval knobs
  env.js, clients.js    lazy per-provider env validation (loads <root>/.env) and lazy OpenAI/Qdrant clients
  types.js              shared JSDoc shapes (Paper, PreparedChunk, RankedResult, providers, Citation, Trace, GoldenItem)
  ingest/normalizeText.js   the one text normaliser (NFKC, quotes, dashes, whitespace, de-hyphenation, match index)
  loadDocument.js → cleanText.js → chunkingDoc.js → prepareChunks.js     shared chunk preparation
  createEmbeddings.js, storeEmbedding.js, index.js                        indexing
  retrieveChunks.js (dense), retrieveBM25.js, rrf.js, buildContext.js,
  generateResponse.js, query.js                                           querying
  tokenizeText.js       tokenizer and small stemmer used by BM25
  eval/bm25Eval.js      local BM25 eval
src/docs/*.txt          4 Wikipedia bios: the temporary corpus, to be replaced by 20 RAG papers
src/qdrant_demo/*.ts    old, unrelated demo (PRD Q8: delete or move it)
test/                   vitest unit tests (offline)
docs/PRD.md             the plan: requirements, steps, acceptance checks
docs/STATUS.md          per-step log: done, not done, known issues, measured model speeds
docs/SYSTEM_DESIGN.md   target architecture: components, data model, flows, interfaces, budgets
docs/STEP1_PLAN.md      Step 1 split into waves of parallel tasks, with the files each task owns
```

## How the pipeline works (rules to keep)

This section describes **today's baseline** over the 4 bios. Until task C1 lands it is what `index`, `ask` and `eval:bm25` run; the target paper pipeline is in [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md). The rules in the last four bullets carry over unchanged.

- **Indexing:** load → clean (strip Wikipedia clutter) → section-aware chunking (merge chunks under 150 chars, split chunks over 1500) → embed in batches of 100 → upsert to Qdrant.
- **Querying:** dense Qdrant search (top 20, cosine ≥ 0.25) and in-memory BM25 (top 20, score ≥ 5.5) → RRF (k = 60) → top 5 → answer citing file path and paragraph, or exactly "I don't know".
- **One `prepareChunks()` feeds both retrievers.** RRF matches results by `filePath#paragraphIndex`, so the dense and BM25 sides must produce the same chunk list. Never chunk differently for one side.
- **Point ids are deterministic:** sha256 of `filePath` plus index, formatted as a UUID. Re-indexing overwrites points instead of duplicating them. If chunking changes and the chunk count shrinks, delete the collection before re-indexing.
- **`searchText`** is `"Title — Section: text"`, used for embedding and for BM25. The payload is `{text, filePath, paragraphIndex, section, title}`. `filePath` is project-relative (`src/docs/x.txt`).
- **Paths come from `import.meta.url`, never `process.cwd()`.** Scripts work from any folder.
- **Env and clients are lazy.** Importing modules must not need keys, so BM25 and the eval run without `.env`.
- The BM25 index is built once and cached. `BM25_MIN_SCORE` and `DENSE_SCORE_THRESHOLD` are tuned values: see the comments in `config.js` and re-measure when the corpus changes.

## Work done so far

1. **Code review** of the original basic RAG code: 4 review dimensions, each finding checked by an adversarial verifier. Fixes went in as 4 sequential steps, each verified before the next began:
   - **Bugs:** correct paragraph numbers in citations; idempotent `ensureCollection()` instead of an unconditional create; deterministic point ids instead of `randomUUID`; a grounded prompt ("I don't know" rule, citations); deduplicated query terms in BM25.
   - **Cleanup:** typo fix (`DOCMENTS_PATH`), dead code removed, RRF constant k = 60, JSDoc, npm scripts, `tsconfig`, README, `.env.example`.
   - **Robustness and config:** central `config.js`, lazy env and clients, embedding batching, per-file error handling with a non-zero exit code, cached BM25 index, paths independent of the current folder.
   - **Retrieval quality:** text cleaning, section-aware chunking, stemming, BM25 min score, the `eval:bm25` script. BM25 hit@1 went from 6/12 to 7/12 and hit@5 from 9/12 to 11/12. Off-topic questions mostly return nothing now. Chunks went from 301 to 270.
2. **PRD.md written** (2026-12-15), with research on the stack, the papers and the evaluation method, then reviewed and revised. CV bullet templates were removed at the owner's request.
3. **Named PaperTrail.** GitHub repo `ahsanjaved850/Paper-Trail`. Local folder renamed to `~/Desktop/Paper-Trail`. Code folder, npm name and Qdrant collection all renamed to `papertrail`, and `.DS_Store` added to `.gitignore`.
4. **Step 0 finished** (2026-12-15): Ollama 0.40.22 with the two models, speeds measured, Qdrant v1.20.3 noted, `.gitignore` entries. `PRD.md` moved to `docs/`. Added `docs/STATUS.md` (per-step log), `docs/SYSTEM_DESIGN.md` (target architecture) and `docs/STEP1_PLAN.md` (Step 1 as waves).
5. **Step 1, Wave 0** (foundation: deps, config, env, `types.js`, normaliser) and **Wave A** (A1 dataset + 20 PDFs downloaded, A2 embeddings/cache/spend, A3 Ollama provider, A4 eval metrics) done and verified. **Wave B** (B1 PDF ingest + `section_v1` chunking: 1,091 chunks, embedding ≈ $0.006; B2 judge + generation checks, real gemma judge verified without swapping) done and verified. Details per task in [docs/STATUS.md](docs/STATUS.md).
6. **Commits on `main`:** `a6472fb` initial · `7d15fa5` rename · `456b4f4` Step 0 (tag `step-0`) · `9f2b7c7` Wave 0 · `4cac2e6` Wave A. All pushed.

**Never verified:** indexing, Qdrant writes, dense retrieval and the full `ask` pipeline have not run on papers yet (task C1, paid ~$0.01). Ollama generation is verified (A3's real-call tests). No paper collection exists in Qdrant yet.

## Closing a wave (coordinator terminal)

When the parallel terminals of a wave report done, one terminal (the coordinator) closes the wave:

1. `git status`: every changed file belongs to the task that owns it (STEP1_PLAN "Owns" lists).
2. `npm run typecheck`, `npm test`, `RUN_INTEGRATION=1 npx vitest run test/ollama.test.js` (real local Ollama, free), `npm run eval:bm25` (must stay hit@1 7/12, hit@5 11/12 until C1 changes retrieval).
3. Each task's own checks from STEP1_PLAN. Anything networked or paid waits for the owner's OK.
4. Record results in `docs/STATUS.md`, mark the wave done in STEP1_PLAN and in "Next steps" below.
5. Ask the owner, then commit and push. Before committing: no `.env`, PDFs, `data/text|chunks/` or `.cache/` staged; scan the staged diff for keys (`sk-`, `eyJ…`, `api_key=…`), the Qdrant cluster URL, the owner's email and username, and local `/Users/` paths.
6. Unload idle Ollama models (`ollama stop <tag>`) so memory is free for the next wave.

## Decisions

| Area | Decision |
|---|---|
| Embeddings | OpenAI `text-embedding-3-small`, 1536-d (Q3, whether to use `-large`, is still open) |
| Answer model | Ollama `qwen3.5:9b-q4_K_M`, `think: false`. Measured 18.29 tok/s, memory pressure green (Q1 settled) |
| Judge model | Ollama `gemma4:12b-it-qat`: a different family from the generator and larger than it. Measured 13.45 tok/s, memory pressure briefly yellow (Q2 settled). Fallback `gemma4:e4b-it-qat` if pressure stays yellow during the first Step 1 judge run |
| Vector DB | Qdrant Cloud free tier, existing cluster (confirmed active), server v1.20.3: native RRF with `k`, weighted RRF and server-side BM25 all available |
| Corpus | 20 arXiv papers about RAG (listed in PRD §7.2); PDFs stay out of git |
| Out of scope | RAGFlow, a TypeScript migration, deployment, demo video, blog |
| Delivery | 4 steps (PRD §9). About 12–13 h in total, so Steps 3–4 may carry over to the next day |
| Step 1 workflow | Waves of parallel terminals (STEP1_PLAN), one commit per verified wave instead of one per step; tag `step-1` at the end |
| Chunking | `section_v1`: paragraphs labelled with their section heading, 150–1,500 chars, no overlap, references cut, appendices kept, page spans and char offsets per chunk. Fixed-size CH2/CH3 only as stretch comparisons |
| Docs | No separate database or API design docs: the Qdrant data model is in SYSTEM_DESIGN §4/§9, and API error shapes, status codes and examples get added to SYSTEM_DESIGN §8 in Step 3 |
| Memory | One Ollama model loaded at a time; close Chrome during judge runs; unload idle models |
| Golden set gate | The eval refuses to run until all 40 questions are owner-approved (`--min-reviewed`, `GOLDEN_MIN_REVIEWED = 40`). A4's strict schema rules kept (cross-paper ≥ 2 papers, key facts + quote, unknown fields rejected) |

**Open:** whether the demo stays a fixed set of 20 papers or the UI gets PDF upload (the tagline suggests "any documents"). The remaining open questions are in PRD §12.

## Next steps

- **Step 0: done.** Committed as `456b4f4`, tagged `step-0` and pushed. Details in [docs/STATUS.md](docs/STATUS.md).
- **Step 1:** Ollama answers, the PDF dataset, a golden test set, the full baseline eval (PRD §9, Step 1). Run it as the waves in [docs/STEP1_PLAN.md](docs/STEP1_PLAN.md): 0 (foundation) → A (4 parallel tasks) → B (2) → C (2) → D (eval run), with a commit after each verified wave. **Waves 0, A and B are done** (PDFs in `data/pdfs/`, cleaned text in `data/text/`); Wave C (C1 integration, paid ~$0.01; C2 golden set, then ~60 min owner review) is next.
- **Steps 2–4:** retrieval upgrades and ablation table → API and UI → presentation.

Each step in PRD §9 has MUST/SHOULD/STRETCH items, acceptance checks you can run, and its own commit.
