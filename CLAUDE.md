# CLAUDE.md — PaperTrail

*Ask anything about your documents. Every answer is cited to the page.*

PaperTrail is a portfolio RAG project: hybrid retrieval with citations, backed by measured evaluation. The full plan is in [docs/PRD.md](docs/PRD.md). This file covers how to work in the repo and what has been done so far. **Last updated: 2026-12-16 (Step 4 done, web page redesigned, README follow-ups).**

## Hard rules

- **Never read, print or edit `.env`.** It holds real keys (`OPENAI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`). Only `.env.example`, with blank values, is committed.
- **No paid LLM calls.** OpenAI embeddings (`text-embedding-3-small`) are the only paid API the owner has approved. Answers and the eval judge will run on local Ollama models.
- **Ask before running anything that touches the network or costs money**: `npm run index -- --yes` (OpenAI embeddings plus Qdrant writes; $0.00 when everything is cached), `npm run ask` (one tiny paid query embedding plus a Qdrant search), `npm run data:download` (arXiv), any read of Qdrant (including `npm run qdrant:cleanup`, even as a dry run), `npm run models:download` (Hugging Face, about 280 MB) and `npm install` of a new package. `npm run index -- --dry-run` makes no API or Qdrant call and needs no approval. Local Ollama calls are free.
- **Commit and push only when the owner says so.** Before committing, check that `.env` isn't staged and scan the staged files for hardcoded keys.
- **Parallel work only in waves, on separate files.** Several terminals may work at once only on tasks from the same wave of a plan such as [docs/STEP4_PLAN.md](docs/STEP4_PLAN.md) (Steps 1–3 used [docs/STEP3_PLAN.md](docs/STEP3_PLAN.md), [docs/STEP1_PLAN.md](docs/STEP1_PLAN.md) and [docs/STEP2_PLAN.md](docs/STEP2_PLAN.md)), and each edits only the files its task owns. Verify the whole wave (typecheck, tests, the wave's checks) before the next wave starts. Never let two agents edit the same file. Without such a plan, work in sequence.
- **Never fill in results that were not measured.** Every score in `results/` comes from a real run; never copy scores from another run, even when they are expected to match (the owner asked once during 0R; refused, the run finished and matched on its own).
- Keep the owner's personal details out of anything sent to outside services (User-Agents, URLs, payloads).

## Commands

```bash
npm install
npm run typecheck   # tsc --noEmit over src/, scripts/, test/ (allowJs + checkJs, strict: false)
npm test            # vitest, offline (test/**/*.test.js); one file: npx vitest run test/<file>
npm run eval:bm25   # local BM25 eval: hit@1 / hit@5 plus off-topic checks; no network
npm run index -- --dry-run   # offline: chunk the 20 papers, print the embedding cost estimate
npm run index -- --yes       # PAID + network: embed (cached after the first run) and upsert into Qdrant
npm run ask -- "<question>" [--config R0|R1m|R2] [--json]   # PAID (tiny) + network + local Ollama
```

Also working: `npm run data:download` (network: arXiv; re-runs make 0 requests), `npm run spend` (ledger total), `npm run eval:validate [-- --schema-only] [--min-reviewed 40]`, `npm run ingest:stats` (offline: PDFs → `data/text/`, chunk stats, embedding cost estimate), `npm run eval -- --config <R0|R1m|R2> --split <dev|test> [--phase retrieve|generate|judge|tune]` (retrieve is networked and makes tiny paid calls, cached after the first run; generate and judge run on local Ollama only; `tune` and threshold overrides refuse `--split test`), and `npm run report [-- --run <runId>]` (renders `results/<runId>/results.md`). Step 2 scripts: `models:download` (network, Hugging Face), `qdrant:cleanup [-- --dry-run|--yes]` (Qdrant read; only the owner runs `--yes`), `eval:spotcheck -- --export --run <id> [--config <id>] [--blind] [--force]` (offline) and `npm run index -- --collection <dense|hybrid name>` (since Wave A); `eval:ablation -- --split <dev|test> [--configs …] [--dry-run]` (since Wave B; networked unless every phase file is up to date). `npm run eval` and `npm run ask` accept R0, R1m, R2, R1q, R2n, R2-t, R3, R4; `--phase` takes comma lists such as `generate,judge`. Step 3: `npm run serve` / `npm run dev` (the API + page on 127.0.0.1:3000; networked like `ask`; needs the hybrid collection and the reranker model), `npm run test:integration` (= `RUN_INTEGRATION=1 vitest run`). Run `node --check <file>` for a quick syntax check.

## Stack

- Node v26, ESM (`"type": "module"`), plain JavaScript type-checked by TypeScript 7 (`tsconfig.json`: `noEmit`, `strict: false`).
- `openai` 7.x for embeddings only, `@qdrant/js-client-rest` 1.20 on Qdrant Cloud's free tier, `dotenv`, `ollama` (local LLMs), `unpdf` (PDF text), `zod` (structured output), `gpt-tokenizer` (token counts), `fastify` 5 + `@fastify/static` 11 (Step 3 API; pino logs), `@huggingface/transformers` 4.3.2 (Step 2 reranker, local; npm skipped its `onnxruntime-node` install script, which is harmless on macOS because the arm64 binary ships in the package). Dev: `typescript` 7, `vitest` 5.
- Machine: Apple M4, 16 GB. Ollama 0.40.22 installed, with `qwen3.5:9b-q4_K_M` and `gemma4:12b-it-qat` pulled (speeds in [docs/STATUS.md](docs/STATUS.md)). Docker is not installed (it isn't needed).

## Layout

```
src/                    the pipeline (was src/basic-rag/, then src/papertrail/; flattened into src/ on 2026-12-16)
  config.js             every constant: paths, collection naming, models, prices, chunking, retrieval and eval knobs
  env.js, clients.js    lazy per-provider env validation (loads <root>/.env) and lazy OpenAI/Qdrant clients
  types.js              shared JSDoc shapes (Paper, PreparedChunk, RankedResult, providers, Citation, Trace, GoldenItem)
  ingest/               manifest.js, loadPdf.js → cleanPdfText.js → chunkPaper.js; normalizeText.js (the one normaliser)
  prepareChunks.js      paper mode (loadPaperChunks, feeds both retrievers) and .txt mode (bios, eval:bm25 only)
  providers/            embedding/ (OpenAI + cache + spend guard), llm/ (Ollama), rerank/ (Step 2, A2)
  spendGuard.js, cache.js   spend ledger and caps; JSONL disk cache
  store/qdrantStore.js  collection create/validate, payload indexes, per-paper delete + upsert
  retrieval/            dense.js, bm25Memory.js (papers and bios), rrf.js; Step 2 adds sparseEncoder.js (A1), rewrite.js (A3), sparse.js + hybrid.js (B1)
  buildContext.js, citations.js, prompts/   numbered context, citation parsing, versioned prompts
  pipeline.js           ask() and retrieve() (for the eval), resolveConfig(), configHash()
  index.js, query.js    `npm run index` and `npm run ask`
  server/               app.js (Fastify routes, queue, logging), errors.js (ApiError codes, secret redaction), serve.js (`npm run serve`)
  tokenizeText.js       tokenizer and small stemmer used by BM25
  eval/                 golden schema + validation, metrics, judge/, run.js (eval), report.js (report), bm25Eval.js
  loadDocument.js, cleanText.js, chunkingDoc.js   the bio fixtures' chunking (chunkingDoc helpers are reused by chunkPaper)
public/                 the web page: index.html, app.js (DOM), render.js (pure helpers, unit-tested), styles.css; textContent only
.github/workflows/ci.yml  CI: npm ci, typecheck, test, eval:validate --schema-only, eval:bm25 (no secrets)
scripts/                download-papers.js, ingest-stats.js, spend.js, models-download.js, qdrant-cleanup.js
data/                   papers.manifest.json (committed); pdfs/, text/ (gitignored); eval/golden.v1.json
results/<runId>/        eval outputs (summary.json, per_question.jsonl, results.md); tmp/ is gitignored
qdrant_demo/*.ts        old, unrelated demo, moved out of src/ by the owner (PRD Q8 resolved); still type-checked
qdrant_demo/docs/*.txt  4 Wikipedia bios: offline fixture for eval:bm25 only
test/                   vitest unit tests (offline)
docs/PRD.md             the plan: requirements, steps, acceptance checks
docs/STATUS.md          per-step log: done, not done, known issues, measured model speeds
docs/SYSTEM_DESIGN.md   target architecture: components, data model, flows, interfaces, budgets
docs/STEP1_PLAN.md      Step 1 split into waves of parallel tasks, with the files each task owns (done)
docs/STEP2_PLAN.md      Step 2 split the same way: hybrid in Qdrant, reranker, ablation (done)
docs/STEP3_PLAN.md      Step 3 split the same way: API, web page, tests, CI (done)
docs/STEP4_PLAN.md      Step 4: README rewrite with generated numbers, STATUS final, CHANGELOG
```

## How the pipeline works (rules to keep)

The paper pipeline since C1 (full design in [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md)):

- **Indexing** (`index.js`, manifest-driven): PDF → `cleanPdfText` → `chunkPaper` (`section_v1`) → embed through the cache and spend guard → `qdrantStore`: per paper, delete its points, then upsert in batches of ≤ 256. Collection `rag_papers__te3s_1536__section_v1__dense` (named `dense` vector, cosine; model, dim and chunker are checked on every reuse). 20 papers → 1,091 points.
- **Querying** (`pipeline.ask`): Ollama `health()` first → retrieve per config (R0 dense only, R1m in-memory BM25 only, R2 hybrid, defined in `pipeline.js` `RETRIEVAL_CONFIGS`: dense top 20 with cosine ≥ 0.30 plus in-memory BM25 top 20 with score > 8.0, RRF k = 60) → if nothing passes the thresholds, refuse **without** calling the LLM → `buildContext(top 5)` → `generate` (qwen, JSON) → `citations` → `{answer, citations, refused, ranked, trace}`. The refusal is exactly `REFUSAL_SENTENCE`.
- **One chunk list feeds both retrievers.** Dense and BM25 both get their chunks from `loadPaperChunks()`, and RRF matches results by `chunkId`. Never chunk differently for one side.
- **Point ids are content hashes:** `chunkId` = sha256(paperId | chunker | text) as a UUID. Same text, same id; the per-paper delete before upsert removes stale chunks, so no manual collection delete is needed when chunking changes.
- **`searchText`** is `"Title — Section: text"` (title from the manifest), used for embedding and BM25. The payload (no searchText) holds `chunkId, paperId, arxivId, title, year, section, pageStart, pageEnd, charStart, charEnd, text, chunkerVersion`.
- **The bios** in `qdrant_demo/docs/` are only an offline fixture for `eval:bm25` (`.txt` mode, `filePath#paragraphIndex` ids); its numbers must stay hit@1 7/12, hit@5 11/12.
- **Paths come from `import.meta.url`, never `process.cwd()`.** Scripts work from any folder.
- **Env and clients are lazy.** Importing modules must not need keys, so BM25 and the eval run without `.env`.
- The BM25 index is built once per process (about 1.7 s for the papers; counted in total time, not in the retrieve timing). `BM25_MIN_SCORE` (8.0) and `DENSE_SCORE_THRESHOLD` (0.30) were tuned on the dev split in Wave D (`results/2026-12-16-dev-tune-a063672d/`). The bio fixture keeps its own `LEGACY_BM25_MIN_SCORE` (5.5). Re-tune on dev only, never on test, when the corpus, chunker or golden set changes.

## Work done so far

1. **Code review** of the original basic RAG code: 4 review dimensions, each finding checked by an adversarial verifier. Fixes went in as 4 sequential steps, each verified before the next began:
   - **Bugs:** correct paragraph numbers in citations; idempotent `ensureCollection()` instead of an unconditional create; deterministic point ids instead of `randomUUID`; a grounded prompt ("I don't know" rule, citations); deduplicated query terms in BM25.
   - **Cleanup:** typo fix (`DOCMENTS_PATH`), dead code removed, RRF constant k = 60, JSDoc, npm scripts, `tsconfig`, README, `.env.example`.
   - **Robustness and config:** central `config.js`, lazy env and clients, embedding batching, per-file error handling with a non-zero exit code, cached BM25 index, paths independent of the current folder.
   - **Retrieval quality:** text cleaning, section-aware chunking, stemming, BM25 min score, the `eval:bm25` script. BM25 hit@1 went from 6/12 to 7/12 and hit@5 from 9/12 to 11/12. Off-topic questions mostly return nothing now. Chunks went from 301 to 270.
2. **PRD.md written** (2026-12-15), with research on the stack, the papers and the evaluation method, then reviewed and revised. CV bullet templates were removed at the owner's request.
3. **Named PaperTrail.** GitHub repo `ahsanjaved850/Paper-Trail`. Local folder renamed to `~/Desktop/Paper-Trail`. Code folder, npm name and Qdrant collection all renamed to `papertrail`, and `.DS_Store` added to `.gitignore`.
4. **Step 0 finished** (2026-12-15): Ollama 0.40.22 with the two models, speeds measured, Qdrant v1.20.3 noted, `.gitignore` entries. `PRD.md` moved to `docs/`. Added `docs/STATUS.md` (per-step log), `docs/SYSTEM_DESIGN.md` (target architecture) and `docs/STEP1_PLAN.md` (Step 1 as waves).
5. **Step 1, Wave 0** (foundation: deps, config, env, `types.js`, normaliser) and **Wave A** (A1 dataset + 20 PDFs downloaded, A2 embeddings/cache/spend, A3 Ollama provider, A4 eval metrics) done and verified. **Wave B** (B1 PDF ingest + `section_v1` chunking: 1,091 chunks, embedding ≈ $0.006; B2 judge + generation checks, real gemma judge verified without swapping) done and verified. **Wave C** (C1 integration: manifest-driven index into Qdrant for $0.00606, `pipeline.ask()` with R0/R1m/R2, old OpenAI answer path deleted; C2: 40 golden questions, validator PASS, owner-approved) done. Details per task in [docs/STATUS.md](docs/STATUS.md).
6. **Step 1, Wave D** (2026-12-16): `eval/run.js` and `eval/report.js`. Thresholds tuned on dev (dense 0.30; BM25 8.0, chosen by the owner over 11, which cut 3 dev gold chunks). Test baseline in `results/2026-12-16-test-19ebdbff/`, n_ret 24, n_gen 30: EvR@5 R0 0.619 / R1m 0.481 / R2 0.535. R0 beats R2 on EvR@5 (paired-bootstrap CI excludes 0); no other difference is clear. R2 answers: citation validity 100%, gold cited 70.8%, 6/6 unanswerable refused, 0/24 false refusals, faithfulness 0.983, correctness 0.604, 0 judge errors, E2E p50 13 s.
7. **Step 1 signed off and repo reorganised** (2026-12-16): the owner checked everything in Step 1. The judge got `num_ctx` 4096 (owner). The owner moved the old demo and the 4 bios to a top-level `qdrant_demo/`, and `src/papertrail/*` was flattened into `src/` (git renames; `PROJECT_ROOT` is now `../`; `DOCUMENTS` reads `qdrant_demo/docs/`).
8. **Step 2 done and signed off** (Waves 0, A, B, C) (2026-12-16, committed as `d60cb24`): [docs/STEP2_PLAN.md](docs/STEP2_PLAN.md) written. **0.0** installed `@huggingface/transformers`, added the Step 2 constants (`HYBRID_COLLECTION`, `RERANKER_MODEL`/`RERANKER_DTYPE` q8, `RERANK_TOP_N` 20, `RERANK_MIN_SCORE` null until Wave C, `MULTI_QUERY_N` 3, `SPARSE_ENCODER_VERSION`, `MODELS_DIR`, `QDRANT_PROTECTED_COLLECTIONS`, `REWRITE_PROMPT_VERSION`), the types (`RerankerProvider`, `QueryRewriter`, `SparseVector`, `fusedScore`/`rerankScore` on `RankedResult`) and the 4 npm scripts. Checks: typecheck 0, 446 passed / 4 skipped, eval:bm25 7/12, 11/12. **0R** re-judged R2 on test at judge `num_ctx` 4096 (`results/2026-12-16-test-r2-judge4096/`, $0): identical scores and verdicts on all 30 questions (faithfulness 0.983, correctness 0.604, 0 judge errors); only the wording changed in 2 of 48 judge calls. The Step 1 judge numbers stand. **Wave A** (2026-12-16): A1 `sparseEncoder.js` (BM25-TF values, fnv1a32 indices, Qdrant applies IDF; avgdl 123.55, 8,845 terms, 0 collisions, same top 20 as R1m offline for all 44 probes) and the hybrid collection `rag_papers__te3s_1536__section_v1__hybrid` (1,091 points, dense + sparse, $0); A2 reranker provider (raw **logit** scores, p50 1,575 ms for 20 passages, ~2 GB while loaded, works offline around a transformers 4.3.2 cache bug); A3 multi-query rewriter (qwen, 4–8 s per question); A4 `qdrant:cleanup` (A2.7 dry run: 3 collections, nothing to delete) and `eval:spotcheck` (CSV, `--blind`, `--force`). Checks: typecheck 0, 617 passed / 6 skipped, integration rerank 34/34, rewrite + ollama 63/63, eval:bm25 7/12, 11/12. **Wave B** (2026-12-16, committed as `9e55cb4`): B1 added configs R1q, R2n (one Qdrant query, dense + sparse prefetches, `{rrf: {k: 60}}`), R2-t, R3 (rerank the top 20) and R4 (+3 rewrites), and the replay contract `ask(question, {config, retrieved})`; R0/R1m/R2 hashes unchanged. B2 added R3/R4 replay in the eval, `--phase tune --config R3` (sweeps `RERANK_MIN_SCORE` on the logit scale, dev only), `eval:ablation` and 58 eval tests; a run that loads the reranker stops before generate/judge and prints the follow-up command. Checks: typecheck 0, 737 passed / 7 skipped, integration 153/153, eval:bm25 7/12, 11/12, a dry ablation reproduces the Step 1 table exactly.
9. **Step 3 done and signed off** (2026-12-16; [docs/STEP3_PLAN.md](docs/STEP3_PLAN.md)): local Fastify API (`POST /api/ask`, `GET /api/chunks/:id`, `GET /api/configs`, `GET /healthz`) and a plain web page in `public/` where every `[n]` opens the cited passage; 36 new tests (902 offline, plus 226 with `RUN_INTEGRATION=1`); the suite passes in a fresh clone with the network blocked; GitHub Actions CI on every push. Live checks A3.1–A3.9 pass, including the owner's browser checklist.
10. **Step 4 done** (2026-12-16; [docs/STEP4_PLAN.md](docs/STEP4_PLAN.md)): README rewritten in the PRD's 12 sections with a results block generated by `npm run report:readme` and every result number checked by `npm run check:numbers` (112 of 112 traced); STATUS finalised; `CHANGELOG.md`; ISC `LICENSE`; the clean-copy quick start (arXiv download + offline dry run) passes. Screenshot and human labels for the judge are left for later (owner). Afterwards the owner had the README's Limitations bullet on judge validation removed (the caveat stays in Evaluation method).
11. **Web page redesign** (2026-12-16, after `step-4`): starter questions (one off-topic, to show the refusal), Ask button inside the question box, progress bar, answer card that repeats the question, refusal callout, two-line source cards, a time-per-stage bar with token counts, collapsible config picker, `/` shortcut. Same safety rules; 4 new UI tests (965 passed / 7 skipped). Checked with headless Chrome against a mock API and by the owner on the live server.
12. **README follow-ups** (2026-12-16, owner): the Screenshot section was dropped (no `docs/screenshot.png`); the roadmap now lists PDF upload and `text-embedding-3-large` (plus fixed-size chunkers) as "planned for the next version", with deployment, eval work and TypeScript as "later"; Evaluation method gained a **human spot-check** bullet (the owner's hand check of 10 answers: R2 q007, q015, q022, q024, q030 in Step 1; R3 q001, q007, q019, q020, q037 in Step 2; all correct), stated as a spot-check, not a validation of the judge. The owner also had the answers reviewed by a second LLM (Fable 5.2) outside the pipeline; no verdicts were saved, so the README does not report it, and it must never be described as human judgement.
13. **Commits on `main`:** `a6472fb` initial · `7d15fa5` rename · `456b4f4` Step 0 (tag `step-0`) · `9f2b7c7` Wave 0 · `4cac2e6` Wave A · `f4129a7` Wave B · `0a07731` Wave C · `3917103` threshold measurements (docs) · `1bebd11` Wave D, Step 1 complete (tag `step-1`) · `9f0d3af` flatten `src/papertrail` into `src/`, move the demo to `qdrant_demo/`, Step 1 sign-off docs · `d60cb24` Step 2 Waves 0 and A · `9e55cb4` Step 2 Wave B · `920b718` Step 2 Wave C, Step 2 complete (tag `step-2`) · `1bb942f` Step 3 Waves 0 and A · `30f8c07` Step 3 Wave B (tag `step-3`) · `ead9f2c` Step 4 README and evaluation write-up · `af31734` README Limitations edit (tag `step-4`) · `64d3a3e` web page redesign · `0fdd6b1` CLAUDE.md and CHANGELOG for the redesign · `6bfcc8c` README human spot-check, next-version roadmap, no screenshot · the CLAUDE.md update for those. All pushed.

**Total spend so far:** $0.0061091 (`npm run spend`; Step 2 Wave C added $0.000028 for R4 rewrites; the Step 3 live checks and the post-Step 4 page checks a few tiny query embeddings). Judge runs keep memory pressure yellow for most of the run (swap peaks at about 12.5 GB) whatever `num_ctx` is; that slows them but does not change outputs.

## Closing a wave (coordinator terminal)

When the parallel terminals of a wave report done, one terminal (the coordinator) closes the wave:

1. `git status`: every changed file belongs to the task that owns it (the current plan's "Owns" lists: STEP4_PLAN now).
2. `npm run typecheck`, `npm test`, `RUN_INTEGRATION=1 npx vitest run test/ollama.test.js` (real local Ollama, free), `npm run eval:bm25` (must stay hit@1 7/12, hit@5 11/12: the bio fixture never changes).
3. Each task's own checks from the plan. Anything networked or paid waits for the owner's OK.
4. Record results in `docs/STATUS.md`, mark the wave done in the plan and in "Next steps" below.
5. Ask the owner, then commit and push. Before committing: no `.env`, PDFs, `data/text|chunks/` or `.cache/` staged; scan the staged diff for keys (`sk-`, `eyJ…`, `api_key=…`), the Qdrant cluster URL, the owner's email and username, and local `/Users/` paths.
6. Unload idle Ollama models (`ollama stop <tag>`) so memory is free for the next wave.

## Decisions

| Area | Decision |
|---|---|
| Embeddings | OpenAI `text-embedding-3-small`, 1536-d (Q3, whether to use `-large`, is still open) |
| Answer model | Ollama `qwen3.5:9b-q4_K_M`, `think: false`. Measured 18.29 tok/s, memory pressure green (Q1 settled) |
| Judge model | Ollama `gemma4:12b-it-qat`: a different family from the generator and larger than it. Measured 13.45 tok/s, memory pressure briefly yellow (Q2 settled). Kept after Wave D, although pressure stayed yellow for 94% of the judge run (deterministic, so it only slows the run). `num_ctx` 4096 (owner, 2026-12-16): R2 re-judged at 4096 in Step 2 Wave 0 with identical scores. Fallback `gemma4:e4b-it-qat` (not pulled) only if judge runs get too slow |
| Vector DB | Qdrant Cloud free tier, existing cluster (confirmed active), server v1.20.3: native RRF with `k`, weighted RRF and server-side BM25 all available. The old `items` and `testData` collections stay (owner, 2026-12-16): never delete them unless asked |
| Corpus | 20 arXiv papers about RAG (listed in PRD §7.2); PDFs stay out of git |
| Out of scope | RAGFlow, a TypeScript migration, deployment, demo video, blog |
| Delivery | 4 steps (PRD §9). About 12–13 h in total, so Steps 3–4 may carry over to the next day |
| Step workflow | Waves of parallel terminals (STEP1_PLAN, STEP2_PLAN), one commit per verified wave instead of one per step; tag `step-N` at the end of each step |
| Reranker (Step 2) | `Xenova/bge-reranker-base` q8 through `@huggingface/transformers` (PRD D11, 1.47 s for 20 passages); R3 reranks the whole fused top 20, the top 5 go to the LLM; `RERANK_MIN_SCORE` is tuned on dev in Wave C |
| Qdrant cleanup | `npm run qdrant:cleanup` only considers `rag_papers__*` collections other than the dense and hybrid ones; `items` and `testData` are protected (`QDRANT_PROTECTED_COLLECTIONS`). Dry run by default; only the owner runs `--yes` |
| Chunking | `section_v1`: paragraphs labelled with their section heading, 150–1,500 chars, no overlap, references cut, appendices kept, page spans and char offsets per chunk. Fixed-size CH2/CH3 only as stretch comparisons |
| Docs | No separate database or API design docs: the Qdrant data model is in SYSTEM_DESIGN §4/§9, and API error shapes, status codes and examples get added to SYSTEM_DESIGN §8 in Step 3 |
| Memory | One Ollama model loaded at a time; close Chrome during judge runs; unload idle models |
| Score thresholds | Dense 0.30, BM25 8.0: "tuned on dev, 2026-12-16-dev-tune-a063672d". The owner chose BM25 8.0 over 11 because 8.0 keeps every dev gold chunk; 3 of the 7 off-topic probes still reach the LLM, which refuses them. Tune on **dev only**, never test |
| Refusal test question | Off-topic questions such as sourdough baking, not "What is the capital of France?": GraphRAG's appendix F.2 answers that one ("Paris") |
| Judge reporting | The README says the judge is not yet validated against human labels; the only human evidence is the owner's 10-answer spot-check. A second judge's agreement may be reported only from a committed per-question verdict file, computed by script; an LLM check is never described as human (owner asked once; declined) |
| Golden set gate | The eval refuses to run until all 40 questions are owner-approved (`--min-reviewed`, `GOLDEN_MIN_REVIEWED = 40`). A4's strict schema rules kept (cross-paper ≥ 2 papers, key facts + quote, unknown fields rejected) |

**Open:** PDF upload and `text-embedding-3-large` are planned for the next version (README roadmap); the remaining open questions are in PRD §12.

## Next steps

- **Step 0: done.** Committed as `456b4f4`, tagged `step-0` and pushed. Details in [docs/STATUS.md](docs/STATUS.md).
- **Step 1:** Ollama answers, the PDF dataset, a golden test set, the full baseline eval (PRD §9, Step 1). Run it as the waves in [docs/STEP1_PLAN.md](docs/STEP1_PLAN.md): 0 (foundation) → A (4 parallel tasks) → B (2) → C (2) → D (eval run), with a commit after each verified wave. **Done and signed off by the owner** (2026-12-16): all waves (0, A, B, C, D) verified, the owner checked 5 random answers (all correct) and everything else in Step 1, committed as `1bebd11`, tagged `step-1` and pushed.
- **Step 2: done and signed off by the owner** (2026-12-16): retrieval upgrades (reranker and others) and the ablation table (PRD §9, Step 2), as the waves in [docs/STEP2_PLAN.md](docs/STEP2_PLAN.md): 0 (foundation + R2 re-judge) → A (4: sparse/hybrid index, reranker, multi-query, cleanup + spot-check) → B (2: hybrid retrieval + configs, eval ablation) → C (ablation run, best config).
  - **Wave 0 and Wave A: done**, committed together as `d60cb24` and pushed (owner's choice).
  - **Wave B: done**, committed as `9e55cb4` and pushed.
  - **Wave C: done, signed off by the owner** (5 R3 answers OK, A2.7 passed: 4 collections, nothing to delete) (2026-12-16). `RERANK_MIN_SCORE = -1.45` ("tuned on dev, 2026-12-16-dev-rerank-tune-7ca476f5") and `RETRIEVAL_CONFIG = "R3"` (owner's choice). Test ablation in `results/ablation-2026-12-16/`; R3's answers are in the baseline run folder `results/2026-12-16-test-19ebdbff/` (Step 1 rows unchanged). R3 vs R2: EvR@5 0.601 vs 0.535, **no significant difference** (+0.066 [-0.066, 0.212], 5/15/4); hit@5 0.875 vs 0.708, the only significant gain (+0.167 [0.042, 0.333]); faithfulness 1.000, correctness 0.648, gold cited 87.5%, 6/6 refused, 0 false refusals; retrieval p50 2.2 s. R1q/R2n/R2-t equal R1m/R2/R2. The coordinator fixed the 5 tests that pinned the old null threshold (737 passed / 7 skipped). Committed as `920b718`, tagged `step-2` and pushed (with the README's Step 2 section).
  - The baseline to beat: R2 EvR@5 0.535, and R0 dense alone is clearly better at 0.619, so the top 5 is what needs fixing; R2 EvR@20 is 0.792. Open issues to consider: soft refusals not detected, "gold cited" undercounts, the judge looks lenient (STATUS Known issues).
- **Step 3: done and signed off by the owner** (2026-12-16): API, web page, tests and CI, as the waves in [docs/STEP3_PLAN.md](docs/STEP3_PLAN.md): 0 (foundation: `fastify` + `@fastify/static` install, Step 3 constants, the API contract in `types.js`, `tsconfig` for `public/`, `.nvmrc`, CI workflow) → A (3, offline: A1 API server in `src/server/`, A2 web page in `public/`, A3 PRD test gaps + fresh-clone run) → B (coordinator: live curl checks with the owner's OK, the owner's browser checklist, push, CI green, tag `step-3`). The page answers over the fixed 20 papers; PDF upload is out of Step 3.
  - **Waves 0 and A** committed as `1bb942f` (first GitHub Actions run green). Wave 0: `fastify` 5 + `@fastify/static` 11 (9.3.0 replaced: two high path advisories), API constants, the API contract in `types.js`, CI workflow, `.nvmrc`. Wave A: A1 `src/server/` (4 routes + page, one-at-a-time queue, provider-labelled 503s, one redacted pino line per ask), A2 `public/` (no HTML sinks, arXiv-only links, CSP), A3 36 new tests + `vitest.config.js` (`RUN_INTEGRATION` must be exactly 1); coordinator fixed the CI blocker (injectable golden gate in `ablation.main`).
  - **Wave B:** A3.1–A3.9 pass (live server: healthz all ok; HyDE answered with 2212.10496v1 citations; 400s; one trace line, no secrets or question; the owner's 5 browser checks; CI green). The log no longer carries the hostname (`base: {pid}`). Committed with the README's "Run the web app" section and tagged `step-3`.
- **Step 4: done** (2026-12-16): presentation, as [docs/STEP4_PLAN.md](docs/STEP4_PLAN.md): owner decisions taken (ISC `LICENSE`, screenshot later, J7 labels skipped so the judge is reported as not human-validated, `check:numbers` yes) → **Wave A done and verified** (961 passed / 7 skipped; A4.1 and A4.2 pass: 112 numbers traced) → **Wave B done** (A4.3 clean copy: 20 PDFs, checksums match, dry run 1,091 chunks offline; A4.4–A4.6 pass) → committed as `ead9f2c` plus `af31734` (Limitations edit), CI green, tagged `step-4` and pushed. Rule kept: no result number typed by hand.
- **After Step 4:** web page redesign committed as `64d3a3e`; README follow-ups (`6bfcc8c`: screenshot dropped, human spot-check, next-version roadmap), CI green. **Next version (not started):** PDF upload, `text-embedding-3-large` vs `-small` on the golden set (paid embeddings: ask the owner first), fixed-size chunkers. Optional: full blind human labels for the judge (`eval:spotcheck --blind`, 30 R3 answers), or a second-judge verdict file to compute agreement from.

Each step in PRD §9 has MUST/SHOULD/STRETCH items, acceptance checks you can run, and its own commit.
