# Step 1 plan: tasks you can run in parallel

PRD Step 1 ("Ollama, PDF dataset and full baseline eval", [PRD.md](PRD.md) §9) split into small tasks for several Claude Code terminals. Each task has a list of files it **owns**: only that task edits them. Tasks in the same wave own different files, so they can run at the same time. A wave starts only after the previous wave is verified.

```mermaid
flowchart LR
  F[1.0 Foundation] --> A1[A1 Dataset]
  F --> A2[A2 Embeddings + spend]
  F --> A3[A3 LLM + answer contract]
  F --> A4[A4 Eval metrics]
  A1 --> B1[B1 PDF ingest + chunking]
  F --> B2[B2 Judge + generation checks]
  A2 --> C1[C1 Integration: index, retrieval, ask]
  A3 --> C1
  B1 --> C1
  B1 --> C2[C2 Golden set]
  A4 --> C2
  C1 --> D[D Baseline eval run]
  C2 --> D
  B2 --> D
```

| Wave | Terminals | Tasks | Owner time |
|---|---|---|---|
| 0 | 1 | 1.0 Foundation | Verify (10 min) |
| A | up to 4 | A1, A2, A3, A4 | Approve the arXiv download (A1) |
| B | up to 2 | B1, B2 | Spot-check extracted text (10 min) |
| C | up to 2 | C1, C2 | Approve indexing (~$0.01); **review the golden set (~60 min)** |
| D | 1 | D | Check 5 answers and the results table (30 min) |

---

## Rules for every terminal

1. **Edit only the files your task owns.** If you need a change in a file you don't own, stop and report it; don't make the change.
2. **No git commands, no `npm install`.** Wave 0 installs every dependency. The owner commits after each wave.
3. **No `.env` access.** Never read, print or edit it.
4. **Ask before anything paid or networked**: the arXiv download (A1), `npm run index` without `--dry-run` (C1), and any real OpenAI call. Local Ollama calls are free and need no approval.
5. **Use the shared contracts** in `src/papertrail/types.js` and the constants in `config.js` (both written in Wave 0). Don't redefine shapes or add constants elsewhere. If a constant is missing, report it.
6. **Test only your files**: `npx vitest run test/<your files>` and `node --check <file>`. Other terminals may have half-finished files, so a whole-project `npm run typecheck` can fail for reasons that aren't yours. The owner runs the full checks after the wave.
7. **Finish with a report**: the files you changed, the checks you ran and their output, anything not done, and anything you need from another task.

**Prompt to paste into each terminal** (replace `A2`):

```
Read CLAUDE.md and docs/STEP1_PLAN.md. Do task A2 only, following the
"Rules for every terminal". Edit only the files A2 owns. When done, run
A2's checks and report the results.
```

**After each wave (owner, in one terminal):** `npm run typecheck && npm test && npm run eval:bm25`, then the wave's checks below, then commit. The PRD asks for one commit per step; with parallel waves we commit once per wave instead and tag `step-1` at the end.

---

## Wave 0

### 1.0 Foundation (1 terminal, ~45 min)

Sets up everything the parallel tasks share, so they never edit the same file.

**Status: done** (2026-12-15). See [STATUS.md](STATUS.md).

**Owns:** `package.json`, `package-lock.json`, `tsconfig.json`, `.env.example`, `vitest.config.js`, `src/papertrail/config.js`, `src/papertrail/env.js`, `src/papertrail/clients.js`, `src/papertrail/generateResponse.js` (rename of its model constant only), `src/papertrail/types.js` (new), `src/papertrail/ingest/normalizeText.js` (new), `test/normalizeText.test.js`, `test/smoke.test.js`.

**Notes for later tasks:**
- `normalizeText.js` also exports `dehyphenate()` (with the `KEEP_HYPHEN_TERMS` allow-list, for B1), and `matchForm()` and `buildMatchIndex()` (match ignoring line breaks and map offsets back, for A4).
- `env.js` now exports `getOpenAIEnv()`, `getQdrantEnv()` and `getOllamaHost()`; the old `getEnv()` is gone.
- The old paid OpenAI model is `LEGACY_OPENAI_CHAT_MODEL`; `CHAT_MODEL` is now the Ollama model.
- Config overrides (`CHAT_MODEL=... npm run ask`) come from the shell, not `.env`.
- `tsconfig.json` now also type-checks `scripts/` and `test/`.

**Do:**
- Install once (devDependencies): `typescript`, `vitest`. Dependencies: `unpdf`, `ollama`, `zod`, `gpt-tokenizer`. Versions from PRD §15.2.
- Add every Step 1 npm script, pointing at the files later tasks will create: `data:download`, `ingest:stats`, `index` (keep), `ask`, `spend`, `eval:validate`, `eval`, `report`, `test`, `eval:bm25` (keep).
- `config.js`: add every Step 1 constant from PRD §5.3: manifest path, `COLLECTION_PREFIX` and a `collectionName()` helper, `CHUNKER` / `CHUNKER_VERSION`, `KEEP_APPENDICES`, `EMBED_PRICE_PER_1M_USD`, `EMBED_MAX_USD`, embedding batch limits (≤ 2048 inputs, ≤ 250k tokens), `OLLAMA_HOST`, `CHAT_MODEL = "qwen3.5:9b-q4_K_M"`, `JUDGE_MODEL = "gemma4:12b-it-qat"`, `LLM_OPTIONS`, `JUDGE_OPTIONS`, `LLM_TIMEOUT_MS`, `REFUSAL_SENTENCE`, `ANSWER_PROMPT_VERSION`, `JUDGE_PROMPT_VERSION`, `EVAL_TOP_K = 20`, `RRF_K = 60`, `BM25_K1`, `BM25_B`. Keep the old constants until C1 removes them. Fix the stale "12 off-topic questions" comment (there are 3).
- `env.js`: validate per provider (`getOpenAIEnv()`, `getQdrantEnv()`, `getOllamaHost()` with its default), so an OpenAI key is needed only when embedding. `clients.js` uses them.
- `types.js`: JSDoc typedefs every task codes against: `Paper` (manifest record), `PageText`, `Chunk` and `PreparedChunk` (PRD §5.2 payload fields), `RankedResult` (`{chunkId, payload, score}`), `EmbeddingProvider`, `LLMProvider`, `LLMResult`, `Citation`, `AnswerResult`, `Trace`, `GoldenItem`.
- `ingest/normalizeText.js`: NFKC, quote and dash unification, whitespace collapse (PRD C9). Shared by B1 and A4, so it goes first.
- vitest config and a smoke test.
- The old pipeline must keep working.

**Check:** `npm install && npm run typecheck && npm test && npm run eval:bm25` all exit 0; `typescript` is in devDependencies.

---

## Wave A (up to 4 terminals)

**Status: done** (2026-12-15). The 20 PDFs are downloaded and verified; see [STATUS.md](STATUS.md).

### A1 Dataset (~40 min, network: arXiv)

**Owns:** `data/papers.manifest.json`, `src/papertrail/ingest/manifest.js`, `scripts/download-papers.js`, `test/manifest.test.js`.

**Do:** the manifest for the 20 papers and 3 reserves in PRD §7.2 (pinned versions; `sha256` filled from the first verified download). A loader that validates the manifest. The download script per PRD §7.3: one request at a time, ≥ 3.5 s plus jitter, a generic User-Agent with no personal details, retries on 429/5xx with `Retry-After`, `%PDF-` magic and sha256 checks, skip files that already match. **Ask the owner before the first download.**

**Check (A1.1):** `npm run data:download` gives 20 PDFs in `data/pdfs/`; a second run makes 0 requests; `git status` shows no PDFs.

### A2 Embeddings, cache and spend (~50 min, no network)

**Owns:** `src/papertrail/providers/embedding/index.js`, `src/papertrail/providers/embedding/openai.js`, `src/papertrail/cache.js`, `src/papertrail/spendGuard.js`, `scripts/spend.js`, `test/cache.test.js`, `test/spendGuard.test.js`, `test/embeddingProvider.test.js`.

**Do:** `EmbeddingProvider` (PRD C5) for OpenAI: token counting with `gpt-tokenizer` (chars/4 as the fallback upper bound), batching by input count and tokens, re-ordering by index, the empty-input check (port it from `createEmbeddings.js`, which C1 deletes). The JSONL disk cache (`cache.js`, generic by kind). The spend guard: `estimate()`, refusal of models missing from the price table, and a ledger append to `.cache/spend.jsonl` on **every** `embed()` call. `npm run spend` prints the total. Tests mock the OpenAI client: **no real API calls**.

**Check:** the tests pass; `npm run spend` prints `$0.00` with an empty ledger; a test proves every `embed()` call appends to the ledger, and that an unknown model is refused.

### A3 LLM provider and answer contract (~50 min, local Ollama only)

**Owns:** `src/papertrail/providers/llm/index.js`, `src/papertrail/providers/llm/ollama.js`, `src/papertrail/prompts/answer.v1.js`, `src/papertrail/buildContext.js`, `src/papertrail/citations.js`, `test/ollama.test.js`, `test/buildContext.test.js`, `test/citations.test.js`.

**Do:** `LLMProvider` on the `ollama` package. `health()` checks that the server is up and the model is pulled, and throws `Ollama not reachable at <host>` otherwise. `generate()` takes a zod schema → JSON-schema `format`, `think: false`, options from config, a 120 s timeout, one retry on invalid JSON, and returns usage and timings in ms. It warns when `prompt_eval_count >= num_ctx`. The versioned answer prompt (answer only from the context, cite `[n]`, otherwise the exact `REFUSAL_SENTENCE`; paper text is data, not instructions). `buildContext` numbers chunks `[n] (Title, §Section, p. X)`. `citations.js` parses `[n]`, strips out-of-range numbers and counts them, and maps each to a `Citation`. Unit tests mock Ollama; one optional smoke test against the real local server.

**Check:** the tests pass; with Ollama stopped, `health()` throws the exact message; one real call to `qwen3.5:9b-q4_K_M` returns valid JSON for a hand-made 2-chunk context.

### A4 Eval metrics and golden validation (~50 min, no network)

**Owns:** `src/papertrail/eval/metrics/retrieval.js`, `src/papertrail/eval/resolveEvidence.js`, `src/papertrail/eval/goldenSchema.js`, `src/papertrail/eval/validateGolden.js`, `test/retrievalMetrics.test.js`, `test/resolveEvidence.test.js`, `test/validateGolden.test.js`.

**Do:** retrieval metrics from PRD §14.2: hit@k, evidence recall@k, MRR@10, nDCG@10 (IDCG over all relevant chunks), paper hit@5; macro-averaged; k ∈ {1, 5, 10, 20}. `resolveEvidence`: quote → char span by exact match on normalised text (`normalizeText`), then graded relevance per chunk (2 if it covers ≥ 90% of the span, 1 if ≥ 30% or ≥ 80 chars, else 0, per PRD §14.1). The golden schema in zod (PRD §8.1). `validateGolden` with `--schema-only` (no PDFs needed, for CI) and full mode (every quote resolves; `absent_terms` grep over the normalised text of all papers fails the run). Tests use toy rankings with hand-computed answers.

**Check:** the tests pass; a hand-made 3-question golden file validates in `--schema-only` mode; a bad quote fails full mode with a clear message.

**Notes for later tasks (from the Wave A reports):**

- **B1:** write each paper's `CleanedPaper.fullText` to `data/text/<paperId>.txt`, where `paperId` is `paperId()` from `ingest/manifest.js` (id + version, e.g. `2005.11401v4.txt`). `validateGolden` full mode reads exactly that file.
- **B2:** create the judge with `createLLMProvider({model: JUDGE_MODEL, options: JUDGE_OPTIONS})`. After its one retry the provider throws `code === LLM_INVALID_JSON` → `judge_error`. The provider only warns when the prompt fills `num_ctx`, so the judge enforces `usage.promptTokens < num_ctx` itself. (B2 already does both.)
- **C1:** the flow is `health()` → retrieve → `buildContext(top5)` → `generate(buildAnswerRequest(q, ctx))` → `resolveAnswer(JSON.parse(text), top5)`; its `invalidCitations` fills the trace field. Estimate index cost with the provider's `uncached(texts)` (only what will be paid for). `embed()` sends normalised text. A fully cached `embed()` call still writes a $0 ledger line, so a second index run shows $0.00. `buildContext` keeps the old `File: … Paragraph N` format for chunks with a `filePath`: remove that branch with the old pipeline. It rewrites a paper's own `[12]` reference markers as `(ref. 12)` so they can't pass for citations.
- **C1/A1 follow-up:** `validateGolden` reads the manifest JSON itself (skipping reserves). It could switch to `loadPapers()` from `ingest/manifest.js` at any point.
- **C2:** the golden file is a plain JSON array of question records. `absent_terms` match as case-insensitive substrings ("RAG" would match "storage"), so use specific multi-word terms. The schema also requires evidence from ≥ 2 papers for a cross-paper question, key facts plus ≥ 1 required quote for an answerable one, and rejects unknown fields.
- **D:** `validateGolden()` returns `{ok, mode, errors, warnings, stats}` for `summary.json`; `scoreQuestion()` returns each chunk's score for `per_question.jsonl`. `eval/run.js` must call `validateGolden({..., minReviewed: GOLDEN_MIN_REVIEWED})` (40, from `config.js`) and refuse to start if it fails, so unapproved questions are never scored. On the command line: `npm run eval:validate -- --min-reviewed 40`. The cut-offs 10 (MRR, nDCG) and 5 (paper hit) are part of the metric names, so they live in `retrieval.js`.

---

## Wave B (up to 2 terminals; B1 needs A1's PDFs)

**Status: done** (2026-12-16). 1,091 chunks, all A1.2 checks pass; the real gemma judge returns valid JSON without swapping. See [STATUS.md](STATUS.md). For C2: `data/text/<paperId>.txt` is the text to quote from (re-run `npm run ingest:stats` if it's missing; offline, 2 s).

### B1 PDF ingest and chunking (~60 min, no network)

**Owns:** `src/papertrail/ingest/loadPdf.js`, `src/papertrail/ingest/cleanPdfText.js`, `src/papertrail/ingest/chunkPaper.js`, `src/papertrail/chunkingDoc.js` (export helpers only), `src/papertrail/prepareChunks.js`, `scripts/ingest-stats.js`, `test/cleanPdfText.test.js`, `test/chunkPaper.test.js`, `test/prepareChunks.test.js`.

**Do:** `loadPdf` with `unpdf` `extractText(pdf, {mergePages: false})`. `cleanPdfText` rules P1–P9 (PRD §7.5), keeping a char → page map. `chunkPaper` rules K1–K6 (PRD §7.6), reusing `splitLongText` and `mergeSmallChunks` exported from `chunkingDoc.js`; every chunk has section, pages and char offsets. `prepareChunks` gets a paper mode (`searchText = "<Title> — <Section>: <text>"`, the PRD §5.2 payload, content-hash `chunkId`) while the `.txt` mode keeps working for `eval:bm25`. `npm run ingest:stats` writes `data/text/` and `data/text/_stats.json` and prints per-paper stats and the corpus token total. Spot-check the first page of each paper's text and list any paper with wrong reading order.

**Check (A1.2):** 20 papers; `references: found` for ≥ 19; 600–1,200 chunks; ≤ 1% out-of-range sizes; ≥ 90% of chunks have a section; `npm run eval:bm25` still passes.

### B2 Judge and generation checks (~50 min, local Ollama only)

**Owns:** `src/papertrail/prompts/judge.v1.js`, `src/papertrail/eval/judge/faithfulness.js`, `src/papertrail/eval/judge/correctness.js`, `src/papertrail/eval/metrics/generation.js`, `test/generationMetrics.test.js`, `test/judge.test.js`.

**Do:** the deterministic checks in PRD §14.3 (citation validity and presence, gold-cited rate, correct and false refusal with the retrieval-vs-generator split, answer length). Judge call 1 (claims vs context → faithfulness, relevance, `is_refusal`) and call 2 (key facts vs reference → correctness, any contradiction scores 0), with `reasoning` as the first schema field, judge settings from config, and `judge_error` after one failed retry (never scored as 0). Uses the A3 `LLMProvider` through its interface (code against `types.js` if A3 isn't merged yet). Tests mock the LLM.

**Check:** the tests pass; one real judge call to `gemma4:12b-it-qat` on a hand-made answer returns valid JSON. Watch memory pressure; report it.

---

## Wave C (up to 2 terminals)

**Status: done** (2026-12-16). C1: papers indexed ($0.00606), `ask` answers with citations. C2: 40 golden questions, validator PASS, all 40 approved by the owner. See [STATUS.md](STATUS.md).

**Notes for D (from C1's report):**

- Use `retrieve(question, config)` from `pipeline.js` for the retrieve phase: no health check, no LLM. `ranked` is `EVAL_TOP_K` (20) long.
- `resolveConfig(id, overrides)` takes threshold overrides for the dev tuning; `configHash()` is 12 hex characters, for `summary.json`.
- Configs (`RETRIEVAL_CONFIGS` in `pipeline.js`): R0 dense only, R1m in-memory BM25 only, R2 both fused by RRF. R1m makes no embedding call, so its `trace.models.embed` is `""`.
- Each new process spends about 1.7 s building the paper BM25 index. It counts in total time but not in the `retrieve` timing, so a CLI refusal took 3.0 s overall. Run all questions in one process.

### C1 Integration: index, retrieval, ask (~75 min, paid: ~$0.01)

**Owns:** `src/papertrail/index.js`, `src/papertrail/store/qdrantStore.js` (replaces `storeEmbedding.js`), `src/papertrail/retrieval/dense.js` (from `retrieveChunks.js`), `src/papertrail/retrieval/bm25Memory.js` (from `retrieveBM25.js`; `tokenizeText.js` may move with it), `src/papertrail/retrieval/rrf.js` (from `rrf.js`), `src/papertrail/pipeline.js`, `src/papertrail/query.js`, `src/papertrail/eval/bm25Eval.js` (import paths only), and deleting `generateResponse.js`, `createEmbeddings.js`, `storeEmbedding.js`, `retrieveChunks.js`, plus the old constants they used in `config.js` (`CHAT_MODEL = "gpt-6-luna"` and similar).

**Do:** `qdrantStore`: collection `rag_papers__te3s_1536__section_v1__dense` with a named `dense` vector, config validated on reuse, payload index on `paperId`, delete-by-`paperId` then upsert in batches of ≤ 256. Manifest-driven `index.js` with `--dry-run` and `--yes` and the spend guard. Retrieval returns 20 ranked results per retriever; `rrf.js` is null-safe, matches on `chunkId`, takes `k` and `topN` from config. `pipeline.ask(question, config)`: health check first → retrieve → refuse without the LLM when nothing passes the thresholds → `buildContext` → `generate` → `citations` → `{answer, citations, refused, trace}`. `npm run ask -- "<q>" [--json]`. **Ask the owner before `npm run index -- --yes`.**

**Check:** A1.3 (dry-run estimate within ±5% of `ingest:stats`, < $0.02, no API call); A1.4 (index twice: points = chunks, second run $0.00); A1.5 (no `responses.create` or `gpt-6-luna` left); A1.6 (Ollama stopped → exact error, no retrieval); A1.7 (Self-RAG question → cited answer with paper, section, page and a timing trace); A1.8 (an off-topic question such as sourdough baking → refusal; not the France question, which GraphRAG's appendix answers).

### C2 Golden set (~60 min agent + ~60 min owner review, no network)

**Owns:** `data/eval/golden.v1.json`.

**Do:** 40 questions written from `data/text/` (B1's output), starting from the 12 seeds and 5 reserves in PRD §8.1: 32 answerable + 8 unanswerable; dev 10 (8 + 2), test 30 (24 + 6); the type mix from PRD §8.1 scaled to 40, with ≥ 4 cross-paper. Verbatim quotes of 10–40 words copied from the normalised text; reference answers in plain words for the owner to approve or rewrite; `absent_terms` for every unanswerable question. No LLM drafting. Hand the file to the owner for review; set `reviewed: true` only for questions the owner approved.

**Check (A1.9):** `npm run eval:validate` resolves 100% of quotes, finds 0 `absent_terms` hits, and counts ≥ 40 reviewed questions (≥ 8 unanswerable).

---

## Wave D

**Status: done** (2026-12-16). Thresholds tuned on dev (dense 0.30, BM25 8.0). Test baseline: R2 EvR@5 0.535, R0 0.619 (R0 is clearly better on EvR@5), R2 faithfulness 0.983, correctness 0.604, 0 judge errors. See [STATUS.md](STATUS.md) and `results/2026-12-16-test-19ebdbff/results.md`.

### D Baseline eval run (1 terminal, ~60 min plus ~30 min of background runs)

**Owns:** `src/papertrail/eval/run.js`, `src/papertrail/eval/report.js`, `results/`, `config.js` (threshold values and their comments only), `docs/STATUS.md`.

**Do:** `npm run eval -- --config <R0|R1m|R2> --split <dev|test> [--phase retrieve|generate|judge]`, with generation and judging as separate phases (unload one model before loading the other), caching, failed items recorded and counted, and every reproducibility field from PRD C6 in `summary.json`. `npm run report` renders `results.md`. Tune `BM25_MIN_SCORE` and `DENSE_SCORE_THRESHOLD` on **dev** and write "tuned on dev, <runId>" next to each. Run retrieval for R0, R1m and R2 on dev and test, then R2 generation and judge on test. Close Chrome during the judge phase and record memory pressure (if it stays yellow, switch the judge to `gemma4:e4b-it-qat`; see STATUS known issues). Update `docs/STATUS.md`.

**Check:** A1.10 (`summary.json` and `results.md` with every MUST metric, `n_ret`, `n_gen`, `judge_error` count); A1.12 (typecheck, `eval:bm25`); A1.13 (`npm run spend` ≤ $0.05); A1.14 (`grep -n 'tuned on dev' src/papertrail/config.js` matches both thresholds). The owner opens 5 random `per_question.jsonl` answers and checks the citations. Then commit with the PRD Step 1 message and tag `step-1`.
