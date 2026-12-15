# PaperTrail status

Running log of what is done, what is not done, and known issues, per step of the plan in [PRD.md](PRD.md) §9.

**Last updated: 2026-12-15.**

## Step 0: owner prerequisites

| # | Task | Status |
|---|---|---|
| 0.1 | Install Ollama | ✅ Ollama 0.40.22 (macOS app) |
| 0.2 | Pull the models | ✅ `qwen3.5:9b-q4_K_M` and `gemma4:12b-it-qat` (see below) |
| 0.3 | Measure speed | ✅ See the table below |
| 0.4 | Qdrant cluster active, server version noted | ✅ Active, server **v1.20.3** (supports RRF `k` ≥ 1.16, weighted RRF ≥ 1.17, server-side BM25 ≥ 1.15.2, full-text BM25 scoring ≥ 1.20.0) |
| 0.5 | OpenAI prepaid credit | ✅ |
| 0.6 | `.gitignore` entries | ✅ Checked with `git check-ignore -v` |
| 0.7 | First commit | ✅ `a6472fb`, `7d15fa5`, then `456b4f4` (Step 0 wrap-up), tagged `step-0` and pushed |
| 0.8 | GitHub repo | ✅ `ahsanjaved850/Paper-Trail` |

### 0.3 Model speed (Apple M4, 16 GB)

Prompt: `"Explain BM25 in 3 sentences."` with `ollama run <tag> --verbose`, one model loaded at a time.

| Role | Tag | Ollama ID | Size | Eval rate | Memory pressure | Result |
|---|---|---|---|---|---|---|
| Answer model | `qwen3.5:9b-q4_K_M` (`--think=false`) | `56671c2ab938` | 6.6 GB | **18.29 tok/s** (89 tokens) | Green | Passes the ~12 tok/s bar: no need for the 4b fallback |
| Judge model | `gemma4:12b-it-qat` | `38044be4f923` | 7.2 GB | **13.45 tok/s** (564 tokens) | Yellow for a few seconds | Fast enough; kept as the judge, with the watch-point under Known issues |

Prompt eval rates (46 and 31 tok/s) came from 20–25-token prompts, where fixed overhead dominates. They say little about the ~2,200-token prompts the pipeline will send; Step 1 measures those.

Rough judge runtime from these numbers: a judge reply of ~200–300 tokens takes ~15–25 s, so 2 calls × 30 test questions ≈ 15–25 min per judged config.

### Decisions settled by Step 0

- **Q1:** answer model is `qwen3.5:9b-q4_K_M`, with `think: false`.
- **Q2:** judge model is `gemma4:12b-it-qat` (a different family from the generator, and larger than it). `gemma4:e4b-it-qat` was not pulled.
- **Qdrant v1.20.3:** Step 2 can use native hybrid queries with `{rrf: {k}}` (no `{fusion: "rrf"}` fallback needed). Stretch row S-B (server-side BM25) is possible on this version.
- `qwen3.5:4b` and the plain `gemma4:12b` tag were pulled by mistake and removed.

## Step 1: Ollama, PDF dataset and baseline eval

Run as waves of parallel tasks: [STEP1_PLAN.md](STEP1_PLAN.md).

| Wave | Task | Status |
|---|---|---|
| 0 | 1.0 Foundation | ✅ 2026-12-15 |
| A | A1 Dataset · A2 Embeddings + spend · A3 LLM + answer contract · A4 Eval metrics | ✅ 2026-12-15 |
| B | B1 PDF ingest · B2 Judge + generation checks | ✅ 2026-12-16 |
| C | C1 Integration · C2 Golden set | Not started |
| D | Baseline eval run | Not started |

### Wave 0 (1.0 Foundation): done

- Installed `unpdf` 3.1.0, `ollama` 0.6.4, `zod` 4.6.7, `gpt-tokenizer` 4.1.2; dev: `typescript` 7.0.2 (now declared), `vitest` 5.1.2.
- npm scripts for all of Step 1 (several point at files later tasks create). `npm run query` was renamed `npm run ask`.
- `config.js`: every Step 1 constant (paths, collection naming, embedding limits and prices, spend caps, Ollama models and options, refusal sentence, prompt versions, download settings, `EVAL_TOP_K`, `RRF_K`, BM25 `k1`/`b`, eval relevance thresholds). Stale "12 off-topic questions" comment corrected.
- `env.js` validates per provider; an OpenAI key is needed only for embeddings.
- `types.js`: the shared shapes every task codes against. `ingest/normalizeText.js`: the shared normaliser.
- Checks: `npm run typecheck` exit 0; `npm test` 17/17 pass; `npm run eval:bm25` unchanged (hit@1 7/12, hit@5 11/12); all old modules import without keys.

### Wave A: done

Four terminals in parallel; every task stayed inside the files it owns.

| Task | Checks |
|---|---|
| A1 Dataset | Manifest: 20 papers (384 pages) + 3 reserves. **A1.1 ✅** `npm run data:download`: 20 PDFs (23 MB, gitignored), every page count matches, sha256 recorded in the manifest; second run: 0 network requests. Reserves not downloaded. |
| A2 Embeddings, cache, spend | `npm run spend` → $0.00. Tests (mocked OpenAI, no paid calls) prove a ledger line on every `embed()` call, refusal of unpriced models, the per-run cap and the daily hard stop. |
| A3 LLM + answer contract | `health()` → exactly `Ollama not reachable at <host>` when down, and a `run: ollama pull` hint for a missing model. `RUN_INTEGRATION=1`: 2 real `qwen3.5:9b-q4_K_M` calls return valid JSON (loaded with `num_ctx` 8192). |
| A4 Eval metrics | Retrieval metrics on hand-computed toy rankings. `eval:validate` on a hand-made 1-paper corpus: schema-only and full mode pass; a made-up quote and an `absent_terms` hit each fail with a clear message, exit 1. |

Whole wave: `npm run typecheck` exit 0; `npm test` 222 passed, 2 skipped (the real-Ollama tests, which pass with `RUN_INTEGRATION=1`); `npm run eval:bm25` unchanged.

Coordinator fix: `tsconfig.json` gets `skipLibCheck: true`. `unpdf`'s own type files reference the optional `@napi-rs/canvas` add-on (page rendering, not used), which broke the typecheck. Our code is still fully checked.

Follow-ups from the four terminal reports, done by the coordinator during Wave B (in files no Wave B task owns): `types.js`: `Paper.pages` is `number | null` (reserves until downloaded); `EmbeddingProvider` lists `uncached()` and `countTokens()`; `SpendEntry` is documented as one line per `embed()` call, including $0 lines for fully cached calls (the behaviour was kept, so a re-run visibly costs $0.00). `config.js`: the download timeout (60 s), maximum Retry-After wait (300 s) and backoff base (7 s) moved in from `download-papers.js`. Checks: typecheck clean; the manifest, embedding, spend and smoke tests pass (109); `data:download -- --dry-run` makes 0 requests. Notes for C1, C2 and D are in STEP1_PLAN under Wave A.

### Wave B: done (2026-12-16)

Two terminals in parallel; both stayed inside the files they own (`chunkingDoc.js`: only `mergeSmallChunks` gained `export`).

| Task | Checks |
|---|---|
| B1 PDF ingest + chunking | **A1.2 ✅** `npm run ingest:stats` (offline, 2 s): 20 papers, 384 pages; references found in 20/20; **1,091 chunks** (p50 1,083 chars); 1 chunk outside 150–1,500 (0.09%, an 81-char M3-Embedding chunk); 98.2% of chunks have a section. Cleaned corpus 277,758 tokens; embedding input (searchText) 302,922 tokens ≈ **$0.0061** (estimate only, no API call; the reference for C1's index dry-run). Wrote `data/text/<paperId>.txt` ×20 + `_stats.json` (gitignored), the names `eval:validate` expects. Spend ledger still $0.00. Spot check: every paper's text opens with its title and authors in reading order. |
| B2 Judge + generation checks | `RUN_INTEGRATION=1 npx vitest run test/judge.test.js`: 33/33 pass, including real `gemma4:12b-it-qat` judge calls returning valid JSON. `LLM_INVALID_JSON`, timeouts and prompts that fill `num_ctx` all give `judge_error` (never 0). **Memory:** free memory 67% → 14–17% while the judge was loaded, swap did not grow (2.62 → 2.61 GB), back to 70% after unload. No swapping, so the 12B judge stays; the first full judge run in D is still the real test. |

Coordinator fix: REALM's title was missing from its text, because REALM repeats its title as the running head and P4 removed the page-1 copy too. `cleanPdfText` now takes the manifest title and keeps one page-1 header line that matches it (case and punctuation ignored); venue headers are still removed. Re-running `ingest:stats` changed only `2002.08909v1.txt` (now opens with the title); chunk count and all A1.2 checks unchanged. 2 new tests.

Whole wave: `npm run typecheck` exit 0; `npm test` 366 passed, 4 skipped (real-Ollama tests); `RUN_INTEGRATION=1` `ollama.test.js` 26/26; `npm run eval:bm25` unchanged (hit@1 7/12, hit@5 11/12; off-topic 0 / 0 / 1).

## Not done

- Step 1: waves C–D.

## Decisions taken during Wave B

- **`--min-reviewed <n>` added to `eval:validate`** (owner, 2026-12-15): fails, naming the unreviewed question ids, when fewer than n questions have `reviewed: true`. Off by default, so small test files still validate. `config.js` has `GOLDEN_MIN_REVIEWED = 40`; D's eval run must pass it, so the eval never scores unapproved questions. 21/21 validator tests pass (5 new checks).
- **A4's extra golden schema rules kept** (owner, 2026-12-15): a cross-paper question needs evidence from ≥ 2 papers; an answerable question needs key facts and ≥ 1 required quote; unknown fields are rejected (so a typo such as `absent_term` fails instead of silently skipping the check).

## Known issues

- Two author names keep a stray combining breve (`O ̆guz` in DPR, one in ColBERTv2): cosmetic.

- **Reserve paper titles are unverified.** The 3 reserves (ColBERT, C-Pack, Adaptive-RAG) have titles from memory, not from the PRD or arXiv. The download ran without `--refresh-meta`. They only matter if a reserve replaces a paper; in that case run `npm run data:download -- --refresh-meta --meta-only` first (1 arXiv request).

- **`npm audit`: 2 vulnerabilities (1 high, 1 moderate) in `undici`**, pulled in by `@qdrant/js-client-rest` ≥ 1.19. They predate Step 1. The only automatic fix downgrades the Qdrant client to 1.18 (breaking), so it was not applied. Re-check when a newer Qdrant client ships. Exposure is low: the client only talks to our own Qdrant cluster.
- **Judge memory headroom is thin.** Memory pressure went yellow for a few seconds during the `gemma4:12b-it-qat` test. Real judge runs use `num_ctx: 8192`, which needs more memory than this short test did. During the eval: one model loaded at a time (`keep_alive: 0`, `OLLAMA_MAX_LOADED_MODELS=1`), Chrome and other heavy apps closed. If pressure stays yellow or red, or the Mac starts swapping, during the first Step 1 judge run, switch the judge to `gemma4:e4b-it-qat` (6.1 GB) and disclose the smaller judge in the README.
