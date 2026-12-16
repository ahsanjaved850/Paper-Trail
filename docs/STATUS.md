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
| C | C1 Integration · C2 Golden set | ✅ 2026-12-16 |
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

### Wave C: done (2026-12-16)

**C1 Integration: done** (2026-12-16). New `store/qdrantStore.js`, `retrieval/{dense,bm25Memory,rrf}.js`, `pipeline.js` (`ask()`, `retrieve()` for D, `resolveConfig()` with threshold overrides, `configHash()`); `index.js` and `query.js` rewritten; `generateResponse.js`, `createEmbeddings.js`, `storeEmbedding.js`, `retrieveChunks.js`, `retrieveBM25.js` and `rrf.js` deleted (the last two moved under `retrieval/`); 7 new test files plus `test/helpers/fakeQdrant.js`. C1 ran an adversarial review (8 confirmed issues, none that would have broken the paid run) and fixed the 6 in its own files.

| Check | Result |
|---|---|
| A1.3 dry run | ✅ 1,091 chunks, 302,934 tokens ≈ $0.00606: identical to `ingest:stats` (0% off, limit ±5%); no API or Qdrant call; ledger unchanged |
| A1.4 index twice | ✅ First run 20 paid calls (1,091 inputs, 302,934 tokens, $0.00606), second run 20 cache-only calls at $0.00. Qdrant: **1,091 points** = chunks, status green, collection config matches |
| A1.5 no old answer path | ✅ no `responses.create` or `gpt-6-luna` left in `src/`, `scripts/`, `test/` |
| A1.6 Ollama down | ✅ `OLLAMA_HOST=http://127.0.0.1:1 npm run ask` → exactly `Ollama not reachable at http://127.0.0.1:1`, before any retrieval or paid call (ledger unchanged) |
| A1.7 Self-RAG answer | ✅ R2: cited answer ("predicting a Retrieve token, or a threshold on the probability of Retrieve=Yes") from Self-RAG §3.3, p. 6 and the RAG Survey §V.C, p. 12; 0 invalid citations. Trace: embed 63 ms, retrieve 965 ms, LLM prefill 8.2 s + generation 3.5 s, total 19.7 s; 1,634 prompt + 61 output tokens |
| A1.8 refusal | ✅ "How do I bake sourdough bread at home?" → exactly the refusal sentence, 0 citations. The model was still called (5 chunks passed the bio-tuned thresholds); D's dev tuning should make such questions refuse before the LLM. **The PRD's France question is not a valid refusal test for this corpus:** GraphRAG's appendix F.2 evaluation prompt contains "What is the capital of France? … 'Paris'", so the pipeline correctly answered "Paris" citing it. PRD A1.8 and A3.6 now use the sourdough question |

Coordinator follow-ups (files no Wave C task owns): `buildContext.js` lost its dead legacy `filePath` branch (and its test); stale comments in `prepareChunks.js` and on `DOCUMENTS` in `config.js` updated; README and CLAUDE.md describe the paper pipeline. Checks: typecheck clean; `npm test` 445 passed before the follow-ups; `eval:bm25` unchanged (7/12, 11/12). Spend so far: **$0.00606** in total.

**C2 Golden set: done** (2026-12-16). `data/eval/golden.v1.json`: 40 questions written from `data/text/`, no LLM drafting (`source: human`). **Reviewed and approved by the owner** in C2's terminal (40/40 `reviewed: true`).

| Check | Result |
|---|---|
| A1.9 `npm run eval:validate` (full) | ✅ PASS: 100 quotes (12–39 words) all resolve verbatim; 0 `absent_terms` hits; 40/40 reviewed (8 unanswerable); 20 papers searched |
| Split | ✅ dev 8 + 2, test 24 + 6 (answerable + unanswerable) |
| Type mix (PRD §8.1 scaled to 40) | ✅ factoid 8, definition 5, numeric 5, method 4, multi-hop 3, cross-paper 4, list 3, unanswerable 8 |
| Unanswerable kinds | ✅ out of corpus 3, missing detail 3, false premise 1, off topic 1 (PRD 4 : 4 : 2 : 2 scaled) |
| Coverage | ✅ evidence from all 20 papers; each cross-paper question uses 2 papers; difficulty easy 13 / med 16 / hard 11 |

## Not done

- Step 1: Wave D (baseline eval run).

## Decisions taken during Wave B

- **`--min-reviewed <n>` added to `eval:validate`** (owner, 2026-12-15): fails, naming the unreviewed question ids, when fewer than n questions have `reviewed: true`. Off by default, so small test files still validate. `config.js` has `GOLDEN_MIN_REVIEWED = 40`; D's eval run must pass it, so the eval never scores unapproved questions. 21/21 validator tests pass (5 new checks).
- **A4's extra golden schema rules kept** (owner, 2026-12-15): a cross-paper question needs evidence from ≥ 2 papers; an answerable question needs key facts and ≥ 1 required quote; unknown fields are rejected (so a typo such as `absent_term` fails instead of silently skipping the check).

## Known issues

- **Score thresholds are still the bio-corpus values** (`DENSE_SCORE_THRESHOLD` 0.25, `BM25_MIN_SCORE` 5.5). On the papers they let off-topic questions reach the LLM; the LLM then refuses correctly, at ~10 s instead of ~1 s. Wave D tunes both on the dev split. **Starting point for D** (coordinator measurement, 2026-12-16, dev split only plus 6 invented off-topic probes; no test questions used; $0.0000049):

  | | BM25: best correct chunk | BM25: top score | Dense: best correct chunk | Dense: top cosine |
  |---|---|---|---|---|
  | 8 answerable dev questions | 12.05 – 30.17 | 13.75 – 32.52 | 0.449 – 0.672 | 0.547 – 0.729 |
  | 5 off-topic probes (sourdough, pizza, iPhone, stock price, spiders) | | 4.37 – 10.51 | | 0.109 – 0.169 |
  | "Who won the 2018 FIFA World Cup?" (in RAG, RETRO and Atlas) | | 19.51 | | 0.308 |
  | 2 unanswerable dev questions (on-topic) | | 11.03, 16.70 | | 0.516, 0.576 |

  - BM25 caused the leak: at 5.5 it passes 5–10 chunks for the off-topic probes (exactly the 5 that sent sourdough to the LLM). Dense at 0.25 already passes 0 for all five.
  - Suggested: **`BM25_MIN_SCORE` ≈ 11** (midpoint of the 10.5 / 12.05 gap; the paper corpus roughly doubled BM25 scales, so 5.5 is far too low) and **`DENSE_SCORE_THRESHOLD` ≈ 0.30** (midpoint of 0.17 / 0.45; 0.45 would cut q028's correct chunk at 0.449; any value 0.2–0.43 gives identical top-20 results on dev). Together they refuse all 5 off-topic probes before the LLM.
  - No threshold separates on-topic unanswerable questions (they score like answerable ones on both retrievers): the LLM's refusal handles those, by design.
  - Margins are thin (8 answerable dev questions; BM25 scores grow with query length). D confirms with the full dev metrics and records "tuned on dev, <runId>".
- **Two old Qdrant collections remain**: `items` and `testData`, from before this project (the code reads neither). **Owner decision (2026-12-16): leave them as they are.** Don't delete them, including in Step 2's `qdrant:cleanup`, unless the owner asks.

- Two author names keep a stray combining breve (`O ̆guz` in DPR, one in ColBERTv2): cosmetic.

- **Reserve paper titles are unverified.** The 3 reserves (ColBERT, C-Pack, Adaptive-RAG) have titles from memory, not from the PRD or arXiv. The download ran without `--refresh-meta`. They only matter if a reserve replaces a paper; in that case run `npm run data:download -- --refresh-meta --meta-only` first (1 arXiv request).

- **`npm audit`: 2 vulnerabilities (1 high, 1 moderate) in `undici`**, pulled in by `@qdrant/js-client-rest` ≥ 1.19. They predate Step 1. The only automatic fix downgrades the Qdrant client to 1.18 (breaking), so it was not applied. Re-check when a newer Qdrant client ships. Exposure is low: the client only talks to our own Qdrant cluster.
- **Judge memory headroom is thin.** Memory pressure went yellow for a few seconds during the `gemma4:12b-it-qat` test. Real judge runs use `num_ctx: 8192`, which needs more memory than this short test did. During the eval: one model loaded at a time (`keep_alive: 0`, `OLLAMA_MAX_LOADED_MODELS=1`), Chrome and other heavy apps closed. If pressure stays yellow or red, or the Mac starts swapping, during the first Step 1 judge run, switch the judge to `gemma4:e4b-it-qat` (6.1 GB) and disclose the smaller judge in the README.
