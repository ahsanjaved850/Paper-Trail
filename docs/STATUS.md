# PaperTrail status

Final status as of 2026-12-16. Steps 0 to 4 are done. Steps 0 to 3 are signed off by the owner and tagged; Step 4 (presentation) is committed with tag `step-4` once the owner has checked the README on GitHub.

This is the project log for the plan in [PRD.md](PRD.md) §9: a summary first, then what is done (per step and wave), what is not done, open known issues and resolved issues.

## Summary

| Step | What | State | Tag | Headline numbers |
|---|---|---|---|---|
| 0 | Owner prerequisites: Ollama, models, speed check, Qdrant, repo | Done (2026-12-15) | `step-0` (`456b4f4`) | qwen 18.29 tok/s, gemma 13.45 tok/s on the M4; Qdrant server v1.20.3 |
| 1 | Ollama answers, PDF dataset, golden set, baseline eval | Done, signed off (2026-12-16) | `step-1` (`1bebd11`) | 20 papers, 1,091 chunks, 40 golden questions. Test baseline EvR@5: R0 0.619 / R1m 0.481 / R2 0.535 (R0 better than R2, +0.083 [0.007, 0.181]). R2 answers: faithfulness 0.983, correctness 0.604, 6/6 refused, 0/24 false refusals |
| 2 | Native Qdrant hybrid, reranker, multi-query, ablation | Done, signed off (2026-12-16) | `step-2` (`920b718`) | R3 hit@5 0.875 vs R2 0.708, +0.167 [0.042, 0.333] (R3's only significant gain; R4 gets the same). R3 EvR@5 0.601 vs 0.535, +0.066 [-0.066, 0.212]: no significant difference. R3 answers: faithfulness 1.000, correctness 0.648, gold cited 87.5%. Default config R3 (owner) |
| 3 | HTTP API, web page, tests, CI | Done, signed off (2026-12-16) | `step-3` (`30f8c07`) | `npm test` 902 passed, 7 skipped; `RUN_INTEGRATION=1` on the ollama, rerank, hybrid, rewrite and api files: 226/226; fresh copy with the network blocked: 897 passed, 12 skipped in 1.5 s; CI green |
| 4 | README with generated numbers, STATUS, CHANGELOG, LICENSE | Done (2026-12-16) | `step-4` | Every result number in the README generated or traced by script (112 of 112); clean copy: 20 PDFs downloaded with matching checksums, `index --dry-run` 1,091 chunks offline; `npm test` 961 passed, 7 skipped |

**Total paid spend:** $0.006108, from `results/2026-12-16-test-19ebdbff/results.md` ("Paid spend in the ledger after this run (all time)"). The ledger read $0.00610844 after Step 3's live checks (a few tiny query embeddings). OpenAI embeddings are the only paid call; answers and the judge run on local Ollama.

## Step 4: presentation (done 2026-12-16)

Run as waves: [STEP4_PLAN.md](STEP4_PLAN.md). Step 4 touches docs and two small scripts only, no pipeline code. Rule: no result number typed by hand in the README.

**Owner decisions (2026-12-16):**

1. Code licence: ISC, with a `LICENSE` file (it matches `package.json`). The papers are not covered: they are never in the repo (PRD §7.4).
2. Screenshot later: until the owner adds `docs/screenshot.png`, the README has one plain "coming soon" line, no `{PLACEHOLDER}`.
3. No human labels for the judge (PRD J7 skipped): the README says the judge is not yet validated against human labels. Optional task A3 (agreement script) does not run.
4. `check:numbers` yes: a script checks every result number in the README against the committed results files.

| Wave | Task | Status |
|---|---|---|
| A | A1 Numbers tooling (`report:readme`, `check:numbers`) · A2 README rewrite, STATUS final, CHANGELOG, LICENSE, SYSTEM_DESIGN §13 | ✅ Done (2026-12-16). Coordinator: every changed file belongs to A1 or A2; typecheck 0; `npm test` 961 passed, 7 skipped (59 new in `readmeReport` and `checkNumbers`); `RUN_INTEGRATION=1` ollama 26/26; eval:bm25 7/12, 11/12; `node --check` both scripts; no `{PLACEHOLDER}`; markers once each; 50 relative links in README, CHANGELOG, STATUS and SYSTEM_DESIGN, 0 broken. Facts `check:numbers` cannot see were checked by hand against the code and data: licence counts over the 20 papers (9 CC BY, 1 CC BY-NC-SA, 10 arXiv-only), 384 pages, 8 question types, 10 dev / 30 test, R3 refusals 3 by `rerank_min_score` (q033, q034, q037) and 3 by the model (q038 to q040), the shell-only overrides and the daily hard stop |
| B | Coordinator: generate the results block, verify every number, clean-clone quick start, CI, tag `step-4` | ✅ Done (2026-12-16). The coordinator also changed the README's deployment note from "CC BY / CC0 papers" to "the 9 CC BY papers" (the only CC0 paper is an undownloaded reserve; owner's OK) |

| # | Check (Wave B) | Status |
|---|---|---|
| A4.1 | `report:readme` twice → no diff | ✅ First run filled the block; second run "up to date (no change)", byte-identical; `--check` exit 0; nothing outside the markers changed |
| A4.2 | `check:numbers` → every result number traced to a committed file | ✅ All 112 numbers traced to the three committed results files; 0 allow-listed; block current |
| A4.3 | Clean-clone quick start through `index --dry-run` (needs the owner's OK for the arXiv download) | ✅ Owner's OK. Copy of the working tree without `.env`, `.cache`, `data/pdfs`, `data/text` (symlinked `node_modules`), key variables unset: `data:download` 20 of 20 downloaded, all SHA-256 match, 20 requests, 82 s; `index --dry-run` with outbound network blocked (`sandbox-exec`): 1,091 chunks, 302,934 tokens, est $0.00605868, "no API call was made", no cache written |
| A4.4 | No `{PLACEHOLDER}`; mermaid, links and tables render on GitHub | ✅ grep empty; 50 relative links, 0 broken. GitHub rendering: the owner checks after the push, before the tag |
| A4.5 | Judge caveat and licensing notes present | ✅ "not yet validated against human labels" in Evaluation method (the Limitations bullet was removed by the owner after the Step 4 commit); Dataset and licensing section with paper licences, arXiv attribution and the ISC code licence |
| A4.6 | `npm test`, `npm run typecheck`, CI green | ✅ typecheck 0; 961 passed, 7 skipped; CI checked after the push |

## Done

### Step 0: owner prerequisites (done 2026-12-15, tag `step-0`)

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

#### 0.3 Model speed (Apple M4, 16 GB)

Prompt: `"Explain BM25 in 3 sentences."` with `ollama run <tag> --verbose`, one model loaded at a time.

| Role | Tag | Ollama ID | Size | Eval rate | Memory pressure | Result |
|---|---|---|---|---|---|---|
| Answer model | `qwen3.5:9b-q4_K_M` (`--think=false`) | `56671c2ab938` | 6.6 GB | **18.29 tok/s** (89 tokens) | Green | Passes the ~12 tok/s bar: no need for the 4b fallback |
| Judge model | `gemma4:12b-it-qat` | `38044be4f923` | 7.2 GB | **13.45 tok/s** (564 tokens) | Yellow for a few seconds | Fast enough; kept as the judge, with the watch-point under Known issues |

Prompt eval rates (46 and 31 tok/s) came from 20–25-token prompts, where fixed overhead dominates. They say little about the ~2,200-token prompts the pipeline sends; Step 1 measured those.

Rough judge runtime from these numbers: a judge reply of ~200–300 tokens takes ~15–25 s, so 2 calls × 30 test questions ≈ 15–25 min per judged config. (Measured in Step 1: 23 min for R2.)

#### Decisions settled by Step 0

- **Q1:** answer model is `qwen3.5:9b-q4_K_M`, with `think: false`.
- **Q2:** judge model is `gemma4:12b-it-qat` (a different family from the generator, and larger than it). `gemma4:e4b-it-qat` was not pulled.
- **Qdrant v1.20.3:** Step 2 can use native hybrid queries with `{rrf: {k}}` (no `{fusion: "rrf"}` fallback needed). Stretch row S-B (server-side BM25) is possible on this version.
- `qwen3.5:4b` and the plain `gemma4:12b` tag were pulled by mistake and removed.

### Step 1: Ollama, PDF dataset and baseline eval (done 2026-12-16, tag `step-1`)

All waves verified, and the owner checked everything in Step 1 and signed it off: 5 random `per_question.jsonl` answers (q007, q015, q022, q024, q030) were all correct with the right citations. Commit `1bebd11`, tag `step-1`, pushed.

Run as waves of parallel tasks: [STEP1_PLAN.md](STEP1_PLAN.md).

| Wave | Task | Status |
|---|---|---|
| 0 | 1.0 Foundation | ✅ 2026-12-15 |
| A | A1 Dataset · A2 Embeddings + spend · A3 LLM + answer contract · A4 Eval metrics | ✅ 2026-12-15 |
| B | B1 PDF ingest · B2 Judge + generation checks | ✅ 2026-12-16 |
| C | C1 Integration · C2 Golden set | ✅ 2026-12-16 |
| D | Baseline eval run | ✅ 2026-12-16 (committed `1bebd11`, tag `step-1`) |

#### Wave 0 (1.0 Foundation)

- Installed `unpdf` 3.1.0, `ollama` 0.6.4, `zod` 4.6.7, `gpt-tokenizer` 4.1.2; dev: `typescript` 7.0.2 (now declared), `vitest` 5.1.2.
- npm scripts for all of Step 1 (several pointed at files later tasks created). `npm run query` was renamed `npm run ask`.
- `config.js`: every Step 1 constant (paths, collection naming, embedding limits and prices, spend caps, Ollama models and options, refusal sentence, prompt versions, download settings, `EVAL_TOP_K`, `RRF_K`, BM25 `k1`/`b`, eval relevance thresholds). Stale "12 off-topic questions" comment corrected.
- `env.js` validates per provider; an OpenAI key is needed only for embeddings.
- `types.js`: the shared shapes every task codes against. `ingest/normalizeText.js`: the shared normaliser.
- Checks: `npm run typecheck` exit 0; `npm test` 17/17 pass; `npm run eval:bm25` unchanged (hit@1 7/12, hit@5 11/12); all old modules import without keys.

#### Wave A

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

#### Wave B (2026-12-16)

Two terminals in parallel; both stayed inside the files they own (`chunkingDoc.js`: only `mergeSmallChunks` gained `export`).

| Task | Checks |
|---|---|
| B1 PDF ingest + chunking | **A1.2 ✅** `npm run ingest:stats` (offline, 2 s): 20 papers, 384 pages; references found in 20/20; **1,091 chunks** (p50 1,083 chars); 1 chunk outside 150–1,500 (0.09%, an 81-char M3-Embedding chunk); 98.2% of chunks have a section. Cleaned corpus 277,758 tokens; embedding input (searchText) 302,922 tokens ≈ **$0.0061** (estimate only, no API call; the reference for C1's index dry-run). Wrote `data/text/<paperId>.txt` ×20 + `_stats.json` (gitignored), the names `eval:validate` expects. Spend ledger still $0.00. Spot check: every paper's text opens with its title and authors in reading order. |
| B2 Judge + generation checks | `RUN_INTEGRATION=1 npx vitest run test/judge.test.js`: 33/33 pass, including real `gemma4:12b-it-qat` judge calls returning valid JSON. `LLM_INVALID_JSON`, timeouts and prompts that fill `num_ctx` all give `judge_error` (never 0). **Memory:** free memory 67% → 14–17% while the judge was loaded, swap did not grow (2.62 → 2.61 GB), back to 70% after unload. No swapping, so the 12B judge stayed; the first full judge run in D was the real test. |

Coordinator fix: REALM's title was missing from its text, because REALM repeats its title as the running head and P4 removed the page-1 copy too. `cleanPdfText` now takes the manifest title and keeps one page-1 header line that matches it (case and punctuation ignored); venue headers are still removed. Re-running `ingest:stats` changed only `2002.08909v1.txt` (now opens with the title); chunk count and all A1.2 checks unchanged. 2 new tests.

Whole wave: `npm run typecheck` exit 0; `npm test` 366 passed, 4 skipped (real-Ollama tests); `RUN_INTEGRATION=1` `ollama.test.js` 26/26; `npm run eval:bm25` unchanged (hit@1 7/12, hit@5 11/12; off-topic 0 / 0 / 1).

**Decisions taken during Wave B:**

- **`--min-reviewed <n>` added to `eval:validate`** (owner, 2026-12-15): fails, naming the unreviewed question ids, when fewer than n questions have `reviewed: true`. Off by default, so small test files still validate. `config.js` has `GOLDEN_MIN_REVIEWED = 40`; D's eval run must pass it, so the eval never scores unapproved questions. 21/21 validator tests pass (5 new checks).
- **A4's extra golden schema rules kept** (owner, 2026-12-15): a cross-paper question needs evidence from ≥ 2 papers; an answerable question needs key facts and ≥ 1 required quote; unknown fields are rejected (so a typo such as `absent_term` fails instead of silently skipping the check).

#### Wave C (2026-12-16)

**C1 Integration** (2026-12-16). New `store/qdrantStore.js`, `retrieval/{dense,bm25Memory,rrf}.js`, `pipeline.js` (`ask()`, `retrieve()` for D, `resolveConfig()` with threshold overrides, `configHash()`); `index.js` and `query.js` rewritten; `generateResponse.js`, `createEmbeddings.js`, `storeEmbedding.js`, `retrieveChunks.js`, `retrieveBM25.js` and `rrf.js` deleted (the last two moved under `retrieval/`); 7 new test files plus `test/helpers/fakeQdrant.js`. C1 ran an adversarial review (8 confirmed issues, none that would have broken the paid run) and fixed the 6 in its own files.

| Check | Result |
|---|---|
| A1.3 dry run | ✅ 1,091 chunks, 302,934 tokens ≈ $0.00606: identical to `ingest:stats` (0% off, limit ±5%); no API or Qdrant call; ledger unchanged |
| A1.4 index twice | ✅ First run 20 paid calls (1,091 inputs, 302,934 tokens, $0.00606), second run 20 cache-only calls at $0.00. Qdrant: **1,091 points** = chunks, status green, collection config matches |
| A1.5 no old answer path | ✅ no `responses.create` or `gpt-6-luna` left in `src/`, `scripts/`, `test/` |
| A1.6 Ollama down | ✅ `OLLAMA_HOST=http://127.0.0.1:1 npm run ask` → exactly `Ollama not reachable at http://127.0.0.1:1`, before any retrieval or paid call (ledger unchanged) |
| A1.7 Self-RAG answer | ✅ R2: cited answer ("predicting a Retrieve token, or a threshold on the probability of Retrieve=Yes") from Self-RAG §3.3, p. 6 and the RAG Survey §V.C, p. 12; 0 invalid citations. Trace: embed 63 ms, retrieve 965 ms, LLM prefill 8.2 s + generation 3.5 s, total 19.7 s; 1,634 prompt + 61 output tokens |
| A1.8 refusal | ✅ "How do I bake sourdough bread at home?" → exactly the refusal sentence, 0 citations. The model was still called (5 chunks passed the bio-tuned thresholds); D's dev tuning was to make such questions refuse before the LLM. **The PRD's France question is not a valid refusal test for this corpus:** GraphRAG's appendix F.2 evaluation prompt contains "What is the capital of France? … 'Paris'", so the pipeline correctly answered "Paris" citing it. PRD A1.8 and A3.6 now use the sourdough question |

Coordinator follow-ups (files no Wave C task owns): `buildContext.js` lost its dead legacy `filePath` branch (and its test); stale comments in `prepareChunks.js` and on `DOCUMENTS` in `config.js` updated; README and CLAUDE.md describe the paper pipeline. Checks: typecheck clean; `npm test` 445 passed before the follow-ups; `eval:bm25` unchanged (7/12, 11/12). Spend at that point: **$0.00606** in total.

**C2 Golden set** (2026-12-16). `data/eval/golden.v1.json`: 40 questions written from `data/text/`, no LLM drafting (`source: human`). **Reviewed and approved by the owner** in C2's terminal (40/40 `reviewed: true`).

| Check | Result |
|---|---|
| A1.9 `npm run eval:validate` (full) | ✅ PASS: 100 quotes (12–39 words) all resolve verbatim; 0 `absent_terms` hits; 40/40 reviewed (8 unanswerable); 20 papers searched |
| Split | ✅ dev 8 + 2, test 24 + 6 (answerable + unanswerable) |
| Type mix (PRD §8.1 scaled to 40) | ✅ factoid 8, definition 5, numeric 5, method 4, multi-hop 3, cross-paper 4, list 3, unanswerable 8 |
| Unanswerable kinds | ✅ out of corpus 3, missing detail 3, false premise 1, off topic 1 (PRD 4 : 4 : 2 : 2 scaled) |
| Coverage | ✅ evidence from all 20 papers; each cross-paper question uses 2 papers; difficulty easy 13 / med 16 / hard 11 |

#### Wave D (baseline eval run, 2026-12-16)

New `src/eval/run.js` (`npm run eval`) and `src/eval/report.js` (`npm run report`). Before the first networked run, an adversarial review (3 reviewers, each checked by a verifier) found 0 high, 1 medium and 6 low issues; all 7 were fixed. The medium one: an Ollama HTTP 500 on one judge item would have aborted the judge phase without saving anything.

- **Gate:** every invocation first runs `validateGolden()` in full mode with `minReviewed: GOLDEN_MIN_REVIEWED` (40) and refuses to start if it fails (tested: 39/40 reviewed → refused).
- **Phases:** `retrieve` (per config), `generate` (the real `ask()`, replaying the stored retrieval through a replay Qdrant client, so only Ollama is called; the ranked list must equal the scored one), `judge` (unloads every other model first; rebuilds the exact context and checks its sha256). One model in memory at a time; each LLM phase unloads its model at the end. Gen/judge caches in `.cache/gen.jsonl` and `.cache/judge.jsonl`, keyed on model digest, rendered prompt, options, prompt version and schema. Item failures are recorded and counted; only "Ollama not reachable" or "model not pulled" stops a run. Memory pressure (kernel level, free %, swap) is sampled every 5 s during the LLM phases.
- **Outputs:** `results/<date>-<split>-<hash>/summary.json`, `per_question.jsonl`, `results.md` (committed; chunk ids, scores, grades, answers and judge JSON, no chunk text, no local paths). Phase files go in `results/<runId>/tmp/` (gitignored). `summary.json` holds every PRD C6 field (golden version + sha256 + validation result, split, n_ret, n_gen, full configs + configHash, model tags + Ollama digests, prompt versions, chunker, unpdf version, Node 26.8.1, Ollama 0.40.22, hardware). `results.md` adds paired-bootstrap CIs against R2 (10,000 resamples, fixed seed).
- **Guards:** `--phase tune` and threshold overrides refuse `--split test`. Phase files record the golden sha256 and the upstream run they came from, so stale phases are never mixed into a summary.

**Threshold tuning (dev only, never test):** `npm run eval -- --phase tune --split dev` → `results/2026-12-16-dev-tune-a063672d/tuning.md`. One threshold-free R2 retrieval per dev question plus 8 invented off-topic probes, then an exact offline sweep. Thresholds only filter a top-20 list, and the dev run with the chosen values reproduced the simulated row exactly for R0, R1m and R2.

| | BM25 | Dense |
|---|---|---|
| Lowest best-gold-chunk score, 8 answerable dev questions | 12.05 | 0.449 |
| Gold chunks of multi-span questions that fall below 11 | 8.17 (q028), 8.36 / 8.70 (q027), 10.16 (q011) | none |
| Off-topic probes, top score (7 probes; World Cup probe excluded) | 6.8 – 10.5 | ≤ 0.278 |
| **Chosen** | **8.0** (was 5.5) | **0.30** (was 0.25) |

- **Dense 0.30:** every value from 0.20 to 0.43 gives the same dev metrics; it confirms the suggestion (see Resolved, "Score thresholds").
- **BM25:** the suggested ≈ 11 was **not** confirmed. It refuses all 7 probes before the LLM, but cuts 3 secondary gold chunks (R1m EvR@20 0.927 → 0.708, R2 EvR@5 0.625 → 0.594, R2 nDCG@10 0.487 → 0.436). The earlier measurement looked only at each question's best gold chunk. Probe and gold scores interleave, so no value does both. **Owner chose 8.0** (2026-12-16): every dev metric of R0, R1m and R2 stays at its threshold-free value; 4/7 probes are refused before the LLM, and the LLM refuses the other 3 itself.
- Both values carry "tuned on dev, 2026-12-16-dev-tune-a063672d" in `config.js`.
- **Out-of-ownership change (owner-approved):** `npm run eval:bm25` used `BM25_MIN_SCORE` through `retrieveLegacyBM25()`'s default and fell to 5/12, 7/12 at 8.0. New `LEGACY_BM25_MIN_SCORE = 5.5` in `config.js`, now the default of `retrieveLegacyBM25()` in `retrieval/bm25Memory.js` (2 lines). The bio numbers are back to 7/12, 11/12.

**Baseline results, test split** (`results/2026-12-16-test-19ebdbff/`, n_ret = 24, n_gen = 30):

| Config | hit@1 | hit@5 | EvR@5 | EvR@20 | MRR@10 | nDCG@10 | Retr. p50/p95 (ms) |
|---|---|---|---|---|---|---|---|
| R0 dense | 0.375 | 0.833 | 0.619 | 0.754 | 0.557 | 0.482 | 393 / 823 |
| R1m BM25 | 0.458 | 0.667 | 0.481 | 0.771 | 0.568 | 0.470 | 0 / 1 |
| R2 RRF | 0.500 | 0.708 | 0.535 | 0.792 | 0.616 | 0.537 | 244 / 247 |

- Paired bootstrap against R2: R0 is **better on EvR@5** (+0.083, CI [0.007, 0.181], 4 wins / 19 ties / 1 loss). Every other delta's CI includes 0. Fusing BM25 into the top 5 does not help on this set; Step 2's reranker was the place to recover it.
- **R2 generation** (`qwen3.5:9b-q4_K_M`, 30/30, 0 failed): citation validity 100%, citation presence 95.8%, gold cited 70.8%, correct refusal 6/6 (100%), false refusal 0/24, answer tokens mean 65 / median 56, prompt 1,790 tokens on average, E2E p50 13.0 s / p95 18.0 s (eval run, not the latency pass). The thresholds refused no test question before the LLM; all 6 unanswerable refusals came from the LLM.
- **R2 judge** (`gemma4:12b-it-qat`, 48 calls, 23 min): faithfulness **0.983** (fully faithful 91.7%, n = 24), correctness **0.604** (n = 24), relevance 2.00, **judge_error 0**, failed items 0.
- **Memory pressure:** generate phase (qwen) yellow 59/81 samples, min free 17%, swap 1.6 → 5.0 GB. **Judge phase (12B) yellow 261/278 samples (94%), min free 12%, swap 2.9 GB → peak 12.5 GB.** Chrome was not running. See Known issues, "Memory headroom".

| Check | Result |
|---|---|
| A1.10 | ✅ `summary.json` has the MUST retrieval metrics for R0, R1m and R2, the deterministic checks plus faithfulness and correctness for R2, n_ret 24, n_gen 30 and judge_error 0; `npm run report` renders `results.md` (test and dev runs) |
| A1.12 | ✅ `npm run typecheck` exit 0; `npm run eval:bm25` hit@1 7/12, hit@5 11/12 (off-topic 0 / 0 / 1); `typescript` in devDependencies |
| A1.13 | ✅ `npm run spend` $0.00608 in total (query embeddings for the whole wave: $0.000015) |
| A1.14 | ✅ `grep -n 'tuned on dev'` matches both `DENSE_SCORE_THRESHOLD` (line 235) and `BM25_MIN_SCORE` (line 250) |
| Tests | `npm test` 444 passed, 4 skipped (unchanged: D owns no test files; the runner was checked with scratch smoke tests using fake LLMs and a 2-question real-qwen run) |

### Step 2: retrieval upgrades and ablation table (done 2026-12-16, tag `step-2`)

Run as waves of parallel tasks: [STEP2_PLAN.md](STEP2_PLAN.md).

| Wave | Task | Status |
|---|---|---|
| 0 | 0.0 Foundation · 0R Re-judge R2 at judge `num_ctx` 4096 | ✅ 2026-12-16 |
| A | A1 Sparse + hybrid index · A2 Reranker · A3 Multi-query · A4 Cleanup + spot-check | ✅ 2026-12-16 |
| B | B1 Hybrid retrieval + configs · B2 Eval ablation | ✅ 2026-12-16 |
| C | Ablation run + best config | ✅ 2026-12-16 (owner signed off) |

#### Wave 0 (foundation + R2 re-judge, 2026-12-16)

**0R: R2 re-judged at judge `num_ctx` 4096** (`results/2026-12-16-test-r2-judge4096/`; `npm run eval -- --config R2 --split test --run-id 2026-12-16-test-r2-judge4096`; the committed baseline `2026-12-16-test-19ebdbff` is unchanged). Outcome under Resolved, "The 0R re-judge".

| | 8192 (Step 1 baseline) | 4096 |
|---|---|---|
| Faithfulness | 0.983 | 0.983 |
| Fully faithful | 91.7% | 91.7% |
| Correctness | 0.604 | 0.604 |
| Relevance | 2.00 | 2.00 |
| judge_error / failed | 0 / 0 | 0 / 0 |

- **All 30 questions have identical scores and verdicts** (claims, support labels, key-fact labels). In 2 of the 48 judge calls the wording changed (q002: a trailing space in the reasoning; q007: one claim rephrased, with the same verdict). That shows the context size changes llama.cpp's numerics slightly, so the re-judge was needed to prove equality rather than assume it. **The Step 1 judge numbers stand, and R2 and R3 compare under one judge setting.**
- Retrieval: 30/30 with $0 (690 cached query-embedding tokens); generation: 30/30 from the cache; judge: 48 new calls, 0 cache hits (the judge options are part of the cache key), ~25 min.
- Memory, judge phase: yellow 249 of 265 samples, free memory min 12%, median 16%, swap 1.8 → 12.6 GB peak. Chrome was open for this run. That's the same picture as Step 1 (where Chrome was closed): the 4096 setting saves no memory, as measured.

**0.0 Foundation:**

- **Install:** `@huggingface/transformers` 4.3.2 (owner-approved network). npm 11 skipped the install scripts of `onnxruntime-node`, `protobufjs` and `fsevents`. That's harmless: the macOS arm64 ONNX Runtime binary ships inside the package (`onnxruntime-node` 1.30.0 loads, with `InferenceSession` and `Tensor`), and its script only downloads CUDA binaries on Linux. No install scripts were approved.
- **npm scripts:** `eval:ablation` → `src/eval/ablation.js`, `eval:spotcheck` → `src/eval/spotcheck.js`, `models:download` → `scripts/models-download.js`, `qdrant:cleanup` → `scripts/qdrant-cleanup.js` (each file comes from its Wave A or B task).
- **`config.js`:** `MODELS_DIR` (`.cache/models`), `QDRANT_PROTECTED_COLLECTIONS` (`items`, `testData`), `REWRITE_PROMPT_VERSION`, `SPARSE_ENCODER_VERSION` (`bm25tf_fnv1a32_v1`), `HYBRID_COLLECTION`, `RERANKER_MODEL`, `RERANKER_DTYPE` (`q8`), `RERANK_TOP_N` (20), `RERANK_MIN_SCORE` (null until Wave C), `MULTI_QUERY_N` (3). `RETRIEVAL_CONFIG` stayed `R2` (R3 since Wave C).
- **`types.js`:** the draft `Reranker` became `RerankerProvider` (`id, model, dtype, warmup(), rerank()`; nothing used the draft). New `QueryRewriter` returns the rewrites only, and the caller puts the original first. New `SparseVector`. `RankedResult` gained `fusedScore` and `rerankScore`, and `RetrievalConfigId` gained `R2-t`. The trace already had `timings_ms.rerank`, `timings_ms.rewrite` and `models.rerank`.
- **Checks:** `npm run typecheck` exit 0; `npm test` 446 passed, 4 skipped (2 new smoke tests: the Step 2 constants, and the reranker library loading offline); `npm run eval:bm25` hit@1 7/12, hit@5 11/12.

#### Wave A (sparse + hybrid index, reranker, multi-query, cleanup + spot-check, 2026-12-16)

**A1: sparse encoder and hybrid collection.** `src/retrieval/sparseEncoder.js` (new) encodes `searchText` with the same tokenizer and stemmer as `bm25Memory.js`: document values are BM25-TF (`tf·(k1+1)/(tf + k1·(1-b+b·dl/avgdl))`, k1 1.2, b 0.75), term index = fnv1a32, and Qdrant supplies the IDF (`modifier: "idf"`). Queries get value 1 per unique term; a query made only of stop words gives an empty vector (handled in B1). `qdrantStore.js` gained the hybrid mode (`dense` + `sparse` named vectors; metadata records `mode: "hybrid"` and `sparseEncoder`, checked on every reuse); the dense mode is unchanged, so the Step 1 collection still validates. `index.js` gained `--collection` (dense or hybrid name only) and encodes the whole corpus in one pass (avgdl is a corpus statistic); a hybrid run writes nothing if any paper fails to chunk.
- **Corpus stats:** 1,091 chunks, 134,791 tokens, **avgdl 123.55**, **vocabulary 8,845 terms, 0 hash collisions**.
- **A2.1 passes:** 0 of 1,091 vectors have repeated or unordered indices or a value ≤ 0; two encodings are identical. Re-checked independently by the coordinator.
- **Parity with R1m (offline):** simulating Qdrant's documented IDF (`ln(1 + (N - n + 0.5)/(n + 0.5))`) over the real vectors, all 40 golden questions plus 4 off-topic probes give the same top 20 in the same order as `scoreBM25`, with no threshold and at 8.0; largest score gap 8.9e-7 (float32 storage). Re-checked independently by the coordinator. Wave C's A2.3 checked it against the live server: same candidate set on 30/30 test questions, same 20-long list on 29/30, dev identical on 10/10.
- **A2.2 passes:** `npm run index -- --yes --collection rag_papers__te3s_1536__section_v1__hybrid` created the hybrid collection and wrote 1,091 points (20 papers, points = chunks). 0 embedding requests: 20 new ledger lines, all cache-only, total spend still **$0.00608**. Readback: status green, dense 1536 Cosine + sparse `idf`, metadata as expected, exact count 1,091, 50 sampled points all with both vectors and valid sparse values. No other collection touched.

**A2: reranker.** `src/providers/rerank/{index,transformers}.js` and `scripts/models-download.js` (all new). `Xenova/bge-reranker-base` q8, 282.7 MB in `.cache/models` (gitignored). Loads once, scores all pairs in one batch; pairs over 512 tokens lose the end of the passage (rare at ≤ 1,500 chars).
- **Scores are raw logits** (`RERANK_SCORE_SCALE = "logit"`), from -10.18 to +2.85 on the benchmark passages; `sigmoid()`/`logit()` helpers exported. `RERANK_MIN_SCORE` is tuned on the logit scale. Coordinator check: a relevant passage +8.71, sourdough -7.61, an unrelated eval passage -10.16.
- **A2.6 latency** (20 real paragraphs, avg 784 chars, one batch, 10 timed runs after warm-up): **p50 1,575 ms**, p95 1,625 ms, load from disk 468 ms (first run 47.7 s including the download). 7% above PRD D11's 1.47 s, probably longer passages.
- **Memory:** the process grows from 76 MB to ~1.03 GB at load and ~1.95 GB after 20-passage batches, flat over 40 runs (no leak). Plan for ~2 GB while loaded; never alongside the gemma judge.
- **Library bug worked around:** in `@huggingface/transformers` 4.3.2 the tokenizer loader ignores the local-files-only and cache-folder options (it contacted huggingface.co on every load and remembers a missing model for the process). The provider checks the exact model files on disk first and sets the library's globals at load, so the pipeline never downloads by surprise. The real-model test makes 0 network requests.
- Tests: 33 + 1 real-model test; with `RUN_INTEGRATION=1` 34/34 (coordinator re-ran it offline).

**A3: multi-query rewriter.** `src/retrieval/rewrite.js`, `src/prompts/rewrite.v1.js` (new). `createQueryRewriter()` asks qwen (JSON schema, `think: false`) for up to `MULTI_QUERY_N` rewrites and returns only the rewrites: empty items, duplicates (case, spacing, punctuation ignored, but "C++" ≠ "C#"), copies of the original and extras are dropped. Bad JSON, a wrong shape or a timeout give `[]` plus a warning; Ollama down or the model missing throws. The question goes inside `<question>` tags (tags inside it stripped, including full-width ones) and abbreviations and method names stay as written. Each rewrite is capped at 300 characters (`MAX_QUERY_CHARS`, kept in the prompt file as part of its output format: owner-facing decision, coordinator recommends keeping it there).
- Real qwen test (coordinator, `RUN_INTEGRATION=1` with `test/ollama.test.js`): 63/63 passed. Sample rewrites keep "RAG", "Atlas" and "RAG survey" intact; **4–8 s per question**, which R4 adds to every answer.
- `rewriteDetailed()` returns model, prompt version, usage and a drop count for traces and caching; its `timings` cover only the last attempt, so B1 times the call itself.

**A4: Qdrant cleanup and spot-check export.** `scripts/qdrant-cleanup.js`, `src/eval/spotcheck.js` (new).
- **Cleanup:** dry run unless `--yes`. Deletes only names that are not protected (`items`, `testData`, checked first), start with exactly `rag_papers__`, and are not the dense or hybrid collection; the verdict is re-checked before each delete; a blank or odd prefix is refused; `--yes` is refused while `COLLECTION_PREFIX`, `EMBEDDING_MODEL` or `CHUNKER` is set in the shell. **A2.7 dry run:** 2 reads (version, list) found 3 collections (`items`, `testData`, the dense one), all kept, nothing deleted (it ran before A2.2, so the hybrid collection was not there yet). Only the owner runs `--yes`.
- **Spot-check:** `npm run eval:spotcheck -- --export --run <id> [--config <id>] [--blind] [--force]` writes `results/<id>/spotcheck.csv`: question, answer, citations, gold flags, judge scores and claim/fact verdicts, and empty owner columns. No chunk text and no judge reasoning (it can quote the context). `--blind` drops the judge columns (PRD J7); an existing CSV is never overwritten without `--force`. Two answers (q017, q024) quote ~80 characters from a paper; those answers are already in the committed `per_question.jsonl`. No CSV has been written yet.

**Wave checks (coordinator):** every changed file belongs to its own task; `npm run typecheck` exit 0; `npm test` 617 passed, 6 skipped; `RUN_INTEGRATION=1` rerank 34/34, rewrite + ollama 63/63; `npm run eval:bm25` hit@1 7/12, hit@5 11/12; `node --check` on every new file; hybrid `index --dry-run` from another folder: 0 uncached, $0. No Ollama model left loaded.

**Hand-offs to Wave B** (all handled in B1/B2): B1 extends `fakeQdrant` with sparse and prefetch queries; handles the empty sparse query vector; reranks the `searchText` form ("Title — Section: text", rebuilt from the payload) so the reranker sees the same text as dense and BM25; times the rewrite call for `timings_ms.rewrite`; for R4 applies the refusal check to the rerank score against the original question. B2 releases the reranker (or runs phases in separate processes) before the judge loads gemma.

#### Wave B (hybrid retrieval + configs, eval ablation, 2026-12-16)

**B1: hybrid retrieval and new configs.** `src/retrieval/sparse.js`, `src/retrieval/hybrid.js` (new); `src/pipeline.js`, `src/query.js`, `test/helpers/fakeQdrant.js` and tests.
- **Five new configs** in `RETRIEVAL_CONFIGS`, all on the hybrid collection (hashes as of Wave B; R3 and R4 changed in Wave C when `RERANK_MIN_SCORE` was set):

  | Config | configHash | What it does |
  |---|---|---|
  | R1q | `24b38c2fe0bb` | Qdrant sparse only (BM25-TF, server IDF), threshold 8.0 |
  | R2n | `f7416cd2a431` | One Qdrant query: dense (≥ 0.30) and sparse (≥ 8.0) prefetches, top 20 each, fused by `{rrf: {k: 60}}` |
  | R2-t | `9e04abce2b3a` | R2n with both thresholds off |
  | R3 | `1f199d050e6d` | R2n, then the reranker re-sorts the top 20 (`score = rerankScore`, `fusedScore` kept); top 5 to the LLM |
  | R4 | `c3038df04f4b` | R3 over the question plus 3 qwen rewrites, app-side RRF over the per-query fused lists before reranking |

- **R0, R1m and R2 are unchanged:** hashes `62463df905a5`, `2fd3014d30b4`, `ff9eb449790d`, identical to the Step 1 baseline summary (a test pins them; coordinator re-checked), so the Step 1 rows and the 0R re-judge still count.
- **Wave A hand-offs handled:** a stop-word-only question sends no sparse query (R1q returns nothing; R2n uses the dense prefetch alone); the reranker scores "Title — Section: text"; the rerank threshold is off while `RERANK_MIN_SCORE` is null; the rewrite call is timed in the pipeline; R4 refuses on the rerank score against the original question.
- **Replay contract:** `ask(question, {config, retrieved})` replays a stored `retrieve()` result with no embedding, Qdrant, reranker or rewrite call, and fails on a `configHash` mismatch or a missing stored result (it never falls back to a live, paid retrieval). New trace field `trace.retrieval.refused_by` (`thresholds`, `rerank_min_score`, `llm` or null), typed locally in `pipeline.js` as `PipelineTrace` (an alias of the shared `Trace` since Step 3 Wave 0).
- **Small choices:** R2n asks Qdrant for 40 points (dense top K + sparse top K, so the count is the exact candidate pool) and keeps the first 20; the order is the same. Qdrant's `score_threshold` keeps scores ≥ 8.0 where the in-memory BM25 keeps > 8.0 (differs only on an exact tie). Fusion ties are broken by chunk id. A config with `finalTopK` 0 refuses before the LLM.
- **Local smoke test** (real reranker, fake Qdrant): Self-RAG, last of 4 in the fused list, moved to first (+5.85); a sourdough chunk scored -10.18; 46 ms for 4 passages; the stored result replayed with no second Qdrant call.
- **R4 cost:** 3 extra tiny paid query embeddings per question (cached after the first run), and qwen plus the reranker (~2 GB) are loaded together during R4 retrieval.

**B2: eval ablation, R3 replay and rerank tuning.** `src/eval/run.js`, `src/eval/report.js`; `src/eval/ablation.js`, `test/evalRun.test.js` (new).
- **The reranker and the LLMs never share a process:** a run whose plan includes an R3/R4 retrieve (or tune) does every retrieve step, then stops before generate/judge and prints one follow-up command (e.g. `npm run eval -- --split test --config R2,R3 --phase generate,judge --run-id <id>`). `--phase` accepts comma lists. After an R4 retrieve the eval unloads qwen.
- **Generate** replays the stored retrieval through B1's `ask(question, {config, retrieved})`; the old replay path still works. A rerank refusal is scored on an empty list, like a threshold refusal.
- **Tune** (`--phase tune --split dev --config R3`): one threshold-free R3 retrieval per dev question and off-topic probe, then an offline sweep of `RERANK_MIN_SCORE` on the logit scale: lowest gold-chunk score vs highest probe score, midpoint suggested when there is a gap. Still refuses `--split test`.
- **`npm run eval:ablation`** retrieves each config unless its phase file is up to date, then writes `results/ablation-<date>/results.md`: configs section, n_ret, every MUST metric, paired-bootstrap CIs and W/T/L against R2, refusals before the LLM, retrieval p50/p95, reranker p50, and the R2/R3 answer rows from the newest judged run with the same config hash (warns if the two were judged differently). `--dry-run` writes to a separate `-dry` folder. The report gained a "Configs" section and the A2.3 parity line (R1m vs R1q hit@5).
- `test/evalRun.test.js`: 58 tests, covering the helpers STATUS had listed as untested plus the rerank sweep and the ablation planner.

**Coordinator fix (A4's file):** the spot-check leak guard (`chunkTextsIn`) now checks every per-retriever list, including B1's `fused` (it checked dense, bm25 and sparse by name). One new test. Nothing leaked before: the eval stores no chunk text.

**Wave checks (coordinator):** every changed file belongs to B1 or B2 (plus the fix above); `npm run typecheck` exit 0; `npm test` 737 passed, 7 skipped; `RUN_INTEGRATION=1` ollama + rerank + hybrid + rewrite 153/153; `npm run eval:bm25` hit@1 7/12, hit@5 11/12; `node --check` on every changed file; `npm run eval -- --help` lists all 8 configs and the phases. **Dry ablation over the real Step 1 phase files reproduces the baseline exactly** (R0 EvR@5 +0.083 [0.007, 0.181], 4/19/1; R2 answer row from `2026-12-16-test-r2-judge4096`, num_ctx 4096). No network call, no Ollama model left loaded.

#### Wave C (ablation run + best config, 2026-12-16, signed off by the owner)

One terminal. Every number below comes from the run folders named; nothing was copied between runs. The owner approved the Qdrant searches (tune, dev check, test ablation including R4's rewrite embeddings), chose `RERANK_MIN_SCORE` from the sweep and chose the default config.

**1. `RERANK_MIN_SCORE` = -1.45, tuned on dev** (`results/2026-12-16-dev-rerank-tune-7ca476f5/tuning.md`; `npm run eval -- --phase tune --split dev --config R3`; 10 dev questions + 8 invented off-topic probes, no test question; 18 cache-only embedding lookups, $0).

| | Rerank logit |
|---|---|
| Lowest top score over the 8 answerable dev questions (q011; also its best gold chunk) | 2.00 |
| Highest top score over the 7 off-topic probes (spider) | -4.90 |
| Unanswerable dev q035 / q036 | -3.44 / -1.14 |
| Hard probe "2018 FIFA World Cup" (its words are in the corpus) | 7.86 |

- Every value from -4.9 to 2.0 keeps every dev metric at the threshold-off value (hit@5 0.875, EvR@5 0.625, EvR@20 0.875); 3.0 and above refuse q011 and q028 (EvR@5 → 0.469). -1.45 is the midpoint (3.45 logits of margin each side). It refuses 7/7 probes (the retriever thresholds alone stop 4/7) and q035 before the LLM; the hard probe is left to the LLM's refusal. Owner-chosen. Reranker p50 1,689 ms per question here. Only 8 answerable dev questions: thin margins.
- **Dev parity, R1q and R2n** (`results/ablation-2026-12-16-dev/`, `--run-id 2026-12-16-dev-19ebdbff`, 20 Qdrant searches, $0): R1q returns the same ranked lists as R1m (same chunks, same order) on all 10 dev questions; R2n equals R2 on every metric. **`BM25_MIN_SCORE` needs no re-tune for the Qdrant sparse path** (the sparse scores are on the in-memory BM25 scale, as A1 predicted offline).
- **R2n's RRF is off by one rank from R2's**: see Known issues.

**2. Test ablation** (`results/ablation-2026-12-16/results.md`; `npm run eval:ablation -- --split test --run-id 2026-12-16-test-19ebdbff`). R0, R1m and R2 were reused from the Step 1 phase files (same config hashes, skipped by the planner); R1q, R2n, R2-t, R3 and R4 ran (150 retrievals, 0 errors). New phase files went into the baseline's gitignored `tmp/`. The `RERANK_MIN_SCORE` value changed the R3 and R4 hashes from Wave B's: **R3 `05532fc02b28`, R4 `17d6ebe61c7a`** (R1q `24b38c2fe0bb`, R2n `f7416cd2a431`, R2-t `9e04abce2b3a` unchanged).

n_ret = 24 answerable test questions; Δ = config - R2, paired bootstrap, 10,000 resamples, 95% CI.

| Config | hit@1 | hit@5 | EvR@5 | EvR@20 | MRR@10 | nDCG@10 | Δ EvR@5 vs R2 [95% CI] | W/T/L | Verdict | Refused before LLM (unans.) | Retr. p50 / p95 (ms) | Rerank p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 dense | 0.375 | 0.833 | 0.619 | 0.754 | 0.557 | 0.482 | +0.083 [0.007, 0.181] | 4/19/1 | better than R2 | 1/6 | 393 / 823 | — |
| R1m BM25 | 0.458 | 0.667 | 0.481 | 0.771 | 0.568 | 0.470 | -0.055 [-0.196, 0.087] | 2/16/6 | no significant difference | 0/6 | 0 / 1 | — |
| R2 baseline | 0.500 | 0.708 | 0.535 | 0.792 | 0.616 | 0.537 | baseline | — | — | 0/6 | 244 / 247 | — |
| R1q Qdrant sparse | 0.458 | 0.667 | 0.481 | 0.771 | 0.568 | 0.470 | -0.055 [-0.196, 0.087] | 2/16/6 | no significant difference | 0/6 | 238 / 242 | — |
| R2n native hybrid | 0.500 | 0.708 | 0.535 | 0.792 | 0.616 | 0.537 | +0.000 [0.000, 0.000] | 0/24/0 | no significant difference | 0/6 | 242 / 245 | — |
| R2-t no thresholds | 0.500 | 0.708 | 0.535 | 0.792 | 0.616 | 0.545 | +0.000 [0.000, 0.000] | 0/24/0 | no significant difference | 0/6 | 242 / 247 | — |
| R3 + reranker | 0.417 | 0.875 | 0.601 | 0.792 | 0.609 | 0.518 | +0.066 [-0.066, 0.212] | 5/15/4 | no significant difference | 3/6 | 2,224 / 2,466 | 1,843 |
| R4 multi-query + reranker | 0.417 | 0.875 | 0.594 | 0.792 | 0.608 | 0.516 | +0.059 [-0.080, 0.208] | 5/15/4 | no significant difference | 2/6 | 7,618 / 9,402 | 1,890 |

- No config refused an answerable question before the LLM. R3 hit@5 vs R2: +0.167 [0.042, 0.333], 4/20/0 (better than R2, the only R3 metric whose CI excludes 0). Paper hit@5 is 1.000 for R2, R2n, R2-t and R3.
- **R3 vs R0** (computed with `report.js`'s `pairedBootstrap` over the same phase files, not in the ablation table): EvR@5 -0.017 [-0.135, 0.111], hit@5 +0.042 [-0.083, 0.167], EvR@20 +0.037 [-0.035, 0.110]: no significant difference on any retrieval metric.
- **R4 adds nothing over R3** on this set (EvR@5 0.594 vs 0.601) at 3.4× R3's retrieval time (qwen rewrites: p50 5.0 s, 3.8–9.8 s per question in this run); 30 new rewrite-embedding requests cost $0.000028.
- **Memory, test ablation retrieval** (own sampler, 5 s, kernel pressure level): 64 samples, normal 61, warn 3 (during R4, qwen + reranker loaded together), free min 23%, swap peak 1.7 GB. qwen unloaded afterwards.

**3. R3 generation and judge on test** (run `2026-12-16-test-19ebdbff`: `--config R3 --phase generate`, then `--phase judge` as a separate process; judge `num_ctx` 4096, the same as 0R's R2 re-judge; Chrome was not running for either phase).

| | R2 (`2026-12-16-test-r2-judge4096`) | R3 | R3 - R2, paired bootstrap [95% CI], W/T/L |
|---|---|---|---|
| Faithfulness (fully faithful) | 0.983 (91.7%) | 1.000 (100.0%) | +0.017 [0.000, 0.042], 2/22/0: no significant difference |
| Correctness | 0.604 | 0.648 | +0.043 [-0.066, 0.155], 6/14/4: no significant difference |
| Citation validity / presence | 100.0% / 95.8% | 100.0% / 95.8% | |
| Gold cited | 70.8% | 87.5% | |
| Correct refusal / false refusal | 100.0% / 0.0% | 100.0% / 0.0% | |
| LLM calls / refused before LLM | 30 / 0 | 27 / 3 (q033, q034, q037: rerank threshold) | |
| E2E p50 / p95 (s) | 13.1 / 18.0 | 14.4 / 19.0 | +0.28 s [-1.19, 1.58] |
| judge_error | 0 | 0 | |

- Generation: 30/30, 27 new LLM calls (0 cache hits), qwen unloaded. Judge: 30/30, 47 new calls + 1 cache hit, gemma unloaded; refusals skipped by design.
- **A2.5 passes:** faithfulness, correctness, refusal rates and E2E p50/p95 are recorded for R3.
- **Memory (the eval's own monitor):** generate: worst yellow, 71 samples (green 13, yellow 58), free min 17%, median 19%, swap 1.7 → 5.2 GB. **Judge: worst red for the first time** (1 red sample of 263; green 23, yellow 239), free min **5%**, median 14%, swap 3.1 → **13.2 GB** peak → 10.4 GB. The judge is deterministic (temperature 0, seed 7, 0 judge errors), so this slowed the run (~22 min) without changing outputs, but it is the closest the 12B judge has come to the limit. See Known issues, "Memory headroom".
- **The rebuilt baseline summary keeps every Step 1 number:** generate/judge rebuilt `2026-12-16-test-19ebdbff/summary.json`, `per_question.jsonl` and `results.md` (owner's choice of folder). Diffed against a copy taken before Wave C (byte-identical to git HEAD): all 90 old `per_question.jsonl` lines are byte-identical, and the R0/R1m/R2 summary blocks differ only in new schema fields (`by_rule` refusal counts, `rerank_ms: null`, `rewrite_ms: null`, R2's `replay` label, a longer latency note); at the top level `models.rerank` was added and `updated_at` and `spend_total_usd` (0.00608 → 0.00610814) changed. The `results.md` judge-header quirk in that folder is under Known issues.

**4. Default config: `RETRIEVAL_CONFIG` = R3** (owner's choice). On the primary metric, R3 shows **no significant difference** from R2 (EvR@5 +0.066 [-0.066, 0.212]) or from R0. R0 is the only config that beats R2 with a CI excluding 0 (+0.083 [0.007, 0.181]), but it was never generated or judged. R3 was chosen for its hit@5 gain over R2 (significant), the best measured answers (no significant difference, but faithfulness 1.000, correctness 0.648, gold cited 87.5%) and the reranker refusing off-topic and some unanswerable questions before the LLM with no false refusals. Cost: retrieval p50 2.2 s instead of 0.24 s (E2E +1.3 s at p50) and ~2 GB RAM for the reranker. Note the choice is made on the test split, as STEP2_PLAN C.4 says; with n_ret = 24 one question moves a rate by ~0.04.

**Checks:**

| # | Result |
|---|---|
| A2.3 | **Pass.** R1m hit@5 0.667 vs R1q 0.667 on test (0.0 points); same candidate set on 30/30 test questions and the same 20-long list on 29/30; dev identical on 10/10 |
| A2.4 | **Pass.** `results/ablation-2026-12-16/results.md` has every MUST row (R0, R1m, R2, R1q, R2n, R3) plus R2-t and R4, n_ret 24, paired-bootstrap CIs and W/T/L vs R2 (EvR@5 in the main table; hit@5, EvR@5, EvR@20, MRR@10 and nDCG@10 in the delta table) |
| A2.5 | **Pass.** R3 faithfulness 1.000, correctness 0.648, correct refusal 100%, false refusal 0%, E2E p50 / p95 14.4 / 19.0 s |
| A2.6 | **Pass.** Reranker p50 1,843 ms (R3 test), 1,890 ms (R4 test), 1,689 ms (dev tune); Wave A's benchmark 1,575 ms |
| A2.7 | **Pass** (coordinator, owner-approved read, 2026-12-16). `npm run qdrant:cleanup -- --dry-run`: 4 collections (`items`, `testData` protected; dense and hybrid in use), 0 stale, nothing deleted |
| A2.8 | **Pass.** `grep -n 'tuned on dev' src/config.js` matches `RERANK_MIN_SCORE = -1.45; // tuned on dev, 2026-12-16-dev-rerank-tune-7ca476f5` (plus the two Step 1 thresholds) |
| A2.9 | **Pass.** `npm run typecheck` exit 0; `npm run eval:bm25` hit@1 7/12, hit@5 11/12 |
| A2.10 | **Pass.** `npm run spend`: today $0.00610814 (total the same), of which Wave C added $0.000028 (R4's rewrite embeddings); everything else cache-only |

**`npm test` after the run: 732 passed, 5 failed, 7 skipped.** All 5 failures pinned the "null until Wave C" `RERANK_MIN_SCORE` default; none came from the R3 default. They were in files C did not own (`test/smoke.test.js`: Wave 0; `test/hybrid.test.js`: B1), so they were left for the coordinator:
- `smoke.test.js:35` `toBeNull()` → `toBe(-1.45)`.
- `hybrid.test.js:311-312` R3/R4 `rerankMinScore: null` → `RERANK_MIN_SCORE` (imported from config).
- `hybrid.test.js:345` "null is the default": the R3 hash now equals `{rerankMinScore: RERANK_MIN_SCORE}`, and `null` gives a new hash.
- `hybrid.test.js:377` `retrievalRefusal(resolveConfig("R3"), [item(-9)])` now returns `"rerank_min_score"` (or use `{id: "R3", rerankMinScore: null}` to keep testing the off switch).
- `hybrid.test.js:545-551` "with RERANK_MIN_SCORE null (the default until Wave C)…": pass `rerankMinScore: null` explicitly in the config.

**Coordinator verification (2026-12-16):**
- **The 5 tests are fixed** as listed above (`test/smoke.test.js`, `test/hybrid.test.js`; the off switch keeps its own tests with an explicit `rerankMinScore: null`). `npm run typecheck` exit 0; `npm test` **737 passed, 7 skipped**; `RUN_INTEGRATION=1` ollama + rerank + hybrid + rewrite 153/153; `npm run eval:bm25` hit@1 7/12, hit@5 11/12. No Ollama model left loaded.
- **The Step 1 baseline is intact:** compared with git HEAD, `summary.json` lost no field and changed only `updated_at`, `spend_total_usd` and the wording of the three latency notes; all 90 original `per_question.jsonl` lines are present byte for byte (240 lines now, 30 per config).
- **The table re-derived from the raw rows** (`per_question.jsonl`) matches: hit@5 / EvR@5 / EvR@20 for all 8 configs, R3 faithfulness 1.000 (n 24) and correctness 0.648, gold cited 21/24, 6/6 unanswerable refused (3 by the rerank threshold), 0 false refusals, E2E p50 14.4 s, and R3 vs R2 on EvR@5 **5 wins / 15 ties / 4 losses**.
- `config.js` changed only in `RERANK_MIN_SCORE` and `RETRIEVAL_CONFIG`, both with comments naming their runs.

**Owner sign-off (2026-12-16):** the owner read the ablation table and checked the 5 R3 answers (q001, q007, q019, q020, q037): all OK. A2.7 passed. **Step 2 is complete**; commit `920b718` (`feat: native Qdrant hybrid search, cross-encoder reranker and ablation results`), tag `step-2`.

### Step 3: API, web page, tests and CI (done 2026-12-16, tag `step-3`)

Run as waves of parallel tasks: [STEP3_PLAN.md](STEP3_PLAN.md). The page answers over the fixed 20 papers (PDF upload is out of Step 3).

| Wave | Task | Status |
|---|---|---|
| 0 | 0.0 Foundation (Fastify, config, API contract types, CI workflow) | ✅ 2026-12-16 |
| A | A1 API server · A2 Web page · A3 Test suite (PRD gaps, fresh clone) | ✅ 2026-12-16 |
| B | Live checks, owner browser checklist, CI green | ✅ 2026-12-16 (owner signed off) |

Waves 0 and A were committed as `1bb942f`; Wave B as `30f8c07`, tagged `step-3`.

#### Wave 0 (foundation, 2026-12-16)

- **Install** (owner-approved network): `fastify` 5.12.10 (brings `pino` 10.4.0) and `@fastify/static` **11.0.0**. 9.3.0 went in first, but `npm audit` flagged two high-severity path advisories in `@fastify/static` ≤ 10.1.1 (GHSA-8pvw-jcv7-9cmj, GHSA-83w8-p2f5-377r), so it was replaced with 11.0.0 (the plan allowed "9 or later"). `npm audit` is back to the 2 pre-existing `undici` findings (see Known issues); the upgrade also removed `glob`/`minimatch` warnings. npm again skipped the `onnxruntime-node`, `protobufjs` and `fsevents` install scripts (harmless, as in Step 2).
- **npm scripts:** `serve` and `dev` (`node --watch`) → `src/server/serve.js` (A1 writes it), `test:integration` → `RUN_INTEGRATION=1 vitest run`.
- **`config.js`:** `API_HOST` (`HOST`, default `127.0.0.1`), `API_PORT` (`PORT`, default 3000; a non-integer or out-of-range value throws at import), `API_QUESTION_MAX_CHARS` 1000, `API_BODY_LIMIT_BYTES` 10,240, `LOG_LEVEL` (default `info`), `LOG_QUESTIONS` (default false), `PUBLIC_DIR`.
- **`types.js`:** the API contract (`AskRequest`, `AskResponse` with `refusedBy`, `ChunkView`, `ConfigList`, `HealthStatus`, `ApiErrorCode` incl. `BUSY`, `ApiError`), and `RefusalRule`; `Trace.retrieval.refused_by` is now part of the shared `Trace`, so B1's local `PipelineTrace` in `pipeline.js` became a plain alias (comment-only change).
- **`tsconfig.json`:** includes `public/`; `lib` adds `dom` and `dom.iterable` for the page script (the existing code still type-checks).
- **`.nvmrc`** `26`; **`.github/workflows/ci.yml`:** push and pull_request, `actions/checkout@v5`, `actions/setup-node@v5` (Node from `.nvmrc`, npm cache), then `npm ci`, `typecheck`, `test`, `eval:validate -- --schema-only`, `eval:bm25`; `contents: read`, 15-min timeout, no secrets. Parsed with Ruby's YAML loader (7 steps). First real run was A3.8 in Wave B.
- **Checks:** `npm run typecheck` exit 0; `npm test` 739 passed, 7 skipped (2 new smoke tests: the API constants, and Fastify + `@fastify/static` loading with an `inject()` round trip); `npm run eval:bm25` hit@1 7/12, hit@5 11/12; `eval:validate -- --schema-only` PASS; `RUN_INTEGRATION=1` hybrid + pipeline 75/75.

#### Wave A (API server, web page, test suite, 2026-12-16)

**A1: API server** (`src/server/app.js`, `errors.js`, `serve.js`; `test/api.test.js`, 73 tests; SYSTEM_DESIGN §8 and §12).
- `buildApp(deps)` serves `POST /api/ask`, `GET /api/chunks/:id`, `GET /api/configs`, `GET /healthz` and the page (`@fastify/static` from `public/`), exactly as typed in `types.js`. Providers are created on first use: importing or building the app needs no key and loads no model.
- **Errors:** the LLM, Qdrant client and reranker are wrapped so every error carries its source: Ollama → 503 `OLLAMA_UNAVAILABLE`, Qdrant → `QDRANT_UNAVAILABLE`, reranker → `RERANKER_UNAVAILABLE`, anything else (e.g. an embedding failure) → 500 `INTERNAL` with details only in the log. Unknown routes, malformed URLs, over-long ids and static-file client errors all return an `ApiError` (4xx), never Fastify's raw body. Fastify's silent field-dropping and type coercion are off, so extra fields and `42` for a string are 400s.
- **Queue:** one ask at a time; a request that waits longer than `LLM_TIMEOUT_MS` gets 503 `BUSY`; a queued question whose client disconnected is skipped (no paid embedding or Ollama call for nobody).
- **Logging:** one `info` line per ask (`msg: "ask"`, traceId, config, configHash, every timing, tokens, refused, refused_by, llm_called, candidates, final, invalid_citations, models, queue_ms); the question only when `LOG_QUESTIONS` is true; every logged string goes through `redactSecrets` (`sk-…`, `eyJ…`, `api_key=`, `QDRANT_API_KEY=`, `client_secret=`, quoted values, `Authorization: Basic/Bearer`), and the auth/cookie/API-key headers are redacted by path.
- `serve.js` listens on `API_HOST:API_PORT` (127.0.0.1:3000), warms the reranker first when the default config uses it, and closes cleanly on SIGINT/SIGTERM. `/healthz` checks Ollama, the collection's existence and the reranker's model files on disk (see Known issues for what it does not catch).
- An independent review (4 reviewers, each finding checked by a second agent) confirmed 11 issues, all fixed with a test that fails when the fix is reverted.

**A2: web page** (`public/index.html`, `app.js`, `render.js`, `styles.css`; `test/ui.test.js`, 54 tests).
- One column, light and dark themes, phone width, system fonts, nothing loaded from another origin; a meta Content-Security-Policy allows only the page's own files.
- Question box with a counter (`maxlength` 1,000, pinned by a test to `API_QUESTION_MAX_CHARS`), config picker from `/api/configs`, a seconds counter while a question runs, each matching `[n]` as a button plus a "Sources" list, a side panel that fetches `/api/chunks/:id` (passage text, title, section, pages, "Open on arXiv" in a new tab with `noopener noreferrer`), Escape closes it and returns focus, refusals as plain text with a one-line reason, errors in a visible area.
- **Safety:** no HTML sinks anywhere in `public/`; every link goes through `safeArxivUrl` (only `https://arxiv.org/abs/…`). Tests run the DOM builders on a fake DOM whose `innerHTML` setter throws: model text with `<img onerror>` or `<script>` stays text. Static scans catch 9 of 10 bypass variants (`el["inner" + "HTML"]` can't be caught by a text scan).
- `init()` (the browser event wiring) first ran in a real browser in the owner's A3.6 checklist (Wave B, passed).

**A3: test suite** (12 existing test files, `vitest.config.js`).
- Mapped every PRD Step 3 test item to existing tests and added only the gaps: **36 new tests** (A3's files 247 → 283), each confirmed by mutation testing (it fails when its property is broken). The real-PDF suites now skip with a reason ("skipped without data/pdfs/: npm run data:download").
- **`vitest.config.js` fix:** `RUN_INTEGRATION=0` or `=false` used to run 4 real-model blocks; now only `1` runs them (coordinator re-checked: `RUN_INTEGRATION=0` skips). `envDir: false` stops Vite reading `.env`.
- Found the one test that would have made CI red: `evalRun.test.js` "main --dry-run" ran the real golden gate, which reads `data/text/` (not in a clone).

**Coordinator fixes:**
- **CI blocker:** `ablation.main` takes an injectable `gate` (default the real `goldenGate`); the dry-run test passes a stand-in built from the committed golden file.
- `HEALTH_CHECK_TIMEOUT_MS` (3000) moved from `app.js` into `config.js` (rule 6), with a smoke assertion.
- Two comments corrected to match the code: `normalizeText.js` (NFKC turns "´" into a space + combining acute and "″" into "''" before the quote patterns run) and `citations.js` (a range longer than `MAX_RANGE` keeps its two ends, "[1-21]" → [1][21]).

**Wave checks (coordinator):** every changed file belongs to Wave 0 or its own Wave A task (plus the fixes above); `npm run typecheck` exit 0; `npm test` **902 passed, 7 skipped**; `RUN_INTEGRATION=1` ollama + rerank + hybrid + rewrite + api **226/226**; `npm run eval:bm25` hit@1 7/12, hit@5 11/12; `node --check` on every server and page file; `grep -rn innerHTML public/` empty (A3.9). **Fresh copy** (every tracked and new file, no `.env`, `data/pdfs|text`, `.cache`; outbound network blocked with `sandbox-exec`): `npm test` **897 passed, 12 skipped in 1.5 s** (A3.1: ≥ 40 tests, < 30 s, no network), typecheck 0, `eval:validate -- --schema-only` PASS, `eval:bm25` 7/12, 11/12. No Ollama model left loaded.

#### Wave B (live checks, browser checklist, CI, 2026-12-16, signed off by the owner)

Live server (`npm run serve`, owner-approved Qdrant searches and query embeddings; spend total now $0.00610844):

| # | Check | Result |
|---|---|---|
| A3.1 | `npm test` offline, ≥ 40 tests, < 30 s | **Pass.** Fresh copy with the network blocked: 897 passed, 12 skipped, 1.5 s (Wave A) |
| A3.2 | `npm run typecheck` | **Pass.** exit 0 |
| A3.3 | `GET /healthz` | **Pass.** `{"ollama":"ok","qdrant":"ok","reranker":"ok","model":"qwen3.5:9b-q4_K_M","collection":"rag_papers__te3s_1536__section_v1__hybrid","config":"R3"}`, 200 |
| A3.4 | HyDE question | **Pass.** 200 in 19.4 s (qwen's first load included): "HyDE generates a hypothetical document that answers the question [1][5]."; both citations 2212.10496v1 (Abstract p. 1, Introduction p. 2), `absUrl` https://arxiv.org/abs/2212.10496; timings embed 2,044 / retrieve 473 / rerank 1,790 / llm 9,830 / total 19,341 ms; usage 1,582 prompt + 31 output tokens |
| A3.5 | Empty and 5,000-char questions | **Pass.** Both 400 `BAD_REQUEST` ("The question is empty." / "…longer than 1000 characters."); an unknown config is also 400 |
| A3.6 | Owner's browser checklist | **Pass** (owner, all 5 steps). The server log of that session shows the HyDE question (15.2 s, answered); the sourdough refusal was then re-checked through the API: refused by `rerank_min_score` in 0.7 s without calling the LLM |
| A3.7 | One JSON trace line per query | **Pass.** One `msg: "ask"` line per question with every stage timing, token counts, refused/refused_by, llm_called, candidates, models; no key-like strings and no question text in the log |
| A3.8 | GitHub Actions | **Pass.** First run, on `1bb942f` (Waves 0 + A): green. The `step-3` commit is checked the same way |
| A3.9 | `grep -rn innerHTML public/` | **Pass.** No matches |

- Also checked: the chunk route returns the HyDE abstract (title, section, page, `absUrl`, 1,281 chars); `/` serves the page; `/.env` and `/../package.json` are 404.
- **Fix during the live run:** pino added the machine's hostname (which contains the owner's name) to every log line. `app.js` now sets `base: {pid}`, so the log has no hostname; `test/api.test.js` asserts it (73/73).
- **Step 3 complete**: commit `30f8c07` (`feat: HTTP API, chat UI with clickable citations, vitest suite and CI`), tag `step-3`.

## Not done

- **Screenshot:** dropped by the owner after Step 4; the README has no Screenshot section.
- **Human labels for the judge (PRD J7):** skipped by the owner (decision 3). The judge is not yet validated against human labels; the blind spot-check export (`eval:spotcheck --blind`) exists, but no CSV has been exported or labelled.
- **Judge canary set (PRD J6, A1.11, STRETCH):** not built.
- **Other Step 1 STRETCH items not built:** fuzzy quote matching, full-support@k and chunk recall@k, resumable indexing (PRD §10.2).
- **Warm re-run claim** (whole eval in under 2 min at $0.00) was not timed: re-running generate/judge would overwrite the recorded memory samples of the real run.
- **Latency pass** (PRD §10.1; STRETCH script writing `results/latency-<date>.json`): not run. The E2E p50/p95 numbers come from the eval runs.
- **Generation and judge for R0 and R4:** R0 (the best EvR@5) and R4 were retrieved but never generated or judged (R0's is a Step 1 STRETCH item, R4's a Step 2 STRETCH item).
- **Step 2 STRETCH rows not run:** R3-x (`mxbai-rerank-xsmall-v1`), CH2 and CH3 (fixed-size chunking), E1 (`text-embedding-3-large` at 1536; PRD Q3 stays open), S-B (Qdrant server-side BM25), the citation judge, self-consistency and cross-judge (J8).
- **Golden set stretch to 60 questions:** not done; the set has 40 hand-written questions.
- **Step 3 STRETCH:** SSE streaming endpoint, coverage report, ESLint + Prettier.
- **Step 4 STRETCH:** separate `docs/architecture.md` / `EVALUATION.md` / `DEPLOYMENT.md` and a static `public/results.html`.
- **Out of scope (roadmap):** PDF upload in the web page (open decision: fixed 20 papers vs upload), deployment, TypeScript migration, demo video, blog.

## Known issues (open)

- **Soft refusals are not detected** (Wave D). For q005 qwen wrote "the context does not specify…" instead of the exact refusal sentence, so it counts as an answer without a citation (the 1 miss in citation presence), not as a refusal. Its retrieval had no gold chunk in the top 5.
- **"Gold cited" undercounts when another passage states the same fact** (Wave D). q012 is correct (8,192 tokens) and cites the M3 abstract, but relevance comes only from the golden quote's span elsewhere in the paper, so it counts as not gold-cited.
- **The judge looks lenient** (R2 faithfulness 0.983, 22 of 24 answers fully faithful; R3 1.000). It has not been canary-tested (J6) or validated against human labels (J7, skipped by the owner), so only relative comparisons hold.
- **`npm audit`: 2 vulnerabilities (1 high, 1 moderate) in `undici`**, pulled in by `@qdrant/js-client-rest` ≥ 1.19. They predate Step 1. The only automatic fix downgrades the Qdrant client to 1.18 (breaking), so it was not applied. Re-check when a newer Qdrant client ships. Exposure is low: the client only talks to our own Qdrant cluster.
- **Reserve paper titles are unverified.** The 3 reserves (ColBERT, C-Pack, Adaptive-RAG) have titles from memory, not from the PRD or arXiv. The download ran without `--refresh-meta`. They only matter if a reserve replaces a paper; in that case run `npm run data:download -- --refresh-meta --meta-only` first (1 arXiv request).
- **Memory headroom on the 16 GB laptop is thin for the 12B judge.** History: in Step 0 pressure went yellow for a few seconds; in Wave D's first judge run it stayed yellow for 94% of 278 samples (free min 12%, swap peak 12.5 GB, Chrome not running), which met the rule set before Step 1 to switch to `gemma4:e4b-it-qat` (6.1 GB, not pulled, needs approval for the download). The owner kept the 12B judge. The 0R re-judge was the same picture (yellow 249 of 265, swap peak 12.6 GB), and the R3 judge run in Step 2 Wave C hit red for the first time (1 of 263 samples, free min 5%, swap peak 13.2 GB, Chrome closed). Outputs are unaffected (temperature 0, fixed seed, 0 judge errors); runs are only slower (~90 s per item during Wave D's swapping). Generation with qwen alone was also yellow 73% of the time in Wave D. Mitigations in place: one model loaded at a time (`keep_alive: 0`, `OLLAMA_MAX_LOADED_MODELS=1`), Chrome and other heavy apps closed, the reranker never in the same process as the judge. Lowering `num_ctx` does not help (see Resolved). The remaining lever is the e4b judge; if it is ever used, re-judge R2 and R3 with it and disclose the smaller judge in the README.
- **R2n's RRF is off by one rank from R2's** (found in Step 2 Wave C; B1's file, not changed): Qdrant's server-side RRF counts ranks from 0, so a chunk at rank r scores 1/(60 + r - 1) where the app's `rrf.js` gives 1/(60 + r) (e.g. 1/61 = 0.016393 vs 1/62 = 0.016129 at rank 2 of one list), i.e. R2n behaves like app RRF with k = 59, plus a different tie-break. On test R2n has the same candidate set as R2 on 29/30 questions and the same top-5 order on 29/30, with identical metrics; on dev it changes 3 top-5s (q011, q028, q035; in q011 a tie swap at ranks 5/6 brings a different non-gold chunk into the top 5) and 1 candidate set at rank 20 (q006), all with identical gold grades and metrics. Harmless for the results; worth a sentence in the README if R2n is presented as "the same as R2".
- **The baseline folder's `results.md` judge header is misleading for R3:** `results/2026-12-16-test-19ebdbff/results.md` prints R2's num_ctx 8192 for the folder, although R3 was judged at 4096. Compare R2 and R3 answers in the ablation table, which takes R2 from the 4096 re-judge and labels num_ctx per row.
- **`/healthz` checks the reranker files exist, not that they load:** damaged files that fail to load still show "ok" (documented in SYSTEM_DESIGN §12).
- **Framing:** the meta CSP cannot forbid framing; the server could send `frame-ancestors 'none'` (or `X-Frame-Options: DENY`). Optional: not a real risk on a local page (a framed page can't submit without the user typing).
- **Test-suite nits:** `fakeQdrant.js` has no `retrieve` (`api.test.js` adds its own); `judge.test.js` and `rewrite.test.js` load `.env` into the test process without needing it.
- **`per_question.jsonl` is large** (659 KB for the test run in Step 1): each line keeps the ranked list plus both raw retriever lists. Fine to commit; trim the raw lists if size matters.
- **Cosmetic:** two author names keep a stray combining breve (`O ̆guz` in DPR, one in ColBERTv2).

## Resolved

- **Score thresholds were the bio-corpus values** (`DENSE_SCORE_THRESHOLD` 0.25, `BM25_MIN_SCORE` 5.5). Resolved in Step 1 Wave D: dense **0.30** and BM25 **8.0**, tuned on dev ("tuned on dev, 2026-12-16-dev-tune-a063672d"; the bio fixture keeps `LEGACY_BM25_MIN_SCORE` 5.5). Step 2 Wave C added the reranker threshold **-1.45**, also tuned on dev (`2026-12-16-dev-rerank-tune-7ca476f5`). On the papers the old values let off-topic questions reach the LLM; the LLM then refused correctly, at ~10 s instead of ~1 s. The pre-tuning measurement (coordinator, 2026-12-16, dev split only plus 6 invented off-topic probes; no test questions used; $0.0000049), kept for the record:

  | | BM25: best correct chunk | BM25: top score | Dense: best correct chunk | Dense: top cosine |
  |---|---|---|---|---|
  | 8 answerable dev questions | 12.05 – 30.17 | 13.75 – 32.52 | 0.449 – 0.672 | 0.547 – 0.729 |
  | 5 off-topic probes (sourdough, pizza, iPhone, stock price, spiders) | | 4.37 – 10.51 | | 0.109 – 0.169 |
  | "Who won the 2018 FIFA World Cup?" (in RAG, RETRO and Atlas) | | 19.51 | | 0.308 |
  | 2 unanswerable dev questions (on-topic) | | 11.03, 16.70 | | 0.516, 0.576 |

  - BM25 caused the leak: at 5.5 it passed 5–10 chunks for the off-topic probes (exactly the 5 that sent sourdough to the LLM). Dense at 0.25 already passed 0 for all five.
  - Suggested then: `BM25_MIN_SCORE` ≈ 11 (midpoint of the 10.5 / 12.05 gap; the paper corpus roughly doubled BM25 scales) and `DENSE_SCORE_THRESHOLD` ≈ 0.30 (midpoint of 0.17 / 0.45; 0.45 would cut q028's correct chunk at 0.449; any value 0.2–0.43 gives identical top-20 results on dev). Together they refused all 5 off-topic probes before the LLM; 5.5 was far too low. Wave D confirmed 0.30 but not 11, which cut 3 secondary gold chunks; the owner chose 8.0 (see Wave D).
  - Margins were thin (8 answerable dev questions; BM25 scores grow with query length), which is why Wave D confirmed with the full dev metrics.
  - No threshold separates on-topic unanswerable questions (they score like answerable ones on both retrievers): the LLM's refusal handles those, by design. The reranker threshold later refused q035 (dev) and q033, q034, q037 (test) before the LLM.
- **The judge `num_ctx` question.** After Wave D the options were to switch the judge to e4b or lower its `num_ctx`. Measured (coordinator, 2026-12-16): with a 2,616-token prompt, Ollama's resident memory was 8,317–8,624 MB at `num_ctx` 8192 and 8,544–8,546 MB at 4096, and free memory 24–27% vs 29–30%. That is under 100 MB on 8.5 GB: Gemma 4's sliding-window attention keeps its KV cache small, so the weights are what fill memory. The owner set `JUDGE_OPTIONS.num_ctx` to **4096** anyway (2026-12-16); the largest judge call (2,799 prompt + 490 output tokens) fits. The 12B judge stays. The open memory concern is under Known issues.
- **The 0R re-judge.** The Step 1 baseline was judged at 8192, so R2 was re-judged at 4096 in Step 2 Wave 0 (`results/2026-12-16-test-r2-judge4096/`): identical scores and verdicts on all 30 questions (faithfulness 0.983, correctness 0.604, 0 judge errors); only the wording changed in 2 of 48 judge calls. The Step 1 judge numbers stand, and every judged row of the ablation table uses the same judge setting.
- **Unit tests for `eval/run.js`:** added in Step 2 Wave B (`test/evalRun.test.js`, 58 tests).
- **`RERANK_MIN_SCORE` null until Wave C:** set to -1.45 in Step 2 Wave C; the 5 tests that pinned the null default were fixed by the coordinator (737 passed, 7 skipped).
- **Two old Qdrant collections** (`items` and `testData`, from before this project; the code reads neither). Owner decision (2026-12-16): leave them as they are. They are protected in `qdrant:cleanup` (`QDRANT_PROTECTED_COLLECTIONS`); never delete them unless the owner asks.
- **The PRD's France refusal question** answered "Paris" from GraphRAG's appendix F.2. PRD A1.8 and A3.6 now use the sourdough question (Step 1 Wave C).
- **`@fastify/static` path advisories** (GHSA-8pvw-jcv7-9cmj, GHSA-83w8-p2f5-377r in ≤ 10.1.1): replaced 9.3.0 with 11.0.0 in Step 3 Wave 0.
- **Hostname in the server log** (it contains the owner's name): `base: {pid}` since Step 3 Wave B, asserted by `test/api.test.js`.
