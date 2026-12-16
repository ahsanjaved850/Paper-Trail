# Step 2 plan: tasks you can run in parallel

**Status:** Wave 0 done (2026-12-16; 0R: R2 re-judged at 4096, identical scores). Wave A done (2026-12-16; hybrid collection indexed, 1,091 points, $0). Wave B done (2026-12-16; 5 new configs, ablation tooling, baseline hashes unchanged). Wave C done (2026-12-16; R3 is the default, `RERANK_MIN_SCORE` -1.45; owner signed off, A2.7 passed). **✅ Step 2 done.**

This splits PRD Step 2 ("retrieval upgrades and ablation table", [PRD.md](PRD.md) §9) into tasks for several Claude Code terminals, in the same way as [STEP1_PLAN.md](STEP1_PLAN.md):
- Each task has a list of files it **owns**, and only that task edits them.
- Tasks in the same wave own different files, so they can run at the same time.
- A wave starts only after the previous wave is verified.

**Goal.** Move hybrid search into Qdrant, add a cross-encoder reranker, and measure each change against the Step 1 baseline. The baseline to beat is on the test split (`results/2026-12-16-test-19ebdbff/`):
- R2 has evidence recall@5 (EvR@5) 0.535 and EvR@20 0.792.
- R0 (dense only) is clearly better on EvR@5, at 0.619.

So the problem is the order of the top 5, not the candidate pool. The pool of 20 already holds most of the evidence, and that is the job a reranker does.

```mermaid
flowchart LR
  F[0.0 Foundation] --> A1[A1 Sparse encoder + hybrid index]
  F --> A2[A2 Reranker provider]
  F --> A3[A3 Multi-query rewrite]
  F --> A4[A4 Cleanup + spot-check export]
  J[0R Re-judge R2 at num_ctx 4096] --> C
  A1 --> B1[B1 Hybrid retrieval + configs]
  A2 --> B1
  A3 --> B1
  F --> B2[B2 Eval: ablation, R3 replay, rerank tuning]
  B1 --> C[C Ablation run + best config]
  B2 --> C
  A4 --> C
```

| Wave | Terminals | Tasks | Owner time |
|---|---|---|---|
| 0 | 2 | 0.0 Foundation, 0R Re-judge R2 | Approve `npm install` (network) and the Qdrant search for 0R |
| A | up to 4 | A1, A2, A3, A4 | Approve the re-index (A1: $0, Qdrant writes), the model download (A2: about 280 MB from Hugging Face) and the cleanup dry run (A4: Qdrant read) |
| B | up to 2 | B1, B2 | None (offline and local) |
| C | 1 | C | Approve the eval's Qdrant searches; **read the ablation table and check 5 R3 answers (30 min)** |

**Priorities (PRD §8.2):**

| Priority | Configs and items |
|---|---|
| MUST | R1q, R2n, R3 (retrieval for all three; generation and judge for R3); `RERANK_MIN_SCORE` tuned on dev; the ablation table with paired-bootstrap CIs against R2; the cleanup script; the default config set to the best one |
| SHOULD | R2-t, R4 (multi-query retrieval), the spot-check CSV export |
| STRETCH | Not planned here: R3-x, CH2, CH3, E1, S-B. Add a wave after C if there is time. |

---

## Rules for every terminal

These are the same rules as in Step 1.

1. **Edit only the files your task owns.** If you need a change in a file you don't own, stop and report it. Don't make the change.
2. **No git commands, and no `npm install`.** Wave 0 installs every dependency. The owner commits after each wave.
3. **No `.env` access.** Never read, print or edit it.
4. **Ask before anything paid or networked.** That covers any Qdrant read or write, any OpenAI call, the Hugging Face model download and `npm run index` without `--dry-run`. Local Ollama calls and local reranker runs are free and need no approval.
5. **Never delete a Qdrant collection.** The owner keeps `items` and `testData`, and the Step 1 collection stays as well. Only A4's script deletes anything, and only when the owner runs it with `--yes`.
6. **Use the shared contracts** in `src/types.js` and the constants in `src/config.js` (Wave 0 writes both). Don't redefine shapes, and don't add constants anywhere else. If a constant is missing, report it.
7. **Test only your own files**, with `npx vitest run test/<your files>` and `node --check <file>`. Other terminals may have half-finished files, so a whole-project `npm run typecheck` can fail for reasons that aren't yours. The coordinator runs the full checks after the wave.
8. **One Ollama model in memory at a time.** Unload a model when you finish with it (`ollama stop <tag>`).
9. **Finish with a report**: the files you changed, the checks you ran and their output, anything not done, and anything you need from another task.

**Prompt to paste into each terminal** (replace `A2`):

```
Read CLAUDE.md and docs/STEP2_PLAN.md. Do task A2 only, following the
"Rules for every terminal". Edit only the files A2 owns. When done, run
A2's checks and report the results.
```

**Closing each wave (coordinator):**
- Follow CLAUDE.md "Closing a wave": `npm run typecheck && npm test && npm run eval:bm25` (which must stay at hit@1 7/12 and hit@5 11/12), then the wave's checks below.
- Record the results in STATUS, then commit once the owner agrees.
- Step 2 gets one commit per wave and the tag `step-2` at the end.

---

## Wave 0

### 0.0 Foundation (1 terminal, ~30 min)

Sets up everything the parallel tasks share, so they never edit the same file.

**Owns:** `package.json`, `package-lock.json`, `src/config.js` (new Step 2 constants only), `src/types.js`, `test/smoke.test.js`.

**Do:**
- **Install** (ask the owner first, because it uses the network): `@huggingface/transformers@4.3.2` (PRD D11).
- **npm scripts**, each pointing at a file a later task creates:

  | Script | File |
  |---|---|
  | `models:download` | `scripts/models-download.js` |
  | `qdrant:cleanup` | `scripts/qdrant-cleanup.js` |
  | `eval:spotcheck` | `src/eval/spotcheck.js` |
  | `eval:ablation` | `src/eval/ablation.js` |

- **`config.js`** (PRD §5.3). Every new value carries a comment:

  | Constant | Value |
  |---|---|
  | `SPARSE_ENCODER_VERSION` | `"bm25tf_fnv1a32_v1"` |
  | `HYBRID_COLLECTION` | `collectionName({mode: "hybrid"})`, which gives `rag_papers__te3s_1536__section_v1__hybrid` |
  | `RERANKER_MODEL` | `"Xenova/bge-reranker-base"` |
  | `RERANKER_DTYPE` | `"q8"` |
  | `RERANK_TOP_N` | `20` (rerank the whole fused list) |
  | `RERANK_MIN_SCORE` | `null` (no threshold until Wave C tunes it on dev) |
  | `MODELS_DIR` | `<root>/.cache/models` (gitignored through `.cache/`) |
  | `MULTI_QUERY_N` | `3` |
  | `REWRITE_PROMPT_VERSION` | `"rewrite.v1"` |
  | `QDRANT_PROTECTED_COLLECTIONS` | `["items", "testData"]` (owner decision: never deleted) |

  Leave `RETRIEVAL_CONFIG` at `"R2"`; Wave C changes it.
- **`types.js`:**
  - Add `SparseVector` (`{indices: number[], values: number[]}`, with indices unique and ascending).
  - Add `RerankerProvider` (`{model, dtype, warmup(): Promise<void>, rerank(query, passages: string[]): Promise<number[]>}`, which returns one score per passage, in input order).
  - Add `QueryRewriter` (`{rewrite(question, n): Promise<string[]>}`).
  - Add two optional fields to `RankedResult`: `fusedScore` (the RRF score before reranking) and `rerankScore`.
- The Step 1 pipeline must keep working without changes.

**Check:** `npm install && npm run typecheck && npm test && npm run eval:bm25` all exit 0. `node -e "import('@huggingface/transformers')"` loads the package.

### 0R Re-judge R2 at judge `num_ctx` 4096 (coordinator or a second terminal, ~25 min of background run)

The Step 1 baseline was judged at `num_ctx` 8192, and the judge now runs at 4096. This task re-judges R2 so that R2 and R3 are compared under the same judge settings. It also warms the judge cache, so Wave C's R2 row costs nothing.

**Owns:** `results/<new runId>/` only.

**Do:**
1. Start it **before 0.0 edits `config.js`**: the run loads `config.js` once, at start.
2. Run `npm run eval -- --config R2 --split test --run-id 2026-12-16-test-r2-judge4096`:
   - Ask the owner first. Retrieval does a Qdrant search, and the query embeddings are cached, so it costs $0.
   - Generation comes from the cache (same qwen settings).
   - The judge runs fresh.
3. Don't overwrite `results/2026-12-16-test-19ebdbff/`, which is the committed baseline.
4. Close Chrome during the judge phase and record memory pressure.

**Check:**
- 0 judge errors, and the summary records `num_ctx` 4096.
- Faithfulness and correctness are recorded next to the 8192 values (0.983 and 0.604) in STATUS.
- A difference larger than one or two questions gets a note.

---

## Wave A (up to 4 terminals)

### A1 Sparse encoder and hybrid index (~60 min, network: Qdrant writes)

**Owns:** `src/retrieval/sparseEncoder.js` (new), `src/store/qdrantStore.js`, `src/index.js`, `test/sparseEncoder.test.js` (new), `test/qdrantStore.test.js`, `test/indexCli.test.js`, `test/helpers/fakeQdrant.js`.

**Do:**
- **`sparseEncoder.js`** (PRD D10):
  - Use the same tokenizer and stemmer as `bm25Memory.js` (`tokenizeText.js`), on the same `searchText`.
  - Hash each term with `fnv1a32`.
  - Document values are BM25-TF: `tf·(k1+1) / (tf + k1·(1 − b + b·dl/avgdl))`, using `BM25_K1`, `BM25_B` and the real average chunk length over the 1,091 chunks.
  - The query vector gives each unique query term the value 1. Qdrant's `modifier: "idf"` supplies the IDF.
  - Indices are unique and ascending. When two terms hash to the same index, sum their values and count the collisions.
  - Export `encodeDocuments(chunks)`, which returns `{vectors, avgdl, collisions}`, and `encodeQuery(text)`.
- **`qdrantStore.js`:**
  - Add a hybrid collection spec: named `dense` (cosine, 1536) plus `sparse` with `modifier: "idf"`.
  - Validate both on reuse, in the same way as the dense collection is validated today.
  - `toPoints()` carries the sparse vector when one is given.
  - Export `SPARSE_VECTOR = "sparse"`.
  - The dense collection and its code path stay exactly as they are.
- **`index.js`:**
  - Add `--collection <name>`, which accepts the dense name (the default) or `HYBRID_COLLECTION`.
  - Hybrid indexing reuses the embedding cache, so it makes 0 OpenAI calls.
  - `--dry-run` prints the sparse stats (avgdl, vocabulary size, collisions).
- **`fakeQdrant.js`:** support sparse vectors in upserts, so A1's tests pass. B1 extends it in Wave B.

**Check:**
- **A2.1:** for a known chunk, the indices are unique and ascending, the values are > 0, and the result is the same on every run.
- **A2.2** (ask the owner): `npm run index -- --yes --collection rag_papers__te3s_1536__section_v1__hybrid` makes 0 embedding API calls (the ledger shows cache-only calls), and the points carry both vectors. A Qdrant count gives 1,091.

### A2 Reranker provider (~45 min, network: one model download)

**Owns:** `src/providers/rerank/index.js` (new), `src/providers/rerank/transformers.js` (new), `scripts/models-download.js` (new), `test/rerank.test.js` (new).

**Do:**
- **`transformers.js`:**
  - A `RerankerProvider` on `@huggingface/transformers` (`AutoTokenizer` and `AutoModelForSequenceClassification`, `RERANKER_MODEL`, `dtype: RERANKER_DTYPE`, cache in `MODELS_DIR`).
  - It runs as a lazy singleton, so the model loads once per process, on first use.
  - It scores (query, passage) pairs in one batch and returns plain numbers, documenting whether they are logits or sigmoid scores. `RERANK_MIN_SCORE` is tuned on that scale.
  - Tests use a fake model; one optional real test runs behind `RUN_INTEGRATION=1`.
- **`index.js`:** `getReranker()` and `createReranker(opts)`.
- **`scripts/models-download.js`:** downloads and warms the model into `MODELS_DIR` (ask the owner first), then prints the size on disk and the latency.

**Check:**
- **A2.6:** p50 latency for reranking 20 real passages from `data/text`, over 10 runs after warm-up. PRD D11 measured 1.47 s.
- Report the memory used once the model is loaded.

### A3 Multi-query rewrite (SHOULD, ~40 min, local Ollama only)

**Owns:** `src/retrieval/rewrite.js` (new), `src/prompts/rewrite.v1.js` (new), `test/rewrite.test.js` (new).

**Do:**
- `rewrite.js` implements `QueryRewriter`: it returns up to `MULTI_QUERY_N` rewrites of a question through the `LLMProvider` (qwen, JSON schema `{queries: string[]}`, `think: false`).
- On invalid JSON it returns `[]` and records a warning, so the caller retrieves with the original question alone. It never throws for that.
- Duplicate and empty rewrites, and copies of the original question, are dropped. The original is not included in the result: B1 puts it first.
- The prompt is versioned (`REWRITE_PROMPT_VERSION`), and it treats the question as data.

**Check:** unit tests with a mocked LLM, plus one real qwen call behind `RUN_INTEGRATION=1` that returns 3 different rewrites.

### A4 Qdrant cleanup and spot-check export (~40 min, network: one Qdrant read)

**Owns:** `scripts/qdrant-cleanup.js` (new), `src/eval/spotcheck.js` (new), `test/qdrantCleanup.test.js` (new), `test/spotcheck.test.js` (new).

**Do:**
- **`qdrant-cleanup.js`:**
  - Lists every collection. A collection is a candidate for deletion only if all three hold:
    1. Its name starts with `COLLECTION_PREFIX + "__"`.
    2. It is not the dense collection or `HYBRID_COLLECTION`.
    3. It is not in `QDRANT_PROTECTED_COLLECTIONS`.
  - Every other collection is listed as "kept, not ours" and never touched.
  - `--dry-run` is the default. Deleting needs `--yes`, and each deleted name is printed.
- **`spotcheck.js`:**
  - `--export --run <runId> [--config R3]` writes a CSV of every question to `results/<runId>/spotcheck.csv`. Each row has the question, the answer, the cited sections and pages, the judge's scores, and empty columns for the owner's labels.
  - The CSV holds no chunk text, because it is committed. The PRD's 40-item spot-check covers both splits, so the script takes several runs.

**Check:**
- **A2.7** (ask the owner): `npm run qdrant:cleanup -- --dry-run` lists every collection with its verdict. There are 6 or fewer. `items` and `testData` show as kept.
- Unit tests use a fake client.

---

## Wave B (up to 2 terminals)

### B1 Hybrid retrieval and new configs (~75 min, offline: unit tests with fakes)

**Owns:**
- New: `src/retrieval/hybrid.js`, `src/retrieval/sparse.js`, `test/hybrid.test.js`.
- Existing: `src/pipeline.js`, `src/query.js`, `test/pipeline.test.js`, `test/queryCli.test.js`, `test/helpers/fakeQdrant.js`.

**Do:**
- **`sparse.js`** (R1q): a sparse-only `query` on `HYBRID_COLLECTION` using `encodeQuery`, with `score_threshold: bm25MinScore`.
- **`hybrid.js`** (R2n):
  - Makes one `client.query(collection, {prefetch: [{query: dense, using: "dense", limit: denseTopK, score_threshold}, {query: sparse, using: "sparse", limit: bm25TopK, score_threshold}], query: {rrf: {k: rrfK}}, limit: evalTopK, with_payload: true})`.
  - Server 1.20.3 supports `{rrf: {k}}`. Keep the `{fusion: "rrf"}` branch for servers older than 1.16.
- **New configs in `RETRIEVAL_CONFIGS`:**

  | Config | What it does |
  |---|---|
  | R1q | sparse only |
  | R2n | native hybrid |
  | R2-t | R2n with both thresholds off (SHOULD) |
  | R3 | R2n, then the reranker on the top `RERANK_TOP_N`, re-sorted by `rerankScore`; the top 5 go to the LLM |
  | R4 | R3 over the original question plus `MULTI_QUERY_N` rewrites, fused by RRF before reranking (SHOULD) |

- **`ResolvedConfig` gains:**
  - `reranker` (`{model, dtype}` or `null`), `rerankTopN`, `rerankMinScore`.
  - `multiQueryN` and `rewritePromptVersion`, for R4.
  - These are hashed into `configHash`. R0, R1m and R2 keep their behaviour exactly.
- **Refusal rule for R3:** if the top `rerankScore` is below `rerankMinScore` (when that is not null), refuse without calling the LLM. The trace records which rule refused.
- **Contract for B2:** `ask(question, {config, retrieved})` takes a stored `retrieve()` result, skips retrieval, and checks that its `configHash` matches. The eval then replays R3 without Qdrant and without the reranker. For R3 and R4, `retrieve()` returns `ranked` with `score = rerankScore` and also keeps `fusedScore`. The trace fills the existing `timings_ms.rerank` and `timings_ms.rewrite` fields and sets `models.rerank`.
- **`query.js`:** `--config` accepts the new ids. The help lists them.
- **`fakeQdrant.js`:** supports `query` with `prefetch` and RRF, and sparse queries.

**Check:**
- Unit tests for every config with fakes: the prefetch request shape; the R3 order follows the reranker; the R3 threshold refuses with no LLM call; `ask` with `retrieved` makes no retrieval call; R0, R1m and R2 tests are unchanged.
- One local smoke test with a real reranker and a fake Qdrant.

### B2 Eval: ablation, R3 replay and rerank tuning (~75 min, offline)

**Owns:**
- `src/eval/run.js`, `src/eval/report.js`.
- New: `src/eval/ablation.js`, `test/evalRun.test.js`.

**Do:**
- **`GEN_JUDGE_CONFIGS = ["R2", "R3"]`.** The generate phase replays through B1's `ask(question, {config, retrieved})` contract instead of the replay Qdrant client. Keep the old path working for R0, R1m and R2 until B1 lands, then switch every config to the contract.
- **Tune phase:**
  - `--phase tune --split dev --config R3` sweeps `RERANK_MIN_SCORE` offline from one threshold-free R3 retrieval per dev question and per off-topic probe.
  - It reports the lowest gold-chunk rerank score against the highest probe score, the same way as Step 1's `tuning.md`.
  - It still refuses `--split test`.
- **`eval:ablation`:**
  - `ablation.js --split test --configs R0,R1m,R2,R1q,R2n,R2-t,R3,R4` runs the retrieval phase for each config (skipping any whose phase file is up to date).
  - It then writes `results/ablation-<date>/results.md`: one table with every config, `n_ret`, every MUST metric, paired-bootstrap CIs against R2, wins/ties/losses, retrieval p50 and p95, and reranker p50.
  - It takes the generation and judge rows (R2 and R3) from the run folder they live in.
- **Report:** a "Configs" section listing what each config changes, and an "A2.3 parity" line for R1m vs R1q hit@5.
- **`test/evalRun.test.js`:** unit tests for the pure helpers listed as missing in STATUS (`percentile`, `sweepThresholds`, `pairedBootstrap`, `summarizeMemory`, `planSteps`, `parseArgs`), plus the new rerank sweep and ablation planner.

**Check:**
- Unit tests pass.
- `npm run eval -- --help` lists the new configs and phases.
- A dry ablation over fake phase files renders a correct table.

---

## Wave C

### C Ablation run and best config (1 terminal, ~45 min plus ~45 min of background runs)

**Owns:**
- `results/`, `docs/STATUS.md`.
- In `src/config.js`: the `RERANK_MIN_SCORE` value and its comment, and the `RETRIEVAL_CONFIG` default.

**Do:**
1. **Tune on dev only.** Run `npm run eval -- --phase tune --split dev --config R3` and choose `RERANK_MIN_SCORE`. Write "tuned on dev, <runId>" next to it. Check that R2n and R1q on dev are close to R2 and R1m. If the sparse scores sit on a different scale from the in-memory BM25, re-tune `BM25_MIN_SCORE` for R1q and R2n on dev and record it.
2. **Retrieval on test:** run `npm run eval:ablation -- --split test` for R0, R1m, R2, R1q, R2n, R2-t, R3 and R4.
3. **Generation and judge for R3 on test.** The R2 judge comes from the cache warmed by 0R. Keep one model loaded at a time, close Chrome, and record memory pressure.
4. **Choose the best config** using test EvR@5, with its CI against R2, and answer quality. Set `RETRIEVAL_CONFIG` to it, with a comment giving the run id. If nothing beats R2 with a CI that excludes 0, say so. Then pick on latency and simplicity, and use the words "no significant difference".
5. Update STATUS with the full table, the A2 checks and the memory notes. List 5 random R3 answers from `per_question.jsonl` for the owner.

**Check:**

| # | Check |
|---|---|
| A2.3 | R1m vs R1q hit@5 are within 5 points, or STATUS explains the difference |
| A2.4 | The ablation `results.md` has every MUST row, plus CIs and `n_ret` |
| A2.5 | R3 has faithfulness, correctness, refusal rates and latency p50/p95 |
| A2.6 | Reranker p50 is recorded |
| A2.7 | There are 6 or fewer collections |
| A2.8 | `grep -n 'tuned on dev' src/config.js` also matches `RERANK_MIN_SCORE` |
| A2.9 | `npm run typecheck` and `npm run eval:bm25` pass |
| A2.10 | `npm run spend` is $0.10 or less for the day |

The owner reads the ablation table and checks 5 R3 answers. Then commit `feat: native Qdrant hybrid search, cross-encoder reranker and ablation results` and tag `step-2`.

---

## Not in Step 2

These issues stay open in STATUS and are not part of this plan:
- Soft refusals are not detected.
- "Gold cited" undercounts.
- The judge looks lenient (its canary test J6 and the human check J7 come with the spot-check labels).
- Unverified reserve titles.
- The `undici` audit warning.

Each would change how R2 and R3 are scored, so fix any of them before the Wave C run or after `step-2`, never in the middle of the run.
