# PRD: PaperTrail, Evaluated RAG over RAG Research Papers

> *Ask anything about your documents. Every answer is cited to the page.*

**Status:** Draft v2 · **Date:** 2026-12-15 · **Owner:** Ahsan · **Repo:** [github.com/ahsanjaved850/Paper-Trail](https://github.com/ahsanjaved850/Paper-Trail)

PaperTrail is a retrieval-augmented generation (RAG) system that answers questions about 20 arXiv research papers on RAG and retrieval. Every answer carries clickable citations down to the paper, section and page. It is a CV/portfolio project for a developer learning RAG. What sets it apart from a typical "chat with your PDFs" demo is measurement: a frozen golden test set, retrieval metrics (hit@k, evidence recall, MRR, nDCG) and a disclosed LLM-judge setup back every retrieval change, and an ablation table shows what each one is worth. Everything runs on an M4 MacBook with 16 GB. A local Ollama model writes the answers and acts as the judge, Qdrant Cloud's free tier stores the vectors, and the only money spent is on OpenAI embeddings (expected well under $1 for the day). Readers: the owner, the AI coding agents who carry out each step, and recruiters or reviewers who open the repo.

**How to read this:** §0 is the one-page plan for today. §1–13 are the requirements. §14–15 are reference detail for the agents that implement each step.

Labels used in this PRD:
- **MUST**: required for the step to count as done.
- **SHOULD**: expected, but it can slip if time runs out.
- **STRETCH**: optional. Do it only after every MUST in that step passes.

---

## 0. Today at a glance

Times are working durations, not clock times. The whole plan is roughly **12–13 hours of work**, so expect it to run into the evening or carry over to tomorrow. The checkpoints below keep it on track.

| Step | MUST deliverables | One command that proves it | Cut first (already STRETCH unless noted) |
|---|---|---|---|
| 0 (owner, ~45 min) | Ollama and models, Qdrant cluster active, OpenAI credit, `.gitignore`, first commit, GitHub repo | `ollama list && git log --oneline` | — |
| 1 (agent, ~4.5 h) | Paper corpus indexed. Ollama answers with page citations. 40 human-reviewed questions. R0/R1m/R2 retrieval metrics. R2 generation + judge. Thresholds re-tuned on dev. | `npm run eval -- --config R2 --split test && npm run report` | Canaries, fuzzy quote matching, full-support@k and chunk recall@k, resumable indexing, LLM-drafted questions |
| 2 (agent, ~3 h) | Native Qdrant hybrid, cross-encoder reranker, R1q/R2n/R3 retrieval metrics, R3 generation + judge, bootstrap CIs against R2 | `npm run eval:ablation` | R4 and R2-t (SHOULD), then R3-x, CH2, CH3, citation judge, E1, S-B |
| 3 (agent, ~3 h) | Fastify API, chat UI with clickable citations, vitest suite, GitHub Actions CI, per-query trace logs | `npm test && npm run typecheck` plus a green Actions run | SSE, coverage, `.nvmrc`, ESLint, latency script |
| 4 (agent, ~1.5 h) | README (including architecture, evaluation method and deployment prep sections), `docs/STATUS.md` | `npm run report:readme` (a second run gives no diff) | Separate `docs/architecture.md`, `EVALUATION.md`, `DEPLOYMENT.md`; CHANGELOG; results page |

**Checkpoints (go/no-go):**
- **After ~4.5 h on Step 1.** If Step 1 is not verified, apply the Step 2 cut list now: Step 2 does only R1q, R2n, R3 and the R3 generation + judge run.
- **After ~3 h on Step 2.** If Step 2 is not verified, stop any R4 or SHOULD runs and commit what is measured. Step 3 builds API, tests and CI first, and the UI last.
- **After ~3 h on Step 3.** If Step 3 is not verified, Step 4 writes only the README and `docs/STATUS.md`.

**Failure path (every step):** if a step fails verification, its agent has a 30-minute timebox to fix it. After that, the failing item goes into `docs/STATUS.md` under "Not done", the step is committed and tagged anyway, and the next step starts.

---

## 1. Background and current state

### 1.1 What exists today (verified 2026-12-15)

| Area | State |
|---|---|
| Repo | `/Users/ahsanjaved/Desktop/Paper-Trail`, branch `main`, pushed to GitHub as `ahsanjaved850/Paper-Trail` (initial commit `a6472fb`). Node v26.8.1, ESM, plain JS type-checked by `tsc` (`allowJs`, `checkJs`, `strict: false`, `noEmit`). |
| Dependencies | `openai` 7.74.0, `@qdrant/js-client-rest` 1.20.0, `dotenv` 18.0.10. Dev: `@types/node` only. `typescript` 7.0.2 is in `package-lock.json` only as an auto-installed peer dependency (`"peer": true`). It is not declared, so `npm run typecheck` relies on a transitive `tsc`. |
| Pipeline | `src/papertrail/`, 18 files, 1,099 lines. Indexing: load → clean → section-aware chunk → embed → upsert. Querying: embed → dense search in Qdrant plus in-memory BM25 → RRF k=60 → top 5 → OpenAI Responses API answer. |
| Corpus | 4 Wikipedia-style bios in `src/docs/*.txt` (180 KB, 270 chunks, max 1,476 chars). |
| Models | Embeddings: OpenAI `text-embedding-3-small`, 1536-d. Generation: OpenAI Responses API, model `gpt-6-luna` (to be replaced). |
| Vector DB | Qdrant Cloud. The old `testData` collection was deleted by the owner. The baseline now writes to a collection named `papertrail` (`COLLECTION_NAME` in `config.js`), which does not exist yet, so a re-index is needed. |
| Scripts | `index`, `query` (both paid; not run since the changes), `eval:bm25` (local), `typecheck`, and a placeholder `test`. |
| Not present | Tests, lint, CI, API server, UI, PDF support, Ollama. |
| Legacy | `src/qdrant_demo/*.ts`: an older, unrelated demo. `tsconfig` includes it, and it fails on a second run because it calls `createCollection` without checking first. |

The last four improvement passes (bug fixes, cleanup, robustness, retrieval quality) added deterministic sha256 → UUID point ids, an idempotent `ensureCollection()`, lazily created shared clients, environment validation, embedding batching, a pure cached BM25 index, Wikipedia text cleaning, section-aware chunking, one shared `prepareChunks()` with a `"Title — Section:"` prefix, and a homemade stemmer. Constants were centralised in `config.js`, but only partly: BM25 `k1`/`b`, RRF `k`, the prompt and the stop words still live in their own modules.

### 1.2 Measured numbers (local, no network)

`npm run eval:bm25`, run 2026-12-15, takes about 0.13 s.

| Metric | Result |
|---|---|
| BM25 hit@1 | 7/12 now. Before the retrieval-quality pass it was 6/12 (older code, which can't be re-run). |
| BM25 hit@5 | 11/12 now (9/12 before). |
| Off-topic questions that still return results | 1 of 3. "Boiling point" scores 5.70 against a cutoff of 5.5. |
| `npx tsc --noEmit` | exit 0 |

**Never run since the changes:** dense retrieval, `ensureCollection` and upsert against Qdrant, embedding batching, RRF over real dense and BM25 results, LLM generation and citation formatting. `DENSE_SCORE_THRESHOLD=0.25` is an unmeasured guess.

### 1.3 Known limitations that this PRD fixes

| Limitation | Where | Fixed in |
|---|---|---|
| Ingestion assumes Wikipedia `.txt` (hard-coded document list, Wikipedia cleaning rules, person-name prefix) | `config.js:23-32`, `cleanText.js`, `chunkingDoc.js`, `prepareChunks.js:15-18` | Step 1 |
| Citations point at "Paragraph N" (chunk position), not page or section | `buildContext.js:14`, `generateResponse.js:7` | Step 1 |
| Generation is tied to a paid OpenAI chat model. Answers are free text with no token or latency logging. | `generateResponse.js` | Step 1 |
| No embedding provider interface, token count, cost estimate, spend guard or ledger | `createEmbeddings.js` | Step 1 |
| `OPENAI_API_KEY` required for every run | `env.js:6` | Step 1 |
| Positional point ids leave orphan points when a document re-chunks into fewer chunks. An existing collection's vector config isn't checked. No payload indexes. | `storeEmbedding.js` | Step 1 (ids, validation), Step 2 (named and sparse vectors) |
| BM25 lives in memory, is rebuilt from local files in every process, and can drift from what is in Qdrant | `retrieveBM25.js` | Step 2 |
| Thresholds were tuned on the questions they are reported on. `BM25_MIN_SCORE` (calibrated on 4 bios) has a 0.2 margin; `DENSE_SCORE_THRESHOLD` is a guess. | `config.js:59,71` | Step 1 (re-tune both on the dev split), Step 2 (`RERANK_MIN_SCORE`) |
| Vocabulary misses (the "partner" question), and the name prefix hurt 2 name-heavy queries | `tokenizeText.js`, `prepareChunks.js:41` | Step 2 (reranker; multi-query if R4 runs) |
| Eval: 12 hand-written questions, loose phrase matching, BM25 only, no MRR or nDCG, no answer-quality metric, no saved results | `eval/bm25Eval.js` | Step 1 |
| `config.js:63,67` says "12 off-topic questions", but the repo has 3 | `config.js` | Step 1 (correct the comment) |
| `rrf.js` assumes `payload` is not null, and truncates to `topN` (`query.js` passes 5), so deeper metrics can't be computed | `rrf.js`, `query.js:26` | Step 1 |
| Query is hard-coded, with no CLI argument and no timing | `query.js:9` | Step 1 |
| `typescript` is not a declared devDependency | `package.json` | Step 1 |
| No tests, no CI. `tsconfig` type-checks the unrelated demo. | `package.json:13`, `tsconfig.json` | Step 3 |
| `.claude/settings.local.json` is ignored only by the owner's global git ignore file, not by the repo's `.gitignore` | `.gitignore` | Step 0 |

---

## 2. Goals and non-goals

### 2.1 Goals (all must hold by the end of today)

| # | Goal | How it is checked |
|---|---|---|
| G1 | Answer questions about 20 RAG papers, with citations that resolve to paper, section and page | `npm run ask -- "<q>"` returns `{answer, citations[]}`, and every citation maps to a stored chunk |
| G2 | **Measured** evaluation: a frozen golden set, retrieval metrics and judged answer quality, with honest statistics | `results/<runId>/summary.json` and `results.md` are generated, not typed by hand |
| G3 | **Retrieval engineering** backed by ablation rows: native Qdrant hybrid (dense + sparse) and a cross-encoder reranker; query rewriting if time allows | An ablation table with one factor changed per row |
| G4 | **Production-quality engineering**: provider interfaces, idempotent re-index, a spend guard and ledger, caching, structured logs, tests, CI | `npm test` and `npm run typecheck` pass locally and in GitHub Actions |
| G5 | **Clear presentation**: README, architecture diagram, and a results table built only from generated numbers | Step 4 acceptance criteria |
| G6 | Near-zero cost. OpenAI embeddings are the **only** paid API. | `npm run spend` prints the total of every paid call; no other paid calls exist in the code |

### 2.2 Non-goals (explicitly out of scope)

- **RAGFlow**, or any other hosted or packaged RAG framework (LangChain, LlamaIndex and similar). The point is to show you can build it yourself.
- **Migrating to TypeScript.** Deferred. The code stays JS checked by `tsc --noEmit`.
- **Paid LLM calls of any kind** for generation, judging, query rewriting or question generation. ChatGPT Plus does not include API access, and the owner does not want paid LLM usage.
- **Live deployment, demo video and blog post.** These are owner tasks. This PRD only gets the project ready for them (§10.7).
- Multi-user features, authentication, accounts, chat history storage.
- Fine-tuning any model.
- OCR, image and figure understanding, accurate table extraction.
- A corpus beyond 20 papers, or automatic ingestion of new papers.
- Docker. It is not installed, and nothing in the plan needs it today.

### 2.3 Assumptions and dependencies

- The OpenAI API account has prepaid credit (Step 0.5). Without it, nothing can be indexed.
- The Qdrant Cloud free cluster is active, not suspended (Step 0.4).
- A GitHub repo exists and `main` is pushed before Step 3 (Step 0.8), because CI needs it.
- Ollama and the models (~13 GB) are downloaded in Step 0.
- The owner is available for ~2.5–3 h of review at fixed times: golden-set review (~60 min, mid Step 1) and verification at each checkpoint (20–30 min each). The 40-item judge spot-check can happen later.
- The laptop stays on power, and no other heavy work runs on it during generation and judge runs.

---

## 3. Users and user stories

| User | Needs |
|---|---|
| **Owner (Ahsan)**, a developer learning RAG | Understand every component. Run everything on a laptop for free. End up with numbers to put on a CV. |
| **Implementation agents** (one per step) | Unambiguous scope, file names, commands and acceptance checks, and no hidden decisions. |
| **Recruiter or reviewer** | A 2-minute README skim that shows what was built, how it was measured, and what each technique contributed. |
| **Demo user** (later, owner-hosted) | Ask a question about RAG research, get a grounded answer, click a citation to see the source passage. |

| ID | Story | Acceptance |
|---|---|---|
| US1 | As a demo user, I ask "How does Self-RAG decide when to retrieve?" and get a short answer with `[n]` citations | Answer in under 30 s (p95, non-streamed). Every `[n]` resolves. |
| US2 | As a demo user, I click `[2]` and see the passage, paper title, section, page and an arXiv link | The side panel shows the chunk text and `https://arxiv.org/abs/<id>` |
| US3 | As a demo user, I ask something the papers don't cover and the system says so | Exact refusal sentence. If no chunk passes the thresholds, no LLM call is made. |
| US4 | As the owner, I run one command and get a results table comparing configs | `npm run eval -- --config <id> --split test` writes `results/<runId>/results.md` |
| US5 | As the owner, I re-index without paying twice and without stale points | A second `npm run index` makes 0 embedding API calls and reports $0.00. The point count equals the chunk count. |
| US6 | As the owner, I see what an indexing run will cost before paying | `npm run index -- --dry-run` prints the token count and $ estimate, and makes no API call |
| US7 | As a reviewer, I see CI green and tests covering the core logic | GitHub Actions badge. `npm test` covers chunker, cleaner, sparse encoder, fusion, metrics, citation parser, spend estimator and ledger. |
| US8 | As the owner, I can see where the time goes for each query | Each query logs a trace with per-stage ms and token counts |
| US9 | As an implementation agent, I can swap the embedding model or LLM through config alone | Changing `EMBEDDING_MODEL` or `CHAT_MODEL` in config or `.env` needs no code edit. A mismatched collection is refused with a clear error. An embedding model with no entry in the price table is refused by the spend guard. |

---

## 4. Constraints and principles

| # | Constraint / principle | Requirement (testable) |
|---|---|---|
| C1 | **Near-zero cost** | The only paid API is OpenAI embeddings. Paid calls happen **only** through `EmbeddingProvider.embed()`, which appends every call (index and query, with tokens, model, $ and caller) to `.cache/spend.jsonl`. `npm run spend` prints the total. Only `index` needs the pre-flight guard: it counts uncached tokens, prints `tokens` and `est $`, and aborts if the estimate is above `EMBED_MAX_USD` (default **$0.25**) unless `--yes` is passed. `--dry-run` makes no API call. A model with no price in `EMBED_PRICE_PER_1M_USD` is refused, never estimated as $0. |
| C2 | **Laptop-only** (M4, 16 GB unified memory, 114 GB free disk) | At most one Ollama model loaded at a time during eval (generation phase, then judge phase). Models are pinned to explicit quantization tags. No step needs more than ~12 GB for models. |
| C3 | **Qdrant Cloud free tier** | Free tier: 1 GB RAM, 0.5 vCPU, 4 GB disk, 1 node; suspended after 1 week without use, deleted after 4 weeks of inactivity if not reactivated ([Qdrant docs](https://qdrant.tech/documentation/cloud/create-cluster/), verified 2026-12-15). Design budget: all collections together use < 200 MB. Estimate: ~900 chunks × 1536 × 4 B ≈ 5.5 MB per collection, plus payload. At most 6 collections at once; old experiment collections are deleted by script. |
| C4 | **Local LLM via Ollama** | Generation, judging and query rewriting all go through one `LLMProvider` backed by Ollama at `OLLAMA_HOST` (default `http://127.0.0.1:11434`). When generation is enabled, the pipeline runs an Ollama health check **at start, before retrieval**. No OpenAI chat or Responses calls remain in the code. |
| C5 | **Provider-agnostic interfaces** | `EmbeddingProvider {id, model, dim, maxInputTokens, embed(texts), estimateCost(texts)}`, `LLMProvider {health(), generate({system, messages, format, options}) → {text, usage, timings}}`, `Reranker {id, score(query, passages) → number[]}`. Pipeline code imports only the interfaces and the factory. |
| C6 | **Reproducibility** | Every results file records: golden-set version and sha256, split, `n_ret` and `n_gen` (§8.3), the full config, `configHash`, model tags and Ollama digests, prompt versions, parser and chunker versions, Node and Ollama versions, and hardware. Temperature 0 and a fixed seed for generation and judging. Pinned arXiv versions. |
| C7 | **Deterministic ids** | `paperId` = arXiv id with version (for example `2005.11401v4`). `chunkId` = UUID formatted from `sha256(paperId + "|" + chunkerVersion + "|" + chunkText)`. Re-indexing first deletes all points for that `paperId` (filter on a payload index), then upserts. Re-running gives the same ids and point count. |
| C8 | **One chunk preparation for every retriever** | Dense, sparse (Qdrant), in-memory BM25 (baseline), reranker and eval resolution all read from **one** `prepareChunks()` output (`searchText` with the title–section prefix, and `text` without it). A unit test asserts that the dense and sparse encoders receive the same `searchText` per chunkId. |
| C9 | **One text normalisation** | A single `normalizeText()` (NFKC, de-hyphenation, whitespace collapse, quote and dash unification) is used by the PDF cleaner, the chunk character offsets and golden-evidence resolution. |
| C10 | **Secrets** | `.env` is never committed, printed or logged. `.env.example` lists every variable with no values. `OPENAI_API_KEY` is required only when an embedding call is about to happen. Qdrant keys never reach the browser. CI uses no secrets. Logs redact anything that looks like a key. |
| C11 | **Data licensing** | PDFs, extracted text and chunk dumps are never committed (`data/pdfs/`, `data/text/`, `data/chunks/` are gitignored). Only the CC0 metadata manifest, the download script, and golden questions with short quotes are committed (§7.4). |
| C12 | **Honesty** | No number appears in the README unless the eval scripts generated it. Small-judge and self-judging caveats are disclosed. Differences whose CI includes 0 are reported as "no significant difference". Every comparison uses the same baseline (R2). |

---

## 5. Architecture

### 5.1 Target data flow

```mermaid
flowchart LR
  subgraph Ingest["Indexing (npm run index)"]
    M[data/papers.manifest.json] --> DL[scripts/download-papers.js<br/>1 req / 3.5 s+, sha256 check]
    DL --> PDF[(data/pdfs/*.pdf<br/>gitignored)]
    PDF --> EX[unpdf per-page text]
    EX --> CL[cleanPdfText + normalizeText<br/>stamps, page nos, headers,<br/>de-hyphenate, cut References]
    CL --> CH[paper chunker<br/>section headings, page spans,<br/>char offsets]
    CH --> PC[prepareChunks<br/>searchText = Title — Section: text]
    PC --> SG{spend guard<br/>est cost ≤ EMBED_MAX_USD?}
    SG -->|cache miss| EMB[EmbeddingProvider.embed<br/>OpenAI text-embedding-3-small<br/>every call → spend.jsonl]
    SG -->|cache hit| EC[(.cache/embed)]
    EMB --> EC
    PC --> SP[sparse encoder<br/>tokenize + stem + fnv1a32 + BM25 TF]
    EC --> UP[upsert batches<br/>delete-by-paperId first]
    SP --> UP
    UP --> Q[(Qdrant Cloud free<br/>named vectors: dense + sparse idf<br/>payload indexes: paperId, year)]
  end

  subgraph Query["Query (CLI / POST /api/ask)"]
    U[question] --> HC{Ollama health check}
    HC --> RW{multi-query?<br/>R4 only}
    RW --> QE[embed query<br/>cached, ledgered]
    RW --> QS[sparse query vector]
    QE --> HY[Qdrant Query API<br/>prefetch dense 20 + sparse 20<br/>fusion RRF]
    QS --> HY
    Q --> HY
    HY --> RR[Reranker<br/>bge-reranker-base q8<br/>20 → 5]
    RR --> TH{top score ≥ threshold?}
    TH -->|no| REF[refuse, no LLM call]
    TH -->|yes| CTX[buildContext<br/>numbered chunks 1..5]
    CTX --> LLM[LLMProvider: Ollama<br/>JSON schema output]
    LLM --> PP[parse + validate citations]
    PP --> OUT[answer + citations + trace]
  end

  subgraph Eval["Evaluation (npm run eval)"]
    G[data/eval/golden.v1.json] --> RES[resolveEvidence<br/>quote → char span → graded chunks]
    RES --> RM[retrieval metrics]
    OUT --> GJ[judge phase: Ollama judge model<br/>separate process phase]
    GJ --> REP[results/runId/<br/>summary.json, results.md,<br/>per_question.jsonl]
    RM --> REP
  end
```

The diagram shows the end state after Step 2. In Step 1 the query path is the **ported baseline**: dense search in Qdrant, in-memory BM25 over the same chunks, app-side RRF, no reranker, no rewriting. In every config the retriever returns a ranked list of at least 20 for the metrics, and only the top `FINAL_TOP_K` (5) go to the LLM.

### 5.2 Module plan

Code lives under `src/` (renamed from `src/basic-rag/` to `src/papertrail/` on 2026-12-15, D17, then flattened into `src/` on 2026-12-16). New subfolders group the code by concern.

| Path | Status | Change |
|---|---|---|
| `config.js` | **Changed** | Manifest path, collection naming, chunk params for papers, retrieval params (including BM25 `k1`/`b` and RRF `k`), model tags, cost config, prompt versions. Every tunable value lives here. |
| `env.js` | **Changed** | Validation per provider: OpenAI key only when embedding; `OLLAMA_HOST` with a default; Qdrant URL and key. |
| `clients.js` | **Changed** | OpenAI client used only for embeddings, plus the Qdrant client. |
| `providers/embedding/index.js` | **Added** | Factory and `EmbeddingProvider` JSDoc typedef |
| `providers/embedding/openai.js` | **Added** (from `createEmbeddings.js`) | Batches of ≤ 2048 inputs and ≤ 250k tokens per request (a safety margin under the 300k API limit, because the local token count may differ slightly from OpenAI's). Empty-input check, re-ordering by index, token counting, `estimateCost`, and a ledger write in `embed()`. |
| `providers/llm/ollama.js` | **Added** (replaces `generateResponse.js`) | `/api/chat` via the `ollama` npm package. `format` takes a JSON schema. Returns usage and timings (ns → ms). `health()`: server up and model pulled. |
| `providers/rerank/transformers.js` | **Added** (Step 2) | Lazy singleton, explicit `dtype`, `env.cacheDir = .cache/hf` |
| `cache.js` | **Added** | Content-addressed disk cache, JSONL (D16), for embed, gen, judge, rewrite and rerank |
| `spendGuard.js` | **Added** | Estimate, cap, unknown-model refusal, ledger read/write, `npm run spend` |
| `ingest/manifest.js` | **Added** | Loads and validates `data/papers.manifest.json` |
| `ingest/loadPdf.js` | **Added** | `unpdf` `extractText(pdf, {mergePages: false})` → `{pages[], meta}` |
| `ingest/cleanPdfText.js` | **Added** | See §7.5 |
| `ingest/normalizeText.js` | **Added** | The shared normaliser (C9) |
| `ingest/chunkPaper.js` | **Added** | Academic heading detection. Reuses `splitLongText` and `mergeSmallChunks` from `chunkingDoc.js`. Each chunk records `pageStart`, `pageEnd`, `charStart`, `charEnd`. |
| `cleanText.js`, `chunkingDoc.js`, `loadDocument.js` | **Kept** | Used for the `.txt` fixture corpus (smoke tests). `chunkingDoc.js` exports its helpers. |
| `prepareChunks.js` | **Changed** | Title prefix for papers. Payload `{chunkId, paperId, arxivId, title, year, section, pageStart, pageEnd, charStart, charEnd, text, chunkerVersion}`. Drops `subjectNames` for papers. |
| `storeEmbedding.js` → `store/qdrantStore.js` | **Changed** | `ensureCollection` validates the existing config (dim, distance, named vectors, sparse) and refuses a mismatch. Collection metadata records model, dim and chunker. Delete-by-`paperId`, then batched upsert. Payload indexes on `paperId` and `year`. |
| `retrieval/dense.js` (from `retrieveChunks.js`) | **Changed** | Named vector `dense` |
| `retrieval/bm25Memory.js` (from `retrieveBM25.js`, `tokenizeText.js`) | **Kept** | Offline baseline and test oracle |
| `retrieval/sparseEncoder.js` | **Added** (Step 2) | Client-side BM25-TF sparse vectors (D10) |
| `retrieval/hybrid.js` | **Added** (Step 2) | One Qdrant Query API call: prefetch dense and sparse, then RRF |
| `retrieval/rrf.js` | **Changed** | Null-safe payload. `k`, weights and `topN` from config. The eval calls it with `topN=20`. |
| `retrieval/rewrite.js` | **Added** (Step 2, SHOULD) | Multi-query with the local LLM (3 rewrites) |
| `pipeline.js` | **Added** | `ask(question, config) → {answer, citations, trace}`. Shared by the CLI, the API and the eval. |
| `prompts/answer.v1.js`, `prompts/judge.v1.js` | **Added** | Versioned prompt templates; the version string goes into cache keys |
| `buildContext.js` | **Changed** | Numbered chunks `[n] (Title, §Section, p. X)` |
| `citations.js` | **Added** | Parses `[n]`, validates against the context, maps to chunk metadata |
| `index.js` | **Changed** | Manifest-driven. `--dry-run`, `--yes`, `--collection`, `--chunker`. STRETCH: resumable (§10.2). |
| `query.js` | **Changed** | `npm run ask -- "question" [--config R3] [--json]` |
| `eval/bm25Eval.js` | **Kept** | Smoke test on the bio fixtures (no network) |
| `eval/validateGolden.js`, `eval/resolveEvidence.js`, `eval/metrics/*.js`, `eval/judge/*.js`, `eval/run.js`, `eval/report.js`, `eval/spotcheck.js` | **Added** | See §8 and §14. `eval/canaries.js` is STRETCH. |
| `server/app.js`, `server/routes/*.js` | **Added** (Step 3) | HTTP API |
| `public/index.html`, `public/app.js`, `public/style.css` | **Added** (Step 3) | Minimal chat UI |
| `scripts/download-papers.js`, `scripts/spend.js`, `scripts/models-download.js`, `scripts/qdrant-cleanup.js` | **Added** | Dataset download, ledger total, reranker warm-up, deleting experiment collections |
| `src/qdrant_demo/*.ts` | **Moved** | The owner moved it, with the 4 bios, to a top-level `qdrant_demo/` (2026-12-16); `tsconfig` still includes it (Q8 resolved). |
| `test/**/*.test.js` | **Added** (Step 3; metric and spend tests can come in Step 1) | vitest |
| `.github/workflows/ci.yml` | **Added** (Step 3) | |

Data and outputs:

| Path | Committed? | Contents |
|---|---|---|
| `data/papers.manifest.json` | Yes (CC0 metadata) | `{id, version, title, firstAuthor, year, license, absUrl, pdfUrl, sha256, pages, shortName}` |
| `data/pdfs/`, `data/text/`, `data/chunks/` | **No** (gitignored) | Downloaded PDFs, extracted text, chunk dumps |
| `data/eval/golden.v1.json` | Yes | Questions, short reference answers in the owner's words, key facts, short evidence quotes (§7.4) |
| `data/eval/canaries.v1.json` | Yes (STRETCH) | Planted-error answers for checking the judge |
| `results/<date>-<configHash>/` | Yes | `summary.json`, `results.md`, `per_question.jsonl` (chunk ids and scores, not chunk text) |
| `.cache/` | **No** | embed, gen, judge, rerank, hf models, `spend.jsonl` |

### 5.3 Configuration surface

Values come from `config.js`, and some can be overridden by environment variables. Secrets come only from `.env`.

| Key | Default | Env override | Notes |
|---|---|---|---|
| `EMBEDDING_PROVIDER` | `openai` | yes | |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | yes | |
| `EMBEDDING_DIM` | from the provider (1536) | — | Not set separately |
| `EMBED_PRICE_PER_1M_USD` | `{ "text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13 }` | — | D1. A model missing here is refused by the spend guard. |
| `EMBED_MAX_USD` | `0.25` | yes | Spend cap per `index` run |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | yes | |
| `CHAT_MODEL` | `qwen3.5:9b-q4_K_M` (pending, Q1) | yes | |
| `JUDGE_MODEL` | `gemma4:e4b-it-qat` (pending, Q2) | yes | |
| `LLM_OPTIONS` | `{temperature: 0, seed: 42, num_ctx: 8192, num_predict: 512}`, `think: false` | — | |
| `QDRANT_URL`, `QDRANT_API_KEY` | — | `.env` only | |
| `COLLECTION_PREFIX` | `rag_papers` | yes | Full name `<prefix>__<modelSlug>_<dim>__<chunkerId>__<dense\|hybrid>`, e.g. `rag_papers__te3s_1536__section_v1__dense`. `modelSlug()` maps `text-embedding-3-small` → `te3s` and `-large` → `te3l`; any other model name is lowercased with non-alphanumerics replaced by `-`. |
| `CHUNKER` | `section_v1` | yes | `fixed512_o64` (CH2), `fixed256_o32` (CH3) |
| `MIN_CHUNK_CHARS` / `MAX_CHUNK_CHARS` | start at 150 / 1500; re-tune for papers | — | |
| `KEEP_APPENDICES` | `true` | — | References are always cut |
| `DENSE_TOP_K`, `SPARSE_TOP_K` | 20, 20 | — | Candidate pool |
| `EVAL_TOP_K` | 20 | — | Length of the ranked list kept for metrics |
| `FINAL_TOP_K` | 5 | — | Chunks sent to the LLM |
| `RRF_K` | 60 | — | |
| `BM25_K1`, `BM25_B` | 1.2, 0.75 | — | |
| `BM25_MIN_SCORE`, `DENSE_SCORE_THRESHOLD` | re-tuned on the dev split in Step 1 | — | Comment records "tuned on dev, <runId>" |
| `RERANKER_MODEL` | `Xenova/bge-reranker-base` (dtype `q8`) | yes | |
| `RERANK_MIN_SCORE` | tuned on the dev split in Step 2 | — | Refuse below this |
| `MULTI_QUERY_N` | 3 (R4 only) | — | |
| `RETRIEVAL_CONFIG` | best config after Step 2 | yes | Named ablation config |
| `PORT`, `HOST` | `3000`, `127.0.0.1` | yes | API |

---

## 6. Technical decisions

| # | Decision | Choice | Alternatives considered | Rationale | Status |
|---|---|---|---|---|---|
| D1 | Embedding model | OpenAI `text-embedding-3-small`, 1536-d, $0.02 per 1M tokens, 8,192-token input limit, at most 2048 inputs and 300k tokens per request ([OpenAI pricing](https://developers.openai.com/api/docs/pricing), [API reference](https://developers.openai.com/api/reference/resources/embeddings/methods/create)) | `-3-large` ($0.13 per 1M, 3072-d); local embeddings (Ollama, transformers.js) | Already in use, good quality, the whole day costs about $0.10 or less. Behind a provider interface. | Default; small vs large open (Q3) |
| D2 | Vector DB | Qdrant Cloud free tier (the existing cluster) | Local Qdrant (needs Docker), pgvector | Free, already set up, supports named, sparse and fusion queries | **Decided** |
| D3 | LLM for answers and judge | Ollama, local | OpenAI chat (paid), llama.cpp directly | Zero cost. JSON-schema `format`. Returns token counts and durations for logging ([Ollama chat API](https://docs.ollama.com/api/chat)). | **Decided** |
| D4 | Corpus | 20 arXiv papers about RAG and retrieval (§7) | Wikipedia bios (current), other domains | On-topic for a RAG portfolio. Allows cross-paper questions. | **Decided** |
| D5 | Answer model | `qwen3.5:9b-q4_K_M` (6.6 GB), `think: false`. Fallback `qwen3.5:4b-q4_K_M` (3.3 GB) ([tags](https://ollama.com/library/qwen3.5/tags)) | `qwen2.5:7b` (4.7 GB, older), `qwen3:8b` (5.2 GB) | Best quality that fits in 16 GB, per the stack research. Explicit quant tag for reproducibility. | Default pending confirmation |
| D6 | Judge model | `gemma4:e4b-it-qat` (6.1 GB, ~4B effective parameters), a different vendor and family from the generator, run in a separate phase ([tags](https://ollama.com/library/gemma4/tags)) | `gemma4:12b-it-qat` (7.2 GB); `llama3.1:8b` (4.9 GB); self-judging | A different family lowers self-preference bias ([Panickssery et al. 2024](https://arxiv.org/abs/2404.13076)). Tradeoff: e4b is faster but smaller and weaker than the 9B generator it grades. 12b-it-qat is stronger and still fits under C2, because models run one at a time. Pick from the Step 0.3 tok/s measurement. | Default pending confirmation (Q2) |
| D7 | Ollama client | `ollama` npm 0.6.4 | Raw `fetch` | Official, one dependency, `format` takes a schema object | Default pending confirmation |
| D8 | Structured output | `zod` 4.6.7 → `z.toJSONSchema()` into Ollama `format`, then `.parse()` on the output, with one retry | Hand-written schemas | Single source of truth for schema and validation ([Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)) | Default pending confirmation |
| D9 | PDF parser | `unpdf` 3.1.0 (pdf.js 6.5.438), per-page text | `pdf-parse` 2.4.5 (stale, pins pdfjs 5.x), raw `pdfjs-dist` | Fastest in a local benchmark (111 ms for 19 pages), no native dependencies, page-level text for citations. Never load it in the same process as pdf-parse (version-mismatch crash). | Default pending confirmation |
| D10 | Sparse / hybrid | Client-side BM25-TF sparse vectors: reuse the tokenizer and stemmer, `fnv1a32` term hashing, unique ascending indices, a `modifier: "idf"` sparse vector, and Qdrant Query API `prefetch` + RRF | (B) server-side `qdrant/bm25` inference (needs server ≥ 1.15.2; free-tier availability UNVERIFIED); (C) full-text payload index with BM25 scoring (needs ≥ 1.20.0) | Deterministic, testable offline, no server-version risk, comparable to the earlier BM25 eval. B or C can be one stretch row. | Default pending confirmation |
| D11 | Reranker | `@huggingface/transformers` 4.3.2 + `Xenova/bge-reranker-base` q8 (279 MB; **measured 1.47 s for 20 passages** on this M4) | `mxbai-rerank-xsmall-v1` q8 (0.83 s, stretch row R3-x); `ms-marco-MiniLM-L-6-v2` (0.30 s); `bge-reranker-v2-m3` (4.46 s, too slow) | Free, local, a good balance of quality and latency | Default pending confirmation |
| D12 | Token counting | `gpt-tokenizer` 4.1.2 (or `js-tiktoken` 1.0.21), assuming the `cl100k_base` encoding (UNVERIFIED for `text-embedding-3-*`) | chars/4 | The spend guard needs a count before calling. chars/4 is the fallback upper bound. | Default pending confirmation |
| D13 | API framework | `fastify` 5.12.9 + `@fastify/static` 11.0.0 | `hono` 5.0.3 + `@hono/node-server` 2.1.13; Express 5.3.0 | Built-in pino logging, JSON-schema validation, `inject()` for tests | Default pending confirmation |
| D14 | UI | One static `public/index.html` + vanilla ES modules, no build step | React/Vite | Minimal, nothing to maintain, enough for clickable citations | Default pending confirmation |
| D15 | Tests | `vitest` 5.1.2 (supports Node ≥ 26) | `node:test` | Fast, familiar, good mocking | Default pending confirmation |
| D16 | Cache store | Append-only JSONL per cache kind | `node:sqlite` (whether it is still experimental on Node 26 is UNVERIFIED) | No dependency, easy to inspect | Default pending confirmation |
| D17 | Code location | `src/` (renamed from `src/basic-rag/` to `src/papertrail/`, then flattened into `src/` on 2026-12-16 at the owner's request), with subfolders added | Keep `src/basic-rag/`; `src/rag/` | Matches the project name everywhere. | Decided (2026-12-15) |

---

## 7. Dataset

### 7.1 Corpus spec

- 20 arXiv papers on RAG, retrieval and RAG evaluation, from 2020 to 2024.
- **Pinned versions.** Downloads use `https://export.arxiv.org/pdf/<id>v<N>`, never the latest version. M3 v5, RAGAS v2 and GraphRAG v2 have been revised, and an unpinned download would move the gold sections.
- Measured (unpdf + `js-tiktoken` `cl100k_base`): **384 pages, ~1.46 M characters, ~401k tokens of full text, ~228k tokens of body text** (references and appendices excluded).
- Expected chunk count with references dropped and appendices kept: **~800–900 chunks** at ≤ 1,500 characters.
- Embedding cost per full index ≈ 401k tokens × $0.02/1M ≈ **$0.008**.

### 7.2 Paper table

Verified on 2026-12-15 through the arXiv API (metadata), the OAI-PMH `<license>` field (4 checked against the abstract pages), and local download and extraction.

| # | Short name | arXiv ID (pinned) | Title | First author | Year | License | Pages | Tokens (full) |
|---|---|---|---|---|---|---|---|---|
| 1 | RAG | 2005.11401v4 | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | Patrick Lewis | 2020 | arXiv non-exclusive | 19 | 18,068 |
| 2 | REALM | 2002.08909v1 | REALM: Retrieval-Augmented Language Model Pre-Training | Kelvin Guu | 2020 | arXiv non-exclusive | 12 | 13,422 |
| 3 | DPR | 2004.04906v3 | Dense Passage Retrieval for Open-Domain Question Answering | Vladimir Karpukhin | 2020 | arXiv non-exclusive | 13 | 14,631 |
| 4 | FiD | 2007.01282v2 | Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering | Gautier Izacard | 2020 | arXiv non-exclusive | 6 | 6,302 |
| 5 | SPLADE | 2107.05720v1 | SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking | Thibault Formal | 2021 | CC BY-NC-SA 4.0 | 5 | 8,566 |
| 6 | ColBERTv2 | 2112.01488v3 | ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction | Keshav Santhanam | 2021 | CC BY 4.0 | 20 | 23,393 |
| 7 | RETRO | 2112.04426v3 | Improving language models by retrieving from trillions of tokens | Sebastian Borgeaud | 2021 | CC BY 4.0 | 43 | 42,743 |
| 8 | Contriever | 2112.09118v4 | Unsupervised Dense Information Retrieval with Contrastive Learning | Gautier Izacard | 2021 | CC BY 4.0 | 21 | 23,074 |
| 9 | Atlas | 2208.03299v3 | Atlas: Few-shot Learning with Retrieval Augmented Language Models | Gautier Izacard | 2022 | arXiv non-exclusive | 33 | 35,905 |
| 10 | HyDE | 2212.10496v1 | Precise Zero-Shot Dense Retrieval without Relevance Labels | Luyu Gao | 2022 | arXiv non-exclusive | 11 | 11,864 |
| 11 | FLARE | 2305.06983v2 | Active Retrieval Augmented Generation | Zhengbao Jiang | 2023 | arXiv non-exclusive | 24 | 23,904 |
| 12 | Lost in the Middle | 2307.03172v3 | Lost in the Middle: How Language Models Use Long Contexts | Nelson F. Liu | 2023 | arXiv non-exclusive | 18 | 17,545 |
| 13 | RAGAS | 2309.15217v2 | Ragas: Automated Evaluation of Retrieval Augmented Generation | Shahul Es | 2023 | CC BY 4.0 | 8 | 8,098 |
| 14 | Self-RAG | 2310.11511v1 | Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection | Akari Asai | 2023 | CC BY 4.0 | 30 | 26,586 |
| 15 | ARES | 2311.09476v2 | ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems | Jon Saad-Falcon | 2023 | CC BY 4.0 | 17 | 16,465 |
| 16 | RAG Survey | 2312.10997v5 | Retrieval-Augmented Generation for Large Language Models: A Survey | Yunfan Gao | 2023 | arXiv non-exclusive | 21 | 28,899 |
| 17 | CRAG | 2401.15884v3 | Corrective Retrieval Augmented Generation | Shi-Qi Yan | 2024 | arXiv non-exclusive | 16 | 15,979 |
| 18 | RAPTOR | 2401.18059v1 | RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval | Parth Sarthi | 2024 | CC BY 4.0 | 23 | 20,060 |
| 19 | M3-Embedding | 2402.03216v5 | M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation | Jianlv Chen | 2024 | CC BY 4.0 | 18 | 22,403 |
| 20 | GraphRAG | 2404.16130v2 | From Local to Global: A Graph RAG Approach to Query-Focused Summarization | Darren Edge | 2024 | CC BY 4.0 | 26 | 23,265 |
| | **Total** | | | | | | **384** | **401,172** |

**Reserves** (verified the same way; each is a drop-in swap): ColBERT `2004.12832v2` (arXiv non-exclusive), C-Pack `2309.07597v5` (arXiv non-exclusive), Adaptive-RAG `2403.14403v2` (**CC0 1.0**).

**License tally for the 20:** 9 CC BY 4.0, 1 CC BY-NC-SA 4.0, and 10 with only the arXiv non-exclusive distribution licence.

### 7.3 Download script

`scripts/download-papers.js` (`npm run data:download`) MUST:
1. Read the manifest. With `--refresh-meta`, make **one** batched arXiv API call (`https://export.arxiv.org/api/query?id_list=<ids>&max_results=20`).
2. Download PDFs **one at a time** from `https://export.arxiv.org/pdf/<id>v<N>`, waiting **at least 3.5 s plus random jitter** between requests. The arXiv ToU minimum is 1 request per 3 s on a single connection ([ToU](https://info.arxiv.org/help/api/tou.html)). Never use `Promise.all`.
3. Send a descriptive User-Agent with no personal email, for example `papertrail-dataset/1.0 (+https://github.com/<owner>/Paper-Trail)`.
4. Retry at most 3 times with exponential backoff on 429 or 5xx, honouring `Retry-After`.
5. Check the `%PDF-` magic bytes and the manifest `sha256`. Skip existing files whose hash matches, so a re-run makes **0** network requests.
6. Write to `data/pdfs/<id>v<N>.pdf`.

Note for the README: `export.arxiv.org` is the host arXiv sets aside for programmatic access ([bulk data](https://info.arxiv.org/help/bulk_data.html)). A fixed list of 20 IDs at the documented rate is within that use, even though `export.arxiv.org/robots.txt` disallows crawlers.

### 7.4 Licensing policy (a recommendation, not legal advice)

- **Commit:** the manifest (arXiv metadata is CC0), the download script, the golden set (questions, reference answers in the owner's own words, and evidence quotes of **at most 40 words** each), and the code.
- **Never commit:** PDFs, extracted text or chunk dumps, for any paper, including the CC BY ones, so the repo has one rule. The arXiv ToU does not allow storing and serving e-prints without the copyright holder's permission or a licence that allows it.
- **Private Qdrant cluster:** storing chunk text in your own private cluster counts as personal or research use.
- **Public live demo (owner task, later):** it would serve excerpts of non-CC papers. Before deploying, pick (a) short snippets only, always linking to `https://arxiv.org/abs/<id>`; (b) restrict the demo corpus to the CC BY / CC0 subset (9 papers plus reserves such as Adaptive-RAG); or (c) both. Whether short snippets are acceptable is **UNVERIFIED** (a legal question).
- SPLADE (CC BY-NC-SA): fine for a non-commercial portfolio.

### 7.5 PDF parsing and cleaning requirements

`cleanPdfText(pages[]) → {pages[], removed: {...counts}}` MUST:

| # | Rule | Test |
|---|---|---|
| P1 | `normalize('NFKC')`, which expands ligatures | No U+FB00–FB06 characters remain |
| P2 | Remove the arXiv side stamp `/^arXiv:\d{4}\.\d{4,5}v\d+ \[[^\]]+\].*$/m` | 0 matches in the output |
| P3 | Drop lines that contain only a number (page numbers) | Unit test |
| P4 | Drop running headers and footers: a line repeated on more than 50% of pages | Unit test with a synthetic 4-page input |
| P5 | De-hyphenate `/(\p{Ll})-\n(\p{Ll})/gu → "$1$2"`, with a small allow-list for real compounds (e.g. `state-of-the-art`) | Unit test |
| P6 | Join soft line breaks inside paragraphs. Keep blank-line paragraph breaks and heading lines. | Unit test |
| P7 | Cut everything from the **last** `^(References\|REFERENCES\|Bibliography)$` heading to the start of any appendix. Keep appendices when `KEEP_APPENDICES=true`. | No reference-list chunk in the chunk dump; spot-check 3 papers |
| P8 | Keep page boundaries: every output character maps to a page number | Unit test: `pageOf(charOffset)` |
| P9 | Per-paper stats (pages, chars, tokens, removed lines, whether References was found) in `data/text/_stats.json` (gitignored), with a printed summary and corpus token total | Script output lists all 20 with `references: found` |

Known extraction noise to accept, document and leave unfixed today: footnote markers glued to names, garbled math glyphs, dropped symbols such as `×`, flattened tables. Two-column layouts came out in reading order for the papers checked (DPR, RAGAS, ARES, Survey). The Step 1 agent MUST spot-check the first page of each paper's extracted text and record any paper whose reading order is wrong.

### 7.6 Chunking requirements

| # | Requirement | Test |
|---|---|---|
| K1 | Detect academic section headings: `^\d+(\.\d+)*\.?\s+[A-Z]`, `^[IVX]+\.\s+[A-Z]`, `^(Abstract\|Introduction\|Conclusions?\|Related Work\|Appendix [A-Z]?)` (case-insensitive). Carry the heading forward as `section` ("3 Method › 3.1 Retriever"). | Unit tests. ≥ 90% of chunks have a non-empty `section`. |
| K2 | `MIN_CHUNK_CHARS` ≤ length ≤ `MAX_CHUNK_CHARS`, except documented edge cases (a final chunk with no neighbour to merge into) | Stats print min, max, p50 and out-of-range count (target ≤ 1%) |
| K3 | Each chunk records `pageStart`, `pageEnd`, `charStart`, `charEnd` (offsets into the normalised full text) | Unit test: `fullText.slice(charStart, charEnd)` equals the chunk text |
| K4 | `searchText = "<Title> — <Section>: <text>"`. The stored payload `text` has no prefix. | Unit test |
| K5 | Chunker id and version (`section_v1`; STRETCH `fixed512_o64`, `fixed256_o32`) are part of the chunkId hash and the collection name | Unit test |
| K6 | Deterministic: the same input gives the same chunks and ids | Run twice and diff, or a unit test |

---

## 8. Evaluation plan

This section is the plan. Metric definitions, judge prompts, the results template, runtime and caching are specified in §14.

### 8.1 Golden test set

- **File:** `data/eval/golden.v1.json`. Its sha256 is recorded in every results file. Any change bumps the version (`v2`); the dev/test split stays the same.
- **MUST (Step 1): 40 questions written directly from the extracted text** by the agent and the owner, starting from the 12 seeds and 5 reserves below, with no local-LLM drafting. The owner reviews every one (~60 min). 32 answerable + 8 unanswerable, split **dev 10** (8 + 2; used only for tuning thresholds and prompts) and **test 30** (24 + 6; frozen, used for reported numbers).
- **STRETCH target: 60 questions** (48 + 12), split dev 12 (9 + 3) / test 48 (39 + 9), with the extra 20 drafted by the local LLM (below). If the stretch target is not reached, the README says so.
- **Type mix for 60** (scale down proportionally for 40, keeping at least 4 cross-paper): factoid 12, definition 7, numeric/result 7 (avoid table-only facts), method/how 6, multi-hop within a paper 5, cross-paper 7, list 4, unanswerable 12 (4 out of corpus but on topic, 4 plausible missing detail, 2 false premise, 2 off topic).
- **Record schema:**
  ```json
  {
    "id": "q017", "split": "test", "type": "method", "difficulty": "med",
    "question": "...", "answerable": true,
    "reference_answer": "... (owner's own words)",
    "key_facts": ["...", "..."],
    "evidence": [{ "paper_id": "2005.11401v4", "quote": "<verbatim, 10–40 words>", "required": true }],
    "absent_terms": [],
    "tags": ["lexical_overlap:low"], "source": "human | llm+human", "reviewed": true
  }
  ```
  `absent_terms` is required for unanswerable questions: the key terms whose presence in the corpus would make the question answerable.
- **Seed questions** (from the dataset research; they give paper and section only, and the Step 1 agent MUST add verbatim quotes copied from the extracted text): RAG retriever and generator; Self-RAG reflection tokens; HyDE; DPR vs BM25 top-20 accuracy (78.4% vs 59.1%); ColBERTv2 compression (6–10×); RAPTOR + GPT-4 on QuALITY (+20%); RAGAS vs ARES labelled data; CRAG vs Self-RAG; Atlas → Contriever (multi-hop); Lost in the Middle; the price of `text-embedding-3-small` (unanswerable); the capital of France (unanswerable; replaced in golden.v1 by an off-topic egg-boiling question, because GraphRAG's appendix quotes "What is the capital of France?" with the answer "Paris"). Reserves: RETRO, GraphRAG Leiden, the Survey's paradigms, M3, FLARE.
- **STRETCH LLM drafting** for the extra 20: sample chunks stratified by paper and section (no references or captions); the local LLM drafts `{question, answer, evidence_quote, key_facts, type}` at temperature ~0.7 with a JSON schema; a filter rejects drafts whose quote is not a substring of the normalised chunk, whose question shares > 60% of content tokens with the quote, or that are near-duplicates (Jaccard > 0.7); the owner reviews the rest. At least 40% of the final set stays hand-written. The README discloses "LLM-assisted, human-verified" if drafting was used.
- **Validation gate:** `npm run eval:validate` checks the schema, resolves every quote to a character span by **exact match on normalised text** (STRETCH: fuzzy fallback at ≥ 0.9 token similarity; until then, fix a failing quote by hand), and greps the normalised text of all 20 papers, case-insensitively, for each unanswerable question's `absent_terms`. **Any unresolved quote or any `absent_terms` hit fails the run**, and the question must be rewritten. CI runs the schema check only (no PDFs in CI). The full check runs locally before every eval run, and its pass is recorded in `summary.json`.

### 8.2 Ablation configurations

One factor changes at a time. Every config gets retrieval metrics. ★ configs also get generation and judge metrics. **Every config returns a ranked list of `EVAL_TOP_K` = 20 for the metrics; only the top `FINAL_TOP_K` = 5 go to the LLM.**

| ID | Config | Step | Priority | Gen + judge |
|---|---|---|---|---|
| R0 | Dense only (Qdrant cosine, top 20) | 1 | MUST | STRETCH |
| R1m | Sparse only: in-memory BM25 (top 20) | 1 | MUST | — |
| R2 | **Baseline (the current pipeline, ported)**: dense 20 + BM25 20 → app-side RRF k=60 (`topN=20`) | 1 | MUST | ★ MUST (Step 1) |
| R1q | Sparse only: Qdrant sparse vectors. Shows parity with R1m. | 2 | MUST | — |
| R2n | R2 as native Qdrant prefetch + RRF; parity with R2 expected within noise | 2 | MUST | — |
| R3 | R2n + `bge-reranker-base` q8 (20 → reranked 20; top 5 to the LLM) | 2 | MUST | ★ MUST |
| R2-t | R2n with thresholds on vs off (abstention gain vs answerable-recall loss) | 2 | SHOULD | — |
| R4 | R3 + multi-query (3 rewrites from the local LLM, RRF over them) | 2 | SHOULD | STRETCH |
| R3-x | R2n + `mxbai-rerank-xsmall-v1` q8 (latency vs quality) | 2 | STRETCH | — |
| CH2 | Best config + fixed ~512 tokens, 64 overlap (new collection, ~$0.01) | 2 | STRETCH | — |
| CH3 | Best config + fixed ~256 tokens, 32 overlap (new collection, ~$0.01) | 2 | STRETCH | — |
| E1 | `text-embedding-3-large` at `dimensions: 1536` (new collection, ~$0.05) | 2 | STRETCH | — |
| S-B | Qdrant server-side BM25 (Option B/C, if the cluster version allows) | 2 | STRETCH | — |

Rules:
- Thresholds and prompts are tuned on **dev** only.
- If CH2/CH3 run, they are compared against the best config with `section_v1` chunks (the reference row; no separate CH1 run), on evidence recall@k and the average context tokens sent to the LLM.

### 8.3 Statistics

- **n_ret** = answerable test questions (retrieval metrics leave out unanswerable ones). **n_gen** = all test questions (generation metrics include refusals). Both go into `summary.json` and every results table.
- With the MUST set, n_ret ≈ 24, so one question ≈ 4 points. With the stretch target, n_ret ≈ 39, so one question ≈ 2.6 points. Expect wide CIs.
- A paired bootstrap (10,000 resamples of questions) gives a 95% CI for each delta against the baseline (R2). McNemar's exact test is an option for hit@k. Report wins, ties and losses per question.
- Say "improved" only if the CI excludes 0.
- Breakdowns by type are secondary. Draw no conclusions from cells with fewer than 5 questions.

---

## 9. Delivery plan for today (2026-12-15)

Rules for every step:
- **One agent per step, in order.** The next step starts only after the owner (or an orchestrator) has run the step's acceptance commands and seen them pass, or the failure path in §0 has been followed.
- Each step ends with **one git commit** on `main`, with the message given in that step, and a tag (`git tag step-N`), so any step can be compared or rolled back.
- If time runs out, cut STRETCH items first, then SHOULD items, and follow the checkpoints in §0. Never cut a MUST silently: log it in `docs/STATUS.md` under "Not done".
- **Paid calls happen only through `EmbeddingProvider.embed()`**, which writes every call (index and query) to `.cache/spend.jsonl`. Only `index` needs the pre-flight guard. Expected total for the day: **≤ $0.10**, hard stop $1.00 (`npm run spend`).

### Step 0: owner prerequisites (owner, ~45 min, mostly model downloads)

| # | Task | Check |
|---|---|---|
| 0.1 | Install the Ollama macOS app (needs macOS 14+): download `ollama.dmg` from [docs.ollama.com/macos](https://docs.ollama.com/macos), drag it to Applications, launch it, and accept the CLI link. Latest release is v0.40.22. | `ollama --version` and `curl -s http://127.0.0.1:11434/api/version` |
| 0.2 | Confirm the model choices (Q1, Q2), then pull them: `ollama pull qwen3.5:9b-q4_K_M` and `ollama pull gemma4:e4b-it-qat` (~13 GB total). Optional: `qwen3.5:4b-q4_K_M` (fallback), `gemma4:12b-it-qat` (stronger judge). | `ollama list` shows the tags |
| 0.3 | Measure real speed, one model at a time: `ollama run qwen3.5:9b-q4_K_M --verbose "Explain BM25 in 3 sentences."`, then the same with the judge model (and `gemma4:12b-it-qat` if pulled). Write down each eval rate in tok/s. If the generator is under ~12 tok/s, or Activity Monitor's memory pressure turns yellow, switch to the 4b fallback. Use the judge numbers to settle Q2. | Numbers recorded in `docs/STATUS.md` |
| 0.4 | Check the Qdrant Cloud free cluster is **active** (not suspended) and note its **server version** (Cloud console, or `GET /` → `version`). Below 1.16: no parameterised RRF `k` (use `{fusion: "rrf"}`). Below 1.17: no weighted RRF. Below 1.15.2: no server-side BM25. | Cluster shows Running; version noted |
| 0.5 | Check the OpenAI API account has prepaid credit (Usage/Billing on platform.openai.com). The API is billed separately from ChatGPT Plus. | Credit > $1 |
| 0.6 | Add `.claude/settings.local.json`, `data/pdfs/`, `data/text/`, `data/chunks/`, `.cache/` and `results/**/tmp` to `.gitignore`. | `git check-ignore -v .env .claude/settings.local.json` shows both |
| 0.7 | **Done** (2026-12-15): first commit `a6472fb` "Initial commit: hybrid RAG baseline and PRD", with `.env` confirmed NOT committed. `git tag step-0` is still to do. | `git log --oneline` shows the commit; `git ls-files \| grep -c '^.env$'` prints 0 |
| 0.8 | **Done** (2026-12-15): GitHub repo `ahsanjaved850/Paper-Trail` created and `main` pushed (needed for CI in Step 3). It can stay private until Step 4. | `git remote -v` |

### Step 1: Ollama, PDF dataset and full baseline eval (agent, up to 4.5 h including ~1.5 h of owner time)

**Status: ✅ done** (2026-12-16): signed off by the owner, commit `1bebd11`, tag `step-1`. Results in [STATUS.md](STATUS.md).

**Objective:** port the existing pipeline to the paper corpus with local generation, and produce the first honest baseline numbers.

**In scope (MUST):**
- Declare `typescript` as an explicit devDependency.
- `LLMProvider` (Ollama), replacing `generateResponse.js`: structured `{answer, citations}` output, versioned prompt, and a health check at pipeline start whenever generation is enabled.
- `EmbeddingProvider` (OpenAI) with token counting, the embedding cache, a ledger write on every `embed()` call, and the `index` spend guard. `npm run spend`.
- `env.js` validation per provider.
- Manifest, download script, `unpdf` loader, `cleanPdfText`, `normalizeText`, paper chunker (§7.5–7.6), and the updated `prepareChunks` payload.
- Collection `rag_papers__te3s_1536__section_v1__dense`: named dense vector, config validated on reuse, content-hash chunk ids, delete-by-`paperId` before upsert, batched upserts, payload index on `paperId`.
- In-memory BM25 over the same prepared chunks, and app-side RRF (R2). Fix the `rrf.js` null payload; take `topN` from config (`EVAL_TOP_K` for the eval).
- `pipeline.ask()`, shared by the CLI. `npm run ask -- "<q>"` prints the answer, citations (paper, section, page) and a timing trace.
- Golden set v1 MUST set (§8.1), validator, evidence resolver (exact match), retrieval metrics (hit@k, evidence recall@k, MRR@10, nDCG@10, paper hit@5), deterministic generation checks, judge calls 1 and 2, cache, `eval/run.js`, `eval/report.js`.
- Re-tune `BM25_MIN_SCORE` and `DENSE_SCORE_THRESHOLD` on the dev split, and write "tuned on dev, <runId>" in the `config.js` comment.
- Retrieval metrics for **R0, R1m, R2** on dev and test. Generation and judge for **R2** on test.
- Correct the stale comment at `config.js:63,67`.

**SHOULD:** vitest added early, with unit tests for `metrics/retrieval.js` (hand-computed toy rankings), the spend estimator, and a test that every `embed()` call appends to the ledger.

**STRETCH:** canary set (J6, A1.11); fuzzy quote matching; full-support@k and chunk recall@k; resumable indexing (§10.2); LLM-drafted questions toward 60; generation and judge for R0.

**Out of scope:** Qdrant sparse vectors, reranker, query rewriting, API, UI, CI.

**Deliverables:** the §5.2 entries for Step 1, plus `data/papers.manifest.json`, `data/eval/golden.v1.json`, `results/<runId>/*` and `docs/STATUS.md`.

**npm scripts:** `data:download`, `ingest:stats` (per-paper and chunk stats plus the corpus token total; no network), `index` (`--dry-run`, `--yes`), `ask`, `spend`, `eval:validate`, `eval` (`--config`, `--split`, `--phase retrieve|generate|judge`), `report`, `eval:bm25` (unchanged). STRETCH: `eval:canaries`.

**Acceptance criteria:**

| # | Check | Pass condition |
|---|---|---|
| A1.1 | `npm run data:download` run twice | First run: 20 PDFs, all sha256 match. Second run: 0 requests. |
| A1.2 | `npm run ingest:stats` | 20 papers; `references: found` for ≥ 19; total chunks 600–1,200; out-of-range chunk sizes ≤ 1%; ≥ 90% of chunks have a section |
| A1.3 | `npm run index -- --dry-run` | Prints a token count within ±5% of the total printed by `ingest:stats`, and an estimate below $0.02; makes no API call |
| A1.4 | `npm run index -- --yes`, then again | First run: point count = chunk count. Second run: 0 embedding API calls, "$0.00", same point count. |
| A1.5 | `grep -rn "responses.create\|gpt-6-luna" src/` | No matches |
| A1.6 | Stop Ollama, then `npm run ask -- "What does HyDE generate before retrieval?"` | Exits non-zero with `Ollama not reachable at http://127.0.0.1:11434`, before any retrieval |
| A1.7 | `npm run ask -- "How does Self-RAG decide when to retrieve?"` | Answer with ≥ 1 valid citation showing paper id, section and page; trace shows per-stage ms and token counts |
| A1.8 | `npm run ask -- "How do I bake sourdough bread at home?"` | Refusal sentence; trace shows `llm_called: false`, or the exact refusal. (Not "What is the capital of France?": GraphRAG's evaluation prompt in its appendix F.2 contains that exact question with the answer "Paris", so the corpus *can* answer it.) |
| A1.9 | `npm run eval:validate` | 100% of evidence quotes resolve; 0 `absent_terms` hits; ≥ 40 reviewed questions (≥ 8 unanswerable) |
| A1.10 | `npm run eval -- --config R2 --split test` (all phases), then `npm run report` | `summary.json` holds the MUST retrieval metrics, deterministic checks, faithfulness and correctness for R2, R0 and R1m retrieval metrics, `n_ret`, `n_gen` and the `judge_error` count; `results.md` is rendered |
| A1.11 | STRETCH: `npm run eval:canaries` | Canary detection rate printed and saved |
| A1.12 | `npm run typecheck` and `npm run eval:bm25` | Both exit 0; `typescript` appears in `package.json` devDependencies |
| A1.13 | `npm run spend` | Total so far ≤ $0.05, including query embeddings |
| A1.14 | `grep -n 'tuned on dev' src/config.js` | Matches for both `BM25_MIN_SCORE` and `DENSE_SCORE_THRESHOLD` |

**Verification:** the owner runs A1.1–A1.14, opens 5 random `per_question.jsonl` answers to check that the citations point at the right passages, and confirms `git status` shows no PDFs, text files or `.env`.

**Commit:** `feat: paper corpus, Ollama generation, golden set and baseline evaluation` · tag `step-1`

### Step 2: retrieval upgrades and ablation table (agent, up to 3 h)

**Status: ✅ done** (2026-12-16): signed off by the owner, commit `920b718`, tag `step-2`. R3 (hybrid + reranker) is the default; it shows no significant difference from R2 on EvR@5 and a significant gain on hit@5. Results in [STATUS.md](STATUS.md) and `results/ablation-2026-12-16/`.

**Objective:** move to native Qdrant hybrid search, add a reranker, and measure each against the baseline.

**In scope (MUST):**
- Sparse encoder (D10): unique ascending `fnv1a32` indices; BM25-TF values using `BM25_K1`, `BM25_B` and the real average chunk length.
- Collection with named `dense` and `sparse` (`modifier: "idf"`) vectors: re-index into `rag_papers__te3s_1536__section_v1__hybrid` ($0, embedding cache).
- `retrieval/hybrid.js`: one `qdrant.query` with two prefetches (the dense one carries `score_threshold`), then `{rrf: {k}}`, or `{fusion: "rrf"}` on servers older than 1.16.
- Reranker provider (D11) with a lazy singleton, `npm run models:download` for warm-up, and `RERANK_MIN_SCORE` tuned on dev for refusals.
- Retrieval metrics for **R1q, R2n, R3**; generation and judge for **R3** on test.
- A paired bootstrap against R2 for every config.
- `scripts/qdrant-cleanup.js` to delete experiment collections.
- Set the default `RETRIEVAL_CONFIG` to the best config.

**SHOULD:** R2-t; multi-query rewriting (`MULTI_QUERY_N=3`) through the `LLMProvider` and its R4 retrieval row; the 40-item human spot-check CSV export (`npm run eval:spotcheck -- --export`), which the owner labels whenever there is time.

**STRETCH:** R3-x, CH2, CH3, citation judge (call 3), R4 generation and judge, E1, S-B, self-consistency and cross-judge (J8).

**Out of scope:** API, UI, CI, README rewrite.

**Deliverables:** `retrieval/sparseEncoder.js`, `retrieval/hybrid.js`, `providers/rerank/transformers.js`, `scripts/models-download.js`, `scripts/qdrant-cleanup.js`, `results/ablation-<date>/results.md` (all configs in one table), updated `docs/STATUS.md`. SHOULD: `retrieval/rewrite.js`.

**npm scripts:** `models:download`, `eval:ablation` (runs the retrieval phase for every config in a list), `eval:spotcheck`, `qdrant:cleanup`.

**Acceptance criteria:**

| # | Check | Pass condition |
|---|---|---|
| A2.1 | Unit or script check: the sparse vector for a known chunk | Indices unique and ascending; values > 0; deterministic across runs |
| A2.2 | `npm run index -- --yes --collection rag_papers__te3s_1536__section_v1__hybrid` | 0 embedding API calls (cache hits); points carry both `dense` and `sparse` vectors |
| A2.3 | R1m vs R1q hit@5 on test | Within 5 points of each other, or the difference is explained in `docs/STATUS.md` |
| A2.4 | `npm run eval:ablation` | `results/ablation-<date>/results.md` has a row for every MUST config, with bootstrap CIs against R2 and `n_ret` |
| A2.5 | R3 generation and judge | Faithfulness, correctness, refusal rates and latency p50/p95 are present |
| A2.6 | Reranker latency | p50 for 20 passages recorded (expected ~1.5 s) |
| A2.7 | Collections in Qdrant | ≤ 6; `npm run qdrant:cleanup -- --dry-run` lists the extras |
| A2.8 | `grep -n 'tuned on dev' src/config.js` | Also matches `RERANK_MIN_SCORE` |
| A2.9 | `npm run typecheck`, `npm run eval:bm25` | exit 0 |
| A2.10 | `npm run spend` | Total for the day so far ≤ $0.10 (≤ $0.20 if E1 ran) |

**Verification:** the owner reads the ablation table, checks that every claimed improvement has a CI that excludes 0 (or is worded "no significant difference"), and spot-checks 5 answers from R3.

**Commit:** `feat: native Qdrant hybrid search, cross-encoder reranker and ablation results` · tag `step-2`

### Step 3: productize (agent, up to 3 h)

**Status: ✅ done** (2026-12-16): signed off by the owner, tag `step-3`. A3.1–A3.9 pass; details in [STATUS.md](STATUS.md).

**Objective:** make the system usable and reviewable: an API, a minimal UI with clickable citations, tests, CI and per-query observability.

**In scope (MUST):**
- Fastify app bound to `127.0.0.1:${PORT}` by default:
  - `POST /api/ask` `{question, config?}` → `{answer, citations: [{n, chunkId, paperId, title, section, pageStart, pageEnd, score, absUrl}], timings: {embed_ms, retrieve_ms, rerank_ms, rewrite_ms, llm_ms, total_ms}, usage: {prompt_tokens, output_tokens}, config, refused}`
  - `GET /api/chunks/:id` → chunk text and metadata
  - `GET /healthz` → `{ollama, qdrant, model, collection}` status
- Input validation: question 1–1,000 chars; unknown `config` → 400.
- Structured JSON logs (pino), one trace line per query, with timings, token counts, refused flag and config. No question text above `info` level when `LOG_QUESTIONS=false`. Never log secrets.
- UI (`public/`): question box, loading state, answer; `[n]` rendered as buttons that open a side panel with chunk text, title, section, page and an arXiv link; all model and chunk text inserted with `textContent` (no `innerHTML`); timings shown.
- vitest tests for: `normalizeText`, `cleanPdfText`, `chunkPaper` (offsets, pages, determinism); `prepareChunks`, sparse encoder, `rrf`; citation parser and validator; spend estimator, guard (including unknown-model refusal) and ledger (every `embed()` call appends); retrieval metrics (toy rankings with hand-computed values); deterministic generation checks; golden schema validation; API routes via `app.inject()` with mocked providers.
- Ollama, OpenAI, Qdrant and the reranker are **mocked** in unit tests. Integration tests are skipped unless `RUN_INTEGRATION=1`.
- `.github/workflows/ci.yml`: on push and pull_request, `actions/setup-node` (Node 26), then `npm ci`, `npm run typecheck`, `npm test`, `npm run eval:validate -- --schema-only` and `npm run eval:bm25`. No secrets, no network models.
- ~~`src/qdrant_demo` deleted or excluded from `tsconfig` (Q8).~~ Done: moved to `qdrant_demo/` (2026-12-16).

**SHOULD:** none.

**STRETCH:** `GET /api/ask/stream` (SSE) with time to first token in the trace; coverage report (≥ 70% lines on `ingest/`, `retrieval/`, `eval/metrics/`, `citations.js`); `.nvmrc`; ESLint + Prettier; a latency pass script that writes p50/p95 to `results/latency-<date>.json`.

**Out of scope:** auth, deployment, Docker, README rewrite.

**npm scripts:** `serve`, `dev` (`node --watch`), `test`, `test:integration`. STRETCH: `coverage`.

**Acceptance criteria:**

| # | Check | Pass condition |
|---|---|---|
| A3.1 | `npm test` | All pass, ≥ 40 tests, < 30 s, no network (works with Wi-Fi off) |
| A3.2 | `npm run typecheck` | exit 0 |
| A3.3 | `npm run serve`, then `curl -s localhost:3000/healthz` | `{ollama: "ok", qdrant: "ok", …}` |
| A3.4 | `curl -s -XPOST localhost:3000/api/ask -H 'content-type: application/json' -d '{"question":"What does HyDE generate before retrieval?"}'` | 200; ≥ 1 citation with `paperId` 2212.10496v1; `timings` and `usage` present |
| A3.5 | Same with `{"question":""}` and with a 5,000-char question | 400 |
| A3.6 | MANUAL checklist at `http://localhost:3000` | (1) the page loads; (2) the HyDE question shows a loading state, then an answer and timings; (3) clicking `[1]` opens a panel with passage text, title, section and page; (4) its link opens `https://arxiv.org/abs/2212.10496`; (5) "How do I bake sourdough bread at home?" shows the refusal sentence (see A1.8 for why not the France question) |
| A3.7 | Server log for one query | One JSON trace line with all stage timings and token counts; no key-like strings |
| A3.8 | GitHub Actions run on the pushed commit | Green |
| A3.9 | `grep -rn innerHTML public/` | No matches, except a static template with no model or user content |

**Verification:** the owner runs A3.1–A3.7 locally, then pushes and checks A3.8.

**Commit:** `feat: HTTP API, chat UI with clickable citations, vitest suite and CI` · tag `step-3`

### Step 4: presentation (agent, ~1.5 h; owner reviews)

**Objective:** a README that a reviewer understands in 2 minutes, backed only by generated numbers.

**In scope (MUST):**
- `README.md` rewritten with these sections:
  1. one-paragraph pitch
  2. screenshot or GIF placeholder (owner task)
  3. architecture: mermaid diagram, module table, config surface
  4. quick start (prerequisites: Node 26, Ollama + model tags, Qdrant free cluster, OpenAI key for embeddings only; `npm run data:download`, `index --dry-run`, `index`, `serve`)
  5. cost (measured spend from `npm run spend`)
  6. results table, generated from `summary.json` by `npm run report:readme` into a marked block
  7. "what each technique bought" in 3–5 bullets, each citing a table row
  8. evaluation method: golden set, metrics, `n_ret`/`n_gen`, judge model and caveats, human agreement or "not yet validated", per-type breakdown
  9. limitations
  10. dataset and licensing (no PDFs in the repo; arXiv attribution)
  11. deployment preparation: the licensing choice (§7.4), Qdrant keep-alive, environment variables, binding to `0.0.0.0` behind a proxy, rate limiting
  12. project structure and roadmap (deployment, TS migration, etc.)
- `docs/STATUS.md` finalised (done, not done, known issues).

**SHOULD:** a CI badge, a small example Q&A section, a `CHANGELOG.md`.

**STRETCH:** separate `docs/architecture.md`, `docs/EVALUATION.md` and `docs/DEPLOYMENT.md`; `npm run check:numbers`; a static results page in `public/results.html`.

**Out of scope:** recording the video, writing the blog post, deploying (owner tasks).

**Acceptance criteria:**

| # | Check | Pass condition |
|---|---|---|
| A4.1 | `npm run report:readme` twice, then `git diff --stat README.md` | The table block is regenerated with no manual edits; the second run gives no diff |
| A4.2 | Every number in README.md | STRETCH `npm run check:numbers` greps them against committed `results/**/summary.json`. Otherwise MANUAL: the commit body has a table of number → `summary.json` path → key. |
| A4.3 | Quick start from a clean clone (no `.cache`, no `data/pdfs`) | Works through `index --dry-run` without errors |
| A4.4 | `grep -nE '\{[A-Z_]+\}' README.md`, then a MANUAL check on GitHub | grep prints nothing (no unfilled placeholders). Checklist: mermaid renders; every relative link opens; the results table renders |
| A4.5 | Judge caveat and licensing notes present | Yes |
| A4.6 | `npm test`, `npm run typecheck`, CI | Green |

**Commit:** `docs: README and evaluation write-up` · tag `step-4`

### Time summary (worst case)

| Step | Duration | Agent | Owner | Laptop compute (background) |
|---|---|---|---|---|
| 0 | ~45 min | — | 45 min | ~13 GB model downloads |
| 1 | ~4.5 h | 3 h | 1.5 h (60 min golden review, 30 min verification) | indexing ~2 min; R2 generation + judge ~20–30 min (30 test questions) |
| Checkpoint | | | | |
| 2 | ~3 h | 3 h (gen + judge run in the background) | 20 min (+40 min spot-check, can be later) | retrieval ablation < 15 min; R3 generation + judge ~20–30 min |
| Checkpoint | | | | |
| 3 | ~3 h | 3 h | 20 min | none (tests < 30 s) |
| Checkpoint | | | | |
| 4 | ~1.5 h | 1.5 h | 30 min | none |
| **Total** | **~12.75 h of work, ~13.5 h including checkpoints** | | **~2.5–3 h review** | |

Generation + judge competes with coding for the same 16 GB. While it runs, the agent works on code that needs no model (tests, report, scripts).

---

## 10. Non-functional requirements

### 10.1 Latency (laptop, best config, warm models; measured in the latency pass)

| Metric | Target |
|---|---|
| Retrieval p95, including the OpenAI query embedding and the Qdrant Cloud round trip, no rewrite | < 1.5 s (< 3 s with the reranker) |
| End-to-end p95, non-streamed | < 30 s |
| Time to first token p50 (if SSE is built) | < 5 s |
| Refusal without an LLM call | < 2 s |
| `npm test` | < 30 s |
| Full eval re-run with a warm cache | < 2 min |

The README states that the latencies include network round trips to OpenAI and Qdrant Cloud, and gives the hardware.

### 10.2 Reliability

- **Idempotent re-index:** running `index` twice leaves the same point ids and point count, with 0 embedding calls the second time (A1.4).
- **Resumable (STRETCH):** if indexing fails on paper k, a re-run skips papers whose stored chunk-hash set already matches. Each paper is processed in full (delete, then upsert) before the next. Failures are reported per paper, with exit code 1.
- **Collection safety:** the indexer refuses to write to a collection whose vector config, model or chunker metadata differs from the config.
- **Retries:** the embedding provider uses SDK retries (default 2). Qdrant upserts are batched (≤ 256 points) and retried once. Ollama calls time out after 120 s and fail the item.
- **Eval robustness:** a failed item is recorded with an error and excluded with a count; the run does not crash.

### 10.3 Observability

Each query emits a trace object, which is logged and returned by the API:

```json
{ "traceId": "...", "config": "R3", "configHash": "...",
  "timings_ms": { "embed": 0, "retrieve": 0, "rerank": 0, "rewrite": 0, "llm_prefill": 0, "llm_gen": 0, "total": 0 },
  "tokens": { "prompt": 0, "output": 0, "prompt_cached": 0, "embed_query": 0 },
  "retrieval": { "candidates": 20, "final": 5, "top_scores": [], "refused": false, "llm_called": true },
  "models": { "chat": "qwen3.5:9b-q4_K_M", "embed": "text-embedding-3-small", "rerank": "Xenova/bge-reranker-base:q8" } }
```

Ollama durations (ns) are converted to ms. `prompt_eval_count >= num_ctx` triggers a warning (possible truncation).

### 10.4 Security

- Secrets come only from `.env` and are validated without being printed. `.env.example` is kept current.
- The API binds to `127.0.0.1` by default. CORS is off. JSON bodies are capped at 10 KB. Questions are limited to 1,000 chars.
- The UI renders model output with `textContent`. Citation links are built from the validated `paperId` only.
- Retrieved paper text goes into the prompt as clearly delimited data, and the system prompt tells the model to treat it as data, not instructions. The risk is low because the corpus is curated.
- CI uses no secrets. A keep-alive cron (if adopted, Q7) needs a Qdrant key as a repo secret, which is an owner decision.
- No PDFs or extracted text are committed (C11).

### 10.5 Cost

| Item | Estimate | Control |
|---|---|---|
| Full index (≤ 401k tokens) | ~$0.008 | Spend guard + cache + ledger |
| Chunk variants CH2, CH3 (stretch) | ~$0.01 each | Same |
| E1 `-3-large` at 1536 (stretch) | ~$0.05 | Same |
| Query embeddings (test questions × configs, ×3 with rewrites; cached) | < $0.001 | Cache + ledger |
| LLM (Ollama), reranker | $0 | Local |
| Qdrant Cloud free tier | $0 | Free tier limits (C3) |
| **Day total** | **≤ $0.10 expected; $0.25 cap per index run; $1.00 hard stop for the day** | `npm run spend` |

Prices come from config (`EMBED_PRICE_PER_1M_USD`). If OpenAI changes a price, update config; no code change is needed.

### 10.6 Code quality

- `npm run typecheck` exits 0 at every commit (JS + JSDoc, `checkJs`), using the declared `typescript` devDependency.
- Every module has JSDoc for its public functions. Pure functions are separated from I/O so they can be tested.
- `npm test` covers every pure function listed in Step 3. CI is green on `main`.
- Constants live only in `config.js` (checked by review and a grep for magic numbers in `retrieval/`).
- No dead code: legacy `generateResponse.js` and the OpenAI chat client are removed.

### 10.7 Readiness for deployment (owner, later)

- **Before deployment:** pick the licensing option (§7.4), decide on the Qdrant keep-alive (Q7), and choose a host that can reach an LLM. Ollama on a public host needs a GPU or CPU budget (UNVERIFIED, out of scope today).
- The API is stateless apart from the model singletons. Config comes from env.

---

## 11. Risks and mitigations

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| RK1 | Local 7–9B answers are weaker than GPT-class models | High | Medium | Strict prompt, structured output, exact refusal sentence, reranking for better context; report relative gains only |
| RK2 | Self-judging and small-judge bias (the default judge is smaller than the generator) | High | High | Different-family judge, binary decisions, reference key facts, human spot-check with κ, canaries if built, disclosure (§14.4); consider `gemma4:12b-it-qat` |
| RK3 | Eval runtime blows the day (laptop throughput, thermal throttling) | Medium | High | Retrieval-only for most configs; generation and judge for 2 configs; phase separation; caching; tok/s measured in Step 0; 4b fallback; checkpoints (§0) |
| RK4 | Memory pressure with two models + reranker + IDE + browser | Medium | Medium | One model at a time (`keep_alive: 0`, `OLLAMA_MAX_LOADED_MODELS=1`); reranker loaded only when needed; close Chrome during eval |
| RK5 | Silent context truncation in Ollama | Medium | High | Explicit `num_ctx: 8192`; assert `prompt_eval_count < num_ctx` |
| RK6 | PDF extraction noise (reading order, tables, math) | Medium | Medium | Spot-check each paper; avoid table-only facts in the golden set; document the papers affected |
| RK7 | Golden set biased toward one chunking | Medium | Medium | Span labels; hand-written questions; lexical-overlap tags; report by type |
| RK8 | Small n (n_ret ≈ 24) makes differences noise | High | Medium | Paired bootstrap CIs; "no significant difference" wording; wins/ties/losses; stretch to 60 questions |
| RK9 | Qdrant free cluster suspended (after 1 week idle) or deleted (after 4 weeks) | Medium | Medium | Step 0 check; re-index is $0 with cache; optional keep-alive cron (Q7) |
| RK10 | Qdrant server version too old for parameterised or weighted RRF, or server-side BM25 | Low–Med | Low | Client-side sparse (D10) works on any version; fall back to `{fusion: "rrf"}` |
| RK11 | HF Hub download failures for the reranker (seen as `Cannot read properties of undefined (reading 'tokenizer_class')`) | Medium | Low | `npm run models:download` with retry; `env.cacheDir`; mock in tests |
| RK12 | arXiv rate limits or blocking | Low | Medium | ≥ 3.5 s between requests plus jitter, single connection, sha256 skip, User-Agent |
| RK13 | Licensing issue in a public demo | Low (today) | High (later) | No PDFs or text in the repo; deployment prerequisite in §7.4 |
| RK14 | Embedding spend surprises (including query embeddings) | Low | Low | Every `embed()` call ledgered; spend guard on `index`; unknown models refused; cache |
| RK15 | Unpinned model tags change results | Medium | Medium | Pin quant tags; record Ollama digests |
| RK16 | Scope too big for one day | High | Medium | One-day cut (MUST/SHOULD/STRETCH), timed checkpoints and failure path (§0) |
| RK17 | Thinking-mode output breaks JSON | Medium | Low | `think: false`; zod validation plus one retry |

---

## 12. Open questions (with recommended defaults)

| # | Question | Recommended default | Alternatives | Decide by |
|---|---|---|---|---|
| Q1 | Which Ollama answer model? | `qwen3.5:9b-q4_K_M` (6.6 GB) with `think: false`; switch to `qwen3.5:4b-q4_K_M` (3.3 GB) if measured speed is under ~12 tok/s | `qwen2.5:7b` (4.7 GB, older), `qwen3:8b` (5.2 GB) | Step 0 |
| Q2 | Which judge model? | **A different family from the generator.** `gemma4:e4b-it-qat` (6.1 GB) is faster but smaller and weaker than the 9B generator it grades. `gemma4:12b-it-qat` (7.2 GB) is stronger and still fits, because models run one at a time. Pick from the Step 0.3 tok/s measurement. | `llama3.1:8b` (4.9 GB); same model as the generator (not recommended) | Step 0 |
| Q3 | `text-embedding-3-small` vs `-large`? | **-small** (1536) as the default; `-large` at `dimensions: 1536` only as stretch row E1 (~$0.05) | `-large` at 3072 | Before Step 2 |
| Q4 | Sparse approach | Client-side hashed BM25-TF + `modifier: idf` (D10) | Server-side `qdrant/bm25` (B), full-text BM25 index (C) as stretch rows | Step 2 (depends on Step 0.4) |
| Q5 | Keep appendices? | Keep appendices, drop references | Body only | Step 1 |
| Q6 | Golden set size today | 40 hand-written (dev 10 / test 30); stretch to 60 (dev 12 / test 48) | — | Step 1 |
| Q7 | Add a Qdrant keep-alive cron (GitHub Actions, needs a repo secret)? | Not today; decide before deployment | Yes now | Before deployment |
| Q8 | ~~`src/qdrant_demo`~~ **Resolved** (2026-12-16): moved to a top-level `qdrant_demo/` with the bios | Delete it (git history keeps it after Step 0) | Exclude it from `tsconfig`; move it to `examples/` | Step 3 |
| Q9 | Public demo corpus | Snippets + arXiv links, **and** restrict to the CC BY / CC0 subset | Snippets only | Before deployment |
| Q10 | ~~Rename the code folder?~~ **Resolved:** renamed `src/basic-rag/` → `src/papertrail/` on 2026-12-15 (D17). | — | — | Done |
| Q11 | Make the repo public? | After Step 4 review | Earlier | Step 4 |
| Q12 | Install vitest in Step 1 for metric and spend tests? | Yes, as a SHOULD | Wait until Step 3 | Step 1 |

---

## 13. Success criteria

### 13.1 Portfolio success criteria (end of day)

1. A fresh clone runs end to end following only the README (A4.3).
2. The README results table is generated from committed `summary.json` files, and at least 6 configs have retrieval metrics (R0, R1m, R2, R1q, R2n, R3).
3. At least one retrieval upgrade has a measured effect with a 95% CI, **or** the README honestly reports "no significant gain" with an explanation.
4. Judged answer quality is reported for at least 2 configs (R2, R3), with the judge model disclosed (and the canary rate and human agreement if done).
5. CI is green. The test suite covers ingestion, retrieval, metrics, the spend ledger and the API.
6. Total paid spend for the day, query embeddings included, is shown by `npm run spend` and is ≤ $0.10 (excluding stretch E1).
7. The UI demo works: ask a question, click a citation, see the source passage.

### 13.2 Targets to report against (not promises)

From the evaluation research, for a local 7–9B setup. With n_ret ≈ 24–39, each question moves a retrieval metric by ~2.6–4 points, so treat these as rough.

| Metric | Target |
|---|---|
| hit@5 | ≥ 0.85 |
| evidence recall@5 | ≥ 0.75 |
| evidence recall@20 | ≥ 0.90 |
| MRR@10 | ≥ 0.65 |
| nDCG@10 | ≥ 0.65 |
| faithfulness | ≥ 0.85 |
| correctness | ≥ 0.70 |
| citation validity | 100% |
| correct refusal | ≥ 0.80 |
| false refusal | ≤ 0.10 |
| judge agreement / κ | ≥ 80% / ≥ 0.6 |

A missed target is reported as missed.

---

## 14. Evaluation spec (implementation detail for §8)

### 14.1 Relevance labels that survive chunking changes

Labels are **spans**, not chunk ids. At eval time each chunk c gets a graded relevance g(c) against each evidence span E: **2** if c covers ≥ 90% of E; **1** if the overlap is ≥ 30% of E or ≥ 80 characters; **0** otherwise. g(c) is the maximum over the question's spans, so the same golden file works for every chunker. Unanswerable questions are left out of the retrieval metrics and scored in §14.3.

### 14.2 Retrieval metrics

All are macro-averaged over the n_ret answerable test questions, also broken down by `type`, at k ∈ {1, 5, 10, 20}. @5 is what the LLM sees; @20 is the reranker's candidate pool, so evidence recall@20 is the reranker's ceiling. Computed on the 20-long ranked list (§8.2).

| Metric | Definition | Priority |
|---|---|---|
| hit@k | 1 if some r_i with i ≤ k has g(r_i) > 0 | MUST |
| **evidence recall@k** (primary) | Fraction of the question's evidence spans covered (g ≥ 1) by at least one of the top k. Comparable across chunk sizes. | MUST |
| MRR@10 | Mean of 1/rank of the first relevant chunk (0 if none within 10) | MUST |
| nDCG@10 | DCG = Σ g(r_i)/log2(i+1), linear gain. IDCG uses the ideal ordering of all relevant chunks in the collection. | MUST |
| paper hit@5 | 1 if any of the top 5 comes from a gold paper (sanity check) | MUST |
| full-support@k | 1 if every `required` span is covered within the top k | STRETCH |
| chunk recall@k | \|top-k ∩ Rel_q\| / \|Rel_q\| | STRETCH |

### 14.3 Generation metrics

The generator MUST return JSON `{answer, citations: [n...]}`, with `[n]` inline in `answer`. When the context lacks the answer, it MUST return the exact refusal sentence **`I don't know based on the provided papers.`** If no chunk passes the thresholds, the pipeline refuses **without** an LLM call. Generation metrics use all n_gen test questions.

**Deterministic checks (free, every answer):**

| Check | Definition | Target |
|---|---|---|
| Citation validity | % of answers whose `[n]` all satisfy 1 ≤ n ≤ number of context chunks | 100% (invalid ids are stripped and counted) |
| Citation presence | % of non-refusals with at least one citation | ≥ 95% |
| Gold-cited rate | % of answerable non-refusals that cite a chunk with g > 0 | report |
| Correct refusal rate | refusals / unanswerable | ≥ 0.80 |
| False refusal rate | refusals / answerable, split into retrieval-caused (no gold chunk in the context) and generator-caused | ≤ 0.10 |
| Answer length | `eval_count` tokens | report |

**LLM-judge metrics** (RAGAS- and ALCE-style, implemented in Node; 2 calls per answer):
1. **Call 1** (context + answer): split the answer into atomic claims and label each `supported` / `unsupported` against the exact context the generator saw. **Faithfulness** = supported / total claims (refusals excluded); also report the % of fully faithful answers. The same call scores relevance 0/1/2 and `is_refusal`.
2. **Call 2** (reference + answer, no context): label each key fact `present` / `partially` / `absent` / `contradicted`. **Correctness** = (present + 0.5·partially) / number of key facts; any contradiction scores 0.
3. **Call 3 (STRETCH):** simplified ALCE citation precision and recall. For each (sentence, cited chunk) pair, does the chunk support the sentence? The README labels it as simplified ([Gao et al. 2023](https://arxiv.org/abs/2305.14627)).

Judge settings: `temperature 0`, `seed 7`, `num_ctx 4096` (8192 for the Step 1 baseline run; the largest judge call is about 3.3k tokens), `think: false`. The schema is passed in `format` **and** in the prompt, with `reasoning` as the first field. The run asserts `prompt_eval_count < num_ctx`, so a truncated item fails instead of being scored. An invalid JSON reply is retried once; if it fails again, the item gets `judge_error`, is **left out of that metric**, and the error count is reported. A failure is never scored as 0.

### 14.4 Judge bias mitigation

| # | Mitigation | Requirement |
|---|---|---|
| J1 | Different model family for the judge (D6) | `JUDGE_MODEL` family ≠ `CHAT_MODEL` family. Both recorded with their Ollama digests. |
| J2 | Binary or enumerated decisions instead of 1–10 scores; pointwise judging (no position bias) | Schema enforced |
| J3 | Correctness judged against reference key facts | Call 2 receives no context |
| J4 | Blind judge: no config or model names; citations rendered the same way | Prompt template review |
| J5 | Determinism: temperature 0, seed, pinned digest, `judgePromptVersion` in the cache key | `summary.json` |
| J6 | STRETCH **canary set**: 10 planted-error answers (changed number, swapped dataset name, an added unsupported sentence) | Detection rate reported. If the judge misses more than 2 of 10, faithfulness carries a README warning. If not built, the README says the judge was not canary-tested. |
| J7 | SHOULD **human spot-check** (owner, blind): 40 judgments (20 faithfulness, 20 correctness; 10 citation if call 3 ran) | Agreement % with a Wilson 95% CI, and Cohen's κ. Gate: ≥ 80% and κ ≥ 0.6, otherwise the metric is labelled "low reliability". Until done, the README says "judge not yet human-validated". |
| J8 | STRETCH: self-consistency (re-judge 20 items with another seed and a paraphrased rubric; report the flip rate) and a cross-judge (also judge with the generator model; report whether the config ranking changes) | |
| J9 | Disclosure | The README states the judge model, its size relative to the generator, the agreement numbers, and that only **relative** comparisons between configs are claimed |

### 14.5 Results table template

`eval/report.js` writes this table to `results/<runId>/results.md`. The README copy is generated from `summary.json` (`npm run report:readme`), never typed by hand. Every table states n_ret and n_gen.

| Config | hit@1 | hit@5 | EvRecall@5 | EvRecall@20 | MRR@10 | nDCG@10 | Faithful. | Correct. | Correct refusal | False refusal | Retr. p50/p95 (ms) | E2E p50/p95 (s) | Prompt tok (avg) | Output tok (avg) | Embed tok new / cached | Embed $ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 dense | | | | | | | | | | | | | | | | |
| R2 baseline | | | | | | | | | | | | | | | | |
| R3 + rerank | | | | | | | | | | | | | | | | |

`per_question.jsonl` holds, per question: ranks and chunk ids, g values, the answer, the judge JSON and timings.

### 14.6 Runtime budget (M4 16 GB; throughput UNVERIFIED until Step 0.3)

| Stage | Per question | 30 / 48 test questions |
|---|---|---|
| Retrieval (embeddings cached) | < 0.5 s | < 30 s |
| Rerank, 20 pairs, bge-base q8 | ~1.5 s (measured) | ~1 min |
| Multi-query rewrite | ~4–6 s | ~2–5 min |
| Generation (~2.2k prompt tokens, ~150 output) | ~15–30 s | **8–15 / 12–24 min** |
| Judge, 2 calls | ~20–30 s | **10–15 / 16–24 min** |
| Citation judge (STRETCH) | ~10–15 s | 5–8 / 8–12 min |

The retrieval-only ablation over all configs takes **under 15 min**. Each ★ config takes ~20–30 min on the MUST set (~30–50 min on 48 questions). Run phase by phase in the background: **phase A** generator only, write the JSONL, then `keep_alive: 0`; **phase B** judge only. **A full re-run with a warm cache takes under 2 min and costs $0.00.**

### 14.7 Caching

`.cache/` is gitignored. Each key is the sha256 of a canonical JSON:

| Kind | Key inputs |
|---|---|
| embed | provider, model, dim, normalised text |
| gen | model digest, full rendered prompt, options, promptVersion |
| rewrite | same as gen |
| judge | judge digest, judgePromptVersion, schema hash, question, context, answer, reference |
| rerank | model id + revision, query, chunk text |

Cache entries store the originally measured latency. Reported latency comes from a **dedicated latency pass**: 20 questions, LLM cache bypassed, after a warm-up, with the model kept loaded. A config that doesn't change a question's top 5 reuses the earlier generation and judgement at no cost.

---

## 15. Appendix

### 15.1 Glossary

| Term | Meaning |
|---|---|
| **Dense retrieval** | Search by embedding similarity (here cosine over 1536-d OpenAI vectors). Good with paraphrases, weaker on exact terms and rare names. |
| **Sparse retrieval** | Search over high-dimensional vectors whose non-zero entries are terms (BM25, SPLADE). Good at exact keywords. |
| **BM25** | A lexical ranking function: term frequency with saturation (`k1`) and length normalisation (`b`), weighted by inverse document frequency. Here `k1=1.2`, `b=0.75`. |
| **Hybrid search** | Run dense and sparse retrieval together and fuse their ranked lists. |
| **RRF (Reciprocal Rank Fusion)** | score(d) = Σ over lists of 1/(k + rank(d)), with k=60 ([Cormack et al. 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)). Rank-based, so fused scores are not useful as thresholds. |
| **Prefetch** | In the Qdrant Query API, a sub-query whose results feed a later step (here: dense and sparse prefetches feed RRF fusion). |
| **`modifier: idf`** | A Qdrant sparse-vector setting that makes the server multiply each term's weight by its inverse document frequency at query time. |
| **fnv1a32** | A fast, non-cryptographic 32-bit hash, used to turn each term into a sparse-vector index. |
| **Reranker (cross-encoder)** | A model that reads (query, passage) together and outputs a relevance score. More accurate than embeddings but slower, so it runs only on the top ~20 candidates. |
| **q8 / QAT / quant tag** | q8 = 8-bit quantized weights. QAT = quantization-aware training (the model was trained to tolerate quantization). A quant tag (e.g. `q4_K_M`) pins which quantized file Ollama pulls. |
| **Prefill** | The LLM phase that reads the prompt before generating; its time grows with prompt length. |
| **Faithfulness** | The fraction of an answer's claims that the provided context supports ([RAGAS](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)). |
| **ALCE** | A benchmark and method for checking whether cited passages support each sentence ([Gao et al. 2023](https://arxiv.org/abs/2305.14627)). |
| **hit@k** | 1 if at least one relevant chunk is in the top k, averaged over questions. |
| **Recall@k / evidence recall@k** | The fraction of relevant chunks (or gold evidence spans) found in the top k. |
| **MRR** | Mean reciprocal rank of the first relevant result (0 if none within k) ([Voorhees, TREC-8](https://www.nist.gov/publications/trec-8-question-answering-track-report)). |
| **nDCG@k / IDCG** | Normalised discounted cumulative gain: rewards relevant results near the top. IDCG is the DCG of the ideal ordering, used to normalise to 0–1 ([Järvelin and Kekäläinen 2002](https://trepo.tuni.fi/bitstream/10024/65718/1/cumulated_gain_based_indicators_2002.pdf)). |
| **Macro-average** | Compute the metric per question, then average, so every question counts equally. |
| **n_ret / n_gen** | Number of answerable test questions (retrieval metrics) / all test questions (generation metrics). |
| **Paired bootstrap** | Resample questions with replacement many times, recompute the difference between two configs on the same questions, and read the 95% CI from the spread. |
| **McNemar's test** | A significance test for paired yes/no outcomes (e.g. hit@5 for two configs on the same questions). |
| **Wilson CI** | A confidence interval for a proportion that behaves well with small samples. |
| **Cohen's κ** | Agreement between two raters corrected for chance agreement (1 = perfect, 0 = chance). |
| **Canary** | A deliberately wrong answer planted to check that the judge catches errors. |
| **NFKC** | A Unicode normalisation form that, among other things, expands ligatures like "ﬁ" into "fi". |
| **OAI-PMH** | arXiv's metadata-harvesting protocol; used here to read each paper's licence. |
| **SSE** | Server-Sent Events: a one-way HTTP stream used to send tokens as they are generated. |
| **pino** | The JSON logger built into Fastify. |
| **te3s / te3l** | Short slugs for `text-embedding-3-small` / `-large` in collection names. |
| **Golden set** | A fixed, versioned set of questions with reference answers and evidence, used for every comparison. |
| **Ablation** | Changing one component at a time to measure its effect. |
| **Spend guard / ledger** | A pre-flight token count and cost estimate that blocks `index` runs above a cap / an append-only log of every paid embedding call. |

### 15.2 References

**Ollama:** [macOS install](https://docs.ollama.com/macos) · [Chat API](https://docs.ollama.com/api/chat) · [Structured outputs](https://docs.ollama.com/capabilities/structured-outputs) · [FAQ](https://docs.ollama.com/faq) · [ollama-js](https://github.com/ollama/ollama-js) · [Releases](https://github.com/ollama/ollama/releases)

**Models:** [qwen3.5 tags](https://ollama.com/library/qwen3.5/tags) · [qwen2.5](https://ollama.com/library/qwen2.5) · [qwen3](https://ollama.com/library/qwen3) · [gemma4](https://ollama.com/library/gemma4) · [gemma4 tags](https://ollama.com/library/gemma4/tags) · [llama3.1](https://ollama.com/library/llama3.1) · M4 throughput (third-party, partly estimates; UNVERIFIED on this machine): [ModelFit M4 16GB](https://modelfit.io/blog/best-llm-macbook-air-m4-16gb/), [ModelFit Qwen3.5 4B run](https://modelfit.io/r/s5vpkcoole/)

**Rerankers:** [Xenova/bge-reranker-base](https://huggingface.co/Xenova/bge-reranker-base) · [mixedbread-ai/mxbai-rerank-xsmall-v1](https://huggingface.co/mixedbread-ai/mxbai-rerank-xsmall-v1) · [onnx-community/bge-reranker-v2-m3-ONNX](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX) · [transformers.js dtypes](https://huggingface.co/docs/transformers.js/guides/dtypes)

**Qdrant:** [Hybrid queries](https://qdrant.tech/documentation/concepts/hybrid-queries/) · [Vectors (named and sparse)](https://qdrant.tech/documentation/concepts/vectors/) · [Sparse vector search](https://qdrant.tech/documentation/search/text-search/sparse-vector-search/) · [Server-side BM25](https://qdrant.tech/documentation/inference/inference-bm25/) · [Full-text search](https://qdrant.tech/documentation/search/text-search/full-text-search/) · [Cloud Inference](https://qdrant.tech/documentation/cloud/inference/) · [Free tier and inactivity](https://qdrant.tech/documentation/cloud/create-cluster/) · [Releases](https://github.com/qdrant/qdrant/releases)

**OpenAI:** [Embeddings guide](https://developers.openai.com/api/docs/guides/embeddings) · [Embeddings API reference](https://developers.openai.com/api/reference/resources/embeddings/methods/create) · [Pricing](https://developers.openai.com/api/docs/pricing)

**arXiv:** [API Terms of Use](https://info.arxiv.org/help/api/tou.html) · [Bulk data](https://info.arxiv.org/help/bulk_data.html) · [robots.txt](https://arxiv.org/robots.txt)

**Evaluation:** RAGAS [paper](https://arxiv.org/abs/2309.15217), [faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/), [context precision](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/), [context recall](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/) · [ARES](https://arxiv.org/abs/2311.09476) · [ALCE (Gao et al. 2023)](https://arxiv.org/abs/2305.14627) · [BEIR](https://arxiv.org/abs/2104.08663) · [nDCG](https://trepo.tuni.fi/bitstream/10024/65718/1/cumulated_gain_based_indicators_2002.pdf) · [MRR / TREC-8](https://www.nist.gov/publications/trec-8-question-answering-track-report) · [RRF](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) · Judge bias: [Panickssery et al. 2024](https://arxiv.org/abs/2404.13076), [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)

**Frameworks:** [Fastify Reply](https://fastify.dev/docs/latest/Reference/Reply/) · [Hono streaming](https://hono.dev/docs/helpers/streaming)

**Package versions** (from `npm view`, 2026-12-15): ollama 0.6.4, @huggingface/transformers 4.3.2, unpdf 3.1.0, pdfjs-dist 6.5.438, pdf-parse 2.4.5, fastify 5.12.9, @fastify/static 11.0.0, hono 5.0.3, @hono/node-server 2.1.13, express 5.3.0, vitest 5.1.2, zod 4.6.7, gpt-tokenizer 4.1.2, js-tiktoken 1.0.21, @qdrant/js-client-rest 1.20.0, openai 7.74.1 (7.74.0 installed).

### 15.3 Verification status

**Verified on 2026-12-15:**
- Qdrant parameterised RRF `k` is available from v1.16.0, and weighted RRF from v1.17.0 ([hybrid queries](https://qdrant.tech/documentation/concepts/hybrid-queries/)).
- Qdrant free tier: 1 GB RAM, 0.5 vCPU, 4 GB disk, 1 node; suspended after 1 week unused; deleted after 4 weeks of inactivity if not reactivated ([create cluster](https://qdrant.tech/documentation/cloud/create-cluster/)).
- Ollama tags exist: `qwen3.5:9b-q4_K_M` 6.6 GB, `qwen3.5:4b-q4_K_M` 3.3 GB ([qwen3.5 tags](https://ollama.com/library/qwen3.5/tags)); `gemma4:e4b-it-qat` 6.1 GB, `gemma4:12b-it-qat` 7.2 GB ([gemma4 tags](https://ollama.com/library/gemma4/tags)).
- `typescript` 7.0.2 is in `package-lock.json` only as `"peer": true`; `package.json` declares only `@types/node` as a devDependency.
- `rrf()` truncates to `topN`, and `query.js` passes `FINAL_TOP_K`.

**Still UNVERIFIED (re-check when relevant):**
- Ollama throughput on this exact machine (Step 0.3).
- Which variant a bare Ollama tag pulls on Apple Silicon (hence the pinned quant tags).
- Ollama's current default `num_ctx` (always set explicitly).
- That `cl100k_base` is the tokenizer for `text-embedding-3-*` (the estimate falls back to chars/4).
- Whether the owner's free cluster supports server-side `qdrant/bm25`, and its server version (Step 0.4).
- The exact MMR request shape in the Qdrant Query API.
- Whether sparse indices must be sorted and unique (we send them sorted and unique anyway).
- Whether `node:sqlite` is still experimental on Node 26 (not used).
- Whether short snippets of non-CC papers in a public demo are acceptable (legal question).
- Whether arXiv HTML versions exist for every paper (PDF stays the source).
- The default transformers.js dtype on Node CPU (we always pass `dtype`).
