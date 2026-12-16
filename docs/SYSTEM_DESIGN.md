# PaperTrail system design

*Ask anything about your documents. Every answer is cited to the page.*

This document describes how PaperTrail is built: its components, the data that flows between them, the contracts at each boundary, and the reasons behind the main choices. The requirements, delivery steps and acceptance checks live in [PRD.md](PRD.md); progress and measured numbers live in [STATUS.md](STATUS.md). Where this document and the PRD disagree, the PRD wins and this file should be fixed.

**Status:** target design as of 2026-12-15. Most of it is not built yet. §13 maps today's code to the target.

---

## 1. What the system does

PaperTrail answers natural-language questions about a fixed corpus of 20 arXiv papers on retrieval-augmented generation. For each question it:

1. finds the passages most likely to contain the answer (hybrid dense + sparse search, then a cross-encoder reranker);
2. asks a local LLM to answer **only** from those passages, citing each claim as `[n]`;
3. returns the answer with citations that resolve to paper, section and page, or the exact refusal sentence `I don't know based on the provided papers.`

An evaluation harness measures every retrieval change against a frozen golden question set, so each component's contribution is a number, not a claim.

**Design goals, in priority order:**

| Goal | What it means for the design |
|---|---|
| Grounded and citable | Every chunk carries paper, section, page span and character offsets. Citations are validated against the context the model actually saw. |
| Measurable | One `ask()` pipeline is shared by the CLI, the API and the eval, so what is measured is what is served. Every run records its full config. |
| Near-zero cost | One paid call type (OpenAI embeddings), funnelled through a single ledgered function with a spend guard and a cache. Everything else is local or free tier. |
| Runs on one laptop | Apple M4, 16 GB unified memory. At most one LLM in memory at a time. |
| Swappable parts | Embedding, LLM and reranker sit behind small interfaces chosen by config. |

**Non-goals:** multi-user features, auth, chat history, OCR or figure understanding, hosted RAG frameworks (LangChain, LlamaIndex, RAGFlow), live deployment.

---

## 2. Deployment view

Everything runs on the owner's laptop except the vector database and the embedding API.

```mermaid
flowchart LR
  subgraph Laptop["Laptop: Apple M4, 16 GB"]
    UI[Browser UI<br/>public/] -->|HTTP| API[Fastify API<br/>127.0.0.1:3000]
    CLI[CLI scripts<br/>ask, index, eval] --> PIPE
    API --> PIPE[pipeline.ask]
    PIPE --> RR[Reranker<br/>transformers.js, in-process]
    PIPE -->|HTTP| OLL[Ollama server<br/>127.0.0.1:11434]
    PIPE --> CACHE[(.cache/<br/>embed, gen, judge,<br/>rerank, spend.jsonl)]
    DATA[(data/<br/>manifest, PDFs, text,<br/>golden set)] --> PIPE
    PIPE --> RES[(results/)]
  end
  PIPE -->|HTTPS, paid| OAI[OpenAI Embeddings API<br/>text-embedding-3-small]
  PIPE -->|HTTPS| QD[(Qdrant Cloud<br/>free tier)]
  DL[scripts/download-papers.js] -->|HTTPS, 1 req per 3.5 s+| ARX[export.arxiv.org]
  DL --> DATA
```

| Component | Where it runs | Notes |
|---|---|---|
| Node app (pipeline, CLI, API) | Laptop, Node v26, ESM | Plain JS type-checked by `tsc --noEmit` |
| Ollama | Laptop, v0.40.22 | Answer model `qwen3.5:9b-q4_K_M`, judge `gemma4:12b-it-qat` |
| Reranker | Laptop, in the Node process | `Xenova/bge-reranker-base` (q8, 279 MB), loaded lazily |
| Vector DB | Qdrant Cloud, free tier, server v1.20.3 | 1 GB RAM, 0.5 vCPU, 4 GB disk. Suspended after 1 week idle. |
| Embeddings | OpenAI API | The only paid dependency |
| Corpus source | arXiv | Pinned versions, downloaded once, never committed |

---

## 3. Components

The code lives in `src/`, grouped by concern. Arrows point from caller to callee.

```mermaid
flowchart TB
  subgraph Entry["Entry points"]
    IDX[index.js]
    ASK[query.js / npm run ask]
    SRV[server/app.js]
    EV[eval/run.js]
  end
  subgraph Core["Core"]
    PL[pipeline.js: ask]
    CTX[buildContext.js]
    CIT[citations.js]
    PR[prompts/*.v1.js]
  end
  subgraph Ingest["ingest/"]
    MAN[manifest.js] --> LP[loadPdf.js] --> CL[cleanPdfText.js] --> CH[chunkPaper.js]
    NT[normalizeText.js]
  end
  PC[prepareChunks.js]
  subgraph Retrieval["retrieval/"]
    DN[dense.js]
    BM[bm25Memory.js]
    SE[sparseEncoder.js]
    HY[hybrid.js]
    RF[rrf.js]
    RW[rewrite.js]
  end
  subgraph Providers["providers/"]
    EP[embedding/openai.js]
    LP2[llm/ollama.js]
    RP[rerank/transformers.js]
  end
  subgraph Cross["Cross-cutting"]
    CFG[config.js]
    ENV[env.js + clients.js]
    CA[cache.js]
    SG[spendGuard.js]
  end
  ST[store/qdrantStore.js]

  IDX --> Ingest --> PC
  IDX --> SG --> EP
  IDX --> SE
  IDX --> ST
  ASK --> PL
  SRV --> PL
  EV --> PL
  PL --> Retrieval
  PL --> RP
  PL --> CTX --> PR
  PL --> LP2
  PL --> CIT
  DN --> EP
  HY --> ST
  DN --> ST
  EP --> CA
  LP2 --> CA
  RP --> CA
  CL --> NT
  CH --> NT
```

| Layer | Responsibility | Key rule |
|---|---|---|
| **Ingest** | Turn pinned PDFs into clean, page-mapped text, then into section-aware chunks | One `normalizeText()` for cleaning, chunk offsets and golden-evidence matching |
| **prepareChunks** | Build the single chunk list every retriever and the eval read | Never chunk differently for one retriever |
| **Store** | Own the Qdrant collection: create, validate, delete-by-paper, upsert | Refuse to write into a collection whose config doesn't match |
| **Retrieval** | Produce a ranked list of 20 candidates for a question | Every config returns 20 for metrics; only the top 5 go to the LLM |
| **Providers** | Wrap external models behind small interfaces | Pipeline code imports interfaces and factories, never SDKs |
| **Core** | Orchestrate one question end to end; build the prompt; validate citations | One `ask()` for CLI, API and eval |
| **Eval** | Resolve gold evidence, score retrieval and answers, write reports | Numbers in the README come only from generated files |
| **Cross-cutting** | Config, env, cache, spend control, logging | Every tunable value lives in `config.js`; env and clients are created lazily |

---

## 4. Data model

### 4.1 Paper (manifest record)

`data/papers.manifest.json`, committed (arXiv metadata is CC0).

```json
{ "id": "2005.11401", "version": "v4", "shortName": "RAG",
  "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
  "firstAuthor": "Patrick Lewis", "year": 2020, "license": "arXiv non-exclusive",
  "absUrl": "https://arxiv.org/abs/2005.11401", "pdfUrl": "https://export.arxiv.org/pdf/2005.11401v4",
  "sha256": "…", "pages": 19 }
```

`paperId` = arXiv id plus version (`2005.11401v4`). Versions are pinned because several papers have been revised and an unpinned download would move gold evidence.

### 4.2 Chunk

The unit of retrieval, citation and evaluation.

| Field | Example | Purpose |
|---|---|---|
| `chunkId` | UUID from `sha256(paperId + "\|" + chunkerVersion + "\|" + text)` | Deterministic point id; content-addressed, so a changed chunk gets a new id |
| `paperId`, `arxivId`, `title`, `year` | `2310.11511v1`, … | Filtering, display, arXiv link |
| `section` | `3 Self-RAG › 3.2 Training` | Citation, and part of `searchText` |
| `pageStart`, `pageEnd` | `5`, `6` | Page-level citation |
| `charStart`, `charEnd` | offsets into the paper's normalised full text | Gold-evidence overlap (§4.4) and exact source lookup |
| `text` | chunk text, no prefix | Shown to the user and the LLM |
| `searchText` | `"<Title> — <Section>: <text>"` | What gets embedded and BM25/sparse-encoded (not stored separately) |
| `chunkerVersion` | `section_v1` | Part of the id and the collection name |

Chunk size: 150–1,500 characters (to be re-tuned for papers). Expected ~800–900 chunks for the corpus, with references dropped and appendices kept.

### 4.3 Qdrant collection

One collection per (embedding model, chunker, retrieval mode):

```
rag_papers__<modelSlug>_<dim>__<chunkerId>__<dense|hybrid>
e.g. rag_papers__te3s_1536__section_v1__hybrid
```

| Item | Value |
|---|---|
| Named vector `dense` | 1536-d, cosine |
| Named sparse vector `sparse` | Client-side BM25-TF values, `modifier: "idf"` (hybrid collections only) |
| Payload | The chunk fields above, minus `searchText` |
| Payload indexes | `paperId` (keyword), `year` (integer) |
| Collection metadata | Embedding model, dim, chunker version, checked on every reuse |

Size: ~900 × 1536 × 4 B ≈ 5.5 MB of vectors per collection, plus payload. Budget: at most 6 collections and under 200 MB in total, well inside the free tier. `scripts/qdrant-cleanup.js` deletes experiment collections.

### 4.4 Golden question

`data/eval/golden.v1.json`, committed. Gold evidence is stored as **verbatim quotes (10–40 words)**, not chunk ids. At eval time each quote is resolved to a character span in the normalised paper text, and each retrieved chunk gets a graded relevance from its overlap with that span (2 if it covers ≥ 90%, 1 if ≥ 30% or ≥ 80 chars, else 0). This keeps one golden file valid across chunkers. Full schema: PRD §8.1.

### 4.5 Answer and trace

```json
{ "answer": "Self-RAG trains the LM to emit a Retrieve token … [1][3]",
  "citations": [{ "n": 1, "chunkId": "…", "paperId": "2310.11511v1", "title": "Self-RAG …",
                  "section": "3.1 …", "pageStart": 4, "pageEnd": 4, "score": 0.91,
                  "absUrl": "https://arxiv.org/abs/2310.11511" }],
  "refused": false,
  "trace": { "traceId": "…", "config": "R3", "configHash": "…",
             "timings_ms": { "embed": 0, "retrieve": 0, "rerank": 0, "rewrite": 0,
                             "llm_prefill": 0, "llm_gen": 0, "total": 0 },
             "tokens": { "prompt": 0, "output": 0, "embed_query": 0 },
             "retrieval": { "candidates": 20, "final": 5, "top_scores": [], "llm_called": true },
             "models": { "chat": "qwen3.5:9b-q4_K_M", "embed": "text-embedding-3-small",
                         "rerank": "Xenova/bge-reranker-base:q8" } } }
```

---

## 5. Indexing flow

```mermaid
sequenceDiagram
  autonumber
  participant CLI as npm run index
  participant ING as ingest/*
  participant PC as prepareChunks
  participant SG as spendGuard
  participant EP as EmbeddingProvider
  participant C as .cache/embed
  participant ST as qdrantStore
  participant Q as Qdrant Cloud

  CLI->>ING: manifest → loadPdf (per page) → cleanPdfText → chunkPaper
  ING-->>PC: chunks with section, pages, char offsets
  PC-->>CLI: chunk list (text + searchText + payload)
  CLI->>C: look up each searchText
  CLI->>SG: count tokens of cache misses, estimate $
  alt estimate > EMBED_MAX_USD and no --yes, or --dry-run
    SG-->>CLI: print tokens and $, exit (no API call)
  end
  CLI->>EP: embed(misses) in batches (≤ 2048 inputs, ≤ 250k tokens)
  EP->>C: store vectors
  EP->>SG: append call to spend.jsonl
  CLI->>ST: ensureCollection (create, or validate config)
  loop each paper
    ST->>Q: delete points where paperId = X
    ST->>Q: upsert points in batches of ≤ 256 (dense + sparse)
  end
  CLI-->>CLI: report chunks, points, tokens, $ (second run: $0.00)
```

**Idempotency.** Chunk ids are content hashes, embeddings are cached by `(provider, model, dim, normalised text)`, and each paper's old points are deleted before its new ones are written. Running `index` twice gives the same ids and point count, and the second run makes zero embedding calls. Switching from a dense to a hybrid collection costs $0 because the vectors come from the cache.

**PDF cleaning** (PRD §7.5): NFKC (expands ligatures), drop the arXiv side stamp, page numbers and repeated running headers, de-hyphenate line breaks, join soft line breaks, cut everything from the last `References` heading to the start of the appendices, and keep a char → page map so every chunk knows its page span.

---

## 6. Query flow

```mermaid
sequenceDiagram
  autonumber
  participant U as CLI / API
  participant P as pipeline.ask
  participant O as Ollama
  participant E as EmbeddingProvider
  participant Q as Qdrant
  participant R as Reranker

  U->>P: question, config
  P->>O: health() (server up, model pulled)
  alt Ollama down
    P-->>U: error "Ollama not reachable at …" (before any retrieval)
  end
  opt R4 only
    P->>O: 3 query rewrites
  end
  P->>E: embed(question) (cached, ledgered)
  P->>Q: query: prefetch dense 20 (score_threshold) + sparse 20, fuse with RRF
  Q-->>P: 20 candidates
  P->>R: score(question, 20 passages)
  R-->>P: reranked 20
  alt top score < RERANK_MIN_SCORE (or no candidate passed thresholds)
    P-->>U: refusal sentence, llm_called: false
  else
    P->>P: buildContext: top 5 as [1]..[5] (Title, §Section, p. X)
    P->>O: generate (system prompt, JSON schema, temp 0, seed)
    O-->>P: {answer, citations}
    P->>P: validate JSON (1 retry), strip out-of-range [n], map n → chunk
    P-->>U: answer, citations, trace
  end
```

### 6.1 Retrieval configurations

Each row changes one thing relative to the row it builds on, so the eval can attribute gains.

| ID | Pipeline | Where fusion happens |
|---|---|---|
| R0 | Dense only (Qdrant cosine, top 20) | — |
| R1m | In-memory BM25 only (top 20) | — |
| R1q | Qdrant sparse vectors only | — |
| **R2** (baseline) | Dense 20 + in-memory BM25 20 → RRF k=60 | App side |
| R2n | Dense 20 + Qdrant sparse 20 → RRF | Qdrant Query API (one round trip) |
| R3 | R2n → bge-reranker-base | Qdrant, then reranker |
| R4 (SHOULD) | R3 with 3 LLM query rewrites, RRF over them | App side over Qdrant results |

R2 is the reference for every comparison. The default served config becomes the best measured one after Step 2.

### 6.2 Why these choices

- **Hybrid search.** Dense embeddings handle paraphrase; sparse handles exact terms such as model names, dataset names and numbers, which research papers are full of. RRF fuses by rank, so the two score scales never need calibrating against each other.
- **Client-side sparse vectors.** The same tokenizer and stemmer as the existing BM25, terms hashed with `fnv1a32` into sorted unique indices, and `modifier: "idf"` so Qdrant applies IDF at query time. It is deterministic, testable offline, and doesn't depend on the cluster's version supporting server-side BM25.
- **Reranker over the top 20.** A cross-encoder reads question and passage together, which is more accurate than comparing embeddings, but too slow for the whole corpus (~1.5 s for 20 passages measured on this M4). Recall@20 is therefore the reranker's ceiling, and the eval reports it.
- **Thresholds and refusal.** RRF scores are rank-based and useless as thresholds, so refusal is decided on raw scores: the dense cosine threshold and BM25 minimum (R2), or the reranker score (R3). If nothing passes, the system refuses without calling the LLM, which is faster and removes one way to hallucinate. All thresholds are tuned on the dev split only.

### 6.3 Generation contract

- **Context.** The top 5 chunks, numbered `[1]`–`[5]`, each labelled `(Title, §Section, p. X)` and delimited as data. The system prompt tells the model to treat paper text as data, not instructions.
- **Output.** JSON `{answer, citations: [n…]}` enforced by a zod schema passed to Ollama's `format`, then parsed and validated; one retry on invalid JSON.
- **Rules.** Answer only from the context, cite every claim inline as `[n]`, otherwise return exactly `I don't know based on the provided papers.`
- **Settings.** `temperature 0`, `seed 42`, `num_ctx 8192`, `num_predict 512`, `think: false`. A warning fires if `prompt_eval_count ≥ num_ctx` (silent truncation).
- **Citation validation.** Any `[n]` outside 1..5 is stripped and counted. Each valid `n` maps to the chunk's paper, section, page and arXiv URL. Links are built from the validated `paperId` only.
- **Versioning.** Prompts live in `prompts/answer.v1.js` and `prompts/judge.v1.js`; the version string is part of every cache key and results file.

---

## 7. Evaluation flow

```mermaid
flowchart LR
  G[golden.v1.json] --> V[validateGolden<br/>schema, quotes resolve,<br/>absent_terms not in corpus]
  V --> RET[Phase: retrieve<br/>all configs, 20 ranked chunks each]
  RET --> RM[retrieval metrics<br/>hit@k, evidence recall@k,<br/>MRR@10, nDCG@10, paper hit@5]
  RET --> GEN[Phase: generate<br/>answer model only, R2 and R3]
  GEN --> DET[deterministic checks<br/>citation validity, refusals]
  GEN --> JDG[Phase: judge<br/>judge model only]
  JDG --> JM[faithfulness, correctness]
  RM --> REP[report.js]
  DET --> REP
  JM --> REP
  REP --> OUT[results/runId/<br/>summary.json, results.md,<br/>per_question.jsonl]
```

| Design point | Choice |
|---|---|
| Splits | 40 questions (32 answerable, 8 unanswerable): dev 10 for tuning, test 30 frozen for reporting |
| Retrieval metrics | Macro-averaged over answerable test questions (`n_ret`); evidence recall@k is primary because it compares fairly across chunk sizes |
| Generation metrics | Over all test questions (`n_gen`), including refusals |
| Judge | `gemma4:12b-it-qat`: a different model family from the generator (less self-preference) and larger than it. Two calls per answer: claims vs context (faithfulness), key facts vs reference (correctness). Binary or enumerated labels, no 1–10 scores. |
| Judge failures | Invalid JSON after one retry → `judge_error`, excluded from that metric and counted. Never scored as 0. |
| Statistics | Paired bootstrap (10,000 resamples) for each delta against R2. "Improved" only if the 95% CI excludes 0. |
| Phases | Generate, then unload the model, then judge, so only one LLM is in memory at a time |
| Caching | A warm re-run of the whole eval takes under 2 min and costs $0.00 |

Full metric definitions and judge rules: PRD §14.

---

## 8. Interfaces

```js
/** @typedef {{
 *   id: string, model: string, dim: number, maxInputTokens: number,
 *   embed(texts: string[], ctx: {caller: string}): Promise<number[][]>,  // cached, ledgered
 *   estimateCost(texts: string[]): {tokens: number, usd: number}         // throws on unknown model
 * }} EmbeddingProvider */

/** @typedef {{
 *   health(): Promise<void>,                                              // throws if down or model missing
 *   generate(req: {system: string, messages: object[], format?: object, options?: object}):
 *     Promise<{text: string, usage: {prompt: number, output: number}, timings: object}>
 * }} LLMProvider */

/** @typedef {{
 *   id: string,
 *   score(query: string, passages: string[]): Promise<number[]>
 * }} Reranker */

/** ask(question: string, config?: string) →
 *   Promise<{answer: string, citations: Citation[], refused: boolean, trace: Trace}> */
```

HTTP API (Step 3): `src/server/` (Fastify 5). The shapes are typed in `src/types.js` (`AskRequest`, `AskResponse`, `ChunkView`, `ConfigList`, `HealthStatus`, `ApiError`, `ApiErrorCode`); `npm run serve` listens on `127.0.0.1:3000` (env `HOST`, `PORT`).

| Route | Success | Errors |
|---|---|---|
| `POST /api/ask` `{question, config?}` | 200 `AskResponse` | 400 `BAD_REQUEST`, 413 `PAYLOAD_TOO_LARGE`, 503 `OLLAMA_UNAVAILABLE` / `QDRANT_UNAVAILABLE` / `RERANKER_UNAVAILABLE` / `BUSY`, 500 `INTERNAL` |
| `GET /api/chunks/:id` | 200 `ChunkView` | 400 `BAD_REQUEST` (not a UUID), 404 `NOT_FOUND`, 503 `QDRANT_UNAVAILABLE` |
| `GET /api/configs` | 200 `ConfigList` | — |
| `GET /healthz` | 200 `HealthStatus` when every check is `"ok"` or `"not_used"` | 503 with the same `HealthStatus` body |
| `GET /*` | The web page from `public/` | 404 `NOT_FOUND` (`ApiError` body) for anything else, including unknown `/api/...` routes |

**`POST /api/ask` validation** (all 400 `BAD_REQUEST`): the body must be a JSON object with `question` (a string) and optionally `config` (a string) and nothing else. Unknown fields are refused, never dropped, and types are never coerced (`42` is not `"42"`). `question` is trimmed, then must be 1 to `API_QUESTION_MAX_CHARS` (1,000) characters (UTF-16 code units, as the browser's `maxlength` counts them). `config` must be one of `R0, R1m, R2, R1q, R2n, R2-t, R3, R4` (the message lists them); without it the default `RETRIEVAL_CONFIG` (R3) runs. Invalid JSON, an empty body and a body that is not `application/json` are 400 too (Fastify's 415 is mapped to 400). A body over `API_BODY_LIMIT_BYTES` (10,240 bytes) is 413 `PAYLOAD_TOO_LARGE`, before it is parsed.

**Error body** (`ApiError`), for every non-2xx answer except `/healthz`'s 503 (and Fastify's own 503 to requests that arrive while the server is shutting down):

```json
{"error": {"code": "BAD_REQUEST", "message": "The question is longer than 1000 characters."}}
```

| `code` | Status | When | `message` |
|---|---|---|---|
| `BAD_REQUEST` | 400 | Validation (above); a chunk id that is not a UUID (of any length); a malformed URL (bad `%`-escape); other client errors with their own 4xx status, e.g. an unsatisfiable `Range` on a static file | Says what is wrong, built from the schema's own field names; never echoes request values or the URL |
| `NOT_FOUND` | 404 | No chunk with that id; unknown route; a static path `@fastify/static` refuses (403) | Fixed |
| `PAYLOAD_TOO_LARGE` | 413 | Body over 10,240 bytes | Fixed |
| `OLLAMA_UNAVAILABLE` | 503 | Ollama down, the model not pulled, an LLM call timed out (`LLM_TIMEOUT_MS`) | Fixed |
| `QDRANT_UNAVAILABLE` | 503 | Qdrant unreachable, the collection missing, any Qdrant client error, Qdrant settings missing from `.env` | Fixed |
| `RERANKER_UNAVAILABLE` | 503 | The reranker model is missing (`RERANKER_MODEL_MISSING`) or failed to load or run (`RERANKER_LOAD_FAILED`) | Fixed: "Run `npm run models:download`" |
| `BUSY` | 503 | The question waited more than `LLM_TIMEOUT_MS` (120 s) behind others (§12); also sent (to no one) when the client disconnected while its question waited | Fixed |
| `INTERNAL` | 500 | Anything else: an embedding API error, invalid model JSON after its retry, a bug | Fixed; the details go to the log only |

A 5xx message is always the fixed sentence for its code, never the error's own text, so it cannot carry keys, credentialed hosts or stack traces. Every message also passes through the same redaction as the logs. The code comes from *where* the error was thrown, not from its wording: the API wraps the LLM provider, the Qdrant client and the reranker so that each error is tagged with its provider (`src/server/errors.js`, `classifyError`). The providers' documented messages are a fallback only.

**Examples** (values are illustrative):

```http
POST /api/ask
Content-Type: application/json

{"question": "What does HyDE generate before retrieval?"}
```

```json
200
{
  "answer": "HyDE first has an instruction-following language model generate a hypothetical document for the query [1].",
  "citations": [{"n": 1, "chunkId": "34769dc4-1f56-9fc5-57c4-ac3f978bc2d6", "paperId": "2212.10496v1",
                 "title": "Precise Zero-Shot Dense Retrieval without Relevance Labels", "section": "3 Methodology",
                 "pageStart": 3, "pageEnd": 3, "score": 6.12, "absUrl": "https://arxiv.org/abs/2212.10496"}],
  "refused": false,
  "refusedBy": null,
  "config": "R3",
  "configHash": "05532fc02b28",
  "traceId": "8f0e6a52-3c4b-4d1e-9a57-0c2b7d9e41aa",
  "timings": {"embed_ms": 310, "retrieve_ms": 240, "rerank_ms": 1560, "rewrite_ms": 0, "llm_ms": 9800, "total_ms": 12100},
  "usage": {"prompt_tokens": 1450, "output_tokens": 62}
}
```

A refusal is still a 200: `{"answer": "I don't know based on the provided papers.", "citations": [], "refused": true, "refusedBy": "rerank_min_score", ...}`, with `usage` 0/0 when the LLM was not called. `refusedBy` is `"thresholds"`, `"rerank_min_score"`, `"llm"` or `null`. The response holds no chunk text; the page fetches a passage per citation:

```http
GET /api/chunks/34769dc4-1f56-9fc5-57c4-ac3f978bc2d6
```

```json
200
{"chunkId": "34769dc4-1f56-9fc5-57c4-ac3f978bc2d6", "paperId": "2212.10496v1", "arxivId": "2212.10496",
 "title": "Precise Zero-Shot Dense Retrieval without Relevance Labels", "year": 2022, "section": "3 Methodology",
 "pageStart": 3, "pageEnd": 3, "text": "HyDE first instructs an instruction-following language model to generate a hypothetical document for the query. …",
 "absUrl": "https://arxiv.org/abs/2212.10496"}
```

The chunk is read with one Qdrant `retrieve` (payload only) from the default config's collection. The dense and hybrid collections hold the same ids and payloads, so citations from any config resolve. The id may be upper or lower case. `absUrl` is always rebuilt from `paperId` (`arxivAbsUrl`), never read from the payload.

```http
GET /api/configs
```

```json
200
{"default": "R3", "configs": [{"id": "R0", "description": "Dense only (Qdrant cosine)"}, {"id": "R1m", "description": "In-memory BM25 only"}, …,
                              {"id": "R4", "description": "R3 over the question plus multiQueryN rewrites, fused by RRF before reranking"}]}
```

```http
GET /healthz
```

```json
200
{"ollama": "ok", "qdrant": "ok", "reranker": "ok", "model": "qwen3.5:9b-q4_K_M",
 "collection": "rag_papers__te3s_1536__section_v1__hybrid", "config": "R3"}
```

`/healthz` checks Ollama (`health()`: server up and model pulled) and Qdrant (`collectionExists` on the default config's collection) in parallel. Each check has a 3 s limit and a failure never escapes the route. It also checks that the reranker's model files are on disk (`missingModelFiles`, no model load) when the default config reranks; otherwise `reranker` is `"not_used"`. Any `"down"` or `"missing"` gives 503 with the same body, e.g. `{"ollama": "down", "qdrant": "ok", "reranker": "ok", …}`.

---

## 9. Storage and caching

| Store | Contents | Committed? |
|---|---|---|
| `data/papers.manifest.json` | Paper metadata | Yes |
| `data/eval/golden.v1.json` | Golden set (short quotes only) | Yes |
| `data/pdfs/`, `data/text/`, `data/chunks/` | PDFs, extracted text, chunk dumps | **No** (licensing) |
| `results/<date>-<configHash>/` | `summary.json`, `results.md`, `per_question.jsonl` (chunk ids, not text) | Yes |
| `.cache/` | JSONL caches per kind, `spend.jsonl`, Hugging Face models | No |
| Qdrant Cloud | Vectors and chunk payloads | Private cluster |

Cache keys are the sha256 of a canonical JSON of everything that affects the output:

| Kind | Key inputs |
|---|---|
| embed | provider, model, dim, normalised text |
| gen / rewrite | model digest, full rendered prompt, options, prompt version |
| judge | judge digest, judge prompt version, schema hash, question, context, answer, reference |
| rerank | model id and revision, query, chunk text |

Entries store the originally measured latency. Reported latencies come from a separate pass that bypasses the LLM cache.

---

## 10. Cost control

All paid calls go through `EmbeddingProvider.embed()`. There is no other path to a paid API.

- **Ledger.** Every call (indexing and query embeddings) appends `{time, caller, model, tokens, usd}` to `.cache/spend.jsonl`. `npm run spend` prints the total.
- **Guard.** `index` counts uncached tokens first and prints the estimate. Above `EMBED_MAX_USD` ($0.25) it aborts unless `--yes` is passed. `--dry-run` never calls the API.
- **Unknown models.** A model missing from `EMBED_PRICE_PER_1M_USD` is refused, never estimated as $0.
- **Expected spend.** A full index is ~401k tokens ≈ $0.008. The day's budget is ≤ $0.10, with a hard stop at $1.00.

---

## 11. Resource budget (16 GB laptop)

| Item | Memory | Measured speed |
|---|---|---|
| `qwen3.5:9b-q4_K_M` (answers) | 6.6 GB on disk | 18.29 tok/s, memory pressure green |
| `gemma4:12b-it-qat` (judge) | 7.2 GB on disk | 13.45 tok/s, memory pressure briefly yellow |
| `bge-reranker-base` q8 | 279 MB | 1.47 s for 20 passages |

Rules that follow from this:

- Never load both LLMs at once: `OLLAMA_MAX_LOADED_MODELS=1`, `keep_alive: 0` between eval phases.
- The reranker loads lazily, only for configs that use it.
- Close Chrome and other heavy apps during generation and judge runs.
- If memory pressure stays yellow during the first real judge run (8k context uses more memory than the speed test did), the judge falls back to `gemma4:e4b-it-qat` (6.1 GB), and the README says so.

**Latency budget per question (best config, warm models):** query embedding plus Qdrant round trip under 1.5 s, reranker ~1.5 s, generation of ~150 tokens ≈ 8 s plus prefill of ~2.2k prompt tokens (not yet measured). Target: p95 under 30 s end to end; refusals without an LLM call under 2 s.

---

## 12. Reliability, observability, security

**Failure handling**

| Failure | Behaviour |
|---|---|
| Ollama down or model not pulled | `ask()` fails fast with `Ollama not reachable at <host>` before any retrieval or paid call |
| Missing API key | Detected only when an embedding call is about to happen; BM25 and the eval's offline parts run without `.env` |
| Collection config mismatch | Indexer refuses to write and names the mismatch |
| Embedding API errors | SDK retries (2). A failing paper is reported, indexing continues, exit code 1 |
| Qdrant upsert error | Batches of ≤ 256, retried once |
| LLM timeout | 120 s per call; that eval item fails with an error and is excluded and counted |
| Invalid LLM JSON | One retry, then an error (generation) or `judge_error` (judge) |
| API: a provider fails during a question | 503 with the provider's code (`OLLAMA_`, `QDRANT_`, `RERANKER_UNAVAILABLE`), anything else 500 `INTERNAL` (§8); the server keeps running and the next question is tried normally |
| API: the reranker cannot load at start | `npm run serve` still starts and logs a warning, and reranking configs answer 503 `RERANKER_UNAVAILABLE`. When the model files are missing, `/healthz` reports `reranker: "missing"` (503) and asks work once `npm run models:download` has run (no restart needed). `/healthz` only checks that the files exist: damaged files that fail to load still show `"ok"`, and the failure shows only in the start-up warning and the asks' 503 |

**One question at a time (API).** The answer model and the reranker (~2 GB) share 16 GB with everything else, so `POST /api/ask` runs questions one after another through a small in-process FIFO queue (`createAskQueue` in `src/server/app.js`). A question that has not started within `LLM_TIMEOUT_MS` (120 s) is dropped without running and gets 503 `BUSY`. The question that is running is bounded by the providers' own timeouts (120 s per LLM call). A failed question frees the queue like a successful one. A question whose client disconnected while it waited is skipped when its turn comes (no embedding, no LLM call) and logged as `msg: "ask skipped: client disconnected"`. `/healthz`, `/api/chunks/:id` and `/api/configs` do not wait in the queue. When the default config reranks, `npm run serve` loads the reranker before it listens, so the first question does not pay the load. SIGINT/SIGTERM let the running question finish, and a second signal exits at once.

**Observability.** Each query produces one trace (§4.5) with per-stage milliseconds, token counts, top scores, whether the LLM was called, the config and its hash, and model tags. The API logs it as one structured pino JSON line. The logging rules (`src/server/app.js`, `src/server/errors.js`):
- Level `LOG_LEVEL` (default `info`). Fastify's own per-request lines ("incoming request", "request completed") are off.
- One `info` line per answered question, `msg: "ask"`: `traceId`, `config`, `configHash`, `timings_ms` (`embed`, `retrieve`, `rerank`, `rewrite`, `llm_prefill`, `llm_gen`, `total`), `queue_ms`, `tokens` (`prompt`, `output`, `embed_query`), `refused`, `refused_by`, `llm_called`, `candidates`, `final`, `invalid_citations`, `models`. A refusal is logged the same way. The question text is added only when `LOG_QUESTIONS=true`, redacted like everything else.
- A 5xx logs one `error` line, `msg: "request failed"`, with the error code, the route pattern and the error (type, message, code, provider, Qdrant's reason, causes and stack, all redacted). Every 4xx logs one `info` line, `msg: "request rejected"`, with only the code, the status and the route pattern (`/api/chunks/:id`; `null` for unknown routes and malformed URLs), never the raw URL, which may hold user text. A failed `/healthz` check logs a `warn` line.
- Redaction: the `authorization`, `cookie`, `api-key` and `x-api-key` request headers are redacted by path. Every string that reaches the logger (a pino `logMethod` hook, and the `err` serializer) passes through `redactSecrets`, which replaces `sk-…` keys, `eyJ…` JWTs, `api_key=…`-style pairs (also prefixed, quoted or with an auth scheme: `QDRANT_API_KEY=…`, `client_secret=…`, `'apiKey': '…'`, `Authorization: Basic …`), Bearer tokens and `user:password@` in URLs. It runs in linear time, so long attacker-made strings cannot stall the logger.

**Security.**
- Secrets come only from `.env`, are validated without being printed, and never reach the browser or the logs (key-like strings are redacted).
- The API binds to `127.0.0.1` and has no auth; CORS is off (no CORS headers, same origin only). API error messages never carry keys, credentialed hosts or stack traces (§8).
- The UI inserts all model and chunk text with `textContent`, never `innerHTML`.
- Retrieved text goes into the prompt as delimited data.
- CI uses no secrets and no network models.

---

## 13. Current state vs target

State on 2026-12-16, after Step 3: Steps 1-3 are built. Step 4 adds documentation and two README tooling scripts (`report:readme`, `check:numbers`), with no pipeline change.

| Area | Built (Steps 1-3) | Still target only / not built | Step |
|---|---|---|---|
| Corpus | 20 pinned arXiv papers from `data/papers.manifest.json`; `npm run data:download` fetches the PDFs (gitignored) | PDF upload in the UI | 1 |
| Ingest | `ingest/`: unpdf text per page → `cleanPdfText` → `chunkPaper` (`section_v1`, page spans and char offsets); 1,091 chunks | CH2/CH3 fixed-size chunkers (stretch) | 1 |
| Chunk ids | UUID-formatted sha256 of `paperId` + chunker version + text (`prepareChunks.js`); per-paper delete before upsert | Nothing | 1 |
| Citations | Paper, section and pages per `[n]`; numbers outside the context are stripped and counted (`citations.js`) | Nothing | 1 |
| Answer model | Ollama `qwen3.5:9b-q4_K_M` behind `LLMProvider` (`providers/llm/`) | Nothing | 1 |
| Embeddings | OpenAI `text-embedding-3-small` behind `EmbeddingProvider`: token count, JSONL cache, spend ledger, spend guard | `-large` embeddings (stretch, Q3 open) | 1 |
| Retrieval | Configs R0, R1m, R2, R1q, R2n, R2-t, R3, R4 in `pipeline.js`. Default R3: native Qdrant hybrid (dense + sparse prefetch, server-side RRF k = 60), then `Xenova/bge-reranker-base` q8 on the fused top 20, `RERANK_MIN_SCORE` -1.45, top 5 to the LLM | Nothing | 1-2 |
| Collections | `rag_papers__te3s_1536__section_v1__dense` (named `dense` vector) and `rag_papers__te3s_1536__section_v1__hybrid` (`dense` + `sparse`, IDF modifier); model, dim and chunker checked on every reuse | Nothing | 1-2 |
| Eval | Golden set v1, 40 owner-approved questions (dev and test splits); retrieval metrics, judged faithfulness and correctness (`gemma4:12b-it-qat`), paired-bootstrap CIs, ablation table in `results/ablation-2026-12-16/` | The judge is not yet validated against human labels (J7) or canary answers (J6) | 1-2 |
| Interface | `npm run ask`; Fastify API with 4 routes (`POST /api/ask`, `GET /api/chunks/:id`, `GET /api/configs`, `GET /healthz`); web page in `public/` where each `[n]` opens the cited passage | Streaming answers (SSE, stretch) | 1, 3 |
| Tests and CI | vitest, offline by default: 902 passed, 7 skipped; 226/226 with `RUN_INTEGRATION=1` (STATUS, Step 3 Wave A). GitHub Actions on every push and pull request: `npm ci`, typecheck, tests, `eval:validate -- --schema-only`, `eval:bm25` | Coverage report (stretch) | 3 |
| Observability | One pino `info` line per ask (`msg: "ask"`): traceId, config, timings, tokens, refusal, models; secrets redacted; no hostname; the question only when `LOG_QUESTIONS=true` | Latency pass output file (`results/latency-<date>.json`) | 3 |
| Deployment | Not built. Local only: the API listens on `127.0.0.1:3000` by default, with no auth and no CORS | Public deployment (see "Public deployment" below) | Out of scope |

Still target only:

- **PDF upload.** The page answers over the fixed 20 papers. Whether the UI ever takes uploads is an open question (CLAUDE.md "Open").
- **Public deployment.** It needs the corpus licensing choice (PRD §7.4), the Qdrant keep-alive decision (Q7), binding to `0.0.0.0` behind a reverse proxy, rate limiting, and a host that can reach an LLM.
- **Human validation of the judge (J7).** The owner chose to skip the labels, so judge scores support relative comparisons between configs only. No canary test (J6) either.
- **The dedicated latency pass** (PRD §10.1). It was not run. The latencies in `results/` come from eval runs, not from this pass.
- **Stretch items not built:** CH2/CH3 chunkers, `text-embedding-3-large`, the R3-x reranker and S-B server-side BM25 rows, generation and judge for R0 and R4, a 60-question golden set, ESLint + Prettier (full list in STATUS "Not done").
- **TypeScript migration** (out of scope).

Rules that hold today and must keep holding: one chunk list from `loadPaperChunks()` feeds every retriever, and RRF matches by `chunkId`; `searchText` carries the title-section prefix; paths come from `import.meta.url`; env and clients are lazy; constants live in `config.js`; thresholds are tuned on dev only, never on test.

---

## 14. Open design questions

| Question | Default | Decide by |
|---|---|---|
| Fixed 20-paper demo, or PDF upload in the UI? | Fixed corpus (upload is out of scope today) | Owner |
| Chunk size limits for papers | Start at 150 / 1,500 chars, re-tune from `ingest:stats` | Step 1 |
| `text-embedding-3-small` vs `-large` | `-small`; `-large` only as stretch row E1 | Before Step 2 |
| Public demo corpus (licensing) | Snippets with arXiv links, restricted to the CC BY / CC0 subset | Before deployment |

The full list, with alternatives, is in PRD §12.
