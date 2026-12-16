// Shared data shapes (JSDoc typedefs) for the whole pipeline. This file has no runtime code.
//
// Every Step 1 task codes against these shapes, so tasks built in parallel fit together. Change a shape
// here only in a serial step (never from a parallel task), and update every user of it.
//
// Use in another module:   /** @param {import("./types.js").PreparedChunk[]} chunks */
// (adjust the relative path, e.g. "../types.js" from a subfolder).
//
// Naming: in-code shapes use camelCase. The golden-set file and the HTTP API keep the snake_case field
// names the PRD specifies (paper_id, reference_answer, prompt_tokens, ...).

export {};

// ---------------------------------------------------------------------------------------------------------
// Corpus
// ---------------------------------------------------------------------------------------------------------

/**
 * One entry of data/papers.manifest.json (PRD §5.2, §7.2). arXiv metadata is CC0, so the manifest is committed.
 * @typedef {object} Paper
 * @property {string} id - arXiv id without version, e.g. "2005.11401".
 * @property {string} version - Pinned version, e.g. "v4". Downloads always use `<id><version>`.
 * @property {string} shortName - Short label, e.g. "RAG", "Self-RAG".
 * @property {string} title
 * @property {string} firstAuthor
 * @property {number} year
 * @property {string} license - e.g. "CC BY 4.0", "arXiv non-exclusive".
 * @property {string} absUrl - https://arxiv.org/abs/<id> (unversioned: what users click).
 * @property {string} pdfUrl - https://export.arxiv.org/pdf/<id><version> (pinned: what we download).
 * @property {string | null} sha256 - Hex digest of the PDF; null until the first verified download fills it.
 * @property {number | null} pages - Page count; null only for a reserve paper not yet downloaded.
 * @property {boolean} [reserve] - true for the 3 reserve papers, which are not indexed unless swapped in.
 */

/**
 * The id used everywhere a paper is referenced: arXiv id plus version, e.g. "2005.11401v4".
 * @typedef {string} PaperId
 */

/**
 * Text of one PDF page as extracted (before cleaning).
 * @typedef {object} PageText
 * @property {number} page - 1-based page number.
 * @property {string} text
 */

/**
 * A paper after cleaning (B1, PRD §7.5). `fullText` is normalised with normalizeText(), and every
 * character offset in chunks and golden evidence refers to this string.
 * @typedef {object} CleanedPaper
 * @property {PaperId} paperId
 * @property {string} fullText
 * @property {number[]} pageStarts - pageStarts[i] is the char offset where page i+1 starts in fullText (ascending).
 * @property {boolean} referencesFound - Whether a References/Bibliography heading was found and cut.
 * @property {Record<string, number>} removed - Counts of removed items by rule (stamps, page numbers, headers, ...).
 */

// ---------------------------------------------------------------------------------------------------------
// Chunks
// ---------------------------------------------------------------------------------------------------------

/**
 * What is stored in Qdrant for one paper chunk, and shown to the LLM and the user (PRD §5.2).
 * `text` has no title/section prefix; `searchText` (on PreparedChunk) does.
 * @typedef {object} ChunkPayload
 * @property {string} chunkId - UUID-formatted sha256(paperId + "|" + chunkerVersion + "|" + text). Also the Qdrant point id.
 * @property {PaperId} paperId - e.g. "2310.11511v1".
 * @property {string} arxivId - Without version, e.g. "2310.11511" (for the abs link).
 * @property {string} title - Paper title.
 * @property {number} year
 * @property {string} section - e.g. "3 Self-RAG › 3.1 Problem Formalization"; "" if none was detected.
 * @property {number} pageStart - 1-based.
 * @property {number} pageEnd - 1-based, >= pageStart.
 * @property {number} charStart - Offset into CleanedPaper.fullText (inclusive).
 * @property {number} charEnd - Offset into CleanedPaper.fullText (exclusive): fullText.slice(charStart, charEnd) === text.
 * @property {string} text
 * @property {string} chunkerVersion - e.g. "section_v1".
 */

/**
 * The single chunk list every retriever, the reranker and the eval read (PRD C8).
 * @typedef {object} PreparedChunk
 * @property {string} chunkId - Same as payload.chunkId.
 * @property {string} searchText - "<Title> — <Section>: <text>" (or "<Title>: <text>" without a section). Embedded and BM25-encoded.
 * @property {ChunkPayload} payload
 */

/**
 * LEGACY payload of the 4-bio .txt baseline (prepareChunks.js .txt mode, eval:bm25). Not used for papers.
 * @typedef {object} LegacyChunkPayload
 * @property {string} text
 * @property {string} filePath - Project-relative, e.g. "qdrant_demo/docs/altman.txt".
 * @property {number} paragraphIndex
 * @property {string | null} section
 * @property {string} title
 */

// ---------------------------------------------------------------------------------------------------------
// Retrieval
// ---------------------------------------------------------------------------------------------------------

/**
 * Named retrieval configurations (PRD §8.2). Step 1 built R0, R1m and R2; Step 2 adds R1q, R2n, R2-t, R3, R4.
 * @typedef {"R0" | "R1m" | "R2" | "R1q" | "R2n" | "R2-t" | "R3" | "R4"} RetrievalConfigId
 */

/**
 * One item of a ranked list, from any retriever or from fusion. Lists are sorted best-first.
 * Fusion (RRF) matches items across lists by chunkId.
 * @typedef {object} RankedResult
 * @property {string} chunkId
 * @property {ChunkPayload} payload
 * @property {number} score - The producer's own score: cosine (dense), BM25, RRF or reranker. Scales differ.
 * @property {"dense" | "bm25" | "sparse" | "rrf" | "rerank"} source
 * @property {number} [fusedScore] - Step 2, R3/R4: the RRF score before reranking.
 * @property {number} [rerankScore] - Step 2, R3/R4: the reranker's score (equals `score` when source is "rerank").
 */

// ---------------------------------------------------------------------------------------------------------
// Providers (PRD C5). Pipeline code imports these interfaces and the factories, never the SDKs.
// ---------------------------------------------------------------------------------------------------------

/**
 * Embedding provider. embed() is the ONLY way the code makes a paid call: it uses the cache, and appends
 * every API call to the spend ledger.
 * @typedef {object} EmbeddingProvider
 * @property {string} id - e.g. "openai".
 * @property {string} model - e.g. "text-embedding-3-small".
 * @property {number} dim - Vector size, e.g. 1536.
 * @property {number} maxInputTokens - Per single input.
 * @property {(texts: string[], opts: { caller: string }) => Promise<number[][]>} embed
 *   One vector per input, same order. `caller` (e.g. "index", "query", "eval") is written to the ledger.
 * @property {(texts: string[]) => CostEstimate} estimateCost
 *   Counts tokens of the texts (no cache lookup, no API call). Throws for a model without a price.
 * @property {(texts: string[]) => string[]} uncached
 *   The (normalised) texts not yet in the cache: what embed() would pay for. Index estimates cost on these.
 * @property {(text: string) => number} countTokens
 *   Token count of one text (special-token text such as <|endoftext|> is counted as plain text).
 */

/**
 * @typedef {object} CostEstimate
 * @property {number} tokens
 * @property {number} usd
 */

/**
 * One line of .cache/spend.jsonl: one embed() call. A call answered entirely from the cache still writes
 * a line with 0 inputs, 0 tokens and $0, so a re-run visibly costs $0.00.
 * @typedef {object} SpendEntry
 * @property {string} ts - ISO timestamp.
 * @property {string} caller - "index", "query", "eval", ...
 * @property {string} provider - "openai".
 * @property {string} model
 * @property {number} inputs - Number of texts in the request.
 * @property {number} tokens - Tokens billed (from the API's usage field when present, else our count).
 * @property {number} usd
 */

/**
 * @typedef {object} LLMMessage
 * @property {"user" | "assistant"} role
 * @property {string} content
 */

/**
 * @typedef {object} LLMRequest
 * @property {string} system - System prompt.
 * @property {LLMMessage[]} messages
 * @property {object} [format] - JSON schema for structured output (from zod via z.toJSONSchema()).
 * @property {Record<string, number>} [options] - Ollama options; defaults to LLM_OPTIONS (or JUDGE_OPTIONS for the judge).
 * @property {string} [model] - Defaults to the provider's model.
 * @property {string | number} [keepAlive] - Ollama keep_alive; 0 unloads the model after the call.
 */

/**
 * @typedef {object} LLMResult
 * @property {string} text - Raw model output.
 * @property {string} model - Model tag that answered.
 * @property {{ promptTokens: number, outputTokens: number }} usage
 * @property {{ totalMs: number, loadMs: number, prefillMs: number, genMs: number }} timings - Ollama ns durations converted to ms.
 */

/**
 * Local LLM provider (Ollama).
 * @typedef {object} LLMProvider
 * @property {string} id - e.g. "ollama".
 * @property {string} model - Default model tag.
 * @property {() => Promise<void>} health
 *   Resolves if the server is up and the model is pulled. Otherwise throws; when the server is down the
 *   message is exactly `Ollama not reachable at <host>`.
 * @property {(req: LLMRequest) => Promise<LLMResult>} generate
 */

/**
 * Cross-encoder reranker (Step 2, PRD D11): providers/rerank/. Local and free; the model loads once per
 * process, on first use (lazy singleton).
 * @typedef {object} RerankerProvider
 * @property {string} id - e.g. "Xenova/bge-reranker-base:q8".
 * @property {string} model - RERANKER_MODEL.
 * @property {string} dtype - RERANKER_DTYPE, e.g. "q8".
 * @property {() => Promise<void>} warmup - Loads the model now (models:download, eval phases).
 * @property {(query: string, passages: string[]) => Promise<number[]>} rerank
 *   One score per passage, in input order; higher is more relevant. The provider documents the scale
 *   (logit or sigmoid); RERANK_MIN_SCORE is tuned on that scale.
 */

/**
 * Multi-query rewriter (Step 2 SHOULD, R4): retrieval/rewrite.js, through an LLMProvider.
 * @typedef {object} QueryRewriter
 * @property {(question: string, n: number) => Promise<string[]>} rewrite
 *   Up to n rewrites, deduplicated, without the original question (the caller adds it first). Never throws
 *   for invalid model output: it returns [] and the caller retrieves with the original question alone.
 */

/**
 * A sparse vector for Qdrant (Step 2, PRD D10): retrieval/sparseEncoder.js.
 * @typedef {object} SparseVector
 * @property {number[]} indices - fnv1a32 term hashes: unique and ascending.
 * @property {number[]} values - Same length as indices; > 0. BM25-TF for documents, 1 per query term.
 */

// ---------------------------------------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------------------------------------

/**
 * The JSON the answer model must return (PRD §14.3). `answer` has [n] markers inline, or is exactly
 * REFUSAL_SENTENCE.
 * @typedef {object} AnswerJSON
 * @property {string} answer
 * @property {number[]} citations - The [n] numbers used, 1-based positions in the context.
 */

/**
 * A validated citation, as returned by `ask()` and `POST /api/ask`.
 * @typedef {object} Citation
 * @property {number} n - 1-based position in the context.
 * @property {string} chunkId
 * @property {PaperId} paperId
 * @property {string} title
 * @property {string} section
 * @property {number} pageStart
 * @property {number} pageEnd
 * @property {number} score - Retrieval score of that chunk.
 * @property {string} absUrl - https://arxiv.org/abs/<arxivId>, built from the validated paperId only.
 */

/**
 * Which rule made ask() refuse: the retriever thresholds left nothing, the top rerank score was below
 * RERANK_MIN_SCORE (R3, R4), or the answer model itself answered with REFUSAL_SENTENCE.
 * @typedef {"thresholds" | "rerank_min_score" | "llm"} RefusalRule
 */

/**
 * Per-query trace (PRD §10.3). Logged, returned by the API, and saved by the eval.
 * @typedef {object} Trace
 * @property {string} traceId
 * @property {RetrievalConfigId} config
 * @property {string} configHash
 * @property {{ embed: number, retrieve: number, rerank: number, rewrite: number, llm_prefill: number, llm_gen: number, total: number }} timings_ms
 * @property {{ prompt: number, output: number, embed_query: number }} tokens
 * @property {{ candidates: number, final: number, top_scores: number[], refused: boolean, llm_called: boolean, invalid_citations: number, refused_by: RefusalRule | null }} retrieval
 *   `refused_by`: which rule refused (null when the answer is not a refusal).
 * @property {{ chat: string, embed: string, rerank: string | null }} models
 */

/**
 * What pipeline.ask() returns.
 * @typedef {object} AnswerResult
 * @property {string} answer
 * @property {Citation[]} citations
 * @property {boolean} refused
 * @property {RankedResult[]} ranked - The full ranked list (EVAL_TOP_K long) for metrics; only the top FINAL_TOP_K went to the LLM.
 * @property {Trace} trace
 */

// ---------------------------------------------------------------------------------------------------------
// Evaluation (golden set: snake_case, as in the committed JSON file, PRD §8.1)
// ---------------------------------------------------------------------------------------------------------

/**
 * @typedef {object} GoldenEvidence
 * @property {PaperId} paper_id
 * @property {string} quote - Verbatim from the normalised paper text, 10-40 words.
 * @property {boolean} required
 */

/**
 * One question of data/eval/golden.v1.json.
 * @typedef {object} GoldenItem
 * @property {string} id - e.g. "q017".
 * @property {"dev" | "test"} split
 * @property {"factoid" | "definition" | "numeric" | "method" | "multihop" | "cross_paper" | "list" | "unanswerable"} type
 * @property {"easy" | "med" | "hard"} difficulty
 * @property {string} question
 * @property {boolean} answerable
 * @property {string} reference_answer - In the owner's own words.
 * @property {string[]} key_facts
 * @property {GoldenEvidence[]} evidence - Empty for unanswerable questions.
 * @property {string[]} absent_terms - Required for unanswerable questions: terms whose presence would make it answerable.
 * @property {string[]} tags
 * @property {"human" | "llm+human"} source
 * @property {boolean} reviewed - true only after the owner approved it.
 */

/**
 * A golden evidence quote located in its paper (resolveEvidence, PRD §14.1).
 * @typedef {object} ResolvedEvidence
 * @property {PaperId} paperId
 * @property {string} quote
 * @property {boolean} required
 * @property {number} charStart - Offset into CleanedPaper.fullText.
 * @property {number} charEnd
 */

// ---------------------------------------------------------------------------------------------------------
// HTTP API (Step 3, STEP3_PLAN "The API contract"): src/server/ implements it, public/ codes against it
// ---------------------------------------------------------------------------------------------------------

/**
 * POST /api/ask body. `question`: 1 to API_QUESTION_MAX_CHARS characters after trimming. `config`: a
 * RetrievalConfigId (default RETRIEVAL_CONFIG). Any other field is a 400.
 * @typedef {object} AskRequest
 * @property {string} question
 * @property {RetrievalConfigId} [config]
 */

/**
 * POST /api/ask 200 response. No chunk text: the page fetches a passage with GET /api/chunks/:id.
 * `timings` come from the trace: llm_ms = llm_prefill + llm_gen; total_ms = the whole ask() (model load included).
 * `usage` is the answer model's tokens (0 when the question was refused before the LLM).
 * @typedef {object} AskResponse
 * @property {string} answer - REFUSAL_SENTENCE exactly when refused.
 * @property {Citation[]} citations - Empty when refused.
 * @property {boolean} refused
 * @property {RefusalRule | null} refusedBy
 * @property {RetrievalConfigId} config
 * @property {string} configHash
 * @property {string} traceId
 * @property {{ embed_ms: number, retrieve_ms: number, rerank_ms: number, rewrite_ms: number, llm_ms: number, total_ms: number }} timings
 * @property {{ prompt_tokens: number, output_tokens: number }} usage
 */

/**
 * GET /api/chunks/:id 200 response: one chunk's payload from the default config's collection.
 * `absUrl` is built with arxivAbsUrl(paperId), never read from the payload.
 * @typedef {object} ChunkView
 * @property {string} chunkId
 * @property {PaperId} paperId
 * @property {string} arxivId
 * @property {string} title
 * @property {number} year
 * @property {string} section
 * @property {number} pageStart
 * @property {number} pageEnd
 * @property {string} text
 * @property {string} absUrl
 */

/**
 * GET /api/configs 200 response: the config picker's options.
 * @typedef {object} ConfigList
 * @property {RetrievalConfigId} default - RETRIEVAL_CONFIG.
 * @property {Array<{ id: RetrievalConfigId, description: string }>} configs
 */

/**
 * GET /healthz body (200 when every check is "ok" or "not_used", else 503 with the same body).
 * `reranker`: "not_used" when the default config has no reranker; "missing" when its model files are not on disk.
 * @typedef {object} HealthStatus
 * @property {"ok" | "down"} ollama
 * @property {"ok" | "down"} qdrant
 * @property {"ok" | "missing" | "not_used"} reranker
 * @property {string} model - CHAT_MODEL.
 * @property {string} collection - The default config's collection.
 * @property {RetrievalConfigId} config - RETRIEVAL_CONFIG.
 */

/**
 * @typedef {"BAD_REQUEST" | "PAYLOAD_TOO_LARGE" | "NOT_FOUND" | "OLLAMA_UNAVAILABLE" | "QDRANT_UNAVAILABLE" | "RERANKER_UNAVAILABLE" | "BUSY" | "INTERNAL"} ApiErrorCode
 * Status codes: BAD_REQUEST 400, NOT_FOUND 404, PAYLOAD_TOO_LARGE 413, INTERNAL 500, the rest 503.
 * BUSY: the request waited longer than LLM_TIMEOUT_MS behind other questions (one ask runs at a time).
 */

/**
 * Every API error body. `message` is safe to show: no keys, credentialed hosts or stack traces.
 * @typedef {object} ApiError
 * @property {{ code: ApiErrorCode, message: string }} error
 */
