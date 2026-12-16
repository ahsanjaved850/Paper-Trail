import {randomUUID} from "node:crypto";
import {
    ANSWER_PROMPT_VERSION,
    BM25_MIN_SCORE,
    BM25_TOP_K,
    CHAT_MODEL,
    CHUNKER,
    DENSE_SCORE_THRESHOLD,
    DENSE_TOP_K,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EVAL_TOP_K,
    FINAL_TOP_K,
    LLM_OPTIONS,
    LLM_THINK,
    REFUSAL_SENTENCE,
    RETRIEVAL_CONFIG,
    RRF_K,
} from "./config.js";
import {cacheKey} from "./cache.js";
import {buildContext} from "./buildContext.js";
import {resolveAnswer} from "./citations.js";
import {normalizeText} from "./ingest/normalizeText.js";
import {buildAnswerRequest} from "./prompts/answer.v1.js";
import {getEmbeddingProvider} from "./providers/embedding/index.js";
import {createLLMProvider} from "./providers/llm/index.js";
import {getPaperBM25Index, retrieveBM25} from "./retrieval/bm25Memory.js";
import {embedQuery, searchDense} from "./retrieval/dense.js";
import {rrf} from "./retrieval/rrf.js";
import {collectionSpec} from "./store/qdrantStore.js";

// One question end to end (SYSTEM_DESIGN §6), shared by `npm run ask`, the eval and (Step 3) the API.
//
//   ask():      health() → retrieve() → refuse without the LLM if nothing passed the thresholds
//               → buildContext(top FINAL_TOP_K) → generate() → resolveAnswer() → {answer, citations, refused, ranked, trace}
//   retrieve(): the retrieval half alone (no LLM, no health check), for the eval's retrieve phase.
//
// Ollama's health check runs first, so with Ollama down ask() fails with "Ollama not reachable at <host>"
// before any retrieval or paid embedding call.
//
// Step 1 configs (PRD §8.2): R0 dense only, R1m in-memory BM25 only, R2 dense + BM25 fused by RRF.
// Refusal is decided on the retrievers' own thresholds (cosine DENSE_SCORE_THRESHOLD, BM25_MIN_SCORE),
// never on RRF scores, which are rank-based (SYSTEM_DESIGN §6.2).

/** @typedef {import("./types.js").RetrievalConfigId} RetrievalConfigId */
/** @typedef {import("./types.js").RankedResult} RankedResult */
/** @typedef {import("./types.js").AnswerResult} AnswerResult */
/** @typedef {import("./types.js").Trace} Trace */
/** @typedef {import("./types.js").LLMProvider} LLMProvider */
/** @typedef {import("./types.js").EmbeddingProvider} EmbeddingProvider */
/** @typedef {import("./store/qdrantStore.js").QdrantLike} QdrantLike */
/** @typedef {import("./retrieval/bm25Memory.js").BM25Index} BM25Index */

/**
 * @typedef {object} RetrievalConfigDef
 * @property {RetrievalConfigId} id
 * @property {string} description
 * @property {ReadonlyArray<"dense" | "bm25">} retrievers
 * @property {"rrf" | null} fusion
 */

/** The configs this step implements. */
export const RETRIEVAL_CONFIGS = Object.freeze({
    R0: Object.freeze({id: "R0", description: "Dense only (Qdrant cosine)", retrievers: Object.freeze(["dense"]), fusion: null}),
    R1m: Object.freeze({id: "R1m", description: "In-memory BM25 only", retrievers: Object.freeze(["bm25"]), fusion: null}),
    R2: Object.freeze({id: "R2", description: "Dense + in-memory BM25, fused by RRF (app side)", retrievers: Object.freeze(["dense", "bm25"]), fusion: "rrf"}),
});

/**
 * Everything that decides what a config returns: hashed into configHash and recorded by the eval.
 * @typedef {object} ResolvedConfig
 * @property {RetrievalConfigId} id
 * @property {string} description
 * @property {Array<"dense" | "bm25">} retrievers
 * @property {"rrf" | null} fusion
 * @property {number} denseTopK
 * @property {number} denseScoreThreshold
 * @property {number} bm25TopK
 * @property {number} bm25MinScore
 * @property {number} rrfK
 * @property {number} finalTopK - Chunks sent to the LLM.
 * @property {number} evalTopK - Length of the ranked list returned for metrics.
 * @property {string} collection
 * @property {string} embedModel
 * @property {number} embedDim
 * @property {string} chunker
 * @property {string} chatModel
 * @property {Record<string, number>} llmOptions
 * @property {boolean} think
 * @property {string} answerPromptVersion
 */

/** Keys a caller may override on top of a named config (e.g. the eval's threshold tuning on dev). */
const OVERRIDABLE = Object.freeze([
    "denseTopK", "denseScoreThreshold", "bm25TopK", "bm25MinScore", "rrfK", "finalTopK", "evalTopK", "collection", "chatModel", "llmOptions",
]);

/**
 * Resolve a config id (or `{id, ...overrides}`) to the full set of values it runs with.
 * @param {RetrievalConfigId | string | ({ id: RetrievalConfigId | string } & Partial<ResolvedConfig>)} [config] - Default RETRIEVAL_CONFIG.
 * @returns {ResolvedConfig}
 * @throws {Error} For an unknown id or override key.
 */
export function resolveConfig(config = RETRIEVAL_CONFIG) {
    const {id, ...overrides} = typeof config === "string" ? {id: config} : (config ?? {id: RETRIEVAL_CONFIG});
    const def = Object.hasOwn(RETRIEVAL_CONFIGS, id) ? RETRIEVAL_CONFIGS[id] : undefined;
    if (!def) {
        throw new Error(`Unknown retrieval config "${id}". Available in this step: ${Object.keys(RETRIEVAL_CONFIGS).join(", ")}.`);
    }
    // A fully resolved config passed back in carries the derived keys too: accept them only if unchanged.
    const derived = {description: def.description, retrievers: [...def.retrievers], fusion: def.fusion, embedModel: EMBEDDING_MODEL, embedDim: EMBEDDING_DIM, chunker: CHUNKER, think: LLM_THINK, answerPromptVersion: ANSWER_PROMPT_VERSION};
    for (const [key, value] of Object.entries(overrides)) {
        if (OVERRIDABLE.includes(key)) continue;
        if (Object.hasOwn(derived, key) && JSON.stringify(derived[key]) === JSON.stringify(value)) continue;
        throw new Error(`resolveConfig: "${key}" cannot be overridden. Overridable: ${OVERRIDABLE.join(", ")}.`);
    }
    /** @type {ResolvedConfig} */
    const resolved = {
        id: def.id,
        ...derived,
        denseTopK: DENSE_TOP_K,
        denseScoreThreshold: DENSE_SCORE_THRESHOLD,
        bm25TopK: BM25_TOP_K,
        bm25MinScore: BM25_MIN_SCORE,
        rrfK: RRF_K,
        finalTopK: FINAL_TOP_K,
        evalTopK: EVAL_TOP_K,
        collection: collectionSpec().name,
        chatModel: CHAT_MODEL,
        llmOptions: {...LLM_OPTIONS},
    };
    for (const key of OVERRIDABLE) {
        // llmOptions merge into LLM_OPTIONS, so a partial override never drops num_ctx, seed or num_predict.
        if (overrides[key] !== undefined) resolved[key] = key === "llmOptions" ? {...LLM_OPTIONS, ...overrides[key]} : overrides[key];
    }
    if (resolved.finalTopK > resolved.evalTopK) {
        throw new Error(`resolveConfig: finalTopK (${resolved.finalTopK}) must not exceed evalTopK (${resolved.evalTopK}).`);
    }
    return resolved;
}

/**
 * Short, stable hash of a resolved config (first 12 hex chars of the sha256 of its canonical JSON):
 * the same values always give the same hash, whatever order the keys were written in.
 * @param {ResolvedConfig} resolved
 * @returns {string}
 */
export function configHash(resolved) {
    return cacheKey(resolved).slice(0, 12);
}

/**
 * Collaborators of retrieve() and ask(). All optional: the defaults are the real, lazily created
 * providers and clients. Tests inject fakes.
 * @typedef {object} PipelineDeps
 * @property {LLMProvider} [llm]
 * @property {EmbeddingProvider} [embedder]
 * @property {QdrantLike} [qdrant]
 * @property {BM25Index} [bm25Index] - Default: the paper index, built on first use.
 * @property {() => number} [now] - Millisecond clock (default performance.now).
 */

/**
 * @param {() => number} now
 * @param {number} start
 * @returns {number} Whole milliseconds since start.
 */
function since(now, start) {
    return Math.max(0, Math.round(now() - start));
}

/**
 * @param {unknown} question
 * @returns {string}
 */
function checkQuestion(question) {
    if (typeof question !== "string" || question.trim() === "") {
        throw new Error("ask: the question must be a non-empty string.");
    }
    return question.trim();
}

/**
 * @typedef {object} RetrieveResult
 * @property {ResolvedConfig} config
 * @property {string} configHash
 * @property {RankedResult[]} ranked - Fused (or single) list, at most evalTopK long, best first.
 * @property {{ dense: RankedResult[] | null, bm25: RankedResult[] | null }} lists - Each retriever's own list (null if unused).
 * @property {number} candidates - Distinct chunks that passed a retriever's threshold.
 * @property {{ embed: number, retrieve: number }} timings_ms
 * @property {{ embed_query: number }} tokens
 */

/**
 * The retrieval half of the pipeline: no health check and no LLM.
 * @param {string} question
 * @param {Parameters<typeof resolveConfig>[0]} [config]
 * @param {PipelineDeps} [deps]
 * @returns {Promise<RetrieveResult>}
 */
export async function retrieve(question, config, deps = {}) {
    const q = checkQuestion(question);
    const cfg = resolveConfig(config);
    const now = deps.now ?? (() => performance.now());
    const timings = {embed: 0, retrieve: 0};
    let embedQueryTokens = 0;
    /** @type {RankedResult[] | null} */
    let dense = null;
    /** @type {RankedResult[] | null} */
    let bm25 = null;

    if (cfg.retrievers.includes("dense")) {
        const embedder = deps.embedder ?? getEmbeddingProvider();
        let start = now();
        const vector = await embedQuery(q, {embedder});
        timings.embed = since(now, start);
        embedQueryTokens = typeof embedder.countTokens === "function" ? embedder.countTokens(normalizeText(q)) : 0;
        start = now();
        dense = await searchDense(vector, {client: deps.qdrant, collection: cfg.collection, topK: cfg.denseTopK, scoreThreshold: cfg.denseScoreThreshold});
        timings.retrieve += since(now, start);
    }
    if (cfg.retrievers.includes("bm25")) {
        // Build (or reuse) the index before the clock starts: the one-time PDF parse of the first query in
        // a process is start-up cost, not per-query retrieval latency. It still counts in timings_ms.total.
        const index = deps.bm25Index ?? await getPaperBM25Index();
        const start = now();
        bm25 = await retrieveBM25(q, {topK: cfg.bm25TopK, minScore: cfg.bm25MinScore, index});
        timings.retrieve += since(now, start);
    }

    const lists = [dense, bm25].filter(Boolean);
    const candidates = new Set(lists.flat().map((r) => r.chunkId)).size;
    const ranked = cfg.fusion === "rrf"
        ? rrf(lists, {k: cfg.rrfK, topN: cfg.evalTopK})
        : (lists[0] ?? []).slice(0, cfg.evalTopK);

    return {config: cfg, configHash: configHash(cfg), ranked, lists: {dense, bm25}, candidates, timings_ms: timings, tokens: {embed_query: embedQueryTokens}};
}

/**
 * Parse the answer model's JSON output.
 * @param {string} text
 * @returns {import("./types.js").AnswerJSON}
 */
function parseAnswerJSON(text) {
    try {
        return JSON.parse(text);
    } catch (err) {
        throw new Error(`ask: the answer model returned text that is not JSON: ${String(text).slice(0, 200)}`, {cause: err});
    }
}

/**
 * Answer one question with citations (SYSTEM_DESIGN §6).
 *
 * @param {string} question
 * @param {Parameters<typeof resolveConfig>[0]} [config] - A config id ("R0", "R1m", "R2"), or `{id, ...overrides}`. Default RETRIEVAL_CONFIG.
 * @param {PipelineDeps} [deps]
 * @returns {Promise<AnswerResult>}
 * @throws {Error} "Ollama not reachable at <host>" (before any retrieval) when Ollama is down; the
 *   provider's errors for a missing model, a timeout or invalid JSON after its retry.
 */
export async function ask(question, config, deps = {}) {
    const now = deps.now ?? (() => performance.now());
    const t0 = now();
    const q = checkQuestion(question);
    const cfg = resolveConfig(config);
    const llm = deps.llm ?? createLLMProvider({model: cfg.chatModel, options: cfg.llmOptions});

    // First, before any retrieval or paid call.
    await llm.health();

    const r = await retrieve(q, cfg, {...deps, now});
    const top = r.ranked.slice(0, cfg.finalTopK);

    /** @type {Trace} */
    const trace = {
        traceId: randomUUID(),
        config: cfg.id,
        configHash: r.configHash,
        timings_ms: {embed: r.timings_ms.embed, retrieve: r.timings_ms.retrieve, rerank: 0, rewrite: 0, llm_prefill: 0, llm_gen: 0, total: 0},
        tokens: {prompt: 0, output: 0, embed_query: r.tokens.embed_query},
        retrieval: {candidates: r.candidates, final: top.length, top_scores: top.map((c) => c.score), refused: false, llm_called: false, invalid_citations: 0},
        models: {chat: cfg.chatModel, embed: cfg.retrievers.includes("dense") ? cfg.embedModel : "", rerank: null},
    };

    /** @type {Omit<AnswerResult, "trace" | "ranked">} */
    let outcome;
    if (top.length === 0) {
        // Nothing passed the retrievers' thresholds: refuse without calling the LLM.
        outcome = {answer: REFUSAL_SENTENCE, citations: [], refused: true};
    } else {
        const res = await llm.generate(buildAnswerRequest(q, buildContext(top)));
        const resolved = resolveAnswer(parseAnswerJSON(res.text), top);
        outcome = {answer: resolved.answer, citations: resolved.citations, refused: resolved.refused};
        trace.retrieval.llm_called = true;
        trace.retrieval.invalid_citations = resolved.invalidCitations;
        trace.timings_ms.llm_prefill = Math.round(res.timings?.prefillMs ?? 0);
        trace.timings_ms.llm_gen = Math.round(res.timings?.genMs ?? 0);
        trace.tokens.prompt = res.usage?.promptTokens ?? 0;
        trace.tokens.output = res.usage?.outputTokens ?? 0;
        trace.models.chat = res.model || cfg.chatModel;
    }
    trace.retrieval.refused = outcome.refused;
    trace.timings_ms.total = since(now, t0);
    return {...outcome, ranked: r.ranked, trace};
}
