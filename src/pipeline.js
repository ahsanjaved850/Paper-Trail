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
    HYBRID_COLLECTION,
    LLM_OPTIONS,
    LLM_THINK,
    MULTI_QUERY_N,
    REFUSAL_SENTENCE,
    RERANKER_DTYPE,
    RERANKER_MODEL,
    RERANK_MIN_SCORE,
    RERANK_TOP_N,
    RETRIEVAL_CONFIG,
    REWRITE_PROMPT_VERSION,
    RRF_K,
    SPARSE_ENCODER_VERSION,
} from "./config.js";
import {cacheKey, canonicalJson} from "./cache.js";
import {buildContext} from "./buildContext.js";
import {resolveAnswer} from "./citations.js";
import {normalizeText} from "./ingest/normalizeText.js";
import {paperSearchText} from "./prepareChunks.js";
import {buildAnswerRequest} from "./prompts/answer.v1.js";
import {getEmbeddingProvider} from "./providers/embedding/index.js";
import {createLLMProvider} from "./providers/llm/index.js";
import {getReranker} from "./providers/rerank/index.js";
import {getPaperBM25Index, retrieveBM25} from "./retrieval/bm25Memory.js";
import {embedQuery, searchDense} from "./retrieval/dense.js";
import {searchHybrid} from "./retrieval/hybrid.js";
import {createQueryRewriter} from "./retrieval/rewrite.js";
import {rrf} from "./retrieval/rrf.js";
import {searchSparse} from "./retrieval/sparse.js";
import {encodeQuery} from "./retrieval/sparseEncoder.js";
import {collectionSpec} from "./store/qdrantStore.js";

// One question end to end (SYSTEM_DESIGN §6), shared by `npm run ask`, the eval and (Step 3) the API.
//
//   ask():      health() → retrieve() (or a stored retrieve() result) → refuse without the LLM when a
//               refusal rule fires (retrievalRefusal) → buildContext(top FINAL_TOP_K) → generate()
//               → resolveAnswer() → {answer, citations, refused, ranked, trace}
//   retrieve(): the retrieval half alone (no LLM, no health check), for the eval's retrieve phase.
//
// Ollama's health check runs first, so with Ollama down ask() fails with "Ollama not reachable at <host>"
// before any retrieval or paid embedding call.
//
// Configs (PRD §8.2):
//   Step 1  R0 dense only · R1m in-memory BM25 only · R2 dense + in-memory BM25 fused by RRF (app side).
//   Step 2  (all on HYBRID_COLLECTION, which holds a `dense` and a `sparse` vector per chunk)
//           R1q Qdrant sparse only · R2n native hybrid (one query, two prefetches, server RRF with k = rrfK)
//           · R2-t R2n with both thresholds off · R3 R2n then the cross-encoder on the top rerankTopN,
//           re-sorted by rerank score · R4 R3 over the question plus multiQueryN rewrites (one R2n query each,
//           fused by app-side RRF before reranking).
//
// Refusal before the LLM (retrievalRefusal):
//   "thresholds"        nothing passed the retrievers' own thresholds (cosine DENSE_SCORE_THRESHOLD, BM25
//                       BM25_MIN_SCORE), so the ranked list is empty. Never decided on RRF scores, which are
//                       rank-based (SYSTEM_DESIGN §6.2).
//   "rerank_min_score"  R3/R4 only: the top rerank score is below rerankMinScore (null = rule off; Wave C tunes
//                       it on dev). Rerank scores are raw logits (RERANK_SCORE_SCALE), always scored against
//                       the ORIGINAL question, also in R4. The ranked list stays complete for the metrics.
//
// Replay (the eval's generate phase): ask(question, {config, retrieved}) takes a stored retrieve() result,
// checks its configHash and makes no embedding, Qdrant, BM25, rewrite or rerank call.

/** @typedef {import("./types.js").RetrievalConfigId} RetrievalConfigId */
/** @typedef {import("./types.js").RankedResult} RankedResult */
/** @typedef {import("./types.js").AnswerResult} AnswerResult */
/** @typedef {import("./types.js").Trace} Trace */
/** @typedef {import("./types.js").LLMProvider} LLMProvider */
/** @typedef {import("./types.js").EmbeddingProvider} EmbeddingProvider */
/** @typedef {import("./types.js").RerankerProvider} RerankerProvider */
/** @typedef {import("./types.js").QueryRewriter} QueryRewriter */
/** @typedef {import("./store/qdrantStore.js").QdrantLike} QdrantLike */
/** @typedef {import("./retrieval/bm25Memory.js").BM25Index} BM25Index */
/** @typedef {import("./retrieval/rewrite.js").RewriteDetails} RewriteDetails */

/** @typedef {"dense" | "bm25" | "sparse"} RetrieverId */
/** @typedef {"rrf" | "qdrant_rrf" | null} FusionId - "rrf": app-side (R2); "qdrant_rrf": in the Qdrant query (R2n and up). */
/** @typedef {"thresholds" | "rerank_min_score"} RetrievalRefusalRule */

/**
 * @typedef {object} RetrievalConfigDef
 * @property {RetrievalConfigId} id
 * @property {string} description
 * @property {ReadonlyArray<RetrieverId>} retrievers
 * @property {FusionId} fusion
 * @property {boolean} [rerank] - Step 2 configs only (its presence marks one): rerank the fused list.
 * @property {boolean} [multiQuery] - R4: retrieve on the question plus rewrites.
 * @property {Readonly<Record<string, number | null>>} [defaults] - Config-specific defaults (R2-t: thresholds off).
 */

/** The configs the pipeline implements: Step 1 (R0, R1m, R2), then Step 2. */
export const RETRIEVAL_CONFIGS = /** @type {Readonly<Record<RetrievalConfigId, Readonly<RetrievalConfigDef>>>} */ (Object.freeze({
    R0: Object.freeze({id: "R0", description: "Dense only (Qdrant cosine)", retrievers: Object.freeze(["dense"]), fusion: null}),
    R1m: Object.freeze({id: "R1m", description: "In-memory BM25 only", retrievers: Object.freeze(["bm25"]), fusion: null}),
    R2: Object.freeze({id: "R2", description: "Dense + in-memory BM25, fused by RRF (app side)", retrievers: Object.freeze(["dense", "bm25"]), fusion: "rrf"}),
    R1q: Object.freeze({id: "R1q", description: "Qdrant sparse only (BM25-TF vectors, server-side IDF)", retrievers: Object.freeze(["sparse"]), fusion: null, rerank: false}),
    R2n: Object.freeze({id: "R2n", description: "Dense + Qdrant sparse, fused by RRF in one Qdrant query (native hybrid)", retrievers: Object.freeze(["dense", "sparse"]), fusion: "qdrant_rrf", rerank: false}),
    "R2-t": Object.freeze({id: "R2-t", description: "R2n with both score thresholds off", retrievers: Object.freeze(["dense", "sparse"]), fusion: "qdrant_rrf", rerank: false, defaults: Object.freeze({denseScoreThreshold: null, bm25MinScore: null})}),
    R3: Object.freeze({id: "R3", description: "R2n, then the cross-encoder reranker on the top rerankTopN, re-sorted by rerank score", retrievers: Object.freeze(["dense", "sparse"]), fusion: "qdrant_rrf", rerank: true}),
    R4: Object.freeze({id: "R4", description: "R3 over the question plus multiQueryN rewrites, fused by RRF before reranking", retrievers: Object.freeze(["dense", "sparse"]), fusion: "qdrant_rrf", rerank: true, multiQuery: true}),
}));

/**
 * Everything that decides what a config returns: hashed into configHash and recorded by the eval.
 * The Step 2 keys exist only on the configs they apply to, so R0, R1m and R2 resolve (and hash) exactly as
 * in Step 1.
 * @typedef {object} ResolvedConfig
 * @property {RetrievalConfigId} id
 * @property {string} description
 * @property {Array<RetrieverId>} retrievers
 * @property {FusionId} fusion
 * @property {number} denseTopK
 * @property {number | null} denseScoreThreshold - Cosine; null = no threshold (R2-t).
 * @property {number} bm25TopK - Also the sparse prefetch limit (R1q and up).
 * @property {number | null} bm25MinScore - BM25 scale, in memory (R1m/R2) or in Qdrant (R1q and up); null = no threshold (R2-t).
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
 * @property {string} [sparseEncoder] - Configs with a sparse retriever: SPARSE_ENCODER_VERSION.
 * @property {{ model: string, dtype: string } | null} [reranker] - Step 2 configs: the cross-encoder (R3, R4) or null.
 * @property {number | null} [rerankTopN] - Step 2 configs: fused results reranked (R3, R4), else null.
 * @property {number | null} [rerankMinScore] - Step 2 configs: refusal threshold on the top rerank logit; null = off.
 * @property {number} [multiQueryN] - R4: rewrites asked for.
 * @property {string} [rewritePromptVersion] - R4: REWRITE_PROMPT_VERSION.
 */

/** Keys a caller may override on top of any named config (e.g. the eval's threshold tuning on dev). */
const OVERRIDABLE = Object.freeze([
    "denseTopK", "denseScoreThreshold", "bm25TopK", "bm25MinScore", "rrfK", "finalTopK", "evalTopK", "collection", "chatModel", "llmOptions",
]);
/** Overridable only on configs with a reranker (R3, R4). */
const RERANK_OVERRIDABLE = Object.freeze(["rerankTopN", "rerankMinScore"]);
/** Overridable only on multi-query configs (R4). */
const MULTI_QUERY_OVERRIDABLE = Object.freeze(["multiQueryN"]);

/**
 * @param {unknown} value
 * @returns {boolean}
 */
function isNullableNumber(value) {
    return value === null || (typeof value === "number" && Number.isFinite(value));
}

/**
 * Deep equality that ignores object key order (canonicalJson), so a resolved config whose nested objects
 * were re-serialised with sorted keys (e.g. `reranker: {dtype, model}`) still counts as unchanged.
 * @param {unknown} a
 * @param {unknown} b
 * @returns {boolean}
 */
function sameValue(a, b) {
    try {
        return canonicalJson(a) === canonicalJson(b);
    } catch {
        return false; // undefined, NaN, functions...: never equal to a fixed config value
    }
}

/**
 * Resolve a config id (or `{id, ...overrides}`) to the full set of values it runs with.
 * @param {RetrievalConfigId | string | ({ id: RetrievalConfigId | string } & Partial<ResolvedConfig>)} [config] - Default RETRIEVAL_CONFIG.
 * @returns {ResolvedConfig}
 * @throws {Error} For an unknown id, an unknown override key, a key that does not apply to the config, or an
 *   inconsistent value.
 */
export function resolveConfig(config = RETRIEVAL_CONFIG) {
    const {id, ...overrides} = typeof config === "string" ? {id: config} : (config ?? {id: RETRIEVAL_CONFIG});
    /** @type {RetrievalConfigDef | undefined} */
    const def = Object.hasOwn(RETRIEVAL_CONFIGS, id) ? RETRIEVAL_CONFIGS[id] : undefined;
    if (!def) {
        throw new Error(`Unknown retrieval config "${id}". Available in this step: ${Object.keys(RETRIEVAL_CONFIGS).join(", ")}.`);
    }
    const step2 = def.rerank !== undefined;
    const usesSparse = def.retrievers.includes("sparse");
    // Values a caller cannot change. A fully resolved config passed back in carries them too: accepted only if unchanged.
    /** @type {Record<string, unknown>} */
    const derived = {description: def.description, retrievers: [...def.retrievers], fusion: def.fusion, embedModel: EMBEDDING_MODEL, embedDim: EMBEDDING_DIM, chunker: CHUNKER, think: LLM_THINK, answerPromptVersion: ANSWER_PROMPT_VERSION};
    if (usesSparse) derived.sparseEncoder = SPARSE_ENCODER_VERSION;
    if (step2) derived.reranker = def.rerank ? {model: RERANKER_MODEL, dtype: RERANKER_DTYPE} : null;
    if (def.multiQuery) derived.rewritePromptVersion = REWRITE_PROMPT_VERSION;
    /** Step 2 keys a config has but whose value is fixed (null) because it does not rerank. */
    /** @type {Record<string, unknown>} */
    const fixedStep2 = step2 && !def.rerank ? {rerankTopN: null, rerankMinScore: null} : {};

    const allowed = [...OVERRIDABLE, ...(def.rerank ? RERANK_OVERRIDABLE : []), ...(def.multiQuery ? MULTI_QUERY_OVERRIDABLE : [])];
    for (const [key, value] of Object.entries(overrides)) {
        if (allowed.includes(key)) continue;
        const fixed = Object.hasOwn(derived, key) ? derived[key] : Object.hasOwn(fixedStep2, key) ? fixedStep2[key] : undefined;
        if ((Object.hasOwn(derived, key) || Object.hasOwn(fixedStep2, key)) && sameValue(fixed, value)) continue;
        if (RERANK_OVERRIDABLE.includes(key)) throw new Error(`resolveConfig: "${key}" only applies to configs with a reranker (R3, R4), not ${def.id}.`);
        if (MULTI_QUERY_OVERRIDABLE.includes(key)) throw new Error(`resolveConfig: "${key}" only applies to the multi-query config (R4), not ${def.id}.`);
        throw new Error(`resolveConfig: "${key}" cannot be overridden. Overridable: ${allowed.join(", ")}.`);
    }
    /** @type {ResolvedConfig} */
    const resolved = /** @type {any} */ ({
        id: def.id,
        ...derived,
        denseTopK: DENSE_TOP_K,
        denseScoreThreshold: DENSE_SCORE_THRESHOLD,
        bm25TopK: BM25_TOP_K,
        bm25MinScore: BM25_MIN_SCORE,
        rrfK: RRF_K,
        finalTopK: FINAL_TOP_K,
        evalTopK: EVAL_TOP_K,
        collection: usesSparse ? HYBRID_COLLECTION : collectionSpec().name,
        chatModel: CHAT_MODEL,
        llmOptions: {...LLM_OPTIONS},
        ...fixedStep2,
        ...(def.rerank ? {rerankTopN: RERANK_TOP_N, rerankMinScore: RERANK_MIN_SCORE} : {}),
        ...(def.multiQuery ? {multiQueryN: MULTI_QUERY_N} : {}),
        ...(def.defaults ?? {}),
    });
    for (const key of allowed) {
        // llmOptions merge into LLM_OPTIONS, so a partial override never drops num_ctx, seed or num_predict.
        if (overrides[key] !== undefined) resolved[key] = key === "llmOptions" ? {...LLM_OPTIONS, ...overrides[key]} : overrides[key];
    }
    if (resolved.finalTopK > resolved.evalTopK) {
        throw new Error(`resolveConfig: finalTopK (${resolved.finalTopK}) must not exceed evalTopK (${resolved.evalTopK}).`);
    }
    if (step2) {
        for (const key of ["denseScoreThreshold", "bm25MinScore"]) {
            if (!isNullableNumber(resolved[key])) throw new Error(`resolveConfig: ${key} must be a number or null (no threshold), got ${resolved[key]}.`);
        }
    }
    if (def.rerank) {
        const n = resolved.rerankTopN;
        if (!Number.isInteger(n) || n < resolved.finalTopK || n > resolved.evalTopK) {
            // Below finalTopK the LLM would get chunks the reranker never saw; above evalTopK there is nothing to rerank.
            throw new Error(`resolveConfig: rerankTopN must be an integer from finalTopK (${resolved.finalTopK}) to evalTopK (${resolved.evalTopK}), got ${n}.`);
        }
        if (!isNullableNumber(resolved.rerankMinScore)) throw new Error(`resolveConfig: rerankMinScore must be a number (a rerank logit) or null, got ${resolved.rerankMinScore}.`);
    }
    if (def.multiQuery && (!Number.isInteger(resolved.multiQueryN) || resolved.multiQueryN < 0)) {
        throw new Error(`resolveConfig: multiQueryN must be a non-negative integer, got ${resolved.multiQueryN}.`);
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
 * @property {RerankerProvider} [reranker] - R3/R4. Default getReranker() (local model, loaded once per process).
 *   Its model and dtype must match the config's `reranker`.
 * @property {QueryRewriter & { rewriteDetailed?: (question: string, n?: number) => Promise<RewriteDetails>, promptVersion?: string }} [rewriter]
 *   R4. Default createQueryRewriter() on `llm` (or a provider for the config's chatModel and llmOptions).
 * @property {() => number} [now] - Millisecond clock (default performance.now).
 */

/**
 * The text the reranker scores for a result: the same "<Title> — <Section>: <text>" form that is embedded and
 * BM25-encoded (paperSearchText), rebuilt from the payload, so all three see the same words.
 * @param {RankedResult["payload"]} payload
 * @returns {string}
 */
export function rerankPassage(payload) {
    return paperSearchText(payload?.title ?? "", payload?.section ?? "", payload?.text ?? "");
}

/**
 * The refusal rule a ranked list triggers, if any (see the header). Pure: the eval calls it on stored lists.
 * @param {ResolvedConfig} cfg
 * @param {ReadonlyArray<RankedResult>} ranked - Best first (for R3/R4, sorted by rerank score).
 * @returns {RetrievalRefusalRule | null} null when the LLM should be called.
 */
export function retrievalRefusal(cfg, ranked) {
    if (!ranked || ranked.length === 0) return "thresholds";
    if (cfg.reranker && typeof cfg.rerankMinScore === "number") {
        const top = ranked[0]?.rerankScore;
        if (typeof top === "number" && top < cfg.rerankMinScore) return "rerank_min_score";
    }
    return null;
}

/** "<model>:<dtype>" of the config's reranker (the RerankerProvider id format), or null. */
function rerankerLabel(cfg) {
    return cfg.reranker ? `${cfg.reranker.model}:${cfg.reranker.dtype}` : null;
}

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
 * @typedef {object} RetrieveLists
 * @property {RankedResult[] | null} dense - R0, R2: the dense list.
 * @property {RankedResult[] | null} bm25 - R1m, R2: the in-memory BM25 list.
 * @property {RankedResult[] | null} sparse - R1q: the Qdrant sparse list.
 * @property {RankedResult[] | null} fused - R2n/R2-t/R3/R4: the fused list before reranking (server RRF; for R4 the
 *   app-side RRF over all queries), at most evalTopK long. Qdrant fuses on the server, so there are no
 *   per-retriever lists for these configs.
 */

/**
 * What the R4 rewrite step did (RewriteDetails without the queries, which are in `queries`).
 * @typedef {object} RewriteInfo
 * @property {string | null} warning
 * @property {RewriteDetails["dropped"] | null} dropped
 * @property {boolean} llmCalled
 * @property {string | null} model
 * @property {string | null} promptVersion
 * @property {RewriteDetails["usage"]} usage
 */

/**
 * @typedef {object} RetrieveResult
 * @property {ResolvedConfig} config
 * @property {string} configHash
 * @property {RankedResult[]} ranked - Final list, at most evalTopK long, best first. R3/R4: sorted by rerank score
 *   (`score` = `rerankScore`, plus `fusedScore`), complete even when a refusal rule fires.
 * @property {RetrieveLists} lists
 * @property {number} candidates - Distinct chunks that passed a retriever's threshold (over all queries for R4).
 * @property {{ embed: number, retrieve: number, rerank: number, rewrite: number }} timings_ms - Separate, whole ms:
 *   `retrieve` is the search alone; R4's `embed` is one batched call for all queries.
 * @property {{ embed_query: number }} tokens - Query-embedding tokens (summed over all queries for R4).
 * @property {string[]} queries - What was searched: [question], or for R4 the question first, then the rewrites.
 * @property {RewriteInfo | null} rewrite - R4 only.
 * @property {RetrievalRefusalRule | null} refusedBy - retrievalRefusal(config, ranked).
 */

/** @returns {RetrieveLists} */
function emptyLists() {
    return {dense: null, bm25: null, sparse: null, fused: null};
}

/**
 * The retrieval half of the pipeline: no health check and no answer LLM (R4 does call the LLM for rewrites).
 * @param {string} question
 * @param {Parameters<typeof resolveConfig>[0]} [config]
 * @param {PipelineDeps} [deps]
 * @returns {Promise<RetrieveResult>}
 */
export async function retrieve(question, config, deps = {}) {
    const q = checkQuestion(question);
    const cfg = resolveConfig(config);
    if (cfg.retrievers.includes("sparse")) return retrieveStep2(q, cfg, deps);

    // Step 1 configs (R0, R1m, R2): unchanged.
    const now = deps.now ?? (() => performance.now());
    const timings = {embed: 0, retrieve: 0, rerank: 0, rewrite: 0};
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

    return {
        config: cfg, configHash: configHash(cfg), ranked, lists: {...emptyLists(), dense, bm25}, candidates, timings_ms: timings,
        tokens: {embed_query: embedQueryTokens}, queries: [q], rewrite: null, refusedBy: retrievalRefusal(cfg, ranked),
    };
}

/**
 * R4's rewrite step, timed here (rewriteDetailed's own timings cover only its last attempt).
 * @param {string} q
 * @param {ResolvedConfig} cfg
 * @param {PipelineDeps} deps
 * @param {() => number} now
 * @returns {Promise<{ queries: string[], rewrite: RewriteInfo, ms: number }>}
 */
async function rewriteQueries(q, cfg, deps, now) {
    const rewriter = deps.rewriter ?? createQueryRewriter({llm: deps.llm ?? createLLMProvider({model: cfg.chatModel, options: cfg.llmOptions})});
    if (typeof rewriter.promptVersion === "string" && rewriter.promptVersion !== cfg.rewritePromptVersion) {
        throw new Error(`retrieve: the rewriter uses prompt ${rewriter.promptVersion}, but config ${cfg.id} expects ${cfg.rewritePromptVersion}.`);
    }
    const start = now();
    /** @type {RewriteDetails | null} */
    let details = null;
    /** @type {string[]} */
    let rewrites;
    if (typeof rewriter.rewriteDetailed === "function") {
        details = await rewriter.rewriteDetailed(q, cfg.multiQueryN);
        rewrites = details.queries;
    } else {
        rewrites = await rewriter.rewrite(q, cfg.multiQueryN);
    }
    const ms = since(now, start);
    // The rewriter already drops blanks, duplicates and copies of the question; enforce the contract anyway.
    const seen = new Set([q]);
    const kept = [];
    for (const r of Array.isArray(rewrites) ? rewrites : []) {
        const text = typeof r === "string" ? r.trim() : "";
        if (text === "" || seen.has(text) || kept.length >= cfg.multiQueryN) continue;
        seen.add(text);
        kept.push(text);
    }
    return {
        queries: [q, ...kept],
        rewrite: {
            warning: details?.warning ?? null,
            dropped: details?.dropped ?? null,
            llmCalled: details ? details.llmCalled : cfg.multiQueryN > 0,
            model: details?.model ?? null,
            promptVersion: details?.promptVersion ?? cfg.rewritePromptVersion,
            usage: details?.usage ?? null,
        },
        ms,
    };
}

/**
 * Rerank the head of a fused list against the question and re-sort it by rerank score (ties keep fused order).
 * Results past rerankTopN keep their fused order and score, with source "rrf" and no rerankScore.
 * @param {string} q - The ORIGINAL question (also for R4).
 * @param {RankedResult[]} fused
 * @param {ResolvedConfig} cfg
 * @param {PipelineDeps} deps
 * @param {() => number} now
 * @returns {Promise<{ ranked: RankedResult[], ms: number }>}
 */
async function rerankFused(q, fused, cfg, deps, now) {
    const head = fused.slice(0, cfg.rerankTopN);
    const tail = fused.slice(cfg.rerankTopN, cfg.evalTopK).map((r) => ({...r, fusedScore: r.score}));
    if (head.length === 0) return {ranked: tail, ms: 0};
    const reranker = deps.reranker ?? getReranker();
    for (const key of /** @type {const} */ (["model", "dtype"])) {
        if (typeof reranker[key] === "string" && reranker[key] !== cfg.reranker[key]) {
            throw new Error(`retrieve: the reranker's ${key} is ${reranker[key]}, but config ${cfg.id} expects ${cfg.reranker[key]}.`);
        }
    }
    // Load the model before the clock starts: the one-time load is start-up cost, like the BM25 index.
    if (typeof reranker.warmup === "function") await reranker.warmup();
    const start = now();
    const scores = await reranker.rerank(q, head.map((r) => rerankPassage(r.payload)));
    const ms = since(now, start);
    if (!Array.isArray(scores) || scores.length !== head.length || scores.some((s) => typeof s !== "number" || !Number.isFinite(s))) {
        throw new Error(`retrieve: the reranker returned ${Array.isArray(scores) ? scores.length : typeof scores} scores for ${head.length} passages (expected one finite number each).`);
    }
    const reranked = head
        .map((r, i) => ({chunkId: r.chunkId, payload: r.payload, score: scores[i], source: /** @type {const} */ ("rerank"), fusedScore: r.score, rerankScore: scores[i]}))
        .sort((a, b) => b.rerankScore - a.rerankScore); // Array#sort is stable: ties keep fused order
    return {ranked: [...reranked, ...tail], ms};
}

/**
 * Step 2 retrieval on HYBRID_COLLECTION: R1q, R2n, R2-t, R3, R4.
 * @param {string} q - Already checked.
 * @param {ResolvedConfig} cfg
 * @param {PipelineDeps} deps
 * @returns {Promise<RetrieveResult>}
 */
async function retrieveStep2(q, cfg, deps) {
    const now = deps.now ?? (() => performance.now());
    const timings = {embed: 0, retrieve: 0, rerank: 0, rewrite: 0};
    const lists = emptyLists();
    /** @type {string[]} */
    let queries = [q];
    /** @type {RewriteInfo | null} */
    let rewrite = null;

    if (cfg.multiQueryN !== undefined) {
        const r = await rewriteQueries(q, cfg, deps, now);
        queries = r.queries;
        rewrite = r.rewrite;
        timings.rewrite = r.ms;
    }

    /** @type {number[][]} */
    let vectors = [];
    let embedQueryTokens = 0;
    if (cfg.retrievers.includes("dense")) {
        const embedder = deps.embedder ?? getEmbeddingProvider();
        const start = now();
        vectors = await embedder.embed(queries, {caller: "query"}); // one cached, ledgered call for all queries
        timings.embed = since(now, start);
        if (!Array.isArray(vectors) || vectors.length !== queries.length) {
            throw new Error(`retrieve: the embedder returned ${Array.isArray(vectors) ? vectors.length : typeof vectors} vectors for ${queries.length} queries.`);
        }
        if (typeof embedder.countTokens === "function") {
            embedQueryTokens = queries.reduce((sum, text) => sum + embedder.countTokens(normalizeText(text)), 0);
        }
    }
    const sparseVectors = queries.map((text) => encodeQuery(text));

    /** @type {RankedResult[]} */
    let fused;
    let candidates;
    const start = now();
    if (!cfg.retrievers.includes("dense")) {
        // R1q: sparse only. An all-stop-word question encodes to an empty vector: no request, no results.
        lists.sparse = await searchSparse(sparseVectors[0], {client: deps.qdrant, collection: cfg.collection, topK: cfg.bm25TopK, scoreThreshold: cfg.bm25MinScore});
        fused = lists.sparse;
        candidates = lists.sparse.length;
    } else {
        // One native hybrid query per query text. The limit covers the union of both prefetches, so the
        // points returned are every candidate (exact count); ranking does not depend on it.
        const limit = Math.max(cfg.evalTopK, cfg.denseTopK + cfg.bm25TopK);
        const perQuery = await Promise.all(queries.map((_, i) => searchHybrid(vectors[i], sparseVectors[i], {
            client: deps.qdrant,
            collection: cfg.collection,
            denseTopK: cfg.denseTopK,
            denseScoreThreshold: cfg.denseScoreThreshold,
            sparseTopK: cfg.bm25TopK,
            sparseScoreThreshold: cfg.bm25MinScore,
            rrfK: cfg.rrfK,
            limit,
        })));
        candidates = new Set(perQuery.flat().map((r) => r.chunkId)).size;
        fused = perQuery.length === 1
            ? perQuery[0]
            : rrf(perQuery, {k: cfg.rrfK, topN: candidates}); // R4: app-side RRF over the queries' fused lists
        lists.fused = fused.slice(0, cfg.evalTopK);
    }
    timings.retrieve = since(now, start);

    let ranked;
    if (cfg.reranker) {
        const r = await rerankFused(q, fused, cfg, deps, now);
        ranked = r.ranked;
        timings.rerank = r.ms;
    } else {
        ranked = fused.slice(0, cfg.evalTopK);
    }

    return {
        config: cfg, configHash: configHash(cfg), ranked, lists, candidates, timings_ms: timings,
        tokens: {embed_query: embedQueryTokens}, queries, rewrite, refusedBy: retrievalRefusal(cfg, ranked),
    };
}

/**
 * @param {unknown} value
 * @returns {number} A finite number, else 0.
 */
function finiteOr0(value) {
    return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

/**
 * Accept a stored retrieve() result for replay: check its configHash and rebuild a RetrieveResult from it.
 * Makes no call of any kind.
 * @param {any} retrieved
 * @param {ResolvedConfig} cfg
 * @param {string} q
 * @returns {RetrieveResult}
 */
function fromRetrieved(retrieved, cfg, q) {
    if (!retrieved || typeof retrieved !== "object" || !Array.isArray(retrieved.ranked)) {
        throw new Error("ask: `retrieved` must be a retrieve() result with a `ranked` array.");
    }
    const expected = configHash(cfg);
    if (retrieved.configHash !== expected) {
        throw new Error(`ask: the retrieved result has configHash ${retrieved.configHash}, but config ${cfg.id} resolves to ${expected}. Re-run retrieval for this config.`);
    }
    /** @type {RankedResult[]} */
    const ranked = retrieved.ranked;
    const t = retrieved.timings_ms ?? {};
    return {
        config: cfg,
        configHash: expected,
        ranked,
        lists: {...emptyLists(), ...(retrieved.lists ?? {})},
        candidates: Number.isFinite(retrieved.candidates) ? retrieved.candidates : new Set(ranked.map((r) => r.chunkId)).size,
        timings_ms: {embed: finiteOr0(t.embed), retrieve: finiteOr0(t.retrieve), rerank: finiteOr0(t.rerank), rewrite: finiteOr0(t.rewrite)},
        tokens: {embed_query: finiteOr0(retrieved.tokens?.embed_query)},
        queries: Array.isArray(retrieved.queries) ? retrieved.queries : [q],
        rewrite: retrieved.rewrite ?? null,
        refusedBy: retrievalRefusal(cfg, ranked), // recomputed, never trusted from the stored result
    };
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
 * The trace ask() returns: the shared Trace plus `retrieval.refused_by`, which rule refused (null when the
 * answer was not a refusal; "llm" when the answer model refused).
 * @typedef {Trace & { retrieval: Trace["retrieval"] & { refused_by: RetrievalRefusalRule | "llm" | null } }} PipelineTrace
 */

/**
 * The options form of ask()'s second argument: `{config, retrieved}` (no `id`, unlike a config object).
 * @typedef {object} AskOptions
 * @property {Parameters<typeof resolveConfig>[0]} [config]
 * @property {RetrieveResult | Record<string, any>} [retrieved] - A stored retrieve() result to replay.
 */

/**
 * @param {unknown} value
 * @returns {value is AskOptions}
 */
function isAskOptions(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value) && !Object.hasOwn(value, "id")
        && (Object.hasOwn(value, "config") || Object.hasOwn(value, "retrieved"));
}

/**
 * Answer one question with citations (SYSTEM_DESIGN §6).
 *
 * Two forms:
 *   ask(question, config, deps)                  config: an id ("R0" … "R4") or `{id, ...overrides}`.
 *   ask(question, {config, retrieved}, deps)     replay: `retrieved` is a stored retrieve() result for this
 *                                                config (configHash checked); no embedding, Qdrant, BM25,
 *                                                rewrite or rerank call is made. `deps.retrieved` works too.
 *
 * @param {string} question
 * @param {Parameters<typeof resolveConfig>[0] | AskOptions} [config] - Default RETRIEVAL_CONFIG.
 * @param {PipelineDeps & { retrieved?: AskOptions["retrieved"] }} [deps]
 * @returns {Promise<AnswerResult & { trace: PipelineTrace }>}
 * @throws {Error} "Ollama not reachable at <host>" (before any retrieval) when Ollama is down; a configHash
 *   mismatch for `retrieved`; the provider's errors for a missing model, a timeout or invalid JSON after its retry.
 */
export async function ask(question, config, deps = {}) {
    const optionsForm = isAskOptions(config);
    const options = optionsForm ? config : {config, retrieved: undefined};
    // An explicit `retrieved` key asks for a replay: a missing record (null/undefined) must fail in
    // fromRetrieved, never fall back to a live (networked, paid) retrieval.
    const replay = (optionsForm && Object.hasOwn(options, "retrieved")) || Object.hasOwn(deps, "retrieved");
    const retrieved = optionsForm && Object.hasOwn(options, "retrieved") ? options.retrieved : deps.retrieved;
    const now = deps.now ?? (() => performance.now());
    const t0 = now();
    const q = checkQuestion(question);
    const cfg = resolveConfig(options.config);
    const llm = deps.llm ?? createLLMProvider({model: cfg.chatModel, options: cfg.llmOptions});

    // First, before any retrieval or paid call.
    await llm.health();

    const r = replay ? fromRetrieved(retrieved, cfg, q) : await retrieve(q, cfg, {...deps, llm, now});
    const top = r.ranked.slice(0, cfg.finalTopK);
    // An empty context (e.g. a finalTopK 0 override) also refuses without the LLM, as in Step 1.
    const refusedBy = retrievalRefusal(cfg, r.ranked) ?? (top.length === 0 ? "thresholds" : null);

    /** @type {PipelineTrace} */
    const trace = {
        traceId: randomUUID(),
        config: cfg.id,
        configHash: r.configHash,
        timings_ms: {embed: r.timings_ms.embed, retrieve: r.timings_ms.retrieve, rerank: r.timings_ms.rerank ?? 0, rewrite: r.timings_ms.rewrite ?? 0, llm_prefill: 0, llm_gen: 0, total: 0},
        tokens: {prompt: 0, output: 0, embed_query: r.tokens.embed_query},
        retrieval: {candidates: r.candidates, final: top.length, top_scores: top.map((c) => c.score), refused: false, llm_called: false, invalid_citations: 0, refused_by: null},
        models: {chat: cfg.chatModel, embed: cfg.retrievers.includes("dense") ? cfg.embedModel : "", rerank: rerankerLabel(cfg)},
    };

    /** @type {Omit<AnswerResult, "trace" | "ranked">} */
    let outcome;
    if (refusedBy !== null) {
        // Nothing passed the retrievers' thresholds, or (R3/R4) the best rerank score is too low: refuse
        // without calling the LLM.
        outcome = {answer: REFUSAL_SENTENCE, citations: [], refused: true};
        trace.retrieval.refused_by = refusedBy;
    } else {
        const res = await llm.generate(buildAnswerRequest(q, buildContext(top)));
        const resolved = resolveAnswer(parseAnswerJSON(res.text), top);
        outcome = {answer: resolved.answer, citations: resolved.citations, refused: resolved.refused};
        if (resolved.refused) trace.retrieval.refused_by = "llm";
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
