import {getQdrant} from "../clients.js";
import {BM25_MIN_SCORE, DENSE_SCORE_THRESHOLD, DENSE_TOP_K, EVAL_TOP_K, HYBRID_COLLECTION, RRF_K, SPARSE_TOP_K} from "../config.js";
import {DENSE_VECTOR, SPARSE_VECTOR} from "../store/qdrantStore.js";
import {pointsToRanked} from "./dense.js";
import {hasTerms, rethrowQdrantError} from "./sparse.js";

// Native hybrid retrieval in Qdrant (R2n, and the first stage of R2-t, R3 and R4): ONE query request with two
// prefetches on the hybrid collection, the dense cosine search and the sparse BM25 search, each with its own
// limit and score threshold, fused on the server by Reciprocal Rank Fusion with our k (RRF_K):
//
//   query(collection, {prefetch: [{query: dense, using: "dense", limit, score_threshold},
//                                 {query: sparse, using: "sparse", limit, score_threshold}],
//                      query: {rrf: {k}}, limit, with_payload: true})
//
// - `{rrf: {k}}` needs Qdrant >= 1.16 (our server is 1.20.3). `legacyFusion: true` sends `{fusion: "rrf"}`
//   instead, for older servers; k is then the server's default, not rrfK, so results differ from R2n's.
// - Thresholds apply inside each prefetch, exactly as in R0 (cosine) and R1q (BM25). null sends none (R2-t).
// - A question made only of stop words has an empty sparse vector: the sparse prefetch is left out (no sparse
//   results) and the dense prefetch alone goes through the same RRF, so scores stay RRF scores.
// - Ties: RRF scores tie exactly and often (dense rank i and sparse rank i both get 1/(k + i) when the
//   lists do not overlap, e.g. right at the FINAL_TOP_K = 5 cut). Qdrant documents no tie order for fusion,
//   so the points are re-sorted by score, then chunkId: the same question always gives the same list.
// - Scores are the server's RRF scores (rank-based). Never refuse on them: refusal follows the prefetch
//   thresholds (nothing returned) or, in R3/R4, the reranker score (SYSTEM_DESIGN §6.2).
// - The caller picks `limit`. pipeline.js asks for denseTopK + sparseTopK, which is at least the size of the
//   union of the two prefetches, so the number of points returned is the exact candidate count; it then keeps
//   the first evalTopK. RRF order does not depend on the outer limit.

/** @typedef {import("../types.js").RankedResult} RankedResult */
/** @typedef {import("../types.js").SparseVector} SparseVector */
/** @typedef {import("../store/qdrantStore.js").QdrantLike} QdrantLike */

/**
 * @typedef {object} HybridOptions
 * @property {number} [denseTopK]
 * @property {number | null} [denseScoreThreshold] - Cosine; null = no threshold.
 * @property {number} [sparseTopK]
 * @property {number | null} [sparseScoreThreshold] - BM25 scale; null = no threshold.
 * @property {number} [rrfK]
 * @property {number} [limit] - Fused points to return.
 * @property {boolean} [legacyFusion] - Send `{fusion: "rrf"}` (servers < 1.16; server-default k).
 */

/**
 * @param {number | null | undefined} threshold
 * @returns {{ score_threshold?: number }}
 */
function thresholdField(threshold) {
    return threshold === null || threshold === undefined ? {} : {score_threshold: threshold};
}

/**
 * The query request body. Pure.
 * @param {number[]} denseVector
 * @param {SparseVector} sparseVector - May be empty (then only the dense prefetch is sent).
 * @param {HybridOptions} [opts]
 * @returns {Record<string, any>}
 */
export function buildHybridRequest(denseVector, sparseVector, {
    denseTopK = DENSE_TOP_K,
    denseScoreThreshold = DENSE_SCORE_THRESHOLD,
    sparseTopK = SPARSE_TOP_K,
    sparseScoreThreshold = BM25_MIN_SCORE,
    rrfK = RRF_K,
    limit = EVAL_TOP_K,
    legacyFusion = false,
} = {}) {
    if (!Array.isArray(denseVector) || denseVector.length === 0) throw new Error("hybrid: the dense query vector is missing.");
    if (!legacyFusion && (!Number.isInteger(rrfK) || rrfK < 1)) throw new Error(`hybrid: Qdrant's RRF k must be a positive integer, got ${rrfK}.`);
    /** @type {Array<Record<string, any>>} */
    const prefetch = [{query: denseVector, using: DENSE_VECTOR, limit: denseTopK, ...thresholdField(denseScoreThreshold)}];
    if (hasTerms(sparseVector)) {
        prefetch.push({
            query: {indices: [...sparseVector.indices], values: [...sparseVector.values]},
            using: SPARSE_VECTOR,
            limit: sparseTopK,
            ...thresholdField(sparseScoreThreshold),
        });
    }
    return {
        prefetch,
        query: legacyFusion ? {fusion: "rrf"} : {rrf: {k: rrfK}},
        limit,
        with_payload: true,
        with_vector: false,
    };
}

/**
 * Run the hybrid query.
 * @param {number[]} denseVector
 * @param {SparseVector} sparseVector
 * @param {HybridOptions & { client?: QdrantLike, collection?: string }} [opts]
 * @returns {Promise<RankedResult[]>} Fused results, best first (ties by chunkId), source "rrf", score = the server's RRF score.
 */
export async function searchHybrid(denseVector, sparseVector, {client, collection = HYBRID_COLLECTION, ...opts} = {}) {
    const body = buildHybridRequest(denseVector, sparseVector, opts);
    const qdrant = client ?? getQdrant();
    let res;
    try {
        res = await qdrant.query(collection, body);
    } catch (err) {
        rethrowQdrantError(err, collection);
    }
    return sortFused(pointsToRanked(res?.points ?? []).map((r) => ({...r, source: /** @type {const} */ ("rrf")})));
}

/**
 * Best score first; equal scores in chunkId order (deterministic, whatever order the server sent them in).
 * @param {RankedResult[]} results
 * @returns {RankedResult[]} A new array.
 */
export function sortFused(results) {
    return [...results].sort((a, b) => b.score - a.score || (a.chunkId < b.chunkId ? -1 : a.chunkId > b.chunkId ? 1 : 0));
}
