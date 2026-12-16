import {getQdrant} from "../clients.js";
import {DENSE_SCORE_THRESHOLD, DENSE_TOP_K} from "../config.js";
import {getEmbeddingProvider} from "../providers/embedding/index.js";
import {DENSE_VECTOR, collectionSpec} from "../store/qdrantStore.js";

// Dense retrieval (R0, and the dense half of R2): embed the question, then a cosine search on the
// collection's named `dense` vector. Replaces retrieveChunks.js.
//
// The query embedding goes through EmbeddingProvider.embed() with caller "query", so it is cached and
// written to the spend ledger like every other paid call.

/** @typedef {import("../types.js").RankedResult} RankedResult */
/** @typedef {import("../types.js").EmbeddingProvider} EmbeddingProvider */
/** @typedef {import("../store/qdrantStore.js").QdrantLike} QdrantLike */

/**
 * Embed one question (cached and ledgered, caller "query").
 * @param {string} question
 * @param {{ embedder?: EmbeddingProvider }} [opts]
 * @returns {Promise<number[]>}
 */
export async function embedQuery(question, {embedder = getEmbeddingProvider()} = {}) {
    const [vector] = await embedder.embed([question], {caller: "query"});
    return vector;
}

/**
 * Turn Qdrant points into RankedResults. Points without a payload or a chunkId are dropped (null-safe), so
 * a stray point can't break fusion or citations.
 * @param {Array<{ id?: string | number, score?: number, payload?: Record<string, any> | null }>} points
 * @returns {RankedResult[]}
 */
export function pointsToRanked(points) {
    /** @type {RankedResult[]} */
    const out = [];
    for (const point of points ?? []) {
        const payload = point?.payload;
        if (!payload || typeof payload !== "object" || typeof payload.chunkId !== "string" || payload.chunkId === "") continue;
        if (typeof point.score !== "number" || !Number.isFinite(point.score)) continue;
        out.push({chunkId: payload.chunkId, payload: /** @type {any} */ ({...payload}), score: point.score, source: "dense"});
    }
    return out;
}

/**
 * Cosine search with an already-embedded question.
 * @param {number[]} vector
 * @param {{ client?: QdrantLike, collection?: string, topK?: number, scoreThreshold?: number }} [opts]
 * @returns {Promise<RankedResult[]>} At most topK results scoring >= scoreThreshold, best first.
 */
export async function searchDense(vector, {client = getQdrant(), collection = collectionSpec().name, topK = DENSE_TOP_K, scoreThreshold = DENSE_SCORE_THRESHOLD} = {}) {
    let res;
    try {
        res = await client.query(collection, {
            query: vector,
            using: DENSE_VECTOR,
            limit: topK,
            score_threshold: scoreThreshold,
            with_payload: true,
            with_vector: false,
        });
    } catch (err) {
        const status = err?.status ?? err?.response?.status;
        if (status === 404) {
            throw new Error(`Qdrant collection "${collection}" not found. Run \`npm run index\` first.`, {cause: err});
        }
        throw err;
    }
    return pointsToRanked(res?.points ?? []);
}

/**
 * Embed the question and search. Convenience for callers that don't time the two steps separately.
 * @param {string} question
 * @param {{ embedder?: EmbeddingProvider, client?: QdrantLike, collection?: string, topK?: number, scoreThreshold?: number }} [opts]
 * @returns {Promise<RankedResult[]>}
 */
export async function retrieveDense(question, {embedder, ...searchOpts} = {}) {
    return searchDense(await embedQuery(question, {embedder}), searchOpts);
}
