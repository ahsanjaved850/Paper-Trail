import {getQdrant} from "../clients.js";
import {BM25_MIN_SCORE, HYBRID_COLLECTION, SPARSE_TOP_K} from "../config.js";
import {SPARSE_VECTOR} from "../store/qdrantStore.js";
import {pointsToRanked} from "./dense.js";
import {encodeQuery} from "./sparseEncoder.js";

// Sparse-only retrieval in Qdrant (R1q, Step 2): the question's terms (encodeQuery: the bm25Memory tokenizer
// and stemmer, value 1 per unique term) against the hybrid collection's `sparse` vector. The documents hold
// BM25-TF values and the collection's `modifier: "idf"` supplies the IDF, so the score is R1m's BM25 score
// computed by the server (sparseEncoder.js has the details; A1 measured identical top 20s offline).
//
// - Threshold: `score_threshold` is BM25_MIN_SCORE, on the same scale as R1m's. Qdrant keeps scores >= the
//   threshold while bm25Memory keeps scores > it; the two differ only on an exact float tie.
// - Empty query: a question made only of stop words encodes to an empty vector. It matches nothing, so the
//   search returns [] without a request (never send Qdrant an empty sparse query).

/** @typedef {import("../types.js").RankedResult} RankedResult */
/** @typedef {import("../types.js").SparseVector} SparseVector */
/** @typedef {import("../store/qdrantStore.js").QdrantLike} QdrantLike */

/**
 * True when a sparse query vector has at least one term (an empty one matches nothing).
 * @param {SparseVector | null | undefined} vector
 * @returns {boolean}
 */
export function hasTerms(vector) {
    return Array.isArray(vector?.indices) && vector.indices.length > 0;
}

/**
 * Rethrow a Qdrant 404 as a hint to build the hybrid collection; any other error unchanged.
 * @param {unknown} err
 * @param {string} collection
 * @returns {never}
 */
export function rethrowQdrantError(err, collection) {
    const e = /** @type {any} */ (err);
    const status = e?.status ?? e?.response?.status;
    if (status === 404) {
        throw new Error(`Qdrant collection "${collection}" not found. Run \`npm run index -- --yes --collection ${collection}\` first.`, {cause: err});
    }
    throw err;
}

/**
 * Sparse search with an already-encoded query.
 * @param {SparseVector} vector - From encodeQuery().
 * @param {{ client?: QdrantLike, collection?: string, topK?: number, scoreThreshold?: number | null }} [opts]
 *   scoreThreshold null sends no threshold (R2-t style "off").
 * @returns {Promise<RankedResult[]>} At most topK results, best first, source "sparse"; [] for an empty query (no request).
 */
export async function searchSparse(vector, {client, collection = HYBRID_COLLECTION, topK = SPARSE_TOP_K, scoreThreshold = BM25_MIN_SCORE} = {}) {
    if (!hasTerms(vector)) return [];
    const qdrant = client ?? getQdrant();
    let res;
    try {
        res = await qdrant.query(collection, {
            query: {indices: [...vector.indices], values: [...vector.values]},
            using: SPARSE_VECTOR,
            limit: topK,
            ...(scoreThreshold === null || scoreThreshold === undefined ? {} : {score_threshold: scoreThreshold}),
            with_payload: true,
            with_vector: false,
        });
    } catch (err) {
        rethrowQdrantError(err, collection);
    }
    return pointsToRanked(res?.points ?? []).map((r) => ({...r, source: /** @type {const} */ ("sparse")}));
}

/**
 * Encode the question and search (R1q).
 * @param {string} question
 * @param {{ client?: QdrantLike, collection?: string, topK?: number, scoreThreshold?: number | null }} [opts]
 * @returns {Promise<RankedResult[]>}
 */
export async function retrieveSparse(question, opts = {}) {
    return searchSparse(encodeQuery(question), opts);
}
