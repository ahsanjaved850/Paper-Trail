import {BM25_MIN_SCORE, BM25_TOP_K, DOCUMENTS} from "./config.js";
import {loadDocument} from "./loadDocument.js";
import {prepareChunks} from "./prepareChunks.js";
import {tokenizeText} from "./tokenizeText.js";

// BM25 parameters: k1 controls how quickly repeated terms stop adding score,
// b controls how much long chunks are penalised.
const k1 = 1.2;
const b = 0.75;

/**
 * @typedef {import("./prepareChunks.js").ChunkPayload} ChunkPayload
 * @typedef {import("./prepareChunks.js").PreparedChunk} PreparedChunk
 * @typedef {{ payload: ChunkPayload, termFreq: Map<string, number>, length: number }} IndexedChunk
 * @typedef {{ chunks: IndexedChunk[], docFreq: Map<string, number>, N: number, avgdl: number }} BM25Index
 */

/**
 * Build a BM25 index: tokenize every chunk once and precompute the statistics that
 * don't depend on the query. Pure function (no file access).
 *
 * @param {PreparedChunk[]} preparedChunks - From prepareChunks (the same chunks that index.js embeds).
 *   `searchText` (title + section + text) is tokenized; `payload` is returned with results.
 * @returns {BM25Index}
 */
export function buildBM25Index(preparedChunks) {
    /** @type {IndexedChunk[]} */
    const chunks = [];
    const docFreq = new Map(); // term -> number of chunks containing it
    let totalLength = 0;

    for (const { searchText, payload } of preparedChunks) {
        const tokens = tokenizeText(searchText);
        const termFreq = new Map();
        for (const token of tokens) {
            termFreq.set(token, (termFreq.get(token) ?? 0) + 1);
        }
        for (const term of termFreq.keys()) {
            docFreq.set(term, (docFreq.get(term) ?? 0) + 1);
        }
        totalLength += tokens.length;
        chunks.push({ payload, termFreq, length: tokens.length });
    }

    const N = chunks.length;
    return { chunks, docFreq, N, avgdl: N > 0 ? totalLength / N : 0 };
}

/**
 * Score every chunk in the index against a query and return the best ones.
 * Pure function: doesn't touch the index or its payloads.
 *
 * @param {BM25Index} index - Built by buildBM25Index.
 * @param {string} query - The user's question.
 * @param {number} [topK=BM25_TOP_K] - How many results to return.
 * @param {number} [minScore=BM25_MIN_SCORE] - Drop chunks scoring at or below this (0 keeps every chunk that matches a query term).
 * @returns {Array<{ payload: ChunkPayload, score: number }>} Chunks with score > minScore, highest first (same shape as Qdrant points).
 */
export function scoreBM25(index, query, topK = BM25_TOP_K, minScore = BM25_MIN_SCORE) {
    const { chunks, docFreq, N, avgdl } = index;
    if (N === 0) {
        return [];
    }

    // dedupe so a repeated query term isn't counted twice
    const queryTerms = [...new Set(tokenizeText(query))];

    const termWeight = queryTerms.map(term => {
        const df = docFreq.get(term) ?? 0;
        const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
        return { term, idf };
    });

    // for each chunk - length normalization + BM25 score calculation
    const scoredChunks = chunks.map(({ payload, termFreq, length }) => {
        let score = 0;
        termWeight.forEach(({ term, idf }) => {
            const tf = termFreq.get(term) ?? 0;
            const len = length;
            const scoreTerm = idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * len / avgdl));
            score += scoreTerm;
        });
        return { payload, score };
    });

    return scoredChunks
        .filter(chunk => chunk.score > 0 && chunk.score > minScore)
        .sort((a, b) => b.score - a.score)
        .slice(0, topK)
        .map(({ payload, score }) => ({ payload: { ...payload }, score })); // copy so callers can't change the cached index
}

/** @type {Promise<BM25Index> | null} */
let indexPromise = null;

/**
 * Load the documents in config.js, prepare their chunks exactly as index.js does
 * (prepareChunks), and build the BM25 index, once per process.
 * Later calls reuse the same promise. If loading fails, the next call tries again.
 *
 * @returns {Promise<BM25Index>}
 */
export function getBM25Index() {
    if (!indexPromise) {
        indexPromise = Promise.all(
            DOCUMENTS.map(async (doc) => prepareChunks(doc, await loadDocument(doc.path)))
        ).then((perDoc) => buildBM25Index(perDoc.flat()));
        indexPromise.catch(() => { indexPromise = null; });
    }
    return indexPromise;
}

/**
 * BM25 keyword search over the configured documents.
 *
 * @param {string} query - The user's question.
 * @param {number} [topK=BM25_TOP_K] - How many results to return.
 * @param {number} [minScore=BM25_MIN_SCORE] - Minimum BM25 score (see config.js).
 * @returns {Promise<Array<{ payload: ChunkPayload, score: number }>>}
 */
export async function retrieveBM25(query, topK = BM25_TOP_K, minScore = BM25_MIN_SCORE) {
    return scoreBM25(await getBM25Index(), query, topK, minScore);
}
