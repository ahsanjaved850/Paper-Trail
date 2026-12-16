import {BM25_B, BM25_K1, BM25_MIN_SCORE, BM25_TOP_K, DOCUMENTS, LEGACY_BM25_MIN_SCORE, PDF_DIR} from "../config.js";
import {loadDocument} from "../loadDocument.js";
import {loadPaperChunks, prepareChunks} from "../prepareChunks.js";
import {loadPapers} from "../ingest/manifest.js";
import {tokenizeText} from "../tokenizeText.js";

// In-memory BM25 (R1m, and the keyword half of R2): the offline baseline and test oracle. Moved from
// retrieveBM25.js; the scoring is unchanged, so `npm run eval:bm25` keeps its numbers.
//
// Two corpora, each indexed once per process:
// - papers (getPaperBM25Index / retrieveBM25): the manifest's corpus papers, chunked by loadPaperChunks(),
//   the same function `npm run index` embeds. Both retrievers therefore see the same chunks and the same
//   content-hash chunkIds, which is what RRF matches on.
// - the 4-bio .txt fixtures (getLegacyBM25Index / retrieveLegacyBM25): only for `npm run eval:bm25`.

/** @typedef {import("../types.js").RankedResult} RankedResult */
/** @typedef {import("../types.js").Paper} Paper */

/**
 * Anything with the text to tokenize and a payload to return: a paper PreparedChunk (has chunkId) or a
 * legacy .txt chunk (has payload.filePath + payload.paragraphIndex).
 * @typedef {{ chunkId?: string, searchText: string, payload: Record<string, any> }} IndexableChunk
 * @typedef {{ chunkId: string, payload: Record<string, any>, termFreq: Map<string, number>, length: number }} IndexedChunk
 * @typedef {{ chunks: IndexedChunk[], docFreq: Map<string, number>, N: number, avgdl: number }} BM25Index
 */

/**
 * The id a chunk is matched on: its chunkId, or "filePath#paragraphIndex" for a legacy .txt chunk.
 * @param {IndexableChunk} chunk
 * @returns {string}
 */
function idOf(chunk) {
    if (typeof chunk.chunkId === "string" && chunk.chunkId !== "") return chunk.chunkId;
    if (typeof chunk.payload?.chunkId === "string" && chunk.payload.chunkId !== "") return chunk.payload.chunkId;
    return `${chunk.payload?.filePath}#${chunk.payload?.paragraphIndex}`;
}

/**
 * Build a BM25 index: tokenize every chunk once and precompute the statistics that don't depend on the
 * query. Pure function (no file access).
 *
 * @param {IndexableChunk[]} preparedChunks - `searchText` (title + section + text) is tokenized; `payload`
 *   is returned with results.
 * @returns {BM25Index}
 */
export function buildBM25Index(preparedChunks) {
    /** @type {IndexedChunk[]} */
    const chunks = [];
    const docFreq = new Map(); // term -> number of chunks containing it
    let totalLength = 0;

    for (const chunk of preparedChunks) {
        const tokens = tokenizeText(chunk.searchText);
        const termFreq = new Map();
        for (const token of tokens) {
            termFreq.set(token, (termFreq.get(token) ?? 0) + 1);
        }
        for (const term of termFreq.keys()) {
            docFreq.set(term, (docFreq.get(term) ?? 0) + 1);
        }
        totalLength += tokens.length;
        chunks.push({chunkId: idOf(chunk), payload: chunk.payload, termFreq, length: tokens.length});
    }

    const N = chunks.length;
    return {chunks, docFreq, N, avgdl: N > 0 ? totalLength / N : 0};
}

/**
 * Score every chunk in the index against a query and return the best ones.
 * Pure function: doesn't touch the index or its payloads.
 *
 * @param {BM25Index} index - Built by buildBM25Index.
 * @param {string} query - The user's question.
 * @param {number} [topK=BM25_TOP_K] - How many results to return.
 * @param {number} [minScore=BM25_MIN_SCORE] - Drop chunks scoring at or below this (0 keeps every chunk that matches a query term).
 * @param {{ k1?: number, b?: number }} [params] - BM25 parameters; default BM25_K1 / BM25_B from config.js.
 * @returns {RankedResult[]} Chunks with score > minScore, highest first (ties keep index order).
 */
export function scoreBM25(index, query, topK = BM25_TOP_K, minScore = BM25_MIN_SCORE, {k1 = BM25_K1, b = BM25_B} = {}) {
    const {chunks, docFreq, N, avgdl} = index;
    if (N === 0) {
        return [];
    }

    // dedupe so a repeated query term isn't counted twice
    const queryTerms = [...new Set(tokenizeText(query))];

    const termWeight = queryTerms.map((term) => {
        const df = docFreq.get(term) ?? 0;
        const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
        return {term, idf};
    });

    // for each chunk: length normalisation + BM25 score
    const scoredChunks = chunks.map(({chunkId, payload, termFreq, length}) => {
        let score = 0;
        for (const {term, idf} of termWeight) {
            const tf = termFreq.get(term) ?? 0;
            score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * length / avgdl));
        }
        return {chunkId, payload, score};
    });

    return scoredChunks
        .filter((chunk) => chunk.score > 0 && chunk.score > minScore)
        .sort((x, y) => y.score - x.score)
        .slice(0, topK)
        // copy so callers can't change the cached index
        .map(({chunkId, payload, score}) => ({chunkId, payload: /** @type {any} */ ({...payload}), score, source: /** @type {const} */ ("bm25")}));
}

// ---------------------------------------------------------------------------------------------------------
// Paper corpus
// ---------------------------------------------------------------------------------------------------------

/** @type {Promise<BM25Index> | null} */
let paperIndexPromise = null;

/**
 * Prepare the chunks of every corpus paper (loadPaperChunks, exactly as `npm run index` does) and build
 * the BM25 index. Papers are parsed one at a time to keep memory flat.
 * @param {{ papers?: Paper[], pdfDir?: string }} [opts]
 * @returns {Promise<BM25Index>}
 */
export async function buildPaperBM25Index({papers = loadPapers(), pdfDir = PDF_DIR} = {}) {
    const all = [];
    for (const paper of papers) {
        const {chunks} = await loadPaperChunks(paper, {pdfDir});
        all.push(...chunks);
    }
    return buildBM25Index(all);
}

/**
 * The paper BM25 index for the default manifest and PDF folder, built once per process. Later calls reuse
 * the same promise; if building fails, the next call tries again.
 * @returns {Promise<BM25Index>}
 */
export function getPaperBM25Index() {
    if (!paperIndexPromise) {
        paperIndexPromise = buildPaperBM25Index();
        paperIndexPromise.catch(() => { paperIndexPromise = null; });
    }
    return paperIndexPromise;
}

/**
 * BM25 keyword search over the corpus papers.
 * @param {string} query
 * @param {{ topK?: number, minScore?: number, index?: BM25Index }} [opts] - `index` defaults to getPaperBM25Index().
 * @returns {Promise<RankedResult[]>}
 */
export async function retrieveBM25(query, {topK = BM25_TOP_K, minScore = BM25_MIN_SCORE, index} = {}) {
    return scoreBM25(index ?? await getPaperBM25Index(), query, topK, minScore);
}

// ---------------------------------------------------------------------------------------------------------
// Legacy 4-bio .txt corpus (`npm run eval:bm25` only)
// ---------------------------------------------------------------------------------------------------------

/** @type {Promise<BM25Index> | null} */
let legacyIndexPromise = null;

/**
 * BM25 index over the 4-bio fixtures in config.js DOCUMENTS (prepareChunks .txt mode), once per process.
 * @returns {Promise<BM25Index>}
 */
export function getLegacyBM25Index() {
    if (!legacyIndexPromise) {
        legacyIndexPromise = Promise.all(
            DOCUMENTS.map(async (doc) => prepareChunks(doc, await loadDocument(doc.path)))
        ).then((perDoc) => buildBM25Index(perDoc.flat()));
        legacyIndexPromise.catch(() => { legacyIndexPromise = null; });
    }
    return legacyIndexPromise;
}

/**
 * BM25 keyword search over the 4-bio fixtures (same signature the old retrieveBM25 had).
 * @param {string} query
 * @param {number} [topK=BM25_TOP_K]
 * @param {number} [minScore=LEGACY_BM25_MIN_SCORE] - Bio-calibrated; the papers use BM25_MIN_SCORE.
 * @returns {Promise<RankedResult[]>} payload is a LegacyChunkPayload; chunkId is "filePath#paragraphIndex".
 */
export async function retrieveLegacyBM25(query, topK = BM25_TOP_K, minScore = LEGACY_BM25_MIN_SCORE) {
    return scoreBM25(await getLegacyBM25Index(), query, topK, minScore);
}
