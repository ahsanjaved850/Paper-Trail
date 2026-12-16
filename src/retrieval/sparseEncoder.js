import {BM25_B, BM25_K1, SPARSE_ENCODER_VERSION} from "../config.js";
import {tokenizeText} from "../tokenizeText.js";

// Client-side sparse vectors for the Qdrant hybrid collection (PRD D10, version SPARSE_ENCODER_VERSION).
//
// - Tokens: tokenizeText(), the tokenizer and stemmer of the in-memory BM25 (bm25Memory.js, R1m), applied to
//   the same `searchText` ("Title — Section: text") that is embedded. R1q therefore sees the same terms as R1m.
// - Index: fnv1a32 of the term's UTF-8 bytes, an unsigned 32-bit integer (Qdrant sparse indices are u32).
// - Document value: the BM25 term-frequency part, tf·(k1+1) / (tf + k1·(1 − b + b·dl/avgdl)), with dl the
//   chunk's token count and avgdl the real mean token count over the chunks encoded together (all 1,091).
// - Query value: 1 per unique index. The collection's sparse vector has `modifier: "idf"`, so Qdrant multiplies
//   each query term by ln(1 + (N − df + 0.5)/(df + 0.5)), the same IDF as bm25Memory. The dot product is then
//   R1m's BM25 score, except where two terms share a hash (see collisions).
// - Indices are unique and ascending. Terms that hash to the same index are merged: their document values are
//   summed (the query keeps value 1 for the shared index), and encodeDocuments() reports every such group.
//
// avgdl is a corpus statistic baked into every document value: re-encode ALL chunks together when the corpus,
// chunker or tokenizer changes (`npm run index -- --collection <hybrid>` always does), and bump
// SPARSE_ENCODER_VERSION when the formula, hash or tokenizer changes.

/** @typedef {import("../types.js").SparseVector} SparseVector */

/** Largest valid index: Qdrant sparse indices are u32. */
const MAX_INDEX = 0xffffffff;
const FNV_OFFSET_BASIS = 0x811c9dc5;
const FNV_PRIME = 0x01000193;
const utf8 = new TextEncoder();

export {SPARSE_ENCODER_VERSION};

/**
 * FNV-1a 32-bit hash of a string's UTF-8 bytes.
 * @param {string} text
 * @returns {number} Unsigned integer in [0, 2^32 − 1].
 */
export function fnv1a32(text) {
    let hash = FNV_OFFSET_BASIS;
    for (const byte of utf8.encode(text)) {
        hash ^= byte;
        hash = Math.imul(hash, FNV_PRIME);
    }
    return hash >>> 0;
}

/**
 * Token counts of one text, with tokenizeText() (the bm25Memory tokenizer and stemmer).
 * @param {string} text
 * @returns {{ termFreq: Map<string, number>, length: number }} length = number of tokens (duplicates counted).
 */
export function termFrequencies(text) {
    const tokens = tokenizeText(text);
    const termFreq = new Map();
    for (const token of tokens) termFreq.set(token, (termFreq.get(token) ?? 0) + 1);
    return {termFreq, length: tokens.length};
}

/**
 * Turn (index → value) pairs into a SparseVector: indices ascending (numeric order).
 * @param {Map<number, number>} byIndex
 * @returns {SparseVector}
 */
function toSparseVector(byIndex) {
    const indices = [...byIndex.keys()].sort((a, b) => a - b);
    return {indices, values: indices.map((i) => byIndex.get(i))};
}

/**
 * Why a value is not a valid SparseVector: one message per problem, empty when it is valid.
 * Valid: indices and values are arrays of the same length; indices are integers in [0, 2^32 − 1], unique and
 * strictly ascending; values are finite and > 0.
 * @param {unknown} vector
 * @returns {string[]}
 */
export function sparseVectorProblems(vector) {
    const v = /** @type {any} */ (vector);
    if (!v || !Array.isArray(v.indices) || !Array.isArray(v.values)) return ["expected {indices: number[], values: number[]}"];
    const problems = [];
    if (v.indices.length !== v.values.length) problems.push(`${v.indices.length} indices but ${v.values.length} values`);
    for (let i = 0; i < v.indices.length; i++) {
        const index = v.indices[i];
        if (!Number.isInteger(index) || index < 0 || index > MAX_INDEX) {
            problems.push(`indices[${i}] = ${index} is not an integer in [0, ${MAX_INDEX}]`);
        } else if (i > 0 && !(index > v.indices[i - 1])) {
            problems.push(`indices[${i}] = ${index} is not above indices[${i - 1}] = ${v.indices[i - 1]} (must be unique and ascending)`);
        }
    }
    for (let i = 0; i < v.values.length; i++) {
        if (!Number.isFinite(v.values[i]) || v.values[i] <= 0) problems.push(`values[${i}] = ${v.values[i]} is not a finite number > 0`);
    }
    return problems;
}

/**
 * @typedef {object} CollisionGroup
 * @property {number} index - The shared fnv1a32 index.
 * @property {string[]} terms - The distinct terms (stems) that hash to it, sorted.
 */

/**
 * @typedef {object} EncodedDocuments
 * @property {SparseVector[]} vectors - One per chunk, in input order.
 * @property {number} avgdl - Mean token count per chunk (the BM25 length normaliser), over these chunks.
 * @property {number} collisions - Vocabulary terms that share an index with another term: vocabularySize − distinct indices. 0 means no two terms were merged anywhere.
 * @property {CollisionGroup[]} collisionGroups - Every index shared by two or more terms, sorted by index.
 * @property {number} mergedEntries - Vector entries that hold the summed values of two or more terms (a collision inside one chunk).
 * @property {number} vocabularySize - Distinct terms over all chunks.
 * @property {number} chunks
 * @property {number} totalTokens
 * @property {{ k1: number, b: number }} params
 * @property {string} version - SPARSE_ENCODER_VERSION.
 */

/**
 * Encode document chunks as BM25-TF sparse vectors. Pure and deterministic (same chunks, same output).
 * Encode every chunk of the collection in one call: avgdl is computed over the chunks given.
 *
 * @param {Array<{ searchText: string }>} chunks - PreparedChunks; `searchText` is what gets tokenized (the same text that is embedded).
 * @param {{ k1?: number, b?: number }} [params] - Default BM25_K1 / BM25_B from config.js (the values R1m scores with).
 * @returns {EncodedDocuments}
 */
export function encodeDocuments(chunks, {k1 = BM25_K1, b = BM25_B} = {}) {
    const docs = chunks.map((chunk, i) => {
        if (typeof chunk?.searchText !== "string") throw new Error(`encodeDocuments: chunk ${i} has no searchText.`);
        return termFrequencies(chunk.searchText);
    });
    const totalTokens = docs.reduce((sum, d) => sum + d.length, 0);
    const avgdl = docs.length > 0 ? totalTokens / docs.length : 0;

    /** @type {Map<string, number>} */
    const indexOfTerm = new Map();
    /** @type {Map<number, Set<string>>} */
    const termsAtIndex = new Map();
    let mergedEntries = 0;

    const vectors = docs.map(({termFreq, length}) => {
        /** @type {Map<number, number>} */
        const byIndex = new Map();
        /** @type {Set<number>} */
        const merged = new Set();
        const norm = avgdl > 0 ? k1 * (1 - b + b * length / avgdl) : k1;
        for (const [term, tf] of termFreq) {
            let index = indexOfTerm.get(term);
            if (index === undefined) {
                index = fnv1a32(term);
                indexOfTerm.set(term, index);
                if (!termsAtIndex.has(index)) termsAtIndex.set(index, new Set());
                termsAtIndex.get(index).add(term);
            }
            const value = tf * (k1 + 1) / (tf + norm);
            if (byIndex.has(index)) merged.add(index);
            byIndex.set(index, (byIndex.get(index) ?? 0) + value);
        }
        mergedEntries += merged.size;
        return toSparseVector(byIndex);
    });

    /** @type {CollisionGroup[]} */
    const collisionGroups = [...termsAtIndex]
        .filter(([, terms]) => terms.size > 1)
        .map(([index, terms]) => ({index, terms: [...terms].sort()}))
        .sort((x, y) => x.index - y.index);

    return {
        vectors,
        avgdl,
        collisions: indexOfTerm.size - termsAtIndex.size,
        collisionGroups,
        mergedEntries,
        vocabularySize: indexOfTerm.size,
        chunks: docs.length,
        totalTokens,
        params: {k1, b},
        version: SPARSE_ENCODER_VERSION,
    };
}

/**
 * Encode a query: value 1 for each unique index of its terms (repeated terms count once, as in bm25Memory).
 * Qdrant's `modifier: "idf"` supplies the IDF at search time. A query made only of stop words gives an empty
 * vector ({indices: [], values: []}); the caller decides what to do with it (it matches nothing).
 * @param {string} text
 * @returns {SparseVector}
 */
export function encodeQuery(text) {
    if (typeof text !== "string") throw new Error("encodeQuery: text must be a string.");
    /** @type {Map<number, number>} */
    const byIndex = new Map();
    for (const term of new Set(tokenizeText(text))) byIndex.set(fnv1a32(term), 1);
    return toSparseVector(byIndex);
}
