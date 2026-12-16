import {FINAL_TOP_K, RRF_K} from "../config.js";

// Reciprocal Rank Fusion (Cormack et al. 2009): merge several ranked lists into one. Each chunk earns
// weight / (k + rank) from every list it appears in, and those points are added up. Only the rank matters,
// not the original score, so cosine scores (0-1) and BM25 scores (unbounded) combine without calibration.
// Moved from rrf.js: items are now matched by chunkId, and k and topN come from config.js.

/** @typedef {import("../types.js").RankedResult} RankedResult */

/**
 * Fuse ranked lists with RRF.
 *
 * Null-safe: a null/undefined list, or an item without a payload or a chunkId, is skipped. A chunkId that
 * appears twice in one list counts once, at its best rank. Ties keep first-seen order (list order, then
 * rank), so the output is deterministic.
 *
 * @param {Array<ReadonlyArray<{ chunkId?: string, payload?: Record<string, any> | null } | null | undefined> | null | undefined>} rankedLists
 *   Result lists, each sorted best-first.
 * @param {{ k?: number, topN?: number, weights?: number[] }} [opts]
 *   k: RRF constant (default RRF_K). topN: how many fused results to return (default FINAL_TOP_K; the eval
 *   passes EVAL_TOP_K). weights: one per list (default 1 each).
 * @returns {RankedResult[]} At most topN results, highest fused score first; `score` is the RRF score.
 */
export function rrf(rankedLists, {k = RRF_K, topN = FINAL_TOP_K, weights} = {}) {
    if (!Number.isFinite(k) || k < 0) throw new Error(`rrf: k must be a non-negative number, got ${k}.`);
    if (!Number.isInteger(topN) || topN < 0) throw new Error(`rrf: topN must be a non-negative integer, got ${topN}.`);
    const lists = rankedLists ?? [];
    if (weights !== undefined && (!Array.isArray(weights) || weights.length !== lists.length || weights.some((w) => !Number.isFinite(w) || w < 0))) {
        throw new Error(`rrf: weights must be ${lists.length} non-negative numbers (one per list).`);
    }

    /** @type {Map<string, { chunkId: string, payload: Record<string, any>, score: number }>} */
    const fused = new Map();
    lists.forEach((results, listIndex) => {
        if (!results) return;
        const weight = weights ? weights[listIndex] : 1;
        const seenInList = new Set();
        let rank = 0;
        for (const result of results) {
            const chunkId = result?.chunkId ?? result?.payload?.chunkId;
            if (!result || !result.payload || typeof chunkId !== "string" || chunkId === "") continue;
            rank++; // ranks start at 1 and count only usable items
            if (seenInList.has(chunkId)) continue;
            seenInList.add(chunkId);
            let entry = fused.get(chunkId);
            if (!entry) {
                entry = {chunkId, payload: result.payload, score: 0};
                fused.set(chunkId, entry);
            }
            entry.score += weight / (k + rank);
        }
    });

    return [...fused.values()]
        .sort((a, b) => b.score - a.score)
        .slice(0, topN)
        .map(({chunkId, payload, score}) => ({chunkId, payload: /** @type {any} */ (payload), score, source: /** @type {const} */ ("rrf")}));
}
