// Reciprocal Rank Fusion: merge several ranked result lists into one.
// Each chunk earns 1 / (k + rank) from every list it appears in, and those
// points are added up. Only the rank matters, not the original score, so
// vector scores (0–1) and BM25 scores (unbounded) can be combined fairly.

/**
 * Fuse several ranked lists of chunks into one list using Reciprocal Rank Fusion.
 * Items are matched across lists by `payload.filePath` + `payload.paragraphIndex`.
 * Works with Qdrant points and BM25 results alike (anything with a `payload`).
 *
 * @param {Array<Array<{ payload?: Record<string, any> | null }>>} rankedLists - Result lists, each sorted best-first.
 * @param {number} [topN=3] - How many fused results to return.
 * @returns {Array<{ payload: Record<string, any>, score: number }>} The top `topN` chunks, highest RRF score first.
 */
export function rrf(rankedLists, topN = 3) {
    const k = 60; // standard RRF constant from the original paper (Cormack et al., 2009): dampens the gap between rank 1 and rank 2
    const finalScores = new Map();

    for (const results of rankedLists) {
        let rank = 0;
        for (const result of results) {
            rank++; // ranks start at 1
            // Same chunk from different lists gets the same key, so their scores add up
            const key = result.payload.filePath + "#" + result.payload.paragraphIndex;

            if (!finalScores.has(key)) {
                finalScores.set(key, { payload: result.payload, score: 0 });
            }
            finalScores.get(key).score += 1 / (k + rank);
        }
    }

    // Highest combined score first, keep the top topN
    return [...finalScores.values()]
        .sort((a, b) => b.score - a.score)
        .slice(0, topN);
}
