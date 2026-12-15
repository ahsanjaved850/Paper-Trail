import {getQdrant} from "./clients.js";
import {COLLECTION_NAME, DENSE_SCORE_THRESHOLD, DENSE_TOP_K} from "./config.js";

/**
 * Dense retrieval: find the chunks whose vectors are closest to the query embedding.
 *
 * @param {number[]} embedding - The query's embedding.
 * @returns {Promise<Array<{ payload?: Record<string, any> | null, score: number }>>} Qdrant points, best first.
 */
export async function retrieveChunks(embedding) {
    const results = await getQdrant().query(COLLECTION_NAME, {
        query: embedding,
        with_payload: true,
        limit: DENSE_TOP_K,
        score_threshold: DENSE_SCORE_THRESHOLD,
    });
    return results.points;
}
