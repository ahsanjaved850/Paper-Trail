import {createHash} from "node:crypto";
import {getQdrant} from "./clients.js";
import {COLLECTION_NAME, EMBEDDING_DIM} from "./config.js";

/** Create the Qdrant collection if it doesn't exist yet. */
export async function ensureCollection() {
    const qdrant = getQdrant();
    const { exists } = await qdrant.collectionExists(COLLECTION_NAME);
    if (!exists) {
        await qdrant.createCollection(COLLECTION_NAME, {
            vectors: { size: EMBEDDING_DIM, distance: "Cosine" },
        });
    }
}

// Same document + paragraph always gets the same id, so re-indexing overwrites instead of duplicating.
function pointId(docId, index) {
    const hex = createHash("sha256").update(`${docId}#${index}`).digest("hex");
    return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20, 32)}`;
}

/**
 * Upsert one document's chunks and their vectors into Qdrant.
 *
 * @param {number[][]} embeddings - One vector per chunk, same order as `chunks`.
 * @param {string} docId - Project-relative document id (e.g. "src/docs/altman.txt"); used for error messages.
 * @param {import("./prepareChunks.js").ChunkPayload[]} chunks - Payloads from prepareChunks
 *   ({ text, filePath, paragraphIndex, section, title }), stored as they are.
 * @returns {Promise<number>} Number of points stored.
 */
export async function storeEmbedding(embeddings, docId, chunks) {
    if (embeddings.length !== chunks.length) {
        throw new Error(`storeEmbedding: ${chunks.length} chunks but ${embeddings.length} embeddings for ${docId}.`);
    }
    if (chunks.length === 0) {
        return 0;
    }
    const points = chunks.map((payload, index) => ({
        id: pointId(payload.filePath, payload.paragraphIndex),
        vector: embeddings[index],
        payload: { ...payload },
    }));
    await getQdrant().upsert(COLLECTION_NAME, {points});
    return points.length;
}
