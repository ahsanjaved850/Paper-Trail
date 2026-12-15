import {getOpenAI} from "./clients.js";
import {EMBEDDING_BATCH_SIZE, EMBEDDING_DIM, EMBEDDING_MODEL} from "./config.js";

/**
 * Embed texts with OpenAI, sending at most EMBEDDING_BATCH_SIZE inputs per request.
 *
 * @param {string[]} texts - Texts to embed (chunks, or a single query). None may be empty or whitespace-only.
 * @returns {Promise<number[][]>} One vector per input, in the same order as `texts`.
 */
export async function createEmbeddings(texts) {
    // The API rejects empty strings, so fail early with a message that says which input is the problem.
    texts.forEach((text, i) => {
        if (typeof text !== "string" || text.trim() === "") {
            throw new Error(`createEmbeddings: input ${i} is empty or not a string; the embeddings API rejects empty input.`);
        }
    });

    const openai = getOpenAI();
    const vectors = [];

    for (let start = 0; start < texts.length; start += EMBEDDING_BATCH_SIZE) {
        const batch = texts.slice(start, start + EMBEDDING_BATCH_SIZE);
        const response = await openai.embeddings.create({
            model: EMBEDDING_MODEL,
            input: batch,
            dimensions: EMBEDDING_DIM,
            encoding_format: "float",
        });
        if (response.data.length !== batch.length) {
            throw new Error(`createEmbeddings: sent ${batch.length} inputs but got ${response.data.length} embeddings back.`);
        }
        // Each item carries the index of its input; sort on it rather than trusting response order.
        const sorted = [...response.data].sort((a, b) => a.index - b.index);
        for (const item of sorted) {
            vectors.push(item.embedding);
        }
    }

    return vectors;
}
