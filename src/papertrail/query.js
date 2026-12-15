import {createEmbeddings} from "./createEmbeddings.js";
import {retrieveChunks} from "./retrieveChunks.js";
import {buildContext} from "./buildContext.js";
import {generateResponse} from "./generateResponse.js";
import {retrieveBM25} from "./retrieveBM25.js";
import {rrf} from "./rrf.js";
import {FINAL_TOP_K} from "./config.js";

const query = "who studied at the stanford university?"; // Example query

async function main() {
    try {
        const [embedding] = await createEmbeddings([query]);

        const relevantChunksVector = await retrieveChunks(embedding); // Dense retrieval - vector search - embedding based retrieval

        // keyword search - retrieveBM25.js
        const relevantChunksBM25 = await retrieveBM25(query); // BM25 retrieval -Sparse retrieval - keyword search

        if (relevantChunksVector.length === 0 && relevantChunksBM25.length === 0) {
            console.warn("No relevant chunks found by dense or BM25 retrieval, so the LLM was not called. Have you run `npm run index`?");
            return;
        }

        // RRF
        const combinedChunks = rrf([relevantChunksVector, relevantChunksBM25], FINAL_TOP_K); // RRF - Reciprocal Rank Fusion

        const context = buildContext(combinedChunks);

        const response = await generateResponse(context, query);
        console.log(response);
    } catch (err) {
        console.error(`Query failed: ${err instanceof Error ? err.message : err}`);
        process.exitCode = 1;
    }
}

await main();
