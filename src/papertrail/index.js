import {COLLECTION_NAME, DOCUMENTS} from "./config.js";
import {loadDocument} from "./loadDocument.js";
import {prepareChunks} from "./prepareChunks.js";
import {createEmbeddings} from "./createEmbeddings.js";
import {storeEmbedding, ensureCollection} from "./storeEmbedding.js";

/**
 * Clean, chunk, embed and store one document.
 * prepareChunks is shared with BM25 (retrieveBM25.js), so both retrievers see the same chunks.
 * @param {{ id: string, path: string, title: string }} doc
 * @returns {Promise<number>} Number of points stored.
 */
async function indexDocument(doc) {
    const data = await loadDocument(doc.path);
    const chunks = prepareChunks(doc, data);
    console.log(`File: ${doc.id} has been chunked into ${chunks.length} chunks.`);
    if (chunks.length === 0) {
        console.warn(`File: ${doc.id} has no text; nothing to store.`);
        return 0;
    }
    // Embed the text with its "<Title> — <Section>:" prefix; store the clean text in the payload.
    const embeddings = await createEmbeddings(chunks.map((chunk) => chunk.searchText));
    return storeEmbedding(embeddings, doc.id, chunks.map((chunk) => chunk.payload));
}

async function main() {
    try {
        // If the collection can't be prepared (bad credentials, Qdrant down), no file can be indexed: stop here.
        await ensureCollection();

        // Files are independent and point ids are deterministic, so a failed file doesn't block the others
        // and re-running later simply overwrites. Failures are collected and reported at the end.
        const failed = [];
        for (const doc of DOCUMENTS) {
            try {
                const stored = await indexDocument(doc);
                console.log(`File: ${doc.id} stored ${stored} points in "${COLLECTION_NAME}".`);
            } catch (err) {
                console.error(`File: ${doc.id} failed: ${err instanceof Error ? err.message : err}`);
                failed.push(doc.id);
            }
        }

        if (failed.length > 0) {
            console.error(`Indexed ${DOCUMENTS.length - failed.length} of ${DOCUMENTS.length} files. Failed: ${failed.join(", ")}. Fix the error and run again.`);
            process.exitCode = 1;
        } else {
            console.log(`Indexed all ${DOCUMENTS.length} files.`);
        }
    } catch (err) {
        console.error(`Indexing failed: ${err instanceof Error ? err.message : err}`);
        process.exitCode = 1;
    }
}

await main();
