import {cleanText} from "./cleanText.js";
import {chunkingDoc} from "./chunkingDoc.js";

/**
 * @typedef {{ text: string, filePath: string, paragraphIndex: number, section: string | null, title: string }} ChunkPayload
 * @typedef {{ searchText: string, payload: ChunkPayload }} PreparedChunk
 */

/**
 * Lowercase names that refer to the document's subject: the full title and each word in it
 * ("Jason Statham" -> ["jason statham", "jason", "statham"]). Used to spot image captions.
 * @param {string} title
 * @returns {string[]}
 */
function subjectNames(title) {
    const full = title.toLowerCase().trim();
    return [full, ...full.split(/\s+/).filter((word) => word.length >= 3)];
}

/**
 * The single place where a document becomes chunks. Both indexing (index.js -> Qdrant) and
 * BM25 (retrieveBM25.js) call this, so the two retrievers see exactly the same chunks with the
 * same `paragraphIndex`, which RRF needs to match them up. Pure function.
 *
 * Steps: cleanText -> chunkingDoc -> add a context prefix.
 *
 * - `searchText` is what gets embedded and BM25-tokenized. It starts with the document title and
 *   section so that chunks which never name their subject can still be found:
 *   "Jason Statham — Personal life: He holds a black belt in karate. ..."
 *   (just "Jason Statham: ..." when the chunk has no section, e.g. the lead paragraphs).
 * - `payload` is what gets stored and shown to the LLM: the clean chunk text without the prefix,
 *   plus its document, position, section and title.
 *
 * @param {{ id: string, title: string }} doc - A DOCUMENTS entry from config.js.
 * @param {string} text - The document's raw text.
 * @returns {PreparedChunk[]} Chunks in document order; `paragraphIndex` is the position in this list.
 */
export function prepareChunks(doc, text) {
    const chunks = chunkingDoc(cleanText(text), { subjectNames: subjectNames(doc.title) });
    return chunks.map(({ text: chunkText, section }, index) => ({
        searchText: section ? `${doc.title} — ${section}: ${chunkText}` : `${doc.title}: ${chunkText}`,
        payload: { text: chunkText, filePath: doc.id, paragraphIndex: index, section, title: doc.title },
    }));
}
