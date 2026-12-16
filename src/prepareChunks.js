import {createHash} from "node:crypto";
import {cleanText} from "./cleanText.js";
import {chunkingDoc} from "./chunkingDoc.js";
import {CHUNKER, PDF_DIR} from "./config.js";
import {cleanPdfText} from "./ingest/cleanPdfText.js";
import {chunkPaper} from "./ingest/chunkPaper.js";
import {paperId as paperIdOf, pdfPathFor} from "./ingest/manifest.js";

// The single place where a document becomes the chunk list every retriever reads (PRD C8). Two modes:
//
// - .txt mode, prepareChunks(doc, text): the 4-bio fixture corpus behind `npm run eval:bm25` and the
//   legacy index/ask path. Unchanged, so the BM25 baseline numbers stay comparable.
// - paper mode, preparePaperChunks(paper, cleaned) / loadPaperChunks(paper): the arXiv papers. Chunks get
//   a content-hash chunkId, the PRD §5.2 payload and searchText = "<Title> — <Section>: <text>" (K4, K5).

/**
 * LEGACY payload of the .txt mode (types.js LegacyChunkPayload), used only by the bio BM25 behind
 * `npm run eval:bm25` (retrieval/bm25Memory.js).
 * @typedef {{ text: string, filePath: string, paragraphIndex: number, section: string | null, title: string }} ChunkPayload
 * @typedef {{ searchText: string, payload: ChunkPayload }} PreparedChunk
 */

/** @typedef {import("./types.js").Paper} Paper */
/** @typedef {import("./types.js").PageText} PageText */
/** @typedef {import("./types.js").PreparedChunk} PaperPreparedChunk */
/** @typedef {import("./types.js").ChunkPayload} PaperChunkPayload */
/** @typedef {import("./ingest/cleanPdfText.js").CleanedPaperResult} CleanedPaperResult */

/** Chunkers this code implements. CH2/CH3 (fixed-size) are stretch goals (PRD §7.6 K5). */
export const SUPPORTED_CHUNKERS = Object.freeze(["section_v1"]);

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
 * .txt mode, over the 4 sample bios in config.js DOCUMENTS. Only the in-memory BM25 used by
 * `npm run eval:bm25` (retrieval/bm25Memory.js) calls it now; the paper pipeline uses paper mode
 * (loadPaperChunks / preparePaperChunks) for both retrievers. Pure function.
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

// ---------------------------------------------------------------------------------------------------------
// Paper mode
// ---------------------------------------------------------------------------------------------------------

/**
 * Format the first 128 bits of a hex digest as a UUID (Qdrant point ids must be UUIDs or integers).
 * @param {string} hex
 * @returns {string}
 */
function hexToUuid(hex) {
    return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20, 32)}`;
}

/**
 * Content-addressed chunk id (PRD §5.2, K5): UUID-formatted sha256(paperId + "|" + chunkerVersion + "|" + text).
 * The same chunk always gets the same id (re-indexing overwrites), and a changed chunk or chunker gets a new one.
 * `occurrence` > 1 is only for a text that occurs more than once in the same paper: "|<occurrence>" is
 * appended, so every chunk still gets its own Qdrant point.
 * @param {string} paperId - e.g. "2310.11511v1".
 * @param {string} chunkerVersion - e.g. "section_v1".
 * @param {string} text - The chunk text (payload.text, no prefix).
 * @param {number} [occurrence] - 1 for the first occurrence (the usual case).
 * @returns {string}
 */
export function chunkIdFor(paperId, chunkerVersion, text, occurrence = 1) {
    const base = `${paperId}|${chunkerVersion}|${text}`;
    const hex = createHash("sha256").update(occurrence > 1 ? `${base}|${occurrence}` : base).digest("hex");
    return hexToUuid(hex);
}

/**
 * What gets embedded and BM25-encoded for a paper chunk (K4): "<Title> — <Section>: <text>", or
 * "<Title>: <text>" when the chunk has no section (front matter before the first heading).
 * @param {string} title
 * @param {string} section
 * @param {string} text
 * @returns {string}
 */
export function paperSearchText(title, section, text) {
    return section ? `${title} — ${section}: ${text}` : `${title}: ${text}`;
}

/**
 * @param {string} chunker
 */
function assertSupportedChunker(chunker) {
    if (!SUPPORTED_CHUNKERS.includes(chunker)) {
        throw new Error(`Chunker "${chunker}" is not implemented; supported: ${SUPPORTED_CHUNKERS.join(", ")} (check the CHUNKER env override).`);
    }
}

/**
 * Paper mode: turn a cleaned paper into the prepared chunk list (PRD §5.2). Pure and deterministic (K6).
 *
 * The payload is exactly {chunkId, paperId, arxivId, title, year, section, pageStart, pageEnd, charStart,
 * charEnd, text, chunkerVersion}: `text` has no prefix (K4), and fullText.slice(charStart, charEnd) === text (K3).
 *
 * @param {Pick<Paper, "id" | "version" | "title" | "year">} paper - A manifest record.
 * @param {CleanedPaperResult} cleaned - cleanPdfText() of the paper's pages.
 * @param {{ chunker?: string, minChunkChars?: number, maxChunkChars?: number }} [opts] - `chunker` defaults to CHUNKER.
 * @returns {PaperPreparedChunk[]} In document order.
 */
export function preparePaperChunks(paper, cleaned, {chunker = CHUNKER, minChunkChars, maxChunkChars} = {}) {
    assertSupportedChunker(chunker);
    const paperId = paperIdOf(paper);
    if (cleaned.paperId && cleaned.paperId !== paperId) {
        throw new Error(`preparePaperChunks: cleaned text is for ${cleaned.paperId}, not ${paperId}.`);
    }
    const seen = new Map();
    return chunkPaper(cleaned, {minChunkChars, maxChunkChars}).map((chunk) => {
        const occurrence = (seen.get(chunk.text) ?? 0) + 1;
        seen.set(chunk.text, occurrence);
        const chunkId = chunkIdFor(paperId, chunker, chunk.text, occurrence);
        /** @type {PaperChunkPayload} */
        const payload = {
            chunkId,
            paperId,
            arxivId: paper.id,
            title: paper.title,
            year: paper.year,
            section: chunk.section,
            pageStart: chunk.pageStart,
            pageEnd: chunk.pageEnd,
            charStart: chunk.charStart,
            charEnd: chunk.charEnd,
            text: chunk.text,
            chunkerVersion: chunker,
        };
        return {chunkId, searchText: paperSearchText(paper.title, chunk.section, chunk.text), payload};
    });
}

/**
 * Paper mode from disk: loadPdf -> cleanPdfText -> chunkPaper -> preparePaperChunks. The indexer, the
 * in-memory BM25 and `npm run ingest:stats` all go through this, so they see the same chunks.
 * pdf.js is loaded only when this is called.
 *
 * @param {Paper} paper - A manifest record (its PDF must be in pdfDir: `npm run data:download`).
 * @param {{ pdfDir?: string, chunker?: string, keepAppendices?: boolean }} [opts]
 * @returns {Promise<{ cleaned: CleanedPaperResult, chunks: PaperPreparedChunk[], pages: PageText[] }>}
 */
export async function loadPaperChunks(paper, {pdfDir = PDF_DIR, chunker = CHUNKER, keepAppendices} = {}) {
    assertSupportedChunker(chunker);
    const {loadPdf} = await import("./ingest/loadPdf.js");
    const {pages} = await loadPdf(pdfPathFor(paper, pdfDir));
    const cleaned = cleanPdfText(pages, {paperId: paperIdOf(paper), title: paper.title, keepAppendices});
    return {cleaned, chunks: preparePaperChunks(paper, cleaned, {chunker}), pages};
}
