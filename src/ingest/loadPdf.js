import {readFile} from "node:fs/promises";

// Load a PDF as per-page text (PRD §5.2, D9): unpdf `extractText(pdf, {mergePages: false})`.
// Page text is returned as extracted. Cleaning (cleanPdfText.js) and normalisation happen later, so
// this file stays a thin, testable wrapper around pdf.js.
//
// unpdf is imported lazily: modules that import this file (prepareChunks.js, the legacy .txt path, the
// tests) never load pdf.js unless a PDF is actually read.

/** @typedef {import("../types.js").PageText} PageText */

/**
 * @typedef {object} LoadedPdf
 * @property {PageText[]} pages - One entry per page, in order; `page` is 1-based.
 * @property {{ totalPages: number, file?: string }} meta
 */

/**
 * Extract per-page text from PDF bytes.
 *
 * @param {Uint8Array} bytes - The PDF file content.
 * @param {{ file?: string }} [opts] - `file` is only used in error messages and `meta`.
 * @returns {Promise<LoadedPdf>}
 */
export async function extractPdfPages(bytes, {file} = {}) {
    const {extractText, getDocumentProxy} = await import("unpdf");
    // pdf.js may detach the buffer it is given, so hand it a copy. verbosity 0: errors only (pdf.js
    // otherwise prints harmless font warnings such as "TT: undefined function" for some papers).
    let pdf;
    try {
        pdf = await getDocumentProxy(new Uint8Array(bytes), {verbosity: 0});
    } catch (err) {
        throw new Error(`Cannot parse PDF${file ? ` ${file}` : ""}: ${err?.message ?? err}`);
    }
    try {
        const {totalPages, text} = await extractText(pdf, {mergePages: false});
        const pages = text.map((pageText, i) => ({page: i + 1, text: pageText ?? ""}));
        if (pages.length !== totalPages) {
            throw new Error(`PDF${file ? ` ${file}` : ""}: extracted ${pages.length} pages, expected ${totalPages}.`);
        }
        return {pages, meta: file ? {totalPages, file} : {totalPages}};
    } finally {
        // PDFDocumentProxy has no destroy() in this pdf.js build; the loading task owns the worker.
        await pdf.loadingTask.destroy();
    }
}

/**
 * Read a PDF from disk and extract per-page text.
 *
 * @param {string} file - Absolute path (e.g. from pdfPathFor() in manifest.js), so it doesn't depend on the working folder.
 * @returns {Promise<LoadedPdf>}
 */
export async function loadPdf(file) {
    let bytes;
    try {
        bytes = await readFile(file);
    } catch (err) {
        throw new Error(`Cannot read PDF ${file}: ${err.message}. Run \`npm run data:download\` first.`);
    }
    return extractPdfPages(bytes, {file});
}
