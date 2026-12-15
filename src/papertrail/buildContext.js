// Format the chunks sent to the LLM as numbered passages (SYSTEM_DESIGN §6.3):
//
//   [1] (Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection, §3 Self-RAG › 3.1 Problem Formalization, p. 4)
//   <chunk text>
//
// The model cites passages by these numbers; citations.js maps each [n] back to chunks[n - 1]. Pass the
// chunks in the same order to both functions.

/**
 * Papers cite their own references as "[12]", "[3, 7]" or "[4–6]". Left alone, the model may copy them and
 * they would look like context citations, so they are rewritten as "(ref. 12)". Only digit groups are
 * touched; other bracketed text stays.
 * @param {string} text
 * @returns {string}
 */
export function neutralizeBracketNumbers(text) {
    return text.replace(/\[(\s*\d+(?:\s*[,;–—-]\s*\d+)*\s*)\]/g, (_, inner) => `(ref. ${inner.trim()})`);
}

/**
 * "p. 4" for one page, "pp. 4–5" for a range; "" when no page is known.
 * @param {number | undefined} pageStart
 * @param {number | undefined} pageEnd
 * @returns {string}
 */
export function formatPages(pageStart, pageEnd) {
    if (!Number.isFinite(pageStart)) return "";
    return Number.isFinite(pageEnd) && pageEnd !== pageStart ? `pp. ${pageStart}–${pageEnd}` : `p. ${pageStart}`;
}

/**
 * Label of one passage: "(Title, §Section, p. X)", leaving out the parts that are missing.
 * @param {import("./types.js").ChunkPayload} payload
 * @returns {string}
 */
export function passageLabel(payload) {
    const parts = [
        payload.title?.trim(),
        payload.section?.trim() ? `§${payload.section.trim()}` : "",
        formatPages(payload.pageStart, payload.pageEnd),
    ].filter(Boolean);
    return parts.length > 0 ? `(${parts.join(", ")})` : "";
}

/**
 * LEGACY: the 4-bio .txt payload (filePath + paragraphIndex), still used by the old query.js until C1
 * replaces it with pipeline.js. C1 can delete this branch.
 * @param {import("./types.js").LegacyChunkPayload} payload
 * @returns {string}
 */
function formatLegacy(payload) {
    const {filePath, paragraphIndex, text, title, section} = payload;
    const about = [title, section].filter(Boolean).join(" — ");
    return `File: ${filePath} - Paragraph ${paragraphIndex + 1}${about ? ` (${about})` : ""}: ${text}`;
}

/**
 * Build the context string for the answer prompt.
 *
 * @param {Array<{ payload: import("./types.js").ChunkPayload | import("./types.js").LegacyChunkPayload | Record<string, any> }>} chunks
 *   The chunks to send (usually the top FINAL_TOP_K RankedResults), best first. Paper payloads
 *   (ChunkPayload) are numbered; legacy .txt payloads (with `filePath`) keep the old format.
 * @returns {string} One numbered passage per chunk, separated by blank lines.
 */
export function buildContext(chunks) {
    return chunks.map((chunk, i) => {
        const payload = /** @type {any} */ (chunk.payload);
        if (payload.filePath !== undefined && payload.paperId === undefined) return formatLegacy(payload);
        const label = passageLabel(payload);
        const text = neutralizeBracketNumbers(String(payload.text ?? "").trim());
        return `[${i + 1}]${label ? ` ${label}` : ""}\n${text}`;
    }).join("\n\n");
}
