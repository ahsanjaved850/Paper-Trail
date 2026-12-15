/**
 * Format retrieved chunks into one context string for the LLM prompt.
 * Each chunk is labelled with its file path and 1-based paragraph number so the model can cite it,
 * plus the document title and section (when known) so it knows who and what the chunk is about.
 *
 * @param {Array<{ payload: Record<string, any> }>} chunks - Chunks to include, in order; each payload has
 *   `filePath`, `paragraphIndex` and `text`, and (since prepareChunks) `title` and `section`.
 * @returns {string} The chunks joined with blank lines.
 */
export function buildContext(chunks) {
    return chunks.map((chunk) => {
        const { filePath, paragraphIndex, text, title, section } = chunk.payload;
        const about = [title, section].filter(Boolean).join(" — ");
        return `File: ${filePath} - Paragraph ${paragraphIndex + 1}${about ? ` (${about})` : ""}: ${text}`;
    }).join("\n\n");
}

// Paragraph numbers are each chunk's real position in its file (paragraphIndex + 1), not its rank in the list:
//  `File: src/docs/altman.txt - Paragraph 2 (Sam Altman): Altman attended Stanford University for two years.....`
//  `File: src/docs/jason.txt - Paragraph 26 (Jason Statham — Personal life): Statham has been in a relationship with ... He holds a black belt in karate.`
//  `File: src/docs/musk.txt - Paragraph 11 (Elon Musk — Education): Musk arrived in Canada in June 1989.....`
