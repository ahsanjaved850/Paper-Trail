import {CAPTION_MAX_CHARS, HEADING_MAX_CHARS, MAX_CHUNK_CHARS, MAX_HEADER_LINES, MIN_CHUNK_CHARS} from "./config.js";

/**
 * @typedef {{ text: string, section: string | null }} Chunk
 * @typedef {{
 *   subjectNames?: string[],
 *   headingMaxChars?: number,
 *   captionMaxChars?: number,
 *   maxHeaderLines?: number,
 *   minChunkChars?: number,
 *   maxChunkChars?: number,
 * }} ChunkingOptions
 * @typedef {{ type: "heading" | "caption" | "text", line: string }} Line
 */

const YEAR = /\b(1[89]|20)\d\d\b/;

/**
 * Could this line be a heading or an image caption? Short, no tab (tables use tabs), not a quote
 * attribution ("— Magic Johnson"), and no sentence-ending punctuation (a caption may end in ".").
 */
function isHeaderCandidate(line, headingMaxChars) {
    return line.length > 0
        && line.length <= headingMaxChars
        && !line.includes("\t")
        && !/^[—–-]/.test(line)
        && !/[!?:;,"”'’]$/.test(line);
}

/**
 * Tell an image caption ("Statham in 2007", "Altman at TED in 2025") from a section heading
 * ("Personal life", "2011–2015: Commercial expansion", "Return to the NBA (1995)").
 * Wikipedia headings never end in a full stop, rarely name the article's subject, and keep
 * years in parentheses or before a colon; captions usually name the subject or end in a bare year.
 */
function isCaption(line, subjectNames) {
    const lower = line.toLowerCase();
    const words = lower.split(/\s+/);
    if (line.endsWith(".") && words.length >= 3) {
        return true; // "Jordan preparing to shoot a free throw in 1997." (but not the heading "X Corp.")
    }
    const namesSubject = words.some((word) => subjectNames.some((name) => !name.includes(" ") && word.startsWith(name)));
    if (namesSubject && words.length >= 3) {
        return true;
    }
    return YEAR.test(line.replace(/\([^)]*\)/g, "")) && !line.includes(":");
}

/**
 * Label the lines of one paragraph as heading, caption or text.
 *
 * - Header lines at the start of a paragraph followed by a body ("Personal life\nStatham has been ..."):
 *   headings label the body, captions ("Statham in 2007") are image captions.
 * - A paragraph of a few short lines and nothing else ("Career\n2000–2010: Rise to prominence"):
 *   headings, but anything that looks like a caption is kept as text (it is usually a list item).
 * - A long run of short lines is a list or table: all text.
 * - A longer caption ("Musk explaining Starship capabilities to leaders of ...", up to captionMaxChars)
 *   only counts when exactly one line, the body, follows the header lines. Prose paragraphs are a single
 *   line in these documents, so this never catches a sentence from a list or a table.
 *
 * A lone line equal to the document's subject (an infobox title like "Michael Jordan") is dropped.
 *
 * @returns {Line[]}
 */
function classifyLines(paragraph, subjectNames, headingMaxChars, captionMaxChars, maxHeaderLines) {
    const lines = paragraph.split("\n").map((line) => line.trim())
        .filter((line) => line.length > 0 && !subjectNames.includes(line.toLowerCase()));
    const isShort = (line) => isHeaderCandidate(line, headingMaxChars);
    const isLongCaption = (line) => line.length <= captionMaxChars && isHeaderCandidate(line, captionMaxChars) && isCaption(line, subjectNames);

    let headerCount = 0;
    while (headerCount < lines.length && isShort(lines[headerCount])) {
        headerCount++;
    }
    let withLongCaptions = 0;
    while (withLongCaptions < lines.length - 1 && (isShort(lines[withLongCaptions]) || isLongCaption(lines[withLongCaptions]))) {
        withLongCaptions++;
    }
    if (withLongCaptions > headerCount && withLongCaptions === lines.length - 1) {
        headerCount = withLongCaptions;
    }
    const allShort = headerCount === lines.length;

    if (headerCount === 0 || headerCount > maxHeaderLines) {
        return lines.map((line) => ({ type: "text", line }));
    }
    const captionAt = (i) => i < headerCount && !allShort && isCaption(lines[i], subjectNames);
    return lines.map((line, i) => {
        if (i >= headerCount) {
            return { type: "text", line };
        }
        if (isCaption(line, subjectNames)) {
            return { type: allShort ? "text" : "caption", line };
        }
        // Image alt text sits between a heading and its caption: "Education / An ornate school building /
        // Musk graduated from ...". Sub-headings in that spot carry years: "Early NBA years (1984–1987)".
        if (i > 0 && captionAt(i + 1) && !captionAt(i - 1) && !/\d/.test(line)) {
            return { type: "caption", line };
        }
        return { type: "heading", line };
    });
}

/**
 * Split text that is too long into pieces of at most `maxChars`, breaking at line ends first
 * (tables, lists) and then at sentence ends. Pieces are balanced in size, so the last one isn't tiny.
 * Pure function.
 *
 * @param {string} text
 * @param {number} maxChars
 * @returns {string[]} The pieces, in order (just `[text]` if it already fits).
 */
export function splitLongText(text, maxChars) {
    if (text.length <= maxChars) {
        return [text];
    }
    // Units we can cut between, each with the separator that preceded it in the text.
    // A full stop after a single capital ("U.S.") or a common abbreviation is not a sentence end.
    const SENTENCE_END = /(?<=(?<!\b(?:[A-Z]|Mr|Mrs|Ms|Dr|Jr|Sr|St|Inc|Co|Ltd|vs|No))[.!?]["”’)]?)\s+(?=["“(]?[\p{Lu}\d])/u;
    /** @type {Array<{ sep: string, unit: string }>} */
    const units = [];
    for (const line of text.split("\n")) {
        const sentences = line.length <= maxChars ? [line] : line.split(SENTENCE_END).flatMap((s) => hardSplit(s, maxChars));
        sentences.forEach((unit, i) => units.push({ sep: i === 0 ? "\n" : " ", unit }));
    }

    const target = Math.ceil(text.length / Math.ceil(text.length / maxChars));
    const pieces = [];
    let current = "";
    for (const { sep, unit } of units) {
        if (current === "") {
            current = unit;
        } else if (current.length >= target || current.length + sep.length + unit.length > maxChars) {
            pieces.push(current);
            current = unit;
        } else {
            current += sep + unit;
        }
    }
    if (current !== "") {
        pieces.push(current);
    }
    return pieces;
}

/** Last resort for a single sentence longer than maxChars: cut at the last space before the limit. */
function hardSplit(sentence, maxChars) {
    const out = [];
    let rest = sentence;
    while (rest.length > maxChars) {
        const space = rest.lastIndexOf(" ", maxChars);
        const at = space > maxChars / 2 ? space : maxChars;
        out.push(rest.slice(0, at).trim());
        rest = rest.slice(at).trim();
    }
    if (rest) {
        out.push(rest);
    }
    return out;
}

/**
 * Merge chunks shorter than `minChars` into a neighbour from the same section: the previous
 * chunk if the result fits in `maxChars`, otherwise the next one. A small chunk with no
 * neighbour that fits is kept as it is. Pure function.
 *
 * @param {Chunk[]} chunks
 * @param {number} minChars
 * @param {number} maxChars
 * @returns {Chunk[]}
 */
export function mergeSmallChunks(chunks, minChars, maxChars) {
    const pending = chunks.map((chunk) => ({ ...chunk }));
    /** @type {Chunk[]} */
    const out = [];
    for (let i = 0; i < pending.length; i++) {
        const chunk = pending[i];
        const prev = out[out.length - 1];
        const next = pending[i + 1];
        if (chunk.text.length < minChars) {
            if (prev && prev.section === chunk.section && prev.text.length + 1 + chunk.text.length <= maxChars) {
                prev.text += "\n" + chunk.text;
                continue;
            }
            if (next && next.section === chunk.section && chunk.text.length + 1 + next.text.length <= maxChars) {
                next.text = chunk.text + "\n" + next.text;
                continue;
            }
        }
        out.push(chunk);
    }
    return out;
}

/**
 * Split a cleaned document into chunks, each tagged with the section heading it sits under.
 * Pure function: the same text and options always give the same chunks.
 *
 * 1. Paragraphs are separated by blank lines.
 * 2. Heading lines ("Personal life", "College career") become the `section` of the text after
 *    them instead of chunks of their own. Headings in a row are joined:
 *    "Career › 2000–2010: Rise to prominence". Image captions above a paragraph are dropped.
 * 3. Chunks over `maxChunkChars` are split at line or sentence boundaries.
 * 4. Chunks under `minChunkChars` are merged with a neighbour from the same section.
 *
 * @param {string} text - Document text, ideally already passed through cleanText.
 * @param {ChunkingOptions} [options] - `subjectNames`: lowercase names of the document's subject
 *   (e.g. ["jason statham", "jason", "statham"]), used to recognise captions. Limits default to config.js.
 * @returns {Chunk[]} Chunks in document order.
 */
export function chunkingDoc(text, options = {}) {
    const {
        subjectNames = [],
        headingMaxChars = HEADING_MAX_CHARS,
        captionMaxChars = CAPTION_MAX_CHARS,
        maxHeaderLines = MAX_HEADER_LINES,
        minChunkChars = MIN_CHUNK_CHARS,
        maxChunkChars = MAX_CHUNK_CHARS,
    } = options;

    /** @type {Chunk[]} */
    const chunks = [];
    /** @type {string | null} */
    let section = null;
    let afterHeading = false; // true while no text has followed the last heading
    /** @type {string[]} */
    let textLines = [];

    const flush = () => {
        if (textLines.length > 0) {
            for (const piece of splitLongText(textLines.join("\n"), maxChunkChars)) {
                chunks.push({ text: piece, section });
            }
            textLines = [];
        }
    };

    for (const paragraph of text.trim().split(/\n\s*\n/)) {
        for (const { type, line } of classifyLines(paragraph, subjectNames, headingMaxChars, captionMaxChars, maxHeaderLines)) {
            if (type === "heading") {
                flush();
                section = afterHeading && section ? `${section} › ${line}` : line;
                afterHeading = true;
            } else if (type === "text") {
                textLines.push(line);
                afterHeading = false;
            }
            // captions are dropped
        }
        flush(); // each paragraph is its own chunk (before merging)
    }

    return mergeSmallChunks(chunks, minChunkChars, maxChunkChars);
}
