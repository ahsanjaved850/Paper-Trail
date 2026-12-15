// Paper chunker, chunker id `section_v1` (PRD §7.6, rules K1-K6).
//
// Input: a CleanedPaper (cleanPdfText.js). Its fullText has one paragraph per line, and section headings
// on lines of their own. Output: chunks labelled with their section path ("3 Method › 3.1 Retriever"),
// with page spans and character offsets into fullText, such that fullText.slice(charStart, charEnd) is
// exactly the chunk text (K3).
//
// Heading detection (K1) lives here and is also used by the cleaner, which needs to know heading lines
// to rebuild paragraphs. The PRD's heading patterns match many lines that are not headings in real
// papers: table rows ("40 MS MARCO"), numbered list items ("1. We propose ..."), algorithm lines
// ("4 Internal_Knowledge = ..."), affiliation footnotes ("1 Facebook AI Research, Paris"), table-of-
// contents lines ("B Experimental Details 19") and reference lines ("A. Sharma, ..."). So candidates are
// validated as a sequence: a numbered heading is accepted only if it can follow the current one
// (3.1 -> 3.2, 3.1.1, 4 or 4.1), numbering starts at "1 Introduction", and top-level headings must use
// the paper's own style ("1 Introduction" vs "1. Introduction").
//
// All functions are pure and deterministic (K6).

import {HEADING_MAX_CHARS, MAX_CHUNK_CHARS, MIN_CHUNK_CHARS} from "../config.js";
import {mergeSmallChunks, splitLongText} from "../chunkingDoc.js";
import {pageSpan} from "./cleanPdfText.js";

/** @typedef {import("../types.js").CleanedPaper} CleanedPaper */

/**
 * A detected section heading.
 * @typedef {object} Heading
 * @property {number} line - Index of the heading's first line.
 * @property {number} endLine - Index after its last line (a wrapped heading spans 2 lines in raw PDF text).
 * @property {string} title - The heading text (its lines joined with a space), e.g. "3.1 Problem Formalization".
 * @property {number} level - 1 for top-level sections, 2 for subsections, ...
 * @property {"named" | "numbered" | "roman" | "letter" | "appendix"} kind
 */

/**
 * A heading located in CleanedPaper.fullText (what the cleaner hands to the chunker).
 * @typedef {object} HeadingSpan
 * @property {number} charStart - Offset of the heading line in fullText.
 * @property {number} charEnd - End of the heading line (exclusive).
 * @property {string} title
 * @property {number} level
 */

/**
 * One chunk of a paper, before prepareChunks adds the id, title prefix and payload.
 * @typedef {object} PaperChunk
 * @property {string} text - fullText.slice(charStart, charEnd).
 * @property {string} section - Section path, e.g. "3 Self-RAG › 3.1 Problem Formalization"; "" before the first heading.
 * @property {number} charStart
 * @property {number} charEnd
 * @property {number} pageStart - 1-based.
 * @property {number} pageEnd - 1-based, >= pageStart.
 */

/** Separator between levels of a section path (same as the legacy .txt chunker). */
export const SECTION_SEPARATOR = " › ";
/** Wrapped second lines of a heading are at most this long. */
const CONTINUATION_MAX_CHARS = 60;
/** At most this many wrapped lines are joined to a heading, and the joined title is at most this long. */
const CONTINUATION_MAX_LINES = 2;
const JOINED_HEADING_MAX_CHARS = 120;
/** Only headings at least this long are assumed to wrap in title case (short ones fit on one line). */
const TITLE_CASE_WRAP_MIN_CHARS = 20;
/** A heading that ends in one of these words is certainly cut off: "B Random Distractors in". */
const DANGLING_WORD = /\s(?:a|an|the|of|in|on|for|to|with|and|or|from|by|via|at|as|between|into|over)$/i;
/** A table-of-contents line ends in a page number: "B Experimental Details 19". "4.1 Experiment 1" is a heading. */
const TOC_PAGE_NUMBER = /\s\d{2,3}$/;

// Headings recognised by name (K1), matched against the whole line (case-insensitive, optional final
// period). Matching whole lines only keeps body lines such as "Introduction of X is ..." out.
const NAMED_HEADINGS = new Set([
    "abstract", "introduction", "conclusion", "conclusions", "related work", "related works",
    "acknowledgment", "acknowledgments", "acknowledgement", "acknowledgements", "limitations",
    "ethics statement", "ethical considerations", "broader impact", "broader impacts",
    "reproducibility statement", "supplementary material", "ethical concerns", "research limitations",
    "future work", "discussion",
]);

/**
 * A named heading: a NAMED_HEADINGS entry, or several joined by "&" / "and" ("Broader Impact & Ethical
 * Considerations"), as a whole line with an optional final period.
 * @param {string} line
 * @returns {boolean}
 */
function isNamedHeading(line) {
    const name = line.toLowerCase().replace(/\.$/, "");
    return NAMED_HEADINGS.has(name) || name.split(/\s+(?:&|and)\s+/).every((part) => NAMED_HEADINGS.has(part));
}

/**
 * @param {string} s
 * @returns {boolean} true if every letter is uppercase (and there are at least 3).
 */
function isAllCaps(s) {
    const letters = s.replace(/[^\p{L}]/gu, "");
    return letters.length >= 3 && letters === letters.toUpperCase();
}
/**
 * "Appendix", "APPENDICES", "Appendix B", "Appendix B: Prompts", "Appendix B. Prompts". Not "Appendix A.":
 * that is the end of a wrapped body sentence ("... see\nAppendix A.").
 */
const APPENDIX_HEADING = /^(?:appendix|appendices)(?:\s+[A-Z](?:\s*[:.]\s+\S.*)?)?$/i;
/** RAG's "Appendices for Retrieval-Augmented Generation for": accepted only inside the appendix region. */
const APPENDIX_PREFIX = /^(?:appendix|appendices)\b/i;

const NUMBERED = /^(\d{1,2}(?:\.\d{1,2}){0,3})(\.?)\s+(\S.*)$/;
const ROMAN = /^([IVX]{1,5})\.\s+(\S.*)$/;
const ROMAN_LETTER = /^([A-H])\.\s+(\S.*)$/;
const APPENDIX_LETTER = /^([A-Z])((?:\.\d{1,2}){0,3})(\.?)\s+(\S.*)$/;

/**
 * Checks shared by every numbered or lettered heading title: it starts with a capital letter (K1),
 * is not a sentence, footnote, list item, formula or table-of-contents line.
 * A final period marks a sentence or footnote ("4 Tesla V100 GPUs with 32GB memory."), except in run-in
 * headings ("A.1 REFLECTION TOKENS.", "4.4. Relating retrieval performance to dataset leakage."), which
 * the caller allows with `allowFinalPeriod`; ALL-CAPS titles may always end in one.
 * @param {string} line - The whole line.
 * @param {string} title - The part after the number.
 * @param {number} maxChars
 * @param {boolean} [allowFinalPeriod]
 * @returns {boolean}
 */
function plausibleTitle(line, title, maxChars, allowFinalPeriod = false) {
    const finalPeriodOk = allowFinalPeriod || isAllCaps(title);
    return line.length <= maxChars
        && /^\p{Lu}/u.test(title)
        && /\p{L}{2,}/u.test(title)
        && !/[,;]$/.test(title) // a wrapped list item or sentence
        && (finalPeriodOk ? !/\.\.$/.test(title) : !/\.$/.test(title))
        && !TOC_PAGE_NUMBER.test(title)
        && !/[=<>]/.test(title) // an algorithm or formula line
        && !/\bet al\b/.test(title);
}

/**
 * Is `next` a valid successor of the current heading number `cur`?
 * Valid: a sibling at any level (3.2 -> 3.3, 3.2 -> 4), a first child (3.2 -> 3.2.1), or a new parent's
 * first child when the parent heading itself was not detected (3.2 -> 4.1).
 * With `slack` 1, one missed heading is tolerated: a sibling may skip a number (4.3 -> 4.5) and a first
 * child may be number 2 (A -> A.2). detectHeadings uses this to resynchronise after a miss.
 * @param {number[] | null} cur
 * @param {number[]} next
 * @param {number} [slack]
 * @returns {boolean}
 */
export function isNextNumber(cur, next, slack = 0) {
    if (!cur) return next.every((n) => n === 1);
    const firstOk = (n) => n >= 1 && n <= 1 + slack;
    // First child (or deeper first descendants): cur + [1, 1, ...]
    if (next.length > cur.length && cur.every((n, i) => next[i] === n)
        && firstOk(next[cur.length]) && next.slice(cur.length + 1).every((n) => n === 1)) {
        return true;
    }
    for (let j = 0; j < Math.min(cur.length, next.length); j++) {
        const samePrefix = cur.slice(0, j).every((n, i) => next[i] === n);
        const step = next[j] - cur[j];
        if (samePrefix && step >= 1 && step <= 1 + slack && next.slice(j + 1).every((n) => n === 1)) return true;
    }
    return false;
}

/**
 * @param {string} roman
 * @returns {number}
 */
function romanValue(roman) {
    const values = {I: 1, V: 5, X: 10};
    let total = 0;
    for (let i = 0; i < roman.length; i++) {
        const v = values[roman[i]];
        const nextV = values[roman[i + 1]] ?? 0;
        total += v < nextV ? -v : v;
    }
    return total;
}

/**
 * Parse a line as a heading candidate, ignoring sequence (used to stop heading continuation joining).
 * Appendix-letter shapes ("A Case Study With Open-Domain QA") count only inside the appendix region.
 * @param {string} line
 * @param {number} maxChars
 * @param {boolean} inAppendix
 * @returns {boolean}
 */
function looksLikeHeadingCandidate(line, maxChars, inAppendix) {
    if (isNamedHeading(line) || APPENDIX_HEADING.test(line)) return true;
    const m = NUMBERED.exec(line) ?? (inAppendix ? APPENDIX_LETTER.exec(line) : null) ?? ROMAN.exec(line);
    return Boolean(m) && line.length <= maxChars;
}

/**
 * Should line `next` be joined to the heading `title` as its wrapped next line?
 * ALL-CAPS headings continue in ALL CAPS ("3 SPARSE LEXICAL REPRESENTATIONS FOR" / "FIRST-STAGE RANKING");
 * long title-case headings continue in title case ("3 FLARE: Forward-Looking Active" / "Retrieval
 * Augmented Generation", "4 Why Are Language Models Not Robust" / "to Changes in the Position of Relevant").
 * @param {string} title
 * @param {string} next
 * @param {number} maxChars
 * @param {boolean} inAppendix
 * @returns {boolean}
 */
function isContinuation(title, next, maxChars, inAppendix) {
    if (!next || next.length > CONTINUATION_MAX_CHARS || /[.,;:]$/.test(next) || /\d/.test(next)) return false;
    if (`${title} ${next}`.length > JOINED_HEADING_MAX_CHARS) return false;
    if (looksLikeHeadingCandidate(next, maxChars, inAppendix)) return false;
    const words = next.split(/\s+/);
    // Words only: no formula, code or table fragments ("CRITERIA = {", "WoW CNN / DM").
    if (words.length > 8 || !words.every((w) => /^[\p{L}][\p{L}'&?()\-]*$/u.test(w))) return false;
    const letters = (s) => s.replace(/[^\p{L}]/gu, "");
    if (isAllCaps(title)) return isAllCaps(next);
    // A cut-off heading ("A. Derivation of the gradient with respect to") continues in any case.
    if (DANGLING_WORD.test(title)) return true;
    // The next line starts with a capital, or with a short function word ("to Changes in the ...").
    if (title.length < TITLE_CASE_WRAP_MIN_CHARS || !/^(?:\p{Lu}|\p{Ll}{1,3}\s)/u.test(next)) return false;
    // Short function words ("of", "and", "for", "the") may be lowercase in a title; longer words may not.
    return words.every((w) => !/^\p{Ll}/u.test(w) || letters(w).length < 4);
}

/**
 * Find the section headings in a list of lines (K1). Pure and deterministic.
 *
 * Recognised, in order of precedence:
 * - named headings on a line of their own: Abstract, Introduction, Conclusion(s), Related Work,
 *   Acknowledgments, Limitations, ..., Appendix [X]. Level 1.
 * - numbered headings "3", "3.1", "3.1.2" (with or without a trailing dot), sequence-checked. Numbering
 *   starts at "1 Introduction" (or the first "1 X" if the paper has no numbered Introduction). After a
 *   missed heading, a number one step further on (4.3 -> 4.5) is accepted if its title has no final
 *   period, so one miss does not hide every later heading.
 * - Roman numerals "I. INTRODUCTION", "II. ..." with lettered subsections "A. Naive RAG" (IEEE style, the
 *   RAG Survey), sequence-checked.
 * - appendix letters "A Details", "A.1 Data", "B. Results", sequence-checked, only from `appendixFrom`
 *   on (the cleaner passes the line after the references cut) or after a named Appendix heading.
 *
 * @param {string[]} lines - Trimmed lines.
 * @param {{ appendixFrom?: number, joinContinuations?: boolean, maxChars?: number }} [opts]
 *   `joinContinuations`: join a heading's wrapped second line (raw PDF lines; the cleaned text has
 *   already joined them). `maxChars` defaults to HEADING_MAX_CHARS.
 * @returns {Heading[]} In line order.
 */
export function detectHeadings(lines, {appendixFrom = Infinity, joinContinuations = false, maxChars = HEADING_MAX_CHARS} = {}) {
    // Where arabic numbering starts, and in which style ("1 Introduction" vs "1. Introduction").
    let numberingStart = -1;
    let numberingDot = "";
    let firstOne = -1;
    let firstOneDot = "";
    let romanStart = -1;
    lines.forEach((line, i) => {
        const m = NUMBERED.exec(line);
        if (m && m[1] === "1" && plausibleTitle(line, m[3], maxChars)) {
            if (firstOne === -1) {
                firstOne = i;
                firstOneDot = m[2];
            }
            if (numberingStart === -1 && /^introduction\b/i.test(m[3])) {
                numberingStart = i;
                numberingDot = m[2];
            }
        }
        const r = ROMAN.exec(line);
        if (romanStart === -1 && r && r[1] === "I" && /^introduction\b/i.test(r[2])) romanStart = i;
    });
    if (numberingStart === -1 && firstOne !== -1) {
        numberingStart = firstOne;
        numberingDot = firstOneDot;
    }

    /** @type {Heading[]} */
    const headings = [];
    /** @type {number[] | null} */
    let num = null;
    let roman = 0;
    let romanLetter = 0;
    /** @type {number[] | null} */
    let app = null;
    let inAppendix = false;

    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        if (i >= appendixFrom) inAppendix = true;
        /** @type {Omit<Heading, "line" | "endLine"> | null} */
        let found = null;

        if (line.length <= maxChars && (isNamedHeading(line) || APPENDIX_HEADING.test(line)
            || (inAppendix && APPENDIX_PREFIX.test(line) && !/[.,;:]$/.test(line)))) {
            found = {title: line, level: 1, kind: "named"};
            if (APPENDIX_PREFIX.test(line)) inAppendix = true;
        }

        if (!found && numberingStart !== -1 && i >= numberingStart) {
            const m = NUMBERED.exec(line);
            if (m) {
                const parts = m[1].split(".").map(Number);
                const styleOk = parts.length > 1 || m[2] === numberingDot;
                const strict = isNextNumber(num, parts);
                // Run-in subsection headings may end in a period; footnotes ("4 Tesla ... memory.") are top-level.
                const ok = strict ? plausibleTitle(line, m[3], maxChars, parts.length >= 2)
                    : isNextNumber(num, parts, 1) && plausibleTitle(line, m[3], maxChars);
                if (styleOk && ok) {
                    num = parts;
                    found = {title: line, level: parts.length, kind: "numbered"};
                }
            }
        }

        if (!found && romanStart !== -1 && i >= romanStart) {
            const r = ROMAN.exec(line);
            if (r && plausibleTitle(line, r[2], maxChars) && romanValue(r[1]) === roman + 1) {
                roman += 1;
                romanLetter = 0;
                found = {title: line, level: 1, kind: "roman"};
            } else if (roman > 0) {
                const l = ROMAN_LETTER.exec(line);
                if (l && plausibleTitle(line, l[2], maxChars) && l[1].charCodeAt(0) - 64 === romanLetter + 1) {
                    romanLetter += 1;
                    found = {title: line, level: 2, kind: "letter"};
                }
            }
        }

        if (!found && inAppendix) {
            const a = APPENDIX_LETTER.exec(line);
            if (a) {
                const parts = [a[1].charCodeAt(0) - 64, ...a[2].split(".").filter(Boolean).map(Number)];
                const ok = isNextNumber(app, parts) ? plausibleTitle(line, a[4], maxChars, parts.length >= 2)
                    : isNextNumber(app, parts, 1) && plausibleTitle(line, a[4], maxChars);
                if (ok) {
                    app = parts;
                    found = {title: line, level: parts.length, kind: "appendix"};
                }
            }
        }

        if (found) {
            let endLine = i + 1;
            const exactName = found.kind === "named" && !DANGLING_WORD.test(line);
            while (joinContinuations && !exactName && endLine - i <= CONTINUATION_MAX_LINES
                && isContinuation(found.title, lines[endLine], maxChars, inAppendix)) {
                found.title = `${found.title} ${lines[endLine]}`;
                endLine += 1;
            }
            headings.push({line: i, endLine, ...found});
            i = endLine - 1;
        }
    }
    return headings;
}

/**
 * Section path after each heading: a heading replaces every open heading of its level or deeper.
 * "3 Method" then "3.1 Retriever" -> "3 Method › 3.1 Retriever".
 * @param {Array<{ title: string, level: number }>} headings
 * @returns {string[]} One path per heading, same order.
 */
export function sectionPaths(headings) {
    /** @type {Array<{ title: string, level: number }>} */
    let stack = [];
    return headings.map((h) => {
        stack = stack.filter((s) => s.level < h.level);
        stack.push(h);
        return stack.map((s) => s.title).join(SECTION_SEPARATOR);
    });
}

/**
 * Where splitLongText's piece sits in the block, at or after `from`. Pieces are verbatim substrings of
 * cleaned text; in hand-made text, splitLongText may have turned a run of whitespace between sentences into
 * one space, so a whitespace-tolerant match is the fallback.
 * @param {string} block
 * @param {string} piece
 * @param {number} from
 * @returns {{ start: number, end: number } | null}
 */
function findPiece(block, piece, from) {
    const at = block.indexOf(piece, from);
    if (at !== -1) return {start: at, end: at + piece.length};
    const pattern = piece.split(/\s+/).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("\\s+");
    const re = new RegExp(pattern, "gu");
    re.lastIndex = from;
    const m = re.exec(block);
    return m ? {start: m.index, end: m.index + m[0].length} : null;
}

/**
 * Lines of a text with their offsets.
 * @param {string} text
 * @returns {Array<{ text: string, start: number, end: number }>}
 */
function linesWithOffsets(text) {
    const out = [];
    let start = 0;
    for (const line of text.split("\n")) {
        out.push({text: line, start, end: start + line.length});
        start += line.length + 1;
    }
    return out;
}

/**
 * Split a cleaned paper into section-aware chunks (K1-K6). Pure and deterministic.
 *
 * 1. Each line of fullText is a paragraph or a heading. Headings set the section path of what follows
 *    them and are not chunks themselves (their text is in every chunk's searchText through the section).
 * 2. The paragraphs of each section are packed into balanced chunks of at most maxChunkChars, cut
 *    between paragraphs, or at sentence ends inside a paragraph that is too long (splitLongText).
 * 3. Pieces under minChunkChars are merged with a neighbour from the same section (mergeSmallChunks).
 * 4. A chunk still under minChunkChars (its whole section is that short) is merged across the heading
 *    with the next or previous chunk if the result fits (mergeAcrossHeadings); its section is then the
 *    parts' common path. A small chunk with no neighbour that fits stays small (K2 edge case).
 * 5. Every chunk's text is re-read from fullText by its offsets, so fullText.slice(charStart, charEnd)
 *    === text holds exactly (K3), and its pages come from the cleaner's page map.
 *
 * @param {CleanedPaper & { headings?: HeadingSpan[] }} cleaned - From cleanPdfText(). Without `headings`
 *   (e.g. hand-made text), headings are detected on fullText's lines.
 * @param {{ minChunkChars?: number, maxChunkChars?: number }} [opts] - Limits default to config.js.
 * @returns {PaperChunk[]} Chunks in document order.
 */
export function chunkPaper(cleaned, {minChunkChars = MIN_CHUNK_CHARS, maxChunkChars = MAX_CHUNK_CHARS} = {}) {
    const {fullText, pageStarts} = cleaned;
    const lines = linesWithOffsets(fullText);

    /** @type {Map<number, { title: string, level: number }>} line index -> heading */
    const headingAt = new Map();
    if (cleaned.headings) {
        const lineByStart = new Map(lines.map((l, i) => [l.start, i]));
        for (const h of cleaned.headings) {
            const i = lineByStart.get(h.charStart);
            if (i === undefined || lines[i].end !== h.charEnd) {
                throw new Error(`chunkPaper(${cleaned.paperId}): heading "${h.title}" at ${h.charStart} is not a whole line of fullText.`);
            }
            headingAt.set(i, {title: h.title, level: h.level});
        }
    } else {
        for (const h of detectHeadings(lines.map((l) => l.text))) headingAt.set(h.line, h);
    }
    const ordered = [...headingAt.entries()].sort((a, b) => a[0] - b[0]);
    const paths = sectionPaths(ordered.map(([, h]) => h));
    const pathAt = new Map(ordered.map(([i], k) => [i, paths[k]]));

    // Blocks: the run of paragraph lines between two headings (one section occurrence).
    /** @type {Array<{ section: string, start: number, end: number }>} */
    const blocks = [];
    let section = "";
    /** @type {{ section: string, start: number, end: number } | null} */
    let block = null;
    lines.forEach((line, i) => {
        if (pathAt.has(i)) {
            section = pathAt.get(i);
            block = null;
            return;
        }
        if (line.text.trim() === "") return;
        if (block) block.end = line.end;
        else {
            block = {section, start: line.start, end: line.end};
            blocks.push(block);
        }
    });

    // Pieces: each block packed into balanced chunks of at most maxChunkChars, cut between paragraphs
    // (then sentences) by splitLongText. The pieces are verbatim substrings of the block, found again in
    // order to get exact offsets. `key` makes every block its own merge group, so mergeSmallChunks (which
    // merges equal `section`s) never merges across a heading.
    /** @type {Array<{ text: string, section: string, key: string, charStart: number, charEnd: number }>} */
    const pieces = [];
    blocks.forEach((b, k) => {
        const blockText = fullText.slice(b.start, b.end);
        let cursor = 0;
        for (const piece of splitLongText(blockText, maxChunkChars)) {
            const found = findPiece(blockText, piece, cursor);
            if (!found) throw new Error(`chunkPaper(${cleaned.paperId}): split piece not found in its section "${b.section}".`);
            cursor = found.end;
            const text = blockText.slice(found.start, found.end);
            pieces.push({text, section: b.section, key: `${k}\u0000${b.section}`, charStart: b.start + found.start, charEnd: b.start + found.end});
        }
    });

    const merged = mergeSmallChunks(pieces.map((p) => ({text: p.text, section: p.key})), minChunkChars, maxChunkChars);

    // mergeSmallChunks joins neighbours with "\n" and keeps no offsets: walk the pieces to find which
    // consecutive run of pieces each merged chunk is made of.
    /** @type {Span[]} */
    const spans = [];
    let next = 0;
    for (const m of merged) {
        const first = next;
        let joined = pieces[next].text;
        while (joined !== m.text) {
            next += 1;
            if (next >= pieces.length || joined.length >= m.text.length) {
                throw new Error(`chunkPaper(${cleaned.paperId}): could not map a merged chunk back to its pieces.`);
            }
            joined += "\n" + pieces[next].text;
        }
        const charStart = pieces[first].charStart;
        const charEnd = pieces[next].charEnd;
        next += 1;
        spans.push({charStart, charEnd, parts: [{section: pieces[first].section, chars: charEnd - charStart}]});
    }

    return mergeAcrossHeadings(spans, minChunkChars, maxChunkChars).map((s) => ({
        text: fullText.slice(s.charStart, s.charEnd),
        section: spanSection(s),
        charStart: s.charStart,
        charEnd: s.charEnd,
        ...pageSpan(pageStarts, s.charStart, s.charEnd),
    }));
}

/**
 * A chunk under construction: a range of fullText and the sections it is made of.
 * @typedef {{ charStart: number, charEnd: number, parts: Array<{ section: string, chars: number }> }} Span
 */

/**
 * Section of a chunk made of parts of several sections: their common path ("4 Experimental Setup" for
 * the section's intro plus the start of "4 Experimental Setup › 4.1 Data"), or, if they share nothing,
 * the section of the largest part.
 * @param {Span} span
 * @returns {string}
 */
function spanSection(span) {
    if (span.parts.length === 1) return span.parts[0].section;
    const split = span.parts.map((p) => (p.section ? p.section.split(SECTION_SEPARATOR) : []));
    const common = [];
    for (let level = 0; split.every((s) => level < s.length && s[level] === split[0][level]); level++) {
        common.push(split[0][level]);
    }
    if (common.length > 0) return common.join(SECTION_SEPARATOR);
    return span.parts.reduce((best, p) => (p.chars > best.chars ? p : best)).section;
}

/**
 * Last-resort merge for chunks still under minChars after same-section merging. This happens when a
 * whole section is that short (a section's one-sentence intro before its first subsection, "In this
 * section, we describe ..."; a one-line prompt in an appendix; a short Acknowledgments), or when the last
 * piece of a long section is short and the piece before it is too full to take it. Such a chunk is
 * merged with the next chunk (else the previous one) if the result spans at most maxChars, heading line
 * included; the heading text then stays inside the chunk. A chunk with no neighbour that fits stays small.
 * @param {Span[]} spans
 * @param {number} minChars
 * @param {number} maxChars
 * @returns {Span[]}
 */
function mergeAcrossHeadings(spans, minChars, maxChars) {
    const size = (s) => s.charEnd - s.charStart;
    /** @type {(a: Span, b: Span) => Span} */
    const combine = (a, b) => ({charStart: a.charStart, charEnd: b.charEnd, parts: [...a.parts, ...b.parts]});
    /** @type {Span[]} */
    const out = [];
    for (let i = 0; i < spans.length; i++) {
        let cur = spans[i];
        while (size(cur) < minChars && i + 1 < spans.length && spans[i + 1].charEnd - cur.charStart <= maxChars) {
            i += 1;
            cur = combine(cur, spans[i]);
        }
        const prev = out[out.length - 1];
        if (size(cur) < minChars && prev && cur.charEnd - prev.charStart <= maxChars) {
            out[out.length - 1] = combine(prev, cur);
            continue;
        }
        out.push(cur);
    }
    return out;
}
