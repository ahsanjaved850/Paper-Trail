// Golden evidence resolution and graded relevance (PRD §14.1).
//
// Gold evidence is stored as verbatim quotes, never as chunk ids, so one golden file works for every
// chunker. At eval time:
//   1. resolveQuote(): quote -> char span [charStart, charEnd) in the paper's normalised full text,
//      by EXACT match on the match form (normalizeText + whitespace runs collapsed to one space), so a
//      quote copied across a line break still matches.
//   2. gradeChunk(): each chunk gets a graded relevance against the question's spans:
//      2 if it covers >= REL_FULL_COVERAGE of a span, 1 if >= REL_PARTIAL_COVERAGE or >= REL_PARTIAL_MIN_CHARS
//      characters of it, else 0. The chunk's grade is the maximum over the spans.
// All functions are pure; reading paper text from disk is the caller's job.

import {REL_FULL_COVERAGE, REL_PARTIAL_COVERAGE, REL_PARTIAL_MIN_CHARS} from "../config.js";
import {buildMatchIndex, matchForm} from "../ingest/normalizeText.js";

/** @typedef {import("../types.js").ResolvedEvidence} ResolvedEvidence */
/** @typedef {import("../types.js").GoldenEvidence} GoldenEvidence */
/** @typedef {import("../types.js").ChunkPayload} ChunkPayload */

/**
 * The parts of a chunk that relevance needs. A full ChunkPayload fits.
 * @typedef {{ paperId: string, charStart: number, charEnd: number }} ChunkSpan
 */

/**
 * @typedef {object} QuoteMatch
 * @property {number} charStart - Offset into the paper's full text (inclusive).
 * @property {number} charEnd - Offset into the paper's full text (exclusive).
 * @property {number} occurrences - How many times the quote occurs; the span is the first one.
 */

/**
 * A paper's text prepared for repeated quote lookups. Build it once per paper with indexPaperText().
 * @typedef {{ fullText: string, matchText: string, toOriginal: number[] }} IndexedPaperText
 */

/**
 * Prepare a paper's normalised full text (CleanedPaper.fullText) for quote lookups.
 * @param {string} fullText
 * @returns {IndexedPaperText}
 */
export function indexPaperText(fullText) {
    const {matchText, toOriginal} = buildMatchIndex(fullText);
    return {fullText, matchText, toOriginal};
}

/**
 * Find a quote in a paper's text by exact match on the match form.
 * Returns null if the quote is not found (or is empty after normalisation).
 *
 * @param {string} quote
 * @param {string | IndexedPaperText} paperText - CleanedPaper.fullText, or indexPaperText() of it (faster when reused).
 * @returns {QuoteMatch | null}
 */
export function resolveQuote(quote, paperText) {
    const indexed = typeof paperText === "string" ? indexPaperText(paperText) : paperText;
    const needle = matchForm(quote).trim();
    if (needle === "") return null;

    const first = indexed.matchText.indexOf(needle);
    if (first === -1) return null;

    let occurrences = 1;
    for (let at = indexed.matchText.indexOf(needle, first + 1); at !== -1; at = indexed.matchText.indexOf(needle, at + 1)) {
        occurrences++;
    }

    // The needle starts and ends with a non-space character, so both ends map to real characters.
    const charStart = indexed.toOriginal[first];
    const charEnd = indexed.toOriginal[first + needle.length - 1] + 1;
    return {charStart, charEnd, occurrences};
}

/**
 * Resolve every evidence quote of one golden question.
 *
 * @param {GoldenEvidence[]} evidence
 * @param {(paperId: string) => string | IndexedPaperText | null | undefined} getPaperText
 *   Returns the paper's normalised full text, or null/undefined if the paper is unknown.
 * @returns {{ resolved: ResolvedEvidence[], failures: { index: number, paperId: string, quote: string, reason: "unknown_paper" | "not_found" }[] }}
 */
export function resolveEvidence(evidence, getPaperText) {
    /** @type {ResolvedEvidence[]} */
    const resolved = [];
    const failures = [];
    evidence.forEach((item, index) => {
        const text = getPaperText(item.paper_id);
        if (text == null) {
            failures.push({index, paperId: item.paper_id, quote: item.quote, reason: "unknown_paper"});
            return;
        }
        const match = resolveQuote(item.quote, text);
        if (!match) {
            failures.push({index, paperId: item.paper_id, quote: item.quote, reason: "not_found"});
            return;
        }
        resolved.push({
            paperId: item.paper_id,
            quote: item.quote,
            required: item.required,
            charStart: match.charStart,
            charEnd: match.charEnd,
        });
    });
    return {resolved, failures};
}

/**
 * Characters of `span` that `chunk` covers (0 if they are from different papers).
 * @param {ChunkSpan} chunk
 * @param {{ paperId: string, charStart: number, charEnd: number }} span
 * @returns {number}
 */
export function overlapChars(chunk, span) {
    if (chunk.paperId !== span.paperId) return 0;
    return Math.max(0, Math.min(chunk.charEnd, span.charEnd) - Math.max(chunk.charStart, span.charStart));
}

/**
 * Graded relevance of one chunk to one evidence span (PRD §14.1): 2, 1 or 0.
 * @param {ChunkSpan} chunk
 * @param {{ paperId: string, charStart: number, charEnd: number }} span
 * @returns {0 | 1 | 2}
 */
export function gradeAgainstSpan(chunk, span) {
    const spanLength = span.charEnd - span.charStart;
    if (spanLength <= 0) return 0;
    const overlap = overlapChars(chunk, span);
    if (overlap === 0) return 0;
    const coverage = overlap / spanLength;
    if (coverage >= REL_FULL_COVERAGE) return 2;
    if (coverage >= REL_PARTIAL_COVERAGE || overlap >= REL_PARTIAL_MIN_CHARS) return 1;
    return 0;
}

/**
 * Graded relevance of a chunk to a question: the maximum over the question's spans.
 * @param {ChunkSpan} chunk
 * @param {ResolvedEvidence[]} spans
 * @returns {0 | 1 | 2}
 */
export function gradeChunk(chunk, spans) {
    /** @type {0 | 1 | 2} */
    let best = 0;
    for (const span of spans) {
        const grade = gradeAgainstSpan(chunk, span);
        if (grade > best) best = grade;
        if (best === 2) break;
    }
    return best;
}

/**
 * For each span, whether the chunk covers it (grade >= 1 against that span). Used by evidence recall.
 * @param {ChunkSpan} chunk
 * @param {ResolvedEvidence[]} spans
 * @returns {boolean[]}
 */
export function spansCovered(chunk, spans) {
    return spans.map((span) => gradeAgainstSpan(chunk, span) >= 1);
}
