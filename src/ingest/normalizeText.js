// The single text normaliser (PRD C9). The PDF cleaner, chunk character offsets and golden-evidence
// matching all use these functions, so a quote copied from the cleaned text is found again exactly.
// All functions are pure.

/**
 * Single-quote look-alikes -> "'" (curly quotes, low-9, reversed, prime). NFKC runs first, so "´" never
 * reaches this pattern: NFKC turns it into a space plus a combining acute accent.
 */
const SINGLE_QUOTES = /[‘’‚‛′`´]/g;
/**
 * Double-quote look-alikes -> '"' (curly, low-9, reversed, guillemets). NFKC runs first and turns the double
 * prime "″" into two primes, which SINGLE_QUOTES then makes "''" (so it never reaches this pattern).
 */
const DOUBLE_QUOTES = /[“”„‟″«»]/g;
/** Dash look-alikes -> "-" (hyphen, non-breaking hyphen, figure dash, en dash, em dash, bar, minus sign). */
const DASHES = /[‐‑‒–—―−]/g;
/** Invisible characters PDFs leave in text: soft hyphen, zero-width space/joiners, word joiner, BOM. */
const INVISIBLE = /[­​‌‍⁠﻿]/g;
/** Horizontal whitespace other than "\n": spaces, tabs, no-break and other Unicode spaces. */
const HORIZONTAL_SPACE = /[^\S\n]+/g;

/**
 * Normalise text for storage, chunking and matching. Idempotent: normalizeText(normalizeText(x)) === normalizeText(x).
 *
 * - Unicode NFKC (expands ligatures like "ﬁ" -> "fi", full-width forms, etc.)
 * - "\r\n" and "\r" -> "\n"
 * - removes invisible characters (soft hyphen, zero-width spaces, BOM)
 * - unifies quotes to ' and " and every dash variant to "-"
 * - collapses runs of spaces/tabs to one space and trims each line
 * - collapses 3+ newlines to a blank line (2 newlines); trims the whole text
 *
 * Line breaks are kept: the PDF cleaner needs them to find headings and paragraphs. Use matchForm()
 * when comparing text regardless of line breaks.
 *
 * @param {string} text
 * @returns {string}
 */
export function normalizeText(text) {
    return text
        .normalize("NFKC")
        .replace(/\r\n?/g, "\n")
        .replace(INVISIBLE, "")
        .replace(SINGLE_QUOTES, "'")
        .replace(DOUBLE_QUOTES, '"')
        .replace(DASHES, "-")
        .replace(HORIZONTAL_SPACE, " ")
        .replace(/ *\n */g, "\n")
        .replace(/\n{3,}/g, "\n\n")
        .trim();
}

/**
 * Hyphenated terms whose hyphen is real, so a line break after it must not be joined away (PRD §7.5 P5).
 * Matched by adjacent word pairs: "state-of-the-art" protects "state-of", "of-the" and "the-art".
 * Extend this list when B1's spot checks find wrongly joined words.
 */
export const KEEP_HYPHEN_TERMS = Object.freeze([
    "state-of-the-art", "end-to-end", "open-domain", "zero-shot", "few-shot", "one-shot", "fine-tuning",
    "fine-tuned", "fine-tune", "pre-training", "pre-trained", "pre-train", "multi-hop", "multi-task",
    "large-scale", "long-form", "short-form", "in-context", "re-ranking", "re-ranker", "re-rank",
    "self-reflection", "self-rag", "cross-encoder", "bi-encoder", "dual-encoder", "late-interaction",
    "top-k", "real-world", "well-known", "trade-off", "non-parametric", "semi-parametric", "query-focused",
    "knowledge-intensive", "retrieval-augmented", "question-answering", "open-source", "first-stage",
    "high-quality", "low-resource", "out-of-domain", "in-domain", "sentence-level", "token-level",
    "passage-level", "document-level", "multi-vector", "single-vector", "co-training", "co-occurrence",
]);

const KEEP_HYPHEN_PAIRS = new Set(
    KEEP_HYPHEN_TERMS.flatMap((term) => {
        const parts = term.split("-");
        return parts.slice(1).map((right, i) => `${parts[i]}-${right}`);
    })
);

/**
 * Join words split across lines by a hyphen: "retrie-\nval" -> "retrieval" (PRD §7.5 P5).
 * Only lowercase-to-lowercase breaks are joined. Real compounds in KEEP_HYPHEN_TERMS keep their hyphen
 * and lose only the line break: "zero-\nshot" -> "zero-shot". Run it on normalizeText() output.
 *
 * @param {string} text
 * @returns {string}
 */
export function dehyphenate(text) {
    return text.replace(/(\p{L}*\p{Ll})-\n(\p{Ll}\p{L}*)/gu, (_match, left, right) => {
        const pair = `${left.toLowerCase()}-${right.toLowerCase()}`;
        return KEEP_HYPHEN_PAIRS.has(pair) ? `${left}-${right}` : `${left}${right}`;
    });
}

/**
 * Text for comparisons that ignore line breaks: normalizeText(), then every whitespace run (including
 * newlines) becomes one space. Use the same function on both sides of a comparison.
 *
 * @param {string} text
 * @returns {string}
 */
export function matchForm(text) {
    return normalizeText(text).replace(/\s+/g, " ");
}

/**
 * Map an already-normalised text to its match form, keeping track of offsets, so a match found in the
 * match form can be turned back into charStart/charEnd in the original (as golden-evidence resolution needs).
 *
 * `toOriginal[i]` is the offset in `text` of `matchText[i]`; it has one extra final entry equal to
 * `text.length`, so an exclusive end offset maps too. A whitespace run maps to its first character.
 *
 * @param {string} text - Output of normalizeText() (e.g. CleanedPaper.fullText).
 * @returns {{ matchText: string, toOriginal: number[] }}
 */
export function buildMatchIndex(text) {
    let matchText = "";
    const toOriginal = [];
    let inSpace = false;
    for (let i = 0; i < text.length; i++) {
        const ch = text[i];
        if (/\s/.test(ch)) {
            if (!inSpace) {
                matchText += " ";
                toOriginal.push(i);
                inSpace = true;
            }
        } else {
            matchText += ch;
            toOriginal.push(i);
            inSpace = false;
        }
    }
    toOriginal.push(text.length);
    return {matchText, toOriginal};
}
