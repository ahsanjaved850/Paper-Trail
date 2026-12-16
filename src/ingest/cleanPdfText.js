// PDF text cleaning (PRD §7.5, rules P1-P8). Per-page text from loadPdf() in, one normalised full text
// out, with a char -> page map. Every character offset in chunks (chunkPaper.js) and golden evidence
// (eval/resolveEvidence.js) refers to the `fullText` this file returns, and data/text/<paperId>.txt holds
// exactly that string.
//
// What unpdf gives us (checked on all 20 papers): one line per printed text row, no blank lines between
// paragraphs, two-column pages already in reading order, ligatures already expanded. So paragraphs are
// rebuilt here (P6): a paragraph ends at a heading, before a caption or bullet, or after a line that ends
// a sentence and is clearly shorter than the page's typical line.
//
// Output format: one paragraph per line ("\n" between paragraphs, soft line breaks joined with a space),
// headings on lines of their own. The result is already in normalizeText() form.
//
// All functions are pure.

import {KEEP_APPENDICES} from "../config.js";
import {dehyphenate, normalizeText} from "./normalizeText.js";
import {detectHeadings} from "./chunkPaper.js";

/** @typedef {import("../types.js").PageText} PageText */
/** @typedef {import("../types.js").CleanedPaper} CleanedPaper */
/** @typedef {import("./chunkPaper.js").HeadingSpan} HeadingSpan */

/**
 * Counts of what the cleaner removed or joined, by rule.
 * @typedef {object} RemovedCounts
 * @property {number} stamps - P2: arXiv side stamps.
 * @property {number} pageNumbers - P3: lines holding only a number (page numbers, figure axis ticks).
 * @property {number} runningHeaders - P4: repeated header/footer lines (and header text glued to a page's first line).
 * @property {number} referenceLines - P7: lines cut from the References heading to the appendix (or the end).
 * @property {number} appendixLines - P7: appendix lines cut because keepAppendices is false.
 * @property {number} hyphenationsJoined - P5: words re-joined across a line break.
 * @property {number} lines - Total lines removed (stamps + pageNumbers + runningHeaders + referenceLines + appendixLines).
 */

/**
 * The cleaner's result: CleanedPaper (types.js) plus what the chunker and the stats need.
 * @typedef {CleanedPaper & {
 *   removed: RemovedCounts,
 *   appendixFound: boolean,
 *   headings: HeadingSpan[],
 *   pages: number,
 * }} CleanedPaperResult
 */

/** P2: the arXiv side stamp, e.g. "arXiv:2310.11511v1 [cs.CL] 17 Oct 2023". */
export const ARXIV_STAMP = /^arXiv:\d{4}\.\d{4,5}v\d+ ?\[[^\]]+\].*$/;
/** P3: a line holding only a number. */
const NUMBER_ONLY = /^\d+(?:\.\d+)?$/;
/** P7: the References heading (optionally numbered: "7 References", "VIII. REFERENCES"). */
export const REFERENCES_HEADING = /^(?:\d{1,2}\.?\s+|[IVX]{1,5}\.\s+)?(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY)$/;
/** P4: a header or footer is looked for among this many lines at the top and at the bottom of each page. */
const HEADER_EDGE_LINES = 3;
/** P4: a header line must be on more than this share of the pages... */
const HEADER_MIN_SHARE = 0.5;
/** ...and on at least this many pages, so short papers don't lose real lines. */
const HEADER_MIN_PAGES = 3;
/** P4: header text glued to the next line ("Preprint.Step 1: ...") is stripped only if at least this long. */
const HEADER_PREFIX_MIN_CHARS = 8;
/** P6: a sentence-final line shorter than this share of the page's typical line length ends a paragraph. */
const SHORT_LINE_RATIO = 0.8;
/** P6: lines that start a new paragraph: figure/table captions and bullets. */
const PARAGRAPH_START = /^(?:(?:Figure|Fig\.|Table|Algorithm|Listing)\s*\d+\s*[:.|]|[•◦▪●∙·*]\s?)/;
/**
 * A caption written "Table 3." (not "Table 3:") is also how a wrapped sentence can continue ("... are
 * presented in" / "Table 3. Interestingly ..."), so it starts a paragraph only after a sentence end.
 */
const WEAK_CAPTION_START = /^(?:Figure|Fig\.|Table|Algorithm|Listing)\s*\d+\s*\./;
/** P6: a line that ends a sentence ("... models.", "... models.1" with a footnote mark, "(see Table 2).") */
const SENTENCE_END = /[.!?:]["')\]]?\d{0,2}$/;
/** IEEE-style inline abstract: "Abstract-Large Language Models ..." (normalizeText turns the em dash into "-"). */
const INLINE_ABSTRACT = /^(Abstract|ABSTRACT)\s*[-:.]\s*(\p{Lu}.*)$/u;
/**
 * A line-final dash that is not a hyphen (figure dash, en/em dash, bar, minus sign). normalizeText() folds
 * it into "-", after which it would look like a hyphenation break ("trade-off—" + "providing" must not
 * become "trade-offproviding"). It is replaced by DASH_MARK before normalising and restored after.
 */
const LINE_FINAL_DASH = /[\u2012-\u2015\u2212][ \t]*(?=\r?\n|$)/g;
/** Private-use character: survives NFKC and normalizeText unchanged, and never occurs in arXiv text. */
const DASH_MARK = "\uE000";
/**
 * C0/C1 control characters some PDFs leave in extracted text (NUL, U+0002 where a "×" glyph was, U+0093...).
 * They make data/text files look binary to grep; each becomes a space.
 */
const CONTROL_CHARS = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F]/g;
/** A suspended hyphen: "pre-" + "and post-training", "20-" + "to 30-shot". The space stays. */
const SUSPENDED_HYPHEN_NEXT = /^(?:and|or|nor|to|vs\.?)\s/;
/** A line that is part of a reference entry: a year, "et al", a venue, an arXiv id, a URL or DOI. */
const REFERENCE_LIKE = /\b(?:19|20)\d\d[a-z]?\b|\bet al\b|\bIn (?:Proceedings|[A-Z]{2,})|\barXiv\b|https?:\/\/|\bdoi\b/;

/**
 * Key for comparing header candidates across pages: digits are masked, so "Published in TMLR (08/2022)"
 * and page-numbered running heads match on every page.
 * @param {string} line
 * @returns {string}
 */
function headerKey(line) {
    return line.replace(/\d+/g, "#");
}

/**
 * Key for matching a line against the paper's title: lowercase letters and digits only, so case,
 * spacing and punctuation differences ("SELF-RAG:" vs "Self-RAG:") don't matter.
 * @param {string} text
 * @returns {string}
 */
function titleMatchKey(text) {
    return normalizeText(text ?? "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "");
}

/**
 * P4: lines repeated near the top or bottom of more than half the pages.
 * @param {string[][]} pageLines - Lines per page (already without stamps and number-only lines).
 * @returns {Set<string>} Header keys (see headerKey).
 */
export function findRunningHeaders(pageLines) {
    const counts = new Map();
    for (const lines of pageLines) {
        const edge = new Set([...lines.slice(0, HEADER_EDGE_LINES), ...lines.slice(-HEADER_EDGE_LINES)].map(headerKey));
        for (const key of edge) counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    const minPages = Math.max(HEADER_MIN_PAGES, Math.floor(pageLines.length * HEADER_MIN_SHARE) + 1);
    return new Set([...counts].filter(([key, n]) => n >= minPages && key.replace(/[#\s]/g, "").length >= 4).map(([key]) => key));
}

/**
 * Is this line (after the references) the first line of the appendices? "Appendix", "APPENDIX",
 * "Appendices for ...", "A Distant Supervision", "A. Datasets", "A.1 MMLU". Reference lines that look
 * similar are rejected: "A. Sharma, ...", "A. Vaswani, N. Shazeer, ..." (commas, initials), a wrapped
 * title "A Heterogenous Benchmark for Zero-shot Eval-" (ends in a hyphen), anything with a year, and an
 * "A <Title>" line whose next line continues a reference (lowercase start, year, venue, URL).
 * @param {string} line
 * @param {string} [next] - The line after it.
 * @returns {boolean}
 */
export function isAppendixStart(line, next = "") {
    if (line.length > 80) return false;
    if (/^(?:appendix|appendices)\b/i.test(line)) return !/[,;]$/.test(line);
    // A wrapped reference title ("A Large Annotated Corpus for Learning Natural Language" / "Inference. In
    // EMNLP.") continues with more reference text; an appendix heading is followed by body text.
    if (/^\p{Ll}/u.test(next) || REFERENCE_LIKE.test(next)) return false;
    const m = /^A(?:\.1)*\.?\s+(\S.*)$/.exec(line);
    if (!m) return false;
    const title = m[1];
    return /^\p{Lu}/u.test(title)
        && !/^\p{Lu}\./u.test(title) // initials: "A. B. Smith"
        && !/[,;:.\-]$/.test(title)
        && !line.includes(",")
        && !/\bet al\b/.test(title)
        && !/\b(?:19|20)\d\d\b/.test(title);
}

/**
 * Page (1-based) of the character at `offset` in fullText (P8).
 * Pages left empty by cleaning share their start with the next page, so they are never returned.
 * @param {number[]} pageStarts - CleanedPaper.pageStarts.
 * @param {number} offset
 * @returns {number}
 */
export function pageOf(pageStarts, offset) {
    let lo = 0;
    let hi = pageStarts.length - 1;
    // Last index whose start is <= offset.
    while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (pageStarts[mid] <= offset) lo = mid;
        else hi = mid - 1;
    }
    return lo + 1;
}

/**
 * Pages spanned by fullText.slice(charStart, charEnd).
 * @param {number[]} pageStarts
 * @param {number} charStart
 * @param {number} charEnd - Exclusive.
 * @returns {{ pageStart: number, pageEnd: number }}
 */
export function pageSpan(pageStarts, charStart, charEnd) {
    return {pageStart: pageOf(pageStarts, charStart), pageEnd: pageOf(pageStarts, Math.max(charStart, charEnd - 1))};
}

/**
 * The 80th-percentile line length of a page: the width of a full line of body text.
 * @param {string[]} lines
 * @returns {number}
 */
function typicalLineLength(lines) {
    const lengths = lines.map((l) => l.length).filter((n) => n >= 15).sort((a, b) => a - b);
    if (lengths.length === 0) return 30;
    return Math.max(30, lengths[Math.floor(lengths.length * 0.8)] ?? lengths[lengths.length - 1]);
}

/**
 * Words seen in a paper, used to decide line-end hyphens (P5) from the paper itself.
 * @typedef {{ words: Set<string>, pairs: Set<string> }} Vocabulary
 */

/**
 * Collect the paper's words (lowercased) and the adjacent pairs inside its hyphenated words
 * ("sequence-to-sequence" gives "sequence-to" and "to-sequence"), skipping each line's last word when it
 * ends in a hyphen (that is the broken word being decided).
 * @param {string[]} lines
 * @returns {Vocabulary}
 */
export function buildVocabulary(lines) {
    const words = new Set();
    const pairs = new Set();
    for (const line of lines) {
        const body = line.replace(/[\p{L}\p{N}-]*-$/u, "").toLowerCase();
        for (const token of body.match(/[\p{L}\p{N}]+(?:-[\p{L}\p{N}]+)*/gu) ?? []) {
            const parts = token.split("-");
            for (const part of parts) words.add(part);
            for (let i = 1; i < parts.length; i++) pairs.add(`${parts[i - 1]}-${parts[i]}`);
        }
    }
    return {words, pairs};
}

/**
 * Fallback evidence for P5 when the paper itself gives none: halves that form compounds, not syllables.
 * Kept short on purpose: a prefix such as "inter" or "pre" also starts ordinary words ("inter-esting").
 */
const COMPOUND_PREFIXES = new Set(["cross", "self", "multi", "non", "semi"]);
const COMPOUND_SUFFIXES = new Set([
    "based", "level", "specific", "aware", "augmented", "oriented", "wise", "free", "related", "style",
    "scale", "grained", "tuned", "tuning", "trained", "training", "centric", "agnostic", "driven",
    "enhanced", "intensive", "domain", "document", "answer", "encoder", "decoder", "only",
]);

/**
 * Decide a word broken at a line-end hyphen, "left-" + "right" (P5). The PRD rule joins lowercase breaks
 * with an allow-list of real compounds; LaTeX also breaks real compounds at their own hyphen, so the
 * paper's own text decides first:
 *   1. allow-listed compound (KEEP_HYPHEN_TERMS) or "left-right" seen elsewhere in the paper -> keep the hyphen;
 *   2. "leftright" seen elsewhere -> join ("Col-" + "BERT" -> "ColBERT", "retrie-" + "val" -> "retrieval");
 *   3. otherwise: lowercase on both sides -> keep the hyphen if both halves are words of the paper, or
 *      one half is a compound prefix/suffix ("cross-" + "attention", "embedding-" + "based"), else join
 *      (a syllable break: "computa-" + "tion"); a capital or digit on either side -> keep the hyphen
 *      ("Self-" + "RAG", "U-" + "shaped", "GPT-" + "4", "72-" + "83").
 * @param {string} left - The word part before the hyphen (letters and digits).
 * @param {string} right - The word part at the start of the next line.
 * @param {Vocabulary} [vocab]
 * @returns {"join" | "keep"}
 */
export function decideHyphen(left, right, vocab = {words: new Set(), pairs: new Set()}) {
    const l = left.toLowerCase();
    const r = right.toLowerCase();
    const lower = /\p{Ll}$/u.test(left) && /^\p{Ll}/u.test(right);
    if (lower && dehyphenate(`${left}-\n${right}`) === `${left}-${right}`) return "keep";
    if (vocab.pairs.has(`${l}-${r}`)) return "keep";
    if (vocab.words.has(l + r)) return "join";
    if (!lower) return "keep";
    if (COMPOUND_PREFIXES.has(l) || COMPOUND_SUFFIXES.has(r)) return "keep";
    return l.length >= 3 && r.length >= 3 && vocab.words.has(l) && vocab.words.has(r) ? "keep" : "join";
}

/**
 * Join line `b` to the end of paragraph text `a` (P5, P6). A line-end hyphen inside a word is decided by
 * decideHyphen(); a real dash, a suspended hyphen ("pre-" + "and post-") and a URL broken across lines are
 * handled first; otherwise the soft line break becomes a space.
 * @param {string} a
 * @param {string} b
 * @param {boolean} [dashEnd] - `a` ends in a real dash (not a hyphen) in the PDF.
 * @param {Vocabulary} [vocab]
 * @returns {{ text: string, dehyphenated: boolean }}
 */
function joinSoftBreak(a, b, dashEnd = false, vocab = undefined) {
    // A real dash at the line end (see LINE_FINAL_DASH): joined as normalizeText would print the unbroken
    // text ("trade-off—providing" -> "trade-off-providing"; a spaced " —" keeps its space).
    if (dashEnd) return {text: / -$/.test(a) ? `${a} ${b}` : a + b, dehyphenated: false};
    if (/-$/.test(a) && SUSPENDED_HYPHEN_NEXT.test(b)) return {text: `${a} ${b}`, dehyphenated: false};
    // A URL broken across lines: "https:" + "//github.com/x", "https://github." + "com/x".
    const lastToken = /\S+$/.exec(a)?.[0] ?? "";
    if (/^(?:https?:|www\.)/.test(lastToken) && /^[\w/#?=&%~.-]/.test(b) && !(/\.$/.test(lastToken) && /^\p{Lu}/u.test(b))) {
        return {text: a + b, dehyphenated: false};
    }
    const left = /([\p{L}\p{N}]+)-$/u.exec(a);
    const right = /^([\p{L}\p{N}]+)/u.exec(b);
    if (left && right) {
        // A break after a compound's own internal hyphen ("sequence-to-" + "sequence") or between digits
        // (a range: "72-" + "83%") keeps the hyphen.
        const inCompound = /[\p{L}\p{N}]-[\p{L}\p{N}]+-$/u.test(a);
        const digits = /^\d+$/.test(left[1]) && /^\d/.test(right[1]);
        if (!inCompound && !digits && decideHyphen(left[1], right[1], vocab) === "join") {
            return {text: a.slice(0, -1) + b, dehyphenated: true};
        }
        return {text: a + b, dehyphenated: false};
    }
    return {text: `${a} ${b}`, dehyphenated: false};
}

/**
 * Clean one paper's per-page text (PRD §7.5).
 *
 * - P1 NFKC and the rest of normalizeText() (quotes, dashes, invisible characters, whitespace), per page.
 * - P2 drop the arXiv side stamp.  P3 drop lines holding only a number.
 * - P4 drop running headers and footers: a line (digits masked) among the top or bottom 3 lines of more
 *   than 50% of the pages (at least 3). Header text glued to a page's first line is stripped too.
 *   Exception: on page 1, a header line that is the paper's own title (opts.title; compared ignoring case,
 *   spaces and punctuation) is kept once, because papers such as REALM repeat the title as the running head.
 * - P7 cut from the last References heading to the first appendix heading after it (or to the end; or
 *   to the end anyway when keepAppendices is false).
 * - Headings are detected (chunkPaper.detectHeadings) and kept on lines of their own.
 * - P5 de-hyphenate and P6 join soft line breaks into one line per paragraph.
 * - P8 pageStarts[i] is the offset where page i+1 starts in fullText; use pageOf().
 *
 * @param {Array<PageText | string>} pages - From loadPdf(), in page order.
 * @param {{ paperId?: string, title?: string, keepAppendices?: boolean }} [opts]
 * @returns {CleanedPaperResult}
 */
export function cleanPdfText(pages, {paperId = "", title = "", keepAppendices = KEEP_APPENDICES} = {}) {
    /** @type {RemovedCounts} */
    const removed = {stamps: 0, pageNumbers: 0, runningHeaders: 0, referenceLines: 0, appendixLines: 0, hyphenationsJoined: 0, lines: 0};

    // P1-P3, per page. Control characters become spaces; line-final real dashes are marked (DASH_MARK).
    const pageLines = pages.map((p) => {
        const raw = (typeof p === "string" ? p : p.text) ?? "";
        const text = raw.replace(/\uE000/g, "").replace(CONTROL_CHARS, " ").replace(LINE_FINAL_DASH, DASH_MARK);
        return normalizeText(text).split("\n").filter((line) => {
            if (line === "") return false;
            if (ARXIV_STAMP.test(line)) {
                removed.stamps++;
                return false;
            }
            if (NUMBER_ONLY.test(line)) {
                removed.pageNumbers++;
                return false;
            }
            return true;
        });
    });

    // P4.
    const headerKeys = findRunningHeaders(pageLines);
    // Header text glued to a page's first line ("Published as a conference paper at ICLR 2024Figure 3 ...")
    // is matched against the exact header lines seen at page edges, so digits in it (years, dates) match too.
    const headerPrefixes = new Set();
    for (const lines of pageLines) {
        lines.forEach((line, i) => {
            const atEdge = i < HEADER_EDGE_LINES || i >= lines.length - HEADER_EDGE_LINES;
            if (atEdge && line.length >= HEADER_PREFIX_MIN_CHARS && headerKeys.has(headerKey(line))) headerPrefixes.add(line);
        });
    }
    const prefixesLongestFirst = [...headerPrefixes].sort((a, b) => b.length - a.length || (a < b ? -1 : 1));
    const titleKey = titleMatchKey(title);
    let titleKept = false;
    const cleanedPages = pageLines.map((lines, p) => {
        const out = lines.filter((line, i) => {
            const atEdge = i < HEADER_EDGE_LINES || i >= lines.length - HEADER_EDGE_LINES;
            if (atEdge && headerKeys.has(headerKey(line))) {
                if (p === 0 && !titleKept && titleKey !== "" && titleMatchKey(line) === titleKey) {
                    titleKept = true;
                    return true;
                }
                removed.runningHeaders++;
                return false;
            }
            return true;
        });
        if (out.length > 0) {
            const prefix = prefixesLongestFirst.find((h) => out[0].startsWith(h) && out[0].length > h.length);
            if (prefix) {
                out[0] = out[0].slice(prefix.length).trim();
                removed.runningHeaders++;
            }
        }
        return out;
    });

    // Flatten to (line, page) records; restore marked dashes; split an inline "Abstract-Text..." into a
    // heading and its text.
    /** @type {Array<{ text: string, page: number, dashEnd?: boolean }>} */
    let records = [];
    cleanedPages.forEach((lines, p) => {
        for (const marked of lines) {
            const dashEnd = marked.endsWith(DASH_MARK);
            const line = marked.replaceAll(DASH_MARK, "-");
            if (line === "-" || line === "") continue; // a lone dash line carries no text
            const abs = INLINE_ABSTRACT.exec(line);
            if (abs) records.push({text: abs[1], page: p}, {text: abs[2], page: p, dashEnd});
            else records.push(dashEnd ? {text: line, page: p, dashEnd} : {text: line, page: p});
        }
    });

    // P7. (The vocabulary for P5 is built after the cut, from the text that is kept.)
    let referencesFound = false;
    let appendixFound = false;
    let appendixFrom = Infinity;
    let refIndex = -1;
    records.forEach((r, i) => {
        if (REFERENCES_HEADING.test(r.text)) refIndex = i;
    });
    if (refIndex !== -1) {
        referencesFound = true;
        let appIndex = records.length;
        for (let i = refIndex + 1; i < records.length; i++) {
            if (isAppendixStart(records[i].text, records[i + 1]?.text ?? "")) {
                appIndex = i;
                appendixFound = true;
                break;
            }
        }
        if (appendixFound) {
            // A figure or table at the top of the first appendix page can come before the appendix heading
            // in reading order. Keep the lines after the last reference-like line on that page if they
            // include a caption ("Figure 2: ...", "Table 13: ...").
            let k = appIndex;
            while (k - 1 > refIndex && records[k - 1].page === records[appIndex].page && !REFERENCE_LIKE.test(records[k - 1].text)) k--;
            if (k < appIndex && records.slice(k, appIndex).some((r) => PARAGRAPH_START.test(r.text))) appIndex = k;
        }
        removed.referenceLines = appIndex - refIndex;
        if (keepAppendices) {
            records = [...records.slice(0, refIndex), ...records.slice(appIndex)];
            if (appendixFound) appendixFrom = refIndex;
        } else {
            removed.appendixLines = records.length - appIndex;
            records = records.slice(0, refIndex);
        }
    }

    // Headings, then P5/P6: rebuild paragraphs. Line-end hyphens are decided from the paper's own words.
    const vocab = buildVocabulary(records.map((r) => r.text));
    const lines = records.map((r) => r.text);
    const headings = detectHeadings(lines, {appendixFrom, joinContinuations: true});
    const headingStart = new Map(headings.map((h) => [h.line, h]));
    const typical = cleanedPages.map(typicalLineLength);

    /** @type {Array<{ text: string, firstPage: number, pageOffsets: Array<[number, number]>, heading?: { title: string, level: number } }>} */
    const paragraphs = [];
    /** @type {(typeof paragraphs)[number] | null} */
    let current = null;
    for (let i = 0; i < records.length; i++) {
        const heading = headingStart.get(i);
        if (heading) {
            current = null;
            const page = records[i].page;
            paragraphs.push({text: heading.title, firstPage: page, pageOffsets: [[page, 0]], heading: {title: heading.title, level: heading.level}});
            i = heading.endLine - 1;
            continue;
        }
        const {text, page} = records[i];
        const prev = i > 0 ? records[i - 1] : null;
        const prevEnds = prev !== null && SENTENCE_END.test(prev.text) && prev.text.length < SHORT_LINE_RATIO * typical[prev.page];
        const captionStart = PARAGRAPH_START.test(text) && (!WEAK_CAPTION_START.test(text) || prev === null || SENTENCE_END.test(prev.text));
        if (!current || prevEnds || captionStart) {
            current = {text, firstPage: page, pageOffsets: [[page, 0]]};
            paragraphs.push(current);
            continue;
        }
        const joined = joinSoftBreak(current.text, text, prev?.dashEnd === true, vocab);
        if (joined.dehyphenated) removed.hyphenationsJoined++;
        if (page !== current.pageOffsets[current.pageOffsets.length - 1][0]) {
            // Where this line's text starts inside the paragraph (after the space, or right after the cut hyphen).
            current.pageOffsets.push([page, joined.text.length - text.length]);
        }
        current.text = joined.text;
    }

    // Assemble fullText and the page map.
    const pageStarts = new Array(pages.length).fill(-1);
    let fullText = "";
    /** @type {HeadingSpan[]} */
    const headingSpans = [];
    paragraphs.forEach((para, k) => {
        if (k > 0) fullText += "\n";
        const base = fullText.length;
        for (const [page, offset] of para.pageOffsets) {
            if (pageStarts[page] === -1) pageStarts[page] = base + offset;
        }
        if (para.heading) headingSpans.push({charStart: base, charEnd: base + para.text.length, ...para.heading});
        fullText += para.text;
    });
    // Pages with no text left share the start of the next page that has text (or the end of the text).
    let nextStart = fullText.length;
    for (let p = pages.length - 1; p >= 0; p--) {
        if (pageStarts[p] === -1) pageStarts[p] = nextStart;
        else nextStart = pageStarts[p];
    }
    // Keep the map ascending even if the reading order put a later page's line first.
    for (let p = 1; p < pageStarts.length; p++) pageStarts[p] = Math.max(pageStarts[p], pageStarts[p - 1]);
    if (pageStarts.length > 0) pageStarts[0] = 0;

    removed.lines = removed.stamps + removed.pageNumbers + removed.runningHeaders + removed.referenceLines + removed.appendixLines;

    return {
        paperId,
        fullText,
        pageStarts,
        referencesFound,
        appendixFound,
        removed: /** @type {any} */ (removed),
        headings: headingSpans,
        pages: pages.length,
    };
}
