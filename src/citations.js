import {REFUSAL_SENTENCE} from "./config.js";

// Turn the answer model's JSON into validated citations (SYSTEM_DESIGN §6.3, PRD §14.3).
//
// - Inline markers "[n]" (also "[1, 3]" and "[2-4]") in the answer text are the main source. Numbers in the
//   JSON `citations` array that never appear inline are kept too, after the inline ones.
// - A number outside 1..chunks.length is stripped from the text and counted in `invalidCitations`.
// - Valid markers are rewritten one per bracket ("[1][3]") so the UI can render each as a button.
// - Each valid n maps to chunks[n - 1]; arXiv links are built only from a paperId that passes validation.

const ARXIV_ABS_BASE = "https://arxiv.org/abs/";
/** New-style ids ("2310.11511v1") and old-style ones ("hep-th/9901001v2"); a version is required. */
const PAPER_ID_RE = /^(?:(\d{4}\.\d{4,5})|([a-z-]+(?:\.[A-Z]{2})?\/\d{7}))v\d+$/;
/** One citation marker: digits separated by commas or a dash range. */
const MARKER_RE = /\[(\s*\d+(?:\s*(?:,|-|–)\s*\d+)*\s*)\]/g;
/** Longest dash range expanded ("[1-5]"); a longer one is not expanded: its two ends are checked as separate markers ("[1-21]" → [1][21]). */
const MAX_RANGE = 20;

/**
 * arXiv abstract URL for a validated paperId, without the version ("2310.11511v1" →
 * "https://arxiv.org/abs/2310.11511"). Returns "" when the id is not a valid arXiv id.
 * @param {string} paperId
 * @returns {string}
 */
export function arxivAbsUrl(paperId) {
    const m = typeof paperId === "string" ? PAPER_ID_RE.exec(paperId) : null;
    return m ? `${ARXIV_ABS_BASE}${m[1] ?? m[2]}` : "";
}

/**
 * Numbers inside one marker body: "1, 3" → [1, 3]; "2-4" → [2, 3, 4].
 * @param {string} inner
 * @returns {number[]}
 */
function markerNumbers(inner) {
    const out = [];
    for (const part of inner.split(",")) {
        const range = part.split(/-|–/).map((s) => Number(s.trim()));
        if (range.length === 2 && range[1] >= range[0] && range[1] - range[0] < MAX_RANGE) {
            for (let n = range[0]; n <= range[1]; n++) out.push(n);
        } else {
            out.push(...range); // a single number, or an odd range whose ends are checked one by one
        }
    }
    return out;
}

/**
 * Validate the [n] markers of an answer against the number of context passages.
 *
 * @param {string} answer - Answer text with inline markers.
 * @param {number} contextSize - Number of passages in the context (valid n are 1..contextSize).
 * @param {number[]} [listed] - The JSON `citations` array, if any.
 * @returns {{ answer: string, numbers: number[], invalid: number[] }}
 *   `answer` with invalid numbers removed; `numbers` the valid ones in order of first appearance (inline
 *   first, then listed-only); `invalid` the distinct invalid numbers, sorted.
 */
export function parseCitations(answer, contextSize, listed = []) {
    const isValid = (n) => Number.isInteger(n) && n >= 1 && n <= contextSize;
    const numbers = [];
    const invalid = new Set();
    const keep = (n) => {
        if (!isValid(n)) invalid.add(n);
        else if (!numbers.includes(n)) numbers.push(n);
        return isValid(n);
    };

    const cleaned = String(answer ?? "")
        .replace(MARKER_RE, (_, inner) => {
            const valid = [...new Set(markerNumbers(inner).filter(keep))];
            return valid.map((n) => `[${n}]`).join("");
        })
        // tidy what removed markers leave behind: "word ." → "word.", double spaces
        .replace(/[ \t]+([.,;:!?)])/g, "$1")
        .replace(/[ \t]{2,}/g, " ")
        .trim();

    for (const n of listed ?? []) keep(n);
    return {answer: cleaned, numbers, invalid: [...invalid].sort((a, b) => a - b)};
}

/**
 * Whether the answer is the refusal sentence. Tolerates curly quotes, case, extra whitespace, a missing
 * final period and stray citation markers, but not any extra words.
 * @param {string} answer
 * @returns {boolean}
 */
export function isRefusal(answer) {
    const norm = (s) => String(s ?? "")
        .replace(/[‘’ʼ`]/g, "'")
        .replace(MARKER_RE, "")
        .replace(/^["'\s]+|["'\s]+$/g, "")
        .replace(/\s+/g, " ")
        .replace(/\.$/, "")
        .toLowerCase();
    return norm(answer) === norm(REFUSAL_SENTENCE);
}

/**
 * Map the model's answer JSON onto the context chunks.
 *
 * @param {import("./types.js").AnswerJSON} answerJSON - Parsed model output.
 * @param {import("./types.js").RankedResult[]} chunks - The chunks given to buildContext(), in the same order.
 * @returns {{ answer: string, citations: import("./types.js").Citation[], refused: boolean, invalidCitations: number }}
 *   A refusal returns exactly REFUSAL_SENTENCE and no citations. `invalidCitations` counts distinct
 *   out-of-range numbers (for the trace and the citation-validity metric).
 */
export function resolveAnswer(answerJSON, chunks) {
    const parsed = parseCitations(answerJSON?.answer ?? "", chunks.length, answerJSON?.citations ?? []);
    if (isRefusal(parsed.answer)) {
        return {answer: REFUSAL_SENTENCE, citations: [], refused: true, invalidCitations: parsed.invalid.length};
    }
    const citations = parsed.numbers.map((n) => {
        const {chunkId, payload, score} = chunks[n - 1];
        return {
            n,
            chunkId,
            paperId: payload.paperId,
            title: payload.title,
            section: payload.section ?? "",
            pageStart: payload.pageStart,
            pageEnd: payload.pageEnd,
            score,
            absUrl: arxivAbsUrl(payload.paperId),
        };
    });
    return {answer: parsed.answer, citations, refused: false, invalidCitations: parsed.invalid.length};
}
