// Pure helpers for the PaperTrail page: no DOM access, so vitest imports this file directly.
//
// Shapes come from "The API contract" (docs/STEP3_PLAN.md), typed in src/types.js. The page cannot import
// src/ at run time (only public/ is served), so it imports those types for checking only.
//
// Every string these helpers return is plain text. app.js puts it on the page with textContent or text
// nodes, never as markup.

/** @typedef {import("../src/types.js").Citation} Citation */
/** @typedef {import("../src/types.js").AskResponse} AskResponse */
/** @typedef {import("../src/types.js").ApiError} ApiError */
/** @typedef {import("../src/types.js").ApiErrorCode} ApiErrorCode */
/** @typedef {import("../src/types.js").RefusalRule} RefusalRule */

/**
 * One piece of an answer: a run of plain text, or a citation marker that matched a citation.
 * @typedef {{ kind: "text", text: string } | { kind: "cite", n: number, citation: Citation }} AnswerSegment
 */

/** One citation marker as the pipeline writes it: one number per bracket ("[1][3]", citations.js). */
const MARKER_RE = /\[(\d{1,4})\]/g;

/** The only links the page creates: arXiv abstract pages. Old-style ids ("hep-th/9901001") included. */
const ARXIV_ABS_PREFIX = "https://arxiv.org/abs/";
const ARXIV_ABS_RE = /^https:\/\/arxiv\.org\/abs\/[A-Za-z0-9][A-Za-z0-9./-]*$/;

/** Longest server message shown inside a friendly error line. */
const MAX_SERVER_MESSAGE_CHARS = 300;

/**
 * Split an answer into text runs and citation markers. A "[n]" becomes a marker only when a citation with
 * that n exists; any other "[n]" stays in the text. Adjacent text is merged, empty text is dropped.
 *
 * @param {string} answer
 * @param {Citation[]} citations
 * @returns {AnswerSegment[]}
 */
export function answerSegments(answer, citations) {
    if (typeof answer !== "string" || answer === "") return [];
    /** @type {Map<number, Citation>} */
    const byN = new Map();
    for (const c of Array.isArray(citations) ? citations : []) {
        if (c && Number.isInteger(c.n) && c.n > 0 && !byN.has(c.n)) byN.set(c.n, c);
    }

    /** @type {AnswerSegment[]} */
    const out = [];
    const pushText = (text) => {
        if (!text) return;
        const last = out[out.length - 1];
        if (last && last.kind === "text") last.text += text;
        else out.push({kind: "text", text});
    };

    let pos = 0;
    for (const m of answer.matchAll(MARKER_RE)) {
        const citation = byN.get(Number(m[1]));
        if (!citation) continue; // unmatched: stays part of the surrounding text
        pushText(answer.slice(pos, m.index));
        out.push({kind: "cite", n: citation.n, citation});
        pos = m.index + m[0].length;
    }
    pushText(answer.slice(pos));
    return out;
}

/**
 * Milliseconds as a short label: "850 ms", "2.2 s".
 * @param {number} ms
 * @returns {string}
 */
export function formatMs(ms) {
    if (!Number.isFinite(ms) || ms < 0) return "";
    const rounded = Math.round(ms); // round first, so 999.6 reads "1.0 s", not "1000 ms"
    return rounded < 1000 ? `${rounded} ms` : `${(ms / 1000).toFixed(1)} s`;
}

/** Pipeline stages in the order they run, with their labels. */
const TIMING_STAGES = /** @type {const} */ ([
    ["rewrite_ms", "rewrite"],
    ["embed_ms", "embed"],
    ["retrieve_ms", "retrieve"],
    ["rerank_ms", "rerank"],
    ["llm_ms", "LLM"],
]);

/**
 * The timings line: "Total 13.2 s · embed 120 ms · retrieve 2.2 s · rerank 1.6 s · LLM 9.0 s".
 * Stages that took 0 ms or are missing (no rewrite, no reranker, refused before the LLM) are left out.
 *
 * @param {AskResponse["timings"] | null | undefined} timings
 * @returns {string}
 */
export function formatTimings(timings) {
    if (!timings || typeof timings !== "object") return "";
    const parts = [];
    const total = formatMs(timings.total_ms);
    if (total) parts.push(`Total ${total}`);
    for (const stage of timingStages(timings)) parts.push(`${stage.label} ${stage.text}`);
    return parts.join(" · ");
}

/**
 * The stages that ran, in pipeline order, for the time breakdown bar: [{key, label, ms, text}].
 * Stages that took 0 ms or are missing are left out, as in formatTimings().
 *
 * @param {AskResponse["timings"] | null | undefined} timings
 * @returns {{ key: string, label: string, ms: number, text: string }[]}
 */
export function timingStages(timings) {
    if (!timings || typeof timings !== "object") return [];
    const out = [];
    for (const [key, label] of TIMING_STAGES) {
        const ms = timings[key];
        if (Number.isFinite(ms) && ms > 0) out.push({key, label, ms, text: formatMs(ms)});
    }
    return out;
}

/**
 * Token counts in one line: "1,800 prompt tokens · 64 output tokens". "" when nothing was sent to the
 * answer model (a refusal before the LLM) or the usage is missing.
 * @param {AskResponse["usage"] | null | undefined} usage
 * @returns {string}
 */
export function formatUsage(usage) {
    if (!usage || typeof usage !== "object") return "";
    const count = (n) => (Number.isInteger(n) && n > 0 ? n.toLocaleString("en-US") : "");
    const prompt = count(usage.prompt_tokens);
    const output = count(usage.output_tokens);
    if (!prompt && !output) return "";
    return [prompt && `${prompt} prompt tokens`, output && `${output} output tokens`].filter(Boolean).join(" · ");
}

/**
 * A page span: "p. 3" or "pp. 3–5". Returns "" when pageStart is not a positive integer.
 * @param {number} pageStart
 * @param {number} [pageEnd]
 * @returns {string}
 */
export function formatPages(pageStart, pageEnd) {
    if (!Number.isInteger(pageStart) || pageStart < 1) return "";
    if (!Number.isInteger(pageEnd) || pageEnd <= pageStart) return `p. ${pageStart}`;
    return `pp. ${pageStart}–${pageEnd}`;
}

/**
 * One line describing a source: "Title · Section · p. 3" (missing parts are skipped).
 * @param {{ title?: string, section?: string, pageStart?: number, pageEnd?: number }} source
 * @returns {string}
 */
export function sourceLabel(source) {
    if (!source) return "";
    return [source.title, source.section, formatPages(source.pageStart, source.pageEnd)]
        .filter((s) => typeof s === "string" && s.trim() !== "")
        .map((s) => s.trim())
        .join(" · ");
}

/**
 * The second line of a source card: "Section · p. 3" (missing parts are skipped).
 * @param {{ section?: string, pageStart?: number, pageEnd?: number }} source
 * @returns {string}
 */
export function sourceDetail(source) {
    if (!source) return "";
    return [source.section, formatPages(source.pageStart, source.pageEnd)]
        .filter((s) => typeof s === "string" && s.trim() !== "")
        .map((s) => s.trim())
        .join(" · ");
}

/**
 * The URL to put in a link's href, or null. Only https://arxiv.org/abs/<id> passes: every link the page
 * creates goes through this check.
 * @param {unknown} url
 * @returns {string | null}
 */
export function safeArxivUrl(url) {
    if (typeof url !== "string" || !url.startsWith(ARXIV_ABS_PREFIX)) return null;
    return ARXIV_ABS_RE.test(url) ? url : null;
}

/** A friendly line per API error code. BAD_REQUEST adds the server's message (it says what was wrong). */
const ERROR_LINES = /** @type {Record<ApiErrorCode, string>} */ ({
    BAD_REQUEST: "The question could not be sent.",
    PAYLOAD_TOO_LARGE: "That question is too long to send. Please shorten it.",
    NOT_FOUND: "That passage could not be found. The index may have changed, so try asking the question again.",
    OLLAMA_UNAVAILABLE: "The local answer model (Ollama) is not running. Start Ollama and try again.",
    QDRANT_UNAVAILABLE: "The paper index (Qdrant) cannot be reached right now. Check the connection and try again.",
    RERANKER_UNAVAILABLE: "The reranker model is not available. Run npm run models:download, or pick a config without reranking.",
    BUSY: "Another question is still being answered. Please try again in a moment.",
    INTERNAL: "Something went wrong on the server. Please try again.",
});

/** The code to fall back on when the body carries no known code. */
function codeForStatus(status) {
    if (status === 400) return "BAD_REQUEST";
    if (status === 404) return "NOT_FOUND";
    if (status === 413) return "PAYLOAD_TOO_LARGE";
    if (status >= 500 && status < 600 && status !== 503) return "INTERNAL";
    return null;
}

/**
 * A friendly, plain-text error line for a failed request.
 *
 * @param {ApiError | null | undefined} apiError - The parsed error body, if there was one.
 * @param {number} status - HTTP status; 0 when the request never got a response (network error).
 * @returns {string}
 */
export function errorMessage(apiError, status) {
    const body = apiError && typeof apiError === "object" ? apiError.error : null;
    const bodyCode = body && typeof body.code === "string" && Object.hasOwn(ERROR_LINES, body.code) ? body.code : null;
    const code = bodyCode ?? codeForStatus(status);

    if (code === "BAD_REQUEST") {
        const detail = body && typeof body.message === "string" ? body.message.trim().slice(0, MAX_SERVER_MESSAGE_CHARS) : "";
        return detail ? `${ERROR_LINES.BAD_REQUEST} ${detail}` : `${ERROR_LINES.BAD_REQUEST} Please check it and try again.`;
    }
    if (code) return ERROR_LINES[code];
    if (status === 503) return "The server cannot answer right now. Please try again in a moment.";
    if (!status) return "Could not reach the PaperTrail server. Check that it is running (npm run serve) and try again.";
    return `Unexpected response from the server (HTTP ${status}). Please try again.`;
}

/**
 * Why a refusal happened, in one line, or "" when there is nothing to add.
 * @param {RefusalRule | null | undefined} refusedBy
 * @returns {string}
 */
export function refusalNote(refusedBy) {
    if (refusedBy === "thresholds") return "No passage in the 20 papers matched the question closely enough, so the answer model was not asked.";
    if (refusedBy === "rerank_min_score") return "The reranker found no passage relevant enough, so the answer model was not asked.";
    if (refusedBy === "llm") return "The answer model read the best passages and found no answer in them.";
    return "";
}

/**
 * Client-side check before sending. Returns a message, or null when the question can be sent.
 * @param {string} question
 * @param {number} maxChars
 * @returns {string | null}
 */
export function questionProblem(question, maxChars) {
    const text = typeof question === "string" ? question.trim() : "";
    if (text === "") return "Type a question first.";
    if (text.length > maxChars) return `The question is ${text.length} characters long; the limit is ${maxChars}.`;
    return null;
}

/**
 * The character counter: "12 / 1000".
 * @param {number} length
 * @param {number} maxChars
 * @returns {string}
 */
export function counterLabel(length, maxChars) {
    return `${length} / ${maxChars}`;
}

/**
 * Whether a 200 body looks like an AskResponse (the fields the page reads).
 * @param {unknown} body
 * @returns {body is AskResponse}
 */
export function isAskResponse(body) {
    if (!body || typeof body !== "object") return false;
    const b = /** @type {Record<string, unknown>} */ (body);
    return typeof b.answer === "string" && Array.isArray(b.citations) && typeof b.refused === "boolean";
}

/**
 * Whether a 200 body looks like a ChunkView (the fields the panel reads).
 * @param {unknown} body
 * @returns {body is import("../src/types.js").ChunkView}
 */
export function isChunkView(body) {
    if (!body || typeof body !== "object") return false;
    const b = /** @type {Record<string, unknown>} */ (body);
    return typeof b.text === "string" && typeof b.title === "string";
}

/**
 * The panel's line under the title: "3 Method › 3.1 Setup · pp. 3–4 · 2022 · 2212.10496v1".
 * @param {{ section?: string, pageStart?: number, pageEnd?: number, year?: number, paperId?: string }} source
 * @returns {string}
 */
export function passageMeta(source) {
    if (!source) return "";
    const year = Number.isInteger(source.year) && source.year > 0 ? String(source.year) : "";
    return [source.section, formatPages(source.pageStart, source.pageEnd), year, source.paperId]
        .filter((s) => typeof s === "string" && s.trim() !== "")
        .map((s) => s.trim())
        .join(" · ");
}

/**
 * A friendly line for a failed GET /api/chunks/:id, shown in the source panel. The answer is already on
 * screen, so request errors say the passage could not be loaded; service errors use errorMessage().
 * @param {ApiError | null | undefined} apiError
 * @param {number} status
 * @returns {string}
 */
export function passageErrorMessage(apiError, status) {
    const body = apiError && typeof apiError === "object" ? apiError.error : null;
    const code = body && typeof body.code === "string" ? body.code : null;
    if (code === "NOT_FOUND" || (!code && status === 404)) return "This passage is no longer in the index. Ask the question again to get fresh citations.";
    if (code === "BAD_REQUEST" || code === "PAYLOAD_TOO_LARGE" || (!code && (status === 400 || status === 413))) {
        return "This passage could not be loaded: the citation's chunk id was not accepted.";
    }
    return errorMessage(apiError, status);
}

/**
 * The citations the page can show: objects with a positive integer n and a string chunkId. Anything else
 * (a server bug outside the contract) is dropped rather than breaking the page.
 * @param {unknown} citations
 * @returns {Citation[]}
 */
export function validCitations(citations) {
    if (!Array.isArray(citations)) return [];
    return citations.filter((c) => c && typeof c === "object" && Number.isInteger(c.n) && c.n > 0 && typeof c.chunkId === "string");
}
