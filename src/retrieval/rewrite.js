import {MULTI_QUERY_N} from "../config.js";
import {matchForm} from "../ingest/normalizeText.js";
import {LLM_INVALID_JSON, LLM_TIMEOUT, createLLMProvider} from "../providers/llm/index.js";
import {PROMPT_VERSION, RewriteReplySchema, buildRewriteRequest} from "../prompts/rewrite.v1.js";

// Multi-query rewriting (Step 2 SHOULD, config R4; docs/STEP2_PLAN.md A3). Implements the QueryRewriter
// contract of types.js: up to n rewrites of a question, made by the answer model (qwen, JSON, think: false,
// through the LLMProvider), deduplicated and WITHOUT the original question. B1 puts the original first and
// retrieves on all of them.
//
// Failure rule: rewriting is an optional extra, so a bad reply must never stop a query. Invalid JSON (after
// the provider's one retry), a reply of the wrong shape, and a timeout all give [] plus a warning, and the
// caller retrieves with the original question alone. Errors that would hit every call (Ollama not reachable,
// model not pulled) are re-thrown, as in the judge, so a broken setup is not hidden behind a quiet fallback.

/** @typedef {import("../types.js").LLMProvider} LLMProvider */
/** @typedef {import("../types.js").LLMResult} LLMResult */

/**
 * Counts of model rewrites that were not returned, by reason.
 * @typedef {object} RewriteDropped
 * @property {number} empty - Blank, nothing but punctuation or a list marker, or the prompt's own "<query 1>" placeholder.
 * @property {number} original - The original question again (ignoring case, spacing and punctuation).
 * @property {number} duplicate - Same as an earlier rewrite (same comparison).
 * @property {number} extra - Valid, but beyond the n asked for.
 */

/**
 * What rewriteDetailed() returns: the rewrites plus the bookkeeping a trace or cache needs.
 * @typedef {object} RewriteDetails
 * @property {string[]} queries - Exactly what rewrite() returns.
 * @property {string | null} warning - Why the model output could not be used; null when it could (or no call was made).
 * @property {RewriteDropped} dropped
 * @property {boolean} llmCalled
 * @property {string} model - Model tag that answered (or was asked).
 * @property {string} promptVersion
 * @property {LLMResult["usage"] | null} usage
 * @property {LLMResult["timings"] | null} timings
 */

/**
 * The QueryRewriter contract plus extras for B1 and the eval.
 * @typedef {import("../types.js").QueryRewriter & {
 *   promptVersion: string,
 *   model: string,
 *   rewriteDetailed: (question: string, n?: number) => Promise<RewriteDetails>,
 * }} Rewriter
 */

let defaultProvider = null;

/** The answer-model provider (CHAT_MODEL, LLM_OPTIONS) used when none is passed; created on first use. */
function defaultLLMProvider() {
    defaultProvider ??= createLLMProvider();
    return defaultProvider;
}

/**
 * Comparison key for a query: normalised, lower-case, every run of characters other than letters, combining
 * marks, digits, "+" and "#" turned into one space. "What is RAG?" and "what is  rag" get the same key;
 * "C++" and "C#" stay apart, and so do words that differ only in a combining vowel sign (Devanagari, Thai).
 * A text with no letters or digits gets "" (a lone "+" or "#" counts as nothing).
 * @param {string} text
 * @returns {string}
 */
export function queryKey(text) {
    const key = matchForm(String(text ?? "")).toLowerCase().replace(/[^\p{L}\p{M}\p{N}+#]+/gu, " ").trim();
    return /[\p{L}\p{N}]/u.test(key) ? key : "";
}

/**
 * Tidy one model rewrite: normalise it to a single line, drop a leading list marker ("1.", "2)", "-", "*",
 * "•"), one pair of quotes wrapped around the whole text (when that quote character does not occur inside),
 * and an echo of the prompt's "<query 1>" placeholder (which leaves "", so the item is dropped as empty).
 * @param {string} text
 * @returns {string}
 */
export function cleanQuery(text) {
    let out = matchForm(String(text ?? "")).trim();
    out = out.replace(/^(?:\d{1,2}[.)]|[-*•])(?:\s+|$)/, "");
    const quoted = /^(["'])((?:(?!\1).)*)\1$/s.exec(out); // only when that quote does not occur inside
    if (quoted) out = quoted[2];
    out = out.trim();
    return /^<\s*query\s*\d*\s*>$/i.test(out) ? "" : out;
}

/**
 * Clean the model's rewrites: tidy each one, then drop empty ones, copies of the original question,
 * duplicates and anything past the first n kept. Order is kept. Pure.
 * @param {string} question - The original question.
 * @param {string[]} candidates - The model's `queries`, as returned.
 * @param {number} n - Most rewrites to keep.
 * @returns {{ queries: string[], dropped: RewriteDropped }}
 */
export function cleanRewrites(question, candidates, n) {
    const originalKey = queryKey(question);
    /** @type {RewriteDropped} */
    const dropped = {empty: 0, original: 0, duplicate: 0, extra: 0};
    const seen = new Set();
    /** @type {string[]} */
    const queries = [];
    for (const candidate of candidates) {
        const text = cleanQuery(candidate);
        const key = queryKey(text);
        if (!key) dropped.empty++;
        else if (key === originalKey) dropped.original++;
        else if (seen.has(key)) dropped.duplicate++;
        else if (queries.length >= n) dropped.extra++;
        else {
            seen.add(key);
            queries.push(text);
        }
    }
    return {queries, dropped};
}

/**
 * Create a QueryRewriter.
 *
 * @param {object} [opts]
 * @param {LLMProvider} [opts.llm] - Defaults to an Ollama provider for the answer model (CHAT_MODEL, LLM_OPTIONS).
 * @param {string} [opts.model] - Model tag sent on every request; defaults to the provider's own model.
 * @param {Record<string, number>} [opts.options] - Ollama options; defaults to the provider's (LLM_OPTIONS: temperature 0, seed 42).
 * @param {string | number} [opts.keepAlive] - Ollama keep_alive (0 unloads the model after each call).
 * @param {{ warn: (...args: any[]) => void }} [opts.logger] - Where warnings go; defaults to console.
 * @returns {Rewriter}
 */
export function createQueryRewriter({llm, model, options, keepAlive, logger = console} = {}) {
    const provider = () => llm ?? defaultLLMProvider();

    /**
     * @param {string} question
     * @param {number} [n] - Most rewrites to return; defaults to MULTI_QUERY_N. 0 returns [] without a call.
     * @returns {Promise<RewriteDetails>}
     */
    async function rewriteDetailed(question, n = MULTI_QUERY_N) {
        if (!Number.isInteger(n) || n < 0) throw new RangeError(`The rewrite count must be a non-negative integer, got ${n}.`);
        const llmProvider = provider(); // creating it makes no call
        /** @type {RewriteDetails} */
        const details = {
            queries: [],
            warning: null,
            dropped: {empty: 0, original: 0, duplicate: 0, extra: 0},
            llmCalled: false,
            model: model ?? llmProvider.model,
            promptVersion: PROMPT_VERSION,
            usage: null,
            timings: null,
        };
        if (n === 0 || !queryKey(question)) return details;
        details.llmCalled = true;
        const warn = (reason) => {
            details.warning = reason;
            logger.warn(`Query rewrite: ${reason}. Retrieving with the original question alone.`);
            return details;
        };

        let result;
        try {
            result = await llmProvider.generate({
                ...buildRewriteRequest(question, n),
                ...(model !== undefined ? {model} : {}),
                ...(options !== undefined ? {options} : {}),
                ...(keepAlive !== undefined ? {keepAlive} : {}),
            });
        } catch (err) {
            const code = /** @type {any} */ (err)?.code;
            const message = err instanceof Error ? err.message : String(err);
            if (code === LLM_INVALID_JSON) return warn(`invalid JSON from the model (${message})`);
            if (code === LLM_TIMEOUT) return warn(`the model timed out (${message})`);
            throw err; // server down, model missing, ...: every call would fail, so do not hide it
        }

        details.model = result.model || details.model;
        details.usage = result.usage;
        details.timings = result.timings;

        const parsed = RewriteReplySchema.safeParse(safeJson(result.text));
        if (!parsed.success) {
            return warn(`the model reply is not {"queries": string[]} (${parsed.error.issues.map((i) => `${i.path.join(".") || "(root)"}: ${i.message}`).join("; ")})`);
        }
        Object.assign(details, cleanRewrites(question, parsed.data.queries, n));
        return details;
    }

    return {
        promptVersion: PROMPT_VERSION,
        get model() {
            return model ?? provider().model;
        },
        rewriteDetailed,
        async rewrite(question, n = MULTI_QUERY_N) {
            return (await rewriteDetailed(question, n)).queries;
        },
    };
}

/** JSON.parse that returns undefined instead of throwing (the schema check then reports the problem). */
function safeJson(text) {
    try {
        return JSON.parse(text);
    } catch {
        return undefined;
    }
}
