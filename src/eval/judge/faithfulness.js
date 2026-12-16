import {JUDGE_MODEL, JUDGE_OPTIONS} from "../../config.js";
import {LLM_INVALID_JSON, LLM_TIMEOUT, createLLMProvider} from "../../providers/llm/index.js";
import {FaithfulnessSchema, PROMPT_VERSION, buildFaithfulnessRequest} from "../../prompts/judge.v1.js";

// Judge call 1 (PRD §14.3): claims vs the exact context the generator saw → faithfulness, relevance and
// is_refusal. Also home of callJudge(), the one place both judge calls go through.
//
// Failure rule (PRD §14.3, SYSTEM_DESIGN §7): an item whose judge reply is still invalid after the
// provider's one retry, that times out, or whose prompt filled num_ctx (truncated) gets status
// "judge_error". It is left out of that metric and counted; it is NEVER scored as 0. Errors that would hit
// every item (Ollama not reachable, model missing) are re-thrown so the run stops instead of quietly
// turning into a table of judge errors.

/** @typedef {import("../../types.js").LLMProvider} LLMProvider */
/** @typedef {import("../../types.js").LLMResult} LLMResult */

/** Why an item got judge_error. */
export const JUDGE_ERROR_REASONS = /** @type {const} */ (["invalid_json", "timeout", "truncated"]);

/**
 * @typedef {object} JudgeOptions
 * @property {LLMProvider} [llm] - Defaults to an Ollama provider for JUDGE_MODEL with JUDGE_OPTIONS.
 * @property {string} [model] - Judge model tag; defaults to JUDGE_MODEL. Sent on every request, so even a
 *   provider created for the answer model judges with the judge model.
 * @property {Record<string, number>} [options] - Ollama options; defaults to JUDGE_OPTIONS.
 * @property {string | number} [keepAlive] - Ollama keep_alive (0 unloads the judge after the call).
 */

/**
 * Bookkeeping attached to every judge result (for per_question.jsonl, the cache and summary.json).
 * @typedef {object} JudgeCallMeta
 * @property {string} model - Model tag that answered (or was asked, on error).
 * @property {string} promptVersion
 * @property {{ promptTokens: number, outputTokens: number } | null} usage
 * @property {LLMResult["timings"] | null} timings
 */

/**
 * One flat shape (the repo type-checks with strict: false, which does not narrow discriminated unions).
 * @typedef {object} JudgeCallOutcome
 * @property {boolean} ok
 * @property {any} [json] - The validated reply, when ok.
 * @property {typeof JUDGE_ERROR_REASONS[number]} [reason] - Why it failed, when not ok.
 * @property {string} [error] - Error message, when not ok.
 * @property {JudgeCallMeta} meta
 */

let defaultProvider = null;

/** The judge provider used when none is passed; created on first use. */
function defaultJudgeProvider() {
    defaultProvider ??= createLLMProvider({model: JUDGE_MODEL, options: JUDGE_OPTIONS});
    return defaultProvider;
}

/**
 * Run one judge request with the judge model and settings, and turn item-level failures into a
 * judge_error outcome.
 *
 * @param {{ system: string, messages: import("../../types.js").LLMMessage[], format: import("zod").ZodType }} request
 * @param {JudgeOptions} [opts]
 * @returns {Promise<JudgeCallOutcome>}
 */
export async function callJudge(request, {llm, model = JUDGE_MODEL, options = JUDGE_OPTIONS, keepAlive} = {}) {
    const provider = llm ?? defaultJudgeProvider();
    /** @type {JudgeCallMeta} */
    const meta = {model, promptVersion: PROMPT_VERSION, usage: null, timings: null};

    let result;
    try {
        result = await provider.generate({...request, model, options, ...(keepAlive !== undefined ? {keepAlive} : {})});
    } catch (err) {
        const code = /** @type {any} */ (err)?.code;
        const message = err instanceof Error ? err.message : String(err);
        if (code === LLM_INVALID_JSON) return {ok: false, reason: "invalid_json", error: message, meta};
        if (code === LLM_TIMEOUT) return {ok: false, reason: "timeout", error: message, meta};
        throw err; // server down, model missing, ...: every item would fail, so stop the run
    }

    meta.model = result.model || model;
    meta.usage = result.usage;
    meta.timings = result.timings;

    // PRD §14.3: assert prompt_eval_count < num_ctx, so a truncated prompt fails instead of being scored.
    const numCtx = options?.num_ctx;
    if (numCtx && result.usage.promptTokens >= numCtx) {
        return {
            ok: false,
            reason: "truncated",
            error: `Judge prompt used ${result.usage.promptTokens} tokens, at or above num_ctx ${numCtx}: it was probably truncated.`,
            meta,
        };
    }

    // The provider already validated the reply against the schema; parse it again to get the typed value.
    const parsed = request.format.safeParse(safeJson(result.text));
    if (!parsed.success) {
        return {ok: false, reason: "invalid_json", error: `Judge reply does not match the schema: ${parsed.error.message}`, meta};
    }
    return {ok: true, json: parsed.data, meta};
}

/** JSON.parse that returns undefined instead of throwing (the schema check then reports the problem). */
function safeJson(text) {
    try {
        return JSON.parse(text);
    } catch {
        return undefined;
    }
}

/**
 * Faithfulness numbers from a valid call-1 reply. Pure, for tests and re-scoring cached judge JSON.
 * A reply the judge marks as a refusal has no faithfulness (refusals are excluded from the metric).
 * @param {import("zod").infer<typeof FaithfulnessSchema>} judgeJSON
 * @returns {{ faithfulness: number | null, fullyFaithful: boolean | null, supported: number, total: number, relevance: number, isRefusal: boolean }}
 */
export function scoreFaithfulness(judgeJSON) {
    const total = judgeJSON.claims.length;
    const supported = judgeJSON.claims.filter((c) => c.verdict === "supported").length;
    const scored = !judgeJSON.is_refusal && total > 0;
    return {
        faithfulness: scored ? supported / total : null,
        fullyFaithful: scored ? supported === total : null,
        supported,
        total,
        relevance: judgeJSON.relevance,
        isRefusal: judgeJSON.is_refusal,
    };
}

/**
 * @typedef {object} FaithfulnessResult
 * @property {"ok" | "skipped" | "judge_error"} status
 * @property {string} [reason] - "refusal" when skipped; one of JUDGE_ERROR_REASONS on judge_error.
 * @property {string} [error] - Error message on judge_error.
 * @property {number | null} faithfulness - supported / total claims; null when skipped, on error, or when the judge saw a refusal.
 * @property {boolean | null} fullyFaithful - Every claim supported.
 * @property {number} supported
 * @property {number} total
 * @property {number | null} relevance - 0, 1 or 2.
 * @property {boolean | null} isRefusal - The judge's own refusal call.
 * @property {object | null} judge - The judge's JSON reply (for per_question.jsonl).
 * @property {JudgeCallMeta | null} meta
 */

/**
 * Judge call 1 for one answer.
 *
 * @param {object} input
 * @param {string} input.question
 * @param {string} input.context - The exact buildContext() string the generator saw.
 * @param {string} input.answer - The generator's answer, with its [n] markers.
 * @param {boolean} [input.refused] - The pipeline's own refusal flag. An exact refusal has no claims to
 *   check, so the call is skipped (status "skipped", reason "refusal").
 * @param {JudgeOptions} [opts]
 * @returns {Promise<FaithfulnessResult>}
 */
export async function judgeFaithfulness({question, context, answer, refused = false}, opts = {}) {
    const empty = {faithfulness: null, fullyFaithful: null, supported: 0, total: 0, relevance: null, isRefusal: null, judge: null};
    if (refused) return {status: "skipped", reason: "refusal", ...empty, meta: null};

    const outcome = await callJudge(buildFaithfulnessRequest({question, context, answer}), opts);
    if (!outcome.ok) {
        return {status: "judge_error", reason: outcome.reason, error: outcome.error, ...empty, meta: outcome.meta};
    }
    return {status: "ok", ...scoreFaithfulness(outcome.json), judge: outcome.json, meta: outcome.meta};
}
