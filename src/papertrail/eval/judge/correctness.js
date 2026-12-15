import {buildCorrectnessRequest} from "../../prompts/judge.v1.js";
import {callJudge} from "./faithfulness.js";

// Judge call 2 (PRD §14.3): the answer's key facts vs the reference, with NO retrieval context (J3).
// Correctness = (present + 0.5 · partially) / number of key facts; any contradicted fact scores 0.
// Failures follow the same rule as call 1 (see callJudge in faithfulness.js): judge_error, never 0.

/** @typedef {import("./faithfulness.js").JudgeOptions} JudgeOptions */
/** @typedef {import("./faithfulness.js").JudgeCallMeta} JudgeCallMeta */

/**
 * @typedef {{ present: number, partially: number, absent: number, contradicted: number }} FactCounts
 */

/**
 * Correctness from a list of key-fact verdicts. Pure, for tests and re-scoring cached judge JSON.
 * @param {{ verdict: "present" | "partially" | "absent" | "contradicted" }[]} facts
 * @returns {{ correctness: number, counts: FactCounts }}
 */
export function scoreCorrectness(facts) {
    if (facts.length === 0) throw new Error("scoreCorrectness needs at least one key fact.");
    /** @type {FactCounts} */
    const counts = {present: 0, partially: 0, absent: 0, contradicted: 0};
    for (const f of facts) counts[f.verdict]++;
    const correctness = counts.contradicted > 0 ? 0 : (counts.present + 0.5 * counts.partially) / facts.length;
    return {correctness, counts};
}

/**
 * @typedef {object} CorrectnessResult
 * @property {"ok" | "skipped" | "judge_error"} status
 * @property {string} [reason] - "no_key_facts" when skipped; "refusal" when a refusal was scored without a
 *   call; one of JUDGE_ERROR_REASONS on judge_error.
 * @property {string} [error]
 * @property {number | null} correctness - null when skipped or on error.
 * @property {FactCounts | null} counts
 * @property {boolean} judged - Whether the judge model was called.
 * @property {object | null} judge - The judge's JSON reply.
 * @property {JudgeCallMeta | null} meta
 */

/**
 * Judge call 2 for one answer.
 *
 * - No key facts (unanswerable questions): skipped; refusals are scored by the deterministic checks.
 * - An exact refusal (`refused`) to an answerable question states none of the facts: correctness 0 with
 *   every fact "absent", without a judge call. This is a real score, not a failure.
 *
 * @param {object} input
 * @param {string} input.question
 * @param {string} input.referenceAnswer - GoldenItem.reference_answer.
 * @param {string[]} input.keyFacts - GoldenItem.key_facts.
 * @param {string} input.answer - The generator's answer.
 * @param {boolean} [input.refused] - The pipeline's own refusal flag.
 * @param {JudgeOptions} [opts]
 * @returns {Promise<CorrectnessResult>}
 */
export async function judgeCorrectness({question, referenceAnswer, keyFacts, answer, refused = false}, opts = {}) {
    const facts = (keyFacts ?? []).filter((f) => String(f).trim() !== "");
    if (facts.length === 0) {
        return {status: "skipped", reason: "no_key_facts", correctness: null, counts: null, judged: false, judge: null, meta: null};
    }
    if (refused) {
        const absent = facts.map((fact) => ({fact, verdict: /** @type {const} */ ("absent")}));
        return {status: "ok", reason: "refusal", ...scoreCorrectness(absent), judged: false, judge: null, meta: null};
    }

    const outcome = await callJudge(buildCorrectnessRequest({question, referenceAnswer, keyFacts: facts, answer}), opts);
    if (!outcome.ok) {
        return {status: "judge_error", reason: outcome.reason, error: outcome.error, correctness: null, counts: null, judged: true, judge: null, meta: outcome.meta};
    }
    return {status: "ok", ...scoreCorrectness(outcome.json.facts), judged: true, judge: outcome.json, meta: outcome.meta};
}
