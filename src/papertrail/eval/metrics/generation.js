// Generation metrics (PRD §14.3). Pure functions, no I/O, no LLM calls.
//
// Deterministic checks, over all n_gen answers (answerable and unanswerable):
//   citation_validity     % of answers whose [n] all satisfy 1 <= n <= context size (invalid ones were
//                         stripped by citations.js and counted in invalidCitations)
//   citation_presence     % of non-refusals with at least one valid citation
//   gold_cited_rate       % of answerable non-refusals that cite a context chunk with grade > 0
//   correct_refusal_rate  refusals / unanswerable
//   false_refusal_rate    refusals / answerable, split into
//                           retrieval-caused: no context chunk has grade > 0 (includes refusals without an
//                                             LLM call because nothing passed the thresholds)
//                           generator-caused: a gold chunk was in the context and the model still refused
//   answer tokens         eval_count of answers the LLM wrote (mean and median)
//
// Judge metrics, from faithfulness.js and correctness.js results:
//   faithfulness          mean of supported / total claims over judged non-refusals; also the % of fully
//                         faithful answers and mean relevance (0-2)
//   correctness           mean over answerable questions (refusals count as 0, they state no fact)
//   judge_errors          items left out of a metric because the judge failed; never scored as 0
//
// A rate whose denominator is 0 is null (reported as "n/a"), never 0.

/** @typedef {import("../../types.js").ResolvedEvidence} ResolvedEvidence */
/** @typedef {import("../resolveEvidence.js").ChunkSpan} ChunkSpan */

import {gradeChunk} from "../resolveEvidence.js";

/**
 * What the generation checks need about one answered question. D builds it from GoldenItem,
 * AnswerResult / resolveAnswer() and contextGrades().
 * @typedef {object} GenerationRecord
 * @property {string} id - GoldenItem.id.
 * @property {string} [type] - GoldenItem.type (for breakdowns).
 * @property {boolean} answerable
 * @property {boolean} refused - The pipeline's refusal flag (exact refusal sentence, or no LLM call).
 * @property {number[]} citedNumbers - Valid [n] cited, 1-based context positions (Citation.n).
 * @property {number} invalidCitations - Distinct out-of-range numbers that were stripped.
 * @property {number[]} contextGrades - Grade 0/1/2 of each context chunk, in context order ([] if none was sent).
 * @property {number | null} [outputTokens] - eval_count of the answer; null/undefined when no LLM call was made.
 */

/**
 * Per-question deterministic checks (for per_question.jsonl).
 * @typedef {object} GenerationChecks
 * @property {boolean} citationValid - No invalid [n].
 * @property {boolean | null} hasCitation - At least one valid citation; null for refusals.
 * @property {boolean | null} goldCited - Cites a chunk with grade > 0; null unless answerable and not refused.
 * @property {boolean} goldInContext - Some context chunk has grade > 0.
 * @property {"retrieval" | "generator" | null} falseRefusalCause - Only for refused answerable questions.
 */

/**
 * Grade of each context chunk against the question's evidence spans, in context order.
 * @param {Array<{ payload: ChunkSpan } | ChunkSpan>} contextChunks - The chunks sent to the LLM (RankedResults or payloads).
 * @param {ResolvedEvidence[]} spans - From resolveEvidence(); [] for unanswerable questions.
 * @returns {number[]}
 */
export function contextGrades(contextChunks, spans) {
    return contextChunks.map((c) => gradeChunk("payload" in c && c.payload ? c.payload : /** @type {ChunkSpan} */ (c), spans));
}

/**
 * @param {GenerationRecord} r
 * @returns {GenerationChecks}
 */
export function checkGeneration(r) {
    const cited = r.citedNumbers ?? [];
    const grades = r.contextGrades ?? [];
    const goldInContext = grades.some((g) => g > 0);
    return {
        citationValid: (r.invalidCitations ?? 0) === 0,
        hasCitation: r.refused ? null : cited.length > 0,
        goldCited: r.answerable && !r.refused ? cited.some((n) => (grades[n - 1] ?? 0) > 0) : null,
        goldInContext,
        falseRefusalCause: r.answerable && r.refused ? (goldInContext ? "generator" : "retrieval") : null,
    };
}

/**
 * numerator / denominator, or null when the denominator is 0.
 * @param {number} num
 * @param {number} den
 * @returns {number | null}
 */
export function rate(num, den) {
    return den > 0 ? num / den : null;
}

/** @param {number[]} xs */
function mean(xs) {
    return xs.length > 0 ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
}

/** @param {number[]} xs */
export function median(xs) {
    if (xs.length === 0) return null;
    const s = [...xs].sort((a, b) => a - b);
    const mid = Math.floor(s.length / 2);
    return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/**
 * Aggregate the deterministic checks over all answered questions (n_gen).
 * @param {GenerationRecord[]} records
 */
export function summarizeGeneration(records) {
    const checks = records.map((r) => ({r, c: checkGeneration(r)}));
    const nonRefusals = checks.filter(({r}) => !r.refused);
    const answerable = checks.filter(({r}) => r.answerable);
    const unanswerable = checks.filter(({r}) => !r.answerable);
    const answerableAnswered = answerable.filter(({r}) => !r.refused);
    const answerableRefused = answerable.filter(({r}) => r.refused);
    const byRetrieval = answerableRefused.filter(({c}) => c.falseRefusalCause === "retrieval").length;
    const tokens = records
        .map((r) => r.outputTokens)
        .filter((t) => typeof t === "number" && Number.isFinite(t));

    return {
        n_gen: records.length,
        citation_validity: rate(checks.filter(({c}) => c.citationValid).length, checks.length),
        citation_presence: rate(nonRefusals.filter(({c}) => c.hasCitation).length, nonRefusals.length),
        gold_cited_rate: rate(answerableAnswered.filter(({c}) => c.goldCited).length, answerableAnswered.length),
        correct_refusal_rate: rate(unanswerable.filter(({r}) => r.refused).length, unanswerable.length),
        false_refusal_rate: rate(answerableRefused.length, answerable.length),
        false_refusal_retrieval_rate: rate(byRetrieval, answerable.length),
        false_refusal_generator_rate: rate(answerableRefused.length - byRetrieval, answerable.length),
        answer_tokens_mean: mean(tokens),
        answer_tokens_median: median(tokens),
        counts: {
            answerable: answerable.length,
            unanswerable: unanswerable.length,
            refusals: checks.length - nonRefusals.length,
            invalid_citations: records.reduce((sum, r) => sum + (r.invalidCitations ?? 0), 0),
            answers_with_invalid_citations: checks.filter(({c}) => !c.citationValid).length,
            false_refusals_retrieval: byRetrieval,
            false_refusals_generator: answerableRefused.length - byRetrieval,
        },
    };
}

/**
 * Aggregate the judge results. Items with status "judge_error" are left out of their metric and counted;
 * "skipped" items (refusals for faithfulness, unanswerable questions for correctness) are left out too.
 *
 * @param {object} results
 * @param {import("../judge/faithfulness.js").FaithfulnessResult[]} [results.faithfulness]
 * @param {import("../judge/correctness.js").CorrectnessResult[]} [results.correctness]
 */
export function summarizeJudge({faithfulness = [], correctness = []} = {}) {
    const faithOk = faithfulness.filter((f) => f.status === "ok");
    const faithScored = faithOk.filter((f) => f.faithfulness !== null);
    const relevance = faithOk.map((f) => f.relevance).filter((x) => typeof x === "number");
    const correctOk = correctness.filter((c) => c.status === "ok" && c.correctness !== null);
    const errorsBy = (list) => {
        const out = {};
        for (const item of list) if (item.status === "judge_error") out[item.reason ?? "unknown"] = (out[item.reason ?? "unknown"] ?? 0) + 1;
        return out;
    };

    return {
        faithfulness: mean(faithScored.map((f) => f.faithfulness)),
        fully_faithful_rate: rate(faithScored.filter((f) => f.fullyFaithful).length, faithScored.length),
        relevance_mean: mean(relevance),
        judge_refusals: faithOk.filter((f) => f.isRefusal).length,
        correctness: mean(correctOk.map((c) => c.correctness)),
        n_faithfulness: faithScored.length,
        n_correctness: correctOk.length,
        judge_errors: {
            faithfulness: faithfulness.filter((f) => f.status === "judge_error").length,
            correctness: correctness.filter((c) => c.status === "judge_error").length,
            by_reason: {faithfulness: errorsBy(faithfulness), correctness: errorsBy(correctness)},
        },
    };
}
