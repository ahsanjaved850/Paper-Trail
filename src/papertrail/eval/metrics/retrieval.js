// Retrieval metrics (PRD §14.2). Pure functions, no I/O.
//
// Per question, on the ranked list every config returns (EVAL_TOP_K long), with graded relevance from
// resolveEvidence.js (PRD §14.1):
//   hit@k               1 if some chunk in the top k has grade > 0
//   evidence_recall@k   fraction of the question's evidence spans covered (grade >= 1 against that span)
//                       by at least one chunk in the top k. The primary metric: fair across chunk sizes.
//   mrr@10              1 / rank of the first relevant chunk within the top 10, else 0
//   ndcg@10             DCG@10 / IDCG@10, linear gain g, discount log2(i + 1). IDCG uses the ideal ordering
//                       of ALL relevant chunks in the collection, not only the retrieved ones.
//   paper_hit@5         1 if any of the top 5 comes from a gold paper (sanity check)
// at k in EVAL_KS = {1, 5, 10, 20}. Macro-averaged over answerable questions only (n_ret); unanswerable
// questions are scored by the generation metrics instead.
//
// The fixed cut-offs 10 (MRR, nDCG) and 5 (paper hit) are part of the metric definitions in the PRD, so
// they live here as named defaults rather than in config.js.

import {EVAL_KS} from "../../config.js";
import {gradeChunk, spansCovered} from "../resolveEvidence.js";

/** @typedef {import("../../types.js").ResolvedEvidence} ResolvedEvidence */
/** @typedef {import("../../types.js").RankedResult} RankedResult */
/** @typedef {import("../resolveEvidence.js").ChunkSpan} ChunkSpan */

const MRR_K = 10;
const NDCG_K = 10;
const PAPER_HIT_K = 5;

/** Flat metric record for one question, e.g. { "hit@5": 1, "evidence_recall@5": 0.5, "mrr@10": 0.33, ... }. */
/** @typedef {Record<string, number>} RetrievalMetrics */

/**
 * @typedef {object} QuestionRetrievalScore
 * @property {RetrievalMetrics} metrics
 * @property {number[]} grades - Grade (0/1/2) of each ranked chunk, in rank order (for per_question.jsonl).
 * @property {number} relevantInCollection - Chunks in the collection with grade > 0 (the IDCG pool).
 */

/**
 * @param {RankedResult | ChunkSpan} item
 * @returns {ChunkSpan}
 */
function toChunkSpan(item) {
    return "payload" in item && item.payload ? item.payload : /** @type {ChunkSpan} */ (item);
}

/**
 * hit@k: 1 if any of the first k grades is > 0.
 * @param {number[]} grades - Grades in rank order.
 * @param {number} k
 * @returns {0 | 1}
 */
export function hitAtK(grades, k) {
    return grades.slice(0, k).some((g) => g > 0) ? 1 : 0;
}

/**
 * evidence recall@k: fraction of spans covered by at least one of the first k chunks.
 * @param {boolean[][]} coverage - coverage[rank][span]: whether the chunk at that rank covers that span.
 * @param {number} spanCount - Number of evidence spans of the question.
 * @param {number} k
 * @returns {number} In [0, 1]; 0 when the question has no spans.
 */
export function evidenceRecallAtK(coverage, spanCount, k) {
    if (spanCount === 0) return 0;
    let covered = 0;
    for (let s = 0; s < spanCount; s++) {
        if (coverage.slice(0, k).some((row) => row[s])) covered++;
    }
    return covered / spanCount;
}

/**
 * Reciprocal rank of the first relevant chunk within the first k, else 0.
 * @param {number[]} grades
 * @param {number} [k]
 * @returns {number}
 */
export function mrrAtK(grades, k = MRR_K) {
    const index = grades.slice(0, k).findIndex((g) => g > 0);
    return index === -1 ? 0 : 1 / (index + 1);
}

/**
 * DCG@k with linear gain: sum over i = 1..k of g_i / log2(i + 1).
 * @param {number[]} grades
 * @param {number} k
 * @returns {number}
 */
export function dcgAtK(grades, k) {
    let sum = 0;
    grades.slice(0, k).forEach((g, i) => {
        sum += g / Math.log2(i + 2);
    });
    return sum;
}

/**
 * nDCG@k. `idealGrades` are the grades of all relevant chunks in the collection (any order).
 * Returns 0 when there is no relevant chunk in the collection (IDCG = 0).
 * @param {number[]} grades
 * @param {number[]} idealGrades
 * @param {number} [k]
 * @returns {number}
 */
export function ndcgAtK(grades, idealGrades, k = NDCG_K) {
    const ideal = [...idealGrades].sort((a, b) => b - a);
    const idcg = dcgAtK(ideal, k);
    return idcg === 0 ? 0 : dcgAtK(grades, k) / idcg;
}

/**
 * paper hit@k: 1 if any of the first k chunks is from a gold paper.
 * @param {string[]} rankedPaperIds
 * @param {Iterable<string>} goldPaperIds
 * @param {number} [k]
 * @returns {0 | 1}
 */
export function paperHitAtK(rankedPaperIds, goldPaperIds, k = PAPER_HIT_K) {
    const gold = new Set(goldPaperIds);
    return rankedPaperIds.slice(0, k).some((id) => gold.has(id)) ? 1 : 0;
}

/**
 * Grades (> 0 only) of every chunk in the collection against the question's spans: the IDCG pool.
 * @param {Iterable<ChunkSpan>} collection - Every chunk of the collection (PreparedChunk payloads).
 * @param {ResolvedEvidence[]} spans
 * @returns {number[]}
 */
export function idealGrades(collection, spans) {
    const goldPapers = new Set(spans.map((s) => s.paperId));
    const grades = [];
    for (const chunk of collection) {
        if (!goldPapers.has(chunk.paperId)) continue;
        const g = gradeChunk(chunk, spans);
        if (g > 0) grades.push(g);
    }
    return grades;
}

/**
 * Every retrieval metric for one answerable question.
 *
 * @param {object} args
 * @param {(RankedResult | ChunkSpan)[]} args.ranked - Best first, EVAL_TOP_K long.
 * @param {ResolvedEvidence[]} args.spans - The question's resolved evidence.
 * @param {Iterable<ChunkSpan>} args.collection - Every chunk in the collection, for IDCG.
 * @param {readonly number[]} [args.ks] - Cut-offs; defaults to EVAL_KS.
 * @returns {QuestionRetrievalScore}
 */
export function scoreQuestion({ranked, spans, collection, ks = EVAL_KS}) {
    const chunks = ranked.map(toChunkSpan);
    const grades = chunks.map((c) => gradeChunk(c, spans));
    const coverage = chunks.map((c) => spansCovered(c, spans));
    const ideal = idealGrades(collection, spans);

    /** @type {RetrievalMetrics} */
    const metrics = {};
    for (const k of ks) {
        metrics[`hit@${k}`] = hitAtK(grades, k);
        metrics[`evidence_recall@${k}`] = evidenceRecallAtK(coverage, spans.length, k);
    }
    metrics[`mrr@${MRR_K}`] = mrrAtK(grades, MRR_K);
    metrics[`ndcg@${NDCG_K}`] = ndcgAtK(grades, ideal, NDCG_K);
    metrics[`paper_hit@${PAPER_HIT_K}`] = paperHitAtK(
        chunks.map((c) => c.paperId),
        spans.map((s) => s.paperId),
        PAPER_HIT_K
    );
    return {metrics, grades, relevantInCollection: ideal.length};
}

/**
 * Mean of each metric over the given records. Keys come from the first record.
 * @param {RetrievalMetrics[]} records
 * @returns {RetrievalMetrics} Empty object for no records.
 */
export function macroAverage(records) {
    if (records.length === 0) return {};
    /** @type {RetrievalMetrics} */
    const out = {};
    for (const key of Object.keys(records[0])) {
        out[key] = records.reduce((sum, r) => sum + (r[key] ?? 0), 0) / records.length;
    }
    return out;
}

/**
 * Macro-averaged retrieval metrics over the answerable questions, overall and by question type.
 * Unanswerable questions are skipped (they are scored by generation metrics).
 *
 * @param {{ type: string, answerable: boolean, metrics: RetrievalMetrics }[]} perQuestion
 * @returns {{ n_ret: number, overall: RetrievalMetrics, byType: Record<string, { n: number, metrics: RetrievalMetrics }> }}
 */
export function summarizeRetrieval(perQuestion) {
    const answerable = perQuestion.filter((q) => q.answerable);
    /** @type {Record<string, RetrievalMetrics[]>} */
    const groups = {};
    for (const q of answerable) (groups[q.type] ??= []).push(q.metrics);
    /** @type {Record<string, { n: number, metrics: RetrievalMetrics }>} */
    const byType = {};
    for (const [type, records] of Object.entries(groups)) {
        byType[type] = {n: records.length, metrics: macroAverage(records)};
    }
    return {n_ret: answerable.length, overall: macroAverage(answerable.map((q) => q.metrics)), byType};
}
