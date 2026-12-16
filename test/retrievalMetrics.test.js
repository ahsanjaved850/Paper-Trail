import {describe, expect, it} from "vitest";
import {
    dcgAtK,
    evidenceRecallAtK,
    hitAtK,
    idealGrades,
    macroAverage,
    mrrAtK,
    ndcgAtK,
    paperHitAtK,
    scoreQuestion,
    summarizeRetrieval,
} from "../src/eval/metrics/retrieval.js";

const LOG2_3 = Math.log2(3); // 1.58496...
const LOG2_5 = Math.log2(5); // 2.32193...

describe("rank-based primitives", () => {
    const grades = [0, 2, 1, 0, 0];

    it("hit@k", () => {
        expect(hitAtK(grades, 1)).toBe(0);
        expect(hitAtK(grades, 2)).toBe(1);
        expect(hitAtK(grades, 20)).toBe(1); // k beyond the list is fine
        expect(hitAtK([0, 0, 0], 5)).toBe(0);
    });

    it("MRR@10 is 1 / rank of the first relevant chunk, 0 if none in the top 10", () => {
        expect(mrrAtK(grades)).toBe(0.5);
        expect(mrrAtK([1])).toBe(1);
        expect(mrrAtK([...Array(10).fill(0), 2])).toBe(0); // first relevant at rank 11
        expect(mrrAtK([...Array(9).fill(0), 1])).toBeCloseTo(0.1, 12);
    });

    it("DCG uses linear gain and log2(i + 1)", () => {
        // 2/log2(3) + 1/log2(4) = 1.26186 + 0.5
        expect(dcgAtK(grades, 10)).toBeCloseTo(2 / LOG2_3 + 0.5, 12);
        expect(dcgAtK(grades, 1)).toBe(0);
    });

    it("nDCG@10 divides by the ideal ordering of all relevant chunks", () => {
        // ideal [2, 1]: IDCG = 2 + 1/log2(3) = 2.63093; nDCG = 1.76186 / 2.63093 = 0.66967
        expect(ndcgAtK(grades, [1, 2])).toBeCloseTo((2 / LOG2_3 + 0.5) / (2 + 1 / LOG2_3), 12);
        expect(ndcgAtK(grades, [1, 2])).toBeCloseTo(0.66967, 4);
    });

    it("nDCG counts relevant chunks the ranking missed (IDCG over the collection)", () => {
        // ranked [2, 0, 0]; collection has [2, 2, 1]: IDCG = 2 + 2/log2(3) + 1/2 = 3.76186; nDCG = 2 / 3.76186
        expect(ndcgAtK([2, 0, 0], [2, 2, 1])).toBeCloseTo(2 / (2 + 2 / LOG2_3 + 0.5), 12);
        expect(ndcgAtK([2, 0, 0], [2, 2, 1])).toBeCloseTo(0.53165, 4);
    });

    it("nDCG is 1 for a perfect ranking and 0 when nothing is relevant anywhere", () => {
        expect(ndcgAtK([2, 1, 1, 0], [2, 1, 1])).toBeCloseTo(1, 12);
        expect(ndcgAtK([0, 0], [])).toBe(0);
    });

    it("nDCG@10 ignores ranks beyond 10, also in the ideal list", () => {
        const ranked = [...Array(10).fill(0), 2];
        expect(ndcgAtK(ranked, [2])).toBe(0);
        const ideal = Array(12).fill(1);
        expect(ndcgAtK(Array(10).fill(1), ideal)).toBeCloseTo(1, 12);
    });

    it("evidence recall@k: fraction of spans covered by some top-k chunk", () => {
        const coverage = [[false, false], [true, false], [false, false], [false, true]];
        expect(evidenceRecallAtK(coverage, 2, 1)).toBe(0);
        expect(evidenceRecallAtK(coverage, 2, 2)).toBe(0.5);
        expect(evidenceRecallAtK(coverage, 2, 3)).toBe(0.5);
        expect(evidenceRecallAtK(coverage, 2, 5)).toBe(1);
        expect(evidenceRecallAtK([[true, true]], 2, 1)).toBe(1); // one chunk can cover both spans
        expect(evidenceRecallAtK([], 0, 5)).toBe(0);
    });

    it("paper hit@5", () => {
        expect(paperHitAtK(["a", "b", "c", "d", "e", "gold"], ["gold"])).toBe(0);
        expect(paperHitAtK(["a", "b", "c", "d", "gold"], ["gold"])).toBe(1);
        expect(paperHitAtK(["x", "gold2"], new Set(["gold1", "gold2"]), 1)).toBe(0);
    });
});

describe("scoreQuestion (toy collection, hand-computed)", () => {
    const P1 = "1111.11111v1";
    const P2 = "2222.22222v1";
    const P3 = "3333.33333v1";
    const spans = [
        {paperId: P1, quote: "a", required: true, charStart: 100, charEnd: 200}, // span A, 100 chars
        {paperId: P2, quote: "b", required: false, charStart: 500, charEnd: 540}, // span B, 40 chars
    ];
    const c1 = {paperId: P1, charStart: 0, charEnd: 110}; // 10 of A = 10%, < 80 chars -> 0
    const c2 = {paperId: P1, charStart: 90, charEnd: 300}; // all of A -> 2
    const c3 = {paperId: P2, charStart: 520, charEnd: 900}; // 20 of B = 50% -> 1
    const c4 = {paperId: P2, charStart: 0, charEnd: 100}; // gold paper, no overlap -> 0
    const c5 = {paperId: P3, charStart: 100, charEnd: 200}; // same offsets as A, other paper -> 0
    const c6 = {paperId: P1, charStart: 150, charEnd: 260}; // 50 of A = 50% -> 1 (not retrieved)
    const collection = [c1, c2, c3, c4, c5, c6];
    /** @returns {import("../src/types.js").RankedResult} */
    const asResult = (/** @type {any} */ payload, /** @type {number} */ i) => ({chunkId: `c${i}`, payload, score: 1 - i / 10, source: "rrf"});

    it("computes every metric at every k", () => {
        const ranked = [c5, c1, c3, c2, c4].map(asResult);
        const {metrics, grades, relevantInCollection} = scoreQuestion({ranked, spans, collection});

        expect(grades).toEqual([0, 0, 1, 2, 0]);
        expect(relevantInCollection).toBe(3); // c2, c3, c6

        expect(metrics["hit@1"]).toBe(0);
        expect(metrics["hit@5"]).toBe(1);
        expect(metrics["hit@10"]).toBe(1);
        expect(metrics["hit@20"]).toBe(1);
        expect(metrics["evidence_recall@1"]).toBe(0);
        expect(metrics["evidence_recall@5"]).toBe(1);
        expect(metrics["mrr@10"]).toBeCloseTo(1 / 3, 12);
        // DCG = 1/log2(4) + 2/log2(5) = 1.36135; IDCG over [2, 1, 1] = 2 + 1/log2(3) + 1/2 = 3.13093
        expect(metrics["ndcg@10"]).toBeCloseTo((0.5 + 2 / LOG2_5) / (2 + 1 / LOG2_3 + 0.5), 12);
        expect(metrics["ndcg@10"]).toBeCloseTo(0.43481, 4);
        expect(metrics["paper_hit@5"]).toBe(1);
        expect(Object.keys(metrics).sort()).toEqual([
            "evidence_recall@1", "evidence_recall@10", "evidence_recall@20", "evidence_recall@5",
            "hit@1", "hit@10", "hit@20", "hit@5", "mrr@10", "ndcg@10", "paper_hit@5",
        ]);
    });

    it("accepts bare chunk spans as well as RankedResults", () => {
        const a = scoreQuestion({ranked: [c2, c3], spans, collection});
        const b = scoreQuestion({ranked: [c2, c3].map(asResult), spans, collection});
        expect(a.metrics).toEqual(b.metrics);
        expect(a.metrics["hit@1"]).toBe(1);
        expect(a.metrics["evidence_recall@1"]).toBe(0.5);
        expect(a.metrics["evidence_recall@5"]).toBe(1);
    });

    it("paper hit@5 is 0 when the top 5 are all from other papers", () => {
        const other = {paperId: P3, charStart: 0, charEnd: 10};
        const {metrics} = scoreQuestion({ranked: [other, other, other, other, other, c2], spans, collection});
        expect(metrics["paper_hit@5"]).toBe(0);
        expect(metrics["hit@5"]).toBe(0);
        expect(metrics["hit@10"]).toBe(1);
        expect(metrics["mrr@10"]).toBeCloseTo(1 / 6, 12);
    });

    it("idealGrades keeps only relevant chunks from gold papers", () => {
        expect(idealGrades(collection, spans).sort()).toEqual([1, 1, 2]);
    });

    it("custom ks: a sub-threshold overlap does not count as covering a span (hand-computed)", () => {
        // ranked [c5, c1, c3, c2, c4]
        //   rank 1 c5: other paper                 -> grade 0, covers nothing
        //   rank 2 c1: 10 of A's 100 chars (10%)   -> grade 0, so it does NOT cover A
        //   rank 3 c3: 20 of B's 40 chars (50%)    -> grade 1, covers B
        //   rank 4 c2: all of A                    -> grade 2, covers A
        // hit@2 = 0; hit@3 = hit@4 = 1
        // evidence_recall@2 = 0/2 = 0; @3 = 1/2 (B) = 0.5; @4 = 2/2 (A, B) = 1
        // mrr@10, ndcg@10 and paper_hit@5 keep their fixed cut-offs whatever ks is:
        //   mrr@10 = 1/3; paper_hit@5 = 1 (c1 is from gold paper P1)
        const ranked = [c5, c1, c3, c2, c4];
        const {metrics} = scoreQuestion({ranked, spans, collection, ks: [2, 3, 4]});
        expect(metrics).toEqual({
            "hit@2": 0, "evidence_recall@2": 0,
            "hit@3": 1, "evidence_recall@3": 0.5,
            "hit@4": 1, "evidence_recall@4": 1,
            "mrr@10": expect.closeTo(1 / 3, 12),
            // same ranking as the first test: DCG = 1/log2(4) + 2/log2(5); IDCG = 2 + 1/log2(3) + 1/2
            "ndcg@10": expect.closeTo((0.5 + 2 / LOG2_5) / (2 + 1 / LOG2_3 + 0.5), 12),
            "paper_hit@5": 1,
        });
    });
});

describe("macro-averaging", () => {
    it("averages each metric over questions", () => {
        expect(macroAverage([{"hit@1": 1, "mrr@10": 1}, {"hit@1": 0, "mrr@10": 0.5}])).toEqual({"hit@1": 0.5, "mrr@10": 0.75});
        expect(macroAverage([])).toEqual({});
    });

    it("summarizeRetrieval skips unanswerable questions and breaks down by type", () => {
        const summary = summarizeRetrieval([
            {type: "factoid", answerable: true, metrics: {"hit@5": 1}},
            {type: "factoid", answerable: true, metrics: {"hit@5": 0}},
            {type: "method", answerable: true, metrics: {"hit@5": 1}},
            {type: "unanswerable", answerable: false, metrics: {"hit@5": 0}},
        ]);
        expect(summary.n_ret).toBe(3);
        expect(summary.overall["hit@5"]).toBeCloseTo(2 / 3, 12);
        expect(summary.byType).toEqual({
            factoid: {n: 2, metrics: {"hit@5": 0.5}},
            method: {n: 1, metrics: {"hit@5": 1}},
        });
    });
});
