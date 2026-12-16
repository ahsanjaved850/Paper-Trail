import {describe, expect, it} from "vitest";
import {
    checkGeneration,
    contextGrades,
    median,
    rate,
    summarizeGeneration,
    summarizeJudge,
} from "../src/eval/metrics/generation.js";

// Toy records with hand-computed answers (PRD §14.3). No LLM, no I/O.

/** @returns {import("../src/eval/metrics/generation.js").GenerationRecord} */
function rec(overrides) {
    return {id: "q", answerable: true, refused: false, citedNumbers: [1], invalidCitations: 0, contextGrades: [2, 0, 0, 0, 0], outputTokens: 50, ...overrides};
}

describe("contextGrades", () => {
    const spans = [{paperId: "p1v1", quote: "x", required: true, charStart: 100, charEnd: 200}];
    it("grades each context chunk against the spans, in context order", () => {
        const chunks = [
            {payload: {paperId: "p1v1", charStart: 0, charEnd: 50}},    // no overlap → 0
            {payload: {paperId: "p1v1", charStart: 90, charEnd: 300}},  // covers 100% → 2
            {payload: {paperId: "p1v1", charStart: 150, charEnd: 400}}, // 50% → 1
            {paperId: "p2v1", charStart: 100, charEnd: 200},            // other paper → 0 (bare payload)
        ];
        expect(contextGrades(chunks, spans)).toEqual([0, 2, 1, 0]);
    });

    it("is all zeros for an unanswerable question (no spans)", () => {
        expect(contextGrades([{payload: {paperId: "p1v1", charStart: 0, charEnd: 999}}], [])).toEqual([0]);
    });
});

describe("checkGeneration", () => {
    it("flags invalid citations and gold citations", () => {
        expect(checkGeneration(rec({invalidCitations: 1}))).toMatchObject({citationValid: false, hasCitation: true, goldCited: true});
        expect(checkGeneration(rec({citedNumbers: [2]}))).toMatchObject({goldCited: false, goldInContext: true});
    });

    it("treats a citation of a missing context position as not gold", () => {
        expect(checkGeneration(rec({citedNumbers: [9]})).goldCited).toBe(false);
    });

    it("has no citation presence or gold-cited value for refusals", () => {
        const c = checkGeneration(rec({refused: true, citedNumbers: []}));
        expect(c.hasCitation).toBeNull();
        expect(c.goldCited).toBeNull();
    });

    it("splits false refusals into retrieval- and generator-caused", () => {
        expect(checkGeneration(rec({refused: true, citedNumbers: [], contextGrades: [0, 1]})).falseRefusalCause).toBe("generator");
        expect(checkGeneration(rec({refused: true, citedNumbers: [], contextGrades: [0, 0]})).falseRefusalCause).toBe("retrieval");
        // refused without an LLM call: nothing passed the thresholds, empty context
        expect(checkGeneration(rec({refused: true, citedNumbers: [], contextGrades: [], outputTokens: null})).falseRefusalCause).toBe("retrieval");
    });

    it("has no false-refusal cause for unanswerable questions", () => {
        expect(checkGeneration(rec({answerable: false, refused: true, citedNumbers: [], contextGrades: [0]})).falseRefusalCause).toBeNull();
        expect(checkGeneration(rec({answerable: false})).goldCited).toBeNull();
    });

    it("counts a citation of a partial (grade 1) chunk as gold", () => {
        expect(checkGeneration(rec({citedNumbers: [3], contextGrades: [0, 0, 1]}))).toEqual({
            citationValid: true, hasCitation: true, goldCited: true, goldInContext: true, falseRefusalCause: null,
        });
    });

    it("treats missing citedNumbers, contextGrades and invalidCitations as empty / 0", () => {
        expect(checkGeneration(/** @type {any} */ ({id: "q", answerable: true, refused: false}))).toEqual({
            citationValid: true, hasCitation: false, goldCited: false, goldInContext: false, falseRefusalCause: null,
        });
    });
});

describe("summarizeGeneration", () => {
    // 6 answerable, 4 unanswerable.
    const records = [
        rec({id: "a1"}),                                                                  // answered, gold cited
        rec({id: "a2", citedNumbers: [2]}),                                               // answered, not gold
        rec({id: "a3", citedNumbers: [], outputTokens: 30}),                              // answered, no citation
        rec({id: "a4", invalidCitations: 2, outputTokens: 70}),                           // answered, gold, 2 invalid stripped
        rec({id: "a5", refused: true, citedNumbers: [], contextGrades: [0, 2], outputTokens: 10}), // generator false refusal
        rec({id: "a6", refused: true, citedNumbers: [], contextGrades: [], outputTokens: null}),   // retrieval false refusal, no LLM
        rec({id: "u1", answerable: false, refused: true, citedNumbers: [], contextGrades: [0], outputTokens: 10}),
        rec({id: "u2", answerable: false, refused: true, citedNumbers: [], contextGrades: [], outputTokens: null}),
        rec({id: "u3", answerable: false, refused: true, citedNumbers: [], contextGrades: [0], outputTokens: 10}),
        rec({id: "u4", answerable: false, citedNumbers: [1], contextGrades: [0], outputTokens: 80}), // hallucinated answer
    ];
    const s = summarizeGeneration(records);

    it("counts n_gen over every question", () => expect(s.n_gen).toBe(10));
    it("citation validity: 9 of 10 answers have no invalid [n]", () => expect(s.citation_validity).toBeCloseTo(0.9));
    it("citation presence: 4 of 5 non-refusals cite something", () => expect(s.citation_presence).toBeCloseTo(0.8));
    it("gold-cited rate: 2 of 4 answerable non-refusals cite a gold chunk", () => expect(s.gold_cited_rate).toBeCloseTo(0.5));
    it("correct refusal rate: 3 of 4 unanswerable refused", () => expect(s.correct_refusal_rate).toBeCloseTo(0.75));
    it("false refusal rate: 2 of 6 answerable, 1 retrieval + 1 generator", () => {
        expect(s.false_refusal_rate).toBeCloseTo(2 / 6);
        expect(s.false_refusal_retrieval_rate).toBeCloseTo(1 / 6);
        expect(s.false_refusal_generator_rate).toBeCloseTo(1 / 6);
        expect(s.counts).toMatchObject({false_refusals_retrieval: 1, false_refusals_generator: 1});
    });

    it("answer length over the answers the LLM wrote", () => {
        // tokens: 50, 50, 30, 70, 10, 10, 10, 80 → mean 38.75, median (30 + 50) / 2 = 40
        expect(s.answer_tokens_mean).toBeCloseTo(38.75);
        expect(s.answer_tokens_median).toBe(40);
    });

    it("counts invalid citations and refusals", () => {
        expect(s.counts).toMatchObject({answerable: 6, unanswerable: 4, refusals: 5, invalid_citations: 2, answers_with_invalid_citations: 1});
    });

    it("reports null, not 0, for an empty denominator", () => {
        const onlyAnswerable = summarizeGeneration([rec({})]);
        expect(onlyAnswerable.correct_refusal_rate).toBeNull();
        expect(summarizeGeneration([]).citation_validity).toBeNull();
        expect(summarizeGeneration([]).answer_tokens_mean).toBeNull();
    });

    it("ignores non-finite token counts", () => {
        // finite tokens: [20] → mean 20 / 1 = 20, median 20; NaN and Infinity are dropped
        const t = summarizeGeneration([rec({outputTokens: NaN}), rec({outputTokens: Infinity}), rec({outputTokens: 20})]);
        expect(t.answer_tokens_mean).toBe(20);
        expect(t.answer_tokens_median).toBe(20);
    });

    it("gives null answerable-side rates when every question is unanswerable", () => {
        const u = summarizeGeneration([rec({answerable: false, refused: true, citedNumbers: [], contextGrades: [], outputTokens: null})]);
        expect(u).toMatchObject({
            citation_validity: 1, correct_refusal_rate: 1, citation_presence: null, gold_cited_rate: null,
            false_refusal_rate: null, false_refusal_retrieval_rate: null, false_refusal_generator_rate: null,
        });
    });
});

describe("helpers", () => {
    it("rate and median", () => {
        expect(rate(1, 0)).toBeNull();
        expect(rate(1, 4)).toBe(0.25);
        expect(median([3, 1, 2])).toBe(2);
        expect(median([])).toBeNull();
    });

    it("median sorts a copy, not its input", () => {
        const xs = [5, 1, 4, 2];
        expect(median(xs)).toBe(3); // sorted 1, 2, 4, 5 → (2 + 4) / 2 = 3
        expect(xs).toEqual([5, 1, 4, 2]);
    });
});

describe("summarizeJudge", () => {
    const ok = (o) => ({status: "ok", supported: 0, total: 0, judge: {}, meta: null, ...o});
    const faithfulness = [
        ok({faithfulness: 1, fullyFaithful: true, relevance: 2, isRefusal: false}),
        ok({faithfulness: 0.5, fullyFaithful: false, relevance: 1, isRefusal: false}),
        ok({faithfulness: null, fullyFaithful: null, relevance: 0, isRefusal: true}),        // soft refusal: excluded
        {status: "skipped", reason: "refusal", faithfulness: null, fullyFaithful: null, relevance: null, isRefusal: null},
        {status: "judge_error", reason: "invalid_json", faithfulness: null, fullyFaithful: null, relevance: null, isRefusal: null},
        {status: "judge_error", reason: "truncated", faithfulness: null, fullyFaithful: null, relevance: null, isRefusal: null},
    ];
    const correctness = [
        {status: "ok", correctness: 1, judged: true},
        {status: "ok", correctness: 0, judged: false, reason: "refusal"},   // refusal of an answerable question counts as 0
        {status: "ok", correctness: 0.5, judged: true},
        {status: "skipped", reason: "no_key_facts", correctness: null, judged: false},
        {status: "judge_error", reason: "timeout", correctness: null, judged: true},
    ];
    const s = summarizeJudge(/** @type {any} */ ({faithfulness, correctness}));

    it("faithfulness averages judged non-refusals only, never judge errors", () => {
        expect(s.faithfulness).toBeCloseTo(0.75);
        expect(s.n_faithfulness).toBe(2);
        expect(s.fully_faithful_rate).toBeCloseTo(0.5);
    });

    it("relevance averages every ok call-1 reply", () => expect(s.relevance_mean).toBeCloseTo(1));
    it("counts the judge's own refusals", () => expect(s.judge_refusals).toBe(1));
    it("correctness averages ok items, including refusals scored 0, and leaves errors out", () => {
        expect(s.correctness).toBeCloseTo(0.5);
        expect(s.n_correctness).toBe(3);
    });

    it("counts judge errors by metric and reason", () => {
        expect(s.judge_errors).toEqual({
            faithfulness: 2,
            correctness: 1,
            by_reason: {faithfulness: {invalid_json: 1, truncated: 1}, correctness: {timeout: 1}},
        });
    });

    it("all-error input gives null metrics, not 0", () => {
        const e = summarizeJudge(/** @type {any} */ ({faithfulness: [faithfulness[4]], correctness: [correctness[4]]}));
        expect(e.faithfulness).toBeNull();
        expect(e.correctness).toBeNull();
    });

    it("with no input gives null metrics and zero errors", () => {
        expect(summarizeJudge()).toEqual({
            faithfulness: null, fully_faithful_rate: null, relevance_mean: null, judge_refusals: 0, correctness: null,
            n_faithfulness: 0, n_correctness: 0,
            judge_errors: {faithfulness: 0, correctness: 0, by_reason: {faithfulness: {}, correctness: {}}},
        });
    });

    it("files a judge error without a reason under \"unknown\"", () => {
        const e = summarizeJudge(/** @type {any} */ ({faithfulness: [{status: "judge_error"}], correctness: [{status: "judge_error"}, {status: "judge_error", reason: "timeout"}]}));
        expect(e.judge_errors.by_reason).toEqual({faithfulness: {unknown: 1}, correctness: {unknown: 1, timeout: 1}});
    });
});
