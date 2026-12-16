import {describe, expect, it} from "vitest";
import {FINAL_TOP_K, RRF_K} from "../src/config.js";
import {rrf} from "../src/retrieval/rrf.js";

/** @param {string} id @param {number} [score] */
const item = (id, score = 1) => ({chunkId: id, payload: {chunkId: id, text: `text ${id}`}, score, source: "dense"});

describe("rrf", () => {
    it("adds 1/(k + rank) across lists and sorts by the fused score", () => {
        const out = rrf([[item("a"), item("b")], [item("b"), item("c")]], {k: 60, topN: 10});
        expect(out.map((r) => r.chunkId)).toEqual(["b", "a", "c"]);
        expect(out[0].score).toBeCloseTo(1 / 61 + 1 / 62, 12);
        expect(out[1].score).toBeCloseTo(1 / 61, 12);
        expect(out[2].score).toBeCloseTo(1 / 62, 12);
        expect(out.every((r) => r.source === "rrf")).toBe(true);
    });

    it("defaults k to RRF_K and topN to FINAL_TOP_K", () => {
        const list = Array.from({length: 12}, (_, i) => item(`c${i}`));
        const out = rrf([list]);
        expect(out).toHaveLength(FINAL_TOP_K);
        expect(out[0].score).toBeCloseTo(1 / (RRF_K + 1), 12);
    });

    it("matches on chunkId, not on text or payload identity", () => {
        const a1 = {chunkId: "same", payload: {chunkId: "same", text: "one copy"}};
        const a2 = {chunkId: "same", payload: {chunkId: "same", text: "another copy"}};
        const out = rrf([[a1], [a2]], {topN: 5});
        expect(out).toHaveLength(1);
        expect(out[0].payload.text).toBe("one copy"); // first-seen payload kept
    });

    it("is null-safe: skips null lists, null items and items without payload or chunkId", () => {
        const out = rrf([null, undefined, [null, {chunkId: "x"}, {payload: null, chunkId: "y"}, item("z")]], {topN: 5});
        expect(out.map((r) => r.chunkId)).toEqual(["z"]);
        expect(out[0].score).toBeCloseTo(1 / (RRF_K + 1), 12); // z is the first usable item: rank 1
    });

    it("falls back to payload.chunkId when the item has none", () => {
        const out = rrf([[{payload: {chunkId: "p"}}]], {topN: 5});
        expect(out[0].chunkId).toBe("p");
    });

    it("counts a chunk that repeats inside one list once, at its best rank", () => {
        const out = rrf([[item("a"), item("a"), item("b")]], {k: 60, topN: 5});
        expect(out.find((r) => r.chunkId === "a").score).toBeCloseTo(1 / 61, 12);
        expect(out.find((r) => r.chunkId === "b").score).toBeCloseTo(1 / 63, 12);
    });

    it("applies per-list weights", () => {
        const out = rrf([[item("a")], [item("b")]], {k: 0, topN: 5, weights: [1, 3]});
        expect(out.map((r) => [r.chunkId, r.score])).toEqual([["b", 3], ["a", 1]]);
    });

    it("keeps first-seen order for ties (deterministic)", () => {
        const out = rrf([[item("a")], [item("b")]], {topN: 5});
        expect(out.map((r) => r.chunkId)).toEqual(["a", "b"]);
    });

    it("returns [] for no lists and validates its options", () => {
        expect(rrf([], {topN: 5})).toEqual([]);
        expect(rrf(null)).toEqual([]);
        expect(() => rrf([[item("a")]], {topN: -1})).toThrow(/topN/);
        expect(() => rrf([[item("a")]], {k: Number.NaN})).toThrow(/k must/);
        expect(() => rrf([[item("a")]], {weights: [1, 2]})).toThrow(/weights/);
    });

    it("breaks an exact tie from swapped ranks by first-seen order, also when topN cuts between the tied chunks", () => {
        // dense [a, b, c], bm25 [c, b, a], k = 60:
        //   a = 1/(60+1) + 1/(60+3) = 1/61 + 1/63 ≈ 0.0322665
        //   c = 1/(60+3) + 1/(60+1) = the same two terms, so exactly equal to a
        //   b = 1/(60+2) + 1/(60+2) = 2/62 ≈ 0.0322581 (< a: 1/61 + 1/63 > 2/62 because 1/x is convex)
        const out = rrf([[item("a"), item("b"), item("c")], [item("c"), item("b"), item("a")]], {k: 60, topN: 10});
        expect(out.map((r) => r.chunkId)).toEqual(["a", "c", "b"]); // a seen before c (list 1, rank 1)
        expect(out[0].score).toBe(out[1].score);
        expect(out[0].score).toBeCloseTo(1 / 61 + 1 / 63, 12);
        expect(out[2].score).toBeCloseTo(2 / 62, 12);
        expect(out[2].score).toBeLessThan(out[0].score);

        // dense [a, b], bm25 [b, a]: a = b = 1/61 + 1/62; topN 1 keeps the first-seen one.
        expect(rrf([[item("a"), item("b")], [item("b"), item("a")]], {k: 60, topN: 1}).map((r) => r.chunkId)).toEqual(["a"]);
        expect(rrf([[item("a"), item("b")], [item("b"), item("a")]], {k: 60, topN: 0})).toEqual([]);
        // topN cuts after sorting: dense [a, b], bm25 [b]: b = 1/62 + 1/61 > a = 1/61, so topN 1 keeps b, not first-seen a.
        expect(rrf([[item("a"), item("b")], [item("b")]], {k: 60, topN: 1}).map((r) => r.chunkId)).toEqual(["b"]);
    });

    it("rejects a negative k, a fractional topN and bad weight values; a weight of 0 keeps the chunk at score 0", () => {
        expect(() => rrf([[item("a")]], {k: -1})).toThrow(/k must be a non-negative number/);
        expect(() => rrf([[item("a")]], {topN: 1.5})).toThrow(/topN must be a non-negative integer/);
        expect(() => rrf([[item("a")]], {weights: [-1]})).toThrow(/rrf: weights must be/);
        expect(() => rrf([[item("a")]], {weights: [Number.POSITIVE_INFINITY]})).toThrow(/rrf: weights must be/);
        expect(() => rrf([[item("a")]], {weights: /** @type {any} */ ("1")})).toThrow(/rrf: weights must be/);
        // k = 0: b = 1/(0+1) · 1 = 1, a = 1/(0+1) · 0 = 0
        expect(rrf([[item("a")], [item("b")]], {k: 0, topN: 5, weights: [0, 1]}).map((r) => [r.chunkId, r.score])).toEqual([["b", 1], ["a", 0]]);
    });
});
