import {describe, expect, it} from "vitest";
import {FINAL_TOP_K, RRF_K} from "../src/papertrail/config.js";
import {rrf} from "../src/papertrail/retrieval/rrf.js";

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
});
