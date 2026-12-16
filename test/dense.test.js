import {describe, expect, it, vi} from "vitest";
import {DENSE_SCORE_THRESHOLD, DENSE_TOP_K} from "../src/papertrail/config.js";
import {embedQuery, pointsToRanked, retrieveDense, searchDense} from "../src/papertrail/retrieval/dense.js";

describe("pointsToRanked", () => {
    it("maps points to RankedResults keyed by payload.chunkId", () => {
        const out = pointsToRanked([{id: "u1", score: 0.5, payload: {chunkId: "c1", text: "t"}}]);
        expect(out).toEqual([{chunkId: "c1", payload: {chunkId: "c1", text: "t"}, score: 0.5, source: "dense"}]);
    });

    it("drops points without a payload, a chunkId or a finite score", () => {
        const out = pointsToRanked([
            {id: 1, score: 0.9, payload: null},
            {id: 2, score: 0.8, payload: {text: "no id"}},
            {id: 3, score: Number.NaN, payload: {chunkId: "nan"}},
            {id: 4, score: 0.7, payload: {chunkId: "ok"}},
        ]);
        expect(out.map((r) => r.chunkId)).toEqual(["ok"]);
        expect(pointsToRanked(undefined)).toEqual([]);
    });
});

describe("searchDense", () => {
    it("queries the named dense vector with the config's top-k and threshold", async () => {
        const query = vi.fn(async () => ({points: [{id: "u", score: 0.4, payload: {chunkId: "c"}}]}));
        const out = await searchDense([0.1, 0.2], {client: /** @type {any} */ ({query}), collection: "col"});
        expect(query).toHaveBeenCalledWith("col", {
            query: [0.1, 0.2], using: "dense", limit: DENSE_TOP_K, score_threshold: DENSE_SCORE_THRESHOLD, with_payload: true, with_vector: false,
        });
        expect(out[0].chunkId).toBe("c");
    });

    it("explains a missing collection", async () => {
        const query = vi.fn(async () => { throw Object.assign(new Error("Not Found"), {status: 404}); });
        await expect(searchDense([1], {client: /** @type {any} */ ({query}), collection: "col"})).rejects.toThrow(/"col" not found\. Run `npm run index` first/);
    });

    it("passes other errors through", async () => {
        const query = vi.fn(async () => { throw new Error("boom"); });
        await expect(searchDense([1], {client: /** @type {any} */ ({query}), collection: "col"})).rejects.toThrow("boom");
    });
});

describe("embedQuery / retrieveDense", () => {
    it("embeds through the provider with caller 'query'", async () => {
        const embedder = {embed: vi.fn(async (texts) => texts.map(() => [1, 2]))};
        expect(await embedQuery("q?", {embedder: /** @type {any} */ (embedder)})).toEqual([1, 2]);
        expect(embedder.embed).toHaveBeenCalledWith(["q?"], {caller: "query"});
    });

    it("embeds then searches", async () => {
        const embedder = {embed: vi.fn(async () => [[3, 4]])};
        const query = vi.fn(async (_name, _body) => ({points: []}));
        await retrieveDense("q", {embedder: /** @type {any} */ (embedder), client: /** @type {any} */ ({query}), collection: "c", topK: 3, scoreThreshold: 0.1});
        expect(query.mock.calls[0][1]).toMatchObject({query: [3, 4], limit: 3, score_threshold: 0.1});
    });
});
