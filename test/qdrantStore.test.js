import {describe, expect, it} from "vitest";
import {QDRANT_UPSERT_BATCH, collectionName} from "../src/papertrail/config.js";
import {
    DENSE_VECTOR,
    collectionProblems,
    collectionSpec,
    countPoints,
    describeError,
    ensureCollection,
    replacePaperPoints,
    toPoints,
} from "../src/papertrail/store/qdrantStore.js";
import {createFakeQdrant} from "./helpers/fakeQdrant.js";

const spec = collectionSpec({model: "text-embedding-3-small", dim: 4, chunker: "section_v1"});

/**
 * A prepared chunk for paper `paperId`, number `i` (partial payload: enough for the store).
 * @returns {any}
 */
function chunk(paperId, i) {
    const chunkId = `00000000-0000-4000-8000-${String(i).padStart(12, "0")}`;
    return {chunkId, searchText: `T — S: text ${i}`, payload: {chunkId, paperId, title: "T", year: 2023, section: "S", text: `text ${i}`}};
}

describe("collectionSpec", () => {
    it("names the collection per PRD §5.3 and records model, dim and chunker", () => {
        const s = collectionSpec();
        expect(s.name).toBe(collectionName());
        expect(s.name).toBe("rag_papers__te3s_1536__section_v1__dense");
        expect(s.metadata).toMatchObject({embeddingModel: "text-embedding-3-small", embeddingDim: 1536, chunker: "section_v1", mode: "dense"});
    });
});

describe("collectionProblems", () => {
    const good = {config: {params: {vectors: {dense: {size: 4, distance: "Cosine"}}}, metadata: spec.metadata}};

    it("accepts a matching collection", () => {
        expect(collectionProblems(good, spec)).toEqual([]);
    });

    it("names every mismatch", () => {
        const bad = {
            config: {
                params: {vectors: {dense: {size: 8, distance: "Dot"}, other: {size: 4, distance: "Cosine"}}, sparse_vectors: {sparse: {}}},
                metadata: {...spec.metadata, chunker: "fixed512_o64"},
            },
        };
        const problems = collectionProblems(bad, spec);
        expect(problems.join("\n")).toMatch(/size: expected 4, found 8/);
        expect(problems.join("\n")).toMatch(/distance: expected Cosine, found Dot/);
        expect(problems.join("\n")).toMatch(/unexpected named vector\(s\) other/);
        expect(problems.join("\n")).toMatch(/sparse_vectors/);
        expect(problems.join("\n")).toMatch(/metadata.chunker: expected "section_v1", found "fixed512_o64"/);
    });

    it("refuses an unnamed vector config (the old 4-bio layout) and missing metadata", () => {
        const legacy = {config: {params: {vectors: {size: 4, distance: "Cosine"}}}};
        const problems = collectionProblems(legacy, spec);
        expect(problems[0]).toMatch(/unnamed vector config/);
        expect(problems.some((p) => /metadata.embeddingModel: expected .* found nothing/.test(p))).toBe(true);
    });
});

describe("ensureCollection", () => {
    it("creates the collection with a named dense vector, metadata and payload indexes", async () => {
        const q = createFakeQdrant();
        const res = await ensureCollection({spec, client: q});
        expect(res).toEqual({name: spec.name, created: true, pointsCount: 0});
        const create = q.calls.find((c) => c[0] === "createCollection");
        expect(create[2]).toEqual({vectors: {[DENSE_VECTOR]: {size: 4, distance: "Cosine"}}, metadata: spec.metadata});
        const indexes = q.calls.filter((c) => c[0] === "createPayloadIndex").map((c) => [c[2].field_name, c[2].field_schema]);
        expect(indexes).toEqual([["paperId", "keyword"], ["year", "integer"]]);
    });

    it("reuses a matching collection without creating anything", async () => {
        const q = createFakeQdrant();
        await ensureCollection({spec, client: q});
        q.calls.length = 0;
        const res = await ensureCollection({spec, client: q});
        expect(res.created).toBe(false);
        expect(q.calls.map((c) => c[0])).toEqual(["collectionExists", "getCollection"]);
    });

    it("refuses a mismatching collection and writes nothing", async () => {
        const q = createFakeQdrant();
        await ensureCollection({spec, client: q});
        q.calls.length = 0;
        const other = collectionSpec({model: "text-embedding-3-small", dim: 8, chunker: "section_v1", name: spec.name});
        await expect(ensureCollection({spec: other, client: q})).rejects.toThrow(/exists with a different config; refusing.*\n.*size: expected 8, found 4/s);
        expect(q.calls.some((c) => ["createCollection", "createPayloadIndex", "upsert", "delete"].includes(c[0]))).toBe(false);
    });

    it("adds a payload index that is missing on an existing collection", async () => {
        const q = createFakeQdrant();
        await ensureCollection({spec, client: q});
        delete q.collections.get(spec.name).payload_schema.year;
        q.calls.length = 0;
        await ensureCollection({spec, client: q});
        expect(q.calls.filter((c) => c[0] === "createPayloadIndex").map((c) => c[2].field_name)).toEqual(["year"]);
    });
});

describe("describeError", () => {
    it("adds Qdrant's reason to the client's bare status text", () => {
        const err = Object.assign(new Error("Bad Request"), {status: 400, data: {status: {error: "Wrong input: Vector dimension error: expected dim: 1536, got 4"}}});
        expect(describeError(err)).toBe("Bad Request: Wrong input: Vector dimension error: expected dim: 1536, got 4");
    });

    it("leaves other errors as they are", () => {
        expect(describeError(new Error("boom"))).toBe("boom");
        expect(describeError("text")).toBe("text");
    });
});

describe("toPoints", () => {
    it("uses chunkId as the point id, a named dense vector and the payload without searchText", () => {
        const [p] = toPoints([chunk("2310.11511v1", 1)], [[1, 0, 0, 0]]);
        expect(p.id).toBe(chunk("2310.11511v1", 1).chunkId);
        expect(p.vector).toEqual({dense: [1, 0, 0, 0]});
        expect(p.payload).not.toHaveProperty("searchText");
        expect(p.payload.chunkId).toBe(p.id);
    });

    it("refuses a length mismatch, a duplicate chunkId and a chunkId/payload disagreement", () => {
        const c = chunk("x1v1", 1);
        expect(() => toPoints([c], [])).toThrow(/1 chunks but 0 vectors/);
        expect(() => toPoints([c, c], [[1], [1]])).toThrow(/appears twice/);
        expect(() => toPoints([{...c, chunkId: "other"}], [[1]])).toThrow(/payload.chunkId/);
    });
});

describe("replacePaperPoints", () => {
    it("deletes the paper's old points, then upserts in batches of at most QDRANT_UPSERT_BATCH", async () => {
        expect(QDRANT_UPSERT_BATCH).toBe(256);
        const q = createFakeQdrant();
        await ensureCollection({spec, client: q});
        const chunks = Array.from({length: 600}, (_, i) => chunk("2310.11511v1", i));
        const points = toPoints(chunks, chunks.map(() => [1, 0, 0, 0]));
        q.calls.length = 0;
        const res = await replacePaperPoints({paperId: "2310.11511v1", points, name: spec.name, client: q});
        expect(res).toEqual({upserted: 600, batches: 3});
        expect(q.calls.map((c) => c[0])).toEqual(["delete", "upsert", "upsert", "upsert"]);
        expect(q.calls[0][2]).toEqual({filter: {must: [{key: "paperId", match: {value: "2310.11511v1"}}]}, wait: true});
        expect(q.calls.slice(1).map((c) => c[2].points.length)).toEqual([256, 256, 88]);
        expect(q.calls.slice(1).every((c) => c[2].wait === true)).toBe(true);
    });

    it("removes stale points of that paper only (a re-index after chunking changed)", async () => {
        const q = createFakeQdrant();
        await ensureCollection({spec, client: q});
        const v = [1, 0, 0, 0];
        await replacePaperPoints({paperId: "a1v1", points: toPoints([chunk("a1v1", 1), chunk("a1v1", 2)], [v, v]), name: spec.name, client: q});
        await replacePaperPoints({paperId: "b1v1", points: toPoints([chunk("b1v1", 3)], [v]), name: spec.name, client: q});
        await replacePaperPoints({paperId: "a1v1", points: toPoints([chunk("a1v1", 4)], [v]), name: spec.name, client: q});
        expect(await countPoints({name: spec.name, paperId: "a1v1", client: q})).toBe(1);
        expect(await countPoints({name: spec.name, paperId: "b1v1", client: q})).toBe(1);
        expect(await countPoints({name: spec.name, client: q})).toBe(2);
    });

    it("retries a failed batch once", async () => {
        const q = createFakeQdrant({failUpsertTimes: 1, failDeleteTimes: 1});
        await ensureCollection({spec, client: q});
        await replacePaperPoints({paperId: "a1v1", points: toPoints([chunk("a1v1", 1)], [[1, 0, 0, 0]]), name: spec.name, client: q});
        expect(await countPoints({name: spec.name, client: q})).toBe(1);
    });

    it("gives up after the retry fails too", async () => {
        const q = createFakeQdrant({failUpsertTimes: 2});
        await ensureCollection({spec, client: q});
        await expect(replacePaperPoints({paperId: "a1v1", points: toPoints([chunk("a1v1", 1)], [[1, 0, 0, 0]]), name: spec.name, client: q}))
            .rejects.toMatchObject({status: 500, message: "Internal Server Error"});
    });

    it("refuses a point that belongs to another paper", async () => {
        const q = createFakeQdrant();
        await expect(replacePaperPoints({paperId: "a1v1", points: toPoints([chunk("b1v1", 1)], [[1]]), name: spec.name, client: q}))
            .rejects.toThrow(/belongs to b1v1, not a1v1/);
        expect(q.calls).toEqual([]);
    });
});
