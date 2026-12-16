import {describe, expect, it} from "vitest";
import {HYBRID_COLLECTION, QDRANT_UPSERT_BATCH, SPARSE_ENCODER_VERSION, collectionName} from "../src/config.js";
import {encodeDocuments} from "../src/retrieval/sparseEncoder.js";
import {
    DENSE_VECTOR,
    SPARSE_MODIFIER,
    SPARSE_VECTOR,
    collectionProblems,
    collectionSpec,
    countPoints,
    describeError,
    ensureCollection,
    isHybrid,
    replacePaperPoints,
    toPoints,
} from "../src/store/qdrantStore.js";
import {createFakeQdrant} from "./helpers/fakeQdrant.js";

const spec = collectionSpec({model: "text-embedding-3-small", dim: 4, chunker: "section_v1"});
const hybridSpec = collectionSpec({model: "text-embedding-3-small", dim: 4, chunker: "section_v1", mode: "hybrid"});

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

    it("keeps the dense metadata exactly as in Step 1 (the live dense collection must still validate)", () => {
        expect(collectionSpec().metadata).toEqual({embeddingModel: "text-embedding-3-small", embeddingDim: 1536, chunker: "section_v1", mode: "dense", schemaVersion: 1});
        expect(isHybrid(collectionSpec())).toBe(false);
    });

    it("hybrid: names HYBRID_COLLECTION and records the sparse encoder version", () => {
        const s = collectionSpec({mode: "hybrid"});
        expect(s.name).toBe(HYBRID_COLLECTION);
        expect(s.name).toBe("rag_papers__te3s_1536__section_v1__hybrid");
        expect(s.metadata).toEqual({embeddingModel: "text-embedding-3-small", embeddingDim: 1536, chunker: "section_v1", mode: "hybrid", schemaVersion: 1, sparseEncoder: SPARSE_ENCODER_VERSION});
        expect(isHybrid(s)).toBe(true);
    });

    it("refuses an unknown mode", () => {
        expect(() => collectionSpec({mode: /** @type {any} */ ("sparse")})).toThrow(/mode must be "dense" or "hybrid"/);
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

    it("refuses a dense collection whose metadata names a sparse encoder", () => {
        const info = {config: {params: {vectors: {dense: {size: 4, distance: "Cosine"}}}, metadata: {...spec.metadata, sparseEncoder: "x"}}};
        expect(collectionProblems(info, spec).join("\n")).toMatch(/metadata.sparseEncoder: a dense collection has none/);
    });

    it("refuses an unnamed vector config (the old 4-bio layout) and missing metadata", () => {
        const legacy = {config: {params: {vectors: {size: 4, distance: "Cosine"}}}};
        const problems = collectionProblems(legacy, spec);
        expect(problems[0]).toMatch(/unnamed vector config/);
        expect(problems.some((p) => /metadata.embeddingModel: expected .* found nothing/.test(p))).toBe(true);
    });
});

describe("collectionProblems (hybrid)", () => {
    const good = {
        config: {
            params: {vectors: {dense: {size: 4, distance: "Cosine"}}, sparse_vectors: {sparse: {modifier: "idf"}}},
            metadata: hybridSpec.metadata,
        },
    };

    it("accepts dense + sparse(idf), with or without index params", () => {
        expect(collectionProblems(good, hybridSpec)).toEqual([]);
        const withIndex = structuredClone(good);
        withIndex.config.params.sparse_vectors.sparse.index = {full_scan_threshold: 5000};
        expect(collectionProblems(withIndex, hybridSpec)).toEqual([]);
    });

    it("refuses the dense collection as a hybrid target (no sparse vector, other metadata)", () => {
        const dense = {config: {params: {vectors: {dense: {size: 4, distance: "Cosine"}}}, metadata: spec.metadata}};
        const problems = collectionProblems(dense, hybridSpec).join("\n");
        expect(problems).toMatch(/sparse_vectors: no sparse vector "sparse" \(found: none\)/);
        expect(problems).toMatch(/metadata.mode: expected "hybrid", found "dense"/);
        expect(problems).toMatch(/metadata.sparseEncoder: expected "bm25tf_fnv1a32_v1", found nothing/);
    });

    it("refuses the hybrid collection as a dense target", () => {
        const problems = collectionProblems(good, spec).join("\n");
        expect(problems).toMatch(/sparse_vectors: a dense collection has none, found sparse/);
        expect(problems).toMatch(/metadata.sparseEncoder: a dense collection has none/);
    });

    it("names a missing or wrong modifier, extra sparse vectors and an old encoder version", () => {
        const bad = /** @type {any} */ (structuredClone(good));
        bad.config.params.sparse_vectors = {sparse: {}, bm42: {modifier: "idf"}};
        bad.config.metadata = {...hybridSpec.metadata, sparseEncoder: "bm25tf_fnv1a32_v0"};
        const problems = collectionProblems(bad, hybridSpec).join("\n");
        expect(problems).toMatch(/sparse_vectors.sparse.modifier: expected idf, found none/);
        expect(problems).toMatch(/unexpected sparse vector\(s\) bm42 in a hybrid collection/);
        expect(problems).toMatch(/metadata.sparseEncoder: expected "bm25tf_fnv1a32_v1", found "bm25tf_fnv1a32_v0"/);
        bad.config.params.sparse_vectors = {sparse: {modifier: "none"}};
        expect(collectionProblems(bad, hybridSpec).join("\n")).toMatch(/modifier: expected idf, found none/);
    });

    it("still checks the dense half (size, distance, extra named vectors)", () => {
        const bad = structuredClone(good);
        bad.config.params.vectors = {dense: {size: 8, distance: "Dot"}, colbert: {size: 4, distance: "Cosine"}};
        const problems = collectionProblems(bad, hybridSpec).join("\n");
        expect(problems).toMatch(/size: expected 4, found 8/);
        expect(problems).toMatch(/distance: expected Cosine, found Dot/);
        expect(problems).toMatch(/unexpected named vector\(s\) colbert in a hybrid collection/);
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

    it("hybrid: creates dense + sparse(idf) with metadata and payload indexes, then reuses it", async () => {
        const q = createFakeQdrant();
        const res = await ensureCollection({spec: hybridSpec, client: q});
        expect(res).toEqual({name: hybridSpec.name, created: true, pointsCount: 0});
        const create = q.calls.find((c) => c[0] === "createCollection");
        expect(create[2]).toEqual({
            vectors: {[DENSE_VECTOR]: {size: 4, distance: "Cosine"}},
            sparse_vectors: {[SPARSE_VECTOR]: {modifier: SPARSE_MODIFIER}},
            metadata: hybridSpec.metadata,
        });
        expect(SPARSE_VECTOR).toBe("sparse");
        expect(SPARSE_MODIFIER).toBe("idf");
        expect(q.calls.filter((c) => c[0] === "createPayloadIndex").map((c) => c[2].field_name)).toEqual(["paperId", "year"]);
        q.calls.length = 0;
        expect((await ensureCollection({spec: hybridSpec, client: q})).created).toBe(false);
        expect(q.calls.map((c) => c[0])).toEqual(["collectionExists", "getCollection"]);
    });

    it("refuses to write hybrid points into the dense collection's name, and dense into a hybrid one", async () => {
        const q = createFakeQdrant();
        await ensureCollection({spec, client: q});
        const hybridOnDenseName = collectionSpec({model: "text-embedding-3-small", dim: 4, chunker: "section_v1", mode: "hybrid", name: spec.name});
        await expect(ensureCollection({spec: hybridOnDenseName, client: q})).rejects.toThrow(/exists with a different config; refusing.*sparse_vectors: no sparse vector/s);
        await ensureCollection({spec: hybridSpec, client: q});
        const denseOnHybridName = collectionSpec({model: "text-embedding-3-small", dim: 4, chunker: "section_v1", name: hybridSpec.name});
        await expect(ensureCollection({spec: denseOnHybridName, client: q})).rejects.toThrow(/sparse_vectors: a dense collection has none/);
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

describe("toPoints (hybrid)", () => {
    it("adds the sparse vector next to the dense one, copied", () => {
        const chunks = [chunk("2310.11511v1", 1), chunk("2310.11511v1", 2)];
        const {vectors: sparse} = encodeDocuments(chunks);
        const points = toPoints(chunks, [[1, 0, 0, 0], [0, 1, 0, 0]], sparse);
        expect(Object.keys(points[0].vector)).toEqual([DENSE_VECTOR, SPARSE_VECTOR]);
        expect(points[0].vector.sparse).toEqual(sparse[0]);
        expect(points[0].vector.sparse).not.toBe(sparse[0]);
        expect(points[1].vector.dense).toEqual([0, 1, 0, 0]);
    });

    it("leaves the sparse vector out when none are given (the dense layout)", () => {
        const [p] = toPoints([chunk("x1v1", 1)], [[1, 0, 0, 0]]);
        expect(Object.keys(p.vector)).toEqual([DENSE_VECTOR]);
    });

    it("refuses a sparse length mismatch and an invalid sparse vector", () => {
        const c = chunk("x1v1", 1);
        expect(() => toPoints([c], [[1]], [])).toThrow(/1 chunks but 0 sparse vectors/);
        expect(() => toPoints([c], [[1]], [{indices: [5, 2], values: [1, 1]}])).toThrow(/invalid sparse vector: indices\[1\] = 2 is not above/);
        expect(() => toPoints([c], [[1]], [{indices: [2], values: [0]}])).toThrow(/invalid sparse vector: values\[0\] = 0/);
        expect(() => toPoints([c], [[1]], [/** @type {any} */ (undefined)])).toThrow(/invalid sparse vector/);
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

    it("hybrid: stores both vectors per point", async () => {
        const q = createFakeQdrant();
        await ensureCollection({spec: hybridSpec, client: q});
        const chunks = [chunk("a1v1", 1), chunk("a1v1", 2)];
        const {vectors: sparse} = encodeDocuments(chunks);
        await replacePaperPoints({paperId: "a1v1", points: toPoints(chunks, [[1, 0, 0, 0], [0, 1, 0, 0]], sparse), name: hybridSpec.name, client: q});
        const stored = [...q.collections.get(hybridSpec.name).points.values()];
        expect(stored).toHaveLength(2);
        for (const p of stored) {
            expect(p.vector.dense).toHaveLength(4);
            expect(p.vector.sparse.indices.length).toBeGreaterThan(0);
            expect(p.vector.sparse.values.length).toBe(p.vector.sparse.indices.length);
        }
    });

    it("the fake server rejects a sparse vector in a dense collection, like Qdrant", async () => {
        const q = createFakeQdrant();
        await ensureCollection({spec, client: q});
        const chunks = [chunk("a1v1", 1)];
        const points = toPoints(chunks, [[1, 0, 0, 0]], encodeDocuments(chunks).vectors);
        await expect(replacePaperPoints({paperId: "a1v1", points, name: spec.name, client: q}))
            .rejects.toMatchObject({status: 400, data: {status: {error: "Wrong input: Not existing vector name error: sparse"}}});
    });

    it("refuses a point that belongs to another paper", async () => {
        const q = createFakeQdrant();
        await expect(replacePaperPoints({paperId: "a1v1", points: toPoints([chunk("b1v1", 1)], [[1]]), name: spec.name, client: q}))
            .rejects.toThrow(/belongs to b1v1, not a1v1/);
        expect(q.calls).toEqual([]);
    });
});
