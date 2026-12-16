import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterEach, beforeEach, describe, expect, it, vi} from "vitest";
import {openCache} from "../src/cache.js";
import {HYBRID_COLLECTION} from "../src/config.js";
import {parseArgs, run, sparseStatsLines, specForCollection} from "../src/index.js";
import {chunkIdFor, paperSearchText} from "../src/prepareChunks.js";
import {createOpenAIEmbeddingProvider} from "../src/providers/embedding/openai.js";
import {encodeDocuments} from "../src/retrieval/sparseEncoder.js";
import {readLedger} from "../src/spendGuard.js";
import {collectionSpec} from "../src/store/qdrantStore.js";
import {createFakeQdrant} from "./helpers/fakeQdrant.js";

const DIM = 4;
const spec = collectionSpec({model: "text-embedding-3-small", dim: DIM, chunker: "section_v1", name: "test_papers__dense"});
const hybridSpec = collectionSpec({model: "text-embedding-3-small", dim: DIM, chunker: "section_v1", name: "test_papers__hybrid", mode: "hybrid"});

/** @type {any[]} */
const PAPERS = [
    {id: "2310.11511", version: "v1", shortName: "Self-RAG", title: "Self-RAG", year: 2023},
    {id: "2212.10496", version: "v1", shortName: "HyDE", title: "HyDE", year: 2022},
];

/** Fake loadPaperChunks: n chunks per paper with real chunkIds and searchTexts. */
/** @param {Record<string, number>} [perPaper] */
function fakeLoadChunks(perPaper = {"2310.11511v1": 3, "2212.10496v1": 2}) {
    return async (paper) => {
        const paperId = `${paper.id}${paper.version}`;
        const n = perPaper[paperId] ?? 0;
        const chunks = Array.from({length: n}, (_, i) => {
            const text = `${paper.shortName} chunk ${i} about retrieval`;
            const chunkId = chunkIdFor(paperId, "section_v1", text);
            return {chunkId, searchText: paperSearchText(paper.title, "1 Intro", text), payload: {chunkId, paperId, arxivId: paper.id, title: paper.title, year: paper.year, section: "1 Intro", pageStart: 1, pageEnd: 1, charStart: 0, charEnd: text.length, text, chunkerVersion: "section_v1"}};
        });
        return {chunks};
    };
}

let dir;
let ledgerPath;
let openai;
let embedder;

beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-index-"));
    ledgerPath = path.join(dir, "spend.jsonl");
    openai = {
        embeddings: {
            create: vi.fn(async ({input}) => ({
                data: input.map((_, index) => ({index, embedding: [1, index + 1, 0.5, 0.25]})),
                usage: {prompt_tokens: input.length * 10},
            })),
        },
    };
    embedder = createOpenAIEmbeddingProvider({model: "text-embedding-3-small", dim: DIM, client: openai, cache: openCache("embed", {dir, shared: false}), ledgerPath});
});

afterEach(() => {
    fs.rmSync(dir, {recursive: true, force: true});
});

/** Run the indexer with fakes; returns the exit code and captured output. */
async function runIndex(argv, extra = {}) {
    const logs = [];
    const errors = [];
    const code = await run(argv, {
        papers: PAPERS, loadChunks: fakeLoadChunks(), embedder, spec, ledgerPath,
        log: (l) => logs.push(l), error: (l) => errors.push(l), ...extra,
    });
    return {code, out: logs.join("\n"), err: errors.join("\n")};
}

describe("parseArgs", () => {
    it("reads --dry-run and --yes and refuses anything else", () => {
        expect(parseArgs([])).toStrictEqual({dryRun: false, yes: false});
        expect(parseArgs(["--dry-run", "--yes"])).toStrictEqual({dryRun: true, yes: true});
        expect(() => parseArgs(["--force"])).toThrow(/Unknown argument "--force"/);
    });

    it("reads --collection <name> and --collection=<name>", () => {
        expect(parseArgs(["--yes", "--collection", HYBRID_COLLECTION])).toStrictEqual({dryRun: false, yes: true, collection: HYBRID_COLLECTION});
        expect(parseArgs([`--collection=${HYBRID_COLLECTION}`, "--dry-run"])).toStrictEqual({dryRun: true, yes: false, collection: HYBRID_COLLECTION});
    });

    it("refuses --collection without a name, or given twice", () => {
        expect(() => parseArgs(["--collection"])).toThrow(/--collection needs a collection name/);
        expect(() => parseArgs(["--collection", "--yes"])).toThrow(/--collection needs a collection name/);
        expect(() => parseArgs(["--collection="])).toThrow(/--collection needs a collection name/);
        expect(() => parseArgs(["--collection", "a", "--collection", "b"])).toThrow(/given twice/);
    });
});

describe("specForCollection", () => {
    it("accepts the dense collection (the default) and HYBRID_COLLECTION only", () => {
        expect(specForCollection("rag_papers__te3s_1536__section_v1__dense")).toEqual(collectionSpec());
        const h = specForCollection("rag_papers__te3s_1536__section_v1__hybrid");
        expect(h).toEqual(collectionSpec({mode: "hybrid"}));
        expect(h.metadata.mode).toBe("hybrid");
        expect(() => specForCollection("items")).toThrow(/Unknown collection "items"\. --collection accepts .*__dense.*__hybrid/);
    });

    it("an unknown --collection exits 1 before anything is read or sent", async () => {
        const logs = [];
        const errors = [];
        const loadChunks = vi.fn();
        const code = await run(["--yes", "--collection", "testData"], {papers: PAPERS, loadChunks, embedder, ledgerPath, log: (l) => logs.push(l), error: (l) => errors.push(l)});
        expect(code).toBe(1);
        expect(errors.join("\n")).toMatch(/Unknown collection "testData"/);
        expect(loadChunks).not.toHaveBeenCalled();
        expect(openai.embeddings.create).not.toHaveBeenCalled();
    });
});

describe("npm run index -- --dry-run (A1.3)", () => {
    it("prints tokens and an estimate, and makes no API or Qdrant call", async () => {
        const qdrant = createFakeQdrant();
        const {code, out} = await runIndex(["--dry-run"], {qdrant});
        expect(code).toBe(0);
        expect(out).toMatch(/Chunks: 5 from 2 papers\. Embedding input: \d+ tokens/);
        expect(out).toMatch(/Not cached: 5 texts/);
        expect(out).toMatch(/Dry run: no API call/);
        expect(openai.embeddings.create).not.toHaveBeenCalled();
        expect(qdrant.calls).toEqual([]);
        expect(readLedger({ledgerPath}).entries).toEqual([]);
    });
});

describe("spend cap", () => {
    it("stops above EMBED_MAX_USD without --yes, before touching Qdrant", async () => {
        const qdrant = createFakeQdrant();
        const {code, out} = await runIndex([], {qdrant, maxUsd: 0});
        expect(code).toBe(1);
        expect(out).toMatch(/above the cap, nothing was sent/);
        expect(openai.embeddings.create).not.toHaveBeenCalled();
        expect(qdrant.calls).toEqual([]);
    });

    it("goes ahead above the cap with --yes", async () => {
        const qdrant = createFakeQdrant();
        const {code, out} = await runIndex(["--yes"], {qdrant, maxUsd: 0});
        expect(code).toBe(0);
        expect(out).toMatch(/allowed by --yes/);
    });
});

describe("npm run index -- --yes, twice (A1.4)", () => {
    it("first run: points = chunks; second run: 0 API requests, $0.00, same points", async () => {
        const qdrant = createFakeQdrant();
        const first = await runIndex(["--yes"], {qdrant});
        expect(first.err).toBe("");
        expect(first.code).toBe(0);
        expect(first.out).toMatch(/Created collection "test_papers__dense"/);
        expect(first.out).toMatch(/Embedding API requests this run: 2,/); // one embed() call per paper
        expect(first.out).toMatch(/Indexed all 2 papers: points = chunks = 5\./);
        const ids1 = [...qdrant.collections.get(spec.name).points.keys()].sort();
        expect(ids1).toHaveLength(5);
        const point = qdrant.collections.get(spec.name).points.get(ids1[0]);
        expect(Object.keys(point.vector)).toEqual(["dense"]);
        expect(point.payload).not.toHaveProperty("searchText");

        const second = await runIndex(["--yes"], {qdrant});
        expect(second.code).toBe(0);
        expect(second.out).toMatch(/Not cached: 0 texts, 0 tokens, est \$0\.00/);
        expect(second.out).toMatch(/Reusing collection "test_papers__dense" \(5 points, config checked\)/);
        expect(second.out).toMatch(/Embedding API requests this run: 0, 0 tokens, spent \$0\.00\./);
        expect([...qdrant.collections.get(spec.name).points.keys()].sort()).toEqual(ids1);
        expect(openai.embeddings.create).toHaveBeenCalledTimes(2); // only the first run

        // Every embed() call left a ledger line; the second run's are $0 cache-only lines.
        const {entries} = readLedger({ledgerPath});
        expect(entries).toHaveLength(4);
        expect(entries.slice(2).every((e) => e.inputs === 0 && e.usd === 0 && e.caller === "index")).toBe(true);
    });
});

describe("hybrid collection (A2.2 with fakes)", () => {
    it("--dry-run prints the sparse stats and makes no API or Qdrant call", async () => {
        const qdrant = createFakeQdrant();
        const {code, out} = await runIndex(["--dry-run"], {qdrant, spec: hybridSpec});
        expect(code).toBe(0);
        expect(out).toMatch(/into "test_papers__hybrid" \(hybrid: dense \+ sparse,/);
        expect(out).toMatch(/Sparse vectors \(bm25tf_fnv1a32_v1, k1 1\.2, b 0\.75\): 5 chunks, \d+ tokens, avgdl \d+\.\d\d tokens per chunk\./);
        expect(out).toMatch(/Vocabulary: \d+ terms\. Hash collisions: 0 term\(s\) share an fnv1a32 index with another term\./);
        expect(qdrant.calls).toEqual([]);
        expect(openai.embeddings.create).not.toHaveBeenCalled();
    });

    it("the dense dry run prints no sparse stats (its output is unchanged)", async () => {
        const {out} = await runIndex(["--dry-run"], {qdrant: createFakeQdrant()});
        expect(out).not.toMatch(/Sparse vectors|Vocabulary/);
    });

    it("after a dense run, indexing the hybrid collection makes 0 embedding API requests and stores both vectors", async () => {
        const qdrant = createFakeQdrant();
        expect((await runIndex(["--yes"], {qdrant})).code).toBe(0);
        expect(openai.embeddings.create).toHaveBeenCalledTimes(2);
        const ledgerBefore = readLedger({ledgerPath}).entries.length;

        const hybrid = await runIndex(["--yes"], {qdrant, spec: hybridSpec});
        expect(hybrid.err).toBe("");
        expect(hybrid.code).toBe(0);
        expect(hybrid.out).toMatch(/Not cached: 0 texts, 0 tokens, est \$0\.00/);
        expect(hybrid.out).toMatch(/Created collection "test_papers__hybrid"/);
        expect(hybrid.out).toMatch(/Embedding API requests this run: 0, 0 tokens, spent \$0\.00\./);
        expect(hybrid.out).toMatch(/Indexed all 2 papers: points = chunks = 5\./);
        expect(openai.embeddings.create).toHaveBeenCalledTimes(2); // none for the hybrid run
        const newEntries = readLedger({ledgerPath}).entries.slice(ledgerBefore);
        expect(newEntries).toHaveLength(2); // one cache-only line per paper
        expect(newEntries.every((e) => e.inputs === 0 && e.usd === 0)).toBe(true);

        // Same point ids and dense vectors as the dense collection, plus a valid sparse vector per point.
        const densePoints = qdrant.collections.get(spec.name).points;
        const hybridPoints = qdrant.collections.get(hybridSpec.name).points;
        expect([...hybridPoints.keys()].sort()).toEqual([...densePoints.keys()].sort());
        for (const [id, p] of hybridPoints) {
            expect(Object.keys(p.vector).sort()).toEqual(["dense", "sparse"]);
            expect(p.vector.dense).toEqual(densePoints.get(id).vector.dense);
            expect(p.vector.sparse.indices.length).toBeGreaterThan(0);
            expect(p.vector.sparse.values.every((v) => v > 0)).toBe(true);
        }
        const create = qdrant.calls.find((c) => c[0] === "createCollection" && c[1] === hybridSpec.name);
        expect(create[2].sparse_vectors).toEqual({sparse: {modifier: "idf"}});
        // The dense collection was not touched by the hybrid run.
        expect(qdrant.calls.filter((c) => ["upsert", "delete"].includes(c[0]) && c[1] === spec.name)).toHaveLength(2 + 2);
    });

    it("encodes all chunks in one call (corpus avgdl), from the same searchText that is embedded (PRD C8)", async () => {
        const qdrant = createFakeQdrant();
        const embedSpy = vi.spyOn(embedder, "embed");
        const encodeSparse = vi.fn(encodeDocuments);
        const {code} = await runIndex(["--yes"], {qdrant, spec: hybridSpec, encodeSparse});
        expect(code).toBe(0);
        expect(encodeSparse).toHaveBeenCalledTimes(1);
        const sparseInput = /** @type {any[]} */ (encodeSparse.mock.calls[0][0]);
        expect(sparseInput).toHaveLength(5);
        const embedded = embedSpy.mock.calls.flatMap((c) => c[0]);
        expect(sparseInput.map((c) => c.searchText)).toEqual(embedded);
        // Each stored sparse vector is the one encodeDocuments gave that chunkId over the whole corpus.
        const {vectors} = encodeDocuments(sparseInput);
        sparseInput.forEach((c, i) => {
            expect(qdrant.collections.get(hybridSpec.name).points.get(c.chunkId).vector.sparse).toEqual(vectors[i]);
        });
    });

    it("refuses to index the hybrid spec into a collection that is dense, and pays for nothing", async () => {
        const qdrant = createFakeQdrant();
        const onDenseName = collectionSpec({model: "text-embedding-3-small", dim: DIM, chunker: "section_v1", name: spec.name, mode: "hybrid"});
        await runIndex(["--yes"], {qdrant});
        const calls = openai.embeddings.create.mock.calls.length;
        const {code, err} = await runIndex(["--yes"], {qdrant, spec: onDenseName});
        expect(code).toBe(1);
        expect(err).toMatch(/exists with a different config; refusing.*sparse_vectors: no sparse vector "sparse"/s);
        expect(openai.embeddings.create.mock.calls.length).toBe(calls);
    });

    it("writes nothing to the hybrid collection when a paper fails to chunk (avgdl would cover a partial corpus)", async () => {
        const qdrant = createFakeQdrant();
        await runIndex(["--yes"], {qdrant, spec: hybridSpec});
        const before = new Map([...qdrant.collections.get(hybridSpec.name).points].map(([id, p]) => [id, structuredClone(p)]));
        qdrant.calls.length = 0;
        const loadChunks = async (paper) => {
            if (paper.shortName === "HyDE") throw new Error("PDF not found");
            return fakeLoadChunks()(paper);
        };
        const {code, err} = await runIndex(["--yes"], {qdrant, spec: hybridSpec, loadChunks});
        expect(code).toBe(1);
        expect(err).toMatch(/hybrid collection needs every paper.*nothing was written\. Fix 2212\.10496v1/);
        expect(qdrant.calls).toEqual([]);
        expect(qdrant.collections.get(hybridSpec.name).points).toEqual(before);
    });

    it("fails cleanly when the sparse encoder throws, before Qdrant is touched", async () => {
        const qdrant = createFakeQdrant();
        const {code, err} = await runIndex(["--yes"], {qdrant, spec: hybridSpec, encodeSparse: () => { throw new Error("boom"); }});
        expect(code).toBe(1);
        expect(err).toMatch(/Indexing failed: sparse encoding: boom/);
        expect(qdrant.calls).toEqual([]);
    });
});

describe("sparseStatsLines", () => {
    it("lists collision groups (at most 10)", () => {
        const groups = Array.from({length: 12}, (_, i) => ({index: i, terms: [`a${i}`, `b${i}`]}));
        const lines = sparseStatsLines({vectors: [], avgdl: 123.456, collisions: 12, collisionGroups: groups, mergedEntries: 3, vocabularySize: 45678, chunks: 1091, totalTokens: 134691, params: {k1: 1.2, b: 0.75}, version: "bm25tf_fnv1a32_v1"});
        expect(lines[0]).toBe("Sparse vectors (bm25tf_fnv1a32_v1, k1 1.2, b 0.75): 1,091 chunks, 134,691 tokens, avgdl 123.46 tokens per chunk.");
        expect(lines[1]).toBe("Vocabulary: 45,678 terms. Hash collisions: 12 term(s) share an fnv1a32 index with another term (12 index(es); merged inside a chunk 3 time(s)).");
        expect(lines[2]).toBe("  index 0: a0, b0");
        expect(lines).toHaveLength(2 + 10 + 1);
        expect(lines.at(-1)).toBe("  … and 2 more.");
    });
});

describe("failures", () => {
    it("refuses a collection with another config and pays for nothing", async () => {
        const qdrant = createFakeQdrant();
        await qdrant.createCollection(spec.name, {vectors: {size: DIM, distance: "Cosine"}});
        const {code, err} = await runIndex(["--yes"], {qdrant});
        expect(code).toBe(1);
        expect(err).toMatch(/exists with a different config; refusing/);
        expect(openai.embeddings.create).not.toHaveBeenCalled();
    });

    it("reports a paper that fails to chunk, indexes the rest and exits 1", async () => {
        const qdrant = createFakeQdrant();
        const loadChunks = async (paper) => {
            if (paper.shortName === "HyDE") throw new Error("PDF not found");
            return fakeLoadChunks()(paper);
        };
        const {code, err, out} = await runIndex(["--yes"], {qdrant, loadChunks});
        expect(code).toBe(1);
        expect(err).toMatch(/2212\.10496v1 \(HyDE\): chunking failed: PDF not found/);
        expect(out).toMatch(/Collection "test_papers__dense": 3 points/);
    });

    it("blames a paper that failed to chunk, not the manifest, when its old points remain", async () => {
        const qdrant = createFakeQdrant();
        await runIndex(["--yes"], {qdrant});
        const loadChunks = async (paper) => {
            if (paper.shortName === "HyDE") throw new Error("PDF not found");
            return fakeLoadChunks()(paper);
        };
        const {code, err} = await runIndex(["--yes"], {qdrant, loadChunks});
        expect(code).toBe(1);
        expect(err).toMatch(/Point count \(5\) is above the chunk count \(3\): it can include earlier points of the paper\(s\) that failed to chunk \(2212\.10496v1\)/);
        expect(err).not.toMatch(/Delete the collection/);
    });

    it("prints Qdrant's reason when a write is rejected", async () => {
        const qdrant = createFakeQdrant();
        const reject = Object.assign(new Error("Bad Request"), {status: 400, data: {status: {error: "Wrong input: payload too large"}}});
        qdrant.upsert = async () => { throw reject; };
        const {code, err} = await runIndex(["--yes"], {qdrant});
        expect(code).toBe(1);
        expect(err).toMatch(/failed: Bad Request: Wrong input: payload too large/);
    });

    it("flags points of papers that are no longer in the manifest", async () => {
        const qdrant = createFakeQdrant();
        await runIndex(["--yes"], {qdrant});
        const {code, err} = await runIndex(["--yes"], {qdrant, papers: [PAPERS[0]]});
        expect(code).toBe(1);
        expect(err).toMatch(/Point count \(5\) is above the chunk count \(3\)/);
    });

    it("fails clearly when there is nothing to index", async () => {
        const {code, err} = await runIndex(["--dry-run"], {loadChunks: fakeLoadChunks({})});
        expect(code).toBe(1);
        expect(err).toMatch(/no chunks to index/);
    });
});
