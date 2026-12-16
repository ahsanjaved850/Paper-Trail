import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterEach, beforeEach, describe, expect, it, vi} from "vitest";
import {openCache} from "../src/papertrail/cache.js";
import {parseArgs, run} from "../src/papertrail/index.js";
import {chunkIdFor, paperSearchText} from "../src/papertrail/prepareChunks.js";
import {createOpenAIEmbeddingProvider} from "../src/papertrail/providers/embedding/openai.js";
import {readLedger} from "../src/papertrail/spendGuard.js";
import {collectionSpec} from "../src/papertrail/store/qdrantStore.js";
import {createFakeQdrant} from "./helpers/fakeQdrant.js";

const DIM = 4;
const spec = collectionSpec({model: "text-embedding-3-small", dim: DIM, chunker: "section_v1", name: "test_papers__dense"});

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
        expect(parseArgs([])).toEqual({dryRun: false, yes: false});
        expect(parseArgs(["--dry-run", "--yes"])).toEqual({dryRun: true, yes: true});
        expect(() => parseArgs(["--force"])).toThrow(/Unknown argument "--force"/);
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
