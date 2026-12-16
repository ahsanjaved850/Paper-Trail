import fs from "node:fs";
import {describe, expect, it} from "vitest";
import {EVAL_CASES, runEval} from "../src/papertrail/eval/bm25Eval.js";
import {loadPapers, pdfPathFor} from "../src/papertrail/ingest/manifest.js";
import {chunkIdFor, loadPaperChunks, paperSearchText} from "../src/papertrail/prepareChunks.js";
import {
    buildBM25Index,
    buildPaperBM25Index,
    retrieveBM25,
    retrieveLegacyBM25,
    scoreBM25,
} from "../src/papertrail/retrieval/bm25Memory.js";

/** A paper-mode PreparedChunk with just enough payload for BM25. */
function paperChunk(paperId, title, section, text) {
    const chunkId = chunkIdFor(paperId, "section_v1", text);
    return {chunkId, searchText: paperSearchText(title, section, text), payload: {chunkId, paperId, title, section, text}};
}

const CHUNKS = [
    paperChunk("2310.11511v1", "Self-RAG", "3 Method", "Self-RAG trains the model to emit reflection tokens that decide when to retrieve passages."),
    paperChunk("2212.10496v1", "HyDE", "3 Approach", "HyDE generates a hypothetical document and embeds it to retrieve real documents."),
    paperChunk("2004.04906v3", "DPR", "2 Background", "Dense passage retrieval encodes questions and passages with two BERT encoders."),
];

describe("scoreBM25", () => {
    it("returns RankedResults with the chunk's own chunkId and source bm25", () => {
        const index = buildBM25Index(CHUNKS);
        const out = scoreBM25(index, "hypothetical document", 5, 0);
        expect(out[0].chunkId).toBe(CHUNKS[1].chunkId);
        expect(out[0].source).toBe("bm25");
        expect(out[0].payload.paperId).toBe("2212.10496v1");
    });

    it("respects topK and minScore, and returns [] for an empty index", () => {
        const index = buildBM25Index(CHUNKS);
        expect(scoreBM25(index, "retrieve passages", 1, 0)).toHaveLength(1);
        expect(scoreBM25(index, "retrieve passages", 5, 1e9)).toEqual([]);
        expect(scoreBM25(buildBM25Index([]), "anything", 5, 0)).toEqual([]);
    });

    it("never returns chunks that share no query term", () => {
        expect(scoreBM25(buildBM25Index(CHUNKS), "capital of France", 5, 0)).toEqual([]);
    });

    it("returns copies, so callers can't change the cached index", () => {
        const index = buildBM25Index(CHUNKS);
        const [first] = scoreBM25(index, "reflection tokens", 5, 0);
        first.payload.text = "changed";
        expect(scoreBM25(index, "reflection tokens", 5, 0)[0].payload.text).not.toBe("changed");
    });

    it("gives legacy .txt chunks a filePath#paragraphIndex id", () => {
        const index = buildBM25Index([{searchText: "Jason Statham: karate black belt", payload: {filePath: "src/docs/jason.txt", paragraphIndex: 3, text: "karate"}}]);
        expect(scoreBM25(index, "karate", 5, 0)[0].chunkId).toBe("src/docs/jason.txt#3");
    });

    it("retrieveBM25 searches an injected index", async () => {
        const out = await retrieveBM25("dense passage encoders", {index: buildBM25Index(CHUNKS), minScore: 0});
        expect(out[0].chunkId).toBe(CHUNKS[2].chunkId);
    });
});

describe("legacy bio corpus (npm run eval:bm25)", () => {
    it("keeps the baseline: hit@1 7/12, hit@5 11/12, off-topic 0/0/1", async () => {
        const report = await runEval((q, k) => retrieveLegacyBM25(q, k), 5);
        expect(report.rows).toHaveLength(EVAL_CASES.length);
        expect(report.hitAt1).toBe(7);
        expect(report.hitAtK).toBe(11);
        expect(report.offTopic.map((r) => r.count)).toEqual([0, 0, 1]);
    });
});

// Uses a real PDF when one has been downloaded (they are gitignored, so CI skips this).
const selfRag = loadPapers().find((p) => p.shortName === "Self-RAG");
const hasPdf = Boolean(selfRag) && fs.existsSync(pdfPathFor(selfRag));

describe.skipIf(!hasPdf)("paper corpus (local PDFs)", () => {
    it("indexes exactly the chunks `npm run index` embeds (same chunkIds)", async () => {
        const {chunks} = await loadPaperChunks(selfRag);
        const index = await buildPaperBM25Index({papers: [selfRag]});
        expect(index.chunks.map((c) => c.chunkId)).toEqual(chunks.map((c) => c.chunkId));
        const out = scoreBM25(index, "reflection tokens retrieve", 5, 0);
        expect(out.length).toBeGreaterThan(0);
        expect(out.every((r) => r.payload.paperId === "2310.11511v1")).toBe(true);
    }, 30_000);
});
