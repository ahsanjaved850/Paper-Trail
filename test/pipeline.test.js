import {describe, expect, it, vi} from "vitest";
import {BM25_MIN_SCORE, CHAT_MODEL, DENSE_SCORE_THRESHOLD, DENSE_TOP_K, EMBEDDING_MODEL, EVAL_TOP_K, FINAL_TOP_K, LLM_OPTIONS, REFUSAL_SENTENCE} from "../src/config.js";
import {RETRIEVAL_CONFIGS, ask, configHash, resolveConfig, retrieve} from "../src/pipeline.js";
import {chunkIdFor, paperSearchText} from "../src/prepareChunks.js";
import {buildBM25Index, scoreBM25} from "../src/retrieval/bm25Memory.js";

/**
 * A paper chunk with the full PRD §5.2 payload.
 * @returns {any}
 */
function paperChunk(paperId, title, section, page, text) {
    const chunkId = chunkIdFor(paperId, "section_v1", text);
    return {
        chunkId,
        searchText: paperSearchText(title, section, text),
        payload: {chunkId, paperId, arxivId: paperId.replace(/v\d+$/, ""), title, year: 2023, section, pageStart: page, pageEnd: page, charStart: 0, charEnd: text.length, text, chunkerVersion: "section_v1"},
    };
}

const SELF_RAG = paperChunk("2310.11511v1", "Self-RAG", "3 Self-RAG › 3.1 Problem Formalization", 4,
    "Self-RAG trains a single arbitrary LM to generate reflection tokens; a Retrieve token decides when to retrieve passages on demand.");
const HYDE = paperChunk("2212.10496v1", "Precise Zero-Shot Dense Retrieval without Relevance Labels", "3 Methodology", 3,
    "HyDE first instructs an instruction-following language model to generate a hypothetical document for the query.");
const DPR = paperChunk("2004.04906v3", "Dense Passage Retrieval for Open-Domain Question Answering", "3 Dense Passage Retriever", 2,
    "The dense passage retriever uses two independent BERT encoders for questions and passages.");
const CORPUS = [SELF_RAG, HYDE, DPR];
const bm25Index = buildBM25Index(CORPUS);

/**
 * Fake Ollama provider.
 * @returns {any}
 */
function fakeLLM({down = false, answer = {answer: "Self-RAG decides with a Retrieve token [1].", citations: [1]}} = {}) {
    const events = [];
    return {
        events,
        id: "ollama",
        model: CHAT_MODEL,
        health: vi.fn(async () => {
            events.push("health");
            if (down) throw new Error("Ollama not reachable at http://127.0.0.1:11434");
        }),
        generate: vi.fn(async () => {
            events.push("generate");
            return {
                text: JSON.stringify(answer),
                model: CHAT_MODEL,
                usage: {promptTokens: 812, outputTokens: 31},
                timings: {totalMs: 2500, loadMs: 100, prefillMs: 900.4, genMs: 1500.6},
            };
        }),
    };
}

/**
 * Fake embedder + Qdrant returning the given points for any query.
 * @returns {any}
 */
function fakeDense(points, events = []) {
    return {
        embedder: {
            id: "openai", model: EMBEDDING_MODEL, dim: 3, maxInputTokens: 8192,
            embed: vi.fn(async (texts) => { events.push("embed"); return texts.map(() => [1, 0, 0]); }),
            countTokens: vi.fn((text) => text.split(/\s+/).length),
            estimateCost: () => ({tokens: 0, usd: 0}),
            uncached: () => [],
        },
        qdrant: {query: vi.fn(async () => { events.push("query"); return {points}; })},
    };
}

/** A fake ms clock that advances 10 ms per reading. */
function fakeClock() {
    let t = 0;
    return () => (t += 10);
}

const densePoint = (chunk, score) => ({id: chunk.chunkId, score, payload: chunk.payload});

describe("resolveConfig / configHash", () => {
    it("knows R0, R1m and R2 (and, since Step 2, R1q, R2n, R2-t, R3, R4: test/hybrid.test.js)", () => {
        expect(Object.keys(RETRIEVAL_CONFIGS)).toEqual(["R0", "R1m", "R2", "R1q", "R2n", "R2-t", "R3", "R4"]);
        expect(resolveConfig("R0").retrievers).toEqual(["dense"]);
        expect(resolveConfig("R1m").retrievers).toEqual(["bm25"]);
        expect(resolveConfig("R2")).toMatchObject({retrievers: ["dense", "bm25"], fusion: "rrf", finalTopK: FINAL_TOP_K, evalTopK: EVAL_TOP_K});
    });

    it("rejects an unknown config and an unknown override", () => {
        expect(() => resolveConfig("R9")).toThrow(/Unknown retrieval config "R9". Available in this step: R0, R1m, R2, R1q, R2n, R2-t, R3, R4\./);
        expect(() => resolveConfig(/** @type {any} */ ({id: "R2", retrievers: ["bm25"]}))).toThrow(/"retrievers" cannot be overridden/);
        expect(() => resolveConfig({id: "R2", finalTopK: 30})).toThrow(/must not exceed evalTopK/);
    });

    it("merges an llmOptions override into LLM_OPTIONS (num_ctx, seed, num_predict kept)", () => {
        expect(resolveConfig({id: "R2", llmOptions: {temperature: 0.2}}).llmOptions).toEqual({...LLM_OPTIONS, temperature: 0.2});
    });

    it("applies overrides and accepts a resolved config back unchanged", () => {
        const cfg = resolveConfig({id: "R2", denseScoreThreshold: 0.4});
        expect(cfg.denseScoreThreshold).toBe(0.4);
        expect(resolveConfig(cfg)).toEqual(cfg);
    });

    it("Step 2 leaves R0, R1m and R2 exactly as in Step 1: same resolved keys, same configHash as the committed baseline", () => {
        // configHash values recorded in results/2026-12-16-test-19ebdbff/summary.json (and reused by 0R's re-judge).
        expect(configHash(resolveConfig("R0"))).toBe("62463df905a5");
        expect(configHash(resolveConfig("R1m"))).toBe("2fd3014d30b4");
        expect(configHash(resolveConfig("R2"))).toBe("ff9eb449790d");
        for (const id of ["R0", "R1m", "R2"]) {
            expect(Object.keys(resolveConfig(id)).sort()).toEqual([
                "answerPromptVersion", "bm25MinScore", "bm25TopK", "chatModel", "chunker", "collection", "denseScoreThreshold", "denseTopK",
                "description", "embedDim", "embedModel", "evalTopK", "finalTopK", "fusion", "id", "llmOptions", "retrievers", "rrfK", "think",
            ]);
        }
    });

    it("hashes stably, and differently when a value changes", () => {
        expect(configHash(resolveConfig("R2"))).toMatch(/^[0-9a-f]{12}$/);
        expect(configHash(resolveConfig("R2"))).toBe(configHash(resolveConfig("R2")));
        expect(configHash(resolveConfig("R2"))).not.toBe(configHash(resolveConfig("R0")));
        expect(configHash(resolveConfig("R2"))).not.toBe(configHash(resolveConfig({id: "R2", denseScoreThreshold: DENSE_SCORE_THRESHOLD + 0.1})));
    });
});

describe("ask: health check first (A1.6)", () => {
    it("fails with Ollama's exact error before any retrieval or embedding", async () => {
        const events = [];
        const llm = fakeLLM({down: true});
        const {embedder, qdrant} = fakeDense([densePoint(SELF_RAG, 0.6)], events);
        await expect(ask("What does HyDE generate before retrieval?", "R2", {llm, embedder, qdrant, bm25Index}))
            .rejects.toThrow(/^Ollama not reachable at http:\/\/127\.0\.0\.1:11434$/);
        expect(embedder.embed).not.toHaveBeenCalled();
        expect(qdrant.query).not.toHaveBeenCalled();
        expect(llm.generate).not.toHaveBeenCalled();
    });

    it("rejects an empty question and an unknown config before calling anything", async () => {
        const llm = fakeLLM();
        await expect(ask("   ", "R2", {llm})).rejects.toThrow(/non-empty string/);
        await expect(ask("q", "R7", {llm})).rejects.toThrow(/Unknown retrieval config/);
        expect(llm.health).not.toHaveBeenCalled();
    });
});

describe("ask: refusal without the LLM (A1.8)", () => {
    it("refuses with the exact sentence when nothing passes the thresholds", async () => {
        const llm = fakeLLM();
        const {embedder, qdrant} = fakeDense([]); // Qdrant applies the cosine threshold: nothing left
        const res = await ask("What is the capital of France?", "R2", {llm, embedder, qdrant, bm25Index});
        expect(res.answer).toBe(REFUSAL_SENTENCE);
        expect(res.refused).toBe(true);
        expect(res.citations).toEqual([]);
        expect(res.ranked).toEqual([]);
        expect(llm.generate).not.toHaveBeenCalled();
        expect(res.trace.retrieval).toMatchObject({candidates: 0, final: 0, llm_called: false, refused: true, top_scores: []});
    });
});

describe("ask: thresholds come from the config", () => {
    it("refuses a weak BM25 match below the real BM25_MIN_SCORE, without the LLM", async () => {
        const q = "encoders";
        const [weak] = scoreBM25(bm25Index, q, 20, 0);
        expect(weak.score).toBeGreaterThan(0);
        expect(weak.score).toBeLessThan(BM25_MIN_SCORE);
        const llm = fakeLLM();
        const {embedder, qdrant} = fakeDense([]);
        const res = await ask(q, "R2", {llm, embedder, qdrant, bm25Index});
        expect(res.refused).toBe(true);
        expect(llm.generate).not.toHaveBeenCalled();
    });

    it("passes the dense top-k, threshold and collection to Qdrant (defaults and overrides)", async () => {
        const {embedder, qdrant} = fakeDense([]);
        await retrieve("q", "R0", {embedder, qdrant});
        expect(qdrant.query.mock.calls[0][1]).toMatchObject({using: "dense", limit: DENSE_TOP_K, score_threshold: DENSE_SCORE_THRESHOLD});
        await retrieve("q", {id: "R0", denseTopK: 7, denseScoreThreshold: 0.4, collection: "other_col"}, {embedder, qdrant});
        expect(qdrant.query.mock.calls[1][0]).toBe("other_col");
        expect(qdrant.query.mock.calls[1][1]).toMatchObject({limit: 7, score_threshold: 0.4});
    });
});

describe("ask: R2 answer with citations (A1.7)", () => {
    it("sends only the top FINAL_TOP_K chunks to the LLM; a citation past them is invalid", async () => {
        const many = Array.from({length: 8}, (_, i) => paperChunk("2310.11511v1", "Self-RAG", "S", i + 1, `passage number ${i} about something`));
        const llm = fakeLLM({answer: {answer: `Claim [${FINAL_TOP_K}] and [${FINAL_TOP_K + 1}].`, citations: []}});
        const {embedder, qdrant} = fakeDense(many.map((c, i) => densePoint(c, 0.9 - i * 0.01)));
        const res = await ask("q", "R0", {llm, embedder, qdrant, bm25Index});
        expect(res.ranked).toHaveLength(8);
        const context = llm.generate.mock.calls[0][0].messages[0].content;
        expect(context).toContain(`[${FINAL_TOP_K}] (`);
        expect(context).not.toContain(`[${FINAL_TOP_K + 1}] (`);
        expect(res.trace.retrieval.final).toBe(FINAL_TOP_K);
        expect(res.trace.retrieval.invalid_citations).toBe(1);
        expect(res.citations.map((c) => c.n)).toEqual([FINAL_TOP_K]);
    });

    it("fuses dense and BM25, sends the top FINAL_TOP_K, and maps citations to paper, section and page", async () => {
        const events = [];
        const llm = fakeLLM({answer: {answer: "A Retrieve token decides [1]. Also [9].", citations: [1, 9]}});
        const {embedder, qdrant} = fakeDense([densePoint(SELF_RAG, 0.62), densePoint(DPR, 0.31)], events);
        const res = await ask("How does Self-RAG decide when to retrieve?", "R2", {llm, embedder, qdrant, bm25Index, now: fakeClock()});

        expect(llm.events).toEqual(["health", "generate"]);
        expect(events).toEqual(["embed", "query"]);
        expect(qdrant.query.mock.calls[0][0]).toBe("rag_papers__te3s_1536__section_v1__dense");
        expect(res.refused).toBe(false);
        expect(res.ranked[0].chunkId).toBe(SELF_RAG.chunkId); // rank 1 in both lists
        expect(res.ranked.every((r) => r.source === "rrf")).toBe(true);
        expect(res.answer).toBe("A Retrieve token decides [1]. Also.");
        expect(res.citations).toEqual([{
            n: 1, chunkId: SELF_RAG.chunkId, paperId: "2310.11511v1", title: "Self-RAG", section: "3 Self-RAG › 3.1 Problem Formalization",
            pageStart: 4, pageEnd: 4, score: res.ranked[0].score, absUrl: "https://arxiv.org/abs/2310.11511",
        }]);

        // The context sent to the model is numbered and labelled.
        const req = llm.generate.mock.calls[0][0];
        expect(req.messages[0].content).toContain("[1] (Self-RAG, §3 Self-RAG › 3.1 Problem Formalization, p. 4)");
        expect(req.messages[0].content).toContain("<question>\nHow does Self-RAG decide when to retrieve?\n</question>");

        const t = res.trace;
        expect(t.config).toBe("R2");
        expect(t.configHash).toBe(configHash(resolveConfig("R2")));
        expect(t.traceId).toMatch(/^[0-9a-f-]{36}$/);
        expect(t.timings_ms).toMatchObject({embed: 10, retrieve: 20, rerank: 0, rewrite: 0, llm_prefill: 900, llm_gen: 1501});
        expect(t.timings_ms.total).toBeGreaterThan(0);
        expect(t.tokens).toEqual({prompt: 812, output: 31, embed_query: 7});
        expect(t.retrieval).toMatchObject({llm_called: true, refused: false, invalid_citations: 1, final: res.ranked.slice(0, FINAL_TOP_K).length});
        expect(t.retrieval.candidates).toBeGreaterThanOrEqual(2);
        expect(t.models).toEqual({chat: CHAT_MODEL, embed: EMBEDDING_MODEL, rerank: null});
    });

    it("passes the model's own refusal through with no citations", async () => {
        const llm = fakeLLM({answer: {answer: REFUSAL_SENTENCE, citations: []}});
        const {embedder, qdrant} = fakeDense([densePoint(HYDE, 0.4)]);
        const res = await ask("What does HyDE generate?", "R2", {llm, embedder, qdrant, bm25Index});
        expect(res).toMatchObject({answer: REFUSAL_SENTENCE, refused: true, citations: []});
        expect(res.trace.retrieval).toMatchObject({llm_called: true, refused: true});
    });

    it("reports a non-JSON model reply clearly", async () => {
        const llm = fakeLLM();
        llm.generate.mockResolvedValueOnce({text: "not json", model: CHAT_MODEL, usage: {promptTokens: 1, outputTokens: 1}, timings: {totalMs: 0, loadMs: 0, prefillMs: 0, genMs: 0}});
        const {embedder, qdrant} = fakeDense([densePoint(HYDE, 0.4)]);
        await expect(ask("What does HyDE generate?", "R2", {llm, embedder, qdrant, bm25Index})).rejects.toThrow(/not JSON/);
    });
});

describe("retrieve per config", () => {
    it("R1m uses only BM25: no embedding, no Qdrant", async () => {
        const {embedder, qdrant} = fakeDense([densePoint(SELF_RAG, 0.9)]);
        // A 3-chunk toy corpus scores below the real BM25_MIN_SCORE, so lower it for this test.
        const r = await retrieve("hypothetical document", {id: "R1m", bm25MinScore: 0}, {embedder, qdrant, bm25Index});
        expect(embedder.embed).not.toHaveBeenCalled();
        expect(qdrant.query).not.toHaveBeenCalled();
        expect(r.lists.dense).toBeNull();
        expect(r.ranked[0]).toMatchObject({chunkId: HYDE.chunkId, source: "bm25"});
        expect(r.tokens.embed_query).toBe(0);
    });

    it("R1m answers carry no embedding model in the trace", async () => {
        const llm = fakeLLM();
        const res = await ask("hypothetical document", {id: "R1m", bm25MinScore: 0}, {llm, bm25Index});
        expect(llm.generate).toHaveBeenCalledTimes(1);
        expect(res.trace.models.embed).toBe("");
    });

    it("R0 uses only dense retrieval, keeping cosine scores", async () => {
        const {embedder, qdrant} = fakeDense([densePoint(DPR, 0.5), densePoint(HYDE, 0.3)]);
        const r = await retrieve("dense retriever", "R0", {embedder, qdrant, bm25Index});
        expect(r.lists.bm25).toBeNull();
        expect(r.ranked.map((x) => [x.chunkId, x.score, x.source])).toEqual([[DPR.chunkId, 0.5, "dense"], [HYDE.chunkId, 0.3, "dense"]]);
        expect(r.candidates).toBe(2);
    });

    it("R2 returns at most evalTopK fused results", async () => {
        const many = Array.from({length: 30}, (_, i) => paperChunk("2310.11511v1", "Self-RAG", "S", 1, `retrieve token passage number ${i} with extra words`));
        const {embedder, qdrant} = fakeDense(many.map((c, i) => densePoint(c, 0.9 - i * 0.01)));
        const r = await retrieve("retrieve token passage", "R2", {embedder, qdrant, bm25Index: buildBM25Index(many)});
        expect(r.ranked).toHaveLength(EVAL_TOP_K);
        expect(r.candidates).toBe(30);
    });
});
