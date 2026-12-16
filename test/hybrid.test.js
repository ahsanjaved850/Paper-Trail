import {describe, expect, it, vi} from "vitest";
import {
    BM25_MIN_SCORE,
    CHAT_MODEL,
    DENSE_SCORE_THRESHOLD,
    EMBEDDING_MODEL,
    EVAL_TOP_K,
    FINAL_TOP_K,
    HYBRID_COLLECTION,
    MULTI_QUERY_N,
    REFUSAL_SENTENCE,
    RERANKER_DTYPE,
    RERANKER_MODEL,
    RERANK_MIN_SCORE,
    RERANK_TOP_N,
    REWRITE_PROMPT_VERSION,
    RRF_K,
    SPARSE_ENCODER_VERSION,
} from "../src/config.js";
import {RETRIEVAL_CONFIGS, ask, configHash, rerankPassage, resolveConfig, retrievalRefusal, retrieve} from "../src/pipeline.js";
import {chunkIdFor, paperSearchText} from "../src/prepareChunks.js";
import {buildBM25Index, scoreBM25} from "../src/retrieval/bm25Memory.js";
import {buildHybridRequest, searchHybrid, sortFused} from "../src/retrieval/hybrid.js";
import {canonicalJson} from "../src/cache.js";
import {hasTerms, retrieveSparse, searchSparse} from "../src/retrieval/sparse.js";
import {encodeDocuments, encodeQuery} from "../src/retrieval/sparseEncoder.js";
import {toPoints} from "../src/store/qdrantStore.js";
import {createFakeQdrant} from "./helpers/fakeQdrant.js";

// B1 (docs/STEP2_PLAN.md): Qdrant sparse retrieval (R1q), native hybrid (R2n, R2-t), the reranker (R3),
// multi-query (R4) and the replay contract ask(question, {config, retrieved}). Offline: a fake Qdrant
// (test/helpers/fakeQdrant.js) that scores sparse queries with Qdrant's IDF and fuses prefetches with RRF, a
// fake embedder, fake reranker, fake rewriter and fake LLM. The one real-model smoke test at the end runs
// with RUN_INTEGRATION=1 (local reranker from .cache/models, no network).

// ---------------------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------------------

/** A paper chunk with the full PRD §5.2 payload. @returns {any} */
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
const FRONT = paperChunk("2005.11401v4", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "", 1,
    "Large pre-trained language models store factual knowledge in their parameters; retrieval adds a non-parametric memory.");
const CORPUS = [SELF_RAG, HYDE, DPR, FRONT];
/** Toy 3-d dense vectors: HyDE is closest to [1, 0, 0], then DPR, then Self-RAG; the front-matter chunk is far. */
const DENSE = {[SELF_RAG.chunkId]: [0.6, 0.8, 0], [HYDE.chunkId]: [1, 0.05, 0], [DPR.chunkId]: [0.9, 0.4, 0], [FRONT.chunkId]: [0, 0, 1]};

/**
 * A fake Qdrant holding `chunks` in the hybrid collection (dense 3-d + sparse with IDF), calls cleared; `query` is a spy.
 * @returns {Promise<any>}
 */
async function hybridQdrant(chunks = CORPUS, dense = DENSE, fakeOpts = {}) {
    const qdrant = createFakeQdrant(fakeOpts);
    await qdrant.createCollection(HYBRID_COLLECTION, {vectors: {dense: {size: 3, distance: "Cosine"}}, sparse_vectors: {sparse: {modifier: "idf"}}});
    const {vectors} = encodeDocuments(chunks);
    await qdrant.upsert(HYBRID_COLLECTION, {points: toPoints(chunks, chunks.map((c) => dense[c.chunkId] ?? [0, 1, 0]), vectors)});
    qdrant.calls.length = 0;
    vi.spyOn(qdrant, "query");
    return qdrant;
}

/**
 * Fake embedder: every text maps to `vectorFor(text)` (default [1, 0, 0]).
 * @param {(text: string) => number[]} [vectorFor]
 * @returns {any}
 */
function fakeEmbedder(vectorFor = () => [1, 0, 0]) {
    return {
        id: "openai", model: EMBEDDING_MODEL, dim: 3, maxInputTokens: 8192,
        embed: vi.fn(async (texts) => texts.map((t) => vectorFor(t))),
        countTokens: vi.fn((text) => text.split(/\s+/).length),
        estimateCost: () => ({tokens: 0, usd: 0}),
        uncached: () => [],
    };
}

/**
 * Fake reranker: the score of a passage is `scoreFor(query, passage)`; records every call and warmup.
 * @param {(query: string, passage: string) => number} [scoreFor]
 * @param {{ model?: string, dtype?: string }} [opts]
 * @returns {any}
 */
function fakeReranker(scoreFor = (_q, p) => (p.includes("Retrieve token") ? 3 : -2), {model = RERANKER_MODEL, dtype = RERANKER_DTYPE} = {}) {
    const events = [];
    return {
        events,
        id: `${model}:${dtype}`, model, dtype,
        warmup: vi.fn(async () => { events.push("warmup"); }),
        rerank: vi.fn(async (query, passages) => { events.push("rerank"); return passages.map((p) => scoreFor(query, p)); }),
    };
}

/**
 * Fake Ollama provider. A request whose JSON schema asks for `queries` is a rewrite request: it gets `rewrites`.
 * @returns {any}
 */
function fakeLLM({answer = {answer: "Self-RAG decides with a Retrieve token [1].", citations: [1]}, rewrites = ["When does Self-RAG retrieve passages?"]} = {}) {
    const events = [];
    return {
        events,
        id: "ollama",
        model: CHAT_MODEL,
        health: vi.fn(async () => { events.push("health"); }),
        generate: vi.fn(async (req) => {
            const isRewrite = Boolean(req?.format?.properties?.queries);
            events.push(isRewrite ? "rewrite" : "generate");
            return {
                text: JSON.stringify(isRewrite ? {queries: rewrites} : answer),
                model: CHAT_MODEL,
                usage: {promptTokens: 812, outputTokens: 31},
                timings: {totalMs: 2500, loadMs: 100, prefillMs: 900, genMs: 1500},
            };
        }),
    };
}

/** Fake QueryRewriter with rewriteDetailed (the shape retrieval/rewrite.js returns). @returns {any} */
function fakeRewriter(queries, {warning = null, promptVersion = REWRITE_PROMPT_VERSION} = {}) {
    return {
        promptVersion,
        model: CHAT_MODEL,
        rewrite: vi.fn(async () => queries),
        rewriteDetailed: vi.fn(async () => ({
            queries, warning, dropped: {empty: 0, original: 0, duplicate: 0, extra: 0}, llmCalled: true,
            model: CHAT_MODEL, promptVersion, usage: {promptTokens: 200, outputTokens: 40}, timings: {totalMs: 1, loadMs: 0, prefillMs: 0, genMs: 1},
        })),
    };
}

/** A fake ms clock that advances 10 ms per reading. */
function fakeClock() {
    let t = 0;
    return () => (t += 10);
}

/** Thresholds a 4-chunk toy corpus can pass (its BM25 scores sit far below the real BM25_MIN_SCORE). */
const TOY = {denseScoreThreshold: 0, bm25MinScore: 0};
/** Only the dense prefetch passes (no toy BM25 score reaches 1000): the fused order is then HyDE, DPR, Self-RAG, front matter. */
const DENSE_ONLY = {denseScoreThreshold: 0, bm25MinScore: 1000};

/** Deps that throw if retrieval touches them: proof that a replay makes no retrieval call. @returns {any} */
function forbiddenDeps() {
    const boom = (what) => vi.fn(async () => { throw new Error(`${what} must not be called`); });
    return {
        embedder: {...fakeEmbedder(), embed: boom("embed")},
        qdrant: {query: boom("Qdrant query")},
        reranker: {...fakeReranker(), warmup: boom("reranker warmup"), rerank: boom("rerank")},
        rewriter: {promptVersion: REWRITE_PROMPT_VERSION, rewrite: boom("rewrite"), rewriteDetailed: boom("rewriteDetailed")},
        bm25Index: {get chunks() { throw new Error("BM25 must not be used"); }, docFreq: new Map(), N: 1, avgdl: 1},
    };
}

// ---------------------------------------------------------------------------------------------------------
// sparse.js (R1q)
// ---------------------------------------------------------------------------------------------------------

describe("searchSparse / retrieveSparse", () => {
    it("sends one sparse query on the hybrid collection with the BM25 threshold, and labels results 'sparse'", async () => {
        const qdrant = await hybridQdrant();
        const vector = encodeQuery("hypothetical document");
        const res = await searchSparse(vector, {client: qdrant, scoreThreshold: 0});
        expect(qdrant.query).toHaveBeenCalledTimes(1);
        const [collection, body] = qdrant.query.mock.calls[0];
        expect(collection).toBe(HYBRID_COLLECTION);
        expect(body).toEqual({query: {indices: vector.indices, values: vector.values}, using: "sparse", limit: 20, score_threshold: 0, with_payload: true, with_vector: false});
        expect(res[0]).toMatchObject({chunkId: HYDE.chunkId, source: "sparse"});
        expect(res[0].payload).toEqual(HYDE.payload);
    });

    it("defaults to BM25_MIN_SCORE, and sends no threshold when it is null", async () => {
        const qdrant = await hybridQdrant();
        await retrieveSparse("hypothetical document", {client: qdrant});
        expect(qdrant.query.mock.calls[0][1].score_threshold).toBe(BM25_MIN_SCORE);
        await retrieveSparse("hypothetical document", {client: qdrant, scoreThreshold: null});
        expect(qdrant.query.mock.calls[1][1]).not.toHaveProperty("score_threshold");
    });

    it("never sends an empty sparse query: a stop-word-only question returns [] with no request", async () => {
        const qdrant = await hybridQdrant();
        expect(encodeQuery("what is the of and")).toEqual({indices: [], values: []});
        expect(hasTerms(encodeQuery("what is the of and"))).toBe(false);
        expect(await retrieveSparse("what is the of and", {client: qdrant})).toEqual([]);
        expect(qdrant.query).not.toHaveBeenCalled();
    });

    it("turns a missing collection into a hint to build the hybrid index", async () => {
        const qdrant = createFakeQdrant();
        await expect(retrieveSparse("hypothetical document", {client: qdrant, collection: "nope"}))
            .rejects.toThrow('Qdrant collection "nope" not found. Run `npm run index -- --yes --collection nope` first.');
    });

    it("scores like the in-memory BM25 (R1m) on the same chunks: same order, same scores (server-side IDF)", async () => {
        const qdrant = await hybridQdrant();
        const index = buildBM25Index(CORPUS);
        for (const q of ["hypothetical document", "dense passage retriever encoders", "Retrieve token reflection", "language model knowledge retrieval"]) {
            const sparse = await retrieveSparse(q, {client: qdrant, scoreThreshold: null});
            const memory = scoreBM25(index, q, 20, 0);
            expect(sparse.map((r) => r.chunkId)).toEqual(memory.map((r) => r.chunkId));
            sparse.forEach((r, i) => expect(r.score).toBeCloseTo(memory[i].score, 9));
        }
    });
});

// ---------------------------------------------------------------------------------------------------------
// hybrid.js (R2n)
// ---------------------------------------------------------------------------------------------------------

describe("buildHybridRequest / searchHybrid", () => {
    const sparse = encodeQuery("hypothetical document");

    it("builds one query with a dense and a sparse prefetch, each with its own limit and threshold, fused by RRF with k", () => {
        expect(buildHybridRequest([1, 0, 0], sparse, {denseTopK: 20, denseScoreThreshold: 0.3, sparseTopK: 20, sparseScoreThreshold: 8, rrfK: 60, limit: 40})).toEqual({
            prefetch: [
                {query: [1, 0, 0], using: "dense", limit: 20, score_threshold: 0.3},
                {query: {indices: sparse.indices, values: sparse.values}, using: "sparse", limit: 20, score_threshold: 8},
            ],
            query: {rrf: {k: 60}},
            limit: 40,
            with_payload: true,
            with_vector: false,
        });
    });

    it("defaults to the config.js values", () => {
        const body = buildHybridRequest([1, 0, 0], sparse);
        expect(body.prefetch.map((p) => [p.limit, p.score_threshold])).toEqual([[20, DENSE_SCORE_THRESHOLD], [20, BM25_MIN_SCORE]]);
        expect(body.query).toEqual({rrf: {k: RRF_K}});
        expect(body.limit).toBe(EVAL_TOP_K);
    });

    it("drops the sparse prefetch for an empty sparse query, and score thresholds that are null", () => {
        const body = buildHybridRequest([1, 0, 0], {indices: [], values: []}, {denseScoreThreshold: null});
        expect(body.prefetch).toEqual([{query: [1, 0, 0], using: "dense", limit: 20}]);
        const off = buildHybridRequest([1, 0, 0], sparse, {denseScoreThreshold: null, sparseScoreThreshold: null});
        expect(off.prefetch.every((p) => !("score_threshold" in p))).toBe(true);
    });

    it("keeps the legacy {fusion: 'rrf'} form for servers older than 1.16", () => {
        expect(buildHybridRequest([1, 0, 0], sparse, {legacyFusion: true}).query).toEqual({fusion: "rrf"});
    });

    it("refuses a missing dense vector and an RRF k Qdrant would reject", () => {
        expect(() => buildHybridRequest([], sparse)).toThrow(/dense query vector is missing/);
        expect(() => buildHybridRequest([1, 0, 0], sparse, {rrfK: 0})).toThrow(/positive integer/);
        expect(() => buildHybridRequest([1, 0, 0], sparse, {rrfK: 1.5})).toThrow(/positive integer/);
    });

    it("returns the server's fused list, best first, labelled 'rrf'", async () => {
        const qdrant = await hybridQdrant();
        const res = await searchHybrid([1, 0, 0], sparse, {client: qdrant, denseScoreThreshold: 0, sparseScoreThreshold: 0, limit: 40});
        expect(qdrant.query).toHaveBeenCalledTimes(1);
        expect(res[0]).toMatchObject({chunkId: HYDE.chunkId, source: "rrf"}); // rank 1 in both prefetches
        expect(res.map((r) => r.score)).toEqual([...res.map((r) => r.score)].sort((a, b) => b - a));
    });

    it("orders tied RRF scores by chunkId, whatever tie order the server uses", async () => {
        // Dense prefers DPR then HyDE; sparse matches only Self-RAG and the front matter: no overlap, so ranks tie pairwise.
        const dense = {[DPR.chunkId]: [1, 0, 0], [HYDE.chunkId]: [0.9, 0.4, 0], [SELF_RAG.chunkId]: [0, 1, 0], [FRONT.chunkId]: [0, 0, 1]};
        const sparseQ = encodeQuery("reflection tokens parametric memory");
        const opts = {denseScoreThreshold: 0.1, sparseScoreThreshold: 0, limit: 40};
        const a = await searchHybrid([1, 0, 0], sparseQ, {client: await hybridQdrant(CORPUS, dense), ...opts});
        const b = await searchHybrid([1, 0, 0], sparseQ, {client: await hybridQdrant(CORPUS, dense, {reverseTies: true}), ...opts});
        expect(a).toHaveLength(4);
        expect(a[0].score).toBe(a[1].score); // a real tie: dense rank 1 vs sparse rank 1
        expect(b).toEqual(a);
        expect(a.map((r) => r.chunkId)).toEqual(sortFused(a).map((r) => r.chunkId));
        expect([a[0].chunkId, a[1].chunkId]).toEqual([a[0].chunkId, a[1].chunkId].sort());
    });

    it("sortFused: score descending, then chunkId; does not mutate its input", () => {
        const items = /** @type {any[]} */ ([{chunkId: "b", score: 1}, {chunkId: "c", score: 2}, {chunkId: "a", score: 1}]);
        expect(sortFused(items).map((r) => r.chunkId)).toEqual(["c", "a", "b"]);
        expect(items.map((r) => r.chunkId)).toEqual(["b", "c", "a"]);
    });

    it("the fake, like Qdrant, returns payloads only when with_payload is true", async () => {
        const qdrant = await hybridQdrant();
        const {points} = await qdrant.query(HYBRID_COLLECTION, {query: [1, 0, 0], using: "dense", limit: 2});
        expect(points.every((p) => !("payload" in p))).toBe(true);
    });
});

// ---------------------------------------------------------------------------------------------------------
// Configs
// ---------------------------------------------------------------------------------------------------------

describe("resolveConfig: Step 2 configs", () => {
    it("defines R1q, R2n, R2-t, R3 and R4 on the hybrid collection", () => {
        const pick = (id) => {
            const c = resolveConfig(id);
            return {retrievers: c.retrievers, fusion: c.fusion, collection: c.collection, sparseEncoder: c.sparseEncoder, reranker: c.reranker, rerankTopN: c.rerankTopN, rerankMinScore: c.rerankMinScore, multiQueryN: c.multiQueryN, rewritePromptVersion: c.rewritePromptVersion};
        };
        const base = {collection: HYBRID_COLLECTION, sparseEncoder: SPARSE_ENCODER_VERSION, multiQueryN: undefined, rewritePromptVersion: undefined};
        const reranker = {model: RERANKER_MODEL, dtype: RERANKER_DTYPE};
        expect(pick("R1q")).toEqual({...base, retrievers: ["sparse"], fusion: null, reranker: null, rerankTopN: null, rerankMinScore: null});
        expect(pick("R2n")).toEqual({...base, retrievers: ["dense", "sparse"], fusion: "qdrant_rrf", reranker: null, rerankTopN: null, rerankMinScore: null});
        expect(pick("R2-t")).toEqual(pick("R2n"));
        expect(pick("R3")).toEqual({...base, retrievers: ["dense", "sparse"], fusion: "qdrant_rrf", reranker, rerankTopN: RERANK_TOP_N, rerankMinScore: RERANK_MIN_SCORE});
        expect(pick("R4")).toEqual({...base, retrievers: ["dense", "sparse"], fusion: "qdrant_rrf", reranker, rerankTopN: RERANK_TOP_N, rerankMinScore: RERANK_MIN_SCORE, multiQueryN: MULTI_QUERY_N, rewritePromptVersion: REWRITE_PROMPT_VERSION});
    });

    it("R2-t is R2n with both thresholds off (null); every other config keeps the tuned thresholds", () => {
        expect(resolveConfig("R2-t")).toMatchObject({denseScoreThreshold: null, bm25MinScore: null});
        for (const id of ["R1q", "R2n", "R3", "R4"]) expect(resolveConfig(id)).toMatchObject({denseScoreThreshold: DENSE_SCORE_THRESHOLD, bm25MinScore: BM25_MIN_SCORE});
    });

    it("every config resolves back to itself, and every config has its own configHash", () => {
        const hashes = new Set();
        for (const id of Object.keys(RETRIEVAL_CONFIGS)) {
            const cfg = resolveConfig(id);
            expect(resolveConfig(cfg)).toEqual(cfg);
            hashes.add(configHash(cfg));
        }
        expect(hashes.size).toBe(Object.keys(RETRIEVAL_CONFIGS).length);
    });

    it("accepts a resolved config back even with its keys re-sorted (canonicalJson, jq -S)", () => {
        for (const id of ["R3", "R4"]) {
            const cfg = resolveConfig(id);
            const sorted = JSON.parse(canonicalJson(cfg));
            expect(Object.keys(sorted.reranker)).toEqual(["dtype", "model"]);
            expect(resolveConfig(sorted)).toEqual(cfg);
            expect(configHash(resolveConfig(sorted))).toBe(configHash(cfg));
        }
        expect(() => resolveConfig(/** @type {any} */ ({id: "R3", reranker: {dtype: RERANKER_DTYPE, model: "Other/model"}}))).toThrow(/"reranker" cannot be overridden/);
    });

    it("hashes the reranker settings: a rerankMinScore or rerankTopN change gives a new R3 hash", () => {
        const h = configHash(resolveConfig("R3"));
        expect(configHash(resolveConfig({id: "R3", rerankMinScore: -2}))).not.toBe(h);
        expect(configHash(resolveConfig({id: "R3", rerankTopN: 10}))).not.toBe(h);
        expect(configHash(resolveConfig({id: "R3", rerankMinScore: RERANK_MIN_SCORE}))).toBe(h); // the tuned value is the default
        expect(configHash(resolveConfig({id: "R3", rerankMinScore: null}))).not.toBe(h); // null (rule off) is a different config
        expect(configHash(resolveConfig({id: "R4", multiQueryN: 2}))).not.toBe(configHash(resolveConfig("R4")));
    });

    it("rerank and multi-query overrides apply only where they mean something", () => {
        expect(resolveConfig({id: "R3", rerankMinScore: -1.5}).rerankMinScore).toBe(-1.5);
        expect(resolveConfig({id: "R4", rerankMinScore: 0, multiQueryN: 1})).toMatchObject({rerankMinScore: 0, multiQueryN: 1});
        expect(() => resolveConfig({id: "R2", rerankMinScore: 0})).toThrow('resolveConfig: "rerankMinScore" only applies to configs with a reranker (R3, R4), not R2.');
        expect(() => resolveConfig({id: "R2n", rerankTopN: 10})).toThrow(/"rerankTopN" only applies to configs with a reranker/);
        expect(() => resolveConfig({id: "R3", multiQueryN: 2})).toThrow('resolveConfig: "multiQueryN" only applies to the multi-query config (R4), not R3.');
        expect(() => resolveConfig(/** @type {any} */ ({id: "R3", reranker: {model: "other", dtype: "fp32"}}))).toThrow(/"reranker" cannot be overridden/);
        expect(() => resolveConfig(/** @type {any} */ ({id: "R2n", sparseEncoder: "v0"}))).toThrow(/"sparseEncoder" cannot be overridden/);
    });

    it("refuses inconsistent values", () => {
        expect(() => resolveConfig({id: "R3", rerankTopN: FINAL_TOP_K - 1})).toThrow(/rerankTopN must be an integer from finalTopK \(5\) to evalTopK \(20\)/);
        expect(() => resolveConfig({id: "R3", rerankTopN: EVAL_TOP_K + 1})).toThrow(/rerankTopN must be/);
        expect(() => resolveConfig(/** @type {any} */ ({id: "R3", rerankMinScore: "0.5"}))).toThrow(/rerankMinScore must be a number/);
        expect(() => resolveConfig({id: "R4", multiQueryN: -1})).toThrow(/multiQueryN must be a non-negative integer/);
        expect(() => resolveConfig(/** @type {any} */ ({id: "R2n", denseScoreThreshold: "0.3"}))).toThrow(/denseScoreThreshold must be a number or null/);
    });
});

describe("retrievalRefusal", () => {
    const r3 = resolveConfig({id: "R3", rerankMinScore: 0});
    const item = (rerankScore) => /** @type {any} */ ({chunkId: "c", payload: {}, score: rerankScore, source: "rerank", rerankScore});

    it("'thresholds' for an empty list, 'rerank_min_score' when the top rerank score is below the minimum, else null", () => {
        expect(retrievalRefusal(resolveConfig("R2"), [])).toBe("thresholds");
        expect(retrievalRefusal(r3, [])).toBe("thresholds");
        expect(retrievalRefusal(r3, [item(-0.01), item(-3)])).toBe("rerank_min_score");
        expect(retrievalRefusal(r3, [item(0), item(-3)])).toBeNull(); // at the minimum passes
        expect(retrievalRefusal(resolveConfig("R3"), [item(-9)])).toBe("rerank_min_score"); // the tuned RERANK_MIN_SCORE applies by default
        expect(retrievalRefusal(resolveConfig({id: "R3", rerankMinScore: null}), [item(-9)])).toBeNull(); // null: rule off
        expect(retrievalRefusal(resolveConfig("R2n"), [item(-9)])).toBeNull(); // no reranker
    });
});

// ---------------------------------------------------------------------------------------------------------
// retrieve(): R1q, R2n, R2-t
// ---------------------------------------------------------------------------------------------------------

describe("retrieve: R1q (Qdrant sparse only)", () => {
    it("embeds nothing and sends one sparse query with the BM25 threshold", async () => {
        const qdrant = await hybridQdrant();
        const embedder = fakeEmbedder();
        const r = await retrieve("hypothetical document", {id: "R1q", ...TOY}, {qdrant, embedder, now: fakeClock()});
        expect(embedder.embed).not.toHaveBeenCalled();
        expect(qdrant.query).toHaveBeenCalledTimes(1);
        expect(qdrant.query.mock.calls[0][1]).toMatchObject({using: "sparse", limit: 20, score_threshold: 0});
        expect(r.ranked[0]).toMatchObject({chunkId: HYDE.chunkId, source: "sparse"});
        expect(r.lists).toEqual({dense: null, bm25: null, sparse: r.ranked, fused: null});
        expect(r.candidates).toBe(r.ranked.length);
        expect(r.timings_ms).toEqual({embed: 0, retrieve: 10, rerank: 0, rewrite: 0});
        expect(r).toMatchObject({queries: ["hypothetical document"], rewrite: null, refusedBy: null, tokens: {embed_query: 0}});
    });

    it("a stop-word-only question sends nothing to Qdrant and refuses before the LLM ('thresholds')", async () => {
        const qdrant = await hybridQdrant();
        const r = await retrieve("What is the?", "R1q", {qdrant});
        expect(qdrant.query).not.toHaveBeenCalled();
        expect(r).toMatchObject({ranked: [], candidates: 0, refusedBy: "thresholds"});
        const llm = fakeLLM();
        const res = await ask("What is the?", "R1q", {llm, qdrant});
        expect(res).toMatchObject({answer: REFUSAL_SENTENCE, refused: true, citations: []});
        expect(llm.generate).not.toHaveBeenCalled();
        expect(res.trace.retrieval).toMatchObject({refused: true, llm_called: false, refused_by: "thresholds"});
        expect(res.trace.models).toEqual({chat: CHAT_MODEL, embed: "", rerank: null});
    });
});

describe("retrieve: R2n (native hybrid) and R2-t", () => {
    it("makes ONE Qdrant query with the dense and sparse prefetches and server RRF; ranked is the fused list", async () => {
        const qdrant = await hybridQdrant();
        const embedder = fakeEmbedder();
        const r = await retrieve("hypothetical document", "R2n", {qdrant, embedder, now: fakeClock()});
        expect(embedder.embed).toHaveBeenCalledTimes(1);
        expect(embedder.embed).toHaveBeenCalledWith(["hypothetical document"], {caller: "query"});
        expect(qdrant.query).toHaveBeenCalledTimes(1);
        const [collection, body] = qdrant.query.mock.calls[0];
        expect(collection).toBe(HYBRID_COLLECTION);
        const sparse = encodeQuery("hypothetical document");
        expect(body).toEqual({
            prefetch: [
                {query: [1, 0, 0], using: "dense", limit: 20, score_threshold: DENSE_SCORE_THRESHOLD},
                {query: {indices: sparse.indices, values: sparse.values}, using: "sparse", limit: 20, score_threshold: BM25_MIN_SCORE},
            ],
            query: {rrf: {k: RRF_K}},
            limit: 40, // denseTopK + bm25TopK: every candidate comes back, so the count is exact
            with_payload: true,
            with_vector: false,
        });
        // Toy BM25 scores are below 8.0, so only the dense prefetch contributes here.
        expect(r.ranked.map((x) => x.chunkId)).toEqual([HYDE.chunkId, DPR.chunkId, SELF_RAG.chunkId]);
        expect(r.ranked.every((x) => x.source === "rrf")).toBe(true);
        expect(r.lists).toEqual({dense: null, bm25: null, sparse: null, fused: r.ranked});
        expect(r).toMatchObject({candidates: 3, refusedBy: null, queries: ["hypothetical document"], rewrite: null, tokens: {embed_query: 2}});
        expect(r.timings_ms).toEqual({embed: 10, retrieve: 10, rerank: 0, rewrite: 0});
    });

    it("counts candidates over both prefetches and keeps at most evalTopK", async () => {
        const many = Array.from({length: 30}, (_, i) => paperChunk("2310.11511v1", "Self-RAG", "S", 1, `retrieve token passage number ${i} with extra words`));
        // Dense ranks the chunks 29..10 first; the sparse scores tie, so sparse keeps 0..19: a union of 30.
        const dense = Object.fromEntries(many.map((c, i) => [c.chunkId, [1, (29 - i) / 30, 0]]));
        const qdrant = await hybridQdrant(many, dense);
        const r = await retrieve("retrieve token passage", {id: "R2n", ...TOY}, {qdrant, embedder: fakeEmbedder()});
        expect(r.ranked).toHaveLength(EVAL_TOP_K);
        expect(r.candidates).toBe(30); // 20 dense + 20 sparse, union of 30 chunks
        expect(r.lists.fused).toHaveLength(EVAL_TOP_K);
    });

    it("a stop-word-only question goes through with the dense prefetch alone", async () => {
        const qdrant = await hybridQdrant();
        const r = await retrieve("what is the of", "R2n", {qdrant, embedder: fakeEmbedder()});
        expect(qdrant.query.mock.calls[0][1].prefetch).toEqual([{query: [1, 0, 0], using: "dense", limit: 20, score_threshold: DENSE_SCORE_THRESHOLD}]);
        expect(r.ranked.length).toBeGreaterThan(0);
    });

    it("refuses before the LLM when neither prefetch passes its threshold", async () => {
        const qdrant = await hybridQdrant();
        const llm = fakeLLM();
        const res = await ask("sourdough starter hydration", "R2n", {llm, qdrant, embedder: fakeEmbedder(() => [0, -1, 0])});
        expect(res).toMatchObject({answer: REFUSAL_SENTENCE, refused: true, ranked: []});
        expect(llm.generate).not.toHaveBeenCalled();
        expect(res.trace.retrieval).toMatchObject({refused_by: "thresholds", candidates: 0});
    });

    it("R2-t sends no score_threshold in either prefetch", async () => {
        const qdrant = await hybridQdrant();
        const r = await retrieve("hypothetical document", "R2-t", {qdrant, embedder: fakeEmbedder()});
        const {prefetch} = qdrant.query.mock.calls[0][1];
        expect(prefetch).toHaveLength(2);
        expect(prefetch.every((p) => !("score_threshold" in p))).toBe(true);
        expect(r.ranked.length).toBe(4); // every chunk has a cosine, even the far one
    });
});

// ---------------------------------------------------------------------------------------------------------
// R3: reranking
// ---------------------------------------------------------------------------------------------------------

describe("retrieve/ask: R3 (R2n + cross-encoder)", () => {
    it("reorders the fused list by the reranker, scoring the searchText form against the question", async () => {
        const qdrant = await hybridQdrant();
        const reranker = fakeReranker();
        const q = "How does Self-RAG decide when to retrieve?";
        const r = await retrieve(q, {id: "R3", ...DENSE_ONLY}, {qdrant, embedder: fakeEmbedder(), reranker, now: fakeClock()});
        // Fused order: HyDE, DPR, Self-RAG, ...; the reranker puts Self-RAG first.
        expect(r.lists.fused.map((x) => x.chunkId)).toEqual([HYDE.chunkId, DPR.chunkId, SELF_RAG.chunkId, FRONT.chunkId]);
        expect(r.ranked[0]).toMatchObject({chunkId: SELF_RAG.chunkId, source: "rerank", score: 3, rerankScore: 3});
        expect(r.ranked[0].fusedScore).toBe(r.lists.fused.find((x) => x.chunkId === SELF_RAG.chunkId).score);
        expect(r.ranked.every((x) => x.score === x.rerankScore && typeof x.fusedScore === "number")).toBe(true);
        // Ties (-2) keep the fused order.
        const fusedRest = r.lists.fused.map((x) => x.chunkId).filter((id) => id !== SELF_RAG.chunkId);
        expect(r.ranked.slice(1).map((x) => x.chunkId)).toEqual(fusedRest);

        expect(reranker.rerank).toHaveBeenCalledTimes(1);
        const [query, passages] = reranker.rerank.mock.calls[0];
        expect(query).toBe(q);
        expect(passages).toEqual(r.lists.fused.map((x) => CORPUS.find((c) => c.chunkId === x.chunkId).searchText));
        expect(passages[0]).toBe(`${HYDE.payload.title} — ${HYDE.payload.section}: ${HYDE.payload.text}`);
        expect(reranker.events).toEqual(["warmup", "rerank"]); // model loaded before the rerank clock starts
        expect(r.timings_ms).toEqual({embed: 10, retrieve: 10, rerank: 10, rewrite: 0});
        expect(r.refusedBy).toBeNull();
    });

    it("rebuilds the searchText form from a payload, with or without a section", () => {
        expect(rerankPassage(SELF_RAG.payload)).toBe(SELF_RAG.searchText);
        expect(rerankPassage(FRONT.payload)).toBe(FRONT.searchText);
        expect(FRONT.searchText.startsWith("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks: ")).toBe(true);
    });

    it("sends the reranker's top FINAL_TOP_K to the LLM and records rerank time and model in the trace", async () => {
        const qdrant = await hybridQdrant();
        const llm = fakeLLM();
        const res = await ask("How does Self-RAG decide when to retrieve?", {id: "R3", ...DENSE_ONLY}, {llm, qdrant, embedder: fakeEmbedder(), reranker: fakeReranker(), now: fakeClock()});
        expect(llm.events).toEqual(["health", "generate"]);
        const context = llm.generate.mock.calls[0][0].messages[0].content;
        expect(context).toContain("[1] (Self-RAG, §3 Self-RAG › 3.1 Problem Formalization, p. 4)");
        expect(res.citations[0]).toMatchObject({n: 1, chunkId: SELF_RAG.chunkId, score: 3});
        expect(res.trace.timings_ms).toMatchObject({embed: 10, retrieve: 10, rerank: 10, rewrite: 0});
        expect(res.trace.models).toEqual({chat: CHAT_MODEL, embed: EMBEDDING_MODEL, rerank: `${RERANKER_MODEL}:${RERANKER_DTYPE}`});
        expect(res.trace.retrieval).toMatchObject({top_scores: [3, -2, -2, -2], refused: false, refused_by: null, llm_called: true});
        expect(res.trace.configHash).toBe(configHash(resolveConfig({id: "R3", ...DENSE_ONLY})));
    });

    it("refuses without calling the LLM when the top rerank score is below rerankMinScore; ranked stays complete", async () => {
        const qdrant = await hybridQdrant();
        const llm = fakeLLM();
        const reranker = fakeReranker(() => -4);
        /** @type {any} */
        const cfg = {id: "R3", ...DENSE_ONLY, rerankMinScore: -3};
        const res = await ask("How does Self-RAG decide when to retrieve?", cfg, {llm, qdrant, embedder: fakeEmbedder(), reranker});
        expect(res).toMatchObject({answer: REFUSAL_SENTENCE, refused: true, citations: []});
        expect(res.ranked).toHaveLength(4);
        expect(llm.events).toEqual(["health"]);
        expect(res.trace.retrieval).toMatchObject({refused: true, llm_called: false, refused_by: "rerank_min_score", final: 4, top_scores: [-4, -4, -4, -4]});
        const r = await retrieve("How does Self-RAG decide when to retrieve?", cfg, {qdrant, embedder: fakeEmbedder(), reranker});
        expect(r.refusedBy).toBe("rerank_min_score");
    });

    it("with rerankMinScore null (the rule switched off) a very low rerank score still reaches the LLM", async () => {
        const qdrant = await hybridQdrant();
        const llm = fakeLLM();
        const res = await ask("How does Self-RAG decide when to retrieve?", {id: "R3", ...DENSE_ONLY, rerankMinScore: null}, {llm, qdrant, embedder: fakeEmbedder(), reranker: fakeReranker(() => -10)});
        expect(llm.generate).toHaveBeenCalledTimes(1);
        expect(res.trace.retrieval.refused_by).toBeNull();
    });

    it("the model's own refusal is recorded as refused_by 'llm'", async () => {
        const qdrant = await hybridQdrant();
        const llm = fakeLLM({answer: {answer: REFUSAL_SENTENCE, citations: []}});
        const res = await ask("How does Self-RAG decide when to retrieve?", {id: "R3", ...DENSE_ONLY}, {llm, qdrant, embedder: fakeEmbedder(), reranker: fakeReranker()});
        expect(res.trace.retrieval).toMatchObject({refused: true, llm_called: true, refused_by: "llm"});
    });

    it("an empty fused list never loads the reranker", async () => {
        const qdrant = await hybridQdrant();
        const reranker = fakeReranker();
        const r = await retrieve("sourdough", "R3", {qdrant, embedder: fakeEmbedder(() => [0, -1, 0]), reranker});
        expect(r).toMatchObject({ranked: [], refusedBy: "thresholds"});
        expect(reranker.warmup).not.toHaveBeenCalled();
        expect(reranker.rerank).not.toHaveBeenCalled();
    });

    it("reranks only the top rerankTopN; the rest keep fused order, source 'rrf' and no rerankScore", async () => {
        const many = Array.from({length: 12}, (_, i) => paperChunk("2310.11511v1", "Self-RAG", "S", 1, `retrieve token passage number ${i} with extra words`));
        const dense = Object.fromEntries(many.map((c, i) => [c.chunkId, [1, i / 12, 0]]));
        const qdrant = await hybridQdrant(many, dense);
        const reranker = fakeReranker((_q, p) => Number(/number (\d+)/.exec(p)[1])); // reverses the fused order
        const r = await retrieve("retrieve token passage", {id: "R3", ...DENSE_ONLY, rerankTopN: 5}, {qdrant, embedder: fakeEmbedder(), reranker});
        expect(reranker.rerank.mock.calls[0][1]).toHaveLength(5);
        expect(r.ranked).toHaveLength(12);
        expect(r.ranked.slice(0, 5).map((x) => x.chunkId)).toEqual(r.lists.fused.slice(0, 5).map((x) => x.chunkId).reverse());
        expect(r.ranked.slice(5).map((x) => x.chunkId)).toEqual(r.lists.fused.slice(5).map((x) => x.chunkId));
        expect(r.ranked.slice(5).every((x) => x.source === "rrf" && x.rerankScore === undefined && x.fusedScore === x.score)).toBe(true);
    });

    it("refuses a reranker whose model or dtype differs from the config, and a wrong number of scores", async () => {
        const qdrant = await hybridQdrant();
        const deps = {qdrant, embedder: fakeEmbedder()};
        await expect(retrieve("hypothetical document", {id: "R3", ...DENSE_ONLY}, {...deps, reranker: fakeReranker(undefined, {model: "Other/model"})}))
            .rejects.toThrow(`retrieve: the reranker's model is Other/model, but config R3 expects ${RERANKER_MODEL}.`);
        await expect(retrieve("hypothetical document", {id: "R3", ...DENSE_ONLY}, {...deps, reranker: fakeReranker(undefined, {dtype: "fp32"})}))
            .rejects.toThrow(/reranker's dtype is fp32/);
        const short = {...fakeReranker(), rerank: vi.fn(async () => [1])};
        await expect(retrieve("hypothetical document", {id: "R3", ...DENSE_ONLY}, {...deps, reranker: short})).rejects.toThrow(/returned 1 scores for 4 passages/);
        const nan = {...fakeReranker(), rerank: vi.fn(async (_q, p) => p.map(() => NaN))};
        await expect(retrieve("hypothetical document", {id: "R3", ...DENSE_ONLY}, {...deps, reranker: nan})).rejects.toThrow(/one finite number each/);
    });
});

// ---------------------------------------------------------------------------------------------------------
// R4: multi-query
// ---------------------------------------------------------------------------------------------------------

describe("retrieve/ask: R4 (multi-query + rerank)", () => {
    const Q = "How does Self-RAG decide when to retrieve?";
    // Each query text gets its own dense vector, so each hybrid query returns a different order.
    const vectorFor = (t) => (t === Q ? [1, 0, 0] : t.startsWith("reflection") ? [0.6, 0.8, 0] : [0, 0, 1]);

    it("rewrites once (timed here), embeds all queries in one call, runs one hybrid query each, fuses by RRF, reranks against the ORIGINAL question", async () => {
        const qdrant = await hybridQdrant();
        const embedder = fakeEmbedder(vectorFor);
        const reranker = fakeReranker();
        const rewriter = fakeRewriter(["reflection tokens Retrieve decision", "parametric memory front matter"]);
        const r = await retrieve(Q, {id: "R4", ...TOY}, {qdrant, embedder, reranker, rewriter, now: fakeClock()});

        expect(rewriter.rewriteDetailed).toHaveBeenCalledWith(Q, MULTI_QUERY_N);
        expect(r.queries).toEqual([Q, "reflection tokens Retrieve decision", "parametric memory front matter"]);
        expect(r.rewrite).toEqual({warning: null, dropped: {empty: 0, original: 0, duplicate: 0, extra: 0}, llmCalled: true, model: CHAT_MODEL, promptVersion: REWRITE_PROMPT_VERSION, usage: {promptTokens: 200, outputTokens: 40}});
        expect(embedder.embed).toHaveBeenCalledTimes(1);
        expect(embedder.embed).toHaveBeenCalledWith(r.queries, {caller: "query"});
        expect(r.tokens.embed_query).toBe(7 + 4 + 4); // fake countTokens: words
        expect(qdrant.query).toHaveBeenCalledTimes(3);
        expect(qdrant.query.mock.calls.map(([, body]) => body.prefetch[0].query)).toEqual([[1, 0, 0], [0.6, 0.8, 0], [0, 0, 1]]);
        expect(qdrant.query.mock.calls.every(([c, body]) => c === HYBRID_COLLECTION && body.query.rrf.k === RRF_K)).toBe(true);
        // The front-matter chunk is reached only through the third rewrite.
        expect(r.lists.fused.map((x) => x.chunkId)).toContain(FRONT.chunkId);
        expect(r.lists.fused.every((x) => x.source === "rrf")).toBe(true);
        expect(r.candidates).toBe(4);

        expect(reranker.rerank).toHaveBeenCalledTimes(1);
        expect(reranker.rerank.mock.calls[0][0]).toBe(Q);
        expect(r.ranked[0]).toMatchObject({chunkId: SELF_RAG.chunkId, source: "rerank", rerankScore: 3});
        // Clock: rewrite (2 readings), embed (2), retrieve (2), rerank (2): 10 ms each.
        expect(r.timings_ms).toEqual({embed: 10, retrieve: 10, rerank: 10, rewrite: 10});
    });

    it("a failed rewrite (warning, no rewrites) falls back to the original question alone", async () => {
        const qdrant = await hybridQdrant();
        const embedder = fakeEmbedder(vectorFor);
        const r = await retrieve(Q, {id: "R4", ...TOY}, {qdrant, embedder, reranker: fakeReranker(), rewriter: fakeRewriter([], {warning: "invalid JSON from the model"})});
        expect(r.queries).toEqual([Q]);
        expect(r.rewrite.warning).toBe("invalid JSON from the model");
        expect(qdrant.query).toHaveBeenCalledTimes(1);
        expect(r.ranked[0].chunkId).toBe(SELF_RAG.chunkId);
    });

    it("drops blank, repeated and surplus rewrites even if a rewriter returns them; works with rewrite() only", async () => {
        const qdrant = await hybridQdrant();
        const rewriter = {rewrite: vi.fn(async () => [Q, " ", "a", "a", "b", "c", "d"])};
        const r = await retrieve(Q, {id: "R4", ...TOY}, {qdrant, embedder: fakeEmbedder(), reranker: fakeReranker(), rewriter});
        expect(rewriter.rewrite).toHaveBeenCalledWith(Q, MULTI_QUERY_N);
        expect(r.queries).toEqual([Q, "a", "b", "c"]);
        expect(r.rewrite).toMatchObject({warning: null, dropped: null, llmCalled: true, promptVersion: REWRITE_PROMPT_VERSION});
    });

    it("refuses a rewriter built for another prompt version", async () => {
        await expect(retrieve(Q, "R4", {rewriter: fakeRewriter([], {promptVersion: "rewrite.v0"})}))
            .rejects.toThrow(`retrieve: the rewriter uses prompt rewrite.v0, but config R4 expects ${REWRITE_PROMPT_VERSION}.`);
    });

    it("applies the refusal rule to the rerank score against the ORIGINAL question, not the rewrites", async () => {
        const qdrant = await hybridQdrant();
        const llm = fakeLLM();
        // High scores only when the reranker is (wrongly) given a rewrite as the query.
        const reranker = fakeReranker((query) => (query === Q ? -5 : 4));
        const res = await ask(Q, {id: "R4", ...TOY, rerankMinScore: -1}, {llm, qdrant, embedder: fakeEmbedder(vectorFor), reranker, rewriter: fakeRewriter(["reflection tokens Retrieve decision"])});
        expect(res.trace.retrieval).toMatchObject({refused: true, refused_by: "rerank_min_score", llm_called: false});
        expect(llm.events).toEqual(["health"]);
    });

    it("without a rewriter, ask() rewrites with its own LLM, records rewrite time, then answers", async () => {
        const qdrant = await hybridQdrant();
        const llm = fakeLLM({rewrites: ["reflection tokens Retrieve decision", "parametric memory front matter", "third rewrite"]});
        const res = await ask(Q, {id: "R4", ...TOY}, {llm, qdrant, embedder: fakeEmbedder(vectorFor), reranker: fakeReranker(), now: fakeClock()});
        expect(llm.events).toEqual(["health", "rewrite", "generate"]);
        expect(llm.generate.mock.calls[0][0].messages[0].content).toContain(Q);
        expect(qdrant.query).toHaveBeenCalledTimes(4);
        expect(res.trace.timings_ms.rewrite).toBe(10);
        expect(res.trace.models.rerank).toBe(`${RERANKER_MODEL}:${RERANKER_DTYPE}`);
        expect(res.refused).toBe(false);
    });

    it("multiQueryN 0 makes no rewrite call", async () => {
        const qdrant = await hybridQdrant();
        const llm = fakeLLM();
        const r = await retrieve(Q, {id: "R4", ...TOY, multiQueryN: 0}, {llm, qdrant, embedder: fakeEmbedder(), reranker: fakeReranker()});
        expect(llm.generate).not.toHaveBeenCalled();
        expect(r.queries).toEqual([Q]);
        expect(r.rewrite.llmCalled).toBe(false);
    });
});

// ---------------------------------------------------------------------------------------------------------
// Replay: ask(question, {config, retrieved})
// ---------------------------------------------------------------------------------------------------------

describe("ask with a stored retrieve() result (the contract for B2)", () => {
    const Q = "How does Self-RAG decide when to retrieve?";

    it("R3: makes no embedding, Qdrant, rerank or rewrite call, and answers from the stored list", async () => {
        const qdrant = await hybridQdrant();
        const stored = await retrieve(Q, {id: "R3", ...TOY}, {qdrant, embedder: fakeEmbedder(), reranker: fakeReranker(), now: fakeClock()});
        const fromDisk = JSON.parse(JSON.stringify(stored)); // the eval reads it back from a JSONL file
        const llm = fakeLLM();
        const deps = forbiddenDeps();
        const res = await ask(Q, {config: {id: "R3", ...TOY}, retrieved: fromDisk}, {llm, ...deps});
        expect(llm.events).toEqual(["health", "generate"]);
        expect(res.ranked).toEqual(stored.ranked);
        expect(res.citations[0].chunkId).toBe(SELF_RAG.chunkId);
        expect(res.trace.configHash).toBe(stored.configHash);
        expect(res.trace.timings_ms).toMatchObject(stored.timings_ms);
        expect(res.trace.retrieval).toMatchObject({candidates: stored.candidates, final: 4, refused_by: null});
        expect(res.trace.models.rerank).toBe(`${RERANKER_MODEL}:${RERANKER_DTYPE}`);
    });

    it("also takes the resolved config, and the deps form ask(q, config, {retrieved})", async () => {
        const qdrant = await hybridQdrant();
        const cfg = resolveConfig({id: "R2n", ...TOY});
        const stored = await retrieve(Q, cfg, {qdrant, embedder: fakeEmbedder()});
        const a = await ask(Q, {config: cfg, retrieved: stored}, {llm: fakeLLM(), ...forbiddenDeps()});
        const b = await ask(Q, cfg, {llm: fakeLLM(), ...forbiddenDeps(), retrieved: stored});
        expect(a.ranked).toEqual(stored.ranked);
        expect(b.ranked).toEqual(stored.ranked);
    });

    it("works for the Step 1 configs too (R2: no embedding, no Qdrant, no BM25)", async () => {
        const index = buildBM25Index(CORPUS);
        /** @type {any} */
        const qdrant = {query: vi.fn(async () => ({points: [{id: SELF_RAG.chunkId, score: 0.6, payload: SELF_RAG.payload}]}))};
        const stored = await retrieve(Q, {id: "R2", bm25MinScore: 0}, {qdrant, embedder: fakeEmbedder(), bm25Index: index});
        expect(stored).toMatchObject({refusedBy: null, queries: [Q], rewrite: null, timings_ms: {rerank: 0, rewrite: 0}});
        expect(stored.lists.sparse).toBeNull();
        expect(stored.lists.fused).toBeNull();
        const llm = fakeLLM();
        const res = await ask(Q, {config: {id: "R2", bm25MinScore: 0}, retrieved: stored}, {llm, ...forbiddenDeps()});
        expect(res.ranked).toEqual(stored.ranked);
        expect(llm.generate).toHaveBeenCalledTimes(1);
    });

    it("a stored empty list refuses without the LLM", async () => {
        const stored = await retrieve("What is the?", "R1q", {qdrant: await hybridQdrant()});
        const llm = fakeLLM();
        const res = await ask("What is the?", {config: "R1q", retrieved: stored}, {llm, ...forbiddenDeps()});
        expect(res.trace.retrieval).toMatchObject({refused: true, refused_by: "thresholds", llm_called: false});
        expect(llm.generate).not.toHaveBeenCalled();
    });

    it("refuses a result made with another config (configHash mismatch) before calling the LLM", async () => {
        const qdrant = await hybridQdrant();
        const stored = await retrieve(Q, {id: "R3", ...TOY}, {qdrant, embedder: fakeEmbedder(), reranker: fakeReranker()});
        const llm = fakeLLM();
        const expected = configHash(resolveConfig({id: "R3", ...TOY, rerankMinScore: 0}));
        await expect(ask(Q, {config: {id: "R3", ...TOY, rerankMinScore: 0}, retrieved: stored}, {llm, ...forbiddenDeps()}))
            .rejects.toThrow(`ask: the retrieved result has configHash ${stored.configHash}, but config R3 resolves to ${expected}. Re-run retrieval for this config.`);
        await expect(ask(Q, {config: "R2n", retrieved: stored}, {llm, ...forbiddenDeps()})).rejects.toThrow(/configHash/);
        expect(llm.generate).not.toHaveBeenCalled();
    });

    it("recomputes the refusal from the stored list and config instead of trusting a stored refusedBy", async () => {
        const qdrant = await hybridQdrant();
        const stored = await retrieve(Q, {id: "R3", ...TOY}, {qdrant, embedder: fakeEmbedder(), reranker: fakeReranker()});
        const llm = fakeLLM();
        const res = await ask(Q, {config: {id: "R3", ...TOY}, retrieved: {...stored, refusedBy: "rerank_min_score"}}, {llm, ...forbiddenDeps()});
        expect(llm.generate).toHaveBeenCalledTimes(1);
        expect(res.trace.retrieval.refused_by).toBeNull();
    });

    it("an explicit `retrieved` that is null/undefined (a missing record) fails instead of retrieving live", async () => {
        for (const config of ["R0", "R3"]) {
            const llm = fakeLLM();
            const deps = forbiddenDeps();
            await expect(ask(Q, {config, retrieved: null}, {llm, ...deps})).rejects.toThrow(/`retrieved` must be a retrieve\(\) result/);
            await expect(ask(Q, {config, retrieved: undefined}, {llm, ...deps})).rejects.toThrow(/`retrieved` must be a retrieve\(\) result/);
            await expect(ask(Q, config, {llm, ...deps, retrieved: undefined})).rejects.toThrow(/`retrieved` must be a retrieve\(\) result/);
            expect(deps.embedder.embed).not.toHaveBeenCalled();
            expect(deps.qdrant.query).not.toHaveBeenCalled();
            expect(llm.generate).not.toHaveBeenCalled();
        }
    });

    it("refuses something that is not a retrieve() result", async () => {
        await expect(ask(Q, {config: "R3", retrieved: /** @type {any} */ ({configHash: "x"})}, {llm: fakeLLM()}))
            .rejects.toThrow("ask: `retrieved` must be a retrieve() result with a `ranked` array.");
    });

    it("still checks Ollama first", async () => {
        const llm = {...fakeLLM(), health: vi.fn(async () => { throw new Error("Ollama not reachable at http://127.0.0.1:11434"); })};
        await expect(ask(Q, {config: "R3", retrieved: {configHash: "x", ranked: []}}, {llm})).rejects.toThrow(/^Ollama not reachable/);
        expect(llm.generate).not.toHaveBeenCalled();
    });
});

describe("ask: an empty context never reaches the LLM (Step 1 behaviour kept)", () => {
    it("finalTopK 0 refuses without the LLM for R0, R2n and R3, even with ranked results", async () => {
        const Q = "How does Self-RAG decide when to retrieve?";
        const r0qdrant = /** @type {any} */ ({query: vi.fn(async () => ({points: [{id: SELF_RAG.chunkId, score: 0.6, payload: SELF_RAG.payload}]}))});
        const cases = [
            [{id: "R0", finalTopK: 0}, {qdrant: r0qdrant}],
            [{id: "R2n", ...TOY, finalTopK: 0}, {qdrant: await hybridQdrant()}],
            [{id: "R3", ...TOY, finalTopK: 0, rerankTopN: 5}, {qdrant: await hybridQdrant(), reranker: fakeReranker()}],
        ];
        for (const [config, deps] of cases) {
            const llm = fakeLLM();
            const res = await ask(Q, /** @type {any} */ (config), {llm, embedder: fakeEmbedder(), ...deps});
            expect(res.ranked.length).toBeGreaterThan(0);
            expect(res).toMatchObject({answer: REFUSAL_SENTENCE, refused: true});
            expect(res.trace.retrieval).toMatchObject({final: 0, llm_called: false, refused_by: "thresholds"});
            expect(llm.generate).not.toHaveBeenCalled();
        }
    });
});

// ---------------------------------------------------------------------------------------------------------
// Local smoke test: the real reranker (from .cache/models, no network) behind a fake Qdrant
// ---------------------------------------------------------------------------------------------------------

describe.skipIf(!process.env.RUN_INTEGRATION)("R3 with the real reranker and a fake Qdrant (RUN_INTEGRATION=1)", () => {
    it("moves the relevant chunk from last place in the fused list to the top; unrelated chunks score far below (logits)", async () => {
        const {getReranker, RERANK_SCORE_SCALE} = await import("../src/providers/rerank/index.js");
        expect(RERANK_SCORE_SCALE).toBe("logit");
        const SOURDOUGH = paperChunk("0000.00000v1", "Baking at Home", "2 Starters", 1,
            "A sourdough starter is fed with flour and water every day and kept at room temperature until it doubles.");
        // Only the dense prefetch counts (no toy BM25 score reaches 1000), and its vectors put Self-RAG last.
        const dense = {[SOURDOUGH.chunkId]: [1, 0, 0], [HYDE.chunkId]: [0.95, 0.3, 0], [DPR.chunkId]: [0.8, 0.6, 0], [SELF_RAG.chunkId]: [0.5, 0.86, 0]};
        const qdrant = await hybridQdrant([SOURDOUGH, HYDE, DPR, SELF_RAG], dense);
        const reranker = getReranker();
        const q = "How does Self-RAG decide when to retrieve passages?";
        /** @type {any} */
        const cfg = {id: "R3", denseScoreThreshold: null, bm25MinScore: 1000};
        const r = await retrieve(q, cfg, {qdrant, embedder: fakeEmbedder(), reranker});

        expect(qdrant.query).toHaveBeenCalledTimes(1);
        expect(r.lists.fused.map((x) => x.chunkId)).toEqual([SOURDOUGH.chunkId, HYDE.chunkId, DPR.chunkId, SELF_RAG.chunkId]);
        expect(r.ranked[0].chunkId).toBe(SELF_RAG.chunkId);
        const scores = r.ranked.map((x) => x.rerankScore);
        expect(scores).toEqual([...scores].sort((a, b) => b - a));
        const byId = Object.fromEntries(r.ranked.map((x) => [x.chunkId, x.rerankScore]));
        expect(byId[SELF_RAG.chunkId]).toBeGreaterThan(0);
        expect(byId[SOURDOUGH.chunkId]).toBeLessThan(-3);
        expect(r.timings_ms.rerank).toBeGreaterThan(0);

        // The stored result replays through ask() with no second Qdrant or rerank call.
        const llm = fakeLLM();
        const res = await ask(q, {config: cfg, retrieved: JSON.parse(JSON.stringify(r))}, {llm, ...forbiddenDeps()});
        expect(res.citations[0].chunkId).toBe(SELF_RAG.chunkId);
        expect(res.trace.models.rerank).toBe(reranker.id);
        expect(qdrant.query).toHaveBeenCalledTimes(1);
        console.log(`real reranker: ${r.ranked.map((x) => `${x.payload.title.slice(0, 20)}=${x.rerankScore.toFixed(2)}`).join(", ")}; rerank ${r.timings_ms.rerank} ms`);
    }, 120_000);
});
