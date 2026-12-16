import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterAll, describe, expect, it, vi} from "vitest";
import {
    API_BODY_LIMIT_BYTES,
    API_QUESTION_MAX_CHARS,
    CHAT_MODEL,
    EMBEDDING_MODEL,
    HYBRID_COLLECTION,
    REFUSAL_SENTENCE,
    RERANKER_DTYPE,
    RERANKER_MODEL,
    RETRIEVAL_CONFIG,
} from "../src/config.js";
import {RETRIEVAL_CONFIGS, configHash, resolveConfig} from "../src/pipeline.js";
import {chunkIdFor, paperSearchText} from "../src/prepareChunks.js";
import {LLM_INVALID_JSON, LLM_TIMEOUT} from "../src/providers/llm/index.js";
import {RERANKER_LOAD_FAILED, RERANKER_MODEL_MISSING, createReranker} from "../src/providers/rerank/index.js";
import {encodeDocuments} from "../src/retrieval/sparseEncoder.js";
import {toPoints} from "../src/store/qdrantStore.js";
import {buildApp, createAskQueue, toAskResponse} from "../src/server/app.js";
import {
    API_ERROR_STATUS,
    ApiFailure,
    PROVIDER_TAG,
    SAFE_MESSAGES,
    apiErrorBody,
    classifyError,
    errorForLog,
    providerOf,
    redactSecrets,
    tagError,
    toApiError,
    withProviderErrors,
} from "../src/server/errors.js";
import {createFakeQdrant} from "./helpers/fakeQdrant.js";

// A1 (docs/STEP3_PLAN.md): the HTTP API. Offline: app.inject() only (the server never listens), with fakes for
// Ollama, Qdrant (test/helpers/fakeQdrant.js plus a `retrieve` method), the embedder and the reranker. The
// success and provider-failure paths run the real pipeline ask() on those fakes; validation, queue and logging
// tests inject a fake ask().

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
const CORPUS = [SELF_RAG, HYDE, DPR];
const DENSE = {[SELF_RAG.chunkId]: [0.6, 0.8, 0], [HYDE.chunkId]: [1, 0.05, 0], [DPR.chunkId]: [0.9, 0.4, 0]};
const QUESTION = "When does Self-RAG retrieve passages with a Retrieve token?";

/** Key-like strings: none may appear in a response or a log line. */
const SECRETS = ["sk-proj-abcdefghijklmnopqrstuvwx", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2lnbmF0dXJl", "api_key=supersecretvalue123", "https://admin:hunter2pass@cluster.example.io:6333"];
const SECRET_FRAGMENTS = ["abcdefghijklmnopqrstuvwx", "eyJhbGciOiJIUzI1NiJ9", "supersecretvalue123", "hunter2pass"];
/** A generic key-like pattern (sk-…, eyJ…, api_key=<value>) that redaction must leave no trace of. */
const KEY_LIKE_RE = /sk-(?!\[REDACTED\])[A-Za-z0-9_-]{6,}|eyJ[A-Za-z0-9_-]{4,}|api[_-]?key\s*[=:]\s*(?!\[REDACTED\])[^\s"&]+/i;

/** A fake Qdrant client with the hybrid collection filled, plus `retrieve` (not in the shared fake). @returns {Promise<any>} */
async function hybridQdrant(chunks = CORPUS) {
    const qdrant = /** @type {any} */ (createFakeQdrant());
    await qdrant.createCollection(HYBRID_COLLECTION, {vectors: {dense: {size: 3, distance: "Cosine"}}, sparse_vectors: {sparse: {modifier: "idf"}}});
    const {vectors} = encodeDocuments(chunks);
    await qdrant.upsert(HYBRID_COLLECTION, {points: toPoints(chunks, chunks.map((c) => DENSE[c.chunkId] ?? [0, 1, 0]), vectors)});
    qdrant.calls.length = 0;
    // Like the real client's retrieve(): the points that exist, in request order; 404 for a missing collection.
    qdrant.retrieve = vi.fn(async (name, {ids, with_payload: withPayload}) => {
        qdrant.calls.push(["retrieve", name, ids]);
        const c = qdrant.collections.get(name);
        if (!c) throw Object.assign(new Error("Not Found"), {name: "ApiError", status: 404, data: {status: {error: `Not found: Collection \`${name}\` doesn't exist!`}}});
        return ids.map((id) => c.points.get(id)).filter(Boolean).map((p) => ({id: p.id, payload: withPayload ? structuredClone(p.payload) : undefined}));
    });
    vi.spyOn(qdrant, "query");
    vi.spyOn(qdrant, "collectionExists");
    return qdrant;
}

/** @returns {any} */
function fakeEmbedder() {
    return {
        id: "openai", model: EMBEDDING_MODEL, dim: 3, maxInputTokens: 8192,
        embed: vi.fn(async (texts) => texts.map(() => [1, 0, 0])),
        countTokens: vi.fn((text) => text.split(/\s+/).length),
        estimateCost: () => ({tokens: 0, usd: 0}),
        uncached: () => [],
    };
}

/**
 * Fake reranker: by default "Retrieve token" passages score 3, the rest -2 (above / below RERANK_MIN_SCORE -1.45).
 * @param {(query: string, passage: string) => number} [scoreFor]
 * @returns {any}
 */
function fakeReranker(scoreFor = (_q, p) => (p.includes("Retrieve token") ? 3 : -2)) {
    return {
        id: `${RERANKER_MODEL}:${RERANKER_DTYPE}`, model: RERANKER_MODEL, dtype: RERANKER_DTYPE,
        warmup: vi.fn(async () => {}),
        rerank: vi.fn(async (query, passages) => passages.map((p) => scoreFor(query, p))),
    };
}

/** @returns {any} */
function fakeLLM({answer = {answer: "Self-RAG decides with a Retrieve token [1].", citations: [1]}} = {}) {
    return {
        id: "ollama",
        model: CHAT_MODEL,
        health: vi.fn(async () => {}),
        generate: vi.fn(async () => ({
            text: JSON.stringify(answer),
            model: CHAT_MODEL,
            usage: {promptTokens: 812, outputTokens: 31},
            timings: {totalMs: 2500, loadMs: 100, prefillMs: 900, genMs: 1500},
        })),
    };
}

/** A pino destination that keeps every line. */
function logCapture() {
    /** @type {string[]} */
    const lines = [];
    return {
        lines,
        stream: {write: (/** @type {string} */ line) => { lines.push(line); }},
        /** @returns {any[]} */
        records: () => lines.map((l) => JSON.parse(l)),
    };
}

/** A static root with a page, so tests never depend on public/ (A2 builds it in parallel). */
const PUBLIC_TMP = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-api-test-"));
fs.writeFileSync(path.join(PUBLIC_TMP, "index.html"), "<!doctype html><title>PaperTrail test page</title>");
afterAll(() => fs.rmSync(PUBLIC_TMP, {recursive: true, force: true}));

/**
 * The app on fakes running the real ask(); `overrides` replace any dep.
 * @param {Record<string, any>} [overrides]
 */
async function realAskApp(overrides = {}) {
    const log = logCapture();
    const deps = {
        llm: fakeLLM(),
        qdrant: await hybridQdrant(),
        embedder: fakeEmbedder(),
        reranker: fakeReranker(),
        defaultConfig: "R3",
        logger: {stream: log.stream, level: "info"},
        missingModelFiles: () => [],
        publicDir: PUBLIC_TMP,
        ...overrides,
    };
    return {app: buildApp(/** @type {any} */ (deps)), deps, log};
}

/** A trace and result like ask()'s, for injected fake asks. @returns {any} */
function fakeResult({config = "R3", traceId = "00000000-0000-4000-8000-000000000001", refused = false} = {}) {
    return {
        answer: refused ? REFUSAL_SENTENCE : "An answer [1].",
        citations: refused ? [] : [{n: 1, chunkId: SELF_RAG.chunkId, paperId: "2310.11511v1", title: "Self-RAG", section: "3", pageStart: 4, pageEnd: 4, score: 3, absUrl: "https://arxiv.org/abs/2310.11511"}],
        refused,
        ranked: [],
        trace: {
            traceId, config, configHash: "abcdef123456",
            timings_ms: {embed: 1, retrieve: 2, rerank: 3, rewrite: 0, llm_prefill: 4, llm_gen: 5, total: 20},
            tokens: {prompt: 100, output: 10, embed_query: 7},
            retrieval: {candidates: 9, final: 5, top_scores: [3], refused, llm_called: !refused, invalid_citations: 0, refused_by: refused ? "rerank_min_score" : null},
            models: {chat: CHAT_MODEL, embed: EMBEDDING_MODEL, rerank: `${RERANKER_MODEL}:${RERANKER_DTYPE}`},
        },
    };
}

/**
 * The app with an injected ask (default: resolves fakeResult for the config it gets).
 * @param {Record<string, any>} [overrides]
 */
function fakeAskApp(overrides = {}) {
    const log = logCapture();
    const ask = overrides.ask ?? vi.fn(async (_q, config) => fakeResult({config}));
    const app = buildApp(/** @type {any} */ ({
        llm: fakeLLM(),
        qdrant: {},
        reranker: fakeReranker(),
        defaultConfig: "R3",
        logger: {stream: log.stream, level: "info"},
        missingModelFiles: () => [],
        publicDir: PUBLIC_TMP,
        ...overrides,
        ask,
    }));
    return {app, ask, log};
}

/** @param {any} app @param {unknown} payload @param {Record<string, string>} [headers] */
function postAsk(app, payload, headers) {
    return app.inject({method: "POST", url: "/api/ask", payload: /** @type {any} */ (payload), headers});
}

/** @param {any} res @param {string} code @param {number} status */
function expectApiError(res, code, status) {
    expect(res.statusCode).toBe(status);
    const body = res.json();
    expect(Object.keys(body)).toEqual(["error"]);
    expect(Object.keys(body.error).sort()).toEqual(["code", "message"]);
    expect(body.error.code).toBe(code);
    expect(typeof body.error.message).toBe("string");
    expect(body.error.message.length).toBeGreaterThan(0);
    expect(body.error.message).not.toMatch(/\n\s+at /); // no stack trace
    return body.error;
}

const UUID_V_ANY = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const ASK_RESPONSE_KEYS = ["answer", "citations", "config", "configHash", "refused", "refusedBy", "timings", "traceId", "usage"];
const TIMING_KEYS = ["embed_ms", "llm_ms", "rerank_ms", "retrieve_ms", "rewrite_ms", "total_ms"];
const CITATION_KEYS = ["absUrl", "chunkId", "n", "pageEnd", "pageStart", "paperId", "score", "section", "title"];
const TRACE_TIMING_KEYS = ["embed", "llm_gen", "llm_prefill", "rerank", "retrieve", "rewrite", "total"];

// ---------------------------------------------------------------------------------------------------------
// POST /api/ask
// ---------------------------------------------------------------------------------------------------------

describe("POST /api/ask: success (real ask() on fakes)", () => {
    it("answers with citations, timings and usage in the AskResponse shape", async () => {
        const {app, deps} = await realAskApp();
        const res = await postAsk(app, {question: QUESTION});
        expect(res.statusCode).toBe(200);
        expect(res.headers["content-type"]).toMatch(/^application\/json/);
        const body = res.json();
        expect(Object.keys(body).sort()).toEqual(ASK_RESPONSE_KEYS);
        expect(body.answer).toBe("Self-RAG decides with a Retrieve token [1].");
        expect(body.refused).toBe(false);
        expect(body.refusedBy).toBeNull();
        expect(body.config).toBe("R3");
        expect(body.configHash).toBe(configHash(resolveConfig("R3")));
        expect(body.traceId).toMatch(UUID_V_ANY);

        expect(body.citations).toHaveLength(1);
        expect(Object.keys(body.citations[0]).sort()).toEqual(CITATION_KEYS);
        expect(body.citations[0]).toMatchObject({n: 1, chunkId: SELF_RAG.chunkId, paperId: "2310.11511v1", title: "Self-RAG", pageStart: 4, pageEnd: 4, absUrl: "https://arxiv.org/abs/2310.11511"});
        expect(body.citations[0].score).toBe(3); // R3: the rerank score
        expect(res.body).not.toContain(SELF_RAG.payload.text); // no chunk text in the response

        expect(Object.keys(body.timings).sort()).toEqual(TIMING_KEYS);
        for (const key of TIMING_KEYS) expect(Number.isFinite(body.timings[key])).toBe(true);
        expect(body.timings.llm_ms).toBe(2400); // llm_prefill 900 + llm_gen 1500
        expect(body.usage).toEqual({prompt_tokens: 812, output_tokens: 31});

        expect(deps.llm.health).toHaveBeenCalledTimes(1);
        expect(deps.llm.generate).toHaveBeenCalledTimes(1);
        expect(deps.reranker.rerank).toHaveBeenCalledTimes(1);
        expect(deps.qdrant.query.mock.calls[0][0]).toBe(HYBRID_COLLECTION);
        await app.close();
    });

    it("trims the question and passes the config through to ask()", async () => {
        const {app, ask} = fakeAskApp();
        const res = await postAsk(app, {question: "  What is HyDE?  \n", config: "R0"});
        expect(res.statusCode).toBe(200);
        expect(ask).toHaveBeenCalledTimes(1);
        expect(ask.mock.calls[0][0]).toBe("What is HyDE?");
        expect(ask.mock.calls[0][1]).toBe("R0");
        expect(res.json().config).toBe("R0");
        await app.close();
    });

    it("uses the default config when none is given, and every config id is accepted", async () => {
        const {app, ask} = fakeAskApp();
        expect((await postAsk(app, {question: "q?"})).statusCode).toBe(200);
        expect(ask.mock.calls[0][1]).toBe("R3");
        for (const id of Object.keys(RETRIEVAL_CONFIGS)) {
            expect((await postAsk(app, {question: "q?", config: id})).statusCode).toBe(200);
        }
        expect(ask.mock.calls.slice(1).map((c) => c[1])).toEqual(Object.keys(RETRIEVAL_CONFIGS));
        await app.close();
    });

    it("refuses without the LLM when the top rerank score is below RERANK_MIN_SCORE", async () => {
        const {app, deps} = await realAskApp({reranker: fakeReranker(() => -5)});
        const res = await postAsk(app, {question: QUESTION});
        expect(res.statusCode).toBe(200);
        const body = res.json();
        expect(body).toMatchObject({answer: REFUSAL_SENTENCE, citations: [], refused: true, refusedBy: "rerank_min_score"});
        expect(body.usage).toEqual({prompt_tokens: 0, output_tokens: 0});
        expect(body.timings.llm_ms).toBe(0);
        expect(deps.llm.generate).not.toHaveBeenCalled();
        await app.close();
    });

    it("reports a refusal by the answer model as refusedBy \"llm\"", async () => {
        const {app} = await realAskApp({llm: fakeLLM({answer: {answer: REFUSAL_SENTENCE, citations: []}})});
        const body = (await postAsk(app, {question: QUESTION})).json();
        expect(body).toMatchObject({answer: REFUSAL_SENTENCE, refused: true, refusedBy: "llm", citations: []});
        await app.close();
    });

    it("toAskResponse keeps only the Citation fields, whatever ask() returned", () => {
        const result = fakeResult();
        result.citations[0].text = "chunk text must not leak";
        result.citations[0].payload = {text: "nor this"};
        const out = toAskResponse(result);
        expect(Object.keys(out.citations[0]).sort()).toEqual(CITATION_KEYS);
        expect(JSON.stringify(out)).not.toContain("leak");
        expect(out.timings).toEqual({embed_ms: 1, retrieve_ms: 2, rerank_ms: 3, rewrite_ms: 0, llm_ms: 9, total_ms: 20});
        expect(out.usage).toEqual({prompt_tokens: 100, output_tokens: 10});
    });
});

describe("POST /api/ask: 400 BAD_REQUEST and 413", () => {
    const cases = [
        ["a missing question", {}],
        ["an empty question", {question: ""}],
        ["a whitespace-only question", {question: "  \n\t  "}],
        [`a ${API_QUESTION_MAX_CHARS + 1}-char question`, {question: "x".repeat(API_QUESTION_MAX_CHARS + 1)}],
        ["a 5,000-char question (A3.5)", {question: "y".repeat(5000)}],
        ["a number question", {question: 42}],
        ["a null question", {question: null}],
        ["an array question", {question: ["What is HyDE?"]}],
        ["an object question", {question: {text: "What is HyDE?"}}],
        ["an extra field", {question: "What is HyDE?", extra: true}],
        ["a misspelled field", {questoin: "What is HyDE?"}],
        ["an unknown config", {question: "What is HyDE?", config: "R9"}],
        ["an empty config", {question: "What is HyDE?", config: ""}],
        ["a config that is not a string", {question: "What is HyDE?", config: 3}],
        ["a null config", {question: "What is HyDE?", config: null}],
        ["a JSON array body", [{question: "What is HyDE?"}]],
        ["a JSON string body", "What is HyDE?"],
    ];
    for (const [name, payload] of cases) {
        it(`rejects ${name}`, async () => {
            const {app, ask} = fakeAskApp();
            const res = await app.inject({method: "POST", url: "/api/ask", headers: {"content-type": "application/json"}, payload: JSON.stringify(payload)});
            expectApiError(res, "BAD_REQUEST", 400);
            expect(ask).not.toHaveBeenCalled();
            await app.close();
        });
    }

    it("accepts exactly API_QUESTION_MAX_CHARS characters, counted after trimming", async () => {
        const {app, ask} = fakeAskApp();
        expect((await postAsk(app, {question: "z".repeat(API_QUESTION_MAX_CHARS)})).statusCode).toBe(200);
        expect((await postAsk(app, {question: `   ${"z".repeat(API_QUESTION_MAX_CHARS)}   `})).statusCode).toBe(200);
        expect(ask).toHaveBeenCalledTimes(2);
        await app.close();
    });

    it("says what is wrong, and lists the valid configs for an unknown one", async () => {
        const {app} = fakeAskApp();
        expect(expectApiError(await postAsk(app, {}), "BAD_REQUEST", 400).message).toBe('The field "question" is required.');
        expect(expectApiError(await postAsk(app, {question: "   "}), "BAD_REQUEST", 400).message).toBe("The question is empty.");
        expect(expectApiError(await postAsk(app, {question: "x".repeat(1001)}), "BAD_REQUEST", 400).message).toBe("The question is longer than 1000 characters.");
        expect(expectApiError(await postAsk(app, {question: 1}), "BAD_REQUEST", 400).message).toBe('The field "question" must be a string.');
        expect(expectApiError(await postAsk(app, {question: "q", x: 1}), "BAD_REQUEST", 400).message).toBe("The request body has a field the API does not accept.");
        const unknown = expectApiError(await postAsk(app, {question: "q", config: "R9"}), "BAD_REQUEST", 400).message;
        for (const id of Object.keys(RETRIEVAL_CONFIGS)) expect(unknown).toContain(id);
        await app.close();
    });

    it("never echoes request values in a 400 message", async () => {
        const {app} = fakeAskApp();
        for (const payload of [{question: "q", config: SECRETS[0]}, {question: "q", [SECRETS[0]]: 1}, {question: SECRETS[1].repeat(30)}]) {
            const res = await postAsk(app, payload);
            expect(res.statusCode).toBe(400);
            for (const fragment of SECRET_FRAGMENTS) expect(res.body).not.toContain(fragment);
        }
        await app.close();
    });

    it("rejects invalid JSON, an empty JSON body, a missing body and a non-JSON content type with 400", async () => {
        const {app, ask} = fakeAskApp();
        const json = {"content-type": "application/json"};
        expect(expectApiError(await app.inject({method: "POST", url: "/api/ask", headers: json, payload: "{\"question\": "}), "BAD_REQUEST", 400).message).toBe("The request body is not valid JSON.");
        expectApiError(await app.inject({method: "POST", url: "/api/ask", headers: json, payload: ""}), "BAD_REQUEST", 400);
        expectApiError(await app.inject({method: "POST", url: "/api/ask"}), "BAD_REQUEST", 400);
        expectApiError(await app.inject({method: "POST", url: "/api/ask", headers: {"content-type": "text/plain"}, payload: "What is HyDE?"}), "BAD_REQUEST", 400);
        // Fastify answers 415 for an unknown media type; the contract maps it to 400.
        const xml = await app.inject({method: "POST", url: "/api/ask", headers: {"content-type": "application/xml"}, payload: "<q>HyDE</q>"});
        expect(expectApiError(xml, "BAD_REQUEST", 400).message).toMatch(/JSON/);
        // Prototype poisoning is refused by Fastify's JSON parser.
        expectApiError(await app.inject({method: "POST", url: "/api/ask", headers: json, payload: '{"question": "q", "__proto__": {"x": 1}}'}), "BAD_REQUEST", 400);
        expect(ask).not.toHaveBeenCalled();
        await app.close();
    });

    it("rejects a 20 KB body with 413 PAYLOAD_TOO_LARGE", async () => {
        const {app, ask} = fakeAskApp();
        const payload = JSON.stringify({question: "q".repeat(20 * 1024)});
        expect(Buffer.byteLength(payload)).toBeGreaterThan(API_BODY_LIMIT_BYTES);
        const res = await app.inject({method: "POST", url: "/api/ask", headers: {"content-type": "application/json"}, payload});
        const error = expectApiError(res, "PAYLOAD_TOO_LARGE", 413);
        expect(error.message).toContain(String(API_BODY_LIMIT_BYTES));
        expect(ask).not.toHaveBeenCalled();
        await app.close();
    });
});

describe("POST /api/ask: provider failures (real ask() on fakes)", () => {
    const fetchFailed = () => Object.assign(new TypeError("fetch failed"), {cause: Object.assign(new Error("connect ECONNREFUSED 127.0.0.1:6333"), {code: "ECONNREFUSED"})});

    it("Ollama down → 503 OLLAMA_UNAVAILABLE, before any retrieval", async () => {
        const llm = fakeLLM();
        llm.health = vi.fn(async () => { throw new Error("Ollama not reachable at http://127.0.0.1:11434", {cause: fetchFailed()}); });
        const {app, deps} = await realAskApp({llm});
        const error = expectApiError(await postAsk(app, {question: QUESTION}), "OLLAMA_UNAVAILABLE", 503);
        expect(error.message).toBe(SAFE_MESSAGES.OLLAMA_UNAVAILABLE);
        expect(deps.embedder.embed).not.toHaveBeenCalled();
        expect(deps.qdrant.query).not.toHaveBeenCalled();
        await app.close();
    });

    it("model not pulled → 503 OLLAMA_UNAVAILABLE", async () => {
        const llm = fakeLLM();
        llm.health = vi.fn(async () => { throw new Error(`Model ${CHAT_MODEL} is not pulled on the Ollama server at http://127.0.0.1:11434. Run: ollama pull ${CHAT_MODEL}`); });
        const {app} = await realAskApp({llm});
        expectApiError(await postAsk(app, {question: QUESTION}), "OLLAMA_UNAVAILABLE", 503);
        await app.close();
    });

    it("an LLM timeout → 503 OLLAMA_UNAVAILABLE; invalid JSON after retries → 500 INTERNAL", async () => {
        const timeoutLLM = fakeLLM();
        timeoutLLM.generate = vi.fn(async () => { throw Object.assign(new Error("Ollama call timed out after 120000 ms"), {code: LLM_TIMEOUT}); });
        const a = await realAskApp({llm: timeoutLLM});
        expectApiError(await postAsk(a.app, {question: QUESTION}), "OLLAMA_UNAVAILABLE", 503);
        await a.app.close();

        const jsonLLM = fakeLLM();
        jsonLLM.generate = vi.fn(async () => { throw Object.assign(new Error("model output is not valid JSON"), {code: LLM_INVALID_JSON}); });
        const b = await realAskApp({llm: jsonLLM});
        expect(expectApiError(await postAsk(b.app, {question: QUESTION}), "INTERNAL", 500).message).toBe(SAFE_MESSAGES.INTERNAL);
        await b.app.close();
    });

    it("Qdrant unreachable → 503 QDRANT_UNAVAILABLE", async () => {
        const qdrant = await hybridQdrant();
        qdrant.query.mockImplementation(async () => { throw fetchFailed(); });
        const {app} = await realAskApp({qdrant});
        expectApiError(await postAsk(app, {question: QUESTION}), "QDRANT_UNAVAILABLE", 503);
        await app.close();
    });

    it("the collection missing in Qdrant → 503 QDRANT_UNAVAILABLE", async () => {
        const {app} = await realAskApp({qdrant: createFakeQdrant()}); // no collection at all
        expectApiError(await postAsk(app, {question: QUESTION}), "QDRANT_UNAVAILABLE", 503);
        await app.close();
    });

    it("a Qdrant client that cannot be created (missing env) → 503 QDRANT_UNAVAILABLE", async () => {
        const qdrant = withProviderErrors(() => { throw new Error("Missing QDRANT_URL in .env (needed for Qdrant)."); }, "qdrant");
        const {app} = await realAskApp({qdrant});
        expectApiError(await postAsk(app, {question: QUESTION}), "QDRANT_UNAVAILABLE", 503);
        await app.close();
    });

    it("the reranker model missing or failing to load → 503 RERANKER_UNAVAILABLE", async () => {
        // The real provider's wrapping, with a loader that reports missing files (no model, no network).
        const missing = createReranker({loader: async () => { throw Object.assign(new Error("model files not found"), {code: RERANKER_MODEL_MISSING}); }});
        const a = await realAskApp({reranker: missing});
        const error = expectApiError(await postAsk(a.app, {question: QUESTION}), "RERANKER_UNAVAILABLE", 503);
        expect(error.message).toBe(SAFE_MESSAGES.RERANKER_UNAVAILABLE);
        expect(a.deps.llm.generate).not.toHaveBeenCalled();
        await a.app.close();

        const broken = fakeReranker();
        broken.warmup = vi.fn(async () => { throw Object.assign(new Error("Reranker could not be loaded"), {code: RERANKER_LOAD_FAILED}); });
        const b = await realAskApp({reranker: broken});
        expectApiError(await postAsk(b.app, {question: QUESTION}), "RERANKER_UNAVAILABLE", 503);
        await b.app.close();

        const crashing = fakeReranker();
        crashing.rerank = vi.fn(async () => { throw new Error("onnxruntime: out of memory"); });
        const c = await realAskApp({reranker: crashing});
        expectApiError(await postAsk(c.app, {question: QUESTION}), "RERANKER_UNAVAILABLE", 503);
        await c.app.close();
    });

    it("an embedding failure → 500 INTERNAL (no code of its own in the contract)", async () => {
        const embedder = fakeEmbedder();
        embedder.embed = vi.fn(async () => { throw new Error(`401 Incorrect API key provided: ${SECRETS[0]}`); });
        const {app, log} = await realAskApp({embedder});
        const res = await postAsk(app, {question: QUESTION});
        expect(expectApiError(res, "INTERNAL", 500).message).toBe(SAFE_MESSAGES.INTERNAL);
        for (const fragment of SECRET_FRAGMENTS) expect(res.body).not.toContain(fragment);
        const failed = log.records().filter((r) => r.msg === "request failed");
        expect(failed).toHaveLength(1);
        expect(failed[0]).toMatchObject({level: 50, code: "INTERNAL", route: "/api/ask"});
        expect(failed[0].err.message).toContain("sk-[REDACTED]");
        await app.close();
    });
});

describe("POST /api/ask: one question at a time", () => {
    /** @returns {{ promise: Promise<any>, resolve: (v?: any) => void, reject: (e: unknown) => void }} */
    function deferred() {
        let resolve, reject;
        const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
        return {promise, resolve, reject};
    }

    it("runs two concurrent asks one after the other", async () => {
        const events = [];
        const gates = [deferred(), deferred()];
        let calls = 0;
        const ask = vi.fn(async (q, config) => {
            const i = calls++;
            events.push(`start ${q}`);
            await gates[i].promise;
            events.push(`end ${q}`);
            return fakeResult({config});
        });
        const {app} = fakeAskApp({ask});
        const first = postAsk(app, {question: "first"});
        const second = postAsk(app, {question: "second"});
        await vi.waitFor(() => expect(events).toEqual(["start first"]));
        await new Promise((r) => setTimeout(r, 20));
        expect(events).toEqual(["start first"]); // the second waits while the first runs
        gates[0].resolve();
        await vi.waitFor(() => expect(events).toEqual(["start first", "end first", "start second"]));
        gates[1].resolve();
        const [a, b] = await Promise.all([first, second]);
        expect([a.statusCode, b.statusCode]).toEqual([200, 200]);
        expect(events).toEqual(["start first", "end first", "start second", "end second"]);
        await app.close();
    });

    it("a failed ask does not block the next one", async () => {
        let calls = 0;
        const ask = vi.fn(async (_q, config) => {
            if (calls++ === 0) throw new Error("boom");
            return fakeResult({config});
        });
        const {app} = fakeAskApp({ask});
        const [a, b] = await Promise.all([postAsk(app, {question: "one"}), postAsk(app, {question: "two"})]);
        expectApiError(a, "INTERNAL", 500);
        expect(b.statusCode).toBe(200);
        await app.close();
    });

    it("a request that waits longer than the queue timeout gets 503 BUSY and is never run", async () => {
        const gate = deferred();
        const ask = vi.fn(async (q, config) => {
            if (q === "slow") await gate.promise;
            return fakeResult({config});
        });
        const {app} = fakeAskApp({ask, queueTimeoutMs: 30});
        const slow = postAsk(app, {question: "slow"});
        await vi.waitFor(() => expect(ask).toHaveBeenCalledTimes(1));
        const busy = await postAsk(app, {question: "waiting"});
        expect(expectApiError(busy, "BUSY", 503).message).toMatch(/another question/);
        gate.resolve();
        expect((await slow).statusCode).toBe(200);
        await new Promise((r) => setTimeout(r, 20));
        expect(ask).toHaveBeenCalledTimes(1); // the timed-out request never ran
        expect((await postAsk(app, {question: "later"})).statusCode).toBe(200); // the queue still works
        await app.close();
    });

    it("skips a queued ask whose client disconnected while it waited", async () => {
        const gate = deferred();
        const ask = vi.fn(async (q, config) => {
            if (q === "slow") await gate.promise;
            return fakeResult({config});
        });
        const {app, log} = fakeAskApp({ask});
        // Simulate the client closing its connection: mark the socket of the "gone" request destroyed.
        app.addHook("onRequest", async (request) => {
            if (request.headers["x-test-gone"]) {
                const socket = request.raw.socket;
                queueMicrotask(() => Object.defineProperty(socket, "destroyed", {value: true, configurable: true}));
            }
        });
        const slow = postAsk(app, {question: "slow"});
        await vi.waitFor(() => expect(ask).toHaveBeenCalledTimes(1));
        const gone = postAsk(app, {question: "abandoned"}, {"x-test-gone": "1"});
        await new Promise((r) => setTimeout(r, 10));
        gate.resolve();
        expect((await slow).statusCode).toBe(200);
        expect((await gone).statusCode).toBe(503);
        expect(ask).toHaveBeenCalledTimes(1); // the abandoned question never ran
        expect(log.records().filter((r) => r.msg === "ask skipped: client disconnected")).toHaveLength(1);
        await app.close();
    });

    it("createAskQueue runs jobs in order, one at a time", async () => {
        const queue = createAskQueue({timeoutMs: 1000});
        const events = [];
        let active = 0;
        const job = (name, ms) => async () => {
            active++;
            expect(active).toBe(1);
            events.push(`start ${name}`);
            await new Promise((r) => setTimeout(r, ms));
            events.push(`end ${name}`);
            active--;
            return name;
        };
        const results = await Promise.all([queue.run(job("a", 15)), queue.run(job("b", 1)), queue.run(job("c", 5))]);
        expect(results).toEqual(["a", "b", "c"]);
        expect(events).toEqual(["start a", "end a", "start b", "end b", "start c", "end c"]);
        expect(queue.size).toBe(0);
    });
});

// ---------------------------------------------------------------------------------------------------------
// GET /api/chunks/:id
// ---------------------------------------------------------------------------------------------------------

describe("GET /api/chunks/:id", () => {
    it("returns the ChunkView from the default config's collection", async () => {
        const {app, deps} = await realAskApp();
        const res = await app.inject({method: "GET", url: `/api/chunks/${HYDE.chunkId}`});
        expect(res.statusCode).toBe(200);
        expect(res.json()).toEqual({
            chunkId: HYDE.chunkId,
            paperId: "2212.10496v1",
            arxivId: "2212.10496",
            title: HYDE.payload.title,
            year: 2023,
            section: "3 Methodology",
            pageStart: 3,
            pageEnd: 3,
            text: HYDE.payload.text,
            absUrl: "https://arxiv.org/abs/2212.10496",
        });
        expect(deps.qdrant.retrieve).toHaveBeenCalledWith(HYBRID_COLLECTION, {ids: [HYDE.chunkId], with_payload: true, with_vector: false});
        await app.close();
    });

    it("accepts an upper-case UUID and builds absUrl from the paperId, never from the payload", async () => {
        const qdrant = await hybridQdrant();
        const point = qdrant.collections.get(HYBRID_COLLECTION).points.get(HYDE.chunkId);
        point.payload.absUrl = "javascript:alert(1)";
        const {app} = await realAskApp({qdrant});
        const res = await app.inject({method: "GET", url: `/api/chunks/${HYDE.chunkId.toUpperCase()}`});
        expect(res.statusCode).toBe(200);
        expect(res.json().absUrl).toBe("https://arxiv.org/abs/2212.10496");
        expect(res.body).not.toContain("javascript:");
        await app.close();
    });

    it("rejects an id that is not a UUID with 400, without calling Qdrant", async () => {
        const {app, deps} = await realAskApp();
        for (const id of ["not-a-uuid", "123", `${HYDE.chunkId}x`, "%2e%2e%2f%2e%2e%2fetc%2fpasswd", encodeURIComponent(SECRETS[0])]) {
            const res = await app.inject({method: "GET", url: `/api/chunks/${id}`});
            expect(expectApiError(res, "BAD_REQUEST", 400).message).toBe("The chunk id must be a UUID.");
        }
        expect(deps.qdrant.retrieve).not.toHaveBeenCalled();
        await app.close();
    });

    it("returns 404 NOT_FOUND for an unknown id", async () => {
        const {app} = await realAskApp();
        expectApiError(await app.inject({method: "GET", url: "/api/chunks/00000000-0000-0000-0000-000000000000"}), "NOT_FOUND", 404);
        await app.close();
    });

    it("returns 503 QDRANT_UNAVAILABLE when Qdrant fails or the collection is missing", async () => {
        const qdrant = await hybridQdrant();
        qdrant.retrieve.mockImplementation(async () => { throw new TypeError("fetch failed"); });
        const a = await realAskApp({qdrant});
        expectApiError(await a.app.inject({method: "GET", url: `/api/chunks/${HYDE.chunkId}`}), "QDRANT_UNAVAILABLE", 503);
        await a.app.close();

        const empty = /** @type {any} */ (createFakeQdrant());
        empty.retrieve = vi.fn(async () => { throw Object.assign(new Error("Not Found"), {name: "ApiError", status: 404}); });
        const b = await realAskApp({qdrant: empty});
        expectApiError(await b.app.inject({method: "GET", url: `/api/chunks/${HYDE.chunkId}`}), "QDRANT_UNAVAILABLE", 503);
        await b.app.close();
    });
});

// ---------------------------------------------------------------------------------------------------------
// GET /api/configs, GET /healthz
// ---------------------------------------------------------------------------------------------------------

describe("GET /api/configs", () => {
    it("lists every config with its description and the default", async () => {
        const {app} = fakeAskApp();
        const res = await app.inject({method: "GET", url: "/api/configs"});
        expect(res.statusCode).toBe(200);
        expect(res.json()).toEqual({
            default: "R3",
            configs: Object.values(RETRIEVAL_CONFIGS).map((c) => ({id: c.id, description: c.description})),
        });
        expect(res.json().configs.map((c) => c.id)).toEqual(["R0", "R1m", "R2", "R1q", "R2n", "R2-t", "R3", "R4"]);
        await app.close();
    });

    it("defaults to RETRIEVAL_CONFIG, and buildApp() with no deps needs no key, client or model", async () => {
        const app = buildApp({logger: false, publicDir: false});
        const res = await app.inject({method: "GET", url: "/api/configs"});
        expect(res.statusCode).toBe(200);
        expect(res.json().default).toBe(RETRIEVAL_CONFIG);
        await app.close();
    });

    it("refuses an unknown default config at build time", () => {
        expect(() => buildApp(/** @type {any} */ ({defaultConfig: "R9", logger: false, publicDir: false}))).toThrow(/Unknown retrieval config "R9"/);
    });
});

describe("GET /healthz", () => {
    it("200 when Ollama, Qdrant and the reranker files are all there", async () => {
        const {app, deps} = await realAskApp();
        const res = await app.inject({method: "GET", url: "/healthz"});
        expect(res.statusCode).toBe(200);
        expect(res.json()).toEqual({ollama: "ok", qdrant: "ok", reranker: "ok", model: CHAT_MODEL, collection: HYBRID_COLLECTION, config: "R3"});
        expect(deps.llm.health).toHaveBeenCalledTimes(1);
        expect(deps.qdrant.collectionExists).toHaveBeenCalledWith(HYBRID_COLLECTION);
        await app.close();
    });

    it("503 with the same body when Ollama is down (also when health() throws synchronously)", async () => {
        for (const health of [vi.fn(async () => { throw new Error("Ollama not reachable at http://127.0.0.1:11434"); }), vi.fn(() => { throw new Error("sync boom"); })]) {
            const llm = fakeLLM();
            llm.health = health;
            const {app} = await realAskApp({llm});
            const res = await app.inject({method: "GET", url: "/healthz"});
            expect(res.statusCode).toBe(503);
            expect(res.json()).toEqual({ollama: "down", qdrant: "ok", reranker: "ok", model: CHAT_MODEL, collection: HYBRID_COLLECTION, config: "R3"});
            await app.close();
        }
    });

    it("503 when the collection is missing or Qdrant is unreachable", async () => {
        const a = await realAskApp({qdrant: createFakeQdrant()});
        const missing = await a.app.inject({method: "GET", url: "/healthz"});
        expect(missing.statusCode).toBe(503);
        expect(missing.json()).toMatchObject({ollama: "ok", qdrant: "down"});
        await a.app.close();

        const qdrant = await hybridQdrant();
        qdrant.collectionExists.mockImplementation(async () => { throw new TypeError("fetch failed"); });
        const b = await realAskApp({qdrant});
        expect((await b.app.inject({method: "GET", url: "/healthz"})).json()).toMatchObject({qdrant: "down"});
        await b.app.close();
    });

    it("a check that hangs counts as down after the health timeout", async () => {
        const llm = fakeLLM();
        llm.health = vi.fn(() => new Promise(() => {})); // never settles
        const qdrant = await hybridQdrant();
        qdrant.collectionExists.mockImplementation(() => new Promise(() => {}));
        const {app} = await realAskApp({llm, qdrant, healthTimeoutMs: 25});
        const started = Date.now();
        const res = await app.inject({method: "GET", url: "/healthz"});
        expect(Date.now() - started).toBeLessThan(2000);
        expect(res.statusCode).toBe(503);
        expect(res.json()).toMatchObject({ollama: "down", qdrant: "down"});
        await app.close();
    });

    it("503 with reranker \"missing\" when its model files are not on disk", async () => {
        const missingModelFiles = vi.fn(() => ["onnx/model_quantized.onnx"]);
        const {app} = await realAskApp({missingModelFiles});
        const res = await app.inject({method: "GET", url: "/healthz"});
        expect(res.statusCode).toBe(503);
        expect(res.json()).toMatchObject({ollama: "ok", qdrant: "ok", reranker: "missing"});
        expect(missingModelFiles).toHaveBeenCalledWith(expect.objectContaining({model: RERANKER_MODEL, dtype: RERANKER_DTYPE}));
        await app.close();
    });

    it("reranker \"not_used\" for a default config without a reranker (R0: the dense collection)", async () => {
        const missingModelFiles = vi.fn(() => ["never checked"]);
        const qdrant = await hybridQdrant();
        qdrant.collectionExists.mockImplementation(async () => ({exists: true}));
        const {app} = await realAskApp({defaultConfig: "R0", qdrant, missingModelFiles});
        const res = await app.inject({method: "GET", url: "/healthz"});
        expect(res.statusCode).toBe(200);
        expect(res.json()).toEqual({ollama: "ok", qdrant: "ok", reranker: "not_used", model: CHAT_MODEL, collection: resolveConfig("R0").collection, config: "R0"});
        expect(missingModelFiles).not.toHaveBeenCalled();
        await app.close();
    });
});

// ---------------------------------------------------------------------------------------------------------
// Static page and unknown routes
// ---------------------------------------------------------------------------------------------------------

describe("static page and 404s", () => {
    it("serves the page at / and answers unknown routes with a NOT_FOUND ApiError", async () => {
        const {app} = fakeAskApp();
        const page = await app.inject({method: "GET", url: "/"});
        expect(page.statusCode).toBe(200);
        expect(page.headers["content-type"]).toMatch(/^text\/html/);
        expect(page.body).toContain("PaperTrail test page");
        expectApiError(await app.inject({method: "GET", url: "/api/nope"}), "NOT_FOUND", 404);
        expectApiError(await app.inject({method: "GET", url: "/missing.js"}), "NOT_FOUND", 404);
        expectApiError(await app.inject({method: "GET", url: "/../package.json"}), "NOT_FOUND", 404);
        expectApiError(await app.inject({method: "GET", url: "/%2e%2e/package.json"}), "NOT_FOUND", 404);
        expectApiError(await app.inject({method: "GET", url: "/api/ask"}), "NOT_FOUND", 404); // ask is POST only
        await app.close();
    });

    it("answers a malformed URL and an over-long chunk id with a BAD_REQUEST ApiError that does not echo the path", async () => {
        for (const publicDir of [PUBLIC_TMP, false]) {
            const {app, log} = fakeAskApp({publicDir});
            for (const url of ["/api/chunks/%E0%A4%A", "/%E0%A4%Amarker-path", `/api/chunks/${"a".repeat(101)}`, `/api/chunks/${"b".repeat(5000)}`]) {
                const res = await app.inject({method: "GET", url});
                expectApiError(res, "BAD_REQUEST", 400);
                expect(res.body).not.toContain("marker-path");
                expect(res.body).not.toContain("aaaa");
            }
            for (const line of log.lines) expect(line).not.toMatch(/marker-path|aaaa|%E0/);
            await app.close();
        }
    });

    it("answers static-file client errors with a 4xx ApiError, not a 500", async () => {
        const {app, log} = fakeAskApp();
        expectApiError(await app.inject({method: "GET", url: "/%00"}), "NOT_FOUND", 404); // @fastify/static: forbidden path
        expectApiError(await app.inject({method: "GET", url: "/index.html%00"}), "NOT_FOUND", 404);
        const range = await app.inject({method: "GET", url: "/index.html", headers: {range: "bytes=999999-"}});
        expect(range.statusCode).toBeGreaterThanOrEqual(400);
        expect(range.statusCode).toBeLessThan(500);
        expect(log.records().filter((r) => r.level >= 50)).toEqual([]); // nothing logged as a server error
        await app.close();
    });

    it("sends no CORS headers (same origin only)", async () => {
        const {app} = fakeAskApp();
        const res = await app.inject({method: "GET", url: "/api/configs", headers: {origin: "https://evil.example"}});
        expect(res.headers["access-control-allow-origin"]).toBeUndefined();
        await app.close();
    });
});

// ---------------------------------------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------------------------------------

describe("logging", () => {
    it("logs one trace line per ask with every timing and token count, and no question by default", async () => {
        // Only the Self-RAG question finds a passage the reranker scores above RERANK_MIN_SCORE; the HyDE one is refused.
        const reranker = fakeReranker((q, p) => (q.includes("Self-RAG") && p.includes("Retrieve token") ? 3 : -2));
        const {app, log} = await realAskApp({reranker});
        const a = (await postAsk(app, {question: QUESTION})).json();
        const b = (await postAsk(app, {question: "What does HyDE generate before retrieval?"})).json();
        const asks = log.records().filter((r) => r.msg === "ask");
        expect(asks).toHaveLength(2);
        expect(asks.map((r) => r.traceId)).toEqual([a.traceId, b.traceId]);
        for (const [record, response] of [[asks[0], a], [asks[1], b]]) {
            expect(record.level).toBe(30); // info
            expect(record).toMatchObject({config: "R3", configHash: response.configHash, refused: response.refused, refused_by: response.refusedBy});
            expect(Object.keys(record.timings_ms).sort()).toEqual(TRACE_TIMING_KEYS);
            for (const key of TRACE_TIMING_KEYS) expect(Number.isFinite(record.timings_ms[key])).toBe(true);
            expect(Object.keys(record.tokens).sort()).toEqual(["embed_query", "output", "prompt"]);
            expect(typeof record.llm_called).toBe("boolean");
            expect(Number.isInteger(record.candidates)).toBe(true);
            expect(Number.isFinite(record.queue_ms)).toBe(true);
            expect(record).not.toHaveProperty("question");
            expect(record).not.toHaveProperty("hostname");
        }
        expect(asks[0]).toMatchObject({llm_called: true, tokens: {prompt: 812, output: 31}, timings_ms: {llm_prefill: 900, llm_gen: 1500}});
        expect(asks[1]).toMatchObject({refused: true, refused_by: "rerank_min_score", llm_called: false, tokens: {prompt: 0, output: 0}});
        for (const line of log.lines) {
            expect(line).not.toContain(QUESTION);
            expect(line).not.toContain("HyDE generate");
        }
        // Fastify's own per-request lines are off.
        expect(log.records().filter((r) => r.req || r.res || /incoming request|request completed/.test(r.msg ?? ""))).toEqual([]);
        await app.close();
    });

    it("logs the question only when logQuestions is true, with key-like strings redacted", async () => {
        const {app, log} = fakeAskApp({logQuestions: true});
        await postAsk(app, {question: `What is HyDE? ${SECRETS[0]}`});
        const asks = log.records().filter((r) => r.msg === "ask");
        expect(asks).toHaveLength(1);
        expect(asks[0].question).toBe("What is HyDE? sk-[REDACTED]");
        await app.close();
    });

    it("no logged line or response holds a key-like string, a credential URL or a sensitive header", async () => {
        const ask = vi.fn(async () => { throw new Error(`Qdrant said: ${SECRETS.join(" | ")}`, {cause: new Error(`inner ${SECRETS[1]}`)}); });
        const {app, log} = fakeAskApp({ask});
        const res = await postAsk(app, {question: "q?"}, {authorization: `Bearer ${SECRETS[1]}`, cookie: "session=cookie-secret-value", "api-key": "header-secret-value"});
        expectApiError(res, "INTERNAL", 500);
        await app.inject({method: "GET", url: `/api/chunks/${encodeURIComponent(SECRETS[0])}`}); // a 400: the raw id is never logged

        const llm = fakeLLM();
        llm.health = vi.fn(async () => { throw new Error(`Ollama not reachable at ${SECRETS[3]}`); });
        const health = await realAskApp({llm});
        await health.app.inject({method: "GET", url: "/healthz"});

        const allLines = [...log.lines, ...health.log.lines];
        expect(allLines.length).toBeGreaterThan(0);
        for (const text of [...allLines, res.body]) {
            for (const fragment of [...SECRET_FRAGMENTS, "cookie-secret-value", "header-secret-value"]) expect(text).not.toContain(fragment);
            expect(text).not.toMatch(KEY_LIKE_RE);
        }
        const failed = log.records().find((r) => r.msg === "request failed");
        expect(failed.err.message).toContain("[REDACTED]");
        expect(failed.err.causes[0].message).toBe("inner [REDACTED]");
        expect(failed.err.stack).toBeDefined();
        await app.close();
        await health.app.close();
    });

    it("4xx requests log only the code, status and route pattern, never the raw URL", async () => {
        const {app, log} = fakeAskApp();
        await postAsk(app, {question: ""});
        await app.inject({method: "GET", url: "/api/chunks/user-text-marker-123"});
        await app.inject({method: "GET", url: "/no-such-page-marker-456"});
        const rejected = log.records().filter((r) => r.msg === "request rejected");
        expect(rejected).toHaveLength(3);
        const keys = ["code", "level", "msg", "pid", "reqId", "route", "statusCode", "time"]; // no hostname (it can carry a name)
        for (const r of rejected) expect(Object.keys(r).sort()).toEqual(keys);
        expect(rejected.map((r) => [r.level, r.code, r.statusCode, r.route])).toEqual([
            [30, "BAD_REQUEST", 400, "/api/ask"],
            [30, "BAD_REQUEST", 400, "/api/chunks/:id"],
            [30, "NOT_FOUND", 404, null],
        ]);
        for (const line of log.lines) expect(line).not.toMatch(/user-text-marker|no-such-page-marker/);
        await app.close();
    });

    it("redacts every string logged through the app's logger (the logMethod hook), not just errors", async () => {
        const {app, log} = fakeAskApp();
        await app.ready();
        app.log.info({detail: SECRETS[0], nested: {url: SECRETS[3], list: [SECRETS[2]]}}, `msg ${SECRETS[1]}`);
        app.log.warn(`plain ${SECRETS[2]}`);
        const child = app.log.child({component: "test"});
        child.info({token: SECRETS[0]}, "child");
        expect(log.lines).toHaveLength(3);
        for (const line of log.lines) {
            for (const fragment of SECRET_FRAGMENTS) expect(line).not.toContain(fragment);
            expect(line).not.toMatch(KEY_LIKE_RE);
        }
        await app.close();
    });
});

// ---------------------------------------------------------------------------------------------------------
// errors.js (pure)
// ---------------------------------------------------------------------------------------------------------

describe("errors.js", () => {
    it("maps every ApiErrorCode to its status", () => {
        expect(API_ERROR_STATUS).toEqual({BAD_REQUEST: 400, NOT_FOUND: 404, PAYLOAD_TOO_LARGE: 413, INTERNAL: 500, OLLAMA_UNAVAILABLE: 503, QDRANT_UNAVAILABLE: 503, RERANKER_UNAVAILABLE: 503, BUSY: 503});
        for (const code of Object.keys(API_ERROR_STATUS)) {
            const out = toApiError(new ApiFailure(/** @type {any} */ (code)));
            expect(out).toEqual({statusCode: API_ERROR_STATUS[code], code, body: {error: {code, message: SAFE_MESSAGES[code]}}});
        }
    });

    it("redacts key-like strings and URL credentials", () => {
        expect(redactSecrets("key sk-abc123def456ghi")).toBe("key sk-[REDACTED]");
        expect(redactSecrets("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig_nat-ure end")).toBe("jwt [REDACTED] end");
        expect(redactSecrets("url?api_key=abc123&x=1")).toBe("url?api_key=[REDACTED]&x=1");
        expect(redactSecrets('{"api-key":"abc123"}')).toBe('{"api-key":"[REDACTED]"}');
        expect(redactSecrets("Authorization: Bearer abcdefghijklmnop")).toBe("Authorization: Bearer [REDACTED]");
        expect(redactSecrets("authorization: Basic dXNlcjpwYXNz")).toBe("authorization: Basic [REDACTED]");
        expect(redactSecrets("QDRANT_API_KEY=abc123 OPENAI_API_KEY: xyz789")).toBe("QDRANT_API_KEY=[REDACTED] OPENAI_API_KEY: [REDACTED]");
        expect(redactSecrets("client_secret=s3cr3t&password=pw1")).toBe("client_secret=[REDACTED]&password=[REDACTED]");
        expect(redactSecrets("{ apiKey: 'abc123', 'api-key': \"def456\" }")).toBe("{ apiKey: '[REDACTED]', 'api-key': \"[REDACTED]\" }");
        expect(redactSecrets("Bearer abcdefghijklmnop")).toBe("Bearer [REDACTED]");
        expect(redactSecrets("https://user:pa55@host.io:6333/x")).toBe("https://[REDACTED]@host.io:6333/x");
        expect(redactSecrets("Ollama not reachable at http://127.0.0.1:11434")).toBe("Ollama not reachable at http://127.0.0.1:11434");
        expect(redactSecrets("tokens: 812, task-force")).toBe("tokens: 812, task-force");
        for (const s of SECRETS) expect(redactSecrets(s)).not.toMatch(KEY_LIKE_RE);
    });

    it("redacts in linear time on long attacker-made strings", () => {
        for (const input of ["a.".repeat(50_000), "a".repeat(100_000), "x://".repeat(25_000), `${"a".repeat(300)}@`.repeat(300), "api_key=".repeat(10_000)]) {
            const started = performance.now();
            redactSecrets(input);
            expect(performance.now() - started).toBeLessThan(250);
        }
    });

    it("classifies by provider tag, then by reranker codes and documented messages", () => {
        expect(classifyError(tagError(new TypeError("fetch failed"), "qdrant"))).toBe("QDRANT_UNAVAILABLE");
        expect(classifyError(tagError(new Error("anything"), "ollama"))).toBe("OLLAMA_UNAVAILABLE");
        expect(classifyError(tagError(Object.assign(new Error("bad json"), {code: LLM_INVALID_JSON}), "ollama"))).toBe("INTERNAL");
        expect(classifyError(tagError(new Error("anything"), "reranker"))).toBe("RERANKER_UNAVAILABLE");
        // A tagged error wrapped by the pipeline (e.g. rethrowQdrantError) is still found through `cause`.
        expect(classifyError(new Error('Qdrant collection "x" not found.', {cause: tagError(new Error("Not Found"), "qdrant")}))).toBe("QDRANT_UNAVAILABLE");
        expect(classifyError(new Error("wrapped", {cause: Object.assign(new Error("missing"), {code: RERANKER_MODEL_MISSING})}))).toBe("RERANKER_UNAVAILABLE");
        expect(classifyError(Object.assign(new Error("x"), {code: RERANKER_LOAD_FAILED}))).toBe("RERANKER_UNAVAILABLE");
        // Untagged, by the providers' documented messages.
        expect(classifyError(new Error("Ollama not reachable at http://127.0.0.1:11434"))).toBe("OLLAMA_UNAVAILABLE");
        expect(classifyError(new Error("Model m is not pulled on the Ollama server at h. Run: ollama pull m"))).toBe("OLLAMA_UNAVAILABLE");
        expect(classifyError(new Error('Qdrant collection "c" not found. Run `npm run index` first.'))).toBe("QDRANT_UNAVAILABLE");
        expect(classifyError(Object.assign(new Error("timeout"), {name: "QdrantClientTimeoutError"}))).toBe("QDRANT_UNAVAILABLE");
        // Fastify request errors.
        expect(classifyError(Object.assign(new Error("too large"), {code: "FST_ERR_CTP_BODY_TOO_LARGE", statusCode: 413}))).toBe("PAYLOAD_TOO_LARGE");
        expect(classifyError(Object.assign(new Error("415"), {code: "FST_ERR_CTP_INVALID_MEDIA_TYPE", statusCode: 415}))).toBe("BAD_REQUEST");
        expect(classifyError(Object.assign(new Error("v"), {validation: [{keyword: "type"}]}))).toBe("BAD_REQUEST");
        expect(classifyError(Object.assign(new URIError("bad"), {code: "FST_ERR_BAD_URL", statusCode: 400}))).toBe("BAD_REQUEST");
        expect(classifyError(Object.assign(new Error("long"), {code: "FST_ERR_MAX_PARAM_LENGTH", statusCode: 414}))).toBe("BAD_REQUEST");
        // Untagged client errors with their own 4xx status (static files, aborted bodies).
        expect(classifyError(Object.assign(new Error("forbidden"), {code: "FST_STATIC_FORBIDDEN_PATH", statusCode: 403}))).toBe("NOT_FOUND");
        expect(classifyError(Object.assign(new Error("Range Not Satisfiable"), {statusCode: 416}))).toBe("BAD_REQUEST");
        expect(classifyError(Object.assign(new Error("aborted"), {statusCode: 400}))).toBe("BAD_REQUEST");
        // A provider's tag wins over a status it carries; a 5xx status is not a client error.
        expect(classifyError(tagError(Object.assign(new Error("x"), {statusCode: 404}), "qdrant"))).toBe("QDRANT_UNAVAILABLE");
        expect(classifyError(Object.assign(new Error("x"), {statusCode: 502}))).toBe("INTERNAL");
        // Everything else.
        expect(classifyError(new Error("boom"))).toBe("INTERNAL");
        expect(classifyError("a string")).toBe("INTERNAL");
        expect(classifyError(undefined)).toBe("INTERNAL");
    });

    it("never puts a provider's own message in a 5xx body", () => {
        const out = toApiError(tagError(new Error(`connect to ${SECRETS[3]} failed`), "qdrant"));
        expect(out.statusCode).toBe(503);
        expect(out.body.error.message).toBe(SAFE_MESSAGES.QDRANT_UNAVAILABLE);
        expect(toApiError(new Error(SECRETS[0])).body.error.message).toBe(SAFE_MESSAGES.INTERNAL);
    });

    it("redacts and cuts API messages", () => {
        expect(apiErrorBody("BAD_REQUEST", `bad ${SECRETS[0]}`).error.message).toBe("bad sk-[REDACTED]");
        expect(apiErrorBody("BAD_REQUEST", "x".repeat(1000)).error.message.length).toBeLessThanOrEqual(300);
    });

    it("withProviderErrors tags sync and async errors, passes values through, and creates a lazy target once", async () => {
        const target = {
            model: "m",
            ok: vi.fn(async (x) => x * 2),
            sync: vi.fn(() => 7),
            fails: vi.fn(async () => { throw new Error("async boom"); }),
            throwsSync: vi.fn(() => { throw new Error("sync boom"); }),
        };
        const wrapped = withProviderErrors(target, "reranker");
        expect(wrapped.model).toBe("m");
        expect(typeof wrapped.ok).toBe("function");
        expect(await wrapped.ok(21)).toBe(42);
        expect(wrapped.sync()).toBe(7);
        expect("model" in wrapped).toBe(true);
        const asyncErr = await wrapped.fails().catch((e) => e);
        expect(providerOf(asyncErr)).toBe("reranker");
        expect(asyncErr[PROVIDER_TAG]).toBe("reranker");
        expect(Object.keys(asyncErr)).not.toContain(String(PROVIDER_TAG)); // non-enumerable
        let syncErr;
        try { wrapped.throwsSync(); } catch (e) { syncErr = e; }
        expect(providerOf(syncErr)).toBe("reranker");

        const factory = vi.fn(() => ({ping: async () => "pong"}));
        const lazy = withProviderErrors(factory, "qdrant");
        expect(factory).not.toHaveBeenCalled();
        expect(/** @type {any} */ (lazy).then).toBeUndefined(); // awaiting it does not create the client
        expect(factory).not.toHaveBeenCalled();
        expect(await lazy.ping()).toBe("pong");
        expect(await lazy.ping()).toBe("pong");
        expect(factory).toHaveBeenCalledTimes(1);

        const broken = withProviderErrors(() => { throw new Error("Missing QDRANT_URL"); }, "qdrant");
        let createErr;
        try { /** @type {any} */ (broken).query(); } catch (e) { createErr = e; }
        expect(classifyError(createErr)).toBe("QDRANT_UNAVAILABLE");
    });

    it("the first tag wins, and a thrown non-Error becomes a tagged Error", () => {
        const e = tagError(tagError(new Error("x"), "qdrant"), "ollama");
        expect(providerOf(e)).toBe("qdrant");
        const s = tagError("plain string", "ollama");
        expect(s).toBeInstanceOf(Error);
        expect(providerOf(s)).toBe("ollama");
    });

    it("errorForLog redacts the message, causes, stack and Qdrant detail", () => {
        const err = Object.assign(new Error(`outer ${SECRETS[0]}`, {cause: new Error(`inner ${SECRETS[2]}`)}), {data: {status: {error: `detail ${SECRETS[1]}`}}});
        const out = errorForLog(tagError(err, "qdrant"));
        const text = JSON.stringify(out);
        for (const fragment of SECRET_FRAGMENTS.slice(0, 3)) expect(text).not.toContain(fragment);
        expect(out).toMatchObject({type: "Error", provider: "qdrant", message: "outer sk-[REDACTED]", detail: "detail [REDACTED]", causes: [{message: "inner api_key=[REDACTED]"}]});
        expect(errorForLog("str")).toEqual({type: "string", message: "str"});
    });
});
