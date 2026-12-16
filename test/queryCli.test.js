import {describe, expect, it, vi} from "vitest";
import {REFUSAL_SENTENCE, RETRIEVAL_CONFIG} from "../src/config.js";
import {RETRIEVAL_CONFIGS} from "../src/pipeline.js";
import {formatResult, helpText, parseArgs, run, scoreLabel} from "../src/query.js";

/** @type {any} */
const RESULT = {
    answer: "Self-RAG emits a Retrieve token to decide [1].",
    citations: [{
        n: 1, chunkId: "c1", paperId: "2310.11511v1", title: "Self-RAG", section: "3 Self-RAG › 3.1 Problem Formalization",
        pageStart: 4, pageEnd: 5, score: 0.0325, absUrl: "https://arxiv.org/abs/2310.11511",
    }],
    refused: false,
    ranked: [],
    trace: {
        traceId: "11111111-2222-3333-4444-555555555555", config: "R2", configHash: "abcdef012345",
        timings_ms: {embed: 210, retrieve: 1900, rerank: 0, rewrite: 0, llm_prefill: 800, llm_gen: 5200, total: 8200},
        tokens: {prompt: 1900, output: 60, embed_query: 9},
        retrieval: {candidates: 31, final: 5, top_scores: [0.0325, 0.03], refused: false, llm_called: true, invalid_citations: 0},
        models: {chat: "qwen3.5:9b-q4_K_M", embed: "text-embedding-3-small", rerank: null},
    },
};

describe("parseArgs", () => {
    it("takes the question, --config and --json", () => {
        expect(parseArgs(["How does Self-RAG work?"])).toEqual({question: "How does Self-RAG work?", config: RETRIEVAL_CONFIG, json: false});
        expect(parseArgs(["q", "--config", "R1m", "--json"])).toEqual({question: "q", config: "R1m", json: true});
        expect(parseArgs(["--config=R0", "q"]).config).toBe("R0");
    });

    it("joins an unquoted question", () => {
        expect(parseArgs(["What", "is", "HyDE?"]).question).toBe("What is HyDE?");
    });

    it("refuses a missing question, a missing --config value and unknown options", () => {
        expect(() => parseArgs([])).toThrow(/No question given\.\nUsage/);
        expect(() => parseArgs(["q", "--config"])).toThrow(/--config needs a value/);
        expect(() => parseArgs(["q", "--verbose"])).toThrow(/Unknown option "--verbose"/);
    });

    it("accepts every Step 2 config id and refuses an unknown one before asking", () => {
        for (const id of ["R1q", "R2n", "R2-t", "R3", "R4"]) expect(parseArgs(["q", "--config", id]).config).toBe(id);
        expect(parseArgs(["q", "--config=R2-t"]).config).toBe("R2-t");
        expect(() => parseArgs(["q", "--config", "R9"])).toThrow(/Unknown config "R9"\. Available: R0, R1m, R2, R1q, R2n, R2-t, R3, R4\.\nUsage/);
    });
});

describe("--help", () => {
    it("lists every config with its description and exits 0 without asking", async () => {
        const out = vi.fn();
        const askFn = vi.fn();
        expect(await run(["--help"], {askFn: /** @type {any} */ (askFn), out, err: vi.fn()})).toBe(0);
        expect(await run(["-h"], {askFn: /** @type {any} */ (askFn), out, err: vi.fn()})).toBe(0);
        expect(askFn).not.toHaveBeenCalled();
        const text = out.mock.calls[0][0];
        expect(text).toBe(helpText());
        expect(text).toContain("--config R0|R1m|R2|R1q|R2n|R2-t|R3|R4");
        const lines = text.split("\n");
        for (const id of Object.keys(RETRIEVAL_CONFIGS)) {
            expect(lines.some((l) => l.startsWith(`  ${id} `) && l.endsWith(`  ${RETRIEVAL_CONFIGS[id].description}`))).toBe(true);
        }
    });
});

describe("scoreLabel", () => {
    it("names the scale of the trace's top scores per config", () => {
        expect(["R0", "R1m", "R2", "R1q", "R2n", "R2-t", "R3", "R4"].map(scoreLabel))
            .toEqual(["cosine", "BM25", "RRF", "BM25, Qdrant sparse", "RRF, Qdrant", "RRF, Qdrant", "rerank logit", "rerank logit"]);
    });
});

describe("formatResult", () => {
    it("prints the answer, citations with paper id, section and pages, and the trace", () => {
        const text = formatResult(RESULT);
        expect(text).toContain("Self-RAG emits a Retrieve token to decide [1].");
        expect(text).toContain("[1] Self-RAG (2310.11511v1), §3 Self-RAG › 3.1 Problem Formalization, pp. 4–5 https://arxiv.org/abs/2310.11511");
        expect(text).toMatch(/embed 210 · retrieve 1900 · llm_prefill 800 · llm_gen 5200 · total 8200/);
        expect(text).toMatch(/prompt 1900 · output 60 · embed_query 9/);
        expect(text).toMatch(/llm_called true/);
    });

    it("marks a refusal", () => {
        const text = formatResult({...RESULT, answer: REFUSAL_SENTENCE, citations: [], refused: true});
        expect(text).toContain("Citations: none (refused)");
    });

    it("keeps the Step 1 trace lines for R2 (no rewrite/rerank fields, RRF scores)", () => {
        const text = formatResult(RESULT);
        expect(text).not.toMatch(/rerank|rewrite/);
        expect(text).toContain("top scores (RRF): 0.0325, 0.0300");
    });

    it("R3/R4: shows rewrite and rerank times, the reranker, logit scores and which rule refused", () => {
        /** @type {any} */
        const r3 = {
            ...RESULT, answer: REFUSAL_SENTENCE, citations: [], refused: true,
            trace: {
                ...RESULT.trace, config: "R4",
                timings_ms: {...RESULT.trace.timings_ms, rewrite: 5100, rerank: 1580, llm_prefill: 0, llm_gen: 0},
                retrieval: {...RESULT.trace.retrieval, top_scores: [-7.61, -9.2], refused: true, llm_called: false, refused_by: "rerank_min_score"},
                models: {...RESULT.trace.models, rerank: "Xenova/bge-reranker-base:q8"},
            },
        };
        const text = formatResult(r3);
        expect(text).toMatch(/embed 210 · retrieve 1900 · rewrite 5100 · rerank 1580 · llm_prefill 0 · llm_gen 0 · total 8200/);
        expect(text).toContain("refused true (rerank_min_score)");
        expect(text).toContain("top scores (rerank logit): -7.6100, -9.2000");
        expect(text).toContain("· rerank Xenova/bge-reranker-base:q8");
        const r3only = formatResult({...r3, trace: {...r3.trace, config: "R3", timings_ms: {...r3.trace.timings_ms, rewrite: 0}}});
        expect(r3only).toMatch(/retrieve 1900 · rerank 1580 · llm_prefill/);
    });
});

describe("run", () => {
    it("prints the report and exits 0", async () => {
        const out = vi.fn();
        const askFn = vi.fn(async () => RESULT);
        expect(await run(["q", "--config", "R0"], {askFn: /** @type {any} */ (askFn), out, err: vi.fn()})).toBe(0);
        expect(askFn).toHaveBeenCalledWith("q", "R0");
        expect(out.mock.calls[0][0]).toContain("Citations:");
    });

    it("prints {answer, citations, refused, trace} with --json", async () => {
        const out = vi.fn();
        await run(["q", "--json"], {askFn: /** @type {any} */ (async () => RESULT), out, err: vi.fn()});
        const parsed = JSON.parse(out.mock.calls[0][0]);
        expect(Object.keys(parsed)).toEqual(["answer", "citations", "refused", "trace"]);
        expect(parsed.trace.configHash).toBe("abcdef012345");
    });

    it("prints only the error message and exits 1 (Ollama down → its exact message)", async () => {
        const err = vi.fn();
        const askFn = async () => { throw new Error("Ollama not reachable at http://127.0.0.1:11434"); };
        expect(await run(["q"], {askFn: /** @type {any} */ (askFn), out: vi.fn(), err})).toBe(1);
        expect(err).toHaveBeenCalledWith("Ollama not reachable at http://127.0.0.1:11434");
    });

    it("exits 1 with usage on bad arguments, without asking", async () => {
        const askFn = vi.fn();
        const err = vi.fn();
        expect(await run([], {askFn: /** @type {any} */ (askFn), out: vi.fn(), err})).toBe(1);
        expect(askFn).not.toHaveBeenCalled();
        expect(err.mock.calls[0][0]).toMatch(/Usage: npm run ask/);
    });
});
