import {describe, expect, it} from "vitest";
import * as config from "../src/config.js";
import {requireVars} from "../src/env.js";

// Wave 0 smoke tests: config and env load without keys or network, and the shared values are sane.

describe("config", () => {
    it("builds collection names per PRD §5.3", () => {
        expect(config.collectionName()).toBe("rag_papers__te3s_1536__section_v1__dense");
        expect(config.collectionName({mode: "hybrid"})).toBe("rag_papers__te3s_1536__section_v1__hybrid");
        expect(config.modelSlug("text-embedding-3-large")).toBe("te3l");
        expect(config.modelSlug("Some Model/v2")).toBe("some-model-v2");
    });

    it("pins the Step 0 model choices and the refusal sentence", () => {
        expect(config.CHAT_MODEL).toBe("qwen3.5:9b-q4_K_M");
        expect(config.JUDGE_MODEL).toBe("gemma4:12b-it-qat");
        expect(config.REFUSAL_SENTENCE).toBe("I don't know based on the provided papers.");
        expect(config.LLM_THINK).toBe(false);
    });

    it("has a price for the default embedding model", () => {
        expect(config.EMBED_PRICE_PER_1M_USD[config.EMBEDDING_MODEL]).toBeGreaterThan(0);
    });

    it("sends the LLM fewer chunks than the eval ranks", () => {
        expect(config.FINAL_TOP_K).toBeLessThanOrEqual(config.EVAL_TOP_K);
    });

    it("has the Step 2 constants (STEP2_PLAN Wave 0)", () => {
        expect(config.HYBRID_COLLECTION).toBe("rag_papers__te3s_1536__section_v1__hybrid");
        expect(config.RERANKER_MODEL).toBe("Xenova/bge-reranker-base");
        expect(config.RERANKER_DTYPE).toBe("q8");
        expect(config.RERANK_TOP_N).toBe(config.EVAL_TOP_K);
        expect(config.RERANK_MIN_SCORE).toBe(-1.45); // tuned on dev in Step 2 Wave C (2026-12-16-dev-rerank-tune-7ca476f5)
        expect(config.MULTI_QUERY_N).toBe(3);
        expect(config.SPARSE_ENCODER_VERSION).toMatch(/^bm25tf_fnv1a32_v\d+$/);
        expect(config.MODELS_DIR.startsWith(config.CACHE_DIR)).toBe(true); // gitignored with .cache/
        expect(config.QDRANT_PROTECTED_COLLECTIONS).toEqual(["items", "testData"]);
    });

    it("loads the reranker library offline", async () => {
        const t = await import("@huggingface/transformers");
        expect(typeof t.AutoModelForSequenceClassification).toBe("function");
        expect(typeof t.AutoTokenizer).toBe("function");
    });

    it("has the Step 3 API constants (STEP3_PLAN Wave 0)", () => {
        // Defaults only when the shell does not override them (HOST, PORT, LOG_LEVEL, LOG_QUESTIONS).
        if (!process.env.HOST) expect(config.API_HOST).toBe("127.0.0.1"); // local only: no auth, no CORS
        if (!process.env.PORT) expect(config.API_PORT).toBe(3000);
        if (!process.env.LOG_LEVEL) expect(config.LOG_LEVEL).toBe("info");
        if (!process.env.LOG_QUESTIONS) expect(config.LOG_QUESTIONS).toBe(false); // question text stays out of the logs
        expect(Number.isInteger(config.API_PORT)).toBe(true);
        expect(config.API_QUESTION_MAX_CHARS).toBe(1000);
        expect(config.API_BODY_LIMIT_BYTES).toBe(10_240);
        expect(config.HEALTH_CHECK_TIMEOUT_MS).toBe(3000);
        expect(config.PUBLIC_DIR.startsWith(config.PROJECT_ROOT)).toBe(true);
        expect(config.PUBLIC_DIR.endsWith("public")).toBe(true);
    });

    it("loads the API server libraries", async () => {
        const fastify = (await import("fastify")).default;
        const fastifyStatic = (await import("@fastify/static")).default;
        expect(typeof fastify).toBe("function");
        expect(typeof fastifyStatic).toBe("function");
        const app = fastify({logger: false});
        app.get("/ping", async () => ({ok: true}));
        const res = await app.inject({method: "GET", url: "/ping"});
        expect(res.json()).toEqual({ok: true});
        await app.close();
    });

    it("keeps personal details out of the download User-Agent", () => {
        expect(config.DOWNLOAD_USER_AGENT).not.toMatch(/@|github\.com|ahsan/i);
    });
});

describe("env.requireVars", () => {
    it("returns trimmed values when all are present", () => {
        expect(requireVars({A: " x ", B: "y"}, ["A", "B"], "test")).toEqual({A: "x", B: "y"});
    });

    it("names every missing variable and never echoes values", () => {
        expect(() => requireVars({A: "secret-value", B: "  "}, ["A", "B", "C"], "Qdrant"))
            .toThrow(/for Qdrant: B, C\./);
        try {
            requireVars({A: "secret-value", B: ""}, ["A", "B"], "Qdrant");
        } catch (err) {
            expect(String(err)).not.toContain("secret-value");
        }
    });
});
