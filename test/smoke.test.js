import {describe, expect, it} from "vitest";
import * as config from "../src/papertrail/config.js";
import {requireVars} from "../src/papertrail/env.js";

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
