import {defineConfig} from "vitest/config";

// Unit tests are offline: Ollama, OpenAI, Qdrant and the reranker are mocked (PRD Step 3).
// Integration tests that need real services are skipped unless RUN_INTEGRATION=1.
export default defineConfig({
    test: {
        include: ["test/**/*.test.js"],
        environment: "node",
        testTimeout: 10_000,
    },
});
