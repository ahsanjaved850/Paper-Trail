import {defineConfig} from "vitest/config";

// Unit tests are offline: Ollama, OpenAI, Qdrant and the reranker are mocked (PRD Step 3).
// Integration tests that need real services run only with RUN_INTEGRATION=1, exactly "1":
// test.env reaches every worker before any test file loads, so "0", "false" or any other value
// becomes "" there, and the blocks gated on `!process.env.RUN_INTEGRATION` or `=== "1"` both skip.
export default defineConfig({
    envDir: false, // Vite would otherwise read <root>/.env in the main process (for import.meta.env)
    test: {
        include: ["test/**/*.test.js"],
        environment: "node",
        testTimeout: 10_000,
        env: {RUN_INTEGRATION: process.env.RUN_INTEGRATION === "1" ? "1" : ""},
    },
});
