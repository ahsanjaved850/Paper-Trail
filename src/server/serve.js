import {API_HOST, API_PORT, RETRIEVAL_CONFIG} from "../config.js";
import {resolveConfig} from "../pipeline.js";
import {getReranker} from "../providers/rerank/index.js";
import {buildApp} from "./app.js";
import {redactSecrets} from "./errors.js";

// `npm run serve` (and `npm run dev`, with node --watch): the PaperTrail API and web page on API_HOST:API_PORT
// (127.0.0.1:3000 by default; env overrides HOST and PORT).
//
// - When the default config reranks (R3, R4), the reranker model is loaded before the server listens, so the
//   first question does not pay the ~2 s load. If it cannot be loaded, the server still starts: /healthz shows
//   it, and questions on reranking configs get 503 RERANKER_UNAVAILABLE until `npm run models:download` has run.
// - SIGINT / SIGTERM close the server cleanly (in-flight answers finish first); a second signal exits at once.
//
// Networked: every question makes a Qdrant search and a tiny paid query embedding (cached for repeats).

async function main() {
    const app = buildApp();
    const config = resolveConfig(RETRIEVAL_CONFIG);

    if (config.reranker) {
        const started = performance.now();
        app.log.info({model: config.reranker.model, dtype: config.reranker.dtype}, "loading reranker");
        try {
            await getReranker().warmup(); // the same process-wide instance buildApp() uses
            app.log.info({ms: Math.round(performance.now() - started)}, "reranker ready");
        } catch (err) {
            app.log.warn({err}, "reranker not loaded; reranking configs answer 503 RERANKER_UNAVAILABLE until it is (npm run models:download)");
        }
    }

    let closing = false;
    for (const signal of /** @type {const} */ (["SIGINT", "SIGTERM"])) {
        process.on(signal, () => {
            if (closing) {
                process.exit(1); // second signal: do not wait for in-flight answers
            }
            closing = true;
            app.log.info({signal}, "shutting down");
            app.close().then(
                () => process.exit(0),
                (err) => {
                    app.log.error({err}, "error while closing");
                    process.exit(1);
                },
            );
        });
    }

    const address = await app.listen({host: API_HOST, port: API_PORT});
    console.log(`PaperTrail is running at ${address} (config ${config.id}). Press Ctrl+C to stop.`);
}

main().catch((err) => {
    console.error(`Could not start the server: ${redactSecrets(err instanceof Error ? err.message : String(err))}`);
    process.exit(1);
});
