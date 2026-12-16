import {createTransformersReranker} from "./transformers.js";

// Reranker provider factory (PRD D11). Pipeline and eval code call getReranker() (or createReranker() for a
// non-default model) and use only the RerankerProvider interface from types.js.
//
// Scores are raw logits (see RERANK_SCORE_SCALE in transformers.js); RERANK_MIN_SCORE is on that scale.

export {
    RERANKER_LOAD_FAILED,
    RERANKER_MODEL_MISSING,
    RERANK_SCORE_SCALE,
    logit,
    missingModelFiles,
    modelDir,
    sigmoid,
} from "./transformers.js";

/**
 * Create a new reranker. Only the "transformers" backend exists.
 *
 * @param {{ id?: string } & Parameters<typeof createTransformersReranker>[0]} [opts] - `id` picks the backend;
 *   the rest goes to it (model, dtype, cacheDir, allowDownload, onProgress, loader).
 * @returns {import("../../types.js").RerankerProvider}
 */
export function createReranker({id = "transformers", ...rest} = {}) {
    if (id === "transformers") return createTransformersReranker(rest);
    throw new Error(`Unknown reranker provider "${id}". Available: transformers.`);
}

/** @type {import("../../types.js").RerankerProvider | null} */
let shared = null;

/**
 * The process-wide default reranker (RERANKER_MODEL, RERANKER_DTYPE, MODELS_DIR, local files only). It is
 * created on the first call and its model loads on first use, so the model is in memory at most once per
 * process.
 * @returns {import("../../types.js").RerankerProvider}
 */
export function getReranker() {
    shared ??= createReranker();
    return shared;
}

/** Forget the shared reranker (tests only; the loaded model is freed once nothing references it). */
export function resetRerankerForTests() {
    shared = null;
}
