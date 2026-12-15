import {EMBEDDING_PROVIDER} from "../../config.js";
import {createOpenAIEmbeddingProvider} from "./openai.js";

// Embedding provider factory (PRD C5). Pipeline code imports this factory and the EmbeddingProvider shape
// from types.js, never an SDK: switching provider or model is a config change (EMBEDDING_PROVIDER,
// EMBEDDING_MODEL), not a code change.

/** @typedef {import("../../types.js").EmbeddingProvider} EmbeddingProvider */
/** @typedef {import("./openai.js").OpenAIEmbeddingProvider} OpenAIEmbeddingProvider */

/** Provider ids this factory can build. */
export const EMBEDDING_PROVIDERS = Object.freeze(["openai"]);

/**
 * Build an embedding provider. Options other than `provider` are passed to that provider's constructor
 * (model, dim, client, cache, ledgerPath, ...); see createOpenAIEmbeddingProvider().
 *
 * @param {{ provider?: string } & Parameters<typeof createOpenAIEmbeddingProvider>[0]} [opts]
 *   provider defaults to EMBEDDING_PROVIDER from config.js.
 * @returns {OpenAIEmbeddingProvider}
 * @throws {Error} For an unknown provider, or a model without a price (spend guard).
 */
export function createEmbeddingProvider({provider = EMBEDDING_PROVIDER, ...opts} = {}) {
    switch (provider) {
        case "openai":
            return createOpenAIEmbeddingProvider(opts);
        default:
            throw new Error(`Unknown embedding provider "${provider}". Known providers: ${EMBEDDING_PROVIDERS.join(", ")}.`);
    }
}

/** @type {OpenAIEmbeddingProvider | null} */
let shared = null;

/**
 * The process-wide provider for the configured EMBEDDING_PROVIDER and EMBEDDING_MODEL, created on first use.
 * Creating it needs no API key; the key is needed at the first cache miss.
 * @returns {OpenAIEmbeddingProvider}
 */
export function getEmbeddingProvider() {
    shared ??= createEmbeddingProvider();
    return shared;
}
