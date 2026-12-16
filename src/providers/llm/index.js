import {createOllamaProvider} from "./ollama.js";

// LLM provider factory (PRD C5). Pipeline, judge and query-rewrite code call createLLMProvider() and use
// only the LLMProvider interface from types.js, so another local backend can be added here later.

export {LLM_INVALID_JSON, LLM_TIMEOUT} from "./ollama.js";

/**
 * Create an LLM provider. Only "ollama" exists (PRD C4: no paid chat APIs).
 *
 * @param {{ id?: string } & Parameters<typeof createOllamaProvider>[0]} [opts] - `id` picks the backend;
 *   the rest goes to it (model, options, timeoutMs, ...).
 * @returns {import("../../types.js").LLMProvider}
 */
export function createLLMProvider({id = "ollama", ...rest} = {}) {
    if (id === "ollama") return createOllamaProvider(rest);
    throw new Error(`Unknown LLM provider "${id}". Available: ollama.`);
}
