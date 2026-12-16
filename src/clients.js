import OpenAI from "openai";
import {QdrantClient} from "@qdrant/js-client-rest";
import {getOpenAIEnv, getQdrantEnv} from "./env.js";

// One OpenAI client and one Qdrant client for the whole process.
// They are created on first use, not at import time, so a missing variable surfaces
// inside main()'s try/catch with a clear message instead of crashing during import.
// The OpenAI client is for embeddings only (PRD C1): answers and judging go through Ollama.
// The Ollama client lives in providers/llm/ollama.js.

/** @type {OpenAI | null} */
let openai = null;
/** @type {QdrantClient | null} */
let qdrant = null;

/** @returns {OpenAI} The shared OpenAI client (needs OPENAI_API_KEY). */
export function getOpenAI() {
    if (!openai) {
        openai = new OpenAI({apiKey: getOpenAIEnv().OPENAI_API_KEY});
    }
    return openai;
}

/** @returns {QdrantClient} The shared Qdrant client (needs QDRANT_URL and QDRANT_API_KEY). */
export function getQdrant() {
    if (!qdrant) {
        const env = getQdrantEnv();
        qdrant = new QdrantClient({url: env.QDRANT_URL, apiKey: env.QDRANT_API_KEY});
    }
    return qdrant;
}
