import OpenAI from "openai";
import {QdrantClient} from "@qdrant/js-client-rest";
import {getEnv} from "./env.js";

// One OpenAI client and one Qdrant client for the whole process.
// They are created on first use, not at import time, so a missing variable surfaces
// inside main()'s try/catch with a clear message instead of crashing during import.

/** @type {OpenAI | null} */
let openai = null;
/** @type {QdrantClient | null} */
let qdrant = null;

/** @returns {OpenAI} The shared OpenAI client. */
export function getOpenAI() {
    if (!openai) {
        openai = new OpenAI({apiKey: getEnv().OPENAI_API_KEY});
    }
    return openai;
}

/** @returns {QdrantClient} The shared Qdrant client. */
export function getQdrant() {
    if (!qdrant) {
        const env = getEnv();
        qdrant = new QdrantClient({url: env.QDRANT_URL, apiKey: env.QDRANT_API_KEY});
    }
    return qdrant;
}
