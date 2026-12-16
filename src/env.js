import path from "node:path";
import dotenv from "dotenv";
import {OLLAMA_HOST_DEFAULT, PROJECT_ROOT} from "./config.js";

// Environment validation, per provider (PRD C10). Each getter checks only what its provider needs, so
// BM25, the offline eval and Ollama-only code run without an OpenAI key, and the key is demanded only
// when an embedding call is about to happen. Nothing here prints a secret's value.

/** The project's .env file, found from this file's location so it loads from any working directory. */
export const ENV_FILE = path.join(PROJECT_ROOT, ".env");

/** Variables each provider needs. */
export const OPENAI_ENV_VARS = Object.freeze(["OPENAI_API_KEY"]);
export const QDRANT_ENV_VARS = Object.freeze(["QDRANT_URL", "QDRANT_API_KEY"]);

/**
 * Check that every named variable is set to a non-blank value.
 * Pure function (no file access), so it can be tested on its own.
 *
 * @param {Record<string, string | undefined>} vars - Usually `process.env`.
 * @param {readonly string[]} names - Variables to require.
 * @param {string} purpose - What they are for, used in the error message (e.g. "OpenAI embeddings").
 * @returns {Record<string, string>} The named variables, trimmed.
 * @throws {Error} One error that names every missing variable (never their values).
 */
export function requireVars(vars, names, purpose) {
    const missing = names.filter((name) => !vars[name] || vars[name].trim() === "");
    if (missing.length > 0) {
        throw new Error(
            `Missing environment variable(s) for ${purpose}: ${missing.join(", ")}. ` +
            `Set them in ${ENV_FILE} (copy .env.example to start) or in your shell.`
        );
    }
    return Object.fromEntries(names.map((name) => [name, vars[name].trim()]));
}

let dotenvLoaded = false;

/** Load the project's .env once. Variables already set in the shell win. A missing .env is fine. */
function loadDotEnv() {
    if (!dotenvLoaded) {
        dotenv.config({path: ENV_FILE, quiet: true});
        dotenvLoaded = true;
    }
}

/**
 * Variables for the OpenAI embeddings provider. Called lazily, right before the first embedding call.
 * @returns {{ OPENAI_API_KEY: string }}
 */
export function getOpenAIEnv() {
    loadDotEnv();
    return /** @type {{ OPENAI_API_KEY: string }} */ (requireVars(process.env, OPENAI_ENV_VARS, "OpenAI embeddings"));
}

/**
 * Variables for Qdrant Cloud.
 * @returns {{ QDRANT_URL: string, QDRANT_API_KEY: string }}
 */
export function getQdrantEnv() {
    loadDotEnv();
    return /** @type {{ QDRANT_URL: string, QDRANT_API_KEY: string }} */ (requireVars(process.env, QDRANT_ENV_VARS, "Qdrant"));
}

/**
 * Ollama server URL: `OLLAMA_HOST` from the shell or .env, else http://127.0.0.1:11434. Not a secret.
 * @returns {string}
 */
export function getOllamaHost() {
    loadDotEnv();
    const host = process.env.OLLAMA_HOST?.trim();
    if (!host) return OLLAMA_HOST_DEFAULT;
    // Ollama's own CLI accepts "127.0.0.1:11434" without a scheme; the HTTP client needs one.
    return /^https?:\/\//.test(host) ? host.replace(/\/+$/, "") : `http://${host.replace(/\/+$/, "")}`;
}
