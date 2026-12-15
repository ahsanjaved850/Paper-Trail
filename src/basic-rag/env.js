import path from "node:path";
import dotenv from "dotenv";
import {PROJECT_ROOT} from "./config.js";

/** Variables the pipeline needs. All are required. */
export const REQUIRED_ENV_VARS = ["OPENAI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY"];

/** The project's .env file, found from this file's location so it loads from any working directory. */
export const ENV_FILE = path.join(PROJECT_ROOT, ".env");

/**
 * Check that every required variable is set to a non-blank value.
 * Pure function (no file access), so it can be tested on its own.
 *
 * @param {Record<string, string | undefined>} vars - Usually `process.env`.
 * @returns {{ OPENAI_API_KEY: string, QDRANT_URL: string, QDRANT_API_KEY: string }}
 * @throws {Error} One error that names every missing variable.
 */
export function validateEnv(vars) {
    const missing = REQUIRED_ENV_VARS.filter((name) => !vars[name] || vars[name].trim() === "");
    if (missing.length > 0) {
        throw new Error(
            `Missing required environment variable(s): ${missing.join(", ")}. ` +
            `Set them in ${ENV_FILE} (copy .env.example to start) or in your shell.`
        );
    }
    return {
        OPENAI_API_KEY: vars.OPENAI_API_KEY,
        QDRANT_URL: vars.QDRANT_URL,
        QDRANT_API_KEY: vars.QDRANT_API_KEY,
    };
}

let cachedEnv = null;

/**
 * Load the project's .env (once) and return the validated variables.
 * Variables already set in the shell win over values in .env.
 * Called lazily by clients.js, so importing this module has no side effects.
 *
 * @returns {{ OPENAI_API_KEY: string, QDRANT_URL: string, QDRANT_API_KEY: string }}
 */
export function getEnv() {
    if (!cachedEnv) {
        // A missing .env is fine here: validateEnv reports exactly which variables are absent.
        dotenv.config({path: ENV_FILE, quiet: true});
        cachedEnv = validateEnv(process.env);
    }
    return cachedEnv;
}
