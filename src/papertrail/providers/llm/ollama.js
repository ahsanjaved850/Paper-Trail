import {Ollama} from "ollama";
import {z} from "zod";
import {
    CHAT_MODEL,
    LLM_JSON_RETRIES,
    LLM_OPTIONS,
    LLM_THINK,
    LLM_TIMEOUT_MS,
    OLLAMA_KEEP_ALIVE,
} from "../../config.js";
import {getOllamaHost} from "../../env.js";

// LLMProvider backed by a local Ollama server (PRD C4, C5). Answers, the judge and query rewriting all go
// through this one module; pipeline code gets it from providers/llm/index.js and never imports `ollama`.
// Local calls cost nothing, but they are slow, so every call has a timeout and returns its timings.

/** Error code on the error thrown when the model's output is still not valid JSON after the retries. */
export const LLM_INVALID_JSON = "LLM_INVALID_JSON";
/** Error code on the error thrown when one call exceeds the timeout. */
export const LLM_TIMEOUT = "LLM_TIMEOUT";

/**
 * A fetch that aborts each request after `timeoutMs` (keeping any signal the caller passed).
 * The Ollama client takes a custom fetch, so this is how a stuck call is really cancelled.
 * @param {number} timeoutMs
 * @param {typeof fetch} [baseFetch]
 * @returns {typeof fetch}
 */
export function fetchWithTimeout(timeoutMs, baseFetch = fetch) {
    return /** @type {typeof fetch} */ ((input, init = {}) => {
        const timeout = AbortSignal.timeout(timeoutMs);
        const signal = init.signal ? AbortSignal.any([init.signal, timeout]) : timeout;
        return baseFetch(input, {...init, signal});
    });
}

/**
 * Convert a zod schema to the JSON schema Ollama's `format` takes. A plain object is assumed to be a JSON
 * schema already and is returned as is.
 * @param {object | undefined} format
 * @returns {{ jsonSchema: object | undefined, zodSchema: import("zod").ZodType | null }}
 */
export function resolveFormat(format) {
    if (!format) return {jsonSchema: undefined, zodSchema: null};
    if (format instanceof z.ZodType) {
        const {$schema, ...jsonSchema} = /** @type {Record<string, unknown>} */ (z.toJSONSchema(format));
        return {jsonSchema, zodSchema: format};
    }
    return {jsonSchema: format, zodSchema: null};
}

/** Ollama reports durations in nanoseconds; traces use milliseconds (1 decimal). */
function nsToMs(ns) {
    return Number.isFinite(ns) ? Math.round(ns / 1e5) / 10 : 0;
}

/** "qwen3:8b" stays as is; a bare "llama3" means "llama3:latest", as in the Ollama CLI. */
function withTag(model) {
    return model.includes(":") ? model : `${model}:latest`;
}

/** True when the error means the server could not be reached at all (refused, DNS, reset). */
function isConnectionError(err) {
    if (!(err instanceof Error)) return false;
    const code = /** @type {any} */ (err).cause?.code ?? /** @type {any} */ (err).code;
    return err.message === "fetch failed" ||
        ["ECONNREFUSED", "ECONNRESET", "ENOTFOUND", "EHOSTUNREACH", "EAI_AGAIN"].includes(code);
}

/** True when the error comes from an aborted or timed-out fetch. */
function isTimeoutError(err) {
    return err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError");
}

/**
 * Check that the model output is valid JSON and, when a zod schema was given, that it matches it.
 * @param {string} text
 * @param {import("zod").ZodType | null} zodSchema
 * @returns {string | null} null if valid, otherwise why not.
 */
function jsonProblem(text, zodSchema) {
    let parsed;
    try {
        parsed = JSON.parse(text);
    } catch (err) {
        return `not valid JSON (${err instanceof Error ? err.message : err})`;
    }
    if (zodSchema) {
        const result = zodSchema.safeParse(parsed);
        if (!result.success) return `JSON does not match the schema (${result.error.issues.map((i) => `${i.path.join(".") || "(root)"}: ${i.message}`).join("; ")})`;
    }
    return null;
}

/**
 * Create an Ollama LLMProvider.
 *
 * @param {object} [opts]
 * @param {string} [opts.host] - Defaults to OLLAMA_HOST from the environment, else http://127.0.0.1:11434.
 * @param {string} [opts.model] - Default model tag; defaults to CHAT_MODEL.
 * @param {Record<string, number>} [opts.options] - Default Ollama options; defaults to LLM_OPTIONS (pass JUDGE_OPTIONS for the judge).
 * @param {number} [opts.timeoutMs] - Per-call timeout; defaults to LLM_TIMEOUT_MS.
 * @param {number} [opts.jsonRetries] - Extra attempts when structured output is invalid; defaults to LLM_JSON_RETRIES.
 * @param {{ list: () => Promise<any>, chat: (req: any) => Promise<any> }} [opts.client] - Injected client (tests).
 * @param {{ warn: (...args: any[]) => void }} [opts.logger] - Where warnings go; defaults to console.
 * @returns {import("../../types.js").LLMProvider & { host: string }}
 */
export function createOllamaProvider({
    host = getOllamaHost(),
    model = CHAT_MODEL,
    options = LLM_OPTIONS,
    timeoutMs = LLM_TIMEOUT_MS,
    jsonRetries = LLM_JSON_RETRIES,
    client,
    logger = console,
} = {}) {
    const ollama = client ?? new Ollama({host, fetch: fetchWithTimeout(timeoutMs)});
    const unreachable = (cause) => new Error(`Ollama not reachable at ${host}`, {cause});

    async function health() {
        let listed;
        try {
            listed = await ollama.list();
        } catch (err) {
            throw unreachable(err);
        }
        const wanted = withTag(model);
        const pulled = (listed?.models ?? []).some((m) => withTag(m.name ?? m.model ?? "") === wanted || withTag(m.model ?? "") === wanted);
        if (!pulled) {
            throw new Error(`Model ${model} is not pulled on the Ollama server at ${host}. Run: ollama pull ${model}`);
        }
    }

    /**
     * @param {import("../../types.js").LLMRequest} req
     * @returns {Promise<import("../../types.js").LLMResult>}
     */
    async function generate(req) {
        const callModel = req.model ?? model;
        const callOptions = {...options, ...req.options};
        const {jsonSchema, zodSchema} = resolveFormat(req.format);
        const messages = [{role: "system", content: req.system}, ...req.messages];
        const attempts = jsonSchema ? 1 + jsonRetries : 1;

        let lastProblem = "";
        for (let attempt = 1; attempt <= attempts; attempt++) {
            let res;
            try {
                res = await ollama.chat({
                    model: callModel,
                    messages,
                    format: jsonSchema,
                    options: callOptions,
                    think: LLM_THINK,
                    keep_alive: req.keepAlive ?? OLLAMA_KEEP_ALIVE,
                    stream: false,
                });
            } catch (err) {
                if (isTimeoutError(err)) {
                    throw Object.assign(new Error(`Ollama call to ${callModel} timed out after ${timeoutMs} ms`, {cause: err}), {code: LLM_TIMEOUT});
                }
                if (isConnectionError(err)) throw unreachable(err);
                throw err;
            }

            const promptTokens = res.prompt_eval_count ?? 0;
            if (callOptions.num_ctx && promptTokens >= callOptions.num_ctx) {
                logger.warn(`Ollama prompt used ${promptTokens} tokens, at or above num_ctx ${callOptions.num_ctx}: the prompt was probably truncated.`);
            }

            const text = res.message?.content ?? "";
            if (jsonSchema) {
                const problem = jsonProblem(text, zodSchema);
                if (problem) {
                    lastProblem = problem;
                    continue; // retry: same request; temperature 0 with a seed may repeat itself, but it is cheap to try
                }
            }

            return {
                text,
                model: res.model ?? callModel,
                usage: {promptTokens, outputTokens: res.eval_count ?? 0},
                timings: {
                    totalMs: nsToMs(res.total_duration),
                    loadMs: nsToMs(res.load_duration),
                    prefillMs: nsToMs(res.prompt_eval_duration),
                    genMs: nsToMs(res.eval_duration),
                },
            };
        }
        throw Object.assign(
            new Error(`Ollama model ${callModel} returned invalid structured output after ${attempts} attempt(s): ${lastProblem}`),
            {code: LLM_INVALID_JSON},
        );
    }

    return {id: "ollama", model, host, health, generate};
}
