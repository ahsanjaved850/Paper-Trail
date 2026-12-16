import {API_BODY_LIMIT_BYTES} from "../config.js";
import {LLM_INVALID_JSON} from "../providers/llm/index.js";
import {RERANKER_LOAD_FAILED, RERANKER_MODEL_MISSING} from "../providers/rerank/index.js";

// API errors (STEP3_PLAN "The API contract", SYSTEM_DESIGN §8): the ApiError body builders, the mapping from
// any thrown error to an ApiErrorCode and HTTP status, provider tagging, and secret redaction. No I/O.
//
// Mapping (classifyError), first match wins:
//   1. ApiFailure (thrown by the routes and the ask queue)        → its own code
//   2. Fastify request errors: schema validation, bad JSON, empty  → BAD_REQUEST (an unsupported media type is
//      body, unsupported media type, bad content-length               a 415 in Fastify; the contract says 400)
//      body over the limit                                          → PAYLOAD_TOO_LARGE
//      a malformed URL or an over-long path parameter (frameworkErrors) → BAD_REQUEST
//   3. A reranker load error anywhere in the cause chain            → RERANKER_UNAVAILABLE
//      (RERANKER_LOAD_FAILED, or its cause RERANKER_MODEL_MISSING)
//   4. The provider tag of the first tagged error in the chain (the app wraps the LLM, Qdrant and the reranker
//      with withProviderErrors, so an error says where it came from, not what its message looks like):
//        "ollama"   → OLLAMA_UNAVAILABLE (down, model not pulled, timeout), except LLM_INVALID_JSON → INTERNAL
//        "qdrant"   → QDRANT_UNAVAILABLE (unreachable, collection missing, any client error)
//        "reranker" → RERANKER_UNAVAILABLE
//   5. Any other untagged error with its own 4xx statusCode (static files: forbidden path, bad Range)
//      → NOT_FOUND for 403/404, PAYLOAD_TOO_LARGE for 413, else BAD_REQUEST
//   6. Untagged errors with the providers' documented messages (an injected ask() that bypasses the wrappers):
//      "Ollama not reachable at …", "Model … is not pulled on the Ollama server …" → OLLAMA_UNAVAILABLE;
//      `Qdrant collection "…" not found` and the Qdrant client's own error classes → QDRANT_UNAVAILABLE
//   7. Anything else → INTERNAL
//
// Messages: a client sees a fixed sentence per code, never the error's own text. BAD_REQUEST and NOT_FOUND
// texts are written by the API itself (ApiFailure, requestErrorMessage). Every message still passes through redactSecrets(). The
// details (redacted) go only to the log, through errorForLog().

/** @typedef {import("../types.js").ApiErrorCode} ApiErrorCode */
/** @typedef {import("../types.js").ApiError} ApiError */
/** @typedef {"ollama" | "qdrant" | "reranker"} ProviderName */

/** HTTP status of every ApiErrorCode (types.js ApiErrorCode). */
export const API_ERROR_STATUS = Object.freeze(/** @type {Record<ApiErrorCode, number>} */ ({
    BAD_REQUEST: 400,
    NOT_FOUND: 404,
    PAYLOAD_TOO_LARGE: 413,
    INTERNAL: 500,
    OLLAMA_UNAVAILABLE: 503,
    QDRANT_UNAVAILABLE: 503,
    RERANKER_UNAVAILABLE: 503,
    BUSY: 503,
}));

/** What a client is told for each code when the API has no more specific (safe) sentence of its own. */
export const SAFE_MESSAGES = Object.freeze(/** @type {Record<ApiErrorCode, string>} */ ({
    BAD_REQUEST: "The request is not valid.",
    NOT_FOUND: "Not found.",
    PAYLOAD_TOO_LARGE: `The request body is larger than ${API_BODY_LIMIT_BYTES} bytes.`,
    INTERNAL: "Something went wrong while answering. The details are in the server log.",
    OLLAMA_UNAVAILABLE: "The local answer model is not available. Check that Ollama is running and the model is pulled.",
    QDRANT_UNAVAILABLE: "The vector database (Qdrant) is not reachable, or the collection is missing.",
    RERANKER_UNAVAILABLE: "The reranker model could not be loaded. Run `npm run models:download`.",
    BUSY: "The server is answering other questions. Try again in a moment.",
}));

/** Longest client-facing message; longer texts are cut (they come from validation, never from providers). */
const MAX_MESSAGE_CHARS = 300;

/** Marks an error with the provider whose call threw it (non-enumerable, so it never reaches a response). */
export const PROVIDER_TAG = Symbol.for("papertrail.provider");

/**
 * An error the API raises on purpose, with its ApiErrorCode. Its message is written by the API and is safe to
 * show (it is still redacted on the way out).
 */
export class ApiFailure extends Error {
    /**
     * @param {ApiErrorCode} apiCode
     * @param {string} [message] - Default SAFE_MESSAGES[apiCode].
     * @param {{ cause?: unknown }} [opts]
     */
    constructor(apiCode, message, opts) {
        super(message ?? SAFE_MESSAGES[apiCode], opts);
        this.name = "ApiFailure";
        /** @type {ApiErrorCode} */
        this.apiCode = apiCode;
        this.statusCode = API_ERROR_STATUS[apiCode];
    }
}

// ---------------------------------------------------------------------------------------------------------
// Redaction
// ---------------------------------------------------------------------------------------------------------

/** Key-like strings and credentials, each with its replacement (SYSTEM_DESIGN §12: never in logs or responses). */
const SECRET_PATTERNS = Object.freeze([
    // OpenAI-style keys: sk-…, sk-proj-…
    [/\bsk-[A-Za-z0-9_-]{6,}/g, "sk-[REDACTED]"],
    // JWTs and JWT-shaped API keys (base64url JSON header "eyJ…", optionally with payload and signature)
    [/\beyJ[A-Za-z0-9_-]{4,}(?:\.[A-Za-z0-9_-]*){0,2}/g, "[REDACTED]"],
    // key=value / key: value / "key":"value" / 'key': 'value' for credential-like names, also with a prefix
    // (QDRANT_API_KEY=…, client_secret=…) and an auth scheme (Authorization: Basic …)
    [/(?<![A-Za-z0-9])(api[_-]?key|apikey|access[_-]?token|secret|password|passwd|authorization)(['"]?\s*[=:]\s*['"]?(?:(?:Bearer|Basic|Token)\s+)?)[^\s&"',;]+/gi, "$1$2[REDACTED]"],
    // Bearer tokens on their own
    [/\b(Bearer)\s+[A-Za-z0-9._~+/=-]{8,}/g, "$1 [REDACTED]"],
    // Credentials inside a URL: scheme://user:pass@host. The look-behind gives each run of letters one start,
    // and the bounded repeats keep the scan linear on long attacker-made strings.
    [/(?<![A-Za-z0-9+.-])([a-z][a-z0-9+.-]{0,31}:\/\/)[^\s/@]{1,256}@/gi, "$1[REDACTED]@"],
]);

/**
 * Replace key-like strings and URL credentials with a placeholder.
 * @param {unknown} text
 * @returns {string}
 */
export function redactSecrets(text) {
    let out = typeof text === "string" ? text : String(text);
    for (const [re, replacement] of SECRET_PATTERNS) out = out.replace(/** @type {RegExp} */ (re), /** @type {string} */ (replacement));
    return out;
}

/**
 * Redact every string in a plain value (objects, arrays; at most `depth` levels). Errors are left to
 * errorForLog(); other values pass unchanged.
 * @param {unknown} value
 * @param {number} [depth]
 * @returns {unknown}
 */
export function redactDeep(value, depth = 4) {
    if (typeof value === "string") return redactSecrets(value);
    if (depth <= 0 || value === null || typeof value !== "object" || value instanceof Error) return value;
    if (Array.isArray(value)) return value.map((v) => redactDeep(v, depth - 1));
    const proto = Object.getPrototypeOf(value);
    if (proto !== Object.prototype && proto !== null) return value;
    /** @type {Record<string, unknown>} */
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = redactDeep(v, depth - 1);
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// Provider tagging
// ---------------------------------------------------------------------------------------------------------

/**
 * Mark an error as coming from `provider` (the first tag wins). A thrown non-Error becomes an Error.
 * @param {unknown} err
 * @param {ProviderName} provider
 * @returns {Error}
 */
export function tagError(err, provider) {
    const e = err instanceof Error ? err : new Error(String(err));
    if (/** @type {any} */ (e)[PROVIDER_TAG] === undefined) {
        try {
            Object.defineProperty(e, PROVIDER_TAG, {value: provider, enumerable: false, configurable: true});
        } catch {
            // A frozen error stays untagged; classifyError's message rules still apply.
        }
    }
    return e;
}

/**
 * The provider an error (or one of its causes) was tagged with, or null.
 * @param {unknown} err
 * @returns {ProviderName | null}
 */
export function providerOf(err) {
    for (const e of causeChain(err)) {
        const tag = /** @type {any} */ (e)[PROVIDER_TAG];
        if (tag) return tag;
    }
    return null;
}

/**
 * Wrap a provider (an object, or a function that creates it on first use) so that every error its methods
 * throw or reject with is tagged with `provider`. Properties read through unchanged, so `reranker.model` and
 * `typeof reranker.warmup` still work. A lazy source is created on the first property read; an error from
 * creating it (e.g. a missing QDRANT_URL) is tagged too.
 * @template {object} T
 * @param {T | (() => T)} source
 * @param {ProviderName} provider
 * @returns {T}
 */
export function withProviderErrors(source, provider) {
    const lazy = typeof source === "function";
    /** @type {any} */
    let target = lazy ? null : source;
    const resolve = () => {
        if (target === null) {
            try {
                target = /** @type {() => T} */ (source)();
            } catch (err) {
                throw tagError(err, provider);
            }
        }
        return target;
    };
    /** @param {Function} fn @param {any} self @param {any[]} args */
    const call = (fn, self, args) => {
        let out;
        try {
            out = fn.apply(self, args);
        } catch (err) {
            throw tagError(err, provider);
        }
        if (out && typeof out.then === "function") {
            return out.then(undefined, (/** @type {unknown} */ err) => {
                throw tagError(err, provider);
            });
        }
        return out;
    };
    return /** @type {T} */ (new Proxy(Object.create(null), {
        get(_shadow, prop) {
            // Never create the client just because something checked whether the wrapper is a promise.
            if (prop === "then" && target === null) return undefined;
            const t = resolve();
            const value = Reflect.get(t, prop, t);
            return typeof value === "function" ? (/** @type {any[]} */ ...args) => call(value, t, args) : value;
        },
        has(_shadow, prop) {
            return prop in resolve();
        },
    }));
}

// ---------------------------------------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------------------------------------

/**
 * The error and its causes, outermost first (at most 10, cycles cut).
 * @param {unknown} err
 * @returns {any[]}
 */
export function causeChain(err) {
    const chain = [];
    const seen = new Set();
    let e = /** @type {any} */ (err);
    while (e !== null && typeof e === "object" && !seen.has(e) && chain.length < 10) {
        chain.push(e);
        seen.add(e);
        e = e.cause;
    }
    return chain;
}

/** Errors Fastify raises while routing the URL (they reach the app only through the `frameworkErrors` option). */
const FRAMEWORK_URL_ERRORS = Object.freeze(["FST_ERR_BAD_URL", "FST_ERR_MAX_PARAM_LENGTH", "FST_ERR_ASYNC_CONSTRAINT"]);

/** Messages the Ollama provider documents for "down" and "model not pulled" (providers/llm/ollama.js). */
const OLLAMA_MESSAGE_RE = /^Ollama not reachable at |is not pulled on the Ollama server/;
/** The retrievers' rewrite of a Qdrant 404 (retrieval/dense.js, retrieval/sparse.js). */
const QDRANT_MESSAGE_RE = /^Qdrant collection ".*" not found/;

/**
 * True for an error Fastify raises while reading the request (content-type parser, validation).
 * @param {any} e
 */
function isFastifyRequestError(e) {
    return Boolean(e?.validation) || e?.code === "FST_ERR_VALIDATION"
        || (typeof e?.code === "string" && e.code.startsWith("FST_ERR_CTP_"));
}

/**
 * The ApiErrorCode for any thrown value (see the header for the rules).
 * @param {unknown} err
 * @returns {ApiErrorCode}
 */
export function classifyError(err) {
    const chain = causeChain(err);
    const failure = chain.find((e) => e instanceof ApiFailure);
    if (failure) return failure.apiCode;

    const top = /** @type {any} */ (err);
    if (top?.code === "FST_ERR_CTP_BODY_TOO_LARGE") return "PAYLOAD_TOO_LARGE";
    if (isFastifyRequestError(top) || FRAMEWORK_URL_ERRORS.includes(top?.code)) return "BAD_REQUEST";

    if (chain.some((e) => e.code === RERANKER_LOAD_FAILED || e.code === RERANKER_MODEL_MISSING)) return "RERANKER_UNAVAILABLE";

    const provider = providerOf(err);
    if (provider === "ollama") return chain.some((e) => e.code === LLM_INVALID_JSON) ? "INTERNAL" : "OLLAMA_UNAVAILABLE";
    if (provider === "qdrant") return "QDRANT_UNAVAILABLE";
    if (provider === "reranker") return "RERANKER_UNAVAILABLE";

    // Other client errors that carry their own 4xx status (@fastify/static's forbidden path, @fastify/send's
    // 412/416, a client that aborts mid-body): a 4xx for the client, never a 500 that looks like a server bug.
    const status = typeof top?.statusCode === "number" ? top.statusCode : NaN;
    if (status >= 400 && status < 500) {
        if (status === 404 || status === 403) return "NOT_FOUND";
        if (status === 413) return "PAYLOAD_TOO_LARGE";
        return "BAD_REQUEST";
    }

    for (const e of chain) {
        const message = typeof e.message === "string" ? e.message : "";
        if (OLLAMA_MESSAGE_RE.test(message)) return "OLLAMA_UNAVAILABLE";
        if (QDRANT_MESSAGE_RE.test(message) || (typeof e.name === "string" && e.name.startsWith("QdrantClient"))) return "QDRANT_UNAVAILABLE";
    }
    return "INTERNAL";
}

/**
 * A client-facing sentence for a Fastify request error (validation or body parsing). Built from the schema's
 * own names, never from the request's values.
 * @param {any} err
 * @returns {string}
 */
export function requestErrorMessage(err) {
    const code = err?.code;
    if (code === "FST_ERR_CTP_INVALID_MEDIA_TYPE") return "Send the request body as JSON (Content-Type: application/json).";
    if (code === "FST_ERR_CTP_EMPTY_JSON_BODY") return "The request body is empty; send a JSON object.";
    if (code === "FST_ERR_CTP_INVALID_JSON_BODY" || err instanceof SyntaxError) return "The request body is not valid JSON.";
    if (code === "FST_ERR_CTP_INVALID_CONTENT_LENGTH") return "The Content-Length header does not match the body.";
    if (code === "FST_ERR_BAD_URL" || code === "FST_ERR_MAX_PARAM_LENGTH" || code === "FST_ERR_ASYNC_CONSTRAINT") return "The URL is not valid.";
    const first = Array.isArray(err?.validation) ? err.validation[0] : null;
    if (first) {
        const field = typeof first.instancePath === "string" && first.instancePath !== "" ? first.instancePath.replace(/^\//, "") : null;
        switch (first.keyword) {
            case "required":
                return `The field "${first.params?.missingProperty}" is required.`;
            case "additionalProperties":
                return "The request body has a field the API does not accept.";
            case "type":
                return field ? `The field "${field}" must be a ${first.params?.type}.` : `The request body must be a JSON ${first.params?.type}.`;
            default:
                return field ? `The field "${field}" is not valid.` : SAFE_MESSAGES.BAD_REQUEST;
        }
    }
    return SAFE_MESSAGES.BAD_REQUEST;
}

/**
 * @param {string} message
 * @returns {string}
 */
function clientMessage(message) {
    const safe = redactSecrets(message);
    return safe.length > MAX_MESSAGE_CHARS ? `${safe.slice(0, MAX_MESSAGE_CHARS - 1)}…` : safe;
}

/**
 * An ApiError body.
 * @param {ApiErrorCode} code
 * @param {string} [message] - Default SAFE_MESSAGES[code]. Redacted and cut to MAX_MESSAGE_CHARS.
 * @returns {ApiError}
 */
export function apiErrorBody(code, message) {
    return {error: {code, message: clientMessage(message ?? SAFE_MESSAGES[code])}};
}

/**
 * The HTTP status and ApiError body for any thrown value.
 * @param {unknown} err
 * @returns {{ statusCode: number, code: ApiErrorCode, body: ApiError }}
 */
export function toApiError(err) {
    const code = classifyError(err);
    const failure = causeChain(err).find((e) => e instanceof ApiFailure);
    /** @type {string} */
    let message;
    if (failure) message = failure.message;
    else if (code === "BAD_REQUEST") message = requestErrorMessage(err);
    else message = SAFE_MESSAGES[code];
    return {statusCode: API_ERROR_STATUS[code], code, body: apiErrorBody(code, message)};
}

/**
 * A redacted, log-safe description of an error and its causes (the pino `err` serializer uses it too).
 * @param {unknown} err
 * @returns {{ type: string, message: string, code?: string, provider?: string, detail?: string, stack?: string, causes?: Array<{ type: string, message: string, code?: string }> }}
 */
export function errorForLog(err) {
    const [top, ...rest] = causeChain(err);
    if (!top) return {type: typeof err, message: redactSecrets(String(err))};
    /** @param {any} e */
    const brief = (e) => {
        /** @type {{ type: string, message: string, code?: string }} */
        const out = {type: typeof e.name === "string" ? e.name : "Error", message: redactSecrets(typeof e.message === "string" ? e.message : String(e))};
        if (typeof e.code === "string" || typeof e.code === "number") out.code = String(e.code);
        return out;
    };
    /** @type {ReturnType<typeof errorForLog>} */
    const out = brief(top);
    const provider = providerOf(err);
    if (provider) out.provider = provider;
    const detail = top?.data?.status?.error; // the Qdrant client's reason (store/qdrantStore.js describeError)
    if (typeof detail === "string" && detail !== "") out.detail = redactSecrets(detail);
    if (typeof top.stack === "string") out.stack = redactSecrets(top.stack);
    if (rest.length) out.causes = rest.map(brief);
    return out;
}
