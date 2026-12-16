import Fastify, {LogController} from "fastify";
import fastifyStatic from "@fastify/static";
import {
    API_BODY_LIMIT_BYTES,
    API_QUESTION_MAX_CHARS,
    CHAT_MODEL,
    HEALTH_CHECK_TIMEOUT_MS,
    LLM_TIMEOUT_MS,
    LOG_LEVEL,
    LOG_QUESTIONS,
    MODELS_DIR,
    PUBLIC_DIR,
    RETRIEVAL_CONFIG,
} from "../config.js";
import {getQdrant} from "../clients.js";
import {arxivAbsUrl} from "../citations.js";
import {RETRIEVAL_CONFIGS, ask as pipelineAsk, resolveConfig} from "../pipeline.js";
import {createLLMProvider} from "../providers/llm/index.js";
import {getReranker, missingModelFiles as realMissingModelFiles} from "../providers/rerank/index.js";
import {ApiFailure, apiErrorBody, errorForLog, redactDeep, redactSecrets, toApiError, withProviderErrors} from "./errors.js";

// The HTTP API (STEP3_PLAN "The API contract", SYSTEM_DESIGN §8, §12) around the same ask() the CLI and the
// eval use. buildApp() returns a Fastify instance that is not listening (serve.js listens; tests use inject()).
//
//   POST /api/ask         {question, config?} → AskResponse        (one ask at a time, see createAskQueue)
//   GET  /api/chunks/:id  ChunkView from the default config's collection
//   GET  /api/configs     ConfigList
//   GET  /healthz         HealthStatus (200 when every check passes, else 503 with the same body)
//   GET  /*               the web page, from PUBLIC_DIR
//
// Providers: `deps` injects ask() and the pipeline's collaborators (llm, qdrant, embedder, reranker, rewriter,
// bm25Index, now) so tests run on fakes. The real defaults are created on first use, not here and not at import:
// importing this module or calling buildApp() needs no key, opens no connection and loads no model. The LLM,
// Qdrant and the reranker are wrapped by withProviderErrors, so a failure maps to its 503 code by where it came
// from (errors.js).
//
// Logging (pino through Fastify): Fastify's per-request lines are off. Each answered ask logs one `info` line,
// msg "ask", with the trace's ids, every timing, token counts and retrieval outcome; the question text only when
// LOG_QUESTIONS is true. 5xx errors log the (redacted) error; every 4xx logs only the code, status and route
// pattern (null for unknown routes and malformed URLs), never the raw URL. A queued ask whose client has
// disconnected is skipped, never run. Every
// string that reaches the log passes through redactSecrets (a logMethod hook and the `err` serializer), and
// the authorization, cookie and API-key headers are redacted by path.

/** @typedef {import("../types.js").AskRequest} AskRequest */
/** @typedef {import("../types.js").AskResponse} AskResponse */
/** @typedef {import("../types.js").AnswerResult} AnswerResult */
/** @typedef {import("../types.js").ChunkView} ChunkView */
/** @typedef {import("../types.js").ConfigList} ConfigList */
/** @typedef {import("../types.js").HealthStatus} HealthStatus */
/** @typedef {import("../types.js").Citation} Citation */
/** @typedef {import("../types.js").Trace} Trace */
/** @typedef {import("../types.js").RetrievalConfigId} RetrievalConfigId */
/** @typedef {import("../pipeline.js").PipelineDeps} PipelineDeps */

/**
 * Longest path parameter the router matches. Fastify's default (100) sends a longer chunk id to the static
 * wildcard (a 404); with this, any id a client can realistically send reaches the handler's UUID check (400).
 */
const MAX_PARAM_LENGTH = 8192;

/** Chunk ids are UUID-formatted sha256 hashes (prepareChunks.chunkIdFor): 8-4-4-4-12 hex, no version bits. */
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** POST /api/ask body schema. Types only: trimming, length and the config id are checked in the handler. */
const ASK_BODY_SCHEMA = Object.freeze({
    type: "object",
    required: ["question"],
    additionalProperties: false,
    properties: {
        question: {type: "string"},
        config: {type: "string"},
    },
});

/**
 * @typedef {object} AppDeps
 * @property {typeof pipelineAsk} [ask] - Default: pipeline.ask.
 * @property {PipelineDeps["llm"]} [llm] - Default: createLLMProvider() on first use.
 * @property {any} [qdrant] - Default: the shared Qdrant client (clients.getQdrant) on first use.
 * @property {PipelineDeps["embedder"]} [embedder] - Default: the pipeline's (getEmbeddingProvider).
 * @property {PipelineDeps["reranker"]} [reranker] - Default: getReranker() (the model loads on first rerank or warmup).
 * @property {PipelineDeps["rewriter"]} [rewriter] - Default: the pipeline's (R4 only).
 * @property {PipelineDeps["bm25Index"]} [bm25Index] - Default: the pipeline's (R1m, R2 only).
 * @property {PipelineDeps["now"]} [now] - Millisecond clock for ask() timings.
 * @property {object | boolean} [logger] - pino options merged over the defaults (e.g. `{stream}` in tests), or false.
 * @property {RetrievalConfigId} [defaultConfig] - Default RETRIEVAL_CONFIG.
 * @property {boolean} [logQuestions] - Default LOG_QUESTIONS.
 * @property {number} [queueTimeoutMs] - Longest wait behind other asks before 503 BUSY. Default LLM_TIMEOUT_MS.
 * @property {number} [healthTimeoutMs] - Per /healthz check. Default 3000 ms.
 * @property {typeof realMissingModelFiles} [missingModelFiles] - The reranker's on-disk check (tests fake it).
 * @property {string | false} [publicDir] - Static root; false serves no page. Default PUBLIC_DIR.
 */

/**
 * A FIFO queue that runs one job at a time (qwen and the reranker share 16 GB). A job that has not started
 * within `timeoutMs` is dropped (never run) and rejects with ApiFailure BUSY.
 * @param {{ timeoutMs: number }} opts
 */
export function createAskQueue({timeoutMs}) {
    /** @type {Array<{ fn: () => Promise<any>, resolve: (v: any) => void, reject: (e: unknown) => void, timer: ReturnType<typeof setTimeout> | null }>} */
    const waiting = [];
    let running = false;

    function next() {
        if (running) return;
        const job = waiting.shift();
        if (!job) return;
        if (job.timer) clearTimeout(job.timer);
        running = true;
        Promise.resolve()
            .then(job.fn)
            .then(job.resolve, job.reject)
            .finally(() => {
                running = false;
                next();
            });
    }

    return {
        /**
         * @template T
         * @param {() => Promise<T>} fn
         * @returns {Promise<T>}
         */
        run(fn) {
            return new Promise((resolve, reject) => {
                const job = {fn, resolve, reject, timer: null};
                if (running || waiting.length > 0) {
                    job.timer = setTimeout(() => {
                        const i = waiting.indexOf(job);
                        if (i === -1) return;
                        waiting.splice(i, 1);
                        reject(new ApiFailure("BUSY", `The server is answering another question and this one waited more than ${Math.round(timeoutMs / 1000)} s. Try again in a moment.`));
                    }, timeoutMs);
                    job.timer.unref?.();
                }
                waiting.push(job);
                next();
            });
        },
        /** Jobs running or waiting. */
        get size() {
            return waiting.length + (running ? 1 : 0);
        },
    };
}

/**
 * Run `fn` with a time limit.
 * @template T
 * @param {() => Promise<T>} fn
 * @param {number} ms
 * @returns {Promise<T>}
 */
async function withTimeout(fn, ms) {
    /** @type {ReturnType<typeof setTimeout> | undefined} */
    let timer;
    try {
        return await Promise.race([
            Promise.resolve().then(fn),
            new Promise((_resolve, reject) => {
                timer = setTimeout(() => reject(new Error(`timed out after ${ms} ms`)), ms);
            }),
        ]);
    } finally {
        clearTimeout(timer);
    }
}

/**
 * @param {unknown} value
 * @returns {number}
 */
function num(value) {
    return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

/**
 * Only the Citation fields of types.js (no chunk text, whatever ask() returned).
 * @param {Citation} c
 * @returns {Citation}
 */
function toCitation(c) {
    return {
        n: c.n,
        chunkId: c.chunkId,
        paperId: c.paperId,
        title: c.title,
        section: c.section,
        pageStart: c.pageStart,
        pageEnd: c.pageEnd,
        score: c.score,
        absUrl: c.absUrl,
    };
}

/**
 * Map ask()'s result and trace to the AskResponse of the API contract.
 * @param {AnswerResult} result
 * @returns {AskResponse}
 */
export function toAskResponse(result) {
    const trace = result.trace;
    const t = trace.timings_ms;
    return {
        answer: result.answer,
        citations: (result.citations ?? []).map(toCitation),
        refused: result.refused,
        refusedBy: trace.retrieval?.refused_by ?? null,
        config: trace.config,
        configHash: trace.configHash,
        traceId: trace.traceId,
        timings: {
            embed_ms: num(t.embed),
            retrieve_ms: num(t.retrieve),
            rerank_ms: num(t.rerank),
            rewrite_ms: num(t.rewrite),
            llm_ms: num(t.llm_prefill) + num(t.llm_gen),
            total_ms: num(t.total),
        },
        usage: {prompt_tokens: num(trace.tokens?.prompt), output_tokens: num(trace.tokens?.output)},
    };
}

/**
 * The one structured log line per ask (SYSTEM_DESIGN §12).
 * @param {Trace} trace
 * @param {{ queueMs: number, question?: string }} extra
 */
export function askLogLine(trace, {queueMs, question}) {
    const t = trace.timings_ms;
    const r = trace.retrieval;
    return {
        traceId: trace.traceId,
        config: trace.config,
        configHash: trace.configHash,
        timings_ms: {
            embed: num(t.embed),
            retrieve: num(t.retrieve),
            rerank: num(t.rerank),
            rewrite: num(t.rewrite),
            llm_prefill: num(t.llm_prefill),
            llm_gen: num(t.llm_gen),
            total: num(t.total),
        },
        queue_ms: queueMs,
        tokens: {prompt: num(trace.tokens?.prompt), output: num(trace.tokens?.output), embed_query: num(trace.tokens?.embed_query)},
        refused: r.refused,
        refused_by: r.refused_by ?? null,
        llm_called: r.llm_called,
        candidates: r.candidates,
        final: r.final,
        invalid_citations: r.invalid_citations,
        models: trace.models,
        ...(question !== undefined ? {question: redactSecrets(question)} : {}),
    };
}

/**
 * ChunkView from a Qdrant payload; absUrl is always rebuilt from the paperId.
 * @param {any} payload
 * @param {string} id
 * @returns {ChunkView}
 */
export function toChunkView(payload, id) {
    return {
        chunkId: typeof payload.chunkId === "string" ? payload.chunkId : id,
        paperId: payload.paperId,
        arxivId: payload.arxivId,
        title: payload.title,
        year: payload.year,
        section: payload.section ?? "",
        pageStart: payload.pageStart,
        pageEnd: payload.pageEnd,
        text: payload.text,
        absUrl: arxivAbsUrl(payload.paperId),
    };
}

/**
 * pino options: level, no hostname, header redaction, and secret redaction for every string logged.
 * @param {object | boolean | undefined} override
 */
function loggerOptions(override) {
    if (override === false) return false;
    return {
        level: LOG_LEVEL,
        // pino adds os.hostname() to every line by default; machine names often carry a person's name, so the
        // log keeps only the pid.
        base: {pid: process.pid},
        redact: {
            paths: ["req.headers.authorization", "req.headers.cookie", 'req.headers["api-key"]', 'req.headers["x-api-key"]'],
            censor: "[REDACTED]",
        },
        serializers: {err: errorForLog},
        hooks: {
            /** @this {any} @param {any[]} args @param {Function} method */
            logMethod(args, method) {
                return method.apply(this, args.map((a) => redactDeep(a)));
            },
        },
        ...(override && typeof override === "object" ? override : {}),
    };
}

/**
 * Build the API. Does not listen.
 * @param {AppDeps} [deps]
 */
export function buildApp(deps = {}) {
    const askFn = deps.ask ?? pipelineAsk;
    const defaultConfig = deps.defaultConfig ?? /** @type {RetrievalConfigId} */ (RETRIEVAL_CONFIG);
    const defaultResolved = resolveConfig(defaultConfig); // throws now for an unknown RETRIEVAL_CONFIG
    const collection = defaultResolved.collection;
    const logQuestions = deps.logQuestions ?? LOG_QUESTIONS;
    const healthTimeoutMs = deps.healthTimeoutMs ?? HEALTH_CHECK_TIMEOUT_MS;
    const missingModelFiles = deps.missingModelFiles ?? realMissingModelFiles;
    const publicDir = deps.publicDir ?? PUBLIC_DIR;
    const configIds = /** @type {RetrievalConfigId[]} */ (Object.keys(RETRIEVAL_CONFIGS));
    const queue = createAskQueue({timeoutMs: deps.queueTimeoutMs ?? LLM_TIMEOUT_MS});

    // Created on first use and tagged, so their failures map to OLLAMA_/QDRANT_/RERANKER_UNAVAILABLE.
    const llm = withProviderErrors(deps.llm ?? (() => createLLMProvider()), "ollama");
    const qdrant = withProviderErrors(deps.qdrant ?? (() => getQdrant()), "qdrant");
    const reranker = withProviderErrors(deps.reranker ?? (() => getReranker()), "reranker");
    /** @type {PipelineDeps} */
    const pipelineDeps = {llm, qdrant, reranker};
    for (const key of /** @type {const} */ (["embedder", "rewriter", "bm25Index", "now"])) {
        if (deps[key] !== undefined) pipelineDeps[key] = /** @type {any} */ (deps[key]);
    }

    const app = Fastify({
        logger: /** @type {any} */ (loggerOptions(deps.logger)),
        // No "incoming request" / "request completed" lines: the API logs one line per ask itself.
        logController: new LogController({disableRequestLogging: true}),
        bodyLimit: API_BODY_LIMIT_BYTES,
        // Fastify's default Ajv removes unknown fields and coerces types; the contract wants both to be a 400.
        ajv: {customOptions: {removeAdditional: false, coerceTypes: false}},
        routerOptions: {maxParamLength: MAX_PARAM_LENGTH},
        // A malformed URL (bad %-escape) or an over-long parameter: Fastify answers these itself, with its own body
        // that repeats the raw path, unless this hook is set. Answer with an ApiError instead, never echoing the URL.
        frameworkErrors: (err, request, reply) => {
            const {statusCode, code, body} = toApiError(err);
            request.log.info({code, statusCode, route: null}, "request rejected");
            return /** @type {any} */ (reply).code(statusCode).send(body);
        },
    });

    app.setErrorHandler((err, request, reply) => {
        const {statusCode, code, body} = toApiError(err);
        const route = request.routeOptions?.url ?? null; // the pattern, never the raw URL (it may hold user text)
        if (statusCode >= 500) request.log.error({err, code, route}, "request failed");
        else request.log.info({code, statusCode, route}, "request rejected");
        return reply.code(statusCode).send(body);
    });

    app.setNotFoundHandler((request, reply) => {
        request.log.info({code: "NOT_FOUND", statusCode: 404, route: null}, "request rejected"); // never the raw URL
        return reply.code(404).send(apiErrorBody("NOT_FOUND"));
    });

    app.post("/api/ask", {schema: {body: ASK_BODY_SCHEMA}}, async (request, reply) => {
        const body = /** @type {AskRequest} */ (request.body);
        const question = body.question.trim();
        if (question === "") throw new ApiFailure("BAD_REQUEST", "The question is empty.");
        if (question.length > API_QUESTION_MAX_CHARS) {
            throw new ApiFailure("BAD_REQUEST", `The question is longer than ${API_QUESTION_MAX_CHARS} characters.`);
        }
        const config = body.config ?? defaultConfig;
        if (!Object.hasOwn(RETRIEVAL_CONFIGS, config)) {
            throw new ApiFailure("BAD_REQUEST", `Unknown config. Valid configs: ${configIds.join(", ")}.`);
        }
        const queuedAt = performance.now();
        let queueMs = 0;
        const result = await queue.run(async () => {
            queueMs = Math.round(performance.now() - queuedAt);
            // The client went away while this question waited: skip the paid embedding and the LLM call.
            if (request.raw.socket?.destroyed === true) return null;
            return askFn(question, config, pipelineDeps);
        });
        if (result === null) {
            request.log.info({queue_ms: queueMs}, "ask skipped: client disconnected");
            return reply.code(503).send(apiErrorBody("BUSY", "The request was cancelled before it started."));
        }
        const response = toAskResponse(result);
        request.log.info(askLogLine(result.trace, {queueMs, question: logQuestions ? question : undefined}), "ask");
        return response;
    });

    app.get("/api/chunks/:id", async (request) => {
        const {id: rawId} = /** @type {{ id: string }} */ (request.params);
        if (!UUID_RE.test(rawId)) throw new ApiFailure("BAD_REQUEST", "The chunk id must be a UUID.");
        const id = rawId.toLowerCase();
        const points = await qdrant.retrieve(collection, {ids: [id], with_payload: true, with_vector: false});
        const point = Array.isArray(points) ? points.find((p) => String(p?.id).toLowerCase() === id) : undefined;
        if (!point?.payload || typeof point.payload !== "object") throw new ApiFailure("NOT_FOUND", "No passage with this id.");
        return toChunkView(point.payload, id);
    });

    app.get("/api/configs", async () => {
        /** @type {ConfigList} */
        const list = {default: defaultConfig, configs: configIds.map((id) => ({id, description: RETRIEVAL_CONFIGS[id].description}))};
        return list;
    });

    app.get("/healthz", async (request, reply) => {
        /**
         * @param {string} name
         * @param {() => Promise<unknown>} fn
         * @returns {Promise<boolean>}
         */
        const check = async (name, fn) => {
            try {
                await withTimeout(fn, healthTimeoutMs);
                return true;
            } catch (err) {
                request.log.warn({check: name, err}, "health check failed");
                return false;
            }
        };
        const [ollamaOk, qdrantOk] = await Promise.all([
            check("ollama", () => llm.health()),
            check("qdrant", async () => {
                const res = await qdrant.collectionExists(collection);
                if (!res?.exists) throw new Error(`collection ${collection} does not exist`);
            }),
        ]);
        /** @type {HealthStatus["reranker"]} */
        let rerankerStatus = "not_used";
        if (defaultResolved.reranker) {
            try {
                const missing = missingModelFiles({model: defaultResolved.reranker.model, dtype: defaultResolved.reranker.dtype, cacheDir: MODELS_DIR});
                rerankerStatus = missing.length === 0 ? "ok" : "missing";
            } catch (err) {
                request.log.warn({check: "reranker", err}, "health check failed");
                rerankerStatus = "missing";
            }
        }
        /** @type {HealthStatus} */
        const status = {
            ollama: ollamaOk ? "ok" : "down",
            qdrant: qdrantOk ? "ok" : "down",
            reranker: rerankerStatus,
            model: CHAT_MODEL,
            collection,
            config: defaultConfig,
        };
        const healthy = ollamaOk && qdrantOk && rerankerStatus !== "missing";
        return reply.code(healthy ? 200 : 503).send(status);
    });

    if (publicDir !== false) {
        app.register(fastifyStatic, {root: publicDir, prefix: "/"});
    }

    return app;
}
