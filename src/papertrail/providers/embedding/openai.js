import {countTokens as countCl100kTokens} from "gpt-tokenizer/encoding/cl100k_base";
import {getOpenAI} from "../../clients.js";
import {cacheKey, openCache} from "../../cache.js";
import {
    EMBED_PRICE_PER_1M_USD,
    EMBEDDING_DIM,
    EMBEDDING_MAX_INPUT_TOKENS,
    EMBEDDING_MAX_INPUTS_PER_REQUEST,
    EMBEDDING_MAX_TOKENS_PER_REQUEST,
    EMBEDDING_MODEL,
    SPEND_HARD_STOP_USD,
    SPEND_LEDGER_PATH,
} from "../../config.js";
import {normalizeText} from "../../ingest/normalizeText.js";
import {appendSpend, estimate, priceFor, reserveSpend} from "../../spendGuard.js";

// OpenAI EmbeddingProvider (PRD C5), replacing createEmbeddings.js (deleted in C1).
//
// embed() is the ONLY function in the code base that makes a paid call. For each call it:
//   1. checks the inputs (strings that are not empty after normalisation),
//   2. normalises each text with normalizeText() and looks it up in the embed cache, keyed by
//      (provider, model, dim, normalised text) (PRD §14.7); the normalised text is also what is sent, so a
//      cached vector is always the embedding of exactly its key's text,
//   3. sends only the misses (each distinct text once), in requests of at most
//      EMBEDDING_MAX_INPUTS_PER_REQUEST inputs and EMBEDDING_MAX_TOKENS_PER_REQUEST tokens,
//   4. before each request, refuses to go past today's SPEND_HARD_STOP_USD, counting requests that other
//      concurrent embed() calls have sent but not yet ledgered (reserveSpend),
//   5. after each request, appends one line to .cache/spend.jsonl (tokens from the API's usage field, else
//      our count), re-orders the vectors by their `index`, checks them, and stores them in the cache.
// A call served entirely from the cache still appends one line (inputs 0, tokens 0, $0), so every embed()
// call leaves a trace in the ledger and a second index run visibly costs $0.00.
//
// Nothing here touches the network or needs OPENAI_API_KEY until the first cache miss: the OpenAI client
// is created lazily (clients.js), and tests pass a mock client instead.

/** @typedef {import("../../types.js").EmbeddingProvider} EmbeddingProvider */
/** @typedef {import("../../types.js").CostEstimate} CostEstimate */
/** @typedef {import("../../cache.js").JsonlCache} JsonlCache */

/**
 * EmbeddingProvider plus helpers `index` needs for its pre-flight guard.
 * @typedef {EmbeddingProvider & {
 *   countTokens: (text: string) => number,
 *   uncached: (texts: string[]) => string[],
 * }} OpenAIEmbeddingProvider
 */

/**
 * The minimal part of the OpenAI client this provider uses (lets tests pass a mock).
 * @typedef {{ embeddings: { create: (body: object) => Promise<any> } }} EmbeddingsClient
 */

/** Models whose tokenizer is cl100k_base. Others fall back to the chars/4 estimate. */
const CL100K_MODELS = new Set(["text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"]);

/** Count literal "<|endoftext|>" etc. as plain text (the API does too); gpt-tokenizer throws on them by default. */
const PLAIN_TEXT_ENCODING = {disallowedSpecial: new Set()};

/**
 * Upper-bound fallback when no tokenizer is known for a model: about 4 characters per token in English.
 * @param {string} text
 * @returns {number}
 */
export function approxTokens(text) {
    return Math.ceil(text.length / 4);
}

/**
 * Split items into requests of at most `maxInputs` items and `maxTokens` tokens, keeping order.
 * A single item over `maxTokens` gets a request of its own (the per-input limit is checked separately).
 *
 * @param {number[]} tokenCounts - Tokens of each item, in order.
 * @param {{ maxInputs: number, maxTokens: number }} limits
 * @returns {number[][]} Item indexes per request.
 */
export function planBatches(tokenCounts, {maxInputs, maxTokens}) {
    /** @type {number[][]} */
    const batches = [];
    let current = [];
    let currentTokens = 0;
    tokenCounts.forEach((tokens, i) => {
        if (current.length > 0 && (current.length >= maxInputs || currentTokens + tokens > maxTokens)) {
            batches.push(current);
            current = [];
            currentTokens = 0;
        }
        current.push(i);
        currentTokens += tokens;
    });
    if (current.length > 0) batches.push(current);
    return batches;
}

/**
 * Create the OpenAI embedding provider. Every option has a default from config.js; tests override them.
 *
 * @param {object} [opts]
 * @param {string} [opts.model] - Default EMBEDDING_MODEL. Refused here if it has no price.
 * @param {number} [opts.dim] - Default EMBEDDING_DIM; sent as `dimensions` and checked on every vector.
 * @param {EmbeddingsClient} [opts.client] - Default: the shared OpenAI client, created on the first cache miss.
 * @param {JsonlCache} [opts.cache] - Default: openCache("embed") (.cache/embed.jsonl).
 * @param {string} [opts.ledgerPath] - Default SPEND_LEDGER_PATH (.cache/spend.jsonl).
 * @param {Readonly<Record<string, number>>} [opts.prices] - Default EMBED_PRICE_PER_1M_USD.
 * @param {number} [opts.maxInputsPerRequest] - Default EMBEDDING_MAX_INPUTS_PER_REQUEST (2048).
 * @param {number} [opts.maxTokensPerRequest] - Default EMBEDDING_MAX_TOKENS_PER_REQUEST (250k).
 * @param {number} [opts.maxInputTokens] - Default EMBEDDING_MAX_INPUT_TOKENS (8192).
 * @param {number} [opts.hardStopUsd] - Default SPEND_HARD_STOP_USD.
 * @param {() => Date} [opts.now] - Clock for ledger timestamps and the daily hard stop.
 * @returns {OpenAIEmbeddingProvider}
 */
export function createOpenAIEmbeddingProvider({
    model = EMBEDDING_MODEL,
    dim = EMBEDDING_DIM,
    client,
    cache,
    ledgerPath = SPEND_LEDGER_PATH,
    prices = EMBED_PRICE_PER_1M_USD,
    maxInputsPerRequest = EMBEDDING_MAX_INPUTS_PER_REQUEST,
    maxTokensPerRequest = EMBEDDING_MAX_TOKENS_PER_REQUEST,
    maxInputTokens = EMBEDDING_MAX_INPUT_TOKENS,
    hardStopUsd = SPEND_HARD_STOP_USD,
    now = () => new Date(),
} = {}) {
    const id = "openai";
    // Refuse an unpriced model up front, before anything is cached or sent.
    priceFor(model, prices);
    if (!Number.isInteger(dim) || dim <= 0) throw new Error(`OpenAI embeddings: dim must be a positive integer, got ${dim}.`);

    const embedCache = cache ?? openCache("embed");
    const useCl100k = CL100K_MODELS.has(model);

    /**
     * Tokens of one (already normalised) text as the API will count them.
     * @param {string} text
     * @returns {number}
     */
    function countTokens(text) {
        if (!useCl100k) return approxTokens(text);
        try {
            return countCl100kTokens(text, PLAIN_TEXT_ENCODING);
        } catch {
            return approxTokens(text);
        }
    }

    /**
     * Check the inputs and normalise them. Throws (naming the input) before any cache lookup or request.
     * @param {unknown} texts
     * @param {string} where - Method name for messages.
     * @returns {string[]}
     */
    function prepare(texts, where) {
        if (!Array.isArray(texts)) throw new Error(`OpenAI embeddings ${where}: texts must be an array of strings.`);
        return texts.map((text, i) => {
            // The API rejects empty strings; say which input is the problem.
            const normalised = typeof text === "string" ? normalizeText(text) : "";
            if (normalised === "") {
                throw new Error(`OpenAI embeddings ${where}: input ${i} is empty or not a string; the embeddings API rejects empty input.`);
            }
            return normalised;
        });
    }

    /**
     * @param {string} text - Normalised text.
     * @returns {string}
     */
    function keyOf(text) {
        return cacheKey({provider: id, model, dim, text});
    }

    /**
     * @param {unknown} vector
     * @returns {vector is number[]}
     */
    function isValidVector(vector) {
        return Array.isArray(vector) && vector.length === dim && vector.every((x) => typeof x === "number" && Number.isFinite(x));
    }

    /**
     * Cost of embedding these texts as if none were cached: token count only, no cache lookup, no API call.
     * @param {string[]} texts
     * @returns {CostEstimate}
     */
    function estimateCost(texts) {
        const normalised = prepare(texts, "estimateCost");
        const tokens = normalised.reduce((sum, text) => sum + countTokens(text), 0);
        return estimate({model, tokens}, {prices});
    }

    /**
     * The texts that are not cached yet (duplicates kept), so `index` can estimate only what it will pay for.
     * @param {string[]} texts
     * @returns {string[]}
     */
    function uncached(texts) {
        const normalised = prepare(texts, "uncached");
        return texts.filter((_, i) => !isValidVector(embedCache.get(keyOf(normalised[i]))));
    }

    /**
     * @param {number} inputs
     * @param {number} tokens
     * @param {number} usd
     * @param {string} caller
     */
    function ledger(inputs, tokens, usd, caller) {
        appendSpend({ts: now().toISOString(), caller, provider: id, model, inputs, tokens, usd}, {ledgerPath});
    }

    /**
     * One vector per input, same order. Cached, batched and ledgered (see the top of this file).
     * @param {string[]} texts
     * @param {{ caller: string }} opts - Who is paying: "index", "query", "eval", ... (written to the ledger).
     * @returns {Promise<number[][]>}
     */
    async function embed(texts, opts) {
        const caller = opts?.caller;
        if (typeof caller !== "string" || caller.trim() === "") {
            throw new Error('OpenAI embeddings embed: opts.caller is required (e.g. "index", "query", "eval"); it is written to the spend ledger.');
        }
        const normalised = prepare(texts, "embed");
        const keys = normalised.map(keyOf);

        /** @type {Map<string, number[]>} key -> vector, for this call */
        const vectors = new Map();
        /** @type {Map<string, string>} key -> text, distinct misses in first-seen order */
        const misses = new Map();
        keys.forEach((key, i) => {
            if (vectors.has(key) || misses.has(key)) return;
            const hit = embedCache.get(key);
            if (isValidVector(hit)) vectors.set(key, hit);
            else misses.set(key, normalised[i]);
        });

        if (misses.size === 0) {
            ledger(0, 0, 0, caller);
        } else {
            const missKeys = [...misses.keys()];
            const missTexts = [...misses.values()];
            const tokenCounts = missTexts.map(countTokens);
            tokenCounts.forEach((tokens, i) => {
                if (tokens > maxInputTokens) {
                    const inputIndex = keys.indexOf(missKeys[i]);
                    throw new Error(
                        `OpenAI embeddings embed: input ${inputIndex} has about ${tokens} tokens, over the ${maxInputTokens}-token ` +
                        `limit per input for ${model}. Nothing was sent; split the text first.`
                    );
                }
            });

            const api = client ?? getOpenAI();
            for (const batch of planBatches(tokenCounts, {maxInputs: maxInputsPerRequest, maxTokens: maxTokensPerRequest})) {
                const input = batch.map((i) => missTexts[i]);
                const countedTokens = batch.reduce((sum, i) => sum + tokenCounts[i], 0);
                // Check the hard stop and reserve this request's cost in one step (concurrent calls see it).
                const release = reserveSpend(estimate({model, tokens: countedTokens}, {prices}).usd, {ledgerPath, now: now(), hardStopUsd});
                let response;
                try {
                    response = await api.embeddings.create({model, input, dimensions: dim, encoding_format: "float"});
                    // The request is paid once it returns: write the ledger before checking the response.
                    const usageTokens = response?.usage?.prompt_tokens ?? response?.usage?.total_tokens;
                    const billedTokens = Number.isInteger(usageTokens) && usageTokens >= 0 ? usageTokens : countedTokens;
                    ledger(input.length, billedTokens, estimate({model, tokens: billedTokens}, {prices}).usd, caller);
                } finally {
                    release();
                }

                const data = response?.data;
                if (!Array.isArray(data) || data.length !== input.length) {
                    throw new Error(`OpenAI embeddings embed: sent ${input.length} inputs but got ${Array.isArray(data) ? data.length : "no"} embeddings back.`);
                }
                // Each item carries the index of its input; place by it rather than trusting response order.
                /** @type {Array<number[] | undefined>} */
                const ordered = new Array(input.length);
                for (const item of data) {
                    const index = item?.index;
                    if (!Number.isInteger(index) || index < 0 || index >= input.length || ordered[index]) {
                        throw new Error(`OpenAI embeddings embed: response has a missing, duplicate or out-of-range index (${index}).`);
                    }
                    if (!isValidVector(item.embedding)) {
                        throw new Error(
                            `OpenAI embeddings embed: embedding ${index} is not ${dim} finite numbers ` +
                            `(got length ${Array.isArray(item.embedding) ? item.embedding.length : "none"}). Check EMBEDDING_DIM and the model.`
                        );
                    }
                    ordered[index] = item.embedding;
                }

                /** @type {Array<[string, number[]]>} */
                const pairs = batch.map((i, j) => [missKeys[i], ordered[j]]);
                embedCache.setMany(pairs);
                for (const [key, vector] of pairs) vectors.set(key, vector);
            }
        }

        // Copies: a caller that edits a vector in place (e.g. normalising it) must not change the cache
        // or another position's vector.
        return keys.map((key) => vectors.get(key).slice());
    }

    return {id, model, dim, maxInputTokens, embed, estimateCost, countTokens, uncached};
}
