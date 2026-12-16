import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterEach, beforeEach, describe, expect, it, vi} from "vitest";
import {openCache} from "../src/cache.js";
import {EMBEDDING_DIM, EMBEDDING_MAX_INPUT_TOKENS, EMBEDDING_MODEL} from "../src/config.js";
import {createEmbeddingProvider} from "../src/providers/embedding/index.js";
import {approxTokens, createOpenAIEmbeddingProvider, planBatches} from "../src/providers/embedding/openai.js";
import {readLedger} from "../src/spendGuard.js";

// Offline: the OpenAI client is always a mock (no real API call, no key needed), and the cache and ledger
// live in a temp folder per test, never in the project's .cache/.

const DIM = 4;
const NOW = new Date(2026, 11, 15, 12, 0, 0);

let dir;
let ledgerPath;
beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-embed-"));
    ledgerPath = path.join(dir, "spend.jsonl");
});
afterEach(() => {
    fs.rmSync(dir, {recursive: true, force: true});
});

/** A deterministic fake vector per text, so order mistakes show up. */
function fakeVector(text, dim = DIM) {
    let h = 0;
    for (const ch of text) h = (h * 31 + ch.codePointAt(0)) % 1000;
    return Array.from({length: dim}, (_, i) => (h + i) / 1000);
}

/**
 * Mock OpenAI client. By default it returns the data in REVERSE order (each item still carries its
 * index), reports usage, and records every request body.
 * @param {{ dim?: number, usage?: (input: string[]) => object | null, mutate?: (data: any[]) => any[] }} [opts]
 */
function mockClient({dim = DIM, usage = (input) => ({prompt_tokens: input.length * 3, total_tokens: input.length * 3}), mutate = undefined} = {}) {
    const create = vi.fn(async (body) => {
        let data = body.input.map((text, index) => ({object: "embedding", index, embedding: fakeVector(text, dim)})).reverse();
        if (mutate) data = mutate(data);
        const u = usage(body.input);
        return {object: "list", model: body.model, data, ...(u ? {usage: u} : {})};
    });
    return {embeddings: {create}};
}

/** @param {object} [over] */
function makeProvider(over = {}) {
    return createOpenAIEmbeddingProvider({
        dim: DIM,
        client: mockClient(),
        cache: openCache("embed", {dir, shared: false}),
        ledgerPath,
        now: () => NOW,
        ...over,
    });
}

const ledger = () => readLedger({ledgerPath}).entries;

describe("embed(): order, batching and request shape", () => {
    it("returns one vector per input in input order, even when the API answers out of order", async () => {
        const client = mockClient();
        const provider = makeProvider({client});
        const texts = ["alpha", "beta", "gamma"];
        expect(await provider.embed(texts, {caller: "test"})).toEqual(texts.map((t) => fakeVector(t)));
        expect(client.embeddings.create).toHaveBeenCalledTimes(1);
        expect(client.embeddings.create).toHaveBeenCalledWith({model: EMBEDDING_MODEL, input: texts, dimensions: DIM, encoding_format: "float"});
    });

    it("splits requests by input count", async () => {
        const client = mockClient();
        const provider = makeProvider({client, maxInputsPerRequest: 2});
        const texts = ["a1", "b2", "c3", "d4", "e5"];
        expect(await provider.embed(texts, {caller: "test"})).toEqual(texts.map((t) => fakeVector(t)));
        expect(client.embeddings.create.mock.calls.map(([body]) => body.input)).toEqual([["a1", "b2"], ["c3", "d4"], ["e5"]]);
    });

    it("splits requests by token count", async () => {
        const client = mockClient();
        const provider = makeProvider({client, maxTokensPerRequest: 5});
        const texts = ["one two three", "four five six", "seven"]; // 3 + 3 + 1 tokens
        await provider.embed(texts, {caller: "test"});
        expect(client.embeddings.create.mock.calls.map(([body]) => body.input)).toEqual([["one two three"], ["four five six", "seven"]]);
    });

    it("sends each distinct text once and normalises what it sends", async () => {
        const client = mockClient();
        const provider = makeProvider({client});
        const vectors = await provider.embed(["“Self‑RAG”  works", "x", "\"Self-RAG\" works"], {caller: "test"});
        expect(client.embeddings.create.mock.calls[0][0].input).toEqual(['"Self-RAG" works', "x"]);
        expect(vectors[0]).toEqual(vectors[2]);
        expect(vectors[0]).toEqual(fakeVector('"Self-RAG" works'));
    });
});

describe("embed(): input checks (ported from createEmbeddings.js)", () => {
    it.each([
        [["ok", ""], 1],
        [["ok", "   \n\t"], 1],
        [["​", "ok"], 0], // only invisible characters: empty after normalisation
        [["ok", 42], 1],
    ])("refuses %j naming input %i, before any request or ledger line", async (texts, index) => {
        const client = mockClient();
        const provider = makeProvider({client});
        await expect(provider.embed(/** @type {any} */ (texts), {caller: "test"})).rejects.toThrow(new RegExp(`input ${index} is empty or not a string`));
        expect(client.embeddings.create).not.toHaveBeenCalled();
        expect(fs.existsSync(ledgerPath)).toBe(false);
    });

    it("requires a caller for the ledger", async () => {
        const provider = makeProvider();
        await expect(provider.embed(["x"], /** @type {any} */ ({}))).rejects.toThrow(/opts\.caller is required/);
        await expect(provider.embed(["x"], /** @type {any} */ (undefined))).rejects.toThrow(/opts\.caller is required/);
    });

    it("refuses an input over the per-input token limit without sending anything", async () => {
        const client = mockClient();
        const provider = makeProvider({client, maxInputTokens: 3});
        await expect(provider.embed(["short", "one two three four five"], {caller: "test"})).rejects.toThrow(/input 1 has about 5 tokens, over the 3-token/);
        expect(client.embeddings.create).not.toHaveBeenCalled();
    });
});

describe("embed(): spend ledger", () => {
    it("appends to the ledger on EVERY embed() call: misses, partial hits and full cache hits", async () => {
        const client = mockClient();
        const provider = makeProvider({client});

        await provider.embed(["a", "b"], {caller: "index"}); // 2 misses, 1 request
        expect(ledger()).toHaveLength(1);
        await provider.embed(["a", "b"], {caller: "index"}); // all cached, no request
        expect(ledger()).toHaveLength(2);
        await provider.embed(["b", "c"], {caller: "query"}); // 1 hit, 1 miss
        expect(ledger()).toHaveLength(3);
        await provider.embed([], {caller: "eval"}); // nothing to embed
        expect(ledger()).toHaveLength(4);

        expect(client.embeddings.create).toHaveBeenCalledTimes(2);
        const [first, cached, partial, empty] = ledger();
        expect(first).toMatchObject({caller: "index", provider: "openai", model: EMBEDDING_MODEL, inputs: 2, tokens: 6, ts: NOW.toISOString()});
        expect(first.usd).toBeCloseTo((6 * 0.02) / 1e6, 15);
        expect(cached).toMatchObject({caller: "index", inputs: 0, tokens: 0, usd: 0});
        expect(partial).toMatchObject({caller: "query", inputs: 1, tokens: 3});
        expect(empty).toMatchObject({caller: "eval", inputs: 0, tokens: 0, usd: 0});
    });

    it("writes one ledger line per API request", async () => {
        const provider = makeProvider({maxInputsPerRequest: 2});
        await provider.embed(["a1", "b2", "c3", "d4", "e5"], {caller: "index"});
        expect(ledger().map((e) => e.inputs)).toEqual([2, 2, 1]);
    });

    it("bills the API's usage tokens, falling back to the local count when usage is missing", async () => {
        const withUsage = makeProvider({client: mockClient({usage: () => ({prompt_tokens: 99, total_tokens: 99})})});
        await withUsage.embed(["hello world"], {caller: "index"});
        expect(ledger()[0].tokens).toBe(99);

        const noUsage = makeProvider({client: mockClient({usage: () => null}), cache: openCache("embed2", {dir, shared: false})});
        await noUsage.embed(["hello world"], {caller: "index"});
        expect(ledger()[1].tokens).toBe(2); // cl100k_base: "hello", " world"
    });

    it("still records a paid request whose response is unusable, and caches nothing from it", async () => {
        const cache = openCache("embed", {dir, shared: false});
        const provider = makeProvider({cache, client: mockClient({mutate: (data) => data.slice(1)})});
        await expect(provider.embed(["a", "b"], {caller: "index"})).rejects.toThrow(/sent 2 inputs but got 1 embeddings back/);
        expect(ledger()).toHaveLength(1);
        expect(cache.size).toBe(0);
    });

    it("refuses vectors of the wrong dimension", async () => {
        const provider = makeProvider({client: mockClient({dim: 3})});
        await expect(provider.embed(["a"], {caller: "index"})).rejects.toThrow(/not 4 finite numbers \(got length 3\)/);
    });

    it("refuses duplicate or out-of-range indexes", async () => {
        const dup = makeProvider({client: mockClient({mutate: (data) => data.map((d) => ({...d, index: 0}))})});
        await expect(dup.embed(["a", "b"], {caller: "index"})).rejects.toThrow(/duplicate or out-of-range index/);
    });

    it("stops before a request that would pass today's hard stop", async () => {
        fs.writeFileSync(ledgerPath, JSON.stringify({ts: NOW.toISOString(), caller: "index", provider: "openai", model: EMBEDDING_MODEL, inputs: 5, tokens: 1, usd: 0.9999999}) + "\n");
        const client = mockClient();
        const provider = makeProvider({client, hardStopUsd: 1});
        await expect(provider.embed(["one two three four five six seven eight"], {caller: "index"})).rejects.toThrow(/hard stop/);
        expect(client.embeddings.create).not.toHaveBeenCalled();
        expect(ledger()).toHaveLength(1);
    });

    it("writes no ledger line for a call refused before sending, or a request that fails without a response", async () => {
        // Refused before any cache lookup: no caller.
        await expect(makeProvider().embed(["x"], /** @type {any} */ ({}))).rejects.toThrow(/opts\.caller is required/);
        // Refused before any request: input over the per-input token limit.
        const client = mockClient();
        await expect(makeProvider({client, maxInputTokens: 3}).embed(["one two three four five"], {caller: "index"})).rejects.toThrow(/over the 3-token/);
        expect(client.embeddings.create).not.toHaveBeenCalled();
        // Sent but rejected with no response (network error): nothing was billed, nothing is ledgered.
        const failing = {embeddings: {create: vi.fn(async () => { throw new Error("network down"); })}};
        await expect(makeProvider({client: failing}).embed(["x"], {caller: "index"})).rejects.toThrow(/network down/);
        expect(failing.embeddings.create).toHaveBeenCalledTimes(1);
        expect(fs.existsSync(ledgerPath)).toBe(false);
    });

    it("keeps the paid batch's ledger line and cached vectors when the hard stop hits a later batch of the same call", async () => {
        const client = mockClient();
        const cache = openCache("embed", {dir, shared: false});
        const provider = makeProvider({
            client,
            cache,
            model: "acme-embed-1",
            prices: {"acme-embed-1": 200_000}, // USD per 1M tokens: 3 tokens = 3 * 200_000 / 1e6 = $0.60
            hardStopUsd: 1,
            maxInputTokens: 100,
            maxInputsPerRequest: 1, // one text per request
        });
        // Batch 1: est $0.60, today $0 -> sent, usage 3 tokens = $0.60 ledgered.
        // Batch 2: est $0.60, today $0.60 -> 0.60 + 0.60 = $1.20 > $1.00 -> refused before sending.
        await expect(provider.embed(["one two three", "four five six"], {caller: "index"})).rejects.toThrow(/hard stop/);
        expect(client.embeddings.create).toHaveBeenCalledTimes(1);
        const lines = ledger();
        expect(lines).toHaveLength(1);
        expect(lines[0]).toMatchObject({caller: "index", inputs: 1, tokens: 3});
        expect(lines[0].usd).toBeCloseTo(0.6, 12);
        expect(cache.size).toBe(1);
        expect(provider.uncached(["one two three", "four five six"])).toEqual(["four five six"]);
    });

    it("records the distinct texts sent as inputs, not the texts passed in", async () => {
        const client = mockClient();
        const provider = makeProvider({client});
        await provider.embed(["a", "a", "b"], {caller: "index"}); // 2 distinct misses, 1 request
        await provider.embed(["a", "a"], {caller: "index"}); // all cached
        expect(client.embeddings.create.mock.calls.map(([body]) => body.input)).toEqual([["a", "b"]]);
        // mockClient usage: 3 tokens per input -> 2 * 3 = 6 tokens billed.
        expect(ledger().map((e) => [e.inputs, e.tokens])).toEqual([[2, 6], [0, 0]]);
    });
});

describe("embed(): concurrency and returned vectors", () => {
    it("counts in-flight requests, so concurrent calls can't pass the hard stop together", async () => {
        // Each request costs $0.60 at this price; two at once would total $1.20 against a $1.00 stop.
        const base = mockClient();
        const slow = {embeddings: {create: vi.fn(async (body) => {
            await new Promise((r) => setTimeout(r, 20));
            return base.embeddings.create(body);
        })}};
        const provider = makeProvider({
            client: slow,
            model: "acme-embed-1",
            prices: {"acme-embed-1": 200_000}, // USD per 1M tokens: 3 usage tokens = $0.60
            hardStopUsd: 1,
            maxInputTokens: 100,
        });
        const results = await Promise.allSettled([
            provider.embed(["one two three"], {caller: "query"}),
            provider.embed(["four five six"], {caller: "query"}),
        ]);
        expect(results.map((r) => r.status).sort()).toEqual(["fulfilled", "rejected"]);
        expect(slow.embeddings.create).toHaveBeenCalledTimes(1);
        expect(ledger().reduce((sum, e) => sum + e.usd, 0)).toBeCloseTo(0.6, 10);
    });

    it("releases the reservation when a request fails", async () => {
        const failing = {embeddings: {create: vi.fn(async () => { throw new Error("network down"); })}};
        const provider = makeProvider({client: failing, model: "acme-embed-1", prices: {"acme-embed-1": 200_000}, hardStopUsd: 1, maxInputTokens: 100});
        await expect(provider.embed(["one two three"], {caller: "query"})).rejects.toThrow(/network down/);
        const ok = makeProvider({model: "acme-embed-1", prices: {"acme-embed-1": 200_000}, hardStopUsd: 1, maxInputTokens: 100});
        await expect(ok.embed(["one two three"], {caller: "query"})).resolves.toHaveLength(1);
    });

    it("returns copies: editing a returned vector changes neither the cache nor duplicates", async () => {
        const client = mockClient();
        const provider = makeProvider({client});
        const [a, b] = await provider.embed(["q", "q"], {caller: "test"});
        expect(a).not.toBe(b);
        a[0] = 999;
        expect(b[0]).not.toBe(999);
        const [again] = await provider.embed(["q"], {caller: "test"});
        expect(again).toEqual(fakeVector("q"));
        expect(client.embeddings.create).toHaveBeenCalledTimes(1);
    });
});

describe("embed(): cache", () => {
    it("serves repeated texts from the cache, across provider instances, with no API call", async () => {
        const first = makeProvider();
        const vectors = await first.embed(["alpha", "beta"], {caller: "index"});

        const client = mockClient();
        const second = makeProvider({client, cache: openCache("embed", {dir, shared: false})}); // re-reads the file
        expect(await second.embed(["beta", "alpha"], {caller: "index"})).toEqual([vectors[1], vectors[0]]);
        expect(client.embeddings.create).not.toHaveBeenCalled();
    });

    it("keys the cache by model and dim, so a different model never reuses vectors", async () => {
        const cache = openCache("embed", {dir, shared: false});
        await makeProvider({cache}).embed(["alpha"], {caller: "index"});
        const client = mockClient();
        await makeProvider({cache, client, model: "text-embedding-3-large"}).embed(["alpha"], {caller: "index"});
        expect(client.embeddings.create).toHaveBeenCalledTimes(1);
    });

    it("re-embeds a corrupt cache entry instead of returning it", async () => {
        const cache = openCache("embed", {dir, shared: false});
        const provider = makeProvider({cache});
        await provider.embed(["alpha"], {caller: "index"});
        const [key] = [...cache.load().keys()];
        cache.set(key, [1, 2]); // wrong length
        const client = mockClient();
        const vectors = await makeProvider({cache, client}).embed(["alpha"], {caller: "index"});
        expect(client.embeddings.create).toHaveBeenCalledTimes(1);
        expect(vectors[0]).toEqual(fakeVector("alpha"));
    });

    it("uncached() lists only the texts that would be sent", async () => {
        const provider = makeProvider();
        await provider.embed(["alpha"], {caller: "index"});
        expect(provider.uncached(["alpha", "beta", "“alpha”", "beta"])).toEqual(["beta", "“alpha”", "beta"]);
    });
});

describe("estimateCost and token counting", () => {
    it("counts tokens with cl100k_base and prices them, without any request", () => {
        const client = mockClient();
        const provider = makeProvider({client});
        expect(provider.countTokens("hello world")).toBe(2);
        const est = provider.estimateCost(["hello world", "hello world"]);
        expect(est.tokens).toBe(4);
        expect(est.usd).toBeCloseTo((4 * 0.02) / 1e6, 15);
        expect(client.embeddings.create).not.toHaveBeenCalled();
        expect(fs.existsSync(ledgerPath)).toBe(false);
    });

    it("counts special-token text such as <|endoftext|> as plain text instead of throwing", () => {
        const provider = makeProvider();
        expect(provider.countTokens("the model emits <|endoftext|> at the end")).toBeGreaterThan(5);
        expect(() => provider.estimateCost(["<|endoftext|>"])).not.toThrow();
    });

    it("falls back to chars/4 for a priced model without a known tokenizer", () => {
        const provider = makeProvider({model: "acme-embed-1", prices: {"acme-embed-1": 0.1}});
        expect(provider.countTokens("abcdefghi")).toBe(approxTokens("abcdefghi"));
        expect(approxTokens("abcdefghi")).toBe(3);
    });

    it("rejects empty inputs in estimateCost too", () => {
        expect(() => makeProvider().estimateCost(["ok", " "])).toThrow(/input 1 is empty/);
    });
});

describe("unknown models and the factory", () => {
    it("refuses a model missing from the price table before anything is sent", () => {
        const client = mockClient();
        expect(() => makeProvider({client, model: "text-embedding-9-huge"})).toThrow(/no price for embedding model "text-embedding-9-huge"/);
        expect(() => createEmbeddingProvider({model: "text-embedding-9-huge", client})).toThrow(/never estimated as \$0/);
        expect(client.embeddings.create).not.toHaveBeenCalled();
    });

    it("builds the configured OpenAI provider without needing an API key", () => {
        const provider = createEmbeddingProvider({cache: openCache("embed", {dir, shared: false}), ledgerPath});
        expect(provider).toMatchObject({id: "openai", model: EMBEDDING_MODEL, dim: EMBEDDING_DIM, maxInputTokens: EMBEDDING_MAX_INPUT_TOKENS});
        expect(typeof provider.embed).toBe("function");
        expect(typeof provider.estimateCost).toBe("function");
    });

    it("rejects an unknown provider", () => {
        expect(() => createEmbeddingProvider({provider: "nope"})).toThrow(/Unknown embedding provider "nope". Known providers: openai/);
    });
});

describe("planBatches", () => {
    it("respects both limits and keeps order", () => {
        expect(planBatches([1, 1, 1, 1, 1], {maxInputs: 2, maxTokens: 100})).toEqual([[0, 1], [2, 3], [4]]);
        expect(planBatches([4, 4, 4], {maxInputs: 10, maxTokens: 8})).toEqual([[0, 1], [2]]);
        expect(planBatches([10, 1], {maxInputs: 10, maxTokens: 5})).toEqual([[0], [1]]); // oversized item alone
        expect(planBatches([], {maxInputs: 2, maxTokens: 5})).toEqual([]);
    });
});
