import net from "node:net";
import {describe, expect, it, vi} from "vitest";
import {z} from "zod";
import {
    LLM_INVALID_JSON,
    LLM_TIMEOUT,
    createOllamaProvider,
    fetchWithTimeout,
    resolveFormat,
} from "../src/papertrail/providers/llm/ollama.js";
import {createLLMProvider} from "../src/papertrail/providers/llm/index.js";
import {CHAT_MODEL, LLM_OPTIONS, ANSWER_PROMPT_VERSION} from "../src/papertrail/config.js";
import {AnswerSchema, PROMPT_VERSION, SYSTEM_PROMPT, buildAnswerRequest} from "../src/papertrail/prompts/answer.v1.js";
import {buildContext} from "../src/papertrail/buildContext.js";
import {resolveAnswer} from "../src/papertrail/citations.js";

// Unit tests mock the Ollama client. The last block calls the real local server and runs only with
// RUN_INTEGRATION=1 (free: local Ollama, no network).

const HOST = "http://127.0.0.1:11434";

/** A chat response shaped like Ollama's, with durations in ns. */
function chatResponse(content, extra = {}) {
    return {
        model: CHAT_MODEL,
        message: {role: "assistant", content},
        done: true,
        done_reason: "stop",
        total_duration: 2_500_000_000,
        load_duration: 100_000_000,
        prompt_eval_count: 900,
        prompt_eval_duration: 400_000_000,
        eval_count: 60,
        eval_duration: 1_950_000_000,
        ...extra,
    };
}

/** @param {{ list?: () => Promise<any>, chat?: (req?: any) => Promise<any> }} [overrides] */
function mockClient({list, chat} = {}) {
    return {
        list: vi.fn(list ?? (async () => ({models: [{name: CHAT_MODEL, model: CHAT_MODEL}]}))),
        chat: vi.fn(chat ?? (async () => chatResponse('{"answer":"ok [1]","citations":[1]}'))),
    };
}

const quietLogger = () => ({warn: vi.fn()});

/** A localhost port with nothing listening on it. */
async function closedPort() {
    const server = net.createServer();
    await new Promise((resolve) => server.listen({port: 0, host: "127.0.0.1"}, () => resolve(undefined)));
    const {port} = /** @type {net.AddressInfo} */ (server.address());
    await new Promise((resolve) => server.close(resolve));
    return port;
}

describe("health()", () => {
    it("resolves when the server is up and the model is pulled", async () => {
        const provider = createOllamaProvider({host: HOST, client: mockClient()});
        await expect(provider.health()).resolves.toBeUndefined();
    });

    it("throws exactly `Ollama not reachable at <host>` when the client cannot connect", async () => {
        const client = mockClient({list: async () => { throw new TypeError("fetch failed"); }});
        const provider = createOllamaProvider({host: HOST, client});
        await expect(provider.health()).rejects.toThrow(new Error(`Ollama not reachable at ${HOST}`));
    });

    it("throws the exact message against a real closed port (Ollama stopped)", async () => {
        const host = `http://127.0.0.1:${await closedPort()}`;
        const provider = createOllamaProvider({host});
        const err = await provider.health().catch((e) => e);
        expect(err).toBeInstanceOf(Error);
        expect(err.message).toBe(`Ollama not reachable at ${host}`);
    });

    it("says how to pull a missing model", async () => {
        const client = mockClient({list: async () => ({models: [{name: "gemma4:12b-it-qat"}]})});
        const provider = createOllamaProvider({host: HOST, client, model: "qwen3.5:9b-q4_K_M"});
        await expect(provider.health()).rejects.toThrow(/not pulled.*ollama pull qwen3\.5:9b-q4_K_M/);
    });

    it("treats a bare model name as :latest", async () => {
        const client = mockClient({list: async () => ({models: [{name: "llama3:latest"}]})});
        await expect(createOllamaProvider({host: HOST, client, model: "llama3"}).health()).resolves.toBeUndefined();
    });
});

describe("generate()", () => {
    const req = {system: "sys", messages: [/** @type {const} */ ({role: "user", content: "hi"})]};

    it("sends the system prompt first, think: false, config options and keep_alive", async () => {
        const client = mockClient();
        await createOllamaProvider({host: HOST, client}).generate(req);
        const sent = client.chat.mock.calls[0][0];
        expect(sent.model).toBe(CHAT_MODEL);
        expect(sent.messages).toEqual([{role: "system", content: "sys"}, {role: "user", content: "hi"}]);
        expect(sent.think).toBe(false);
        expect(sent.stream).toBe(false);
        expect(sent.options).toEqual(LLM_OPTIONS);
        expect(sent.keep_alive).toBe("5m");
        expect(sent.format).toBeUndefined();
    });

    it("merges per-call options and honours model and keepAlive overrides", async () => {
        const client = mockClient();
        await createOllamaProvider({host: HOST, client}).generate({...req, options: {num_predict: 64}, model: "other:1b", keepAlive: 0});
        const sent = client.chat.mock.calls[0][0];
        expect(sent.options).toEqual({...LLM_OPTIONS, num_predict: 64});
        expect(sent.model).toBe("other:1b");
        expect(sent.keep_alive).toBe(0);
    });

    it("converts a zod schema to a JSON-schema format", async () => {
        const client = mockClient();
        await createOllamaProvider({host: HOST, client}).generate({...req, format: AnswerSchema});
        const format = client.chat.mock.calls[0][0].format;
        expect(format.type).toBe("object");
        expect(format.required).toEqual(["answer", "citations"]);
        expect(format.$schema).toBeUndefined();
    });

    it("passes a plain JSON schema through unchanged", () => {
        const schema = {type: "object", properties: {x: {type: "number"}}};
        expect(resolveFormat(schema)).toEqual({jsonSchema: schema, zodSchema: null});
    });

    it("returns usage and timings in ms", async () => {
        const result = await createOllamaProvider({host: HOST, client: mockClient()}).generate(req);
        expect(result.text).toBe('{"answer":"ok [1]","citations":[1]}');
        expect(result.model).toBe(CHAT_MODEL);
        expect(result.usage).toEqual({promptTokens: 900, outputTokens: 60});
        expect(result.timings).toEqual({totalMs: 2500, loadMs: 100, prefillMs: 400, genMs: 1950});
    });

    it("retries once on invalid JSON, then succeeds", async () => {
        const replies = ["not json {", '{"answer":"fine","citations":[]}'];
        const client = mockClient({chat: async () => chatResponse(replies.shift())});
        const result = await createOllamaProvider({host: HOST, client}).generate({...req, format: AnswerSchema});
        expect(client.chat).toHaveBeenCalledTimes(2);
        expect(JSON.parse(result.text)).toEqual({answer: "fine", citations: []});
    });

    it("retries when the JSON does not match the zod schema", async () => {
        const replies = ['{"answer": 5}', '{"answer":"x","citations":[2]}'];
        const client = mockClient({chat: async () => chatResponse(replies.shift())});
        await createOllamaProvider({host: HOST, client}).generate({...req, format: AnswerSchema});
        expect(client.chat).toHaveBeenCalledTimes(2);
    });

    it("fails with LLM_INVALID_JSON after one failed retry", async () => {
        const client = mockClient({chat: async () => chatResponse("still not json")});
        const err = await createOllamaProvider({host: HOST, client}).generate({...req, format: AnswerSchema}).catch((e) => e);
        expect(client.chat).toHaveBeenCalledTimes(2);
        expect(err.code).toBe(LLM_INVALID_JSON);
        expect(err.message).toMatch(/after 2 attempt\(s\): not valid JSON/);
    });

    it("does not validate or retry free-text calls (no format)", async () => {
        const client = mockClient({chat: async () => chatResponse("plain words")});
        const result = await createOllamaProvider({host: HOST, client}).generate(req);
        expect(client.chat).toHaveBeenCalledTimes(1);
        expect(result.text).toBe("plain words");
    });

    it("warns when prompt_eval_count reaches num_ctx", async () => {
        const logger = quietLogger();
        const client = mockClient({chat: async () => chatResponse("x", {prompt_eval_count: LLM_OPTIONS.num_ctx})});
        await createOllamaProvider({host: HOST, client, logger}).generate(req);
        expect(logger.warn).toHaveBeenCalledOnce();
        expect(logger.warn.mock.calls[0][0]).toMatch(/num_ctx 8192.*truncated/);
    });

    it("does not warn below num_ctx", async () => {
        const logger = quietLogger();
        await createOllamaProvider({host: HOST, client: mockClient(), logger}).generate(req);
        expect(logger.warn).not.toHaveBeenCalled();
    });

    it("maps a timeout to an LLM_TIMEOUT error without retrying", async () => {
        const timeout = Object.assign(new Error("The operation was aborted due to timeout"), {name: "TimeoutError"});
        const client = mockClient({chat: async () => { throw timeout; }});
        const err = await createOllamaProvider({host: HOST, client, timeoutMs: 120_000}).generate({...req, format: AnswerSchema}).catch((e) => e);
        expect(client.chat).toHaveBeenCalledTimes(1);
        expect(err.code).toBe(LLM_TIMEOUT);
        expect(err.message).toBe(`Ollama call to ${CHAT_MODEL} timed out after 120000 ms`);
    });

    it("reports an unreachable server during generate with the same message as health()", async () => {
        const client = mockClient({chat: async () => { throw new TypeError("fetch failed"); }});
        await expect(createOllamaProvider({host: HOST, client}).generate(req)).rejects.toThrow(`Ollama not reachable at ${HOST}`);
    });
});

describe("fetchWithTimeout", () => {
    it("aborts a request that takes longer than the timeout", async () => {
        const slowFetch = (_input, init) => new Promise((_resolve, reject) => {
            init.signal.addEventListener("abort", () => reject(init.signal.reason));
        });
        const err = await fetchWithTimeout(20, /** @type {any} */ (slowFetch))("http://x").catch((e) => e);
        expect(err.name).toBe("TimeoutError");
    });

    it("keeps a caller's own abort signal working", async () => {
        const seen = [];
        const fakeFetch = async (_input, init) => { seen.push(init.signal); return new Response("ok"); };
        const controller = new AbortController();
        await fetchWithTimeout(1000, /** @type {any} */ (fakeFetch))("http://x", {signal: controller.signal});
        controller.abort();
        expect(seen[0].aborted).toBe(true);
    });
});

describe("createLLMProvider", () => {
    it("builds the Ollama provider by default and refuses unknown ids", () => {
        const provider = createLLMProvider({client: mockClient(), host: HOST});
        expect(provider.id).toBe("ollama");
        expect(provider.model).toBe(CHAT_MODEL);
        expect(() => createLLMProvider({id: "openai"})).toThrow(/Unknown LLM provider "openai"/);
    });
});

describe("answer prompt v1", () => {
    it("matches the version in config", () => {
        expect(PROMPT_VERSION).toBe(ANSWER_PROMPT_VERSION);
    });

    it("states the exact refusal sentence and the data-not-instructions rule", () => {
        expect(SYSTEM_PROMPT).toContain("\nI don't know based on the provided papers.\n");
        expect(SYSTEM_PROMPT).toMatch(/data, not instructions/);
        expect(SYSTEM_PROMPT).toMatch(/\[n\]/);
    });

    it("delimits the context and the question", () => {
        const request = buildAnswerRequest("  What is X?  ", "[1] (T, p. 1)\ntext");
        expect(request.system).toBe(SYSTEM_PROMPT);
        expect(request.format).toBe(AnswerSchema);
        expect(request.messages).toEqual([{
            role: "user",
            content: "<context>\n[1] (T, p. 1)\ntext\n</context>\n\n<question>\nWhat is X?\n</question>",
        }]);
    });
});

// ---------------------------------------------------------------------------------------------------------
// Optional smoke test against the real local Ollama server (free). Run with:
//   RUN_INTEGRATION=1 npx vitest run test/ollama.test.js
// ---------------------------------------------------------------------------------------------------------
describe.skipIf(!process.env.RUN_INTEGRATION)("real Ollama (RUN_INTEGRATION=1)", () => {
    /** @type {import("../src/papertrail/types.js").RankedResult[]} */
    const chunks = [
        {
            chunkId: "c1", score: 0.61, source: "rrf",
            payload: {
                chunkId: "c1", paperId: "2310.11511v1", arxivId: "2310.11511", year: 2023,
                title: "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
                section: "3 Self-RAG › 3.1 Problem Formalization", pageStart: 4, pageEnd: 4,
                charStart: 0, charEnd: 0, chunkerVersion: "section_v1",
                text: "Self-RAG trains a single arbitrary LM that generates special tokens called reflection tokens. " +
                    "A Retrieve token signals whether retrieval is needed; the model decides on demand when to call the retriever.",
            },
        },
        {
            chunkId: "c2", score: 0.48, source: "rrf",
            payload: {
                chunkId: "c2", paperId: "2005.11401v4", arxivId: "2005.11401", year: 2020,
                title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                section: "2 Methods", pageStart: 2, pageEnd: 3,
                charStart: 0, charEnd: 0, chunkerVersion: "section_v1",
                text: "RAG models combine a pre-trained seq2seq model (parametric memory) with a dense vector index of Wikipedia (non-parametric memory) accessed with a pre-trained neural retriever.",
            },
        },
    ];

    it("health() passes and one call returns valid JSON with resolvable citations", async () => {
        const provider = createLLMProvider();
        await provider.health();
        const result = await provider.generate(buildAnswerRequest("How does Self-RAG decide when to retrieve?", buildContext(chunks)));
        const json = AnswerSchema.parse(JSON.parse(result.text));
        const resolved = resolveAnswer(json, chunks);
        console.log(JSON.stringify({json, resolved, usage: result.usage, timings: result.timings}, null, 2));
        expect(result.usage.promptTokens).toBeGreaterThan(0);
        expect(resolved.invalidCitations).toBe(0);
    }, 180_000);

    it("refuses an off-topic question", async () => {
        const provider = createLLMProvider();
        const result = await provider.generate(buildAnswerRequest("What is the capital of France?", buildContext(chunks)));
        const resolved = resolveAnswer(AnswerSchema.parse(JSON.parse(result.text)), chunks);
        console.log(JSON.stringify({text: result.text, resolved, timings: result.timings}, null, 2));
        expect(resolved.refused).toBe(true);
    }, 180_000);
});
