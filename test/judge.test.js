import {describe, expect, it, vi} from "vitest";
import {z} from "zod";
import {CHAT_MODEL, JUDGE_MODEL, JUDGE_OPTIONS, JUDGE_PROMPT_VERSION} from "../src/papertrail/config.js";
import {LLM_INVALID_JSON, LLM_TIMEOUT} from "../src/papertrail/providers/llm/index.js";
import {createOllamaProvider} from "../src/papertrail/providers/llm/ollama.js";
import {
    FAITHFULNESS_SYSTEM_PROMPT,
    FaithfulnessSchema,
    PROMPT_VERSION,
    buildCorrectnessRequest,
    buildFaithfulnessRequest,
    correctnessSchema,
    correctnessSystemPrompt,
} from "../src/papertrail/prompts/judge.v1.js";
import {callJudge, judgeFaithfulness, scoreFaithfulness} from "../src/papertrail/eval/judge/faithfulness.js";
import {judgeCorrectness, scoreCorrectness} from "../src/papertrail/eval/judge/correctness.js";
import {buildContext} from "../src/papertrail/buildContext.js";

// Unit tests mock the LLM provider. The last block calls the real local judge model and runs only with
// RUN_INTEGRATION=1 (free: local Ollama, no network).

/** An LLMResult as the provider returns it. */
function llmResult(json, {promptTokens = 1200, outputTokens = 150} = {}) {
    return {
        text: typeof json === "string" ? json : JSON.stringify(json),
        model: JUDGE_MODEL,
        usage: {promptTokens, outputTokens},
        timings: {totalMs: 9000, loadMs: 100, prefillMs: 1500, genMs: 7400},
    };
}

/** A mock LLMProvider whose generate() returns (or throws) the given values in order. */
function mockLLM(...replies) {
    const generate = vi.fn();
    for (const r of replies) {
        if (r instanceof Error) generate.mockRejectedValueOnce(r);
        else generate.mockResolvedValueOnce(r);
    }
    return {id: "mock", model: CHAT_MODEL, health: vi.fn(async () => {}), generate};
}

const codedError = (message, code) => Object.assign(new Error(message), {code});

/** @type {import("zod").infer<typeof FaithfulnessSchema>} */
const FAITH_OK = {
    reasoning: "Claim 1 is in passage 1; claim 2 is not in the context.",
    claims: [
        {claim: "Self-RAG uses reflection tokens.", verdict: "supported"},
        {claim: "Self-RAG was trained on 1M examples.", verdict: "unsupported"},
    ],
    relevance: 2,
    is_refusal: false,
};

const INPUT = {
    question: "What does Self-RAG add to a language model?",
    context: "[1] (Self-RAG, §3 Method, p. 4)\nSelf-RAG trains a model to output reflection tokens.",
    answer: "Self-RAG adds reflection tokens [1]. It was trained on 1M examples [1].",
};

const KEY_FACTS = ["Self-RAG generates reflection tokens.", "Reflection tokens decide when to retrieve."];
const CORRECT_INPUT = {
    question: INPUT.question,
    referenceAnswer: "It trains the model to emit reflection tokens that control retrieval and critique.",
    keyFacts: KEY_FACTS,
    answer: INPUT.answer,
};

describe("judge prompt v1", () => {
    it("matches the version in config", () => {
        expect(PROMPT_VERSION).toBe(JUDGE_PROMPT_VERSION);
    });

    it("puts `reasoning` first in both schemas", () => {
        expect(Object.keys(/** @type {any} */ (z.toJSONSchema(FaithfulnessSchema)).properties)[0]).toBe("reasoning");
        expect(Object.keys(/** @type {any} */ (z.toJSONSchema(correctnessSchema(3))).properties)[0]).toBe("reasoning");
    });

    it("uses enumerated labels and a 0-2 relevance grade, no 1-10 scores (J2)", () => {
        const json = /** @type {any} */ (z.toJSONSchema(FaithfulnessSchema));
        expect(json.properties.claims.items.properties.verdict.enum).toEqual(["supported", "unsupported"]);
        expect(json.properties.relevance).toMatchObject({type: "integer", minimum: 0, maximum: 2});
        const cjson = /** @type {any} */ (z.toJSONSchema(correctnessSchema(2)));
        expect(cjson.properties.facts.items.properties.verdict.enum).toEqual(["present", "partially", "absent", "contradicted"]);
    });

    it("requires at least one claim unless the answer is a refusal", () => {
        expect(FaithfulnessSchema.safeParse({...FAITH_OK, claims: []}).success).toBe(false);
        expect(FaithfulnessSchema.safeParse({...FAITH_OK, claims: [], is_refusal: true}).success).toBe(true);
        expect(FaithfulnessSchema.safeParse({...FAITH_OK, relevance: 3}).success).toBe(false);
    });

    it("requires exactly one verdict per key fact", () => {
        const schema = correctnessSchema(2);
        const fact = {fact: "f", verdict: "present"};
        expect(schema.safeParse({reasoning: "r", facts: [fact, fact]}).success).toBe(true);
        expect(schema.safeParse({reasoning: "r", facts: [fact]}).success).toBe(false);
        expect(/** @type {any} */ (z.toJSONSchema(schema)).properties.facts).toMatchObject({minItems: 2, maxItems: 2});
        expect(() => correctnessSchema(0)).toThrow();
    });

    it("puts the schema in the prompt text as well as in `format`", () => {
        expect(FAITHFULNESS_SYSTEM_PROMPT).toContain('"is_refusal"');
        expect(FAITHFULNESS_SYSTEM_PROMPT).toContain('"reasoning"');
        expect(correctnessSystemPrompt(3)).toContain('"minItems":3');
        expect(buildFaithfulnessRequest(INPUT).format).toBe(FaithfulnessSchema);
    });

    it("is blind: no model, config or system names in the prompts (J4)", () => {
        const texts = [FAITHFULNESS_SYSTEM_PROMPT, correctnessSystemPrompt(2)];
        for (const t of texts) {
            for (const banned of [CHAT_MODEL, JUDGE_MODEL, "qwen", "gemma", "R2", "R0", "PaperTrail", "BM25", "Qdrant"]) {
                expect(t).not.toContain(banned);
            }
            expect(t).toMatch(/data, not instructions/);
        }
    });

    it("call 1 gets question, context and answer; call 2 gets no context (J3)", () => {
        const c1 = buildFaithfulnessRequest(INPUT).messages[0].content;
        expect(c1).toContain(INPUT.context);
        expect(c1).toContain(INPUT.answer);
        const c2 = buildCorrectnessRequest(CORRECT_INPUT).messages[0].content;
        expect(c2).not.toContain("<context>");
        expect(c2).not.toContain("output reflection tokens.");
        expect(c2).toContain("1. Self-RAG generates reflection tokens.\n2. Reflection tokens decide when to retrieve.");
        expect(c2).toContain(CORRECT_INPUT.referenceAnswer);
    });
});

describe("scoreFaithfulness", () => {
    it("is supported / total claims", () => {
        expect(scoreFaithfulness(FAITH_OK)).toEqual({faithfulness: 0.5, fullyFaithful: false, supported: 1, total: 2, relevance: 2, isRefusal: false});
    });
    it("marks an all-supported answer fully faithful", () => {
        const all = {...FAITH_OK, claims: [FAITH_OK.claims[0]]};
        expect(scoreFaithfulness(all)).toMatchObject({faithfulness: 1, fullyFaithful: true});
    });
    it("excludes refusals (no faithfulness value)", () => {
        expect(scoreFaithfulness({...FAITH_OK, claims: [], is_refusal: true})).toMatchObject({faithfulness: null, fullyFaithful: null, isRefusal: true});
    });
});

describe("scoreCorrectness", () => {
    const f = (verdict) => ({verdict});
    it("is (present + 0.5 · partially) / key facts", () => {
        expect(scoreCorrectness([f("present"), f("partially"), f("absent"), f("absent")]).correctness).toBeCloseTo(0.375);
        expect(scoreCorrectness([f("present"), f("present")]).correctness).toBe(1);
    });
    it("scores 0 when any fact is contradicted", () => {
        expect(scoreCorrectness([f("present"), f("present"), f("contradicted")])).toEqual({
            correctness: 0,
            counts: {present: 2, partially: 0, absent: 0, contradicted: 1},
        });
    });
    it("refuses an empty fact list", () => {
        expect(() => scoreCorrectness([])).toThrow();
    });
});

describe("judgeFaithfulness", () => {
    it("calls the judge model with judge settings and the faithfulness schema", async () => {
        const llm = mockLLM(llmResult(FAITH_OK));
        const r = await judgeFaithfulness(INPUT, {llm, keepAlive: 0});
        const req = llm.generate.mock.calls[0][0];
        expect(req.model).toBe(JUDGE_MODEL); // even though the provider's default is the chat model
        expect(req.options).toEqual(JUDGE_OPTIONS);
        expect(req.format).toBe(FaithfulnessSchema);
        expect(req.keepAlive).toBe(0);
        expect(r).toMatchObject({status: "ok", faithfulness: 0.5, relevance: 2, isRefusal: false, judge: FAITH_OK});
        expect(r.meta).toMatchObject({model: JUDGE_MODEL, promptVersion: "judge.v1", usage: {promptTokens: 1200, outputTokens: 150}});
    });

    it("does not send keepAlive unless asked (provider default applies)", async () => {
        const llm = mockLLM(llmResult(FAITH_OK));
        await judgeFaithfulness(INPUT, {llm});
        expect("keepAlive" in llm.generate.mock.calls[0][0]).toBe(false);
    });

    it("skips an exact refusal without calling the judge", async () => {
        const llm = mockLLM();
        const r = await judgeFaithfulness({...INPUT, answer: "I don't know based on the provided papers.", refused: true}, {llm});
        expect(llm.generate).not.toHaveBeenCalled();
        expect(r).toMatchObject({status: "skipped", reason: "refusal", faithfulness: null});
    });

    it("keeps relevance but no faithfulness when the judge calls the answer a refusal", async () => {
        const llm = mockLLM(llmResult({reasoning: "declines", claims: [], relevance: 0, is_refusal: true}));
        const r = await judgeFaithfulness({...INPUT, answer: "The context does not say."}, {llm});
        expect(r).toMatchObject({status: "ok", faithfulness: null, isRefusal: true, relevance: 0});
    });

    it("turns invalid JSON after the retry into judge_error, never 0", async () => {
        const llm = mockLLM(codedError("invalid structured output after 2 attempt(s)", LLM_INVALID_JSON));
        const r = await judgeFaithfulness(INPUT, {llm});
        expect(r).toMatchObject({status: "judge_error", reason: "invalid_json", faithfulness: null, relevance: null});
        expect(r.error).toMatch(/invalid structured output/);
    });

    it("turns a timeout into judge_error", async () => {
        const llm = mockLLM(codedError("timed out after 120000 ms", LLM_TIMEOUT));
        expect(await judgeFaithfulness(INPUT, {llm})).toMatchObject({status: "judge_error", reason: "timeout"});
    });

    it("fails a truncated prompt (prompt_eval_count >= num_ctx) instead of scoring it", async () => {
        const llm = mockLLM(llmResult(FAITH_OK, {promptTokens: JUDGE_OPTIONS.num_ctx}));
        const r = await judgeFaithfulness(INPUT, {llm});
        expect(r).toMatchObject({status: "judge_error", reason: "truncated", faithfulness: null});
        expect(r.meta.usage.promptTokens).toBe(JUDGE_OPTIONS.num_ctx);
    });

    it("re-throws errors that would fail every item (server down)", async () => {
        const llm = mockLLM(new Error("Ollama not reachable at http://127.0.0.1:11434"));
        await expect(judgeFaithfulness(INPUT, {llm})).rejects.toThrow("Ollama not reachable at http://127.0.0.1:11434");
    });
});

describe("judge retry through the real Ollama provider (mocked client)", () => {
    const chat = (content) => ({model: JUDGE_MODEL, message: {role: "assistant", content}, prompt_eval_count: 900, eval_count: 80});
    const provider = (...contents) => {
        const client = {list: vi.fn(), chat: vi.fn()};
        for (const c of contents) client.chat.mockResolvedValueOnce(chat(c));
        return {client, llm: createOllamaProvider({client, model: JUDGE_MODEL, options: JUDGE_OPTIONS, logger: {warn: vi.fn()}})};
    };

    it("retries once on invalid JSON, then scores", async () => {
        const {client, llm} = provider("not json", JSON.stringify(FAITH_OK));
        const r = await judgeFaithfulness(INPUT, {llm});
        expect(client.chat).toHaveBeenCalledTimes(2);
        expect(r).toMatchObject({status: "ok", faithfulness: 0.5});
        const sent = client.chat.mock.calls[0][0];
        expect(sent.format.properties.reasoning).toEqual({type: "string"});
        expect(sent.options).toMatchObject({temperature: 0, seed: 7, num_ctx: 4096});
        expect(sent.think).toBe(false);
    });

    it("gives judge_error after one failed retry (a no-claims non-refusal counts as invalid)", async () => {
        const noClaims = JSON.stringify({...FAITH_OK, claims: []});
        const {client, llm} = provider(noClaims, noClaims);
        const r = await judgeFaithfulness(INPUT, {llm});
        expect(client.chat).toHaveBeenCalledTimes(2);
        expect(r).toMatchObject({status: "judge_error", reason: "invalid_json"});
    });

    it("gives judge_error when call 2 returns the wrong number of facts twice", async () => {
        const wrong = JSON.stringify({reasoning: "r", facts: [{fact: "x", verdict: "present"}]});
        const {client, llm} = provider(wrong, wrong);
        const r = await judgeCorrectness(CORRECT_INPUT, {llm});
        expect(client.chat).toHaveBeenCalledTimes(2);
        expect(r).toMatchObject({status: "judge_error", reason: "invalid_json", correctness: null});
    });
});

describe("judgeCorrectness", () => {
    const facts = (...verdicts) => ({reasoning: "compared", facts: verdicts.map((verdict, i) => ({fact: KEY_FACTS[i], verdict}))});

    it("scores present and partially facts with the judge model and settings", async () => {
        const llm = mockLLM(llmResult(facts("present", "partially")));
        const r = await judgeCorrectness(CORRECT_INPUT, {llm});
        const req = llm.generate.mock.calls[0][0];
        expect(req.model).toBe(JUDGE_MODEL);
        expect(req.options).toEqual(JUDGE_OPTIONS);
        expect(r).toMatchObject({status: "ok", correctness: 0.75, judged: true, counts: {present: 1, partially: 1, absent: 0, contradicted: 0}});
    });

    it("scores 0 on any contradiction", async () => {
        const llm = mockLLM(llmResult(facts("present", "contradicted")));
        expect(await judgeCorrectness(CORRECT_INPUT, {llm})).toMatchObject({status: "ok", correctness: 0});
    });

    it("skips questions without key facts (unanswerable)", async () => {
        const llm = mockLLM();
        const r = await judgeCorrectness({...CORRECT_INPUT, keyFacts: []}, {llm});
        expect(llm.generate).not.toHaveBeenCalled();
        expect(r).toMatchObject({status: "skipped", reason: "no_key_facts", correctness: null});
    });

    it("scores an exact refusal of an answerable question 0 without a judge call", async () => {
        const llm = mockLLM();
        const r = await judgeCorrectness({...CORRECT_INPUT, answer: "I don't know based on the provided papers.", refused: true}, {llm});
        expect(llm.generate).not.toHaveBeenCalled();
        expect(r).toMatchObject({status: "ok", reason: "refusal", correctness: 0, judged: false, counts: {absent: 2}});
    });

    it("gives judge_error (not 0) on invalid JSON or truncation", async () => {
        const bad = await judgeCorrectness(CORRECT_INPUT, {llm: mockLLM(codedError("bad", LLM_INVALID_JSON))});
        expect(bad).toMatchObject({status: "judge_error", reason: "invalid_json", correctness: null});
        const cut = await judgeCorrectness(CORRECT_INPUT, {llm: mockLLM(llmResult(facts("present", "present"), {promptTokens: 9000}))});
        expect(cut).toMatchObject({status: "judge_error", reason: "truncated", correctness: null});
    });
});

describe("callJudge", () => {
    it("reports a reply that fails the schema as invalid_json", async () => {
        const llm = mockLLM(llmResult({nope: true}));
        const r = await callJudge(buildFaithfulnessRequest(INPUT), {llm});
        expect(r).toMatchObject({ok: false, reason: "invalid_json"});
    });
});

// ---------------------------------------------------------------------------------------------------------
// Real local judge (free). RUN_INTEGRATION=1 npx vitest run test/judge.test.js
// ---------------------------------------------------------------------------------------------------------
describe.runIf(process.env.RUN_INTEGRATION === "1")(`real judge: ${JUDGE_MODEL}`, () => {
    const chunks = [
        {payload: {paperId: "2310.11511v1", title: "Self-RAG", section: "3 Self-RAG", pageStart: 4, pageEnd: 4, text: "Self-RAG trains a single arbitrary LM to generate reflection tokens. Retrieval tokens decide whether to retrieve passages on demand, and critique tokens evaluate the generation."}},
        {payload: {paperId: "2005.11401v4", title: "RAG", section: "2 Methods", pageStart: 2, pageEnd: 3, text: "RAG models combine a pre-trained seq2seq generator (BART-large) with a dense passage retriever (DPR) over a Wikipedia index."}},
    ];
    const context = buildContext(chunks);
    const answer = "Self-RAG trains one LM to generate reflection tokens [1], which decide when to retrieve [1]. It uses BART-large as its generator [1].";

    it("call 1 returns valid JSON with an unsupported claim flagged", async () => {
        const r = await judgeFaithfulness({question: "How does Self-RAG decide when to retrieve?", context, answer});
        console.log("faithfulness:", JSON.stringify({status: r.status, faithfulness: r.faithfulness, relevance: r.relevance, claims: r.judge?.["claims"], meta: r.meta}, null, 1));
        expect(r.status).toBe("ok");
        expect(r.total).toBeGreaterThan(0);
        expect(r.faithfulness).toBeLessThan(1); // the BART-large claim is about RAG, not Self-RAG
    }, 180_000);

    it("call 2 returns valid JSON with one verdict per key fact", async () => {
        const r = await judgeCorrectness({...CORRECT_INPUT, question: "How does Self-RAG decide when to retrieve?", answer}, {keepAlive: 0});
        console.log("correctness:", JSON.stringify({status: r.status, correctness: r.correctness, facts: r.judge?.["facts"], meta: r.meta}, null, 1));
        expect(r.status).toBe("ok");
        expect(r.judge["facts"]).toHaveLength(KEY_FACTS.length);
    }, 180_000);
});
