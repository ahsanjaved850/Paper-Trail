import {readdirSync, readFileSync, statSync} from "node:fs";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {describe, expect, it} from "vitest";
import {arxivAbsUrl, resolveAnswer} from "../src/citations.js";
import {API_QUESTION_MAX_CHARS, REFUSAL_SENTENCE} from "../src/config.js";
import {
    answerSegments,
    counterLabel,
    errorMessage,
    formatMs,
    formatPages,
    formatTimings,
    formatUsage,
    isAskResponse,
    isChunkView,
    passageErrorMessage,
    passageMeta,
    questionProblem,
    refusalNote,
    safeArxivUrl,
    sourceDetail,
    sourceLabel,
    timingStages,
    validCitations,
} from "../public/render.js";
import {
    buildAnswer,
    buildCiteButton,
    buildSources,
    buildTimings,
    fillPanelFromChunk,
    fillPanelFromCitation,
    requestJson,
    setArxivLink,
} from "../public/app.js";

// Step 3 A2: the web page. Offline: fake API responses and a small fake document, no server, no browser.

const PUBLIC_DIR = fileURLToPath(new URL("../public/", import.meta.url));

/** Every file under public/, with its path relative to public/. */
function publicFiles(dir = PUBLIC_DIR) {
    return readdirSync(dir).flatMap((name) => {
        const full = path.join(dir, name);
        return statSync(full).isDirectory() ? publicFiles(full) : [{rel: path.relative(PUBLIC_DIR, full), src: readFileSync(full, "utf8")}];
    });
}
const read = (rel) => readFileSync(path.join(PUBLIC_DIR, rel), "utf8");

// ---- fake API responses (shapes from "The API contract", src/types.js) -----------------------------------

/** @returns {import("../src/types.js").Citation} */
function citation(n, over = {}) {
    return {
        n,
        chunkId: `0000000${n}-aaaa-4bbb-8ccc-dddddddddddd`,
        paperId: "2212.10496v1",
        title: "Precise Zero-Shot Dense Retrieval without Relevance Labels",
        section: "3 Methodology › 3.2 HyDE",
        pageStart: 3,
        pageEnd: 3 + (n % 2),
        score: 0.9 - n / 100,
        absUrl: "https://arxiv.org/abs/2212.10496",
        ...over,
    };
}

/** @returns {import("../src/types.js").AskResponse} */
function askResponse(over = {}) {
    return {
        answer: "HyDE first asks an instruction-following model to write a hypothetical document [1], then embeds it [2].",
        citations: [citation(1), citation(2)],
        refused: false,
        refusedBy: null,
        config: "R3",
        configHash: "a063672d",
        traceId: "trace-1",
        timings: {embed_ms: 120, retrieve_ms: 2200, rerank_ms: 1575, rewrite_ms: 0, llm_ms: 9040, total_ms: 13210},
        usage: {prompt_tokens: 1800, output_tokens: 64},
        ...over,
    };
}

/** @returns {import("../src/types.js").AskResponse} */
function refusalResponse(refusedBy = "thresholds") {
    return askResponse({
        answer: REFUSAL_SENTENCE,
        citations: [],
        refused: true,
        refusedBy,
        timings: {embed_ms: 110, retrieve_ms: 900, rerank_ms: 0, rewrite_ms: 0, llm_ms: 0, total_ms: 1050},
        usage: {prompt_tokens: 0, output_tokens: 0},
    });
}

/** @returns {import("../src/types.js").ChunkView} */
function chunkView(over = {}) {
    return {
        chunkId: citation(1).chunkId,
        paperId: "2212.10496v1",
        arxivId: "2212.10496",
        title: "Precise Zero-Shot Dense Retrieval without Relevance Labels",
        year: 2022,
        section: "3 Methodology › 3.2 HyDE",
        pageStart: 3,
        pageEnd: 4,
        text: "HyDE instructs a language model to generate a hypothetical document.",
        absUrl: "https://arxiv.org/abs/2212.10496",
        ...over,
    };
}

// ---- a small fake document: enough for app.js's node builders ---------------------------------------------

class FakeText {
    constructor(data) {
        this.nodeType = 3;
        this.data = String(data);
    }
    get textContent() {
        return this.data;
    }
}

class FakeElement {
    constructor(tag) {
        this.nodeType = 1;
        this.tagName = tag.toUpperCase();
        /** @type {Array<FakeElement | FakeText>} */
        this.children = [];
        this.attributes = new Map();
        this.listeners = {};
        this.hidden = false;
        this.className = "";
        this.type = "";
        this.target = "";
        this.rel = "";
        /** @type {Record<string, string>} */
        this.style = {};
    }
    get textContent() {
        return this.children.map((c) => c.textContent).join("");
    }
    set textContent(value) {
        this.children = value === "" || value == null ? [] : [new FakeText(value)];
    }
    get href() {
        return this.attributes.get("href") ?? "";
    }
    set href(value) {
        this.attributes.set("href", String(value));
    }
    // Any HTML sink fails the test.
    set innerHTML(_v) {
        throw new Error("innerHTML used");
    }
    set outerHTML(_v) {
        throw new Error("outerHTML used");
    }
    insertAdjacentHTML() {
        throw new Error("insertAdjacentHTML used");
    }
    append(...nodes) {
        for (const n of nodes) this.children.push(typeof n === "string" ? new FakeText(n) : n);
    }
    setAttribute(name, value) {
        this.attributes.set(name, String(value));
    }
    getAttribute(name) {
        return this.attributes.has(name) ? this.attributes.get(name) : null;
    }
    hasAttribute(name) {
        return this.attributes.has(name);
    }
    removeAttribute(name) {
        this.attributes.delete(name);
    }
    addEventListener(type, fn) {
        (this.listeners[type] ??= []).push(fn);
    }
    click() {
        for (const fn of this.listeners.click ?? []) fn({type: "click"});
    }
    /** Every element in the subtree, this one included. */
    all() {
        return [this, ...this.children.flatMap((c) => (c instanceof FakeElement ? c.all() : []))];
    }
}

const fakeDoc = /** @type {any} */ ({
    createElement: (tag) => new FakeElement(tag),
    createTextNode: (text) => new FakeText(text),
});

/** Fake panel elements for fillPanelFrom*(). */
function fakePanel() {
    return /** @type {any} */ ({
        title: new FakeElement("h2"),
        meta: new FakeElement("p"),
        text: new FakeElement("blockquote"),
        status: new FakeElement("p"),
        kicker: new FakeElement("p"),
        link: new FakeElement("a"),
    });
}

// =========================================================================================================
// render.js
// =========================================================================================================

describe("answerSegments", () => {
    it("turns each [n] with a matching citation into a marker", () => {
        const r = askResponse();
        expect(answerSegments(r.answer, r.citations)).toEqual([
            {kind: "text", text: "HyDE first asks an instruction-following model to write a hypothetical document "},
            {kind: "cite", n: 1, citation: r.citations[0]},
            {kind: "text", text: ", then embeds it "},
            {kind: "cite", n: 2, citation: r.citations[1]},
            {kind: "text", text: "."},
        ]);
    });

    it("keeps an unmatched [n] as text, merged with its neighbours", () => {
        expect(answerSegments("See [1] and [7] and [x].", [citation(1)])).toEqual([
            {kind: "text", text: "See "},
            {kind: "cite", n: 1, citation: citation(1)},
            {kind: "text", text: " and [7] and [x]."},
        ]);
    });

    it("splits adjacent markers [1][3] into two markers with no empty text between them", () => {
        const cites = [citation(1), citation(3)];
        expect(answerSegments("Both say so [1][3].", cites)).toEqual([
            {kind: "text", text: "Both say so "},
            {kind: "cite", n: 1, citation: cites[0]},
            {kind: "cite", n: 3, citation: cites[1]},
            {kind: "text", text: "."},
        ]);
    });

    it("handles markers at the very start and end", () => {
        const segs = answerSegments("[2]middle[2]", [citation(2)]);
        expect(segs.map((s) => s.kind)).toEqual(["cite", "text", "cite"]);
    });

    it("returns one text run when there are no citations", () => {
        expect(answerSegments("Plain [1] answer.", [])).toEqual([{kind: "text", text: "Plain [1] answer."}]);
        expect(answerSegments("Plain answer.", /** @type {any} */ (undefined))).toEqual([{kind: "text", text: "Plain answer."}]);
    });

    it("shows the refusal sentence as plain text", () => {
        const r = refusalResponse();
        expect(answerSegments(r.answer, r.citations)).toEqual([{kind: "text", text: REFUSAL_SENTENCE}]);
    });

    it("returns [] for an empty or non-string answer", () => {
        expect(answerSegments("", [citation(1)])).toEqual([]);
        expect(answerSegments(/** @type {any} */ (null), [citation(1)])).toEqual([]);
    });

    it("keeps markup-looking text as text (the DOM side inserts it as a text node)", () => {
        const answer = '<img src=x onerror="alert(1)"> [1]';
        const segs = answerSegments(answer, [citation(1)]);
        expect(segs[0]).toEqual({kind: "text", text: '<img src=x onerror="alert(1)"> '});
    });

    it("ignores citations without a valid n and uses the first of duplicate n", () => {
        const first = citation(1, {title: "First"});
        const cites = [citation(0), /** @type {any} */ ({...citation(2), n: "2"}), first, citation(1, {title: "Second"})];
        const segs = answerSegments("[0] [1] [2]", cites);
        expect(segs).toEqual([
            {kind: "text", text: "[0] "},
            {kind: "cite", n: 1, citation: first},
            {kind: "text", text: " [2]"},
        ]);
    });

    it("gives every citation the pipeline returns at least one marker (round trip through resolveAnswer)", () => {
        const chunks = [1, 2, 3].map((i) => ({
            chunkId: `c${i}`, score: 1, source: /** @type {const} */ ("rerank"),
            payload: {
                chunkId: `c${i}`, paperId: "2212.10496v1", arxivId: "2212.10496", year: 2022, title: `T${i}`, section: "",
                pageStart: i, pageEnd: i, charStart: 0, charEnd: 1, text: "t", chunkerVersion: "section_v1",
            },
        }));
        const {answer, citations} = resolveAnswer({answer: "A [1, 3] and B [2-3] and bad [9].", citations: [1, 2, 3]}, chunks);
        const cited = new Set(answerSegments(answer, citations).filter((s) => s.kind === "cite").map((s) => s.n));
        expect([...cited].sort()).toEqual(citations.map((c) => c.n).sort());
    });
});

describe("formatMs and formatTimings", () => {
    it("formats milliseconds under a second as ms, longer as seconds with one decimal", () => {
        expect(formatMs(0)).toBe("0 ms");
        expect(formatMs(849.6)).toBe("850 ms");
        expect(formatMs(999.4)).toBe("999 ms");
        expect(formatMs(999.6)).toBe("1.0 s"); // rounded before choosing the unit
        expect(formatMs(1000)).toBe("1.0 s");
        expect(formatMs(13210)).toBe("13.2 s");
        expect(formatMs(NaN)).toBe("");
        expect(formatMs(-1)).toBe("");
    });

    it("lists total first, then the stages in pipeline order", () => {
        expect(formatTimings(askResponse().timings)).toBe("Total 13.2 s · embed 120 ms · retrieve 2.2 s · rerank 1.6 s · LLM 9.0 s");
    });

    it("drops stages that took 0 ms, such as the LLM for a threshold refusal", () => {
        expect(formatTimings(refusalResponse().timings)).toBe("Total 1.1 s · embed 110 ms · retrieve 900 ms");
    });

    it("includes the rewrite stage when it ran (R4)", () => {
        const t = {...askResponse().timings, rewrite_ms: 5400};
        expect(formatTimings(t)).toBe("Total 13.2 s · rewrite 5.4 s · embed 120 ms · retrieve 2.2 s · rerank 1.6 s · LLM 9.0 s");
    });

    it("copes with missing or bad input", () => {
        expect(formatTimings(null)).toBe("");
        expect(formatTimings(undefined)).toBe("");
        expect(formatTimings(/** @type {any} */ ({total_ms: 500, llm_ms: "fast"}))).toBe("Total 500 ms");
    });
});

describe("timingStages and formatUsage", () => {
    it("lists the stages that ran, in pipeline order, with formatted times", () => {
        expect(timingStages(askResponse().timings)).toEqual([
            {key: "embed_ms", label: "embed", ms: 120, text: "120 ms"},
            {key: "retrieve_ms", label: "retrieve", ms: 2200, text: "2.2 s"},
            {key: "rerank_ms", label: "rerank", ms: 1575, text: "1.6 s"},
            {key: "llm_ms", label: "LLM", ms: 9040, text: "9.0 s"},
        ]);
        expect(timingStages(refusalResponse().timings).map((s) => s.key)).toEqual(["embed_ms", "retrieve_ms"]);
        expect(timingStages(null)).toEqual([]);
    });

    it("formats token counts and says nothing when the answer model was not called", () => {
        expect(formatUsage({prompt_tokens: 1800, output_tokens: 64})).toBe("1,800 prompt tokens · 64 output tokens");
        expect(formatUsage({prompt_tokens: 0, output_tokens: 0})).toBe("");
        expect(formatUsage(/** @type {any} */ ({prompt_tokens: "9", output_tokens: -1}))).toBe("");
        expect(formatUsage(null)).toBe("");
    });

    it("sourceDetail gives section and pages, skipping missing parts", () => {
        expect(sourceDetail(citation(1))).toBe("3 Methodology › 3.2 HyDE · pp. 3–4");
        expect(sourceDetail(/** @type {any} */ ({pageStart: 2}))).toBe("p. 2");
        expect(sourceDetail(null)).toBe("");
    });
});

describe("formatPages", () => {
    it("formats one page and a range", () => {
        expect(formatPages(3, 3)).toBe("p. 3");
        expect(formatPages(3)).toBe("p. 3");
        expect(formatPages(3, 5)).toBe("pp. 3–5");
    });

    it("treats an end before the start as one page, and bad starts as nothing", () => {
        expect(formatPages(5, 3)).toBe("p. 5");
        expect(formatPages(0, 2)).toBe("");
        expect(formatPages(/** @type {any} */ ("3"), 4)).toBe("");
        expect(formatPages(2.5, 4)).toBe("");
    });
});

describe("errorMessage", () => {
    /** @type {Array<[import("../src/types.js").ApiErrorCode, number]>} */
    const CODES = [
        ["BAD_REQUEST", 400], ["NOT_FOUND", 404], ["PAYLOAD_TOO_LARGE", 413], ["INTERNAL", 500],
        ["OLLAMA_UNAVAILABLE", 503], ["QDRANT_UNAVAILABLE", 503], ["RERANKER_UNAVAILABLE", 503], ["BUSY", 503],
    ];
    const err = (code, message = "details") => ({error: {code, message}});

    it("gives a different, non-empty line for every API error code", () => {
        const lines = CODES.map(([code, status]) => errorMessage(err(code, ""), status));
        for (const line of lines) expect(line.length).toBeGreaterThan(10);
        expect(new Set(lines).size).toBe(CODES.length);
    });

    it("names the service that is down", () => {
        expect(errorMessage(err("OLLAMA_UNAVAILABLE"), 503)).toMatch(/Ollama/);
        expect(errorMessage(err("QDRANT_UNAVAILABLE"), 503)).toMatch(/Qdrant/);
        expect(errorMessage(err("RERANKER_UNAVAILABLE"), 503)).toMatch(/reranker/);
        expect(errorMessage(err("BUSY"), 503)).toMatch(/Another question/);
    });

    it("adds the server's message for BAD_REQUEST, trimmed and capped", () => {
        expect(errorMessage(err("BAD_REQUEST", " Unknown config \"R9\". Valid: R0, R3. "), 400))
            .toBe("The question could not be sent. Unknown config \"R9\". Valid: R0, R3.");
        expect(errorMessage(err("BAD_REQUEST", "x".repeat(1000)), 400).length).toBeLessThan(400);
        expect(errorMessage(err("BAD_REQUEST", ""), 400)).toMatch(/Please check it/);
    });

    it("does not show the server's message for other codes", () => {
        expect(errorMessage(err("INTERNAL", "TypeError at /Users/x/src/pipeline.js:12"), 500)).not.toMatch(/TypeError|Users/);
    });

    it("falls back on the status when the body has no known code", () => {
        expect(errorMessage(null, 400)).toMatch(/could not be sent/);
        expect(errorMessage(/** @type {any} */ ({error: {code: "WAT"}}), 404)).toMatch(/passage could not be found/);
        expect(errorMessage(/** @type {any} */ ("<html>"), 413)).toMatch(/too long/);
        expect(errorMessage(null, 502)).toMatch(/went wrong on the server/);
        expect(errorMessage(null, 503)).toMatch(/cannot answer right now/);
        expect(errorMessage(null, 418)).toBe("Unexpected response from the server (HTTP 418). Please try again.");
    });

    it("explains a network failure (status 0)", () => {
        expect(errorMessage(null, 0)).toMatch(/Could not reach the PaperTrail server/);
    });

    it("does not trust inherited keys as codes", () => {
        expect(errorMessage(/** @type {any} */ ({error: {code: "toString"}}), 418)).toMatch(/HTTP 418/);
    });
});

describe("safeArxivUrl", () => {
    it("accepts what the pipeline's arxivAbsUrl builds, new and old style", () => {
        for (const id of ["2212.10496v1", "2005.11401v4", "hep-th/9901001v2"]) {
            const url = arxivAbsUrl(id);
            expect(safeArxivUrl(url)).toBe(url);
        }
    });

    it("rejects anything that is not an https arXiv abstract URL", () => {
        for (const bad of [
            "javascript:alert(1)", "JAVASCRIPT:alert(1)", "data:text/html,x", "http://arxiv.org/abs/2212.10496",
            "https://arxiv.org.evil.com/abs/2212.10496", "https://evil.com/?https://arxiv.org/abs/1",
            "https://arxiv.org/abs/", "https://arxiv.org/pdf/2212.10496", " https://arxiv.org/abs/2212.10496",
            "https://arxiv.org/abs/2212.10496\" onclick=\"x", "https://arxiv.org/abs/2212.10496 x", "//arxiv.org/abs/1",
            "https://arxiv.org/abs/1?x=<b>", "", null, undefined, 42, {},
        ]) {
            expect(safeArxivUrl(bad)).toBeNull();
        }
    });
});

describe("small helpers", () => {
    it("questionProblem rejects empty, whitespace-only and over-long questions", () => {
        expect(questionProblem("", 1000)).toMatch(/Type a question/);
        expect(questionProblem("   \n\t ", 1000)).toMatch(/Type a question/);
        expect(questionProblem("a".repeat(1001), 1000)).toMatch(/1001 characters/);
        expect(questionProblem(`  ${"a".repeat(1000)}  `, 1000)).toBeNull();
        expect(questionProblem("What is HyDE?", 1000)).toBeNull();
    });

    it("counterLabel", () => {
        expect(counterLabel(0, 1000)).toBe("0 / 1000");
        expect(counterLabel(57, 1000)).toBe("57 / 1000");
    });

    it("refusalNote explains each refusal rule and nothing otherwise", () => {
        expect(refusalNote("thresholds")).toMatch(/not asked/);
        expect(refusalNote("rerank_min_score")).toMatch(/reranker/);
        expect(refusalNote("llm")).toMatch(/found no answer/);
        expect(refusalNote(null)).toBe("");
        expect(refusalNote(undefined)).toBe("");
    });

    it("sourceLabel and passageMeta skip missing parts", () => {
        expect(sourceLabel(citation(1))).toBe("Precise Zero-Shot Dense Retrieval without Relevance Labels · 3 Methodology › 3.2 HyDE · pp. 3–4");
        expect(sourceLabel(citation(2, {section: ""}))).toBe("Precise Zero-Shot Dense Retrieval without Relevance Labels · p. 3");
        expect(sourceLabel(null)).toBe("");
        expect(passageMeta(chunkView())).toBe("3 Methodology › 3.2 HyDE · pp. 3–4 · 2022 · 2212.10496v1");
        expect(passageMeta(chunkView({section: "", year: 0}))).toBe("pp. 3–4 · 2212.10496v1");
        expect(passageMeta(citation(2))).toBe("3 Methodology › 3.2 HyDE · p. 3 · 2212.10496v1");
    });

    it("isAskResponse and isChunkView check the fields the page reads", () => {
        expect(isAskResponse(askResponse())).toBe(true);
        expect(isAskResponse(refusalResponse())).toBe(true);
        expect(isAskResponse({error: {code: "INTERNAL", message: "x"}})).toBe(false);
        expect(isAskResponse({answer: "x", citations: null, refused: false})).toBe(false);
        expect(isAskResponse(null)).toBe(false);
        expect(isChunkView(chunkView())).toBe(true);
        expect(isChunkView({title: "t"})).toBe(false);
        expect(isChunkView("text")).toBe(false);
    });
});

describe("passageErrorMessage", () => {
    it("says the passage could not be loaded for request errors on the chunk route", () => {
        const bad = passageErrorMessage({error: {code: "BAD_REQUEST", message: "The chunk id must be a UUID."}}, 400);
        expect(bad).toMatch(/passage could not be loaded/);
        expect(bad).not.toMatch(/question could not be sent/);
        expect(passageErrorMessage({error: {code: "NOT_FOUND", message: "x"}}, 404)).toMatch(/no longer in the index/);
        expect(passageErrorMessage(null, 404)).toMatch(/no longer in the index/);
        expect(passageErrorMessage(null, 400)).toMatch(/passage could not be loaded/);
    });

    it("uses errorMessage for service errors and network failures", () => {
        /** @type {import("../src/types.js").ApiError} */
        const down = {error: {code: "QDRANT_UNAVAILABLE", message: "x"}};
        expect(passageErrorMessage(down, 503)).toBe(errorMessage(down, 503));
        expect(passageErrorMessage(null, 0)).toBe(errorMessage(null, 0));
        expect(passageErrorMessage(null, 500)).toBe(errorMessage(null, 500));
    });
});

describe("validCitations", () => {
    it("keeps contract-shaped citations and drops anything else", () => {
        const good = [citation(1), citation(2)];
        expect(validCitations(good)).toEqual(good);
        expect(validCitations([null, undefined, "1", 3, {n: 1}, {chunkId: "c"}, {n: 0, chunkId: "c"}, {n: 1.5, chunkId: "c"}, citation(3)]))
            .toEqual([citation(3)]);
        expect(validCitations(null)).toEqual([]);
    });
});

// =========================================================================================================
// app.js node builders, on a fake document
// =========================================================================================================

describe("app.js builders", () => {
    it("builds the answer from text nodes and one button per marker", () => {
        const clicks = [];
        const root = /** @type {any} */ (buildAnswer(fakeDoc, askResponse(), (c, b) => clicks.push([c.n, b])));
        const buttons = root.all().filter((e) => e.tagName === "BUTTON");
        expect(buttons.map((b) => b.textContent)).toEqual(["[1]", "[2]"]);
        expect(buttons.every((b) => b.type === "button" && b.getAttribute("aria-controls") === "passage-panel")).toBe(true);
        expect(buttons[0].getAttribute("aria-label")).toBe(`Source 1: ${sourceLabel(citation(1))}`);
        expect(root.textContent).toBe(askResponse().answer);

        buttons[1].click();
        expect(clicks).toEqual([[2, buttons[1]]]);
    });

    it("keeps markup in model text as literal text, never as elements", () => {
        const evil = askResponse({
            answer: '<img src=x onerror="alert(1)"><script>alert(2)</script> [1]',
            citations: [citation(1, {title: '<b onmouseover="x">T</b>'})],
        });
        const root = /** @type {any} */ (buildAnswer(fakeDoc, evil, () => {}));
        const tags = root.all().map((e) => e.tagName);
        expect(tags).not.toContain("IMG");
        expect(tags).not.toContain("SCRIPT");
        expect(tags).not.toContain("B");
        expect(root.textContent).toBe(evil.answer);
        const button = root.all().find((e) => e.tagName === "BUTTON");
        expect(button.getAttribute("aria-label")).toContain('<b onmouseover="x">T</b>');
    });

    it("shows a refusal as a plain answer with a note and no buttons", () => {
        const root = /** @type {any} */ (buildAnswer(fakeDoc, refusalResponse("rerank_min_score"), () => {}));
        expect(root.all().some((e) => e.tagName === "BUTTON")).toBe(false);
        const para = root.all().find((e) => e.tagName === "P" && e.className.includes("answer-text"));
        expect(para.textContent).toBe(REFUSAL_SENTENCE);
        expect(para.className).toContain("refusal");
        expect(root.textContent).toContain(refusalNote("rerank_min_score"));
    });

    it("lists every citation as a source button, also one cited only in the model's list", () => {
        const r = askResponse({citations: [citation(1), citation(2), citation(3)]}); // [3] is not inline
        const clicks = [];
        const root = /** @type {any} */ (buildSources(fakeDoc, r.citations, (c) => clicks.push(c.n)));
        const buttons = root.all().filter((e) => e.tagName === "BUTTON");
        expect(buttons).toHaveLength(3);
        // Two lines per card: the paper title, then section and pages; the full label stays in aria-label.
        const spans = buttons[2].all().filter((e) => e.tagName === "SPAN");
        expect(spans.find((e) => e.className === "source-n").textContent).toBe("[3]");
        expect(spans.find((e) => e.className === "source-title").textContent).toBe(citation(3).title);
        expect(spans.find((e) => e.className === "source-detail").textContent).toBe(sourceDetail(citation(3)));
        expect(buttons[2].getAttribute("aria-label")).toBe(`Source 3: ${sourceLabel(citation(3))}`);
        buttons[2].click();
        expect(clicks).toEqual([3]);
        expect(buildSources(fakeDoc, [], () => {})).toBeNull();
    });

    it("does not throw on malformed citations in a 200 body (a server bug outside the contract)", () => {
        const broken = askResponse({citations: /** @type {any} */ ([null, citation(1), "2"])});
        const answer = /** @type {any} */ (buildAnswer(fakeDoc, broken, () => {}));
        expect(answer.all().filter((e) => e.tagName === "BUTTON")).toHaveLength(1);
        const sources = /** @type {any} */ (buildSources(fakeDoc, broken.citations, () => {}));
        expect(sources.all().filter((e) => e.tagName === "BUTTON")).toHaveLength(1);
        expect(buildSources(fakeDoc, /** @type {any} */ ([null]), () => {})).toBeNull();
    });

    it("buildTimings draws one bar segment per stage that ran, sized by its time, with a text label", () => {
        const root = /** @type {any} */ (buildTimings(fakeDoc, askResponse()));
        const head = root.all().find((e) => e.className === "timing-head");
        expect(head.textContent).toBe("R3 · 13.2 s total · 1,800 prompt tokens · 64 output tokens");
        const segs = root.all().filter((e) => e.className.startsWith("seg "));
        expect(segs.map((e) => [e.className, e.style.flexGrow])).toEqual([
            ["seg seg-embed_ms", "120"],
            ["seg seg-retrieve_ms", "2200"],
            ["seg seg-rerank_ms", "1575"],
            ["seg seg-llm_ms", "9040"],
        ]);
        const bar = root.all().find((e) => e.className === "timing-bar");
        expect(bar.getAttribute("role")).toBe("img");
        expect(bar.getAttribute("aria-label")).toBe("Time per stage: embed 120 ms, retrieve 2.2 s, rerank 1.6 s, LLM 9.0 s");

        // A refusal before the LLM: no LLM segment, no token counts.
        const refused = /** @type {any} */ (buildTimings(fakeDoc, refusalResponse()));
        expect(refused.all().find((e) => e.className === "timing-head").textContent).toBe("R3 · 1.1 s total");
        expect(refused.all().filter((e) => e.className.startsWith("seg ")).map((e) => e.className)).toEqual(["seg seg-embed_ms", "seg seg-retrieve_ms"]);

        expect(buildTimings(fakeDoc, askResponse({timings: /** @type {any} */ (null)}))).toBeNull();
    });

    it("buildCiteButton labels a button [n] by default", () => {
        const b = /** @type {any} */ (buildCiteButton(fakeDoc, citation(4), () => {}));
        expect(b.textContent).toBe("[4]");
        expect(b.getAttribute("aria-expanded")).toBe("false");
    });

    it("setArxivLink sets only arXiv abstract links, and hides the link otherwise", () => {
        const link = /** @type {any} */ (new FakeElement("a"));
        expect(setArxivLink(link, "https://arxiv.org/abs/2212.10496")).toBe(true);
        expect(link.href).toBe("https://arxiv.org/abs/2212.10496");
        expect(link.target).toBe("_blank");
        expect(link.rel).toBe("noopener noreferrer");
        expect(link.hidden).toBe(false);

        expect(setArxivLink(link, "javascript:alert(1)")).toBe(false);
        expect(link.hasAttribute("href")).toBe(false);
        expect(link.hidden).toBe(true);
    });

    it("fills the panel from the citation, then from the fetched chunk, as text", () => {
        const els = fakePanel();
        fillPanelFromCitation(els, citation(1));
        expect(els.kicker.textContent).toBe("Source [1]");
        expect(els.title.textContent).toBe(citation(1).title);
        expect(els.meta.textContent).toBe(passageMeta(citation(1)));
        expect(els.link.href).toBe("https://arxiv.org/abs/2212.10496");

        els.status.textContent = "Loading the passage…";
        const chunk = chunkView({text: "<iframe src=//evil></iframe> real text", absUrl: "javascript:alert(1)"});
        fillPanelFromChunk(els, chunk);
        expect(els.text.textContent).toBe(chunk.text);
        expect(els.text.children.every((c) => c instanceof FakeText)).toBe(true);
        expect(els.meta.textContent).toBe("3 Methodology › 3.2 HyDE · pp. 3–4 · 2022 · 2212.10496v1");
        expect(els.status.textContent).toBe("");
        expect(els.link.hasAttribute("href")).toBe(false); // a bad absUrl from the server hides the link
        expect(els.link.hidden).toBe(true);
    });
});

describe("requestJson", () => {
    const res = (status, body) => ({ok: status >= 200 && status < 300, status, json: async () => (body instanceof Error ? Promise.reject(body) : body)});

    it("returns the parsed body and status", async () => {
        const calls = [];
        const fetchImpl = /** @type {any} */ (async (url, init) => (calls.push([url, init]), res(200, askResponse())));
        const out = await requestJson(fetchImpl, "/api/ask", {method: "POST", headers: {"content-type": "application/json"}, body: "{}"});
        expect(out).toEqual({ok: true, status: 200, body: askResponse()});
        expect(calls[0][1].headers).toEqual({accept: "application/json", "content-type": "application/json"});
        expect(calls[0][1].method).toBe("POST");
    });

    it("passes API errors through for errorMessage", async () => {
        const body = {error: {code: "OLLAMA_UNAVAILABLE", message: "Ollama not reachable"}};
        const out = await requestJson(/** @type {any} */ (async () => res(503, body)), "/api/ask");
        expect(out).toEqual({ok: false, status: 503, body});
        expect(errorMessage(out.body, out.status)).toMatch(/Ollama/);
    });

    it("never throws: network failure is status 0, a non-JSON body is null", async () => {
        const down = await requestJson(/** @type {any} */ (async () => { throw new TypeError("Failed to fetch"); }), "/api/ask");
        expect(down).toEqual({ok: false, status: 0, body: null});
        const html = await requestJson(/** @type {any} */ (async () => res(502, new SyntaxError("Unexpected token <"))), "/api/ask");
        expect(html).toEqual({ok: false, status: 502, body: null});
    });
});

// =========================================================================================================
// Static checks over public/
// =========================================================================================================

describe("public/ static checks", () => {
    const files = publicFiles();

    it("has the page's four files", () => {
        expect(files.map((f) => f.rel).sort()).toEqual(["app.js", "index.html", "render.js", "styles.css"]);
    });

    it("uses no HTML sinks or code-from-string anywhere (A3.9)", () => {
        const banned = [
            /innerHTML/i, /outerHTML/i, /insertAdjacentHTML/i, /\.\s*write(ln)?\s*\(/, /\[\s*["'`]write(ln)?["'`]\s*\]/,
            /srcdoc/i, /createContextualFragment/, /setHTMLUnsafe/, /parseHTMLUnsafe/, /DOMParser/, /\beval\s*\(/,
            /\bFunction\s*\(/, /javascript:/i, /setTimeout\s*\(\s*["'`]/, /setInterval\s*\(\s*["'`]/,
            /setAttribute(NS)?\s*\([^)]*["'`]on[a-z]+["'`]/i, /\.\s*on[a-z]+\s*=(?!=)/,
        ];
        const hits = files.flatMap((f) => banned.filter((re) => re.test(f.src)).map((re) => `${f.rel}: ${re}`));
        expect(hits).toEqual([]);
    });

    it("sets every href in app.js through the https://arxiv.org/abs/ check", () => {
        const src = read("app.js");
        // Exactly one href write in the whole file, inside setArxivLink(), from a variable that holds
        // safeArxivUrl()'s result (null-checked just before).
        const writes = [...src.matchAll(/\.\s*href\s*=(?!=)/g)];
        expect(writes).toHaveLength(1);
        const fn = src.match(/export function setArxivLink\(link, url\) \{([\s\S]*?)\n\}/)?.[1] ?? "";
        expect(fn).toMatch(/^\s*const href = safeArxivUrl\(url\);\s*if \(!href\) \{/);
        expect(fn).toMatch(/\n\s*link\.href = href;\n/);
        expect(fn.match(/(?<![.\w$])href\s*=(?!=)/g)).toEqual(["href ="]); // only the const: never reassigned after the check
        // No other way of pointing the page or a link somewhere.
        for (const f of files.filter((x) => x.rel.endsWith(".js"))) {
            expect(f.src, f.rel).not.toMatch(/setAttribute(NS)?\s*\([^)]*["'`](href|src|action|formaction|xlink:href)["'`]/i);
            expect(f.src, f.rel).not.toMatch(/\[\s*["'`]href["'`]\s*\]|\bhref\s*:/);
            expect(f.src, f.rel).not.toMatch(/\blocation\s*(\.\s*href\s*)?=(?!=)|\blocation\s*\.\s*(assign|replace)\s*\(/);
            expect(f.src, f.rel).not.toMatch(/\bwindow\s*\.\s*open\s*\(|\.src\s*=(?!=)|\.action\s*=(?!=)/);
        }
    });

    it("loads nothing from other origins: no CDNs, external fonts or inline script", () => {
        const html = read("index.html");
        const css = read("styles.css");
        expect(css).not.toMatch(/@import|url\(/i);
        const refs = [...html.matchAll(/\b(?:src|href)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/gi)].map((m) => m[1] ?? m[2] ?? m[3]);
        expect(refs.length).toBeGreaterThanOrEqual(3);
        for (const ref of refs) expect(ref).toMatch(/^(\.\/[\w.-]+|data:,)$/);
        expect(html).not.toMatch(/<script(?![^>]*\bsrc=)[^>]*>/); // every script tag has a src
        expect(html).not.toMatch(/\son[a-z]+\s*=/i); // no inline event handlers
        const csp = html.match(/http-equiv="Content-Security-Policy"\s+content="([^"]+)"/)?.[1] ?? "";
        expect(csp).toMatch(/default-src 'self'/);
        expect(csp).toMatch(/script-src 'self'(;|$)/);
        expect(csp).toMatch(/style-src 'self'(;|$)/);
        expect(csp).toMatch(/connect-src 'self'(;|$)/);
        expect(csp).toMatch(/object-src 'none'/);
        expect(csp).not.toMatch(/unsafe-inline|unsafe-eval|\*|https?:/);
        // The only absolute URL in the page's code is the arXiv prefix check.
        for (const f of files) {
            const urls = [...f.src.matchAll(/https?:\/\/[^\s"'`)]+/g)].map((m) => m[0]);
            for (const url of urls) expect(url, f.rel).toMatch(/^https:\/\/arxiv\.org\/abs\/?(<id>)?$/);
        }
    });

    it("opens the arXiv link in a new tab with rel=noopener noreferrer", () => {
        const html = read("index.html");
        const link = html.match(/<a\b[^>]*id="passage-link"[^>]*>/)?.[0] ?? "";
        expect(link).toMatch(/target="_blank"/);
        expect(link).toMatch(/rel="noopener noreferrer"/);
        expect(link).not.toMatch(/\bhref=/); // set only by setArxivLink()
    });

    it("caps the question at API_QUESTION_MAX_CHARS and shows the counter", () => {
        const html = read("index.html");
        const textarea = html.match(/<textarea\b[^>]*>/)?.[0] ?? "";
        expect(textarea).toMatch(new RegExp(`maxlength="${API_QUESTION_MAX_CHARS}"`));
        expect(html).toContain(`>${counterLabel(0, API_QUESTION_MAX_CHARS)}<`);
        expect(read("app.js")).toMatch(/question\.maxLength/);
    });

    it("every element id app.js looks up exists in index.html", () => {
        const html = read("index.html");
        const ids = [...read("app.js").matchAll(/byId\("([^"]+)"\)/g)].map((m) => m[1]);
        expect(ids.length).toBeGreaterThan(10);
        for (const id of ids) expect(html, id).toContain(`id="${id}"`);
        expect(html).toContain('id="passage-panel"'); // the cite buttons' aria-controls target
    });

    it("loads app.js as a module, and app.js does not touch the DOM on import", () => {
        expect(read("index.html")).toMatch(/<script type="module" src="\.\/app\.js"><\/script>/);
        // This file imported app.js in Node, where there is no document: getting here means init() did not run.
        expect(typeof globalThis.document).toBe("undefined");
    });

    it("render.js has no DOM access, so it stays importable in Node", () => {
        const src = read("render.js").replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, "");
        expect(src).not.toMatch(/\b(document|window|navigator|localStorage|fetch)\b/);
    });
});
