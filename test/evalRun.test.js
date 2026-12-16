// Unit tests for the eval runner (src/eval/run.js), the ablation table (src/eval/ablation.js) and the
// report helpers B2 added (src/eval/report.js). Offline: fake phase files, a fake corpus, fake LLMs, a fake
// ask() and a fake Ollama API; no Qdrant, OpenAI, reranker or Ollama call.

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterEach, beforeEach, describe, expect, it, vi} from "vitest";
import {CHAT_MODEL, LLM_OPTIONS, REFUSAL_SENTENCE} from "../src/config.js";
import {ask, configHash, resolveConfig, retrieve} from "../src/pipeline.js";
import {chunkIdFor, paperSearchText} from "../src/prepareChunks.js";
import {buildBM25Index} from "../src/retrieval/bm25Memory.js";
import * as ablation from "../src/eval/ablation.js";
import * as report from "../src/eval/report.js";
import {
    GEN_JUDGE_CONFIGS,
    RERANK_TUNE_GRID,
    compactRanked,
    followUpCommand,
    parseArgs,
    percentile,
    pipelineSupportsRetrieved,
    planSteps,
    refusedByOf,
    replayRetrieved,
    rerankRefusal,
    retrievalLatencyMs,
    runGeneratePhase,
    runPaths,
    runRetrievePhase,
    splitAtRerankerBarrier,
    summarizeMemory,
    summarizeRetrievePhase,
    sweepRerankThresholds,
    sweepThresholds,
    topRerankScore,
    usage,
    usesReranker,
    usesRewriter,
} from "../src/eval/run.js";

// ---------------------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------------------

const PAPER = "2310.11511v1";

/** A paper chunk with the full PRD §5.2 payload at a chosen offset. @returns {any} */
function chunk(n, text, start) {
    const chunkId = chunkIdFor(PAPER, "section_v1", text);
    return {
        chunkId,
        searchText: paperSearchText("Self-RAG", `Section ${n}`, text),
        payload: {chunkId, paperId: PAPER, arxivId: "2310.11511", title: "Self-RAG", year: 2023, section: `Section ${n}`, pageStart: n, pageEnd: n, charStart: start, charEnd: start + text.length, text, chunkerVersion: "section_v1"},
    };
}

const A = chunk(1, "Self-RAG trains a single language model to generate reflection tokens that decide when to retrieve passages on demand.", 0);
const B = chunk(2, "HyDE instructs a language model to write a hypothetical document and then embeds that document for dense retrieval.", 1000);
const C = chunk(3, "Dense passage retrieval encodes questions and passages with two independent BERT encoders trained on question answer pairs.", 2000);
const D = chunk(4, "A cross-encoder reranker scores each query and passage pair jointly and re-sorts the candidate list by that score.", 3000);
const CHUNKS = [A, B, C, D];

/** The Corpus shape run.js builds from the real papers, from four chunks. @returns {any} */
function fakeCorpus() {
    return {
        chunkMap: new Map(CHUNKS.map((c) => [c.chunkId, c.payload])),
        payloads: CHUNKS.map((c) => c.payload),
        bm25Index: buildBM25Index(CHUNKS),
        texts: new Map(),
        textMismatches: [],
    };
}

const span = (c) => ({paperId: PAPER, quote: c.payload.text, required: true, charStart: c.payload.charStart, charEnd: c.payload.charEnd});

/** @returns {any[]} */
function fakeItems() {
    const base = {split: "test", difficulty: "easy", reference_answer: "ref", key_facts: ["fact"], evidence: []};
    return [
        {...base, id: "q1", type: "method", answerable: true, question: "How does Self-RAG decide when to retrieve with reflection tokens?"},
        {...base, id: "q2", type: "factoid", answerable: true, question: "Which encoders does dense passage retrieval use for questions and passages?"},
        {...base, id: "q3", type: "unanswerable", answerable: false, question: "How do I bake sourdough bread at home?", key_facts: []},
    ];
}
const EVIDENCE = new Map([["q1", [span(A)]], ["q2", [span(C)]], ["q3", []]]);

/** A hand-built R3-like config, so these tests don't depend on pipeline.js's in-progress R3. @returns {any} */
function r3Config(extra = {}) {
    return {id: "R3", description: "R2n + reranker", retrievers: ["dense", "sparse"], fusion: "qdrant_rrf", reranker: {model: "Xenova/bge-reranker-base", dtype: "q8"}, rerankTopN: 20, rerankMinScore: null, denseScoreThreshold: 0.3, bm25MinScore: 8, finalTopK: 2, evalTopK: 20, chatModel: CHAT_MODEL, llmOptions: {...LLM_OPTIONS}, ...extra};
}

/** A reranked item as B1's R3 returns it. @returns {any} */
const reranked = (c, rerankScore, fusedScore) => ({chunkId: c.chunkId, payload: c.payload, score: rerankScore, source: "rerank", fusedScore, rerankScore});

/** Fake R3 retrieve(): fixed reranked lists per question; the sourdough question is refused by the rerank rule. */
function fakeR3Retrieve() {
    return vi.fn(async (question, cfg, _deps = {}) => {
        const bake = question.includes("bake");
        const ranked = question.includes("Self-RAG") ? [reranked(A, 4.2, 0.031), reranked(B, -1.5, 0.03)]
            : question.includes("encoders") ? [reranked(D, 0.8, 0.032), reranked(C, 0.6, 0.016)]
                : [reranked(B, -7.6, 0.02)];
        return {
            config: cfg, configHash: "r3hash00000", ranked,
            lists: {dense: null, bm25: null, sparse: null, fused: ranked.map((r) => ({chunkId: r.chunkId, payload: r.payload, score: r.fusedScore, source: "rrf"}))},
            candidates: ranked.length,
            timings_ms: {embed: 4, retrieve: 120, rerank: 1500, rewrite: 0},
            tokens: {embed_query: 9},
            queries: [question], rewrite: null,
            refusedBy: bake ? "rerank_min_score" : null,
        };
    });
}

const fakeEmbedder = {uncached: () => [], countTokens: () => 9};

/** Fake Ollama HTTP API for the generate phase. @returns {any} */
function fakeApi() {
    return {
        host: "http://127.0.0.1:11434",
        version: async () => "test",
        digests: async () => ({[CHAT_MODEL]: "sha256:fake"}),
        loaded: async () => [],
        unload: vi.fn(async () => ({})),
    };
}

/** Fake answer model: cites [1]. @returns {any} */
function fakeProvider() {
    return {
        id: "ollama",
        model: CHAT_MODEL,
        health: vi.fn(async () => {}),
        generate: vi.fn(async () => ({
            text: JSON.stringify({answer: "It uses reflection tokens [1].", citations: [1]}),
            model: CHAT_MODEL,
            usage: {promptTokens: 300, outputTokens: 12},
            timings: {totalMs: 2100, loadMs: 100, prefillMs: 800, genMs: 1200},
        })),
    };
}

/** An in-memory stand-in for the JSONL gen cache (never touches .cache/). @returns {any} */
function memoryCache() {
    const m = new Map();
    return {get: (k) => m.get(k), set: (k, v) => m.set(k, v)};
}

/** A full metric record (every key summarizeRetrieval averages). */
function metrics(over = {}) {
    const base = {"hit@1": 0, "hit@5": 0, "hit@10": 0, "hit@20": 0, "evidence_recall@1": 0, "evidence_recall@5": 0, "evidence_recall@10": 0, "evidence_recall@20": 0, "mrr@10": 0, "ndcg@10": 0, "paper_hit@5": 1};
    return {...base, ...over};
}

let tmp;
beforeEach(() => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-evalrun-"));
});
afterEach(() => {
    fs.rmSync(tmp, {recursive: true, force: true});
});

// ---------------------------------------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------------------------------------

describe("percentile", () => {
    it("interpolates between closest ranks (numpy's default)", () => {
        expect(percentile([1, 2, 3, 4], 50)).toBe(2.5);
        expect(percentile([10, 20, 30], 0)).toBe(10);
        expect(percentile([10, 20, 30], 100)).toBe(30);
        expect(percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95)).toBeCloseTo(9.55, 10);
    });
    it("ignores non-numbers and sorts its input; null for no values", () => {
        expect(percentile([5, null, NaN, 1, undefined, 3], 50)).toBe(3);
        expect(percentile([], 50)).toBeNull();
        expect(percentile([null, NaN], 50)).toBeNull();
    });
});

describe("summarizeMemory", () => {
    it("counts pressure levels, takes the worst and summarizes free memory and swap", () => {
        const s = summarizeMemory([
            {level: "green", free_pct: 40, swap_used_mb: 100},
            {level: "yellow", free_pct: 15, swap_used_mb: 900},
            {level: "yellow", free_pct: 20, swap_used_mb: NaN},
            {level: "green", free_pct: NaN, swap_used_mb: 300},
        ]);
        expect(s.samples).toBe(4);
        expect(s.levels).toEqual({green: 2, yellow: 2, red: 0});
        expect(s.worst).toBe("yellow");
        expect(s.free_pct_min).toBe(15);
        expect(s.free_pct_median).toBe(20);
        expect(s.swap_used_mb).toEqual({start: 100, max: 900, end: 300});
    });
    it("red beats yellow; no samples gives null", () => {
        expect(summarizeMemory([{level: "yellow", free_pct: 1, swap_used_mb: 1}, {level: "red", free_pct: 1, swap_used_mb: 1}]).worst).toBe("red");
        expect(summarizeMemory([])).toBeNull();
    });
});

describe("pairedBootstrap (report.js)", () => {
    it("is deterministic for a seed and counts wins, ties and losses", () => {
        const diffs = [0.5, 0, 0, -0.25, 1, 0];
        const a = report.pairedBootstrap(diffs, {resamples: 2000, seed: 7});
        const b = report.pairedBootstrap(diffs, {resamples: 2000, seed: 7});
        expect(a).toEqual(b);
        expect(a.n).toBe(6);
        expect(a.mean).toBeCloseTo(0.208333, 5);
        expect([a.wins, a.ties, a.losses]).toEqual([2, 3, 1]);
        expect(a.lo).toBeLessThanOrEqual(a.mean);
        expect(a.hi).toBeGreaterThanOrEqual(a.mean);
    });
    it("all-zero differences give a [0, 0] CI; no pairs gives nulls", () => {
        expect(report.pairedBootstrap([0, 0, 0], {resamples: 100})).toMatchObject({mean: 0, lo: 0, hi: 0, ties: 3});
        expect(report.pairedBootstrap([])).toMatchObject({n: 0, mean: null, lo: null, hi: null});
    });
    it("a uniformly positive difference gives a CI above 0", () => {
        const b = report.pairedBootstrap(new Array(20).fill(0.1), {resamples: 500});
        expect(b.lo).toBeGreaterThan(0);
    });
});

describe("config helpers", () => {
    it("usesReranker / usesRewriter read B1's fields (id fallback for R3/R4)", () => {
        expect(usesReranker(r3Config())).toBe(true);
        expect(usesReranker({id: "R4"})).toBe(true);
        expect(usesReranker(resolveConfig("R2"))).toBe(false);
        expect(usesRewriter({multiQueryN: 3})).toBe(true);
        expect(usesRewriter(r3Config())).toBe(false);
        expect(usesRewriter(resolveConfig("R0"))).toBe(false);
    });
    it("retrievalLatencyMs sums embed + retrieve + rerank + rewrite; Step 1 records have two of them", () => {
        expect(retrievalLatencyMs({embed: 4, retrieve: 120, rerank: 1500, rewrite: 6000})).toBe(7624);
        expect(retrievalLatencyMs({embed: 63, retrieve: 965})).toBe(1028);
        expect(retrievalLatencyMs(undefined)).toBeNull();
    });
    it("refusedByOf takes B1's refusedBy, else an empty list means thresholds", () => {
        expect(refusedByOf({refusedBy: "rerank_min_score", ranked: [1]})).toBe("rerank_min_score");
        expect(refusedByOf({refusedBy: null, ranked: []})).toBeNull();
        expect(refusedByOf({ranked: []})).toBe("thresholds");
        expect(refusedByOf({ranked: [1]})).toBeNull();
    });
    it("pipelineSupportsRetrieved looks for B1's retrievalRefusal export", () => {
        expect(pipelineSupportsRetrieved({retrievalRefusal: () => null})).toBe(true);
        expect(pipelineSupportsRetrieved({ask: () => null})).toBe(false);
    });
});

// ---------------------------------------------------------------------------------------------------------
// CLI: parseArgs, planSteps, the reranker barrier
// ---------------------------------------------------------------------------------------------------------

describe("parseArgs (eval)", () => {
    it("defaults to R2, no phase, the Step 1 tune candidate", () => {
        const o = parseArgs(["--split", "test"]);
        expect(o).toMatchObject({configs: ["R2"], split: "test", phase: null, runId: null, overrides: {}, candidate: {bm25: 11, dense: 0.3}, candidateRerank: null});
    });
    it("takes a comma list of configs and of phases", () => {
        const o = parseArgs(["--split", "test", "--config", "R0,R2", "--phase", "generate, judge", "--run-id", "x-1"]);
        expect(o.configs).toEqual(["R0", "R2"]);
        expect(o.phase).toBe("generate,judge");
        expect(o.runId).toBe("x-1");
    });
    it("refuses unknown, combined or repeated phases", () => {
        expect(() => parseArgs(["--split", "dev", "--phase", "rank"])).toThrow(/Unknown --phase "rank"/);
        expect(() => parseArgs(["--split", "dev", "--phase", "all,judge"])).toThrow(/cannot be combined/);
        expect(() => parseArgs(["--split", "dev", "--phase", "tune,retrieve"])).toThrow(/cannot be combined/);
        expect(() => parseArgs(["--split", "dev", "--phase", "judge,judge"])).toThrow(/listed twice/);
    });
    it("tune: dev only, one config; --candidate-rerank only with tune", () => {
        expect(() => parseArgs(["--split", "test", "--phase", "tune"])).toThrow(/dev split only/);
        expect(() => parseArgs(["--split", "dev", "--phase", "tune", "--config", "R0,R2"])).toThrow(/one config/);
        expect(parseArgs(["--split", "dev", "--phase", "tune", "--candidate-rerank", "-2.5"]).candidateRerank).toBe(-2.5);
        expect(() => parseArgs(["--split", "dev", "--candidate-rerank", "1"])).toThrow(/--phase tune/);
        expect(() => parseArgs(["--split", "dev", "--phase", "tune", "--candidate-rerank", "x"])).toThrow(/needs a number/);
    });
    it("refuses threshold overrides on test, unknown configs and a missing split", () => {
        expect(() => parseArgs(["--split", "test", "--bm25-min-score", "9"])).toThrow(/dev split only/);
        expect(parseArgs(["--split", "dev", "--bm25-min-score", "9"]).overrides).toEqual({bm25MinScore: 9});
        expect(() => parseArgs(["--split", "test", "--config", "R9"])).toThrow(/Unknown config "R9"/);
        expect(() => parseArgs([])).toThrow(/--split must be dev or test/);
        expect(() => parseArgs(["--split"])).toThrow(/needs a value/);
        expect(parseArgs(["--help"]).help).toBe(true);
    });
});

describe("usage (--help)", () => {
    it("lists every config, the Step 2 ids, the ★ configs and the phases", () => {
        const text = usage();
        for (const id of ["R0", "R1m", "R2", "R1q", "R2n", "R2-t", "R3", "R4"]) expect(text).toMatch(new RegExp(`^  ${id.replace("-", "\\-")} `, "m"));
        for (const p of ["retrieve", "generate", "judge", "all", "tune"]) expect(text).toMatch(new RegExp(`^  ${p} `, "m"));
        expect(text).toContain("--candidate-rerank");
        expect(GEN_JUDGE_CONFIGS).toEqual(["R2", "R3"]);
    });
});

describe("planSteps", () => {
    it("default plan: retrieve every config, then generate + judge for the ★ configs (R2, R3)", () => {
        const configs = ["R0", "R2", "R3"].filter((id) => usage().includes(`  ${id} `));
        const steps = planSteps(configs, null);
        const retrieves = steps.filter((s) => s.phase === "retrieve").map((s) => s.config);
        expect(retrieves).toEqual(configs);
        expect(steps.slice(configs.length)).toEqual(configs.filter((id) => GEN_JUDGE_CONFIGS.includes(id)).flatMap((config) => [{phase: "generate", config}, {phase: "judge", config}]));
    });
    it("a comma list runs each phase for every config, in the listed order", () => {
        expect(planSteps(["R2", "R0"], "generate,judge")).toEqual([
            {phase: "generate", config: "R0"}, {phase: "generate", config: "R2"},
            {phase: "judge", config: "R0"}, {phase: "judge", config: "R2"},
        ]);
        expect(planSteps(["R2"], "all").map((s) => s.phase)).toEqual(["retrieve", "generate", "judge"]);
        expect(planSteps(["R1m"], "retrieve")).toEqual([{phase: "retrieve", config: "R1m"}]);
    });
});

describe("splitAtRerankerBarrier", () => {
    const loads = (id) => id === "R3" || id === "R4";
    it("defers every generate/judge step after a reranking retrieve to a fresh process", () => {
        const steps = [
            {phase: "retrieve", config: "R2"}, {phase: "retrieve", config: "R3"},
            {phase: "generate", config: "R2"}, {phase: "judge", config: "R2"},
            {phase: "generate", config: "R3"}, {phase: "judge", config: "R3"},
        ];
        const {now, later} = splitAtRerankerBarrier(steps, loads);
        expect(now).toEqual(steps.slice(0, 2));
        expect(later).toEqual(steps.slice(2));
    });
    it("keeps everything when no reranking config retrieves (replaying R3 needs no reranker)", () => {
        const steps = [{phase: "generate", config: "R3"}, {phase: "judge", config: "R3"}];
        expect(splitAtRerankerBarrier(steps, loads)).toEqual({now: steps, later: []});
        const r2 = planSteps(["R2"], null);
        expect(splitAtRerankerBarrier(r2, loads)).toEqual({now: r2, later: []});
    });
    it("LLM steps before the reranker loads stay; retrieve steps after it stay too", () => {
        const steps = [{phase: "judge", config: "R2"}, {phase: "retrieve", config: "R4"}, {phase: "retrieve", config: "R0"}, {phase: "judge", config: "R0"}];
        const {now, later} = splitAtRerankerBarrier(steps, loads);
        expect(now).toEqual(steps.slice(0, 3));
        expect(later).toEqual([{phase: "judge", config: "R0"}]);
    });
    it("followUpCommand names the deferred configs and phases, the run id and any overrides", () => {
        const later = [{phase: "generate", config: "R2"}, {phase: "generate", config: "R3"}, {phase: "judge", config: "R2"}, {phase: "judge", config: "R3"}];
        expect(followUpCommand({split: "test", runId: "2026-12-16-test-abcd1234", later})).toBe("npm run eval -- --split test --config R2,R3 --phase generate,judge --run-id 2026-12-16-test-abcd1234");
        expect(followUpCommand({split: "dev", runId: "r", later: later.slice(0, 1), overrides: {bm25MinScore: 9}})).toBe("npm run eval -- --split dev --config R2 --phase generate --run-id r --bm25-min-score 9");
    });
});

// ---------------------------------------------------------------------------------------------------------
// Tune sweeps
// ---------------------------------------------------------------------------------------------------------

describe("sweepThresholds (R2 tune)", () => {
    it("filters the raw lists exactly as the retrievers do and reports refusals and gaps", () => {
        const rows = [
            {id: "q1", answerable: true, kind: "answerable", raw: {dense: [{...reranked(A, 0, 0), score: 0.5, source: "dense"}], bm25: [{chunkId: A.chunkId, payload: A.payload, score: 12, source: "bm25"}]}},
            {id: "p1", answerable: false, kind: "probe", raw: {dense: [{chunkId: B.chunkId, payload: B.payload, score: 0.2, source: "dense"}], bm25: [{chunkId: B.chunkId, payload: B.payload, score: 9, source: "bm25"}]}},
        ];
        const evidence = new Map([["q1", [span(A)]], ["p1", []]]);
        const out = sweepThresholds({rows: /** @type {any} */ (rows), evidence, collection: CHUNKS.map((c) => c.payload), rrfK: 60, topN: 20, grid: {bm25: [0, 10], dense: [0, 0.3]}});
        expect(out.grid).toHaveLength(4);
        const at = (b, d) => out.grid.find((r) => r.bm25_min_score === b && r.dense_score_threshold === d);
        expect(at(0, 0).refused_before_llm.probes).toEqual([]);
        expect(at(10, 0.3).refused_before_llm.probes).toEqual(["p1"]);
        expect(at(10, 0).refused_before_llm.probes).toEqual([]); // dense 0.2 still passes
        expect(at(10, 0.3).loses_dev_metric).toBe(false);
        expect(out.baseline.metrics.R2["hit@1"]).toBe(1);
        expect(out.gaps.bm25.best_gold_per_answerable.q1).toBe(12);
        expect(out.gaps.dense.top_per_probe.p1).toBe(0.2);
    });
});

describe("rerank refusal helpers", () => {
    it("topRerankScore reads the top item; rerankRefusal applies B1's rule", () => {
        expect(topRerankScore([reranked(A, 1.5, 0.1), reranked(B, 3, 0.1)])).toBe(1.5);
        expect(topRerankScore([])).toBeNull();
        expect(topRerankScore([{chunkId: "x", payload: A.payload, score: 0.03, source: "rrf"}])).toBeNull();
        expect(rerankRefusal([], 0)).toBe("thresholds");
        expect(rerankRefusal([reranked(A, -3, 0.1)], null)).toBeNull();
        expect(rerankRefusal([reranked(A, -3, 0.1)], -2)).toBe("rerank_min_score");
        expect(rerankRefusal([reranked(A, -2, 0.1)], -2)).toBeNull(); // below, not at
    });
});

describe("sweepRerankThresholds (R3 tune)", () => {
    const X = A;
    const Y = B;
    const Z = C;
    const rows = [
        {id: "a1", answerable: true, kind: "answerable", ranked: [reranked(X, 3.0, 0.03), reranked(Y, 1.0, 0.02)]},
        {id: "a2", answerable: true, kind: "answerable", ranked: [reranked(Y, 0.5, 0.03), reranked(Z, 0.2, 0.02)]},
        {id: "u1", answerable: false, kind: "unanswerable", ranked: [reranked(Y, -1, 0.03)]},
        {id: "p1", answerable: false, kind: "probe", ranked: [reranked(Y, -6, 0.03)]},
        {id: "p2", answerable: false, kind: "probe", ranked: []},
        {id: "p8", answerable: false, kind: "hard_probe", ranked: [reranked(Y, 1.2, 0.03)]},
    ];
    const evidence = new Map([["a1", [span(X)]], ["a2", [span(Z)]]]);
    const collection = CHUNKS.map((c) => c.payload);

    it("reports the gaps and suggests the midpoint between the probe and answerable top scores", () => {
        const out = sweepRerankThresholds({rows, evidence, collection});
        expect(out.gaps.top_per_answerable).toEqual({a1: 3.0, a2: 0.5});
        expect(out.gaps.best_gold_per_answerable).toEqual({a1: 3.0, a2: 0.2});
        expect(out.gaps.top_per_probe).toEqual({p1: -6, p2: null, p8: 1.2});
        expect(out.gaps.top_per_unanswerable_dev).toEqual({u1: -1});
        expect(out.separation).toEqual({lowest_best_gold: 0.2, lowest_answerable_top: 0.5, highest_probe_top: -6, separable: true});
        expect(out.suggested).toBe(-2.75);
        expect(out.grid.map((r) => r.rerank_min_score)).toEqual([...new Set([...RERANK_TUNE_GRID, -2.75])].sort((a, b) => a - b));
    });
    it("counts refusals per kind and flags lost dev metrics when an answerable question is refused", () => {
        const out = sweepRerankThresholds({rows, evidence, collection, extra: [2.5]});
        expect(out.baseline.refused_before_llm).toEqual({answerable_dev: [], unanswerable_dev: [], probes: ["p2"], hard_probes: []});
        const at = (t) => out.grid.find((r) => r.rerank_min_score === t);
        expect(at(-2.75).refused_before_llm).toEqual({answerable_dev: [], unanswerable_dev: [], probes: ["p1", "p2"], hard_probes: []});
        expect(at(-2.75).loses_dev_metric).toBe(false);
        expect(at(1).refused_before_llm).toEqual({answerable_dev: ["a2"], unanswerable_dev: ["u1"], probes: ["p1", "p2"], hard_probes: []});
        expect(at(1).loses_dev_metric).toBe(true);
        expect(at(1).metrics["evidence_recall@20"]).toBe(0.5); // a2 scored on an empty list
        expect(out.baseline.metrics["evidence_recall@20"]).toBe(1);
        expect(at(2.5).refused_before_llm.hard_probes).toEqual(["p8"]);
    });
    it("suggests nothing when probe and answerable top scores overlap", () => {
        const overlap = rows.map((r) => (r.id === "p1" ? {...r, ranked: [reranked(Y, 0.9, 0.03)]} : r));
        const out = sweepRerankThresholds({rows: overlap, evidence, collection});
        expect(out.separation.separable).toBe(false);
        expect(out.suggested).toBeNull();
    });
});

// ---------------------------------------------------------------------------------------------------------
// Retrieve phase
// ---------------------------------------------------------------------------------------------------------

describe("runRetrievePhase", () => {
    it("R3: keeps rerank and fused scores, records refused_by, scores a rerank refusal on an empty list", async () => {
        const retrieveFn = fakeR3Retrieve();
        const items = fakeItems();
        const corpus = fakeCorpus();
        const cfg = r3Config();
        const {records, meta} = await runRetrievePhase({cfg, items, corpus, evidence: EVIDENCE, goldenSha: "g1", deps: {embedder: fakeEmbedder}, retrieveFn: /** @type {any} */ (retrieveFn), log: () => {}});
        expect(retrieveFn).toHaveBeenCalledTimes(3);
        expect(retrieveFn.mock.calls[0][2]).toMatchObject({bm25Index: corpus.bm25Index, embedder: fakeEmbedder});
        expect(meta).toMatchObject({phase: "retrieve", configHash: "r3hash00000", golden_sha256: "g1", split: "test", n_questions: 3, failed: 0});
        const [q1, q2, q3] = records;
        expect(q1.ranked[0]).toMatchObject({rank: 1, chunkId: A.chunkId, score: 4.2, source: "rerank", fusedScore: 0.031, rerankScore: 4.2, g: 2});
        expect(q1.ranked[0]).not.toHaveProperty("text");
        expect(q1.lists.fused).toHaveLength(2);
        expect(q1.lists.dense).toBeNull();
        expect(q1).toMatchObject({refused_before_llm: false, refused_by: null, timings_ms: {rerank: 1500}});
        expect(q1.metrics["hit@1"]).toBe(1);
        expect(q2.metrics["hit@1"]).toBe(0);
        expect(q2.metrics["hit@5"]).toBe(1);
        expect(q3).toMatchObject({refused_before_llm: true, refused_by: "rerank_min_score", metrics: null});
        expect(q3.ranked).toHaveLength(1); // the full list is still stored
    });

    it("an answerable question refused by the rerank rule scores 0, not its ranked list", async () => {
        const retrieveFn = vi.fn(async (question, cfg) => ({...(await fakeR3Retrieve()(question, cfg)), refusedBy: "rerank_min_score"}));
        const {records} = await runRetrievePhase({cfg: r3Config(), items: fakeItems().slice(0, 1), corpus: fakeCorpus(), evidence: EVIDENCE, deps: {embedder: fakeEmbedder}, retrieveFn: /** @type {any} */ (retrieveFn), log: () => {}});
        expect(records[0].ranked[0].g).toBe(2);
        expect(records[0].metrics["hit@20"]).toBe(0);
        expect(records[0].metrics["evidence_recall@20"]).toBe(0);
    });

    it("R1m with the real retrieve(): Step 1 record shape, refused_by from an empty list", async () => {
        const cfg = resolveConfig({id: "R1m", bm25MinScore: 0});
        const {records} = await runRetrievePhase({cfg, items: fakeItems(), corpus: fakeCorpus(), evidence: EVIDENCE, log: () => {}});
        expect(records[0].status).toBe("ok");
        expect(records[0].ranked[0].chunkId).toBe(A.chunkId);
        expect(records[0].lists.bm25.length).toBeGreaterThan(0);
        expect(records[0].lists.dense).toBeNull();
        expect(records[0].refused_by).toBeNull();
        expect(records[0].configHash).toBe(configHash(cfg));
    });

    it("throws when every question fails, records single failures", async () => {
        const failing = vi.fn(async () => {
            throw new Error("Qdrant down");
        });
        await expect(runRetrievePhase({cfg: r3Config(), items: fakeItems(), corpus: fakeCorpus(), evidence: EVIDENCE, deps: {embedder: fakeEmbedder}, retrieveFn: /** @type {any} */ (failing), log: () => {}})).rejects.toThrow(/retrieval failed for every question \(first error: Qdrant down\)/);
        const once = fakeR3Retrieve();
        const flaky = vi.fn(async (q, c) => {
            if (q.includes("encoders")) throw new Error("timeout");
            return once(q, c);
        });
        const {records, meta} = await runRetrievePhase({cfg: r3Config(), items: fakeItems(), corpus: fakeCorpus(), evidence: EVIDENCE, deps: {embedder: fakeEmbedder}, retrieveFn: /** @type {any} */ (flaky), log: () => {}});
        expect(meta.failed).toBe(1);
        expect(records[1]).toEqual({id: "q2", status: "error", error: "timeout"});
    });

    it("refuses a hit whose Qdrant payload differs from the local chunk (stale collection)", async () => {
        const stale = vi.fn(async (q, cfg) => {
            const r = await fakeR3Retrieve()(q, cfg);
            if (q.includes("Self-RAG")) r.ranked[0] = {...r.ranked[0], payload: {...r.ranked[0].payload, charEnd: 1}};
            return r;
        });
        const {records} = await runRetrievePhase({cfg: r3Config(), items: fakeItems().slice(0, 2), corpus: fakeCorpus(), evidence: EVIDENCE, deps: {embedder: fakeEmbedder}, retrieveFn: /** @type {any} */ (stale), log: () => {}});
        expect(records[0].error).toMatch(/collection is stale/);
        expect(records[1].status).toBe("ok");
    });
});

// ---------------------------------------------------------------------------------------------------------
// Generate phase: replay
// ---------------------------------------------------------------------------------------------------------

describe("replayRetrieved", () => {
    it("rebuilds the retrieve() result with local payloads, scores, sources and refusal", async () => {
        const {records} = await runRetrievePhase({cfg: r3Config(), items: fakeItems(), corpus: fakeCorpus(), evidence: EVIDENCE, deps: {embedder: fakeEmbedder}, retrieveFn: /** @type {any} */ (fakeR3Retrieve()), log: () => {}});
        const corpus = fakeCorpus();
        const r = replayRetrieved(records[0], r3Config(), corpus.chunkMap, "q?");
        expect(r.configHash).toBe("r3hash00000");
        expect(r.ranked[0]).toEqual({chunkId: A.chunkId, payload: A.payload, score: 4.2, source: "rerank", fusedScore: 0.031, rerankScore: 4.2});
        expect(r.lists.fused[1]).toMatchObject({chunkId: B.chunkId, payload: B.payload, source: "rrf"});
        expect(r.lists.dense).toBeNull();
        expect(r.lists.sparse).toBeNull();
        expect(r.timings_ms).toEqual({embed: 4, retrieve: 120, rerank: 1500, rewrite: 0});
        expect(r.tokens).toEqual({embed_query: 9});
        expect(r.queries).toEqual(["q?"]);
        expect(r.refusedBy).toBeNull();
        expect(replayRetrieved(records[2], r3Config(), corpus.chunkMap, "x").refusedBy).toBe("rerank_min_score");
    });
    it("gives Step 1 records a source and a refusal from their old fields", () => {
        const corpus = fakeCorpus();
        const stored = {configHash: "h", ranked: [{rank: 1, chunkId: A.chunkId, score: 0.03, g: 2}], lists: {dense: [{chunkId: A.chunkId, score: 0.6}], bm25: null}, candidates: 1, timings_ms: {embed: 1, retrieve: 2}, tokens: {embed_query: 3}, refused_before_llm: false};
        const r = replayRetrieved(stored, resolveConfig("R2"), corpus.chunkMap, "q");
        expect(r.ranked[0].source).toBe("rrf");
        expect(r.lists.dense[0]).toMatchObject({source: "dense", payload: A.payload});
        expect(r.timings_ms).toEqual({embed: 1, retrieve: 2, rerank: 0, rewrite: 0});
        expect(r.refusedBy).toBeNull();
        expect(replayRetrieved({...stored, ranked: [], refused_before_llm: true}, resolveConfig("R0"), corpus.chunkMap, "q").refusedBy).toBe("thresholds");
        expect(replayRetrieved(stored, resolveConfig("R0"), corpus.chunkMap, "q").ranked[0].source).toBe("dense");
    });
    it("throws for a chunk that is no longer in the chunk list", () => {
        expect(() => replayRetrieved({ranked: [{chunkId: "gone", score: 1}], lists: {}}, resolveConfig("R2"), new Map(), "q")).toThrow(/re-run --phase retrieve/);
    });
});

describe("runGeneratePhase", () => {
    async function r3Records() {
        return (await runRetrievePhase({cfg: r3Config(), items: fakeItems(), corpus: fakeCorpus(), evidence: EVIDENCE, deps: {embedder: fakeEmbedder}, retrieveFn: /** @type {any} */ (fakeR3Retrieve()), log: () => {}})).records;
    }

    it("contract path: ask(question, {config, retrieved}, {llm}) with the stored result; no retrieval deps", async () => {
        const retrieved = await r3Records();
        const cfg = r3Config();
        const fakeAsk = vi.fn(async (question, arg, deps) => {
            const {config, retrieved: r} = arg;
            await deps.llm.health();
            const top = r.ranked.slice(0, config.finalTopK);
            const refusedBy = r.refusedBy;
            if (refusedBy) {
                return {answer: REFUSAL_SENTENCE, citations: [], refused: true, ranked: r.ranked, trace: {retrieval: {llm_called: false, invalid_citations: 0, refused_by: refusedBy}, tokens: {prompt: 0, output: 0}, timings_ms: {llm_prefill: 0, llm_gen: 0}, models: {chat: CHAT_MODEL, rerank: "Xenova/bge-reranker-base:q8"}}};
            }
            const res = await deps.llm.generate({system: "s", messages: [{role: "user", content: question}]});
            return {
                answer: JSON.parse(res.text).answer,
                citations: [{n: 1, chunkId: top[0].chunkId, paperId: PAPER, title: "Self-RAG", section: top[0].payload.section, pageStart: 1, pageEnd: 1, score: top[0].score, absUrl: "https://arxiv.org/abs/2310.11511"}],
                refused: false,
                ranked: r.ranked,
                trace: {retrieval: {llm_called: true, invalid_citations: 0, refused_by: null}, tokens: {prompt: 300, output: 12}, timings_ms: {llm_prefill: 800, llm_gen: 1200}, models: {chat: CHAT_MODEL, rerank: "Xenova/bge-reranker-base:q8"}},
            };
        });
        const api = fakeApi();
        const provider = fakeProvider();
        const {records, meta} = await runGeneratePhase({cfg, items: fakeItems(), retrieved, corpus: fakeCorpus(), evidence: EVIDENCE, api, memoryFile: path.join(tmp, "mem.jsonl"), provider, cache: memoryCache(), pipeline: {ask: fakeAsk, supportsRetrieved: true}, log: () => {}});
        expect(meta.replay).toBe("contract");
        expect(fakeAsk).toHaveBeenCalledTimes(3);
        const [q, arg, deps] = fakeAsk.mock.calls[0];
        expect(q).toBe(fakeItems()[0].question);
        expect(arg.config).toBe(cfg);
        expect(arg.retrieved.configHash).toBe("r3hash00000");
        expect(arg.retrieved.ranked.map((r) => r.chunkId)).toEqual([A.chunkId, B.chunkId]);
        expect(Object.keys(deps)).toEqual(["llm"]);
        expect(records[0]).toMatchObject({status: "ok", refused: false, llm_called: true, refused_by: null, rerank_model: "Xenova/bge-reranker-base:q8"});
        expect(records[0].context).toEqual([{n: 1, chunkId: A.chunkId, g: 2}, {n: 2, chunkId: B.chunkId, g: 0}]);
        expect(records[0].checks.goldCited).toBe(true);
        expect(records[0].timings_ms).toMatchObject({embed: 4, retrieve: 120, rerank: 1500, rewrite: 0, llm_load: 100, e2e: 4 + 120 + 1500 + 2000});
        expect(records[2]).toMatchObject({status: "ok", refused: true, llm_called: false, refused_by: "rerank_min_score", context: [], context_sha256: null});
        expect(provider.generate).toHaveBeenCalledTimes(2);
        expect(api.unload).toHaveBeenCalledWith(CHAT_MODEL);
    });

    it("refuses to replay R3 without the contract, before loading any model", async () => {
        const provider = fakeProvider();
        await expect(runGeneratePhase({cfg: r3Config(), items: fakeItems(), retrieved: await r3Records(), corpus: fakeCorpus(), evidence: EVIDENCE, api: fakeApi(), memoryFile: path.join(tmp, "m.jsonl"), provider, cache: memoryCache(), pipeline: {ask: vi.fn(), supportsRetrieved: false}, log: () => {}}))
            .rejects.toThrow(/needs pipeline ask\(question, \{config, retrieved\}\)/);
        expect(provider.health).not.toHaveBeenCalled();
    });

    it("a replayed ranked list that differs from the stored one is an item error, not an answer", async () => {
        const retrieved = await r3Records();
        const reordered = vi.fn(async (question, arg) => ({answer: "x", citations: [], refused: false, ranked: [...arg.retrieved.ranked].reverse(), trace: {retrieval: {llm_called: false, invalid_citations: 0}, tokens: {prompt: 0, output: 0}, timings_ms: {llm_prefill: 0, llm_gen: 0}, models: {chat: CHAT_MODEL}}}));
        const {records} = await runGeneratePhase({cfg: r3Config(), items: fakeItems().slice(0, 1), retrieved, corpus: fakeCorpus(), evidence: EVIDENCE, api: fakeApi(), memoryFile: path.join(tmp, "m.jsonl"), provider: fakeProvider(), cache: memoryCache(), pipeline: {ask: reordered, supportsRetrieved: true}, log: () => {}});
        expect(records[0]).toMatchObject({status: "error", error: "replay mismatch: the ranked list differs from the retrieve phase"});
    });

    it("old replay path (R1m, real ask(), no contract) still works", async () => {
        const cfg = resolveConfig({id: "R1m", bm25MinScore: 0});
        const corpus = fakeCorpus();
        const items = fakeItems().slice(0, 2);
        const {records: retrieved} = await runRetrievePhase({cfg, items, corpus, evidence: EVIDENCE, log: () => {}});
        const provider = fakeProvider();
        const {records, meta} = await runGeneratePhase({cfg, items, retrieved, corpus, evidence: EVIDENCE, api: fakeApi(), memoryFile: path.join(tmp, "m.jsonl"), provider, cache: memoryCache(), pipeline: {ask, supportsRetrieved: false}, log: () => {}});
        expect(meta.replay).toBe("replay_qdrant");
        expect(records.map((r) => r.status)).toEqual(["ok", "ok"]);
        expect(records[0]).toMatchObject({refused: false, llm_called: true, refused_by: null});
        expect(records[0].citations[0].chunkId).toBe(A.chunkId);
        expect(provider.generate).toHaveBeenCalledTimes(2);
    });

    it.skipIf(!pipelineSupportsRetrieved())("contract path with the real pipeline.ask() (B1)", async () => {
        const cfg = resolveConfig({id: "R1m", bm25MinScore: 0});
        const corpus = fakeCorpus();
        const items = fakeItems().slice(0, 2);
        const {records: retrieved} = await runRetrievePhase({cfg, items, corpus, evidence: EVIDENCE, log: () => {}});
        const provider = fakeProvider();
        const {records, meta} = await runGeneratePhase({cfg, items, retrieved, corpus, evidence: EVIDENCE, api: fakeApi(), memoryFile: path.join(tmp, "m.jsonl"), provider, cache: memoryCache(), log: () => {}});
        expect(meta.replay).toBe("contract");
        expect(records.map((r) => r.status)).toEqual(["ok", "ok"]);
        expect(records[0].context.map((c) => c.chunkId)).toEqual(retrieved[0].ranked.slice(0, cfg.finalTopK).map((r) => r.chunkId));
    });
});

// ---------------------------------------------------------------------------------------------------------
// Ablation
// ---------------------------------------------------------------------------------------------------------

const GOLDEN_SHA = "a".repeat(64);
const ABL_ITEMS = /** @type {any[]} */ ([
    {id: "q1", type: "factoid", answerable: true, split: "test"},
    {id: "q2", type: "factoid", answerable: true, split: "test"},
    {id: "q3", type: "method", answerable: true, split: "test"},
    {id: "q4", type: "method", answerable: true, split: "test"},
    {id: "u1", type: "unanswerable", answerable: false, split: "test"},
]);
const HASHES = new Map([["R1m", "h1m000000000"], ["R2", "h2a000000000"], ["R1q", "h1q000000000"], ["R3", "h3a000000000"], ["R4", "h4a000000000"]]);
const CFGS = {
    R1m: {id: "R1m", retrievers: ["bm25"], fusion: null, denseScoreThreshold: 0.3, bm25MinScore: 8, collection: "rag_papers__x__dense"},
    R2: {id: "R2", retrievers: ["dense", "bm25"], fusion: "rrf", denseScoreThreshold: 0.3, bm25MinScore: 8, collection: "rag_papers__x__dense"},
    R1q: {id: "R1q", retrievers: ["sparse"], fusion: null, denseScoreThreshold: 0.3, bm25MinScore: 8, reranker: null, collection: "rag_papers__x__hybrid"},
    R3: {id: "R3", retrievers: ["dense", "sparse"], fusion: "qdrant_rrf", denseScoreThreshold: 0.3, bm25MinScore: 8, reranker: {model: "Xenova/bge-reranker-base", dtype: "q8"}, rerankTopN: 20, rerankMinScore: null, collection: "rag_papers__x__hybrid"},
};
/** Per-question EvR@5 and hit@5 per config (u1 unanswerable). */
const SCORES = {
    R1m: {q1: [1, 1], q2: [0, 1], q3: [0.5, 1], q4: [0, 0]},
    R2: {q1: [0, 1], q2: [0.5, 1], q3: [1, 1], q4: [0, 0]},
    R1q: {q1: [1, 1], q2: [0, 1], q3: [0.5, 1], q4: [0, 1]},
    R3: {q1: [1, 1], q2: [0.5, 1], q3: [1, 1], q4: [1, 1]},
};

function writePhase(resultsDir, runId, id, {hash = HASHES.get(id), golden = GOLDEN_SHA, failed = 0, split = "test", items = ABL_ITEMS} = {}) {
    const paths = runPaths(runId, resultsDir);
    const records = items.map((item) => {
        if (!item.answerable) return {id: item.id, status: "ok", ranked: [], refused_before_llm: id === "R3", refused_by: id === "R3" ? "rerank_min_score" : null, timings_ms: {embed: 2, retrieve: 100, rerank: id === "R3" ? 1500 : 0, rewrite: 0}, metrics: null};
        const [evr5, hit5] = SCORES[id][item.id];
        return {id: item.id, status: "ok", configHash: hash, ranked: [], refused_before_llm: false, refused_by: null, timings_ms: {embed: 2, retrieve: 100, rerank: id === "R3" ? 1600 : 0, rewrite: 0}, metrics: metrics({"evidence_recall@5": evr5, "hit@5": hit5})};
    });
    fs.mkdirSync(paths.tmp, {recursive: true});
    fs.writeFileSync(paths.phaseFile("retrieve", id), records.map((r) => JSON.stringify(r)).join("\n") + "\n");
    fs.writeFileSync(paths.phaseMeta("retrieve", id), JSON.stringify({phase: "retrieve", config: CFGS[id], configHash: hash, golden_sha256: golden, split, finished_at: "2026-12-16T10:00:00.000Z", failed, embed: {new_tokens: 0, cached_tokens: 40, ledger: {usd: 0}}}));
    return paths;
}

function writeGenJudgeSummary(resultsDir, runId, {config = "R3", hash = HASHES.get(config), updated = "2026-12-16T11:00:00.000Z", judge = true, numCtx = 4096, judgedAt = updated, model = "gemma4:12b-it-qat"} = {}) {
    const dir = path.join(resultsDir, runId);
    fs.mkdirSync(dir, {recursive: true});
    const generation = {n_gen: 5, citation_validity: 1, gold_cited_rate: 0.75, correct_refusal_rate: 1, false_refusal_rate: 0, llm_calls: 4, refusals_without_llm: 1, e2e_ms: {p50: 9000, p95: 15000}};
    const judgeBlock = judge ? {faithfulness: 0.97, fully_faithful_rate: 0.9, correctness: 0.7, judge_error_count: 0, model, digest: "38044be4f923e5a5", prompt_version: "judge.v1", options: {num_ctx: numCtx}, ran_at: judgedAt} : null;
    fs.writeFileSync(path.join(dir, "summary.json"), JSON.stringify({run_id: runId, split: "test", updated_at: updated, golden: {sha256: GOLDEN_SHA}, configs: {[config]: {config_hash: hash, generation, judge: judgeBlock}}}));
}

describe("ablation parseArgs", () => {
    const defined = ["R0", "R1m", "R2", "R1q", "R2n", "R2-t", "R3", "R4"];
    it("defaults to the Step 2 list, filtered to the configs the pipeline defines (the rest reported)", () => {
        expect(ablation.parseArgs(["--split", "test"], defined).configs).toEqual(ablation.DEFAULT_ABLATION_CONFIGS);
        const o = ablation.parseArgs(["--split", "test"], ["R0", "R1m", "R2"]);
        expect(o.configs).toEqual(["R0", "R1m", "R2"]);
        expect(o.notDefined).toEqual(["R1q", "R2n", "R2-t", "R3", "R4"]);
    });
    it("takes --configs (or --config), --run-id, --out, --dry-run, --force", () => {
        const o = ablation.parseArgs(["--split", "dev", "--configs", "R2,R3", "--run-id", "r1", "--out", "abl-x", "--dry-run"], defined);
        expect(o).toMatchObject({split: "dev", configs: ["R2", "R3"], runId: "r1", out: "abl-x", dryRun: true, force: false});
        expect(ablation.parseArgs(["--split", "test", "--config", "R2", "--force"], defined)).toMatchObject({configs: ["R2"], force: true});
    });
    it("refuses a missing baseline, unknown or repeated configs, bad --out, --dry-run with --force", () => {
        expect(() => ablation.parseArgs(["--split", "test", "--configs", "R0,R3"], defined)).toThrow(/must include the baseline R2/);
        expect(() => ablation.parseArgs(["--split", "test", "--configs", "R2,R9"], defined)).toThrow(/Unknown config "R9"/);
        expect(() => ablation.parseArgs(["--split", "test", "--configs", "R2,R2"], defined)).toThrow(/twice/);
        expect(() => ablation.parseArgs(["--split", "test", "--out", "../x"], defined)).toThrow(/Invalid --out/);
        expect(() => ablation.parseArgs(["--split", "test", "--dry-run", "--force"], defined)).toThrow(/cannot be combined/);
        expect(() => ablation.parseArgs(["--split", "prod"], defined)).toThrow(/--split must be dev or test/);
    });
});

describe("planAblation", () => {
    it("skips up-to-date phase files and says why the others run", () => {
        writePhase(tmp, "run1", "R2");
        writePhase(tmp, "run1", "R1m", {hash: "old000000000"});
        writePhase(tmp, "run1", "R1q", {golden: "b".repeat(64)});
        const paths = writePhase(tmp, "run1", "R3", {failed: 2});
        const itemIds = ABL_ITEMS.map((i) => i.id);
        const plan = ablation.planAblation({configs: ["R2", "R1m", "R1q", "R3", "R4"], expected: HASHES, paths, goldenSha: GOLDEN_SHA, split: "test", itemIds});
        expect(plan.map((p) => [p.config, p.action])).toEqual([["R2", "skip"], ["R1m", "run"], ["R1q", "run"], ["R3", "run"], ["R4", "run"]]);
        expect(plan[1].reason).toBe("configHash changed (old000000000 → h1m000000000)");
        expect(plan[2].reason).toBe("scored against another golden file");
        expect(plan[3].reason).toBe("2 question(s) failed last time");
        expect(plan[4].reason).toBe("no retrieve phase file yet");
        expect(ablation.planAblation({configs: ["R2"], expected: HASHES, paths, goldenSha: GOLDEN_SHA, split: "test", itemIds, force: true})[0]).toMatchObject({action: "run", reason: "--force"});
    });
    it("never reuses a phase file of another split or question set (e.g. --run-id naming a dev run)", () => {
        const itemIds = ABL_ITEMS.map((i) => i.id);
        let paths = writePhase(tmp, "run2", "R2", {split: "dev"});
        expect(ablation.planAblation({configs: ["R2"], expected: HASHES, paths, goldenSha: GOLDEN_SHA, split: "test", itemIds})[0]).toMatchObject({action: "run", reason: expect.stringMatching(/another split or question set/)});
        // A Step 1 meta has no split: the question ids decide.
        paths = writePhase(tmp, "run3", "R2", {split: undefined, items: ABL_ITEMS.slice(0, 2)});
        expect(ablation.planAblation({configs: ["R2"], expected: HASHES, paths, goldenSha: GOLDEN_SHA, split: "test", itemIds})[0].action).toBe("run");
        paths = writePhase(tmp, "run4", "R2", {split: undefined});
        expect(ablation.planAblation({configs: ["R2"], expected: HASHES, paths, goldenSha: GOLDEN_SHA, split: "test", itemIds})[0].action).toBe("skip");
    });
});

describe("findGenJudgeRun", () => {
    it("takes the newest matching run with both blocks, ignoring other hashes, splits and golden files", () => {
        writeGenJudgeSummary(tmp, "gen-old", {updated: "2026-12-16T09:00:00.000Z"});
        writeGenJudgeSummary(tmp, "gen-newer-no-judge", {updated: "2026-12-16T12:00:00.000Z", judge: false});
        writeGenJudgeSummary(tmp, "gen-other-hash", {updated: "2026-12-16T13:00:00.000Z", hash: "zzz000000000"});
        const found = ablation.findGenJudgeRun({configId: "R3", configHash: HASHES.get("R3"), goldenSha: GOLDEN_SHA, split: "test", resultsDir: tmp});
        expect(found.runId).toBe("gen-old");
        expect(found.judge.correctness).toBe(0.7);
        expect(ablation.findGenJudgeRun({configId: "R3", configHash: HASHES.get("R3"), goldenSha: GOLDEN_SHA, split: "dev", resultsDir: tmp})).toBeNull();
        expect(ablation.findGenJudgeRun({configId: "R2", configHash: HASHES.get("R2"), goldenSha: GOLDEN_SHA, split: "test", resultsDir: tmp})).toBeNull();
    });
    it("ranks by when the judge ran, not by a summary rewritten by a later retrieve-only step", () => {
        writeGenJudgeSummary(tmp, "judged-later", {updated: "2026-12-16T10:00:00.000Z", judgedAt: "2026-12-16T10:00:00.000Z"});
        writeGenJudgeSummary(tmp, "retrieved-later", {updated: "2026-12-16T14:00:00.000Z", judgedAt: "2026-12-16T08:00:00.000Z"});
        expect(ablation.findGenJudgeRun({configId: "R3", configHash: HASHES.get("R3"), goldenSha: GOLDEN_SHA, split: "test", resultsDir: tmp}).runId).toBe("judged-later");
    });
});

describe("buildAblation + renderAblation (dry ablation over fake phase files)", () => {
    function build(extra = {}) {
        let paths;
        for (const id of ["R1m", "R2", "R1q", "R3"]) paths = writePhase(tmp, "2026-12-16-test-abcd1234", id);
        writeGenJudgeSummary(tmp, "2026-12-16-test-gen");
        return ablation.buildAblation({items: ABL_ITEMS, split: "test", configs: ["R1m", "R2", "R1q", "R3", "R4"], expected: HASHES, runId: "2026-12-16-test-abcd1234", paths, golden: {sha256: GOLDEN_SHA, version: "v1"}, resultsDir: tmp, createdAt: "2026-12-16T12:00:00.000Z", ...extra});
    }

    it("computes per-config retrieval, paired-bootstrap deltas against R2 and the answer rows", () => {
        const a = build();
        expect(a).toMatchObject({schema: ablation.ABLATION_SCHEMA, n_ret: 4, n_gen: 5, baseline: "R2", missing: [{config: "R4", reason: "no retrieve phase file yet"}]});
        expect(Object.keys(a.configs)).toEqual(["R1m", "R2", "R1q", "R3"]);
        expect(a.configs.R2.deltas).toBeNull();
        expect(a.configs.R2.retrieval.overall["evidence_recall@5"]).toBe(0.375);
        expect(a.configs.R3.retrieval.overall["evidence_recall@5"]).toBe(0.875);
        // R3 − R2 EvR@5 per question: [1, 0, 0, 1]
        const d = a.configs.R3.deltas["evidence_recall@5"];
        expect(d).toEqual({...report.pairedBootstrap([1, 0, 0, 1]), verdict: ablation.verdictOf(report.pairedBootstrap([1, 0, 0, 1]))});
        expect([d.mean, d.wins, d.ties, d.losses]).toEqual([0.5, 2, 2, 0]);
        expect(a.configs.R3.retrieval.rerank_ms).toEqual({p50: 1600, p95: 1600, n: 5}); // 4 × 1600 + 1 × 1500
        expect(a.configs.R3.retrieval.refused_before_llm).toMatchObject({answerable: 0, unanswerable: 1, unanswerable_total: 1, by_rule: {thresholds: 0, rerank_min_score: 1}});
        expect(a.configs.R3.gen_judge_run).toBe("2026-12-16-test-gen");
        expect(a.configs.R3.judge.faithfulness).toBe(0.97);
        expect(a.configs.R2.generation).toBeNull();
        expect(a.judge_settings_differ).toBe(false);
    });

    it("renders one table with every config, n_ret, the MUST metrics, CIs, W/T/L, latency and reranker p50", () => {
        const md = ablation.renderAblation(build());
        expect(md).toContain("**n_ret = 4**");
        expect(md).toContain("**n_gen = 5**");
        expect(md).toContain("R4 (no retrieve phase file yet)");
        const r3 = md.split("\n").find((l) => l.startsWith("| R3 hybrid + reranker | 4 |"));
        const d = report.pairedBootstrap([1, 0, 0, 1]);
        expect(r3).toBe(`| R3 hybrid + reranker | 4 | 0.000 | 1.000 | 0.875 | 0.000 | 0.000 | 0.000 | 1.000 | +0.500 [${report.num(d.lo)}, ${report.num(d.hi)}] | 2 / 2 / 0 | ${ablation.verdictOf(d)} | 0 / 1 of 1 | 1702 / ${report.num(percentileOf([1702, 1702, 1702, 1702, 1602], 95), 0)} | 1600 | 0 |`);
        expect(md).toMatch(/^\| R2 baseline \(dense \+ BM25, RRF\) \| 4 \| .* \| baseline \| — \| — \|/m);
        expect(md).toContain("**A2.3 parity:** R1m hit@5 0.750 vs R1q hit@5 1.000: 25.0 points apart, MORE than 5 points");
        expect(md).toMatch(/^\| R3 \| evidence_recall@5 \| 4 \| \+0\.500 \|/m);
        expect(md).toMatch(/^\| R1q \| hit@5 \| 4 \| \+0\.250 \|/m);
        expect(md).toMatch(/^\| R3 hybrid \+ reranker \| 5 \| 0\.970 \| 90\.0% \| 0\.700 \| 100\.0% \| 75\.0% \| 100\.0% \| 0\.0% \| 4 \/ 1 \| 9\.0 \/ 15\.0 \| 0 \| `gemma4:12b-it-qat` \(38044be4f923\), judge\.v1, num_ctx 4096 \| `2026-12-16-test-gen` \|$/m);
        expect(md).toContain("Still without judge results: R2.");
        expect(md).toMatch(/^\| R3 \| R2n \+ cross-encoder reranker .* \| dense \+ sparse \| qdrant_rrf \| 0\.30 \/ 8\.0 \| `Xenova\/bge-reranker-base:q8`, top 20, min off \|/m);
        expect(md).not.toMatch(/NaN|undefined/);
    });

    it("warns when the answer rows were judged with different settings", () => {
        writePhase(tmp, "2026-12-16-test-abcd1234", "R2");
        writeGenJudgeSummary(tmp, "r2-8192", {config: "R2", numCtx: 8192});
        const a = build();
        expect(a.judge_settings_differ).toBe(true);
        expect(ablation.renderAblation(a)).toContain("WARNING: the judge (model, digest, prompt version or options) differs");
    });

    it("warns when the answer rows come from different judge models with the same options", () => {
        writePhase(tmp, "2026-12-16-test-abcd1234", "R2");
        writeGenJudgeSummary(tmp, "r2-e4b", {config: "R2", model: "gemma4:e4b-it-qat"});
        expect(build().judge_settings_differ).toBe(true);
    });

    it("main --dry-run never retrieves and writes the table from the phase files", async () => {
        // The real golden gate also reads data/text/ (not in a fresh clone or CI), so this test passes a
        // stand-in built from the committed golden file. The dry run makes no network call and loads no corpus.
        const {GOLDEN_PATH} = await import("../src/config.js");
        const raw = fs.readFileSync(GOLDEN_PATH);
        const gate = () => ({items: JSON.parse(raw.toString("utf8")), sha256: crypto.createHash("sha256").update(raw).digest("hex"), path: "data/eval/golden.v1.json", validation: /** @type {any} */ ({ok: true, errors: []})});
        const logs = [];
        await ablation.main(["--split", "test", "--configs", "R2", "--dry-run", "--run-id", "empty-run"], {resultsDir: tmp, log: (m) => logs.push(m), gate});
        expect(logs.join("\n")).toMatch(/R2\s+would run\s+no retrieve phase file yet/);
        const dry = fs.readdirSync(tmp).filter((d) => d.startsWith("ablation-"));
        expect(dry).toHaveLength(1);
        expect(dry[0]).toMatch(/^ablation-\d{4}-\d{2}-\d{2}-dry$/); // never the real table's folder
        const md = fs.readFileSync(path.join(tmp, dry[0], "results.md"), "utf8");
        expect(md).toContain("**Not in the table**");
        expect(fs.existsSync(path.join(tmp, "empty-run", "tmp"))).toBe(false);
    });
});

/** percentile, re-exported for expectations. */
function percentileOf(xs, p) {
    return percentile(xs, p);
}

// ---------------------------------------------------------------------------------------------------------
// Report helpers (B2 additions)
// ---------------------------------------------------------------------------------------------------------

describe("report.js: configs section, parity line, null thresholds", () => {
    it("threshold() shows off for null", () => {
        expect(report.threshold(null, 2)).toBe("off");
        expect(report.threshold(0.3, 2)).toBe("0.30");
    });
    it("parityLine passes within 5 points and is empty without both configs", () => {
        const s = (a, b) => ({configs: {R1m: {retrieval: {overall: {"hit@5": a}}}, R1q: {retrieval: {overall: {"hit@5": b}}}}});
        expect(report.parityLine(s(0.667, 0.708))).toBe("**A2.3 parity:** R1m hit@5 0.667 vs R1q hit@5 0.708: 4.1 points apart, within 5 points (pass).");
        expect(report.parityLine(s(0.5, 0.75))).toMatch(/MORE than 5 points/);
        expect(report.parityLine({configs: {R1m: {retrieval: {overall: {"hit@5": 1}}}}})).toBe("");
    });
    it("renders a Step 2 summary (R2-t thresholds off, R3 reranker) without NaN or undefined", () => {
        const s = JSON.parse(fs.readFileSync(path.join(import.meta.dirname, "..", "results", "2026-12-16-test-r2-judge4096", "summary.json"), "utf8"));
        const r2 = s.configs.R2;
        s.configs["R2-t"] = {...r2, generation: null, judge: null, config: {...r2.config, id: "R2-t", retrievers: ["dense", "sparse"], fusion: "qdrant_rrf", denseScoreThreshold: null, bm25MinScore: null}};
        s.configs.R3 = {...r2, config: {...r2.config, id: "R3", retrievers: ["dense", "sparse"], fusion: "qdrant_rrf", reranker: {model: "Xenova/bge-reranker-base", dtype: "q8"}, rerankTopN: 20, rerankMinScore: -2.5}, retrieval: {...r2.retrieval, rerank_ms: {p50: 1575, p95: 1625, n: 30}, refused_before_llm: {...r2.retrieval.refused_before_llm, by_rule: {thresholds: 0, rerank_min_score: 2}}}, generation: {...r2.generation, replay: "contract"}};
        s.models.rerank = "Xenova/bge-reranker-base:q8";
        const md = report.renderReport(s, []);
        expect(md).toContain("## Configs");
        expect(md).toMatch(/^\| R2-t \| R2n with both score thresholds off.* \| off \/ off \|/m);
        expect(md).toMatch(/^\| R3 \| 0\.30 \| 8\.0 \| -2\.50 \| 0 \/ 24 \| 0 \/ 6 \| 0 \/ 2 \|$/m);
        expect(md).toMatch(/^\| R3 hybrid \+ reranker \| .* \| 1575 \| /m);
        expect(md).toContain("R3: ask() with the stored retrieve() result");
        expect(md).toContain("reranker `Xenova/bge-reranker-base:q8` (raw logit scores)");
        expect(md).not.toMatch(/NaN|undefined/);
    });
});

describe("compactRanked / summarizeRetrievePhase", () => {
    it("compactRanked keeps ids, scores, rerank fields and grades, never text", () => {
        const out = compactRanked([reranked(A, 2, 0.03), {chunkId: C.chunkId, payload: C.payload, score: 0.5, source: "dense"}], [span(C)]);
        expect(out[0]).toEqual({rank: 1, chunkId: A.chunkId, paperId: PAPER, section: "Section 1", pageStart: 1, pageEnd: 1, score: 2, source: "rerank", fusedScore: 0.03, rerankScore: 2, g: 0});
        expect(out[1]).toEqual({rank: 2, chunkId: C.chunkId, paperId: PAPER, section: "Section 3", pageStart: 3, pageEnd: 3, score: 0.5, source: "dense", g: 2});
    });
    it("summarizeRetrievePhase: Step 1 records count as threshold refusals, latency sums the stages", () => {
        const items = /** @type {any[]} */ ([{id: "q1", type: "factoid", answerable: true}, {id: "u1", type: "unanswerable", answerable: false}]);
        const ret = new Map([
            ["q1", {id: "q1", status: "ok", refused_before_llm: false, timings_ms: {embed: 10, retrieve: 90}, metrics: metrics({"hit@5": 1})}],
            ["u1", {id: "u1", status: "ok", refused_before_llm: true, timings_ms: {embed: 10, retrieve: 30}, metrics: null}],
        ]);
        const s = summarizeRetrievePhase(items, ret, {embed: null, finished_at: "t"});
        expect(s.n_ret).toBe(1);
        expect(s.refused_before_llm).toEqual({answerable: 0, unanswerable: 1, unanswerable_total: 1, by_rule: {thresholds: 1, rerank_min_score: 0}});
        expect(s.latency_ms.p50).toBe(70);
        expect(s.rerank_ms).toBeNull();
        expect(s.n_errors).toBe(0);
    });
});
