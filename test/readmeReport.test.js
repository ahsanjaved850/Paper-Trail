// report:readme (STEP4_PLAN A1): regenerates only the README results block, deterministically, from the
// committed results files, and refuses to write anything when a marker, a file or a field is missing.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterEach, beforeEach, describe, expect, it} from "vitest";
import {RESULTS_DIR} from "../src/config.js";
import {
    END_MARKER,
    SOURCES,
    START_MARKER,
    bound,
    buildReadme,
    loadSources,
    main,
    parseArgs,
    renderResultsBlock,
    signed,
    spliceBlock,
} from "../scripts/readme-report.js";

// ---------------------------------------------------------------------------------------------------------
// Fixture: results files shaped like ablation.js and run.js write them, with made-up values.
// ---------------------------------------------------------------------------------------------------------

const GOLDEN = {version: "v1", path: "data/eval/golden.v1.json", sha256: "f".repeat(64)};
const NOTE = "query embedding (cached after the first run) + search + rerank + rewrite";

function byType() {
    return {
        numeric: {n: 4, metrics: {"hit@5": 1, "evidence_recall@5": 0.875}},
        factoid: {n: 6, metrics: {"hit@5": 0.6666666666666666, "evidence_recall@5": 0.611111111111111}},
        list: {n: 2, metrics: {"hit@5": 0.5, "evidence_recall@5": 0.41666666666666663}},
    };
}

function retrieval({h5, e5, e20, mrr, p50}) {
    return {
        n_ret: 24,
        overall: {"hit@5": h5, "evidence_recall@5": e5, "evidence_recall@20": e20, "mrr@10": mrr},
        byType: byType(),
        latency_ms: {p50, p95: p50 + 20, note: NOTE},
    };
}

function delta(mean, lo, hi, wins, ties, losses, verdict) {
    return {n: 24, mean, lo, hi, wins, ties, losses, verdict};
}

function generation({gold, p50, p95}) {
    return {
        n_gen: 30, citation_validity: 1, gold_cited_rate: gold, correct_refusal_rate: 1, false_refusal_rate: 0,
        e2e_ms: {p50, p95}, counts: {answerable: 24, unanswerable: 6}, model: "qwen3.5:9b-q4_K_M",
    };
}

function judge({faithfulness, correctness}) {
    return {faithfulness, correctness, model: "gemma4:12b-it-qat", prompt_version: "judge.v1", options: {temperature: 0, num_ctx: 4096}};
}

/** @returns {{ ablation: any, r3: any, r2: any }} */
function fixtureResults() {
    const r2Gen = generation({gold: 0.7083333333333334, p50: 13087.5, p95: 17957.05});
    const r2Judge = judge({faithfulness: 0.9833333333333334, correctness: 0.6041666666666666});
    const r3Gen = generation({gold: 0.875, p50: 14385, p95: 18958.9});
    const r3Judge = judge({faithfulness: 1, correctness: 0.6475694444444444});
    const ablation = {
        schema: "papertrail.eval.ablation/v1",
        split: "test",
        run_id: "run-r3",
        n_ret: 24,
        n_gen: 30,
        golden: GOLDEN,
        baseline: "R2",
        bootstrap: {resamples: 10000, seed: 20261216, ci: 0.95},
        configs: {
            R0: {config_hash: "h0", retrieval: retrieval({h5: 0.8333333333333334, e5: 0.61875, e20: 0.7541666666666668, mrr: 0.5569444444444445, p50: 392.5}),
                deltas: {"evidence_recall@5": delta(0.08333333333333333, 0.0069444444444444475, 0.18055555555555555, 4, 19, 1, "better than R2")}, generation: null, judge: null, gen_judge_run: null},
            R2: {config_hash: "h2", retrieval: retrieval({h5: 0.7083333333333334, e5: 0.535, e20: 0.7916666666666666, mrr: 0.616, p50: 244}),
                deltas: null, generation: r2Gen, judge: r2Judge, gen_judge_run: "run-r2"},
            R3: {config_hash: "h3", retrieval: retrieval({h5: 0.875, e5: 0.601, e20: 0.7916666666666666, mrr: 0.609, p50: 2224}),
                deltas: {"evidence_recall@5": delta(0.06597222222222221, -0.06597222222222222, 0.2118055555555556, 5, 15, 4, "no significant difference"),
                    "hit@5": delta(0.16666666666666666, 0.041666666666666664, 0.3333333333333333, 4, 20, 0, "better than R2")},
                generation: r3Gen, judge: r3Judge, gen_judge_run: "run-r3"},
        },
        missing: [],
        not_defined: [],
    };
    const summary = (runId, id, gen, jud) => ({
        schema: "papertrail.eval.summary/v1",
        run_id: runId,
        split: "test",
        n_ret: 24,
        n_gen: 30,
        golden: GOLDEN,
        configs: {[id]: {config_hash: ablation.configs[id].config_hash, retrieval: structuredClone(ablation.configs[id].retrieval), generation: structuredClone(gen), judge: structuredClone(jud)}},
        spend_total_usd: 0.00610814,
    });
    return {ablation, r3: summary("run-r3", "R3", r3Gen, r3Judge), r2: summary("run-r2", "R2", r2Gen, r2Judge)};
}

/** Write the fixture under `<dir>/results/` at the paths report:readme reads. */
function writeResults(dir, {ablation, r3, r2}) {
    const resultsDir = path.join(dir, "results");
    for (const [key, data] of [["ablation", ablation], ["r3Run", r3], ["r2Run", r2]]) {
        const file = path.join(resultsDir, SOURCES[key]);
        fs.mkdirSync(path.dirname(file), {recursive: true});
        fs.writeFileSync(file, `${JSON.stringify(data, null, 2)}\n`);
    }
    return resultsDir;
}

const README = [
    "# Title",
    "",
    "Intro with a number 0.5 that is not ours to touch.",
    "",
    "## Results",
    "",
    START_MARKER,
    "Generated by `npm run report:readme`.",
    END_MARKER,
    "",
    "## After",
    "",
    "Trailing text, kept byte for byte.",
    "",
].join("\n");

let dir;
let resultsDir;
let readmePath;
const logs = [];
const log = (m) => logs.push(m);

beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "readme-report-"));
    resultsDir = writeResults(dir, fixtureResults());
    readmePath = path.join(dir, "README.md");
    fs.writeFileSync(readmePath, README);
    logs.length = 0;
});

afterEach(() => {
    fs.rmSync(dir, {recursive: true, force: true});
});

const run = (...extra) => main(["--readme", readmePath, "--results", resultsDir, ...extra], {log});
const read = () => fs.readFileSync(readmePath, "utf8");
const blockOf = (text) => text.slice(text.indexOf(START_MARKER), text.indexOf(END_MARKER) + END_MARKER.length);
const outside = (text) => text.slice(0, text.indexOf(START_MARKER)) + text.slice(text.indexOf(END_MARKER));

// ---------------------------------------------------------------------------------------------------------

describe("report:readme on fixture results", () => {
    it("replaces only the text between the markers", () => {
        expect(run()).toBe(0);
        const after = read();
        expect(outside(after)).toBe(outside(README));
        expect(after).not.toContain("Generated by `npm run report:readme`.\n" + END_MARKER);
        expect(after.startsWith("# Title\n\nIntro with a number 0.5 that is not ours to touch.")).toBe(true);
        expect(after.endsWith("## After\n\nTrailing text, kept byte for byte.\n")).toBe(true);
        expect(logs.at(-1)).toMatch(/updated the results block/);
    });

    it("prints the retrieval rows with deltas, CIs, W/T/L, verdicts and p50 formatted as report.js does", () => {
        run();
        const block = blockOf(read());
        expect(block).toContain("| R0 dense | 0.833 | 0.619 | 0.754 | 0.557 | +0.083 [0.007, 0.181] | 4 / 19 / 1 | better than R2 | 393 |");
        expect(block).toContain("| R2 baseline (dense + BM25, RRF) | 0.708 | 0.535 | 0.792 | 0.616 | baseline | — | — | 244 |");
        expect(block).toContain("| R3 hybrid + reranker | 0.875 | 0.601 | 0.792 | 0.609 | +0.066 [-0.066, 0.212] | 5 / 15 / 4 | no significant difference | 2224 |");
        expect(block).toContain("10,000 resamples, seed 20261216, 95% CI");
        expect(block).toContain("one question moves a rate by about 0.042");
        expect(block).toContain(`Retrieval latency: ${NOTE}.`);
    });

    it("prints the R2 vs R3 answer table from the two run summaries", () => {
        run();
        const block = blockOf(read());
        expect(block).toContain("| R2 baseline (dense + BM25, RRF) | 30 | 0.983 | 0.604 | 100.0% | 70.8% | 100.0% | 0.0% | 13.1 / 18.0 | `run-r2` |");
        expect(block).toContain("| R3 hybrid + reranker | 30 | 1.000 | 0.648 | 100.0% | 87.5% | 100.0% | 0.0% | 14.4 / 19.0 | `run-r3` |");
        expect(block).toContain("n_gen = 30: 24 answerable and 6 unanswerable");
        expect(block).toContain("Judge `gemma4:12b-it-qat`, prompt judge.v1, num_ctx 4096 for both rows; answer model `qwen3.5:9b-q4_K_M`.");
    });

    it("prints the R3 per-type table sorted by type, with the small-n note computed from the data", () => {
        run();
        const block = blockOf(read());
        expect(block).toContain("n per type is 2–6: too small for conclusions");
        const types = block.split("\n").filter((l) => /^\| (factoid|list|numeric) \|/.test(l));
        expect(types).toEqual(["| factoid | 6 | 0.667 | 0.611 |", "| list | 2 | 0.500 | 0.417 |", "| numeric | 4 | 1.000 | 0.875 |"]);
    });

    it("names every source file and run id, as repo-relative links", () => {
        run();
        const block = blockOf(read());
        expect(block).toContain("Source: [`results/ablation-2026-12-16/ablation.json`](results/ablation-2026-12-16/ablation.json) (run `run-r3`)");
        expect(block).toContain("[`results/2026-12-16-test-19ebdbff/summary.json`](results/2026-12-16-test-19ebdbff/summary.json) (run `run-r3`)");
        expect(block).toContain("[`results/2026-12-16-test-r2-judge4096/summary.json`](results/2026-12-16-test-r2-judge4096/summary.json) (run `run-r2`)");
        expect(block).not.toContain(os.tmpdir());
        expect(block).not.toMatch(/n\/a|undefined|NaN/);
    });

    it("a second run is a no-op, and --check agrees", () => {
        run();
        const first = read();
        const mtime = fs.statSync(readmePath).mtimeMs;
        expect(run()).toBe(0);
        expect(read()).toBe(first);
        expect(fs.statSync(readmePath).mtimeMs).toBe(mtime);
        expect(logs.at(-1)).toMatch(/up to date/);
        expect(run("--check")).toBe(0);
    });

    it("--check exits 1 on a stale block and writes nothing", () => {
        expect(run("--check")).toBe(1);
        expect(read()).toBe(README);
        expect(logs.at(-1)).toMatch(/out of date/);
    });

    it("is deterministic: the same sources give the same block wherever the README sits", () => {
        const sources = loadSources({resultsDir});
        const a = renderResultsBlock(sources);
        const b = renderResultsBlock(loadSources({resultsDir}));
        expect(a).toBe(b);
        const other = path.join(dir, "deep", "er");
        fs.mkdirSync(other, {recursive: true});
        fs.writeFileSync(path.join(other, "README.md"), README);
        run();
        expect(main(["--readme", path.join(other, "README.md"), "--results", resultsDir], {log})).toBe(0);
        expect(blockOf(fs.readFileSync(path.join(other, "README.md"), "utf8"))).toBe(blockOf(read()));
    });

    it("leaves no temporary file behind", () => {
        run();
        expect(fs.readdirSync(dir).sort()).toEqual(["README.md", "results"]);
    });

    it("keeps a CRLF README CRLF", () => {
        const crlf = README.split("\n").join("\r\n");
        fs.writeFileSync(readmePath, crlf);
        run();
        const after = read();
        expect(after.replace(/\r\n/g, "")).not.toContain("\n");
        expect(outside(after)).toBe(outside(crlf));
    });
});

describe("report:readme refuses and writes nothing", () => {
    const expectNoWrite = (fn, message) => {
        const before = fs.existsSync(readmePath) ? read() : null;
        expect(fn).toThrow(message);
        if (before !== null) expect(read()).toBe(before);
        expect(fs.readdirSync(dir).filter((f) => f.endsWith(".tmp"))).toEqual([]);
    };

    it("when the start marker is missing", () => {
        fs.writeFileSync(readmePath, README.replace(START_MARKER, ""));
        expectNoWrite(run, /exactly once: found 0 × "<!-- results:start -->"/);
    });

    it("when the end marker is missing", () => {
        fs.writeFileSync(readmePath, README.replace(END_MARKER, ""));
        expectNoWrite(run, /found 1 × .* and 0 × "<!-- results:end -->"/);
    });

    it("when a marker appears twice", () => {
        fs.writeFileSync(readmePath, `${README}\n${START_MARKER}\n${END_MARKER}\n`);
        expectNoWrite(run, /exactly once: found 2/);
    });

    it("when the markers are in the wrong order", () => {
        fs.writeFileSync(readmePath, README.replace(START_MARKER, "@@S@@").replace(END_MARKER, START_MARKER).replace("@@S@@", END_MARKER));
        expectNoWrite(run, /comes before/);
    });

    it("when the README itself is missing", () => {
        fs.rmSync(readmePath);
        expect(run).toThrow(/README not found/);
    });

    for (const key of Object.keys(SOURCES)) {
        it(`when the source file ${key} is missing`, () => {
            fs.rmSync(path.join(resultsDir, SOURCES[key]));
            expectNoWrite(run, new RegExp(`Source file missing .*${SOURCES[key].replace(/[.]/g, "\\.")}`));
        });
    }

    it("when a source file is not valid JSON", () => {
        fs.writeFileSync(path.join(resultsDir, SOURCES.ablation), "{ not json");
        expectNoWrite(run, /not valid JSON/);
    });

    it("when a printed number is missing (never 'n/a' in the README)", () => {
        const f = fixtureResults();
        delete f.ablation.configs.R0.retrieval.overall["mrr@10"];
        writeResults(dir, f);
        expectNoWrite(run, /expected a number at "mrr@10"/);
    });

    it("when a delta has no verdict", () => {
        const f = fixtureResults();
        delete f.ablation.configs.R3.deltas["evidence_recall@5"].verdict;
        writeResults(dir, f);
        expectNoWrite(run, /no deltas.evidence_recall@5.verdict/);
    });

    it("when the ablation and a run summary disagree on an answer number", () => {
        const f = fixtureResults();
        f.r3.configs.R3.judge.correctness = 0.7;
        writeResults(dir, f);
        expectNoWrite(run, /Sources disagree on R3 judge.correctness/);
    });

    it("when the ablation names a different answer run", () => {
        const f = fixtureResults();
        f.ablation.configs.R2.gen_judge_run = "some-other-run";
        writeResults(dir, f);
        expectNoWrite(run, /R2 answers come from run "some-other-run"/);
    });

    it("when the ablation and a run summary disagree on retrieval or per-type numbers", () => {
        const f = fixtureResults();
        f.r3.configs.R3.retrieval.byType.numeric.metrics["hit@5"] = 0.25;
        writeResults(dir, f);
        expectNoWrite(run, /Sources disagree on R3 retrieval.byType/);
        const g = fixtureResults();
        g.r2.configs.R2.retrieval.overall["hit@5"] = 0.5;
        writeResults(dir, g);
        expectNoWrite(run, /Sources disagree on R2 retrieval.overall/);
    });

    it("when a summary is from another split or golden set", () => {
        const f = fixtureResults();
        f.r2.split = "dev";
        writeResults(dir, f);
        expectNoWrite(run, /split "dev" differs/);
        const g = fixtureResults();
        g.r3.golden = {...g.r3.golden, sha256: "0".repeat(64)};
        writeResults(dir, g);
        expectNoWrite(run, /golden set sha256 differs/);
    });

    it("when the ablation is missing configs or has the wrong schema", () => {
        const f = fixtureResults();
        f.ablation.missing = ["R4"];
        writeResults(dir, f);
        expectNoWrite(run, /configs missing from the ablation: R4/);
        const g = fixtureResults();
        g.ablation.schema = "something/v2";
        writeResults(dir, g);
        expectNoWrite(run, /schema is "something\/v2"/);
    });
});

describe("helpers", () => {
    it("signed() prints deltas like ablation.js, and bound() prints CI bounds, with no '-0.000'", () => {
        expect(signed(0.06597)).toBe("+0.066");
        expect(signed(-0.0549)).toBe("-0.055");
        expect(signed(0)).toBe("+0.000");
        expect(signed(-1.3877787807814457e-17)).toBe("+0.000");
        expect(bound(-1e-17)).toBe("0.000");
        expect(bound(-0.0659)).toBe("-0.066");
    });

    it("a float-noise delta renders as +0.000 [0.000, 0.000]", () => {
        const f = fixtureResults();
        Object.assign(f.ablation.configs.R0.deltas["evidence_recall@5"], {mean: -1.3877787807814457e-17, lo: -1.3877787807814457e-17, hi: 0});
        writeResults(dir, f);
        run();
        expect(read()).toContain("| R0 dense | 0.833 | 0.619 | 0.754 | 0.557 | +0.000 [0.000, 0.000] |");
        expect(read()).not.toContain("-0.000");
    });

    it("spliceBlock() keeps both markers and everything around them", () => {
        const out = spliceBlock(`a\n${START_MARKER}\nold\n${END_MARKER}\nb`, "NEW");
        expect(out).toBe(`a\n${START_MARKER}\nNEW\n${END_MARKER}\nb`);
        expect(spliceBlock(out, "NEW")).toBe(out);
    });

    it("parseArgs() rejects unknown flags and flags without values", () => {
        expect(() => parseArgs(["--nope"])).toThrow(/Unknown argument/);
        expect(() => parseArgs(["--readme"])).toThrow(/needs a value/);
        expect(() => parseArgs(["--results", "--check"])).toThrow(/needs a value/);
        expect(parseArgs(["--check"]).check).toBe(true);
    });
});

describe("report:readme on the committed results files (copied to a temp dir)", () => {
    it("renders a complete block, and a second run gives no diff", () => {
        const realResults = path.join(dir, "real", "results");
        for (const rel of Object.values(SOURCES)) {
            fs.mkdirSync(path.dirname(path.join(realResults, rel)), {recursive: true});
            fs.copyFileSync(path.join(RESULTS_DIR, rel), path.join(realResults, rel));
        }
        const args = ["--readme", readmePath, "--results", realResults];
        expect(main(args, {log})).toBe(0);
        const first = read();
        expect(main(args, {log})).toBe(0);
        expect(read()).toBe(first);
        const block = blockOf(first);
        for (const id of ["R0", "R1m", "R2", "R1q", "R2n", "R2-t", "R3", "R4"]) expect(block).toMatch(new RegExp(`\\| ${id.replace("-", "\\-")} `));
        expect(block).toMatch(/\| R3 hybrid \+ reranker \| 30 \|/);
        expect(block).not.toMatch(/n\/a|undefined|NaN/);
        // Same text as when rendered straight from the repo's results folder.
        expect(buildReadme({readmePath, resultsDir: RESULTS_DIR}).after).toBe(first);
    });
});
