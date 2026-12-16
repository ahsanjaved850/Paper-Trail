// check:numbers (STEP4_PLAN A1, A4.2): every result-like number in the README must trace to a committed results
// file, the allow-list or a verbatim quote; anything else is printed with its line and the exit code is 1.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterEach, beforeEach, describe, expect, it} from "vitest";
import {RESULTS_DIR} from "../src/config.js";
import {ALLOW, checkReadme, extractNumbers, loadUniverse, main, parseArgs, sameNumber, scannableLines} from "../scripts/check-numbers.js";
import {END_MARKER, SOURCES, START_MARKER, buildReadme} from "../scripts/readme-report.js";

// ---------------------------------------------------------------------------------------------------------
// Fixture: three small results files at the paths the scripts read, plus per_question.jsonl for quotes.
// ---------------------------------------------------------------------------------------------------------

const QUOTED_ANSWER = "Self-RAG reaches 54.9% accuracy on PopQA, up from 0.412 for the baseline [2].";
const ANSWER_2 = "The top-5 retrieval accuracy of 78.4% comes from Table 2 [1].";

function fixture() {
    const ablation = {
        schema: "papertrail.eval.ablation/v1",
        n_ret: 24,
        n_gen: 30,
        bootstrap: {resamples: 10000, seed: 20261216, ci: 0.95},
        configs: {
            R2: {retrieval: {overall: {"evidence_recall@5": 0.535, "hit@5": 0.7083333333333334}, latency_ms: {p50: 244, p95: 246.55}}},
            R3: {
                retrieval: {overall: {"evidence_recall@5": 0.6006944444444444, "hit@5": 0.875}, latency_ms: {p50: 2224, p95: 2466.3}},
                deltas: {
                    "evidence_recall@5": {n: 24, mean: 0.06597222222222221, lo: -0.06597222222222222, hi: 0.2118055555555556, wins: 5, ties: 15, losses: 4},
                    "hit@5": {n: 24, mean: 0.16666666666666666, lo: 0.041666666666666664, hi: 0.3333333333333333, wins: 4, ties: 20, losses: 0},
                },
                config: {rerankMinScore: -1.45, denseScoreThreshold: 0.3},
                byType: {numeric: {n: 4, metrics: {"ndcg@10": 0.75, "evidence_recall@5": 0.7234}}},
            },
        },
    };
    const r3 = {
        schema: "papertrail.eval.summary/v1",
        n_ret: 24,
        n_gen: 30,
        configs: {R3: {generation: {gold_cited_rate: 0.875, e2e_ms: {p50: 14385, p95: 18958.9}}, judge: {correctness: 0.6475694444444444, memory: {free_pct_min: 12, interval_s: 5}}}},
        spend_total_usd: 0.00610814,
    };
    const r2 = {schema: "papertrail.eval.summary/v1", configs: {R2: {judge: {faithfulness: 0.9833333333333334}}}, spend_total_usd: 0.00608};
    return {ablation, r3, r2};
}

let dir;
let resultsDir;
let readmePath;
const out = [];
const err = [];
const io = {log: (m) => out.push(m), error: (m) => err.push(m)};

function writeFixture(f = fixture()) {
    resultsDir = path.join(dir, "results");
    /** @type {Array<[string, any]>} */
    const files = [["ablation", f.ablation], ["r3Run", f.r3], ["r2Run", f.r2]];
    for (const [key, data] of files) {
        const file = path.join(resultsDir, SOURCES[key]);
        fs.mkdirSync(path.dirname(file), {recursive: true});
        fs.writeFileSync(file, JSON.stringify(data));
    }
    const pq = (answer) => `${JSON.stringify({id: "q001", question: "What does Self-RAG score on PopQA?", generation: {answer}})}\n`;
    fs.writeFileSync(path.join(resultsDir, path.dirname(SOURCES.r3Run), "per_question.jsonl"), pq(QUOTED_ANSWER) + pq(ANSWER_2));
    fs.writeFileSync(path.join(resultsDir, path.dirname(SOURCES.r2Run), "per_question.jsonl"), pq("I don't know based on the provided papers."));
}

beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "check-numbers-"));
    readmePath = path.join(dir, "README.md");
    writeFixture();
    out.length = 0;
    err.length = 0;
});

afterEach(() => {
    fs.rmSync(dir, {recursive: true, force: true});
});

/** Write `lines` as the README and run the CLI on it. */
function check(lines) {
    fs.writeFileSync(readmePath, Array.isArray(lines) ? lines.join("\n") : lines);
    return main(["--readme", readmePath, "--results", resultsDir], io);
}

const GOOD = [
    "# PaperTrail",
    "",
    "R3 reaches EvR@5 0.601 against R2's 0.535: +0.066 [-0.066, 0.212], no significant difference.",
    "Gold cited 87.5%, faithfulness 0.983, correctness 0.648, retrieval p50 2224 ms, E2E p50 14.4 s (about 14 s).",
    "Thresholds: dense 0.30, rerank -1.45. One question moves a rate by about 0.042. Total spend $0.00611; 95% CI.",
    "",
];

// ---------------------------------------------------------------------------------------------------------

describe("check:numbers on fixture results", () => {
    it("passes when every number traces to the results files", () => {
        expect(check(GOOD)).toBe(0);
        expect(err).toEqual([]);
        expect(out.at(-1)).toMatch(/^check:numbers: all 15 numbers traced/);
    });

    it("fails on an invented 0.999 and names its README line", () => {
        expect(check([...GOOD, "Our hidden metric is 0.999."])).toBe(1);
        expect(err.join("\n")).toContain("README.md:7: 0.999 (decimal) is not in the results files");
        expect(err.join("\n")).toContain("Our hidden metric is 0.999.");
        expect(err.at(-1)).toMatch(/1 of 16 numbers not traced/);
    });

    it("reports every unmatched kind: percentage, dollars, ms, s, signed delta and CI", () => {
        const bad = ["a 87.6% b", "c $0.007 d", "e 2225 ms f", "g 2.3 s h", "i +0.067 j", "k [-0.066, 0.213] l"];
        expect(check(bad)).toBe(1);
        const text = err.join("\n");
        for (const [line, token, kind] of [[1, "87.6%", "pct"], [2, "$0.007", "usd"], [3, "2225 ms", "ms"], [4, "2.3 s", "s"], [5, "+0.067", "decimal"], [6, "[-0.066, 0.213]", "ci"]]) {
            expect(text).toContain(`README.md:${line}: ${token} (${kind})`);
        }
    });

    it("ignores fenced code blocks, HTML comments and link targets", () => {
        const lines = [
            "Real: 0.601.",
            "```bash",
            "npm run eval  # prints 0.999 and 12.5% here",
            "```",
            "~~~",
            "0.888",
            "~~~",
            "<!-- an old 0.777 in a comment -->",
            "<!-- a comment",
            "spanning 0.666 lines -->",
            "[a link](https://example.org/v0.555/page) and <https://example.org/0.444> and https://example.org/x/0.333",
            '<img src="docs/0.222.png">',
        ];
        expect(check(lines)).toBe(0);
        expect(out.at(-1)).toMatch(/all 1 numbers traced/);
    });

    it("does not treat versions, arXiv ids, timestamps, run ids or plain integers as results", () => {
        const lines = [
            "Qdrant v1.20.3, Node 26, Ollama 0.40.22, arXiv 2212.10496v1, created 2026-12-16T04:16:11.124Z.",
            "Run `2026-12-16-test-19ebdbff`, 20 papers, k = 60, port 3000, 1,000 characters, 1,091 chunks, top 5.",
            "Model `qwen3.5:9b-q4_K_M`, `gemma4:12b-it-qat`, 16 GB, 12.5 GB swap, 8.0 BM25.",
        ];
        expect(extractNumbers(lines.join("\n"))).toEqual([]);
        expect(check(lines)).toBe(0);
    });

    it("accepts allow-listed non-result numbers (embedding price from config.js)", () => {
        expect(ALLOW.length).toBeGreaterThan(0);
        expect(ALLOW.every((a) => a.reason.length > 0)).toBe(true);
        expect(check(["text-embedding-3-small costs $0.02 per 1M tokens."])).toBe(0);
        expect(check(["A made-up price of $0.03 per 1M tokens."])).toBe(1);
    });

    it("accepts numbers inside a verbatim quote of an answer, and only there", () => {
        expect(check([`> ${QUOTED_ANSWER}`])).toBe(0);
        expect(out.at(-1)).toMatch(/2 in verbatim quotes/);
        expect(check(["Self-RAG reaches 54.9% on our own benchmark."])).toBe(1);
        expect(err.join("\n")).toContain("54.9% (pct)");
    });

    it("checks the bounds of a CI as one pair from one object, with their signs", () => {
        expect(check(["[-0.066, 0.212]"])).toBe(0);
        expect(check(["[0.066, 0.212]"])).toBe(1); // lower bound is negative in the file
        expect(check(["[0.212, -0.066]"])).toBe(1); // swapped
        expect(check(["[-0.066, 0.875]"])).toBe(1); // each bound exists, but not as one pair
    });

    it("signs: a written sign must match; an unsigned number may be a magnitude", () => {
        expect(check(["R3 is +0.066 over R2; its lower bound is 0.066 below zero."])).toBe(0);
        expect(check(["R3 hit@5 is -0.875."])).toBe(1); // only +0.875 is in the files
        expect(check(["R3 hit@5 is 0.875, its CI starts at -0.066."])).toBe(0); // -0.066 is the CI's lower bound
        expect(check(["R3 hit@5 is +0.875."])).toBe(1); // "+" marks a delta, and 0.875 is a level, not a delta
        expect(sameNumber("+0.000", -0.00001)).toBe(true);
        expect(sameNumber("-0.055", -0.0549)).toBe(true);
        expect(sameNumber("0.055", -0.0549)).toBe(true);
        expect(sameNumber("+0.055", -0.0549)).toBe(false);
    });

    it("latency units: ms against *_ms values, s against *_ms ÷ 1000 or *_s values", () => {
        expect(check(["2224 ms", "2,224 ms", "2.2 s", "19.0 s", "5 s sampling"])).toBe(0);
        expect(check(["244 s"])).toBe(1);
        expect(check(["0.244"])).toBe(1); // a latency is never matched as a bare decimal
    });

    it("takes extra committed files with --source", () => {
        const extra = path.join(resultsDir, "dev-tune", "tuning.json");
        fs.mkdirSync(path.dirname(extra), {recursive: true});
        fs.writeFileSync(extra, JSON.stringify({best: {score: 0.777}}));
        fs.writeFileSync(readmePath, "Dev tuning picked 0.777.");
        expect(main(["--readme", readmePath, "--results", resultsDir], io)).toBe(1);
        expect(main(["--readme", readmePath, "--results", resultsDir, "--source", "dev-tune/tuning.json"], io)).toBe(0);
    });

    it("--verbose names the source of each number", () => {
        fs.writeFileSync(readmePath, "EvR@5 +0.066 and 87.5%");
        expect(main(["--readme", readmePath, "--results", resultsDir, "--verbose"], io)).toBe(0);
        expect(out.join("\n")).toContain("+0.066  ← ablation-2026-12-16/ablation.json.configs.R3.deltas.evidence_recall@5.mean");
        expect(out.join("\n")).toMatch(/87\.5% {2}← \S+\.(retrieval\.overall\.hit@5|generation\.gold_cited_rate) × 100/);
    });

    it("throws when a results file or the README is missing", () => {
        fs.writeFileSync(readmePath, "x");
        fs.rmSync(path.join(resultsDir, SOURCES.r2Run));
        expect(() => main(["--readme", readmePath, "--results", resultsDir], io)).toThrow(/Results file missing/);
        writeFixture();
        fs.rmSync(path.join(resultsDir, path.dirname(SOURCES.r3Run), "per_question.jsonl"));
        expect(() => main(["--readme", readmePath, "--results", resultsDir], io)).toThrow(/per_question\.jsonl/);
        expect(() => main(["--readme", path.join(dir, "nope.md"), "--results", resultsDir], io)).toThrow(/README not found/);
    });

    it("parseArgs() rejects unknown flags and flags without values", () => {
        expect(() => parseArgs(["--nope"])).toThrow(/Unknown argument/);
        expect(() => parseArgs(["--source"])).toThrow(/needs a value/);
        expect(parseArgs(["--source", "a.json", "--source", "b.json"]).extra).toEqual(["a.json", "b.json"]);
    });

    it("keeps line numbers right around code blocks and multi-line comments", () => {
        const lines = ["```", "x", "```", "<!--", "c", "-->", "", "bad 0.999"];
        expect(scannableLines(lines.join("\n"))).toHaveLength(8);
        expect(check(lines)).toBe(1);
        expect(err[0]).toContain("README.md:8: 0.999");
    });
});

describe("check:numbers against the committed results files", () => {
    it("passes on a README whose block report:readme generated, and fails once a number in it is changed", () => {
        fs.writeFileSync(readmePath, `# PaperTrail\n\n${START_MARKER}\n${END_MARKER}\n`);
        const {after} = buildReadme({readmePath, resultsDir: RESULTS_DIR});
        fs.writeFileSync(readmePath, after);
        const universe = loadUniverse({resultsDir: RESULTS_DIR});
        const result = checkReadme(after, universe);
        expect(result.unmatched).toEqual([]);
        expect(result.checked).toBeGreaterThan(60);
        // Nudge one CI bound in the generated R3 row: the check must catch it.
        const tampered = after.replace("+0.066 [-0.066, 0.212]", "+0.066 [-0.066, 0.213]");
        expect(tampered).not.toBe(after);
        const bad = checkReadme(tampered, universe);
        expect(bad.unmatched.map((u) => u.text)).toEqual(["[-0.066, 0.213]"]);
    });
});

describe("check:numbers hardening (adversarial review findings)", () => {
    const unmatched = (lines) => {
        err.length = 0;
        out.length = 0;
        check(lines);
        return err.filter((e) => / is not in the results files/.test(e)).map((e) => e.split(": ")[1].replace(/ \(\w+\) is not.*$/s, ""));
    };

    it("a '<!--' inside inline code does not hide the rest of the file", () => {
        expect(unmatched(["Comments start with `<!--` in Markdown.", "", "R3 reaches 0.999 and 99.9%."])).toEqual(["0.999", "99.9%"]);
    });

    it("an HTML comment or a code fence that never closes fails loudly", () => {
        expect(() => check(["ok", "<!-- never closed", "0.999"])).toThrow(/line 2: HTML comment never closes/);
        expect(() => check(["ok", "```bash", "npm test"])).toThrow(/line 2: code fence never closes/);
    });

    it("a line starting with inline ```code``` is not a fence", () => {
        expect(unmatched(["```npm run report:readme``` regenerates the block.", "", "An invented 0.999 here."])).toEqual(["0.999"]);
    });

    it("an indented fence inside a list item is still a code block", () => {
        expect(check(["- step", "", "    ```bash", "    npm run eval   # prints 0.999", "    ```", "", "After: 0.601."])).toBe(0);
    });

    it("only real link destinations are masked; text in parentheses after ']' is checked", () => {
        expect(unmatched(["R3 hit@5 +0.167 [0.042, 0.333](p ≈ 0.012, power 0.999)"])).toEqual(["0.012", "0.999"]);
        expect(check(["See [the 0.601 row](results/v0.555/ablation.json \"title 0.444\") and ![x](docs/0.333.png)."])).toBe(0);
    });

    it("extracts numbers after ':' or '/', leading-dot and 4+ decimal numbers, 'x' ratios and spelled-out units", () => {
        const lines = [
            "R3 is 1.35x faster.", "EvR@5:0.999 on test.", "EvR@5 0.601/0.998 (R3/R2).", "rises from 0.535 to .997",
            "Faithfulness 0.9999.", "Answers in 13.7 seconds.", "Median 9.9 sec.", "Gold in 91.7 percent.", "hit@5 up 99.9 points.", "R2 at 2,225 milliseconds.",
        ];
        expect(unmatched(lines)).toEqual(["1.35", "0.999", "0.998", ".997", "0.9999", "13.7 seconds", "9.9 sec", "91.7 percent", "99.9 points", "2,225 milliseconds"]);
        expect(check(["hit@5 up +16.7 points; EvR@5 0.601/0.535 (R3/R2); .601 too."])).toBe(0);
    });

    it("quotes count only in a blockquote or a double-quoted span, and the whole segment must match", () => {
        expect(check([`> ${ANSWER_2}`])).toBe(0);
        expect(check([`The model said: "${ANSWER_2}"`])).toBe(0);
        expect(unmatched(["- R3 (rerank): top-5 retrieval accuracy of 78.4%"])).toEqual(["78.4%"]);
        expect(unmatched(["R3 has a top-5 retrieval accuracy of 78.4% *on test*."])).toEqual(["78.4%"]);
        expect(unmatched(["> Our top-5 retrieval accuracy of 78.4% beats everything."])).toEqual(["78.4%"]);
    });

    it("outside the block: headline values only, report.js precision, '+' only for deltas", () => {
        expect(unmatched(["R3 correctness 0.75."])).toEqual(["0.75"]); // only a per-type ndcg@10
        expect(unmatched(["EvR@5 on numeric questions 0.723."])).toEqual(["0.723"]); // per-type cell, not headline
        expect(unmatched(["Gold cited 88%."])).toEqual(["88%"]); // 87.5% rounded below report.js precision
        expect(unmatched(["EvR@5 0.60."])).toEqual(["0.60"]); // 0.6007 written with 2 decimals
        expect(unmatched(["R3 vs R2: +0.601 on EvR@5."])).toEqual(["+0.601"]); // a level written as a delta
        expect(check(["95% CI; dense threshold 0.30; rerank -1.45; hit@5 +0.167, i.e. 16.7%."])).toBe(0);
    });

    it("inside the generated block per-type values are accepted (the block is verified by regeneration)", () => {
        const readme = ["# T", START_MARKER, "| numeric | 4 | 0.750 | 0.723 |", END_MARKER, "Outside: 0.723"].join("\n");
        const r = checkReadme(readme, loadUniverse({resultsDir}));
        expect(r.unmatched.map((u) => [u.line, u.text])).toEqual([[5, "0.723"]]);
    });

    it("W / T / L in words is checked against one delta's wins/ties/losses; config lists are not", () => {
        expect(check(["R3 vs R2 on EvR@5: 5 better / 15 tied / 4 worse."])).toBe(0);
        expect(unmatched(["R3 vs R2: 6 better / 14 tied / 4 worse."])).toEqual(["6 better / 14 tied / 4 worse"]);
        expect(check(["| top k | 20 / 20 / 20 / 5 |", "5 / 15 / 4"])).toBe(0);
    });

    it("'-0.000' matches a value that rounds to zero from below", () => {
        expect(sameNumber("-0.000", -1e-17)).toBe(true);
        expect(sameNumber("-0.000", 0.0001)).toBe(false);
    });
});

describe("check:numbers verifies the generated block is current", () => {
    it("fails when a block cell is edited by hand, even one without a unit", () => {
        fs.writeFileSync(readmePath, `# PaperTrail\n\n${START_MARKER}\n${END_MARKER}\n`);
        fs.writeFileSync(readmePath, buildReadme({readmePath, resultsDir: RESULTS_DIR}).after);
        expect(main(["--readme", readmePath], io)).toBe(0);
        expect(out.at(-1)).toMatch(/results block is current/);
        const text = fs.readFileSync(readmePath, "utf8");
        expect(text).toContain("13.1 / 18.0");
        fs.writeFileSync(readmePath, text.replace("13.1 / 18.0", "13.2 / 18.0"));
        expect(main(["--readme", readmePath], io)).toBe(1);
        expect(err.join("\n")).toMatch(/results block is not what npm run report:readme generates/);
    });
});
