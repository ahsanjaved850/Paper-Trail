// Regenerate the results block in README.md from the committed results files (STEP4_PLAN A1).
// `npm run report:readme [-- --readme <path>] [--results <dir>] [--check]`
//
// Rewrites only the text between `<!-- results:start -->` and `<!-- results:end -->`; everything outside the
// markers is kept byte for byte. Every number in the block is read from the source files below and formatted
// with report.js's helpers: none is typed by hand. Same inputs give byte-identical output (A4.1): no clock, no
// environment, no machine paths. A missing or doubled marker, a missing source file, a missing field or two
// sources that disagree stop the script before anything is written; the README is replaced in one rename,
// so a partial block is never written.
//
//   --readme <path>   README to update (default <root>/README.md). Use a scratch copy while testing.
//   --results <dir>   Results folder holding the source files (default results/).
//   --check           Write nothing; exit 1 when the block is out of date (exit 0 when it is current).

import fs from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {PROJECT_ROOT, RESULTS_DIR} from "../src/config.js";
import {CONFIG_LABELS, num, pct} from "../src/eval/report.js";

export const START_MARKER = "<!-- results:start -->";
export const END_MARKER = "<!-- results:end -->";
export const DEFAULT_README = path.join(PROJECT_ROOT, "README.md");

/**
 * The committed results files the block is built from (STEP4_PLAN A1), relative to the results folder.
 * The two answer runs are the ones ablation.json names in `gen_judge_run` for R3 and R2; loadSources checks that.
 */
export const SOURCES = Object.freeze({
    ablation: "ablation-2026-12-16/ablation.json", // retrieval rows, deltas with CIs and W/T/L, retrieval latencies
    r3Run: "2026-12-16-test-19ebdbff/summary.json", // R3 answers and R3 per-type retrieval
    r2Run: "2026-12-16-test-r2-judge4096/summary.json", // R2 answers (judge num_ctx 4096 re-judge, Step 2 Wave 0)
});

const ABLATION_SCHEMA = "papertrail.eval.ablation/v1";
const SUMMARY_SCHEMA = "papertrail.eval.summary/v1";
const BASELINE = "R2";
const ANSWER_CONFIGS = Object.freeze(["R2", "R3"]);
const PER_TYPE_CONFIG = "R3";
/** Generation fields printed in the answer table (and compared between ablation.json and the run summary). */
const GEN_FIELDS = Object.freeze(["n_gen", "citation_validity", "gold_cited_rate", "correct_refusal_rate", "false_refusal_rate", "e2e_ms.p50", "e2e_ms.p95", "counts.answerable", "counts.unanswerable"]);
const JUDGE_FIELDS = Object.freeze(["faithfulness", "correctness", "model", "prompt_version", "options.num_ctx"]);

// ---------------------------------------------------------------------------------------------------------
// Strict field access: a missing number is an error, never "n/a" in the README.
// ---------------------------------------------------------------------------------------------------------

/** @param {any} obj @param {string} dotted */
function dig(obj, dotted) {
    return dotted.split(".").reduce((o, k) => (o === null || o === undefined ? undefined : o[k]), obj);
}

/**
 * A finite number at `dotted` inside `obj`, or a thrown error naming the file and field.
 * @param {any} obj @param {string} dotted @param {string} where
 * @returns {number}
 */
export function needNum(obj, dotted, where) {
    const v = dig(obj, dotted);
    if (typeof v !== "number" || !Number.isFinite(v)) throw new Error(`${where}: expected a number at "${dotted}", found ${JSON.stringify(v)}.`);
    return v;
}

/** @param {any} obj @param {string} dotted @param {string} where @returns {string} */
function needStr(obj, dotted, where) {
    const v = dig(obj, dotted);
    if (typeof v !== "string" || v === "") throw new Error(`${where}: expected a string at "${dotted}", found ${JSON.stringify(v)}.`);
    return v;
}

/** @param {string} file @param {string} label */
function readJson(file, label) {
    if (!fs.existsSync(file)) throw new Error(`Source file missing (${label}): ${file}`);
    try {
        return JSON.parse(fs.readFileSync(file, "utf8"));
    } catch (err) {
        throw new Error(`Source file is not valid JSON (${label}): ${file}: ${err instanceof Error ? err.message : String(err)}`);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Sources
// ---------------------------------------------------------------------------------------------------------

/**
 * Read the three source files and check that they belong together. Throws on anything missing or inconsistent.
 * @param {{ resultsDir?: string, sources?: Record<string, string> }} [opts]
 * @returns {{ ablation: any, r3: any, r2: any, files: { ablation: string, r3Run: string, r2Run: string } }}
 */
export function loadSources({resultsDir = RESULTS_DIR, sources = SOURCES} = {}) {
    const files = {
        ablation: path.join(resultsDir, sources.ablation),
        r3Run: path.join(resultsDir, sources.r3Run),
        r2Run: path.join(resultsDir, sources.r2Run),
    };
    const ablation = readJson(files.ablation, "ablation");
    const r3 = readJson(files.r3Run, "R3 run summary");
    const r2 = readJson(files.r2Run, "R2 run summary");
    const A = sources.ablation;

    if (ablation.schema !== ABLATION_SCHEMA) throw new Error(`${A}: schema is ${JSON.stringify(ablation.schema)}, expected "${ABLATION_SCHEMA}".`);
    for (const [s, name] of [[r3, sources.r3Run], [r2, sources.r2Run]]) {
        if (s.schema !== SUMMARY_SCHEMA) throw new Error(`${name}: schema is ${JSON.stringify(s.schema)}, expected "${SUMMARY_SCHEMA}".`);
        if (s.split !== ablation.split) throw new Error(`${name}: split "${s.split}" differs from the ablation's "${ablation.split}".`);
        if (s.golden?.sha256 !== ablation.golden?.sha256) throw new Error(`${name}: golden set sha256 differs from the ablation's.`);
        if (s.n_gen !== ablation.n_gen || s.n_ret !== ablation.n_ret) throw new Error(`${name}: n_ret/n_gen ${s.n_ret}/${s.n_gen} differ from the ablation's ${ablation.n_ret}/${ablation.n_gen}.`);
    }
    if (ablation.baseline !== BASELINE) throw new Error(`${A}: baseline is ${JSON.stringify(ablation.baseline)}, expected "${BASELINE}".`);
    if (!ablation.configs || Object.keys(ablation.configs).length === 0) throw new Error(`${A}: no configs.`);
    if (!ablation.configs[BASELINE]) throw new Error(`${A}: the baseline ${BASELINE} is missing from configs.`);
    if (Array.isArray(ablation.missing) && ablation.missing.length) throw new Error(`${A}: configs missing from the ablation: ${ablation.missing.join(", ")}.`);

    // Each answer row must come from the run that ablation.json itself names, and say the same thing.
    for (const [id, s, name] of [["R3", r3, sources.r3Run], ["R2", r2, sources.r2Run]]) {
        const a = ablation.configs[id];
        if (!a) throw new Error(`${A}: config ${id} is missing.`);
        if (a.gen_judge_run !== s.run_id) throw new Error(`${A}: ${id} answers come from run "${a.gen_judge_run}", but ${name} is run "${s.run_id}".`);
        const c = s.configs?.[id];
        if (!c?.generation || !c?.judge) throw new Error(`${name}: config ${id} has no generation or judge results.`);
        if (!a.generation || !a.judge) throw new Error(`${A}: config ${id} has no generation or judge results.`);
        if (c.config_hash !== a.config_hash) throw new Error(`${name}: ${id} configHash ${c.config_hash} differs from the ablation's ${a.config_hash}.`);
        /** @type {Array<[string, readonly string[]]>} */
        const parts = [["generation", GEN_FIELDS], ["judge", JUDGE_FIELDS]];
        for (const [part, fields] of parts) {
            for (const f of fields) {
                const x = dig(c[part], f);
                const y = dig(a[part], f);
                if (x === undefined || x !== y) throw new Error(`Sources disagree on ${id} ${part}.${f}: ${name} has ${JSON.stringify(x)}, ${A} has ${JSON.stringify(y)}.`);
            }
        }
    }
    // The retrieval rows come from ablation.json and the per-type rows from the R3 summary: they must agree.
    for (const [id, s, name] of [["R3", r3, sources.r3Run], ["R2", r2, sources.r2Run]]) {
        for (const part of ["overall", "byType"]) {
            const x = s.configs[id].retrieval?.[part];
            const y = ablation.configs[id].retrieval?.[part];
            if (x === undefined || JSON.stringify(x) !== JSON.stringify(y)) throw new Error(`Sources disagree on ${id} retrieval.${part}: ${name} and ${A} differ.`);
        }
    }
    if (!r3.configs?.[PER_TYPE_CONFIG]?.retrieval?.byType) throw new Error(`${sources.r3Run}: no ${PER_TYPE_CONFIG} retrieval.byType.`);
    return {ablation, r3, r2, files};
}

// ---------------------------------------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------------------------------------

/** "-0.000" (a value in (-0.0005, 0), e.g. float noise in a mean that cancels out) is zero at this precision. */
function foldZero(s) {
    return /^-0\.0+$/.test(s) ? s.slice(1) : s;
}

/** A CI bound: num() with "-0.000" folded into "0.000". */
export function bound(x) {
    return foldZero(num(x));
}

/** Signed 3-decimal delta, the way ablation.js prints it (+0.066, -0.055, +0.000), with "-0.000" printed as "+0.000". */
export function signed(x) {
    const s = foldZero(x.toFixed(3));
    return s.startsWith("-") ? s : `+${s}`;
}

/** @param {string[]} cells */
function row(cells) {
    return `| ${cells.join(" | ")} |`;
}

/** @param {string[]} headers @param {string[][]} rows */
function table(headers, rows) {
    return [row(headers), row(headers.map(() => "---")), ...rows.map(row)].join("\n");
}

/**
 * Repo-relative link target for a source file: "<results folder name>/<source>", forward slashes. It does not
 * depend on where the README or the repo sits, so a scratch copy renders the same block as the real README
 * (which lives at the repo root, next to results/), and no machine path ever reaches the README.
 */
function sourceLink(resultsDirName, source) {
    return [resultsDirName, ...source.split(/[\\/]/)].join("/");
}

function retrievalTable(ablation) {
    const A = SOURCES.ablation;
    const rows = Object.entries(ablation.configs).map(([id, c]) => {
        const w = `${A} configs.${id}`;
        const m = c.retrieval?.overall;
        const cells = [
            CONFIG_LABELS[id] ?? id,
            num(needNum(m, "hit@5", w)),
            num(needNum(m, "evidence_recall@5", w)),
            num(needNum(m, "evidence_recall@20", w)),
            num(needNum(m, "mrr@10", w)),
        ];
        if (id === BASELINE) {
            cells.push("baseline", "—", "—");
        } else {
            const d = c.deltas?.["evidence_recall@5"];
            if (typeof d?.verdict !== "string") throw new Error(`${w}: no deltas.evidence_recall@5.verdict.`);
            cells.push(
                `${signed(needNum(d, "mean", w))} [${bound(needNum(d, "lo", w))}, ${bound(needNum(d, "hi", w))}]`,
                `${needNum(d, "wins", w)} / ${needNum(d, "ties", w)} / ${needNum(d, "losses", w)}`,
                d.verdict,
            );
        }
        cells.push(num(needNum(c, "retrieval.latency_ms.p50", w), 0));
        return cells;
    });
    const first = Object.values(ablation.configs)[0];
    const latencyNote = first?.retrieval?.latency_ms?.note;
    return [
        `**Retrieval** (${ablation.split} split, n_ret = ${ablation.n_ret} answerable questions). EvR = evidence recall, the primary metric. Δ = config − ${BASELINE} per question, paired bootstrap (${needNum(ablation, "bootstrap.resamples", A).toLocaleString("en-US")} resamples, seed ${needNum(ablation, "bootstrap.seed", A)}, ${pct(needNum(ablation, "bootstrap.ci", A), 0)} CI); a config is better or worse than ${BASELINE} only when the CI excludes 0. With n_ret = ${ablation.n_ret}, one question moves a rate by about ${num(1 / ablation.n_ret)}.`,
        "",
        table(["Config", "hit@5", "EvR@5", "EvR@20", "MRR@10", `Δ EvR@5 vs ${BASELINE} [${pct(needNum(ablation, "bootstrap.ci", A), 0)} CI]`, "W / T / L", "Verdict", "Retrieval p50 (ms)"], rows),
        "",
        ...(typeof latencyNote === "string" ? [`Retrieval latency: ${latencyNote}.`, ""] : []),
    ].join("\n");
}

function answerTable(sources) {
    const runs = {R2: {s: sources.r2, name: SOURCES.r2Run}, R3: {s: sources.r3, name: SOURCES.r3Run}};
    const rows = ANSWER_CONFIGS.map((id) => {
        const {s, name} = runs[id];
        const w = `${name} configs.${id}`;
        const g = s.configs[id].generation;
        const j = s.configs[id].judge;
        return [
            CONFIG_LABELS[id] ?? id,
            String(needNum(g, "n_gen", w)),
            num(needNum(j, "faithfulness", w)),
            num(needNum(j, "correctness", w)),
            pct(needNum(g, "citation_validity", w)),
            pct(needNum(g, "gold_cited_rate", w)),
            pct(needNum(g, "correct_refusal_rate", w)),
            pct(needNum(g, "false_refusal_rate", w)),
            `${num(needNum(g, "e2e_ms.p50", w) / 1000, 1)} / ${num(needNum(g, "e2e_ms.p95", w) / 1000, 1)}`,
            `\`${s.run_id}\``,
        ];
    });
    const judges = ANSWER_CONFIGS.map((id) => {
        const {s, name} = runs[id];
        const j = s.configs[id].judge;
        const w = `${name} configs.${id}.judge`;
        return `\`${needStr(j, "model", w)}\`, prompt ${needStr(j, "prompt_version", w)}, num_ctx ${needNum(j, "options.num_ctx", w)}`;
    });
    const chats = ANSWER_CONFIGS.map((id) => needStr(runs[id].s.configs[id].generation, "model", `${runs[id].name} configs.${id}.generation`));
    const g3 = sources.r3.configs.R3.generation;
    const judgeLine = judges.every((x) => x === judges[0]) ? `Judge ${judges[0]} for both rows` : ANSWER_CONFIGS.map((id, i) => `${id} judge ${judges[i]}`).join("; ");
    const chatLine = chats.every((x) => x === chats[0]) ? `answer model \`${chats[0]}\`` : ANSWER_CONFIGS.map((id, i) => `${id} answer model \`${chats[i]}\``).join(", ");
    return [
        `**Answers** (n_gen = ${needNum(g3, "n_gen", SOURCES.r3Run)}: ${needNum(g3, "counts.answerable", SOURCES.r3Run)} answerable and ${needNum(g3, "counts.unanswerable", SOURCES.r3Run)} unanswerable questions). Faithfulness and correctness come from the local judge; correct refusal is over the unanswerable questions, false refusal over the answerable ones.`,
        "",
        table(["Config", "n_gen", "Faithfulness", "Correctness", "Citation validity", "Gold cited", "Correct refusal", "False refusal", "E2E p50 / p95 (s)", "Run"], rows),
        "",
        `${judgeLine}; ${chatLine}. E2E latency comes from the eval run (retrieval + generation, model load excluded).`,
        "",
    ].join("\n");
}

function perTypeTable(r3) {
    const w = `${SOURCES.r3Run} configs.${PER_TYPE_CONFIG}.retrieval.byType`;
    const byType = r3.configs[PER_TYPE_CONFIG].retrieval.byType;
    const types = Object.keys(byType).sort();
    if (types.length === 0) throw new Error(`${w}: empty.`);
    const rows = types.map((t) => [t, String(needNum(byType[t], "n", `${w}.${t}`)), num(needNum(byType[t], "metrics.hit@5", `${w}.${t}`)), num(needNum(byType[t], "metrics.evidence_recall@5", `${w}.${t}`))]);
    const ns = types.map((t) => byType[t].n);
    return [
        `**${CONFIG_LABELS[PER_TYPE_CONFIG] ?? PER_TYPE_CONFIG} by question type** (answerable questions only). n per type is ${Math.min(...ns)}–${Math.max(...ns)}: too small for conclusions about any single type.`,
        "",
        table(["Type", "n", "hit@5", "EvR@5"], rows),
        "",
    ].join("\n");
}

/**
 * The text that goes between the markers (without the markers). Pure: same sources give the same string.
 * @param {{ ablation: any, r3: any, r2: any, files: { ablation: string, r3Run: string, r2Run: string } }} sources
 * @param {{ resultsDirName?: string, names?: Record<string, string> }} [opts] - How the "Source:" links name the files.
 */
export function renderResultsBlock(sources, {resultsDirName = "results", names = SOURCES} = {}) {
    const {ablation, r3, r2} = sources;
    const files = {ablation: sourceLink(resultsDirName, names.ablation), r3Run: sourceLink(resultsDirName, names.r3Run), r2Run: sourceLink(resultsDirName, names.r2Run)};
    const link = (target) => `[\`${target}\`](${target})`;
    return [
        "<!-- Generated by `npm run report:readme` from the files named under Source. Do not edit by hand: rerun the script. -->",
        "",
        retrievalTable(ablation),
        answerTable(sources),
        perTypeTable(r3),
        `Source: ${link(files.ablation)} (run \`${ablation.run_id}\`): retrieval table; ${link(files.r3Run)} (run \`${r3.run_id}\`): R3 answers and the per-type table; ${link(files.r2Run)} (run \`${r2.run_id}\`): R2 answers.`,
    ].join("\n");
}

// ---------------------------------------------------------------------------------------------------------
// README splice
// ---------------------------------------------------------------------------------------------------------

/** @param {string} text @param {string} needle */
function countOf(text, needle) {
    let n = 0;
    for (let i = text.indexOf(needle); i !== -1; i = text.indexOf(needle, i + needle.length)) n++;
    return n;
}

/**
 * Replace the text between the markers with `block`. Throws unless each marker occurs exactly once, start first.
 * @param {string} readme @param {string} block
 * @returns {string}
 */
export function spliceBlock(readme, block) {
    const starts = countOf(readme, START_MARKER);
    const ends = countOf(readme, END_MARKER);
    if (starts !== 1 || ends !== 1) throw new Error(`README must contain each marker exactly once: found ${starts} × "${START_MARKER}" and ${ends} × "${END_MARKER}".`);
    const s = readme.indexOf(START_MARKER);
    const e = readme.indexOf(END_MARKER);
    if (e < s) throw new Error(`"${END_MARKER}" comes before "${START_MARKER}".`);
    const eol = readme.includes("\r\n") ? "\r\n" : "\n"; // keep a CRLF README CRLF
    return `${readme.slice(0, s + START_MARKER.length)}${eol}${block.split("\n").join(eol)}${eol}${readme.slice(e)}`;
}

/**
 * Build the updated README text. Throws (without writing anything) on any problem.
 * @param {{ readmePath?: string, resultsDir?: string, sources?: Record<string, string> }} [opts]
 * @returns {{ before: string, after: string }}
 */
export function buildReadme({readmePath = DEFAULT_README, resultsDir = RESULTS_DIR, sources = SOURCES} = {}) {
    if (!fs.existsSync(readmePath)) throw new Error(`README not found: ${readmePath}`);
    const before = fs.readFileSync(readmePath, "utf8");
    spliceBlock(before, ""); // marker check first, so a broken README fails before the sources are read
    const loaded = loadSources({resultsDir, sources});
    const after = spliceBlock(before, renderResultsBlock(loaded, {resultsDirName: path.basename(path.resolve(resultsDir)), names: sources}));
    return {before, after};
}

/** Write `text` to `file` through a temporary file and a rename, so readers never see half a file. */
function writeAtomic(file, text) {
    const tmp = path.join(path.dirname(file), `.${path.basename(file)}.${process.pid}.tmp`);
    try {
        fs.writeFileSync(tmp, text);
        fs.renameSync(tmp, file);
    } finally {
        if (fs.existsSync(tmp)) fs.rmSync(tmp);
    }
}

/** @param {string[]} argv */
export function parseArgs(argv) {
    const opts = {readmePath: DEFAULT_README, resultsDir: RESULTS_DIR, check: false};
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        const value = () => {
            const v = argv[++i];
            if (v === undefined || v.startsWith("--")) throw new Error(`${a} needs a value.`);
            return path.resolve(v);
        };
        if (a === "--readme") opts.readmePath = value();
        else if (a === "--results") opts.resultsDir = value();
        else if (a === "--check") opts.check = true;
        else throw new Error(`Unknown argument "${a}". Usage: npm run report:readme [-- --readme <path>] [--results <dir>] [--check]`);
    }
    return opts;
}

/**
 * @param {string[]} argv
 * @param {{ log?: (msg: string) => void, sources?: Record<string, string> }} [io]
 * @returns {number} exit code
 */
export function main(argv, {log = console.log, sources = SOURCES} = {}) {
    const opts = parseArgs(argv);
    const {before, after} = buildReadme({readmePath: opts.readmePath, resultsDir: opts.resultsDir, sources});
    const shown = path.relative(process.cwd(), opts.readmePath) || opts.readmePath;
    if (before === after) {
        log(`report:readme: ${shown} is up to date (no change).`);
        return 0;
    }
    if (opts.check) {
        log(`report:readme: ${shown} is out of date: run npm run report:readme.`);
        return 1;
    }
    writeAtomic(opts.readmePath, after);
    log(`report:readme: updated the results block in ${shown}.`);
    return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    try {
        process.exitCode = main(process.argv.slice(2));
    } catch (err) {
        console.error(`report:readme failed: ${err instanceof Error ? err.message : String(err)}`);
        process.exitCode = 1;
    }
}
