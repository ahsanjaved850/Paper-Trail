// `npm run eval:spotcheck`: export a run's answers and judge scores as a CSV for the owner's human
// spot-check of the judge (PRD §14.4 J7; STEP2_PLAN A4). Offline: it reads results/<runId>/per_question.jsonl
// and the paper manifest, nothing else.
//
//   npm run eval:spotcheck -- --export --run <runId> [--run <runId2> | --run a,b] [--config R3] [--blind] [--force]
//
//   --run <id>     a run folder under results/. Repeat it, or give a comma list: the PRD's 40-item spot-check
//                  covers both splits, so it usually takes a dev run and a test run. Each run gets its own
//                  results/<runId>/spotcheck.csv.
//   --config <id>  export only this config (e.g. R3). Default: every config with answers in the run.
//   --blind        leave out the judge's columns, so the labels are given blind (J7). Join on
//                  run_id, config and id to compare with per_question.jsonl afterwards.
//   --force        overwrite an existing spotcheck.csv. Without it the export refuses, so labels already
//                  typed into the file are never lost.
//
// The CSV is committed, so it holds NO chunk text: per row the question, the answer, the cited papers,
// sections and pages, the deterministic checks, the judge's scores and claim / key-fact verdicts, and empty
// owner_* columns. The judge's free-text reasoning is left out (it can quote the context).
// What keeps chunk text out is that every field is copied by name, never as a whole object. As a safety net
// for future record shapes, each raw cell is also checked against any `text` / `searchText` field the records
// carry; run.js writes none today, so that check normally has nothing to compare. The answer itself is the
// model's text and can quote a phrase from a paper (as in per_question.jsonl, which is committed too).

import fs from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {RESULTS_DIR} from "../config.js";
import {loadManifest, paperId as paperIdOf} from "../ingest/manifest.js";

const USAGE = "Usage: npm run eval:spotcheck -- --export --run <runId> [--run <runId2> | --run a,b] [--config <id>] [--blind] [--force]";

/** File written into each run folder. */
export const SPOTCHECK_FILE = "spotcheck.csv";

/** Empty columns the owner fills in (y / n, y / partial / n, free text). */
export const OWNER_COLUMNS = Object.freeze(["owner_fully_faithful", "owner_correct", "owner_notes"]);

/** Columns that show the judge's output; --blind leaves them out. */
export const JUDGE_COLUMNS = Object.freeze([
    "judge_faithfulness_status",
    "judge_faithfulness",
    "judge_fully_faithful",
    "judge_claims_supported",
    "judge_claims_total",
    "judge_relevance",
    "judge_is_refusal",
    "judge_claims",
    "judge_correctness_status",
    "judge_correctness",
    "judge_facts_present",
    "judge_facts_partially",
    "judge_facts_absent",
    "judge_facts_contradicted",
    "judge_facts",
]);

/** Columns shown with or without --blind. */
export const BASE_COLUMNS = Object.freeze([
    "run_id",
    "split",
    "config",
    "config_hash",
    "id",
    "type",
    "difficulty",
    "answerable",
    "question",
    "generation_status",
    "answer",
    "refused",
    "llm_called",
    "citations",
    "invalid_citations",
    "citation_valid",
    "gold_cited",
    "gold_in_context",
]);

/**
 * The CSV columns, in order.
 * @param {{ blind?: boolean }} [opts]
 * @returns {string[]}
 */
export function spotcheckColumns({blind = false} = {}) {
    return [...BASE_COLUMNS, ...(blind ? [] : JUDGE_COLUMNS), ...OWNER_COLUMNS];
}

// ---------------------------------------------------------------------------------------------------------
// CSV
// ---------------------------------------------------------------------------------------------------------

/**
 * One CSV cell (RFC 4180). null and undefined are empty; booleans are "true" / "false"; numbers as is.
 * A text cell that starts with =, +, -, @, a tab or a carriage return gets a leading ' so a spreadsheet shows
 * it as text instead of running it as a formula (model answers are untrusted text).
 * @param {unknown} value
 * @returns {string}
 */
export function csvCell(value) {
    if (value === null || value === undefined) return "";
    if (typeof value === "number") return Number.isFinite(value) ? String(value) : "";
    if (typeof value === "boolean") return value ? "true" : "false";
    let s = String(value);
    if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/**
 * The whole CSV: a UTF-8 byte order mark (so Excel reads the text as UTF-8), a header row, CRLF line ends.
 * @param {string[]} columns
 * @param {Record<string, unknown>[]} rows
 * @returns {string}
 */
export function toCsv(columns, rows) {
    const lines = [columns.map(csvCell).join(","), ...rows.map((row) => columns.map((c) => csvCell(row[c])).join(","))];
    return `﻿${lines.join("\r\n")}\r\n`;
}

// ---------------------------------------------------------------------------------------------------------
// Rows
// ---------------------------------------------------------------------------------------------------------

/**
 * "[1] RAG (2005.11401v4) · 2 Methods · pp. 2-3", one citation per line. Paper names come from the manifest.
 * @param {any[] | null | undefined} citations
 * @param {Map<string, string>} paperNames - PaperId → short name.
 * @returns {string}
 */
export function formatCitations(citations, paperNames = new Map()) {
    if (!Array.isArray(citations) || citations.length === 0) return "";
    return citations.map((c) => {
        const name = paperNames.get(c.paperId);
        const paper = name ? `${name} (${c.paperId})` : String(c.paperId ?? "?");
        const pages = c.pageStart == null ? "p. ?" : c.pageEnd == null || c.pageEnd === c.pageStart ? `p. ${c.pageStart}` : `pp. ${c.pageStart}-${c.pageEnd}`;
        return `[${c.n ?? "?"}] ${paper} · ${c.section ?? "?"} · ${pages}`;
    }).join("\n");
}

/**
 * "verdict: text" per line, from the judge's claim or fact list.
 * @param {any[] | null | undefined} list
 * @param {"claim" | "fact"} key
 * @returns {string}
 */
function verdictLines(list, key) {
    if (!Array.isArray(list)) return "";
    return list.map((x) => `${x?.verdict ?? "?"}: ${x?.[key] ?? ""}`).join("\n");
}

/**
 * The judge status of one metric: "ok", "skipped (refusal)", "judge_error (reason)", "error" when the whole
 * judge record failed, or "" when the question was never judged.
 * @param {any} judge - per_question `judge` ({faithfulness, correctness}, {} after a failed record, or null).
 * @param {"faithfulness" | "correctness"} metric
 * @returns {string}
 */
function judgeStatus(judge, metric) {
    if (judge == null) return "";
    const m = judge[metric];
    if (m == null) return "error";
    return m.reason && m.status !== "ok" ? `${m.status} (${m.reason})` : String(m.status ?? "");
}

/**
 * One CSV row for one per_question record. Every value is picked by name; chunk text is never read.
 * @param {any} rec - One line of per_question.jsonl.
 * @param {string} runId
 * @param {Map<string, string>} [paperNames]
 * @returns {Record<string, unknown>}
 */
export function spotcheckRow(rec, runId, paperNames = new Map()) {
    const g = rec.generation;
    const checks = g?.checks ?? {};
    const f = rec.judge?.faithfulness;
    const c = rec.judge?.correctness;
    return {
        run_id: runId,
        split: rec.split,
        config: rec.config,
        config_hash: g?.configHash ?? rec.configHash,
        id: rec.id,
        type: rec.type,
        difficulty: rec.difficulty,
        answerable: rec.answerable,
        question: rec.question,
        generation_status: g ? g.status : "missing",
        answer: g?.answer ?? "",
        refused: g?.refused,
        llm_called: g?.llm_called,
        citations: formatCitations(g?.citations, paperNames),
        invalid_citations: g?.invalid_citations,
        citation_valid: checks.citationValid,
        gold_cited: checks.goldCited,
        gold_in_context: checks.goldInContext,

        judge_faithfulness_status: judgeStatus(rec.judge, "faithfulness"),
        judge_faithfulness: f?.faithfulness,
        judge_fully_faithful: f?.fullyFaithful,
        judge_claims_supported: f?.status === "ok" ? f.supported : null,
        judge_claims_total: f?.status === "ok" ? f.total : null,
        judge_relevance: f?.relevance,
        judge_is_refusal: f?.isRefusal,
        judge_claims: verdictLines(f?.judge?.claims, "claim"),
        judge_correctness_status: judgeStatus(rec.judge, "correctness"),
        judge_correctness: c?.correctness,
        judge_facts_present: c?.counts?.present,
        judge_facts_partially: c?.counts?.partially,
        judge_facts_absent: c?.counts?.absent,
        judge_facts_contradicted: c?.counts?.contradicted,
        judge_facts: verdictLines(c?.judge?.facts, "fact"),

        owner_fully_faithful: "",
        owner_correct: "",
        owner_notes: "",
    };
}

/**
 * Every chunk text a record carries (it normally carries none). Looks for string `text` fields in the
 * places chunks appear: the ranked list, the per-retriever lists, the LLM context and the citations.
 * @param {any} rec
 * @returns {string[]}
 */
export function chunkTextsIn(rec) {
    // Every per-retriever list (dense, bm25, sparse, fused, and any added later), not a fixed set of names.
    const retrieverLists = rec?.retrieval?.lists && typeof rec.retrieval.lists === "object" ? Object.values(rec.retrieval.lists) : [];
    const lists = [rec?.retrieval?.ranked, ...retrieverLists, rec?.generation?.context, rec?.generation?.citations];
    const texts = [];
    for (const list of lists) {
        if (!Array.isArray(list)) continue;
        for (const x of list) {
            for (const key of ["text", "searchText"]) {
                if (typeof x?.[key] === "string" && x[key].trim() !== "") texts.push(x[key]);
            }
        }
    }
    return texts;
}

/** Shortest chunk text the leak check compares; shorter strings could match ordinary words in an answer. */
const MIN_LEAK_CHARS = 40;

/**
 * Throw if any chunk text the records carry appears in a CSV cell. Checks the raw cell values, before CSV
 * escaping (doubled quotes) and the formula guard, so neither can hide a match.
 * @param {Record<string, unknown>[]} rows - Rows from spotcheckRow().
 * @param {any[]} records
 */
export function assertNoChunkText(rows, records) {
    const probes = records.flatMap((rec) => chunkTextsIn(rec).map((t) => ({t: t.trim(), where: `${rec.config}/${rec.id}`}))).filter((p) => p.t.length >= MIN_LEAK_CHARS);
    if (probes.length === 0) return;
    for (const row of rows) {
        for (const [column, value] of Object.entries(row)) {
            if (typeof value !== "string") continue;
            const hit = probes.find((p) => value.includes(p.t));
            if (hit) throw new Error(`Refusing to write: chunk text from ${hit.where} would end up in column ${column} of ${row.config}/${row.id}.`);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------------------------------------

/** @param {string} runId */
function assertRunId(runId) {
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(runId)) throw new Error(`Invalid run id "${runId}": letters, digits, ".", "_" and "-" only.`);
}

/**
 * Read a run's per_question.jsonl.
 * @param {string} file
 * @returns {any[]}
 */
function readPerQuestion(file) {
    if (!fs.existsSync(file)) throw new Error(`No ${path.basename(file)} in ${path.dirname(file)}: run the eval for this run first.`);
    return fs.readFileSync(file, "utf8").split("\n").filter((l) => l.trim() !== "").map((line, i) => {
        try {
            return JSON.parse(line);
        } catch (err) {
            throw new Error(`${file} line ${i + 1} is not valid JSON: ${err.message}`);
        }
    });
}

/**
 * PaperId → short name from the manifest (corpus and reserves). Empty if the manifest cannot be read:
 * citations then show the PaperId alone.
 * @param {() => any} [load]
 * @returns {Map<string, string>}
 */
export function paperNameMap(load = loadManifest) {
    try {
        return new Map(load().papers.map((p) => [paperIdOf(p), p.shortName]));
    } catch {
        return new Map();
    }
}

/**
 * Build one run's CSV (pure apart from reading the run folder).
 * @param {object} args
 * @param {string} args.runId
 * @param {string | null} [args.config] - Only this config; default every config with answers.
 * @param {boolean} [args.blind]
 * @param {string} [args.resultsDir]
 * @param {Map<string, string>} [args.paperNames]
 * @returns {{ file: string, csv: string, rows: number, configs: string[] }}
 */
export function buildSpotcheck({runId, config = null, blind = false, resultsDir = RESULTS_DIR, paperNames = new Map()}) {
    assertRunId(runId);
    const dir = path.join(resultsDir, runId);
    const records = readPerQuestion(path.join(dir, "per_question.jsonl"));
    const configsInRun = [...new Set(records.map((r) => r.config))];
    const answered = configsInRun.filter((cfg) => records.some((r) => r.config === cfg && r.generation));
    let configs;
    if (config) {
        if (!configsInRun.includes(config)) throw new Error(`Run ${runId} has no config "${config}". It has: ${configsInRun.join(", ") || "none"}.`);
        if (!answered.includes(config)) throw new Error(`Run ${runId} has no answers for ${config} (retrieval only): run its generate and judge phases first.`);
        configs = [config];
    } else {
        if (answered.length === 0) throw new Error(`Run ${runId} has no answers for any config (${configsInRun.join(", ") || "none"}): nothing to spot-check.`);
        configs = answered;
    }
    const picked = records.filter((r) => configs.includes(r.config)).sort((a, b) => configs.indexOf(a.config) - configs.indexOf(b.config) || String(a.id).localeCompare(String(b.id)));
    const columns = spotcheckColumns({blind});
    const rows = picked.map((r) => spotcheckRow(r, runId, paperNames));
    assertNoChunkText(rows.map((row) => Object.fromEntries(columns.map((c) => [c, row[c]]))), records);
    const csv = toCsv(columns, rows);
    return {file: path.join(dir, SPOTCHECK_FILE), csv, rows: picked.length, configs};
}

/**
 * @param {string[]} argv
 */
export function parseArgs(argv) {
    const opts = {export: false, runs: /** @type {string[]} */ ([]), config: /** @type {string | null} */ (null), blind: false, force: false, help: false};
    const value = (i) => {
        const v = argv[i];
        if (v === undefined || v.startsWith("--")) throw new Error(`${argv[i - 1]} needs a value. ${USAGE}`);
        return v;
    };
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        if (a === "--help" || a === "-h") opts.help = true;
        else if (a === "--export") opts.export = true;
        else if (a === "--run") opts.runs.push(...value(++i).split(",").map((s) => s.trim()).filter(Boolean));
        else if (a === "--config") opts.config = value(++i).trim();
        else if (a === "--blind") opts.blind = true;
        else if (a === "--force") opts.force = true;
        else throw new Error(`Unknown argument "${a}". ${USAGE}`);
    }
    if (opts.help) return opts;
    if (!opts.export) throw new Error(`Nothing to do: pass --export. ${USAGE}`);
    if (opts.runs.length === 0) throw new Error(`--export needs at least one --run <runId>. ${USAGE}`);
    opts.runs = [...new Set(opts.runs)];
    for (const runId of opts.runs) assertRunId(runId);
    return opts;
}

/**
 * CLI entry point. Every run is built and checked before any file is written, so one bad run writes nothing.
 * Returns the exit code.
 * @param {string[]} argv
 * @param {{ resultsDir?: string, paperNames?: Map<string, string>, log?: (line: string) => void }} [deps]
 */
export function main(argv, {resultsDir = RESULTS_DIR, paperNames, log = console.log} = {}) {
    const opts = parseArgs(argv);
    if (opts.help) {
        log(USAGE);
        return 0;
    }
    const names = paperNames ?? paperNameMap();
    const built = opts.runs.map((runId) => ({runId, ...buildSpotcheck({runId, config: opts.config, blind: opts.blind, resultsDir, paperNames: names})}));
    const existing = built.filter((b) => fs.existsSync(b.file));
    if (existing.length > 0 && !opts.force) {
        throw new Error(`Refusing to overwrite ${existing.map((b) => path.relative(resultsDir, b.file)).join(", ")} (it may hold your labels). Pass --force to replace it.`);
    }
    for (const b of built) {
        fs.writeFileSync(b.file, b.csv);
        log(`eval:spotcheck: ${b.rows} row(s) (${b.configs.join(", ")}${opts.blind ? ", blind" : ""}) → results/${b.runId}/${SPOTCHECK_FILE}`);
    }
    const total = built.reduce((n, b) => n + b.rows, 0);
    log(`eval:spotcheck: ${total} row(s) in ${built.length} file(s). Fill the owner_* columns. Fields are picked by name: no chunk text columns.`);
    return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    try {
        process.exitCode = main(process.argv.slice(2));
    } catch (err) {
        console.error(`eval:spotcheck failed: ${err instanceof Error ? err.message : String(err)}`);
        process.exitCode = 1;
    }
}
