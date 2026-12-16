#!/usr/bin/env node
// Download and warm the cross-encoder reranker (PRD D11) into MODELS_DIR, then measure it (STEP2_PLAN A2.6).
//
//   npm run models:download                    # NETWORK if the model is missing (~280 MB from Hugging Face),
//                                              # then load, size on disk, memory and rerank latency
//   npm run models:download -- --dry-run       # no network, no model load: what would be downloaded, and where
//   npm run models:download -- --no-download   # never touch the network: fail if the files are missing
//   npm run models:download -- --runs 10 --passages 20 --paper 2005.11401v4 --json
//
// A re-run makes no network request: when every file the configured dtype needs is already in MODELS_DIR the
// model is loaded with `local_files_only`; if that load fails, the script stops and says to delete the folder
// (no silent re-download). When any file is missing, the library downloads only what is missing.
//
// Latency (A2.6): one warm-up rerank, then `--runs` timed reranks of the same `--passages` real paragraphs
// (150–1,500 chars, the chunk size range) from data/text/<paper>.txt, scored against one fixed question in
// a single batch. p50/p95 use linear interpolation (numpy's default, as in eval/run.js).
//
// Memory: process RSS and os.freemem() at start, after importing the library (onnxruntime-node included),
// after the model load and after the benchmark. The delta from "library imported" is the model's cost. On
// macOS os.freemem() counts only free pages, so it reads low on a busy machine: for system-wide free memory
// use `memory_pressure -Q` or vm_stat (free + inactive + speculative pages) around the run.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";
import {parseArgs} from "node:util";
import {MODELS_DIR, MAX_CHUNK_CHARS, MIN_CHUNK_CHARS, RERANKER_DTYPE, RERANKER_MODEL, TEXT_DIR} from "../src/config.js";
import {
    createReranker,
    missingModelFiles,
    modelDir,
    RERANK_SCORE_SCALE,
    sigmoid,
} from "../src/providers/rerank/index.js";

// Benchmark defaults, kept here rather than in config.js: they are CLI defaults of this script only and no
// pipeline or eval code reads them (reported to the coordinator in A2's report).
const DEFAULT_PAPER = "2005.11401v4"; // the RAG paper: long, plain-prose paragraphs
const BENCH_QUERY = "How does RAG combine parametric and non-parametric memory for language generation?";

// ---------------------------------------------------------------------------------------------------------
// Pure helpers (exported for tests)
// ---------------------------------------------------------------------------------------------------------

/**
 * Percentile by linear interpolation between closest ranks (numpy's default). null for no values.
 * @param {number[]} values
 * @param {number} p - 0..100
 * @returns {number | null}
 */
export function percentile(values, p) {
    const xs = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
    if (xs.length === 0) return null;
    const pos = (xs.length - 1) * (p / 100);
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo);
}

/**
 * @param {number[]} ms - Durations in milliseconds.
 * @returns {{runs: number, p50: number | null, p95: number | null, min: number | null, max: number | null}}
 */
export function summarizeLatencies(ms) {
    const round = (v) => (v === null ? null : Math.round(v * 10) / 10);
    return {
        runs: ms.length,
        p50: round(percentile(ms, 50)),
        p95: round(percentile(ms, 95)),
        min: round(ms.length ? Math.min(...ms) : null),
        max: round(ms.length ? Math.max(...ms) : null),
    };
}

/**
 * The first `n` paragraphs (one per line in data/text files) whose length is in the chunk size range.
 * @param {string} text
 * @param {number} n
 * @param {{min?: number, max?: number}} [range]
 * @returns {string[]}
 */
export function pickPassages(text, n, {min = MIN_CHUNK_CHARS, max = MAX_CHUNK_CHARS} = {}) {
    return text
        .split("\n")
        .map((line) => line.replace(/\s+/g, " ").trim())
        .filter((line) => line.length >= min && line.length <= max)
        .slice(0, n);
}

/**
 * Total size in bytes of every file under `dir` (0 if it does not exist).
 * @param {string} dir
 * @returns {number}
 */
export function dirSize(dir) {
    if (!fs.existsSync(dir)) return 0;
    let total = 0;
    for (const entry of fs.readdirSync(dir, {withFileTypes: true, recursive: true})) {
        if (entry.isFile()) total += fs.statSync(path.join(entry.parentPath, entry.name)).size;
    }
    return total;
}

/** @param {number} bytes */
export function formatBytes(bytes) {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function memorySnapshot() {
    return {rssBytes: process.memoryUsage().rss, freeBytes: os.freemem(), totalBytes: os.totalmem()};
}

// ---------------------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------------------

function parseCli(argv) {
    const {values} = parseArgs({
        args: argv,
        options: {
            "dry-run": {type: "boolean", default: false},
            "no-download": {type: "boolean", default: false},
            runs: {type: "string", default: "10"},
            passages: {type: "string", default: "20"},
            paper: {type: "string", default: DEFAULT_PAPER},
            json: {type: "boolean", default: false},
            help: {type: "boolean", short: "h", default: false},
        },
        strict: true,
    });
    if (values.help) return {...values, runs: 0, passages: 0};
    const runs = Number(values.runs);
    const passages = Number(values.passages);
    if (!Number.isInteger(runs) || runs < 1) throw new Error(`--runs must be a positive integer, got "${values.runs}".`);
    if (!Number.isInteger(passages) || passages < 1) {
        throw new Error(`--passages must be a positive integer, got "${values.passages}".`);
    }
    return {...values, runs, passages};
}

/** Prints one line per file when it starts and finishes downloading, plus 25% steps for large files. */
function progressPrinter(log) {
    const lastStep = new Map();
    return (/** @type {any} */ p) => {
        if (!p || !p.file) return;
        if (p.status === "initiate") log(`  fetching ${p.file}`);
        else if (p.status === "progress" && p.total > 5 * 1024 * 1024) {
            const step = Math.floor((p.progress ?? 0) / 25);
            if (step > (lastStep.get(p.file) ?? 0) && step < 4) {
                lastStep.set(p.file, step);
                log(`  ${p.file}: ${step * 25}% of ${formatBytes(p.total)}`);
            }
        } else if (p.status === "done") log(`  done ${p.file}`);
    };
}

async function main() {
    const args = parseCli(process.argv.slice(2));
    if (args.help) {
        const lines = fs.readFileSync(fileURLToPath(import.meta.url), "utf8").split("\n");
        console.log(lines.slice(1, lines.indexOf("", 1)).join("\n")); // the header comment
        return;
    }
    const log = args.json ? () => {} : (/** @type {string} */ s) => console.log(s);
    const dir = modelDir(MODELS_DIR, RERANKER_MODEL);
    const missing = missingModelFiles({model: RERANKER_MODEL, dtype: RERANKER_DTYPE, cacheDir: MODELS_DIR});
    const present = missing.length === 0;
    const textFile = path.join(TEXT_DIR, `${args.paper}.txt`);

    log(`Reranker: ${RERANKER_MODEL} (${RERANKER_DTYPE}), score scale: ${RERANK_SCORE_SCALE}`);
    log(`Model folder: ${path.relative(process.cwd(), dir) || dir} (${present ? "files present" : `missing: ${missing.join(", ")}`})`);

    if (args["dry-run"]) {
        log(present
            ? "Dry run: the model would be loaded from disk (no network)."
            : "Dry run: the model would be downloaded from Hugging Face (network, ~280 MB). Nothing done.");
        if (args.json) console.log(JSON.stringify({model: RERANKER_MODEL, dtype: RERANKER_DTYPE, dir, present, missing}));
        return;
    }
    if (!present && args["no-download"]) {
        throw new Error(`The model is not in ${dir} and --no-download was given.`);
    }
    if (!fs.existsSync(textFile)) {
        throw new Error(`${textFile} not found: run \`npm run ingest:stats\` (or pass --paper <id>).`);
    }
    const passages = pickPassages(fs.readFileSync(textFile, "utf8"), args.passages);
    if (passages.length < args.passages) {
        throw new Error(`Only ${passages.length} paragraphs of chunk size in ${textFile}; asked for ${args.passages}.`);
    }

    fs.mkdirSync(MODELS_DIR, {recursive: true});
    const memStart = memorySnapshot();
    await import("@huggingface/transformers"); // so the RSS delta below is the model, not the library
    const memBefore = memorySnapshot();
    const onProgress = args.json ? undefined : progressPrinter(log);

    // Files present: load from disk only (no request). Missing: download. A failed local load is not followed
    // by a download in the same process, because the library memoizes "file not found" results per process.
    const downloaded = !present;
    if (downloaded) log("Downloading (network)...");
    // The library also sends progress events for cache reads, so print them only when downloading.
    const reranker = createReranker({allowDownload: downloaded, onProgress: downloaded ? onProgress : undefined});
    const tLoad = performance.now();
    await reranker.warmup(); // when the files are present and this fails, the error says to delete the folder
    const loadMs = performance.now() - tLoad;
    const memLoaded = memorySnapshot();

    const tFirst = performance.now();
    await reranker.rerank(BENCH_QUERY, passages); // warm-up: first inference allocates ORT buffers
    const firstMs = performance.now() - tFirst;

    /** @type {number[]} */
    const times = [];
    /** @type {number[]} */
    let scores = [];
    for (let i = 0; i < args.runs; i += 1) {
        const t0 = performance.now();
        scores = await reranker.rerank(BENCH_QUERY, passages);
        times.push(performance.now() - t0);
    }
    const memAfter = memorySnapshot();
    const latency = summarizeLatencies(times);
    const sizeBytes = dirSize(dir);
    const order = scores.map((s, i) => ({i, s})).sort((a, b) => b.s - a.s);
    const charsAvg = Math.round(passages.reduce((a, p) => a + p.length, 0) / passages.length);

    const report = {
        model: RERANKER_MODEL,
        dtype: RERANKER_DTYPE,
        scoreScale: RERANK_SCORE_SCALE,
        dir,
        downloaded,
        sizeOnDiskBytes: sizeBytes,
        loadMs: Math.round(loadMs),
        firstRerankMs: Math.round(firstMs),
        latencyMs: latency,
        passages: {count: passages.length, avgChars: charsAvg, source: path.basename(textFile), query: BENCH_QUERY},
        scores: {
            max: order[0].s,
            min: order[order.length - 1].s,
            top3: order.slice(0, 3).map(({i, s}) => ({passage: i, logit: s, sigmoid: sigmoid(s)})),
        },
        memory: {start: memStart, libraryImported: memBefore, loaded: memLoaded, after: memAfter},
    };

    if (args.json) {
        console.log(JSON.stringify(report, null, 2));
        return;
    }
    const mb = (b) => formatBytes(b);
    log("");
    log(`${downloaded ? "Downloaded" : "Loaded from disk"}; size on disk ${mb(sizeBytes)};`
        + ` ${downloaded ? "download + load" : "load"} ${report.loadMs} ms`);
    log(`Memory  RSS ${mb(memStart.rssBytes)} at start → ${mb(memBefore.rssBytes)} with the library →`
        + ` ${mb(memLoaded.rssBytes)} after load → ${mb(memAfter.rssBytes)} after runs`
        + ` (model + inference buffers ≈ ${mb(memAfter.rssBytes - memBefore.rssBytes)})`);
    log(`        os.freemem ${mb(memBefore.freeBytes)} → ${mb(memLoaded.freeBytes)} → ${mb(memAfter.freeBytes)}`
        + ` of ${mb(memBefore.totalBytes)} (free pages only; see the header)`);
    log(`Rerank ${passages.length} passages (avg ${charsAvg} chars, ${report.passages.source}), one batch:`);
    log(`  first call ${report.firstRerankMs} ms; then ${latency.runs} runs: p50 ${latency.p50} ms, p95 ${latency.p95} ms,`
        + ` min ${latency.min} ms, max ${latency.max} ms`);
    log(`Scores (${RERANK_SCORE_SCALE}): max ${order[0].s.toFixed(3)}, min ${order[order.length - 1].s.toFixed(3)}`);
    for (const {i, s} of order.slice(0, 3)) {
        log(`  #${i} logit ${s.toFixed(3)} (sigmoid ${sigmoid(s).toFixed(3)}): ${passages[i].slice(0, 90)}…`);
    }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    main().catch((err) => {
        console.error(`models:download: ${err instanceof Error ? err.message : String(err)}`);
        process.exitCode = 1;
    });
}
