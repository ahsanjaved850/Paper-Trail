#!/usr/bin/env node
// npm run ingest:stats [-- --paper <id|shortName>] [--dump-chunks] [--first-page]
//
// Runs the paper ingest (loadPdf -> cleanPdfText -> chunkPaper -> preparePaperChunks) over every corpus
// paper in the manifest, offline (no network, no paid calls), and:
//   - writes data/text/<paperId>.txt: exactly CleanedPaper.fullText, the text every chunk offset and
//     golden-evidence quote refers to (eval:validate reads these files);
//   - writes data/text/_stats.json: per-paper stats and corpus totals (PRD §7.5 P9; not with --paper);
//   - prints per-paper stats, the corpus token total and the Step 1 ingest checks (A1.2).
// With --dump-chunks it also writes data/chunks/<paperId>.jsonl (one prepared chunk per line) for
// inspection. With --first-page it prints the start of each paper's first page, for the reading-order
// spot check. data/text/ and data/chunks/ are gitignored (licensing, PRD §7.4).
//
// Exit code: 0 when every paper was processed and every check passed; 1 otherwise.

import fs from "node:fs";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {CHUNKER, CHUNKS_DIR, EMBEDDING_MODEL, MAX_CHUNK_CHARS, MIN_CHUNK_CHARS, PDF_DIR, TEXT_DIR} from "../src/papertrail/config.js";
import {findPaper, loadManifest, loadPapers, paperId} from "../src/papertrail/ingest/manifest.js";
import {loadPaperChunks} from "../src/papertrail/prepareChunks.js";
import {createOpenAIEmbeddingProvider} from "../src/papertrail/providers/embedding/openai.js";

/** @typedef {import("../src/papertrail/types.js").Paper} Paper */
/** @typedef {import("../src/papertrail/types.js").PreparedChunk} PreparedChunk */

/** Step 1 ingest acceptance targets (STEP1_PLAN B1 check, PRD A1.2). */
export const INGEST_TARGETS = Object.freeze({
    papers: 20,
    minReferencesFound: 19,
    minChunks: 600,
    maxChunks: 1200,
    maxOutOfRangePct: 1,
    minWithSectionPct: 90,
});
/** Characters of page 1 shown by --first-page. */
const FIRST_PAGE_PREVIEW_CHARS = 700;

/**
 * Token counter and cost estimate exactly as the indexer's dry run computes them (A2's provider, with
 * no client or cache use: estimateCost and countTokens never call the API).
 * @returns {{ countTokens: (text: string) => number, estimateCost: (texts: string[]) => { tokens: number, usd: number } }}
 */
function tokenCounter() {
    const offline = /** @type {any} */ ({embeddings: {create: () => Promise.reject(new Error("ingest-stats never calls the API"))}});
    const noCache = /** @type {any} */ ({get: () => undefined, set: () => {}});
    return createOpenAIEmbeddingProvider({model: EMBEDDING_MODEL, client: offline, cache: noCache});
}

/**
 * @param {number[]} sorted - Ascending.
 * @param {number} q - 0..1
 * @returns {number}
 */
function quantile(sorted, q) {
    if (sorted.length === 0) return 0;
    return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
}

/**
 * Stats of one ingested paper.
 * @param {Paper} paper
 * @param {Awaited<ReturnType<typeof loadPaperChunks>>} ingested
 * @param {ReturnType<typeof tokenCounter>} counter
 */
export function paperStats(paper, {cleaned, chunks}, counter) {
    const lengths = chunks.map((c) => c.payload.text.length).sort((a, b) => a - b);
    const outOfRange = lengths.filter((n) => n < MIN_CHUNK_CHARS || n > MAX_CHUNK_CHARS).length;
    const embed = chunks.length > 0 ? counter.estimateCost(chunks.map((c) => c.searchText)) : {tokens: 0, usd: 0};
    return {
        paperId: paperId(paper),
        shortName: paper.shortName,
        pages: cleaned.pageStarts.length,
        chars: cleaned.fullText.length,
        tokens: counter.countTokens(cleaned.fullText),
        embedTokens: embed.tokens,
        references: cleaned.referencesFound ? "found" : "missing",
        appendix: cleaned.appendixFound,
        removedLines: cleaned.removed.lines,
        removed: cleaned.removed,
        headings: cleaned.headings.length,
        chunks: chunks.length,
        chunkChars: {min: lengths[0] ?? 0, p50: quantile(lengths, 0.5), max: lengths[lengths.length - 1] ?? 0},
        outOfRange,
        withSection: chunks.filter((c) => c.payload.section !== "").length,
    };
}

/**
 * Corpus totals and the A1.2 checks.
 * @param {ReturnType<typeof paperStats>[]} papers
 * @param {number[]} allLengths - Every chunk's text length.
 * @param {number} embedUsd
 */
export function corpusStats(papers, allLengths, embedUsd) {
    const sum = (key) => papers.reduce((s, p) => s + p[key], 0);
    const sorted = [...allLengths].sort((a, b) => a - b);
    const chunks = sum("chunks");
    const outOfRange = sum("outOfRange");
    const corpus = {
        papers: papers.length,
        pages: sum("pages"),
        chars: sum("chars"),
        tokens: sum("tokens"),
        embedTokens: sum("embedTokens"),
        embedUsd,
        referencesFound: papers.filter((p) => p.references === "found").length,
        chunks,
        chunkChars: {min: sorted[0] ?? 0, p50: quantile(sorted, 0.5), max: sorted[sorted.length - 1] ?? 0},
        outOfRange,
        outOfRangePct: chunks ? (100 * outOfRange) / chunks : 0,
        withSectionPct: chunks ? (100 * sum("withSection")) / chunks : 0,
    };
    const t = INGEST_TARGETS;
    const checks = [
        {name: `${t.papers} papers`, value: corpus.papers, pass: corpus.papers === t.papers},
        {name: `references: found for >= ${t.minReferencesFound}`, value: corpus.referencesFound, pass: corpus.referencesFound >= t.minReferencesFound},
        {name: `${t.minChunks}-${t.maxChunks} chunks`, value: corpus.chunks, pass: corpus.chunks >= t.minChunks && corpus.chunks <= t.maxChunks},
        {name: `<= ${t.maxOutOfRangePct}% chunks outside ${MIN_CHUNK_CHARS}-${MAX_CHUNK_CHARS} chars`, value: `${corpus.outOfRangePct.toFixed(2)}% (${outOfRange})`, pass: corpus.outOfRangePct <= t.maxOutOfRangePct},
        {name: `>= ${t.minWithSectionPct}% chunks with a section`, value: `${corpus.withSectionPct.toFixed(1)}%`, pass: corpus.withSectionPct >= t.minWithSectionPct},
    ];
    return {corpus, checks};
}

/**
 * @param {string[]} argv
 * @returns {{ paper?: string, dumpChunks: boolean, firstPage: boolean }}
 */
export function parseArgs(argv) {
    const opts = {paper: undefined, dumpChunks: false, firstPage: false};
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (arg === "--dump-chunks") opts.dumpChunks = true;
        else if (arg === "--first-page") opts.firstPage = true;
        else if (arg === "--paper") {
            opts.paper = argv[++i];
            if (!opts.paper) throw new Error("--paper needs a value (PaperId, arXiv id or short name).");
        } else throw new Error(`Unknown argument "${arg}". Usage: npm run ingest:stats [-- --paper <id> --dump-chunks --first-page]`);
    }
    return opts;
}

/**
 * @param {string} file
 * @param {string} content
 */
function writeFile(file, content) {
    fs.mkdirSync(path.dirname(file), {recursive: true});
    fs.writeFileSync(file, content, "utf8");
}

/** Output names this script writes per paper (arXiv id + version); only these are ever deleted. */
const PAPER_OUTPUT = /^\d{4}\.\d{4,5}v\d+\.(?:txt|jsonl)$/;

/**
 * Delete per-paper outputs in dir that the current run did not produce, so a failed or removed paper
 * cannot leave stale text behind for eval:validate or the chunk dumps.
 * @param {string} dir
 * @param {string} ext ".txt" or ".jsonl"
 * @param {Set<string>} keep paperIds written by this run
 * @returns {string[]} the file names removed
 */
export function removeStaleOutputs(dir, ext, keep) {
    if (!fs.existsSync(dir)) return [];
    const removed = [];
    for (const name of fs.readdirSync(dir)) {
        if (!PAPER_OUTPUT.test(name) || !name.endsWith(ext)) continue;
        if (keep.has(name.slice(0, -ext.length))) continue;
        fs.rmSync(path.join(dir, name), {force: true});
        removed.push(name);
    }
    return removed;
}

/**
 * @param {string[]} argv
 * @param {{ pdfDir?: string, textDir?: string, chunksDir?: string, papers?: Paper[], log?: (line: string) => void }} [deps]
 * @returns {Promise<number>} Exit code.
 */
export async function run(argv, {pdfDir = PDF_DIR, textDir = TEXT_DIR, chunksDir = CHUNKS_DIR, papers, log = console.log} = {}) {
    const opts = parseArgs(argv);
    let selected = papers ?? loadPapers();
    if (opts.paper) {
        const found = findPaper(loadManifest(), opts.paper);
        if (!found) throw new Error(`No paper "${opts.paper}" in the manifest.`);
        selected = [found];
    }

    const counter = tokenCounter();
    const stats = [];
    const allLengths = [];
    const allSearchTexts = [];
    const failures = [];
    for (const paper of selected) {
        const id = paperId(paper);
        try {
            const ingested = await loadPaperChunks(paper, {pdfDir});
            writeFile(path.join(textDir, `${id}.txt`), ingested.cleaned.fullText);
            if (opts.dumpChunks) {
                writeFile(path.join(chunksDir, `${id}.jsonl`), ingested.chunks.map((c) => JSON.stringify(c)).join("\n") + "\n");
            }
            const s = paperStats(paper, ingested, counter);
            stats.push(s);
            for (const c of ingested.chunks) {
                allLengths.push(c.payload.text.length);
                allSearchTexts.push(c.searchText);
            }
            if (opts.firstPage) {
                const {fullText, pageStarts} = ingested.cleaned;
                const page1 = fullText.slice(0, pageStarts[1] ?? fullText.length);
                log(`\n--- ${paper.shortName} (${id}) page 1 ---\n${page1.slice(0, FIRST_PAGE_PREVIEW_CHARS)}${page1.length > FIRST_PAGE_PREVIEW_CHARS ? " ..." : ""}`);
            }
        } catch (err) {
            failures.push({paperId: id, error: err.message});
            // Never leave an earlier run's output for a paper that failed this time.
            fs.rmSync(path.join(textDir, `${id}.txt`), {force: true});
            fs.rmSync(path.join(chunksDir, `${id}.jsonl`), {force: true});
        }
    }

    const embedUsd = allSearchTexts.length > 0 ? counter.estimateCost(allSearchTexts).usd : 0;
    const {corpus, checks} = corpusStats(stats, allLengths, embedUsd);
    // Checks and _stats.json describe the whole corpus, so a --paper run leaves _stats.json alone.
    const corpusRun = !opts.paper;
    const stale = [];
    if (corpusRun) {
        const written = new Set(stats.map((s) => s.paperId));
        stale.push(...removeStaleOutputs(textDir, ".txt", written));
        if (opts.dumpChunks) stale.push(...removeStaleOutputs(chunksDir, ".jsonl", written));
        writeFile(path.join(textDir, "_stats.json"), JSON.stringify({
            generatedAt: new Date().toISOString(),
            chunker: CHUNKER,
            minChunkChars: MIN_CHUNK_CHARS,
            maxChunkChars: MAX_CHUNK_CHARS,
            embeddingModel: EMBEDDING_MODEL,
            corpus,
            checks,
            papers: stats,
            failures,
        }, null, 2) + "\n");
    }

    // Report.
    const pad = (v, n) => String(v).padStart(n);
    log(`\nIngest stats (chunker ${CHUNKER}, chunks ${MIN_CHUNK_CHARS}-${MAX_CHUNK_CHARS} chars)\n`);
    log(`${"paper".padEnd(20)}${pad("pages", 6)}${pad("tokens", 8)}${pad("chunks", 7)}${pad("min", 6)}${pad("p50", 6)}${pad("max", 6)}${pad("out", 5)}${pad("sect%", 7)}${pad("removed", 9)}  references`);
    for (const s of stats) {
        const sect = s.chunks ? ((100 * s.withSection) / s.chunks).toFixed(0) : "-";
        log(`${s.shortName.padEnd(20)}${pad(s.pages, 6)}${pad(s.tokens, 8)}${pad(s.chunks, 7)}${pad(s.chunkChars.min, 6)}${pad(s.chunkChars.p50, 6)}${pad(s.chunkChars.max, 6)}${pad(s.outOfRange, 5)}${pad(sect, 7)}${pad(s.removedLines, 9)}  ${s.references}`);
    }
    for (const f of failures) log(`${f.paperId.padEnd(20)} FAILED: ${f.error}`);
    log(`\nCorpus: ${corpus.papers} papers, ${corpus.pages} pages, ${corpus.chars.toLocaleString("en-US")} chars, ` +
        `${corpus.tokens.toLocaleString("en-US")} tokens of cleaned text (P9 corpus total).`);
    log(`Embedding input (searchText of ${corpus.chunks} chunks): ${corpus.embedTokens.toLocaleString("en-US")} tokens ≈ $${embedUsd.toFixed(4)} with ${EMBEDDING_MODEL} ` +
        `(estimate only, no API call; the A1.3 reference for the indexing dry-run).`);
    log(`Chunk length: min ${corpus.chunkChars.min}, p50 ${corpus.chunkChars.p50}, max ${corpus.chunkChars.max}; ${corpus.outOfRange} outside ${MIN_CHUNK_CHARS}-${MAX_CHUNK_CHARS}.`);
    log(`Wrote ${stats.length} text file(s) to ${textDir}${corpusRun ? ", and _stats.json" : ""}.`);
    if (stale.length) log(`Removed ${stale.length} stale output(s): ${stale.join(", ")}.`);

    if (corpusRun) {
        log("\nChecks (A1.2):");
        for (const c of checks) log(`  ${c.pass ? "PASS" : "FAIL"}  ${c.name}: ${c.value}`);
    }
    const ok = failures.length === 0 && (!corpusRun || checks.every((c) => c.pass));
    return ok ? 0 : 1;
}

/** True when run as a script (not imported by tests). */
function isMainModule() {
    if (!process.argv[1]) return false;
    try {
        return fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url));
    } catch {
        return false;
    }
}
if (isMainModule()) {
    run(process.argv.slice(2)).then((code) => {
        process.exitCode = code;
    }, (err) => {
        console.error(`ingest-stats: ${err?.message ?? err}`);
        process.exitCode = 1;
    });
}
