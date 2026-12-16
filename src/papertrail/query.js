#!/usr/bin/env node
// npm run ask -- "<question>" [--config R0|R1m|R2] [--json]
//
// Answers one question with pipeline.ask() and prints the answer, its citations (paper, section, page,
// arXiv link) and the timing trace; --json prints {answer, citations, refused, trace} as JSON instead.
// Needs Ollama running (checked first), and for R0/R2 the OpenAI key (one cached, ledgered query
// embedding) and Qdrant. Exit code 0 on an answer or a refusal, 1 on any error.

import fs from "node:fs";
import {fileURLToPath} from "node:url";
import {RETRIEVAL_CONFIG} from "./config.js";
import {formatPages} from "./buildContext.js";
import {RETRIEVAL_CONFIGS, ask} from "./pipeline.js";

/** @typedef {import("./types.js").AnswerResult} AnswerResult */

const USAGE = `Usage: npm run ask -- "<question>" [--config ${Object.keys(RETRIEVAL_CONFIGS).join("|")}] [--json]`;

/**
 * @param {string[]} argv - process.argv.slice(2)
 * @returns {{ question: string, config: string, json: boolean }}
 * @throws {Error} With the usage line, for a missing question or an unknown flag.
 */
export function parseArgs(argv) {
    const words = [];
    let config = RETRIEVAL_CONFIG;
    let json = false;
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (arg === "--json") json = true;
        else if (arg === "--config") {
            config = argv[++i];
            if (!config || config.startsWith("--")) throw new Error(`--config needs a value.\n${USAGE}`);
        } else if (arg.startsWith("--config=")) config = arg.slice("--config=".length);
        else if (arg.startsWith("--")) throw new Error(`Unknown option "${arg}".\n${USAGE}`);
        else words.push(arg);
    }
    // An unquoted question arrives as several words: join them.
    const question = words.join(" ").trim();
    if (question === "") throw new Error(`No question given.\n${USAGE}`);
    return {question, config, json};
}

/**
 * The human-readable report.
 * @param {AnswerResult} result
 * @returns {string}
 */
export function formatResult(result) {
    const {answer, citations, refused, trace} = result;
    const lines = ["Answer:", answer, ""];
    if (citations.length > 0) {
        lines.push("Citations:");
        for (const c of citations) {
            const where = [c.section ? `§${c.section}` : "", formatPages(c.pageStart, c.pageEnd)].filter(Boolean).join(", ");
            lines.push(`  [${c.n}] ${c.title} (${c.paperId})${where ? `, ${where}` : ""}${c.absUrl ? ` ${c.absUrl}` : ""}`);
        }
    } else {
        lines.push(refused ? "Citations: none (refused)" : "Citations: none");
    }
    const t = trace.timings_ms;
    const r = trace.retrieval;
    const scores = r.top_scores.map((s) => s.toFixed(4)).join(", ") || "-";
    lines.push(
        "",
        `Trace ${trace.traceId} (config ${trace.config}, hash ${trace.configHash}):`,
        `  ms:        embed ${t.embed} · retrieve ${t.retrieve} · llm_prefill ${t.llm_prefill} · llm_gen ${t.llm_gen} · total ${t.total}`,
        `  tokens:    prompt ${trace.tokens.prompt} · output ${trace.tokens.output} · embed_query ${trace.tokens.embed_query}`,
        `  retrieval: candidates ${r.candidates} · final ${r.final} · llm_called ${r.llm_called} · refused ${r.refused} · invalid_citations ${r.invalid_citations}`,
        `  top scores (${trace.config === "R2" ? "RRF" : trace.config === "R0" ? "cosine" : "BM25"}): ${scores}`,
        `  models:    chat ${trace.models.chat}${trace.models.embed ? ` · embed ${trace.models.embed}` : ""}`,
    );
    return lines.join("\n");
}

/**
 * @param {string[]} argv
 * @param {{ askFn?: typeof ask, out?: (s: string) => void, err?: (s: string) => void }} [deps]
 * @returns {Promise<number>} Exit code.
 */
export async function run(argv, {askFn = ask, out = console.log, err = console.error} = {}) {
    let args;
    try {
        args = parseArgs(argv);
    } catch (e) {
        err(e.message);
        return 1;
    }
    try {
        const result = await askFn(args.question, args.config);
        if (args.json) {
            const {answer, citations, refused, trace} = result;
            out(JSON.stringify({answer, citations, refused, trace}, null, 2));
        } else {
            out(formatResult(result));
        }
        return 0;
    } catch (e) {
        // The message alone: for Ollama down it is exactly "Ollama not reachable at <host>".
        err(e instanceof Error ? e.message : String(e));
        return 1;
    }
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
    process.exitCode = await run(process.argv.slice(2));
}
