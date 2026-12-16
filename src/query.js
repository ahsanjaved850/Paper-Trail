#!/usr/bin/env node
// npm run ask -- "<question>" [--config R0|R1m|R2|R1q|R2n|R2-t|R3|R4] [--json]
// npm run ask -- --help
//
// Answers one question with pipeline.ask() and prints the answer, its citations (paper, section, page,
// arXiv link) and the timing trace; --json prints {answer, citations, refused, trace} as JSON instead.
// Needs Ollama running (checked first). Every config except R1m also needs the OpenAI key (one cached,
// ledgered query embedding; R4 embeds its rewrites too; R1q embeds nothing) and Qdrant: the dense collection
// for R0/R2, the hybrid collection for R1q and up. R3/R4 need the local reranker (`npm run models:download`),
// and R4 calls the answer model for its rewrites. Exit code 0 on an answer, a refusal or --help, 1 on any error.

import fs from "node:fs";
import {fileURLToPath} from "node:url";
import {RETRIEVAL_CONFIG} from "./config.js";
import {formatPages} from "./buildContext.js";
import {RETRIEVAL_CONFIGS, ask} from "./pipeline.js";

/** @typedef {import("./types.js").AnswerResult} AnswerResult */

const USAGE = `Usage: npm run ask -- "<question>" [--config ${Object.keys(RETRIEVAL_CONFIGS).join("|")}] [--json]`;

/**
 * The --help text: usage plus every config with what it does.
 * @returns {string}
 */
export function helpText() {
    const ids = Object.keys(RETRIEVAL_CONFIGS);
    const width = Math.max(...ids.map((id) => id.length));
    return [
        USAGE,
        "",
        `Configs (default ${RETRIEVAL_CONFIG}):`,
        ...ids.map((id) => `  ${id.padEnd(width)}  ${RETRIEVAL_CONFIGS[id].description}`),
        "",
        "Options:",
        "  --config <id>  retrieval config (above)",
        "  --json         print {answer, citations, refused, trace} as JSON",
        "  --help, -h     show this help",
    ].join("\n");
}

/**
 * What the trace's top scores are, per config.
 * @param {string} configId
 * @returns {string}
 */
export function scoreLabel(configId) {
    const def = Object.hasOwn(RETRIEVAL_CONFIGS, configId) ? RETRIEVAL_CONFIGS[configId] : undefined;
    if (!def) return "score";
    if (def.rerank) return "rerank logit";
    if (def.fusion === "rrf") return "RRF";
    if (def.fusion === "qdrant_rrf") return "RRF, Qdrant";
    if (def.retrievers.includes("dense")) return "cosine";
    if (def.retrievers.includes("sparse")) return "BM25, Qdrant sparse";
    return "BM25";
}

/**
 * @param {string[]} argv - process.argv.slice(2)
 * @returns {{ question: string, config: string, json: boolean }}
 * @throws {Error} With the usage line, for a missing question, an unknown config or an unknown flag.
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
    if (!Object.hasOwn(RETRIEVAL_CONFIGS, config)) {
        throw new Error(`Unknown config "${config}". Available: ${Object.keys(RETRIEVAL_CONFIGS).join(", ")}.\n${USAGE}`);
    }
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
    const r = /** @type {typeof trace.retrieval & { refused_by?: string | null }} */ (trace.retrieval);
    const scores = r.top_scores.map((s) => s.toFixed(4)).join(", ") || "-";
    // Rewrite and rerank times appear only for the configs that have those steps (R3, R4).
    const def = Object.hasOwn(RETRIEVAL_CONFIGS, trace.config) ? RETRIEVAL_CONFIGS[trace.config] : undefined;
    const extraMs = [
        def?.multiQuery || t.rewrite ? `rewrite ${t.rewrite ?? 0}` : "",
        def?.rerank || t.rerank ? `rerank ${t.rerank ?? 0}` : "",
    ].filter(Boolean).map((s) => `${s} · `).join("");
    lines.push(
        "",
        `Trace ${trace.traceId} (config ${trace.config}, hash ${trace.configHash}):`,
        `  ms:        embed ${t.embed} · retrieve ${t.retrieve} · ${extraMs}llm_prefill ${t.llm_prefill} · llm_gen ${t.llm_gen} · total ${t.total}`,
        `  tokens:    prompt ${trace.tokens.prompt} · output ${trace.tokens.output} · embed_query ${trace.tokens.embed_query}`,
        `  retrieval: candidates ${r.candidates} · final ${r.final} · llm_called ${r.llm_called} · refused ${r.refused}${r.refused && r.refused_by ? ` (${r.refused_by})` : ""} · invalid_citations ${r.invalid_citations}`,
        `  top scores (${scoreLabel(trace.config)}): ${scores}`,
        `  models:    chat ${trace.models.chat}${trace.models.embed ? ` · embed ${trace.models.embed}` : ""}${trace.models.rerank ? ` · rerank ${trace.models.rerank}` : ""}`,
    );
    return lines.join("\n");
}

/**
 * @param {string[]} argv
 * @param {{ askFn?: typeof ask, out?: (s: string) => void, err?: (s: string) => void }} [deps]
 * @returns {Promise<number>} Exit code.
 */
export async function run(argv, {askFn = ask, out = console.log, err = console.error} = {}) {
    if (argv.includes("--help") || argv.includes("-h")) {
        out(helpText());
        return 0;
    }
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
