// Check that every result-like number in README.md comes from a committed results file (STEP4_PLAN A1, A4.2).
// `npm run check:numbers [-- --readme <path>] [--results <dir>] [--source <file>]... [--verbose]`
//
// 1. The results block (between the report:readme markers) must be exactly what `npm run report:readme` would
//    generate now: a stale or hand-edited block fails, which covers its every cell, including unit-less ones.
// 2. Every result-like number in the README outside fenced code blocks, HTML comments and link destinations must
//    trace to a source file (by default the three files report:readme reads; add more with --source):
//      CI pairs        [-0.066, 0.212]    both bounds from one delta object (`lo`, `hi`), with their signs
//      W / T / L       5 better / 15 tied / 4 worse   wins / ties / losses of one delta object (also "wins/ties/losses")
//      dollars         $0.006108          a value under a key containing "usd"
//      percentages     87.5%  95%         a value × 100 (1 decimal, as report.js prints it, unless exact);
//                      16.7 points        also "percent", "pct", and "points"/"pp" for decimals
//      latencies       2224 ms  13.1 s    a value under a "*_ms" key (÷ 1000 for s) or a "*_s" key
//      decimals        0.601  .601  1.35x  0.9999  2 or more decimals, optionally signed
//    Outside the block only headline values count (per-type cells, memory samples, model options and the like
//    are left out), a decimal must be written with report.js's 3 decimals unless the value has fewer (0.30, -1.45),
//    a "+" number must be a delta, and an unsigned number may stand for a negative delta's magnitude only.
//    A short commented allow-list holds non-result numbers; a number inside a verbatim quote of a question or
//    answer from those runs' per_question.jsonl (a "> " blockquote or a "…" span; the whole quoted segment must
//    match) is accepted too. Plain integers (20 papers, k = 60, port 3000) are not results and are not checked;
//    write two-part versions with a "v" (v1.20) so they are not read as results.
// Prints each unmatched number with its README line; exit 1 if any (or if the block is stale).

import fs from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {EMBED_PRICE_PER_1M_USD, RESULTS_DIR} from "../src/config.js";
import {DEFAULT_README, END_MARKER, SOURCES, START_MARKER, buildReadme} from "./readme-report.js";

/**
 * Non-result numbers the README may print. Keep this short, give each a reason, and take the value from
 * config.js whenever it lives there. A measured result never belongs here: it goes in a results file.
 * @type {ReadonlyArray<{ token: string, reason: string }>}
 */
export const ALLOW = Object.freeze([
    // Embedding prices per 1M tokens: OpenAI's price list (config.js), not something PaperTrail measured.
    ...Object.entries(EMBED_PRICE_PER_1M_USD).map(([model, usd]) => ({token: `$${usd}`, reason: `${model} price per 1M tokens (config.js EMBED_PRICE_PER_1M_USD)`})),
]);

/** Run folders' per_question.jsonl files whose questions and answers the README may quote verbatim. */
const QUOTE_FILE = "per_question.jsonl";
/** A quoted segment must be at least this long to count as a quote. */
export const QUOTE_MIN_CHARS = 12;
/** Subtrees that are not headline results: numbers outside the block may not trace to them. */
const NON_HEADLINE_KEYS = new Set(["byType", "memory", "hardware", "golden", "llmOptions", "options", "embed", "cache", "by_reason", "counts"]);

// ---------------------------------------------------------------------------------------------------------
// Values from the results files
// ---------------------------------------------------------------------------------------------------------

/**
 * @typedef {{ path: string, value: number, headline: boolean, delta: boolean }} Leaf
 * @typedef {{ path: string, lo: number, hi: number }} Pair
 * @typedef {{ path: string, wins: number, ties: number, losses: number }} Triple
 * @typedef {{ leaves: Leaf[], pairs: Pair[], triples: Triple[], quotes: string[] }} Universe
 */

/** Every finite number with its path; delta objects (lo/hi, wins/ties/losses) also as pairs and triples. */
function collect(obj, where, headline, out) {
    if (Array.isArray(obj)) {
        obj.forEach((v, i) => collect(v, `${where}[${i}]`, headline, out));
    } else if (obj && typeof obj === "object") {
        if (Number.isFinite(obj.lo) && Number.isFinite(obj.hi)) out.pairs.push({path: where, lo: obj.lo, hi: obj.hi});
        if ([obj.wins, obj.ties, obj.losses].every(Number.isInteger)) out.triples.push({path: where, wins: obj.wins, ties: obj.ties, losses: obj.losses});
        for (const [k, v] of Object.entries(obj)) collect(v, `${where}.${k}`, headline && !NON_HEADLINE_KEYS.has(k), out);
    } else if (typeof obj === "number" && Number.isFinite(obj)) {
        out.leaves.push({path: where, value: obj, headline, delta: /\.deltas\.[^.]+\.(mean|lo|hi)$/.test(where)});
    }
}

/** Same normalisation for README lines and quoted text: a typographic minus becomes "-". */
function normalise(text) {
    return text.replace(/−/g, "-");
}

/** Lower is preferred when a written number matches several values, so --verbose names the telling one. */
function rankOf(p) {
    if (/\.deltas\.[^.]+\.(mean|lo|hi)$/.test(p)) return 0;
    if (/\.(overall|judge|generation)\.|spend_total_usd/.test(p)) return 1;
    if (/\.byType\./.test(p)) return 3;
    if (/\.config\./.test(p)) return 4;
    return 2;
}

/**
 * Build the set of acceptable values from the source files. Throws when a file is missing or not JSON.
 * @param {{ resultsDir?: string, sources?: Record<string, string>, extra?: string[] }} [opts]
 * @returns {Universe & { files: string[] }}
 */
export function loadUniverse({resultsDir = RESULTS_DIR, sources = SOURCES, extra = []} = {}) {
    const files = [...Object.values(sources), ...extra].map((f) => path.resolve(resultsDir, f));
    const out = {leaves: /** @type {Leaf[]} */ ([]), pairs: /** @type {Pair[]} */ ([]), triples: /** @type {Triple[]} */ ([])};
    const quotes = [];
    const quoteDirs = new Set();
    for (const file of files) {
        if (!fs.existsSync(file)) throw new Error(`Results file missing: ${file}`);
        let json;
        try {
            json = JSON.parse(fs.readFileSync(file, "utf8"));
        } catch (err) {
            throw new Error(`Results file is not valid JSON: ${file}: ${err instanceof Error ? err.message : String(err)}`);
        }
        const label = path.relative(resultsDir, file).split(path.sep).join("/");
        collect(json, label, true, out);
        // One question's weight in a rate (1 / n): the README says "one question ≈ 0.042". Derived, not typed.
        for (const k of ["n_ret", "n_gen"]) if (Number.isInteger(json[k]) && json[k] > 0) out.leaves.push({path: `${label} (1 / ${k})`, value: 1 / json[k], headline: true, delta: false});
        if (path.basename(file) === "summary.json") quoteDirs.add(path.dirname(file));
    }
    for (const dir of [...quoteDirs].sort()) {
        const file = path.join(dir, QUOTE_FILE);
        if (!fs.existsSync(file)) throw new Error(`Results file missing (verbatim questions and answers): ${file}`);
        for (const line of fs.readFileSync(file, "utf8").split("\n")) {
            if (!line.trim()) continue;
            const q = JSON.parse(line);
            if (typeof q.question === "string") quotes.push(normalise(q.question));
            if (typeof q.generation?.answer === "string") quotes.push(normalise(q.generation.answer));
        }
    }
    const byRank = (a, b) => rankOf(a.path) - rankOf(b.path);
    const stable = (arr) => arr.map((x, i) => ({x, i})).sort((a, b) => byRank(a.x, b.x) || a.i - b.i).map(({x}) => x);
    return {leaves: stable(out.leaves), pairs: stable(out.pairs), triples: stable(out.triples), quotes, files};
}

// ---------------------------------------------------------------------------------------------------------
// What GitHub renders as prose
// ---------------------------------------------------------------------------------------------------------

/** Column ranges [start, end) of inline code spans on one line (CommonMark: a run of n backticks closes with n). */
function codeSpans(line) {
    const spans = [];
    const re = /`+/g;
    let m;
    while ((m = re.exec(line)) !== null) {
        const ticks = m[0];
        const close = new RegExp(`(?<!\`)${ticks}(?!\`)`, "g");
        close.lastIndex = m.index + ticks.length;
        const c = close.exec(line);
        if (!c) continue; // an unmatched run is literal text
        spans.push([m.index, c.index + ticks.length]);
        re.lastIndex = c.index + ticks.length;
    }
    return spans;
}

/** Replace a span with spaces, keeping columns. */
function blank(s, start, end) {
    return s.slice(0, start) + " ".repeat(Math.max(0, end - start)) + s.slice(end);
}

/**
 * The README lines as GitHub shows them as prose: fenced code blocks and HTML comments become blank, and so
 * do link destinations, bare URLs, src/href attributes and arXiv ids. Columns and line numbers are kept
 * (index 0 = line 1). Throws on a code fence or an HTML comment that never closes: everything after it would
 * otherwise go unchecked.
 * @param {string} readme
 * @returns {string[]}
 */
export function scannableLines(readme) {
    const out = [];
    let fence = null; // {char, len, line} while inside a fenced block
    let comment = 0; // line where the open HTML comment started, 0 when none
    readme.split(/\r?\n/).forEach((raw, i) => {
        if (fence !== null) {
            if (new RegExp(`^\\s*\\${fence.char}{${fence.len},}\\s*$`).test(raw)) fence = null;
            out.push("");
            return;
        }
        // A fence may be indented (inside a list item). A backtick fence's info string has no backtick, so
        // "```npm run x``` …" is inline code, not a fence.
        const opener = comment ? null : /^\s*(?:(`{3,})(?!.*`)|(~{3,}))/.exec(raw);
        if (opener) {
            const run = opener[1] ?? opener[2];
            fence = {char: run[0], len: run.length, line: i + 1};
            out.push("");
            return;
        }
        let line = normalise(raw);
        // HTML comments, possibly spanning lines; "<!--" inside inline code is literal text.
        const spans = comment ? [] : codeSpans(line);
        const inCode = (col) => spans.some(([a, b]) => col >= a && col < b);
        let col = 0;
        while (col < line.length) {
            if (comment) {
                const end = line.indexOf("-->", col);
                const stop = end === -1 ? line.length : end + 3;
                line = blank(line, col, stop);
                col = stop;
                if (end !== -1) comment = 0;
            } else {
                let start = line.indexOf("<!--", col);
                while (start !== -1 && inCode(start)) start = line.indexOf("<!--", start + 4);
                if (start === -1) break;
                comment = i + 1;
                col = start;
            }
        }
        const masks = [
            /(?<=\])\((?:<[^>\n]*>|[^\s()<>]+)(?:\s+(?:"[^"]*"|'[^']*'))?\)/g, // inline link/image destination, keeping "]"
            /<https?:\/\/[^>\s]*>/g, // autolink
            /https?:\/\/[^\s)>\]"'`]+/g, // bare URL
            /\b(?:src|href)\s*=\s*"[^"]*"/g, // HTML attributes
            /(?<![\w.])\d{4}\.\d{4,5}(?:v\d+)?(?![\w.])/g, // arXiv id (2212.10496v1)
        ];
        for (const re of masks) line = line.replace(re, (m) => " ".repeat(m.length));
        out.push(line);
    });
    if (fence !== null) throw new Error(`README line ${fence.line}: code fence never closes, so the rest of the file would go unchecked.`);
    if (comment) throw new Error(`README line ${comment}: HTML comment never closes, so the rest of the file would go unchecked.`);
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// Extraction
// ---------------------------------------------------------------------------------------------------------

/**
 * @typedef {"ci" | "wtl" | "usd" | "pct" | "ms" | "s" | "decimal"} Kind
 * @typedef {{ line: number, col: number, kind: Kind, text: string, parts: string[] }} Token
 */

const NUM = String.raw`[+-]?(?:\d+(?:\.\d+)?|\.\d+)`;
const UNUM = String.raw`\d[\d,]*(?:\.\d+)?`;
// Order matters: each pattern's matches are blanked before the next runs, so a CI bound is not also counted as
// a bare decimal and "13.1 s" is a latency, not a decimal.
const PATTERNS = /** @type {Array<[Kind, RegExp]>} */ ([
    ["ci", new RegExp(String.raw`\[\s*(${NUM})\s*,\s*(${NUM})\s*\]`, "g")],
    // W / T / L only in its words form, so config lists such as "20 / 20 / 20 / 5" are not mistaken for one.
    ["wtl", /(?<![\w.])(\d+)\s*(?:better|wins?)\s*\/\s*(\d+)\s*(?:tied|ties)\s*\/\s*(\d+)\s*(?:worse|losses)(?!\w)/g],
    ["usd", new RegExp(String.raw`\$\s?(${UNUM})`, "g")],
    ["pct", new RegExp(String.raw`(?<![\w.])(${NUM})\s?(?:%|percent\b|pct\b)`, "g")],
    ["pct", /(?<![\w.])([+-]?(?:\d+\.\d+|\.\d+))\s?(?:percentage points|points|pp)\b/g],
    ["ms", new RegExp(String.raw`(?<![\w.])(${UNUM})\s?(?:ms|msec|milliseconds?)(?!\w)`, "g")],
    ["s", new RegExp(String.raw`(?<![\w.])(${UNUM})\s?(?:s|secs?|seconds?)(?!\w)`, "g")],
    // 2+ decimals, not part of a version (1.20.3), a time (11.124Z) or a word; "1.35x" counts.
    ["decimal", /(?<![\w.])([+-]?(?:\d+\.\d{2,}|\.\d{2,}))(?!\.?\d|[A-Za-wyz_%]|x\w)/g],
]);

/**
 * Every result-like number in the README, in reading order.
 * @param {string} readme
 * @returns {Token[]}
 */
export function extractNumbers(readme) {
    /** @type {Token[]} */
    const tokens = [];
    scannableLines(readme).forEach((original, i) => {
        let line = original;
        for (const [kind, re] of PATTERNS) {
            const found = [...line.matchAll(re)];
            for (const m of found) {
                const parts = m.slice(1).filter((x) => x !== undefined).map((x) => x.replace(/,/g, "").replace(/^([+-]?)\./, "$10."));
                tokens.push({line: i + 1, col: m.index + 1, kind, text: m[0].trim(), parts});
            }
            for (const m of found) line = blank(line, m.index, m.index + m[0].length);
        }
    });
    return tokens.sort((a, b) => a.line - b.line || a.col - b.col);
}

// ---------------------------------------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------------------------------------

/** Decimals written in a number ("0.601" → 3, "95" → 0). */
function decimalsOf(s) {
    const dot = s.indexOf(".");
    return dot === -1 ? 0 : s.length - dot - 1;
}

/** `v` with `d` decimals, "-0.000" folded into "0.000". */
function fixed(v, d) {
    const s = v.toFixed(d);
    return /^-0(\.0*)?$/.test(s) ? s.slice(1) : s;
}

/** Is `v` exactly a number with at most `d` decimals (0.3 for "0.30", 0.95 for "95%")? */
function exactAt(v, d) {
    return Math.abs(v - Number(v.toFixed(d))) < 1e-9;
}

/**
 * Does a written number equal `v` at its own precision? A written sign must match ("-0.000" also matches a
 * value that rounds to zero from below); an unsigned number also matches a negative value's magnitude.
 * @param {string} written @param {number} v
 */
export function sameNumber(written, v) {
    const sign = written[0] === "+" || written[0] === "-" ? written[0] : "";
    const digits = sign ? written.slice(1) : written;
    const s = fixed(v, decimalsOf(digits));
    if (sign === "-") return s === `-${digits}` || (v <= 0 && /^0(\.0*)?$/.test(digits) && s === digits);
    if (sign === "+") return s === digits;
    return s === digits || s === `-${digits}`;
}

const lastKey = (p) => p.replace(/\[\d+\]$/, "").split(".").pop() ?? "";
const isMs = (p) => p.split(".").some((k) => /_ms$/.test(k.replace(/\[\d+\]$/, "")));
const isSec = (p) => /_s$/.test(lastKey(p));

/**
 * A written rate or decimal against a leaf, after scaling (× 100 for percentages). `canon` is the precision
 * report.js prints; outside the block a number must use it unless the value has no more decimals than written.
 * @param {string} w @param {Leaf} x @param {number} scale @param {number} canon @param {boolean} strict
 */
function rateMatches(w, x, scale, canon, strict) {
    if (isMs(x.path)) return false; // a latency is matched only with its unit
    if (strict && !x.headline) return false;
    const v = x.value * scale;
    if (!sameNumber(w, v)) return false;
    if (!strict) return true;
    const digits = w.replace(/^[+-]/, "");
    if (decimalsOf(digits) < canon && !exactAt(v, decimalsOf(digits))) return false;
    if (w[0] === "+" && !x.delta) return false; // "+" marks a delta
    if (w[0] !== "-" && w[0] !== "+" && v < 0 && !x.delta) return false; // a bare magnitude only for a delta
    return true;
}

/**
 * Where a token's value comes from, or null. `strict` applies outside the generated block.
 * @param {Token} t @param {Universe} u @param {boolean} [strict]
 * @returns {string | null}
 */
export function findSource(t, u, strict = true) {
    const [a, b, c] = t.parts;
    const leaves = u.leaves;
    switch (t.kind) {
        case "ci": {
            const ok = (w, v) => sameNumber(w, v) && (w[0] === "-" || w[0] === "+" || fixed(v, decimalsOf(w)) === w);
            const p = u.pairs.find((x) => ok(a, x.lo) && ok(b, x.hi));
            return p ? `${p.path}.lo/hi` : null;
        }
        case "wtl": {
            const x = u.triples.find((y) => String(y.wins) === a && String(y.ties) === b && String(y.losses) === c);
            return x ? `${x.path}.wins/ties/losses` : null;
        }
        case "usd":
            return leaves.find((x) => /usd/i.test(x.path) && x.value >= 0 && fixed(x.value, decimalsOf(a)) === a)?.path ?? null;
        case "pct": {
            const hit = leaves.find((x) => rateMatches(a, x, 100, 1, strict));
            if (hit) return `${hit.path} × 100`;
            return leaves.find((x) => /pct/i.test(lastKey(x.path)) && sameNumber(a, x.value))?.path ?? null;
        }
        case "ms":
            return leaves.find((x) => isMs(x.path) && x.value >= 0 && fixed(x.value, decimalsOf(a)) === a)?.path ?? null;
        case "s": {
            const ms = leaves.find((x) => isMs(x.path) && x.value >= 0 && fixed(x.value / 1000, decimalsOf(a)) === a);
            if (ms) return `${ms.path} ÷ 1000`;
            return leaves.find((x) => isSec(x.path) && x.value >= 0 && fixed(x.value, decimalsOf(a)) === a)?.path ?? null;
        }
        case "decimal":
            return leaves.find((x) => rateMatches(a, x, 1, 3, strict))?.path ?? null;
        default:
            return null;
    }
}

/**
 * Is the token inside a verbatim quote of a question or answer? Only in a "> " blockquote line or in a span
 * between double quotes; the whole segment around the number, up to the nearest quote or markdown delimiter
 * (> " “ ” * _ ` |), must appear in one quoted text and be at least QUOTE_MIN_CHARS long.
 * @param {Token} t @param {string} line - The README line (normalised). @param {string[]} quotes
 */
export function inQuote(t, line, quotes) {
    if (!quotes.length || !line) return false;
    const delim = /[>"“”*_`|]/;
    const start = t.col - 1;
    const end = start + t.text.length;
    let a = start;
    while (a > 0 && !delim.test(line[a - 1])) a--;
    let b = end;
    while (b < line.length && !delim.test(line[b])) b++;
    const quoted = /["“”]/.test(line[a - 1] ?? "") && /["“”]/.test(line[b] ?? "");
    if (!/^\s*>/.test(line) && !quoted) return false;
    const segment = line.slice(a, b).trim();
    return segment.length >= QUOTE_MIN_CHARS && quotes.some((q) => q.includes(segment));
}

/** Line numbers [start, end] of the results markers, or null when the README has no complete block. */
function blockLines(readme) {
    const lines = readme.split(/\r?\n/);
    const s = lines.findIndex((l) => l.includes(START_MARKER));
    const e = lines.findIndex((l) => l.includes(END_MARKER));
    return s === -1 || e === -1 || e < s ? null : [s + 1, e + 1];
}

/**
 * Check a README text against the universe.
 * @param {string} readme @param {Universe} universe @param {{ allow?: ReadonlyArray<{ token: string, reason: string }> }} [opts]
 * @returns {{ checked: number, matched: Array<Token & { source: string }>, unmatched: Array<Token & { lineText: string }> }}
 */
export function checkReadme(readme, universe, {allow = ALLOW} = {}) {
    const allowed = new Map(allow.map((x) => [x.token, x.reason]));
    const rawLines = readme.split(/\r?\n/).map(normalise);
    const block = blockLines(readme);
    const matched = [];
    const unmatched = [];
    for (const t of extractNumbers(readme)) {
        const inBlock = block !== null && t.line > block[0] && t.line < block[1];
        const compact = t.text.replace(/\s+/g, "");
        let source = allowed.has(compact) ? `allow-list: ${allowed.get(compact)}` : findSource(t, universe, !inBlock);
        if (!source && inQuote(t, rawLines[t.line - 1], universe.quotes)) source = "verbatim quote from per_question.jsonl";
        if (source) matched.push({...t, source});
        else unmatched.push({...t, lineText: rawLines[t.line - 1].trim()});
    }
    return {checked: matched.length + unmatched.length, matched, unmatched};
}

// ---------------------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------------------

/** @param {string[]} argv */
export function parseArgs(argv) {
    const opts = {readmePath: DEFAULT_README, resultsDir: RESULTS_DIR, extra: /** @type {string[]} */ ([]), verbose: false};
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        const value = () => {
            const v = argv[++i];
            if (v === undefined || v.startsWith("--")) throw new Error(`${a} needs a value.`);
            return v;
        };
        if (a === "--readme") opts.readmePath = path.resolve(value());
        else if (a === "--results") opts.resultsDir = path.resolve(value());
        else if (a === "--source") opts.extra.push(value());
        else if (a === "--verbose") opts.verbose = true;
        else throw new Error(`Unknown argument "${a}". Usage: npm run check:numbers [-- --readme <path>] [--results <dir>] [--source <file>]... [--verbose]`);
    }
    return opts;
}

/**
 * @param {string[]} argv
 * @param {{ log?: (msg: string) => void, error?: (msg: string) => void, sources?: Record<string, string> }} [io]
 * @returns {number} exit code
 */
export function main(argv, {log = console.log, error = console.error, sources = SOURCES} = {}) {
    const opts = parseArgs(argv);
    if (!fs.existsSync(opts.readmePath)) throw new Error(`README not found: ${opts.readmePath}`);
    const readme = fs.readFileSync(opts.readmePath, "utf8");
    const name = path.basename(opts.readmePath);
    let failed = false;

    // 1. The generated block must be current (this also covers its unit-less cells).
    const hasBlock = readme.includes(START_MARKER) || readme.includes(END_MARKER);
    if (hasBlock) {
        const {after} = buildReadme({readmePath: opts.readmePath, resultsDir: opts.resultsDir, sources});
        if (after !== readme) {
            error(`${name}: the results block is not what npm run report:readme generates from the results files (stale or edited by hand): rerun npm run report:readme.`);
            failed = true;
        }
    }

    // 2. Every result-like number traces to the results files.
    const universe = loadUniverse({resultsDir: opts.resultsDir, sources, extra: opts.extra});
    const {checked, matched, unmatched} = checkReadme(readme, universe);
    if (opts.verbose) for (const m of matched) log(`  ${name}:${m.line}  ${m.text}  ← ${m.source}`);
    const files = universe.files.map((f) => path.relative(opts.resultsDir, f).split(path.sep).join("/")).join(", ");
    if (unmatched.length) {
        for (const u of unmatched) error(`${name}:${u.line}: ${u.text} (${u.kind}) is not in the results files\n    ${u.lineText}`);
        error(`check:numbers: ${unmatched.length} of ${checked} numbers not traced to ${files} (or the allow-list, or a verbatim quote).`);
        return 1;
    }
    if (failed) return 1;
    const quotes = matched.filter((m) => m.source.startsWith("verbatim")).length;
    const allowed = matched.filter((m) => m.source.startsWith("allow-list")).length;
    log(`check:numbers: all ${checked} numbers traced (${checked - quotes - allowed} to ${files}; ${quotes} in verbatim quotes; ${allowed} allow-listed)${hasBlock ? "; results block is current" : ""}.`);
    return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    try {
        process.exitCode = main(process.argv.slice(2));
    } catch (err) {
        console.error(`check:numbers failed: ${err instanceof Error ? err.message : String(err)}`);
        process.exitCode = 1;
    }
}
