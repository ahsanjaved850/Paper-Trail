// Validation gate for the golden set (PRD §8.1). `npm run eval:validate [-- options]`
//
//   --schema-only     check the schema only: no papers needed (CI)
//   --file <path>     golden file (default: GOLDEN_PATH, data/eval/golden.v1.json)
//   --text-dir <dir>  extracted paper text (default: TEXT_DIR, data/text); one <paperId>.txt per paper,
//                     holding CleanedPaper.fullText (written by B1's ingest:stats)
//   --manifest <path> paper manifest (default: MANIFEST_PATH); its non-reserve papers are the corpus
//   --min-reviewed <n> fail unless at least n questions have reviewed: true (default 0, off). The eval
//                     run (eval/run.js) uses GOLDEN_MIN_REVIEWED (40), so it never scores unapproved questions.
//
// Full mode also checks, against the normalised text of every indexed paper in the manifest:
//   - every evidence quote resolves to a char span by exact match on normalised text (resolveEvidence.js);
//   - no unanswerable question's absent_terms occurs in any paper (case-insensitive substring, like grep -i).
// Any schema error, unresolved quote or absent_terms hit fails the run (exit code 1).
//
// Library use (eval/run.js records the pass in summary.json): validateGolden({data, schemaOnly, ...}).

import fs from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {GOLDEN_PATH, MANIFEST_PATH, TEXT_DIR} from "../config.js";
import {matchForm} from "../ingest/normalizeText.js";
import {parseGolden} from "./goldenSchema.js";
import {indexPaperText, resolveEvidence, resolveQuote} from "./resolveEvidence.js";

/** @typedef {import("../types.js").GoldenItem} GoldenItem */
/** @typedef {import("./resolveEvidence.js").IndexedPaperText} IndexedPaperText */

/**
 * @typedef {object} GoldenStats
 * @property {number} total
 * @property {number} reviewed
 * @property {number} reviewedUnanswerable
 * @property {Record<string, { answerable: number, unanswerable: number }>} bySplit
 * @property {Record<string, number>} byType
 */

/**
 * @typedef {object} ValidationResult
 * @property {boolean} ok - No errors.
 * @property {"schema-only" | "full"} mode
 * @property {string[]} errors
 * @property {string[]} warnings
 * @property {GoldenStats | null} stats - null if the schema check failed.
 */

/**
 * Validate a parsed golden file.
 *
 * @param {object} args
 * @param {unknown} args.data - Parsed JSON of the golden file.
 * @param {boolean} [args.schemaOnly] - Skip the checks that need paper text.
 * @param {Record<string, string>} [args.papers] - Full mode: paperId -> normalised full text
 *   (CleanedPaper.fullText) for every paper of the corpus. Quotes resolve only against these papers, and
 *   absent_terms are searched in all of them.
 * @param {number} [args.minReviewed] - Fail unless at least this many questions have `reviewed: true`
 *   (0 = no minimum). Checked in both modes.
 * @param {string} [args.fileLabel] - Golden file name for the error message.
 * @returns {ValidationResult}
 */
export function validateGolden({data, schemaOnly = false, papers = {}, minReviewed = 0, fileLabel = "the golden file"}) {
    const mode = schemaOnly ? "schema-only" : "full";
    const parsed = parseGolden(data);
    if (!parsed.ok) return {ok: false, mode, errors: parsed.errors, warnings: [], stats: null};

    const items = parsed.items;
    const errors = [];
    const warnings = [];
    const reviewed = items.filter((i) => i.reviewed).length;
    if (reviewed < minReviewed) {
        const pending = items.filter((i) => !i.reviewed).map((i) => i.id);
        const shown = pending.slice(0, 10).join(", ") + (pending.length > 10 ? `, … (${pending.length - 10} more)` : "");
        errors.push(
            `only ${reviewed}/${items.length} questions are reviewed; at least ${minReviewed} must be. ` +
            `Approve the rest (set reviewed: true) in ${fileLabel}. Not yet reviewed: ${shown || "none"}`
        );
    }
    if (!schemaOnly) {
        if (Object.keys(papers).length === 0) {
            errors.push("full mode needs the text of the corpus papers, and none was given");
        } else {
            errors.push(...checkQuotes(items, papers, warnings));
            errors.push(...checkAbsentTerms(items, papers));
        }
    }
    return {ok: errors.length === 0, mode, errors, warnings, stats: goldenStats(items)};
}

/**
 * Every evidence quote must resolve in its paper. Quotes found more than once only warn (the first
 * occurrence is used as the span).
 * @param {GoldenItem[]} items
 * @param {Record<string, string>} papers
 * @param {string[]} warnings - Appended to.
 * @returns {string[]} errors
 */
function checkQuotes(items, papers, warnings) {
    /** @type {Map<string, IndexedPaperText>} */
    const indexed = new Map();
    const getPaperText = (/** @type {string} */ paperId) => {
        if (!(paperId in papers)) return null;
        if (!indexed.has(paperId)) indexed.set(paperId, indexPaperText(papers[paperId]));
        return indexed.get(paperId);
    };

    const errors = [];
    for (const item of items) {
        const {failures} = resolveEvidence(item.evidence, getPaperText);
        for (const f of failures) {
            const where = `${item.id}.evidence[${f.index}]`;
            errors.push(
                f.reason === "unknown_paper"
                    ? `${where}: paper ${f.paperId} is not in the corpus (or its text was not loaded)`
                    : `${where}: quote not found in ${f.paperId} (exact match on normalised text; copy it from the extracted text): "${f.quote}"`
            );
        }
        item.evidence.forEach((e, index) => {
            const text = getPaperText(e.paper_id);
            const match = text && resolveQuote(e.quote, text);
            if (match && match.occurrences > 1) {
                warnings.push(`${item.id}.evidence[${index}]: quote occurs ${match.occurrences} times in ${e.paper_id}; the first occurrence is used`);
            }
        });
    }
    return errors;
}

/**
 * No absent_term of an unanswerable question may occur in any corpus paper (case-insensitive substring
 * on the match form, so line breaks and quote/dash variants don't hide a hit).
 * @param {GoldenItem[]} items
 * @param {Record<string, string>} papers
 * @returns {string[]} errors
 */
function checkAbsentTerms(items, papers) {
    const haystacks = Object.entries(papers).map(([paperId, text]) => ({paperId, text: matchForm(text).toLowerCase()}));
    const errors = [];
    for (const item of items) {
        if (item.answerable) continue;
        for (const term of item.absent_terms) {
            const needle = matchForm(term).toLowerCase().trim();
            for (const {paperId, text} of haystacks) {
                const at = text.indexOf(needle);
                if (at === -1) continue;
                const snippet = text.slice(Math.max(0, at - 40), at + needle.length + 40);
                errors.push(`${item.id}: absent_term "${term}" occurs in ${paperId}: "...${snippet}..." (rewrite the question or its absent_terms)`);
            }
        }
    }
    return errors;
}

/**
 * Counts for the summary line and the A1.9 check (reviewed questions, unanswerable among them).
 * @param {GoldenItem[]} items
 * @returns {GoldenStats}
 */
export function goldenStats(items) {
    /** @type {GoldenStats["bySplit"]} */
    const bySplit = {};
    /** @type {Record<string, number>} */
    const byType = {};
    for (const item of items) {
        const split = (bySplit[item.split] ??= {answerable: 0, unanswerable: 0});
        split[item.answerable ? "answerable" : "unanswerable"]++;
        byType[item.type] = (byType[item.type] ?? 0) + 1;
    }
    const reviewed = items.filter((i) => i.reviewed);
    return {
        total: items.length,
        reviewed: reviewed.length,
        reviewedUnanswerable: reviewed.filter((i) => !i.answerable).length,
        bySplit,
        byType,
    };
}

/**
 * PaperIds of the indexed (non-reserve) papers in the manifest: `<id><version>`.
 * Reads the JSON directly; accepts an array of Paper records or `{ papers: [...] }`.
 * @param {string} manifestPath
 * @returns {string[]}
 */
export function corpusPaperIds(manifestPath) {
    const raw = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    const records = Array.isArray(raw) ? raw : raw?.papers;
    if (!Array.isArray(records)) throw new Error(`${manifestPath}: expected an array of papers or { papers: [...] }`);
    return records.filter((p) => !p.reserve).map((p) => `${p.id}${p.version}`);
}

/**
 * Load `<textDir>/<paperId>.txt` for each paper. Missing files are reported, not thrown.
 * @param {string[]} paperIds
 * @param {string} textDir
 * @returns {{ papers: Record<string, string>, missing: string[] }}
 */
export function loadPaperTexts(paperIds, textDir) {
    /** @type {Record<string, string>} */
    const papers = {};
    const missing = [];
    for (const paperId of paperIds) {
        const file = path.join(textDir, `${paperId}.txt`);
        if (fs.existsSync(file)) papers[paperId] = fs.readFileSync(file, "utf8");
        else missing.push(file);
    }
    return {papers, missing};
}

/**
 * @param {string[]} argv
 * @returns {{ schemaOnly: boolean, file: string, textDir: string, manifest: string, minReviewed: number }}
 */
function parseArgs(argv) {
    const opts = {schemaOnly: false, file: GOLDEN_PATH, textDir: TEXT_DIR, manifest: MANIFEST_PATH, minReviewed: 0};
    const usage = "Usage: eval:validate [--schema-only] [--file <path>] [--text-dir <dir>] [--manifest <path>] [--min-reviewed <n>]";
    const value = (/** @type {number} */ i) => {
        const v = argv[i];
        if (!v || v.startsWith("--")) throw new Error(`${argv[i - 1]} needs a value. ${usage}`);
        return path.resolve(v);
    };
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (arg === "--schema-only") opts.schemaOnly = true;
        else if (arg === "--file") opts.file = value(++i);
        else if (arg === "--text-dir") opts.textDir = value(++i);
        else if (arg === "--manifest") opts.manifest = value(++i);
        else if (arg === "--min-reviewed") {
            const raw = argv[++i];
            if (raw === undefined || !/^\d+$/.test(raw)) throw new Error(`--min-reviewed needs a whole number ≥ 0. ${usage}`);
            opts.minReviewed = Number(raw);
        } else throw new Error(`Unknown argument "${arg}". ${usage}`);
    }
    return opts;
}

/**
 * CLI entry point. Returns the process exit code.
 * @param {string[]} argv
 * @returns {number}
 */
export function main(argv) {
    const opts = parseArgs(argv);
    if (!fs.existsSync(opts.file)) {
        console.error(`Golden file not found: ${opts.file}`);
        return 1;
    }
    const data = JSON.parse(fs.readFileSync(opts.file, "utf8"));

    /** @type {Record<string, string>} */
    let papers = {};
    const loadErrors = [];
    if (!opts.schemaOnly) {
        if (!fs.existsSync(opts.manifest)) {
            loadErrors.push(`Manifest not found: ${opts.manifest}`);
        } else {
            const loaded = loadPaperTexts(corpusPaperIds(opts.manifest), opts.textDir);
            papers = loaded.papers;
            for (const file of loaded.missing) loadErrors.push(`Missing paper text: ${file} (run npm run ingest:stats)`);
        }
    }

    const fileLabel = path.relative(process.cwd(), opts.file) || opts.file;
    const result = validateGolden({data, schemaOnly: opts.schemaOnly, papers, minReviewed: opts.minReviewed, fileLabel});
    const errors = [...loadErrors, ...result.errors];

    console.log(`eval:validate (${result.mode}) ${fileLabel}`);
    for (const w of result.warnings) console.log(`  warning: ${w}`);
    for (const e of errors) console.error(`  error: ${e}`);
    if (result.stats) {
        const s = result.stats;
        const splits = Object.entries(s.bySplit).map(([k, v]) => `${k} ${v.answerable}+${v.unanswerable}`).join(", ");
        const types = Object.entries(s.byType).map(([k, v]) => `${k} ${v}`).join(", ");
        console.log(`  questions: ${s.total} (answerable+unanswerable by split: ${splits})`);
        console.log(`  types: ${types}`);
        const min = opts.minReviewed > 0 ? `, minimum ${opts.minReviewed}` : "";
        console.log(`  reviewed: ${s.reviewed}/${s.total} (unanswerable: ${s.reviewedUnanswerable}${min})`);
        if (!opts.schemaOnly) console.log(`  papers searched: ${Object.keys(papers).length}`);
    }
    console.log(errors.length === 0 ? "  PASS" : `  FAIL: ${errors.length} error(s)`);
    return errors.length === 0 ? 0 : 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    try {
        process.exitCode = main(process.argv.slice(2));
    } catch (err) {
        console.error(`eval:validate failed: ${err instanceof Error ? err.message : String(err)}`);
        process.exitCode = 1;
    }
}
