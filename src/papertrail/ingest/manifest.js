import fs from "node:fs";
import path from "node:path";
import {z} from "zod";
import {ARXIV_PDF_BASE_URL, MANIFEST_PATH, PDF_DIR} from "../config.js";

// Loads and validates data/papers.manifest.json (PRD §5.2, §7.2): the list of pinned arXiv papers that
// every later stage (download, ingest, index, eval) reads. Validation is strict and reports every problem
// at once, so a typo in the committed file fails loudly instead of silently dropping or misnaming a paper.
//
// File shape: { "manifestVersion": 1, "papers": Paper[] }  (Paper is defined in ../types.js).
// `sha256` is null until the first verified download fills it (scripts/download-papers.js). `pages` is
// null only for reserve papers whose page count has not been measured yet; the download fills it too.

/** @typedef {import("../types.js").Paper} Paper */
/** @typedef {import("../types.js").PaperId} PaperId */

/**
 * The whole manifest file.
 * @typedef {object} Manifest
 * @property {1} manifestVersion
 * @property {Paper[]} papers - Corpus papers first, then reserves (order is preserved on write).
 */

/** The only manifest format version this loader understands. */
export const MANIFEST_VERSION = 1;

/** New-style arXiv id without version, e.g. "2005.11401" (YYMM.NNNN or YYMM.NNNNN). */
export const ARXIV_ID_RE = /^\d{4}\.\d{4,5}$/;
/** Pinned arXiv version, e.g. "v4". */
export const ARXIV_VERSION_RE = /^v[1-9]\d*$/;
/** A PaperId: arXiv id plus version, e.g. "2005.11401v4". */
export const PAPER_ID_RE = /^\d{4}\.\d{4,5}v[1-9]\d*$/;
const SHA256_RE = /^[0-9a-f]{64}$/;

const nonBlank = z.string().refine((s) => s.trim() !== "" && s === s.trim(), {
    message: "must be non-empty with no leading or trailing whitespace",
});

const paperSchema = z
    .strictObject({
        id: z.string().regex(ARXIV_ID_RE, "must be an arXiv id like 2005.11401 (no version)"),
        version: z.string().regex(ARXIV_VERSION_RE, "must be a pinned version like v4"),
        shortName: nonBlank,
        title: nonBlank,
        firstAuthor: nonBlank,
        year: z.number().int().min(1991).max(2100),
        license: nonBlank,
        absUrl: z.string(),
        pdfUrl: z.string(),
        sha256: z.string().regex(SHA256_RE, "must be 64 lowercase hex characters").nullable(),
        pages: z.number().int().positive().nullable(),
        reserve: z.boolean().optional(),
    })
    .superRefine((p, ctx) => {
        const absUrl = expectedAbsUrl(p.id);
        if (p.absUrl !== absUrl) {
            ctx.addIssue({code: "custom", path: ["absUrl"], message: `must be ${absUrl} (unversioned abs page)`});
        }
        const pdfUrl = expectedPdfUrl(p.id, p.version);
        if (p.pdfUrl !== pdfUrl) {
            ctx.addIssue({code: "custom", path: ["pdfUrl"], message: `must be ${pdfUrl} (pinned version on export.arxiv.org)`});
        }
        if (p.pages === null && p.reserve !== true) {
            ctx.addIssue({code: "custom", path: ["pages"], message: "may be null only for reserve papers"});
        }
    });

const manifestSchema = z.strictObject({
    manifestVersion: z.literal(MANIFEST_VERSION),
    papers: z.array(paperSchema).min(1),
});

/**
 * The abs page users click: unversioned, so it always shows the latest version.
 * @param {string} id - arXiv id without version.
 * @returns {string}
 */
export function expectedAbsUrl(id) {
    return `https://arxiv.org/abs/${id}`;
}

/**
 * The pinned PDF the download script fetches.
 * @param {string} id - arXiv id without version.
 * @param {string} version - e.g. "v4".
 * @returns {string}
 */
export function expectedPdfUrl(id, version) {
    return `${ARXIV_PDF_BASE_URL}${id}${version}`;
}

/**
 * PaperId (arXiv id plus pinned version) of a manifest record, e.g. "2005.11401v4".
 * @param {Pick<Paper, "id" | "version">} paper
 * @returns {PaperId}
 */
export function paperId(paper) {
    return `${paper.id}${paper.version}`;
}

/**
 * Where the paper's PDF lives on disk: `<pdfDir>/<id><version>.pdf` (PRD §7.3).
 * @param {Pick<Paper, "id" | "version">} paper
 * @param {string} [pdfDir] - Defaults to data/pdfs.
 * @returns {string}
 */
export function pdfPathFor(paper, pdfDir = PDF_DIR) {
    return path.join(pdfDir, `${paperId(paper)}.pdf`);
}

/**
 * Format one zod issue as "papers[3] (DPR).pdfUrl: message".
 * @param {z.core.$ZodIssue} issue
 * @param {unknown} input
 * @returns {string}
 */
function formatIssue(issue, input) {
    let where = "";
    for (const key of issue.path) {
        where += typeof key === "number" ? `[${key}]` : where === "" ? String(key) : `.${String(key)}`;
    }
    // Name the paper so the message is useful without counting array entries.
    const papers = /** @type {any} */ (input)?.papers;
    if (issue.path[0] === "papers" && typeof issue.path[1] === "number" && Array.isArray(papers)) {
        const label = papers[issue.path[1]]?.shortName;
        if (typeof label === "string" && label !== "") {
            where = where.replace(`papers[${issue.path[1]}]`, `papers[${issue.path[1]}] (${label})`);
        }
    }
    return `${where || "(root)"}: ${issue.message}`;
}

/**
 * Validate a parsed manifest object. Checks every field (strict: unknown keys are errors), URL/id
 * consistency, and that ids, PaperIds and short names are unique.
 *
 * @param {unknown} input - The JSON-parsed file content.
 * @param {string} [source] - File name for error messages.
 * @returns {Manifest}
 * @throws {Error} One error listing every problem found.
 */
export function parseManifest(input, source = "manifest") {
    const result = manifestSchema.safeParse(input);
    const problems = result.success ? [] : result.error.issues.map((issue) => formatIssue(issue, input));

    if (result.success) {
        const seen = {id: new Map(), shortName: new Map()};
        result.data.papers.forEach((p, i) => {
            for (const key of /** @type {const} */ (["id", "shortName"])) {
                // Compare ids exactly and short names case-insensitively ("rag" vs "RAG" would be confusing).
                const value = key === "shortName" ? p[key].toLowerCase() : p[key];
                if (seen[key].has(value)) {
                    problems.push(`papers[${i}] (${p.shortName}).${key}: duplicate of papers[${seen[key].get(value)}] ("${p[key]}")`);
                } else {
                    seen[key].set(value, i);
                }
            }
        });
    }

    if (problems.length > 0) {
        throw new Error(`Invalid paper manifest ${source}:\n  - ${problems.join("\n  - ")}`);
    }
    return /** @type {Manifest} */ (result.data);
}

/**
 * Read and validate the manifest file.
 * @param {string} [file] - Defaults to data/papers.manifest.json.
 * @returns {Manifest}
 */
export function loadManifest(file = MANIFEST_PATH) {
    let raw;
    try {
        raw = fs.readFileSync(file, "utf8");
    } catch (err) {
        throw new Error(`Cannot read paper manifest ${file}: ${err.message}`);
    }
    let json;
    try {
        json = JSON.parse(raw);
    } catch (err) {
        throw new Error(`Paper manifest ${file} is not valid JSON: ${err.message}`);
    }
    return parseManifest(json, file);
}

/**
 * The papers to work on, in manifest order. By default only the corpus (non-reserve) papers: the set
 * that is ingested, indexed and evaluated.
 *
 * @param {{ includeReserves?: boolean, file?: string, manifest?: Manifest }} [opts]
 * @returns {Paper[]}
 */
export function loadPapers({includeReserves = false, file = MANIFEST_PATH, manifest} = {}) {
    const m = manifest ?? loadManifest(file);
    return m.papers.filter((p) => includeReserves || p.reserve !== true);
}

/**
 * Find a paper by PaperId ("2005.11401v4"), arXiv id ("2005.11401") or short name (case-insensitive).
 * @param {Manifest} manifest
 * @param {string} key
 * @returns {Paper | undefined}
 */
export function findPaper(manifest, key) {
    const k = key.trim();
    return (
        manifest.papers.find((p) => paperId(p) === k || p.id === k) ??
        manifest.papers.find((p) => p.shortName.toLowerCase() === k.toLowerCase())
    );
}

/**
 * Canonical text form of the manifest: validated, 2-space indent, trailing newline, and fields in the
 * schema's order (id, version, shortName, title, ...), whatever order the input had. The committed file
 * is kept in this form, so writing an unchanged manifest gives a byte-identical file (no noisy diffs).
 * @param {Manifest} manifest
 * @returns {string}
 */
export function serializeManifest(manifest) {
    const valid = parseManifest(manifest);
    return `${JSON.stringify(valid, null, 2)}\n`;
}

/**
 * Validate and write the manifest atomically (temp file + rename), so an interrupted run never leaves
 * a half-written file.
 * @param {Manifest} manifest
 * @param {string} [file] - Defaults to data/papers.manifest.json.
 */
export function writeManifest(manifest, file = MANIFEST_PATH) {
    const text = serializeManifest(manifest);
    const tmp = `${file}.${process.pid}.tmp`;
    try {
        fs.writeFileSync(tmp, text, "utf8");
        fs.renameSync(tmp, file);
    } catch (err) {
        fs.rmSync(tmp, {force: true}); // never leave a stray temp file in the committed data/ folder
        throw err;
    }
}
