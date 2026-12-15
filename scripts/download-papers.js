#!/usr/bin/env node
// Download the pinned arXiv PDFs listed in data/papers.manifest.json into data/pdfs/ (PRD §7.3).
//
//   npm run data:download                       # the 20 corpus papers
//   npm run data:download -- --reserves         # also the 3 reserve papers
//   npm run data:download -- --dry-run          # no network: show what would happen
//   npm run data:download -- --refresh-meta     # first, ONE batched arXiv API call to refresh titles/authors/years
//   npm run data:download -- --refresh-meta --meta-only   # only the metadata call, no PDFs
//
// Network etiquette (arXiv Terms of Use: at most 1 request per 3 s on one connection):
//   - one request at a time, never in parallel, at least DOWNLOAD_MIN_DELAY_MS plus random jitter apart
//     (retries and the metadata call included);
//   - a generic, descriptive User-Agent with no personal details (DOWNLOAD_USER_AGENT);
//   - at most DOWNLOAD_MAX_RETRIES retries, only on 429/5xx or a network error, with exponential backoff
//     that honours Retry-After.
//
// Verification: every PDF must start with "%PDF-", and its page count must match the manifest. The first
// verified download fills the manifest's `sha256` (and `pages` for reserves); after that the hash must
// match. Existing files whose hash matches are skipped without any request, so a re-run makes 0 requests.
// The PDFs are gitignored (PRD C11) and never committed.

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import {setTimeout as sleepMs} from "node:timers/promises";
import {fileURLToPath} from "node:url";
import {parseArgs} from "node:util";
import {
    ARXIV_API_URL,
    DOWNLOAD_JITTER_MS,
    DOWNLOAD_MAX_RETRIES,
    DOWNLOAD_MIN_DELAY_MS,
    DOWNLOAD_USER_AGENT,
    MANIFEST_PATH,
    PDF_DIR,
    PROJECT_ROOT,
} from "../src/papertrail/config.js";
import {loadManifest, loadPapers, paperId, pdfPathFor, writeManifest} from "../src/papertrail/ingest/manifest.js";

/** @typedef {import("../src/papertrail/types.js").Paper} Paper */
/** @typedef {import("../src/papertrail/ingest/manifest.js").Manifest} Manifest */

// TODO(owner): these three belong in config.js (Step 1 rule 5); A1 does not own that file, so they live here for now.
/** Per-request timeout. A 40-page PDF is a few MB; 60 s is generous on a slow connection. */
const REQUEST_TIMEOUT_MS = 60_000;
/** If arXiv asks us to wait longer than this (Retry-After), give up on that paper instead of blocking the run. */
const MAX_RETRY_AFTER_MS = 300_000;
/** Backoff before retry n (1-based) is BACKOFF_BASE_MS * 2^(n-1): 7 s, 14 s, 28 s with the defaults. */
const BACKOFF_BASE_MS = 2 * DOWNLOAD_MIN_DELAY_MS;

const PDF_MAGIC = "%PDF-";

// ---------------------------------------------------------------------------------------------------------
// Small pure helpers (exported for tests)
// ---------------------------------------------------------------------------------------------------------

/**
 * @param {Uint8Array} bytes
 * @returns {string} Lowercase hex sha256.
 */
export function sha256Hex(bytes) {
    return crypto.createHash("sha256").update(bytes).digest("hex");
}

/**
 * Whether the bytes start with the PDF magic "%PDF-".
 * @param {Uint8Array} bytes
 * @returns {boolean}
 */
export function hasPdfMagic(bytes) {
    if (bytes.length < PDF_MAGIC.length) return false;
    for (let i = 0; i < PDF_MAGIC.length; i++) {
        if (bytes[i] !== PDF_MAGIC.charCodeAt(i)) return false;
    }
    return true;
}

/**
 * Parse an HTTP Retry-After header: delay-seconds or an HTTP date.
 * @param {string | null | undefined} header
 * @param {number} nowMs
 * @returns {number | null} Milliseconds to wait (>= 0), or null when absent or unparseable.
 */
export function parseRetryAfter(header, nowMs) {
    if (header == null) return null;
    const value = header.trim();
    if (/^\d+$/.test(value)) return Number(value) * 1000;
    const date = Date.parse(value);
    return Number.isNaN(date) ? null : Math.max(0, date - nowMs);
}

/**
 * Exponential backoff before retry number `retry` (1-based).
 * @param {number} retry
 * @returns {number}
 */
export function backoffMs(retry) {
    return BACKOFF_BASE_MS * 2 ** (retry - 1);
}

/**
 * @param {number} status
 * @returns {boolean} true for 429 and 5xx, the only statuses worth retrying.
 */
export function isRetryableStatus(status) {
    return status === 429 || (status >= 500 && status <= 599);
}

/**
 * Serialises requests and spaces them out: each request starts at least `minDelayMs` plus a random
 * jitter in [0, jitterMs) after the previous one FINISHED (its body fully read or its error handled), so
 * a slow download never shortens the pause. It also never starts before `now + extraWaitMs`.
 *
 * @param {{ minDelayMs: number, jitterMs: number, sleep: (ms: number) => Promise<unknown>, now: () => number, random: () => number }} deps
 */
export function createRateGate({minDelayMs, jitterMs, sleep, now, random}) {
    /** @type {number | null} */
    let lastEnd = null;
    let count = 0;
    return {
        /**
         * Wait until the next request may start, then record it.
         * @param {number} [extraWaitMs] - Minimum wait from now (backoff, Retry-After).
         */
        async before(extraWaitMs = 0) {
            const t = now();
            let target = t + extraWaitMs;
            if (lastEnd !== null) {
                target = Math.max(target, lastEnd + minDelayMs + Math.floor(random() * jitterMs));
            }
            if (target > t) await sleep(target - t);
            lastEnd = now(); // until after() is called, measure from the start (conservative if after() is skipped)
            count += 1;
        },
        /** Record that the current request has finished. */
        after() {
            lastEnd = now();
        },
        /** Number of requests started so far. */
        get count() {
            return count;
        },
    };
}

/**
 * arXiv has asked us to stop (403, a 429 that outlasted every retry, or a Retry-After beyond
 * MAX_RETRY_AFTER_MS). Not a per-paper problem: the whole run stops, so no further request is sent.
 */
export class HostBlockedError extends Error {
    /** @param {string} message */
    constructor(message) {
        super(message);
        this.name = "HostBlockedError";
    }
}

// ---------------------------------------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------------------------------------

/**
 * GET a URL through the rate gate, with retries on 429/5xx and network errors (including errors and
 * timeouts while the body is being read).
 *
 * @param {string} url
 * @param {{ fetchImpl: typeof fetch, gate: ReturnType<typeof createRateGate>, now: () => number, log: (msg: string) => void, accept: string }} deps
 * @returns {Promise<Uint8Array>} The response body.
 * @throws {HostBlockedError} When arXiv refuses us (403), keeps rate-limiting (429) after every retry, or asks
 *   for a Retry-After longer than MAX_RETRY_AFTER_MS. Callers must stop making requests.
 * @throws {Error} For other failures of this one URL (404, exhausted 5xx or network retries).
 */
export async function fetchWithRetry(url, {fetchImpl, gate, now, log, accept}) {
    let waitMs = 0;
    for (let attempt = 0; attempt <= DOWNLOAD_MAX_RETRIES; attempt++) {
        await gate.before(waitMs);
        const isLast = attempt === DOWNLOAD_MAX_RETRIES;
        let res;
        try {
            res = await fetchImpl(url, {
                headers: {"User-Agent": DOWNLOAD_USER_AGENT, Accept: accept},
                redirect: "follow",
                signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
            });
            if (res.ok) return new Uint8Array(await res.arrayBuffer()); // body errors land in the catch below
            // Release the connection; the error body is not needed.
            await res.body?.cancel().catch(() => {});
        } catch (err) {
            const reason = err?.name === "TimeoutError" ? `timed out after ${REQUEST_TIMEOUT_MS / 1000} s` : err?.message ?? String(err);
            if (isLast) throw new Error(`network error after ${attempt + 1} attempts: ${reason}`);
            waitMs = backoffMs(attempt + 1);
            log(`    network error (${reason}); retry ${attempt + 1}/${DOWNLOAD_MAX_RETRIES} in ~${Math.round(waitMs / 1000)} s`);
            continue;
        } finally {
            gate.after();
        }

        const label = `HTTP ${res.status}${res.statusText ? ` ${res.statusText}` : ""}`;
        if (res.status === 403) {
            throw new HostBlockedError(`${label}: arXiv refused the request; stopping so no more requests are sent. Try again later.`);
        }
        if (!isRetryableStatus(res.status)) throw new Error(`${label} (not retried)`);
        if (isLast) {
            if (res.status === 429) {
                throw new HostBlockedError(`${label} after ${attempt + 1} attempts: arXiv is rate-limiting us; stopping. Try again later.`);
            }
            throw new Error(`${label} after ${attempt + 1} attempts`);
        }

        const retryAfter = parseRetryAfter(res.headers.get("retry-after"), now());
        if (retryAfter !== null && retryAfter > MAX_RETRY_AFTER_MS) {
            throw new HostBlockedError(`${label}: arXiv asked to wait ${Math.round(retryAfter / 1000)} s (Retry-After); ` +
                `stopping so no more requests are sent. Try again after that.`);
        }
        waitMs = Math.max(backoffMs(attempt + 1), retryAfter ?? 0);
        log(`    ${label}; retry ${attempt + 1}/${DOWNLOAD_MAX_RETRIES} in ~${Math.round(waitMs / 1000)} s` +
            (retryAfter !== null ? " (Retry-After honoured)" : ""));
    }
    throw new Error("unreachable"); // the loop always returns or throws
}

// ---------------------------------------------------------------------------------------------------------
// PDF verification
// ---------------------------------------------------------------------------------------------------------

/**
 * Count PDF pages with unpdf (pdf.js). Imported lazily so tests and --dry-run never load pdf.js.
 * @param {Uint8Array} bytes
 * @returns {Promise<number>}
 */
export async function countPagesWithUnpdf(bytes) {
    const {getDocumentProxy} = await import("unpdf");
    // pdf.js may detach the buffer it is given, so hand it a copy. verbosity 0: errors only.
    const pdf = await getDocumentProxy(new Uint8Array(bytes), {verbosity: 0});
    try {
        return pdf.numPages;
    } finally {
        // PDFDocumentProxy has no destroy() in this pdf.js build; the loading task owns the worker.
        await pdf.loadingTask.destroy();
    }
}

/**
 * Check PDF bytes against a manifest record.
 *
 * @param {Uint8Array} bytes
 * @param {Paper} paper
 * @param {(bytes: Uint8Array) => Promise<number>} countPages
 * @returns {Promise<{ sha256: string, pages: number | null, problems: string[], notPdf: boolean }>}
 *   `notPdf` is true when the bytes are not a readable PDF at all (a re-download may help); other
 *   problems (hash or page-count mismatch) will not go away by downloading the same pinned file again.
 */
export async function verifyPdf(bytes, paper, countPages) {
    const sha256 = sha256Hex(bytes);
    if (!hasPdfMagic(bytes)) {
        const head = Buffer.from(bytes.subarray(0, 40)).toString("latin1").replace(/\s+/g, " ").trim();
        return {sha256, pages: null, notPdf: true, problems: [`not a PDF (does not start with ${PDF_MAGIC}; begins "${head}")`]};
    }
    /** @type {string[]} */
    const problems = [];
    if (paper.sha256 !== null && paper.sha256 !== sha256) {
        problems.push(`sha256 mismatch: manifest ${paper.sha256.slice(0, 12)}…, file ${sha256.slice(0, 12)}…`);
    }
    let pages = null;
    try {
        pages = await countPages(bytes);
    } catch (err) {
        return {sha256, pages: null, notPdf: true, problems: [`unreadable PDF: ${err?.message ?? err}`]};
    }
    if (paper.pages !== null && pages !== paper.pages) {
        problems.push(`page count ${pages} does not match the manifest (${paper.pages})`);
    }
    return {sha256, pages, problems, notPdf: false};
}

/**
 * Write a file atomically: temp file in the same folder, then rename.
 * @param {string} file
 * @param {Uint8Array} bytes
 */
function writeFileAtomic(file, bytes) {
    const tmp = `${file}.part`;
    try {
        fs.writeFileSync(tmp, bytes);
        fs.renameSync(tmp, file);
    } catch (err) {
        fs.rmSync(tmp, {force: true});
        throw err;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Download loop
// ---------------------------------------------------------------------------------------------------------

/**
 * @typedef {object} PaperOutcome
 * @property {string} paperId
 * @property {string} shortName
 * @property {"skipped" | "adopted" | "downloaded" | "failed" | "not-attempted"} status
 *   skipped: the file on disk already matched the manifest sha256 (no request).
 *   adopted: the file on disk had no manifest hash yet; it verified locally and its hash was recorded (no request).
 *   downloaded: fetched from arXiv and verified.
 *   failed: see `error`.
 *   not-attempted: arXiv blocked or rate-limited the run earlier (see `blocked`), so no request was sent.
 * @property {string} [error]
 * @property {number} [bytes]
 * @property {number | null} [pages]
 */

/**
 * @typedef {object} DownloadDeps
 * @property {Manifest} manifest - Mutated in place when a hash or page count is filled in.
 * @property {boolean} [includeReserves]
 * @property {string} [pdfDir]
 * @property {typeof fetch} [fetchImpl]
 * @property {(ms: number) => Promise<unknown>} [sleep]
 * @property {() => number} [now]
 * @property {() => number} [random]
 * @property {(bytes: Uint8Array) => Promise<number>} [countPages]
 * @property {(manifest: Manifest) => void} [saveManifest] - Called after each fill, so progress survives an interrupted run.
 * @property {(msg: string) => void} [log]
 * @property {ReturnType<typeof createRateGate>} [gate] - Share one gate with the metadata call.
 */

/**
 * Download and verify every selected paper, one request at a time.
 * After a HostBlockedError no further request is sent: papers that can still be checked from disk are,
 * and the rest are marked "not-attempted".
 * @param {DownloadDeps} deps
 * @returns {Promise<{ outcomes: PaperOutcome[], requests: number, blocked: string | null }>}
 */
export async function downloadPapers({
    manifest,
    includeReserves = false,
    pdfDir = PDF_DIR,
    fetchImpl = fetch,
    sleep = sleepMs,
    now = Date.now,
    random = Math.random,
    countPages = countPagesWithUnpdf,
    saveManifest = () => {},
    log = console.log,
    gate = createRateGate({minDelayMs: DOWNLOAD_MIN_DELAY_MS, jitterMs: DOWNLOAD_JITTER_MS, sleep, now, random}),
}) {
    const papers = loadPapers({manifest, includeReserves});
    fs.mkdirSync(pdfDir, {recursive: true});
    const startRequests = gate.count;
    /** @type {PaperOutcome[]} */
    const outcomes = [];
    const width = String(papers.length).length;
    /** @type {string | null} Set once arXiv blocks us; from then on, no request is sent. */
    let blocked = null;

    for (const [i, paper] of papers.entries()) {
        const id = paperId(paper);
        const prefix = `[${String(i + 1).padStart(width)}/${papers.length}] ${paper.shortName} (${id})`;
        const file = pdfPathFor(paper, pdfDir);
        /** @type {PaperOutcome} */
        const outcome = {paperId: id, shortName: paper.shortName, status: "failed"};

        /** Record a verified file's hash and page count in the manifest if they were missing. */
        const fill = (/** @type {{ sha256: string, pages: number | null }} */ v) => {
            let changed = false;
            if (paper.sha256 === null) {
                paper.sha256 = v.sha256;
                changed = true;
            }
            if (paper.pages === null && v.pages !== null) {
                paper.pages = v.pages;
                changed = true;
            }
            if (changed) saveManifest(manifest);
            return changed;
        };

        try {
            // 1. A file already on disk: verify it locally, with no request.
            if (fs.existsSync(file)) {
                const bytes = new Uint8Array(fs.readFileSync(file));
                if (paper.sha256 !== null && sha256Hex(bytes) === paper.sha256) {
                    Object.assign(outcome, {status: "skipped", bytes: bytes.length, pages: paper.pages});
                    log(`${prefix}: already downloaded, sha256 matches`);
                    outcomes.push(outcome);
                    continue;
                }
                if (paper.sha256 === null) {
                    const v = await verifyPdf(bytes, paper, countPages);
                    if (v.problems.length === 0) {
                        fill(v);
                        Object.assign(outcome, {status: "adopted", bytes: bytes.length, pages: v.pages});
                        log(`${prefix}: existing file verified (${v.pages} pages); sha256 recorded ${v.sha256.slice(0, 12)}…`);
                        outcomes.push(outcome);
                        continue;
                    }
                    if (!v.notPdf) {
                        // A valid PDF whose page count disagrees: downloading the same pinned file again won't help.
                        throw new Error(`existing file ${path.relative(PROJECT_ROOT, file)}: ${v.problems.join("; ")}. ` +
                            `Check the manifest's "pages" for this paper; the file was kept and its sha256 not recorded.`);
                    }
                    log(`${prefix}: existing file is bad (${v.problems.join("; ")}); downloading again`);
                } else {
                    log(`${prefix}: existing file does not match the manifest sha256; downloading again`);
                }
            }

            // 2. Download, verify, then write atomically. Never after a block.
            if (blocked !== null) {
                outcome.status = "not-attempted";
                outcome.error = "not attempted: arXiv blocked the run earlier";
                log(`${prefix}: not attempted (arXiv blocked the run earlier)`);
                outcomes.push(outcome);
                continue;
            }
            const bytes = await fetchWithRetry(paper.pdfUrl, {fetchImpl, gate, now, log, accept: "application/pdf"});
            const v = await verifyPdf(bytes, paper, countPages);
            if (v.notPdf) throw new Error(`${paper.pdfUrl}: ${v.problems.join("; ")}`);
            if (paper.sha256 !== null && paper.sha256 !== v.sha256) {
                // arXiv can re-render a version's PDF. Never overwrite silently: the gold evidence was written
                // against the pinned bytes.
                throw new Error(`${v.problems.join("; ")}. arXiv served different bytes for this pinned version ` +
                    `(possibly a re-rendered PDF). Not saved. To accept the new file, set this paper's "sha256" to null ` +
                    `in the manifest and re-run, then re-check its gold evidence.`);
            }
            writeFileAtomic(file, bytes);
            if (v.problems.length > 0) {
                // Only a page-count mismatch is left. Keep the file so a re-run needs no request, but don't trust it.
                throw new Error(`${v.problems.join("; ")}. The file was saved but its sha256 not recorded; ` +
                    `fix the manifest's "pages" (or the version) and re-run (no request needed).`);
            }
            const filled = fill(v);
            Object.assign(outcome, {status: "downloaded", bytes: bytes.length, pages: v.pages});
            log(`${prefix}: downloaded ${(bytes.length / 1e6).toFixed(1)} MB, ${v.pages} pages, ` +
                `sha256 ${v.sha256.slice(0, 12)}…${filled ? " (recorded in manifest)" : " (matches)"}`);
        } catch (err) {
            outcome.error = err?.message ?? String(err);
            if (err instanceof HostBlockedError) blocked = outcome.error;
            log(`${prefix}: FAILED: ${outcome.error}`);
        }
        outcomes.push(outcome);
    }

    return {outcomes, requests: gate.count - startRequests, blocked};
}

/**
 * What a run would do, from local files only (no network, no PDF parsing).
 * @param {{ manifest: Manifest, includeReserves?: boolean, pdfDir?: string }} opts
 * @returns {{ paperId: string, shortName: string, action: "skip" | "verify-local" | "download" }[]}
 */
export function planDownloads({manifest, includeReserves = false, pdfDir = PDF_DIR}) {
    return loadPapers({manifest, includeReserves}).map((paper) => {
        const file = pdfPathFor(paper, pdfDir);
        /** @type {"skip" | "verify-local" | "download"} */
        let action = "download";
        if (fs.existsSync(file)) {
            if (paper.sha256 === null) action = "verify-local";
            else if (sha256Hex(new Uint8Array(fs.readFileSync(file))) === paper.sha256) action = "skip";
        }
        return {paperId: paperId(paper), shortName: paper.shortName, action};
    });
}

// ---------------------------------------------------------------------------------------------------------
// Metadata refresh (--refresh-meta): one batched arXiv API call
// ---------------------------------------------------------------------------------------------------------

/**
 * The single batched API query for all papers, by pinned PaperId.
 * @param {Paper[]} papers
 * @returns {string}
 */
export function buildMetadataUrl(papers) {
    const ids = papers.map(paperId).join(",");
    return `${ARXIV_API_URL}?id_list=${ids}&max_results=${papers.length}`;
}

/**
 * @param {string} s
 * @returns {string}
 */
function decodeXml(s) {
    return s
        .replace(/&#x([0-9a-f]+);/gi, (_, hex) => String.fromCodePoint(parseInt(hex, 16)))
        .replace(/&#(\d+);/g, (_, dec) => String.fromCodePoint(Number(dec)))
        .replace(/&lt;/g, "<")
        .replace(/&gt;/g, ">")
        .replace(/&quot;/g, '"')
        .replace(/&apos;/g, "'")
        .replace(/&amp;/g, "&");
}

/**
 * @param {string} s
 * @returns {string}
 */
function collapse(s) {
    return decodeXml(s).replace(/\s+/g, " ").trim();
}

/**
 * Parse the arXiv API Atom feed into one record per entry. Minimal and dependency-free: it reads only
 * the fields the manifest uses.
 *
 * @param {string} xml
 * @returns {{ paperId: string, title: string, authors: string[], published: string }[]}
 * @throws {Error} When the feed reports an error entry (e.g. a malformed id).
 */
export function parseArxivAtom(xml) {
    const entries = [...xml.matchAll(/<entry>([\s\S]*?)<\/entry>/g)].map((m) => m[1]);
    return entries.map((entry) => {
        const field = (/** @type {string} */ tag) => entry.match(new RegExp(`<${tag}[^>]*>([\\s\\S]*?)</${tag}>`))?.[1] ?? "";
        const idUrl = collapse(field("id"));
        if (idUrl.includes("/api/errors")) {
            throw new Error(`arXiv API error: ${collapse(field("summary")) || idUrl}`);
        }
        const authors = [...entry.matchAll(/<author>\s*<name>([\s\S]*?)<\/name>/g)].map((m) => collapse(m[1]));
        return {
            paperId: idUrl.replace(/^https?:\/\/arxiv\.org\/abs\//, ""),
            title: collapse(field("title")),
            authors,
            published: collapse(field("published")),
        };
    });
}

/**
 * Apply refreshed metadata (title, first author, year of first submission) to the manifest in place.
 * @param {Manifest} manifest
 * @param {ReturnType<typeof parseArxivAtom>} entries
 * @param {Paper[]} requested - The papers that were asked for.
 * @returns {{ changes: { paperId: string, field: string, from: unknown, to: unknown }[], missing: string[] }}
 */
export function applyMetadata(manifest, entries, requested) {
    const byId = new Map(entries.map((e) => [e.paperId, e]));
    /** @type {{ paperId: string, field: string, from: unknown, to: unknown }[]} */
    const changes = [];
    /** @type {string[]} */
    const missing = [];
    for (const paper of requested) {
        const id = paperId(paper);
        const e = byId.get(id);
        if (!e) {
            missing.push(id);
            continue;
        }
        const year = Number(e.published.slice(0, 4));
        const updates = {
            title: e.title || paper.title,
            firstAuthor: e.authors[0] || paper.firstAuthor,
            year: Number.isInteger(year) && year > 1990 ? year : paper.year,
        };
        for (const [field, to] of Object.entries(updates)) {
            if (paper[field] !== to) {
                changes.push({paperId: id, field, from: paper[field], to});
                paper[field] = to;
            }
        }
    }
    return {changes, missing};
}

// ---------------------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------------------

const HELP = `Usage: npm run data:download -- [options]

  --reserves       also download the reserve papers
  --dry-run        no network: list what would be downloaded, skipped or verified
  --refresh-meta   first make ONE batched arXiv API call and update titles, first authors and years
  --meta-only      with --refresh-meta: update the metadata and stop (no PDF requests)
  -h, --help       show this help`;

/**
 * @typedef {object} RunDeps
 * @property {typeof fetch} [fetchImpl]
 * @property {(ms: number) => Promise<unknown>} [sleep]
 * @property {() => number} [now]
 * @property {() => number} [random]
 * @property {(bytes: Uint8Array) => Promise<number>} [countPages]
 * @property {string} [manifestPath]
 * @property {string} [pdfDir]
 * @property {(msg: string) => void} [log]
 */

/**
 * The CLI, with every side effect injectable (tests use a fake fetch, clock and temp folders).
 * One rate gate is shared by the metadata call and every PDF request.
 *
 * @param {string[]} argv - Arguments after the script name.
 * @param {RunDeps} [deps]
 * @returns {Promise<number>} Exit code: 0 when everything selected is verified, else 1.
 */
export async function run(argv, {
    fetchImpl = fetch,
    sleep = sleepMs,
    now = Date.now,
    random = Math.random,
    countPages = countPagesWithUnpdf,
    manifestPath = MANIFEST_PATH,
    pdfDir = PDF_DIR,
    log = console.log,
} = {}) {
    const {values} = parseArgs({
        args: argv,
        options: {
            reserves: {type: "boolean", default: false},
            "dry-run": {type: "boolean", default: false},
            "refresh-meta": {type: "boolean", default: false},
            "meta-only": {type: "boolean", default: false},
            help: {type: "boolean", short: "h", default: false},
        },
        strict: true,
    });
    if (values.help) {
        log(HELP);
        return 0;
    }
    if (values["meta-only"] && !values["refresh-meta"]) {
        throw new Error("--meta-only needs --refresh-meta");
    }

    const manifest = loadManifest(manifestPath);
    const includeReserves = values.reserves;
    const save = (/** @type {Manifest} */ m) => writeManifest(m, manifestPath);
    const relPdfDir = path.relative(PROJECT_ROOT, pdfDir) || pdfDir;

    if (values["dry-run"]) {
        const plan = planDownloads({manifest, includeReserves, pdfDir});
        for (const p of plan) log(`  ${p.action.padEnd(12)} ${p.shortName} (${p.paperId})`);
        const n = plan.filter((p) => p.action === "download").length;
        log(`\nDry run: ${n} download(s) would be made into ${relPdfDir}/ ` +
            `(${plan.length - n} already on disk). No network requests were made.` +
            (values["refresh-meta"] ? " --refresh-meta was skipped (it needs the network)." : ""));
        return 0;
    }

    const gate = createRateGate({minDelayMs: DOWNLOAD_MIN_DELAY_MS, jitterMs: DOWNLOAD_JITTER_MS, sleep, now, random});
    let exitCode = 0;

    if (values["refresh-meta"]) {
        const requested = manifest.papers; // corpus and reserves: still a single request
        log(`Refreshing metadata for ${requested.length} papers (1 arXiv API request)…`);
        let body;
        try {
            body = await fetchWithRetry(buildMetadataUrl(requested), {fetchImpl, gate, now, log, accept: "application/atom+xml"});
        } catch (err) {
            log(`Metadata refresh FAILED: ${err?.message ?? err}`);
            if (err instanceof HostBlockedError || values["meta-only"]) return 1;
            log("Continuing with the PDFs and the manifest as it is.\n");
            exitCode = 1;
        }
        if (body) {
            const {changes, missing} = applyMetadata(manifest, parseArxivAtom(new TextDecoder().decode(body)), requested);
            for (const c of changes) log(`  ${c.paperId} ${c.field}: ${JSON.stringify(c.from)} -> ${JSON.stringify(c.to)}`);
            if (missing.length > 0) log(`  Not returned by the API: ${missing.join(", ")}`);
            if (changes.length > 0) save(manifest);
            log(`Metadata: ${changes.length} change(s)${changes.length > 0 ? " written to the manifest" : ""}.`);
            if (missing.length > 0) exitCode = 1;
            if (values["meta-only"]) return exitCode;
            log("");
        }
    }

    const {outcomes, requests, blocked} = await downloadPapers({
        manifest, includeReserves, pdfDir, fetchImpl, sleep, now, random, countPages, gate, saveManifest: save, log,
    });
    const count = (/** @type {PaperOutcome["status"]} */ s) => outcomes.filter((o) => o.status === s).length;
    const notOk = outcomes.filter((o) => o.status === "failed" || o.status === "not-attempted");

    log(
        `\n${outcomes.length} papers: ${count("downloaded")} downloaded, ${count("skipped")} already verified, ` +
        `${count("adopted")} verified from disk, ${count("failed")} failed` +
        (count("not-attempted") > 0 ? `, ${count("not-attempted")} not attempted` : "") + `. ` +
        `Network requests this run: ${gate.count} (${requests} for PDFs). Files in ${relPdfDir}/ (gitignored).`
    );
    if (blocked) log(`STOPPED EARLY: ${blocked}`);
    if (notOk.length > 0) {
        log(`Not verified: ${notOk.map((o) => `${o.shortName} (${o.paperId})`).join(", ")}`);
        exitCode = 1;
    }
    return exitCode;
}

/** True when run as a script (not imported by tests). Real paths, so a symlinked checkout still runs main(). */
function isMainModule() {
    if (!process.argv[1]) return false;
    try {
        return fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url));
    } catch {
        return false;
    }
}
const isMain = isMainModule();
if (isMain) {
    run(process.argv.slice(2)).then((code) => {
        process.exitCode = code;
    }, (err) => {
        console.error(`download-papers: ${err?.message ?? err}`);
        process.exitCode = 1;
    });
}
