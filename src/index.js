#!/usr/bin/env node
// npm run index [-- --dry-run] [-- --yes]
//
// Manifest-driven indexing (SYSTEM_DESIGN §5): every corpus paper in data/papers.manifest.json goes
// loadPdf → cleanPdfText → chunkPaper → preparePaperChunks (loadPaperChunks, the same chunks the in-memory
// BM25 reads), is embedded through the EmbeddingProvider (cached, ledgered) and written to the Qdrant
// collection collectionName() (e.g. rag_papers__te3s_1536__section_v1__dense).
//
// Spend guard (PRD C1): before anything is sent, the texts not yet in the embed cache are counted and
// priced. --dry-run prints that estimate and stops (no API call, no Qdrant call). Above EMBED_MAX_USD the
// run stops unless --yes. The daily hard stop (SPEND_HARD_STOP_USD) is enforced by the provider itself.
//
// Idempotent: point ids are content hashes, vectors come from the cache on a re-run, and each paper's old
// points are deleted before its new ones are written. A second run makes 0 embedding API requests,
// spends $0.00 and leaves the same point count.
//
// Exit code: 0 when every paper was indexed and the collection holds exactly one point per chunk; 1 otherwise.

import fs from "node:fs";
import {fileURLToPath} from "node:url";
import {getQdrant} from "./clients.js";
import {EMBED_MAX_USD, SPEND_LEDGER_PATH} from "./config.js";
import {loadPapers, paperId as paperIdOf} from "./ingest/manifest.js";
import {loadPaperChunks} from "./prepareChunks.js";
import {getEmbeddingProvider} from "./providers/embedding/index.js";
import {checkSpendCap, formatUsd, summarizeSpend} from "./spendGuard.js";
import {collectionSpec, countPoints, describeError, ensureCollection, replacePaperPoints, toPoints} from "./store/qdrantStore.js";

/** @typedef {import("./types.js").Paper} Paper */
/** @typedef {import("./types.js").PreparedChunk} PreparedChunk */
/** @typedef {import("./types.js").EmbeddingProvider} EmbeddingProvider */
/** @typedef {import("./store/qdrantStore.js").QdrantLike} QdrantLike */
/** @typedef {import("./store/qdrantStore.js").CollectionSpec} CollectionSpec */

const USAGE = "Usage: npm run index [-- --dry-run] [-- --yes]";

/**
 * @param {string[]} argv - process.argv.slice(2)
 * @returns {{ dryRun: boolean, yes: boolean }}
 */
export function parseArgs(argv) {
    const opts = {dryRun: false, yes: false};
    for (const arg of argv) {
        if (arg === "--dry-run") opts.dryRun = true;
        else if (arg === "--yes") opts.yes = true;
        else throw new Error(`Unknown argument "${arg}". ${USAGE}`);
    }
    return opts;
}

/**
 * @param {number} n
 * @returns {string}
 */
function fmtInt(n) {
    return n.toLocaleString("en-US");
}

/**
 * @typedef {object} IndexDeps
 * @property {Paper[]} [papers] - Default: the manifest's corpus papers.
 * @property {(paper: Paper) => Promise<{ chunks: PreparedChunk[] }>} [loadChunks] - Default loadPaperChunks.
 * @property {EmbeddingProvider} [embedder] - Default: the shared provider.
 * @property {QdrantLike} [qdrant] - Default: the shared lazy client (created only when writing).
 * @property {CollectionSpec} [spec] - Default collectionSpec().
 * @property {string} [ledgerPath] - Ledger to read before and after, to report this run's spend. Must be the embedder's.
 * @property {number} [maxUsd] - Default EMBED_MAX_USD.
 * @property {(line: string) => void} [log]
 * @property {(line: string) => void} [error]
 */

/**
 * @param {string[]} argv
 * @param {IndexDeps} [deps]
 * @returns {Promise<number>} Exit code.
 */
export async function run(argv, deps = {}) {
    const log = deps.log ?? console.log;
    const error = deps.error ?? console.error;
    let opts;
    try {
        opts = parseArgs(argv);
    } catch (e) {
        error(e.message);
        return 1;
    }

    const spec = deps.spec ?? collectionSpec();
    const ledgerPath = deps.ledgerPath ?? SPEND_LEDGER_PATH;
    const loadChunks = deps.loadChunks ?? ((paper) => loadPaperChunks(paper));
    let papers;
    let embedder;
    try {
        papers = deps.papers ?? loadPapers();
        embedder = deps.embedder ?? getEmbeddingProvider();
    } catch (e) {
        error(`Indexing failed: ${e.message}`);
        return 1;
    }
    log(`Indexing ${papers.length} papers into "${spec.name}" (${spec.metadata.embeddingModel}, ${spec.dim}-d, chunker ${spec.metadata.chunker})${opts.dryRun ? " — dry run" : ""}.`);

    // 1. Chunk every paper (offline). A paper that fails is reported and skipped.
    /** @type {Array<{ paper: Paper, paperId: string, chunks: PreparedChunk[] }>} */
    const prepared = [];
    /** @type {Array<{ paperId: string, error: string }>} */
    const failures = [];
    for (const paper of papers) {
        const id = paperIdOf(paper);
        try {
            const {chunks} = await loadChunks(paper);
            if (chunks.length === 0) throw new Error("no chunks (empty text?)");
            prepared.push({paper, paperId: id, chunks});
        } catch (e) {
            failures.push({paperId: id, error: e.message});
            error(`  ${id} (${paper.shortName}): chunking failed: ${e.message}`);
        }
    }
    const chunkCount = prepared.reduce((sum, p) => sum + p.chunks.length, 0);
    if (chunkCount === 0) {
        error("Indexing failed: no chunks to index. Are the PDFs in data/pdfs/? Run `npm run data:download`.");
        return 1;
    }

    // 2. Estimate: everything (comparable to `npm run ingest:stats`), then only what is not cached yet.
    let allEst;
    let payEst;
    let toPay;
    try {
        const allTexts = prepared.flatMap((p) => p.chunks.map((c) => c.searchText));
        allEst = embedder.estimateCost(allTexts);
        toPay = [...new Set(embedder.uncached(allTexts))];
        payEst = toPay.length > 0 ? embedder.estimateCost(toPay) : {tokens: 0, usd: 0};
    } catch (e) {
        error(`Indexing failed: ${e.message}`);
        return 1;
    }
    log(`Chunks: ${fmtInt(chunkCount)} from ${prepared.length} papers. Embedding input: ${fmtInt(allEst.tokens)} tokens ≈ ${formatUsd(allEst.usd)} if nothing were cached.`);
    log(`Not cached: ${fmtInt(toPay.length)} texts, ${fmtInt(payEst.tokens)} tokens, est ${formatUsd(payEst.usd)} (only these are sent).`);
    const guard = checkSpendCap(payEst, {maxUsd: deps.maxUsd ?? EMBED_MAX_USD, yes: opts.yes});
    log(guard.message);

    if (opts.dryRun) {
        log("Dry run: no API call was made and nothing was written to Qdrant.");
        return failures.length > 0 ? 1 : 0;
    }
    if (!guard.allowed) return 1;

    // 3. Collection first: a config mismatch or bad credentials stop the run before anything is paid for.
    const before = summarizeSpend({ledgerPath}).total;
    /** @type {QdrantLike} */
    let qdrant;
    try {
        qdrant = deps.qdrant ?? getQdrant();
        const {created, pointsCount} = await ensureCollection({spec, client: qdrant});
        log(created ? `Created collection "${spec.name}".` : `Reusing collection "${spec.name}" (${fmtInt(pointsCount)} points, config checked).`);
    } catch (e) {
        error(`Indexing failed: ${describeError(e)}`);
        return 1;
    }

    // 4. Per paper: embed (cache first), then delete its old points and upsert the new ones.
    let indexedChunks = 0;
    for (const {paper, paperId, chunks} of prepared) {
        try {
            const vectors = await embedder.embed(chunks.map((c) => c.searchText), {caller: "index"});
            const points = toPoints(chunks, vectors);
            const {batches} = await replacePaperPoints({paperId, points, name: spec.name, client: qdrant});
            const stored = await countPoints({name: spec.name, paperId, client: qdrant});
            if (stored !== chunks.length) throw new Error(`Qdrant holds ${stored} points for this paper, expected ${chunks.length}`);
            indexedChunks += chunks.length;
            log(`  ${paperId.padEnd(14)} ${paper.shortName.padEnd(18)} ${String(chunks.length).padStart(4)} points (${batches} batch${batches === 1 ? "" : "es"})`);
        } catch (e) {
            failures.push({paperId, error: describeError(e)});
            error(`  ${paperId} (${paper.shortName}): failed: ${describeError(e)}`);
        }
    }

    // 5. Report: points vs chunks, and what this run cost (ledger delta).
    let total = -1;
    try {
        total = await countPoints({name: spec.name, client: qdrant});
    } catch (e) {
        error(`Could not count the collection's points: ${describeError(e)}`);
    }
    const after = summarizeSpend({ledgerPath}).total;
    const requests = after.requests - before.requests;
    const spent = Math.max(0, after.usd - before.usd);
    log(`Embedding API requests this run: ${requests}, ${fmtInt(after.tokens - before.tokens)} tokens, spent ${formatUsd(spent)}. Ledger: ${ledgerPath} (\`npm run spend\`).`);
    log(`Collection "${spec.name}": ${total < 0 ? "unknown" : fmtInt(total)} points; chunks indexed this run: ${fmtInt(indexedChunks)} of ${fmtInt(chunkCount)}.`);

    let ok = failures.length === 0;
    if (total !== chunkCount) {
        ok = false;
        const chunkFailed = failures.filter((f) => !prepared.some((p) => p.paperId === f.paperId)).map((f) => f.paperId);
        if (total > chunkCount && chunkFailed.length > 0) {
            error(`Point count (${total}) is above the chunk count (${chunkCount}): it can include earlier points of the paper(s) that failed to chunk (${chunkFailed.join(", ")}). Fix those and re-run.`);
        } else if (total > chunkCount) {
            error(`Point count (${total}) is above the chunk count (${chunkCount}): the collection holds points of papers no longer in the manifest. Delete the collection and re-index.`);
        } else {
            error(`Point count (${total}) differs from the chunk count (${chunkCount}).`);
        }
    }
    if (failures.length > 0) {
        error(`${failures.length} paper(s) failed: ${failures.map((f) => f.paperId).join(", ")}. Fix the error and run again (re-runs are idempotent).`);
    }
    if (ok) log(`Indexed all ${prepared.length} papers: points = chunks = ${fmtInt(chunkCount)}.`);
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
    process.exitCode = await run(process.argv.slice(2));
}
