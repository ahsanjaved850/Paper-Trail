#!/usr/bin/env node
// npm run index [-- --dry-run] [-- --yes] [-- --collection <name>]
//
// Manifest-driven indexing (SYSTEM_DESIGN §5): every corpus paper in data/papers.manifest.json goes
// loadPdf → cleanPdfText → chunkPaper → preparePaperChunks (loadPaperChunks, the same chunks the in-memory
// BM25 reads), is embedded through the EmbeddingProvider (cached, ledgered) and written to the Qdrant
// collection collectionName() (e.g. rag_papers__te3s_1536__section_v1__dense).
//
// --collection picks the target: the dense collection (the default, unchanged since Step 1) or
// HYBRID_COLLECTION (rag_papers__te3s_1536__section_v1__hybrid, Step 2). For the hybrid collection every chunk
// also gets a sparse BM25-TF vector (retrieval/sparseEncoder.js) from the same `searchText` that is embedded;
// all chunks are encoded together first, because the document values depend on the corpus' average chunk
// length. The dense vectors come from the same embedding cache, so moving to the hybrid collection makes no
// paid embedding request once the dense collection was indexed. --dry-run also prints the sparse stats
// (avgdl, vocabulary size, hash collisions).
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
import {EMBED_MAX_USD, HYBRID_COLLECTION, SPEND_LEDGER_PATH} from "./config.js";
import {loadPapers, paperId as paperIdOf} from "./ingest/manifest.js";
import {loadPaperChunks} from "./prepareChunks.js";
import {getEmbeddingProvider} from "./providers/embedding/index.js";
import {checkSpendCap, formatUsd, summarizeSpend} from "./spendGuard.js";
import {encodeDocuments} from "./retrieval/sparseEncoder.js";
import {collectionSpec, countPoints, describeError, ensureCollection, isHybrid, replacePaperPoints, toPoints} from "./store/qdrantStore.js";

/** @typedef {import("./types.js").Paper} Paper */
/** @typedef {import("./types.js").PreparedChunk} PreparedChunk */
/** @typedef {import("./types.js").EmbeddingProvider} EmbeddingProvider */
/** @typedef {import("./store/qdrantStore.js").QdrantLike} QdrantLike */
/** @typedef {import("./store/qdrantStore.js").CollectionSpec} CollectionSpec */
/** @typedef {import("./retrieval/sparseEncoder.js").EncodedDocuments} EncodedDocuments */
/** @typedef {import("./types.js").SparseVector} SparseVector */

const USAGE = "Usage: npm run index [-- --dry-run] [-- --yes] [-- --collection <name>]";

/**
 * @param {string[]} argv - process.argv.slice(2)
 * @returns {{ dryRun: boolean, yes: boolean, collection?: string }} `collection` only when --collection was given.
 */
export function parseArgs(argv) {
    /** @type {{ dryRun: boolean, yes: boolean, collection?: string }} */
    const opts = {dryRun: false, yes: false};
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (arg === "--dry-run") opts.dryRun = true;
        else if (arg === "--yes") opts.yes = true;
        else if (arg === "--collection" || arg.startsWith("--collection=")) {
            if (opts.collection !== undefined) throw new Error(`--collection was given twice. ${USAGE}`);
            const value = arg === "--collection" ? argv[++i] : arg.slice("--collection=".length);
            if (!value || value.startsWith("--")) throw new Error(`--collection needs a collection name. ${USAGE}`);
            opts.collection = value;
        } else throw new Error(`Unknown argument "${arg}". ${USAGE}`);
    }
    return opts;
}

/**
 * The spec for a collection name given on the command line: the dense collection or HYBRID_COLLECTION.
 * @param {string} name
 * @returns {CollectionSpec}
 * @throws {Error} For any other name (indexing never writes into a collection that is not ours).
 */
export function specForCollection(name) {
    const dense = collectionSpec();
    if (name === dense.name) return dense;
    if (name === HYBRID_COLLECTION) return collectionSpec({mode: "hybrid"});
    throw new Error(`Unknown collection "${name}". --collection accepts "${dense.name}" (dense, the default) or "${HYBRID_COLLECTION}" (hybrid).`);
}

/**
 * @param {number} n
 * @param {number} [digits]
 * @returns {string}
 */
function fmtNum(n, digits = 1) {
    return n.toLocaleString("en-US", {minimumFractionDigits: digits, maximumFractionDigits: digits});
}

/**
 * The sparse stats lines printed for a hybrid collection.
 * @param {EncodedDocuments} enc
 * @returns {string[]}
 */
export function sparseStatsLines(enc) {
    const lines = [
        `Sparse vectors (${enc.version}, k1 ${enc.params.k1}, b ${enc.params.b}): ${fmtInt(enc.chunks)} chunks, ${fmtInt(enc.totalTokens)} tokens, avgdl ${fmtNum(enc.avgdl, 2)} tokens per chunk.`,
        `Vocabulary: ${fmtInt(enc.vocabularySize)} terms. Hash collisions: ${fmtInt(enc.collisions)} term(s) share an fnv1a32 index with another term` +
            (enc.collisionGroups.length > 0 ? ` (${enc.collisionGroups.length} index(es); merged inside a chunk ${fmtInt(enc.mergedEntries)} time(s)).` : "."),
    ];
    for (const group of enc.collisionGroups.slice(0, 10)) lines.push(`  index ${group.index}: ${group.terms.join(", ")}`);
    if (enc.collisionGroups.length > 10) lines.push(`  … and ${enc.collisionGroups.length - 10} more.`);
    return lines;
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
 * @property {(chunks: PreparedChunk[]) => EncodedDocuments} [encodeSparse] - Default encodeDocuments (hybrid collections only).
 * @property {(paper: Paper) => Promise<{ chunks: PreparedChunk[] }>} [loadChunks] - Default loadPaperChunks.
 * @property {EmbeddingProvider} [embedder] - Default: the shared provider.
 * @property {QdrantLike} [qdrant] - Default: the shared lazy client (created only when writing).
 * @property {CollectionSpec} [spec] - Default: the spec of --collection (specForCollection), else collectionSpec(). Tests pass one; it wins over --collection.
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

    let spec;
    try {
        spec = deps.spec ?? (opts.collection !== undefined ? specForCollection(opts.collection) : collectionSpec());
    } catch (e) {
        error(e.message);
        return 1;
    }
    const hybrid = isHybrid(spec);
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
    log(`Indexing ${papers.length} papers into "${spec.name}" (${hybrid ? "hybrid: dense + sparse, " : ""}${spec.metadata.embeddingModel}, ${spec.dim}-d, chunker ${spec.metadata.chunker})${opts.dryRun ? " — dry run" : ""}.`);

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

    // 2b. Hybrid only: sparse vectors for every chunk at once (avgdl is a corpus statistic), offline.
    /** @type {Map<string, SparseVector> | null} */
    let sparseById = null;
    if (hybrid) {
        try {
            const allChunks = prepared.flatMap((p) => p.chunks);
            const enc = (deps.encodeSparse ?? encodeDocuments)(allChunks);
            if (enc.vectors.length !== allChunks.length) throw new Error(`the sparse encoder returned ${enc.vectors.length} vectors for ${allChunks.length} chunks`);
            sparseById = new Map(allChunks.map((c, i) => [c.chunkId, enc.vectors[i]]));
            for (const line of sparseStatsLines(enc)) log(line);
        } catch (e) {
            error(`Indexing failed: sparse encoding: ${e.message}`);
            return 1;
        }
    }

    if (opts.dryRun) {
        log("Dry run: no API call was made and nothing was written to Qdrant.");
        return failures.length > 0 ? 1 : 0;
    }
    if (!guard.allowed) return 1;
    if (hybrid && failures.length > 0) {
        // avgdl is a corpus statistic baked into every sparse value: writing the other papers with an avgdl over
        // fewer chunks would leave the collection with two normalisations (the failed papers' old points keep theirs).
        error(`Indexing failed: the hybrid collection needs every paper (the sparse values depend on the corpus' average chunk length); nothing was written. Fix ${failures.map((f) => f.paperId).join(", ")} and re-run.`);
        return 1;
    }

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
            const points = toPoints(chunks, vectors, sparseById ? chunks.map((c) => sparseById.get(c.chunkId)) : undefined);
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
