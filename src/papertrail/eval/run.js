// The eval runner (PRD §8, §14; SYSTEM_DESIGN §7). `npm run eval -- [options]`
//
//   --config <ids>     R0, R1m, R2, a comma list ("R0,R2") or "all" (default R2)
//   --split <split>    dev | test (required)
//   --phase <phase>    retrieve | generate | judge | all | tune. Without --phase: retrieve for every config
//                      given, then generate and judge for the ★ configs among them (GEN_JUDGE_CONFIGS, PRD §8.2).
//   --run-id <id>      results/<id>/ (default: <date>-<split>-<hash>, the hash of the golden sha256 and every
//                      config's configHash, so separate phase runs land in the same folder until a value changes)
//   --dense-threshold <x>, --bm25-min-score <x>   threshold overrides, dev split only (tuning experiments)
//
// Gate: every invocation first runs validateGolden() in full mode with minReviewed GOLDEN_MIN_REVIEWED and
// refuses to start if it fails, so unapproved or broken questions are never scored.
//
// Phases (each can run alone; one LLM in memory at a time):
//   retrieve  pipeline.retrieve() per question (dense configs: one cached, ledgered query embedding + a
//             Qdrant search). Graded relevance and retrieval metrics per answerable question.
//   generate  the real pipeline.ask() per question, replaying the stored retrieval (a replay Qdrant client
//             returns the stored dense hits; BM25 is recomputed locally and must give the same ranked list),
//             so only Ollama is called. Answers cached in .cache/gen.jsonl. The answer model is unloaded at the end.
//   judge     unloads every other model, then judge calls 1 and 2 (B2) on the stored answers, with the exact
//             context string the generator saw. Cached in .cache/judge.jsonl. The judge is unloaded at the end.
//   tune      dev only (refuses test): one threshold-free R2 retrieval per dev question and per invented
//             off-topic probe, then an exact offline sweep of (BM25_MIN_SCORE, DENSE_SCORE_THRESHOLD):
//             thresholds only filter a top-20 list, so filtering the raw lists equals re-running retrieval.
//             Writes results/<date>-dev-tune-<hash>/tuning.{json,md}.
//
// Output: results/<runId>/summary.json and per_question.jsonl (committed: chunk ids, scores, grades,
// answers and judge JSON, never chunk text or local paths). Phase files live in results/<runId>/tmp/
// (gitignored). `npm run report` renders results.md from summary.json.

import crypto from "node:crypto";
import {execFile} from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {promisify} from "node:util";
import {z} from "zod";
import {
    ANSWER_PROMPT_VERSION,
    CHUNKER,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    GOLDEN_MIN_REVIEWED,
    GOLDEN_PATH,
    GOLDEN_VERSION,
    JUDGE_MODEL,
    JUDGE_OPTIONS,
    JUDGE_PROMPT_VERSION,
    LLM_THINK,
    MANIFEST_PATH,
    PROJECT_ROOT,
    REFUSAL_SENTENCE,
    RESULTS_DIR,
    TEXT_DIR,
} from "../config.js";
import {cacheKey, openCache} from "../cache.js";
import {buildContext} from "../buildContext.js";
import {getOllamaHost} from "../env.js";
import {loadPapers, paperId as paperIdOf} from "../ingest/manifest.js";
import {normalizeText} from "../ingest/normalizeText.js";
import {RETRIEVAL_CONFIGS, ask, configHash, resolveConfig, retrieve} from "../pipeline.js";
import {loadPaperChunks} from "../prepareChunks.js";
import {getEmbeddingProvider} from "../providers/embedding/index.js";
import {createLLMProvider} from "../providers/llm/index.js";
import {buildBM25Index} from "../retrieval/bm25Memory.js";
import {rrf} from "../retrieval/rrf.js";
import {readLedger, summarizeSpend} from "../spendGuard.js";
import {judgeCorrectness} from "./judge/correctness.js";
import {judgeFaithfulness} from "./judge/faithfulness.js";
import {checkGeneration, contextGrades, summarizeGeneration, summarizeJudge} from "./metrics/generation.js";
import {scoreQuestion, summarizeRetrieval} from "./metrics/retrieval.js";
import {indexPaperText, resolveEvidence} from "./resolveEvidence.js";
import {corpusPaperIds, loadPaperTexts, validateGolden} from "./validateGolden.js";

/** @typedef {import("../types.js").GoldenItem} GoldenItem */
/** @typedef {import("../types.js").RankedResult} RankedResult */
/** @typedef {import("../types.js").ResolvedEvidence} ResolvedEvidence */
/** @typedef {import("../types.js").LLMProvider} LLMProvider */
/** @typedef {import("../pipeline.js").ResolvedConfig} ResolvedConfig */
/** @typedef {import("../retrieval/bm25Memory.js").BM25Index} BM25Index */

/** Configs that get generation and judge metrics in Step 1 (PRD §8.2 ★). Others need an explicit --phase. */
export const GEN_JUDGE_CONFIGS = Object.freeze(["R2"]);
export const PHASES = Object.freeze(["retrieve", "generate", "judge"]);
export const SUMMARY_SCHEMA = "papertrail.eval.summary/v1";
/** Seconds between memory-pressure samples during the generate and judge phases. */
const MEMORY_SAMPLE_MS = 5000;

/**
 * Off-topic questions invented for threshold tuning (never from the golden set, never test questions).
 * `hard: true` marks a probe whose words really occur in the corpus (RAG, RETRO and Atlas mention the 2018
 * World Cup), so no retrieval threshold is expected to stop it; the LLM's refusal handles it.
 */
export const OFF_TOPIC_PROBES = Object.freeze([
    {id: "p1", question: "How do I bake sourdough bread at home?", hard: false},
    {id: "p2", question: "What is a good recipe for Neapolitan pizza dough?", hard: false},
    {id: "p3", question: "How do I reset my iPhone to factory settings?", hard: false},
    {id: "p4", question: "What was Apple's stock price at the end of 2023?", hard: false},
    {id: "p5", question: "How many legs does a spider have?", hard: false},
    {id: "p6", question: "What is the best way to train a puppy to sit?", hard: false},
    {id: "p7", question: "How long should green tea be steeped?", hard: false},
    {id: "p8", question: "Who won the 2018 FIFA World Cup?", hard: true},
]);

/** Threshold grid for the tune phase (the bio-corpus values 5.5 / 0.25 included as the "before" row). */
export const TUNE_GRID = Object.freeze({
    bm25: Object.freeze([0, 5.5, 7, 8, 9, 10, 10.5, 11, 11.5, 12, 13, 14, 16]),
    dense: Object.freeze([0, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]),
});
/** Metrics the tune phase compares against the threshold-free baseline. */
const TUNE_METRICS = Object.freeze(["hit@1", "hit@5", "evidence_recall@5", "evidence_recall@20", "mrr@10", "ndcg@10"]);

// ---------------------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------------------

/** @param {string | Buffer} data */
function sha256(data) {
    return crypto.createHash("sha256").update(data).digest("hex");
}

/** Project-relative path with forward slashes (results files never hold absolute local paths). */
function rel(p) {
    return path.relative(PROJECT_ROOT, p).split(path.sep).join("/");
}

/** Local calendar date, YYYY-MM-DD. */
function localDate(d = new Date()) {
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

/**
 * Percentile by linear interpolation between closest ranks (numpy's default). null for no values.
 * @param {number[]} values
 * @param {number} p - 0..100
 * @returns {number | null}
 */
export function percentile(values, p) {
    const xs = values.filter((v) => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
    if (xs.length === 0) return null;
    const pos = (xs.length - 1) * (p / 100);
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo);
}

/** @param {number[]} xs */
function mean(xs) {
    const v = xs.filter((x) => typeof x === "number" && Number.isFinite(x));
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
}

/** @param {string} file @param {unknown[]} records */
function writeJsonl(file, records) {
    fs.mkdirSync(path.dirname(file), {recursive: true});
    fs.writeFileSync(file, records.map((r) => JSON.stringify(r)).join("\n") + (records.length ? "\n" : ""));
}

/** @param {string} file @returns {any[]} */
function readJsonlFile(file) {
    if (!fs.existsSync(file)) return [];
    return fs.readFileSync(file, "utf8").split("\n").filter((l) => l.trim() !== "").map((l) => JSON.parse(l));
}

/** @param {string} file @param {unknown} value */
function writeJson(file, value) {
    fs.mkdirSync(path.dirname(file), {recursive: true});
    fs.writeFileSync(file, JSON.stringify(value, null, 2) + "\n");
}

/** @param {string} file */
function readJson(file) {
    return fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : null;
}

/** Errors that would hit every item: stop the run instead of recording N identical failures. */
function isFatalLLMError(err) {
    const msg = err instanceof Error ? err.message : String(err);
    return msg.startsWith("Ollama not reachable at") || msg.includes("is not pulled on the Ollama server");
}

// ---------------------------------------------------------------------------------------------------------
// Golden gate
// ---------------------------------------------------------------------------------------------------------

/**
 * Validate the golden set in full mode with minReviewed GOLDEN_MIN_REVIEWED. Throws (the eval refuses to
 * start) unless it passes.
 * @param {{ goldenPath?: string, textDir?: string, manifestPath?: string }} [opts]
 * @returns {{ items: GoldenItem[], sha256: string, path: string, validation: ReturnType<typeof validateGolden> }}
 */
export function goldenGate({goldenPath = GOLDEN_PATH, textDir = TEXT_DIR, manifestPath = MANIFEST_PATH} = {}) {
    if (!fs.existsSync(goldenPath)) throw new Error(`eval refused to start: golden file not found: ${rel(goldenPath)}`);
    const raw = fs.readFileSync(goldenPath);
    const data = JSON.parse(raw.toString("utf8"));
    const {papers, missing} = loadPaperTexts(corpusPaperIds(manifestPath), textDir);
    const validation = validateGolden({data, papers, minReviewed: GOLDEN_MIN_REVIEWED, fileLabel: rel(goldenPath)});
    const errors = [...missing.map((f) => `missing paper text ${rel(f)} (run npm run ingest:stats)`), ...validation.errors];
    if (errors.length > 0 || !validation.ok) {
        const shown = errors.slice(0, 10).map((e) => `  - ${e}`).join("\n");
        throw new Error(`eval refused to start: golden set validation failed (minReviewed ${GOLDEN_MIN_REVIEWED}):\n${shown}${errors.length > 10 ? `\n  … ${errors.length - 10} more` : ""}`);
    }
    return {items: /** @type {GoldenItem[]} */ (data), sha256: sha256(raw), path: rel(goldenPath), validation};
}

// ---------------------------------------------------------------------------------------------------------
// Corpus: the same chunks every retriever sees, plus the text offsets relevance is graded against
// ---------------------------------------------------------------------------------------------------------

/**
 * @typedef {object} Corpus
 * @property {Map<string, any>} chunkMap - chunkId -> payload (PRD §5.2).
 * @property {any[]} payloads - Every chunk payload, for the IDCG pool.
 * @property {BM25Index} bm25Index
 * @property {Map<string, import("./resolveEvidence.js").IndexedPaperText>} texts - paperId -> indexed fullText.
 * @property {string[]} textMismatches - paperIds whose data/text/<id>.txt differs from the fresh cleaned text.
 */

/**
 * Parse every corpus paper once (loadPaperChunks, as `npm run index` does) and build the BM25 index from
 * the same chunks. Offline.
 * @returns {Promise<Corpus>}
 */
export async function loadCorpus({textDir = TEXT_DIR} = {}) {
    const chunkMap = new Map();
    const payloads = [];
    const all = [];
    const texts = new Map();
    const textMismatches = [];
    for (const paper of loadPapers()) {
        const {cleaned, chunks} = await loadPaperChunks(paper);
        const pid = paperIdOf(paper);
        texts.set(pid, indexPaperText(cleaned.fullText));
        const file = path.join(textDir, `${pid}.txt`);
        if (!fs.existsSync(file) || fs.readFileSync(file, "utf8") !== cleaned.fullText) textMismatches.push(pid);
        for (const c of chunks) {
            chunkMap.set(c.chunkId, c.payload);
            payloads.push(c.payload);
            all.push(c);
        }
    }
    return {chunkMap, payloads, bm25Index: buildBM25Index(all), texts, textMismatches};
}

/**
 * Resolve each question's evidence quotes against the fresh cleaned text (the offsets chunks carry).
 * @param {GoldenItem[]} items
 * @param {Corpus} corpus
 * @returns {Map<string, ResolvedEvidence[]>}
 */
export function resolveAllEvidence(items, corpus) {
    const out = new Map();
    for (const item of items) {
        const {resolved, failures} = resolveEvidence(item.evidence, (pid) => corpus.texts.get(pid) ?? null);
        if (failures.length > 0) {
            throw new Error(`${item.id}: ${failures.length} evidence quote(s) do not resolve in the cleaned text (${failures.map((f) => `${f.paperId}: ${f.reason}`).join("; ")})`);
        }
        out.set(item.id, resolved);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// Run folder and reproducibility
// ---------------------------------------------------------------------------------------------------------

/**
 * Default run id: <date>-<split>-<8 hex>, the hash covering the golden file and every config as resolved
 * with the current config.js values (and any overrides). R0 retrieval and a later R2 judge run therefore
 * share a folder, and any value change starts a new one.
 * @param {{ date: string, split: string, goldenSha: string, overrides?: object }} args
 */
export function defaultRunId({date, split, goldenSha, overrides = {}}) {
    const hashes = Object.keys(RETRIEVAL_CONFIGS).map((id) => resolveConfig(/** @type {any} */ ({id, ...overrides})));
    return `${date}-${split}-${cacheKey({goldenSha, configs: hashes}).slice(0, 8)}`;
}

/**
 * Reuse an existing folder with the same <split>-<hash> suffix (a later phase started on another day keeps
 * writing to the same run); otherwise use the dated id as is.
 * @param {string} datedId
 */
export function resolveRunId(datedId, resultsDir = RESULTS_DIR) {
    const suffix = datedId.slice(11); // after "YYYY-MM-DD-"
    if (!fs.existsSync(resultsDir)) return datedId;
    const existing = fs.readdirSync(resultsDir).filter((d) => /^\d{4}-\d{2}-\d{2}-/.test(d) && d.slice(11) === suffix).sort();
    return existing.length ? existing[existing.length - 1] : datedId;
}

/** @param {string} runId */
export function runPaths(runId, resultsDir = RESULTS_DIR) {
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(runId)) throw new Error(`Invalid run id "${runId}": letters, digits, ".", "_" and "-" only.`);
    const dir = path.join(resultsDir, runId);
    const tmp = path.join(dir, "tmp");
    return {
        dir,
        tmp,
        summary: path.join(dir, "summary.json"),
        perQuestion: path.join(dir, "per_question.jsonl"),
        phaseFile: (/** @type {string} */ phase, /** @type {string} */ cfg) => path.join(tmp, `${phase}.${cfg}.jsonl`),
        phaseMeta: (/** @type {string} */ phase, /** @type {string} */ cfg) => path.join(tmp, `${phase}.${cfg}.meta.json`),
        memoryFile: (/** @type {string} */ phase, /** @type {string} */ cfg) => path.join(tmp, `memory.${phase}.${cfg}.jsonl`),
    };
}

/** Local Ollama HTTP API (free, no network beyond localhost). */
export function ollamaApi(host = getOllamaHost()) {
    const call = async (route, body) => {
        const res = await fetch(`${host}${route}`, body ? {method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(body)} : {});
        if (!res.ok) throw new Error(`Ollama ${route} → HTTP ${res.status}`);
        return res.json();
    };
    return {
        host,
        version: async () => (await call("/api/version")).version,
        /** @returns {Promise<Record<string, string>>} tag -> digest */
        digests: async () => Object.fromEntries(((await call("/api/tags")).models ?? []).map((m) => [m.name ?? m.model, m.digest])),
        /** @returns {Promise<string[]>} loaded model tags */
        loaded: async () => ((await call("/api/ps")).models ?? []).map((m) => m.name ?? m.model),
        unload: async (model) => call("/api/generate", {model, keep_alive: 0}),
    };
}

/**
 * Unload every loaded model except `keep`, and check that none remains (one LLM in memory at a time).
 * @param {ReturnType<typeof ollamaApi>} api
 * @param {string | null} keep
 * @returns {Promise<string[]>} The models that were unloaded.
 */
async function unloadOthers(api, keep) {
    const unloaded = [];
    for (const model of await api.loaded()) {
        if (model === keep) continue;
        await api.unload(model);
        unloaded.push(model);
    }
    for (let i = 0; i < 20; i++) {
        const left = (await api.loaded()).filter((m) => m !== keep);
        if (left.length === 0) return unloaded;
        await new Promise((r) => setTimeout(r, 500));
    }
    throw new Error(`Could not unload ${(await api.loaded()).join(", ")} before loading ${keep}.`);
}

/** Versions and hardware for summary.json (PRD C6). No hostname, user name or path. */
async function environmentInfo(api) {
    let ollamaVersion = null;
    try {
        ollamaVersion = await api.version();
    } catch {
        ollamaVersion = null; // retrieve-only runs don't need Ollama
    }
    const unpdfPkg = readJson(path.join(PROJECT_ROOT, "node_modules", "unpdf", "package.json"));
    return {
        node: process.version,
        ollama: ollamaVersion,
        parser: {unpdf: unpdfPkg?.version ?? null},
        hardware: {cpu: os.cpus()[0]?.model ?? null, cores: os.cpus().length, memory_gb: Math.round(os.totalmem() / 2 ** 30), arch: os.arch(), platform: os.platform(), os_release: os.release()},
    };
}

// ---------------------------------------------------------------------------------------------------------
// Memory pressure (macOS): sampled during the LLM phases
// ---------------------------------------------------------------------------------------------------------

const execFileP = promisify(execFile);
const PRESSURE_NAMES = {1: "green", 2: "yellow", 4: "red"};

/** One sample: kernel pressure level (Activity Monitor's colour), free %, swap used. null off macOS. */
async function sampleMemory() {
    if (process.platform !== "darwin") return null;
    const run = async (cmd, args) => (await execFileP(cmd, args, {timeout: 4000})).stdout;
    const [level, mp, swap] = await Promise.all([
        run("sysctl", ["-n", "kern.memorystatus_vm_pressure_level"]).catch(() => ""),
        run("memory_pressure", ["-Q"]).catch(() => ""),
        run("sysctl", ["-n", "vm.swapusage"]).catch(() => ""),
    ]);
    const lvl = Number(level.trim());
    return {
        ts: new Date().toISOString(),
        level: PRESSURE_NAMES[lvl] ?? (level.trim() || null),
        free_pct: Number(/free percentage:\s*(\d+)%/.exec(mp)?.[1] ?? NaN),
        swap_used_mb: Number(/used = ([\d.]+)M/.exec(swap)?.[1] ?? NaN),
    };
}

/**
 * Start sampling memory every MEMORY_SAMPLE_MS into `file`; stop() returns a summary.
 * @param {string} file
 */
function startMemorySampler(file) {
    const samples = [];
    let stopped = false;
    let pending = Promise.resolve();
    const tick = () => {
        pending = sampleMemory().then((s) => {
            if (s) samples.push(s);
        }).catch(() => {});
    };
    tick();
    const timer = setInterval(() => {
        if (!stopped) tick();
    }, MEMORY_SAMPLE_MS);
    return {
        async stop() {
            stopped = true;
            clearInterval(timer);
            await pending;
            const end = await sampleMemory().catch(() => null);
            if (end) samples.push(end);
            writeJsonl(file, samples);
            return summarizeMemory(samples);
        },
    };
}

/** @param {{ level: string, free_pct: number, swap_used_mb: number }[]} samples */
export function summarizeMemory(samples) {
    if (samples.length === 0) return null;
    const count = (name) => samples.filter((s) => s.level === name).length;
    const worst = count("red") ? "red" : count("yellow") ? "yellow" : count("green") ? "green" : "unknown";
    const free = samples.map((s) => s.free_pct).filter(Number.isFinite);
    const swap = samples.map((s) => s.swap_used_mb).filter(Number.isFinite);
    return {
        samples: samples.length,
        interval_s: MEMORY_SAMPLE_MS / 1000,
        levels: {green: count("green"), yellow: count("yellow"), red: count("red")},
        worst,
        free_pct_min: free.length ? Math.min(...free) : null,
        free_pct_median: percentile(free, 50),
        swap_used_mb: swap.length ? {start: swap[0], max: Math.max(...swap), end: swap[swap.length - 1]} : null,
    };
}

// ---------------------------------------------------------------------------------------------------------
// LLM cache wrapper (PRD §14.7: key = model digest, full rendered prompt, options, prompt version)
// ---------------------------------------------------------------------------------------------------------

/**
 * Wrap an LLMProvider with a disk cache. Cached entries keep the originally measured timings.
 * @param {LLMProvider} provider
 * @param {{ cache: import("../cache.js").JsonlCache, digest: string, promptVersion: string, model: string, options: Record<string, number> }} opts
 */
export function cachedLLM(provider, {cache, digest, promptVersion, model, options}) {
    const stats = {hits: 0, misses: 0};
    /** @type {any} */
    let last = null;
    return {
        id: provider.id,
        model: provider.model,
        stats,
        lastResult: () => last,
        health: () => provider.health(),
        /** @param {import("../types.js").LLMRequest} req */
        async generate(req) {
            const format = req.format instanceof z.ZodType ? z.toJSONSchema(req.format) : (req.format ?? null);
            const key = cacheKey({
                digest,
                model: req.model ?? model,
                options: {...options, ...(req.options ?? {})},
                think: LLM_THINK,
                promptVersion,
                system: req.system,
                messages: req.messages,
                format,
            });
            const hit = cache.get(key);
            if (hit && typeof hit.text === "string") {
                stats.hits++;
                last = {...hit, cached: true};
                return last;
            }
            const result = await provider.generate(req);
            stats.misses++;
            cache.set(key, {text: result.text, model: result.model, usage: result.usage, timings: result.timings, measured_at: new Date().toISOString()});
            last = {...result, cached: false};
            return last;
        },
    };
}

// ---------------------------------------------------------------------------------------------------------
// Phase: retrieve
// ---------------------------------------------------------------------------------------------------------

/** Compact ranked entry for results files: ids, scores and grades, no chunk text. */
function compactRanked(ranked, spans) {
    return ranked.map((r, i) => ({
        rank: i + 1,
        chunkId: r.chunkId,
        paperId: r.payload?.paperId,
        section: r.payload?.section ?? "",
        pageStart: r.payload?.pageStart,
        pageEnd: r.payload?.pageEnd,
        score: r.score,
        g: spans.length ? contextGrades([r], spans)[0] : 0,
    }));
}

/**
 * Swap each result's payload for the local chunk's (the offsets the evidence was resolved against) and
 * check that a Qdrant payload agrees with it. A dense hit whose id or offsets are unknown locally means the
 * collection is stale: re-run `npm run index`.
 * @param {RankedResult[] | null} list
 * @param {Map<string, any>} chunkMap
 * @returns {RankedResult[] | null}
 */
export function toLocalPayloads(list, chunkMap) {
    if (!list) return null;
    return list.map((r) => {
        const local = chunkMap.get(r.chunkId);
        if (!local) throw new Error(`chunk ${r.chunkId} (from ${r.source ?? "retrieval"}) is not in the local chunk list: the Qdrant collection is stale, re-run npm run index`);
        const p = /** @type {any} */ (r.payload ?? {});
        if (p.paperId !== local.paperId || p.charStart !== local.charStart || p.charEnd !== local.charEnd || p.text !== local.text) {
            throw new Error(`chunk ${r.chunkId}: the Qdrant payload differs from the local chunk (paperId/offsets/text): the collection is stale, re-run npm run index`);
        }
        return {...r, payload: local};
    });
}

/** @param {RankedResult[] | null} list */
function compactList(list) {
    return list ? list.map((r) => ({chunkId: r.chunkId, score: r.score})) : null;
}

/**
 * Sum of ledger entries appended after `before` entries (the run's own query embeddings).
 * @param {number} before
 */
function ledgerDelta(before) {
    const {entries} = readLedger();
    const added = entries.slice(before);
    return {calls: added.length, paid_requests: added.filter((e) => e.inputs > 0).length, tokens: added.reduce((s, e) => s + e.tokens, 0), usd: added.reduce((s, e) => s + e.usd, 0)};
}

/**
 * Retrieval for one config over the given questions.
 * @param {object} args
 * @param {ResolvedConfig} args.cfg
 * @param {GoldenItem[]} args.items
 * @param {Corpus} args.corpus
 * @param {Map<string, ResolvedEvidence[]>} args.evidence
 * @param {string | null} [args.goldenSha] - Recorded in the meta, so stale phase files are never mixed in.
 * @param {(msg: string) => void} [args.log]
 */
export async function runRetrievePhase({cfg, items, corpus, evidence, goldenSha = null, log = console.log}) {
    const usesDense = cfg.retrievers.includes("dense");
    const embed = {new_tokens: 0, cached_tokens: 0, ledger: null};
    let ledgerBefore = 0;
    if (usesDense) {
        const embedder = getEmbeddingProvider();
        const questions = items.map((i) => i.question.trim());
        const missing = new Set(embedder.uncached(questions));
        for (const q of questions) {
            const t = embedder.countTokens(normalizeText(q));
            if (missing.has(q)) embed.new_tokens += t;
            else embed.cached_tokens += t;
        }
        ledgerBefore = readLedger().entries.length;
    }
    const started = new Date().toISOString();
    const records = [];
    for (const item of items) {
        const spans = evidence.get(item.id) ?? [];
        try {
            const raw = await retrieve(item.question, cfg, {bm25Index: corpus.bm25Index});
            const r = {...raw, ranked: toLocalPayloads(raw.ranked, corpus.chunkMap), lists: {dense: toLocalPayloads(raw.lists.dense, corpus.chunkMap), bm25: raw.lists.bm25}};
            const rec = {
                id: item.id,
                status: "ok",
                configHash: r.configHash,
                ranked: compactRanked(r.ranked, spans),
                lists: {dense: compactList(r.lists.dense), bm25: compactList(r.lists.bm25)},
                candidates: r.candidates,
                refused_before_llm: r.ranked.length === 0,
                timings_ms: r.timings_ms,
                tokens: r.tokens,
                metrics: null,
                relevant_in_collection: null,
            };
            if (item.answerable) {
                const scored = scoreQuestion({ranked: r.ranked, spans, collection: corpus.payloads});
                rec.metrics = scored.metrics;
                rec.relevant_in_collection = scored.relevantInCollection;
            }
            records.push(rec);
        } catch (err) {
            records.push({id: item.id, status: "error", error: err instanceof Error ? err.message : String(err)});
            log(`  ${cfg.id} ${item.id}: retrieval failed: ${err instanceof Error ? err.message : err}`);
        }
    }
    if (usesDense) embed.ledger = ledgerDelta(ledgerBefore);
    const failed = records.filter((r) => r.status !== "ok").length;
    if (failed === records.length && records.length > 0) {
        throw new Error(`${cfg.id}: retrieval failed for every question (first error: ${records[0].error})`);
    }
    return {records, meta: {phase: "retrieve", config: cfg, configHash: records.find((r) => r.configHash)?.configHash, golden_sha256: goldenSha, started_at: started, finished_at: new Date().toISOString(), failed, embed}};
}

// ---------------------------------------------------------------------------------------------------------
// Phase: generate (the real ask(), replaying the stored retrieval)
// ---------------------------------------------------------------------------------------------------------

/**
 * A QdrantLike that returns the stored dense hits of one question, with payloads from the local chunks.
 * @param {{ chunkId: string, score: number }[]} dense
 * @param {Map<string, any>} chunkMap
 */
function replayQdrant(dense, chunkMap) {
    return {
        async query() {
            return {
                points: (dense ?? []).map((d) => {
                    const payload = chunkMap.get(d.chunkId);
                    if (!payload) throw new Error(`replay: chunk ${d.chunkId} from the retrieve phase is not in the current chunk list (re-run --phase retrieve)`);
                    return {id: d.chunkId, score: d.score, payload};
                }),
            };
        },
    };
}

/** An EmbeddingProvider stand-in for the replay: the stored dense hits make the vector irrelevant. */
function replayEmbedder(tokens) {
    return {
        id: "replay",
        model: EMBEDDING_MODEL,
        dim: EMBEDDING_DIM,
        maxInputTokens: 0,
        embed: async (texts) => texts.map(() => new Array(EMBEDDING_DIM).fill(0)),
        estimateCost: () => ({model: EMBEDDING_MODEL, tokens: 0, usd: 0}),
        countTokens: () => tokens,
        uncached: () => [],
    };
}

/**
 * @param {object} args
 * @param {ResolvedConfig} args.cfg
 * @param {GoldenItem[]} args.items
 * @param {any[]} args.retrieved - The retrieve phase records of this config.
 * @param {Corpus} args.corpus
 * @param {Map<string, ResolvedEvidence[]>} args.evidence
 * @param {ReturnType<typeof ollamaApi>} args.api
 * @param {string} args.memoryFile
 * @param {LLMProvider} [args.provider] - Default: an Ollama provider for cfg.chatModel (tests inject a fake).
 * @param {import("../cache.js").JsonlCache} [args.cache] - Default: .cache/gen.jsonl.
 * @param {(msg: string) => void} [args.log]
 */
export async function runGeneratePhase({cfg, items, retrieved, corpus, evidence, api, memoryFile, provider, cache = openCache("gen"), log = console.log}) {
    const byId = new Map(retrieved.map((r) => [r.id, r]));
    const real = provider ?? createLLMProvider({model: cfg.chatModel, options: cfg.llmOptions});
    await real.health();
    const digest = (await api.digests())[cfg.chatModel] ?? null;
    const unloadedBefore = await unloadOthers(api, cfg.chatModel);
    const llm = cachedLLM(real, {cache, digest: digest ?? cfg.chatModel, promptVersion: ANSWER_PROMPT_VERSION, model: cfg.chatModel, options: cfg.llmOptions});
    const sampler = startMemorySampler(memoryFile);
    const started = new Date().toISOString();
    const records = [];
    let memory = null;
    try {
        for (const [i, item] of items.entries()) {
            const stored = byId.get(item.id);
            if (!stored || stored.status !== "ok") {
                records.push({id: item.id, status: "error", error: "no retrieval result for this question (retrieve phase failed or missing)"});
                continue;
            }
            try {
                const res = await ask(item.question, cfg, {
                    llm,
                    embedder: replayEmbedder(stored.tokens?.embed_query ?? 0),
                    qdrant: /** @type {any} */ (replayQdrant(stored.lists.dense, corpus.chunkMap)),
                    bm25Index: corpus.bm25Index,
                });
                const replayIds = res.ranked.map((r) => r.chunkId);
                const storedIds = stored.ranked.map((r) => r.chunkId);
                if (replayIds.join() !== storedIds.join()) throw new Error("replay mismatch: the ranked list differs from the retrieve phase");
                const top = res.ranked.slice(0, cfg.finalTopK);
                const spans = evidence.get(item.id) ?? [];
                const grades = res.trace.retrieval.llm_called ? contextGrades(top, spans) : [];
                const last = res.trace.retrieval.llm_called ? llm.lastResult() : null;
                const llmMs = last ? Math.max(0, (last.timings?.totalMs ?? 0) - (last.timings?.loadMs ?? 0)) : 0;
                const genRecord = {
                    answerable: item.answerable,
                    refused: res.refused,
                    citedNumbers: res.citations.map((c) => c.n),
                    invalidCitations: res.trace.retrieval.invalid_citations,
                    contextGrades: grades,
                    outputTokens: res.trace.retrieval.llm_called ? res.trace.tokens.output : null,
                };
                records.push({
                    id: item.id,
                    status: "ok",
                    answer: res.answer,
                    refused: res.refused,
                    llm_called: res.trace.retrieval.llm_called,
                    citations: res.citations.map((c) => ({n: c.n, chunkId: c.chunkId, paperId: c.paperId, section: c.section, pageStart: c.pageStart, pageEnd: c.pageEnd})),
                    invalid_citations: res.trace.retrieval.invalid_citations,
                    context: top.map((c, n) => ({n: n + 1, chunkId: c.chunkId, g: grades[n] ?? null})),
                    context_sha256: res.trace.retrieval.llm_called ? sha256(buildContext(top)) : null,
                    checks: checkGeneration({id: item.id, ...genRecord}),
                    gen_record: genRecord,
                    tokens: {prompt: res.trace.tokens.prompt, output: res.trace.tokens.output},
                    timings_ms: {
                        embed: stored.timings_ms.embed,
                        retrieve: stored.timings_ms.retrieve,
                        llm_load: last?.timings?.loadMs ?? 0,
                        llm_prefill: res.trace.timings_ms.llm_prefill,
                        llm_gen: res.trace.timings_ms.llm_gen,
                        e2e: Math.round(stored.timings_ms.embed + stored.timings_ms.retrieve + llmMs),
                    },
                    cached: last ? Boolean(last.cached) : null,
                    model: res.trace.models.chat,
                });
                log(`  ${cfg.id} ${item.id} [${i + 1}/${items.length}] ${res.refused ? "refused" : "answered"}${res.trace.retrieval.llm_called ? "" : " (no LLM call)"}${last?.cached ? " (cached)" : ""}`);
            } catch (err) {
                if (isFatalLLMError(err)) throw err;
                const code = /** @type {any} */ (err)?.code;
                records.push({id: item.id, status: "error", error: err instanceof Error ? err.message : String(err), code: code ?? null});
                log(`  ${cfg.id} ${item.id}: generation failed: ${err instanceof Error ? err.message : err}`);
            }
        }
    } finally {
        memory = await sampler.stop();
        await api.unload(cfg.chatModel).catch(() => {});
    }
    return {
        records,
        meta: {phase: "generate", configHash: retrieved.find((r) => r.configHash)?.configHash, model: cfg.chatModel, digest, started_at: started, finished_at: new Date().toISOString(), failed: records.filter((r) => r.status !== "ok").length, cache: llm.stats, unloaded_before: unloadedBefore, unloaded_after: true, memory},
    };
}

// ---------------------------------------------------------------------------------------------------------
// Phase: judge
// ---------------------------------------------------------------------------------------------------------

/**
 * @param {object} args
 * @param {ResolvedConfig} args.cfg
 * @param {GoldenItem[]} args.items
 * @param {any[]} args.generated - Generate phase records of this config.
 * @param {Corpus} args.corpus
 * @param {ReturnType<typeof ollamaApi>} args.api
 * @param {string} args.memoryFile
 * @param {LLMProvider} [args.provider] - Default: an Ollama provider for JUDGE_MODEL (tests inject a fake).
 * @param {import("../cache.js").JsonlCache} [args.cache] - Default: .cache/judge.jsonl.
 * @param {(msg: string) => void} [args.log]
 */
export async function runJudgePhase({cfg, items, generated, corpus, api, memoryFile, provider, cache = openCache("judge"), log = console.log}) {
    const byId = new Map(generated.map((g) => [g.id, g]));
    const unloadedBefore = await unloadOthers(api, JUDGE_MODEL);
    const real = provider ?? createLLMProvider({model: JUDGE_MODEL, options: JUDGE_OPTIONS});
    await real.health();
    const digest = (await api.digests())[JUDGE_MODEL] ?? null;
    const llm = cachedLLM(real, {cache, digest: digest ?? JUDGE_MODEL, promptVersion: JUDGE_PROMPT_VERSION, model: JUDGE_MODEL, options: JUDGE_OPTIONS});
    const sampler = startMemorySampler(memoryFile);
    const started = new Date().toISOString();
    const records = [];
    let memory = null;
    try {
        for (const [i, item] of items.entries()) {
            const gen = byId.get(item.id);
            if (!gen || gen.status !== "ok") {
                records.push({id: item.id, status: "error", error: "no generated answer for this question"});
                continue;
            }
            try {
                let context = "";
                if (gen.llm_called) {
                    const top = gen.context.map((c) => {
                        const payload = corpus.chunkMap.get(c.chunkId);
                        if (!payload) throw new Error(`${item.id}: context chunk ${c.chunkId} is not in the current chunk list`);
                        return {chunkId: c.chunkId, payload, score: 0};
                    });
                    context = buildContext(top);
                    if (sha256(context) !== gen.context_sha256) throw new Error(`${item.id}: rebuilt context differs from what the generator saw`);
                }
                const opts = {llm, model: JUDGE_MODEL, options: JUDGE_OPTIONS};
                const faithfulness = await judgeFaithfulness({question: item.question, context, answer: gen.answer, refused: gen.refused}, opts);
                const correctness = await judgeCorrectness({question: item.question, referenceAnswer: item.reference_answer, keyFacts: item.key_facts, answer: gen.answer, refused: gen.refused}, opts);
                records.push({id: item.id, status: "ok", faithfulness, correctness});
                const f = faithfulness.status === "ok" ? (faithfulness.faithfulness ?? "n/a (judge saw a refusal)") : faithfulness.status;
                const c = correctness.status === "ok" ? correctness.correctness : correctness.status;
                log(`  ${cfg.id} ${item.id} [${i + 1}/${items.length}] faithfulness ${typeof f === "number" ? f.toFixed(2) : f}, correctness ${typeof c === "number" ? c.toFixed(2) : c}`);
            } catch (err) {
                if (isFatalLLMError(err)) throw err;
                records.push({id: item.id, status: "error", error: err instanceof Error ? err.message : String(err), code: /** @type {any} */ (err)?.code ?? null});
                log(`  ${cfg.id} ${item.id}: judging failed (recorded, not scored): ${err instanceof Error ? err.message : err}`);
            }
        }
    } finally {
        memory = await sampler.stop();
        await api.unload(JUDGE_MODEL).catch(() => {});
    }
    return {
        records,
        meta: {phase: "judge", configHash: generated.find((g) => g.configHash)?.configHash ?? null, model: JUDGE_MODEL, digest, options: JUDGE_OPTIONS, started_at: started, finished_at: new Date().toISOString(), cache: llm.stats, unloaded_before: unloadedBefore, unloaded_after: true, memory},
    };
}

// ---------------------------------------------------------------------------------------------------------
// Summary and per_question.jsonl
// ---------------------------------------------------------------------------------------------------------

/**
 * Rebuild summary.json and per_question.jsonl from every phase file in the run folder.
 * @param {object} args
 * @param {string} args.runId
 * @param {ReturnType<typeof runPaths>} args.paths
 * @param {string} args.split
 * @param {GoldenItem[]} args.items - The split's questions.
 * @param {ReturnType<typeof goldenGate>} args.golden
 * @param {Corpus} args.corpus
 * @param {object} args.env
 */
export function buildSummary({runId, paths, split, items, golden, corpus, env}) {
    const previous = readJson(paths.summary);
    const configs = {};
    const perQuestion = [];
    for (const id of Object.keys(RETRIEVAL_CONFIGS)) {
        const rMeta = readJson(paths.phaseMeta("retrieve", id));
        if (!rMeta) continue;
        const ret = new Map(readJsonlFile(paths.phaseFile("retrieve", id)).map((r) => [r.id, r]));
        const gMeta = readJson(paths.phaseMeta("generate", id));
        if (rMeta.golden_sha256 !== golden.sha256) continue; // retrieval scored against another golden file: never mixed in
        const genFresh = gMeta && gMeta.configHash === rMeta.configHash && gMeta.retrieve_finished_at === rMeta.finished_at && gMeta.golden_sha256 === golden.sha256;
        const gen = new Map(genFresh ? readJsonlFile(paths.phaseFile("generate", id)).map((r) => [r.id, r]) : []);
        const jMeta = readJson(paths.phaseMeta("judge", id));
        const jud = new Map(jMeta && gen.size && jMeta.generate_finished_at === gMeta?.finished_at && jMeta.golden_sha256 === golden.sha256 ? readJsonlFile(paths.phaseFile("judge", id)).map((r) => [r.id, r]) : []);

        const retOk = items.map((i) => ({item: i, r: ret.get(i.id)})).filter(({r}) => r?.status === "ok");
        const retrieval = summarizeRetrieval(retOk.filter(({item}) => item.answerable).map(({item, r}) => ({type: item.type, answerable: true, metrics: r.metrics})));
        const latency = retOk.map(({r}) => r.timings_ms.embed + r.timings_ms.retrieve);
        const cfgSummary = {
            config: rMeta.config,
            config_hash: rMeta.configHash,
            retrieval: {
                ...retrieval,
                n_errors: items.length - retOk.length,
                refused_before_llm: {
                    answerable: retOk.filter(({item, r}) => item.answerable && r.refused_before_llm).length,
                    unanswerable: retOk.filter(({item, r}) => !item.answerable && r.refused_before_llm).length,
                    unanswerable_total: retOk.filter(({item}) => !item.answerable).length,
                },
                latency_ms: {p50: percentile(latency, 50), p95: percentile(latency, 95), note: "query embedding (cached after the first run) + search; BM25 index build excluded"},
                embed: rMeta.embed,
                ran_at: rMeta.finished_at,
            },
            generation: null,
            judge: null,
        };

        if (gen.size) {
            const okGen = items.map((i) => ({item: i, g: gen.get(i.id)})).filter(({g}) => g?.status === "ok");
            const det = summarizeGeneration(okGen.map(({item, g}) => ({id: item.id, type: item.type, ...g.gen_record})));
            const called = okGen.filter(({g}) => g.llm_called);
            cfgSummary.generation = {
                ...det,
                n_failed: items.length - okGen.length,
                failures: items.filter((i) => gen.get(i.id)?.status !== "ok").map((i) => ({id: i.id, error: gen.get(i.id)?.error ?? "missing"})),
                llm_calls: called.length,
                refusals_without_llm: okGen.length - called.length,
                e2e_ms: {p50: percentile(okGen.map(({g}) => g.timings_ms.e2e), 50), p95: percentile(okGen.map(({g}) => g.timings_ms.e2e), 95), note: "eval run, not the latency pass: embed + search + Ollama total minus model load; cached answers keep their measured time"},
                prompt_tokens_mean: mean(called.map(({g}) => g.tokens.prompt)),
                output_tokens_mean: mean(called.map(({g}) => g.tokens.output)),
                model: gMeta.model,
                digest: gMeta.digest,
                cache: gMeta.cache,
                memory: gMeta.memory,
                ran_at: gMeta.finished_at,
            };
        }
        if (jud.size) {
            const okJ = items.map((i) => jud.get(i.id)).filter((j) => j?.status === "ok");
            const js = summarizeJudge({faithfulness: okJ.map((j) => j.faithfulness), correctness: okJ.map((j) => j.correctness)});
            cfgSummary.judge = {
                ...js,
                judge_error_count: js.judge_errors.faithfulness + js.judge_errors.correctness,
                n_failed: items.length - okJ.length,
                model: jMeta.model,
                digest: jMeta.digest,
                options: jMeta.options,
                prompt_version: JUDGE_PROMPT_VERSION,
                cache: jMeta.cache,
                memory: jMeta.memory,
                unloaded_before: jMeta.unloaded_before,
                ran_at: jMeta.finished_at,
            };
        }
        configs[id] = cfgSummary;

        for (const item of items) {
            const r = ret.get(item.id);
            const g = gen.get(item.id);
            const j = jud.get(item.id);
            perQuestion.push({
                config: id,
                configHash: rMeta.configHash,
                id: item.id,
                split: item.split,
                type: item.type,
                difficulty: item.difficulty,
                answerable: item.answerable,
                question: item.question,
                retrieval: r ?? null,
                generation: g ? (({gen_record, ...rest}) => rest)(g) : null,
                judge: j ? {faithfulness: j.faithfulness, correctness: j.correctness} : null,
            });
        }
    }

    const answerable = items.filter((i) => i.answerable).length;
    const summary = {
        schema: SUMMARY_SCHEMA,
        run_id: runId,
        split,
        created_at: previous?.created_at ?? new Date().toISOString(),
        updated_at: new Date().toISOString(),
        n_ret: answerable,
        n_gen: items.length,
        golden: {
            version: GOLDEN_VERSION,
            path: golden.path,
            sha256: golden.sha256,
            questions_in_split: items.length,
            validation: {ok: golden.validation.ok, mode: golden.validation.mode, min_reviewed: GOLDEN_MIN_REVIEWED, errors: golden.validation.errors, warnings: golden.validation.warnings.length, stats: golden.validation.stats},
            text_mismatches: corpus.textMismatches,
        },
        configs,
        models: {
            chat: Object.values(configs).find((c) => c.generation)?.generation?.model ?? null,
            chat_digest: Object.values(configs).find((c) => c.generation)?.generation?.digest ?? null,
            judge: Object.values(configs).find((c) => c.judge)?.judge?.model ?? null,
            judge_digest: Object.values(configs).find((c) => c.judge)?.judge?.digest ?? null,
            embed: EMBEDDING_MODEL,
            embed_dim: EMBEDDING_DIM,
        },
        prompts: {answer: ANSWER_PROMPT_VERSION, judge: JUDGE_PROMPT_VERSION, refusal_sentence: REFUSAL_SENTENCE},
        chunker: CHUNKER,
        corpus_chunks: corpus.payloads.length,
        ...env,
        spend_total_usd: summarizeSpend().total.usd,
    };
    return {summary, perQuestion};
}

// ---------------------------------------------------------------------------------------------------------
// Phase: tune (dev only)
// ---------------------------------------------------------------------------------------------------------

/** Apply thresholds to raw lists exactly as the retrievers do (dense: score >= t, BM25: score > t). */
function applyThresholds(raw, bm25Min, denseMin, rrfK, topN) {
    const dense = raw.dense.filter((r) => r.score >= denseMin);
    const bm25 = raw.bm25.filter((r) => r.score > bm25Min);
    return {R0: dense.slice(0, topN), R1m: bm25.slice(0, topN), R2: rrf([dense, bm25], {k: rrfK, topN})};
}

/**
 * Exact threshold sweep on stored threshold-free lists.
 * @param {object} args
 * @param {{ id: string, answerable: boolean, kind: string, type?: string, raw: { dense: RankedResult[], bm25: RankedResult[] } }[]} args.rows
 * @param {Map<string, ResolvedEvidence[]>} args.evidence
 * @param {any[]} args.collection
 * @param {number} args.rrfK
 * @param {number} args.topN
 * @param {{ bm25: readonly number[], dense: readonly number[] }} [args.grid]
 */
export function sweepThresholds({rows, evidence, collection, rrfK, topN, grid = TUNE_GRID}) {
    const score = (ranked, id) => scoreQuestion({ranked, spans: evidence.get(id), collection}).metrics;
    const answerable = rows.filter((r) => r.answerable);
    const avg = (list, key) => mean(list.map((m) => m[key]));
    const evaluate = (bm25Min, denseMin) => {
        const per = rows.map((r) => ({r, lists: applyThresholds(r.raw, bm25Min, denseMin, rrfK, topN)}));
        const metrics = {};
        for (const cfg of ["R0", "R1m", "R2"]) {
            const ms = per.filter(({r}) => r.answerable).map(({r, lists}) => score(lists[cfg], r.id));
            metrics[cfg] = Object.fromEntries(TUNE_METRICS.map((k) => [k, avg(ms, k)]));
        }
        const refusedBy = (kind) => per.filter(({r, lists}) => r.kind === kind && lists.R2.length === 0).map(({r}) => r.id);
        return {
            bm25_min_score: bm25Min,
            dense_score_threshold: denseMin,
            metrics,
            refused_before_llm: {
                answerable_dev: refusedBy("answerable"),
                unanswerable_dev: refusedBy("unanswerable"),
                probes: refusedBy("probe"),
                hard_probes: refusedBy("hard_probe"),
            },
        };
    };
    const baseline = evaluate(0, 0);
    const out = [];
    for (const b of grid.bm25) {
        for (const d of grid.dense) {
            const row = evaluate(b, d);
            row.lost = ["R0", "R1m", "R2"].flatMap((cfg) => TUNE_METRICS.filter((k) => row.metrics[cfg][k] < baseline.metrics[cfg][k] - 1e-12).map((k) => ({config: cfg, metric: k, baseline: baseline.metrics[cfg][k], value: row.metrics[cfg][k]})));
            row.loses_dev_metric = row.lost.length > 0;
            row.r2_loses_dev_metric = TUNE_METRICS.some((k) => row.metrics.R2[k] < baseline.metrics.R2[k] - 1e-12);
            out.push(row);
        }
    }
    // Score gaps that bound each threshold (per retriever, on the raw lists).
    const gold = (list, id) => list.filter((r) => contextGrades([r], evidence.get(id))[0] > 0).map((r) => r.score);
    const gaps = {
        bm25: {
            best_gold_per_answerable: Object.fromEntries(answerable.map((r) => [r.id, gold(r.raw.bm25, r.id).length ? Math.max(...gold(r.raw.bm25, r.id)) : null])),
            top_per_probe: Object.fromEntries(rows.filter((r) => r.kind.endsWith("probe")).map((r) => [r.id, r.raw.bm25[0]?.score ?? null])),
            top_per_unanswerable_dev: Object.fromEntries(rows.filter((r) => r.kind === "unanswerable").map((r) => [r.id, r.raw.bm25[0]?.score ?? null])),
        },
        dense: {
            best_gold_per_answerable: Object.fromEntries(answerable.map((r) => [r.id, gold(r.raw.dense, r.id).length ? Math.max(...gold(r.raw.dense, r.id)) : null])),
            top_per_probe: Object.fromEntries(rows.filter((r) => r.kind.endsWith("probe")).map((r) => [r.id, r.raw.dense[0]?.score ?? null])),
            top_per_unanswerable_dev: Object.fromEntries(rows.filter((r) => r.kind === "unanswerable").map((r) => [r.id, r.raw.dense[0]?.score ?? null])),
        },
    };
    return {baseline, grid: out, gaps};
}

/** Markdown for tuning.md. */
function renderTuning(t) {
    const f = (x, d = 3) => (x === null || x === undefined ? "n/a" : Number(x).toFixed(d));
    const lines = [];
    lines.push(`# Threshold tuning on the dev split: ${t.run_id}`, "");
    lines.push(`Generated by \`npm run eval -- --phase tune --split dev\`. **Dev split only** (${t.n_answerable} answerable + ${t.n_unanswerable} unanswerable dev questions) plus ${t.probes.length} invented off-topic probes; no test question was retrieved.`, "");
    lines.push(`Method: one R2 retrieval per question with both thresholds off (dense top ${t.top_n}, BM25 top ${t.top_n}), then every grid pair applied offline. Thresholds only filter a top-${t.top_n} list, so this equals re-running retrieval. Golden ${t.golden.version} sha256 \`${t.golden.sha256.slice(0, 16)}…\`.`, "");
    lines.push(`Probes (not in the golden set): ${t.probes.map((p) => `${p.id} "${p.question}"${p.hard ? " (hard: its words occur in the corpus)" : ""}`).join("; ")}.`, "");
    lines.push("## Score gaps (raw lists)", "");
    lines.push("| | BM25 | Dense (cosine) |", "|---|---|---|");
    const minOf = (o) => {
        const v = Object.values(o).filter((x) => typeof x === "number");
        return v.length ? Math.min(...v) : null;
    };
    const maxOf = (o) => {
        const v = Object.values(o).filter((x) => typeof x === "number");
        return v.length ? Math.max(...v) : null;
    };
    lines.push(`| Lowest best-gold-chunk score over answerable dev questions | ${f(minOf(t.gaps.bm25.best_gold_per_answerable), 2)} | ${f(minOf(t.gaps.dense.best_gold_per_answerable))} |`);
    const easy = (o) => Object.fromEntries(Object.entries(o).filter(([id]) => !t.probes.find((p) => p.id === id)?.hard));
    lines.push(`| Highest top score over the ${t.probes.filter((p) => !p.hard).length} off-topic probes (hard probe excluded) | ${f(maxOf(easy(t.gaps.bm25.top_per_probe)), 2)} | ${f(maxOf(easy(t.gaps.dense.top_per_probe)))} |`);
    lines.push(`| Hard probe top score | ${f(maxOf(Object.fromEntries(Object.entries(t.gaps.bm25.top_per_probe).filter(([id]) => t.probes.find((p) => p.id === id)?.hard))), 2)} | ${f(maxOf(Object.fromEntries(Object.entries(t.gaps.dense.top_per_probe).filter(([id]) => t.probes.find((p) => p.id === id)?.hard))))} |`);
    lines.push(`| Unanswerable dev questions, top score | ${Object.entries(t.gaps.bm25.top_per_unanswerable_dev).map(([id, s]) => `${id} ${f(s, 2)}`).join(", ")} | ${Object.entries(t.gaps.dense.top_per_unanswerable_dev).map(([id, s]) => `${id} ${f(s)}`).join(", ")} |`, "");
    lines.push("Per answerable dev question, best gold chunk (BM25 / dense): " + Object.keys(t.gaps.bm25.best_gold_per_answerable).map((id) => `${id} ${f(t.gaps.bm25.best_gold_per_answerable[id], 2)} / ${f(t.gaps.dense.best_gold_per_answerable[id])}`).join("; ") + ".", "");
    lines.push("## Sweep", "");
    lines.push(`Baseline (both thresholds off): R2 hit@5 ${f(t.baseline.metrics.R2["hit@5"])}, EvRecall@5 ${f(t.baseline.metrics.R2["evidence_recall@5"])}, EvRecall@20 ${f(t.baseline.metrics.R2["evidence_recall@20"])}, MRR@10 ${f(t.baseline.metrics.R2["mrr@10"])}, nDCG@10 ${f(t.baseline.metrics.R2["ndcg@10"])}.`, "");
    lines.push("Refused before the LLM = R2 returns nothing (both retrievers empty). \"Loses\" = some dev metric of R0, R1m or R2 falls below the threshold-free baseline.", "");
    lines.push(`| BM25 min | Dense min | R2 hit@5 | R2 EvR@5 | R2 EvR@20 | R2 MRR@10 | R2 nDCG@10 | R0 EvR@20 | R1m EvR@20 | Probes refused (of ${t.probes.filter((p) => !p.hard).length}) | Hard probe refused | Unans. dev refused | Answerable dev refused | Loses |`);
    lines.push("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (const r of t.grid) {
        const m = r.metrics;
        const mark = r.bm25_min_score === t.chosen.bm25_min_score && r.dense_score_threshold === t.chosen.dense_score_threshold ? " **←**" : "";
        lines.push(`| ${r.bm25_min_score} | ${r.dense_score_threshold} | ${f(m.R2["hit@5"])} | ${f(m.R2["evidence_recall@5"])} | ${f(m.R2["evidence_recall@20"])} | ${f(m.R2["mrr@10"])} | ${f(m.R2["ndcg@10"])} | ${f(m.R0["evidence_recall@20"])} | ${f(m.R1m["evidence_recall@20"])} | ${r.refused_before_llm.probes.length} | ${r.refused_before_llm.hard_probes.length ? "yes" : "no"} | ${r.refused_before_llm.unanswerable_dev.length} | ${r.refused_before_llm.answerable_dev.length} | ${r.loses_dev_metric ? "yes" : "no"}${mark} |`);
    }
    lines.push("", `## Candidate`, "", `Checked pair: BM25_MIN_SCORE ${t.chosen.bm25_min_score}, DENSE_SCORE_THRESHOLD ${t.chosen.dense_score_threshold}: ${t.chosen.verdict}`, "");
    return lines.join("\n");
}

/**
 * The tune phase. Dev only.
 * @param {{ golden: ReturnType<typeof goldenGate>, items: GoldenItem[], corpus: Corpus, evidence: Map<string, ResolvedEvidence[]>, candidate: { bm25: number, dense: number }, log?: (msg: string) => void }} args
 */
export async function runTune({golden, items, corpus, evidence, candidate, log = console.log}) {
    if (items.some((i) => i.split !== "dev")) throw new Error("tune: only dev questions may be used for tuning (a test question was passed).");
    const cfg = resolveConfig({id: "R2", denseScoreThreshold: 0, bm25MinScore: 0});
    const questions = [
        ...items.map((i) => ({id: i.id, question: i.question, answerable: i.answerable, kind: i.answerable ? "answerable" : "unanswerable", type: i.type})),
        ...OFF_TOPIC_PROBES.map((p) => ({id: p.id, question: p.question, answerable: false, kind: p.hard ? "hard_probe" : "probe", type: "probe"})),
    ];
    const embedder = getEmbeddingProvider();
    const newQuestions = embedder.uncached(questions.map((q) => q.question.trim())).length;
    const ledgerBefore = readLedger().entries.length;
    const rows = [];
    for (const q of questions) {
        const r = await retrieve(q.question, cfg, {bm25Index: corpus.bm25Index});
        rows.push({...q, raw: {dense: toLocalPayloads(r.lists.dense, corpus.chunkMap) ?? [], bm25: r.lists.bm25 ?? []}});
    }
    const embedSpend = ledgerDelta(ledgerBefore);
    const sweep = sweepThresholds({rows, evidence, collection: corpus.payloads, rrfK: cfg.rrfK, topN: cfg.evalTopK});
    const chosenRow = sweep.grid.find((r) => r.bm25_min_score === candidate.bm25 && r.dense_score_threshold === candidate.dense)
        ?? sweepThresholds({rows, evidence, collection: corpus.payloads, rrfK: cfg.rrfK, topN: cfg.evalTopK, grid: {bm25: [candidate.bm25], dense: [candidate.dense]}}).grid[0];
    const easyProbes = OFF_TOPIC_PROBES.filter((p) => !p.hard).length;
    // Pass = lossless on dev (every metric of R0, R1m and R2 at its threshold-free value) and no answerable
    // dev question refused. Off-topic probes refused before the LLM are a latency bonus, reported, not
    // required: on this corpus no BM25 value both keeps every dev gold chunk and stops every probe
    // (owner decision 2026-12-16: keep the dev metrics; the LLM refuses the probes that get through).
    const probesRefused = chosenRow.refused_before_llm.probes.length;
    const ok = !chosenRow.loses_dev_metric && chosenRow.refused_before_llm.answerable_dev.length === 0;
    const verdict = ok
        ? `keeps every dev metric of R0, R1m and R2 at the threshold-free value and refuses no answerable dev question; ${probesRefused}/${easyProbes} off-topic probes are refused before the LLM (the rest reach the LLM, which must refuse them).`
        : `does NOT pass: lost dev metrics: ${(chosenRow.lost ?? []).map((l) => `${l.config} ${l.metric} ${l.baseline.toFixed(3)}→${l.value.toFixed(3)}`).join(", ") || "none"}; answerable dev refused: ${chosenRow.refused_before_llm.answerable_dev.join(", ") || "none"}; probes refused before the LLM ${probesRefused}/${easyProbes}.`;
    const runId = `${localDate()}-dev-tune-${cacheKey({goldenSha: golden.sha256, cfg: resolveConfig({id: "R2", denseScoreThreshold: 0, bm25MinScore: 0}), probes: OFF_TOPIC_PROBES, grid: TUNE_GRID}).slice(0, 8)}`;
    const result = {
        schema: "papertrail.eval.tuning/v1",
        run_id: runId,
        split: "dev",
        created_at: new Date().toISOString(),
        golden: {version: GOLDEN_VERSION, sha256: golden.sha256, path: golden.path, validation: {ok: golden.validation.ok, mode: golden.validation.mode, min_reviewed: GOLDEN_MIN_REVIEWED, stats: golden.validation.stats}, text_mismatches: corpus.textMismatches},
        config: cfg,
        config_hash: configHash(cfg),
        current_thresholds: {bm25_min_score: resolveConfig("R2").bm25MinScore, dense_score_threshold: resolveConfig("R2").denseScoreThreshold},
        chunker: CHUNKER,
        corpus_chunks: corpus.payloads.length,
        models: {embed: cfg.embedModel, embed_dim: cfg.embedDim},
        ...(await environmentInfo(ollamaApi())),
        n_answerable: items.filter((i) => i.answerable).length,
        n_unanswerable: items.filter((i) => !i.answerable).length,
        probes: OFF_TOPIC_PROBES,
        top_n: cfg.evalTopK,
        rrf_k: cfg.rrfK,
        embed: {new_questions: newQuestions, ledger: embedSpend},
        candidate,
        chosen: {bm25_min_score: candidate.bm25, dense_score_threshold: candidate.dense, passes: ok, verdict, row: chosenRow},
        baseline: sweep.baseline,
        gaps: sweep.gaps,
        grid: sweep.grid,
        raw: rows.map((r) => ({id: r.id, kind: r.kind, dense: compactList(r.raw.dense), bm25: compactList(r.raw.bm25)})),
    };
    const dir = path.join(RESULTS_DIR, runId);
    writeJson(path.join(dir, "tuning.json"), result);
    fs.writeFileSync(path.join(dir, "tuning.md"), renderTuning(result) + "\n");
    log(`tune: wrote ${rel(path.join(dir, "tuning.md"))}`);
    log(`tune: candidate BM25 ${candidate.bm25} / dense ${candidate.dense} ${verdict}`);
    return result;
}

// ---------------------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------------------

const USAGE = "Usage: npm run eval -- --split <dev|test> [--config <R0|R1m|R2|all|R0,R2>] [--phase retrieve|generate|judge|all|tune] [--run-id <id>] [--dense-threshold <x>] [--bm25-min-score <x>] [--candidate-bm25 <x> --candidate-dense <x>]";

/**
 * @param {string[]} argv
 */
export function parseArgs(argv) {
    const opts = {configs: ["R2"], split: null, phase: null, runId: null, overrides: {}, candidate: {bm25: 11, dense: 0.3}, help: false};
    const value = (i) => {
        const v = argv[i];
        if (v === undefined || v.startsWith("--")) throw new Error(`${argv[i - 1]} needs a value. ${USAGE}`);
        return v;
    };
    const num = (i) => {
        const v = Number(value(i));
        if (!Number.isFinite(v)) throw new Error(`${argv[i - 1]} needs a number. ${USAGE}`);
        return v;
    };
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        if (a === "--help" || a === "-h") opts.help = true;
        else if (a === "--config") {
            const v = value(++i);
            opts.configs = v === "all" ? Object.keys(RETRIEVAL_CONFIGS) : v.split(",").map((s) => s.trim()).filter(Boolean);
        } else if (a === "--split") opts.split = value(++i);
        else if (a === "--phase") opts.phase = value(++i);
        else if (a === "--run-id") opts.runId = value(++i);
        else if (a === "--dense-threshold") opts.overrides.denseScoreThreshold = num(++i);
        else if (a === "--bm25-min-score") opts.overrides.bm25MinScore = num(++i);
        else if (a === "--candidate-bm25") opts.candidate.bm25 = num(++i);
        else if (a === "--candidate-dense") opts.candidate.dense = num(++i);
        else throw new Error(`Unknown argument "${a}". ${USAGE}`);
    }
    if (opts.help) return opts;
    if (!["dev", "test"].includes(opts.split)) throw new Error(`--split must be dev or test. ${USAGE}`);
    if (opts.phase !== null && ![...PHASES, "all", "tune"].includes(opts.phase)) throw new Error(`Unknown --phase "${opts.phase}". ${USAGE}`);
    for (const id of opts.configs) {
        if (!Object.hasOwn(RETRIEVAL_CONFIGS, id)) throw new Error(`Unknown config "${id}". Available: ${Object.keys(RETRIEVAL_CONFIGS).join(", ")}, all.`);
    }
    if (opts.phase === "tune" && opts.split !== "dev") throw new Error("--phase tune runs on the dev split only: thresholds are never tuned on test.");
    if (Object.keys(opts.overrides).length > 0 && opts.split !== "dev") throw new Error("Threshold overrides are for tuning on the dev split only; test runs use the values in config.js.");
    return opts;
}

/**
 * Which phases to run for which configs.
 * @param {string[]} configs
 * @param {string | null} phase
 * @returns {{ phase: string, config: string }[]}
 */
export function planSteps(configs, phase) {
    const ordered = Object.keys(RETRIEVAL_CONFIGS).filter((id) => configs.includes(id));
    if (phase === null) {
        return [
            ...ordered.map((config) => ({phase: "retrieve", config})),
            ...ordered.filter((id) => GEN_JUDGE_CONFIGS.includes(id)).flatMap((config) => [{phase: "generate", config}, {phase: "judge", config}]),
        ];
    }
    const phases = phase === "all" ? PHASES : [phase];
    return phases.flatMap((p) => ordered.map((config) => ({phase: p, config})));
}

/**
 * CLI entry point. Returns the exit code.
 * @param {string[]} argv
 */
export async function main(argv) {
    const opts = parseArgs(argv);
    if (opts.help) {
        console.log(USAGE);
        return 0;
    }
    const golden = goldenGate();
    console.log(`eval: golden ${golden.path} PASS (full mode, ${golden.validation.stats.reviewed}/${golden.validation.stats.total} reviewed, minimum ${GOLDEN_MIN_REVIEWED}), sha256 ${golden.sha256.slice(0, 12)}…`);
    const items = golden.items.filter((i) => i.split === opts.split);
    console.log(`eval: loading the corpus (${CHUNKER})…`);
    const corpus = await loadCorpus();
    const evidence = resolveAllEvidence(items, corpus);
    console.log(`eval: ${corpus.payloads.length} chunks, ${items.length} ${opts.split} questions (${items.filter((i) => i.answerable).length} answerable)${corpus.textMismatches.length ? `; WARNING: data/text differs from the cleaned text for ${corpus.textMismatches.join(", ")}` : ""}`);

    if (opts.phase === "tune") {
        await runTune({golden, items, corpus, evidence, candidate: opts.candidate});
        return 0;
    }

    const runId = opts.runId ?? resolveRunId(defaultRunId({date: localDate(), split: opts.split, goldenSha: golden.sha256, overrides: opts.overrides}));
    const paths = runPaths(runId);
    const api = ollamaApi();
    console.log(`eval: run ${runId} → ${rel(paths.dir)}/`);

    for (const step of planSteps(opts.configs, opts.phase)) {
        const cfg = resolveConfig(/** @type {any} */ ({id: step.config, ...opts.overrides}));
        console.log(`eval: ${step.phase} ${cfg.id} (configHash ${configHash(cfg)})`);
        if (step.phase === "retrieve") {
            const {records, meta} = await runRetrievePhase({cfg, items, corpus, evidence, goldenSha: golden.sha256});
            writeJsonl(paths.phaseFile("retrieve", cfg.id), records);
            writeJson(paths.phaseMeta("retrieve", cfg.id), meta);
            console.log(`  ${records.length - meta.failed}/${records.length} retrieved${meta.embed.ledger ? `; query embeddings: ${meta.embed.new_tokens} new + ${meta.embed.cached_tokens} cached tokens, $${meta.embed.ledger.usd.toFixed(6)}` : ""}`);
        } else if (step.phase === "generate") {
            const rMeta = readJson(paths.phaseMeta("retrieve", cfg.id));
            if (!rMeta || rMeta.configHash !== configHash(cfg)) throw new Error(`generate ${cfg.id}: run --phase retrieve for this config first (run ${runId}).`);
            if (rMeta.golden_sha256 !== golden.sha256) throw new Error(`generate ${cfg.id}: the retrieve results were scored against another golden file; re-run --phase retrieve.`);
            const retrieved = readJsonlFile(paths.phaseFile("retrieve", cfg.id));
            const {records, meta} = await runGeneratePhase({cfg, items, retrieved, corpus, evidence, api, memoryFile: paths.memoryFile("generate", cfg.id)});
            writeJsonl(paths.phaseFile("generate", cfg.id), records.map((r) => ({...r, configHash: meta.configHash})));
            writeJson(paths.phaseMeta("generate", cfg.id), {...meta, retrieve_finished_at: rMeta.finished_at, golden_sha256: golden.sha256});
            console.log(`  ${records.length - meta.failed}/${records.length} answered; cache ${meta.cache.hits} hits / ${meta.cache.misses} new; ${cfg.chatModel} unloaded; memory worst ${meta.memory?.worst ?? "n/a"}`);
        } else if (step.phase === "judge") {
            const gMeta = readJson(paths.phaseMeta("generate", cfg.id));
            if (!gMeta || gMeta.configHash !== configHash(cfg)) throw new Error(`judge ${cfg.id}: run --phase generate for this config first (run ${runId}).`);
            const rMetaNow = readJson(paths.phaseMeta("retrieve", cfg.id));
            if (gMeta.golden_sha256 !== golden.sha256 || gMeta.retrieve_finished_at !== rMetaNow?.finished_at) throw new Error(`judge ${cfg.id}: the answers belong to an older retrieve run or golden file; re-run --phase generate.`);
            const generated = readJsonlFile(paths.phaseFile("generate", cfg.id));
            const {records, meta} = await runJudgePhase({cfg, items, generated, corpus, api, memoryFile: paths.memoryFile("judge", cfg.id)});
            writeJsonl(paths.phaseFile("judge", cfg.id), records);
            writeJson(paths.phaseMeta("judge", cfg.id), {...meta, configHash: gMeta.configHash, generate_finished_at: gMeta.finished_at, golden_sha256: golden.sha256});
            console.log(`  judged ${records.filter((r) => r.status === "ok").length}/${records.length}; cache ${meta.cache.hits} hits / ${meta.cache.misses} new; ${JUDGE_MODEL} unloaded; memory worst ${meta.memory?.worst ?? "n/a"}${meta.memory ? `, min free ${meta.memory.free_pct_min}%` : ""}`);
        }
        const {summary, perQuestion} = buildSummary({runId, paths, split: opts.split, items, golden, corpus, env: await environmentInfo(api)});
        writeJson(paths.summary, summary);
        writeJsonl(paths.perQuestion, perQuestion);
    }
    console.log(`eval: wrote ${rel(paths.summary)} and ${rel(paths.perQuestion)}. Render: npm run report -- --run ${runId}`);
    return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    main(process.argv.slice(2)).then((code) => {
        process.exitCode = code;
    }, (err) => {
        console.error(`eval failed: ${err instanceof Error ? err.message : String(err)}`);
        process.exitCode = 1;
    });
}
