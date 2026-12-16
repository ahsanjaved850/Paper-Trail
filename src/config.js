import path from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";

// Every tunable value lives in this file (PRD §5.3). Modules import constants from here instead of
// hard-coding numbers, so an experiment is a config change, not a code change.
//
// Overrides: values marked "env override" can be changed from the shell for one run, e.g.
//   CHAT_MODEL=qwen3.5:4b-q4_K_M npm run ask -- "..."
// They are read from process.env when this module is imported. `.env` is for secrets only (env.js loads
// it lazily), so put overrides in the shell, not in `.env`.

/**
 * Read an override from the shell environment, falling back to a default.
 * @param {string} name
 * @param {string} fallback
 * @returns {string}
 */
function envString(name, fallback) {
    const value = process.env[name];
    return value && value.trim() !== "" ? value.trim() : fallback;
}

/**
 * Read a numeric override from the shell environment, falling back to a default.
 * @param {string} name
 * @param {number} fallback
 * @returns {number}
 */
function envNumber(name, fallback) {
    const raw = process.env[name];
    if (!raw || raw.trim() === "") return fallback;
    const value = Number(raw);
    if (!Number.isFinite(value)) {
        throw new Error(`Environment variable ${name} must be a number, got "${raw}".`);
    }
    return value;
}

// ---------------------------------------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------------------------------------
// Paths are resolved from this file's location, not from process.cwd(),
// so the scripts work no matter which folder you run them from.

/** Absolute path of the project root (the folder holding package.json and .env). */
export const PROJECT_ROOT = fileURLToPath(new URL("../", import.meta.url));

/** The 4 sample bios (the offline eval:bm25 fixture) live with the old demo in qdrant_demo/docs/. */
const DOCS_DIR = pathToFileURL(path.join(PROJECT_ROOT, "qdrant_demo", "docs") + path.sep);

/** `data/`: manifest and golden set are committed; pdfs/, text/ and chunks/ are gitignored (PRD C11). */
export const DATA_DIR = path.join(PROJECT_ROOT, "data");
export const MANIFEST_PATH = path.join(DATA_DIR, "papers.manifest.json");
export const PDF_DIR = path.join(DATA_DIR, "pdfs");
export const TEXT_DIR = path.join(DATA_DIR, "text"); // extracted, cleaned text per paper + _stats.json
export const CHUNKS_DIR = path.join(DATA_DIR, "chunks"); // optional chunk dumps for inspection
export const EVAL_DATA_DIR = path.join(DATA_DIR, "eval");
export const GOLDEN_VERSION = "v1";
export const GOLDEN_PATH = path.join(EVAL_DATA_DIR, `golden.${GOLDEN_VERSION}.json`);
/** The eval run refuses to start until this many golden questions are owner-approved (reviewed: true). */
export const GOLDEN_MIN_REVIEWED = 40;
/** `results/<runId>/`: summary.json, results.md, per_question.jsonl (committed; no chunk text). */
export const RESULTS_DIR = path.join(PROJECT_ROOT, "results");
/** `.cache/`: embed, gen, judge, rerank caches and the spend ledger (gitignored). */
export const CACHE_DIR = path.join(PROJECT_ROOT, ".cache");
export const SPEND_LEDGER_PATH = path.join(CACHE_DIR, "spend.jsonl");
/** Local model files (the reranker, downloaded by `npm run models:download`); gitignored through `.cache/`. */
export const MODELS_DIR = path.join(CACHE_DIR, "models");

/**
 * The 4 sample bios, used only by `npm run eval:bm25` (in-memory BM25, no Qdrant). The paper pipeline
 * indexes and searches the papers in data/papers.manifest.json instead.
 * - `id`: project-relative path with forward slashes, e.g. "qdrant_demo/docs/altman.txt": the BM25 payload's
 *   `filePath`.
 * - `path`: absolute path on this machine, used only to read the file.
 * - `title`: who or what the document is about. It is put in front of every chunk before embedding and
 *   BM25 ("Jason Statham — Personal life: ...") so chunks like "He holds a black belt in karate." still
 *   name their subject.
 *
 * @type {ReadonlyArray<{ id: string, path: string, title: string }>}
 */
export const DOCUMENTS = [
    { name: "jason.txt", title: "Jason Statham" },
    { name: "jordan.txt", title: "Michael Jordan" },
    { name: "musk.txt", title: "Elon Musk" },
    { name: "altman.txt", title: "Sam Altman" },
].map(({ name, title }) => ({
    id: `qdrant_demo/docs/${name}`,
    path: fileURLToPath(new URL(name, DOCS_DIR)),
    title,
}));

// ---------------------------------------------------------------------------------------------------------
// Qdrant
// ---------------------------------------------------------------------------------------------------------
/** Prefix of every paper collection (env override). */
export const COLLECTION_PREFIX = envString("COLLECTION_PREFIX", "rag_papers");
/** Points per Qdrant upsert request; each batch is retried once (PRD §10.2). */
export const QDRANT_UPSERT_BATCH = 256;
/**
 * Collections that are not ours and are never deleted (owner decision, 2026-12-16). `npm run qdrant:cleanup`
 * only ever considers names starting with `${COLLECTION_PREFIX}__`, and skips these even then.
 */
export const QDRANT_PROTECTED_COLLECTIONS = Object.freeze(["items", "testData"]);

/**
 * Short, stable slug for an embedding model, used in collection names.
 * text-embedding-3-small -> te3s, text-embedding-3-large -> te3l; anything else is lowercased with
 * non-alphanumerics replaced by "-".
 * @param {string} model
 * @returns {string}
 */
export function modelSlug(model) {
    const known = {"text-embedding-3-small": "te3s", "text-embedding-3-large": "te3l"};
    return known[model] ?? model.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
}

/**
 * Collection name for one (embedding model, dim, chunker, retrieval mode) combination (PRD §5.3):
 * `<prefix>__<modelSlug>_<dim>__<chunker>__<mode>`, e.g. `rag_papers__te3s_1536__section_v1__dense`.
 * A different model, dimension or chunker therefore never writes into an existing collection.
 * @param {{ model?: string, dim?: number, chunker?: string, mode?: "dense" | "hybrid" }} [opts]
 * @returns {string}
 */
export function collectionName({model = EMBEDDING_MODEL, dim = EMBEDDING_DIM, chunker = CHUNKER, mode = "dense"} = {}) {
    return `${COLLECTION_PREFIX}__${modelSlug(model)}_${dim}__${chunker}__${mode}`;
}

// ---------------------------------------------------------------------------------------------------------
// Embeddings (the only paid API)
// ---------------------------------------------------------------------------------------------------------
export const EMBEDDING_PROVIDER = envString("EMBEDDING_PROVIDER", "openai");
export const EMBEDDING_MODEL = envString("EMBEDDING_MODEL", "text-embedding-3-small");
export const EMBEDDING_DIM = 1536; // must match the Qdrant collection's vector size
/** API limit: at most 2048 inputs per request. */
export const EMBEDDING_MAX_INPUTS_PER_REQUEST = 2048;
/** API limit is 300k tokens per request; 250k leaves margin because our local token count can differ slightly. */
export const EMBEDDING_MAX_TOKENS_PER_REQUEST = 250_000;
/** API limit per single input for text-embedding-3-*. */
export const EMBEDDING_MAX_INPUT_TOKENS = 8192;

/**
 * USD per 1M input tokens. A model missing here is refused by the spend guard, never estimated as $0.
 * Source: OpenAI pricing page, checked 2026-12-15. Update here if prices change; no code change needed.
 */
export const EMBED_PRICE_PER_1M_USD = Object.freeze({
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
});
/** Spend cap per `npm run index` run: abort above this estimate unless --yes (env override). */
export const EMBED_MAX_USD = envNumber("EMBED_MAX_USD", 0.25);
/** Total paid spend for the day after which work stops and the owner is asked (PRD §10.5). */
export const SPEND_HARD_STOP_USD = 1.0;

// ---------------------------------------------------------------------------------------------------------
// Local LLMs (Ollama): answers, judge, query rewriting. $0.
// ---------------------------------------------------------------------------------------------------------
export const OLLAMA_HOST_DEFAULT = "http://127.0.0.1:11434";
/** Answer model. Measured 18.29 tok/s on the M4, memory pressure green (docs/STATUS.md, Step 0.3). */
export const CHAT_MODEL = envString("CHAT_MODEL", "qwen3.5:9b-q4_K_M");
/**
 * Judge model: a different family from CHAT_MODEL (less self-preference) and larger than it.
 * Measured 13.45 tok/s, memory pressure briefly yellow. Fallback below if it stays yellow in real runs.
 */
export const JUDGE_MODEL = envString("JUDGE_MODEL", "gemma4:12b-it-qat");
export const JUDGE_FALLBACK_MODEL = "gemma4:e4b-it-qat";
/** Ollama `think` flag. Off: thinking output is slow and can break JSON (PRD RK17). */
export const LLM_THINK = false;
/** Generation options for answers (PRD §5.3). num_ctx is explicit because Ollama's default may truncate. */
export const LLM_OPTIONS = Object.freeze({temperature: 0, seed: 42, num_ctx: 8192, num_predict: 512});
/**
 * Judge options (PRD §14.3). num_predict is higher: the judge lists claims with reasoning.
 * num_ctx 4096 (owner, 2026-12-16; was 8192 for the Step 1 baseline): the largest judge call in
 * 2026-12-16-test-19ebdbff was 2,799 prompt + 490 output tokens. A prompt that fills num_ctx gives judge_error,
 * never a score. Measured memory saving: under 100 MB (Gemma 4's sliding-window KV cache is small).
 */
export const JUDGE_OPTIONS = Object.freeze({temperature: 0, seed: 7, num_ctx: 4096, num_predict: 1024});
/** Per-call timeout; a timed-out eval item fails with an error instead of hanging the run. */
export const LLM_TIMEOUT_MS = 120_000;
/** How long Ollama keeps a model loaded after a call. Eval phases pass 0 to unload before switching models. */
export const OLLAMA_KEEP_ALIVE = "5m";
/** Invalid JSON from the model is retried this many times, then the item fails. */
export const LLM_JSON_RETRIES = 1;

/** The exact refusal the answer model must give, and the pipeline returns when nothing passes the thresholds. */
export const REFUSAL_SENTENCE = "I don't know based on the provided papers.";
/** Prompt versions: part of every cache key and results file, so a prompt change never reuses old outputs. */
export const ANSWER_PROMPT_VERSION = "answer.v1";
export const JUDGE_PROMPT_VERSION = "judge.v1";
/** Multi-query rewrite prompt (R4, Step 2 SHOULD): src/prompts/rewrite.v1.js. */
export const REWRITE_PROMPT_VERSION = "rewrite.v1";

// ---------------------------------------------------------------------------------------------------------
// Dataset download (arXiv)
// ---------------------------------------------------------------------------------------------------------
/** arXiv's host for programmatic access. Always download pinned versions: <id>v<N>. */
export const ARXIV_PDF_BASE_URL = "https://export.arxiv.org/pdf/";
export const ARXIV_API_URL = "https://export.arxiv.org/api/query";
/** arXiv ToU minimum is 1 request per 3 s on one connection; we wait at least 3.5 s plus random jitter. */
export const DOWNLOAD_MIN_DELAY_MS = 3500;
export const DOWNLOAD_JITTER_MS = 1500;
export const DOWNLOAD_MAX_RETRIES = 3;
/** Per-request timeout. A 40-page PDF is a few MB; 60 s is generous on a slow connection. */
export const DOWNLOAD_TIMEOUT_MS = 60_000;
/** If arXiv's Retry-After asks for a longer wait than this, the whole run stops (no further requests). */
export const DOWNLOAD_MAX_RETRY_AFTER_MS = 300_000;
/** Backoff before retry n (1-based) is base * 2^(n-1): 7 s, 14 s, 28 s. */
export const DOWNLOAD_BACKOFF_BASE_MS = 2 * DOWNLOAD_MIN_DELAY_MS;
/** Descriptive and generic: no personal name, email or account in requests to outside services. */
export const DOWNLOAD_USER_AGENT = "papertrail-dataset/1.0 (research corpus download; 1 request per 3.5 s)";

// ---------------------------------------------------------------------------------------------------------
// Paper chunking
// ---------------------------------------------------------------------------------------------------------
/** Chunker id and version: part of every chunkId hash and collection name (env override). */
export const CHUNKER = envString("CHUNKER", "section_v1");
/** References are always cut; appendices are kept (PRD Q5). */
export const KEEP_APPENDICES = true;

// Chunking (see chunkingDoc.js). Lengths are in characters of cleaned chunk text, without the title prefix.
// Starting values from the bio corpus; re-tune MIN/MAX for papers from `npm run ingest:stats` (B1).
export const HEADING_MAX_CHARS = 80; // a short line with no sentence-ending punctuation, at most this long, can be a section heading
export const CAPTION_MAX_CHARS = 220; // image captions can be longer than headings; longer lines are always kept as text
export const MAX_HEADER_LINES = 5; // more short lines than this in a row is a list or table, not headings
export const MIN_CHUNK_CHARS = 150; // smaller chunks are merged with a neighbour from the same section
export const MAX_CHUNK_CHARS = 1500; // larger chunks are split at line or sentence boundaries

// ---------------------------------------------------------------------------------------------------------
// Retrieval
// ---------------------------------------------------------------------------------------------------------
// Each retriever returns a generous candidate pool; RRF then keeps the FINAL_TOP_K best.
// A chunk that only one retriever ranks highly can still make the final list this way.

/**
 * Named retrieval config served by `ask` and the API (env override). Configs: R0, R1m, R2, R1q, R2n, R2-t, R3, R4.
 * R3 since Step 2 Wave C (owner's choice; test ablation results/ablation-2026-12-16/, run 2026-12-16-test-19ebdbff):
 * no significant difference from R2 on EvR@5 (0.601 vs 0.535, +0.066 [-0.066, 0.212]) or from R0; hit@5 0.875 vs 0.708
 * (+0.167 [0.042, 0.333]); answers faithfulness 1.000 vs 0.983 and correctness 0.648 vs 0.604 (no significant
 * difference), gold cited 87.5% vs 70.8%; refuses 3/6 unanswerable test questions before the LLM, 0 false refusals.
 * Cost: retrieval p50 2.2 s instead of 0.24 s and ~2 GB for the reranker. Was R2 (Step 1).
 */
export const RETRIEVAL_CONFIG = envString("RETRIEVAL_CONFIG", "R3"); // chosen on test, ablation-2026-12-16 (run 2026-12-16-test-19ebdbff)
/** RRF constant (Cormack et al. 2009): dampens the gap between rank 1 and rank 2. */
export const RRF_K = 60;
/** BM25 term-frequency saturation (k1) and length normalisation (b). */
export const BM25_K1 = 1.2;
export const BM25_B = 0.75;

export const DENSE_TOP_K = 20; // results from Qdrant vector search
// Minimum cosine similarity for a dense result. Tuned on dev, 2026-12-16-dev-tune-a063672d
// (results/2026-12-16-dev-tune-a063672d/tuning.md; dev split + 8 invented off-topic probes, never test):
//   - lowest best-gold-chunk cosine over the 8 answerable dev questions: 0.449 (q028);
//   - highest top cosine over the 7 off-topic probes: 0.278 (the World Cup probe, whose words are in the
//     corpus, reaches 0.308 and is left to the LLM's refusal).
// Every value from 0.20 to 0.43 gives the same dev metrics; 0.30 sits in the gap and stops every off-topic
// probe on the dense side. Was 0.25 (a guess from the bio corpus).
export const DENSE_SCORE_THRESHOLD = 0.30; // tuned on dev, 2026-12-16-dev-tune-a063672d
export const BM25_TOP_K = 20; // results from BM25 keyword search
// Minimum BM25 score for a keyword result (chunks scoring at or below it are dropped). Without it BM25
// returns any chunk that shares a single word with the query. Tuned on dev, 2026-12-16-dev-tune-a063672d
// (results/2026-12-16-dev-tune-a063672d/tuning.md; dev split + 8 invented off-topic probes, never test):
//   - 8.0 keeps every dev metric of R0, R1m and R2 at its threshold-free value; the first gold chunk lost
//     above it scores 8.17 (q028), then 8.36 / 8.70 (q027) and 10.16 (q011): secondary evidence spans of
//     multi-span questions;
//   - off-topic probes top out at 6.8-10.5, interleaved with those gold chunks, so no value both keeps every
//     dev gold chunk and stops every probe. At 8.0 the probes scoring 8.4, 8.6 and 10.5 still reach the LLM,
//     which refuses them (~10 s instead of ~1 s). The suggested 11 stopped all of them but cut 3 gold chunks
//     (R1m EvR@20 0.927 -> 0.708, R2 EvR@5 0.625 -> 0.594); owner chose 8.0 (2026-12-16).
// The margin to the nearest gold chunk is thin, and BM25 scores grow with query length: re-check when the
// corpus, chunker or golden set changes. Was 5.5 (bio corpus), which now lives on as LEGACY_BM25_MIN_SCORE.
// Set it to 0 to keep every chunk that matches a query word.
export const BM25_MIN_SCORE = 8.0; // tuned on dev, 2026-12-16-dev-tune-a063672d
/**
 * BM25 min score for the 4-bio fixture of `npm run eval:bm25` only (retrieveLegacyBM25). Calibrated on the
 * bios: every eval question's correct chunk scores >= 7.2, off-topic questions top out at 4.5-5.7, so 5.5
 * keeps hit@1 7/12 and hit@5 11/12. Kept apart from BM25_MIN_SCORE, which is tuned on the papers.
 */
export const LEGACY_BM25_MIN_SCORE = 5.5;
export const SPARSE_TOP_K = BM25_TOP_K; // name used by the PRD and the Step 2 Qdrant sparse retriever
export const FINAL_TOP_K = 5; // chunks kept after RRF and sent to the LLM
/** Length of the ranked list every config returns for metrics; only FINAL_TOP_K go to the LLM (PRD §8.2). */
export const EVAL_TOP_K = 20;

// ---------------------------------------------------------------------------------------------------------
// Step 2: native Qdrant hybrid search, reranker, multi-query (docs/STEP2_PLAN.md)
// ---------------------------------------------------------------------------------------------------------
/**
 * Client-side sparse vectors (PRD D10): the bm25Memory tokenizer and stemmer, fnv1a32 term hashing, BM25-TF
 * document values (BM25_K1, BM25_B, real average chunk length), query terms weighted 1; Qdrant's
 * `modifier: "idf"` supplies the IDF. Bump the version when any of that changes.
 */
export const SPARSE_ENCODER_VERSION = "bm25tf_fnv1a32_v1";
/** Collection with named `dense` + `sparse` vectors: rag_papers__te3s_1536__section_v1__hybrid. */
export const HYBRID_COLLECTION = collectionName({mode: "hybrid"});
/** Cross-encoder reranker (PRD D11): measured 1.47 s for 20 passages on this M4 (q8, 279 MB). Env override. */
export const RERANKER_MODEL = envString("RERANKER_MODEL", "Xenova/bge-reranker-base");
export const RERANKER_DTYPE = "q8";
/** R3 reranks the whole fused list (EVAL_TOP_K long), then sends the top FINAL_TOP_K to the LLM. */
export const RERANK_TOP_N = 20;
/**
 * R3 and R4 refuse without calling the LLM when the top rerank score (a raw logit) is below this. null = no threshold.
 * Tuned on dev in Step 2 Wave C (results/2026-12-16-dev-rerank-tune-7ca476f5/tuning.md; dev split + 8 invented
 * off-topic probes, never test): the lowest top score over the 8 answerable dev questions is 2.00 (q011), the
 * highest over the 7 off-topic probes is -4.90; -1.45 is the midpoint. Any value from -4.9 to 2.0 keeps every dev
 * metric; -1.45 refuses 7/7 probes and 1 of 2 unanswerable dev questions (q035, -3.44) before the LLM. The hard
 * probe ("2018 FIFA World Cup", 7.86: its words are in the corpus) is left to the LLM's refusal. Owner-chosen.
 * @type {number | null}
 */
export const RERANK_MIN_SCORE = -1.45; // tuned on dev, 2026-12-16-dev-rerank-tune-7ca476f5
/** R4: rewrites of the question generated by the answer model; retrieval runs on the original + these. */
export const MULTI_QUERY_N = 3;

// ---------------------------------------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------------------------------------
/** Cut-offs at which retrieval metrics are reported (PRD §14.2). */
export const EVAL_KS = Object.freeze([1, 5, 10, 20]);
/**
 * Graded relevance of a chunk to a gold evidence span (PRD §14.1): 2 if it covers >= REL_FULL_COVERAGE of
 * the span; 1 if it covers >= REL_PARTIAL_COVERAGE or >= REL_PARTIAL_MIN_CHARS characters; else 0.
 */
export const REL_FULL_COVERAGE = 0.9;
export const REL_PARTIAL_COVERAGE = 0.3;
export const REL_PARTIAL_MIN_CHARS = 80;
/** Golden-set evidence quotes: verbatim, 10-40 words (PRD §7.4, §8.1). */
export const EVIDENCE_QUOTE_MIN_WORDS = 10;
export const EVIDENCE_QUOTE_MAX_WORDS = 40;

// ---------------------------------------------------------------------------------------------------------
// HTTP API and web page (Step 3, STEP3_PLAN)
// ---------------------------------------------------------------------------------------------------------
/** Interface the API listens on (env override HOST). Local only by default (SYSTEM_DESIGN §12): no auth, no CORS. */
export const API_HOST = envString("HOST", "127.0.0.1");
/** Port the API listens on (env override PORT). */
export const API_PORT = envNumber("PORT", 3000);
if (!Number.isInteger(API_PORT) || API_PORT < 1 || API_PORT > 65535) {
    throw new Error(`Environment variable PORT must be an integer from 1 to 65535, got ${API_PORT}.`);
}
/** Longest question POST /api/ask accepts, in characters after trimming (PRD Step 3: 1-1,000). */
export const API_QUESTION_MAX_CHARS = 1000;
/** Largest request body the API accepts, in bytes (SYSTEM_DESIGN §8: 10 KB); bigger bodies get 413. */
export const API_BODY_LIMIT_BYTES = 10_240;
/** pino log level for the API (env override LOG_LEVEL): fatal, error, warn, info, debug, trace or silent. */
export const LOG_LEVEL = envString("LOG_LEVEL", "info");
/** Whether the per-query trace line includes the question text (env override LOG_QUESTIONS=true). Off by default. */
export const LOG_QUESTIONS = envString("LOG_QUESTIONS", "false").toLowerCase() === "true";
/** How long one /healthz check (Ollama, Qdrant) may take before it counts as "down". */
export const HEALTH_CHECK_TIMEOUT_MS = 3000;
/** The web page's static files, served at / by the API. */
export const PUBLIC_DIR = path.join(PROJECT_ROOT, "public");
