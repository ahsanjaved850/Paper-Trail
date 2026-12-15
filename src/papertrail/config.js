import path from "node:path";
import {fileURLToPath} from "node:url";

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
export const PROJECT_ROOT = fileURLToPath(new URL("../../", import.meta.url));

const DOCS_DIR = new URL("../docs/", import.meta.url);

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

/**
 * Documents to index and search.
 * - `id`: project-relative path with forward slashes, e.g. "src/docs/altman.txt". It is the same on
 *   every machine, so it is what we store as `filePath` in Qdrant and BM25 payloads, hash into point ids,
 *   and show in citations.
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
    id: `src/docs/${name}`,
    path: fileURLToPath(new URL(name, DOCS_DIR)),
    title,
}));

// ---------------------------------------------------------------------------------------------------------
// Qdrant
// ---------------------------------------------------------------------------------------------------------
/** LEGACY: collection used by the 4-bio baseline. C1 switches indexing and retrieval to collectionName(). */
export const COLLECTION_NAME = "papertrail";

/** Prefix of every paper collection (env override). */
export const COLLECTION_PREFIX = envString("COLLECTION_PREFIX", "rag_papers");
/** Points per Qdrant upsert request; each batch is retried once (PRD §10.2). */
export const QDRANT_UPSERT_BATCH = 256;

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
/** LEGACY: batch size used by createEmbeddings.js (deleted in C1). The provider uses the two limits below. */
export const EMBEDDING_BATCH_SIZE = 100;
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
/** Judge options (PRD §14.3). num_predict is higher: the judge lists claims with reasoning. */
export const JUDGE_OPTIONS = Object.freeze({temperature: 0, seed: 7, num_ctx: 8192, num_predict: 1024});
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

/** LEGACY: the paid OpenAI chat model used by generateResponse.js. C1 deletes both. */
export const LEGACY_OPENAI_CHAT_MODEL = "gpt-6-luna";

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

/** Named retrieval config served by `ask` and the API (env override). Step 1 configs: R0, R1m, R2. */
export const RETRIEVAL_CONFIG = envString("RETRIEVAL_CONFIG", "R2");
/** RRF constant (Cormack et al. 2009): dampens the gap between rank 1 and rank 2. */
export const RRF_K = 60;
/** BM25 term-frequency saturation (k1) and length normalisation (b). */
export const BM25_K1 = 1.2;
export const BM25_B = 0.75;

export const DENSE_TOP_K = 20; // results from Qdrant vector search
// Minimum cosine similarity for a dense result. With text-embedding-3-small, relevant passages often score
// only around 0.3-0.6, so a threshold of 0.5 could silently drop every result. 0.25 only removes clearly
// unrelated chunks. This is a conservative guess, not a measured value: log the scores Qdrant returns for
// real questions (relevant and off-topic) and tune it from those.
// To re-tune on the dev split in Step 1 (wave D).
export const DENSE_SCORE_THRESHOLD = 0.25;
export const BM25_TOP_K = 20; // results from BM25 keyword search
// Minimum BM25 score for a keyword result. Without it BM25 returns any chunk that shares a single word with
// the query, so "What is the capital of France?" got 10 "results" (via "Hydrazine Capital" and one mention of
// France). Calibrated on the 4-bio corpus:
//   - the correct chunk for each eval question scores 7.2 or more;
//   - off-topic questions mostly top out at 4.5-5.7 (France: 5.3), a few go higher ("Who won the 2018 FIFA
//     World Cup?": 6.8, because "won" and "2018" really are in the docs).
// The repo's `npm run eval:bm25` has 12 answerable and 3 off-topic questions (an earlier version of this
// comment said 12 off-topic). At 5.5, France returns nothing, 1 of the 3 off-topic questions still returns a
// result ("boiling point", 5.70), and no eval hit is lost. The gap is narrow and BM25 scores have no fixed
// scale (they change with the corpus and the query length). Calibrated on bios, not papers: re-tune on the
// dev split in Step 1 (wave D). Dense retrieval and the refusal rule still handle what slips through.
// Set it to 0 to keep every chunk that matches a query word.
export const BM25_MIN_SCORE = 5.5;
export const SPARSE_TOP_K = BM25_TOP_K; // name used by the PRD and the Step 2 Qdrant sparse retriever
export const FINAL_TOP_K = 5; // chunks kept after RRF and sent to the LLM
/** Length of the ranked list every config returns for metrics; only FINAL_TOP_K go to the LLM (PRD §8.2). */
export const EVAL_TOP_K = 20;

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
