import fs from "node:fs";
import path from "node:path";
import {MODELS_DIR, RERANKER_DTYPE, RERANKER_MODEL} from "../../config.js";

// RerankerProvider backed by @huggingface/transformers (PRD D11): a local cross-encoder, by default
// Xenova/bge-reranker-base quantised to q8, run on the CPU through onnxruntime-node. Free and offline once the
// model files are in MODELS_DIR (`npm run models:download` puts them there).
//
// SCORE SCALE: rerank() returns RAW LOGITS, not sigmoid probabilities. bge-reranker-base has one output
// label and no activation, so each score is an unbounded real number (relevant pairs are usually > 0,
// unrelated ones well below 0). Higher means more relevant. RERANK_MIN_SCORE is tuned on this logit scale.
// To read a score as a 0–1 value, apply sigmoid() below: it is monotonic, so it never changes the order,
// but a threshold must be converted with it (or with logit()) when switching scales.
//
// Network: the provider loads with `local_files_only` (and the library's `env.allowRemoteModels = false`) by
// default, so a missing model fails fast with a hint, with no request at all, instead of starting a ~280 MB
// download in the middle of a query or an eval. Only models-download.js passes `allowDownload: true`.
//
// The library is imported lazily, inside the loader, so importing this module costs nothing and needs no
// model: the pipeline can import it for configs that never rerank.

/** The scale of the numbers rerank() returns (see the header). */
export const RERANK_SCORE_SCALE = "logit";

/** Error code on the error thrown when the model files cannot be loaded. */
export const RERANKER_LOAD_FAILED = "RERANKER_LOAD_FAILED";
/** Code on the loader's error (the `cause` of a RERANKER_LOAD_FAILED) when model files are not on disk. */
export const RERANKER_MODEL_MISSING = "RERANKER_MODEL_MISSING";

/** Logistic function: maps a rerank logit to (0, 1). Monotonic, so it preserves the ranking. */
export function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
}

/** Inverse of sigmoid(): converts a 0–1 threshold to the logit scale rerank() uses. */
export function logit(p) {
    return Math.log(p / (1 - p));
}

/**
 * What a loader returns: a tokenizer callable on (texts, {text_pair, padding, truncation}) and a model
 * callable on its output that resolves to `{logits}` with `dims` [n, 1] (or [n]) and numeric `data`.
 * @typedef {object} LoadedReranker
 * @property {(texts: string[], opts: object) => any} tokenizer
 * @property {(inputs: any) => Promise<{logits: {data: ArrayLike<number | bigint>, dims: number[]}}>} model
 */

/**
 * @typedef {object} LoaderOptions
 * @property {string} model
 * @property {string} dtype
 * @property {string} cacheDir
 * @property {boolean} localFilesOnly
 * @property {((progress: any) => void) | undefined} [onProgress]
 */

/** File-name suffix of the ONNX weights for each dtype (transformers.js DEFAULT_DTYPE_SUFFIX_MAPPING). */
const DTYPE_SUFFIX = Object.freeze({
    fp32: "", fp16: "_fp16", q8: "_quantized", int8: "_int8", uint8: "_uint8", q4: "_q4", bnb4: "_bnb4", q4f16: "_q4f16",
});

/**
 * Where the library caches a model: <cacheDir>/<org>/<name>/...
 * @param {string} cacheDir
 * @param {string} model
 */
export function modelDir(cacheDir, model) {
    return path.join(cacheDir, ...model.split("/"));
}

/**
 * The files a local load of a sequence-classification model needs, relative to modelDir(). An unknown dtype
 * only skips the weights check (the library then reports its own error).
 * @param {string} dtype
 * @returns {string[]}
 */
export function requiredModelFiles(dtype) {
    const files = ["config.json", "tokenizer.json", "tokenizer_config.json"];
    if (Object.hasOwn(DTYPE_SUFFIX, dtype)) files.push(path.join("onnx", `model${DTYPE_SUFFIX[dtype]}.onnx`));
    return files;
}

/**
 * The required files that are not in the cache folder (an empty list means a local load can start).
 * @param {{model: string, dtype: string, cacheDir: string}} opts
 * @returns {string[]}
 */
export function missingModelFiles({model, dtype, cacheDir}) {
    const dir = modelDir(cacheDir, model);
    return requiredModelFiles(dtype).filter((f) => !fs.existsSync(path.join(dir, f)));
}

/** Loads run one at a time: each sets process-global library settings (see below) for its own options. */
/** @type {Promise<unknown>} */
let loadQueue = Promise.resolve();

/**
 * The real loader: AutoTokenizer + AutoModelForSequenceClassification from @huggingface/transformers.
 * `lib` is injectable so tests can check the options without the package or the model.
 *
 * A local-only load first checks the model files with fs and throws a plain "not found" error when any is
 * missing, before the library is called. This matters: transformers.js 4.3.2 memoizes "tokenizer_config.json
 * does not exist" for the rest of the process, so once it has looked for a missing model, that process can no
 * longer load it, even after `npm run models:download` (and the error it gives is an obscure TypeError).
 *
 * @param {LoaderOptions} opts
 * @param {any} [lib] - The @huggingface/transformers module (imported lazily when omitted).
 * @returns {Promise<LoadedReranker>}
 */
export function loadTransformersReranker(opts, lib) {
    const run = loadQueue.then(() => loadNow(opts, lib));
    loadQueue = run.catch(() => {});
    return run;
}

/** @param {LoaderOptions} opts @param {any} [lib] @returns {Promise<LoadedReranker>} */
async function loadNow({model, dtype, cacheDir, localFilesOnly, onProgress}, lib) {
    if (localFilesOnly) {
        const missing = missingModelFiles({model, dtype, cacheDir});
        if (missing.length) {
            const err = new Error(`model files not found in ${modelDir(cacheDir, model)}: ${missing.join(", ")}`);
            /** @type {any} */ (err).code = RERANKER_MODEL_MISSING;
            throw err;
        }
    }
    const hf = lib ?? (await import("@huggingface/transformers"));
    // The per-call options are not enough in 4.3.2: AutoTokenizer first checks for tokenizer_config.json
    // through get_file_metadata(model, file, {}), which ignores cache_dir and local_files_only. Without the
    // two globals below it sends a HEAD request to huggingface.co on every load, and offline it decides the
    // tokenizer files do not exist even when they are in cacheDir. This process uses the library for the
    // reranker only, so setting them here is safe; loads are queued (loadQueue) and each sets them again for
    // its own options, so two providers with different options never race on them.
    if (hf.env) {
        hf.env.cacheDir = cacheDir;
        hf.env.allowRemoteModels = !localFilesOnly;
    }
    const common = {
        cache_dir: cacheDir,
        local_files_only: localFilesOnly,
        ...(onProgress ? {progress_callback: onProgress} : {}),
    };
    const tokenizer = await hf.AutoTokenizer.from_pretrained(model, common);
    const net = await hf.AutoModelForSequenceClassification.from_pretrained(model, {...common, dtype});
    return {tokenizer, model: net};
}

/**
 * Turn the model's logits tensor into one plain number per passage.
 * @param {{data: ArrayLike<number | bigint>, dims: number[]} | undefined} logits
 * @param {number} n - Expected number of scores.
 * @returns {number[]}
 */
export function logitsToScores(logits, n) {
    if (!logits || !logits.data || !Array.isArray(logits.dims)) {
        throw new Error("Reranker output has no logits tensor.");
    }
    const {dims, data} = logits;
    const ok = (dims.length === 2 && dims[0] === n && dims[1] === 1) || (dims.length === 1 && dims[0] === n);
    if (!ok || data.length !== n) {
        throw new Error(`Reranker returned logits of shape [${dims.join(", ")}]; expected [${n}, 1].`);
    }
    const scores = Array.from(data, Number);
    const bad = scores.findIndex((s) => !Number.isFinite(s));
    if (bad !== -1) throw new Error(`Reranker returned a non-finite score (${scores[bad]}) for passage ${bad}.`);
    return scores;
}

/**
 * Create a cross-encoder RerankerProvider. The model loads lazily, once, on the first warmup() or rerank()
 * call; concurrent first calls share that one load, and a failed load is retried on the next call. That
 * includes a missing model: the loader checks the files before calling the library, so a long-running
 * process can load the model once `npm run models:download` has run, without a restart.
 *
 * @param {{
 *   model?: string,
 *   dtype?: string,
 *   cacheDir?: string,
 *   allowDownload?: boolean,
 *   onProgress?: (progress: any) => void,
 *   loader?: (opts: LoaderOptions) => Promise<LoadedReranker>,
 * }} [opts]
 *   - `allowDownload`: false (default) loads only from `cacheDir`; true lets the library fetch missing files
 *     from Hugging Face (network; models-download.js only).
 *   - `onProgress`: download/load progress events from the library (models-download.js prints them).
 *   - `loader`: replaces the real loader (tests use a fake model).
 * @returns {import("../../types.js").RerankerProvider}
 */
export function createTransformersReranker({
    model = RERANKER_MODEL,
    dtype = RERANKER_DTYPE,
    cacheDir = MODELS_DIR,
    allowDownload = false,
    onProgress,
    loader = loadTransformersReranker,
} = {}) {
    /** @type {Promise<LoadedReranker> | null} */
    let loading = null;

    function load() {
        if (!loading) {
            loading = loader({model, dtype, cacheDir, localFilesOnly: !allowDownload, onProgress}).catch((err) => {
                loading = null; // let the next call try again
                const missing = /** @type {any} */ (err)?.code === RERANKER_MODEL_MISSING;
                const hint = missing
                    ? " Run `npm run models:download` first (it downloads the model)."
                    : allowDownload ? "" : ` If the files are damaged, delete ${modelDir(cacheDir, model)} and run`
                        + " `npm run models:download` again.";
                const reason = err instanceof Error ? err.message : String(err);
                const wrapped = new Error(
                    `Reranker ${model} (${dtype}) could not be loaded from ${cacheDir}: ${reason}.${hint}`,
                    {cause: err},
                );
                /** @type {any} */ (wrapped).code = RERANKER_LOAD_FAILED;
                throw wrapped;
            });
        }
        return loading;
    }

    return {
        id: `${model}:${dtype}`,
        model,
        dtype,

        async warmup() {
            await load();
        },

        /**
         * Score every (query, passage) pair in one batch.
         * @param {string} query
         * @param {string[]} passages
         * @returns {Promise<number[]>} Raw logits (RERANK_SCORE_SCALE), one per passage, in input order.
         */
        async rerank(query, passages) {
            if (typeof query !== "string" || query.trim() === "") {
                throw new TypeError("rerank(query, passages): query must be a non-empty string.");
            }
            if (!Array.isArray(passages) || passages.some((p) => typeof p !== "string")) {
                throw new TypeError("rerank(query, passages): passages must be an array of strings.");
            }
            if (passages.length === 0) return [];
            const {tokenizer, model: net} = await load();
            // XLM-R encodes each pair as <s> query </s></s> passage </s>. Padding goes to the longest pair in the
            // batch; truncation caps at the tokenizer's model_max_length (512, from tokenizer_config.json, which
            // the loader requires). transformers.js truncates by cutting the end of the combined ids (the closing
            // </s> included), not Python's "longest_first"; with chunks <= 1,500 chars that is rare.
            const inputs = tokenizer(passages.map(() => query), {text_pair: passages, padding: true, truncation: true});
            const output = await net(inputs);
            return logitsToScores(output?.logits, passages.length);
        },
    };
}
