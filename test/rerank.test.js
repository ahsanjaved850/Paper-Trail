import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterEach, describe, expect, it, vi} from "vitest";
import {MODELS_DIR, RERANKER_DTYPE, RERANKER_MODEL} from "../src/config.js";
import {
    RERANKER_LOAD_FAILED,
    RERANKER_MODEL_MISSING,
    RERANK_SCORE_SCALE,
    createTransformersReranker,
    loadTransformersReranker,
    logit,
    logitsToScores,
    missingModelFiles,
    modelDir,
    requiredModelFiles,
    sigmoid,
} from "../src/providers/rerank/transformers.js";
import {createReranker, getReranker, resetRerankerForTests} from "../src/providers/rerank/index.js";
import {
    dirSize,
    percentile,
    pickPassages,
    summarizeLatencies,
} from "../scripts/models-download.js";

// Unit tests use a fake tokenizer and model (no package load, no model files). One test loads the real
// library offline to prove a missing model fails without a network request. The last block loads the real
// model from MODELS_DIR and runs only with RUN_INTEGRATION=1 (free and local, after `npm run models:download`).

/**
 * A fake cross-encoder: the score of a pair is the number of query words found in the passage, minus 2,
 * so it behaves like a logit (can be negative). Records every tokenizer call.
 * @param {{dims?: number[]}} [opts] - Override the logits shape.
 */
function fakeLoaded({dims} = {}) {
    const calls = [];
    const tokenizer = vi.fn((texts, opts) => {
        calls.push({texts, opts});
        return {texts, pairs: opts.text_pair};
    });
    const model = vi.fn(async ({texts, pairs}) => {
        const scores = pairs.map((p, i) => {
            const words = texts[i].toLowerCase().split(/\W+/).filter(Boolean);
            return words.filter((w) => p.toLowerCase().includes(w)).length - 2;
        });
        return {logits: {data: Float32Array.from(scores), dims: dims ?? [scores.length, 1]}};
    });
    return {tokenizer, model, calls};
}

function fakeLoader(loaded = fakeLoaded()) {
    return {loaded, loader: vi.fn(async (_opts) => loaded)};
}

/** A fake @huggingface/transformers module that records from_pretrained calls. */
function fakeLib(env) {
    return {
        ...(env ? {env} : {}),
        AutoTokenizer: {from_pretrained: vi.fn(async (_id, _opts) => "tok")},
        AutoModelForSequenceClassification: {from_pretrained: vi.fn(async (_id, _opts) => "net")},
    };
}

/** Temp cache folders created by withModelFiles(), removed after each test. */
const tempDirs = [];

/**
 * A temp cache folder holding (empty) model files for `model`, as the library lays them out.
 * @param {string} model
 * @param {string[]} [files] - Relative paths; defaults to every file a q8 load needs.
 */
function withModelFiles(model, files = requiredModelFiles("q8")) {
    const cacheDir = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-models-"));
    tempDirs.push(cacheDir);
    for (const f of files) {
        const file = path.join(modelDir(cacheDir, model), f);
        fs.mkdirSync(path.dirname(file), {recursive: true});
        fs.writeFileSync(file, "{}");
    }
    return cacheDir;
}

afterEach(() => {
    resetRerankerForTests();
    for (const dir of tempDirs.splice(0)) fs.rmSync(dir, {recursive: true, force: true});
});

describe("createTransformersReranker", () => {
    it("exposes id, model and dtype from config by default", () => {
        const r = createTransformersReranker({loader: fakeLoader().loader});
        expect(r.model).toBe(RERANKER_MODEL);
        expect(r.dtype).toBe(RERANKER_DTYPE);
        expect(r.id).toBe(`${RERANKER_MODEL}:${RERANKER_DTYPE}`);
    });

    it("does not load the model until first use", async () => {
        const {loader} = fakeLoader();
        const r = createTransformersReranker({loader});
        expect(loader).not.toHaveBeenCalled();
        await r.rerank("q", ["a"]);
        expect(loader).toHaveBeenCalledTimes(1);
    });

    it("loads local files only by default, from MODELS_DIR, with the configured dtype", async () => {
        const {loader} = fakeLoader();
        await createTransformersReranker({loader}).warmup();
        expect(loader).toHaveBeenCalledWith(expect.objectContaining({
            model: RERANKER_MODEL,
            dtype: RERANKER_DTYPE,
            cacheDir: MODELS_DIR,
            localFilesOnly: true,
        }));
    });

    it("allows the network only with allowDownload: true", async () => {
        const {loader} = fakeLoader();
        await createTransformersReranker({loader, allowDownload: true}).warmup();
        expect(loader.mock.calls[0][0].localFilesOnly).toBe(false);
    });

    it("loads once across warmup, repeated and concurrent calls", async () => {
        const {loader} = fakeLoader();
        const r = createTransformersReranker({loader});
        await Promise.all([r.warmup(), r.rerank("q", ["a"]), r.rerank("q", ["b"])]);
        await r.rerank("q", ["c"]);
        expect(loader).toHaveBeenCalledTimes(1);
    });

    it("returns one plain number per passage, in input order", async () => {
        const r = createTransformersReranker({loader: fakeLoader().loader});
        const scores = await r.rerank("dense retrieval index", [
            "a cooking recipe",
            "a dense retrieval index over Wikipedia",
            "the retrieval step",
        ]);
        expect(scores).toEqual([-2, 1, -1]);
        for (const s of scores) expect(typeof s).toBe("number");
        expect(Array.isArray(scores)).toBe(true);
    });

    it("scores all pairs in one batch: the query repeated, passages as text_pair, padded and truncated", async () => {
        const {loaded, loader} = fakeLoader();
        await createTransformersReranker({loader}).rerank("my query", ["p1", "p2", "p3"]);
        expect(loaded.tokenizer).toHaveBeenCalledTimes(1);
        expect(loaded.model).toHaveBeenCalledTimes(1);
        expect(loaded.calls[0].texts).toEqual(["my query", "my query", "my query"]);
        expect(loaded.calls[0].opts).toEqual({text_pair: ["p1", "p2", "p3"], padding: true, truncation: true});
    });

    it("returns [] for no passages without loading the model", async () => {
        const {loader} = fakeLoader();
        expect(await createTransformersReranker({loader}).rerank("q", [])).toEqual([]);
        expect(loader).not.toHaveBeenCalled();
    });

    it("accepts logits with dims [n] as well as [n, 1]", async () => {
        const r = createTransformersReranker({loader: fakeLoader(fakeLoaded({dims: [2]})).loader});
        expect(await r.rerank("x", ["x", "y"])).toEqual([-1, -2]);
    });

    it("rejects a logits tensor of the wrong shape", async () => {
        const r = createTransformersReranker({loader: fakeLoader(fakeLoaded({dims: [2, 2]})).loader});
        await expect(r.rerank("x", ["x", "y"])).rejects.toThrow(/shape \[2, 2\]; expected \[2, 1\]/);
    });

    it("rejects bad arguments", async () => {
        const r = createTransformersReranker({loader: fakeLoader().loader});
        await expect(r.rerank("", ["a"])).rejects.toThrow(TypeError);
        await expect(r.rerank("  ", ["a"])).rejects.toThrow(TypeError);
        await expect(r.rerank("q", /** @type {any} */ ("a"))).rejects.toThrow(TypeError);
        await expect(r.rerank("q", /** @type {any} */ (["a", 1]))).rejects.toThrow(TypeError);
    });

    it("wraps a load failure with a code and the cause, and retries on the next call", async () => {
        const loaded = fakeLoaded();
        const loader = vi.fn()
            .mockRejectedValueOnce(new Error("ORT session failed"))
            .mockResolvedValue(loaded);
        const r = createTransformersReranker({loader});
        const err = await r.warmup().catch((e) => e);
        expect(err.code).toBe(RERANKER_LOAD_FAILED);
        expect(err.message).toMatch(/ORT session failed/);
        expect(err.cause).toBeInstanceOf(Error);
        expect(await r.rerank("q", ["q"])).toEqual([-1]);
        expect(loader).toHaveBeenCalledTimes(2);
    });

    it("says to download for missing files, and to delete the folder for any other local failure", async () => {
        const missing = Object.assign(new Error("model files not found"), {code: RERANKER_MODEL_MISSING});
        const e1 = await createTransformersReranker({loader: vi.fn().mockRejectedValue(missing)}).warmup()
            .catch((e) => e);
        expect(e1.message).toMatch(/Run `npm run models:download` first/);
        expect(e1.message).not.toMatch(/delete/);
        const e2 = await createTransformersReranker({loader: vi.fn().mockRejectedValue(new Error("bad onnx"))})
            .warmup().catch((e) => e);
        expect(e2.message).toMatch(/If the files are damaged, delete .*bge-reranker-base and run/);
    });

    it("loads after the files appear, in the same process (missing files never reach the library)", async () => {
        const cacheDir = withModelFiles("org/m", []);
        const lib = fakeLib();
        const r = createTransformersReranker({
            model: "org/m", cacheDir, loader: (o) => loadTransformersReranker(o, lib),
        });
        const err = await r.warmup().catch((e) => e);
        expect(err.cause.code).toBe(RERANKER_MODEL_MISSING);
        expect(lib.AutoTokenizer.from_pretrained).not.toHaveBeenCalled();
        for (const f of requiredModelFiles("q8")) {
            const file = path.join(modelDir(cacheDir, "org/m"), f);
            fs.mkdirSync(path.dirname(file), {recursive: true});
            fs.writeFileSync(file, "{}");
        }
        await r.warmup();
        expect(lib.AutoTokenizer.from_pretrained).toHaveBeenCalledTimes(1);
    });

    it("omits the download hint when downloads are allowed", async () => {
        const loader = vi.fn().mockRejectedValue(new Error("network down"));
        const err = await createTransformersReranker({loader, allowDownload: true}).warmup().catch((e) => e);
        expect(err.message).not.toMatch(/models:download/);
    });
});

describe("logitsToScores", () => {
    it("converts typed arrays (and bigint) to plain numbers", () => {
        expect(logitsToScores({data: Float32Array.from([0.5, -1.25]), dims: [2, 1]}, 2)).toEqual([0.5, -1.25]);
        expect(logitsToScores({data: [3n], dims: [1, 1]}, 1)).toEqual([3]);
    });

    it("rejects a missing tensor, a length mismatch and non-finite scores", () => {
        expect(() => logitsToScores(undefined, 1)).toThrow(/no logits/);
        expect(() => logitsToScores({data: [1, 2], dims: [3, 1]}, 3)).toThrow(/shape/);
        expect(() => logitsToScores({data: [1, NaN], dims: [2, 1]}, 2)).toThrow(/non-finite score \(NaN\) for passage 1/);
    });
});

describe("score scale", () => {
    it("is documented as raw logits", () => {
        expect(RERANK_SCORE_SCALE).toBe("logit");
    });

    it("sigmoid and logit are inverses and sigmoid keeps the order", () => {
        expect(sigmoid(0)).toBe(0.5);
        expect(logit(sigmoid(2.5))).toBeCloseTo(2.5, 10);
        expect(sigmoid(-3)).toBeLessThan(sigmoid(1));
    });
});

describe("loadTransformersReranker (fake library)", () => {
    it("passes cache_dir, local_files_only, dtype and the progress callback to from_pretrained", async () => {
        const onProgress = () => {};
        const lib = fakeLib();
        const cacheDir = withModelFiles("org/m");
        const loaded = await loadTransformersReranker(
            {model: "org/m", dtype: "q8", cacheDir, localFilesOnly: true, onProgress}, lib);
        expect(loaded).toEqual({tokenizer: "tok", model: "net"});
        expect(lib.AutoTokenizer.from_pretrained).toHaveBeenCalledWith("org/m",
            {cache_dir: cacheDir, local_files_only: true, progress_callback: onProgress});
        expect(lib.AutoModelForSequenceClassification.from_pretrained).toHaveBeenCalledWith("org/m",
            {cache_dir: cacheDir, local_files_only: true, progress_callback: onProgress, dtype: "q8"});
    });

    it("sets the library's cacheDir and allowRemoteModels (its tokenizer lookup ignores the per-call options)", async () => {
        const lib = fakeLib({cacheDir: "/default", allowRemoteModels: true});
        const cacheDir = withModelFiles("m");
        await loadTransformersReranker({model: "m", dtype: "q8", cacheDir, localFilesOnly: true}, lib);
        expect(lib.env).toEqual({cacheDir, allowRemoteModels: false});
        await loadTransformersReranker({model: "m", dtype: "q8", cacheDir: "/models", localFilesOnly: false}, lib);
        expect(lib.env).toEqual({cacheDir: "/models", allowRemoteModels: true});
    });

    it("local only: throws RERANKER_MODEL_MISSING listing the missing files, without calling the library", async () => {
        const lib = fakeLib({cacheDir: "/default", allowRemoteModels: true});
        const cacheDir = withModelFiles("org/m", ["config.json", "tokenizer.json"]);
        const err = await loadTransformersReranker({model: "org/m", dtype: "q8", cacheDir, localFilesOnly: true}, lib)
            .catch((e) => e);
        expect(err.code).toBe(RERANKER_MODEL_MISSING);
        expect(err.message).toContain(`tokenizer_config.json, ${path.join("onnx", "model_quantized.onnx")}`);
        expect(lib.AutoTokenizer.from_pretrained).not.toHaveBeenCalled();
        expect(lib.env.cacheDir).toBe("/default");
    });

    it("downloads may start from an empty folder (no file check when the network is allowed)", async () => {
        const lib = fakeLib();
        await loadTransformersReranker({model: "org/m", dtype: "q8", cacheDir: withModelFiles("x", []),
            localFilesOnly: false}, lib);
        expect(lib.AutoTokenizer.from_pretrained).toHaveBeenCalledTimes(1);
    });

    it("runs loads one at a time, so the library globals belong to one load at a time", async () => {
        const order = [];
        let release;
        const gate = new Promise((resolve) => { release = resolve; });
        const slow = fakeLib();
        slow.AutoTokenizer.from_pretrained = vi.fn(async () => {
            order.push("a:start"); await gate; order.push("a:end"); return "tok";
        });
        const fast = fakeLib();
        fast.AutoTokenizer.from_pretrained = vi.fn(async () => { order.push("b:start"); return "tok"; });
        const a = loadTransformersReranker({model: "m", dtype: "q8", cacheDir: "/a", localFilesOnly: false}, slow);
        const b = loadTransformersReranker({model: "m", dtype: "q8", cacheDir: "/b", localFilesOnly: false}, fast);
        await new Promise((resolve) => setTimeout(resolve, 10));
        expect(order).toEqual(["a:start"]);
        release();
        await Promise.all([a, b]);
        expect(order).toEqual(["a:start", "a:end", "b:start"]);
    });

    it("leaves progress_callback out when none is given", async () => {
        const lib = fakeLib();
        await loadTransformersReranker({model: "m", dtype: "q8", cacheDir: "/c", localFilesOnly: false}, lib);
        expect(lib.AutoTokenizer.from_pretrained.mock.calls[0][1]).not.toHaveProperty("progress_callback");
    });
});

describe("real library, offline", () => {
    it("fails fast with a clear reason and no network request when the model is not in the cache folder", async () => {
        const hf = await import("@huggingface/transformers");
        const emptyDir = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-rerank-"));
        const {fetch: savedFetch, cacheDir: savedCacheDir, allowRemoteModels: savedRemote} = hf.env;
        const fetchSpy = vi.fn(async () => {
            throw new Error("network used");
        });
        hf.env.fetch = fetchSpy;
        try {
            // A made-up id: the library memoizes file lookups per process, and the integration test below
            // must not inherit a "not found" for the real model.
            const r = createTransformersReranker({model: "papertrail-test/missing-reranker", cacheDir: emptyDir});
            const err = await r.warmup().catch((e) => e);
            expect(err.code).toBe(RERANKER_LOAD_FAILED);
            expect(err.cause.code).toBe(RERANKER_MODEL_MISSING);
            expect(err.message).toMatch(/model files not found in .*missing-reranker: config\.json/);
            expect(err.message).toMatch(/Run `npm run models:download` first/);
            expect(fetchSpy).not.toHaveBeenCalled();
        } finally {
            Object.assign(hf.env, {fetch: savedFetch, cacheDir: savedCacheDir, allowRemoteModels: savedRemote});
            fs.rmSync(emptyDir, {recursive: true, force: true});
        }
    }, 30_000);
});

describe("providers/rerank/index.js", () => {
    it("getReranker() returns one shared instance", () => {
        const a = getReranker();
        expect(getReranker()).toBe(a);
        expect(a.id).toBe(`${RERANKER_MODEL}:${RERANKER_DTYPE}`);
        resetRerankerForTests();
        expect(getReranker()).not.toBe(a);
    });

    it("createReranker() returns a new instance each time and passes options through", async () => {
        const {loader} = fakeLoader();
        const a = createReranker({loader, model: "org/other", dtype: "fp32"});
        expect(createReranker({loader})).not.toBe(a);
        expect(a.id).toBe("org/other:fp32");
        await a.warmup();
        expect(loader.mock.calls[0][0]).toMatchObject({model: "org/other", dtype: "fp32"});
    });

    it("rejects an unknown backend", () => {
        expect(() => createReranker({id: "nope"})).toThrow(/Unknown reranker provider "nope"/);
    });
});

describe("models-download helpers", () => {
    it("percentile interpolates like numpy", () => {
        expect(percentile([], 50)).toBeNull();
        expect(percentile([3, 1, 2], 50)).toBe(2);
        expect(percentile([1, 2, 3, 4], 50)).toBe(2.5);
        expect(percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95)).toBeCloseTo(9.55, 10);
    });

    it("summarizeLatencies rounds to 0.1 ms", () => {
        expect(summarizeLatencies([10.04, 20.06, 30])).toEqual({runs: 3, p50: 20.1, p95: 29, min: 10, max: 30});
        expect(summarizeLatencies([])).toEqual({runs: 0, p50: null, p95: null, min: null, max: null});
    });

    it("pickPassages keeps the first n lines in the chunk size range, whitespace collapsed", () => {
        const long = "x".repeat(200);
        const text = ["short", `${long}  a`, "y".repeat(2000), `  ${long}b`, `${long}c`].join("\n");
        expect(pickPassages(text, 2)).toEqual([`${long} a`, `${long}b`]);
        expect(pickPassages(text, 10, {min: 1, max: 5})).toEqual(["short"]);
    });

    it("modelDir, requiredModelFiles, missingModelFiles and dirSize follow the library's cache layout", () => {
        expect(modelDir("/c", "Org/name")).toBe(path.join("/c", "Org", "name"));
        expect(requiredModelFiles("q8")).toEqual(
            ["config.json", "tokenizer.json", "tokenizer_config.json", path.join("onnx", "model_quantized.onnx")]);
        expect(requiredModelFiles("fp32").at(-1)).toBe(path.join("onnx", "model.onnx"));
        expect(requiredModelFiles("weird")).toHaveLength(3);
        const cacheDir = withModelFiles("Org/name", ["tokenizer.json", path.join("onnx", "model.onnx")]);
        const dir = modelDir(cacheDir, "Org/name");
        // An fp32 file does not count for q8: the dtype's own weights file is required.
        expect(missingModelFiles({model: "Org/name", dtype: "q8", cacheDir}))
            .toEqual(["config.json", "tokenizer_config.json", path.join("onnx", "model_quantized.onnx")]);
        expect(dirSize(dir)).toBe(4);
        expect(dirSize(path.join(cacheDir, "nope"))).toBe(0);
    });
});

// ---------------------------------------------------------------------------------------------------------
// Real model (RUN_INTEGRATION=1, after `npm run models:download`; local and free, ~1 GB of RAM)
// ---------------------------------------------------------------------------------------------------------

describe.skipIf(!process.env.RUN_INTEGRATION)("real reranker (RUN_INTEGRATION=1)", () => {
    it("ranks the relevant passage first and returns finite logits, with no network request", async () => {
        const hf = await import("@huggingface/transformers");
        const savedFetch = hf.env.fetch;
        const fetchSpy = vi.fn(async () => {
            throw new Error("network used");
        });
        hf.env.fetch = fetchSpy;
        const r = createReranker(); // local files only: fails with a hint if the model is not downloaded
        try {
            await r.warmup();
        } finally {
            hf.env.fetch = savedFetch;
        }
        expect(fetchSpy).not.toHaveBeenCalled();
        const passages = [
            "Sourdough bread is leavened with a starter of wild yeast and lactic acid bacteria.",
            "RAG models combine a pre-trained seq2seq generator (parametric memory) with a dense vector index"
                + " of Wikipedia (non-parametric memory) accessed by a neural retriever.",
            "The stock market closed higher on Tuesday after the central bank's announcement.",
        ];
        const scores = await r.rerank("How does RAG combine parametric and non-parametric memory?", passages);
        expect(scores).toHaveLength(3);
        for (const s of scores) expect(Number.isFinite(s)).toBe(true);
        expect(scores.indexOf(Math.max(...scores))).toBe(1);
        // Logits, not probabilities: the irrelevant pairs score below 0 on this model.
        expect(Math.min(...scores)).toBeLessThan(0);
        // Same input, same scores (deterministic CPU inference).
        expect(await r.rerank("How does RAG combine parametric and non-parametric memory?", passages))
            .toEqual(scores);
    }, 120_000);
});
