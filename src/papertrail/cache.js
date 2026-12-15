import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import {CACHE_DIR} from "./config.js";

// Content-addressed disk cache: one append-only JSONL file per kind (PRD §14.7, D16).
//
//   .cache/<kind>.jsonl     one line per entry: {"k": "<sha256 hex>", "v": <any JSON value>}
//
// Kinds in use or planned: embed, gen, rewrite, judge, rerank. The key is the sha256 of a canonical JSON
// of everything that affects the cached output (see cacheKey()), so a changed model, prompt version or
// text simply misses instead of returning a stale value. When a key appears twice in a file, the last line
// wins. The file is read once, on first use, and kept in memory; writes go to memory and disk together.
//
// No dependency, easy to inspect (`tail -n 1 .cache/embed.jsonl`), and safe to delete: a deleted file only
// means work is redone. Deleting .cache/embed.jsonl makes the next index run pay for embeddings again.

/** Kinds are file names, so keep them to safe characters. */
const KIND_PATTERN = /^[a-z0-9][a-z0-9_-]*$/;

/**
 * JSON with object keys sorted at every level, so equal values always give the same string
 * (and the same cache key) whatever order their keys were written in. Array order is kept.
 *
 * @param {unknown} value - A JSON value. `undefined`, functions, symbols, bigints and non-finite numbers are refused.
 * @returns {string}
 */
export function canonicalJson(value) {
    return JSON.stringify(sortKeys(value, "$"));
}

/**
 * @param {unknown} value
 * @param {string} where - JSON path, for error messages.
 * @returns {unknown}
 */
function sortKeys(value, where) {
    if (value === null || typeof value === "string" || typeof value === "boolean") return value;
    if (typeof value === "number") {
        if (!Number.isFinite(value)) throw new Error(`canonicalJson: non-finite number at ${where}.`);
        return value;
    }
    if (Array.isArray(value)) return value.map((item, i) => sortKeys(item, `${where}[${i}]`));
    if (typeof value === "object") {
        // Date, Map, Set and class instances would all stringify as "{}" (or a string) and collide.
        const proto = Object.getPrototypeOf(value);
        if (proto !== Object.prototype && proto !== null) {
            throw new Error(`canonicalJson: cannot encode a ${proto?.constructor?.name ?? "non-plain"} object at ${where}; use plain objects.`);
        }
        /** @type {Record<string, unknown>} */
        const out = {};
        for (const key of Object.keys(value).sort()) {
            // defineProperty, not `out[key] =`: a "__proto__" key from parsed JSON must stay an own key.
            Object.defineProperty(out, key, {value: sortKeys(value[key], `${where}.${key}`), enumerable: true, writable: true, configurable: true});
        }
        return out;
    }
    // undefined would be silently dropped by JSON.stringify, making two different inputs share a key.
    throw new Error(`canonicalJson: cannot encode ${typeof value} at ${where}.`);
}

/**
 * Cache key: sha256 (hex) of the canonical JSON of everything that affects the output.
 * Example for embeddings: cacheKey({provider, model, dim, text}).
 *
 * @param {unknown} parts
 * @returns {string} 64 hex characters.
 */
export function cacheKey(parts) {
    return crypto.createHash("sha256").update(canonicalJson(parts)).digest("hex");
}

// ---------------------------------------------------------------------------------------------------------
// JSONL helpers (also used by the spend ledger)
// ---------------------------------------------------------------------------------------------------------

/**
 * Append records to a JSONL file as one write, creating the folder and file if needed.
 * If the file's last line was cut off (a crash mid-write), a newline is written first, so the broken line
 * stays on its own and is skipped on read instead of corrupting the new record.
 *
 * @param {string} filePath
 * @param {unknown[]} records - JSON-serialisable values.
 */
export function appendJsonl(filePath, records) {
    if (records.length === 0) return;
    fs.mkdirSync(path.dirname(filePath), {recursive: true});
    const body = records.map((record) => JSON.stringify(record)).join("\n") + "\n";
    fs.appendFileSync(filePath, (endsWithoutNewline(filePath) ? "\n" : "") + body);
}

/**
 * @param {string} filePath
 * @returns {boolean} true if the file exists, is not empty and its last byte is not "\n".
 */
function endsWithoutNewline(filePath) {
    let fd;
    try {
        fd = fs.openSync(filePath, "r");
    } catch (err) {
        if (err.code === "ENOENT") return false;
        throw err;
    }
    try {
        const {size} = fs.fstatSync(fd);
        if (size === 0) return false;
        const last = Buffer.alloc(1);
        fs.readSync(fd, last, 0, 1, size - 1);
        return last[0] !== 0x0a;
    } finally {
        fs.closeSync(fd);
    }
}

/**
 * Read a JSONL file. A missing file reads as empty. Lines that are blank are ignored; lines that don't
 * parse (for example a line cut off by a crash) are skipped and counted, never thrown on.
 *
 * @param {string} filePath
 * @returns {{ records: unknown[], malformed: number }}
 */
export function readJsonl(filePath) {
    let content;
    try {
        content = fs.readFileSync(filePath, "utf8");
    } catch (err) {
        if (err.code === "ENOENT") return {records: [], malformed: 0};
        throw err;
    }
    const records = [];
    let malformed = 0;
    for (const line of content.split("\n")) {
        if (line.trim() === "") continue;
        try {
            records.push(JSON.parse(line));
        } catch {
            malformed++;
        }
    }
    return {records, malformed};
}

// ---------------------------------------------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------------------------------------------

/** One cache file of one kind, loaded lazily. Get instances from openCache(). */
export class JsonlCache {
    /**
     * @param {string} kind
     * @param {string} filePath
     */
    constructor(kind, filePath) {
        /** @readonly */
        this.kind = kind;
        /** @readonly */
        this.path = filePath;
        /** @type {Map<string, unknown> | null} */
        this.entries = null;
        /** Lines skipped when the file was loaded because they didn't parse. */
        this.malformedLines = 0;
    }

    /** @returns {Map<string, unknown>} */
    load() {
        if (this.entries) return this.entries;
        const {records, malformed} = readJsonl(this.path);
        const entries = new Map();
        for (const record of records) {
            if (record && typeof record === "object" && typeof record["k"] === "string" && "v" in record) {
                entries.set(record["k"], record["v"]); // last line for a key wins
            } else {
                this.malformedLines++;
            }
        }
        this.malformedLines += malformed;
        this.entries = entries;
        return entries;
    }

    /**
     * @param {string} key
     * @returns {boolean}
     */
    has(key) {
        return this.load().has(key);
    }

    /**
     * @param {string} key
     * @returns {any} The stored value, or undefined on a miss.
     */
    get(key) {
        return this.load().get(key);
    }

    /**
     * @param {string} key
     * @param {unknown} value - Any JSON value except undefined.
     */
    set(key, value) {
        this.setMany([[key, value]]);
    }

    /**
     * Store several entries with a single file write.
     * @param {Array<[string, unknown]>} pairs
     */
    setMany(pairs) {
        if (pairs.length === 0) return;
        for (const [key, value] of pairs) {
            if (typeof key !== "string" || key === "") throw new Error(`cache "${this.kind}": key must be a non-empty string.`);
            if (value === undefined) throw new Error(`cache "${this.kind}": value for key ${key} is undefined.`);
        }
        const entries = this.load();
        appendJsonl(this.path, pairs.map(([k, v]) => ({k, v})));
        for (const [key, value] of pairs) entries.set(key, value);
    }

    /** @returns {number} Number of distinct keys. */
    get size() {
        return this.load().size;
    }
}

/** One instance per file, so every module in a process sees the same entries. */
/** @type {Map<string, JsonlCache>} */
const registry = new Map();

/**
 * Open the cache of one kind. Nothing is read or created on disk until the first get/has/set.
 *
 * @param {string} kind - e.g. "embed", "gen", "judge", "rewrite", "rerank". Lowercase letters, digits, "_" and "-".
 * @param {{ dir?: string, shared?: boolean }} [opts]
 *   dir: folder of the cache files (default CACHE_DIR, `.cache/`).
 *   shared: return the process-wide instance for this file (default true). false gives a fresh instance
 *   that re-reads the file, which tests use to check what was persisted.
 * @returns {JsonlCache}
 */
export function openCache(kind, {dir = CACHE_DIR, shared = true} = {}) {
    if (typeof kind !== "string" || !KIND_PATTERN.test(kind)) {
        throw new Error(`openCache: invalid kind "${kind}"; use lowercase letters, digits, "_" and "-".`);
    }
    const filePath = path.resolve(dir, `${kind}.jsonl`);
    if (!shared) return new JsonlCache(kind, filePath);
    let cache = registry.get(filePath);
    if (!cache) {
        cache = new JsonlCache(kind, filePath);
        registry.set(filePath, cache);
    }
    return cache;
}
