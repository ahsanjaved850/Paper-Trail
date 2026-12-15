import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterEach, beforeEach, describe, expect, it} from "vitest";
import {appendJsonl, cacheKey, canonicalJson, openCache, readJsonl} from "../src/papertrail/cache.js";

// Offline: every test uses its own temp folder, never the project's .cache/.

let dir;
beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-cache-"));
});
afterEach(() => {
    fs.rmSync(dir, {recursive: true, force: true});
});

describe("canonicalJson / cacheKey", () => {
    it("ignores object key order at every level but keeps array order", () => {
        const a = {model: "m", parts: [{b: 1, a: 2}], dim: 3};
        const b = {dim: 3, parts: [{a: 2, b: 1}], model: "m"};
        expect(canonicalJson(a)).toBe(canonicalJson(b));
        expect(canonicalJson(a)).toBe('{"dim":3,"model":"m","parts":[{"a":2,"b":1}]}');
        expect(cacheKey(a)).toBe(cacheKey(b));
        expect(cacheKey({list: [1, 2]})).not.toBe(cacheKey({list: [2, 1]}));
    });

    it("gives a 64-hex sha256 that changes with any input", () => {
        const base = {provider: "openai", model: "text-embedding-3-small", dim: 1536, text: "hello"};
        expect(cacheKey(base)).toMatch(/^[0-9a-f]{64}$/);
        expect(cacheKey(base)).toBe(cacheKey({...base}));
        expect(cacheKey({...base, dim: 512})).not.toBe(cacheKey(base));
        expect(cacheKey({...base, text: "hello "})).not.toBe(cacheKey(base));
    });

    it("refuses values JSON would silently drop or mangle", () => {
        expect(() => canonicalJson({a: undefined})).toThrow(/undefined at \$\.a/);
        expect(() => canonicalJson({a: [1, NaN]})).toThrow(/non-finite number at \$\.a\[1\]/);
        expect(() => canonicalJson({f: () => 1})).toThrow(/function/);
        // Non-plain objects would all stringify as {} (or a string) and collide.
        expect(() => canonicalJson({t: new Date(0)})).toThrow(/Date object at \$\.t/);
        expect(() => canonicalJson({m: new Map([["a", 1]])})).toThrow(/Map object/);
        expect(canonicalJson(Object.assign(Object.create(null), {b: 1, a: 2}))).toBe('{"a":2,"b":1}');
    });

    it("keeps a parsed \"__proto__\" key as data, so it can't collide with an object without it", () => {
        const withProto = JSON.parse('{"__proto__":{"x":1},"b":2}');
        expect(canonicalJson(withProto)).toBe('{"__proto__":{"x":1},"b":2}');
        expect(cacheKey(withProto)).not.toBe(cacheKey({b: 2}));
    });
});

describe("appendJsonl / readJsonl", () => {
    it("reads a missing file as empty and creates folders on append", () => {
        const file = path.join(dir, "nested", "x.jsonl");
        expect(readJsonl(file)).toEqual({records: [], malformed: 0});
        appendJsonl(file, [{a: 1}, {b: 2}]);
        expect(readJsonl(file)).toEqual({records: [{a: 1}, {b: 2}], malformed: 0});
    });

    it("skips a line cut off by a crash and keeps the next append on its own line", () => {
        const file = path.join(dir, "x.jsonl");
        fs.writeFileSync(file, '{"a":1}\n{"b":'); // truncated last line, no newline
        appendJsonl(file, [{c: 3}]);
        expect(readJsonl(file)).toEqual({records: [{a: 1}, {c: 3}], malformed: 1});
    });

    it("writes nothing for an empty list", () => {
        const file = path.join(dir, "x.jsonl");
        appendJsonl(file, []);
        expect(fs.existsSync(file)).toBe(false);
    });
});

describe("openCache", () => {
    it("touches no file until the first write, and returns undefined on a miss", () => {
        const cache = openCache("embed", {dir, shared: false});
        expect(cache.get("nope")).toBeUndefined();
        expect(cache.has("nope")).toBe(false);
        expect(fs.existsSync(path.join(dir, "embed.jsonl"))).toBe(false);
    });

    it("persists entries to <dir>/<kind>.jsonl and reads them back in a fresh instance", () => {
        const cache = openCache("embed", {dir, shared: false});
        cache.set("k1", [0.1, -0.2, 3e-8]);
        cache.setMany([["k2", {text: "x", latencyMs: 12}], ["k3", null]]);
        expect(cache.path).toBe(path.join(dir, "embed.jsonl"));

        const reopened = openCache("embed", {dir, shared: false});
        expect(reopened.get("k1")).toEqual([0.1, -0.2, 3e-8]);
        expect(reopened.get("k2")).toEqual({text: "x", latencyMs: 12});
        expect(reopened.has("k3")).toBe(true);
        expect(reopened.get("k3")).toBeNull();
        expect(reopened.size).toBe(3);
    });

    it("lets the last line for a key win", () => {
        const cache = openCache("gen", {dir, shared: false});
        cache.set("k", "old");
        cache.set("k", "new");
        expect(cache.get("k")).toBe("new");
        expect(openCache("gen", {dir, shared: false}).get("k")).toBe("new");
    });

    it("keeps kinds in separate files", () => {
        openCache("embed", {dir, shared: false}).set("same", 1);
        openCache("judge", {dir, shared: false}).set("same", 2);
        expect(openCache("embed", {dir, shared: false}).get("same")).toBe(1);
        expect(openCache("judge", {dir, shared: false}).get("same")).toBe(2);
    });

    it("shares one instance per file by default", () => {
        expect(openCache("embed", {dir})).toBe(openCache("embed", {dir}));
        expect(openCache("embed", {dir, shared: false})).not.toBe(openCache("embed", {dir}));
    });

    it("counts and skips unreadable lines instead of throwing", () => {
        fs.writeFileSync(path.join(dir, "embed.jsonl"), '{"k":"a","v":1}\nnot json\n{"nokey":true}\n{"k":"b","v":2}\n');
        const cache = openCache("embed", {dir, shared: false});
        expect(cache.get("a")).toBe(1);
        expect(cache.get("b")).toBe(2);
        expect(cache.malformedLines).toBe(2);
    });

    it("rejects unsafe kinds, empty keys and undefined values", () => {
        expect(() => openCache("../etc", {dir})).toThrow(/invalid kind/);
        expect(() => openCache("Embed", {dir})).toThrow(/invalid kind/);
        const cache = openCache("embed", {dir, shared: false});
        expect(() => cache.set("", 1)).toThrow(/non-empty string/);
        expect(() => cache.set("k", undefined)).toThrow(/undefined/);
        expect(fs.existsSync(cache.path)).toBe(false);
    });
});
