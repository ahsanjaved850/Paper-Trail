import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterEach, beforeEach, describe, expect, it} from "vitest";
import {EMBED_PRICE_PER_1M_USD} from "../src/papertrail/config.js";
import {
    appendSpend,
    assertUnderHardStop,
    checkSpendCap,
    estimate,
    formatSpendReport,
    formatUsd,
    priceFor,
    readLedger,
    reserveSpend,
    summarizeSpend,
} from "../src/papertrail/spendGuard.js";

// Offline: every test uses a ledger in its own temp folder, never the project's .cache/spend.jsonl.

let dir;
let ledgerPath;
beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-spend-"));
    ledgerPath = path.join(dir, "spend.jsonl");
});
afterEach(() => {
    fs.rmSync(dir, {recursive: true, force: true});
});

const NOW = new Date(2026, 11, 15, 12, 0, 0); // local noon, 2026-12-15

/** @param {Partial<import("../src/papertrail/types.js").SpendEntry>} over */
function entry(over = {}) {
    return {ts: NOW.toISOString(), caller: "index", provider: "openai", model: "text-embedding-3-small", inputs: 10, tokens: 1000, usd: 0.00002, ...over};
}

describe("priceFor / estimate", () => {
    it("uses the config price table", () => {
        expect(priceFor("text-embedding-3-small")).toBe(EMBED_PRICE_PER_1M_USD["text-embedding-3-small"]);
        expect(estimate({model: "text-embedding-3-small", tokens: 1_000_000})).toEqual({tokens: 1_000_000, usd: 0.02});
        expect(estimate({model: "text-embedding-3-large", tokens: 500_000}).usd).toBeCloseTo(0.065, 12);
        expect(estimate({model: "text-embedding-3-small", tokens: 0})).toEqual({tokens: 0, usd: 0});
    });

    it("estimates the PRD's full index (~401k tokens) at about $0.008", () => {
        expect(estimate({model: "text-embedding-3-small", tokens: 401_000}).usd).toBeCloseTo(0.00802, 10);
    });

    it("refuses a model missing from the price table instead of estimating $0", () => {
        expect(() => priceFor("text-embedding-4-mega")).toThrow(/no price for embedding model "text-embedding-4-mega"/);
        expect(() => estimate({model: "text-embedding-4-mega", tokens: 10})).toThrow(/never estimated as \$0/);
        // Inherited object keys are not prices.
        expect(() => priceFor("toString")).toThrow(/no price/);
    });

    it("refuses invalid prices and token counts", () => {
        expect(() => priceFor("m", {m: -1})).toThrow(/no price/);
        expect(() => priceFor("m", {m: Number.NaN})).toThrow(/no price/);
        expect(() => estimate({model: "text-embedding-3-small", tokens: -1})).toThrow(/non-negative integer/);
        expect(() => estimate({model: "text-embedding-3-small", tokens: 1.5})).toThrow(/non-negative integer/);
    });
});

describe("checkSpendCap", () => {
    it("allows estimates up to the cap", () => {
        const r = checkSpendCap({tokens: 400_000, usd: 0.008}, {maxUsd: 0.25});
        expect(r).toMatchObject({allowed: true, overCap: false});
        expect(r.message).toContain("400000 tokens");
        expect(checkSpendCap({tokens: 1, usd: 0.25}, {maxUsd: 0.25}).allowed).toBe(true);
    });

    it("refuses above the cap unless --yes", () => {
        const refused = checkSpendCap({tokens: 20_000_000, usd: 0.4}, {maxUsd: 0.25});
        expect(refused).toMatchObject({allowed: false, overCap: true});
        expect(refused.message).toMatch(/--yes/);
        expect(checkSpendCap({tokens: 20_000_000, usd: 0.4}, {maxUsd: 0.25, yes: true})).toMatchObject({allowed: true, overCap: true});
    });
});

describe("ledger", () => {
    it("reads a missing ledger as empty and reports $0.00", () => {
        expect(readLedger({ledgerPath})).toEqual({entries: [], malformed: 0});
        const summary = summarizeSpend({ledgerPath, now: NOW});
        expect(summary.total).toEqual({usd: 0, tokens: 0, requests: 0, cachedCalls: 0});
        const report = formatSpendReport(summary);
        expect(report).toContain("Total: $0.00 (0 API requests, 0 tokens)");
        expect(report).not.toMatch(/WARNING/);
        expect(fs.existsSync(ledgerPath)).toBe(false); // reading never creates the file
    });

    it("appends one SpendEntry line per call, with only the SpendEntry fields", () => {
        appendSpend(/** @type {any} */ ({...entry(), extra: "dropped"}), {ledgerPath});
        appendSpend(entry({caller: "query", inputs: 1, tokens: 7, usd: 0.00000014}), {ledgerPath});
        const lines = fs.readFileSync(ledgerPath, "utf8").trim().split("\n");
        expect(lines).toHaveLength(2);
        expect(Object.keys(JSON.parse(lines[0])).sort()).toEqual(["caller", "inputs", "model", "provider", "tokens", "ts", "usd"]);
        expect(readLedger({ledgerPath}).entries.map((e) => e.caller)).toEqual(["index", "query"]);
    });

    it("refuses to write invalid entries", () => {
        expect(() => appendSpend(entry({caller: ""}), {ledgerPath})).toThrow(/caller/);
        expect(() => appendSpend(entry({usd: -1}), {ledgerPath})).toThrow(/usd/);
        expect(() => appendSpend(entry({tokens: 1.5}), {ledgerPath})).toThrow(/tokens/);
        expect(() => appendSpend(entry({ts: "yesterday-ish"}), {ledgerPath})).toThrow(/ts/);
        expect(fs.existsSync(ledgerPath)).toBe(false);
    });

    it("totals overall, today, by caller and by model; counts cache-only calls separately", () => {
        const yesterday = new Date(2026, 11, 14, 12, 0, 0).toISOString();
        appendSpend(entry({ts: yesterday, tokens: 400_000, usd: 0.008}), {ledgerPath});
        appendSpend(entry({caller: "query", inputs: 1, tokens: 5, usd: 0.0000001}), {ledgerPath});
        appendSpend(entry({caller: "index", inputs: 0, tokens: 0, usd: 0}), {ledgerPath});
        appendSpend(entry({model: "text-embedding-3-large", tokens: 1000, usd: 0.00013}), {ledgerPath});

        const s = summarizeSpend({ledgerPath, now: NOW});
        expect(s.total.requests).toBe(3);
        expect(s.total.cachedCalls).toBe(1);
        expect(s.total.tokens).toBe(401_005);
        expect(s.total.usd).toBeCloseTo(0.0081301, 12);
        expect(s.today.usd).toBeCloseTo(0.0001301, 12);
        expect(s.today.requests).toBe(2);
        expect(Object.keys(s.byCaller).sort()).toEqual(["index", "query"]);
        expect(s.byCaller.query.tokens).toBe(5);
        expect(s.byModel["text-embedding-3-large"].usd).toBeCloseTo(0.00013, 12);

        const report = formatSpendReport(s);
        expect(report).toContain("Total: $0.0081301 (3 API requests, 401005 tokens, 1 cache-only call)");
        expect(report).toContain("By caller:");
        expect(report).toContain("  query: $0.0000001 (1 API request, 5 tokens)");
    });

    it("gives callers and models named like Object.prototype keys their own totals", () => {
        appendSpend(entry({caller: "__proto__", model: "constructor", usd: 0.5}), {ledgerPath});
        const s = summarizeSpend({ledgerPath, now: NOW});
        expect(s.byCaller["__proto__"].usd).toBe(0.5);
        expect(s.byModel["constructor"].usd).toBe(0.5);
        expect(/** @type {any} */ ({}).usd).toBeUndefined(); // Object.prototype untouched
        expect(formatSpendReport(s)).toContain("  __proto__: $0.5000");
    });

    it("warns when ledger lines can't be read, because the total may be too low", () => {
        appendSpend(entry(), {ledgerPath});
        fs.appendFileSync(ledgerPath, 'garbage\n{"ts":"2026-12-15T00:00:00Z","usd":"lots"}\n');
        const s = summarizeSpend({ledgerPath, now: NOW});
        expect(s.malformed).toBe(2);
        expect(s.total.requests).toBe(1);
        expect(formatSpendReport(s)).toMatch(/WARNING: 2 ledger line\(s\)/);
    });
});

describe("assertUnderHardStop", () => {
    it("allows requests while today's total stays at or under the hard stop", () => {
        appendSpend(entry({usd: 0.5}), {ledgerPath});
        expect(() => assertUnderHardStop(0.5, {ledgerPath, now: NOW, hardStopUsd: 1})).not.toThrow();
    });

    it("throws before a request that would pass the hard stop", () => {
        appendSpend(entry({usd: 0.9}), {ledgerPath});
        expect(() => assertUnderHardStop(0.2, {ledgerPath, now: NOW, hardStopUsd: 1})).toThrow(/hard stop.*Nothing was sent/);
    });

    it("reserveSpend counts unledgered in-flight cost until released", () => {
        const release = reserveSpend(0.6, {ledgerPath, now: NOW, hardStopUsd: 1});
        expect(() => reserveSpend(0.6, {ledgerPath, now: NOW, hardStopUsd: 1})).toThrow(/including \$0\.6000 in flight/);
        release();
        release(); // idempotent
        const again = reserveSpend(0.6, {ledgerPath, now: NOW, hardStopUsd: 1});
        again();
    });

    it("counts only today's spend", () => {
        appendSpend(entry({ts: new Date(2026, 11, 14, 23, 0, 0).toISOString(), usd: 0.99}), {ledgerPath});
        expect(() => assertUnderHardStop(0.5, {ledgerPath, now: NOW, hardStopUsd: 1})).not.toThrow();
    });
});

describe("formatUsd", () => {
    it("prints zero as $0.00 and keeps tiny amounts visible", () => {
        expect(formatUsd(0)).toBe("$0.00");
        expect(formatUsd(1.234)).toBe("$1.23");
        expect(formatUsd(0.25)).toBe("$0.2500");
        expect(formatUsd(0.00802)).toBe("$0.00802");
        expect(formatUsd(0.00000002)).toBe("$0.00000002");
        expect(formatUsd(1e-12)).toBe("<$0.0000000001");
    });
});
