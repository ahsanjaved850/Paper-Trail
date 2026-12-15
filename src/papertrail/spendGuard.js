import {EMBED_MAX_USD, EMBED_PRICE_PER_1M_USD, SPEND_HARD_STOP_USD, SPEND_LEDGER_PATH} from "./config.js";
import {appendJsonl, readJsonl} from "./cache.js";

// Spend control for the only paid API, OpenAI embeddings (PRD C1, SYSTEM_DESIGN §10).
//
// - Prices come from EMBED_PRICE_PER_1M_USD in config.js. A model missing there is refused, never
//   estimated as $0.
// - estimate() turns a token count into dollars. The token counting itself belongs to the provider
//   (it knows its tokenizer); see providers/embedding/openai.js estimateCost().
// - checkSpendCap() is the pre-flight guard `index` uses: above EMBED_MAX_USD it refuses unless --yes.
// - The ledger, .cache/spend.jsonl, gets one line per paid API request (written by EmbeddingProvider.embed()),
//   so `npm run spend` can total every dollar spent. Lines are SpendEntry objects (types.js).
// - assertUnderHardStop() stops all paid work once today's ledger total would pass SPEND_HARD_STOP_USD.
//   --yes does not override it: past that point the owner decides.
//
// This module imports no SDK and makes no network call, so `npm run spend` works offline and without keys.

/** @typedef {import("./types.js").CostEstimate} CostEstimate */
/** @typedef {import("./types.js").SpendEntry} SpendEntry */

/**
 * USD per 1M input tokens for a model.
 * @param {string} model
 * @param {Readonly<Record<string, number>>} [prices] - Defaults to EMBED_PRICE_PER_1M_USD.
 * @returns {number}
 * @throws {Error} If the model has no valid price.
 */
export function priceFor(model, prices = EMBED_PRICE_PER_1M_USD) {
    const price = Object.hasOwn(prices, model) ? prices[model] : undefined;
    if (typeof price !== "number" || !Number.isFinite(price) || price < 0) {
        const known = Object.keys(prices).join(", ") || "none";
        throw new Error(
            `Spend guard: no price for embedding model "${model}" in EMBED_PRICE_PER_1M_USD (src/papertrail/config.js). ` +
            `Add its price per 1M tokens there before using it; an unknown model is refused, never estimated as $0. ` +
            `Priced models: ${known}.`
        );
    }
    return price;
}

/**
 * Cost of a number of input tokens.
 * @param {{ model: string, tokens: number }} input
 * @param {{ prices?: Readonly<Record<string, number>> }} [opts]
 * @returns {CostEstimate}
 * @throws {Error} For a model without a price, or a token count that isn't a non-negative integer.
 */
export function estimate({model, tokens}, {prices = EMBED_PRICE_PER_1M_USD} = {}) {
    const pricePer1M = priceFor(model, prices);
    if (!Number.isInteger(tokens) || tokens < 0) {
        throw new Error(`Spend guard: token count must be a non-negative integer, got ${tokens}.`);
    }
    return {tokens, usd: (tokens * pricePer1M) / 1_000_000};
}

/**
 * The pre-flight guard for paid runs (`npm run index`). It decides; the caller prints and exits.
 *
 * @param {CostEstimate} est - Estimate for the uncached texts only.
 * @param {{ maxUsd?: number, yes?: boolean }} [opts] - maxUsd defaults to EMBED_MAX_USD; yes is the --yes flag.
 * @returns {{ allowed: boolean, overCap: boolean, message: string }}
 */
export function checkSpendCap(est, {maxUsd = EMBED_MAX_USD, yes = false} = {}) {
    const overCap = est.usd > maxUsd;
    const summary = `${est.tokens} tokens, est ${formatUsd(est.usd)} (cap ${formatUsd(maxUsd)})`;
    if (!overCap) return {allowed: true, overCap, message: `Spend guard: ${summary}.`};
    if (yes) return {allowed: true, overCap, message: `Spend guard: ${summary}; above the cap, allowed by --yes.`};
    return {
        allowed: false,
        overCap,
        message: `Spend guard: ${summary}; above the cap, nothing was sent. Re-run with --yes to allow it, or raise EMBED_MAX_USD.`,
    };
}

// ---------------------------------------------------------------------------------------------------------
// Ledger
// ---------------------------------------------------------------------------------------------------------

/**
 * Append one line to the spend ledger.
 * @param {SpendEntry} entry
 * @param {{ ledgerPath?: string }} [opts] - Defaults to SPEND_LEDGER_PATH (.cache/spend.jsonl).
 * @returns {SpendEntry} The entry as written.
 */
export function appendSpend(entry, {ledgerPath = SPEND_LEDGER_PATH} = {}) {
    const problem = invalidEntryReason(entry);
    if (problem) throw new Error(`Spend ledger: refusing to write an invalid entry (${problem}).`);
    /** @type {SpendEntry} */
    const line = {
        ts: entry.ts,
        caller: entry.caller,
        provider: entry.provider,
        model: entry.model,
        inputs: entry.inputs,
        tokens: entry.tokens,
        usd: entry.usd,
    };
    appendJsonl(ledgerPath, [line]);
    return line;
}

/**
 * Why a ledger line isn't a valid SpendEntry, or null if it is.
 * @param {any} entry
 * @returns {string | null}
 */
function invalidEntryReason(entry) {
    if (!entry || typeof entry !== "object") return "not an object";
    for (const field of ["ts", "caller", "provider", "model"]) {
        if (typeof entry[field] !== "string" || entry[field].trim() === "") return `${field} must be a non-empty string`;
    }
    if (Number.isNaN(Date.parse(entry.ts))) return "ts is not a date";
    for (const field of ["inputs", "tokens"]) {
        if (!Number.isInteger(entry[field]) || entry[field] < 0) return `${field} must be a non-negative integer`;
    }
    if (typeof entry.usd !== "number" || !Number.isFinite(entry.usd) || entry.usd < 0) return "usd must be a non-negative number";
    return null;
}

/**
 * Read the ledger. A missing file is an empty ledger. Lines that don't parse or aren't valid entries are
 * counted in `malformed` (a report must say so: the total may then be incomplete).
 *
 * @param {{ ledgerPath?: string }} [opts]
 * @returns {{ entries: SpendEntry[], malformed: number }}
 */
export function readLedger({ledgerPath = SPEND_LEDGER_PATH} = {}) {
    const {records, malformed} = readJsonl(ledgerPath);
    /** @type {SpendEntry[]} */
    const entries = [];
    let invalid = 0;
    for (const record of records) {
        if (invalidEntryReason(record)) invalid++;
        else entries.push(/** @type {SpendEntry} */ (record));
    }
    return {entries, malformed: malformed + invalid};
}

/**
 * @param {Date} a
 * @param {Date} b
 * @returns {boolean} Same calendar day in local time.
 */
function sameLocalDay(a, b) {
    return a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
}

/**
 * @typedef {object} SpendTotals
 * @property {number} usd
 * @property {number} tokens
 * @property {number} requests - Paid API requests (lines with inputs > 0).
 * @property {number} cachedCalls - embed() calls served entirely from the cache (lines with inputs 0, $0).
 */

/**
 * @typedef {object} SpendSummary
 * @property {string} ledgerPath
 * @property {SpendTotals} total
 * @property {SpendTotals} today - Local calendar day of `now`.
 * @property {Record<string, SpendTotals>} byCaller
 * @property {Record<string, SpendTotals>} byModel
 * @property {number} malformed - Ledger lines skipped; non-zero means the total may be incomplete.
 * @property {number} hardStopUsd
 */

/** @returns {SpendTotals} */
function emptyTotals() {
    return {usd: 0, tokens: 0, requests: 0, cachedCalls: 0};
}

/**
 * @param {SpendTotals} totals
 * @param {SpendEntry} entry
 */
function addEntry(totals, entry) {
    totals.usd += entry.usd;
    totals.tokens += entry.tokens;
    if (entry.inputs > 0) totals.requests++;
    else totals.cachedCalls++;
}

/**
 * Totals of the ledger: overall, today, per caller and per model.
 * @param {{ ledgerPath?: string, now?: Date, hardStopUsd?: number }} [opts]
 * @returns {SpendSummary}
 */
export function summarizeSpend({ledgerPath = SPEND_LEDGER_PATH, now = new Date(), hardStopUsd = SPEND_HARD_STOP_USD} = {}) {
    const {entries, malformed} = readLedger({ledgerPath});
    const total = emptyTotals();
    const today = emptyTotals();
    // No prototype: a caller or model named "__proto__" or "toString" must get its own totals.
    /** @type {Record<string, SpendTotals>} */
    const byCaller = Object.create(null);
    /** @type {Record<string, SpendTotals>} */
    const byModel = Object.create(null);
    for (const entry of entries) {
        addEntry(total, entry);
        if (sameLocalDay(new Date(entry.ts), now)) addEntry(today, entry);
        addEntry((byCaller[entry.caller] ??= emptyTotals()), entry);
        addEntry((byModel[entry.model] ??= emptyTotals()), entry);
    }
    return {ledgerPath, total, today, byCaller, byModel, malformed, hardStopUsd};
}

/**
 * Throw before a paid request that would take today's total past the hard stop (PRD §10.5).
 * Not overridable by --yes: past the hard stop, work stops and the owner is asked.
 *
 * @param {number} addUsd - Estimated cost of the request about to be sent.
 * @param {{ ledgerPath?: string, now?: Date, hardStopUsd?: number, inFlightUsd?: number }} [opts]
 *   inFlightUsd: cost of requests already sent but not yet in the ledger (concurrent calls), counted as spent.
 */
export function assertUnderHardStop(addUsd, {ledgerPath = SPEND_LEDGER_PATH, now = new Date(), hardStopUsd = SPEND_HARD_STOP_USD, inFlightUsd = 0} = {}) {
    const {today} = summarizeSpend({ledgerPath, now, hardStopUsd});
    const spent = today.usd + inFlightUsd;
    if (spent + addUsd > hardStopUsd) {
        const pending = inFlightUsd > 0 ? ` (including ${formatUsd(inFlightUsd)} in flight)` : "";
        throw new Error(
            `Spend guard: hard stop. Today's spend is ${formatUsd(spent)}${pending} and this request would add about ` +
            `${formatUsd(addUsd)}, past SPEND_HARD_STOP_USD (${formatUsd(hardStopUsd)}). Nothing was sent; ask the owner before going on.`
        );
    }
}

/** Cost of requests sent but not yet ledgered, per ledger file, shared by every provider in the process. */
/** @type {Map<string, number>} */
const inFlight = new Map();

/**
 * Check the hard stop and reserve `usd` for a request in one synchronous step, so concurrent embed() calls
 * can't all pass the check against the same ledger total. Call the returned release() once the request has
 * finished and its ledger line is written (or it failed).
 *
 * @param {number} usd - Estimated cost of the request.
 * @param {{ ledgerPath?: string, now?: Date, hardStopUsd?: number }} [opts]
 * @returns {() => void} release
 */
export function reserveSpend(usd, {ledgerPath = SPEND_LEDGER_PATH, now = new Date(), hardStopUsd = SPEND_HARD_STOP_USD} = {}) {
    const reserved = inFlight.get(ledgerPath) ?? 0;
    assertUnderHardStop(usd, {ledgerPath, now, hardStopUsd, inFlightUsd: reserved});
    inFlight.set(ledgerPath, reserved + usd);
    let released = false;
    return () => {
        if (released) return;
        released = true;
        const left = (inFlight.get(ledgerPath) ?? 0) - usd;
        if (left > 1e-12) inFlight.set(ledgerPath, left);
        else inFlight.delete(ledgerPath);
    };
}

// ---------------------------------------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------------------------------------

/**
 * Dollars for humans. Zero is "$0.00"; small amounts keep enough digits to stay visible
 * (a full index is about $0.008, a query embedding about $0.0000002).
 * @param {number} usd
 * @returns {string}
 */
export function formatUsd(usd) {
    if (usd === 0) return "$0.00";
    if (usd >= 1) return `$${usd.toFixed(2)}`;
    if (usd >= 0.01) return `$${usd.toFixed(4)}`;
    const digits = usd.toFixed(10).replace(/0+$/, "");
    return /[1-9]/.test(digits) ? `$${digits}` : "<$0.0000000001";
}

/**
 * @param {SpendTotals} t
 * @returns {string}
 */
function describeTotals(t) {
    const cached = t.cachedCalls > 0 ? `, ${t.cachedCalls} cache-only call${t.cachedCalls === 1 ? "" : "s"}` : "";
    return `${formatUsd(t.usd)} (${t.requests} API request${t.requests === 1 ? "" : "s"}, ${t.tokens} tokens${cached})`;
}

/**
 * The text `npm run spend` prints.
 * @param {SpendSummary} s
 * @returns {string}
 */
export function formatSpendReport(s) {
    const lines = [
        `Spend ledger: ${s.ledgerPath}`,
        `Total: ${describeTotals(s.total)}`,
        `Today: ${describeTotals(s.today)} of the ${formatUsd(s.hardStopUsd)} daily hard stop`,
    ];
    const callers = Object.keys(s.byCaller).sort();
    if (callers.length > 0) {
        lines.push("By caller:");
        for (const caller of callers) lines.push(`  ${caller}: ${describeTotals(s.byCaller[caller])}`);
    }
    const models = Object.keys(s.byModel).sort();
    if (models.length > 0) {
        lines.push("By model:");
        for (const model of models) lines.push(`  ${model}: ${describeTotals(s.byModel[model])}`);
    }
    if (s.malformed > 0) {
        lines.push(`WARNING: ${s.malformed} ledger line(s) could not be read and are not counted; the total may be too low.`);
    }
    return lines.join("\n");
}
