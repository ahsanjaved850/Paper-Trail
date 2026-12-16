// `npm run qdrant:cleanup`: list every Qdrant collection with a verdict, and delete stale PaperTrail
// collections only when asked (STEP2_PLAN A4).
//
//   npm run qdrant:cleanup                  dry run (the default): list every collection, delete nothing
//   npm run qdrant:cleanup -- --dry-run     the same, said explicitly
//   npm run qdrant:cleanup -- --yes         delete the collections listed as "delete", printing each name
//
// Network: a dry run makes two Qdrant reads: the client's version check (GET /, done by the shared client in
// clients.js when it is created) and the collection list (GET /collections). With --yes, one delete per candidate.
//
// A collection is a candidate for deletion only if all of these hold (checked in this order):
//   1. It is not in QDRANT_PROTECTED_COLLECTIONS (`items`, `testData`: owner decision, never deleted).
//   2. Its name starts with `${COLLECTION_PREFIX}__` ("rag_papers__"). Anything else is "kept, not ours".
//   3. It is not a collection the pipeline uses: the dense collection (collectionName()) or HYBRID_COLLECTION.
// Every other collection is listed and never touched.
//
// --yes is refused when COLLECTION_PREFIX, EMBEDDING_MODEL or CHUNKER is set in the shell. Those overrides
// change collectionName() and HYBRID_COLLECTION, so the collections the pipeline really uses could show up as
// candidates. A dry run still works with them and says so.

import {pathToFileURL} from "node:url";
import {COLLECTION_PREFIX, HYBRID_COLLECTION, QDRANT_PROTECTED_COLLECTIONS, collectionName} from "../src/config.js";
import {getQdrant} from "../src/clients.js";

/**
 * Environment variables that config.js reads and that change collection names (collectionName() and
 * HYBRID_COLLECTION). Not tunables: the names of config.js's own overrides, used only by the --yes guard.
 */
const NAME_OVERRIDE_VARS = Object.freeze(["COLLECTION_PREFIX", "EMBEDDING_MODEL", "CHUNKER"]);

const USAGE = "Usage: npm run qdrant:cleanup [-- --dry-run | --yes]   (dry run is the default; --yes deletes)";

/** @typedef {"delete" | "kept_protected" | "kept_not_ours" | "kept_in_use"} Verdict */

/**
 * @typedef {object} CleanupRules
 * @property {string} prefix - COLLECTION_PREFIX; candidates start with `${prefix}__`.
 * @property {readonly string[]} inUse - Collections the pipeline uses (dense and hybrid): never deleted.
 * @property {readonly string[]} protectedNames - QDRANT_PROTECTED_COLLECTIONS: never deleted.
 */

/** The rules from config.js. */
export function defaultRules() {
    return /** @type {CleanupRules} */ ({
        prefix: COLLECTION_PREFIX,
        inUse: Object.freeze([collectionName(), HYBRID_COLLECTION]),
        protectedNames: QDRANT_PROTECTED_COLLECTIONS,
    });
}

/**
 * Check the rules themselves. An empty or odd prefix would make `${prefix}__` match collections that are
 * not ours (an empty prefix matches any name starting with "__").
 * @param {CleanupRules} rules
 */
export function assertSaneRules(rules) {
    if (typeof rules.prefix !== "string" || !/^[A-Za-z0-9][A-Za-z0-9_-]*$/.test(rules.prefix) || rules.prefix.endsWith("_")) {
        throw new Error(`Refusing to run: COLLECTION_PREFIX "${rules.prefix}" must be letters, digits, "_" or "-", start with a letter or digit and not end with "_".`);
    }
    const ours = `${rules.prefix}__`;
    for (const name of rules.inUse) {
        if (typeof name !== "string" || !name.startsWith(ours)) {
            throw new Error(`Refusing to run: the in-use collection "${name}" does not start with "${ours}".`);
        }
    }
}

/**
 * The verdict for one collection name. Pure.
 * @param {string} name
 * @param {CleanupRules} rules
 * @returns {{ name: string, verdict: Verdict, reason: string }}
 */
export function classifyCollection(name, rules) {
    if (rules.protectedNames.includes(name)) return {name, verdict: "kept_protected", reason: "protected (QDRANT_PROTECTED_COLLECTIONS)"};
    if (!name.startsWith(`${rules.prefix}__`)) return {name, verdict: "kept_not_ours", reason: `kept, not ours (no "${rules.prefix}__" prefix)`};
    if (rules.inUse.includes(name)) return {name, verdict: "kept_in_use", reason: "kept, in use by the pipeline"};
    return {name, verdict: "delete", reason: `stale "${rules.prefix}__" collection, not in use`};
}

/**
 * Verdicts for every collection, sorted by name. Pure.
 * @param {string[]} names
 * @param {CleanupRules} rules
 */
export function classifyCollections(names, rules) {
    assertSaneRules(rules);
    return [...new Set(names)].sort().map((name) => classifyCollection(name, rules));
}

/**
 * Names of the collection-name overrides set in an environment.
 * @param {Record<string, string | undefined>} env
 * @returns {string[]}
 */
export function nameOverridesSet(env) {
    return NAME_OVERRIDE_VARS.filter((v) => typeof env[v] === "string" && env[v].trim() !== "");
}

/**
 * @param {string[]} argv
 * @returns {{ yes: boolean, help: boolean }}
 */
export function parseArgs(argv) {
    let yes = false;
    let dryRun = false;
    let help = false;
    for (const a of argv) {
        if (a === "--yes") yes = true;
        else if (a === "--dry-run") dryRun = true;
        else if (a === "--help" || a === "-h") help = true;
        else throw new Error(`Unknown argument "${a}". ${USAGE}`);
    }
    if (yes && dryRun) throw new Error(`--yes and --dry-run cannot be combined. ${USAGE}`);
    return {yes, help};
}

/**
 * List the collections of a client. Accepts the REST client's `{collections: [{name}]}` shape only.
 * @param {{ getCollections(): Promise<any> }} client
 * @returns {Promise<string[]>}
 */
async function listCollectionNames(client) {
    const res = await client.getCollections();
    if (!res || !Array.isArray(res.collections)) throw new Error("Unexpected getCollections() response: no collections array.");
    return res.collections.map((c, i) => {
        if (!c || typeof c.name !== "string" || c.name === "") throw new Error(`Unexpected getCollections() response: collection ${i} has no name.`);
        return c.name;
    });
}

const LABEL = /** @type {Record<Verdict, string>} */ ({
    delete: "DELETE",
    kept_protected: "keep",
    kept_not_ours: "keep",
    kept_in_use: "keep",
});

/**
 * The cleanup itself. Returns the exit code.
 * @param {object} args
 * @param {string[]} args.argv
 * @param {() => { getCollections(): Promise<any>, deleteCollection(name: string): Promise<boolean> }} args.getClient - Called only after the arguments are valid.
 * @param {CleanupRules} [args.rules]
 * @param {Record<string, string | undefined>} [args.env] - For the --yes guard; defaults to process.env.
 * @param {(line: string) => void} [args.log]
 * @param {(line: string) => void} [args.error]
 * @returns {Promise<number>}
 */
export async function runCleanup({argv, getClient, rules = defaultRules(), env = process.env, log = console.log, error = console.error}) {
    const opts = parseArgs(argv);
    if (opts.help) {
        log(USAGE);
        return 0;
    }
    assertSaneRules(rules);
    const overrides = nameOverridesSet(env);
    if (opts.yes && overrides.length > 0) {
        error(`qdrant:cleanup: refusing --yes while ${overrides.join(", ")} ${overrides.length === 1 ? "is" : "are"} set: collection names would not be the default ones, so a collection in use could look stale. Unset ${overrides.length === 1 ? "it" : "them"}, or run a dry run.`);
        return 1;
    }

    const client = getClient();
    const verdicts = classifyCollections(await listCollectionNames(client), rules);
    const width = Math.max(4, ...verdicts.map((v) => v.name.length));
    log(`qdrant:cleanup: ${opts.yes ? "DELETE MODE (--yes)" : "dry run (nothing is deleted)"}; prefix "${rules.prefix}__"; in use: ${rules.inUse.join(", ")}; protected: ${rules.protectedNames.join(", ")}`);
    if (overrides.length > 0) log(`qdrant:cleanup: note: ${overrides.join(", ")} set in the shell, so the in-use names above are not the default ones; --yes is refused.`);
    log("");
    for (const v of verdicts) log(`  ${LABEL[v.verdict].padEnd(6)}  ${v.name.padEnd(width)}  ${v.reason}`);
    log("");

    const candidates = verdicts.filter((v) => v.verdict === "delete");
    const count = (verdict) => verdicts.filter((v) => v.verdict === verdict).length;
    log(`qdrant:cleanup: ${verdicts.length} collection(s): ${count("kept_in_use")} in use, ${count("kept_protected")} protected, ${count("kept_not_ours")} not ours, ${candidates.length} stale.`);
    for (const name of rules.inUse) {
        if (!verdicts.some((v) => v.name === name)) log(`qdrant:cleanup: note: in-use collection ${name} does not exist on this cluster.`);
    }

    if (!opts.yes) {
        log(candidates.length === 0 ? "qdrant:cleanup: nothing to delete." : `qdrant:cleanup: dry run, nothing deleted. Re-run with --yes to delete the ${candidates.length} collection(s) marked DELETE.`);
        return 0;
    }
    if (candidates.length === 0) {
        log("qdrant:cleanup: nothing to delete.");
        return 0;
    }

    let failed = 0;
    for (const {name} of candidates) {
        // Belt and braces: re-check the verdict right before each delete.
        if (classifyCollection(name, rules).verdict !== "delete") throw new Error(`internal error: ${name} is not a deletion candidate.`);
        try {
            const ok = await client.deleteCollection(name);
            if (ok === false) throw new Error("Qdrant returned false");
            log(`qdrant:cleanup: deleted ${name}`);
        } catch (err) {
            failed++;
            error(`qdrant:cleanup: failed to delete ${name}: ${err instanceof Error ? err.message : String(err)}`);
        }
    }
    log(`qdrant:cleanup: deleted ${candidates.length - failed} of ${candidates.length} collection(s).`);
    return failed > 0 ? 1 : 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    runCleanup({argv: process.argv.slice(2), getClient: getQdrant}).then((code) => {
        process.exitCode = code;
    }, (err) => {
        console.error(`qdrant:cleanup failed: ${err instanceof Error ? err.message : String(err)}`);
        process.exitCode = 1;
    });
}
