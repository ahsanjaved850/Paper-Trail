import {describe, expect, it, vi} from "vitest";
import {COLLECTION_PREFIX, HYBRID_COLLECTION, QDRANT_PROTECTED_COLLECTIONS, collectionName} from "../src/config.js";
import {assertSaneRules, classifyCollection, classifyCollections, defaultRules, nameOverridesSet, parseArgs, runCleanup} from "../scripts/qdrant-cleanup.js";

const DENSE = collectionName();
const STALE_CHUNKER = `${COLLECTION_PREFIX}__te3s_1536__fixed_v1__dense`;
const STALE_MODEL = `${COLLECTION_PREFIX}__te3l_3072__section_v1__dense`;

/** What a real cluster could hold: ours (in use and stale), protected, and other people's collections. */
const CLUSTER = [
    "items",
    "testData",
    DENSE,
    HYBRID_COLLECTION,
    STALE_CHUNKER,
    STALE_MODEL,
    "papertrail",
    `${COLLECTION_PREFIX}_single_underscore`,
    `${COLLECTION_PREFIX}X__lookalike`,
    `x${COLLECTION_PREFIX}__lookalike`,
    `${COLLECTION_PREFIX.toUpperCase()}__shouty`,
];

/**
 * Fake Qdrant client: getCollections and deleteCollection only, with every call recorded.
 * @param {string[]} names
 * @param {{ deleteResult?: (name: string) => boolean | Promise<boolean> }} [opts]
 */
function fakeClient(names, {deleteResult = () => true} = {}) {
    const state = new Set(names);
    return {
        state,
        getCollections: vi.fn(async () => ({collections: [...state].map((name) => ({name}))})),
        deleteCollection: vi.fn(async (name) => {
            const ok = await deleteResult(name);
            if (ok) state.delete(name);
            return ok;
        }),
    };
}

/**
 * Run the CLI against a fake client and capture its output.
 * @param {string[]} argv
 * @param {{ client?: any, env?: Record<string, string>, rules?: any }} [opts]
 */
async function run(argv, {client = fakeClient(CLUSTER), env = {}, rules = undefined} = {}) {
    const out = [];
    const err = [];
    const getClient = vi.fn(() => client);
    const code = await runCleanup({argv, getClient, env, rules, log: (l) => out.push(l), error: (l) => err.push(l)});
    return {code, out: out.join("\n"), err: err.join("\n"), client, getClient};
}

describe("default rules", () => {
    it("use rag_papers__, protect items and testData, and keep the dense and hybrid collections", () => {
        const rules = defaultRules();
        expect(rules.prefix).toBe("rag_papers");
        expect(rules.inUse).toEqual(["rag_papers__te3s_1536__section_v1__dense", "rag_papers__te3s_1536__section_v1__hybrid"]);
        expect(rules.protectedNames).toEqual(["items", "testData"]);
        expect(rules.protectedNames).toBe(QDRANT_PROTECTED_COLLECTIONS);
    });
});

describe("classifyCollection", () => {
    const rules = defaultRules();

    it("keeps items and testData as protected", () => {
        expect(classifyCollection("items", rules).verdict).toBe("kept_protected");
        expect(classifyCollection("testData", rules).verdict).toBe("kept_protected");
    });

    it("keeps the dense and hybrid collections as in use", () => {
        expect(classifyCollection(DENSE, rules).verdict).toBe("kept_in_use");
        expect(classifyCollection(HYBRID_COLLECTION, rules).verdict).toBe("kept_in_use");
    });

    it("keeps every name without the exact rag_papers__ prefix as not ours", () => {
        for (const name of ["papertrail", "rag_papers", "rag_papers_", "rag_papers_x__y", "rag_papersX__y", "xrag_papers__y", "RAG_PAPERS__y", " rag_papers__y", "__rag_papers__y"]) {
            expect(classifyCollection(name, rules).verdict, name).toBe("kept_not_ours");
        }
    });

    it("marks only other rag_papers__ collections for deletion", () => {
        expect(classifyCollection(STALE_CHUNKER, rules).verdict).toBe("delete");
        expect(classifyCollection(STALE_MODEL, rules).verdict).toBe("delete");
        expect(classifyCollection("rag_papers__", rules).verdict).toBe("delete");
    });

    it("protection wins even over the prefix", () => {
        const custom = {...rules, protectedNames: ["rag_papers__keep_me"]};
        expect(classifyCollection("rag_papers__keep_me", custom).verdict).toBe("kept_protected");
    });

    it("classifyCollections sorts and de-duplicates", () => {
        const v = classifyCollections(["testData", "items", "items"], rules);
        expect(v.map((x) => x.name)).toEqual(["items", "testData"]);
    });
});

describe("assertSaneRules", () => {
    const base = defaultRules();
    it("accepts the defaults", () => {
        expect(() => assertSaneRules(base)).not.toThrow();
    });
    it("rejects an empty or odd prefix, which would match collections that are not ours", () => {
        for (const prefix of ["", "_", "rag_", "rag papers", "*", "rag/papers"]) {
            expect(() => assertSaneRules({...base, prefix, inUse: [`${prefix}__x`]}), JSON.stringify(prefix)).toThrow(/COLLECTION_PREFIX/);
        }
    });
    it("rejects in-use names outside the prefix", () => {
        expect(() => assertSaneRules({...base, inUse: ["items"]})).toThrow(/in-use collection/);
    });
});

describe("parseArgs", () => {
    it("is a dry run by default", () => {
        expect(parseArgs([])).toEqual({yes: false, help: false});
        expect(parseArgs(["--dry-run"])).toEqual({yes: false, help: false});
    });
    it("deletes only with --yes", () => {
        expect(parseArgs(["--yes"]).yes).toBe(true);
    });
    it("rejects --yes with --dry-run, and unknown arguments", () => {
        expect(() => parseArgs(["--yes", "--dry-run"])).toThrow(/cannot be combined/);
        expect(() => parseArgs(["-y"])).toThrow(/Unknown argument/);
        expect(() => parseArgs(["--force"])).toThrow(/Unknown argument/);
    });
});

describe("nameOverridesSet", () => {
    it("names the set overrides that change collection names", () => {
        expect(nameOverridesSet({})).toEqual([]);
        expect(nameOverridesSet({COLLECTION_PREFIX: "  "})).toEqual([]);
        expect(nameOverridesSet({CHUNKER: "fixed_v1", EMBEDDING_MODEL: "x", OTHER: "y"})).toEqual(["EMBEDDING_MODEL", "CHUNKER"]);
    });
});

describe("runCleanup", () => {
    it("dry run (default): lists every collection with its verdict and deletes nothing", async () => {
        const {code, out, client} = await run([]);
        expect(code).toBe(0);
        expect(client.getCollections).toHaveBeenCalledTimes(1);
        expect(client.deleteCollection).not.toHaveBeenCalled();
        for (const name of CLUSTER) expect(out).toContain(name);
        expect(out).toMatch(/keep\s+items\s+protected/);
        expect(out).toMatch(/keep\s+testData\s+protected/);
        expect(out).toMatch(/keep\s+papertrail\s+kept, not ours/);
        expect(out).toMatch(new RegExp(`DELETE\\s+${STALE_CHUNKER}`));
        expect(out).toContain("11 collection(s): 2 in use, 2 protected, 5 not ours, 2 stale.");
        expect(out).toContain("dry run, nothing deleted");
    });

    it("--dry-run behaves the same", async () => {
        const {code, client} = await run(["--dry-run"]);
        expect(code).toBe(0);
        expect(client.deleteCollection).not.toHaveBeenCalled();
    });

    it("--yes deletes only the stale rag_papers__ collections and prints each name", async () => {
        const {code, out, client} = await run(["--yes"]);
        expect(code).toBe(0);
        expect(client.deleteCollection.mock.calls.map((c) => c[0]).sort()).toEqual([STALE_CHUNKER, STALE_MODEL].sort());
        expect(out).toContain(`deleted ${STALE_CHUNKER}`);
        expect(out).toContain(`deleted ${STALE_MODEL}`);
        for (const name of CLUSTER.filter((n) => n !== STALE_CHUNKER && n !== STALE_MODEL)) expect(client.state.has(name), name).toBe(true);
    });

    it("--yes never deletes items, testData, the dense or the hybrid collection", async () => {
        const {client} = await run(["--yes"], {client: fakeClient(["items", "testData", DENSE, HYBRID_COLLECTION])});
        expect(client.deleteCollection).not.toHaveBeenCalled();
    });

    it("--yes with nothing stale deletes nothing", async () => {
        const {code, out, client} = await run(["--yes"], {client: fakeClient(["items", DENSE])});
        expect(code).toBe(0);
        expect(out).toContain("nothing to delete");
        expect(client.deleteCollection).not.toHaveBeenCalled();
        expect(out).toContain(`in-use collection ${HYBRID_COLLECTION} does not exist`);
    });

    it("refuses --yes when a collection-name override is set, without contacting Qdrant", async () => {
        const {code, err, getClient} = await run(["--yes"], {env: {CHUNKER: "fixed_v1"}});
        expect(code).toBe(1);
        expect(err).toMatch(/refusing --yes while CHUNKER is set/);
        expect(getClient).not.toHaveBeenCalled();
    });

    it("a dry run still works with an override set and says so", async () => {
        const {code, out, client} = await run([], {env: {COLLECTION_PREFIX: "rag_papers"}});
        expect(code).toBe(0);
        expect(out).toMatch(/COLLECTION_PREFIX set in the shell/);
        expect(client.deleteCollection).not.toHaveBeenCalled();
    });

    it("bad arguments fail before any Qdrant call", async () => {
        const getClient = vi.fn();
        await expect(runCleanup({argv: ["--yes", "--dry-run"], getClient, env: {}, log: () => {}, error: () => {}})).rejects.toThrow(/cannot be combined/);
        await expect(runCleanup({argv: ["--delete-all"], getClient, env: {}, log: () => {}, error: () => {}})).rejects.toThrow(/Unknown argument/);
        expect(getClient).not.toHaveBeenCalled();
    });

    it("--help prints usage without contacting Qdrant", async () => {
        const {code, out, getClient} = await run(["--help"]);
        expect(code).toBe(0);
        expect(out).toMatch(/Usage/);
        expect(getClient).not.toHaveBeenCalled();
    });

    it("a failed listing deletes nothing", async () => {
        const client = {getCollections: vi.fn(async () => { throw new Error("unauthorized"); }), deleteCollection: vi.fn()};
        await expect(runCleanup({argv: ["--yes"], getClient: () => client, env: {}, log: () => {}, error: () => {}})).rejects.toThrow(/unauthorized/);
        expect(client.deleteCollection).not.toHaveBeenCalled();
    });

    it("an unexpected listing shape deletes nothing", async () => {
        for (const res of [null, {}, {collections: [{}]}, {collections: [{name: ""}]}]) {
            const client = {getCollections: vi.fn(async () => res), deleteCollection: vi.fn()};
            await expect(runCleanup({argv: ["--yes"], getClient: () => client, env: {}, log: () => {}, error: () => {}})).rejects.toThrow(/Unexpected getCollections/);
            expect(client.deleteCollection).not.toHaveBeenCalled();
        }
    });

    it("a failed delete is reported, the rest still run, and the exit code is 1", async () => {
        const client = fakeClient(CLUSTER, {deleteResult: (name) => name !== STALE_CHUNKER});
        const {code, out, err} = await run(["--yes"], {client});
        expect(code).toBe(1);
        expect(err).toContain(`failed to delete ${STALE_CHUNKER}`);
        expect(out).toContain(`deleted ${STALE_MODEL}`);
        expect(out).toContain("deleted 1 of 2 collection(s).");
    });

    it("refuses odd rules before contacting Qdrant", async () => {
        const getClient = vi.fn();
        await expect(runCleanup({argv: [], getClient, env: {}, rules: {prefix: "", inUse: ["__x"], protectedNames: []}, log: () => {}, error: () => {}})).rejects.toThrow(/COLLECTION_PREFIX/);
        expect(getClient).not.toHaveBeenCalled();
    });
});
