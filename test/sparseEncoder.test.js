import {describe, expect, it} from "vitest";
import {BM25_B, BM25_K1, SPARSE_ENCODER_VERSION} from "../src/config.js";
import {buildBM25Index, scoreBM25} from "../src/retrieval/bm25Memory.js";
import {encodeDocuments, encodeQuery, fnv1a32, sparseVectorProblems, termFrequencies} from "../src/retrieval/sparseEncoder.js";
import {tokenizeText} from "../src/tokenizeText.js";

/** A chunk as the encoder sees it: only searchText matters (payload for bm25Memory's parity check). */
const chunk = (searchText, id = searchText) => ({chunkId: id, searchText, payload: {chunkId: id}});

/** Two terms with the same fnv1a32 index (found by brute force; digits keep them away from the stemmer). */
const COLLIDING = ["t439599", "t622382"];
const COLLISION_INDEX = 2481609986;

/** A known paper chunk (A2.1): searchText as prepareChunks builds it, "Title — Section: text". */
const KNOWN = chunk(
    "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection — 3 Self-RAG › 3.1 Problem Formalization: " +
    "Given an input prompt x and preceding generation y<t, the model decodes the next output segment. Self-RAG retrieves passages " +
    "on demand and critiques its own generation with reflection tokens; retrieval is skipped when it does not help."
);

/**
 * What Qdrant computes for a query against points with `modifier: "idf"`: Σ over shared indices of
 * idf(index) · queryValue · docValue, with idf = ln(1 + (N − df + 0.5)/(df + 0.5)) over the stored vectors.
 */
function qdrantIdfScores(docVectors, queryVector) {
    const N = docVectors.length;
    const df = new Map();
    for (const v of docVectors) for (const i of v.indices) df.set(i, (df.get(i) ?? 0) + 1);
    return docVectors.map((v) => {
        const at = new Map(v.indices.map((i, k) => [i, v.values[k]]));
        let score = 0;
        queryVector.indices.forEach((i, k) => {
            if (!at.has(i)) return;
            const n = df.get(i);
            score += Math.log(1 + (N - n + 0.5) / (n + 0.5)) * queryVector.values[k] * at.get(i);
        });
        return score;
    });
}

describe("fnv1a32", () => {
    it("matches the published FNV-1a 32-bit test vectors", () => {
        expect(fnv1a32("")).toBe(0x811c9dc5);
        expect(fnv1a32("a")).toBe(0xe40c292c);
        expect(fnv1a32("foobar")).toBe(0xbf9cf968);
    });

    it("hashes UTF-8 bytes and always returns an unsigned 32-bit integer", () => {
        for (const t of ["retriev", "über", "日本語", "x".repeat(500)]) {
            const h = fnv1a32(t);
            expect(Number.isInteger(h)).toBe(true);
            expect(h).toBeGreaterThanOrEqual(0);
            expect(h).toBeLessThanOrEqual(0xffffffff);
        }
        expect(fnv1a32("über")).not.toBe(fnv1a32("uber"));
    });

    it("the collision fixture really collides", () => {
        expect(fnv1a32(COLLIDING[0])).toBe(COLLISION_INDEX);
        expect(fnv1a32(COLLIDING[1])).toBe(COLLISION_INDEX);
        expect(tokenizeText(COLLIDING.join(" "))).toEqual(COLLIDING);
    });
});

describe("termFrequencies", () => {
    it("uses the bm25Memory tokenizer and stemmer (tokenizeText)", () => {
        const text = "Retrieval-augmented models retrieve the retrieved passages; Retrieval helps.";
        const {termFreq, length} = termFrequencies(text);
        const tokens = tokenizeText(text);
        expect(length).toBe(tokens.length);
        expect([...termFreq.keys()].sort()).toEqual([...new Set(tokens)].sort());
        expect(termFreq.get("retrieval")).toBe(2);
    });
});

describe("encodeDocuments (A2.1)", () => {
    it("gives the known chunk unique ascending indices and values > 0, the same on every run", () => {
        const first = encodeDocuments([KNOWN]);
        const second = encodeDocuments([structuredClone(KNOWN)]);
        const [v] = first.vectors;
        expect(sparseVectorProblems(v)).toEqual([]);
        expect(v.indices.length).toBe(new Set(tokenizeText(KNOWN.searchText)).size);
        for (let i = 1; i < v.indices.length; i++) expect(v.indices[i]).toBeGreaterThan(v.indices[i - 1]);
        expect(v.values.every((x) => x > 0)).toBe(true);
        expect(second).toEqual(first);
        // The indices are the fnv1a32 hashes of exactly the chunk's tokenizeText() terms.
        expect(v.indices).toEqual([...new Set(tokenizeText(KNOWN.searchText))].map(fnv1a32).sort((a, b) => a - b));
    });

    it("computes BM25-TF values with k1, b and the real average chunk length", () => {
        // "alpha beta beta": dl 3, tf(beta) 2; "gamma": dl 1. avgdl = 2.
        const enc = encodeDocuments([chunk("alpha beta beta"), chunk("gamma")], {k1: 1.2, b: 0.75});
        expect(enc.avgdl).toBe(2);
        expect(enc.totalTokens).toBe(4);
        const valueOf = (v, term) => v.values[v.indices.indexOf(fnv1a32(term))];
        // norm(A) = 1.2·(1 − 0.75 + 0.75·3/2) = 1.65; norm(B) = 1.2·(0.25 + 0.75·1/2) = 0.75
        expect(valueOf(enc.vectors[0], "beta")).toBeCloseTo(2 * 2.2 / (2 + 1.65), 12);
        expect(valueOf(enc.vectors[0], "alpha")).toBeCloseTo(2.2 / (1 + 1.65), 12);
        expect(valueOf(enc.vectors[1], "gamma")).toBeCloseTo(2.2 / (1 + 0.75), 12);
    });

    it("defaults to BM25_K1 / BM25_B from config.js and reports its version", () => {
        const enc = encodeDocuments([chunk("alpha beta")]);
        expect(enc.params).toEqual({k1: BM25_K1, b: BM25_B});
        expect(enc.version).toBe(SPARSE_ENCODER_VERSION);
        expect(enc.version).toBe("bm25tf_fnv1a32_v1");
    });

    it("reports avgdl, vocabulary size and no collisions for ordinary text", () => {
        const enc = encodeDocuments([chunk("dense retrieval models"), chunk("sparse retrieval with BM25 scores"), KNOWN]);
        const allTerms = new Set([chunk("dense retrieval models"), chunk("sparse retrieval with BM25 scores"), KNOWN].flatMap((c) => tokenizeText(c.searchText)));
        expect(enc.chunks).toBe(3);
        expect(enc.vocabularySize).toBe(allTerms.size);
        expect(enc.avgdl).toBeCloseTo(enc.totalTokens / 3, 12);
        expect(enc.collisions).toBe(0);
        expect(enc.collisionGroups).toEqual([]);
        expect(enc.mergedEntries).toBe(0);
    });

    it("sums the values of two terms that hash to one index and counts the collision", () => {
        const [a, b] = COLLIDING;
        const enc = encodeDocuments([chunk(`${a} ${b} ${b} other`), chunk(`${a} words`)], {k1: 1.2, b: 0.75});
        expect(enc.collisions).toBe(1);
        expect(enc.collisionGroups).toEqual([{index: COLLISION_INDEX, terms: [a, b]}]);
        expect(enc.mergedEntries).toBe(1); // only the first chunk holds both terms
        expect(enc.vocabularySize).toBe(4);
        const v = enc.vectors[0];
        expect(sparseVectorProblems(v)).toEqual([]);
        expect(v.indices).toHaveLength(2); // a and b merged, plus "other"
        const avgdl = (4 + 2) / 2;
        const norm = 1.2 * (1 - 0.75 + 0.75 * 4 / avgdl);
        const expected = 1 * 2.2 / (1 + norm) + 2 * 2.2 / (2 + norm);
        expect(v.values[v.indices.indexOf(COLLISION_INDEX)]).toBeCloseTo(expected, 12);
    });

    it("gives each chunk the same vector whatever the chunk order (only avgdl is shared)", () => {
        const chunks = [chunk("dense retrieval models"), chunk("sparse retrieval with BM25 scores"), KNOWN];
        const forward = encodeDocuments(chunks);
        const backward = encodeDocuments([...chunks].reverse());
        expect(backward.vectors.reverse()).toEqual(forward.vectors);
        expect(backward.avgdl).toBe(forward.avgdl);
    });

    it("handles an empty list and refuses a chunk without searchText", () => {
        expect(encodeDocuments([])).toMatchObject({vectors: [], avgdl: 0, collisions: 0, vocabularySize: 0, chunks: 0});
        expect(() => encodeDocuments([/** @type {any} */ ({text: "no searchText"})])).toThrow(/chunk 0 has no searchText/);
    });

    it("gives a chunk of stop words only an empty (valid) vector", () => {
        const enc = encodeDocuments([chunk("the and of"), chunk("retrieval")]);
        expect(enc.vectors[0]).toEqual({indices: [], values: []});
        expect(sparseVectorProblems(enc.vectors[0])).toEqual([]);
    });
});

describe("encodeQuery", () => {
    it("weights each unique query term 1, with ascending indices", () => {
        const v = encodeQuery("How does retrieval help? Retrieval, retrieval!");
        const terms = [...new Set(tokenizeText("How does retrieval help? Retrieval, retrieval!"))];
        expect(v.indices).toEqual(terms.map(fnv1a32).sort((a, b) => a - b));
        expect(v.values).toEqual(terms.map(() => 1));
        expect(sparseVectorProblems(v)).toEqual([]);
    });

    it("keeps a single value-1 entry for two query terms that share an index", () => {
        expect(encodeQuery(COLLIDING.join(" "))).toEqual({indices: [COLLISION_INDEX], values: [1]});
    });

    it("gives an empty vector for a query of stop words, and refuses a non-string", () => {
        expect(encodeQuery("what is the")).toEqual({indices: [], values: []});
        expect(() => encodeQuery(/** @type {any} */ (null))).toThrow(/must be a string/);
    });

    it("stems like bm25Memory: 'retrieved passages' meets a chunk saying 'retrieve passage'", () => {
        const doc = encodeDocuments([chunk("we retrieve a passage")]).vectors[0];
        const q = encodeQuery("retrieved passages");
        expect(q.indices.every((i) => doc.indices.includes(i))).toBe(true);
    });
});

describe("parity with the in-memory BM25 (R1m)", () => {
    const corpus = [
        chunk("Self-RAG — 3 Method: Self-RAG trains a model to retrieve passages on demand and to critique its own generation.", "c1"),
        chunk("HyDE — 3 Method: HyDE writes a hypothetical document with an instruction-following model, then embeds it for dense retrieval.", "c2"),
        chunk("RAPTOR — 3 Method: RAPTOR clusters chunks recursively and summarises each cluster, building a tree for retrieval.", "c3"),
        chunk("ColBERTv2 — 2 Background: Late interaction scores every query token against every passage token; retrieval quality rises.", "c4"),
        chunk("BM25 baseline — 4 Experiments: Sparse retrieval with BM25 remains a strong baseline for passage retrieval in many benchmarks.", "c5"),
        chunk("GraphRAG — 2 Approach: An entity knowledge graph is built from the source documents, then community summaries answer global questions.", "c6"),
    ];
    const queries = [
        "How does Self-RAG decide when to retrieve passages?",
        "hypothetical document embeddings for dense retrieval",
        "Which method builds a tree of cluster summaries?",
        "BM25 sparse retrieval baseline",
        "community summaries of an entity graph",
        "retrieval",
    ];

    it("Qdrant's idf-weighted dot product equals scoreBM25 for every chunk and query", () => {
        const {vectors} = encodeDocuments(corpus);
        const index = buildBM25Index(corpus);
        for (const q of queries) {
            const sparse = qdrantIdfScores(vectors, encodeQuery(q));
            const bm25 = new Map(scoreBM25(index, q, corpus.length, 0).map((r) => [r.chunkId, r.score]));
            corpus.forEach((c, i) => expect(sparse[i]).toBeCloseTo(bm25.get(c.chunkId) ?? 0, 9));
        }
    });

    it("uses the same avgdl as bm25Memory", () => {
        expect(encodeDocuments(corpus).avgdl).toBe(buildBM25Index(corpus).avgdl);
    });
});

describe("sparseVectorProblems", () => {
    it("accepts a valid vector and the empty vector", () => {
        expect(sparseVectorProblems({indices: [0, 5, 0xffffffff], values: [0.1, 1, 2]})).toEqual([]);
        expect(sparseVectorProblems({indices: [], values: []})).toEqual([]);
    });

    it("names every problem", () => {
        expect(sparseVectorProblems(null)).toEqual(["expected {indices: number[], values: number[]}"]);
        expect(sparseVectorProblems({indices: [1, 2], values: [1]}).join("\n")).toMatch(/2 indices but 1 values/);
        expect(sparseVectorProblems({indices: [2, 1], values: [1, 1]}).join("\n")).toMatch(/not above indices\[0\].*unique and ascending/);
        expect(sparseVectorProblems({indices: [3, 3], values: [1, 1]}).join("\n")).toMatch(/unique and ascending/);
        expect(sparseVectorProblems({indices: [-1], values: [1]}).join("\n")).toMatch(/not an integer in \[0, 4294967295\]/);
        expect(sparseVectorProblems({indices: [2 ** 32], values: [1]}).join("\n")).toMatch(/not an integer/);
        expect(sparseVectorProblems({indices: [1.5], values: [1]}).join("\n")).toMatch(/not an integer/);
        expect(sparseVectorProblems({indices: [1], values: [0]}).join("\n")).toMatch(/values\[0\] = 0 is not a finite number > 0/);
        expect(sparseVectorProblems({indices: [1], values: [NaN]}).join("\n")).toMatch(/not a finite number/);
    });
});
