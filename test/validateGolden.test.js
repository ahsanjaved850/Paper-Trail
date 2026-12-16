import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterAll, beforeAll, describe, expect, it, vi} from "vitest";
import {countWords, parseGolden} from "../src/eval/goldenSchema.js";
import {corpusPaperIds, main, validateGolden} from "../src/eval/validateGolden.js";

const RAG = "2005.11401v4";
const SELF_RAG = "2310.11511v1";

/** Toy normalised paper texts (CleanedPaper.fullText). */
const PAPERS = {
    [RAG]:
        "3 Models\nWe combine a pre-trained retriever (Query Encoder + Document Index)\n" +
        "with a pre-trained seq2seq model (Generator) and fine-tune end-to-end.",
    [SELF_RAG]:
        "We introduce Self-RAG, which trains a single LM that adaptively retrieves\n" +
        "passages on demand and reflects on retrieved passages using special tokens, called reflection tokens.",
};

/** A hand-made 3-question golden set: 2 answerable (one cross-paper), 1 unanswerable. */
function goldenFixture() {
    return [
        {
            id: "q001", split: "dev", type: "factoid", difficulty: "easy",
            question: "What two components does RAG combine?",
            answerable: true,
            reference_answer: "A pre-trained retriever and a pre-trained seq2seq generator, fine-tuned together.",
            key_facts: ["pre-trained retriever", "seq2seq generator", "fine-tuned end-to-end"],
            evidence: [{
                paper_id: RAG,
                quote: "We combine a pre-trained retriever (Query Encoder + Document Index) with a pre-trained seq2seq model (Generator)",
                required: true,
            }],
            absent_terms: [], tags: ["lexical_overlap:high"], source: "human", reviewed: true,
        },
        {
            id: "q002", split: "test", type: "cross_paper", difficulty: "med",
            question: "How do RAG and Self-RAG differ in when they retrieve?",
            answerable: true,
            reference_answer: "RAG always retrieves; Self-RAG retrieves on demand and critiques with reflection tokens.",
            key_facts: ["Self-RAG retrieves on demand", "reflection tokens"],
            evidence: [
                {paper_id: SELF_RAG, quote: "trains a single LM that adaptively retrieves passages on demand and reflects on retrieved passages", required: true},
                {paper_id: RAG, quote: "Document Index) with a pre-trained seq2seq model (Generator) and fine-tune end-to-end.", required: false},
            ],
            absent_terms: [], tags: [], source: "human", reviewed: false,
        },
        {
            id: "q003", split: "test", type: "unanswerable", difficulty: "easy",
            question: "What is the capital of France?",
            answerable: false,
            reference_answer: "Not answerable from the papers.",
            key_facts: [], evidence: [],
            absent_terms: ["capital of France", "Paris"], tags: ["off_topic"], source: "human", reviewed: true,
        },
    ];
}

describe("golden schema", () => {
    it("accepts the hand-made 3-question set", () => {
        const result = parseGolden(goldenFixture());
        expect(result.ok).toBe(true);
    });

    it("counts words on whitespace", () => {
        expect(countWords("  one two\nthree  ")).toBe(3);
        expect(countWords("")).toBe(0);
    });

    /** @param {(items: any[]) => void} mutate */
    const errorsAfter = (mutate) => {
        const items = goldenFixture();
        mutate(items);
        return parseGolden(items).errors;
    };

    it("rejects bad records with readable, located messages", () => {
        expect(errorsAfter((g) => { g[0].evidence[0].quote = "too short to count"; })).toEqual([
            "q001.evidence[0].quote: must be 10-40 words",
        ]);
        expect(errorsAfter((g) => { g[2].absent_terms = []; })).toEqual([
            "q003.absent_terms: an unanswerable question needs absent_terms",
        ]);
        expect(errorsAfter((g) => { g[2].answerable = true; })).toContain(
            'q003.answerable: answerable must be false exactly when type is "unanswerable"'
        );
        expect(errorsAfter((g) => { g[1].evidence = [g[1].evidence[0]]; })).toEqual([
            "q002.evidence: a cross_paper question needs evidence from at least 2 papers",
        ]);
        expect(errorsAfter((g) => { g[0].evidence[0].required = false; })).toEqual([
            "q001.evidence: at least one evidence quote must be required",
        ]);
        expect(errorsAfter((g) => { g[0].evidence[0].paper_id = "2005.11401"; })[0]).toMatch(/^q001\.evidence\[0\]\.paper_id: must be an arXiv id with version/);
        expect(errorsAfter((g) => { g[2].id = "q001"; })).toEqual(['q001.id: duplicate id "q001" (also at index 0)']);
        expect(errorsAfter((g) => { g[0].split = "train"; })[0]).toMatch(/^q001\.split: /);
        expect(errorsAfter((g) => { g[0].extra = 1; })[0]).toMatch(/^q001: /); // unknown fields are refused
        expect(errorsAfter((g) => { g[0].id = "17"; })[0]).toBe('[0].id: must look like "q017"');
    });

    it("rejects an empty file and a non-array", () => {
        expect(parseGolden([]).ok).toBe(false);
        expect(parseGolden({questions: []}).ok).toBe(false);
    });

    it("enforces the answerable-record rules (evidence, key facts, no absent_terms)", () => {
        expect(errorsAfter((g) => { g[0].evidence = []; })).toEqual([
            "q001.evidence: an answerable question needs at least one evidence quote",
        ]);
        expect(errorsAfter((g) => { g[0].key_facts = []; })).toEqual([
            "q001.key_facts: an answerable question needs at least one key fact",
        ]);
        expect(errorsAfter((g) => { g[0].absent_terms = ["Paris"]; })).toEqual([
            "q001.absent_terms: absent_terms is only for unanswerable questions",
        ]);
        expect(errorsAfter((g) => { g[0].answerable = false; })).toEqual([
            'q001.answerable: answerable must be false exactly when type is "unanswerable"',
            "q001.evidence: an unanswerable question must have no evidence",
            "q001.absent_terms: an unanswerable question needs absent_terms",
        ]);
    });

    it("quote length: 10 and 40 words pass, 9 and 41 fail", () => {
        const words = (/** @type {number} */ n) => Array.from({length: n}, (_, i) => `w${i}`).join(" ");
        expect(errorsAfter((g) => { g[0].evidence[0].quote = words(10); })).toEqual([]);
        expect(errorsAfter((g) => { g[0].evidence[0].quote = words(40); })).toEqual([]);
        expect(errorsAfter((g) => { g[0].evidence[0].quote = words(9); })).toEqual(["q001.evidence[0].quote: must be 10-40 words"]);
        expect(errorsAfter((g) => { g[0].evidence[0].quote = words(41); })).toEqual(["q001.evidence[0].quote: must be 10-40 words"]);
    });

    it("rejects blank strings, unknown evidence fields and values outside the enums", () => {
        expect(errorsAfter((g) => { g[0].question = "   "; })).toEqual(["q001.question: must not be empty"]);
        expect(errorsAfter((g) => { g[0].reference_answer = ""; })).toEqual(["q001.reference_answer: must not be empty"]);
        expect(errorsAfter((g) => { g[0].key_facts = ["ok", " "]; })).toEqual(["q001.key_facts[1]: must not be empty"]);
        expect(errorsAfter((g) => { g[0].evidence[0].page = 3; })[0]).toMatch(/^q001\.evidence\[0\]: /);
        expect(errorsAfter((g) => { g[0].evidence[0].required = "yes"; })[0]).toMatch(/^q001\.evidence\[0\]\.required: /);
        expect(errorsAfter((g) => { g[0].type = "opinion"; })[0]).toMatch(/^q001\.type: /);
        expect(errorsAfter((g) => { g[0].difficulty = "medium"; })[0]).toMatch(/^q001\.difficulty: /);
        expect(errorsAfter((g) => { g[0].source = "llm"; })[0]).toMatch(/^q001\.source: /);
        expect(errorsAfter((g) => { delete g[0].reviewed; })[0]).toMatch(/^q001\.reviewed: /);
    });
});

describe("validateGolden", () => {
    it("schema-only mode needs no papers and reports counts", () => {
        const result = validateGolden({data: goldenFixture(), schemaOnly: true});
        expect(result).toMatchObject({ok: true, mode: "schema-only", errors: [], warnings: []});
        expect(result.stats).toEqual({
            total: 3,
            reviewed: 2,
            reviewedUnanswerable: 1,
            bySplit: {dev: {answerable: 1, unanswerable: 0}, test: {answerable: 1, unanswerable: 1}},
            byType: {factoid: 1, cross_paper: 1, unanswerable: 1},
        });
    });

    it("full mode passes when every quote resolves and no absent_term is in the corpus", () => {
        const result = validateGolden({data: goldenFixture(), papers: PAPERS});
        expect(result.errors).toEqual([]);
        expect(result.ok).toBe(true);
        expect(result.mode).toBe("full");
    });

    it("full mode fails on a quote that is not verbatim, naming question, paper and quote", () => {
        const golden = goldenFixture();
        golden[0].evidence[0].quote = "We combine a pretrained retriever (Query Encoder + Document Index) with a pre-trained seq2seq model";
        const result = validateGolden({data: golden, papers: PAPERS});
        expect(result.ok).toBe(false);
        expect(result.errors).toEqual([
            `q001.evidence[0]: quote not found in ${RAG} (exact match on normalised text; copy it from the extracted text): "${golden[0].evidence[0].quote}"`,
        ]);
    });

    it("full mode fails on evidence from a paper outside the corpus", () => {
        const golden = goldenFixture();
        golden[0].evidence[0].paper_id = "2112.04426v3";
        const result = validateGolden({data: golden, papers: PAPERS});
        expect(result.errors).toEqual(["q001.evidence[0]: paper 2112.04426v3 is not in the corpus (or its text was not loaded)"]);
    });

    it("full mode fails when an absent_term occurs in a paper (case-insensitive, across line breaks)", () => {
        const golden = goldenFixture();
        golden[2].absent_terms = ["REFLECTION   tokens", "Paris"];
        const result = validateGolden({data: golden, papers: PAPERS});
        expect(result.ok).toBe(false);
        expect(result.errors).toHaveLength(1);
        expect(result.errors[0]).toMatch(new RegExp(`^q003: absent_term "REFLECTION   tokens" occurs in ${SELF_RAG.replace(".", "\\.")}: "\\.\\.\\..*reflection tokens`));
    });

    it("warns, without failing, when a quote occurs more than once", () => {
        const papers = {...PAPERS, [RAG]: `${PAPERS[RAG]}\n${PAPERS[RAG]}`};
        const result = validateGolden({data: goldenFixture(), papers});
        expect(result.ok).toBe(true);
        expect(result.warnings).toContain(`q001.evidence[0]: quote occurs 2 times in ${RAG}; the first occurrence is used`);
    });

    it("full mode without paper text is an error, not a silent pass", () => {
        const result = validateGolden({data: goldenFixture()});
        expect(result.ok).toBe(false);
        expect(result.errors[0]).toMatch(/needs the text of the corpus papers/);
    });

    it("schema errors stop the run before the paper checks", () => {
        const golden = goldenFixture();
        golden[2].evidence = golden[0].evidence;
        const result = validateGolden({data: golden, papers: PAPERS});
        expect(result).toMatchObject({ok: false, stats: null});
        expect(result.errors).toEqual(["q003.evidence: an unanswerable question must have no evidence"]);
    });

    it("minReviewed: passes at or under the reviewed count, fails above it naming the unreviewed ids", () => {
        expect(validateGolden({data: goldenFixture(), schemaOnly: true, minReviewed: 2}).ok).toBe(true);
        const result = validateGolden({data: goldenFixture(), schemaOnly: true, minReviewed: 3, fileLabel: "golden.json"});
        expect(result.ok).toBe(false);
        expect(result.errors).toEqual([
            "only 2/3 questions are reviewed; at least 3 must be. Approve the rest (set reviewed: true) in golden.json. Not yet reviewed: q002",
        ]);
        expect(result.stats?.reviewed).toBe(2);
    });

    it("minReviewed is checked in full mode too", () => {
        const result = validateGolden({data: goldenFixture(), papers: PAPERS, minReviewed: 40});
        expect(result.ok).toBe(false);
        expect(result.errors).toHaveLength(1);
        expect(result.errors[0]).toMatch(/^only 2\/3 questions are reviewed; at least 40 must be/);
    });
});

describe("CLI (npm run eval:validate)", () => {
    /** @type {string} */
    let dir;
    /** @type {string} */
    let goldenPath;
    /** @type {string} */
    let manifestPath;
    /** @type {string} */
    let textDir;

    beforeAll(() => {
        dir = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-golden-"));
        goldenPath = path.join(dir, "golden.json");
        manifestPath = path.join(dir, "manifest.json");
        textDir = path.join(dir, "text");
        fs.mkdirSync(textDir);
        fs.writeFileSync(goldenPath, JSON.stringify(goldenFixture(), null, 2));
        fs.writeFileSync(manifestPath, JSON.stringify([
            {id: "2005.11401", version: "v4"},
            {id: "2310.11511", version: "v1"},
            {id: "2112.04426", version: "v3", reserve: true},
        ]));
        for (const [paperId, text] of Object.entries(PAPERS)) fs.writeFileSync(path.join(textDir, `${paperId}.txt`), text);
        vi.spyOn(console, "log").mockImplementation(() => {});
        vi.spyOn(console, "error").mockImplementation(() => {});
    });

    afterAll(() => {
        vi.restoreAllMocks();
        fs.rmSync(dir, {recursive: true, force: true});
    });

    it("reads the non-reserve papers from the manifest", () => {
        expect(corpusPaperIds(manifestPath)).toEqual([RAG, SELF_RAG]);
    });

    it("--schema-only exits 0 for the 3-question file", () => {
        expect(main(["--schema-only", "--file", goldenPath])).toBe(0);
    });

    it("full mode exits 0 with all paper texts present", () => {
        expect(main(["--file", goldenPath, "--manifest", manifestPath, "--text-dir", textDir])).toBe(0);
    });

    it("full mode exits 1 on a bad quote and prints the reason", () => {
        const bad = goldenFixture();
        bad[1].evidence[0].quote = "trains a single LM that always retrieves passages on demand and reflects on retrieved passages";
        const badPath = path.join(dir, "bad.json");
        fs.writeFileSync(badPath, JSON.stringify(bad));
        const errorSpy = vi.mocked(console.error);
        errorSpy.mockClear();
        expect(main(["--file", badPath, "--manifest", manifestPath, "--text-dir", textDir])).toBe(1);
        expect(errorSpy.mock.calls.flat().join("\n")).toContain(`q002.evidence[0]: quote not found in ${SELF_RAG}`);
    });

    it("full mode exits 1 when a paper's text file is missing", () => {
        const emptyDir = path.join(dir, "empty");
        fs.mkdirSync(emptyDir, {recursive: true});
        expect(main(["--file", goldenPath, "--manifest", manifestPath, "--text-dir", emptyDir])).toBe(1);
    });

    it("--min-reviewed: exits 0 at the reviewed count, 1 above it", () => {
        expect(main(["--schema-only", "--file", goldenPath, "--min-reviewed", "2"])).toBe(0);
        const errorSpy = vi.mocked(console.error);
        errorSpy.mockClear();
        expect(main(["--schema-only", "--file", goldenPath, "--min-reviewed", "40"])).toBe(1);
        expect(errorSpy.mock.calls.flat().join("\n")).toContain("only 2/3 questions are reviewed; at least 40 must be");
    });

    it("refuses unknown arguments and missing values", () => {
        expect(() => main(["--bogus"])).toThrow(/Unknown argument "--bogus"/);
        expect(() => main(["--file"])).toThrow(/--file needs a value/);
        expect(() => main(["--min-reviewed"])).toThrow(/--min-reviewed needs a whole number/);
        expect(() => main(["--min-reviewed", "-1"])).toThrow(/--min-reviewed needs a whole number/);
        expect(() => main(["--min-reviewed", "abc"])).toThrow(/--min-reviewed needs a whole number/);
    });
});
