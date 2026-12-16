import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {afterEach, beforeEach, describe, expect, it} from "vitest";
import {
    BASE_COLUMNS,
    JUDGE_COLUMNS,
    OWNER_COLUMNS,
    assertNoChunkText,
    buildSpotcheck,
    chunkTextsIn,
    csvCell,
    formatCitations,
    main,
    paperNameMap,
    parseArgs,
    spotcheckColumns,
    spotcheckRow,
    toCsv,
} from "../src/eval/spotcheck.js";

const CHUNK_TEXT = "Retrieval-augmented generation combines a pre-trained parametric memory with a dense vector index of Wikipedia.";

/** A per_question record shaped like run.js buildSummary() writes it. */
function record({config = "R2", id = "q001", answerable = true, generation = true, judge = "ok", chunkText = false} = {}) {
    const ranked = [{rank: 1, chunkId: "c1", paperId: "2005.11401v4", section: "2 Methods", pageStart: 2, pageEnd: 3, score: 0.6, g: 2, ...(chunkText ? {text: CHUNK_TEXT} : {})}];
    const rec = {
        config,
        configHash: "aaaaaaaaaaaa",
        id,
        split: "test",
        type: "definition",
        difficulty: "easy",
        answerable,
        question: `What is RAG, "really", in ${id}?`,
        retrieval: {id, status: "ok", ranked, lists: {dense: [{chunkId: "c1", score: 0.6}], bm25: null}},
        generation: null,
        judge: null,
    };
    if (generation) {
        rec.generation = {
            id,
            status: "ok",
            answer: answerable ? "RAG has a retriever and a generator [1]." : "I don't know based on the provided papers.",
            refused: !answerable,
            llm_called: true,
            citations: answerable ? [{n: 1, chunkId: "c1", paperId: "2005.11401v4", section: "2 Methods", pageStart: 2, pageEnd: 3, ...(chunkText ? {text: CHUNK_TEXT} : {})}] : [],
            invalid_citations: 0,
            context: [{n: 1, chunkId: "c1", g: 2, ...(chunkText ? {text: CHUNK_TEXT} : {})}],
            context_sha256: "f".repeat(64),
            checks: {citationValid: true, hasCitation: answerable, goldCited: answerable, goldInContext: answerable, falseRefusalCause: null},
            tokens: {prompt: 100, output: 10},
            timings_ms: {e2e: 1000},
            cached: false,
            model: "qwen3.5:9b-q4_K_M",
            configHash: "bbbbbbbbbbbb",
        };
    }
    if (judge === "ok" && answerable) {
        rec.judge = {
            faithfulness: {status: "ok", faithfulness: 1, fullyFaithful: true, supported: 2, total: 2, relevance: 2, isRefusal: false, judge: {reasoning: `Judge reasoning quoting context: ${CHUNK_TEXT}`, claims: [{claim: "RAG has a retriever", verdict: "supported"}, {claim: "and a generator", verdict: "supported"}], relevance: 2, is_refusal: false}, meta: {}},
            correctness: {status: "ok", correctness: 0.5, counts: {present: 1, partially: 0, absent: 1, contradicted: 0}, judged: true, judge: {reasoning: "x", facts: [{fact: "Uses BART", verdict: "absent"}, {fact: "Uses DPR", verdict: "present"}]}, meta: {}},
        };
    } else if (judge === "ok") {
        rec.judge = {
            faithfulness: {status: "skipped", reason: "refusal", faithfulness: null, fullyFaithful: null, supported: 0, total: 0, relevance: null, isRefusal: null, judge: null, meta: null},
            correctness: {status: "skipped", reason: "no_key_facts", correctness: null, counts: null, judged: false, judge: null, meta: null},
        };
    } else if (judge === "record_error") {
        rec.judge = {}; // run.js writes {faithfulness: undefined, correctness: undefined} for a failed judge record
    } else if (judge === "judge_error") {
        rec.judge = {
            faithfulness: {status: "judge_error", reason: "invalid_json", error: "bad", faithfulness: null, fullyFaithful: null, supported: 0, total: 0, relevance: null, isRefusal: null, judge: null, meta: null},
            correctness: {status: "ok", correctness: 1, counts: {present: 2, partially: 0, absent: 0, contradicted: 0}, judged: true, judge: {facts: []}, meta: {}},
        };
    }
    return rec;
}

/** Minimal RFC 4180 parser for the tests (handles quotes, doubled quotes, CRLF inside quotes). */
function parseCsv(text) {
    const s = text.replace(/^﻿/, "");
    const rows = [];
    let row = [];
    let cell = "";
    let quoted = false;
    for (let i = 0; i < s.length; i++) {
        const ch = s[i];
        if (quoted) {
            if (ch === '"' && s[i + 1] === '"') { cell += '"'; i++; }
            else if (ch === '"') quoted = false;
            else cell += ch;
        } else if (ch === '"') quoted = true;
        else if (ch === ",") { row.push(cell); cell = ""; }
        else if (ch === "\r" && s[i + 1] === "\n") { row.push(cell); rows.push(row); row = []; cell = ""; i++; }
        else cell += ch;
    }
    if (cell !== "" || row.length) { row.push(cell); rows.push(row); }
    const [header, ...body] = rows;
    return body.map((r) => Object.fromEntries(header.map((h, i) => [h, r[i]])));
}

let dir;
beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-spotcheck-"));
});
afterEach(() => {
    fs.rmSync(dir, {recursive: true, force: true});
});

/** Write a run folder with the given records. */
function writeRun(runId, records) {
    fs.mkdirSync(path.join(dir, runId), {recursive: true});
    fs.writeFileSync(path.join(dir, runId, "per_question.jsonl"), records.map((r) => JSON.stringify(r)).join("\n") + "\n");
}

const NAMES = new Map([["2005.11401v4", "RAG"]]);
const quiet = {log: () => {}};

describe("csvCell / toCsv", () => {
    it("quotes commas, quotes and newlines (RFC 4180)", () => {
        expect(csvCell("plain")).toBe("plain");
        expect(csvCell("a,b")).toBe('"a,b"');
        expect(csvCell('say "hi"')).toBe('"say ""hi"""');
        expect(csvCell("line1\nline2")).toBe('"line1\nline2"');
        expect(csvCell(null)).toBe("");
        expect(csvCell(undefined)).toBe("");
        expect(csvCell(0)).toBe("0");
        expect(csvCell(0.375)).toBe("0.375");
        expect(csvCell(NaN)).toBe("");
        expect(csvCell(false)).toBe("false");
    });

    it("defuses spreadsheet formulas in text cells", () => {
        expect(csvCell("=HYPERLINK(\"x\")")).toBe("\"'=HYPERLINK(\"\"x\"\")\"");
        expect(csvCell("+1")).toBe("'+1");
        expect(csvCell("-1")).toBe("'-1");
        expect(csvCell("@SUM(A1)")).toBe("'@SUM(A1)");
        expect(csvCell(-1)).toBe("-1"); // numbers are not text
    });

    it("starts with a BOM and ends every line with CRLF", () => {
        const csv = toCsv(["a", "b"], [{a: 1, b: "x\ny"}]);
        expect(csv.startsWith("﻿a,b\r\n")).toBe(true);
        expect(csv.endsWith("\r\n")).toBe(true);
        expect(parseCsv(csv)).toEqual([{a: "1", b: "x\ny"}]);
    });
});

describe("formatCitations", () => {
    it("names the paper, section and pages, one citation per line", () => {
        const s = formatCitations([{n: 1, paperId: "2005.11401v4", section: "2 Methods", pageStart: 2, pageEnd: 3}, {n: 2, paperId: "9999.00001v1", section: "Intro", pageStart: 1, pageEnd: 1}], NAMES);
        expect(s).toBe("[1] RAG (2005.11401v4) · 2 Methods · pp. 2-3\n[2] 9999.00001v1 · Intro · p. 1");
        expect(formatCitations([], NAMES)).toBe("");
        expect(formatCitations(null, NAMES)).toBe("");
    });
});

describe("spotcheckColumns", () => {
    it("has base, judge and owner columns; --blind drops the judge columns", () => {
        expect(spotcheckColumns()).toEqual([...BASE_COLUMNS, ...JUDGE_COLUMNS, ...OWNER_COLUMNS]);
        expect(spotcheckColumns({blind: true})).toEqual([...BASE_COLUMNS, ...OWNER_COLUMNS]);
        for (const c of spotcheckColumns()) expect(c).not.toMatch(/(^|_)(text|chunk|chunks|reasoning)(_|$)|^context$/i);
    });
});

describe("spotcheckRow", () => {
    it("copies the question, answer, citations, checks and judge scores, with empty owner columns", () => {
        const row = spotcheckRow(record(), "run1", NAMES);
        expect(row).toMatchObject({
            run_id: "run1", split: "test", config: "R2", config_hash: "bbbbbbbbbbbb", id: "q001", answerable: true,
            generation_status: "ok", answer: "RAG has a retriever and a generator [1].", refused: false,
            citations: "[1] RAG (2005.11401v4) · 2 Methods · pp. 2-3", citation_valid: true, gold_cited: true,
            judge_faithfulness_status: "ok", judge_faithfulness: 1, judge_fully_faithful: true, judge_claims_supported: 2, judge_claims_total: 2,
            judge_claims: "supported: RAG has a retriever\nsupported: and a generator",
            judge_correctness_status: "ok", judge_correctness: 0.5, judge_facts_present: 1, judge_facts_absent: 1,
            judge_facts: "absent: Uses BART\npresent: Uses DPR",
            owner_fully_faithful: "", owner_correct: "", owner_notes: "",
        });
    });

    it("never copies the judge's free-text reasoning (it can quote the context)", () => {
        const row = spotcheckRow(record(), "run1", NAMES);
        expect(JSON.stringify(row)).not.toContain("Judge reasoning");
    });

    it("shows skipped, judge_error, failed-record and unjudged statuses", () => {
        expect(spotcheckRow(record({answerable: false}), "r").judge_faithfulness_status).toBe("skipped (refusal)");
        expect(spotcheckRow(record({answerable: false}), "r").judge_correctness_status).toBe("skipped (no_key_facts)");
        const je = spotcheckRow(record({judge: "judge_error"}), "r");
        expect(je.judge_faithfulness_status).toBe("judge_error (invalid_json)");
        expect(je.judge_claims_supported).toBeNull();
        expect(je.judge_correctness_status).toBe("ok");
        expect(spotcheckRow(record({judge: "record_error"}), "r").judge_faithfulness_status).toBe("error");
        expect(spotcheckRow(record({judge: null}), "r").judge_faithfulness_status).toBe("");
    });

    it("marks a missing answer", () => {
        const row = spotcheckRow(record({generation: false, judge: null}), "r");
        expect(row.generation_status).toBe("missing");
        expect(row.answer).toBe("");
        expect(row.config_hash).toBe("aaaaaaaaaaaa");
    });
});

describe("no chunk text", () => {
    it("chunkTextsIn finds text fields wherever chunks appear", () => {
        expect(chunkTextsIn(record())).toEqual([]);
        expect(chunkTextsIn(record({chunkText: true}))).toEqual([CHUNK_TEXT, CHUNK_TEXT, CHUNK_TEXT]);
    });

    it("chunkTextsIn checks every retriever list, including B1's fused list", () => {
        /** @type {any} */
        const rec = record();
        rec.retrieval = {...rec.retrieval, lists: {dense: [], fused: [{chunkId: "c1", text: CHUNK_TEXT}], future: [{chunkId: "c2", searchText: CHUNK_TEXT}]}};
        expect(chunkTextsIn(rec)).toEqual([CHUNK_TEXT, CHUNK_TEXT]);
    });

    it("the CSV holds no chunk text even when the records carry it", () => {
        writeRun("r1", [record({chunkText: true}), record({id: "q002", chunkText: true})]);
        const {csv} = buildSpotcheck({runId: "r1", resultsDir: dir, paperNames: NAMES});
        expect(csv).not.toContain(CHUNK_TEXT);
        expect(csv).not.toContain("Wikipedia");
    });

    it("assertNoChunkText refuses a row whose cell contains a record's chunk text", () => {
        expect(() => assertNoChunkText([{config: "R2", id: "q001", answer: `x ${CHUNK_TEXT}`}], [record({chunkText: true})])).toThrow(/column answer/);
        expect(() => assertNoChunkText([{config: "R2", id: "q001", answer: "x"}], [record({chunkText: true})])).not.toThrow();
        expect(() => assertNoChunkText([{config: "R2", id: "q001", answer: `x ${CHUNK_TEXT}`}], [record()])).not.toThrow(); // nothing to compare
    });

    it("a chunk text with double quotes is still caught (checked before CSV escaping)", () => {
        const quoted = 'The retriever returns the "top-k" passages given the query, and the generator conditions on them.';
        const rec = record();
        rec.retrieval.ranked[0].text = quoted;
        rec.generation.answer = quoted;
        writeRun("r1", [rec]);
        expect(() => buildSpotcheck({runId: "r1", resultsDir: dir})).toThrow(/chunk text/);
    });

    it("a chunk text in a judge column is ignored with --blind (that column is not written)", () => {
        const rec = record();
        rec.retrieval.ranked[0].text = "supported: RAG has a retriever and this is long enough to be a probe";
        rec.judge.faithfulness.judge.claims = [{claim: "RAG has a retriever and this is long enough to be a probe", verdict: "supported"}];
        writeRun("r1", [rec]);
        expect(() => buildSpotcheck({runId: "r1", resultsDir: dir})).toThrow(/judge_claims/);
        expect(() => buildSpotcheck({runId: "r1", resultsDir: dir, blind: true})).not.toThrow();
    });

    it("a leaked answer that quotes a whole chunk is refused before anything is written", () => {
        const rec = record({chunkText: true});
        rec.generation.answer = `As the paper says: ${CHUNK_TEXT}`;
        writeRun("r1", [rec]);
        expect(() => main(["--export", "--run", "r1"], {resultsDir: dir, paperNames: NAMES, ...quiet})).toThrow(/chunk text/);
        expect(fs.existsSync(path.join(dir, "r1", "spotcheck.csv"))).toBe(false);
    });

    it("the real committed runs export without chunk text (they carry none)", () => {
        const real = fileURLToPath(new URL("../results/2026-12-16-test-r2-judge4096", import.meta.url));
        if (!fs.existsSync(path.join(real, "per_question.jsonl"))) return;
        const {csv, rows} = buildSpotcheck({runId: "2026-12-16-test-r2-judge4096", resultsDir: path.dirname(real), paperNames: paperNameMap()});
        expect(rows).toBe(30);
        const parsed = parseCsv(csv);
        expect(parsed).toHaveLength(30);
        expect(Object.keys(parsed[0])).toEqual(spotcheckColumns());
        expect(parsed.every((r) => r.config === "R2")).toBe(true);
    });
});

describe("buildSpotcheck", () => {
    it("exports every question of every answered config, sorted by config then id", () => {
        writeRun("r1", [record({id: "q002"}), record({id: "q001"}), record({config: "R0", generation: false, judge: null}), record({id: "q033", answerable: false})]);
        const {csv, rows, configs, file} = buildSpotcheck({runId: "r1", resultsDir: dir, paperNames: NAMES});
        expect(configs).toEqual(["R2"]);
        expect(rows).toBe(3);
        expect(file).toBe(path.join(dir, "r1", "spotcheck.csv"));
        const parsed = parseCsv(csv);
        expect(parsed.map((r) => r.id)).toEqual(["q001", "q002", "q033"]);
        expect(parsed[0].question).toBe('What is RAG, "really", in q001?');
        expect(parsed[0].owner_correct).toBe("");
    });

    it("--config picks one config and rejects unknown or retrieval-only configs", () => {
        writeRun("r1", [record(), record({config: "R3"}), record({config: "R0", generation: false, judge: null})]);
        expect(buildSpotcheck({runId: "r1", config: "R3", resultsDir: dir}).configs).toEqual(["R3"]);
        expect(() => buildSpotcheck({runId: "r1", config: "R4", resultsDir: dir})).toThrow(/has no config "R4"/);
        expect(() => buildSpotcheck({runId: "r1", config: "R0", resultsDir: dir})).toThrow(/no answers for R0/);
    });

    it("a run with no answers is an error", () => {
        writeRun("r1", [record({generation: false, judge: null})]);
        expect(() => buildSpotcheck({runId: "r1", resultsDir: dir})).toThrow(/no answers for any config/);
    });

    it("a missing run or a bad run id is an error", () => {
        expect(() => buildSpotcheck({runId: "nope", resultsDir: dir})).toThrow(/No per_question.jsonl/);
        expect(() => buildSpotcheck({runId: "../escape", resultsDir: dir})).toThrow(/Invalid run id/);
    });

    it("--blind leaves out every judge column", () => {
        writeRun("r1", [record()]);
        const parsed = parseCsv(buildSpotcheck({runId: "r1", blind: true, resultsDir: dir}).csv);
        expect(Object.keys(parsed[0])).toEqual(spotcheckColumns({blind: true}));
        expect(Object.keys(parsed[0]).some((k) => k.startsWith("judge_"))).toBe(false);
    });
});

describe("parseArgs", () => {
    it("needs --export and at least one --run", () => {
        expect(() => parseArgs([])).toThrow(/pass --export/);
        expect(() => parseArgs(["--export"])).toThrow(/at least one --run/);
        expect(() => parseArgs(["--export", "--run"])).toThrow(/needs a value/);
        expect(() => parseArgs(["--export", "--run", "a", "--bogus"])).toThrow(/Unknown argument/);
        expect(() => parseArgs(["--export", "--run", "../x"])).toThrow(/Invalid run id/);
    });

    it("takes several runs, repeated or as a comma list, without duplicates", () => {
        const o = parseArgs(["--export", "--run", "a,b", "--run", "c", "--run", "a", "--config", "R3", "--blind", "--force"]);
        expect(o).toMatchObject({export: true, runs: ["a", "b", "c"], config: "R3", blind: true, force: true});
    });
});

describe("main", () => {
    it("writes one spotcheck.csv per run (dev and test)", () => {
        writeRun("dev1", [record({id: "q011"})]);
        writeRun("test1", [record({id: "q001"}), record({id: "q002"})]);
        const lines = [];
        expect(main(["--export", "--run", "dev1,test1"], {resultsDir: dir, paperNames: NAMES, log: (l) => lines.push(l)})).toBe(0);
        expect(parseCsv(fs.readFileSync(path.join(dir, "dev1", "spotcheck.csv"), "utf8"))).toHaveLength(1);
        expect(parseCsv(fs.readFileSync(path.join(dir, "test1", "spotcheck.csv"), "utf8"))).toHaveLength(2);
        expect(lines.join("\n")).toContain("3 row(s) in 2 file(s)");
    });

    it("never overwrites an existing spotcheck.csv (labels) without --force", () => {
        writeRun("r1", [record()]);
        const file = path.join(dir, "r1", "spotcheck.csv");
        fs.writeFileSync(file, "my labels");
        expect(() => main(["--export", "--run", "r1"], {resultsDir: dir, paperNames: NAMES, ...quiet})).toThrow(/Refusing to overwrite/);
        expect(fs.readFileSync(file, "utf8")).toBe("my labels");
        expect(main(["--export", "--run", "r1", "--force"], {resultsDir: dir, paperNames: NAMES, ...quiet})).toBe(0);
        expect(fs.readFileSync(file, "utf8")).not.toBe("my labels");
    });

    it("one bad run writes nothing for the others", () => {
        writeRun("good", [record()]);
        expect(() => main(["--export", "--run", "good,missing"], {resultsDir: dir, paperNames: NAMES, ...quiet})).toThrow(/No per_question.jsonl/);
        expect(fs.existsSync(path.join(dir, "good", "spotcheck.csv"))).toBe(false);
    });

    it("--help prints usage", () => {
        const lines = [];
        expect(main(["--help"], {resultsDir: dir, log: (l) => lines.push(l)})).toBe(0);
        expect(lines[0]).toMatch(/Usage/);
    });
});
