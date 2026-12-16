import fs from "node:fs";
import {describe, expect, it} from "vitest";
import {MAX_CHUNK_CHARS, MIN_CHUNK_CHARS, PDF_DIR} from "../src/config.js";
import {chunkPaper, detectHeadings, isNextNumber, sectionPaths} from "../src/ingest/chunkPaper.js";
import {cleanPdfText} from "../src/ingest/cleanPdfText.js";
import {loadPapers, pdfPathFor} from "../src/ingest/manifest.js";

/** A sentence of ~100 chars; repeat it to build paragraphs of a known size. */
const S = "Dense retrievers map questions and passages into one vector space and rank them by inner product. ";

/**
 * A paragraph of about n characters made of whole sentences.
 * @param {number} n
 * @param {string} [tag] - Makes paragraphs distinct.
 */
function para(n, tag = "") {
    const reps = Math.max(1, Math.round(n / S.length));
    return (tag + S.repeat(reps)).trim();
}

/** @param {string[]} lines - Lines of fullText (one paragraph or heading each). */
function cleanedFrom(lines, pageStarts = [0]) {
    return {paperId: "0000.00000v1", fullText: lines.join("\n"), pageStarts, referencesFound: true, removed: {}};
}

describe("K1 heading detection", () => {
    const titles = (lines, opts) => detectHeadings(lines, opts).map((h) => h.title);

    it("finds named and numbered headings and their levels", () => {
        const lines = ["Abstract", "text", "1 Introduction", "text", "2 Method", "text", "2.1 Retriever", "text", "2.1.1 Encoder", "text", "2.2 Reader", "3 Results", "Conclusion", "Acknowledgments"];
        const hs = detectHeadings(lines);
        expect(hs.map((h) => [h.title, h.level])).toEqual([
            ["Abstract", 1], ["1 Introduction", 1], ["2 Method", 1], ["2.1 Retriever", 2], ["2.1.1 Encoder", 3],
            ["2.2 Reader", 2], ["3 Results", 1], ["Conclusion", 1], ["Acknowledgments", 1],
        ]);
    });

    it("accepts the dotted style and is case-insensitive for named headings", () => {
        expect(titles(["ABSTRACT", "1. Introduction", "2. Background", "2.1. Model", "3. Approach"]))
            .toEqual(["ABSTRACT", "1. Introduction", "2. Background", "2.1. Model", "3. Approach"]);
    });

    it("rejects table rows, list items, algorithm lines and footnotes by sequence and style", () => {
        const lines = [
            "1 Facebook AI Research, Paris", // affiliation before the Introduction
            "Abstract",
            "1 Introduction",
            "1. We propose ColBERTv2, a retriever", // list item: wrong style, ends with a comma clause
            "2. We introduce LoTTE", // list item: wrong style ("2." vs "2")
            "2 Background",
            "40 MS MARCO", // table row: not a successor of 2
            "2017 Test Set Acc.", // table row
            "3 Method",
            "4 Internal_Knowledge = Knowledge_Refine(x, D)", // algorithm line
            "4 Tesla V100 GPUs with 32GB memory.", // footnote ending in a period
            "4 Experiments",
            "7 Conclusion", // skips 5 and 6: too far even for resync
        ];
        expect(titles(lines)).toEqual(["Abstract", "1 Introduction", "2 Background", "3 Method", "4 Experiments"]);
    });

    it("rejects sentences and over-long lines", () => {
        const long = `2 ${"Word ".repeat(30).trim()}`;
        expect(titles(["1 Introduction", "2 Results show that the model works.", long, "2 Results"])).toEqual(["1 Introduction", "2 Results"]);
    });

    it("recovers when a parent heading was missed (3.2 -> 4.1)", () => {
        expect(titles(["1 Introduction", "2 Method", "2.1 Data", "3.1 Setup", "3.2 Results"]))
            .toEqual(["1 Introduction", "2 Method", "2.1 Data", "3.1 Setup", "3.2 Results"]);
    });

    it("resynchronises after one missed heading (4.3 -> 4.5, A -> A.2) when the title has no final period", () => {
        expect(titles(["1 Introduction", "2 Results", "2.1 QA", "2.2 Relating retrieval to leakage, and more,", "2.3 Sampling", "3 Conclusion"]))
            .toEqual(["1 Introduction", "2 Results", "2.1 QA", "2.3 Sampling", "3 Conclusion"]);
        expect(titles(["1 Introduction", "APPENDIX", "A DETAILS", "A.2 TRAINING", "A.3 INFERENCE", "B RESULTS"]))
            .toEqual(["1 Introduction", "APPENDIX", "A DETAILS", "A.2 TRAINING", "A.3 INFERENCE", "B RESULTS"]);
        // A skipped number with a final period is a footnote or sentence, not a heading.
        expect(titles(["1 Introduction", "2 Method", "4 We release the code.", "3 Results"])).toEqual(["1 Introduction", "2 Method", "3 Results"]);
    });

    it("accepts run-in subsection headings ending in a period, and headings with a year", () => {
        expect(titles(["1 Introduction", "2 Results", "2.1. Relating retrieval performance to leakage.", "2.2 Wikipedia September 2021"]))
            .toEqual(["1 Introduction", "2 Results", "2.1. Relating retrieval performance to leakage.", "2.2 Wikipedia September 2021"]);
        expect(titles(["1 Introduction", "APPENDIX", "A DETAILS", "A.1 REFLECTION TOKENS.", "A.2 TRAINING"]))
            .toEqual(["1 Introduction", "APPENDIX", "A DETAILS", "A.1 REFLECTION TOKENS.", "A.2 TRAINING"]);
        // ...but not a top-level footnote that happens to be the next number.
        expect(titles(["1 Introduction", "2 Code is released at our site."])).toEqual(["1 Introduction"]);
    });

    it("recognises compound named headings", () => {
        expect(titles(["1 Introduction", "Broader Impact & Ethical Considerations", "Research Limitations", "ETHICAL CONCERNS"]))
            .toEqual(["1 Introduction", "Broader Impact & Ethical Considerations", "Research Limitations", "ETHICAL CONCERNS"]);
    });

    it("starts numbering at the first '1 X' when there is no numbered Introduction", () => {
        expect(titles(["1 Overview", "text", "2 Details"])).toEqual(["1 Overview", "2 Details"]);
    });

    it("reads IEEE roman headings with lettered subsections", () => {
        const lines = ["Abstract", "I. INTRODUCTION", "text", "II. OVERVIEW OF RAG", "A. Naive RAG", "B. Advanced RAG", "D. Skipped", "III. RETRIEVAL", "A. Retrieval Source"];
        const hs = detectHeadings(lines);
        expect(hs.map((h) => [h.title, h.level])).toEqual([
            ["Abstract", 1], ["I. INTRODUCTION", 1], ["II. OVERVIEW OF RAG", 1], ["A. Naive RAG", 2], ["B. Advanced RAG", 2],
            ["III. RETRIEVAL", 1], ["A. Retrieval Source", 2],
        ]);
    });

    it("reads appendix letters only from appendixFrom on", () => {
        const lines = ["1 Introduction", "A RAG system retrieves", "2 Method", "A Implementation Details", "A.1 Data", "A.1.1 Splits", "A.2 Training", "B Results", "E Skipped"];
        expect(titles(lines)).toEqual(["1 Introduction", "2 Method"]);
        const hs = detectHeadings(lines, {appendixFrom: 3});
        expect(hs.map((h) => [h.title, h.level])).toEqual([
            ["1 Introduction", 1], ["2 Method", 1], ["A Implementation Details", 1], ["A.1 Data", 2], ["A.1.1 Splits", 3],
            ["A.2 Training", 2], ["B Results", 1],
        ]);
    });

    it("turns on appendix letters after a named Appendix heading, but not after 'Appendix A.' in a sentence", () => {
        expect(titles(["1 Introduction", "APPENDIX", "A Details", "B More"])).toEqual(["1 Introduction", "APPENDIX", "A Details", "B More"]);
        expect(titles(["1 Introduction", "Appendix A.", "A Case Study With QA"])).toEqual(["1 Introduction"]);
    });

    it("skips table-of-contents lines (page numbers) but keeps 'Experiment 1'", () => {
        const lines = ["1 Introduction", "APPENDIX", "A SELF-RAG Details 17", "B Experimental Details 19", "A SELF-RAG DETAILS"];
        expect(titles(lines)).toEqual(["1 Introduction", "APPENDIX", "A SELF-RAG DETAILS"]);
        expect(titles(["1 Introduction", "2 Analysis", "2.1 Experiment 1", "2.2 Experiment 2"])).toEqual(["1 Introduction", "2 Analysis", "2.1 Experiment 1", "2.2 Experiment 2"]);
    });

    it("joins wrapped headings only when asked (raw PDF lines)", () => {
        const lines = ["1 Introduction", "text", "2 FLARE: Forward-Looking Active", "Retrieval Augmented Generation", "We begin with a definition of the task."];
        expect(titles(lines)).toEqual(["1 Introduction", "2 FLARE: Forward-Looking Active"]);
        const hs = detectHeadings(lines, {joinContinuations: true});
        expect(hs.map((h) => h.title)).toEqual(["1 Introduction", "2 FLARE: Forward-Looking Active Retrieval Augmented Generation"]);
        expect(hs[1].endLine).toBe(4);
    });

    it("does not join body text, formulas or table fragments as a heading continuation", () => {
        const opts = {joinContinuations: true};
        expect(detectHeadings(["1 Introduction", "2 Relative Assessment Metrics", "CRITERIA = {"], opts)[1].title).toBe("2 Relative Assessment Metrics");
        expect(detectHeadings(["1 Introduction", "2 ARES Performance on AIS", "WoW CNN / DM"], opts)[1].title).toBe("2 ARES Performance on AIS");
        expect(detectHeadings(["1 Introduction", "2 Retrieval Augmented Generation", "We formally define the task here"], opts)[1].title).toBe("2 Retrieval Augmented Generation");
        expect(detectHeadings(["1 INTRODUCTION", "2 SPARSE LEXICAL REPRESENTATIONS FOR", "FIRST-STAGE RANKING"], opts)[1].title).toBe("2 SPARSE LEXICAL REPRESENTATIONS FOR FIRST-STAGE RANKING");
        // Up to two wrapped lines, the first may start with a short function word.
        expect(detectHeadings(["1 Introduction", "2 Why Are Language Models Not Robust", "to Changes in the Position of Relevant", "Information?", "We study why this happens."], opts)[1].title)
            .toBe("2 Why Are Language Models Not Robust to Changes in the Position of Relevant Information?");
        // In the body, an "A <Title>" line is not an appendix heading, so it can continue a heading.
        expect(detectHeadings(["1 Introduction", "2 Is More Context Is Always Better?", "A Case Study With Open-Domain QA", "Our results indicate that"], opts)[1].title)
            .toBe("2 Is More Context Is Always Better? A Case Study With Open-Domain QA");
        // A heading cut off after a function word continues even in lowercase or mixed case.
        expect(detectHeadings(["1 Introduction", "A Random Distractors in", "Multi-Document QA"], {...opts, appendixFrom: 1})[1].title).toBe("A Random Distractors in Multi-Document QA");
    });

    it("isNextNumber follows sibling, child and new-parent rules", () => {
        expect(isNextNumber(null, [1])).toBe(true);
        expect(isNextNumber(null, [2])).toBe(false);
        expect(isNextNumber([3, 1], [3, 2])).toBe(true);
        expect(isNextNumber([3, 1], [3, 1, 1])).toBe(true);
        expect(isNextNumber([3, 1], [4])).toBe(true);
        expect(isNextNumber([3, 1], [4, 1])).toBe(true);
        expect(isNextNumber([3, 1], [4, 2])).toBe(false);
        expect(isNextNumber([3, 1], [3, 3])).toBe(false);
        expect(isNextNumber([3], [40])).toBe(false);
    });

    it("sectionPaths builds paths from levels", () => {
        expect(sectionPaths([{title: "3 Method", level: 1}, {title: "3.1 Retriever", level: 2}, {title: "3.1.1 Enc", level: 3}, {title: "3.2 Reader", level: 2}, {title: "4 Results", level: 1}]))
            .toEqual(["3 Method", "3 Method › 3.1 Retriever", "3 Method › 3.1 Retriever › 3.1.1 Enc", "3 Method › 3.2 Reader", "4 Results"]);
    });
});

describe("chunkPaper", () => {
    const lines = [
        "Alice Author, Bob Author, Carol Author. University of Somewhere, Department of Computer Science, a long affiliation line that is front matter, before the abstract.",
        "Abstract",
        para(600, "A. "),
        "1 Introduction",
        para(900, "B. "),
        para(900, "C. "),
        "2 Method",
        para(120, "In this section we describe the method. "),
        "2.1 Retriever",
        para(3300, "D. "),
        "2.2 Reader",
        para(400, "E. "),
        "3 Conclusion",
        para(300, "F. "),
    ];
    const cleaned = cleanedFrom(lines, [0, lines.slice(0, 6).join("\n").length + 1]);
    const chunks = chunkPaper(cleaned);

    it("K3: every chunk is exactly fullText.slice(charStart, charEnd)", () => {
        for (const c of chunks) expect(cleaned.fullText.slice(c.charStart, c.charEnd)).toBe(c.text);
    });

    it("K2: chunk sizes stay within MIN..MAX", () => {
        for (const c of chunks) {
            expect(c.text.length).toBeLessThanOrEqual(MAX_CHUNK_CHARS);
            expect(c.text.length).toBeGreaterThanOrEqual(MIN_CHUNK_CHARS);
        }
    });

    it("K1: labels chunks with their section path; front matter has none", () => {
        const sections = chunks.map((c) => c.section);
        expect(sections[0]).toBe("");
        expect(sections).toContain("Abstract");
        expect(sections).toContain("1 Introduction");
        expect(sections).toContain("2 Method › 2.1 Retriever");
        expect(sections).toContain("2 Method › 2.2 Reader");
        expect(sections).toContain("3 Conclusion");
    });

    it("packs a section's paragraphs into balanced chunks and splits long ones at sentence ends", () => {
        const intro = chunks.filter((c) => c.section === "1 Introduction");
        expect(intro).toHaveLength(2); // 900 + 900 > 1500, so two chunks of ~900
        // 3300 chars -> 3 balanced pieces; the first also carries the short "2 Method" intro (see below).
        const retriever = chunks.filter((c) => c.section === "2 Method" || c.section === "2 Method › 2.1 Retriever");
        expect(retriever.length).toBe(3);
        for (const c of retriever) expect(c.text.endsWith(".")).toBe(true);
        expect(chunks.map((c) => c.text).join("\n")).not.toContain("2.2 Reader");
    });

    it("merges a too-short section intro with the start of its first subsection, labelled with the common path", () => {
        const merged = chunks.find((c) => c.text.startsWith("In this section we describe the method."));
        expect(merged.text).toContain("\n2.1 Retriever\n"); // the heading line between them stays in the text
        expect(merged.section).toBe("2 Method");
        expect(merged.text.length).toBeLessThanOrEqual(MAX_CHUNK_CHARS);
    });

    it("never merges a normal-size chunk across a heading", () => {
        const withHeading = chunks.filter((c) => /\n(?:\d|Abstract)/.test(c.text));
        expect(withHeading).toHaveLength(1); // only the short "2 Method" intro
    });

    it("records page spans from the page map", () => {
        expect(chunks[0].pageStart).toBe(1);
        const last = chunks[chunks.length - 1];
        expect(last.pageStart).toBe(2);
        expect(last.pageEnd).toBe(2);
        for (const c of chunks) expect(c.pageEnd).toBeGreaterThanOrEqual(c.pageStart);
    });

    it("K6: is deterministic", () => {
        expect(chunkPaper(cleaned)).toEqual(chunks);
    });

    it("uses the cleaner's headings when given, and checks they are whole lines", () => {
        const fullText = "1 Introduction\nSome text that is long enough to be a chunk on its own, more than a hundred and fifty characters in total for sure, yes indeed it is.";
        const withHeadings = {...cleanedFrom(fullText.split("\n")), headings: [{charStart: 0, charEnd: 14, title: "1 Introduction", level: 1}]};
        expect(chunkPaper(withHeadings)[0].section).toBe("1 Introduction");
        const bad = {...withHeadings, headings: [{charStart: 0, charEnd: 5, title: "1 Int", level: 1}]};
        expect(() => chunkPaper(bad)).toThrow(/not a whole line/);
    });

    it("keeps a short chunk when no neighbour fits (documented K2 edge case)", () => {
        const only = chunkPaper(cleanedFrom(["1 Introduction", "Too short."]));
        expect(only).toHaveLength(1);
        expect(only[0].text).toBe("Too short.");
    });

    it("tolerates runs of whitespace in hand-made text (no headings given)", () => {
        const long = Array.from({length: 40}, (_, i) => `Sentence number ${i} is here.`).join("  ");
        const out = chunkPaper(cleanedFrom(["1 Introduction", long]));
        expect(out.length).toBeGreaterThan(0);
        for (const c of out) expect(cleanedFrom(["1 Introduction", long]).fullText.slice(c.charStart, c.charEnd)).toBe(c.text);
    });

    it("returns no chunks for empty text", () => {
        expect(chunkPaper(cleanedFrom([""]))).toEqual([]);
    });

    it("K3: chunks are in document order, never overlap and lose no text (gaps hold only headings and whitespace)", () => {
        const headings = new Set(["Abstract", "1 Introduction", "2 Method", "2.1 Retriever", "2.2 Reader", "3 Conclusion"]);
        const {fullText} = cleaned;
        expect(chunks[0].charStart).toBe(0); // the front-matter line is the first chunk
        expect(chunks[chunks.length - 1].charEnd).toBe(fullText.length);
        for (let i = 1; i < chunks.length; i++) {
            expect(chunks[i].charStart).toBeGreaterThanOrEqual(chunks[i - 1].charEnd);
            // Between two chunks: newlines, heading lines, or the space dropped at a sentence split.
            const gap = fullText.slice(chunks[i - 1].charEnd, chunks[i].charStart);
            const leftover = gap.split("\n").filter((line) => !headings.has(line)).join("");
            expect(leftover.trim(), `text lost before chunk ${i}`).toBe("");
        }
    });

    it("page spans follow the page map: a chunk across a break spans both pages, a break at the next chunk's start does not", () => {
        const lines = ["1 Introduction", para(900, "A. "), para(900, "B. "), "2 Method", para(900, "C. ")];
        const fullText = lines.join("\n");
        const b = fullText.indexOf("B. ");
        const c = fullText.indexOf("C. ");
        const spans = (out) => out.map((ch) => [ch.text.slice(0, 2), ch.pageStart, ch.pageEnd]);
        // Page 2 starts 400 chars into paragraph B; page 3 starts with paragraph C.
        const across = chunkPaper(cleanedFrom(lines, [0, b + 400, c]));
        expect(spans(across)).toEqual([["A.", 1, 1], ["B.", 1, 2], ["C.", 3, 3]]);
        // Page 2 starts exactly where B starts: A stays on page 1.
        const atBreak = chunkPaper(cleanedFrom(lines, [0, b]));
        expect(atBreak[0].charEnd).toBe(b - 1); // the newline between A and B is in no chunk
        expect(spans(atBreak)).toEqual([["A.", 1, 1], ["B.", 2, 2], ["C.", 2, 2]]);
        // Page 2 starts exactly at A's charEnd (the newline): charEnd is exclusive, so A is still page 1 only.
        const atEnd = chunkPaper(cleanedFrom(lines, [0, b - 1]));
        expect(spans(atEnd)).toEqual([["A.", 1, 1], ["B.", 2, 2], ["C.", 2, 2]]);
    });
});

// ---------------------------------------------------------------------------------------------------------
// All 20 real papers (skipped when the PDFs have not been downloaded)
// ---------------------------------------------------------------------------------------------------------
const papers = loadPapers();
const havePdfs = papers.every((p) => fs.existsSync(pdfPathFor(p, PDF_DIR)));

describe.skipIf(!havePdfs)("real PDFs: all 20 papers (skipped without data/pdfs/: npm run data:download)", () => {
    it("K2/K3 hold on every chunk and the A1.2 targets are met", async () => {
        const {loadPdf} = await import("../src/ingest/loadPdf.js");
        let total = 0;
        let outOfRange = 0;
        let withSection = 0;
        for (const paper of papers) {
            const {pages} = await loadPdf(pdfPathFor(paper, PDF_DIR));
            const cleaned = cleanPdfText(pages, {paperId: `${paper.id}${paper.version}`});
            expect(cleaned.referencesFound, paper.shortName).toBe(true);
            const chunks = chunkPaper(cleaned);
            for (const c of chunks) {
                expect(cleaned.fullText.slice(c.charStart, c.charEnd)).toBe(c.text);
                expect(c.text.length).toBeLessThanOrEqual(MAX_CHUNK_CHARS);
                expect(c.pageStart).toBeGreaterThanOrEqual(1);
                expect(c.pageEnd).toBeLessThanOrEqual(paper.pages);
                if (c.text.length < MIN_CHUNK_CHARS) outOfRange++;
                if (c.section) withSection++;
            }
            total += chunks.length;
        }
        expect(total).toBeGreaterThanOrEqual(600);
        expect(total).toBeLessThanOrEqual(1200);
        expect(outOfRange / total).toBeLessThanOrEqual(0.01);
        expect(withSection / total).toBeGreaterThanOrEqual(0.9);
    }, 60_000);
});
