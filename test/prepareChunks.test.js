import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {createHash} from "node:crypto";
import {describe, expect, it} from "vitest";
import {CHUNKER, DOCUMENTS, PDF_DIR} from "../src/config.js";
import {chunkPaper} from "../src/ingest/chunkPaper.js";
import {cleanPdfText} from "../src/ingest/cleanPdfText.js";
import {loadPapers, pdfPathFor} from "../src/ingest/manifest.js";
import {loadDocument} from "../src/loadDocument.js";
import {removeStaleOutputs} from "../scripts/ingest-stats.js";
import {
    chunkIdFor,
    loadPaperChunks,
    paperSearchText,
    prepareChunks,
    preparePaperChunks,
    SUPPORTED_CHUNKERS,
} from "../src/prepareChunks.js";

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const PAYLOAD_KEYS = ["chunkId", "paperId", "arxivId", "title", "year", "section", "pageStart", "pageEnd", "charStart", "charEnd", "text", "chunkerVersion"];

const paper = {id: "2310.11511", version: "v1", title: "Self-RAG: Learning to Retrieve, Generate, and Critique", year: 2023};
const LONG = "Self-RAG trains a single arbitrary language model that adaptively retrieves passages on demand and reflects on them. ";
const pages = [
    {page: 1, text: ["Akari Asai and others, University of Washington and the Allen Institute for AI, with a long affiliation line here.", "Abstract", LONG.repeat(3)].join("\n")},
    {page: 2, text: ["1 Introduction", LONG.repeat(4), "2 Method", LONG.repeat(5)].join("\n")},
];
const cleaned = cleanPdfText(pages, {paperId: "2310.11511v1"});
const chunks = preparePaperChunks(paper, cleaned);

describe("preparePaperChunks (paper mode)", () => {
    it("produces the PRD §5.2 payload and nothing else", () => {
        expect(chunks.length).toBeGreaterThan(0);
        for (const c of chunks) {
            expect(Object.keys(c).sort()).toEqual(["chunkId", "payload", "searchText"]);
            expect(Object.keys(c.payload).sort()).toEqual([...PAYLOAD_KEYS].sort());
            expect(c.payload).toMatchObject({paperId: "2310.11511v1", arxivId: "2310.11511", title: paper.title, year: 2023, chunkerVersion: CHUNKER});
            expect(c.chunkId).toBe(c.payload.chunkId);
        }
    });

    it("K3: payload text is exactly fullText.slice(charStart, charEnd)", () => {
        for (const c of chunks) expect(cleaned.fullText.slice(c.payload.charStart, c.payload.charEnd)).toBe(c.payload.text);
    });

    it("K4: searchText is '<Title> — <Section>: <text>' and the payload text has no prefix", () => {
        const intro = chunks.find((c) => c.payload.section === "1 Introduction");
        expect(intro.searchText).toBe(`${paper.title} — 1 Introduction: ${intro.payload.text}`);
        expect(intro.payload.text.startsWith(paper.title)).toBe(false);
        expect(paperSearchText("T", "", "body")).toBe("T: body");
        expect(paperSearchText("T", "2 Method", "body")).toBe("T — 2 Method: body");
    });

    it("K5: chunkId is the UUID-formatted sha256 of paperId|chunker|text", () => {
        for (const c of chunks) {
            const hex = createHash("sha256").update(`2310.11511v1|${CHUNKER}|${c.payload.text}`).digest("hex");
            expect(c.chunkId).toMatch(UUID);
            expect(c.chunkId.replaceAll("-", "")).toBe(hex.slice(0, 32));
        }
    });

    it("K5: the chunker id is part of the hash", () => {
        expect(chunkIdFor("2310.11511v1", "section_v1", "x")).not.toBe(chunkIdFor("2310.11511v1", "fixed512_o64", "x"));
        expect(chunkIdFor("2310.11511v1", "section_v1", "x")).not.toBe(chunkIdFor("2005.11401v4", "section_v1", "x"));
    });

    it("refuses a chunker that is not implemented", () => {
        expect(SUPPORTED_CHUNKERS).toEqual(["section_v1"]);
        expect(() => preparePaperChunks(paper, cleaned, {chunker: "fixed512_o64"})).toThrow(/not implemented/);
    });

    it("refuses cleaned text of another paper", () => {
        expect(() => preparePaperChunks({...paper, version: "v2"}, cleaned)).toThrow(/2310.11511v1, not 2310.11511v2/);
    });

    it("K6: the same input gives the same chunks and ids", () => {
        expect(preparePaperChunks(paper, cleanPdfText(pages, {paperId: "2310.11511v1"}))).toEqual(chunks);
    });

    it("gives duplicate chunk texts in one paper distinct ids", () => {
        const dup = [{page: 1, text: ["1 Introduction", LONG.repeat(2), "2 Method", LONG.repeat(2)].join("\n")}];
        const out = preparePaperChunks(paper, cleanPdfText(dup, {paperId: "2310.11511v1"}));
        expect(out).toHaveLength(2);
        expect(out[0].payload.text).toBe(out[1].payload.text);
        expect(out[0].chunkId).toBe(chunkIdFor("2310.11511v1", CHUNKER, out[0].payload.text));
        expect(out[1].chunkId).toBe(chunkIdFor("2310.11511v1", CHUNKER, out[1].payload.text, 2));
        expect(out[0].chunkId).not.toBe(out[1].chunkId);
    });

    it("records page spans", () => {
        const intro = chunks.find((c) => c.payload.section === "1 Introduction");
        expect(intro.payload.pageStart).toBe(2);
        expect(chunks[0].payload.pageStart).toBe(1);
    });

    it("copies section, page span and offsets from chunkPaper unchanged, including a chunk across a page break", () => {
        // Page 1 ends mid-sentence; cleanPdfText joins the paragraph across the break.
        const split = [
            {page: 1, text: ["1 Introduction", LONG.repeat(3) + "It keeps reading the"].join("\n")},
            {page: 2, text: ["retrieved passages and critiques each of them. " + LONG.repeat(2), "2 Method", LONG.repeat(5)].join("\n")},
        ];
        const cl = cleanPdfText(split, {paperId: "2310.11511v1"});
        const out = preparePaperChunks(paper, cl);
        const raw = chunkPaper(cl);
        expect(out).toHaveLength(raw.length);
        out.forEach((c, i) => {
            const {section, pageStart, pageEnd, charStart, charEnd, text} = raw[i];
            expect(c.payload).toMatchObject({section, pageStart, pageEnd, charStart, charEnd, text});
        });
        const intro = out.find((c) => c.payload.section === "1 Introduction");
        expect(intro.payload.text).toContain("reading the retrieved passages");
        expect(intro.payload.charStart).toBeLessThan(cl.pageStarts[1]); // the page break lies inside the chunk
        expect(intro.payload.charEnd).toBeGreaterThan(cl.pageStarts[1]);
        expect([intro.payload.pageStart, intro.payload.pageEnd]).toEqual([1, 2]);
    });

    it("passes minChunkChars / maxChunkChars through to chunkPaper", () => {
        const limits = {minChunkChars: 100, maxChunkChars: 300};
        const small = preparePaperChunks(paper, cleaned, limits);
        expect(small.map((c) => c.payload.text)).toEqual(chunkPaper(cleaned, limits).map((c) => c.text));
        expect(small.length).toBeGreaterThan(chunks.length); // 8 chunks vs 3 with the default limits
        for (const c of small) expect(c.payload.text.length).toBeLessThanOrEqual(300);
    });
});

describe("prepareChunks (.txt mode, eval:bm25) is unchanged", () => {
    it("keeps the legacy payload and the 270-chunk bio corpus", async () => {
        let total = 0;
        for (const doc of DOCUMENTS) {
            const out = prepareChunks(doc, await loadDocument(doc.path));
            out.forEach((c, i) => {
                expect(Object.keys(c.payload).sort()).toEqual(["filePath", "paragraphIndex", "section", "text", "title"]);
                expect(c.payload.paragraphIndex).toBe(i);
                expect(c.payload.filePath).toBe(doc.id);
                expect(c.searchText.startsWith(`${doc.title}`)).toBe(true);
            });
            total += out.length;
        }
        expect(total).toBe(270);
    });
});

// ---------------------------------------------------------------------------------------------------------
// Real PDF end to end (skipped when the PDFs have not been downloaded)
// ---------------------------------------------------------------------------------------------------------
const rag = loadPapers().find((p) => p.shortName === "RAG");
describe.skipIf(!rag || !fs.existsSync(pdfPathFor(rag, PDF_DIR)))("loadPaperChunks on a real PDF (RAG, 2005.11401v4) (skipped without data/pdfs/: npm run data:download)", () => {
    it("loads, cleans and prepares deterministically", async () => {
        const a = await loadPaperChunks(rag);
        const b = await loadPaperChunks(rag);
        expect(a.chunks).toEqual(b.chunks);
        expect(a.pages).toHaveLength(rag.pages);
        expect(new Set(a.chunks.map((c) => c.chunkId)).size).toBe(a.chunks.length);
        for (const c of a.chunks) {
            expect(a.cleaned.fullText.slice(c.payload.charStart, c.payload.charEnd)).toBe(c.payload.text);
            expect(c.searchText).toBe(paperSearchText(rag.title, c.payload.section, c.payload.text));
        }
        expect(a.chunks.some((c) => c.payload.section.startsWith("2 Methods"))).toBe(true);
    }, 30_000);

    it("reports a missing PDF clearly", async () => {
        await expect(loadPaperChunks(rag, {pdfDir: "/nonexistent-dir"})).rejects.toThrow(/Cannot read PDF .*data:download/);
    });
});

describe("ingest-stats removeStaleOutputs", () => {
    it("deletes only per-paper outputs the run did not write", () => {
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-stale-"));
        try {
            for (const name of ["2005.11401v4.txt", "2310.11511v1.txt", "_stats.json", "notes.txt", "2005.11401v4.jsonl"]) {
                fs.writeFileSync(path.join(dir, name), "x");
            }
            const removed = removeStaleOutputs(dir, ".txt", new Set(["2005.11401v4"]));
            expect(removed).toEqual(["2310.11511v1.txt"]);
            expect(fs.readdirSync(dir).sort()).toEqual(["2005.11401v4.jsonl", "2005.11401v4.txt", "_stats.json", "notes.txt"]);
            expect(removeStaleOutputs(path.join(dir, "missing"), ".txt", new Set())).toEqual([]);
        } finally {
            fs.rmSync(dir, {recursive: true, force: true});
        }
    });
});

describe("loadPaperChunks without the PDF (offline)", () => {
    it("reports a missing PDF with the download hint, and refuses an unimplemented chunker before reading", async () => {
        const record = loadPapers()[0]; // committed manifest; its PDF is not in the empty temp dir
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), "papertrail-nopdf-"));
        try {
            await expect(loadPaperChunks(record, {pdfDir: dir})).rejects.toThrow(/Cannot read PDF .*\.pdf.*data:download/);
            await expect(loadPaperChunks(record, {pdfDir: dir, chunker: "fixed512_o64"})).rejects.toThrow(/not implemented/);
        } finally {
            fs.rmSync(dir, {recursive: true, force: true});
        }
    });
});
