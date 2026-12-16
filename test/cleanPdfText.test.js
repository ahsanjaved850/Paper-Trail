import fs from "node:fs";
import {describe, expect, it} from "vitest";
import {PDF_DIR} from "../src/config.js";
import {
    ARXIV_STAMP,
    buildVocabulary,
    cleanPdfText,
    decideHyphen,
    findRunningHeaders,
    isAppendixStart,
    pageOf,
    pageSpan,
} from "../src/ingest/cleanPdfText.js";
import {normalizeText} from "../src/ingest/normalizeText.js";
import {loadPapers, pdfPathFor} from "../src/ingest/manifest.js";

// Offline unit tests on synthetic pages shaped like unpdf output: one line per text row, no blank lines.
// A last block runs on one real PDF when data/pdfs/ is present (it is gitignored, so CI skips it).

/** A body line about as wide as a single-column page. */
const WIDE = "this is a full width line of body text that goes on until the right margin of the page";

/**
 * @param {string[][]} pages - Lines per page.
 * @param {{ paperId?: string, title?: string, keepAppendices?: boolean }} [opts]
 */
function clean(pages, opts) {
    return cleanPdfText(pages.map((lines, i) => ({page: i + 1, text: lines.join("\n")})), opts);
}

describe("P1 normalisation", () => {
    it("expands ligatures and unifies quotes and dashes", () => {
        const out = clean([["1 Introduction", "The ﬁrst “efﬁcient” retriever—ﬂoor ﬀ ﬃ ﬄ ﬅ ﬆ."]]);
        expect(out.fullText).not.toMatch(/[ﬀ-ﬆ]/);
        expect(out.fullText).toContain('The first "efficient" retriever-floor ff ffi ffl st st.');
    });

    it("returns text already in normalizeText() form", () => {
        const out = clean([["1 Introduction", "Some  text\twith   spaces ", "and a soft break."], ["  more text  "]]);
        expect(normalizeText(out.fullText)).toBe(out.fullText);
    });
});

describe("P2 arXiv stamp", () => {
    it("removes the side stamp line", () => {
        const out = clean([["arXiv:2310.11511v1 [cs.CL] 17 Oct 2023", "1 Introduction", "Body text."]]);
        expect(out.fullText).not.toMatch(/arXiv:\d/);
        expect(out.removed.stamps).toBe(1);
        expect(ARXIV_STAMP.test("arXiv:2005.11401v4 [cs.CL] 12 Apr 2021")).toBe(true);
        expect(ARXIV_STAMP.test("see arXiv:2005.11401 for details")).toBe(false);
    });

    it("keeps arXiv ids inside sentences", () => {
        const out = clean([["1 Introduction", "We cite arXiv:2305.14387, 2023 in the text."]]);
        expect(out.fullText).toContain("arXiv:2305.14387");
    });
});

describe("P3 number-only lines", () => {
    it("drops page numbers and axis ticks but keeps numbers inside text", () => {
        const out = clean([["1 Introduction", "We train 3 models.", "3"], ["40", "50", "Accuracy rises to 50 points.", "4"]]);
        expect(out.fullText).toBe("1 Introduction\nWe train 3 models.\nAccuracy rises to 50 points.");
        expect(out.removed.pageNumbers).toBe(4);
    });
});

describe("P4 running headers and footers", () => {
    const header = "Published as a conference paper at ICLR 2024";
    // Body lines differ per page: on these tiny pages every line is near an edge.
    const pages = [
        [header, "1 Introduction", `${WIDE} one`, "first page text ends here."],
        [header, `${WIDE} two`, "second page text ends here."],
        [header, `${WIDE} three`, "third page text ends here.", "Preprint footer"],
        ["Some other top line", `${WIDE} four`, "fourth page text ends here."],
    ];

    it("finds lines repeated on more than half the pages (digits masked)", () => {
        const keys = findRunningHeaders(pages.map((p) => p));
        expect(keys.has("Published as a conference paper at ICLR #")).toBe(true);
        expect(keys.has("Preprint footer")).toBe(false); // 1 page of 4
    });

    it("removes them from the output", () => {
        const out = clean(pages);
        expect(out.fullText).not.toContain("Published as a conference paper");
        expect(out.fullText).toContain("Some other top line");
        expect(out.removed.runningHeaders).toBe(3);
    });

    it("masks digits, so a dated header matches on every page", () => {
        const dated = [1, 2, 3, 4].map((n) => [`Published in TMLR (0${n}/2022)`, `${WIDE} ${"x".repeat(n)}`, `page ${n} text ends.`]);
        const out = clean(dated);
        expect(out.fullText).not.toContain("Published in TMLR");
    });

    it("strips header text glued to the first line of a page", () => {
        const glued = [
            ["Preprint.", "1 Introduction", "Body of page one."],
            ["Preprint.Step 1: Retrieve K documents", "Body of page two."],
            ["Preprint.", "Body of page three."],
            ["Preprint.", "Body of page four."],
        ];
        const out = clean(glued);
        expect(out.fullText).not.toContain("Preprint");
        expect(out.fullText).toContain("Step 1: Retrieve K documents");
    });

    it("keeps the page-1 title when the paper repeats it as the running head (REALM)", () => {
        const title = "REALM: Retrieval-Augmented Language Model Pre-Training";
        const titled = [
            [title, "Kelvin Guu Kenton Lee", "Abstract", `${WIDE} one`, "first page text ends here."],
            [title, `${WIDE} two`, "second page text ends here."],
            [title, `${WIDE} three`, "third page text ends here."],
            [title, `${WIDE} four`, "fourth page text ends here."],
        ];
        const out = clean(titled, {title: "REALM: Retrieval-augmented language model pre-training"});
        expect(out.fullText.startsWith(title)).toBe(true); // P6 may join it with the author line
        expect(out.fullText.split(title)).toHaveLength(2); // kept once, removed from pages 2-4
        expect(out.removed.runningHeaders).toBe(3);
        // Without the title option the old behaviour holds: every copy goes.
        expect(clean(titled).fullText).not.toContain(title);
    });

    it("does not keep a venue header on page 1 just because a title is given", () => {
        const out = clean(pages, {title: "Some Paper Title"});
        expect(out.fullText).not.toContain("Published as a conference paper");
    });

    it("needs at least 3 pages, so 2-page inputs keep their lines", () => {
        const out = clean([["Same top", "1 Introduction", "a."], ["Same top", "b."]]);
        expect(out.fullText).toContain("Same top");
    });

    it("only considers the top and bottom 3 lines, and ignores very short repeated lines", () => {
        // 8 lines per page: indices 0-2 and 5-7 are edges; the repeated sentence sits at index 3.
        const mid = [1, 2, 3, 4].map((n) => [
            `top ${"x".repeat(n)} line`, `second ${"y".repeat(n)}`, `third ${"z".repeat(n)}`,
            "Repeated middle sentence here.",
            `fifth ${"w".repeat(n)}`, `sixth ${"v".repeat(n)}`, `seventh ${"u".repeat(n)}`,
            `p. ${n}`, // bottom edge on every page, but its key "p. #" has only 2 non-digit, non-space chars
        ]);
        expect(findRunningHeaders(mid).size).toBe(0);
        const out = clean(mid);
        expect(out.removed.runningHeaders).toBe(0);
        expect(out.fullText.split("Repeated middle sentence here.")).toHaveLength(5); // all 4 copies kept
        expect(out.fullText).toContain("p. 4");
        // Control: the same sentence at the top of each page is a running header.
        const top = mid.map((lines) => ["Repeated middle sentence here.", ...lines.slice(1, 3), ...lines.slice(4)]);
        expect(findRunningHeaders(top).has("Repeated middle sentence here.")).toBe(true);
    });
});

describe("P5 de-hyphenation", () => {
    it("joins words split at a line end and keeps real compounds", () => {
        const out = clean([["1 Introduction", "we use a retrie-", "val model that is state-of-the-", "art and zero-", "shot capable."]]);
        expect(out.fullText).toContain("we use a retrieval model that is state-of-the-art and zero-shot capable.");
        expect(out.removed.hyphenationsJoined).toBe(1);
    });

    it("de-hyphenates across a page break", () => {
        const out = clean([["1 Introduction", `${WIDE} retrie-`], ["val continues here."]]);
        expect(out.fullText).toContain("retrieval continues here.");
    });

    it("keeps a hyphen before a capital or digit, without a space", () => {
        const out = clean([["1 Introduction", "the Self-", "RAG model beats GPT-", "4 on this task with care."]]);
        expect(out.fullText).toContain("the Self-RAG model beats GPT-4 on this task");
    });

    it("buildVocabulary collects words and hyphenated pairs but not a line's trailing fragment", () => {
        const vocab = buildVocabulary(["a state-of-the-art ColBERT retrie-", "val model"]);
        expect(vocab.words.has("colbert")).toBe(true);
        expect(vocab.pairs.has("state-of")).toBe(true);
        expect(vocab.words.has("retrie")).toBe(false);
    });

    it("decideHyphen lets the paper's own text decide, then falls back to word evidence", () => {
        const vocab = buildVocabulary(["we compare ColBERT with long-tail retrieval and stack depth augmented with memory"]);
        expect(decideHyphen("Col", "BERT", vocab)).toBe("join");
        expect(decideHyphen("long", "tail", vocab)).toBe("keep");
        expect(decideHyphen("stack", "augmented", vocab)).toBe("keep");
        expect(decideHyphen("computa", "tion", vocab)).toBe("join");
        expect(decideHyphen("cross", "attention")).toBe("keep");
        expect(decideHyphen("embedding", "based")).toBe("keep");
        expect(decideHyphen("U", "shaped")).toBe("keep");
    });

    it("keeps the hyphen inside a hyphenated chain and in a number range", () => {
        const out = clean([["1 Introduction", "a BART sequence-to-", "sequence model wins 72-", "83% of the time here."]]);
        expect(out.fullText).toContain("a BART sequence-to-sequence model wins 72-83% of the time here.");
    });

    it("keeps a suspended hyphen and a real dash at a line end as words apart", () => {
        const out = clean([["1 Introduction", "both short-", "and long-form answers", "matter here — ", "and they do."]]);
        expect(out.fullText).toContain("both short- and long-form answers matter here - and they do.");
    });

    it("joins a URL broken across lines without a space", () => {
        const out = clean([["1 Introduction", "code is at https://github.", "com/org/repo for all to use."]]);
        expect(out.fullText).toContain("https://github.com/org/repo for all");
    });

    it("turns control characters into spaces", () => {
        const out = clean([["1 Introduction", "odd\u0007bytes\u001Fhere."]]);
        expect(out.fullText).toContain("odd bytes here.");
    });

    it("keeps an unspaced real dash at a line end as \"-\" instead of treating it as a hyphenation break", () => {
        for (const dash of ["\u2014", "\u2013", "\u2012", "\u2015", "\u2212"]) {
            const out = clean([["1 Introduction", `we get a good answer${dash}`, "which is fast here."]]);
            expect(out.fullText, dash).toBe("1 Introduction\nwe get a good answer-which is fast here.");
            expect(out.removed.hyphenationsJoined).toBe(0);
        }
        // Control: the same break with a plain hyphen is a syllable break to decideHyphen and gets joined.
        const hyphen = clean([["1 Introduction", "we get a good answer-", "which is fast here."]]);
        expect(hyphen.fullText).toBe("1 Introduction\nwe get a good answerwhich is fast here.");
        expect(hyphen.removed.hyphenationsJoined).toBe(1);
    });

    it("drops a U+E000 already in the input, a dash-only line, and NUL / C1 control characters", () => {
        const out = clean([["1 Introduction", "odd\uE000mark and\u0093quote\u0000nul text", "\u2014", "goes on here."]]);
        expect(out.fullText).toBe("1 Introduction\noddmark and quote nul text goes on here.");
    });
});

describe("P6 paragraphs", () => {
    it("joins soft line breaks into one line per paragraph", () => {
        const out = clean([["1 Introduction", WIDE, WIDE, "short last line."]]);
        expect(out.fullText).toBe(`1 Introduction\n${WIDE} ${WIDE} short last line.`);
    });

    it("starts a new paragraph after a short sentence-final line", () => {
        const out = clean([["1 Introduction", WIDE, "ends here.", WIDE, "second ends."]]);
        expect(out.fullText.split("\n")).toEqual(["1 Introduction", `${WIDE} ends here.`, `${WIDE} second ends.`]);
    });

    it("keeps a sentence-final full-width line inside its paragraph", () => {
        const full = `${WIDE.slice(0, -10)} end here.`;
        const out = clean([["1 Introduction", WIDE, full, WIDE, "last."]]);
        expect(out.fullText.split("\n")).toHaveLength(2);
    });

    it("keeps headings on their own lines and starts captions and bullets on new lines", () => {
        const out = clean([["1 Introduction", WIDE, "2 Method", WIDE, "Figure 1: Overview of the model", "• first bullet item", "3 Results", "Done."]]);
        expect(out.fullText.split("\n")).toEqual(["1 Introduction", WIDE, "2 Method", WIDE, "Figure 1: Overview of the model", "• first bullet item", "3 Results", "Done."]);
        expect(out.headings.map((h) => h.title)).toEqual(["1 Introduction", "2 Method", "3 Results"]);
    });

    it("starts a weak caption (\"Table 3.\") on a new line only after a sentence end", () => {
        const out = clean([["1 Introduction", "as shown in", "Table 3. The scores rise.", "We stop.", "Table 4. Ablations of the model."]]);
        expect(out.fullText.split("\n")).toEqual(["1 Introduction", "as shown in Table 3. The scores rise.", "We stop.", "Table 4. Ablations of the model."]);
    });

    it("joins a heading wrapped over two lines", () => {
        const out = clean([["1 INTRODUCTION", "Text.", "2 SPARSE LEXICAL REPRESENTATIONS FOR", "FIRST-STAGE RANKING", "Body text."]]);
        expect(out.headings.map((h) => h.title)).toEqual(["1 INTRODUCTION", "2 SPARSE LEXICAL REPRESENTATIONS FOR FIRST-STAGE RANKING"]);
    });

    it("splits an inline IEEE abstract into a heading and its text", () => {
        const out = clean([["Abstract—Large Language Models showcase impressive capabilities.", "I. INTRODUCTION", "Body."]]);
        expect(out.fullText.split("\n").slice(0, 2)).toEqual(["Abstract", "Large Language Models showcase impressive capabilities."]);
        expect(out.headings[0].title).toBe("Abstract");
    });

    it("records every heading as a whole line of fullText", () => {
        const out = clean([["Abstract", "Text.", "1 Introduction", WIDE, "2 Method", "Text."]]);
        for (const h of out.headings) {
            expect(out.fullText.slice(h.charStart, h.charEnd)).toBe(h.title);
            expect(h.charStart === 0 || out.fullText[h.charStart - 1] === "\n").toBe(true);
        }
    });
});

describe("P7 references and appendices", () => {
    const pages = [
        ["1 Introduction", "Body of the paper."],
        ["2 Conclusion", "We conclude.", "References", "A. Sharma, B. Lee. A paper title. 2020."],
        ["Kelvin Guu, Kenton Lee. REALM: A", "A Heterogenous Benchmark for Zero-shot Eval-", "uation. 2021."],
        ["A Implementation Details", "We use 8 GPUs.", "B More Results", "Table 5 shows more."],
    ];

    it("cuts from the References heading to the first appendix heading, keeping appendices", () => {
        const out = clean(pages);
        expect(out.referencesFound).toBe(true);
        expect(out.appendixFound).toBe(true);
        expect(out.fullText).not.toContain("References");
        expect(out.fullText).not.toContain("Sharma");
        expect(out.fullText).not.toContain("Heterogenous");
        expect(out.fullText).toContain("A Implementation Details\nWe use 8 GPUs.");
        expect(out.removed.referenceLines).toBe(5);
        expect(out.headings.map((h) => h.title)).toEqual(["1 Introduction", "2 Conclusion", "A Implementation Details", "B More Results"]);
    });

    it("cuts to the end when keepAppendices is false", () => {
        const out = clean(pages, {keepAppendices: false});
        expect(out.fullText).toBe("1 Introduction\nBody of the paper.\n2 Conclusion\nWe conclude.");
        expect(out.removed.appendixLines).toBe(4);
    });

    it("cuts to the end when no appendix follows", () => {
        const out = clean([["1 Introduction", "Body."], ["REFERENCES", "J. Doe. Title. 2019."]]);
        expect(out.fullText).toBe("1 Introduction\nBody.");
        expect(out.appendixFound).toBe(false);
    });

    it("uses the last References heading", () => {
        const out = clean([["1 Introduction", "References", "are discussed below."], ["2 Method", "Text."], ["References", "Ref one. 2020."]]);
        expect(out.fullText).toContain("2 Method");
        expect(out.fullText).not.toContain("Ref one");
    });

    it("keeps a caption on the page that holds the appendix heading", () => {
        const out = clean([
            ["1 Introduction", "Body of the paper."],
            ["References", "J. Doe. Title. In Proceedings of ACL, 2019."],
            ["Figure 7: Prompt used for the judge model", "A Prompts", "We list prompts."],
        ]);
        expect(out.fullText).toContain("Figure 7: Prompt used for the judge model\nA Prompts\nWe list prompts.");
        expect(out.fullText).not.toContain("J. Doe");
    });

    it("reports a paper without references", () => {
        const out = clean([["1 Introduction", "Body."]]);
        expect(out.referencesFound).toBe(false);
        expect(out.removed.referenceLines).toBe(0);
    });

    it("tells appendix headings from reference lines", () => {
        for (const yes of ["Appendix", "APPENDIX", "Appendices for Retrieval-Augmented Generation for", "A Distant Supervision", "A. Datasets", "A.1 MMLU", "A SCALABILITY AND COMPUTATIONAL EFFICIENCY OF THE"]) {
            expect(isAppendixStart(yes), yes).toBe(true);
        }
        for (const no of ["A. Sharma, “Gar-meets-rag paradigm for zero-shot information re-", "A. Vaswani, N. Shazeer, N. Parmar", "A Heterogenous Benchmark for Zero-shot Eval-", "A. B. Smith and others", "A Survey of Retrieval 2023", "Advances in Neural Information Processing Systems"]) {
            expect(isAppendixStart(no), no).toBe(false);
        }
    });
});

describe("P8 page map", () => {
    const pages = [
        ["1 Introduction", WIDE, `${WIDE} retrie-`],
        ["val continues on page two.", "2 Method", "Method text."],
        ["References", "Ref. 2020."],
        ["A Appendix", "Appendix text."],
    ];
    const out = clean(pages);

    it("maps every character to the page it came from", () => {
        const {fullText, pageStarts} = out;
        expect(pageStarts).toHaveLength(4);
        expect(pageOf(pageStarts, 0)).toBe(1);
        expect(pageOf(pageStarts, fullText.indexOf("retrieval"))).toBe(1); // starts on page 1
        expect(pageOf(pageStarts, fullText.indexOf("val continues") + 3)).toBe(2); // "continues" is on page 2
        expect(pageOf(pageStarts, fullText.indexOf("2 Method"))).toBe(2);
        expect(pageOf(pageStarts, fullText.indexOf("Appendix text"))).toBe(4);
        expect(pageOf(pageStarts, fullText.length - 1)).toBe(4);
        for (let i = 0; i < fullText.length; i++) {
            const p = pageOf(pageStarts, i);
            expect(p).toBeGreaterThanOrEqual(1);
            expect(p).toBeLessThanOrEqual(4);
        }
    });

    it("gives a page emptied by cleaning the next page's start, so it is never returned", () => {
        expect(out.pageStarts[2]).toBe(out.pageStarts[3]); // page 3 held only references
        expect(out.pageStarts).toEqual([...out.pageStarts].sort((a, b) => a - b));
    });

    it("pageSpan covers a range across a page break", () => {
        const start = out.fullText.indexOf(WIDE);
        const end = out.fullText.indexOf("2 Method");
        expect(pageSpan(out.pageStarts, start, end)).toEqual({pageStart: 1, pageEnd: 2});
        expect(pageSpan(out.pageStarts, start, start + 5)).toEqual({pageStart: 1, pageEnd: 1});
    });
});

describe("determinism and edge cases", () => {
    it("gives the same output for the same input", () => {
        const pages = [["1 Introduction", WIDE, "x."], ["2 Method", "y."]];
        expect(clean(pages)).toEqual(clean(pages));
    });

    it("handles empty input and empty pages", () => {
        expect(clean([]).fullText).toBe("");
        const out = clean([[""], ["1 Introduction", "Text."], [""]]);
        expect(out.fullText).toBe("1 Introduction\nText.");
        expect(out.pageStarts).toEqual([0, 0, out.fullText.length]);
    });

    it("accepts plain strings as pages and passes the paperId through", () => {
        const out = cleanPdfText(["1 Introduction\nText."], {paperId: "2005.11401v4"});
        expect(out.paperId).toBe("2005.11401v4");
        expect(out.fullText).toBe("1 Introduction\nText.");
    });

    it("reports the page count, and removed.lines as the sum of the line-removing rules", () => {
        const out = clean([
            ["arXiv:2310.11511v1 [cs.CL] 17 Oct 2023", "Running head text", "1 Introduction", "Body uses retrie-", "val here.", "3"],
            ["Running head text", "More body.", "4"],
            ["Running head text", "References", "J. Doe. Title. 2019."],
            ["Running head text", "A Implementation Details", "We use 8 GPUs."],
        ], {keepAppendices: false});
        expect(out.pages).toBe(4);
        expect(out.appendixFound).toBe(true);
        expect(out.fullText).toBe("1 Introduction\nBody uses retrieval here.\nMore body.");
        expect(out.removed).toEqual({
            stamps: 1, // the arXiv stamp
            pageNumbers: 2, // "3", "4"
            runningHeaders: 4, // "Running head text" on pages 1-4
            referenceLines: 2, // "References", "J. Doe. Title. 2019."
            appendixLines: 2, // "A Implementation Details", "We use 8 GPUs." (keepAppendices: false)
            hyphenationsJoined: 1, // "retrie-" + "val"
            lines: 11, // 1 + 2 + 4 + 2 + 2 = 11 (hyphenationsJoined is not a removed line)
        });
    });
});

// ---------------------------------------------------------------------------------------------------------
// One real paper (skipped when the PDFs have not been downloaded)
// ---------------------------------------------------------------------------------------------------------
const selfRag = loadPapers().find((p) => p.shortName === "Self-RAG");
const selfRagPdf = selfRag ? pdfPathFor(selfRag, PDF_DIR) : "";

describe.skipIf(!fs.existsSync(selfRagPdf))("real PDF: Self-RAG (2310.11511v1) (skipped without data/pdfs/: npm run data:download)", () => {
    it("removes stamp, headers and references and keeps the appendix", async () => {
        const {loadPdf} = await import("../src/ingest/loadPdf.js");
        const {pages} = await loadPdf(selfRagPdf);
        expect(pages).toHaveLength(selfRag.pages);
        const out = cleanPdfText(pages, {paperId: "2310.11511v1"});
        expect(out.fullText).not.toMatch(/arXiv:2310\.11511v1 \[/);
        expect(out.fullText).not.toMatch(/^Preprint\.$/m);
        expect(out.fullText).not.toMatch(/[ﬀ-ﬆ]/);
        expect(out.referencesFound).toBe(true);
        expect(out.appendixFound).toBe(true);
        expect(out.fullText).not.toContain("Tom Kwiatkowski, Jennimaria Palomaki"); // a reference entry
        expect(out.headings.map((h) => h.title)).toContain("3.2.1 TRAINING THE CRITIC MODEL");
        expect(normalizeText(out.fullText)).toBe(out.fullText);
    }, 30_000);
});
