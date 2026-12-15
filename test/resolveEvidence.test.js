import {describe, expect, it} from "vitest";
import {
    gradeAgainstSpan,
    gradeChunk,
    indexPaperText,
    overlapChars,
    resolveEvidence,
    resolveQuote,
    spansCovered,
} from "../src/papertrail/eval/resolveEvidence.js";
import {normalizeText} from "../src/papertrail/ingest/normalizeText.js";

const P = "2310.11511v1";
// Already normalised, like CleanedPaper.fullText: line breaks kept, one space between words.
const FULL_TEXT = normalizeText(
    "1 Introduction\n" +
    "Large language models often produce factual errors.\n" +
    "We introduce Self-RAG, which trains a single LM to retrieve\n" +
    "on demand and reflect on its own generations using reflection tokens.\n\n" +
    "2 Related Work\n" +
    "Retrieval-augmented generation improves factuality."
);

describe("resolveQuote", () => {
    it("finds a quote across a line break and returns offsets into the original text", () => {
        const quote = "trains a single LM to retrieve on demand and reflect on its own generations";
        const match = resolveQuote(quote, FULL_TEXT);
        expect(match).not.toBeNull();
        const {charStart, charEnd, occurrences} = /** @type {NonNullable<typeof match>} */ (match);
        expect(occurrences).toBe(1);
        expect(FULL_TEXT.slice(charStart, charEnd)).toBe("trains a single LM to retrieve\non demand and reflect on its own generations");
        expect(charStart).toBe(FULL_TEXT.indexOf("trains"));
        expect(charEnd).toBe(FULL_TEXT.indexOf("generations") + "generations".length);
    });

    it("normalises the quote (curly quotes, dashes, extra spaces) before matching", () => {
        const match = resolveQuote("  We introduce Self‑RAG,   which trains ", FULL_TEXT);
        expect(match && FULL_TEXT.slice(match.charStart, match.charEnd)).toBe("We introduce Self-RAG, which trains");
    });

    it("is an exact match: wrong case or a changed word is not found", () => {
        expect(resolveQuote("we introduce self-rag", FULL_TEXT)).toBeNull();
        expect(resolveQuote("trains one LM to retrieve", FULL_TEXT)).toBeNull();
        expect(resolveQuote("   ", FULL_TEXT)).toBeNull();
    });

    it("matches a quote that spans a paragraph break", () => {
        const match = resolveQuote("reflection tokens. 2 Related Work", FULL_TEXT);
        expect(match && FULL_TEXT.slice(match.charStart, match.charEnd)).toBe("reflection tokens.\n\n2 Related Work");
    });

    it("counts occurrences and returns the first", () => {
        const text = "alpha beta gamma. alpha beta gamma.";
        const match = resolveQuote("alpha beta", indexPaperText(text));
        expect(match).toEqual({charStart: 0, charEnd: 10, occurrences: 2});
    });
});

describe("resolveEvidence", () => {
    it("resolves found quotes and reports the rest with a reason", () => {
        const papers = {[P]: indexPaperText(FULL_TEXT)};
        const {resolved, failures} = resolveEvidence(
            [
                {paper_id: P, quote: "Retrieval-augmented generation improves factuality.", required: true},
                {paper_id: P, quote: "this sentence is not in the paper", required: false},
                {paper_id: "9999.99999v1", quote: "anything", required: false},
            ],
            (id) => papers[id]
        );
        expect(resolved).toHaveLength(1);
        expect(resolved[0]).toMatchObject({paperId: P, required: true});
        expect(FULL_TEXT.slice(resolved[0].charStart, resolved[0].charEnd)).toBe("Retrieval-augmented generation improves factuality.");
        expect(failures).toEqual([
            {index: 1, paperId: P, quote: "this sentence is not in the paper", reason: "not_found"},
            {index: 2, paperId: "9999.99999v1", quote: "anything", reason: "unknown_paper"},
        ]);
    });
});

describe("graded relevance (PRD §14.1)", () => {
    const span = {paperId: P, quote: "q", required: true, charStart: 1000, charEnd: 1400}; // 400 chars

    it("overlap is 0 across papers even at the same offsets", () => {
        expect(overlapChars({paperId: "other", charStart: 1000, charEnd: 1400}, span)).toBe(0);
        expect(overlapChars({paperId: P, charStart: 1300, charEnd: 2000}, span)).toBe(100);
        expect(overlapChars({paperId: P, charStart: 1400, charEnd: 2000}, span)).toBe(0); // end is exclusive
    });

    it("2 when the chunk covers >= 90% of the span", () => {
        expect(gradeAgainstSpan({paperId: P, charStart: 0, charEnd: 5000}, span)).toBe(2);
        expect(gradeAgainstSpan({paperId: P, charStart: 1040, charEnd: 2000}, span)).toBe(2); // 360/400 = 0.9
        expect(gradeAgainstSpan({paperId: P, charStart: 1041, charEnd: 2000}, span)).toBe(1); // 359/400
    });

    it("1 when the chunk covers >= 30% of the span or >= 80 characters", () => {
        expect(gradeAgainstSpan({paperId: P, charStart: 1320, charEnd: 2000}, span)).toBe(1); // 80 chars = 20%
        expect(gradeAgainstSpan({paperId: P, charStart: 1321, charEnd: 2000}, span)).toBe(0); // 79 chars
        const short = {...span, charEnd: 1100}; // 100 chars
        expect(gradeAgainstSpan({paperId: P, charStart: 1070, charEnd: 2000}, short)).toBe(1); // 30/100 = 0.3
        expect(gradeAgainstSpan({paperId: P, charStart: 1071, charEnd: 2000}, short)).toBe(0); // 29/100
    });

    it("a chunk's grade is the maximum over the question's spans", () => {
        const spanB = {paperId: P, quote: "q", required: false, charStart: 3000, charEnd: 3050};
        const chunk = {paperId: P, charStart: 2900, charEnd: 3100}; // covers all of B, none of A
        expect(gradeChunk(chunk, [span, spanB])).toBe(2);
        expect(gradeChunk(chunk, [span])).toBe(0);
        expect(gradeChunk(chunk, [])).toBe(0);
        expect(spansCovered(chunk, [span, spanB])).toEqual([false, true]);
    });

    it("works end to end: a chunk sliced from the text grades against its resolved quote", () => {
        const papers = {[P]: FULL_TEXT};
        const {resolved} = resolveEvidence(
            [{paper_id: P, quote: "We introduce Self-RAG, which trains a single LM to retrieve on demand", required: true}],
            (id) => papers[id]
        );
        const paraStart = FULL_TEXT.indexOf("Large language");
        const paraEnd = FULL_TEXT.indexOf("2 Related Work");
        expect(gradeChunk({paperId: P, charStart: paraStart, charEnd: paraEnd}, resolved)).toBe(2);
        const relatedWork = {paperId: P, charStart: paraEnd, charEnd: FULL_TEXT.length};
        expect(gradeChunk(relatedWork, resolved)).toBe(0);
    });
});
