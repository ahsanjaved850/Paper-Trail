import {describe, expect, it} from "vitest";
import {arxivAbsUrl, isRefusal, parseCitations, resolveAnswer} from "../src/papertrail/citations.js";
import {REFUSAL_SENTENCE} from "../src/papertrail/config.js";

/** RankedResults for a context of `n` passages. */
function chunks(n) {
    return Array.from({length: n}, (_, i) => ({
        chunkId: `chunk-${i + 1}`,
        score: 1 - i / 10,
        source: /** @type {const} */ ("rrf"),
        payload: {
            chunkId: `chunk-${i + 1}`, paperId: i === 1 ? "2005.11401v4" : "2310.11511v1",
            arxivId: i === 1 ? "2005.11401" : "2310.11511", year: 2023,
            title: `Paper ${i + 1}`, section: i === 2 ? "" : `Section ${i + 1}`,
            pageStart: i + 1, pageEnd: i + 2, charStart: 0, charEnd: 1, text: "t", chunkerVersion: "section_v1",
        },
    }));
}

describe("parseCitations", () => {
    it("collects valid inline numbers in order of first appearance", () => {
        expect(parseCitations("A [2]. B [1][2]. C [3].", 5)).toEqual({answer: "A [2]. B [1][2]. C [3].", numbers: [2, 1, 3], invalid: []});
    });

    it("splits grouped markers and expands short ranges", () => {
        expect(parseCitations("A [1, 3]. B [2-4].", 5).answer).toBe("A [1][3]. B [2][3][4].");
        expect(parseCitations("A [1, 3]. B [2–4].", 5).numbers).toEqual([1, 3, 2, 4]);
    });

    it("strips out-of-range numbers and counts them", () => {
        const result = parseCitations("A [7]. B [0]. C [2, 9]. D [7].", 5);
        expect(result.answer).toBe("A. B. C [2]. D.");
        expect(result.numbers).toEqual([2]);
        expect(result.invalid).toEqual([0, 7, 9]);
    });

    it("adds listed numbers that never appear inline, after the inline ones, and validates them", () => {
        const result = parseCitations("A [3].", 5, [1, 3, 8]);
        expect(result.numbers).toEqual([3, 1]);
        expect(result.invalid).toEqual([8]);
    });

    it("treats every number as invalid when the context is empty", () => {
        expect(parseCitations("A [1].", 0)).toEqual({answer: "A.", numbers: [], invalid: [1]});
    });

    it("ignores bracketed text that is not a number", () => {
        expect(parseCitations("The [Retrieve] token [1].", 2).answer).toBe("The [Retrieve] token [1].");
    });
});

describe("isRefusal", () => {
    it("accepts the exact sentence and harmless variations", () => {
        expect(isRefusal(REFUSAL_SENTENCE)).toBe(true);
        expect(isRefusal("  I don’t know based on the provided papers  ")).toBe(true);
        expect(isRefusal('"I don\'t know based on the provided papers." [1]')).toBe(true);
    });

    it("rejects anything with extra words", () => {
        expect(isRefusal("I don't know based on the provided papers, but X.")).toBe(false);
        expect(isRefusal("I don't know.")).toBe(false);
        expect(isRefusal("")).toBe(false);
    });
});

describe("arxivAbsUrl", () => {
    it("builds an unversioned abs URL from a valid paperId", () => {
        expect(arxivAbsUrl("2310.11511v1")).toBe("https://arxiv.org/abs/2310.11511");
        expect(arxivAbsUrl("hep-th/9901001v2")).toBe("https://arxiv.org/abs/hep-th/9901001");
    });

    it("returns an empty string for anything else", () => {
        for (const bad of ["2310.11511", "javascript:alert(1)", "2310.11511v1/../x", "", undefined]) {
            expect(arxivAbsUrl(/** @type {any} */ (bad))).toBe("");
        }
    });
});

describe("resolveAnswer", () => {
    it("maps each valid n to its chunk's metadata", () => {
        const ctx = chunks(3);
        const result = resolveAnswer({answer: "X [2]. Y [3]. Z [6].", citations: [2, 3, 6]}, ctx);
        expect(result.refused).toBe(false);
        expect(result.invalidCitations).toBe(1);
        expect(result.answer).toBe("X [2]. Y [3]. Z.");
        expect(result.citations).toEqual([
            {n: 2, chunkId: "chunk-2", paperId: "2005.11401v4", title: "Paper 2", section: "Section 2", pageStart: 2, pageEnd: 3, score: 0.9, absUrl: "https://arxiv.org/abs/2005.11401"},
            {n: 3, chunkId: "chunk-3", paperId: "2310.11511v1", title: "Paper 3", section: "", pageStart: 3, pageEnd: 4, score: 0.8, absUrl: "https://arxiv.org/abs/2310.11511"},
        ]);
    });

    it("returns the exact refusal sentence with no citations", () => {
        const result = resolveAnswer({answer: "I don’t know based on the provided papers. [1]", citations: [1]}, chunks(2));
        expect(result).toEqual({answer: REFUSAL_SENTENCE, citations: [], refused: true, invalidCitations: 0});
    });

    it("survives a missing or malformed answer object", () => {
        expect(resolveAnswer(/** @type {any} */ ({}), chunks(1))).toEqual({answer: "", citations: [], refused: false, invalidCitations: 0});
    });
});
