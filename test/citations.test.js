import {describe, expect, it} from "vitest";
import {arxivAbsUrl, isRefusal, parseCitations, resolveAnswer} from "../src/citations.js";
import {REFUSAL_SENTENCE} from "../src/config.js";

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

    it("expands a dash range of up to 20 numbers, but not a longer or reversed one, whose ends are checked one by one", () => {
        // 20 - 1 = 19 < MAX_RANGE (20): expanded
        expect(parseCitations("A [1-20].", 25).numbers).toEqual(Array.from({length: 20}, (_, i) => i + 1));
        // 21 - 1 = 20, not < 20: kept as its two ends
        expect(parseCitations("A [1-21].", 25)).toEqual({answer: "A [1][21].", numbers: [1, 21], invalid: []});
        // with a 5-passage context the far end is out of range: stripped and counted
        expect(parseCitations("A [1-25].", 5)).toEqual({answer: "A [1].", numbers: [1], invalid: [25]});
        // a reversed range is not expanded either
        expect(parseCitations("A [4-2].", 5)).toEqual({answer: "A [4][2].", numbers: [4, 2], invalid: []});
        // a short range that runs past the context keeps its valid part
        expect(parseCitations("A [2-9].", 5)).toEqual({answer: "A [2][3][4][5].", numbers: [2, 3, 4, 5], invalid: [6, 7, 8, 9]});
    });

    it("drops repeats inside one marker, tolerates spaces in it, and tidies the gap a stripped marker leaves", () => {
        expect(parseCitations("A [1, 1, 2].", 5)).toEqual({answer: "A [1][2].", numbers: [1, 2], invalid: []});
        expect(parseCitations("A [ 1 , 3 ].", 5).answer).toBe("A [1][3].");
        expect(parseCitations("A [7] B.", 5)).toEqual({answer: "A B.", numbers: [], invalid: [7]});
    });

    it("ignores repeated listed numbers, rejects non-integers and accepts a null list", () => {
        expect(parseCitations("A [2].", 5, [2, 4, 4, 1.5])).toEqual({answer: "A [2].", numbers: [2, 4], invalid: [1.5]});
        expect(parseCitations("A [2].", 5, /** @type {any} */ (null))).toEqual({answer: "A [2].", numbers: [2], invalid: []});
        expect(parseCitations(/** @type {any} */ (null), 3)).toEqual({answer: "", numbers: [], invalid: []});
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

    it("ignores case, other apostrophes and inner line breaks; null and undefined are not refusals", () => {
        expect(isRefusal(REFUSAL_SENTENCE.toUpperCase())).toBe(true);
        expect(isRefusal("I donʼt know based on the provided papers")).toBe(true);
        expect(isRefusal("I don`t know based\n on the   provided papers.")).toBe(true);
        expect(isRefusal(/** @type {any} */ (null))).toBe(false);
        expect(isRefusal(/** @type {any} */ (undefined))).toBe(false);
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

    it("accepts 4-digit new-style ids and old-style ids with a subject class; rejects malformed ones", () => {
        expect(arxivAbsUrl("0704.0001v1")).toBe("https://arxiv.org/abs/0704.0001");
        expect(arxivAbsUrl("math.GT/0309136v1")).toBe("https://arxiv.org/abs/math.GT/0309136");
        expect(arxivAbsUrl("2310.115111v1")).toBe(""); // 6 digits after the dot
        expect(arxivAbsUrl("HEP-TH/9901001v2")).toBe(""); // archive must be lower case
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

    const ctx = [
        {chunkId: "c1", score: 0.5, source: /** @type {const} */ ("rrf"), payload: {paperId: "2310.11511v1", title: "T", pageStart: 1, pageEnd: 1}},
        {chunkId: "c2", score: 0.4, source: /** @type {const} */ ("rrf"), payload: {paperId: "not-an-id", title: "U", section: "S", pageStart: 2, pageEnd: 3}},
    ];

    it("still counts out-of-range numbers on a refusal (for citation validity)", () => {
        const result = resolveAnswer({answer: "I don't know based on the provided papers. [7]", citations: [7, 9]}, /** @type {any} */ (ctx));
        expect(result).toEqual({answer: REFUSAL_SENTENCE, citations: [], refused: true, invalidCitations: 2});
    });

    it("keeps a listed-only citation, defaults a missing section to \"\" and gives no link for an invalid paperId", () => {
        const result = resolveAnswer({answer: "X [1].", citations: [2]}, /** @type {any} */ (ctx));
        expect(result.answer).toBe("X [1].");
        expect(result.citations).toEqual([
            {n: 1, chunkId: "c1", paperId: "2310.11511v1", title: "T", section: "", pageStart: 1, pageEnd: 1, score: 0.5, absUrl: "https://arxiv.org/abs/2310.11511"},
            {n: 2, chunkId: "c2", paperId: "not-an-id", title: "U", section: "S", pageStart: 2, pageEnd: 3, score: 0.4, absUrl: ""},
        ]);
    });
});
