import {describe, expect, it} from "vitest";
import {buildContext, formatPages, neutralizeBracketNumbers, passageLabel} from "../src/papertrail/buildContext.js";

/** A paper chunk payload with sensible defaults. */
function paper(overrides = {}) {
    return {
        chunkId: "id", paperId: "2310.11511v1", arxivId: "2310.11511", year: 2023,
        title: "Self-RAG", section: "3 Method", pageStart: 4, pageEnd: 4,
        charStart: 0, charEnd: 10, text: "Some text.", chunkerVersion: "section_v1",
        ...overrides,
    };
}

describe("buildContext", () => {
    it("numbers passages from 1 in the given order with (Title, §Section, p. X) labels", () => {
        const context = buildContext([
            {payload: paper({text: "First."})},
            {payload: paper({title: "RAG", section: "2 Methods", pageStart: 2, pageEnd: 3, text: "Second."})},
        ]);
        expect(context).toBe(
            "[1] (Self-RAG, §3 Method, p. 4)\nFirst.\n\n" +
            "[2] (RAG, §2 Methods, pp. 2–3)\nSecond.",
        );
    });

    it("leaves out a missing section", () => {
        expect(buildContext([{payload: paper({section: ""})}])).toBe("[1] (Self-RAG, p. 4)\nSome text.");
    });

    it("rewrites the paper's own [12]-style reference markers so they can't pass as citations", () => {
        const context = buildContext([{payload: paper({text: "As shown in [12] and [3, 7], see also [4–6]."})}]);
        expect(context).toContain("As shown in (ref. 12) and (ref. 3, 7), see also (ref. 4–6).");
        expect(context).not.toMatch(/\[(12|3, 7|4–6)\]/);
    });

    it("returns an empty string for no chunks", () => {
        expect(buildContext([])).toBe("");
    });

    it("keeps the legacy .txt format for the old pipeline", () => {
        const context = buildContext([
            {payload: {filePath: "src/docs/altman.txt", paragraphIndex: 1, text: "Altman studied at Stanford.", title: "Sam Altman", section: null}},
            {payload: {filePath: "src/docs/jason.txt", paragraphIndex: 25, text: "Karate.", title: "Jason Statham", section: "Personal life"}},
        ]);
        expect(context).toBe(
            "File: src/docs/altman.txt - Paragraph 2 (Sam Altman): Altman studied at Stanford.\n\n" +
            "File: src/docs/jason.txt - Paragraph 26 (Jason Statham — Personal life): Karate.",
        );
    });
});

describe("helpers", () => {
    it("formatPages", () => {
        expect(formatPages(4, 4)).toBe("p. 4");
        expect(formatPages(4, undefined)).toBe("p. 4");
        expect(formatPages(4, 6)).toBe("pp. 4–6");
        expect(formatPages(undefined, undefined)).toBe("");
    });

    it("passageLabel trims parts and drops empty ones", () => {
        expect(passageLabel(paper({title: " T ", section: "  "}))).toBe("(T, p. 4)");
    });

    it("neutralizeBracketNumbers leaves non-numeric brackets alone", () => {
        expect(neutralizeBracketNumbers("[Retrieve] token and [CLS]; [1;2]")).toBe("[Retrieve] token and [CLS]; (ref. 1;2)");
    });
});
