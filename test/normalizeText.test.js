import {describe, expect, it} from "vitest";
import {buildMatchIndex, dehyphenate, matchForm, normalizeText} from "../src/ingest/normalizeText.js";

describe("normalizeText", () => {
    it("expands ligatures with NFKC (PRD P1)", () => {
        const out = normalizeText("The ﬁrst eﬃcient ﬂow");
        expect(out).toBe("The first efficient flow");
        expect(out).not.toMatch(/[ﬀ-ﬆ]/);
    });

    it("unifies quotes and dashes", () => {
        expect(normalizeText("“Self‑RAG” — it’s 2020–2024")).toBe("\"Self-RAG\" - it's 2020-2024");
    });

    it("removes invisible characters and odd spaces", () => {
        expect(normalizeText("retrie­val​ over the corpus")).toBe("retrieval over the corpus");
    });

    it("collapses spaces, trims lines, keeps paragraph breaks", () => {
        expect(normalizeText("  a   b \r\n  c\t\td \n\n\n\n e  ")).toBe("a b\nc d\n\ne");
    });

    it("is idempotent", () => {
        const once = normalizeText("ﬁ “x” –  y\n\n\n z");
        expect(normalizeText(once)).toBe(once);
    });

    it("turns a lone \"\\r\" into \"\\n\" too", () => {
        // \r\r\r\r -> 4 newlines -> collapsed to one blank line
        expect(normalizeText("a\rb\r\rc\r\r\r\rd")).toBe("a\nb\n\nc\n\nd");
    });

    it("maps every listed quote, dash and invisible variant", () => {
        // ´ (U+00B4) and ″ (U+2033) are left out: NFKC runs first and turns them into " ́" and "''".
        expect(normalizeText("\u2018a\u2019 \u201Ab\u201B \u2032c`")).toBe("'a' 'b' 'c'");
        expect(normalizeText("\u201Ca\u201D \u201Eb\u201F \u00ABc\u00BB")).toBe('"a" "b" "c"');
        expect(normalizeText("a\u2010b\u2011c\u2012d\u2013e\u2014f\u2015g\u2212h")).toBe("a-b-c-d-e-f-g-h");
        expect(normalizeText("\uFEFFa\u00ADb\u200Bc\u200Cd\u200De\u2060f")).toBe("abcdef");
    });

    it("folds full-width forms and Unicode spaces (NFKC)", () => {
        expect(normalizeText("\uFF32\uFF21\uFF27\u3000\uFF11\uFF12 x\u2003y")).toBe("RAG 12 x y");
    });

    it("is idempotent on inputs that hit every replacement step", () => {
        const inputs = [
            "a\r\rb",
            "\u2033x\u2033 caf\u00B4e",
            "\uFEFF\u201Ex\u201F \u2015 \u2212",
            "\uFF32\u3000\u00A0\t x \r\n\r\n\r\n y ",
            "a\t\nb\u00A0\nc \t\n\u3000d",
            "retrie\u00AD\nval \u200B \u2010 \u2011",
        ];
        for (const input of inputs) {
            const once = normalizeText(input);
            expect(normalizeText(once), JSON.stringify(input)).toBe(once);
        }
    });
});

describe("dehyphenate", () => {
    it("joins words split across lines (PRD P5)", () => {
        expect(dehyphenate("dense retrie-\nval works")).toBe("dense retrieval works");
    });

    it("keeps real compounds from the allow-list", () => {
        expect(dehyphenate("a zero-\nshot model")).toBe("a zero-shot model");
        expect(dehyphenate("state-of-the-\nart results")).toBe("state-of-the-art results");
    });

    it("leaves uppercase and non-break hyphens alone", () => {
        expect(dehyphenate("BM-\n25 and Self-RAG")).toBe("BM-\n25 and Self-RAG");
        expect(dehyphenate("RAG-\nToken")).toBe("RAG-\nToken");
    });
});

describe("matchForm and buildMatchIndex", () => {
    it("matchForm ignores line breaks", () => {
        expect(matchForm("dense\npassage   retrieval")).toBe(matchForm("dense passage retrieval"));
    });

    it("maps match-form offsets back to the original text", () => {
        const text = normalizeText("We use a dense\npassage retriever.\n\nIt works.");
        const {matchText, toOriginal} = buildMatchIndex(text);
        const quote = matchForm("dense passage retriever");
        const start = matchText.indexOf(quote);
        expect(start).toBeGreaterThan(-1);
        const charStart = toOriginal[start];
        const charEnd = toOriginal[start + quote.length];
        expect(text.slice(charStart, charEnd)).toBe("dense\npassage retriever");
        expect(toOriginal).toHaveLength(matchText.length + 1);
        expect(toOriginal[matchText.length]).toBe(text.length);
    });
});
