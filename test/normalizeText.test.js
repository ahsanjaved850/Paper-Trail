import {describe, expect, it} from "vitest";
import {buildMatchIndex, dehyphenate, matchForm, normalizeText} from "../src/papertrail/ingest/normalizeText.js";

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
