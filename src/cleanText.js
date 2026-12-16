// Remove Wikipedia clutter that adds noise to embeddings and BM25 without adding facts.
// Every pattern below was taken from the documents in qdrant_demo/docs/. Real sentences are never removed:
// only reference markers, maintenance banners, navigation lines and embed boilerplate.

// Whole lines that are page navigation or maintenance notices, not content.
const JUNK_LINE_PATTERNS = [
    /^(Main articles?|See also|Further information):.*$/, // "Main article: SpaceX", "See also: Musk family"
    /^This (section|article|paragraph) (may|needs|is an excerpt|contains|relies)\b.*$/, // "This section may be unbalanced ...", "This article needs additional citations ..."
    /^These paragraphs are an excerpt from\b.*$/, // "These paragraphs are an excerpt from Wealth of Elon Musk.edit"
    /^Duration: .*\d+:\d\d$/, // video player: "Duration: 1 minute and 0 seconds.1:00"
    /^External videos$/,
    /^video icon .*$/, // "video icon Musk speaks of his early business experience ... on YouTube"
    /^.*Edit this at Wikidata$/, // infobox footer: "Stats at Baseball Reference Edit this at Wikidata"
];

/**
 * Clean one document's text before chunking. Pure function.
 *
 * - removes reference markers: "[94]", footnote letters "[a]" (but not the quote edit "believe[s]"),
 *   "[citation needed]", "[page needed]", "[non-primary source needed]", "[sic]"
 * - removes navigation and maintenance lines ("Main article: ...", "See also: ...",
 *   "This section may be unbalanced ...", video-player and Wikidata leftovers)
 * - turns embedded-tweet headers ("Avatar of Elon Musk / Elon Musk / (@elonmusk) / tweeted:")
 *   into one line: "Elon Musk tweeted:"
 * - removes pronunciation guides: "(/ˈsteɪθəm/ STAY-thəm; born ...)" -> "(born ...)"
 * - tidies whitespace: trailing spaces, stray spaces before punctuation, 3+ newlines -> 2
 *
 * Paragraph breaks (blank lines) and single line breaks are kept: chunkingDoc uses them.
 *
 * @param {string} text - Raw document text.
 * @returns {string} Cleaned text.
 */
export function cleanText(text) {
    let out = text.replace(/\r\n?/g, "\n");

    // Reference markers
    out = out
        .replace(/\[\d+\]/g, "") // [94]
        .replace(/\[[a-z]\]/g, (marker, offset, all) => // footnote letters [a] ... but "believe[s]" is a quote edit: keep it
            marker === "[s]" && /[a-z]/.test(all[offset - 1] ?? "") ? marker : "")
        .replace(/\[(?:citation|page|non-primary source|better source|clarification|when|who|according to whom)[^\]]*needed\s*\]/gi, "")
        .replace(/\s*\[sic\]/gi, "");

    // Embedded tweets: "Avatar of X\nX \n(@handle)\ntweeted:" -> "X tweeted:"
    out = out.replace(/^Avatar of [^\n]*\n([^\n]+?)\s*\n\(@\w+\)\s*\n\s*tweeted:/gm, "$1 tweeted:");

    // Pronunciation guides and the audio icon inside the opening parenthesis
    out = out.replace(/\s*ⓘ/g, "").replace(/\(\/[^/\n]+\/[^;)\n]*;\s*/g, "(");

    // Line-level cleanup
    out = out
        .split("\n")
        .map((line) => line.replace(/[ \t]+$/, "").replace(/ +([,.;:])/g, "$1"))
        .filter((line) => !JUNK_LINE_PATTERNS.some((pattern) => pattern.test(line.trim())))
        .join("\n");

    return out.replace(/\n{3,}/g, "\n\n").trim();
}
