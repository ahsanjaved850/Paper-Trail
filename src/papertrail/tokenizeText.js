// Common English words that appear in almost every chunk.
// They add noise to BM25 scores without helping tell chunks apart.
const STOP_WORDS = new Set([
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "his", "i", "in",
    "is", "it", "its", "of", "on", "or", "she", "that", "the", "their",
    "them", "they", "this", "to", "was", "were", "which", "who", "will",
    "with", "you", "your", "what", "when", "where", "how", "do", "does",
    "did", "not", "so", "if", "than", "then", "there", "these", "those",
    "about", "into", "also", "after", "over", "him", "we", "our",
]);

const VOWEL = /[aeiouy]/;

/** Consonant-vowel-consonant ending, last consonant not w/x/y: "mak", "fir", "cod" (short stems that lost an "e"). */
function endsCVC(stem) {
    return /[^aeiouy][aeiouy][^aeiouwxy]$/.test(stem);
}

/**
 * Light suffix-stripping stemmer (a small subset of the Porter stemmer).
 * Maps common inflections of a word to one form so a query and a chunk match even when they
 * use different endings. The result isn't always a real word ("arrive" -> "arriv"); it only has
 * to be the same for all forms. Short words and tokens containing digits are left alone.
 *
 *   companies, company -> compani      studied, studies, study, studying -> studi
 *   founded, founding, founds -> found  arrived, arrives, arrive -> arriv
 *   movies, movie -> movi   matches -> match   running -> run   making -> make   recently -> recent
 *
 * @param {string} word - A lowercase token.
 * @returns {string} Its stem.
 */
export function stem(word) {
    if (word.length <= 3 || /\d/.test(word)) {
        return word;
    }

    let w = word;
    if (/ie[sd]$/.test(w) && w.length > 4) {
        w = w.slice(0, -2); // companies -> compani, studied -> studi (and "y" -> "i" below)
    } else if (/(sses|ches|shes|xes|zes)$/.test(w)) {
        w = w.slice(0, -2); // classes -> class, matches -> match
    } else if (/s$/.test(w) && !/(ss|us|is)$/.test(w)) {
        w = w.slice(0, -1); // games -> game, but not class / bonus / analysis
    } else if (/(ing|ed)$/.test(w) && !/eed$/.test(w)) {
        const base = w.replace(/(ing|ed)$/, "");
        if (base.length >= 3 && VOWEL.test(base)) {
            if (/([bdgmnprt])\1$/.test(base) && base.length > 3) {
                w = base.slice(0, -1); // running -> run, stopped -> stop
            } else if (base.length === 3 && endsCVC(base)) {
                w = base + "e"; // making -> make, fired -> fire
            } else {
                w = base; // founded -> found, playing -> play
            }
        }
    } else if (/ly$/.test(w) && w.length >= 6 && !/(ily|ply)$/.test(w) && (!/lly$/.test(w) || /ally$/.test(w))) {
        w = w.slice(0, -2); // recently -> recent, finally -> final; not family / supply / Kelly
    }

    // Final "y" after a consonant -> "i", so "study" meets "studies" -> "studi" (but "play" stays).
    if (w.length > 3 && /[^aeiouy]y$/.test(w)) {
        w = w.slice(0, -1) + "i";
    }
    // A final silent "e" on longer words: arrive -> arriv, so it matches "arrived" -> "arriv".
    if (w.length > 4 && w.endsWith("e")) {
        w = w.slice(0, -1);
    }
    return w;
}

/**
 * Turn text into BM25 tokens: lowercase, split on anything that isn't a letter or digit,
 * drop stop words and single-character tokens, then stem each token (see `stem`).
 * Use the same function for chunks and for queries so their tokens match.
 *
 * "Sam Altman's 2023 firing from OpenAI" -> ["sam", "altman", "2023", "fire", "openai"]
 * "Who studied at Stanford University?"   -> ["studi", "stanford", "universiti"]  (same tokens as "study", "universities")
 *
 * @param {string} text - Text to tokenize (a chunk or a query).
 * @returns {string[]} Tokens in their original order (duplicates kept).
 */
export function tokenizeText(text) {
    return text
        .toLowerCase()
        .split(/[^\p{L}\p{N}]+/u)
        .filter((token) => token.length > 1 && !STOP_WORDS.has(token))
        .map(stem)
        .filter((token) => !STOP_WORDS.has(token));
}
