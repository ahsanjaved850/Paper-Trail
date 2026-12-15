import {fileURLToPath} from "node:url";

// Paths are resolved from this file's location, not from process.cwd(),
// so the scripts work no matter which folder you run them from.

/** Absolute path of the project root (the folder holding package.json and .env). */
export const PROJECT_ROOT = fileURLToPath(new URL("../../", import.meta.url));

const DOCS_DIR = new URL("../docs/", import.meta.url);

/**
 * Documents to index and search.
 * - `id`: project-relative path with forward slashes, e.g. "src/docs/altman.txt". It is the same on
 *   every machine, so it is what we store as `filePath` in Qdrant and BM25 payloads, hash into point ids,
 *   and show in citations.
 * - `path`: absolute path on this machine, used only to read the file.
 * - `title`: who or what the document is about. It is put in front of every chunk before embedding and
 *   BM25 ("Jason Statham — Personal life: ...") so chunks like "He holds a black belt in karate." still
 *   name their subject.
 *
 * @type {ReadonlyArray<{ id: string, path: string, title: string }>}
 */
export const DOCUMENTS = [
    { name: "jason.txt", title: "Jason Statham" },
    { name: "jordan.txt", title: "Michael Jordan" },
    { name: "musk.txt", title: "Elon Musk" },
    { name: "altman.txt", title: "Sam Altman" },
].map(({ name, title }) => ({
    id: `src/docs/${name}`,
    path: fileURLToPath(new URL(name, DOCS_DIR)),
    title,
}));

// Qdrant
export const COLLECTION_NAME = "papertrail";

// OpenAI models
export const EMBEDDING_MODEL = "text-embedding-3-small";
export const EMBEDDING_DIM = 1536; // must match the Qdrant collection's vector size
// Inputs per embeddings request. The API allows at most 2048 inputs and 300,000 tokens per request.
export const EMBEDDING_BATCH_SIZE = 100;
export const CHAT_MODEL = "gpt-6-luna";

// Chunking (see chunkingDoc.js). Lengths are in characters of cleaned chunk text, without the title prefix.
export const HEADING_MAX_CHARS = 80; // a short line with no sentence-ending punctuation, at most this long, can be a section heading
export const CAPTION_MAX_CHARS = 220; // image captions can be longer than headings; longer lines are always kept as text
export const MAX_HEADER_LINES = 5; // more short lines than this in a row is a list or table, not headings
export const MIN_CHUNK_CHARS = 150; // smaller chunks are merged with a neighbour from the same section
export const MAX_CHUNK_CHARS = 1500; // larger chunks are split at line or sentence boundaries

// Retrieval
// Each retriever returns a generous candidate pool; RRF then keeps the FINAL_TOP_K best.
// A chunk that only one retriever ranks highly can still make the final list this way.
export const DENSE_TOP_K = 20; // results from Qdrant vector search
// Minimum cosine similarity for a dense result. With text-embedding-3-small, relevant passages often score
// only around 0.3-0.6, so a threshold of 0.5 could silently drop every result. 0.25 only removes clearly
// unrelated chunks. This is a conservative guess, not a measured value: log the scores Qdrant returns for
// real questions (relevant and off-topic) and tune it from those.
export const DENSE_SCORE_THRESHOLD = 0.25;
export const BM25_TOP_K = 20; // results from BM25 keyword search
// Minimum BM25 score for a keyword result. Without it BM25 returns any chunk that shares a single word with
// the query, so "What is the capital of France?" got 10 "results" (via "Hydrazine Capital" and one mention of
// France). Measured on the current docs with `npm run eval:bm25` and 12 off-topic questions:
//   - the correct chunk for each eval question scores 7.2 or more;
//   - off-topic questions mostly top out at 4.5-5.7 (France: 5.3), a few go higher ("Who won the 2018 FIFA
//     World Cup?": 6.8, because "won" and "2018" really are in the docs).
// 5.5 empties the France question and leaves 3 of 12 off-topic questions with any result, without losing an
// eval hit. The gap is narrow and BM25 scores have no fixed scale (they change with the corpus and the query
// length), so re-measure when the documents change. Dense retrieval and the LLM's "I don't know" rule still
// handle what slips through. Set it to 0 to keep every chunk that matches a query word.
export const BM25_MIN_SCORE = 5.5;
export const FINAL_TOP_K = 5; // chunks kept after RRF and sent to the LLM
