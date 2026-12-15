# PaperTrail

*Ask anything about your documents. Every answer is cited to the page.*

> **Work in progress.** This is the baseline: a hybrid RAG pipeline over a few sample text files. The plan, which covers 20 RAG research papers, page-level citations, local Ollama models and a measured evaluation, is in [docs/PRD.md](docs/PRD.md).

PaperTrail is a Retrieval-Augmented Generation (RAG) project in Node.js.

The current version answers a question about a few text files in `src/docs/` by:

1. finding relevant paragraphs two ways: **dense** search (OpenAI embeddings stored in Qdrant) and **BM25** keyword search,
2. merging the two result lists with **Reciprocal Rank Fusion (RRF)**,
3. sending the top paragraphs to an OpenAI model (Responses API), which answers and cites its sources.

## Setup

You need Node.js, an OpenAI API key and a Qdrant cluster (Qdrant Cloud's free tier is enough).

```bash
npm install
cp .env.example .env
```

Then fill in `.env`:

```
OPENAI_API_KEY=...
QDRANT_URL=...
QDRANT_API_KEY=...
```

`.env` is always read from the project root. If a variable is missing or blank, the scripts stop with one error that names every missing variable.

## Usage

Document paths and `.env` are resolved from the source files, not the current folder, so these work from any folder inside the project (and `node /path/to/src/papertrail/query.js` works from anywhere):

```bash
npm run index      # clean and chunk the docs, embed them, store them in Qdrant
npm run query      # ask the example question in src/papertrail/query.js
npm run eval:bm25  # local BM25 retrieval check: no API keys, no network
```

You only need to re-run `npm run index` when the documents or the chunk preparation (cleaning, chunking, titles) change. To ask something else, edit the `query` string in `src/papertrail/query.js`.

## Pipeline

All code lives in `src/papertrail/`.

**Indexing** (`index.js`)

- `config.js`: list of documents (with a `title` each) to index, plus models, collection name, chunking and retrieval settings
- `env.js`: load `.env` from the project root and check the required variables
- `clients.js`: the shared OpenAI and Qdrant clients
- `loadDocument.js`: read a file
- `prepareChunks.js`: the one place a document becomes chunks (used by indexing **and** BM25): `cleanText` -> `chunkingDoc` -> title/section prefix
- `cleanText.js`: remove Wikipedia clutter
- `chunkingDoc.js`: split into chunks and tag each with its section heading
- `createEmbeddings.js`: turn chunks into vectors with OpenAI
- `storeEmbedding.js`: create the Qdrant collection if needed and upsert the vectors

**Querying** (`query.js`)

- `createEmbeddings.js` + `retrieveChunks.js`: dense search in Qdrant (top 20, cosine score at least 0.25)
- `tokenizeText.js` + `retrieveBM25.js`: BM25 keyword search over the same chunks (top 20, score above `BM25_MIN_SCORE`)
- `rrf.js`: fuse both result lists with Reciprocal Rank Fusion and keep the top 5
- `buildContext.js`: format the chunks with file path, paragraph number, title and section
- `generateResponse.js`: ask the model to answer from that context only

## Chunk preparation

Indexing and BM25 both call `prepareChunks(doc, text)`, so dense and keyword search always see identical chunks (same text, same `paragraphIndex`). RRF depends on that to match results. Change chunking only there, never in one retriever.

1. **Cleaning** (`cleanText.js`): removes citation markers (`[94]`, `[a]`, `[citation needed]`), maintenance banners ("This section may be unbalanced ..."), "Main article:" / "See also:" lines, video and Wikidata leftovers, embedded-tweet boilerplate and pronunciation guides. Quote edits such as `believe[s]` are kept.
2. **Chunking** (`chunkingDoc.js`): paragraphs are split on blank lines. Heading lines ("Personal life", "2011–2015: Commercial expansion") stop being chunks of their own and become the `section` of the text below them. Image captions ("Statham in 2007") are dropped. Chunks longer than `MAX_CHUNK_CHARS` (1500) are split at line or sentence ends, and chunks shorter than `MIN_CHUNK_CHARS` (150) are merged into a neighbour from the same section. The thresholds are in `config.js`.
3. **Context prefix**: the text that is embedded and BM25-indexed starts with the document title and section, e.g. `Jason Statham — Personal life: He holds a black belt in karate.` That way chunks that never name their subject can still be found. The Qdrant payload stores the clean text plus `filePath`, `paragraphIndex`, `section` and `title`.
4. **Stemming** (`tokenizeText.js`, BM25 only): a small suffix-stripping stemmer maps "studied"/"studies"/"study" to one token, and "companies"/"company" to another. It is applied the same way to chunks and queries.

## Evaluating BM25

`npm run eval:bm25` runs about a dozen questions with a known answer document and phrase (`src/papertrail/eval/bm25Eval.js`). It reports hit@1 and hit@5, plus how many results some off-topic questions still get. It only reads the local files, so run it after changing cleaning, chunking, the tokenizer or `BM25_MIN_SCORE`. Dense retrieval isn't covered because it needs OpenAI and Qdrant.

## Re-indexing

**Vectors are stored in the Qdrant collection `papertrail`** (`COLLECTION_NAME` in `src/papertrail/config.js`). `npm run index` creates it if it doesn't exist. Re-run `npm run index` whenever cleaning, chunking or the title/section prefix changes: those change the chunks and the number of chunks per file, and point ids depend on the chunk position, so old points would otherwise stay around with outdated text and stop matching their BM25 counterparts in RRF. If the number of chunks shrinks, delete the collection first so no stale points remain.

Each chunk gets a deterministic id (based on its file path and position), so running `npm run index` again overwrites the existing points instead of duplicating them.

Documents are identified by their project-relative path (e.g. `src/docs/altman.txt`), which is stored as `filePath` and used in citations.

Older versions of this project wrote to a collection named `testData`. If you still have it, you can delete it in Qdrant: nothing reads from it anymore.

`npm run index` keeps going if one file fails, prints which files failed at the end, and exits with code 1. Re-running it is safe.
