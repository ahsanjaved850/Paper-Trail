import {getQdrant} from "../clients.js";
import {CHUNKER, EMBEDDING_DIM, EMBEDDING_MODEL, QDRANT_UPSERT_BATCH, SPARSE_ENCODER_VERSION, collectionName} from "../config.js";
import {sparseVectorProblems} from "../retrieval/sparseEncoder.js";

// Qdrant storage for paper chunks (SYSTEM_DESIGN §4.3, PRD §10.2). Replaces storeEmbedding.js.
//
// - One collection per (embedding model, dim, chunker, mode): collectionName() from config.js, e.g.
//   rag_papers__te3s_1536__section_v1__dense.
// - Two modes (Step 2, PRD D10):
//   - dense: one named vector, `dense` (cosine), and no sparse vector;
//   - hybrid (HYBRID_COLLECTION): the same `dense` vector plus a named sparse vector, `sparse`, with
//     `modifier: "idf"` (client-side BM25-TF values from retrieval/sparseEncoder.js; Qdrant applies the IDF).
//   The collection's metadata records model, dim, chunker and mode (hybrid also the sparse encoder version),
//   and ensureCollection() checks the vector config AND the metadata every time it reuses a collection:
//   a mismatch is refused with a message naming it, never silently written into.
// - Payload indexes on `paperId` (keyword) and `year` (integer).
// - Point id = chunkId (a content hash, UUID-formatted), payload = the ChunkPayload (no searchText).
// - Writes are per paper: delete every point of that paper, then upsert its points in batches of at most
//   QDRANT_UPSERT_BATCH, each batch retried once. Re-indexing therefore leaves exactly the current chunks.
//
// Every function takes an optional `client` (tests pass a mock); the default is the shared lazy client,
// so importing this module needs no keys.

/** @typedef {import("../types.js").ChunkPayload} ChunkPayload */
/** @typedef {import("../types.js").PreparedChunk} PreparedChunk */
/** @typedef {import("../types.js").SparseVector} SparseVector */

/**
 * The part of the Qdrant client this module uses (lets tests pass a mock).
 * @typedef {object} QdrantLike
 * @property {(name: string) => Promise<{ exists: boolean }>} collectionExists
 * @property {(name: string) => Promise<any>} getCollection
 * @property {(name: string, body: any) => Promise<any>} createCollection
 * @property {(name: string, body: any) => Promise<any>} createPayloadIndex
 * @property {(name: string, body: any) => Promise<any>} delete
 * @property {(name: string, body: any) => Promise<any>} upsert
 * @property {(name: string, body: any) => Promise<{ count: number }>} count
 * @property {(name: string, body: any) => Promise<{ points: any[] }>} query
 */

/** Name of the dense named vector in every paper collection. */
export const DENSE_VECTOR = "dense";
/** Name of the sparse named vector in a hybrid collection. */
export const SPARSE_VECTOR = "sparse";
/** Qdrant applies the IDF to the sparse vector at query time (the documents carry BM25-TF values only). */
export const SPARSE_MODIFIER = "idf";
/** Qdrant's distance name for cosine similarity. */
export const DISTANCE = "Cosine";
/** Bumped if the point layout (vector names, payload fields) ever changes incompatibly. */
export const STORE_SCHEMA_VERSION = 1;
/** Payload indexes every paper collection gets (SYSTEM_DESIGN §4.3). */
export const PAYLOAD_INDEXES = Object.freeze([
    {field: "paperId", schema: "keyword"},
    {field: "year", schema: "integer"},
]);

/**
 * The metadata recorded on a collection and checked on every reuse. `sparseEncoder` is set on hybrid
 * collections only (a dense collection's metadata is unchanged since Step 1).
 * @typedef {{ embeddingModel: string, embeddingDim: number, chunker: string, mode: "dense" | "hybrid", schemaVersion: number, sparseEncoder?: string }} CollectionMetadata
 */

/**
 * @typedef {object} CollectionSpec
 * @property {string} name
 * @property {number} dim
 * @property {CollectionMetadata} metadata
 */

/**
 * What a paper collection must look like for this model, dim, chunker and mode.
 * @param {{ model?: string, dim?: number, chunker?: string, name?: string, mode?: "dense" | "hybrid", sparseEncoder?: string }} [opts] -
 *   Defaults from config.js; mode "dense". `sparseEncoder` (hybrid only) defaults to SPARSE_ENCODER_VERSION.
 * @returns {CollectionSpec}
 */
export function collectionSpec({model = EMBEDDING_MODEL, dim = EMBEDDING_DIM, chunker = CHUNKER, name, mode = "dense", sparseEncoder = SPARSE_ENCODER_VERSION} = {}) {
    if (mode !== "dense" && mode !== "hybrid") throw new Error(`collectionSpec: mode must be "dense" or "hybrid", got ${JSON.stringify(mode)}.`);
    /** @type {CollectionMetadata} */
    const metadata = {embeddingModel: model, embeddingDim: dim, chunker, mode, schemaVersion: STORE_SCHEMA_VERSION};
    if (mode === "hybrid") metadata.sparseEncoder = sparseEncoder;
    return {name: name ?? collectionName({model, dim, chunker, mode}), dim, metadata};
}

/**
 * @param {CollectionSpec} spec
 * @returns {boolean} True for a collection with dense + sparse vectors.
 */
export function isHybrid(spec) {
    return spec?.metadata?.mode === "hybrid";
}

/**
 * Why an existing collection does not match the spec: one message per problem, empty when it matches.
 * Pure (reads only the getCollection() result), so it is unit-tested without Qdrant.
 *
 * @param {any} info - getCollection() result.
 * @param {CollectionSpec} spec
 * @returns {string[]}
 */
export function collectionProblems(info, spec) {
    const problems = [];
    const params = info?.config?.params ?? {};
    const vectors = params.vectors;
    const dense = vectors && typeof vectors === "object" ? vectors[DENSE_VECTOR] : undefined;
    if (!vectors || typeof vectors !== "object" || "size" in vectors) {
        problems.push(`vectors: expected one named vector "${DENSE_VECTOR}", found an unnamed vector config`);
    } else if (!dense) {
        problems.push(`vectors: no named vector "${DENSE_VECTOR}" (found: ${Object.keys(vectors).join(", ") || "none"})`);
    } else {
        if (dense.size !== spec.dim) problems.push(`vectors.${DENSE_VECTOR}.size: expected ${spec.dim}, found ${dense.size}`);
        if (dense.distance !== DISTANCE) problems.push(`vectors.${DENSE_VECTOR}.distance: expected ${DISTANCE}, found ${dense.distance}`);
        const extra = Object.keys(vectors).filter((k) => k !== DENSE_VECTOR);
        if (extra.length > 0) problems.push(`vectors: unexpected named vector(s) ${extra.join(", ")} in a ${isHybrid(spec) ? "hybrid" : "dense"} collection`);
    }
    const sparse = params.sparse_vectors && typeof params.sparse_vectors === "object" ? params.sparse_vectors : {};
    const sparseNames = Object.keys(sparse);
    if (!isHybrid(spec)) {
        if (sparseNames.length > 0) problems.push(`sparse_vectors: a dense collection has none, found ${sparseNames.join(", ")}`);
    } else if (!sparse[SPARSE_VECTOR]) {
        problems.push(`sparse_vectors: no sparse vector "${SPARSE_VECTOR}" (found: ${sparseNames.join(", ") || "none"})`);
    } else {
        const modifier = sparse[SPARSE_VECTOR].modifier ?? "none";
        if (modifier !== SPARSE_MODIFIER) problems.push(`sparse_vectors.${SPARSE_VECTOR}.modifier: expected ${SPARSE_MODIFIER}, found ${modifier}`);
        const extra = sparseNames.filter((k) => k !== SPARSE_VECTOR);
        if (extra.length > 0) problems.push(`sparse_vectors: unexpected sparse vector(s) ${extra.join(", ")} in a hybrid collection`);
    }
    const metadata = info?.config?.metadata ?? {};
    if (!isHybrid(spec) && metadata.sparseEncoder !== undefined) {
        problems.push(`metadata.sparseEncoder: a dense collection has none, found ${JSON.stringify(metadata.sparseEncoder)}`);
    }
    for (const [key, expected] of Object.entries(spec.metadata)) {
        if (metadata[key] !== expected) {
            problems.push(`metadata.${key}: expected ${JSON.stringify(expected)}, found ${metadata[key] === undefined ? "nothing" : JSON.stringify(metadata[key])}`);
        }
    }
    return problems;
}

/**
 * Create the collection if it doesn't exist; otherwise check that it matches the spec and refuse a mismatch.
 * Missing payload indexes are created in both cases (creating an index is idempotent).
 *
 * @param {{ spec?: CollectionSpec, client?: QdrantLike }} [opts]
 * @returns {Promise<{ name: string, created: boolean, pointsCount: number }>}
 * @throws {Error} Naming every mismatch, when an existing collection has another config.
 */
export async function ensureCollection({spec = collectionSpec(), client = getQdrant()} = {}) {
    const {exists} = await client.collectionExists(spec.name);
    let created = false;
    let info;
    if (!exists) {
        /** @type {Record<string, any>} */
        const body = {vectors: {[DENSE_VECTOR]: {size: spec.dim, distance: DISTANCE}}};
        if (isHybrid(spec)) body.sparse_vectors = {[SPARSE_VECTOR]: {modifier: SPARSE_MODIFIER}};
        body.metadata = spec.metadata;
        await client.createCollection(spec.name, body);
        created = true;
        info = await client.getCollection(spec.name);
    } else {
        info = await client.getCollection(spec.name);
        const problems = collectionProblems(info, spec);
        if (problems.length > 0) {
            throw new Error(
                `Qdrant collection "${spec.name}" exists with a different config; refusing to write into it:\n  - ${problems.join("\n  - ")}\n` +
                `Delete the collection, or change COLLECTION_PREFIX / EMBEDDING_MODEL / CHUNKER so a new collection is used` +
                (isHybrid(spec) ? ` (a SPARSE_ENCODER_VERSION change needs a new or emptied hybrid collection).` : `.`)
            );
        }
    }
    const indexed = info?.payload_schema ?? {};
    for (const {field, schema} of PAYLOAD_INDEXES) {
        if (!indexed[field]) {
            await client.createPayloadIndex(spec.name, {field_name: field, field_schema: schema, wait: true});
        }
    }
    return {name: spec.name, created, pointsCount: info?.points_count ?? 0};
}

/**
 * Qdrant points for prepared chunks: id = chunkId, vector {dense} (plus {sparse} for a hybrid collection),
 * payload = ChunkPayload (no searchText).
 * @param {PreparedChunk[]} chunks
 * @param {number[][]} vectors - Dense vectors, one per chunk, same order.
 * @param {SparseVector[]} [sparseVectors] - Hybrid collections only: one per chunk, same order (encodeDocuments().vectors).
 * @returns {Array<{ id: string, vector: Record<string, number[] | SparseVector>, payload: ChunkPayload }>}
 * @throws {Error} On a length mismatch, a repeated chunkId (two points would overwrite each other) or an
 *   invalid sparse vector (indices not unique and ascending, values not > 0).
 */
export function toPoints(chunks, vectors, sparseVectors) {
    if (chunks.length !== vectors.length) {
        throw new Error(`toPoints: ${chunks.length} chunks but ${vectors.length} vectors.`);
    }
    if (sparseVectors !== undefined && sparseVectors.length !== chunks.length) {
        throw new Error(`toPoints: ${chunks.length} chunks but ${sparseVectors.length} sparse vectors.`);
    }
    const seen = new Set();
    return chunks.map((chunk, i) => {
        if (chunk.chunkId !== chunk.payload?.chunkId) {
            throw new Error(`toPoints: chunk ${i} has chunkId ${chunk.chunkId} but payload.chunkId ${chunk.payload?.chunkId}.`);
        }
        if (seen.has(chunk.chunkId)) throw new Error(`toPoints: chunkId ${chunk.chunkId} appears twice; points would overwrite each other.`);
        seen.add(chunk.chunkId);
        /** @type {Record<string, number[] | SparseVector>} */
        const vector = {[DENSE_VECTOR]: vectors[i]};
        if (sparseVectors !== undefined) {
            const problems = sparseVectorProblems(sparseVectors[i]);
            if (problems.length > 0) throw new Error(`toPoints: chunk ${chunk.chunkId} has an invalid sparse vector: ${problems.slice(0, 3).join("; ")}.`);
            vector[SPARSE_VECTOR] = {indices: [...sparseVectors[i].indices], values: [...sparseVectors[i].values]};
        }
        return {id: chunk.chunkId, vector, payload: {...chunk.payload}};
    });
}

/**
 * @param {string} paperId
 * @returns {object} Qdrant filter matching every point of one paper.
 */
export function paperFilter(paperId) {
    return {must: [{key: "paperId", match: {value: paperId}}]};
}

/**
 * Message for an error from the Qdrant client. Its ApiError's `message` is only the HTTP status text
 * ("Bad Request"); Qdrant's own reason is in `data.status.error`, so add it. Other errors pass unchanged.
 * @param {unknown} err
 * @returns {string}
 */
export function describeError(err) {
    const e = /** @type {any} */ (err);
    const message = e instanceof Error ? e.message : String(e);
    const detail = e?.data?.status?.error;
    return typeof detail === "string" && detail !== "" && !message.includes(detail) ? `${message}: ${detail}` : message;
}

/**
 * Run `fn`, and once more if it throws (PRD §10.2: Qdrant batches are retried once).
 * @template T
 * @param {() => Promise<T>} fn
 * @returns {Promise<T>}
 */
async function retryOnce(fn) {
    try {
        return await fn();
    } catch {
        return fn();
    }
}

/**
 * Replace one paper's points: delete every point with this paperId, then upsert the new points in batches
 * of at most `batchSize` (each retried once). Waits for each write, so a count right after is exact.
 *
 * @param {{ paperId: string, points: ReturnType<typeof toPoints>, name?: string, client?: QdrantLike, batchSize?: number }} opts
 * @returns {Promise<{ upserted: number, batches: number }>}
 */
export async function replacePaperPoints({paperId, points, name = collectionSpec().name, client = getQdrant(), batchSize = QDRANT_UPSERT_BATCH}) {
    if (!Number.isInteger(batchSize) || batchSize < 1) throw new Error(`replacePaperPoints: batchSize must be a positive integer, got ${batchSize}.`);
    const foreign = points.find((p) => p.payload?.paperId !== paperId);
    if (foreign) throw new Error(`replacePaperPoints: point ${foreign.id} belongs to ${foreign.payload?.paperId}, not ${paperId}.`);

    await retryOnce(() => client.delete(name, {filter: paperFilter(paperId), wait: true}));
    let batches = 0;
    for (let start = 0; start < points.length; start += batchSize) {
        const batch = points.slice(start, start + batchSize);
        await retryOnce(() => client.upsert(name, {points: batch, wait: true}));
        batches++;
    }
    return {upserted: points.length, batches};
}

/**
 * Exact number of points, overall or for one paper.
 * @param {{ name?: string, paperId?: string, client?: QdrantLike }} [opts]
 * @returns {Promise<number>}
 */
export async function countPoints({name = collectionSpec().name, paperId, client = getQdrant()} = {}) {
    const body = paperId ? {filter: paperFilter(paperId), exact: true} : {exact: true};
    const {count} = await client.count(name, body);
    return count;
}
