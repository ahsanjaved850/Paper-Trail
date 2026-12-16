import {getQdrant} from "../clients.js";
import {CHUNKER, EMBEDDING_DIM, EMBEDDING_MODEL, QDRANT_UPSERT_BATCH, collectionName} from "../config.js";

// Qdrant storage for paper chunks (SYSTEM_DESIGN §4.3, PRD §10.2). Replaces storeEmbedding.js.
//
// - One collection per (embedding model, dim, chunker, mode): collectionName() from config.js, e.g.
//   rag_papers__te3s_1536__section_v1__dense.
// - One named vector, `dense` (cosine). The collection's metadata records model, dim, chunker and mode,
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
 * @typedef {object} CollectionSpec
 * @property {string} name
 * @property {number} dim
 * @property {{ embeddingModel: string, embeddingDim: number, chunker: string, mode: "dense", schemaVersion: number }} metadata
 */

/**
 * What a paper collection must look like for this model, dim and chunker.
 * @param {{ model?: string, dim?: number, chunker?: string, name?: string }} [opts] - Defaults from config.js.
 * @returns {CollectionSpec}
 */
export function collectionSpec({model = EMBEDDING_MODEL, dim = EMBEDDING_DIM, chunker = CHUNKER, name} = {}) {
    return {
        name: name ?? collectionName({model, dim, chunker, mode: "dense"}),
        dim,
        metadata: {embeddingModel: model, embeddingDim: dim, chunker, mode: "dense", schemaVersion: STORE_SCHEMA_VERSION},
    };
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
        if (extra.length > 0) problems.push(`vectors: unexpected named vector(s) ${extra.join(", ")} in a dense collection`);
    }
    const sparse = params.sparse_vectors;
    if (sparse && typeof sparse === "object" && Object.keys(sparse).length > 0) {
        problems.push(`sparse_vectors: a dense collection has none, found ${Object.keys(sparse).join(", ")}`);
    }
    const metadata = info?.config?.metadata ?? {};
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
        await client.createCollection(spec.name, {
            vectors: {[DENSE_VECTOR]: {size: spec.dim, distance: DISTANCE}},
            metadata: spec.metadata,
        });
        created = true;
        info = await client.getCollection(spec.name);
    } else {
        info = await client.getCollection(spec.name);
        const problems = collectionProblems(info, spec);
        if (problems.length > 0) {
            throw new Error(
                `Qdrant collection "${spec.name}" exists with a different config; refusing to write into it:\n  - ${problems.join("\n  - ")}\n` +
                `Delete the collection, or change COLLECTION_PREFIX / EMBEDDING_MODEL / CHUNKER so a new collection is used.`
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
 * Qdrant points for prepared chunks: id = chunkId, vector {dense}, payload = ChunkPayload (no searchText).
 * @param {PreparedChunk[]} chunks
 * @param {number[][]} vectors - One per chunk, same order.
 * @returns {Array<{ id: string, vector: Record<string, number[]>, payload: ChunkPayload }>}
 * @throws {Error} On a length mismatch or a repeated chunkId (two points would overwrite each other).
 */
export function toPoints(chunks, vectors) {
    if (chunks.length !== vectors.length) {
        throw new Error(`toPoints: ${chunks.length} chunks but ${vectors.length} vectors.`);
    }
    const seen = new Set();
    return chunks.map((chunk, i) => {
        if (chunk.chunkId !== chunk.payload?.chunkId) {
            throw new Error(`toPoints: chunk ${i} has chunkId ${chunk.chunkId} but payload.chunkId ${chunk.payload?.chunkId}.`);
        }
        if (seen.has(chunk.chunkId)) throw new Error(`toPoints: chunkId ${chunk.chunkId} appears twice; points would overwrite each other.`);
        seen.add(chunk.chunkId);
        return {id: chunk.chunkId, vector: {[DENSE_VECTOR]: vectors[i]}, payload: {...chunk.payload}};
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
