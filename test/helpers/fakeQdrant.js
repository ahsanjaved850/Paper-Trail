// In-memory stand-in for the parts of the Qdrant client that qdrantStore.js and the retrievers (dense.js,
// sparse.js, hybrid.js) use. Offline and deterministic; every call is recorded in `calls` so tests can check
// order and arguments.
//
// Upserts are checked like the real server checks them (400 Bad Request otherwise): a named dense vector
// must be declared in the collection's `vectors` with that size; a sparse vector ({indices, values}) must be
// declared in `sparse_vectors`, with as many values as indices and unique indices. (Qdrant itself accepts
// unsorted indices; our encoder always sends them ascending, which qdrantStore.toPoints checks.)
//
// Queries (`query`), each checked like the server does (400 otherwise; an unknown collection is a 404):
// - dense:  `query` is a number[] on a declared dense vector (`using`), cosine score, size checked.
// - sparse: `query` is {indices, values} on a declared sparse vector; score = Σ over shared indices of
//   query value × document value, times the IDF ln(1 + (N − df + 0.5)/(df + 0.5)) when the vector has
//   `modifier: "idf"` (N = points holding that vector, df = those with the index), as Qdrant documents it.
//   Only points sharing at least one index are returned (score > 0). An empty query returns no points.
// - prefetch + fusion: each prefetch runs as its own sub-query (its own `limit` and `score_threshold`), then
//   `{rrf: {k}}` fuses them by Σ 1/(k + rank), rank from 1 (`{fusion: "rrf"}`: the server-default k, 2 here).
//   Ties keep first-seen order here (prefetch order, then rank); the real server documents no tie order, so
//   hybrid.js re-sorts ties itself (`reverseTies: true` makes the fake return tied points in reverse to test
//   that). The exact RRF score values may differ from the server's; the order of distinct scores matches.
// - `score_threshold` keeps score >= threshold; `limit` cuts (default 10).
// - Payloads come back only with `with_payload: true`, as on the server (its default is false).

/**
 * @param {{ failUpsertTimes?: number, failDeleteTimes?: number, reverseTies?: boolean }} [opts] - Make the first n
 *   upserts/deletes throw; `reverseTies` returns points with equal fused scores in reverse first-seen order.
 */
export function createFakeQdrant({failUpsertTimes = 0, failDeleteTimes = 0, reverseTies = false} = {}) {
    /** @type {Map<string, { config: any, points: Map<string, any>, payload_schema: Record<string, any> }>} */
    const collections = new Map();
    /** @type {Array<[string, ...any[]]>} */
    const calls = [];
    let upsertFailures = failUpsertTimes;
    let deleteFailures = failDeleteTimes;

    // Like the real client's ApiError: message is only the HTTP status text; Qdrant's reason is in data.status.error.
    const apiError = (status, statusText, reason) => Object.assign(new Error(statusText), {name: "ApiError", status, data: {status: {error: reason}}});
    const get = (name) => {
        const c = collections.get(name);
        if (!c) throw apiError(404, "Not Found", `Not found: Collection \`${name}\` doesn't exist!`);
        return c;
    };
    const matches = (point, filter) =>
        !filter || (filter.must ?? []).every((cond) => point.payload?.[cond.key] === cond.match?.value);
    const isSparse = (v) => v !== null && typeof v === "object" && !Array.isArray(v) && "indices" in v;
    /** Why a point cannot go into collection `c` (like Qdrant's "Wrong input" errors), or null. */
    const pointProblem = (c, point) => {
        const dense = c.config.params.vectors ?? {};
        const sparse = c.config.params.sparse_vectors ?? {};
        const unnamed = typeof dense.size === "number";
        if (Array.isArray(point.vector)) {
            if (!unnamed) return "Wrong input: Not existing vector name error: (unnamed vector)";
            return point.vector.length === dense.size ? null : `Wrong input: Vector dimension error: expected dim: ${dense.size}, got ${point.vector.length}`;
        }
        for (const [name, v] of Object.entries(point.vector ?? {})) {
            if (isSparse(v)) {
                if (!sparse[name]) return `Wrong input: Not existing vector name error: ${name}`;
                if (!Array.isArray(v.indices) || !Array.isArray(v.values) || v.indices.length !== v.values.length) return `Wrong input: sparse vector ${name}: indices and values must be the same length`;
                if (new Set(v.indices).size !== v.indices.length) return `Wrong input: sparse vector ${name}: indices must be unique`;
            } else {
                if (unnamed || !dense[name]) return `Wrong input: Not existing vector name error: ${name}`;
                if (!Array.isArray(v) || v.length !== dense[name].size) return `Wrong input: Vector dimension error: expected dim: ${dense[name].size}, got ${Array.isArray(v) ? v.length : typeof v}`;
            }
        }
        return null;
    };
    const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
    const cosine = (a, b) => dot(a, b) / (Math.sqrt(dot(a, a)) * Math.sqrt(dot(b, b)) || 1);

    return {
        collections,
        calls,
        async collectionExists(name) {
            calls.push(["collectionExists", name]);
            return {exists: collections.has(name)};
        },
        async getCollection(name) {
            calls.push(["getCollection", name]);
            const c = get(name);
            return {status: "green", points_count: c.points.size, config: c.config, payload_schema: {...c.payload_schema}};
        },
        async createCollection(name, body) {
            calls.push(["createCollection", name, body]);
            if (collections.has(name)) throw apiError(409, "Conflict", `Wrong input: Collection \`${name}\` already exists!`);
            collections.set(name, {
                config: {params: {vectors: body.vectors, sparse_vectors: body.sparse_vectors}, metadata: body.metadata},
                points: new Map(),
                payload_schema: {},
            });
            return true;
        },
        async createPayloadIndex(name, body) {
            calls.push(["createPayloadIndex", name, body]);
            get(name).payload_schema[body.field_name] = {data_type: body.field_schema};
            return {status: "completed"};
        },
        async delete(name, body) {
            calls.push(["delete", name, body]);
            if (deleteFailures > 0) {
                deleteFailures--;
                throw new Error("transient delete failure");
            }
            const c = get(name);
            for (const [id, point] of c.points) if (matches(point, body.filter)) c.points.delete(id);
            return {status: "completed"};
        },
        async upsert(name, body) {
            calls.push(["upsert", name, body]);
            if (upsertFailures > 0) {
                upsertFailures--;
                throw apiError(500, "Internal Server Error", "transient upsert failure");
            }
            const c = get(name);
            for (const p of body.points) {
                const problem = pointProblem(c, p);
                if (problem) throw apiError(400, "Bad Request", problem);
            }
            for (const p of body.points) c.points.set(p.id, structuredClone(p));
            return {status: "completed"};
        },
        async count(name, body) {
            calls.push(["count", name, body]);
            const c = get(name);
            return {count: [...c.points.values()].filter((p) => matches(p, body?.filter)).length};
        },
        async query(name, body) {
            calls.push(["query", name, body]);
            const c = get(name);
            const points = runQuery(c, body).map((p) => (body.with_payload === true ? p : {id: p.id, score: p.score}));
            return {points};
        },
    };

    /**
     * One (sub-)query: a prefetch fusion, a dense search or a sparse search. Returns scored points, best first.
     * @returns {Array<{ id: string, score: number, payload: any }>}
     */
    function runQuery(c, body) {
        let scored;
        if (body.prefetch !== undefined) {
            const prefetches = Array.isArray(body.prefetch) ? body.prefetch : [body.prefetch];
            if (prefetches.length === 0) throw apiError(400, "Bad Request", "Wrong input: empty prefetch");
            const lists = prefetches.map((p) => runQuery(c, p));
            scored = fuse(lists, body.query);
        } else {
            scored = searchVectors(c, body);
        }
        return scored
            .filter((p) => body.score_threshold === undefined || body.score_threshold === null || p.score >= body.score_threshold)
            .slice(0, body.limit ?? 10);
    }

    /** RRF over prefetch results (`{rrf: {k}}` or the legacy `{fusion: "rrf"}`). */
    function fuse(lists, query) {
        let k;
        if (query && typeof query === "object" && query.rrf && typeof query.rrf === "object") {
            k = query.rrf.k ?? 2;
            if (!Number.isInteger(k) || k < 1) throw apiError(400, "Bad Request", `Wrong input: rrf k must be a positive integer, got ${k}`);
        } else if (query && query.fusion === "rrf") {
            k = 2;
        } else {
            throw apiError(400, "Bad Request", `Wrong input: the fake supports only RRF fusion over prefetches, got ${JSON.stringify(query)}`);
        }
        /** @type {Map<string, { id: string, score: number, payload: any }>} */
        const fused = new Map();
        for (const list of lists) {
            list.forEach((p, i) => {
                const entry = fused.get(p.id) ?? {id: p.id, score: 0, payload: p.payload};
                entry.score += 1 / (k + i + 1);
                fused.set(p.id, entry);
            });
        }
        const order = [...fused.values()];
        if (reverseTies) order.reverse();
        return order.sort((a, b) => b.score - a.score);
    }

    /** A dense (cosine) or sparse (dot, optional IDF) search over every point. */
    function searchVectors(c, body) {
        const dense = c.config.params.vectors ?? {};
        const sparse = c.config.params.sparse_vectors ?? {};
        const using = body.using;
        const all = [...c.points.values()];
        if (isSparse(body.query)) {
            const conf = typeof using === "string" ? sparse[using] : undefined;
            if (!conf) throw apiError(400, "Bad Request", `Wrong input: Not existing vector name error: ${using}`);
            const {indices, values} = body.query;
            if (!Array.isArray(indices) || !Array.isArray(values) || indices.length !== values.length) {
                throw apiError(400, "Bad Request", "Wrong input: sparse query: indices and values must be the same length");
            }
            if (new Set(indices).size !== indices.length) throw apiError(400, "Bad Request", "Wrong input: sparse query: indices must be unique");
            const holders = all.filter((p) => p.vector?.[using] && isSparse(p.vector[using]));
            const df = new Map();
            for (const p of holders) for (const i of p.vector[using].indices) df.set(i, (df.get(i) ?? 0) + 1);
            const N = holders.length;
            const idf = (i) => (conf.modifier === "idf" ? Math.log(1 + (N - (df.get(i) ?? 0) + 0.5) / ((df.get(i) ?? 0) + 0.5)) : 1);
            return holders
                .map((p) => {
                    const doc = new Map(p.vector[using].indices.map((i, j) => [i, p.vector[using].values[j]]));
                    let score = 0;
                    let shared = false;
                    indices.forEach((i, j) => {
                        if (!doc.has(i)) return;
                        shared = true;
                        score += values[j] * doc.get(i) * idf(i);
                    });
                    return shared ? {id: p.id, score, payload: p.payload} : null;
                })
                .filter((p) => p !== null && p.score > 0)
                .sort((a, b) => b.score - a.score);
        }
        if (!Array.isArray(body.query)) throw apiError(400, "Bad Request", `Wrong input: unsupported query ${JSON.stringify(body.query)}`);
        const conf = typeof using === "string" ? dense[using] : undefined;
        if (!conf) throw apiError(400, "Bad Request", `Wrong input: Not existing vector name error: ${using}`);
        if (typeof conf.size === "number" && body.query.length !== conf.size) {
            throw apiError(400, "Bad Request", `Wrong input: Vector dimension error: expected dim: ${conf.size}, got ${body.query.length}`);
        }
        return all
            .filter((p) => Array.isArray(p.vector?.[using]))
            .map((p) => ({id: p.id, score: cosine(p.vector[using], body.query), payload: p.payload}))
            .sort((a, b) => b.score - a.score);
    }
}
