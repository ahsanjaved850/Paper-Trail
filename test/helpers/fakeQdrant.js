// In-memory stand-in for the parts of the Qdrant client that qdrantStore.js and dense.js use.
// Offline and deterministic; every call is recorded in `calls` so tests can check order and arguments.

/**
 * @param {{ failUpsertTimes?: number, failDeleteTimes?: number }} [opts] - Make the first n upserts/deletes throw.
 */
export function createFakeQdrant({failUpsertTimes = 0, failDeleteTimes = 0} = {}) {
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
            const points = [...c.points.values()]
                .map((p) => ({id: p.id, score: cosine(p.vector[body.using], body.query), payload: p.payload}))
                .filter((p) => body.score_threshold === undefined || p.score >= body.score_threshold)
                .sort((a, b) => b.score - a.score)
                .slice(0, body.limit);
            return {points};
        },
    };
}
