import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {afterEach, beforeEach, describe, expect, it} from "vitest";
import {
    applyMetadata,
    backoffMs,
    buildMetadataUrl,
    countPagesWithUnpdf,
    createRateGate,
    downloadPapers,
    hasPdfMagic,
    isRetryableStatus,
    HostBlockedError,
    parseArxivAtom,
    parseRetryAfter,
    planDownloads,
    run,
    sha256Hex,
} from "../scripts/download-papers.js";
import {
    ARXIV_PDF_BASE_URL,
    DOWNLOAD_JITTER_MS,
    DOWNLOAD_MAX_RETRIES,
    DOWNLOAD_MIN_DELAY_MS,
    DOWNLOAD_USER_AGENT,
    MANIFEST_PATH,
} from "../src/papertrail/config.js";
import {
    findPaper,
    loadManifest,
    loadPapers,
    parseManifest,
    paperId,
    pdfPathFor,
    serializeManifest,
    writeManifest,
} from "../src/papertrail/ingest/manifest.js";

// All offline: the download tests use a fake fetch, a fake clock and a fake page counter.

/** A minimal valid paper record. */
function paper(overrides = {}) {
    const id = overrides.id ?? "2005.11401";
    const version = overrides.version ?? "v4";
    return {
        id,
        version,
        shortName: "RAG",
        title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        firstAuthor: "Patrick Lewis",
        year: 2020,
        license: "arXiv non-exclusive",
        absUrl: `https://arxiv.org/abs/${id}`,
        pdfUrl: `${ARXIV_PDF_BASE_URL}${id}${version}`,
        sha256: null,
        pages: 19,
        ...overrides,
    };
}

const clone = (x) => JSON.parse(JSON.stringify(x));

// ---------------------------------------------------------------------------------------------------------
// The committed manifest
// ---------------------------------------------------------------------------------------------------------

describe("data/papers.manifest.json", () => {
    const manifest = loadManifest();
    const corpus = loadPapers({manifest});
    const reserves = manifest.papers.filter((p) => p.reserve);

    it("validates and lists the 20 PRD §7.2 papers plus 3 reserves", () => {
        expect(corpus).toHaveLength(20);
        expect(reserves.map(paperId)).toEqual(["2004.12832v2", "2309.07597v5", "2403.14403v2"]);
        expect(loadPapers({manifest, includeReserves: true})).toHaveLength(23);
    });

    it("pins exactly the PRD §7.2 versions, in table order", () => {
        expect(corpus.map(paperId)).toEqual([
            "2005.11401v4", "2002.08909v1", "2004.04906v3", "2007.01282v2", "2107.05720v1",
            "2112.01488v3", "2112.04426v3", "2112.09118v4", "2208.03299v3", "2212.10496v1",
            "2305.06983v2", "2307.03172v3", "2309.15217v2", "2310.11511v1", "2311.09476v2",
            "2312.10997v5", "2401.15884v3", "2401.18059v1", "2402.03216v5", "2404.16130v2",
        ]);
    });

    it("matches PRD §7.2 row by row: pages, licence, year, first author", () => {
        expect(corpus.map((p) => [p.shortName, p.pages, p.license, p.year, p.firstAuthor])).toEqual([
            ["RAG", 19, "arXiv non-exclusive", 2020, "Patrick Lewis"],
            ["REALM", 12, "arXiv non-exclusive", 2020, "Kelvin Guu"],
            ["DPR", 13, "arXiv non-exclusive", 2020, "Vladimir Karpukhin"],
            ["FiD", 6, "arXiv non-exclusive", 2020, "Gautier Izacard"],
            ["SPLADE", 5, "CC BY-NC-SA 4.0", 2021, "Thibault Formal"],
            ["ColBERTv2", 20, "CC BY 4.0", 2021, "Keshav Santhanam"],
            ["RETRO", 43, "CC BY 4.0", 2021, "Sebastian Borgeaud"],
            ["Contriever", 21, "CC BY 4.0", 2021, "Gautier Izacard"],
            ["Atlas", 33, "arXiv non-exclusive", 2022, "Gautier Izacard"],
            ["HyDE", 11, "arXiv non-exclusive", 2022, "Luyu Gao"],
            ["FLARE", 24, "arXiv non-exclusive", 2023, "Zhengbao Jiang"],
            ["Lost in the Middle", 18, "arXiv non-exclusive", 2023, "Nelson F. Liu"],
            ["RAGAS", 8, "CC BY 4.0", 2023, "Shahul Es"],
            ["Self-RAG", 30, "CC BY 4.0", 2023, "Akari Asai"],
            ["ARES", 17, "CC BY 4.0", 2023, "Jon Saad-Falcon"],
            ["RAG Survey", 21, "arXiv non-exclusive", 2023, "Yunfan Gao"],
            ["CRAG", 16, "arXiv non-exclusive", 2024, "Shi-Qi Yan"],
            ["RAPTOR", 23, "CC BY 4.0", 2024, "Parth Sarthi"],
            ["M3-Embedding", 18, "CC BY 4.0", 2024, "Jianlv Chen"],
            ["GraphRAG", 26, "CC BY 4.0", 2024, "Darren Edge"],
        ]);
        // Year is the year of first submission, which a new-style arXiv id encodes as its first two digits.
        for (const p of manifest.papers) expect(p.year).toBe(2000 + Number(p.id.slice(0, 2)));
    });

    it("matches the PRD page total (384) and licence tally (9 CC BY, 1 CC BY-NC-SA, 10 arXiv)", () => {
        expect(corpus.reduce((sum, p) => sum + p.pages, 0)).toBe(384);
        const tally = (license) => corpus.filter((p) => p.license === license).length;
        expect(tally("CC BY 4.0")).toBe(9);
        expect(tally("CC BY-NC-SA 4.0")).toBe(1);
        expect(tally("arXiv non-exclusive")).toBe(10);
        expect(reserves.find((p) => p.shortName === "Adaptive-RAG").license).toBe("CC0 1.0");
    });

    it("downloads only from export.arxiv.org, pinned", () => {
        for (const p of manifest.papers) {
            expect(p.pdfUrl).toBe(`https://export.arxiv.org/pdf/${p.id}${p.version}`);
        }
    });

    it("is stored in canonical form (serialize round-trips byte for byte)", () => {
        expect(serializeManifest(manifest)).toBe(fs.readFileSync(MANIFEST_PATH, "utf8"));
    });

    it("serialises fields in schema order whatever the input order", () => {
        const shuffled = {papers: [Object.fromEntries(Object.entries(paper()).reverse())], manifestVersion: 1};
        const out = JSON.parse(serializeManifest(/** @type {any} */ (shuffled)));
        expect(Object.keys(out)).toEqual(["manifestVersion", "papers"]);
        expect(Object.keys(out.papers[0])).toEqual(Object.keys(paper()));
    });
});

// ---------------------------------------------------------------------------------------------------------
// Loader validation
// ---------------------------------------------------------------------------------------------------------

describe("parseManifest", () => {
    const valid = {manifestVersion: 1, papers: [paper()]};

    it("accepts a valid manifest and a filled sha256", () => {
        expect(parseManifest(valid).papers[0].shortName).toBe("RAG");
        expect(() => parseManifest({manifestVersion: 1, papers: [paper({sha256: "a".repeat(64)})]})).not.toThrow();
    });

    it("rejects an unpinned or malformed id", () => {
        expect(() => parseManifest({manifestVersion: 1, papers: [paper({version: "4"})]})).toThrow(/version: must be a pinned version/);
        expect(() => parseManifest({manifestVersion: 1, papers: [paper({id: "2005.11401v4"})]})).toThrow(/id: must be an arXiv id/);
    });

    it("rejects URLs that disagree with the id and version", () => {
        const bad = paper({pdfUrl: "https://arxiv.org/pdf/2005.11401"});
        expect(() => parseManifest({manifestVersion: 1, papers: [bad]}))
            .toThrow(/papers\[0\] \(RAG\)\.pdfUrl: must be https:\/\/export\.arxiv\.org\/pdf\/2005\.11401v4/);
        const badAbs = paper({absUrl: "https://arxiv.org/abs/2005.11401v4"});
        expect(() => parseManifest({manifestVersion: 1, papers: [badAbs]})).toThrow(/absUrl: must be https:\/\/arxiv\.org\/abs\/2005\.11401 /);
    });

    it("rejects unknown keys (typos), a bad sha256 and null pages outside reserves", () => {
        expect(() => parseManifest({manifestVersion: 1, papers: [{...paper(), titel: "x"}]})).toThrow(/Unrecognized key/);
        expect(() => parseManifest({manifestVersion: 1, papers: [paper({sha256: "ABC"})]})).toThrow(/sha256: must be 64 lowercase hex/);
        expect(() => parseManifest({manifestVersion: 1, papers: [paper({pages: null})]})).toThrow(/pages: may be null only for reserve/);
        expect(() => parseManifest({manifestVersion: 1, papers: [paper({pages: null, reserve: true})]})).not.toThrow();
    });

    it("rejects duplicate ids and short names (case-insensitive)", () => {
        const dupId = {manifestVersion: 1, papers: [paper(), paper({shortName: "Other"})]};
        expect(() => parseManifest(dupId)).toThrow(/papers\[1\] \(Other\)\.id: duplicate of papers\[0\]/);
        const dupName = {manifestVersion: 1, papers: [paper(), paper({id: "2002.08909", version: "v1", shortName: "rag"})]};
        expect(() => parseManifest(dupName)).toThrow(/shortName: duplicate of papers\[0\]/);
    });

    it("reports every problem in one error, and a wrong manifestVersion", () => {
        let message = "";
        try {
            parseManifest({manifestVersion: 2, papers: [paper({year: 1800, title: " padded "})]}, "x.json");
        } catch (err) {
            message = err.message;
        }
        expect(message).toMatch(/^Invalid paper manifest x\.json:/);
        expect(message).toMatch(/manifestVersion/);
        expect(message).toMatch(/papers\[0\] \(RAG\)\.year/);
        expect(message).toMatch(/papers\[0\] \(RAG\)\.title: must be non-empty with no leading or trailing whitespace/);
    });

    it("gives clear errors for a missing file and invalid JSON", () => {
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pt-manifest-"));
        try {
            expect(() => loadManifest(path.join(dir, "nope.json"))).toThrow(/Cannot read paper manifest/);
            fs.writeFileSync(path.join(dir, "bad.json"), "{ not json");
            expect(() => loadManifest(path.join(dir, "bad.json"))).toThrow(/is not valid JSON/);
        } finally {
            fs.rmSync(dir, {recursive: true, force: true});
        }
    });
});

describe("manifest helpers", () => {
    const manifest = parseManifest({
        manifestVersion: 1,
        papers: [paper(), paper({id: "2310.11511", version: "v1", shortName: "Self-RAG", pages: 30, reserve: true})],
    });

    it("builds paper ids and PDF paths", () => {
        expect(paperId(manifest.papers[0])).toBe("2005.11401v4");
        expect(pdfPathFor(manifest.papers[0], "/tmp/pdfs")).toBe(path.join("/tmp/pdfs", "2005.11401v4.pdf"));
    });

    it("finds papers by PaperId, arXiv id or short name", () => {
        expect(findPaper(manifest, "2005.11401v4")?.shortName).toBe("RAG");
        expect(findPaper(manifest, "2310.11511")?.shortName).toBe("Self-RAG");
        expect(findPaper(manifest, "self-rag")?.id).toBe("2310.11511");
        expect(findPaper(manifest, "nope")).toBeUndefined();
    });

    it("excludes reserves unless asked", () => {
        expect(loadPapers({manifest}).map((p) => p.shortName)).toEqual(["RAG"]);
        expect(loadPapers({manifest, includeReserves: true})).toHaveLength(2);
    });

    it("writes atomically and refuses to write an invalid manifest", () => {
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pt-manifest-"));
        const file = path.join(dir, "m.json");
        try {
            writeManifest(manifest, file);
            expect(loadManifest(file)).toEqual(manifest);
            expect(fs.readdirSync(dir)).toEqual(["m.json"]); // no temp file left behind
            const broken = clone(manifest);
            broken.papers[0].sha256 = "nope";
            expect(() => writeManifest(broken, file)).toThrow(/sha256/);
            expect(loadManifest(file)).toEqual(manifest); // old file untouched
        } finally {
            fs.rmSync(dir, {recursive: true, force: true});
        }
    });
});

// ---------------------------------------------------------------------------------------------------------
// Download script: pure helpers
// ---------------------------------------------------------------------------------------------------------

describe("download helpers", () => {
    it("checks the %PDF- magic", () => {
        expect(hasPdfMagic(new TextEncoder().encode("%PDF-1.5\n..."))).toBe(true);
        expect(hasPdfMagic(new TextEncoder().encode("<!DOCTYPE html>"))).toBe(false);
        expect(hasPdfMagic(new TextEncoder().encode("%PD"))).toBe(false);
    });

    it("parses Retry-After as seconds or an HTTP date", () => {
        const now = Date.parse("2026-12-15T12:00:00Z");
        expect(parseRetryAfter("7", now)).toBe(7000);
        expect(parseRetryAfter("Tue, 15 Dec 2026 12:00:30 GMT", now)).toBe(30_000);
        expect(parseRetryAfter("Tue, 15 Dec 2026 11:00:00 GMT", now)).toBe(0);
        expect(parseRetryAfter("soon", now)).toBeNull();
        expect(parseRetryAfter(null, now)).toBeNull();
    });

    it("retries only 429 and 5xx, with exponential backoff", () => {
        expect([429, 500, 503, 599].every(isRetryableStatus)).toBe(true);
        expect([200, 301, 400, 403, 404].some(isRetryableStatus)).toBe(false);
        expect(backoffMs(2)).toBe(2 * backoffMs(1));
        expect(backoffMs(3)).toBe(4 * backoffMs(1));
        expect(backoffMs(1)).toBeGreaterThanOrEqual(DOWNLOAD_MIN_DELAY_MS);
    });

    it("rate gate: first request immediately, then >= min delay plus jitter apart", async () => {
        let t = 0;
        const sleeps = [];
        const gate = createRateGate({
            minDelayMs: 3500, jitterMs: 1500, now: () => t, random: () => 0.5,
            sleep: async (ms) => { sleeps.push(ms); t += ms; },
        });
        await gate.before();
        t += 5000; // a slow download: 5 s
        gate.after();
        await gate.before(); // spaced from the END of the previous request, not its start
        gate.after();
        await gate.before(10_000); // a backoff longer than the spacing wins
        expect(sleeps).toEqual([3500 + 750, 10_000]);
        expect(gate.count).toBe(3);
    });

    it("counts pages of a real (tiny) PDF with unpdf, and rejects garbage", async () => {
        const twoPages = new TextEncoder().encode(
            "%PDF-1.1\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n" +
            "2 0 obj<</Type/Pages/Kids[3 0 R 4 0 R]/Count 2>>endobj\n" +
            "3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 10 10]>>endobj\n" +
            "4 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 10 10]>>endobj\n" +
            "trailer<</Root 1 0 R>>\n%%EOF"
        );
        expect(await countPagesWithUnpdf(twoPages)).toBe(2);
        await expect(countPagesWithUnpdf(new TextEncoder().encode("%PDF-1.5 garbage"))).rejects.toThrow();
    });

    it("builds one batched metadata query for pinned ids", () => {
        const url = buildMetadataUrl([paper(), paper({id: "2310.11511", version: "v1"})]);
        expect(url).toBe("https://export.arxiv.org/api/query?id_list=2005.11401v4,2310.11511v1&max_results=2");
    });
});

// ---------------------------------------------------------------------------------------------------------
// Download script: the download loop, against a fake arXiv
// ---------------------------------------------------------------------------------------------------------

/** Fake PDF bytes; the fake page counter reads the page count from them. */
function fakePdf(pages, salt = "") {
    return new TextEncoder().encode(`%PDF-1.5\npages=${pages}\n${salt}`);
}
async function fakeCountPages(bytes) {
    const m = new TextDecoder().decode(bytes).match(/pages=(\d+)/);
    if (!m) throw new Error("bad xref");
    return Number(m[1]);
}

/**
 * A fake fetch. `routes[url]` is a list of responses served in order (the last one repeats).
 * Each response is {status, body?, headers?} or an Error to throw.
 */
function fakeFetch(routes) {
    const calls = [];
    const served = {};
    const impl = async (url, init) => {
        calls.push({url, init});
        const list = routes[url];
        if (!list) throw new Error(`unexpected request ${url}`);
        const i = Math.min(served[url] ?? 0, list.length - 1);
        served[url] = (served[url] ?? 0) + 1;
        const r = list[i];
        if (r instanceof Error) throw r;
        if (typeof r === "function") return r();
        return new Response(r.body ?? null, {status: r.status, headers: r.headers ?? {}});
    };
    return {impl, calls};
}

describe("downloadPapers", () => {
    /** @type {string} */
    let dir;
    let t;
    let sleeps;
    let logs;
    let saves;

    beforeEach(() => {
        dir = fs.mkdtempSync(path.join(os.tmpdir(), "pt-pdfs-"));
        t = 1_000_000;
        sleeps = [];
        logs = [];
        saves = 0;
    });
    afterEach(() => fs.rmSync(dir, {recursive: true, force: true}));

    const deps = (manifest, fetchImpl, extra = {}) => ({
        manifest,
        pdfDir: dir,
        fetchImpl,
        countPages: fakeCountPages,
        now: () => t,
        random: () => 0,
        sleep: async (ms) => { sleeps.push(ms); t += ms; },
        saveManifest: () => { saves += 1; },
        log: (m) => logs.push(m),
        ...extra,
    });

    const twoPapers = () => parseManifest({
        manifestVersion: 1,
        papers: [
            paper({pages: 3}),
            paper({id: "2310.11511", version: "v1", shortName: "Self-RAG", pages: 5}),
            paper({id: "2403.14403", version: "v2", shortName: "Adaptive-RAG", pages: null, reserve: true}),
        ],
    });

    it("downloads one at a time, verifies, fills sha256, and a second run makes 0 requests", async () => {
        const manifest = twoPapers();
        const [a, b] = manifest.papers;
        const bytesA = fakePdf(3, "a");
        const bytesB = fakePdf(5, "b");
        const {impl, calls} = fakeFetch({[a.pdfUrl]: [{status: 200, body: bytesA}], [b.pdfUrl]: [{status: 200, body: bytesB}]});

        const run1 = await downloadPapers(deps(manifest, impl));
        expect(run1.outcomes.map((o) => o.status)).toEqual(["downloaded", "downloaded"]); // reserve not included
        expect(run1.requests).toBe(2);
        expect(calls.map((c) => c.url)).toEqual([a.pdfUrl, b.pdfUrl]);
        expect(calls[0].init.headers["User-Agent"]).toBe(DOWNLOAD_USER_AGENT);
        expect(sleeps).toEqual([DOWNLOAD_MIN_DELAY_MS]); // spaced >= 3.5 s (jitter 0 here)
        expect(a.sha256).toBe(sha256Hex(bytesA));
        expect(b.sha256).toBe(sha256Hex(bytesB));
        expect(saves).toBe(2); // saved after each fill
        expect(fs.readFileSync(pdfPathFor(a, dir))).toEqual(Buffer.from(bytesA));
        expect(fs.readdirSync(dir).sort()).toEqual(["2005.11401v4.pdf", "2310.11511v1.pdf"]); // no .part left

        const {impl: impl2, calls: calls2} = fakeFetch({});
        const run2 = await downloadPapers(deps(manifest, impl2));
        expect(run2.outcomes.map((o) => o.status)).toEqual(["skipped", "skipped"]);
        expect(run2.requests).toBe(0);
        expect(calls2).toHaveLength(0);
    });

    it("never starts two requests at once", async () => {
        const manifest = twoPapers();
        let inFlight = 0;
        let maxInFlight = 0;
        const impl = async (url) => {
            inFlight += 1;
            maxInFlight = Math.max(maxInFlight, inFlight);
            await new Promise((r) => setTimeout(r, 5));
            inFlight -= 1;
            const p = manifest.papers.find((x) => x.pdfUrl === url);
            return new Response(fakePdf(p.pages ?? 1), {status: 200});
        };
        await downloadPapers(deps(manifest, impl, {includeReserves: true}));
        expect(maxInFlight).toBe(1);
    });

    it("uses real jitter in [0, DOWNLOAD_JITTER_MS)", async () => {
        const manifest = twoPapers();
        const [a, b] = manifest.papers;
        const {impl} = fakeFetch({[a.pdfUrl]: [{status: 200, body: fakePdf(3)}], [b.pdfUrl]: [{status: 200, body: fakePdf(5)}]});
        await downloadPapers(deps(manifest, impl, {random: () => 0.999}));
        expect(sleeps[0]).toBe(DOWNLOAD_MIN_DELAY_MS + Math.floor(0.999 * DOWNLOAD_JITTER_MS));
        expect(sleeps[0]).toBeLessThan(DOWNLOAD_MIN_DELAY_MS + DOWNLOAD_JITTER_MS);
    });

    it("retries 429 honouring Retry-After, and 503 with backoff", async () => {
        const manifest = twoPapers();
        const [a, b] = manifest.papers;
        const {impl, calls} = fakeFetch({
            [a.pdfUrl]: [{status: 429, headers: {"Retry-After": "30"}}, {status: 200, body: fakePdf(3)}],
            [b.pdfUrl]: [{status: 503}, {status: 200, body: fakePdf(5)}],
        });
        const {outcomes, requests} = await downloadPapers(deps(manifest, impl));
        expect(outcomes.map((o) => o.status)).toEqual(["downloaded", "downloaded"]);
        expect(requests).toBe(4);
        expect(calls).toHaveLength(4);
        expect(sleeps[0]).toBe(30_000); // Retry-After (longer than backoff and spacing)
        expect(sleeps[1]).toBeGreaterThanOrEqual(DOWNLOAD_MIN_DELAY_MS); // spacing before paper b
        expect(sleeps[2]).toBe(backoffMs(1)); // backoff after the 503
    });

    it("gives up after DOWNLOAD_MAX_RETRIES retries and carries on with the next paper", async () => {
        const manifest = twoPapers();
        const [a, b] = manifest.papers;
        const {impl, calls} = fakeFetch({
            [a.pdfUrl]: [{status: 500}],
            [b.pdfUrl]: [{status: 200, body: fakePdf(5)}],
        });
        const {outcomes, blocked} = await downloadPapers(deps(manifest, impl));
        expect(calls.filter((c) => c.url === a.pdfUrl)).toHaveLength(DOWNLOAD_MAX_RETRIES + 1);
        expect(sleeps.slice(0, 3)).toEqual([backoffMs(1), backoffMs(2), backoffMs(3)]); // exponential
        expect(outcomes[0]).toMatchObject({status: "failed", error: expect.stringMatching(/HTTP 500 after 4 attempts/)});
        expect(outcomes[1].status).toBe("downloaded"); // a server error is per paper, not a block
        expect(blocked).toBeNull();
        expect(a.sha256).toBeNull();
    });

    it("retries network errors, but not 404", async () => {
        const manifest = twoPapers();
        const [a, b] = manifest.papers;
        const {impl, calls} = fakeFetch({
            [a.pdfUrl]: [new TypeError("fetch failed"), {status: 200, body: fakePdf(3)}],
            [b.pdfUrl]: [{status: 404}],
        });
        const {outcomes} = await downloadPapers(deps(manifest, impl));
        expect(outcomes[0].status).toBe("downloaded");
        expect(outcomes[1]).toMatchObject({status: "failed", error: expect.stringMatching(/HTTP 404 .*not retried/)});
        expect(calls.filter((c) => c.url === b.pdfUrl)).toHaveLength(1);
    });

    it.each([
        ["a Retry-After beyond the cap", [{status: 429, headers: {"Retry-After": "3600"}}], /asked to wait 3600 s/, 1],
        ["a 403", [{status: 403}], /HTTP 403.*refused/, 1],
        ["a 429 that outlasts every retry", [{status: 429}], /HTTP 429 after 4 attempts.*rate-limiting/, DOWNLOAD_MAX_RETRIES + 1],
    ])("stops the whole run after %s: no further request", async (_, responses, message, callsForA) => {
        const manifest = twoPapers();
        const [a, b] = manifest.papers;
        const {impl, calls} = fakeFetch({[a.pdfUrl]: responses, [b.pdfUrl]: [{status: 200, body: fakePdf(5)}]});
        const {outcomes, blocked, requests} = await downloadPapers(deps(manifest, impl));
        expect(outcomes[0]).toMatchObject({status: "failed", error: expect.stringMatching(message)});
        expect(outcomes[1].status).toBe("not-attempted");
        expect(blocked).toMatch(message);
        expect(calls.every((c) => c.url === a.pdfUrl)).toBe(true); // b was never requested
        expect(requests).toBe(callsForA);
    });

    it("after a block, still verifies papers already on disk (no request)", async () => {
        const manifest = twoPapers();
        const [a, b] = manifest.papers;
        fs.writeFileSync(pdfPathFor(b, dir), fakePdf(5));
        const {impl, calls} = fakeFetch({[a.pdfUrl]: [{status: 403}]});
        const {outcomes} = await downloadPapers(deps(manifest, impl));
        expect(outcomes.map((o) => o.status)).toEqual(["failed", "adopted"]);
        expect(calls).toHaveLength(1);
    });

    it("retries an error while the body is being read", async () => {
        const manifest = twoPapers();
        const [a] = manifest.papers;
        const broken = () => new Response(new ReadableStream({
            start(controller) {
                controller.enqueue(new TextEncoder().encode("%PDF"));
                controller.error(new TypeError("terminated"));
            },
        }), {status: 200});
        const {impl, calls} = fakeFetch({[a.pdfUrl]: [broken, {status: 200, body: fakePdf(3)}]});
        const {outcomes} = await downloadPapers(deps({...manifest, papers: [a]}, impl));
        expect(outcomes[0].status).toBe("downloaded");
        expect(calls).toHaveLength(2);
        expect(sleeps).toEqual([backoffMs(1)]);
        expect(logs.some((l) => /network error \(terminated\)/.test(l))).toBe(true);
    });

    it("rejects a downloaded file that starts with %PDF- but cannot be parsed, saving nothing", async () => {
        const manifest = twoPapers();
        const [a] = manifest.papers;
        const {impl} = fakeFetch({[a.pdfUrl]: [{status: 200, body: "%PDF-1.5 truncated"}]});
        const {outcomes} = await downloadPapers(deps({...manifest, papers: [a]}, impl));
        expect(outcomes[0]).toMatchObject({status: "failed", error: expect.stringMatching(/unreadable PDF: bad xref/)});
        expect(fs.existsSync(pdfPathFor(a, dir))).toBe(false);
        expect(a.sha256).toBeNull();
    });

    it("re-downloads an existing file that cannot be parsed when no hash is recorded", async () => {
        const manifest = twoPapers();
        const [a] = manifest.papers;
        fs.writeFileSync(pdfPathFor(a, dir), "%PDF-1.5 truncated");
        const {impl, calls} = fakeFetch({[a.pdfUrl]: [{status: 200, body: fakePdf(3)}]});
        const {outcomes} = await downloadPapers(deps({...manifest, papers: [a]}, impl));
        expect(outcomes[0].status).toBe("downloaded");
        expect(calls).toHaveLength(1);
    });

    it("rejects a non-PDF response (e.g. an HTML page) and saves nothing", async () => {
        const manifest = twoPapers();
        const [a, b] = manifest.papers;
        const {impl} = fakeFetch({
            [a.pdfUrl]: [{status: 200, body: "<!DOCTYPE html><title>Captcha</title>"}],
            [b.pdfUrl]: [{status: 200, body: fakePdf(5)}],
        });
        const {outcomes} = await downloadPapers(deps(manifest, impl));
        expect(outcomes[0]).toMatchObject({status: "failed", error: expect.stringMatching(/not a PDF.*DOCTYPE/)});
        expect(fs.existsSync(pdfPathFor(a, dir))).toBe(false);
        expect(a.sha256).toBeNull();
    });

    it("refuses bytes that don't match a recorded sha256, keeping the old file", async () => {
        const manifest = twoPapers();
        const [a] = manifest.papers;
        a.sha256 = sha256Hex(fakePdf(3, "original"));
        fs.writeFileSync(pdfPathFor(a, dir), "corrupted");
        const {impl} = fakeFetch({[a.pdfUrl]: [{status: 200, body: fakePdf(3, "re-rendered")}]});
        const {outcomes} = await downloadPapers(deps({...manifest, papers: [a]}, impl));
        expect(outcomes[0]).toMatchObject({status: "failed", error: expect.stringMatching(/sha256 mismatch.*different bytes.*Not saved/)});
        expect(fs.readFileSync(pdfPathFor(a, dir), "utf8")).toBe("corrupted");
        expect(saves).toBe(0);
    });

    it("re-downloads a stale file when the manifest hash is known", async () => {
        const manifest = twoPapers();
        const [a] = manifest.papers;
        const good = fakePdf(3, "good");
        a.sha256 = sha256Hex(good);
        fs.writeFileSync(pdfPathFor(a, dir), "truncated");
        const {impl, calls} = fakeFetch({[a.pdfUrl]: [{status: 200, body: good}]});
        const {outcomes} = await downloadPapers(deps({...manifest, papers: [a]}, impl));
        expect(outcomes[0].status).toBe("downloaded");
        expect(calls).toHaveLength(1);
        expect(fs.readFileSync(pdfPathFor(a, dir))).toEqual(Buffer.from(good));
    });

    it("on a page-count mismatch keeps the file, records no hash, and fails", async () => {
        const manifest = twoPapers();
        const [a] = manifest.papers;
        const {impl} = fakeFetch({[a.pdfUrl]: [{status: 200, body: fakePdf(4)}]});
        const {outcomes} = await downloadPapers(deps({...manifest, papers: [a]}, impl));
        expect(outcomes[0]).toMatchObject({status: "failed", error: expect.stringMatching(/page count 4 does not match the manifest \(3\)/)});
        expect(fs.existsSync(pdfPathFor(a, dir))).toBe(true);
        expect(a.sha256).toBeNull();

        // Re-run without fixing: fails again from disk, with no request.
        const {impl: impl2, calls: calls2} = fakeFetch({});
        const again = await downloadPapers(deps({...manifest, papers: [a]}, impl2));
        expect(again.outcomes[0].status).toBe("failed");
        expect(calls2).toHaveLength(0);

        // After the owner fixes "pages", the file is adopted from disk, still with no request.
        a.pages = 4;
        const {impl: impl3, calls: calls3} = fakeFetch({});
        const fixed = await downloadPapers(deps({...manifest, papers: [a]}, impl3));
        expect(fixed.outcomes[0].status).toBe("adopted");
        expect(calls3).toHaveLength(0);
        expect(a.sha256).toBe(sha256Hex(fakePdf(4)));
    });

    it("re-downloads an existing file that is not a PDF when no hash is recorded", async () => {
        const manifest = twoPapers();
        const [a] = manifest.papers;
        fs.writeFileSync(pdfPathFor(a, dir), "<html>error</html>");
        const {impl, calls} = fakeFetch({[a.pdfUrl]: [{status: 200, body: fakePdf(3)}]});
        const {outcomes} = await downloadPapers(deps({...manifest, papers: [a]}, impl));
        expect(outcomes[0].status).toBe("downloaded");
        expect(calls).toHaveLength(1);
    });

    it("fills the page count of a reserve paper on first download", async () => {
        const manifest = twoPapers();
        const reserve = manifest.papers[2];
        const {impl} = fakeFetch({[reserve.pdfUrl]: [{status: 200, body: fakePdf(22)}]});
        const {outcomes} = await downloadPapers(deps({...manifest, papers: [reserve]}, impl, {includeReserves: true}));
        expect(outcomes[0].status).toBe("downloaded");
        expect(reserve.pages).toBe(22);
        expect(reserve.sha256).toMatch(/^[0-9a-f]{64}$/);
        expect(() => parseManifest(manifest)).not.toThrow();
    });

    it("planDownloads reports skip / verify-local / download from disk only", () => {
        const manifest = twoPapers();
        const [a, b] = manifest.papers;
        const bytes = fakePdf(3);
        fs.writeFileSync(pdfPathFor(a, dir), bytes);
        expect(planDownloads({manifest, pdfDir: dir}).map((p) => p.action)).toEqual(["verify-local", "download"]);
        a.sha256 = sha256Hex(bytes);
        b.sha256 = "0".repeat(64);
        fs.writeFileSync(pdfPathFor(b, dir), "stale");
        expect(planDownloads({manifest, pdfDir: dir}).map((p) => p.action)).toEqual(["skip", "download"]);
    });
});

// ---------------------------------------------------------------------------------------------------------
// --refresh-meta parsing
// ---------------------------------------------------------------------------------------------------------

describe("arXiv metadata refresh", () => {
    const feed = `<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2005.11401v4</id>
    <published>2020-05-22T17:42:41Z</published>
    <title>Retrieval-Augmented Generation for
      Knowledge-Intensive NLP Tasks</title>
    <author>
      <name>Patrick Lewis</name>
    </author>
    <author><name>Ethan Perez</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2310.11511v1</id>
    <published>2023-10-17T00:00:00Z</published>
    <title>Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection &amp; More</title>
    <author><name>Akari Asai</name></author>
  </entry>
</feed>`;

    it("parses entries, collapsing whitespace and decoding entities", () => {
        const entries = parseArxivAtom(feed);
        expect(entries).toEqual([
            {
                paperId: "2005.11401v4",
                title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                authors: ["Patrick Lewis", "Ethan Perez"],
                published: "2020-05-22T17:42:41Z",
            },
            {
                paperId: "2310.11511v1",
                title: "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection & More",
                authors: ["Akari Asai"],
                published: "2023-10-17T00:00:00Z",
            },
        ]);
    });

    it("throws on an API error entry", () => {
        const err = `<feed><entry><id>http://arxiv.org/api/errors#incorrect_id_format_for_1234</id>
            <title>Error</title><summary>incorrect id format for 1234</summary></entry></feed>`;
        expect(() => parseArxivAtom(err)).toThrow(/arXiv API error: incorrect id format for 1234/);
    });

    it("applies changed fields only and reports papers the API did not return", () => {
        const manifest = parseManifest({
            manifestVersion: 1,
            papers: [
                paper(),
                paper({id: "2310.11511", version: "v1", shortName: "Self-RAG", title: "Old title", firstAuthor: "A. Asai", year: 2022, pages: 30}),
                paper({id: "2401.18059", version: "v1", shortName: "RAPTOR", pages: 23}),
            ],
        });
        const {changes, missing} = applyMetadata(manifest, parseArxivAtom(feed), manifest.papers);
        expect(changes).toEqual([
            {paperId: "2310.11511v1", field: "title", from: "Old title", to: "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection & More"},
            {paperId: "2310.11511v1", field: "firstAuthor", from: "A. Asai", to: "Akari Asai"},
            {paperId: "2310.11511v1", field: "year", from: 2022, to: 2023},
        ]);
        expect(missing).toEqual(["2401.18059v1"]);
        expect(() => parseManifest(manifest)).not.toThrow();
    });
});

// ---------------------------------------------------------------------------------------------------------
// The CLI (run): flags, the shared rate gate, exit codes
// ---------------------------------------------------------------------------------------------------------

describe("run (CLI)", () => {
    let dir;
    let manifestPath;
    let pdfDir;
    let t;
    let sleeps;
    let logs;

    const feedFor = (papers) => `<feed>${papers.map((p) =>
        `<entry><id>http://arxiv.org/abs/${paperId(p)}</id><published>${p.year}-01-01T00:00:00Z</published>` +
        `<title>${p.title}</title><author><name>${p.firstAuthor}</name></author></entry>`).join("")}</feed>`;

    beforeEach(() => {
        dir = fs.mkdtempSync(path.join(os.tmpdir(), "pt-run-"));
        manifestPath = path.join(dir, "papers.manifest.json");
        pdfDir = path.join(dir, "pdfs");
        t = 0;
        sleeps = [];
        logs = [];
        writeManifest(parseManifest({
            manifestVersion: 1,
            papers: [paper({pages: 3}), paper({id: "2310.11511", version: "v1", shortName: "Self-RAG", title: "Old", pages: 5})],
        }), manifestPath);
    });
    afterEach(() => fs.rmSync(dir, {recursive: true, force: true}));

    const runWith = (argv, fetchImpl) => run(argv, {
        fetchImpl, manifestPath, pdfDir, countPages: fakeCountPages, random: () => 0, now: () => t,
        sleep: async (ms) => { sleeps.push(ms); t += ms; }, log: (m) => logs.push(m),
    });

    it("--dry-run makes no request and exits 0", async () => {
        const {impl, calls} = fakeFetch({});
        expect(await runWith(["--dry-run", "--refresh-meta"], impl)).toBe(0);
        expect(calls).toHaveLength(0);
        expect(logs.join("\n")).toMatch(/2 download\(s\) would be made.*No network requests/s);
    });

    it("--refresh-meta --meta-only makes exactly one request and updates the manifest file", async () => {
        const m = loadManifest(manifestPath);
        const fresh = clone(m.papers);
        fresh[1].title = "Self-RAG: New title";
        const {impl, calls} = fakeFetch({[buildMetadataUrl(m.papers)]: [{status: 200, body: feedFor(fresh)}]});
        expect(await runWith(["--refresh-meta", "--meta-only"], impl)).toBe(0);
        expect(calls).toHaveLength(1);
        expect(loadManifest(manifestPath).papers[1].title).toBe("Self-RAG: New title");
    });

    it("the metadata call and the PDF requests share one rate gate", async () => {
        const m = loadManifest(manifestPath);
        const [a, b] = m.papers;
        const {impl, calls} = fakeFetch({
            [buildMetadataUrl(m.papers)]: [{status: 200, body: feedFor(m.papers)}],
            [a.pdfUrl]: [{status: 200, body: fakePdf(3)}],
            [b.pdfUrl]: [{status: 200, body: fakePdf(5)}],
        });
        expect(await runWith(["--refresh-meta"], impl)).toBe(0);
        expect(calls.map((c) => c.url)).toEqual([buildMetadataUrl(m.papers), a.pdfUrl, b.pdfUrl]);
        expect(sleeps).toEqual([DOWNLOAD_MIN_DELAY_MS, DOWNLOAD_MIN_DELAY_MS]); // the first PDF waits after the API call
        const saved = loadManifest(manifestPath);
        expect(saved.papers.every((p) => /^[0-9a-f]{64}$/.test(p.sha256))).toBe(true);
        expect(logs.join("\n")).toMatch(/Network requests this run: 3 \(2 for PDFs\)/);

        // Second run: 0 requests.
        const {impl: impl2, calls: calls2} = fakeFetch({});
        expect(await runWith([], impl2)).toBe(0);
        expect(calls2).toHaveLength(0);
        expect(logs.at(-1)).toMatch(/Network requests this run: 0/);
    });

    it("exits 1 when a paper fails, and stops before any PDF when the metadata call is blocked", async () => {
        const m = loadManifest(manifestPath);
        const [a, b] = m.papers;
        const {impl} = fakeFetch({[a.pdfUrl]: [{status: 404}], [b.pdfUrl]: [{status: 200, body: fakePdf(5)}]});
        expect(await runWith([], impl)).toBe(1);
        expect(logs.join("\n")).toMatch(/Not verified: RAG \(2005\.11401v4\)/);

        const {impl: impl2, calls: calls2} = fakeFetch({[buildMetadataUrl(m.papers)]: [{status: 403}]});
        expect(await runWith(["--refresh-meta"], impl2)).toBe(1);
        expect(calls2).toHaveLength(1);
    });

    it("rejects --meta-only without --refresh-meta, and unknown flags", async () => {
        const {impl} = fakeFetch({});
        await expect(runWith(["--meta-only"], impl)).rejects.toThrow(/--meta-only needs --refresh-meta/);
        await expect(runWith(["--yes"], impl)).rejects.toThrow(/Unknown option/);
    });

    it("exports a distinct error type for host blocks", () => {
        expect(new HostBlockedError("x")).toBeInstanceOf(Error);
        expect(new HostBlockedError("x").name).toBe("HostBlockedError");
    });
});
