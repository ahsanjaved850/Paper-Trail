# Step 3 plan: tasks you can run in parallel

**Status:** Wave 0 done (2026-12-16; Fastify 5 + `@fastify/static` 11, API contract in `types.js`, CI workflow). Wave A done (2026-12-16; API, page, 36 new tests, fresh copy passes offline). Wave B done (2026-12-16; A3.1–A3.9 pass, owner signed off). **✅ Step 3 done.**

This splits PRD Step 3 ("productize", [PRD.md](PRD.md) §9) into tasks for several Claude Code terminals, in the same way as [STEP1_PLAN.md](STEP1_PLAN.md) and [STEP2_PLAN.md](STEP2_PLAN.md):
- Each task has a list of files it **owns**, and only that task edits them.
- Tasks in the same wave own different files, so they can run at the same time.
- A wave starts only after the previous wave is verified.

**Goal.** Make PaperTrail usable and reviewable: a local HTTP API around `ask()`, a small web page where every `[n]` opens the cited passage, a test suite that passes offline in a fresh clone, CI on GitHub, and one structured log line per query. The pipeline itself does not change: the API serves the default config (R3) through the same `ask()` the CLI and the eval use.

**Corpus scope.** The page answers over the fixed 20 indexed papers. PDF upload is out of Step 3 (it would need ingestion on request, paid embeddings per upload and collection management); it stays the open question in CLAUDE.md.

```mermaid
flowchart LR
  F[0.0 Foundation: deps, config, API contract, CI] --> A1[A1 API server]
  F --> A2[A2 Web page]
  F --> A3[A3 Test suite: gaps + fresh clone]
  A1 --> B[B Live checks, owner checklist, CI green]
  A2 --> B
  A3 --> B
```

| Wave | Terminals | Tasks | Owner time |
|---|---|---|---|
| 0 | 1 | 0.0 Foundation | Approve `npm install fastify @fastify/static` (network) |
| A | up to 3 | A1, A2, A3 | None (offline: mocks and fakes only) |
| B | 1 | B | Approve the live server run (Qdrant search + tiny paid query embeddings); **run the A3.6 browser checklist (10 min)**; push and check CI |

**Priorities (PRD §9, Step 3):**

| Priority | Items |
|---|---|
| MUST | `POST /api/ask`, `GET /api/chunks/:id`, `GET /healthz`; input validation; pino trace line per query; the page with clickable citations (`textContent` only); the PRD's test list with mocked providers; CI workflow; npm scripts `serve`, `dev`, `test`, `test:integration` |
| SHOULD | none in the PRD. Added here because they are cheap: `GET /api/configs` (the page's config picker), the API error shapes in SYSTEM_DESIGN §8 (a CLAUDE.md decision), `.nvmrc` |
| STRETCH | Not planned here: `GET /api/ask/stream` (SSE), coverage report, ESLint + Prettier, latency script. Add a Wave C after B if there is time. |

---

## Rules for every terminal

The same rules as Steps 1 and 2.

1. **Edit only the files your task owns.** If you need a change in a file you don't own, stop and report it. Don't make the change.
2. **No git commands, and no `npm install`.** Wave 0 installs every dependency. The owner commits after each wave.
3. **No `.env` access.** Never read, print or edit it.
4. **Ask before anything paid or networked.** That covers any Qdrant read or write, any OpenAI call and starting the real server against the real providers. Local Ollama calls and local reranker runs are free and need no approval.
5. **Never delete a Qdrant collection.**
6. **Use the shared contracts** in `src/types.js` and the constants in `src/config.js` (Wave 0 writes both). Don't redefine shapes, and don't add constants anywhere else. If a constant is missing, report it.
7. **Test only your own files**, with `npx vitest run test/<your files>` and `node --check <file>`. Other terminals may have half-finished files, so a whole-project `npm run typecheck` can fail for reasons that aren't yours. The coordinator runs the full checks after the wave.
8. **One Ollama model in memory at a time.** Unload a model when you finish with it (`ollama stop <tag>`).
9. **Finish with a report**: the files you changed, the checks you ran and their output, anything not done, and anything you need from another task.

**Prompt to paste into each terminal** (replace `A2`):

```
Read CLAUDE.md and docs/STEP3_PLAN.md. Do task A2 only, following the
"Rules for every terminal". Edit only the files A2 owns. When done, run
A2's checks and report the results.
```

**Closing each wave (coordinator):**
- Follow CLAUDE.md "Closing a wave": `npm run typecheck && npm test && npm run eval:bm25` (which must stay at hit@1 7/12 and hit@5 11/12), `RUN_INTEGRATION=1` tests, then the wave's checks below.
- Record the results in STATUS, then commit once the owner agrees.
- Step 3 gets one commit per wave and the tag `step-3` at the end.

---

## The API contract (written into `types.js` by Wave 0)

A1 implements it and A2 codes against it, at the same time, so it is fixed before Wave A starts.

| Route | Success | Errors |
|---|---|---|
| `POST /api/ask` `{question: string, config?: string}` | 200 `AskResponse` | 400 `BAD_REQUEST` (question missing, not a string, empty after trim, over `API_QUESTION_MAX_CHARS`; unknown `config`; unknown fields); 413 `PAYLOAD_TOO_LARGE` (body over `API_BODY_LIMIT_BYTES`); 503 `OLLAMA_UNAVAILABLE` / `QDRANT_UNAVAILABLE` / `RERANKER_UNAVAILABLE` / `BUSY` (waited longer than `LLM_TIMEOUT_MS` behind other questions); 500 `INTERNAL` |
| `GET /api/chunks/:id` | 200 `ChunkView` | 400 `BAD_REQUEST` (not a UUID); 404 `NOT_FOUND`; 503 `QDRANT_UNAVAILABLE` |
| `GET /api/configs` | 200 `{default: RetrievalConfigId, configs: [{id, description}]}` | — |
| `GET /healthz` | 200 `HealthStatus` when every check is `"ok"` or `"not_used"`, else 503 with the same body | — |

- **`AskResponse`**: `{answer, citations: Citation[], refused, refusedBy, config, configHash, traceId, timings: {embed_ms, retrieve_ms, rerank_ms, rewrite_ms, llm_ms, total_ms}, usage: {prompt_tokens, output_tokens}}`. `refusedBy` is the trace's `refused_by` (`"thresholds"`, `"rerank_min_score"`, `"llm"` or null). `Citation` is the existing type (`n, chunkId, paperId, title, section, pageStart, pageEnd, score, absUrl`). `llm_ms` = `llm_prefill + llm_gen` from the trace (ask() does not time the model load separately; it is inside `total_ms`). No chunk text in this response: the page fetches it per citation.
- **`ChunkView`**: `{chunkId, paperId, arxivId, title, year, section, pageStart, pageEnd, text, absUrl}`, read from the Qdrant payload of the default config's collection (dense and hybrid collections hold the same ids and payloads). `absUrl` comes from `arxivAbsUrl(paperId)`, never from the payload.
- **`HealthStatus`**: `{ollama: "ok" | "down", qdrant: "ok" | "down", reranker: "ok" | "missing" | "not_used", model: CHAT_MODEL, collection, config}`.
- **`ConfigList`** (`GET /api/configs`): `{default, configs: [{id, description}]}` from `RETRIEVAL_CONFIGS`.
- **`ApiError`**: `{error: {code, message}}`, `code` one of `ApiErrorCode` (`BAD_REQUEST` 400, `NOT_FOUND` 404, `PAYLOAD_TOO_LARGE` 413, `INTERNAL` 500, the rest 503). Messages never contain keys, hosts with credentials or stack traces.

---

## Wave 0

### 0.0 Foundation (1 terminal or the coordinator, ~30 min)

**Owns:** `package.json`, `package-lock.json`, `src/config.js` (new Step 3 constants only), `src/types.js`, `tsconfig.json`, `test/smoke.test.js`, `.github/workflows/ci.yml` (new), `.nvmrc` (new).

**Do:**
- **Install** (ask the owner first, because it uses the network): `fastify@5` and `@fastify/static@11` (pino comes with Fastify; `@fastify/static` up to 10.1.1 has two high-severity path advisories). Check that `npm ls` shows no peer-dependency warnings.
- **npm scripts:**

  | Script | Command |
  |---|---|
  | `serve` | `node src/server/serve.js` |
  | `dev` | `node --watch src/server/serve.js` |
  | `test` | `vitest run` (unchanged) |
  | `test:integration` | `RUN_INTEGRATION=1 vitest run` |

- **`config.js`**, every value with a comment:

  | Constant | Value |
  |---|---|
  | `API_HOST` | `envString("HOST", "127.0.0.1")` |
  | `API_PORT` | `envNumber("PORT", 3000)`, checked to be an integer from 1 to 65535 |
  | `API_QUESTION_MAX_CHARS` | `1000` |
  | `API_BODY_LIMIT_BYTES` | `10_240` (SYSTEM_DESIGN §8: 10 KB) |
  | `LOG_LEVEL` | `envString("LOG_LEVEL", "info")` |
  | `LOG_QUESTIONS` | `envString("LOG_QUESTIONS", "false") === "true"`: question text is logged only when true |
  | `PUBLIC_DIR` | `<root>/public` |

- **`types.js`:** `AskRequest`, `AskResponse`, `ChunkView`, `ConfigList`, `HealthStatus`, `ApiError`, `ApiErrorCode`, exactly as in "The API contract" above. Also move B1's local `refused_by` into `Trace["retrieval"]` (`"thresholds" | "rerank_min_score" | "llm" | null`), and drop the local `PipelineTrace` typedef from `pipeline.js` only if that is a one-line change; otherwise leave `pipeline.js` alone and report it.
- **`tsconfig.json`:** include `public`, and add `"lib": ["es2022", "dom"]` so the page's script is type-checked.
- **`.nvmrc`:** `26`.
- **`.github/workflows/ci.yml`:** on `push` and `pull_request`: `actions/checkout`, `actions/setup-node` with `node-version-file: .nvmrc` and npm cache, then `npm ci`, `npm run typecheck`, `npm test`, `npm run eval:validate -- --schema-only`, `npm run eval:bm25`. No secrets, no `RUN_INTEGRATION`, no model download. Pin action major versions.
- `test/smoke.test.js`: the new constants (host is `127.0.0.1` by default, max chars 1000, body limit 10 KB, `LOG_QUESTIONS` false by default) and that `fastify` and `@fastify/static` import.

**Check:** `npm run typecheck`, `npm test`, `npm run eval:bm25` all pass. `node -e "import('fastify')"` loads. The workflow is valid YAML (`node -e` with a small parse, or `npx yaml` if present; no new dependency for this).

---

## Wave A (up to 3 terminals, all offline)

### A1 API server (~75 min)

**Owns:** `src/server/app.js` (new), `src/server/serve.js` (new), `src/server/errors.js` (new), `test/api.test.js` (new), `docs/SYSTEM_DESIGN.md` (§8 and §12 only).

**Do:**
- **`app.js`:** `buildApp(deps = {})` returns a Fastify instance and does not listen. `deps` injects `ask` and the pipeline's own deps (`llm`, `qdrant`, `embedder`, `reranker`, `rewriter`), plus `logger` options, so tests run with fakes and the real defaults load lazily (importing the module needs no keys and loads no model).
  - Routes and shapes exactly as in "The API contract". Validate with Fastify JSON schemas (`additionalProperties: false`), plus a trim check for an all-whitespace question. Unknown `config` → 400 listing the valid ids. `bodyLimit: API_BODY_LIMIT_BYTES`.
  - `POST /api/ask` calls `ask(question, config ?? RETRIEVAL_CONFIG, deps)` and maps the result and trace to `AskResponse`. Map provider failures to 503 codes (Ollama down → `OLLAMA_UNAVAILABLE`, Qdrant errors → `QDRANT_UNAVAILABLE`, `RERANKER_MODEL_MISSING` / `RERANKER_LOAD_FAILED` → `RERANKER_UNAVAILABLE`), anything else to 500 `INTERNAL` with the details only in the log.
  - **One question at a time:** asks run one after another through a small in-process queue (qwen and the reranker share 16 GB). A request waiting longer than `LLM_TIMEOUT_MS` gets 503.
  - `GET /api/chunks/:id`: UUID check, then one Qdrant `retrieve` with payload on the default config's collection; 404 when absent.
  - `GET /healthz`: Ollama `health()`, a cheap Qdrant call (collection exists), and the reranker's model files on disk (`missingModelFiles`) when the default config uses it; each check has a short timeout and never throws out of the route.
  - Static files from `PUBLIC_DIR` at `/` through `@fastify/static`. No CORS plugin (same origin only).
- **Logging (pino through Fastify's logger):** level `LOG_LEVEL`; one `info` line per ask with `msg: "ask"`, `traceId`, `config`, `configHash`, every `timings_ms` field, token counts, `refused`, `refused_by`, `llm_called`, `candidates`; the question text only when `LOG_QUESTIONS` is true. Redact `req.headers.authorization`, `req.headers.cookie` and any key-like string (`sk-…`, `eyJ…`, `api_key=…`) in error messages. Turn off Fastify's default per-request body logging.
- **`serve.js`:** `buildApp()`, listen on `API_HOST:API_PORT`, print the URL. When the default config uses the reranker, warm it up at start so the first question doesn't pay the load. Close cleanly on SIGINT/SIGTERM.
- **`errors.js`:** the `ApiError` builders and the error-to-code mapping, pure and tested.
- **`docs/SYSTEM_DESIGN.md`:** in §8, the error shapes, status codes and one request/response example per route (CLAUDE.md decision: "API error shapes, status codes and examples get added to SYSTEM_DESIGN §8 in Step 3"); in §12, the queue and the logging rules.

**Check:**
- `test/api.test.js` with `app.inject()` and fakes, no network: 200 ask with citations, timings and usage; 400 for empty, whitespace-only, 1,001-char, wrong-type and extra-field bodies and for an unknown config; 413 for a 20 KB body; 503 for each provider failure; chunk route 200 / 400 / 404; healthz 200 and 503; configs route; the trace line is logged once per ask with every timing field and without the question when `LOG_QUESTIONS` is false; no key-like string in any logged line; two concurrent asks run one after the other.
- `node --check` on every file.

### A2 Web page (~60 min)

**Owns:** `public/index.html` (new), `public/app.js` (new), `public/render.js` (new), `public/styles.css` (new), `test/ui.test.js` (new).

**Do:**
- **`render.js`** (pure, no DOM access, so vitest can import it): `answerSegments(answer, citations)` splits the answer into text runs and citation markers (`[n]` with a matching citation becomes a marker; an unmatched `[n]` stays text); `formatTimings(timings)`; `formatPages(pageStart, pageEnd)`; `errorMessage(apiError, status)` (a friendly line per error code).
- **`app.js`** (the DOM side, an ES module): a question box (max 1,000 characters, with a counter), a config picker filled from `GET /api/configs` (default selected), a submit button disabled while a question runs, a loading state, then the answer with each citation marker as a `<button>`; clicking one opens a side panel that fetches `GET /api/chunks/:id` and shows the passage text, title, section, pages and an "Open on arXiv" link (`absUrl`, `rel="noopener noreferrer"`, `target="_blank"`); the timings line; the refusal sentence shown as a plain answer; errors shown in a visible message area.
- **Safety:** every piece of model, chunk or user text goes in with `textContent` or `createElement`; no `innerHTML`, `outerHTML`, `insertAdjacentHTML` or `document.write` anywhere (A3.9). Links only from `absUrl` values that start with `https://arxiv.org/abs/`.
- **Look:** one clean column, readable type, keyboard-friendly (Enter submits, Escape closes the panel, focus moves into the panel), works at phone width. No framework, no build step, no external fonts or CDNs (the page works offline from the local server).
- Code against "The API contract"; A1 is building the server at the same time.

**Check:**
- `test/ui.test.js`: `answerSegments` (markers, unmatched `[n]`, adjacent `[1][3]`, no citations, refusal sentence), `formatTimings`, `formatPages`, `errorMessage`; a static scan of every `public/` file finds none of the banned sinks; every `href` assignment in `app.js` goes through the `https://arxiv.org/abs/` check.
- `npm run typecheck` passes for `public/` (A2 runs `npx tsc --noEmit` and reports only its own files' errors).
- `grep -rn innerHTML public/` prints nothing.

### A3 Test suite: PRD gaps and the fresh clone (~60 min)

**Owns:** the existing unit test files for the PRD's list (`test/normalizeText.test.js`, `test/cleanPdfText.test.js`, `test/chunkPaper.test.js`, `test/prepareChunks.test.js`, `test/sparseEncoder.test.js`, `test/rrf.test.js`, `test/citations.test.js`, `test/spendGuard.test.js`, `test/embeddingProvider.test.js`, `test/retrievalMetrics.test.js`, `test/generationMetrics.test.js`, `test/validateGolden.test.js`), `vitest.config.js`, and any new `test/*.test.js` it creates (not `api` or `ui`).

**Do:**
- **Gap audit:** go through the PRD Step 3 test list item by item and map each to existing tests (file and test name). Add the missing ones only, for example: chunk offsets and page spans checked against the source text, determinism (two runs, identical chunk ids); the spend guard refusing an unknown model; every `embed()` call appending exactly one ledger line, cached calls included; retrieval metrics on toy rankings with values worked out by hand in a comment; deterministic generation checks.
- **Fresh clone:** the suite must pass in a checkout with no `data/pdfs/`, `data/text/`, `.cache/` or `.env`, and with the network off. Test it in a scratch copy (`git worktree add` into the scratchpad, or `git archive HEAD` unpacked there, with `node_modules` symlinked; no `npm install`). Any test that reads local data or calls out must skip cleanly with a reason. Record the run time (A3.1: under 30 s).
- **`vitest.config.js`:** keep the suite offline by default; make sure `RUN_INTEGRATION=1` is the only way the real-model blocks run.

**Check:** the mapping table (PRD item → test) in the report; `npx vitest run` on A3's files passes; the fresh-copy run passes with its time and test count (A3.1: at least 40 tests); `npm run eval:validate -- --schema-only` and `npm run eval:bm25` pass in the fresh copy too.

---

## Wave B

### B Live checks, owner checklist and CI (coordinator, ~40 min)

**Owns:** `docs/STATUS.md`, `README.md` (a short "Run the web app" section), `results/` (nothing expected).

**Do:**
1. Run the whole-project checks (CLAUDE.md "Closing a wave").
2. **With the owner's OK** (Qdrant search and tiny paid query embeddings): `npm run serve` in the background, then A3.3, A3.4, A3.5 and A3.7 with `curl`, and record the outputs. Stop the server and unload qwen afterwards.
3. The owner runs the A3.6 browser checklist at `http://localhost:3000`.
4. A3.9 grep.
5. Update STATUS and the README, then commit with the owner's OK and push; the owner checks the GitHub Actions run (A3.8). Then tag `step-3`.

**Check:**

| # | Check |
|---|---|
| A3.1 | `npm test`: all pass, ≥ 40 tests, < 30 s, no network (A3's fresh-copy run) |
| A3.2 | `npm run typecheck` exit 0 |
| A3.3 | `curl -s localhost:3000/healthz` → `{ollama: "ok", qdrant: "ok", …}` |
| A3.4 | `POST /api/ask` "What does HyDE generate before retrieval?" → 200, ≥ 1 citation with `paperId` 2212.10496v1, `timings` and `usage` present |
| A3.5 | Empty question and a 5,000-char question → 400 |
| A3.6 | Owner's browser checklist (PRD §9 Step 3): page loads; HyDE question shows loading, then answer and timings; `[1]` opens the panel with text, title, section, page; its link opens `https://arxiv.org/abs/2212.10496`; the sourdough question shows the refusal sentence |
| A3.7 | One JSON trace line per query with every stage timing and token counts; no key-like strings |
| A3.8 | GitHub Actions run on the pushed commit is green |
| A3.9 | `grep -rn innerHTML public/` → no matches |

Commit: `feat: HTTP API, chat UI with clickable citations, vitest suite and CI` · tag `step-3`.

---

## Not in Step 3

- PDF upload (see "Corpus scope").
- Auth, deployment, Docker (PRD: out of scope).
- The STRETCH items above.
- The open eval issues in STATUS (soft refusals, "gold cited" undercount, the judge's human check): they change scoring, not the app.
