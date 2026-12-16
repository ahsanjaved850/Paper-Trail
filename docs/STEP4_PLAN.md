# Step 4 plan: presentation

**Status:** planned (2026-12-16); owner decisions taken (ISC licence, screenshot later, no J7 labels, `check:numbers` yes). Done (2026-12-16): Wave A verified; Wave B A4.1–A4.6 pass (GitHub rendering checked by the owner after the push).

This splits PRD Step 4 ("presentation", [PRD.md](PRD.md) §9) the same way as Steps 1–3: tasks own disjoint files, a wave starts only after the previous one is verified.

**Goal.** A README a reviewer understands in 2 minutes, where **every result number comes from a committed results file**, never typed by hand. STATUS finalised. No pipeline change: Step 4 touches docs and two small scripts only.

```mermaid
flowchart LR
  D[Owner decisions] --> A1[A1 Numbers tooling: report:readme, check:numbers]
  D --> A2[A2 README rewrite, STATUS, CHANGELOG]
  O[Owner, optional: screenshot, J7 labels] -.-> B
  A1 --> B[B Generate, verify, clean-clone quick start, CI, tag step-4]
  A2 --> B
```

| Wave | Terminals | Tasks | Owner time |
|---|---|---|---|
| — | — | Decisions below | 5 min |
| A | 2 | A1 tooling, A2 docs | None (offline) |
| B | 1 (coordinator) | Generate the results block, verify every number, clean-clone quick start, CI | Approve the arXiv download for A4.3 (~1.5 min); **read the README (15 min)**; check it on GitHub (mermaid, links) |

## Owner decisions (before Wave A)

**Taken (owner, 2026-12-16):** 1 ISC; 2 screenshot later (README keeps a plain "coming soon" line); 3 skip the judge check, so the README says the judge is not yet validated against human labels and optional task A3 does not run; 4 `check:numbers` yes.

| # | Question | Recommendation |
|---|---|---|
| 1 | Code licence. `package.json` says ISC, but there is no `LICENSE` file. | Add a `LICENSE` with ISC (or MIT, if you prefer the more familiar one). The papers are not covered by it: they are never in the repo (PRD §7.4). |
| 2 | Screenshot of the web page (PRD: owner task). | You take one at `http://localhost:3000` after the HyDE question with the source panel open, saved as `docs/screenshot.png`. Until then the README shows a plain line, not a `{PLACEHOLDER}` (A4.4). |
| 3 | Human check of the judge (PRD J7, SHOULD): label 30 R3 answers blind with `npm run eval:spotcheck -- --export --run 2026-12-16-test-19ebdbff --config R3 --blind` (~30 min). | Optional. Without it the README says "judge not yet validated against human labels", which the PRD allows. If you label, a small task A3 computes agreement (% with a Wilson 95% CI, Cohen's κ) for the README. |
| 4 | `check:numbers` (PRD STRETCH) instead of the manual number table in the commit body (A4.2). | Do it: a script is cheaper than a hand-made table and keeps the README honest after any future edit. |

---

## Rules for every terminal

Same as Steps 1–3: edit only your own files; no git, no `npm install`, no `.env`; ask before anything networked or paid; use `config.js` constants; test only your own files; finish with a report. **Never type a result number by hand**: every metric, CI, latency or cost in the README either sits in the generated block or is checked by `check:numbers`.

**Prompt to paste into each terminal** (replace `A2`):

```
Read CLAUDE.md and docs/STEP4_PLAN.md. Do task A2 only, following the
"Rules for every terminal". Edit only the files A2 owns. When done, run
A2's checks and report the results.
```

---

## Wave A (2 terminals, offline)

### A1 Numbers tooling (~60 min)

**Owns:** `scripts/readme-report.js` (new), `scripts/check-numbers.js` (new), `test/readmeReport.test.js` (new), `test/checkNumbers.test.js` (new), `package.json` (the two scripts only).

**Do:**
- **`npm run report:readme`** regenerates the block between `<!-- results:start -->` and `<!-- results:end -->` in `README.md`, and nothing outside it. Sources, all committed: `results/ablation-2026-12-16/ablation.json` (retrieval rows, CIs, W/T/L, latencies, R2 and R3 answer rows), `results/2026-12-16-test-19ebdbff/summary.json` (R3 answers, `byType`), `results/2026-12-16-test-r2-judge4096/summary.json` (R2 answers). The block holds:
  1. the retrieval table (8 configs: hit@5, EvR@5, EvR@20, MRR@10, Δ EvR@5 vs R2 with CI and verdict, retrieval p50);
  2. the answer table (R2 vs R3: faithfulness, correctness, citation validity, gold cited, correct and false refusals, E2E p50/p95);
  3. a per-type table for R3 (n, hit@5, EvR@5 per question type), with a note that n per type is small;
  4. a "Source:" line naming each file and its run id.
  Deterministic: same inputs give byte-identical output (A4.1), numbers formatted as in `report.js`. Fails loudly when a marker is missing or a source file is absent, and never writes a partial block.
- **`npm run check:numbers`** extracts every result-like number from `README.md` outside fenced code blocks: decimals with 2–3 places (`0.601`), percentages (`87.5%`), signed deltas and CI bounds (`+0.066`, `[-0.066, 0.212]`), dollar amounts and ms/s latencies. Each must equal a value in the committed results files (formatted the same way), or be on a short, commented allow-list of non-result numbers (for example 1,000 characters, port 3000, k = 60, 20 papers). Prints each unmatched number with its README line; exit 1 if any.
- **Tests:** a fixture README plus fixture results under a temp dir. `report:readme` replaces only the block, a second run is a no-op, a missing marker or file fails with no write; `check:numbers` passes on a matching README, fails naming the line for an invented `0.999`, ignores code blocks and allow-listed numbers.

**Check:** `npx vitest run test/readmeReport.test.js test/checkNumbers.test.js`; `node --check` both scripts; a dry run on a scratch copy of the real README (A2 is still editing the real one): `report:readme` twice gives no diff the second time.

### A2 README rewrite, STATUS, CHANGELOG (~75 min)

**Owns:** `README.md`, `docs/STATUS.md`, `CHANGELOG.md` (new), `LICENSE` (new, per decision 1), `docs/SYSTEM_DESIGN.md` (§13 "Current state vs target" only).

**Do:**
- **`README.md`**, rewritten in the PRD's 12 sections, for a reviewer with 2 minutes:
  1. one-paragraph pitch, CI badge;
  2. screenshot (`docs/screenshot.png` if the owner added it, otherwise one plain line saying it is coming; no `{…}` placeholder);
  3. architecture: a mermaid diagram (ingest → index → hybrid search → rerank → answer with citations → API/page), a module table, the config surface (which `config.js` values and env overrides matter);
  4. quick start: prerequisites (Node 26, Ollama with the two model tags, a Qdrant free cluster, an OpenAI key for embeddings only), then `npm install`, `.env`, `npm run data:download`, `index --dry-run`, `index --yes` (dense and hybrid), `models:download`, `serve`;
  5. cost: the measured total (`spend_total_usd` from the committed summary; checked by `check:numbers`);
  6. results: the `<!-- results:start -->` / `<!-- results:end -->` markers with one line inside ("generated by `npm run report:readme`"); A1's script fills it in Wave B;
  7. "what each technique bought", 3–5 bullets, each naming its table row (e.g. reranker → hit@5 +0.167 vs R2; native hybrid → identical to app-side; dense alone is the best EvR@5; multi-query → slower, no gain). Wording follows the CIs: "no significant difference" wherever the CI includes 0;
  8. evaluation method: golden set (40 questions: types, 8 unanswerable, verbatim evidence, dev/test split, owner-reviewed), metrics, `n_ret` 24 / `n_gen` 30, paired bootstrap, the judge (`gemma4:12b`, different family from the generator, `num_ctx` 4096) and its caveats (looks lenient; not human-validated unless decision 3 was done), thresholds tuned on dev only;
  9. limitations: small test set (one question ≈ 0.042), single judge, soft refusals not detected, "gold cited" undercounts, 16 GB laptop memory pressure, fixed corpus;
  10. dataset and licensing: 20 pinned arXiv papers, no PDFs or extracted text in the repo, arXiv attribution, CC licences per PRD §7.4, the code licence;
  11. deployment preparation: the corpus-licensing choice for a public demo (PRD §7.4), Qdrant free-tier clusters can be suspended when idle (check the current policy), environment variables, binding to `0.0.0.0` only behind a reverse proxy with TLS and rate limiting, the one-at-a-time queue as a capacity limit;
  12. project structure and roadmap (deployment, TypeScript migration, PDF upload, the open eval issues).
  Plus a small **example Q&A**: 2 real R3 answers copied verbatim from `results/2026-12-16-test-19ebdbff/per_question.jsonl` (with their question ids), one answered with citations and one refused. Keep the existing "Run the web app" content inside section 4 or 12.
- **`docs/STATUS.md` finalised:** a short summary on top (each step: done, tag, headline numbers), then Done / Not done / Known issues. Move resolved items (old thresholds, the 0R re-judge, the judge `num_ctx` question) under "Resolved" and keep the open ones (soft refusals, gold-cited undercount, lenient judge, `undici` audit, unverified reserve titles, memory headroom).
- **`CHANGELOG.md`:** one entry per tag (`step-0` … `step-4`), from `git log --oneline` and STATUS; dated 2026-12-15/16.
- **`docs/SYSTEM_DESIGN.md` §13:** "current state vs target" brought up to date (Steps 1–3 built; what is still target only).

**Check:** `grep -nE '\{[A-Z_]+\}' README.md` prints nothing; every relative link in README points to a file that exists (a one-line `node` check); the results markers are present exactly once each; the mermaid block has balanced syntax (paste-test in the GitHub preview happens in Wave B).

---

## Wave B (coordinator)

1. Whole-project checks (CLAUDE.md "Closing a wave").
2. `npm run report:readme` twice; `git diff --stat README.md` after the second run is empty (A4.1).
3. `npm run check:numbers` passes (A4.2).
4. **A4.3 (owner's OK: arXiv download, ~1.5 min):** a clean copy (no `.cache`, no `data/pdfs`, no `.env`), then `npm ci`-equivalent (symlinked `node_modules`), `npm run data:download`, `npm run index -- --dry-run`: no errors, 0 API calls.
5. A4.4 grep; A4.5 judge caveat and licensing present; A4.6 typecheck, tests, CI green.
6. The owner reads the README and checks it on GitHub after the push (mermaid renders, links open, tables render).
7. Commit `docs: README and evaluation write-up`, tag `step-4`, push.

| # | Check |
|---|---|
| A4.1 | `report:readme` twice → no diff |
| A4.2 | `check:numbers` → every result number traced to a committed file |
| A4.3 | Clean-clone quick start through `index --dry-run` |
| A4.4 | No `{PLACEHOLDER}`; mermaid, links and tables render on GitHub |
| A4.5 | Judge caveat and licensing notes present |
| A4.6 | `npm test`, `npm run typecheck`, CI green |

## Optional A3 (only if the owner labels the spot-check CSV, decision 3)

**Owns:** `scripts/agreement.js` (new), `test/agreement.test.js` (new), `package.json` (`eval:agreement` only; coordinate with A1 by running after A1 lands). Reads the labelled `spotcheck.csv`, computes faithfulness and correctness agreement (% with a Wilson 95% CI) and Cohen's κ against the judge, and writes `results/<run>/agreement.json` for `report:readme` to include. PRD J7 gate: ≥ 80% and κ ≥ 0.6, else the README says the judge is not reliable enough.

## Not in Step 4

Recording a video, a blog post, deploying (PRD: owner tasks). The STRETCH `docs/EVALUATION.md` / `DEPLOYMENT.md` split and `public/results.html`.
