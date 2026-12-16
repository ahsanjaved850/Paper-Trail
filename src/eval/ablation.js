// The retrieval ablation table (PRD §8.2, §8.3; STEP2_PLAN B2). `npm run eval:ablation -- --split test [options]`
//
//   --split <dev|test>   required
//   --configs <ids>      comma list (default: R0,R1m,R2,R1q,R2n,R2-t,R3,R4, those pipeline.js defines)
//   --run-id <id>        the run folder holding the retrieve phase files (default: the same
//                        <date>-<split>-<hash> folder `npm run eval` picks, so its generate/judge runs land there too)
//   --out <name>         output folder under results/ (default ablation-<date>; ablation-<date>-dev for dev;
//                        a dry run adds -dry, so it never overwrites the real table)
//   --dry-run            run nothing: print the plan and render the table from the phase files that are already
//                        up to date (no Qdrant, no OpenAI, no reranker, no Ollama; no phase file is written)
//   --force              re-run retrieval even when a phase file is up to date
//
// Steps: golden gate (the same as `npm run eval`) → for each config, run the retrieve phase unless its phase
// file is up to date (same configHash, golden sha256 and split questions, no failed question) → results/<out>/ablation.json and
// results.md: one table with every config, n_ret, every MUST retrieval metric, paired-bootstrap CIs and
// wins/ties/losses against R2, refusals before the LLM, retrieval p50/p95 and reranker p50.
//
// Generation and judge rows (the ★ configs R2 and R3) are not run here. They come from the newest
// results/<runId>/summary.json whose config has the same configHash, split and golden sha256 (preferring one
// that has both a generation and a judge block), and the table names that run. Produce them with
// `npm run eval -- --split test --config R2,R3 --phase generate,judge --run-id <run>`.
//
// This process only retrieves: R3/R4 load the reranker (~2 GB, no unload method) and R4 calls qwen for its
// rewrites (qwen is unloaded after R4), so no generate or judge step ever runs beside them.

import fs from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {GOLDEN_VERSION, RESULTS_DIR} from "../config.js";
import {RETRIEVAL_CONFIGS, configHash, resolveConfig} from "../pipeline.js";
import {
    defaultRunId,
    goldenGate,
    loadCorpus,
    localDate,
    ollamaApi,
    readJson,
    readJsonlFile,
    rel,
    resolveAllEvidence,
    resolveRunId,
    runPaths,
    runRetrievePhase,
    summarizeRetrievePhase,
    usesRewriter,
    writeJson,
    writeJsonl,
} from "./run.js";
import {BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, CONFIG_LABELS, DELTA_METRICS, configsSection, listRuns, num, pairedBootstrap, parityLine, pct} from "./report.js";

/** @typedef {import("../types.js").GoldenItem} GoldenItem */

export const ABLATION_SCHEMA = "papertrail.eval.ablation/v1";
/** The configs of the Step 2 ablation, in table order (PRD §8.2). */
export const DEFAULT_ABLATION_CONFIGS = Object.freeze(["R0", "R1m", "R2", "R1q", "R2n", "R2-t", "R3", "R4"]);
export const BASELINE_CONFIG = "R2";
/** Retrieval metrics in the main table (PRD §14.2 MUST metrics). */
const MAIN_METRICS = Object.freeze(["hit@1", "hit@5", "evidence_recall@5", "evidence_recall@20", "mrr@10", "ndcg@10", "paper_hit@5"]);
/** The metric the main table carries the CI for (the primary metric). */
const PRIMARY_METRIC = "evidence_recall@5";

const USAGE = "Usage: npm run eval:ablation -- --split <dev|test> [--configs R0,R1m,R2,R1q,R2n,R2-t,R3,R4] [--run-id <id>] [--out <name>] [--dry-run] [--force]";

// ---------------------------------------------------------------------------------------------------------
// CLI arguments
// ---------------------------------------------------------------------------------------------------------

/**
 * @param {string[]} argv
 * @param {string[]} [defined] - Config ids pipeline.js defines (tests pass their own).
 */
export function parseArgs(argv, defined = Object.keys(RETRIEVAL_CONFIGS)) {
    const opts = {split: null, configs: null, runId: null, out: null, dryRun: false, force: false, help: false, notDefined: []};
    const value = (i) => {
        const v = argv[i];
        if (v === undefined || v.startsWith("--")) throw new Error(`${argv[i - 1]} needs a value. ${USAGE}`);
        return v;
    };
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        if (a === "--help" || a === "-h") opts.help = true;
        else if (a === "--split") opts.split = value(++i);
        else if (a === "--configs" || a === "--config") opts.configs = value(++i).split(",").map((s) => s.trim()).filter(Boolean);
        else if (a === "--run-id") opts.runId = value(++i);
        else if (a === "--out") opts.out = value(++i);
        else if (a === "--dry-run") opts.dryRun = true;
        else if (a === "--force") opts.force = true;
        else throw new Error(`Unknown argument "${a}". ${USAGE}`);
    }
    if (opts.help) return opts;
    if (!["dev", "test"].includes(opts.split)) throw new Error(`--split must be dev or test. ${USAGE}`);
    if (opts.dryRun && opts.force) throw new Error("--dry-run and --force cannot be combined: a dry run never retrieves.");
    if (opts.configs === null) {
        // Default list: the configs this pipeline defines; the rest are reported, not silently dropped.
        opts.notDefined = DEFAULT_ABLATION_CONFIGS.filter((id) => !defined.includes(id));
        opts.configs = DEFAULT_ABLATION_CONFIGS.filter((id) => defined.includes(id));
    } else {
        for (const id of opts.configs) {
            if (!defined.includes(id)) throw new Error(`Unknown config "${id}". Available: ${defined.join(", ")}.`);
        }
        if (new Set(opts.configs).size !== opts.configs.length) throw new Error("--configs lists a config twice.");
    }
    if (!opts.configs.includes(BASELINE_CONFIG)) throw new Error(`--configs must include the baseline ${BASELINE_CONFIG}: every delta is against it.`);
    if (opts.out !== null && !/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(opts.out)) throw new Error(`Invalid --out "${opts.out}": letters, digits, ".", "_" and "-" only.`);
    return opts;
}

// ---------------------------------------------------------------------------------------------------------
// Plan: which retrieve phases are up to date
// ---------------------------------------------------------------------------------------------------------

/**
 * Decide, per config, whether its retrieve phase file can be reused. Up to date = the phase file and meta
 * exist, the meta's configHash equals the config's current hash, it was scored against this golden file and
 * this split (the meta's split when recorded, and in any case exactly this split's question ids), and no
 * question failed.
 * @param {object} args
 * @param {string[]} args.configs
 * @param {Map<string, string>} args.expected - config id -> current configHash.
 * @param {ReturnType<typeof runPaths>} args.paths
 * @param {string} args.goldenSha
 * @param {string} args.split
 * @param {string[]} args.itemIds - The split's question ids.
 * @param {boolean} [args.force]
 * @returns {{ config: string, action: "run" | "skip", reason: string }[]}
 */
export function planAblation({configs, expected, paths, goldenSha, split, itemIds, force = false}) {
    const want = [...itemIds].sort().join(",");
    return configs.map((config) => {
        const meta = readJson(paths.phaseMeta("retrieve", config));
        const hash = expected.get(config);
        let reason = null;
        if (!meta || !fs.existsSync(paths.phaseFile("retrieve", config))) reason = "no retrieve phase file yet";
        else if (meta.configHash !== hash) reason = `configHash changed (${meta.configHash} → ${hash})`;
        else if (meta.golden_sha256 !== goldenSha) reason = "scored against another golden file";
        else if ((meta.split !== undefined && meta.split !== split) || readJsonlFile(paths.phaseFile("retrieve", config)).map((r) => r.id).sort().join(",") !== want) reason = `the phase file is for another split or question set (not the ${itemIds.length} ${split} questions)`;
        else if (meta.failed > 0) reason = `${meta.failed} question(s) failed last time`;
        if (reason === null && force) reason = "--force";
        return reason === null
            ? {config, action: /** @type {const} */ ("skip"), reason: `up to date (configHash ${hash}, finished ${meta.finished_at})`}
            : {config, action: /** @type {const} */ ("run"), reason};
    });
}

// ---------------------------------------------------------------------------------------------------------
// Generation and judge rows from other run folders
// ---------------------------------------------------------------------------------------------------------

/**
 * The run whose summary.json has this config with the same configHash, split and golden file, and a
 * generation or judge block: one with both is preferred, then the most recently judged (judge.ran_at, else
 * generation.ran_at; a later retrieve-only step in a folder does not make its older answers "newer").
 * @param {{ configId: string, configHash: string, goldenSha: string, split: string, resultsDir?: string }} args
 * @returns {{ runId: string, generation: any, judge: any } | null}
 */
export function findGenJudgeRun({configId, configHash: hash, goldenSha, split, resultsDir = RESULTS_DIR}) {
    const candidates = [];
    for (const {id} of listRuns(resultsDir)) {
        const s = readJson(path.join(resultsDir, id, "summary.json"));
        const c = s?.configs?.[configId];
        if (!c || c.config_hash !== hash || s.split !== split || s.golden?.sha256 !== goldenSha) continue;
        if (!c.generation && !c.judge) continue;
        candidates.push({runId: id, generation: c.generation ?? null, judge: c.judge ?? null, ranAt: c.judge?.ran_at ?? c.generation?.ran_at ?? ""});
    }
    candidates.sort((a, b) => Number(Boolean(b.generation && b.judge)) - Number(Boolean(a.generation && a.judge)) || String(b.ranAt).localeCompare(String(a.ranAt)));
    const best = candidates[0];
    return best ? {runId: best.runId, generation: best.generation, judge: best.judge} : null;
}

// ---------------------------------------------------------------------------------------------------------
// Build the table data
// ---------------------------------------------------------------------------------------------------------

/**
 * Everything the ablation table shows, from the retrieve phase files of `runId` and the summaries of the
 * runs holding the generation and judge rows. Reads files only.
 * @param {object} args
 * @param {GoldenItem[]} args.items - The split's questions.
 * @param {string} args.split
 * @param {string[]} args.configs
 * @param {Map<string, string>} args.expected - config id -> current configHash.
 * @param {string} args.runId - The run folder with the retrieve phase files.
 * @param {ReturnType<typeof runPaths>} args.paths
 * @param {{ sha256: string, path?: string, version?: string }} args.golden
 * @param {string} [args.resultsDir]
 * @param {string[]} [args.notDefined] - Default configs this pipeline lacks (listed, not silently dropped).
 * @param {string} [args.createdAt]
 */
export function buildAblation({items, split, configs, expected, runId, paths, golden, resultsDir = RESULTS_DIR, notDefined = [], createdAt = new Date().toISOString()}) {
    const plan = planAblation({configs, expected, paths, goldenSha: golden.sha256, split, itemIds: items.map((i) => i.id)});
    const answerableIds = items.filter((i) => i.answerable).map((i) => i.id);
    /** @type {Record<string, any>} */
    const out = {};
    const missing = [];
    /** @type {Map<string, Map<string, any>>} */
    const perQuestion = new Map();
    for (const step of plan) {
        if (step.action !== "skip") {
            missing.push({config: step.config, reason: step.reason});
            continue;
        }
        const meta = readJson(paths.phaseMeta("retrieve", step.config));
        const records = new Map(readJsonlFile(paths.phaseFile("retrieve", step.config)).map((r) => [r.id, r]));
        perQuestion.set(step.config, records);
        out[step.config] = {
            config: meta.config,
            config_hash: meta.configHash,
            retrieval: summarizeRetrievePhase(items, records, meta),
            deltas: null,
            generation: null,
            judge: null,
            gen_judge_run: null,
        };
    }

    const base = perQuestion.get(BASELINE_CONFIG);
    for (const [id, c] of Object.entries(out)) {
        if (id === BASELINE_CONFIG || !base) continue;
        const cand = perQuestion.get(id);
        const ids = answerableIds.filter((q) => base.get(q)?.status === "ok" && cand.get(q)?.status === "ok" && base.get(q).metrics && cand.get(q).metrics);
        c.deltas = Object.fromEntries(DELTA_METRICS.map((m) => {
            const b = pairedBootstrap(ids.map((q) => cand.get(q).metrics[m] - base.get(q).metrics[m]));
            return [m, {...b, verdict: verdictOf(b)}];
        }));
    }

    for (const [id, c] of Object.entries(out)) {
        const found = findGenJudgeRun({configId: id, configHash: c.config_hash, goldenSha: golden.sha256, split, resultsDir});
        if (!found) continue;
        c.generation = found.generation;
        c.judge = found.judge;
        c.gen_judge_run = found.runId;
    }

    // Rows compare only under one judge: model, digest, prompt version and options.
    const judgeCtx = [...new Set(Object.values(out).filter((c) => c.judge).map((c) => JSON.stringify({model: c.judge.model ?? null, digest: c.judge.digest ?? null, prompt: c.judge.prompt_version ?? null, options: c.judge.options ?? null})))];
    return {
        schema: ABLATION_SCHEMA,
        split,
        run_id: runId,
        created_at: createdAt,
        n_ret: answerableIds.length,
        n_gen: items.length,
        golden: {version: golden.version ?? GOLDEN_VERSION, path: golden.path ?? null, sha256: golden.sha256},
        baseline: BASELINE_CONFIG,
        bootstrap: {resamples: BOOTSTRAP_RESAMPLES, seed: BOOTSTRAP_SEED, ci: 0.95},
        configs: out,
        missing,
        not_defined: notDefined,
        judge_settings_differ: judgeCtx.length > 1,
    };
}

/** "better than R2" / "worse than R2" only when the 95% CI excludes 0 (PRD §8.3). */
export function verdictOf(b) {
    if (b.lo === null || b.hi === null) return "n/a";
    if (b.lo > 0) return `better than ${BASELINE_CONFIG}`;
    if (b.hi < 0) return `worse than ${BASELINE_CONFIG}`;
    return "no significant difference";
}

// ---------------------------------------------------------------------------------------------------------
// Render results.md
// ---------------------------------------------------------------------------------------------------------

/** @param {string[]} cells */
function row(cells) {
    return `| ${cells.join(" | ")} |`;
}

/** @param {string[]} headers @param {string[][]} rows */
function table(headers, rows) {
    return [row(headers), row(headers.map(() => "---")), ...rows.map(row)].join("\n");
}

/** Signed delta with 3 decimals. */
function signed(x) {
    return x === null || x === undefined || !Number.isFinite(x) ? "n/a" : `${x >= 0 ? "+" : ""}${x.toFixed(3)}`;
}

/** ms p50 / p95, or "—". */
function msPair(x) {
    return x ? `${num(x.p50, 0)} / ${num(x.p95, 0)}` : "—";
}

/**
 * Render results.md for an ablation built by buildAblation().
 * @param {ReturnType<typeof buildAblation>} a
 * @returns {string}
 */
export function renderAblation(a) {
    const ids = Object.keys(a.configs);
    const label = (id) => CONFIG_LABELS[id] ?? id;
    const lines = [];
    lines.push(`# Retrieval ablation: ${a.split} split`, "");
    lines.push(`Generated by \`npm run eval:ablation\` from the retrieve phase files of run \`${a.run_id}\` (${a.created_at}). Split **${a.split}**: **n_ret = ${a.n_ret}** answerable questions (retrieval metrics), **n_gen = ${a.n_gen}** questions in all (answer metrics). Golden set ${a.golden.version}, sha256 \`${a.golden.sha256}\`. Every number comes from the phase files and summaries named here, never typed by hand.`, "");
    lines.push(`Deltas are config − ${a.baseline} per question, paired bootstrap with ${a.bootstrap.resamples.toLocaleString("en-US")} resamples (seed ${a.bootstrap.seed}), 95% percentile CI. A config is "better" or "worse" than ${a.baseline} only when the CI excludes 0; otherwise "no significant difference". With n_ret = ${a.n_ret}, one question moves a rate by about ${num(1 / Math.max(1, a.n_ret), 3)}.`, "");
    if (a.missing.length) {
        lines.push(`**Not in the table** (no up-to-date retrieve phase file in \`${a.run_id}\`): ${a.missing.map((m) => `${m.config} (${m.reason})`).join("; ")}. Run \`npm run eval:ablation -- --split ${a.split}\` without --dry-run.`, "");
    }
    if (a.not_defined.length) lines.push(`Configs of the default list that this pipeline.js does not define, so not run: ${a.not_defined.join(", ")}.`, "");

    lines.push(configsSection(a));

    lines.push("## Retrieval", "");
    const mainRows = ids.map((id) => {
        const c = a.configs[id];
        const m = c.retrieval.overall ?? {};
        const d = c.deltas?.[PRIMARY_METRIC];
        const r = c.retrieval.refused_before_llm;
        return [
            label(id),
            String(c.retrieval.n_ret),
            ...MAIN_METRICS.map((k) => num(m[k])),
            id === a.baseline ? "baseline" : d ? `${signed(d.mean)} [${num(d.lo)}, ${num(d.hi)}]` : "n/a",
            id === a.baseline ? "—" : d ? `${d.wins} / ${d.ties} / ${d.losses}` : "n/a",
            id === a.baseline ? "—" : d ? d.verdict : "n/a",
            `${r.answerable} / ${r.unanswerable} of ${r.unanswerable_total}`,
            msPair(c.retrieval.latency_ms),
            c.retrieval.rerank_ms ? num(c.retrieval.rerank_ms.p50, 0) : "—",
            String(c.retrieval.n_errors),
        ];
    });
    lines.push(table(["Config", "n_ret", "hit@1", "hit@5", "EvR@5", "EvR@20", "MRR@10", "nDCG@10", "paper hit@5", `Δ EvR@5 vs ${a.baseline} [95% CI]`, "W / T / L", "Verdict", "Refused before LLM: answerable / unanswerable", "Retr. p50 / p95 (ms)", "Rerank p50 (ms)", "Errors"], mainRows), "");
    lines.push("EvR = evidence recall, the primary metric. Retrieval latency = query embedding (cached) + search + rerank + rewrite, from the eval run itself (model loads excluded). A question refused before the LLM is scored on an empty list.", "");
    const parity = parityLine(a);
    if (parity) lines.push(parity, "");

    const deltaRows = ids.filter((id) => a.configs[id].deltas).flatMap((id) => DELTA_METRICS.map((m) => {
        const d = a.configs[id].deltas[m];
        return [id, m, String(d.n), signed(d.mean), `[${num(d.lo)}, ${num(d.hi)}]`, `${d.wins} / ${d.ties} / ${d.losses}`, d.verdict];
    }));
    if (deltaRows.length) {
        lines.push(`## Deltas against ${a.baseline}, every metric`, "");
        lines.push(table(["Config", "Metric", "n", "Mean Δ", "95% CI", "W / T / L", "Verdict"], deltaRows), "");
    }

    const answered = ids.filter((id) => a.configs[id].generation || a.configs[id].judge);
    lines.push("## Answers (★ configs)", "");
    if (answered.length === 0) {
        lines.push(`No generation or judge results yet for these configHashes. Run \`npm run eval -- --split ${a.split} --config R2,R3 --phase generate,judge --run-id ${a.run_id}\` after the retrieve phases.`, "");
    } else {
        const ansRows = answered.map((id) => {
            const c = a.configs[id];
            const g = c.generation;
            const j = c.judge;
            return [
                label(id),
                g ? String(g.n_gen) : "—",
                j ? num(j.faithfulness) : "—",
                j ? pct(j.fully_faithful_rate) : "—",
                j ? num(j.correctness) : "—",
                g ? pct(g.citation_validity) : "—",
                g ? pct(g.gold_cited_rate) : "—",
                g ? pct(g.correct_refusal_rate) : "—",
                g ? pct(g.false_refusal_rate) : "—",
                g ? `${g.llm_calls} / ${g.refusals_without_llm}` : "—",
                g ? `${num(g.e2e_ms.p50 / 1000, 1)} / ${num(g.e2e_ms.p95 / 1000, 1)}` : "—",
                j ? String(j.judge_error_count) : "—",
                j ? `\`${j.model ?? "?"}\` (${String(j.digest ?? "?").slice(0, 12)}), ${j.prompt_version ?? "?"}, num_ctx ${j.options?.num_ctx ?? "?"}` : "—",
                `\`${c.gen_judge_run}\``,
            ];
        });
        lines.push(table(["Config", "n_gen", "Faithfulness", "Fully faithful", "Correctness", "Citation validity", "Gold cited", "Correct refusal", "False refusal", "LLM calls / refused before LLM", "E2E p50 / p95 (s)", "judge_error", "Judge (digest), prompt, num_ctx", "From run"], ansRows), "");
        lines.push("Answer rows come from the newest run whose summary has the same configHash, split and golden file. The judge is local and not yet human-validated, so only relative comparisons are claimed.", "");
        if (a.judge_settings_differ) lines.push("**WARNING: the judge (model, digest, prompt version or options) differs between these rows**, so their judge metrics do not compare. Re-judge so every row uses the same judge.", "");
        const pending = ["R2", "R3"].filter((id) => a.configs[id] && !a.configs[id].judge);
        if (pending.length) lines.push(`Still without judge results: ${pending.join(", ")}.`, "");
    }

    lines.push("## Reproducibility", "");
    lines.push(table(["Config", "configHash", "Retrieve phase finished", "Query embeddings new / cached tokens", "Embed $"], ids.map((id) => {
        const c = a.configs[id];
        const e = c.retrieval.embed ?? {};
        const dense = (c.config?.retrievers ?? []).includes("dense");
        return [id, `\`${c.config_hash}\``, c.retrieval.ran_at ?? "?", dense ? `${e.new_tokens ?? 0} / ${e.cached_tokens ?? 0}` : "—", dense ? `$${num(e.ledger?.usd ?? 0, 6)}` : "—"];
    })), "");
    return lines.join("\n");
}

// ---------------------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------------------

/**
 * @param {string[]} argv
 * @param {{ resultsDir?: string, log?: (msg: string) => void, gate?: () => ReturnType<typeof goldenGate> }} [opts] -
 *   `gate` defaults to the real goldenGate (needs data/text/); tests pass a stand-in so they run in a fresh clone.
 */
export async function main(argv, {resultsDir = RESULTS_DIR, log = console.log, gate = goldenGate} = {}) {
    const opts = parseArgs(argv);
    if (opts.help) {
        log(`${USAGE}\n\nConfigs this pipeline defines: ${Object.keys(RETRIEVAL_CONFIGS).join(", ")}.`);
        return 0;
    }
    if (opts.notDefined.length) log(`ablation: not defined by this pipeline.js, skipped: ${opts.notDefined.join(", ")}`);
    const golden = gate();
    const items = golden.items.filter((i) => i.split === opts.split);
    log(`ablation: golden ${golden.path} PASS, sha256 ${golden.sha256.slice(0, 12)}…; ${items.length} ${opts.split} questions (${items.filter((i) => i.answerable).length} answerable)`);
    const runId = opts.runId ?? resolveRunId(defaultRunId({date: localDate(), split: opts.split, goldenSha: golden.sha256}), resultsDir);
    const paths = runPaths(runId, resultsDir);
    const expected = new Map(opts.configs.map((id) => [id, configHash(resolveConfig(id))]));
    const plan = planAblation({configs: opts.configs, expected, paths, goldenSha: golden.sha256, split: opts.split, itemIds: items.map((i) => i.id), force: opts.force});
    log(`ablation: retrieve phase files in ${rel(paths.dir)}/`);
    for (const p of plan) log(`  ${p.config.padEnd(5)} ${p.action === "skip" ? "skip" : opts.dryRun ? "would run" : "run "}  ${p.reason}`);

    const toRun = plan.filter((p) => p.action === "run");
    if (!opts.dryRun && toRun.length) {
        log("ablation: loading the corpus…");
        const corpus = await loadCorpus();
        const evidence = resolveAllEvidence(items, corpus);
        const api = ollamaApi();
        for (const {config} of toRun) {
            const cfg = resolveConfig(config);
            log(`ablation: retrieve ${config} (configHash ${configHash(cfg)})`);
            let phase;
            try {
                phase = await runRetrievePhase({cfg, items, corpus, evidence, goldenSha: golden.sha256, log});
            } finally {
                if (usesRewriter(cfg)) await api.unload(cfg.chatModel).catch(() => {});
            }
            writeJsonl(paths.phaseFile("retrieve", config), phase.records);
            writeJson(paths.phaseMeta("retrieve", config), phase.meta);
            log(`  ${phase.records.length - phase.meta.failed}/${phase.records.length} retrieved${phase.meta.embed.ledger ? `; query embeddings $${phase.meta.embed.ledger.usd.toFixed(6)}` : ""}`);
        }
    }

    const ablation = buildAblation({items, split: opts.split, configs: opts.configs, expected, runId, paths, golden, resultsDir, notDefined: opts.notDefined});
    // A dry run never overwrites the real table: it writes to its own folder unless --out says otherwise.
    const outName = opts.out ?? `ablation-${localDate()}${opts.split === "dev" ? "-dev" : ""}${opts.dryRun ? "-dry" : ""}`;
    const outDir = path.join(resultsDir, outName);
    writeJson(path.join(outDir, "ablation.json"), ablation);
    fs.writeFileSync(path.join(outDir, "results.md"), renderAblation(ablation) + "\n");
    log(`ablation: wrote ${rel(path.join(outDir, "results.md"))} (${Object.keys(ablation.configs).length} configs in the table${ablation.missing.length ? `, missing ${ablation.missing.map((m) => m.config).join(", ")}` : ""})`);
    return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    main(process.argv.slice(2)).then((code) => {
        process.exitCode = code;
    }, (err) => {
        console.error(`ablation failed: ${err instanceof Error ? err.message : String(err)}`);
        process.exitCode = 1;
    });
}
