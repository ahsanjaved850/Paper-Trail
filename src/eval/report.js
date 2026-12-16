// Render results/<runId>/results.md from summary.json and per_question.jsonl (PRD §14.5).
// `npm run report [-- --run <runId> | --all]`
//
// Default: the run whose summary.json was updated last. Every number comes from the generated files, never
// typed by hand. Every table states n_ret and n_gen. Deltas against the R2 baseline use a paired bootstrap
// (10,000 resamples of questions, fixed seed) with a 95% percentile CI; "improved" only when the CI
// excludes 0 (PRD §8.3).

import fs from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {RESULTS_DIR} from "../config.js";

export const BOOTSTRAP_RESAMPLES = 10_000;
export const BOOTSTRAP_SEED = 20261216;
export const DELTA_METRICS = Object.freeze(["hit@5", "evidence_recall@5", "evidence_recall@20", "mrr@10", "ndcg@10"]);
export const CONFIG_LABELS = Object.freeze({
    R0: "R0 dense",
    R1m: "R1m BM25 (in-memory)",
    R2: "R2 baseline (dense + BM25, RRF)",
    R1q: "R1q Qdrant sparse",
    R2n: "R2n native hybrid",
    "R2-t": "R2-t native hybrid, no thresholds",
    R3: "R3 hybrid + reranker",
    R4: "R4 multi-query + reranker",
});
/** What each config changes, one factor at a time (PRD §8.2). */
export const CONFIG_CHANGES = Object.freeze({
    R0: "R2 without BM25: dense retrieval only",
    R1m: "R2 without dense: in-memory BM25 only",
    R2: "Baseline: dense top 20 + in-memory BM25 top 20, app-side RRF",
    R1q: "R1m with Qdrant sparse vectors (BM25-TF, server-side IDF) instead of in-memory BM25: parity check",
    R2n: "R2 with fusion moved into Qdrant (dense + sparse prefetch, server-side RRF): parity check",
    "R2-t": "R2n with both score thresholds off: abstention gain vs answerable-recall loss",
    R3: "R2n + cross-encoder reranker on the fused top 20, re-sorted by rerank score; top 5 to the LLM",
    R4: "R3 over the question plus rewrites from the answer model, fused by RRF before reranking",
});

/** A score threshold: "off" when the config sends none (null), else the number. */
export function threshold(x, digits) {
    return x === null ? "off" : num(x, digits);
}

/** "model:dtype, top N, min x", or "—" for a config without a reranker. */
function rerankerCell(cfg) {
    if (!cfg?.reranker) return "—";
    return `\`${cfg.reranker.model}:${cfg.reranker.dtype}\`, top ${cfg.rerankTopN ?? "?"}, min ${threshold(cfg.rerankMinScore ?? null, 2)}`;
}

// ---------------------------------------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------------------------------------

/** 0.xxx, or "n/a" for null/undefined. */
export function num(x, digits = 3) {
    return x === null || x === undefined || !Number.isFinite(x) ? "n/a" : Number(x).toFixed(digits);
}

/** xx.x %, or "n/a". */
export function pct(x, digits = 1) {
    return x === null || x === undefined || !Number.isFinite(x) ? "n/a" : `${(x * 100).toFixed(digits)}%`;
}

/** @param {string[]} cells */
function row(cells) {
    return `| ${cells.join(" | ")} |`;
}

/** @param {string[]} headers */
function table(headers, rows) {
    return [row(headers), row(headers.map(() => "---")), ...rows.map(row)].join("\n");
}

// ---------------------------------------------------------------------------------------------------------
// Paired bootstrap
// ---------------------------------------------------------------------------------------------------------

/** Small seeded PRNG (mulberry32), so the CIs are reproducible. */
export function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/**
 * Paired bootstrap of the mean difference (candidate − baseline) over questions.
 * @param {number[]} diffs - Per-question differences, paired.
 * @param {{ resamples?: number, seed?: number }} [opts]
 * @returns {{ n: number, mean: number | null, lo: number | null, hi: number | null, wins: number, ties: number, losses: number }}
 */
export function pairedBootstrap(diffs, {resamples = BOOTSTRAP_RESAMPLES, seed = BOOTSTRAP_SEED} = {}) {
    const n = diffs.length;
    const wins = diffs.filter((d) => d > 1e-12).length;
    const losses = diffs.filter((d) => d < -1e-12).length;
    if (n === 0) return {n, mean: null, lo: null, hi: null, wins, ties: 0, losses};
    const rand = mulberry32(seed);
    const means = new Float64Array(resamples);
    for (let b = 0; b < resamples; b++) {
        let s = 0;
        for (let i = 0; i < n; i++) s += diffs[Math.floor(rand() * n)];
        means[b] = s / n;
    }
    means.sort();
    const at = (q) => means[Math.min(resamples - 1, Math.max(0, Math.floor(q * resamples)))];
    return {n, mean: diffs.reduce((a, b) => a + b, 0) / n, lo: at(0.025), hi: at(0.975), wins, ties: n - wins - losses, losses};
}

// ---------------------------------------------------------------------------------------------------------
// Sections
// ---------------------------------------------------------------------------------------------------------

function header(s) {
    const v = s.golden.validation;
    return [
        `# Eval results: ${s.run_id}`,
        "",
        `Generated by \`npm run report\` from \`summary.json\` (updated ${s.updated_at}). Split **${s.split}**: **n_ret = ${s.n_ret}** answerable questions (retrieval metrics), **n_gen = ${s.n_gen}** questions in all (generation metrics, refusals included).`,
        "",
        `Golden set ${s.golden.version} (\`${s.golden.path}\`, sha256 \`${s.golden.sha256}\`): validation ${v.ok ? "PASS" : "FAIL"} (${v.mode} mode, ${v.stats?.reviewed}/${v.stats?.total} reviewed, minimum ${v.min_reviewed}, ${v.warnings} warning(s)).`,
        "",
    ].join("\n");
}

function mainTable(s) {
    const rows = Object.entries(s.configs).map(([id, c]) => {
        const m = c.retrieval.overall ?? {};
        const g = c.generation;
        const j = c.judge;
        const e = c.retrieval.embed ?? {};
        const embedTok = c.config.retrievers.includes("dense") ? `${e.new_tokens ?? 0} / ${e.cached_tokens ?? 0}` : "—";
        const embedUsd = c.config.retrievers.includes("dense") ? `$${num(e.ledger?.usd ?? 0, 6)}` : "—";
        return [
            CONFIG_LABELS[id] ?? id,
            num(m["hit@1"]), num(m["hit@5"]), num(m["evidence_recall@5"]), num(m["evidence_recall@20"]), num(m["mrr@10"]), num(m["ndcg@10"]),
            j ? num(j.faithfulness) : "—",
            j ? num(j.correctness) : "—",
            g ? pct(g.correct_refusal_rate) : "—",
            g ? pct(g.false_refusal_rate) : "—",
            `${num(c.retrieval.latency_ms.p50, 0)} / ${num(c.retrieval.latency_ms.p95, 0)}`,
            c.retrieval.rerank_ms ? num(c.retrieval.rerank_ms.p50, 0) : "—",
            g ? `${num(g.e2e_ms.p50 / 1000, 1)} / ${num(g.e2e_ms.p95 / 1000, 1)}` : "—",
            g ? num(g.prompt_tokens_mean, 0) : "—",
            g ? num(g.output_tokens_mean, 0) : "—",
            embedTok,
            embedUsd,
        ];
    });
    return [
        "## Results",
        "",
        `n_ret = ${s.n_ret}, n_gen = ${s.n_gen}. Retrieval metrics are macro-averaged over the answerable questions on the ${Object.values(s.configs)[0]?.config?.evalTopK ?? 20}-long ranked list; only the top ${Object.values(s.configs)[0]?.config?.finalTopK ?? 5} go to the LLM. Faithfulness and correctness come from the local judge (below); "—" means the config was not generated or judged (PRD §8.2: the ★ configs are R2 and R3).`,
        "",
        table(["Config", "hit@1", "hit@5", "EvRecall@5", "EvRecall@20", "MRR@10", "nDCG@10", "Faithful.", "Correct.", "Correct refusal", "False refusal", "Retr. p50/p95 (ms)", "Rerank p50 (ms)", "E2E p50/p95 (s)", "Prompt tok (avg)", "Output tok (avg)", "Embed tok new / cached", "Embed $"], rows),
        "",
        "Latency here comes from the eval run itself, not the dedicated latency pass (PRD §14.7): retrieval = query embedding (cached after its first run) + search + rerank + rewrite (reranker model load excluded); E2E = retrieval + Ollama time without model load; cached answers keep their originally measured time.",
        "",
    ].join("\n");
}

function retrievalTable(s) {
    const ks = [1, 5, 10, 20];
    const headers = ["Config", "n_ret", ...ks.map((k) => `hit@${k}`), ...ks.map((k) => `EvR@${k}`), "MRR@10", "nDCG@10", "paper hit@5", "errors"];
    const rows = Object.entries(s.configs).map(([id, c]) => {
        const m = c.retrieval.overall ?? {};
        return [id, String(c.retrieval.n_ret), ...ks.map((k) => num(m[`hit@${k}`])), ...ks.map((k) => num(m[`evidence_recall@${k}`])), num(m["mrr@10"]), num(m["ndcg@10"]), num(m["paper_hit@5"]), String(c.retrieval.n_errors)];
    });
    return ["## Retrieval metrics (all cut-offs)", "", `EvR = evidence recall (primary metric). n_ret = ${s.n_ret}.`, "", table(headers, rows), ""].join("\n");
}

function deltaSection(s, perQuestion) {
    if (!s.configs.R2) return "";
    const others = Object.keys(s.configs).filter((id) => id !== "R2");
    if (others.length === 0) return "";
    const metricsOf = (cfg) => new Map(perQuestion.filter((q) => q.config === cfg && q.answerable && q.retrieval?.status === "ok").map((q) => [q.id, q.retrieval.metrics]));
    const base = metricsOf("R2");
    const rows = [];
    for (const id of others) {
        const cand = metricsOf(id);
        const ids = [...base.keys()].filter((q) => cand.has(q));
        for (const metric of DELTA_METRICS) {
            const b = pairedBootstrap(ids.map((q) => cand.get(q)[metric] - base.get(q)[metric]));
            const verdict = b.lo === null ? "n/a" : b.lo > 0 ? "better than R2" : b.hi < 0 ? "worse than R2" : "no clear difference";
            rows.push([id, metric, String(b.n), num(b.mean), `[${num(b.lo)}, ${num(b.hi)}]`, `${b.wins} / ${b.ties} / ${b.losses}`, verdict]);
        }
    }
    return [
        "## Deltas against R2 (paired bootstrap)",
        "",
        `Per-question difference (config − R2) over the n_ret = ${s.n_ret} answerable questions; ${BOOTSTRAP_RESAMPLES.toLocaleString("en-US")} resamples, seed ${BOOTSTRAP_SEED}, 95% percentile CI. A difference counts only when the CI excludes 0. With n_ret ≈ ${s.n_ret}, one question moves a rate by about ${num(1 / Math.max(1, s.n_ret), 3)}.`,
        "",
        table(["Config", "Metric", "n", "Mean Δ", "95% CI", "W / T / L", "Verdict"], rows),
        "",
    ].join("\n");
}

function byTypeSection(s) {
    const parts = ["## By question type", "", "Secondary breakdown; no conclusions from cells with fewer than 5 questions (marked *).", ""];
    const types = [...new Set(Object.values(s.configs).flatMap((c) => Object.keys(c.retrieval.byType ?? {})))].sort();
    const headers = ["Type", "n", ...Object.keys(s.configs).flatMap((id) => [`${id} hit@5`, `${id} EvR@5`, `${id} EvR@20`])];
    const rows = types.map((t) => {
        const n = Object.values(s.configs)[0].retrieval.byType?.[t]?.n ?? 0;
        return [n < 5 ? `${t}*` : t, String(n), ...Object.values(s.configs).flatMap((c) => {
            const m = c.retrieval.byType?.[t]?.metrics ?? {};
            return [num(m["hit@5"]), num(m["evidence_recall@5"]), num(m["evidence_recall@20"])];
        })];
    });
    parts.push(table(headers, rows), "");
    return parts.join("\n");
}

/**
 * "What each config changes" (STEP2_PLAN B2): one row per config in the run.
 * @param {any} s - summary.json (or the ablation summary, same `configs` shape).
 */
export function configsSection(s) {
    const rows = Object.entries(s.configs).map(([id, c]) => {
        const k = c.config ?? {};
        const used = k.retrievers ?? [];
        const dense = used.includes("dense") ? threshold(k.denseScoreThreshold ?? null, 2) : "—";
        const keyword = used.includes("bm25") || used.includes("sparse") ? threshold(k.bm25MinScore ?? null, 1) : "—";
        return [
            id,
            CONFIG_CHANGES[id] ?? k.description ?? "—",
            used.join(" + "),
            k.fusion ?? "—",
            `${dense} / ${keyword}`,
            rerankerCell(k),
            k.multiQueryN ? `${k.multiQueryN} rewrites (${k.rewritePromptVersion ?? "?"})` : "—",
            k.collection ? `\`${k.collection.replace(/^.*__/, "…__")}\`` : "—",
        ];
    });
    return [
        "## Configs",
        "",
        "What each config changes (one factor at a time, PRD §8.2). Thresholds: dense min cosine / BM25 (or sparse) min score; \"off\" sends none.",
        "",
        table(["Config", "What it changes", "Retrievers", "Fusion", "Thresholds", "Reranker", "Multi-query", "Collection"], rows),
        "",
    ].join("\n");
}

/**
 * A2.3: R1m vs R1q hit@5 (in-memory BM25 against Qdrant's sparse vectors). Empty when either is missing.
 * @param {any} s
 */
export function parityLine(s) {
    const a = s.configs?.R1m?.retrieval?.overall?.["hit@5"];
    const b = s.configs?.R1q?.retrieval?.overall?.["hit@5"];
    if (typeof a !== "number" || typeof b !== "number") return "";
    const gap = Math.abs(a - b) * 100;
    const ok = gap <= 5 + 1e-9;
    return `**A2.3 parity:** R1m hit@5 ${num(a)} vs R1q hit@5 ${num(b)}: ${gap.toFixed(1)} points apart, ${ok ? "within 5 points (pass)" : "MORE than 5 points: explain the difference in docs/STATUS.md"}.`;
}

function thresholdSection(s) {
    const rows = Object.entries(s.configs).map(([id, c]) => {
        const r = c.retrieval.refused_before_llm;
        const byRule = r.by_rule ? `${r.by_rule.thresholds} / ${r.by_rule.rerank_min_score}` : `${r.answerable + r.unanswerable} / 0`;
        return [id, threshold(c.config.denseScoreThreshold ?? null, 2), threshold(c.config.bm25MinScore ?? null, 1), c.config.reranker ? threshold(c.config.rerankMinScore ?? null, 2) : "—", `${r.answerable} / ${s.n_ret}`, `${r.unanswerable} / ${r.unanswerable_total}`, byRule];
    });
    return [
        "## Refusals decided before the LLM",
        "",
        "Questions the pipeline refuses without calling the LLM: no chunk passed the retrievers' thresholds, or (R3/R4) the top rerank score is below RERANK_MIN_SCORE (raw logit). Retrieval metrics score such a question on an empty list.",
        "",
        table(["Config", "Dense min cosine", "BM25 min score", "Rerank min (logit)", "Answerable refused (bad)", "Unanswerable refused (good)", "By rule: thresholds / rerank"], rows),
        "",
    ].join("\n");
}

function generationSection(s) {
    const gens = Object.entries(s.configs).filter(([, c]) => c.generation);
    if (gens.length === 0) return "";
    const rows = gens.map(([id, c]) => {
        const g = c.generation;
        return [
            id, String(g.n_gen), String(g.n_failed),
            pct(g.citation_validity), pct(g.citation_presence), pct(g.gold_cited_rate),
            pct(g.correct_refusal_rate), pct(g.false_refusal_rate),
            `${pct(g.false_refusal_retrieval_rate)} / ${pct(g.false_refusal_generator_rate)}`,
            `${num(g.answer_tokens_mean, 0)} / ${num(g.answer_tokens_median, 0)}`,
            `${g.llm_calls} / ${g.refusals_without_llm}`,
            String(g.counts.invalid_citations),
        ];
    });
    const failures = gens.flatMap(([id, c]) => c.generation.failures.map((f) => `- ${id} ${f.id}: ${f.error}`));
    return [
        "## Generation: deterministic checks",
        "",
        `Answer model \`${gens[0][1].generation.model}\` (digest \`${(gens[0][1].generation.digest ?? "unknown").slice(0, 12)}\`), prompt ${s.prompts.answer}, temperature 0, seed 42. n_gen counts answers that were produced; failed items are listed and left out. Answers replay the stored retrieval (${gens.map(([id, c]) => `${id}: ${c.generation.replay === "contract" ? "ask() with the stored retrieve() result" : "replay Qdrant client"}`).join("; ")}), so generation never re-queries Qdrant or reruns the reranker.`,
        "",
        table(["Config", "n_gen", "Failed", "Citation validity", "Citation presence", "Gold cited", "Correct refusal", "False refusal", "False refusal: retrieval / generator", "Answer tok mean / median", "LLM calls / refusals without LLM", "Invalid citations stripped"], rows),
        "",
        ...(failures.length ? ["Failed items:", "", ...failures, ""] : []),
    ].join("\n");
}

function memoryLine(m) {
    if (!m) return "not recorded";
    return `worst **${m.worst}** over ${m.samples} samples every ${m.interval_s} s (green ${m.levels.green}, yellow ${m.levels.yellow}, red ${m.levels.red}); free memory min ${m.free_pct_min}%, median ${num(m.free_pct_median, 0)}%; swap used ${m.swap_used_mb ? `${num(m.swap_used_mb.start, 0)} → max ${num(m.swap_used_mb.max, 0)} → ${num(m.swap_used_mb.end, 0)} MB` : "n/a"}`;
}

function judgeSection(s) {
    const judged = Object.entries(s.configs).filter(([, c]) => c.judge);
    if (judged.length === 0) return "";
    const rows = judged.map(([id, c]) => {
        const j = c.judge;
        return [id, num(j.faithfulness), pct(j.fully_faithful_rate), String(j.n_faithfulness), num(j.relevance_mean, 2), num(j.correctness), String(j.n_correctness), String(j.judge_error_count), String(j.judge_refusals)];
    });
    const lines = [
        "## Judge metrics",
        "",
        `Judge \`${judged[0][1].judge.model}\` (digest \`${(judged[0][1].judge.digest ?? "unknown").slice(0, 12)}\`), prompt ${judged[0][1].judge.prompt_version}, temperature ${judged[0][1].judge.options?.temperature}, seed ${judged[0][1].judge.options?.seed}, num_ctx ${judged[0][1].judge.options?.num_ctx}: a different model family from the answer model, and larger. Faithfulness = supported / total claims over judged non-refusals; correctness = (present + 0.5 · partially) / key facts over answerable questions (a refusal scores 0; any contradiction scores 0). A judge failure is \`judge_error\`: left out of its metric and counted, never scored as 0. Not yet human-validated or canary-tested, so only relative comparisons are claimed.`,
        "",
        table(["Config", "Faithfulness", "Fully faithful", "n (faithfulness)", "Relevance (0–2)", "Correctness", "n (correctness)", "judge_error", "Judge saw a refusal"], rows),
        "",
    ];
    for (const [id, c] of judged) {
        const by = c.judge.judge_errors.by_reason;
        if (c.judge.judge_error_count) lines.push(`${id} judge errors by reason: faithfulness ${JSON.stringify(by.faithfulness)}, correctness ${JSON.stringify(by.correctness)}.`, "");
        lines.push(`Memory pressure during the ${id} judge phase: ${memoryLine(c.judge.memory)}.`, "");
        if (c.generation) lines.push(`Memory pressure during the ${id} generate phase: ${memoryLine(c.generation.memory)}.`, "");
    }
    return lines.join("\n");
}

function perQuestionSection(s, perQuestion) {
    const gens = Object.keys(s.configs).filter((id) => s.configs[id].generation);
    if (gens.length === 0) return "";
    const parts = ["## Per question", ""];
    for (const id of gens) {
        const rows = perQuestion.filter((q) => q.config === id).map((q) => {
            const r = q.retrieval;
            const g = q.generation;
            const j = q.judge;
            const firstRel = r?.ranked?.findIndex((x) => x.g > 0);
            return [
                q.id, q.type, q.answerable ? "yes" : "no",
                q.answerable && r?.metrics ? num(r.metrics["evidence_recall@5"], 2) : "—",
                q.answerable ? (firstRel >= 0 ? String(firstRel + 1) : "none") : "—",
                g?.status === "ok" ? (g.refused ? (g.llm_called ? "refused" : "refused (no LLM)") : "answered") : `error`,
                g?.status === "ok" ? g.citations.map((c) => c.n).join(",") || "—" : "—",
                g?.status === "ok" && g.checks?.goldCited !== null && g.checks?.goldCited !== undefined ? (g.checks.goldCited ? "yes" : "no") : "—",
                j?.faithfulness?.status === "ok" ? num(j.faithfulness.faithfulness, 2) : (j?.faithfulness?.status ?? "—"),
                j?.correctness?.status === "ok" ? num(j.correctness.correctness, 2) : (j?.correctness?.status ?? "—"),
            ];
        });
        parts.push(`### ${id}`, "", table(["Question", "Type", "Answerable", "EvR@5", "First relevant rank", "Outcome", "Cited", "Gold cited", "Faithfulness", "Correctness"], rows), "");
    }
    return parts.join("\n");
}

function reproSection(s) {
    const cfgRows = Object.entries(s.configs).map(([id, c]) => {
        const k = c.config;
        return [id, `\`${c.config_hash}\``, k.retrievers.join(" + "), k.fusion ?? "—", `${k.denseTopK} / ${k.bm25TopK}`, threshold(k.denseScoreThreshold ?? null, 2), threshold(k.bm25MinScore ?? null, 1), String(k.rrfK), rerankerCell(k), `${k.finalTopK} / ${k.evalTopK}`, `\`${k.collection}\``];
    });
    const h = s.hardware ?? {};
    return [
        "## Reproducibility",
        "",
        table(["Config", "configHash", "Retrievers", "Fusion", "Top k dense / BM25", "Dense min", "BM25 min", "RRF k", "Reranker", "To LLM / ranked", "Collection"], cfgRows),
        "",
        `- Models: answer \`${s.models.chat ?? "—"}\` (digest \`${s.models.chat_digest ?? "—"}\`), judge \`${s.models.judge ?? "—"}\` (digest \`${s.models.judge_digest ?? "—"}\`), embeddings \`${s.models.embed}\` (${s.models.embed_dim}-d)${s.models.rerank ? `, reranker \`${s.models.rerank}\` (raw logit scores)` : ""}.`,
        `- Prompts: ${s.prompts.answer}, ${s.prompts.judge}. Refusal sentence: "${s.prompts.refusal_sentence}".`,
        `- Chunker ${s.chunker} (${s.corpus_chunks} chunks); PDF parser unpdf ${s.parser?.unpdf ?? "?"}; Node ${s.node}; Ollama ${s.ollama ?? "not queried"}.`,
        `- Hardware: ${h.cpu ?? "?"}, ${h.cores ?? "?"} cores, ${h.memory_gb ?? "?"} GB, ${h.platform ?? "?"} ${h.os_release ?? ""} (${h.arch ?? "?"}).`,
        `- Paid spend in the ledger after this run (all time): $${num(s.spend_total_usd, 6)}.`,
        s.golden.text_mismatches?.length ? `- WARNING: \`data/text/\` differed from the freshly cleaned text for ${s.golden.text_mismatches.join(", ")}.` : "- `data/text/` matches the freshly cleaned text for every paper.",
        "",
    ].join("\n");
}

/**
 * Render results.md for one run.
 * @param {any} summary
 * @param {any[]} perQuestion
 * @returns {string}
 */
export function renderReport(summary, perQuestion) {
    const parity = parityLine(summary);
    return [
        header(summary),
        configsSection(summary),
        mainTable(summary),
        retrievalTable(summary),
        parity ? `${parity}\n` : "",
        deltaSection(summary, perQuestion),
        thresholdSection(summary),
        generationSection(summary),
        judgeSection(summary),
        byTypeSection(summary),
        perQuestionSection(summary, perQuestion),
        reproSection(summary),
    ].filter(Boolean).join("\n");
}

// ---------------------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------------------

/** Run folders that have a summary.json, newest update first. */
export function listRuns(resultsDir = RESULTS_DIR) {
    if (!fs.existsSync(resultsDir)) return [];
    return fs.readdirSync(resultsDir, {withFileTypes: true})
        .filter((d) => d.isDirectory() && fs.existsSync(path.join(resultsDir, d.name, "summary.json")))
        .map((d) => ({id: d.name, updated: JSON.parse(fs.readFileSync(path.join(resultsDir, d.name, "summary.json"), "utf8")).updated_at ?? ""}))
        .sort((a, b) => b.updated.localeCompare(a.updated));
}

/** @param {string} runId */
export function writeReport(runId, resultsDir = RESULTS_DIR) {
    const dir = path.join(resultsDir, runId);
    const summary = JSON.parse(fs.readFileSync(path.join(dir, "summary.json"), "utf8"));
    const pqFile = path.join(dir, "per_question.jsonl");
    const perQuestion = fs.existsSync(pqFile) ? fs.readFileSync(pqFile, "utf8").split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l)) : [];
    const out = path.join(dir, "results.md");
    fs.writeFileSync(out, renderReport(summary, perQuestion));
    return out;
}

/** @param {string[]} argv */
export function main(argv) {
    let runId = null;
    let all = false;
    for (let i = 0; i < argv.length; i++) {
        if (argv[i] === "--run") runId = argv[++i];
        else if (argv[i] === "--all") all = true;
        else throw new Error(`Unknown argument "${argv[i]}". Usage: npm run report [-- --run <runId> | --all]`);
    }
    const runs = listRuns();
    if (runs.length === 0) throw new Error("No results/<runId>/summary.json yet: run npm run eval first.");
    const ids = all ? runs.map((r) => r.id) : [runId ?? runs[0].id];
    for (const id of ids) {
        if (!runs.find((r) => r.id === id)) throw new Error(`No summary.json for run "${id}". Known runs: ${runs.map((r) => r.id).join(", ")}`);
        console.log(`report: wrote ${path.relative(process.cwd(), writeReport(id))}`);
    }
    return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    try {
        process.exitCode = main(process.argv.slice(2));
    } catch (err) {
        console.error(`report failed: ${err instanceof Error ? err.message : String(err)}`);
        process.exitCode = 1;
    }
}
