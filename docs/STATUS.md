# PaperTrail status

Running log of what is done, what is not done, and known issues, per step of the plan in [PRD.md](PRD.md) §9.

**Last updated: 2026-12-15.**

## Step 0: owner prerequisites

| # | Task | Status |
|---|---|---|
| 0.1 | Install Ollama | ✅ Ollama 0.40.22 (macOS app) |
| 0.2 | Pull the models | ✅ `qwen3.5:9b-q4_K_M` and `gemma4:12b-it-qat` (see below) |
| 0.3 | Measure speed | ✅ See the table below |
| 0.4 | Qdrant cluster active, server version noted | ✅ Active, server **v1.20.3** (supports RRF `k` ≥ 1.16, weighted RRF ≥ 1.17, server-side BM25 ≥ 1.15.2, full-text BM25 scoring ≥ 1.20.0) |
| 0.5 | OpenAI prepaid credit | ✅ |
| 0.6 | `.gitignore` entries | ✅ Checked with `git check-ignore -v` |
| 0.7 | First commit | ✅ `a6472fb`, then `7d15fa5`; `git tag step-0` not done |
| 0.8 | GitHub repo | ✅ `ahsanjaved850/Paper-Trail` |

### 0.3 Model speed (Apple M4, 16 GB)

Prompt: `"Explain BM25 in 3 sentences."` with `ollama run <tag> --verbose`, one model loaded at a time.

| Role | Tag | Ollama ID | Size | Eval rate | Memory pressure | Result |
|---|---|---|---|---|---|---|
| Answer model | `qwen3.5:9b-q4_K_M` (`--think=false`) | `56671c2ab938` | 6.6 GB | **18.29 tok/s** (89 tokens) | Green | Passes the ~12 tok/s bar: no need for the 4b fallback |
| Judge model | `gemma4:12b-it-qat` | `38044be4f923` | 7.2 GB | **13.45 tok/s** (564 tokens) | Yellow for a few seconds | Fast enough; kept as the judge, with the watch-point under Known issues |

Prompt eval rates (46 and 31 tok/s) came from 20–25-token prompts, where fixed overhead dominates. They say little about the ~2,200-token prompts the pipeline will send; Step 1 measures those.

Rough judge runtime from these numbers: a judge reply of ~200–300 tokens takes ~15–25 s, so 2 calls × 30 test questions ≈ 15–25 min per judged config.

### Decisions settled by Step 0

- **Q1:** answer model is `qwen3.5:9b-q4_K_M`, with `think: false`.
- **Q2:** judge model is `gemma4:12b-it-qat` (a different family from the generator, and larger than it). `gemma4:e4b-it-qat` was not pulled.
- **Qdrant v1.20.3:** Step 2 can use native hybrid queries with `{rrf: {k}}` (no `{fusion: "rrf"}` fallback needed). Stretch row S-B (server-side BM25) is possible on this version.
- `qwen3.5:4b` and the plain `gemma4:12b` tag were pulled by mistake and removed.

## Not done

- Commit the Step 0 changes and `git tag step-0`.

## Known issues

- **Judge memory headroom is thin.** Memory pressure went yellow for a few seconds during the `gemma4:12b-it-qat` test. Real judge runs use `num_ctx: 8192`, which needs more memory than this short test did. During the eval: one model loaded at a time (`keep_alive: 0`, `OLLAMA_MAX_LOADED_MODELS=1`), Chrome and other heavy apps closed. If pressure stays yellow or red, or the Mac starts swapping, during the first Step 1 judge run, switch the judge to `gemma4:e4b-it-qat` (6.1 GB) and disclose the smaller judge in the README.
