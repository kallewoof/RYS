# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

RYS — "**Repeat Your Self**" — is a reproducibility framework for **relayering experiments** on decoder LLMs: duplicating part of a model's existing layer path **without training and without modifying weights**, then benchmarking the resulting forward-pass orderings on Math and EQ probes. The original RYS produced the #1 model on HuggingFace's Open LLM Leaderboard (mid-2024, Qwen2-72B with a 7-layer middle block duplicated). The accompanying blog post (Part 2, Qwen3.5-27B) lives in `blog-post/` and is the canonical narrative.

The unit of an experiment is a **layer index list** (e.g. `[0, 1, 2, 3, 2, 3, 4, 5, ...]`). A single-block `(i, j)` is shorthand for "run `0..j-1` then `i..N-1`" — so layers `i..j-1` are traversed twice. Baseline `(0,0)` means no duplication.

### Why it works (the load-bearing hypothesis)

Transformer decoders have a three-phase functional anatomy: **encoding** (first few layers, language/surface-form normalization), **reasoning** (broad middle region, a format-agnostic "universal" representation), and **decoding** (final layers, re-projection to surface tokens). Layers can only be profitably duplicated in the reasoning region — that's where input and output distributions are close enough that a loop-back doesn't cause catastrophic distribution mismatch. The "blue walls" in the heatmaps are the encoding/decoding boundaries.

Takeaway when interpreting results: the strong red mid-stack region is expected; degradation when blocks cross the edges is also expected and not a bug. Across many model families, **clean contiguous mid-stack blocks dominate the Pareto frontier** — multi-block beam compositions and exotic sparse repeats can beat single blocks on raw score, but rarely on score-per-extra-layer.

## Commands

Dependency management uses `uv` with a Torch CUDA 12.8 index. `transformers>=5.0.0rc0` is a prerelease pin.

```bash
uv sync                                 # install
uv run pytest                           # run tests
uv run pytest tests/test_hf_export.py   # single file
uv run pytest tests/test_hf_export.py::test_name -v  # single test
```

There is no linter/formatter configured. `tests/conftest.py` adds the repo root to `sys.path`, so test modules can `from src.core...` directly.

For ExLlama scanning the user must set `EXLLAMAV3_PATH` to a local `exllamav3` checkout and provide an EXL3 model directory. The README's Quick Start documents the canonical workflow (init queue → run combined worker → analyze).

## Architecture

### Two model backends, on purpose

- **ExLlama (EXL3)** path — used for fast single-block `(i, j)` sweeps. Entrypoints are `scripts/run_exllama_*_worker.py`. The model is loaded **once** and many configs are scored against it; the worker drains a shared file-locked queue (`src/workers/shared_queue.py`). The combined worker scores Math and EQ in one mixed pass per config.
- **Hugging Face** path — used for beam search and anywhere ExLlama can't be used. Entrypoint is `scripts/beam_search.py`; workers in `src/workers/{math,eq}_worker.py` use `model_utils.py` to locate the decoder stack and `src/core/layer_duplicator*.py` to install the relayered forward path. The HF loader supports a `--quantization {none,8bit,4bit}` flag (bitsandbytes, lazily imported) for running large models on modest hardware; `beam_search.py` forwards the flag to its spawned workers.

Don't unify these paths casually — the ExLlama scanner is the hot loop, the HF path is the flexible one. They have different cache semantics and different config-application machinery.

### Canonical layer config (`src/core/layer_config.py`)

The whole repo passes configs around as a **canonical `layer_indices: list[int]`**. `(i, j)` blocks, `blocks:` strings, `layers:` strings, and legacy 2-tuple keys are all *shorthand* — `normalize_to_layers()` and `parse_queue_entry_layers()` are the gateways that turn any of these into the canonical list. Queue entries, result pickle keys (`layer_key` = tuple form), and surrogate features all assume this canonical representation. New code that consumes configs should go through these helpers rather than reinventing parsers.

### Layer duplication (`src/core/layer_duplicator.py`, `layer_duplicator_moe.py`)

Layers are duplicated via **shallow copy with updated `layer_idx`** — weights are shared (memory-cheap, like ExLlamaV2), but each position needs a unique `layer_idx` for correct KV cache indexing. A subtle gotcha handled here: `accelerate`'s `_hf_hook` rewrites `forward` as a `functools.partial` bound to the *original* module; after `copy.copy` that binding is stale and multiple duplicated layers can collide on one cache slot. `_rebind_accelerate_hook` rebinds it. If you touch the duplicator, preserve this fix.

The decoder stack is located via three known paths (`model.layers`, `model.language_model.layers`, `language_model.layers`) — this lookup is duplicated in `src/workers/model_utils.py::get_text_layer_owner` and `hf_export/`. Architectures outside these patterns must fail explicitly.

### Surrogate (`src/utils/surrogate_utils.py`, `scripts/train_surrogate.py` → `generate_candidates.py` → `score_candidates.py` → `build_topk_config.py`)

XGBoost regressor over **per-layer repeat counts**. Surrogate scores are ranking-only — predicted scores are never reported as results, only used to pick which configs to actually benchmark. Top-k candidates are converted back into a config file via `build_topk_config.py` and re-run through the same Math/EQ harness.

### HF Export (`hf_export/`)

`export_model.py` materializes a relayered config into a real HF checkpoint (the duplicated layers are physically copied into safetensor shards, no runtime layer-list needed). The exporter has its own decoder-stack detection — keep it aligned with the runtime detector. It writes `rys_export_manifest.json` describing what was duplicated.

## Conventions worth knowing

- **Search vs. validation use different probe sets, on purpose.** The small probes (`math_16`, `eq_16`) are for fast search — full scan, beam, repeats, surrogate ranking. The large probes (`math_120`, `eq_140`) are for final scoring of shortlisted candidates only. This split is what makes the published results credible (the search phase never sees the validation set), so don't collapse the two stages onto one dataset.
- Result files are **pickles** keyed by `layer_key` (the tuple form of canonical layer indices). The dual `math_results.pkl` / `eq_results.pkl` split is intentional — they're scored together in the combined worker but stored separately so each can be re-run independently.
- The dataset file `eq_140.json` contains 139 records (documented in `datasets/manifest.json`); the name is preserved for continuity. Don't "fix" it.
- Beam search and surrogate pipelines are **resumable**; state in `--work-dir` is the source of truth. Don't add eager directory cleanup.
- Dataset generation and probe calibration are deliberately **out of scope** in this repo.
