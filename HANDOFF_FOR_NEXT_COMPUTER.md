# Handoff: CPS5801 reproducibility project

This folder is a portable handoff of the current project state. It contains the available source, recorded pilot runs, derived metrics, environment pins, and instructions. It is **not yet the final research implementation**.

## Project in one paragraph

The proposed project studies confidence-gated model routing: whether a small language model can answer easier questions while a larger model is invoked selectively, reducing compute while maintaining answer quality. The work currently in this package is a CPU pilot of Qwen2.5-Instruct 0.5B and 1.5B on 120 MMLU multiple-choice questions. It evaluates routing offline from already-recorded model outputs. It is not a 7B/GSM8K/A5000 experiment and does not test online routing.

## What is already here

- Pinned data-preparation code and a 60-example calibration / 60-example held-out MMLU split across six subjects (seed 5801).
- Saved raw generations for E01 (0.5B) and E02 (1.5B), 240 responses total, with per-example logs.
- Analysis code for answer parsing, logistic-regression and random-forest routers, simple routing rules, offline replay, and metrics.
- `runs/metrics.json`, routing decisions, infrastructure failure notes, and an audit script.
- Pinned Python dependencies, model/data manifests, Windows CPU inference scripts, README, citations/attribution, and AI disclosure.
- MMLU input snapshots are included with the upstream MIT notice. GSM8K raw files and model weights are excluded; download instructions/scripts are provided.

The recorded 60-item test results are: always-0.5B 19/60 (31.7%); always-1.5B 31/60 (51.7%); G-Rule 33/60 (55.0%); G-Verb 21/60 (35.0%); G-LR 22/60 (36.7%); G-RF 20/60 (33.3%). These are preliminary small-sample results. G-Rule is an offline replay; its parameter-token proxy is not measured GPU compute, latency, or energy. 0.5B confidence was missing on all test items. Do not claim this pilot proves the routing method is superior.

## Still required for the proposed final project

1. Confirm the approved research question and exact final protocol against the proposal/course instructions.
2. Implement and validate the intended 7B model baseline and proposed routing method.
3. Run actual GSM8K inference and evaluation (answer extraction, exact-match/accuracy as appropriate); document dataset version/split, prompts, decoding settings, seed, and failed runs.
4. Run the planned GPU experiments on the course RTX A5000 (or an explicitly approved equivalent). Record GPU/driver/CUDA/runtime, precision or quantization, batch/context settings, throughput/latency, and GPU memory. CPU results must remain separately labeled.
5. Design matched baseline/proposed-model experiments and ablations appropriate to the approved research question. Keep calibration and test roles separate; do not tune on test data.
6. Save raw outputs, configurations, logs, metric tables/figures, and rerun/audit commands. Ensure paper values exactly match committed experiment artifacts.
7. Update the root README and report. Publish the completed final source/results publicly and submit that repository URL. The remote repository push previously could not authenticate from this machine; check whether the remote is now updated.

The exact number of GSM8K examples, models, and comparisons should follow the approved proposal/instructor direction. Do not invent missing results just to fill the rubric.

## Recommended setup on the new computer

Preferred target is Windows or Linux with an NVIDIA RTX A5000 (24 GB VRAM), working NVIDIA driver/CUDA stack, and enough free disk for the environment, downloaded model weights, datasets, and logs (plan for at least 30–50 GB; check actual model file sizes before download). An A5000 is needed to report A5000 measurements. If the host has a different GPU, record it and get approval before presenting its results as the course hardware results.

1. Extract this package to a short, writable path. Do not copy `.git`, `.venv`, Python caches, or model binaries if separately transferring from a checkout; this archive omits `.git` and ignored assets.
2. Create a clean Python 3.12 environment and install `requirements.txt` as described in `README.md`.
3. First verify the historical pilot without downloads: `python analyze.py` then `python audit_results.py`. Do this on a copy if preserving the supplied checkpoint is important; analysis regenerates derived files.
4. Inspect `download_assets.py`, `range_download.py`, dataset/model URLs, and terms before downloading. These scripts download assets and may create/replace files; use a separate clean working copy for fresh inference.
5. Check GPU visibility and available VRAM, then make a new experiment configuration/run ID for the GPU work. Never overwrite E01/E02 or the saved pilot outputs. Preserve unsuccessful runs and record why they failed.
6. Run one small smoke test, inspect raw outputs and answer extraction, then scale only after confirming the pipeline and storage.
7. Re-run evaluation/audits, update the experiment log and README, and verify every reported number is generated from the committed raw records.

## Files to start with

- `README.md` — current environment, commands, settings, and pilot results.
- `AI_DISCLOSURE.md` — current disclosure; update it if additional AI assistance is used.
- `prepare_data.py`, `run_inference.py` — current MMLU/CPU pilot pipeline, not the final A5000/GSM8K implementation.
- `analyze.py`, `audit_results.py` — pilot analysis and consistency checks.
- `data/README.md`, `data/mmlu_manifest.json` — input provenance and split.
- `runs/E01_0.5b.jsonl`, `runs/E02_1.5b.jsonl` — original pilot generations.
- `runs/metrics.json`, `runs/infrastructure_failures.json` — recorded metrics and failures.
- `requirements.txt`, `models/*_manifest.json`, `assets_manifest.json` — dependencies and asset identifiers.

## Assignment requirements (short checklist)

The reproducibility assignment is graded on: (1) public, organized complete source repository; (2) clear README with install/data/run/evaluation instructions; (3) dependencies, versions, configurations, seeds, and hardware assumptions, including A5000 where applicable; (4) reproducible principal results with scripts, configurations, and outputs; (5) readable/attributed code, AI disclosure, and research integrity. The required chain is public repo → environment → data → configuration → training/inference → evaluation → results matching the paper. Do not upload credentials, private data, prohibited dataset copies, unnecessary model weights, caches, or unrelated coursework.
