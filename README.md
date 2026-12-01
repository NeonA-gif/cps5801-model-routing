# Confidence-Gated Model Selection: Reproducible CPU Pilot

This repository is a **preliminary research checkpoint**, not the completed final project. It evaluates offline routing between Qwen2.5-Instruct 0.5B and 1.5B on 120 MMLU questions. The research objective is to reduce computation while retaining accuracy relative to a larger model. The originally proposed 7B baseline, GSM8K inference, RTX A5000 measurements, and final results remain uncompleted and are not represented by this pilot.

The repository also includes a later GTX 1660 Ti/Vulkan rerun of the same pilot under `experiments/gtx1660ti-vulkan/`. It is explicitly not an A5000 result. A separate follow-up verification run is now included: its verbose 1.5B startup log shows 29/29 layers on Vulkan0, with a CPU-backend contrast, `nvidia-smi` process samples, and GPU telemetry. This validates GPU execution for the matching 1.5B/Vulkan configuration, but it was a six-prompt verification run—not telemetry collected during the original 120-question E05/E06 runs. See `experiments/gtx1660ti-vulkan/GPU_EXECUTION_EVIDENCE.md`.

## Contents

- `prepare_data.py`: pinned MMLU download, seeded selection, and split checks.
- `run_inference.py`: local Windows CPU llama.cpp inference and per-question JSONL logging.
- `analyze.py`: answer parsing, lightweight router training, offline evaluation and bootstrap intervals.
- `audit_results.py`: checks the generated analysis against the original records.
- `range_download.py`, `download_assets.py`: model and dataset/runtime download utilities.
- `data/`: selected question manifest and input data snapshots; see `data/README.md`.
- `models/*_manifest.json`: model URLs, revisions and hashes, not model weights.
- `runs/`: recorded inference outputs, routing decisions, metrics and failed-attempt notes.
- `experiments/gtx1660ti-vulkan/`: separate E05/E06 rerun, scripts, logs, metrics and audit; see its README.
- `AI_DISCLOSURE.md`: contribution and AI-use information.

## Environment

The measured pilot used Windows x86-64, Intel i5-12500H, approximately 16 GB RAM, Python 3.12.14 and llama.cpp build 12101, CPU backend. There was no detected NVIDIA GPU. Dependencies are pinned in `requirements.txt`. The intended course hardware is a 24 GB NVIDIA RTX A5000, but **this repository currently has no validated A5000/FP16 inference implementation or measurements**. CPU timing and quantized results cannot be represented as A5000 results.

Create a Python 3.12 environment on Windows, then:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Recompute the reported pilot without downloading models

The included raw E01/E02 JSONL records are the saved 240 original generations. These commands parse those records again, fit the two small routing classifiers on the calibration split, calculate the held-out metrics, and audit consistency:

```powershell
python analyze.py
python audit_results.py
```

This updates derived files in `runs/`, including `metrics.json`, `gate_decisions.json`, parsed output and router pickle files. It does not rerun either language model or change the original E01/E02 records. Work on a copy to preserve your original checkpoint. The audit expects the historical pilot results, not arbitrary new model outputs. Never load untrusted pickle files.

## Rerun the inference experiment on Windows CPU

The two official Q4_K_M model files total about 1.6 GB. `range_download.py` uses ranged downloads and creates local chunks; it can reassemble and overwrite a destination model file, so only run it in a fresh copy. `download_assets.py` fetches the Windows CPU runtime, GSM8K and any missing model files. Inspect the URLs, published terms and available disk space before downloading. Model revisions, sizes and historical SHA-256 hashes are in `models/*_manifest.json` and `assets_manifest.json`; compare the downloaded files with these values.

```powershell
python range_download.py
python download_assets.py
python prepare_data.py
python run_inference.py
python analyze.py
python audit_results.py
```

**Important:** `run_inference.py` resumes existing JSONL runs and skips IDs already present. To actually repeat inference, use a separate fresh working copy and archive the original `runs/E01_0.5b.jsonl` and `runs/E02_1.5b.jsonl` outside that copy before invoking it. Keep unsuccessful runs; do not overwrite the evidence for the reported checkpoint. Exact wall times and potentially outputs can vary with runtime and hardware. The audit is for the original recorded checkpoint and may not pass on a new run with different outputs.

Inputs are MMLU questions and A-D options; reference answers are not sent to models. `prepare_data.py` selects 60 validation/calibration and 60 test questions from six subjects with seed 5801, checks for cross-split question overlap, and records IDs and indices. Both models answer the same 120 questions. Inference uses zero-shot prompts, temperature 0, top-k 1, maximum 48 new tokens, context 2048, 8 CPU threads and seed 5801. Runtime executable and model weights are not included.

## Router training and evaluation

No Qwen language model was fine-tuned. `analyze.py` trains logistic regression (L2, C=1) and a 100-tree random forest (depth 3, minimum leaf size 5) using the 60 calibration questions, with 5-fold stratified out-of-fold scores for threshold selection. Rules, self-reported confidence and learned routers target a 30% calibration escalation rate; test thresholds remain fixed. Each gate is evaluated by offline replay of the already recorded answers, not by online model switching. A missing confidence remains missing. Answer parser v2 accepts explicit answers or unambiguous leading choice letters; original raw outputs and strict-parser information are preserved.

## Recorded test results

| Method | Correct / 60 | Accuracy | 1.5B escalations | Parameter-token cost proxy |
| --- | ---: | ---: | ---: | ---: |
| Always 0.5B | 19 | 31.7% | 0 | 0.332 |
| Always 1.5B | 31 | 51.7% | 60 | 1.000 |
| G-Rule | 33 | 55.0% | 22 | 0.812 |
| G-Verb | 21 | 35.0% | 12 | 0.512 |
| G-LR | 22 | 36.7% | 21 | 0.615 |
| G-RF | 20 | 33.3% | 20 | 0.577 |

The proxy sums nominal model size times prompt plus output tokens, normalized to always-1.5B. It is not measured GPU compute, energy or end-to-end latency. Rule-router replay mean service time was higher than always-1.5B despite its lower proxy. Only 60 held-out examples were used, so this is not evidence of reliable superiority. All 0.5B test confidences were missing, making G-Verb a deterministic tie-break rather than a meaningful confidence test. The hindsight oracle in `metrics.json` uses labels unavailable at deployment and is not a deployable model.

## Separate GTX 1660 Ti/Vulkan rerun (E05/E06)

This is a separate backend rerun of the same 120 MMLU items, not an RTX A5000 experiment and not the proposed 7B/GSM8K final experiment. Its records, scripts and audit are in `experiments/gtx1660ti-vulkan/`. The original E01/E02 files are unchanged.

| Method | Historical CPU | GTX 1660 Ti/Vulkan rerun |
| --- | ---: | ---: |
| Always 0.5B | 19/60 (31.7%) | 18/60 (30.0%) |
| Always 1.5B | 31/60 (51.7%) | 31/60 (51.7%) |
| G-Rule | 33/60 (55.0%) | 31/60 (51.7%) |
| G-Verb | 21/60 (35.0%) | 20/60 (33.3%) |
| G-LR | 22/60 (36.7%) | 22/60 (36.7%) |
| G-RF | 20/60 (33.3%) | 19/60 (31.7%) |

The rerun audit checks record counts/IDs, disjoint splits, matching prompt hashes, token counts, route decisions and confidence denominators against the saved records. This is an internal-consistency audit. Separate verification evidence confirms that the 1.5B Vulkan configuration offloaded 29/29 layers to the GTX 1660 Ti; the original E05/E06 logs themselves were recorded at lower verbosity and were not sampled by the follow-up telemetry. On the two prompts shared by the GPU and CPU verification runs, generation throughput averaged about 143.3 versus 20.1 tokens/s (about 7.1x). This small check is not a benchmark of the full E05/E06 runs and must not be presented as an A5000 result. The held-out routing sample is only 60 items; no reliable routing advantage is established.

## Attribution

- MMLU: Hendrycks et al., *Measuring Massive Multitask Language Understanding*, ICLR 2021; https://huggingface.co/datasets/cais/mmlu, pinned revision in `prepare_data.py`.
- GSM8K: Cobbe et al., *Training Verifiers to Solve Math Word Problems*, 2021; https://github.com/openai/grade-school-math. Data was downloaded and checked, but no GSM8K model inference is reported.
- Model weights: Qwen Team, Qwen2.5-Instruct GGUF repositories https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF and https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF.
- Inference runtime: https://github.com/ggml-org/llama.cpp. Router implementation uses scikit-learn. Third-party data, weights and software retain their own terms; check them before redistribution.

See `AI_DISCLOSURE.md` for the role of AI in implementation, execution and reporting. No novel license is asserted here for third-party materials.
