# E05/E06: GTX 1660 Ti Vulkan pilot rerun

This folder records a separate rerun of the existing MMLU pilot using Qwen2.5-Instruct 0.5B and 1.5B Q4_K_M. It uses the same 120 selected questions and decoding settings as E01/E02. It is not the planned 7B/GSM8K study and is not an RTX A5000 result.

## Scope and evidence status

The E05/E06 run metadata reports Windows 11, GTX 1660 Ti 6 GB, driver 536.40, Python 3.13.14, and llama.cpp b12101 Vulkan with `-ngl 99`. Those original server logs were recorded at verbosity 3 and do not show per-layer assignment. A separate follow-up verification run is included under `runs/evidence/`: it used the 1.5B Q4_K_M model, Vulkan `-ngl 99`, and real MMLU prompts, and its verbosity-5 log reports 29/29 layers on Vulkan0. The matching CPU contrast reports 0/29 layers offloaded. `nvidia-smi` process samples and GPU telemetry independently support active GPU use during that follow-up. This is strong evidence for actual GPU execution under the matching 1.5B configuration, but it is not telemetry from the original 120-question E05/E06 runs; the follow-up's six-question throughput figures must remain separate from their results.

For privacy, local workspace paths in the archived E05/E06 metadata and server logs and the follow-up evidence are redacted as `<LOCAL_WORKSPACE>`. The process CSVs retain only the `llama-server.exe` record needed for the GPU check; unrelated process paths and names are redacted. The source delivery ZIP was left unchanged.

The paired 60-question test metrics are in `runs/gpu_metrics.json`; raw generations are in `runs/E05_0.5b.jsonl` and `runs/E06_1.5b.jsonl`. The archived `gpu_audit.json` reports passed. The audit checks internal consistency of data records and derived routing decisions; it is not an independent hardware attestation.

## Contents

- `run_inference_gpu.py`: requests the Vulkan backend with `-ngl 99`, writes new E05/E06 files, and preserves existing run files.
- `analyze_gpu.py`: fits routers on the calibration split and evaluates saved generations on the held-out split.
- `audit_gpu.py`: checks split separation, IDs, matching prompts, token counts, route metrics, and confidence denominators.
- `data/selected_mmlu.json`: pinned 120-item selection used by this pilot.
- `runs/`: raw generations, parsed outputs, route decisions, metrics, audit, event metadata, original E05/E06 server logs, and a separate `evidence/` folder containing follow-up verbose logs, CSV telemetry, process samples, and the machine-readable bundle.
- `collect_gpu_evidence.py`: repeatable follow-up collector for verbose Vulkan/CPU comparison and `nvidia-smi` telemetry. Run only in a fresh copy with the pinned model and both runtimes available; it rewrites files in `runs/evidence/` but does not edit E05/E06 result JSONL files.
- `GPU_EXECUTION_EVIDENCE.md`: evidence summary and scope notes.
- `assets_manifest.json`: model/runtime URLs, sizes, and SHA-256 values. Model binaries are not included.

## Recompute analysis/audit from included raw records

Use Python 3.12 or 3.13 and install the dependencies in `requirements.txt`. Run from this directory so relative paths used by the scripts resolve correctly:

```powershell
python -m pip install -r requirements.txt
python analyze_gpu.py
python audit_gpu.py
```

The scripts rewrite derived files in `runs/`; use a copy if you need to preserve the supplied results unchanged. The analysis requires scikit-learn, SciPy, NumPy, and PyArrow. It retrains only the small routing classifiers from the recorded calibration outputs; it does not rerun the language models.

## Repeat model inference

Download assets from the pinned manifest, verify their SHA-256 hashes, and place them at:

```text
models/qwen2.5-0.5b-instruct-q4_k_m.gguf
models/qwen2.5-1.5b-instruct-q4_k_m.gguf
runtime/vulkan/llama-server.exe
```

Then use a **fresh copy** of this experiment folder, because the runner resumes existing E05/E06 files and skips IDs already present:

```powershell
python run_inference_gpu.py --size both
python analyze_gpu.py
python audit_gpu.py
```

The included follow-up verification can be repeated in a fresh copy with `python collect_gpu_evidence.py`. It requires `nvidia-smi`, the Vulkan and CPU llama-server executables, and the pinned 1.5B model at the paths in the script. It writes into `runs/evidence/`, replacing prior evidence files in that copy. Preserve the supplied checkpoint and original evidence. Outputs may differ across runtime builds and hardware.

## Recorded test results

| Method | Correct / 60 | Accuracy | Escalations | Relative parameter-token proxy |
| --- | ---: | ---: | ---: | ---: |
| Always 0.5B | 18 | 30.0% | 0 | 0.333 |
| Always 1.5B | 31 | 51.7% | 60 | 1.000 |
| G-Rule | 31 | 51.7% | 22 | 0.812 |
| G-Verb | 20 | 33.3% | 12 | 0.512 |
| G-LR | 22 | 36.7% | 21 | 0.618 |
| G-RF | 19 | 31.7% | 20 | 0.579 |

The parameter-token proxy is not measured GPU compute, energy, or end-to-end latency. G-LR's bootstrap interval for change from the small-model baseline crosses zero; the 60-item test set does not establish a reliable routing advantage. All 0.5B test confidences are missing, so G-Verb is not a meaningful confidence-based test here.

## GPU execution verification (separate follow-up run)

The follow-up evidence is not part of the original 120-question E05/E06 timing sample. It directly verifies the 1.5B Vulkan configuration: `vulkan_server_verbose.log` reports 29/29 layers on Vulkan0; `cpu_contrast_verbose.log` reports 0/29 layers offloaded with `-ngl 0`. The GPU process appeared in all five recorded `nvidia-smi` compute-process samples. Independently recomputed from the CSV, GPU telemetry (n=55) averaged 30.18% utilization, 2432.2 MiB VRAM, 42.27 W, and 1777.6 MHz SM clock; the CPU contrast (n=42) averaged 10.29%, 1462.3 MiB, 15.44 W, and 433.2 MHz. The nonzero CPU-contrast utilization reflects background/display activity and is not by itself evidence of inference on the GPU.

The collector used six GPU prompts and a CPU run of the first two shared prompts. On those two matched prompts, mean generation throughput was 143.3 tok/s on Vulkan versus 20.1 tok/s on CPU (about 7.1x); this tiny check demonstrates a configuration-level contrast, not a general benchmark. None of these follow-up measurements are A5000 results or should be merged with the original E05/E06 full-run timings. The original E05/E06 JSONL files in the ZIP have the same SHA-256 hashes as the repository copies and were not modified by this evidence collection.
