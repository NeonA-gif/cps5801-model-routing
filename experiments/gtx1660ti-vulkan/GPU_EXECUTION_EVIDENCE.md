# E05/E06 GPU execution evidence and scope

## What the evidence establishes

The original E05/E06 event records show the Windows run requested llama.cpp b12101 Vulkan with `-ngl 99` on an NVIDIA GeForce GTX 1660 Ti (6 GB, driver 536.40). The original E05/E06 server logs are verbosity-3 logs and do not include a per-layer device-assignment summary.

A separate verification was collected at 21:31 on 2026-12-01 without modifying the original E05/E06 JSONL records. It used the same 1.5B Q4_K_M model, Vulkan backend, `-ngl 99`, decoding settings, and real MMLU test prompts. This follow-up log directly confirms GPU execution for the E06-style 1.5B configuration:

- `vulkan_server_verbose.log` identifies `Vulkan0 (NVIDIA GeForce GTX 1660 Ti)` and reports `offloaded 29/29 layers to GPU`.
- `cpu_contrast_verbose.log` uses the same 1.5B model with `-ngl 0` and reports `offloaded 0/29 layers to GPU`, with layers assigned to CPU.
- `gpu_compute_apps.csv` records `llama-server.exe` in all 5 GPU compute-process samples. `cpu_compute_apps.csv` has 4 samples and no llama-server compute process.
- `gpu_telemetry.csv` has 55 samples. Independently recomputed means are 30.18% GPU utilization, 2432.2 MiB VRAM, 42.27 W, and 1777.6 MHz SM clock. The 42-sample CPU contrast averages 10.29%, 1462.3 MiB, 15.44 W, and 433.2 MHz. The CPU contrast's nonzero utilization is compatible with display/background activity; device-assignment logs are the direct evidence of backend placement.
- The six GPU prompts generated at 140.4–146.6 tok/s. The CPU comparison used the first two of those same prompts and generated at 20.0–20.1 tok/s. On those two matched prompts, mean generation throughput was 143.3 versus 20.1 tok/s (about 7.1x). This is a small configuration check, not a benchmark of the complete E05/E06 runs.

## What it does not establish

The verbose layer assignment and telemetry were collected during the separate six-prompt follow-up, not during the original 120-question E05/E06 runs. Thus, the evidence directly establishes GPU offload for the matching 1.5B Vulkan configuration and strongly supports the recorded backend setup; it must not be described as per-question telemetry from the original full run. The follow-up did not separately capture 0.5B layer assignment for E05. The original E05 and E06 JSONL files were not changed: their SHA-256 values match the files in the accompanying delivery ZIP.

All results are from a GTX 1660 Ti running Vulkan with Q4_K_M quantized weights. They are not RTX A5000, CUDA, FP16, 7B, or GSM8K results.

## Files

- `runs/evidence/vulkan_server_verbose.log`, `cpu_contrast_verbose.log`: full follow-up startup logs.
- `runs/evidence/gpu_telemetry.csv`, `cpu_telemetry.csv`: raw `nvidia-smi` samples.
- `runs/evidence/gpu_compute_apps.csv`, `cpu_compute_apps.csv`: compute-process samples.
- `runs/evidence/evidence_bundle.json`: commands, prompt timings, selected device lines, and collected summaries.
- `runs/evidence/KEY_EVIDENCE.txt`: short extracts from the raw evidence.
- `collect_gpu_evidence.py`: collector; it writes/replaces files under `runs/evidence/`. Use a fresh copy if repeating collection.

Before adding this evidence to the repository, machine-local workspace paths were replaced with `<LOCAL_WORKSPACE>`. The compute-process CSVs retain only the `llama-server.exe` observation (or explicitly note that it was absent); unrelated process details were redacted. The original ZIP remains unchanged.
