# Onboard VLM Latency & Tail-Jitter Benchmark (Jetson AGX Orin 64GB)

Lightweight single-stream inference profiling suite for **Qwen2.5-VL-3B-Instruct** (FP16 and INT4/W4A16) on **NVIDIA Jetson AGX Orin 64GB**, measuring per-tier latency, p95/p99 tail jitter, and `tegrastats` power/thermal behavior for autonomous-driving visual cognition workloads (DriveLM-nuScenes).

## Profiling Scope
- **Model**: `Qwen/Qwen2.5-VL-3B-Instruct` (batch size = 1, single-stream)
- **Precision**: FP16 (baseline) vs. INT4 / W4A16 (TensorRT-LLM / vLLM)
- **Workload Tiers**: Multi-view perception (`P1`), ROI prediction (`P2`), structured text planning (`P3`), and meta-action (`Behavior`)
- **Metrics**: TTFT, TPOT, end-to-end latency (mean / p50 / p95 / p99), memory footprint, and board power via `tegrastats`

## Usage
```bash
python3 benchmark_orin_vlm.py --model Qwen/Qwen2.5-VL-3B-Instruct --num-samples 100 --output results_orin.json
