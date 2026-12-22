
### 第三步：新建测速骨架脚本 `benchmark_orin_vlm.py`
回到仓库首页，点击 **`Add file` → `Create new file`**，文件名填 `benchmark_orin_vlm.py`，粘贴下面代码并提交（完全不含论文核心调度算法）：

```python
"""
Lightweight single-stream VLM latency & tegrastats power profiler
for NVIDIA Jetson AGX Orin 64GB (FP16 / INT4).
"""

import argparse
import json
import subprocess
import time
from pathlib import Path
import numpy as np


def summarize(latencies_ms):
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def start_tegrastats(log_path: Path, interval_ms: int = 200):
    try:
        f = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(
            ["tegrastats", "--interval", str(interval_ms)],
            stdout=f,
            stderr=subprocess.DEVNULL,
        )
        return proc, f
    except FileNotFoundError:
        return None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--dtype", default="float16", choices=["float16", "int4"])
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--output", default="results_orin.json")
    args = parser.parse_args()

    print(f"Profiling {args.model} ({args.dtype}) for {args.num_samples} samples...")
    proc, log_f = start_tegrastats(Path("tegrastats.log"))
    try:
        # Placeholder loop: replace with vLLM / TensorRT-LLM forward pass on Jetson Orin
        latencies_ms = []
        for _ in range(args.num_samples):
            t0 = time.perf_counter()
            # TODO: run single-stream model inference on DriveLM-nuScenes sample
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if proc is not None:
            proc.terminate()
            log_f.close()

    report = {
        "model": args.model,
        "dtype": args.dtype,
        "latency_summary": summarize(latencies_ms),
    }
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved summary to {args.output}")


if __name__ == "__main__":
    main()
