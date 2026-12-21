#!/usr/bin/env python3
"""Run CPU/GPU and intermediate-array benchmarks and save CSV results."""

from __future__ import annotations

import argparse
import csv
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from metrics import METRICS, cupy_metric, cupy_metric_explicit, numpy_metric  # noqa: E402


def load_cupy():
    try:
        import cupy as cp
    except Exception as exc:
        return None, f"CuPy import failed: {type(exc).__name__}: {exc}"
    try:
        count = cp.cuda.runtime.getDeviceCount()
        if count < 1:
            return None, "CuPy is installed, but no CUDA device was found."
        return cp, f"CUDA devices detected: {count}"
    except Exception as exc:
        return None, f"CUDA device unavailable: {type(exc).__name__}: {exc}"


def median_time(function, repeats: int, warmup: int, synchronize=None) -> float:
    for _ in range(warmup):
        function()
        if synchronize:
            synchronize()
    samples = []
    for _ in range(repeats):
        if synchronize:
            synchronize()
        start = time.perf_counter()
        function()
        if synchronize:
            synchronize()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", nargs="+", type=int,
        default=[10_000, 100_000, 1_000_000, 10_000_000],
        help="increasing array lengths (default: 1e4, 1e5, 1e6, 1e7)",
    )
    parser.add_argument("--dtypes", nargs="+", choices=("float32", "float64"), default=["float32", "float64"])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--intermediate-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.repeats < 1 or args.warmup < 0:
        raise SystemExit("--repeats must be at least 1 and --warmup cannot be negative")
    if any(n < 1 for n in args.sizes):
        raise SystemExit("all sizes must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cp, gpu_status = load_cupy()
    environment = [
        f"Python: {platform.python_version()}",
        f"Platform: {platform.platform()}",
        f"NumPy: {np.__version__}",
        f"GPU: {gpu_status}",
    ]
    if cp is not None:
        environment.append(f"CuPy: {cp.__version__}")
        try:
            environment.append(f"Device 0: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}")
        except Exception:
            environment.append("Device 0: name unavailable")
    (args.output_dir / "environment.txt").write_text("\n".join(environment) + "\n", encoding="utf-8")
    print(gpu_status)
    if cp is None:
        print("Continuing with CPU timings only; GPU columns will be empty.")

    rows = []
    intermediate_rows = []
    for dtype_name in args.dtypes:
        dtype = np.dtype(dtype_name)
        for size in sorted(set(args.sizes)):
            # A fixed seed makes each input pair reproducible on every run.
            rng = np.random.default_rng(args.seed + size + (0 if dtype_name == "float32" else 1_000_003))
            a_host = rng.random(size, dtype=dtype)
            b_host = rng.random(size, dtype=dtype)

            cpu_values = {name: float(numpy_metric(name, a_host, b_host)) for name in METRICS}
            gpu_values = {}
            a_device = b_device = None
            if cp is not None:
                a_device = cp.asarray(a_host)
                b_device = cp.asarray(b_host)
                cp.cuda.Stream.null.synchronize()
                gpu_values = {
                    name: float(cp.asnumpy(cupy_metric(name, a_device, b_device, cp)))
                    for name in METRICS
                }
                rtol, atol = ((5e-5, 1e-7) if dtype_name == "float32" else (1e-10, 1e-12))
                np.testing.assert_allclose(
                    [gpu_values[name] for name in METRICS],
                    [cpu_values[name] for name in METRICS],
                    rtol=rtol,
                    atol=atol,
                    err_msg=f"NumPy/CuPy results differ for {dtype_name}, N={size}",
                )

            for name in METRICS:
                cpu_s = median_time(
                    lambda n=name: numpy_metric(n, a_host, b_host), args.repeats, args.warmup
                )
                gpu_compute_s = gpu_e2e_s = None
                if cp is not None:
                    def compute_only(metric_name=name):
                        return cupy_metric(metric_name, a_device, b_device, cp)

                    def end_to_end(metric_name=name):
                        a_gpu = cp.asarray(a_host)
                        b_gpu = cp.asarray(b_host)
                        result_gpu = cupy_metric(metric_name, a_gpu, b_gpu, cp)
                        return cp.asnumpy(result_gpu)

                    sync = cp.cuda.Stream.null.synchronize
                    gpu_compute_s = median_time(compute_only, args.repeats, args.warmup, sync)
                    gpu_e2e_s = median_time(end_to_end, args.repeats, args.warmup, sync)

                rows.append({
                    "size": size,
                    "dtype": dtype_name,
                    "metric": name,
                    "cpu_s": cpu_s,
                    "gpu_compute_s": gpu_compute_s,
                    "gpu_end_to_end_s": gpu_e2e_s,
                    "compute_speedup_cpu_over_gpu": (cpu_s / gpu_compute_s) if gpu_compute_s else None,
                    "end_to_end_speedup_cpu_over_gpu": (cpu_s / gpu_e2e_s) if gpu_e2e_s else None,
                    "equivalence_checked": cp is not None,
                })

            if cp is not None and dtype_name == args.intermediate_dtype:
                for name in METRICS:
                    def direct(metric_name=name):
                        return cupy_metric(metric_name, a_device, b_device, cp)

                    def explicit(metric_name=name):
                        return cupy_metric_explicit(metric_name, a_device, b_device, cp)

                    sync = cp.cuda.Stream.null.synchronize
                    direct_s = median_time(direct, args.repeats, args.warmup, sync)
                    explicit_s = median_time(explicit, args.repeats, args.warmup, sync)
                    intermediate_rows.append({
                        "size": size,
                        "dtype": dtype_name,
                        "metric": name,
                        "direct_expression_s": direct_s,
                        "explicit_intermediates_s": explicit_s,
                        "explicit_over_direct": explicit_s / direct_s if direct_s else None,
                    })

            print(f"finished dtype={dtype_name} N={size}")

    write_csv(
        args.output_dir / "benchmark_results.csv",
        ["size", "dtype", "metric", "cpu_s", "gpu_compute_s", "gpu_end_to_end_s",
         "compute_speedup_cpu_over_gpu", "end_to_end_speedup_cpu_over_gpu", "equivalence_checked"],
        rows,
    )
    write_csv(
        args.output_dir / "intermediate_results.csv",
        ["size", "dtype", "metric", "direct_expression_s", "explicit_intermediates_s", "explicit_over_direct"],
        intermediate_rows,
    )
    print(f"Wrote CSV results to {args.output_dir}")


if __name__ == "__main__":
    main()
