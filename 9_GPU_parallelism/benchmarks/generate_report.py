#!/usr/bin/env python3
"""Turn benchmark CSV files into a report draft with measured tables."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fmt(value: str | None, digits: int = 6) -> str:
    if value in (None, ""):
        return "—"
    try:
        return f"{float(value):.{digits}g}"
    except ValueError:
        return value


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "report.md")
    args = parser.parse_args()

    results = read_rows(args.results_dir / "benchmark_results.csv")
    intermediate = read_rows(args.results_dir / "intermediate_results.csv")
    env_path = args.results_dir / "environment.txt"
    environment = env_path.read_text(encoding="utf-8").strip() if env_path.exists() else "Run the benchmark script to record the environment."

    main_table = table(
        ["N", "dtype", "metric", "CPU (s)", "GPU compute (s)", "GPU end-to-end (s)", "compute speedup", "end-to-end speedup"],
        [[r.get("size", ""), r.get("dtype", ""), r.get("metric", ""), fmt(r.get("cpu_s")),
          fmt(r.get("gpu_compute_s")), fmt(r.get("gpu_end_to_end_s")),
          fmt(r.get("compute_speedup_cpu_over_gpu")), fmt(r.get("end_to_end_speedup_cpu_over_gpu"))] for r in results]
        or [["—", "—", "—", "No benchmark data", "—", "—", "—", "—"]],
    )
    intermediate_table = table(
        ["N", "dtype", "metric", "direct expression (s)", "explicit intermediates (s)", "explicit/direct"],
        [[r.get("size", ""), r.get("dtype", ""), r.get("metric", ""), fmt(r.get("direct_expression_s")),
          fmt(r.get("explicit_intermediates_s")), fmt(r.get("explicit_over_direct"))] for r in intermediate]
        or [["—", "—", "—", "No GPU intermediate results", "—", "—"]],
    )
    gpu_measured = any(r.get("gpu_compute_s") for r in results)

    content = f"""# GPU Parallelism Homework — Technical Report

## Objective

Implement three difference metrics for two one-dimensional datasets with NumPy on the CPU and CuPy on the GPU. Compare increasing dataset sizes, both data-transfer policies, and two floating-point precisions; then compare explicit intermediate arrays with direct expressions.

## Methodology

- Input pairs are generated once with NumPy from a fixed seed (`42` by default), then the same arrays are used for CPU and GPU calculations.
- The metrics are mean absolute difference, maximum absolute difference, and relative Euclidean difference.
- The CPU baseline is timed with arrays in host memory. GPU compute-only timing uses arrays already resident on the GPU. End-to-end GPU timing includes host-to-device input transfers, calculation, and copying the scalar metric back to the CPU.
- Each run includes warm-up iterations. Every GPU timing is synchronized before and after the operation because GPU work is asynchronous. The reported time is the median of repeated measurements.
- NumPy and CuPy outputs are checked for numerical equivalence before timing. The default sizes are 10,000, 100,000, 1,000,000, and 10,000,000 elements; the default repeat count is 7.

## Environment

```text
{environment}
```

## Results

{main_table}

### Intermediate-array comparison

The CuPy comparison uses the selected intermediate dtype (default `float32`). The explicit version names arrays such as `difference`, `absolute_difference`, and squared arrays; the direct version writes operations in expressions. Direct expressions do not necessarily imply kernel fusion, so the results must be interpreted as measured for this CuPy version and GPU.

{intermediate_table}

## Discussion

1. **Effect of dataset size.** Use the table to describe how CPU and GPU times change as N increases. State the size, if any, at which GPU compute-only time becomes lower than CPU time. Base this statement on the measured rows above.
2. **Data transfers.** Compare compute-only and end-to-end GPU time and their speedups. Explain whether input transfer changes the crossover size or removes the advantage for any measured sizes.
3. **Reduction operations.** All three metrics involve reductions: mean absolute difference uses a mean reduction, maximum absolute difference uses a maximum reduction, and relative Euclidean difference uses sums (followed by square roots and division). Element-wise operations produce an output independently for each index; reductions combine values across indices into one or a small number of results.
4. **Intermediate arrays.** Compare the explicit and direct timings in the second table. Explain the observed difference for each metric and note that temporary allocation, memory traffic, launch overhead, and library/compiler behavior can affect the outcome. Do not claim that direct expressions are always faster.
5. **Unexpected behavior.** Identify any measured result that differs from the general trend and give plausible causes, such as launch overhead, memory bandwidth, transfer overhead, precision, warm-up, or measurement noise. If no unusual result appears, say so and cite the relevant table.

## Conclusion

Complete this paragraph after reviewing the measurements: summarize how problem size, precision, data transfer, and intermediate arrays affected performance on the tested system. Do not report GPU conclusions if no GPU measurements were produced.

## Reproduction

See `README.md`. Run `python benchmarks/run_benchmarks.py` and then `python benchmarks/generate_report.py` to refresh the measured tables and environment details.
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    if not gpu_measured:
        print("No GPU timings found. Report tables show missing GPU measurements; do not treat them as results.")
    print(f"Wrote report draft to {args.output}")


if __name__ == "__main__":
    main()
