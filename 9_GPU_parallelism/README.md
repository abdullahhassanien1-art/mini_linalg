# GPU Parallelism Homework

This folder contains the NumPy and CuPy implementations, repeatable benchmarks, and a technical report draft for the GPU parallelism assignment.

## Contents

- `src/metrics.py` — mean absolute difference, maximum absolute difference, and relative Euclidean difference for NumPy and CuPy.
- `benchmarks/run_benchmarks.py` — correctness check, CPU/GPU timing, end-to-end transfer timing, and the explicit-intermediate comparison.
- `benchmarks/generate_report.py` — builds report tables from the measured CSV files.
- `report.md` — report draft and interpretation prompts. GPU results are intentionally not invented; generate the measured tables on a CUDA-capable machine.

## Requirements

- Python 3.10 or later
- NumPy
- An NVIDIA GPU and a compatible CUDA environment for the CuPy measurements

Install NumPy:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then install the CuPy package that matches the CUDA version on the machine. For example, on a CUDA 12 environment:

```bash
python -m pip install cupy-cuda12x
```

Use the matching CuPy package for other CUDA versions. The current packaging environment has no CuPy/CUDA GPU, so the benchmark script can produce CPU timings here, but genuine GPU measurements must be collected on a compatible machine.

## Run the benchmarks

From this folder, run:

```bash
python benchmarks/run_benchmarks.py \
  --sizes 10000 100000 1000000 10000000 \
  --dtypes float32 float64 \
  --repeats 7 \
  --warmup 2 \
  --output-dir results
```

The script uses the same fixed-seed NumPy input arrays for both implementations. It checks numerical equivalence before timing. GPU compute-only timing keeps the input arrays on the GPU. End-to-end timing includes copying the input arrays to the GPU, calculating one metric, and copying that result back to the CPU. GPU operations are synchronized around each measurement. The script writes:

- `results/benchmark_results.csv`
- `results/intermediate_results.csv`
- `results/environment.txt`

If the machine has no usable GPU, the script still records CPU timings and leaves GPU timing fields empty. Do not interpret empty fields as zero or as measured results.

To reduce the workload or avoid memory pressure, use fewer/smaller sizes, for example:

```bash
python benchmarks/run_benchmarks.py --sizes 10000 100000 1000000 --repeats 5
```

## Generate the report tables

After running the benchmark, create or refresh the report draft:

```bash
python benchmarks/generate_report.py --results-dir results --output report.md
```

Review the discussion prompts in `report.md` and write the conclusions that match the measured results. Record the machine/GPU and software environment, and do not claim a GPU speedup if the end-to-end measurements do not show one.

## Metric definitions

For arrays `a` and `b` of length `N`:

- Mean absolute difference: `mean(abs(a - b))`
- Maximum absolute difference: `max(abs(a - b))`
- Relative Euclidean difference: `sqrt(sum((a - b)^2)) / sqrt(sum(a^2))`

The direct-expression comparison is not assumed to be kernel fusion. CuPy may still allocate temporary arrays or launch multiple kernels for an expression; interpret the timings for the specific GPU and CuPy version tested.
