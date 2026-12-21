# GPU Parallelism Homework — Technical Report

> **Measurement note:** this package was prepared in an environment without CuPy or a CUDA GPU. No GPU measurements are claimed. Run the benchmark on a CUDA-capable machine and refresh this report with `python benchmarks/generate_report.py` before submitting it.

## Objective

Implement three difference metrics for two one-dimensional datasets with NumPy on the CPU and CuPy on the GPU. Compare increasing dataset sizes, compute-only and end-to-end timing, and `float32` and `float64` precision. Also compare implementations with explicit intermediate arrays and direct expressions.

## Methodology

- Generate each input pair once with NumPy using a fixed seed (`42` by default); use those same arrays for the CPU and GPU calculations.
- Calculate mean absolute difference, maximum absolute difference, and relative Euclidean difference.
- Measure CPU execution with arrays in host memory. Measure GPU compute-only time with the input arrays already resident on the GPU. Measure end-to-end GPU time with input transfers to the GPU, calculation, and return of the scalar metric to the CPU included.
- Run warm-up iterations and synchronize GPU work around each timed operation. Report the median of repeated measurements.
- Verify NumPy and CuPy results agree within precision-appropriate tolerances before timing.
- For the intermediate-array comparison, use CuPy with `float32` by default. Compare explicit named arrays with direct expressions for each metric.

## Environment

Run the benchmark to record the actual Python, NumPy, CuPy, CUDA, and GPU information. Do not replace missing GPU data with estimates.

## Results

Run `python benchmarks/run_benchmarks.py`, followed by `python benchmarks/generate_report.py`. The generated report tables contain CPU time, GPU compute-only time, GPU end-to-end time, speedups, and intermediate-array timings for every measured size, precision, and metric.

## Discussion

1. **Effect of dataset size:** Use the measured table to explain how execution time and speedup change as the dataset grows. State whether and at what size GPU compute-only time becomes lower than CPU time.
2. **Data transfers:** Compare compute-only and end-to-end GPU measurements. Explain how host/device transfers affect the speedup and any crossover size.
3. **Reduction operations:** All three metrics use reductions: mean absolute difference uses a mean reduction, maximum absolute difference uses a maximum reduction, and relative Euclidean difference uses sums followed by square roots and division. Element-wise operations produce values independently at each index; reductions combine values across indices into one or a small number of outputs.
4. **Intermediate arrays:** Compare the explicit-intermediate and direct-expression times for each metric. Discuss temporary allocation, memory traffic, kernel launches, and the tested CuPy implementation. Direct expressions do not necessarily mean that CuPy fuses all operations into one kernel.
5. **Unexpected behavior:** Identify any unexpected measurement and discuss plausible explanations such as launch overhead, memory bandwidth, transfer cost, precision, warm-up, or measurement noise. If results follow the expected trend, state that and refer to the table.

## Conclusion

Complete this section after inspecting the measurements. Summarize how problem size, precision, transfers, and intermediate arrays affected performance on the tested hardware. Do not make GPU performance claims until GPU timings have been collected.

## Reproduction

See `README.md` for installation, benchmark, and report-generation commands.
