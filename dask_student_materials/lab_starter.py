"""
lab_starter.py
--------------
1-Hour Master's Laboratory Challenge: Out-of-Core Linear Regression with Dask
==============================================================================

Problem Specification
---------------------
We want to recover an unknown parameter vector `w_true` in R^80 from a synthetic
linear regression model:

    y = X @ w_true + noise

where:
  - `X` has shape `(2_500_000, 80)` in `float64` -> **1.60 GB** raw matrix size!
  - `noise ~ N(0, 0.25^2)` has shape `(2_500_000,)` -> **20.0 MB**.
  - Normal Equations:
        G = X.T @ X      (shape: 80 x 80 -> only 51.2 KB!)
        c = X.T @ y      (shape: 80      -> only 640 bytes!)
        Solve G @ w_hat = c

Your Engineering Constraints
----------------------------
1. **Peak RAM Budget**: Total process-tree Peak RSS (measured every 10 ms by
   `PeakMemoryMonitor`) MUST stay strictly `<= 350.0 MB`.
2. **Numerical Accuracy**: Relative L2 error `||w_hat - w_true||_2 / ||w_true||_2`
   MUST be `< 1.0e-3`.
3. **Single-Pass Efficiency**: Evaluate `G` and `c` together in a single pass
   over `X` using `dask.compute(...)`.

How to Run
----------
- Test your Dask implementation:
      python lab_starter.py
- (Optional) Watch naive NumPy blow past the 350 MB memory cap:
      python lab_starter.py --run-naive
"""

import os

# Prevent nested BLAS/OpenMP thread oversubscription before importing NumPy.
for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_var] = "1"


import argparse
import numpy as np
import dask
import dask.array as da

from mem_guard import PeakMemoryMonitor

# Fixed challenge problem constants (DO NOT MODIFY)
N_SAMPLES: int = 2_500_000
N_FEATURES: int = 80
NOISE_STD: float = 0.25
SEED_X: int = 2026
SEED_NOISE: int = 2027
MEM_LIMIT_MB: float = 350.0


def make_ground_truth_weights(n_features: int = N_FEATURES) -> np.ndarray:
    """Deterministic ground-truth weight vector w_true in R^P (tiny: 640 bytes)."""
    rng = np.random.default_rng(12345)
    return rng.uniform(-2.0, 2.0, size=(n_features,)).astype(np.float64)


def solve_naive_numpy(w_true: np.ndarray) -> np.ndarray:
    """
    Baseline eager NumPy solver.
    Allocates the entire 1.60 GB matrix X in RAM at once -> FAILS the 350 MB cap!
    """
    rng_x = np.random.RandomState(SEED_X)
    rng_n = np.random.RandomState(SEED_NOISE)

    X = rng_x.standard_normal(size=(N_SAMPLES, N_FEATURES))  # 1,600 MB right here!
    noise = NOISE_STD * rng_n.standard_normal(size=(N_SAMPLES,))
    y = X @ w_true + noise

    G = X.T @ X
    c = X.T @ y
    return np.linalg.solve(G, c)


def solve_out_of_core_dask(w_true: np.ndarray) -> np.ndarray:
    """
    Solve the 1.60 GB regression out of core under the 350 MiB Peak RSS cap.
    """
    # Each X block is 50,000 x 80 x 8 bytes = 30.5 MiB. One worker bounds
    # concurrent working memory while keeping the computation out of core.
    ROW_CHUNK = 50_000
    NUM_WORKERS = 1

    rng_x = da.random.RandomState(SEED_X)
    X = rng_x.standard_normal(
        size=(N_SAMPLES, N_FEATURES),
        chunks=(ROW_CHUNK, N_FEATURES),
    )

    rng_noise = da.random.RandomState(SEED_NOISE)
    noise = NOISE_STD * rng_noise.standard_normal(
        size=(N_SAMPLES,),
        chunks=(ROW_CHUNK,),
    )

    # Build the lazy target vector without materializing X or y in full.
    y = X @ w_true + noise

    # The small normal-equation outputs share the same chunked X computation.
    G_lazy = X.T @ X
    c_lazy = X.T @ y

    # Compute both quantities together so Dask reuses the shared X chunks.
    with dask.config.set(scheduler="threads", num_workers=NUM_WORKERS):
        G, c = dask.compute(G_lazy, c_lazy)
    w_hat = np.linalg.solve(G, c)
    return w_hat


def main() -> None:
    parser = argparse.ArgumentParser(description="1-Hour Dask Memory-Bounded Regression Lab")
    parser.add_argument(
        "--run-naive",
        action="store_true",
        help="Run the eager 1.6 GB NumPy baseline to observe it exceed the 350 MB cap.",
    )
    parser.add_argument(
        "--limit-mb",
        type=float,
        default=MEM_LIMIT_MB,
        help=f"Peak RSS limit in MiB (default: {MEM_LIMIT_MB:.1f} MB).",
    )
    args = parser.parse_args()

    w_true = make_ground_truth_weights()
    raw_x_mb = (N_SAMPLES * N_FEATURES * 8) / (1024.0 * 1024.0)

    print("=" * 76)
    print("OUT-OF-CORE LINEAR REGRESSION CHALLENGE")
    print(f"Dataset shape : ({N_SAMPLES:,} x {N_FEATURES}) float64 -> {raw_x_mb:,.1f} MiB (1.60 GB)")
    print(f"Memory budget : Peak RSS <= {args.limit_mb:.1f} MiB")
    print("=" * 76)

    solver_fn = solve_naive_numpy if args.run_naive else solve_out_of_core_dask
    mode_label = "NAIVE EAGER NUMPY" if args.run_naive else "OUT-OF-CORE DASK"
    print(f"Running solver mode: {mode_label} ...")

    with PeakMemoryMonitor(limit_mb=args.limit_mb, poll_interval_s=0.01) as monitor:
        w_hat = solver_fn(w_true)

    rel_err = float(np.linalg.norm(w_hat - w_true) / np.linalg.norm(w_true))
    acc_passed = rel_err < 1.0e-3

    print("-" * 76)
    print(monitor.summary())
    print(
        f"[{'PASS' if acc_passed else 'FAIL'}] Relative L2 weight error: "
        f"{rel_err:.6e} (threshold: < 1.0e-3)"
    )
    print("-" * 76)

    if monitor.passed and acc_passed:
        print("CONGRATULATIONS! Both memory budget and numerical accuracy checks PASSED!")
    else:
        print("Challenge not yet passed — inspect the diagnostics above and tune your solution.")


if __name__ == "__main__":
    main()
