"""
05_memory_control_and_multi_compute.py
--------------------------------------
Slide Deck Section 6 (Slides 25-27):
Three critical engineering rules for predictable memory & runtime with Dask:
  Rule 1: Pin BLAS threads (`OMP_NUM_THREADS=1`, etc.) BEFORE importing NumPy so
          Dask worker threads do not spawn N x N nested BLAS threads.
  Rule 2: Bound concurrent Dask worker threads (`num_workers`) because Peak RAM
          scales linearly with `num_workers * working_set_per_chunk`.
  Rule 3: Evaluate shared outputs together via `dask.compute(out1, out2)` instead
          of calling `out1.compute()` and `out2.compute()` separately!
"""

import os

# RULE 1: Pin inner BLAS / OpenMP threads BEFORE importing numpy!
for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import time
import numpy as np
import dask
import dask.array as da

import sys
from pathlib import Path

# Allow importing mem_guard from parent directory when executed from examples/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mem_guard import PeakMemoryMonitor


def main() -> None:
    N, P = 1_000_000, 60  # 480 MB logical matrix X
    ROW_CHUNK = 100_000   # 48 MB per chunk

    rng = da.random.RandomState(42)
    X = rng.standard_normal(size=(N, P), chunks=(ROW_CHUNK, P))
    w_true = np.linspace(-1.0, 1.0, P)
    y = X @ w_true

    G_lazy = X.T @ X
    c_lazy = X.T @ y

    print("=" * 72)
    print("ANTI-PATTERN: TWO SEPARATE .compute() CALLS (GENERATES X TWICE!)")
    print("=" * 72)
    with dask.config.set(scheduler="threads", num_workers=2):
        with PeakMemoryMonitor(limit_mb=None) as mon_sep:
            t0 = time.perf_counter()
            G_1 = G_lazy.compute()
            c_1 = c_lazy.compute()
            dt_sep = time.perf_counter() - t0
    print(f"Separate .compute() time: {dt_sep:.2f} s | {mon_sep.summary()}")

    print("\n" + "=" * 72)
    print("BEST PRACTICE: SINGLE-PASS dask.compute(G_lazy, c_lazy)")
    print("=" * 72)
    with dask.config.set(scheduler="threads", num_workers=2):
        with PeakMemoryMonitor(limit_mb=None) as mon_joint:
            t0 = time.perf_counter()
            G_2, c_2 = dask.compute(G_lazy, c_lazy)
            dt_joint = time.perf_counter() - t0
    print(f"Joint dask.compute time : {dt_joint:.2f} s | {mon_joint.summary()}")
    print(f"Max diff between methods: {np.max(np.abs(G_1 - G_2)):.2e}, {np.max(np.abs(c_1 - c_2)):.2e}")
    print(f"Speedup from sharing X chunks in one pass: {dt_sep / max(dt_joint, 1e-9):.2f}x")


if __name__ == "__main__":
    main()
