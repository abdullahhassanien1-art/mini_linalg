"""
04_matrix_matrix_mult.py
------------------------
Slide Deck Section 5 (Slides 21-24):
Out-of-core Matrix-Matrix Multiplication (`A @ B`):
  - Zero-copy lazy transpose (`.T`) and how it swaps `chunks` metadata.
  - Case 1: Tall-and-skinny Gram matrix `G = X.T @ X` -> huge input, tiny `(P, P)`
    output that safely fits in RAM with `.compute()`.
  - Case 2: Large output matrix `C = A @ B` -> output itself is huge, so chunks
    are streamed directly to disk with `.to_zarr(...)` instead of `.compute()`.
"""

import shutil
from pathlib import Path
import numpy as np
import dask.array as da


def main() -> None:
    print("=" * 72)
    print("1. HOW TRANSPOSE (.T) AFFECTS CHUNK METADATA WITHOUT COPYING DATA")
    print("=" * 72)
    rng = da.random.RandomState(123)
    X = rng.standard_normal(size=(500_000, 40), chunks=(100_000, 40))
    XT = X.T
    print(f"X  : shape={X.shape},  chunksize={X.chunksize},  numblocks={X.numblocks}")
    print(f"X.T: shape={XT.shape}, chunksize={XT.chunksize}, numblocks={XT.numblocks}")

    print("\n" + "=" * 72)
    print("2. CASE 1: TALL-AND-SKINNY GRAM MATRIX G = X.T @ X (TINY OUTPUT)")
    print("=" * 72)
    # X is (500,000 x 40) = 160 MB across 5 chunks of 32 MB each.
    # G = X.T @ X is (40 x 40) = 12.8 KB!
    # Mathematically: G = sum_{k=0}^{4} X_k.T @ X_k
    G_lazy = X.T @ X
    print(f"G_lazy : shape={G_lazy.shape}, nbytes={G_lazy.nbytes} bytes")
    G = G_lazy.compute()
    # Diagonal entries of X.T @ X for N(0,1) entries should be close to N = 500,000
    print(f"Computed G shape={G.shape}; mean diagonal entry = {np.mean(np.diag(G)):.1f} (expected ~500000)")

    print("\n" + "=" * 72)
    print("3. CASE 2: LARGE OUTPUT C = A @ B STREAMED DIRECTLY TO ZARR ON DISK")
    print("=" * 72)
    A = da.random.RandomState(1).standard_normal(size=(2_000, 1_500), chunks=(500, 500))
    B = da.random.RandomState(2).standard_normal(size=(1_500, 2_000), chunks=(500, 500))
    C_lazy = A @ B
    print(f"C_lazy : shape={C_lazy.shape}, chunksize={C_lazy.chunksize}, numblocks={C_lazy.numblocks}")

    out_path = Path("demo_matmul_output.zarr")
    if out_path.exists():
        shutil.rmtree(out_path)

    try:
        # Streams each (500 x 500) output tile to disk as soon as it finishes!
        C_lazy.to_zarr(str(out_path), overwrite=True)
        C_reloaded = da.from_zarr(str(out_path))
        corner = C_reloaded[:3, :3].compute()
        print(f"Streamed C to '{out_path}' without holding all of C in RAM!")
        print("Top-left 3x3 corner read back lazily from Zarr:\n", corner)
    except ImportError:
        print("Install `zarr` (`pip install zarr`) to test streaming `.to_zarr()`.")
    finally:
        if out_path.exists():
            shutil.rmtree(out_path)


if __name__ == "__main__":
    main()
