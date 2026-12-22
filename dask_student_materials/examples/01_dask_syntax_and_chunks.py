"""
01_dask_syntax_and_chunks.py
----------------------------
Slide Deck Section 1 (Slides 3-8):
Explicit comparison of `numpy.ndarray` vs. `dask.array.Array`:
  - Byte footprint calculations (`float64` = 8 bytes)
  - `shape`, `dtype`, `nbytes`, `chunksize`, `numblocks`, and `chunks`
  - Uneven chunk remainders at array boundaries
  - Lazy evaluation (`.compute()`) and immutability (`da.where`)
"""

import numpy as np
import dask.array as da


def main() -> None:
    print("=" * 72)
    print("1. EAGER NUMPY ARRAY vs. LAZY DASK ARRAY METADATA")
    print("=" * 72)

    # Small NumPy example first so we don't blow up RAM
    x_np = np.ones((10_000,), dtype=np.float64)
    print(f"NumPy array allocated immediately in RAM: {x_np.nbytes} bytes")

    # Now define a 105-element Dask array with chunk length 25 to inspect uneven boundaries
    x_da = da.ones((105,), chunks=(25,), dtype=np.float64)
    print("\nDask array with uneven boundary (N=105, chunks=(25,)):")
    print(f"  type(x_da)     : {type(x_da)}")
    print(f"  x_da.shape     : {x_da.shape}")
    print(f"  x_da.dtype     : {x_da.dtype}")
    print(f"  x_da.nbytes    : {x_da.nbytes} bytes (logical size if materialized)")
    print(f"  x_da.chunksize : {x_da.chunksize} (nominal maximum chunk shape)")
    print(f"  x_da.numblocks : {x_da.numblocks} (number of blocks along each axis)")
    print(f"  x_da.chunks    : {x_da.chunks} (exact tuple of block sizes per axis!)")

    print("\n" + "=" * 72)
    print("2. DEFINING A VIRTUAL 8.0 GB ARRAY IN ZERO RAM")
    print("=" * 72)
    # 1,000,000,000 float64 numbers = 8.0 GB logical size!
    # Chunk size 10,000,000 float64 numbers = 80.0 MB per chunk.
    huge = da.zeros((1_000_000_000,), chunks=(10_000_000,), dtype=np.float64)
    print(f"Logical dataset size : {huge.nbytes / 1e9:.2f} GB")
    print(f"Single chunk size    : {np.prod(huge.chunksize) * 8 / 1e6:.2f} MB")
    print(f"Total chunks in graph: {huge.numblocks[0]} chunks")
    print("(Notice that defining `huge` took ~1 millisecond and allocated 0 MB of data!)")

    print("\n" + "=" * 72)
    print("3. LAZY REDUCTION vs. .compute()")
    print("=" * 72)
    rng = da.random.RandomState(42)
    samples = rng.standard_normal(size=(5_000_000,), chunks=(1_000_000,))
    lazy_mean = samples.mean()
    print(f"Before .compute() -> lazy_mean is: {lazy_mean!r}")

    eager_mean = lazy_mean.compute()
    print(f"After  .compute() -> eager_mean is: {eager_mean:.6f} (type: {type(eager_mean)})")

    print("\n" + "=" * 72)
    print("4. IMMUTABILITY / FUNCTIONAL UPDATES WITH da.where")
    print("=" * 72)
    arr = da.arange(10, chunks=(4,))
    # Instead of mutating a huge array in place, build a new lazy graph expression:
    clipped = da.where(arr > 5, 5, arr)
    print("Original array :", arr.compute())
    print("Clipped  array :", clipped.compute())


if __name__ == "__main__":
    main()
