"""
03_matrix_vector_mult.py
------------------------
Slide Deck Section 4 (Slides 17-20):
Out-of-core Matrix-Vector Multiplication (`y = A @ x`):
  - Strategy A: Horizontal row-strips `chunks=(row_block, N)`
  - Strategy B: 2D tiles `chunks=(row_block, col_block)` with partial sums
"""

import numpy as np
import dask.array as da


def main() -> None:
    M, N = 200_000, 500  # 200,000 x 500 float64 = 800 MB logical matrix

    print("=" * 72)
    print("STRATEGY A: HORIZONTAL ROW-STRIPS (BEST WHEN N FITS EASILY IN RAM)")
    print("=" * 72)
    rng_a = da.random.RandomState(0)
    # Each chunk is (25,000 x 500) * 8 bytes = 100 MB; full row sits in one block
    A_strips = rng_a.standard_normal(size=(M, N), chunks=(25_000, N))
    x_full = da.ones((N,), chunks=(N,), dtype=np.float64)

    y_strips = A_strips @ x_full
    print(f"A_strips.shape     : {A_strips.shape}, chunksize={A_strips.chunksize}, numblocks={A_strips.numblocks}")
    print(f"x_full.shape       : {x_full.shape}, chunksize={x_full.chunksize}")
    print(f"y_strips.shape     : {y_strips.shape}, chunksize={y_strips.chunksize}, numblocks={y_strips.numblocks}")
    print(f"Total DAG tasks    : {len(y_strips.__dask_graph__())}")

    print("\n" + "=" * 72)
    print("STRATEGY B: 2D TILES (REQUIRED WHEN BOTH M AND N ARE VERY LARGE)")
    print("=" * 72)
    rng_b = da.random.RandomState(0)
    # Now split columns into blocks of 125 as well (8 x 4 = 32 matrix tiles)
    A_tiles = rng_b.standard_normal(size=(M, N), chunks=(25_000, 125))
    # Crucial: x chunk length MUST match A's column chunk length (125) for clean alignment
    x_tiled = da.ones((N,), chunks=(125,), dtype=np.float64)

    y_tiles = A_tiles @ x_tiled
    print(f"A_tiles.shape      : {A_tiles.shape}, chunksize={A_tiles.chunksize}, numblocks={A_tiles.numblocks}")
    print(f"x_tiled.shape      : {x_tiled.shape}, chunksize={x_tiled.chunksize}")
    print(f"y_tiles.shape      : {y_tiles.shape}, chunksize={y_tiles.chunksize}, numblocks={y_tiles.numblocks}")
    print(f"Total DAG tasks    : {len(y_tiles.__dask_graph__())} (includes partial products + row reductions)")

    # Verify numerical results on a smaller test problem with identical NumPy values
    A_np = np.random.default_rng(7).standard_normal((1_000, 120))
    x_np = np.random.default_rng(8).standard_normal((120,))
    y_ref = A_np @ x_np

    y_da_strip = (da.from_array(A_np, chunks=(250, 120)) @ da.from_array(x_np, chunks=(120,))).compute()
    y_da_tile = (da.from_array(A_np, chunks=(250, 30)) @ da.from_array(x_np, chunks=(30,))).compute()

    print("\nVerification against NumPy `A @ x`:")
    print(f"  Max abs diff (row-strips): {np.max(np.abs(y_ref - y_da_strip)):.2e}")
    print(f"  Max abs diff (2D tiles)  : {np.max(np.abs(y_ref - y_da_tile)):.2e}")


if __name__ == "__main__":
    main()
