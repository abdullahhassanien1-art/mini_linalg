"""
02_vector_sum_and_dag.py
------------------------
Slide Deck Section 2 & 3 (Slides 9-16):
  1. Out-of-core sum of two vectors (`c = a + b`) and reduction (`c.sum()`).
  2. Inspecting the actual Directed Acyclic Graph (DAG) Python dictionary.
  3. Mismatched chunk sizes (`chunks=(4,)` + `chunks=(3,)`) -> automatic splitting.
  4. Measuring the scheduling overhead cost of overly tiny chunks (~0.5 ms/task).
"""

import time
import pprint
import dask.array as da


def main() -> None:
    print("=" * 72)
    print("1. INSPECTING THE RAW DAG DICTIONARY FOR c = a + b")
    print("=" * 72)
    a_small = da.ones((12,), chunks=(4,), name="a")
    b_small = da.full((12,), 2.0, chunks=(4,), name="b")
    c_small = a_small + b_small

    dag_dict = dict(c_small.__dask_graph__())
    print(f"Number of tasks in DAG for 3 chunks of `a`, `b`, and `a + b`: {len(dag_dict)}")
    print("Raw task entries (key -> task specification):")
    pprint.pprint(dag_dict)
    print("Computed result:", c_small.compute())

    print("\n" + "=" * 72)
    print("2. WHAT HAPPENS WHEN CHUNK SIZES DO NOT MATCH?")
    print("=" * 72)
    u = da.ones((12,), chunks=(4,), name="u")   # blocks of (4, 4, 4)
    v = da.ones((12,), chunks=(3,), name="v")   # blocks of (3, 3, 3, 3)
    w = u + v
    print(f"u.chunks : {u.chunks} ({u.numblocks[0]} blocks)")
    print(f"v.chunks : {v.chunks} ({v.numblocks[0]} blocks)")
    print(f"w.chunks : {w.chunks} ({w.numblocks[0]} fragmented sub-blocks!)")
    print("Lesson: Always align chunk sizes of conformable axes to avoid DAG bloat!")

    print("\n" + "=" * 72)
    print("3. SLICE CULLING ADVANTAGE OF THE DAG")
    print("=" * 72)
    big_a = da.arange(100_000_000, chunks=(10_000_000,), dtype="float64")
    big_b = da.ones(100_000_000, chunks=(10_000_000,), dtype="float64")
    big_c = big_a + big_b
    t0 = time.perf_counter()
    # Only chunk 0 is evaluated! Chunks 1..9 are never allocated or computed.
    first_five = big_c[:5].compute()
    dt = time.perf_counter() - t0
    print(f"First 5 elements of 800 MB vector sum: {first_five} (computed in {dt*1e3:.1f} ms)")

    print("\n" + "=" * 72)
    print("4. THE COST OF THE DAG: SCHEDULING OVERHEAD ON TINY CHUNKS")
    print("=" * 72)
    n_elem = 2_000_000

    # Good chunking: 10 chunks
    x_good = da.ones(n_elem, chunks=(200_000,))
    y_good = da.ones(n_elem, chunks=(200_000,))
    t0 = time.perf_counter()
    res_good = (x_good + y_good).sum().compute()
    dt_good = time.perf_counter() - t0

    # Bad chunking: 5,000 tiny chunks of 400 floats each!
    x_tiny = da.ones(n_elem, chunks=(400,))
    y_tiny = da.ones(n_elem, chunks=(400,))
    t0 = time.perf_counter()
    res_tiny = (x_tiny + y_tiny).sum().compute()
    dt_tiny = time.perf_counter() - t0

    print(f"Well-sized chunks (10 chunks)   : {dt_good*1e3:7.1f} ms (sum={res_good:.0f})")
    print(f"Overly tiny chunks (5000 chunks): {dt_tiny*1e3:7.1f} ms (sum={res_tiny:.0f})")
    print(f"Slowdown from Python DAG overhead: {dt_tiny / max(dt_good, 1e-9):.1f}x slower!")


if __name__ == "__main__":
    main()
