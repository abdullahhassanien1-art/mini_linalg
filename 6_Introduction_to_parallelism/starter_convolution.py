"""
starter_convolution.py — Student Starter Template (Local-Image Edition)
-----------------------------------------------------------------------
Independent Mini-Project: Parallel 2D Image Convolution & Synchronization
Effort: ~1.5h in-class + up to 1.5h self-paced at home.

Required Local Files in Working Directory:
  - `utilities.py`
  - `small_image.png` (600 x 800 grayscale PNG for Milestones 1-3A & Bonus)
  - `large_image.png` (1600 x 2400 grayscale PNG for Milestone 3B scaling)

Instructions:
  - Complete each TODO section in order (Milestones 1 -> 3, plus Optional Bonus).
  - Run this file frequently: built-in `assert` checks verify correctness at
    every milestone before moving to the next one.
  - Keep the `if __name__ == "__main__":` guard intact so `multiprocessing`
    works safely on Windows, macOS, and Linux.
"""

from __future__ import annotations

import threading
import time
from multiprocessing import Lock, Process, shared_memory
import numpy as np

from utilities import (
    DEFAULT_LARGE_IMAGE,
    DEFAULT_SMALL_IMAGE,
    get_kernels,
    load_grayscale_image,
    plot_comparison,
)

try:
    from numba import get_num_threads, njit, prange, set_num_threads
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False


# ==============================================================================
# MILESTONE 1 (25 pts): Sequential Baseline & Row-Wise Domain Decomposition
# ==============================================================================
def convolve_sequential(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Compute valid 5x5 2D convolution on interior pixels [2..H-2, 2..W-2)."""
    H, W = img.shape
    out = np.zeros((H, W), dtype=np.float64)

    for r in range(2, H - 2):
        for c in range(2, W - 2):
            acc = 0.0
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    acc += img[r + dr, c + dc] * kernel[dr + 2, dc + 2]
            out[r, c] = acc

    return out


def make_row_chunks(
    num_workers: int, start_row: int = 2, end_row: int | None = None
) -> list[tuple[int, int]]:
    """Split row range [start_row, end_row) into `num_workers` disjoint slices.

    For 5x5 convolution on an image of height H, call with:
        make_row_chunks(num_workers, start_row=2, end_row=H - 2)
    For full-image operations (such as the Optional Bonus histogram), call with:
        make_row_chunks(num_workers, start_row=0, end_row=H)

    Note: The final chunk must absorb any remainder rows if not evenly divisible.
    """
    if end_row is None:
        raise ValueError("Please pass end_row explicitly.")
    total_rows = end_row - start_row   # total number of rows
    rows_per_worker = total_rows // num_workers   # divison of work 

    chunks = []   # empty array to be filled
    for i in range(num_workers):
        r0 = start_row + i * rows_per_worker
        if i == num_workers - 1:  # checks if last worker
            r1 = end_row
        else:
            r1 = r0 + rows_per_worker
        chunks.append((r0, r1))
    return chunks


def convolve_row_range(
    img: np.ndarray, kernel: np.ndarray, out: np.ndarray, r_start: int, r_end: int
) -> None:
    """Compute 5x5 convolution ONLY for rows `r` in [r_start, r_end)."""
    _, W = img.shape
    for r in range(r_start, r_end):
        for c in range(2, W - 2):
            acc = 0.0
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    acc += img[r + dr, c + dc] * kernel[dr + 2, dc + 2]
            out[r, c] = acc


# ==============================================================================
# MILESTONE 2 (20 pts): Threading Experiment (Testing the GIL)
# ==============================================================================
def convolve_threads(
    img: np.ndarray, kernel: np.ndarray, num_workers: int = 4
) -> np.ndarray:
    """Run row-chunked 5x5 convolution across `num_workers` Python threads."""
    out = np.zeros_like(img)
    H, _ = img.shape   # picture size with only rows
    chunks = make_row_chunks(num_workers, start_row=2, end_row=H - 2)

    threads = []
    for r0, r1 in chunks:        # going through the 4 bands one at a time
        t = threading.Thread(target=convolve_row_range, args=(img, kernel, out, r0, r1))
        threads.append(t)

    for t in threads:  #start all the threads
        t.start()
    for t in threads:  # wait until all threads are finished
        t.join()

    return out


# ==============================================================================
# MILESTONE 3A (30 pts): Multiprocessing + Zero-Copy SharedMemory
# ==============================================================================
def _mp_shm_worker(
    shm_img_name: str,
    shm_out_name: str,
    shape: tuple[int, int],
    kernel: np.ndarray,
    r_start: int,
    r_end: int,
) -> None:
    """Worker process: attaches to existing SharedMemory buffers and computes slice."""
    shm_img = shared_memory.SharedMemory(name=shm_img_name) #open the image block
    shm_out = shared_memory.SharedMemory(name=shm_out_name) #open the output block
    try:
        img_view = np.ndarray(shape, dtype=np.float64, buffer=shm_img.buf)
        out_view = np.ndarray(shape, dtype=np.float64, buffer=shm_out.buf)
        convolve_row_range(img_view, kernel, out_view, r_start, r_end)  #do the convolution
        del img_view, out_view
    finally:
        shm_img.close()
        shm_out.close()


def convolve_multiprocessing_shm(
    img: np.ndarray, kernel: np.ndarray, num_workers: int = 4
) -> np.ndarray:
    """Run row-chunked 5x5 convolution across `num_workers` processes using SharedMemory."""
    H, _ = img.shape   #number of rows in the picture
    shm_img = shared_memory.SharedMemory(create=True, size=img.nbytes)  #shared block for the image
    shm_out = shared_memory.SharedMemory(create=True, size=img.nbytes) #shared block for the output
    try:
        img_shared = np.ndarray(img.shape, dtype=np.float64, buffer=shm_img.buf)  #image block as an array
        out_shared = np.ndarray(img.shape, dtype=np.float64, buffer=shm_out.buf)  #output block as an array
        img_shared[:] = img  #copy the image into the shared memory
        out_shared[:] = 0.0  #output with zeros

        chunks = make_row_chunks(num_workers, start_row=2, end_row=H - 2)
        processes = []
        for r0, r1 in chunks:  
            p = Process(
                target=_mp_shm_worker,
                args=(shm_img.name, shm_out.name, img.shape, kernel, r0, r1),
            )
            processes.append(p)

        for p in processes:
            p.start()
        for p in processes:
            p.join()

        result = out_shared.copy()
        del img_shared, out_shared
    finally:
        shm_img.close()
        shm_img.unlink()
        shm_out.close()
        shm_out.unlink()

    return result  #the finished output image


# ==============================================================================
# MILESTONE 3B (25 pts): Native OpenMP-Style SMP with Numba (`prange`)
# ==============================================================================
if NUMBA_AVAILABLE:
    @njit(parallel=True)
    def convolve_numba(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Parallel 5x5 convolution using Numba `prange` across rows."""
        H, W = img.shape
        out = np.zeros((H, W), dtype=np.float64)
        for r in prange(2, H - 2):
            for c in range(2, W - 2):
                acc = 0.0
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        acc += img[r + dr, c + dc] * kernel[dr + 2, dc + 2]
                out[r, c] = acc
        return out

    @njit(parallel=True)
    def image_energy_numba(out: np.ndarray) -> float:
        """Parallel reduction computing sum_{r,c} out[r, c]^2."""
        H, W = out.shape
        total = 0.0
        for r in prange(H):
            for c in range(W):
                total += out[r, c] * out[r, c]
        return total


# ==============================================================================
# OPTIONAL BONUS (+15 pts): Non-Obvious Parallelism (256-Bin Brightness Histogram)
# ==============================================================================
# Problem: Count how many pixels fall into each brightness bin:
#     b = max(0, min(255, int(img[r, c] * 255.0)))
# Unlike convolution, write destinations `hist[b]` depend on pixel values and
# collide across workers! Implement and compare 3 multi-process versions below:
#   1. `histogram_mp_broken`  (5 pts): Shared `hist[256]` WITHOUT locks -> data race!
#   2. `histogram_mp_locked`  (5 pts): Shared `hist[256]` WITH `multiprocessing.Lock` -> exact, slow!
#   3. `histogram_mp_private` (5 pts): Per-worker private `local_hist[256]` merged at end -> exact, fast!

def histogram_sequential(img: np.ndarray) -> np.ndarray:
    """Reference single-core 256-bin brightness histogram."""
    hist = np.zeros(256, dtype=np.int64)
    H, W = img.shape
    for r in range(H):
        for c in range(W):
            b = max(0, min(255, int(img[r, c] * 255.0)))
            hist[b] += 1
    return hist


def histogram_mp_broken(img: np.ndarray, num_workers: int = 4) -> np.ndarray:
    """Optional Bonus Part 1 (5 pts): Unsynchronized shared `hist[256]` in SharedMemory.

    Spawn `num_workers` processes over row chunks [0, H) that increment a shared
    `hist[b] += 1` WITHOUT any lock. Observe that `hist.sum() < H * W` (lost updates!).
    """
    # TODO (Optional Bonus Part 1): Implement unsynchronized multi-process histogram
    raise NotImplementedError("Optional Bonus Part 1: Implement histogram_mp_broken")


def histogram_mp_locked(img: np.ndarray, num_workers: int = 4) -> np.ndarray:
    """Optional Bonus Part 2 (5 pts): Shared `hist[256]` protected by `multiprocessing.Lock`.

    Pass a `Lock()` to each worker so `with lock: hist[b] += 1` is atomic.
    Verify `np.array_equal(hist, ref_hist)` and measure the lock contention slowdown!
    """
    # TODO (Optional Bonus Part 2): Implement lock-protected multi-process histogram
    raise NotImplementedError("Optional Bonus Part 2: Implement histogram_mp_locked")


def histogram_mp_private(img: np.ndarray, num_workers: int = 4) -> np.ndarray:
    """Optional Bonus Part 3 (5 pts): Lock-free privatization across `num_workers` processes.

    Each worker allocates a private `local_hist = np.zeros(256, dtype=np.int64)`,
    counts its assigned rows with ZERO locks, and copies its 256-bin result into
    row `worker_id` of a SharedMemory array of shape `(num_workers, 256)`.
    The main process sums across `axis=0` after joining all workers.
    """
    # TODO (Optional Bonus Part 3): Implement lock-free privatized multi-process histogram
    raise NotImplementedError("Optional Bonus Part 3: Implement histogram_mp_private")


# ==============================================================================
# MAIN BENCHMARK & SELF-VERIFICATION HARNESS
# ==============================================================================
def main() -> None:
    kernels = get_kernels()
    edge_kernel = kernels["edges"]

    # Local 600x800 image keeps pure-Python Milestones 1-3A fast (~3-4s per run)
    img_small = load_grayscale_image(DEFAULT_SMALL_IMAGE)
    H, W = img_small.shape
    print(f"Loaded '{DEFAULT_SMALL_IMAGE}': shape={(H, W)}, dtype={img_small.dtype}\n")

    # --- Milestone 1 ---
    t0 = time.perf_counter()
    ref_out = convolve_sequential(img_small, edge_kernel)
    t_seq = time.perf_counter() - t0
    print(f"[M1] Sequential Python time       : {t_seq:.3f} s")

    chunks = make_row_chunks(num_workers=4, start_row=2, end_row=H - 2)
    chunked_out = np.zeros_like(img_small)
    for r0, r1 in chunks:
        convolve_row_range(img_small, edge_kernel, chunked_out, r0, r1)
    assert np.allclose(ref_out, chunked_out), "Milestone 1 chunking mismatch!"
    print("[M1] Chunked verification         : PASSED")

    # --- Milestone 2 ---
    t0 = time.perf_counter()
    convolve_threads(img_small, edge_kernel, num_workers=1)
    t_thr1 = time.perf_counter() - t0
    print(f"[M2] 1-Thread Python time         : {t_thr1:.3f} s")

    t0 = time.perf_counter()
    thr_out = convolve_threads(img_small, edge_kernel, num_workers=4)
    t_thr = time.perf_counter() - t0
    assert np.allclose(ref_out, thr_out), "Milestone 2 threading mismatch!"
    print(f"[M2] 4-Thread Python time         : {t_thr:.3f} s (Speedup: {t_seq / t_thr:.2f}x)")
    print(f"[M2] Speedup 1 -> 4 threads       : {t_thr1 / t_thr:.2f}x")

    # --- Milestone 3A ---
    # time with 1 process, to compare with 4 processes
    t0 = time.perf_counter()
    convolve_multiprocessing_shm(img_small, edge_kernel, num_workers=1)
    t_mp1 = time.perf_counter() - t0
    print(f"[M3A] 1-Process SharedMemory time : {t_mp1:.3f} s")

    t0 = time.perf_counter()
    mp_out = convolve_multiprocessing_shm(img_small, edge_kernel, num_workers=4)
    t_mp = time.perf_counter() - t0
    assert np.allclose(ref_out, mp_out), "Milestone 3A SharedMemory mismatch!"
    print(f"[M3A] 4-Process SharedMemory time : {t_mp:.3f} s (Speedup: {t_seq / t_mp:.2f}x)")
    print(f"[M3A] Speedup 1 -> 4 processes    : {t_mp1 / t_mp:.2f}x")

    # --- Milestone 3B ---
    if NUMBA_AVAILABLE:
        # Warm-up JIT compilation (excluded from timing!)
        warm = np.ascontiguousarray(img_small[:20, :20])
        _ = convolve_numba(warm, edge_kernel)
        _ = image_energy_numba(warm)

        t0 = time.perf_counter()
        nb_out = convolve_numba(img_small, edge_kernel)
        energy = image_energy_numba(nb_out)
        t_nb = time.perf_counter() - t0
        assert np.allclose(ref_out, nb_out), "Milestone 3B Numba mismatch!"
        print(
            f"[M3B] Numba prange SMP (600x800)  : {t_nb:.5f} s "
            f"(Speedup vs Seq: {t_seq / t_nb:.1f}x, Energy: {energy:.2f})"
        )

        # Also benchmark Numba on the local high-resolution image (1600x2400)
        img_large = load_grayscale_image(DEFAULT_LARGE_IMAGE)
        t0 = time.perf_counter()
        nb_large_out = convolve_numba(img_large, edge_kernel)
        energy_large = image_energy_numba(nb_large_out)
        t_nb_large = time.perf_counter() - t0
        print(
            f"[M3B] Numba prange SMP (1600x2400): {t_nb_large:.5f} s "
            f"(Energy: {energy_large:.2f})"
        )

        # Numba on the large image: 1 thread vs all threads
        def best_time(runs=5):
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                convolve_numba(img_large, edge_kernel)
                times.append(time.perf_counter() - t0)
            return min(times)

        n_threads = get_num_threads()
        t_all = best_time()
        set_num_threads(1)
        t_one = best_time()
        set_num_threads(n_threads)
        print(
            f"[M3B] Numba large, 1 vs {n_threads} threads : {t_one:.5f} s vs "
            f"{t_all:.5f} s (Speedup: {t_one / t_all:.2f}x)"
        )

        # Save visual comparison plot
        plot_comparison(
            img_small,
            nb_out,
            title="5x5 Edge Detection (Numba SMP)",
            save_path="result.png",
        )
    else:
        print("Numba not installed — install with `pip install numba` for Milestone 3B.")

    # --- Optional Bonus Self-Check (runs if implemented) ---
    try:
        t0 = time.perf_counter()
        ref_hist = histogram_sequential(img_small)
        t_h_seq = time.perf_counter() - t0

        broken_hist = histogram_mp_broken(img_small, num_workers=4)

        t0 = time.perf_counter()
        locked_hist = histogram_mp_locked(img_small, num_workers=4)
        t_h_lock = time.perf_counter() - t0

        t0 = time.perf_counter()
        private_hist = histogram_mp_private(img_small, num_workers=4)
        t_h_priv = time.perf_counter() - t0

        assert np.array_equal(ref_hist, locked_hist), "Bonus locked histogram mismatch!"
        assert np.array_equal(ref_hist, private_hist), "Bonus private histogram mismatch!"
        print("\n[Bonus] 256-Bin Histogram Results:")
        print(f"  Expected pixel count : {H * W:,}")
        print(f"  Broken (no lock) sum : {broken_hist.sum():,} (lost {H * W - broken_hist.sum():,} updates!)")
        print(f"  Sequential time      : {t_h_seq:.4f} s")
        print(f"  Locked (4 procs)     : {t_h_lock:.4f} s")
        print(f"  Private (4 procs)    : {t_h_priv:.4f} s (Speedup vs Locked: {t_h_lock / t_h_priv:.2f}x)")
    except NotImplementedError:
        print("\n[Bonus] Optional histogram challenge not yet implemented (skipped).")


if __name__ == "__main__":
    main()
