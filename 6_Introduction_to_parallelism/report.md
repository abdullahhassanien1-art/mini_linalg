# Parallel 2D Image Convolution

Machine: MacBook Pro, Intel Core i5-7360U (2 cores, 4 threads), 8 GB RAM, Python 3.12, NumPy 2.3.5, Numba 0.62.1. The parallel versions use 4 workers on the 600 × 800 image.

## Results

| Version | Time (s) | Speedup vs T_seq | Speedup from 1 to 4 workers |
|---|---|---|---|
| Sequential (T_seq) | 9.716 | 1.00× | |
| Threads (T_threads) | 7.554 | 1.29× | 1.06× |
| Processes + SharedMemory (T_mp) | 5.263 | 1.85× | 1.56× |
| Numba prange (T_numba) | 0.00222 | about 4400× | |

Every version gives the same output as the sequential one (checked with `np.allclose`). On the large 1600 × 2400 image, Numba took 0.025 s.

The sequential version was the first thing measured, before the CPU had reached full speed, so it came out slower than the 1-thread run (8.04 s) and the 1-process run (8.20 s). For that reason the last column, which compares 1 and 4 workers of the same kind, is the fairer comparison.

## Threads and the GIL

Python's Global Interpreter Lock (GIL) allows only one thread to run Python code at a time. The four threads take turns on the CPU, so they finish only slightly faster than a single thread. No lock is needed, because each thread writes only to its own rows of the output.

## Processes and SharedMemory

Each process has its own Python interpreter with its own GIL, so the four processes can run at the same time. The image and the output are kept in SharedMemory. Every process opens the memory by its name and reads it as a NumPy array, so the image is not copied for each worker. Each worker writes its own rows. The main process then copies the result out and calls `close()` and `unlink()` inside a `finally` block, so the memory is always freed. The speedup is 1.56× and not closer to 4×, because the laptop has only 2 physical cores and starting the processes and copying the image take extra time.

## Numba

Numba compiles the loop to machine code, and most of the speed comes from this. `prange` also splits the rows across the cores: on the large image, going from 1 thread to 4 made it 2.05× faster, which fits the 2 physical cores. The energy sum is a reduction, meaning each thread keeps its own subtotal and Numba adds them together at the end. Numba is called once on a small contiguous array before the timer starts, so the time does not include compilation.
