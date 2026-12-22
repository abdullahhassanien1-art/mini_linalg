"""
mem_guard.py
------------
Portable cross-OS (Linux, macOS, Windows) peak Resident Set Size (RSS) memory
monitor using `psutil`.

Why a background polling thread + child-process aggregation?
1. Python's built-in `tracemalloc` only tracks Python-level heap allocations and
   can miss C/Fortran buffers allocated inside NumPy, OpenBLAS/MKL, or Zarr, as
   well as memory allocated in spawned child worker processes.
2. Linux's `resource.getrusage` behaves inconsistently across macOS (bytes vs KB)
   and is unavailable on Windows.
3. Polling `psutil.Process.memory_info().rss` across the main process AND any
   child processes every 10 ms works identically on Windows, macOS, and Linux.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Optional

try:
    import psutil
except ImportError as exc:
    raise ImportError(
        "The 'psutil' package is required for cross-OS memory measurement. "
        "Install it with: pip install psutil"
    ) from exc


def current_tree_rss_bytes(root_pid: Optional[int] = None) -> int:
    """
    Return the sum of Resident Set Size (RSS) in bytes for `root_pid`
    (defaults to current process) plus all of its recursive child processes.
    """
    pid = os.getpid() if root_pid is None else root_pid
    total_rss = 0
    try:
        root_proc = psutil.Process(pid)
        procs = [root_proc] + root_proc.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0

    for proc in procs:
        try:
            total_rss += proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            # A short-lived worker process may exit while we iterate
            continue
    return total_rss


class PeakMemoryMonitor:
    """
    Context manager that samples total process-tree RSS in a background thread
    and verifies whether peak memory stayed below `limit_mb` (in MiB, 1024^2 B).

    Usage
    -----
    >>> with PeakMemoryMonitor(limit_mb=350.0, poll_interval_s=0.01) as mon:
    ...     run_computation()
    >>> print(mon.summary())
    """

    BYTES_PER_MB = 1024.0 * 1024.0

    def __init__(
        self,
        limit_mb: Optional[float] = 350.0,
        poll_interval_s: float = 0.01,
        raise_on_exceed: bool = False,
    ) -> None:
        self.limit_mb = limit_mb
        self.poll_interval_s = poll_interval_s
        self.raise_on_exceed = raise_on_exceed

        self.baseline_mb: float = 0.0
        self.peak_mb: float = 0.0
        self.elapsed_s: float = 0.0
        self.num_samples: int = 0

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_time: float = 0.0
        self._pid = os.getpid()

    @property
    def peak_delta_mb(self) -> float:
        """Net peak memory growth above the baseline RSS at context entry."""
        return max(0.0, self.peak_mb - self.baseline_mb)

    @property
    def passed(self) -> bool:
        """True if no limit was set or peak RSS stayed at or below `limit_mb`."""
        if self.limit_mb is None:
            return True
        return self.peak_mb <= self.limit_mb

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            rss_mb = current_tree_rss_bytes(self._pid) / self.BYTES_PER_MB
            if rss_mb > self.peak_mb:
                self.peak_mb = rss_mb
            self.num_samples += 1
            self._stop_event.wait(self.poll_interval_s)

    def __enter__(self) -> "PeakMemoryMonitor":
        initial_mb = current_tree_rss_bytes(self._pid) / self.BYTES_PER_MB
        self.baseline_mb = initial_mb
        self.peak_mb = initial_mb
        self.num_samples = 1
        self._stop_event.clear()
        self._start_time = time.perf_counter()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="PeakMemoryMonitorThread",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # Take one final sample before stopping the monitor thread
        final_mb = current_tree_rss_bytes(self._pid) / self.BYTES_PER_MB
        if final_mb > self.peak_mb:
            self.peak_mb = final_mb
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.elapsed_s = time.perf_counter() - self._start_time

        if exc_type is None and self.raise_on_exceed and not self.passed:
            raise MemoryError(
                f"Peak RSS ({self.peak_mb:.1f} MB) exceeded budget "
                f"({self.limit_mb:.1f} MB)!"
            )

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        limit_str = f"{self.limit_mb:.1f} MB" if self.limit_mb is not None else "None"
        return (
            f"[{status}] Peak RSS: {self.peak_mb:.1f} MB "
            f"(Baseline: {self.baseline_mb:.1f} MB, "
            f"Net Delta: +{self.peak_delta_mb:.1f} MB, "
            f"Budget: {limit_str}, "
            f"Time: {self.elapsed_s:.2f} s, "
            f"Samples: {self.num_samples})"
        )
