"""Timing measurements for docs/validation.md.

Run from the project root:  .venv/bin/python docs/benchmark.py [rounds] [--frames N]

Needs the real scan A in data/ and its saved result in results/; neither is part of
the repository. Measures the run of the scan with 1 to 4 processes (file in the page
cache, the other scan evicted from it so that the two do not compete for memory), a
plain copy of the file out of the cache, and one core on 4096 patterns. Every run is
compared with the saved result, bit for bit.

A round takes about 1.5 minutes. --frames N uses only the first N patterns: a quick
check that everything works, not a measurement. Close other programs first; the numbers
move a lot with the state of the computer.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from strain4d.detect import load_result, process
from strain4d.io import load4dmrc

ROOT = Path(__file__).resolve().parent.parent

SCAN = ROOT / "data" / "scan_a.mrc"
OTHER = ROOT / "data" / "scan_b.mrc"
SAVED = ROOT / "results" / "scan_a_lattice.npz"
PER_FRAME = ("origin", "G", "n_peaks", "resid", "i0", "peak_counts")


def evict(path):
    """Ask the kernel to drop a file from the page cache (works only while nobody has it mapped)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def clock_mhz():
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    return np.mean([float(line.split(":")[1]) for line in lines if line.startswith("cpu MHz")])


def print_memory(label):
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":")
        info[key] = int(value.split()[0]) // 1024
    print(f"[{label}] available {info['MemAvailable']} MB, page cache {info['Cached']} MB, "
          f"swap used {info['SwapTotal'] - info['SwapFree']} MB", flush=True)


def matches(result, saved):
    """True if a run over the first patterns of the scan is bit for bit the saved result."""
    n = len(result["indices"])
    same = all(np.array_equal(result[key], saved[key][:n], equal_nan=True) for key in PER_FRAME)
    return same and np.array_equal(result["peaks"], saved["peaks"][:saved["peak_counts"][:n].sum()])


def main():
    parser = argparse.ArgumentParser(description="Time the processing of scan A.")
    parser.add_argument("rounds", nargs="?", type=int, default=3)
    parser.add_argument("--frames", type=int, help="use only the first N patterns (quick check, not a measurement)")
    args = parser.parse_args()
    missing = [str(p.relative_to(ROOT)) for p in (SCAN, SAVED) if not p.exists()]
    if missing:
        sys.exit("This script needs the real scan and its saved result; missing:\n  " + "\n  ".join(missing))

    data = load4dmrc(SCAN)
    saved = load_result(SAVED)
    origin, G = saved["start_origin"], saved["start_G"]
    n = min(args.frames or data.n_frames, data.n_frames)
    frames = np.arange(n)
    full = n == data.n_frames
    if full and OTHER.exists():
        evict(OTHER)

    process(data.data, origin, G, indices=frames, n_jobs=2, progress=False)  # fills the page cache
    print_memory("scan A in the page cache")
    for k in range(args.rounds):
        for jobs in (2, 4, 1, 3):
            if full:
                time.sleep(10)  # let the processor cool down
            before = clock_mhz()
            t = time.perf_counter()
            result = process(data.data, origin, G, indices=frames, n_jobs=jobs, progress=False)
            dt = time.perf_counter() - t
            print(f"round {k + 1}: {jobs} processes {dt:6.2f} s, {n / dt:5.0f} patterns/s, "
                  f"identical to the saved result: {matches(result, saved)}, "
                  f"clock {before:.0f} -> {clock_mhz():.0f} MHz", flush=True)

    t = time.perf_counter()
    for start in range(0, n, 1024):
        np.array(data.data[start:min(start + 1024, n)])
    print(f"copy of {n} patterns out of the page cache, block by block: {time.perf_counter() - t:.2f} s")

    rows = np.arange(96 * 256, 112 * 256) if full else frames[:4096]  # 4096 consecutive patterns
    best = np.inf
    for _ in range(3):
        t = time.perf_counter()
        process(data.data, origin, G, indices=rows, n_jobs=1, progress=False)
        best = min(best, time.perf_counter() - t)
    print(f"one core, {len(rows)} patterns: {1e6 * best / len(rows):.0f} us per pattern")
    print_memory("end")
    data.close()


if __name__ == "__main__":
    main()
