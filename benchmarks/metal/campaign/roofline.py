"""The sustained DRAM copy ceiling the campaign's report and Track 3 quote.

A uint4 copy kernel moves 2 GiB and then 8 GiB (bytes counted = read +
write); each size runs six samples per threadgroup size (128, 256, 512,
1024), in alternating order, each sample the wall time of one launch and a
synchronize.  The roof is the largest per-size median at the largest size
(``roof_gbps``).  It needs 16 GiB of free unified memory: the run refuses to
start below 60 % free memory.

usage: python -m benchmarks.metal.campaign.roofline OUT.jsonl
"""

from __future__ import annotations

import json
import operator
from pathlib import Path
import statistics
import sys
import time
from typing import Any

from .system import memory_free_pct

CODE = r"""
#include <metal_stdlib>
using namespace metal;
kernel void copy4(const device uint4* src [[buffer(0)]],
                  device uint4* dst [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
  dst[i] = src[i];
}
"""
COUNTS = (1 << 26, 1 << 28)  # uint4 elements: 2 GiB and 8 GiB moved
GROUP_SIZES = (128, 256, 512, 1024)
SAMPLES = 6
MIN_FREE_PERCENT = 60


def measure() -> list[dict[str, object]]:
    """One record per size: samples (ms) and GB/s per threadgroup size."""
    # Imported here: roof_gbps, which reads a finished measurement, is used
    # by processes that never touch the GPU.
    import torch

    records: list[dict[str, object]] = []
    f = torch.mps.compile_shader(CODE)
    for n in COUNTS:
        # A uint4 per invocation, allocated as four int32 elements.
        x = torch.full((4 * n,), -18731, device="mps", dtype=torch.int32)
        y = torch.empty_like(x)
        assert x.data_ptr() % 16 == y.data_ptr() % 16 == 0
        timings: dict[int, list[float]] = {}
        for t in GROUP_SIZES:
            f.copy4(x, y, threads=n, group_size=t)
            torch.mps.synchronize()
        for i in range(SAMPLES):
            for t in GROUP_SIZES if i % 2 == 0 else GROUP_SIZES[::-1]:
                now = time.perf_counter_ns()
                f.copy4(x, y, threads=n, group_size=t)
                torch.mps.synchronize()
                timings.setdefault(t, []).append((time.perf_counter_ns() - now) / 1e6)
        assert y[0].item() == y[-1].item() == -18731
        records.append(
            {
                "copy_bytes_including_rw": n * 32,
                "samples_ms": timings,
                "GB_per_s": {
                    t: n * 32 / statistics.median(ms) / 1e6 for t, ms in timings.items()
                },
            }
        )
        del x, y
        torch.mps.empty_cache()
    return records


def roof_record(path: Path) -> dict[str, Any]:
    """The record of a ``measure`` output that sets the roof: the largest size."""
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return max(lines, key=operator.itemgetter("copy_bytes_including_rw"))


def roof_gbps(path: Path) -> float:
    """The roof: the best threadgroup size at the largest size."""
    return max(roof_record(path)["GB_per_s"].values())


def main(argv: list[str]) -> None:
    (out,) = argv
    free = memory_free_pct()
    if free is None or free < MIN_FREE_PERCENT:
        raise SystemExit(
            f"the copy roofline needs {MIN_FREE_PERCENT}% free memory; {free}% is free"
        )
    lines = [json.dumps(r) for r in measure()]
    Path(out).write_text("\n".join(lines) + "\n")
    print(f"roofline: {roof_gbps(Path(out)):.1f} GB/s -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
