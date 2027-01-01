"""The GLM-5.4 TP4 modules' ``main()``: the check on every rank of any world (one
GPU: one rank's shard of the TP4 layer, its all-reduces over one rank; four: the
served group), then the timing."""

from __future__ import annotations

import os
from typing import Any
from typing import Callable

from pretuned_kernels.megakernels._distributed import initialize
from pretuned_kernels.megakernels._distributed import initialize_group
from pretuned_kernels.megakernels._qwen3_5_tp4 import SIGNAL_PAD_BYTES
import torch.distributed as dist


def run_main(
    kernel_name: str,
    correctness_check: Callable[..., None],
    benchmark: Callable[..., dict[str, Any]],
    verbose: bool,
    check_only: bool,
) -> dict[str, Any]:
    """The check, then the timing (``check_only``: the check alone;
    ``BENCH_ONLY=1``: the timing alone), on ``WORLD_SIZE`` ranks."""
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local, group = initialize_group(kernel_name)
    else:
        _rank, _local, group = initialize(
            kernel_name=kernel_name,
            world_size=world,
            signal_pad_bytes=SIGNAL_PAD_BYTES,
        )
    try:
        if os.environ.get("BENCH_ONLY") != "1":
            correctness_check(group, verbose=verbose)
        return {} if check_only else benchmark(group, verbose=verbose)
    finally:
        dist.destroy_process_group()
