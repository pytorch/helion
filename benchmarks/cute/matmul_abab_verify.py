"""Interleaved ABAB verify for one matmul variant: helion-cute vs a baseline.

Runs both implementations alternately in ONE process on ONE GPU so thermal
drift hits both sides equally; reports per-round pairs and the ratio of the
two sides' median readings (``ratio``; ``paired_ratios`` has each round's).
This is the ground-truth measurement for variants near the goal bar, where
one-sided drift between separately-run processes is enough to flip a verdict.

The problem, the Helion call, the aten expression and the quack-direct call
are the ones compare_matmul_backends.py times for the same --epilogue; each
side's result is checked against the harness's reference before the rounds.

Usage:
    python benchmarks/cute/matmul_abab_verify.py \
        --m 4096 --n 4096 --k 4096 --dtype bfloat16 \
        --helion-config-file <path with helion.Config(...) repr> \
        --baseline aten --rounds 5

For --baseline quack-direct, pass --quack-config '{"tile_m": 256, ...}'.

--timer picks what a round reads:

- ``event`` (the default): the harness's timer (its ``_do_bench``:
  triton.testing.do_bench's loop with the events recorded on a stream
  fetched once), a CUDA event on either side of each call behind an L2
  flush.
- ``kernel``: helion.autotuner.benchmarking.do_bench(l2_flush_mode="kernel"),
  the timer the autotuner ranks kernels under 64 us by. Every call follows
  the same L2 flush, and a sample is the device time of the kernels the call
  launched, first start to last end, read from the CUDA activity trace.
- ``stream``: the wall time a call adds to a queued stream. The loop is
  do_bench's without its events, ``[L2 flush][call]`` repeated, and the
  reading is its wall time per iteration minus that of the flush alone
  (measured in the same round). Nothing is left out: host time, the
  launch's latency on the device and the kernels are all in the wall time,
  and no event sits between the flush and the call.

Event times cannot settle two launch-bound kernels. On GB300 an event
behind a kernel reads the kernel's end on a 2.048 us grid, so a reading
moves in steps of that size, and inside a step it follows the byte alignment
of the launch in the timing loop's command stream rather than the kernel
(the same kernel reads 16.4 to 17.4 us by the size of an unused parameter).
The trace resolves 32 ns and repeats to 0.1%: bf16 2048^3, a Helion kernel
13.29 us against cuBLAS's 13.10 us in every round, where the event rounds of
the same process read 0.951 to 1.006 of cuBLAS. The trace leaves out what
the event reading holds beside the kernels (the launch's latency on the
device, and host time once the host is slower than the device), so it
settles implementations whose event readings sit in one step, not a call
whose host side is the slow one. (The event readings by parameter size in
this docstring were taken from processes that the scheduler placed: on
that host the far NUMA node of the GPU. From the GPU's node, where
``--timing-cpus gpu-node`` now puts this tool, the size moves the reading
about half as far: 448, 576, 640, 896 and 1856 bytes read 16.26 to 16.60 us
there and 16.52 to 16.98 us from the far node.)

The stream timer settles such a pair by the whole call. Its wall time over
thousands of iterations repeats to 0.01 us, and it does not see the launch's
alignment (the figures below were taken with a flush buffer of 256e6 bytes,
5% under the 256 MiB of do_bench's own buffer, which the timer clears
now): bf16 2048^3 on GB300, one process, five interleaved rounds, a
Helion kernel with 448, 576, 832 and 1856 bytes of parameters (the extra
bytes unused) reads 17.11, 16.89, 16.74 and 16.78 us by events and 49.317,
49.314, 49.313 and 49.314 us per ``[flush][call]`` by wall time; cuBLAS
reads 16.72 us by events and 49.667 us by wall time. Per-call events put
cuBLAS 0.4 us ahead of that kernel, the wall time of the same calls 0.35 us
behind it. While the device is the slower side of the loop (about 37 us of
flush plus the kernels against the host's time per iteration) host time is
hidden behind it, as it is under do_bench's knee; the JSON line reports the
host's time per iteration beside each period, and a period no longer than
it is the host's time, not the device's.

The JSON line it ends with names what was measured: the shape, both pinned
configs, the timer and its windows, the GPU and the commit of the tree it
ran from.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
from typing import Any
from typing import Callable
from typing import cast

os.environ["HELION_BACKEND"] = "cute"

import torch

import helion
from helion.autotuner import benchmarking


def _thermal_warmup(seconds: float) -> None:
    w = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < seconds:
        for _ in range(40):
            w = w @ w
        torch.cuda.synchronize()


def _stream_reading(
    fn: Callable[[], object] | None,
    cache: torch.Tensor,
    *,
    warmup_ms: int,
    rep_ms: int,
) -> tuple[float, float]:
    """Wall time per iteration of ``[flush][fn]`` (the flush alone for None)
    in ms, and the host's time per iteration in ms: how long it takes to
    issue a short burst to an idle device, which does not wait for it.
    ``cache`` is do_bench's own flush buffer, cleared as do_bench clears
    it."""
    from triton import runtime

    clear_cache = cast("Any", runtime.driver.active).clear_cache

    def issue(count: int) -> float:
        start = time.perf_counter()
        for _ in range(count):
            clear_cache(cache)
            if fn is not None:
                fn()
        return time.perf_counter() - start

    def loop(count: int) -> float:
        torch.cuda.synchronize()
        start = time.perf_counter()
        issue(count)
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / count

    estimate = loop(100)
    loop(max(100, int(warmup_ms * 1e-3 / estimate)))
    period = loop(max(200, int(rep_ms * 1e-3 / estimate)))
    torch.cuda.synchronize()
    host = issue(32) / 32
    torch.cuda.synchronize()
    return period * 1e3, host * 1e3


def _checked_reading(side: str, ms: float, timer: str, round_index: int) -> float:
    """``ms`` where it is a time, finite and above zero; the run ends
    otherwise.  A kernel window that the activity trace could not read is
    ``inf`` (``benchmarking.do_bench``), and a stream period no longer than
    the flush alone leaves nothing for the call: either would enter the
    medians, the ratios and the JSON line as a measurement."""
    if not (math.isfinite(ms) and ms > 0.0):
        raise SystemExit(
            f"round{round_index}: the {timer} timer read {ms!r} ms for {side}, "
            "which is no measurement; no result is reported for this run"
        )
    return ms


def _git(tree: Path, *args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(tree), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _provenance() -> dict[str, Any]:
    """Where and on what the rounds ran: the GPU, and the tree helion was
    imported from with its commit and whether tracked files differ from it."""
    tree = Path(helion.__file__).resolve().parents[1]
    status = _git(tree, "status", "--porcelain", "--untracked-files=no")
    device = torch.cuda.current_device()
    return {
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "helion_tree": str(tree),
        "helion_commit": _git(tree, "rev-parse", "HEAD"),
        "helion_tree_dirty": None if status is None else bool(status),
        "torch_version": torch.__version__,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def main() -> None:
    import compare_matmul_backends as harness  # pyrefly: ignore [missing-import]

    from helion._testing import import_example

    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), required=True
    )
    parser.add_argument(
        "--epilogue",
        choices=[e for e in harness.MATMUL_EPILOGUES if e != "scaled_mm"],
        default="none",
    )
    parser.add_argument("--helion-config-file", required=True)
    parser.add_argument("--baseline", choices=("aten", "quack-direct"), required=True)
    parser.add_argument("--quack-config", default=None)
    parser.add_argument("--quack-path", default=None)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup-ms", type=int, default=400)
    parser.add_argument("--rep-ms", type=int, default=400)
    parser.add_argument(
        "--timer", choices=("event", "kernel", "stream"), default="event"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--timing-cpus",
        choices=("gpu-node", "inherit"),
        default="gpu-node",
        help="As compare_matmul_backends.py --timing-cpus.",
    )
    args = parser.parse_args()
    # Before the first tensor on the device: the context has to be created
    # on the GPU's node as well.
    harness._restrict_timing_cpus(args)

    from triton import runtime

    def bench(fn: Callable[[], torch.Tensor]) -> float:
        if args.timer == "kernel":
            ms = benchmarking.do_bench(
                fn, warmup=args.warmup_ms, rep=args.rep_ms, l2_flush_mode="kernel"
            )
        else:
            ms = harness._do_bench(fn, warmup_ms=args.warmup_ms, rep_ms=args.rep_ms)
        assert isinstance(ms, float)
        return ms

    provenance = _provenance()
    dtype, a, b, bias, residual = harness._make_matmul_problem(args)
    expected = harness._matmul_expected(args, a, b, bias, residual, dtype)

    matmul = import_example("matmul").matmul

    config_src = Path(args.helion_config_file).read_text().strip()
    helion_config = eval(config_src, {"helion": helion})
    kernel_args = harness._helion_matmul_args(args, a, b, bias, residual)
    bound = matmul.bind(kernel_args)
    bound.env.config_spec.tcgen05.search_enabled = True
    bound.set_config(helion_config)
    helion_fn = lambda: bound(*kernel_args)  # noqa: E731

    baseline_fn: Callable[[], torch.Tensor]
    # The tensors the baseline's call reads (the input check changes them).
    baseline_inputs = (a, b, bias, residual)
    qcfg: dict[str, Any] | None = None
    if args.baseline == "aten":
        if dtype == torch.float32:
            torch.backends.cuda.matmul.allow_tf32 = True
        baseline_fn = lambda: harness._apply_epilogue(  # noqa: E731
            args, a @ b, bias, residual, dtype
        )
    else:
        if args.quack_config is None:
            parser.error("--baseline quack-direct needs --quack-config")
        qcfg = json.loads(args.quack_config)
        # The harness's own quack-direct call (same seed: the same problem,
        # in tensors of its own).
        prepared = harness._prepare_quack_direct(args, qcfg)
        baseline_fn = prepared.run
        baseline_inputs = prepared.inputs

    for impl, fn, inputs in (
        ("helion-cute", helion_fn, (a, b, bias, residual)),
        (args.baseline, baseline_fn, baseline_inputs),
    ):
        harness._check_close(fn(), expected, dtype)
        harness._check_reads_call_inputs(args, impl, fn, inputs, expected, dtype)
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    _thermal_warmup(8.0)
    if args.timer == "kernel":
        # do_bench falls back to event times where it cannot read the trace:
        # the rounds would then be on another scale than the one asked for.
        unready = benchmarking.kernel_timer_unready_reason()
        if unready is not None:
            raise SystemExit(f"--timer kernel: {unready}")

    flops = 2.0 * args.m * args.n * args.k
    helion_ms: list[float] = []
    base_ms: list[float] = []
    # --timer stream: each round's periods (flush, flush + helion, flush +
    # baseline) and the host's time per iteration of the two calls' loops.
    stream: dict[str, list[float]] = {
        key: []
        for key in (
            "flush_period_ms",
            "helion_period_ms",
            "baseline_period_ms",
            "helion_host_ms",
            "baseline_host_ms",
        )
    }
    cache = (
        cast("Any", runtime.driver.active).get_empty_cache_for_benchmark()
        if args.timer == "stream"
        else None
    )
    for r in range(args.rounds):
        if cache is not None:
            windows = {"warmup_ms": args.warmup_ms, "rep_ms": args.rep_ms}
            flush, _host = _stream_reading(None, cache, **windows)
            helion_period, helion_host = _stream_reading(helion_fn, cache, **windows)
            base_period, base_host = _stream_reading(baseline_fn, cache, **windows)
            stream["flush_period_ms"].append(flush)
            stream["helion_period_ms"].append(helion_period)
            stream["baseline_period_ms"].append(base_period)
            stream["helion_host_ms"].append(helion_host)
            stream["baseline_host_ms"].append(base_host)
            hm = helion_period - flush
            bm = base_period - flush
        else:
            hm = bench(helion_fn)
            bm = bench(baseline_fn)
        helion_ms.append(_checked_reading("helion", hm, args.timer, r))
        base_ms.append(_checked_reading(args.baseline, bm, args.timer, r))
        print(
            f"round{r}: helion {flops / hm / 1e9:.1f} TF "
            f"baseline {flops / bm / 1e9:.1f} TF ratio {bm / hm:.4f}",
            flush=True,
        )
    hmed = statistics.median(helion_ms)
    bmed = statistics.median(base_ms)
    result = {
        "shape": {"m": args.m, "n": args.n, "k": args.k, "dtype": args.dtype},
        "epilogue": args.epilogue,
        "baseline": args.baseline,
        "helion_config": config_src,
        "quack_config": qcfg,
        "rounds": args.rounds,
        "timer": args.timer,
        "warmup_ms": args.warmup_ms,
        "rep_ms": args.rep_ms,
        "seed": args.seed,
        "timing_cpus": args.timing_cpus,
        "timing_cpu_list": args.timing_cpu_list,
        **provenance,
        "helion_median_ms": hmed,
        "baseline_median_ms": bmed,
        "helion_tflops": flops / hmed / 1e9,
        "baseline_tflops": flops / bmed / 1e9,
        "ratio": bmed / hmed,
        "paired_ratios": [bm / hm for hm, bm in zip(helion_ms, base_ms, strict=True)],
        "helion_ms": helion_ms,
        "baseline_ms": base_ms,
    }
    if cache is not None:
        result.update(stream)
        result["period_ratio"] = statistics.median(
            stream["baseline_period_ms"]
        ) / statistics.median(stream["helion_period_ms"])
    print(json.dumps(result))


if __name__ == "__main__":
    main()
