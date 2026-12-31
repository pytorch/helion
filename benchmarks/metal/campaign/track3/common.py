# ruff: noqa: ANN401
"""What Track 3's per-graph processes share: the 51 pinned points, a graph
loaded onto MPS with its seeded inputs, the output comparison, the paired
timing loop and the Inductor options of the Helion arms.

The graphs are better-benchmark's (``repros/canonical/<id>/repro.py`` at
``BETTER_BENCHMARK_COMMIT``, found through ``BETTER_BENCHMARK_ROOT`` as for
``benchmarks/cute/better_benchmark``); the 51 points are the graphs
``benchmarks/cute/better_benchmark/inductor_pretuned`` holds, each at the
shape its ``SHAPE`` line names, sized by ``selection.json``'s ``total_bytes``
(the bytes the graph's CUDA kernels stream).
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import itertools
import json
import linecache
import math
import operator
import re
import statistics
import subprocess
import sys
import time
import traceback
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable

from benchmarks.cute.better_benchmark import common as bb_common

if TYPE_CHECKING:
    from collections.abc import Iterator
    import types

GIB = 2**30
SUITE = bb_common.INDUCTOR_PRETUNED_DIR
# better-benchmark's commit the graphs, shapes and the large graphs' streamed
# references were checked against, which pins.json records for the published
# numbers. Track 3 holds the checkout to it (campaign.better_benchmark_problem)
# and names it to bb_common.bb_path: selection.json's better_benchmark_commit,
# the pin of the CuTe ports' scripts, is a later commit with the same repros/.
BETTER_BENCHMARK_COMMIT = "f65c998a8bcee982ccbf67b52fd9788bbae7b1bb"

# The Helion arms: helion.inductor generating Metal kernels, the stock arm's
# options otherwise. "helion" runs every kernel at its default config; "tuned"
# replaces autotune_effort with "quick" (a bounded search, see campaign.py).
OPTIONS = {
    "cuda_backend": "helion",
    "helion.backend": "metal",
    "helion.autotune_effort": "none",
    "helion.tune_in_subprocess": False,
    "helion.tune_in_sequence": False,
    "helion.native_matmul": False,
    "assert_indirect_indexing": False,
}


def check_registration() -> None:
    """helion.inductor registers its MPS scheduling when imported; check that
    it is the MPS device's scheduling, so the Helion arms generate Helion
    kernels and the stock arm stock Inductor's."""
    from torch._inductor.codegen import common

    import helion.inductor as hi

    scheduling = common.device_codegens["mps"].scheduling
    assert scheduling is hi._MpsScheduling, scheduling


@functools.cache
def repro_harness() -> types.ModuleType:
    """better-benchmark's ``repro_harness`` (its input and policy readers)."""
    bb_common.bb_path(BETTER_BENCHMARK_COMMIT)
    return importlib.import_module("repro_harness")


def points() -> Iterator[tuple[str, str]]:
    """(graph id, shape id) of the 51 pinned points."""
    for pin in sorted(SUITE.glob("*.py")):
        match = re.search(r"^SHAPE = '([^']+)'", pin.read_text(), re.MULTILINE)
        assert match is not None, pin
        yield pin.stem, match[1]


def cuda_stream_sizes() -> dict[tuple[str, str], int]:
    """Bytes each point's CUDA kernels stream (selection.json)."""
    manifest = json.loads(bb_common.SELECTION_PATH.read_text())["kernels"]
    return {(x["repro"], x["shape"]): x["total_bytes"] for x in manifest}


def memory_free_percent() -> int:
    out = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True)
    match = re.search(r"free percentage: (\d+)%", out)
    assert match is not None, out
    return int(match[1])


def ram_bytes() -> int:
    return int(
        subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True)
    )


def graph_path(repro_id: str) -> Any:
    root = bb_common.bb_path(BETTER_BENCHMARK_COMMIT)
    return root / "repros" / "canonical" / repro_id / "repro.py"


def load(
    repro_id: str, shape: str, target: str = "mps"
) -> tuple[Any, dict[str, Any], dict[str, Any], int]:
    """The graph's module on ``target`` (its CUDA device replaced, nothing
    else changed), the shape's input config, its Inductor compile policy and
    the number of ATen ops in the graph."""
    rh = repro_harness()
    path = graph_path(repro_id)
    orig = path.read_text()
    src = orig.replace("device(type='cuda', index=0)", f"device(type='{target}')")
    if re.search(r"['\"]cuda(?::\d+)?['\"]|\.cuda\(", src):
        raise ValueError("unmapped CUDA reference in graph")
    name = f"_{target}_{repro_id}"
    filename = str(path) + f".{target}.py"
    spec = importlib.util.spec_from_loader(name, loader=None, origin=filename)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    linecache.cache[filename] = (
        len(src),
        None,
        src.splitlines(keepends=True),
        filename,
    )
    exec(compile(src, filename, "exec"), mod.__dict__)
    found = rh.load_shape_configs(str(path))
    (cfg,) = [v for k, v in found.items() if k.rsplit("_", 1)[-1] == shape]
    for item in cfg["inputs"]:
        if "dtype" in item and str(item.get("device", "cuda")).split(":")[0] == "cuda":
            item["device"] = target
    policy = rh.compile_policy_from_config(cfg).get("inductor", {})
    return mod.Repro(), cfg, policy, len(re.findall(r"torch\.ops\.", src))


def inputs(cfg: dict[str, Any], seed: int = 0) -> list[Any]:
    import torch

    torch.manual_seed(seed)
    return repro_harness().make_inputs_from_config(cfg)


def error(exc: BaseException) -> dict[str, str]:
    return {
        "type": type(exc).__name__,
        "error": str(exc)[:2500],
        "trace": traceback.format_exc()[-5500:],
    }


def _holds_bf16_values(t: Any, step: int) -> bool:
    """Whether every value of fp32 ``t`` is a bf16 value, and not every one zero."""
    import torch

    nonzero = False
    for start in range(0, t.size(0), step):
        r = t[start : start + step].cpu()
        finite = r[torch.isfinite(r)]
        if not torch.equal(finite, finite.to(torch.bfloat16).float()):
            return False
        nonzero = nonzero or bool(finite.any())
    return nonzero


def compare(got: Any, ref: Any, *, bf16_valued_fp32: bool = False) -> None:
    """Exact integer and boolean outputs; floating outputs within the output
    dtype's tolerance, a slice at a time.  With ``bf16_valued_fp32`` (the
    large graphs' check against stock's output), an fp32 output holding only
    bf16 values is compared at bf16's tolerance: emulated precision rounds it
    to bf16 before widening it, so a reordered sum may flip a rounding tie by
    one bf16 step."""
    import torch
    from torch.utils._pytree import tree_flatten

    a, at = tree_flatten(got)
    b, bt = tree_flatten(ref)
    if at != bt:
        raise AssertionError(f"output structure {at!s} vs {bt!s}")
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if not isinstance(y, torch.Tensor) or not y.is_floating_point():
            torch.testing.assert_close(x, y, rtol=0, atol=0)
            continue
        if x.shape != y.shape or x.dtype != y.dtype:
            raise AssertionError(
                f"output {i} metadata: {x.shape}, {x.dtype} vs {y.shape}, {y.dtype}"
            )
        if y.numel() == 0:
            continue
        # Compare in chunks to cap scratch for the GB-sized outputs.
        a1, b1 = x, y
        if y.ndim == 0:
            a1, b1 = x.view(1), y.view(1)
        step = max(1, min(a1.size(0), (8 << 20) // max(1, math.prod(a1.shape[1:]))))
        # Exact discrete outputs and mixed absolute/relative float tolerances;
        # the absolute part covers reduction/FMA order around zero.
        tol = {torch.bfloat16: (0.016, 0.002), torch.float16: (0.002, 0.0003)}.get(
            y.dtype, (0.0002, 0.00005)
        )
        if (
            bf16_valued_fp32
            and y.dtype == torch.float32
            and _holds_bf16_values(b1, step)
        ):
            tol = (0.016, 0.002)
            print(f"compare: output {i} holds bf16 values; bf16 tolerance", flush=True)
        for start in range(0, a1.size(0), step):
            q, r = (t[start : start + step].cpu().float() for t in (a1, b1))
            try:
                torch.testing.assert_close(
                    q, r, rtol=tol[0], atol=tol[1], equal_nan=True
                )
            except AssertionError as e:
                raise AssertionError(f"output {i}, slice {start}: {e}") from None


def benchmark(
    fns: dict[str, Callable[[], object]],
    record: dict[str, Any],
    repeats: int,
    *,
    warmup_s: float,
) -> None:
    """Wall time per call of each implementation: batches of back-to-back
    calls, one synchronize per batch, the same batch size for all, every
    order of the implementations equally often; ``record[name]`` gets the
    median ``us``, the ``batch`` and every sample.

    The batch holds as many calls as fit in 8 ms (1 to 32) by the slowest
    implementation's first call. ``warmup_s`` > 0 first cycles every
    implementation for that long: a cold GPU clock otherwise makes the first
    samples of a sub-2 ms graph bimodal (every implementation ~2.5x slower)."""
    import torch

    samples: dict[str, list[float]] = {name: [] for name in fns}
    longest = 0.0
    for fn in fns.values():
        torch.mps.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.mps.synchronize()
        longest = max(longest, time.perf_counter() - t0)
    batch = max(1, min(32, int(0.008 / max(longest, 1e-6))))
    deadline = time.perf_counter() + warmup_s
    while time.perf_counter() < deadline:
        for fn in fns.values():
            for _ in range(batch):
                fn()
        torch.mps.synchronize()
    orders = tuple(itertools.permutations(fns))
    for i in range(max(1, math.ceil(repeats / len(orders))) * len(orders)):
        for name in orders[i % len(orders)]:
            torch.mps.synchronize()
            t0 = time.perf_counter_ns()
            for _ in range(batch):
                fns[name]()
            torch.mps.synchronize()
            samples[name].append((time.perf_counter_ns() - t0) / batch / 1000)
    for name, values in samples.items():
        record[name].update(
            us=statistics.median(values), batch=batch, samples_us=values
        )


_TIMER: list[Any] = []


def cb_timer() -> Any:
    """The command-buffer timer (``campaign/trace.py``), loaded on first use
    with its hooks off; ``None`` (and the reason on stdout) when it cannot be
    built.  ``gpu_time`` loads it after the wall samples, so those are taken
    in a process without its hooks (it hooks Metal's command-buffer and
    encoder classes, which also catches the command buffers of queues torch
    created before)."""
    if not _TIMER:
        from .. import trace

        try:
            trace.load()
        except Exception as exc:
            print(f"command-buffer timer unavailable: {exc}", flush=True)
            _TIMER.append(None)
        else:
            trace.TRACE.set_cb(False)
            trace.TRACE.set_counting(False)
            _TIMER.append(trace.TRACE)
    return _TIMER[0]


def _busy_s(cbs: list[tuple[float, float, float]]) -> float:
    """Seconds the GPU spent on any of ``cbs`` (start, end, commit): the
    length of the union of their [start, end] intervals."""
    spans = sorted((s, e) for s, e, _ in cbs if e > s > 0)
    total = 0.0
    if not spans:
        return total
    cs, ce = spans[0]
    for s, e in spans[1:]:
        if s > ce:
            total += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return total + ce - cs


def gpu_time(
    fns: dict[str, Callable[[], object]],
    record: dict[str, Any],
    repeats: int,
    timer: Any = None,
    *,
    warmup_s: float = 0.0,
) -> None:
    """GPU time per call of each implementation, after ``benchmark``'s wall
    samples: the same schedule again (the same warm-up, batches of the wall
    samples' size, one synchronize per batch, every order of the
    implementations equally often) with the command-buffer timer on.  A batch's sample is the union
    of the GPU intervals (Metal timestamps) of the command buffers committed
    inside its host bracket, over the batch; ``record[name]`` gets every
    sample and, when every batch has all its command buffers and the timer
    dropped none, their median ``gpu_us``.  It leaves out the host's work between command
    buffers, which the wall time includes."""
    import torch

    if timer is None:
        timer = cb_timer()
    if timer is None:
        return
    batch = record[next(iter(fns))]["batch"]
    orders = tuple(itertools.permutations(fns))
    brackets: list[tuple[str, float, float]] = []
    deadline = time.perf_counter() + warmup_s
    while time.perf_counter() < deadline:
        for fn in fns.values():
            for _ in range(batch):
                fn()
        torch.mps.synchronize()
    dropped = timer.dropped()[0]
    timer.set_cb(True)
    try:
        torch.mps.synchronize()
        timer.drain_cbs(0.005)
        for i in range(max(1, math.ceil(repeats / len(orders))) * len(orders)):
            for name in orders[i % len(orders)]:
                torch.mps.synchronize()
                t0 = timer.now()
                for _ in range(batch):
                    fns[name]()
                torch.mps.synchronize()
                brackets.append((name, t0, timer.now()))
        cbs: list[tuple[float, float, float]] = sorted(
            timer.drain_cbs(0.005), key=operator.itemgetter(2)
        )
    finally:
        timer.set_cb(False)
    per_batch: list[list[tuple[float, float, float]]] = [[] for _ in brackets]
    j = 0
    for cb in cbs:
        while j < len(brackets) and cb[2] > brackets[j][2]:
            j += 1
        if j < len(brackets) and brackets[j][1] <= cb[2]:
            per_batch[j].append(cb)
    # The batches of one arm commit the same work; a batch with fewer
    # timestamped command buffers than the arm's fullest lost some (a
    # completion that came after the drain, or none at all): no sample,
    # rather than a short one.  Buffers the timer dropped void the pass.
    lost = timer.dropped()[0] > dropped
    counts = [sum(1 for s, e, _ in b if e > s > 0) for b in per_batch]
    full: dict[str, int] = {}
    for (name, _, _), n in zip(brackets, counts, strict=True):
        full[name] = max(full.get(name, 0), n)
    samples: dict[str, list[float]] = {name: [] for name in fns}
    missing: dict[str, int] = dict.fromkeys(fns, 0)
    for (name, _, _), batch_cbs, n in zip(brackets, per_batch, counts, strict=True):
        if n and n == full[name]:
            samples[name].append(1e6 * _busy_s(batch_cbs) / batch)
        else:
            missing[name] += 1
    # The pass's own wall time per call, beside the wall samples': a pass
    # that ran slower than the wall samples shows here.
    walls: dict[str, list[float]] = {name: [] for name in fns}
    for name, t0, t1 in brackets:
        walls[name].append(1e6 * (t1 - t0) / batch)
    for name, values in samples.items():
        record[name].update(
            gpu_samples_us=values,
            gpu_missing_batches=missing[name],
            gpu_pass_wall_us=walls[name],
        )
        if values and not missing[name] and not lost:
            record[name]["gpu_us"] = statistics.median(values)
