"""DO NOT MERGE: what only a Blackwell GPU can say about the Gluon render
workers of "[autotuner] Render Gluon candidates in forked workers".

Four sections, each reported on its own (a section that fails prints its
traceback and the others still run):

- ``environment``: the device, its capability, the versions.
- ``capacities``: what the driver answers the cluster occupancy query for
  every cluster size, the sizes above ``MAX_CLUSTER_SIZE`` included (which
  error a refused size returns was only modeled so far), and what the
  capture before a batch's first fork costs.
- ``renders``: a batch of nine configs rendered in turn and by a pool of 1,
  2, 4 and 8 workers, with the workers' statuses and whether their sources
  are those of the batch rendered in turn.
- ``batch``: the same nine configs through the benchmark provider (render,
  compile, time on the device), with the render workers and without, each
  run in a fresh interpreter with an empty Triton cache, interleaved.

The kernels are ``dot_mm`` and ``scale_then_wx`` of the Gluon tests and a
megakernel, the Llama-3.2-1B BF16 verify layer of ``pretuned_kernels``: one
render of it takes seconds where one of ``scale_then_wx`` takes a third of a
second, so it is rendered and run fewer times (``_REPEATS``, ``_BATCH_ARMS``).

``--modeled`` renders for the modeled sm100 target of ``gluon_cpu_codegen``
on a host without a Blackwell GPU, to check this script; it has no
``capacities`` of a driver and no ``batch``.

    python benchmarks/gluon_render_workers.py --json out.json
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from typing import TYPE_CHECKING
from typing import Callable
from unittest.mock import patch

import torch

import helion
from helion import _compat
from helion._testing.gluon_kernels import dot_mm
from helion._testing.gluon_kernels import scale_then_wx
from helion._testing.triton_codegen import GLUON_RING_CONFIG
from helion._testing.triton_codegen import gluon_cpu_codegen
from helion._testing.triton_codegen import gluon_tail_ring_config
from helion.autotuner import PatternSearch
from helion.autotuner import render_pool
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.logger import AutotuningLogger
from helion.runtime.triton import launcher

if TYPE_CHECKING:
    from collections.abc import Iterator

BF16 = torch.bfloat16
MEGAKERNEL = "llama32_1b_verify_layer"
REPEATS = 3
# A render of the megakernel takes seconds: once in turn and once a pool size.
_REPEATS = {MEGAKERNEL: 1}
# Each arm first once: the device warms up over the runs.
BATCH_ARMS = (True, False, False, True, True, False)
_BATCH_ARMS = {MEGAKERNEL: (True, False, False, True)}
BATCH_KERNELS = ("scale_then_wx", MEGAKERNEL)
POOL_JOBS = (1, 2, 4, 8)
# Above ``launcher.MAX_CLUSTER_SIZE``: asked of the driver directly, for the
# error a size that the device does not launch returns.
EXTRA_CLUSTER_SIZES = (9, 12, 16, 17, 32, 64)


def _device(modeled: bool) -> torch.device:
    return torch.device("cpu" if modeled else "cuda")


def _megakernel_module() -> object:
    # ``pretuned_kernels`` is not installed: it is found from the checkout.
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from pretuned_kernels.megakernels.llama32_1b_decode_layer_bf16 import (
        llama32_1b_verify_layer_bf16,
    )

    return llama32_1b_verify_layer_bf16


def _kernels(
    modeled: bool, names: tuple[str, ...] | None = None
) -> dict[str, tuple[object, tuple[object, ...]]]:
    device = _device(modeled)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device=device, dtype=BF16)

    def megakernel() -> tuple[object, tuple[object, ...]]:
        module = _megakernel_module()
        # Initialized on a device (the batch runs it and checks its outputs);
        # code generation needs only the shapes.
        tensors = module._make_inputs(init=not modeled, device=device)  # pyrefly: ignore[missing-attribute]
        return (
            module.llama32_1b_verify_layer_bf16,  # pyrefly: ignore[missing-attribute]
            module._kernel_args(tensors),  # pyrefly: ignore[missing-attribute]
        )

    makers: dict[str, Callable[[], tuple[object, tuple[object, ...]]]] = {
        "dot_mm": lambda: (dot_mm, (rand(256, 256), rand(256, 256))),
        "scale_then_wx": lambda: (
            scale_then_wx,
            (rand(64, 1024), rand(1024, 1024)),
        ),
        MEGAKERNEL: megakernel,
    }
    return {name: makers[name]() for name in names or makers}


def _bind(name: str, kernel: object, args: tuple[object, ...]) -> object:
    """A binding of its own: the kernel gives one binding to equal arguments."""
    extra: dict[str, object] = {}
    if name == MEGAKERNEL:
        # The settings the megakernel is shipped with, and its config: the
        # provider's baseline is then a run of that config and not of the
        # spec's default, which is no ring.
        extra = {
            "triton_do_not_specialize": False,
            "config": kernel.configs[0],  # pyrefly: ignore[missing-attribute]
        }
    fresh = helion.kernel(  # pyrefly: ignore[no-matching-overload]
        kernel.fn,  # pyrefly: ignore[missing-attribute]
        static_shapes=True,
        backend="gluon",
        autotune_progress_bar=False,
        **extra,
    )
    return fresh.bind(args)


def _megakernel_configs() -> list[helion.Config]:
    """The megakernel's shipped config (4 warps, an 8-deep ring) with a ring
    of 1 to 8 stages, and with 8 warps."""
    shipped = _megakernel_module().llama32_1b_verify_layer_bf16.configs[0]  # pyrefly: ignore[missing-attribute]
    overrides: list[dict[str, object]] = [
        {"num_stages": stages} for stages in range(1, 9)
    ]
    overrides.append({"num_warps": 8})
    return [helion.Config(**{**shipped.config, **over}) for over in overrides]  # pyrefly: ignore[bad-argument-type]


def _configs(name: str, bound: object) -> list[helion.Config]:
    """A ring with 4 or 8 warps and 1 to 4 stages, and the default config
    (the megakernel: ``_megakernel_configs``)."""
    if name == MEGAKERNEL:
        return _megakernel_configs()
    if name == "dot_mm":
        base: dict[str, object] = {**GLUON_RING_CONFIG, "block_sizes": [64, 64, 64]}
    else:
        base = gluon_tail_ring_config(bound)  # pyrefly: ignore[bad-argument-type]
    configs = [
        helion.Config(**{**base, "num_warps": warps, "num_stages": stages})  # pyrefly: ignore[bad-argument-type]
        for warps in (4, 8)
        for stages in (1, 2, 3, 4)
    ]
    configs.append(bound.config_spec.default_config())  # pyrefly: ignore[missing-attribute]
    return configs


@contextlib.contextmanager
def _target(modeled: bool) -> Iterator[None]:
    if not modeled:
        yield
        return
    with gluon_cpu_codegen(), patch("torch.cuda.is_available", return_value=False):
        yield


def environment(modeled: bool) -> dict[str, object]:
    import triton

    report: dict[str, object] = {
        "modeled": modeled,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cpus": len(os.sched_getaffinity(0)),
        "supports_gluon": _compat.supports_gluon(),
    }
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        report["device"] = torch.cuda.get_device_name(0)
        report["capability"] = list(torch.cuda.get_device_capability(0))
        report["sms"] = properties.multi_processor_count
    return report


def _ask(query: Callable[[int, int], int], index: int, size: int) -> dict[str, object]:
    started = time.perf_counter()
    try:
        answer: object = query(index, size)
    except Exception as error:
        answer = f"{type(error).__name__}: {error}"
    return {
        "size": size,
        "answer": answer,
        "ms": (time.perf_counter() - started) * 1e3,
    }


def capacities() -> dict[str, object]:
    device = torch.device("cuda")
    index = torch.cuda.current_device()
    cache = launcher._cluster_capacity

    def capture_ms() -> float:
        started = time.perf_counter()
        launcher.capture_cluster_capacities(device)
        return (time.perf_counter() - started) * 1e3

    # In this order: the first capture is the first query of the process.
    first = capture_ms()
    captured = launcher.capture_cluster_capacities(device)
    warm = [capture_ms() for _ in range(5)]
    emptied = []
    for _ in range(5):
        cache.cache_clear()
        emptied.append(capture_ms())
    cache.cache_clear()
    sizes = [
        _ask(cache, index, size) for size in range(2, launcher.MAX_CLUSTER_SIZE + 1)
    ]
    # (not cached, and past the sizes ``get_cluster_capacity`` asks for)
    sizes += [
        _ask(cache.__wrapped__, index, size)  # pyrefly: ignore[missing-attribute]
        for size in EXTRA_CLUSTER_SIZES
    ]
    return {
        "captured": {f"{key[1]}": value for key, value in captured.items()},
        "capture_ms_first": first,
        "capture_ms_cache_emptied": statistics.median(emptied),
        "capture_ms_warm": statistics.median(warm),
        "driver_answers": sizes,
    }


def _render_pooled(
    bound: object, configs: list[helion.Config], jobs: int
) -> tuple[list[str | None], list[str], float, float]:
    """The pool's sources (None where a worker gave none), the workers'
    statuses, the seconds to the first future and to the last."""
    facts = render_pool.CudaDeviceFacts.capture(bound.env.device)  # pyrefly: ignore[missing-attribute]
    sources: list[str | None] = []
    statuses: list[str] = []
    first = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        counter = iter(range(10**6))
        started = time.perf_counter()
        pool = render_pool.RenderAhead(
            bound,  # pyrefly: ignore[bad-argument-type]
            configs,
            jobs=jobs,
            timeout=300,
            facts=facts,
            result_path=lambda: os.path.join(tmp, f"render_{next(counter)}.pkl"),
            log=AutotuningLogger(bound.settings),  # pyrefly: ignore[missing-attribute]
            shape_state=render_pool.shape_env_state,
        )
        try:
            for index in range(len(configs)):
                future = pool.take(index)
                if index == 0:
                    first = time.perf_counter() - started
                statuses.append(future.status)
                sources.append(future.code)
        finally:
            pool.close()
        total = time.perf_counter() - started
    return sources, statuses, first, total


def renders(modeled: bool) -> dict[str, object]:
    report: dict[str, object] = {}
    with _target(modeled):
        for name, (kernel, args) in _kernels(modeled).items():
            repeats = _REPEATS.get(name, REPEATS)
            in_turn: list[float] = []
            first_in_turn: list[float] = []
            expected: list[str] = []
            for _ in range(repeats):
                bound = _bind(name, kernel, args)
                configs = _configs(name, bound)
                started = time.perf_counter()
                expected = []
                for index, config in enumerate(configs):
                    expected.append(bound.to_triton_code(config))  # pyrefly: ignore[missing-attribute]
                    if index == 0:
                        first_in_turn.append(time.perf_counter() - started)
                in_turn.append(time.perf_counter() - started)
            pools: dict[str, object] = {}
            for jobs in POOL_JOBS:
                totals: list[float] = []
                firsts: list[float] = []
                tally: collections.Counter[str] = collections.Counter()
                differing = 0
                for _ in range(repeats):
                    bound = _bind(name, kernel, args)
                    configs = _configs(name, bound)
                    sources, statuses, first, total = _render_pooled(
                        bound, configs, jobs
                    )
                    totals.append(total)
                    firsts.append(first)
                    tally.update(statuses)
                    differing += sum(
                        source is not None and source != want
                        for source, want in zip(sources, expected, strict=True)
                    )
                pools[str(jobs)] = {
                    "seconds": statistics.median(totals),
                    "first_source_seconds": statistics.median(firsts),
                    "statuses": dict(tally),
                    "sources_that_differ_from_in_turn": differing,
                }
            report[name] = {
                "repeats": repeats,
                "configs": len(expected),
                "distinct_sources": len(set(expected)),
                "in_turn_seconds": statistics.median(in_turn),
                "in_turn_first_source_seconds": statistics.median(first_in_turn),
                "pool": pools,
            }
    return report


def batch_arm(workers: bool, name: str) -> dict[str, object]:
    """One run of the batch through the provider, in this (fresh) process."""
    kernel, args = _kernels(False, (name,))[name]
    bound = _bind(name, kernel, args)
    configs = _configs(name, bound)
    search = PatternSearch(bound, args, initial_population=2)  # pyrefly: ignore[bad-argument-type]
    search._prepare()
    provider = search.benchmark_provider
    assert isinstance(provider, LocalBenchmarkProvider)
    tally: collections.Counter[str] = collections.Counter()
    take = render_pool.RenderAhead.take

    def counted(pool: render_pool.RenderAhead, index: int) -> object:
        future = take(pool, index)
        tally[future.status] += 1
        return future

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(render_pool.RenderAhead, "take", counted))
        if not workers:
            stack.enter_context(
                patch.object(
                    LocalBenchmarkProvider, "_render_pool_enabled", lambda self: False
                )
            )
        pool_enabled = provider._render_pool_enabled()
        started = time.perf_counter()
        results = provider.benchmark(configs)
        seconds = time.perf_counter() - started
    return {
        "workers": workers,
        "render_pool_enabled": pool_enabled,
        "render_jobs": provider._render_jobs(),
        "seconds": seconds,
        "result_statuses": dict(collections.Counter(r.status for r in results)),
        "worker_statuses": dict(tally),
        "perf_ms": [r.perf if r.status == "ok" else None for r in results],
    }


def batch() -> dict[str, object]:
    report: dict[str, object] = {}
    for name in BATCH_KERNELS:
        try:
            report[name] = _batch(name)
        except Exception:
            # (a timeout: the other kernel's runs are not lost with this one's)
            report[name] = {"failed": traceback.format_exc()}
    return report


def _batch(name: str) -> dict[str, object]:
    runs: list[dict[str, object]] = []
    # Interleaved.
    for workers in _BATCH_ARMS.get(name, BATCH_ARMS):
        with tempfile.TemporaryDirectory() as cache:
            env = {**os.environ, "TRITON_CACHE_DIR": cache}
            done = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--batch-arm",
                    "on" if workers else "off",
                    "--batch-kernel",
                    name,
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=3600,
                check=False,
            )
        lines = done.stdout.strip().splitlines()
        if done.returncode != 0 or not lines:
            runs.append(
                {
                    "workers": workers,
                    "failed": done.returncode,
                    "stderr": done.stderr[-4000:],
                }
            )
            continue
        runs.append(json.loads(lines[-1]))
    report: dict[str, object] = {"runs": runs}
    for workers in (True, False):
        seconds = [
            float(run["seconds"])  # pyrefly: ignore[bad-argument-type]
            for run in runs
            if run["workers"] is workers and "seconds" in run
        ]
        if seconds:
            key = "with_workers" if workers else "without_workers"
            report[f"median_seconds_{key}"] = statistics.median(seconds)
    return report


def _markdown(report: dict[str, object]) -> str:
    lines = ["## Gluon render workers on this device", ""]
    for section, body in report.items():
        lines += [
            f"### {section}",
            "",
            "```json",
            json.dumps(body, indent=1, default=str),
            "```",
            "",
        ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--modeled", action="store_true")
    parser.add_argument("--json", help="write the report here as well")
    parser.add_argument("--batch-arm", choices=["on", "off"], help=argparse.SUPPRESS)
    parser.add_argument(
        "--batch-kernel",
        choices=BATCH_KERNELS,
        default=BATCH_KERNELS[0],
        help=argparse.SUPPRESS,
    )
    options = parser.parse_args()
    if options.batch_arm:
        arm = batch_arm(options.batch_arm == "on", options.batch_kernel)
        print(json.dumps(arm, default=str))
        return 0
    sections: dict[str, Callable[[], object]] = {
        "environment": lambda: environment(options.modeled),
        "renders": lambda: renders(options.modeled),
    }
    if not options.modeled:
        sections = {
            "environment": sections["environment"],
            "capacities": capacities,
            "renders": sections["renders"],
            "batch": batch,
        }
    report: dict[str, object] = {}
    failed = False
    for name, section in sections.items():
        try:
            report[name] = section()
        except Exception:
            # The other sections' answers are not lost with this one's.
            failed = True
            report[name] = {"failed": traceback.format_exc()}
    text = _markdown(report)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(text + "\n")
    if options.json:
        with open(options.json, "w") as f:
            json.dump(report, f, indent=1, default=str)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
