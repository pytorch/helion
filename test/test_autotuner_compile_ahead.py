"""A search's render workers compile what they render (``runtime.cute.compile_ahead``)
and the configs are timed as their workers finish."""

from __future__ import annotations

import contextlib
import functools
import os
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

import helion
from helion._testing import DEVICE
from helion._testing import _get_backend
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion.autotuner.random_search import RandomSearch
from helion.autotuner.render_pool import CudaDeviceFacts
from helion.autotuner.render_pool import RenderAhead
from helion.exc import BackendUnsupported
from helion.exc import NoConfigFound
import helion.language as hl
from helion.runtime.cute import occupancy
from helion.runtime.cute import paged_partition
from helion.runtime.cute import stream_capture
from helion.runtime.cute.compile_ahead import _StandInTensors
from helion.runtime.cute.driver_access import refuse_driver_queries
from helion.runtime.cute.launch_caches import cuda_stream_capture_context
from helion.runtime.cute.tensor_maps import encode_tensor_map

if TYPE_CHECKING:
    from pathlib import Path

# Seconds that the stub kernel's compile of a config takes.
SECONDS = "seconds"


def _stub_pool(tmp_path: Path, seconds: list[float], **options: object) -> RenderAhead:
    """A pool over a kernel that renders at once and compiles for ``seconds``."""

    def compile_config(kernel: object, config: object, code: str, args: object) -> None:
        time.sleep(config.config[SECONDS])  # type: ignore[attr-defined]

    backend = SimpleNamespace(
        render_record=lambda kernel, config: None,
        compile_in_render_worker=compile_config,
    )
    kernel = SimpleNamespace(
        settings=SimpleNamespace(print_output_code=False),
        to_triton_code=lambda config, emit_repro_caller: str(config.config[SECONDS]),
        env=SimpleNamespace(backend=backend),
    )
    paths = iter(range(len(seconds)))
    settings: dict[str, object] = {
        "jobs": 2,
        "timeout": 60,
        "facts": None,
        "result_path": lambda: str(tmp_path / f"render_{next(paths)}.pkl"),
        "log": Mock(),
        "launch_args": (),
        **options,
    }
    configs = [helion.Config.from_dict({SECONDS: each}) for each in seconds]
    return RenderAhead(kernel, configs, **settings)  # type: ignore[arg-type]


@pytest.mark.cpu_only
def test_a_slow_compile_holds_no_other_config_up(tmp_path: Path) -> None:
    pool = _stub_pool(tmp_path, [3.0, 0.0, 0.0, 0.0])
    try:
        taken = []
        for index in pool.completion_order(lambda: False):
            taken.append(index)
            assert pool.take(index).status == "ok"
    finally:
        pool.close()
    assert taken == [1, 2, 3, 0]


@pytest.mark.cpu_only
def test_a_spent_budget_waits_for_no_compile(tmp_path: Path) -> None:
    pool = _stub_pool(tmp_path, [30.0, 30.0])
    began = time.monotonic()
    try:
        assert next(pool.completion_order(lambda: True)) == 0
    finally:
        pool.close()
    assert time.monotonic() - began < 15


@pytest.mark.cpu_only
def test_a_spent_budget_leaves_the_configs_that_must_be_timed(tmp_path: Path) -> None:
    pool = _stub_pool(tmp_path, [0.0] * 4)
    try:
        order = pool.completion_order(lambda: True, last={3})
        assert next(order) == 3
    finally:
        pool.close()


@pytest.mark.cpu_only
def test_a_compile_past_the_deadline_leaves_its_source(tmp_path: Path) -> None:
    pool = _stub_pool(tmp_path, [60.0], timeout=6)
    try:
        future = pool.take(0)
    finally:
        pool.close()
    assert (future.status, future.code) == ("ok", "60.0")


@pytest.mark.cpu_only
def test_a_closed_pool_holds_nobody_up(tmp_path: Path) -> None:
    # One worker for four configs: three have none when the consumer gives up on it.
    pool = _stub_pool(tmp_path, [0.0] * 4, jobs=1)
    order = pool.completion_order(lambda: False)
    first = next(order)
    pool.take(first)
    pool.close()
    assert sorted([first, *order]) == [0, 1, 2, 3]
    assert all(future.worker is None for future in pool.futures)


@pytest.mark.cpu_only
def test_the_deadline_that_picks_a_config_is_the_one_it_is_taken_by(
    tmp_path: Path,
) -> None:
    # The first is past the timeout and not past twice the longest render seen: a
    # consumer that took it then would wait for it and leave the second lying.
    pool = _stub_pool(tmp_path, [6.0, 2.0], timeout=0.5, longest_render=20.0)
    try:
        taken = [
            (index, pool.take(index).status)
            for index in pool.completion_order(lambda: False)
        ]
    finally:
        pool.close()
    assert taken == [(1, "ok"), (0, "ok")]


def scaled(x: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The host code makes the outputs, one of them filled, and views one."""
    out = torch.empty_like(x)
    total = torch.zeros(x.size(0), dtype=torch.float32, device=x.device)
    rows = out.view(-1, x.size(1))
    for i, j in hl.tile(x.shape):
        rows[i, j] = x[i, j] * scale
    for i in hl.tile(x.size(0)):
        total[i] = x[i, :].to(torch.float32).sum(-1)
    return out, total


@skipIfRefEager("compiles for the device")
@onlyBackends(["cute"])
@pytest.mark.cuda
def test_the_timing_process_loads_what_the_worker_compiled(tmp_path: Path) -> None:
    args = torch.randn(64, 128, dtype=torch.bfloat16, device=DEVICE), 2.5
    kernel = helion.kernel(scaled, backend="cute", autotune_effort="none")
    bound = kernel.bind(args)
    config = bound.config_spec.default_config()
    with patch.dict(os.environ, {"CUTE_DSL_CACHE_DIR": str(tmp_path)}):
        pool = RenderAhead(
            bound,
            [config],
            jobs=1,
            timeout=60,
            facts=CudaDeviceFacts.capture(bound.env.device),
            result_path=lambda: str(tmp_path / "render.pkl"),
            log=Mock(),
            launch_args=args,
        )
        try:
            assert pool.take(0).status == "ok"
        finally:
            pool.close()
        with patch(
            "helion.runtime.cute.compile_cache.compile_with_options",
            side_effect=AssertionError("compiled again"),
        ):
            out, total = bound.compile_config(config)(*args)
    x, scale = args
    torch.testing.assert_close(out, x * scale)
    torch.testing.assert_close(total, x.float().sum(-1))


def _doubled(x: torch.Tensor) -> torch.Tensor:
    x.add_(1)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        out[t] = x[t] * 2
    return out


@pytest.mark.slow
@skipIfRefEager("searches on the device")
@onlyBackends(["triton", "cute"])
@pytest.mark.skipif(
    not hasattr(symm_mem, "is_symm_mem_tensor"),
    reason="without it every kernel gets the process group of all ranks",
)
@pytest.mark.cuda
@pytest.mark.parametrize("distributed", [False, True])
def test_a_kernel_is_tuned_in_a_program_with_torch_distributed(
    distributed: bool,
) -> None:
    """Also one with host code that writes its argument. A kernel with a process group
    is refused where a config cannot be compiled ahead of its launch."""
    refused = distributed and _get_backend() == "cute"
    x = torch.zeros(256, device=DEVICE)
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        with (
            pytest.raises(NoConfigFound, match="'cute' backend cannot")
            if (refused)
            else contextlib.nullcontext()
        ):
            out = helion.kernel(
                _doubled,
                distributed=distributed,
                autotuner_fn=functools.partial(RandomSearch, count=2),
            )(x)
    finally:
        dist.destroy_process_group()
    if not refused:
        assert x.tolist() == [1.0] * 256
        assert out.tolist() == [2.0] * 256


@pytest.mark.cpu_only
def test_a_compile_that_fails_leaves_its_source(tmp_path: Path) -> None:
    pool = _stub_pool(tmp_path, [-1.0])  # (``time.sleep`` refuses it)
    try:
        future = pool.take(0)
    finally:
        pool.close()
    assert (future.status, future.code) == ("ok", "-1.0")


@pytest.mark.cpu_only
@pytest.mark.parametrize("launch_args", [None, ()])
def test_a_pool_without_launch_arguments_only_renders(
    launch_args: tuple[object, ...] | None, tmp_path: Path
) -> None:
    pool = _stub_pool(tmp_path, [0.0], launch_args=launch_args)
    backend = pool.kernel.env.backend
    backend.compile_in_render_worker = lambda *_: (tmp_path / "ran").touch()  # type: ignore[method-assign]
    try:
        assert pool.take(0).status == "ok"
    finally:
        pool.close()
    assert (tmp_path / "ran").exists() == (launch_args is not None)


@skipIfRefEager("compiles for the device")
@onlyBackends(["cute"])
@pytest.mark.cuda
@pytest.mark.parametrize("inference", [False, True])
def test_host_code_that_a_worker_must_not_run_stops(inference: bool) -> None:
    x = torch.arange(6.0, device=DEVICE).view(2, 3)
    counter = torch.zeros(3)
    with torch.inference_mode(inference), _StandInTensors(x.device):
        for refused in (
            x.cpu,
            x.sum().item,
            lambda: torch.empty(2, 3).copy_(x),
            lambda: counter.add_(1),
            lambda: counter[1:].fill_(1),
        ):
            with pytest.raises((RuntimeError, NotImplementedError)):
                refused()
        # What the host code makes is its own to write, on either side.
        own = torch.zeros(3)
        own[1:].add_(2)
        made = torch.empty_like(x)
        assert made.fill_(1.0) is made
        total = torch.add(x, x, out=made)
        assert total is made
    assert own.tolist() == [0.0, 2.0, 2.0]
    assert counter.tolist() == [0.0, 0.0, 0.0]
    assert x.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]


@onlyBackends(["cute"])
@pytest.mark.cpu_only
def test_a_worker_asks_the_driver_for_no_fact_of_a_launch(tmp_path: Path) -> None:
    def ask(*args: object) -> None:
        """In the worker, which writes what became of each question."""
        driver = Mock(side_effect=AssertionError("the driver was entered"))
        torch.cuda._exchange_device = driver  # type: ignore[assignment]
        refuse_driver_queries()
        device = torch.device("cuda", 0)
        # What the process that forked it had asked before is there to use.
        occupancy._MAX_ACTIVE_CLUSTERS_CACHE.clear()
        occupancy._MAX_ACTIVE_CLUSTERS_CACHE[0, 4] = 33
        answers = [str(occupancy.get_max_active_clusters(device, 4))]
        for question in (
            lambda: occupancy.get_max_active_clusters(device, 8),
            lambda: cuda_stream_capture_context(device),
            lambda: paged_partition._capturing(0),
            lambda: stream_capture.stream_capturing(0, stream=7),
            # (A device that is not the current one, to which they switch.)
            lambda: paged_partition._capturing(1),
            lambda: stream_capture.stream_capturing(1, stream=7),
            lambda: encode_tensor_map(torch.float32, 1 << 54, [8], [], [8]),
        ):
            with (
                patch.object(torch.cuda, "current_device", lambda: 0),
                patch.object(torch._C, "_cuda_getCurrentStream", driver, create=True),
                pytest.raises(BackendUnsupported, match="forked worker cannot ask"),
            ):
                question()
            answers.append("refused")
        (tmp_path / "answers").write_text(f"{answers[0]} {len(answers) - 1}")

    pool = _stub_pool(tmp_path, [0.0])
    pool.kernel.env.backend.compile_in_render_worker = ask  # type: ignore[method-assign]
    try:
        assert pool.take(0).status == "ok"
    finally:
        pool.close()
    assert (tmp_path / "answers").read_text() == "33 7"
