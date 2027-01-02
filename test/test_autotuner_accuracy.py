from __future__ import annotations

from contextlib import contextmanager
from contextlib import redirect_stderr
import csv
import dataclasses
import io
import itertools
import json
import logging
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace
from typing import Callable
from typing import Iterator
from typing import Sequence
from typing import cast
import unittest
from unittest.mock import Mock
from unittest.mock import patch
import weakref

import numpy as np
import pytest
import torch

from test._autotuner_test_utils import AutotunerTestCase

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import assert_close_with_mismatch_tolerance
from helion._testing import get_test_float32_matmul_precision
from helion._testing import onlyBackends
from helion._testing import onlyOn
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipIfRocm
from helion._testing.search_harness import mock_search
from helion.autotuner import AccuracyCheck
from helion.autotuner import DifferentialEvolutionSearch
from helion.autotuner import PatternSearch
from helion.autotuner import benchmark_provider
from helion.autotuner.accuracy import ACCURACY_POISON_BYTE
from helion.autotuner.accuracy import _compute_rms
from helion.autotuner.accuracy import _free_block_sizes
from helion.autotuner.accuracy import accuracy_poison_value
from helion.autotuner.accuracy import poison_cached_device_memory
from helion.autotuner.accuracy import relative_l2_disagreement
from helion.autotuner.accuracy import unlisted_allocator_backend
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.base_search import PopulationMember
from helion.autotuner.benchmark_job import AccuracyCheckJob
from helion.autotuner.benchmark_job import ShapeMatchedBaselineJob
from helion.autotuner.benchmark_job import ShapeMatchedBaselineResult
from helion.autotuner.benchmark_job import _load_trusted_baseline_output
from helion.autotuner.benchmark_job import _load_uncached_baseline_output
from helion.autotuner.benchmark_job import _PrimaryBaselineLeafRef
from helion.autotuner.benchmark_job import merge_shape_matched_baseline
from helion.autotuner.benchmark_provider import _MAX_CACHED_SHAPE_MATCHED_BASELINES
from helion.autotuner.benchmark_provider import _MAX_REFERENCE_BASELINE_ATTEMPTS
from helion.autotuner.benchmark_provider import _MAX_SAMPLED_BASELINE_ATTEMPTS
from helion.autotuner.benchmark_provider import _MAX_SHAPE_MATCHED_OOM_RETRIES
from helion.autotuner.benchmark_provider import BASELINE_CONSISTENCY_MAX_RELATIVE_L2
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_worker import PHASE_COMPILED
from helion.autotuner.benchmark_worker import BenchmarkTimeout
from helion.autotuner.finite_search import FiniteSearch
from helion.autotuner.kernel_args import ArgsSnapshot
from helion.autotuner.local_cache import _search_policy_hash
from helion.autotuner.logger import AutotuneLogEntry
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.precompile_future import SerializedCompiledFunction
from helion.autotuner.random_search import RandomSearch
from helion.autotuner.tensor_serialization import save_tensor_tree
import helion.language as hl
from helion.runtime.settings import Settings
from helion.runtime.settings import _get_backend


def _default_allocator() -> bool:
    # (evaluated when the module is imported: a torch build without CUDA
    # support has no binding that names the allocator backend)
    if not torch.cuda.is_available():
        return False
    read_settings = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    return (
        torch.cuda.memory.get_allocator_backend() == "native"
        and read_settings is not None
        and read_settings() == ""
    )


# The device tests that change the allocator's settings start from its
# default configuration: torch's own caching allocator (not
# ``backend:cudaMallocAsync`` or a pluggable one) in a process that set
# nothing, with the binding that reads and sets the settings.
skipUnlessDefaultAllocator = unittest.skipUnless(
    _default_allocator(),
    "needs torch's caching allocator, unconfigured, and the binding of its settings",
)
# The tests that count on the poison need the allocator it is written into:
# under ``backend:cudaMallocAsync`` or a pluggable allocator there is none.
skipUnlessNativeAllocator = unittest.skipUnless(
    unlisted_allocator_backend() is None,
    "needs torch's caching allocator: another backend's free memory is not poisoned",
)


@contextmanager
def _allocator_settings(settings: str) -> Iterator[None]:
    """The CUDA caching allocator under ``settings`` (the syntax of
    ``PYTORCH_ALLOC_CONF``) inside the block, and under the settings it had
    afterwards.  An empty string resets the sizes (rounding, the split
    limit) and leaves ``expandable_segments`` as it was: that one is turned
    off by name."""
    before = torch._C._accelerator_getAllocatorSettings()
    torch._C._accelerator_setAllocatorSettings(settings)
    try:
        yield
    finally:
        torch._C._accelerator_setAllocatorSettings(before)


@contextmanager
def _reported_allocator(
    settings: str | None, backend: str = "native"
) -> Iterator[None]:
    """What torch reports of the CUDA allocator inside the block: its
    ``backend``, and ``settings`` as its settings string (None: a torch
    without the binding that reports them)."""
    with (
        patch.object(
            torch._C,
            "_accelerator_getAllocatorSettings",
            None if settings is None else Mock(return_value=settings),
            create=True,
        ),
        patch.object(torch.cuda.memory, "get_allocator_backend", return_value=backend),
    ):
        yield


def _expandable_segments(
    device: torch.device, segments: Sequence[dict[str, object]] | None = None
) -> bool:
    """Whether the caching allocator holds an expandable segment on ``device``."""
    index = torch.cuda.current_device() if device.index is None else device.index
    if segments is None:
        segments = torch.cuda.memory_snapshot()
    return any(s["is_expandable"] for s in segments if s["device"] == index)


def _unused_stream(device: torch.device) -> torch.cuda.Stream:
    """A stream of ``device`` that owns no memory of the caching allocator.

    ``torch.cuda.Stream`` hands out the pooled streams of a device in turn
    (32 of them), and the allocator keeps the blocks freed on a stream for
    that stream: a scene that counts on the layout of its own blocks needs
    a stream on which no earlier test left any.
    """
    torch.cuda.empty_cache()
    segments = torch.cuda.memory_snapshot()
    if _expandable_segments(device, segments):
        # (the helper takes its conservative path on such a device, on
        # every stream: the scenes would expect the wrong claims)
        raise unittest.SkipTest("the device holds an expandable segment")
    owners = {segment["stream"] for segment in segments}
    for _ in range(64):
        stream = torch.cuda.Stream(device)
        if stream.cuda_stream not in owners:
            return stream
    raise AssertionError("every pooled stream of the device owns cached memory")


@onlyBackends(["triton", "cute"])
class TestAutotunerAccuracy(AutotunerTestCase):
    def test_accuracy_check_filters_bad_config_wrong_output(self) -> None:
        bad_config = helion.Config(block_sizes=[1], num_warps=8)
        good_config = helion.Config(block_sizes=[1], num_warps=4)

        @helion.kernel(configs=[bad_config, good_config], autotune_log_level=0)
        def add_inplace(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(b.size()):
                b[tile] = a[tile] + b[tile]
            return b

        self._check_accuracy_filters_bad_config(
            add_inplace,
            bad_config,
            good_config,
            lambda fn: lambda *fn_args, **fn_kwargs: fn(*fn_args, **fn_kwargs) + 1,
            exact_final_failure_count=True,
        )

    @skipIfNotCUDA()
    @skipUnlessNativeAllocator
    def test_poison_cached_device_memory_fills_free_blocks(self) -> None:
        # A freed block's next owner reads the poison, in every dtype a
        # finite value far from any answer.
        self.assertEqual(accuracy_poison_value(torch.float16).item(), -439.5)
        for dtype in (torch.bfloat16, torch.float32, torch.int32, torch.int8):
            self.assertTrue(torch.isfinite(accuracy_poison_value(dtype).float()))
        shape = [3 * 4096 + 1337]
        released = torch.zeros(shape, device=DEVICE, dtype=torch.float16)
        del released
        poison_cached_device_memory(torch.device(DEVICE))
        recycled = torch.empty(shape, device=DEVICE, dtype=torch.float16)
        self.assertTrue(
            torch.equal(
                recycled, torch.full(shape, -439.5, device=DEVICE, dtype=torch.float16)
            )
        )

    @skipIfNotCUDA()
    @skipUnlessDefaultAllocator
    def test_poison_cached_device_memory_fills_the_block_its_probe_split(self) -> None:
        # The probe that finds the stream and the pool is split from the
        # smallest free block, here the one an earlier output left: a fresh
        # output of that size reads poison in every byte, the last 512
        # included. (A stream that owns no memory holds no other free block:
        # the allocator keeps the blocks of every stream apart.)
        device = torch.device(DEVICE)
        for size in (128 * 1024, 2560):
            with (
                self.subTest(size=size),
                _allocator_settings(""),
                torch.cuda.stream(_unused_stream(device)),
            ):
                earlier = torch.full([size], 0x11, device=device, dtype=torch.uint8)
                # (keeps the freed block from joining the rest of its segment)
                neighbour = torch.empty([512], device=device, dtype=torch.uint8)
                address = earlier.data_ptr()
                del earlier
                reserved = torch.cuda.memory_reserved(device)
                for _ in range(3):
                    poison_cached_device_memory(device)
                recycled = torch.empty([size], device=device, dtype=torch.uint8)
                self.assertEqual(recycled.data_ptr(), address)
                stale = (recycled.cpu() != ACCURACY_POISON_BYTE).nonzero().flatten()
                self.assertEqual(stale.tolist(), [])
                # every claim was served from the stream's one segment
                self.assertEqual(torch.cuda.memory_reserved(device), reserved)
                del recycled, neighbour

    @skipIfNotCUDA()
    @skipUnlessDefaultAllocator
    def test_poison_cached_device_memory_under_allocator_rounding(self) -> None:
        # KNOWN_GAPS.md, poison-claims-under-configured-allocator: where the
        # allocator rounds requests up, the claims are those of the blocks
        # free while the probe is alive, and they miss. The block the probe
        # was split from (2560 bytes) is claimed without the probe's bytes
        # and keeps its last 512; the rest of the segment behind its first
        # MiB (1045504 bytes) is claimed by a request the allocator rounds
        # to 1 MiB, which takes a new segment on every call.
        device = torch.device(DEVICE)
        with _allocator_settings(""), torch.cuda.stream(_unused_stream(device)):
            earlier = torch.full([2560], 0x11, device=device, dtype=torch.uint8)
            neighbour = torch.empty([512], device=device, dtype=torch.uint8)
            address = earlier.data_ptr()
            del earlier
            reserved = [torch.cuda.memory_reserved(device)]
            with _allocator_settings("roundup_power2_divisions:2"):
                for _ in range(3):
                    poison_cached_device_memory(device)
                    reserved.append(torch.cuda.memory_reserved(device))
                # the fallback's call claims nothing here
                before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                poison_cached_device_memory(device, only_exact=True)
                after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            recycled = torch.empty([2560], device=device, dtype=torch.uint8)
            self.assertEqual(recycled.data_ptr(), address)
            stale = (recycled.cpu() != ACCURACY_POISON_BYTE).nonzero().flatten()
            self.assertEqual(stale.tolist(), list(range(2048, 2560)))
            self.assertEqual(
                [b - a for a, b in itertools.pairwise(reserved)], [2 << 20] * 3
            )
            self.assertEqual(after, before)
            del recycled, neighbour

    @skipIfNotCUDA()
    @skipUnlessDefaultAllocator
    @skipIfRocm("expandable segments are made with CUDA's virtual memory calls")
    def test_poison_cached_device_memory_beside_an_expandable_segment(self) -> None:
        # KNOWN_GAPS.md, poison-claims-under-configured-allocator: once
        # ``expandable_segments`` is off again, the allocator serves no
        # request from the free blocks of the expandable segments it made,
        # though a snapshot lists them. The claim for such a block (here
        # 1 MiB) is served from the stream's other free blocks, and the
        # last claim for those takes a new segment on every call. The
        # settings do not tell (they are empty again): a call with
        # only_exact stops at its probe, which took the stream's first
        # ordinary segment, when the snapshot shows the expandable one.
        device = torch.device(DEVICE)
        with _allocator_settings(""), torch.cuda.stream(_unused_stream(device)):
            with (
                _allocator_settings("expandable_segments:False"),
                _allocator_settings("expandable_segments:True"),
            ):
                kept = torch.empty([1 << 20], device=device, dtype=torch.uint8)
                freed = torch.empty([1 << 20], device=device, dtype=torch.uint8)
                del freed
            reserved = [torch.cuda.memory_reserved(device)]
            try:
                for only_exact in (True, True, True, True, False, False, False):
                    poison_cached_device_memory(device, only_exact=only_exact)
                    reserved.append(torch.cuda.memory_reserved(device))
            finally:
                del kept
                torch.cuda.empty_cache()
        self.assertEqual(
            [b - a for a, b in itertools.pairwise(reserved)],
            [2 << 20, 0, 0, 0, 2 << 20, 2 << 20, 2 << 20],
        )
        # (no later test finds an expandable segment on this device)
        self.assertFalse(_expandable_segments(device))

    @pytest.mark.cpu_only
    def test_poison_lists_the_probes_block_with_the_free_blocks_beside_it(
        self,
    ) -> None:
        # The blocks are listed while the probe is alive; once it is
        # released, the allocator joins its block with its free neighbours.
        def block(size: int, state: str) -> dict[str, object]:
            return {"size": size, "state": state}

        segment = {
            "address": 4096,
            "blocks": [
                block(1024, "inactive"),
                block(512, "active_allocated"),
                block(512, "active_allocated"),  # the probe, at 5632
                block(2048, "inactive"),
                block(512, "active_pending_free"),
                block(1536, "inactive"),
            ],
        }
        self.assertEqual(list(_free_block_sizes(segment, 5632)), [1024, 2560, 1536])
        # a probe that took its block whole
        segment["blocks"][3] = block(2048, "active_allocated")
        self.assertEqual(list(_free_block_sizes(segment, 5632)), [1024, 512, 1536])
        # another segment's probe
        self.assertEqual(list(_free_block_sizes(segment, 1 << 40)), [1024, 1536])

    @pytest.mark.cpu_only
    def test_poison_claims_by_allocator_configuration(self) -> None:
        # One stream's free blocks, as a memory snapshot lists them while
        # the probe (at 5632) is alive: in the small segment 1024 bytes,
        # 2048 behind the probe and the segment's rest, in the large segment
        # 17 MiB. In the allocator's default configuration (torch's own
        # allocator without a setting, its own pool, no expandable segment
        # on the device) the probe's block is claimed whole (2560). In every
        # other configuration the claims are the listed blocks' (2048), and
        # a call with only_exact makes none: it returns before the probe
        # where the settings tell, and after an unfilled probe where only
        # the snapshot does.
        mib = 1 << 20
        rest = 2 * mib - 4608
        own, callers = (0, 0), (0, 7)

        def block(size: int, state: str) -> dict[str, object]:
            return {"size": size, "state": state}

        def snapshot(
            pool: tuple[int, int], expandable: bool
        ) -> list[dict[str, object]]:
            common = {
                "device": 0,
                "stream": 0,
                "segment_pool_id": pool,
                "is_expandable": False,
            }
            return [
                {
                    **common,
                    "address": 4096,
                    "total_size": 2 * mib,
                    "segment_type": "small",
                    "blocks": [
                        block(1024, "inactive"),
                        block(512, "active_allocated"),
                        block(512, "active_allocated"),  # the probe
                        block(2048, "inactive"),
                        block(512, "active_allocated"),
                        block(rest, "inactive"),
                    ],
                },
                {
                    **common,
                    "address": 1 << 30,
                    "total_size": 20 * mib,
                    "segment_type": "large",
                    "blocks": [
                        block(3 * mib, "active_allocated"),
                        block(17 * mib, "inactive"),
                    ],
                },
                # another stream's segment: none of the probe's stream's
                # blocks, but a segment of the device
                {
                    **common,
                    "stream": 9,
                    "is_expandable": expandable,
                    "address": 1 << 40,
                    "total_size": 2 * mib,
                    "segment_type": "small",
                    "blocks": [block(2 * mib, "inactive")],
                },
            ]

        def claims(
            settings: str | None,
            pool: tuple[int, int] = own,
            expandable: bool = False,
            *,
            only_exact: bool = False,
        ) -> tuple[str | None, list[object]]:
            made: list[tuple[str, object]] = []
            probe = Mock()
            probe.data_ptr.return_value = 5632

            def allocation(how: str) -> Callable[..., Mock]:
                def allocate(size: object, *args: object, **kwargs: object) -> Mock:
                    made.append((how, size))
                    return probe

                return allocate

            with (
                _reported_allocator(settings),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch, "full", side_effect=allocation("filled")),
                patch.object(torch, "empty", side_effect=allocation("unfilled")),
                patch.object(
                    torch.cuda,
                    "memory_snapshot",
                    return_value=snapshot(pool, expandable),
                ),
            ):
                poison_cached_device_memory(
                    torch.device("cuda", 0), only_exact=only_exact
                )
            # the first allocation is the probe, the others are the claims
            return (made[0][0] if made else None), [size for _, size in made[1:]]

        exact = [17 * mib, mib, rest - mib, 2560, 1024]
        listed = [17 * mib, mib, rest - mib, 2048, 1024]
        self.assertEqual(claims(""), ("filled", exact))
        self.assertEqual(claims("", only_exact=True), ("unfilled", exact))
        for settings, pool, expandable, probe in (
            # a setting of any name, whatever it changes
            ("roundup_power2_divisions:2", own, False, None),
            ("max_split_size_mb:64", own, False, None),
            ("expandable_segments:False", own, False, None),
            # a torch that does not report its settings
            (None, own, False, None),
            # what only the snapshot shows
            ("", callers, False, "unfilled"),
            ("", own, True, "unfilled"),
        ):
            with self.subTest(settings=settings, pool=pool, expandable=expandable):
                self.assertEqual(claims(settings, pool, expandable), ("filled", listed))
                self.assertEqual(
                    claims(settings, pool, expandable, only_exact=True), (probe, [])
                )

    @pytest.mark.cpu_only
    def test_poison_is_skipped_under_an_allocator_that_lists_no_blocks(self) -> None:
        # An allocator that is not torch's own (backend:cudaMallocAsync, a
        # pluggable one) refuses the memory snapshot the blocks are listed
        # from. Neither call allocates or asks for the snapshot: the run
        # that follows is judged without the poison, as runs were before the
        # poison existed, instead of failing with torch's error.
        refused = RuntimeError("no snapshot with this allocator")
        device = torch.device("cuda", 0)
        for settings, backend in (
            ("backend:cudaMallocAsync", "cudaMallocAsync"),
            ("", "pluggable"),
        ):
            for only_exact in (False, True):
                with (
                    self.subTest(backend=backend, only_exact=only_exact),
                    _reported_allocator(settings, backend),
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(torch, "full") as filled,
                    patch.object(torch, "empty") as unfilled,
                    patch.object(
                        torch.cuda, "memory_snapshot", side_effect=refused
                    ) as snapshot,
                ):
                    self.assertEqual(unlisted_allocator_backend(device), backend)
                    self.assertEqual(unlisted_allocator_backend(), backend)
                    poison_cached_device_memory(device, only_exact=only_exact)
                    self.assertEqual(
                        (filled.call_count, unfilled.call_count, snapshot.call_count),
                        (0, 0, 0),
                    )
        # torch's own allocator lists its blocks, and a device that is not
        # CUDA's has no such allocator
        with patch.object(torch.cuda, "is_available", return_value=True):
            with _reported_allocator(""):
                self.assertIsNone(unlisted_allocator_backend(device))
            with _reported_allocator("", "pluggable"):
                self.assertIsNone(unlisted_allocator_backend(torch.device("cpu")))

    @pytest.mark.cpu_only
    def test_a_search_says_once_that_the_poison_is_skipped(self) -> None:
        # Under an allocator that lists no blocks the provider names the
        # backend before its baseline, where the accuracy check is on. It is
        # said once per process: the next search's provider says nothing.
        def provider(check: bool) -> LocalBenchmarkProvider:
            stub = object.__new__(LocalBenchmarkProvider)
            stub.kernel = SimpleNamespace(  # type: ignore[assignment]
                env=SimpleNamespace(
                    device=torch.device("cuda", 0), process_group_name=None
                ),
                possibly_written_arg_indices=lambda args: frozenset(),
            )
            stub.settings = SimpleNamespace(  # type: ignore[assignment]
                autotune_accuracy_check=check,
                autotune_baseline_fn=lambda x: x + 1,
                autotune_baseline_accuracy_check_fn=None,
            )
            stub.args = (torch.zeros(2),)
            stub.log = Mock()
            return stub

        unchecked, first, second = provider(False), provider(True), provider(True)
        with (
            _reported_allocator("backend:cudaMallocAsync", "cudaMallocAsync"),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(benchmark_provider, "synchronize_device"),
            patch.object(benchmark_provider, "_unpoisoned_allocator_warned", False),
        ):
            for stub in (unchecked, first, second):
                stub._compute_baseline()
        unchecked.log.warning.assert_not_called()
        first.log.warning.assert_called_once_with(
            "Freed-memory poisoning before the accuracy-checked runs of this "
            "process is skipped: its CUDA allocator backend 'cudaMallocAsync' "
            "lists no blocks."
        )
        second.log.warning.assert_not_called()

    @pytest.mark.cpu_only
    def test_poison_cached_device_memory_leaves_a_full_device_alone(self) -> None:
        # The probe is the poison's own allocation: a device without room for
        # it is left as it is, and the run that follows is not charged with
        # the poison's failure.
        no_room = torch.OutOfMemoryError("no room")
        for only_exact in (False, True):
            with (
                self.subTest(only_exact=only_exact),
                _reported_allocator(""),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch, "full", side_effect=no_room) as filled,
                patch.object(torch, "empty", side_effect=no_room) as unfilled,
                patch.object(torch.cuda, "memory_snapshot") as snapshot,
            ):
                poison_cached_device_memory(
                    torch.device("cuda", 0), only_exact=only_exact
                )
            self.assertEqual(
                (filled.call_count, unfilled.call_count),
                (0, 1) if only_exact else (1, 0),
            )
            snapshot.assert_not_called()

    @pytest.mark.cpu_only
    def test_in_process_accuracy_fallback_poisons_before_its_run(self) -> None:
        # A check the benchmark worker cannot make (None: a custom accuracy
        # function, a kernel whose arguments or function do not reach the
        # worker) is made in this process, and the launch it judges finds
        # poison in the buffers it recycles, like every other judged run,
        # where the poison's claims are exact (only_exact).
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_accuracy_check=True)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None
        )
        provider.log = Mock()
        provider.args = (torch.zeros(4),)
        provider.mutated_arg_indices = []
        device = torch.device("cpu")
        provider.kernel = SimpleNamespace(
            env=SimpleNamespace(device=device, process_group_name=None)
        )
        steps: list[object] = []

        def poison(device: torch.device, *, only_exact: bool) -> None:
            steps.append((device, only_exact))

        def launch(*args: object) -> torch.Tensor:
            steps.append("launch")
            return torch.ones(4)

        with (
            patch.object(provider, "_run_subprocess_benchmark_job", return_value=2.5),
            patch.object(
                provider, "_run_subprocess_accuracy_check_job", return_value=None
            ),
            patch(
                "helion.autotuner.benchmark_provider.poison_cached_device_memory",
                side_effect=poison,
            ),
            patch.object(provider, "_validate_against_baseline", return_value=True),
            patch.object(provider, "_clear_jit_fast_path_caches"),
        ):
            latency = provider._benchmark_function_subprocess(helion.Config(), launch)
        self.assertEqual(latency, 2.5)
        self.assertEqual(steps, [(device, True), "launch"])

    @skipIfNotCUDA()
    @skipUnlessNativeAllocator
    def test_poison_cached_device_memory_fills_the_callers_mem_pool(self) -> None:
        # Under ``torch.cuda.use_mem_pool`` a fresh output comes from that
        # pool's free blocks, so those are the ones to poison.
        pool = torch.cuda.MemPool()
        shape = [3 * 4096 + 1337]
        with torch.cuda.use_mem_pool(pool):
            released = torch.zeros(shape, device=DEVICE, dtype=torch.float16)
            del released
            poison_cached_device_memory(torch.device(DEVICE))
            recycled = torch.empty(shape, device=DEVICE, dtype=torch.float16)
        self.assertTrue(
            torch.equal(
                recycled, torch.full(shape, -439.5, device=DEVICE, dtype=torch.float16)
            )
        )
        del recycled

    @skipIfNotCUDA()
    def test_poison_cached_device_memory_keeps_the_reservation(self) -> None:
        # Free blocks that side streams own (the benchmark worker's graph
        # dispatch warm-up leaves one in each of its segments) cannot serve
        # the current stream: claiming them allocated new segments on every
        # call, 32 MiB per accuracy check in the worker, until the device was
        # full and every kernel launch needing driver memory failed.
        device = torch.device(DEVICE)
        kept = []
        for _ in range(4):
            side = torch.cuda.Stream(device)
            with torch.cuda.stream(side):
                kept.append(torch.ones(1024, device=device))
        torch.cuda.synchronize(device)
        poison_cached_device_memory(device)
        before = torch.cuda.memory_stats(device)
        for _ in range(5):
            poison_cached_device_memory(device)
        after = torch.cuda.memory_stats(device)
        self.assertEqual(after["num_device_alloc"], before["num_device_alloc"])
        self.assertEqual(
            after["reserved_bytes.all.current"], before["reserved_bytes.all.current"]
        )

    @onlyOn(["cuda", "xpu"])
    def test_poison_cached_device_memory_without_the_caching_allocator(self) -> None:
        # Under PYTORCH_NO_CUDA_MEMORY_CACHING=1 allocations bypass the
        # caching allocator and the snapshot has no segments: nothing to do.
        with patch.object(torch.cuda, "memory_snapshot", return_value=[]):
            poison_cached_device_memory(torch.device(DEVICE))

    @skipIfNotCUDA()
    def test_baseline_releases_the_cached_device_memory(self) -> None:
        # Free blocks this process caches (here 256 MiB; in a real run the
        # baseline runs' argument copies and fp32 output comparison) are
        # memory the benchmark worker, another process, cannot use: the
        # search starts with them returned to the device.
        configs = [
            helion.Config(block_sizes=[32], num_warps=4),
            helion.Config(block_sizes=[64], num_warps=4),
        ]

        @helion.kernel(configs=configs, autotune_log_level=0)
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        x = torch.arange(256, device=DEVICE, dtype=torch.float32)
        cached = torch.empty(256 << 20, dtype=torch.uint8, device=DEVICE)
        del cached
        reserved = torch.cuda.memory_reserved(DEVICE)
        search = FiniteSearch(add_one.bind((x,)), (x,), configs=configs)
        search._prepare()
        self.assertLessEqual(torch.cuda.memory_reserved(DEVICE), reserved - (256 << 20))

    @pytest.mark.slow
    @skipIfNotCUDA()
    def test_searches_run_without_the_poison_under_cuda_malloc_async(self) -> None:
        # In an interpreter of its own: the allocator backend is chosen
        # before CUDA starts. This backend lists no blocks, and a search with
        # the default accuracy check used to fail at its baseline with
        # torch's snapshot error. Two searches run to their winner without
        # the poison, and the first one says so. The kernel is in a file (a
        # bind reads its source) and the searches run under the main guard
        # (the benchmark worker's interpreter imports that file).
        source = textwrap.dedent(
            """
            import torch

            import helion
            from helion.autotuner.finite_search import FiniteSearch
            import helion.language as hl

            configs = [helion.Config(block_sizes=[32]), helion.Config(block_sizes=[64])]


            @helion.kernel(configs=configs)
            def add_one(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                for tile in hl.tile(x.size(0)):
                    out[tile] = x[tile] + 1
                return out


            if __name__ == "__main__":
                x = torch.arange(256, device="cuda", dtype=torch.float32)
                for _ in range(2):
                    bound = add_one.bind((x,))
                    best = FiniteSearch(bound, (x,), configs=configs).autotune()
                    torch.testing.assert_close(bound.compile_config(best)(x), x + 1)
                print("backend", torch.cuda.memory.get_allocator_backend())
            """
        )
        backend = "backend:cudaMallocAsync"
        with tempfile.TemporaryDirectory() as tmpdir:
            script = Path(tmpdir) / "search_under_cuda_malloc_async.py"
            script.write_text(source)
            done = subprocess.run(
                [sys.executable, str(script)],
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(sys.path),
                    "PYTORCH_ALLOC_CONF": backend,
                    "PYTORCH_CUDA_ALLOC_CONF": backend,
                },
                capture_output=True,
                text=True,
                timeout=600,
            )
        self.assertEqual(done.returncode, 0, done.stderr[-4000:])
        self.assertIn("backend cudaMallocAsync", done.stdout)
        self.assertEqual(
            done.stderr.count(
                "Freed-memory poisoning before the accuracy-checked runs of this "
                "process is skipped: its CUDA allocator backend 'cudaMallocAsync' "
                "lists no blocks."
            ),
            1,
            done.stderr[-4000:],
        )

    # The accuracy checks through the benchmark worker spawn a worker each
    # (seconds of startup): the slow tier, except the smoke tests
    # test_accuracy_check_filters_bad_config_wrong_output,
    # test_autotune_noncontiguous_arg and test_autotune_broadcast_arg, which
    # test_autotuner_search relies on for the worker path.
    @skipIfNotCUDA()
    @pytest.mark.slow
    @skipUnlessNativeAllocator
    def test_accuracy_check_runs_candidates_on_poisoned_memory(self) -> None:
        # ``out`` is read before it is written: the kernel is only "correct"
        # when its fresh buffer already holds the right numbers.  The autotuner
        # runs every candidate on the same inputs, so a recycled output block
        # usually does -- unless the accuracy check poisons it first.  With the
        # baseline pinned to the poisoned answer, the search can only find a
        # config if candidates really run on poisoned memory (zeroed free
        # blocks would give ``x`` back instead).
        poison = accuracy_poison_value(torch.float16).item()
        configs = [
            helion.Config(block_sizes=[32], num_warps=4),
            helion.Config(block_sizes=[64], num_warps=4),
        ]

        @helion.kernel(
            configs=configs,
            autotune_log_level=0,
            autotune_baseline_fn=lambda x: x + poison,
        )
        def reads_its_output_first(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = out[tile] + x[tile]
            return out

        x = torch.arange(256, device=DEVICE, dtype=torch.float16)
        zeroed = [torch.zeros_like(x) for _ in range(4)]
        del zeroed
        search = FiniteSearch(reads_its_output_first.bind((x,)), (x,), configs=configs)
        self.assertIn(search.autotune(), configs)

    def test_autotune_noncontiguous_arg(self) -> None:
        """Autotuning a kernel bound on a non-contiguous arg must succeed.

        A kernel bound on a non-contiguous arg hardcodes that arg's load strides
        into the compiled kernel as compile-time constants. The autotuner reruns
        that compiled kernel on a clone of the args to compute its accuracy
        baseline, so the clone must keep the same layout. If the clone is made
        contiguous, those hardcoded strides address the wrong (or out-of-bounds)
        memory and read garbage, so every config mismatches the baseline and
        autotuning fails to select one.

        The arg is a strided slice (``buf[::2]``): its contiguous clone compacts
        the storage, so the hardcoded stride-2 loads read the wrong elements.
        """
        config_a = helion.Config(block_sizes=[32], num_warps=4)
        config_b = helion.Config(block_sizes=[64], num_warps=4)

        @helion.kernel(configs=[config_a, config_b], autotune_log_level=0)
        def double(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * 2.0
            return out

        # Strided 1-D view: size 1024, stride 2 over a 2048-element buffer.
        x = torch.arange(2048, device=DEVICE, dtype=torch.float32)[::2]
        self.assertFalse(x.is_contiguous())
        self.assertEqual(x.stride(), (2,))

        bound_kernel = double.bind((x,))
        search = FiniteSearch(bound_kernel, (x,), configs=[config_a, config_b])
        best = search.autotune()
        self.assertIn(best, (config_a, config_b))

        # Compile the winning config directly; calling double(x) would rerun
        # the whole FiniteSearch since the manual search above is not attached
        # to the bound kernel.
        fn = bound_kernel.compile_config(best)
        torch.testing.assert_close(fn(x), x * 2.0)

    def test_autotune_broadcast_arg(self) -> None:
        """Autotuning a kernel bound on a broadcast/expanded arg must succeed.

        Same accuracy-baseline issue as the strided-slice case, but for a
        ``stride-0`` view from ``expand``. Here ``b`` is ``[M, 1]`` expanded to
        ``[M, N]`` (stride ``(1, 0)``); the kernel indexes ``b[ti, tj]`` so the
        stride-0 column load is hardcoded into the compiled kernel. A clone that
        materialized ``b`` to a contiguous ``[M, N]`` (stride ``(N, 1)``) would
        make that hardcoded load read a different element per column, so the
        baseline diverges and every config is rejected.
        """
        config_a = helion.Config(block_sizes=[32, 32], num_warps=4)
        config_b = helion.Config(block_sizes=[64, 64], num_warps=4)

        @helion.kernel(configs=[config_a, config_b], autotune_log_level=0)
        def add_bias(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_i, tile_j in hl.tile(x.size()):
                out[tile_i, tile_j] = x[tile_i, tile_j] + b[tile_i, tile_j]
            return out

        m, n = 128, 128
        x = torch.randn(m, n, device=DEVICE)
        # Broadcast/expanded view: [m, 1] -> [m, n], stride (1, 0).
        b = torch.randn(m, 1, device=DEVICE).expand(m, n)
        self.assertFalse(b.is_contiguous())
        self.assertEqual(b.stride(), (1, 0))

        bound_kernel = add_bias.bind((x, b))
        search = FiniteSearch(bound_kernel, (x, b), configs=[config_a, config_b])
        best = search.autotune()
        self.assertIn(best, (config_a, config_b))

        # Compile the winning config directly; calling add_bias(x, b) would
        # rerun the whole FiniteSearch since the manual search above is not
        # attached to the bound kernel.
        fn = bound_kernel.compile_config(best)
        torch.testing.assert_close(fn(x, b), x + b)

    @pytest.mark.slow
    def test_accuracy_check_filters_bad_config_wrong_arg_mutation(self) -> None:
        bad_config = helion.Config(block_sizes=[1], num_warps=8)
        good_config = helion.Config(block_sizes=[1], num_warps=4)

        @helion.kernel(configs=[bad_config, good_config], autotune_log_level=0)
        def add_inplace(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(b.size()):
                b[tile] = a[tile] + b[tile]
            return b

        def wrap_bad_fn(fn):
            def wrong_fn(*fn_args, **fn_kwargs):
                result = fn(*fn_args, **fn_kwargs)
                # Introduce an extra mutation so inputs differ from baseline
                fn_args[1].add_(1)
                return result

            return wrong_fn

        self._check_accuracy_filters_bad_config(
            add_inplace,
            bad_config,
            good_config,
            wrap_bad_fn,
            exact_final_failure_count=False,
        )

    def test_autotune_baseline_fn(self) -> None:
        """Test that custom baseline function is used for accuracy checking."""
        config1 = helion.Config(block_sizes=[32], num_warps=4)
        config2 = helion.Config(block_sizes=[64], num_warps=8)

        # Track whether the baseline function was called
        baseline_calls = []

        def custom_baseline(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            baseline_calls.append(True)
            # Return the expected result using PyTorch operations
            return a + b

        # The custom baseline fn is invoked on the parent-side baseline path;
        # skip the benchmark worker subprocess (seconds of startup overhead).
        @helion.kernel(
            configs=[config1, config2],
            autotune_baseline_fn=custom_baseline,
            autotune_log_level=0,
            autotune_benchmark_subprocess=False,
        )
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([128], device=DEVICE),
            torch.randn([128], device=DEVICE),
        )

        # Run autotuning
        result = add(*args)

        # Verify the custom baseline function was called during autotuning
        self.assertGreater(
            len(baseline_calls), 0, "Custom baseline function should be called"
        )

        # Verify the result is correct
        torch.testing.assert_close(result, args[0] + args[1])

    def test_autotune_baseline_fn_may_leave_an_argument_alone(self) -> None:
        """The function returns the kernel's result only, and the search leaves the
        arguments that the device code and the host code write beside it as one call
        does."""

        # (The benchmark worker has the arguments in a copy of its own.)
        @helion.kernel(
            configs=[helion.Config(block_sizes=[n], num_warps=4) for n in (32, 64)],
            autotune_baseline_fn=lambda x, hits, calls: x * 2,
            autotune_log_level=0,
            autotune_benchmark_subprocess=False,
        )
        def double(
            x: torch.Tensor, hits: torch.Tensor, calls: torch.Tensor
        ) -> torch.Tensor:
            calls.add_(1)
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * 2
                hl.atomic_add(hits, [tile], 1)
            return out

        x = torch.randn([128], device=DEVICE)
        hits = torch.zeros([128], dtype=torch.int32, device=DEVICE)
        calls = torch.zeros([1], dtype=torch.int32, device=DEVICE)
        torch.testing.assert_close(double(x, hits, calls), x * 2)
        self.assertEqual((hits.tolist(), calls.tolist()), ([1] * 128, [1]))

    @unittest.skipUnless(torch.cuda.is_available(), "reads CUDA's allocator")
    def test_restoring_an_argument_takes_no_device_memory(self) -> None:
        """The program may have none left for a copy of a large cache."""
        cache = torch.zeros(1 << 24, device=DEVICE)
        snapshot = ArgsSnapshot((cache,), {0})
        snapshot.args[0].add_(1)
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        snapshot.restore()
        self.assertEqual(torch.cuda.max_memory_allocated(), before)
        self.assertEqual(cache.count_nonzero().item(), 0)

    def test_autotune_baseline_fn_filters_bad_config(self) -> None:
        """Test that custom baseline function correctly filters incorrect configs."""
        bad_config = helion.Config(block_sizes=[1], num_warps=8)
        good_config = helion.Config(block_sizes=[1], num_warps=4)

        def custom_baseline(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # noqa: FURB118
            # Return the correct expected result
            return a + b

        # The custom baseline fn is invoked on the parent-side baseline path;
        # skip the benchmark worker subprocess (seconds of startup overhead).
        @helion.kernel(
            configs=[bad_config, good_config],
            autotune_baseline_fn=custom_baseline,
            autotune_log_level=0,
            autotune_benchmark_subprocess=False,
        )
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        self._check_accuracy_filters_bad_config(
            add,
            bad_config,
            good_config,
            lambda fn: lambda *fn_args, **fn_kwargs: fn(*fn_args, **fn_kwargs) + 1,
            exact_final_failure_count=True,
            check_spawn=False,
        )

    def test_autotune_baseline_fn_raises_on_failure(self) -> None:
        """Test that AutotuneError is raised when custom baseline function fails."""
        config1 = helion.Config(block_sizes=[32], num_warps=4)
        config2 = helion.Config(block_sizes=[64], num_warps=8)

        def failing_baseline(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("Baseline computation failed!")

        @helion.kernel(
            configs=[config1, config2],
            autotune_baseline_fn=failing_baseline,
            autotune_log_level=0,
        )
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([128], device=DEVICE),
            torch.randn([128], device=DEVICE),
        )

        # Attempting to run should raise AutotuneError
        with self.assertRaisesRegex(
            helion.exc.AutotuneError,
            "Custom baseline function failed while computing baseline",
        ):
            add(*args)

    def test_a_host_assert_on_an_argument_raises_from_the_autotuning_call(
        self,
    ) -> None:
        """The kernel's own error for the call's arguments is raised as it is.

        The baseline runs the kernel before a config is chosen.  A failed
        ``assert`` of the host code is the caller's error, which a call that
        does not autotune raises, and not ``InvalidConfig`` for a config
        that failed.  A call that raises chooses no config, so the next one
        autotunes too.
        """

        @helion.kernel(
            configs=[helion.Config(block_sizes=[32]), helion.Config(block_sizes=[64])],
            autotune_log_level=0,
            autotune_benchmark_subprocess=False,
        )
        def scaled(x: torch.Tensor, n: int) -> torch.Tensor:
            assert n >= 0, "n must not be negative"
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * n
            return out

        x = torch.randn([128], device=DEVICE)
        for _ in range(2):
            with self.assertRaisesRegex(AssertionError, "n must not be negative"):
                scaled(x, -1)

    def test_reference_baseline_shrinks_after_hardware_rejection(self) -> None:
        """A reference config the device rejects backs off instead of aborting.

        The reference config only exists to produce baseline outputs, so a
        hardware limit Helion cannot model at config-generation time must not
        cost the whole autotune.  A promoted execution default goes first and
        backs off to the reference config.
        """
        attempted: list[int] = []
        search, args, reference_block, promoted = self._rejecting_baseline_search(
            lambda block, reference: block > reference // 4, attempted
        )
        self.assertGreaterEqual(reference_block, 4)

        search._prepare()

        # Halve once per failure until the tile is accepted.
        self.assertEqual(
            attempted,
            [*promoted, reference_block, reference_block // 2, reference_block // 4],
        )
        torch.testing.assert_close(
            search.benchmark_provider._baseline_output, args[0] + args[1]
        )

    def test_reference_baseline_aborts_when_every_block_size_fails(self) -> None:
        """Shrinking is bounded: a config nothing fixes still reports clearly."""
        attempted: list[int] = []
        search, _, reference_block, promoted = self._rejecting_baseline_search(
            lambda block, reference: True, attempted
        )

        with (
            patch.object(search.log, "warning") as warn,
            self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                "Autotuning reference config failed while computing baseline",
            ),
        ):
            search._prepare()

        shrinking = attempted[
            len(promoted) : len(promoted) + _MAX_REFERENCE_BASELINE_ATTEMPTS
        ]
        self.assertEqual(attempted[: len(promoted)], promoted)
        self.assertEqual(len(shrinking), _MAX_REFERENCE_BASELINE_ATTEMPTS)
        # After the shrinks, a few configs sampled from the search space are
        # tried before the refusal is reported.
        sampled = attempted[len(promoted) + _MAX_REFERENCE_BASELINE_ATTEMPTS :]
        self.assertLessEqual(len(sampled), _MAX_SAMPLED_BASELINE_ATTEMPTS)
        # Each attempt halves the previous one, starting from the reference
        # config that the error message reports.
        self.assertEqual(shrinking[0], reference_block)
        for previous, block in itertools.pairwise(shrinking):
            self.assertEqual(block, previous // 2)
        # A retry is announced only when it actually runs.
        retries = [
            c for c in warn.call_args_list if "retrying the baseline" in str(c.args[0])
        ]
        self.assertEqual(len(retries), len(shrinking) - 1)

    def test_reference_baseline_raises_errors_shrinking_cannot_fix(self) -> None:
        """Bugs and unrecoverable runtime errors are not retried.

        A smaller config would fail the same way, so the error surfaces on the
        reference config right away, as it did before the backoff existed.
        """
        errors = [RuntimeError("CUDA error: an illegal memory access was encountered")]
        if _get_backend() == "cute":
            # CuteBackend.classify_autotune_exception skips (rather than
            # raises) every non-fatal config failure, so the backoff keeps
            # shrinking past one and only unrecoverable runtime errors stop it.
            attempted: list[int] = []
            search, _, reference_block, promoted = self._rejecting_baseline_search(
                lambda block, reference: True, attempted, RuntimeError("unsupported op")
            )
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                "Autotuning reference config failed while computing baseline",
            ):
                search._prepare()
            # The shrinks, then the sampled configs the refusal falls back to.
            self.assertGreaterEqual(
                len(attempted), len(promoted) + _MAX_REFERENCE_BASELINE_ATTEMPTS
            )
            self.assertLessEqual(
                len(attempted),
                len(promoted)
                + _MAX_REFERENCE_BASELINE_ATTEMPTS
                + _MAX_SAMPLED_BASELINE_ATTEMPTS,
            )
        else:
            errors.insert(0, RuntimeError("unsupported op"))
        for error in errors:
            with self.subTest(error=str(error)):
                attempted: list[int] = []
                search, _, reference_block, promoted = self._rejecting_baseline_search(
                    lambda block, reference: True, attempted, error
                )
                # An unrecoverable runtime error surfaces on the first config
                # (the promoted default when there is one); a bug on the
                # promoted default still backs off to the reference config,
                # which then raises it.  The error names the config it reports.
                on_promoted = bool(promoted) and "CUDA error" in str(error)
                role = (
                    "Execution default"
                    if on_promoted
                    else "Autotuning reference config"
                )

                with self.assertRaisesRegex(
                    helion.exc.InvalidConfig,
                    f"{role} failed while computing baseline",
                ) as ctx:
                    search._prepare()

                if on_promoted:
                    self.assertEqual(attempted, promoted)
                else:
                    self.assertEqual(attempted, [*promoted, reference_block])
                self.assertIs(ctx.exception.__cause__, error)
                # Raised as is: the cause keeps the traceback of where it failed.
                self.assertIsNotNone(error.__traceback__)

    def test_promoted_default_disagreeing_with_the_reference_refuses_the_search(
        self,
    ) -> None:
        """Both baseline configs run and must agree, or no baseline is trusted.

        The accuracy check judges every candidate against the baseline, so a
        promoted execution default whose lowering is wrong would reject the
        right candidates and keep the wrong ones (full_gla's dqkg: the
        tcgen05 default dropped a term of dk, 58 correct warp configs were
        rejected and the winner shipped a 0.997 relative error).  The
        default runs first, then the reference once, and a disagreement
        beyond the relative-L2 bound names both configs.  Without the
        accuracy check the baseline is computed too, and the search refused.
        """
        attempted: list[int] = []
        search, _args, reference_block, promoted_block = self._promoted_baseline_search(
            torch.sub, attempted
        )
        search.settings.autotune_accuracy_check = False
        with self.assertRaisesRegex(
            helion.exc.AutotuneError,
            "disagree on the kernel's outputs .*relative L2 difference",
        ) as ctx:
            search._prepare()
        self.assertEqual(attempted, [promoted_block, reference_block])
        # Each config's decorator is named (the block size shows in every
        # backend's config repr).
        lines = {
            line.split(":", 1)[0]: line
            for line in str(ctx.exception).splitlines()
            if line.startswith(("Execution default:", "Autotuning reference config:"))
        }
        self.assertIn(f"[{promoted_block}]", lines["Execution default"])
        self.assertIn(f"[{reference_block}]", lines["Autotuning reference config"])

    def test_promoted_default_within_the_bound_is_the_baseline(self) -> None:
        """Accumulation-order noise between the two lowerings passes, and the
        promoted default's output stays the baseline (its arithmetic is the
        fast candidates')."""
        attempted: list[int] = []
        scale = 1.0 + BASELINE_CONSISTENCY_MAX_RELATIVE_L2 / 10
        search, args, reference_block, promoted_block = self._promoted_baseline_search(
            lambda a, b: (a + b) * scale, attempted
        )
        search._prepare()
        self.assertEqual(attempted, [promoted_block, reference_block])
        torch.testing.assert_close(
            search.benchmark_provider._baseline_output, (args[0] + args[1]) * scale
        )

    def test_promoted_default_may_differ_by_rounding_errors(self) -> None:
        """Centered values add up to rounding errors, other ones for each order of the
        additions.  Two right configs differ by all of the output then, and the search
        starts nevertheless."""

        @helion.kernel(
            static_shapes=True,
            autotune_log_level=0,
            autotune_benchmark_subprocess=False,
        )
        def centered_sum(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([x.size(0)], device=x.device)
            for tile in hl.tile(x.size(0)):
                row = x[tile, :]
                out[tile] = (row - row.mean(-1)[:, None]).sum(-1)
            return out

        x = torch.randn([256, 96], device=DEVICE)
        bound = centered_sum.bind((x,))
        spec = bound.config_spec
        reference = spec.autotune_reference_config()
        loops = {**reference.config, "reduction_loops": [8]}
        spec.compiler_default_config = helion.Config.from_dict(loops)
        outputs = [
            bound.compile_config(c)(x) for c in (spec.default_config(), reference)
        ]
        self.assertLess(outputs[0].abs().max().item(), 1e-3)
        self.assertIsNotNone(
            relative_l2_disagreement(*outputs, BASELINE_CONSISTENCY_MAX_RELATIVE_L2)
        )
        search = FiniteSearch(bound, (x,), configs=[reference, spec.default_config()])
        search._prepare()
        baseline = search.benchmark_provider._baseline_output
        self.assertTrue(torch.equal(baseline, outputs[0]))

    @pytest.mark.slow  # two searches, one with a worker
    def test_configs_may_decide_otherwise_by_rounding_errors(self) -> None:
        """A sum that is almost zero can have either sign, for each order of the additions.
        The search of a kernel that stores the sign starts nevertheless, and takes both
        configs."""
        x = torch.randn([1024, 96], device=DEVICE)
        x[:256, -1] -= x[:256].sum(-1)
        for in_worker in (False, True):
            with self.subTest(in_worker=in_worker):

                @helion.kernel(
                    static_shapes=True,
                    autotune_log_level=0,
                    autotune_benchmark_subprocess=in_worker,
                )
                def positive(x: torch.Tensor) -> torch.Tensor:
                    out = torch.empty([x.size(0)], dtype=torch.bool, device=x.device)
                    for tile in hl.tile(x.size(0)):
                        out[tile] = x[tile, :].sum(-1) > 0
                    return out

                bound = positive.bind((x,))
                spec = bound.config_spec
                reference = spec.autotune_reference_config()
                loops = {**reference.config, "reduction_loops": [8]}
                spec.compiler_default_config = helion.Config.from_dict(loops)
                configs = [spec.default_config(), reference]
                outputs = [bound.compile_config(c)(x) for c in configs]
                self.assertFalse(torch.equal(*outputs))
                search = FiniteSearch(bound, (x,), configs=configs)
                search.autotune()
                self.assertEqual(search._autotune_metrics.num_accuracy_failures, 0)
                outputs = search.benchmark_provider._roundoff.outputs
                self.assertEqual(outputs[0].low.device.type, "cpu")

    def test_promoted_default_is_unchecked_when_the_reference_cannot_run(
        self,
    ) -> None:
        """A reference config the device rejects (after the back-off) skips
        the check with a warning: the default ran, as it did before the
        check existed."""
        from torch._inductor.runtime.triton_compat import OutOfResources

        attempted: list[int] = []
        search, args, reference_block, promoted_block = self._promoted_baseline_search(
            None,
            attempted,
            OutOfResources(406912, 262144, "per-thread scratch space"),
        )
        with patch.object(search.log, "warning") as warn:
            search._prepare()
        self.assertEqual(attempted[0], promoted_block)
        self.assertEqual(attempted[1], reference_block)
        self.assertNotIn(promoted_block, attempted[1:])
        torch.testing.assert_close(
            search.benchmark_provider._baseline_output, args[0] + args[1]
        )
        self.assertTrue(
            any(
                "accuracy baseline unchecked" in str(c.args[0])
                for c in warn.call_args_list
            )
        )

    def test_relative_l2_disagreement(self) -> None:
        a = torch.randn([256], device=DEVICE)
        b = a * 1.001
        self.assertIsNone(relative_l2_disagreement((a, [b]), (a, [a]), 0.05))
        self.assertIsNone(relative_l2_disagreement((a, 3), (b, 3), 0.05))
        reason = relative_l2_disagreement((a, [b]), (a, [-a]), 0.05)
        assert reason is not None
        self.assertIn("leaf 1: relative L2 difference", reason)
        # Non-finite elements must sit at the same places; integer leaves
        # must be equal; the structures must match.
        nan = a.clone()
        nan[3] = float("nan")
        self.assertIsNone(relative_l2_disagreement(nan, nan.clone(), 0.05))
        self.assertIn("non-finite", relative_l2_disagreement(nan, a, 0.05) or "")
        inf = torch.tensor([float("inf"), 1.0])
        minus_inf = torch.tensor([float("-inf"), 1.0])
        self.assertIn(
            "non-finite", relative_l2_disagreement(inf, minus_inf, 0.05) or ""
        )
        # Large float64 values must not overflow to agreeing infinities.
        big = torch.tensor([1e100], dtype=torch.float64)
        self.assertIn(
            "relative L2", relative_l2_disagreement(big, big * 1e-10, 0.05) or ""
        )
        # ... and an infinity must keep its sign.
        inf = a.clone()
        inf[5] = float("inf")
        opposite = inf.clone()
        opposite[5] = float("-inf")
        self.assertIsNone(relative_l2_disagreement(inf, inf.clone(), 0.05))
        self.assertIn("non-finite", relative_l2_disagreement(opposite, inf, 0.05) or "")
        self.assertIn("non-finite", relative_l2_disagreement(inf, opposite, 0.05) or "")
        # A float64 leaf keeps its range, the norms neither overflow nor
        # underflow, and a complex leaf's imaginary parts count.
        wide = torch.tensor([1e100, 1.0], dtype=torch.float64, device=DEVICE)
        wider = torch.tensor([1e200, 1.0], dtype=torch.float64, device=DEVICE)
        infinite = torch.tensor([math.inf, 1.0], dtype=torch.float64, device=DEVICE)
        self.assertIsNone(relative_l2_disagreement(wide, wide.clone(), 0.05))
        self.assertIn(
            "non-finite", relative_l2_disagreement(wide, infinite, 0.05) or ""
        )
        self.assertIn("relative L2", relative_l2_disagreement(wide, wider, 0.05) or "")
        large = torch.full([2], 1e20, device=DEVICE)
        self.assertIn(
            "relative L2", relative_l2_disagreement(large, large * 1.1, 0.05) or ""
        )
        tiny = torch.full([2], 1e-30, device=DEVICE)
        self.assertIn("relative L2", relative_l2_disagreement(tiny, -tiny, 0.05) or "")
        # A subnormal peak: CUDA divides by a Python number through its
        # reciprocal in the tensor's dtype, an infinity here.
        for subnormal in (
            torch.full([4], 1e-40, device=DEVICE),
            torch.full([4], 1e-310, dtype=torch.float64, device=DEVICE),
        ):
            self.assertIsNone(
                relative_l2_disagreement(subnormal, subnormal.clone(), 0.05)
            )
            self.assertIn(
                "relative L2",
                relative_l2_disagreement(subnormal, -subnormal, 0.05) or "",
            )
        twisted = torch.tensor([1 + 2j, 3 + 4j], device=DEVICE)
        self.assertIsNone(relative_l2_disagreement(twisted, twisted.clone(), 0.05))
        self.assertIn(
            "relative L2",
            relative_l2_disagreement(
                twisted, torch.tensor([1 - 5j, 3 + 9j], device=DEVICE), 0.05
            )
            or "",
        )
        ints = torch.arange(8, device=DEVICE)
        self.assertIsNone(relative_l2_disagreement(ints, ints.clone(), 0.05))
        self.assertIn("differs", relative_l2_disagreement(ints, ints + 1, 0.05) or "")
        self.assertIn("structure", relative_l2_disagreement((a, a), (a,), 0.05) or "")
        self.assertIn(
            "against", relative_l2_disagreement(a, a.to(torch.bfloat16), 0.05) or ""
        )
        zeros = torch.zeros([8], device=DEVICE)
        self.assertIsNone(relative_l2_disagreement(zeros, zeros.clone(), 0.05))
        self.assertIsNotNone(relative_l2_disagreement(zeros, zeros + 1, 0.05))

    def test_autotune_baseline_tolerance(self) -> None:
        # Two kernels on every backend: CuTe ignores ``num_warps``, and one
        # generated source is checked once.
        cfg1 = helion.Config(block_sizes=[1], num_warps=4)
        cfg2 = helion.Config(block_sizes=[2], num_warps=8)
        a, b = torch.randn([32], device=DEVICE), torch.randn([32], device=DEVICE)

        # Baseline that returns slightly incorrect result (1e-4 error)
        def incorrect_baseline(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a + b + 1e-4

        # Test both strict (1e-5) and lenient (1e-3) tolerances
        for tol, expect_reject in [(1e-5, True), (1e-3, False)]:
            # The tolerance plumbing under test is shared with the in-process
            # accuracy path; skip the benchmark worker subprocess (seconds of
            # startup overhead per kernel).
            @helion.kernel(
                configs=[cfg1, cfg2],
                autotune_baseline_fn=incorrect_baseline,
                autotune_baseline_atol=tol,
                autotune_baseline_rtol=tol,
                autotune_benchmark_subprocess=False,
            )
            def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                o = torch.empty_like(a)
                for t in hl.tile(o.size()):
                    o[t] = a[t] + b[t]
                return o

            bound = add.bind((a, b))
            search = FiniteSearch(bound, (a, b), configs=[cfg1, cfg2])

            if expect_reject:
                # No config ran: every one of them fails validation.
                with self.assertRaises(helion.exc.NoConfigFound):
                    search.autotune()
                # All configs should have tripped the accuracy mismatch counter
                self.assertEqual(
                    search._autotune_metrics.num_accuracy_failures, len(search.configs)
                )
            else:
                winner = search.autotune()
                self.assertIn(winner, (cfg1, cfg2))
                self.assertEqual(search._autotune_metrics.num_accuracy_failures, 0)

    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    def test_autotune_fp8_automatic_tolerance(self) -> None:
        """fp8 outputs compare dequantized within one ulp by default; the
        bitwise mode keeps the automatic 0.0 tolerances."""
        cfg1 = helion.Config(block_sizes=[16], num_warps=4)
        cfg2 = helion.Config(block_sizes=[32], num_warps=8)

        for mode, expected_tolerance in (("ulp", 1e-2), ("bitwise", 0.0)):
            # Test with float8_e4m3fn as a representative fp8 dtype. The
            # automatic tolerance selection under test is parent-side; skip the
            # benchmark worker subprocess (seconds of startup overhead).
            @helion.kernel(
                configs=[cfg1, cfg2],
                autotune_benchmark_subprocess=False,
                autotune_fp8_accuracy=mode,
            )
            def cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty(x.size(), dtype=torch.float8_e4m3fn, device=x.device)
                for t in hl.tile(x.size()):
                    out[t] = x[t].to(torch.float8_e4m3fn)
                return out

            x = torch.randn([64], device=DEVICE)
            bound = cast_to_fp8.bind((x,))
            search = FiniteSearch(bound, (x,), configs=[cfg1, cfg2])
            search._prepare()

            self.assertEqual(
                search.benchmark_provider._effective_atol,
                expected_tolerance,
                f"Expected automatic atol={expected_tolerance} for fp8 under "
                f"{mode}, got {search.benchmark_provider._effective_atol}",
            )
            self.assertEqual(
                search.benchmark_provider._effective_rtol,
                expected_tolerance,
                f"Expected automatic rtol={expected_tolerance} for fp8 under "
                f"{mode}, got {search.benchmark_provider._effective_rtol}",
            )

            # Should successfully autotune without error
            winner = search.autotune()
            self.assertIn(winner, (cfg1, cfg2))
            self.assertEqual(search._autotune_metrics.num_accuracy_failures, 0)

    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    def test_autotune_fp8_one_ulp_flips_pass_unless_bitwise(self) -> None:
        """A baseline that rounds an intermediate differently flips a fraction
        of fp8 outputs by one bucket in both directions; the default ulp mode
        admits those configs, the bitwise mode rejects them."""
        cfg1 = helion.Config(block_sizes=[16], num_warps=4)
        cfg2 = helion.Config(block_sizes=[32], num_warps=8)

        def flipped_baseline(x: torch.Tensor) -> torch.Tensor:
            exact = x.to(torch.float8_e4m3fn)
            values = exact.float()
            finfo = torch.finfo(torch.float8_e4m3fn)
            _, exponent = torch.frexp(values.abs().clamp_min(finfo.smallest_normal))
            ulp = torch.ldexp(torch.full_like(values, finfo.eps), exponent - 1)
            generator = torch.Generator().manual_seed(0)
            flip = torch.rand(values.shape, generator=generator) < 0.2
            direction = torch.where(
                torch.rand(values.shape, generator=generator) < 0.5, 1.0, -1.0
            )
            return torch.where(
                flip.to(x.device), values + direction.to(x.device) * ulp, values
            ).to(torch.float8_e4m3fn)

        for mode, expect_failures in (("ulp", 0), ("bitwise", 2)):

            @helion.kernel(
                configs=[cfg1, cfg2],
                autotune_baseline_fn=flipped_baseline,
                autotune_benchmark_subprocess=False,
                autotune_fp8_accuracy=mode,
            )
            def cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty(x.size(), dtype=torch.float8_e4m3fn, device=x.device)
                for t in hl.tile(x.size()):
                    out[t] = x[t].to(torch.float8_e4m3fn)
                return out

            x = torch.randn([4096], device=DEVICE) * 0.3
            bound = cast_to_fp8.bind((x,))
            search = FiniteSearch(bound, (x,), configs=[cfg1, cfg2])
            if expect_failures:
                with self.assertRaises(helion.exc.NoConfigFound):
                    search.autotune()
            else:
                winner = search.autotune()
                self.assertIn(winner, (cfg1, cfg2))
            self.assertEqual(
                search._autotune_metrics.num_accuracy_failures, expect_failures
            )

    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    def test_autotune_fp8_explicit_zero_tolerances_compare_bitwise(self) -> None:
        """Explicit ``atol=0, rtol=0`` on an fp8 output asks for exact bytes:
        the provider selects the bitwise comparison under the default 'ulp'
        setting instead of granting a one-ulp allowance."""
        cfg1 = helion.Config(block_sizes=[16], num_warps=4)
        cfg2 = helion.Config(block_sizes=[32], num_warps=8)

        @helion.kernel(
            configs=[cfg1, cfg2],
            autotune_baseline_atol=0.0,
            autotune_baseline_rtol=0.0,
            autotune_benchmark_subprocess=False,
        )
        def cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty(x.size(), dtype=torch.float8_e4m3fn, device=x.device)
            for t in hl.tile(x.size()):
                out[t] = x[t].to(torch.float8_e4m3fn)
            return out

        x = torch.randn([64], device=DEVICE)
        bound = cast_to_fp8.bind((x,))
        self.assertEqual(bound.settings.autotune_fp8_accuracy, "ulp")
        search = FiniteSearch(bound, (x,), configs=[cfg1, cfg2])
        search._prepare()
        self.assertEqual(search.benchmark_provider._fp8_accuracy, "bitwise")
        self.assertEqual(search.benchmark_provider._effective_atol, 0.0)
        self.assertEqual(search.benchmark_provider._effective_rtol, 0.0)
        winner = search.autotune()
        self.assertIn(winner, (cfg1, cfg2))
        self.assertEqual(search._autotune_metrics.num_accuracy_failures, 0)

    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    def test_autotune_fp8_explicit_tolerance_override(self) -> None:
        """Test that explicit tolerances override automatic fp8 detection."""
        cfg1 = helion.Config(block_sizes=[16], num_warps=4)
        cfg2 = helion.Config(block_sizes=[32], num_warps=8)

        # User explicitly sets non-zero tolerances despite fp8 output
        @helion.kernel(
            configs=[cfg1, cfg2],
            autotune_baseline_atol=1e-5,
            autotune_baseline_rtol=1e-5,
        )
        def cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty(x.size(), dtype=torch.float8_e4m3fn, device=x.device)
            for t in hl.tile(x.size()):
                out[t] = x[t].to(torch.float8_e4m3fn)
            return out

        x = torch.randn([64], device=DEVICE)
        bound = cast_to_fp8.bind((x,))
        search = FiniteSearch(bound, (x,), configs=[cfg1, cfg2])
        search._prepare()

        # Should respect user's explicit tolerances, not override to 0.0
        self.assertEqual(search.benchmark_provider._effective_atol, 1e-5)
        self.assertEqual(search.benchmark_provider._effective_rtol, 1e-5)

    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    def test_autotune_mixed_fp8_and_fp32_output(self) -> None:
        """Test that the accuracy check works with mixed fp8+fp32 outputs."""
        cfg1 = helion.Config(block_sizes=[16], num_warps=4)
        cfg2 = helion.Config(block_sizes=[32], num_warps=8)

        # The fp8 handling under test lives in the shared accuracy.assert_close;
        # skip the benchmark worker subprocess (seconds of startup overhead).
        @helion.kernel(configs=[cfg1, cfg2], autotune_benchmark_subprocess=False)
        def mixed_output(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            fp8_out = torch.empty(x.size(), dtype=torch.float8_e4m3fn, device=x.device)
            fp32_out = torch.empty(x.size(), dtype=torch.float32, device=x.device)
            for t in hl.tile(x.size()):
                fp8_out[t] = x[t].to(torch.float8_e4m3fn)
                fp32_out[t] = x[t] * 2.0
            return fp8_out, fp32_out

        x = torch.randn([64], device=DEVICE)
        bound = mixed_output.bind((x,))
        search = FiniteSearch(bound, (x,), configs=[cfg1, cfg2])

        # Should successfully autotune without error
        winner = search.autotune()
        self.assertIn(winner, (cfg1, cfg2))
        self.assertEqual(search._autotune_metrics.num_accuracy_failures, 0)

    @pytest.mark.slow
    def test_autotune_configuration_cloning(self) -> None:
        """Tests base_search._clone_args function."""

        config1 = helion.Config(block_sizes=[32, 32], num_warps=4)
        config2 = helion.Config(block_sizes=[64, 64], num_warps=8)

        @helion.kernel(
            configs=[config1, config2],
            autotune_log_level=0,
        )
        def nested_in_place_add(
            a: Sequence[torch.Tensor],
            b: Sequence[torch.Tensor],
            epsilon: float,
            out: Sequence[torch.Tensor],
        ):
            for tile in hl.tile(out[0].size()):
                out[0][tile] += a[0][tile] + b[0][tile] + epsilon
            for tile in hl.tile(out[1].size()):
                out[1][tile] += a[1][tile] + b[1][tile] + epsilon

        epsilon = 1e-6
        args = (
            [torch.ones([128], device=DEVICE), torch.ones([128], device=DEVICE)],
            [torch.ones([128], device=DEVICE), torch.ones([128], device=DEVICE)],
            epsilon,
            [torch.zeros([128], device=DEVICE), torch.zeros([128], device=DEVICE)],
        )

        # Run autotuning
        nested_in_place_add(*args)

        # test that we overwrite c only once and the arguments are correctly
        #  cloned for each autotune run
        ref_out = [
            torch.full([128], 2.0, device=DEVICE) + epsilon,
            torch.full([128], 2.0, device=DEVICE) + epsilon,
        ]
        torch.testing.assert_close(args[3], ref_out)

    def test_only_mutated_tensors_cloned_during_benchmark(self) -> None:
        """
        During benchmarking, only mutated tensors should be cloned.
        Non-mutated tensors should only be cloned during initialization.
        """
        config1 = helion.Config(block_sizes=[32], num_warps=4)
        config2 = helion.Config(block_sizes=[64], num_warps=4)

        # The in-process benchmark path's cloning policy (the killable worker
        # clones a candidate's mutated arguments in its own process).
        @helion.kernel(
            configs=[config1, config2],
            autotune_log_level=0,
            autotune_benchmark_subprocess=False,
        )
        def inplace_add(
            a: torch.Tensor,
            b: torch.Tensor,
            epsilon: float,
            out: torch.Tensor,
        ):
            for tile in hl.tile(out.size()):
                out[tile] += a[tile] + b[tile] + epsilon

        a = torch.full([128], 1.0, device=DEVICE)
        b = torch.full([128], 2.0, device=DEVICE)
        epsilon = 1e-6
        out = torch.zeros([128], device=DEVICE)
        # A promoted execution default runs the baseline twice (the default,
        # then the reference it is checked against): one more clone of every
        # argument.
        spec = inplace_add.bind((a, b, epsilon, out)).config_spec
        promoted = int(
            spec.default_config().config != spec.autotune_reference_config().config
        )

        # Track clones separately for mutated vs non-mutated tensors
        mutated_ptrs = {out.data_ptr()}
        non_mutated_ptrs = {a.data_ptr(), b.data_ptr()}
        mutated_clones = [0]
        non_mutated_clones = [0]

        original_clone = torch.Tensor.clone

        def tracking_clone(self, *args, **kwargs):
            result = original_clone(self, *args, **kwargs)
            if self.data_ptr() in mutated_ptrs:
                mutated_ptrs.add(result.data_ptr())
                mutated_clones[0] += 1
            if self.data_ptr() in non_mutated_ptrs:
                non_mutated_ptrs.add(result.data_ptr())
                non_mutated_clones[0] += 1
            return result

        with patch.object(torch.Tensor, "clone", tracking_clone):
            inplace_add(a, b, epsilon, out)

        # Mutated tensor (out) should be cloned during baseline AND benchmarking:
        #   _compute_baseline: 1 (+ 1 per promoted default) + baseline_post_args: 1
        #   + 2 benchmark runs = 4 total (the kernel pins the in-process
        #   benchmark path above; in the killable worker the clones happen
        #   where this patch does not reach).
        self.assertEqual(
            mutated_clones[0],
            4 + promoted,
            f"Mutated tensor cloned {mutated_clones[0]} times, expected {4 + promoted}.",
        )

        # Non-mutated tensors (a, b) should only be cloned during baseline:
        #   _compute_baseline: 2 (+ 2 per promoted default) = 2 total
        self.assertEqual(
            non_mutated_clones[0],
            2 + 2 * promoted,
            f"Non-mutated tensors cloned {non_mutated_clones[0]} times, expected "
            f"{2 + 2 * promoted}. Only mutated tensors should be cloned during "
            "benchmarking.",
        )

        expected = torch.full([128], 3.0, device=DEVICE) + epsilon
        torch.testing.assert_close(out, expected)

    def test_chunked_allclose_memory(self):
        """Test that autotuning accuracy checks use chunked comparison for large tensors."""
        import helion.autotuner.accuracy as _accuracy

        numel = 2**22  # 4M float32 elements (~16 MB each)
        # The default chunk_size (2**22) would not chunk a tensor this small,
        # so pass a smaller one through the patched helper below; 4 chunks is
        # enough to exercise the chunked path and its memory bound.
        chunk_size = 2**20

        config1 = helion.Config(block_sizes=[128], num_warps=4)
        config2 = helion.Config(block_sizes=[256], num_warps=4)

        # Pin the accuracy check to the parent so the patched chunked helper
        # below is observed; the default subprocess path runs it in the worker.
        @helion.kernel(
            configs=[config1, config2],
            autotune_log_level=0,
            autotune_benchmark_subprocess=False,
        )
        def vec_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(a.size()):
                out[tile] = a[tile] + b[tile]
            return out

        a = torch.randn(numel, device=DEVICE)
        b = torch.randn(numel, device=DEVICE)

        # Measure naive baseline: peak memory of torch.testing.assert_close
        # on tensors of the same size
        ref_a = torch.randn(numel, device=DEVICE)
        ref_b = ref_a.clone()
        torch.accelerator.empty_cache()
        torch.accelerator.reset_peak_memory_stats()
        base_mem = torch.accelerator.memory_allocated()
        torch.testing.assert_close(ref_a, ref_b, atol=1e-2, rtol=1e-2)
        naive_peak = torch.accelerator.max_memory_allocated() - base_mem
        del ref_a, ref_b

        # Patch the moved chunked helper to record peak memory delta per call.
        real_chunked_assert_close = _accuracy._chunked_assert_close
        peaks: list[int] = []

        def measuring_chunked_assert_close(*args, **kwargs):
            torch.accelerator.reset_peak_memory_stats()
            before = torch.accelerator.memory_allocated()
            real_chunked_assert_close(*args, chunk_size=chunk_size, **kwargs)
            peak = torch.accelerator.max_memory_allocated() - before
            peaks.append(peak)

        with patch.object(
            _accuracy, "_chunked_assert_close", measuring_chunked_assert_close
        ):
            out = vec_add(a, b)

        # Accuracy check was called at least once
        self.assertGreater(len(peaks), 0, "Expected _chunked_assert_close to be called")

        # Every call's peak memory should be less than naive peak
        for i, p in enumerate(peaks):
            self.assertLess(
                p,
                naive_peak * 0.5,
                f"Call {i}: peak {p} should be < 50% of naive {naive_peak}",
            )

        torch.testing.assert_close(out, a + b)

    def test_autotune_baseline_accuracy_check_fn(self) -> None:
        """Test the built-in assert_close_with_mismatch_tolerance utility.

        Simulates a scenario where most elements match exactly, but a
        tiny fraction (1/N) have large diffs.  The default
        torch.testing.assert_close would reject this, but the utility
        falls back to checking mismatch_pct, max_abs_diff, and
        max_rel_diff thresholds and accepts it.
        """
        import functools

        import helion.autotuner.base_search as base_search_module

        bad_config = helion.Config(block_sizes=[1], num_warps=8)
        good_config = helion.Config(block_sizes=[1], num_warps=4)

        @helion.kernel(
            configs=[bad_config, good_config],
            autotune_log_level=0,
            autotune_baseline_accuracy_check_fn=functools.partial(
                assert_close_with_mismatch_tolerance,
                max_mismatch_pct=0.01,
                max_rel_diff=15.0,
            ),
        )
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            o = torch.empty_like(a)
            for t in hl.tile(o.size()):
                o[t] = a[t] + b[t]
            return o

        # Use a large tensor so mismatch fraction is tiny (1/N)
        N = 4096
        a = torch.randn([N], device=DEVICE)
        b = torch.randn([N], device=DEVICE)
        bound = add.bind((a, b))
        original_compile = bound.compile_config

        def inject_large_diffs_to_some_elements(
            config: helion.Config, *, allow_print: bool = True
        ):
            fn = original_compile(config, allow_print=allow_print)
            if config == bad_config:
                # Simulate mismatch: 1 element out of N with rel diff ~12
                def patched(*fn_args, **fn_kwargs):
                    result = fn(*fn_args, **fn_kwargs)
                    result[0] = result[0] + 12.0 * result[0].abs().clamp(min=1e-6)
                    return result

                return patched
            return fn

        with patch.object(
            bound,
            "compile_config",
            side_effect=inject_large_diffs_to_some_elements,
        ):
            search = FiniteSearch(bound, (a, b), configs=[bad_config, good_config])
            search._prepare()

            with patch.object(
                search.benchmark_provider,
                "_create_precompile_future",
                side_effect=lambda config, fn: base_search_module.PrecompileFuture.skip(
                    search.benchmark_provider._precompile_context(), config, True
                ),
            ):
                # bad_config has a few large diffs — custom check should accept it
                bad_time = search.benchmark(bad_config).perf
                assert not math.isinf(bad_time), (
                    "custom check should allow config with 1/N large diffs"
                )
                self.assertEqual(search._autotune_metrics.num_accuracy_failures, 0)

                # good_config produces exact match — should also pass
                good_time = search.benchmark(good_config).perf
                assert not math.isinf(good_time)
                self.assertEqual(search._autotune_metrics.num_accuracy_failures, 0)

        # Direct checks: element 0 has abs_diff=9.0, rel_diff=9.0
        actual = torch.tensor([10.0, 1.0, 1.0, 1.0], device=DEVICE)
        expected = torch.tensor([1.0, 1.0, 1.0, 1.0], device=DEVICE)

        # Only max_rel_diff exceeded (abs_diff=9 < 20, rel_diff=9 > 5)
        with self.assertRaisesRegex(AssertionError, "Relative diff too large"):
            assert_close_with_mismatch_tolerance(
                actual,
                expected,
                max_mismatch_pct=0.5,
                max_abs_diff=20.0,
                max_rel_diff=5.0,
            )

        # Only max_abs_diff exceeded (abs_diff=9 > 5, rel_diff=9 < 20)
        with self.assertRaisesRegex(AssertionError, "Absolute diff too large"):
            assert_close_with_mismatch_tolerance(
                actual,
                expected,
                max_mismatch_pct=0.5,
                max_abs_diff=5.0,
                max_rel_diff=20.0,
            )

    def test_autotune_baseline_accuracy_check_fn_rejects(self) -> None:
        """Test that a strict custom check function properly rejects configs."""
        # Two kernels on every backend: CuTe ignores ``num_warps``, and one
        # generated source is checked once.
        cfg1 = helion.Config(block_sizes=[1], num_warps=4)
        cfg2 = helion.Config(block_sizes=[2], num_warps=8)

        def strict_check(actual: object, expected: object) -> None:
            # Always reject
            raise AssertionError("strict check: always fails")

        # Custom accuracy-check fns always run in-process; skip the benchmark
        # worker subprocess (seconds of startup overhead).
        @helion.kernel(
            configs=[cfg1, cfg2],
            autotune_log_level=0,
            autotune_baseline_accuracy_check_fn=strict_check,
            autotune_benchmark_subprocess=False,
        )
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            o = torch.empty_like(a)
            for t in hl.tile(o.size()):
                o[t] = a[t] + b[t]
            return o

        a = torch.randn([32], device=DEVICE)
        b = torch.randn([32], device=DEVICE)
        bound = add.bind((a, b))
        search = FiniteSearch(bound, (a, b), configs=[cfg1, cfg2])

        with self.assertRaises(helion.exc.NoConfigFound):
            search.autotune()
        self.assertEqual(
            search._autotune_metrics.num_accuracy_failures, len(search.configs)
        )

    @onlyBackends(["cute"])
    def test_cute_checks_and_times_one_generated_source_once(self) -> None:
        """Configs that differ only in ``num_warps`` are one CuTe kernel.  In
        one search of two generated sources the real provider checks and
        times each source once and settles its second config by the source:
        deduplicated without a timing where the source passed the accuracy
        check, rejected with it where it failed."""
        configs = [
            helion.Config(block_sizes=[block_size], num_warps=num_warps)
            for block_size in (1, 2)
            for num_warps in (4, 8)
        ]
        checks: list[None] = []

        def first_source_passes(actual: object, expected: object) -> None:
            checks.append(None)
            if len(checks) > 1:
                raise AssertionError("every source after the first fails")

        @helion.kernel(
            configs=configs,
            autotune_log_level=0,
            autotune_baseline_accuracy_check_fn=first_source_passes,
            autotune_benchmark_subprocess=False,
        )
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            o = torch.empty_like(a)
            for t in hl.tile(o.size()):
                o[t] = a[t] + b[t]
            return o

        a = torch.randn([32], device=DEVICE)
        b = torch.randn([32], device=DEVICE)
        search = FiniteSearch(add.bind((a, b)), (a, b), configs=configs)
        search.autotune()

        metrics = search._autotune_metrics
        self.assertEqual(len(checks), 2)
        self.assertEqual(metrics.num_unique_sources, 2)
        self.assertEqual(metrics.num_accuracy_failures, 1)
        self.assertEqual(metrics.num_source_deduplications, 2)
        self.assertEqual(metrics.num_successful_candidate_measurements, 1)


class TestMismatchTolerance(TestCase):
    def test_get_test_float32_matmul_precision_pallas_interpret(self) -> None:
        with (
            patch("helion._testing._get_backend", return_value="pallas"),
            patch("helion._testing.is_pallas_interpret", return_value=True),
        ):
            self.assertEqual(get_test_float32_matmul_precision(), "high")

    def test_get_test_float32_matmul_precision_real_pallas(self) -> None:
        with (
            patch("helion._testing._get_backend", return_value="pallas"),
            patch("helion._testing.is_pallas_interpret", return_value=False),
        ):
            self.assertEqual(get_test_float32_matmul_precision(), "medium")

    def test_assert_close_with_mismatch_tolerance_bounds_mismatches(self) -> None:
        with self.assertRaisesRegex(
            AssertionError, "Mismatched absolute diff too large"
        ):
            assert_close_with_mismatch_tolerance(
                torch.tensor([10.0, 1.0, 1.0, 1.0], device=DEVICE),
                torch.tensor([1.0, 1.0, 1.0, 1.0], device=DEVICE),
                max_mismatch_pct=0.5,
                max_mismatched_abs_diff=5.0,
            )

    def test_assert_close_with_mismatch_tolerance_non_finite(self) -> None:
        # Matching infinities (e.g. -inf outside an attention window) are not
        # mismatches, so only the 1.5 counts against the 30% budget here ...
        inf = float("inf")
        expected = torch.tensor([-inf, 1.0, 1.0, 1.0], device=DEVICE)
        assert_close_with_mismatch_tolerance(
            torch.tensor([-inf, 1.0, 1.0, 1.5], device=DEVICE),
            expected,
            max_mismatch_pct=0.3,
            max_mismatched_abs_diff=1.0,
        )
        # ... while a one-sided inf or NaN is a mismatch with infinite diff.
        for bad in (-inf, inf, float("nan")):
            with self.assertRaisesRegex(
                AssertionError, "Mismatched absolute diff too large"
            ):
                assert_close_with_mismatch_tolerance(
                    torch.tensor([-inf, 1.0, 1.0, bad], device=DEVICE),
                    expected,
                    max_mismatch_pct=0.3,
                    max_mismatched_abs_diff=1.0,
                )
        # A matching pair of infinities (or NaNs) has a NaN raw difference,
        # which must not hide the 0.5 miss from the whole-tensor bounds.
        for pad in (-inf, float("nan")):
            actual = torch.tensor([pad, 1.0, 1.0, 1.5], device=DEVICE)
            expected = torch.tensor([pad, 1.0, 1.0, 1.0], device=DEVICE)
            assert_close_with_mismatch_tolerance(
                actual,
                expected,
                max_mismatch_pct=0.3,
                max_abs_diff=0.5,
                max_rel_diff=0.5,
            )
            with self.assertRaisesRegex(AssertionError, "Absolute diff too large"):
                assert_close_with_mismatch_tolerance(
                    actual, expected, max_mismatch_pct=0.3, max_abs_diff=0.25
                )
            with self.assertRaisesRegex(AssertionError, "Relative diff too large"):
                assert_close_with_mismatch_tolerance(
                    actual, expected, max_mismatch_pct=0.3, max_rel_diff=0.25
                )

    def test_assert_close_with_mismatch_tolerance_mixed_dtypes(self) -> None:
        # torch.isclose rejects differing dtypes; the helper must still judge
        # such inputs numerically and raise only AssertionError, which is all
        # the autotuner's accuracy check catches.
        # CPU tensors: MPS has no float64, and the helper is device-agnostic.
        actual = torch.tensor([1.0, 1.0, 1.0, 1.5])
        expected = torch.ones(4, dtype=torch.float64)
        assert_close_with_mismatch_tolerance(actual, expected, max_mismatch_pct=0.3)
        with self.assertRaisesRegex(AssertionError, "Too many mismatches"):
            assert_close_with_mismatch_tolerance(actual, expected, max_mismatch_pct=0.1)

    def test_accuracy_scaled_atol_tolerates_reduction_noise(self) -> None:
        from helion.autotuner.accuracy import assert_close

        # A large-K reduction output: elements have scale ~200, and near-zero
        # elements legitimately differ across accumulation orders by amounts
        # far above a fixed elementwise atol.
        torch.manual_seed(0)
        expected = torch.randn(64, 64, device=DEVICE) * 200.0
        expected[0, 0] = 0.05  # near-zero element from cancellation
        actual = expected.clone()
        actual[0, 0] = -0.05  # reorder-scale wobble on the near-zero element

        # The fixed elementwise default rejects the wobble...
        with self.assertRaises(AssertionError):
            assert_close(actual, expected, atol=1e-2, rtol=1e-2)
        # ...the scaled floor (atol * max(1, rms(expected))) accepts it...
        assert_close(
            actual, expected, atol=1e-2, rtol=1e-2, scale_atol_by_expected_rms=True
        )
        # ...but a genuinely wrong element at the output's own scale still fails.
        actual[1, 1] = expected[1, 1] + 100.0
        with self.assertRaises(AssertionError):
            assert_close(
                actual, expected, atol=1e-2, rtol=1e-2, scale_atol_by_expected_rms=True
            )

    def test_accuracy_scaled_atol_survives_inf_in_baseline(self) -> None:
        from helion.autotuner.accuracy import assert_close

        # An inf element in the baseline (log-space outputs, masked rows) must
        # not blow the RMS up to inf and disable the gate for the rest of the
        # tensor.
        expected = torch.randn(64, device=DEVICE)
        expected[0] = float("-inf")
        actual = expected.clone()
        actual[1] = expected[1] + 1e6
        with self.assertRaises(AssertionError):
            assert_close(
                actual, expected, atol=1e-2, rtol=1e-2, scale_atol_by_expected_rms=True
            )

    def test_accuracy_scaled_atol_rms_skips_masked_positions(self) -> None:
        from helion.autotuner.accuracy import assert_close

        # Masked positions (a causal ``-inf`` column of a large-scale score
        # output) carry no scale information: the RMS is taken over the finite
        # elements, so the reduction-noise floor still applies to the rest of
        # the tensor instead of collapsing to the unscaled atol.
        torch.manual_seed(0)
        expected = torch.randn(64, 64, device=DEVICE) * 200.0
        expected[:, 0] = float("-inf")
        expected[1, 1] = 0.05  # near-zero element from cancellation
        actual = expected.clone()
        actual[1, 1] = -0.05  # reorder-scale wobble on the near-zero element
        with self.assertRaises(AssertionError):
            assert_close(actual, expected, atol=1e-2, rtol=1e-2)
        assert_close(
            actual, expected, atol=1e-2, rtol=1e-2, scale_atol_by_expected_rms=True
        )
        # Masked positions are compared exactly: a finite value where the
        # baseline is masked, or a mask where the baseline is finite, fails
        # whatever the scaled floor is.
        unmasked = expected.clone()
        unmasked[2, 0] = 0.0
        with self.assertRaises(AssertionError):
            assert_close(
                unmasked,
                expected,
                atol=1e-2,
                rtol=1e-2,
                scale_atol_by_expected_rms=True,
            )
        overmasked = expected.clone()
        overmasked[2, 2] = float("-inf")
        with self.assertRaises(AssertionError):
            assert_close(
                overmasked,
                expected,
                atol=1e-2,
                rtol=1e-2,
                scale_atol_by_expected_rms=True,
            )
        # An all-masked baseline keeps the unscaled floor (RMS over no
        # elements is 0, and max(1, 0) == 1).
        masked = torch.full((16,), float("-inf"), device=DEVICE)
        assert_close(
            masked.clone(),
            masked,
            atol=1e-2,
            rtol=1e-2,
            scale_atol_by_expected_rms=True,
        )

    def test_accuracy_scaled_atol_no_op_for_small_scale_outputs(self) -> None:
        from helion.autotuner.accuracy import assert_close

        # Outputs with rms <= 1 (e.g. probabilities) keep the exact tolerance:
        # max(1, rms) == 1, so scaling never loosens well-scaled checks.
        expected = torch.full((32,), 0.5, device=DEVICE)
        actual = expected.clone()
        actual[0] += 0.05
        for scale in (False, True):
            with self.assertRaises(AssertionError):
                assert_close(
                    actual,
                    expected,
                    atol=1e-2,
                    rtol=1e-2,
                    scale_atol_by_expected_rms=scale,
                )


@onlyBackends(["triton", "cute"])
class TestAutotuneIgnoreErrors(TestCase):
    def _make_compile_failure_search(self) -> BaseSearch:
        return mock_search(
            Settings(
                autotune_precompile=None,
                autotune_log_level=logging.CRITICAL,
            ),
            compile_config=None,
        )

    def _run_late_compile_failures(
        self,
        late_configs: Sequence[helion.Config],
        error_for: Callable[[helion.Config], Exception],
    ) -> tuple[list[object], list[object]]:
        search = self._make_compile_failure_search()
        valid = helion.Config(block_sizes=[1])

        def compile_config(
            config: helion.Config, **_kwargs: object
        ) -> Callable[..., None]:
            if config == valid:
                return lambda *args, **kwargs: None
            raise error_for(config)

        with (
            patch.object(search.kernel, "compile_config", side_effect=compile_config),
            patch.object(
                search.benchmark_provider,
                "_benchmark_function",
                return_value=1.0,
            ),
        ):
            initial = search.benchmark_batch([valid], desc="initial")
            late = search.benchmark_batch(list(late_configs), desc="late")
        self.assertIs(initial[0].config, valid)
        for result, config in zip(late, late_configs, strict=True):
            self.assertIs(result.config, config)
        return initial, late

    def test_settings_flag_from_env(self):
        with patch.dict(
            os.environ, {"HELION_AUTOTUNE_IGNORE_ERRORS": "1"}, clear=False
        ):
            settings = Settings()
        self.assertTrue(settings.autotune_ignore_errors)

    def test_benchmark_raise_includes_hint(self):
        settings = Settings(
            autotune_ignore_errors=False,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)

        def bad_fn(*_args):
            raise RuntimeError("boom")

        with patch("torch.accelerator.synchronize", autospec=True) as sync:
            sync.return_value = None
            with pytest.raises(exc.TritonError) as err:
                search.benchmark_provider._benchmark_function("cfg", bad_fn)

        assert "HELION_AUTOTUNE_IGNORE_ERRORS" in str(err.value)

    def test_llvm_translation_failure_skips_config(self):
        settings = Settings(
            autotune_ignore_errors=False,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)

        def bad_fn(*_args):
            raise RuntimeError("failed to translate module to LLVM IR")

        with patch("torch.accelerator.synchronize", autospec=True) as sync:
            sync.return_value = None
            result = search.benchmark_provider._benchmark_function("cfg", bad_fn)

        self.assertEqual(result, float("inf"))
        self.assertEqual(search._autotune_metrics.num_compile_failures, 1)

    def test_cuda_oom_skips_config(self):
        settings = Settings(
            autotune_ignore_errors=False,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)

        def bad_fn(*_args):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        with patch("torch.accelerator.synchronize", autospec=True) as sync:
            sync.return_value = None
            result = search.benchmark_provider._benchmark_function("cfg", bad_fn)

        self.assertEqual(result, float("inf"))
        self.assertEqual(search._autotune_metrics.num_compile_failures, 1)

    def test_ignore_errors_skips_logging_and_raise(self):
        settings = Settings(
            autotune_ignore_errors=True,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)

        def bad_fn(*_args):
            raise RuntimeError("boom")

        with patch("torch.accelerator.synchronize", autospec=True) as sync:
            sync.return_value = None
            with patch.object(search.log, "warning") as warn:
                result = search.benchmark_provider._benchmark_function("cfg", bad_fn)

        self.assertEqual(result, float("inf"))
        warn.assert_not_called()

    def test_clear_jit_fast_path_caches(self):
        settings = Settings(
            autotune_precompile=None,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)
        calls = []

        class FakeJITFunction:
            def clear_fast_path_caches(self) -> None:
                calls.append("cleared")

        def generated_kernel() -> None:
            return None

        globals_key = f"_helion_{generated_kernel.__name__}"
        generated_kernel.__globals__[globals_key] = FakeJITFunction()
        try:
            search.benchmark_provider._clear_jit_fast_path_caches(generated_kernel)
        finally:
            del generated_kernel.__globals__[globals_key]

        self.assertEqual(calls, ["cleared"])

    def test_clear_jit_fast_path_caches_does_not_clear_device_caches(self):
        settings = Settings(
            autotune_precompile=None,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)

        class FakeJITFunction:
            def __init__(self) -> None:
                self.device_caches = {"compiled": object()}

            def clear_fast_path_caches(self) -> None:
                return None

        def generated_kernel() -> None:
            return None

        jit_fn = FakeJITFunction()
        device_caches = jit_fn.device_caches
        globals_key = f"_helion_{generated_kernel.__name__}"
        generated_kernel.__globals__[globals_key] = jit_fn
        try:
            search.benchmark_provider._clear_jit_fast_path_caches(generated_kernel)
        finally:
            del generated_kernel.__globals__[globals_key]

        self.assertIs(jit_fn.device_caches, device_caches)
        self.assertEqual(list(jit_fn.device_caches), ["compiled"])

    def test_clear_jit_fast_path_caches_ignores_cleanup_errors(self):
        settings = Settings(
            autotune_precompile=None,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)

        class FakeJITFunction:
            def clear_fast_path_caches(self) -> None:
                raise RuntimeError("cleanup failed")

        def generated_kernel() -> None:
            return None

        globals_key = f"_helion_{generated_kernel.__name__}"
        generated_kernel.__globals__[globals_key] = FakeJITFunction()
        try:
            search.benchmark_provider._clear_jit_fast_path_caches(generated_kernel)
        finally:
            del generated_kernel.__globals__[globals_key]

    def test_benchmark_function_clears_jit_fast_path_caches_on_success(self):
        settings = Settings(
            autotune_accuracy_check=False,
            autotune_precompile=None,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings, ("arg0",))

        def compiled_fn(*_args):
            return None

        bench_fn = Mock(return_value=None)
        search.kernel.env = SimpleNamespace(process_group_name=None, device=DEVICE)
        search.kernel.bench_compile_config = Mock(return_value=bench_fn)

        with (
            patch("torch.accelerator.synchronize", autospec=True) as sync,
            patch(
                "helion.autotuner.benchmark_provider.do_bench",
                return_value=1.25,
            ),
            patch.object(
                search.benchmark_provider, "_clear_jit_fast_path_caches"
            ) as clear,
        ):
            sync.return_value = None
            result = search.benchmark_provider._benchmark_function("cfg", compiled_fn)

        self.assertEqual(result, 1.25)
        clear.assert_called_once_with(compiled_fn)

    def test_benchmark_function_clears_jit_fast_path_caches_on_error(self):
        settings = Settings(
            autotune_ignore_errors=True,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)

        def bad_fn(*_args):
            raise RuntimeError("boom")

        with (
            patch("torch.accelerator.synchronize", autospec=True) as sync,
            patch.object(
                search.benchmark_provider, "_clear_jit_fast_path_caches"
            ) as clear,
        ):
            sync.return_value = None
            result = search.benchmark_provider._benchmark_function("cfg", bad_fn)

        self.assertEqual(result, float("inf"))
        clear.assert_called_once_with(bad_fn)

    def test_traceback_cleared_str(self):
        """Test that str(e) still has meaningful content after e.__traceback__ = None."""
        settings = Settings(
            autotune_ignore_errors=False,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)

        def bad_fn(*_args):
            raise RuntimeError("test error with meaningful message")

        with (
            patch("torch.accelerator.synchronize", autospec=True) as sync,
            patch(
                "helion.autotuner.benchmark_provider.classify_triton_exception",
                return_value="raise",
            ),
        ):
            sync.return_value = None
            with pytest.raises(exc.TritonError) as err:
                search.benchmark_provider._benchmark_function("cfg", bad_fn)

        # Verify the traceback was cleared
        assert err.value.__cause__.__traceback__ is None
        # Verify the error message is still accessible and meaningful
        assert "RuntimeError: test error with meaningful message" in str(err.value)

    def test_traceback_cleared_raise_from(self):
        """Test that 'raise ... from e' still has meaningful stack after e.__traceback__ = None."""
        settings = Settings(
            autotune_ignore_errors=False,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)

        original_exception = RuntimeError("original error in except block")

        def bad_fn(*_args):
            raise original_exception

        with (
            patch("torch.accelerator.synchronize", autospec=True) as sync,
            patch(
                "helion.autotuner.benchmark_provider.classify_triton_exception",
                return_value="raise",
            ),
        ):
            sync.return_value = None
            with pytest.raises(exc.TritonError) as err:
                search.benchmark_provider._benchmark_function("cfg", bad_fn)

        # Verify the traceback was cleared
        assert err.value.__cause__.__traceback__ is None
        # Verify the exception chain is preserved even after __traceback__ = None
        assert err.value.__cause__ is original_exception
        assert str(original_exception) == "original error in except block"
        # Verify we can still get the error type and message
        assert type(err.value.__cause__).__name__ == "RuntimeError"

    @pytest.mark.cpu_only
    def test_benchmark_results_aligned_when_compile_fails(self):
        """benchmark_batch must return one result per input config even when some
        fail to compile."""
        settings = Settings(
            autotune_precompile=None,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)

        call_count = 0

        def fail_second(config, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("simulated compile failure")
            return lambda *a, **kw: None

        search.kernel.compile_config = None
        search.kernel.env = SimpleNamespace(process_group_name=None, device=DEVICE)
        configs = [helion.Config(block_sizes=[size]) for size in (1, 2, 4)]
        with (
            patch.object(search.kernel, "compile_config", side_effect=fail_second),
            patch.object(
                search.benchmark_provider,
                "_benchmark_function",
                return_value=1.0,
            ),
        ):
            results = search.benchmark_batch(configs, desc="test")

        self.assertEqual(len(results), 3)
        for result, config in zip(results, configs, strict=True):
            self.assertIs(result.config, config)
        self.assertEqual(results[0].perf, 1.0)
        self.assertEqual(results[1].perf, float("inf"))
        self.assertEqual(results[1].status, "error")
        self.assertEqual(results[2].perf, 1.0)
        self.assertEqual(search._autotune_metrics.num_compile_failures, 1)

    @pytest.mark.cpu_only
    def test_compile_failure_diagnostics_follow_error_policy(self) -> None:
        cases = (
            (
                torch.cuda.OutOfMemoryError("allocation failed"),
                False,
                logging.WARNING,
                None,
                False,
            ),
            (
                torch.cuda.OutOfMemoryError("allocation failed"),
                False,
                logging.DEBUG,
                None,
                True,
            ),
            (
                RuntimeError("PassManager::run failed"),
                False,
                logging.WARNING,
                None,
                True,
            ),
            (RuntimeError("unexpected compiler bug"), True, logging.DEBUG, None, False),
            (
                RuntimeError("backend resource limit"),
                False,
                logging.WARNING,
                "debug",
                False,
            ),
        )
        for error, ignore, level, backend_action, visible in cases:
            with self.subTest(error=error, ignore=ignore, level=level):
                output = io.StringIO()
                with redirect_stderr(output):
                    search = mock_search(
                        Settings(
                            autotune_precompile=None,
                            autotune_ignore_errors=ignore,
                            autotune_log_level=level,
                        )
                    )
                    search.kernel.compile_config = Mock(side_effect=error)
                    search.kernel.config_spec.backend.classify_autotune_exception = (
                        Mock(return_value=backend_action)
                    )
                    results = search.benchmark_batch(
                        [helion.Config(block_sizes=[1])],
                        raise_if_no_viable_config=False,
                    )
                self.assertEqual([r.status for r in results], ["error"])
                self.assertEqual(search._autotune_metrics.num_compile_failures, 1)
                text = output.getvalue()
                self.assertEqual(
                    "Skipping config that failed to compile" in text, visible
                )
                self.assertEqual("Traceback (most recent call last):" in text, visible)
                if visible:
                    self.assertIn(str(error), text)

    @pytest.mark.cpu_only
    def test_initial_compile_failures_raise(self) -> None:
        cases: tuple[tuple[str, type[Exception], str, Exception], ...] = (
            (
                "invalid",
                exc.InvalidConfig,
                "invalid initial config",
                exc.InvalidConfig("invalid initial config"),
            ),
            (
                "runtime",
                RuntimeError,
                "initial compiler failure",
                RuntimeError("initial compiler failure"),
            ),
        )
        for config, error_type, message, error in cases:
            with self.subTest(config=config):
                search = self._make_compile_failure_search()
                with (
                    patch.object(
                        search.kernel,
                        "compile_config",
                        side_effect=error,
                    ),
                    self.assertRaisesRegex(error_type, message),
                ):
                    search.benchmark_batch(
                        [helion.Config(block_sizes=[1])], desc="initial"
                    )

    @pytest.mark.cpu_only
    def test_initial_compile_failures_skipped_when_fallback_available(self) -> None:
        search = self._make_compile_failure_search()
        config = helion.Config(block_sizes=[1])
        with patch.object(
            search.kernel,
            "compile_config",
            side_effect=exc.BackendUnsupported("cute", "seed config unsupported"),
        ):
            results = search.benchmark_batch(
                [config], desc="initial", raise_if_no_viable_config=False
            )
        self.assertIs(results[0].config, config)
        self.assertEqual([result.perf for result in results], [float("inf")])
        self.assertEqual([result.status for result in results], ["error"])
        self.assertEqual(search._autotune_metrics.num_compile_failures, 1)

    @pytest.mark.cpu_only
    def test_late_compile_failures_are_skipped(self) -> None:
        cases = (
            (
                "invalid",
                lambda config: exc.InvalidConfig(f"invalid late neighbor: {config}"),
            ),
            ("runtime", lambda config: RuntimeError("late compiler failure")),
            (
                "unsupported",
                lambda config: exc.BackendUnsupported(
                    "cute", f"unsupported late neighbor {config}"
                ),
            ),
        )
        for prefix, error_for in cases:
            with self.subTest(prefix=prefix):
                initial, late = self._run_late_compile_failures(
                    (helion.Config(block_sizes=[2]), helion.Config(block_sizes=[4])),
                    error_for,
                )
                self.assertEqual(initial[0].perf, 1.0)
                self.assertEqual([result.perf for result in late], [float("inf")] * 2)
                self.assertEqual([result.status for result in late], ["error"] * 2)

    def test_autotune_log_sink_writes_csv_and_log(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        base_path = Path(tmpdir.name) / "autotune_run"
        settings = Settings(
            autotune_log=str(base_path),
            autotune_log_level=logging.CRITICAL,
        )
        logger = AutotuningLogger(settings)
        config = helion.Config(block_sizes=[32], num_warps=4)
        with logger.autotune_logging():
            config_id = logger.register_config(config)
            entry = AutotuneLogEntry(
                generation=5,
                status="ok",
                perf_ms=1.234,
                compile_time=0.5,
                config_id=config_id,
                config=config,
                source_hash="source-abc",
            )
            logger.record_autotune_entry(entry)
            logger("finalized entry", level=logging.CRITICAL)

        csv_path = base_path.with_suffix(".csv")
        log_path = base_path.with_suffix(".log")
        self.assertTrue(csv_path.exists())
        self.assertTrue(log_path.exists())
        rows = list(csv.reader(csv_path.read_text().splitlines()))
        self.assertEqual(len(rows), 2)  # header + exactly the one recorded entry
        header, row = rows[0], rows[1]
        self.assertEqual(
            header,
            [
                "run_id",
                "timestamp_s",
                "config_id",
                "generation",
                "status",
                "perf_ms",
                "compile_time_s",
                "config",
            ],
        )

        def cell(name: str) -> str:
            return row[header.index(name)]

        # No metadata supplied here, so the run_id join key is empty.
        self.assertEqual(cell("run_id"), "")
        self.assertEqual(cell("config_id"), config_id)
        self.assertEqual(cell("generation"), "5")
        self.assertEqual(cell("status"), "ok")
        self.assertEqual(cell("perf_ms"), "1.234000")
        self.assertEqual(cell("compile_time_s"), "0.50")
        self.assertEqual(cell("config"), str(config))
        source_rows = list(
            csv.reader(base_path.with_suffix(".sources.csv").read_text().splitlines())
        )
        self.assertEqual(source_rows[0][-2:], ["status", "source_hash"])
        self.assertEqual(source_rows[1][-2:], ["ok", "source-abc"])
        log_text = log_path.read_text()
        self.assertIn("finalized entry", log_text)

    def test_differential_evolution_immediate_iter_uses_batch_helper(self):
        search = DifferentialEvolutionSearch.__new__(DifferentialEvolutionSearch)
        search.immediate_update = True
        search.population = [object(), object(), object()]

        calls: list[list[int]] = []

        def batch(indices: Sequence[int]) -> list[PopulationMember]:
            calls.append(list(indices))
            members: list[PopulationMember] = []
            for idx in indices:
                members.append(
                    PopulationMember(
                        lambda *args, **kwargs: None,
                        [float(idx)],
                        [],
                        SimpleNamespace(config={"idx": idx}),
                        status="ok",
                    )
                )
            return members

        search._benchmark_mutation_batch = batch  # type: ignore[assignment]
        candidates = list(search.iter_candidates())
        self.assertEqual(calls, [[0], [1], [2]])
        self.assertEqual([idx for idx, _ in candidates], [0, 1, 2])

    def test_differential_evolution_parallel_iter_uses_batch_helper(self):
        search = DifferentialEvolutionSearch.__new__(DifferentialEvolutionSearch)
        search.immediate_update = False
        search.population = [object(), object()]

        def batch(indices: Sequence[int]) -> list[PopulationMember]:
            members: list[PopulationMember] = []
            for idx in indices:
                members.append(
                    PopulationMember(
                        lambda *args, **kwargs: None,
                        [float(idx)],
                        [],
                        SimpleNamespace(config={"idx": idx}),
                        status="ok",
                    )
                )
            return members

        calls: list[list[int]] = []

        def recording_batch(indices: Sequence[int]) -> list[PopulationMember]:
            calls.append(list(indices))
            return batch(indices)

        search._benchmark_mutation_batch = recording_batch  # type: ignore[assignment]
        candidates = list(search.iter_candidates())
        self.assertEqual(calls, [[0, 1]])
        self.assertEqual([idx for idx, _ in candidates], [0, 1])

    def test_benchmarked_members_survive_config_mutation(self):
        # Regression test: _benchmarked_members / _pinned_finalist_members must
        # not be keyed by Config objects. Config is mutable and hashes on its
        # contents, so mutating a recorded config in place (as normalize /
        # neighbor generation does during the search) corrupted the bookkeeping
        # -> _prune_benchmarked_members raised KeyError, and final verification
        # could select a config that was never accuracy-validated.
        search = DifferentialEvolutionSearch.__new__(DifferentialEvolutionSearch)
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}

        def make_member(perf: float, num_warps: int) -> PopulationMember:
            return PopulationMember(
                lambda *a, **k: None,
                [perf],
                [],
                helion.Config(block_sizes=[64], num_warps=num_warps),
                status="ok",
            )

        fast = make_member(1.0, num_warps=4)
        slow = make_member(2.0, num_warps=8)
        search._record_best_member_for_config(
            search._benchmarked_members, fast.config, fast
        )
        search._record_best_member_for_config(
            search._benchmarked_members, slow.config, slow
        )

        # Mutate the original configs in place *after* they were recorded.
        fast.config.config["num_warps"] = 999
        slow.config.config["num_warps"] = 999

        # Pruning to the single fastest config must not raise (the old code did
        # `del dict[config]` on a config whose hash had changed -> KeyError) and
        # must keep the fast member with the config it was actually benchmarked
        # with (snapshot), not the later in-place mutation.
        search._prune_benchmarked_members(top_k=1)
        self.assertEqual(len(search._benchmarked_members), 1)
        kept = next(iter(search._benchmarked_members.values()))
        self.assertEqual(kept.perfs[0], 1.0)
        self.assertEqual(kept.config["num_warps"], 4)

    @pytest.mark.skipif(
        "fork" not in mp.get_all_start_methods(),
        reason="fork start method is unavailable on this platform",
    )
    def test_fork_precompile_avoids_device_reinit(self):
        settings = Settings(
            autotune_precompile="fork",
            autotune_log_level=logging.CRITICAL,
            autotune_compile_timeout=5,
        )
        search = mock_search(settings, ("arg0",))

        parent_pid = os.getpid()
        lazy_calls: list[int] = []
        device_module = torch.get_device_module(DEVICE)

        def fake_lazy_init() -> None:
            lazy_calls.append(os.getpid())

        def fake_make_precompiler(_kernel_obj, _config, _bound_kernel):
            def binder(*_args: object, **_kwargs: object):
                def run() -> bool:
                    return True

                return run

            return binder

        def fake_compiled_fn(
            *fn_args: object, _launcher: Callable[..., object]
        ) -> None:
            device_module._lazy_init()  # pyrefly: ignore[missing-attribute]
            _launcher("fake_kernel", (1,), *fn_args)

        with (
            patch(
                "helion.autotuner.precompile_future.make_precompiler",
                side_effect=fake_make_precompiler,
            ),
            patch.object(device_module, "_lazy_init", side_effect=fake_lazy_init),
        ):
            future = search.benchmark_provider._create_precompile_future(
                "cfg", fake_compiled_fn
            )
            self.assertTrue(future())

        self.assertEqual(set(lazy_calls), {parent_pid})

    @pytest.mark.skipif(
        "fork" not in mp.get_all_start_methods(),
        reason="fork start method is unavailable on this platform",
    )
    def test_fork_precompile_expected_errors_skip_config(self):
        from torch._inductor.runtime.triton_compat import OutOfResources

        expected_errors = [
            torch.cuda.OutOfMemoryError("CUDA out of memory"),
            OutOfResources(128, 64, "shared memory"),
            RuntimeError("out of resource: shared memory"),
            RuntimeError("too many resources requested for launch"),
            RuntimeError("CUDA error: out of memory"),
            RuntimeError("[CUDA]: out of memory"),
            RuntimeError("failed to translate module to LLVM IR"),
        ]
        for err in expected_errors:
            with self.subTest(error=type(err).__name__, msg=str(err)):
                settings = Settings(
                    autotune_precompile="fork",
                    autotune_ignore_errors=False,
                    autotune_log_level=logging.CRITICAL,
                )
                search = mock_search(settings, ("arg0",))

                def fake_compiled_fn(
                    *fn_args: object, _launcher: Callable[..., object]
                ) -> None:
                    _launcher("fake_kernel", (1,), *fn_args)

                with patch(
                    "helion.autotuner.precompile_future._prepare_precompiler_for_fork",
                    side_effect=err,
                ):
                    future = search.benchmark_provider._create_precompile_future(
                        "cfg", fake_compiled_fn
                    )

                self.assertFalse(future.ok)

    @pytest.mark.skipif(
        "fork" not in mp.get_all_start_methods(),
        reason="fork start method is unavailable on this platform",
    )
    def test_fork_precompile_illegal_memory_access_raises(self):
        settings = Settings(
            autotune_precompile="fork",
            autotune_ignore_errors=True,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings, ("arg0",))

        def fake_compiled_fn(
            *fn_args: object, _launcher: Callable[..., object]
        ) -> None:
            _launcher("fake_kernel", (1,), *fn_args)

        with (
            patch(
                "helion.autotuner.precompile_future._prepare_precompiler_for_fork",
                side_effect=RuntimeError("an illegal memory access was encountered"),
            ),
            pytest.raises(RuntimeError, match="illegal memory access"),
        ):
            search.benchmark_provider._create_precompile_future("cfg", fake_compiled_fn)

    @pytest.mark.skipif(
        "fork" not in mp.get_all_start_methods(),
        reason="fork start method is unavailable on this platform",
    )
    def test_fork_precompile_unexpected_error_skipped_with_ignore_errors(self):
        settings = Settings(
            autotune_precompile="fork",
            autotune_ignore_errors=True,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings, ("arg0",))

        def fake_compiled_fn(
            *fn_args: object, _launcher: Callable[..., object]
        ) -> None:
            _launcher("fake_kernel", (1,), *fn_args)

        with patch(
            "helion.autotuner.precompile_future._prepare_precompiler_for_fork",
            side_effect=RuntimeError("something unexpected"),
        ):
            future = search.benchmark_provider._create_precompile_future(
                "cfg", fake_compiled_fn
            )

        self.assertFalse(future.ok)

    def _run_autotuner_and_check_logging(
        self, search_factory: Callable[[object, tuple[object, ...]], BaseSearch]
    ) -> None:
        """Helper to verify started/completion logging for any autotuner."""
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        base_path = Path(tmpdir.name) / "autotune_run"

        with patch.dict(
            os.environ,
            {
                "HELION_AUTOTUNE_LOG": str(base_path),
                "HELION_AUTOTUNE_LOG_LEVEL": "0",
            },
        ):
            # started/completed entries are recorded in the parent's benchmark
            # loop either way; skip the benchmark worker subprocess (several
            # seconds of interpreter+CUDA startup per search).
            @helion.kernel(autotune_benchmark_subprocess=False)
            def add(a, b):
                out = torch.empty_like(a)
                for tile in hl.tile(out.size()):
                    out[tile] = a[tile] + b[tile]
                return out

            args = (
                torch.randn([64], device=DEVICE),
                torch.randn([64], device=DEVICE),
            )
            bound_kernel = add.bind(args)
            random.seed(123)
            search = search_factory(bound_kernel, args)
            search.autotune()

        csv_path = base_path.with_suffix(".csv")
        self.assertTrue(csv_path.exists())
        rows = list(csv.reader(csv_path.read_text().splitlines()))
        started, unfinished, untimed = self._pair_started_rows(rows)
        self.assertGreater(started, 0, "Should log started entries")
        self.assertEqual(unfinished, [], "Each started should have completion")
        # (a config that was measured was started first)
        self.assertNotIn("ok", untimed)

    @staticmethod
    def _pair_started_rows(
        rows: Sequence[Sequence[str]],
    ) -> tuple[int, list[str], list[str]]:
        """Pair the ``started`` rows of an autotune CSV log (``rows``, its
        header first) with the rows that complete them.

        A benchmark attempt writes a ``started`` row and then the row of its
        outcome (``ok``, ``error``, ``timeout`` or ``accuracy_error``), under
        the same config id and in the same generation.  A config that is
        settled without an attempt has a row alone, for example one whose
        compile failed or ran out of time (``error``, ``timeout``) or whose
        generated source repeats a settled one (``deduplicated``,
        ``source_rejected``).  So the two kinds of row are not counted
        against each other: a ``started`` row is completed by the next row
        of its config and generation that holds the outcome of an attempt,
        and a row that completes none stands alone.

        Returns the number of ``started`` rows, the config ids of those that
        no later row completes, and the statuses of the rows that stand
        alone.
        """
        status_idx = rows[0].index("status")  # look up by name; column order may change
        config_idx = rows[0].index("config_id")
        generation_idx = rows[0].index("generation")
        outcomes = {"ok", "error", "timeout", "accuracy_error"}
        open_starts: dict[tuple[str, str], int] = {}
        started = 0
        untimed: list[str] = []
        for row in rows[1:]:  # skip header
            attempt, status = (row[generation_idx], row[config_idx]), row[status_idx]
            if status == "started":
                started += 1
                open_starts[attempt] = open_starts.get(attempt, 0) + 1
            elif status in outcomes and open_starts.get(attempt):
                open_starts[attempt] -= 1
            else:
                untimed.append(status)
        unfinished = [
            config_id
            for (_, config_id), count in open_starts.items()
            for _ in range(count)
        ]
        return started, unfinished, untimed

    @pytest.mark.cpu_only
    def test_started_rows_pair_with_the_rows_of_their_own_config(self):
        """The pairing that the logging test below checks its CSV with, on
        rows written by hand (the columns of the log, in its order)."""
        header = (
            "run_id",
            "timestamp_s",
            "config_id",
            "generation",
            "status",
            "perf_ms",
            "compile_time_s",
            "config",
        )

        def row(config_id: str, status: str, generation: str = "1") -> tuple[str, ...]:
            return ("run", "0.00", config_id, generation, status, "", "", "{}")

        def pair(*events: tuple[str, ...]) -> tuple[int, list[str], list[str]]:
            """The pairing of the rows ``(config id, status[, generation])``,
            in generation 1 unless they name another."""
            return self._pair_started_rows([header, *itertools.starmap(row, events)])

        # A config whose precompile failed is settled without an attempt: its
        # row completes no start, and leaves the start of another config open
        # until that config's own row.
        self.assertEqual(
            pair(("a", "error"), ("b", "started"), ("b", "ok")), (1, [], ["error"])
        )
        self.assertEqual(
            pair(("a", "started"), ("b", "timeout"), ("a", "error")),
            (1, [], ["timeout"]),
        )
        # A start is completed by a row of its own config, once.
        self.assertEqual(pair(("a", "started"), ("b", "ok")), (1, ["a"], ["ok"]))
        self.assertEqual(
            pair(("a", "started"), ("a", "ok"), ("a", "started")), (2, ["a"], [])
        )
        self.assertEqual(
            pair(
                ("a", "started"),
                ("a", "timeout"),
                ("a", "started"),
                ("a", "ok"),
                ("a", "deduplicated"),
            ),
            (2, [], ["deduplicated"]),
        )
        # Only the outcome of an attempt completes a start: the row of a
        # config that was settled without one (here a repeated source) leaves
        # it open, so a log that lost the outcome of an attempt does not pass.
        self.assertEqual(
            pair(("a", "started"), ("a", "deduplicated")),
            (1, ["a"], ["deduplicated"]),
        )
        # An attempt ends in the generation it started in: a row of the
        # config in another generation completes no start of this one.
        self.assertEqual(
            pair(("a", "started", "1"), ("a", "error", "2")), (1, ["a"], ["error"])
        )
        self.assertEqual(
            pair(("a", "started", "1"), ("a", "started", "2"), ("a", "ok", "2")),
            (2, ["a"], []),
        )

    # Four real searches (finite, random, pattern, differential evolution).
    @pytest.mark.slow
    @skipIfRefEager("Autotuning not supported in ref eager mode")
    def test_autotune_log_started_completed(self):
        """Test started/completion logging with all autotuning algorithms."""
        configs = [
            helion.Config(block_sizes=[32], num_warps=4),
            helion.Config(block_sizes=[64], num_warps=8),
        ]
        search_factories = [
            (
                "FiniteSearch",
                lambda kernel, args: FiniteSearch(kernel, args, configs=configs),
            ),
            ("RandomSearch", lambda kernel, args: RandomSearch(kernel, args, count=2)),
            (
                "PatternSearch",
                lambda kernel, args: PatternSearch(
                    kernel,
                    args,
                    initial_population=2,
                    max_generations=1,
                    copies=1,
                    num_neighbors_cap=2,
                ),
            ),
            (
                "DifferentialEvolutionSearch",
                lambda kernel, args: DifferentialEvolutionSearch(
                    kernel, args, population_size=2, max_generations=1
                ),
            ),
        ]
        for name, factory in search_factories:
            with self.subTest(algorithm=name):
                self._run_autotuner_and_check_logging(factory)

    @skipIfRefEager("Autotuning not supported in ref eager mode")
    def test_autotune_skips_restricted_search(self):
        """A run restricted to user-pinned configs (``configs=[...]`` without
        ``force_autotune``) is a biased slice excluded from the dataset: even
        with the dataset flag on, no ``.meta.jsonl`` is written. The debug
        ``.csv`` is still written, since it is gated only by the log path
        (PRD FR8/FR9)."""
        configs = [
            helion.Config(block_sizes=[32], num_warps=4),
            helion.Config(block_sizes=[64], num_warps=8),
        ]
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        base_path = Path(tmpdir.name) / "autotune_run"

        with patch.dict(
            os.environ,
            {
                "HELION_AUTOTUNE_LOG": str(base_path),
                "HELION_AUTOTUNE_LOG_DETAILS": "1",
                "HELION_AUTOTUNE_LOG_LEVEL": "0",
            },
        ):
            # The CSV/sidecar gating under test is parent-side logging; skip
            # the benchmark worker subprocess (seconds of startup overhead).
            @helion.kernel(configs=configs, autotune_benchmark_subprocess=False)
            def add(a, b):
                out = torch.empty_like(a)
                for tile in hl.tile(out.size()):
                    out[tile] = a[tile] + b[tile]
                return out

            args = (
                torch.randn([64], device=DEVICE),
                torch.randn([64], device=DEVICE),
            )
            bound_kernel = add.bind(args)
            random.seed(123)
            search = FiniteSearch(bound_kernel, args, configs=configs)
            search.autotune()

        # Restricted search -> debug CSV written, but no dataset sidecar.
        self.assertTrue(base_path.with_suffix(".csv").exists())
        self.assertFalse(base_path.with_suffix(".meta.jsonl").exists())


@onlyBackends(["triton"])
@skipIfRefEager("Autotuning not supported in ref eager mode")
class TestBaselinePrecompileCache(TestCase):
    """The accuracy baseline's precompile holds the backend compile to
    ``autotune_compile_timeout`` only if the attempt's run then loads its
    binary from Triton's cache: a run that compiled again would run ptxas in
    this process, where no deadline reaches it."""

    def _baseline_compiles(self, precompile: str, n: int) -> tuple[list[int], int]:
        """Compute the accuracy baseline of an add kernel over ``n`` elements
        with ``precompile`` against an empty Triton cache; the pids that ran
        Triton's make_cubin (this process, and a fork child, which inherits
        the recording) and the cubins in the cache.  Each test passes its own
        ``n``: the generated code holds the static sizes, so no test loads a
        module another one compiled (PyCodeCache keeps the modules it loaded
        by source, with the kernels Triton compiled for them)."""
        # Only importable with Triton's NVIDIA backend.
        from triton.backends.nvidia.compiler import CUDABackend

        @helion.kernel(
            static_shapes=True,
            autotune_log_level=0,
            autotune_benchmark_subprocess=False,
            autotune_precompile=precompile,
        )
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        # A lone contiguous view 4 bytes into its allocation: the baseline
        # runs on a clone of it, aligned (Triton specializes on a pointer's
        # alignment), and the precompile has to compile that specialization.
        args = (
            torch.randn([n + 1], device=DEVICE)[1:],
            torch.randn([n], device=DEVICE),
        )
        make_cubin = CUDABackend.make_cubin
        calls = itertools.count()
        with (
            tempfile.TemporaryDirectory() as cache,
            tempfile.TemporaryDirectory() as compilers,
        ):

            def recorded_make_cubin(
                backend: object, *args: object, **kwargs: object
            ) -> object:
                Path(compilers, f"{os.getpid()}-{next(calls)}").touch()
                return make_cubin(backend, *args, **kwargs)

            # _prepare() computes the baseline; it compiles no candidate.
            search = FiniteSearch(
                add.bind(args),
                args,
                configs=[
                    helion.Config(block_sizes=[16], num_warps=4),
                    helion.Config(block_sizes=[32], num_warps=4),
                ],
            )
            with (
                patch.dict(os.environ, {"TRITON_CACHE_DIR": cache}),
                patch.object(CUDABackend, "make_cubin", recorded_make_cubin),
            ):
                search._prepare()
            try:
                torch.testing.assert_close(
                    search.benchmark_provider._baseline_output, args[0] + args[1]
                )
            finally:
                search.benchmark_provider.cleanup()
            pids = [int(name.split("-")[0]) for name in os.listdir(compilers)]
            return pids, len(list(Path(cache).rglob("*.cubin")))

    @skipIfNotCUDA()
    def test_a_forked_baseline_precompile_compiles_for_the_run(self) -> None:
        pids, cubins = self._baseline_compiles("fork", 1024)
        # The child compiled each baseline config; this process loaded it.
        self.assertTrue(pids)
        self.assertNotIn(os.getpid(), pids)
        self.assertGreater(cubins, 0)

    @skipIfNotCUDA()
    def test_a_forked_baseline_precompile_keys_on_a_stages_hook(self) -> None:
        # A stages-inspection hook (hl.prefetch_code installs one) adds its
        # pipeline to the kernel's specialization in JITFunction.run(); the
        # precompile has to compile that same specialization.
        from triton import knobs

        def hook(*args: object) -> tuple[str, str] | None:
            return None if args else ("stages-hook", "stages-hook")

        with patch.object(knobs.runtime, "add_stages_inspection_hook", hook):
            pids, cubins = self._baseline_compiles("fork", 1536)
        self.assertTrue(pids)
        self.assertNotIn(os.getpid(), pids)
        self.assertGreater(cubins, 0)

    @skipIfNotCUDA()
    @pytest.mark.slow
    def test_a_spawned_baseline_precompile_compiles_for_the_run(self) -> None:
        # A spawned child loads the arguments from a file, which holds them as
        # the run clones them: on the candidates' file, with the view's
        # offset, the child would compile another specialization and this
        # process the run's again.  The child records no make_cubin.
        pids, cubins = self._baseline_compiles("spawn", 2048)
        self.assertEqual(pids, [])
        self.assertGreater(cubins, 0)


class TestFp8UlpAccuracy(unittest.TestCase):
    """``accuracy.assert_close`` on fp8 leaves (CPU; no kernel involved)."""

    DTYPE = torch.float8_e4m3fn

    def _baseline(self, n: int = 4096) -> torch.Tensor:
        generator = torch.Generator().manual_seed(0)
        return (torch.randn(n, generator=generator) * 0.3).to(self.DTYPE)

    def _ulp(self, values: torch.Tensor) -> torch.Tensor:
        from helion.autotuner.accuracy import _ulp

        return _ulp(values.abs(), self.DTYPE)

    def _check(self, actual: torch.Tensor, expected: torch.Tensor, mode: str) -> None:
        from helion.autotuner.accuracy import assert_close

        assert_close(
            actual,
            expected,
            atol=1e-2,
            rtol=1e-2,
            scale_atol_by_expected_rms=True,
            fp8_accuracy=mode,
        )

    def test_effective_mode_explicit_zero_tolerances_are_bitwise(self) -> None:
        from helion.autotuner.accuracy import effective_fp8_accuracy

        self.assertEqual(effective_fp8_accuracy(helion.Settings()), "ulp")
        self.assertEqual(
            effective_fp8_accuracy(
                helion.Settings(autotune_baseline_atol=0, autotune_baseline_rtol=0)
            ),
            "bitwise",
        )
        # One explicit zero still carries the other default tolerance.
        self.assertEqual(
            effective_fp8_accuracy(helion.Settings(autotune_baseline_atol=0.0)), "ulp"
        )
        self.assertEqual(
            effective_fp8_accuracy(
                helion.Settings(autotune_baseline_atol=1e-3, autotune_baseline_rtol=0)
            ),
            "ulp",
        )
        self.assertEqual(
            effective_fp8_accuracy(helion.Settings(autotune_fp8_accuracy="bitwise")),
            "bitwise",
        )

    def test_ulp_spacing(self) -> None:
        values = torch.tensor([0.0, 0.001, 0.015625, 0.03, 1.0, 1.9, 2.0, 448.0])
        # Subnormal step 2**-9 below the smallest normal, then eps * 2**e.
        expected = torch.tensor([2**-9, 2**-9, 2**-9, 2**-9, 0.125, 0.125, 0.25, 32.0])
        torch.testing.assert_close(self._ulp(values), expected)

    def test_balanced_one_ulp_flips_pass_ulp_but_not_bitwise(self) -> None:
        expected = self._baseline()
        values = expected.float()
        generator = torch.Generator().manual_seed(1)
        flip = torch.rand(values.shape, generator=generator) < 0.25
        direction = torch.where(
            torch.rand(values.shape, generator=generator) < 0.5, 1.0, -1.0
        )
        actual = torch.where(flip, values + direction * self._ulp(values), values).to(
            self.DTYPE
        )
        self.assertGreater(
            (actual.view(torch.uint8) != expected.view(torch.uint8)).float().mean(),
            0.15,
        )
        self._check(actual, expected, "ulp")
        with self.assertRaisesRegex(AssertionError, "Tensor-likes are not"):
            self._check(actual, expected, "bitwise")

    def test_two_ulp_differences_fail(self) -> None:
        expected = self._baseline()
        values = expected.float()
        large = values.abs() > 0.5
        actual = torch.where(
            large, values + 2 * torch.sign(values) * self._ulp(values), values
        ).to(self.DTYPE)
        with self.assertRaisesRegex(AssertionError, "more than one ulp"):
            self._check(actual, expected, "ulp")

    def test_small_elements_use_the_rms_scaled_floor(self) -> None:
        # Near-zero elements of a reduction legitimately move by several tiny
        # ulps: the absolute floor (atol * max(1, rms)) covers them.
        expected = self._baseline()
        values = expected.float()
        tiny = values.abs() < 0.004
        actual = torch.where(tiny, values + 3 * self._ulp(values), values).to(
            self.DTYPE
        )
        self.assertTrue(bool(tiny.any()))
        self._check(actual, expected, "ulp")

    def test_one_directional_flips_fail(self) -> None:
        expected = self._baseline()
        values = expected.float()
        generator = torch.Generator().manual_seed(2)
        flip = torch.rand(values.shape, generator=generator) < 0.5
        actual = torch.where(flip, values + self._ulp(values), values).to(self.DTYPE)
        with self.assertRaisesRegex(AssertionError, "one-directional"):
            self._check(actual, expected, "ulp")

    def test_nan_must_match_nan(self) -> None:
        expected = torch.tensor([float("nan"), 1.0, -2.0]).to(self.DTYPE)
        self._check(expected.clone(), expected, "ulp")
        with self.assertRaisesRegex(AssertionError, "NaN or infinite elements"):
            self._check(torch.tensor([1.0, 1.0, -2.0]).to(self.DTYPE), expected, "ulp")

    def test_an_infinity_must_match_the_same_infinity(self) -> None:
        # Against an infinite baseline element rtol * |inf| is infinite: no
        # finite value, nor the opposite infinity, may pass there.  The
        # alternating signs keep the directional check balanced.
        signs = torch.tensor([1.0, -1.0]).repeat(2048)
        expected = (signs * math.inf).to(torch.float8_e5m2)
        self._check(expected.clone(), expected, "ulp")
        for actual in (torch.zeros(4096), -signs * math.inf):
            with self.assertRaisesRegex(AssertionError, "NaN or infinite elements"):
                self._check(actual.to(torch.float8_e5m2), expected, "ulp")

    def test_the_report_tells_non_finite_mismatches_and_the_worst_values(
        self,
    ) -> None:
        expected = torch.tensor([1.0, 2.0, 4.0, 8.0]).to(torch.float8_e5m2)
        nan = torch.tensor([float("nan"), 2.0, 4.0, 8.0]).to(torch.float8_e5m2)
        with self.assertRaisesRegex(
            AssertionError, "differ in NaN or infinite elements, which must match"
        ) as caught:
            self._check(nan, expected, "ulp")
        report = str(caught.exception)
        self.assertNotIn("more than one ulp", report)
        self.assertIn("(25.0%), 1 of them NaN or infinite", report)
        self.assertIn(
            "difference: nan at index (0,) (actual nan, expected 1.0)", report
        )
        # A finite element off by more than one ulp beside an infinity: both
        # reasons, the infinite one reported as the worst.
        both = torch.tensor([math.inf, 2.0, 16.0, 8.0]).to(torch.float8_e5m2)
        with self.assertRaisesRegex(
            AssertionError,
            r"plus the tolerance \(atol=.*\) and in NaN or infinite elements",
        ) as caught:
            self._check(both, expected, "ulp")
        self.assertIn("(actual inf, expected 1.0)", str(caught.exception))

    def test_e8m0_nan_is_not_one_ulp_from_the_largest_value(self) -> None:
        # float8_e8m0fnu: byte 254 is 2**127 and byte 255 is NaN.
        def e8m0(byte: int) -> torch.Tensor:
            return torch.tensor([byte, 127], dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            )

        largest, nan = e8m0(254), e8m0(255)
        self._check(e8m0(253), largest, "ulp")
        for actual, expected in ((nan, largest), (largest, nan)):
            with self.assertRaisesRegex(AssertionError, "NaN or infinite elements"):
                self._check(actual, expected, "ulp")
        self._check(e8m0(255), nan, "ulp")

    def test_e8m0_one_exponent_step(self) -> None:
        from helion.autotuner.accuracy import assert_close

        expected = torch.tensor([1.0, 2.0, 0.5, 8.0]).to(torch.float8_e8m0fnu)
        self._check(
            torch.tensor([2.0, 2.0, 0.25, 8.0]).to(torch.float8_e8m0fnu),
            expected,
            "ulp",
        )
        with self.assertRaisesRegex(AssertionError, "more than one ulp"):
            self._check(
                torch.tensor([4.0, 2.0, 0.5, 8.0]).to(torch.float8_e8m0fnu),
                expected,
                "ulp",
            )
        # An atol as large as the difference does not widen the step, and
        # the report names no tolerance.
        with self.assertRaisesRegex(
            AssertionError, "one exponent step: no tolerance applies"
        ) as caught:
            assert_close(
                torch.tensor([4.0, 2.0, 0.5, 8.0]).to(torch.float8_e8m0fnu),
                expected,
                atol=4.0,
                rtol=0.0,
                fp8_accuracy="ulp",
            )
        self.assertNotIn("atol", str(caught.exception))

    def test_mixed_leaves_and_mode_validation(self) -> None:
        from helion.autotuner.accuracy import assert_close

        expected = (self._baseline(), torch.arange(4.0))
        actual = (expected[0].clone(), torch.arange(4.0) + 1e-3)
        assert_close(actual, expected, atol=1e-2, rtol=1e-2, fp8_accuracy="ulp")
        with self.assertRaises(ValueError):
            assert_close(actual, expected, atol=1e-2, rtol=1e-2, fp8_accuracy="exact")
        with self.assertRaises(ValueError):
            helion.Settings(autotune_fp8_accuracy="exact")


@pytest.mark.cpu_only
class TestAccuracyCheck(unittest.TestCase):
    """``AccuracyCheck`` on CPU tensors (no kernel involved)."""

    def test_peak_scale_is_relative_to_each_tensors_peak(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.0, atol_scale="peak")
        small = torch.tensor([0.0, 0.01, 1.0])
        large = torch.tensor([0.0, 0.01, 100.0])
        # 0.019 * peak on the near-zero element passes; 0.021 * peak fails.
        check((small + torch.tensor([0.019, 0.0, 0.0]), large), (small, large))
        with self.assertRaises(AssertionError):
            check((small, large + torch.tensor([2.1, 0.0, 0.0])), (small, large))

    def test_peak_scale_ignores_non_finite_baseline_elements(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.0, atol_scale="peak")
        lse = torch.tensor([float("-inf"), 1.0, 2.0])
        check(lse.clone(), lse)
        # A -inf row must stay -inf ...
        with self.assertRaises(AssertionError):
            check(torch.tensor([0.0, 1.0, 2.0]), lse)
        # ... and does not make the finite elements' tolerance infinite.
        with self.assertRaises(AssertionError):
            check(torch.tensor([float("-inf"), 1.5, 2.0]), lse)

    def test_peak_scale_of_all_zero_tensor_is_exact(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.0, atol_scale="peak")
        zeros = torch.zeros(4)
        check(zeros.clone(), zeros)
        with self.assertRaises(AssertionError):
            check(torch.tensor([0.0, 1e-6, 0.0, 0.0]), zeros)

    def test_peak_is_memoized_until_the_baseline_changes(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.0, atol_scale="peak")
        expected = torch.tensor([1.0, 2.0])
        check(expected.clone(), expected)
        self.assertEqual(expected._helion_accuracy_peak[1], 2.0)
        expected.mul_(10)
        with self.assertRaises(AssertionError):
            check(torch.tensor([1.0, 2.0]), expected)
        self.assertEqual(expected._helion_accuracy_peak[1], 20.0)

    def test_peak_spans_chunks(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.0, atol_scale="peak")
        expected = torch.zeros(3 * 2**22 + 5)
        expected[-1] = 100.0
        actual = expected.clone()
        actual[0] = 1.9
        check(actual, expected)
        actual[0] = 2.1
        with self.assertRaises(AssertionError):
            check(actual, expected)

    def test_rms_scale_is_atol_times_rms_floored_at_one(self) -> None:
        # rms 70.7: the near-zero element gets atol 0.707.
        check = AccuracyCheck(atol=1e-2, rtol=1e-2, atol_scale="rms")
        expected = torch.tensor([100.0, -100.0, 0.0, 0.0])
        check(expected + torch.tensor([0.0, 0.0, 0.7, 0.0]), expected)
        with self.assertRaises(AssertionError):
            check(expected + torch.tensor([0.0, 0.0, 0.72, 0.0]), expected)
        # Unscaled, it gets atol only; an rms below 1 never tightens it.
        with self.assertRaises(AssertionError):
            AccuracyCheck(atol=1e-2, rtol=1e-2)(
                expected + torch.tensor([0.0, 0.0, 0.5, 0.0]), expected
            )
        small = torch.tensor([0.1, 0.0])
        check(small + torch.tensor([0.0, 0.0099]), small)

    def test_rms_scale_when_a_finite_square_overflows(self) -> None:
        # The finite RMS is 1e200 / sqrt(2), even with masked positions.
        check = AccuracyCheck(atol=0.01, rtol=0.0, atol_scale="rms")
        expected = torch.tensor([0.0, -1e200, math.inf, math.nan], dtype=torch.float64)
        actual = expected.clone()
        actual[0] = 7e197
        check(actual, expected)
        actual[0] = 7.1e197
        with self.assertRaises(AssertionError):
            check(actual, expected)
        actual[0] = 0.0
        actual[2] = 0.0
        with self.assertRaises(AssertionError):
            check(actual, expected)

    def test_rms_when_only_the_sum_overflows(self) -> None:
        # Each square fits. The sum can overflow within or across chunks.
        values = torch.tensor([1e154, -1e154], dtype=torch.float64)
        for chunk_size in (1, 2):
            self.assertEqual(_compute_rms(values, chunk_size), 1e154)

    def test_rms_at_float64_limits(self) -> None:
        peak = torch.finfo(torch.float64).max
        values = torch.tensor(
            [peak, -peak, math.inf, -math.inf, math.nan], dtype=torch.float64
        )
        self.assertEqual(_compute_rms(values, 2), peak)
        self.assertEqual(_compute_rms(values[2:], 2), 0.0)
        self.assertEqual(_compute_rms(torch.zeros_like(values), 2), 0.0)

    def test_fp8_dtypes_must_match(self) -> None:
        # e5m2 0.5 and e4m3fn 1.0 share the byte 0x38.
        expected = torch.tensor([1.0]).to(torch.float8_e4m3fn)
        for actual in (
            torch.tensor([0.5]).to(torch.float8_e5m2),
            expected.view(torch.uint8),
        ):
            for fp8_accuracy in ("bitwise", "ulp"):
                with self.assertRaises(AssertionError):
                    AccuracyCheck(atol=0.0, rtol=0.0, fp8_accuracy=fp8_accuracy)(
                        actual, expected
                    )

    def test_e8m0_nan_is_not_one_byte_from_the_largest_value(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.0)
        largest = torch.tensor([0xFE], dtype=torch.uint8).view(torch.float8_e8m0fnu)
        nan = torch.tensor([0xFF], dtype=torch.uint8).view(torch.float8_e8m0fnu)
        check(nan.clone(), nan)
        with self.assertRaises(AssertionError):
            check(nan, largest)
        with self.assertRaises(AssertionError):
            check(largest, nan)

    def test_integer_and_fp4_leaves_compare_exactly(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.0, atol_scale="peak")
        index = torch.tensor([3, 1, 2])
        check(index.clone(), index)
        with self.assertRaises(AssertionError):
            check(torch.tensor([3, 1, 1]), index)
        packed = torch.tensor([0x12, 0x34], dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        check(packed.clone(), packed)
        with self.assertRaises(AssertionError):
            check(
                torch.tensor([0x12, 0x35], dtype=torch.uint8).view(
                    torch.float4_e2m1fn_x2
                ),
                packed,
            )

    def test_low_precision_tensors(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.0, atol_scale="peak")
        expected = torch.tensor([1.0, 2.0, 4.0], dtype=torch.bfloat16)
        check(expected + torch.tensor([0.0, 0.0, 0.0625]).bfloat16(), expected)

    def test_non_tensor_leaves_and_structure(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.0, atol_scale="peak")
        t = torch.ones(2)
        check((t, 3, "group"), (t.clone(), 3, "group"))
        with self.assertRaises(AssertionError):
            check((t, "other"), (t, "group"))
        with self.assertRaises(AssertionError):
            check((t,), (t, t))
        with self.assertRaises(AssertionError):
            check((3,), (t,))
        with self.assertRaises(AssertionError):
            check((3,), ("group",))
        with self.assertRaises(AssertionError):
            check((3,), (len,))

    def test_invalid_fields(self) -> None:
        for bad in (-0.1, math.inf, math.nan, True, "0.1"):
            with self.assertRaises(ValueError):
                AccuracyCheck(atol=bad, rtol=0.0)
            with self.assertRaises(ValueError):
                AccuracyCheck(atol=0.0, rtol=bad)
        with self.assertRaises(ValueError):
            AccuracyCheck(atol=0.0, rtol=0.0, atol_scale="max")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AccuracyCheck(atol=0.0, rtol=0.0, fp8_accuracy="exact")  # type: ignore[arg-type]

    def test_peak_scale_of_inference_tensors(self) -> None:
        # Inference tensors have no version counter to key the memo by.
        check = AccuracyCheck(atol=0.02, rtol=0.0, atol_scale="peak")
        rms_check = AccuracyCheck(atol=1e-2, rtol=1e-2, atol_scale="rms")
        with torch.inference_mode():
            expected = torch.tensor([1.0, 2.0])
            actual = expected + 0.01
        check(actual, expected)
        rms_check(actual, expected)
        with self.assertRaises(AssertionError):
            check(expected + 0.1, expected)

    def test_fp8_infinite_baseline_must_match(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.01, atol_scale="peak")
        expected = torch.tensor([float("inf"), 1.0]).to(torch.float8_e5m2)
        check(expected.clone(), expected)
        for wrong in (1.0, float("-inf")):
            with self.assertRaises(AssertionError):
                check(torch.tensor([wrong, 1.0]).to(torch.float8_e5m2), expected)

    def test_zero_tolerances_compare_fp8_bitwise(self) -> None:
        expected = torch.tensor([1.0, 2.0]).to(torch.float8_e4m3fn)
        one_ulp = (
            expected.view(torch.uint8) + torch.tensor([0, 1], dtype=torch.uint8)
        ).view(torch.float8_e4m3fn)
        AccuracyCheck(atol=0.0, rtol=1e-6)(one_ulp, expected)
        with self.assertRaises(AssertionError):
            AccuracyCheck(atol=0.0, rtol=0.0)(one_ulp, expected)

    def test_settings_to_dict_keeps_the_check(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.0, atol_scale="peak")
        settings = Settings(autotune_baseline_accuracy_check_fn=check)
        self.assertIs(settings.to_dict()["autotune_baseline_accuracy_check_fn"], check)

    def test_other_kernels_key_enabled_accuracy_check_with_clone_version(self) -> None:
        def key(check: object = None, *, enabled: bool = True) -> str:
            settings = Settings(
                autotune_baseline_accuracy_check_fn=check,  # type: ignore[arg-type]
                autotune_accuracy_check=enabled,
            )
            return _search_policy_hash(
                SimpleNamespace(  # type: ignore[arg-type]
                    settings=settings,
                    _benchmark_provider_cls=LocalBenchmarkProvider,
                    _benchmark_prelude=None,
                ),
                cute_flash_search_enabled=False,
            )

        def peak(atol: float = 0.02) -> AccuracyCheck:
            return AccuracyCheck(atol=atol, rtol=0.0, atol_scale="peak")

        class Subclass(AccuracyCheck):
            pass

        self.assertNotEqual(key(), "")
        self.assertNotEqual(key(peak()), key())
        self.assertEqual(key(peak()), key(peak()))
        self.assertNotEqual(key(peak()), key(peak(0.05)))
        # Disabled checks share only an unchecked key. Arbitrary callbacks must not
        # reuse a winner that passed only the default roundoff check.
        self.assertEqual(key(peak(), enabled=False), key(enabled=False))
        self.assertNotEqual(key(enabled=False), key())
        self.assertNotEqual(key(lambda actual, expected: None), key())
        self.assertNotEqual(key(Subclass(atol=0.02, rtol=0.0)), key())

    def test_bitwise_fp8_byte_tolerance_never_reaches_inf_or_nan(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.02, fp8_accuracy="bitwise")
        e5m2 = torch.tensor([float("inf"), 1.0]).to(torch.float8_e5m2)
        check(e5m2.clone(), e5m2)
        # 57344 (0x7B) is one byte below inf (0x7C).
        with self.assertRaises(AssertionError):
            check(torch.tensor([57344.0, 1.0]).to(torch.float8_e5m2), e5m2)
        nan = torch.tensor([0xFF], dtype=torch.uint8).view(torch.float8_e8m0fnu)
        largest = torch.tensor([0xFE], dtype=torch.uint8).view(torch.float8_e8m0fnu)
        with self.assertRaises(AssertionError):
            check(largest, nan)
        # Finite elements still get the byte tolerance.
        one_byte_up = torch.tensor([0, 1], dtype=torch.uint8)
        check((e5m2.view(torch.uint8) + one_byte_up).view(torch.float8_e5m2), e5m2)

    def test_leaves_torch_testing_cannot_compare_must_be_equal(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.02)
        t = torch.ones(2)
        check((t, torch.float32, None), (t.clone(), torch.float32, None))
        with self.assertRaises(AssertionError):
            check((t, torch.float32), (t, torch.bfloat16))
        with self.assertRaises(AssertionError):
            check((t, None), (t, 3))
        check((t, 1.0), (t, 1.001))

    def test_wrong_shape_fp8_is_a_mismatch(self) -> None:
        # The non-finite byte check must not index tensors of different shapes.
        expected = torch.tensor([1.0, 2.0, 4.0]).to(torch.float8_e4m3fn)
        for fp8_accuracy in ("bitwise", "ulp"):
            check = AccuracyCheck(atol=0.01, rtol=0.01, fp8_accuracy=fp8_accuracy)
            for length in (1, 2):
                with self.assertRaises(AssertionError):
                    check(expected[:length].clone(), expected)

    def test_numpy_scalars_compare_with_tolerance(self) -> None:
        check = AccuracyCheck(atol=0.02, rtol=0.02)
        t = torch.ones(2)
        check((t, np.float32(1.0)), (t, np.float32(1.001)))
        check((t, np.int64(3)), (t, np.int64(3)))
        with self.assertRaises(AssertionError):
            check((t, np.float32(1.0)), (t, np.float32(2.0)))

    def test_zero_tolerances_key_the_fp8_mode_they_run(self) -> None:
        self.assertEqual(
            AccuracyCheck(atol=0.0, rtol=0.0, fp8_accuracy="ulp").cache_policy(),
            AccuracyCheck(atol=0.0, rtol=0.0, fp8_accuracy="bitwise").cache_policy(),
        )

    def test_cache_policy_names_every_field(self) -> None:
        base = AccuracyCheck(atol=0.02, rtol=0.0, atol_scale="peak")
        self.assertEqual(
            base.cache_policy(),
            {
                "check": "accuracy_check",
                "version": 5,
                "atol": 0.02,
                "rtol": 0.0,
                "atol_scale": "peak",
                "fp8_accuracy": "ulp",
            },
        )
        variants = [
            dataclasses.replace(base, atol=0.01),
            dataclasses.replace(base, rtol=0.01),
            dataclasses.replace(base, atol_scale="rms"),
            dataclasses.replace(base, atol_scale=None),
            dataclasses.replace(base, fp8_accuracy="bitwise"),
        ]
        policies = [base.cache_policy()] + [v.cache_policy() for v in variants]
        self.assertEqual(len({json.dumps(p, sort_keys=True) for p in policies}), 6)


@pytest.mark.cpu_only
@skipIfRefEager("Autotuning not supported in ref eager mode")
class TestShapeMatchedBaseline(TestCase):
    """Shape-matched accuracy baselines for kernels returning tensors sized by
    a tuned ``hl.register_block_size``."""

    @staticmethod
    def _make_tile_partial_kernel() -> helion.Kernel:
        @helion.kernel(static_shapes=True)
        def _tile_partial_kernel(
            x: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, n = x.size()
            bn = hl.register_block_size(n)
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            part = torch.empty(
                [m, helion.cdiv(n, bn)], dtype=torch.float32, device=x.device
            )
            for tm, tn in hl.tile([m, n], block_size=[None, bn]):
                v = x[tm, tn].to(torch.float32)
                out[tm, tn] = v.to(x.dtype)
                part[tm, tn.id] = torch.sum(v * v, dim=-1)
            return out, part

        return _tile_partial_kernel

    @staticmethod
    def _fake_eval(
        x: torch.Tensor, cfg: helion.Config, *, scale: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, n = x.size()
        bn = int(cfg.block_sizes[0])
        part = x.reshape(m, n // bn, bn).pow(2).sum(dim=-1)
        return (x * scale).clone(), (part * scale).clone()

    @contextmanager
    def _mock_provider(
        self,
        x: torch.Tensor,
        *,
        exec_cfg: helion.Config,
        ref_cfg: helion.Config,
        run_baseline: Callable[..., tuple[object, Sequence[object]]],
    ) -> Iterator[LocalBenchmarkProvider]:
        bk = self._make_tile_partial_kernel()._bind_isolated((x,))
        with (
            patch.object(
                bk.config_spec, "autotune_reference_config", return_value=ref_cfg
            ),
            patch.object(bk.config_spec, "default_config", return_value=exec_cfg),
            patch.object(LocalBenchmarkProvider, "_run_baseline_config", run_baseline),
        ):
            provider = LocalBenchmarkProvider(
                bk,
                bk.settings,
                bk.config_spec,
                (x,),
                AutotuningLogger(bk.settings),
                AutotuneMetrics(),
            )
            try:
                yield provider
            finally:
                provider.cleanup()

    def test_output_shape_block_indices_provenance(self) -> None:
        @helion.kernel(static_shapes=True)
        def _item_sized_output_kernel(
            x: torch.Tensor, k_buf: torch.Tensor
        ) -> torch.Tensor:
            m, n = x.size()
            out_n = int(k_buf.item())
            out = torch.empty([m, out_n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                if tn.begin < out_n:
                    out[tm, tn] = x[tm, tn]
            return out

        @helion.kernel(static_shapes=True)
        def _reassigned_item_output_kernel(
            x: torch.Tensor, k_buf: torch.Tensor
        ) -> torch.Tensor:
            m, n = x.size()
            bn = hl.register_block_size(n)
            out_n = bn
            out_n = int(k_buf.item())
            out = torch.empty([m, out_n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n], block_size=[None, bn]):
                if tn.begin < out_n:
                    out[tm, tn] = x[tm, tn]
            return out

        x = torch.arange(16 * 512, dtype=torch.float32).reshape(16, 512) / 512.0
        k_buf = torch.tensor(256, dtype=torch.int64)
        bk = self._make_tile_partial_kernel()._bind_isolated((x,))
        bk_item = _item_sized_output_kernel._bind_isolated((x, k_buf))
        bk_reassigned = _reassigned_item_output_kernel._bind_isolated((x, k_buf))

        self.assertEqual(
            LocalBenchmarkProvider._compute_output_shape_block_indices(
                cast("LocalBenchmarkProvider", SimpleNamespace(kernel=bk))
            ),
            (0,),
        )
        self.assertEqual(
            LocalBenchmarkProvider._compute_output_shape_block_indices(
                cast("LocalBenchmarkProvider", SimpleNamespace(kernel=bk_item))
            ),
            (),
        )
        # Reassignment replaces taint rather than keeping stale block-size taint.
        self.assertEqual(
            LocalBenchmarkProvider._compute_output_shape_block_indices(
                cast("LocalBenchmarkProvider", SimpleNamespace(kernel=bk_reassigned))
            ),
            (),
        )

    def test_consistency_matching_and_fallbacks(self) -> None:
        x = torch.arange(16 * 512, dtype=torch.float32).reshape(16, 512) / 512.0
        ref_cfg = helion.Config(block_sizes=[128, 16])
        exec_cfg = helion.Config(block_sizes=[256, 16])

        # 1. Execution default (bn=256) vs reference (bn=128) matches reference to 256.
        baseline_runs: list[int] = []

        def _run_ok(
            prov: LocalBenchmarkProvider,
            config: helion.Config,
            role: str,
            *,
            shrink: bool = True,
            failures: object = None,
            refused: object = None,
            attempted: object = None,
        ) -> tuple[object, Sequence[object]]:
            baseline_runs.append(int(config.block_sizes[0]))
            prov._last_baseline_config = config
            return self._fake_eval(x, config), (x.clone(),)

        with self._mock_provider(
            x, exec_cfg=exec_cfg, ref_cfg=ref_cfg, run_baseline=_run_ok
        ) as provider:
            self.assertEqual(provider._output_shape_block_indices, (0,))
            self.assertEqual(baseline_runs, [256, 256])
            self.assertEqual(provider._primary_baseline_shape_key, (256,))

        # 2. Matched reference raises BackendUnsupported -> logs & keeps exec baseline.
        def _ref_backend_unsupported(
            prov: LocalBenchmarkProvider,
            config: helion.Config,
            role: str,
            *,
            shrink: bool = True,
            failures: object = None,
            refused: object = None,
            attempted: object = None,
        ) -> tuple[object, Sequence[object]]:
            if role == "Autotuning reference config":
                raise exc.BackendUnsupported("triton", "refused at bn=256")
            prov._last_baseline_config = config
            return self._fake_eval(x, config), (x.clone(),)

        with self._mock_provider(
            x, exec_cfg=exec_cfg, ref_cfg=ref_cfg, run_baseline=_ref_backend_unsupported
        ) as prov_bu:
            self.assertEqual(prov_bu._primary_baseline_shape_key, (256,))

        # 3. Same bn=256 with distinct loop_orders: reference must run with
        #    shrink=False so it cannot shrink bn to 128 and cause false mismatch.
        same_bn_ref = helion.Config(block_sizes=[256, 16], loop_orders=[[0, 1]])
        same_bn_exec = helion.Config(block_sizes=[256, 16], loop_orders=[[1, 0]])
        seen_ref_shrink: list[bool] = []

        def _ref_fails_at_256(
            prov: LocalBenchmarkProvider,
            config: helion.Config,
            role: str,
            *,
            shrink: bool = True,
            failures: object = None,
            refused: object = None,
            attempted: object = None,
        ) -> tuple[object, Sequence[object]]:
            if role == "Autotuning reference config":
                seen_ref_shrink.append(shrink)
                if shrink:
                    shrunk = helion.Config(block_sizes=[128, 16], loop_orders=[[0, 1]])
                    prov._last_baseline_config = shrunk
                    return self._fake_eval(x, shrunk), (x.clone(),)
                raise exc.InvalidConfig("out of resources at bn=256")
            prov._last_baseline_config = config
            return self._fake_eval(x, config), (x.clone(),)

        with self._mock_provider(
            x,
            exec_cfg=same_bn_exec,
            ref_cfg=same_bn_ref,
            run_baseline=_ref_fails_at_256,
        ) as prov_ns:
            self.assertEqual(seen_ref_shrink, [False])
            self.assertEqual(prov_ns._primary_baseline_shape_key, (256,))

    def test_template_priority_fallback_and_fixed_shape_sibling_preservation(
        self,
    ) -> None:
        """New shape keys prefer the promoted execution-default template first,
        fall back to the reference template when the execution template refuses
        or disagrees on fixed-shape siblings, and always judge fixed-shape
        siblings against the primary baseline's exact arithmetic."""
        # Use n=1024 with bn in {128, 256, 512, 1024} so every block size stays
        # at or above Pallas's 128-lane VREG minimum without clamping.
        x = torch.arange(16 * 1024, dtype=torch.float32).reshape(16, 1024) / 1024.0
        # Execution default returns 1.03*x (within 5% consistency L2 of SIMT
        # reference returning 1.00*x, outside 1e-2 candidate rtol).
        ref_cfg = helion.Config(block_sizes=[128, 16], loop_orders=[[0, 1]])
        exec_cfg = helion.Config(block_sizes=[256, 16], loop_orders=[[1, 0]])
        cand_512 = helion.Config(block_sizes=[512, 16])
        cand_1024 = helion.Config(block_sizes=[1024, 16])
        cand_128 = helion.Config(block_sizes=[128, 16])

        calls: list[tuple[int, object]] = []

        def _run_promoted_and_ref(
            prov: LocalBenchmarkProvider,
            config: helion.Config,
            role: str,
            *,
            shrink: bool = True,
            failures: object = None,
            refused: object = None,
            attempted: object = None,
        ) -> tuple[object, Sequence[object]]:
            bn = int(config.block_sizes[0])
            lo = config.config.get("loop_orders")
            calls.append((bn, lo))
            prov._last_baseline_config = config
            is_exec_tmpl = lo == [[1, 0]]
            # At bn=1024: execution template refuses -> must fall back to reference.
            if bn == 1024 and is_exec_tmpl:
                raise exc.BackendUnsupported("cute", "promoted refused at bn=1024")
            # At bn=128 (shape-matched call): execution template returns a
            # corrupt fixed-shape sibling (2.0*x, >5% L2 from primary 1.03*x)
            # -> must be rejected and fall back to the reference template.
            if role.startswith("Shape-matched") and bn == 128 and is_exec_tmpl:
                return self._fake_eval(x, config, scale=2.0), (x.clone(),)
            scale = 1.03 if is_exec_tmpl else 1.0
            return self._fake_eval(x, config, scale=scale), (x.clone(),)

        with self._mock_provider(
            x,
            exec_cfg=exec_cfg,
            ref_cfg=ref_cfg,
            run_baseline=_run_promoted_and_ref,
        ) as provider:
            # 1. bn=512 tries execution template FIRST (preserves 1.03 promoted arithmetic).
            good_out_512, good_part_512 = self._fake_eval(x, cand_512, scale=1.03)
            self.assertTrue(
                provider._validate_against_baseline(
                    cand_512, (good_out_512, good_part_512), (x,)
                )
            )
            self.assertEqual(calls[-1], (512, [[1, 0]]))
            # Cached: second call does not re-run.
            n_calls = len(calls)
            self.assertTrue(
                provider._validate_against_baseline(
                    cand_512, (good_out_512, good_part_512), (x,)
                )
            )
            self.assertEqual(len(calls), n_calls)
            # Wrong-but-finite partial and wrong fixed-shape sibling are rejected.
            self.assertFalse(
                provider._validate_against_baseline(
                    cand_512, (good_out_512, torch.zeros_like(good_part_512)), (x,)
                )
            )
            self.assertFalse(
                provider._validate_against_baseline(
                    cand_512, (good_out_512 + 1.0, good_part_512), (x,)
                )
            )

            # 2. bn=1024: exec template fails -> falls back to reference template,
            #    while fixed-shape sibling `out` is STILL judged against primary 1.03*x!
            calls_before_1024 = len(calls)
            promo_out_1024, _ = self._fake_eval(x, cand_1024, scale=1.03)
            _, ref_part_1024 = self._fake_eval(x, cand_1024, scale=1.0)
            self.assertTrue(
                provider._validate_against_baseline(
                    cand_1024, (promo_out_1024, ref_part_1024), (x,)
                )
            )
            self.assertEqual(
                calls[calls_before_1024:], [(1024, [[1, 0]]), (1024, [[0, 1]])]
            )
            # A candidate returning unpromoted 1.0*x on fixed-shape `out` must fail
            # against primary 1.03*x (3% > default 1e-2 rtol).
            ref_out_1024, _ = self._fake_eval(x, cand_1024, scale=1.0)
            self.assertFalse(
                provider._validate_against_baseline(
                    cand_1024, (ref_out_1024, ref_part_1024), (x,)
                )
            )

            # 3. bn=128: corrupt exec template (2.0*x) is rejected by cross-check
            #    and falls back to reference template.
            calls_before_128 = len(calls)
            promo_out_128, _ = self._fake_eval(x, cand_128, scale=1.03)
            _, ref_part_128 = self._fake_eval(x, cand_128, scale=1.0)
            self.assertTrue(
                provider._validate_against_baseline(
                    cand_128, (promo_out_128, ref_part_128), (x,)
                )
            )
            self.assertEqual(
                calls[calls_before_128:], [(128, [[1, 0]]), (128, [[0, 1]])]
            )

            # 4. Deep copy: _config_with_output_block_sizes never mutates base lists.
            assert provider._last_baseline_config is not None
            base_lo = cast(
                "list[list[int]]",
                provider._last_baseline_config.config["loop_orders"],
            )
            orig_loop_orders = [list(row) for row in base_lo]
            cloned = provider._config_with_output_block_sizes(
                provider._last_baseline_config, cand_512
            )
            self.assertIsNotNone(cloned)
            assert cloned is not None
            cast("list[list[int]]", cloned.config["loop_orders"])[0][0] = 99
            self.assertEqual(
                provider._last_baseline_config.config["loop_orders"], orig_loop_orders
            )

            # 5. Normalized key: unnormalized/nested forms do not raise TypeError.
            self.assertEqual(provider._output_shape_key(cand_512), (512,))
            self.assertIsNone(
                provider._output_shape_key(
                    cast("helion.Config", SimpleNamespace(block_sizes=[[512], 16]))
                )
            )

    def test_unrecoverable_baseline_error_propagates(self) -> None:
        """An unrecoverable CUDA error in ``_baseline_for_config`` raises
        ``TritonUnrecoverableRuntimeError`` and propagates out of both
        in-process and subprocess accuracy-check paths rather than skipping
        the candidate on a poisoned parent CUDA context."""
        x = torch.arange(16 * 512, dtype=torch.float32).reshape(16, 512) / 512.0
        ref_cfg = helion.Config(block_sizes=[128, 16])
        exec_cfg = helion.Config(block_sizes=[256, 16])
        cand_512 = helion.Config(block_sizes=[512, 16])

        def _run_with_ima(
            prov: LocalBenchmarkProvider,
            config: helion.Config,
            role: str,
            *,
            shrink: bool = True,
            failures: object = None,
            refused: object = None,
            attempted: object = None,
        ) -> tuple[object, Sequence[object]]:
            if int(config.block_sizes[0]) == 512:
                cause = RuntimeError(
                    "CUDA error: an illegal memory access was encountered"
                )
                raise exc.InvalidConfig(
                    "Shape-matched accuracy baseline (512,) failed"
                ) from cause
            prov._last_baseline_config = config
            return self._fake_eval(x, config), (x.clone(),)

        with self._mock_provider(
            x, exec_cfg=exec_cfg, ref_cfg=ref_cfg, run_baseline=_run_with_ima
        ) as provider:
            good_out, good_part = self._fake_eval(x, cand_512)
            # Even if torch.cuda.empty_cache() would raise a sticky CUDA error
            # on the poisoned context, cleanup must skip empty_cache() so the
            # fatal TritonUnrecoverableRuntimeError is never masked.
            empty_cache_mock = Mock(
                side_effect=RuntimeError("CUDA error: sticky illegal memory access")
            )
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "empty_cache", empty_cache_mock),
                self.assertRaises(exc.TritonUnrecoverableRuntimeError) as cm,
            ):
                provider._validate_against_baseline(
                    cand_512, (good_out, good_part), (x,)
                )
            empty_cache_mock.assert_not_called()
            self.assertIn("illegal memory access", str(cm.exception))
            self.assertIn("512", str(cm.exception))
            self.assertIn(
                "shape-matched accuracy baseline ran in the parent process",
                str(cm.exception),
            )

            with self.assertRaises(exc.TritonUnrecoverableRuntimeError):
                provider._subprocess_baseline_paths_for_config(cand_512)

            # Subprocess benchmark path must re-raise rather than calling
            # _skip_subprocess_candidate.
            with (
                patch.object(
                    provider,
                    "_run_candidate_benchmark_job",
                    return_value=1.0,
                ),
                patch.object(
                    provider, "_subprocess_accuracy_check_enabled", return_value=True
                ),
                self.assertRaises(exc.TritonUnrecoverableRuntimeError),
            ):
                provider._benchmark_function_subprocess(
                    cand_512, cast("Callable[..., object]", lambda *a: None)
                )

    def test_merge_checks_flattened_mutated_args_and_dtype(self) -> None:
        """``merge_shape_matched_baseline`` indexes flattened pytree mutated
        arguments (catching nested writes) and rejects same-shaped sibling
        dtype mismatches."""
        x = torch.arange(16, dtype=torch.float32)
        scratch = torch.zeros(16, dtype=torch.float32)
        out_prim = torch.ones(16, dtype=torch.float32)
        out_bad = torch.full((16,), 5.0, dtype=torch.float32)
        part_prim = torch.ones(4, dtype=torch.float32)
        part_new = torch.ones(2, dtype=torch.float32)

        # Nested mutated arg: tree_flatten((x, {"scratch": scratch, "out": out}))
        # puts `out` at flattened index 2 (len(top-level) == 2).
        merged, err = merge_shape_matched_baseline(
            (x, part_prim),
            (x.clone(), part_new),
            (x, {"scratch": scratch, "out": out_prim}),
            (x, {"scratch": scratch, "out": out_bad}),
            mutated_arg_indices=(2,),
            max_relative_l2=BASELINE_CONSISTENCY_MAX_RELATIVE_L2,
        )
        self.assertIsNone(merged)
        self.assertIsNotNone(err)
        assert err is not None
        self.assertIn("mutated arg 2", err)

        # Same-shaped sibling with different dtype is rejected.
        merged_dt, err_dt = merge_shape_matched_baseline(
            (x, part_prim),
            (x.to(torch.float64), part_new),
            None,
            (),
            mutated_arg_indices=(),
            max_relative_l2=BASELINE_CONSISTENCY_MAX_RELATIVE_L2,
        )
        self.assertIsNone(merged_dt)
        self.assertIsNotNone(err_dt)
        assert err_dt is not None
        self.assertIn("dtype differed", err_dt)

    def test_distributed_lockstep_and_oom_retry_cap(self) -> None:
        """In a distributed search, ranks decide each template in lockstep via
        ``all_gather_object``, and transient OOM retries stop after
        ``_MAX_SHAPE_MATCHED_OOM_RETRIES``."""
        x = torch.arange(16 * 1024, dtype=torch.float32).reshape(16, 1024) / 1024.0
        ref_cfg = helion.Config(block_sizes=[128, 16], loop_orders=[[0, 1]])
        exec_cfg = helion.Config(block_sizes=[256, 16], loop_orders=[[1, 0]])
        cand_512 = helion.Config(block_sizes=[512, 16])
        cand_1024 = helion.Config(block_sizes=[1024, 16])

        calls: list[tuple[int, object]] = []

        def _run(
            prov: LocalBenchmarkProvider,
            config: helion.Config,
            role: str,
            *,
            shrink: bool = True,
            failures: object = None,
            refused: object = None,
            attempted: object = None,
        ) -> tuple[object, Sequence[object]]:
            bn = int(config.block_sizes[0])
            lo = config.config.get("loop_orders")
            calls.append((bn, lo))
            if role.startswith("Shape-matched") and bn == 1024:
                raise exc.InvalidConfig("OOM") from RuntimeError("CUDA out of memory")
            prov._last_baseline_config = config
            return self._fake_eval(x, config), (x.clone(),)

        with self._mock_provider(
            x, exec_cfg=exec_cfg, ref_cfg=ref_cfg, run_baseline=_run
        ) as provider:
            # Simulate 2 ranks: on template 1 for bn=512, rank 0 succeeds while
            # peer rank 1 fails -> rank 0 must advance to template 2 in lockstep.
            gather_responses = iter(
                [
                    [(True, False), (False, False)],  # template 1: rank 1 failed
                    [(True, False), (True, False)],  # template 2: both succeeded
                ]
            )
            calls_before = len(calls)
            out_512, part_512 = self._fake_eval(x, cand_512)
            with patch.object(
                benchmark_provider,
                "all_gather_object",
                side_effect=lambda obj, **_kw: next(gather_responses),
            ):
                self.assertTrue(
                    provider._validate_against_baseline(
                        cand_512, (out_512, part_512), (x,)
                    )
                )
            self.assertEqual(calls[calls_before:], [(512, [[1, 0]]), (512, [[0, 1]])])

            # An OOM inside merge_shape_matched_baseline must still participate
            # in all_gather_object and fall back to template 2 in lockstep.
            cand_128 = helion.Config(block_sizes=[128, 16])
            out_128, part_128 = self._fake_eval(x, cand_128)
            merge_calls = [0]
            real_merge = benchmark_provider.merge_shape_matched_baseline

            def _oom_first_merge(*args: object, **kwargs: object) -> object:
                merge_calls[0] += 1
                if merge_calls[0] == 1:
                    raise RuntimeError("CUDA out of memory")
                return real_merge(*args, **kwargs)  # type: ignore[arg-type]

            gather_seen: list[object] = []

            def _track_gather(obj: object, **_kw: object) -> list[object]:
                gather_seen.append(obj)
                return [obj, obj]

            with (
                patch.object(
                    benchmark_provider,
                    "merge_shape_matched_baseline",
                    side_effect=_oom_first_merge,
                ),
                patch.object(
                    benchmark_provider,
                    "all_gather_object",
                    side_effect=_track_gather,
                ),
            ):
                self.assertTrue(
                    provider._validate_against_baseline(
                        cand_128, (out_128, part_128), (x,)
                    )
                )
            self.assertEqual(gather_seen, [(False, True), (True, False)])

            # Persistent OOM is retried up to _MAX_SHAPE_MATCHED_OOM_RETRIES
            # times, then permanently blacklisted to avoid unbounded recompiles.
            out_1024, part_1024 = self._fake_eval(x, cand_1024)
            for _ in range(_MAX_SHAPE_MATCHED_OOM_RETRIES):
                self.assertFalse(
                    provider._validate_against_baseline(
                        cand_1024, (out_1024, part_1024), (x,)
                    )
                )
                self.assertNotIn((1024,), provider._shape_matched_baseline_failures)
            self.assertFalse(
                provider._validate_against_baseline(
                    cand_1024, (out_1024, part_1024), (x,)
                )
            )
            self.assertIn((1024,), provider._shape_matched_baseline_failures)

    def test_subprocess_baseline_runs_in_worker_with_timeout_and_fallback(
        self,
    ) -> None:
        """When subprocess isolation is active, shape-matched baselines run
        inside the killable ``BenchmarkWorker`` under
        ``autotune_benchmark_timeout`` (falling back to the second template on
        timeout) with zero parent kernel launches."""
        x = torch.arange(16 * 1024, dtype=torch.float32).reshape(16, 1024) / 1024.0
        ref_cfg = helion.Config(block_sizes=[128, 16], loop_orders=[[0, 1]])
        exec_cfg = helion.Config(block_sizes=[256, 16], loop_orders=[[1, 0]])
        cand_512 = helion.Config(block_sizes=[512, 16])

        parent_runs: list[str] = []

        def _run_primary_only(
            prov: LocalBenchmarkProvider,
            config: helion.Config,
            role: str,
            *,
            shrink: bool = True,
            failures: object = None,
            refused: object = None,
            attempted: object = None,
        ) -> tuple[object, Sequence[object]]:
            parent_runs.append(role)
            prov._last_baseline_config = config
            return self._fake_eval(x, config, scale=1.03), (x.clone(),)

        with self._mock_provider(
            x, exec_cfg=exec_cfg, ref_cfg=ref_cfg, run_baseline=_run_primary_only
        ) as provider:
            tmpdir = provider._precompile_dir()
            args_path = os.path.join(tmpdir, "args.pt")
            prim_path = os.path.join(tmpdir, "baseline.pt")
            assert provider._save_kernel_args((x,), args_path) is None
            save_tensor_tree(provider._baseline_output, prim_path)
            provider._precompile_args_path = args_path
            provider._precompile_baseline_path = prim_path

            # Exercise ShapeMatchedBaselineJob.__call__() directly on real files:
            # reports PHASE_COMPILED, saves an overlay referencing primary for
            # fixed-shape siblings, and AccuracyCheckJob resolves it without
            # caching the per-shape file in _load_trusted_baseline_output.
            direct_out = os.path.join(tmpdir, "direct_shape_512.pt")
            fake_spec = SerializedCompiledFunction(
                function_name="_fake_fn",
                source_code="",
                filename=None,
                module_name="_fake_mod",
            )
            direct_job = ShapeMatchedBaselineJob(
                fn_spec=fake_spec,
                args_path=args_path,
                primary_baseline_path=prim_path,
                out_path=direct_out,
                max_relative_l2=BASELINE_CONSISTENCY_MAX_RELATIVE_L2,
            )
            reported_phases: list[str] = []
            with (
                patch(
                    "helion.autotuner.benchmark_job._load_compiled_fn_for_worker",
                    return_value=lambda inp: self._fake_eval(inp, cand_512, scale=1.0),
                ),
                patch("helion.autotuner.benchmark_job._unload_compiled_fn"),
            ):
                job_res = direct_job(report_phase=reported_phases.append)
            self.assertTrue(job_res.ok)
            self.assertEqual(reported_phases, [PHASE_COMPILED])
            raw_overlay = _load_uncached_baseline_output(direct_out)
            assert isinstance(raw_overlay, tuple)
            self.assertIsInstance(raw_overlay[0], _PrimaryBaselineLeafRef)
            self.assertEqual(raw_overlay[1].shape, (16, 2))

            # AccuracyCheckJob resolves the overlay against primary_baseline_path
            # without growing _load_trusted_baseline_output's cache for direct_out.
            _load_trusted_baseline_output.cache_clear()
            acc_job = AccuracyCheckJob(
                fn_spec=fake_spec,
                args_path=args_path,
                baseline_path=direct_out,
                atol=1e-2,
                rtol=1e-2,
                primary_baseline_path=prim_path,
            )
            with (
                patch(
                    "helion.autotuner.benchmark_job._load_compiled_fn_for_worker",
                    return_value=lambda inp: (
                        self._fake_eval(inp, cand_512, scale=1.03)[0],
                        self._fake_eval(inp, cand_512, scale=1.0)[1],
                    ),
                ),
                patch("helion.autotuner.benchmark_job._unload_compiled_fn"),
            ):
                acc_res = acc_job()
            self.assertTrue(acc_res.ok)
            # Only prim_path was cached, never the per-shape overlay direct_out.
            self.assertEqual(_load_trusted_baseline_output.cache_info().currsize, 1)

            # Exercise _subprocess_baseline_paths_for_config worker dispatch:
            # passes compile_timeout alongside timeout, template 1 times out ->
            # worker falls back to template 2 and writes baseline_shape_512.pt
            # with zero parent _run_baseline_config calls.
            seen_timeouts: list[tuple[float, float]] = []
            worker_calls = [0]

            def _fake_worker_run(
                job: ShapeMatchedBaselineJob,
                *,
                timeout: float,
                compile_timeout: float,
            ) -> ShapeMatchedBaselineResult:
                seen_timeouts.append((timeout, compile_timeout))
                worker_calls[0] += 1
                if worker_calls[0] == 1:
                    raise BenchmarkTimeout("timed out on template 1")
                save_tensor_tree(self._fake_eval(x, cand_512), job.out_path)
                return ShapeMatchedBaselineResult(ok=True)

            parent_runs_before = len(parent_runs)
            fake_worker = SimpleNamespace(run=_fake_worker_run)
            with (
                patch.object(
                    provider, "_subprocess_benchmark_enabled", return_value=True
                ),
                patch.object(
                    provider,
                    "_compile_baseline_config",
                    return_value=lambda *a: None,
                ),
                patch.object(
                    benchmark_provider,
                    "_serialize_compiled_fn",
                    return_value=fake_spec,
                ),
                patch.object(
                    provider, "_get_benchmark_worker", return_value=fake_worker
                ),
            ):
                p1, _ = provider._subprocess_baseline_paths_for_config(cand_512)
                p2, _ = provider._subprocess_baseline_paths_for_config(cand_512)
            self.assertEqual(len(parent_runs), parent_runs_before)
            self.assertEqual(worker_calls[0], 2)
            self.assertEqual(
                seen_timeouts,
                [
                    (
                        float(provider.settings.autotune_benchmark_timeout),
                        provider._worker_compile_timeout(),
                    )
                ]
                * 2,
            )
            self.assertIsNotNone(p1)
            self.assertEqual(p1, p2)
            assert p1 is not None
            self.assertTrue(os.path.exists(p1))
            self.assertNotIn((512,), provider._shape_matched_baselines)

            # Unrecoverable error returned by _compile_baseline_config on the
            # worker path must raise TritonUnrecoverableRuntimeError immediately.
            cand_1024 = helion.Config(block_sizes=[1024, 16])
            fatal_compile_err = RuntimeError(
                "CUDA error: an illegal memory access was encountered"
            )
            with (
                patch.object(
                    provider, "_subprocess_benchmark_enabled", return_value=True
                ),
                patch.object(
                    provider,
                    "_compile_baseline_config",
                    return_value=fatal_compile_err,
                ),
                self.assertRaises(exc.TritonUnrecoverableRuntimeError),
            ):
                provider._subprocess_baseline_paths_for_config(cand_1024)

    def test_bounded_memory_subprocess_release_and_oom_retry(self) -> None:
        """Subprocess baseline serialization releases in-memory GPU tensors
        immediately, in-process cache stays bounded (keeping primary), and
        transient OOM is never permanently blacklisted."""
        x = torch.arange(16 * 512, dtype=torch.float32).reshape(16, 512) / 512.0
        ref_cfg = helion.Config(block_sizes=[128, 16])
        exec_cfg = helion.Config(block_sizes=[256, 16])
        cand_512 = helion.Config(block_sizes=[512, 16])
        cand_128 = helion.Config(block_sizes=[128, 16])

        oom_remaining = [1]  # first attempt for bn=128 hits transient CUDA OOM
        part_refs: list[weakref.ref[torch.Tensor]] = []

        def _run_with_transient_oom(
            prov: LocalBenchmarkProvider,
            config: helion.Config,
            role: str,
            *,
            shrink: bool = True,
            failures: object = None,
            refused: object = None,
            attempted: object = None,
        ) -> tuple[object, Sequence[object]]:
            bn = int(config.block_sizes[0])
            if role.startswith("Shape-matched") and bn == 128 and oom_remaining[0] > 0:
                oom_remaining[0] -= 1
                raise exc.InvalidConfig("baseline OOM") from RuntimeError(
                    "CUDA out of memory"
                )
            prov._last_baseline_config = config
            out_t, part_t = self._fake_eval(x, config)
            if role.startswith("Shape-matched") and bn == 512:
                part_refs.append(weakref.ref(part_t))
            return (out_t, part_t), (x.clone(),)

        with self._mock_provider(
            x,
            exec_cfg=exec_cfg,
            ref_cfg=ref_cfg,
            run_baseline=_run_with_transient_oom,
        ) as provider:
            # 1. Subprocess fallback path serializes to disk, caches path, and
            #    drops BOTH `out` and `overlay` BEFORE torch.cuda.empty_cache().
            leaf_alive_at_empty_cache: list[bool] = []

            def _record_empty_cache() -> None:
                if part_refs:
                    leaf_alive_at_empty_cache.append(part_refs[-1]() is not None)

            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(
                    torch.cuda, "empty_cache", side_effect=_record_empty_cache
                ),
            ):
                p1, _ = provider._subprocess_baseline_paths_for_config(cand_512)
                p2, _ = provider._subprocess_baseline_paths_for_config(cand_512)
            self.assertIsNotNone(p1)
            self.assertEqual(p1, p2)
            assert p1 is not None
            self.assertTrue(os.path.exists(p1))
            self.assertNotIn((512,), provider._shape_matched_baselines)
            self.assertTrue(leaf_alive_at_empty_cache)
            # Final empty_cache() after save_tensor_tree must see the leaf freed.
            self.assertFalse(leaf_alive_at_empty_cache[-1])

            # 2. Transient OOM on bn=128 fails the first check (falls back to
            #    primary -> shape mismatch) without permanently blacklisting it;
            #    subsequent retry succeeds once memory frees up.
            out_128, part_128 = self._fake_eval(x, cand_128)
            self.assertFalse(
                provider._validate_against_baseline(cand_128, (out_128, part_128), (x,))
            )
            self.assertNotIn((128,), provider._shape_matched_baseline_failures)
            self.assertTrue(
                provider._validate_against_baseline(cand_128, (out_128, part_128), (x,))
            )

            # 3. In-process LRU cache bounds entries and never evicts primary.
            for k in range(1, _MAX_CACHED_SHAPE_MATCHED_BASELINES + 4):
                provider._shape_matched_baselines[(1000 + k,)] = (out_128, None)
            # Trigger one real eviction via _baseline_for_config on bn=512.
            out_512, part_512 = self._fake_eval(x, cand_512)
            self.assertTrue(
                provider._validate_against_baseline(cand_512, (out_512, part_512), (x,))
            )
            self.assertLessEqual(
                len(provider._shape_matched_baselines),
                _MAX_CACHED_SHAPE_MATCHED_BASELINES,
            )
            self.assertIn((256,), provider._shape_matched_baselines)
            self.assertIn((512,), provider._shape_matched_baselines)


if __name__ == "__main__":
    unittest.main()
