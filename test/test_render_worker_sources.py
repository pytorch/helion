"""The sources a render pool hands out for a batch are those of the batch
rendered in turn: a worker whose render left state behind, or was forked
before the parent's state moved, is not used. Source and compiler state
only, on kernels bound on CPU."""

from __future__ import annotations

import contextlib
import os
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
import unittest
from unittest.mock import patch

import pytest
import sympy
import torch

import helion
from helion._compat import gluon_api_available
from helion._compiler.cross_loop_dsmem import DsmemRefusal
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.gluon_kernels import dot_mm
from helion._testing.gluon_kernels import gathered_attention
from helion._testing.gluon_kernels import scale_then_wx
from helion._testing.gluon_kernels import split_k_parts
from helion._testing.render_workers import render_all
from helion._testing.triton_codegen import GLUON_RING_CONFIG
from helion._testing.triton_codegen import gluon_cpu_codegen
from helion._testing.triton_codegen import gluon_tail_ring_config
from helion.autotuner import render_pool
from helion.autotuner.logger import AutotuningLogger
import helion.language as hl
from helion.runtime.triton import launcher

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.autotuner.render_pool import RenderFuture

pytestmark = pytest.mark.cpu_only


def _bind(kernel: object, args: tuple[torch.Tensor, ...]) -> object:
    """Bind ``kernel`` on the CPU tensors ``args``: on CuTe for the modeled
    target of ``_cpu_codegen``, which the caller is inside."""
    if helion.Settings().backend == "cute":
        return cpu_bind(kernel, args)  # pyrefly: ignore[bad-argument-type]
    return kernel.bind(args)  # pyrefly: ignore[missing-attribute]


@contextlib.contextmanager
def _cpu_codegen() -> Iterator[None]:
    """CuTe generates code without CUDA only for a modeled target, which a
    forked worker inherits. On Triton the machine's CUDA is hidden: a kernel
    bound on CPU has no device facts for its workers
    (``CudaDeviceFacts.capture``), and normalizing a config asks for the
    current CUDA device, which a worker forked after the parent initialized
    CUDA cannot answer."""
    if helion.Settings().backend == "cute":
        with cpu_target():
            yield
    else:
        with mock_cuda_unavailable():
            yield


def _bind_resolving_a_size() -> object:
    """A kernel without static shapes whose first render resolves a size to 1
    in its shape environment: later renders emit the constant where the first
    passes the size as an argument (KNOWN_GAPS.md,
    render-history-changes-source)."""

    @helion.kernel(static_shapes=False, autotune_random_seed=1234)  # pyrefly: ignore[bad-argument-type]
    def scaled(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            scale = bias.size(0)
            out[tile] = x[tile] * scale + bias[tile]
        return out

    return _bind(scaled, (torch.randn([256]), torch.randn([1])))


def _bind_allocating_a_block() -> object:
    """A kernel with static shapes whose tensor-descriptor render allocates a
    reduction block for the slice of size 1, which no render before it did."""

    @helion.kernel(static_shapes=True, autotune_random_seed=1234)  # pyrefly: ignore[bad-argument-type]
    def copy(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile, :, :] = x[tile, :, :]
        return out

    return _bind(copy, (torch.randn([256, 1, 64]),))


def _bind_matmul(static_shapes: bool) -> object:
    """Nested tiles around a reduction loop."""

    @helion.kernel(static_shapes=static_shapes, autotune_random_seed=1234)  # pyrefly: ignore[bad-argument-type]
    def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        m, k = x.size()
        n = y.size(1)
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tile_m, tile_n in hl.tile([m, n]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            out[tile_m, tile_n] = acc
        return out

    return _bind(matmul, (torch.randn([64, 48]), torch.randn([48, 32])))


def _bind_row_softmax(static_shapes: bool) -> object:
    """Two passes over an inner dimension, with reductions between them."""

    @helion.kernel(static_shapes=static_shapes, autotune_random_seed=1234)  # pyrefly: ignore[bad-argument-type]
    def row_softmax(x: torch.Tensor) -> torch.Tensor:
        m, n = x.size()
        out = torch.empty_like(x)
        for tile_m in hl.tile(m):
            peak = hl.full([tile_m], float("-inf"), dtype=x.dtype)
            for tile_n in hl.tile(n):
                peak = torch.maximum(peak, torch.amax(x[tile_m, tile_n], dim=1))
            total = hl.zeros([tile_m], dtype=x.dtype)
            for tile_n in hl.tile(n):
                total = total + torch.exp(x[tile_m, tile_n] - peak[:, None]).sum(dim=1)
            for tile_n in hl.tile(n):
                out[tile_m, tile_n] = (
                    torch.exp(x[tile_m, tile_n] - peak[:, None]) / total[:, None]
                )
        return out

    return _bind(row_softmax, (torch.randn([64, 96]),))


def _configs(bound: object, count: int) -> list[helion.Config]:
    gen = bound.config_spec.create_config_generation()  # pyrefly: ignore[missing-attribute]
    return [gen.unflatten(flat) for flat in gen.random_population_flat(count)]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("Rendering requires compilation, not supported in ref eager mode")
class TestRenderWorkerSources(TestCase):
    def setUp(self) -> None:
        super().setUp()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(_cpu_codegen())

    @skipIfTileIR("TileIR renders in the parent")
    def test_workers_give_the_sources_of_a_batch_rendered_in_turn(self) -> None:
        serial = _bind_resolving_a_size()
        pooled = _bind_resolving_a_size()
        configs = _configs(serial, 6)
        before = render_pool.shape_env_state(pooled)  # pyrefly: ignore[bad-argument-type]
        # The serial kernel's state before each render, and after the last.
        states = [before]
        expected = []
        for config in configs:
            expected.append(serial.to_triton_code(config))  # pyrefly: ignore[missing-attribute]
            states.append(render_pool.shape_env_state(serial))  # pyrefly: ignore[bad-argument-type]
        statuses: list[str] = []
        sources: list[str | None] = []

        def take(index: int, future: RenderFuture) -> None:
            statuses.append(future.status)
            # As the provider does: without a worker's source, the parent's.
            sources.append(
                future.code
                if future.status == "ok"
                else pooled.to_triton_code(configs[index])  # pyrefly: ignore[missing-attribute]
            )

        render_all(
            pooled,
            configs,
            timeout=120,
            each=take,
            shape_state=render_pool.shape_env_state,
        )
        self.assertEqual(sources, expected)
        # The three workers forked before the parent's first render resolved
        # the size are not used: the first learned it in its own copy, the
        # other two rendered without it. A worker forked after it is used
        # unless a render moved the state again (one that adds an import to
        # the host function does; the configs are drawn at random). With
        # three jobs, worker i is forked once the parent has dealt with the
        # configs before i - 2, and is used when the state is the same then,
        # when its turn comes, and after its own render.
        self.assertEqual(statuses[:3], ["stale"] * 3)
        self.assertEqual(
            statuses,
            [
                "ok" if states[max(0, i - 2)] == states[i] == states[i + 1] else "stale"
                for i in range(len(configs))
            ],
        )
        self.assertNotEqual(render_pool.shape_env_state(pooled), before)  # pyrefly: ignore[bad-argument-type]
        self.assertEqual(
            render_pool.shape_env_state(pooled),  # pyrefly: ignore[bad-argument-type]
            render_pool.shape_env_state(serial),  # pyrefly: ignore[bad-argument-type]
        )
        # A size equality a render keys the kernel on is such state too: the
        # parent publishes it as a guard fact.
        state = render_pool.shape_env_state(pooled)  # pyrefly: ignore[bad-argument-type]
        pooled.env.keyed_size_equalities.add((sympy.Symbol("s"), sympy.Integer(4)))  # pyrefly: ignore[missing-attribute]
        self.assertNotEqual(render_pool.shape_env_state(pooled), state)  # pyrefly: ignore[bad-argument-type]

    @onlyBackends(["triton"])
    @skipIfTileIR("TileIR renders in the parent")
    def test_sources_of_kernels_with_nested_loops_match_a_batch_in_turn(self) -> None:
        # The two kernels above cover a state change each. These cover the
        # code generation the workers were added for (nested tiles, a
        # reduction loop, several passes over one dimension), with and
        # without static shapes, after a render in the parent, as a search
        # has made by its first batch: whatever a worker's fate, the batch
        # has the sources and the parent the state of a batch rendered in
        # turn, and workers' sources are used in each case.
        for bind in (_bind_matmul, _bind_row_softmax):
            for static_shapes in (True, False):
                with self.subTest(kernel=bind.__name__, static_shapes=static_shapes):
                    serial = bind(static_shapes)
                    pooled = bind(static_shapes)
                    first, *configs = _configs(serial, 7)
                    self.assertEqual(
                        pooled.to_triton_code(first),  # pyrefly: ignore[missing-attribute]
                        serial.to_triton_code(first),  # pyrefly: ignore[missing-attribute]
                    )
                    expected = [serial.to_triton_code(config) for config in configs]  # pyrefly: ignore[missing-attribute]
                    statuses: list[str] = []
                    sources: list[str | None] = []

                    def take(
                        index: int,
                        future: RenderFuture,
                        pooled: object = pooled,
                        configs: list[helion.Config] = configs,
                        statuses: list[str] = statuses,
                        sources: list[str | None] = sources,
                    ) -> None:
                        statuses.append(future.status)
                        sources.append(
                            future.code
                            if future.status == "ok"
                            else pooled.to_triton_code(configs[index])  # pyrefly: ignore[missing-attribute]
                        )

                    render_all(
                        pooled,
                        configs,
                        timeout=120,
                        each=take,
                        shape_state=render_pool.shape_env_state,
                    )
                    self.assertEqual(sources, expected)
                    self.assertLessEqual(set(statuses), {"ok", "stale"})
                    self.assertIn("ok", statuses)
                    self.assertEqual(
                        render_pool.shape_env_state(pooled),  # pyrefly: ignore[bad-argument-type]
                        render_pool.shape_env_state(serial),  # pyrefly: ignore[bad-argument-type]
                    )

    @onlyBackends(["triton"])
    @skipIfTileIR("TileIR renders in the parent")
    def test_worker_that_allocates_a_block_is_not_used(self) -> None:
        # With static shapes too a render can leave state: the
        # tensor-descriptor check allocates a reduction block for a slice of
        # size 1, which the renders after it find in the environment.
        serial = _bind_allocating_a_block()
        pooled = _bind_allocating_a_block()
        configs = [
            helion.Config(block_sizes=[16], indexing="tensor_descriptor"),
            *(helion.Config(block_sizes=[size]) for size in (16, 32, 64, 128)),
        ]
        blocks = len(pooled.env.block_sizes)  # pyrefly: ignore[missing-attribute]
        expected = [serial.to_triton_code(config) for config in configs]  # pyrefly: ignore[missing-attribute]
        statuses: list[str] = []
        sources: list[str | None] = []

        def take(index: int, future: RenderFuture) -> None:
            statuses.append(future.status)
            sources.append(
                future.code
                if future.status == "ok"
                else pooled.to_triton_code(configs[index])  # pyrefly: ignore[missing-attribute]
            )

        render_all(
            pooled,
            configs,
            timeout=120,
            each=take,
            shape_state=render_pool.shape_env_state,
        )
        self.assertEqual(sources, expected)
        # The first worker allocated the block in its own copy; the two
        # forked with it rendered without the block the parent then had.
        self.assertEqual(statuses, ["stale"] * 3 + ["ok"] * 2)
        self.assertEqual(len(pooled.env.block_sizes), blocks + 1)  # pyrefly: ignore[missing-attribute]
        # A mark cleared on a block that exists is such state too.
        state = render_pool.shape_env_state(pooled)  # pyrefly: ignore[bad-argument-type]
        block = pooled.env.block_sizes[-1]  # pyrefly: ignore[missing-attribute]
        block.literal_size = not block.literal_size
        self.assertNotEqual(render_pool.shape_env_state(pooled), state)  # pyrefly: ignore[bad-argument-type]
        block.literal_size = not block.literal_size
        self.assertEqual(
            render_pool.shape_env_state(pooled),  # pyrefly: ignore[bad-argument-type]
            render_pool.shape_env_state(serial),  # pyrefly: ignore[bad-argument-type]
        )


def _bind_gluon(kernel: object, args: tuple[object, ...]) -> object:
    """A binding of its own for ``kernel``'s function on the gluon backend:
    the kernel itself gives one binding for equal arguments, to every test of
    the process."""
    fresh = helion.kernel(kernel.fn, static_shapes=True, backend="gluon")  # pyrefly: ignore[missing-attribute, no-matching-overload]
    return fresh.bind(args)


def _bind_split_k_parts(splits: int) -> object:
    """``split_k_parts`` over 16 blocks: its one dsmem candidate travels in
    clusters of ``splits`` CTAs."""
    x = torch.empty([16, 1024], dtype=torch.bfloat16)
    w4 = torch.empty([16, 8, 64, 128], dtype=torch.bfloat16)
    return _bind_gluon(split_k_parts, (x, w4, torch.zeros([splits, 16, 1024])))


def _render_pooled(
    pooled: object, configs: list[helion.Config]
) -> tuple[list[str], list[str]]:
    """``configs`` rendered by a pool on ``pooled``, the parent rendering
    what a worker gave no source for: the sources and the workers' statuses."""
    statuses: list[str] = []
    sources: list[str] = []

    def take(index: int, future: RenderFuture) -> None:
        statuses.append(future.status)
        if future.status == "ok":
            assert future.code is not None
            sources.append(future.code)
        else:
            sources.append(pooled.to_triton_code(configs[index]))  # pyrefly: ignore[missing-attribute]

    render_all(
        pooled,
        configs,
        timeout=120,
        each=take,
        shape_state=render_pool.shape_env_state,
    )
    return sources, statuses


def _render_futures(pooled: object, configs: list[helion.Config]) -> list[RenderFuture]:
    """The futures of ``configs`` rendered by a pool on ``pooled``, in the
    order of ``configs``."""
    futures: dict[int, RenderFuture] = {}
    render_all(
        pooled,
        configs,
        timeout=120,
        each=futures.__setitem__,
        shape_state=render_pool.shape_env_state,
    )
    return [futures[index] for index in range(len(configs))]


def _render_both(
    serial: object, pooled: object, configs: list[helion.Config]
) -> tuple[list[str], list[str], list[str]]:
    """``configs`` rendered in turn on ``serial`` and then by a pool on
    ``pooled`` (``_render_pooled``): the sources of each, and the workers'
    statuses."""
    expected = [serial.to_triton_code(config) for config in configs]  # pyrefly: ignore[missing-attribute]
    return expected, *_render_pooled(pooled, configs)


@onlyBackends(["triton"])
@skipIfTileIR("the Gluon kernels are bound in the Triton lane")
@skipIfRefEager("Rendering requires compilation, not supported in ref eager mode")
@pytest.mark.skipif(not gluon_api_available(), reason="needs Triton's Gluon API")
class TestGluonRenderWorkerSources(TestCase):
    """Gluon source for a modeled sm100 target (``gluon_cpu_codegen``), which
    the forked workers inherit; CUDA is hidden as in ``_cpu_codegen``."""

    def setUp(self) -> None:
        super().setUp()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(gluon_cpu_codegen())
        stack.enter_context(patch("torch.cuda.is_available", return_value=False))

    def test_backend_takes_the_sources_of_its_workers(self) -> None:
        backend = _bind_split_k_parts(2).env.backend  # pyrefly: ignore[missing-attribute]
        self.assertEqual(backend.name, "gluon")
        self.assertTrue(backend.supports_parallel_render())
        self.assertFalse(backend.render_registers_specializations())
        # A backend derived from Gluon's has to say so for its own hooks.
        plugin = type("PluginBackend", (type(backend),), {})()
        self.assertFalse(plugin.supports_parallel_render())
        self.assertTrue(plugin.render_registers_specializations())

    def test_sources_match_a_batch_in_turn(self) -> None:
        # A single matmul and a two-root megakernel, each with its ring
        # (producer and MMA partitions, the software pipeline) and without:
        # the batch has the sources, and the parent the state, of a batch
        # rendered in turn, and every source is a worker's.
        bf16 = torch.bfloat16
        mm_args = (torch.empty(256, 256, dtype=bf16), torch.empty(256, 256, dtype=bf16))
        wx_args = (
            torch.empty(64, 1024, dtype=bf16),
            torch.empty(1024, 1024, dtype=bf16),
        )
        for kernel, args, ring in (
            (
                dot_mm,
                mm_args,
                lambda bound: {**GLUON_RING_CONFIG, "block_sizes": [64, 64, 64]},
            ),
            (scale_then_wx, wx_args, gluon_tail_ring_config),
        ):
            with self.subTest(kernel=kernel.name):
                serial = _bind_gluon(kernel, args)
                pooled = _bind_gluon(kernel, args)
                self.assertIsNot(serial, pooled)
                base = ring(serial)
                configs = [
                    helion.Config(**base),  # pyrefly: ignore[bad-argument-type]
                    helion.Config(**{**base, "num_warps": 8}),  # pyrefly: ignore[bad-argument-type]
                    helion.Config(**{**base, "num_stages": 3}),  # pyrefly: ignore[bad-argument-type]
                    helion.Config(**{**base, "num_stages": 1}),  # pyrefly: ignore[bad-argument-type]
                    serial.config_spec.default_config(),
                ]
                expected, sources, statuses = _render_both(serial, pooled, configs)
                self.assertEqual(sources, expected)
                self.assertEqual(statuses, ["ok"] * len(configs))
                self.assertEqual(len(set(expected)), len(configs))
                self.assertIn("ring_put(", expected[0])
                self.assertNotIn("ring_put(", expected[-1])
                self.assertEqual(
                    render_pool.shape_env_state(pooled),  # pyrefly: ignore[bad-argument-type]
                    render_pool.shape_env_state(serial),  # pyrefly: ignore[bad-argument-type]
                )

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_row_gathers_render_in_a_worker(self) -> None:
        # ``t[rows[:, None], columns[None, :]]`` under tensor-descriptor
        # indexing is a TMA gather, whose lowering drops the unit dim of the
        # column index. ``columns[0]`` there, on a fake CUDA tensor, reaches
        # CUDA, which a child forked after the parent initialized it cannot
        # (``select`` does not). That line itself is caught in any process by
        # ``forbid_fake_cuda_indexing_in_codegen``, which ``setUp`` enters and
        # which fails the render in turn before a worker starts. What this
        # checks is the workers of a process that has initialized CUDA, as a
        # searching process has and this one has (importing the Gluon test
        # kernels does, where there is a device): they give the sources of
        # the batch in turn.
        self.assertTrue(
            torch.cuda.is_initialized(),
            "the workers must be forked from a process that initialized CUDA",
        )
        bf16 = torch.bfloat16
        args = (
            torch.empty([4096, 192], dtype=bf16),
            torch.empty([6, 128], dtype=torch.int32),
            torch.empty([6, 16, 192], dtype=bf16),
        )
        serial = _bind_gluon(gathered_attention, args)
        pooled = _bind_gluon(gathered_attention, args)
        indexing = [
            "tensor_descriptor" if fact.tensor_name == "cache" else "pointer"
            for fact in serial.config_spec.memory_op_facts  # pyrefly: ignore[missing-attribute]
        ]
        configs = [
            helion.Config(block_sizes=[], num_warps=warps, indexing=indexing)  # pyrefly: ignore[bad-argument-type]
            for warps in (4, 8)
        ]
        expected, sources, statuses = _render_both(serial, pooled, configs)
        self.assertEqual(expected[0].count("tl.gather_tensor_descriptor("), 2)
        self.assertEqual(statuses, ["ok"] * len(configs))
        self.assertEqual(sources, expected)

    def test_workers_answer_for_the_cluster_capacity_as_the_parent(self) -> None:
        # A dsmem transport asks the driver how many SMs its clusters keep
        # resident, and a refusal (a RuntimeError) makes the config invalid
        # (``DsmemRefusal``). A forked worker cannot ask: torch's refusal to
        # initialize CUDA there is a RuntimeError too, so without the
        # parent's answers the worker would refuse every dsmem config.
        parent = os.getpid()
        probe_failures = [0]

        def capacity(index: int, cluster_size: int) -> int:
            if os.getpid() != parent:
                raise RuntimeError("Cannot re-initialize CUDA in forked subprocess")
            if cluster_size == 4:
                raise launcher.ClusterQueryRefused(
                    "CUDA cluster occupancy query failed: modeled"
                )
            if probe_failures[0]:
                probe_failures[0] -= 1
                raise RuntimeError("unable to load a probe kernel: modeled")
            return 148 // cluster_size * cluster_size

        ring = {**GLUON_RING_CONFIG, "num_warps": 4, "cross_loop_pipeline": "static"}
        configs = [
            helion.Config(**ring, cross_loop_dsmem=[True]),  # pyrefly: ignore[bad-argument-type]
            helion.Config(**ring),  # pyrefly: ignore[bad-argument-type]
            helion.Config(**{**ring, "num_warps": 8}, cross_loop_dsmem=[True]),  # pyrefly: ignore[bad-argument-type]
        ]
        # (in place of the query that ``gluon_cpu_codegen`` models)
        with patch.object(launcher, "_cluster_capacity", capacity):
            # Clusters of two, which the device launches: the workers give
            # the sources of the parent, with the transport.
            serial = _bind_split_k_parts(2)
            pooled = _bind_split_k_parts(2)
            self.assertEqual(serial.config_spec.cross_loop_dsmem.length, 1)  # pyrefly: ignore[missing-attribute]
            expected, sources, statuses = _render_both(serial, pooled, configs)
            self.assertEqual(sources, expected)
            self.assertEqual(statuses, ["ok"] * len(configs))
            self.assertIn("cluster_send(", expected[0])
            self.assertNotIn("cluster_send(", expected[1])
            # Without the parent's answers the workers of the dsmem configs
            # fail on torch's refusal, taken for the device's.
            pooled = _bind_split_k_parts(2)
            with patch.object(
                type(pooled.env.backend),  # pyrefly: ignore[missing-attribute]
                "render_worker_setup",
                return_value=None,
            ):
                futures = _render_futures(pooled, configs)
            self.assertEqual(
                [future.status for future in futures], ["error", "ok", "error"]
            )
            for future in (futures[0], futures[2]):
                self.assertIn("DsmemRefusal", str(future.error))
                self.assertIn("Cannot re-initialize CUDA", str(future.error))
            # Clusters of four, which the device refuses: the workers of the
            # dsmem configs refuse them with the device's answer, as the
            # parent does.
            serial = _bind_split_k_parts(4)
            pooled = _bind_split_k_parts(4)
            for bound in (serial, pooled):
                with self.assertRaisesRegex(DsmemRefusal, "modeled"):
                    bound.to_triton_code(configs[0])  # pyrefly: ignore[missing-attribute]
            futures = _render_futures(pooled, configs)
            self.assertEqual(
                [future.status for future in futures], ["error", "ok", "error"]
            )
            for future in (futures[0], futures[2]):
                self.assertIn("DsmemRefusal", str(future.error))
                self.assertIn("occupancy query failed: modeled", str(future.error))
            self.assertEqual(futures[1].code, serial.to_triton_code(configs[1]))  # pyrefly: ignore[missing-attribute]
            # A capacity the parent did not capture fails the worker, whose
            # config the parent then renders: never another config's source.
            serial = _bind_split_k_parts(2)
            pooled = _bind_split_k_parts(2)
            with patch.object(launcher, "capture_cluster_capacities", return_value={}):
                expected, sources, statuses = _render_both(serial, pooled, configs)
            self.assertEqual(sources, expected)
            self.assertEqual(statuses, ["error", "ok", "error"])
            # So is a query that failed for the capture without the device
            # refusing the size (the probe kernel did not load, once): the
            # failure is not handed to the batch's workers as the answer.
            serial = _bind_split_k_parts(2)
            pooled = _bind_split_k_parts(2)
            expected = [serial.to_triton_code(config) for config in configs]  # pyrefly: ignore[missing-attribute]
            self.assertIn("cluster_send(", expected[0])
            probe_failures[0] = 1
            sources, statuses = _render_pooled(pooled, configs)
            self.assertEqual(probe_failures[0], 0)
            self.assertEqual(sources, expected)
            self.assertEqual(statuses, ["error", "ok", "error"])

    def test_failed_setup_is_reported_and_renders_in_the_parent(self) -> None:
        pooled = _bind_split_k_parts(2)
        ring = {**GLUON_RING_CONFIG, "num_warps": 4, "cross_loop_pipeline": "static"}
        configs = [helion.Config(**ring), helion.Config(**{**ring, "num_warps": 8})]  # pyrefly: ignore[bad-argument-type]
        warnings: list[str] = []
        with (
            patch.object(
                type(pooled.env.backend),  # pyrefly: ignore[missing-attribute]
                "render_worker_setup",
                side_effect=ValueError("modeled"),
            ),
            patch.object(
                AutotuningLogger,
                "warning",
                lambda log, message: warnings.append(message),
            ),
        ):
            sources, statuses = _render_pooled(pooled, configs)
        self.assertEqual(statuses, ["unavailable", "unavailable"])
        self.assertEqual(len(set(sources)), 2)
        self.assertEqual(
            warnings,
            [
                (
                    "Could not prepare the render workers (ValueError: modeled); "
                    "rendering autotune candidates in-process."
                )
            ],
        )

    def test_worker_source_imports_the_prefetch_code_hook_of_its_render(self) -> None:
        # A ring's render moves the code prefetches into the MMA partition as
        # inline assembly, and imports the module whose compiler hook defines
        # what the assembly calls. A worker's import stays in the worker:
        # the source's own import has the searching process install the
        # hook when it loads the source.
        module = "helion.runtime.triton.prefetch_code"

        @helion.kernel(static_shapes=True, backend="gluon")
        def scale_prefetch_wx(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n = w.size(0)
            y = torch.empty_like(x)
            out = torch.empty([n, m], dtype=torch.float32, device=x.device)
            for tile_r, tile_c in hl.tile([m, k]):
                y[tile_r, tile_c] = x[tile_r, tile_c] * 2
            hl.prefetch_code()
            for tile_n, tile_m in hl.tile([n, m]):
                acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(w[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
                out[tile_n, tile_m] = acc
            return out

        bf16 = torch.bfloat16
        bound = scale_prefetch_wx.bind(
            (torch.empty(64, 1024, dtype=bf16), torch.empty(1024, 1024, dtype=bf16))
        )
        configs = [helion.Config(**gluon_tail_ring_config(bound))] * 2  # pyrefly: ignore[bad-argument-type]
        futures: list[RenderFuture] = []
        # The workers start without the module, as in a process whose first
        # render of such a ring is a worker's.
        with patch.dict(sys.modules):
            sys.modules.pop(module, None)
            render_all(
                bound,
                configs,
                timeout=120,
                each=lambda index, future: futures.append(future),
            )
            self.assertNotIn(module, sys.modules)
        for future in futures:
            self.assertEqual(future.status, "ok")
            assert future.code is not None
            self.assertIn("helion_prefetch_code_fn", future.code)
            self.assertIn(
                "from helion.runtime.triton import prefetch_code as "
                "helion_prefetch_code",
                future.code.splitlines(),
            )
            self.assertIsNone(future.record)


@onlyBackends(["triton"])
class TestClusterCapacityCapture(TestCase):
    """The launcher's query itself, with a model of the driver
    (``gluon_cpu_codegen`` puts a model in the query's place)."""

    def test_only_an_invalid_cluster_size_is_the_devices_refusal(self) -> None:
        # The capture hands a refusal to every worker of the batch, so only
        # the driver's "invalid cluster size" is one: another error of the
        # occupancy query stays a plain RuntimeError, which is not captured.
        codes = SimpleNamespace(
            CUDA_SUCCESS=0, CUDA_ERROR_INVALID_CLUSTER_SIZE=912, CUDA_ERROR_UNKNOWN=999
        )
        answer = [(codes.CUDA_SUCCESS, 74)]
        driver = SimpleNamespace(
            CUresult=codes,
            cuOccupancyMaxActiveClusters=lambda function, config: answer[0],
        )
        query = launcher._cluster_capacity.__wrapped__
        with (
            patch.object(launcher, "_cuda_driver", return_value=driver),
            patch.object(
                launcher, "_empty_function", return_value=contextlib.nullcontext()
            ),
            patch.object(launcher, "_cluster_launch_config", return_value=None),
            patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(shared_memory_per_block_optin=232448),
            ),
        ):
            self.assertEqual(query(0, 2), 148)
            answer[0] = (codes.CUDA_ERROR_INVALID_CLUSTER_SIZE, 0)
            with self.assertRaises(launcher.ClusterQueryRefused):
                query(0, 2)
            answer[0] = (codes.CUDA_ERROR_UNKNOWN, 0)
            with self.assertRaises(RuntimeError) as raised:
                query(0, 2)
            self.assertNotIsInstance(raised.exception, launcher.ClusterQueryRefused)
            with patch.object(launcher, "_cluster_capacity", query):
                self.assertEqual(
                    launcher.capture_cluster_capacities(torch.device("cuda", 0)), {}
                )
                answer[0] = (codes.CUDA_ERROR_INVALID_CLUSTER_SIZE, 0)
                captured = launcher.capture_cluster_capacities(torch.device("cuda", 0))
            self.assertEqual(sorted(captured), [(0, size) for size in range(2, 9)])
            self.assertEqual(len(set(captured.values())), 1)
            self.assertIsInstance(captured[0, 2], str)
