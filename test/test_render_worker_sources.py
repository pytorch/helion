"""The sources a render pool hands out for a batch are those of the batch
rendered in turn: a worker whose render left state behind, or was forked
before the parent's state moved, is not used. Source and compiler state
only, on kernels bound on CPU."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import sympy
import torch

import helion
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.render_workers import render_all
from helion.autotuner import render_pool
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import _SearchedCases
from helion.autotuner.benchmark_provider import _searching_for
import helion.language as hl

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

    @skipIfTileIR("TileIR renders in the parent")
    def test_a_worker_says_whether_its_source_serves_the_arguments(self) -> None:
        """``bias`` has one element at the bind, and that is what the code reads for every
        row. A search with more of them timed this code, as a worker cannot publish the
        key that says so."""
        x = torch.randn([256])
        # (``cpu_bind`` makes one that the kernel does not cache.)
        kernel = _bind_resolving_a_size().kernel  # pyrefly: ignore[missing-attribute]
        bound = kernel.bind((x, torch.randn([1])))
        facts = len(bound._guarded_input_facts())  # pyrefly: ignore[missing-attribute]
        same, longer = (x, torch.randn([1])), (x, torch.randn([256]))
        for search_args, cached, serves in (
            ([same], True, True),
            ([longer], True, False),
            # (Each shape of a search over several.)
            ([same, longer], True, False),
            # A search never leaves a binding that the kernel does not cache.
            ([longer], False, True),
            ([], True, True),
        ):
            with (
                self.subTest(shapes=len(search_args), cached=cached, serves=serves),
                patch.object(bound, "_cache_managed", cached),
            ):
                taken: list[RenderFuture] = []
                render_all(
                    bound,
                    _configs(bound, 2),
                    timeout=120,
                    each=lambda index, future, taken=taken: taken.append(future),
                    search_args=search_args,
                )
                self.assertEqual(
                    [(future.status, future.serves) for future in taken],
                    [("ok", serves)] * 2,
                )
        self.assertEqual(len(bound._guarded_input_facts()), facts)  # pyrefly: ignore[missing-attribute]

    @skipIfTileIR("TileIR renders in the parent")
    def test_a_search_asks_its_workers_for_each_shape_of_the_binding(self) -> None:
        """The later shapes launch the sources that the batch of the first one loaded."""
        bound = _bind_resolving_a_size()
        args, longer, other = (
            (torch.randn([256]), torch.randn([rows])) for rows in (1, 256, 256)
        )
        cases = [(bound, args), (bound, longer), (Mock(), other)]
        configs = _configs(bound, 2)
        provider = object.__new__(LocalBenchmarkProvider)
        provider.kernel, provider.args, provider.log = bound, args, Mock()  # pyrefly: ignore[bad-assignment]
        provider.settings = bound.settings  # pyrefly: ignore[missing-attribute]
        provider.config_spec = bound.config_spec  # pyrefly: ignore[missing-attribute]
        provider._cuda_facts, provider._longest_render_seconds = Mock(), 0.0
        with (
            patch.object(provider, "_render_pool_enabled", return_value=True),
            patch.object(provider, "_render_jobs", return_value=2),
            patch.object(provider, "_next_precompile_result_path", return_value=""),
        ):
            for searched, asked in (
                (_SearchedCases(bound.kernel, cases, 0), [args, longer]),  # pyrefly: ignore[missing-attribute]
                # (Inductor's lowering, which goes on whatever a source says.)
                (_SearchedCases(bound.kernel, cases, 0, stays=True), []),  # pyrefly: ignore[missing-attribute]
                (None, []),
            ):
                with _searching_for(searched):
                    pool = provider._render_ahead(configs)
                assert pool is not None
                pool.close()
                self.assertEqual(list(map(id, pool.search_args)), list(map(id, asked)))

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
