"""The sources a render pool hands out for a batch are those of the batch
rendered in turn: a worker whose render left state behind, or was forked
before the parent's state moved, is not used. Source and compiler state
only, on kernels bound on CPU."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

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
from helion._testing.render_workers import render_all
from helion.autotuner import render_pool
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
    forked worker inherits; Triton needs none."""
    if helion.Settings().backend == "cute":
        with cpu_target():
            yield
    else:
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
