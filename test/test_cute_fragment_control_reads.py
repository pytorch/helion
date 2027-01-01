"""CTA control reads must finish before another warp may reuse their storage."""

from __future__ import annotations

import ast

import numpy as np
import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import kernel_body
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_fragment_simulator import simulate_independent_fragment
from helion._testing.cute_register_kernels import LANES
from helion._testing.cute_register_kernels import THREADS
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _conditional_scan(
    x: torch.Tensor,
    control: torch.Tensor,
    tail: torch.Tensor,
    work: torch.Tensor,
    repeat: hl.constexpr,
):
    for i in hl.grid(3):
        if repeat:
            for _j in hl.grid(control[i]):
                work[i, :] = torch.cumsum(x[i, :] + 1, dim=0)
        else:
            if control[i]:
                work[i, :] = torch.cumsum(x[i, :] + 1, dim=0)
        tail[i] = control[(i + 1) % 3]
    return tail, work


@pytest.mark.parametrize("repeat", [False, True], ids=["branch", "zero-trip"])
def test_shared_control_read_finishes_before_reuse(repeat: bool) -> None:
    # A readonly, uniformly addressed loop bound stays in a register. Make the
    # control storage writable via a distinct view so this fixture exercises
    # the shared publication and its barrier on both control-flow paths.
    storage = torch.zeros(4, dtype=torch.int32 if repeat else torch.bool)
    control = storage[:3]
    tail = storage[1:]
    x = torch.ones((3, 32))
    with mock_cuda_unavailable():
        bound = cpu_bind(
            _conditional_scan,
            (x, control, tail, torch.empty_like(x), repeat),
        )
        code = bound.to_code(helion.Config(block_sizes=[]), output_origin_lines=False)
    (kernel,) = [
        n for n in ast.parse(kernel_body(code)).body if isinstance(n, ast.FunctionDef)
    ]
    (branch,) = [
        stmt
        for stmt in kernel.body
        if isinstance(stmt, ast.For if repeat else ast.If)
        and "x.iterator" in ast.unparse(stmt)
    ]
    assert isinstance(branch, (ast.If, ast.For))
    header = branch.iter if isinstance(branch, ast.For) else branch.test
    before = kernel.body[: kernel.body.index(branch)]
    after = kernel.body[kernel.body.index(branch) + 1 :]

    # Identify the two physical publications from the input, without naming
    # the allocation. They reuse one shared cell across the skipped region.
    def published_cell(stmts: list[ast.stmt]) -> str:
        (loading,) = [stmt for stmt in stmts if "control.iterator" in ast.unparse(stmt)]
        (cell,) = [
            a.targets[0]
            for a in ast.walk(loading)
            if isinstance(a, ast.Assign) and isinstance(a.targets[0], ast.Subscript)
        ]
        return ast.unparse(cell)

    cell = published_cell(before)
    assert cell == published_cell(after)
    ((load_index, local),) = [
        (i, a.targets[0].id)
        for i, a in enumerate(before)
        if isinstance(a, ast.Assign)
        and isinstance(a.targets[0], ast.Name)
        and any(
            isinstance(n, ast.Subscript) and ast.unparse(n) == cell
            for n in ast.walk(a.value)
        )
    ]
    assert any(isinstance(n, ast.Name) and n.id == local for n in ast.walk(header))
    assert not any(isinstance(n, ast.Subscript) for n in ast.walk(header))
    assert any(
        ast.unparse(stmt) == "cute.arch.sync_threads()"
        for stmt in before[load_index + 1 :]
    )


def test_multidimensional_fragment_header_uses_its_outer_tile():
    @helion.kernel(backend="cute", static_shapes=True)
    def scan(x, out):
        width = hl.register_block_size(4)
        for outer in hl.tile(4, 8, block_size=width):
            for rows, cols in hl.tile([4, outer.end], block_size=[width, 4]):
                out[rows, cols] = torch.cumsum(x[rows, cols] + 1, dim=1)

    x = torch.ones((4, 8), dtype=torch.int64)
    out = torch.full_like(x, -73)
    with mock_cuda_unavailable():
        source = cpu_bind(scan, (x, out)).to_code(
            helion.Config(block_sizes=[4]), output_origin_lines=False
        )
    simulate_independent_fragment(source, {"x": x}, {"out": out}, 1)
    expected = (2 * torch.arange(1, 5)).repeat(4, 2)
    torch.testing.assert_close(out, expected)


def test_fragment_loop_preserves_the_configured_int64_induction_value():
    @helion.kernel(backend="cute", static_shapes=True, index_dtype=torch.int64)
    def scan(x, lo, out):
        for row in hl.grid(1):
            begin = lo[row]
            for i in hl.grid(begin, begin + 1):
                out[row, :] = torch.cumsum(x[row, :] + i, dim=0)

    x = torch.zeros((1, 4), dtype=torch.int64)
    lo = torch.tensor([2**32])
    out = torch.full_like(x, -73)
    with mock_cuda_unavailable():
        source = cpu_bind(scan, (x, lo, out)).to_code(
            helion.Config(block_sizes=[]), output_origin_lines=False
        )
    simulate_independent_fragment(
        source, {"x": x, "lo": lo}, {"out": out}, 1, int32=np.int32, int64=np.int64
    )
    torch.testing.assert_close(out, (2**32 * torch.arange(1, 5)).reshape(1, 4))


def _a_length_for_each_element(x, lengths, out):
    for row in hl.grid(4):
        for col in hl.tile(8):
            value = x[row, col]
            for _ in hl.grid(lengths[col]):
                value = value + 1
            out[row, col] = value + x[row, :].sum(-1)


def _a_begin_for_each_element(x, lengths, out):
    for row in hl.grid(4):
        for col in hl.tile(8):
            value = x[row, col]
            for _ in hl.grid(lengths[col], 4):
                value = value + 1
            out[row, col] = value + x[row, :].sum(-1)


def _a_tile_for_each_element(x, lengths, out):
    for row in hl.grid(4):
        for col in hl.tile(8):
            value = x[row, col]
            for part in hl.tile(lengths[col], block_size=2):
                value = value + part.index.sum(-1)
            out[row, col] = value + x[row, :].sum(-1)


def _a_tile_for_the_row(x, lengths, out):
    for row in hl.grid(4):
        for col in hl.tile(8):
            value = x[row, col]
            for part in hl.tile(lengths[row], block_size=2):
                value = value + part.index.sum(-1)
            out[row, col] = value + x[row, :].sum(-1)


def _values(source, x, lengths, *, fragment: bool) -> torch.Tensor:
    """What the kernel stores.  It is a computed fragment where each tile has one element,
    or one length for all of them."""
    out = torch.zeros(4, 8)
    if fragment:
        inputs = {"x": x, "lengths": lengths}
        simulate_independent_fragment(source, inputs, {"out": out}, 32)
    else:
        execute_thread_program(source, (x, lengths, out))
    return out


@pytest.mark.parametrize("block_size", [8, 4, 1])
@pytest.mark.parametrize(
    "kernel", [_a_length_for_each_element, _a_begin_for_each_element]
)
def test_a_loop_of_another_length_for_each_element(kernel, block_size: int) -> None:
    """A computed fragment has one loop for all elements of a tile, and ended in an
    ``AssertionError``.  Such a tile is none now, so that each thread runs its own loop."""
    x = torch.arange(32.0).reshape(4, 8)
    lengths = torch.tensor([0, 3, 1, 2, 4, 0, 4, 1], dtype=torch.int32)
    with mock_cuda_unavailable():
        bound = cpu_bind(helion.kernel(kernel, backend="cute"), (x, lengths, x.clone()))
        code = bound.to_code(helion.Config(block_sizes=[block_size]))
    rounds = lengths if kernel is _a_length_for_each_element else 4 - lengths
    got = _values(code, x, lengths, fragment=block_size == 1)
    assert torch.equal(got, x + rounds + x.sum(-1, keepdim=True))


def _a_length_in_a_tile_of_any_width(x, lengths, out, width: int):
    for row in hl.grid(4):
        for col in hl.tile(8, block_size=width):
            value = x[row, col]
            for _ in hl.grid(lengths[col]):
                value = value + 1
            out[row, col] = value + x[row, :].sum(-1)


def test_a_tile_whose_width_the_launch_knows_is_no_fragment() -> None:
    """Its elements cannot be counted, and a fragment needs their number."""
    x = torch.arange(32.0).reshape(4, 8)
    lengths = torch.tensor([0, 3, 1, 2, 4, 0, 4, 1], dtype=torch.int32)
    out = torch.zeros(4, 8)
    kernel = helion.kernel(_a_length_in_a_tile_of_any_width, backend="cute")
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (x, lengths, out, 4))
        one_thread = [1] * len(bound.config_spec.num_threads)
        code = bound.to_code(helion.Config(num_threads=one_thread))
    execute_thread_program(code, (x, lengths, out, 4))
    assert torch.equal(out, x + lengths + x.sum(-1, keepdim=True))


def _sweeps_for_each_column(x, rows, lengths, out):
    for col in hl.tile(8):
        state = x[:, col]
        for t in hl.grid(4):
            total = (state * rows[t, :][:, None]).sum(0)
            state = state + rows[t, :][:, None] * total[None, :]
            for _ in hl.grid(lengths[col]):
                state = state * 2
            out[t, col] = (state * rows[t, :][:, None]).sum(0)


def test_registers_hold_no_loop_of_another_length_for_each_element() -> None:
    """With the registers of the threads as the storage the root has to be a fragment."""
    args = (
        torch.ones(64, 8),
        torch.ones(4, 64),
        torch.ones(8, dtype=torch.int32),
        torch.ones(4, 8),
    )
    kernel = helion.kernel(_sweeps_for_each_column, backend="cute", static_shapes=True)
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        fields = {**bound.config_spec.default_config().config, "block_sizes": [8]}
        config = helion.Config.from_dict({**fields, LANES: 16, THREADS: 32})
        with pytest.raises(helion.exc.BackendUnsupported, match="between the elements"):
            bound.to_code(config)


@pytest.mark.parametrize(
    ("kernel", "block_size"), [(_a_tile_for_each_element, 1), (_a_tile_for_the_row, 8)]
)
def test_a_tile_of_a_loaded_length(kernel, block_size: int) -> None:
    """``part`` has no size: with ``hl.tile(8, block_size=2)`` its block has the eight.
    The values that a root holds were asked for it, and the kernel did not bind."""
    x = torch.arange(32.0).reshape(4, 8)
    lengths = torch.tensor([0, 3, 1, 2, 4, 0, 6, 5], dtype=torch.int32)
    with mock_cuda_unavailable():
        bound = cpu_bind(helion.kernel(kernel, backend="cute"), (x, lengths, x.clone()))
        code = bound.to_code(helion.Config(block_sizes=[block_size]))
    indices = lengths * (lengths - 1) // 2  # 0 + 1 + ... + (length - 1)
    if kernel is _a_tile_for_the_row:
        indices = indices[:4, None]
    got = _values(code, x, lengths, fragment=True)
    assert torch.equal(got, x + indices + x.sum(-1, keepdim=True))


@pytest.mark.parametrize("length", [64, 8192])
def test_a_reduced_tile_counts_its_own_elements(length: int) -> None:
    """The registers that a sum over the tile ``part`` needs are those of its two
    elements, however long the loop over the tiles is.  With the 8192 the root counted as
    one that no thread's registers can hold."""

    @helion.kernel(backend="cute", static_shapes=True)
    def steps(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        for row in hl.grid(4):
            v = x[row, :]
            for part in hl.tile(w.size(0), block_size=2):
                scale = (w[part, :] * v[None, :]).sum(-1)
                v = v + scale.sum(0) * v
            out[row, :] = v

    args = torch.ones(4, 32), torch.ones(length, 32), torch.ones(4, 32)
    with mock_cuda_unavailable():
        bound = cpu_bind(steps, args)
    # In bytes: the 2 * 32 elements of ``w``, the 2 of ``scale``, their sum and the row.
    # None has a tile whose width a config picks.
    values = bound.config_spec.cute_fragment_register_values
    assert values == ((256, ()), (8, ()), (4, ()), (128, ()))


def test_a_reduced_tile_of_a_tunable_width_counts_its_loop() -> None:
    """A config can give ``part`` all 64 rows."""

    @helion.kernel(backend="cute", static_shapes=True)
    def steps(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        half = hl.register_block_size(1, 32)
        for row in hl.grid(4):
            v = x[row, :]
            for part in hl.tile(w.size(0), block_size=2 * half):
                scale = (w[part, :] * v[None, :]).sum(-1)
                v = v + scale.sum(0) * v
            out[row, :] = v

    args = torch.ones(4, 32), torch.ones(64, 32), torch.ones(4, 32)
    with mock_cuda_unavailable():
        bound = cpu_bind(steps, args)
    values = bound.config_spec.cute_fragment_register_values
    assert values == ((8192, ()), (256, ()), (4, ()), (128, ()))
    # ``half`` has no size of its own, which the starting configs asked for.
    with gb300_target(), forbid_cuda_work():
        spec = steps._bind_isolated(args).config_spec
    assert any(
        seed.config.get("cute_fragment_register_lanes") == -1
        for seed in spec.compiler_seed_configs
    )
