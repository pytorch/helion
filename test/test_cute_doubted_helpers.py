"""FP32 ``torch.fmax`` and ``torch.fmin`` and the exact GELU beside a row's sum on CuTe.

The split may rely on a helper's purity when the range or the sum masks
the lanes past a static row. Unproven indices still need a separate check
in CuteRegeneration.run."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from torch.nn.functional import gelu

import helion
from helion._compiler.cute.kernel_generators import CuteRegeneration
from helion._testing import cpu_render_target
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

if TYPE_CHECKING:
    import ast
    from collections.abc import Callable

    from helion._compiler.host_function import HostFunction
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_SPLITS, _ROWS, _WIDTH = 34, 3, 34
_APART = 64  # elements of ``flat`` from one row to the next


def _applied(function: str, value: torch.Tensor) -> torch.Tensor:
    if function == "gelu":
        return gelu(value)
    combine = {"fmax": torch.fmax, "fmin": torch.fmin, "maximum": torch.maximum}
    return combine[function](value, 0.5 * value)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _beside_a_sum(
    x: torch.Tensor,
    flat: torch.Tensor,
    out: torch.Tensor,
    partial: torch.Tensor,
    at: str,
    function: str,
) -> None:
    """A column sum of a function of the row beside the row's own sum.  The row is a slice
    of ``x`` or stands ``at`` an index of ``flat``."""
    splits, rows, width = x.shape
    for s in hl.tile(splits):
        acc = hl.zeros([s, width], dtype=torch.float32)
        for r in hl.tile(rows):
            row = r.index[None, :, None] + rows * s.index[:, None, None]
            if at == "rising":
                v = flat[hl.arange(width) + _APART * row]
            elif at == "falling":
                v = flat[width - 1 - hl.arange(width) + _APART * row]
            elif at == "one address":
                v = flat[(_APART * row).expand(s.block_size, r.block_size, width)]
            else:
                v = x[s, r, :]
            z = v - v.sum(-1, keepdim=True)
            if at == "stored":
                line = r.index[None, None, :] + rows * s.index[None, :, None]
                column = hl.arange(width).unsqueeze(1).unsqueeze(2)
                flat[splits * rows * column + line] = z.permute(2, 0, 1)
            else:
                out[s, r, :] = z
            acc = acc + _applied(function, v).sum(1)
        partial[s, :] = acc


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _on_a_sum_behind_a_guard(
    flat: torch.Tensor, flag: torch.Tensor, out: torch.Tensor, function: str
) -> None:
    for tile in hl.tile(out.size(0)):
        if flag[0] == 0:
            out[tile] = 0.0
        else:
            v = flat[hl.arange(48) + _APART * tile.index[:, None]]
            out[tile] = _applied(function, v.sum(-1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _behind_a_store_to_one_element(
    x: torch.Tensor, flat: torch.Tensor, out: torch.Tensor, function: str
) -> None:
    for tile in hl.tile(out.size(0)):
        total = flat[16 * tile.begin + hl.arange(16)].sum(-1)
        out[tile] = x[tile] * 2
        out[tile.begin] = total
        out[tile] = _applied(function, x[tile]) + 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _beside_a_wide_row(
    x: torch.Tensor, y: torch.Tensor, sums: torch.Tensor, doubled: torch.Tensor
) -> None:
    for tile in hl.tile(x.size(0), block_size=4):
        first = _applied("fmax", y[tile, 0])
        sums[tile] = x[tile, :].sum(-1) + first
        doubled[tile, :] = y[tile, hl.arange(32)] * 2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _in_a_phase_of_its_own(
    x: torch.Tensor, flat: torch.Tensor, out: torch.Tensor, function: str
) -> None:
    for tile in hl.tile(out.size(0)):
        total = flat[16 * tile.begin + hl.arange(16)].sum(-1)
        out[tile] = x[tile] * 2
        out[tile.begin] = total
        out[tile] = _applied(function, x[tile]) + 1
    hl.barrier()
    for tile in hl.tile(out.size(0)):
        x[tile] = out[tile]


def _render_beside_a_sum(at: str, function: str, schedule: str = "scalar") -> str:
    """The 34 values of a row on 64 lanes, or staged on 32 threads, of which two keep two
    values.  Four splits a tile, of which the last one has two, or staged one."""
    x = torch.empty(_SPLITS, _ROWS, _WIDTH)
    flat = torch.empty(_SPLITS * _ROWS * _APART)
    args = x, flat, torch.empty_like(x), torch.empty(_SPLITS, _WIDTH), at, function
    staged = schedule != "scalar"
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_beside_a_sum, args)
        config = _on_the_row(bound, 32, 1 if staged else 2)
        config["block_sizes"] = [1 if staged else 4, 1]
        if bound.config_spec.cute_resident_reduction_blocks:
            config["cute_reduction_schedule"] = schedule
        return bound.to_code(helion.Config(**config))  # type: ignore[arg-type]


def _on_the_row(bound: BoundKernel, threads: int, lanes: int) -> dict[str, object]:
    spec = bound.config_spec
    row = set(spec.reduction_block_ids)
    return {
        "block_sizes": [4] * len(spec.block_sizes),
        "num_threads": [
            threads if row & {*item.block_ids} else 1 for item in spec.num_threads
        ],
        "cute_vector_widths": [
            lanes if row & {*item.block_ids} else 1 for item in spec.cute_vector_widths
        ],
    }


@pytest.mark.parametrize(
    ("at", "function"),
    [
        # The row's sum would add what the other 30 lanes load behind the row, ...
        ("rising", "fmax"),
        ("rising", "fmin"),
        ("rising", "gelu"),
        # ... ahead of it, for the first row ahead of ``flat``, ...
        ("falling", "gelu"),
        # ... or the one element of the row again.
        ("one address", "fmax"),
        # They would store 30 columns more, behind the 3,468 elements that eager writes.
        ("stored", "fmin"),
    ],
)
def test_a_row_at_a_static_index_keeps_its_mask(at: str, function: str) -> None:
    code = _render_beside_a_sum(at, function)
    assert "sum_1_lane_acc" in code
    if at == "stored":
        assert re.search(r"if mask_1 and mask_0:\s+\(flat\.iterator", code), code
    elif at == "one address":
        assert "cutlass.Float32(v) if mask_0 and mask_1 else" in code
    else:
        loads = [line for line in code.splitlines() if "flat.iterator" in line]
        assert loads and all("mask_1" in line for line in loads), code


def test_static_row_and_column_sums_exclude_padding() -> None:
    # Strided outputs keep the stores scalar. The row still needs two
    # passes on 32 threads, with just two live columns in the second.
    x = torch.empty(_SPLITS, _ROWS, _WIDTH)
    flat = torch.arange(_SPLITS * _ROWS * _APART, dtype=x.dtype) % 11 - 5
    out = torch.empty(*x.shape, 2)[..., 1]
    partial = torch.empty(_SPLITS, _WIDTH, 2)[..., 1]
    args = x, flat, out, partial, "rising", "fmax"
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_beside_a_sum, args)
        config = _on_the_row(bound, 32, 1)
        config["block_sizes"] = [4, 1]
        code = bound.to_code(helion.Config(**config))  # type: ignore[arg-type]
    assert "sum_1_lane_acc" in code
    execute_thread_program(code, args)
    v = flat.view(_SPLITS, _ROWS, _APART)[:, :, :_WIDTH]
    torch.testing.assert_close(out, v - v.sum(-1, keepdim=True))
    torch.testing.assert_close(partial, _applied("fmax", v).sum(1))


@pytest.mark.parametrize("function", ["fmax", "gelu"])
def test_a_function_of_the_sum_behind_a_guard_keeps_the_rows_mask(
    function: str,
) -> None:
    args = torch.empty(7 * _APART), torch.ones(1), torch.empty(7), function
    with cpu_render_target():
        bound = cpu_bind(_on_a_sum_behind_a_guard, args)
        code = bound.to_code(helion.Config(**_on_the_row(bound, 32, 2)))  # type: ignore[arg-type]
    assert "mask_1 =" in code and "< 48" in code
    assert ".load() if mask_1 and mask_0" in code
    assert "warp_reduction_sum(sum_1_lane_acc" in code


@pytest.mark.parametrize("function", ["fmax", "gelu"])
def test_a_slice_has_its_mask_and_compiles(function: str) -> None:
    assert "if mask_" in _render_beside_a_sum("slice", function)


@pytest.mark.parametrize("schedule", ["resident", "pipelined"])
def test_a_staged_row_compiles(schedule: str) -> None:
    """It runs no lane past the row."""
    code = _render_beside_a_sum("rising", "fmax", schedule)
    assert "resident_state" in code


@pytest.mark.parametrize(
    "kernel", [_behind_a_store_to_one_element, _in_a_phase_of_its_own]
)
@pytest.mark.parametrize(
    ("function", "generated"),
    # ``torch.maximum`` calls no helper, so that the first generation is the code.
    [("fmax", 2), ("fmin", 2), ("gelu", 2), ("maximum", 1)],
)
def test_the_code_takes_the_helpers_for_pure(
    kernel: helion.Kernel, function: str, generated: int
) -> None:
    """The first generation stores ``total`` once a lane, so that a later lane writes it
    over the first lane's last store."""
    generations: list[str] = []
    run = CuteRegeneration.run

    def counting(
        self: CuteRegeneration, generate: Callable[[], ast.Module], func: HostFunction
    ) -> ast.Module:
        def counted() -> ast.Module:
            generations.append(func.name)
            return generate()

        return run(self, counted, func)

    def render() -> str:
        args = torch.empty(4), torch.empty(64), torch.empty(4), function
        bound = cpu_bind(kernel, args)
        return bound.to_code(helion.Config(**_on_the_row(bound, 1, 1)))  # type: ignore[arg-type]

    with cpu_render_target():
        with patch.object(
            CuteRegeneration, "run", lambda self, generate, _: generate()
        ):
            pure = render()
        with patch.object(CuteRegeneration, "run", counting):
            assert render() == pure
    assert len(generations) == generated


def test_a_refused_wide_row_runs_in_chunks() -> None:
    """As every wide row that is refused in registers
    (``BoundKernel.render_rolled_fallback``)."""
    args = torch.empty(3, 384), torch.empty(3, 32), torch.empty(3), torch.empty(3, 32)
    with cpu_render_target():
        bound = cpu_bind(_beside_a_wide_row, args)
        config = bound.config_spec.default_config()
        assert config.reduction_loops == [None]
        assert "for roffset_" in bound.to_code(config)
    assert bound._normalized_config_copy(config).reduction_loops == [256]
