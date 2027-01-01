"""The atomics of 16-bit elements (``cute/half_atomics.py``): each is a loop, and ptxas
can get the loop around one of its own making wrong."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.half_atomics import HALF_ADD_HELPERS
from helion._compiler.cute.half_atomics import HALF_CAS_HELPER
from helion._compiler.cute.half_atomics import HELPER_IMPORTS
from helion._compiler.cute.half_atomics import lower_half_atomics
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only

_HALVES = (torch.bfloat16, torch.float16)


# Two sums, which take the atomic twice in a trip of the loop over the columns.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows(
    x: torch.Tensor,
    scale: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    left: torch.Tensor,
    totals: torch.Tensor,
) -> None:
    for tile in hl.tile(x.size(0)):
        total = hl.zeros([tile, x.size(2)], dtype=torch.float32)
        for row in hl.tile(x.size(1)):
            v = x[tile, row, :].to(torch.float32) * scale[:]
            left[tile, row, :] = v.sum(-1)[:, :, None] - v
            picked = ids[tile]
            picked = torch.where(picked < 0, picked + out.size(0), picked)
            hl.atomic_add(out, [picked, row, slice(None)], v.to(out.dtype))
            total = total + v.sum(1)
        totals[tile, :] = total


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _swap_rows(
    x: torch.Tensor,
    scale: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    seen: torch.Tensor,
    left: torch.Tensor,
    totals: torch.Tensor,
) -> None:
    for tile in hl.tile(x.size(0)):
        total = hl.zeros([tile, x.size(2)], dtype=torch.float32)
        for row in hl.tile(x.size(1)):
            v = x[tile, row, :].to(torch.float32) * scale[:]
            left[tile, row, :] = v.sum(-1)[:, :, None] - v
            three = hl.full([tile, row, x.size(2)], 3, dtype=out.dtype)
            old = hl.atomic_cas(out, [ids[tile], row, slice(None)], three, three + 1)
            seen[tile, row, :] = old.to(torch.float32)
            total = total + v.sum(1)
        totals[tile, :] = total


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_one(ids: torch.Tensor, out: torch.Tensor, old: torch.Tensor) -> None:
    for tile in hl.tile(ids.size(0)):
        old[tile, :] = hl.atomic_add(out, [ids[tile], slice(None)], 1.0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_to_first_column(ids: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(ids.size(0)):
        hl.atomic_add(out, [ids[tile], 0], 1.0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _swap_zero(ids: torch.Tensor, out: torch.Tensor, old: torch.Tensor) -> None:
    for tile in hl.tile(ids.size(0)):
        old[tile, :] = hl.atomic_cas(out, [ids[tile], slice(None)], 0.0, 1.0)


def test_the_helpers_get_their_own_names_for_the_operands() -> None:
    # A DSL that calls them ``value`` and ``compare``
    body = ast.parse("""
cute.arch.atomic_add((out.iterator + i).llvm_ptr, value=v, sem="relaxed")
cute.arch.atomic_add((out.iterator + i).llvm_ptr, v, sem="relaxed", scope="gpu")
cute.arch.atomic_cas((out.iterator + i).llvm_ptr, compare=c, value=v, sem="relaxed")
cute.arch.atomic_add((other.iterator + i).llvm_ptr, value=v, sem="relaxed")
""").body
    tensors = {"out": torch.empty(3, dtype=torch.float16), "other": torch.empty(3)}
    lower_half_atomics(body, tensors, (10, 0))
    assert ast.unparse(ast.Module(body, type_ignores=[])).splitlines() == [
        "_cute_atomic_add_f16((out.iterator + i).llvm_ptr, val=v, sem='relaxed')",
        "_cute_atomic_add_f16((out.iterator + i).llvm_ptr, v, sem='relaxed', scope='gpu')",
        "_cute_atomic_cas_b16((out.iterator + i).llvm_ptr, cmp=c, val=v, sem='relaxed')",
        "cute.arch.atomic_add((other.iterator + i).llvm_ptr, value=v, sem='relaxed')",
    ]


@pytest.mark.parametrize(
    "kernel, helper",
    [(_add_one, HALF_ADD_HELPERS[torch.bfloat16]), (_swap_zero, HALF_CAS_HELPER)],
)
def test_an_export_keeps_the_helper(
    kernel: helion.runtime.kernel.Kernel, helper: str, tmp_path: Path
) -> None:
    ids, old = torch.empty(512, dtype=torch.int64), torch.empty(512, 64)
    with cpu_target():
        bound = cpu_bind(kernel, (ids, torch.empty(65, 64, dtype=torch.bfloat16), old))
        bound.config_spec.unversioned_aot_owner = True
        code = bound.to_code(bound.config_spec.default_config())
    assert f"{helper}(" in code
    for mode, keys in (("dynamic", None), ("static", [("one",)])):
        path = generate_standalone_file(
            kernel.name, [code], "", tmp_path / mode, dispatch_keys=keys
        )
        assert HELPER_IMPORTS[helper] in path.read_text().splitlines()


def _skip_without_an_add_of(dtype: torch.dtype) -> None:
    if dtype is torch.bfloat16 and torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("PTX has adds of bf16 from sm_90 on")


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", _HALVES)
def test_an_add_changes_one_element(dtype: torch.dtype) -> None:
    _skip_without_an_add_of(dtype)
    # Each row begins and ends inside a 32-bit word. What lies beside it is -1 as an
    # int16, a NaN that becomes another one if anything is added to it.
    storage = torch.full((65, 66), -1, dtype=torch.int16, device=DEVICE)
    out = storage.view(dtype)[:, 1:65]
    start = (torch.arange(64, device=DEVICE) % 3).expand(65, 64)
    out.copy_(start)
    generator = torch.Generator(DEVICE).manual_seed(0)
    ids = torch.randint(0, 65, (4096,), device=DEVICE, generator=generator)
    old = torch.empty(4096, 64, device=DEVICE)
    _add_one(ids, out, old)
    times = torch.bincount(ids, minlength=65)[:, None]
    assert torch.equal(out.float(), (start + times).float())
    # The adds to an element see each number from the first one on.
    sums = torch.zeros(65, 64, device=DEVICE).index_add_(0, ids, old)
    assert torch.equal(sums, (start * times + times * (times - 1) // 2).float())
    assert (storage[:, [0, 65]] == -1).all()


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", _HALVES)
def test_an_add_keeps_the_nan_beside_it(dtype: torch.dtype) -> None:
    _skip_without_an_add_of(dtype)
    # Both elements of each word are of ``out``: one add of the pair would do, but for
    # the bits of a NaN, which ``hl.atomic_cas`` compares.
    bits = torch.tensor([0, -1], dtype=torch.int16, device=DEVICE).repeat(65, 1)
    ids = torch.arange(4096, device=DEVICE) % 65
    out = bits.view(dtype)
    _add_to_first_column(ids, out)
    assert torch.equal(out[:, 0].float(), torch.bincount(ids).float())
    assert (bits[:, 1] == -1).all()


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", _HALVES)
@pytest.mark.parametrize("columns", [63, 65])
def test_a_loop_over_columns_adds_each_of_them(
    columns: int, dtype: torch.dtype
) -> None:
    _skip_without_an_add_of(dtype)
    generator = torch.Generator(DEVICE).manual_seed(0)
    x = torch.randint(-1, 2, (256, 32, columns), device=DEVICE, generator=generator)
    ids = torch.randint(0, 256, (256,), device=DEVICE, generator=generator)
    scale = torch.ones(columns, device=DEVICE)
    # Room behind the target, for a loop that runs too far.
    out = torch.zeros(512, 32, columns, dtype=dtype, device=DEVICE)
    left = torch.empty(256, 32, columns, device=DEVICE)
    totals = torch.empty(256, columns, device=DEVICE)
    _add_rows(x.to(dtype), scale, ids, out[:256], left, totals)
    want = torch.zeros(512, 32, columns, device=DEVICE).index_add_(0, ids, x.float())
    assert torch.equal(out.float(), want)
    assert torch.equal(totals, x.sum(1).float())
    assert torch.equal(left, (x.sum(-1, keepdim=True) - x).float())


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", [*_HALVES, torch.int16])
def test_a_loop_over_columns_swaps_each_of_them(dtype: torch.dtype) -> None:
    generator = torch.Generator(DEVICE).manual_seed(0)
    x = torch.randint(-1, 2, (256, 32, 63), device=DEVICE, generator=generator)
    ids = torch.randint(0, 64, (256,), device=DEVICE, generator=generator)
    start = torch.randint(2, 5, (64, 32, 63), device=DEVICE, generator=generator)
    out = start.to(dtype)
    seen, left = (torch.empty(256, 32, 63, device=DEVICE) for _ in range(2))
    totals = torch.empty(256, 63, device=DEVICE)
    scale = torch.ones(63, device=DEVICE)
    _swap_rows(x.bfloat16(), scale, ids, out, seen, left, totals)
    times = torch.bincount(ids, minlength=64)[:, None, None]
    three = start == 3
    assert torch.equal(out, torch.where(three & (times > 0), 4, start).to(dtype))
    # One row alone sees each 3 before it is a 4.
    sums = torch.zeros(64, 32, 63, device=DEVICE).index_add_(0, ids, seen)
    want = torch.where(three, 4 * times - (times > 0).int(), start * times)
    assert torch.equal(sums, want.float())
    assert torch.equal(totals, x.sum(1).float())
    assert torch.equal(left, (x.sum(-1, keepdim=True) - x).float())
