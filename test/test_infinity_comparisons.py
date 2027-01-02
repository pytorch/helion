"""Comparisons with an infinity that a clamp rules out.

``torch.nan_to_num(v)`` asks of every element whether it is one of the two
infinities.  Behind ``v = x.clamp(-5, 5)`` neither can be, and the compiler
leaves the questions out (``helion/_compiler/infinity_comparisons.py``).

The tests read the code of both backends and run Triton's in its CPU
interpreter.  ``test_misc.py`` holds the GPU check.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import matchesBackends
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import bind_on_cpu
from helion._testing.cpu_generated_code import default_code
from helion._testing.cpu_generated_code import eager_reference
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl
from helion.language._tracing_ops import _mask_to

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton", "cute"]),
    skipIfRefEagerMark("reads or interprets generated source"),
]


def clamped(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i] = torch.nan_to_num(x[i].clamp(-5.0, 5.0))
    return out


def clamped_by_tensors_and_rounded(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        low = torch.maximum(x[i], hl.full([], -5.1))
        v = torch.minimum(low, hl.full([], 5.1)).half().float()
        e = torch.where(v == float("-inf"), -65504.0, torch.where(v != v, 0.0, low))
        out[i] = torch.where(v == float("inf"), 65504.0, e)
    return out


def clamped_and_rounded(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i] = torch.nan_to_num(x[i].clamp(-1000.1, 1000.1).half()).float()
    return out


def chosen_in_many_steps(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # 2**32 paths lead from the last selection to the clamps.
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = x[i].clamp(-5.0, 5.0)
        a, b = v.clamp_min(0.0), v.clamp_max(0.0)
        for step in hl.static_range(32):
            m = y[i] > step
            a, b = torch.where(m, a, b), torch.where(m, b, a)
        out[i] = torch.where(v == float("inf"), 1.0, a)
    return out


def clamped_from_below(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i] = torch.nan_to_num(x[i].clamp(min=-5.0))
    return out


def beyond_fp16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # 70000 is ``inf`` in fp16.
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i] = torch.nan_to_num(x[i].clamp(-70000.0, 70000.0).half()).float()
    return out


def beyond_fp16_after_rounding(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # 65504 is 65536 in bf16.
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = x[i].clamp(-65504.0, 65504.0).bfloat16().half()
        out[i] = torch.nan_to_num(v).float()
    return out


def sum_of_clamped(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # The sum of two fp32 values can be infinite.
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i] = torch.nan_to_num(x[i].clamp(-3e38, 3e38) + y[i].clamp(-3e38, 3e38))
    return out


def clamped_for_the_comparison_only(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        kept = torch.where(x[i] != x[i], 0.0, x[i].clamp(-7.0, 7.0))
        out[i] = torch.where(x[i].clamp(-5.0, 5.0) == float("inf"), 1.0, kept)
    return out


def number_rounded_twice(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # In bf16 the number is 65280, or 65536 if it was 65408 in fp32 before.
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = hl.full([i], 65407.999, dtype=torch.bfloat16).half()
        kept = torch.where(v != v, 0.0, v.clamp_min(0.0))
        w = torch.where(v == float("inf"), 65280.0, kept)
        out[i] = w.float() + x[i] * 0
    return out


def product_beside_a_clamped_value(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # The compiler could fuse the product with the sum behind it.
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = x[i].clamp(-5.0, 5.0)
        out[i] = torch.where(v == float("inf"), 1.0, v * 0.3) + y[i]
    return out


def product_in_a_selection(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Without the second one, LLVM drops the first, and fuses the product.
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = x[i].clamp(-5.0, 5.0)
        w = torch.where(v == float("inf"), 1.0, v * 0.3)
        out[i] = torch.where(v.half() == float("inf"), 2.0, w) + y[i]
    return out


def product_under_an_infinite_bound(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # A compiler drops the bound.
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = x[i].clamp(-5.0, 5.0)
        w = torch.where(v != v, 0.0, (v * 0.3).clamp(max=float("inf")))
        out[i] = torch.where(v == float("inf"), 1.0, w) + y[i]
    return out


def selection_between_two_types(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Triton selects int8 or uint8 in uint8, where 16 * 16 is 0.
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = x[i].clamp(-5.0, 5.0)
        small = hl.full([i], 3, dtype=torch.int8)
        w = torch.where(v < 0, small, hl.full([i], 16, dtype=torch.uint8))
        w = torch.where(v == float("inf"), 1, w)
        out[i] = w * w
    return out


def number_that_would_be_left(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # CuTe computes 0.7 * 0.3 in Python's doubles, the product of a selection in fp32.
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        base = hl.full([i], 0.7)
        out[i] = torch.where(base == float("inf"), 1.0, base) * 0.3 + x[i] * 0
    return out


def updated_in_place(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = x[i].clamp(-5.0, 5.0)
        w = torch.nan_to_num(v)
        z = torch.where(v == float("-inf"), 1.0, w)
        w.mul_(2.0)
        w.add_(y[i])
        out[i] = v + 10 * w + 100 * z
    return out


def in_loops_and_branches(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        v = x[i].clamp(-5.0, 5.0)
        w = torch.where(v == float("-inf"), 2.0, torch.where(v != v, 0.0, v))
        if y[i] > 0:
            r = w * 2
        else:
            r = w + 1
        for step in hl.grid(3):
            c = (r * step).clamp(-9.0, 9.0)
            r = (
                r
                + torch.where(c == float("inf"), 1.0, torch.where(c != c, 0.0, c))
                + w
                + 10 * v
            )
        out[i] = r
    return out


def carried_beside_the_clamped_value(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = x[i].clamp(-5.0, 5.0)
        u = torch.where(v != v, 0.0, v)
        w = torch.where(v == float("inf"), 1.0, u)
        for _ in hl.grid(3):
            w = w + 1
        out[i] = w + 100 * u
    return out


def rebound_in_a_branch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        v = x[i].clamp(-5.0, 5.0)
        u = torch.where(v != v, 0.0, v)
        w = torch.where(v == float("inf"), 1.0, u)
        if y[i] > 0:
            w = w * 2
        out[i] = w + 100 * u
    return out


def updated_in_a_branch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        v = x[i].clamp(-5.0, 5.0)
        u = torch.where(v != v, 0.0, v)
        w = torch.where(v == float("inf"), 1.0, u)
        z = torch.where(v == float("-inf"), 1.0, u)
        if y[i] > 0:
            w.add_(1.0)
        else:
            v.mul_(2.0)
        out[i] = u + v + 10 * w + 100 * z
    return out


# Each kernel with the infinities that its code still names.  A kernel with a loop or
# a branch in its loop keeps them all.
_KERNELS = [
    (clamped, []),
    (clamped_by_tensors_and_rounded, []),
    (clamped_and_rounded, []),
    (chosen_in_many_steps, []),
    (clamped_from_below, ["inf"]),
    (beyond_fp16, ["-inf", "inf"]),
    (beyond_fp16_after_rounding, ["-inf", "inf"]),
    (sum_of_clamped, ["-inf", "inf"]),
    (clamped_for_the_comparison_only, ["inf"]),
    (number_rounded_twice, ["inf"]),
    (product_beside_a_clamped_value, ["inf"]),
    (product_in_a_selection, ["inf", "inf"]),
    (product_under_an_infinite_bound, ["inf", "inf"]),
    (selection_between_two_types, ["inf"]),
    (number_that_would_be_left, ["inf"]),
    (updated_in_place, []),
    (in_loops_and_branches, ["-inf", "inf"]),
    (carried_beside_the_clamped_value, ["inf"]),
    (rebound_in_a_branch, ["inf"]),
    (updated_in_a_branch, ["inf", "-inf"]),
]


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    inf, nan = float("inf"), float("nan")
    x = torch.tensor([inf, -inf, nan, -0.0, 3.0, -7.0, 7.0, 6e4, 65519.0, 1e30, -2e38])
    y = torch.tensor([1.0, -1.0, 2.0, -2.0, nan, 3.0, -3.0, 0.0, 1.0, inf, -2e38])
    return x, y


def _named_infinities(code: str) -> list[str]:
    return re.findall(r"float\('(-?inf)'\)", code)


@pytest.mark.parametrize("fn,named", _KERNELS, ids=[fn.__name__ for fn, _ in _KERNELS])
def test_an_infinity_that_no_element_reaches_is_not_asked_for(
    fn: Callable[..., torch.Tensor],
    named: list[str],
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = "cute" if matchesBackends(["cute"]) else "triton"
    args = _inputs()
    code = default_code(backend, bind_on_cpu(backend, fn, args))
    assert _named_infinities(code) == named
    if backend == "triton":
        got = interpret_triton_selection(
            code, args, tmp_path / "kernel.py", monkeypatch, libdevice=True
        )
        assert isinstance(got, torch.Tensor)
        want = eager_reference(fn, args)
        torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)


def _rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for i in hl.tile(x.size(0)):
        v = x[i, :].clamp(-5.0, 5.0)
        w = torch.nan_to_num(v)
        out[i] = w.sum(-1) + 100 * (v * w).sum(-1)
    return out


def _chooses_for_each_row(x: torch.Tensor) -> torch.Tensor:
    # What would be left is one value for a row, and the sum has to add up four.
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for i in hl.tile(x.size(0)):
        v = x[i, :].clamp(-5.0, 5.0)
        w = torch.where(v.amax(-1, keepdim=True) > 2.0, 2.0, 3.0)
        out[i] = torch.where(v == float("inf"), 1.0, w).sum(-1)
    return out


@skipUnlessBackends(["triton"])
def test_a_selection_for_each_row_is_none_for_each_element(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.tensor([[1.0, 2.0, 0.0, -1.0], [3.0, 0.0, 1.0, float("inf")]])
    code = default_code("triton", bind_on_cpu("triton", _chooses_for_each_row, (x,)))
    assert _named_infinities(code) == ["inf"]
    got = interpret_triton_selection(code, (x,), tmp_path / "kernel.py", monkeypatch)
    assert isinstance(got, torch.Tensor)
    want = eager_reference(_chooses_for_each_row, (x,))
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def _sums_a_part_of_each_row(x: torch.Tensor) -> torch.Tensor:
    # The sum masks the lanes behind the 3 columns because it adds up a selection.
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for i in hl.tile(x.size(0)):
        v = x[i, 0:3].clamp(-5.0, 5.0)
        out[i] = torch.where(v == float("inf"), 1.0, v).sum(-1)
    return out


def test_a_sum_of_the_clamped_values_keeps_its_mask(cpu_codegen: None) -> None:
    backend = "cute" if matchesBackends(["cute"]) else "triton"
    bound = bind_on_cpu(backend, _sums_a_part_of_each_row, (torch.ones(8, 6),))
    assert _named_infinities(default_code(backend, bound)) == ["inf"]
    # In the loop over the rows, and in the one that a config can roll the sum into.
    graphs = [info.graph for info in bound.host_function.device_ir.graphs]
    masks = [graph.find_nodes(op="call_function", target=_mask_to) for graph in graphs]
    assert [len(found) for found in masks] == [1, 1]


@skipUnlessBackends(["triton"])
def test_a_reduction_in_chunks_of_the_row(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loop over the chunks comes later, and writes to its accumulators only."""
    x = torch.arange(24.0).reshape(2, 12) - 12
    x[0, 3], x[1, 7] = float("inf"), float("-inf")
    code = bind_on_cpu("triton", _rows, (x,)).to_code(
        helion.Config(block_sizes=[1], reduction_loops=[4])
    )
    assert "for roffset_1 in" in code and _named_infinities(code) == []
    got = interpret_triton_selection(
        code, (x,), tmp_path / "kernel.py", monkeypatch, libdevice=True
    )
    assert isinstance(got, torch.Tensor)
    want = eager_reference(_rows, (x,))
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def _chooses_a_number_of_another_type(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Triton selects the fp32 number or the fp16 value in fp32, and squares it there.
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = x[i].clamp(-5.1, 5.1).half()
        w = torch.where(v == float("inf"), hl.full([], 1.0), torch.nan_to_num(v))
        out[i] = (w * w).float()
    return out


def test_a_number_of_another_type_stays(cpu_codegen: None) -> None:
    """The type that Triton gives the product is a listed gap, which stays as it is."""
    backend = "cute" if matchesBackends(["cute"]) else "triton"
    bound = bind_on_cpu(backend, _chooses_a_number_of_another_type, _inputs())
    assert _named_infinities(default_code(backend, bound)) == ["inf"]


def _clamps_by_an_argument(x: torch.Tensor, limit: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i] = torch.nan_to_num(x[i].clamp(-5.0, 5.0).clamp(max=limit))
    return out


def test_a_bound_that_is_an_argument(cpu_codegen: None) -> None:
    backend = "cute" if matchesBackends(["cute"]) else "triton"
    bound = bind_on_cpu(backend, _clamps_by_an_argument, (_inputs()[0], 2.5))
    named = _named_infinities(default_code(backend, bound))
    assert named == ["-inf", "inf"]


def _reads_two_tensors(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        kept = torch.nan_to_num(y[i].clamp(-5.0, 5.0))
        out[i] = torch.where(x[i].clamp(-5.0, 5.0) == float("inf"), 1.0, kept)
    return out


@skipUnlessBackends(["triton"])
def test_a_load_that_only_the_comparison_reads_stays(cpu_codegen: None) -> None:
    """A saved Triton config has an ``indexing`` entry for each load."""
    bound = bind_on_cpu("triton", _reads_two_tensors, _inputs())
    saved = helion.Config(block_sizes=[4], indexing=["pointer"] * 3)
    code = bound.to_code(saved)
    assert code.count("tl.load(") == 2
    assert _named_infinities(code) == ["inf"]


def _fills_with_a_loaded_value(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = x[i].clamp(-5.0, 5.0)
        out[i] = torch.where(v == float("inf"), hl.full([i], y[0]), torch.nan_to_num(v))
    return out


def _compares_a_loaded_fill(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        v = hl.full([], y[0].clamp(-5.0, 5.0))
        kept = torch.nan_to_num(x[i].clamp(-5.0, 5.0))
        out[i] = torch.where(v == float("inf"), 1.0, kept)
    return out


@pytest.mark.parametrize("fn", [_fills_with_a_loaded_value, _compares_a_loaded_fill])
def test_a_load_behind_a_fill_stays(
    fn: Callable[..., torch.Tensor], cpu_codegen: None
) -> None:
    """``hl.full`` takes a tensor of one element too."""
    backend = "cute" if matchesBackends(["cute"]) else "triton"
    bound = bind_on_cpu(backend, fn, _inputs())
    assert bound.config_spec.indexing.length == 3
    assert _named_infinities(default_code(backend, bound)) == ["inf"]


def _adds_to_a_filled_tensor(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 17], dtype=x.dtype, device=x.device)
    for row in hl.grid(x.size(0)):
        local = hl.zeros([17], dtype=x.dtype)
        hl.atomic_add(local, [hl.arange(x.size(1)) % 17], x[row, :])
        kept = torch.where(local != local, 0.0, local.clamp_min(0.0))
        out[row, :] = torch.where(local == float("inf"), -1.0, kept)
    return out


def _narrows_a_product(x: torch.Tensor) -> torch.Tensor:
    # ``int8 * i`` is computed in Int64, and the selection makes 200 a -56.
    out = torch.empty([x.size(0)], dtype=torch.int64, device=x.device)
    for i in hl.grid(x.size(0)):
        v = x[i, 0].clamp(-100.0, 100.0)
        zero = hl.full([], 0, dtype=torch.int8)
        out[i] = torch.where(v == float("inf"), zero, v.to(torch.int8) * i).long()
    return out


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("fn", [_adds_to_a_filled_tensor, _narrows_a_product])
def test_a_selection_that_does_more_stays(
    fn: Callable[..., torch.Tensor], cpu_codegen: None
) -> None:
    bound = bind_on_cpu("cute", fn, (torch.ones(4, 17),))
    assert _named_infinities(default_code("cute", bound)) == ["inf"]


@skipUnlessBackends(["triton"])
def test_a_kernel_with_a_tunable_keeps_its_comparisons(cpu_codegen: None) -> None:
    """A config can change the type of a value there."""

    def tuned(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        low = hl.register_tunable("low", helion.autotuner.EnumFragment((-5, -7)))
        out = torch.empty_like(x)
        for i in hl.tile(x.size(0)):
            out[i] = torch.nan_to_num(x[i].clamp(-5.0, 5.0)) + low
        return out

    code = default_code("triton", bind_on_cpu("triton", tuned, _inputs()))
    assert _named_infinities(code) == ["-inf", "inf"]
