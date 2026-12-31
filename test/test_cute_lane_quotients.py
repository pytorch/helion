"""Two fp64 quotients of a reduction's thread group by one division
(``cute_lane_quotients``).

``helion/_compiler/cute/lane_quotients.py`` (the pass and the argument) and
``lane_quotients_runtime.py`` (the device helper).

CPU: the pass on AST snippets (which quotients it pairs, what moves with
them, what it leaves), the knob on the search surface with its witnesses,
and renders of a statistics kernel.  GPU (``cuda``): that kernel with the
knob on against the knob off, bit for bit, on thread groups of 2 to 32 lanes
and on vector lanes, with channels whose quotients are infinities and NaNs;
and the device helper alone on every group size.
"""

from __future__ import annotations

import ast
import functools
import importlib.util
import textwrap
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import lane_quotients
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _run(source: str) -> str:
    body = ast.parse(textwrap.dedent(source)).body
    body = lane_quotients.lane_quotients(body)
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _same(source: str) -> str:
    return ast.unparse(ast.parse(textwrap.dedent(source)))


# --------------------------------------------------------------------------
# The pass on AST snippets
# --------------------------------------------------------------------------

_FOLDS = """\
total = cutlass.Float64(cute.arch.warp_reduction_sum(total_acc, threads_in_group=8))
first = cutlass.Float64(cute.arch.warp_reduction_sum(first_acc, threads_in_group=8))
second = cutlass.Float64(cute.arch.warp_reduction_sum(second_acc, threads_in_group=8))
"""


def test_two_quotients_of_folded_sums_take_one_division() -> None:
    source = (
        _FOLDS
        + """\
mean = first / total
v_1 = second * total
v_2 = first * first
v_3 = v_1 - v_2
v_4 = total * total
var = v_3 / v_4
(out.iterator + index).store(cutlass.Float64(mean))
"""
    )
    expected = (
        _FOLDS
        + """\
v_1 = second * total
v_2 = first * first
v_3 = v_1 - v_2
v_4 = total * total
mean, var = _cute_lane_quotients(first, total, v_3, v_4, 8)
(out.iterator + index).store(cutlass.Float64(mean))
"""
    )
    assert _run(source) == _same(expected)


def test_what_reads_the_first_quotient_moves_behind_the_pair() -> None:
    # The mean's rounding and what is taken from it wait for the pair, in
    # order; a load between the sites stays where it is.
    source = (
        _FOLDS
        + """\
eps = 0.001
mean = first / total
mean32 = cutlass.Float32(mean)
pivot = (x.iterator + index).load()
back = cutlass.Float64(mean32)
scaled = back * 0.5
v_1 = second * total
var = v_1 / (total * total + eps)
"""
    )
    expected = (
        _FOLDS
        + """\
eps = 0.001
pivot = (x.iterator + index).load()
v_1 = second * total
mean, var = _cute_lane_quotients(first, total, v_1, total * total + eps, 8)
mean32 = cutlass.Float32(mean)
back = cutlass.Float64(mean32)
scaled = back * 0.5
"""
    )
    assert _run(source) == _same(expected)


def test_the_smaller_group_holds_both_quotients() -> None:
    source = """\
total = cutlass.Float64(cute.arch.warp_reduction_sum(total_acc, threads_in_group=4))
first = cutlass.Float64(cute.arch.warp_reduction_sum(first_acc))
mean = first / total
half = first / 2.0
"""
    expected = """\
total = cutlass.Float64(cute.arch.warp_reduction_sum(total_acc, threads_in_group=4))
first = cutlass.Float64(cute.arch.warp_reduction_sum(first_acc))
mean, half = _cute_lane_quotients(first, total, first, 2.0, 4)
"""
    assert _run(source) == _same(expected)


def test_the_second_quotient_comes_forward_where_the_first_cannot_wait() -> None:
    # A store of the first quotient keeps it where it is; what the second
    # is made of moves ahead of the pair, and the store stays behind it.
    source = (
        _FOLDS
        + """\
mean = first / total
(out.iterator + index).store(cutlass.Float64(mean))
v_1 = second * total
v_2 = first * first
v_3 = v_1 - v_2
pivot = (x.iterator + index).load()
v_4 = total * total
var = v_3 / v_4
"""
    )
    expected = (
        _FOLDS
        + """\
v_1 = second * total
v_2 = first * first
v_3 = v_1 - v_2
v_4 = total * total
mean, var = _cute_lane_quotients(first, total, v_3, v_4, 8)
(out.iterator + index).store(cutlass.Float64(mean))
pivot = (x.iterator + index).load()
"""
    )
    assert _run(source) == _same(expected)


def test_four_quotients_are_two_pairs_and_a_third_stays() -> None:
    quotients = "".join(f"q{i} = first / (total + {i}.0)\n" for i in range(5))
    expected = (
        _FOLDS
        + """\
q0, q1 = _cute_lane_quotients(first, total + 0.0, first, total + 1.0, 8)
q2, q3 = _cute_lane_quotients(first, total + 2.0, first, total + 3.0, 8)
q4 = first / (total + 4.0)
"""
    )
    assert _run(_FOLDS + quotients) == _same(expected)


def test_a_quotient_of_a_pair_is_group_uniform_too() -> None:
    source = (
        _FOLDS
        + """\
a = first / total
b = second / total
c = a / b
d = b / total
"""
    )
    expected = (
        _FOLDS
        + """\
a, b = _cute_lane_quotients(first, total, second, total, 8)
c, d = _cute_lane_quotients(a, b, b, total, 8)
"""
    )
    assert _run(source) == _same(expected)


def test_a_loop_body_is_a_list_of_its_own() -> None:
    # The lanes of a vector loop: each trip folds and divides its own sums.
    body = textwrap.indent(
        _FOLDS + "mean = first / total\nvar = second / total\n", "    "
    )
    source = "for lane in cutlass.range_constexpr(4):\n" + body
    expected = (
        "for lane in cutlass.range_constexpr(4):\n"
        + textwrap.indent(_FOLDS, "    ")
        + "    mean, var = _cute_lane_quotients(first, total, second, total, 8)\n"
    )
    assert _run(source) == _same(expected)


# A third sum folded behind the first quotient: the second quotient cannot
# come forward past its fold.
_LATE_FOLD = """\
third = cutlass.Float64(cute.arch.warp_reduction_sum(third_acc, threads_in_group=8))
var = third / total
"""

# What the pass leaves, each with the reason.
_LEFT = {
    # One quotient has no partner.
    "one quotient": _FOLDS + "mean = first / total\n",
    # A thread's own sums differ from lane to lane.
    "unfolded sums": """\
mean = first_acc / total_acc
var = second_acc / total_acc
""",
    # One thread a group: no second lane.
    "one thread": """\
total = cutlass.Float64(cute.arch.warp_reduction_sum(total_acc, threads_in_group=1))
first = cutlass.Float64(cute.arch.warp_reduction_sum(first_acc, threads_in_group=1))
mean = first / total
var = first / (total * total)
""",
    # A maximum's fold may leave the lanes with zeros of either sign.
    "other folds": """\
total = cutlass.Float64(cute.arch.warp_reduction_max(total_acc, op=_cute_nan_max, threads_in_group=8))
first = cutlass.Float64(cute.arch.warp_reduction(first_acc, lambda a, b: a * b, threads_in_group=8))
mean = first / total
var = first / (total * total)
""",
    # fp32 sums: their quotients are no fp64 divisions.
    "fp32": """\
total = cutlass.Float32(cute.arch.warp_reduction_sum(total_acc, threads_in_group=8))
first = cutlass.Float32(cute.arch.warp_reduction_sum(first_acc, threads_in_group=8))
mean = first / total
var = first / (total * total)
""",
    # The second quotient divides the first: they are a chain.
    "a chain": _FOLDS + "mean = first / total\nvar = second / mean\n",
    # A loop reads the first quotient, which cannot wait, and the second
    # divides a sum folded behind it, which cannot come forward.
    "a loop reads the first": _FOLDS
    + """\
mean = first / total
for offset in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(8)):
    third_acc = third_acc + (x.iterator + offset).load() - mean
"""
    + _LATE_FOLD,
    # A store of the first quotient does not move either.
    "a store reads the first": _FOLDS
    + """\
mean = first / total
(out.iterator + index).store(cutlass.Float64(mean))
"""
    + _LATE_FOLD,
    # Nor does a call that is no scalar cast.
    "a call reads the first": _FOLDS
    + """\
mean = first / total
root = cute.math.sqrt(mean)
"""
    + _LATE_FOLD,
    # ... a ``cutlass`` function among them, which may touch memory: only
    # the scalar casts move.
    "a cutlass call reads the first": _FOLDS
    + """\
mean = first / total
word = cutlass.load_swizzled(mean)
"""
    + _LATE_FOLD,
    # A name with two bindings holds no one value.
    "two bindings": _FOLDS
    + """\
mean = first / total
mean = mean + 1.0
var = second / total
other = second / mean
""",
    # A value that would move with the first quotient reads a name that a
    # loop between the sites binds.
    "a follower's operand changes": _FOLDS
    + """\
mean = first / total
shifted = mean - step
for trip in range(cutlass.Int32(0), cutlass.Int32(4), cutlass.Int32(1)):
    step = step + 1.0
"""
    + _LATE_FOLD,
    # Sums folded outside a branch: the fold does not say that the group's
    # lanes take the branch together.
    "folds outside a branch": _FOLDS
    + """\
if flag:
    mean = first / total
    var = second / total
""",
}


@pytest.mark.parametrize("name", list(_LEFT))
def test_other_quotients_stay_as_they_are(name: str) -> None:
    assert _run(_LEFT[name]) == _same(_LEFT[name])


# --------------------------------------------------------------------------
# The knob and the renders
# --------------------------------------------------------------------------


@helion.kernel(static_shapes=True)
def _mean_var(
    x: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per channel: the weighted mean and variance of the rows, in fp64 (the
    combine of the better-benchmark BatchNorm ports' block statistics)."""
    rows, channels = x.shape
    mean = torch.empty([channels], dtype=torch.float64, device=x.device)
    var = torch.empty([channels], dtype=torch.float64, device=x.device)
    for tile_c in hl.tile(channels):
        weights = weight[:, tile_c].to(torch.float64)
        values = x[:, tile_c]
        total = torch.sum(weights, dim=0)
        first = torch.sum(weights * values, dim=0)
        second = torch.sum(weights * values * values, dim=0)
        mean[tile_c] = first / total
        var[tile_c] = (second * total - first * first) / (total * total)
    return mean, var


@helion.kernel(static_shapes=True)
def _mean_only(x: torch.Tensor) -> torch.Tensor:
    rows, channels = x.shape
    mean = torch.empty([channels], dtype=torch.float64, device=x.device)
    for tile_c in hl.tile(channels):
        mean[tile_c] = torch.sum(x[:, tile_c], dim=0) / rows
    return mean


@helion.kernel(static_shapes=True)
def _fp32_mean_var(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, channels = x.shape
    mean = torch.empty([channels], dtype=torch.float32, device=x.device)
    var = torch.empty([channels], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(channels):
        values = x[:, tile_c]
        mean[tile_c] = torch.sum(values, dim=0) / rows
        var[tile_c] = torch.sum(values * values, dim=0) / rows
    return mean, var


# Layouts of the statistics kernel: thread groups of 2, 8 and 32 lanes (the
# whole warp), and a thread with four channels on vector lanes, whose folds
# and quotients sit in the vector loop.
_LAYOUTS = {
    "group2": {"block_sizes": [16], "num_threads": [16, 2], "reduction_loops": [2]},
    "group8": {"block_sizes": [4], "num_threads": [4, 8], "reduction_loops": [8]},
    "warp": {"block_sizes": [1], "num_threads": [1, 32], "reduction_loops": [32]},
    "vector": {
        "block_sizes": [16],
        "num_threads": [4, 8],
        "reduction_loops": [8],
        "cute_vector_widths": [1, 4],
    },
}
_ROWS, _CHANNELS = 48, 64


def _config(layout: str, on: bool = True) -> helion.Config:
    return helion.Config(**_LAYOUTS[layout], cute_lane_quotients=on)


def _args(device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(_ROWS, _CHANNELS, dtype=torch.float64, device=device),
        torch.empty(_ROWS, _CHANNELS, dtype=torch.float32, device=device),
    )


@functools.cache
def _render(layout: str, on: bool = True) -> str:
    with mock_cuda_unavailable(), forbid_native_compile():
        return cpu_bind(_mean_var, _args()).to_code(_config(layout, on))


def test_the_knob_is_offered_where_a_kernel_divides_twice_in_fp64() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_mean_var, _args())
        spec = bound.config_spec
        assert spec.cute_lane_quotient_sites
        assert "cute_lane_quotients" in spec._flat_fields()
        assert spec.default_config().config["cute_lane_quotients"] is False
        groups = [
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_lane_quotients"
        ]
        assert len(groups) == 1 and groups[0].witnesses
        # Each carrier is a compiler seed whose reduction has a thread group
        # of 2 to 32 threads.  The first one folds it with warp shuffles, and
        # its witness pairs the quotients; a carrier whose group's threads
        # are no run of lanes (it folds through shared memory) renders as
        # before.
        paired = []
        for witness in groups[0].witnesses:
            carrier = witness.carrier.config
            assert 2 <= carrier["num_threads"][-1] <= 32
            on = helion.Config.from_dict(carrier | {"cute_lane_quotients": True})
            code = bound.to_code(on)
            paired.append("_cute_lane_quotients(" in code)
            assert paired[-1] or "cute.arch.warp_reduction_sum(" not in code
        assert paired[0]
        # One fp64 division, or fp32 ones: not offered, and rejected.
        for kernel, dtype in (
            (_mean_only, torch.float64),
            (_fp32_mean_var, torch.float32),
        ):
            args = (torch.empty(_ROWS, _CHANNELS, dtype=dtype),)
            other = cpu_bind(kernel, args).config_spec
            assert not other.cute_lane_quotient_sites
            assert "cute_lane_quotients" not in other._flat_fields()
            with pytest.raises(
                helion.exc.InvalidConfig, match="requires two fp64 divisions"
            ):
                other.normalize(_config("group8").config)


@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_the_statistics_kernel_divides_once(layout: str) -> None:
    code = _render(layout)
    group = {"group2": 2, "group8": 8, "warp": 32, "vector": 8}[layout]
    # One pair (in the vector layout, in the loop the trace unrolls).
    assert code.count("_cute_lane_quotients(") == 1, code
    assert f", {group})" in code
    assert code.count("import lane_quotients as _cute_lane_quotients") == 1
    # No division of the kernel's own is left beside the pair's.
    kernel = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    assert not [
        node
        for node in ast.walk(kernel)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
    ]
    plain = _render(layout, on=False)
    assert "_cute_lane_quotients(" not in plain and "= first / total" in plain


@helion.kernel(static_shapes=True)
def _cute_lane_quotients(
    x: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_mean_var`` under the name of the pass's helper."""
    rows, channels = x.shape
    mean = torch.empty([channels], dtype=torch.float64, device=x.device)
    var = torch.empty([channels], dtype=torch.float64, device=x.device)
    for tile_c in hl.tile(channels):
        weights = weight[:, tile_c].to(torch.float64)
        values = x[:, tile_c]
        total = torch.sum(weights, dim=0)
        first = torch.sum(weights * values, dim=0)
        second = torch.sum(weights * values * values, dim=0)
        mean[tile_c] = first / total
        var[tile_c] = (second * total - first * first) / (total * total)
    return mean, var


def test_a_kernel_named_as_the_helper_keeps_its_divisions() -> None:
    # The generated module defines the host function, by the kernel's name,
    # after it imported the helper of that name: the device call the pass
    # writes would reach the host function.  The pass stays out, and the
    # knob changes nothing.
    assert _cute_lane_quotients.name in lane_quotients.HELPER_IMPORTS
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_cute_lane_quotients, _args())
        code = bound.to_code(_config("group8"))
        off = bound.to_code(_config("group8", on=False))
    kernel = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    nodes = list(ast.walk(kernel))
    assert not [
        node
        for node in nodes
        if isinstance(node, ast.Name) and node.id == lane_quotients.HELPER
    ]
    divisions = [
        node
        for node in nodes
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
    ]
    assert len(divisions) == 2
    assert code == off


def _helion_imports(code: str) -> list[str]:
    return [
        line
        for line in code.splitlines()
        if line.startswith(("import helion", "from helion"))
    ]


def test_an_unversioned_aot_bundle_keeps_the_two_divisions() -> None:
    # The pair is a call of ``lane_quotients_runtime``, an import that a
    # standalone export of an unversioned AOT bundle does not take, where
    # the kernel's code without the knob holds the launcher's import alone
    # and is exported.  A binding whose code such a bundle may hold renders
    # the knob-off code for a config that names the knob.  A stage of such
    # a kernel, which is rendered in an environment of its own while the
    # kernel's waits (``CompileEnvironment.owners``: a companion root's code
    # is the kernel's), generates what the kernel generates.  No exported
    # stage carries the knob today (a bundle refuses the companion
    # pipeline, and the stages of a split-K and a ragged-K GEMM are
    # rendered at configs that do not name it): the stage here is a
    # second binding, rendered while the held one's environment waits.
    runtime = "from helion._compiler.cute.lane_quotients_runtime import"
    launcher = "from helion.runtime import default_cute_launcher"
    plain = _render("group8", on=False)
    (only,) = _helion_imports(plain)
    assert only.startswith(launcher)
    paired = _helion_imports(_render("group8"))
    assert paired[:1] == [only] and len(paired) == 2
    assert paired[1].startswith(runtime)
    with mock_cuda_unavailable(), forbid_native_compile():
        held = cpu_bind(_mean_var, _args())
        held.config_spec.unversioned_aot_owner = True
        assert held.config_spec.unversioned_aot_code
        code = held.to_code(_config("group8"))
        stage = cpu_bind(_mean_var, _args())
        assert not stage.config_spec.unversioned_aot_code
        with held.env, held.env.suspend():
            assert CompileEnvironment.owners() == (held.env,)
            staged = stage.to_code(_config("group8"))
        own = stage.to_code(_config("group8"))
    assert _helion_imports(code) == [only]
    assert code == plain
    assert staged == plain
    assert own == _render("group8")


# --------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------


def _bits(value: torch.Tensor) -> torch.Tensor:
    """The values' bits, every NaN as one pattern."""
    bits = value.contiguous().view(torch.int64)
    return torch.where(value.isnan(), torch.full_like(bits, -1), bits)


def _inputs() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(_ROWS, _CHANNELS, dtype=torch.float64, generator=generator)
    weight = torch.rand(_ROWS, _CHANNELS, generator=generator) + 0.5
    families = {"randn": (x, weight)}
    # Channels whose divisions take the slow paths: no weight (0 / 0), a
    # weight that cancels (a sum of zero under a nonzero numerator), an
    # infinity, a NaN, subnormal sums and sums near the largest number.
    special = x.clone()
    weights = weight.clone()
    weights[:, 0] = 0.0
    weights[: _ROWS // 2, 1] = 1.0
    weights[_ROWS // 2 :, 1] = -1.0
    special[3, 2] = float("inf")
    special[5, 3] = float("nan")
    special[:, 4] *= 1e-310
    special[:, 5] *= 1e150
    special[:, 6] = 0.0
    families["special"] = (special, weights)
    return families


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_cuda_paired_quotients_are_the_kernels_own(layout: str) -> None:
    bound = _mean_var._bind_isolated(_args(DEVICE))
    assert "_cute_lane_quotients(" in bound.to_code(_config(layout))
    paired = bound.compile_config(_config(layout))
    plain = bound.compile_config(_config(layout, on=False))
    for name, (x, weight) in _inputs().items():
        got = paired(x.to(DEVICE), weight.to(DEVICE))
        reference = plain(x.to(DEVICE), weight.to(DEVICE))
        for value, ref in zip(got, reference, strict=True):
            assert torch.equal(_bits(value.cpu()), _bits(ref.cpu())), (name, layout)
        if name == "randn":
            w = weight.double()
            total = w.sum(dim=0)
            first = (w * x).sum(dim=0)
            second = (w * x * x).sum(dim=0)
            torch.testing.assert_close(got[0].cpu(), first / total, rtol=1e-12, atol=0)
            torch.testing.assert_close(
                got[1].cpu(),
                (second * total - first * first) / (total * total),
                rtol=1e-9,
                atol=0,
            )


# Persistent layouts, one row a thread: each fold's argument is then the
# element's own product (``weights * values``), not an accumulator.
_PERSISTENT = {
    32: {"block_sizes": [1], "num_threads": [1, 32], "reduction_loops": [None]},
    8: {"block_sizes": [4], "num_threads": [4, 8], "reduction_loops": [None]},
    2: {"block_sizes": [16], "num_threads": [16, 2], "reduction_loops": [None]},
}


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("rows", list(_PERSISTENT))
def test_cuda_a_fold_of_a_product_pairs_to_the_same_bits(rows: int) -> None:
    # The pass rests on every lane of a group holding the same sum behind a
    # fold.  A fold's first step adds a lane's value to its partner's, so a
    # compiler that contracted a product with that add (an FMA of the lane's
    # factors and the partner's rounded product) would leave the two lanes
    # of a pair with different bits, and the paired quotients, which half
    # the lanes take from the other half, would not be the kernel's own.
    # It does not: with the knob on and off the results are the same bits.
    def args(device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(rows, _CHANNELS, dtype=torch.float64, device=device),
            torch.empty(rows, _CHANNELS, dtype=torch.float32, device=device),
        )

    bound = _mean_var._bind_isolated(args(DEVICE))
    on = helion.Config(**_PERSISTENT[rows], cute_lane_quotients=True)
    off = helion.Config(**_PERSISTENT[rows], cute_lane_quotients=False)
    code = bound.to_code(on)
    assert "_cute_lane_quotients(" in code
    # (each fold reads a value of its own statement, no loop's accumulator)
    assert "_acc" not in code, code
    paired, plain = bound.compile_config(on), bound.compile_config(off)
    generator = torch.Generator().manual_seed(rows)
    for _ in range(8):
        x = torch.randn(rows, _CHANNELS, dtype=torch.float64, generator=generator)
        weight = torch.rand(rows, _CHANNELS, generator=generator) + 0.5
        got = paired(x.to(DEVICE), weight.to(DEVICE))
        reference = plain(x.to(DEVICE), weight.to(DEVICE))
        for value, ref in zip(got, reference, strict=True):
            assert torch.equal(_bits(value.cpu()), _bits(ref.cpu())), rows


# A kernel that calls the device helper the way the pass spells it: every
# thread of a group holds the group's four operands.
_RUNTIME_KERNEL = """
import torch
import cutlass
import cutlass.cute as cute
from helion.runtime import default_cute_launcher as _launcher
from helion._compiler.cute.lane_quotients_runtime import lane_quotients

GROUP = {group}


@cute.kernel
def _quotients(operands, first, second):
    thread = cutlass.Int32(cute.arch.thread_idx()[0])
    row = (cutlass.Int32(cute.arch.block_idx()[0]) * cutlass.Int32(64) + thread) // cutlass.Int32(GROUP)
    base = operands.iterator + row * cutlass.Int32(operands.layout.stride[0])
    step = cutlass.Int32(operands.layout.stride[1])
    n0 = base.load()
    d0 = (base + step).load()
    n1 = (base + step * cutlass.Int32(2)).load()
    d1 = (base + step * cutlass.Int32(3)).load()
    q0, q1 = lane_quotients(n0, d0, n1, d1, GROUP)
    index = cutlass.Int32(cute.arch.block_idx()[0]) * cutlass.Int32(64) + thread
    (first.iterator + index * cutlass.Int32(first.layout.stride[0])).store(cutlass.Float64(q0))
    (second.iterator + index * cutlass.Int32(second.layout.stride[0])).store(cutlass.Float64(q1))


def quotients(operands, blocks):
    first = torch.empty(blocks * 64, dtype=torch.float64, device=operands.device)
    second = torch.empty(blocks * 64, dtype=torch.float64, device=operands.device)
    _launcher(_quotients, (blocks,), operands, first, second, block=(64, 1, 1))
    return first, second
"""


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("group", [2, 4, 8, 16, 32])
def test_cuda_runtime_every_lane_holds_both_quotients(
    group: int, tmp_path: Path
) -> None:
    # The DSL reads a kernel's source from its file.
    path = tmp_path / f"lane_quotients_runtime_{group}.py"
    path.write_text(_RUNTIME_KERNEL.format(group=group))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    blocks = 3
    threads = blocks * 64
    generator = torch.Generator().manual_seed(group)
    operands = torch.randn(
        threads // group, 4, dtype=torch.float64, generator=generator
    )
    operands[0] = torch.tensor([1.0, 0.0, -1.0, 0.0])
    operands[1] = torch.tensor([0.0, 0.0, float("inf"), 3.0])
    operands[2] = torch.tensor([1e-310, 3.0, 1e300, 1e-300])
    first, second = vars(module)["quotients"](operands.to(DEVICE), blocks)
    rows = torch.arange(threads) // group
    # Two warps a block, groups of every size in each: each thread holds its
    # group's two quotients, whichever half of the group it is in.
    assert torch.equal(
        _bits(first.cpu()), _bits((operands[:, 0] / operands[:, 1])[rows])
    )
    assert torch.equal(
        _bits(second.cpu()), _bits((operands[:, 2] / operands[:, 3])[rows])
    )
