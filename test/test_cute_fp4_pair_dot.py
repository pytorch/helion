from __future__ import annotations

import ast
import textwrap
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.fuse_fp4_pair_dot import fuse_fp4_pair_dot
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing.cute_codegen import cpu_bind
from helion._testing.nvfp4_gemv_args import nvfp4_gemv_args
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

# Statement lists and kernels rendered on the CPU; the tests that run a
# kernel are marked ``cuda``.
pytestmark = pytest.mark.cpu_only

_examples_nvfp4_gemv = import_example("nvfp4_gemv")
_nvfp4_gemv_fp4in_body = _examples_nvfp4_gemv._nvfp4_gemv_fp4in_body
reference_nvfp4_gemv_fp4in = _examples_nvfp4_gemv.reference_nvfp4_gemv_fp4in
swizzle_fp8_scales = _examples_nvfp4_gemv.swizzle_fp8_scales


def _config(groups: int, threads: int, **extra: object) -> helion.Config:
    return helion.Config(
        block_sizes=[1, groups],
        num_threads=[1, threads],
        cute_vector_widths=[1, 1],
        cute_lane_layouts=["blocked", "strided"],
        **extra,
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("threads", "extra"),
    [(64, {}), (32, {"cute_lane_unroll": 8}), (32, {"cute_tiles_per_block": 4})],
)
def test_fp4_group_dot_replaces_the_byte_chain(threads: int, extra: dict) -> None:
    """The sixteen decode/multiply/add steps of one group become one exact
    f16x2 dot of the two merged 8-byte vectors; the result is unchanged."""
    rows, kbytes = 256, 2048
    args, expected = nvfp4_gemv_args(rows, kbytes)
    config = _config(256, threads, **extra)
    kernel = helion.kernel(
        _nvfp4_gemv_fp4in_body, backend="cute", static_shapes=True, config=config
    )
    source = kernel.bind(args).to_code(config)
    assert "_cute_float4_e2m1fn_x16_dot_float32(_helion_literal_vec_" in source
    assert "_cute_float4_e2m1fn_x2_to_float32(" not in source
    kernel(*args)
    torch.testing.assert_close(args[4].float(), expected.float(), rtol=0, atol=0)


@pytest.mark.cuda
def test_fp4_group_dot_is_exact_at_the_largest_products() -> None:
    """Every product is 36 (6 x 6) or -36: the sixteen-term sums reach the
    f16 quarter-resolution limit the helper relies on, and the kernel's f32
    result still equals the reference exactly."""
    rows, kbytes = 64, 2048
    groups = kbytes // 8
    # 0x7 encodes +6.0 and 0xF encodes -6.0 in E2M1; alternate signs by row.
    weight = torch.full((rows, kbytes), 0x77, dtype=torch.uint8, device=DEVICE)
    weight[1::2] = 0xFF
    weight[2::4, : kbytes // 2] = 0xF7
    weight = weight.view(torch.float4_e2m1fn_x2)
    x = torch.full((kbytes,), 0x77, dtype=torch.uint8, device=DEVICE)
    x = x.view(torch.float4_e2m1fn_x2)
    wscale = swizzle_fp8_scales(
        torch.ones(rows, groups, dtype=torch.float8_e4m3fn, device=DEVICE)
    )
    xscale = swizzle_fp8_scales(
        torch.ones(1, groups, dtype=torch.float8_e4m3fn, device=DEVICE)
    )
    expected = reference_nvfp4_gemv_fp4in(weight, x, wscale, xscale)
    out = torch.empty(rows, dtype=torch.bfloat16, device=DEVICE)
    args = (
        weight.view(rows, groups, 8),
        x.view(groups, 8),
        wscale.reshape(-1),
        xscale.reshape(-1),
        out,
        1.0,
    )
    config = _config(256, 32)
    kernel = helion.kernel(
        _nvfp4_gemv_fp4in_body, backend="cute", static_shapes=True, config=config
    )
    assert "_cute_float4_e2m1fn_x16_dot_float32(" in kernel.bind(args).to_code(config)
    kernel(*args)
    torch.testing.assert_close(out.float(), expected.float(), rtol=0, atol=0)
    assert out.float().abs().max().item() == 256 * 16 * 36


def _chain(base: str) -> str:
    lines = [
        f"{base}",
        "W = cute.arch.load(p, ir.VectorType.get([8], cutlass.Uint8.mlir_type))",
        "X = cute.arch.load(q, ir.VectorType.get([8], cutlass.Uint8.mlir_type))",
    ]
    acc = "acc"
    for b in range(8):
        lines += [
            f"lw{b} = cutlass.Uint8(W[{b}])",
            f"pw{b} = _cute_float4_e2m1fn_x2_to_float32(lw{b})",
            f"wlo{b} = pw{b}[0]",
            f"whi{b} = pw{b}[1]",
            f"lx{b} = cutlass.Uint8(X[{b}])",
            f"px{b} = _cute_float4_e2m1fn_x2_to_float32(lx{b})",
            f"xlo{b} = px{b}[0]",
            f"xhi{b} = px{b}[1]",
            f"p{b}a = wlo{b} * xlo{b}",
            f"s{b}a = {acc} + p{b}a",
            f"p{b}b = whi{b} * xhi{b}",
            f"s{b}b = s{b}a + p{b}b",
        ]
        acc = f"s{b}b"
    lines.append(f"out = {acc} * scale")
    return "\n".join(lines)


def test_pass_requires_a_zero_start() -> None:
    fused = fuse_fp4_pair_dot(ast.parse(_chain("acc = cutlass.Float32(0.0)")).body)
    text = ast.unparse(ast.Module(body=fused, type_ignores=[]))
    assert "s7b = cutlass.Float32(_cute_float4_e2m1fn_x16_dot_float32(W, X))" in text
    assert "_cute_float4_e2m1fn_x2_to_float32" not in text
    assert text.count("cute.arch.load(") == 2
    # A running sum that does not start at zero rounds differently when
    # regrouped: the chain is left alone.
    kept = fuse_fp4_pair_dot(ast.parse(_chain("acc = other")).body)
    assert "_cute_float4_e2m1fn_x16_dot_float32" not in ast.unparse(
        ast.Module(body=kept, type_ignores=[])
    )
    # A zero that is overwritten before the chain is not a zero either.
    kept = fuse_fp4_pair_dot(
        ast.parse(_chain("acc = cutlass.Float32(0.0)\nacc = other")).body
    )
    assert "_cute_float4_e2m1fn_x16_dot_float32" not in ast.unparse(
        ast.Module(body=kept, type_ignores=[])
    )


_DOT = "_cute_float4_e2m1fn_x16_dot_float32"
_ZERO = "acc = cutlass.Float32(0.0)"
# The pass sees names, and the rename that follows it makes one variable of
# the names a loop or branch gives the value it carries.  (statements ahead
# of the chain, the names the rename merges, whether the chain may be fused)
_VARIABLES = {
    # A loop, a branch or a ``while`` adds to the sum under another name of it.
    "bound_by_a_loop": (
        f"{_ZERO}\nfor i in range(3):\n    v_0 = acc + other",
        {"acc": "acc", "v_0": "acc"},
        False,
    ),
    "bound_in_a_branch": (
        f"{_ZERO}\nif cond:\n    v_0 = acc + other",
        {"acc": "acc", "v_0": "acc"},
        False,
    ),
    "bound_by_a_while": (
        f"{_ZERO}\nwhile cond:\n    v_0 = acc + other",
        {"acc": "acc", "v_0": "acc"},
        False,
    ),
    # The same statements where ``v_0`` is no name of the sum's variable.
    "another_variable_bound": (
        f"{_ZERO}\nfor i in range(3):\n    v_0 = acc + other",
        {},
        True,
    ),
    # The zero itself is bound under another name of the variable.
    "zero_under_another_name": (
        "acc = other\nv_0 = cutlass.Float32(0.0)",
        {"acc": "acc", "v_0": "acc"},
        True,
    ),
    # The sum's name is not the one the rename gives its variable.
    "sum_under_another_name": (_ZERO, {"total": "total", "acc": "total"}, True),
    # The final sum is what a loop carries: its statement stays, fused.
    "final_sum_carried": (
        f"last = cutlass.Float32(1.0)\n{_ZERO}",
        {"last": "last", "s7b": "last"},
        True,
    ),
    # A partial sum, or a vector, is a name of a variable bound elsewhere.
    "partial_sum_bound_elsewhere": (
        f"{_ZERO}\nv_0 = other",
        {"s3b": "s3b", "v_0": "s3b"},
        False,
    ),
    "vector_bound_elsewhere": (
        f"{_ZERO}\nv_0 = other",
        {"W": "W", "v_0": "W"},
        False,
    ),
}


@pytest.mark.parametrize("name", _VARIABLES)
def test_pass_asks_its_questions_of_variables(name: str) -> None:
    prefix, renames, fused = _VARIABLES[name]
    body = fuse_fp4_pair_dot(ast.parse(_chain(prefix)).body, renames)
    text = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert (f"s7b = cutlass.Float32({_DOT}(W, X))" in text) == fused
    assert (_DOT in text) == fused


def test_a_loop_target_without_a_store_context_binds_its_variable() -> None:
    """A loop that a pass built may have a target with no Store context; it
    binds its variable all the same, here a name of a vector's variable."""
    body = ast.parse(_chain(f"{_ZERO}\nfor v_0 in range(2):\n    pass")).body
    (loop,) = [node for node in body if isinstance(node, ast.For)]
    loop.target = ast.Name("v_0", ast.Load())
    body = fuse_fp4_pair_dot(body, {"W": "W", "v_0": "W"})
    assert _DOT not in ast.unparse(ast.Module(body=body, type_ignores=[]))


# A zero ahead of the loop that holds the chain: (statements between the
# two, the rename map, whether the chain is fused).
_NESTED = {
    "nothing_binds_the_sum": ("", {"acc": "acc", "v_0": "acc"}, True),
    "a_loop_between_binds_it": (
        "for i in range(3):\n    v_0 = acc + other\n",
        {"acc": "acc", "v_0": "acc"},
        False,
    ),
    # The chain's last sum is the sum's variable: from its second pass on
    # the loop adds to what the pass before left.
    "the_chains_loop_binds_it": ("", {"acc": "acc", "s7b": "acc"}, False),
}


@pytest.mark.parametrize("name", _NESTED)
def test_a_zero_of_an_enclosing_block_reaches_a_nested_chain(name: str) -> None:
    # ... unless a statement between the two, or the loop, binds the sum's
    # variable.
    between, renames, fused = _NESTED[name]
    chain = textwrap.indent(_chain("pass"), "    ")
    source = f"{_ZERO}\n{between}for lane in range(4):\n{chain}\n"
    body = fuse_fp4_pair_dot(ast.parse(source).body, renames)
    assert (_DOT in ast.unparse(ast.Module(body=body, type_ignores=[]))) == fused


def _fp4_chain(w: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([w.size(0)], dtype=torch.float32, device=w.device)
    for tile_k in hl.tile(w.size(0)):
        contrib = hl.zeros([tile_k], dtype=torch.float32)
        for byte in hl.static_range(8):
            wlo, whi = hl.float4_e2m1fn_x2_to_float32(w[tile_k, byte])
            xlo, xhi = hl.float4_e2m1fn_x2_to_float32(x[tile_k, byte])
            contrib = contrib + wlo * xlo + whi * xhi
        out[tile_k] = contrib
    return out


def _fp4_chain_after_a_loop(
    w: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([w.size(0)], dtype=torch.float32, device=w.device)
    for tile_k in hl.tile(w.size(0)):
        contrib = hl.zeros([tile_k], dtype=torch.float32)
        for r in hl.grid(y.size(1)):
            contrib = contrib + y[tile_k, r]
        for byte in hl.static_range(8):
            wlo, whi = hl.float4_e2m1fn_x2_to_float32(w[tile_k, byte])
            xlo, xhi = hl.float4_e2m1fn_x2_to_float32(x[tile_k, byte])
            contrib = contrib + wlo * xlo + whi * xhi
        out[tile_k] = contrib
    return out


def _fp4_chain_after_a_branch(
    w: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([w.size(0)], dtype=torch.float32, device=w.device)
    for tile_k in hl.tile(w.size(0)):
        contrib = hl.zeros([tile_k], dtype=torch.float32)
        if y[0, 0] > 0:
            contrib = contrib + y[tile_k, 0]
        for byte in hl.static_range(8):
            wlo, whi = hl.float4_e2m1fn_x2_to_float32(w[tile_k, byte])
            xlo, xhi = hl.float4_e2m1fn_x2_to_float32(x[tile_k, byte])
            contrib = contrib + wlo * xlo + whi * xhi
        out[tile_k] = contrib
    return out


def _fp4_chain_after_a_while(
    w: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([w.size(0)], dtype=torch.float32, device=w.device)
    for tile_k in hl.tile(w.size(0)):
        contrib = hl.zeros([tile_k], dtype=torch.float32)
        r = hl.zeros([], dtype=torch.int32)
        while r < y.size(1):
            contrib = contrib + y[tile_k, r]
            r = r + 1
        for byte in hl.static_range(8):
            wlo, whi = hl.float4_e2m1fn_x2_to_float32(w[tile_k, byte])
            xlo, xhi = hl.float4_e2m1fn_x2_to_float32(x[tile_k, byte])
            contrib = contrib + wlo * xlo + whi * xhi
        out[tile_k] = contrib
    return out


def _sum_inputs(device: torch.device | str) -> tuple[torch.Tensor, ...]:
    # Quarter multiples: every fp32 sum is exact, whatever the order of adds.
    generator = torch.Generator().manual_seed(0)
    w = torch.randint(0, 256, (64, 8), dtype=torch.uint8, generator=generator)
    x = torch.randint(0, 256, (64, 8), dtype=torch.uint8, generator=generator)
    y = torch.randint(1, 64, (64, 4), generator=generator).to(torch.float32) * 0.25
    return (
        w.view(torch.float4_e2m1fn_x2).to(device),
        x.view(torch.float4_e2m1fn_x2).to(device),
        y.to(device),
    )


def _group_dots(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    dequant = _examples_nvfp4_gemv._dequant_e2m1
    wb = w.view(torch.uint8).to(torch.int32)
    xb = x.view(torch.uint8).to(torch.int32)
    return (
        dequant(wb & 0xF) * dequant(xb & 0xF) + dequant(wb >> 4) * dequant(xb >> 4)
    ).sum(1)


def _no_rows(y: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(y[:, 0])


def _first_column(y: torch.Tensor) -> torch.Tensor:
    return y.select(1, 0)


def _row_sums(y: torch.Tensor) -> torch.Tensor:
    return y.sum(1)


# (kernel, what the sum holds ahead of the chain, whether that is zero)
_SUMS: list[
    tuple[Callable[..., torch.Tensor], Callable[[torch.Tensor], torch.Tensor], bool]
] = [
    (_fp4_chain, _no_rows, True),
    (_fp4_chain_after_a_loop, _row_sums, False),
    (_fp4_chain_after_a_branch, _first_column, False),
    (_fp4_chain_after_a_while, _row_sums, False),
]
_SUM_KERNEL = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}


@pytest.mark.parametrize(("fn", "zero"), [(fn, zero) for fn, _start, zero in _SUMS])
def test_a_sum_that_a_loop_or_branch_adds_to_is_no_zero_start(
    fn: Callable[..., torch.Tensor], zero: bool
) -> None:
    """The loop binds the sum under another name of its variable, so by name
    nothing writes it between the zero and the chain."""
    with cpu_render_target():
        bound = cpu_bind(helion.kernel(fn, **_SUM_KERNEL), _sum_inputs("cpu"))
        code = bound.to_code(bound.config_spec.default_config())
    kernel = code[code.index("@cute.kernel") :]
    assert (f"{_DOT}(" in kernel) == zero
    assert ("_cute_float4_e2m1fn_x2_to_float32(" in kernel) != zero


@pytest.mark.cuda
@pytest.mark.parametrize(("fn", "start", "zero"), _SUMS)
def test_an_fp4_chain_adds_to_what_its_sum_holds(
    fn: Callable[..., torch.Tensor],
    start: Callable[[torch.Tensor], torch.Tensor],
    zero: bool,
) -> None:
    w, x, y = args = _sum_inputs(DEVICE)
    out = helion.kernel(fn, **_SUM_KERNEL)(*args)
    torch.testing.assert_close(out, start(y) + _group_dots(w, x), rtol=0, atol=0)
