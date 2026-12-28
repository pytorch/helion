"""Fragment operand elements' view addresses as a lane base plus a constant
(``metal/element_offsets.py``): on the AST an element's block holds, and in
int4_gemm's fragment runs at 2 and 16 rows."""

from __future__ import annotations

import ast

import pytest
import torch

import helion
from helion._compiler.metal.element_offsets import split_element_offsets
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal_fragment import fragment_atom
from helion._testing.metal_fragment import fragment_config
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: A 16x16 atom's A element under two parts to a K index (``kperm`` 2).
_DECLS = (
    "_e_m = 16 * (_fi >> 4) + 8 * ((_fi >> 2) & 1) + _fm + _frag_sg * 16",
    "_e_k = 32 * _fs + 16 * ((_fi >> 3) & 1) + 4 * (_fn & 3) + 2 * (_fi & 3) + (_fn >> 2)",
)


def _split(
    source: str,
    decls: tuple[str, ...],
    step: int,
    element: int,
    names: tuple[str, ...] = ("_e_m", "_e_k", "_e_n"),
    clamped: tuple[str, ...] = ("_e_m", "_e_n"),
) -> str:
    body = ast.parse(source).body
    return ast.unparse(
        split_element_offsets(body, decls, step, element, names, clamped)
    )


def _same(source: str) -> str:
    """``source`` as :func:`_split`'s unparse writes it."""
    return ast.unparse(ast.parse(source))


def test_constants_last() -> None:
    # Element 5 of step 1: rows 8 + fm (+ the SIMD group's), K 32 + 2 + lane.
    got = _split(
        "v = tl.load(a + (static_cast(int, (o_m + _e_m)) * 64 + "
        "static_cast(int, (o_k + _e_k)) * 1), None)",
        _DECLS,
        1,
        5,
    )
    assert got == _same(
        "v = tl.load(a + (static_cast(int, (o_m + static_cast(int, _fm + _frag_sg * "
        "16))) * 64 + static_cast(int, (o_k + static_cast(int, 4 * (_fn & 3) + "
        "(_fn >> 2)))) * 1 + 546), None)"
    )
    # A wide view's long terms take the lane terms as int too: the SIMD
    # group's uint index would wrap an origin below 0 before the widening.
    wide = _split(
        "v = tl.load(a + (static_cast(long, (o_m + _e_m)) * s), None)", _DECLS, 1, 5
    )
    assert "static_cast(long, o_m + static_cast(int, _fm + _frag_sg * 16))" in wide


def test_distributes_and_types_runtime_strides() -> None:
    # A K out of natural order (``n_steps * (k) + _fs``) distributes; a wide
    # view's runtime stride takes the constant in ``long``; a masked load's
    # moved pointer splits alike.
    decls = ("_e_k = 2 * (_fn + (_fi & 1)) + _fs", "_e_n = 8 * (_fi >> 1) + _fn")
    got = _split(
        "v = tl.load(b + (static_cast(long, (o + _e_k)) * s + "
        "static_cast(long, (p + _e_n)) * 1), (o + _e_k) < e, other=0, "
        "_helion_inside=b + (static_cast(long, (o + _e_k)) * s + "
        "static_cast(long, (p + _e_n)) * 1))",
        decls,
        1,
        3,
    )
    lane = (
        "static_cast(long, (o + static_cast(int, 2 * _fn))) * s + "
        "static_cast(long, (p + static_cast(int, _fn))) * 1 + "
        "static_cast(long, 3) * s + 8"
    )
    assert got == _same(
        f"v = tl.load(b + ({lane}), (o + _e_k) < e, other=0, "
        f"_helion_inside=b + ({lane}))"
    )


def test_padded_rows_read_zero() -> None:
    # Rows clamped at an extent of 2: element 4 (row 8 + fm) lies past it at
    # every lane and reads 0; element 0 (row fm) loads, its row clamped.
    load = (
        "v = static_cast(bfloat, tl.load(a + (static_cast(int, ((o_m + _e_m) if "
        "(o_m + _e_m) < 2 else o_m)) * 64 + static_cast(int, (o_k + _e_k)) * 1), None))"
    )
    assert _split(load, _DECLS, 0, 4) == "v = static_cast(bfloat, 0)"
    kept = _split(load, _DECLS, 0, 0)
    assert "o_m + _e_m if o_m + _e_m < 2 else o_m" in kept
    # An extent known only at run time keeps every load.
    runtime = load.replace("< 2", "< m")
    assert "tl.load" in _split(runtime, _DECLS, 0, 4)
    # So does a row whose lane terms may be negative: a name other than
    # the lane indices and the SIMD group's.
    signed = ("_e_m = 8 * ((_fi >> 2) & 1) + q", _DECLS[1])
    assert "tl.load" in _split(load, signed, 0, 4)


def test_only_given_dims() -> None:
    # A position outside ``names`` (a dim adding a base from data) keeps its
    # term; one outside ``clamped`` (a dim not clamped at its extent) keeps
    # its load.
    load = (
        "v = tl.load(a + (static_cast(int, (o_m + _e_m)) * 64 + "
        "static_cast(int, (o_k + _e_k)) * 1), None)"
    )
    kept = _split(load, _DECLS, 1, 5, names=("_e_m",))
    assert "static_cast(int, o_k + _e_k)" in kept
    assert "_fm + _frag_sg * 16" in kept
    clamped = (
        "v = static_cast(bfloat, tl.load(a + (static_cast(int, ((o_m + _e_m) if "
        "(o_m + _e_m) < 2 else o_m)) * 64), None))"
    )
    assert "tl.load" in _split(clamped, _DECLS, 0, 4, clamped=())
    # Constants summing past int over two int terms (each fits) keep the
    # offset as it is; so does a runtime stride on an int term.
    big = (
        "v = tl.load(a + (static_cast(int, (o_m + _e_m)) * 268435455 + "
        "static_cast(int, (o_k + _e_k)) * 1), None)"
    )
    assert _split(big, _DECLS, 1, 12) == _same(big)
    runtime = "v = tl.load(a + (static_cast(int, (o_m + _e_m)) * s), None)"
    assert _split(runtime, _DECLS, 0, 4) == _same(runtime)
    # A wide view's constant past long (a literal clang would reject) keeps
    # the offset too.
    huge = (
        "v = tl.load(a + (static_cast(long, (o_k + _e_k)) * 1152921504606846976), None)"
    )
    assert _split(huge, _DECLS, 0, 8) == _same(huge)
    # Exactly 2**63 (constant 16 times 2**59) is past long already.
    edge = huge.replace("1152921504606846976", "576460752303423488")
    assert _split(edge, _DECLS, 0, 8) == _same(edge)


def test_negative_begin_masks() -> None:
    # A tile loop that begins below 0 masks its dim rather than clamping it
    # (``fragment_mma._dim_mode``): a position past the extent would read at
    # the tile's origin, below 0.
    @helion.kernel(backend="metal", static_shapes=True)
    def shifted(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        m, k = a.size()
        _, n = b.size()
        out = torch.zeros([m, n], dtype=torch.float32, device=a.device)
        for tile_m, tile_n in hl.tile([0, -1], [m, n]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc
        return out

    with fragment_atom(False):
        msl = render_msl(
            shifted,
            (torch.randn(8, 16), torch.randn(16, 9)),
            fragment_config([8, 16, 8]),
        )
    assert "_helion_masked(b[" in msl
    assert ": offset_1)" not in msl


def test_leaves_other_terms() -> None:
    # A term over a name no declaration gives, or a declaration whose term
    # reads both kinds, stays.
    source = "v = tl.load(a + (static_cast(int, (o + q)) * 4), None)"
    assert _split(source, _DECLS, 0, 1) == _same(source)
    mixed = ("_e_k = _fn * _fi",)
    source = "v = tl.load(a + (static_cast(int, (o + _e_k)) * 4), None)"
    assert _split(source, mixed, 0, 1) == _same(source)


@pytest.mark.m5
def test_int4_gemm() -> None:
    # 16x16-atom runs at 2 rows: rows 8 to 15 of each A fragment read 0, 8
    # elements a step over the tile's 2 steps; at 16 rows every element
    # loads, its K constant last.
    kernel = helion.kernel(
        import_example("int4_gemm").matmul_bf16_int4.fn,
        backend="metal",
        static_shapes=True,
    )
    b = torch.randint(-128, 127, (128, 64), dtype=torch.int8)
    config = fragment_config([32, 16, 32], num_warps=2)
    with fragment_atom(True):
        two = render_msl(kernel, (torch.randn(2, 256, dtype=torch.bfloat16), b), config)
        sixteen = render_msl(
            kernel, (torch.randn(16, 256, dtype=torch.bfloat16), b), config
        )
    zero = "_frag_a[_fi] = as_type<ushort>(static_cast<bfloat>(0));"
    assert two.count(zero) == 16
    assert zero not in sixteen
    assert "static_cast<int>(((4 * (_fn & 3)) + (_fn >> 2)))))) + 2)]" in sixteen
