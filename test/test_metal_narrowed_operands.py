"""A 16-bit matmul operand that rounds a float32 load (``x.to(float16)``) is
read as the float32 view it rounds (``mpp_matmul._Operand.narrowed``), the
way a 16-bit view is read, each element rounded where a lane reads it or
where the threads copy it into a tile.  Renders on CPU tensors
(``helion._testing.metal.render_msl``), with no Apple GPU;
``test_metal_narrowed_operands_mps.py`` runs the kernels."""

from __future__ import annotations

import itertools
from unittest import mock

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal import mpp_matmul
from helion._testing import TestCase
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal_fragment import fragment_atom
from helion._testing.metal_fragment import fragment_config
from helion._testing.metal_fragment import fragment_transposed
from helion._testing.metal_fragment import narrowed_codes_mm
from helion._testing.metal_fragment import narrowed_mm
from helion._testing.metal_fragment import narrowed_offset_mm
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

_TYPES = {torch.float16: "half", torch.bfloat16: "bfloat"}
F32 = torch.float32


@helion.kernel(backend="metal", static_shapes=True)
def narrowed_chain(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``w @ (x @ (y / 2))`` over M tiles: each tile's product, x rounded to
    half beside the computed rhs ``y * 0.5``, is the rhs of the accumulating
    matmul (a chain)."""
    m = x.size(0)
    hl.specialize(x.size(1))
    n = y.size(1)
    d = hl.specialize(w.size(0))
    out = torch.empty([d, n], dtype=F32, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([d, tile_n], dtype=F32)
        for tile_m in hl.tile(m):
            s = torch.addmm(
                hl.zeros([tile_m, tile_n], dtype=F32),
                x[tile_m, :].to(torch.float16),
                y[:, tile_n] * 0.5,
            )
            acc = torch.addmm(acc, w[:, tile_m], s.to(torch.float16))
        out[:, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def narrowed_row_max(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """The row max of ``narrowed_codes_mm``'s product, a row value of its
    accumulator."""
    m, k = x.size()
    n = codes.size(0)
    out = torch.empty([m], dtype=F32, device=x.device)
    for tile_m in hl.tile(m):
        best = hl.full([tile_m], float("-inf"), dtype=F32)
        for tile_n in hl.tile(n):
            acc = hl.zeros([tile_m, tile_n], dtype=F32)
            for tile_k in hl.tile(k):
                w = codes[tile_n, tile_k].to(scales.dtype) * scales[tile_n, None]
                acc = torch.addmm(acc, x[tile_m, tile_k].to(scales.dtype), w.T)
            best = torch.maximum(best, torch.amax(acc, -1))
        out[tile_m] = best
    return out


@helion.kernel(backend="metal", static_shapes=True)
def narrowed_row_max_beside(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``narrowed_row_max`` beside a second product over the same M tile,
    1 + the same product, which is only stored."""
    m, k = x.size()
    n = codes.size(0)
    out = torch.empty([m], dtype=F32, device=x.device)
    full = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m in hl.tile(m):
        best = hl.full([tile_m], float("-inf"), dtype=F32)
        for tile_n in hl.tile(n):
            acc = hl.zeros([tile_m, tile_n], dtype=F32)
            other = hl.full([tile_m, tile_n], 1.0, dtype=F32)
            for tile_k in hl.tile(k):
                w = codes[tile_n, tile_k].to(scales.dtype) * scales[tile_n, None]
                xs = x[tile_m, tile_k].to(scales.dtype)
                acc = torch.addmm(acc, xs, w.T)
                other = torch.addmm(other, xs, w.T)
            best = torch.maximum(best, torch.amax(acc, -1))
            full[tile_m, tile_n] = other
        out[tile_m] = best
    return out, full


@helion.kernel(backend="metal", static_shapes=True)
def narrowed_carry_beside(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``narrowed_codes_mm``'s product, only stored, beside a row value
    carried over the N loop that reads no matmul result."""
    m, k = x.size()
    n = codes.size(0)
    out = torch.empty([m], dtype=F32, device=x.device)
    full = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m in hl.tile(m):
        total = hl.zeros([tile_m], dtype=F32)
        for tile_n in hl.tile(n):
            acc = hl.zeros([tile_m, tile_n], dtype=F32)
            for tile_k in hl.tile(k):
                w = codes[tile_n, tile_k].to(scales.dtype) * scales[tile_n, None]
                acc = torch.addmm(acc, x[tile_m, tile_k].to(scales.dtype), w.T)
            total = total + bias[tile_m]
            full[tile_m, tile_n] = acc
        out[tile_m] = total
    return out, full


@helion.kernel(backend="metal", static_shapes=True)
def narrowed_fold(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """``narrowed_codes_mm`` with each K tile's product folded into the
    carry (``acc = acc + product``), a fold of the product's group."""
    m, k = x.size()
    n = codes.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            w = codes[tile_n, tile_k].to(scales.dtype) * scales[tile_n, None]
            xs = x[tile_m, tile_k].to(scales.dtype)
            acc = acc + hl.dot(xs, w.T, out_dtype=F32)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def narrowed_from_offset(x: torch.Tensor, y: torch.Tensor, k0: int) -> torch.Tensor:
    """x[:, k0:] @ y[k0:] from an offset known only at runtime, x rounded to
    y's dtype."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k0, k):
            acc = torch.addmm(acc, x[tile_m, tile_k].to(y.dtype), y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def _codes_args(dtype: torch.dtype, k: int = 128) -> tuple[torch.Tensor, ...]:
    """x [64, k] float32, int8 codes [64, k] and their per-row scales."""
    return (
        torch.randn(64, k),
        torch.randint(-8, 8, (64, k), dtype=torch.int8),
        torch.rand(64).to(dtype),
    )


def _mm_args(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """x [64, 128] float32 and w [64, 128] of ``dtype``."""
    return torch.randn(64, 128), torch.randn(64, 128).to(dtype)


class TestNarrowedOperands(TestCase):
    def test_transposed_view(self) -> None:
        """Beside a computed weight the group is transposed, as beside a
        16-bit x: a lane reads each of x's elements from the float32 tensor
        and rounds it to the operand's type, the K tail masked to 0 as a
        view's is."""
        for dtype, k in ((torch.float16, 128), (torch.bfloat16, 120)):
            with self.subTest(dtype=dtype):
                args = _codes_args(dtype, k)
                config = fragment_config([32, 32, 32])
                with fragment_atom(False):
                    msl = render_msl(narrowed_codes_mm, args, config)
                    plain = render_msl(
                        narrowed_codes_mm, (args[0].to(dtype), *args[1:]), config
                    )
                self.assertTrue(fragment_transposed(plain))
                self.assertTrue(fragment_transposed(msl))
                read = (
                    r"_frag_b\[_fi >> 1\]\.thread_elements\(\)\[_fi & 1\] = "
                    rf"static_cast<float>\(static_cast<{_TYPES[dtype]}>\("
                )
                masked = r"_helion_masked\(x\[" if k % 32 else r"x\["
                self.assertRegex(msl, read + masked)

    @pytest.mark.m5
    def test_vector_reads(self) -> None:
        """On the 16x16 atom a lane reads four adjacent K positions of x as
        one float4 and rounds them together to the fragments' type, a
        bfloat kept as its bits."""
        for dtype, read in (
            (torch.float16, "const half4 _fv = half4(float4("),
            (torch.bfloat16, "const ushort4 _fv = as_type<ushort4>(bfloat4(float4("),
        ):
            with self.subTest(dtype=dtype):
                with fragment_atom(True):
                    msl = render_msl(
                        narrowed_mm, _mm_args(dtype), fragment_config([32, 32, 32])
                    )
                self.assertIn(
                    f"{read}*reinterpret_cast<device const packed_float4*>(x + ", msl
                )

    @pytest.mark.m5
    def test_staged(self) -> None:
        """With ``metal_fragment_stage`` the threads copy x into a tile of
        the operand's type, four float32 elements at a time, each rounded,
        so the runs load the tile as a 16-bit view's, a pipelined copy's
        registers holding the rounded bits."""
        for dtype, atom in itertools.product(_TYPES, (False, True)):
            with self.subTest(dtype=dtype, nax=atom):
                config = fragment_config(
                    [32, 32, 32], metal_fragment_stage=True, range_num_stages=[2]
                )
                with fragment_atom(atom):
                    msl = render_msl(narrowed_mm, _mm_args(dtype), config)
                t = _TYPES[dtype]
                self.assertIn(f"threadgroup {t} _frag_tile[", msl)
                self.assertIn(
                    f"_next = as_type<ushort4>({t}4(float4(*reinterpret_cast"
                    "<device const packed_float4*>(x + ",
                    msl,
                )
                self.assertNotIn("simdgroup_matrix<float, 8, 8> _frag_w;", msl)

    def test_mpp_grid(self) -> None:
        """An MPP launch of several SIMD groups takes the grid run it takes
        over a 16-bit x: each lane reads its elements of x from the float32
        tensor and rounds them to the op's input type, a bfloat as the
        register operands' elements are (``helion_bf16_cast``)."""
        for dtype, rounded in (
            (torch.float16, "static_cast<half>(_mst0_x["),
            (torch.bfloat16, "helion_bf16_cast(_mst0_x["),
        ):
            with self.subTest(dtype=dtype):
                args = _codes_args(dtype)
                config = helion.Config(
                    block_sizes=[64, 32, 64], metal_matmul="mpp", num_warps=4
                )
                msl = render_msl(narrowed_codes_mm, args, config)
                plain = render_msl(
                    narrowed_codes_mm, (args[0].to(dtype), *args[1:]), config
                )
                self.assertIn(f"const device {_TYPES[dtype]}* _mst0_x = x + ", plain)
                self.assertIn("const device float* _mst0_x = x + ", msl)
                self.assertIn(rounded, msl)

    def test_tiles_only(self) -> None:
        """A float32 load along a dim that isn't a tile (here K at an offset,
        ``tile_k.index + c``) stays a computed operand: a view's extent along
        such a dim may be the tensor's rather than its loop's end
        (``mpp_matmul._narrowed_view``)."""
        args = (torch.randn(16, 48), torch.randn(16, 40).half())
        with fragment_atom(False):
            msl = render_msl(narrowed_offset_mm, args, fragment_config([16, 16, 16]))
        self.assertIn("_mpp_fv_0", msl)
        self.assertNotIn("static_cast<half>(x[", msl)
        self.assertNotIn("static_cast<half>(_helion_masked(x[", msl)

    def test_row_split_keeps_computed(self) -> None:
        """A config that splits the grid rows over SIMD groups keeps x a
        computed operand, untransposed, as it compiled before: as a view x
        would transpose the group and move the split rows from M (32, four
        8-row shares) to N (16, which four SIMD groups can't share)."""
        args = _codes_args(torch.float16)
        with fragment_atom(False):
            split = render_msl(
                narrowed_codes_mm,
                args,
                fragment_config([32, 16, 32], metal_fragment_row_split=4),
            )
            whole = render_msl(narrowed_codes_mm, args, fragment_config([32, 16, 32]))
        self.assertFalse(fragment_transposed(split))
        self.assertNotIn("static_cast<half>(x[", split)
        self.assertTrue(fragment_transposed(whole))

    def test_result_reads_keep_rows(self) -> None:
        """Where the kernel holds row values (a row max, a carried row sum
        that reads no matmul) or some group's result is read besides by its
        element loops (another matmul's operand), every group keeps a
        float32 x cast to half computed and untransposed, also one whose
        result is only stored, and the kernel compiles as before; over a
        16-bit x, a view beside the computed rhs, the transposed group is
        refused as before."""
        cases = (
            (
                narrowed_chain,
                lambda dt: (
                    torch.randn(64, 32).to(dt),
                    torch.randn(32, 64).half(),
                    torch.randn(16, 64).half(),
                ),
                fragment_config([32, 32]),
            ),
            (
                narrowed_row_max,
                lambda dt: (
                    torch.randn(32, 64).to(dt),
                    torch.randint(-8, 8, (64, 64), dtype=torch.int8),
                    torch.rand(64).half(),
                ),
                fragment_config([32, 32, 32]),
            ),
            # The stored product's group transposed would put N in the rows
            # the row max's line holds over the same M tile.
            (
                narrowed_row_max_beside,
                lambda dt: (
                    torch.randn(32, 64).to(dt),
                    torch.randint(-8, 8, (64, 64), dtype=torch.int8),
                    torch.rand(64).half(),
                ),
                fragment_config([32, 32, 32]),
            ),
            # The same over a line that reads no matmul's result.
            (
                narrowed_carry_beside,
                lambda dt: (
                    torch.randn(32, 64).to(dt),
                    torch.randint(-8, 8, (64, 64), dtype=torch.int8),
                    torch.rand(64).half(),
                    torch.randn(32),
                ),
                fragment_config([32, 32, 32]),
            ),
        )
        for kernel, args, config in cases:
            with self.subTest(kernel=kernel.name), fragment_atom(False):
                msl = render_msl(kernel, args(torch.float32), config)
                self.assertNotIn("static_cast<half>(x[", msl)
                with self.assertRaisesRegex(
                    exc.BackendUnsupported, "transposed for its computed rhs"
                ):
                    render_msl(kernel, args(torch.float16), config)

    def test_fold_takes_the_products_lhs(self) -> None:
        """A per-K-tile product folded into its carry keeps a float32 x cast
        to half computed, and its fold reads the product at the same slots,
        both untransposed (``mpp_matmul._keep_rows``), as the kernel
        compiled before; over a 16-bit x both stay transposed."""
        args = _codes_args(torch.float16)
        for blocks in ([16, 32, 32], [32, 32, 32]):
            with self.subTest(blocks=blocks), fragment_atom(False):
                config = fragment_config(blocks)
                msl = render_msl(narrowed_fold, args, config)
                plain = render_msl(narrowed_fold, (args[0].half(), *args[1:]), config)
                self.assertFalse(fragment_transposed(msl))
                self.assertNotIn("static_cast<half>(x[", msl)
                self.assertTrue(fragment_transposed(plain))

    def test_refused_views_plan_computed(self) -> None:
        """A fragment pass whose planner refuses the views is generated
        again with every rounded float32 load computed (``MetalRetry``), as
        the search plans its facts then, so the config compiles as before."""

        def refuse(*args: object, **kwargs: object) -> None:
            raise exc.BackendUnsupported("metal", "the views are refused")

        args = _codes_args(torch.float16)
        with fragment_atom(False), mock.patch.object(mpp_matmul, "_note_rows", refuse):
            msl = render_msl(narrowed_codes_mm, args, fragment_config([32, 32, 32]))
        self.assertFalse(fragment_transposed(msl))
        self.assertNotIn("static_cast<half>(x[", msl)

    @pytest.mark.m5
    def test_tiles_over_budget_plan_computed(self) -> None:
        """A staged config whose tiles, x's beside w's, would not fit the
        threadgroup memory is generated again with x computed, which stages
        w's tile alone, as it compiled before; over a half x, whose view is
        staged either way, the same config is refused as before."""
        x, w = torch.randn(64, 128), torch.randn(64, 128).half()
        config = fragment_config([64, 64, 128], metal_fragment_stage=True)
        for atom in (False, True):
            with self.subTest(nax=atom), fragment_atom(atom):
                msl = render_msl(narrowed_mm, (x, w), config)
                self.assertEqual(msl.count("threadgroup half _frag_tile"), 1)
                self.assertNotIn("_next = as_type<ushort4>(half4(float4(", msl)
                with self.assertRaisesRegex(
                    exc.BackendUnsupported, "bytes of threadgroup memory"
                ):
                    render_msl(narrowed_mm, (x.half(), w), config)

    def test_stage_slots_unchanged(self) -> None:
        """A K loop between runtime bounds loads a tile ahead only through
        tile copies of every operand: a float32 x cast to half gives it no
        ``range_num_stages`` slot, as when x was computed, so saved configs
        keep their length; a half x, a view, gives it one."""
        y = torch.randn(48, 16).half()
        for x, slots in ((torch.randn(16, 48), 0), (torch.randn(16, 48).half(), 1)):
            with self.subTest(dtype=x.dtype):
                spec = narrowed_from_offset.bind((x, y, 16)).config_spec
                self.assertEqual(len(spec.range_num_stages), slots)
