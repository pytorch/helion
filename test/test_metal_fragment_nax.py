"""The M5's 16x16 fragment atom (``fragment_mma.FragmentAtom``): fragment
runs as ``matmul2d`` of 16x16x32 at SIMD-group scope on cooperative tensors
copied from a lane's registers, which a plan takes on a GPU whose neural
accelerators run half inputs fast when every group's operands are half or
bfloat, its tiles whole 16x16 blocks (a SIMD group's share of the rows
included) and its K tiles whole 32-deep steps (``fragment_mma.nax_refusal``);
any other plan keeps the 8x8 atom.  Renders on CPU tensors with the atom
forced (``helion._testing.metal_fragment.fragment_atom``), with no Apple GPU;
``test_metal_fragment_mma.py`` runs the kernels on an M5."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal.search_surface import MetalSearchSurface
from helion._compiler.metal.search_surface import matmul_choices
from helion._testing import TestCase
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal_fragment import fragment_atom
from helion._testing.metal_fragment import fragment_config
from helion._testing.metal_fragment import fragment_transposed
from helion._testing.metal_fragment import seeded_rhs
from helion._testing.metal_fragment import views_epilogue
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

BF16 = torch.bfloat16
F32 = torch.float32
attention = helion.kernel(
    import_example("attention").attention.fn,
    backend="metal",
    static_shapes=True,
    fast_math=True,
)


@helion.kernel(backend="metal", static_shapes=True)
def addmm_beside_dot(
    x: torch.Tensor, y: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """x @ y over a K loop beside an ``hl.dot`` over a ':' K, a @ b."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    dotted = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        dotted[tile_m, tile_n] = hl.dot(a[tile_m, :], b[:, tile_n], out_dtype=F32)
    return out, dotted


def _render(
    kernel: helion.Kernel, args: tuple[object, ...], config: helion.Config
) -> str:
    with fragment_atom(True):
        return render_msl(kernel, args, config)


def _descriptors(msl: str) -> set[str]:
    """The 16x16 atom's descriptors' transpose flags, ``"<left>, <right>"``."""
    return set(re.findall(r"matmul2d_descriptor\(16, 16, 32, (\w+, \w+), false,", msl))


def _views(k_unit_rhs: bool = False) -> tuple[torch.Tensor, ...]:
    """``views_epilogue``'s operands: x 32x64, y 64x32 (a transposed 32x64
    when ``k_unit_rhs``, K its unit-stride dim), bias 32."""
    x = torch.randn(32, 64, dtype=BF16)
    y = (
        torch.randn(32, 64, dtype=BF16).T
        if k_unit_rhs
        else torch.randn(64, 32, dtype=BF16)
    )
    return x, y, torch.randn(32)


def _attention_args(dtype: torch.dtype = BF16) -> tuple[torch.Tensor, ...]:
    return tuple(torch.randn(1, 2, 128, 64, dtype=dtype) for _ in range(3))


class TestFragmentNax(TestCase):
    def test_views(self) -> None:
        """A 32x32 tile over two 32-deep K steps: four accumulator blocks,
        eight ops, a lane's 32 float elements; the epilogue reads each
        element's column as the atom's lane holds it."""
        msl = _render(views_epilogue, _views(), fragment_config([32, 32, 64]))
        self.assertEqual(msl.count("_nax_op.run(_nax_a, _nax_b, _nax_c);"), 8)
        # The destination names its operands' types without the address
        # space decltype keeps in MLX's template function (test_metal_export_mlx).
        self.assertIn("metal::remove_addrspace_t<decltype(_nax_a)>", msl)
        self.assertEqual(_descriptors(msl), {"false, false"})
        self.assertIn("float acc[32];", msl)
        self.assertIn("int _e_n = 16 * ((_fi >> 3) % 2) + 2 * _fn + (_fi & 3);", msl)
        self.assertIn(
            "int _e_m = 16 * ((_fi >> 3) / 2) + 8 * ((_fi >> 2) & 1) + _fm;", msl
        )
        self.assertNotIn("simdgroup_multiply_accumulate", msl)
        self.assertNotIn("simdgroup_float8x8", msl)

    def test_b_transposed(self) -> None:
        """A rhs whose K is its unit-stride dim is the op's transposed B, so
        a lane's four adjacent elements are adjacent in memory."""
        msl = _render(
            views_epilogue, _views(k_unit_rhs=True), fragment_config([32, 32, 64])
        )
        self.assertEqual(_descriptors(msl), {"false, true"})
        self.assertIn("int _e_n = 16 * (_fi >> 4) + 8 * ((_fi >> 2) & 1) + _fm;", msl)
        self.assertIn(
            "int _e_k = 32 * _fs + 16 * ((_fi >> 3) & 1) + 2 * _fn + (_fi & 3);", msl
        )

    def test_transposed(self) -> None:
        """A computed rhs is the MMA's A (``fragment_mma.transposed``) on the
        16x16 atom too, its rows over N."""
        x, y, _ = _views()
        msl = _render(
            seeded_rhs, (x, y, torch.randn(32, 32)), fragment_config([32, 32, 64])
        )
        self.assertTrue(fragment_transposed(msl))
        self.assertEqual(msl.count("_nax_op.run("), 8)

    def test_attention(self) -> None:
        """Attention over two SIMD groups of 16 rows: P built in place from
        the scores' blocks (block column ``2 _fs + half`` of the source),
        the row max and sum folded over a lane's eight elements of each of
        its two rows, then lanes 1 and 8 apart; k read as the transposed B,
        v as the plain one."""
        config = fragment_config(
            [1, 32, 32], metal_fragment_row_split=2, metal_fragment_hoist=True
        )
        msl = _render(attention, _attention_args(), config)
        # QK^T: two blocks of scores over two steps; PV: four blocks, one step.
        self.assertEqual(msl.count("_nax_op.run("), 8)
        self.assertEqual(_descriptors(msl), {"false, true", "false, false"})
        self.assertIn(
            "(8 * ((_fi >> 4) * 2 + 2 * _fs + ((_fi >> 3) & 1)) + (_fi & 7))", msl
        )
        self.assertIn("int _e_n = 16 * 1 + 2 * _fn + 3;", msl)
        self.assertIn("simd_shuffle_xor(_lr, 8)", msl)
        self.assertIn("_frag_sg * 16", msl)
        # The hoisted q's 16 elements of each of its two steps, kept as
        # bfloat bits (test_element_storage).
        self.assertIn("ushort _frag_h0_0[32];", msl)

    def test_head_dim_256(self) -> None:
        """A ':' K of 256 (attention's head_dim 256, Gemma 2's and 3's) is
        32 of the 8x8 atom's steps, past their unrolled bound, but 8 of the
        16x16 atom's: the search offers fragments where a plan may take
        that atom, and a run over two SIMD groups of 16 rows takes it; a
        plan that keeps the 8x8 atom (8 rows a SIMD group) is refused when
        its run is built, as is every fragment config without the 16x16
        atom."""
        args = tuple(torch.randn(1, 2, 128, 256, dtype=BF16) for _ in range(3))
        for nax in (True, False):
            with self.subTest(nax=nax), fragment_atom(nax):
                # A bound kernel keeps the config spec of its first bind.
                attention.reset()
                choices = matmul_choices(attention.bind(args).config_spec)
                self.assertEqual("fragment" in choices, nax, choices)
        msl = _render(
            attention, args, fragment_config([1, 32, 32], metal_fragment_row_split=2)
        )
        # QK^T: two blocks of scores over eight steps; PV: sixteen blocks.
        self.assertEqual(msl.count("_nax_op.run("), 32)
        for nax, split, message in (
            (True, 4, r"\(max 16\); the 16x16 atom takes this ':' K in 32-deep"),
            (False, 2, r"a matmul over a ':' K: .* 32 MMA steps are unrolled"),
        ):
            with self.subTest(nax=nax, row_split=split), fragment_atom(nax):
                config = fragment_config([1, 32, 32], metal_fragment_row_split=split)
                with self.assertRaisesRegex(exc.BackendUnsupported, message):
                    render_msl(attention, args, config)

    def test_dot_over_whole_k(self) -> None:
        """An ``hl.dot`` over a ':' K of 256 keeps the 8x8 atom's bound, so
        it stays on the scalar contraction whichever atom the kernel's aten
        matmul takes: the 8x8 one at a 16-deep K block (two steps of each
        of 16 blocks), the 16x16 one at a 32-deep block (one step of each
        of 4)."""
        args = (
            torch.randn(32, 64, dtype=BF16),
            torch.randn(64, 32, dtype=BF16),
            torch.randn(32, 256, dtype=BF16),
            torch.randn(256, 32, dtype=BF16),
        )
        for k_block, mma, count in (
            (16, "simdgroup_multiply_accumulate(", 32),
            (32, "_nax_op.run(", 4),
        ):
            with self.subTest(k_block=k_block):
                config = fragment_config([32, 32, k_block])
                msl = _render(addmm_beside_dot, args, config)
                self.assertEqual(msl.count(mma), count)

    def test_element_storage(self) -> None:
        """A lane keeps bfloat fragment elements as their bits, which the
        copies into the op's tensors read back (Metal miscompiles thread
        arrays of bfloat), and half ones as half."""
        x, y, bias = _views()
        for dtype, kept in ((BF16, "ushort"), (torch.float16, "half")):
            with self.subTest(dtype=dtype):
                args = (x.to(dtype), y.to(dtype), bias)
                msl = _render(views_epilogue, args, fragment_config([32, 32, 64]))
                self.assertRegex(msl, rf"\n\s*{kept} _frag_[ab]\[32\];")
                self.assertNotRegex(msl, r"bfloat _frag_\w+\[")
                self.assertEqual("as_type<bfloat>(" in msl, dtype == BF16)

    def test_stage(self) -> None:
        """Tile sides load each element from their threadgroup tile at its
        position, with no ``simdgroup_load``."""
        msl = _render(
            views_epilogue,
            _views(),
            fragment_config([32, 32, 64], metal_fragment_stage=True),
        )
        self.assertNotIn("simdgroup_load", msl)
        self.assertRegex(msl, r"_frag_a\[0\] = as_type<ushort>\(_frag_tile\w*\[\(")
        self.assertEqual(msl.count("_nax_op.run("), 8)

    def test_split(self) -> None:
        """SIMD groups splitting the K loop add a lane's elements of the
        others' accumulators, one threadgroup slot per element and lane."""
        msl = _render(
            views_epilogue, _views(), fragment_config([32, 32, 32], num_warps=2)
        )
        self.assertIn("acc[31] = 0.0f;", msl)
        self.assertRegex(
            msl,
            r"acc\[31\] \+= _frag_split\w*\[\(_s \* 32 \+ 31\) \* 32 \+ _frag_lane\];",
        )

    def test_seeds(self) -> None:
        """Where the runs can take the 16x16 atom, the search's first seeds
        are configs it takes: 16 rows for each of 8 (then 4) SIMD groups,
        32-wide key tiles, q built before the key loop and the query block
        the fastest grid dim; the 8-SIMD-group seed stages k and v and
        loads each key tile one ahead, the 4-SIMD-group one loads each
        lane's elements.  A row split whose SIMD groups the rows can't give
        16 each keeps the 8x8 seed (64 queries over 8).  Float operands, or
        a GPU without the atom, keep the 8x8 seeds."""
        fn = import_example("attention").attention.fn
        # (nax, dtype, queries, [(block sizes, row split, 16x16 atom)]).
        cases = [
            (True, BF16, 256, [([1, 128, 32], 8, True), ([1, 64, 32], 4, True)]),
            (True, BF16, 64, [([1, 64, 16], 8, False), ([1, 64, 32], 4, True)]),
            (True, F32, 256, [([1, 64, 16], 8, False), ([1, 32, 16], 4, False)]),
            (False, BF16, 256, [([1, 64, 16], 8, False), ([1, 32, 16], 4, False)]),
        ]
        for nax, dtype, queries, expected in cases:
            with (
                self.subTest(nax=nax, dtype=dtype, queries=queries),
                fragment_atom(nax),
            ):
                # A kernel of its own: a bind is cached with its facts.
                kernel = helion.kernel(
                    fn, backend="metal", static_shapes=True, fast_math=True
                )
                shape = (1, 4, queries, 128)
                args = tuple(torch.randn(*shape, dtype=dtype) for _ in range(3))
                seeds = MetalSearchSurface().seed_configs(kernel.bind(args).config_spec)
                featured = [
                    s.config
                    for s in seeds
                    if s.config.get("metal_fragment_row_split", 1) > 1
                ]
                self.assertEqual(seeds[0].config, featured[0])
                self.assertEqual(
                    [
                        (
                            c["block_sizes"],
                            c["metal_fragment_row_split"],
                            "loop_orders" in c,
                        )
                        for c in featured
                    ],
                    expected,
                )
                for c, (_, row_split, atom16) in zip(featured, expected, strict=True):
                    self.assertTrue(c["metal_fragment_hoist"])
                    staged = not atom16 or row_split == 8
                    self.assertEqual(c.get("metal_fragment_stage", False), staged)
                    self.assertEqual(c.get("range_num_stages"), [2] if staged else None)
                    if atom16:
                        self.assertEqual(c["loop_orders"], [[1, 0]])

    def test_eight_by_eight(self) -> None:
        """Plans the 16x16 atom doesn't take keep the 8x8 one: float
        operands (no faster there), a tile cut to 24 rows by its loop's
        extent, a 16-deep K tile, and 8 rows a SIMD group under a row
        split."""
        x, y, bias = _views()
        cases = [
            (
                views_epilogue,
                (x.float(), y.float(), bias),
                fragment_config([32, 32, 64]),
            ),
            (views_epilogue, (x[:24].clone(), y, bias), fragment_config([32, 32, 64])),
            (views_epilogue, (x, y, bias), fragment_config([32, 32, 16])),
            (
                attention,
                _attention_args(),
                fragment_config([1, 32, 32], metal_fragment_row_split=4),
            ),
        ]
        for kernel, args, config in cases:
            with self.subTest(config=config, dtype=args[0].dtype):
                msl = _render(kernel, args, config)
                self.assertIn("simdgroup_multiply_accumulate(", msl)
                self.assertNotIn("matmul2d", msl)
