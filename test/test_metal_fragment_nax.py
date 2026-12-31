"""The M5's 16x16 fragment atom (``fragment_mma.FragmentAtom``): fragment
runs as ``matmul2d`` of 16x16x32 at SIMD-group scope on cooperative tensors
copied from a lane's registers, which a plan takes on a GPU whose neural
accelerators run half inputs fast when every group's operands are half,
bfloat, or int8, its tiles whole 16x16 blocks (a SIMD group's share of the rows
included) and its K tiles whole 32-deep steps (``fragment_mma.nax_refusal``);
any other plan keeps the 8x8 atom.  Renders on CPU tensors with the atom
forced (``helion._testing.metal_fragment.fragment_atom``), with no Apple GPU;
``test_metal_fragment_mma.py`` runs the kernels on an M5."""

from __future__ import annotations

import re
from unittest import mock

import pytest
import torch

import helion
from helion._compiler.metal import fragment_mma
from helion._compiler.metal.search_surface import MetalSearchSurface
from helion._testing import TestCase
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import addmm_k_loop
from helion._testing.metal import render_msl
from helion._testing.metal_fragment import affine_args
from helion._testing.metal_fragment import affine_mm_f16
from helion._testing.metal_fragment import chained_half
from helion._testing.metal_fragment import fragment_atom
from helion._testing.metal_fragment import fragment_config
from helion._testing.metal_fragment import fragment_transposed
from helion._testing.metal_fragment import grouped_scale_args
from helion._testing.metal_fragment import grouped_scale_attention_2d
from helion._testing.metal_fragment import jagged_args
from helion._testing.metal_fragment import jagged_rows
from helion._testing.metal_fragment import matmul_softmax
from helion._testing.metal_fragment import seeded_rhs
from helion._testing.metal_fragment import views_epilogue
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, pytest.mark.m5, skipUnlessBackends(["metal"])]

BF16 = torch.bfloat16
F32 = torch.float32
attention = helion.kernel(
    import_example("attention").attention.fn,
    backend="metal",
    static_shapes=True,
    fast_math=True,
)


@helion.kernel(backend="metal", static_shapes=True)
def dequant_lhs(
    w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """A 6-bit weight dequantized to half as the lhs (``affine_mm_f16``'s
    codes in 16-bit words, the next word clamped), beside a computed rhs
    ``y * 2``: two computed operands, the weight's codes reading windows."""
    m, kw = w.size()
    k, n = y.size()
    group = k // scales.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=y.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            bit = tile_k.index * 6
            lo = w[tile_m, bit // 16].to(torch.int32) & 0xFFFF
            nxt = torch.clamp(bit // 16 + 1, max=kw - 1)
            hi = w[tile_m, nxt].to(torch.int32) & 0xFFFF
            q = ((lo | (hi << 16)) >> (bit % 16)[None, :]) & 63
            grp = tile_k.index // group
            deq = q.to(torch.float32) * scales[tile_m, grp].to(torch.float32) + biases[
                tile_m, grp
            ].to(torch.float32)
            rhs = (y[tile_k, tile_n] * 2).to(torch.float16)
            acc = torch.addmm(acc, deq.to(torch.float16), rhs)
        out[tile_m, tile_n] = acc
    return out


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


@helion.kernel(backend="metal", static_shapes=True)
def _named_like_the_packed_read(
    _helion_packed4: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """``helion._testing.metal.addmm_k_loop`` with its lhs named like the
    guarded vector read's helper (``fragment_mma.PACKED_READ``)."""
    m, k = _helion_packed4.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=y.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, _helion_packed4[tm, tk], y[tk, tn])
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _named_like_a_packed_type(
    packed_ushort4: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """``helion._testing.metal.addmm_k_loop`` with its lhs named like the
    packed vector type its four-element reads spell."""
    m, k = packed_ushort4.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=y.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, packed_ushort4[tm, tk], y[tk, tn])
        out[tm, tn] = acc
    return out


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

    def test_copies_and_fences(self) -> None:
        """A run of bfloat fragments over a computed operand works around
        Metal's compiler (``fragment_mma.MMA_FENCE``) in this 2-D attention
        over nibble-packed K and V with a K tail, which
        ``test_metal_fragment_mma.py``'s ``test_grouped_scales`` runs on the
        GPU in half and in other forms: its copies into an op's
        cooperative tensors name each element by a constant
        (``fragment_mma._nax_mmas``), each B fragment's ops follow an MMA
        fence, and its elements' selects of bfloat values, a K tail's and a
        tile mask's, are made in float (``msl_expr.float_selects``).  A half
        run, which never met the defect, keeps its copies in loops, with no
        fence, and its selects in half."""
        for dtype in (BF16, torch.float16):
            with self.subTest(dtype=dtype):
                args, _ = grouped_scale_args(4000, "nibbles", False, dtype)
                config = fragment_config([16, 64])
                msl = _render(grouped_scale_attention_2d, (*args, 8, 1), config)
                bf16 = dtype == BF16
                # QK^T: four B fragments of 16 keys at each of four steps;
                # PV: eight of 16 head-dim columns at each of two.
                self.assertEqual(msl.count("_nax_op.run("), 32)
                fences = msl.count("simdgroup_barrier(mem_flags::mem_none);")
                self.assertEqual(fences, 32 if bf16 else 0)
                self.assertEqual("for (short _e" in msl, not bf16)
                self.assertEqual(
                    "_nax_a[15] = as_type<bfloat>(_frag_a[15]);" in msl, bf16
                )
                self.assertEqual(
                    "for (short _e = 0; _e < 16; _e++) _nax_a[_e] = _frag_a[0 + _e];"
                    in msl,
                    not bf16,
                )
                self.assertNotRegex(msl, r"\? [^;?]* : static_cast<bfloat>\(")
                self.assertEqual("static_cast<bfloat>((mask_4 ? " in msl, bf16)
                self.assertEqual(
                    "_mask_to_1 = (mask_4 ? v_30 : static_cast<half>(0));" in msl,
                    not bf16,
                )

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

    def test_padded(self) -> None:
        """An op dim its loop's extent cuts below a multiple of 16 rounds up
        to the atom's 16 (``fragment_mma.nax_refusal``): 24 rows of a
        32-row block take two 16-row blocks, the rows past 24 loaded clamped
        and stored nowhere; a decode step's 8 rows under a 16-row block,
        beside a weight dequantized at each element (the accumulator
        transposed), take the B side's one 16-column block."""
        x, y, bias = _views()
        msl = _render(
            views_epilogue, (x[:24].clone(), y, bias), fragment_config([32, 32, 64])
        )
        self.assertEqual(msl.count("_nax_op.run(_nax_a, _nax_b, _nax_c);"), 8)
        self.assertIn("(((offset_0 + _e_m) < 24) ? (offset_0 + _e_m) : offset_0)", msl)
        self.assertIn("(indices_0 < 24)", msl)
        args = affine_args(4, 32, 8, 64, 256)
        msl = _render(affine_mm_f16, args, fragment_config([16, 32, 128]))
        self.assertTrue(fragment_transposed(msl))
        # Four 32-deep steps, two 16-row blocks of the weight each.
        self.assertEqual(msl.count("_nax_op.run(_nax_a, _nax_b, _nax_c);"), 8)
        self.assertIn("float acc[16];", msl)

    def test_code_windows(self) -> None:
        """5- and 6-bit codes, which straddle words, beside x in natural
        order (lane order off): a lane's four adjacent K positions of each
        16-wide half of a weight row's step read their codes from one
        window of two words (``bit_windows``), the two halves' windows
        apart, with no division, remainder or word load left in the
        elements.  The 8x8 atom's runs keep their elements' reads: their K
        order puts a lane's codes of a row ``n_steps`` positions apart."""
        with fragment_atom(False):
            loop = render_msl(
                affine_mm_f16,
                affine_args(6, 64, 8, 96, 1024),
                fragment_config([16, 32, 32]),
            )
        self.assertNotIn("_mbw", loop)
        self.assertIn("floor_divide", loop)
        for bits in (5, 6):
            with self.subTest(bits=bits):
                args = affine_args(bits, 128, 8, 64, 1024)
                with mock.patch.object(fragment_mma, "_lane_order", return_value=False):
                    msl = _render(affine_mm_f16, args, fragment_config([16, 16, 128]))
                loop = msl[msl.index("for (int offset_2") :]
                # Four steps, each a window per row and half of the lane's
                # A fragment.
                names = re.findall(r"const uint (_mbw\d+) = \(", loop)
                self.assertEqual(len(names), 16)
                codes = re.findall(
                    r"static_cast<int>\(\(\((_mbw\d+) >> (\d+)\) & (\d+)\)\)", loop
                )
                self.assertEqual(len(codes), 64)
                for name in names:
                    self.assertEqual(
                        [(int(o), int(m)) for n, o, m in codes if n == name],
                        [(bits * j, (1 << bits) - 1) for j in range(4)],
                    )
                for absent in ("floor_divide", "remainder", "w["):
                    self.assertNotIn(absent, loop)

    def test_run_stores(self) -> None:
        """An untransposed run's accumulator, whose lane holds four adjacent
        columns of one row at each four elements, stores them as one vector
        where all four store, consecutive and aligned, else one at a time
        (``msl_ast_walker._fragment_run_store``); a transposed run, whose
        fours lie down a column, and the 8x8 atom store one element each."""
        store = "*(device vec<_rs_t, 4>*)(out + _rs_o[0])"
        args = affine_args(4, 32, 100, 256, 512)
        knobs = {"metal_fragment_row_split": 4}
        shared = fragment_config([64, 64, 32], metal_fragment_share=True, **knobs)
        msl = _render(affine_mm_f16, args, shared)
        self.assertFalse(fragment_transposed(msl))
        # A lane's 32 elements of its SIMD group's 16 x 64 tile.
        self.assertEqual(msl.count(store), 8)
        self.assertEqual(msl.count("out[_rs_o[_er]] = _rs_v[_er];"), 8)
        self.assertEqual(msl.count("constexpr ushort _er = 3;"), 8)
        plain = _render(affine_mm_f16, args, fragment_config([64, 64, 32], **knobs))
        self.assertTrue(fragment_transposed(plain))
        self.assertNotIn("_rs_o", plain)
        # An untransposed 8x8 run whose epilogue stores each element.
        x, y = _views()[:2]
        with fragment_atom(False):
            small = render_msl(
                views_epilogue, (x, y, torch.randn(32)), fragment_config([16, 16, 16])
            )
        self.assertFalse(fragment_transposed(small))
        self.assertIn("out[((indices_0 * 32) + indices_1)] = v_2;", small)
        self.assertNotIn("_rs_o", small)

    def test_vector_reads(self) -> None:
        """A view whose fragment elements lie four at a time along a
        unit-stride dim it doesn't mask (x's K, its rows clamped past an M
        tail) reads each four as one vector load, at the 2-byte alignment
        any 16-bit view has (``packed_half4``, ``fragment_mma.vector_view``);
        a bfloat view loads its bits (``packed_ushort4``).  A K tail's masked
        K reads each four as one vector where all four lie inside K, in the
        pointer's own address space (``fragment_mma.PACKED_READ``: MLX binds
        a short input in constant memory), and its elements on their own,
        masked, elsewhere."""

        def vector(storage: str) -> str:
            return (
                rf"const {storage}4 _fv = {storage}4\(\*reinterpret_cast<device "
                rf"const packed_{storage}4\*>\(x \+ "
            )

        config = fragment_config([64, 64, 64], metal_fragment_row_split=4)
        args = affine_args(4, 32, 100, 256, 512)
        x, *weight = args
        for name, case, storage in (
            ("half", args, "half"),
            ("bfloat", (x.to(torch.bfloat16), *weight), "ushort"),
        ):
            with self.subTest(case=name):
                msl = _render(affine_mm_f16, case, config)
                loop = msl[msl.index("for (int offset_2") :]
                # Two steps of 64 elements a lane, read four at a time.
                self.assertEqual(len(re.findall(vector(storage), loop)), 32)
                self.assertIsNone(re.search(r"\bx\[", loop))
                self.assertIn(
                    "(((offset_0 + _e_m) < 100) ? (offset_0 + _e_m) : offset_0)", loop
                )
        msl = _render(affine_mm_f16, affine_args(4, 32, 100, 256, 480), config)
        loop = msl[msl.index("for (int offset_2") :]
        guarded = r"const half4 _fv = half4\(_helion_packed4<packed_half4>\(x \+ "
        self.assertEqual(len(re.findall(guarded, loop)), 32)
        # Each four's guard: its last K position inside K.
        self.assertEqual(loop.count("if (((offset_2 + (_e_k + 3)) < 480)) {"), 32)
        self.assertIsNotNone(re.search(r"\bx\[", loop))
        # Read in the pointer's own address space, the helper declared once.
        self.assertEqual(msl.count("inline V _helion_packed4(constant E* p)"), 1)

    def test_masked_vector_reads(self) -> None:
        """A jagged grouped GEMM (``jagged_rows``) masks a's rows at their
        group's end, which is data, and b's columns at N: both views read
        each four of a lane's elements, which run along K in a's rows and
        along N in b's, as one vector where all four are live, under a
        guard of the rows' tests (one row for all four) and of the first
        column's lower and the last column's upper bounds; elsewhere,
        ``a_packed`` (whose unit-stride K dim is unmasked) zeroes all four
        directly, while ``b`` (masked along unit-stride N) loads each element
        masked on its own.  Half and bfloat operands alike."""
        for dtype, storage in ((torch.float16, "half"), (torch.bfloat16, "ushort")):
            with self.subTest(dtype=dtype):
                args, _ = jagged_args((40, 0, 64, 29), 64, 72, dtype, "cpu")
                config = fragment_config(
                    [64, 64, 32], metal_fragment_row_split=4, loop_orders=[[2, 0, 1]]
                )
                msl = _render(jagged_rows, args, config)
                loop = msl[msl.index("for (int offset_5") :]
                for tensor in ("a_packed", "b"):
                    reads = re.findall(
                        rf"const {storage}4 _fv = {storage}4\(_helion_packed4<"
                        rf"packed_{storage}4>\({tensor} \+ ",
                        loop,
                    )
                    # Per step, a's 16 elements and b's 64, four at a time.
                    self.assertEqual(len(reads), 4 if tensor == "a_packed" else 16)
                rows = re.search(
                    r"if \(\(\(0 <= \((\w+) \+ _e_m\)\) && \(\(\1 \+ _e_m\) < "
                    r"\w+\) && \(\(\1 \+ _e_m\) < 133\)\)\) \{",
                    loop,
                )
                self.assertIsNotNone(rows, loop[:4000])
                columns = (
                    "if (((0 <= ((_BLOCK_SIZE_1 * offset_4) + _e_n)) && "
                    "(((_BLOCK_SIZE_1 * offset_4) + (_e_n + 3)) < 72))) {"
                )
                self.assertEqual(loop.count(columns), 16)
                # Rows past a group's end have an unmasked unit-stride K dim so
                # all four elements zero directly; columns past N load masked.
                self.assertNotIn("_helion_masked(a_packed[", loop)
                self.assertIn("_frag_a[0] = 0;", loop)
                self.assertIn("_helion_masked(b[", loop)

    def test_packed_read_names_reserved(self) -> None:
        """An argument named like the guarded read's helper, or like the
        packed vector type a four-element read spells, reaches the kernel
        renamed, so the reads still name the helper and the type."""
        args = (torch.randn(20, 40, dtype=BF16), torch.randn(40, 16, dtype=BF16))
        for kernel, name in (
            (_named_like_the_packed_read, "_helion_packed4"),
            (_named_like_a_packed_type, "packed_ushort4"),
        ):
            with self.subTest(name=name):
                msl = _render(kernel, args, fragment_config([16, 16, 32]))
                self.assertIn("inline V _helion_packed4(constant E* p)", msl)
                operands = set(
                    re.findall(r"_helion_packed4<packed_ushort4>\((\w+) \+ ", msl)
                )
                # Both operands' reads (K = 40 has a tail), the lhs renamed.
                self.assertEqual(len(operands), 2)
                self.assertIn("y", operands)
                self.assertNotIn(name, operands)
                self.assertIsNone(re.search(rf"\b{name}\s*\[", msl))

    def test_vector_reads_pick_the_run_s_dim(self) -> None:
        """A view whose dims both have unit stride (an overlapping
        ``as_strided`` view) reads along the dim a lane's four run along, K,
        unguarded, its rows clamped past M as each element's load takes
        them: the other dim's mask needs no guard."""
        x = torch.randn(64, dtype=torch.float16).as_strided((20, 32), (1, 1))
        y = torch.randn(32, 32, dtype=torch.float16)
        msl = _render(addmm_k_loop, (x, y), fragment_config([32, 32, 32]))
        reads = re.findall(
            r"const half4 _fv = half4\(\*reinterpret_cast<device const "
            r"packed_half4\*>\(x \+ ",
            msl,
        )
        self.assertEqual(len(reads), 8)
        self.assertNotIn("_helion_packed4", msl)

    def test_early_loads(self) -> None:
        """A K loop that loads a tile ahead (``range_num_stages=2``) over whole
        tiles issues a 4-bit weight's word, scale and bias loads early, as
        x's; not a side whose codes read windows of words, which keeps its
        windows beside a side that loads early: 6-bit codes beside a staged
        x, an unstaged x and a computed rhs, at 0 and 2 stages; nor a shared
        side, whose SIMD groups each build only some of its fragments.  x, a
        half view whose K runs along its rows, loads its four-element vectors
        early (``fragment_mma.vector_view``)."""

        def early(msl: str, tensor: str) -> bool:
            scalar = rf"auto _early_\d+_next = {tensor}\["
            vector = (
                rf"_early_v\d+_next = half4\(\*reinterpret_cast<device const "
                rf"packed_half4\*>\({tensor} \+ "
            )
            return any(re.search(p, msl) is not None for p in (scalar, vector))

        msl = _render(
            affine_mm_f16,
            affine_args(4, 32, 32, 128, 512),
            fragment_config([32, 64, 32], range_num_stages=[2]),
        )
        for tensor in ("w", "scales", "biases", "x"):
            self.assertTrue(early(msl, tensor), tensor)
        # A bfloat x loads no vectors a tile ahead (``prefetch_loads``): its
        # elements load early on their own, as before.
        x, *weight = affine_args(4, 32, 32, 128, 512)
        msl = _render(
            affine_mm_f16,
            (x.to(torch.bfloat16), *weight),
            fragment_config([32, 64, 32], range_num_stages=[2]),
        )
        self.assertTrue(early(msl, "x"))
        self.assertNotIn("_early_v", msl)
        args = affine_args(6, 128, 32, 128, 512)
        _, w, scales, biases = args
        y = torch.randn(512, 32)
        for stages in (0, 2):
            for name, kernel, kernel_args, knobs, early_other, count in (
                (
                    "staged x",
                    affine_mm_f16,
                    args,
                    {"metal_fragment_stage": True},
                    None,
                    32,
                ),
                ("x", affine_mm_f16, args, {}, "x", 32),
                # A lane's windows per step: its rows of the A tile times the
                # step's two K halves; the weight's 32-row M tile here holds
                # half the rows of affine_mm_f16's 64-column N tile there.
                ("computed rhs", dequant_lhs, (w, scales, biases, y), {}, "y", 16),
            ):
                with self.subTest(stages=stages, other=name):
                    msl = _render(
                        kernel,
                        kernel_args,
                        fragment_config(
                            [32, 64, 64], range_num_stages=[stages], **knobs
                        ),
                    )
                    # Natural order's windows of each step (lane order's
                    # arrays where x is a plain view and nothing loads
                    # early, ``_lane_order``).
                    windows = re.findall(r"const uint _mbw\d+ = \(", msl)
                    lanes = name == "x" and stages == 0
                    self.assertEqual(len(windows), 0 if lanes else count)
                    self.assertIn("_mbw", msl)
                    self.assertFalse(early(msl, "w"))
                    if early_other is not None:
                        self.assertEqual(early(msl, early_other), stages == 2)
        msl = _render(
            affine_mm_f16,
            affine_args(4, 32, 64, 128, 512),
            fragment_config(
                [64, 64, 32],
                metal_fragment_row_split=4,
                metal_fragment_share=True,
                range_num_stages=[2],
            ),
        )
        self.assertTrue(early(msl, "x"))
        for tensor in ("w", "scales", "biases"):
            self.assertFalse(early(msl, tensor), tensor)

    def test_lane_order(self) -> None:
        """3-, 4-, 5- and 6-bit codes beside x take lane order
        (``fragment_mma._lane_order``) on both sides: a lane's codes of each
        of its two weight rows over the K tile's four steps are 32 adjacent
        ones, which one array window of ``bits`` 32-bit words holds, read
        before the steps from narrow words (alignment-safe for any view base),
        each code at a constant word and shift, with no division, remainder or
        word load left in the elements."""
        lanes = "16 * _fn + 8 * _fs + 4 * ((_fi >> 3) & 1) + (_fi & 3)"
        for bits in (3, 4, 5, 6):
            with self.subTest(bits=bits):
                args = affine_args(bits, 128, 8, 64, 1024)
                msl = _render(affine_mm_f16, args, fragment_config([16, 16, 128]))
                loop = msl[msl.index("for (int offset_2") :]
                forms = set(re.findall(r"int _e_k = ([^;]+);", loop))
                self.assertEqual(forms, {lanes})
                # Each 32-bit word from its two 16-bit halves.
                words = re.findall(
                    r"const uint (_mbw\d+)_(\d+) = \(uint\(\1_r\[\1_w \+ (\d+)\]\) << 0\) \| "
                    r"\(uint\(\1_r\[\1_w \+ (\d+)\]\) << 16\);",
                    loop,
                )
                self.assertEqual(len(words), 2 * bits)
                for _, i, lo, hi in words:
                    self.assertEqual((int(lo), int(hi)), (2 * int(i), 2 * int(i) + 1))
                self.assertLess(
                    loop.index("_mbw0_r"), loop.index("constexpr short _fs")
                )
                # Each code from its word (and the next where it straddles)
                # at its bit: code c of 32 at bit bits * c.
                firsts = re.findall(
                    r"static_cast<int>\(\(+(_mbw\d+)_(\d+) >> (\d+)\)", loop
                )
                for name in {n for n, *_ in words}:
                    self.assertEqual(
                        sorted((int(w), int(b)) for n, w, b in firsts if n == name),
                        sorted(divmod(bits * c, 32) for c in range(32)),
                    )
                for absent in ("floor_divide", "remainder", "w["):
                    self.assertNotIn(absent, loop)

    def test_4bit_large_weight_uses_64bit_window_offset(self) -> None:
        """A >= 256 MiB 4-bit weight (N=131072, K=8192 -> 512 MiB, bit offsets
        past 2**31) emits 64-bit ``const long`` array-window offsets and
        alignment-safe narrow-word loads on CPU-only codegen."""

        @helion.kernel(backend="metal", static_shapes=True)
        def w4_big(x: torch.Tensor, w_u8: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n = w_u8.size(0)
            out = torch.empty([m, n], dtype=torch.float16, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k, block_size=128):
                    byte = w_u8[tile_n, tile_k.index // 2].to(torch.int32)
                    nib = ((byte >> ((tile_k.index % 2) * 4)[None, :]) & 0xF).to(
                        torch.float16
                    )
                    acc = hl.dot(x[tile_m, tile_k], nib.T, acc=acc)
                out[tile_m, tile_n] = acc.to(torch.float16)
            return out

        x = torch.empty((8, 8192), dtype=torch.float16)
        w_u8 = torch.empty((131072, 4096), dtype=torch.uint8)
        msl = _render(w4_big, (x, w_u8), fragment_config([16, 32], num_warps=4))
        loop = msl[msl.index("for (int offset_2") :]
        self.assertIn("const long _mbw0_x = ", loop)
        self.assertIn("static_cast<long>(offset_1)", loop)
        self.assertIn("const long _mbw0_w = (_mbw0_x >> 5) * 4;", loop)
        self.assertNotIn("w_u8[", loop)

    def test_padded_eight_by_eight(self) -> None:
        """A plan with row values or a chained operand keeps the 8x8 atom
        over a padded dim (``fragment_mma._padding_refusal``, conservative):
        row values over 24 rows (``matmul_softmax``), and an operand built
        from another op's result over 24 columns (``chained_half``)."""
        x, y, _ = _views()
        chain = (
            x[:, :32].clone(),
            y[:32, :24].clone(),
            torch.randn(32, 32, dtype=BF16),
        )
        cases = [
            (matmul_softmax, (x[:24].clone(), y), fragment_config([32, 32])),
            (chained_half, chain, fragment_config([32, 32])),
        ]
        for kernel, args, config in cases:
            with self.subTest(kernel=kernel.name):
                msl = _render(kernel, args, config)
                self.assertIn("simdgroup_multiply_accumulate(", msl)
                self.assertNotIn("matmul2d", msl)

    def test_eight_by_eight(self) -> None:
        """Plans the 16x16 atom doesn't take keep the 8x8 one: float
        operands (no faster there), a 16-deep K tile, and 8 rows a SIMD
        group under a row split."""
        x, y, bias = _views()
        cases = [
            (
                views_epilogue,
                (x.float(), y.float(), bias),
                fragment_config([32, 32, 64]),
            ),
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

    def test_int8_nax_codegen_and_refusal(self) -> None:
        """CPU-only codegen checks for int8 x int8 -> int32 on 16x16 NAX
        fragments: plain matmul (with K-split via threadgroup int* scratch),
        exact int32 fold carry, row-reduction epilogue reading ``int _fv``,
        and clean refusal on a non-NAX K tile."""

        @helion.kernel(backend="metal", static_shapes=True)
        def i8_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.size()
            n = b.size(0)
            out = torch.empty([m, n], dtype=torch.int32, device=a.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.int32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(
                        a[tile_m, tile_k],
                        b[tile_n, tile_k].T,
                        acc=acc,
                        out_dtype=torch.int32,
                    )
                out[tile_m, tile_n] = acc
            return out

        @helion.kernel(backend="metal", static_shapes=True)
        def i8_int32_fold(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.size()
            n = b.size(0)
            out = torch.empty([m, n], dtype=torch.int32, device=a.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.full([tile_m, tile_n], 16_777_217, dtype=torch.int32)
                for tile_k in hl.tile(k, block_size=64):
                    d = hl.dot(
                        a[tile_m, tile_k], b[tile_n, tile_k].T, out_dtype=torch.int32
                    )
                    acc = acc + d * 2
                out[tile_m, tile_n] = acc
            return out

        @helion.kernel(backend="metal", static_shapes=True)
        def i8_row_reduce(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.size()
            n = b.size(0)
            out = torch.empty([m], dtype=torch.float32, device=a.device)
            for tile_m in hl.tile(m):
                acc = hl.full([tile_m, n], 16_777_217, dtype=torch.int32)
                for tile_k in hl.tile(k, block_size=64):
                    acc = hl.dot(
                        a[tile_m, tile_k],
                        b[:, tile_k].T,
                        acc=acc,
                        out_dtype=torch.int32,
                    )
                out[tile_m] = (acc - 16_777_216).to(torch.float32).sum(1)
            return out

        a = torch.zeros((8, 256), dtype=torch.int8)
        b = torch.zeros((64, 256), dtype=torch.int8)
        msl = _render(i8_mm, (a, b), fragment_config([16, 32, 64], num_warps=4))
        self.assertIn("int8_t, int8_t, int", msl)
        self.assertIn("packed_char4", msl)
        self.assertIn("reinterpret_cast<threadgroup int*>(_frag_split)", msl)
        self.assertEqual(
            msl.count("threadgroup_barrier(mem_flags::mem_threadgroup);"), 2
        )

        msl_fold = _render(i8_int32_fold, (a, b), fragment_config([16, 32]))
        self.assertIn("int acc[16];", msl_fold)
        self.assertNotIn("float acc[", msl_fold)

        a16 = torch.zeros((16, 256), dtype=torch.int8)
        msl_red = _render(
            i8_row_reduce, (a16, b[:16].contiguous()), fragment_config([16])
        )
        self.assertIn("int _fv = acc[", msl_red)

        with (
            fragment_atom(True),
            self.assertRaisesRegex(helion.exc.BackendUnsupported, "16x16 NAX atom"),
        ):
            render_msl(i8_mm, (a, b), fragment_config([16, 16, 16]))
