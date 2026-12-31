"""``:`` slices over packed 4-bit codes on Metal, rendered on CPU tensors
(``helion._testing.metal.render_msl``), with no Apple GPU: the MSL's form.
``test_metal_words_mps.py`` runs the same kernels against torch."""

from __future__ import annotations

import ast
import re
import textwrap

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal import mpp_matmul
from helion._compiler.metal import msl_ast_walker
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal_words import S
from helion._testing.metal_words import dequant_rows
from helion._testing.metal_words import parts_beside_factored_k
from helion._testing.metal_words import stacked_k_batched
from helion._testing.metal_words import strided_positions
from helion._testing.metal_words import table_columns
from helion._testing.metal_words import word_scales
from helion._testing.metal_words import words_attention
from helion._testing.metal_words import words_attention_whole
from helion._testing.metal_words import words_rhs_batched
from helion._testing.metal_words import words_rhs_k
from helion._testing.metal_words import words_rhs_k_specialized
from helion._testing.metal_words import words_rhs_k_tiled
from helion._testing.metal_words import words_rhs_n
from helion._testing.metal_words import words_two_matmuls
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

I32 = torch.int32
F16 = torch.float16


def _slice_index(msl: str, name: str) -> str:
    """The index variable of the ``:`` dim's slice loop that ``name``, an
    iota cast from it, reads; asserts that form."""
    m = re.search(rf"auto {name} = static_cast<int>\((indices_\d+)\);", msl)
    assert m is not None, msl
    index = m.group(1)
    assert re.search(
        rf"auto {index} = \(tid\[\d\] \+ \(slice_lane_\d+ \* \d+\)\);", msl
    ) or re.search(rf"auto {index} = slice_lane_\d+;", msl), msl
    return index


@helion.kernel(**S)
def _half_columns(x: torch.Tensor) -> torch.Tensor:
    """x [M, 128]: ``hl.arange(64)``, the length of no ``:`` dim."""
    m = x.size(0)
    out = torch.zeros_like(x)
    for tile_m in hl.tile(m):
        e = hl.arange(64)
        out[tile_m, e] = x[tile_m, e] * 2
    return out


@helion.kernel(**S)
def _arange_beside_tile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``hl.arange(64)`` added to a tile of 64 columns of x, in a kernel with
    a ``:`` dim of 64 (y's)."""
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        s = y[tile_m, :].sum(1, keepdim=True)
        e = hl.arange(64)
        out[tile_m, tile_n] = x[tile_m, tile_n] + s + e[None, :].to(x.dtype)
    return out


class TestColonArange:
    """``hl.arange(n)`` over the whole extent of a ``:`` dim is that dim's
    index (``free_arange._reduction_dim_index``)."""

    def test_gathers_by_position(self) -> None:
        # Element e's word, nibble shift and group scale come from the head
        # dim's index, at the default config and at one SIMD group: the word
        # and the group fold to quotients of the slice lane alone, as each
        # thread's elements lie apart by a multiple of its thread count.
        args = (torch.zeros(37, 16, dtype=I32), torch.zeros(37, 4, dtype=torch.float16))
        for config in (
            helion.Config(block_sizes=[16]),
            helion.Config(block_sizes=[8], num_warps=1),
        ):
            msl = render_msl(dequant_rows, args, config)
            index = _slice_index(msl, "e")
            assert "floor_divide(e" not in msl and "remainder(e" not in msl, msl
            for buf, n in (("words", 16), ("scales", 4)):
                m = re.search(
                    rf"{buf}\[\(mask_0 \? \(\(indices_0 \* {n}\) \+ (v_\d+)\)", msl
                )
                assert m is not None, msl
                term = re.search(rf"auto {m.group(1)} = (.*);", msl)
                assert term is not None and "slice_lane_" in term.group(1), msl
                assert "tid" not in term.group(1), msl
            assert f"out[((indices_0 * 128) + (0 + {index}))]" in msl, msl
        msl = render_msl(word_scales, args, helion.Config(block_sizes=[16]))
        index = _slice_index(msl, "wi")
        assert re.search(
            rf"words\[\(\(mask_0 \? \(indices_0 \* 16\) : 0\) \+ \(0 \+ {index}\)\)\]",
            msl,
        ), msl

    def test_masked_positions(self) -> None:
        # A ':' dim of 100 walks more positions than its extent; the gather at
        # the range's value is masked by the dim's own mask there.
        msl = render_msl(
            table_columns,
            (torch.zeros(37, 100), torch.zeros(100)),
            helion.Config(block_sizes=[16]),
        )
        index = _slice_index(msl, "e")
        mask = re.search(rf"auto (mask_\d+) = \({index} < 100\);", msl)
        assert mask is not None, msl
        assert f"table[({mask.group(1)} ? e : 0)]" in msl, msl

    def test_start_and_step(self) -> None:
        msl = render_msl(
            strided_positions, (torch.zeros(37, 128),), helion.Config(block_sizes=[16])
        )
        assert re.search(
            r"auto e = static_cast<int>\(\(16 \+ \(2 \* static_cast<int>\(indices_\d+\)\)\)\);",
            msl,
        ), msl

    def test_meets_a_tile_rejects(self) -> None:
        # The range is the ':' dim's index, held by its reduction block, so it
        # can't stand for tile_n's columns: refused, not paired by position.
        with pytest.raises(
            exc.BackendUnsupported,
            match="A Metal thread holds each element by the block ids",
        ):
            render_msl(
                _arange_beside_tile,
                (torch.zeros(37, 128), torch.zeros(37, 64)),
                helion.Config(block_sizes=[16]),
            )

    def test_other_lengths_reject(self) -> None:
        # No ':' dim of 64: the range keeps its refusal.
        with pytest.raises(
            exc.BackendUnsupported,
            match=r"hl.arange\(\) of length 64: Metal lowers only",
        ):
            render_msl(
                _half_columns, (torch.zeros(37, 128),), helion.Config(block_sizes=[16])
            )


def _mpp(**knobs: object) -> helion.Config:
    return helion.Config.from_dict({"metal_matmul": "mpp", **knobs})


class TestStackedOperands:
    """A word tile's codes, ``torch.stack(parts, d).reshape(...)`` merged into
    the ``:`` dim of the words, as an MPP operand: each thread writes its
    word's 8 parts into the staged tile at ``8 * w + j``
    (``mpp_matmul._merged_parts``), over the op's whole N or K."""

    def test_parts_over_n(self) -> None:
        # The rhs's N (128) is the words' dim (16) times 8; the K tile's tail
        # mask applies to each part (``_mask_to`` over parts).
        args = (
            torch.zeros(37, 100, dtype=torch.float16),
            torch.zeros(100, 16, dtype=I32),
        )
        for config in (
            _mpp(block_sizes=[16, 16], num_warps=4),
            _mpp(block_sizes=[16, 32], num_warps=2),
        ):
            msl = render_msl(words_rhs_n, args, config)
            assert "matmul2d_descriptor(16, 128, " in msl, msl
            # The parts 0-3 and 4-7, four consecutive elements a store
            # (``msl_ast_walker._stage_runs``).
            for r in (0, 4):
                assert re.search(
                    _STAGE_RUN + r"\(\(\(indices_\d+ - offset_\d+\) \* 128\) \+ "
                    rf"\(\(8 \* \(indices_\d+(__lane\d+)? - 0\)\) \+ {r}\)\)\]\) = "
                    r"vec<half, 4>\(static_cast<half>\(\(mask_\d+ \? ",
                    msl,
                ), msl
            assert re.search(
                r"threadgroup half _mpp_tile\[\d+\] __attribute__\(\(aligned\(16\)\)\);",
                msl,
            ), msl
        args = (
            torch.zeros(3, 37, 100, dtype=torch.float16),
            torch.zeros(3, 100, 16, dtype=I32),
        )
        msl = render_msl(
            words_rhs_batched, args, _mpp(block_sizes=[16, 16], num_warps=4)
        )
        assert "matmul2d_descriptor(16, 128, " in msl, msl
        assert re.search(
            _STAGE_RUN
            + r"[^;]*\(\(8 \* \(indices_\d+(__lane\d+)? - 0\)\) \+ 4\)\)\]\)",
            msl,
        ), msl

    def test_batched_parts_over_k(self) -> None:
        # A batched rhs stacked into its K loop's tile: the op's dims are the
        # value's last two, so the parts lie over K, rows 2 k and 2 k + 1.
        msl = render_msl(
            stacked_k_batched,
            (torch.zeros(2, 37, 96, dtype=F16), torch.zeros(2, 48, 40, dtype=F16)),
            _mpp(block_sizes=[16, 32, 32], num_warps=4),
        )
        assert msl.count("matmul2d<") == 1, msl
        for r in (0, 1):
            row = rf"\(2 \* \(indices_\d+ - offset_\d+\)\) \+ {r}\)"
            assert re.search(rf"_mpp_tile\[\(\(\({row} \* 32\) \+", msl), msl

    def test_parts_beside_a_factored_k_rejects(self) -> None:
        # Parts over N beside a K of 2 * bk: the rhs holds one element per
        # thread along K, which the staged writes would put in one row of
        # each two.
        with pytest.raises(
            exc.BackendUnsupported,
            match=r"over a K of 2 \* a block whose parts lie over another dim",
        ):
            render_msl(
                parts_beside_factored_k,
                (torch.zeros(32, 64, dtype=F16), torch.zeros(16, dtype=F16)),
                _mpp(block_sizes=[16, 16]),
            )

    def test_parts_over_k(self) -> None:
        # The rhs's K (128), transposed words: part j of word w is row 8 w + j,
        # staged K-major (column n's K at n * 128) and read transposed.
        args = (
            torch.zeros(37, 128, dtype=torch.float16),
            torch.zeros(100, 16, dtype=I32),
        )
        msl = render_msl(words_rhs_k, args, _mpp(block_sizes=[16, 32], num_warps=4))
        _assert_parts_over_k(msl, "_mpp_tile")

    def test_parts_over_a_specialized_dim(self) -> None:
        # Under dynamic shapes the words' dim, fixed by hl.specialize, keeps a
        # SymInt size known to be 16: its parts are still the rhs's whole K,
        # staged as with static shapes (into a buffer of its own: q is staged
        # apart under dynamic shapes).
        args = (
            torch.zeros(37, 128, dtype=torch.float16),
            torch.zeros(100, 16, dtype=I32),
        )
        config = _mpp(block_sizes=[16, 32], num_warps=4)
        _assert_parts_over_k(render_msl(words_rhs_k_specialized, args, config))
        # One binding for another N.
        other = (args[0], torch.zeros(75, 16, dtype=I32))
        assert words_rhs_k_specialized.bind(other) is words_rhs_k_specialized.bind(args)


class TestKMajor:
    """A stacked rhs merged into K from a ``:`` slice is staged K-major,
    ``[N][K]``, and read transposed (``TestStackedOperands.test_parts_over_k``);
    one stacked over a K loop's tile stays row-major, ``[K][N]``, whose
    threads may walk N (``mpp_matmul._stacked_from_slice``)."""

    def test_tiled_k_stays_row_major(self) -> None:
        # Codes stacked into a K loop's tile of words (K = 8 * bk), with a K
        # tail, at two tiles.
        for kw, config in (
            (16, _mpp(block_sizes=[4, 16, 32], num_warps=4)),
            (13, _mpp(block_sizes=[4, 16, 32], num_warps=4)),
            (16, _mpp(block_sizes=[2, 16, 16], num_warps=2)),
        ):
            bk, _, bn = config.block_sizes
            args = (
                torch.zeros(37, 8 * kw, dtype=torch.float16),
                torch.zeros(kw, 40, dtype=I32),
            )
            msl = render_msl(words_rhs_k_tiled, args, config)
            assert f"matmul2d_descriptor(16, {bn}, {8 * bk}, false, false, " in msl, msl
            for r in range(8):
                assert re.search(
                    rf"_mpp_tile\[\(\(\(\(8 \* \(indices_\d+(__lane\d+)? - offset_\d+\)\) "
                    rf"\+ {r}\) \* {bn}\) \+ \(indices_\d+(__lane\d+)? - offset_\d+\)\)\]",
                    msl,
                ), msl
            assert re.search(
                rf"dextents<int32_t, 2>\({bn}, \(int\)metal::min\(\(long\)\(\(8 \* \(end_\d+ - "
                rf"offset_\d+\)\)\), \(long\){8 * bk}\)\), "
                rf"metal::array<int32_t, 2>\(\{{1, {bn}\}}\)\);",
                msl,
            ), msl


#: A run of four staging writes stored as one vector
#: (``msl_ast_walker._stage_runs``), up to its index into the tile.
_STAGE_RUN = r"\*\(\(threadgroup vec<half, 4>\*\)&_mpp_tile\["


def _assert_parts_over_k(msl: str, buffer: str | None = None) -> None:
    """The rhs of ``words_rhs_k``'s op is its whole K (128), staged K-major
    and read transposed: parts 0-3 and 4-7 of word w at rows 8 w and 8 w + 4
    of column n, as runs of four into the staged tile the op's rhs reads
    (``buffer``, when given)."""
    assert "matmul2d_descriptor(16, 32, 128, false, true, " in msl, msl
    rhs = re.search(
        r"_mpp_b = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>"
        r"\((_mpp_tile(?:_\d+)?), dextents<int32_t, 2>\([^;]*128\), 32\), "
        r"metal::array<int32_t, 2>\(\{1, 128\}\)\);",
        msl,
    )
    assert rhs is not None, msl
    assert buffer is None or rhs.group(1) == buffer, msl
    for r in (0, 4):
        assert re.search(
            rf"\*\(\(threadgroup vec<half, 4>\*\)&{rhs.group(1)}\["
            r"\(\(\(indices_\d+ - offset_\d+\) \* 128\) \+ "
            rf"\(\(8 \* \(indices_\d+ - 0\)\) \+ {r}\)\)\]\)",
            msl,
        ), msl


def _dealt(msl: str, axis: int, extent: int) -> list[str]:
    """The lane loops over ``extent`` lanes dealt over the ``n`` threads of
    axis ``axis`` (``mpp_matmul._Replicas._deal``): round robin (``for (int
    l = tid[axis]; l < extent; l += n)``), in blocks of ``extent / n``
    adjacent lanes where their loads go first (``for (int l_blk = 0; l_blk <
    b; l_blk += 1) { auto l = ((static_cast<int>(tid[axis]) * b) +
    l_blk);``), or, for a nest's inner loop of one lane per thread, ``auto
    l = static_cast<int>(tid[axis]);``.  A block run in runs of 4
    (``_mpp_run_`` loops) matches none of these."""
    n = int(re.search(rf"_TG_SIZE_{'XYZ'[axis]} = (\d+);", msl)[1])  # pyrefly: ignore
    found = re.findall(
        rf"for \(int (\w+) = tid\[{axis}\]; \1 < {extent}; \1 \+= {n}\)", msl
    )
    tid = rf"static_cast<int>\(tid\[{axis}\]\)"
    if extent > n and extent % n == 0:
        b = extent // n
        found += re.findall(
            rf"for \(int (\w+)_blk = 0; \1_blk < {b}; \1_blk \+= 1\) \{{\s*"
            rf"auto \1 = \(\({tid} \* {b}\) \+ \1_blk\);",
            msl,
        )
    if extent == n:
        found += re.findall(rf"auto (\w+) = {tid};", msl)
    return found


class TestLaneSink:
    """A ``:`` dim's lanes around a kernel's body, whose K loop holds the MPP
    ops, run inside the K loop, distributed around the ops
    (``mpp_matmul._sink_lane_loop``, ``_distribute_lane_loop``), and a
    staging nest of two lane loops is dealt over two thread axes
    (``_Replicas.spread_nest``)."""

    def test_sunk_into_the_k_loop(self) -> None:
        # The words' lanes, which the jam copied 16 times per K tile, run in
        # a loop inside the K loop, before the op.
        args = (
            torch.zeros(37, 100, dtype=torch.float16),
            torch.zeros(100, 16, dtype=I32),
        )
        msl = render_msl(words_rhs_n, args, _mpp(block_sizes=[16, 16], num_warps=4))
        assert "__lane" not in msl, msl
        k_loop = msl.index("for (int offset_1 = 0; offset_1 < 100;")
        words = re.search(r"for \(int slice_lane_\d+ = 0; slice_lane_\d+ < 16;", msl)
        assert words is not None, msl
        assert k_loop < words.start() < msl.index(".run(_mpp_a, _mpp_b"), msl

    def test_two_ops_in_the_k_loop(self) -> None:
        # QK and PV over word tiles: the key words' staging nest is dealt
        # over both thread axes, its writes without an owner test.
        args = (
            torch.zeros(37, 128, dtype=torch.float16),
            torch.zeros(100, 16, dtype=I32),
            torch.zeros(100, 16, dtype=I32),
        )
        for config, bn in (
            (_mpp(block_sizes=[16, 32], num_warps=4), 32),
            (_mpp(block_sizes=[16, 64], num_warps=4), 64),
            (_mpp(block_sizes=[16, 32], num_warps=2), 32),
        ):
            msl = render_msl(words_two_matmuls, args, config)
            assert msl.count("matmul2d<") == 2, msl
            assert "__lane" not in msl, msl
            assert _dealt(msl, 0, 16) and _dealt(msl, 1, bn), msl
            assert re.search(
                r"if \(\(\(indices_\d+ - 0\) < 16\)\) \{ "
                + _STAGE_RUN
                + r"\(\(\(indices_\d+ - "
                r"offset_\d+\) \* 128\) \+ \(\(8 \* \(indices_\d+ - 0\)\) \+ 4\)\)\]\)",
                msl,
            ), msl

    def test_attention(self) -> None:
        # The 4-bit KV cache attention: K's words stacked into the head dim
        # (K-major), V stacked or gathered at hl.arange(d), on MPP at both
        # tiles the benchmark runs.
        g, r, d, s = 2, 16, 128, 320
        q = torch.zeros(g, r, d, dtype=torch.float16)
        words = torch.zeros(s, g, 16, dtype=I32)
        pairs = torch.zeros(s, g, 8, dtype=torch.float16)
        pos = torch.tensor([s - 21])
        for qat, stack_v, config, bn in (
            (False, False, _mpp(block_sizes=[16, 32], num_warps=2), 32),
            (True, True, _mpp(block_sizes=[16, 64], num_warps=4), 64),
        ):
            args = (q, words, pairs, words, pairs, pos, 0.088, 4, qat, stack_v)
            msl = render_msl(words_attention, args, config)
            assert msl.count("matmul2d<") == 2, msl
            assert f"matmul2d_descriptor(16, {bn}, 128, false, true, " in msl, msl
            assert "__lane" not in msl, msl
            if stack_v:
                # Both staging nests unrolled, their loads issued a stage
                # early (``_pipeline_loads``).
                assert "__p0u" in msl and "__p1u" in msl, msl
            else:
                assert _dealt(msl, 0, 16) and _dealt(msl, 1, bn), msl

    def test_staging_in_blocks_loads_first(self) -> None:
        # The key words' staging nest at 4 x 8 x 8 threads: a thread stages
        # a block of 4 adjacent words of one key (``mpp_matmul._Replicas.
        # _deal``), the keys' inner loop one lane per thread.  The block's
        # loads are issued first into lane arrays (``_loads_first``), four
        # words a load (``lane_vectors``), and each word's 8 parts are
        # stored as two 4-element vectors into the 16-byte-aligned tile
        # (``msl_ast_walker._stage_runs``).
        args = (
            torch.zeros(37, 128, dtype=torch.float16),
            torch.zeros(100, 16, dtype=I32),
            torch.zeros(100, 16, dtype=I32),
        )
        config = _mpp(block_sizes=[16, 64], num_warps=8, num_threads=[16, 16])
        msl = render_msl(words_two_matmuls, args, config)
        assert _dealt(msl, 0, 16), msl
        assert re.search(r"auto lane_\d+ = static_cast<int>\(tid\[1\]\);", msl), msl
        assert re.search(r"int _mpp_lanes_\d+\[4\];", msl), msl
        assert re.search(r"_helion_vload4(_selected)?\(load_\d+_run, \w+, ", msl), msl
        assert re.search(r"_mpp_lanes_\d+\[slice_lane_\d+_blk\] = load_\d+;", msl), msl
        assert re.search(_STAGE_RUN, msl), msl
        assert re.search(
            r"threadgroup half _mpp_tile\[\d+\] __attribute__\(\(aligned\(16\)\)\);",
            msl,
        ), msl

    def test_staging_in_runs_of_four(self) -> None:
        # 8 words a thread at 2 x 8 x 8 threads: the words' and their scales'
        # lane arrays would take 64 bytes, past
        # ``lane_fold.MAX_WIDE_LANE_ARRAY_BYTES``, so a thread's block of 8
        # runs as two runs of 4 words, each run's loads first (32 bytes), its
        # words four at a time.
        g, s = 2, 320
        words = torch.zeros(s, g, 16, dtype=I32)
        pairs = torch.zeros(s, g, 8, dtype=F16)
        args = (
            torch.zeros(g, 16, 128, dtype=F16),
            words,
            pairs,
            words,
            pairs,
            torch.tensor([s - 21]),
            0.088,
            4,
            False,
            False,
        )
        config = _mpp(block_sizes=[16, 64], num_warps=4, num_threads=[16, 8])
        msl = render_msl(words_attention, args, config)
        assert re.search(
            r"for \(int _mpp_run_slice_lane_\d+ = 0; _mpp_run_slice_lane_\d+ < 2; ", msl
        ), msl
        assert re.search(r"int _mpp_lanes_\d+\[4\];", msl), msl
        assert re.search(r"_helion_vload4(_selected)?\(load_\d+_run, kc, ", msl), msl
        assert re.search(_STAGE_RUN, msl), msl


def _lane_loop(source: str) -> ast.For:
    loop = ast.parse(textwrap.dedent(source)).body[0]
    assert isinstance(loop, ast.For)
    return loop


def _unparse(stmts: list[ast.stmt] | None) -> str | None:
    if stmts is None:
        return None
    return ast.unparse(ast.fix_missing_locations(ast.Module(stmts, [])))


class TestStageRuns:
    """Runs of four staging writes of consecutive elements, stored as one
    vector (``msl_ast_walker._stage_runs``), on hand-written statements."""

    @staticmethod
    def _runs(lines: list[str]) -> list[int]:
        stmts = ast.parse("\n".join(lines)).body
        return sorted(msl_ast_walker._stage_runs(stmts))

    @staticmethod
    def _write(r: int, base: str = "(i - o) * 128", pred: str = "p") -> str:
        return (
            f"_helion_mpp_stage(t, {base} + (8 * j + {r}), "
            f"static_cast(half, v{r}), {pred}, ())"
        )

    def test_four_and_eight(self) -> None:
        assert self._runs([self._write(r) for r in range(4)]) == [0]
        assert self._runs([self._write(r) for r in range(8)]) == [0, 4]

    def test_kept(self) -> None:
        cases = {
            # The first element 1 past a multiple of four.
            "unaligned": [self._write(r) for r in range(1, 5)],
            # A row of 6 elements: the base isn't a multiple of four.
            "base": [self._write(r, base="(i - o) * 6") for r in range(4)],
            "predicates": [self._write(r, pred=f"p{r % 2}") for r in range(4)],
            "a statement between": [
                *(self._write(r) for r in range(2)),
                "x = 1",
                *(self._write(r) for r in range(2, 4)),
            ],
            "a gap": [self._write(r) for r in (0, 1, 2, 4)],
            "bfloat": [
                self._write(r).replace("static_cast(half", "static_cast(bfloat")
                for r in range(4)
            ],
        }
        for name, lines in cases.items():
            assert self._runs(lines) == [], name


class TestLaneDistribution:
    """``mpp_matmul._distribute_lane_loop`` and ``_sink_lane_loop`` on
    hand-built lane loops: what moves, what repeats, and what they leave to
    the jam (None)."""

    @staticmethod
    def _distribute(source: str) -> str | None:
        return _unparse(
            mpp_matmul._distribute_lane_loop(_lane_loop(source), "slice_lane_0", set())
        )

    @staticmethod
    def _sink(source: str, coop: set[str]) -> str | None:
        return _unparse(
            mpp_matmul._sink_lane_loop(_lane_loop(source), "slice_lane_0", coop)
        )

    def test_repeats_a_load(self) -> None:
        # A load of a tensor the loop never stores reads the same value
        # anywhere in it, so the run that needs it repeats it.
        assert self._distribute(
            """
            for slice_lane_0 in range(4):
                q = tl.load(x + slice_lane_0)
                _mpp_acc_0 = _helion_mpp_acc(0, a)
                tl.store(out + slice_lane_0, q)
            """
        ) == textwrap.dedent(
            """\
            _mpp_acc_0 = _helion_mpp_acc(0, a)
            for slice_lane_0 in range(4):
                q = tl.load(x + slice_lane_0)
                tl.store(out + slice_lane_0, q)"""
        )

    def test_moves_a_fresh_accumulator_ahead(self) -> None:
        # An accumulator filled with a constant reads no lane and writes no
        # memory, so it goes ahead of the run before it, which then runs on
        # with the statements after it in one lane loop.
        assert self._distribute(
            """
            for slice_lane_0 in range(4):
                i = slice_lane_0 * 16
                i = i + 1
                tl.store(y + i, 1.0)
                _mpp_acc_0 = _helion_mpp_acc(0, None)
                tl.store(out + i, 2.0)
            """
        ) == textwrap.dedent(
            """\
            _mpp_acc_0 = _helion_mpp_acc(0, None)
            for slice_lane_0 in range(4):
                i = slice_lane_0 * 16
                i = i + 1
                tl.store(y + i, 1.0)
                tl.store(out + i, 2.0)"""
        )

    def test_repeats_what_a_run_reads_before_it_assigns(self) -> None:
        # i = i + 1 reads the first run's i, which it then replaces: the later
        # run repeats the definition that stood when it began.
        assert self._distribute(
            """
            for slice_lane_0 in range(4):
                i = slice_lane_0 * 16
                _mpp_acc_0 = _helion_mpp_acc(0, a)
                i = i + 1
                tl.store(out + i, 2.0)
            """
        ) == textwrap.dedent(
            """\
            _mpp_acc_0 = _helion_mpp_acc(0, a)
            for slice_lane_0 in range(4):
                i = slice_lane_0 * 16
                i = i + 1
                tl.store(out + i, 2.0)"""
        )

    def test_reassigned_after_a_read_declines(self) -> None:
        # A later run would rebuild i from its last assignment, which reads
        # the earlier one: not repeated, so the jam takes the loop.
        for source in (
            """
            for slice_lane_0 in range(4):
                i = slice_lane_0 * 16
                tl.store(y + i, 1.0)
                _mpp_acc_0 = _helion_mpp_acc(0, a)
                i = i + 1
                tl.store(out + i, 2.0)
            """,
            """
            for slice_lane_0 in range(4):
                i = slice_lane_0
                j = i + 1
                _mpp_acc_0 = _helion_mpp_acc(0, a)
                i = j + 1
                tl.store(out + slice_lane_0, i)
            """,
        ):
            assert self._distribute(source) is None, source

    def test_sink_declines(self) -> None:
        # The K loop assigns x after its repeated start, so a store after the
        # loop reads the loop's value; and an assignment under an if that may
        # not run leaves s carried across K iterations.
        for source, coop in (
            (
                """
                for slice_lane_0 in range(4):
                    x = 0.0
                    for offset_1 in range(4):
                        _mpp_acc_0 = _helion_mpp_acc(0, a)
                        x = slice_lane_0 + offset_1
                    tl.store(out + slice_lane_0, x)
                """,
                set(),
            ),
            (
                """
                for slice_lane_0 in range(4):
                    s = 0.0
                    for offset_0 in tl.range(0, 2):
                        if offset_0 == 0:
                            s = slice_lane_0 + 1.0
                        _helion_mpp_stage(tile, slice_lane_0, s, True, ())
                        acc = _helion_mpp_run(acc)
                """,
                {"acc"},
            ),
        ):
            assert self._sink(source, coop) is None, source


class TestPipelinedLoads:
    """An MPP K loop's staging nests issue their loads a stage early
    (``mpp_matmul._pipeline_loads``): V's after K's writes, and K's for the
    next K tile after V's, with the first tile's ahead of the loop."""

    @staticmethod
    def _cache(s: int) -> tuple[torch.Tensor, ...]:
        words = torch.zeros(s, 2, 16, dtype=I32)
        pairs = torch.zeros(s, 2, 8, dtype=torch.float16)
        return torch.zeros(2, 16, 128, dtype=torch.float16), words, pairs, words, pairs

    def test_loads_a_stage_early(self) -> None:
        q, kc, ks, vc, vs = self._cache(320)
        args = (q, kc, ks, vc, vs, torch.tensor([299]), 0.088, 4, False, True)
        msl = render_msl(words_attention, args, _mpp(block_sizes=[16, 32], num_warps=2))
        # Both ends come from the position tensor and can span uint.
        k_loop = msl.index("for (long offset_")
        qk_run, pv_run = (m.start() for m in re.finditer(r"_mpp_op_\d\.run\(", msl))
        # The first K tile's codes and pairs, ahead of the loop.
        assert re.search(r"auto load_\w+ = \(mask_\w+ \? kc\[", msl[:k_loop]), msl
        # V's loads after K's staging writes, before the QK op.
        v_loads = [m.start() for m in re.finditer(r"\? vc\[", msl)]
        assert v_loads and k_loop < v_loads[0] and v_loads[-1] < qk_run, msl
        assert msl.rindex("_mpp_tile[", 0, v_loads[0]) > k_loop, msl
        # The next K tile's, after V's staging writes, before the PV op.
        nxt = [
            m.start()
            for m in re.finditer(r"\n\s+load_\w+ = \(mask_\w+ \? kc\[", msl[k_loop:])
        ]
        assert nxt, msl
        assert msl.rindex("_mpp_tile[", 0, pv_run) < k_loop + nxt[0] < pv_run, msl

    def test_whole_tiles_keep_their_loads(self) -> None:
        # Over whole key tiles the loads have no mask, which the next tile's
        # loads past the last tile would need: not issued early.  A tail
        # masks them, and they are.
        config = _mpp(block_sizes=[16, 32], num_warps=2)
        for s, early in ((256, False), (300, True)):
            q, kc, ks, vc, vs = self._cache(s)
            msl = render_msl(words_attention_whole, (q, kc, ks, vc, vs, 0.088), config)
            assert msl.count("matmul2d<") == 2, msl
            assert ("__p0u" in msl) is early, msl

    def test_copies_capped_over_the_whole_nest(self) -> None:
        # The nest's copies are its loops' extents multiplied: 4 x 4 unrolls,
        # 8 x 4 is over the cap of 16.
        for outer, unrolled in ((4, True), (8, False)):
            nest = _lane_loop(
                f"""
                for lane_0 in range({outer}):
                    for lane_1 in range(4):
                        v = tl.load(x + lane_0 * 4 + lane_1, None)
                        _helion_mpp_stage(_mpp_tile, lane_0 * 4 + lane_1, v, True, ())
                """
            )
            flat = mpp_matmul._unroll_nest(nest, "p0u", {})
            assert (flat is not None) is unrolled, outer

    @staticmethod
    def _two_nests(first: str) -> ast.For:
        """A K loop of two staging nests, each before an op, whose loads are
        masked below the loop's end, the first nest's body *first*: one
        :func:`mpp_matmul._pipeline_loop` takes."""
        nest = textwrap.indent(textwrap.dedent(first), " " * 8)
        loop = ast.parse(
            "for offset_1 in tl.range(0, end, 32):\n"
            "    for lane_0 in range(2):\n"
            f"{nest}"
            "    acc = _helion_mpp_run(acc)\n"
            "    for lane_1 in range(2):\n"
            "        j = offset_1 + lane_1\n"
            "        w = tl.load(b + j, j < end, other=0)\n"
            "        _helion_mpp_stage(tile_b, lane_1, w, True, ())\n"
            "    acc = _helion_mpp_run(acc)\n"
        ).body[0]
        assert isinstance(loop, ast.For)
        return loop

    _NEST_A = """
        i = offset_1 + lane_0
        v = tl.load(a + i, i < end, other=0)
        _helion_mpp_stage(tile_a, lane_0, v, True, ())
    """

    def test_a_load_moves_only_where_it_overwrites_nothing(self) -> None:
        # Moved ahead of the staging writes, a second load of v would
        # overwrite the first before tile_a's write reads it: that nest keeps
        # its loads.  v scaled after its load still moves the load.
        again = """
            v = tl.load(c + i, i < end, other=0)
            _helion_mpp_stage(tile_c, lane_0, v, True, ())
        """
        scaled = """
            i = offset_1 + lane_0
            v = tl.load(a + i, i < end, other=0)
            v = v * 2.0
            _helion_mpp_stage(tile_a, lane_0, v, True, ())
        """
        for first, piped in (
            (textwrap.dedent(self._NEST_A) + textwrap.dedent(again), False),
            (scaled, True),
        ):
            out = mpp_matmul._pipeline_loop(
                self._two_nests(first), set(), frozenset(), None
            )
            assert (out is not None) is piped, first

    def test_a_load_stays_behind_a_read_that_stays(self) -> None:
        # keep reads v's first load and stays in the body (it is also copied
        # ahead, into w's slice): v's second load can't move ahead of it.
        first = """
            i = offset_1 + lane_0
            v = tl.load(a + i, i < end, other=0)
            keep = v + 1
            w = tl.load(c + i, (i < end) & (keep > 0), other=0)
            v = tl.load(d + i, i < end, other=0)
            _helion_mpp_stage(tile_a, lane_0, keep + w + v, True, ())
        """
        loop = self._two_nests(first)
        assert mpp_matmul._pipeline_loop(loop, set(), frozenset(), None) is None

    def test_a_load_keeps_its_place_behind_what_stays(self) -> None:
        # v = 0.0 is in no slice and stays: moved ahead of it, the load of c
        # would be reset to 0.0 before tile_c's write, and v__p0u0 would be
        # declared ahead in the load's type.  p's reassignment
        # alone in the mask's slice would declare p ahead as a float, where
        # the rolled loop truncates into p's int.
        for first in (
            """
            i = offset_1 + lane_0
            v = 0.0
            _helion_mpp_stage(tile_a, lane_0, v, True, ())
            v = tl.load(c + i, i < end, other=0)
            _helion_mpp_stage(tile_c, lane_0, v, True, ())
            """,
            """
            i = offset_1 + lane_0
            p = 0
            p = static_cast(float, 3) / 2
            v = tl.load(a + i, (i < end) & (p > 1), other=0)
            _helion_mpp_stage(tile_a, lane_0, v, True, ())
            """,
        ):
            loop = self._two_nests(first)
            assert mpp_matmul._pipeline_loop(loop, set(), frozenset(), None) is None, (
                first
            )

    def test_the_prologue_reads_a_literal_as_its_value(self) -> None:
        # flag is declared in the K body's block: the first tile's loads
        # ahead of the loop read its value, declaring nothing at that scope.
        first = """
            i = offset_1 + lane_0
            v = tl.load(a + i, (i < end) & (flag > 0), other=0)
            _helion_mpp_stage(tile_a, lane_0, v, True, ())
        """
        loop = self._two_nests(first)
        loop.body.insert(0, ast.parse("flag = 1").body[0])
        out = mpp_matmul._pipeline_loop(loop, set(), frozenset(), None)
        assert out is not None
        *prologue, rolled = out
        assert rolled is loop
        text = ast.unparse(ast.fix_missing_locations(ast.Module(prologue, [])))
        assert "flag" not in text and "1 > 0" in text, text
        # The loop's start reads flag before the body assigns it: the
        # prologue's first tile starts at flag, its mask reads the literal.
        loop = self._two_nests(first)
        loop.body.insert(0, ast.parse("flag = 1").body[0])
        assert isinstance(loop.iter, ast.Call)
        loop.iter.args[0] = ast.Name("flag", ast.Load())
        out = mpp_matmul._pipeline_loop(loop, set(), frozenset(), None)
        assert out is not None
        text = ast.unparse(ast.fix_missing_locations(ast.Module(out[:-1], [])))
        assert "i__p0u0 = flag + lane_0__p0u0" in text and "1 > 0" in text, text
        # A literal assigned to the K index rebinds the rolled loop's
        # counter: the nest keeps its loads.
        loop = self._two_nests(self._NEST_A)
        loop.body.insert(0, ast.parse("offset_1 = 1").body[0])
        assert mpp_matmul._pipeline_loop(loop, set(), frozenset(), None) is None
        # Declared before the K loop, flag takes the body's value in its own
        # type in the rolled loop (and may be the loop's start): no literal,
        # so the nest keeps its loads.
        loop = self._two_nests(first)
        loop.body.insert(0, ast.parse("flag = 1").body[0])
        out = mpp_matmul._pipeline_loads(
            [ast.parse("flag = False").body[0], loop], frozenset(), None
        )
        assert "__p0u" not in "\n".join(map(ast.unparse, out)), out

    def test_a_name_bound_before_the_k_loop_keeps_its_nest(self) -> None:
        # The rolled nest assigns into the kernel's v (or an enclosing loop's
        # v, or the K index), in its type, and the code after the K loop reads
        # the last lane's value.
        loop = self._two_nests(self._NEST_A)
        out = mpp_matmul._pipeline_loads(
            [ast.parse("v = 0").body[0], loop], frozenset(), None
        )
        assert "__p0u" not in "\n".join(map(ast.unparse, out)), out
        outer = ast.parse("for v in range(2):\n    pass").body[0]
        assert isinstance(outer, ast.For)
        outer.body = [self._two_nests(self._NEST_A)]
        out = mpp_matmul._pipeline_loads([outer], frozenset(), None)
        assert "__p0u" not in "\n".join(map(ast.unparse, out)), out
        # Nests that read only lane indices, the first assigning the K index.
        loop = ast.parse(
            "for offset_1 in tl.range(0, end, 32):\n"
            "    for lane_0 in range(2):\n"
            "        v = tl.load(a + lane_0, None)\n"
            "        _helion_mpp_stage(tile_a, lane_0, v, True, ())\n"
            "        offset_1 = 0\n"
            "    acc = _helion_mpp_run(acc)\n"
            "    for lane_1 in range(2):\n"
            "        w = tl.load(b + lane_1, None)\n"
            "        _helion_mpp_stage(tile_b, lane_1, w, True, ())\n"
            "    acc = _helion_mpp_run(acc)\n"
        ).body[0]
        assert isinstance(loop, ast.For)
        assert mpp_matmul._pipeline_loop(loop, set(), frozenset(), None) is None

    def test_a_statement_that_runs_again_keeps_its_nest(self) -> None:
        # A slice's statements that aren't loads are copied ahead and run
        # again in place: v = 0 would reset the moved load of a, and w = w + 1
        # would add 1 twice.  Two sibling lane loops that load v share its
        # copies' names, so the second load would overwrite the first.
        for first in (
            """
            i = offset_1 + lane_0
            v = 0
            u = tl.load(b + v, None)
            v = tl.load(a + i, i < end, other=0)
            _helion_mpp_stage(tile_a, lane_0, v, True, ())
            _helion_mpp_stage(tile_c, lane_0, u, True, ())
            """,
            """
            i = offset_1 + lane_0
            w = tl.load(b + lane_0, None)
            w = w + 1
            u = tl.load(c + w, None)
            _helion_mpp_stage(tile_a, lane_0, w + u, True, ())
            """,
            """
            for lane_2 in range(2):
                v = tl.load(a + lane_2, None)
                _helion_mpp_stage(tile_a, lane_2, v, True, ())
            for lane_2 in range(2):
                v = tl.load(c + lane_2, None)
                _helion_mpp_stage(tile_c, lane_2, v, True, ())
            """,
        ):
            loop = self._two_nests(first)
            out = mpp_matmul._pipeline_loop(loop, set(), frozenset(), None)
            assert out is None, first

    def test_a_value_carried_out_of_its_lane_loop_keeps_its_nest(self) -> None:
        # The rolled loop carries v (or carry) from lane to lane and out of
        # the inner loop, in the type of its first declaration, where each
        # copy would name its own: such nests aren't unrolled.
        for first in (
            """
            i = offset_1 + lane_0
            v = tl.load(a + i, i < end, other=0)
            for lane_2 in range(2):
                v = tl.load(c + i, i < end, other=0)
                _helion_mpp_stage(tile_c, lane_2, v, True, ())
            _helion_mpp_stage(tile_a, lane_0, v, True, ())
            """,
            """
            carry = 0.0
            for lane_2 in range(2):
                carry = carry + 1.0
            _helion_mpp_stage(tile_a, lane_0, carry, True, ())
            """,
        ):
            nest = self._two_nests(first).body[0]
            assert isinstance(nest, ast.For)
            assert mpp_matmul._unroll_nest(nest, "p0u", {}) is None, first
        # A name the K body assigns before the nest, reassigned in it.
        loop = self._two_nests(self._NEST_A)
        loop.body.insert(0, ast.parse("v = 0.0").body[0])
        assert mpp_matmul._pipeline_loop(loop, set(), frozenset(), None) is None

    def test_pipelined_copies_keep_apart_from_the_kernels_names(self) -> None:
        # The kernel's v__p0u0 keeps its binding: the first nest's copies,
        # their loads moved ahead of the loop and the staging writes that
        # read them, take the tag p0_0u.
        out = mpp_matmul._pipeline_loop(
            self._two_nests(self._NEST_A), set(), frozenset(), {"v__p0u0"}
        )
        assert out is not None
        stmts = [x for s in out for x in ast.walk(s) if isinstance(x, ast.stmt)]
        targets = {t.id for x in stmts if isinstance(x, ast.Assign) for t in x.targets}
        assert "v__p0u0" not in targets, targets
        assert {"v__p0_0u0", "v__p0_0u1", "w__p1u0"} <= targets, targets
        stages = [ast.unparse(x.value) for x in stmts if isinstance(x, ast.Expr)]
        assert any("tile_a, lane_0__p0_0u0, v__p0_0u0" in x for x in stages), stages

    def test_a_later_k_loops_copies_keep_apart(self) -> None:
        # Two pipelined K loops with the same nests: the second's copies take
        # p0_0u where the first's (declared at the same scope) take p0u.  A
        # kernel name spelled like no copy keeps the tag.
        taken = {"v__p0u9"}
        loops = [self._two_nests(self._NEST_A), self._two_nests(self._NEST_A)]
        out = mpp_matmul._pipeline_loads(loops, frozenset(), taken)
        text = ast.unparse(ast.fix_missing_locations(ast.Module(out, [])))
        assert "v__p0u0 =" in text and "v__p0_0u0 =" in text, text
        # The lane passes after it see only the kernel's names.
        assert taken == {"v__p0u9"}, taken

    def test_next_tile_loads_need_a_bound(self) -> None:
        # A mask that reads the K index but doesn't bound it below the loop's
        # end (a user mask such as tile.index >= 1) doesn't keep the next
        # tile's loads inside the tensor.
        end = ast.parse("static_cast(uint, v_8)", mode="eval").body
        for mask, bounded in (
            ("indices_1 >= 1", False),
            ("(indices_1 - 1) < v_8", False),
            ("(indices_1 >= offset_1) & (indices_1 < v_8)", True),
        ):
            sl = ast.parse(
                textwrap.dedent(
                    f"""
                    lane_0 = tid[0] + 0
                    indices_1 = offset_1 + lane_0
                    mask_1 = {mask}
                    load_1 = tl.load(x + indices_1, mask_1, other=0)
                    """
                )
            ).body
            assert mpp_matmul._bounded_on(sl, "offset_1", end) is bounded, mask
        # A bound on a K-derived name that doesn't advance with K (j = i % 16)
        # leaves the next tile's rows unbounded.
        sl = ast.parse(
            textwrap.dedent(
                """
                lane_0 = tid[0] + 0
                i = offset_1 + lane_0
                j = i % 16
                load_1 = tl.load(x + i * 16 + j, j < v_8, other=0)
                """
            )
        ).body
        assert not mpp_matmul._bounded_on(sl, "offset_1", end)
        # An offset that may be negative lets i < end hold one tile past it.
        sl = ast.parse(
            textwrap.dedent(
                """
                lane_0 = tid[0] + 0
                i = offset_1 + (lane_0 - 1)
                load_1 = tl.load(x + i + 1, i < v_8, other=0)
                """
            )
        ).body
        assert not mpp_matmul._bounded_on(sl, "offset_1", end)
        # A name assigned twice has no one value to judge by.
        for src in (
            """
            lane_0 = tid[0] + 0
            i = offset_1 + lane_0
            j = offset_1 + lane_0
            j = j % 16
            load_1 = tl.load(x + i * 16 + j, j < v_8, other=0)
            """,
            """
            l = tid[0] + 0
            l = l - 1
            i = offset_1 + l
            load_1 = tl.load(x + i + 1, i < v_8, other=0)
            """,
        ):
            sl = ast.parse(textwrap.dedent(src)).body
            assert not mpp_matmul._bounded_on(sl, "offset_1", end), src
        # A mask built from itself: followed once, not forever.
        sl = ast.parse(
            textwrap.dedent(
                """
                lane_0 = tid[0] + 0
                indices_1 = offset_1 + lane_0
                mask_1 = indices_1 < v_8
                mask_1 = mask_1 & (indices_1 >= 0)
                load_1 = tl.load(x + indices_1, mask_1, other=0)
                """
            )
        ).body
        assert not mpp_matmul._bounded_on(sl, "offset_1", end)

    def test_nested_load_stays(self) -> None:
        # A load inside another load's address isn't a whole-statement load:
        # the nest keeps its loads in place.
        flat = ast.parse(
            "v = tl.load(x + tl.load(p + lane_0, None), None, other=0)"
        ).body
        assert mpp_matmul._load_slices(flat, {"p"}, frozenset()) is None
