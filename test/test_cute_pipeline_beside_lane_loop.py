"""Pure-AST tests of ``pipeline_inner_loads`` on a tile loop that holds
register statements beside its lane loop: the accumulator a V-fold starts
ahead of the lane loop and the reduction it ends with (``hoist_warp_reduce``),
as the transposed copy and sum over r of better-benchmark's
sum_3759dcabdc6f emits them.  No CUDA."""

from __future__ import annotations

import ast
import os
import textwrap
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.pipeline_inner_loads import pipeline_inner_loads
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_LOAD = (
    "cute.arch.load(in0.iterator + cutlass.Int32(lane_base_2) * "
    "cutlass.Int32(in0.layout.stride[1]) if lane_base_2 < 128 else in0.iterator, "
    "ir.VectorType.get([16], cutlass.Uint16.mlir_type))"
)


def _tile_loop(before: str = "", after: str = "") -> str:
    return textwrap.dedent(
        f"""
        for tile_offset_2 in range(0, 128, 32):
            _helion_vfold_acc_0 = cutlass.Float32(0)
            {before}
            for lane_2 in range(1):
                lane_base_2 = tile_offset_2 + cutlass.Int32(cute.arch.thread_idx()[1]) * 16
                _tile_unroll_vec_2_0 = {_LOAD}
                for vec_lane_2 in cutlass.range_constexpr(16):
                    load = cutlass.Uint16(_tile_unroll_vec_2_0[vec_lane_2]).bitcast(cutlass.BFloat16)
                    _helion_vfold_acc_0 = _helion_vfold_acc_0 + cutlass.Float32(load)
            sum_1 = cutlass.Float32(_cute_grouped_reduce_warp(_helion_vfold_acc_0, 'sum', cutlass.Float32(0), cutlass.Int32(cute.arch.thread_idx()[0]), pre=16, group_span=32))
            acc = acc + sum_1
            {after}
        """
    )


def _pipelined(src: str) -> str:
    body = pipeline_inner_loads(ast.parse(src).body)
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


class TestPipelineBesideLaneLoop(TestCase):
    def test_register_statements_beside_the_lane_loop_keep_the_pipeline(
        self,
    ) -> None:
        # The first tile's packet is issued ahead of the loop, each lane
        # takes the prefetched one and issues the next tile's; the V-fold's
        # accumulator and reduction stay where they were.
        out = _pipelined(_tile_loop())
        module = ast.parse(out)
        prologue = [ast.unparse(stmt) for stmt in module.body[:-1]]
        self.assertTrue(prologue[0].startswith("_pipe_lane_base_0 = "))
        self.assertTrue(prologue[1].startswith("_pipe_load_0 = cute.arch.load("))
        (tile_loop,) = [n for n in module.body if isinstance(n, ast.For)]
        texts = [ast.unparse(stmt) for stmt in tile_loop.body]
        self.assertEqual(texts[0], "_helion_vfold_acc_0 = cutlass.Float32(0)")
        self.assertTrue(texts[2].startswith("sum_1 = "))
        self.assertEqual(texts[3], "acc = acc + sum_1")
        lane = [ast.unparse(stmt) for stmt in tile_loop.body[1].body]
        self.assertEqual(lane[0], "lane_base_2 = _pipe_lane_base_0")
        self.assertEqual(lane[1], "_tile_unroll_vec_2_0 = _pipe_load_0")
        self.assertTrue(lane[2].startswith("_pipe_lane_base_0 = "))
        self.assertTrue(lane[3].startswith("_pipe_load_0 = cute.arch.load("))

    def test_the_carried_only_gate_sees_the_carried_write_beside_the_lane_loop(
        self,
    ) -> None:
        # HELION_LOAD_PIPELINE_CARRIED_ONLY pipelines a loop that carries a
        # scalar into the next tile: here ``acc``, written beside the lane
        # loop, not in it.
        src = "acc = cutlass.Float32(0.0)\n" + _tile_loop()
        with patch.dict(os.environ, {"HELION_LOAD_PIPELINE_CARRIED_ONLY": "1"}):
            self.assertIn("_pipe_load", _pipelined(src))

    def test_a_store_beside_the_lane_loop_keeps_the_loads_in_place(self) -> None:
        # The next tile's packet would be read before this statement wrote.
        src = _tile_loop(after="(out1.iterator + tile_offset_2).store(acc)")
        self.assertNotIn("_pipe_load", _pipelined(src))

    def test_a_sibling_that_writes_what_the_load_reads_keeps_it_in_place(
        self,
    ) -> None:
        # The prefetch computes the next tile's address before the
        # statement that rebinds a name of it runs.
        src = _tile_loop(before="in0 = other")
        self.assertNotIn("_pipe_load", _pipelined(src))

    def test_a_sibling_writing_an_alias_of_the_loads_base_keeps_it_in_place(
        self,
    ) -> None:
        # The pass runs before ast_rename: in0_1 becomes in0 there.
        src = _tile_loop(before="in0_1 = other")
        body = pipeline_inner_loads(ast.parse(src).body, rename_groups={"in0_1": "in0"})
        out = ast.unparse(ast.Module(body=body, type_ignores=[]))
        self.assertNotIn("_pipe_load", out)
        self.assertIn("_pipe_load", _pipelined(src))

    def test_a_sibling_writing_memory_or_the_base_by_tuple_keeps_it_in_place(
        self,
    ) -> None:
        # A subscript target writes a (register) tensor's element; a tuple or
        # annotated target binds each of its names.
        for before in ("acc_frag[0] = acc", "in0, other = pair", "in0: int = other"):
            self.assertNotIn("_pipe_load", _pipelined(_tile_loop(before=before)))
        self.assertIn("_pipe_load", _pipelined(_tile_loop(before="a, b = pair")))

    def test_a_sibling_call_with_effects_keeps_the_loads_in_place(self) -> None:
        # Only calls proven free of observable effects stand beside the lane
        # loop: an inline asm of declared purity, or an unknown helper, may
        # write what the next tile's prefetch reads.
        for before in (
            "t = _cute_inline_asm_elementwise('st.global.f32', acc, is_pure=False)",
            "t = some_helper(acc)",
        ):
            self.assertNotIn("_pipe_load", _pipelined(_tile_loop(before=before)))

    def test_a_second_loop_beside_the_lane_loop_keeps_the_loads_in_place(
        self,
    ) -> None:
        src = _tile_loop(after="for i in range(2):\n                acc = acc + i")
        self.assertNotIn("_pipe_load", _pipelined(src))


_ROW_SWEEP = """
for tile_offset_2 in range(0, 192, 32):
    for lane_2 in range(1):
        lane_base_2 = tile_offset_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
        _vec_0 = cute.arch.load(x.iterator + cutlass.Int32(row) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(lane_base_2) * cutlass.Int32(x.layout.stride[1]), ir.VectorType.get([8], cutlass.Uint16.mlir_type))
        _cache[0] = _vec_0[0]
        _vec_1 = cute.arch.load({second}.iterator + cutlass.Int32(row) * cutlass.Int32({second}.layout.stride[0]) + cutlass.Int32(lane_base_2) * cutlass.Int32({second}.layout.stride[1]), ir.VectorType.get([8], cutlass.Uint16.mlir_type))
        _vec_2 = cute.arch.load(w.iterator + cutlass.Int32(lane_base_2) * cutlass.Int32(w.layout.stride[0]), ir.VectorType.get([8], cutlass.Uint16.mlir_type))
        for vec_lane_2 in cutlass.range_constexpr(8):
            acc = acc + cutlass.Float32(cutlass.Uint16(_vec_0[vec_lane_2]).bitcast(cutlass.BFloat16)) + cutlass.Float32(cutlass.Uint16(_vec_1[vec_lane_2]).bitcast(cutlass.BFloat16)) * cutlass.Float32(cutlass.Uint16(_vec_2[vec_lane_2]).bitcast(cutlass.BFloat16))
        _cute_store_u16_vec(out.iterator + cutlass.Int32(row) * cutlass.Int32(out.layout.stride[0]) + cutlass.Int32(lane_base_2) * cutlass.Int32(out.layout.stride[1]), [])
"""


def _row_sweep(second: str = "res", **kwargs: object) -> str:
    body = pipeline_inner_loads(
        ast.parse(_ROW_SWEEP.format(second=second)).body, **kwargs
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


_DISJOINT = {
    frozenset(pair)
    for pair in (("res", "out"), ("x", "out"), ("w", "out"), ("res", "x"))
}


class TestPipelineRowPackets(TestCase):
    def test_the_residual_packet_rides_the_pipeline(self) -> None:
        # An add + LayerNorm's sweep reads the input and the residual a
        # packet each: both are issued a trip ahead, the residual from the
        # same shadow lane base; the weight, read alike by every row, is not.
        out = _row_sweep(
            tensor_names={"x", "res", "w", "out"}, disjoint_pairs=_DISJOINT
        )
        self.assertEqual(out.count("cute.arch.load(res.iterator"), 2, out)
        self.assertIn("_vec_1 = _pipe_load_", out)
        self.assertEqual(out.count("cute.arch.load(w.iterator"), 1, out)
        self.assertIn("_vec_2 = cute.arch.load(w.iterator", out)

    def test_a_predicated_packet_rides_where_nothing_writes_its_tensor(self) -> None:
        # The same sweep over a padded row under ``cute_guarded_lanes``: every packet
        # loads predicated.  The weight's address is the lane's alone also beside the
        # name of the helper, which is no row index.
        sweep = _ROW_SWEEP.format(second="res").replace(
            ", ir.VectorType", ", lane_base_2 < 190, ir.VectorType"
        )
        sweep = sweep.replace("cute.arch.load(", "_cute_load_v16b_if(")
        for only_loaded, rides in (({"x", "res", "w"}, 2), ({"x", "w"}, 1), (set(), 1)):
            body = pipeline_inner_loads(
                ast.parse(sweep).body,
                tensor_names={"x", "res", "w", "out"},
                disjoint_pairs=_DISJOINT,
                predicated=only_loaded,
            )
            out = ast.unparse(ast.Module(body=body, type_ignores=[]))
            assert out.count("_cute_load_v16b_if(res.iterator") == rides, out
            assert out.count("_cute_load_v16b_if(w.iterator") == 1, out
            assert out.count("_cute_load_v16b_if(x.iterator") == 1 + bool(only_loaded)

    def test_without_the_tensors_only_the_first_packet_rides(self) -> None:
        # ``cute_pipeline_row_packets`` off: the pass gets no tensor names.
        out = _row_sweep()
        self.assertEqual(out.count("cute.arch.load(x.iterator"), 2, out)
        self.assertEqual(out.count("cute.arch.load(res.iterator"), 1, out)

    def test_a_packet_the_sweep_may_overwrite_waits_for_its_trip(self) -> None:
        # The sweep stores ``out``: a packet of ``out`` itself, or of a tensor
        # not proven apart from it, is read in its trip.
        out = _row_sweep(
            "out", tensor_names={"x", "out", "w"}, disjoint_pairs=_DISJOINT
        )
        self.assertEqual(out.count("cute.arch.load(out.iterator"), 1, out)
        out = _row_sweep(
            tensor_names={"x", "res", "w", "out"},
            disjoint_pairs=_DISJOINT - {frozenset(("res", "out"))},
        )
        self.assertEqual(out.count("cute.arch.load(res.iterator"), 1, out)


# What a trip runs behind its packet, and whether the next trip's packet may load
# ahead of it.
_BETWEEN = {
    "nothing": ("pass", True),
    "a name of the mask": ("keep = operator.not_(keep)", False),
    "a name that becomes one of the mask": ("keep_1 = operator.not_(keep)", False),
    "a name of the row": ("row = row + 1", False),
    "another name": ("total = total + 1", True),
    "an element of a list": ("rows[0] = row", True),
    "an element of the list that holds the row": ("alias[0] = row", False),
    # The loop itself, which has no offset ahead of its first trip.
    "the tile's offset in the mask": ("pass", False),
}


@pytest.mark.parametrize("between", _BETWEEN)
def test_a_packet_waits_for_what_its_mask_and_its_row_read(between: str) -> None:
    # Loaded under this trip's mask, the next trip's packet holds zeros for elements
    # that are live there.
    statement, ahead = _BETWEEN[between]
    row = "rows[0]" if "holds" in between else "row"
    mask = "tile_offset_2 < 192" if "offset" in between else "keep"
    sweep = f"""
for tile_offset_2 in range(0, 192, 32):
    for lane_2 in range(1):
        lane_base_2 = tile_offset_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
        _vec_0 = _cute_load_v16b_if(x.iterator + cutlass.Int32({row}) * 256 + cutlass.Int32(lane_base_2), {mask} and lane_base_2 < 192, ir.VectorType.get([8], cutlass.Uint16.mlir_type))
        for vec_lane_2 in cutlass.range_constexpr(8):
            acc = acc + cutlass.Float32(_vec_0[vec_lane_2])
        {statement}
"""
    body = pipeline_inner_loads(
        ast.parse(sweep).body, rename_groups={"keep_1": "keep"}, predicated={"x"}
    )
    out = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert ("_pipe_load_0 = " in out) is ahead, out


@pytest.mark.parametrize(
    ("mask", "bounded"),
    [
        ("lane_base_2 < 192", True),
        ("lane_base_2 + 7 < 192", True),
        ("operator.lt(lane_base_2, 128)", True),
        ("operator.lt(lane_base_2, 256)", False),
        ("operator.ge(lane_base_2, 128)", False),
        ("keep", False),
    ],
)
def test_a_packet_past_the_loop_loads_only_where_its_mask_ends(
    mask: str, bounded: bool
) -> None:
    # The last trip loads for none after it: past the loop, where the mask says so, or
    # its own columns again.
    sweep = f"""
for tile_offset_2 in range(0, 192, 32):
    for lane_2 in range(1):
        lane_base_2 = tile_offset_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
        _vec_0 = _cute_load_v16b_if(x.iterator + cutlass.Int32(lane_base_2), keep and {mask}, ir.VectorType.get([8], cutlass.Uint16.mlir_type))
        acc = acc + cutlass.Float32(_vec_0[0])
"""
    body = pipeline_inner_loads(ast.parse(sweep).body, predicated={"x"})
    out = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert "_pipe_load_0 = " in out
    assert ("else lane_base_2" not in out) is bounded, out


def _mask_that_flips(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    rows, cols = hl.register_block_size(4), hl.register_block_size(256)
    for ty in hl.tile(4, block_size=rows):
        total = hl.zeros([ty])
        keep = idx[ty] > 1
        for tx in hl.tile(256, block_size=cols):
            total = total + hl.load(x, [ty, tx], extra_mask=keep[:, None]).sum(1)
            keep = ~keep
        out[ty] = total


def _row_that_moves(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    rows, cols = hl.register_block_size(4), hl.register_block_size(256)
    for ty in hl.tile(4, block_size=rows):
        total = hl.zeros([ty])
        row = idx[ty]
        for tx in hl.tile(256, block_size=cols):
            total = total + x[row[:, None], tx.index[None, :]].sum(1)
            row = row + 1
        out[ty] = total


def _rows_by_an_index(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    # The bound of a row's packets reads the offset of the tile, which was no name
    # yet where the first packet loaded: a NameError.
    rows, cols = hl.register_block_size(4), hl.register_block_size(256)
    for ty in hl.tile(4, block_size=rows):
        total = hl.zeros([ty])
        for tx in hl.tile(256, block_size=cols):
            total = total + x[ty.index[:, None], tx.index[None, :]].sum(1)
        out[ty] = total


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("case", ["mask", "row", "rows by an index"])
def test_cuda_a_trip_loads_under_its_own_mask_and_row(case: str, guarded: bool) -> None:
    # Four rows in tiles of 64 columns, against the same trips in PyTorch.
    x = (torch.arange(8 * 256) * 7 % 13).view(8, 256).to(torch.float32)
    idx = torch.tensor([3, 1, 0, 2], dtype=torch.int32)
    ty, want = torch.arange(4), torch.zeros(4)
    for trip, cols in enumerate(torch.arange(256).split(64)):
        if case == "mask":
            v = x[ty[:, None], cols] * ((idx > 1) ^ (trip % 2 == 1))[:, None]
        else:
            v = x[idx[:, None] + trip if case == "row" else ty[:, None], cols]
        want += v.sum(1)
    kernel = {
        "mask": _mask_that_flips,
        "row": _row_that_moves,
        "rows by an index": _rows_by_an_index,
    }[case]
    args = (x.to(DEVICE), idx.to(DEVICE), torch.zeros(4, device=DEVICE))
    bound = helion.kernel(kernel, backend="cute", static_shapes=True).bind(args)
    config = helion.Config(
        block_sizes=[1, 64],
        num_threads=[1, 16],
        cute_vector_widths=[1, 4],
        cute_guarded_lanes=guarded,
    )
    bound.compile_config(config)(*args)
    assert torch.equal(args[2].cpu(), want)


def _add_norm(x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile, :].to(torch.float32) + res[tile, :].to(torch.float32)
        d = v - torch.mean(v, -1, keepdim=True)
        out[tile, :] = (d * torch.rsqrt(torch.mean(d * d, -1, keepdim=True) + 1e-5)).to(
            out.dtype
        )
    return out


def _norm(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile, :].to(torch.float32)
        d = v - torch.mean(v, -1, keepdim=True)
        out[tile, :] = (d * torch.rsqrt(torch.mean(d * d, -1, keepdim=True) + 1e-5)).to(
            out.dtype
        )
    return out


def _affine_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile, :].to(torch.float32)
        d = v - torch.mean(v, -1, keepdim=True)
        y = d * torch.rsqrt(torch.mean(d * d, -1, keepdim=True) + 1e-5)
        out[tile, :] = (y * w[:].to(torch.float32) + b[:].to(torch.float32)).to(
            out.dtype
        )
    return out


# A looped sweep of the kernels above at 64 x 192 bf16: 16 rows of 4 lanes a
# CTA, 8-wide packets, 32 elements a trip.
_LOOPED = {
    "block_sizes": [16],
    "num_threads": [16, 4],
    "reduction_loops": [32],
    "cute_vector_widths": [8, 1],
}
_KEY = "cute_pipeline_row_packets"


def _bind(fn: object, *args: torch.Tensor) -> helion.runtime.kernel.BoundKernel:
    with cpu_target():
        return cpu_bind(
            helion.kernel(fn, backend="cute", static_shapes=True),
            args,
            capability=(10, 3),
        )


class TestPipelineRowPacketSites(TestCase):
    def test_a_looped_sweep_of_two_tensors_offers_the_knob(self) -> None:
        rows = torch.empty(64, 192, dtype=torch.bfloat16)
        two = _bind(_add_norm, rows, rows.clone())
        one = _bind(_norm, rows)
        self.assertTrue(two.config_spec.cute_pipeline_row_packet_sites)
        self.assertEqual(
            two.config_spec._flat_fields()[_KEY].choices, (False, True, 64, 72, 80)
        )
        self.assertFalse(one.config_spec.cute_pipeline_row_packet_sites)
        self.assertNotIn(_KEY, one.config_spec._flat_fields())
        # A weight and bias read by r alone are every row's packets, which
        # the pass leaves in place: one row tensor still offers nothing.
        params = torch.empty(192, dtype=torch.bfloat16)
        affine = _bind(_affine_norm, rows, params, params.clone())
        self.assertFalse(affine.config_spec.cute_pipeline_row_packet_sites)

    def test_the_knob_pipelines_the_residual_and_caps_registers(self) -> None:
        rows = torch.empty(64, 192, dtype=torch.bfloat16)
        two = _bind(_add_norm, rows, rows.clone())
        code = {
            knob: two.to_code(
                helion.Config(**_LOOPED, **({} if knob is None else {_KEY: knob}))
            )
            for knob in (None, True, 72)
        }
        # Both looped sweeps read the residual in their trips; with the knob
        # each also issues it ahead of its first trip and a trip ahead.
        self.assertEqual(code[None].count("cute.arch.load(res.iterator"), 2)
        self.assertEqual(code[True].count("cute.arch.load(res.iterator"), 4)
        self.assertEqual(code[72].count("cute.arch.load(res.iterator"), 4)
        self.assertNotIn("maxrregcount", code[None] + code[True])
        self.assertIn(
            "cute_compile_options=\"--ptxas-options='--override-directive-values "
            "--maxrregcount=72'\"",
            code[72],
        )

    def test_without_a_packet_ahead_every_value_renders_the_knob_off_code(
        self,
    ) -> None:
        # The register cap comes only with a packet issued ahead, so the
        # search drops the knob's other values as source aliases where none
        # is: rows without a looped sweep, and a residual read element by
        # element (every other element of a wider tensor).
        rows = torch.empty(64, 192, dtype=torch.bfloat16)
        two = _bind(_add_norm, rows, rows.clone())
        persistent = {**_LOOPED, "reduction_loops": [None]}
        strided = _bind(_add_norm, rows, torch.empty(64, 384, dtype=rows.dtype)[:, ::2])
        for bound, config in ((two, persistent), (strided, _LOOPED)):
            off = bound.to_code(helion.Config(**config))
            for knob in (True, 64, 72, 80):
                self.assertEqual(
                    bound.to_code(helion.Config(**config, **{_KEY: knob})), off
                )

    def test_the_knob_needs_a_sweep_of_other_packets(self) -> None:
        rows = torch.empty(64, 192, dtype=torch.bfloat16)
        one = _bind(_norm, rows).config_spec
        for knob in (True, 72):
            with self.assertRaises(helion.exc.InvalidConfig):
                one.normalized_config({**_LOOPED, _KEY: knob})
            config = {**_LOOPED, _KEY: knob}
            one.normalize(config, _fix_invalid=True)
            self.assertNotIn(_KEY, config)
        self.assertNotIn(_KEY, one.normalized_config({**_LOOPED, _KEY: False}).config)
        two = _bind(_add_norm, rows, rows.clone()).config_spec
        # Any register count a thread can hold, not only the searched ones.
        self.assertEqual(two.normalized_config({**_LOOPED, _KEY: 96}).config[_KEY], 96)
        # Not 1, which equals True and hashes as it.
        for knob in (0, 1, 256, "on"):
            with self.assertRaises(helion.exc.InvalidConfig):
                two.normalized_config({**_LOOPED, _KEY: knob})
        self.assertNotIn(_KEY, two.normalized_config(_LOOPED).config)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("rows", "width", "dtype", "strided"),
    [
        (64, 192, torch.bfloat16, False),
        # 37 rows do not divide the 16-row tiles, nor 200 the 32-element
        # trips (a masked last trip).
        (37, 200, torch.float32, False),
        # A residual of every other element has no packets: the knob
        # declines it.
        (37, 192, torch.float16, True),
    ],
)
def test_cuda_pipelined_row_packets_keep_the_bits(
    rows: int, width: int, dtype: torch.dtype, strided: bool
) -> None:
    torch.manual_seed(0)
    x = torch.randn(rows, width, dtype=dtype, device=DEVICE)
    res = torch.randn(rows, 2 * width if strided else width, dtype=dtype, device=DEVICE)
    res = res[:, ::2] if strided else res
    kernel = helion.kernel(_add_norm, backend="cute", static_shapes=True)
    bound = kernel.bind((x, res))
    outs = {
        knob: bound.compile_config(
            helion.Config(**_LOOPED, **({} if knob is None else {_KEY: knob}))
        )(x, res)
        for knob in (None, True, 72)
    }
    v = x.float() + res.float()
    d = v - v.mean(-1, keepdim=True)
    expected = (d * torch.rsqrt((d * d).mean(-1, keepdim=True) + 1e-5)).to(dtype)
    torch.testing.assert_close(outs[None], expected, atol=2e-2, rtol=1e-2)
    # The packets move a trip earlier and the cap only bounds registers:
    # every value is the same bits.
    assert torch.equal(outs[True], outs[None])
    assert torch.equal(outs[72], outs[None])
