"""A lane loop's consecutive loads and stores, four lanes per vector access
(``metal/lane_vectors.py``), rendered on CPU without a Metal device."""

from __future__ import annotations

import re
import unittest
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.metal.lane_fold import BF16_CAST
from helion._compiler.metal.lane_fold import BF16_TRUNC
from helion._compiler.metal.lane_fold import MASKED_LOAD
from helion._compiler.metal.lane_vectors import VECTOR_ALIGNED
from helion._compiler.metal.lane_vectors import VECTOR_BF16_BITS
from helion._compiler.metal.lane_vectors import VECTOR_LOADS
from helion._compiler.metal.lane_vectors import VECTOR_STORE
from helion._compiler.metal.mpp_matmul import ROUND
from helion._testing import skipUnlessBackends
from helion._testing.metal import lane_add_int_rows
from helion._testing.metal import lane_copy
from helion._testing.metal import lane_copy_of_a_helper_name
from helion._testing.metal import lane_rms_norm
from helion._testing.metal import lane_scale_rows
from helion._testing.metal import lane_scale_rows_into
from helion._testing.metal import render_msl
import helion.language as hl
from helion.runtime import capture_metal_launches

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: Four lanes on each of 256 threads.
LANES_4 = helion.Config(block_sizes=[1, 1024], num_threads=[0, 256], num_warps=8)


@helion.kernel(backend="metal", static_shapes=True)
def scale_rows_in_place(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    r, h = x.size()
    for tile_r, tile_c in hl.tile([r, h]):
        x[tile_r, tile_c] = x[tile_r, tile_c] * w[tile_c][None, :]
    return x


@helion.kernel(backend="metal", static_shapes=True)
def double_rows(x: torch.Tensor) -> torch.Tensor:
    """A row's ``:`` slice over its threads: the lanes of a thread are a
    thread count apart."""
    r, _ = x.size()
    out = torch.empty_like(x)
    for tile_r in hl.tile(r):
        out[tile_r, :] = x[tile_r, :] * 2
    return out


@helion.kernel(backend="metal", static_shapes=True)
def scale_rows_then_mark(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """lane_scale_rows, each row then marking its first element of x: x is no
    longer only loaded."""
    r, h = x.size()
    out = torch.empty_like(x)
    for tile_r in hl.tile(r):
        for tile_c in hl.tile(h):
            out[tile_r, tile_c] = x[tile_r, tile_c] * w[tile_c][None, :]
        x[tile_r, 0] = 0
    return out


@helion.kernel(backend="metal", static_shapes=True)
def add_every_other(x: torch.Tensor) -> torch.Tensor:
    """A row of x plus x read at twice the column: one load of x at unit
    stride, one stepping two elements per lane."""
    r, h = x.size()
    out = torch.empty([r, h // 2], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([r, h // 2]):
        out[tile_r, tile_c] = x[tile_r, tile_c] + x[tile_r, tile_c.index * 2]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def row_sums_into(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Each row of x summed into out: x loads in an accumulating lane loop,
    out stores after it."""
    r, h = x.size()
    for tile_r in hl.tile(r):
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(h):
            acc = acc + x[tile_r, tile_c].float().sum(-1)
        out[tile_r] = acc.to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def pair_sums_into(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Each row of x, read at the column and at twice it, summed into out:
    one load to vectorize and one stepping two elements per lane, both in
    one accumulating lane loop."""
    r, h = x.size()
    for tile_r in hl.tile(r):
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(h // 2):
            pair = x[tile_r, tile_c].float() + x[tile_r, tile_c.index * 2].float()
            acc = acc + pair.sum(-1)
        out[tile_r] = acc.to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def strided_copy_and_sum(
    x: torch.Tensor, scratch: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """x read at twice the column, stored to scratch at the column and summed
    into out: a store run and a scalar load in one accumulating lane loop."""
    r, h = scratch.size()
    for tile_r in hl.tile(r):
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(h):
            v = x[tile_r, tile_c.index * 2]
            scratch[tile_r, tile_c] = v
            acc = acc + v.float().sum(-1)
        out[tile_r] = acc.to(out.dtype)
    return out


def _overlapping_rows() -> tuple[torch.Tensor, ...]:
    """x, w, an output apart from x, and one on a distinct storage over x's
    bytes, a row into them."""
    memory = bytearray(9 * 1000 * 2)
    x = torch.frombuffer(memory, dtype=torch.float16, count=8 * 1000).view(8, 1000)
    alias = torch.frombuffer(
        memory, dtype=torch.float16, count=8 * 1000, offset=1000 * 2
    ).view(8, 1000)
    assert alias.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    return x, torch.randn(1000).half(), torch.empty(8, 1000).half(), alias


def _calls(msl: str, name: str) -> int:
    """The calls of preamble helper ``name`` in the kernel's body."""
    return len(re.findall(rf"\b{name}\(", msl[msl.index("kernel void") :]))


class TestLaneVectors(unittest.TestCase):
    def test_run_temporaries_keep_off_buffer_names(self) -> None:
        x = torch.empty(7, dtype=torch.float32)
        msl = render_msl(
            lane_copy, (x,), helion.Config(block_sizes=[8], num_threads=[2])
        )
        body = msl[msl.index("kernel void") :]
        self.assertIn("device float* load_run [[buffer(0)]]", body)
        self.assertNotRegex(body, r"\bfloat load_run\[")
        self.assertRegex(body, r"_helion_vload4_selected\(\w+, load_run,")

    def test_mlx_constant_input_reads_vectors_in_constant_memory(self) -> None:
        # MLX binds an input of fewer than eight elements in constant memory.
        config = helion.Config(block_sizes=[8], num_threads=[2])
        (launch,) = capture_metal_launches(
            lane_copy, (torch.empty(7, dtype=torch.float32),), config
        )
        self.assertEqual(_calls(launch.source, "_helion_vload4_selected"), 1)
        header = launch.to_mlx(init_value=None).header
        self.assertIn("_helion_vread4(constant E* p)", header)
        self.assertIn("*(constant vec<T, 4>*)p", header)
        # Both vector loads read through the overloads, not a device cast.
        self.assertEqual(header.count("_helion_vread4<T>(base + o)"), 2)
        self.assertNotIn("(device const vec<T, 4>*)(base + o)", header)

    def test_helpers_a_kernel_body_calls_are_reserved(self) -> None:
        with CompileEnvironment(torch.device("cpu"), helion.Settings(backend="metal")):
            reserved = CompileEnvironment.current().backend.reserved_device_names()
        helpers = {BF16_CAST, BF16_TRUNC, MASKED_LOAD, ROUND, VECTOR_ALIGNED}
        helpers |= {VECTOR_BF16_BITS}
        assert helpers | VECTOR_LOADS | {VECTOR_STORE} <= reserved
        # Metal's type names and the other words the MSL spells unqualified.
        assert {"uint", "uint3", "float2", "bfloat4", "half"} <= reserved
        assert {"device", "new", "vec", "as_type", "int32_t", "tensor", "metal"} <= (
            reserved
        )

    def test_an_input_named_like_a_helper_is_renamed(self) -> None:
        x = torch.empty(7, dtype=torch.float32)
        msl = render_msl(
            lane_copy_of_a_helper_name,
            (x,),
            helion.Config(block_sizes=[8], num_threads=[2]),
        )
        body = msl[msl.index("kernel void") :]
        self.assertNotIn("_helion_vload4_selected [[buffer(0)]]", body)
        self.assertEqual(_calls(body, "_helion_vload4_selected"), 1)

    def test_rows(self) -> None:
        """Both loads and the store move four lanes at a time: the lane
        loop becomes one run of its four lanes."""
        x, w = torch.randn(8, 1000).half(), torch.randn(1000).half()
        msl = render_msl(lane_scale_rows, (x, w), LANES_4)
        self.assertEqual(_calls(msl, "_helion_vload4_selected"), 2)
        self.assertEqual(_calls(msl, "_helion_vstore4"), 1)
        self.assertIn("lane_1_run < 4; lane_1_run += 4", msl)
        self.assertIn("lane_1 < (lane_1_run + 4)", msl)

    def test_stored_buffer_loads_under_its_masks(self) -> None:
        """x is stored too, so a run that can't move together loads each lane
        under its mask, not at element 0; w, only loaded, still selects."""
        x, w = torch.randn(8, 1000).half(), torch.randn(1000).half()
        msl = render_msl(scale_rows_then_mark, (x, w), LANES_4)
        self.assertRegex(msl, r"\b_helion_vload4\(load_run, x,")
        self.assertRegex(msl, r"\b_helion_vload4_selected\(load_1_run, w,")

    def test_unmasked_runs_keep_their_lanes(self) -> None:
        """Metal moves an unmasked run's consecutive elements itself."""
        x, w = torch.randn(8, 1024).half(), torch.randn(1024).half()
        msl = render_msl(lane_scale_rows, (x, w), LANES_4)
        self.assertNotIn("_helion_vload4", msl[msl.index("kernel void") :])

    def test_float_rows(self) -> None:
        x, w = torch.randn(8, 1000), torch.randn(1000)
        config = helion.Config(block_sizes=[1, 2048], num_threads=[0, 256], num_warps=8)
        msl = render_msl(lane_scale_rows, (x, w), config)
        self.assertEqual(_calls(msl, "_helion_vload4_selected"), 2)
        self.assertEqual(_calls(msl, "_helion_vstore4"), 1)
        self.assertIn("lane_1_run < 8; lane_1_run += 4", msl)

    def test_integer_stores(self) -> None:
        """The run's values converted to an integer buffer's type, stored four
        at a time."""
        x, w = torch.randn(8, 1000).half(), torch.randn(1000).half()
        for dtype, msl_type in ((torch.int32, "int"), (torch.int8, "char")):
            with self.subTest(dtype=dtype):
                out = torch.empty(8, 1000, dtype=dtype)
                msl = render_msl(lane_scale_rows_into, (x, w, out), LANES_4)
                self.assertEqual(_calls(msl, "_helion_vload4_selected"), 2)
                self.assertEqual(_calls(msl, "_helion_vstore4"), 1)
                self.assertRegex(msl, rf"\b{msl_type} lane_1_run_v\d+\[4\]")

    def test_integer_loads(self) -> None:
        """An int32 buffer's masked loads keep the element's type under an
        integer fill, so they move four lanes at a time too."""
        x = torch.randint(-9, 9, (8, 1000), dtype=torch.int32)
        w = torch.randint(-9, 9, (1000,), dtype=torch.int32)
        msl = render_msl(lane_add_int_rows, (x, w), LANES_4)
        self.assertEqual(_calls(msl, "_helion_vload4_selected"), 2)
        self.assertEqual(_calls(msl, "_helion_vstore4"), 1)
        self.assertRegex(msl, r"\bint load_run\[4\]")

    def test_norm_stash(self) -> None:
        """The reduction pass's loads and the store pass's, which reads x
        back from the stash and loads w."""
        x, w = torch.randn(4, 6656).half(), torch.randn(6656).half()
        config = helion.Config(
            block_sizes=[1, 8192], num_threads=[0, 512], num_warps=16
        )
        msl = render_msl(lane_rms_norm, (x, w), config)
        self.assertEqual(_calls(msl, "_helion_vload4_selected"), 2)
        self.assertEqual(_calls(msl, "_helion_vstore4"), 1)

    def test_in_place_keeps_its_lanes(self) -> None:
        """x is stored where it is loaded: a run would load later lanes
        before earlier ones store."""
        x, w = torch.randn(8, 1000).half(), torch.randn(1000).half()
        msl = render_msl(scale_rows_in_place, (x, w), LANES_4)
        self.assertNotIn("_helion_vload4", msl)
        self.assertNotIn("_helion_vstore4", msl)

    def test_strided_lanes_keep_their_lanes(self) -> None:
        """A thread's lanes step by its threads, not by one element: no run
        of them is ever consecutive."""
        msl = render_msl(
            double_rows, (torch.randn(37, 128).half(),), helion.Config(block_sizes=[16])
        )
        self.assertRegex(msl, r"for \(int slice_lane_\d+ = 0;")
        self.assertNotIn("_helion_vload4", msl)
        self.assertNotIn("_helion_vstore4", msl)

    def test_bfloat_moves_as_its_bits(self) -> None:
        """A bfloat run moves its elements' bits: ``ushort`` arrays, each
        buffer through ``_helion_bf16_bits``, each element ``as_type``."""
        x, w = torch.randn(8, 1000).bfloat16(), torch.randn(1000).bfloat16()
        msl = render_msl(lane_scale_rows, (x, w), LANES_4)
        body = msl[msl.index("kernel void") :]
        self.assertEqual(_calls(body, "_helion_vload4_selected"), 2)
        self.assertEqual(_calls(body, "_helion_vstore4"), 1)
        self.assertRegex(body, r"_helion_vload4_selected\(\w+, _helion_bf16_bits\(x\),")
        self.assertRegex(body, r"_helion_vstore4\(_helion_bf16_bits\(out\),")
        self.assertRegex(body, r"\bushort \w+\[4\];")
        self.assertRegex(body, r"as_type<bfloat>\(\w+\[")
        self.assertNotRegex(body, r"\bbfloat \w+\[4\];")

    def test_a_bfloat_buffer_read_as_bits_stays_read_only(self) -> None:
        """x's unit-stride load moves as bits through ``_helion_bf16_bits``,
        and x still counts as only loaded: its stride-two load keeps the
        safe-index masked load."""
        x = torch.randn(8, 2000).bfloat16()
        body = render_msl(add_every_other, (x,), LANES_4)
        body = body[body.index("kernel void") :]
        self.assertRegex(body, r"_helion_vload4_selected\(\w+, _helion_bf16_bits\(x\),")
        self.assertIn(f"{MASKED_LOAD}(", body)

    def test_a_load_overlapping_a_stored_buffer_keeps_its_masks(self) -> None:
        """A run that can't move together reads a read-only buffer's lanes at
        element 0; one that another argument's distinct storage covers, and
        the kernel writes there, loads each lane under its mask instead."""
        memory = bytearray(8 * 1000 * 2)
        x = torch.frombuffer(memory, dtype=torch.bfloat16, count=8 * 1000)
        x = x.view(8, 1000)
        alias = torch.frombuffer(memory, dtype=torch.bfloat16, count=8, offset=2)
        config = helion.Config(block_sizes=[1, 1024], num_threads=[0, 256])
        apart = render_msl(row_sums_into, (x, torch.empty(8).bfloat16()), config)
        self.assertRegex(
            apart, r"_helion_vload4_selected\(\w+, _helion_bf16_bits\(x\),"
        )
        over = render_msl(row_sums_into, (x, alias), config)
        self.assertNotIn("_helion_vload4_selected(", over[over.index("kernel void") :])
        self.assertRegex(over, r"_helion_vload4\(\w+, _helion_bf16_bits\(x\),")

    def test_a_scalar_load_beside_a_run_keeps_its_mask(self) -> None:
        """A run leaves its accumulating step unbranched; the scalar load
        beside it reads x at a safe index only while x is apart from the
        stored buffer."""
        memory = bytearray(8 * 2000 * 2)
        x = torch.frombuffer(memory, dtype=torch.bfloat16, count=8 * 2000)
        x = x.view(8, 2000)
        alias = torch.frombuffer(memory, dtype=torch.bfloat16, count=8, offset=2)
        config = helion.Config(block_sizes=[1, 1024], num_threads=[0, 256])
        apart = render_msl(pair_sums_into, (x, torch.empty(8).bfloat16()), config)
        apart = apart[apart.index("kernel void") :]
        self.assertIn("_helion_bf16_bits(x)", apart)
        self.assertIn(f"{MASKED_LOAD}(", apart)
        over = render_msl(pair_sums_into, (x, alias), config)
        over = over[over.index("kernel void") :]
        self.assertIn("_helion_bf16_bits(x)", over)
        self.assertNotIn(f"{MASKED_LOAD}(", over)

    def test_a_scalar_load_beside_a_store_run_keeps_its_mask(self) -> None:
        """A store run alone leaves its accumulating step unbranched too: the
        scalar load beside it reads x at a safe index only while x is apart
        from the stored buffers."""
        memory = bytearray(8 * 2000 * 2)
        x = torch.frombuffer(memory, dtype=torch.bfloat16, count=8 * 2000)
        x = x.view(8, 2000)
        alias = torch.frombuffer(memory, dtype=torch.bfloat16, count=8, offset=2)
        scratch = torch.empty(8, 1000).bfloat16()
        config = helion.Config(block_sizes=[1, 1024], num_threads=[0, 256])
        for out, selected in ((torch.empty(8).bfloat16(), True), (alias, False)):
            body = render_msl(strided_copy_and_sum, (x, scratch, out), config)
            body = body[body.index("kernel void") :]
            self.assertIn("_helion_vstore4(_helion_bf16_bits(scratch)", body)
            self.assertEqual(f"{MASKED_LOAD}(" in body, selected)

    def test_a_store_overlapping_an_input_keeps_its_lanes(self) -> None:
        """A run loads before it stores: a stored buffer whose bytes another
        argument's distinct storage covers keeps its lanes."""
        x, w, disjoint, alias = _overlapping_rows()
        args = (x, w, disjoint)
        self.assertIn(
            "_helion_vstore4", render_msl(lane_scale_rows_into, args, LANES_4)
        )
        args = (x, w, alias)
        body = render_msl(lane_scale_rows_into, args, LANES_4)
        body = body[body.index("kernel void") :]
        self.assertNotIn("_helion_vstore4", body)
        # Nor does a masked-off lane of x, whose bytes the store may write,
        # load it at a safe index; w still does.
        self.assertNotIn(f"{MASKED_LOAD}(x[", body)
        self.assertIn(f"{MASKED_LOAD}(w[", body)

    def test_a_warm_plan_is_not_reused_for_an_overlapping_store(self) -> None:
        x, w, disjoint, alias = _overlapping_rows()
        compiled = lane_scale_rows_into.bind((x, w, disjoint)).compile_config(LANES_4)
        compiler = Mock()
        with patch.object(torch.mps, "compile_shader", compiler, create=True):
            compiled(x, w, disjoint)
            compiled(x, w, alias)
        sources = [call.args[0] for call in compiler.call_args_list]
        self.assertEqual(len(sources), 2)
        self.assertIn("_helion_vstore4", sources[0])
        self.assertNotIn("_helion_vstore4", sources[1])


if __name__ == "__main__":
    unittest.main()
