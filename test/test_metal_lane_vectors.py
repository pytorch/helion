"""A lane loop's consecutive loads and stores, four lanes per vector access
(``metal/lane_vectors.py``), rendered on CPU without a Metal device."""

from __future__ import annotations

import re
import unittest

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.metal.lane_fold import BF16_CAST
from helion._compiler.metal.lane_fold import BF16_TRUNC
from helion._compiler.metal.lane_fold import MASKED_LOAD
from helion._compiler.metal.lane_vectors import VECTOR_ALIGNED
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
        assert helpers | VECTOR_LOADS | {VECTOR_STORE} <= reserved
        # Metal's type names and the other words the MSL spells unqualified.
        assert {"uint", "uint3", "float2", "bfloat4", "half"} <= reserved
        assert {"device", "new", "vec", "int32_t", "tensor", "metal"} <= reserved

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

    def test_bfloat_keeps_its_lanes(self) -> None:
        x, w = torch.randn(8, 1000).bfloat16(), torch.randn(1000).bfloat16()
        msl = render_msl(lane_scale_rows, (x, w), LANES_4)
        self.assertNotIn("_helion_vload4", msl)


if __name__ == "__main__":
    unittest.main()
