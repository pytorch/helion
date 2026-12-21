"""A masked lane loop's consecutive loads and stores, four lanes per vector
access (``metal/lane_vectors.py``), on the GPU: rows of whole runs and a
ragged last run, rows one element off a vector (each such run falling back
to its lanes), halves, bfloats (moved as their bits), floats and integer
outputs, and an RMSNorm's lane stash; and a thread's straight-line runs of
``hl.static_range`` steps, in the vector version and, one element off a
vector, the step-by-step one.  Each is bitwise equal to torch where the math
is exact."""

from __future__ import annotations

import math
import sys
import unittest

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

import helion
from helion._compiler.metal.mpp_support import mpp_available
from helion._testing import skipUnlessBackends
from helion._testing.metal import MPS_PROVES_BUFFERS_APART
from helion._testing.metal import RUN_QUANT_CONFIG
from helion._testing.metal import kernel_body
from helion._testing.metal import lane_add_int_rows
from helion._testing.metal import lane_copy
from helion._testing.metal import lane_copy_of_a_helper_name
from helion._testing.metal import lane_rms_norm
from helion._testing.metal import lane_scale_rows
from helion._testing.metal import lane_scale_rows_dynamic
from helion._testing.metal import lane_scale_rows_into
from helion._testing.metal import mpp_only
from helion._testing.metal import run_kept_quads
from helion._testing.metal import run_quant_groups
from helion._testing.metal import run_triple_groups
from helion._testing.metal import run_triple_groups_dynamic
from helion._testing.metal import run_with_msl
import helion.language as hl
from helion.runtime import capture_metal_launches

DEVICE = "mps"

#: Torch's MPS ownership check (absent on 2.9 to 2.11) proves two buffers
#: apart, which a run that stores needs (``lane_vectors``); without it such
#: loops keep their lanes, so only the numerical checks below apply.
_RUNS_STORE = getattr(torch._C, "_mps_host_alias_storage", None) is not None

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires an Apple GPU",
)

#: Four lanes on each of 256 threads.
LANES_4 = helion.Config(block_sizes=[1, 1024], num_threads=[0, 256], num_warps=8)


def _view(rows: int, cols: int, offset: int, dtype: torch.dtype) -> torch.Tensor:
    """A [rows, cols] view starting ``offset`` elements into each row of its
    storage, whose rows are a multiple of four elements apart: one element
    in, no row's runs are aligned to a vector; at 0, every row's are."""
    stride = -(-(cols + offset) // 4) * 4
    if dtype.is_floating_point:
        base = torch.randn(rows, stride, device=DEVICE, dtype=dtype)
    else:
        base = torch.zeros(rows, stride, device=DEVICE, dtype=dtype)
    return base[:, offset : offset + cols]


def _offset_view(
    shape: tuple[int, ...], offset: int, dtype: torch.dtype
) -> torch.Tensor:
    """A contiguous tensor of ``shape`` starting ``offset`` elements into its
    storage: one element in, none of its vectors is aligned."""
    base = torch.randn(math.prod(shape) + offset, device=DEVICE).to(dtype)
    return base[offset:].view(shape)


@helion.kernel(backend="metal", static_shapes=True)
def _add_one_to_uint(uint: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(uint)
    for tile in hl.tile(uint.size(0)):
        out[tile] = uint[tile] + 1
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _add_one_to_uint3(uint3: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(uint3)
    for tile in hl.tile(uint3.size(0)):
        out[tile] = uint3[tile] + 1
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _copy_groups(x4: torch.Tensor) -> torch.Tensor:
    """x4 copied, each thread one run of the consecutive elements of each of
    its groups, masked where the tile of groups overhangs them."""
    m, ng, lanes, per = x4.shape
    out = torch.empty_like(x4)
    for tm, tg in hl.tile([m, ng], block_size=[1, None]):
        for v in hl.static_range(per):
            out[tm, tg, :, v] = x4[tm, tg, :, v]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _copy_kept_quads(x4: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """x4 where ``keep`` is nonzero, zero elsewhere: each thread's four
    consecutive elements loaded and stored under masks of their own, a
    straight-line run of each (``lane_vectors.vector_straight_runs``)."""
    m, ng, lanes, _ = x4.shape
    out = torch.zeros_like(x4)
    for tm, tg in hl.tile([m, ng], block_size=[1, None]):
        k0 = keep[tm, tg, :, 0] != 0
        k1 = keep[tm, tg, :, 1] != 0
        k2 = keep[tm, tg, :, 2] != 0
        k3 = keep[tm, tg, :, 3] != 0
        a0 = hl.load(x4, [tm, tg, slice(None), 0], extra_mask=k0)
        a1 = hl.load(x4, [tm, tg, slice(None), 1], extra_mask=k1)
        a2 = hl.load(x4, [tm, tg, slice(None), 2], extra_mask=k2)
        a3 = hl.load(x4, [tm, tg, slice(None), 3], extra_mask=k3)
        hl.store(out, [tm, tg, slice(None), 0], a0, extra_mask=k0)
        hl.store(out, [tm, tg, slice(None), 1], a1, extra_mask=k1)
        hl.store(out, [tm, tg, slice(None), 2], a2, extra_mask=k2)
        hl.store(out, [tm, tg, slice(None), 3], a3, extra_mask=k3)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _matmul_of_tensor(tensor: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = tensor.shape
    _, n = y.shape
    out = torch.empty([m, n], dtype=torch.float32, device=tensor.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, tensor[tm, tk], y[tk, tn])
        out[tm, tn] = acc
    return out


@_requires_mps
class TestLaneVectorsMPS(unittest.TestCase):
    def test_an_input_named_like_a_metal_type_runs(self) -> None:
        # Metal declares the kernel's sizes and thread positions with these
        # types, so a parameter of either name failed to compile.
        x = torch.arange(37, dtype=torch.float32, device=DEVICE)
        config = helion.Config(block_sizes=[16])
        for kernel in (_add_one_to_uint, _add_one_to_uint3):
            with self.subTest(kernel=kernel.name):
                out = kernel.bind((x,)).compile_config(config)(x)
                torch.testing.assert_close(out, x + 1, rtol=0, atol=0)

    def test_an_input_named_like_an_mpp_template_runs(self) -> None:
        # The MPP body spells ``tensor<device float, extents<int32_t, ...>>``
        # unqualified, which a parameter named ``tensor`` would hide.
        if not mpp_available(torch.device(DEVICE)):
            self.skipTest("requires MPP")
        g = torch.Generator().manual_seed(0)
        # Small integers keep the product exact.
        x = torch.randint(-4, 5, (64, 64), generator=g).float().to(DEVICE)
        y = torch.randint(-4, 5, (64, 64), generator=g).float().to(DEVICE)
        config = mpp_only(_matmul_of_tensor, (x, y), None)
        out, _, msl = run_with_msl(_matmul_of_tensor, (x, y), config)
        self.assertIn("tensor<", msl)
        torch.testing.assert_close(out, x @ y, rtol=0, atol=0)

    def test_run_name_cannot_shadow_the_input(self) -> None:
        x = torch.randn(7, device=DEVICE)
        for kernel in (lane_copy, lane_copy_of_a_helper_name):
            with self.subTest(kernel=kernel.name):
                out, _, msl = run_with_msl(
                    kernel, (x,), helion.Config(block_sizes=[8], num_threads=[2])
                )
                if _RUNS_STORE:
                    self.assertRegex(
                        msl[msl.index("kernel void") :],
                        r"_helion_vload4_selected\(\w+, \w+,",
                    )
                torch.testing.assert_close(out, x, rtol=0, atol=0)

    def test_run_with_msl_reads_the_shader_of_its_call(self) -> None:
        # One module key, three calls: the float32 call after the bfloat one
        # finds a plan made for it, and reads its own shader all the same.
        config = helion.Config(block_sizes=[8], num_threads=[2])
        for dtype in (torch.float32, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.randn(7, device=DEVICE).to(dtype)
                out, _, msl = run_with_msl(lane_copy, (x,), config, "one_key")
                param = "bfloat" if dtype == torch.bfloat16 else "float"
                self.assertIn(f"device {param}* load_run", msl)
                torch.testing.assert_close(out, x, rtol=0, atol=0)

    def test_bfloat_bits_survive_a_copy(self) -> None:
        """A bfloat copy keeps every element's bits, subnormals and a NaN's
        payload included: through a whole vector, through a ragged run's
        per-lane fallback, and from constant memory, where MLX binds an input
        of fewer than eight elements."""
        bits = torch.tensor(
            [0x007F, 0x8001, 0xFFA5, 0x3F80, 0x0001, 0x7FC1, 0x8003],
            dtype=torch.int32,
        )
        x = bits.to(torch.int16).view(torch.bfloat16).to(DEVICE)
        config = helion.Config(block_sizes=[8], num_threads=[2])
        out, _, msl = run_with_msl(lane_copy, (x,), config)
        if _RUNS_STORE:
            self.assertIn("_helion_bf16_bits(load_run)", msl)
        torch.testing.assert_close(
            out.view(torch.int16), x.view(torch.int16), rtol=0, atol=0
        )
        (launch,) = capture_metal_launches(lane_copy, (x,), config)
        device = "device bfloat* load_run [[buffer(0)]]"
        self.assertIn(device, launch.source)
        source = launch.source.replace(device, device.replace("device", "constant"))
        tensors = [a.value for a in launch.arguments if a.binding == "buffer"]
        (written,) = [a.value for a in launch.arguments if a.written]
        written.zero_()
        kernel = getattr(torch.mps.compile_shader(source), launch.name)
        kernel(
            *tensors,
            threads=[
                g * t for g, t in zip(launch.grid, launch.threadgroup, strict=True)
            ],
            group_size=list(launch.threadgroup),
        )
        torch.testing.assert_close(
            written.view(torch.int16), x.view(torch.int16), rtol=0, atol=0
        )

    def test_an_input_bound_in_constant_memory_loads_vectors(self) -> None:
        # MLX binds an input of fewer than eight elements in constant memory:
        # compile the launch's shader that way and run it.
        x = torch.randn(7, device=DEVICE)
        (launch,) = capture_metal_launches(
            lane_copy, (x,), helion.Config(block_sizes=[8], num_threads=[2])
        )
        device = "device float* load_run [[buffer(0)]]"
        self.assertIn(device, launch.source)
        source = launch.source.replace(device, device.replace("device", "constant"))
        tensors = [a.value for a in launch.arguments if a.binding == "buffer"]
        (out,) = [a.value for a in launch.arguments if a.written]
        out.zero_()
        kernel = getattr(torch.mps.compile_shader(source), launch.name)
        kernel(
            *tensors,
            threads=[
                g * t for g, t in zip(launch.grid, launch.threadgroup, strict=True)
            ],
            group_size=list(launch.threadgroup),
        )
        torch.testing.assert_close(out, x, rtol=0, atol=0)

    def test_rows(self) -> None:
        """Rows of whole runs, a ragged last run, and rows one element off a
        vector, each masked by its tile, in halves, bfloats and floats."""
        # 3 x 3 cases: each element type has its own vector path (half and
        # float vectors, bfloat as ushort bits), and each layout its own
        # branch of the run helpers (whole aligned runs, a ragged last run,
        # every run's per-lane fallback after an unaligned start).
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for h, offset in ((1000, 0), (1001, 0), (1000, 1)):
                with self.subTest(dtype=dtype, h=h, offset=offset):
                    x = _view(8, h, offset, dtype)
                    w = torch.randn(h, device=DEVICE, dtype=dtype)
                    out, _, msl = run_with_msl(lane_scale_rows, (x, w), LANES_4)
                    # A bfloat run moves its buffers' bits.
                    bits = dtype == torch.bfloat16
                    src = "_helion_bf16_bits(x)" if bits else "x"
                    dst = "_helion_bf16_bits(out)" if bits else "out"
                    if _RUNS_STORE:
                        self.assertIn(f"_helion_vload4_selected(load_run, {src}", msl)
                        self.assertIn(f"_helion_vstore4({dst}", msl)
                    torch.testing.assert_close(out, x * w, rtol=0, atol=0)

    def test_integer_loads(self) -> None:
        """int32 rows loaded four at a time: aligned to a vector, with a
        ragged last run, and one element off a vector."""
        for h, offset in ((1000, 0), (1001, 0), (1000, 1)):
            with self.subTest(h=h, offset=offset):
                x = _view(8, h, offset, torch.int32)
                x.copy_(torch.randint(-99, 99, (8, h), device=DEVICE))
                w = torch.randint(-99, 99, (h,), device=DEVICE, dtype=torch.int32)
                out, _, msl = run_with_msl(lane_add_int_rows, (x, w), LANES_4)
                if _RUNS_STORE:
                    self.assertIn("_helion_vload4_selected(load_run, x", msl)
                torch.testing.assert_close(out, x + w, rtol=0, atol=0)

    def test_integer_rows(self) -> None:
        """Products truncated to int32 and int8, stored four at a time, into
        rows aligned to a vector and rows one element off one."""
        for dtype in (torch.int32, torch.int8):
            for offset in (0, 1):
                with self.subTest(dtype=dtype, offset=offset):
                    x = torch.randn(8, 1000, device=DEVICE, dtype=torch.float16) * 4
                    w = torch.randn(1000, device=DEVICE, dtype=torch.float16)
                    out = _view(8, 1000, offset, dtype)
                    result, _, msl = run_with_msl(
                        lane_scale_rows_into, (x, w, out), LANES_4
                    )
                    if _RUNS_STORE:
                        self.assertIn("_helion_vstore4(out", msl)
                    torch.testing.assert_close(
                        result, (x * w).to(dtype), rtol=0, atol=0
                    )

    def test_norm(self) -> None:
        """The reduction pass's vector loads into the lane stash and the
        store pass's, a row of 6656 halves over 512 threads."""
        x = torch.randn(9, 6656, device=DEVICE, dtype=torch.float16)
        w = torch.randn(6656, device=DEVICE, dtype=torch.float16)
        config = helion.Config(
            block_sizes=[1, 8192], num_threads=[0, 512], num_warps=16
        )
        out, _, msl = run_with_msl(lane_rms_norm, (x, w), config)
        if _RUNS_STORE:
            self.assertIn("_helion_vstore4(out", msl)
        xf = x.float()
        expected = (
            w.float()
            * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)).half()
        ).half()
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)

    def test_straight_runs(self) -> None:
        """run_triple_groups with its buffers aligned to a vector (each run
        one vector access) and x4 one element off (each step its own
        access), in bfloat16 and float32."""
        config = helion.Config(block_sizes=[8], num_warps=8)
        for dtype in (torch.bfloat16, torch.float32):
            for offset in (0, 1):
                with self.subTest(dtype=dtype, offset=offset):
                    x4 = _offset_view((8, 26, 32, 8), offset, dtype)
                    out, _, msl = run_with_msl(run_triple_groups, (x4,), config)
                    self.assertEqual(
                        "_helion_vrun4_at(" in kernel_body(msl),
                        MPS_PROVES_BUFFERS_APART,
                    )
                    torch.testing.assert_close(out, x4 * 3, rtol=0, atol=0)

    def test_dynamic_shape_runs(self) -> None:
        """run_triple_groups_dynamic, whose steps are baked strides, at two
        row counts, aligned to a vector and one element off."""
        config = helion.Config(block_sizes=[8], num_warps=8)
        for rows in (8, 13):
            for offset in (0, 1):
                with self.subTest(rows=rows, offset=offset):
                    x4 = _offset_view((rows, 26, 32, 8), offset, torch.bfloat16)
                    out, _, msl = run_with_msl(run_triple_groups_dynamic, (x4,), config)
                    self.assertEqual(
                        "_helion_vrun4_at(" in kernel_body(msl),
                        MPS_PROVES_BUFFERS_APART,
                    )
                    torch.testing.assert_close(out, x4 * 3, rtol=0, atol=0)

    def test_dynamic_shape_rows(self) -> None:
        """lane_scale_rows_dynamic, whose lanes step by a baked stride, on
        rows aligned to a vector and one element off."""
        for offset in (0, 1):
            with self.subTest(offset=offset):
                x = _view(8, 1000, offset, torch.float16)
                w = torch.randn(1000, device=DEVICE, dtype=torch.float16)
                out, _, msl = run_with_msl(lane_scale_rows_dynamic, (x, w), LANES_4)
                if _RUNS_STORE:
                    self.assertIn("_helion_vload4_selected(load_run, x", msl)
                torch.testing.assert_close(out, x * w, rtol=0, atol=0)

    def test_quant_runs(self) -> None:
        """run_quant_groups on rows aligned to a vector and on rows one
        element off: both versions give the same codes, group sums and
        scales, which match torch's per-row quantization."""
        g = torch.Generator().manual_seed(0)
        x = (torch.randn(9, 6656, generator=g) * 3).bfloat16()
        x[3] = 0  # a zero row takes the smallest scale
        outs = []
        for offset in (0, 1):
            x4 = _offset_view((9, 26, 32, 8), offset, torch.bfloat16)
            x4.copy_(x.view(9, 26, 32, 8))
            (xq, sx, xs), _, msl = run_with_msl(
                run_quant_groups, (x4,), RUN_QUANT_CONFIG
            )
            self.assertEqual(
                "_helion_vstore_run4(xq" in kernel_body(msl), MPS_PROVES_BUFFERS_APART
            )
            outs.append((xq.cpu(), sx.cpu(), xs.cpu()))
        for vector, step in zip(*outs, strict=True):
            torch.testing.assert_close(vector, step, rtol=0, atol=0)
        xq, sx, xs = outs[0]
        xf = x.float()
        sc = torch.clamp(xf.abs().amax(-1) / 127.0, min=2.0**-24).half()
        torch.testing.assert_close(sx, sc, rtol=1e-3, atol=0)
        codes = torch.clamp(torch.round(xf / sx.float()[:, None]), -127.0, 127.0)
        torch.testing.assert_close(xq.view(9, 6656).float(), codes, rtol=0, atol=0)
        torch.testing.assert_close(
            xs, xq.view(9, 26, 256).float().sum(-1), rtol=0, atol=0
        )

    def test_runs_under_their_own_masks(self) -> None:
        """run_kept_quads with a third of its elements masked off, so most
        runs mix held and failed masks, aligned to a vector and one element
        off."""
        config = helion.Config(block_sizes=[8], num_warps=8)
        g = torch.Generator().manual_seed(0)
        keep = (torch.rand(8, 26, 32, 4, generator=g) > 0.3).to(torch.uint8)
        keep = keep.to(DEVICE)
        for offset in (0, 1):
            with self.subTest(offset=offset):
                x4 = _offset_view((8, 26, 32, 4), offset, torch.bfloat16)
                out, _, msl = run_with_msl(run_kept_quads, (x4, keep), config)
                # x4's four loads come before every store, so they are one run
                # either way; out's stores only with the buffers proven apart
                body = kernel_body(msl)
                self.assertIn("_helion_vrun4(x4", body)
                self.assertEqual(
                    "_helion_vstore_run4(out" in body, MPS_PROVES_BUFFERS_APART
                )
                expected = torch.where(keep != 0, x4 * 3, torch.zeros_like(x4))
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_bfloat_bits_survive_a_straight_run(self) -> None:
        """A bfloat copy through straight-line runs keeps every element's
        bits, subnormals and NaN payloads included: under one mask (a vector
        read at element 0 where it fails, in the overhanging tile) and under
        masks of their own (each element read under its own mask where one
        fails)."""
        bits = torch.tensor(
            [0x007F, 0x8001, 0xFFA5, 0x3F80, 0x0001, 0x7FC1, 0x8003, 0x7F81],
            dtype=torch.int32,
        ).to(torch.int16)
        x4 = bits.repeat(8 * 26 * 32).view(torch.bfloat16).view(8, 26, 32, 8)
        x4 = x4.to(DEVICE)
        config = helion.Config(block_sizes=[8], num_warps=8)
        out, _, msl = run_with_msl(_copy_groups, (x4,), config)
        if _RUNS_STORE:
            body = kernel_body(msl)
            self.assertIn("_helion_vrun4_at(x4", body)
            self.assertIn("_helion_vstore_run4(out", body)
        torch.testing.assert_close(
            out.view(torch.int16), x4.view(torch.int16), rtol=0, atol=0
        )
        g = torch.Generator().manual_seed(0)
        keep = (torch.rand(8, 26, 32, 4, generator=g) > 0.3).to(torch.uint8)
        x4 = x4[..., :4].contiguous()
        out, _, msl = run_with_msl(_copy_kept_quads, (x4, keep.to(DEVICE)), config)
        if _RUNS_STORE:
            body = kernel_body(msl)
            self.assertIn("_helion_vrun4(x4", body)
            self.assertIn("_helion_vstore_run4(out", body)
        expected = torch.where(keep.to(DEVICE) != 0, x4.view(torch.int16), 0)
        torch.testing.assert_close(out.view(torch.int16), expected, rtol=0, atol=0)

    def test_runs_key_their_plans(self) -> None:
        """A shader that moves straight-line runs is planned under the
        arguments' overlaps and sizes, its first call's too: the calls after
        it find that one plan."""
        if not MPS_PROVES_BUFFERS_APART:
            self.skipTest("this Torch can't prove its MPS buffers apart: no runs")
        # Imported here, as helion._testing.metal does: Linux imports the
        # module only to skip it.
        from helion._compiler.metal.metal_jit import _MetalKernel

        x4 = torch.randn(8, 26, 32, 8, device=DEVICE).bfloat16()
        args = run_triple_groups.normalize_args(x4)
        code = run_triple_groups.bind(args).to_code(
            helion.Config(block_sizes=[8], num_warps=8)
        )
        module = PyCodeCache.load(code, "runs_key_their_plans")
        (kernel,) = [o for o in vars(module).values() if isinstance(o, _MetalKernel)]
        for _ in range(3):
            out = module.run_triple_groups(*args)
            torch.testing.assert_close(out, x4 * 3, rtol=0, atol=0)
        self.assertTrue(kernel._keys_runs)
        (key,) = kernel._plans
        overlaps, wide = key[-2:]
        self.assertEqual(overlaps, frozenset())
        self.assertLessEqual({"x4", "out"}, wide)


if __name__ == "__main__":
    unittest.main()
