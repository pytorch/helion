"""``hl.dot`` whose K axis is split across synthetic lanes folds the full K per
thread (``emit_cute_synthetic_lane_fold_mm``) instead of refusing the config."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING
import unittest

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import EXAMPLES_DIR
from helion._testing import import_path
from helion._testing import onlyBackends
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

# K (head_dim) on the third ``num_threads`` slot: 32 threads x 2 lanes.
_LANE_K_CONFIG = {"block_sizes": [256, 32], "num_threads": [0, 1, 32]}


def _fp8_attention_inputs(
    device: torch.device | str,
) -> tuple[object, tuple[object, ...], tuple[torch.Tensor, ...]]:
    """The example module, its kernel arguments and the fp16 (q, k, v) they
    were quantized from (the input of ``fp8_attention_pytorch``)."""
    mod = import_path(EXAMPLES_DIR / "fp8_attention.py")
    batch, heads, seq_len, head_dim = 1, 4, 256, 64
    torch.manual_seed(0)
    q = torch.randn(batch, heads, seq_len, head_dim, dtype=torch.float16, device=device)
    k = torch.randn(batch, heads, seq_len, head_dim, dtype=torch.float16, device=device)
    v = torch.randn(batch, heads, seq_len, head_dim, dtype=torch.float16, device=device)
    q_fp8, k_fp8, v_fp8 = mod.preprocess_fp8_attention_inputs(q, k, v)
    return mod, (q_fp8, k_fp8, v_fp8, batch, heads), (q, k, v)


@cache
def _fp8_attention_cpu_render(**settings: object) -> str:
    mod, args, _ = _fp8_attention_inputs("cpu")
    kernel = helion.kernel(
        mod.fp8_attention_kernel.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        **settings,
    )
    return cpu_bind(kernel, args).to_code(helion.Config(**_LANE_K_CONFIG))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _e5m2_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    batch_heads, seq_len, _ = q.shape
    out = torch.empty(
        [batch_heads, seq_len, seq_len], dtype=torch.float32, device=q.device
    )
    for bh in hl.grid(batch_heads):
        for tile_m in hl.tile(seq_len):
            q_tile = q[bh, tile_m, :]
            for tile_n in hl.tile(seq_len):
                k_tile = k[bh, tile_n, :]
                out[bh, tile_m, tile_n] = hl.dot(q_tile, k_tile.transpose(0, 1))
    return out


# Operands that differ from the elements in storage, which a fold reads again: a tensor
# of ``_stored_rows``, what the kernel does to its elements, and the dtype of their sum.
_OPERANDS: dict[
    str, tuple[str, Callable[[torch.Tensor], torch.Tensor], torch.dtype]
] = {
    "unsigned": ("u8", lambda x: x.to(torch.float32), torch.float32),
    "bool": ("flags", lambda x: x.to(torch.float32), torch.float32),
    "rounded": ("f32", lambda x: x.to(torch.bfloat16), torch.float32),
    "rounded and scaled": (
        "f32",
        lambda x: x.to(torch.bfloat16) * 0.5,
        torch.float32,
    ),
    "integer to fp8": (
        "i8",
        lambda x: x.to(torch.float32).to(torch.float8_e4m3fn),
        torch.float32,
    ),
    "infinite in fp8": ("big", lambda x: x.to(torch.float8_e5m2), torch.float32),
    "scaled in fp8": (
        "e4m3",
        lambda x: (x.to(torch.float32) * 0.7).to(torch.float8_e4m3fn),
        torch.float32,
    ),
    "truncated fp8": ("e4m3", lambda x: x.to(torch.int8), torch.float32),
    "wrapped": ("i16", lambda x: x.to(torch.int8), torch.int32),
    "rounded and truncated": (
        "f32",
        lambda x: x.to(torch.bfloat16).to(torch.int8),
        torch.int32,
    ),
    "factors": ("f32", lambda x: (x * 0.5).to(torch.int8) * 2, torch.int32),
    "wrapped product": ("i8", lambda x: x * 2, torch.int32),
}


def _operand(case: str, x: torch.Tensor) -> torch.Tensor:
    return _OPERANDS[case][1](x)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sums(
    x: torch.Tensor, ones: torch.Tensor, like: torch.Tensor, case: hl.constexpr
) -> torch.Tensor:
    """The sum of each row of an operand: its product with ones, which lie in storage
    as 257 and wrap."""
    out = like.new_empty([x.size(0), ones.size(1)])
    for rows in hl.tile(x.size(0)):
        lhs = _operand(case, x[rows, :])
        rhs = ones[:, :].to(torch.int8).to(lhs.dtype)
        out[rows, :] = hl.dot(lhs, rhs, out_dtype=like.dtype)
    return out


def _stored_rows(name: str) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)

    def rows(low: int, high: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.randint(low, high, (32, 64), generator=generator).to(dtype)

    if name == "u8":
        return rows(0, 256, torch.uint8)
    if name == "i16":
        return rows(-999, 999, torch.int16)
    if name == "i8":
        return rows(-128, 128, torch.int8)
    if name == "f32":
        # Just below whole numbers, which they reach in bf16.
        return rows(-60, 60, torch.float32) - 2.0**-12
    if name == "e4m3":
        return (rows(-15, 16, torch.float32) / 2).to(torch.float8_e4m3fn)
    if name == "big":
        return torch.full((32, 64), 1e6)
    assert name == "flags"
    # Any byte but zero is true.
    return rows(0, 3, torch.uint8).view(torch.bool)


# Each case is a kernel, and a conversion that the fold left out or got wrong.
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("case", _OPERANDS)
def test_the_fold_computes_its_operands_as_the_kernel_does(case: str) -> None:
    if "fp8" in case and torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("FP8 requires CUDA capability >= 9.0")
    name, _, summed = _OPERANDS[case]
    x = _stored_rows(name).to(DEVICE)
    ones = torch.full((64, 48), 257, dtype=torch.int16, device=DEVICE)
    args = (x, ones, torch.empty(1, dtype=summed, device=DEVICE), case)
    bound = _sums.bind(args)
    config = helion.Config(block_sizes=[8], num_threads=[4, 8, 0])
    assert "= _cute_fold_dot(" in bound.to_code(config)
    got = bound.compile_config(config)(*args)
    want = _operand(case, x).double().sum(1, keepdim=True).expand(-1, 48)
    torch.testing.assert_close(got, want.to(summed), rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    out = torch.empty([q.size(0), k.size(1)], dtype=torch.float32, device=q.device)
    for rows in hl.tile(q.size(0)):
        out[rows, :] = hl.dot(q[rows, :] * 0.7, k[:, :], out_dtype=torch.float32)
    return out


@onlyBackends(["cute"])
class TestCuteDotLaneFold(unittest.TestCase):
    def test_the_fold_scales_the_operand_before_accumulation(self) -> None:
        args = (
            torch.empty(32, 64, dtype=torch.bfloat16),
            torch.empty(64, 48, dtype=torch.bfloat16),
        )
        config = helion.Config(block_sizes=[8], num_threads=[4, 8, 0])
        code = cpu_bind(_scaled_scores, args).to_code(config)
        self.assertRegex(code, r"= _cute_fold_dot\(")
        self.assertIn(
            "lhs_element=lambda fold_element: cutlass.BFloat16(fold_element * 0.7)",
            code,
        )
        self.assertNotRegex(code, r"mm_fold_acc\w* \*")

    @pytest.mark.cuda
    @skipIfRefEager("runs the compiled lane fold")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_fold_does_not_overflow_before_applying_the_scale(self) -> None:
        q = torch.full((32, 64), 2.0**122, dtype=torch.bfloat16, device=DEVICE)
        k = torch.ones((64, 48), dtype=q.dtype, device=DEVICE)
        config = helion.Config(block_sizes=[8], num_threads=[4, 8, 0])
        result = _scaled_scores.bind((q, k)).compile_config(config)(q, k)
        # The unscaled sum 2**128 overflows FP32. Scaling and rounding in
        # BF16 gives an exactly representable result at every partial sum.
        expected = (q * 0.7).float().sum(1, keepdim=True).expand(-1, 48)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_fp8_attention_renders_with_k_on_lanes(self) -> None:
        """The example's QK ``hl.dot`` contracts head_dim; with head_dim split
        32 threads x 2 lanes the dot folds K through ``_cute_fold_dot`` (raw
        e4m3 bytes decoded in the helper, the outer-graph ``q`` load re-read
        through the grid index) and the lane splitter stashes it once per lane.
        """
        code = _fp8_attention_cpu_render()
        self.assertIn("synthetic_lane_2 in range(2)", code)
        self.assertIn("_cute_fold_dot(q.iterator", code)
        self.assertIn("lhs_e4m3=True, rhs_e4m3=True", code)
        self.assertIn("k=64", code)
        # Computed once per KV lane, read back from the stash in later passes.
        self.assertRegex(code, r"_lane_stash_\d+_mm_fold_acc\[lane_3\] = mm_fold_acc")
        self.assertRegex(code, r"mm_fold_acc = _lane_stash_\d+_mm_fold_acc\[lane_3\]")
        self.assertNotIn("for mm_fold_k", code)
        # The PV dot keeps its in-thread running sum over the KV lanes.
        self.assertIn("dot_sum_0", code)

    def test_fold_step_uses_the_kernel_index_type(self) -> None:
        """The K step is spelled in the kernel's index type like the base
        pointer offsets, so an Int64 kernel (an input past 2**31 elements, or
        ``index_dtype=torch.int64``) cannot wrap a large K stride."""
        code = _fp8_attention_cpu_render()
        self.assertRegex(code, r"cutlass\.Int32\(q\.layout\.stride\[\d\]\)")
        self.assertNotIn("Int64", code)
        code = _fp8_attention_cpu_render(index_dtype=torch.int64)
        self.assertRegex(code, r"cutlass\.Int64\(q\.layout\.stride\[\d\]\)")
        self.assertNotRegex(code, r"cutlass\.Int32\(\w+\.layout\.stride")

    def test_fold_refuses_undecodable_storage(self) -> None:
        """Only e4m3 has a scalar decode: e5m2 operands keep the refusal."""
        q = torch.empty(2, 64, 64, dtype=torch.float8_e5m2)
        k = torch.empty(2, 64, 64, dtype=torch.float8_e5m2)
        bound = cpu_bind(_e5m2_scores, (q, k))
        with self.assertRaisesRegex(exc.BackendUnsupported, "synthetic lanes"):
            bound.to_code(helion.Config(block_sizes=[64, 32], num_threads=[0, 1, 32]))

    def _check_k_on_lanes_against_thread_k(self, **settings: object) -> None:
        """Compile the K-on-lanes config and the thread-K config of the fp8
        example and compare their outputs.  The two accumulate the QK dot in
        fp32 in different orders (a sequential 64-term fold vs the 64-thread
        two-stage reduction), which can round an fp8 bucket either way: the
        outputs must agree within one dequantized fp8 ulp (the autotuner's
        rule, with no extra tolerance) and both must match the example's
        PyTorch reference within its tolerance; a bitwise pin would depend on
        the reduction tree, ptxas and the GPU.
        """
        from helion.autotuner.accuracy import assert_close

        mod, args, (q, k, v) = _fp8_attention_inputs(DEVICE)
        kernel = helion.kernel(
            mod.fp8_attention_kernel.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            **settings,
        )
        bound = kernel.bind(args)
        folded = bound.compile_config(helion.Config(**_LANE_K_CONFIG))(*args)
        reference = bound.compile_config(
            helion.Config(block_sizes=[256, 32], num_threads=[0, 1, 0])
        )(*args)
        assert_close(folded, reference, atol=0.0, rtol=0.0, fp8_accuracy="ulp")
        expected = mod.fp8_attention_pytorch(q, k, v)().float()
        for output in (folded, reference):
            torch.testing.assert_close(output.float(), expected, atol=0.2, rtol=0.1)

    @pytest.mark.cuda
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    def test_fp8_attention_k_on_lanes_matches_thread_k(self) -> None:
        self._check_k_on_lanes_against_thread_k()

    @pytest.mark.cuda
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    def test_fp8_attention_k_on_lanes_with_an_int64_index_type(self) -> None:
        """The fold's Int64 K step (``cutlass.Integer`` in the helper) compiles
        and reads the same elements."""
        self._check_k_on_lanes_against_thread_k(index_dtype=torch.int64)


if __name__ == "__main__":
    unittest.main()
