"""``cute_mma_dag`` programs whose result is stored as fp8: a product rounded to
``float8_e4m3fn`` under a power-of-two scale per row, read out of the largest
value's exponent bits."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing.cute_dense_tcgen05 import require_blackwell_tcgen05_runtime
import helion.language as hl

pytestmark = pytest.mark.cuda

needs_e4m3_conversion = skipIfCudaCapabilityLessThan(
    (8, 9), reason="cvt.rn.satfinite.e4m3x2.f32 needs SM89+"
)


def _rounded(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` over the power of two at or above its row's largest value / 448."""
    bits = (torch.clamp(x.abs().amax(-1), min=1e-4) * (1.0 / 448.0)).view(torch.int32)
    up = ((bits & 0x007FFFFF) != 0).to(torch.int32) * 0x00800000
    power = ((bits & 0x7F800000) + up).view(torch.float32)
    codes = torch.clamp(x * (1.0 / power)[:, None], min=-448.0, max=448.0)
    return codes.to(torch.float8_e4m3fn), power


def rounded_product(
    a: torch.Tensor, b: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        x = hl.dot(a[r, :], b[:, :], out_dtype=torch.float32)
        codes[r, :], power = _rounded(x)
        scales[r] = power


def rounded_product_in_steps(
    a: torch.Tensor, b: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        x = hl.zeros([r, b.size(1)], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            x = hl.dot(a[r, k], b[k, :], acc=x)
        codes[r, :], power = _rounded(x)
        scales[r] = power


def rounded_rows_by_name(
    a: torch.Tensor,
    b: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    names: torch.Tensor,
) -> None:
    """``rounded_product`` with each row stored under a name of its own."""
    for r in hl.tile(a.size(0)):
        x = hl.dot(a[r, :], b[:, :], out_dtype=torch.float32)
        codes[names[r], :], power = _rounded(x)
        scales[r] = power


def rounded_double(
    a: torch.Tensor,
    b: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    half: float,
) -> None:
    """A power of two of the products and ``half`` a step of the stored dtype is the
    middle of two of its values.  The sum here is a little past it, by less than fp32
    holds."""
    for r in hl.tile(a.size(0)):
        x = hl.zeros([r, b.size(1)], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            x = hl.dot(a[r, k], b[k, :], acc=x)
        codes[r, :] = (x.double() * (1.0 + half) + 2.0**-30).to(codes.dtype)
        scales[r] = x.amax(-1)


def rounded_sums_by_step(
    a: torch.Tensor, b: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> None:
    """Each step of a sum of products stored as it begins."""
    for r, c in hl.tile([a.size(1), b.size(1)]):
        x = hl.zeros([r, c], dtype=torch.float32)
        for step in hl.grid(a.size(0)):
            codes[step, r, c] = x.to(torch.float8_e4m3fn)
            x = hl.dot(a[step, r, :], b[:, c], acc=x)
        scales[0, r, c] = x


def _check(
    kernel: object,
    config: dict[str, object],
    *,
    padded: bool = False,
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> str:
    gen = torch.Generator(DEVICE).manual_seed(0)

    def draw(*shape: int) -> torch.Tensor:
        # (Small integers, so that every order of the sums gives the same bits.)
        values = torch.randint(-3, 4, shape, generator=gen, device=DEVICE)
        return values.to(torch.bfloat16)

    a, b = draw(192, 128), draw(128, 64)
    a[5] = 0
    out = torch.zeros(192, 65, dtype=dtype, device=DEVICE)
    # (Rows of 65 bytes from the second on: no packet and no pair fits them.)
    codes = out[:, 1:] if padded else out[:, 1:].contiguous()
    scales = torch.zeros(192, device=DEVICE)
    args: tuple[torch.Tensor, ...] = (a, b, codes, scales)
    if kernel is rounded_rows_by_name:
        args += (torch.randperm(192, generator=gen, device=DEVICE).int(),)
    if kernel is rounded_double:
        args += (torch.finfo(dtype).eps / 2,)
    if kernel is rounded_sums_by_step:
        scales = torch.zeros(1, 64, 64, device=DEVICE)
        args = (a.view(3, 64, 128), b, codes.view(3, 64, 64), scales)
    helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(*args)  # type: ignore[call-overload]
    want = codes.clone().view(torch.uint8), scales.clone()
    codes.view(torch.uint8).fill_(0x7F)
    scales.fill_(float("nan"))
    bound = helion.kernel(kernel, backend="cute", static_shapes=True).bind(args)  # type: ignore[call-overload]
    spec = bound.config_spec
    assert spec.cute_mma_dag is not None
    chosen = spec.normalized_config(helion.Config.from_dict(config))
    bound.compile_config(chosen)(*args)
    assert torch.equal(codes.view(torch.uint8), want[0])
    assert torch.equal(scales, want[1])
    if padded:
        assert not out[:, 0].view(torch.uint8).any()
    return bound.to_code(chosen)


@needs_e4m3_conversion
@pytest.mark.parametrize("store", ["staged", "direct"])
@pytest.mark.parametrize("warps", [1, 4])
def test_register_mode(warps: int, store: str) -> None:
    code = _check(
        rounded_product,
        {
            "block_sizes": [32],
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": warps,
            "cute_mma_dag_store": store,
        },
    )
    assert ("stg_v4_b32" in code) == (store == "staged")


@needs_e4m3_conversion
def test_register_mode_into_padded_rows() -> None:
    code = _check(
        rounded_product, {"block_sizes": [32], "cute_mma_dag": "warp"}, padded=True
    )
    assert "stg_e4m3" in code


def test_tensor_memory_mode() -> None:
    require_blackwell_tcgen05_runtime()
    code = _check(
        rounded_product_in_steps,
        {"block_sizes": [64, 64], "cute_mma_dag": "tcgen05"},
    )
    assert "pack_e4m3x4" in code


@needs_e4m3_conversion
def test_rows_stored_by_name_in_packets() -> None:
    code = _check(
        rounded_rows_by_name,
        {"block_sizes": [32], "cute_mma_dag": "warp", "cute_mma_dag_store": "staged"},
    )
    assert "stg_v4_b32" in code


@needs_e4m3_conversion
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["warp", "tcgen05"])
def test_an_fp64_value_is_rounded_once(mode: str, dtype: torch.dtype) -> None:
    if mode == "tcgen05":
        require_blackwell_tcgen05_runtime()
    config: dict[str, object] = {"block_sizes": [64, 64], "cute_mma_dag": mode}
    _check(rounded_double, config, dtype=dtype)


# (A thread of a 64 x 16 tile holds eight columns, half a packet.)
@pytest.mark.parametrize("columns", [16, 64])
def test_each_step_of_a_sum_in_tensor_memory(columns: int) -> None:
    require_blackwell_tcgen05_runtime()
    _check(
        rounded_sums_by_step,
        {"block_sizes": [64, columns], "cute_mma_dag": "tcgen05"},
    )
