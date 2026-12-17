"""The register-MMA program (``cute_mma_dag`` warp mode) rendered for sm_89."""

from __future__ import annotations

import contextlib

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_int8_kernels import nibble_linear_zero_point
from helion._testing.cute_sm120 import sm89_render_target

pytestmark = pytest.mark.cpu_only

_ARGS = (
    torch.empty(128, 512, dtype=torch.int8),
    torch.empty(128, 2, dtype=torch.int32),
    torch.empty(128, 256, dtype=torch.uint8),
    torch.empty(128, 2, dtype=torch.float16),
    torch.empty(128, 2, dtype=torch.float16),
)


def _source(capability: tuple[int, int], block_sizes: list[int], stages: int) -> str:
    """The kernel's source for a modelled RTX 4090 (sm_89, 99 KiB of opt-in
    shared memory per block), or another ``capability``, under a warp config
    that names no ``cute_mma_dag_loads`` route: the target's default, which
    fetches the ring tiles by bulk tensor copies from sm_90 and by cp.async
    packets below."""
    kernel = helion.kernel(
        nibble_linear_zero_point,
        backend="cute",
        static_shapes=True,
        dot_precision="tf32x3",
    )
    config = helion.Config(
        block_sizes=block_sizes,
        cute_mma_dag="warp",
        cute_mma_dag_warps=4,
        cute_mma_dag_stages=stages,
    )
    with contextlib.ExitStack() as stack:
        if capability == (8, 9):
            stack.enter_context(sm89_render_target())
            bound = kernel._bind_isolated(_ARGS)
        else:
            bound = cpu_bind(kernel, _ARGS, capability=capability)
        with bound.env:
            normalized = bound.config_spec.normalized_config(config)
        return bound.to_code(normalized)


@pytest.mark.parametrize(
    ("capability", "packed"), [((8, 9), False), ((10, 0), True), ((12, 0), True)]
)
def test_fp32_pairs_are_packed_from_sm_100(
    capability: tuple[int, int], packed: bool
) -> None:
    # mul/add/sub.rn.f32x2 are sm_100 PTX (libNVVM refuses the intrinsics
    # below it): sm_89 renders each lane of the offset term's pairs as its own
    # scalar op, which rounds the same.
    source = _source(capability, [64, 64], 1)
    assert "_helion_mma_dag" in source
    assert ("_packed_f32x2" in source) == packed
    # The bulk tensor copies (and their TensorMap parameters) are sm_90
    # instructions: sm_89 loads the ring tiles by packets.
    assert ("cuda.TensorMap" in source) is (capability >= (9, 0))


def test_sm_89_takes_a_dynamic_ring_above_48_kib() -> None:
    # A 64x128 tile's two-stage ring (64 KiB of operands) is the register-MMA
    # runtime's dynamic memory, within the RTX 4090's 99 KiB opt-in: sm_89
    # holds only static arrays to 48 KiB.
    source = _source((8, 9), [64, 128], 2)
    assert "_helion_mma_dag.alloc_smem(" in source
    assert "cp_async_bulk_tensor" not in source
