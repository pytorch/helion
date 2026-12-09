"""The computed-fragment owner declines a root its shared memory cannot hold."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.fragment_context import FragmentContext
from helion._compiler.cute.fragment_context import HostTensor
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

layer_norm_bwd = import_example("layer_norm").layer_norm_bwd

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel


@pytest.fixture(scope="module", autouse=True)
def _cpu_only() -> Iterator[None]:
    # The CPU model has no device to query: pin the B200 CTA capacity.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


def _bind(rows: int, columns: int) -> BoundKernel:
    x = torch.empty((rows, columns), dtype=torch.bfloat16)
    args = (
        torch.empty((rows, columns), dtype=torch.bfloat16),
        x,
        torch.empty(rows, dtype=torch.float32),
        torch.empty(rows, dtype=torch.float32),
        torch.empty(columns, dtype=torch.bfloat16),
        True,
    )
    kernel = helion.kernel(
        layer_norm_bwd.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    return cpu_bind(kernel, args)


def test_wide_rows_fall_back_to_the_scalar_lowering() -> None:
    # One fp32 row of 8192 features is 32 KB; the fragment program keeps
    # about eight of them live, which exceeds the 227 KB CTA capacity for
    # every row tile. The default config used to raise InvalidConfig here,
    # failing the autotuning reference baseline and the whole search.
    bound = _bind(8192, 8192)
    with patch(
        "helion._compiler.cute.computed_fragment.plan_shared_arena",
        side_effect=AssertionError("optional owner must retain scalar fallback"),
    ):
        code = bound.to_code(bound.config_spec.default_config())
    assert "fragment_smem" not in code
    assert "_cute_grouped_reduce_shared_two_stage" in code
    assert "_launcher(_helion_layer_norm_bwd" in code


def _weighted_rows_bwd(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weights: torch.Tensor,
    s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``layer_norm_bwd`` without its bias, with the weight a row of
    ``weights`` that a 0-d host tensor names."""
    m_block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    grad_x = torch.empty_like(x)
    num_blocks = (x.size(0) + m_block - 1) // m_block
    grad_weight_blocks = x.new_empty([num_blocks, n], dtype=torch.float32)
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        grad_w_acc = weights.new_zeros(n, dtype=torch.float32)
        weight_cta = weights[s, None, :].to(torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_mb = x[mb, :].to(torch.float32)
            dy_mb = grad_out[mb, :].to(torch.float32)
            mean_mb = mean[mb].to(torch.float32)
            rstd_mb = rstd[mb].to(torch.float32)
            x_hat = (x_mb - mean_mb[:, None]) * rstd_mb[:, None]
            grad_w_acc += torch.sum(dy_mb * x_hat, dim=0)
            wdy = weight_cta * dy_mb
            c1 = torch.sum(x_hat * wdy, dim=-1) / n
            c2 = torch.sum(wdy, dim=-1) / n
            dx = (wdy - (x_hat * c1[:, None] + c2[:, None])) * rstd_mb[:, None]
            grad_x[mb, :] = dx.to(x.dtype)
        grad_weight_blocks[mb_cta.id, :] = grad_w_acc
    return grad_x, grad_weight_blocks.sum(0).to(weights.dtype)


def test_a_kept_program_that_asks_for_a_host_index_names_it() -> None:
    """The fragment owner's address code has no value for a host tensor that
    no statement loads (``weights[s, None, :]`` with ``s`` a 0-d argument):
    it wrote the tensor's record into the bound and the address
    (``HostTensor(name='s', value=FakeTensor(...)) >= 0``), which the
    generated module does not define.  A program that the kernel keeps (64
    rows of 1024 features fit the shared memory) asks the owner for ``s``
    and prints its placeholder, which names the tensor when the kernel is
    launched (``host_tensor_placeholders``)."""
    rows, columns = 64, 1024
    args = (
        torch.empty((rows, columns), dtype=torch.bfloat16),
        torch.empty((rows, columns), dtype=torch.bfloat16),
        torch.empty(rows, dtype=torch.float32),
        torch.empty(rows, dtype=torch.float32),
        torch.empty((2, columns), dtype=torch.bfloat16),
        torch.tensor(1),
    )
    kernel = helion.kernel(
        _weighted_rows_bwd,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    bound = cpu_bind(kernel, args)
    asked: list[str] = []
    scalar = FragmentContext.scalar

    def recording(self: FragmentContext, value: object, *, wide: bool = False) -> str:
        if isinstance(value, HostTensor):
            asked.append(value.name)
        return scalar(self, value, wide=wide)

    with patch.object(FragmentContext, "scalar", recording):
        code = bound.to_code(bound.config_spec.default_config())
    assert asked and set(asked) == {"s"}, asked
    assert "_unloaded_host_tensor_s" in code


def test_narrow_rows_keep_the_fragment_owner() -> None:
    bound = _bind(64, 1024)
    code = bound.to_code(bound.config_spec.default_config())
    assert "fragment_smem" in code


def test_hard_fragment_requirements_still_reject_the_config() -> None:
    # A knob that only the fragment owner implements cannot fall back.
    bound = _bind(8192, 8192)
    spec = bound.config_spec
    if not spec.cute_fragment_thread_root_ids:
        pytest.skip("fragment thread knob unavailable for this root")
    config = spec.default_config()
    config.config["cute_fragment_threads"] = 256
    with pytest.raises(helion.exc.InvalidConfig, match="shared bytes"):
        bound.to_code(config)
