"""Native layout and alias regression for the autotuner's MPS input copies."""

from __future__ import annotations

from typing import cast

import pytest
import torch

from helion._testing import skipUnlessBackends
from helion.autotuner.kernel_args import _clone_args

pytestmark = [
    skipUnlessBackends(["metal"]),
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS"),
]


def _layout(tensor: torch.Tensor) -> tuple[object, ...]:
    return (
        tensor.dtype,
        tensor.shape,
        tensor.stride(),
        tensor.storage_offset(),
        tensor.untyped_storage().nbytes(),
    )


def test_selected_padded_mps_view_clones_mixed_dtype_storage_once() -> None:
    source = torch.arange(128, dtype=torch.uint8)
    base = source.to("mps")
    flat = base.view(torch.bfloat16)
    padded = flat.view(4, 16)[:, 1:14]
    independent = torch.empty(1, device=torch.device("mps"))
    first, raw, repeated, untouched = _clone_args(
        (padded, base, padded, independent), None, idx_to_clone=(0,)
    )
    assert isinstance(first, torch.Tensor) and isinstance(raw, torch.Tensor)
    assert first is repeated and untouched is independent
    assert _layout(first) == _layout(padded)
    assert _layout(raw) == _layout(base)
    assert first.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    assert raw.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
    torch.testing.assert_close(raw.cpu(), source, atol=0, rtol=0)
    # Offset 1 in BF16 elements is offset 2 in bytes. The padding at the
    # start/end of each row is not covered by the padded tensor's view.
    first.fill_(0)
    expected = source.clone().view(4, 32)
    expected[:, 2:28] = 0
    torch.testing.assert_close(raw.cpu(), expected.flatten(), atol=0, rtol=0)
    torch.testing.assert_close(base.cpu(), source, atol=0, rtol=0)


def test_mps_parameter_storage_group_keeps_aliases() -> None:
    weight = torch.nn.Parameter(torch.ones(4, 16, device=torch.device("mps")))
    padded = weight[:, 1:14]
    cloned_weight, cloned_padded = cast(
        "tuple[torch.Tensor, torch.Tensor]",
        _clone_args((weight, padded), None, idx_to_clone=(1,)),
    )
    assert _layout(cloned_padded) == _layout(padded)
    with torch.no_grad():
        cloned_padded.fill_(0)
    assert int((cloned_weight == 0).sum()) == padded.numel()
    assert bool((weight == 1).all())


@pytest.mark.parametrize(
    "layout, preserve_storage", [("narrow", False), ("narrow", True), ("padded", False)]
)
def test_lone_mps_view_clone(layout: str, preserve_storage: bool) -> None:
    source = torch.arange(64, dtype=torch.float32).view(4, 16)
    base = source.to("mps")
    view = (base[1:3, :] if layout == "narrow" else base[:, 1:14]).requires_grad_()
    (cloned,) = cast(
        "tuple[torch.Tensor]",
        _clone_args((view,), None, preserve_storage=preserve_storage),
    )
    if view.is_contiguous() and not preserve_storage:
        assert cloned.storage_offset() == 0
        assert cloned.untyped_storage().nbytes() == view.numel() * view.element_size()
        assert cloned.stride() == view.stride()
    else:
        assert _layout(cloned) == _layout(view)
    assert cloned.requires_grad and cloned.is_leaf
    assert cloned.untyped_storage().data_ptr() != view.untyped_storage().data_ptr()
    torch.testing.assert_close(cloned.cpu(), view.cpu(), atol=0, rtol=0)


def test_mps_lazy_zero_clone_preserves_values() -> None:
    zero = torch._efficientzerotensor((4,), device=torch.device("mps"))
    assert zero._is_zerotensor()
    (cloned,) = cast(
        "tuple[torch.Tensor]", _clone_args((zero,), None, preserve_storage=True)
    )
    torch.testing.assert_close(cloned.cpu(), torch.zeros(4), atol=0, rtol=0)
