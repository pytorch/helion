from __future__ import annotations

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipUnlessBackends
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def view_flatten_distinct_tiles(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        joint = x[tm, tn].reshape([tm.block_size * tn.block_size])
        out[tm, tn] = (joint + 1).reshape([tm, tn])
    return out


@helion.kernel(backend="metal", static_shapes=True)
def view_rebind_distinct_tiles(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for tm, tn in hl.tile([16, 16], block_size=[16, 16]):
        out[tm, tn] = y[tm, tn] + x[tm].view(1, tn.block_size)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def view_updated_in_place(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        base = x[t]
        alias = base.view([t, 1])
        alias.add_(alias)
        out[t] = base
    return out


@helion.kernel(backend="metal", static_shapes=True)
def source_updated_after_view(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 1], dtype=x.dtype, device=x.device)
    for t in hl.tile(x.size(0)):
        base = x[t]
        alias = base.view([t, 1])
        base.mul_(2)
        out[t, :] = alias
    return out


@helion.kernel(backend="metal", static_shapes=True)
def view_accumulated_in_loop(x: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m):
        acc = hl.zeros([tm], dtype=torch.float32)
        acc2 = acc.view([tm, 1])
        for tk in hl.tile(k):
            acc2.add_(x[tm, tk].sum(-1, keepdim=True))
        out[tm] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def aliased_view_updated_in_place(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        base = x[t]
        alias = torch.ops.aten.alias.default(base.view([t, 1]))
        alias.add_(alias)
        out[t] = base
    return out


@helion.kernel(backend="metal", static_shapes=True)
def view_augmented(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        base = x[t]
        alias = base.view([t, 1])
        alias += alias
        out[t] = base + alias.squeeze(-1)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def view_augmented_in_loop(x: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m):
        acc = hl.zeros([tm], dtype=torch.float32)
        acc2 = acc.view([tm, 1])
        for tk in hl.tile(k):
            acc2 += x[tm, tk].sum(-1, keepdim=True)
        out[tm] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def view_augmented_in_helper(x: torch.Tensor) -> torch.Tensor:
    def bump(a: torch.Tensor) -> torch.Tensor:
        a += a
        return a

    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        base = x[t]
        alias = base.view([t, 1])
        bump(alias)
        out[t] = base + alias.squeeze(-1)
    return out


@pytest.mark.parametrize(
    ("kernel", "shape"),
    [
        (view_augmented, (16,)),
        (view_augmented_in_helper, (16,)),
        (view_augmented_in_loop, (16, 32)),
        (view_updated_in_place, (16,)),
        (source_updated_after_view, (16,)),
        (view_accumulated_in_loop, (16, 32)),
        (aliased_view_updated_in_place, (16,)),
    ],
)
def test_refuses_views_in_a_kernel_that_updates_in_place(kernel, shape) -> None:
    # Each update would miss a later read of its alias: eager's result
    # would come out as the values before it.
    with pytest.raises(exc.BackendUnsupported, match="updates a tensor in place"):
        bound = kernel.bind((torch.empty(shape),))
        bound.to_code(bound.config_spec.default_config())


def test_does_not_flatten_distinct_thread_axes() -> None:
    bound = view_flatten_distinct_tiles.bind((torch.empty(13, 29),))
    with pytest.raises(exc.BackendUnsupported, match="non-singleton thread layout"):
        bound.to_code(bound.config_spec.default_config())


def test_does_not_rebind_to_same_size_tile() -> None:
    bound = view_rebind_distinct_tiles.bind((torch.arange(16), torch.zeros(16, 16)))
    with pytest.raises(exc.BackendUnsupported, match="non-singleton thread layout"):
        bound.to_code(bound.config_spec.default_config())
