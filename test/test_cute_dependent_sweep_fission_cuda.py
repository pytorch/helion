"""GPU test: the two roots of the CuTe dependent sweep fission store what the
one loop stores (``test_cute_dependent_sweep_fission.py`` runs the rewritten
kernels in reference mode on CPU): as two launches and as one launch with a
grid barrier, with a stored reduction, a scratch vector and a load by
position, at sizes that leave partial tiles."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import code_and_output
from helion._testing import output_only
from helion._testing import sweep_fission_kernels as kernels

ROWS, COLUMNS, PLANE = 1176, 29, 14


def _case(name: str) -> tuple[tuple[object, ...], tuple[torch.Tensor, ...]]:
    """The arguments of a kernel and its outputs in eager fp32 arithmetic."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(ROWS, COLUMNS, generator=generator).to(DEVICE, torch.bfloat16)
    v = x.to(torch.float32)
    if name == "center_columns":
        total = v.sum(0)
        return (x,), (total, (v - total * (1.0 / ROWS)).to(x.dtype))
    if name == "scale_columns":
        weight = (torch.rand(COLUMNS, generator=generator) + 0.5).to(DEVICE)
        scale = weight / torch.maximum(v.abs().amax(0), weight)
        return (x, weight), ((v * scale).to(x.dtype),)
    assert name == "center_planes"
    # A channels-first temporary, viewed with its planes last.
    g = (
        torch.randn(ROWS // PLANE, COLUMNS, PLANE, generator=generator)
        .to(DEVICE)
        .permute(0, 2, 1)
    )
    scale = torch.rand(COLUMNS, generator=generator).to(DEVICE)
    w = g.reshape(ROWS, COLUMNS)
    total = w.sum(0)
    y = w + v * scale - 0.25 * total
    return (g, x, scale, 0.25), (total, y.to(x.dtype))


# The arguments of a kernel, its eager outputs and the outputs of the loop as
# written: compiled and launched once for both launch forms.
_WRITTEN: dict[str, tuple[tuple[object, ...], tuple[torch.Tensor, ...], object]] = {}


def _written(name: str) -> tuple[tuple[object, ...], tuple[torch.Tensor, ...], object]:
    if name not in _WRITTEN:
        args, expected = _case(name)
        written = helion.kernel(
            getattr(kernels, name).fn,
            backend="cute",
            static_shapes=True,
            cute_region_fission=False,
        )
        _WRITTEN[name] = (args, expected, output_only(written, args))
    return _WRITTEN[name]


@pytest.mark.parametrize("name", ["center_columns", "scale_columns", "center_planes"])
@pytest.mark.parametrize("pid_type", ["flat", "persistent_blocked"])
def test_the_two_roots_store_what_the_loop_stores(name: str, pid_type: str) -> None:
    args, expected, one_loop = _written(name)
    kernel = getattr(kernels, name)
    code, two_roots = code_and_output(
        kernel,
        args,
        pid_type=pid_type,
        block_sizes=[2, 64, 8],
    )
    assert ("_helion_cute_launches = 2" in code) is (pid_type == "flat")
    if isinstance(two_roots, torch.Tensor):
        one_loop, two_roots = (one_loop,), (two_roots,)
    assert len(two_roots) == len(expected)
    for want, loop, got in zip(expected, one_loop, two_roots, strict=True):
        assert got.dtype == want.dtype
        for value in (loop, got):
            # (sums in another order than eager's; fp32 division is the
            # backend's form: a bf16 value may round the other way)
            torch.testing.assert_close(
                value.to(torch.float32),
                want.to(torch.float32),
                rtol=1e-2,
                atol=2e-2,
            )
    if name == "scale_columns":
        # A maximum has no order: the columns read back what the loop used.
        assert torch.equal(
            one_loop[0].view(torch.int16), two_roots[0].view(torch.int16)
        )
