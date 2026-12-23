"""CPU codegen checks for column-major, shared-RHS products."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import wrapper_plans
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(static_shapes=True, autotune_effort="none")
def _combined(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = a.size()
    for i, j in hl.tile([m, b.size(1)]):
        x = hl.zeros([i, j], dtype=torch.float32)
        y = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(k):
            left = a[i, r]
            right = b[r, j]
            other = c[i, r]
            x = torch.addmm(x, left, right)
            y = torch.addmm(y, other, right)
        g = x.to(a.dtype).float()
        u = y.to(a.dtype).float()
        out[i, j] = (torch.relu(g) - u).to(out.dtype)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _direct(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for i, j in hl.tile([a.size(0), b.size(0)]):
        x = hl.zeros([i, j])
        y = hl.zeros([i, j])
        for r in hl.tile(a.size(1)):
            bt = b[j, r].T
            x = hl.dot(a[i, r], bt, x)
            y = hl.dot(c[i, r], bt, y)
        out[i, j] = (x + y).to(out.dtype)
    return out


def _args(
    n: int, dtype: torch.dtype = torch.bfloat16, *, k: int = 256
) -> tuple[torch.Tensor, ...]:
    m = 512
    weights = torch.empty(2 * m, k, dtype=dtype)
    b = torch.empty(n, k, dtype=dtype)
    out = torch.empty(n, m, dtype=dtype)
    return weights[::2], b.T, weights[1::2], out.T


def test_shared_rhs_codegen_and_replay() -> None:
    args = _args(64)
    with gb300_target():
        bound = _combined._bind_isolated(args)
        tc = bound.config_spec.tcgen05
        assert tc.search_enabled and tc.dual_b_count == 2 and not tc.swap_ab
        assert tc.matmul_block_ids == (1, 0, 2)
        assert bound.host_function.device_ir.grid_block_ids == [[0, 1]]
        seeds = bound.config_spec.compiler_seed_configs
        src = bound.to_triton_code(seeds[0])
        ab, d = wrapper_plans(src)
        assert "tma_atom_b2" in src
        assert (ab["m_size"], ab["n_size"]) == (64, 512)
        assert ab["lhs_tma_order"] == (1, 0)
        assert d["d_flat_view"] == {
            "rank": 2,
            "shape": [64, 512],
            "stride_dims": [1, 0],
            "min_sizes": [512, 64],
        }
        replay = helion.kernel(
            _combined.fn, static_shapes=True, autotune_effort="none", config=seeds[0]
        )._bind_isolated(args)
        assert wrapper_plans(replay.to_triton_code(seeds[0])) == [ab, d]

        multicast = next(s for s in seeds if s.get("tcgen05_cluster_n") == 2)
        src = bound.to_triton_code(multicast)
        assert "PersistentTileSchedulerParams(((64 + _BLOCK_SIZE_1" in src
        assert "tile_offset_1 < cutlass.Int32(64)" in src
        with pytest.raises(helion.exc.InvalidConfig):
            bound.to_triton_code(
                helion.Config(**{**multicast.config, "l2_groupings": [2]})
            )


def test_shared_rhs_transposed_tiles_and_destination() -> None:
    a, b, c, _out = _args(64, torch.float16)
    out = torch.empty((64, 528), dtype=a.dtype)[:, 8:-8].T
    with gb300_target():
        bound = _direct._bind_isolated((a, b.T, c, out))
        assert bound.config_spec.tcgen05.dual_b_count == 2
        src = bound.to_triton_code(bound.config_spec.compiler_seed_configs[0])
        ab, d = wrapper_plans(src)
        assert ab["dual_b"] and "lhs_tma_order" not in ab
        assert "d_flat_view" in d


def test_shared_rhs_layout_and_overlap() -> None:
    a, b, c, out = _args(64)
    alias = a.as_strided(out.shape, out.stride())
    with gb300_target():
        for args in (
            (a, b, c, out.contiguous()),
            (a, b, c, alias),
            (a, b.contiguous(), c, out),
            (a, b, c.contiguous(), out),
            (a, b, c, out[:, :32]),
        ):
            bound = _combined._bind_isolated(args)
            assert bound.config_spec.tcgen05.dual_b_count == 1
        for explicit in (
            helion.Config(block_sizes=[64, 32, 32]),
            helion.Config(block_sizes=[64, 32, 32], cute_mma_dag="warp"),
        ):
            bound = helion.kernel(
                _combined.fn, static_shapes=True, config=explicit
            )._bind_isolated((a, b, c, out))
            assert "tma_atom_b2" not in bound.to_triton_code(explicit)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _different_rhs(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    out: torch.Tensor,
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        x = hl.zeros([i, j])
        y = hl.zeros([i, j])
        for r in hl.tile(a.size(1)):
            x = torch.addmm(x, a[i, r], b[r, j])
            y = torch.addmm(y, c[i, r], d[r, j])
        out[i, j] = (x + y).to(out.dtype)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _reduce(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        x = hl.zeros([i, j])
        y = hl.zeros([i, j])
        for r in hl.tile(a.size(1)):
            right = b[r, j]
            x = torch.addmm(x, a[i, r], right)
            y = torch.addmm(y, c[i, r], right)
        out[i, j] = (x - y.sum(dim=1, keepdim=True)).to(out.dtype)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _side_store(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    out: torch.Tensor,
    other: torch.Tensor,
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        x = hl.zeros([i, j])
        y = hl.zeros([i, j])
        for r in hl.tile(a.size(1)):
            right = b[r, j]
            x = torch.addmm(x, a[i, r], right)
            y = torch.addmm(y, c[i, r], right)
        other[i, j] = y.to(other.dtype)
        out[i, j] = (x - y).to(out.dtype)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _offset(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([0, 1], [a.size(0), b.size(1) + 1]):
        x = hl.zeros([i, j])
        y = hl.zeros([i, j])
        for r in hl.tile(a.size(1)):
            right = b[r, j]
            x = torch.addmm(x, a[i, r], right)
            y = torch.addmm(y, c[i, r], right)
        out[i, j] = (x + y).to(out.dtype)


def test_shared_rhs_requires_common_input_and_single_pointwise_output() -> None:
    a, b, c, out = args = _args(64)
    with gb300_target():
        for bound in (
            _different_rhs._bind_isolated((a, b, c, b.clone(), out)),
            _reduce._bind_isolated(args),
            _offset._bind_isolated(args),
            _side_store._bind_isolated((*args, out.clone())),
            helion.kernel(_combined.fn, static_shapes=False)._bind_isolated(args),
        ):
            assert bound.config_spec.tcgen05.dual_b_count == 1


@pytest.mark.parametrize("n", [16, 13])
def test_shared_rhs_decode_store(n: int) -> None:
    args = _args(n)
    with gb300_target():
        bound = _combined._bind_isolated(args)
        tc = bound.config_spec.tcgen05
        assert tc.dual_b_count == 2 and tc.swap_ab
        assert tc.matmul_block_ids == (0, 1, 2)
        src = bound.to_triton_code(bound.config_spec.compiler_seed_configs[0])
        (ab,) = wrapper_plans(src)
        assert (ab["m_size"], ab["n_size"]) == (512, n)
        assert "tma_atom_a_m1" in src
        if n == 16:
            assert (
                "out[cutlass.Int32(tile_offset_0) + cutlass.Int32(_sw_rc[0]), " in src
            )
        else:
            assert "_sw_m < cutlass.Int32(13) and _sw_n < cutlass.Int32(512)" in src
            assert "out[_sw_n, _sw_m]" in src


def test_shared_rhs_ineligible_decode() -> None:
    with gb300_target():
        # K=264 is TMA aligned, but includes a partial 64-element K atom.
        for args in (_args(4), _args(16, k=264)):
            assert _combined._bind_isolated(args).config_spec.tcgen05.dual_b_count == 1
