"""Statements beside a collective-MMA matmul that read loads or other tensors.

At the default ``num_threads`` the collective path suppresses the root lane
loops, so the statements after the matmul run once per thread.  A load uniform
across the tile (``w[0]``, ``w[tile.id]``) is lowered and reads its element,
even though the root graph's first load shares the FX node name ``load`` with
the K loop's operand load.  A statement that needs the tile's per-element
coordinates keeps the kernel off the collective path, unless the matmul's
tcgen05 epilogue stores it: a copy of epilogue inputs at the output tile after
the K loop (``out2[tile_m, tile_n] = x[tile_m, tile_n] * 2``) walks the
epilogue's subtiles like the accumulator's own store
(test_cute_tcgen05_mixed_stores.py). One that reads only the index of the tile
is refused with ``BackendUnsupported`` rather than failing inside the CuTe DSL.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import default_cute_mma_support
from helion._testing import patch_cute_mma_support
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

_KERNEL = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}


@helion.kernel(**_KERNEL)
def _scalar_store(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, side: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        side[tile_m.id, tile_n.id] = w[1] * w[2] + 1.0
    return out


@helion.kernel(**_KERNEL)
def _scalar_atomic(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, side: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        hl.atomic_add(side, [tile_n.id], w[tile_m.id])
    return out


@helion.kernel(**_KERNEL)
def _tile_id_loads(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, side: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        side[tile_m.id, tile_n.id] = w[tile_m.id] * 2.0 + hl.load(w, [tile_n.id])
    return out


@helion.kernel(**_KERNEL)
def _tensor_loaded_before(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, side: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        early = x[tile_m, tile_n]
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        side[tile_m, tile_n] = early + 1.0
    return out


@helion.kernel(**_KERNEL)
def _row_store(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, side: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        side[tile_m, 0] = x[tile_m, 0] * 2.0
    return out


def _config(compute: str, block_sizes: list[int]) -> helion.Config:
    # No ``num_threads``, as in the default config: the collective path then
    # suppresses the root lane loops.
    return helion.Config(
        block_sizes=block_sizes,
        cute_collective_mma=True,
        cute_collective_compute=compute,
        cute_collective_copy="async_cached",
        cute_collective_stages=2,
    )


_SIDE: dict[str, tuple[object, Callable[..., torch.Tensor]]] = {
    "scalar_store": (
        _scalar_store,
        lambda w, tiles_m, tiles_n: torch.full(
            (tiles_m, tiles_n), float(w[1] * w[2] + 1.0), device=w.device
        ),
    ),
    "scalar_atomic": (
        _scalar_atomic,
        lambda w, tiles_m, tiles_n: w[:tiles_m].sum().expand(tiles_n),
    ),
    "tile_id_loads": (
        _tile_id_loads,
        lambda w, tiles_m, tiles_n: w[:tiles_m, None] * 2.0 + w[None, :tiles_n],
    ),
}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compute", ["warp", "tcgen05"])
@pytest.mark.parametrize("kernel_name", sorted(_SIDE))
def test_uniform_loads_beside_collective_matmul(compute: str, kernel_name: str) -> None:
    if compute == "tcgen05" and torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    kernel, side_reference = _SIDE[kernel_name]
    torch.manual_seed(0)
    w = torch.randn(16, device=DEVICE)
    # A full grid of tiles, and partial edge tiles in M, N and K.
    for (m, n, k), block_sizes in (
        ((256, 256, 512), [64, 64, 32]),
        ((200, 136, 96), [128, 64, 32]),
    ):
        a = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.float16)
        tiles_m = -(-m // block_sizes[0])
        tiles_n = -(-n // block_sizes[1])
        expected_side = side_reference(w, tiles_m, tiles_n)
        side = torch.zeros(expected_side.shape, device=DEVICE)
        args = (a, b, w, side)
        bound = kernel.bind(args)  # pyrefly: ignore [missing-attribute]
        config = _config(compute, block_sizes)
        assert "cute.gemm(" in bound.to_code(config)
        bound.set_config(config)
        out = bound(*args)
        torch.testing.assert_close(out, a.float() @ b.float(), atol=1e-1, rtol=1e-2)
        torch.testing.assert_close(side, expected_side)


@pytest.mark.cpu_only
@pytest.mark.parametrize("compute", [None, "warp", "tcgen05"])
@pytest.mark.parametrize("kernel", [_tensor_loaded_before, _row_store])
def test_a_store_that_loads_the_tile_keeps_the_thread_loops(
    compute: str | None, kernel: object
) -> None:
    # Beside a collective matmul the rest of the tile runs once per thread:
    #     side[tile_m, 0] = x[tile_m, 0] * 2.0
    # has no row to load there. Every such config was refused, also the
    # default. Now each thread computes and stores its own elements.
    args = (
        torch.empty((256, 512), dtype=torch.float16),
        torch.empty((512, 256), dtype=torch.float16),
        torch.empty((256, 256), dtype=torch.float32),
        torch.empty((256, 256), dtype=torch.float32),
    )
    with mock_cuda_unavailable(), cpu_target():
        bound = kernel._bind_isolated(args)  # pyrefly: ignore [missing-attribute]
        config = (
            bound.config_spec.default_config()
            if compute is None
            else _config(compute, [64, 64, 32])
        )
        code = bound.to_code(config)
    assert not bound.config_spec.tcgen05.search_enabled
    kernel_code = code[code.index("@cute.kernel") :]
    assert "cute.gemm(" not in kernel_code
    assert "tile_offset_0 + cutlass.Int32(cute.arch.thread_idx()[0])" in kernel_code


@helion.kernel(backend="cute", static_shapes=True)
def _batched_store_beside(
    a: torch.Tensor,
    b: torch.Tensor,
    scale: torch.Tensor,
    x: torch.Tensor,
    out: torch.Tensor,
    side: torch.Tensor,
    vector: hl.constexpr,
) -> None:
    for tile_z, tile_y, tile_x in hl.tile(list(out.shape)):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_k in hl.tile(a.size(2)):
            acc = torch.baddbmm(
                acc, a[tile_z, tile_y, tile_k], b[tile_z, tile_k, tile_x]
            )
        value = x[tile_z, tile_y, tile_x]
        if vector == "y":
            value = value * scale[tile_y].reshape([tile_y, 1])
        elif vector == "zy":
            value = value * x[tile_z, tile_y, 0].reshape([tile_z, tile_y, 1])
        out[tile_z, tile_y, tile_x] = torch.tanh(acc)
        side[tile_z, tile_y, tile_x] = value


@pytest.mark.cpu_only
@pytest.mark.parametrize("vector", ["none", "y", "zy"])
def test_the_default_of_a_batch_can_store_a_scaled_tile(vector: str) -> None:
    # The tcgen05 epilogue stores side[tile] = x[tile] along with tanh(acc). For
    # x[tile] * scale[tile_y] it has no element of scale to load. Code generation
    # refused every tcgen05 config of that kernel, and the default was one.
    args = (
        torch.empty(4, 128, 256, dtype=torch.bfloat16),
        torch.empty(4, 256, 512, dtype=torch.bfloat16),
        torch.empty(128),
        *(torch.empty(4, 128, 512) for _ in range(3)),
        vector,
    )
    with mock_cuda_unavailable(), cpu_target():
        bound = _batched_store_beside._bind_isolated(args)  # pyrefly: ignore [missing-attribute]
        code = bound.to_code(bound.config_spec.default_config())
    assert ("tcgen05" in code) is (vector == "none")


@helion.kernel(backend="cute", static_shapes=True)
def _residual_beside(
    a: torch.Tensor,
    b: torch.Tensor,
    r: torch.Tensor,
    scale: torch.Tensor,
    index: torch.Tensor,
    out: torch.Tensor,
    side: torch.Tensor,
    form: hl.constexpr,
) -> None:
    for tile_y, tile_x in hl.tile(list(out.shape)):
        acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_y, tile_k], b[tile_k, tile_x])
        value = r[tile_y, tile_x]
        out[tile_y, tile_x] = value + acc
        if form == "tile":
            side[tile_y, tile_x] = value * 0.5
        elif form == "size":
            side[tile_y.begin, tile_x.begin] = tile_y.block_size
        elif form == "vector":
            side[tile_y, tile_x] = value - scale[tile_x]
        else:
            row = index[tile_y].reshape([tile_y, 1])
            hl.atomic_add(side, [row, tile_x], acc)


@pytest.mark.cpu_only
@pytest.mark.parametrize("form", ["tile", "size", "vector", "scatter"])
def test_the_default_can_store_beside_a_product(form: str) -> None:
    # The epilogue stores r * 0.5 along with r + acc, and the code around the
    # pipeline can store the size of the tile. r - scale[tile_x], and an update
    # of the rows that index names, need the elements of the tile, which that
    # code does not have. Both refused every tcgen05 config, and the default
    # was one.
    args = (
        torch.empty(512, 256, dtype=torch.bfloat16),
        torch.empty(256, 512, dtype=torch.bfloat16),
        torch.empty(512, 512),
        torch.empty(512),
        torch.empty(512, dtype=torch.int64),
        torch.empty(512, 512),
        torch.empty(512, 512),
        form,
    )
    with mock_cuda_unavailable(), cpu_target():
        bound = _residual_beside._bind_isolated(args)  # pyrefly: ignore [missing-attribute]
        code = bound.to_code(bound.config_spec.default_config())
    assert ("tcgen05" in code) is (form in ("tile", "size"))


@helion.kernel(**_KERNEL, dot_precision="tf32")
def _doubled_in_place(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(list(out.shape)):
        acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_y, tile_k], b[tile_k, tile_x])
        out[tile_y, tile_x] = acc
        out[tile_y, tile_x] = out[tile_y, tile_x] * 2


@pytest.mark.cpu_only
@pytest.mark.parametrize("block_sizes", [None, [128, 64, 64]])
def test_a_tf32_product_that_is_read_back_keeps_the_thread_loops(
    block_sizes: list[int] | None,
) -> None:
    # tcgen05 can store acc, but not load it back. The tile [128, 64, 64] was
    # still sent to the tcgen05 code, without its settings:
    #
    #     KeyError: 'tcgen05_warp_spec_ab_load_warps'
    args = torch.empty(1024, 512), torch.empty(512, 1024), torch.empty(1024, 1024)
    support = default_cute_mma_support(tcgen05_tf32=True)
    with gb300_target(), patch_cute_mma_support(support), forbid_cuda_work():
        bound = _doubled_in_place._bind_isolated(args)  # pyrefly: ignore [missing-attribute]
        config = bound.config_spec.default_config()
        if block_sizes is not None:
            config = helion.Config(block_sizes=block_sizes)
        code = bound.to_code(config)
    assert "cute.gemm(" not in code


@helion.kernel(**_KERNEL)
def _one_element_beside(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, side: torch.Tensor
) -> None:
    for tile_z, tile_y, tile_x in hl.tile(list(out.shape)):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_k in hl.tile(a.size(2)):
            acc = torch.baddbmm(
                acc, a[tile_z, tile_y, tile_k], b[tile_z, tile_k, tile_x]
            )
        out[tile_z, tile_y, tile_x] = acc.to(out.dtype)
        side[tile_z.begin, tile_y.begin, tile_x.begin] = 1.0


@pytest.mark.cpu_only
@pytest.mark.parametrize("batch", [1, 8])
def test_a_large_product_can_store_one_element(batch: int) -> None:
    # The warps of a persistent launch walk the tiles in loops of their own, and
    # side would need another one, which hangs. The default was such a launch:
    #
    #     block_sizes=[256, 256, 64], pid_type="persistent_interleaved"
    #
    # and it was refused, as were the reference config and every seed.
    args = (
        torch.empty(batch, 4096, 1024, dtype=torch.bfloat16),
        torch.empty(batch, 1024, 4096, dtype=torch.bfloat16),
        torch.empty(batch, 4096, 4096, dtype=torch.bfloat16),
        torch.empty(batch, 4096, 4096),
    )
    with gb300_target(), forbid_cuda_work():
        bound = _one_element_beside._bind_isolated(args)  # pyrefly: ignore [missing-attribute]
        spec = bound.config_spec
        assert spec.allowed_pid_types == ("flat",)
        assert all(
            seed.config.get("pid_type", "flat") == "flat"
            for seed in spec.compiler_seed_configs
        )
        assert "tcgen05_acc_pipeline" in bound.to_code(spec.default_config())


@helion.kernel(**_KERNEL)
def _index_sum_in_a_branch(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, side: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        rows = hl.zeros([tile_m], dtype=torch.float32)
        if w[0] > 0:
            rows = rows + tile_m.index
        hl.atomic_add(side, [tile_m.id, tile_n.id], rows)
    return out


@helion.kernel(**_KERNEL)
def _index_sum_in_a_loop(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, side: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        rows = hl.zeros([tile_m], dtype=torch.float32)
        for _step in hl.grid(3):
            rows = rows + tile_m.index
        hl.atomic_add(side, [tile_m.id, tile_n.id], rows)
    return out


@helion.kernel(**_KERNEL)
def _unread_index_sum(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, side: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        rows = hl.zeros([tile_m], dtype=torch.float32)
        if w[0] > 0:
            rows = rows + tile_m.index
        side[tile_m.id, tile_n.id] = w[1] * w[2] + 1.0
    return out


def _carried_side_args() -> tuple[torch.Tensor, ...]:
    return (
        torch.empty((256, 512), dtype=torch.float16),
        torch.empty((512, 256), dtype=torch.float16),
        torch.empty((16,), dtype=torch.float32),
        torch.empty((256, 256), dtype=torch.float32),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("compute", [None, "warp", "tcgen05"])
@pytest.mark.parametrize("kernel", [_index_sum_in_a_branch, _index_sum_in_a_loop])
def test_a_carried_per_element_value_keeps_the_thread_loops(
    compute: str | None, kernel: object
) -> None:
    # The branch or loop binds the sum of the tile's coordinates under a
    # name that nothing reads; the rename gives it the name the atomic
    # reads.  Its statement is no dead leftover of the generic lowering, and
    # beside a collective matmul there is no coordinate for it.
    with mock_cuda_unavailable(), cpu_target():
        bound = kernel._bind_isolated(  # pyrefly: ignore [missing-attribute]
            _carried_side_args()
        )
        code = bound.to_code(
            bound.config_spec.default_config()
            if compute is None
            else _config(compute, [64, 64, 32])
        )
    kernel_code = code[code.index("@cute.kernel") :]
    assert "cute.gemm(" not in kernel_code
    assert "atomic_add" in kernel_code or "atomicrmw" in kernel_code


@pytest.mark.cpu_only
@pytest.mark.parametrize("compute", ["warp", "tcgen05"])
def test_an_unread_carried_value_beside_collective_matmul_is_dropped(
    compute: str,
) -> None:
    # Nothing but the branch's own snapshots reads the sum: it goes, with
    # the coordinate it read, and the kernel compiles.
    with mock_cuda_unavailable(), cpu_target():
        bound = _unread_index_sum._bind_isolated(  # pyrefly: ignore [missing-attribute]
            _carried_side_args()
        )
        code = bound.to_code(_config(compute, [64, 64, 32]))
    kernel = code[code.index("@cute.kernel") :]
    assert "cute.gemm(" in kernel
    assert "indices_0" not in kernel
