"""With the ROCm Triton config ``transposed_dot_loads``, a 2-D tile loaded in a
device loop whose one use is ``.T`` into ``hl.dot`` is loaded in the
transposed order (``triton.memory_ops._dot_operand_load_order``), so Triton
can copy it straight to LDS instead of transposing it in registers.  Every
other load renders exactly as it does without the option."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._testing import EXAMPLES_DIR
from helion._testing import cpu_render_target
from helion._testing import import_path
from helion._testing import patch_target_facts
from helion._testing import skipIfNotTriton
from helion._testing import skipIfRefEager
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

# Not TileIR, which shares the Triton tests: transposed_dot_loads is the
# Triton backend's.
triton_codegen = skipIfNotTriton("transposed_dot_loads is a Triton option")
generates_code = skipIfRefEager("Ref eager mode generates no code")


@helion.kernel(static_shapes=True)
def transposed_lhs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x.T @ y`` for ``x`` of shape [k, m]."""
    k, m = x.shape
    n = y.shape[1]
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_k, tile_m].T, y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def transposed_lhs_in_branch(
    x: torch.Tensor, y: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """``transposed_lhs`` with the dot in a branch of the K loop."""
    k, m = x.shape
    n = y.shape[1]
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            if flag[0] > 0:
                acc = hl.dot(x[tile_k, tile_m].T, y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def transposed_operand_also_summed(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The loaded tile also feeds a sum."""
    k, m = x.shape
    n = y.shape[1]
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            lhs = x[tile_k, tile_m]
            acc = hl.dot(lhs.T, y[tile_k, tile_n], acc=acc)
            acc = acc + lhs.sum(0).to(torch.float32)[:, None]
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def transposed_tile_added(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The transposed tile feeds an add, not the dot."""
    k, m = x.shape
    n = y.shape[1]
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            lhs = x[tile_k, tile_m].T + 1
            acc = hl.dot(lhs, y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def cast_transposed_rhs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x @ y.T`` for ``y`` of shape [n, k], cast after the transpose."""
    m, k = x.shape
    n = y.shape[0]
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            rhs = y[tile_n, tile_k].T.to(x.dtype)
            acc = hl.dot(x[tile_m, tile_k], rhs, acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def transposed_lhs_addmm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``transposed_lhs`` through ``torch.addmm`` instead of ``hl.dot``."""
    k, m = x.shape
    n = y.shape[1]
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_k, tile_m].T, y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def batched_transposed_rhs(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """``q @ k.transpose(1, 2)`` per batch, on 3-D tiles."""
    batch, m, d = q.shape
    n = k.shape[1]
    out = torch.empty([batch, m, n], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([batch, m]):
        q_tile = q[tile_b, tile_m, :]
        for tile_n in hl.tile(n):
            k_tile = k[tile_b, tile_n, :]
            qk = hl.dot(q_tile, k_tile.transpose(1, 2), out_dtype=torch.float32)
            out[tile_b, tile_m, tile_n] = qk
    return out


@helion.kernel(static_shapes=True)
def masked_transposed_lhs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``transposed_lhs`` loading ``x`` with an extra mask."""
    k, m = x.shape
    n = y.shape[1]
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            keep = (tile_k.index < k - 1)[:, None]
            lhs = hl.load(x, [tile_k, tile_m], extra_mask=keep)
            acc = hl.dot(lhs.T, y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def broadcast_transposed_lhs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``transposed_lhs`` for ``x`` of shape [k, 1], broadcast over m."""
    k = x.shape[0]
    m, n = y.shape[1], y.shape[1]
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_k, tile_m].T, y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def size_one_transposed_lhs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x[b].T @ y[b]`` per batch for ``x`` of shape [B, 1, 1]."""
    batch, _, n = y.shape
    out = torch.empty([batch, 1, n], dtype=torch.float32, device=x.device)
    for b in hl.grid(batch):
        for tile_n in hl.tile(n):
            out[b, :, tile_n] = hl.dot(
                x[b, :, :].T, y[b, :, tile_n], out_dtype=torch.float32
            )
    return out


@helion.kernel(static_shapes=True)
def single_column_transposed_lhs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``transposed_lhs`` with tiles of one column of ``x``."""
    k, m = x.shape
    n = y.shape[1]
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[1, 16]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_k, tile_m].T, y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def transposed_rhs_outside_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x @ y.T`` with all of K in one tile: the loads and the dot are in the
    grid body, outside any device loop."""
    m = x.shape[0]
    n = y.shape[0]
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        out[tile_m, tile_n] = hl.dot(x[tile_m, :], y[tile_n, :].T, acc=acc)
    return out


@contextlib.contextmanager
def target(*, hip: bool) -> Iterator[None]:
    """A CPU render for a ROCm (``hip``) or CUDA target.  The cached AMD
    architecture probes are patched too: run under the model with CUDA
    mocked away they would cache "no CDNA device" for the later tests of the
    process."""
    with (
        cpu_render_target(),
        patch_target_facts(
            capability=None if hip else (10, 0),
            num_sm=256 if hip else 148,
            is_hip=hip,
        ),
        patch("helion._compat._amd_base_arch", return_value=None),
        patch("helion._compat._is_amd_cdna", return_value=False),
    ):
        yield


def bind(
    kernel: helion.Kernel, args: tuple[object, ...], *, hip: bool = True
) -> BoundKernel:
    with target(hip=hip):
        return kernel._bind_isolated(args)


def to_code(bound: BoundKernel, config: helion.Config, *, hip: bool = True) -> str:
    with target(hip=hip):
        return bound.to_code(config)


def searched(bound: BoundKernel, *, hip: bool = True) -> bool:
    with target(hip=hip):
        return "transposed_dot_loads" in bound.config_spec._flat_fields()


def folded(*block_sizes: int) -> helion.Config:
    return helion.Config(block_sizes=[*block_sizes], transposed_dot_loads=True)


def loads(code: str) -> list[str]:
    return [line.strip() for line in code.splitlines() if "tl.load(" in line]


def empty(*size: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    # Only the generated code is checked, so the values do not matter.
    return torch.empty(*size, dtype=dtype)


@triton_codegen
@generates_code
def test_transposed_lhs_loads_in_dot_order() -> None:
    # 100 x 72 x 40 with 32/16/16 tiles: every load is masked, and the masks
    # move with the offsets.
    bound = bind(transposed_lhs, (empty(40, 100), empty(40, 72)))
    assert searched(bound)
    code = to_code(bound, folded(32, 16, 16))
    assert "tl.permute" not in code
    assert loads(code)[0] == (
        "load = tl.load(x + (indices_2[None, :] * 100 + indices_0[:, None] * 1), "
        "mask_2[None, :] & mask_0[:, None], other=0)"
    )
    assert "acc = tl.dot(tl.cast(load, tl.bfloat16), tl.cast(load_1," in code
    plain = to_code(bound, helion.Config(block_sizes=[32, 16, 16]))
    assert "permute = tl.permute(load, [1, 0])" in plain
    assert loads(plain)[0] == (
        "load = tl.load(x + (indices_2[:, None] * 100 + indices_0[None, :] * 1), "
        "mask_2[:, None] & mask_0[None, :], other=0)"
    )


@triton_codegen
@generates_code
def test_gdn_fwd_h_loads_k_in_dot_order() -> None:
    # The example this option is for: hl.dot(p_k.T, b_v, acc=b_h) with
    # p_k = k[i_b, t_i, i_h, :] (scalar, tile, scalar, full slice).
    gdn = import_path(EXAMPLES_DIR / "gdn_fwd_h.py")
    k = empty(1, 128, 2, 32)
    args = (
        k,
        k.clone(),
        empty(1, 128, 2, 64),
        empty(1, 128, 2, dtype=torch.float32),
        32,
    )
    bound = bind(gdn.helion_gdn_fwd_h, args)
    assert searched(bound)
    code = to_code(bound, folded(16))
    assert "tl.permute" not in code
    (p_k,) = [line for line in loads(code) if line.startswith("p_k = ")]
    assert p_k == (
        "p_k = tl.load(k + (indices_3[None, :] * 64 + symnode_1 * 32 + "
        "(0 + indices_4)[:, None] * 1), None)"
    )
    assert "tl.permute(p_k, [1, 0])" in to_code(bound, helion.Config(block_sizes=[16]))


@triton_codegen
@generates_code
def test_load_in_a_branch_of_a_device_loop_takes_the_order() -> None:
    args = (empty(64, 32), empty(64, 32), empty(1, dtype=torch.int32))
    bound = bind(transposed_lhs_in_branch, args)
    assert searched(bound)
    assert "tl.permute" not in to_code(bound, folded(16, 16, 16))


# Each case is a form the option has to leave as it is (the code with the
# option on equals the code without it), so each needs its own kernel or
# dtype: another use of the tile, a transpose that feeds something else, a
# cast between the transpose and the dot, an aten matmul, a 3-D tile, an
# extra mask, a broadcast dim, an all-size-1 tile, a tile of block size 1,
# fp32 and float8 tiles, and a load outside device loops.
_KEPT = [
    pytest.param(transposed_operand_also_summed, (empty(64, 32), empty(64, 32)), [16, 16, 16], False, id="other_use"),
    pytest.param(transposed_tile_added, (empty(64, 32), empty(64, 32)), [16, 16, 16], False, id="add"),
    pytest.param(cast_transposed_rhs, (empty(64, 32), empty(64, 32, dtype=torch.float16)), [16, 16, 16], False, id="cast"),
    pytest.param(transposed_lhs_addmm, (empty(64, 32), empty(64, 32)), [16, 16, 16], False, id="addmm"),
    pytest.param(batched_transposed_rhs, (empty(2, 64, 32), empty(2, 48, 32)), [2, 16, 16], False, id="3d"),
    pytest.param(masked_transposed_lhs, (empty(64, 32), empty(64, 32)), [16, 16, 16], False, id="extra_mask"),
    pytest.param(broadcast_transposed_lhs, (empty(64, 1), empty(64, 32)), [16, 16, 16], False, id="broadcast"),
    pytest.param(size_one_transposed_lhs, (empty(2, 1, 1), empty(2, 1, 32)), [16], False, id="all_size_1"),
    pytest.param(single_column_transposed_lhs, (empty(64, 32), empty(64, 32)), [16], True, id="block_size_1"),
    pytest.param(transposed_lhs, (empty(64, 32, dtype=torch.float32),) * 2, [16, 16, 16], False, id="fp32"),
    pytest.param(transposed_lhs, (empty(64, 32, dtype=torch.float8_e4m3fn),) * 2, [16, 16, 16], False, id="fp8"),
    pytest.param(transposed_rhs_outside_loop, (empty(64, 32), empty(48, 32)), [16, 16], False, id="outside_loop"),
]  # fmt: skip


@pytest.mark.parametrize(("kernel", "args", "block_sizes", "search"), _KEPT)
@triton_codegen
@generates_code
def test_other_loads_render_as_without_the_option(
    kernel: helion.Kernel,
    args: tuple[torch.Tensor, ...],
    block_sizes: list[int],
    search: bool,
) -> None:
    bound = bind(kernel, args)
    assert searched(bound) is search
    code = to_code(bound, folded(*block_sizes))
    assert "tl.permute(" in code
    assert code == to_code(bound, helion.Config(block_sizes=block_sizes))


@triton_codegen
@generates_code
def test_config_without_the_key_keeps_the_permute() -> None:
    # The search offers the option; a config that omits it (one saved before
    # it existed) loads and renders as before, and normalizes it to False.
    bound = bind(transposed_lhs, (empty(40, 100), empty(40, 72)))
    assert searched(bound)
    config = helion.Config(block_sizes=[32, 16, 16])
    with target(hip=True):
        normalized = bound.config_spec.normalized_config(config)
    assert normalized["transposed_dot_loads"] is False
    code = to_code(bound, config)
    assert "permute = tl.permute(load, [1, 0])" in code
    explicit = helion.Config(block_sizes=[32, 16, 16], transposed_dot_loads=False)
    assert code == to_code(bound, explicit)


@triton_codegen
@generates_code
def test_cuda_target_has_no_transposed_dot_loads() -> None:
    bound = bind(transposed_lhs, (empty(40, 100), empty(40, 72)), hip=False)
    assert not searched(bound, hip=False)
    with target(hip=False), pytest.raises(exc.InvalidConfig, match="transposed_dot"):
        bound.to_code(folded(32, 16, 16))
    code = to_code(bound, helion.Config(block_sizes=[32, 16, 16]), hip=False)
    assert "permute = tl.permute(load, [1, 0])" in code
