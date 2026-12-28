"""The generated tcgen05 epilogue compiled for a GB300 on CPU.

No local GPU runs sm_103a code, so these tests compile the kernels of
``helion._testing.cute_epilogue`` without a JIT engine and read the cubin:
the frame ptxas reserved and the instructions that store the payload.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

from helion._compiler.cute import cutedsl_compat
from helion._compiler.cute import fragment_epilogue
from helion._testing import cute_epilogue
from helion._testing import cute_offline
from helion._testing import cute_row_reduction
from helion._testing import cute_sass
from helion.runtime.cute import sass_check

if TYPE_CHECKING:
    from pathlib import Path

    import helion

pytestmark = [pytest.mark.cpu_only, pytest.mark.slow]

OPS = cute_epilogue.operands()
# The Dist-MoE W13 epilogue as Dist writes it: a row mask on the caller's
# output, scaled, rounded and gated.
MASKED = (OPS.a, OPS.w, OPS.row_scale, OPS.post, OPS.edges, OPS.out, "scaled", "swiglu")
DIRECT = {"tcgen05_c_store_mode": "direct"}


def _global_stores(
    tmp_path: Path, kernel: helion.Kernel, args: tuple[object, ...]
) -> list[str]:
    """The global store instructions of ``kernel`` compiled for a GB300 with
    the register-direct store; its frame must be empty."""
    if cutedsl_compat.nvdisasm_path() is None:
        pytest.skip("nvdisasm is not installed")
    with cute_epilogue.gb300_render_target():
        code = kernel._bind_isolated(args).to_code(cute_epilogue.dense_config(**DIRECT))
    source = tmp_path / f"{kernel.name}.py"
    source.write_text(code)
    (cubin,) = cute_offline.offline_cubins(
        source,
        kernel.name,
        args,
        target=cute_epilogue.gb300_render_target,
        arch="sm_103a",
        num_sm=152,
    )
    frames = cute_sass.cubin_frame_sizes(cubin)
    assert any(kernel.name in function for function in frames)
    assert set(frames.values()) == {0}
    return [
        text
        for text in sass_check.instructions(sass_check.disassemble(cubin))
        if text.startswith("STG")
    ]


def _grouped_cubin(
    tmp_path: Path,
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: helion.Config,
) -> bytes:
    with cute_epilogue.gb300_render_target():
        code = kernel._bind_isolated(args).to_code(config)
    source = tmp_path / f"{kernel.name}.py"
    source.write_text(code)
    (cubin,) = cute_offline.offline_cubins(
        source,
        kernel.name,
        args,
        target=cute_epilogue.gb300_render_target,
        arch="sm_103a",
        num_sm=152,
    )
    return cubin


@pytest.mark.parametrize("factor, ab_stages", [(1, 8), (2, 6)])
def test_two_row_scans_stay_in_registers(
    tmp_path: Path, factor: int, ab_stages: int
) -> None:
    # The mean and the variance read the accumulator one after the other.
    # Unrolled, the two scans keep 128 columns of each group: 472 bytes of
    # stack for one group and 3824 for two.
    x = torch.empty([2816, 1664], dtype=torch.bfloat16)
    w = torch.empty([22, 128, 1664], dtype=torch.bfloat16)
    out = torch.empty([2816, 22, 128], dtype=torch.bfloat16)
    cubin = _grouped_cubin(
        tmp_path,
        cute_row_reduction.grouped_layer_norm,
        (x, w, out),
        cute_row_reduction.grouped_config(256, factor, ab_stages=ab_stages),
    )
    assert set(cute_sass.cubin_frame_sizes(cubin).values()) == {0}


# 6272 rows end with half a tile of 256.
@pytest.mark.parametrize("m", [6144, 6272])
def test_row_operand_loads_16_byte_packets(tmp_path: Path, m: int) -> None:
    # Every thread reads 32 columns of cos and sin per subtile as eight
    # packets each. With strides known only at the launch these were 32
    # loads of 4 bytes on the clipped tiles.
    if cutedsl_compat.nvdisasm_path() is None:
        pytest.skip("nvdisasm is not installed")
    x = torch.empty([m, 1152], dtype=torch.bfloat16)
    w = torch.empty([4, 64, 2, 1152], dtype=torch.bfloat16)
    cos, sin = torch.empty([m, 64]), torch.empty([m, 64])
    out = torch.empty([m, 4, 64, 2], dtype=torch.bfloat16)
    cubin = _grouped_cubin(
        tmp_path,
        cute_row_reduction.grouped_rotary,
        (x, w, cos, sin, out),
        cute_row_reduction.grouped_config(256, 2, ab_stages=6),
    )
    loads = [
        text.split()[0]
        for text in sass_check.instructions(sass_check.disassemble(cubin))
        if text.startswith("LDG.E")
    ]
    assert loads
    assert set(loads) == {"LDG.E.128"}


def test_masked_epilogue_stores_16_byte_packets(tmp_path: Path) -> None:
    stores = _global_stores(tmp_path, cute_epilogue.dist_caller, (*MASKED, "live"))
    # A thread stores its 64 output columns as eight 128-bit packets: no
    # element-wide global store is left.
    assert len(stores) == 8
    assert all(re.match(r"STG\.E(\.NA)?\.128 ", store) for store in stores)


def test_unmasked_compact_direct_store_writes_16_byte_packets(tmp_path: Path) -> None:
    stores = _global_stores(
        tmp_path,
        cute_epilogue.dist_fresh,
        (*MASKED[:5], "scaled", "swiglu", "arange", "none", 8),
    )
    assert len(stores) == 8
    assert all(re.match(r"STG\.E(\.NA)?\.128 ", store) for store in stores)


def test_output_at_an_odd_address_keeps_element_stores(tmp_path: Path) -> None:
    # The launcher compiles for the alignment of the pointers it is given.
    # An output two bytes off a 16-byte address has no aligned packets: the
    # same source stores it element by element.
    storage = torch.empty([OPS.out.numel() + 1], dtype=OPS.out.dtype)
    out = storage[1:].view(OPS.out.shape)
    assert out.data_ptr() % 16 == 2
    stores = _global_stores(
        tmp_path, cute_epilogue.dist_caller, (*MASKED[:5], out, *MASKED[6:], "live")
    )
    assert len(stores) == 64
    assert all(re.match(r"STG\.E(\.NA)?\.U16 ", store) for store in stores)


# The scopes of the row predicate today's layouts do not need (they prove a
# thread's registers lie in one row) compile too; without the alignment
# proof a packet is one element.
@pytest.mark.parametrize(
    ("facts", "width"),
    [(("subtile", 8), "128"), (("packet", 8), "128"), (("packet", 1), "U16")],
)
def test_other_mask_scopes_compile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    facts: tuple[str, int],
    width: str,
) -> None:
    monkeypatch.setattr(
        fragment_epilogue, "_destination_lane_facts", lambda ownership, itemsize: facts
    )
    stores = _global_stores(tmp_path, cute_epilogue.dist_caller, (*MASKED, "live"))
    assert len(stores) == 64 * 2 // (16 if width == "128" else 2)
    assert all(re.match(rf"STG\.E(\.NA)?\.{width} ", store) for store in stores)
