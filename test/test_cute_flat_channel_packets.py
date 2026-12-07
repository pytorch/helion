"""Per-channel operands of a flat tile, read at ``flat % C``, as packets.

A channels-last tensor read through a flat tile over its ``[N * H * W, C]``
view de-linearizes the tile index into ``flat // C`` and ``flat % C`` (CuTe's
truncating ``%`` of a nonnegative index), and a BatchNorm's per-channel mean,
rstd, weight and bias are read at ``flat % C``.  When the vector lane base is
a proven multiple of V and nonnegative, and ``C`` is a multiple of V,
``lane_invariant_division`` rewrites the remainder to ``base % C + lane`` and
the affine vectorizer loads V consecutive channels of each operand as
packets, as Triton's AxisInfo vectorizes ``tl.load(w + x0 % C)``.  A shifted
channel (``(c + 3) % C``), a channel count that is no multiple of V, an
operand whose base or stride rules out the packet, and a tile with a tail
keep the scalar loads.  CPU code generation; the ``cuda`` tests run the
kernels.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

cutlass = pytest.importorskip("cutlass")

# Code-generation checks on CPU; the tests that run a kernel are ``cuda``.
pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _normalize(
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
) -> None:
    for tile_y, tile_x in hl.tile([x.size(0), x.size(1)]):
        v = x[tile_y, tile_x].to(torch.float32)
        y = (v - mean[tile_x]) * rstd[tile_x] * w[tile_x] + b[tile_x]
        out[tile_y, tile_x] = torch.relu(y).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _shifted_scale(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    c = x.size(1)
    for tile_y, tile_x in hl.tile([x.size(0), c]):
        v = x[tile_y, tile_x].to(torch.float32)
        out[tile_y, tile_x] = (v * w[(tile_x.index + 3) % c]).to(out.dtype)


# A flat tile of 4096 elements, 128 threads of four 8-element vectors each.
_CONFIG = {
    "block_sizes": [128, 32],
    "flatten_loops": [True],
    "num_threads": [8, 16],
    "cute_vector_widths": [1, 8],
}


@pytest.fixture
def cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


def _code(kernel: helion.Kernel, args: tuple[object, ...], **options: object) -> str:
    bound = cpu_bind(kernel, args)
    config = bound.config_spec.normalized_config(
        helion.Config.from_dict({**_CONFIG, **options})
    )
    with patch(
        "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
        return_value=232448,
    ):
        return bound.to_code(config)


def _normalize_args(
    rows: int,
    channels: int,
    *,
    operand_dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, ...]:
    x = torch.randn(rows, channels, device=device).to(torch.bfloat16)
    operands = [
        torch.randn(channels, device=device).to(operand_dtype) for _ in range(4)
    ]
    operands[1] = operands[1].abs() + 0.5
    return (x, *operands, torch.empty_like(x))


def _packets(code: str) -> int:
    return len(
        re.findall(
            r"^\s*_helion_affine_load_* = cute\.arch\.load\(", code, re.MULTILINE
        )
    )


def _scalar_operand_loads(code: str, names: tuple[str, ...]) -> int:
    return sum(
        len(re.findall(rf"\({name}\.iterator \+ [^\n]*\)\.load\(\)", code))
        for name in names
    )


_OPERANDS = ("mean", "rstd", "w", "b")


def test_per_channel_operands_load_as_packets(cpu_only: None) -> None:
    # (``cute_pair_lane_math`` off: one lane, and its index, per V-loop body)
    code = _code(_normalize, _normalize_args(4096, 32), cute_pair_lane_math=False)
    # Two 4-wide fp32 packets per operand and vector, at the base's channel.
    assert _packets(code) == 8, code
    assert code.count("ir.VectorType.get([4], cutlass.Uint32.mlir_type)") == 8
    assert "indices_1 = lane_base_0_1 % 32 + vec_lane_0_1" in code
    assert _scalar_operand_loads(code, _OPERANDS) == 0, code


def test_half_operands_load_one_packet_each(cpu_only: None) -> None:
    code = _code(_normalize, _normalize_args(4096, 32, operand_dtype=torch.bfloat16))
    assert _packets(code) == 4, code
    assert _scalar_operand_loads(code, _OPERANDS) == 0, code


@pytest.mark.parametrize(("width", "packets"), [(8, 0), (4, 4)])
def test_a_channel_count_off_the_width_keeps_scalar_loads(
    cpu_only: None, width: int, packets: int
) -> None:
    """36 channels: an 8-wide vector may wrap around a multiple of 36, a
    4-wide one cannot."""
    code = _code(_normalize, _normalize_args(4096, 36), cute_vector_widths=[1, width])
    assert _packets(code) == packets, code
    assert (_scalar_operand_loads(code, _OPERANDS) == 0) is bool(packets), code


def test_a_shifted_channel_keeps_scalar_loads(cpu_only: None) -> None:
    """``(c + 3) % C``: its lane base is 3 past a multiple of 8, so a vector
    can wrap around the channel count."""
    x = torch.randn(4096, 32).to(torch.bfloat16)
    code = _code(_shifted_scale, (x, torch.randn(32), torch.empty_like(x)))
    assert _packets(code) == 0, code
    assert _scalar_operand_loads(code, ("w",)) == 1, code


@pytest.mark.parametrize("layout", ["offset", "strided"])
def test_an_operand_off_the_packet_layout_keeps_scalar_loads(
    cpu_only: None, layout: str
) -> None:
    x, mean, rstd, w, b, out = _normalize_args(4096, 32)
    # A base one element past a 16-byte boundary, or every other element.
    mean = torch.randn(33)[1:] if layout == "offset" else torch.randn(64)[::2]
    code = _code(_normalize, (x, mean, rstd, w, b, out))
    assert _packets(code) == 0, code
    assert _scalar_operand_loads(code, ("mean",)) == 1, code


def test_a_tile_with_a_tail_keeps_scalar_loads(cpu_only: None) -> None:
    """4100 x 32 elements leave a partial tile: the vector path would need a
    run-time guard, and both sides of it would append to the lane-packet
    store's compile-time list."""
    code = _code(_normalize, _normalize_args(4100, 32))
    assert _packets(code) == 0, code


@pytest.mark.parametrize(
    ("policy", "keyword"),
    [("last", "level1_eviction_priority='evict_last'"), ("streaming", "cop='cs'")],
)
def test_packets_keep_the_element_loads_l1_hint(
    cpu_only: None, policy: str, keyword: str
) -> None:
    """An L1 priority or the streaming operator on the operands' load slots
    (``cute.arch.load(ptr, T, <hint>)`` element loads) rides on each packet;
    an operand without one loads plain packets."""
    code = _code(
        _normalize,
        _normalize_args(4096, 32),
        load_eviction_policies=["", policy, policy, "", ""],
    )
    packets = re.findall(r"_helion_affine_load_* = (cute\.arch\.load\(.*)", code)
    assert len(packets) == 8, code
    hinted = [packet for packet in packets if keyword in packet]
    assert len(hinted) == 4, packets
    assert all(
        packet.split("(", 1)[1].startswith(("mean.", "rstd.")) for packet in hinted
    )
    assert _scalar_operand_loads(code, _OPERANDS) == 0, code


def test_packets_beside_an_l2_hinted_input_packet(cpu_only: None) -> None:
    """The input's packet loads through an L2-policy helper, whose vector
    the lanes read as they read a plain packet's: the operands still load
    as packets."""
    code = _code(
        _normalize,
        _normalize_args(4096, 32),
        load_eviction_policies=["l1_l2_first", "", "", "", ""],
    )
    assert "_cute_load_l1_l2_evict_first(x.iterator" in code, code
    assert _packets(code) == 8, code
    assert _scalar_operand_loads(code, _OPERANDS) == 0, code


def test_the_lane_unroll_issues_the_packets_first(cpu_only: None) -> None:
    """The packets replace element loads the live-packet bound never
    counted, so the loads-first unroll still takes all four lanes: the x
    packet and the eight operand packets of every lane load first."""
    code = _code(_normalize, _normalize_args(4096, 32), cute_lane_unroll=4)
    assert "_lane_unroll_loads_8 = []" in code, code
    assert "_lane_unroll_loads_1.append(_helion_affine_load)" in code, code
    load_phase = code.split("_lane_unroll_loads_8 = []", 1)[1].split(
        "for lane_0_1 in cutlass.range_constexpr(4):"
    )[1]
    assert load_phase.count("cute.arch.load(") == 9, load_phase


_GPU_CASES = {
    # name: (kernel, rows, channels, width)
    "packets": (_normalize, 4096, 32, 8),
    "channels_off_the_width": (_normalize, 4096, 36, 8),
    "four_wide_packets": (_normalize, 4096, 36, 4),
    "shifted_channel": (_shifted_scale, 4096, 32, 8),
    "tail": (_normalize, 4100, 32, 8),
}


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
@pytest.mark.parametrize("case", list(_GPU_CASES))
def test_packets_match_scalar_loads_bitwise(case: str) -> None:
    """Each case's vector config against its scalar config (vector width 1),
    bitwise, and against eager."""
    kernel, rows, channels, width = _GPU_CASES[case]
    torch.manual_seed(0)
    if kernel is _shifted_scale:
        x = torch.randn(rows, channels, device=DEVICE).to(torch.bfloat16)
        w = torch.randn(channels, device=DEVICE)
        args: tuple[torch.Tensor, ...] = (x, w, torch.empty_like(x))
        shifted = (torch.arange(channels, device=DEVICE) + 3) % channels
        expected = (x.float() * w[shifted]).to(torch.bfloat16)
    else:
        args = _normalize_args(rows, channels, device=DEVICE)
        x, mean, rstd, w, b, _ = args
        expected = torch.relu((x.float() - mean) * rstd * w + b).to(torch.bfloat16)
    outputs = []
    for widths in ([1, width], [1, 1]):
        out = torch.full_like(args[-1], float("nan"))
        bound = kernel.bind((*args[:-1], out))
        bound.set_config(helion.Config(**{**_CONFIG, "cute_vector_widths": widths}))
        bound(*args[:-1], out)
        outputs.append(out)
    assert torch.equal(outputs[0], outputs[1])
    torch.testing.assert_close(outputs[0], expected, atol=1e-2, rtol=1.6e-2)
