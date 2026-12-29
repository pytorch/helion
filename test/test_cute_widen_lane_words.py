"""bf16 lanes that feed packed fp32 pairs, widened from their packet's 32-bit
words.

``helion/_compiler/cute/widen_lane_words.py`` (the pass, and why every lane
keeps its bits).

CPU: the pass on AST snippets (which packets load as words, what keeps a
packet on its 16-bit carriers) and renders of a two-sweep row kernel whose
register cache then holds the widened lanes.  GPU (``cuda``): that kernel
against itself with the pass switched off, bit for bit, on rows with every
bf16 exponent, the NaNs, the infinities, the subnormals and both zeros.
"""

from __future__ import annotations

import ast
import textwrap
from unittest import mock

import pytest
import torch

import helion
from helion._compiler.cute import widen_lane_words
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

WORDS = "cutlass.Uint32.mlir_type"
CARRIERS = "cutlass.Uint16.mlir_type"


def _run(source: str, *, capability: tuple[int, int] | None = (10, 0)) -> str:
    body = ast.parse(textwrap.dedent(source)).body
    body = widen_lane_words.widen_lane_words(body, target_device_capability=capability)
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _same(source: str) -> str:
    return ast.unparse(ast.parse(textwrap.dedent(source)))


# --------------------------------------------------------------------------
# The pass on AST snippets
# --------------------------------------------------------------------------

_PAIRS = """\
packet = cute.arch.load(ptr, ir.VectorType.get([4], cutlass.Uint16.mlir_type), level1_eviction_priority='evict_first')
for v_pair in cutlass.range_constexpr(2):
    load = cutlass.Uint16(packet[2 * v_pair]).bitcast(cutlass.BFloat16)
    x = cutlass.Float32(load)
    load_b = cutlass.Uint16(packet[2 * v_pair + 1]).bitcast(cutlass.BFloat16)
    x_b = cutlass.Float32(load_b)
    y, y_b = cute.arch.fma_packed_f32x2((cutlass.Float32(x), cutlass.Float32(x_b)), (s, s), (b, b))
    vals.append(cutlass.BFloat16(y))
    vals.append(cutlass.BFloat16(y_b))
"""


def test_a_packet_read_by_packed_pairs_loads_as_words() -> None:
    expected = """\
        packet = cute.arch.load(ptr, ir.VectorType.get([2], cutlass.Uint32.mlir_type), level1_eviction_priority='evict_first')
        for v_pair in cutlass.range_constexpr(2):
            load = (cutlass.Uint32(packet[v_pair]) << cutlass.Uint32(16)).bitcast(cutlass.Float32)
            x = cutlass.Float32(load)
            load_b = (cutlass.Uint32(packet[v_pair]) & cutlass.Uint32(4294901760)).bitcast(cutlass.Float32)
            x_b = cutlass.Float32(load_b)
            y, y_b = cute.arch.fma_packed_f32x2((cutlass.Float32(x), cutlass.Float32(x_b)), (s, s), (b, b))
            vals.append(cutlass.BFloat16(y))
            vals.append(cutlass.BFloat16(y_b))
        """
    assert _run(_PAIRS) == _same(expected)


@pytest.mark.parametrize("capability", [(9, 0), None], ids=["sm90", "unknown_target"])
def test_targets_without_packed_fp32_keep_their_carriers(
    capability: tuple[int, int] | None,
) -> None:
    assert _run(_PAIRS, capability=capability) == _same(_PAIRS)


def test_masked_lanes_and_a_register_cache_hold_the_widened_lanes() -> None:
    # The first sweep stores its packet's lanes for the second
    # (``fuse_two_pass_loads``): the cache then holds fp32 lanes in the same
    # slots, and a masked-off lane is the fp32 zero the bf16 one widened to.
    source = """\
        cache = cute.make_rmem_tensor(8, cutlass.Uint16)
        for offset in range(0, 8, 4):
            packet = _cute_load_l2_evict_last_8b(ptr if ok else anchor, ir.VectorType.get([4], cutlass.Uint16.mlir_type))
            cache[offset // 4 * 4 + 0] = packet[0]
            cache[offset // 4 * 4 + 1] = packet[1]
            cache[offset // 4 * 4 + 2] = packet[2]
            cache[offset // 4 * 4 + 3] = packet[3]
            for v_pair in cutlass.range_constexpr(2):
                load = cutlass.Uint16(packet[2 * v_pair]).bitcast(cutlass.BFloat16) if ok else cutlass.BFloat16(0)
                load_b = cutlass.Uint16(packet[2 * v_pair + 1]).bitcast(cutlass.BFloat16) if ok else cutlass.BFloat16(0)
                p, p_b = cute.arch.mul_packed_f32x2((cutlass.Float32(load), cutlass.Float32(load_b)), (s, s))
                acc = cute.arch.fmax(acc, p, nan=True)
                acc = cute.arch.fmax(acc, p_b, nan=True)
        for offset in range(0, 8, 4):
            for v_pair in cutlass.range_constexpr(2):
                again = cutlass.Uint16(cache[offset // 4 * 4 + 2 * v_pair]).bitcast(cutlass.BFloat16) if ok else cutlass.BFloat16(0)
                x = cutlass.Float32(again)
                again_b = cutlass.Uint16(cache[offset // 4 * 4 + (2 * v_pair + 1)]).bitcast(cutlass.BFloat16)
                x_b = cutlass.Float32(again_b)
                e_pa, e_pb, e_sa, e_sb = _cute_exp_f32x2_parts(cutlass.Float32(x), cutlass.Float32(x_b))
        """
    expected = """\
        cache = cute.make_rmem_tensor(8, cutlass.Float32)
        for offset in range(0, 8, 4):
            packet = _cute_load_l2_evict_last_8b(ptr if ok else anchor, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
            cache[offset // 4 * 4 + 0] = (cutlass.Uint32(packet[0]) << cutlass.Uint32(16)).bitcast(cutlass.Float32)
            cache[offset // 4 * 4 + 1] = (cutlass.Uint32(packet[0]) & cutlass.Uint32(4294901760)).bitcast(cutlass.Float32)
            cache[offset // 4 * 4 + 2] = (cutlass.Uint32(packet[1]) << cutlass.Uint32(16)).bitcast(cutlass.Float32)
            cache[offset // 4 * 4 + 3] = (cutlass.Uint32(packet[1]) & cutlass.Uint32(4294901760)).bitcast(cutlass.Float32)
            for v_pair in cutlass.range_constexpr(2):
                load = (cutlass.Uint32(packet[v_pair]) << cutlass.Uint32(16)).bitcast(cutlass.Float32) if ok else cutlass.Float32(0)
                load_b = (cutlass.Uint32(packet[v_pair]) & cutlass.Uint32(4294901760)).bitcast(cutlass.Float32) if ok else cutlass.Float32(0)
                p, p_b = cute.arch.mul_packed_f32x2((cutlass.Float32(load), cutlass.Float32(load_b)), (s, s))
                acc = cute.arch.fmax(acc, p, nan=True)
                acc = cute.arch.fmax(acc, p_b, nan=True)
        for offset in range(0, 8, 4):
            for v_pair in cutlass.range_constexpr(2):
                again = cutlass.Float32(cache[offset // 4 * 4 + 2 * v_pair]) if ok else cutlass.Float32(0)
                x = cutlass.Float32(again)
                again_b = cutlass.Float32(cache[offset // 4 * 4 + (2 * v_pair + 1)])
                x_b = cutlass.Float32(again_b)
                e_pa, e_pb, e_sa, e_sb = _cute_exp_f32x2_parts(cutlass.Float32(x), cutlass.Float32(x_b))
        """
    assert _run(source) == _same(expected)


def test_a_predicated_packet_loads_as_words() -> None:
    source = _PAIRS.replace(
        "cute.arch.load(ptr, ir.VectorType.get([4], cutlass.Uint16.mlir_type), "
        "level1_eviction_priority='evict_first')",
        "_cute_load_v16b_if(ptr, ok, ir.VectorType.get([8], cutlass.Uint16.mlir_type), 'evict_last')",
    )
    code = _run(source)
    assert (
        "_cute_load_v16b_if(ptr, ok, ir.VectorType.get([4], cutlass.Uint32.mlir_type), 'evict_last')"
        in code
    ), code
    assert CARRIERS not in code and "BFloat16)" not in code.split("fma_packed")[0]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A scalar sum reads the bf16 half of a register directly.
        (
            "    x = cutlass.Float32(load)\n",
            "    x = cutlass.Float32(load)\n    t = cutlass.Float32(load) + c\n",
        ),
        # The widened lane has a reader that is no packed pair.
        (
            "    vals.append(cutlass.BFloat16(y))\n",
            "    vals.append(cutlass.BFloat16(y))\n    acc = cute.arch.fmax(acc, x, nan=True)\n",
        ),
        # The bf16 lane itself is read.
        (
            "    vals.append(cutlass.BFloat16(y))\n",
            "    vals.append(cutlass.BFloat16(y))\n    raw.append(load_b)\n",
        ),
        # The packet is read whole.
        (
            "for v_pair in",
            "top = _cute_half_packet_extremum_f32(packet, 4, cutlass.BFloat16, 'max')\nfor v_pair in",
        ),
        # The lanes are not spelled as the halves of a word.
        ("packet[2 * v_pair + 1]", "packet[v_pair + 2]"),
        # Half-precision lanes of another format widen by a conversion.
        ("bitcast(cutlass.BFloat16)", "bitcast(cutlass.Float16)"),
        # One word: a packet of two lanes keeps its form.
        ("get([4], cutlass.Uint16", "get([2], cutlass.Uint16"),
        # A lane bound twice.
        (
            "    x = cutlass.Float32(load)\n",
            "    x = cutlass.Float32(load)\n    load = cutlass.Uint16(packet[2 * v_pair]).bitcast(cutlass.BFloat16)\n",
        ),
        # A constant lane past the packet.
        ("packet[2 * v_pair]", "packet[4]"),
    ],
    ids=[
        "scalar_sum",
        "other_reader",
        "bf16_reader",
        "whole_packet",
        "odd_spelling",
        "fp16",
        "one_word",
        "rebound_lane",
        "lane_out_of_range",
    ],
)
def test_a_packet_with_any_other_reader_keeps_its_carriers(old: str, new: str) -> None:
    assert _PAIRS.count(old) >= 1
    source = _PAIRS.replace(old, new)
    assert _run(source) == _same(source)


_CACHED = """\
cache = cute.make_rmem_tensor(4, cutlass.Uint16)
packet = cute.arch.load(ptr, ir.VectorType.get([4], cutlass.Uint16.mlir_type))
cache[0] = packet[0]
cache[1] = packet[1]
cache[2] = packet[2]
cache[3] = packet[3]
for v_pair in cutlass.range_constexpr(2):
    load = cutlass.Uint16(packet[2 * v_pair]).bitcast(cutlass.BFloat16)
    load_b = cutlass.Uint16(packet[2 * v_pair + 1]).bitcast(cutlass.BFloat16)
    p, p_b = cute.arch.mul_packed_f32x2((cutlass.Float32(load), cutlass.Float32(load_b)), (s, s))
for v_pair in cutlass.range_constexpr(2):
    again = cutlass.Uint16(cache[2 * v_pair]).bitcast(cutlass.BFloat16)
    again_b = cutlass.Uint16(cache[2 * v_pair + 1]).bitcast(cutlass.BFloat16)
    q, q_b = cute.arch.mul_packed_f32x2((cutlass.Float32(again), cutlass.Float32(again_b)), (s, s))
"""


def test_a_cached_packet_is_rewritten_with_its_cache() -> None:
    code = _run(_CACHED)
    assert CARRIERS not in code and "cutlass.Uint16)" not in code, code
    assert "cache = cute.make_rmem_tensor(4, cutlass.Float32)" in code


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A cache lane feeds a scalar sum: the cache keeps 16-bit lanes, and
        # so does the packet that fills it.
        (
            "    again = cutlass.Uint16(cache[2 * v_pair]).bitcast(cutlass.BFloat16)\n",
            (
                "    again = cutlass.Uint16(cache[2 * v_pair]).bitcast(cutlass.BFloat16)\n"
                "    t = cutlass.Float32(again) + c\n"
            ),
        ),
        # Something else is stored into the cache.
        ("cache[3] = packet[3]\n", "cache[3] = other\n"),
        # The cache is read whole.
        ("for v_pair in", "sink(cache)\nfor v_pair in"),
        # The cache is allocated twice.
        (
            "packet = cute.arch.load",
            "cache = cute.make_rmem_tensor(4, cutlass.Uint16)\npacket = cute.arch.load",
        ),
    ],
    ids=["cache_scalar_sum", "foreign_store", "whole_cache", "two_allocations"],
)
def test_a_cache_with_any_other_use_keeps_the_packets_that_fill_it(
    old: str, new: str
) -> None:
    assert _CACHED.count(old) >= 1
    source = _CACHED.replace(old, new, 1)
    assert _run(source) == _same(source)


def test_only_the_packets_that_qualify_are_rewritten() -> None:
    # Two packets in one loop: the lanes of the second feed a scalar sum.
    source = _PAIRS + textwrap.dedent(
        """\
        other = cute.arch.load(ptr2, ir.VectorType.get([4], cutlass.Uint16.mlir_type))
        for v_pair in cutlass.range_constexpr(2):
            raw = cutlass.Uint16(other[2 * v_pair]).bitcast(cutlass.BFloat16)
            t = cutlass.Float32(raw) + c
        """
    )
    code = _run(source)
    assert "packet = cute.arch.load(ptr, ir.VectorType.get([2], cutlass.Uint32" in code
    assert "other = cute.arch.load(ptr2, ir.VectorType.get([4], cutlass.Uint16" in code
    assert "cutlass.Uint16(other[2 * v_pair]).bitcast(cutlass.BFloat16)" in code


def test_a_vector_type_node_that_two_loads_share_changes_for_one() -> None:
    # A pass that copies a load shallowly leaves both holding one operand.
    source = _PAIRS + textwrap.dedent(
        """\
        other = cute.arch.load(ptr2, ir.VectorType.get([4], cutlass.Uint16.mlir_type))
        for v_pair in cutlass.range_constexpr(2):
            raw = cutlass.Uint16(other[2 * v_pair]).bitcast(cutlass.BFloat16)
            t = cutlass.Float32(raw) + c
        """
    )
    body = ast.parse(source).body
    packet, other = (
        stmt.value
        for stmt in body
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call)
    )
    other.args[1] = packet.args[1]
    body = widen_lane_words.widen_lane_words(body, target_device_capability=(10, 0))
    code = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert "packet = cute.arch.load(ptr, ir.VectorType.get([2], cutlass.Uint32" in code
    assert "other = cute.arch.load(ptr2, ir.VectorType.get([4], cutlass.Uint16" in code


# --------------------------------------------------------------------------
# Renders
# --------------------------------------------------------------------------


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_row_stats(
    x: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The maximum of each row of ``x * 0.125 + bias`` and the sum of the
    exponentials of its distances to that maximum: two sweeps of two bf16
    operands whose lanes feed a packed fma."""
    rows, _cols = x.shape
    peaks = torch.empty([rows], dtype=torch.float32, device=x.device)
    totals = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile in hl.tile(rows):
        y = x[tile, :].to(torch.float32) * 0.125 + bias[tile, :].to(torch.float32)
        peak = torch.amax(y, dim=-1)
        peaks[tile] = peak
        totals[tile] = torch.sum(torch.exp(y - peak[:, None]), dim=-1)
    return peaks, totals


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = (x[tile].to(torch.float32) * 0.125 + y[tile].to(torch.float32)).to(
            x.dtype
        )
    return out


# Tile lanes of 16-byte and 8-byte packets, plain and with L2 cache hints
# (the hinted loads are helpers that return the words they load).
_POINTWISE = {
    "plain16": {"num_threads": [128], "cute_vector_widths": [8]},
    "hinted16": {
        "num_threads": [128],
        "cute_vector_widths": [8],
        "load_eviction_policies": ["l2_last", "l1_l2_last"],
    },
    "plain8": {"num_threads": [256], "cute_vector_widths": [4]},
}

_ROW_STATS = {
    "block_sizes": [2],
    "num_threads": [2, 16],
    "cute_vector_widths": [4],
    "reduction_loops": [256],
    "cute_reduction_reloads": ["register"],
}


def _stats_args(device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(64, 1024, dtype=torch.bfloat16, device=device),
        torch.empty(64, 1024, dtype=torch.bfloat16, device=device),
    )


def _config(paired: bool = True) -> helion.Config:
    return helion.Config(**_ROW_STATS, cute_pair_lane_math=paired)


def _render(config: helion.Config) -> str:
    with mock_cuda_unavailable(), forbid_native_compile():
        return cpu_bind(_scaled_row_stats, _stats_args()).to_code(config)


@pytest.mark.parametrize("name", list(_POINTWISE))
def test_tile_lanes_load_as_words(name: str) -> None:
    config = helion.Config(
        block_sizes=[1024], cute_pair_lane_math=True, **_POINTWISE[name]
    )
    with mock_cuda_unavailable(), forbid_native_compile():
        args = (torch.empty(1000, dtype=torch.bfloat16),) * 2
        code = cpu_bind(_scaled_sum, args).to_code(config)
    assert code.count(WORDS) == 2 and CARRIERS not in code, code
    if name == "hinted16":
        assert "_cute_load_l2_evict_last(" in code
        assert "_cute_load_l1_l2_evict_last(" in code


def test_a_two_sweep_kernel_caches_the_widened_lanes() -> None:
    code = _render(_config())
    assert "cute.arch.fma_packed_f32x2(" in code
    # Both operands' packets load as words, and both caches hold fp32 lanes.
    assert code.count(WORDS) == 2 and CARRIERS not in code, code
    assert code.count("cute.make_rmem_tensor(") == 2
    assert code.count(", cutlass.Float32)\n") >= 2
    assert ".bitcast(cutlass.BFloat16)" not in code
    assert "& cutlass.Uint32(0xFFFF0000)" in code or "4294901760" in code
    # Without the pairs the packets keep their 16-bit carriers.
    plain = _render(_config(paired=False))
    assert WORDS not in plain and plain.count(CARRIERS) == 2


# --------------------------------------------------------------------------
# GPU: against the pass switched off, bit for bit
# --------------------------------------------------------------------------


def _bf16_rows() -> tuple[torch.Tensor, torch.Tensor]:
    """Rows holding every bf16 bit pattern (each exponent with every
    significand and sign: the NaNs with their payloads, the infinities, the
    subnormals and both zeros), and rows of random values."""
    patterns = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
    every = patterns.view(torch.bfloat16).reshape(64, 1024)
    generator = torch.Generator().manual_seed(0)
    bias = (torch.randn(64, 1024, generator=generator) * 4).to(torch.bfloat16)
    bias[::2] = every.flip(0)[::2]
    return every, bias


def _outputs(
    kernel: helion.Kernel,
    args: tuple[torch.Tensor, ...],
    config: helion.Config,
    *,
    widen: bool,
) -> list[torch.Tensor]:
    """``kernel``'s outputs at ``config`` with the pass on or switched off
    (word packets in the code only with it on)."""

    def unchanged(body: list[ast.stmt], **_: object) -> list[ast.stmt]:
        return body

    with mock.patch.object(
        widen_lane_words,
        "widen_lane_words",
        widen_lane_words.widen_lane_words if widen else unchanged,
    ):
        bound = kernel._bind_isolated(args)
        assert (WORDS in bound.to_code(config)) is widen
        result = bound.compile_config(config)(*args)
    return list(result) if isinstance(result, tuple) else [result]


def _assert_same_bits(left: list[torch.Tensor], right: list[torch.Tensor]) -> None:
    for a, b in zip(left, right, strict=True):
        assert a.dtype == b.dtype
        bits = torch.int32 if a.dtype == torch.float32 else torch.int16
        assert torch.equal(a.view(bits), b.view(bits))


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_cuda_widened_lanes_match_the_converted_lanes_bit_for_bit() -> None:
    x, bias = _bf16_rows()
    args = (x.to(DEVICE), bias.to(DEVICE))
    widened = _outputs(_scaled_row_stats, args, _config(), widen=True)
    plain = _outputs(_scaled_row_stats, args, _config(), widen=False)
    _assert_same_bits(widened, plain)
    # The rows reach NaN and infinite results as well as finite ones.
    peaks = plain[0]
    assert torch.isnan(peaks).any() and torch.isfinite(peaks).any()


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize("name", list(_POINTWISE))
def test_cuda_widened_tile_lanes_match_bit_for_bit(name: str) -> None:
    # 65000 elements: the last tile is partial, and its last packets read
    # the anchor under their guard.
    x, bias = _bf16_rows()
    args = (x.reshape(-1)[:65000].to(DEVICE), bias.reshape(-1)[:65000].to(DEVICE))
    config = helion.Config(
        block_sizes=[1024], cute_pair_lane_math=True, **_POINTWISE[name]
    )
    widened = _outputs(_scaled_sum, args, config, widen=True)
    plain = _outputs(_scaled_sum, args, config, widen=False)
    _assert_same_bits(widened, plain)
    (out,) = plain
    assert torch.isnan(out).any() and torch.isinf(out).any()
