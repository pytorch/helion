from __future__ import annotations

import re
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch import Tensor

import helion
from helion._compiler.cute import fragment_mma_dot
from helion._compiler.cute.pdl_release import SPREAD_PAD_NAME
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
# Source checks bind on CPU and run in the CPU lane; the tests that launch
# kernels are marked ``cuda``.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def gemv(w: Tensor, x: Tensor) -> Tensor:
    """``w @ x`` as the scalar dot fallback: one row tile, a K loop, N = 1."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = hl.dot(w[tile_m, tile_k], x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gemv_scaled(w: Tensor, x: Tensor) -> Tensor:
    """A computed row operand: the element loop is not the plain fold."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = hl.dot(w[tile_m, tile_k] * 2, x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gather_gemv(w: Tensor, idx: Tensor, x: Tensor) -> Tensor:
    """examples/gather_gemv.py: a gathered row index and ``acc +=``."""
    B, S, _ = w.size()
    N = idx.size(0)
    w_view = w.view(B * S, S)
    x2 = x.view(S, 1)
    out = torch.empty([N * S, 1], dtype=x.dtype, device=x.device)
    for tile in hl.tile(N * S):
        acc = hl.zeros([tile, 1], dtype=torch.float32)
        idx_gather = idx[tile.index // S]
        for tile_k in hl.tile(S):
            gathered = w_view[idx_gather * S + tile.index % S, tile_k]
            acc += hl.dot(gathered, x2[tile_k, :])
        out[tile, :] = acc
    return out.view(N, S)


def gemv_bytes(w: Tensor, x: Tensor) -> Tensor:
    """``w @ x`` for one-byte weights, converted in the kernel."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = hl.dot(w[tile_m, tile_k].to(x.dtype), x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gather_gemv_bytes(w: Tensor, idx: Tensor, x: Tensor) -> Tensor:
    """examples/gather_gemv.py on one-byte weights: the gathered tile is
    converted in the kernel."""
    B, S, _ = w.size()
    N = idx.size(0)
    w_view = w.view(B * S, S)
    x2 = x.view(S, 1)
    out = torch.empty([N * S, 1], dtype=x.dtype, device=x.device)
    for tile in hl.tile(N * S):
        acc = hl.zeros([tile, 1], dtype=torch.float32)
        idx_gather = idx[tile.index // S]
        for tile_k in hl.tile(S):
            gathered = w_view[idx_gather * S + tile.index % S, tile_k].to(x.dtype)
            acc += hl.dot(gathered, x2[tile_k, :])
        out[tile, :] = acc
    return out.view(N, S)


def _fragment_config(**extra: Any) -> helion.Config:
    return helion.Config(
        block_sizes=[16, 1024],
        num_threads=[8, 4],
        cute_vector_widths=[1, 16],
        cute_lane_layouts=["strided", "strided"],
        cute_dot_fragment_mma=True,
        **extra,
    )


def _cpu_code(
    fn: Callable[..., object],
    args: tuple[object, ...],
    config: helion.Config,
    **settings: Any,
) -> str:
    with (
        mock_cuda_unavailable(),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden")),
    ):
        kernel = helion.kernel(
            fn,
            backend="cute",
            static_shapes=True,
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
            **settings,
        )
        bound = cpu_bind(kernel, args)
        return bound.to_code(config)


def _cpu_spec(
    fn: Callable[..., object],
    args: tuple[object, ...],
    capability: tuple[int, int] = (10, 0),
    **settings: Any,
) -> Any:
    with mock_cuda_unavailable():
        kernel = helion.kernel(
            fn,
            backend="cute",
            static_shapes=True,
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
            **settings,
        )
        return cpu_bind(kernel, args, capability=capability).config_spec


@pytest.mark.parametrize(
    ("dtype", "helper"),
    [(torch.float16, "_cute_mma_f16"), (torch.bfloat16, "_cute_mma_bf16")],
)
def test_gemv_dot_runs_on_mma_fragments(dtype: torch.dtype, helper: str) -> None:
    code = _cpu_code(
        gemv,
        (torch.empty(256, 4096, dtype=dtype), torch.empty(4096, dtype=dtype)),
        _fragment_config(),
    )
    # Four m16n8k16 instructions per 32-byte packet, no shuffle reduction,
    # no per-element converts.
    assert code.count(f"{helper}(") == 4
    assert "_cute_grouped_reduce_warp(" not in code
    assert "warp_reduction" not in code
    assert "bitcast(cutlass.Float16)" not in code
    assert "bitcast(cutlass.BFloat16)" not in code
    # The row packets are read as 8 words; the vector chunk (1024 elements,
    # 2 KB) is staged in shared memory once per K chunk (one 32-byte packet
    # per lane and step: 2 steps, 2 shared stores each) and read back as two
    # 16-byte shared loads per packet.
    assert "ir.VectorType.get([8], cutlass.Uint32.mlir_type)" in code
    # The stage is aligned to the 16 bytes of its shared loads and stores.
    assert "cute.arch.alloc_smem(cutlass.Uint32, 512, alignment=16)" in code
    assert code.count("_cute_sts_v4_b32(") == 4
    assert code.count("_cute_lds_v4_b32(") == 2
    assert code.count("cute.arch.sync_warp()") == 2
    # The lanes are permuted into the fragment layout: row group
    # ``lane // 4``, K quarter ``lane % 4``.
    assert (
        "(cutlass.Int32(cute.arch.thread_idx()[0]) + "
        "cutlass.Int32(cute.arch.thread_idx()[1]) * 8) // 4" in code
    )
    assert (
        "(cutlass.Int32(cute.arch.thread_idx()[0]) + "
        "cutlass.Int32(cute.arch.thread_idx()[1]) * 8) % 4" in code
    )


def test_gathered_row_operand_takes_the_fragments() -> None:
    code = _cpu_code(
        gather_gemv,
        (
            torch.empty(8, 2048, 2048, dtype=torch.float16),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2048, dtype=torch.float16),
        ),
        _fragment_config(),
    )
    assert code.count("_cute_mma_f16(") == 4
    assert "_cute_grouped_reduce_warp(" not in code
    # The row-bounds mask moves from the elements to the packet words.
    assert code.count("else _fmma_zero") == 8


def test_stage_is_aligned_beside_the_pdl_spread_pad() -> None:
    # ``cute_pdl_spread`` pads the kernel's shared memory by an odd byte
    # count, and the compiler lays the stage out behind the pad: aligned to
    # its words only, the stage's 16-byte packets faulted there.
    code = _cpu_code(
        gemv,
        (
            torch.empty(256, 4096, dtype=torch.float16),
            torch.empty(4096, dtype=torch.float16),
        ),
        _fragment_config(cute_pdl=True, cute_pdl_spread=True),
    )
    pad = re.search(
        rf"{SPREAD_PAD_NAME} = cute\.arch\.alloc_smem\(cutlass\.Uint8, (\d+), ", code
    )
    assert pad is not None
    assert int(pad.group(1)) % 16
    assert "cute.arch.alloc_smem(cutlass.Uint32, 512, alignment=16)" in code


def test_stage_starts_at_the_chunk_under_64_bit_indices() -> None:
    """The stage is addressed from the chunk's offset: the lane base of lane
    0 and K thread 0, whatever type the index arithmetic casts the thread
    index to.  With 64-bit indices (a tensor of 2**31 elements or more) the
    offset kept the K thread, so every thread read the stage from a base of
    its own and the dot took the wrong vector elements."""
    args = (
        torch.empty(256, 4096, dtype=torch.float16),
        torch.empty(4096, dtype=torch.float16),
    )
    code = _cpu_code(gemv, args, _fragment_config(), index_dtype=torch.int64)
    assert "_cute_mma_f16(" in code
    (offset,) = [
        line.strip() for line in code.splitlines() if "_fmma_xs_off = " in line
    ]
    assert offset == (
        "_fmma_xs_off = tile_offset_1 + (cutlass.Int32(0) * 4 + cutlass.Int64(0)) * 16"
    )


def test_short_chunk_keeps_the_vector_in_registers() -> None:
    config = _fragment_config()
    config.config["block_sizes"] = [16, 256]
    code = _cpu_code(
        gemv,
        (
            torch.empty(256, 4096, dtype=torch.float16),
            torch.empty(4096, dtype=torch.float16),
        ),
        config,
    )
    # 256 elements are 16 packets: not a whole 32-lane fill step, so the
    # vector packet stays a register load and no shared memory is used.
    assert code.count("_cute_mma_f16(") == 4
    assert "alloc_smem" not in code
    assert "_cute_lds_v4_b32(" not in code
    assert code.count("ir.VectorType.get([8], cutlass.Uint32.mlir_type)") == 2


def test_k_tail_lifts_the_element_bound_to_the_packet() -> None:
    code = _cpu_code(
        gemv,
        (
            torch.empty(250, 4000, dtype=torch.float16),
            torch.empty(4000, dtype=torch.float16),
        ),
        _fragment_config(),
    )
    # 4000 is 250 whole packets: the element loop's ``mask_1 = index < 4000``
    # becomes the lane-base bound on the row words, and the staged vector
    # packets a tail chunk clamps are stored as zeros (8 words x 2 steps).
    assert code.count("_cute_mma_f16(") == 4
    assert "mask_1" not in code
    assert code.count("if mask_0 and lane_base_1 < 4000 else _fmma_zero") == 8
    assert code.count("else cutlass.Uint32(0)") == 16


def test_k_not_whole_packets_regenerates_knob_off() -> None:
    code = _cpu_code(
        gemv,
        (
            torch.empty(250, 4008, dtype=torch.float16),
            torch.empty(4008, dtype=torch.float16),
        ),
        _fragment_config(),
    )
    # 4008 elements end inside a packet: the element-level bound cannot be
    # lifted, so the kernel keeps the scalar fallback.
    assert "_cute_mma_f16(" not in code
    assert "_cute_grouped_reduce_warp(" in code


def test_computed_row_operand_regenerates_knob_off() -> None:
    code = _cpu_code(
        gemv_scaled,
        (
            torch.empty(256, 4096, dtype=torch.float16),
            torch.empty(4096, dtype=torch.float16),
        ),
        _fragment_config(),
    )
    # The element loop scales the operand first: not the plain fold, so the
    # kernel is generated again with the knob off and keeps the shuffle sum.
    assert "_cute_mma_f16(" not in code
    assert "_cute_grouped_reduce_warp(" in code


def test_knob_needs_the_fragment_thread_layout() -> None:
    with mock_cuda_unavailable():
        kernel = helion.kernel(gemv, backend="cute", static_shapes=True)
        bound = cpu_bind(
            kernel,
            (
                torch.empty(256, 4096, dtype=torch.float16),
                torch.empty(4096, dtype=torch.float16),
            ),
        )
        spec = bound.config_spec
    assert spec.normalized_config(_fragment_config()).config["cute_dot_fragment_mma"]
    # Other thread counts, 8-byte packets and fp32 operands cannot take it.
    off = _fragment_config()
    off.config["num_threads"] = [1, 32]
    assert not spec.normalized_config(off).config["cute_dot_fragment_mma"]
    off = _fragment_config()
    off.config["cute_vector_widths"] = [1, 4]
    assert not spec.normalized_config(off).config["cute_dot_fragment_mma"]


def test_fp32_dot_has_no_fragment_knob() -> None:
    with mock_cuda_unavailable():
        kernel = helion.kernel(gemv, backend="cute", static_shapes=True)
        bound = cpu_bind(
            kernel,
            (
                torch.empty(256, 4096, dtype=torch.float32),
                torch.empty(4096, dtype=torch.float32),
            ),
        )
        spec = bound.config_spec
    with pytest.raises(helion.exc.InvalidConfig):
        spec.normalized_config(_fragment_config())
    assert "cute_dot_fragment_mma" not in spec._flat_fields()


def _needs_capability(major: int, minor: int, what: str) -> pytest.MarkDecorator:
    """Skip without a CUDA device of compute capability ``major.minor``."""
    return pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() < (major, minor),
        reason=f"{what} needs compute capability {major}.{minor}",
    )


_needs_mma = _needs_capability(8, 0, "mma.sync m16n8k16")
# A K packet of 16 half-precision elements is 32 bytes, which a tile lane
# loads from sm_100 on; below it the operands stay on scalar loads and the
# kernel is generated again without the knob.
_needs_32_byte_packets = _needs_capability(10, 0, "a 32-byte tile packet")


def _fragment_case(rows: int, k: int, chunk: int, width: int, unroll: int) -> object:
    """A case of ``test_gemv_fragments_match_torch``, gated on what its K
    packets of ``width`` half-precision elements need."""
    marks = [_needs_32_byte_packets] if width > 8 else []
    return pytest.param(rows, k, chunk, width, unroll, marks=marks)


def _byte_rows_config(width: int) -> helion.Config:
    """Two rows per CTA and 64 threads per row, ``width`` bytes per packet."""
    return helion.Config(
        block_sizes=[2, 1024],
        num_threads=[2, 64],
        cute_vector_widths=[1, width],
        cute_lane_layouts=["blocked", "strided"],
    )


@pytest.mark.parametrize("dtype", [torch.int8, torch.bool], ids=str)
def test_sixteen_byte_rows_load_predicated_words(dtype: torch.dtype) -> None:
    """A 16-byte packet of one-byte weights is four 32-bit words, loaded
    under the packet's guard (here the row tile's mask and the bound of the
    K tail): where the guard fails the bytes read as zero, so the lanes take
    no select.  An 8-byte packet keeps its packed integer, the load from an
    anchor and one select per byte."""
    args = (
        torch.empty(250, 4000, dtype=dtype),
        torch.empty(4000, dtype=torch.bfloat16),
    )
    code = _cpu_code(gemv_bytes, args, _byte_rows_config(16))
    assert code.count("_cute_load_v16b_if(w.iterator") == 1
    assert (
        "mask_0 and lane_base_1 < 4000, "
        "ir.VectorType.get([4], cutlass.Uint32.mlir_type))" in code
    )
    byte = "cutlass.Uint8(cutlass.Uint32(_tile_unroll_vec_1_0[vec_lane_1 // 4]) >> 8 * (vec_lane_1 % 4) & 255)"
    lane = {
        torch.int8: f"load = {byte}.bitcast(cutlass.Int8)\n",
        torch.bool: f"load = {byte} != cutlass.Uint8(0)\n",
    }[dtype]
    assert lane in code
    packed = _cpu_code(gemv_bytes, args, _byte_rows_config(8))
    assert "_cute_load_v8b_if(" not in packed
    assert "lane_base_1 < 4000 else w.iterator" in packed
    assert ", cutlass.Uint64)" in packed
    zero = {torch.int8: "cutlass.Int8(0)", torch.bool: "cutlass.Boolean(0)"}[dtype]
    assert f"if mask_0 and mask_1 else {zero}" in packed


def test_an_unversioned_aot_bundle_loads_byte_rows_one_by_one() -> None:
    """An unversioned AOT bundle launches a binding's code for inputs at any
    base residue, and the word packet needs its address aligned: there a
    config of 16 bytes on a one-byte lane loads a byte at a time, as it did
    before the word packet."""
    args = (
        torch.empty(250, 4000, dtype=torch.int8),
        torch.empty(4000, dtype=torch.bfloat16),
    )
    code = _cpu_code(
        gemv_bytes, args, _byte_rows_config(16), autotune_cache="AOTAutotuneCache"
    )
    assert "_cute_load_v16b_if(" not in code
    assert "cute.arch.load(w.iterator" not in code
    assert "cutlass.Uint32.mlir_type" not in code
    assert "(w.iterator + " in code and ".load() if " in code


def gemv_of_listed_bytes(w: Tensor, idx: Tensor, x: Tensor) -> Tensor:
    """``w[idx] @ x`` for one-byte weights and an index list padded with the
    table's row count: the row load masks the padding off itself.  K is
    specialized, so its packets are proved with dynamic shapes too."""
    M = w.size(0)
    K = hl.specialize(w.size(1))
    N = idx.size(0)
    x2 = x.view(K, 1)
    out = torch.empty([N, 1], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(N):
        acc = hl.zeros([tile_n, 1], dtype=torch.float32)
        rows = idx[tile_n]
        listed = (rows < M)[:, None]
        for tile_k in hl.tile(K):
            gathered = hl.load(w, [rows, tile_k], extra_mask=listed)
            acc = hl.dot(gathered.to(x.dtype), x2[tile_k, :], acc=acc)
        out[tile_n, :] = acc
    return out.view(N)


@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize("rows", [300, 0])
def test_word_packets_under_an_extra_mask_read_no_empty_table(
    rows: int, static_shapes: bool
) -> None:
    """Under an ``extra_mask`` a word packet loads predicated: where its mask
    fails it reads nothing, so it needs no element of the table to read in
    their place, with static shapes or dynamic ones.  A table without rows
    takes no packet at all (with dynamic shapes it binds apart): its bytes
    load one by one, each behind its predicate."""
    with mock_cuda_unavailable():
        kernel = helion.kernel(
            gemv_of_listed_bytes,
            backend="cute",
            static_shapes=static_shapes,
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        bound = cpu_bind(
            kernel,
            (
                torch.empty(rows, 4096, dtype=torch.int8),
                torch.zeros(256, dtype=torch.int32),
                torch.empty(4096, dtype=torch.bfloat16),
            ),
        )
        code = bound.to_code(
            helion.Config(
                block_sizes=[2, 1024], num_threads=[1, 64], cute_vector_widths=[1, 16]
            )
        )
    assert "cute.arch.load(w.iterator" not in code
    assert code.count("_cute_load_v16b_if(w.iterator") == int(rows > 0)
    byte_loads = [
        line
        for line in code.splitlines()
        if "(w.iterator" in line and ".load()" in line
    ]
    assert len(byte_loads) == int(rows == 0)


def test_gathered_byte_rows_load_predicated_words() -> None:
    """The bound of a gathered row predicates the 16-byte packet: no select
    of the address against an anchor, and none per byte."""
    S = 4096
    code = _cpu_code(
        gather_gemv_bytes,
        (
            torch.empty(8, S, S, dtype=torch.int8),
            torch.empty(2, dtype=torch.int64),
            torch.empty(S, dtype=torch.bfloat16),
        ),
        helion.Config(
            block_sizes=[16, S],
            num_threads=[1, 128],
            cute_vector_widths=[1, 16],
            cute_lane_layouts=["blocked", "strided"],
        ),
    )
    assert code.count("_cute_load_v16b_if(w_view.iterator") == 1
    assert (
        f"cutlass.Int32(v_7) < {8 * S}, "
        "ir.VectorType.get([4], cutlass.Uint32.mlir_type))" in code
    )
    assert "else cutlass.Int8(0)" not in code
    assert "else w_view.iterator" not in code


_BYTE_ROW_FRAGMENTS = [
    (torch.float16, "_cute_signed_bytes_to_f16_words", "_cute_mma_f16"),
    (torch.bfloat16, "_cute_signed_bytes_to_bf16_words", "_cute_mma_bf16"),
]


@pytest.mark.parametrize(("dtype", "convert", "mma"), _BYTE_ROW_FRAGMENTS, ids=str)
def test_signed_byte_rows_take_the_fragments(
    dtype: torch.dtype, convert: str, mma: str
) -> None:
    """A row of signed bytes that the kernel converts to the vector's dtype
    (``w[m, k].to(x.dtype)``) feeds the fragments through the exact packed
    conversion of its packet's four words: no byte is extracted, converted
    or multiplied on its own.  The packet keeps its predicated load (the row
    tile's mask and the bound of the K tail), whose zeros convert to zero."""
    args = (
        torch.empty(250, 4000, dtype=torch.int8),
        torch.empty(4000, dtype=dtype),
    )
    code = _cpu_code(gemv_bytes, args, _fragment_config())
    assert code.count("_cute_load_v16b_if(w.iterator") == 1
    assert (
        "mask_0 and lane_base_1 < 4000, "
        "ir.VectorType.get([4], cutlass.Uint32.mlir_type))" in code
    )
    for word in range(4):
        assert (
            f"_fmma_a{2 * word}, _fmma_a{2 * word + 1} = "
            f"{convert}(cutlass.Uint32(_tile_unroll_vec_1_0[{word}]))" in code
        )
    assert code.count(f" = {mma}(") == 4
    assert ".bitcast(cutlass.Int8)" not in code
    assert "_cute_grouped_reduce_warp(" not in code
    # The vector chunk is staged as for 16-bit rows: 1024 elements, 2 KB.
    assert "alloc_smem(cutlass.Uint32, 512, alignment=16)" in code


def test_gathered_signed_byte_rows_take_the_fragments() -> None:
    """examples/gather_gemv.py on one-byte weights: the gathered row's bound
    predicates the packet, and the packet feeds the fragments."""
    S = 4096
    args = (
        torch.empty(8, S, S, dtype=torch.int8),
        torch.zeros(2, dtype=torch.int64),
        torch.empty(S, dtype=torch.bfloat16),
    )
    code = _cpu_code(gather_gemv_bytes, args, _fragment_config())
    assert code.count("_cute_load_v16b_if(w_view.iterator") == 1
    assert code.count(" = _cute_signed_bytes_to_bf16_words(") == 4
    assert code.count(" = _cute_mma_bf16(") == 4
    assert "_cute_grouped_reduce_warp(" not in code


def test_bool_rows_keep_the_scalar_dot() -> None:
    """Only signed bytes have the packed conversion: the knob is inert for a
    bool row, whose dot stays the scalar fallback."""
    args = (
        torch.empty(250, 4000, dtype=torch.bool),
        torch.empty(4000, dtype=torch.bfloat16),
    )
    code = _cpu_code(gemv_bytes, args, _fragment_config())
    assert "_cute_mma_" not in code
    assert "_cute_grouped_reduce_warp(" in code
    spec = _cpu_spec(gemv_bytes, args)
    assert not spec.normalized_config(_fragment_config()).config[
        "cute_dot_fragment_mma"
    ]


def test_byte_rows_on_fragments_need_16_byte_packets() -> None:
    """A byte row's packet is the four words of 16 bytes: an 8-byte packet (a
    packed integer) leaves the knob inert, where 16-bit rows take it."""
    args = (
        torch.empty(250, 4000, dtype=torch.int8),
        torch.empty(4000, dtype=torch.bfloat16),
    )
    spec = _cpu_spec(gemv_bytes, args)
    assert spec.normalized_config(_fragment_config()).config["cute_dot_fragment_mma"]
    narrow = _fragment_config()
    narrow.config["cute_vector_widths"] = [1, 8]
    assert not spec.normalized_config(narrow).config["cute_dot_fragment_mma"]


def test_byte_rows_need_the_packed_conversion_of_the_target() -> None:
    """The packed conversion to BF16 subtracts with ``sub.bf16x2``: a target
    below the capability its row names keeps the scalar dot."""
    args = (
        torch.empty(250, 4000, dtype=torch.int8),
        torch.empty(4000, dtype=torch.bfloat16),
    )
    convert, minimum = fragment_mma_dot._BYTE_ROW_CONVERSIONS["cutlass.BFloat16"]
    assert minimum == (9, 0)
    with patch.dict(
        fragment_mma_dot._BYTE_ROW_CONVERSIONS,
        {"cutlass.BFloat16": (convert, (10, 1))},
    ):
        code = _cpu_code(gemv_bytes, args, _fragment_config())
    assert "_cute_mma_" not in code
    assert "_cute_grouped_reduce_warp(" in code


def test_byte_rows_keep_the_scalar_dot_in_an_unversioned_aot_bundle() -> None:
    """The fragments read a byte row 16 bytes at aligned addresses, and an
    unversioned AOT bundle launches a binding's code for inputs at any base
    residue: there the knob is neither offered nor seeded for such rows and
    is inert in a config, which ran the scalar dot before.  A cache that
    takes the binding later finds its search laid out
    (``ConfigSpec.unversioned_aot_owner``): the knob stays offered and is
    inert in a config.  Rows of the vector's dtype keep what they had."""
    half = torch.empty(4000, dtype=torch.bfloat16)
    bundle = {"autotune_cache": "AOTAutotuneCache"}
    key = "cute_dot_fragment_mma"
    spec = _cpu_spec(gemv_bytes, (torch.empty(250, 4000, dtype=torch.int8), half))
    assert spec.normalized_config(_fragment_config()).config[key]
    spec.unversioned_aot_owner = True
    assert _offers(spec, key)
    assert not spec.normalized_config(_fragment_config()).config[key]
    spec = _cpu_spec(
        gemv_bytes, (torch.empty(250, 4000, dtype=torch.int8), half), **bundle
    )
    assert spec.unversioned_aot_bundle
    assert not _offers(spec, key)
    assert not spec.normalized_config(_fragment_config()).config[key]
    spec = _cpu_spec(
        gemv, (torch.empty(250, 4000, dtype=torch.bfloat16), half), **bundle
    )
    assert _offers(spec, key)
    assert spec.normalized_config(_fragment_config()).config[key]


def _offers(spec: Any, key: str) -> bool:
    """Whether the search has ``key``, and a compiler seed turns it on."""
    offered = key in spec._flat_fields()
    seeded = any(seed.config.get(key) is True for seed in spec.compiler_seed_configs)
    assert offered or not seeded
    return offered


def test_fragment_seeds_hint_the_live_lhs() -> None:
    def with_bias(w: Tensor, x: Tensor, bias: Tensor) -> Tensor:
        m, k = w.size()
        x2 = x.view(k, 1)
        out = torch.empty([m, 1], dtype=x.dtype, device=x.device)
        for tm in hl.tile(m):
            acc = hl.zeros([tm, 1], dtype=torch.float32)
            for tk in hl.tile(k):
                if tk.block_size > 2048:
                    acc = acc + bias[tm, :]
                acc = hl.dot(w[tm, tk], x2[tk, :], acc=acc)
            out[tm, :] = acc
        return out

    args = (
        torch.empty(256, 4096, dtype=torch.bfloat16),
        torch.empty(4096, dtype=torch.bfloat16),
        torch.empty(256, 1),
    )
    spec = _cpu_spec(with_bias, args)
    seeds = [s for s in spec.compiler_seed_configs if s.get("cute_dot_fragment_mma")]
    assert {s.block_sizes[1] for s in seeds} == {2048, 4096}
    for seed in seeds:
        expected = ["", "", ""]
        expected[int(seed.block_sizes[1] > 2048)] = "nc_l2_first"
        assert seed.get("load_eviction_policies") == expected


def test_search_offers_the_fragments_where_a_config_takes_them() -> None:
    """The fragment knob is searched and seeded for rows the rewrite reads on
    the target.  Signed bytes need the vector's 32-byte packet (16 elements),
    which a tile lane loads from sm_100 on, and their packed conversion; rows
    of the vector's dtype also take 16-byte packets.  Where no config takes
    the fragments the knob stays valid in a config, and inert."""
    half = torch.empty(4000, dtype=torch.bfloat16)
    bytes_args = (torch.empty(250, 4000, dtype=torch.int8), half)
    half_args = (torch.empty(250, 4000, dtype=torch.bfloat16), half)
    wide, narrow = _fragment_config(), _fragment_config()
    narrow.config["cute_vector_widths"] = [1, 8]
    key = "cute_dot_fragment_mma"

    spec = _cpu_spec(gemv_bytes, bytes_args)
    assert _offers(spec, key)
    assert spec.normalized_config(wide).config[key]

    # sm_90 has the conversion, not the packet.
    spec = _cpu_spec(gemv_bytes, bytes_args, capability=(9, 0))
    assert not _offers(spec, key)
    assert not spec.normalized_config(wide).config[key]

    # Rows of the vector's dtype: 16-byte packets below sm_100, which the
    # seeds carry, so that they keep the knob.
    spec = _cpu_spec(gemv, half_args, capability=(9, 0))
    assert _offers(spec, key)
    assert not spec.normalized_config(wide).config[key]
    assert spec.normalized_config(narrow).config[key]
    seeds = [seed for seed in spec.compiler_seed_configs if seed.config.get(key)]
    assert seeds
    for seed in seeds:
        assert seed.config["cute_vector_widths"] == [1, 8]
        assert spec.normalized_config(seed).config[key]

    # No conversion of bool rows; the kernel keeps its other lane knobs.
    spec = _cpu_spec(gemv_bytes, (torch.empty(250, 4000, dtype=torch.bool), half))
    assert not _offers(spec, key)
    assert not _offers(spec, "cute_dot_ring_mma")
    assert "cute_lane_unroll" in spec._flat_fields()
    assert not spec.normalized_config(wide).config[key]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernels")
@pytest.mark.parametrize("vector", [torch.bfloat16, torch.float16], ids=str)
@pytest.mark.parametrize("dtype", [torch.int8, torch.bool], ids=str)
def test_gemv_of_bytes_matches_torch(dtype: torch.dtype, vector: torch.dtype) -> None:
    """Rows of 4000 bytes in chunks of 1024: the K tail's packets past the
    row load nothing and add nothing, and the row tail stores nothing.  The
    bytes convert to the vector's dtype on lanes that take no select; with an
    fp16 vector too, whose own packets keep their selects (ptxas widens a
    select-free fp16 lane from the wrong half of the loaded word)."""
    torch.manual_seed(0)
    if dtype is torch.bool:
        w = torch.rand(250, 4000, device=DEVICE) < 0.5
    else:
        w = torch.randint(-128, 128, (250, 4000), device=DEVICE, dtype=dtype)
    x = torch.randn(4000, device=DEVICE, dtype=vector)
    kernel = helion.kernel(
        gemv_bytes, backend="cute", static_shapes=True, config=_byte_rows_config(16)
    )
    assert "_cute_load_v16b_if(" in kernel.bind((w, x)).to_triton_code(
        kernel.configs[0]
    )
    out = kernel(w, x)
    expected = w.float() @ x.float()
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1.0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernels")
@pytest.mark.parametrize("width", [8, 16])
def test_gather_gemv_of_bytes_matches_torch(width: int) -> None:
    """One row per CTA, as TritonBench's ``gather_gemv`` input runs fastest:
    every byte of a 16-byte packet reaches its own element of the vector
    (random weights: a byte in another lane changes the sum), as the bytes
    of an 8-byte packed integer do."""
    torch.manual_seed(0)
    S = 2048
    w = torch.randint(-128, 128, (8, S, S), device=DEVICE, dtype=torch.int8)
    idx = torch.randint(0, 8, (2,), device=DEVICE, dtype=torch.int64)
    x = torch.randn(S, device=DEVICE, dtype=torch.bfloat16)
    kernel = helion.kernel(
        gather_gemv_bytes,
        backend="cute",
        static_shapes=True,
        config=helion.Config(
            block_sizes=[1, S],
            num_threads=[0, 128],
            cute_vector_widths=[16, width],
            cute_lane_layouts=["blocked", "strided"],
        ),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    code = kernel.bind((w, idx, x)).to_triton_code(kernel.configs[0])
    assert ("_cute_load_v16b_if(" in code) is (width == 16)
    out = kernel(w, idx, x)
    expected = w[idx].float() @ x.float()
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1.0)


@pytest.mark.cuda
@_needs_mma
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("rows", "k", "chunk", "width", "unroll"),
    [
        _fragment_case(256, 4096, 1024, 16, 1),
        _fragment_case(256, 4096, 1024, 16, 4),
        _fragment_case(256, 4096, 256, 16, 1),
        _fragment_case(256, 4096, 128, 16, 1),
        _fragment_case(256, 4096, 128, 8, 1),
        _fragment_case(256, 4096, 64, 16, 1),
        _fragment_case(256, 4096, 4096, 16, 1),
        _fragment_case(256, 256, 256, 16, 1),
        _fragment_case(256, 512, 512, 16, 1),
        _fragment_case(250, 4000, 1024, 16, 1),
    ],
)
def test_gemv_fragments_match_torch(
    dtype: torch.dtype, rows: int, k: int, chunk: int, width: int, unroll: int
) -> None:
    # Chunks of 512 elements and up stage the vector in shared memory (whole
    # 32-packet fill steps); 256 and 128 (16- or 32-byte packets) and 64 keep
    # it in registers; 4096 is the 8 KB staging cap; 256/512 are whole-K
    # chunks of a small K; 250 x 4000 has a row tail and a K tail (the
    # element loop's K bound lifted to the packet).
    torch.manual_seed(0)
    w = torch.randn(rows, k, device=DEVICE, dtype=dtype)
    x = torch.randn(k, device=DEVICE, dtype=dtype)
    config = _fragment_config(cute_lane_unroll=unroll)
    config.config["block_sizes"] = [16, chunk]
    config.config["cute_vector_widths"] = [1, width]
    kernel = helion.kernel(gemv, backend="cute", static_shapes=True, config=config)
    code = kernel.bind((w, x)).to_triton_code(kernel.configs[0])
    assert "_cute_mma_" in code
    out = kernel(w, x)
    expected = (w.float() @ x.float()).to(dtype)
    torch.testing.assert_close(out.float(), expected.float(), rtol=1e-2, atol=1e-1)


@pytest.mark.cuda
@_needs_32_byte_packets
def test_staged_fragments_match_torch_beside_the_pdl_spread_pad() -> None:
    # The stage shares the kernel's shared memory with the spread pad
    # (``test_stage_is_aligned_beside_the_pdl_spread_pad``).
    torch.manual_seed(0)
    w = torch.randn(256, 4096, device=DEVICE, dtype=torch.float16)
    x = torch.randn(4096, device=DEVICE, dtype=torch.float16)
    config = _fragment_config(cute_pdl=True, cute_pdl_spread=True)
    kernel = helion.kernel(gemv, backend="cute", static_shapes=True, config=config)
    code = kernel.bind((w, x)).to_triton_code(kernel.configs[0])
    assert "_cute_mma_" in code
    assert "alloc_smem(cutlass.Uint32, 512, alignment=16)" in code
    out = kernel(w, x)
    expected = (w.float() @ x.float()).to(torch.float16)
    torch.testing.assert_close(out.float(), expected.float(), rtol=1e-2, atol=1e-1)


@pytest.mark.cuda
@_needs_32_byte_packets
def test_staged_fragments_match_torch_with_64_bit_indices() -> None:
    # ``test_stage_starts_at_the_chunk_under_64_bit_indices``: a row tail
    # and a K tail under the index type of a tensor of 2**31 elements.
    torch.manual_seed(0)
    w = torch.randn(250, 4000, device=DEVICE, dtype=torch.float16)
    x = torch.randn(4000, device=DEVICE, dtype=torch.float16)
    kernel = helion.kernel(
        gemv,
        backend="cute",
        static_shapes=True,
        config=_fragment_config(),
        index_dtype=torch.int64,
    )
    code = kernel.bind((w, x)).to_triton_code(kernel.configs[0])
    assert "_cute_mma_" in code
    assert "_fmma_xs_off" in code
    out = kernel(w, x)
    expected = (w.float() @ x.float()).to(torch.float16)
    torch.testing.assert_close(out.float(), expected.float(), rtol=1e-2, atol=1e-1)


@pytest.mark.cuda
@_needs_32_byte_packets
def test_gather_gemv_fragments_match_torch() -> None:
    torch.manual_seed(0)
    w = torch.randn(8, 2048, 2048, device=DEVICE, dtype=torch.float16)
    idx = torch.randint(0, 8, (2,), device=DEVICE, dtype=torch.int32)
    x = torch.randn(2048, device=DEVICE, dtype=torch.float16)
    kernel = helion.kernel(
        gather_gemv,
        backend="cute",
        static_shapes=True,
        config=helion.Config(
            block_sizes=[8, 512],
            num_threads=[8, 4],
            cute_vector_widths=[1, 16],
            cute_lane_layouts=["strided", "strided"],
            cute_dot_fragment_mma=True,
            cute_min_blocks_per_mp=1,
        ),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    out = kernel(w, idx, x)
    expected = (w[idx].float() @ x.float()).to(torch.float16)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)


@pytest.mark.cuda
@_needs_32_byte_packets
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize(("chunk", "unroll"), [(1024, 1), (1024, 4), (128, 1)])
def test_gemv_of_signed_bytes_on_fragments_matches_torch(
    dtype: torch.dtype, chunk: int, unroll: int
) -> None:
    """Every byte value, a row tail and a K tail: the conversion is exact and
    so is each product, so the result is the fp32 sum's rounding (a staged
    vector chunk, an unrolled one and one kept in registers)."""
    torch.manual_seed(0)
    w = torch.randint(-128, 128, (250, 4000), device=DEVICE, dtype=torch.int8)
    w[0, :256] = torch.arange(-128, 128, device=DEVICE, dtype=torch.int8)
    x = torch.randn(4000, device=DEVICE, dtype=dtype)
    config = _fragment_config(cute_lane_unroll=unroll)
    config.config["block_sizes"] = [16, chunk]
    kernel = helion.kernel(
        gemv_bytes, backend="cute", static_shapes=True, config=config
    )
    code = kernel.bind((w, x)).to_triton_code(kernel.configs[0])
    assert "_cute_signed_bytes_to_" in code
    assert "_cute_mma_" in code
    out = kernel(w, x)
    expected = (w.double() @ x.double()).to(dtype)
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=1.0)
    # One-hot vectors read single bytes back: every value converts exactly.
    for position in (0, 127, 128, 255):
        probe = torch.zeros(4000, device=DEVICE, dtype=dtype)
        probe[position] = 1.0
        assert kernel(w, probe)[0].item() == float(w[0, position].item())


@pytest.mark.cuda
@_needs_32_byte_packets
def test_gather_gemv_of_signed_bytes_on_fragments_matches_torch() -> None:
    torch.manual_seed(0)
    S = 2048
    w = torch.randint(-128, 128, (8, S, S), device=DEVICE, dtype=torch.int8)
    idx = torch.randint(0, 8, (2,), device=DEVICE, dtype=torch.int64)
    x = torch.randn(S, device=DEVICE, dtype=torch.bfloat16)
    kernel = helion.kernel(
        gather_gemv_bytes,
        backend="cute",
        static_shapes=True,
        config=helion.Config(
            block_sizes=[8, 512],
            num_threads=[8, 4],
            cute_vector_widths=[1, 16],
            cute_lane_layouts=["strided", "strided"],
            cute_dot_fragment_mma=True,
            cute_min_blocks_per_mp=1,
        ),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    code = kernel.bind((w, idx, x)).to_triton_code(kernel.configs[0])
    assert "_cute_signed_bytes_to_bf16_words(" in code
    out = kernel(w, idx, x)
    expected = (w[idx].double() @ x.double()).to(torch.bfloat16)
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=1.0)
