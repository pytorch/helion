"""``metal_mpp_stage_nibbles``: an MPP op whose rhs is the 4-bit view of
signed codes beside an int8 lhs stages the codes, as int8, in a threadgroup
tile every SIMD group of the op reads (``metal/mpp_matmul.py``'s
``stages_nibbles``), instead of each SIMD group reading the view, or steps
each SIMD group's own op over them (``steps_nibbles``).  The search offers
the key only where such an op exists, the heuristic seeds it
(``metal/nibble_stage_heuristic.py``), and the default config, like a config
without the key, renders as before.  Binds CPU tensors only; the GPU module
``test_metal_mpp_matmul.py`` checks the staged results bit for bit against
the view's."""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal import mpp_matmul
from helion._compiler.metal._constants import NIBBLE_PAD
from helion._compiler.metal.metal_jit import _MetalKernel
from helion._compiler.metal.metal_jit import _spans_fit
from helion._compiler.metal.nibble_stage_heuristic import MIN_ROWS
from helion._compiler.metal.nibble_stage_heuristic import MetalNibbleStageHeuristic
from helion._compiler.metal.search_surface import METAL_FLAT_THREADGROUP
from helion._compiler.metal.search_surface import METAL_MPP_STAGE_BUFFERS
from helion._compiler.metal.search_surface import METAL_MPP_STAGE_NIBBLES
from helion._compiler.metal.search_surface import kernel_facts
from helion._compiler.metal.search_surface import step_grid
from helion._compiler.metal.search_surface import steps_fit
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import with_index_type
from helion._testing.metal import render_code_and_msl
from helion._testing.metal import render_msl
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

S = {"backend": "metal", "static_shapes": True}
I32 = torch.int32
F32 = torch.float32


@helion.kernel(**S)
def w4a8_steps(xq: torch.Tensor, wks: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """W4A8 over K-step-major bytes wks [K / 256, N, 128]: each K tile's int8
    x signed 4-bit product, scaled by its group's column scales, into a
    float carry."""
    m, k = xq.size()
    n = wks.size(1)
    out = torch.empty([m, n], dtype=F32, device=xq.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k, block_size=256):
            byte = wks[tk.begin // 256, tn, (tk.index - tk.begin) // 2].to(I32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            d = hl.dot(xq[tm, tk], ((nib ^ 8) - 8).to(torch.int8).T, out_dtype=I32)
            acc = acc + d.to(F32) * s[tk.begin // 256, tn][None, :]
        out[tm, tn] = acc
    return out


@helion.kernel(**S)
def codes_acc(x: torch.Tensor, wpt: torch.Tensor) -> torch.Tensor:
    """x times signed 4-bit codes unpacked from wpt [N, K / 2], accumulated
    by the op: an int8 x int4b view beside an int8 x, an int4b view beside
    a half one."""
    m, k = x.size()
    n = wpt.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=I32 if x.dtype == torch.int8 else F32)
        for tk in hl.tile(k):
            byte = wpt[tn, tk.index // 2].to(I32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            acc = hl.dot(x[tm, tk], ((nib ^ 8) - 8).to(x.dtype).T, acc=acc)
        out[tm, tn] = acc.to(F32)
    return out


@helion.kernel(**S)
def codes_acc_from(x: torch.Tensor, wpt: torch.Tensor) -> torch.Tensor:
    """codes_acc from a fill near 2**24."""
    m, k = x.size()
    n = wpt.size(0)
    out = torch.empty([m, n], dtype=I32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.full([tm, tn], 16776000, dtype=I32)
        for tk in hl.tile(k):
            byte = wpt[tn, tk.index // 2].to(I32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            acc = hl.dot(x[tm, tk], ((nib ^ 8) - 8).to(torch.int8).T, acc=acc)
        out[tm, tn] = acc
    return out


@helion.kernel(**S)
def codes_acc_moving(x: torch.Tensor, wpt: torch.Tensor) -> torch.Tensor:
    """codes_acc over activation rows that move with K: each K tile's rows
    start 132 rows past its offset's."""
    m, k = x.size()
    n = wpt.size(0)
    out = torch.empty([m, n], dtype=I32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=I32)
        for tk in hl.tile(k):
            byte = wpt[tn, tk.index // 2].to(I32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            acc = hl.dot(
                x[tm.index + (132 - tk.begin), tk],
                ((nib ^ 8) - 8).to(torch.int8).T,
                acc=acc,
            )
        out[tm, tn] = acc
    return out


@pytest.fixture(autouse=True)
def _no_cuda_work() -> Iterator[None]:
    with forbid_cuda_work():
        yield


def _w4a8_args(m: int, k: int = 512, n: int = 256) -> tuple[torch.Tensor, ...]:
    return (
        torch.randint(-127, 128, (m, k), dtype=torch.int8),
        torch.randint(0, 256, (k // 256, n, 128), dtype=torch.uint8),
        torch.rand(k // 256, n),
    )


def _codes_args(m: int, x_dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    x = torch.randint(-127, 128, (m, 256), dtype=torch.int8).to(x_dtype)
    return x, torch.randint(0, 256, (128, 128), dtype=torch.uint8)


def test_provided_steps_keep_16_rows() -> None:
    """A provided stepped config with 8 rows, under the 16-row floor of a
    matmul's default (``MetalBackend.min_dot_search_size``), takes 16 rows,
    as normalization gave it before the search reached 8; on threads of its
    own, which codegen checks, it compiles at 16 rows (``MetalRetry``); a
    searched one keeps its rows and stages the codes whole."""
    args = _w4a8_args(128)
    spec = cpu_bind(w4a8_steps, args).config_spec
    provided = helion.Config(
        block_sizes=[8, 64], num_warps=1, metal_mpp_stage_nibbles=3
    )
    spec.normalize(provided)
    assert provided["block_sizes"] == [16, 64]
    assert provided[METAL_MPP_STAGE_NIBBLES] == 3
    knobs = {
        "num_threads": [1, 32],
        "num_warps": 1,
        "metal_matmul": "mpp",
        "metal_mpp_stage_nibbles": 3,
    }
    eight = render_msl(w4a8_steps, args, helion.Config(block_sizes=[8, 64], **knobs))
    sixteen = render_msl(w4a8_steps, args, helion.Config(block_sizes=[16, 64], **knobs))
    assert eight == sixteen
    searched = helion.Config(
        block_sizes=[8, 64], num_warps=1, metal_mpp_stage_nibbles=3
    )
    spec.normalize(searched, _fix_invalid=True)
    assert searched["block_sizes"] == [8, 64]
    assert searched[METAL_MPP_STAGE_NIBBLES] == 1


def test_search_offers_staging_beside_an_int8_lhs() -> None:
    """The key's field where an op reads signed codes beside int8, and none
    beside half, whose codes the staged tile doesn't hold."""
    spec = cpu_bind(w4a8_steps, _w4a8_args(128)).config_spec
    assert kernel_facts(spec).nibble_matmuls
    field = spec._flat_fields()[METAL_MPP_STAGE_NIBBLES]
    assert isinstance(field, EnumFragment)
    assert field.choices == (0, 1, 2, 3)
    buffers = spec._flat_fields()[METAL_MPP_STAGE_BUFFERS]
    assert isinstance(buffers, EnumFragment)
    assert buffers.choices == (1, 2)
    flat = spec._flat_fields()[METAL_FLAT_THREADGROUP]
    assert isinstance(flat, EnumFragment)
    assert flat.choices == (False, True)
    half = cpu_bind(codes_acc, _codes_args(64, torch.float16)).config_spec
    assert not kernel_facts(half).nibble_matmuls
    assert METAL_MPP_STAGE_NIBBLES not in half._flat_fields()
    assert METAL_FLAT_THREADGROUP not in half._flat_fields()
    int8 = cpu_bind(codes_acc, _codes_args(64, torch.int8)).config_spec
    assert METAL_MPP_STAGE_NIBBLES in int8._flat_fields()


def test_seeds_from_min_rows() -> None:
    """Once M reaches MIN_ROWS the seeds step each SIMD group's op over the
    staged codes in two tiles, over each of the heuristic's tiles, and over
    the first once more with the N tiles along the grid's x, each
    threadgroup one row of threads; the default config leaves the keys out,
    reading the view as before the key, and below MIN_ROWS the heuristic
    offers nothing."""
    spec = cpu_bind(w4a8_steps, _w4a8_args(128)).config_spec
    assert METAL_MPP_STAGE_NIBBLES not in spec.default_config().config
    assert MetalNibbleStageHeuristic.name in spec.autotuner_heuristics
    assert METAL_FLAT_THREADGROUP not in spec.default_config().config
    staged = [
        (
            c.config["block_sizes"][:2],
            c.config["num_warps"],
            c.config[METAL_MPP_STAGE_NIBBLES],
            c.config[METAL_MPP_STAGE_BUFFERS],
            c.config["pid_type"],
            c.config["loop_orders"],
            c.config.get(METAL_FLAT_THREADGROUP, False),
        )
        for c in spec.compiler_seed_configs
        if c.config.get(METAL_MPP_STAGE_NIBBLES)
    ]
    assert staged == [
        ([64, 64], 4, 3, 2, "flat", [[0, 1]], False),
        ([128, 64], 8, 3, 2, "flat", [[0, 1]], False),
        ([64, 64], 4, 3, 2, "xyz", [[1, 0]], True),
    ]
    small = cpu_bind(w4a8_steps, _w4a8_args(MIN_ROWS - 1)).config_spec
    assert MetalNibbleStageHeuristic.name not in small.autotuner_heuristics
    assert not any(
        c.config.get(METAL_MPP_STAGE_NIBBLES) for c in small.compiler_seed_configs
    )


def test_normalize() -> None:
    """A value outside the choices is refused; a config on another lowering
    drops the key, which only MPP's ops read."""
    spec = cpu_bind(w4a8_steps, _w4a8_args(128)).config_spec
    with pytest.raises(exc.InvalidConfig, match="metal_mpp_stage_nibbles"):
        spec.normalize(helion.Config(block_sizes=[64, 64], metal_mpp_stage_nibbles=4))
    # The stepped form fits a (sg_m, sg_n) grid of 16x(32|64) ops: [32, 64] on
    # 4 warps fits a (2, 2) grid of 16x32 ops, while [32, 32] on 4 warps and
    # [128, 64] on 4 warps do not.
    grid_2x2 = helion.Config(
        block_sizes=[32, 64], num_warps=4, metal_mpp_stage_nibbles=3
    )
    spec.normalize(grid_2x2)
    assert grid_2x2.config[METAL_MPP_STAGE_NIBBLES] == 3
    for unfit in (
        {"block_sizes": [32, 32], "num_warps": 4, "metal_mpp_stage_nibbles": 3},
        {"block_sizes": [128, 64], "num_warps": 4, "metal_mpp_stage_nibbles": 3},
    ):
        with pytest.raises(exc.InvalidConfig, match="16 rows"):
            spec.normalize(helion.Config(**unfit))
        fixed = helion.Config(**unfit)
        spec.normalize(fixed, _fix_invalid=True)
        assert fixed.config[METAL_MPP_STAGE_NIBBLES] == 1
    fit = helion.Config(block_sizes=[64, 64], num_warps=4, metal_mpp_stage_nibbles=3)
    spec.normalize(fit)
    assert fit.config[METAL_MPP_STAGE_NIBBLES] == 3
    fragment = spec.normalized_config(
        helion.Config(
            block_sizes=[64, 64], metal_matmul="fragment", metal_mpp_stage_nibbles=1
        )
    )
    assert METAL_MPP_STAGE_NIBBLES not in fragment.config
    unstaged = spec.normalized_config(
        helion.Config(block_sizes=[64, 64], metal_mpp_stage_buffers=2)
    )
    assert METAL_MPP_STAGE_BUFFERS not in unstaged.config
    with pytest.raises(exc.InvalidConfig, match="metal_flat_threadgroup"):
        spec.normalize(helion.Config(block_sizes=[64, 64], metal_flat_threadgroup=1))


def test_config_without_the_key_reads_the_view() -> None:
    """A config without the key, or with 0, renders the 4-bit view as before
    the key: no threadgroup tile, no barrier."""
    args = _w4a8_args(128)
    plain = render_msl(w4a8_steps, args, helion.Config(block_sizes=[64, 64]))
    zero = render_msl(
        w4a8_steps,
        args,
        helion.Config(block_sizes=[64, 64], metal_mpp_stage_nibbles=0),
    )
    assert plain == zero
    assert "tensor<device int4b_format" in plain
    assert "_mpp_nib" not in plain
    assert "threadgroup_barrier" not in plain


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("kernel", ["steps", "row_major"])
def test_staged_tile(kernel: str, stage: int) -> None:
    """With the key every thread copies 16-byte words of the K tile's bytes
    into a padded, 16-byte aligned tile of the op's N rows, between a
    barrier before and after each run, and the run reads the tile, not the
    view: K-step-major bytes (a step index in the base) and row-major ones;
    the tile holds int8 codes (1) or the bytes (2), read as int4b."""
    if kernel == "steps":
        kern, args, blocks, codes = w4a8_steps, _w4a8_args(128), [64, 64], 256
    else:
        kern, args = codes_acc, _codes_args(64, torch.int8)
        blocks, codes = [64, 32, 128], 128
    msl = render_msl(
        kern,
        args,
        helion.Config(block_sizes=blocks, num_warps=4, metal_mpp_stage_nibbles=stage),
    )
    rows = blocks[1]
    assert "_w = *(device const uint4*)_p;" in msl
    assert "auto _mpp_b = tensor<device int4b_format" not in msl
    loop = msl[msl.index("for (int offset_2") :]
    run = loop.index("_mpp_op_0.run(")
    assert loop[:run].count("threadgroup_barrier(mem_flags::mem_threadgroup);") == 1
    after = loop[run:]
    assert after[: after.index("}\n    }")].count("threadgroup_barrier") <= 1
    if stage == 1:
        pitch, dtype, pointer = codes + NIBBLE_PAD, "int8_t", "int8_t"
        assert "((_e0 ^ 0x08080808u) + 0x78787878u) ^ 0x80808080u" in msl
    else:
        pitch, dtype, pointer = codes // 2 + NIBBLE_PAD, "int4b_format", "uchar"
        assert "_e0" not in msl
    stride = pitch if stage == 1 else 2 * pitch
    assert (
        f"threadgroup uint _mpp_nib[{rows * pitch // 4}] "
        "__attribute__((aligned(16)));" in msl
    )
    assert (
        f"tensor<threadgroup {dtype}, extents<int32_t, {codes}, {rows}>, "
        f"tensor_inline>((threadgroup {pointer}*)(_mpp_nib), "
        f"extents<int32_t, {codes}, {rows}>(), "
        f"metal::array<int32_t, 2>({{1, {stride}}}))" in msl
    )


@helion.kernel(**S)
def half_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A half GEMM on MPP: no 4-bit operand."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
        out[tm, tn] = acc
    return out


def test_refused_without_a_stageable_operand() -> None:
    """The key on an MPP config of a kernel with no 4-bit operand beside
    int8 fails, saying why; a config that names no lowering falls back to
    the next one (``search_surface.MatmulFallback``), which ignores it."""
    args = (torch.randn(64, 128).half(), torch.randn(128, 64).half())
    config = {"block_sizes": [32, 32, 32], "num_warps": 4, "metal_mpp_stage_nibbles": 1}
    with pytest.raises(exc.BackendUnsupported, match="metal_mpp_stage_nibbles"):
        render_msl(half_mm, args, helion.Config(**config, metal_matmul="mpp"))
    assert "matmul2d" not in render_msl(half_mm, args, helion.Config(**config))


def _expand(word: int, signed: bool) -> list[int]:
    """The walker's expansion of one 32-bit word of bytes (``msl_ast_walker``
    ``_nibble_stage``): its eight codes as bytes in K order, the low nibble
    first, then, for signed codes, each byte's value as int8."""
    lo, hi = word & 0x0F0F0F0F, (word >> 4) & 0x0F0F0F0F
    e0 = (lo & 0xFF) | ((hi & 0xFF) << 8) | ((lo & 0xFF00) << 8) | ((hi & 0xFF00) << 16)
    e1 = (
        ((lo >> 16) & 0xFF)
        | ((hi >> 8) & 0xFF00)
        | ((lo >> 8) & 0xFF0000)
        | (hi & 0xFF000000)
    )
    if signed:
        e0, e1 = (
            (((e ^ 0x08080808) + 0x78787878) & 0xFFFFFFFF) ^ 0x80808080
            for e in (e0, e1)
        )
    return [
        int.from_bytes(w.to_bytes(4, "little")[i : i + 1], "little", signed=signed)
        for w in (e0, e1)
        for i in range(4)
    ]


@pytest.mark.parametrize("signed", [True, False])
def test_expansion_decodes_every_byte(signed: bool) -> None:
    """Every byte value, at every byte of a word, expands to its two codes,
    the low nibble first: signed ones as ``(c ^ 8) - 8`` in int8 (the decode
    of the kernel's expression and of MPP's int4b view, which the staged tile
    holds), unsigned ones as ``c`` (the interleave alone)."""
    for value in range(256):
        for at in range(4):
            expect = [0] * 8
            for i, c in enumerate((value & 15, value >> 4)):
                expect[2 * at + i] = ((c ^ 8) - 8) if signed else c
            assert _expand(value << (8 * at), signed) == expect, (value, at)


@pytest.mark.parametrize("kernel", ["steps", "row_major"])
def test_two_tiles_pipeline_the_copy(kernel: str) -> None:
    """``metal_mpp_stage_buffers=2``: each thread reads its chunks of the
    first K tile into registers before the loop; each K tile writes them
    into the tile of its parity, reads the next K tile's (the K-step index
    computed again at the next offset), and runs behind one barrier."""
    config = helion.Config(
        block_sizes=[64, 64] if kernel == "steps" else [64, 32, 128],
        num_warps=4,
        metal_mpp_stage_nibbles=2,
        metal_mpp_stage_buffers=2,
    )
    if kernel == "steps":
        msl = render_msl(w4a8_steps, _w4a8_args(128), config)
        rows, codes = 64, 256
    else:
        msl = render_msl(codes_acc, _codes_args(64, torch.int8), config)
        rows, codes = 32, 128
    slots = rows * (codes // 2 + NIBBLE_PAD) // 4
    assert f"threadgroup uint _mpp_nib[{2 * slots}]" in msl
    head, loop = msl.split("for (int offset_2", 1)
    assert "uint4 _mpp_nib_pf[" in head and "_mpp_nib_pf[_i] = *(device" in head
    assert f"& 1) * {slots}u;" in loop
    assert "const int _nx = offset_2 + _BLOCK_SIZE_2;" in loop
    if kernel == "steps":
        assert (
            "_nx_floordiv = c10::metal::floor_divide(static_cast<long>(_nx), 256)"
            in loop
        )
    # The loop's one barrier, after the next K tile's loads, and one after
    # the loop, before an enclosing loop's next entry writes a tile again.
    body, after = loop.split("\n    }\n", 1)
    assert body.count("threadgroup_barrier") == 1
    assert body.index("_mpp_nib_pf[_i] = *(device") < body.index("threadgroup_barrier")
    assert after.lstrip().startswith("threadgroup_barrier")


@pytest.mark.parametrize("form", [2, 3])
@forbid_cuda_work()
def test_prefetch_preserves_wide_k_offsets(form: int) -> None:
    # The last tile starts at 2**31. Keep the span of each MPP handle
    # small by overlapping the activation rows. Meta tensors avoid
    # allocating the full storage.
    k = 2**31 + 256
    meta = torch.device("meta")
    args = (
        torch.empty_strided((64, k), (256, 1), dtype=torch.int8, device=meta),
        torch.empty(k // 256, 64, 128, dtype=torch.uint8, device=meta),
        torch.empty(k // 256, 64, device=meta),
    )
    config = helion.Config(
        block_sizes=[64, 64],
        num_warps=4,
        metal_matmul="mpp",
        metal_mpp_stage_nibbles=form,
        metal_mpp_stage_buffers=2,
    )
    msl = render_msl(with_index_type(w4a8_steps, torch.int64), args, config)
    before, loop = msl.split(f"for (long offset_2 = 0; offset_2 < {k};", 1)
    assert "const long _nx = 0;" in before
    if form == 2:
        assert f"if (offset_2 + _BLOCK_SIZE_2 < {k})" in loop
        assert "const long _nx = offset_2 + _BLOCK_SIZE_2;" in loop
    else:
        assert "const long _ax = 0;" in before
        assert (
            "const long _nxt = (_g0h) + 1 == 2 ? offset_2 + _BLOCK_SIZE_2 : offset_2;"
            in loop
        )
        assert f"if (_nxt < {k})" in loop
        assert "const long _nx = _nxt;" in loop
    assert (
        "auto _nx_floordiv = c10::metal::floor_divide(static_cast<long>(_nx), 256);"
        in loop
    )
    assert "long _mpp_b_x0 = (long)(_nx_floordiv);" in loop


@functools.cache
def _stepped_msl(buffers: int) -> str:
    """``w4a8_steps``' stepped form at 128 rows over ``buffers`` tiles,
    rendered once for the module's tests."""
    return render_msl(
        w4a8_steps,
        _w4a8_args(128),
        helion.Config(
            block_sizes=[64, 64],
            num_warps=4,
            metal_mpp_stage_nibbles=3,
            metal_mpp_stage_buffers=buffers,
        ),
    )


@pytest.mark.m5
@pytest.mark.parametrize("buffers", [1, 2])
def test_stepped_form(buffers: int) -> None:
    """``metal_mpp_stage_nibbles=3``: each SIMD group's 16 x 64 x 32 op over
    its rows of the staged tile, the codes written even K positions first
    with three operations per four codes, the left input gathered from the
    activation in registers (the CPU's layout, the M4's: two 4-byte words a
    row), under one test of the rows' alignment.  The steps run four to the
    body of a loop the compiler keeps rolled: never a body of eight, which
    ran 1.4 to 2.6 times as long (M5 Max).  With two tiles each thread
    writes and reads a K tile's halves by row, one barrier a half; with one,
    the copy runs between two barriers."""
    msl = _stepped_msl(buffers)
    assert "tensor<device int4b_format" not in msl
    assert (
        "matmul2d<matmul2d_descriptor(16, 64, 32, false, true, false, "
        "matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup>"
    ) in msl
    assert "_d[0] = ((_u & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;" in msl
    assert "_d[1] = (((_u >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;" in msl
    assert "uint _g0w0_1;" in msl and "if (_g0al) {" in msl
    assert "_rs_o" not in msl
    loop = "_g0h" if buffers == 2 else "_g0q"
    # With two tiles, each copy of the loop versioned on its reads'
    # alignment (test_stepped_loop_versioned_on_alignment) sits one block in.
    rolled = (
        f"#pragma clang loop unroll(disable)\n"
        f"{' ' * (16 if buffers == 2 else 12)}for (int {loop} = 0; {loop} < 2; "
        f"{loop}++) {{"
    )
    assert rolled in msl
    steps = "#pragma clang loop unroll(full)\n"
    # The aligned copy's steps, and the other copy's two versions of them.
    assert msl.count("for (int _g0st = 0; _g0st < 4; _g0st++) {") == 2 + (buffers == 2)
    assert "_g0st < 8" not in msl and steps in msl
    _, loop = msl.split("for (int offset_2", 1)
    body, after = loop.split("\n    }\n", 1)
    if buffers == 2:
        slots = 64 * (128 + NIBBLE_PAD) // 4
        assert f"threadgroup uint _mpp_nib[{2 * slots}]" in msl
        # One barrier a half in each copy, and one after the loop.
        assert body.count("threadgroup_barrier") == 2
        assert after.lstrip().startswith("threadgroup_barrier")
        assert "const uint _r = (tid[0]" in body
        # Each thread's activation words of the next K tile's first step.
        assert ": (offset_2 + _BLOCK_SIZE_2 < 512 ? 256 : _g0kk);" in body.replace(
            "(offset_2) + (_BLOCK_SIZE_2) < (512)", "offset_2 + _BLOCK_SIZE_2 < 512"
        )
    else:
        assert body.count("threadgroup_barrier") == 2


_STEPPED = helion.Config(
    block_sizes=[64, 64],
    num_warps=4,
    metal_mpp_stage_nibbles=3,
    metal_mpp_stage_buffers=2,
)


def test_dynamic_shapes_keep_64_bits() -> None:
    """Only a kernel compiled with static shapes carries the 32-bit marker
    (``_METAL_INDEX_32``): one compiled with dynamic shapes runs its shader
    at sizes it can't bound, an export's included."""
    for static in (True, False):
        kernel = helion.kernel(
            w4a8_steps.fn,
            backend="metal",
            static_shapes=static,
            index_dtype=torch.int32,
        )
        code = cpu_bind(kernel, _w4a8_args(128)).to_triton_code(_STEPPED)
        assert ("_METAL_INDEX_32 = True" in code) == static


@helion.kernel(**S)
def w4a8_steps_named(
    _g0kal: torch.Tensor, _mpp_b_vec: torch.Tensor, _nx: torch.Tensor
) -> torch.Tensor:
    """``w4a8_steps`` with its arguments named like the stepped form's
    alignment flag, its code stage's names and its prefetch's offset."""
    m, k = _g0kal.size()
    n = _mpp_b_vec.size(1)
    out = torch.empty([m, n], dtype=F32, device=_g0kal.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k, block_size=256):
            byte = _mpp_b_vec[tk.begin // 256, tn, (tk.index - tk.begin) // 2].to(I32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            d = hl.dot(_g0kal[tm, tk], ((nib ^ 8) - 8).to(torch.int8).T, out_dtype=I32)
            acc = acc + d.to(F32) * _nx[tk.begin // 256, tn][None, :]
        out[tm, tn] = acc
    return out


@helion.kernel(**S)
def w4a8_steps_temps(
    _h: torch.Tensor, _nt: torch.Tensor, _cur: torch.Tensor
) -> torch.Tensor:
    """``w4a8_steps`` with its arguments named like the temporaries the
    stepped form's halves loop once declared beside the next K tile's
    prefetch, which reads the codes' argument."""
    m, k = _h.size()
    n = _nt.size(1)
    out = torch.empty([m, n], dtype=F32, device=_h.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k, block_size=256):
            byte = _nt[tk.begin // 256, tn, (tk.index - tk.begin) // 2].to(I32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            d = hl.dot(_h[tm, tk], ((nib ^ 8) - 8).to(torch.int8).T, out_dtype=I32)
            acc = acc + d.to(F32) * _cur[tk.begin // 256, tn][None, :]
        out[tm, tn] = acc
    return out


def test_stepped_names_avoid_the_kernels_own() -> None:
    """The staged and stepped forms name what they declare beside the
    kernel's own names from roots that none of the kernel's identifiers
    starts with (``EmitState.fresh``): arguments named like those names keep
    theirs, the forms' take longer roots, and every name is declared once."""
    staged = helion.Config(
        block_sizes=[64, 64],
        num_warps=4,
        metal_mpp_stage_nibbles=2,
        metal_mpp_stage_buffers=2,
    )
    renders = {}
    for kernel, names in (
        (w4a8_steps_named, ("_g0kal", "_mpp_b_vec", "_nx")),
        (w4a8_steps_temps, ("_h", "_nt", "_cur")),
    ):
        for form, config in (("stepped", _STEPPED), ("staged", staged)):
            msl = renders[kernel.name, form] = render_msl(
                kernel, _w4a8_args(128), config
            )
            for name in names:
                assert re.search(rf"\b{name} \[\[buffer\(\d+\)\]\]", msl), name
                # Only the argument declares it.
                assert not re.search(rf"(int|bool|uint\*|auto) {name}\b", msl), name
    msl = renders[w4a8_steps_named.name, "stepped"]
    assert "bool _g0_kal = false;" in msl
    assert "const bool _mpp_b___vec = " in msl
    assert "const int _nx_ = " in msl
    # The staged form's op reads its handles by the names they're declared under.
    msl = renders[w4a8_steps_named.name, "staged"]
    assert "auto _mpp_b__ = tensor<threadgroup" in msl
    assert re.search(r"_mpp_op_\d+\.run\(_mpp_a, _mpp_b__, ", msl)


def test_stepped_loop_versioned_on_alignment() -> None:
    """With two tiles, the stepped form's reads are as aligned at every K
    tile as at the first (K's origin, the loop's offset, steps by a multiple
    of the words; the codes' outer index moves by whole chunks): the first
    K tile's tests, made before the loop under ``__builtin_expect(..., 1)``,
    pick its copy whose reads take no test or fallback, or the loop as it is.
    With one tile the loop isn't versioned."""
    msl = _stepped_msl(2)
    before, loops = msl.split(
        "    if (__builtin_expect(_g0kal && _mpp_nib_kal, 1)) {\n", 1
    )
    assert "bool _mpp_nib_kal = false;" in before
    assert "_mpp_nib_kal = _mpp_b_vec;" in before
    assert "bool _g0kal = false;" in before and "_g0kal = _g0al;" in before
    aligned, plain = loops.split("\n    } else {\n", 1)
    assert aligned.count("for (int offset_2") == plain.count("for (int offset_2") == 1
    assert "if (_g0al)" not in aligned and "if (_mpp_b_vec)" not in aligned
    assert "_mpp_nib_pf[_i] = *(device const uint4*)_p;" in aligned
    assert "if (_g0al) {" in plain and "if (_mpp_b_vec)" in plain
    assert "//@helion" not in msl
    msl = _stepped_msl(1)
    assert "_kal" not in msl and "//@helion" not in msl


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_stepped_form_offsets_in_the_kernels_index_width(
    index_dtype: torch.dtype,
) -> None:
    """A kernel indexed in 32 bits offsets the stepped form's activation
    words and code chunks in 32 bits, its bounds and liveness tests kept in
    64, and divides its K tile's offset into the group index in 32 bits
    (``msl_ast_walker.index_quotients``); a 64-bit one keeps them 64-bit."""
    narrow = index_dtype == torch.int32
    kernel = with_index_type(w4a8_steps, index_dtype)
    msl = render_msl(kernel, _w4a8_args(128), _STEPPED)
    assert ("const int _g0s = (int)(512);" in msl) == narrow
    assert ("const long _g0s = (long)(512);" in msl) != narrow
    assert ("(uint)((long)(offset_0)) * (uint)(512)" in msl) == narrow
    assert ("const uint _mpp_b_row = (uint)(256) / 2u;" in msl) == narrow
    assert ("_mpp_b_src + (_r * _mpp_b_row + _c * 16u)" in msl) == narrow
    assert "const bool _mpp_b_ok = 0 <= _mpp_b_x0 && _mpp_b_x0 < (long)(2);" in msl
    width = "int" if narrow else "long"
    # The K loop's quotient, and the prefetch's at the next K tile's offset.
    assert (
        f"auto floordiv = c10::metal::floor_divide(static_cast<{width}>(offset_2), 256);"
        in msl
    )
    assert (
        f"auto _nx_floordiv = c10::metal::floor_divide(static_cast<{width}>(_nx), 256);"
        in msl
    )


def test_stepped_form_keeps_64_bits_past_a_tensors_span() -> None:
    """32-bit indexing checks a tensor's ``numel``, which a strided view's
    offsets may pass: with the codes' K steps 2**31 bytes apart, or a K
    loop over the 4-bit view rather than stepped, the offsets and the
    quotient keep 64 bits."""
    kernel = with_index_type(w4a8_steps)
    xq, wks, s = _w4a8_args(128)
    # Meta tensors: the view's span, without its storage.
    meta = torch.device("meta")
    wide = torch.empty_strided(
        wks.size(), (2**31, 128, 1), dtype=wks.dtype, device=meta
    )
    assert _spans_fit((xq, wks, s)) and not _spans_fit((xq, wide, s))
    msl = render_msl(kernel, (xq.to(meta), wide, s.to(meta)), _STEPPED)
    assert "const long _g0s = (long)(512);" in msl
    assert "static_cast<long>(offset_2), 256)" in msl
    view = render_msl(kernel, (xq, wks, s), helion.Config(block_sizes=[64, 64]))
    assert "tensor<device int4b_format" in view
    assert "static_cast<long>(offset_2), 256)" in view
    # The launch keys on the spans where the shader depends on them.
    for config, keyed in (
        (_STEPPED, True),
        (helion.Config(block_sizes=[64, 64]), False),
    ):
        entry = kernel.bind((xq, wks, s)).compile_config(config)
        (launched,) = (
            v for v in entry.__globals__.values() if isinstance(v, _MetalKernel)
        )
        assert launched._keys_spans == keyed


def test_flat_threadgroup() -> None:
    """``metal_flat_threadgroup`` launches the 8 x 16 layout's threads as one
    row of 128 (the launcher's ``_block_dims``, beside the layout in its
    ``_thread_layout``), and each thread takes its place in the layout from
    its index in the row, x fastest; with the N tiles along the grid's x the
    layout is 16 x 8.  Without the key the launch is the layout's own."""
    config = {
        "block_sizes": [64, 64],
        "num_warps": 4,
        "metal_mpp_stage_nibbles": 3,
        "metal_mpp_stage_buffers": 2,
    }
    args = _w4a8_args(128)
    code, msl = render_code_and_msl(w4a8_steps, args, helion.Config(**config))
    assert "_block_dims=(8, 16, 1)" in code
    assert "uint3 tid [[thread_position_in_threadgroup]]" in msl
    assert "_flat_tid" not in msl
    for extra, (tx, ty) in (
        ({}, (8, 16)),
        ({"pid_type": "xyz", "loop_orders": [[1, 0]]}, (16, 8)),
    ):
        code, msl = render_code_and_msl(
            w4a8_steps,
            args,
            helion.Config(**config, **extra, metal_flat_threadgroup=True),
        )
        assert f"_block_dims=(128, 1, 1), _thread_layout=({tx}, {ty}, 1)" in code
        assert "[[required_threads_per_threadgroup(128, 1, 1)]]" in msl
        assert "uint _flat_tid [[thread_index_in_threadgroup]]" in msl
        assert (
            f"const uint3 tid = uint3(_flat_tid % {tx}, (_flat_tid / {tx}) % {ty}, "
            "_flat_tid / 128);"
        ) in msl
        assert f"constexpr uint _TG_SIZE_X = {tx};" in msl
        assert f"constexpr uint _TG_SIZE_Y = {ty};" in msl
        assert "thread_position_in_threadgroup" not in msl
    # A recorder that wraps the launch with its four arguments, as MLX export
    # tooling does, sees the row and captures the shader that lays it out.
    recorded = []

    def record(
        self: _MetalKernel,
        grid: tuple[int, ...],
        block_dims: tuple[int, int, int],
        launch_args: tuple[object, ...],
        by_value: tuple[int, ...],
    ) -> None:
        recorded.append(self.capture(grid, block_dims, launch_args, by_value))

    flat = helion.Config(**config, metal_flat_threadgroup=True)
    entry = w4a8_steps.bind(args).compile_config(flat)
    with patch.object(_MetalKernel, "launch", record):
        entry(*args)
    (launch,) = recorded
    assert launch.threadgroup == (128, 1, 1)
    assert "_flat_tid % 8, (_flat_tid / 8) % 16" in launch.source


def test_two_tiles_barrier_before_an_enclosing_loops_next_entry() -> None:
    """A K loop whose copies alternate two tiles restarts its parity at each
    entry: inside a persistent launch's loop over tiles, a barrier after the
    K loop keeps the next tile's first copy behind every SIMD group's last
    read."""
    msl = render_msl(
        w4a8_steps,
        _w4a8_args(128, k=768),
        helion.Config(
            block_sizes=[64, 64],
            num_warps=4,
            pid_type="persistent_interleaved",
            metal_mpp_stage_nibbles=2,
            metal_mpp_stage_buffers=2,
        ),
    )
    _, loop = msl.split("for (int offset_2", 1)
    end = loop.index("\n        }\n")
    assert loop[end:].split("\n", 3)[2].strip() == (
        "threadgroup_barrier(mem_flags::mem_threadgroup);"
    ), loop[end : end + 200]


@pytest.mark.m5
def test_int8_chain_past_two_to_the_24_refused() -> None:
    """Codes staged as int8 make the op an int8 x int8 one, whose int32 sum
    rounds past 2**24 before the M5: an accumulator the op carries across a
    K loop that long is refused, saying so; a fold's per-tile products and a
    shorter K loop stage as before."""
    long_k = (
        torch.randint(-127, 128, (64, 16384), dtype=torch.int8),
        torch.randint(0, 256, (128, 8192), dtype=torch.uint8),
    )
    for stage in (1, 3):
        with pytest.raises(exc.BackendUnsupported, match=r"2\*\*24"):
            render_msl(
                codes_acc,
                long_k,
                helion.Config(
                    block_sizes=[64, 64, 256],
                    num_warps=4,
                    metal_matmul="mpp",
                    metal_mpp_stage_nibbles=stage,
                ),
            )
    # A fill near 2**24 reaches it in fewer codes.
    with pytest.raises(exc.BackendUnsupported, match=r"2\*\*24"):
        render_msl(
            codes_acc_from,
            _codes_args(64, torch.int8),
            helion.Config(
                block_sizes=[64, 64, 128],
                num_warps=4,
                metal_matmul="mpp",
                metal_mpp_stage_nibbles=1,
            ),
        )
    short = render_msl(
        codes_acc,
        _codes_args(64, torch.int8),
        helion.Config(
            block_sizes=[64, 64, 128],
            num_warps=4,
            metal_matmul="mpp",
            metal_mpp_stage_nibbles=1,
        ),
    )
    assert "_mpp_nib" in short


def test_steps_fit_after_the_sequences() -> None:
    """The form-3 tile check runs on the flattened block sizes: a nested
    spelling fits and fails as the flat one does, a search config's all-zero
    num_threads is checked (and repaired when fixing), and threads of the
    config's own, or sizes the list doesn't hold, leave the check to
    codegen."""
    spec = cpu_bind(w4a8_steps, _w4a8_args(128)).config_spec
    nested = helion.Config(
        block_sizes=[[64, 64]], num_warps=4, metal_mpp_stage_nibbles=3
    )
    spec.normalize(nested)
    assert nested.config[METAL_MPP_STAGE_NIBBLES] == 3
    with pytest.raises(exc.InvalidConfig, match="16 rows"):
        spec.normalize(
            helion.Config(
                block_sizes=[[64, 128]], num_warps=4, metal_mpp_stage_nibbles=3
            )
        )
    searched = helion.Config(
        block_sizes=[64, 128],
        num_threads=[0, 0],
        num_warps=4,
        metal_mpp_stage_nibbles=3,
    )
    spec.normalize(searched, _fix_invalid=True)
    assert searched.config[METAL_MPP_STAGE_NIBBLES] == 1
    assert steps_fit(spec, {"block_sizes": [64], "metal_mpp_stage_nibbles": 3})
    assert steps_fit(
        spec,
        {"block_sizes": [32, 64], "num_threads": [8, 16], "num_warps": 4},
    )


def test_odd_k_stages_nothing() -> None:
    """A K loop ending in an odd code takes no 4-bit view (the codes stay a
    computed operand), so no form has a view to stage: each key value is
    refused, saying so."""
    odd = (
        torch.randint(-127, 128, (64, 271), dtype=torch.int8),
        torch.randint(0, 256, (128, 136), dtype=torch.uint8),
    )
    config = {"block_sizes": [64, 32, 64], "num_warps": 4, "metal_matmul": "mpp"}
    for stage in (1, 2, 3):
        with pytest.raises(exc.BackendUnsupported, match="no MPP matmul reads"):
            render_msl(
                codes_acc, odd, helion.Config(**config, metal_mpp_stage_nibbles=stage)
            )


def test_stepped_words_carried_only_over_fixed_rows() -> None:
    """The stepped form carries the activation's words from a K tile's last
    step to the next tile's first only where the view's rows stay put across
    the K loop: rows that move with K reload each tile's first words, and
    none are read before the loop."""
    config = helion.Config(
        block_sizes=[64, 64, 128],
        num_warps=4,
        metal_matmul="mpp",
        metal_mpp_stage_nibbles=3,
        metal_mpp_stage_buffers=2,
    )
    fixed = render_msl(codes_acc, _codes_args(64, torch.int8), config)
    head, loop = fixed.split("for (int offset_2", 1)
    assert "_g0w0_0;" in head
    # The last step reads the next K tile's first words, a block of codes on.
    assert "? 128 : _g0kk" in loop
    moving = render_msl(codes_acc_moving, _codes_args(64, torch.int8), config)
    head, loop = moving.split("for (int offset_2", 1)
    assert "_g0w0_0;" not in head
    assert "_g0w0_0;" in loop and "? 128 : _g0kk" not in loop


def test_stepped_rows_past_the_live_ones_masked_by_word() -> None:
    """An M that the tile doesn't divide (508 rows over 64) zeroes the
    gathered rows past the live ones, where something reads them, with one
    mask per row, ANDed into each of the row's words, not a select per
    element; where nothing does (``mpp_matmul.rows_unobserved``, as in
    ``w4a8_steps``) and at a whole M there is no mask."""
    config = helion.Config(
        block_sizes=[64, 64],
        num_warps=4,
        metal_mpp_stage_nibbles=3,
        metal_mpp_stage_buffers=2,
    )
    assert "_g0mk" not in render_msl(w4a8_steps, _w4a8_args(508), config)
    with patch.object(mpp_matmul, "rows_unobserved", return_value=False):
        partial = render_msl(w4a8_steps, _w4a8_args(508), config)
    assert "const uint _g0mk0 = " in partial and "const uint _g0mk1 = " in partial
    # One AND per word, into a masked copy the extracts read.
    assert "_g0w0_0m = _g0w0_0 & _g0mk0;" in partial
    assert "as_type<char4>(_g0w0_0m)." in partial
    assert "(char)0" not in partial
    whole = render_msl(w4a8_steps, _w4a8_args(512), config)
    assert "_g0mk" not in whole


def test_stepped_form_refuses_a_k_tail() -> None:
    """The gather reads whole K steps of the activation's rows: a K loop
    with a partial last tile is refused, saying so."""
    with pytest.raises(exc.BackendUnsupported, match="aren't all whole"):
        render_msl(
            codes_acc,
            (
                torch.randint(-127, 128, (64, 384), dtype=torch.int8),
                torch.randint(0, 256, (128, 192), dtype=torch.uint8),
            ),
            helion.Config(
                block_sizes=[64, 64, 256], num_warps=4, metal_mpp_stage_nibbles=3
            ),
        )


def test_two_int8_tiles_too_large() -> None:
    """Two int8 tiles of 64 rows of a 256-code K tile need more threadgroup
    memory than Metal gives a threadgroup: the config fails, saying so."""
    with pytest.raises(exc.BackendUnsupported, match="threadgroup memory"):
        render_msl(
            w4a8_steps,
            _w4a8_args(128),
            helion.Config(
                block_sizes=[64, 64],
                num_warps=4,
                metal_mpp_stage_nibbles=1,
                metal_mpp_stage_buffers=2,
            ),
        )


@helion.kernel(**S)
def centered_nibbles_acc(xq: torch.Tensor, wpt: torch.Tensor) -> torch.Tensor:
    """Unsigned 4-bit codes centered by subtracting 8 (``(nib - 8)``) beside an
    int8 lhs: lowered through int8-expanded staging (forms 1 and 3), not raw
    ``int4b_format``."""
    m, k = xq.size()
    n = wpt.size(0)
    out = torch.empty([m, n], dtype=I32, device=xq.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=I32)
        for tk in hl.tile(k, block_size=256):
            byte = wpt[tn, tk.index // 2].to(I32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            acc = acc + hl.dot(xq[tm, tk], (nib - 8).to(torch.int8).T, out_dtype=I32)
        out[tm, tn] = acc
    return out


@helion.kernel(**S)
def centered_nibbles_half(x: torch.Tensor, wpt: torch.Tensor) -> torch.Tensor:
    """``(nib - 8).to(float16)`` beside a float16 lhs must not take raw
    two's-complement ``int4b_format``."""
    m, k = x.size()
    n = wpt.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k, block_size=64):
            byte = wpt[tn, tk.index // 2].to(I32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            acc = acc + hl.dot(x[tm, tk], (nib - 8).to(torch.float16).T, out_dtype=F32)
        out[tm, tn] = acc
    return out


@pytest.mark.m5
def test_centered_unsigned_nibbles() -> None:
    """Centered unsigned 4-bit codes ``(nib - 8).to(torch.int8)`` enter
    ``nibble_matmuls`` and lower cleanly under forms 1 and 3 (omitting the
    ``0x88888888u``/``0x08080808u`` sign-bit XOR and padding partial tiles with
    ``0x88888888u``); default form 0 stays computed, form 2 is refused, and
    float16 operands do not treat ``(nib - 8)`` as ``int4b_format``."""
    args = (
        torch.randint(-127, 128, (64, 512), dtype=torch.int8),
        torch.randint(0, 256, (128, 256), dtype=torch.uint8),
    )
    spec = cpu_bind(centered_nibbles_acc, args).config_spec
    assert len(kernel_facts(spec).nibble_matmuls) == 1
    assert kernel_facts(spec).nibble_centered is True
    assert spec._flat_fields()[METAL_MPP_STAGE_NIBBLES] == EnumFragment((0, 1, 3))

    # Form 2 (raw packed bytes) is excluded from search and refused by normalize
    # on explicit MPP configs, while omitting metal_matmul still lets
    # MatmulFallback retry and non-MPP configs drop the key cleanly.
    with pytest.raises(exc.InvalidConfig, match="metal_mpp_stage_nibbles"):
        spec.normalize(
            helion.Config(
                block_sizes=[64, 64],
                num_warps=4,
                metal_matmul="mpp",
                metal_mpp_stage_nibbles=2,
            )
        )
    omitted = helion.Config(
        block_sizes=[64, 64], num_warps=4, metal_mpp_stage_nibbles=2
    )
    spec.normalize(omitted)
    assert omitted.config[METAL_MPP_STAGE_NIBBLES] == 2
    repaired = helion.Config(
        block_sizes=[64, 64], num_warps=4, metal_mpp_stage_nibbles=2
    )
    spec.normalize(repaired, _fix_invalid=True)
    assert repaired.config[METAL_MPP_STAGE_NIBBLES] == 1
    for non_mpp in ("scalar", "fragment"):
        cfg = spec.normalized_config(
            helion.Config(
                block_sizes=[64, 64],
                metal_matmul=non_mpp,
                metal_mpp_stage_nibbles=2,
            )
        )
        assert METAL_MPP_STAGE_NIBBLES not in cfg.config

    # A kernel mixing a two's-complement dot and a centered dot keeps form 2.
    @helion.kernel(**S)
    def mixed_signed_and_centered(
        xq: torch.Tensor, w_twos: torch.Tensor, w_cent: torch.Tensor
    ) -> torch.Tensor:
        m, k = xq.size()
        n = w_twos.size(0)
        out = torch.empty([m, n], dtype=I32, device=xq.device)
        for tm, tn in hl.tile([m, n]):
            acc0 = hl.zeros([tm, tn], dtype=I32)
            acc1 = hl.zeros([tm, tn], dtype=I32)
            for tk in hl.tile(k, block_size=256):
                b0 = w_twos[tn, tk.index // 2].to(I32)
                n0 = (b0 >> ((tk.index % 2) * 4)[None, :]) & 0xF
                acc0 = hl.dot(xq[tm, tk], ((n0 ^ 8) - 8).to(torch.int8).T, acc=acc0)
                b1 = w_cent[tn, tk.index // 2].to(I32)
                n1 = (b1 >> ((tk.index % 2) * 4)[None, :]) & 0xF
                acc1 = hl.dot(xq[tm, tk], (n1 - 8).to(torch.int8).T, acc=acc1)
            out[tm, tn] = acc0 + acc1
        return out

    mixed_spec = cpu_bind(
        mixed_signed_and_centered, (args[0], args[1], args[1])
    ).config_spec
    assert kernel_facts(mixed_spec).nibble_centered is False
    assert mixed_spec._flat_fields()[METAL_MPP_STAGE_NIBBLES] == EnumFragment(
        (0, 1, 2, 3)
    )

    # Default (form 0): computed int8 operand, never raw int4b_format.
    default_msl = render_msl(
        centered_nibbles_acc, args, helion.Config(block_sizes=[64, 64], num_warps=4)
    )
    assert "int4b_format" not in default_msl

    # Form 1 (unpermuted int8 tile) omits ^ 0x08080808u and uses 0x88888888u zero fill.
    f1_msl = render_msl(
        centered_nibbles_acc,
        args,
        helion.Config(block_sizes=[64, 64], num_warps=4, metal_mpp_stage_nibbles=1),
    )
    assert "_e0 = ((_e0) + 0x78787878u) ^ 0x80808080u;" in f1_msl
    assert "0x08080808u" not in f1_msl
    assert "uint4(0x88888888u)" in f1_msl
    # Non-stepped MPP element-loop stores still use _RunStore.
    non_stepped_msl = render_msl(
        w4a8_steps,
        _w4a8_args(128),
        helion.Config(block_sizes=[64, 64], num_warps=4, metal_mpp_stage_nibbles=1),
    )
    assert "_rs_o" in non_stepped_msl

    # Form 3 (stepped) omits ^ 0x88888888u and skips _RunStore.
    f3_msl = render_msl(
        centered_nibbles_acc,
        args,
        helion.Config(
            block_sizes=[64, 64],
            num_warps=4,
            metal_mpp_stage_nibbles=3,
            metal_mpp_stage_buffers=2,
        ),
    )
    assert "const uint4 _u = _mpp_nib_pf[_i];" in f3_msl
    assert "^ 0x88888888u" not in f3_msl
    assert "_rs_o" not in f3_msl

    # Partial-N centered tile uses masked byte insertion with 0x80u odd-nibble fill.
    partial_args = (
        torch.randint(-127, 128, (64, 512), dtype=torch.int8),
        torch.randint(0, 256, (100, 256), dtype=torch.uint8),
    )
    part_msl = render_msl(
        centered_nibbles_acc,
        partial_args,
        helion.Config(block_sizes=[64, 64], num_warps=4, metal_mpp_stage_nibbles=1),
    )
    assert "| 0x80u;" in part_msl and "uint4(0x88888888u)" in part_msl

    # float16 (nib - 8) is never lowered as hardware two's-complement int4b_format.
    half_args = (
        torch.randn((64, 128), dtype=torch.float16),
        torch.randint(0, 256, (128, 64), dtype=torch.uint8),
    )
    half_msl = render_msl(
        centered_nibbles_half,
        half_args,
        helion.Config(block_sizes=[64, 64], num_warps=4),
    )
    assert "int4b_format" not in half_msl


def test_step_grid_and_small_m_seeds() -> None:
    """``step_grid`` selects 2-D ``(sg_m, sg_n)`` grids and partial-M single
    tiles, ``MetalNibbleStageHeuristic`` seeds stepped tiles from ``MIN_ROWS``
    (16), and codegen offsets the staged B pointer by ``_mst0_n0 * pitch`` for
    2-D grids and guards idle SIMD groups with ``_mst0_m0 < block_m``."""
    assert step_grid(64, 64, 4) == (4, 1, 64)
    assert step_grid(128, 64, 8) == (8, 1, 64)
    assert step_grid(32, 64, 4) == (2, 2, 32)
    assert step_grid(64, 64, 8) == (4, 2, 32)
    assert step_grid(16, 64, 2) == (1, 2, 32)
    assert step_grid(32, 32, 2) == (2, 1, 32)
    assert step_grid(32, 32, 4) is None
    assert step_grid(128, 64, 4) is None
    assert step_grid(64, 128, 4) is None
    assert step_grid(24, 64, 4, single_m_tile=True) == (2, 2, 32)
    assert step_grid(24, 32, 2, single_m_tile=True) == (2, 1, 32)
    assert step_grid(48, 64, 4, single_m_tile=True) == (4, 1, 64)
    assert step_grid(16, 64, 4, single_m_tile=True) == (2, 2, 32)
    assert step_grid(48, 64, 4, single_m_tile=False) is None

    # Static N cut below block_n (M=24, N=48): steps_fit rejects [32, 64] on 4
    # warps and the heuristic drops the 64-column seed, keeping only [32, 32].
    n48_args = (
        torch.randint(-127, 128, (24, 512), dtype=torch.int8),
        torch.randint(0, 256, (2, 48, 128), dtype=torch.uint8),
        torch.randn(2, 48),
    )
    spec_n48 = cpu_bind(w4a8_steps, n48_args).config_spec
    assert not steps_fit(
        spec_n48,
        {"block_sizes": [32, 64], "num_warps": 4, METAL_MPP_STAGE_NIBBLES: 3},
    )
    n48_cols = {
        c.config["block_sizes"][1]
        for c in spec_n48.compiler_seed_configs
        if c.config.get(METAL_MPP_STAGE_NIBBLES) == 3
    }
    assert n48_cols == {32}

    # Static M=8, N=24 with block_sizes=[8, 32], num_warps=1: op_dims bumps the
    # cut N=24 to 32 (since both 8 and 24 are non-multiples of 16), so both
    # steps_fit and codegen accept (1, 1, 32).
    m8_n24_args = (
        torch.randint(-127, 128, (8, 512), dtype=torch.int8),
        torch.randint(0, 256, (2, 24, 128), dtype=torch.uint8),
        torch.randn(2, 24),
    )
    spec_m8_n24 = cpu_bind(w4a8_steps, m8_n24_args).config_spec
    cfg_m8_n24 = helion.Config(
        block_sizes=[8, 32], num_warps=1, metal_mpp_stage_nibbles=3
    )
    assert steps_fit(spec_m8_n24, cfg_m8_n24.config)
    assert "matmul2d_descriptor(16, 32, 32," in render_msl(
        w4a8_steps, m8_n24_args, cfg_m8_n24
    )

    # Dynamic M with K and N specialized (m_extent is None, nibble_matmuls
    # populated): steps_fit does not treat the M size hint as a single-tile
    # static bound, refusing [32, 64] on 8 warps and repairing it to form 1.
    @helion.kernel(backend="metal", static_shapes=False)
    def w4a8_dyn_m(xq: torch.Tensor, wpt: torch.Tensor) -> torch.Tensor:
        m, k = xq.size()
        hl.specialize(k)
        hl.specialize(wpt.size())
        hl.specialize(wpt.stride())
        hl.specialize(xq.stride())
        n = wpt.size(0)
        out = torch.empty([m, n], dtype=I32, device=xq.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=I32)
            for tk in hl.tile(k, block_size=256):
                byte = wpt[tn, tk.index // 2].to(I32)
                nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
                acc = hl.dot(xq[tm, tk], ((nib ^ 8) - 8).to(torch.int8).T, acc=acc)
            out[tm, tn] = acc
        return out

    dyn_args = (
        torch.randint(-127, 128, (24, 512), dtype=torch.int8),
        torch.randint(0, 256, (128, 256), dtype=torch.uint8),
    )
    spec_dyn = cpu_bind(w4a8_dyn_m, dyn_args).config_spec
    assert len(kernel_facts(spec_dyn).nibble_matmuls) == 1
    assert kernel_facts(spec_dyn).nibble_extents[0][0] is None
    bad_dyn = helion.Config(
        block_sizes=[32, 64], num_warps=8, metal_mpp_stage_nibbles=3
    )
    assert not steps_fit(spec_dyn, bad_dyn.config)
    spec_dyn.normalize(bad_dyn, _fix_invalid=True)
    assert bad_dyn.config[METAL_MPP_STAGE_NIBBLES] == 1
    # Every dynamic-M heuristic seed fits codegen's non-single-tile rule.
    for seed in spec_dyn.compiler_seed_configs:
        if seed.config.get(METAL_MPP_STAGE_NIBBLES) == 3:
            assert steps_fit(spec_dyn, seed.config)

    # Fixed M=8 block with N=24 and tunable N block 32: steps_fit does not
    # reject before codegen's op_dims % 16 bump turns N=24 into 32.
    @helion.kernel(**S)
    def w4a8_fixed_m8(
        xq: torch.Tensor, wks: torch.Tensor, s: torch.Tensor
    ) -> torch.Tensor:
        m, k = xq.size()
        n = wks.size(1)
        out = torch.empty([m, n], dtype=F32, device=xq.device)
        for tm, tn in hl.tile([m, n], block_size=[8, None]):
            acc = hl.zeros([tm, tn], dtype=F32)
            for tk in hl.tile(k, block_size=256):
                byte = wks[tk.begin // 256, tn, (tk.index - tk.begin) // 2].to(I32)
                nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
                d = hl.dot(xq[tm, tk], ((nib ^ 8) - 8).to(torch.int8).T, out_dtype=I32)
                acc = acc + d.to(F32) * s[tk.begin // 256, tn][None, :]
            out[tm, tn] = acc
        return out

    spec_fixed_m8 = cpu_bind(w4a8_fixed_m8, m8_n24_args).config_spec
    cfg_fixed_m8 = helion.Config(
        block_sizes=[32], num_threads=[4], num_warps=1, metal_mpp_stage_nibbles=3
    )
    assert steps_fit(spec_fixed_m8, cfg_fixed_m8.config)

    # Heuristic seeds at M=16, 24 (2x2 + 2x1) and M=48 (4x1 + 2x1).
    for rows, expected_first in (
        (16, ([16, 64], 4)),
        (24, ([32, 64], 4)),
        (48, ([64, 64], 4)),
    ):
        spec = cpu_bind(w4a8_steps, _w4a8_args(rows)).config_spec
        assert MetalNibbleStageHeuristic.name in spec.autotuner_heuristics
        staged = [
            (c.config["block_sizes"][:2], c.config["num_warps"])
            for c in spec.compiler_seed_configs
            if c.config.get(METAL_MPP_STAGE_NIBBLES) == 3
        ]
        assert staged[0] == expected_first

    # M=24 on 32x64 w4 emits a (2, 2) grid of 16x32 ops with N offset (both M
    # sub-tiles 0..15 and 16..23 are active, so no idle-SG branch).
    msl24 = render_msl(
        w4a8_steps,
        _w4a8_args(24),
        helion.Config(
            block_sizes=[32, 64],
            num_warps=4,
            metal_mpp_stage_nibbles=3,
            metal_mpp_stage_buffers=2,
        ),
    )
    assert "matmul2d_descriptor(16, 32, 32," in msl24
    assert "(_mst0_n0) * 144" in msl24
    assert "(offset_0) + (_mst0_m0) < 24" not in msl24

    # M=48 on 64x64 w4 emits a (4, 1) grid of 16x64 ops with idle-SG skip (SG 3
    # at m0=48 lies wholly past M=48); M=508 (508 % 64 = 60 > 48) omits it.
    msl48 = render_msl(
        w4a8_steps,
        _w4a8_args(48),
        helion.Config(
            block_sizes=[64, 64],
            num_warps=4,
            metal_mpp_stage_nibbles=3,
            metal_mpp_stage_buffers=2,
        ),
    )
    assert "matmul2d_descriptor(16, 64, 32," in msl48
    assert "if ((offset_0) + (_mst0_m0) < 48) {" in msl48
    msl508 = render_msl(
        w4a8_steps,
        _w4a8_args(508),
        helion.Config(
            block_sizes=[64, 64],
            num_warps=4,
            metal_mpp_stage_nibbles=3,
            metal_mpp_stage_buffers=2,
        ),
    )
    assert "(offset_0) + (_mst0_m0) < 508" not in msl508
