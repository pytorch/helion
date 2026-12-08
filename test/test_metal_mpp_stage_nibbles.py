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

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal._constants import NIBBLE_PAD
from helion._compiler.metal.nibble_stage_heuristic import MIN_ROWS
from helion._compiler.metal.nibble_stage_heuristic import MetalNibbleStageHeuristic
from helion._compiler.metal.search_surface import METAL_MPP_STAGE_BUFFERS
from helion._compiler.metal.search_surface import METAL_MPP_STAGE_NIBBLES
from helion._compiler.metal.search_surface import kernel_facts
from helion._compiler.metal.search_surface import steps_fit
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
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
    half = cpu_bind(codes_acc, _codes_args(64, torch.float16)).config_spec
    assert not kernel_facts(half).nibble_matmuls
    assert METAL_MPP_STAGE_NIBBLES not in half._flat_fields()
    int8 = cpu_bind(codes_acc, _codes_args(64, torch.int8)).config_spec
    assert METAL_MPP_STAGE_NIBBLES in int8._flat_fields()


def test_seeds_from_min_rows() -> None:
    """Once M reaches MIN_ROWS the seeds step each SIMD group's op over the
    staged codes in two tiles, over each of the heuristic's tiles; the
    default config leaves the key out, reading the view as before the key,
    and below MIN_ROWS the heuristic offers nothing."""
    spec = cpu_bind(w4a8_steps, _w4a8_args(128)).config_spec
    assert METAL_MPP_STAGE_NIBBLES not in spec.default_config().config
    assert MetalNibbleStageHeuristic.name in spec.autotuner_heuristics
    staged = [
        (
            c.config["block_sizes"][:2],
            c.config["num_warps"],
            c.config[METAL_MPP_STAGE_NIBBLES],
            c.config[METAL_MPP_STAGE_BUFFERS],
        )
        for c in spec.compiler_seed_configs
        if c.config.get(METAL_MPP_STAGE_NIBBLES)
    ]
    assert staged == [([64, 64], 4, 3, 2), ([128, 64], 8, 3, 2)]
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
    # The stepped form takes 16 rows per SIMD group: a tile it doesn't fit
    # is refused, or under the search's fixing stages the codes as int8.
    unfit = {"block_sizes": [32, 64], "num_warps": 4, "metal_mpp_stage_nibbles": 3}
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
            "floordiv_nx = c10::metal::floor_divide(static_cast<long>(_nx), 256)"
            in loop
        )
    # The loop's one barrier, after the next K tile's loads, and one after
    # the loop, before an enclosing loop's next entry writes a tile again.
    body, after = loop.split("\n    }\n", 1)
    assert body.count("threadgroup_barrier") == 1
    assert body.index("_mpp_nib_pf[_i] = *(device") < body.index("threadgroup_barrier")
    assert after.lstrip().startswith("threadgroup_barrier")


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
    msl = render_msl(
        w4a8_steps,
        _w4a8_args(128),
        helion.Config(
            block_sizes=[64, 64],
            num_warps=4,
            metal_mpp_stage_nibbles=3,
            metal_mpp_stage_buffers=buffers,
        ),
    )
    assert "tensor<device int4b_format" not in msl
    assert (
        "matmul2d<matmul2d_descriptor(16, 64, 32, false, true, false, "
        "matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup>"
    ) in msl
    assert "_d[0] = ((_u & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;" in msl
    assert "_d[1] = (((_u >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;" in msl
    assert "uint _g0w0_1;" in msl and "if (_g0al) {" in msl
    loop = "_h" if buffers == 2 else "_sq"
    rolled = (
        f"#pragma clang loop unroll(disable)\n"
        f"{' ' * 12}for (int {loop} = 0; {loop} < 2; {loop}++) {{"
    )
    assert rolled in msl
    steps = "#pragma clang loop unroll(full)\n"
    assert msl.count("for (int _s = 0; _s < 4; _s++) {") == 2
    assert "_s < 8" not in msl and steps in msl
    _, loop = msl.split("for (int offset_2", 1)
    body, after = loop.split("\n    }\n", 1)
    if buffers == 2:
        slots = 64 * (128 + NIBBLE_PAD) // 4
        assert f"threadgroup uint _mpp_nib[{2 * slots}]" in msl
        # One barrier a half, and one after the loop.
        assert body.count("threadgroup_barrier") == 1
        assert after.lstrip().startswith("threadgroup_barrier")
        assert "const uint _r = (tid[0]" in body
        # Each thread's activation words of the next K tile's first step.
        assert ": (offset_2 + _BLOCK_SIZE_2 < 512 ? 256 : _kk);" in body.replace(
            "(offset_2) + (_BLOCK_SIZE_2) < (512)", "offset_2 + _BLOCK_SIZE_2 < 512"
        )
    else:
        assert body.count("threadgroup_barrier") == 2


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
    assert "? 128 : _kk" in loop
    moving = render_msl(codes_acc_moving, _codes_args(64, torch.int8), config)
    head, loop = moving.split("for (int offset_2", 1)
    assert "_g0w0_0;" not in head
    assert "_g0w0_0;" in loop and "? 128 : _kk" not in loop


def test_stepped_rows_past_the_live_ones_masked_by_word() -> None:
    """An M that the tile doesn't divide (508 rows over 64) zeroes the
    gathered rows past the live ones with one mask per row, ANDed into each
    of the row's words, not a select per element; a whole M has no mask."""
    config = helion.Config(
        block_sizes=[64, 64],
        num_warps=4,
        metal_mpp_stage_nibbles=3,
        metal_mpp_stage_buffers=2,
    )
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
