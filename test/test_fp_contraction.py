"""``Settings.fp_contraction``: no FMA contraction of float multiply-adds.

``fp_contraction=False`` compiles a Triton kernel with ``enable_fp_fusion=False``
and a CuTe kernel with libNVVM's ``-fma=0`` and ptxas's ``--fmad=false``, and
keeps the CuTe backend's ``fuse_fma`` rewrite out of it. The CPU tests read
the launch each backend renders and the PTX and SASS an offline CuTe compile
produces; the ``cuda`` tests run the kernels: ``x * y + z`` then rounds the
product and the sum on their own, as eager's two ops do, on every config.

Integer-to-bf16 conversions also have two rounding steps, independent of
the FMA setting. Inspect optimized IR because a pair of source casts can
still compile to a directly rounded integer conversion.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest import mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import helion
from helion import exc
from helion._compat import gluon_api_available
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.passes import pipeline
from helion._compiler.device_function import DeviceFunction
from helion._compiler.triton.backend import TritonBackend
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_render_target
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import default_cute_mma_support
from helion._testing.cute_codegen import kernel_body
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import cpu_codegen  # noqa: F401
from helion._testing.triton_codegen import gluon_cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl
from helion.runtime.settings import Settings

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only

NO_CONTRACTION_LAUNCH = (
    ", cute_compile_options=\"nvvm-options=-fma=0 --ptxas-options='--fmad=false'\""
)


def _mul_add(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * y[tile] + z[tile]
    return out


def _mul_add_div(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * y[tile] + z[tile] / x[tile]
    return out


def _exp_square_plus_sigmoid(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        e = torch.exp(x[tile])
        out[tile] = e * e + torch.sigmoid(y[tile])
    return out


def _rounded_product(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        product = (x[tile] * y[tile]).to(torch.bfloat16).to(torch.float32)
        out[tile] = product + y[tile]
    return out


def _rms_norm(
    x: torch.Tensor,
    bias: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.empty_like(x)
    z = torch.empty_like(x)
    for j in hl.tile(x.size(1)):
        y[0, j] = x[0, j] + bias[j]
    hl.barrier()
    for row in hl.tile(x.size(0), block_size=1):
        f = y[row, :].float()
        inv = torch.rsqrt((f * f).mean(dim=-1) + eps)
        z[row, :] = (f * inv[:, None]).to(y.dtype) * weight[None, :]
    return y, z


def _kernel(fn: object, backend: str, contraction: bool) -> helion.Kernel:
    return helion.kernel(
        fn,
        backend=backend,
        static_shapes=True,
        autotune_effort="none",
        fp_contraction=contraction,
    )


def _cute_render(fn: object, args: tuple[torch.Tensor, ...], contraction: bool) -> str:
    with cpu_target():
        bound = cpu_bind(_kernel(fn, "cute", contraction), args)
        return bound.to_code(bound.config_spec.default_config())


def test_contraction_is_on_unless_the_setting_or_environment_turns_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert Settings().fp_contraction is True
    assert Settings(fp_contraction=False).fp_contraction is False
    monkeypatch.setenv("HELION_FP_CONTRACTION", "0")
    assert Settings().fp_contraction is False


@pytest.mark.usefixtures("cpu_codegen")
@skipIfRefEager("to_code not supported in ref eager mode")
def test_triton_compiles_the_kernel_without_fp_fusion() -> None:
    # The launch passes the option to triton.compile with num_warps:
    #     _launcher(_helion__mul_add, ..., num_warps=4, num_stages=1,
    #               enable_fp_fusion=False)
    x = torch.empty(1024)
    launches = {}
    for contraction in (True, False):
        bound = _kernel(_mul_add, "triton", contraction).bind((x, x, x))
        code = bound.to_code(bound.config_spec.default_config())
        (launches[contraction],) = re.findall(r"_launcher\(.*\)", code)
    assert launches[False] == f"{launches[True][:-1]}, enable_fp_fusion=False)"


@skipUnlessBackends(["cute"])
@skipIfRefEager("to_code not supported in ref eager mode")
def test_cute_compiles_the_kernel_with_fma_0() -> None:
    # The default launch names no compile option; without contraction it
    # names libNVVM's -fma=0 and ptxas's --fmad=false.
    x = torch.empty(1024)
    contracting = _cute_render(_mul_add, (x, x, x), True)
    rounded = _cute_render(_mul_add, (x, x, x), False)
    assert "cute_compile_options" not in contracting
    assert NO_CONTRACTION_LAUNCH in rounded
    assert rounded.replace(NO_CONTRACTION_LAUNCH, "") == contracting


@skipUnlessBackends(["cute"])
@skipIfRefEager("to_code not supported in ref eager mode")
def test_cute_keeps_a_product_and_its_sum_apart() -> None:
    # fuse_fma contracts a product of proven-fp32 values read once into the
    # sum that reads it, an explicit FMA that -fma=0 keeps:
    #     v_0 = cute.math.exp(cutlass.Float32(load))
    #     v_3 = cute.math.fma(v_0, v_0, v_2)
    # Without contraction the multiply and the add stay apart:
    #     v_1 = v_0 * v_0
    #     v_3 = v_1 + v_2
    x = torch.empty(1024)
    contracting = kernel_body(_cute_render(_exp_square_plus_sigmoid, (x, x), True))
    rounded = kernel_body(_cute_render(_exp_square_plus_sigmoid, (x, x), False))
    assert "cute.math.fma(" in contracting
    assert "cute.math.fma(" not in rounded
    assert re.search(r"v_\d+ = v_(\d+) \* v_\1\b", rounded)


@pytest.mark.usefixtures("cpu_codegen")
@skipIfRefEager("to_code not supported in ref eager mode")
def test_an_explicit_round_trip_is_kept_on_triton() -> None:
    # (x * y).to(torch.bfloat16).to(torch.float32) rounds the product to
    # bf16 before the add, which no rewrite folds away:
    #     v_1 = tl.cast(v_0, tl.bfloat16)
    #     v_2 = tl.cast(v_1, tl.float32)
    #     load_2 = tl.load(y + indices_0 * 1, None)
    #     v_3 = v_2 + load_2
    x = torch.empty(1024)
    bound = _kernel(_rounded_product, "triton", False).bind((x, x))
    code = bound.to_code(bound.config_spec.default_config())
    rounded = re.search(
        r"(v_\d+) = tl\.cast\(v_\d+, tl\.bfloat16\)\n\s+(v_\d+) = tl\.cast\(\1, "
        r"tl\.float32\)\n",
        code,
    )
    assert rounded is not None, code
    assert re.search(rf"v_\d+ = {rounded[2]} \+ ", code), code


@skipUnlessBackends(["cute"])
@skipIfRefEager("to_code not supported in ref eager mode")
def test_an_explicit_round_trip_is_kept_on_cute() -> None:
    # The same on CuTe:
    #     v_1 = cutlass.BFloat16(v_0)
    #     v_2 = cutlass.Float32(v_1)
    #     v_3 = v_2 + load_2
    x = torch.empty(1024)
    code = kernel_body(_cute_render(_rounded_product, (x, x), False))
    rounded = re.search(
        r"(v_\d+) = cutlass\.BFloat16\(v_\d+\)\n\s+(v_\d+) = cutlass\.Float32\(\1\)\n",
        code,
    )
    assert rounded is not None, code
    assert re.search(rf"v_\d+ = {rounded[2]} \+ ", code), code


def _full_slice_as_bf16(x: torch.Tensor) -> torch.Tensor:
    # A traced helper keeps the full aten.slice between the two casts.
    return x.float()[:].bfloat16()


@helion.kernel(static_shapes=True, autotune_effort="none")
def _integer_to_bf16(
    x: torch.Tensor, y: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    # Separate inputs keep CSE from hiding a contraction in one of the casts.
    out = torch.empty((16, x.numel()), dtype=torch.bfloat16, device=x.device)
    for tile in hl.tile(x.numel(), block_size=128):
        out[0, tile] = x[tile].to(torch.float32).to(torch.bfloat16)
        out[1, tile] = y[tile].to(torch.bfloat16)
        out[2, tile] = u[tile]
        copied = v[tile].float() * 1.0
        for i in hl.grid(1):
            out[3 + i, tile] = copied.to(torch.bfloat16)
        filled = hl.full([tile], x[2], dtype=torch.bfloat16)
        out[4, tile] = filled
        out[5, tile] = torch.where(x[tile] < 0, y[tile], filled)
        out[6, tile] = 16842753
        out[7, tile] = tile.begin + 16842753
        # These operations can all disappear between conversions.
        out[8, tile] = _full_slice_as_bf16(x[tile])
        out[9, tile] = (y[tile].float() ** 1).bfloat16()
        out[10, tile] = u[tile].float().double().bfloat16()
        out[11, tile] = hl.full([tile], y[2].float(), dtype=torch.bfloat16)
        out[12, tile] = torch.where(
            hl.full([tile], True, dtype=torch.bool), x[tile], filled
        )
        out[13, tile] = x[tile].double().float().bfloat16()
        bits = y[tile].float().view(torch.int32)
        out[14, tile] = bits.view(torch.float32).bfloat16()
        # Eager converts an explicit double directly. At 16842753 this
        # gives 16908288, unlike the explicit fp32 step in row 13.
        out[15, tile] = x[tile].double().bfloat16()
    return out


def _integer_midpoints() -> tuple[torch.Tensor, ...]:
    # Immediate neighbors of two bf16 midpoints. FP32 rounds onto the ties,
    # then bf16 rounds the first down and the second up, for either sign.
    values = [
        16842751,
        16842752,
        16842753,
        16842754,
        16973822,
        16973823,
        16973824,
        16973825,
    ]
    signed = values + [-v for v in values]
    return (
        torch.tensor(signed * 8, dtype=torch.int64),
        torch.tensor(signed * 8, dtype=torch.int32),
        torch.tensor([v << 7 for v in values] * 16, dtype=torch.uint32),
        torch.tensor([v << 39 for v in values] * 16, dtype=torch.uint64),
    )


@helion.kernel(static_shapes=True, autotune_effort="none")
def _integer_to_bf16_updates(
    x: torch.Tensor,
    y: torch.Tensor,
    like: torch.Tensor,
    ptrs: torch.Tensor,
    updates: torch.Tensor,
) -> None:
    for tile in hl.tile(x.numel(), block_size=128):
        hl.atomic_add(updates, [0, tile], x[tile])
        hl.atomic_add(updates, [1, tile], y[tile].float())
        hl.atomic_add(updates, [2, tile], tile.begin + 16842753)
        hl.atomic_add(updates, [3, tile], 16842753)
        hl.atomic_cas(like, [tile.begin], x[tile.begin], 16842753)
        # The DSL can keep a filled integer as a Python constant. Its
        # float32 cast may then still carry the original double.
        constant = hl.full([tile], 16842753, dtype=torch.int32)
        hl.atomic_add(updates, [4, tile], constant)
        updates[5, tile] = constant.bfloat16()
        zeros = hl.full([tile], 0.0, dtype=torch.bfloat16)
        updates[6, tile] = torch.where(x[tile] < 0, constant, zeros)
        large = hl.full([tile], 2**62 + 2**54 + 2**38 + 1, dtype=torch.int64)
        updates[7, tile] = large.bfloat16()
        members = hl.stacktensor_like(like, ptrs[0])
        members[tile] = tile.begin + 16842753
        others = hl.stacktensor_like(like, ptrs[1])
        others[tile] = 16842753


def _update_args() -> tuple[torch.Tensor, ...]:
    # Compile only. No pointer table entry is dereferenced on the host.
    return (
        *_integer_midpoints()[:2],
        torch.empty(128, dtype=torch.bfloat16),
        torch.zeros(2, dtype=torch.uint64),
        torch.zeros(8, 128, dtype=torch.bfloat16),
    )


def _integer_to_bf16_cat(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.numel() * 2,), dtype=y.dtype, device=x.device)
    for tile in hl.tile(x.numel(), block_size=128):
        out[:] = torch.cat((x[tile], y[tile]))
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("inspects Triton and Gluon TTGIR")
@skipIfRefEager("checks the compiled conversions")
@pytest.mark.parametrize("backend", ["triton", "gluon"])
@pytest.mark.parametrize("case", ["casts", "updates", "cat"])
def test_integer_to_bf16_keeps_fp32_rounding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, case: str
) -> None:
    pytest.importorskip("triton")
    if backend == "gluon" and (
        not gluon_api_available() or not torch.backends.cuda.is_built()
    ):
        pytest.skip("requires Gluon and CUDA metadata tracing")
    if not compiles_for_nvidia() and (backend == "gluon" or case == "updates"):
        pytest.skip("requires Triton's NVIDIA compiler")
    if case == "cat":
        fn = _integer_to_bf16_cat
        args = (_integer_midpoints()[0], torch.ones(128, dtype=torch.bfloat16))
    elif case == "updates":
        fn, args = _integer_to_bf16_updates.fn, _update_args()
    else:
        fn, args = _integer_to_bf16.fn, _integer_midpoints()
    kernel = _kernel(fn, backend, True)
    with gluon_cpu_codegen() if backend == "gluon" else cpu_target():
        bound = kernel.bind(args) if backend == "gluon" else cpu_bind(kernel, args)
        source = bound.to_code(bound.config_spec.default_config())
    if backend == "triton" and case != "updates":
        assert args[0].bfloat16()[2].item() == 16777216
        assert "tl.cast(load, tl.float32) + 0.0" in source
        actual = interpret_triton_selection(
            source, args, tmp_path / "casts.py", monkeypatch
        )
        expected = torch.cat(args) if case == "cat" else _eager_integer_to_bf16(args)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    # Both casts can be present in the source and fold to one in the IR.
    if compiles_for_nvidia():
        ir, _ = compile_ttgir(source, args, tmp_path / "kernel.py")
        assert not re.search(r"arith\.[su]itofp .*bf16", ir), ir
        assert "arith.truncf" in ir, ir
        if case == "casts":
            assert re.search(r"arith\.truncf .*f64.* to .*bf16", ir), ir
        if case == "updates":
            # MLIR prints the directly rounded literal (16908288) either
            # by its bf16 bits or as a decimal with seven significant digits.
            assert "0x4B81" not in ir and "1.690830e+07" not in ir, ir


@skipUnlessBackends(["cute"])
@skipUnlessCuteAvailable("compiles CuTe offline")
@skipIfRefEager("checks the compiled conversions")
@pytest.mark.parametrize("updates", [False, True])
def test_integer_to_bf16_in_ptx(tmp_path: Path, updates: bool) -> None:
    from helion._testing.cute_offline import compile_offline

    args = _update_args() if updates else _integer_midpoints()
    fn = _integer_to_bf16_updates if updates else _integer_to_bf16
    with cpu_target():
        bound = cpu_bind(fn, args)
        source = bound.to_code(bound.config_spec.default_config())
    ptx = compile_offline(bound, args, source, tmp_path).ptx
    assert not re.search(r"cvt\.rn\.bf16\.[su](32|64)", ptx), ptx
    for integer in ("s32", "s64") if updates else ("s32", "s64", "u32", "u64"):
        assert f"cvt.rn.f32.{integer}" in ptx, ptx
    # Literal updates become constants before PTX. 0x4B80 is 16777216.
    assert not re.search(r"\b(19329|0x4[Bb]81)\b", ptx), ptx
    assert re.search(r"\b(19328|0x4[Bb]80)\b", ptx), ptx
    if updates:
        # The large integer rounds up from its own bits, down if it
        # first becomes a Python double.
        assert re.search(r"\b(24193|0x5[Ee]81)\b", ptx), ptx
    else:
        assert "cvt.rn.bf16.f64" in ptx, ptx


@skipUnlessBackends(["cute"])
@skipUnlessCuteAvailable("compiles CuTe offline")
@skipIfRefEager("checks the compiled conversions")
def test_tunable_integer_fill_rounds_in_ptx(tmp_path: Path) -> None:
    from helion._testing.cute_offline import compile_offline

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def fills(out, doubled):
        n = hl.register_tunable("n", EnumFragment((16842753, 3)))
        twice = n * 2
        for tile in hl.tile(out.size(1), block_size=128):
            a = hl.full([tile], n, dtype=torch.int64)
            b = hl.full([tile], twice, dtype=torch.int64)
            c = hl.full([tile], tile.block_size * 2 + 1, dtype=torch.int64)
            out[0, tile] = a.bfloat16().float()
            out[1, tile] = c.bfloat16().float()
            doubled[tile] = b.float().bfloat16()
        return out, doubled

    args = (torch.empty(2, 128), torch.empty(128, dtype=torch.bfloat16))
    with cpu_target():
        bound = cpu_bind(fills, args)
        source = bound.to_code(bound.config_spec.default_config())
    ptx = compile_offline(bound, args, source, tmp_path).ptx
    # The DSL can pass a Python double through both casts. Check the
    # fp32 bits of 16777216 and 256 (257 is exact in fp32 but needs
    # rounding in bf16), and the bf16 bits of 33554432.
    for bits in (0x4B800000, 0x43800000, 0x4C00):
        assert re.search(rf"\b({bits}|0[xf]{bits:x})\b", ptx, re.IGNORECASE), ptx


@skipUnlessBackends(["cute"])
@skipUnlessCuteAvailable("compiles CuTe offline")
@skipIfRefEager("checks the compiled conversions")
def test_integer_to_bf16_stack_promotion(tmp_path: Path) -> None:
    from helion._testing.cute_offline import compile_offline

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def mixed(x, y):
        pairs = torch.empty((x.numel(), 2), dtype=y.dtype, device=x.device)
        restacked = torch.empty_like(pairs)
        for tile in hl.tile(x.numel(), block_size=128):
            pairs[tile, :] = torch.stack((x[tile], y[tile]), dim=1)
            a, b = torch.unbind(torch.stack((x[tile], y[tile])))
            restacked[tile, :] = torch.stack((b, a), dim=1)
        return pairs, restacked

    args = (_integer_midpoints()[0], torch.ones(128, dtype=torch.bfloat16))
    with cpu_target():
        bound = cpu_bind(mixed, args)
        source = bound.to_code(bound.config_spec.default_config())
    ptx = compile_offline(bound, args, source, tmp_path).ptx
    assert "cvt.rn.f32.s64" in ptx and "cvt.rn.bf16.s64" not in ptx, ptx


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the rendered casts")
def test_integer_to_bf16_leaves_other_casts_alone() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def other_casts(x, y, z):
        single = torch.empty_like(x, dtype=torch.float32)
        narrow = torch.empty_like(y, dtype=torch.bfloat16)
        signed = torch.empty_like(z, dtype=torch.bfloat16)
        sizes = torch.empty((2, x.numel()), dtype=torch.bfloat16, device=x.device)
        for tile in hl.tile(x.numel(), block_size=128):
            single[tile] = x[tile].float()
            narrow[tile] = y[tile].bfloat16()
            signed[tile] = z[tile].bfloat16()
            sizes[0, tile] = tile.block_size
            sizes[1, tile] = hl.full([tile], tile.block_size, dtype=torch.bfloat16)
        return single, narrow, signed, sizes

    args = (
        torch.empty(128, dtype=torch.int64),
        torch.empty(128, dtype=torch.int16),
        torch.full((128,), -0.0),
    )
    with cpu_target():
        bound = cpu_bind(other_casts, args)
        source = bound.to_code(bound.config_spec.default_config())
    # An extra add on a float operand would turn -0.0 into +0.0.
    assert " + 0.0" not in source and " + cutlass.Float32(0.0)" not in source


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the rendered casts")
def test_loop_captures_without_bf16_need_no_rounding_barrier() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def capture(x, single, double):
        for tile in hl.tile(x.numel(), block_size=128):
            a = x[tile].float()
            b = x[tile].double()
            for i in hl.grid(1):
                single[i, tile] = a
                double[i, tile] = b
        return single, double

    args = (
        torch.empty(128, dtype=torch.int64),
        torch.empty(1, 128),
        torch.empty(1, 128, dtype=torch.float64),
    )
    with cpu_target():
        bound = cpu_bind(capture, args)
        source = bound.to_code(bound.config_spec.default_config())
    assert " + 0.0" not in source and " + cutlass.Float" not in source, source


def _eager_integer_to_bf16(args: tuple[torch.Tensor, ...]) -> torch.Tensor:
    x, y, u, v = args
    filled = x[2].bfloat16().expand_as(x)
    literal = torch.full_like(x, 16842753, dtype=torch.bfloat16)
    # Before pytorch/pytorch#204075 eager rounded a double through fp32.
    # All |x| here are in [2**24, 2**25), where bf16 spacing is 2**17.
    # Round once in double so older versions check the same result.
    direct = torch.round(x.double() / 2**17) * 2**17
    return torch.stack(
        (
            x.float().bfloat16(),
            y.bfloat16(),
            u.bfloat16(),
            v.float().bfloat16(),
            filled,
            torch.where(x < 0, y, filled),
            literal,
            literal,
            x.float().bfloat16(),
            y.float().bfloat16(),
            u.float().double().bfloat16(),
            y[2].float().bfloat16().expand_as(x),
            x.bfloat16(),
            x.double().float().bfloat16(),
            y.float().bfloat16(),
            direct.bfloat16(),
        )
    )


@pytest.mark.cuda
@skipUnlessBackends(["triton", "cute"])
@skipIfTileIR("tests the Triton and CuTe MLIR compilers")
@skipIfNotCUDA()
def test_integer_to_bf16_matches_eager() -> None:
    args = tuple(t.to(DEVICE) for t in _integer_midpoints())
    actual = _integer_to_bf16(*args)
    torch.testing.assert_close(actual, _eager_integer_to_bf16(args), atol=0, rtol=0)


@skipUnlessBackends(["cute"])
@skipUnlessCuteAvailable("compiles CuTe offline")
@skipIfRefEager("to_code not supported in ref eager mode")
def test_cute_assembles_rounded_multiplies_and_adds(tmp_path: Path) -> None:
    # PTX of out = x * y + z / x: the default contracts the product into the
    # add (fma.rn.f32, one FFMA); without contraction libNVVM writes
    #     mul.rn.f32  %r4, %r1, %r2;
    #     add.rn.f32  %r9, %r4, %r8;
    # which ptxas assembles as FMUL and FADD. The division stays the
    # launcher's div.full.f32 either way: libNVVM reads one nvvm-options
    # value, and the launcher joins -prec-div=0 and -fma=0 in it.
    from helion._testing.cute_offline import compile_offline

    x = torch.empty(4096)
    compiled = {}
    for contraction in (True, False):
        with cpu_target():
            bound = cpu_bind(_kernel(_mul_add_div, "cute", contraction), (x, x, x))
            source = bound.to_code(bound.config_spec.default_config())
        compiled[contraction] = compile_offline(
            bound, (x, x, x), source, tmp_path / str(contraction)
        )
    contracting, rounded = compiled[True], compiled[False]
    assert "fma.rn.f32" in contracting.ptx
    assert "fma.rn.f32" not in rounded.ptx
    assert "mul.rn.f32" in rounded.ptx
    assert "add.rn.f32" in rounded.ptx
    for kernel in compiled.values():
        assert "div.full.f32" in kernel.ptx
        assert "div.rn.f32" not in kernel.ptx
    if rounded.sass is not None and contracting.sass is not None:
        assert re.search(r"\bFFMA\b", contracting.sass)
        assert not re.search(r"\bFFMA2?\b", rounded.sass)


def test_triton_names_enable_fp_fusion_once() -> None:
    # A config's own _triton_config_enable_fp_fusion (a registered Triton
    # option) gives way to the setting: one keyword, where two would fail
    # the launch with "keyword argument repeated".
    config = helion.Config(
        block_sizes=[32],
        num_warps=4,
        num_stages=1,
        _triton_config_enable_fp_fusion=True,
    )
    settings = Settings(backend="triton", fp_contraction=False)
    with CompileEnvironment(torch.device("cpu"), settings) as env:
        args = env.backend.launcher_keyword_args(config, has_barrier=False)
    fusion = [arg for arg in args if arg.startswith("enable_fp_fusion=")]
    assert fusion == ["enable_fp_fusion=False"]


@skipUnlessBackends(["cute"])
def test_cute_passes_that_contract_skip_a_kernel_without_contraction() -> None:
    # fuse_fma (t = a * b; w = t + c -> cute.math.fma) and the fast-math
    # packings that contract as they pack (acc + a * b lane pairs ->
    # cute.arch.fma_packed_f32x2, a bf16 recurrence's BF16x2 FMAs) write
    # explicit FMAs, which -fma=0 keeps: without contraction none runs.
    gates = {entry.name: entry.gate for entry in pipeline.DEVICE_BODY_PASSES}
    for contraction in (True, False):
        state = SimpleNamespace(
            ctx=SimpleNamespace(fp_contraction=contraction, matmul_kernel=False)
        )
        for name in (
            "fuse_fma",
            "pack_fp32_constexpr_loops",
            "hoist_packed_factored_reductions",
            "pack_bf16_recurrences",
        ):
            assert gates[name](state) is contraction, name


@skipUnlessBackends(["cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_cute_offers_no_paired_square_sum_without_contraction() -> None:
    # cute_packed_row_publication sums an RMS norm's squares in pairs,
    #     sq0, sq1 = cute.arch.fma_packed_f32x2((lo, hi), (lo, hi), (sq0, sq1))
    # where the scalar sweep adds each rounded square,
    #     acc + cutlass.Float32(load * load)
    # so without contraction the search does not offer it and an explicit
    # config naming it is refused with the setting in its message.
    with FakeTensorMode(allow_non_fake_inputs=True), torch.device("cpu"):
        x = torch.empty((1, 768), dtype=torch.bfloat16)
        bias = torch.empty((768,), dtype=torch.bfloat16)
        scale = torch.empty_like(bias)
    offered = {}
    with cpu_render_target(
        fake_device_sm_count=148, mma_support=default_cute_mma_support()
    ):
        for contraction in (True, False):
            kernel = _kernel(_rms_norm, "cute", contraction)
            spec = cpu_bind(kernel, (x, bias, scale, 0.125)).config_spec
            offered[contraction] = spec.cute_packed_publication_pattern
            config = dict(spec.default_config())
            config.update(
                cute_single_row_publication=True,
                cute_parallel_row_sum=True,
                cute_packed_row_publication=True,
            )
            if contraction:
                spec.normalize(config)
                assert config["cute_packed_row_publication"] is True
            else:
                with pytest.raises(exc.InvalidConfig, match="fp_contraction"):
                    spec.normalize(config)
    assert offered == {True: True, False: False}


@skipUnlessBackends(["cute"])
@skipUnlessCuteAvailable("single_token_rank1_recurrence imports cutlass")
def test_cute_rank1_recurrence_templates_decline_without_contraction() -> None:
    # Both fast-math single-token rank-1 recurrence templates emit BF16x2 and
    # packed FP32 FMAs for separately written products and sums: under
    # fp_contraction=False their planners return None before inspecting the
    # graph, so the kernel takes the generic lowering.
    from helion._compiler.cute.single_token_rank1_recurrence import (
        plan_single_token_rank1_recurrence,
    )
    from helion._compiler.cute.split_single_token_rank1_recurrence import (
        plan_split_single_token_rank1_recurrence,
    )

    class _ReachedGraphMatch(Exception):
        pass

    class _ProbeGraphs:
        def __iter__(self) -> object:
            raise _ReachedGraphMatch

    for contraction in (True, False):
        settings = Settings(backend="cute", fast_math=True, fp_contraction=contraction)
        with CompileEnvironment(torch.device("cpu"), settings) as env:
            env.config_spec.target_device_capability = (10, 0)
            df = SimpleNamespace(
                config=SimpleNamespace(pid_type="flat"),
                cute_state=SimpleNamespace(
                    root_plans=SimpleNamespace(single_token_rank1_plan="unset")
                ),
            )
            with mock.patch.object(DeviceFunction, "current", return_value=df):
                for name, planner in (
                    ("single", plan_single_token_rank1_recurrence),
                    ("split", plan_split_single_token_rank1_recurrence),
                ):
                    if contraction:
                        with pytest.raises(_ReachedGraphMatch):
                            planner(cast("Any", _ProbeGraphs()), cast("Any", None))
                    else:
                        assert (
                            planner(cast("Any", _ProbeGraphs()), cast("Any", None))
                            is None
                        ), name
                if not contraction:
                    assert df.cute_state.root_plans.single_token_rank1_plan is None


def test_a_backend_without_the_control_refuses_the_setting() -> None:
    # Rather than compile with contraction it was told not to use.
    with mock.patch.object(
        TritonBackend,
        "controls_fp_contraction",
        new_callable=mock.PropertyMock,
        return_value=False,
    ):
        with pytest.raises(exc.BackendUnsupported, match="fp_contraction=False"):
            CompileEnvironment(
                torch.device("cpu"), Settings(backend="triton", fp_contraction=False)
            )
        CompileEnvironment(torch.device("cpu"), Settings(backend="triton"))


def _rounding_case(n: int = 1 << 16) -> tuple[torch.Tensor, ...]:
    """x, y, z where x * y + z rounds differently as an FMA: z cancels most
    of the product, so the product's low bits, which only an FMA keeps,
    reach the result."""
    g = torch.Generator().manual_seed(0)
    x = torch.rand(n, generator=g) + 1
    y = torch.rand(n, generator=g) + 1
    z = -(x.double() * y.double()).float()
    return tuple(t.to(DEVICE) for t in (x, y, z))


def _triton_ptx(kernel: helion.Kernel, args: tuple[torch.Tensor, ...]) -> str:
    """The PTX of the Triton kernel `kernel` runs for `args` at its default
    config (``_helion_<name>`` in the host function's globals)."""
    bound = kernel.bind(args)
    host = bound.compile_config(bound.config_spec.default_config())
    host(*args)
    jit = host.__globals__[f"_helion_{host.__name__}"]  # pyrefly: ignore
    ((_, compiled),) = jit.device_caches[torch.cuda.current_device()][0].items()
    return compiled.asm["ptx"]


def _check_products_round_on_their_own(backend: str) -> None:
    """Eager's x * y + z is two ops, two roundings. Without contraction every
    element of the kernel's result is eager's, at each config; the FMA's
    differs where z cancels the product."""
    x, y, z = _rounding_case()
    eager = x * y + z
    rounded = _kernel(_mul_add, backend, False)
    for block, warps in ((128, 4), (512, 8), (1024, 2)):
        config = helion.Config(block_sizes=[block], num_warps=warps)
        result = rounded.bind((x, y, z)).compile_config(config)(x, y, z)
        torch.testing.assert_close(result, eager, rtol=0, atol=0)
    fused = _kernel(_mul_add, backend, True)(x, y, z)
    assert not torch.equal(fused, eager)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipUnlessBackends(["triton"])
@skipIfRefEager("compile_config not supported in ref eager mode")
def test_triton_products_round_on_their_own_on_every_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fp_contraction=True names no option, so Triton's default decides: on in
    # Triton 3.9, off from 3.10 or under TRITON_DEFAULT_FP_FUSION=0. Builds
    # with TRITON_ALLOW_FP_FUSION (fbtriton's) contract nothing without it.
    monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", "1")
    monkeypatch.setenv("TRITON_ALLOW_FP_FUSION", "1")
    _check_products_round_on_their_own("triton")
    assert "fma.rn.f32" not in _triton_ptx(
        _kernel(_mul_add, "triton", False), _rounding_case()
    )
    assert "fma.rn.f32" in _triton_ptx(
        _kernel(_mul_add, "triton", True), _rounding_case()
    )


@pytest.mark.cuda
@skipIfNotCUDA()
@skipUnlessBackends(["cute"])
@skipUnlessCuteAvailable("runs CuTe")
@skipIfRefEager("compile_config not supported in ref eager mode")
def test_cute_products_round_on_their_own_on_every_config() -> None:
    _check_products_round_on_their_own("cute")
