"""``Settings.fp_contraction``: no FMA contraction of float multiply-adds.

``fp_contraction=False`` compiles a Triton kernel with ``enable_fp_fusion=False``
and a CuTe kernel with libNVVM's ``-fma=0`` and ptxas's ``--fmad=false``, and
keeps the CuTe backend's ``fuse_fma`` rewrite out of it. The CPU tests read
the launch each backend renders and the PTX and SASS an offline CuTe compile
produces; the ``cuda`` tests run the kernels: ``x * y + z`` then rounds the
product and the sum on their own, as eager's two ops do, on every config.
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
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.passes import pipeline
from helion._compiler.device_function import DeviceFunction
from helion._compiler.triton.backend import TritonBackend
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_render_target
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import default_cute_mma_support
from helion._testing.cute_codegen import kernel_body
from helion._testing.triton_codegen import cpu_codegen  # noqa: F401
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
