"""SM120 prefill attention over a global layer's NVFP4 KV pool (``helion._compiler.cute.nvfp4_pool_attention_sm120``):
the BF16-KV plan's NVFP4 mode.

The source, ``helion._testing.nvfp4_pool_attention.nvfp4_pool_prefill_attention``, is the segmented BF16-KV pool
attention over a global layer's flat history with each K and V tile decoded from the pool's packed NVFP4 rows.  The CPU
tests bind it for a modelled RTX 5090: it takes the BF16-KV plan in its NVFP4 mode (``kv_format`` 2 in the wrapper
plan, the codes views as the launch's K and V operands) with the CTAs per SM its shared memory allows, at a static and
at a runtime query length; the scales views are not launch operands (a caller that lowers the call into a graph would
compute a dtype view there) and the host code checks the four views before the launch
(``helion.runtime.cute.q4_kv_views.checked_nvfp4_kv_views``); its tensor-only form takes it too; kernels whose decode
reads the K scales for V, drops the E2M1 sign, rounds the code before scaling, or that decode a lazily negated view, are
not proved; the launch compiles for sm_120a with the E2M1 decode and 8-byte packet copies.  The GPU tests compare the
plan with the BF16-KV plan over the decoded pool at the same config, which it matches bit for bit (it decodes into its
tiles the values the pool holds), for every key block, both sweep directions, both warp counts, with and without the
tail split, over packed steps of one and four segments, and with an fp32 reference of ``triton::sdpa_varlen``'s
semantics; a storage whose codes are not 16-byte aligned is staged to the same bits.
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import helion
from helion._compiler.cute import nvfp4_pool_proof
from helion._compiler.cute.bf16_kv_attention_config import KV_FORMAT_NVFP4
from helion._compiler.cute.bf16_kv_attention_config import KV_FORMAT_Q4_GS32_ZPF16
from helion._compiler.cute.bf16_kv_attention_config import NVFP4_ROW_BYTES
from helion._compiler.cute.bf16_kv_attention_config import NVFP4_SCALES_BYTES
from helion._compiler.cute.bf16_kv_attention_config import bf16_kv_attention_shared_kib
from helion._compiler.cute.bf16_kv_attention_config import packed_row_bytes
from helion._compiler.cute.bf16_kv_attention_config import q4_bf16_stages
from helion._compiler.cute.bf16_kv_attention_sm120 import BF16_KV_ATTENTION_KIND
from helion._compiler.cute.nvfp4_pool_attention_sm120 import (
    plan_nvfp4_pool_attention_sm120,
)
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing.bf16_kv_attention import bf16_kv_prefill_attention
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_offline import compile_sm120_offline
from helion._testing.cute_sm120 import not_sm100_or_sm120
from helion._testing.cute_sm120 import sm89_render_target
from helion._testing.cute_sm120 import sm100_as_sm120
from helion._testing.cute_sm120 import sm120_render_target
from helion._testing.nvfp4_pool_attention import decode_nvfp4_pool_rows
from helion._testing.nvfp4_pool_attention import nvfp4_pool_attention_args
from helion._testing.nvfp4_pool_attention import nvfp4_pool_attention_reference
from helion._testing.nvfp4_pool_attention import nvfp4_pool_prefill_attention
from helion._testing.nvfp4_pool_attention import (
    nvfp4_pool_prefill_attention_module_source,
)
from helion.runtime.cute.launch_descriptor import _staged_operands
from helion.runtime.cute.q4_kv_views import checked_nvfp4_kv_views

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

# Two segments of a packed step: one with a long history, one that starts at position 0.
_PACKING = [(0, 300, 1, 4000), (300, 212, 2, 212)]


def _kernel(
    fn: Callable[..., torch.Tensor] = nvfp4_pool_prefill_attention,
    **settings: object,
) -> Kernel[torch.Tensor]:
    return helion.kernel(fn, backend="cute", **{"static_shapes": True, **settings})  # pyrefly: ignore[bad-argument-type]


def _config(
    bn: int = 32, rev: bool = True, warps: int = 4, tail: int | None = None
) -> helion.Config:
    # the default tail split with 4 warps, none with 8; two CTAs per SM, the most an NVFP4 CTA's shared memory allows
    # with 4 warps (one with 8)
    tail = tail if tail is not None else (16 if warps == 4 else 0)
    return helion.Config(
        block_sizes=[64, 8],
        cute_bf16_kv_attn_bn=bn,
        cute_bf16_kv_attn_rev=rev,
        cute_bf16_kv_attn_warps=warps,
        cute_bf16_kv_attn_ctas=2 if warps == 4 else 1,
        cute_bf16_kv_attn_tail=tail,
    )


def _plans(source: str) -> list[dict[str, object]]:
    return [
        plan for plan in wrapper_plans(source) if plan["kind"] == BF16_KV_ATTENTION_KIND
    ]


def _bind_code(
    kernel: Kernel[torch.Tensor], args: tuple[object, ...]
) -> tuple[object, list[dict[str, object]], str]:
    with sm120_render_target():
        bound = kernel._bind_isolated(args)
        code = bound.to_code(bound.config_spec.default_config())
        return bound, _plans(code), code


def _args(**kw: object) -> tuple[object, ...]:
    return nvfp4_pool_attention_args(
        512, 4000, 4096, columns=3, segments=8, packing=_PACKING, **kw
    )  # pyrefly: ignore[bad-argument-type]


def _tensor_only(
    directory: Path, scale: float, *, static_shapes: bool = True, **edits: str
) -> Kernel[torch.Tensor]:
    """The tensor-only form of the source at ``scale``, with each ``edits`` key's spelling replaced by its value."""
    source = nvfp4_pool_prefill_attention_module_source(scale)
    for old, new in edits.items():
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    path = directory / f"nvfp4_pool_attention_{len(list(directory.iterdir()))}.py"
    path.write_text(source)
    return _kernel(
        load_generated_module(path).nvfp4_pool_prefill_attention,
        static_shapes=static_shapes,
        autotune_effort="none",
    )


@pytest.mark.parametrize("static", [True, False], ids=["static", "runtime_length"])
def test_source_takes_the_nvfp4_plan(static: bool) -> None:
    bound, plans, code = _bind_code(
        _kernel(static_shapes=static, autotune_effort="none"), _args()
    )
    assert bound.config_spec.cute_bf16_kv_attention_available
    assert bound.config_spec.cute_bf16_kv_attention_kv_format == 2
    (plan,) = plans
    assert plan["kv_format"] == 2
    assert {k: plan[k] for k in ("window", "lk", "columns", "hkv", "segments", "segmented")} == {
        "window": 0, "lk": 4096, "columns": 3, "hkv": 2, "segments": 8, "segmented": True,
    }  # fmt: skip
    assert plan["lq"] == (512 if static else None)
    # two CTAs of 41 KiB (two stages of packed rows and two of BF16 tiles, or the tail-split slots) per SM
    assert (plan["bn"], plan["warps"], plan["ctas"], plan["tail"]) == (32, 4, 2, 16)
    # the launch's tensor operands: the query, the codes views, seq_info and the output (and the scale argument)
    operands = {key for key in plan if key.startswith("attn_") and key.endswith("_idx")}
    assert operands == {
        f"attn_{role}_idx" for role in ("q", "k", "v", "info", "out", "scale")
    }, operands
    # the host code checks the four views before the launch, which runs on the codes views the check returns
    assert (
        "\nfrom helion.runtime.cute.q4_kv_views import checked_nvfp4_kv_views as _helion_q4_kv_check\n"
        in code
    )
    assert (
        "_helion_q4_kc, _helion_q4_vc = _helion_q4_kv_check(kc, ks, vc, vs, 12288, 2)"
        in code
    )
    assert ", _helion_q4_kc, _helion_q4_vc, " in code
    # the generic launcher stages neither codes view (a staged copy would not keep the scales past each row's codes;
    # the host check stages an under-aligned storage whole); a static-length launch stages the query and the output
    staged = dict(_staged_operands([plan]))
    assert staged == (
        {plan["attn_q_idx"]: False, plan["attn_out_idx"]: True} if static else {}
    )


@pytest.mark.parametrize("static", [True, False], ids=["static", "runtime_length"])
def test_absolute_offset_views_are_not_proved(tmp_path: Path, static: bool) -> None:
    # the V scales view at an absolute storage offset, right only for a V storage at offset 0: a binding that traced
    # its storages at offset 0 proves it, and its probe at symbolic storage offsets refuses the binding (the proof
    # itself, not a failure of the probe's trace); a binding whose storage offsets are symbols already does not take
    # the plan
    kernel = _tensor_only(
        tmp_path,
        1.0 / math.sqrt(128),
        static_shapes=static,
        **{
            "vc, vs = vf[:, :, : d // 2], vf[:, :, d // 2 :].view(torch.float8_e4m3fn)": (
                "vc, vs = vf[:, :, : d // 2], vf.view(torch.float8_e4m3fn).as_strided("
                "(rows * columns, hkv, d // 16), (hkv * width, width, 1), d // 2)"
            )
        },
    )
    with sm120_render_target():
        try:
            bound = kernel._bind_isolated(_args()[:4])
        except helion.exc.BackendUnsupported as refusal:
            assert "relative to their storage input" in str(refusal)
            assert "raised" not in str(refusal)
        else:
            assert not static
            assert not bound.config_spec.cute_bf16_kv_attention_available


def test_sm89_keeps_the_nvfp4_source_off_the_plan() -> None:
    # The NVFP4 chunk decode's cvt.rn.f16x2.e2m1x2 is an sm_100 instruction: a modelled RTX 4090 does not prove the
    # source.
    with sm89_render_target():
        bound = _kernel(autotune_effort="none")._bind_isolated(_args())
        assert not bound.config_spec.cute_bf16_kv_attention_available


@pytest.mark.parametrize(
    "edits",
    [
        # V decoded under the K scales
        {
            "v = nvfp4_tile(vc[row, kvh, :], vs[row, kvh, :], tile_n.block_size, d)": (
                "v = nvfp4_tile(vc[row, kvh, :], ks[row, kvh, :], tile_n.block_size, d)"
            )
        },
        # the E2M1 sign dropped
        {"    return torch.where((code & 8) != 0, -value, value)": "    return value"},
        # the code rounded to bf16 before the scale (here exact, but not the definition's spelling)
        {
            "lo = (e2m1_value(c & 15) * s).to(torch.bfloat16)": (
                "lo = (e2m1_value(c & 15).to(torch.bfloat16).to(torch.float32) * s).to(torch.bfloat16)"
            )
        },
        # a lazily negated scales view
        {
            "vc, vs = vf[:, :, : d // 2], vf[:, :, d // 2 :].view(torch.float8_e4m3fn)": (
                "vc, vs = vf[:, :, : d // 2], torch._neg_view(vf[:, :, d // 2 :].view(torch.float8_e4m3fn))"
            )
        },
        # V's views are the K views
        {
            "vc, vs = vf[:, :, : d // 2], vf[:, :, d // 2 :].view(torch.float8_e4m3fn)": "vc, vs = kc, ks"
        },
    ],
    ids=[
        "v_under_k_scales",
        "no_sign",
        "code_rounded",
        "negated_view",
        "values_from_keys",
    ],
)
def test_other_spellings_are_not_proved(tmp_path: Path, edits: dict[str, str]) -> None:
    kernel = _tensor_only(tmp_path, 1.0 / math.sqrt(128), **edits)
    with sm120_render_target():
        bound = kernel._bind_isolated(_args()[:4])
    assert not bound.config_spec.cute_bf16_kv_attention_available


def test_tensor_only_form_takes_the_plan(tmp_path: Path) -> None:
    assert "window" not in nvfp4_pool_prefill_attention_module_source(0.125)
    _, plans, _ = _bind_code(_tensor_only(tmp_path, 0.125), _args(scale=0.125)[:4])
    (plan,) = plans
    assert plan["kv_format"] == 2 and plan["scale"] == 0.125 * 1.4426950408889634


def test_nvfp4_plan_compiles_for_sm120a() -> None:
    # the packed rows through 8-byte cp.async packets, their E2M1 x E4M3 decode, the BF16 tiles through ldmatrix into
    # bf16 MMAs
    module = compile_sm120_offline(_kernel(config=_config()), _args())
    (plan,) = _plans(module.source)
    assert plan["kv_format"] == 2
    assert ".target sm_120a" in module.ptx
    assert "cvt.rn.f16x2.e2m1x2" in module.ptx and "cvt.rn.f16x2.e4m3x2" in module.ptx
    assert {
        "cp.async.ca.shared.global",
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
    } <= module.instructions("")
    assert module.instructions("mma.sync") == {
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    }


def _views(storage: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The source's codes and scales views of a ``uint8 [LK, C, Hkv, 72]`` storage."""
    rows, columns, hkv, width = storage.shape
    flat = storage.view(rows * columns, hkv, width)
    return flat[:, :, :64], flat[:, :, 64:].view(torch.float8_e4m3fn)


def test_views_check() -> None:
    k, v = (torch.zeros(4, 3, 2, 72, dtype=torch.uint8) for _ in range(2))
    kc, ks = _views(k)
    vc, vs = _views(v)
    assert all(
        x is y
        for x, y in zip(
            checked_nvfp4_kv_views(kc, ks, vc, vs, 12, 2), (kc, vc), strict=True
        )
    )
    # K's scales for V, or the pool's rows or heads not the plan's: refused
    with pytest.raises(helion.exc.BackendUnsupported):
        checked_nvfp4_kv_views(kc, ks, vc, ks, 12, 2)
    with pytest.raises(helion.exc.BackendUnsupported):
        checked_nvfp4_kv_views(kc, ks, vc, vs, 24, 2)
    # fake tensors of a tracing caller, by their storage offsets (one layer's slice of a pool)
    with FakeTensorMode() as mode:
        pool = mode.from_tensor(torch.zeros(2, 4, 3, 2, 72, dtype=torch.uint8))
        fkc, fks = _views(pool[1])
        assert checked_nvfp4_kv_views(fkc, fks, fkc, fks, 12, 2)[0] is fkc
        # the scales spelled at an absolute storage offset (right only for a storage at offset 0): refused
        absolute = (
            pool.view(-1)
            .view(torch.float8_e4m3fn)
            .as_strided((12, 2, 8), (144, 72, 1), 64)
        )
        with pytest.raises(helion.exc.BackendUnsupported):
            checked_nvfp4_kv_views(fkc, absolute, fkc, fks, 12, 2)


def test_plan_probe() -> None:
    # ExecuTorch's attention swap probes for this name to know that Helion serves NVFP4 storage
    assert callable(plan_nvfp4_pool_attention_sm120)


def test_shared_memory_holds_every_knob_setting() -> None:
    # the CTA's declared shared memory holds what the runtime stages, for every key block and tail setting of each
    # packed format (NVFP4's 72-byte rows give stages of half a KiB, which the size rounds up)
    for kv_format in (KV_FORMAT_Q4_GS32_ZPF16, KV_FORMAT_NVFP4):
        row = packed_row_bytes(kv_format)
        for bn in (16, 32, 48):
            for tail in (0, 16):
                kib = bf16_kv_attention_shared_kib(bn, tail, kv_format)
                assert q4_bf16_stages(bn) * bn * 512 + 2 * bn * 2 * row <= kib * 1024
                assert tail == 0 or 4 * (2 * 16 * 256 + 2 * 16 * row) <= kib * 1024
    # the q4_gs32_zpf16 sizes are unchanged (whole KiB already)
    assert [
        bf16_kv_attention_shared_kib(bn, 0, KV_FORMAT_Q4_GS32_ZPF16)
        for bn in (16, 32, 48)
    ] == [21, 42, 39]
    assert [
        bf16_kv_attention_shared_kib(bn, 0, KV_FORMAT_NVFP4) for bn in (16, 32, 48)
    ] == [21, 41, 38]


def test_layout_copies_are_the_formats() -> None:
    """The planner's copies of the row layout (``bf16_kv_attention_config``) and the proof's block size: they run
    without cutlass, which the format's device module (``nvfp4_pool``) imports."""
    pytest.importorskip("cutlass")
    from helion._compiler.cute import nvfp4_pool

    assert nvfp4_pool_proof.BLOCK == nvfp4_pool.BLOCK
    assert nvfp4_pool.row_bytes(128) == NVFP4_ROW_BYTES
    assert nvfp4_pool.scales_offset(128) == NVFP4_SCALES_BYTES


# Packed steps of the GPU tests: one segment with a long history; four segments of mixed lengths, two of a column's
# keys clamped at the start (position 0) and a partial last position group.
_GPU_PACKINGS = {
    "one_segment": [(0, 512, 0, 4000)],
    "four_segments": [
        (0, 100, 1, 1500),
        (100, 37, 2, 37),
        (137, 300, 0, 4096),
        (437, 75, 1, 900),
    ],
}


@pytest.mark.cuda
@skipIfFn(not_sm100_or_sm120, reason="needs SM120 or SM100 hardware")
@onlyBackends(["cute"])
class TestNvfp4PoolAttentionSm120(TestCase):
    def setUp(self) -> None:
        super().setUp()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(sm100_as_sm120())

    def _check(self, config: helion.Config, static: bool = True) -> None:
        nvfp4 = _kernel(config=config, static_shapes=static)
        bf16 = _kernel(bf16_kv_prefill_attention, config=config, static_shapes=static)
        for name, packing in _GPU_PACKINGS.items():
            args = nvfp4_pool_attention_args(
                512, 0, 4096, columns=3, segments=8, packing=packing, device=DEVICE
            )
            q, kc, vc, info, scale = args
            out = nvfp4(*args)
            what = (name, dict(config.config), static)
            # the BF16-KV plan over the decoded pool, at the same config: the same bits
            ref_bf16 = bf16(
                q,
                decode_nvfp4_pool_rows(kc),
                decode_nvfp4_pool_rows(vc),
                info,
                0,
                scale,
            )
            self.assertTrue(
                torch.equal(out.view(torch.int16), ref_bf16.view(torch.int16)), what
            )
            torch.testing.assert_close(
                out.float(),
                nvfp4_pool_attention_reference(*args),
                atol=2e-2,
                rtol=2e-2,
                msg=str(what),
            )

    def test_matches_the_bf16_plan_default(self) -> None:
        self._check(_config())
        self._check(_config(), static=False)

    def test_matches_the_bf16_plan_key_blocks(self) -> None:
        self._check(_config(bn=16))
        self._check(_config(bn=48, rev=False))
        # without the tail split: the main CTAs' stages alone size the shared memory (half-KiB NVFP4 stages)
        self._check(_config(bn=16, tail=0))
        self._check(_config(bn=48, tail=0))

    def test_matches_the_bf16_plan_warps(self) -> None:
        self._check(_config(warps=8))
        self._check(_config(tail=0))

    def test_under_aligned_storage_is_staged(self) -> None:
        kernel = _kernel(config=_config())
        args = nvfp4_pool_attention_args(512, 0, 4096, columns=3, segments=8,
                                         packing=_GPU_PACKINGS["four_segments"], device=DEVICE)  # fmt: skip
        q, kc, vc, info, scale = args
        out = kernel(*args)
        shifted = []
        for x in (kc, vc):
            assert isinstance(x, torch.Tensor)
            y = torch.empty(x.numel() + 8, dtype=torch.uint8, device=x.device)[8:].view(
                x.shape
            )
            y.copy_(x)
            shifted.append(y)
        out8 = kernel(q, shifted[0], shifted[1], info, scale)
        self.assertTrue(torch.equal(out.view(torch.int16), out8.view(torch.int16)))
