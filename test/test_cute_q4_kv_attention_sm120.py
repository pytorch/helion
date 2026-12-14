"""SM120 prefill attention over a q4_gs32_zpf16 KV pool (``q4_kv_attention_sm120``): the proof of the source and the
BF16-KV plan's q4 mode.

The source, ``helion._testing.q4_kv_attention.q4_kv_prefill_attention``, is the segmented BF16-KV pool attention over a
global layer's flat history with each K and V tile decoded from the pool's packed rows.  The CPU tests bind it for a
modelled RTX 5090: it takes the BF16-KV plan in its q4 mode (``q4`` in the wrapper plan, the codes views as the
launch's K and V operands) with the CTAs per SM its shared memory allows, at a static and at a runtime query length;
the scales and offsets views are not launch operands (a caller that lowers the call into a graph would compute a dtype
view there) and the host code checks all six views before the launch (``helion.runtime.cute.q4_kv_views``, which
refuses views off their codes and checks fake tensors by their storage offsets); and
its tensor-only form takes it too; kernels whose decode reads the scales where the offsets are, takes the offset twice
or contracts the two roundings, or that decode a lazily negated view, are not proved; the BF16 source keeps the BF16 plan; the launch compiles for sm_120a
with the mixed-precision add of the chunk decode.  The GPU tests compare the plan with an fp32 reference of
``triton::sdpa_varlen``'s semantics over the decoded pool, and with the BF16-KV plan over the decoded pool at the same
config, which it matches bit for bit (it decodes into its tiles the values the pool holds), for every key block, both
sweep directions, both warp counts, with and without the tail split, over packed steps of one and four segments; a
storage whose codes are not 16-byte aligned is staged to the same bits, and scales and offsets views that do not start
where the launch reads the pairs (a source spelling them at absolute storage offsets, called with a storage 16 bytes
into its allocation) are refused before the launch.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import helion
from helion._compiler.cute.bf16_kv_attention_sm120 import BF16_KV_ATTENTION_KIND
from helion._compiler.cute.q4_kv_attention_sm120 import plan_q4_kv_attention_sm120
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing.bf16_kv_attention import bf16_kv_attention_args
from helion._testing.bf16_kv_attention import bf16_kv_prefill_attention
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_offline import compile_sm120_offline
from helion._testing.cute_sm120 import not_sm100_or_sm120
from helion._testing.cute_sm120 import sm100_as_sm120
from helion._testing.cute_sm120 import sm120_render_target
from helion._testing.q4_kv_attention import decode_q4_gs32_zpf16_rows
from helion._testing.q4_kv_attention import q4_kv_attention_args
from helion._testing.q4_kv_attention import q4_kv_attention_reference
from helion._testing.q4_kv_attention import q4_kv_prefill_attention
from helion._testing.q4_kv_attention import q4_kv_prefill_attention_module_source
from helion.runtime.cute.q4_kv_views import checked_q4_kv_views

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

# Two segments of a packed step: one with a long history, one that starts at position 0.
_PACKING = [(0, 300, 1, 4000), (300, 212, 2, 212)]


def _kernel(
    fn: Callable[..., torch.Tensor] = q4_kv_prefill_attention, **settings: object
) -> Kernel[torch.Tensor]:
    return helion.kernel(fn, backend="cute", **{"static_shapes": True, **settings})  # pyrefly: ignore[bad-argument-type]


def _config(
    bn: int = 32, rev: bool = True, warps: int = 4, tail: int | None = None
) -> helion.Config:
    # the default tail split with 4 warps, none with 8; two CTAs per SM, the most a q4 CTA's shared memory allows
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


def _bind(
    kernel: Kernel[torch.Tensor], args: tuple[object, ...]
) -> tuple[object, list[dict[str, object]]]:
    bound, plans, _ = _bind_code(kernel, args)
    return bound, plans


def _args(**kw: object) -> tuple[object, ...]:
    return q4_kv_attention_args(
        512, 4000, 4096, columns=3, segments=8, packing=_PACKING, **kw
    )  # pyrefly: ignore[bad-argument-type]


def _tensor_only(directory: Path, scale: float, **edits: str) -> Kernel[torch.Tensor]:
    """The tensor-only form of the source at ``scale``, with each ``edits`` key's spelling replaced by its value."""
    source = q4_kv_prefill_attention_module_source(scale)
    for old, new in edits.items():
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    path = directory / f"q4_kv_attention_{len(list(directory.iterdir()))}.py"
    path.write_text(source)
    return _kernel(
        load_generated_module(path).q4_kv_prefill_attention, autotune_effort="none"
    )


@pytest.mark.parametrize("static", [True, False], ids=["static", "runtime_length"])
def test_source_takes_the_q4_plan(static: bool) -> None:
    bound, plans, code = _bind_code(
        _kernel(static_shapes=static, autotune_effort="none"), _args()
    )
    assert bound.config_spec.cute_bf16_kv_attention_available
    assert bound.config_spec.cute_bf16_kv_attention_q4
    (plan,) = plans
    assert plan["q4"] is True
    assert {k: plan[k] for k in ("window", "lk", "columns", "hkv", "segments", "segmented")} == {
        "window": 0, "lk": 4096, "columns": 3, "hkv": 2, "segments": 8, "segmented": True,
    }  # fmt: skip
    assert plan["lq"] == (512 if static else None)
    # two CTAs of 42 KiB (two stages of packed rows and two of BF16 tiles, or the tail-split slots) per SM
    assert (plan["bn"], plan["warps"], plan["ctas"], plan["tail"]) == (32, 4, 2, 16)
    # the launch's tensor operands: the query, the codes views, seq_info and the output (and the scale argument); a
    # float16 view of the uint8 storage among them would be a graph op for a caller that lowers the call (ExecuTorch's
    # AOTInductor has no shim for it)
    operands = {key for key in plan if key.startswith("attn_") and key.endswith("_idx")}
    assert operands == {
        f"attn_{role}_idx" for role in ("q", "k", "v", "info", "out", "scale")
    }, operands
    # the host code checks the six views before the launch, which runs on the codes views the check returns in host
    # variables of the compiler's own
    # imported once, at module scope (an unindented line)
    assert (
        "\nfrom helion.runtime.cute.q4_kv_views import checked_q4_kv_views as _helion_q4_kv_check\n"
        in code
    )
    assert (
        "_helion_q4_kc, _helion_q4_vc = _helion_q4_kv_check(kc, ks, ko, vc, vs, vo, 12288, 2)"
        in code
    )
    assert ", _helion_q4_kc, _helion_q4_vc, " in code


def test_bf16_source_keeps_the_bf16_plan() -> None:
    bound, plans = _bind(
        _kernel(bf16_kv_prefill_attention, autotune_effort="none"),
        bf16_kv_attention_args(256, 1000, 0, 1024),
    )
    assert not bound.config_spec.cute_bf16_kv_attention_q4
    (plan,) = plans
    assert plan["q4"] is False and plan["ctas"] == 3


@pytest.mark.parametrize(
    "edits",
    [
        # the decode reads the offsets where the scales are
        {
            "kc, ks, ko = kf[:, :, : d // 2], kp[:, :, 0::2], kp[:, :, 1::2]": (
                "kc, ks, ko = kf[:, :, : d // 2], kp[:, :, 1::2], kp[:, :, 0::2]"
            )
        },
        # the high nibble's offset is taken twice
        {
            "hi = (((c >> 4).to(torch.float32) + o) * s)": "hi = (((c >> 4).to(torch.float32) + o + o) * s)"
        },
        # the low nibble's two roundings contracted into one product sum
        {
            "lo = (((c & 15).to(torch.float32) + o) * s)": "lo = ((c & 15).to(torch.float32) * s + o * s)"
        },
        # a lazily negated scales view, whose storage holds the unnegated scales the launch would read
        {
            "vc, vs, vo = vf[:, :, : d // 2], vp[:, :, 0::2], vp[:, :, 1::2]": (
                "vc, vs, vo = vf[:, :, : d // 2], torch._neg_view(vp[:, :, 0::2]), vp[:, :, 1::2]"
            )
        },
        # V's views are the K views (one codes view for both)
        {
            "vc, vs, vo = vf[:, :, : d // 2], vp[:, :, 0::2], vp[:, :, 1::2]": (
                "vc, vs, vo = kc, ks, ko"
            )
        },
    ],
    ids=[
        "scales_offsets_swapped",
        "offset_twice",
        "contracted",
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
    # the score scale is the module's one literal (the source has no window), which the host call passes
    assert "window" not in q4_kv_prefill_attention_module_source(0.125)
    _, plans = _bind(_tensor_only(tmp_path, 0.125), _args(scale=0.125)[:4])
    (plan,) = plans
    assert plan["q4"] is True and plan["scale"] == 0.125 * 1.4426950408889634


def test_q4_plan_compiles_for_sm120a() -> None:
    # the launch's packed rows through cp.async, their decode with the mixed-precision add, the BF16 tiles through
    # ldmatrix into bf16 MMAs
    module = compile_sm120_offline(_kernel(config=_config()), _args())
    (plan,) = _plans(module.source)
    assert plan["q4"] is True
    assert ".target sm_120a" in module.ptx and "add.rn.f32.f16" in module.ptx
    assert {
        "cp.async.cg.shared.global",
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
    } <= module.instructions("")
    assert module.instructions("mma.sync") == {
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    }


def _views(storage: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The source's codes, scales and offsets views of a ``uint8 [LK, C, Hkv, 80]`` storage."""
    rows, columns, hkv, width = storage.shape
    flat = storage.view(rows * columns, hkv, width)
    pairs = flat[:, :, 64:].view(torch.float16)
    return flat[:, :, :64], pairs[:, :, 0::2], pairs[:, :, 1::2]


def test_views_check() -> None:
    k, v = (torch.zeros(4, 3, 2, 80, dtype=torch.uint8) for _ in range(2))
    kc, ks, ko = _views(k)
    vc, vs, vo = _views(v)
    assert all(
        x is y
        for x, y in zip(
            checked_q4_kv_views(kc, ks, ko, vc, vs, vo, 12, 2), (kc, vc), strict=True
        )
    )
    # scales where the offsets are, or the pool's rows or heads not the plan's: refused
    with pytest.raises(helion.exc.BackendUnsupported):
        checked_q4_kv_views(kc, ks, ko, vc, vo, vs, 12, 2)
    with pytest.raises(helion.exc.BackendUnsupported):
        checked_q4_kv_views(kc, ks, ko, vc, vs, vo, 24, 2)
    # a caller tracing the host code (ExecuTorch's make_fx) passes fake tensors with the storage offsets its graph gives
    # the launch: the check compares those (one layer's slice of a pool, 1920 bytes in)
    with FakeTensorMode() as mode:
        pool = mode.from_tensor(torch.zeros(2, 4, 3, 2, 80, dtype=torch.uint8))
        fkc, fks, fko = _views(pool[1])
        assert checked_q4_kv_views(fkc, fks, fko, fkc, fks, fko, 12, 2)[0] is fkc
        # the scales spelled at an absolute storage offset (right only for a storage at offset 0): refused
        absolute = (
            pool.view(-1).view(torch.float16).as_strided((12, 2, 4), (80, 40, 2), 32)
        )
        with pytest.raises(helion.exc.BackendUnsupported):
            checked_q4_kv_views(fkc, absolute, fko, fkc, fks, fko, 12, 2)


def test_plan_probe() -> None:
    # ExecuTorch's attention swap probes for this name to know that Helion serves q4_gs32_zpf16 storage
    assert callable(plan_q4_kv_attention_sm120)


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


def test_layout_copies_are_the_formats() -> None:
    """The planner's copies of the row layout (``bf16_kv_attention_config``) and the proof's group size: they run
    without cutlass, which the format's device module (``q4_gs32_zpf16``) imports."""
    pytest.importorskip("cutlass")
    from helion._compiler.cute import q4_gs32_zpf16
    from helion._compiler.cute import q4_gs32_zpf16_proof
    from helion._compiler.cute.bf16_kv_attention_config import Q4_PAIRS_BYTES
    from helion._compiler.cute.bf16_kv_attention_config import Q4_ROW_BYTES

    assert q4_gs32_zpf16_proof.GROUP == q4_gs32_zpf16.GROUP
    assert q4_gs32_zpf16.row_bytes(128) == Q4_ROW_BYTES
    assert q4_gs32_zpf16.pairs_offset(128) == Q4_PAIRS_BYTES


@pytest.mark.cuda
@skipIfFn(not_sm100_or_sm120, reason="needs SM120 or SM100 hardware")
@onlyBackends(["cute"])
class TestQ4KvAttentionSm120(TestCase):
    def setUp(self) -> None:
        super().setUp()
        # On an SM100 GPU the kernels bind as for SM120, so the plan is taken, and the runtime compiles for the device:
        # the chunk decode's mixed-precision add assembles for sm_100a as well
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(sm100_as_sm120())

    def _check(self, config: helion.Config, static: bool = True) -> None:
        q4 = _kernel(config=config, static_shapes=static)
        bf16 = _kernel(bf16_kv_prefill_attention, config=config, static_shapes=static)
        for name, packing in _GPU_PACKINGS.items():
            args = q4_kv_attention_args(
                512, 0, 4096, columns=3, segments=8, packing=packing, device=DEVICE
            )
            q, kc, vc, info, scale = args
            out = q4(*args)
            what = (name, dict(config.config), static)
            # the BF16-KV plan over the decoded pool, at the same config: the same bits
            ref_bf16 = bf16(
                q,
                decode_q4_gs32_zpf16_rows(kc),
                decode_q4_gs32_zpf16_rows(vc),
                info,
                0,
                scale,
            )
            self.assertTrue(
                torch.equal(out.view(torch.int16), ref_bf16.view(torch.int16)), what
            )
            torch.testing.assert_close(
                out.float(),
                q4_kv_attention_reference(*args),
                atol=2e-2,
                rtol=2e-2,
                msg=str(what),
            )

    def test_matches_the_bf16_plan_default(self) -> None:
        # BN 32, newest keys first, 4 warps, the tail split; static and runtime length
        self._check(_config())
        self._check(_config(), static=False)

    def test_matches_the_bf16_plan_key_blocks(self) -> None:
        # BN 16 and 48 (one BF16 stage), the forward sweep
        self._check(_config(bn=16))
        self._check(_config(bn=48, rev=False))

    def test_matches_the_bf16_plan_warps(self) -> None:
        # 8 warps, and 4 warps without the tail split
        self._check(_config(warps=8))
        self._check(_config(tail=0))

    def test_under_aligned_storage_is_staged(self) -> None:
        # K and V storages 8 bytes into their allocations: the host code copies each whole into an aligned allocation
        # and launches on the copy's codes views (``checked_q4_kv_views``)
        kernel = _kernel(config=_config())
        args = q4_kv_attention_args(512, 0, 4096, columns=3, segments=8, packing=_GPU_PACKINGS["four_segments"],
                                    device=DEVICE)  # fmt: skip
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

    def test_views_off_their_codes_are_refused(self) -> None:
        # the V pairs view at an absolute storage offset: the proof sees it at the codes' relative offset (the binding's
        # inputs at offset 0), and a call with a V storage 16 bytes into its allocation would read other bytes
        with tempfile.TemporaryDirectory() as directory:
            kernel = _tensor_only(
                Path(directory),
                1.0 / math.sqrt(128),
                **{
                    "vp = vf[:, :, d // 2 :].view(torch.float16)": (
                        "vp = vf.view(torch.float16).as_strided("
                        "(rows * columns, hkv, d // 16), (hkv * width // 2, width // 2, 1), d // 4)"
                    )
                },
            )
            args = q4_kv_attention_args(512, 0, 4096, columns=3, segments=8, packing=_GPU_PACKINGS["one_segment"],
                                        device=DEVICE)  # fmt: skip
            q, kc, vc, info, _ = args
            reference = _kernel(config=_config())(*args)
            out = kernel(q, kc, vc, info)
            self.assertTrue(
                torch.equal(out.view(torch.int16), reference.view(torch.int16))
            )
            assert isinstance(vc, torch.Tensor)
            v16 = torch.empty(vc.numel() + 16, dtype=torch.uint8, device=vc.device)[
                16:
            ].view(vc.shape)
            v16.copy_(vc)
            with self.assertRaises(helion.exc.BackendUnsupported):
                kernel(q, kc, v16, info)
