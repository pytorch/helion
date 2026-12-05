"""SM120 NVFP4-KV prefill attention (``nvfp4_attention_sm120``): the structural proof, the whole-root plan
and the CuTe-DSL runtime.

The source, ``helion._testing.nvfp4_kv_attention.nvfp4_kv_prefill_attention``, reads its positions at run time from
the int32 device tensor ``pos = [kv_len, q_offset]``.  The CPU tests bind it for a modelled RTX 5090 (capability
12.0): both layer kinds over several cache, ring and window sizes take the plan with the constants of their shapes,
and kernels that differ from the source in one captured scalar, the positions they read, the softmax base, the root
grid or the head tile are not proved; the knobs of the lowering the plan displaces collapse to their
defaults.  ``nvfp4_kv_prefill_attention_gate_mxfp8`` (the output gate and MXFP8 quantization of the output
projection's input) takes the plan's gated epilogue; other gates, exponents or roundings do not, and its attention
is proved by the same matcher as the plain one.  The CPU tests also compile the kernels the GPU tests run for sm_120a
without a device.  The GPU tests (SM120, and SM100, where the kernels bind as for SM120 and the plan's runtime, which
has no SM120-only instruction, compiles for the device) compare the plan with an fp32 reference over the decoded
cache and with eager Helion, and run one compiled kernel at several positions; the cache rows that hold no key, and
the memory past each cache tensor, decode to NaN, so a read outside the visible keys (the sweep's last block past
the query) shows in the output; with every row no query sees poisoned too (a ring's slots outside every window), the
outputs are those of the clean cache bit for bit, and a key the last block clamps onto a visible row whose V decodes
to inf adds nothing (no 0 * inf = NaN).  The gated epilogue's codes and scales must be bit-identical to the source's gate
(Triton's ``tl.sigmoid``) and quantizer applied to the plan's bf16 output, NaN gates included, and agree with the
gated source run eagerly.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import random
import re
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch
import triton
import triton.language as tl

import helion
from helion._compiler.cute.nvfp4_attention_config import NVFP4_ATTENTION_CHOICES
from helion._compiler.cute.nvfp4_attention_config import (
    normalize_nvfp4_attention_config,
)
from helion._compiler.cute.nvfp4_attention_sm120 import NVFP4_ATTENTION_KIND
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_offline import compile_sm120_offline
from helion._testing.cute_sm120 import not_sm100_or_sm120
from helion._testing.cute_sm120 import sm100_as_sm120
from helion._testing.nvfp4_kv_attention import gate_mxfp8_reference
from helion._testing.nvfp4_kv_attention import nvfp4_kv_attention_args
from helion._testing.nvfp4_kv_attention import nvfp4_kv_attention_reference
from helion._testing.nvfp4_kv_attention import nvfp4_kv_prefill_attention
from helion._testing.nvfp4_kv_attention import nvfp4_kv_prefill_attention_gate_mxfp8
from helion._testing.nvfp4_kv_attention import output_gate_args
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only
_KNOBS = tuple(NVFP4_ATTENTION_CHOICES)


def _kernel(
    fn: Callable[..., torch.Tensor] = nvfp4_kv_prefill_attention,
    **settings: object,
) -> Kernel[torch.Tensor]:
    return helion.kernel(fn, backend="cute", static_shapes=True, **settings)  # pyrefly: ignore[bad-argument-type]


def _sm120_target():
    return cpu_render_target(
        capability=(12, 0), num_sm=170, smem_budget_bytes=101376, is_hip=False
    )


def _plans(source: str) -> list[dict[str, object]]:
    found = re.search(r"_helion_cute_wrapper_plans = (\[.*?\])\n", source, re.DOTALL)
    assert found is not None, source[-2000:]
    plans = ast.literal_eval(found.group(1))
    return [plan for plan in plans if plan["kind"] == NVFP4_ATTENTION_KIND]


# (lq, kv_len, window, lk): both layer kinds, ring lengths and windows that are and are not powers of two, a
# window of one, more queries than ring slots, a cache of eight rows.
_VARIANTS = {
    "global": (256, 1000, 0, 1024),
    "global_tiny": (8, 8, 0, 8),
    "sliding": (256, 600, 256, 1024),
    "sliding_ring_wraps": (384, 900, 128, 511),
    "sliding_lq_gt_lk": (1024, 2000, 128, 511),
    "sliding_window1": (256, 600, 1, 1024),
}


@pytest.mark.parametrize("shape", _VARIANTS.values(), ids=_VARIANTS.keys())
def test_source_kernel_takes_the_plan(shape: tuple[int, int, int, int]) -> None:
    lq, kv_len, window, lk = shape
    with _sm120_target():
        bound = _kernel(autotune_effort="none")._bind_isolated(
            nvfp4_kv_attention_args(lq, kv_len, window, lk)
        )
        assert bound.config_spec.cute_nvfp4_attention_available
        config = bound.config_spec.default_config()
        source = bound.to_code(config)
    knobs = {k: v for k, v in config.config.items() if k.startswith("cute_nvfp4_attn_")}
    assert knobs == {
        "cute_nvfp4_attn_bn": 64,
        "cute_nvfp4_attn_rev": True,
        "cute_nvfp4_attn_warps": 4,
    }
    (plan,) = _plans(source)
    assert {k: plan[k] for k in ("window", "lk", "hkv", "lq")} == {
        "window": window,
        "lk": lk,
        "hkv": 2,
        "lq": lq,
    }
    # the positions are a tensor argument of the launch, not constants of the plan
    assert "kv_len" not in plan and "attn_pos_idx" in plan
    assert (plan["bn"], plan["rev"], plan["warps"]) == (64, True, 4)
    # exp2 keeps results below the normal fp32 range unless Settings.fast_math says otherwise
    assert plan["fast_math"] is False
    # the launch passes the source's score scale, log2(e) included, as the scale argument
    assert "scale * 1.4426950408889634" in source


def _variant(
    tmp_path: Path,
    *replacements: tuple[str, str],
    fn: Callable[..., object] = nvfp4_kv_prefill_attention,
) -> Kernel[torch.Tensor]:
    """``fn`` (``nvfp4_kv_prefill_attention`` by default) with its source edited, as a cute kernel."""
    source = inspect.getsource(fn)
    for old, new in replacements:
        assert old in source
        source = source.replace(old, new)
    path = tmp_path / "nvfp4_kv_attention_variant.py"
    path.write_text(
        "import torch\n\nimport helion.language as hl\n"
        "from helion._testing.nvfp4_kv_attention import _e2m1\n\n\n" + source
    )
    return _kernel(getattr(load_generated_module(path), fn.__name__))


_SIGNATURE = (
    "    scale: float,\n) -> torch.Tensor:",
    "    scale: float,\n    limit: int,\n) -> torch.Tensor:",
)
_NOT_PROVED = {
    # the key bound read from an argument instead of the tile's end: the plan would drop it
    "mask_bound_argument": ((_SIGNATURE, ("(key[None, :] < end)", "(key[None, :] < limit)")), True),
    # the queries placed at the end of the keys, ignoring pos[1]: the plan reads q_offset from pos[1]
    "offset_from_kv_len": ((("q_offset = pos[1]", "q_offset = pos[0] - lq"),), False),
    # kv_len and q_offset read from each other's slot
    "swapped_positions": ((("kv_len = pos[0]\n        q_offset = pos[1]", "kv_len = pos[1]\n        q_offset = pos[0]"),), False),
    # a natural-exp softmax over the log2(e)-scaled scores is another function
    "exp_softmax": ((("torch.exp2(", "torch.exp("),), False),
    # the root covers fewer query positions than the output has
    "root_grid": ((("hl.tile([hkv, lq], block_size=[1, None])", "hl.tile([hkv, lq - 8], block_size=[1, None])"),), False),
    # two kv heads per program, of which the source reads only the first
    "head_tile": ((("block_size=[1, None]", "block_size=[2, None]"),), False),
    # the high nibbles read one bit too low
    "high_nibble_shift": ((("k_hi = (_e2m1(kc >> 4)", "k_hi = (_e2m1(kc >> 3)"),), False),
    # the V block scales rounded to bf16 instead of fp16
    "v_scales_in_bf16": ((("(vsf * gv[:, None]).to(torch.float16)", "(vsf * gv[:, None]).to(torch.bfloat16)"),), False),
    # the accumulator not rescaled by the running maximum's change
    "no_alpha_rescale": ((("acc=acc * alpha[:, None]", "acc=acc"),), False),
    # a strict causal mask
    "strict_causal_mask": ((("(key[None, :] <= qpos[:, None])", "(key[None, :] < qpos[:, None])"),), False),
    # the window's first key one position later
    "window_start": ((("tile_m.begin - window + 1", "tile_m.begin - window + 2"),), False),
    # keys taken from the query tile: every step reads the query positions' rows, not the loop's
    "key_from_query_tile": ((("key = tile_n.index", "key = tile_m.index"), ("tile_n.block_size", "tile_m.block_size")), False),
    # a side effect that no output depends on: the plan, which replaces the root, would drop it
    "device_print_in_loop": ((("            m_i = m_ij\n", '            hl.device_print("m", m_ij)\n            m_i = m_ij\n'),), False),
    "impure_asm_in_root": ((("        q_offset = pos[1]\n", '        q_offset = pos[1]\n        hl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [kv_len], torch.int32, False, 1)\n'),), False),
    # a third grid axis the body never reads: the device IR is the source's, the grid is not [Hkv, Lq]
    "extra_grid_axis": ((("for tile_h, tile_m in hl.tile([hkv, lq], block_size=[1, None]):", "for tile_h, tile_m, _ in hl.tile([hkv, lq, 2], block_size=[1, None, 1]):"),), False),
}  # fmt: skip


@pytest.mark.parametrize("variant", _NOT_PROVED.values(), ids=_NOT_PROVED.keys())
def test_other_kernels_are_not_proved(
    tmp_path: Path, variant: tuple[tuple[tuple[str, str], ...], bool]
) -> None:
    replacements, takes_limit = variant
    args = nvfp4_kv_attention_args(256, 1000, 256, 1024)
    with _sm120_target():
        bound = _variant(tmp_path, *replacements)._bind_isolated(
            (*args, 512) if takes_limit else args
        )
        assert not bound.config_spec.cute_nvfp4_attention_available


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scanned(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = hl.cumsum(x[tile_m, tile_n], dim=1)
    return out


def test_other_two_graph_kernels_are_declined() -> None:
    # A root and a second graph that is not a KV loop (the scan's combine function, a HelperFunctionGraphInfo) is
    # not the source: the matcher declines it rather than looking for a loop that is not there.
    with _sm120_target():
        bound = _scanned._bind_isolated((torch.empty(16, 32),))
        assert len(bound.host_function.device_ir.graphs) == 2
        assert not bound.config_spec.cute_nvfp4_attention_available


def _meta_args(hkv: int, lq: int = 8, lk: int = 8) -> tuple[object, ...]:
    """``nvfp4_kv_attention_args``' shapes and dtypes for ``hkv`` kv heads, on the meta device."""
    meta = torch.device("meta")

    def cache() -> tuple[torch.Tensor, ...]:
        return (
            torch.empty(hkv, lk, 64, dtype=torch.uint8, device=meta),
            torch.empty(hkv, lk, 8, dtype=torch.uint8, device=meta),
            torch.empty(hkv, lk, device=meta),
        )

    q = torch.empty(16 * hkv, lq, 128, dtype=torch.bfloat16, device=meta)
    pos = torch.empty(2, dtype=torch.int32, device=meta)
    return (q, *cache(), *cache(), pos, 0, 1.0 / 128**0.5)


def test_kv_heads_within_grid_y() -> None:
    # The runtime launches grid [query blocks, H_kv, 1] and CUDA caps grid Y at 65535.
    for hkv, proved in ((65535, True), (65536, False)):
        with _sm120_target():
            bound = _kernel(autotune_effort="none")._bind_isolated(_meta_args(hkv))
            assert bound.config_spec.cute_nvfp4_attention_available is proved, hkv


def test_output_sharing_an_input_storage_is_not_proved(tmp_path: Path) -> None:
    # The runtime's warps store their output rows while other warps still read the inputs: an output in the
    # storage of an input (here the V row scales, whose 2 x 8192 fp32 are the bytes of the 32 x 8 x 128 bf16
    # output) is not proved.  The source's fresh ``torch.empty_like(q)`` is.
    args = nvfp4_kv_attention_args(8, 71, 0, 8192)
    for kernel, proved in (
        (_kernel(autotune_effort="none"), True),
        (
            _variant(
                tmp_path,
                (
                    "out = torch.empty_like(q)",
                    "out = vg.view(torch.bfloat16).view_as(q)",
                ),
            ),
            False,
        ),
    ):
        with _sm120_target():
            bound = kernel._bind_isolated(args)
            assert bound.config_spec.cute_nvfp4_attention_available is proved


def _gated_args(
    lq: int, kv_len: int, window: int, lk: int, row_stride: int | None
) -> tuple[object, ...]:
    """The arguments of ``nvfp4_kv_prefill_attention_gate_mxfp8``."""
    q, kq, ks, kg, vq, vs, vg, pos, window, scale = nvfp4_kv_attention_args(
        lq, kv_len, window, lk
    )
    device = cast("torch.Tensor", q).device
    gate = output_gate_args(lq, 32, row_stride=row_stride, device=device, seed=kv_len)
    return q, kq, ks, kg, vq, vs, vg, pos, gate, window, scale


# (lq, kv_len, window, lk, gate row stride): the gate dense, or the gate columns of the model's fused qkv
# projection
_GATED_VARIANTS = {
    "global": (256, 1000, 0, 1024, None),
    "global_qkv_gate": (256, 1000, 0, 1024, 8704),
    "sliding_qkv_gate": (256, 600, 256, 1024, 8704),
    "sliding_lq_gt_lk": (1024, 2000, 128, 511, None),
}


@pytest.mark.parametrize("shape", _GATED_VARIANTS.values(), ids=_GATED_VARIANTS.keys())
def test_gated_epilogue_takes_the_plan(
    shape: tuple[int, int, int, int, int | None],
) -> None:
    lq, kv_len, window, lk, row_stride = shape
    with _sm120_target():
        bound = _kernel(
            nvfp4_kv_prefill_attention_gate_mxfp8, autotune_effort="none"
        )._bind_isolated(_gated_args(lq, kv_len, window, lk, row_stride))
        assert bound.config_spec.cute_nvfp4_attention_available
        source = bound.to_code(bound.config_spec.default_config())
    (plan,) = _plans(source)
    assert (plan["window"], plan["lk"], plan["lq"]) == (window, lk, lq)
    # the launch writes the MXFP8 codes and scales in place of the bf16 output
    assert plan["gate_stride"] == (row_stride or 32 * 128)
    assert {"attn_gate_idx", "attn_mx_codes_idx", "attn_mx_scales_idx"} <= set(plan)
    assert "attn_out_idx" not in plan


_GATED_NOT_PROVED = {
    # sigmoid(gate) kept in fp32: the model rounds it to bf16 before the product
    "unrounded_sigmoid": ("torch.sigmoid(g4[tile_m, kvh, :, :].to(torch.float32)).to(torch.bfloat16)",
                          "torch.sigmoid(g4[tile_m, kvh, :, :].to(torch.float32))"),
    # the OCP floor(log2(amax)) - 8 style exponent instead of the quantizer's rounded-up one
    "floor_exponent": ("e = biased - 127 + ((bits & 8388607) != 0).to(torch.int32)", "e = biased - 127 - 8"),
    # scales biased by 126
    "scale_bias": ("s3[tile_m, kvh, :] = (e + 127)", "s3[tile_m, kvh, :] = (e + 126)"),
    # the quantizer's ratio 1/447
    "ratio": ("(1.0 / 448.0)", "(1.0 / 447.0)"),
    # codes not saturated
    "unsaturated_codes": ("q8 = (blocks * inv_scale[:, :, None]).clamp(-448.0, 448.0)",
                          "q8 = blocks * inv_scale[:, :, None]"),
}  # fmt: skip


@pytest.mark.parametrize(
    "replacement", _GATED_NOT_PROVED.values(), ids=_GATED_NOT_PROVED.keys()
)
def test_other_gated_epilogues_are_not_proved(
    tmp_path: Path, replacement: tuple[str, str]
) -> None:
    kernel = _variant(tmp_path, replacement, fn=nvfp4_kv_prefill_attention_gate_mxfp8)
    with _sm120_target():
        bound = kernel._bind_isolated(_gated_args(256, 1000, 0, 1024, 8704))
        assert not bound.config_spec.cute_nvfp4_attention_available


def test_gate_rows_must_be_16_byte_aligned() -> None:
    # the epilogue reads every gate row with 16-byte loads: a row stride that is not a multiple of 8 is not proved
    with _sm120_target():
        bound = _kernel(
            nvfp4_kv_prefill_attention_gate_mxfp8, autotune_effort="none"
        )._bind_isolated(_gated_args(256, 1000, 0, 1024, 4100))
        assert not bound.config_spec.cute_nvfp4_attention_available


def test_gated_outputs_sharing_an_input_storage_are_not_proved(tmp_path: Path) -> None:
    # The MXFP8 codes and scales are outputs: codes in the storage of the K codes (2 x 8192 x 64 bytes, the bytes of
    # the 256 x 4096 codes) are not proved.  The source's fresh ``torch.empty`` codes are.
    args = _gated_args(256, 1000, 0, 8192, None)
    codes = "codes = torch.empty([lq, hq * d], dtype=torch.uint8, device=q.device)"
    for kernel, proved in (
        (_kernel(nvfp4_kv_prefill_attention_gate_mxfp8, autotune_effort="none"), True),
        (
            _variant(
                tmp_path,
                (codes, "codes = kq.view(lq, hq * d)"),
                fn=nvfp4_kv_prefill_attention_gate_mxfp8,
            ),
            False,
        ),
    ):
        with _sm120_target():
            bound = kernel._bind_isolated(args)
            assert bound.config_spec.cute_nvfp4_attention_available is proved


# Compiled kernels of the GPU tests, (source, lq, kv_len, window, lk, gate row stride, BN, newest keys first, warps,
# fast_math): every key block, both sweep directions and warp counts, both layer kinds (a ring that wraps, a cache of
# eight rows), Settings.fast_math, and the gated epilogue over a dense gate and the gate columns of a fused
# projection.
_COMPILED = {
    "global_bn64_forward": (nvfp4_kv_prefill_attention, 256, 1000, 0, 1024, None, 64, False, 4, False),
    "global_bn16_newest_first": (nvfp4_kv_prefill_attention, 256, 256, 0, 1024, None, 16, True, 4, False),
    "global_tiny": (nvfp4_kv_prefill_attention, 8, 8, 0, 8, None, 64, False, 4, False),
    "sliding_ring_wraps_bn48": (nvfp4_kv_prefill_attention, 384, 900, 128, 511, None, 48, True, 4, False),
    "sliding_bn32_warps8": (nvfp4_kv_prefill_attention, 128, 128, 64, 191, None, 32, False, 8, False),
    "sliding_fast_math": (nvfp4_kv_prefill_attention, 256, 600, 256, 1024, None, 64, True, 4, True),
    "gated_global_qkv_gate": (nvfp4_kv_prefill_attention_gate_mxfp8, 256, 1000, 0, 1024, 8704, 64, True, 4, False),
    "gated_sliding_dense_gate": (nvfp4_kv_prefill_attention_gate_mxfp8, 256, 600, 256, 1024, None, 16, False, 4, False),
}  # fmt: skip


@pytest.mark.parametrize("compiled", _COMPILED.values(), ids=_COMPILED.keys())
def test_plan_compiles_for_sm120a(compiled: tuple[object, ...]) -> None:
    # Each kernel the GPU tests run, compiled offline for sm_120a as its launch on an RTX 5090 compiles it: the
    # runtime's f16 MMAs over the decoded cache, exp2 flushing subnormals under fast_math only, and the gated
    # epilogue's saturating E4M3 conversion.
    fn, lq, kv_len, window, lk, row_stride, bn, rev, warps, fast_math = compiled
    gated = fn is nvfp4_kv_prefill_attention_gate_mxfp8
    args = (
        _gated_args(lq, kv_len, window, lk, row_stride)
        if gated
        else nvfp4_kv_attention_args(lq, kv_len, window, lk)
    )
    kernel = _kernel(fn, config=_config(bn, rev, warps), fast_math=fast_math)
    module = compile_sm120_offline(kernel, args)
    (plan,) = _plans(module.source)
    assert (plan["bn"], plan["rev"], plan["warps"], plan["window"]) == (
        bn,
        rev,
        warps,
        window,
    )
    assert ".target sm_120a" in module.ptx
    assert module.instructions("mma.sync") == {
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
    }
    assert ("ex2.approx.ftz.f32" in module.instructions("ex2")) == fast_math
    assert ("cvt.rn.satfinite.e4m3x2.f32" in module.instructions("cvt")) == gated


def test_config_normalization() -> None:
    config: dict[str, object] = {"cute_nvfp4_attn_bn": 32}
    normalize_nvfp4_attention_config(config, available=True, fix_invalid=False)
    assert config == {
        "cute_nvfp4_attn_bn": 32,
        "cute_nvfp4_attn_rev": True,
        "cute_nvfp4_attn_warps": 4,
    }
    with pytest.raises(helion.exc.InvalidConfig, match="cute_nvfp4_attn_warps"):
        normalize_nvfp4_attention_config(
            {"cute_nvfp4_attn_warps": 2}, available=True, fix_invalid=False
        )
    fixed: dict[str, object] = {"cute_nvfp4_attn_rev": 1}
    normalize_nvfp4_attention_config(fixed, available=True, fix_invalid=True)
    assert fixed["cute_nvfp4_attn_rev"] is True
    with pytest.raises(helion.exc.InvalidConfig, match="cute_nvfp4_attn_bn"):
        normalize_nvfp4_attention_config(
            {"cute_nvfp4_attn_bn": 64}, available=False, fix_invalid=False
        )
    dropped: dict[str, object] = {"cute_nvfp4_attn_bn": 64, "num_warps": 4}
    normalize_nvfp4_attention_config(dropped, available=False, fix_invalid=True)
    assert dropped == {"num_warps": 4}


def test_displaced_lowering_knobs_collapse() -> None:
    # The plan replaces the whole root, so only the cute_nvfp4_attn_* knobs and the compile options change its kernel:
    # the displaced lowering's choices (block sizes, thread counts, lane layouts, ...) collapse to their
    # defaults, and random configs render exactly one source per kernel.
    random.seed(0)
    with _sm120_target():
        bound = _kernel(autotune_effort="none")._bind_isolated(
            nvfp4_kv_attention_args(256, 1000, 256, 1024)
        )
        generation = ConfigGeneration(bound.config_spec)
        default = bound.config_spec.default_config().config
        sources: dict[str, tuple[object, ...]] = {}
        for _ in range(12):
            config = generation.random_config().config
            for key, value in config.items():
                if key not in (*_KNOBS, "cute_compiler_pipeline"):
                    assert value == default.get(key, value), key
            kernel = tuple(
                config.get(key) for key in (*_KNOBS, "cute_compiler_pipeline")
            )
            source = bound.to_code(helion.Config(**config))
            assert sources.setdefault(source, kernel) == kernel
    assert len(set(sources.values())) == len(sources)


def _poisoned_cache(args: list[object], kv_len: int) -> None:
    """Move the cache tensors of ``args`` to the start of buffers whose rows past each tensor's end, and the
    cache slots no key was written to (slots >= kv_len), decode to NaN (E4M3 0x7F scales, NaN row scales)."""
    lk = args[1].shape[1]  # pyrefly: ignore[missing-attribute]
    hole = slice(max(kv_len, 0), lk) if kv_len < lk else slice(0, 0)
    codes, e4m3_nan, nan = 0xFF, 0x7F, float("nan")
    for index, poison in zip(range(1, 7), (codes, e4m3_nan, nan) * 2, strict=True):
        tensor = args[index]
        assert isinstance(tensor, torch.Tensor)
        size = tensor.numel()
        buffer = torch.full(
            (size + 64 * 64,), poison, dtype=tensor.dtype, device=tensor.device
        )
        view = buffer[:size].view(tensor.shape)
        view.copy_(tensor)
        view[:, hole] = poison
        args[index] = view


def _relative_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref).norm() / ref.norm()).item()


def _config(bn: int = 64, rev: bool = True, warps: int = 4) -> helion.Config:
    return helion.Config(
        block_sizes=[64, 8],
        cute_nvfp4_attn_bn=bn,
        cute_nvfp4_attn_rev=rev,
        cute_nvfp4_attn_warps=warps,
    )


# (source, BN, newest keys first, fast_math) -> kernel: a kernel binds and compiles each argument layout once,
# so the gated comparisons that share a configuration and shapes compile it once per module
_KERNELS: dict[tuple[object, ...], Kernel[torch.Tensor]] = {}


def _cached_kernel(
    fn: Callable[..., object], bn: int, rev: bool, fast_math: bool
) -> Kernel[torch.Tensor]:
    key = (fn, bn, rev, fast_math)
    if key not in _KERNELS:
        _KERNELS[key] = _kernel(fn, config=_config(bn, rev), fast_math=fast_math)  # pyrefly: ignore[bad-argument-type]
    return _KERNELS[key]


@triton.jit
def _sigmoid_kernel(x_ptr, y_ptr, n, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    tl.store(y_ptr + i, tl.sigmoid(tl.load(x_ptr + i, i < n)), i < n)


def _triton_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """fp32 ``tl.sigmoid``, the sigmoid of the model's fused output-gate kernel (an Inductor Triton kernel)."""
    x = x.contiguous()
    y = torch.empty_like(x)
    _sigmoid_kernel[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), block=1024)
    return y


def _dequantize(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The fp32 values of MXFP8 codes ``[M, K]`` with UE8M0 scales ``[M, K / 32]``."""
    m, k = codes.shape
    values = codes.view(torch.float8_e4m3fn).float().view(m, k // 32, 32)
    return (values * torch.exp2(scales.float() - 127)[..., None]).view(m, k)


# Gates of the MXFP8 exponent's edges, one per 32-element block (one scale each): a zero sigmoid (a zero block, a
# zero ratio), a bf16-subnormal sigmoid (subnormal products and an fp32-subnormal ratio), sigmoids whose products are
# normal but whose ratio amax / 448 is an fp32 subnormal or barely normal, NaN (scale byte 254), 1 and 1/2.
_EDGE_GATES = (float("-inf"), -88.0, -80.0, -70.0, float("nan"), float("inf"), 0.0)


def _exponent_edge_gate(lq: int, hq: int = 32) -> torch.Tensor:
    """A bf16 output gate ``[lq, hq * 128]`` whose 32-element blocks hold ``_EDGE_GATES``, by row and block."""
    blocks = hq * 128 // 32
    kind = (torch.arange(lq)[:, None] * 5 + torch.arange(blocks)[None, :]) % len(
        _EDGE_GATES
    )
    gate = torch.tensor(_EDGE_GATES)[kind].repeat_interleave(32, 1)
    return gate.to(device=DEVICE, dtype=torch.bfloat16)


@pytest.mark.cuda
@skipIfNotCUDA()
@onlyBackends(["cute"])
class TestNvfp4AttentionSourceGpu(TestCase):
    def test_gated_source_is_the_reference_at_the_exponent_edges(self) -> None:
        # Eager Helion runs the gated source as written (any CUDA GPU): its codes and scales are
        # ``gate_mxfp8_reference`` of the plain source's eager output, bit for bit, at the exponent's edges
        # (``_exponent_edge_gate``), the reference the plan's gated tests compare it with.  Eager tiles must be full
        # (the source reshapes by block size).
        lq, kv_len, window, lk = 256, 512, 0, 1024
        args = list(nvfp4_kv_attention_args(lq, kv_len, window, lk, device=DEVICE))
        gate = _exponent_edge_gate(lq)
        config = helion.Config(block_sizes=[128, 128])
        out = _kernel(ref_mode=helion.RefMode.EAGER, config=config)(*args)
        codes, scales = _kernel(
            nvfp4_kv_prefill_attention_gate_mxfp8,
            ref_mode=helion.RefMode.EAGER,
            config=config,
        )(*args[:8], gate, *args[8:])
        ref_codes, ref_scales = gate_mxfp8_reference(out, gate)
        self.assertTrue(torch.equal(codes, ref_codes))
        self.assertTrue(torch.equal(scales, ref_scales))
        # Every edge occurs: the NaN blocks' byte 254 and the floor exponent of the zero and subnormal ratios.
        self.assertEqual(int(scales.max()), 254)
        self.assertGreater(int((scales == scales.min()).sum()), 2 * lq)


@pytest.mark.cuda
@skipIfFn(not_sm100_or_sm120, reason="needs SM120 or SM100 hardware")
@onlyBackends(["cute"])
class TestNvfp4AttentionSm120(TestCase):
    def setUp(self) -> None:
        super().setUp()
        # On an SM100 GPU (CI's B200) the kernels bind as for SM120, so the plan is taken, and the runtime compiles for
        # the device: it has no SM120-only instruction (``test_plan_compiles_for_sm120a`` covers the sm_120a build).
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(sm100_as_sm120())

    def _run(
        self,
        shape: tuple[int, int, int, int],
        bn: int,
        rev: bool,
        warps: int,
        args: list[object] | None = None,
        fast_math: bool = False,
        q_offset: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lq, kv_len, window, lk = shape
        if args is None:
            args = list(
                nvfp4_kv_attention_args(
                    lq,
                    kv_len,
                    window,
                    lk,
                    q_offset=q_offset,
                    device=DEVICE,
                    seed=lq + kv_len,
                )
            )
            _poisoned_cache(args, kv_len)
        config = _config(bn, rev, warps)
        bound = _kernel(config=config, fast_math=fast_math).bind(tuple(args))
        assert NVFP4_ATTENTION_KIND in bound.to_code(config)
        out = bound(*args)
        return out, nvfp4_kv_attention_reference(*args)

    def _check_reference(
        self,
        cases: list[tuple[tuple[int, int, int, int], int, bool, int, bool, int | None]],
    ) -> None:
        for shape, bn, rev, warps, fast_math, q_offset in cases:
            out, ref = self._run(
                shape, bn, rev, warps, fast_math=fast_math, q_offset=q_offset
            )
            self.assertTrue(out.isfinite().all(), (shape, bn, rev, q_offset))
            self.assertLess(_relative_error(out, ref), 5e-3, (shape, bn, rev, q_offset))

    # (shape, BN, newest keys first, warps, fast_math, q_offset) cases, in two tests of about 10s each on an
    # RTX 5080 (one CuTe-DSL compile per case).
    def test_matches_reference_tiles(self) -> None:
        # every BN (64 and 16 in both sweep directions, with the next test; 48 newest-first; 32 forward), warps 8,
        # the ring wrap, a query offset of zero, and kv_len not a multiple of the key block (the forward sweep's
        # last block past the query: global, BN 64)
        self._check_reference(
            [
                ((256, 1000, 0, 1024), 64, False, 4, False, None),
                ((256, 256, 0, 1024), 16, True, 4, False, None),
                ((384, 900, 128, 511), 48, True, 4, False, None),
                ((128, 128, 64, 191), 32, False, 8, False, None),
                ((256, 600, 256, 1024), 64, True, 8, False, None),
            ]
        )

    def test_matches_reference_positions(self) -> None:
        # a full ring, a window of one, queries that are not the last Lq positions (global and sliding), and the
        # flushing exp2 of Settings.fast_math
        self._check_reference(
            [
                ((256, 1024, 256, 1024), 64, True, 4, False, None),
                ((256, 600, 1, 1024), 16, False, 4, False, None),
                ((256, 1000, 0, 1024), 32, False, 4, False, 600),
                ((256, 900, 128, 511), 64, True, 4, False, 500),
                ((256, 600, 256, 1024), 64, True, 4, True, None),
            ]
        )

    def test_one_compiled_kernel_serves_every_position(self) -> None:
        # A chunked prefill calls one compiled kernel per layer kind at every chunk: only pos changes.
        config = _config()
        kernel = _kernel(config=config)
        for window, lk, kv_lens in (
            (0, 1024, (256, 600, 1000, 1024)),
            (128, 511, (256, 300, 700, 1501)),
        ):
            args = list(
                nvfp4_kv_attention_args(256, kv_lens[0], window, lk, device=DEVICE)
            )
            pos = args[7]
            assert isinstance(pos, torch.Tensor)
            bound = kernel.bind(tuple(args))
            compiled = bound.compile_config(config)
            for kv_len in kv_lens:
                pos.copy_(torch.tensor([kv_len, kv_len - 256]))
                self.assertIs(kernel.bind(tuple(args)), bound)
                out = compiled(*args)
                ref = nvfp4_kv_attention_reference(*args)
                self.assertLess(_relative_error(out, ref), 5e-3, (window, kv_len))

    def test_sweep_never_leaves_the_cache(self) -> None:
        # Lq = Lk = 8 with 64-key blocks: the forward sweep's only block covers keys 0-63.
        out, ref = self._run((8, 8, 0, 8), 64, False, 4)
        self.assertTrue(out.isfinite().all())
        self.assertLess(_relative_error(out, ref), 5e-3)

    def test_queries_that_see_no_key_give_zeros(self) -> None:
        # (shape, query rows that see no key): a sliding layer with more queries than ring slots (the first rows
        # are older than the oldest key the ring holds), and queries before position 0 (q_offset < 0).
        for shape, empty in (((1024, 2000, 128, 511), 513), ((256, 100, 0, 1024), 156)):
            for bn, rev, warps in ((64, True, 4), (16, False, 8)):
                out, ref = self._run(shape, bn, rev, warps)
                self.assertTrue(out.isfinite().all())
                self.assertTrue((out[:, :empty] == 0).all())
                self.assertLess(_relative_error(out, ref), 5e-3)

    def test_overflowing_scores(self) -> None:
        # Keys 0-63 decode to -1 with a row scale of 3e38: with q = 1 their scores overflow to -inf, so the
        # forward sweep's first blocks hold -inf scores only (the source's safe max keeps them at p = 0).
        lq, kv_len, window, lk = shape = (64, 128, 0, 128)
        # the oldest keys, then every key (the output is zeros)
        for overflowing in (64, kv_len):
            args = list(nvfp4_kv_attention_args(lq, kv_len, window, lk, device=DEVICE))
            q, kq, ks, kg = args[:4]
            assert isinstance(q, torch.Tensor) and isinstance(kq, torch.Tensor)
            assert isinstance(ks, torch.Tensor) and isinstance(kg, torch.Tensor)
            q.fill_(1.0)
            kq[:, :overflowing] = 0xAA  # E2M1 -1.0 in both nibbles
            ks[:, :overflowing] = 0x38  # E4M3 1.0
            kg[:, :overflowing] = 3e38
            for bn, rev in ((16, False), (64, True)):
                out, ref = self._run(shape, bn, rev, 4, list(args))
                self.assertTrue(out.isfinite().all(), (overflowing, bn, rev))
                if overflowing == kv_len:
                    self.assertTrue((out == 0).all())
                else:
                    self.assertLess(_relative_error(out, ref), 5e-3)

    def test_negative_views_are_refused(self) -> None:
        # The runtime takes every tensor by data pointer, and the binding key does not tell a lazily negated view
        # from its storage: the launcher refuses one on every launch, also after plain calls built the fast
        # relaunch (whose tensor guard misses a negative view).
        lq, kv_len, window, lk = 256, 600, 256, 1024
        args = list(nvfp4_kv_attention_args(lq, kv_len, window, lk, device=DEVICE))
        kernel = _kernel(config=_config(64, True, 4))
        kernel(*args)
        kernel(*args)
        for index in (0, 3):  # q, the K row scales
            negated = list(args)
            tensor = args[index]
            assert isinstance(tensor, torch.Tensor)
            negated[index] = torch._neg_view(tensor)
            with self.assertRaisesRegex(helion.exc.BackendUnsupported, "negative view"):
                kernel(*negated)

    def test_under_aligned_operands_are_staged(self) -> None:
        lq, kv_len, window, lk = shape = (256, 600, 256, 1024)
        args = list(nvfp4_kv_attention_args(lq, kv_len, window, lk, device=DEVICE))
        # q, the K codes, the K scales and the V codes (staged) and the K row scales (4-byte aligned, read in
        # place) start 8 bytes past a 16-byte boundary
        for index in (0, 1, 2, 3, 4):
            tensor = args[index]
            assert isinstance(tensor, torch.Tensor)
            pad = 8 // tensor.element_size()
            buffer = torch.empty(
                tensor.numel() + pad, dtype=tensor.dtype, device=tensor.device
            )
            view = buffer[pad:].view(tensor.shape).copy_(tensor)
            assert view.data_ptr() % 16 == 8
            args[index] = view
        out, ref = self._run(shape, 64, True, 4, args)
        self.assertLess(_relative_error(out, ref), 5e-3)

    def test_matches_eager_helion(self) -> None:
        # Eager Helion runs the source as written; its tiles must be full (the source reshapes by block size).
        lq, kv_len, window, lk = shape = (256, 512, 0, 1024)
        args = list(nvfp4_kv_attention_args(lq, kv_len, window, lk, device=DEVICE))
        out, _ = self._run(shape, 64, False, 4, args)
        eager = _kernel(
            ref_mode=helion.RefMode.EAGER, config=helion.Config(block_sizes=[128, 128])
        )
        self.assertLess(_relative_error(out, eager(*args).float()), 2e-3)

    def _check_gated(
        self,
        shape: tuple[int, int, int, int],
        gate: torch.Tensor,
        *,
        bn: int = 64,
        rev: bool = True,
        empty: int = 0,
        fast_math: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The gated epilogue's codes and scales against the source's gate and quantizer (Triton's sigmoid)
        applied to the plan's bf16 output, bit for bit; the first ``empty`` query rows see no key."""
        lq, kv_len, window, lk = shape
        args = list(
            nvfp4_kv_attention_args(
                lq, kv_len, window, lk, device=DEVICE, seed=lq + kv_len
            )
        )
        _poisoned_cache(args, kv_len)
        out = _cached_kernel(nvfp4_kv_prefill_attention, bn, rev, fast_math)(*args)
        fused = _cached_kernel(
            nvfp4_kv_prefill_attention_gate_mxfp8, bn, rev, fast_math
        )
        codes, scales = fused(*args[:8], gate, *args[8:])
        ref_codes, ref_scales = gate_mxfp8_reference(out, gate, sigmoid=_triton_sigmoid)
        self.assertTrue(torch.equal(codes, ref_codes), (shape, bn, rev))
        self.assertTrue(torch.equal(scales, ref_scales), (shape, bn, rev))
        # rows that see no key: zero codes, scale byte 0 (2**-127)
        self.assertTrue((codes[:empty] == 0).all() and (scales[:empty] == 0).all())
        return codes, scales

    def test_gated_epilogue_matches_the_unfused_tail(self) -> None:
        # the gate columns of the model's fused [T, 8704] qkv projection output, a dense gate, both sweep
        # directions, and Settings.fast_math, under which a NaN still propagates through the block maximum
        def gate(lq: int, row_stride: int, seed: int) -> torch.Tensor:
            return output_gate_args(lq, row_stride=row_stride, device=DEVICE, seed=seed)

        self._check_gated((256, 1000, 0, 1024), gate(256, 8704, 1))
        self._check_gated((256, 600, 256, 1024), gate(256, 4096, 2), bn=16, rev=False)
        nan_gate = gate(256, 8704, 4)
        nan_gate[9, 70] = float("nan")
        _, scales = self._check_gated((256, 1000, 0, 1024), nan_gate, fast_math=True)
        self.assertEqual(int(scales[9, 2]), 254)

    def test_gated_epilogue_rows_that_see_no_key(self) -> None:
        # a sliding layer whose first 513 query rows are older than its ring, queries before position 0
        def gate(lq: int, seed: int) -> torch.Tensor:
            return output_gate_args(lq, row_stride=8704, device=DEVICE, seed=seed)

        self._check_gated((1024, 2000, 128, 511), gate(1024, 3), empty=513)
        self._check_gated((256, 100, 0, 1024), gate(256, 5), empty=156)

    def test_gated_epilogue_exponent_edges(self) -> None:
        # Gates at the MXFP8 exponent's edges (``_exponent_edge_gate``): zero blocks, fp32-subnormal ratios of
        # subnormal and of normal products, barely normal ratios, NaN, 1 and 1/2, in both sweep directions.
        self._check_gated((256, 1000, 0, 1024), _exponent_edge_gate(256))
        self._check_gated(
            (256, 600, 256, 1024), _exponent_edge_gate(256), bn=16, rev=False
        )

    def test_gated_epilogue_edges(self) -> None:
        # gates far enough out that bf16(sigmoid) is exactly 0 or 1, a gate whose base (and every row) starts
        # 8 bytes past a 16-byte boundary, which the launcher stages, and NaN gates
        def gate(seed: int, *, scale: float = 4.0, offset: int = 0) -> torch.Tensor:
            return output_gate_args(
                256,
                row_stride=8704,
                offset=offset,
                scale=scale,
                device=DEVICE,
                seed=seed,
            )

        self._check_gated((256, 1000, 0, 1024), gate(6, scale=64.0))
        misaligned = gate(7, offset=4)
        assert misaligned.data_ptr() % 16 == 8
        self._check_gated((256, 600, 256, 1024), misaligned)
        # A NaN in a block makes the source's block maximum NaN (ExecuTorch's Triton quantizer drops it): scale
        # byte 254 (e = 127), NaN codes for the NaN elements and (signed) zeros for the others.
        nan_gate = gate(8)
        nan_gate[3, 37] = float("nan")
        nan_gate[200, 1024:1056] = float("nan")
        codes, scales = self._check_gated((256, 1000, 0, 1024), nan_gate)
        self.assertEqual(int(scales[3, 1]), 254)
        magnitudes = codes[3, 32:64] & 0x7F
        self.assertEqual(int(magnitudes[5]), 0x7F)
        self.assertEqual(int((magnitudes != 0).sum()), 1)

    def test_gated_epilogue_matches_eager_helion(self) -> None:
        # Eager Helion runs the gated source as written: torch.sigmoid differs from tl.sigmoid in the last place
        # and the attention from the plan's within its tolerance, so the dequantized outputs agree to a few
        # E4M3 roundings (tiles must be full: the source reshapes by block size).
        lq, kv_len, window, lk = 256, 512, 0, 1024
        args = list(nvfp4_kv_attention_args(lq, kv_len, window, lk, device=DEVICE))
        call = (
            *args[:8],
            output_gate_args(lq, row_stride=8704, device=DEVICE),
            *args[8:],
        )
        codes, scales = _kernel(
            nvfp4_kv_prefill_attention_gate_mxfp8, config=_config(64, False)
        )(*call)
        eager = _kernel(
            nvfp4_kv_prefill_attention_gate_mxfp8,
            ref_mode=helion.RefMode.EAGER,
            config=helion.Config(block_sizes=[128, 128]),
        )
        eager_codes, eager_scales = eager(*call)
        self.assertLess(
            _relative_error(
                _dequantize(codes, scales), _dequantize(eager_codes, eager_scales)
            ),
            1e-2,
        )

    def _visible_keys(self, args: list[object]) -> tuple[int, int]:
        """The keys some query row of ``args`` sees: one interval, as consecutive rows' ranges overlap."""
        q, kq, pos, window = args[0], args[1], args[7], args[8]
        assert isinstance(q, torch.Tensor) and isinstance(kq, torch.Tensor)
        assert isinstance(pos, torch.Tensor) and isinstance(window, int)
        lq, lk = q.shape[1], kq.shape[1]
        kv_len, q_offset = (int(v) for v in pos.tolist())
        if window == 0:
            return 0, min(q_offset + lq - 1, min(kv_len, lk) - 1)
        return max(q_offset - window + 1, kv_len - lk, 0), min(
            q_offset + lq - 1, kv_len - 1
        )

    def _poisoned_unseen(self, args: list[object]) -> list[object]:
        """A copy of ``args`` whose cache slots no query row sees (slots no key was written to, and a ring's slots
        outside every row's window), and the memory past each cache tensor, decode to NaN (K: E4M3 NaN block
        scales, inf row scales) or inf (V: E2M1 -6 codes, block scales 1, inf row scales)."""
        lo, hi = self._visible_keys(args)
        kq, window = args[1], args[8]
        assert isinstance(kq, torch.Tensor) and isinstance(window, int)
        lk = kq.shape[1]
        seen = torch.zeros(lk, dtype=torch.bool, device=kq.device)
        keys = torch.arange(lo, hi + 1, device=kq.device)
        seen[keys % lk if window else keys] = True
        poisoned = list(args)
        inf = float("inf")
        for index, poison in zip(
            range(1, 7), (0xFF, 0x7F, inf, 0xFF, 0x38, inf), strict=True
        ):
            tensor = args[index]
            assert isinstance(tensor, torch.Tensor)
            size = tensor.numel()
            buffer = torch.full(
                (size + 64 * 64,), poison, dtype=tensor.dtype, device=tensor.device
            )
            view = buffer[:size].view(tensor.shape)
            view.copy_(tensor)
            view[:, ~seen] = poison
            poisoned[index] = view
        return poisoned

    def test_rows_no_query_sees_are_never_read(self) -> None:
        # The cache rows that hold no key the chunk sees (past kv_len on a global layer; a wrapped ring's slots
        # older than every row's window, and its unwritten slots) and the memory past each tensor decode to NaN or
        # inf: the plain and the gated outputs are those of the clean cache, bit for bit.
        for shape, bn, rev in (
            ((256, 1000, 0, 1024), 64, True),
            ((256, 900, 128, 511), 16, False),
            ((256, 600, 256, 1024), 64, True),
        ):
            lq, kv_len, window, lk = shape
            args = list(
                nvfp4_kv_attention_args(
                    lq, kv_len, window, lk, device=DEVICE, seed=lq + kv_len
                )
            )
            poisoned = self._poisoned_unseen(args)
            plain = _cached_kernel(nvfp4_kv_prefill_attention, bn, rev, False)
            out = plain(*poisoned)
            self.assertTrue(out.isfinite().all(), shape)
            self.assertTrue(torch.equal(out, plain(*args)), shape)
            self.assertLess(
                _relative_error(out, nvfp4_kv_attention_reference(*args)), 5e-3, shape
            )
            gate = output_gate_args(lq, row_stride=8704, device=DEVICE, seed=kv_len)
            fused = _cached_kernel(
                nvfp4_kv_prefill_attention_gate_mxfp8, bn, rev, False
            )
            codes, scales = fused(*poisoned[:8], gate, *poisoned[8:])
            ref_codes, ref_scales = fused(*args[:8], gate, *args[8:])
            self.assertTrue(
                torch.equal(codes, ref_codes) and torch.equal(scales, ref_scales), shape
            )

    def test_clamped_keys_add_nothing(self) -> None:
        # The partial block at the end of a warp's sweep reads the rows of keys clamped into its visible range
        # [lo, hi] (lo newest-first, hi forward), and zeroes their V scales, so a clamped key adds no 0 * inf = NaN
        # where the row it reads decodes to inf: each row sums exactly its visible keys. With q = 0 every score is
        # 0 and every V decodes to 1 except key K's, inf (an inf row scale), so the rows that see K give inf and
        # the others 1 (the source's value for those depends on its query block: the runtime docstring's second
        # difference). The gated epilogue's codes and scales are the source's gate and quantizer applied to those
        # outputs.
        # (shape, K, BN, newest keys first): K is every row's oldest key and the newest-first sweep's clamp target;
        # the newest key of row 7, the forward sweep's clamp target there; in a ring (positions 32-39, window 4),
        # the oldest key of the row at position 36 and the newest of the row at 35
        for shape, key, bn, rev in (
            ((8, 8, 0, 8), 0, 16, True),
            ((8, 8, 0, 8), 7, 16, False),
            ((8, 40, 4, 16), 33, 16, True),
            ((8, 40, 4, 16), 35, 16, False),
        ):
            lq, kv_len, window, lk = shape
            args = list(nvfp4_kv_attention_args(lq, kv_len, window, lk, device=DEVICE))
            q, vq, vs, vg = args[0], args[4], args[5], args[6]
            assert isinstance(q, torch.Tensor) and isinstance(vq, torch.Tensor)
            assert isinstance(vs, torch.Tensor) and isinstance(vg, torch.Tensor)
            q.zero_()
            vq.fill_(0x22)  # E2M1 1.0 in both nibbles
            vs.fill_(0x38)  # E4M3 1.0
            vg.fill_(1.0)
            vg[0, key % lk if window else key] = float("inf")  # kv head 0
            q_offset = kv_len - lq
            sees = [
                (max(q_offset + i - window + 1, kv_len - lk, 0) if window else 0)
                <= key
                <= q_offset + i
                for i in range(lq)
            ]
            rows = [i for i in range(lq) if sees[i]]
            expected = torch.ones(32, lq, 128, dtype=torch.bfloat16, device=DEVICE)
            expected[:16, rows] = float("inf")
            out = _cached_kernel(nvfp4_kv_prefill_attention, bn, rev, False)(*args)
            what = (shape, key, bn, rev)
            self.assertTrue(torch.equal(out, expected), what)
            # the fp32 reference has no finite value in kv head 0: its p = 0 multiplies the inf row for every row that
            # does not see K (and, on the ring, for the older keys of K's slot), and kv head 1 is 1
            ref = nvfp4_kv_attention_reference(*args)
            self.assertFalse(ref[:16].isfinite().any(), what)
            self.assertLess((ref[16:] - 1).abs().max().item(), 1e-6, what)
            gate = output_gate_args(lq, device=DEVICE, seed=key)
            fused = _cached_kernel(
                nvfp4_kv_prefill_attention_gate_mxfp8, bn, rev, False
            )
            codes, scales = fused(*args[:8], gate, *args[8:])
            ref_codes, ref_scales = gate_mxfp8_reference(
                expected, gate, sigmoid=_triton_sigmoid
            )
            self.assertTrue(torch.equal(codes, ref_codes), what)
            self.assertTrue(torch.equal(scales, ref_scales), what)
