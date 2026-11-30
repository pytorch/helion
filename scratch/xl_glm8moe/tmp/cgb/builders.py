"""Case builders for cgdump.py: REGISTRY[key](ctx) yields (label, kernel, args, config).

One builder per megakernel entry point. Configs: the module's own (``kernel.configs``) or,
for ``helion.aot_kernel`` modules, the checked-in heuristic's per-shape config (one case per
pretuned shape bucket, args built at that shape). Static-shape verify kernels get one case
per pretuned window (T=8, T=16).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Callable, Iterator

import torch

import helion

MK = "pretuned_kernels/megakernels"
REGISTRY: dict[str, Callable[[Ctx], Iterator[tuple]]] = {}
# key -> a file (relative to the tree) the builder needs; trees without it skip the key.
REQUIRES: dict[str, str] = {}


def builder(key: str, requires: str | None = None):
    def wrap(fn):
        REGISTRY[key] = fn
        if requires:
            REQUIRES[key] = requires
        return fn

    return wrap


class Ctx:
    def __init__(self, tree: str) -> None:
        self.tree = tree
        self._pg = False

    def path(self, rel: str) -> str:
        return os.path.join(self.tree, rel)

    def imp(self, rel: str, name: str | None = None):
        """Import ``rel`` (a file under the tree) as a flat module, as the tests do."""
        name = name or "_cg_" + rel.replace("/", "_").removesuffix(".py")
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, self.path(rel))
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return sys.modules[name]

    def fake_pg(self, world_size: int = 4, rank: int = 0):
        import torch.distributed as dist
        from torch.testing._internal.distributed.fake_pg import FakeStore

        if not self._pg:
            dist.init_process_group(backend="fake", store=FakeStore(), rank=rank, world_size=world_size)
            self._pg = True
        return dist.group.WORLD

    def close(self) -> None:
        if self._pg:
            import torch.distributed as dist

            dist.destroy_process_group()
            self._pg = False


def aot_config(ctx: Ctx, rel: str, fn: str, args) -> helion.Config:
    heuristic = ctx.imp(rel)
    return helion.Config(**getattr(heuristic, fn)(*args))


def own_configs(kernel) -> list[tuple[str, helion.Config]]:
    configs = list(kernel.configs)
    if len(configs) == 1:
        return [("c0", configs[0])]
    return [(f"c{i}", c) for i, c in enumerate(configs)]


# ---------------------------------------------------------------------------- AOT decode MKs


@builder("kda_decode")
def _kda(ctx):
    m = ctx.imp(f"{MK}/kda_decode/kda_decode.py")
    h = ctx.imp(f"{MK}/kda_decode/_helion_aot_kda_decode_cuda_sm100.py")
    for batch, heads in h.CONFIGS:
        args = m._kernel_args(m._make_inputs(batch, heads, 0))
        yield f"b{batch}_h{heads}", m.kda_decode, args, helion.Config(**h.autotune_kda_decode(*args))


@builder("flash_mla")
def _flash_mla(ctx):
    m = ctx.imp(f"{MK}/flash_mla/flash_mla.py")
    args = m._kernel_args(m._make_inputs(1024))
    yield "ctx1024", m.flash_mla, args, aot_config(
        ctx, f"{MK}/flash_mla/_helion_aot_flash_mla_cuda_sm100.py", "autotune_flash_mla", args
    )


@builder("gemma4_a4b_moe")
def _gemma4(ctx):
    m = ctx.imp(f"{MK}/gemma4_a4b_moe/gemma4_a4b_moe.py")
    args = m._kernel_args(m._make_inputs())
    yield "b1", m.gemma4_a4b_moe, args, aot_config(
        ctx, f"{MK}/gemma4_a4b_moe/_helion_aot_gemma4_a4b_moe_cuda_sm100.py", "autotune_gemma4_a4b_moe", args
    )


@builder("gpt_oss_moe")
def _gpt_oss_moe(ctx):
    m = ctx.imp(f"{MK}/gpt_oss_moe/gpt_oss_moe.py")
    tensors, shape = m._make_problem()
    args = m._kernel_args(tensors, shape)
    yield "b1", m.gpt_oss_moe, args, aot_config(
        ctx, f"{MK}/gpt_oss_moe/_helion_aot_gpt_oss_moe_cuda_sm100.py", "autotune_gpt_oss_moe", args
    )


@builder("qwen3_30b_a3b_moe")
def _qwen3_30b(ctx):
    m = ctx.imp(f"{MK}/qwen3_30b_a3b_moe/qwen3_30b_a3b_moe.py")
    args = m._kernel_args(m._make_inputs())
    yield "b1", m.qwen3_30b_a3b_moe, args, aot_config(
        ctx,
        f"{MK}/qwen3_30b_a3b_moe/_helion_aot_qwen3_30b_a3b_moe_cuda_sm100.py",
        "autotune_qwen3_30b_a3b_moe",
        args,
    )


@builder("deepseek_v3_moe_nvfp4")
def _dsv3_moe(ctx):
    m = ctx.imp(f"{MK}/deepseek_v3_moe_nvfp4/deepseek_v3_moe_nvfp4.py")
    shape = m.Shape()
    args = m._kernel_args(m._allocate(shape), shape)
    yield "b1", m.deepseek_v3_moe_nvfp4, args, aot_config(
        ctx,
        f"{MK}/deepseek_v3_moe_nvfp4/_helion_aot_deepseek_v3_moe_nvfp4_cuda_sm100.py",
        "autotune_deepseek_v3_moe_nvfp4",
        args,
    )


@builder("qwen3_decode_layer")
def _qwen3_decode(ctx):
    m = ctx.imp(f"{MK}/qwen3_8b/qwen3_decode_layer.py")
    args = m._kernel_args(m._make_helion_inputs(m._make_inputs(context_len=4093), False))
    yield "b1", m.qwen3_decode_layer, args, aot_config(
        ctx, f"{MK}/qwen3_8b/_helion_aot_qwen3_decode_layer_cuda_sm100.py", "autotune_qwen3_decode_layer", args
    )


@builder("qwen3_decode_layer_bf16")
def _qwen3_decode_bf16(ctx):
    m = ctx.imp(f"{MK}/qwen3_8b/qwen3_decode_layer_bf16.py")
    h = ctx.imp(f"{MK}/qwen3_8b/_helion_aot_qwen3_decode_layer_bf16_cuda_sm100.py")
    for batch in h.CONFIGS:
        args = m._kernel_args(m._make_inputs(context_len=1088, batch=batch))
        yield f"b{batch}", m.qwen3_decode_layer_bf16, args, helion.Config(
            **h.autotune_qwen3_decode_layer_bf16(*args)
        )


@builder("llama32_1b_decode_layer_bf16")
def _llama_decode(ctx):
    m = ctx.imp(f"{MK}/llama32_1b_decode_layer_bf16/llama32_1b_decode_layer_bf16.py")
    h = ctx.imp(f"{MK}/llama32_1b_decode_layer_bf16/_helion_aot_llama32_1b_decode_layer_bf16_cuda_sm100.py")
    for batch in h.CONFIGS:
        args = m._kernel_args(m._make_inputs(context_len=1088, batch=batch))
        yield f"b{batch}", m.llama32_1b_decode_layer_bf16, args, helion.Config(
            **h.autotune_llama32_1b_decode_layer_bf16(*args)
        )


# ---------------------------------------------------------------------------- verify MKs (gluon)

VERIFY_TOKENS = (8, 16)


@builder("llama32_1b_verify_layer_bf16")
def _llama_verify(ctx):
    m = ctx.imp(f"{MK}/llama32_1b_decode_layer_bf16/llama32_1b_verify_layer_bf16.py")
    for tokens in VERIFY_TOKENS:
        args = m._kernel_args(m._make_inputs(tokens=tokens, init=False))
        for label, config in own_configs(m.llama32_1b_verify_layer_bf16):
            yield f"t{tokens}_{label}", m.llama32_1b_verify_layer_bf16, args, config


@builder("qwen3_verify_layer_bf16")
def _qwen3_verify(ctx):
    m = ctx.imp(f"{MK}/qwen3_8b/qwen3_verify_layer_bf16.py")
    for tokens in VERIFY_TOKENS:
        args = m._kernel_args(m._make_inputs(tokens=tokens, init=False))
        for label, config in own_configs(m.qwen3_verify_layer_bf16):
            yield f"t{tokens}_{label}", m.qwen3_verify_layer_bf16, args, config


@builder("deepseek_v3_moe_nvfp4_verify")
def _dsv3_verify(ctx):
    m = ctx.imp(f"{MK}/deepseek_v3_moe_nvfp4/deepseek_v3_moe_nvfp4_verify.py")
    shape = m.Shape()
    for tokens in VERIFY_TOKENS:
        args = m._verify_args(m._allocate_verify(shape, tokens, init=False), shape)
        for label, config in own_configs(m.deepseek_v3_moe_nvfp4_verify):
            yield f"t{tokens}_{label}", m.deepseek_v3_moe_nvfp4_verify, args, config


# ---------------------------------------------------------------------------- TP4 MKs (fake PG, rank 0)


@builder("deepseek_v3_moe_nvfp4_tp")
def _dsv3_moe_tp(ctx):
    # As test_deepseek_v3_tp_megakernels_compile.
    group = ctx.fake_pg(4).group_name
    moe = ctx.imp(f"{MK}/deepseek_v3_moe_nvfp4_tp/deepseek_v3_moe_nvfp4_tp.py")
    from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4_tp import _setup as source

    shape = source.Shape(intermediate=2048 // 4)
    bf16 = {"device": "cuda", "dtype": torch.bfloat16}
    args = (
        *source._kernel_args(source._allocate(shape), shape),
        moe.W13_SPLIT_K,
        torch.zeros(moe.COUNTER_SHAPE, device="cuda", dtype=torch.int32),
        torch.zeros((1, shape.hidden), **bf16),
        torch.ones((shape.hidden,), **bf16),
        torch.zeros((shape.top_k, shape.hidden), **bf16),
        torch.zeros((1, shape.hidden), **bf16),
        group,
    )
    for label, config in own_configs(moe.deepseek_v3_moe_nvfp4_tp):
        yield label, moe.deepseek_v3_moe_nvfp4_tp, args, config


@builder("deepseek_v3_attention_nvfp4_tp")
def _dsv3_attn_tp(ctx):
    group = ctx.fake_pg(4).group_name
    attention = ctx.imp(f"{MK}/deepseek_v3_attention_nvfp4_tp/deepseek_v3_attention_nvfp4_tp.py")
    from pretuned_kernels.megakernels.deepseek_v3_attention_nvfp4_tp import _common

    bf16 = {"device": "cuda", "dtype": torch.bfloat16}
    n, k = _common.OUTPUT_FEATURES, _common.LOCAL_K
    args = (
        torch.zeros((n, k // 2), device="cuda", dtype=torch.uint8),
        torch.zeros((k // 2,), device="cuda", dtype=torch.uint8),
        torch.zeros((n * (k // 16),), device="cuda", dtype=torch.int8),
        torch.zeros((128 * (k // 16),), device="cuda", dtype=torch.int8),
        1.0,
        torch.zeros((1, n), **bf16),
        torch.zeros((1, n), **bf16),
        torch.zeros((n,), **bf16),
        group,
    )
    for label, config in own_configs(attention.deepseek_v3_attention_nvfp4_tp):
        yield label, attention.deepseek_v3_attention_nvfp4_tp, args, config


@builder("deepseek_v3_moe_nvfp4_tp_verify")
def _dsv3_moe_tp_verify(ctx):
    # As correctness_check, with a plain tensor for the symmetric partial (codegen only).
    group = ctx.fake_pg(4).group_name
    m = ctx.imp(f"{MK}/deepseek_v3_moe_nvfp4_tp/deepseek_v3_moe_nvfp4_tp_verify.py")
    shape = m.Shape(intermediate=2048 // m.WORLD_SIZE)
    bf16 = {"device": "cuda", "dtype": torch.bfloat16}
    for tokens in VERIFY_TOKENS:
        args = (
            *m._verify_args(m._allocate_verify(shape, tokens, init=False), shape),
            torch.zeros((tokens, shape.hidden), **bf16),
            torch.ones((shape.hidden,), **bf16),
            torch.zeros((tokens, shape.hidden), **bf16),
            group,
        )
        for label, config in own_configs(m.deepseek_v3_moe_nvfp4_tp_verify):
            yield f"t{tokens}_{label}", m.deepseek_v3_moe_nvfp4_tp_verify, args, config


# ---------------------------------------------------------------------------- more builders in sibling files

for _extra in ("builders_muse", "builders_ink", "builders_new", "builders_kda", "builders_glm", "builders_glmf"):
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), _extra + ".py")):
        __import__(_extra)
import builders_glm8  # noqa
