# ruff: noqa: ANN401
"""Three workload sizes for each non-distributed example family.

Collection invokes each example's existing validation setup while temporarily
recording its public benchmark callables. It does not run autotuning or timing.
"""

from __future__ import annotations

from contextlib import ExitStack
import dataclasses
import operator
import os
from typing import Any
from typing import Callable
from unittest.mock import patch

import torch
import torch.nn.functional as F


@dataclasses.dataclass
class Case:
    module: str
    name: str
    args: tuple[Any, ...]
    kernels: dict[str, Callable]
    baselines: dict[str, Callable]
    mode: str = "forward"
    rtol: float = 1e-2
    atol: float = 1e-1
    check: str = "close"
    description: str = ""
    gradient_inputs: tuple[torch.Tensor, ...] | None = None
    gradient_names: tuple[str, ...] = ()
    # Defaults to the reference output's dtype. Overrides name one provider's
    # single-tensor result, not an allowed set shared by every implementation.
    output_dtypes: dict[str, torch.dtype] = dataclasses.field(default_factory=dict)
    # (rtol, atol) of one implementation (``provider:impl``) judged more
    # loosely than the case; every other implementation, the Helion kernels
    # included, keeps the case's bound.
    tolerances: dict[str, tuple[float, float]] = dataclasses.field(default_factory=dict)
    reference_note: str = ""
    # Only read when check == "mismatch_budget"; see run_example's knobs.
    max_mismatch_pct: float | None = None
    max_mismatched_abs_diff: float | None = None
    # baseline_factories adds torch.compile of the first baseline unless the
    # case already names a compiled baseline or opts out (unrolled loops).
    auto_compile: bool = True

    def for_impl(self, provider: str, impl: str) -> Case:
        """This case as ``provider:impl`` is judged: with the implementation's
        own tolerance when ``tolerances`` names one, else unchanged."""
        if f"{provider}:{impl}" not in self.tolerances:
            return self
        rtol, atol = self.tolerances[f"{provider}:{impl}"]
        return dataclasses.replace(self, rtol=rtol, atol=atol)


# Three deliberately different workload sizes for every operation. Dimensions
# follow each example's check()/test() signature, rather than one universal
# matrix size that is inappropriate for several of these operations.
CHECKS = {
    "add": ("check", [(256, 1024), (4096, 4096), (16384, 4096)]),
    "exp": ("check", [(262144,), (4194304,), (33554432,)]),
    "sum": ("check", [(256, 1024), (4096, 4096), (8192, 16384)]),
    "long_sum": ("check", [(4, 32768), (16, 131072), (64, 524288)]),
    "softmax": ("check", [(256, 1024), (4096, 4096), (4096, 32768)]),
    "acfs.softmax_acf": ("check", [(256, 1024), (4096, 4096), (4096, 32768)]),
    "batch_softmax": ("check", [(4, 64, 256), (8, 256, 1024), (16, 512, 4096)]),
    "rms_norm": ("check", [(256, 1024), (4096, 4096), (8192, 8192)]),
    "welford": ("check", [(1024, 512), (16384, 1024), (65536, 2048)]),
    "matmul": ("check", [(256, 256, 256), (1024, 1024, 1024), (2048, 4096, 2048)]),
    "bmm": ("check", [(4, 64, 128, 128), (8, 256, 256, 512), (16, 512, 768, 1024)]),
    "broadcast_matmul": (
        "check",
        [(4, 64, 128, 128), (8, 256, 256, 512), (16, 512, 768, 1024)],
    ),
    "matmul_layernorm": (
        "check",
        [(128, 256, 256), (512, 1024, 1024), (2048, 2048, 2048)],
    ),
    "matmul_split_k": ("check", [(32, 4096, 64), (64, 16384, 128), (128, 32768, 256)]),
    "split_k_barrier": ("check", [(16, 4096, 16), (64, 8192, 64), (128, 16384, 128)]),
    "epilogue_subtiling": (
        "check",
        [(256, 256, 256), (1024, 1024, 1024), (2048, 4096, 2048)],
    ),
    "bf16xint16_gemm": (
        "check",
        [(128, 256, 128), (512, 1024, 512), (1024, 2048, 1024)],
    ),
    "int4_gemm": ("check", [(128, 256, 128), (512, 1024, 512), (1024, 2048, 1024)]),
    "fp8_gemm": ("check", [(256, 256, 256), (1024, 1024, 1024), (2048, 4096, 2048)]),
    "fp8_matmul": ("check", [(256, 256, 256), (1024, 1024, 1024), (2048, 4096, 2048)]),
    "fused_linear_jsd": (
        "check",
        [(64, 128, 1024), (128, 512, 4096), (256, 1024, 16384)],
    ),
    "gather_gemv": ("check", [(8, 2048, 2), (8, 4096, 2), (8, 8192, 2)]),
    "moe_matmul_ogs": (
        "check",
        [(256, 128, 128, 4), (1024, 512, 512, 8), (4096, 1024, 1024, 16)],
    ),
    "attention": ("test", [(1, 4, 256, 64), (2, 8, 1024, 64), (2, 16, 2048, 128)]),
    "blackwell_attention": (
        "test",
        [(1, 4, 256, 64), (2, 8, 1024, 64), (2, 16, 2048, 128)],
    ),
    "flex_attention": ("test", [(1, 4, 256, 64), (2, 8, 1024, 64), (2, 16, 2048, 128)]),
    "fp8_attention": ("check", [(1, 4, 256, 64), (2, 8, 1024, 64), (2, 16, 2048, 128)]),
    "jagged_hstu_attn": ("test", [(2, 128, 4, 32), (4, 256, 8, 64), (8, 512, 8, 64)]),
    # (query_lens, seq_lens) per workload: short-context decode, a ragged
    # mixed decode+prefill batch, and long-context decode. Heads, kv heads,
    # head dim, and page size keep test()'s tuned defaults.
    "paged_attention": (
        "test",
        [
            ([1] * 4, [256] * 4),
            ([1, 1, 1, 128, 333], [1024, 512, 77, 512, 1000]),
            ([1] * 16, [2048] * 16),
        ],
    ),
    "geglu": ("check_geglu_kernel", [((256, 1024),), ((4096, 4096),), ((8192, 8192),)]),
    "swiglu": (
        "check_swiglu_kernel",
        [((256, 1024),), ((4096, 4096),), ((8192, 8192),)],
    ),
    "jsd": ("check_jsd_kernel", [(1, 128, 1024), (2, 256, 4096), (4, 512, 16384)]),
    "kl_div": (
        "check_kl_div_kernel",
        [(1, 128, 1024), (2, 256, 4096), (4, 512, 16384)],
    ),
    "se_block": ("check", [(256, 128), (1024, 512), (4096, 1024)]),
    "squeeze_and_excitation_net": (
        "check",
        [(256, 64, 256), (1024, 256, 512), (4096, 512, 1024)],
    ),
    "sparse_attn_indexer": ("check", [(1, 4096), (8, 16384), (512, 4096)]),
    "xsa": ("check", [(1, 4, 256, 64), (2, 8, 1024, 64), (2, 16, 2048, 128)]),
}

# Workload indices past the three of ``CHECKS``, for modules whose three
# sizes are launch-bound or miss a serving regime (the arguments of the same
# check function).
#
# paged_attention: (query_lens, seq_lens[, num_heads, num_kv_heads]). Index 3
# and 4 are the example's own batches; the rest are compute-bound serving
# shapes: decode at a long context, whole and chunked prefill, a decode-heavy
# mixed batch, and two other head layouts (eight query heads per KV head, and
# no grouping).
EXTRA_CHECKS = {
    "paged_attention": [
        ([1, 1, 1, 128, 512, 2048, 333, 1], [4096, 1023, 77, 512, 1024, 2048, 1000, 3]),
        ([1] * 32, [1024 + 7 * i for i in range(32)]),
        ([1] * 256, [4096 - 5 * i for i in range(256)]),
        ([2048] * 4, [2048] * 4),
        ([512] * 8, [4096] * 8),
        ([1] * 64 + [1024] * 2, [512 + 120 * i for i in range(64)] + [1024, 3072]),
        ([1] * 64, [2048 + 3 * i for i in range(64)], 64, 8),
        ([1024] * 4, [1024] * 4, 16, 16),
    ],
}

CUSTOM = [
    "concatenate",
    "cross_entropy",
    "embedding",
    "grouped_gemm",
    "grouped_gemm_capacity",
    "grpo_loss",
    "jagged_dense_add",
    "jagged_dense_bmm",
    "jagged_layer_norm",
    "jagged_mean",
    "jagged_softmax",
    "jagged_sum",
    "jagged_hstu_attn_2",
    "layer_norm",
    "mla_attention",
    "rope",
    "segment_reduction",
    "low_mem_dropout",
    "mamba2_chunk_scan",
    "mamba2_chunk_state",
    "gdn_fwd_h",
    "nvfp4_gemm",
    "nvfp4_gemv",
    "aot_example",
    "aot_compile_example",
]
LINEAR = [
    "linear.example_vanilla_linear_attn",
    "linear.example_simple_gla",
    "linear.example_retention",
    "linear.example_full_gla",
    "linear.example_delta_rule",
    "linear.example_gated_delta_rule",
    "linear.example_kda",
    "linear.example_mamba2_ssd",
]
MODULES = [*CHECKS, *CUSTOM, *LINEAR]

# (B, H, T, D, Dv). Indices 0-2 are the study's small workloads; 3-5 are
# production sizes (flash-linear-attention's benchmark registry and the linear
# harness's BENCH_CONFIGS), where the kernels are no longer launch-bound.
LINEAR_SHAPES = [
    (1, 4, 128, 32, 32),
    (1, 8, 256, 64, 64),
    (1, 8, 512, 64, 64),
    (8, 8, 1024, 64, 64),
    (4, 16, 2048, 128, 128),
    (1, 32, 4096, 128, 128),
]
# (batch, heads, D, Dv) for the fused recurrent decode step, one per index above.
RECURRENT_STEP_SHAPES = [
    (1, 4, 32, 32),
    (8, 8, 64, 64),
    (32, 32, 128, 128),
    (8, 16, 128, 128),
    (16, 32, 128, 128),
    (64, 32, 128, 128),
]
# A fullgraph torch.compile of the step-by-step recurrent reference unrolls its
# T-step Python loop; keep that baseline to the sequence lengths it was built for.
COMPILE_RECURRENT_MAX_T = 512


def shape_count(module: str) -> int:
    """Number of workload indices collect() accepts for a module."""
    if module in LINEAR:
        return len(LINEAR_SHAPES)
    return 3 + len(EXTRA_CHECKS.get(module, ()))


def rand(
    *shape: int, dtype: torch.dtype = torch.float32, grad: bool = False
) -> torch.Tensor:
    return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=grad)


def reference_hstu_strict(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    offsets: torch.Tensor,
    targets: Any,
    length: int,
) -> torch.Tensor:
    # Match the kernel's tile_q > tile_kv mask. The shipped reference instead
    # includes the diagonal, which compares different attention operations.
    lengths = (offsets[1:] - offsets[:-1]).tolist()
    outputs = []
    for qi, ki, vi in zip(
        q.split(lengths), k.split(lengths), v.split(lengths), strict=True
    ):
        qi, ki, vi = qi.transpose(0, 1), ki.transpose(0, 1), vi.transpose(0, 1)
        scores = (qi @ ki.transpose(-1, -2)) / v.shape[-1] ** 2
        scores = (scores / (1 + torch.exp(-scores))) / length
        outputs.append((scores.tril(diagonal=-1) @ vi).transpose(0, 1))
    return torch.cat(outputs, dim=0)


def reference_jsd_logits(
    beta: float,
    ignore_index: int,
    temperature: float,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> torch.Tensor:
    student = student_logits.float() / temperature
    teacher = teacher_logits.float() / temperature
    student_prob = student.softmax(-1)
    teacher_prob = teacher.softmax(-1)
    log_mix = ((1 - beta) * student_prob + beta * teacher_prob).log()
    student_kl = (student_prob * (student.log_softmax(-1) - log_mix)).sum(-1)
    teacher_kl = (teacher_prob * (teacher.log_softmax(-1) - log_mix)).sum(-1)
    return ((1 - beta) * student_kl + beta * teacher_kl).mean()


def linear_fla_baselines(harness: Any, inputs: Any) -> dict[str, Callable]:
    """flash-linear-attention baselines for one linear-attention workload.

    Returns {} when FLA is unavailable or the variant has no FLA kernel.
    ``fla`` takes time-first copies made here, outside the timed region, and
    returns FLA's time-first output viewed head-first; ``fla.head_first`` is
    called on the example's head-first tensors and converts the layouts inside
    the timed region, so it is also the differentiable form used for backward.
    Varlen inputs are already token-major and pass through unchanged.
    """
    import dataclasses

    from helion._testing.linear_attention_fla import get_fla_fwd_kernel
    from helion._testing.linear_attention_harness import _fla_inputs
    from helion._testing.linear_attention_harness import _is_varlen

    fwd = get_fla_fwd_kernel(harness.variant)
    if fwd is None:
        return {}
    varlen = _is_varlen(inputs)
    scale = inputs.scale

    def head_first(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        fi = _fla_inputs(dataclasses.replace(inputs, q=q, k=k, v=v))
        out, _ = fwd(fi.q, fi.k, fi.v, fi.g, fi.beta, scale=scale, **fi.preamble)
        return out if varlen else out.transpose(1, 2)

    native = _fla_inputs(inputs)

    def time_first(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out, _ = fwd(
            native.q,
            native.k,
            native.v,
            native.g,
            native.beta,
            scale=scale,
            **native.preamble,
        )
        return out if varlen else out.transpose(1, 2)

    return {"fla": time_first, "fla.head_first": head_first}


def collect(module: str, shape_index: int) -> list[Case]:
    import helion._testing as testing
    from helion._testing import import_example

    if module not in MODULES or shape_index not in range(shape_count(module)):
        raise ValueError((module, shape_index))
    from benchmarks.cute import fla_compat

    fla_compat.install()
    from helion._testing.linear_attention_utils import ACC_BWD_TOL
    from helion._testing.linear_attention_utils import ACC_FWD_TOL

    cases: list[Case] = []
    description = ""

    def record(
        kernel_fn: Callable | dict,
        baseline_fn: Callable | dict,
        args: tuple = (),
        kernel_name: str = "helion",
        baseline_name: str = "aten",
        bwd: bool = False,
        bwd_relative_l2: float | None = None,
        rtol: float = 1e-2,
        atol: float = 1e-1,
        max_mismatch_pct: float | None = None,
        max_mismatched_abs_diff: float | None = None,
        output_dtypes: dict[str, torch.dtype] | None = None,
        tolerances: dict[str, tuple[float, float]] | None = None,
        reference_note: str = "",
        auto_compile: bool = True,
        **kwargs: Any,
    ) -> dict:
        kernels = kernel_fn if isinstance(kernel_fn, dict) else {kernel_name: kernel_fn}
        baselines = (
            baseline_fn
            if isinstance(baseline_fn, dict)
            else {baseline_name: baseline_fn}
        )
        mode = "backward" if bwd else "forward"
        name = f"{len(cases):02d}_{mode}"
        # Mirror run_example's comparison policy so the catalogue judges each
        # case the way the example itself does: gradients by relative L2 when
        # the example asks for it, forward outputs by a mismatch budget when
        # the example bounds the mismatch fraction instead of a global atol.
        check = "close"
        if bwd and bwd_relative_l2 is not None:
            check, rtol, atol = "relative_l2", bwd_relative_l2, 0.0
        elif not bwd and max_mismatch_pct is not None:
            check = "mismatch_budget"
        cases.append(
            Case(
                module,
                name,
                args,
                kernels,
                baselines,
                mode,
                rtol,
                atol,
                check,
                description=description,
                output_dtypes={} if output_dtypes is None else output_dtypes,
                tolerances={} if tolerances is None else tolerances,
                reference_note=reference_note,
                max_mismatch_pct=max_mismatch_pct,
                max_mismatched_abs_diff=max_mismatched_abs_diff,
                auto_compile=auto_compile,
            )
        )
        return dict.fromkeys([*kernels, *baselines], 1.0)

    with ExitStack() as stack:
        stack.enter_context(patch.object(testing, "run_example", record))
        torch.manual_seed(20260911 + shape_index)
        m = import_example(module)
        i = shape_index
        if module in CHECKS:
            fn, shapes = CHECKS[module]
            shape = [*shapes, *EXTRA_CHECKS.get(module, ())][i]
            description = f"{fn}{shape}"
            if len(description) > 160:
                # (A batch of hundreds of sequences lists every length.)
                description = description[:157] + "..."
            extra = (
                {"dtype": torch.bfloat16}
                if module
                in {
                    "attention",
                    "blackwell_attention",
                    "flex_attention",
                    "jagged_hstu_attn",
                }
                else {}
            )
            if module == "blackwell_attention":
                # This example has an extra timing call after run_example.
                stack.enter_context(patch.object(m, "do_bench", lambda fn: 1.0))
            getattr(m, fn)(*shape, **extra)
            if module == "jagged_hstu_attn":
                cases[0].baselines["torch"] = reference_hstu_strict
            if module == "softmax":
                cases[0].kernels["helion decomposed"] = m.softmax_decomposed
            if module == "exp":
                record(m.exp, torch.exp, cases[0].args)
            if module == "fused_linear_jsd":
                beta, ignore_index, temperature, sw, tw, sx, tx = cases[0].args
                # The example's forward precomputes the input and weight
                # gradients for its backward (chunked over batch rows; check()
                # marks the student's input and weight as requiring them), so a
                # forward-only reference does strictly less work. It takes them
                # for every input that requires grad whatever the grad mode
                # (ctx.needs_input_grad follows requires_grad), so also under
                # the torch.no_grad of the timing. The timed alternatives take
                # the same two gradients; the first one still provides the
                # expected loss.
                forward_only = cases[0].baselines["aten"]
                compiled_forward = torch.compile(forward_only, fullgraph=True)

                def with_grads(fn: Callable) -> Callable:
                    def call(
                        beta: float,
                        ignore_index: int,
                        temperature: float,
                        sw: torch.Tensor,
                        tw: torch.Tensor,
                        sx: torch.Tensor,
                        tx: torch.Tensor,
                    ) -> torch.Tensor:
                        sx_leaf = sx.detach().requires_grad_(True)
                        sw_leaf = sw.detach().requires_grad_(True)
                        with torch.enable_grad():
                            loss = fn(
                                beta,
                                ignore_index,
                                temperature,
                                sw_leaf,
                                tw,
                                sx_leaf,
                                tx,
                            )
                            torch.autograd.grad(loss, (sx_leaf, sw_leaf))
                        return loss.detach()

                    return call

                cases[0].baselines = {
                    "aten.with_grads": with_grads(forward_only),
                    "torch.compile.with_grads": with_grads(compiled_forward),
                }
                cases[0].auto_compile = False
                record(
                    m.fused_linear_jsd_kernel,
                    reference_jsd_logits,
                    # Plain logits: no autograd graph on the loss-only case.
                    (
                        beta,
                        ignore_index,
                        temperature,
                        (sx @ sw.T).detach(),
                        (tx @ tw.T).detach(),
                    ),
                )
            if module == "attention":
                cases[0].kernels["output only"] = m.attention_output
                q, k, v = cases[0].args
                record(
                    {
                        "causal": lambda q, k, v: m.causal_attention(q, k, v)[0],
                        "causal output": m.causal_attention_output,
                    },
                    lambda q, k, v: F.scaled_dot_product_attention(
                        q, k, v, is_causal=True
                    ),
                    (q, k, v),
                )
                record(
                    m.attention_relu_output,
                    lambda q, k, v: F.scaled_dot_product_attention(q, k, v).relu(),
                    (q, k, v),
                )
                record(
                    m.causal_attention_relu_output,
                    lambda q, k, v: F.scaled_dot_product_attention(
                        q, k, v, is_causal=True
                    ).relu(),
                    (q, k, v),
                )
                bias = rand(
                    q.shape[0], q.shape[1], q.shape[2], k.shape[2], dtype=q.dtype
                )
                record(
                    {
                        "biased": lambda q, k, v, b: m.biased_attention(q, k, v, b)[0],
                        "biased output": m.biased_attention_output,
                    },
                    lambda q, k, v, b: F.scaled_dot_product_attention(
                        q, k, v, attn_mask=b
                    ),
                    (q, k, v, bias),
                )
            if module == "blackwell_attention":
                q, k, v = cases[0].args
                q.requires_grad_()
                k.requires_grad_()
                v.requires_grad_()
                record(
                    m.blackwell_attention_fwd_bwd,
                    F.scaled_dot_product_attention,
                    (q, k, v),
                    bwd=True,
                )
            if module == "swiglu":
                cases[0].kernels["natural rank"] = m._swiglu_fwd_pallas
                a, b = cases[0].args
                a.requires_grad_()
                b.requires_grad_()
                record(
                    m.swiglu, next(iter(cases[0].baselines.values())), (a, b), bwd=True
                )
            if module == "geglu":
                cases[0].kernels["natural rank"] = m._geglu_pallas
        elif module in LINEAR:
            shape = LINEAR_SHAPES[i]
            description = f"B,H,T,D,Dv={shape}, chunk=64"
            if module == "linear.example_mamba2_ssd":
                from helion._testing.linear_attention_harness import (
                    LinearAttentionExampleHarness,
                )
                from helion.experimental.linear_attention import LinearAttentionVariant

                harness = LinearAttentionExampleHarness(
                    LinearAttentionVariant.MAMBA2_SSD
                )
            else:
                harness = m.HARNESS
            inputs = harness.make_inputs(*shape, requires_grad=False)
            assert inputs.g is not None
            decay = inputs.g
            for tensor_name in harness.grad_tensors:
                getattr(inputs, tensor_name).requires_grad_()
            from helion._testing.linear_attention_utils import ACC_BWD_TOL
            from helion._testing.linear_attention_utils import ACC_FWD_TOL
            from helion._testing.linear_attention_utils import (
                chunked_linear_attn_reference,
            )

            def hl_fn(
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
            ) -> torch.Tensor:
                return harness.helion_fwd(
                    dataclasses.replace(inputs, q=q, k=k, v=v), 64
                )

            def ref_fn(
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
            ) -> torch.Tensor:
                return chunked_linear_attn_reference(
                    q * inputs.scale, k, v, decay, inputs.beta, C=64
                )

            def recurrent_ref(
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
            ) -> torch.Tensor:
                return harness.reference(dataclasses.replace(inputs, q=q, k=k, v=v))

            fwd_baselines: dict[str, Callable] = {
                "aten": recurrent_ref,
                "aten.chunked": ref_fn,
                "torch.compile": torch.compile(ref_fn, fullgraph=True),
            }
            if shape[2] <= COMPILE_RECURRENT_MAX_T:
                fwd_baselines["compile.recurrent"] = torch.compile(
                    recurrent_ref, fullgraph=True
                )
            fwd_dtypes = {
                "cute:helion": inputs.q.dtype,
                "triton:helion": inputs.q.dtype,
                "baselines:aten.chunked": inputs.q.dtype,
                "baselines:torch.compile": inputs.q.dtype,
            }
            bwd_baselines: dict[str, Callable] = {"aten": ref_fn}
            fla_baselines = linear_fla_baselines(harness, inputs)
            if fla_baselines:
                # fla: FLA's own time-first layout, prepared outside the timed
                # region (the kernel's intrinsic speed). fla.head_first: called
                # on the example's head-first tensors, layout changes included.
                fwd_baselines.update(fla_baselines)
                fwd_dtypes.update(
                    {f"baselines:{name}": inputs.q.dtype for name in fla_baselines}
                )
                bwd_baselines["fla.head_first"] = fla_baselines["fla.head_first"]
            record(
                hl_fn,
                fwd_baselines,
                (inputs.q, inputs.k, inputs.v),
                rtol=ACC_FWD_TOL,
                atol=0,
                output_dtypes=fwd_dtypes,
                reference_note=(
                    "The recurrent reference and compile.recurrent return FP32; "
                    "Helion, FLA and chunked baselines return the input dtype."
                ),
            )
            record(
                hl_fn,
                bwd_baselines,
                (inputs.q, inputs.k, inputs.v),
                bwd=True,
                rtol=ACC_BWD_TOL,
                atol=0,
            )
            cases[-1].gradient_inputs = tuple(
                getattr(inputs, name) for name in harness.grad_tensors
            )
            cases[-1].gradient_names = harness.grad_tensors
            if module == "linear.example_kda":
                for varlen in [False, True]:
                    length = shape[2]
                    prepared = harness.make_inputs(
                        *shape,
                        fused_preamble=True,
                        varlen=varlen,
                        varlen_lengths=[length // 2, length // 4, length // 4],
                    )

                    def prepared_hl(
                        q: torch.Tensor,
                        k: torch.Tensor,
                        v: torch.Tensor,
                        prepared: Any = prepared,
                    ) -> torch.Tensor:
                        return harness.helion_fwd(
                            dataclasses.replace(prepared, q=q, k=k, v=v), 64
                        )

                    def prepared_ref(
                        q: torch.Tensor,
                        k: torch.Tensor,
                        v: torch.Tensor,
                        prepared: Any = prepared,
                        varlen: bool = varlen,
                    ) -> torch.Tensor:
                        output = harness.reference(
                            dataclasses.replace(prepared, q=q, k=k, v=v)
                        )
                        return output.transpose(1, 2) if varlen else output

                    prepared_baselines: dict[str, Callable] = {"aten": prepared_ref}
                    compile_recurrent = length <= COMPILE_RECURRENT_MAX_T
                    if compile_recurrent:
                        prepared_baselines["compile.recurrent"] = torch.compile(
                            prepared_ref, fullgraph=True
                        )
                    prepared_fla = linear_fla_baselines(harness, prepared)
                    prepared_baselines.update(prepared_fla)
                    record(
                        prepared_hl,
                        prepared_baselines,
                        (prepared.q, prepared.k, prepared.v),
                        rtol=0.03,
                        atol=0.05,
                        output_dtypes={
                            "cute:helion": prepared.q.dtype,
                            "triton:helion": prepared.q.dtype,
                            **{
                                f"baselines:{name}": prepared.q.dtype
                                for name in prepared_fla
                            },
                        },
                        reference_note=(
                            "The recurrent reference and its compiled baseline "
                            "return FP32; Helion and FLA return the input dtype."
                        ),
                        auto_compile=compile_recurrent,
                    )
            if module in {"linear.example_kda", "linear.example_vanilla_linear_attn"}:
                from helion._testing.linear_attention_utils import (
                    recurrent_step_reference,
                )
                from helion.experimental.linear_attention import recurrent_step

                batch, heads, d, dv = RECURRENT_STEP_SHAPES[i]
                q, k, v = (
                    rand(batch, heads, 1, d),
                    rand(batch, heads, 1, d),
                    rand(batch, heads, 1, dv),
                )
                state = rand(batch, heads, d, dv)
                correction = module == "linear.example_kda"
                alpha = torch.rand(
                    (batch, heads, 1, d) if correction else (batch, heads, 1),
                    device="cuda",
                )
                beta = (
                    torch.rand(batch, heads, 1, device="cuda") if correction else None
                )
                # Both return (output, new_state) and leave ``state`` untouched,
                # so the timed region is the step itself: no state clone.
                record(
                    recurrent_step,
                    recurrent_step_reference,
                    (q, k, v, state, alpha, beta),
                )
        else:
            description = f"workload {i + 1}; see tensor metadata"
            if module == "concatenate":
                rows, a, b = [(256, 128, 256), (2048, 512, 768), (8192, 1024, 2048)][i]
                record(
                    {"simple": m.concat2d_dim1_simple, "masked": m.concat2d_dim1},
                    lambda x, y: torch.cat((x, y), dim=1),
                    (rand(rows, a), rand(rows, b)),
                )
            elif module == "cross_entropy":
                rows, cols = [(256, 1024), (1024, 16384), (2048, 65536)][i]
                x = rand(rows, cols)
                y = torch.randint(cols, (rows,), device="cuda")
                record(m.cross_entropy, F.cross_entropy, (x, y), rtol=1e-4, atol=1e-4)
            elif module == "embedding":
                rows, cols, batch, seq = [
                    (4096, 128, 16, 128),
                    (32768, 512, 32, 256),
                    (65536, 1024, 64, 512),
                ][i]
                x = torch.randint(rows, (batch, seq), device="cuda", dtype=torch.int32)
                record(m.embedding, F.embedding, (x, rand(rows, cols)), rtol=0, atol=0)
            elif module == "grouped_gemm":
                groups, rows, k, n = [
                    (4, 64, 128, 128),
                    (8, 128, 512, 512),
                    (16, 256, 1024, 1024),
                ][i]
                aa = [
                    rand(rows * (1 + j % 4), k, dtype=torch.bfloat16)
                    for j in range(groups)
                ]
                bb = [rand(k, n, dtype=torch.bfloat16) for j in range(groups)]
                packed_a, packed_b, offsets = m._pack_group_inputs(aa, bb)

                # Packing is input preparation; all providers consume the same packed layout.
                def reference(
                    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor
                ) -> torch.Tensor:
                    return a @ b

                record(
                    {
                        "jagged": m.grouped_gemm_jagged,
                        "persistent": m.grouped_gemm_jagged_persistent,
                    },
                    reference,
                    (packed_a, packed_b, offsets),
                    rtol=1e-2,
                    atol=0.05,
                )
            elif module == "grouped_gemm_capacity":
                groups, cap, k, n = [
                    (4, 64, 128, 128),
                    (8, 128, 512, 512),
                    (16, 256, 1024, 1024),
                ][i]
                # Deterministic skewed counts spanning empty (0) groups up
                # to exactly-full (cap) groups across the three shapes, as
                # the capacity-dispatched regime guarantees.
                counts = [(cap // 4) * (j % 5) for j in range(groups)]
                starts = [0]
                for count in counts:
                    starts.append(starts[-1] + count)
                offsets = torch.tensor(starts, device="cuda", dtype=torch.int32)
                aa = rand(starts[-1], k, dtype=torch.bfloat16)
                bb = rand(groups, n, k, dtype=torch.bfloat16)

                def reference(
                    a: torch.Tensor,
                    w: torch.Tensor,
                    o: torch.Tensor,
                    cap_: int,
                    block_m: int,
                    trans_b: bool,
                ) -> torch.Tensor:
                    return torch.cat(
                        [
                            a[int(o[g]) : int(o[g + 1])]
                            @ w[g].transpose(-2, -1).to(a.dtype)
                            for g in range(w.size(0))
                        ]
                    )

                # block_m must divide cap (padded-space group id invariant).
                record(
                    m.gg_capacity_fwd,
                    reference,
                    (aa, bb, offsets, cap, 64, True),
                    rtol=1e-2,
                    atol=0.05,
                )
            elif module == "grpo_loss":
                batch, seq, vocab = [(1, 64, 1024), (2, 128, 4096), (4, 256, 16384)][i]
                logits = rand(batch, seq + 1, vocab, dtype=torch.bfloat16, grad=True)
                old = rand(batch, seq)
                ref = rand(batch, seq)
                ids = torch.randint(vocab, (batch, seq), device="cuda")
                adv = rand(batch)
                mask = torch.ones(batch, seq, device="cuda")
                args = (logits, old, ref, ids, adv, mask, 0.9, 0.2, 0.2, 0.4)
                # The example's own test compares BF16 kernels with an FP32
                # reference. BF16 log-softmax output rounding changes the loss.

                def reference(logits: torch.Tensor, *rest: Any) -> Any:
                    return m.torch_grpo_loss(logits.float(), *rest)

                reference_note = (
                    "Only reference logits are promoted from BF16 to FP32 before "
                    "log-softmax. Forward outputs are FP32 for both providers; "
                    "gradients return to the original BF16 logits. No output "
                    "dtype mismatch is permitted."
                )
                record(
                    m.helion_grpo_loss,
                    reference,
                    args,
                    rtol=0.03,
                    atol=0.03,
                    reference_note=reference_note,
                )
                record(
                    lambda *a: m.helion_grpo_loss(*a)[0],
                    lambda *a: reference(*a)[0],
                    args,
                    bwd=True,
                    rtol=0.03,
                    atol=0.03,
                    reference_note=reference_note,
                )
            elif module.startswith("jagged_"):
                rows, length, features = [(16, 32, 32), (64, 128, 64), (256, 256, 128)][
                    i
                ]
                if module == "jagged_dense_add":
                    x, o = m.random_jagged_2d(rows, length, device=testing.DEVICE)
                    record(
                        m.jagged_dense_add_2d,
                        m.jagged_dense_add_2d_reference,
                        (x, o, rand(rows, length)),
                    )
                elif module == "jagged_dense_bmm":
                    args = m.random_input(
                        D=features,
                        K=features,
                        batch_size=rows,
                        max_seq_len=length,
                        dtype=torch.float32,
                    )
                    record(m.jagged_dense_bmm, m.jagged_dense_bmm_reference, args)
                else:
                    lengths = torch.randint(1, length + 1, (rows,), device="cuda")
                    offsets = F.pad(lengths.cumsum(0), (1, 0))
                    nnz = int(offsets[-1])
                    x = rand(nnz, features)
                    if module == "jagged_layer_norm":
                        record(
                            m.jagged_layer_norm_kernel,
                            m.reference_jagged_layer_norm_pytorch,
                            (x, offsets, 1e-6),
                        )
                    elif module == "jagged_mean":
                        counts = torch.randint(
                            1, features + 1, (rows,), device="cuda", dtype=torch.int32
                        )
                        record(
                            m.jagged_mean_kernel,
                            m.reference_jagged_mean_kernel_pytorch,
                            (x, offsets, counts, features),
                        )
                    elif module == "jagged_softmax":
                        record(
                            m.jagged_softmax_kernel,
                            m.reference_jagged_softmax_pytorch,
                            (x, offsets),
                        )
                    elif module == "jagged_sum":
                        record(
                            m.jagged_sum_kernel,
                            m.reference_jagged_sum_kernel_pytorch,
                            (x, offsets),
                        )
                    elif module == "jagged_hstu_attn_2":
                        heads, d = 4, features
                        args = (
                            length,
                            1 / d**2,
                            1 / length,
                            rand(nnz, heads, d),
                            rand(nnz, heads, d),
                            rand(nnz, heads, d),
                            offsets.int(),
                        )
                        record(
                            m.jagged_hstu_attention,
                            m.reference_jagged_hstu_attention,
                            args,
                            rtol=1e-2,
                            atol=1e-2,
                        )
            elif module == "layer_norm":
                rows, cols = [(256, 1024), (4096, 4096), (8192, 8192)][i]
                x = rand(rows, cols, dtype=torch.bfloat16, grad=True)
                w = rand(cols, dtype=torch.bfloat16, grad=True)
                b = rand(cols, dtype=torch.bfloat16, grad=True)
                for mode in [False, True]:
                    record(
                        m.layer_norm,
                        F.layer_norm,
                        (x, [cols], w, b, 1e-4),
                        bwd=mode,
                        rtol=1e-2,
                        atol=1e-2,
                    )
            elif module == "mla_attention":
                t, n_heads = [(20, 2), (36, 4), (52, 8)][i]
                q, k, v, _dh = m._make_mla_inputs(t=t, n_heads=n_heads)
                description = f"mla_attention(t={t}, heads={n_heads})"
                for causal in (False, True):
                    record(
                        m.mla_attention,
                        m._oracle,
                        (q, k, v, causal),
                        rtol=2e-3,
                        atol=2e-4,
                    )
            elif module == "rope":
                batch, qh, kh, seq, d = [
                    (1, 4, 2, 128, 64),
                    (2, 16, 4, 512, 128),
                    (4, 32, 8, 2048, 128),
                ][i]
                q = rand(batch, qh, seq, d, dtype=torch.bfloat16, grad=True)
                k = rand(batch, kh, seq, d, dtype=torch.bfloat16, grad=True)
                angles = rand(batch, seq, d, dtype=torch.bfloat16)
                # The example checks its kernel at atol 1e-2; the torch.compile
                # baseline's fused rounding flips one BF16 ulp (0.0156) where
                # the eager reference cancels to zero (15 of 2M elements), so
                # that baseline alone is allowed one more ulp.
                for mode in [False, True]:
                    record(
                        m.rope,
                        m.rope_pytorch,
                        (q, k, angles.cos(), angles.sin()),
                        bwd=mode,
                        rtol=1e-2,
                        atol=1e-2,
                        tolerances={"baselines:torch.compile": (1e-2, 2e-2)},
                    )
            elif module == "segment_reduction":
                nodes, edges, features = [
                    (100, 2000, 128),
                    (1024, 32768, 128),
                    (4096, 262144, 256),
                ][i]
                indices = torch.randint(nodes, (edges,), device="cuda").sort()[0]
                record(
                    m.segmented_reduction_helion,
                    {
                        "aten": m.segmented_reduction_pytorch,
                        "handwritten-triton": m.segmented_reduction_triton,
                    },
                    (indices, rand(edges, features), nodes),
                )
            elif module == "low_mem_dropout":
                size = [262144, 4194304, 33554432][i]
                args = (0.25, rand(size), 123)
                record(
                    m.low_mem_dropout, lambda p, x, seed: F.dropout(x, p, True), args
                )
                record(
                    m.low_mem_dropout_bwd,
                    lambda p, x, seed: F.dropout(x, p, True),
                    args,
                )
                for case in cases:
                    case.check = "dropout"
            elif module in {"mamba2_chunk_scan", "mamba2_chunk_state"}:
                batch, heads, groups, seq, chunk, d, ds = [
                    (1, 4, 1, 256, 64, 32, 32),
                    (2, 8, 2, 1024, 64, 64, 64),
                    (2, 16, 4, 2048, 128, 64, 128),
                ][i]
                nchunks = seq // chunk
                x = rand(batch, seq, heads, d, dtype=torch.bfloat16)
                dt = torch.rand(
                    batch, heads, nchunks, chunk, device="cuda", dtype=x.dtype
                )
                da = -torch.rand_like(dt).cumsum(-1)
                b = rand(batch, seq, groups, ds, dtype=torch.bfloat16)
                if module == "mamba2_chunk_state":
                    record(
                        m.helion_mamba2_chunk_state_kernel,
                        m.ref_chunk_state,
                        (b, x, dt, da),
                    )
                else:
                    cb = rand(
                        batch, nchunks, groups, chunk, chunk, dtype=torch.bfloat16
                    )
                    prev = rand(batch, nchunks, heads, d, ds, dtype=torch.bfloat16)
                    record(
                        m.helion_mamba2_chunk_scan_kernel,
                        m.ref_chunk_scan,
                        (cb, x, dt, da, b, prev, rand(heads, dtype=torch.bfloat16)),
                    )
            elif module == "gdn_fwd_h":
                shape = [
                    (1, 4, 256, 64, 32, 32),
                    (1, 8, 512, 64, 64, 64),
                    (2, 8, 1024, 128, 64, 128),
                ][i]
                m.test(*shape)
                # The example checks its kernel at atol 0.1; torch.compile's
                # fused reference accumulates two state elements differently
                # (0.115 off at workload 2), so that baseline alone is allowed
                # 0.2.
                cases[0].tolerances["baselines:torch.compile"] = (cases[0].rtol, 0.2)
            elif module == "nvfp4_gemm":
                # This example pins backend='cute' at decoration time. Explicitly
                # retarget its bodies for the Triton experiment, so a Triton result
                # can never accidentally be a measurement of a CuTe kernel.
                if os.environ.get("HELION_BACKEND") == "triton":
                    for kernel in [
                        m._nvfp4_matmul_single_pass_kernel,
                        m._nvfp4_w4a4_matmul_kernel,
                    ]:
                        kernel.settings.backend = "triton"
                        # Its backend-dependent default was resolved for cute.
                        kernel.settings.cute_rng_stream = "word0"
                        kernel.configs = []
                shape = [(128, 256, 128), (512, 1024, 512), (1024, 2048, 1024)][i]
                m.check_w4a16(*shape)
                m.check_w4a4(*shape)
                # nvfp4_scaled_matmul is an ATen wrapper, not a Helion kernel.
                cases[-1].baselines["aten.scaled_mm"] = m.nvfp4_scaled_matmul
            elif module == "nvfp4_gemv":
                rows, kbytes = [(256, 128), (2048, 512), (8192, 2048)][i]
                backend = os.environ.get("HELION_BACKEND", "triton")
                m.check_bf16in(rows, kbytes, backend)
                m.check_fp4in(rows, kbytes, backend)
                # The examples name the kernel after the backend; the inventory
                # and each backend's worker must agree on one candidate name.
                for case in cases[-2:]:
                    (kernel,) = case.kernels.values()
                    case.kernels = {"helion": kernel}
            elif module == "aot_compile_example":
                rows, cols = [(256, 256), (1024, 1024), (4096, 4096)][i]
                record(
                    m.add_2d,
                    torch.add,
                    (
                        rand(rows, cols, dtype=torch.bfloat16),
                        rand(rows, cols, dtype=torch.bfloat16),
                    ),
                )
            elif module == "aot_example":
                rows, cols = [(256, 256), (1024, 1024), (4096, 4096)][i]
                x = rand(rows, cols, dtype=torch.bfloat16)
                record(m.vector_scale, operator.mul, (x.flatten(), 2.5))
                record(m.row_softmax, lambda x: x.softmax(-1), (x,))
                record(m.col_reduce_sum, lambda x: x.sum(0), (x,))
                record(
                    m.rms_norm_batched,
                    lambda x: F.rms_norm(x, [x.shape[-1]], eps=1e-5),
                    (x,),
                )
                record(
                    m.rms_norm_oneshot,
                    lambda x: F.rms_norm(x, [x.shape[-1]], eps=1e-5),
                    (x,),
                )
                record(
                    m.matmul_custom_key,
                    torch.matmul,
                    (x, rand(cols, rows, dtype=x.dtype)),
                )
                record(m.sum_aot, lambda x: x.sum(-1), (x,))
            else:
                raise ValueError(module)
        for case in cases:
            case.description = description
            if module in LINEAR:
                case.check = "relative_l2"
                case.rtol = ACC_BWD_TOL if case.mode == "backward" else ACC_FWD_TOL
                case.atol = 0
        return cases
