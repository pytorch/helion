"""SM120 prefill attention over a global layer's q4_gs32_zpf16 KV pool: the BF16-KV attention plan's q4 mode.

``helion._testing.q4_kv_attention.q4_kv_prefill_attention`` is the segmented BF16-KV pool attention source
(``bf16_kv_attention_sm120``) over a global layer's flat history, line for line, with each K and V tile decoded from
the pool's packed q4_gs32_zpf16 rows (``q4_gs32_zpf16_proof.decoded_tile``).  ``bf16_kv_attention_sm120`` proves it beside
the BF16 source and plans it as the BF16-KV plan with ``kv_format`` ``KV_FORMAT_Q4_GS32_ZPF16``, whose launch copies the packed rows and decodes
each block into the BF16 tiles its compute reads (``sm120_bf16_kv_attention_runtime``'s ``Q4``): the values
ExecuTorch's ``triton::kv_scratch`` decodes, bit for bit, so the output is the BF16-KV plan's over the decoded pool.

``plan_q4_kv_attention_sm120`` is that plan for a kernel the q4 proof took; a caller (ExecuTorch's attention swap)
probes for this module and name to know that Helion serves q4_gs32_zpf16 storage.

The proof places the source's codes, scales and offsets views in each packed row by their storage offsets relative to
their storage input's.  A binding traces a tensor argument at a concrete storage offset, which it does not key, when its
shapes are static, and with dynamic shapes for a tensor whose dims are all static (or that has none) and, on a PyTorch
that keeps a zero offset static (pytorch/pytorch#208616), for a tensor that starts its storage; a view the source spells
at an absolute storage offset then lies where the proof wants it at that offset and elsewhere for a storage that starts
further into its allocation.  Helion's generated host code checks the views' placement in every call
(``helion.runtime.cute.q4_kv_views``), but a caller that lowers the call into a graph and replays it with inputs at
other offsets than it traced (ExecuTorch, eagerly) runs no host code.  So a binding the q4 proof took that traced a
tensor argument at a concrete storage offset is bound again with each such argument at a symbolic storage offset, its
sizes and strides the binding's (``CompileEnvironment.symbolic_storage_offsets``), where the proof refuses a view whose
offset from its storage input's depends on that symbol (``_offset_from_base``), as it does for offsets that are symbols
already; the binding is refused unless the proof holds there too (``check_q4_views_follow_their_storage``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import torch

from ... import exc
from ...language.constexpr import ConstExpr
from ...runtime.kernel import apply_mark_static
from ...runtime.kernel import maybe_skip_dtype_check_in_meta_registrations
from ..compile_environment import CompileEnvironment
from ..inductor_lowering_extra import patch_inductor_lowerings
from ..kernel_compiler import KernelCompiler
from ..variable_origin import ArgumentOrigin
from .bf16_kv_attention_sm120 import KV_FORMAT_BF16
from .bf16_kv_attention_sm120 import KV_FORMAT_Q4_GS32_ZPF16
from .bf16_kv_attention_sm120 import plan_bf16_kv_attention_sm120
from .state import cute_env_state

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...runtime.kernel import BoundKernel
    from ..device_ir import GraphInfo
    from .bf16_kv_attention_sm120 import Bf16KvAttentionPlan


def plan_q4_kv_attention_sm120(
    graphs: Sequence[GraphInfo],
) -> Bf16KvAttentionPlan | None:
    """The BF16-KV plan of a proved ``q4_kv_prefill_attention`` (``KV_FORMAT_Q4_GS32_ZPF16``), or None."""
    plan = plan_bf16_kv_attention_sm120(graphs)
    if plan is None or plan.match.kv_format != KV_FORMAT_Q4_GS32_ZPF16:
        return None
    return plan


def _q4_proved(env: CompileEnvironment) -> bool:
    """Whether the binding's proof took a packed pool's spelling (q4_gs32_zpf16 or NVFP4,
    ``nvfp4_pool_attention_sm120``): both place their views by storage offset."""
    match = cute_env_state(env).bf16_kv_attention_match
    return match is not None and match.kv_format != KV_FORMAT_BF16


def _plan_can_render(env: CompileEnvironment) -> bool:
    """Whether the proved plan can render for the binding (``plan_bf16_kv_attention_sm120``): a static query length
    needs the binding's exact input metadata to hold (not an input bound from an outer trace); a runtime query
    length's match already requires its layouts keyed (``_dynamic_layout_keyed``)."""
    match = cute_env_state(env).bf16_kv_attention_match
    return match is not None and (match.lq is None or env.exact_input_metadata_holds())


def _traced_at_a_concrete_offset(bound: BoundKernel[Any]) -> bool:
    """Whether the binding traced a tensor argument at a concrete storage offset (module docstring)."""
    return any(
        isinstance(arg, torch.Tensor)
        and not isinstance(arg.storage_offset(), torch.SymInt)
        for arg in bound.fake_args
    )


def check_q4_views_follow_their_storage(
    bound: BoundKernel[Any], args: tuple[object, ...]
) -> None:
    """Refuse a binding that a packed pool's proof (q4_gs32_zpf16 or NVFP4) took and that traced a tensor argument at a concrete storage offset unless
    the proof also holds with each such argument at a symbolic storage offset (module docstring): the kernel bound again,
    in an environment of its own, from ``args``.  Raises ``BackendUnsupported``; a binding whose offsets are all symbols,
    one the proof did not take, and one whose plan cannot render (``_plan_can_render``: an input bound from an outer
    trace) pass."""
    env = bound.env
    if (
        not _q4_proved(env)
        or not _plan_can_render(env)
        or not _traced_at_a_concrete_offset(bound)
    ):
        return

    kernel = bound.kernel
    probe = CompileEnvironment(
        env.device,
        env.settings,
        index_dtype=env.index_dtype,
        wide_empty_grid=env.wide_empty_grid,
        symbolic_storage_offsets=True,
    )
    fake_args: list[object] = []
    constexpr_args: dict[str, object] = {}
    error: Exception | None = None
    with probe:
        for name, arg, annotation in zip(
            kernel.signature.parameters, args, kernel._annotations, strict=False
        ):
            if isinstance(arg, ConstExpr) or annotation is ConstExpr:
                value = arg.value if isinstance(arg, ConstExpr) else arg
                fake_args.append(value)
                constexpr_args[name] = value
            else:
                fake_args.append(probe.to_fake(arg, ArgumentOrigin(name)))
        # as the binding does: its mark_static dims specialized, and its runtime argument values
        apply_mark_static(probe, args, fake_args)
        runtime_args = dict(zip(kernel.signature.parameters, args, strict=False))
        try:
            with (
                maybe_skip_dtype_check_in_meta_registrations(),
                patch_inductor_lowerings(),
                probe.use_runtime_arg_values(runtime_args),
            ):
                KernelCompiler(probe).compile(kernel.fn, fake_args, constexpr_args)
        # the proof is what is asked: any failure refuses it, chained below
        except Exception as e:
            error = e
    if error is None and _q4_proved(probe):
        return
    if error is not None:
        raise exc.BackendUnsupported(
            "cute",
            "the packed-KV attention plan (q4_gs32_zpf16 or NVFP4) could not be checked at symbolic storage offsets: "
            f"binding the kernel with its inputs there raised {type(error).__name__}",
        ) from error
    raise exc.BackendUnsupported(
        "cute",
        "a packed-KV attention (q4_gs32_zpf16 or NVFP4) whose scales or offsets views lie where the plan reads them "
        "only at the storage offsets its binding traced: spell them relative to their storage input (its views and "
        "slices), so they follow a storage that starts further into its allocation",
    )


__all__ = [
    "KV_FORMAT_Q4_GS32_ZPF16",
    "check_q4_views_follow_their_storage",
    "plan_q4_kv_attention_sm120",
]
