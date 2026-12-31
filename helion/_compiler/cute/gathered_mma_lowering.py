"""Cache-safe metadata and late lowering for direct gathered contractions."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import sympy
import torch

from ... import exc
from ..compile_environment import CompileEnvironment
from ..device_function import ConstExprArg
from ..device_function import TensorArg
from ..device_function import TensorSizeArg
from ..device_function import _exact_thread_block_dims
from ..host_function import HostFunction
from .flat_gather_lane import base_aligned_for_seed
from .gathered_mma import GatherTensorFacts
from .gathered_mma import analyze_gathered_mma_region
from .gathered_mma import gathered_operands_admitted
from .gathered_mma_codegen import emit_gathered_mma_region
from .memory_ops import tensor_has_specialized_base_alignment
from .promote_output_axis import _fresh_tensors
from .state import cute_codegen_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable

    from ..device_function import DeviceFunction


def _exact_values(
    env: CompileEnvironment, inputs: Iterable[torch.Tensor]
) -> Callable[[int | torch.SymInt | sympy.Expr], int | None]:
    """An evaluator of sizes and strides to the integers the bound kernel's
    metadata cache key guards: those of the input tensors among ``inputs``,
    and expressions in them."""
    guarded: dict[sympy.Expr, sympy.Integer] = {}

    def expression(value: int | torch.SymInt) -> sympy.Expr:
        return (
            env.shape_env.replace(value._sympy_())
            if isinstance(value, torch.SymInt)
            else sympy.Integer(value)
        )

    for tensor in inputs:
        if env.tensor_input_source(tensor) is None:
            continue
        for value in (*tensor.shape, *tensor.stride()):
            hint = env.keyed_hint(value)
            if hint is not None:
                guarded[expression(value)] = sympy.Integer(hint)

    def exact(value: int | torch.SymInt | sympy.Expr) -> int | None:
        key = value if isinstance(value, sympy.Expr) else expression(value)
        result = env.shape_env.replace(key).xreplace(guarded)
        return int(result) if isinstance(result, sympy.Integer) else None

    return exact


def _tensor_facts(
    env: CompileEnvironment,
    tensor: torch.Tensor,
    exact: Callable[[int | torch.SymInt | sympy.Expr], int | None],
    fresh: set[torch.Tensor],
    input_aligned: Callable[[CompileEnvironment, torch.Tensor, int], bool],
) -> GatherTensorFacts | None:
    """The exact layout of an input or of a fresh allocation, or None for a
    tensor the proof cannot use: another dtype, a size or stride the cache
    key does not fix, storage that is neither an input's nor fresh."""
    if tensor.dtype not in (torch.float16, torch.bfloat16, torch.int32):
        return None
    shape = tuple(exact(size) for size in tensor.shape)
    strides = tuple(exact(stride) for stride in tensor.stride())
    if any(value is None for value in (*shape, *strides)):
        return None
    alignment = tensor.element_size()
    if env.tensor_input_source(tensor) is not None:
        if input_aligned(env, tensor, 16):
            alignment = 16
    elif (
        tensor in fresh
        and env.tensor_placement_is_known(tensor)
        and exact(tensor.storage_offset()) == 0
    ):
        alignment = 16
    else:
        return None
    return GatherTensorFacts(
        env.backend.dtype_str(tensor.dtype),
        tuple(value for value in shape if value is not None),
        tuple(value for value in strides if value is not None),
        alignment,
    )


def gathered_operands_seedable(
    env: CompileEnvironment,
    host: HostFunction,
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor | None,
) -> bool:
    """``gathered_operands_admitted`` for the compiler seeds, ahead of code
    generation: each tensor is read as ``gathered_tensor_facts`` reads it
    (``_tensor_facts``), so a kernel the late proof admits passes here.

    No device function names the kernel's tensor arguments yet, so sizes and
    strides are resolved against every kernel input, where the late proof
    resolves them against the inputs among the device function's tensor
    arguments.  A size that only an input the device code does not read
    fixes therefore passes here and is refused there: the seeds then stay
    refused trials.

    The seeds run before the binding records its inputs' pointer residues,
    so an input's base is read as the other seeds read it
    (``base_aligned_for_seed``: from the example input, under the conditions
    the bound proof holds it to).  ``out`` is the one tensor the kernel
    stores to, or None where the caller cannot name it.
    """
    if not env.exact_input_metadata_holds():
        return False
    with host:
        exact = _exact_values(env, env.input_sources)
        fresh = _fresh_tensors(host)
        lhs_facts, rhs_facts, out_facts = (
            None
            if tensor is None
            else _tensor_facts(env, tensor, exact, fresh, base_aligned_for_seed)
            for tensor in (lhs, rhs, out)
        )
    if (
        lhs_facts is None
        or rhs_facts is None
        or (out is not None) != (out_facts is not None)
    ):
        return False
    return gathered_operands_admitted(lhs_facts.dtype, lhs_facts, rhs_facts, out_facts)


def gathered_tensor_facts(
    df: DeviceFunction,
) -> tuple[dict[str, GatherTensorFacts], dict[str, int]] | None:
    """Read exact dimensions guarded by the bound-kernel metadata cache key.

    Runtime weak references need not remain alive. Integer hints are used only
    for input dimensions/strides whose exact values are dispatch facts; fresh
    output metadata must be an expression of those same guarded dimensions.
    Dynamic scalar arguments and device metadata contents are never constants.
    """
    env = CompileEnvironment.current()
    if not env.exact_input_metadata_holds():
        return None
    tensor_args = [arg for arg in df.arguments if isinstance(arg, TensorArg)]
    exact = _exact_values(env, [arg.fake_value for arg in tensor_args])
    fresh = _fresh_tensors(HostFunction.current())
    tensors: dict[str, GatherTensorFacts] = {}
    for arg in tensor_args:
        facts = _tensor_facts(
            env, arg.fake_value, exact, fresh, tensor_has_specialized_base_alignment
        )
        if facts is not None:
            tensors[arg.name] = facts
    constants = {}
    for arg in df.arguments:
        if isinstance(arg, ConstExprArg):
            parsed = ast.parse(arg.host_str(), mode="eval").body
            if isinstance(parsed, ast.Constant) and type(parsed.value) is int:
                constants[arg.name] = parsed.value
        elif isinstance(arg, TensorSizeArg):
            value = exact(arg.tensor_arg.fake_value.shape[arg.dim])
            if value is not None:
                constants[arg.name] = value
    for key, arg in df._expr_args.items():
        value = exact(key)
        if value is not None:
            constants[arg.name] = value
    return tensors, constants


def lower_gathered_matmul(
    body: list[ast.stmt],
    df: DeviceFunction,
    *,
    boundary_names: set[str],
    disjoint_pairs: set[frozenset[str]],
) -> list[ast.stmt]:
    """Lower only an explicitly selected and fully proved pipeline region."""
    env = CompileEnvironment.current()
    sites = df.cute_state.lanes.collective_mma_sites
    facts = gathered_tensor_facts(df)
    thread_dims = _exact_thread_block_dims(df.tile_strategy)
    if (
        env.config_spec.target_device_capability is None
        or env.config_spec.target_device_capability[0] != 10
        or len(sites) != 1
        or facts is None
        or thread_dims is None
        or cute_codegen_state(df.codegen).wrapper_plans
        or df.cute_state.tcgen05.matmul_plan is not None
        or df.cute_state.tcgen05.matmul_fx_nodes
        or df.cute_state.has_tcgen05_fragment_epilogue_plan
    ):
        raise exc.BackendUnsupported(
            "cute", "gathered MMA requires one isolated SM100 region"
        )
    tensors, constants = facts
    region = analyze_gathered_mma_region(
        body,
        sites[0],
        boundary_names=boundary_names,
        tensors=tensors,
        constants=constants,
        thread_dims=thread_dims,
        disjoint_pairs=disjoint_pairs,
    )
    bn = df.config.get("cute_gathered_mma_n", 256)
    stages = df.config.get("cute_gathered_mma_stages", 3)
    if (
        region is None
        or type(bn) is not int
        or bn not in (128, 256, 512)
        or type(stages) is not int
        or stages not in (2, 3, 4)
        or (128 + bn) * 64 * 2 * stages + 18432 > 232448
    ):
        raise exc.BackendUnsupported(
            "cute", "unproved gathered MMA operands, effects, or geometry"
        )
    emit_gathered_mma_region(
        region,
        sites[0],
        df,
        bn=bn,
        stages=stages,
        constants=constants,
        thread_dims=thread_dims,
    )
    return body
