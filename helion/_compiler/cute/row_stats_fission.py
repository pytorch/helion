"""Automatic bind-time fission of N-invariant row-statistics pre-loops on CuTe.

A kernel whose single 2-D output loop ``for tile_m, tile_n in hl.tile([m, n]):``
starts with a ``tile_n``-independent reduction loop over ``k`` (e.g. exact
RMSNorm, LayerNorm, residual-norm, GeLU-LayerNorm, or rowwise FP8 quantization)
whose ``[tile_m]`` statistics feed the subsequent ``addmm`` / ``hl.dot`` loop
recomputes those row statistics ``ceil(N / BN)`` times.

Because the leading statistics pass has no side effects and never depends on
``tile_n``, hoisting it into a preceding 1-D ``for tile_m in hl.tile(m):``
launch (writing ``[m]`` scratch vector(s), and optionally materializing the
pure ``tile_n``-independent ``[m, k]`` matmul LHS when the compute/bandwidth
cost model proves Stage-0 materialization beats N-tile recomputation) computes
row statistics once per row via :class:`MaterializedFissionPlan`.
"""

from __future__ import annotations

import ast
import inspect
import logging
import textwrap
from typing import TYPE_CHECKING
from typing import cast

import torch

from ... import _compat
from ... import exc
from ... import language as hl
from ...language.atomic_ops import ATOMIC_OPS
from ..ast_extension import ExtendedAST
from ..ast_extension import create
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..kernel_compiler import KernelCompiler
from ..type_info import IterType
from ..type_info import SequenceType
from ..type_info import TensorType
from ..type_info import TileIndexType
from ..variable_origin import ArgumentOrigin
from .full_slice_matmul import _bound_names
from .full_slice_matmul import _global_reference
from .full_slice_matmul import _global_value
from .full_slice_matmul import _pure_host_prelude
from .materialized_fission import MaterializedFissionPlan
from .materialized_fission import _clone_untyped
from .materialized_fission import collect_fresh_host_captures
from .materialized_fission import create_fission_analysis_env
from .materialized_fission import fresh_local_name

if TYPE_CHECKING:
    from typing import Any

    from ...runtime.kernel import Kernel
    from ..compile_environment import CompileEnvironment
    from ..host_function import HostFunction

log = logging.getLogger(__name__)

_MATMUL_NAMES = frozenset({"addmm", "dot", "mm", "matmul"})
_REDUCTION_NAMES = frozenset({"sum", "amax", "amin", "mean", "max", "min", "prod"})
_MUTATING_NAMES = frozenset(
    {
        "store",
        "scatter",
        "put",
        "inline_asm_elementwise",
        "inline_triton",
        *(fn.__name__ for fn in ATOMIC_OPS),
    }
)
_IMPURE_TARGET_IDS: frozenset[int] = frozenset(
    id(fn)
    for fn in (
        *ATOMIC_OPS,
        hl.store,
        hl.barrier,
        hl.inline_asm_elementwise,
        hl.inline_triton,
    )
)
# Identity-based allowlist of pure K-tile-independent elementwise functions and
# tensor methods safe to hoist from ``[tm, tk]`` to ``[stats_m, :]``.
_PURE_TORCH_FUNCTION_IDS: frozenset[int] = frozenset(
    id(fn)
    for fn in (
        torch.abs,
        torch.add,
        torch.clamp,
        torch.clamp_max,
        torch.clamp_min,
        torch.cos,
        torch.div,
        torch.erf,
        torch.erfc,
        torch.exp,
        torch.exp2,
        torch.expm1,
        torch.fmax,
        torch.fmin,
        torch.isfinite,
        torch.isinf,
        torch.isnan,
        torch.log,
        torch.log1p,
        torch.log2,
        torch.maximum,
        torch.minimum,
        torch.mul,
        torch.nan_to_num,
        torch.neg,
        torch.pow,
        torch.reciprocal,
        torch.relu,
        torch.rsqrt,
        torch.sigmoid,
        torch.sin,
        torch.sqrt,
        torch.square,
        torch.sub,
        torch.tanh,
        torch.where,
        torch.nn.functional.gelu,
        torch.nn.functional.relu,
        torch.nn.functional.silu,
    )
)
_PURE_TENSOR_METHODS = frozenset(
    {
        "abs",
        "bfloat16",
        "clamp",
        "clamp_max",
        "clamp_min",
        "cos",
        "erf",
        "erfc",
        "exp",
        "exp2",
        "expm1",
        "float",
        "half",
        "log",
        "log1p",
        "log2",
        "neg",
        "pow",
        "reciprocal",
        "relu",
        "rsqrt",
        "sigmoid",
        "sin",
        "sqrt",
        "square",
        "tanh",
        "to",
    }
)
_TRANSCENDENTAL_TORCH_FUNCTION_IDS: frozenset[int] = frozenset(
    id(fn)
    for fn in (
        torch.cos,
        torch.erf,
        torch.erfc,
        torch.exp,
        torch.exp2,
        torch.expm1,
        torch.log,
        torch.log1p,
        torch.log2,
        torch.sigmoid,
        torch.sin,
        torch.tanh,
        torch.nn.functional.gelu,
        torch.nn.functional.silu,
    )
)
_TRANSCENDENTAL_TENSOR_METHODS = frozenset(
    {
        "cos",
        "erf",
        "erfc",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log1p",
        "log2",
        "sigmoid",
        "sin",
        "tanh",
    }
)
_ALLOWED_STAT_DTYPES = frozenset({torch.float32, torch.bfloat16, torch.float16})
_MATERIALIZE_LHS_DTYPES = frozenset(
    {torch.float8_e4m3fn, torch.float8_e5m2, torch.bfloat16, torch.float16}
)
# General Stage-0 LHS materialization cost-model parameters (Blackwell SM10x):
# - ``_COST_MODEL_REF_BN``: reference N-tile width (128 cols) for counting how
#   many N-tiles recompute and re-read an inline LHS across the grid.
# - ``_TRANSCENDENTAL_SFU_UNITS``: per-element SFU compute weight of one
#   transcendental call (erf/exp/tanh/log/sigmoid/gelu/silu).
# - ``_SFU_UNITS_PER_WRITTEN_BYTE``: SFU-unit break-even per written byte of an
#   intermediate ``[M, K]`` buffer (256 -> 1 transcendental [16 units] on bf16
#   [2 B] amortizes at ``n_tiles >= 32``, i.e. ``N >= 4096``; 2 transcendentals
#   at ``N >= 2048``).
_COST_MODEL_REF_BN = 128
_TRANSCENDENTAL_SFU_UNITS = 16
_SFU_UNITS_PER_WRITTEN_BYTE = 256
# Require more than one 256-column N tile so fission amortizes its second
# launch instead of adding pure launch + HBM overhead on single-tile N <= 256.
_MIN_FISSION_N = 257
_MAX_LIVE_STATS = 4

# Allowlist of pure functions and methods permitted anywhere in the hoisted
# statistics pre-loop (covering both collapsed and non-collapsed tiled Stage 0
# so arbitrary Python helpers, atomics, random ops, and ``hl.triton_kernel``
# can never be hoisted by either path).
_PURE_STATS_PRELOOP_FUNCTION_IDS: frozenset[int] = _PURE_TORCH_FUNCTION_IDS | frozenset(
    id(fn)
    for fn in (
        torch.sum,
        torch.amax,
        torch.amin,
        torch.mean,
        torch.max,
        torch.min,
        torch.prod,
        hl.zeros,
        hl.full,
        hl.tile,
        float,
    )
)
_PURE_STATS_TENSOR_METHODS = _PURE_TENSOR_METHODS | frozenset(
    {"sum", "amax", "amin", "mean", "max", "min", "prod"}
)


def _is_unshadowed_float_builtin(
    node: ast.expr, host: HostFunction, locals_: set[str]
) -> bool:
    """Whether ``node`` refers to the Python ``float`` builtin (not shadowed
    by a local variable or module global)."""
    return (
        isinstance(node, ast.Name)
        and node.id == "float"
        and node.id not in locals_
        and node.id not in host.fn.__globals__
    )


def _has_disallowed_global_call(
    stmts: list[ast.stmt], host: HostFunction, locals_: set[str]
) -> bool:
    """Fast pre-propagation check rejecting any call whose resolved global
    callable is not in ``_PURE_STATS_PRELOOP_FUNCTION_IDS`` (nor the unshadowed
    ``float`` builtin), so disallowed direct Python helpers are never invoked
    during analysis type propagation."""
    for stmt in stmts:
        for n in ast.walk(stmt):
            if not isinstance(n, ast.Call):
                continue
            if _is_unshadowed_float_builtin(n.func, host, locals_):
                continue
            resolved = _global_value(n.func, host, locals_)
            if (
                resolved is not None
                and id(resolved) not in _PURE_STATS_PRELOOP_FUNCTION_IDS
            ):
                return True
    return False


def _is_pure_stats_preloop_ast(
    typed_stmts: list[ast.stmt], host: HostFunction, locals_: set[str]
) -> bool:
    """Allowlist-verify on the typed pre-loop AST that every call inside the
    hoisted statistics pass resolves to a known pure PyTorch/Helion op or a
    pure method on a :class:`TensorType` receiver (blocking arbitrary Python
    helpers, atomics, random ops, and local module aliases such as
    ``ops = custom_module; ops.sum(...)``)."""
    for stmt in typed_stmts:
        for n in ast.walk(stmt):
            if not isinstance(n, ast.Call):
                continue
            if _is_unshadowed_float_builtin(n.func, host, locals_):
                continue
            resolved = _global_value(n.func, host, locals_)
            if resolved is not None:
                if id(resolved) not in _PURE_STATS_PRELOOP_FUNCTION_IDS:
                    return False
            elif (
                isinstance(n.func, ast.Attribute)
                and n.func.attr in _PURE_STATS_TENSOR_METHODS
                and _global_value(n.func.value, host, locals_) is None
                and isinstance(cast("ExtendedAST", n.func.value)._type_info, TensorType)
            ):
                continue
            else:
                return False
    return True


def _call_attr_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


def _contains_name(nodes: list[ast.stmt] | ast.AST, target: str) -> bool:
    seq = nodes if isinstance(nodes, list) else [nodes]
    return any(
        isinstance(n, ast.Name) and n.id == target
        for stmt in seq
        for n in ast.walk(stmt)
    )


def _match_2d_mk_subscript(
    node: ast.AST, m_var: str, k_var: str
) -> ast.Subscript | None:
    """Match ``base[m_var, k_var]``."""
    if not (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple)):
        return None
    elts = node.slice.elts
    if (
        len(elts) == 2
        and isinstance(elts[0], ast.Name)
        and elts[0].id == m_var
        and isinstance(elts[1], ast.Name)
        and elts[1].id == k_var
    ):
        return node
    return None


def _match_1d_k_subscript(
    node: ast.AST, k_var: str, param_names: frozenset[str]
) -> ast.Subscript | None:
    """Match ``param[k_var]`` where ``param`` is a kernel parameter."""
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in param_names
        and isinstance(node.slice, ast.Name)
        and node.slice.id == k_var
    ):
        return node
    return None


def _collect_verified_2d_k_loads(
    typed_stmts: list[ast.stmt],
    m_var: str,
    k_var: str,
    k_extent: int | torch.SymInt,
    env: CompileEnvironment,
    *,
    allow_k_vec_loads: bool = False,
    param_names: frozenset[str] = frozenset(),
) -> dict[str, torch.dtype] | None:
    """Verify every ``[m_var, k_var]`` (and optional 1-D ``param[k_var]``)
    subscript in ``typed_stmts`` spans the full ``k_extent`` dim and return
    ``{tensor_name: dtype}`` for all loaded 2-D ``[m, k]`` tensors, or ``None``
    on any mismatch or when no 2-D ``[m, k]`` load is present."""
    loads_2d: dict[str, torch.dtype] = {}
    for t_stmt in typed_stmts:
        for n in ast.walk(t_stmt):
            if (sub2 := _match_2d_mk_subscript(n, m_var, k_var)) is not None:
                b_ti = cast("ExtendedAST", sub2.value)._type_info
                if not (
                    isinstance(b_ti, TensorType)
                    and len(b_ti.fake_value.shape) == 2
                    and env.known_equal(b_ti.fake_value.shape[1], k_extent)
                ):
                    return None
                key = (
                    sub2.value.id
                    if isinstance(sub2.value, ast.Name)
                    else ast.dump(sub2.value)
                )
                loads_2d[key] = b_ti.fake_value.dtype
            elif (
                allow_k_vec_loads
                and (sub1 := _match_1d_k_subscript(n, k_var, param_names)) is not None
            ):
                v_ti = cast("ExtendedAST", sub1.value)._type_info
                if not (
                    isinstance(v_ti, TensorType)
                    and len(v_ti.fake_value.shape) == 1
                    and env.known_equal(v_ti.fake_value.shape[0], k_extent)
                ):
                    return None
    return loads_2d or None


def _has_side_effect_or_control(
    stmts: list[ast.stmt],
    *,
    allow_single_for: ast.For | None = None,
    host: HostFunction | None = None,
    locals_: set[str] | None = None,
) -> bool:
    for stmt in stmts:
        for n in ast.walk(stmt):
            if isinstance(n, (ast.While, ast.If, ast.Try, ast.With, ast.Return)):
                return True
            if isinstance(n, ast.For) and n is not allow_single_for:
                return True
            if isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Store, ast.Del)):
                return True
            if (
                host is not None
                and locals_ is not None
                and isinstance(n, (ast.Name, ast.Attribute))
                and id(_global_value(n, host, locals_)) in _IMPURE_TARGET_IDS
            ):
                return True
            if isinstance(n, ast.Call):
                name = _call_attr_name(n)
                if (
                    name in _MUTATING_NAMES
                    or name in _MATMUL_NAMES
                    or name == "barrier"
                ):
                    return True
                if host is not None and locals_ is not None:
                    resolved = _global_value(n.func, host, locals_)
                    if id(resolved) in _IMPURE_TARGET_IDS:
                        return True
                    # Reject calls through locally-bound bare variable names
                    # (e.g. ``asm_fn = hl.inline_asm_elementwise``).
                    if (
                        resolved is None
                        and isinstance(n.func, ast.Name)
                        and n.func.id in locals_
                    ):
                        return True
    return False


def _lhs_sfu_cost(nodes: list[ast.stmt], host: HostFunction, locals_: set[str]) -> int:
    """Estimate per-element SFU compute units in a pure LHS AST."""
    units = 0
    for stmt in nodes:
        for n in ast.walk(stmt):
            if not isinstance(n, ast.Call):
                continue
            resolved = _global_value(n.func, host, locals_)
            if (
                resolved is not None
                and id(resolved) in _TRANSCENDENTAL_TORCH_FUNCTION_IDS
            ) or (
                resolved is None
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in _TRANSCENDENTAL_TENSOR_METHODS
            ):
                units += _TRANSCENDENTAL_SFU_UNITS
    return units


def _should_materialize_stage0_lhs(
    lhs_dtype: torch.dtype,
    in_2d_dtypes: tuple[torch.dtype, ...],
    sfu_units: int,
    n_extent: object,
) -> bool:
    """General compute/bandwidth cost model for Stage-0 ``[M, K]`` LHS
    materialization vs inline N-tile recomputation in Stage 1.

    Materializing ``[M, K]`` in Stage 0 writes ``out_bytes`` once per element
    and lets Stage 1 read ``out_bytes`` per N-tile instead of re-reading
    ``sum(in_bytes)`` and recomputing ``sfu_units`` across
    ``n_tiles = ceil(N / 128)`` N-tiles:

    1. **Width narrowing** (``out_bytes < max(in_bytes)``, e.g. ``bf16/fp32 -> fp8``
       or ``fp32 -> bf16/fp16``): strictly shrinks per-N-tile HBM reads and
       avoids narrowing casts inside GEMM K-loops.
    2. **Multi-input bandwidth saving** (``out_bytes < sum(in_bytes)`` and
       ``n_tiles * (sum(in_bytes) - out_bytes) > out_bytes``): amortizes the
       single Stage-0 write by cutting Stage-1 reads across N-tiles (e.g.
       residual + norm reading two ``[M, K]`` inputs into one operand).
    3. **SFU compute amortization** (``n_tiles * sfu_units >= 256 * out_bytes``):
       amortizes expensive transcendental prologues over wide-N grids without
       materializing cheap elementwise norms.
    """
    if lhs_dtype not in _MATERIALIZE_LHS_DTYPES or not in_2d_dtypes:
        return False
    out_bytes = lhs_dtype.itemsize
    max_in_bytes = max(dt.itemsize for dt in in_2d_dtypes)
    if out_bytes > max_in_bytes:
        # Never materialize a widening conversion (would increase HBM traffic).
        return False
    if out_bytes < max_in_bytes:
        return True
    n_tiles = (
        max(1, (n_extent + _COST_MODEL_REF_BN - 1) // _COST_MODEL_REF_BN)
        if isinstance(n_extent, int) and n_extent > 0
        else 1
    )
    total_in_bytes = sum(dt.itemsize for dt in in_2d_dtypes)
    if (
        out_bytes < total_in_bytes
        and n_tiles * (total_in_bytes - out_bytes) > out_bytes
    ):
        return True
    return n_tiles * sfu_units >= _SFU_UNITS_PER_WRITTEN_BYTE * out_bytes


def _is_pure_elementwise_ast(
    typed_nodes: list[ast.stmt] | ast.AST,
    host: HostFunction,
    locals_: set[str],
    m_var: str,
    k_var: str,
    param_names: frozenset[str],
    *,
    allow_k_vec_loads: bool = False,
) -> bool:
    """Verify on the typed AST that every call, attribute read, and subscript
    in ``typed_nodes`` is a pure K-tile-extent-independent elementwise
    operation (tensor methods require a typed :class:`TensorType` receiver)."""
    seq = typed_nodes if isinstance(typed_nodes, list) else [typed_nodes]
    call_funcs: set[int] = set()
    for stmt in seq:
        for n in ast.walk(stmt):
            if not isinstance(n, ast.Call):
                continue
            resolved = _global_value(n.func, host, locals_)
            if resolved is not None:
                if id(resolved) not in _PURE_TORCH_FUNCTION_IDS:
                    return False
                cur: ast.expr = n.func
                while isinstance(cur, ast.Attribute):
                    call_funcs.add(id(cur))
                    cur = cur.value
            elif (
                isinstance(n.func, ast.Attribute)
                and n.func.attr in _PURE_TENSOR_METHODS
                and _global_value(n.func.value, host, locals_) is None
                and isinstance(cast("ExtendedAST", n.func.value)._type_info, TensorType)
            ):
                call_funcs.add(id(n.func))
            else:
                return False

    for stmt in seq:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Attribute):
                if id(n) in call_funcs:
                    continue
                if (
                    isinstance(n.value, ast.Name)
                    and n.value.id in param_names
                    and n.attr == "dtype"
                ):
                    continue
                val = _global_value(n, host, locals_)
                if val is None or not isinstance(
                    val, (torch.dtype, torch.device, int, float, bool)
                ):
                    return False
            elif isinstance(n, ast.Subscript):
                if allow_k_vec_loads and _match_1d_k_subscript(n, k_var, param_names):
                    continue
                if _match_2d_mk_subscript(n, m_var, k_var) is not None and (
                    isinstance(n.value, ast.Name) and n.value.id in param_names
                ):
                    continue
                if not (isinstance(n.slice, ast.Tuple) and len(n.slice.elts) == 2):
                    return False
                e0, e1 = n.slice.elts
                is_full_slice = lambda e: (  # noqa: E731
                    isinstance(e, ast.Slice)
                    and e.lower is None
                    and e.upper is None
                    and e.step is None
                )
                is_none = lambda e: isinstance(e, ast.Constant) and e.value is None  # noqa: E731
                if not (
                    (is_full_slice(e0) and is_none(e1))
                    or (is_none(e0) and is_full_slice(e1))
                ):
                    return False
    return True


def _has_call_in(stmts: list[ast.stmt] | ast.AST, names: frozenset[str]) -> bool:
    seq = stmts if isinstance(stmts, list) else [stmts]
    return any(
        isinstance(n, ast.Call) and _call_attr_name(n) in names
        for stmt in seq
        for n in ast.walk(stmt)
    )


def _reference(target: object, host: HostFunction, local_names: set[str]) -> ast.expr:
    ref = _global_reference(target, host, local_names)
    assert ref is not None
    return cast("ast.expr", expr_from_string(ast.unparse(ref)))


def _is_zeros_or_full_init(
    stmt: ast.stmt, m_var: str, host: HostFunction, locals_: set[str]
) -> tuple[str, str] | None:
    """Match ``acc = hl.zeros([m_var], ...)`` -> ``(acc, "sum")``,
    ``acc = hl.full([m_var], float("-inf"), ...)`` -> ``(acc, "amax_neg_inf")``,
    or ``acc = hl.full([m_var], 0.0, ...)`` -> ``(acc, "amax_zero")``,
    verifying callable identity against ``hl.zeros`` / ``hl.full``."""
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Call)
        and stmt.value.args
    ):
        return None
    acc_name = stmt.targets[0].id
    call = stmt.value
    shape = call.args[0]
    if not (
        isinstance(shape, (ast.List, ast.Tuple))
        and len(shape.elts) == 1
        and isinstance(shape.elts[0], ast.Name)
        and shape.elts[0].id == m_var
    ):
        return None
    resolved = _global_value(call.func, host, locals_)
    if resolved is hl.zeros:
        return acc_name, "sum"
    if resolved is hl.full and len(call.args) >= 2:
        val = call.args[1]
        if (
            isinstance(val, ast.Constant)
            and isinstance(val.value, (int, float))
            and val.value == 0
        ):
            return acc_name, "amax_zero"
        if (
            isinstance(val, ast.Call)
            and _is_unshadowed_float_builtin(val.func, host, locals_)
            and len(val.args) == 1
            and isinstance(val.args[0], ast.Constant)
            and val.args[0].value == "-inf"
        ):
            return acc_name, "amax_neg_inf"
    return None


def _is_dim_minus_one_call(
    call: ast.Call,
    t_call: ast.Call,
    target_fn: object,
    method_name: str,
    host: HostFunction,
    locals_: set[str],
) -> bool:
    """Match ``target_fn(x, dim=-1)`` by callable identity or tensor method
    ``x.<method_name>(dim=-1)`` on a typed :class:`TensorType` receiver (never
    matching a shadowing global or a local module alias)."""
    resolved = _global_value(call.func, host, locals_)
    is_torch_fn = resolved is target_fn
    is_tensor_method = (
        resolved is None
        and isinstance(call.func, ast.Attribute)
        and isinstance(t_call.func, ast.Attribute)
        and call.func.attr == method_name
        and _global_value(call.func.value, host, locals_) is None
        and isinstance(cast("ExtendedAST", t_call.func.value)._type_info, TensorType)
    )
    if not (is_torch_fn or is_tensor_method):
        return False
    dim_node: ast.expr | None = call.args[1] if len(call.args) >= 2 else None
    if dim_node is None:
        dim_node = next((kw.value for kw in call.keywords if kw.arg == "dim"), None)
    if dim_node is None:
        return False
    return (
        isinstance(dim_node, ast.UnaryOp)
        and isinstance(dim_node.op, ast.USub)
        and isinstance(dim_node.operand, ast.Constant)
        and dim_node.operand.value == 1
    ) or (isinstance(dim_node, ast.Constant) and dim_node.value == -1)


def _replace_tile_k_with_slice(
    stmts: list[ast.stmt],
    m_var: str,
    stats_m_var: str,
    k_var: str,
    *,
    allow_k_vec_loads: bool = False,
    param_names: frozenset[str] = frozenset(),
) -> bool:
    """Replace ``[m_var, k_var]`` with ``[stats_m_var, :]`` (and optional
    ``param[k_var]`` with ``param[:]``); reject if ``k_var`` remains anywhere."""
    for stmt in stmts:
        for n in ast.walk(stmt):
            if allow_k_vec_loads and (
                sub1 := _match_1d_k_subscript(n, k_var, param_names)
            ):
                sub1.slice = create(ast.Slice, lower=None, upper=None, step=None)
            elif (sub2 := _match_2d_mk_subscript(n, m_var, k_var)) is not None:
                elts = cast("ast.Tuple", sub2.slice).elts
                cast("ast.Name", elts[0]).id = stats_m_var
                elts[1] = create(ast.Slice, lower=None, upper=None, step=None)
    for stmt in stmts:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name):
                if n.id == k_var:
                    return False
                if n.id == m_var:
                    n.id = stats_m_var
    return True


def _try_collapse_full_row_stats_loop(
    pre_stmts: list[ast.stmt],
    typed_pre_stmts: list[ast.stmt],
    stats_idx: int,
    m_var: str,
    stats_m_var: str,
    orig_stats_k: str,
    host: HostFunction,
    locals_: set[str],
    param_names: frozenset[str],
    env: CompileEnvironment,
) -> list[ast.stmt] | None:
    """Collapse a tiled K-reduction pre-loop into a full-row ``x[tm, :]``
    reduction so Stage 0 runs a single vectorized CTA reduction without
    per-tile barriers."""
    if len(pre_stmts) != len(typed_pre_stmts):
        return None
    inits: dict[str, tuple[str, torch.dtype, ast.stmt]] = {}
    for stmt, t_stmt in zip(
        pre_stmts[:stats_idx], typed_pre_stmts[:stats_idx], strict=True
    ):
        parsed = _is_zeros_or_full_init(stmt, m_var, host, locals_)
        if parsed is None or not isinstance(t_stmt, ast.Assign):
            return None
        t_val = cast("ExtendedAST", t_stmt.value)._type_info
        if not isinstance(t_val, TensorType) or parsed[0] in inits:
            return None
        inits[parsed[0]] = (parsed[1], t_val.fake_value.dtype, stmt)
    if not inits:
        return None

    stats_loop = cast("ast.For", pre_stmts[stats_idx])
    typed_stats_loop = cast("ast.For", typed_pre_stmts[stats_idx])
    if not (
        isinstance(stats_loop.iter, ast.Call)
        and len(stats_loop.iter.args) == 1
        and not stats_loop.iter.keywords
        and len(stats_loop.body) == len(typed_stats_loop.body)
    ):
        return None
    k_iter_ti = cast("ExtendedAST", typed_stats_loop.iter)._type_info
    if not (
        isinstance(k_iter_ti, IterType) and isinstance(k_iter_ti.inner, TileIndexType)
    ):
        return None
    k_extent = env.block_sizes[k_iter_ti.inner.block_id].size
    if (
        not isinstance(k_extent, (int, torch.SymInt))
        or _collect_verified_2d_k_loads(
            typed_stats_loop.body, m_var, orig_stats_k, k_extent, env
        )
        is None
    ):
        return None

    collapsed: list[ast.stmt] = []
    zero_floor_inits: list[ast.stmt] = []
    updated: set[str] = set()
    for stmt, t_stmt in zip(stats_loop.body, typed_stats_loop.body, strict=True):
        if not (
            isinstance(stmt, ast.Assign)
            and isinstance(t_stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            return None
        tgt = stmt.targets[0].id
        if tgt not in inits:
            if any(
                isinstance(n, ast.Name) and n.id in inits for n in ast.walk(stmt)
            ) or not _is_pure_elementwise_ast(
                t_stmt, host, locals_, m_var, orig_stats_k, param_names
            ):
                return None
            collapsed.append(cast("ast.stmt", _clone_untyped(stmt)))
            continue
        if tgt in updated:
            return None
        kind, acc_dtype, init_stmt = inits[tgt]
        val, t_val_expr = stmt.value, t_stmt.value
        red_call: ast.Call | None = None
        t_red_call: ast.Call | None = None
        max_func: ast.expr | None = None
        keep_zero_floor = False
        if (
            kind == "sum"
            and isinstance(val, ast.BinOp)
            and isinstance(val.op, ast.Add)
            and isinstance(t_val_expr, ast.BinOp)
        ):
            for side_name, side_call, t_side_call in (
                (val.left, val.right, t_val_expr.right),
                (val.right, val.left, t_val_expr.left),
            ):
                if (
                    isinstance(side_name, ast.Name)
                    and side_name.id == tgt
                    and isinstance(side_call, ast.Call)
                    and isinstance(t_side_call, ast.Call)
                    and _is_dim_minus_one_call(
                        side_call, t_side_call, torch.sum, "sum", host, locals_
                    )
                ):
                    red_call, t_red_call = side_call, t_side_call
                    break
        elif (
            kind in ("sum", "amax_neg_inf", "amax_zero")
            and isinstance(val, ast.Call)
            and isinstance(t_val_expr, ast.Call)
            and _global_value(val.func, host, locals_) is torch.maximum
            and len(val.args) == 2
            and len(t_val_expr.args) == 2
        ):
            keep_zero_floor = kind in ("sum", "amax_zero")
            for side_name, side_call, t_side_call in (
                (val.args[0], val.args[1], t_val_expr.args[1]),
                (val.args[1], val.args[0], t_val_expr.args[0]),
            ):
                if (
                    isinstance(side_name, ast.Name)
                    and side_name.id == tgt
                    and isinstance(side_call, ast.Call)
                    and isinstance(t_side_call, ast.Call)
                    and _is_dim_minus_one_call(
                        side_call, t_side_call, torch.amax, "amax", host, locals_
                    )
                ):
                    red_call, t_red_call, max_func = side_call, t_side_call, val.func
                    break
        if red_call is None or t_red_call is None or not t_red_call.args:
            return None
        red_ti = cast("ExtendedAST", t_red_call)._type_info
        arg_ti = cast("ExtendedAST", t_red_call.args[0])._type_info
        if not (
            isinstance(red_ti, TensorType)
            and isinstance(arg_ti, TensorType)
            and red_ti.fake_value.dtype == acc_dtype
            and arg_ti.fake_value.dtype == acc_dtype
        ):
            return None
        if any(
            isinstance(n, ast.Name) and n.id in inits for n in ast.walk(red_call)
        ) or not _is_pure_elementwise_ast(
            t_red_call.args[0], host, locals_, m_var, orig_stats_k, param_names
        ):
            return None
        updated.add(tgt)
        if keep_zero_floor:
            assert max_func is not None
            zero_floor_inits.append(cast("ast.stmt", _clone_untyped(init_stmt)))
            collapsed.append(
                statement_from_string(
                    f"{tgt} = {{max_fn}}({tgt}, {{val}})",
                    max_fn=_clone_untyped(max_func),
                    val=_clone_untyped(red_call),
                )
            )
        else:
            collapsed.append(
                statement_from_string(f"{tgt} = {{val}}", val=_clone_untyped(red_call))
            )

    if updated != set(inits):
        return None
    post_loop = [
        cast("ast.stmt", _clone_untyped(s)) for s in pre_stmts[stats_idx + 1 :]
    ]
    full_body = [*zero_floor_inits, *collapsed, *post_loop]
    if not _replace_tile_k_with_slice(full_body, m_var, stats_m_var, orig_stats_k):
        return None
    return full_body


def _try_materialize_stage0_lhs(
    mm_loop: ast.For,
    typed_mm_loop: ast.For,
    m_var: str,
    n_var: str,
    n_extent: object,
    stats_m_var: str,
    quant_buf: str,
    live_stats: tuple[str, ...],
    consumer_prefix: list[ast.stmt],
    consumer_suffix: list[ast.stmt],
    root_local_defs: set[str],
    host: HostFunction,
    locals_: set[str],
    param_names: frozenset[str],
    env: CompileEnvironment,
) -> tuple[torch.dtype, ast.expr, list[ast.stmt], ast.For] | None:
    """Materialize a pure, ``tile_n``-independent ``[m, k]`` LHS operand in
    Stage 0 when :func:`_should_materialize_stage0_lhs` shows Stage-0
    materialization beats inline N-tile recomputation."""
    if not (
        isinstance(mm_loop.iter, ast.Call)
        and len(mm_loop.iter.args) == 1
        and not mm_loop.iter.keywords
        and isinstance(mm_loop.target, ast.Name)
        and len(mm_loop.body) >= 2
        and len(mm_loop.body) == len(typed_mm_loop.body)
    ):
        return None
    mm_k_var = mm_loop.target.id
    k_expr = mm_loop.iter.args[0]
    if any(
        isinstance(n, ast.Name) and n.id in root_local_defs for n in ast.walk(k_expr)
    ):
        return None
    k_iter_ti = cast("ExtendedAST", typed_mm_loop.iter)._type_info
    if not (
        isinstance(k_iter_ti, IterType) and isinstance(k_iter_ti.inner, TileIndexType)
    ):
        return None
    k_extent = env.block_sizes[k_iter_ti.inner.block_id].size
    if not isinstance(k_extent, (int, torch.SymInt)):
        return None

    mm_stmt, t_mm_stmt = mm_loop.body[-1], typed_mm_loop.body[-1]
    if not (
        isinstance(mm_stmt, ast.Assign)
        and isinstance(t_mm_stmt, ast.Assign)
        and len(mm_stmt.targets) == 1
        and isinstance(mm_stmt.targets[0], ast.Name)
        and isinstance(mm_stmt.value, ast.Call)
        and isinstance(t_mm_stmt.value, ast.Call)
    ):
        return None
    mm_fn = _call_attr_name(mm_stmt.value)
    if mm_fn == "dot" and len(mm_stmt.value.args) >= 2:
        lhs_arg_idx = 0
    elif mm_fn == "addmm" and len(mm_stmt.value.args) >= 3:
        lhs_arg_idx = 1
    else:
        return None
    lhs_arg = mm_stmt.value.args[lhs_arg_idx]
    t_lhs_arg = t_mm_stmt.value.args[lhs_arg_idx]
    if not isinstance(lhs_arg, ast.Name):
        return None
    lhs_name = lhs_arg.id
    lhs_ti = cast("ExtendedAST", t_lhs_arg)._type_info
    if not (isinstance(lhs_ti, TensorType) and len(lhs_ti.fake_value.shape) == 2):
        return None
    lhs_dtype = lhs_ti.fake_value.dtype

    lhs_stmts = mm_loop.body[:-1]
    t_lhs_stmts = typed_mm_loop.body[:-1]
    if (
        _contains_name(lhs_stmts, n_var)
        or _has_side_effect_or_control(lhs_stmts, host=host, locals_=locals_)
        or not _is_pure_elementwise_ast(
            t_lhs_stmts,
            host,
            locals_,
            m_var,
            mm_k_var,
            param_names,
            allow_k_vec_loads=True,
        )
    ):
        return None
    consumer_prefix_defs = {
        n.id
        for s in consumer_prefix
        for n in ast.walk(s)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    consumer_prefix_defs.add(mm_stmt.targets[0].id)
    if any(_contains_name(lhs_stmts, cname) for cname in consumer_prefix_defs):
        return None

    live_stats_set = set(live_stats)
    defined_lhs: set[str] = set()
    for stmt in lhs_stmts:
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id not in live_stats_set
        ):
            return None
        defined_lhs.add(stmt.targets[0].id)
    if lhs_name not in defined_lhs:
        return None

    loads_2d = _collect_verified_2d_k_loads(
        t_lhs_stmts,
        m_var,
        mm_k_var,
        k_extent,
        env,
        allow_k_vec_loads=True,
        param_names=param_names,
    )
    if loads_2d is None:
        return None
    sfu_units = _lhs_sfu_cost(lhs_stmts, host, locals_)
    if not _should_materialize_stage0_lhs(
        lhs_dtype, tuple(loads_2d.values()), sfu_units, n_extent
    ):
        return None

    other_args = [a for i, a in enumerate(mm_stmt.value.args) if i != lhs_arg_idx] + [
        kw.value for kw in mm_stmt.value.keywords
    ]
    for dname in defined_lhs:
        if any(_contains_name(a, dname) for a in other_args) or _contains_name(
            consumer_suffix, dname
        ):
            return None

    stage0_stmts = [cast("ast.stmt", _clone_untyped(s)) for s in lhs_stmts]
    if not _replace_tile_k_with_slice(
        stage0_stmts,
        m_var,
        stats_m_var,
        mm_k_var,
        allow_k_vec_loads=True,
        param_names=param_names,
    ):
        return None
    stage0_stmts.append(
        statement_from_string(f"{quant_buf}[{stats_m_var}, :] = {lhs_name}")
    )

    new_mm_loop = cast("ast.For", _clone_untyped(mm_loop))
    new_mm_stmt = cast("ast.Assign", new_mm_loop.body[-1])
    new_mm_call = cast("ast.Call", new_mm_stmt.value)
    new_mm_call.args[lhs_arg_idx] = cast(
        "ast.expr", expr_from_string(f"{quant_buf}[{m_var}, {mm_k_var}]")
    )
    new_mm_loop.body = [new_mm_stmt]
    return lhs_dtype, k_expr, stage0_stmts, new_mm_loop


def _find_structural_candidate(
    body: list[ast.stmt],
) -> tuple[int, ast.For, str, str, ast.expr, int, int, tuple[str, ...]] | None:
    """Pure AST pre-check (returns ``None`` fast for non-two-pass kernels)."""
    roots = [(i, s) for i, s in enumerate(body) if isinstance(s, ast.For)]
    if len(roots) != 1:
        return None
    root_idx, root = roots[0]
    if root.orelse or any(
        isinstance(n, (ast.While, ast.If)) for s in body for n in ast.walk(s)
    ):
        return None
    if not (
        isinstance(root.target, ast.Tuple)
        and len(root.target.elts) == 2
        and all(isinstance(e, ast.Name) for e in root.target.elts)
        and isinstance(root.iter, ast.Call)
        and _call_attr_name(root.iter) == "tile"
        and len(root.iter.args) == 1
        and isinstance(root.iter.args[0], (ast.List, ast.Tuple))
        and len(root.iter.args[0].elts) == 2
        and not root.iter.keywords
    ):
        return None
    m_var = cast("ast.Name", root.target.elts[0]).id
    n_var = cast("ast.Name", root.target.elts[1]).id
    m_expr = root.iter.args[0].elts[0]

    child_fors = [(i, s) for i, s in enumerate(root.body) if isinstance(s, ast.For)]
    if len(child_fors) != 2:
        return None
    stats_idx, stats_loop = child_fors[0]
    mm_idx, mm_loop = child_fors[1]
    if (
        stats_loop.orelse
        or mm_loop.orelse
        or not (
            isinstance(stats_loop.iter, ast.Call)
            and _call_attr_name(stats_loop.iter) == "tile"
            and isinstance(stats_loop.target, ast.Name)
            and isinstance(mm_loop.iter, ast.Call)
            and _call_attr_name(mm_loop.iter) == "tile"
        )
        or not _has_call_in(stats_loop, _REDUCTION_NAMES)
        or not _has_call_in(mm_loop, _MATMUL_NAMES)
    ):
        return None

    acc_start = stats_idx + 1
    while acc_start < mm_idx:
        stmt = root.body[acc_start]
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and not _contains_name(stmt, n_var)
            and not _has_side_effect_or_control([stmt])
        ):
            acc_start += 1
        else:
            break

    pre_stmts = root.body[:acc_start]
    post_stmts = root.body[acc_start:]
    if _contains_name(pre_stmts, n_var) or _has_side_effect_or_control(
        root.body[:mm_idx], allow_single_for=stats_loop
    ):
        return None
    pre_read_names = {
        n.id
        for stmt in pre_stmts
        for n in ast.walk(stmt)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    for stmt in post_stmts:
        for n in ast.walk(stmt):
            if (
                isinstance(n, ast.Subscript)
                and isinstance(n.ctx, (ast.Store, ast.Del))
                and isinstance(n.value, ast.Name)
                and n.value.id in pre_read_names
            ):
                return None
            if isinstance(n, ast.Call) and _call_attr_name(n) in _MUTATING_NAMES:
                target_arg = (
                    n.args[0]
                    if n.args
                    else next(
                        (
                            kw.value
                            for kw in n.keywords
                            if kw.arg in ("tensor", "target")
                        ),
                        None,
                    )
                )
                if isinstance(target_arg, ast.Name) and target_arg.id in pre_read_names:
                    return None

    stats_k_var = stats_loop.target.id
    assigned_pre: list[str] = []
    assigned_pre_set: set[str] = set()
    assigned_in_stats_loop: set[str] = set()
    for stmt in pre_stmts:
        in_loop = stmt is stats_loop
        for n in ast.walk(stmt):
            if (
                isinstance(n, ast.Name)
                and isinstance(n.ctx, ast.Store)
                and n.id != stats_k_var
            ):
                if n.id not in assigned_pre_set:
                    assigned_pre_set.add(n.id)
                    assigned_pre.append(n.id)
                if in_loop:
                    assigned_in_stats_loop.add(n.id)

    upward_reads: set[str] = set()
    killed_post: set[str] = set()

    def _collect_upward(stmts: list[ast.stmt], killed: set[str]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                for n in ast.walk(stmt.value):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id not in killed:
                            upward_reads.add(n.id)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        killed.add(tgt.id)
                    else:
                        for n in ast.walk(tgt):
                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                                if n.id not in killed:
                                    upward_reads.add(n.id)
            elif isinstance(stmt, ast.For):
                for n in ast.walk(stmt.iter):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id not in killed:
                            upward_reads.add(n.id)
                loop_killed = set(killed)
                if isinstance(stmt.target, ast.Name):
                    loop_killed.add(stmt.target.id)
                _collect_upward(stmt.body, loop_killed)
            else:
                for n in ast.walk(stmt):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id not in killed:
                            upward_reads.add(n.id)

    _collect_upward(post_stmts, killed_post)
    live_stats = tuple(v for v in assigned_pre if v in upward_reads)
    if not (1 <= len(live_stats) <= _MAX_LIVE_STATS) or any(
        v in killed_post for v in live_stats
    ):
        return None
    mm_loop_reads = {
        n.id
        for n in ast.walk(mm_loop)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    if not any(v in mm_loop_reads for v in live_stats) or not assigned_in_stats_loop:
        return None
    tainted = set(assigned_in_stats_loop)
    for stmt in root.body[stats_idx + 1 : acc_start]:
        assert isinstance(stmt, ast.Assign)
        if any(
            isinstance(n, ast.Name) and n.id in tainted for n in ast.walk(stmt.value)
        ):
            tainted.add(cast("ast.Name", stmt.targets[0]).id)
    if not any(v in tainted for v in live_stats):
        return None
    return (
        root_idx,
        root,
        m_var,
        n_var,
        m_expr,
        stats_idx,
        acc_start,
        live_stats,
    )


def plan_row_stats_fission(
    kernel: Kernel[Any],
    args: tuple[object, ...],
    owning_env: CompileEnvironment,
) -> MaterializedFissionPlan | None:
    """Hoist a ``tile_n``-invariant row-statistics loop before a 2-D matmul loop
    into a separate 1-D launch via :class:`MaterializedFissionPlan`."""
    if (
        not (
            owning_env.settings.cute_region_fission
            or owning_env.settings.cute_materialize_transformed_operands
        )
        or owning_env.backend_name != "cute"
        or owning_env._is_distributed
        or any(type(value) not in (torch.Tensor, torch.nn.Parameter) for value in args)
        or any(
            parameter.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
            for parameter in kernel.signature.parameters.values()
        )
    ):
        return None
    cap = _compat.target_device_capability(owning_env.device)
    if cap is None or cap[0] != 10:
        return None
    param_names = list(kernel.signature.parameters)
    if not param_names:
        return None

    try:
        mod = ast.parse(textwrap.dedent(inspect.getsource(kernel.fn)))
    except (OSError, SyntaxError):
        return None
    if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef):
        return None
    if _find_structural_candidate(mod.body[0].body) is None:
        return None

    env = create_fission_analysis_env(owning_env)
    with env:
        fake_args = [
            env.to_fake(value, ArgumentOrigin(name))
            for name, value in zip(param_names, args, strict=True)
        ]
        compiler = KernelCompiler(env)
        try:
            host = compiler.parse(kernel.fn, fake_args, {})
            with host, compiler._compilation_context():
                locals_ = _bound_names(host)
                if (
                    not _pure_host_prelude(
                        host, locals_, allow_block_size_registration=True
                    )
                    or host.args.posonlyargs
                    or host.args.kwonlyargs
                    or host.args.vararg is not None
                    or host.args.kwarg is not None
                    or host.constexpr_args
                ):
                    return None
                original_body = [cast("ast.stmt", _clone_untyped(s)) for s in host.body]
                cand = _find_structural_candidate(host.body)
                if cand is None:
                    return None
                (
                    root_idx,
                    root,
                    m_var,
                    n_var,
                    m_expr,
                    stats_idx,
                    acc_start,
                    live_stats,
                ) = cand
                mm_idx_orig = next(
                    i
                    for i, s in enumerate(root.body)
                    if isinstance(s, ast.For) and i > stats_idx
                )
                if (
                    _has_side_effect_or_control(
                        root.body[:mm_idx_orig],
                        allow_single_for=cast("ast.For", root.body[stats_idx]),
                        host=host,
                        locals_=locals_,
                    )
                    or _has_disallowed_global_call(root.body[:acc_start], host, locals_)
                    or _global_value(cast("ast.Call", root.iter).func, host, locals_)
                    is not hl.tile
                    or _global_reference(torch.empty, host, locals_) is None
                    or _global_reference(hl.tile, host, locals_) is None
                ):
                    return None
                compiler.unroll(host)
                compiler.customize_ast(host)
                compiler.propagate_types(host)
                # Verify pre-loop call purity on the typed AST so method calls
                # require a proven TensorType receiver (rejecting local module
                # aliases like ``ops = custom_module; ops.sum(...)``).
                if not _is_pure_stats_preloop_ast(root.body[:acc_start], host, locals_):
                    return None

                iter_ti = cast("ExtendedAST", root.iter)._type_info
                if not (
                    isinstance(iter_ti, IterType)
                    and isinstance(iter_ti.inner, SequenceType)
                    and len(iter_ti.inner.element_types) == 2
                ):
                    return None
                m_ti, n_ti = iter_ti.inner.element_types
                if not (
                    isinstance(m_ti, TileIndexType) and isinstance(n_ti, TileIndexType)
                ):
                    return None
                n_size = env.block_sizes[n_ti.block_id].size
                if isinstance(n_size, int) and n_size < _MIN_FISSION_N:
                    return None
                m_sym = env.block_sizes[m_ti.block_id].var

                stat_dtypes: dict[str, torch.dtype] = {}
                for stmt in root.body[:acc_start]:
                    if (
                        isinstance(stmt, ast.Assign)
                        and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and stmt.targets[0].id in live_stats
                    ):
                        ti = cast("ExtendedAST", stmt.value)._type_info
                        if not (
                            isinstance(ti, TensorType)
                            and len(ti.fake_value.shape) == 1
                            and env.known_equal(ti.fake_value.shape[0], m_sym)
                            and ti.fake_value.dtype in _ALLOWED_STAT_DTYPES
                        ):
                            return None
                        stat_dtypes[stmt.targets[0].id] = ti.fake_value.dtype
                if len(stat_dtypes) != len(live_stats):
                    return None

                captures = collect_fresh_host_captures(host, root_idx)
                if captures is None:
                    return None

                used = _bound_names(host) | set(host.fn.__globals__)
                dev_arg = param_names[0]
                stats_m_var = fresh_local_name(used, f"_helion_row_stats_{m_var}")
                orig_root = cast("ast.For", original_body[root_idx])
                orig_stats_loop = cast("ast.For", orig_root.body[stats_idx])
                assert isinstance(orig_stats_loop.target, ast.Name)
                orig_stats_k = orig_stats_loop.target.id
                stats_k_var = fresh_local_name(
                    used, f"_helion_row_stats_{orig_stats_k}"
                )

                buf_names: list[str] = []
                alloc_stmts: list[ast.stmt] = []
                store_stmts: list[ast.stmt] = []
                load_stmts: list[ast.stmt] = []
                assert isinstance(root, ExtendedAST)
                with root:
                    empty_ref = _reference(torch.empty, host, locals_)
                    tile_ref = _reference(hl.tile, host, locals_)
                    for i, stat_var in enumerate(live_stats):
                        dt = stat_dtypes[stat_var]
                        if _global_reference(dt, host, locals_) is None:
                            return None
                        buf = fresh_local_name(used, f"_helion_row_stat_{i}")
                        buf_names.append(buf)
                        alloc_stmts.append(
                            statement_from_string(
                                f"{buf} = {{empty}}([{{m}}], dtype={{dt}}, device={dev_arg}.device)",
                                empty=empty_ref,
                                m=_clone_untyped(m_expr),
                                dt=_reference(dt, host, locals_),
                            )
                        )
                        store_stmts.append(
                            statement_from_string(f"{buf}[{stats_m_var}] = {stat_var}")
                        )
                        load_stmts.append(
                            statement_from_string(f"{stat_var} = {buf}[{m_var}]")
                        )

                    producer = statement_from_string(
                        f"for {stats_m_var} in {{tile}}({{m}}):\n    pass",
                        tile=tile_ref,
                        m=_clone_untyped(m_expr),
                    )
                    assert isinstance(producer, ast.For)
                    param_name_set = frozenset(param_names)
                    collapsed_body = _try_collapse_full_row_stats_loop(
                        orig_root.body[:acc_start],
                        root.body[:acc_start],
                        stats_idx,
                        m_var,
                        stats_m_var,
                        orig_stats_k,
                        host,
                        locals_,
                        param_name_set,
                        env,
                    )
                    if collapsed_body is not None:
                        prod_body = [
                            cast("ast.stmt", _clone_untyped(s)) for s in collapsed_body
                        ]
                    else:
                        prod_body = [
                            cast("ast.stmt", _clone_untyped(s))
                            for s in orig_root.body[:acc_start]
                        ]
                        renames = {m_var: stats_m_var, orig_stats_k: stats_k_var}
                        for s in prod_body:
                            for n in ast.walk(s):
                                if isinstance(n, ast.Name) and n.id in renames:
                                    n.id = renames[n.id]
                    producer.body = [*prod_body, *store_stmts]

                    consumer = cast("ast.For", _clone_untyped(orig_root))
                    consumer_post = [
                        cast("ast.stmt", _clone_untyped(s))
                        for s in orig_root.body[acc_start:]
                    ]
                    mm_rel_idx = next(
                        (
                            i
                            for i, s in enumerate(consumer_post)
                            if isinstance(s, ast.For)
                        ),
                        -1,
                    )
                    materialized_lhs = False
                    if (
                        owning_env.settings.cute_materialize_transformed_operands
                        and collapsed_body is not None
                        and mm_rel_idx >= 0
                    ):
                        root_local_defs = {
                            n.id
                            for n in ast.walk(orig_root)
                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                        }
                        quant_buf = fresh_local_name(used, "_helion_row_quant_0")
                        quant = _try_materialize_stage0_lhs(
                            cast("ast.For", consumer_post[mm_rel_idx]),
                            cast("ast.For", root.body[acc_start + mm_rel_idx]),
                            m_var,
                            n_var,
                            n_size,
                            stats_m_var,
                            quant_buf,
                            live_stats,
                            consumer_post[:mm_rel_idx],
                            consumer_post[mm_rel_idx + 1 :],
                            root_local_defs,
                            host,
                            locals_,
                            param_name_set,
                            env,
                        )
                        if (
                            quant is not None
                            and _global_reference(quant[0], host, locals_) is not None
                        ):
                            materialized_lhs = True
                            q_dtype, q_k_expr, q_s0_stmts, q_new_mm = quant
                            consumer_post[mm_rel_idx] = q_new_mm
                            live_in_consumer = {
                                n.id
                                for s in consumer_post
                                for n in ast.walk(s)
                                if isinstance(n, ast.Name)
                                and isinstance(n.ctx, ast.Load)
                            }
                            keep_idx = [
                                i
                                for i, sv in enumerate(live_stats)
                                if sv in live_in_consumer
                            ]
                            buf_names = [buf_names[i] for i in keep_idx]
                            alloc_stmts = [alloc_stmts[i] for i in keep_idx]
                            store_stmts = [store_stmts[i] for i in keep_idx]
                            load_stmts = [load_stmts[i] for i in keep_idx]
                            buf_names.append(quant_buf)
                            alloc_stmts.append(
                                statement_from_string(
                                    f"{quant_buf} = {{empty}}([{{m}}, {{k}}], dtype={{dt}}, device={dev_arg}.device)",
                                    empty=empty_ref,
                                    m=_clone_untyped(m_expr),
                                    k=_clone_untyped(q_k_expr),
                                    dt=_reference(q_dtype, host, locals_),
                                )
                            )
                            producer.body = [*prod_body, *store_stmts, *q_s0_stmts]
                            # Surviving stats after LHS materialization are read
                            # only in the post-matmul epilogue; placing their
                            # loads after ``mm_loop`` keeps them inside the
                            # epilogue scope (after ``codegen_cute_mma`` registers
                            # collective-handled loads) and off K-loop live state.
                            if load_stmts and not any(
                                _contains_name(
                                    consumer_post[: mm_rel_idx + 1], live_stats[i]
                                )
                                for i in keep_idx
                            ):
                                consumer_post = [
                                    *consumer_post[: mm_rel_idx + 1],
                                    *load_stmts,
                                    *consumer_post[mm_rel_idx + 1 :],
                                ]
                                load_stmts = []
                    # A stats-only fission (no [m, k] operand materialized) is
                    # gated strictly on ``cute_region_fission`` so enabling
                    # ``cute_materialize_transformed_operands`` alone never
                    # splits a kernel without materializing an operand.
                    if (
                        not materialized_lhs
                        and not owning_env.settings.cute_region_fission
                    ):
                        return None
                    consumer.body = [*load_stmts, *consumer_post]

                    replacement_body = (
                        *original_body[:root_idx],
                        *alloc_stmts,
                        producer,
                        consumer,
                        *original_body[root_idx + 1 :],
                    )

                return MaterializedFissionPlan(
                    root_index=root_idx + len(alloc_stmts),
                    source_root_key=ast.dump(original_body[root_idx]),
                    materialized_names=(*captures, *buf_names),
                    region_count=2,
                    source_root_index=root_idx,
                    replacement_body=tuple(
                        cast("ast.stmt", _clone_untyped(s)) for s in replacement_body
                    ),
                    pointwise_region_indices=(),
                    row_stats_region_indices=(0,),
                )
        except exc.Base as err:
            log.debug("CuTe row-stats fission skipped: %s", err)
            return None
