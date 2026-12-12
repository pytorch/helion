"""General ``PointwiseLowering`` epilogue composer for native block-scaled MMA.

Lowers single- and dual-accumulator block-scaled epilogues either directly from
Inductor's ``PointwiseLowering`` inner functions into typed packed ``f32x2`` IR
(``_PackedF32x2OpsHandler`` — zero regexes, zero AST re-parsing) or via
:func:`helion._compiler.cute.tcgen05.pointwise_epilogue.lower_pointwise_to_tensorssa`
for general ``cute.TensorSSA`` ops (e.g. ``cute.where``, integer/bool ops).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import sympy
import torch
from torch._inductor.ops_handler import DefaultHandler
from torch._inductor.virtualized import OpsValue
from torch._inductor.virtualized import V

from ... import exc
from ...language import _tracing_ops
from ..compile_environment import CompileEnvironment
from ..inductor_lowering import PointwiseLowering
from .dtypes import round_scalar
from .tcgen05.pointwise_epilogue import FakeGraphLowering
from .tcgen05.pointwise_epilogue import PointwiseInputSpec
from .tcgen05.pointwise_epilogue import lower_pointwise_to_tensorssa
from .tcgen05.pointwise_epilogue import rounds_its_quotient

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.fx import Node

_ALLOWED_OUTPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_EPILOGUE_NODES = 512
_OUT_DTYPE_CUTLASS: dict[torch.dtype, str] = {
    torch.bfloat16: "cutlass.BFloat16",
    torch.float16: "cutlass.Float16",
    torch.float32: "cutlass.Float32",
}
_OUT_DTYPE_NAME: dict[torch.dtype, str] = {
    torch.bfloat16: "BFloat16",
    torch.float16: "Float16",
    torch.float32: "Float32",
}
_UNARY_MATH_OPS = frozenset({"exp2", "tanh", "sqrt", "rsqrt", "log", "log2", "erf"})
_LOG2_E_NEG = -1.4426950408889634

# Serialized typed packed-f32x2 IR: (out_dtype_name, ops, final_var).
PackedIrPlan = tuple[str, tuple[tuple[str, ...], ...], str]
EpilogueProgramPlan = tuple[tuple[tuple[str, str], ...], str, int, PackedIrPlan | None]


class _UnsupportedPackedOp(Exception):
    """Internal signal to fall back to the general ``cute.TensorSSA`` path."""


@dataclass(frozen=True)
class PointwiseBlockScaledEpilogue:
    """Lowered ``cute.TensorSSA`` + optional typed packed ``f32x2`` epilogue."""

    stmts: tuple[tuple[str, str], ...]
    result_expr: str
    num_inputs: int
    epilogue_nodes: frozenset[Node]
    packed_ir: PackedIrPlan | None = None

    def to_plan_tuple(self) -> EpilogueProgramPlan:
        """Serialize as pure Python primitives for ``wrapper_plan``."""
        return (self.stmts, self.result_expr, self.num_inputs, self.packed_ir)


def _unwrap_new_var(node: Node) -> tuple[Node, list[Node]]:
    seen: list[Node] = []
    cur = node
    while (
        cur.target is _tracing_ops._new_var
        and len(cur.args) == 1
        and not cur.kwargs
        and isinstance(cur.args[0], torch.fx.Node)
    ):
        seen.append(cur)
        cur = cur.args[0]
    return cur, seen


def _fold_scalar_const(node: Node) -> int | float | bool | None:
    """Fold a compile-time scalar constant FX node, rounding to its tensor dtype."""
    val = node.meta.get("val")
    if node.target is torch.ops.aten.full.default and len(node.args) >= 2:
        shape_arg, fill_arg = node.args[0], node.args[1]
        if (
            isinstance(shape_arg, (list, tuple))
            and len(shape_arg) == 0
            and isinstance(fill_arg, (int, float, bool))
        ):
            if isinstance(val, torch.Tensor) and val.dtype.is_floating_point:
                fill_f = (
                    float(int(fill_arg))
                    if isinstance(fill_arg, bool)
                    else float(fill_arg)
                )
                rounded = round_scalar(fill_f, val.dtype)
                return rounded if math.isfinite(rounded) else None
            if isinstance(fill_arg, float) and not math.isfinite(fill_arg):
                return None
            return fill_arg
    if isinstance(val, (bool, int)):
        return val
    return val if isinstance(val, float) and math.isfinite(val) else None


def _tensor_dtype(node: Node) -> torch.dtype | None:
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return val.dtype
    if isinstance(val, bool):
        return torch.bool
    if isinstance(val, int):
        return torch.int32
    return torch.float32 if isinstance(val, float) else None


def _rename_program(
    prefix: str,
    stmts: Sequence[tuple[str, str]],
    result_expr: str,
    arg_exprs: Sequence[str],
) -> tuple[list[tuple[str, str]], str]:
    mapping = {name: f"{prefix}_{name}" for name, _ in stmts}
    for idx, expr in enumerate(arg_exprs):
        mapping[f"arg{idx}"] = expr
    return [
        (f"{prefix}_{n}", r.format_map(mapping)) for n, r in stmts
    ], result_expr.format_map(mapping)


# ---------------------------------------------------------------------------
# Direct Inductor-ops -> typed packed f32x2 IR lowering (zero regex / AST)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PVal:
    var: str
    dtype: torch.dtype
    const: float | None = None
    tag: str = ""
    src: tuple[str, ...] = ()

    @property
    def is_const(self) -> bool:
        return self.const is not None

    def ref(self) -> str:
        return f"#{self.const!r}" if self.const is not None else self.var


class _PackedF32x2OpsHandler(DefaultHandler):
    """Evaluate Inductor ``PointwiseLowering`` inner functions directly into
    typed packed ``f32x2`` op tuples."""

    def __init__(self, *, fast_math: bool) -> None:
        self.fast_math = fast_math
        self.ops: list[tuple[str, ...]] = []
        self.input_map: dict[str, _PVal] = {}
        self._lowering: PointwiseLowering | None = None
        self._node: Node | None = None
        self._indices: list[sympy.Symbol] = []
        self._counter = 0

    def _emit(
        self,
        opcode: str,
        *args: str,
        dtype: torch.dtype = torch.float32,
        tag: str = "",
        src: tuple[str, ...] = (),
    ) -> _PVal:
        var = f"t{self._counter}"
        self._counter += 1
        self.ops.append((opcode, var, *args))
        return _PVal(var, dtype, tag=tag, src=src)

    def _unwrap(self, x: object) -> _PVal:
        if isinstance(x, OpsValue):
            x = x.value
        if isinstance(x, _PVal):
            return x
        if (
            isinstance(x, (int, float))
            and not isinstance(x, bool)
            and math.isfinite(float(x))
        ):
            return _PVal("", torch.float32, const=float(x))
        raise _UnsupportedPackedOp(f"unsupported operand {x!r}")

    def _f32(self, x: object) -> _PVal:
        v = self._unwrap(x)
        if v.dtype != torch.float32:
            raise _UnsupportedPackedOp(f"non-f32 packed operand {v.dtype}")
        return v

    def _default(
        self, name: str, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> _PVal:
        if name in _UNARY_MATH_OPS and len(args) == 1 and not kwargs:
            v = self._f32(args[0])
            return self._emit("math", name, v.ref(), "1" if self.fast_math else "0")
        raise _UnsupportedPackedOp(f"unsupported op {name}")

    def load(self, name: str, index: sympy.Expr) -> _PVal:  # type: ignore[override]
        assert self._lowering is not None and self._node is not None
        self._lowering._check_position_preserving_load(
            self._node, self._indices, name, index
        )
        if name not in self.input_map:
            raise _UnsupportedPackedOp(f"unknown load {name}")
        return self.input_map[name]

    def constant(self, value: object, dtype: torch.dtype) -> _PVal:
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and dtype in _ALLOWED_OUTPUT_DTYPES
        ):
            rounded = round_scalar(float(value), dtype)
            if math.isfinite(rounded):
                return _PVal("", dtype, const=rounded)
        raise _UnsupportedPackedOp(f"unsupported constant {value!r} ({dtype})")

    def neg(self, x: object) -> _PVal:  # type: ignore[override]
        v = self._f32(x)
        if v.const is not None:
            return _PVal("", torch.float32, const=-v.const)
        return self._emit("neg", v.ref(), tag="neg", src=(v.var,))

    def _fast_silu(self, x_var: str) -> _PVal:
        xh = self._emit("mul", x_var, "#0.5")
        th = self._emit("math", "tanh", xh.var, "1")
        return self._emit("fma", xh.var, th.var, xh.var)

    def add(self, a: object, b: object) -> _PVal:  # type: ignore[override]
        va, vb = self._f32(a), self._f32(b)
        if va.const is not None and vb.const is not None:
            return _PVal("", torch.float32, const=va.const + vb.const)
        if va.tag == "exp_neg" and vb.const == 1.0:
            return self._emit("add", va.ref(), vb.ref(), tag="add1_exp_neg", src=va.src)
        if vb.tag == "exp_neg" and va.const == 1.0:
            return self._emit("add", va.ref(), vb.ref(), tag="add1_exp_neg", src=vb.src)
        if va.tag == "mul" and len(va.src) == 2:
            return self._emit("fma", va.src[0], va.src[1], vb.ref())
        if vb.tag == "mul" and len(vb.src) == 2:
            return self._emit("fma", vb.src[0], vb.src[1], va.ref())
        return self._emit("add", va.ref(), vb.ref())

    def sub(self, a: object, b: object) -> _PVal:  # type: ignore[override]
        va, vb = self._f32(a), self._f32(b)
        if va.const is not None and vb.const is not None:
            return _PVal("", torch.float32, const=va.const - vb.const)
        return self._emit("sub", va.ref(), vb.ref())

    def mul(self, a: object, b: object) -> _PVal:  # type: ignore[override]
        va, vb = self._f32(a), self._f32(b)
        if va.const is not None and vb.const is not None:
            return _PVal("", torch.float32, const=va.const * vb.const)
        if self.fast_math:
            for lhs, rhs in ((va, vb), (vb, va)):
                if (
                    not lhs.is_const
                    and rhs.tag in ("sigmoid", "rcp_add1_exp_neg")
                    and rhs.src == (lhs.var,)
                ):
                    return self._fast_silu(lhs.var)
        return self._emit(
            "mul", va.ref(), vb.ref(), tag="mul", src=(va.ref(), vb.ref())
        )

    def truediv(self, a: object, b: object) -> _PVal:  # type: ignore[override]
        va, vb = self._f32(a), self._f32(b)
        if self.fast_math:
            if not va.is_const and vb.tag == "add1_exp_neg" and vb.src == (va.var,):
                return self._fast_silu(va.var)
            rcp = self._emit("math", "rcp_approx", vb.ref(), "1")
            return self._emit(
                "mul", va.ref(), rcp.var, tag="mul", src=(va.ref(), rcp.var)
            )
        return self._emit("div", va.ref(), vb.ref())

    def reciprocal(self, x: object) -> _PVal:  # type: ignore[override]
        v = self._f32(x)
        if self.fast_math:
            tag = "rcp_add1_exp_neg" if v.tag == "add1_exp_neg" else ""
            return self._emit("math", "rcp_approx", v.ref(), "1", tag=tag, src=v.src)
        return self._emit("div", "#1.0", v.ref())

    def sigmoid(self, x: object) -> _PVal:  # type: ignore[override]
        v = self._f32(x)
        if self.fast_math:
            xh = self._emit("mul", v.ref(), "#0.5")
            th = self._emit("math", "tanh", xh.var, "1")
            return self._emit(
                "fma", th.var, "#0.5", "#0.5", tag="sigmoid", src=(v.var,)
            )
        scaled = self._emit("mul", v.ref(), f"#{_LOG2_E_NEG!r}")
        e2 = self._emit("math", "exp2", scaled.var, "1")
        d = self._emit("fma", e2.var, "#0.25", "#0.25")
        r = self._emit("math", "rcp_approx", d.var, "1")
        return self._emit("mul", r.var, "#0.25")

    def exp(self, x: object) -> _PVal:  # type: ignore[override]
        v = self._f32(x)
        return self._emit(
            "math",
            "exp",
            v.ref(),
            "1" if self.fast_math else "0",
            tag="exp_neg" if v.tag == "neg" else "",
            src=v.src,
        )

    def to_dtype(
        self,
        x: object,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> _PVal:
        v = self._unwrap(x)
        if v.const is not None:
            if dtype in _ALLOWED_OUTPUT_DTYPES:
                rounded = round_scalar(v.const, dtype)
                if math.isfinite(rounded):
                    return _PVal("", dtype, const=rounded)
            raise _UnsupportedPackedOp(f"const cast to {dtype}")
        if v.dtype == dtype:
            return v
        if v.dtype == torch.float32 and dtype == torch.bfloat16:
            return _PVal(v.var, torch.bfloat16, tag="narrow_bf16", src=(v.var,))
        if v.dtype == torch.float32 and dtype == torch.float16:
            return _PVal(v.var, torch.float16, tag="narrow_f16", src=(v.var,))
        if (
            v.dtype == torch.bfloat16
            and v.tag == "narrow_bf16"
            and dtype == torch.float32
        ):
            return self._emit("bf16_rt", v.var)
        raise _UnsupportedPackedOp(f"unsupported cast {v.dtype} -> {dtype}")


def _prune_dead_ops(
    ops: Sequence[tuple[str, ...]], final_var: str
) -> tuple[tuple[str, ...], ...]:
    live: set[str] = {final_var}
    kept: list[tuple[str, ...]] = []
    for op in reversed(ops):
        if op[1] not in live:
            continue
        kept.append(op)
        for tok in op[3 if op[0] == "math" else 2 :]:
            if not tok.startswith("#") and tok not in ("0", "1"):
                live.add(tok)
    kept.reverse()
    return tuple(kept)


def _try_lower_packed_ir(
    post_order: Sequence[Node],
    root_val: Node,
    acc_index: dict[Node, int],
    out_dtype: torch.dtype,
    *,
    fast_math: bool,
) -> PackedIrPlan | None:
    handler = _PackedF32x2OpsHandler(fast_math=fast_math)
    lowered: dict[Node, _PVal] = {}
    try:
        for node in post_order:
            u, _ = _unwrap_new_var(node)
            if u in lowered:
                lowered[node] = lowered[u]
                continue
            low = u.meta.get("lowering")
            if not isinstance(low, PointwiseLowering) or rounds_its_quotient(u):
                return None
            indices = [
                sympy.Symbol(f"i{n}") for n in range(len(low.buffer.data.ranges))
            ]
            imap: dict[str, _PVal] = {}
            for nm, inp_node in zip(low.input_names, low.input_nodes(u), strict=True):
                iu, _ = _unwrap_new_var(inp_node)
                folded = _fold_scalar_const(iu)
                if isinstance(folded, (int, float)) and not isinstance(folded, bool):
                    dt = _tensor_dtype(iu) or torch.float32
                    if dt not in _ALLOWED_OUTPUT_DTYPES:
                        return None
                    rounded = round_scalar(float(folded), dt)
                    if not math.isfinite(rounded):
                        return None
                    imap[nm] = _PVal("", dt, const=rounded)
                elif iu in acc_index:
                    imap[nm] = _PVal(f"acc{acc_index[iu]}", torch.float32)
                elif iu in lowered:
                    imap[nm] = lowered[iu]
                elif inp_node in lowered:
                    imap[nm] = lowered[inp_node]
                else:
                    return None
            handler.input_map = imap
            handler._lowering = low
            handler._node = u
            handler._indices = indices
            with V.set_graph_handler(FakeGraphLowering()), V.set_ops_handler(handler):
                pv = handler._unwrap(low.buffer.data.inner_fn(indices))
            lowered[u] = lowered[node] = pv
    except (exc.UnsupportedIndexRemapping, _UnsupportedPackedOp):
        return None
    ru, _ = _unwrap_new_var(root_val)
    final_pv = lowered.get(root_val) or lowered.get(ru)
    if (
        final_pv is None
        or final_pv.is_const
        or final_pv.dtype not in (out_dtype, torch.float32)
    ):
        return None
    pruned = _prune_dead_ops(handler.ops, final_pv.var)
    if not pruned and final_pv.var.startswith("acc"):
        return None
    return (_OUT_DTYPE_NAME[out_dtype], pruned, final_pv.var)


# ---------------------------------------------------------------------------
# Public match, validation, and rendering API
# ---------------------------------------------------------------------------


def match_pointwise_block_scaled_epilogue(
    store: Node, acc_sources: Sequence[Node]
) -> PointwiseBlockScaledEpilogue | None:
    """Lower the root-graph pointwise DAG from ``acc_sources`` to ``store.args[2]``."""
    if len(acc_sources) not in (1, 2) or not isinstance(store.args[2], torch.fx.Node):
        return None
    root_val = store.args[2]
    out_tensor = (
        store.args[0].meta.get("val")
        if isinstance(store.args[0], torch.fx.Node)
        else None
    )
    if (
        not isinstance(out_tensor, torch.Tensor)
        or out_tensor.dtype not in _ALLOWED_OUTPUT_DTYPES
    ):
        return None
    acc_val0 = acc_sources[0].meta.get("val")
    if not isinstance(acc_val0, torch.Tensor) or acc_val0.dtype != torch.float32:
        return None
    expected_shape = tuple(acc_val0.shape)
    acc_index: dict[Node, int] = {}
    for idx, src in enumerate(acc_sources):
        sv = src.meta.get("val")
        if (
            not isinstance(sv, torch.Tensor)
            or sv.dtype != torch.float32
            or tuple(sv.shape) != expected_shape
        ):
            return None
        acc_index[src] = idx

    seen_nodes: set[Node] = {store}
    visited: set[Node] = set()
    post_order: list[Node] = []
    used_accs: set[int] = set()
    stack: list[tuple[Node, bool]] = [(root_val, False)]
    while stack:
        node, expanded = stack.pop()
        if node in visited:
            continue
        if expanded:
            visited.add(node)
            post_order.append(node)
            continue
        u, aliases = _unwrap_new_var(node)
        seen_nodes.add(node)
        seen_nodes.update(aliases)
        if u in acc_index:
            seen_nodes.add(u)
            used_accs.add(acc_index[u])
            visited.add(node)
            continue
        if _fold_scalar_const(u) is not None:
            seen_nodes.add(u)
            visited.add(node)
            continue
        low = u.meta.get("lowering")
        val = u.meta.get("val")
        if (
            not isinstance(low, PointwiseLowering)
            or not isinstance(val, torch.Tensor)
            or tuple(val.shape) != expected_shape
        ):
            return None
        inps = low.input_nodes(u)
        if len(inps) != len(low.input_names) or len(seen_nodes) > _MAX_EPILOGUE_NODES:
            return None
        seen_nodes.add(u)
        stack.append((node, True))
        for inp in reversed(inps):
            if inp not in visited:
                stack.append((inp, False))

    if len(used_accs) != len(acc_sources):
        return None

    # Fast path: direct typed packed f32x2 IR (also renders the odd-size TensorSSA else branch).
    packed_ir = _try_lower_packed_ir(
        post_order,
        root_val,
        acc_index,
        out_tensor.dtype,
        fast_math=CompileEnvironment.current().settings.fast_math,
    )
    if packed_ir is not None:
        return PointwiseBlockScaledEpilogue(
            stmts=(),
            result_expr=packed_ir[2],
            num_inputs=len(acc_sources),
            epilogue_nodes=frozenset(seen_nodes),
            packed_ir=packed_ir,
        )

    # General fallback: cute.TensorSSA mini-SSA via lower_pointwise_to_tensorssa.
    lowered_map: dict[Node, tuple[str, torch.dtype, torch.dtype, bool]] = {}
    all_stmts: list[tuple[str, str]] = []
    step_id = 0

    def _resolve(node: Node) -> tuple[str, torch.dtype, torch.dtype, bool] | None:
        if node in lowered_map:
            return lowered_map[node]
        u, _ = _unwrap_new_var(node)
        return (
            (f"acc{acc_index[u]}", torch.float32, torch.float32, True)
            if u in acc_index
            else lowered_map.get(u)
        )

    for node in post_order:
        u, _ = _unwrap_new_var(node)
        if u in lowered_map:
            lowered_map[node] = lowered_map[u]
            continue
        low = u.meta.get("lowering")
        if not isinstance(low, PointwiseLowering):
            return None
        input_specs: list[PointwiseInputSpec] = []
        arg_exprs: list[str] = []
        for nm, inp_node in zip(low.input_names, low.input_nodes(u), strict=True):
            iu, _ = _unwrap_new_var(inp_node)
            folded = _fold_scalar_const(iu)
            fx_dt = _tensor_dtype(iu)
            if isinstance(folded, (int, float, bool)):
                dt = fx_dt or (
                    torch.bool
                    if isinstance(folded, bool)
                    else (torch.int32 if isinstance(folded, int) else torch.float32)
                )
                input_specs.append(
                    PointwiseInputSpec(nm, dt, dt, False, constant_value=folded)
                )
                continue
            res = _resolve(inp_node)
            if res is None or fx_dt is None:
                return None
            input_specs.append(
                PointwiseInputSpec(
                    nm, fx_dt, res[2], res[3], operand_index=len(arg_exprs)
                )
            )
            arg_exprs.append(res[0])
        prog = lower_pointwise_to_tensorssa(u, input_specs)
        if prog is None or not prog.is_tensor_ssa:
            return None
        prefix = f"_e{step_id}"
        step_id += 1
        renamed, res_expr = _rename_program(
            prefix, prog.program, prog.result_expr, arg_exprs
        )
        all_stmts.extend(renamed)
        res_var = f"{prefix}_out"
        all_stmts.append((res_var, res_expr))
        lowered_map[u] = lowered_map[node] = (
            res_var,
            prog.result_dtype,
            prog.actual_dtype,
            True,
        )

    final = _resolve(root_val)
    if final is None or not final[3] or final[2] not in _ALLOWED_OUTPUT_DTYPES:
        return None
    final_expr = final[0]
    if final[2] != out_tensor.dtype:
        all_stmts.append(
            ("_ep_out", f"({final_expr}).to({_OUT_DTYPE_CUTLASS[out_tensor.dtype]})")
        )
        final_expr = "_ep_out"
    return PointwiseBlockScaledEpilogue(
        stmts=tuple(all_stmts),
        result_expr=final_expr,
        num_inputs=len(acc_sources),
        epilogue_nodes=frozenset(seen_nodes),
    )


def validate_pointwise_epilogue_plan(spec: object) -> bool:
    """Validate the serialized ``epilogue_program`` tuple in ``wrapper_plan``."""
    if not isinstance(spec, tuple) or len(spec) not in (3, 4):
        return False
    stmts, result_expr, num_inputs = spec[0], spec[1], spec[2]
    packed_ir = spec[3] if len(spec) == 4 else None
    if (
        type(num_inputs) is not int
        or num_inputs not in (1, 2)
        or not isinstance(result_expr, str)
        or not result_expr.isidentifier()
        or not isinstance(stmts, tuple)
        or len(stmts) > _MAX_EPILOGUE_NODES * 16
        or not all(
            isinstance(it, tuple)
            and len(it) == 2
            and isinstance(it[0], str)
            and it[0].isidentifier()
            and isinstance(it[1], str)
            for it in stmts
        )
    ):
        return False
    if packed_ir is None:
        return True
    if not isinstance(packed_ir, tuple) or len(packed_ir) != 3:
        return False
    out_dt, ops, final_var = packed_ir
    return (
        out_dt in ("BFloat16", "Float16", "Float32")
        and isinstance(final_var, str)
        and final_var.isidentifier()
        and isinstance(ops, tuple)
        and len(ops) <= _MAX_EPILOGUE_NODES * 16
        and all(
            isinstance(op, tuple)
            and len(op) >= 3
            and all(isinstance(t, str) for t in op)
            and op[1].isidentifier()
            for op in ops
        )
    )


def _emit_ir_op(op: tuple[str, ...], *, packed: bool, allow_fma: bool) -> str:
    def _ref(tok: str) -> str:
        if tok.startswith("#"):
            raw = tok[1:]
            fv = float(raw)
            if fv == 0.0 and math.copysign(1.0, fv) < 0.0:
                neg0 = "cutlass.Int32(-2147483648).bitcast(cutlass.Float32)"
                return f"({neg0}, {neg0})" if packed else neg0
            return (
                f"(cutlass.Float32({raw}), cutlass.Float32({raw}))" if packed else raw
            )
        return f"{'_p_' if packed else '_s_'}{tok}"

    code = op[0]
    if code in ("add", "sub", "mul"):
        a, b = _ref(op[2]), _ref(op[3])
        sym = {"add": "+", "sub": "-", "mul": "*"}[code]
        return (
            f"cute.arch.{code}_packed_f32x2({a}, {b})"
            if packed
            else f"(({a}) {sym} ({b}))"
        )
    if code == "fma":
        a, b, c = _ref(op[2]), _ref(op[3]), _ref(op[4])
        if not packed:
            return f"((({a}) * ({b})) + ({c}))"
        return (
            f"cute.arch.fma_packed_f32x2({a}, {b}, {c})"
            if allow_fma
            else f"cute.arch.add_packed_f32x2(cute.arch.mul_packed_f32x2({a}, {b}), {c})"
        )
    if code == "div":
        a, b = _ref(op[2]), _ref(op[3])
        return (
            f"(({a})[0] / ({b})[0], ({a})[1] / ({b})[1])"
            if packed
            else f"(({a}) / ({b}))"
        )
    if code == "neg":
        x = _ref(op[2])
        return f"(-({x})[0], -({x})[1])" if packed else f"(-({x}))"
    if code == "bf16_rt":
        x = _ref(op[2])
        return (
            f"(_cvt_rn_bf16_hi({x}[0]), _cvt_rn_bf16_hi({x}[1]))"
            if packed
            else f"_cute_bf16_roundtrip_f32x2({x})"
        )
    if code == "math":
        mop, x, fm = op[2], _ref(op[3]), op[4] == "1"
        if mop == "rcp_approx":
            return (
                f"(cute.math.rcp(({x})[0], approx=True, ftz=True), cute.math.rcp(({x})[1], approx=True, ftz=True))"
                if packed
                else f"cute.math.rcp(({x}), approx=True, ftz=True)"
            )
        kw = ", fastmath=True" if fm else ""
        return (
            f"(cute.math.{mop}(({x})[0]{kw}), cute.math.{mop}(({x})[1]{kw}))"
            if packed
            else f"cute.math.{mop}(({x}){kw})"
        )
    raise AssertionError(f"unexpected packed epilogue opcode {code!r}")


def render_pointwise_epilogue_source(
    stmts: Sequence[tuple[str, str]],
    result_expr: str,
    num_inputs: int,
    packed_ir: PackedIrPlan | None = None,
    *,
    allow_fma: bool = True,
) -> str:
    """Emit a ``@cute.jit`` ``_entry`` epilogue function from lowered IR."""
    params = ", ".join(f"acc{i}" for i in range(num_inputs))
    if packed_ir is None:
        return (
            "\n".join(
                [
                    "@cute.jit",
                    f"def _entry({params}):",
                    *(f"    {v} = {r}" for v, r in stmts),
                    f"    return {result_expr}",
                ]
            )
            + "\n"
        )
    out_dtype, ops, final_var = packed_ir
    pack_fn = "_pack_bf16x2" if out_dtype == "BFloat16" else "_pack_f16x2"
    lines = [
        "@cute.jit",
        f"def _entry({params}):",
        "    if cutlass.const_expr(cute.size(acc0.shape) % 2 == 0):",
        f"        _res = cute.make_rmem_tensor(acc0.shape, cutlass.{out_dtype})",
        *(
            ["        _res_u32 = cute.recast_tensor(_res, cutlass.Uint32)"]
            if out_dtype in ("BFloat16", "Float16")
            else []
        ),
        "        for _j in cutlass.range_constexpr(0, cute.size(acc0.shape), 2):",
        *(
            f"            _p_acc{i} = (acc{i}[_j], acc{i}[_j + 1])"
            for i in range(num_inputs)
        ),
        *(
            f"            _p_{op[1]} = {_emit_ir_op(op, packed=True, allow_fma=allow_fma)}"
            for op in ops
        ),
        *(
            [
                f"            _res_u32[_j // 2] = {pack_fn}(_p_{final_var}[0], _p_{final_var}[1])"
            ]
            if out_dtype in ("BFloat16", "Float16")
            else [
                f"            _res[_j] = _p_{final_var}[0]",
                f"            _res[_j + 1] = _p_{final_var}[1]",
            ]
        ),
        "        return _res.load()",
        "    else:",
        *(f"        _s_acc{i} = acc{i}" for i in range(num_inputs)),
        *(
            f"        _s_{op[1]} = {_emit_ir_op(op, packed=False, allow_fma=allow_fma)}"
            for op in ops
        ),
        f"        return (_s_{final_var}).to(cutlass.{out_dtype})"
        if out_dtype != "Float32"
        else f"        return _s_{final_var}",
    ]
    return "\n".join(lines) + "\n"
