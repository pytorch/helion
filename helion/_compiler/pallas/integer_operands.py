"""Keep products and sums of Python integer arguments exact until conversion."""

from __future__ import annotations

import ast
import builtins
import dataclasses
from typing import TYPE_CHECKING

import sympy
import torch

from ...language.atomic_ops import ATOMIC_OPS
from ...language.creation_ops import full
from ...language.memory_ops import store
from ..ast_extension import ExtendedAST
from ..ast_extension import clone_ast
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..device_ir import _host_text
from ..device_ir import _traced_expr
from ..host_function import HostFunction
from ..inductor_lowering import _is_a_number_of
from ..variable_origin import NameOrigin

if TYPE_CHECKING:
    from ..device_function import DeviceFunction
    from ..helper_function import CodegenInterface
    from ..inductor_lowering import CodegenState


def _argument_expression(node: object) -> sympy.Expr | None:
    if not isinstance(node, torch.fx.Node) or not isinstance(
        node.meta.get("val"), torch.SymInt
    ):
        return None
    expr = _traced_expr(node)
    if not isinstance(expr, (sympy.Add, sympy.Mul, sympy.Pow)) or not expr.free_symbols:
        return None
    # Avoid moving any partial operation (a division, negative power,
    # etc.) out of device control flow. SymPy turns n*n into n**2.
    for term in sympy.preorder_traversal(expr):
        if isinstance(term, sympy.Pow):
            if not isinstance(term.exp, sympy.Integer) or not 0 <= int(term.exp) <= 64:
                return None
        elif not isinstance(term, (sympy.Add, sympy.Mul, sympy.Integer, sympy.Symbol)):
            return None
    host = HostFunction.current()
    for symbol in expr.free_symbols:
        origin = host.expr_to_origin.get(symbol)
        if (
            origin is None
            or not isinstance(origin.origin, NameOrigin)
            or not isinstance(
                host.params.arguments.get(origin.origin.name), torch.SymInt
            )
        ):
            return None
    return expr


@dataclasses.dataclass
class IntegerOperands:
    """Per-launch conversions and the checks their consumers require."""

    converted: dict[tuple[sympy.Expr, str], tuple[str, str]] = dataclasses.field(
        default_factory=dict
    )
    root_checks: dict[str, str] = dataclasses.field(default_factory=dict)
    device_checks: dict[str, str] = dataclasses.field(default_factory=dict)
    status: str | None = None

    def check(
        self, cg: CodegenInterface, node: torch.fx.Node, failure: str, error: str
    ) -> None:
        fn = cg.device_function
        root = fn.codegen.current_root_graph_info
        if root is not None and node.graph is root.graph:
            self.root_checks[failure] = error
            return
        # A branch or nested loop can leave this operation unexecuted.
        # Only an out-of-range call needs a status ref. On every ordinary
        # call the Python condition folds away while tracing the kernel.
        if self.status is None:
            self.status = fn._host_var("overflow_status")
        self.device_checks[failure] = error
        index = list(self.device_checks).index(failure)
        cg.add_statement(
            statement_from_string(
                f"if {self.status} is not None and {self.status}[1][{index}]:\n"
                f"    {self.status}[0][0] = jnp.int32({index + 1})"
            )
        )

    def guard_launch(
        self, fn: DeviceFunction, statements: list[ast.AST]
    ) -> list[ast.AST]:
        if not self.root_checks and not self.device_checks:
            return statements
        result = []
        for statement in statements:
            if not isinstance(statement, ExtendedAST) or not statement._is_kernel_call:
                result.append(statement)
                continue
            assert isinstance(statement, (ast.Assign, ast.Expr))
            call = statement.value
            assert isinstance(call, ast.Call)
            # Use the exact launch grid, including any host reads of
            # tensor bounds. Read those scalars once, even on an error.
            grid = fn._host_var("launch_grid")
            result.append(
                statement_from_string(f"{grid} = {{expr}}", expr=call.args[1])
            )
            call.args[1] = ast.Name(id=grid, ctx=ast.Load())
            for failure, error in self.root_checks.items():
                result.append(
                    statement_from_string(
                        f"if ({failure}) and 0 not in {grid}:\n    raise {error}"
                    )
                )
            if not self.device_checks:
                result.append(statement)
                continue
            result.extend(self._conditional_launch(fn, statement))
        return result

    def _conditional_launch(
        self, fn: DeviceFunction, statement: ast.Assign | ast.Expr
    ) -> list[ast.AST]:
        """Specialize only failed host checks on a device reachability flag.

        Insert the status after launch arguments and pass it separately
        from any scratch refs supplied by the launcher. The one scalar
        panel is shared by all programs in the grid.
        """
        from ..compile_environment import CompileEnvironment

        status = self.status
        assert status is not None
        faults = fn._host_var("overflows")
        checked = fn._host_var("checked_kernel")
        check = fn._host_var("check_overflow")
        code = fn._host_var("overflow_code")
        launch = clone_ast(statement)
        assert isinstance(launch, (ast.Assign, ast.Expr))
        call = launch.value
        assert isinstance(call, ast.Call)
        pos = len(call.args) - 2
        call.args[0] = ast.Name(id=checked, ctx=ast.Load())
        call.args.append(ast.Name(id=status, ctx=ast.Load()))
        call.keywords.append(
            ast.keyword(arg="_overflow_check", value=ast.Name(id=check, ctx=ast.Load()))
        )
        specs = {kw.arg: kw.value for kw in call.keywords}
        for key in ("_output_indices", "_inplace_indices", "_smem_arg_indices"):
            if key not in specs:
                value = ast.List(elts=[], ctx=ast.Load())
                call.keywords.append(ast.keyword(arg=key, value=value))
            else:
                value = specs[key]
                assert isinstance(value, ast.List)
            value.elts.append(ast.Constant(pos))
        if "_block_spec_info" in specs:
            blocks = specs["_block_spec_info"]
            assert isinstance(blocks, ast.List)
            blocks.elts.append(ast.parse("((None,), (None,))", mode="eval").body)
        checks = ", ".join(f"({failure})" for failure in self.device_checks)
        device = str(CompileEnvironment.current().device)
        failure_case = statement_from_string(
            f"if True in {faults}:\n"
            f"    {status} = torch.zeros((1,), dtype=torch.int32, device={device!r})\n"
            f"    def {checked}(*refs):\n"
            f"        return {fn.name}(*refs[:{pos}], *refs[{pos + 1}:], {status}=(refs[{pos}], {faults}))\n"
            f"    def {check}({code}):\n"
            + "".join(
                f"        if {code} == {i}:\n            raise {error}\n"
                for i, error in enumerate(self.device_checks.values(), 1)
            )
            + "    {launch}\nelse:\n    {ordinary}",
            launch=launch,
            ordinary=statement,
        )
        return [statement_from_string(f"{faults} = ({checks},)"), failure_case]


def integer_operands(
    cg: CodegenInterface, node: torch.fx.Node
) -> dict[torch.fx.Node, ast.AST]:
    """Keep host integer arithmetic exact until conversion to a tensor dtype.
    Other integer users of an expression (such as indices) retain their dtype.
    """
    if node.target in (
        full,
        torch.ops.aten.full.default,
        torch.ops.aten.scalar_tensor.default,
    ):
        dtype = node.meta["val"].dtype
        sources = [
            node.args[0 if node.target is torch.ops.aten.scalar_tensor.default else 1]
        ]
    elif isinstance(node.target, torch._ops.OpOverload) and any(
        isinstance(val := src.meta.get("val"), torch.Tensor)
        and val.dtype.is_floating_point
        for src in node.all_input_nodes
    ):
        dtype = torch.float32
        sources = [
            src
            for src in node.all_input_nodes
            if isinstance(src.meta.get("val"), torch.SymInt)
            and _is_a_number_of(node, src)
        ]
    else:
        return {}
    return {
        src: converted
        for src in sources
        if isinstance(src, torch.fx.Node)
        and (converted := _integer_operand(cg, node, src, dtype)) is not None
    }


def memory_value(state: CodegenState, index: int, value: ast.AST) -> ast.AST:
    """Convert only the value slot of a store or atomic. Replacing the
    operand throughout the FX node would also change the address in
    ``out[v] = v`` when the value and index share a subexpression.
    """
    node = state.fx_node
    if node is None or not isinstance(state.proxy_arg(index), torch.SymInt):
        return value
    dtype = state.proxy_tensor_arg(0).dtype
    return _integer_operand(state.codegen, node, node.args[index], dtype) or value


# _ref_operand falls back to as_tensor outside signed int64. Its float
# conversion overflows at the midpoint above the largest finite double.
_FLOAT_LIMIT = "((1 << 1024) - (1 << 970))"


def _float_operand(host: HostFunction, value: str, *, atomic: bool) -> str:
    """Match Torch's direct integer conversion above 2**53, where rounding
    to double first can put a product on the wrong side of an fp32 midpoint.
    Supply a safe placeholder if a skipped consumer would fail.
    """
    convert = host.import_from_module(vars(builtins), "float").host_str()
    if atomic:
        fallback = (
            f"{convert}({value}) if -{_FLOAT_LIMIT} < {value} < {_FLOAT_LIMIT} else 0.0"
        )
    else:
        fallback = (
            f"torch.tensor({value}, dtype=torch.uint64, device='cpu').float().item() "
            f"if (1 << 63) <= {value} < (1 << 64) else 0.0"
        )
    return (
        f"{convert}({value}) if -(1 << 53) <= {value} <= (1 << 53) else "
        f"torch.tensor({value}, dtype=torch.int64, device='cpu').float().item() "
        f"if -(1 << 63) <= {value} < (1 << 63) else {fallback}"
    )


def _integer_operand(
    cg: CodegenInterface,
    node: torch.fx.Node,
    source: object,
    dtype: torch.dtype,
) -> ast.AST | None:
    if (expr := _argument_expression(source)) is None:
        return None
    fn = cg.device_function
    state = fn.backend_state
    assert isinstance(state, IntegerOperands)
    host = HostFunction.current()
    text = _host_text(expr)
    assert text is not None
    atomic = node.target in ATOMIC_OPS
    integer = dtype in (torch.int8, torch.uint8, torch.int16, torch.int32)
    if integer and not atomic:
        limits = torch.iinfo(dtype)
        # A scalar assignment to Byte also accepts -255 through -1.
        lower = -limits.max if dtype == torch.uint8 else limits.min
        error = host.import_from_module(vars(builtins), "RuntimeError").host_str()
        state.check(
            cg,
            node,
            f"not {lower} <= ({text}) <= {limits.max}",
            f"{error}('value cannot be converted to type {dtype} without overflow')",
        )
        return None

    result = None
    if dtype.is_floating_point or dtype == torch.bool:
        kind = "bool" if dtype == torch.bool else "atomic_float" if atomic else "float"
        key = (expr, kind)
        if key not in state.converted:
            value = fn.host_constexpr_def(fn._host_var("integer_value"), text)
            converted = (
                f"{value} != 0"
                if dtype == torch.bool
                else _float_operand(host, value, atomic=atomic)
            )
            state.converted[key] = (
                value,
                fn.host_grid_arg(f"integer_as_{kind}", converted),
            )
        value, operand = state.converted[key]
        result = expr_from_string(operand)
    elif integer:
        # Integer atomics convert signed int64 modulo the target width.
        # The device expression already has the correct low bits.
        value = f"({text})"
    else:
        return None

    if node.target is store or integer:
        error = host.import_from_module(vars(builtins), "ValueError").host_str()
        state.check(
            cg,
            node,
            f"not -(1 << 63) <= {value} < (1 << 63)",
            f"{error}('Overflow when unpacking long long')",
        )
    elif not atomic:
        error = host.import_from_module(vars(builtins), "OverflowError").host_str()
        state.check(
            cg,
            node,
            f"not -(1 << 63) <= {value} < (1 << 64)",
            f"{error}('int too big to convert')",
        )
    elif dtype != torch.bool:
        error = host.import_from_module(vars(builtins), "OverflowError").host_str()
        state.check(
            cg,
            node,
            f"not -{_FLOAT_LIMIT} < {value} < {_FLOAT_LIMIT}",
            f"{error}('int too large to convert to float')",
        )
    return result
