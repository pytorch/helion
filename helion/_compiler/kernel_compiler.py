from __future__ import annotations

import ast
import contextlib
import inspect
import symtable
import textwrap
import typing
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch

from .. import exc
from .._compile_time import measure
from . import ast_extension
from .host_function import HostFunction
from .host_function import KernelDefinition
from .tensor_utils import patch_tensor_factories

if TYPE_CHECKING:
    from collections.abc import Callable
    import types

    import sympy

    from .compile_environment import CompileEnvironment


def _validate_ast(root: ast.FunctionDef) -> None:
    """Validate decorator ordering on the parsed kernel function."""
    # There must always be at least one decorator otherwise we would not have gotten this far
    if len(root.decorator_list) > 1:
        # Decorators are allowed before the helion kernel decorator
        # but are not allowed after
        def get_decorator_name(decorator: ast.expr) -> str:
            if isinstance(decorator, ast.Name):
                return decorator.id
            if isinstance(decorator, ast.Attribute):
                return get_decorator_name(decorator.value)
            if isinstance(decorator, ast.Call):
                return get_decorator_name(decorator.func)
            raise AssertionError(f"Unknown decorator: {decorator}")

        for idx, decorator in enumerate(root.decorator_list):
            # TODO(oulgen): this can break if someone did `import helion as helion2`
            if get_decorator_name(decorator) == "helion":
                if idx != len(root.decorator_list) - 1:
                    raise exc.DecoratorAfterHelionKernelDecorator


class KernelCompiler:
    """Orchestrates the frontend compilation pipeline.

    Creates a HostFunction and drives it through the compilation steps:

      1. Parse source into ExtendedAST
      2. Static loop unrolling
      3. Backend-specific AST customizations
      4. Type propagation
      5. Config spec finalization
      6. Device IR lowering

    The HostFunction is the mutable compilation state that each step
    operates on.
    """

    def __init__(self, env: CompileEnvironment) -> None:
        self.env = env
        self.backend = env.backend

    def compile(
        self,
        fn: types.FunctionType,
        fake_args: list[object],
        constexpr_args: dict[str, object],
        *,
        rewrite_ast: bool = True,
    ) -> HostFunction:
        """Run the full compilation pipeline and return the compiled HostFunction.

        ``rewrite_ast=False`` skips the backend AST customizations and traces
        the kernel as written.
        """
        try:
            hf = self.parse(fn, fake_args, constexpr_args)
            with hf, self._compilation_context() as observed:
                self.unroll(hf)
                if rewrite_ast:
                    hf.backend_rewrote_ast = self.customize_ast(hf)
                self.propagate_types(hf)
                self.find_kernel_local_scratch(hf)
                self.env.check_config_values_unspecialized()
                self.finalize_config()
                from .host_tensor_aliases import resolve_stable_tensor_aliases

                resolve_stable_tensor_aliases(hf)
                self.lower(hf)
                self.env.check_config_values_unspecialized()
                hf.compiler_state.guard_quotient_hints(observed)
            return hf
        finally:
            self.env.clear_container_identities()

    def parse(
        self,
        fn: types.FunctionType,
        fake_args: list[object],
        constexpr_args: dict[str, object],
    ) -> HostFunction:
        with measure("HostFunction.parse_ast"):
            source_indented = inspect.getsource(fn)
            source = textwrap.dedent(source_indented)
            column_offset = source_indented.index(source[0])
            code = fn.__code__
            root = ast.parse(source)
            assert isinstance(root, ast.Module)
            function_defs = [
                stmt for stmt in root.body if isinstance(stmt, ast.FunctionDef)
            ]
            assert len(function_defs) == 1, (
                f"expected one function definition in parsed source, got "
                f"{[type(stmt).__name__ for stmt in root.body]}"
            )
            (root,) = function_defs
            root = ast_extension.convert(root, code, column_offset)
            assert isinstance(root, ast.FunctionDef)
            assert isinstance(root, ast_extension.ExtendedAST)
            _validate_ast(root)
            params = inspect.signature(fn).bind(*fake_args)
            params.apply_defaults()

            # Unrolling can discard assignments. Preserve Python's lexical
            # bindings first, including nested functions. co_varnames also
            # lists private comprehension targets on Python 3.12+.
            tables = [symtable.symtable(source, code.co_filename, "exec")]
            function_locals = {}
            while tables:
                table = tables.pop()
                if isinstance(table, symtable.Function):
                    line = code.co_firstlineno + table.get_lineno() - 1
                    function_locals[table.get_name(), line] = frozenset(
                        table.get_locals()
                    )
                tables.extend(table.get_children())
            definition = KernelDefinition(
                fn=fn,
                constexpr_args=constexpr_args,
                name=root.name,
                args=root.args,
                body=root.body,
                params=params,
                function_locals=function_locals,
            )
            return HostFunction(definition, root._location)

    def unroll(self, hf: HostFunction) -> None:
        from .static_loop_unroller import unroll_static_loops

        with measure("HostFunction.unroll_static_loops"):
            unroll_static_loops(hf)

    def customize_ast(self, hf: HostFunction) -> bool:
        """Backend-specific AST customizations.

        Rewrites high-level patterns in the user's kernel AST into
        equivalent forms that compile to better code on the active
        backend.  Returns whether any rewrite fired.
        """
        with measure("HostFunction.customize_ast"):
            return self.backend.customize_ast(hf)

    def find_kernel_local_scratch(self, hf: HostFunction) -> None:
        from .scratch_tensors import find_kernel_local_scratch

        with measure("HostFunction.find_kernel_local_scratch"):
            find_kernel_local_scratch(hf)

    def propagate_types(self, hf: HostFunction) -> None:
        from .type_propagation import propagate_types

        with measure("HostFunction.propagate_types"):
            propagate_types(hf)

    def finalize_config(self) -> None:
        # TODO(hinriksnaer): finalize_config_spec() accesses hf via
        # HostFunction.current() internally. pass hf explicitly?
        with measure("HostFunction.finalize_config_spec"):
            self.env.finalize_config_spec()

    def lower(self, hf: HostFunction) -> None:
        from .device_ir import lower_to_device_ir

        factory_padding = (
            patch_tensor_factories()
            if self.env.backend.pad_factory_tensors_to_power_of_2
            else contextlib.nullcontext()
        )
        with (
            measure("HostFunction.lower_to_device_ir"),
            factory_padding,
        ):
            hf.device_ir = lower_to_device_ir(hf)
        self.emit_collapse_warnings(hf)

    def emit_collapse_warnings(self, hf: HostFunction) -> None:
        """Warn about tile loops collapsed under a root ``hl.grid``.

        Deferred from type propagation (see ``CollapseCandidate``): by now
        device IR lowering is final, so ``grid_block_ids`` shows whether a
        backend pass (e.g. CuTe's ``promote_partitioned_output_axis``) put
        the loop's blocks into the launch grid after all.  A loop whose
        blocks are all in the grid did not collapse; the warning's claim
        about the launch grid would be false for it.
        """
        if not hf.collapse_candidates:
            return
        from .compile_environment import warning

        grid_ids = [set(ids) for ids in hf.device_ir.grid_block_ids]
        for candidate in hf.collapse_candidates:
            promoted = (
                grid_ids[candidate.root_id]
                if candidate.root_id < len(grid_ids)
                else set()
            )
            if candidate.block_ids and candidate.block_ids <= promoted:
                continue
            # Re-enter the loop's AST node so BaseWarning's
            # "While processing:" trailer carries its source location.
            # The assert narrows the node to ExtendedAST for the type
            # checker, matching ast_extension.NodeVisitor.visit.
            node = candidate.node
            assert isinstance(node, ast_extension.ExtendedAST)
            with node:
                warning(exc.NestedTileUnderGridCollapse())

    @contextlib.contextmanager
    def _compilation_context(self) -> typing.Generator[set[sympy.Basic], None, None]:
        with (
            # Disable autocast so that compilation reflects the actual dtypes
            # written in the kernel, not the caller's mixed-precision context.
            torch._C._DisableAutocast(),
            # When the PyTorch profiler is active, it may call guard_int()
            # on unbacked SymInts which adds entries to
            # shape_env.replacements, concretizing block-size variables.
            # suppress_guards() prevents this by skipping guard
            # installation (including replacements) in evaluate_expr.
            HostFunction._suppress_guards_if_profiler_enabled(self.env),
            torch.device(self.env.device),
        ):
            observed: set[sympy.Basic] = set()
            shape_env = self.env.shape_env
            if not shape_env._suppress_guards_tls():
                yield observed
                return

            # During profiling there are no guards or replacements to
            # tell us which int(q) hints a Python consumer read. Observe
            # evaluations on this trace's ShapeEnv only. Wrapping normal
            # evaluations would change the reported source of a guard.
            evaluate: Callable[..., sympy.Basic] = shape_env.evaluate_expr

            def observe(
                orig_expr: sympy.Basic, *args: object, **kwargs: object
            ) -> sympy.Basic:
                result = evaluate(orig_expr, *args, **kwargs)
                observed.update(orig_expr.free_symbols)
                return result

            with patch.object(shape_env, "evaluate_expr", observe):
                yield observed
