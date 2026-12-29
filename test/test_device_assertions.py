"""CPU traces of ATen device assertion effects, errors and ordering."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from unittest import mock

from functorch.compile import make_boxed_func
import pytest
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._higher_order_ops.effects import _EffectType
from torch._higher_order_ops.effects import _register_effectful_op
from torch._inductor.utils import fresh_cache
import torch.nn.functional as F

import helion
from helion._compat import requires_torch_version
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler import device_ir
from helion._compiler._dynamo.variables import torch_compile_captures_kernel_hop
from helion._compiler.ast_extension import statement_from_string
from helion._compiler.aten_lowering import Lowering
from helion._compiler.backend_registry import get_backend
from helion._compiler.triton.backend import TritonBackend
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import _get_backend
from helion._testing import patch_target_facts
from helion._testing import skipIfFn
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfNotTriton
from helion._testing import skipIfRefEager
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.distributed_kernels import fake_group as fake_group
from helion._testing.distributed_kernels import fake_world
from helion._testing.distributed_kernels import remote_views
from helion.autotuner.base_cache import AutotuneCacheBase
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_LIB = torch.library.Library("helion_test", "FRAGMENT")
_LIB.define("check_device_predicate(Tensor cond) -> ()")
_LIB.impl("check_device_predicate", lambda cond: None, "CompositeExplicitAutograd")
_CHECK = torch.ops.helion_test.check_device_predicate.default
_register_effectful_op(_CHECK, _EffectType.ORDERED)


@contextmanager
def _native_assertions(*, decompose=False):
    """Model a backend that lowers ATen directly or decomposes to its own check."""
    default = torch.ops.aten._assert_async.default
    msg = torch.ops.aten._assert_async.msg

    class NativeAssertion(Lowering):
        def codegen(self, ctx, node):
            overload = {default: "default", msg: "message", _CHECK: "decomposed"}[
                node.target
            ]
            ctx.cg.add_statement(
                statement_from_string(
                    f'tl.device_assert({{cond}}, "backend {overload} overload")',
                    cond=ctx.env[node.args[0]],
                )
            )

    prior = TritonBackend.pre_inductor_lowering

    def lower(backend, node):
        return (
            NativeAssertion()
            if node.target in (default, msg, _CHECK)
            else prior(backend, node)
        )

    def override(table):
        if decompose:
            table[default] = _CHECK
        else:
            table.pop(default)

    with (
        mock.patch.object(
            TritonBackend,
            "decomp_table_overrides",
            side_effect=override,
        ),
        mock.patch.object(TritonBackend, "pre_inductor_lowering", lower),
    ):
        yield


def _lowers_assertions() -> bool:
    return get_backend(_get_backend()).lowers_device_assertions


def _printed_add_combine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.device_print("combining", a)
    return a + b


def _checked_add_combine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    torch._assert_async((a >= 0) & (b >= 0))
    return a + b


def _checked_add_combine_msg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    torch._assert_async((a >= 0) & (b >= 0), "negative operand")
    return a + b


@helion.kernel()
def _assert_in_device_loop(x: torch.Tensor, with_message: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        values = x[tile]
        if with_message:
            torch._assert_async(values.sum() >= 0, "negative sum")
        else:
            torch._assert_async(values.sum() >= 0)
        out[tile] = values
    return out


@helion.kernel(autotune_effort="none")
def _only_checks(x: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        torch._assert_async(torch.all(x[tile] >= 0), "negative")


@helion.kernel(autotune_effort="none")
def _adds_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


class TestDeviceAssertions(RefEagerTestDisabled, TestCase):
    @skipIfFn(lambda: not _lowers_assertions(), "the backend has no lowering of it")
    def test_device_assertion_overloads(self):
        # An inherited no-op must not erase either spelling before FX tracing.
        decompositions = dict(device_ir.select_decomp_table())
        decompositions[torch.ops.aten._assert_async.msg] = lambda *args: None
        kernel = helion.kernel(_assert_in_device_loop.fn, static_shapes=True)
        is_cute = _get_backend() == "cute"
        check = "call __assertfail," if is_cute else "    _helion_device_check_"
        # CuTe has the bytes of the message in its assembly.
        message = ",".join(map(str, b"negative sum")) if is_cute else "'negative sum')"
        for form in (False, True):
            with (
                self.subTest(with_message=form),
                mock.patch.object(
                    device_ir, "select_decomp_table", return_value=decompositions
                ),
            ):
                bound = cpu_bind(kernel, (torch.ones(16), form))
                code = bound.to_code(helion.Config(block_sizes=[16]))
                self.assertEqual(code.count(check), 1, code)
                self.assertEqual(message in code, form)

    @skipIfFn(_lowers_assertions, "the backend lowers assertions")
    def test_unsupported_device_assertion(self):
        for form in (False, True):
            with (
                self.subTest(with_message=form),
                self.assertRaisesRegex(
                    helion.exc.BackendUnsupported,
                    r"aten\._assert_async\.msg in device code",
                ),
            ):
                cpu_bind(_assert_in_device_loop, (torch.ones(16), form))

    @skipIfNotTriton("the message is text in Triton's code")
    def test_any_message_of_a_device_assertion(self):
        # The braces are no placeholders of the code's template.
        message = "row {value} of {x}: 100% 'bad'\nand more"

        @helion.kernel()
        def fn(x: torch.Tensor, message: hl.constexpr) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                torch._assert_async(torch.all(x[tile] < 9), message)
                out[tile] = x[tile]
            return out

        bound = cpu_bind(fn, (torch.ones(16), message))
        code = bound.to_code(bound.config_spec.default_config())
        self.assertIn(repr(message), code)

    @skipIfNotTriton("Triton names a compiled function after its constant arguments")
    def test_two_messages_with_one_mangled_name(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                torch._assert_async(torch.all(x[tile] < 9), "row[0]")
                torch._assert_async(torch.all(x[tile] > 0), "row_0_")
                out[tile] = x[tile]
            return out

        bound = cpu_bind(fn, (torch.ones(16),))
        module = ast.parse(bound.to_code(bound.config_spec.default_config()))
        functions = {
            node.name: ast.unparse(node)
            for node in ast.walk(module)
            if isinstance(node, ast.FunctionDef) and "device_check" in node.name
        }
        self.assertEqual(len(functions), 2)
        for text, message in zip(functions.values(), ("row[0]", "row_0_"), strict=True):
            self.assertIn(repr(message), text)
        source = ast.unparse(module)
        for name in functions:
            self.assertEqual(source.count(f"    {name}("), 1)

    @skipIfNotTriton("a check of the tile's lanes, which CuTe refuses in its own way")
    def test_device_assertion_of_a_tile_is_refused(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                torch._assert_async(x[tile] >= 0, "negative")
                out[tile] = x[tile]
            return out

        # Whatever the config, so a search does not wrap it in an error of its own.
        with self.assertRaisesRegex(helion.exc.BackendUnsupported, r"torch\.all"):
            cpu_bind(fn, (torch.ones(16),))

    @skipIfNotTriton("Triton's CPU interpreter runs the check")
    def test_device_assertion_in_the_interpreter(self):
        def ids(x: torch.Tensor, limit: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                torch._assert_async(torch.all(x[tile] < limit), "out of range")
                out[tile] = x[tile] + 1
            return out

        def quotient(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for i in hl.grid(x.size(0)):
                torch._assert_async(x[i] / y[i], "out of range")
                out[i] = x[i]
            return out

        def snippet(x: torch.Tensor, limit: int) -> torch.Tensor:
            """A snippet binds the names that the check could call."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                row = hl.inline_triton(
                    "helion_triton_helpers = {0}\n"
                    "_helion_device_check_c8007a4d6a1b44ad = {0}\n"
                    "hasattr = {0}\n"
                    "hasattr",
                    args=(x[tile],),
                    output_like=x[tile],
                )
                torch._assert_async(torch.all(row < limit), "out of range")
                out[tile] = row + 1
            return out

        def itself(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for i in hl.grid(x.size(0)):
                torch._assert_async(x[i], "out of range")
                out[i] = x[i]
            return out

        half = torch.full((2,), 2.0**-14, dtype=torch.float16)
        tiny = torch.tensor([1.0, 2.0**-133], dtype=torch.bfloat16)
        x = torch.arange(16)
        codes: dict[object, str] = {}
        # fp16 holds 2**-24, and rounds 2**-26 to zero.
        for fn, args, expected in (
            (ids, (x, 16), x + 1),
            (ids, (x, 15), None),
            (quotient, (half, half * 0 + 1024), half),
            (quotient, (half, half * 0 + 4096), None),
            (snippet, (x, 16), x + 1),
            (snippet, (x, 15), None),
            (itself, (tiny,), tiny),
            (itself, (tiny * 0,), None),
            (itself, (tiny * -0.0,), None),
        ):
            if fn not in codes:
                bound = cpu_bind(helion.kernel(fn), args)
                codes[fn] = bound.to_code(bound.config_spec.default_config())
            code = codes[fn]
            with (
                self.subTest(fn=fn.__name__, stops=expected is None),
                pytest.MonkeyPatch.context() as patch,
                tempfile.TemporaryDirectory() as directory,
            ):
                if expected is None:
                    # The interpreter's own error, which is no AssertionError.
                    with pytest.raises(Exception, match="out of range"):
                        run_on_cpu("triton", code, args, Path(directory), patch)
                else:
                    got = run_on_cpu("triton", code, args, Path(directory), patch)
                    self.assertEqual(got.tolist(), expected.tolist())
        # The name that the snippet takes is the one of the check.
        self.assertIn("_helion_device_check_c8007a4d6a1b44ad(", codes[ids])

    @skipIfFn(lambda: not _lowers_assertions(), "the backend has no lowering of it")
    def test_a_functional_graph_keeps_a_call_for_its_check(self):
        if not torch_compile_captures_kernel_hop(_get_backend()) or (
            not supports_torch_compile_template_lowering()
        ):
            self.skipTest("this build hands a backend no graph with the kernel's call")
        calls: list[object] = []

        def forward_compiler(graph: torch.fx.GraphModule, inputs: object) -> object:
            nodes = graph.graph.nodes
            calls.extend(str(n.target) for n in nodes if "helion" in str(n.target))
            (results,) = graph.graph.find_nodes(op="output")[0].args
            return make_boxed_func(lambda *args: [torch.zeros(()) for _ in results])

        def drops_the_result(x: torch.Tensor) -> torch.Tensor:
            _assert_in_device_loop(x, True)
            return x + 1

        def drops_a_kernel_of_checks(x: torch.Tensor) -> torch.Tensor:
            _only_checks(x)
            return x + 1

        def drops_a_result_without_a_check(x: torch.Tensor) -> torch.Tensor:
            _adds_one(x)
            return x + 1

        for step, kept in (
            (drops_the_result, 1),
            (drops_a_kernel_of_checks, 1),
            (drops_a_result_without_a_check, 0),
        ):
            with (
                self.subTest(step=step.__name__),
                patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False),
            ):
                calls.clear()
                torch._dynamo.reset()
                backend = aot_autograd(fw_compiler=forward_compiler)
                torch.compile(step, backend=backend, fullgraph=True)(torch.ones(16))
                torch._dynamo.reset()
                self.assertEqual(calls, ["helion_kernel_wrapper_checking"] * kept)

    @skipIfNotTriton("this test installs a Triton backend decomposition")
    def test_backend_decomposition_can_handle_device_assertion(self):
        # A backend may already implement its own default-overload decomposition.
        # Exercise a real bind and prove that implementation is invoked.
        custom = mock.Mock(
            side_effect=lambda p: torch.ops.aten._assert_async.msg(p, "backend")
        )
        with (
            mock.patch(
                "helion._compiler.triton.backend.TritonBackend.decomp_table_overrides",
                side_effect=lambda table: table.update(
                    {torch.ops.aten._assert_async.default: custom}
                ),
            ),
        ):
            bound = cpu_bind(_assert_in_device_loop, (torch.ones(16), False))
            code = bound.to_code(bound.config_spec.default_config())
        self.assertTrue(custom.called)
        self.assertIn("'backend')", code)

        # Dropping the decomposition opts into lowering the default overload.
        # Check that the effect survives DCE all the way to emitted source.
        with _native_assertions():
            bound = cpu_bind(_assert_in_device_loop, (torch.ones(16), False))
            code = bound.to_code(bound.config_spec.default_config())
        self.assertIn("tl.device_assert(", code)
        self.assertIn("backend default overload", code)

    @skipIfNotTriton("uses a native Triton assertion lowering")
    def test_literal_device_assertion_keeps_its_value_and_branch(self):
        @helion.kernel(static_shapes=True)
        def guarded(x, out, form: hl.constexpr):
            for tile in hl.tile(x.size(0)):
                if x[tile].sum() < 0:
                    if form == "default":
                        torch._assert_async(torch.tensor(False))
                    elif form == "message":
                        torch.ops.aten._assert_async.msg(
                            self=torch.tensor(False), assert_msg="negative"
                        )
                    elif form == "shape":
                        torch._assert_async(torch.tensor([False, True]), "bad shape")
                    else:
                        torch._assert_async(torch.tensor(False), 3)
                out[tile] = x[tile]

        x = torch.ones(4)
        with _native_assertions():
            for form in ("default", "message"):
                bound = cpu_bind(guarded, (x, torch.empty_like(x), form))
                graph = ast.parse(bound.to_code(helion.Config(block_sizes=[4])))
                (branch,) = (
                    n
                    for n in ast.walk(graph)
                    if isinstance(n, ast.If) and "tl.device_assert" in ast.unparse(n)
                )
                source = ast.unparse(branch.body)
                self.assertIn("False", source)
                self.assertIn(f"backend {form} overload", source)
        # The lowering of the backend itself gets the literal in its branch, too.
        bound = cpu_bind(guarded, (x, torch.empty_like(x), "message"))
        graph = ast.parse(bound.to_code(helion.Config(block_sizes=[4])))
        self.assertTrue(
            any(
                isinstance(n, ast.If) and "_helion_device_check_" in ast.unparse(n)
                for n in ast.walk(graph)
            )
        )
        with self.assertRaisesRegex(helion.exc.TorchOpTracingError, "one element"):
            cpu_bind(guarded, (x, torch.empty_like(x), "shape")).to_code(
                helion.Config(block_sizes=[4])
            )
        with self.assertRaisesRegex(helion.exc.TorchOpTracingError, "str"):
            cpu_bind(guarded, (x, torch.empty_like(x), "argument"))

    def test_unsupported_device_assertion_in_combine(self):
        @helion.kernel()
        def combine(x: torch.Tensor, scan: hl.constexpr, use_result: hl.constexpr):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                values = x[tile]
                if scan:
                    result = hl.associative_scan(_checked_add_combine_msg, values, 0)
                else:
                    result = hl.reduce(_checked_add_combine, values, 0)
                if use_result:
                    out[tile] = result
                else:
                    out[tile] = values
            return out

        for scan in (False, True):
            for use_result in (False, True):
                with (
                    self.subTest(scan=scan, use_result=use_result),
                    self.assertRaisesRegex(
                        helion.exc.BackendUnsupported,
                        r"device assertions in hl\.reduce or hl\.associative_scan combine functions",
                    ),
                ):
                    cpu_bind(combine, (torch.ones(16), scan, use_result))

    def test_printed_combine_rejected_even_when_result_unused(self):
        @helion.kernel()
        def combine(x: torch.Tensor, scan: hl.constexpr, use_result: hl.constexpr):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                values = x[tile]
                if scan:
                    result = hl.associative_scan(_printed_add_combine, values, 0)
                else:
                    result = hl.reduce(_printed_add_combine, values, 0)
                if use_result:
                    out[tile] = result
                else:
                    out[tile] = values
            return out

        for scan in (False, True):
            for use_result in (False, True):
                with (
                    self.subTest(scan=scan, use_result=use_result),
                    self.assertRaises(helion.exc.NotAllowedInHelperFunction),
                ):
                    cpu_bind(combine, (torch.ones(16), scan, use_result))

    def test_combine_respects_inline_asm_purity(self):
        @helion.kernel()
        def combine(x, fn: hl.constexpr, scan: hl.constexpr, use_result: hl.constexpr):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                values = x[tile]
                if scan:
                    result = hl.associative_scan(fn, values, 0)
                else:
                    result = hl.reduce(fn, values, 0)
                if use_result:
                    out[tile] = result
                else:
                    out[tile] = values
            return out

        def bind(scan, is_pure, use_result):
            def add(a, b):
                hl.inline_asm_elementwise(
                    "mov.b32 $0, $1;", "=f,f", [a], torch.float32, is_pure, pack=1
                )
                return a + b

            return cpu_bind(combine, (torch.ones(16), add, scan, use_result))

        for scan in (False, True):
            with self.subTest(scan=scan):
                # The outer result is unused, but the declared effect is not.
                with self.assertRaises(helion.exc.NotAllowedInHelperFunction):
                    bind(scan, is_pure=False, use_result=False)
                # The unused pure asm can disappear from a live addition.
                bound = bind(scan, is_pure=True, use_result=True)
                self.assertNotIn(
                    hl.inline_asm_elementwise,
                    {
                        n.target
                        for info in bound.host_function.device_ir.graphs
                        for n in info.graph.nodes
                    },
                )

    def test_unsupported_void_aten_operation(self):
        @helion.kernel()
        def with_effect(x: torch.Tensor, inplace: hl.constexpr):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                values = x[tile]
                if inplace:
                    torch._foreach_add_([values], 1)
                else:
                    torch.ops.aten._print.default("device marker")
                out[tile] = values
            return out

        for inplace, name in [
            (False, r"_print\.default"),
            (True, r"_foreach_add_\.Scalar"),
        ]:
            with (
                self.subTest(inplace=inplace),
                self.assertRaisesRegex(
                    helion.exc.BackendUnsupported, rf"aten\.{name} in device code"
                ),
            ):
                cpu_bind(with_effect, (torch.ones(16), inplace))

    def test_sparse_index_validation_is_not_discarded(self):
        @helion.kernel(static_shapes=True)
        def validate(crow, col, out):
            for i in hl.grid(1):
                torch.ops.aten._validate_compressed_sparse_indices.default(
                    True, crow, col, 1, 1, 0
                )
                out[i] = 17

        args = (
            torch.zeros(2, dtype=torch.int64),
            torch.empty(0, dtype=torch.int64),
            torch.empty(1, dtype=torch.int64),
        )
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported, r"_validate_compressed_sparse_indices"
        ):
            cpu_bind(validate, args)

    @skipIfNotTriton("requires native Triton assertion lowering")
    def test_assertion_input_orders_later_overwrite(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def prefetch(
            x: torch.Tensor, ids: torch.Tensor, z: torch.Tensor, form: hl.constexpr
        ):
            for t in hl.tile(ids.size(0), block_size=1):
                row = ids[t.begin]
                if form == "message":
                    torch._assert_async(row >= 0, "row")
                else:
                    torch._assert_async(row >= 0)
                if row >= 0:
                    hl.prefetch(x, [row, slice(None)])
            for t in hl.tile(ids.size(0), block_size=16):
                ids[t] = z[t]
            return ids

        ids = torch.arange(32, dtype=torch.int32)
        args = (torch.ones(64, 256), ids, torch.full_like(ids, -1))
        for form in ("default", "message", "decomposed"):
            # CPU has no cross-root pipeline: refusal proves this read
            # orders the overwrite, unlike a hint-only prefetch address.
            with (
                self.subTest(form=form),
                _native_assertions(decompose=form == "decomposed"),
                self.assertRaises(helion.exc.LoopDependencyError),
            ):
                cpu_bind(prefetch, (*args, form))

    @pytest.mark.usefixtures("fake_group")
    @skipIfNotTriton("requires in-band Triton peer polling")
    def test_peer_poll_does_not_cross_assertion(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def ordered(
            symm: torch.Tensor,
            x: torch.Tensor,
            group: hl.ProcessGroupName,
            form: hl.constexpr,
            conditional: hl.constexpr,
        ):
            peers = remote_views(symm, group)
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                symm[t] = x[t]
            for t in hl.tile(x.size(0)):
                first = peers[0][t]
                # The assertion has no data dependency on the first peer wait.
                total = x[t].sum()
                if (total != 0) if conditional else True:
                    if form == "message":
                        torch._assert_async(total >= 0, "first peer")
                    else:
                        torch._assert_async(total >= 0)
                out[t] = first + peers[1][t]
            return out

        x = torch.ones(512)
        group = fake_world(2)
        for form, conditional in itertools.product(
            ("default", "message", "decomposed"), (False, True)
        ):
            with (
                self.subTest(form=form, conditional=conditional),
                _native_assertions(decompose=form == "decomposed"),
                cuda_metadata_trace(),
            ):
                bound = cpu_bind(ordered, (x, x.clone(), group, form, conditional))
                code = bound.to_triton_code()
                self.assertIn(f"backend {form} overload", code)
                graph = ast.parse(code)
                checks = [
                    n.lineno
                    for n in ast.walk(graph)
                    if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "device_assert"
                ]
                waits = [
                    n.lineno
                    for n in ast.walk(graph)
                    if isinstance(n, ast.While)
                    and "inband_stale" in ast.unparse(n.test)
                ]
                self.assertEqual(len(checks), 1)
                boundary = checks[0]
                if conditional:
                    boundary = max(
                        n.lineno
                        for n in ast.walk(graph)
                        if isinstance(n, ast.If)
                        and n.end_lineno is not None
                        and n.lineno < checks[0] <= n.end_lineno
                    )
                self.assertTrue(any(n < boundary for n in waits), waits)
                self.assertTrue(any(n > checks[0] for n in waits), waits)


_skipIfDynamoTracesTheCall = pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"),
    reason="Dynamo traces into the kernel's call",
)


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _checked_ids(x: torch.Tensor, limit: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        ids = x[tile]
        torch._assert_async(torch.all(ids < limit), "id out of range")
        out[tile] = ids + 1
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _tuned_checked_ids(x: torch.Tensor, limit: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        ids = x[tile]
        torch._assert_async(torch.all(ids < limit), "id out of range")
        out[tile] = ids + 1
    return out


@helion.kernel(
    backend="triton",
    static_shapes=True,
    configs=[
        helion.Config(block_sizes=[32], added=2),
        helion.Config(block_sizes=[16], added=2),
    ],
)
def _checked_ids_of_two_configs(x: torch.Tensor, limit: int) -> torch.Tensor:
    """The default config, which no one gave, would add 1."""
    added = hl.register_tunable("added", helion.autotuner.EnumFragment((1, 2, 3)))
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        ids = x[tile]
        torch._assert_async(torch.all(ids < limit), "id out of range")
        out[tile] = ids + added
    return out


def _directly(x: torch.Tensor) -> None:
    _checked_ids(x, 63)


def _in_a_compiled_function(x: torch.Tensor) -> None:
    def fn(x: torch.Tensor) -> torch.Tensor:
        _checked_ids(x, 63)  # nothing reads the result
        _only_checks(x)  # with another message, in the same module
        return x + 1

    torch.compile(fn, backend="inductor", fullgraph=True)(x)


def _compiled_one_hot(x: torch.Tensor, classes: int) -> torch.Tensor:
    from helion.inductor import config as inductor_config
    from helion.inductor import dynamo_backend

    with inductor_config.patch(backend="triton"):
        return torch.compile(
            lambda x: F.one_hot(x, classes), backend=dynamo_backend, fullgraph=True
        )(x)


def _searches_in_a_process() -> bool:
    if not requires_torch_version("2.16"):
        return False
    from helion.inductor import config as inductor_config

    return inductor_config.tune_in_subprocess


def _in_a_search(x: torch.Tensor) -> None:
    _compiled_one_hot(x, 63)


def _search_again(x: torch.Tensor) -> None:
    """Behind ``_in_a_search``, which ended a process of its own."""
    from helion.inductor import tuner

    assert tuner._process is not None
    ended = tuner._process.popen
    assert ended is not None
    assert torch.equal(_compiled_one_hot(x, 64), F.one_hot(x, 64))
    torch.cuda.synchronize()
    assert tuner._process.popen not in (None, ended)


@pytest.mark.cuda
@pytest.mark.slow
@skipIfNotCUDA()
@skipIfNotTriton("Triton's own assertion")
@skipIfRefEager("PyTorch makes the check there")
@pytest.mark.parametrize(
    ("run", "message", "printed"),
    [
        (_directly, "id out of range", ["stopped"]),
        pytest.param(
            _in_a_compiled_function,
            "id out of range",
            ["stopped"],
            marks=_skipIfDynamoTracesTheCall,
        ),
        pytest.param(
            _in_a_search,
            "one_hot: Class values must be smaller",
            ["stopped", "searched again"],
            marks=pytest.mark.skipif(
                not _searches_in_a_process(),
                reason="helion.inductor starts no tuner process here",
            ),
        ),
    ],
)
# Above the child's: ``.github/workflows/test.yml`` gives a test 60 seconds.
@pytest.mark.timeout(180)
def test_a_false_check_stops_a_triton_kernel(
    run: object, message: str, printed: list[str]
) -> None:
    # In a process of its own, whose CUDA context is lost, and without TRITON_DEBUG.
    env = {name: value for name, value in os.environ.items() if name != "TRITON_DEBUG"}
    env.pop("HELION_FORCE_AUTOTUNE", None)
    env["HELION_SKIP_CACHE"] = "1"
    # A short search of the kernel of ``_in_a_search``.
    env["HELION_AUTOTUNE_EFFORT"] = "quick"
    env["HELION_AUTOTUNE_MAX_GENERATIONS"] = "1"
    child = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--check", run.__name__],
        capture_output=True,
        text=True,
        timeout=170,
        check=False,
        env=env,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    lines = child.stdout.splitlines()
    assert [line for line in lines if line in ("stopped", "searched again")] == printed
    assert f"Assertion `{message}" in child.stderr


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfNotTriton("Triton's own assertion")
@skipIfRefEager("PyTorch makes the check there")
@_skipIfDynamoTracesTheCall
def test_a_compiled_function_finds_no_config_on_inputs_that_a_check_refuses() -> None:
    # A search would launch the kernel on zeros, which are not below 0.
    x = -1 - torch.arange(64, device=DEVICE)
    for kernel, added in ((_tuned_checked_ids, 1), (_checked_ids_of_two_configs, 2)):
        fn = torch.compile(
            lambda x, kernel=kernel: kernel(x, 0) * 2,
            backend="inductor",
            fullgraph=True,
        )
        assert torch.equal(fn(x), (x + added) * 2)
        torch.cuda.synchronize()


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfNotTriton("Triton's own assertion")
@skipIfRefEager("PyTorch makes the check there")
@_skipIfDynamoTracesTheCall
@pytest.mark.parametrize("fused", [False, True])
def test_a_compiled_function_takes_what_the_filter_leaves_or_a_call_selected(
    fused: bool,
) -> None:
    def leaves_the_second(config: helion.Config) -> helion.Config | None:
        if config["block_sizes"] == [32]:
            return None
        return helion.Config(**{**config.config, "added": 3})

    x = torch.arange(64, device=DEVICE)
    kernel = helion.kernel(
        _checked_ids_of_two_configs.fn,
        backend="triton",
        static_shapes=True,
        configs=_checked_ids_of_two_configs.configs,
        autotune_config_filter=leaves_the_second,
        torch_compile_fusion=fused,
        autotune_with_torch_compile_fusion=True,
    )

    def fn(x: torch.Tensor) -> torch.Tensor:
        return kernel(x, 64) * 2

    # The second function has the binding of the first one.
    selected = helion.Config(block_sizes=[16], added=1)
    for added in (3, 1):
        if added == 1:
            kernel.bind((x, 64)).set_config(selected)
        torch._dynamo.reset()
        # Inductor's cache would give the second function the first one's code.
        with fresh_cache():
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            assert torch.equal(compiled(x), (x + added) * 2)
        torch.cuda.synchronize()


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfNotTriton("Triton's own assertion")
@skipIfRefEager("PyTorch makes the check there")
@_skipIfDynamoTracesTheCall
def test_a_compiled_function_takes_the_config_of_an_earlier_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HELION_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("HELION_SKIP_CACHE", raising=False)
    monkeypatch.delenv("HELION_FORCE_AUTOTUNE", raising=False)
    x = torch.arange(64, device=DEVICE)
    # Without given configs. The default adds 1.
    kernel = helion.kernel(
        _checked_ids_of_two_configs.fn,
        backend="triton",
        static_shapes=True,
        autotune_effort="quick",
        autotune_cache="LocalAutotuneCache",
    )

    def fn(x: torch.Tensor) -> torch.Tensor:
        return kernel(x, 64) * 2

    for added in (1, 2):
        kernel.reset()
        torch._dynamo.reset()
        if added == 2:
            bound = kernel.bind((x, 64))
            autotuner = bound.settings.autotuner_fn(bound, (x, 64))
            assert isinstance(autotuner, AutotuneCacheBase)
            autotuner.put(helion.Config(block_sizes=[16], added=2))
        with fresh_cache():
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            if added == 1:
                with monkeypatch.context() as patched:
                    patched.setenv("HELION_ASSERT_CACHE_HIT", "1")
                    with pytest.raises(Exception, match="CacheAssertionError"):
                        compiled(x)
                compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            assert torch.equal(compiled(x), (x + added) * 2)
        torch.cuda.synchronize()


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfNotTriton("Triton's own assertion")
@skipIfRefEager("PyTorch makes the check there")
@_skipIfDynamoTracesTheCall
@pytest.mark.parametrize("mode", ["evaluate", "collect"])
def test_a_compiled_function_takes_the_shipped_config_of_an_aot_kernel(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HELION_AOT_MODE", mode)
    monkeypatch.delenv("HELION_SKIP_CACHE", raising=False)
    monkeypatch.delenv("HELION_FORCE_AUTOTUNE", raising=False)
    name = _checked_ids_of_two_configs.fn.__name__
    (tmp_path / f"heuristic_{name}.py").write_text(
        f"def autotune_{name}(x, limit):\n"
        "    return {'block_sizes': [16], 'added': 3}\n"
    )

    def inputs() -> list[tuple[torch.Tensor, int]]:
        raise AssertionError("the workflow launches the kernel")

    kernel = helion.aot_kernel(
        _checked_ids_of_two_configs.fn,
        backend="triton",
        collect_fn=inputs,
        autotune_effort="quick",
    )
    x = torch.arange(64, device=DEVICE)
    with fresh_cache():
        compiled = torch.compile(
            lambda x: kernel(x, 64) * 2, backend="inductor", fullgraph=True
        )
        # The collect mode takes no shipped config, and tunes no checked kernel here.
        added = 3 if mode == "evaluate" else 1
        assert torch.equal(compiled(x), (x + added) * 2)
    torch.cuda.synchronize()


def _check_assertion(run: object) -> None:
    x = torch.arange(64, device=DEVICE)
    assert torch.equal(_checked_ids(x, 64), x + 1)
    torch.cuda.synchronize()
    try:
        run(x)
        torch.cuda.synchronize()
    except Exception as error:
        # A search has it as the cause of its own error.
        text = "".join(traceback.format_exception(error))
        assert "device-side assert" in text, text
        print("stopped", flush=True)
    if run is _in_a_search:
        _search_again(x)
        print("searched again", flush=True)


if __name__ == "__main__" and sys.argv[1:2] == ["--check"]:
    _check_assertion(globals()[sys.argv[2]])
    # The interpreter's own cleanup would report the lost context again.
    sys.stderr.flush()
    os._exit(0)
