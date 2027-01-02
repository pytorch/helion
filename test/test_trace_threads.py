"""What a thread sees while another one traces a kernel, and the other way round."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import pickle
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch
import weakref

import pytest
import torch
from torch._dynamo.convert_frame import compile_lock
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import traceback as fx_traceback
from torch.fx.experimental import symbolic_shapes
from torch.fx.experimental.proxy_tensor import make_fx

import helion
from helion._compiler import device_ir
from helion._compiler import symbolic_method_checks
from helion._compiler.cute.selection import selection_coarse
from helion._compiler.cute.selection import selection_network
from helion._compiler.inductor_lowering import dummy_gm
from helion._compiler.source_location import SourceLocation
from helion._compiler.source_location import nodes_have_locations
from helion._compiler.symbolic_method_checks import replaced_in_this_thread
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only
_traces = skipIfRefEagerMark("reference mode traces no kernel")


@helion.kernel(autotune_effort="none")
def _product(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(1)], dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        scaled = x[row, :] * 2
        out[row, :] = torch.matmul(scaled, y[:, :]) + scaled.matmul(y[:, :])
    return out


def _traced(at_each_node: Callable[[], None]) -> list[tuple[object, ...]]:
    """The nodes of ``_product``.  Another thread runs ``at_each_node`` before each."""
    made = torch.fx.proxy.TracerBase.create_node
    pool = ThreadPoolExecutor(1)
    steps = []

    def create_node(*args: Any, **kwargs: Any) -> torch.fx.Node:
        if fx_traceback.has_preserved_node_meta():
            steps.append(pool.submit(at_each_node).result())
        return made(*args, **kwargs)

    with pool, patch.object(torch.fx.proxy.TracerBase, "create_node", create_node):
        bound = cpu_bind(_product, (torch.ones(48, 32), torch.ones(32, 64)))
    assert steps
    assert bound.host_function is not None
    return [
        (node.name, node.meta.get("location"), node.meta.get("stack_trace"))
        for graph in bound.host_function.device_ir.graphs
        for node in graph.graph.nodes
    ]


@_traces
def test_pytorch_runs_beside_a_trace() -> None:
    """These raised ``NotImplementedError: torch.matmul with .. is not supported in
    Helion kernel``."""
    a, b = torch.ones(2, 3, 4, 5), torch.ones(2, 3, 5, 4)

    def run() -> None:
        for product in (
            torch.matmul(a, b),
            a.matmul(b),
            torch.matmul(a[0, 0], torch.ones(5)),
            torch.matmul(a[0, 0], b[0, 0], out=torch.empty(4, 4)),
        ):
            assert product.eq(5).all()

    # The kernel's own two products, the function's and the method's, are Helion's.
    names = ("torch_matmul_replacement", "tensor_matmul_replacement")
    with (
        patch.object(
            device_ir, names[0], wraps=getattr(device_ir, names[0])
        ) as function,
        patch.object(device_ir, names[1], wraps=getattr(device_ir, names[1])) as method,
    ):
        _traced(run)
    assert [function.call_count, method.call_count] == [1, 1]


@_traces
def test_a_node_has_the_location_of_its_own_kernel() -> None:
    """Code generation in another thread enters and leaves locations meanwhile.  A node had
    none then, and the trace raised ``KeyError: 'location'``, or it had the other one."""
    other = SourceLocation(1, 0, 1, 4, "another_kernel", __file__)

    def enter_and_leave() -> None:
        with other:
            pass

    expected = _traced(lambda: None)
    lines = {trace.splitlines()[-1].strip() for _, _, trace in expected if trace}
    assert lines == {
        "scaled = x[row, :] * 2",
        "out[row, :] = torch.matmul(scaled, y[:, :]) + scaled.matmul(y[:, :])",
    }
    for name, location, trace in expected:
        # (``make_fx`` takes the trace off the output.)
        assert name == "output" or f"line {location.lineno}, in _product" in trace
    assert _traced(enter_and_leave) == expected
    assert _traced(other.__enter__) == expected


def test_a_node_that_no_line_stands_for_has_no_location() -> None:
    """Also not that of a trace around this one."""
    with compile_lock, fx_traceback.preserve_node_meta():
        fx_traceback.set_stack_trace(["of an outer trace"])
        with nodes_have_locations():
            graph = make_fx(lambda x: x + 1)(torch.ones(2)).graph
    for node in graph.nodes:
        assert node.meta.keys().isdisjoint({"location", "stack_trace"})


def test_a_guard_names_the_caller_of_a_replaced_function() -> None:
    """Else the comparison of a tunable in a helper reads as one of the compiler."""
    symbolic_shapes.uninteresting_files().discard(symbolic_method_checks.__file__)
    shapes = symbolic_shapes.ShapeEnv()
    size = FakeTensorMode(shape_env=shapes).from_tensor(torch.ones(5)).size(0)
    with replaced_in_this_thread(torch.SymInt, "__int__", torch.SymInt.__int__):
        assert int(size) == 5
    assert shapes.guards[-1].sloc.framework_loc.filename == __file__


def test_the_graph_without_a_node_is_made_without_a_trace() -> None:
    """That of FX replaces ``nn.Module.__call__`` for each thread."""
    with patch.object(torch.fx.Tracer, "trace", side_effect=AssertionError):
        module = dummy_gm.__wrapped__()
    assert [(node.op, node.args) for node in module.graph.nodes] == [
        ("output", (None,))
    ]


@_traces
def test_a_function_that_was_taken_during_a_trace_stays_pytorchs() -> None:
    """Such as by a module that another thread imports then: ``from torch import matmul``."""
    taken = []
    _traced(lambda: taken.append((torch.matmul, copy.deepcopy(torch.matmul))))
    function, copied = taken[0]
    assert copied is pickle.loads(pickle.dumps(function)) is torch.matmul
    assert function.__name__ == "matmul"
    a, b = torch.ones(2, 3, 4, 5), torch.ones(2, 3, 5, 4)
    # (A builtin function does not bind to an instance.)
    of_a_class = type("_Operations", (), {"matmul": function})().matmul
    compiled = torch.compile(
        lambda a, b: function(a, b), backend="eager", fullgraph=True
    )
    for matmul in (function, of_a_class, compiled):
        assert matmul(a, b).eq(5).all()


def test_a_kept_method_takes_what_the_method_takes() -> None:
    """Also an argument that is called ``self``.  It keeps nothing of the trace."""
    state = _Number()
    gone = weakref.ref(state)
    with (
        replaced_in_this_thread(_Number, "__int__", lambda _, state=state: 2),
        replaced_in_this_thread(_Number, "__int__", lambda _, state=state: 3),
    ):
        kept = _Number.__int__
    del state
    gc.collect()
    assert gone() is None
    number = _Number()
    assert kept(self=number) == kept.__get__(number)() == 1


def test_a_kept_builtin_function_does_not_bind() -> None:
    """Also behind two replacements, where the inner one takes the place of the outer."""
    owner = SimpleNamespace(size=len)
    with (
        replaced_in_this_thread(owner, "size", lambda _: 2),
        replaced_in_this_thread(owner, "size", lambda _: 3),
    ):
        kept = owner.size
    assert type("_Operations", (), {"size": kept})().size("a word") == 6
    assert copy.copy(kept) is copy.deepcopy(kept) is len


def test_a_function_has_a_pickle_while_it_is_replaced() -> None:
    """By its name, as ever.  It is also one of the function that was there, once the
    replacement is over."""
    create_node = torch.fx.proxy.TracerBase.create_node
    with nodes_have_locations():
        kept = torch.fx.proxy.TracerBase.create_node
        assert kept is not create_node
        pickled = pickle.dumps(kept)
        assert pickle.loads(pickled) is copy.copy(kept) is kept
    for each in (pickled, pickle.dumps(kept)):
        assert pickle.loads(each) is create_node


def test_no_other_trace_runs_beside_a_replacement() -> None:
    """It would put back what this one replaced."""
    with replaced_in_this_thread(_Number, "__int__", lambda _: 2):
        assert compile_lock._is_owned()  # pyrefly: ignore[missing-attribute]


class _Number:
    def __int__(self) -> int:
        return 1


def test_a_replacement_holds_in_its_thread_and_block() -> None:
    number = _Number()
    with ThreadPoolExecutor(1) as pool:
        with replaced_in_this_thread(_Number, "__int__", lambda _: 2):
            kept = _Number.__int__
            with replaced_in_this_thread(_Number, "__int__", lambda _: 3):
                assert int(number) == 3
                assert pool.submit(int, number).result() == 1
            assert int(number) == kept(number) == 2
            assert pool.submit(int, number).result() == 1
        assert int(number) == kept(number) == 1
        with (
            pytest.raises(ZeroDivisionError),
            replaced_in_this_thread(_Number, "__int__", lambda _: 1 // 0),
        ):
            kept = _Number.__int__
            int(number)
        assert int(number) == kept(number) == 1


def _largest(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.maximum(a, b) + 0 * a


@helion.kernel(autotune_effort="none")
def _helpers(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out, sums = x.new_empty([x.size(0)]), torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        out[row] = hl.reduce(_largest, x[row, :], dim=-1)
        sums[row, :] = hl.associative_scan(_largest, x[row, :], dim=-1)
    return out, sums


@_traces
@skipUnlessBackends(["triton", "cute"])
def test_code_generation_writes_to_the_metadata_of_fx_under_the_lock() -> None:
    """A trace in another thread would give its nodes what an interpreter has there."""
    entered = fx_traceback.set_current_meta
    held = []

    def set_current_meta(*args: Any, **kwargs: Any) -> object:
        held.append(compile_lock._is_owned())  # pyrefly: ignore[missing-attribute]
        return entered(*args, **kwargs)

    bound = cpu_bind(_helpers, (torch.ones(48, 32),))
    with patch.object(fx_traceback, "set_current_meta", set_current_meta):
        bound.to_code(bound.config_spec.default_config())
    assert held
    assert all(held)


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("coarse", [False, True])
def test_a_selection_network_is_traced_under_the_lock(coarse: bool) -> None:
    """FX keeps one patcher for the process, which two traces at once break."""
    module = selection_coarse if coarse else selection_network
    made = module.make_fx
    held = []

    def make_fx(*args: Any, **kwargs: Any) -> object:
        held.append(compile_lock._is_owned())  # pyrefly: ignore[missing-attribute]
        return made(*args, **kwargs)

    with patch.object(module, "make_fx", make_fx):
        # (Not by the cache of an earlier test.)
        if coarse:
            selection_coarse.trace_coarse_rank_selection.__wrapped__(
                4, 4, 4, torch.int32, "compact", "balanced", 4, 1, 4
            )
        else:
            selection_network.trace_selection_network.__wrapped__(4, 4, 4, torch.int32)
    assert held == [True]
