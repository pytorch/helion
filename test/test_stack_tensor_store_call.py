"""``hl.store`` through a stack tensor: what the call takes.

``hl.store(tensors, index, value, extra_mask=...)`` is the spelling of a
store through a stack tensor (``hl.stacktensor_like``) under an
``extra_mask``.  Of its value the call takes what ``tensors[index] = value``
takes, a tensor of the stack's rank or a number, and fails as the subscript
form does otherwise: it adds the mask and nothing else.  The rank is the one
the subscript form's rule counts (``StackTensorType.propagate_setitem``), so
the two spellings take the same value at every index.

A backend takes the call where its ``takes_stack_tensor_store_calls`` says
so, which is CuTe alone.  Under every other backend the call ends as it did
before any backend took it, in ``NotInsideKernel`` while the kernel's types
are propagated, and the subscript form is the spelling of a store without a
mask: the last test holds both under Triton.  A kernel that ``torch.compile``
captures is refused the call by name, in every spelling of its arguments,
where it ended in the same ``NotInsideKernel``.  Under every backend a kernel
whose only effects are stores through a stack tensor by the subscript is
captured, and runs wherever the captured graph runs as it is; it is refused
by name where a ``torch.compile`` backend makes that graph functional, the
step after which an AOT backend removes a call that declares no effect.  The
refusal of the call and the capture's record of such a kernel read the
kernel's own source: a function outside the kernel binds no store through a
stack tensor.

Every case binds on the CPU and stops there: the tests hold what the call's
type rule takes, the subscript form's values at the subscript form's indices.
Which kernel with a store under an ``extra_mask`` CuTe then compiles is the
question of its list of forms (``test/test_cute_second_reads.py``), and the
list is shorter than the rule.
"""

from __future__ import annotations

import pytest
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.exc import BackendCompilerFailed
from torch._functorch.aot_autograd import make_boxed_func

import helion
from helion import exc
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler._dynamo.variables import _HOST_SEMANTIC_FINGERPRINT
from helion._compiler._dynamo.variables import _HOST_SEMANTIC_INPUT_NORMALIZATION
from helion._compiler._dynamo.variables import _REQUIRES_ISOLATED_LOWERING
from helion._compiler._dynamo.variables import _STACK_TENSOR_STORES_ALONE
from helion._compiler._dynamo.variables import infer_output_spec
from helion._compiler._dynamo.variables import torch_compile_captures_kernel_hop
from helion._testing import _get_backend
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import patch_target_facts
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton", "cute"]),
    skipIfRefEagerMark("ref eager mode propagates no types"),
]

# The tests of what the call takes run where the backend takes it.
_takes_the_call = skipUnlessBackends(["cute"])


def _a_backend_is_handed_the_call() -> bool:
    """Whether ``torch.compile`` hands its backend a graph that holds the
    kernel's call.  The capture has to take the call as it stands, not trace
    the launch, and a build without Helion's Inductor template lowering
    refuses to capture a kernel whose launch it cannot trace before any graph
    exists."""
    return (
        torch_compile_captures_kernel_hop(_get_backend())
        and supports_torch_compile_template_lowering()
    )


@helion.kernel(autotune_effort="none")
def _store(
    dev_ptrs: torch.Tensor,
    example: torch.Tensor,
    x: torch.Tensor,
    spelling: hl.constexpr,
    value: hl.constexpr,
) -> None:
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        if spelling == "call":
            if value == "of the stack's rank":
                hl.store(tensors, [tile], x[tile][None, :])
            elif value == "of the tile's rank":
                hl.store(tensors, [tile], x[tile])
            else:
                hl.store(tensors, [tile], 7.0)
        else:
            if value == "of the stack's rank":
                tensors[tile] = x[tile][None, :]
            elif value == "of the tile's rank":
                tensors[tile] = x[tile]
            else:
                tensors[tile] = 7.0


def _bind(spelling: str, value: str) -> None:
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    cpu_bind(_store, (*args, spelling, value))


@_takes_the_call
@pytest.mark.parametrize("spelling", ["call", "subscript"])
@pytest.mark.parametrize("value", ["of the stack's rank", "a number"])
def test_the_call_takes_the_values_the_subscript_form_takes(
    spelling: str, value: str
) -> None:
    _bind(spelling, value)


@_takes_the_call
def test_the_call_refuses_a_value_of_another_rank_as_the_subscript_form_does() -> None:
    messages = []
    for spelling in ("call", "subscript"):
        with pytest.raises(exc.RankMismatch) as raised:
            _bind(spelling, "of the tile's rank")
        messages.append(str(raised.value).split("While processing")[0].strip())
    assert messages[0] == messages[1]
    assert messages[0].startswith("Expected ndim=2, but got ndim=1 (LHS shape: (")
    assert "You have too few indices" in messages[0]


@helion.kernel(autotune_effort="none")
def _store_at_a_block_size(
    dev_ptrs: torch.Tensor,
    example: torch.Tensor,
    values: torch.Tensor,
    spelling: hl.constexpr,
    value: hl.constexpr,
) -> None:
    # ``tile.block_size`` is a number to the subscript form's rule: the index
    # takes no dim, and the store takes a value of the pointer table's rank.
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        if spelling == "call under a mask":
            hl.store(
                tensors, [tile.block_size], values[:, 0], extra_mask=values[:, 1] > 0
            )
        elif spelling == "call":
            if value == "of the table's rank":
                hl.store(tensors, [tile.block_size], values[:, 0])
            else:
                hl.store(tensors, [tile.block_size], values[:, :])
        else:
            if value == "of the table's rank":
                tensors[tile.block_size] = values[:, 0]
            else:
                tensors[tile.block_size] = values[:, :]


def _bind_at_a_block_size(spelling: str, value: str) -> None:
    pointers = torch.zeros(3, dtype=torch.uint64)
    args = (pointers, torch.zeros(8), torch.zeros(3, 4))
    cpu_bind(_store_at_a_block_size, (*args, spelling, value))


@_takes_the_call
@pytest.mark.parametrize("spelling", ["call", "subscript"])
def test_an_index_the_rule_counts_as_a_number_takes_no_dim(spelling: str) -> None:
    """The subscript form bound before the call took a stack tensor; where
    the device IR is traced, such an index looks like its tile."""
    _bind_at_a_block_size(spelling, "of the table's rank")


@_takes_the_call
def test_both_spellings_refuse_another_rank_at_such_an_index() -> None:
    messages = []
    for spelling in ("call", "subscript"):
        with pytest.raises(exc.RankMismatch) as raised:
            _bind_at_a_block_size(spelling, "of one dim more")
        messages.append(str(raised.value).split("While processing")[0].strip())
    assert messages[0] == messages[1]
    assert messages[0].startswith("Expected ndim=1, but got ndim=2 (LHS shape: (")


@_takes_the_call
def test_a_call_under_a_mask_refuses_a_block_size_as_its_index() -> None:
    """The subscript form with such an index bound before, and its store is
    the tile's; a store under a mask has no such form to keep, and is not
    let into the two readings of one index."""
    with pytest.raises(exc.TypeInferenceError, match="no tile's block size as an"):
        _bind_at_a_block_size("call under a mask", "of the table's rank")


@helion.kernel(autotune_effort="none")
def _store_at_a_coordinate(
    dev_ptrs: torch.Tensor, example: torch.Tensor, index: hl.constexpr
) -> None:
    # A grid index, a tile's begin and a tile's id are coordinates to the
    # subscript form's rule and where the device IR is traced alike: each
    # takes a dim of the stack away.
    for i in hl.grid(example.size(0)):
        for tile in hl.tile(example.size(1), block_size=4):
            tensors = hl.stacktensor_like(example, dev_ptrs[:])
            if index == "a grid index":
                hl.store(tensors, [i, tile], 7.0, extra_mask=tile.index < 2)
            elif index == "a tile's begin":
                hl.store(tensors, [tile.begin, tile], 7.0, extra_mask=tile.index < 2)
            else:
                hl.store(tensors, [tile.id, tile], 7.0, extra_mask=tile.index < 2)


@_takes_the_call
@pytest.mark.parametrize("index", ["a grid index", "a tile's begin", "a tile's id"])
def test_a_call_under_a_mask_takes_a_coordinate_as_its_index(index: str) -> None:
    """Only a tile's block size has the two readings: a store under a mask
    takes every other index the subscript form takes."""
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8, 8))
    cpu_bind(_store_at_a_coordinate, (*args, index))


@helion.kernel(autotune_effort="none")
def _store_unpacked(
    dev_ptrs: torch.Tensor,
    example: torch.Tensor,
    x: torch.Tensor,
    spelling: hl.constexpr,
) -> None:
    # Type propagation expands a starred sequence and a ``**`` dict before the
    # call's rule sees its arguments, a second name of ``hl.store`` is the
    # same callee, and a function of the kernel is typed with the kernel:
    # each of these is ``hl.store`` on a stack tensor.
    put = hl.store

    def put_through(tensors: object, tile: object, value: object) -> None:
        hl.store(tensors, [tile], value)

    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        if spelling == "a starred tuple":
            hl.store(*(tensors, [tile], x[tile][None, :]))
        elif spelling == "a starred tuple and a mask":
            hl.store(*(tensors, [tile], x[tile][None, :]), extra_mask=tile.index < 2)
        elif spelling == "a second name of the call":
            put(tensors, [tile], x[tile][None, :])
        elif spelling == "a function of the kernel":
            put_through(tensors, tile, x[tile][None, :])
        else:
            arguments = {"tensor": tensors, "index": [tile], "value": x[tile][None, :]}
            hl.store(**arguments)


@_takes_the_call
def test_a_capture_refuses_the_call_by_name() -> None:
    """``torch.compile`` captures a kernel by the values it returns and the
    params it writes in place.  A store through a stack tensor is neither, so
    the capture refuses the call by name, with a mask and without one, where
    it ended in ``NotInsideKernel`` before a backend took the call.  It reads
    the call's ``tensor`` argument as the callee receives it: out of a
    starred tuple and out of a ``**`` dict too, under a second name of the
    call and in a function of the kernel."""
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    masked = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8, 8), "a grid index")
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        for kernel, call in (
            (_store, (*args, "call", "of the stack's rank")),
            (_store_at_a_coordinate, masked),
            (_store_unpacked, (*args, "a starred tuple")),
            (_store_unpacked, (*args, "a starred tuple and a mask")),
            (_store_unpacked, (*args, "a second name of the call")),
            (_store_unpacked, (*args, "a function of the kernel")),
            (_store_unpacked, (*args, "a dict of keywords")),
        ):
            with pytest.raises(
                RuntimeError,
                match="hl.store on a stack tensor is not supported with torch.compile",
            ):
                infer_output_spec(kernel, call)


@helion.kernel(autotune_effort="none")
def _store_and_write(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> None:
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile] = x[tile][None, :]
        out[tile] = x[tile]


@helion.kernel(autotune_effort="none")
def _store_and_return(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile] = x[tile][None, :]
        out[tile] = x[tile]
    return out


@helion.kernel(autotune_effort="none")
def _store_in_a_function_of_the_kernel(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> None:
    def put_through(tensors: object, tile: object, value: object) -> None:
        tensors[tile] = value

    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        put_through(tensors, tile, x[tile][None, :])


@helion.kernel(autotune_effort="none")
def _store_and_return_a_number(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> int:
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile] = x[tile][None, :]
    return 7


@helion.kernel(autotune_effort="none")
def _store_beside_a_store_by_keyword(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> None:
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile] = x[tile][None, :]
        hl.store(tensor=out, index=[tile], value=x[tile])


# What main's capture records of a kernel that returns nothing; of one that
# returns a value it records "direct_aliases" too.
_A_RESULTLESS_SPEC = {
    "leaf_specs",
    "tree_spec_str",
    "mutated_inputs",
    _HOST_SEMANTIC_FINGERPRINT,
    _HOST_SEMANTIC_INPUT_NORMALIZATION,
    _REQUIRES_ISOLATED_LOWERING,
}


def test_a_capture_marks_a_kernel_of_subscript_stores_alone() -> None:
    """The subscript form, under every backend: of a kernel that returns no
    tensor and of which it records no param as written the capture declares
    no effect.  The captured call runs the kernel as long as the graph holds
    it, so the capture takes the kernel and its spec says that nothing would
    keep the call: of a kernel that returns nothing, of one whose store
    stands in a function of the kernel, and of one that returns a number,
    which is a constant of the capture.  The last kernel does write a param,
    by a store that passes its tensor by keyword, which main's record of
    written params does not hold (KNOWN_GAPS.md,
    torch-compile-drops-keyword-stores): the capture finds no write of it
    either.  The mark is the one thing added to what main records."""
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        for kernel, call, returns in (
            (_store, (*args, "subscript", "of the stack's rank"), False),
            (_store_in_a_function_of_the_kernel, args, False),
            (_store_and_return_a_number, args, True),
            (_store_beside_a_store_by_keyword, (*args, torch.zeros(8)), False),
        ):
            spec = infer_output_spec(kernel, call)
            assert spec[_STACK_TENSOR_STORES_ALONE] is True
            assert spec["mutated_inputs"] == []
            assert set(spec) == (
                _A_RESULTLESS_SPEC
                | {_STACK_TENSOR_STORES_ALONE}
                | ({"direct_aliases"} if returns else set())
            )


def test_a_capture_keeps_a_subscript_store_beside_another_effect() -> None:
    """A kernel that also writes a param, or returns a tensor, is captured as
    it was, by that effect alone, and its spec holds what main records and
    nothing more.  Nothing of the capture says whether the caller uses a
    returned value: where it drops the value, an AOT backend removes the
    kernel's call from the compiled function (KNOWN_GAPS.md,
    torch-compile-drops-stack-tensor-stores)."""
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        written = infer_output_spec(_store_and_write, (*args, torch.zeros(8)))
        returned = infer_output_spec(_store_and_return, args)
    assert written["leaf_specs"] == []
    assert written["mutated_inputs"] == ["out"]
    assert set(written) == _A_RESULTLESS_SPEC
    assert [leaf["type"] for leaf in returned["leaf_specs"]] == ["tensor"]
    assert returned["mutated_inputs"] == []
    assert set(returned) == _A_RESULTLESS_SPEC | {"direct_aliases"}


def _a_function_that_calls(kernel: object) -> object:
    def step(dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor) -> None:
        kernel(dev_ptrs, example, x)

    return step


@pytest.mark.parametrize(
    "kernel",
    [_store_in_a_function_of_the_kernel, _store_and_return_a_number],
    ids=["returns nothing", "returns a number"],
)
def test_such_a_kernel_is_refused_where_the_graph_is_made_functional(
    kernel: object,
) -> None:
    """Where the call of such a kernel would be lost.  ``torch.compile`` hands
    the captured graph to its backend with the kernel's call in it, and a
    backend that runs the graph as it is runs the kernel.  A backend that
    makes the graph functional replaces the call by one that declares what
    the capture recorded, nothing, which no later pass has to keep and which
    aot_eager and Inductor remove: that step refuses the kernel by name, and
    the capture does not."""
    if not _a_backend_is_handed_the_call():
        pytest.skip("this build hands a backend no graph with the kernel's call")
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    handed_over: list[list[str]] = []

    def takes_the_graph(graph: torch.fx.GraphModule, example_inputs: object) -> object:
        handed_over.append(
            [
                str(node.target)
                for node in graph.graph.nodes
                if node.op == "call_function"
            ]
        )
        return lambda *inputs: ()

    step = _a_function_that_calls(kernel)
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        torch._dynamo.reset()
        torch.compile(step, backend=takes_the_graph, fullgraph=True)(*args)
        assert handed_over == [["helion_kernel_wrapper_mutation"]]
        torch._dynamo.reset()
        with pytest.raises(
            BackendCompilerFailed,
            match=(
                "stores through a stack tensor, returns no tensor and has no "
                "argument that the capture records as written in place is not "
                "supported with torch.compile where the backend makes the "
                "captured graph functional"
            ),
        ):
            torch.compile(step, backend="aot_eager", fullgraph=True)(*args)
    torch._dynamo.reset()


def _the_calls_a_functional_graph_keeps(
    step: object, args: tuple[object, ...]
) -> list[str]:
    """The kernel calls in the graph that an AOT backend's forward compiler
    is handed for ``step``.  The compiler compiles nothing, and what it
    returns runs no graph."""
    handed_over: list[list[str]] = []

    def forward_compiler(graph: torch.fx.GraphModule, example_inputs: object) -> object:
        handed_over.append(
            [
                str(node.target)
                for node in graph.graph.nodes
                if "helion" in str(node.target)
            ]
        )
        (results,) = next(
            node for node in graph.graph.nodes if node.op == "output"
        ).args
        return make_boxed_func(lambda *inputs: [torch.zeros(()) for _ in results])

    torch._dynamo.reset()
    backend = aot_autograd(fw_compiler=forward_compiler)
    torch.compile(step, backend=backend, fullgraph=True)(*args)
    torch._dynamo.reset()
    (calls,) = handed_over
    return calls


def _drops_the_returned_tensor(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> None:
    _store_and_return(dev_ptrs, example, x)


def _discards_the_written_tensor(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> None:
    _store_and_write(dev_ptrs, example, x, torch.empty_like(x))


def _returns_the_written_tensor(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    _store_and_write(dev_ptrs, example, x, out)
    return out


def test_a_functional_graph_drops_a_store_beside_an_unused_effect() -> None:
    """KNOWN_GAPS.md, torch-compile-drops-stack-tensor-stores: an AOT backend,
    which makes the captured graph functional and removes dead calls, keeps
    the kernel's call for what the capture declares.  Where the function
    drops the tensor that the kernel returns, or gives for the written param
    a tensor that it makes and never reads, the graph that the backend
    compiles holds no call of the kernel, and the store through the stack
    tensor goes with it.  Where the function returns the written tensor, the
    call is there."""
    if not _a_backend_is_handed_the_call():
        pytest.skip("this build hands a backend no graph with the kernel's call")
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        dropped = _the_calls_a_functional_graph_keeps(_drops_the_returned_tensor, args)
        discarded = _the_calls_a_functional_graph_keeps(
            _discards_the_written_tensor, args
        )
        returned = _the_calls_a_functional_graph_keeps(
            _returns_the_written_tensor, args
        )
    assert dropped == []
    assert discarded == []
    assert returned == ["helion_kernel_wrapper_functional"]


@helion.kernel(autotune_effort="none")
def _store_by_keyword_alone(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        hl.store(tensor=out, index=[tile], value=x[tile])


@helion.kernel(autotune_effort="none")
def _store_by_position_alone(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], x[tile])


def _copies_by_keyword(x: torch.Tensor, out: torch.Tensor) -> None:
    _store_by_keyword_alone(x, out)


def _copies_by_position(x: torch.Tensor, out: torch.Tensor) -> None:
    _store_by_position_alone(x, out)


def test_a_capture_records_no_write_of_a_store_by_keyword() -> None:
    """KNOWN_GAPS.md, torch-compile-drops-keyword-stores: main's record of the
    params that a kernel writes reads the target of a subscript store and the
    first positional argument of ``hl.store``.  Of ``hl.store(tensor=out,
    ...)`` it holds nothing, and of a kernel whose one effect that store is
    the capture declares none: the graph that an AOT backend compiles
    holds no call of it.  No stack tensor is stored through, so neither spec
    holds more than main's."""
    args = (torch.zeros(8), torch.zeros(8))
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        by_keyword = infer_output_spec(_store_by_keyword_alone, args)
        by_position = infer_output_spec(_store_by_position_alone, args)
        assert by_keyword["mutated_inputs"] == []
        assert by_position["mutated_inputs"] == ["out"]
        assert set(by_keyword) == set(by_position) == _A_RESULTLESS_SPEC
        if not _a_backend_is_handed_the_call():
            return
        kept_by_keyword = _the_calls_a_functional_graph_keeps(_copies_by_keyword, args)
        kept_by_position = _the_calls_a_functional_graph_keeps(
            _copies_by_position, args
        )
    assert kept_by_keyword == []
    assert kept_by_position == ["helion_kernel_wrapper_functional"]


def _store_handed_over(tensors: object, tile: object, value: object) -> None:
    tensors[tile] = value


def _store_call_handed_over(tensors: object, tile: object, value: object) -> None:
    hl.store(tensors, [tile], value)


def _make_and_store(
    dev_ptrs: torch.Tensor, example: torch.Tensor, tile: object, value: object
) -> None:
    tensors = hl.stacktensor_like(example, dev_ptrs[:])
    tensors[tile] = value


@helion.kernel(autotune_effort="none")
def _store_in_a_function_outside_the_kernel(
    dev_ptrs: torch.Tensor,
    example: torch.Tensor,
    x: torch.Tensor,
    form: hl.constexpr,
) -> None:
    for tile in hl.tile(example.size(0), block_size=4):
        if form == "made in the function":
            _make_and_store(dev_ptrs, example, tile, x[tile][None, :])
        elif form == "handed to the function":
            tensors = hl.stacktensor_like(example, dev_ptrs[:])
            _store_handed_over(tensors, tile, x[tile][None, :])
        else:
            tensors = hl.stacktensor_like(example, dev_ptrs[:])
            _store_call_handed_over(tensors, tile, x[tile][None, :])


@pytest.mark.parametrize(
    "form",
    [
        "made in the function",
        "handed to the function",
        "handed to the function that calls hl.store",
    ],
)
def test_a_function_outside_the_kernel_stores_through_no_stack_tensor(
    form: str,
) -> None:
    """The capture's refusal of the call and its record of a kernel of
    subscript stores alone read the kernel's own source, in which a function
    of the kernel is typed with it.  A function outside the kernel takes no
    stack tensor and makes none, under every backend, so no store through one
    stands where the capture does not read.  Should such a function bind one
    day, this test fails, and the capture has to read it."""
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    with pytest.raises((exc.NotInsideKernel, exc.TorchOpTracingError)):
        cpu_bind(_store_in_a_function_outside_the_kernel, (*args, form))


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("masked", [False, True])
def test_a_backend_that_does_not_take_the_call_ends_as_it_did(masked: bool) -> None:
    """A backend without ``takes_stack_tensor_store_calls`` runs the statement
    it ran before any backend took the call: with a mask and without one the
    call ends in ``NotInsideKernel``, and the subscript form binds."""
    with pytest.raises(exc.NotInsideKernel):
        if masked:
            args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8, 8))
            cpu_bind(_store_at_a_coordinate, (*args, "a grid index"))
        else:
            _bind("call", "of the stack's rank")
    _bind("subscript", "of the stack's rank")
