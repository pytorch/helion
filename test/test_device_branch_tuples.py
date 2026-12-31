"""A container built inside a device branch may hold a host tensor.

The arm of a device ``if`` returns the values it binds, and the tracer asks
each tensor among them for the proxy of its slot.  A host tensor the arm put
in a tuple, a list or a dict (to hand its elements on to a helper) is its own
proxy: the kernel is the one that names the tensor in the helper's call.  A
stack tensor the arm binds to a name is such a container too: it holds its
template, a host tensor, beside the addresses.  The kernels render on CPU for
the backend under test.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from torch.fx.experimental import proxy_tensor

import helion
from helion._testing import cpu_render_target
from helion._testing import matchesBackends
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl
from helion.language import _tracing_ops

if TYPE_CHECKING:
    from types import FunctionType

# No backend gate on the module: the hook is the shared tracer's, and these
# kernels render on a CPU under Triton, CuTe, Pallas and Metal alike. The
# stack tensor test alone is limited, to the two backends that take one.
pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated code; ref mode has none"),
]


def _scaled(word: torch.Tensor, table: torch.Tensor, scale: float) -> torch.Tensor:
    return hl.load(table, [word.to(torch.int64)]) * scale


def _weighted(
    word: torch.Tensor, table: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return hl.load(table, [word.to(torch.int64)]) * weight


def _tuple_in_branch(
    x: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    scale: hl.constexpr,
) -> None:
    for tile in hl.tile(x.size(0), block_size=32):
        total = hl.load(counts, [0]).to(torch.int64)
        if tile.begin < total:
            options = (table, scale)
            out[tile] = _scaled(x[tile], *options)


def _list_in_branch(
    x: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    scale: hl.constexpr,
) -> None:
    for tile in hl.tile(x.size(0), block_size=32):
        total = hl.load(counts, [0]).to(torch.int64)
        if tile.begin < total:
            options = [table, scale]
            out[tile] = _scaled(x[tile], *options)


def _dict_in_branch(
    x: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    scale: hl.constexpr,
) -> None:
    for tile in hl.tile(x.size(0), block_size=32):
        total = hl.load(counts, [0]).to(torch.int64)
        if tile.begin < total:
            options = {"table": table, "scale": scale}
            out[tile] = _scaled(x[tile], **options)


def _arguments_in_branch(
    x: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    scale: hl.constexpr,
) -> None:
    for tile in hl.tile(x.size(0), block_size=32):
        total = hl.load(counts, [0]).to(torch.int64)
        if tile.begin < total:
            out[tile] = _scaled(x[tile], table, scale)


def _table_beside_a_constant_in_branch(
    x: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    scale: hl.constexpr,
) -> None:
    for tile in hl.tile(x.size(0), block_size=32):
        total = hl.load(counts, [0]).to(torch.int64)
        if tile.begin < total:
            options = (table, torch.tensor(scale, dtype=torch.float32))
            out[tile] = _weighted(x[tile], *options)


def _named_constant_in_branch(
    x: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    scale: hl.constexpr,
) -> None:
    for tile in hl.tile(x.size(0), block_size=32):
        total = hl.load(counts, [0]).to(torch.int64)
        if tile.begin < total:
            weight = torch.tensor(scale, dtype=torch.float32)
            out[tile] = _weighted(x[tile], table, weight)


def _host_made_scalar_in_branch_tuple(
    x: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    scale: hl.constexpr,
) -> None:
    weight = torch.tensor(scale, dtype=torch.float32)
    for tile in hl.tile(x.size(0), block_size=32):
        total = hl.load(counts, [0]).to(torch.int64)
        if tile.begin < total:
            options = (weight,)
            out[tile] = _weighted(x[tile], table, *options)


def _host_made_scalar_in_branch(
    x: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    scale: hl.constexpr,
) -> None:
    weight = torch.tensor(scale, dtype=torch.float32)
    for tile in hl.tile(x.size(0), block_size=32):
        total = hl.load(counts, [0]).to(torch.int64)
        if tile.begin < total:
            out[tile] = _weighted(x[tile], table, weight)


def _stack_tensor_named_in_branch(
    out: torch.Tensor, template: torch.Tensor, ptrs: torch.Tensor, counts: torch.Tensor
) -> None:
    for row, d in hl.tile([out.size(0), out.size(1)], block_size=[1, None]):
        total = hl.load(counts, [0]).to(torch.int64)
        if row.begin < total:
            address = hl.load(ptrs, [row.begin])
            peer = hl.stacktensor_like(template, address.to(torch.uint64))
            value = hl.load(peer, [d], extra_mask=address != 0)
            out[row.begin, d] = value


def _stack_tensor_in_the_load_of_a_branch(
    out: torch.Tensor, template: torch.Tensor, ptrs: torch.Tensor, counts: torch.Tensor
) -> None:
    for row, d in hl.tile([out.size(0), out.size(1)], block_size=[1, None]):
        total = hl.load(counts, [0]).to(torch.int64)
        if row.begin < total:
            address = hl.load(ptrs, [row.begin])
            value = hl.load(
                hl.stacktensor_like(template, address.to(torch.uint64)),
                [d],
                extra_mask=address != 0,
            )
            out[row.begin, d] = value


# What the callers of torch's slot lookup get for the host tensor ``table``
# while a kernel is traced, one entry for each trace of ``_asking``: whether
# the slot exists, is a proxy, is the proxy a caller asks it for, and has the
# node of a host tensor.
_ASKED: list[tuple[bool, bool, bool, bool]] = []


def _asking(word: torch.Tensor, table: torch.Tensor, scale: float) -> torch.Tensor:
    mode = proxy_tensor.get_proxy_mode()
    if mode is not None:
        tracer = mode.tracer
        slot = proxy_tensor.get_proxy_slot(table, tracer)
        proxy = proxy_tensor.get_proxy_slot(
            table, tracer, None, lambda slot: slot.proxy
        )
        node = proxy_tensor.get_proxy_slot(
            table, tracer, None, lambda slot: slot.proxy.node
        )
        _ASKED.append(
            (
                proxy_tensor.has_proxy_slot(table, tracer) is True,
                isinstance(slot, torch.fx.Proxy),
                proxy is slot,
                isinstance(slot, torch.fx.Proxy)
                and node is slot.node
                and node.target is _tracing_ops._host_tensor,
            )
        )
    return _scaled(word, table, scale)


def _asking_in_branch(
    x: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    scale: hl.constexpr,
) -> None:
    for tile in hl.tile(x.size(0), block_size=32):
        total = hl.load(counts, [0]).to(torch.int64)
        if tile.begin < total:
            out[tile] = _asking(x[tile], table, scale)


def _args() -> tuple[object, ...]:
    return (
        torch.arange(64, dtype=torch.int32),
        torch.empty(64),
        torch.zeros(4, dtype=torch.int32),
        torch.zeros(65536),
        2.0,
    )


def _target(node: torch.fx.Node) -> str:
    return getattr(node.target, "__name__", str(node.target))


def _rendered(
    fn: FunctionType,
    args: tuple[object, ...] | None = None,
    block_sizes: tuple[int, ...] = (),
) -> tuple[list[str], set[str]]:
    """The generated statements without their source comments and names, and
    the calls of the device graphs: each function with the functions that
    made its operands."""
    kernel = helion.kernel(
        fn, static_shapes=True, config=helion.Config(block_sizes=[*block_sizes])
    )
    with cpu_render_target():
        bound = cpu_bind(kernel, _args() if args is None else args)
        code = bound.to_code(kernel.configs[0])
    assert bound.host_function is not None
    calls = {
        f"{_target(node)}({', '.join(map(_target, node.all_input_nodes))})"
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
        if node.op == "call_function"
    }
    statements = [
        line.replace(fn.__name__, "kernel")
        for line in code.splitlines()
        if not line.strip().startswith("#")
    ]
    return statements, calls


def _statements(
    fn: FunctionType,
    args: tuple[object, ...] | None = None,
    block_sizes: tuple[int, ...] = (),
) -> list[str]:
    return _rendered(fn, args, block_sizes)[0]


def test_container_built_in_a_device_branch_may_hold_a_host_tensor() -> None:
    separate, calls = _rendered(_arguments_in_branch)
    if matchesBackends(["pallas"]):
        # The gather reads the whole table into the one-hot projection.
        assert any("table[:]" in line for line in separate)
        assert "mul.Tensor(load)" in calls, sorted(calls)
    else:
        assert any("table" in line and "load" in line for line in separate)
    for packed in (_tuple_in_branch, _list_in_branch, _dict_in_branch):
        assert _statements(packed) == separate, packed.__name__


def test_a_host_tensor_may_stand_beside_a_constant_the_arm_makes() -> None:
    # A tensor the arm makes with ``torch.tensor`` reaches the kernel as the
    # copy torch lifts the tracer's constant into: a value of the trace, with
    # a slot like any other's, and a tuple of it alone compiled before. The
    # host tensor beside it is what the tuple needs the slot's proxy for, and
    # the kernel is the one of the named form.
    packed, calls = _rendered(_table_beside_a_constant_in_branch)
    assert "lift_fresh_copy.default(_constant_tensor)" in calls, sorted(calls)
    assert "mul.Tensor(load, lift_fresh_copy.default)" in calls, sorted(calls)
    assert packed == _statements(_named_constant_in_branch)


@skipUnlessBackends(["triton", "cute"])
def test_a_stack_tensor_named_in_a_device_branch_holds_its_host_tensor() -> None:
    # ``hl.stacktensor_like`` returns a named tuple of its template, a host
    # tensor, and the addresses, and an arm that binds it to a name returns
    # it: a row gathered through a device address under a runtime guard. The
    # kernel is the one that makes the stack tensor in the load's own call,
    # where no name holds it.
    args = (
        torch.empty((8, 256), dtype=torch.bfloat16),
        torch.empty(256, dtype=torch.bfloat16),
        torch.zeros(8, dtype=torch.int64),
        torch.zeros(4, dtype=torch.int32),
    )
    unnamed = _statements(_stack_tensor_in_the_load_of_a_branch, args, (256,))
    # The device kernel takes the addresses and not the template: a row is
    # read through its address.
    device = next(line for line in unnamed if line.startswith("def _helion_"))
    assert "ptrs" in device and "template" not in device
    assert _statements(_stack_tensor_named_in_branch, args, (256,)) == unnamed


@pytest.mark.parametrize(
    "fn", [_host_made_scalar_in_branch_tuple, _host_made_scalar_in_branch]
)
def test_a_host_made_scalar_is_refused_in_a_branch_tuple_as_it_is_alone(
    fn: FunctionType,
) -> None:
    # A scalar tensor the host body makes is a host tensor. Device code that
    # computes with it is refused, and a tuple of the arm is no way around
    # that: the tuple's element gets the refusal its direct use gets.
    kernel = helion.kernel(fn, static_shapes=True, config=helion.Config(block_sizes=[]))
    with cpu_render_target(), pytest.raises(helion.exc.HostTensorDirectUsage):
        cpu_bind(kernel, _args())


def test_a_host_tensor_slot_answers_each_caller_of_the_lookup() -> None:
    # torch asks a slot whether it exists, for its proxy and for its node;
    # Helion's own callers take the slot as it is, the proxy itself.
    _ASKED.clear()
    kernel = helion.kernel(
        _asking_in_branch, static_shapes=True, config=helion.Config(block_sizes=[])
    )
    with cpu_render_target():
        cpu_bind(kernel, _args())
    assert set(_ASKED) == {(True, True, True, True)}
