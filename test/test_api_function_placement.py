"""Where a call of an API function is refused, and what types the call.

An API function is refused by name at a place where it may not be called:
a device operation on the host, a function for host code in a device loop.
A user's wrapper that carries the function's attributes (``functools.wraps``)
is taken for the function there, and is refused like it, whatever its
calling convention.  The refusal is the function's own: a wrapper whose body
does not call the function is not refused for its attributes.  An API
function that a kernel takes out of a container is the function itself, and
its type function types the call.  Every test binds on the CPU; nothing is
launched.
"""

from __future__ import annotations

import functools
import os
from unittest import mock

import pytest
import torch

import helion
from helion import exc
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reference mode types no call"),
]


# Wrappers that carry the attributes of API functions for host code, each
# with a calling convention of its own
@functools.wraps(hl.specialize)
def _size_of(tensor, dim):
    return hl.specialize(tensor.size(dim))


@functools.wraps(hl.barrier)
def _barrier_after(values):
    hl.barrier()


@functools.wraps(hl.pdl_wait)
def _wait_before(values):
    hl.pdl_wait()


# Wrappers of ``hl.register_block_size``, which has no fake: one that calls
# it, and one with a body that does not
@functools.wraps(hl.register_block_size)
def _block_size_through(n):
    return hl.register_block_size(n)


@functools.wraps(hl.register_block_size)
def _identity_size(n):
    return n


def _device_print_on_the_host(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    hl.device_print("x =", x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]
    return out


def _block_size_as_a_device_statement(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        hl.register_block_size(32)
        out[tile] = x[tile]
    return out


def _forwarded_block_size_as_a_device_statement(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        _block_size_through(32)
        out[tile] = x[tile]
    return out


def _wrapper_with_a_body_of_its_own_in_device_code(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + _identity_size(32)
    return out


def _wrapper_of_specialize_in_device_code(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + _size_of(x, 0)
    return out


def _wrapper_of_barrier_in_device_code(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        _barrier_after(x[tile])
        out[tile] = x[tile]
    return out


def _wrapper_of_pdl_wait_in_device_code(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        _wait_before(x[tile])
        out[tile] = x[tile]
    return out


def _block_size_of_a_loop_in_device_code(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1), block_size=hl.register_block_size(16)):
            out[tile_m, tile_n] = x[tile_m, tile_n] + 1
    return out


# ``hl.breakpoint``, an API function with a type function of its own, as a
# value that a kernel takes out of a module's container
_STOPS = {"here": hl.breakpoint}
_STOP_LIST = [hl.breakpoint]
_STOP_TUPLE = (hl.breakpoint,)


def _breakpoint_from_a_dict(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        _STOPS["here"]()
        out[tile] = x[tile]
    return out


def _breakpoint_from_a_list(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        _STOP_LIST[0]()
        out[tile] = x[tile]
    return out


def _breakpoint_from_a_tuple(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        _STOP_TUPLE[0]()
        out[tile] = x[tile]
    return out


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize(
    ("body", "refusal", "match"),
    [
        # A device operation on the host; an internal error from the host
        # code generator before.
        (_device_print_on_the_host, exc.DeviceAPIOnHost, "device_print"),
        # A function without a fake has nothing to trace in device code: its
        # own call is refused, by name and from inside a wrapper's body (an
        # assertion before).
        (
            _block_size_as_a_device_statement,
            exc.NotAllowedOnDevice,
            r"hl\.register_block_size\(\)",
        ),
        (
            _forwarded_block_size_as_a_device_statement,
            exc.NotAllowedOnDevice,
            r"hl\.register_block_size\(\)",
        ),
        # Wrappers taken for a function that device code may not call: the
        # type function refuses before it reads their arguments, which it
        # could not bind (an internal error before).
        (_wrapper_of_specialize_in_device_code, exc.SpecializeOnDevice, "specialize"),
        (
            _wrapper_of_barrier_in_device_code,
            exc.BarrierOnlyAllowedAtTopLevel,
            "barrier",
        ),
        (_wrapper_of_pdl_wait_in_device_code, exc.PdlPlacement, "PDL"),
    ],
)
def test_an_api_function_is_refused_by_name_where_it_may_not_be_called(
    body: object, refusal: type[exc.BaseError], match: str
) -> None:
    with cpu_render_target(), pytest.raises(refusal, match=match):
        cpu_bind(helion.kernel(body), (torch.arange(8, dtype=torch.int32),))


@skipUnlessBackends(["triton", "cute"])
def test_a_block_size_registered_for_a_loop_in_device_code_binds() -> None:
    # ``hl.register_block_size`` as the ``block_size`` of a loop in device
    # code is read by the loop and is no call the device walk traces: the
    # refusal of the statement form does not reach it.
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_block_size_of_a_loop_in_device_code),
            (torch.empty(64, 16),),
        )
        assert len(bound.config_spec.block_sizes) == 2
        bound.to_code(bound.config_spec.default_config())


@skipUnlessBackends(["triton", "cute"])
def test_a_wrapper_that_does_not_call_its_function_runs_in_device_code() -> None:
    # The refusal is the function's own call. A wrapper that carries
    # ``hl.register_block_size``'s attributes and has a body of its own is
    # not refused for them: the device walk runs its body, as before.
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_wrapper_with_a_body_of_its_own_in_device_code),
            (torch.arange(8, dtype=torch.int32),),
        )
        bound.to_code(bound.config_spec.default_config())


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize(
    "body",
    [_breakpoint_from_a_dict, _breakpoint_from_a_list, _breakpoint_from_a_tuple],
)
def test_an_api_function_out_of_a_container_keeps_its_type_function(
    body: object,
) -> None:
    # An API function that a kernel takes out of a module's container
    # reaches the trace as the function itself, not as a copy that carries
    # its attributes as a user's wrapper does. It is no wrapper: the API
    # function's type function types its call, so ``hl.breakpoint`` out of
    # a container is refused without an interpreter, as it is by name.
    # Typed as a wrapper, through a body, the kernel would compile and run
    # without its breakpoint.
    with (
        mock.patch.dict(os.environ, {"TRITON_INTERPRET": "0"}),
        cpu_render_target(),
        pytest.raises(exc.BreakpointInDeviceLoopRequiresInterpret, match="breakpoint"),
    ):
        cpu_bind(helion.kernel(body), (torch.arange(8, dtype=torch.int32),))
