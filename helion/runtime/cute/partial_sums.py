"""Host half of a kernel that sums its own partial rows: the tensors that
such a launch needs beside its arguments.

A kernel whose host tail is ``partial.sum(0)`` can compute that sum itself
(``cute_host_paired_sum="epilogue"``, ``helion._compiler.cute.host_partial_sums``):
every CTA publishes its rows and counts its arrival, and the last CTAs to
arrive sum the rows into a fresh output.  The generated host code fetches,
with one call a launch (:func:`partial_sum_state`):

* the two counters of the arrivals, the only state the scheme keeps: zero
  between launches;
* the workspaces of the partial rows that the host no longer reads, so they
  need no tensor of their own: the kernel writes them into rows that live
  across calls, which saves the call an allocation each;
* a prototype of every output, which ``torch.empty_like`` allocates the
  call's fresh output from (cheaper than a factory that parses a shape);
* whether the launch's sums are the kernel's.

The last is the program as written against the rewrite.  The generated code
keeps the original statements, and they run where the rewrite's tensors and
calls would not be the program's: under a Torch function or dispatch mode
(which would see other calls), with a replaced ``Tensor.sum``, ``Tensor.to``
or ``Tensor.new_empty``, and for a tensor of a subclass (whose factory, sum
and metadata are its own).  The call is given every tensor that the rewrite
leaves unread; each is a ``torch.Tensor`` or an ``nn.Parameter`` (whose
methods are the tensor's and which takes no part in ``__torch_function__``),
or the statements run.  So they do where a partial tensor that the host
bound as written is not what the kernel was built for: an ordinary FP32
tensor of its shape and strides, at an address of whole 16-byte vectors,
that autograd does not track (a factory without a dtype after the default
changed, ``empty_like`` of an argument with other strides, a factory that a
subclass of its argument answers).  And so they do under
``torch.use_deterministic_algorithms`` with uninitialized memory filled: a
fresh tensor shows a row that the kernel left out, which a workspace would
hide behind an earlier call's.  There the call answers
no workspace and ``False``: each binding allocates its tensor, the kernel
stores the rows in it as it does in a workspace, and the host calls
``sum(0)`` on it.  The kernel does not sum: its counters start below zero,
which leaves the launch without helpers (``partial_sum_runtime``), so
nothing depends on what the program's factories returned.  The call
allocates those counters and the outputs that the kernel still takes, the
outputs in the prototypes' places, out of the sight of function modes and
subclasses, which see the program's calls alone (a dispatch mode sees the
allocations, as it does every tensor of the launch).

Re-entrancy, as for ``flash_flex.flex_split_workspace``: the tensors are
cached per device and CUDA stream.  Launches on one stream run in order,
each leaves the counters at zero and reads no row that it did not write, so
they share all of them; launches on another stream have their own.  Under
CUDA-graph capture they are allocated inside the capture and not cached: the
graph owns them, and the counters' zeroing is a memset node of every replay.
"""

from __future__ import annotations

from typing import Any

import torch

from .paired_sum import _ordinary_tensor

# One pair of counters per (device, CUDA stream), shared by every kernel
# that counts arrivals: by the device's index and the stream's raw handle
# on CUDA, and by the device elsewhere.
_TICKETS: dict[tuple[object, int | None], torch.Tensor] = {}
# ``(counters, *workspaces, *prototypes, True)`` by that pair, the ``(rows,
# columns)`` of each workspace and the columns of each output.
_STATES: dict[
    tuple[object, int | None, tuple[tuple[int, int], ...], tuple[int, ...]],
    tuple[Any, ...],
] = {}
_state_bytes = 0
# What the cached workspaces and prototypes hold together, at most: a state
# that would pass it starts the cache over, and one that is larger by itself
# is not cached, so that a process that runs many shapes keeps a bounded
# amount.
STATE_CACHE_BYTES = 1 << 28
# The types of the tensors that the rewrite can stand for, and the methods it
# stands for as Torch defines them (looked up on the subclass, which finds a
# replacement on either type).
_PLAIN = frozenset({torch.Tensor, torch.nn.Parameter})
_PARAMETER = torch.nn.Parameter
_SUM = torch._C.TensorBase.sum
_TO = torch._C.TensorBase.to
_NEW_EMPTY = torch._C.TensorBase.new_empty
# Where the arrivals of a launch without helpers start: below zero, and
# below it still after every CTA of a launch has counted itself.
NO_HELPERS = -(1 << 31)


def _empty(device: torch.device, *shape: int) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.float32, device=device)


def partial_sum_ticket(like: torch.Tensor) -> torch.Tensor:
    """The counters of the launches on ``like``'s device and current stream:
    two int32 that hold zero when a launch starts (the arrivals, and the
    helpers that have seen them all)."""
    device = like.device
    # The raw handle of the current stream: a ``torch.cuda.Stream`` object
    # costs microseconds.
    key = (
        (device.index, torch._C._cuda_getCurrentRawStream(device.index))
        if device.type == "cuda"
        else (device, None)
    )
    ticket = _TICKETS.get(key)
    if ticket is None:
        ticket = torch.zeros(2, dtype=torch.int32, device=device)
        _TICKETS[key] = ticket
    return ticket


def _fresh(
    device: torch.device,
    workspaces: tuple[tuple[int, int], ...],
    outputs: tuple[int, ...],
) -> tuple[Any, ...]:
    return (
        torch.zeros(2, dtype=torch.int32, device=device),
        *[_empty(device, *shape) for shape in workspaces],
        *[_empty(device, columns) for columns in outputs],
        True,
    )


def _as_written(
    first: torch.Tensor,
    workspaces: tuple[tuple[int, int], ...],
    outputs: tuple[int, ...],
) -> tuple[Any, ...]:
    """The state of a launch whose statements run as written: counters that
    leave it without helpers, no workspace, and the outputs that the kernel
    takes and does not write.  No function mode or subclass sees the device
    read or the tensors allocated."""
    with torch._C.DisableTorchFunction():
        device = first.device
        return (
            torch.full((2,), NO_HELPERS, dtype=torch.int32, device=device),
            *[None] * len(workspaces),
            *[_empty(device, columns) for columns in outputs],
            False,
        )


def partial_sum_state(
    like: torch.Tensor | tuple[torch.Tensor, ...],
    workspaces: tuple[tuple[int, int], ...],
    outputs: tuple[int, ...],
    bound: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (),
) -> tuple[Any, ...]:
    """``(counters, *workspaces, *prototypes, kernel_sums)`` for one launch
    on the device and current stream of ``like``, or of its first tensor:
    the tensors that the rewritten statements leave unread.  The first is
    the tensor that allocates the launch's partial rows, or a partial tensor
    where the host binds them as written.

    A workspace is an uninitialized contiguous FP32 ``(rows, columns)``
    tensor that stands for the tensor its binding would allocate, or None
    where that binding runs.  A prototype is an FP32 ``(columns,)`` tensor
    that nothing writes.  ``kernel_sums`` says whether the host reads the
    kernel's outputs; where it is False the statements run as written (the
    module docstring says when), no workspace is given, the counters leave
    the launch without helpers, and each prototype is a tensor of the
    launch's own that the kernel takes for its output.

    ``bound`` gives the ``(shape, strides)`` that the kernel was built for,
    of the partial tensors that the host bound as written: the first tensors
    of ``like``.  The kernel's sums read such a tensor as the fresh FP32
    tensor that a factory of Torch returns.

    Every launch calls this, so the lookup stays short: the device's index
    and the raw handle of its current stream, with the launch site's two
    constant tuples.
    """
    if isinstance(like, tuple):
        first = like[0]
        plain = _PLAIN.issuperset(map(type, like))
    else:
        first = like
        plain = type(like) in _PLAIN
    if (
        not plain
        or torch._C._is_torch_function_mode_enabled()
        # (The truth of ``_get_current_dispatch_mode_stack()``.)
        or torch._C._len_torch_dispatch_stack()
        or _PARAMETER.sum is not _SUM
        or _PARAMETER.to is not _TO
        or _PARAMETER.new_empty is not _NEW_EMPTY
        # Uninitialized memory is filled: the factories run, and Torch fills
        # their tensors.
        or (
            torch._C._get_deterministic_algorithms()
            and torch._C._get_deterministic_fill_uninitialized_memory()
        )
    ):
        return _as_written(first, workspaces, outputs)
    if bound:
        # What the program's factories returned, of a plain type: its
        # metadata is read as Torch reads it, once it is known to be a
        # strided tensor that has strides and an address.
        partials = like if isinstance(like, tuple) else (like,)
        for tensor, (shape, strides) in zip(partials, bound, strict=False):
            if (
                not _ordinary_tensor(tensor)
                or tensor.dtype is not torch.float32
                or tensor.shape != shape
                or tensor.stride() != strides
                or tensor.requires_grad
                # (The sums load 16-byte vectors.)
                or tensor.data_ptr() % 16
            ):
                return _as_written(first, workspaces, outputs)
    device = first.device
    if device.type == "cuda":
        index = device.index
        # (``torch.cuda.is_current_stream_capturing`` without its Python frame.)
        if torch._C._cuda_isCurrentStreamCapturing():
            return _fresh(device, workspaces, outputs)
        key = (index, torch._C._cuda_getCurrentRawStream(index), workspaces, outputs)
    else:
        key = (device, None, workspaces, outputs)
    state = _STATES.get(key)
    if state is None:
        global _state_bytes
        size = 4 * (sum(rows * columns for rows, columns in workspaces) + sum(outputs))
        if size > STATE_CACHE_BYTES:
            return _fresh(device, workspaces, outputs)
        if _state_bytes + size > STATE_CACHE_BYTES:
            _STATES.clear()
            _state_bytes = 0
        state = (
            partial_sum_ticket(first),
            *[_empty(device, *shape) for shape in workspaces],
            *[_empty(device, columns) for columns in outputs],
            True,
        )
        _STATES[key] = state
        _state_bytes += size
    return state
