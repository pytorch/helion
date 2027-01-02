"""Host copy of a GEMM operand that its kernel reads through a TensorMap.

The CuTe ``stage_aligned_operands`` pass re-lays an operand that fails the
TensorMap rule (rows that are no 16-byte multiple, an inner stride other
than one, a misaligned base) out on the host in every call, as
``torch.constant_pad_nd(x, [0, pad])``: a fill of the whole padded result
and then PyTorch's strided elementwise copy, which computes every element's
offset.  For the staged operands that are copied by rows and that the
module's copy kernel does not take (an inner stride of more than 16 bytes
along the rows; an fp32 operand off tcgen05; FP8 and int8 operands:
``stage_aligned_operands.lower_host_staging_copies``), the generated host
function calls :func:`padded_rows` in that call's place.  It returns a
tensor of the same shape, row-major strides, dtype and device that holds the
operand's elements, and makes it with one launch where it can:

* a contiguous operand with ``torch.cat`` of the operand and a block of zero
  pad columns, whose kernel walks rows.  This is the constant pad's tensor,
  pad columns included;
* any other operand (every 9th element of a row, and in an exact fp32 product
  one stored by columns or rows of a wider matrix, too) with ``copy_`` into the
  first columns of an uninitialized tensor.  ``torch.cat`` has fast kernels for
  contiguous inputs only: its other one moves an element at a time and divides
  by every extent to find it.  The bf16 ``x[:, :, 0]`` of a [205, 72015, 10]
  took 79 us on GB300 that way, and takes 51 us with ``copy_``.  The pad
  columns stay unwritten, as the module's copy kernel leaves them: every reader
  addresses the operand's columns only.

Every operand that these copies would treat differently takes
``torch.constant_pad_nd``, the program's call as it was:

* a tensor of a subclass, and any tensor under a Torch function mode or
  while a dispatch key is switched on for the thread (a dispatch mode, a
  functorch transform, functionalization, a pre-dispatch tracer): they
  would see other calls than the one the program made, and a factory call
  can then return a tensor of theirs (functionalization wraps it), which
  no later call may read.  The operand is a ``torch.Tensor`` or an
  ``nn.Parameter`` (whose attributes are the tensor's and which takes no
  part in ``__torch_function__``), or the constant pad runs;
* a tensor that is not on a CUDA device (the copy's cost is the device's,
  and CPU autocast answers ``torch.cat`` where it leaves the constant pad
  alone), that is not an ordinary dense one (sparse, nested, quantized), or
  whose dtype no MMA operand has (``torch.cat`` has branches per dtype);
* a tensor of other extents than the kernel was bound with (a bound kernel
  called directly; every call through the kernel object has them);
* a contiguous operand in a call that finds no zero columns it may read yet
  (next).

The zero columns that ``torch.cat`` reads are not filled in every call.  A
row of zeros per device and dtype lives across calls, as long as the longest
block any call has needed, and a block is a view of its first elements.
Nothing writes it.
No call waits for it.  The call that finds none takes the constant pad and
then allocates the row and records an event behind its fill; calls take the
constant pad until one of them, outside CUDA-graph capture, finds the event
completed, and from then on calls read the row from whichever stream they
run on.  A row that calls read is never freed: a CUDA graph that captured a
call reads its block at every replay.  A longer block allocates a row of at
least twice the length, so the rows together hold less than four times the
largest block, and a block is no larger than the operand it pads
(``stage_aligned_operands.lower_host_staging_copies``).  Where the device
has no memory for a row, no further row of that dtype is asked of it: the
rows it has keep their blocks, and every other call stays the constant
pad's.  A call under CUDA-graph capture reads a row whose
fill a call outside capture has found completed, and is the constant pad
without one: a capture neither asks the event nor allocates a row.  That
includes a capture right behind the one eager call that allocated the row.

One call at a time looks for a row (``_LOCK``).  A call that finds another
one looking, in another thread or in Python that PyTorch ran inside that
very call (a finalizer, an out-of-memory observer), takes the constant pad
and leaves the tables alone.
"""

from __future__ import annotations

import math
import threading

import torch

# The types whose attributes and calls are Torch's own.
_PLAIN = frozenset({torch.Tensor, torch.nn.Parameter})
# The dispatch keys that are switched on for a thread with nothing between a
# call and its kernels, as ``DispatchKeySet.raw_repr()``: inside and outside
# inference mode.  A dispatch mode, a functorch transform, functionalization
# and a pre-dispatch tracer each switch on a key of their own.
_BACKEND_SELECT = torch._C.DispatchKeySet(torch._C.DispatchKey.BackendSelect)
_ORDINARY_KEYS = frozenset(
    {
        _BACKEND_SELECT.raw_repr(),
        _BACKEND_SELECT.add(torch._C.DispatchKey.ADInplaceOrView).raw_repr(),
    }
)
# The dtypes of MMA operands.
_DTYPES = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.int8,
    }
)
# The rows of zeros that calls read, by (device index, dtype), the longest
# last: none is ever dropped.
_ROWS: dict[tuple[int, torch.dtype], list[torch.Tensor]] = {}
# A row whose fill may still run, and the event recorded behind the fill.
_FILLING: dict[tuple[int, torch.dtype], tuple[torch.Tensor, torch.cuda.Event]] = {}
# Views of the rows as blocks, by that key and the block's shape.  The rows
# stay behind a view that is dropped here, so the table starts over when it
# is full.
_BLOCKS: dict[tuple[int, torch.dtype, tuple[int, ...]], torch.Tensor] = {}
MAX_BLOCKS = 1024
# The (device index, dtype) of a row the device had no memory for: no
# further row is asked for (a failed allocation walks PyTorch's
# out-of-memory path, which the constant pad's calls never did).
_NO_ROOM: set[tuple[int, torch.dtype]] = set()
# Held by the one call that reads and changes the tables above.
_LOCK = threading.Lock()


def padded_rows(x: torch.Tensor, pad: int, shape: tuple[int, ...]) -> torch.Tensor:
    """``torch.constant_pad_nd(x, [0, pad])``, whose pad columns may be
    unwritten; ``shape`` is the operand's that the kernel was bound with (the
    module docstring says which operands are copied another way)."""
    if (
        type(x) not in _PLAIN
        or torch._C._is_torch_function_mode_enabled()
        or torch._C._dispatch_tls_local_include_set().raw_repr() not in _ORDINARY_KEYS
        or not x.is_cuda
        or x.dtype not in _DTYPES
        or x.layout is not torch.strided
        # (a nested tensor has no shape to read)
        or x.is_nested
        or x.shape != shape
    ):
        return torch.constant_pad_nd(x, [0, pad])
    if not x.is_contiguous():
        # ``torch.cat`` would move one element at a time.
        width = shape[-1]
        staged = torch.empty((*shape[:-1], width + pad), dtype=x.dtype, device=x.device)
        staged[..., :width].copy_(x)
        return staged
    block_shape = (*shape[:-1], pad)
    block = _BLOCKS.get((x.device.index, x.dtype, block_shape))
    if block is not None:
        return torch.cat((x, block), -1)
    if not _LOCK.acquire(blocking=False):
        return torch.constant_pad_nd(x, [0, pad])
    try:
        return _copy_without_a_block(x, pad, block_shape)
    finally:
        _LOCK.release()


def _copy_without_a_block(
    x: torch.Tensor, pad: int, shape: tuple[int, ...]
) -> torch.Tensor:
    """The copy of a call that found no block of ``shape``, with ``_LOCK``
    held: concatenated with a view of a kept row whose fill has completed,
    or the constant pad, behind which a row is started when none is filling
    and the call is not under CUDA-graph capture."""
    device, dtype = x.device, x.dtype
    key = (device.index, dtype)
    size = math.prod(shape)
    # (the capture, the stream and the event are the operand's device's)
    with torch.cuda.device(device):
        capturing = torch._C._cuda_isCurrentStreamCapturing()
        filling = _FILLING.get(key)
        if filling is not None and not capturing and filling[1].query():
            _ROWS.setdefault(key, []).append(filling[0])
            del _FILLING[key]
            filling = None
        rows = _ROWS.get(key)
        if rows and rows[-1].numel() >= size:
            if len(_BLOCKS) >= MAX_BLOCKS:
                _BLOCKS.clear()
            block = _BLOCKS[(*key, shape)] = rows[-1][:size].view(shape)
            return torch.cat((x, block), -1)
        # The program's call first: it allocates what it allocated before,
        # whatever becomes of the row.
        result = torch.constant_pad_nd(x, [0, pad])
        if capturing or filling is not None or key in _NO_ROOM:
            return result
        length = max(size, 2 * rows[-1].numel() if rows else 0)
        try:
            row = torch.zeros(length, dtype=dtype, device=device)
        except torch.cuda.OutOfMemoryError:
            _NO_ROOM.add(key)
        else:
            event = torch.cuda.Event()
            event.record()
            _FILLING[key] = (row, event)
        return result
