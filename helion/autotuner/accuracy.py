from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import random
import time
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import NamedTuple
from typing import cast

import numpy as np
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from torch.utils._pytree import tree_leaves
from torch.utils._pytree import tree_map_only

from .._storage import has_storage_bytes
from .._storage import overlapping_storages
from .kernel_args import PortableFunction
from .kernel_args import _input_tree_leaves
from .kernel_args import _map_tensor_leaves

if TYPE_CHECKING:
    from typing import Callable
    from typing import Iterable
    from typing import Iterator
    from typing import Sequence
    from typing import TypeGuard

    from torch._ops import OpOverload

    from ..runtime.settings import Settings

_FP8_DTYPES = {
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2fnuz,
    torch.float8_e8m0fnu,
}


def is_fp8_dtype(dtype: torch.dtype) -> bool:
    return dtype in _FP8_DTYPES


FP8_ACCURACY_MODES = ("ulp", "bitwise")
AtolScale = Literal["rms", "peak"]

# The byte every free caching-allocator block is filled with before a run the
# accuracy check judges.  Repeated, it is a finite value of every dtype
# (fp16 -439.5, bf16 and fp32 about -8.0e18, int8 -34), so an output region a
# kernel never writes compares equal between the baseline and a candidate,
# while a value a kernel reads before writing it is far from any answer.
ACCURACY_POISON_BYTE = 0xDE
# The caching allocator serves requests of at most this many bytes from its
# small pool; a free block of the large pool below it is unreachable.
_ALLOCATOR_SMALL_POOL_MAX_BYTES = 1 << 20
# The allocator's smallest block.
_ALLOCATOR_MIN_BLOCK_BYTES = 512
# ``segment_pool_id`` of the allocator's own pool in a memory snapshot; a pool
# the caller allocates into (``torch.cuda.use_mem_pool``) has another.
_ALLOCATOR_OWN_POOL = (0, 0)


def accuracy_poison_value(dtype: torch.dtype) -> torch.Tensor:
    """The scalar ``dtype`` reads from poisoned memory."""
    return torch.full([dtype.itemsize], ACCURACY_POISON_BYTE, dtype=torch.uint8).view(
        dtype
    )[0]


def _free_block_sizes(segment: dict[str, Any], probe: int) -> Iterator[int]:
    """The sizes of the blocks of ``segment`` that are free once the
    allocation at address ``probe`` is released.

    ``segment`` is an entry of ``torch.cuda.memory_snapshot()``, whose blocks
    follow one another from the segment's address.  The allocator joins a
    block it frees with the free blocks beside it, so the probe's block
    counts with those as the one block they become.
    """
    at = segment["address"]
    size = 0
    for block in segment["blocks"]:
        if block["state"] == "inactive" or at == probe:
            size += block["size"]
        elif size:
            yield size
            size = 0
        at += block["size"]
    if size:
        yield size


def unlisted_allocator_backend(device: torch.device | None = None) -> str | None:
    """The CUDA allocator backend of this process when it lists no blocks.

    ``poison_cached_device_memory`` finds the free blocks in a memory
    snapshot, which torch's own caching allocator alone has
    (``torch.cuda.memory.get_allocator_backend()`` is ``"native"``): under
    ``backend:cudaMallocAsync`` or a pluggable allocator
    (``torch.cuda.memory.change_current_allocator``)
    ``torch.cuda.memory_snapshot()`` raises.  The name torch gives such a
    backend; None for torch's own allocator, and where ``device`` (the
    current CUDA device when None) is not a CUDA device.
    """
    if not torch.cuda.is_available():
        return None
    if device is not None and device.type != "cuda":
        return None
    backend = torch.cuda.memory.get_allocator_backend()
    return None if backend == "native" else backend


def poison_cached_device_memory(
    device: torch.device | None = None, *, only_exact: bool = False
) -> None:
    """Fill the caching allocator's free blocks on ``device`` with poison.

    A kernel's fresh ``torch.empty`` outputs come from these blocks.  The
    autotuner runs every candidate on the same arguments, so the block a
    candidate recycles usually holds the previous run's output -- exactly the
    answer it should compute -- and a config that reads an output tile before
    writing it, or never writes part of it, would pass the accuracy check on
    inherited values and fail the first time the kernel runs into other
    memory.  Called right before every accuracy-judged run (the baseline and
    each candidate), this hands such a config poison instead.

    Each free block is claimed by an allocation of its exact size (the
    allocator's best fit), filled on the current stream and released; blocks
    of a fully free small-pool segment are claimed in small-pool-sized
    pieces.  Only the blocks of the stream and pool a fresh allocation is
    routed to (the pool of a probe allocation's segment: the default pool, or
    a ``torch.cuda.use_mem_pool`` pool the caller allocates into) are
    claimed: a fresh output can come from no others, and a request for any
    other free block (one a side stream owns, like each of
    ``steady_graph_dispatch``'s warm-up segments, or one in a CUDA graph's
    private pool) cannot be served from it, so it would allocate a new
    segment instead -- on every call, growing the reservation until the
    device is full.  CUDA / ROCm allocators only; a no-op elsewhere.

    The blocks are listed from a memory snapshot taken while a probe
    allocation is alive, whose segment tells the stream and the pool.  When
    the device has no room for the probe, nothing is claimed: that failure
    is the poison's own, not the run's that follows.

    Under an allocator that is not torch's own (``backend:cudaMallocAsync``,
    a pluggable allocator) nothing is claimed: freed-memory poisoning is
    skipped because the allocator lists no blocks
    (``unlisted_allocator_backend``; ``torch.cuda.memory_snapshot()`` raises
    there).  The call returns before the probe, and the run that follows is
    judged without the poison, as runs were before the poison existed.  A
    search says so once per process
    (``LocalBenchmarkProvider._warn_unpoisoned_allocator``).

    Under torch's own allocator, the claims are exact where a request is
    served, at the size asked for, from the smallest free block that holds
    it.  That is known of one configuration, the allocator's default: no
    setting of any name (the settings torch reports, those of
    ``PYTORCH_ALLOC_CONF`` or set while running, are empty), when the probe
    came from the allocator's own pool and the device has no expandable
    segment (the settings do not tell: emptied, they leave
    ``expandable_segments`` as it was).  There the probe's block is listed
    as the free block it becomes once the probe is released
    (``_free_block_sizes``): the listed sizes are those of the blocks that
    are free when the claims are made, and the claims, the largest first
    and held until all are made, each take a block of their size.

    In every other configuration the blocks are listed and claimed as they
    were before the default configuration got its own listing: as the
    snapshot has them, the probe's block without the probe's bytes.  There
    a claim is not always served from the block it was listed for.  Its
    size may be one the allocator rounds up (``roundup_power2_divisions``),
    its block one the allocator serves no request from (an expandable
    segment's, once ``expandable_segments`` is off again), or the pool the
    caller's, which may hand out its blocks whole
    (``MemPool(no_split=True)``); a setting that changes none of this is
    not told from one that does, and a torch that does not report its
    settings counts as one with settings.  What these claims leave
    unpoisoned, and the segment a missed claim can reserve on every call,
    are recorded in KNOWN_GAPS.md
    (``poison-claims-under-configured-allocator``).  With ``only_exact``
    nothing is claimed in these configurations, for a caller that would
    rather run without the poison than at that cost: the call returns
    before the probe where the settings tell, and after an unfilled probe
    where only the snapshot does (a pool of the caller's, an expandable
    segment).
    """
    if not torch.cuda.is_available():
        return
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type != "cuda":
        return
    if unlisted_allocator_backend(device) is not None:
        # No snapshot to list the free blocks from (it raises): nothing is
        # allocated, and the run goes on without the poison.
        return
    index = device.index if device.index is not None else torch.cuda.current_device()
    # (a binding of ``torch._C``: where a torch does not have it, the
    # allocator counts as configured, for its settings cannot be told)
    read_settings = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    exact = read_settings is not None and read_settings() == ""
    if only_exact and not exact:
        return
    try:
        # A block-sized probe. Its block is poisoned once it is freed: by
        # the probe's own fill, or (only_exact, which either claims the
        # block the probe joins or leaves the device as it found it) by
        # that claim.
        probe = (
            torch.empty([_ALLOCATOR_MIN_BLOCK_BYTES], dtype=torch.uint8, device=device)
            if only_exact
            else torch.full(
                [_ALLOCATOR_MIN_BLOCK_BYTES],
                ACCURACY_POISON_BYTE,
                dtype=torch.uint8,
                device=device,
            )
        )
    except torch.OutOfMemoryError:
        return
    address = probe.data_ptr()
    segments = [s for s in torch.cuda.memory_snapshot() if s["device"] == index]
    del probe
    probe_segment = next(
        (
            (s["stream"], s["segment_pool_id"])
            for s in segments
            if s["address"] <= address < s["address"] + s["total_size"]
        ),
        None,
    )
    if probe_segment is None:
        # not from the caching allocator (PYTORCH_NO_CUDA_MEMORY_CACHING=1):
        # nothing is cached to be recycled
        return
    stream, pool = probe_segment
    # The snapshot is asked for what the settings do not tell: the pool the
    # probe came from, and expandable segments.  An emptied settings string
    # does not reset ``expandable_segments`` (it stays as it was), so empty
    # settings are no word that the device has no such segment.
    exact = (
        exact
        and pool == _ALLOCATOR_OWN_POOL
        and not any(segment["is_expandable"] for segment in segments)
    )
    if only_exact and not exact:
        return
    requests: list[int] = []
    for segment in segments:
        if segment["stream"] != stream or segment["segment_pool_id"] != pool:
            continue
        small = segment.get("segment_type") == "small"
        sizes = (
            _free_block_sizes(segment, address)
            if exact
            else (b["size"] for b in segment["blocks"] if b["state"] == "inactive")
        )
        for size in sizes:
            if small:
                full, rest = divmod(size, _ALLOCATOR_SMALL_POOL_MAX_BYTES)
                requests.extend([_ALLOCATOR_SMALL_POOL_MAX_BYTES] * full)
                if rest:
                    requests.append(rest)
            elif size > _ALLOCATOR_SMALL_POOL_MAX_BYTES:
                requests.append(size)
    held: list[torch.Tensor] = []
    for size in sorted(requests, reverse=True):
        try:
            held.append(torch.empty(size, dtype=torch.uint8, device=device))
        except torch.OutOfMemoryError:
            break
    for block in held:
        block.fill_(ACCURACY_POISON_BYTE)
    del held


def effective_fp8_accuracy(settings: Settings) -> str:
    """The fp8 comparison mode the autotuner applies under ``settings``.

    ``autotune_fp8_accuracy`` selects it, except that explicit zero
    tolerances (``autotune_baseline_atol=0`` with ``autotune_baseline_rtol=0``)
    ask for exact outputs and select ``"bitwise"``: a kernel that pins 0/0
    keeps getting identical bytes under the default ``"ulp"`` mode instead of
    a silent one-ulp allowance.
    """
    if settings.autotune_baseline_atol == 0 and settings.autotune_baseline_rtol == 0:
        return "bitwise"
    return settings.autotune_fp8_accuracy


# Every closeness comparison counts a NaN that matches a NaN at the same
# position as accurate (see ``assert_close``).
_allclose_equal_nan = functools.partial(torch.allclose, equal_nan=True)


def _assert_close_equal_nan(
    actual: object, expected: object, *, atol: float, rtol: float
) -> None:
    """``torch.testing.assert_close``, a NaN matching a NaN.  It reports an error
    of the comparison itself (out of memory, say) as a ``RuntimeError`` with
    another text, and the search acts on the error that it was."""
    try:
        torch.testing.assert_close(
            actual, expected, atol=atol, rtol=rtol, equal_nan=True
        )
        return
    except RuntimeError as error:
        cause = error.__cause__
        if cause is None:
            raise
    # Not in the handler: the two errors would refer to each other, and their frames
    # hold the tensors until the next cyclic collection.
    try:
        raise cause
    finally:
        del cause


def relative_l2_disagreement(
    actual: object,
    expected: object,
    max_relative_l2: float,
    *,
    integers: bool = True,
) -> str | None:
    """Why two runs of one kernel under different lowerings disagree (None:
    they agree): a tensor leaf whose non-finite elements differ, whose
    finite elements differ by more than ``max_relative_l2`` of the larger
    norm in relative L2, a non-float leaf that differs, or a structure that
    differs.  Relative L2 is indifferent to the accumulation order and the
    bf16 roundings two correct lowerings differ in (an MMA against SIMT
    code: 1e-3 or so) and names a lowering that lost or misread a term
    (near 1).  Integer and boolean leaves must be equal: the index output of
    an argmax over nearly equal values, which two correct lowerings round
    differently, counts as a disagreement.  This is stricter than the accuracy
    check of every candidate, which applies its tolerances to integer leaves
    too (``|a - b| <= atol + rtol * |b|``: the default ``rtol=1e-2`` admits
    an index of 101 against 100).  Without ``integers`` only the shape and the
    type of such a leaf count.  Leaves that are not tensors are not compared."""
    return _relative_l2_disagreement(
        actual, expected, max_relative_l2, {}, integers=integers
    )


def _relative_l2_disagreement(
    actual: object,
    expected: object,
    max_relative_l2: float,
    compared_records: dict[tuple[int, int], tuple[object, object]],
    *,
    integers: bool,
) -> str | None:
    actual_leaves, actual_spec = tree_flatten(actual)
    expected_leaves, expected_spec = tree_flatten(expected)
    if actual_spec != expected_spec or len(actual_leaves) != len(expected_leaves):
        return "the outputs differ in structure"
    for index, (a, b) in enumerate(zip(actual_leaves, expected_leaves, strict=True)):
        a_operands = _callback_tensor_values(a)
        b_operands = _callback_tensor_values(b)
        if a_operands is not None or b_operands is not None:
            if a_operands is None or b_operands is None:
                return f"leaf {index} has a different callback type"
            reason = _relative_l2_disagreement(
                a_operands,
                b_operands,
                max_relative_l2,
                compared_records,
                integers=integers,
            )
            if reason is not None:
                return f"leaf {index} callback operands: {reason}"
            continue
        a_fields = _record_field_values(a)
        b_fields = _record_field_values(b)
        if a_fields is not None or b_fields is not None:
            if type(a) is not type(b) or a_fields is None or b_fields is None:
                return f"leaf {index} has a different dataclass type"
            pair = (id(a), id(b))
            if pair in compared_records:
                continue
            # Pytree flatteners may create temporary records. Keep them alive
            # so a later sibling cannot reuse a visited pair of object IDs.
            compared_records[pair] = (a, b)
            reason = _relative_l2_disagreement(
                a_fields,
                b_fields,
                max_relative_l2,
                compared_records,
                integers=integers,
            )
            if reason is not None:
                return f"leaf {index}: {reason}"
            continue
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
                return f"leaf {index} is a tensor on one side only"
            continue
        if a.shape != b.shape or a.dtype != b.dtype:
            return (
                f"leaf {index}: {tuple(a.shape)} {a.dtype} against "
                f"{tuple(b.shape)} {b.dtype}"
            )
        if a.numel() == 0:
            continue
        if a.dtype == torch.float4_e2m1fn_x2:
            # Packed FP4 has no numeric cast (see ``_chunked_assert_close``):
            # the two runs must agree byte for byte.
            if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                return f"leaf {index} ({a.dtype}) differs"
            continue
        if not has_fractions(a):
            if integers and not torch.equal(a, b):
                return f"leaf {index} ({a.dtype}) differs"
            continue
        # A complex leaf's real and imaginary parts count as elements of their
        # own.  Float64 keeps its range (float32 would turn a large finite
        # value into an infinity); every other float dtype widens exactly.
        af, bf = (
            torch.view_as_real(t.detach().resolve_conj())
            if t.is_complex()
            else t.detach()
            for t in (a, b)
        )
        if af.dtype != torch.float64:
            af, bf = af.to(torch.float32), bf.to(torch.float32)
        finite = torch.isfinite(bf)
        # An infinity must also keep its sign: the masks alone would let -inf
        # stand for +inf, which is zeroed with the other non-finite elements.
        if (
            not torch.equal(torch.isfinite(af), finite)
            or not torch.equal(torch.isnan(af), torch.isnan(bf))
            or not torch.equal(torch.isposinf(af), torch.isposinf(bf))
        ):
            return f"leaf {index}: the non-finite elements differ"
        af = torch.where(finite, af, torch.zeros((), dtype=af.dtype, device=af.device))
        bf = torch.where(finite, bf, torch.zeros((), dtype=bf.dtype, device=bf.device))
        # The norms of the finite elements over their largest magnitude, in
        # float32 (float64 is not available everywhere): squares of values
        # near either end of the range would overflow or underflow.  The peak
        # stays a tensor: CUDA divides by a Python number through its
        # reciprocal in the tensor's dtype, which is infinite for a subnormal
        # peak.
        peak = torch.maximum(af.abs().amax(), bf.abs().amax())
        if not peak.item():
            continue
        af = (af / peak).to(torch.float32)
        bf = (bf / peak).to(torch.float32)
        scale = max(
            torch.linalg.vector_norm(af).item(), torch.linalg.vector_norm(bf).item()
        )
        relative_l2 = torch.linalg.vector_norm(af - bf).item() / scale
        if not relative_l2 <= max_relative_l2:
            return (
                f"leaf {index}: relative L2 difference {relative_l2:.3e} exceeds "
                f"{max_relative_l2:.0e}"
            )
    return None


def float_distance(
    a: torch.Tensor, b: torch.Tensor | None = None
) -> tuple[float, float]:
    """The L2 norm and the largest element of the difference of two float or complex
    tensors, both infinite where one has a NaN or an infinity that the other has not.
    Without ``b``, those of the finite numbers of ``a``."""
    x = torch.view_as_real(a.detach().resolve_conj()) if a.is_complex() else a.detach()
    x = x.to(torch.float64 if x.dtype == torch.float64 else torch.float32)
    if b is None:
        y = x.where(~x.isfinite(), 0)
    else:
        y = b.detach()
        y = torch.view_as_real(y.resolve_conj()) if b.is_complex() else y
        y = y.to(x.dtype)
    same = (x == y) | (x.isnan() & y.isnan())
    delta = (x - y).where(~same, 0)
    peak = delta.abs().amax()
    if not peak.isfinite():
        return math.inf, math.inf
    # The squares of numbers below about 1e-19 would be zero in fp32.  (A tensor divides,
    # and no Python number: see ``_relative_l2_disagreement``.)
    norm = torch.linalg.vector_norm(delta / peak) * peak if peak else peak
    return norm.item(), peak.item()


def _move(
    tensors: Iterable[torch.Tensor],
    seed: int,
    moved: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> None:
    """Write ``moved(elements, half)`` into each float tensor, where ``half`` tells
    about half of the elements.

    Masks and indices among them stay as they are: equal numbers move alike, and whole
    ones stay.  So do infinities, NaNs and the types of one byte."""
    values = []
    for tensor in tensors:
        itemsize = tensor.dtype.itemsize
        if not tensor.is_floating_point() or itemsize == 1:
            continue
        # Without the repeats of ``expand``, which are one element in memory.
        elements = tensor.detach()[
            tuple(slice(None if stride else 1) for stride in tensor.stride())
        ]
        size = elements.abs().view(_INTEGERS[itemsize])
        # The product wraps around: its sign is that of a hash of the number.
        factor = random.Random(seed).getrandbits(8 * itemsize - 2) | 1
        numbers = (elements - elements.trunc()).abs() > 0
        new = moved(elements, size * factor < 0).to(elements.dtype)
        values.append((elements, torch.where(numbers, new, elements)))
    # Last, so that an element that two of the tensors share moves once.
    for elements, new in values:
        elements.copy_(new)


_INTEGERS = {2: torch.int16, 4: torch.int32, 8: torch.int64}


def step_toward_zero(tensors: Iterable[torch.Tensor], *, seed: int = 0) -> None:
    """Move about half of the elements of each float tensor to the next number toward
    zero, in place (``_move``)."""

    def step(elements: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
        # As an integer, a float below its sign bit grows with its magnitude.
        bits = elements.view(_INTEGERS[elements.dtype.itemsize])
        return (bits - half.to(bits.dtype)).view(elements.dtype)

    _move(tensors, seed, step)


def shake(tensors: Iterable[torch.Tensor], *, seed: int, flip: bool) -> None:
    """Move the elements of each float tensor by 1/128 of themselves, in place
    (``_move``): about half of them toward zero and the others away from it, or the other
    way round (``flip``).  That is at least a rounding step of bf16, and less than what
    the accuracy check lets a float output be off by (``DEFAULT_TOL``)."""
    _move(
        tensors,
        seed,
        lambda elements, half: (
            elements * torch.where(half ^ flip, 1 - 2**-7, 1 + 2**-7)
        ),
    )


class TimeLimit(TorchDispatchMode):
    """PyTorch code that ends in time: ``seconds`` later the next operation raises
    ``TimeoutError``.  A loop of ``hl.grid`` runs its iterations one after the other in
    reference mode."""

    def __init__(self, seconds: float) -> None:
        super().__init__()
        self._end = time.monotonic() + seconds

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Sequence[type],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        if time.monotonic() > self._end:
            raise TimeoutError("the eager run takes too long")
        return func(*args, **(kwargs or {}))


_WIDER = {torch.float32: torch.float64, torch.complex64: torch.complex128}
_NARROWER = {wide: narrow for narrow, wide in _WIDER.items()}


@contextlib.contextmanager
def in_float64() -> Iterator[None]:
    """PyTorch code computes in float64 here what it would compute in fp32, on arguments
    that are ``widened``.  What fp32 rounds off comes back then.  A rounding to 16 bits
    stays, as the code asks for it, and so does that of a number made of integers alone
    (``torch.arange(8) / 3``), which only makes the result differ more from the exact one.

    The code still sees fp32 as the type, so that ``torch.finfo(x.dtype).eps`` and each
    branch on a type stay as they are.  Raises ``NotImplementedError`` for what would tell
    it more or be another number (its storage, the bits of a number, ``torch.nextafter``),
    for ``torch.tensor(0.1)``, which has rounded the number ahead of any operation, and
    for code that has tensors of float64 itself."""
    with _Fp32Names(), _Float64Numbers():
        yield


class _Float64Numbers(TorchDispatchMode):
    """Makes a tensor of float64 where an operation would make one of fp32."""

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Sequence[type],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        if func in (torch.ops.aten.nextafter.default, torch.ops.aten.view.dtype) or (
            func is torch.ops.aten.lift_fresh.default
            and cast("torch.Tensor", args[0]).dtype in _WIDER
        ):
            raise NotImplementedError(f"{func} depends on the type")
        if func in (torch.ops.aten.mm.dtype, torch.ops.aten.bmm.dtype):
            # What ``hl.dot`` runs.  It takes float64 without an ``out_dtype`` alone.
            lhs, rhs, out_dtype = cast("Any", args)
            return lhs.to(_WIDER[out_dtype]) @ rhs.to(_WIDER[out_dtype])
        args, kwargs = tree_map_only(
            torch.dtype, lambda dtype: _WIDER.get(dtype, dtype), (args, kwargs or {})
        )
        result = func(*args, **kwargs)
        # (A view and an operation in place have the type of a tensor that is wide.)
        if func.is_view or func._schema.is_mutable:
            return result
        if (
            isinstance(result, torch.Tensor)
            and result.dtype in _WIDER
            and kwargs.get("dtype") is None
            and any(argument.name == "dtype" for argument in func._schema.arguments)
        ):
            # ``torch.full([2], 0.1)`` has rounded the number.
            return func(*args, **{**kwargs, "dtype": _WIDER[result.dtype]})
        return tree_map_only(
            torch.Tensor, lambda t: t.to(_WIDER.get(t.dtype, t.dtype)), result
        )


class _Fp32Names(TorchFunctionMode):
    """Shows float64 to the code as fp32."""

    # Methods and attributes, by name: a function mode gets a getter for the latter.
    _DEPEND_ON_THE_TYPE = frozenset(
        {
            *("cdouble", "double", "element_size", "itemsize", "nbytes", "numpy"),
            *("storage", "type", "untyped_storage"),
        }
    )

    def __torch_function__(
        self,
        func: Callable[..., object],
        types: Sequence[type],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        name = getattr(func, "__name__", "")
        if name == "__get__":
            name = getattr(getattr(func, "__self__", None), "__name__", "")
        # ``x.type(dtype)`` converts.  Its other forms give or take the name of a type.
        to = args[1] if len(args) > 1 else kwargs.get("dtype")
        converts = name == "type" and isinstance(to, torch.dtype)
        asks = name in self._DEPEND_ON_THE_TYPE and not converts
        if asks or any(
            isinstance(leaf, torch.dtype) and leaf in _NARROWER
            for leaf in tree_leaves((args, kwargs))
        ):
            raise NotImplementedError(f"{name}() depends on the type")
        result = func(*args, **kwargs)
        return (
            _NARROWER.get(result, result) if isinstance(result, torch.dtype) else result
        )


def widened(args: Sequence[object]) -> Sequence[object]:
    """``args`` with a copy in float64 of each fp32 tensor.  Those that share memory
    share that of their copies."""
    dtypes: dict[torch.UntypedStorage, set[torch.dtype]] = {}
    physical = set()
    for tensor in _input_tree_leaves(args):
        if isinstance(tensor, torch.Tensor):
            storage = tensor.untyped_storage()
            dtypes.setdefault(storage, set()).add(tensor.dtype)
            if has_storage_bytes(tensor):
                physical.add(storage)
    regions = list(overlapping_storages(physical))
    for group in regions:
        shared = set().union(*(dtypes[storage] for _, storage in group))
        for _, storage in group:
            dtypes[storage] = shared
    for found in dtypes.values():
        if not found.isdisjoint(_NARROWER):
            raise NotImplementedError("the arguments have float64 themselves")
        if len(found) > 1 and not found.isdisjoint(_WIDER):
            raise NotImplementedError("two arguments share memory in two types")
    copies: dict[torch.UntypedStorage, tuple[torch.Tensor, int]] = {}
    for group in regions:
        _, first = group[0]
        dtype = next(iter(dtypes[first]))
        if dtype not in _WIDER:
            continue
        width = dtype.itemsize
        total = max(offset + storage.nbytes() for offset, storage in group)
        data = torch.empty(total // width, dtype=_WIDER[dtype], device=first.device)
        for offset, storage in group:
            if offset % width:
                raise NotImplementedError(
                    "overlapping arguments have different byte alignment"
                )
            start = offset // width
            count = storage.nbytes() // width
            source = torch.empty(0, dtype=dtype, device=first.device)
            data[start : start + count].copy_(source.set_(storage, 0, (count,), (1,)))
            copies[storage] = data, start

    def widen(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dtype not in _WIDER:
            return tensor
        storage = tensor.untyped_storage()
        if storage not in copies:
            whole = torch.empty(0, dtype=tensor.dtype, device=tensor.device)
            whole.set_(storage, 0, (storage.nbytes() // tensor.dtype.itemsize,), (1,))
            copies[storage] = whole.to(_WIDER[tensor.dtype]), 0
        data, start = copies[storage]
        view = data.as_strided(
            tensor.size(), tensor.stride(), tensor.storage_offset() + start
        )
        view = view.conj() if tensor.is_conj() else view
        return torch._neg_view(view) if tensor.is_neg() else view

    try:
        return _map_tensor_leaves(args, widen)
    finally:
        copies.clear()  # (_map_tensor_leaves leaves ``widen`` in a cycle)


def entirely_nan(t: torch.Tensor, chunk_size: int = 2**22) -> bool:
    """Whether ``t`` is a non-empty floating-point tensor of NaNs only.

    A tensor whose first element is a number returns at once.  Otherwise
    this checks chunks of ``chunk_size`` elements in logical order and stops
    at the first one holding a number.
    """
    if not (t.is_floating_point() or t.is_complex()) or t.numel() == 0:
        return False
    if not bool(torch.isnan(t[(0,) * t.dim()])):
        return False
    return all(bool(torch.isnan(chunk).all()) for chunk in _flat_chunks(t, chunk_size))


def fp4_bytes(t: torch.Tensor) -> torch.Tensor:
    """Packed fp4 as its bytes, which ``torch.equal`` compares (it has no
    fp4 kernel); any other tensor as it is."""
    return t.view(torch.uint8) if t.dtype == torch.float4_e2m1fn_x2 else t


def same_values(new: torch.Tensor, old: torch.Tensor) -> bool:
    """Whether ``new`` holds exactly ``old``'s values, a NaN matching a NaN at
    the same position: ``torch.equal`` counts a NaN unequal to itself, so a
    floating-point tensor it finds different must hold the same bytes (a
    NaN of another payload, or -0.0 against 0.0, then differs), as packed
    fp4 always must (``fp4_bytes``).  A conjugate or negative view compares
    its resolved values (the clones the baseline runs on are resolved)."""
    if torch.equal(fp4_bytes(new), fp4_bytes(old)):
        return True
    if (
        new.dtype != old.dtype
        or new.shape != old.shape
        or not (new.is_floating_point() or new.is_complex())
    ):
        return False
    new, old = (t.resolve_conj().resolve_neg() for t in (new, old))
    if new.is_complex():
        new, old = torch.view_as_real(new), torch.view_as_real(old)
    bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return torch.equal(
        new.view(bits[new.element_size()]), old.view(bits[old.element_size()])
    )


DEFAULT_TOL = 1e-2


@dataclasses.dataclass(eq=False)
class Range:
    """What each element of a bool or integer output may be, as the runs on inputs that
    hardly differ (``shake``) gave it::

        out[i, j] = acc > 0  # acc is 1e-9 in one of four million elements, or -1e-9

    The accuracy check lets a config be off by more in ``acc`` itself.

    One of two values, or any ``between`` the least and the largest of more: the larger of
    two numbers has the index of the one or of the other, and a rounded sum can be any
    number near it."""

    low: torch.Tensor
    high: torch.Tensor
    between: torch.Tensor

    @classmethod
    def of(cls, values: torch.Tensor) -> Range:
        return cls(values, values, torch.zeros_like(values, dtype=torch.bool))

    def add(self, values: torch.Tensor) -> None:
        third = (values != self.low) & (values != self.high)
        self.between |= (self.low != self.high) & third
        self.low = torch.minimum(self.low, values)
        self.high = torch.maximum(self.high, values)

    def allows(self, values: torch.Tensor) -> torch.Tensor:
        low, high, between = (
            t.to(values.device) for t in (self.low, self.high, self.between)
        )
        inside = between & (low < values) & (values < high)
        return inside | (values == low) | (values == high)

    def limit(self) -> Range | None:
        """The range for the check, in the memory of the CPU.  None if the output never
        changed, and for a bool output of which more than half did: an element that may be
        either is not compared."""
        changes = int((self.low != self.high).count_nonzero())
        if not changes or (
            self.low.dtype == torch.bool and 2 * changes > self.low.numel()
        ):
            return None
        return Range(*(t.cpu() for t in (self.low, self.high, self.between)))


TensorLimits = dict[int, tuple[float, float] | Range]


class RoundoffLimits(NamedTuple):
    outputs: TensorLimits | None = None
    args: TensorLimits | None = None


def roundoff_limits(
    expected: object, repeat: object = None, slots: list[int] | None = None
) -> TensorLimits:
    """Map flat output indices (or written argument ``slots``) to limits on
    excess in units of the capped peak ULP and relative L2. Allow twice
    the observed variation if that would still reject all zeros.
    """
    tensors, spec = tree_flatten(expected)
    other, other_spec = tree_flatten(repeat)
    limits: TensorLimits = {}
    for i, t in enumerate(tensors):
        if not isinstance(t, torch.Tensor) or (slots is not None and i not in slots):
            continue
        if t.dtype not in (torch.float16, torch.bfloat16):
            continue
        excess, l2 = 1.0, torch.finfo(t.dtype).eps / 2
        x = other[i] if spec == other_spec else None
        if _same_tensor_metadata(x, t) and not torch.equal(x, t):
            e, r = _roundoff_error(x, t)
            if math.isfinite(e) and 2 * r < 1:
                excess, l2 = max(excess, 2 * e), max(l2, 2 * r)
        limits[i] = excess, l2
    return limits


def has_fractions(t: torch.Tensor) -> bool:
    return t.is_floating_point() or t.is_complex()


def _same_tensor_metadata(a: object, b: torch.Tensor) -> TypeGuard[torch.Tensor]:
    return (
        isinstance(a, torch.Tensor)
        and a.shape == b.shape
        and a.dtype == b.dtype
        and a.device == b.device
        and a.layout == b.layout
    )


def _roundoff_error(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """Maximum excess over the default tolerance in capped peak ULPs, and relative L2."""
    size = _accuracy_chunk_size(b, 2**22)
    floor = _scaled_atol(b, DEFAULT_TOL, size, "rms")
    # A cast before cancellation can round at a larger magnitude than
    # the result. Cap its allowance so one outlier cannot hide large errors.
    peak = torch.tensor(_chunked_peak(b, size), dtype=torch.float64, device="cpu")
    allowance = min(float(_ulp(peak, b.dtype)), 8 * floor)
    dtype = torch.float32 if b.device.type in ("mps", "tpu") else torch.float64
    excess = error = norm = 0.0
    for x, y in _comparison_chunks(a, b, size):
        x, y = x.to(dtype), y.to(dtype)
        # Equal signed infinities and paired NaNs contribute nothing.
        same = (x == y) | (x.isnan() & y.isnan())
        delta = torch.where(same, 0.0, x - y)
        y = torch.where(y.isfinite(), y.abs(), 0.0)
        local = float((delta.abs() - (floor + DEFAULT_TOL * y)).amax())
        if not math.isfinite(local):
            return math.inf, math.inf
        excess = max(excess, local)
        error += float(delta.square().sum())
        norm += float(y.square().sum())
    if not norm or not math.isfinite(norm):
        return excess / allowance, math.inf if error else 0.0
    return excess / allowance, math.sqrt(error / norm)


def assert_close(
    actual: object,
    expected: object,
    atol: float,
    rtol: float,
    *,
    scale_atol_by_expected_rms: bool = False,
    atol_scale: AtolScale | None = None,
    fp8_accuracy: str = "bitwise",
    roundoff: TensorLimits | None = None,
) -> None:
    """Like torch.testing.assert_close, with packed floats and large tensor handling.

    A NaN matches a NaN at the same position (as in the fp8 ulp comparison):
    kernels whose correct output contains NaNs (a sqrt or log of negative
    inputs) must still autotune; a NaN on one side only is a mismatch.  Where
    a complex value holds a NaN on either side, its real and imaginary parts
    compare as numbers of their own (``torch.testing`` matches two complex
    values whenever either part of each is a NaN); elsewhere complex values
    compare as ``torch.testing`` compares them.

    With ``atol_scale="rms"`` (``scale_atol_by_expected_rms`` for short; used
    when the caller did not specify an explicit atol), the absolute-tolerance
    floor for each tensor leaf is
    ``atol * max(1, rms(expected))``: a near-zero element of a large reduction
    legitimately differs across accumulation orders by an amount proportional
    to the global output scale, not to the element's own magnitude, so a fixed
    elementwise atol falsely rejects every config that restructures the
    reduction (e.g. all split_k > 1 matmul configs). The scaling never
    tightens the check. On MPS and TPU, an overflow in the float32 sum
    of squares leaves the original atol in effect.

    ``roundoff`` gives selected fp16/bf16 leaves a second test when the
    default check fails. Use only with the default RMS-scaled tolerances.
    Both the maximum excess over that tolerance in capped peak ULPs and
    the leaf's relative L2 error must fit their limits.  A bool or integer
    leaf with a ``Range`` may have any value that this allows.

    With ``atol_scale="peak"`` the floor is instead
    ``atol * max(|expected|)`` over the finite elements of each floating-point
    leaf (see :class:`AccuracyCheck`); unlike the rms scaling it can tighten
    the check, down to exact equality for an all-zero leaf.

    ``fp8_accuracy`` selects how fp8 leaves are compared: ``"bitwise"`` views
    them as bytes and applies ``atol``/``rtol`` to the byte values (exact when
    both are 0); ``"ulp"`` compares dequantized values within one fp8 ulp plus
    the tolerances (see ``_assert_close_fp8_ulp``).
    """
    if scale_atol_by_expected_rms:
        if atol_scale not in (None, "rms"):
            raise ValueError(
                f"scale_atol_by_expected_rms contradicts atol_scale={atol_scale!r}"
            )
        atol_scale = "rms"
    _assert_close_records(
        actual,
        expected,
        atol,
        rtol,
        atol_scale=atol_scale,
        fp8_accuracy=fp8_accuracy,
        compared_records={},
        roundoff=roundoff,
    )


def _assert_close_records(
    actual: object,
    expected: object,
    atol: float,
    rtol: float,
    *,
    atol_scale: AtolScale | None,
    fp8_accuracy: str,
    roundoff: TensorLimits | None = None,
    compared_records: dict[tuple[int, int], tuple[object, object]],
) -> None:
    if fp8_accuracy not in FP8_ACCURACY_MODES:
        raise ValueError(
            f"fp8_accuracy must be one of {FP8_ACCURACY_MODES}, got {fp8_accuracy!r}"
        )
    actual_flat, actual_spec = tree_flatten(actual)
    expected_flat, expected_spec = tree_flatten(expected)

    if actual_spec != expected_spec:
        raise AssertionError(
            f"Output tree structure mismatch during autotuner accuracy check:\n"
            f"  actual:   {actual_spec} ({len(actual_flat)} leaves)\n"
            f"  expected: {expected_spec} ({len(expected_flat)} leaves)"
        )

    for index, (actual_leaf, expected_leaf) in enumerate(
        zip(actual_flat, expected_flat, strict=True)
    ):
        actual_operands = _callback_tensor_values(actual_leaf)
        expected_operands = _callback_tensor_values(expected_leaf)
        if actual_operands is not None or expected_operands is not None:
            if actual_operands is None or expected_operands is None:
                raise AssertionError(
                    "Output leaf type mismatch during autotuner accuracy check: "
                    f"actual is {type(actual_leaf).__name__}, expected is "
                    f"{type(expected_leaf).__name__}"
                )
            _assert_close_records(
                actual_operands,
                expected_operands,
                atol,
                rtol,
                atol_scale=atol_scale,
                fp8_accuracy=fp8_accuracy,
                compared_records=compared_records,
            )
            continue
        actual_fields = _record_field_values(actual_leaf)
        expected_fields = _record_field_values(expected_leaf)
        if actual_fields is not None or expected_fields is not None:
            if (
                type(actual_leaf) is not type(expected_leaf)
                or actual_fields is None
                or expected_fields is None
            ):
                raise AssertionError(
                    "Dataclass type mismatch during autotuner accuracy check"
                )
            pair = (id(actual_leaf), id(expected_leaf))
            if pair in compared_records:
                continue
            # Pytree flatteners may create temporary records. Keep them alive
            # so a later sibling cannot reuse a visited pair of object IDs.
            compared_records[pair] = (actual_leaf, expected_leaf)
            _assert_close_records(
                actual_fields,
                expected_fields,
                atol=atol,
                rtol=rtol,
                atol_scale=atol_scale,
                fp8_accuracy=fp8_accuracy,
                compared_records=compared_records,
            )
            continue
        actual_kind = _leaf_kind(actual_leaf)
        if actual_kind != _leaf_kind(expected_leaf):
            # Two leaves of different kinds would reach a comparison that has
            # no pair for them (a TypeError, which the autotuner does not
            # catch): a mismatch.
            raise AssertionError(
                "Output leaf type mismatch during autotuner accuracy check: "
                f"actual is {type(actual_leaf).__name__}, expected is "
                f"{type(expected_leaf).__name__}"
            )
        if actual_kind == "tensor":
            assert isinstance(actual_leaf, torch.Tensor)
            assert isinstance(expected_leaf, torch.Tensor)
            if actual_leaf.dtype in _FP8_DTYPES or expected_leaf.dtype in _FP8_DTYPES:
                if actual_leaf.dtype != expected_leaf.dtype:
                    # Two fp8 formats (or fp8 against bytes) can share a bit
                    # pattern for different values.
                    raise AssertionError(
                        "Tensor dtype mismatch during autotuner accuracy check: "
                        f"{actual_leaf.dtype} != {expected_leaf.dtype}"
                    )
                if fp8_accuracy == "bitwise":
                    if atol or rtol:
                        # Byte tolerances would let a value one byte from inf
                        # or NaN pass against it.
                        _assert_non_finite_bytes_match(actual_leaf, expected_leaf)
                    _chunked_assert_close(
                        actual_leaf.view(torch.uint8),
                        expected_leaf.view(torch.uint8),
                        atol=atol,
                        rtol=rtol,
                    )
                    continue
                _assert_close_fp8_ulp(
                    actual_leaf,
                    expected_leaf,
                    atol=atol,
                    rtol=rtol,
                    atol_scale=atol_scale,
                )
                continue
            if (
                actual_leaf.is_complex()
                and actual_leaf.dtype == expected_leaf.dtype
                and actual_leaf.shape == expected_leaf.shape
                and actual_leaf.device == expected_leaf.device
            ):
                _assert_complex_nan_parts_close(
                    actual_leaf, expected_leaf, atol=atol, rtol=rtol
                )
            _chunked_assert_close(
                actual_leaf,
                expected_leaf,
                atol=atol,
                rtol=rtol,
                atol_scale=atol_scale,
                roundoff=roundoff.get(index) if roundoff else None,
            )
        elif actual_kind == "str":
            if actual_leaf != expected_leaf:
                raise AssertionError(
                    f"string mismatch {actual_leaf} vs {expected_leaf}"
                )
        elif _is_number(actual_leaf) and _is_number(expected_leaf):
            if (
                isinstance(actual_leaf, complex)
                and isinstance(expected_leaf, complex)
                and any(
                    math.isnan(part)
                    for value in (actual_leaf, expected_leaf)
                    for part in (value.real, value.imag)
                )
            ):
                actual_leaf = (actual_leaf.real, actual_leaf.imag)
                expected_leaf = (expected_leaf.real, expected_leaf.imag)
            _assert_close_equal_nan(actual_leaf, expected_leaf, atol=atol, rtol=rtol)
        elif actual_leaf != expected_leaf:
            # Leaves torch.testing has no comparison for (a torch.dtype, None)
            # must be equal.
            raise AssertionError(
                "Leaf mismatch during autotuner accuracy check: "
                f"{actual_leaf!r} vs {expected_leaf!r}"
            )


def _is_number(leaf: object) -> bool:
    # The scalars torch.testing.assert_close pairs.
    return isinstance(leaf, (int, float, complex, np.number))


def _can_flatten_as_view(t: torch.Tensor) -> bool:
    # Even x[:, ::2] can flatten without a copy if x has even width.
    step = None
    for size, stride in zip(reversed(t.shape), reversed(t.stride()), strict=True):
        if size > 1:
            if step is not None and stride != step:
                return False
            step = stride * size
    return True


def _copy_flat_slice(t: torch.Tensor, start: int, out: torch.Tensor) -> None:
    """Copy t.reshape(-1)[start:start + out.numel()] directly into out."""
    inner = t.numel() // t.size(0)
    first, offset = divmod(start, inner)
    end, tail = divmod(start + out.numel(), inner)
    if first == end:
        _copy_flat_slice(t[first], offset, out)
        return

    # Copy complete leading indices together. Only the edges need to
    # descend a dimension, e.g. a chunk spanning x[0, 3:] through x[7, :2].
    if offset:
        count = inner - offset
        _copy_flat_slice(t[first], offset, out[:count])
        out = out[count:]
        first += 1
    if first < end:
        middle = t[first:end]
        out[: middle.numel()].view_as(middle).copy_(middle)
    if tail:
        _copy_flat_slice(t[end], 0, out[-tail:])


def _flat_chunks(t: torch.Tensor, chunk_size: int) -> Iterator[torch.Tensor]:
    """Yield the slices of t.reshape(-1), copying at most one chunk at a time.

    Flattening x[:, 1:] or x.T before slicing can exhaust device memory
    before the scan begins. Keep the same flat intervals even when
    their boundaries fall inside multiple dimensions.
    """
    if (
        t.numel() <= chunk_size
        or t.device.type == "tpu"
        or t.is_quantized
        or t.is_contiguous()
        or _can_flatten_as_view(t)
    ):
        flat = t.reshape(-1)
        for start in range(0, flat.numel(), chunk_size):
            yield flat[start : start + chunk_size]
        return

    for start in range(0, t.numel(), chunk_size):
        chunk = t.new_empty((min(chunk_size, t.numel() - start),))
        _copy_flat_slice(t, start, chunk)
        yield chunk


def _comparison_chunks(
    actual: torch.Tensor, expected: torch.Tensor, chunk_size: int
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    return zip(
        _flat_chunks(actual, chunk_size),
        _flat_chunks(expected, chunk_size),
        strict=True,
    )


def _assert_non_finite_bytes_match(
    actual: torch.Tensor, expected: torch.Tensor, chunk_size: int = 2**22
) -> None:
    """Every position where either fp8 tensor is inf or NaN holds the same
    byte in both."""
    if actual.shape != expected.shape:
        raise AssertionError(
            f"Tensor shape mismatch during autotuner accuracy check: "
            f"{tuple(actual.shape)} != {tuple(expected.shape)}"
        )
    if actual.device != expected.device:
        actual = actual.to(expected.device)
    chunk_size = _accuracy_chunk_size(expected, chunk_size)
    for a8, b8 in _comparison_chunks(actual, expected, chunk_size):
        non_finite = ~torch.isfinite(a8.to(torch.float32)) | ~torch.isfinite(
            b8.to(torch.float32)
        )
        if not torch.equal(
            a8.view(torch.uint8)[non_finite], b8.view(torch.uint8)[non_finite]
        ):
            raise AssertionError(
                "fp8 tensors differ at an inf or NaN element during autotuner "
                f"accuracy check (dtype={expected.dtype})"
            )


def _assert_complex_nan_parts_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    atol: float,
    rtol: float,
    chunk_size: int = 2**22,
) -> None:
    """Compare, part by part, the complex values of ``actual`` and
    ``expected`` (same dtype and shape) that hold a NaN on either side: a NaN
    must face a NaN in the same part, and the other part must be close.
    ``torch.testing`` counts two complex values equal under ``equal_nan``
    whenever either part of each is a NaN, so ``NaN+1j`` would match
    ``NaN+999j``; the other values are left to it.  Chunked as
    ``_chunked_assert_close`` is."""
    for i, (a, b) in enumerate(_comparison_chunks(actual, expected, chunk_size)):
        actual_chunk = torch.view_as_real(a.resolve_conj())
        expected_chunk = torch.view_as_real(b.resolve_conj())
        nan = actual_chunk.isnan().any(-1) | expected_chunk.isnan().any(-1)
        if not nan.any():
            continue
        close = torch.isclose(
            actual_chunk[nan],
            expected_chunk[nan],
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        ).all(-1)
        if not bool(close.all()):
            index = int(nan.nonzero()[int((~close).nonzero()[0, 0]), 0])
            raise AssertionError(
                "Complex values holding a NaN differ in a part during autotuner "
                f"accuracy check, first at flat index {i * chunk_size + index}: actual "
                f"{complex(*actual_chunk[index].tolist())}, expected "
                f"{complex(*expected_chunk[index].tolist())}"
            )


def _leaf_kind(leaf: object) -> str:
    if isinstance(leaf, torch.Tensor):
        return "tensor"
    if isinstance(leaf, str):
        return "str"
    if _is_function_leaf(leaf):
        return "function"
    return "other"


def _is_function_leaf(leaf: object) -> bool:
    return callable(leaf) or isinstance(leaf, PortableFunction)


def _callback_tensor_values(value: object) -> tuple[torch.Tensor, ...] | None:
    # Functions themselves are not writable kernel outputs, but their captured
    # tensors are operands. Reuse cloning's cycle-safe traversal without calling
    # the callback or comparing its code, opaque metadata, or Python identity.
    if not _is_function_leaf(value):
        return None
    if not isinstance(value, (types.FunctionType, PortableFunction)):
        # Arbitrary callable objects retain their existing opaque contract.
        return ()
    return tuple(
        leaf for leaf in _input_tree_leaves(value) if isinstance(leaf, torch.Tensor)
    )


def _record_field_values(value: object) -> dict[str, object] | None:
    if (
        dataclasses.is_dataclass(value)
        and not isinstance(value, type)
        and not _is_function_leaf(value)
    ):
        return {
            field.name: getattr(value, field.name)
            for field in dataclasses.fields(value)
        }
    return None


def tensor_dtypes(value: object) -> set[torch.dtype]:
    """Dtypes of tensor leaves visited by the accuracy comparison.

    Registered pytrees keep their flattening contract; otherwise opaque records
    expose only the same declared fields as comparison. Retain visited records
    through this walk so cycles terminate and ephemeral pytree children cannot
    reuse a visited object's identity. No records or pytrees are rebuilt.
    """
    dtypes: set[torch.dtype] = set()
    records: dict[int, object] = {}

    def collect(tree: object) -> None:
        for leaf in tree_flatten(tree)[0]:
            if isinstance(leaf, torch.Tensor):
                dtypes.add(leaf.dtype)
            elif id(leaf) not in records:
                operands = _callback_tensor_values(leaf)
                if operands is not None:
                    dtypes.update(tensor.dtype for tensor in operands)
                    continue
                fields = _record_field_values(leaf)
                if fields is not None:
                    records[id(leaf)] = leaf
                    collect(fields)

    collect(value)
    return dtypes


def _assert_close(actual: object, expected: object, atol: float, rtol: float) -> None:
    assert_close(actual, expected, atol=atol, rtol=rtol)


@dataclasses.dataclass(frozen=True)
class AccuracyCheck:
    """An ``autotune_baseline_accuracy_check_fn`` built from plain tolerances.

    It compares every output (and mutated argument) of a candidate with the
    baseline's as the default check does (:func:`assert_close`), with the
    tolerances given here instead of the ``autotune_baseline_*`` settings:

    - ``atol_scale=None``: ``|actual - expected| <= atol + rtol * |expected|``
      elementwise.
    - ``atol_scale="rms"``: ``atol`` is scaled per tensor to
      ``atol * max(1, rms(expected))``, the default check's scaling:
      ``AccuracyCheck(atol=1e-2, rtol=1e-2, atol_scale="rms")`` selects the ordinary
      elementwise test alone, without the default fp16/bf16 roundoff check.
    - ``atol_scale="peak"``: ``atol`` is scaled per tensor to
      ``atol * max(|expected|)``.  Rounding error in low-precision outputs and
      accumulation-order differences scale with a tensor's peak; with
      ``rtol=0`` this accepts correct heavy-tailed outputs, such as bf16
      attention gradients whose peak is tens of times their rms, that a fixed
      elementwise tolerance rejects.  An all-zero tensor that is not fp8
      must match exactly (an fp8 one under ``"ulp"`` still gets one ulp).

    Scaling applies to floating-point tensors and ignores non-finite baseline
    elements, which must match exactly (a NaN matches a NaN).  Integer and
    bool tensors get the unscaled tolerances, as in the default check (exact
    when ``rtol=0`` and ``atol < 1``); packed fp4 tensors must match byte for
    byte.
    ``fp8_accuracy`` selects how fp8 tensors are compared (see
    :func:`assert_close`) in place of the ``autotune_fp8_accuracy`` setting
    (``HELION_AUTOTUNE_FP8_ACCURACY``), which this check ignores like the
    ``autotune_baseline_*`` tolerances, so that equal checks behave the same
    in every process; as with the settings, ``atol=0`` with ``rtol=0``
    compares them bitwise whatever it says.

    Unlike an arbitrary callback, this check is Helion's own code, so the
    autotune cache keys it by its fields (and ``VERSION``, bumped whenever its
    behavior changes): a config tuned under one check is reused across
    processes under an equal check and never under a different one.
    """

    atol: float
    rtol: float
    atol_scale: AtolScale | None = None
    fp8_accuracy: Literal["ulp", "bitwise"] = "ulp"
    # Bump whenever a behavior reachable from ``assert_close`` changes: cached
    # autotune results are keyed by it, and the loose cache key holds no hash
    # of Helion's source.
    VERSION: ClassVar[int] = 5

    def __post_init__(self) -> None:
        for name in ("atol", "rtol"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"AccuracyCheck {name} must be a non-negative finite number, "
                    f"got {value!r}"
                )
        if self.atol_scale not in (None, "rms", "peak"):
            raise ValueError(
                "AccuracyCheck atol_scale must be None, 'rms' or 'peak', "
                f"got {self.atol_scale!r}"
            )
        if self.fp8_accuracy not in FP8_ACCURACY_MODES:
            raise ValueError(
                f"AccuracyCheck fp8_accuracy must be one of {FP8_ACCURACY_MODES}, "
                f"got {self.fp8_accuracy!r}"
            )

    @property
    def effective_fp8_accuracy(self) -> str:
        """The fp8 mode the check runs: ``"bitwise"`` under zero tolerances."""
        if self.atol == 0 and self.rtol == 0:
            return "bitwise"
        return self.fp8_accuracy

    def cache_policy(self) -> dict[str, object]:
        """Plain data identifying this check for autotune cache keys."""
        return {
            "check": "accuracy_check",
            "version": self.VERSION,
            "atol": float(self.atol),
            "rtol": float(self.rtol),
            "atol_scale": self.atol_scale,
            "fp8_accuracy": self.effective_fp8_accuracy,
        }

    def __call__(self, actual: object, expected: object) -> None:
        assert_close(
            actual,
            expected,
            atol=self.atol,
            rtol=self.rtol,
            atol_scale=self.atol_scale,
            fp8_accuracy=self.effective_fp8_accuracy,
        )


def keyable_accuracy_check(settings: Settings) -> AccuracyCheck | None:
    """The ``autotune_baseline_accuracy_check_fn`` of ``settings`` when the
    autotune cache can key it: an :class:`AccuracyCheck` (not a subclass,
    which may override ``__call__``)."""
    check = settings.autotune_baseline_accuracy_check_fn
    return check if type(check) is AccuracyCheck else None


_RMS_CACHE_ATTR = "_helion_accuracy_rms"
_PEAK_CACHE_ATTR = "_helion_accuracy_peak"
_TPU_ACCURACY_CHUNK_ELEMENTS = 2**26


def _accuracy_chunk_size(t: torch.Tensor, requested: int) -> int:
    if t.device.type == "tpu":
        return max(requested, _TPU_ACCURACY_CHUNK_ELEMENTS)
    return requested


def _finite_sum_of_squares(chunk: torch.Tensor) -> tuple[float, int]:
    """Sum of squares over the finite elements of ``chunk`` and their count."""
    finite = torch.isfinite(chunk)
    squares = torch.where(finite, chunk, torch.zeros_like(chunk)).square()
    return float(squares.sum()), int(finite.sum())


def _memoized(t: torch.Tensor, attr: str, compute: Callable[[], float]) -> float:
    """``compute()`` memoized on ``t`` under ``attr``, keyed by its mutation
    version: the autotuner compares hundreds of candidates against one fixed
    baseline per run.  Inference tensors have no version counter, so they are
    not memoized."""
    if t.is_inference():
        return compute()
    cached = getattr(t, attr, None)
    if cached is not None and cached[0] == t._version:
        return cached[1]
    value = compute()
    setattr(t, attr, (t._version, value))
    return value


def _chunked_rms(t: torch.Tensor, chunk_size: int) -> float:
    """RMS of the finite elements of ``t`` (0.0 when there are none).

    Masked positions of a baseline output (``-inf`` scores, ``inf`` log-space
    sentinels) are excluded: they carry no information about the output's
    scale, and a single one would otherwise make the RMS non-finite and
    silently drop the caller back to the unscaled atol floor for the whole
    tensor. The comparison itself still requires every non-finite position to
    match exactly (``torch.testing.assert_close`` never tolerates ``inf``
    against a finite element).
    """
    return _memoized(t, _RMS_CACHE_ATTR, lambda: _compute_rms(t, chunk_size))


def _compute_rms(t: torch.Tensor, chunk_size: int) -> float:
    if t.numel() == 0:
        return 0.0
    if t.device.type == "tpu":
        # XLA fuses the conversion, mask, square, and reduction. Keeping the
        # whole reduction on device avoids one host synchronization per chunk.
        total, count = _finite_sum_of_squares(t.reshape(-1).to(torch.float32))
        return math.sqrt(total / count) if count else 0.0
    chunk_size = _accuracy_chunk_size(t, chunk_size)
    # Accumulate in float64 to avoid overflow for float32 and narrower
    # inputs. MPS has no float64, so it accumulates in float32.
    acc_dtype = torch.float32 if t.device.type in ("mps", "tpu") else torch.float64
    total = 0.0
    count = 0
    for chunk in _flat_chunks(t, chunk_size):
        chunk_total, chunk_count = _finite_sum_of_squares(chunk.to(acc_dtype))
        total += chunk_total
        count += chunk_count
    if math.isinf(total) and t.dtype == torch.float64:
        # A finite value such as 1e200 can overflow when squared. Retry
        # only on overflow so finite sums keep their original rounding.
        # Map the peak into [2, 4) with a power of two. Even for the largest
        # float64 the multiplier is then normal (2**-1022).
        peak = _compute_peak(t, chunk_size)
        scale = math.ldexp(1.0, 2 - math.frexp(peak)[1])
        total = 0.0
        for chunk in _flat_chunks(t, chunk_size):
            chunk_total, _ = _finite_sum_of_squares(chunk * scale)
            total += chunk_total
        # Rounding must not push the result past the largest finite value.
        return min(peak, math.sqrt(total / count) / scale)
    return math.sqrt(total / count) if count else 0.0


def _chunked_peak(t: torch.Tensor, chunk_size: int) -> float:
    """Largest magnitude of the finite elements of ``t`` (0.0 when there are
    none), memoized on the tensor like ``_chunked_rms``."""
    return _memoized(t, _PEAK_CACHE_ATTR, lambda: _compute_peak(t, chunk_size))


def _compute_peak(t: torch.Tensor, chunk_size: int) -> float:
    chunk_size = _accuracy_chunk_size(t, chunk_size)
    peak = 0.0
    for chunk in _flat_chunks(t, chunk_size):
        if chunk.dtype != torch.float64:
            chunk = chunk.to(torch.float32)
        magnitude = torch.where(
            torch.isfinite(chunk), chunk.abs(), torch.zeros_like(chunk)
        )
        peak = max(peak, float(magnitude.max()))
    return peak


def _scaled_atol(
    expected: torch.Tensor,
    atol: float,
    chunk_size: int,
    atol_scale: AtolScale | None,
) -> float:
    """``atol`` scaled by the expected tensor's scale (see ``assert_close``)."""
    if atol_scale == "rms":
        rms = _chunked_rms(expected, chunk_size)
        # On MPS and TPU the float32 sum can still overflow. Keep
        # the unscaled floor in that case.
        if math.isfinite(rms):
            return atol * max(1.0, rms)
    elif atol_scale == "peak":
        return atol * _chunked_peak(expected, chunk_size)
    return atol


def _ulp(magnitude: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The spacing of ``dtype`` at each non-negative floating-point ``magnitude``.

    ``magnitude = m * 2**e`` with ``m`` in [0.5, 1) puts it in the binade whose
    spacing is ``eps * 2**(e - 1)``; below the smallest normal the spacing is
    the subnormal step ``eps * smallest_normal``.  ``frexp`` is exact, unlike a
    ``log2`` of an exact power of two.
    """
    finfo = torch.finfo(dtype)
    _, exponent = torch.frexp(magnitude.clamp_min(finfo.smallest_normal))
    return torch.ldexp(torch.full_like(magnitude, finfo.eps), exponent - 1)


def _unravel_index(index: int, shape: torch.Size) -> tuple[int, ...]:
    result = []
    for size in reversed(shape):
        index, coordinate = divmod(index, max(int(size), 1))
        result.append(coordinate)
    return tuple(reversed(result))


def _assert_close_fp8_ulp(
    actual: torch.Tensor,
    expected: torch.Tensor,
    atol: float,
    rtol: float,
    chunk_size: int = 2**22,
    atol_scale: AtolScale | None = None,
) -> None:
    """Compare two fp8 tensors on their dequantized values.

    A bitwise fp8 comparison pins every knob that changes the rounding of an
    intermediate the kernel quantizes to fp8: an online softmax that stores
    ``P`` as fp8 moves 5-25% of its outputs by exactly one bucket when the
    reduction blocking (hence the running max) changes, while its accuracy
    against an fp32 reference is unchanged.  The byte view also cannot carry a
    tolerance (a sign flip of a near-zero value reads as a distance >= 128).

    Every element must satisfy ``|a - b| <= ulp(max(|a|, |b|)) + atol + rtol * |b|``
    with ``atol`` scaled by ``max(1, rms(b))`` or ``max(|b|)`` when requested: one ulp admits
    the single-bucket flips, the tolerances cover near-zero elements of a
    large reduction whose few-ulp distance is small against the output scale.
    The bound applies between finite values: a NaN must match a NaN and an
    infinity the same infinity.  ``float8_e8m0fnu`` has no mantissa, so its
    one ulp is one exponent step (a byte distance of one), and it takes no
    tolerance: the RMS-scaled default atol would let multi-step exponent
    errors of a scale-factor output through.

    The differing elements must additionally not be systematically
    one-directional: reordering noise flips values up and down in equal
    measure, whereas a rounding-mode or scale difference moves them one way,
    so a sign imbalance beyond half the flips (plus a four-sigma binomial
    margin) is rejected even though each element passes the one-ulp bound.
    """
    if actual.shape != expected.shape:
        raise AssertionError(
            f"Tensor shape mismatch during autotuner accuracy check: "
            f"{tuple(actual.shape)} != {tuple(expected.shape)}"
        )
    if actual.dtype != expected.dtype:
        raise AssertionError(
            "Tensor dtype mismatch during autotuner accuracy check: "
            f"{actual.dtype} != {expected.dtype}"
        )
    if actual.device != expected.device:
        actual = actual.to(expected.device)
    dtype = expected.dtype
    atol = _scaled_atol(expected, atol, chunk_size, atol_scale)
    chunk_size = _accuracy_chunk_size(expected, chunk_size)
    total = expected.numel()
    mismatches = 0
    non_finite_mismatches = 0
    up = 0
    down = 0
    worst_rank = -1.0
    worst_index = 0
    worst_diff = worst_actual = worst_expected = 0.0
    for i, (a8, b8) in enumerate(_comparison_chunks(actual, expected, chunk_size)):
        a = a8.to(torch.float32)
        b = b8.to(torch.float32)
        both_nan = torch.isnan(a) & torch.isnan(b)
        equal = a == b
        diff = (a - b).abs()
        if dtype is torch.float8_e8m0fnu:
            distance = (
                a8.view(torch.uint8).to(torch.int16)
                - b8.view(torch.uint8).to(torch.int16)
            ).abs()
            within = distance <= 1
        else:
            tolerance = _ulp(torch.maximum(a.abs(), b.abs()), dtype) + atol
            if rtol:
                tolerance = tolerance + rtol * b.abs()
            within = diff <= tolerance
        # The bound relates finite values only: against an infinite baseline
        # element ``rtol * |b|`` is infinite, and the e8m0 NaN (byte 255) is
        # one byte from 2**127.  A matching infinity passes as ``equal``.
        finite = torch.isfinite(a) & torch.isfinite(b)
        bad = ~(equal | both_nan | (finite & within))
        n_bad = int(bad.sum())
        if n_bad:
            mismatches += n_bad
            non_finite_mismatches += int((bad & ~finite).sum())
            # A NaN against a number has a NaN difference; rank it with the
            # infinite ones above every finite excess so the report names it.
            excess = torch.where(bad, diff, torch.zeros_like(diff)).nan_to_num(
                nan=math.inf, posinf=math.inf
            )
            local = int(excess.argmax())
            rank = float(excess[local])
            if rank > worst_rank:
                worst_rank = rank
                worst_index = i * chunk_size + local
                worst_diff = float(diff[local])
                worst_actual, worst_expected = float(a[local]), float(b[local])
        differs = ~(equal | both_nan)
        up += int((differs & (a > b)).sum())
        down += int((differs & (a < b)).sum())
    if mismatches:
        reasons = []
        if mismatches > non_finite_mismatches:
            reasons.append(
                "by more than one ulp (one exponent step: no tolerance applies)"
                if dtype is torch.float8_e8m0fnu
                else "by more than one ulp plus the tolerance "
                f"(atol={atol:.3g}, rtol={rtol:.3g})"
            )
        if non_finite_mismatches:
            reasons.append("in NaN or infinite elements, which must match exactly")
        non_finite = (
            f", {non_finite_mismatches} of them NaN or infinite"
            if non_finite_mismatches
            else ""
        )
        raise AssertionError(
            f"fp8 tensors of dtype {dtype} differ {' and '.join(reasons)}!\n\n"
            f"Mismatched elements: {mismatches} / {total} "
            f"({100.0 * mismatches / max(total, 1):.1f}%){non_finite}\n"
            f"Greatest absolute difference: {worst_diff} at index "
            f"{_unravel_index(worst_index, expected.shape)} "
            f"(actual {worst_actual}, expected {worst_expected})"
        )
    flips = up + down
    if abs(up - down) > 0.5 * flips + 4.0 * math.sqrt(flips) + 1.0:
        raise AssertionError(
            "fp8 one-ulp differences are systematically one-directional "
            f"(dtype={dtype})!\n\n"
            f"Elements above the baseline: {up}, below: {down}, of {total}; "
            "reordering noise flips values both ways, a biased imbalance "
            "indicates a rounding or scale difference."
        )


def _chunked_assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    atol: float,
    rtol: float,
    chunk_size: int = 2**22,
    atol_scale: AtolScale | None = None,
    roundoff: tuple[float, float] | Range | None = None,
) -> None:
    """Memory-efficient assert_close for large tensors."""
    if actual.shape != expected.shape:
        raise AssertionError(
            f"Tensor shape mismatch during autotuner accuracy check: "
            f"{tuple(actual.shape)} != {tuple(expected.shape)}"
        )
    if isinstance(roundoff, Range):
        allowed = roundoff.allows(actual)
        expected = torch.where(allowed, actual, expected).to(expected.dtype)
        roundoff = None
    if torch.float4_e2m1fn_x2 in (actual.dtype, expected.dtype):
        if actual.dtype != expected.dtype:
            raise AssertionError(
                "Tensor dtype mismatch during autotuner accuracy check: "
                f"{actual.dtype} != {expected.dtype}"
            )
        # Packed FP4 has no numeric cast to the RMS accumulator dtype. Check
        # the storage exactly; byte-distance tolerances do not measure FP4
        # numeric error, and input mutation checks must preserve both nibbles.
        actual = actual.view(torch.uint8)
        expected = expected.view(torch.uint8)
        atol = rtol = 0.0
    if expected.dtype.is_floating_point:
        atol = _scaled_atol(expected, atol, chunk_size, atol_scale)
    if (
        actual.device.type == "tpu"
        and actual.dtype == expected.dtype
        and actual.device == expected.device
        and (
            _allclose_equal_nan(actual, expected, atol=atol, rtol=rtol)
            if actual.dtype.is_floating_point or actual.dtype.is_complex
            else torch.equal(actual, expected)
        )
    ):
        return
    if (roundoff is None and actual.numel() <= chunk_size) or not _same_tensor_metadata(
        actual, expected
    ):
        _assert_close_equal_nan(actual, expected, atol=atol, rtol=rtol)
        return
    if actual.device.type == "tpu":
        # ``torch.testing.assert_close`` copies each TPU chunk to the host to
        # construct its diagnostic. Compare on device first and transfer only
        # the scalar result. A larger chunk amortizes TPU dispatch overhead while
        # keeping temporary tensors bounded.
        chunk_size = _accuracy_chunk_size(actual, chunk_size)
    for actual_chunk, expected_chunk in _comparison_chunks(
        actual, expected, chunk_size
    ):
        if actual.device.type == "tpu" or roundoff is not None:
            if actual.dtype.is_floating_point or actual.dtype.is_complex:
                if _allclose_equal_nan(
                    actual_chunk, expected_chunk, atol=atol, rtol=rtol
                ):
                    continue
            elif torch.equal(actual_chunk, expected_chunk):
                continue
        if roundoff is not None:
            # A reduction can straddle a bf16 midpoint. A subtraction after
            # rounding can magnify one step relative to the final result.
            excess, l2 = _roundoff_error(actual, expected)
            if excess <= roundoff[0] and l2 <= roundoff[1]:
                return
            if actual.numel() <= chunk_size:
                actual_chunk, expected_chunk = actual, expected
        _assert_close_equal_nan(actual_chunk, expected_chunk, atol=atol, rtol=rtol)
