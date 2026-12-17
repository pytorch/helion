from __future__ import annotations

import pytest
import torch

import helion
from helion import exc
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
import helion.language as hl

pytestmark = pytest.mark.cpu_only

# What the refusal says of a bool entry, by what is known of its value.
_READING = "beside slices and integers True adds an axis and False an empty dim; "
_KNOWN = _READING + "write int(...) for the index or None for that axis)"
_TRUE = "the bool True (PyTorch reads a bool as a mask, not as the index 1: " + _KNOWN
_FALSE = "the bool False (PyTorch reads a bool as a mask, not as the index 0: " + _KNOWN
_UNKNOWN = (
    "a bool (PyTorch reads a bool as a mask, not as an index: "
    + _READING
    + "write None for that axis, or pass the index as an int)"
)
# What a subscript says of a bool tensor.
_MASK = "Boolean mask indexing (tensor[boolean_mask])"


def _subscript_entry(x: torch.Tensor, kind: hl.constexpr, pick: bool) -> torch.Tensor:
    """One device subscript that holds a bool entry (or, for ``integer``,
    the integer of one)."""
    flag = True
    off = False
    out = torch.zeros_like(x)

    def column(source, rows, which):
        return source[rows, which]

    for tile in hl.tile(x.size(0)):
        if kind == "load":
            out[tile, 0] = x[tile, True]
        elif kind == "load_false":
            out[tile, 0] = x[tile, False]
        elif kind == "first":
            out[tile, 0] = x[True, tile][:, 0]
        elif kind == "middle":
            out[tile, :] = x[tile, True, :]
        elif kind == "name":
            out[tile, 0] = x[tile, flag]
        elif kind == "name_false":
            out[tile, 0] = x[tile, off]
        elif kind == "comparison":
            out[tile, 0] = x[tile, x.size(1) > 2]
        elif kind == "argument":
            out[tile, 0] = x[tile, pick]
        elif kind == "store":
            out[tile, True] = x[tile, 1]
        elif kind == "augmented":
            out[tile, True] += x[tile, 1]
        elif kind == "helper":
            out[tile, 0] = column(x, tile, True)
        elif kind == "list_false":
            out[tile, 0] = hl.load(x, [tile, False])
        elif kind == "list_first":
            out[0, tile] = hl.load(x, [True, tile])
        else:
            out[tile, 0] = x[tile, int(flag)]
    return out


@skipIfRefEager("checks a compile-time error, which ref mode does not raise")
def test_bool_entry_of_a_device_subscript_is_refused():
    """For PyTorch a bool entry is a mask of no dims (``True`` adds an axis,
    ``False`` an empty one), not the index 0 or 1 that device code took it
    for.  It is refused in every position, as a literal and by name, in a
    load and in a store; ``int(flag)`` is the index."""
    kernel = helion.kernel(
        _subscript_entry, static_shapes=True, config=helion.Config(block_sizes=[2])
    )
    x = torch.arange(12.0).reshape(4, 3)
    kinds = {
        "load": _TRUE,
        "load_false": _FALSE,
        "first": _TRUE,
        "middle": _TRUE,
        "name": _TRUE,
        "name_false": _FALSE,
        "comparison": _TRUE,
        "argument": _UNKNOWN,
        "store": _TRUE,
        "augmented": _TRUE,
        "helper": _TRUE,
        "list_false": _FALSE,
        "list_first": _TRUE,
    }
    with cpu_render_target():
        for kind, text in kinds.items():
            with pytest.raises(exc.InvalidIndexingType) as refusal:
                kernel.bind((x, kind, True))
            assert text in str(refusal.value), kind
        # The integer of a bool is an index, and compiles.
        bound = kernel.bind((x, "integer", True))
        assert bound.to_code(bound.config_spec.default_config())


# Every call that reads or writes through a device index.  Each types its
# index on a path of its own (a subscript's key types, a raw index list's
# values, the checks of ``hl.subscript`` and of the remote copy), which is
# how a bool got through some of them and not others.  ``hl.prefetch``
# takes a device index too and is not among them: it changes no result.
_ENTRY_POINTS = (
    "subscript load",
    "subscript store",
    "hl.load",
    "hl.store",
    "hl.atomic_add",
    "hl.atomic_xchg",
    "hl.atomic_and",
    "hl.atomic_or",
    "hl.atomic_xor",
    "hl.atomic_max",
    "hl.atomic_min",
    "hl.atomic_cas",
    "hl.subscript",
    "remote copy source",
    "remote copy destination",
)
# The forms of the entry that are refused, and with what.
_REFUSED = {
    "literal": (exc.InvalidIndexingType, _TRUE),
    "name": (exc.InvalidIndexingType, _TRUE),
    "unknown": (exc.InvalidIndexingType, _UNKNOWN),
    "mask": (exc.DataDependentOutputShapeNotSupported, _MASK),
}


def _entry_point(
    x: torch.Tensor,
    keep: torch.Tensor,
    pick: bool,
    api: hl.constexpr,
    form: hl.constexpr,
) -> torch.Tensor:
    """One device index at the entry point ``api``.  By ``form`` one entry
    of it is the literal ``True``, a name bound to ``True``, a bool whose
    value is not known, a bool tensor, or (``index``) an integer (``None``
    for ``hl.subscript``, which takes no integer on every backend)."""
    flag = True
    if form == "name":
        entry = flag
    elif form == "unknown":
        entry = pick
    elif form == "mask":
        entry = keep
    else:
        entry = 1
    out = torch.zeros_like(x)
    ix = x.to(torch.int32)
    iout = torch.zeros_like(ix)
    wide = torch.zeros([x.size(0), 1, x.size(1)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        if api == "subscript load":
            if form == "literal":
                out[tile, 0] = x[tile, True]
            else:
                out[tile, 0] = x[tile, entry]
        elif api == "subscript store":
            if form == "literal":
                out[tile, True] = x[tile, 1]
            else:
                out[tile, entry] = x[tile, 1]
        elif api == "hl.load":
            if form == "literal":
                out[tile, 0] = hl.load(x, [tile, True])
            else:
                out[tile, 0] = hl.load(x, [tile, entry])
        elif api == "hl.store":
            if form == "literal":
                hl.store(out, [tile, True], x[tile, 1])
            else:
                hl.store(out, [tile, entry], x[tile, 1])
        elif api == "hl.prefetch":
            if form == "literal":
                hl.prefetch(x, [tile, True])
            else:
                hl.prefetch(x, [tile, entry])
            out[tile, 0] = x[tile, 1]
        elif api == "hl.atomic_add":
            if form == "literal":
                hl.atomic_add(out, [tile, True], x[tile, 1])
            else:
                hl.atomic_add(out, [tile, entry], x[tile, 1])
        elif api == "hl.atomic_xchg":
            if form == "literal":
                hl.atomic_xchg(out, [tile, True], x[tile, 1])
            else:
                hl.atomic_xchg(out, [tile, entry], x[tile, 1])
        elif api == "hl.atomic_and":
            if form == "literal":
                hl.atomic_and(iout, [tile, True], ix[tile, 1])
            else:
                hl.atomic_and(iout, [tile, entry], ix[tile, 1])
        elif api == "hl.atomic_or":
            if form == "literal":
                hl.atomic_or(iout, [tile, True], ix[tile, 1])
            else:
                hl.atomic_or(iout, [tile, entry], ix[tile, 1])
        elif api == "hl.atomic_xor":
            if form == "literal":
                hl.atomic_xor(iout, [tile, True], ix[tile, 1])
            else:
                hl.atomic_xor(iout, [tile, entry], ix[tile, 1])
        elif api == "hl.atomic_max":
            if form == "literal":
                hl.atomic_max(out, [tile, True], x[tile, 1])
            else:
                hl.atomic_max(out, [tile, entry], x[tile, 1])
        elif api == "hl.atomic_min":
            if form == "literal":
                hl.atomic_min(out, [tile, True], x[tile, 1])
            else:
                hl.atomic_min(out, [tile, entry], x[tile, 1])
        elif api == "hl.atomic_cas":
            if form == "literal":
                hl.atomic_cas(out, [tile, True], x[tile, 0], x[tile, 1])
            else:
                hl.atomic_cas(out, [tile, entry], x[tile, 0], x[tile, 1])
        elif api == "hl.subscript":
            row = x[tile, :]
            if form == "literal":
                wide[tile, :, :] = hl.subscript(row, [slice(None), True, slice(None)])
            elif form == "index":
                wide[tile, :, :] = hl.subscript(row, [slice(None), None, slice(None)])
            else:
                wide[tile, :, :] = hl.subscript(row, [slice(None), entry, slice(None)])
        elif api == "remote copy source":
            if form == "literal":
                hl.make_async_remote_copy(x, [True], 0)
            else:
                hl.make_async_remote_copy(x, [entry], 0)
            out[tile, 0] = x[tile, 1]
        else:
            if form == "literal":
                hl.make_async_remote_copy(x, [0], 0, x, [True])
            else:
                hl.make_async_remote_copy(x, [0], 0, x, [entry])
            out[tile, 0] = x[tile, 1]
    return out


@skipIfRefEager("checks a compile-time error, which ref mode does not raise")
def test_bool_entry_and_mask_are_refused_at_every_entry_point():
    """One behaviour at every call that reads or writes through a device
    index: a bool entry is refused with the one text (as a literal, by name,
    and of unknown value), and a bool tensor as a subscript refuses a mask.
    The same index with an integer in the entry's place still binds."""
    kernel = helion.kernel(
        _entry_point,
        static_shapes=True,
        config=helion.Config(block_sizes=[2]),
        ignore_warnings=[exc.TensorOperationInWrapper],
    )
    x = torch.arange(12.0).reshape(4, 3)
    keep = torch.tensor([False, True, True])
    with cpu_render_target():
        for api in _ENTRY_POINTS:
            for form, (error, text) in _REFUSED.items():
                with pytest.raises(error) as refusal:
                    kernel.bind((x, keep, True, api, form))
                assert text in str(refusal.value), (api, form)
            kernel.bind((x, keep, True, api, "index"))


@skipIfRefEager("binds a compiled kernel, and ref mode runs no prefetch")
def test_bool_entry_of_a_prefetch_is_not_refused():
    """``hl.prefetch`` is a hint: a kernel with a prefetch through a bool
    computes what it computes without the prefetch, so the refusal leaves a
    prefetch's index alone, and the kernel compiles as it does with the
    integer in the bool's place."""
    kernel = helion.kernel(
        _entry_point,
        static_shapes=True,
        config=helion.Config(block_sizes=[2]),
        ignore_warnings=[exc.TensorOperationInWrapper],
    )
    x = torch.arange(12.0).reshape(4, 3)
    keep = torch.tensor([False, True, True])
    with cpu_render_target():
        for form in ("literal", "name", "index"):
            bound = kernel.bind((x, keep, True, "hl.prefetch", form))
            assert bound.to_code(bound.config_spec.default_config()), form
    # Beside a reduction the reduction roller reads every prefetch's index
    # as well: at the bind, whatever the config, and where a config rolls
    # the reduction.
    kernel = helion.kernel(_prefetch_beside_a_reduction, static_shapes=True)
    x = torch.arange(8.0 * 64).reshape(8, 64)
    keep = torch.tensor([False, True, True, False, True, False, True, True])
    with cpu_render_target():
        for form in ("literal", "first", "name", "loaded mask", "index"):
            bound = kernel.bind((x, keep, form))
            config = dict(bound.config_spec.default_config())
            config["block_sizes"] = [4]
            persistent = bound.to_code(helion.Config(**config))
            assert persistent, form
            if config.get("reduction_loops"):
                config["reduction_loops"] = [16]
                rolled = bound.to_code(helion.Config(**config))
                assert rolled and rolled != persistent, form


def _prefetch_beside_a_reduction(
    x: torch.Tensor, keep: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """An ``hl.prefetch`` beside a reduction that a config can roll.  By
    ``form`` its index holds the literal ``True`` behind the tile or
    (``first``) ahead of it, a name bound to ``True``, a bool tensor that the
    tile loads, or (``index``) the integer 1."""
    flag = True
    out = torch.zeros([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        if form == "literal":
            hl.prefetch(x, [tile, True])
        elif form == "first":
            hl.prefetch(x, [True, tile])
        elif form == "name":
            hl.prefetch(x, [tile, flag])
        elif form == "loaded mask":
            hl.prefetch(x, [keep[tile], 0])
        else:
            hl.prefetch(x, [tile, 1])
        out[tile] = x[tile, :].sum(-1)
    return out


def _local_entry_point(
    x: torch.Tensor, pick: bool, api: hl.constexpr, form: hl.constexpr
) -> torch.Tensor:
    """The entry points again, on a tensor allocated in the loop
    (``local``).  By ``form`` the entry is the literal ``True``, a name bound
    to ``True``, a bool whose value is not known, or a mask computed in the
    loop."""
    flag = True
    out = torch.zeros([x.size(0), 4], dtype=x.dtype, device=x.device)
    for row in hl.grid(x.size(0)):
        local = hl.zeros([4], dtype=x.dtype)
        total = hl.zeros([], dtype=x.dtype)
        for column in hl.grid(x.size(1)):
            value = x[row, column]
            if form == "name":
                entry = flag
            elif form == "unknown":
                entry = pick
            else:
                # Of one dim: a zero-dimensional bool tensor is refused by
                # the entry's own reader (the scalar lowering of an index
                # list raises ``InvalidIndexingType`` for it).
                entry = local > 0
            if api == "subscript load":
                if form == "literal":
                    total = total + local[True]
                else:
                    total = total + local[entry]
            elif api == "subscript store":
                if form == "literal":
                    local[True] = value
                else:
                    local[entry] = value
            elif api == "hl.load":
                if form == "literal":
                    total = total + hl.load(local, [True])
                else:
                    total = total + hl.load(local, [entry])
            elif api == "hl.store":
                if form == "literal":
                    hl.store(local, [True], value)
                else:
                    hl.store(local, [entry], value)
            elif api == "hl.atomic_add":
                if form == "literal":
                    hl.atomic_add(local, [True], value)
                else:
                    hl.atomic_add(local, [entry], value)
            elif api == "hl.atomic_xchg":
                if form == "literal":
                    hl.atomic_xchg(local, [True], value)
                else:
                    hl.atomic_xchg(local, [entry], value)
            elif api == "hl.atomic_and":
                if form == "literal":
                    hl.atomic_and(local, [True], value)
                else:
                    hl.atomic_and(local, [entry], value)
            elif api == "hl.atomic_or":
                if form == "literal":
                    hl.atomic_or(local, [True], value)
                else:
                    hl.atomic_or(local, [entry], value)
            elif api == "hl.atomic_xor":
                if form == "literal":
                    hl.atomic_xor(local, [True], value)
                else:
                    hl.atomic_xor(local, [entry], value)
            elif api == "hl.atomic_max":
                if form == "literal":
                    hl.atomic_max(local, [True], value)
                else:
                    hl.atomic_max(local, [entry], value)
            elif api == "hl.atomic_min":
                if form == "literal":
                    hl.atomic_min(local, [True], value)
                else:
                    hl.atomic_min(local, [entry], value)
            elif api == "hl.atomic_cas":
                if form == "literal":
                    hl.atomic_cas(local, [True], value, value)
                else:
                    hl.atomic_cas(local, [entry], value, value)
            elif api == "hl.subscript":
                if form == "literal":
                    total = total + hl.subscript(local, [True]).sum()
                else:
                    total = total + hl.subscript(local, [entry]).sum()
            elif api == "remote copy source":
                if form == "literal":
                    hl.make_async_remote_copy(local, [True], 0)
                else:
                    hl.make_async_remote_copy(local, [entry], 0)
            else:
                if form == "literal":
                    hl.make_async_remote_copy(local, [0], 0, local, [True])
                else:
                    hl.make_async_remote_copy(local, [0], 0, local, [entry])
        out[row, :] = total
    return out


@skipIfRefEager("checks a compile-time error, which ref mode does not raise")
def test_bool_entry_and_mask_are_refused_on_a_tensor_of_the_loop():
    """The same refusals where the indexed tensor is allocated in the loop.
    A backend may type a call on such a tensor by a shape of its own, ahead
    of the shape that reads the entries: CuTe does for ``hl.atomic_add`` to
    a one-dimensional int32 tensor, which took a mask for the index 0 or 1."""
    kernel = helion.kernel(_local_entry_point, static_shapes=True)
    x = torch.arange(16, dtype=torch.int32).reshape(2, 8)
    with cpu_render_target():
        for api in _ENTRY_POINTS:
            for form, (error, text) in _REFUSED.items():
                with pytest.raises(error) as refusal:
                    kernel.bind((x, True, api, form))
                assert text in str(refusal.value), (api, form)
