"""A host tensor that a memory operation takes where nothing loads it.

Device code has no value for a tensor of the host until a load.  A load, a
store, a prefetch and an atomic operation address the tensor through what
the host function holds for it; the assignment statement loads a host tensor
that it names and stores whole (``out[:] = y``).

Four operands load nothing, and a host tensor there compiled to the bare
name ``_host_tensor``, which nothing defines: an entry of an index (rank 1
or more), a stored value that the statement does not name (the value of
``hl.store``, an item of a list, tuple or dict), the ``extra_mask`` of a
load or a store, the rank-0 value of an atomic operation.  They are refused
by name when the kernel's code is generated, also under a name that device
code gave the tensor (``rows = idx`` in the loop).

Two more operands reach the code of some backends only, and the lowering
that would print them refuses them, under the tensor's name or one that
device code gave it: an atomic value of rank 1 or more (Triton, Pallas, and
CuTe's forms that use the value as it stands), the mask and an index entry
of a prefetch (Triton).  Where a prefetch is dropped (the other backends,
and Triton without PTX) the tensor goes with it, and only a name of it is
refused: the copy's own statement would stay in the code.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# Every test asks a kernel for its code or expects code generation to refuse it.
pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated code, which ref mode does not build"),
]

_PLACEHOLDER = re.compile(r"(?<![A-Za-z0-9_])_host_tensor(?![A-Za-z0-9_(])")


def _bind(fn: Callable[..., torch.Tensor], *args: torch.Tensor) -> helion.BoundKernel:
    kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
    return cpu_bind(kernel, args)


def _code(fn: Callable[..., torch.Tensor], *args: torch.Tensor) -> str:
    """The kernel's code at its default config, without its comments and
    with its own name written ``KERNEL``: two kernels that differ in a name
    of a tensor alone have one such text."""
    bound = _bind(fn, *args)
    code = bound.to_code(bound.config_spec.default_config())
    lines = [line for line in code.splitlines() if not line.lstrip().startswith("#")]
    return "\n".join(lines).replace(fn.__name__, "KERNEL")


def _keeps_its_code(
    bound: helion.BoundKernel, pallas_declines: tuple[type[Exception], str] | None
) -> None:
    """The kernel's code names no placeholder.  A form that Pallas declines
    by name has no code there: generating it raises that error."""
    config = bound.config_spec.default_config()
    if pallas_declines is not None and _get_backend() == "pallas":
        error, text = pallas_declines
        with pytest.raises(error, match=text):
            bound.to_code(config)
        return
    assert not _PLACEHOLDER.search(bound.to_code(config))


def _vector() -> torch.Tensor:
    return torch.arange(8, dtype=torch.float32)


def _rows() -> torch.Tensor:
    return torch.arange(8, dtype=torch.float32).reshape(2, 4)


# The kernel that loads its tensor: the twin of an item that the statement loads.


def loaded(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = y[tile]
    return out


# An item of a host container as the value that the statement stores.


def item_of_a_list_stored(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    sources = [x, y]
    for _ in hl.grid(1):
        out[:] = sources[1]
    return out


def item_of_a_dict_stored(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    sources = {"first": x, "second": y}
    for _ in hl.grid(1):
        out[:] = sources["second"]
    return out


def rank_zero_item_stored(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    scalars = (y,)
    for tile in hl.tile(x.size(0)):
        out[tile] = scalars[0]
    return out


def item_loaded_by_the_tile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    sources = [x, y]
    for tile in hl.tile(x.size(0)):
        out[tile] = sources[1][tile]
    return out


@pytest.mark.parametrize(
    ("fn", "other"),
    [
        (item_of_a_list_stored, _vector() + 100),
        (item_of_a_dict_stored, _vector() + 100),
        (rank_zero_item_stored, torch.tensor(7.0)),
    ],
)
def test_an_item_of_a_container_as_a_stored_value_is_refused_by_name(
    fn: Callable[..., torch.Tensor], other: torch.Tensor
) -> None:
    # The statement does not load the item: what the tracer holds for a
    # container is not what the run holds once a call or a branch changed
    # the container in place.  ``sources[1][:]`` loads it, while device code
    # has not changed the list; see KNOWN_GAPS.md,
    # host-tensor-under-a-device-name.
    bound = _bind(fn, _vector(), other)
    config = bound.config_spec.default_config()
    with pytest.raises(
        exc.HostTensorDirectUsage,
        match="Direct use of host tensor 'y' in op 'store'",
    ):
        bound.to_code(config)


def test_an_item_that_the_statement_loads_has_the_code_of_the_tensor() -> None:
    other = _vector() + 100
    code = _code(item_loaded_by_the_tile, _vector(), other)
    assert code == _code(loaded, _vector(), other)


# Where nothing loads a host tensor: refused when the code is generated.


def load_through_the_tensor(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty([idx.size(0), x.size(1)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(1)):
        out[:, tile] = x[idx, tile]
    return out


def store_through_the_tensor(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(1)):
        out[idx, tile] = x[:, tile]
    return out


def atomic_through_the_tensor(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(1)):
        hl.atomic_add(out, [idx, tile], x[0, tile])
    return out


def load_through_a_name_of_the_loop(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty([idx.size(0), x.size(1)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(1)):
        rows = idx
        out[:, tile] = x[rows, tile]
    return out


@pytest.mark.parametrize(
    ("fn", "operation"),
    [
        (load_through_the_tensor, "load"),
        (store_through_the_tensor, "store"),
        (atomic_through_the_tensor, "atomic_add"),
        (load_through_a_name_of_the_loop, "load"),
    ],
)
def test_a_host_tensor_as_an_index_entry_is_refused_by_name(
    fn: Callable[..., torch.Tensor], operation: str
) -> None:
    # The kernel binds, and can be asked for its config spec: the refusal
    # comes when its code is generated.
    bound = _bind(fn, _rows(), torch.tensor([1, 0], dtype=torch.int32))
    config = bound.config_spec.default_config()
    with pytest.raises(
        exc.HostTensorDirectUsage,
        match=f"Direct use of host tensor 'idx' in op '{operation}'",
    ):
        bound.to_code(config)


def rank_zero_entry(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(1)):
        out[tile] = x[idx, tile]
    return out


def rank_zero_entry_under_a_name_of_the_loop(
    x: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(1)):
        row = idx
        out[tile] = x[row, tile]
    return out


def entry_loaded_by_the_tile(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(1)):
        out[tile] = x[0, idx[tile]]
    return out


@pytest.mark.parametrize(
    ("fn", "idx", "pallas_declines"),
    [
        (rank_zero_entry, torch.tensor(1, dtype=torch.int32), None),
        (
            rank_zero_entry_under_a_name_of_the_loop,
            torch.tensor(1, dtype=torch.int32),
            None,
        ),
        # Pallas has no code for a float table read through a scalar index
        # ahead of an index tensor.
        (
            entry_loaded_by_the_tile,
            torch.tensor([3, 0, 2, 1], dtype=torch.int32),
            (NotImplementedError, "a scalar index ahead of the index tensor"),
        ),
    ],
)
def test_an_index_entry_that_is_loaded_keeps_its_code(
    fn: Callable[..., torch.Tensor],
    idx: torch.Tensor,
    pallas_declines: tuple[type[Exception], str] | None,
) -> None:
    _keeps_its_code(_bind(fn, _rows(), idx), pallas_declines)


def test_a_rank_zero_entry_under_a_name_has_the_code_of_the_tensor() -> None:
    idx = torch.tensor(1, dtype=torch.int32)
    assert _code(rank_zero_entry_under_a_name_of_the_loop, _rows(), idx) == _code(
        rank_zero_entry, _rows(), idx
    )


def tensor_stored_by_hl_store(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for _ in hl.grid(1):
        hl.store(out, [slice(None)], value=y)
    return out


def name_stored_by_hl_store(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for _ in hl.grid(1):
        renamed = y
        hl.store(out, [slice(None)], renamed)
    return out


def item_stored_by_hl_store(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    sources = [x, y]
    for _ in hl.grid(1):
        hl.store(out, [slice(None)], sources[1])
    return out


def loaded_under_a_whole_mask(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    mask = x > 3
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.load(y, [tile], extra_mask=mask)
    return out


def stored_under_a_whole_mask(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    mask = x > 3
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], y[tile], extra_mask=mask)
    return out


def loaded_under_a_rank_zero_mask(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    flag = x[0] > -1
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.load(y, [tile], extra_mask=flag)
    return out


def stored_under_a_rank_zero_mask(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    flag = x[0] > -1
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], y[tile], extra_mask=flag)
    return out


def loaded_under_a_name_of_a_mask(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    mask = x > 3
    for tile in hl.tile(x.size(0)):
        keep = mask
        out[tile] = hl.load(y, [tile], extra_mask=keep)
    return out


@pytest.mark.parametrize(
    ("fn", "tensor", "operation"),
    [
        (tensor_stored_by_hl_store, "y", "store"),
        (name_stored_by_hl_store, "y", "store"),
        (item_stored_by_hl_store, "y", "store"),
        (loaded_under_a_whole_mask, "mask", "load"),
        (stored_under_a_whole_mask, "mask", "store"),
        (loaded_under_a_rank_zero_mask, "flag", "load"),
        (stored_under_a_rank_zero_mask, "flag", "store"),
        (loaded_under_a_name_of_a_mask, "mask", "load"),
    ],
)
def test_a_host_tensor_as_a_stored_value_or_a_mask_is_refused_by_name(
    fn: Callable[..., torch.Tensor], tensor: str, operation: str
) -> None:
    bound = _bind(fn, _vector(), _vector() + 100)
    config = bound.config_spec.default_config()
    with pytest.raises(
        exc.HostTensorDirectUsage,
        match=f"Direct use of host tensor '{tensor}' in op '{operation}'",
    ) as raised:
        bound.to_code(config)
    # The error stands at the statement that takes the tensor.
    assert f"in {fn.__name__}" in str(raised.value)


def loaded_tensor_stored_by_hl_store(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], hl.load(y, [tile]))
    return out


def stored_under_a_loaded_mask(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    mask = x > 3
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], y[tile], extra_mask=mask[tile])
    return out


@pytest.mark.parametrize(
    ("fn", "pallas_declines"),
    [
        (loaded_tensor_stored_by_hl_store, None),
        # Pallas has no code for a store under an extra_mask.
        (
            stored_under_a_loaded_mask,
            (exc.BackendUnsupported, "extra_mask on hl.store"),
        ),
    ],
)
def test_a_value_or_a_mask_that_is_loaded_keeps_its_code(
    fn: Callable[..., torch.Tensor],
    pallas_declines: tuple[type[Exception], str] | None,
) -> None:
    _keeps_its_code(_bind(fn, _vector(), _vector() + 100), pallas_declines)


def rank_zero_tensor_added_by_an_atomic(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = x.clone()
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(out, [tile], y)
    return out


def rank_zero_name_added_by_an_atomic(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    for tile in hl.tile(x.size(0)):
        scale = y
        hl.atomic_add(out, [tile], scale)
    return out


@pytest.mark.parametrize(
    "fn", [rank_zero_tensor_added_by_an_atomic, rank_zero_name_added_by_an_atomic]
)
def test_a_rank_zero_value_of_an_atomic_is_refused_by_name(
    fn: Callable[..., torch.Tensor],
) -> None:
    bound = _bind(fn, _vector(), torch.tensor(7.0))
    config = bound.config_spec.default_config()
    with pytest.raises(
        exc.HostTensorDirectUsage,
        match="Direct use of host tensor 'y' in op 'atomic_add'",
    ):
        bound.to_code(config)


# Operands that a backend's lowering refuses where it would print them: an
# atomic value of rank 1 or more, the mask and an index entry of a prefetch.


def whole_tensor_added_by_an_atomic(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    for _ in hl.grid(1):
        hl.atomic_add(out, [slice(None)], y)
    return out


def whole_tensor_expected_by_a_cas(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    for _ in hl.grid(1):
        hl.atomic_cas(out, [slice(None)], y, 9.0)
    return out


def whole_name_added_by_an_atomic(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    for _ in hl.grid(1):
        renamed = y
        hl.atomic_add(out, [slice(None)], renamed)
    return out


def tensor_added_over_an_arange(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    n = hl.specialize(x.size(0))
    out = torch.zeros([2 * n], dtype=x.dtype, device=x.device)
    for _tile in hl.tile(1):
        hl.atomic_add(out, [hl.arange(0, 2 * n, step=2)], y)
    return out


def tensor_added_over_a_unit_arange(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(out, [hl.arange(tile.block_size)], y)
    return out


# Metal has no atomic operations.
@skipUnlessBackends(["triton", "cute", "pallas"])
@pytest.mark.parametrize(
    ("fn", "operation"),
    [
        (whole_tensor_added_by_an_atomic, "atomic_add"),
        (whole_tensor_expected_by_a_cas, "atomic_cas"),
        (whole_name_added_by_an_atomic, "atomic_add"),
    ],
)
def test_a_whole_value_of_an_atomic_is_refused_by_name(
    fn: Callable[..., torch.Tensor], operation: str
) -> None:
    bound = _bind(fn, _vector(), _vector() + 100)
    config = bound.config_spec.default_config()
    with pytest.raises(
        exc.HostTensorDirectUsage,
        match=f"Direct use of host tensor 'y' in op '{operation}'",
    ) as raised:
        bound.to_code(config)
    assert f"in {fn.__name__}" in str(raised.value)


@skipUnlessBackends(["triton"])
def test_an_atomic_value_over_an_arange_is_refused_by_name() -> None:
    bound = _bind(tensor_added_over_an_arange, _vector(), _vector() + 100)
    config = bound.config_spec.default_config()
    with pytest.raises(
        exc.HostTensorDirectUsage,
        match="Direct use of host tensor 'y' in op 'atomic_add'",
    ):
        bound.to_code(config)


@skipUnlessBackends(["cute"])
def test_an_atomic_value_that_a_loop_over_an_arange_reads_keeps_its_code() -> None:
    # CuTe's loop over a stepped ``hl.arange`` reads the value per entry,
    # through the host's name for the tensor.
    bound = _bind(tensor_added_over_an_arange, _vector(), _vector() + 100)
    code = bound.to_code(bound.config_spec.default_config())
    assert not _PLACEHOLDER.search(code)
    assert "val=y[" in code


@skipUnlessBackends(["cute"])
def test_an_atomic_value_over_a_unit_arange_is_refused_by_name() -> None:
    # CuTe's direct form for a unit-step ``hl.arange`` over the tile uses the
    # value as it stands; a value of one element reaches it.
    x = torch.arange(32, dtype=torch.float32)
    bound = _bind(tensor_added_over_a_unit_arange, x, torch.ones(1))
    default = bound.config_spec.default_config()
    config = helion.Config(**{**default.config, "block_sizes": [32]})
    with pytest.raises(
        exc.HostTensorDirectUsage,
        match="Direct use of host tensor 'y' in op 'atomic_add'",
    ):
        bound.to_code(config)


def prefetched_under_a_whole_mask(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    mask = x > 3
    for tile in hl.tile(x.size(0)):
        hl.prefetch(y, [tile], extra_mask=mask)
        out[tile] = y[tile]
    return out


def prefetched_under_a_rank_zero_mask(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    flag = x[0] > -1
    for tile in hl.tile(x.size(0)):
        hl.prefetch(y, [tile], extra_mask=flag)
        out[tile] = y[tile]
    return out


def prefetched_through_an_index_tensor(
    x: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(1)):
        hl.prefetch(x, [idx, tile])
        out[:, tile] = x[:, tile] + 1
    return out


def prefetched_under_a_name_of_a_mask(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    mask = x > 3
    for tile in hl.tile(x.size(0)):
        keep = mask
        hl.prefetch(y, [tile], extra_mask=keep)
        out[tile] = y[tile]
    return out


def prefetched_through_a_name_of_an_index_tensor(
    x: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(1)):
        rows = idx
        hl.prefetch(x, [rows, tile])
        out[:, tile] = x[:, tile] + 1
    return out


_PREFETCHES = [
    (prefetched_under_a_whole_mask, (_vector(), _vector() + 100), "mask"),
    (prefetched_under_a_rank_zero_mask, (_vector(), _vector() + 100), "flag"),
    (
        prefetched_through_an_index_tensor,
        (_rows(), torch.tensor([1, 0], dtype=torch.int32)),
        "idx",
    ),
]
_NAMED_PREFETCHES = [
    (prefetched_under_a_name_of_a_mask, (_vector(), _vector() + 100), "mask"),
    (
        prefetched_through_a_name_of_an_index_tensor,
        (_rows(), torch.tensor([1, 0], dtype=torch.int32)),
        "idx",
    ),
]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(("fn", "args", "tensor"), _PREFETCHES)
def test_a_host_tensor_as_an_operand_of_a_prefetch_is_refused_by_name(
    fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...], tensor: str
) -> None:
    bound = _bind(fn, *args)
    config = bound.config_spec.default_config()
    with pytest.raises(
        exc.HostTensorDirectUsage,
        match=f"Direct use of host tensor '{tensor}' in op 'prefetch'",
    ) as raised:
        bound.to_code(config)
    assert f"in {fn.__name__}" in str(raised.value)


@skipUnlessBackends(["cute", "pallas", "metal"])
@pytest.mark.parametrize(("fn", "args", "tensor"), _PREFETCHES)
def test_a_prefetch_that_the_backend_drops_keeps_its_kernel(
    fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...], tensor: str
) -> None:
    # The tensor itself goes with the dropped prefetch.
    bound = _bind(fn, *args)
    code = bound.to_code(bound.config_spec.default_config())
    assert not _PLACEHOLDER.search(code)


@pytest.mark.parametrize(("fn", "args", "tensor"), _NAMED_PREFETCHES)
def test_a_name_of_a_host_tensor_as_an_operand_of_a_prefetch_is_refused(
    fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...], tensor: str
) -> None:
    # Where the prefetch is lowered, and where it is dropped: the name is a
    # copy whose own statement would stay in the code and print the tensor.
    bound = _bind(fn, *args)
    config = bound.config_spec.default_config()
    with pytest.raises(
        exc.HostTensorDirectUsage,
        match=f"Direct use of host tensor '{tensor}' in op 'prefetch'",
    ):
        bound.to_code(config)


@skipUnlessBackends(["triton"])
def test_a_prefetch_that_triton_drops_without_ptx_refuses_a_name_alone() -> None:
    # Bound for the CPU device, Triton has no PTX capability and drops the
    # prefetch as the other backends do.
    args = (_vector(), _vector() + 100)

    def bind(fn: Callable[..., torch.Tensor]) -> helion.BoundKernel:
        kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
        bound = kernel.bind(args)
        assert bound.env.ptx_capability is None
        return bound

    bound = bind(prefetched_under_a_whole_mask)
    code = bound.to_code(bound.config_spec.default_config())
    assert not _PLACEHOLDER.search(code)
    bound = bind(prefetched_under_a_name_of_a_mask)
    with pytest.raises(
        exc.HostTensorDirectUsage,
        match="Direct use of host tensor 'mask' in op 'prefetch'",
    ):
        bound.to_code(bound.config_spec.default_config())


# KNOWN_GAPS.md, host-tensor-under-a-device-name.


def item_rebound_in_a_branch(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    sources = [y, z]
    for tile in hl.tile(x.size(0)):
        v = sources[0]
        if x[0] > -1:
            v = sources[1]
        out[tile] = v[tile]
    return out


@skipUnlessBackends(["triton"])
def test_a_rebound_item_of_a_host_list_still_keeps_its_first_tensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The gap's form 3, for whoever fixes it: the branch is taken, eager
    # stores ``z``, and the kernel stores ``y``, the item that the name held
    # before the branch.  A fix makes this ``z`` (or a refusal).
    x = _vector()
    y, z = x + 100, x + 200
    bound = _bind(item_rebound_in_a_branch, x, y, z)
    code = bound.to_code(bound.config_spec.default_config())
    out = interpret_triton_selection(
        code, (x, y, z), tmp_path / "item_rebound_in_a_branch.py", monkeypatch
    )
    assert isinstance(out, torch.Tensor)
    torch.testing.assert_close(out, y)
