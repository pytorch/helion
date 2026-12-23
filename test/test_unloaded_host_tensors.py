"""A host tensor that device code uses where nothing loads it.

Device code has no value for a tensor of the host until a load.  A load, a
store, a prefetch and an atomic operation address the tensor through what
the host function holds for it.  Any other use of it (an index entry of rank
1 or more, a stored value that the statement does not name, a mask, an
atomic's value, a name that device code gives it and then uses) is printed as
a placeholder that nothing defines, ``_unloaded_host_tensor_<host name>``, and
the generated module records the tensor and the operation of each one that
its code holds.  The backend's compiler fails on the placeholder where, and
only where, it compiles that use, and its launcher raises the failure again
as ``HostTensorDirectUsage``, naming the tensor: code generation refuses
nothing, and a side of an ``if`` that the backend does not compile runs.
"""

from __future__ import annotations

import ast
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler import host_tensor_placeholders
from helion._compiler.metal.metal_launcher import default_metal_launcher
from helion._testing import DEVICE
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import tcgen05_target
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl
from helion.runtime.settings import _get_backend
from helion.runtime.settings import is_pallas_interpret

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# Every test but the ``cuda`` ones asks a kernel for its code, or runs the
# launch's handler without a device.
pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton", "cute", "pallas", "metal"]),
    skipIfRefEagerMark("reads generated code, which ref mode does not build"),
]

_PLACEHOLDER = re.compile(r"\b_unloaded_host_tensor_\w+")
_RECORD = host_tensor_placeholders.RECORD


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
    bound: helion.BoundKernel,
    pallas_declines: tuple[type[Exception], str] | None = None,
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


def _at(bound: helion.BoundKernel, **override: object) -> helion.Config:
    return helion.Config(**{**bound.config_spec.default_config().config, **override})


def _record(code: str) -> dict[str, tuple[str, str]]:
    """The module's record of its placeholders, read from its code."""
    namespace: dict[str, object] = {}
    for line in code.splitlines():
        if line.startswith("globals()["):
            exec(line, namespace)
    return namespace.get(_RECORD, {})  # pyrefly: ignore [bad-return]


def _code_at(fn: Callable[..., torch.Tensor], *args: object, **config: object) -> str:
    bound = _bind(fn, *args)  # pyrefly: ignore [bad-argument-type]
    return bound.to_code(_at(bound, **config))


def _placeholders_without_an_entry(code: str) -> set[str]:
    """The placeholders that the code reads and nothing assigns (a copy's
    name, ``_unloaded_host_tensor_y_0 = _unloaded_host_tensor_y``, is a
    variable), less those that the record holds."""
    names = list(ast.walk(ast.parse(code)))
    assigned = {
        node.id
        for node in names
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
    }
    read = {
        match
        for node in names
        if isinstance(node, (ast.Name, ast.Constant))
        for match in _PLACEHOLDER.findall(
            node.id if isinstance(node, ast.Name) else str(node.value)
        )
    }
    return read - assigned - set(_record(code))


# The placeholder in the code.


def stored_by_hl_store(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], y)
    return out


def stored_under_a_name(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        v = y
        hl.store(out, [tile], v)
    return out


@pytest.mark.parametrize("fn", [stored_by_hl_store, stored_under_a_name])
def test_the_code_names_the_tensor_that_it_does_not_load(
    fn: Callable[..., torch.Tensor],
) -> None:
    bound = _bind(fn, _vector(), torch.tensor(3.0))
    code = bound.to_code(bound.config_spec.default_config())
    assert "_unloaded_host_tensor_y" in code
    assert _record(code) == {"_unloaded_host_tensor_y": ("y", "store")}


def loaded_before_its_unloaded_use(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    copy = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        copy[tile] = x[tile] + y[()]
        v = y
        hl.store(out, [tile], v)
    return out


def mask_loaded_before_its_unloaded_use(
    x: torch.Tensor, m: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    kept = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        keep = m[()]
        kept[tile] = x[tile] * keep
        hl.store(out, [tile], x[tile], extra_mask=m)
    return out


def passed_to_inline_triton_before_its_unloaded_use(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    copy = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        copy[tile] = hl.inline_triton(
            "tl.load({0}) + {1}", args=(y, x[tile]), output_like=x[tile]
        )
        v = y
        hl.store(out, [tile], v)
    return out


def loaded_in_the_other_side(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    bs = hl.register_block_size(x.size(0))
    small = hl.constexpr(bs < 64)
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0), block_size=bs):
        if small:
            out[tile] = x[tile] + y[()]
        else:
            v = y
            hl.store(out, [tile], v)
    return out


# Pallas refuses a store's `extra_mask` ("extra_mask on stores is not
# supported"): such a store has no Pallas code to check.
_PRINTS_MASKS = skipUnlessBackends(["triton", "cute", "metal"])


@pytest.mark.parametrize(
    ("fn", "tensor", "config"),
    [
        (loaded_before_its_unloaded_use, "y", {}),
        pytest.param(mask_loaded_before_its_unloaded_use, "m", {}, marks=_PRINTS_MASKS),
        (loaded_in_the_other_side, "y", {"block_sizes": [128]}),
        # `inline_triton` prints a host tensor by the host's name.
        pytest.param(
            passed_to_inline_triton_before_its_unloaded_use,
            "y",
            {},
            marks=skipUnlessBackends(["triton"]),
        ),
    ],
)
def test_the_record_names_the_use_that_does_not_load_the_tensor(
    fn: Callable[..., torch.Tensor], tensor: str, config: dict[str, object]
) -> None:
    # A load of the tensor addresses it through the host's name: the
    # record's operation is the store that takes the placeholder.
    other = torch.tensor(True) if tensor == "m" else torch.tensor(3.0)
    record = _record(_code_at(fn, _vector(), other, **config))
    assert set(record.values()) == {(tensor, "store")}


def loaded_through_a_key_that_is_no_identifier(
    x: torch.Tensor, d: dict[str, torch.Tensor]
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = d["²"][tile]
    return out


def stored_under_a_mask_of_a_key_with_braces(
    x: torch.Tensor, d: dict[str, torch.Tensor]
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], x[tile], extra_mask=d["{mask}"])
    return out


def indexed_by_a_device_name_like_a_placeholder(
    x: torch.Tensor, ids: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros([x.size(1)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(1)):
        _unloaded_host_tensor_row = ids[0]
        out[tile] = x[_unloaded_host_tensor_row, tile]
    return out


def test_a_placeholder_is_an_identifier_of_the_device_function() -> None:
    x = _vector()
    # A host expression that is no identifier: a plain load, which addresses
    # the tensor, renders as on main.
    code = _code_at(loaded_through_a_key_that_is_no_identifier, x, {"²": x + 1})
    assert not _PLACEHOLDER.search(code)
    # A device variable of a placeholder's spelling is that variable.
    code = _code_at(
        indexed_by_a_device_name_like_a_placeholder,
        _rows(),
        torch.tensor([1, 0], dtype=torch.int32),
    )
    assert _RECORD not in code


@_PRINTS_MASKS
def test_a_placeholder_of_a_key_with_braces_is_an_identifier() -> None:
    code = _code_at(
        stored_under_a_mask_of_a_key_with_braces,
        _vector(),
        {"{mask}": torch.tensor(True)},
    )
    ((name, entry),) = _record(code).items()
    assert name.isidentifier()
    assert entry == ("d['{mask}']", "store")


def host_mask_of_a_load(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.load(x, [tile], extra_mask=flag)
    return out


def test_a_host_mask_of_a_load_is_named_in_the_load() -> None:
    # Every backend prints a load's `extra_mask`, Pallas in a select.
    code = _code_at(host_mask_of_a_load, _vector(), torch.tensor(True))
    assert _record(code) == {"_unloaded_host_tensor_flag": ("flag", "load")}
    assert not _placeholders_without_an_entry(code)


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


def test_a_placeholder_that_a_lowering_replaces_leaves_no_record() -> None:
    # The index printer replaces the placeholder of a rank-0 entry by a load
    # of the tensor: the code holds neither the placeholder nor a record.
    code = _code(rank_zero_entry, _rows(), torch.tensor(1, dtype=torch.int32))
    assert not _PLACEHOLDER.search(code)
    assert _RECORD not in code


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
            (exc.BackendUnsupported, "extra_mask on stores is not supported"),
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


@skipUnlessBackends(["triton", "cute", "pallas"])
def test_the_record_names_the_operation_of_the_first_use() -> None:
    # Metal loads a rank-0 addend where the atomic runs: its code holds no
    # placeholder.
    code = _code(rank_zero_tensor_added_by_an_atomic, _vector(), torch.tensor(7.0))
    assert _record(code) == {"_unloaded_host_tensor_y": ("y", "atomic_add")}


def read_in_an_inner_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        for _ in hl.grid(2):
            out[tile] = x[tile] + w.size(0)
    return out


def read_in_an_arm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        if x[0] > -1:
            out[tile] = x[tile] + w.size(0)
    return out


@pytest.mark.parametrize(
    ("fn", "operation"),
    [(read_in_an_inner_loop, "inner loop"), (read_in_an_arm, "branch")],
)
def test_the_record_names_an_inner_loop_or_a_branch_by_its_words(
    fn: Callable[..., torch.Tensor], operation: str
) -> None:
    # A name of the tensor read in a body or an arm reaches it as an operand
    # of the loop or the branch (KNOWN_GAPS.md, host-tensor-under-a-device-name).
    code = _code_at(fn, _vector(), _vector())
    assert set(_record(code).values()) == {("y", operation)}


def entry_loaded_before_its_unloaded_use(
    x: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros([x.size(1)], dtype=idx.dtype, device=x.device)
    for tile in hl.tile(x.size(1)):
        out[tile] = x[idx, tile]
        hl.store(out, [tile], idx)
    return out


def stored_into_itself(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        hl.store(y, [tile], y)
    return y


def test_the_record_judges_each_operand_by_its_place() -> None:
    # A rank-0 index entry is loaded by the index printer, and a value is
    # taken where the destination is the same tensor.
    rows = _rows().to(torch.int64)
    code = _code_at(entry_loaded_before_its_unloaded_use, rows, torch.tensor(1))
    assert _record(code) == {"_unloaded_host_tensor_idx": ("idx", "store")}


@skipUnlessBackends(["triton", "pallas"])
def test_the_record_names_a_value_stored_into_its_own_tensor() -> None:
    # CuTe and Metal refuse a value of the tensor's whole shape at a tile.
    code = _code_at(stored_into_itself, _vector(), _vector())
    assert _record(code) == {"_unloaded_host_tensor_y": ("y", "store")}


def added_or_stored_under_a_block_size_branch(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    bs = hl.register_block_size(x.size(0))
    small = hl.constexpr(bs < 64)
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0), block_size=bs):
        if small:
            hl.atomic_add(out, [tile], y)
        else:
            hl.store(out, [tile], y)
    return out


def test_each_operation_of_a_tensor_has_a_placeholder_of_its_own() -> None:
    # The store at 128 has its own name in the record: the compiler fails on
    # the one in the side it compiles.
    code = _code_at(
        added_or_stored_under_a_block_size_branch,
        _vector(),
        torch.tensor(3.0),
        block_sizes=[128],
    )
    record = _record(code)
    assert ("y", "store") in record.values()
    assert len(set(record.values())) == len(record)


# The launch's error, and a side that the backend does not compile.


def stored_under_a_block_size_branch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    bs = hl.register_block_size(x.size(0))
    small = hl.constexpr(bs < 64)
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0), block_size=bs):
        if small:
            out[tile] = x[tile] + 1
        else:
            v = y
            hl.store(out, [tile], v)
    return out


def stored_under_a_tile_begin_in_an_unrolled_loop(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n] + 2
            if tile_n.begin == 64:
                hl.store(out, [tile_m, tile_n], y)
    return out


def _launch(
    fn: Callable[..., torch.Tensor], config: helion.Config, *args: torch.Tensor
) -> torch.Tensor:
    kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
    return kernel.bind(args).compile_config(config)(*args)


_REFUSAL = r"Direct use of host tensor 'y' in op 'store'"


@skipUnlessBackends(["pallas"])
def test_the_launch_names_the_tensor_under_pallas() -> None:
    if not is_pallas_interpret():
        pytest.skip("launches under pallas-interpret")
    x, y = torch.arange(128.0), torch.tensor(3.0)
    bound = _bind(stored_under_a_name, x, y)
    with pytest.raises(exc.HostTensorDirectUsage, match=_REFUSAL):
        _launch(stored_under_a_name, bound.config_spec.default_config(), x, y)


@skipUnlessBackends(["pallas"])
def test_a_side_that_pallas_does_not_trace_runs() -> None:
    # Inside a statically unrolled tile loop Pallas emits a Python ``if`` for
    # a test of tile coordinates: with tiles of 128 no iteration takes the
    # side, which traces no code, and the kernel runs right.
    if not is_pallas_interpret():
        pytest.skip("launches under pallas-interpret")
    x, y = torch.randn(16, 256), torch.tensor(3.0)
    bound = _bind(stored_under_a_tile_begin_in_an_unrolled_loop, x, y)
    config = _at(
        bound,
        block_sizes=[8, 128],
        pallas_loop_type="unroll",
        pallas_load_buffer_count=[2, 2],
    )
    assert _PLACEHOLDER.search(bound.to_code(config))
    out = _launch(stored_under_a_tile_begin_in_an_unrolled_loop, config, x, y)
    torch.testing.assert_close(out, x + 2)


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.cuda
def test_the_launch_names_the_tensor_on_the_gpu() -> None:
    x, y = torch.arange(128.0, device=DEVICE), torch.tensor(3.0, device=DEVICE)
    config = helion.Config(block_sizes=[128])
    with pytest.raises(exc.HostTensorDirectUsage, match=_REFUSAL) as raised:
        _launch(stored_under_a_block_size_branch, config, x, y)
    # Raised from the compiler's own failure, which stays its cause.
    assert raised.value.__cause__ is not None


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.cuda
def test_a_side_that_the_compiler_does_not_compile_runs() -> None:
    # A block size of 32 takes the clean side: Triton drops the other one
    # (`if False:`), CuTe does not emit it.
    x, y = torch.arange(128.0, device=DEVICE), torch.tensor(3.0, device=DEVICE)
    out = _launch(
        stored_under_a_block_size_branch, helion.Config(block_sizes=[32]), x, y
    )
    torch.testing.assert_close(out, x + 1)


def unloaded_host_tensors(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # A kernel whose device function, `_helion_unloaded_host_tensors`, has a
    # name that a record held in a module global could take.
    bs = hl.register_block_size(x.size(0))
    small = hl.constexpr(bs < 64)
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0), block_size=bs):
        if small:
            out[tile] = x[tile] + 1
        else:
            v = y
            hl.store(out, [tile], v)
    return out


@skipUnlessBackends(["triton"])
def test_the_record_takes_no_name_of_the_module() -> None:
    # Triton prints the dropped side under `if False:`, so the code holds
    # the placeholder and the record.
    code = _code_at(
        unloaded_host_tensors, _vector(), torch.tensor(3.0), block_sizes=[32]
    )
    assert _record(code) == {"_unloaded_host_tensor_y": ("y", "store")}
    assert not _RECORD.isidentifier()


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.cuda
def test_a_kernel_named_like_the_record_runs() -> None:
    x, y = torch.arange(128.0, device=DEVICE), torch.tensor(3.0, device=DEVICE)
    out = _launch(unloaded_host_tensors, helion.Config(block_sizes=[32]), x, y)
    torch.testing.assert_close(out, x + 1)


# Every placeholder in the code has an entry: a use that takes the value, or
# the first use where only addressing prints it.


def output_like_a_host_tensor(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0), block_size=8):
        out[tile] = hl.inline_triton("{0} + 1", args=(x[tile],), output_like=y)
    return out


def remote_barrier_of_a_host_peer(x: torch.Tensor, peer: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        hl.remote_barrier(peer)
        out[tile] = x[tile]
    return out


def prefetched_under_a_name(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        # A copy of a copy: a prefetch through one copy (`w = y`) addresses
        # the tensor itself, and nothing of the copy is left in the code.
        a = y
        w = a
        hl.prefetch(w, [tile])
        out[tile] = x[tile] + 1
    return out


@skipUnlessBackends(["triton"])
def test_an_output_like_tensor_has_an_entry() -> None:
    # `inline_triton` checks the result's shape against `output_like`.
    code = _code_at(output_like_a_host_tensor, _vector(), torch.zeros(8))
    assert _record(code) == {"_unloaded_host_tensor_y": ("y", "inline_triton")}
    assert not _placeholders_without_an_entry(code)


@skipUnlessBackends(["pallas"])
def test_a_remote_barriers_host_peer_has_an_entry() -> None:
    # Triton renders a remote barrier only in a process group.
    code = _code_at(remote_barrier_of_a_host_peer, _vector(), torch.tensor(0))
    assert _record(code) == {"_unloaded_host_tensor_peer": ("peer", "remote_barrier")}
    assert not _placeholders_without_an_entry(code)


@skipUnlessBackends(["cute", "pallas"])
def test_a_copy_that_only_a_dropped_prefetch_takes_has_an_entry() -> None:
    # The prefetch is dropped and the copy's statement stays: its first use.
    code = _code_at(prefetched_under_a_name, _vector(), _vector())
    assert _record(code) == {"_unloaded_host_tensor_y": ("y", "prefetch")}
    assert not _placeholders_without_an_entry(code)


# A legal load, then a value stored into its own tensor under a chain of
# copies: the store is judged with every copy known.


def stored_into_itself_under_two_copies(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = y[tile]
        a = y
        b = a
        hl.store(y, [tile], b)
    return out


def stored_into_itself_under_three_copies(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = y[tile]
        a = y
        b = a
        c = b
        hl.store(y, [tile], c)
    return out


def stored_into_itself_under_a_copy_of_each_arm(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = y[tile]
        a = y
        if x[0] > -1:
            a = y
        hl.store(y, [tile], a)
    return out


@skipUnlessBackends(["triton", "pallas"])
@pytest.mark.parametrize(
    ("fn", "operations"),
    [
        (stored_into_itself_under_two_copies, {("y", "store")}),
        (stored_into_itself_under_three_copies, {("y", "store")}),
        # A join of copies (`_phi`): the copy before the arm is the arm's
        # operand, its first use that takes the value, and the arm's own copy
        # is the arm's result, whose code is in the arm.
        (stored_into_itself_under_a_copy_of_each_arm, {("y", "branch")}),
    ],
)
def test_the_record_judges_a_use_with_every_copy_of_the_tensor(
    fn: Callable[..., torch.Tensor], operations: set[tuple[str, str]]
) -> None:
    # CuTe and Metal refuse a value of the tensor's whole shape at a tile.
    code = _code_at(fn, _vector(), _vector())
    assert set(_record(code).values()) == operations
    assert not _placeholders_without_an_entry(code)


def remote_copy_at_a_host_index_then_stored(
    x: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        d = hl.make_async_remote_copy(x, [idx], 0, out, [tile])
        d.start()
        d.wait()
        hl.store(out, [tile], idx)
    return out


@skipUnlessBackends(["pallas"])
def test_a_remote_copys_rank_zero_index_takes_the_value() -> None:
    # Its lowerings print the index into the pointer as it is: the copy is
    # the first use that takes the value, before the store.
    x = torch.arange(8)
    code = _code_at(remote_copy_at_a_host_index_then_stored, x, torch.tensor(1))
    assert _record(code) == {
        "_unloaded_host_tensor_idx": ("idx", "make_async_remote_copy")
    }


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.cuda
@pytest.mark.parametrize(("block", "operation"), [(32, "atomic_add"), (128, "store")])
def test_the_launch_names_the_operation_of_the_side_that_is_compiled(
    block: int, operation: str
) -> None:
    x, y = torch.arange(128.0, device=DEVICE), torch.tensor(3.0, device=DEVICE)
    config = helion.Config(block_sizes=[block])
    with pytest.raises(exc.HostTensorDirectUsage, match=f"in op '{operation}'"):
        _launch(added_or_stored_under_a_block_size_branch, config, x, y)


def other_error_after_a_dropped_side(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    bs = hl.register_block_size(x.size(0))
    small = hl.constexpr(bs < 64)
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0), block_size=bs):
        if small:
            out[tile] = x[tile] + 1
        else:
            v = y
            hl.store(out, [tile], v)
        out[tile] = hl.inline_triton(
            "{0} + not_defined", args=(x[tile],), output_like=x[tile]
        )
    return out


@skipUnlessBackends(["triton"])
@pytest.mark.cuda
def test_another_failure_beside_a_dropped_side_is_the_compilers_own() -> None:
    # Triton's error quotes the source lines around the failing node, the
    # dropped side's placeholder among them: only its diagnostic counts.
    x, y = torch.arange(128.0, device=DEVICE), torch.tensor(3.0, device=DEVICE)
    with pytest.raises(Exception, match="not_defined is not defined") as raised:
        _launch(other_error_after_a_dropped_side, helion.Config(block_sizes=[32]), x, y)
    assert not isinstance(raised.value, exc.HostTensorDirectUsage)


def stored_under_a_name_in_the_interpreter(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # A kernel of its own, whose module no other test loads with the
    # compiler's `JITFunction`.
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        v = y
        hl.store(out, [tile], v)
    return out


@skipUnlessBackends(["triton"])
def test_the_launch_names_the_tensor_in_tritons_interpreter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `triton.jit` makes an `InterpretedFunction`, which keeps the kernel's
    # function in `fn` as a `JITFunction` does.
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    x, y = torch.arange(128.0), torch.tensor(3.0)
    kernel = helion.kernel(
        stored_under_a_name_in_the_interpreter,
        static_shapes=True,
        autotune_effort="none",
    )
    bound = kernel.bind((x, y))
    with pytest.raises(exc.HostTensorDirectUsage, match=_REFUSAL):
        bound.compile_config(bound.config_spec.default_config())(x, y)


# The handler, as the launchers that do not run here call it (Metal's, whose
# MSL compiles on a Mac only, and FlyDSL's compile, which is not installed).


def _failure(name: str) -> NameError:
    try:
        raise NameError(f"name '{name}' is not defined")
    except NameError as error:
        return error


_MODULE = {_RECORD: {"_unloaded_host_tensor_y": ("y", "store")}}


def test_the_handler_raises_the_refusal_from_the_failure() -> None:
    failure = _failure("_unloaded_host_tensor_y")
    with pytest.raises(exc.HostTensorDirectUsage, match=_REFUSAL) as raised:
        host_tensor_placeholders.raise_unloaded_host_tensor(failure, lambda: _MODULE)
    assert raised.value.__cause__ is failure
    # Triton's own NameError, raised bare under TRITON_FRONT_END_DEBUGGING=1,
    # alone and as the cause of an error raised from it.
    bare = NameError("_unloaded_host_tensor_y is not defined")
    with pytest.raises(exc.HostTensorDirectUsage, match=_REFUSAL):
        host_tensor_placeholders.raise_unloaded_host_tensor(bare, lambda: _MODULE)
    wrapped = RuntimeError("the compile failed")
    wrapped.__cause__ = bare
    with pytest.raises(exc.HostTensorDirectUsage, match=_REFUSAL) as raised:
        host_tensor_placeholders.raise_unloaded_host_tensor(wrapped, lambda: _MODULE)
    assert raised.value.__cause__ is wrapped
    # Each link is read whole before its cause: the bare `y` first, not the
    # `z` of the error it was raised from.
    first = NameError("_unloaded_host_tensor_y is not defined")
    first.__cause__ = _failure("_unloaded_host_tensor_z")
    module = {_RECORD: {**_MODULE[_RECORD], "_unloaded_host_tensor_z": ("z", "load")}}
    with pytest.raises(exc.HostTensorDirectUsage, match=_REFUSAL):
        host_tensor_placeholders.raise_unloaded_host_tensor(first, lambda: module)


@pytest.mark.parametrize("device_code_in_strings", [False, True])
def test_shared_inductor_wrapper_namespaces_diagnostic_records(
    device_code_in_strings: bool,
) -> None:
    # The same host variable can name a different invalid operation in each
    # template. MSL expressions can carry placeholders inside Python strings.
    placeholder = "_unloaded_host_tensor_y"
    body = (
        f"return {placeholder!r}" if device_code_in_strings else f"return {placeholder}"
    )
    namespace: dict[str, object] = {}
    for suffix, operation in (("first", "store"), ("second", "add")):
        module = ast.parse(f"def {suffix}():\n    {body}")
        module.body.append(
            host_tensor_placeholders.record_statement({placeholder: ("y", operation)})
        )
        module.body.extend(
            ast.parse(
                f"def host_{suffix}({placeholder}):\n    return {placeholder}"
            ).body
        )
        host_tensor_placeholders.namespace_inductor_record(
            module, suffix, device_code_in_strings=device_code_in_strings
        )
        assert f"return {placeholder}_{suffix}" in ast.unparse(module).replace("'", "")
        host_body = ast.unparse(module.body[-1])
        assert host_body.endswith(f"return {placeholder}")
        exec(
            compile(ast.fix_missing_locations(module), "<generated>", "exec"), namespace
        )
    for suffix, operation in (("first", "store"), ("second", "add")):
        with pytest.raises(exc.HostTensorDirectUsage, match=f"in op '{operation}'"):
            host_tensor_placeholders.raise_unloaded_host_tensor(
                _failure(f"{placeholder}_{suffix}"), lambda: namespace
            )


def _loaded_with_colliding_host_param(
    _unloaded_host_tensor_y: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(_unloaded_host_tensor_y)
    for tile in hl.tile(_unloaded_host_tensor_y.size(0)):
        out[tile] = hl.load(_unloaded_host_tensor_y, [tile], extra_mask=y)
    return out


def test_rename_with_placeholders_preserves_two_template_diagnostics() -> None:
    from helion import _compat

    if not _compat.supports_torch_compile_fusion():
        pytest.skip("this PyTorch build lacks Helion template fusion entrypoints")
    from torch._inductor.utils import Placeholder

    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

    # Drive the real Inductor template renamer on two invalid kernels that both
    # name host tensor `y` for different operations, with a host parameter that
    # matches the placeholder spelling.
    cases = (
        (stored_by_hl_store, (_vector(), torch.tensor(3.0)), "store"),
        (_loaded_with_colliding_host_param, (_vector(), torch.tensor(True)), "load"),
    )
    sources: list[str] = []
    for idx, (fn, args, _) in enumerate(cases):
        kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
        bound = cpu_bind(kernel, args)
        root = ast.parse(bound.to_code(bound.config_spec.default_config()))
        template = HelionTemplateBuffer.__new__(HelionTemplateBuffer)
        template._helion_kernel = kernel
        template._bound_kernel = bound
        template._rename_with_placeholders(root)
        if idx:
            root.body = [
                stmt
                for stmt in root.body
                if not isinstance(stmt, ast.ImportFrom) or stmt.module != "__future__"
            ]
        sources.append(
            ast.unparse(root).replace(
                str(Placeholder.KERNEL_NAME), f"generated_kernel_{idx}"
            )
        )
    assert "_unloaded_host_tensor_y_generated_kernel_0" in sources[0]
    assert "_unloaded_host_tensor_y_generated_kernel_1" in sources[1]
    combined = ast.parse("\n\n".join(sources))
    host_fn = next(
        stmt
        for stmt in combined.body
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "generated_kernel_1"
    )
    host_names = {node.id for node in ast.walk(host_fn) if isinstance(node, ast.Name)}
    assert "_unloaded_host_tensor_y" in host_names
    assert "_unloaded_host_tensor_y_generated_kernel_1" not in host_names
    record_updates = [stmt for stmt in combined.body if isinstance(stmt, ast.Expr)]
    assert len(record_updates) == 2
    namespace: dict[str, object] = {}
    exec(compile(ast.Module(record_updates, []), "<generated>", "exec"), namespace)
    for idx, (_, _, op) in enumerate(cases):
        with pytest.raises(exc.HostTensorDirectUsage, match=f"in op '{op}'"):
            host_tensor_placeholders.raise_unloaded_host_tensor(
                _failure(f"_unloaded_host_tensor_y_generated_kernel_{idx}"),
                lambda: namespace,
            )


class _QuotingError(Exception):
    """An error that quotes source lines beside its diagnostic, as Triton's
    `CompilationError` does (`error_message`)."""

    def __init__(self, source: str, error_message: str) -> None:
        super().__init__(f"{source}\n{error_message}")
        self.error_message = error_message


def test_the_handler_leaves_other_failures_alone() -> None:
    def not_asked() -> dict[str, object]:
        raise AssertionError("the module is asked for an error without a name")

    host_tensor_placeholders.raise_unloaded_host_tensor(_failure("x"), not_asked)
    # Another diagnostic beside a quoted line that holds the placeholder.
    quoting = _QuotingError(
        "v_0 = _unloaded_host_tensor_y", "NameError('not_defined is not defined')"
    )
    host_tensor_placeholders.raise_unloaded_host_tensor(quoting, not_asked)
    named = _QuotingError("", "NameError('_unloaded_host_tensor_y is not defined')")
    with pytest.raises(exc.HostTensorDirectUsage, match=_REFUSAL):
        host_tensor_placeholders.raise_unloaded_host_tensor(named, lambda: _MODULE)
    # A diagnostic of another kind that a user's message spells like one
    # (`tl.static_assert`'s, in `error_message` as well).
    asserted = _QuotingError("", "_unloaded_host_tensor_y is not defined")
    host_tensor_placeholders.raise_unloaded_host_tensor(asserted, not_asked)
    # Python's forms, read only of a NameError: the bare one, and a user's
    # assertion that spells Python's message (`tl.static_assert` through
    # `hl.inline_triton`, in `error_message`).
    spelled = RuntimeError("_unloaded_host_tensor_y is not defined")
    host_tensor_placeholders.raise_unloaded_host_tensor(spelled, not_asked)
    python_spelled = _QuotingError("", "name '_unloaded_host_tensor_y' is not defined")
    host_tensor_placeholders.raise_unloaded_host_tensor(python_spelled, not_asked)
    # An error raised `from None` while the placeholder's failure is handled.
    try:
        try:
            raise _failure("_unloaded_host_tensor_y")
        except NameError:
            raise RuntimeError("another failure") from None
    except RuntimeError as unrelated:
        host_tensor_placeholders.raise_unloaded_host_tensor(unrelated, not_asked)
    # A placeholder that the kernel's module does not record.
    host_tensor_placeholders.raise_unloaded_host_tensor(
        _failure("_unloaded_host_tensor_z"), lambda: _MODULE
    )
    host_tensor_placeholders.raise_unloaded_host_tensor(
        _failure("_unloaded_host_tensor_y"), dict
    )


def test_metals_launcher_raises_the_refusal() -> None:
    def launch(*args: object) -> None:
        raise _failure("_unloaded_host_tensor_y")

    kernel = SimpleNamespace(
        launch=launch, lay_out=lambda layout: None, fn_globals=_MODULE
    )
    with pytest.raises(exc.HostTensorDirectUsage, match=_REFUSAL):
        default_metal_launcher(kernel, (1,))  # pyrefly: ignore [bad-argument-type]


# CuTe's computed fragment prints the placeholder for an operand of its own.


def added_from_a_host_list_into_a_local(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    sources = [y, z + 1]
    for row in hl.grid(x.size(0)):
        lane = hl.arange(x.size(1))
        local = hl.zeros([4], dtype=x.dtype)
        hl.atomic_add(local, [lane % 4], sources[1])
        out[row, :] = local
    return out


@skipUnlessBackends(["cute"])
def test_the_fragments_record_names_the_host_expression_and_the_operation() -> None:
    with mock_cuda_unavailable(), tcgen05_target(), forbid_native_compile():
        code = _code_at(
            added_from_a_host_list_into_a_local,
            _rows(),
            torch.tensor(3.0),
            torch.tensor(5.0),
            block_sizes=[],
        )
    assert list(_record(code).values()) == [("sources[1]", "atomic_add")]


def stored_through_copies_in_a_fragments_arm(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for row in hl.grid(x.size(0)):
        count = hl.zeros([1], dtype=torch.int32)
        column = hl.arange(x.size(1))
        positive = (x[row, column] > 0).to(torch.int32)
        hl.atomic_add(count, [torch.zeros_like(column)], positive)
        if count.sum() <= 4:
            out[row, :] = x[row, :]
        else:
            a = y
            b = a
            hl.store(out, [row, slice(None)], b)
    return out


@skipUnlessBackends(["cute"])
def test_a_copy_that_is_a_fragments_arm_result_has_an_entry() -> None:
    # The computed fragment compiles from copies of the kernel's graphs; the
    # arm's copy `a` is no result of the arm, and the store takes it via `b`.
    with mock_cuda_unavailable(), tcgen05_target(), forbid_native_compile():
        code = _code_at(
            stored_through_copies_in_a_fragments_arm,
            _rows(),
            torch.tensor(3.0),
            block_sizes=[],
        )
    assert list(_record(code).values()) == [("y", "store")]
    assert not _placeholders_without_an_entry(code)


def placeholder_spelled_in_an_assertion(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = y[tile] + hl.inline_triton(
            "tl.static_assert(True, '_unloaded_host_tensor_y')\n{0}",
            args=(x[tile],),
            output_like=x[tile],
        )
    return out


@skipUnlessBackends(["triton"])
def test_a_string_that_spells_a_placeholder_keeps_no_entry() -> None:
    # Only Metal writes device code into a string; a placeholder's name in a
    # Triton string is no name that the code reads.
    code = _code_at(placeholder_spelled_in_an_assertion, _vector(), _vector())
    assert _record(code) == {}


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
    # before the branch.  A fix makes this ``z``.
    x = _vector()
    y, z = x + 100, x + 200
    bound = _bind(item_rebound_in_a_branch, x, y, z)
    code = bound.to_code(bound.config_spec.default_config())
    out = interpret_triton_selection(
        code, (x, y, z), tmp_path / "item_rebound_in_a_branch.py", monkeypatch
    )
    assert isinstance(out, torch.Tensor)
    torch.testing.assert_close(out, y)
