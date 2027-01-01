from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from dataclasses import replace
import gc
import math
from types import SimpleNamespace
from typing import NamedTuple
from typing import cast
from unittest.mock import Mock
import warnings
import weakref

import pytest
import torch
from torch._dynamo import utils as dynamo_utils
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.utils._pytree import register_pytree_node

import helion
from helion import _dist_utils
from helion._dist_utils import _UNDETECTED_SYMM_MEM_WARNING
from helion._dist_utils import is_symm_mem_tensor
from helion._testing import _get_backend
from helion._testing import cpu_render_target
from helion._testing import pairwise
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.binding_observation import assert_scalar_addition
from helion._testing.cute_codegen import cpu_bind
from helion._testing.search_harness import mock_search
from helion._testing.tunable_fragments import load_host_function
from helion.autotuner import benchmark_job
from helion.autotuner import benchmark_provider
from helion.autotuner import kernel_args
from helion.autotuner.accuracy import AccuracyCheck
from helion.autotuner.accuracy import assert_close
from helion.autotuner.accuracy import relative_l2_disagreement
from helion.autotuner.accuracy import widened
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import MultiShapeBenchmarkProvider
from helion.autotuner.benchmark_provider import _clone_args
from helion.autotuner.benchmark_worker import BenchmarkWorkerUnkillable
from helion.autotuner.external import _ExternalKernelAdapter
from helion.autotuner.external import create_user_config_spec
from helion.autotuner.input_banks import clone_input_banks
from helion.autotuner.kernel_args import ArgsSnapshot
from helion.autotuner.kernel_args import _clone_tensor_leaves
from helion.autotuner.kernel_args import _input_tree_leaves
from helion.autotuner.precompile_future import PrecompileFuture
from helion.autotuner.tensor_serialization import save_tensor_tree
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@dataclass(frozen=True, slots=True)
class _MetadataMarker:
    value: int = 1


_METADATA_ANCHOR = _MetadataMarker()


@helion.kernel(autotune_effort="none")
def _metadata_identity(x, marker):
    out = torch.empty_like(x)
    scale = 1
    if marker is not _METADATA_ANCHOR:
        scale = -1
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * scale
    return out


@pytest.mark.parametrize("private_bank", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_tensor_free_record_preserves_generated_host_identity(private_bank):
    original = (torch.ones(8), _METADATA_ANCHOR)
    cloned = (
        _clone_tensor_leaves(original) if private_bank else _clone_args(original, None)
    )
    with cpu_render_target():
        bound = cpu_bind(_metadata_identity, original)
        launches = []
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda *args, **kwargs: launches.append(args),
            scalar_values=True,
        )
        for args in (original, cloned, (original[0], _MetadataMarker())):
            host(*args)
    assert [
        [arg for arg in launch if type(arg) in (int, float, bool)]
        for launch in launches
    ] == [[1], [1], [-1]]
    assert cloned[1] is _METADATA_ANCHOR
    assert cloned[0] is not original[0]


def test_clone_args_without_a_group_where_torch_cannot_detect_symmetric_memory(
    monkeypatch,
):
    # A PyTorch without ``is_symm_mem_tensor`` asks the process group whether
    # a tensor is symmetric. A caller without a group (a user callable under
    # the external autotuner, in a process that initialized torch.distributed)
    # has none to ask: its tensors are cloned as ordinary ones instead of
    # failing an assertion about the missing group, and since a symmetric
    # tensor among them would be cloned that way too, the process is warned,
    # once.
    monkeypatch.delattr(symm_mem, "is_symm_mem_tensor", raising=False)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dynamo_utils, "warn_once_cache", set())
    x = torch.arange(4.0)

    with pytest.warns(UserWarning) as caught:
        assert not is_symm_mem_tensor(x, None)
        cloned, _other = _clone_args((x, x + 1), None)

    assert cloned is not x
    assert torch.equal(cloned, x)
    assert [str(warning.message) for warning in caught] == [
        _UNDETECTED_SYMM_MEM_WARNING
    ]
    assert "cannot tell a symmetric-memory tensor" in _UNDETECTED_SYMM_MEM_WARNING


def test_no_symmetric_memory_warning_where_torch_detects_it(monkeypatch):
    # With the API (every PyTorch build at hand) the question needs no group,
    # and where torch.distributed is not initialized there is no symmetric
    # memory: neither warns.
    monkeypatch.setattr(dynamo_utils, "warn_once_cache", set())
    x = torch.arange(4.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not is_symm_mem_tensor(x, None)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        # (``raising=False``: a PyTorch without the attribute gets it here)
        monkeypatch.setattr(
            symm_mem, "is_symm_mem_tensor", lambda tensor: False, raising=False
        )
        assert not is_symm_mem_tensor(x, None)
        (cloned,) = _clone_args((x,), None)
    assert torch.equal(cloned, x)


def test_clone_args_preserves_records_outside_selected_storage_paths():
    @dataclass
    class Record:
        value: object
        metadata: object = None

    shared = []
    marker = Record(shared)
    shared.append(marker)
    tensor = torch.arange(4)
    affected = Record(tensor, marker)
    untouched = Record(torch.ones(3), marker)
    args = (tensor, affected, marker, shared, untouched)
    cloned = _clone_args(args, None, idx_to_clone=(0,))
    assert cloned[0] is cloned[1].value
    assert cloned[0] is not tensor and cloned[1] is not affected
    assert cloned[1].metadata is cloned[2] is marker
    assert cloned[3] is shared and cloned[3][0] is marker
    assert cloned[4] is untouched
    cloned[0].add_(5)
    assert torch.equal(tensor, torch.arange(4))


@pytest.mark.parametrize(
    "dtype,first",
    (
        (torch.int8, 3),
        (torch.bfloat16, 1),
        # at a multiple of 16 bytes, and between it and the next of 32
        (torch.bfloat16, 8),
        (torch.bfloat16, 9),
        # at a multiple of 32: a storage of its own
        (torch.float32, 8),
        (torch.qint8, 1),
    ),
)
def test_the_copy_of_a_slice_keeps_its_distance_from_32_bytes(
    dtype: torch.dtype, first: int
) -> None:
    # A kernel that loads x = buf[1 : 64001].view(64, 1000) by TMA starts at the
    # multiple of 16 bytes before x, and is compiled for the distance. It raised on
    # x.clone(), which starts at such a multiple, so no search of it had a baseline.
    values = torch.arange(300.0)
    if dtype is torch.qint8:
        buf = torch.quantize_per_tensor(values, 0.5, 3, dtype)
    else:
        buf = values.to(dtype)
    assert buf.data_ptr() % 32 == 0
    x = buf[first : first + 192].view(12, 16)
    (copied,) = _clone_args((x,), None)
    assert torch.equal(copied, x)
    assert copied.stride() == x.stride() and not copied._is_view()
    size = x.element_size()
    # (a clone of a quantized tensor keeps its scale, and runs on no compiled kernel)
    distance = 0 if x.is_quantized else x.data_ptr() % 32
    assert copied.data_ptr() % 32 == distance
    # The bytes before it are in its storage, and no other part of buf.
    assert copied.storage_offset() * size == distance
    assert copied.untyped_storage().nbytes() == distance + 192 * size


def test_tensor_free_record_and_function_cycles_keep_original_identity():
    @dataclass
    class Record:
        value: object = None

    record = Record()

    def inner():
        return record

    def outer():
        return inner()

    shared = [record, outer]
    record.value = shared
    args = (torch.arange(4), record, shared, inner, outer)
    for cloned in (_clone_args(args, None), _clone_tensor_leaves(args)):
        assert cloned[0] is not args[0]
        assert cloned[1] is record and cloned[2] is shared
        assert cloned[3] is inner and cloned[4] is outer
        assert cloned[4]() is record


def _container_identity_reference(x, left, right):
    return x + (2 if left is right else 5)


@helion.kernel(
    autotune_baseline_fn=_container_identity_reference, autotune_effort="none"
)
def _container_identity(x, left, right):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        if left is right:
            out[tile] = x[tile] + 2
        else:
            out[tile] = x[tile] + 5
    return out


@pytest.mark.parametrize("alias", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_container_identity_baseline_matches_compiled_branch(monkeypatch, alias):
    x = torch.arange(4, dtype=torch.float32)
    left = [x]
    right = left if alias else [x]
    args = (x, left, right)
    with cpu_render_target():
        bound = cpu_bind(_container_identity, args)
        assert_scalar_addition(bound, 2 if alias else 5)
    provider = object.__new__(LocalBenchmarkProvider)
    provider.kernel = bound
    provider.settings = bound.settings
    provider.args = args
    monkeypatch.setattr(benchmark_provider, "synchronize_device", lambda: None)
    output, mutated, post_args = provider._compute_baseline()
    assert torch.equal(output, x + (2 if alias else 5))
    assert mutated == []
    assert (post_args[1] is post_args[2]) is alias
    assert post_args[0] is post_args[1][0] is post_args[2][0]
    assert torch.equal(x, torch.arange(4, dtype=torch.float32))


@helion.kernel(autotune_effort="none")
def _write_one_of_two(x, left, right, pick: int):
    if pick:
        out = left
    else:
        out = right
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]


@helion.kernel(autotune_effort="none")
def _write_in_a_snippet(x, table, out):
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.inline_triton(
            "{0} + tl.load({1})", (x[tile], table), output_like=x[tile]
        )


def _half(tensor):
    return tensor.size(0) // 2


@helion.kernel(autotune_effort="none")
def _write_after_a_call(x, out, half):
    n = half(x)
    for tile in hl.tile(n):
        out[tile] = x[tile]


@helion.kernel(autotune_effort="none")
def _write_one_of_two_after_a_call(x, left, right, pick: int, half):
    n = half(x)
    if pick:
        out = left
    else:
        out = right
    for tile in hl.tile(n):
        out[tile] = x[tile]


@helion.kernel(autotune_effort="none")
def _write_through_a_pointer(x, pointers, like):
    for row, tile in hl.tile([like.size(0), like.size(1)]):
        tensors = hl.stacktensor_like(like, pointers[:])
        tensors[row, tile] = x[row, tile][None]


@helion.kernel(autotune_effort="none")
def _read_through_a_pointer(out, pointers, like):
    for row, tile in hl.tile([like.size(0), like.size(1)]):
        tensor = hl.stacktensor_like(like, pointers[0])
        out[row, tile] = tensor[row, tile]


_FOUR = torch.zeros(4)


@pytest.mark.parametrize(
    "kernel, args, written",
    [
        (_write_one_of_two, (_FOUR, _FOUR.clone(), _FOUR.clone(), 1), {1, 2}),
        (_write_in_a_snippet, (_FOUR, _FOUR.clone(), _FOUR.clone()), {1, 2}),
        (_write_after_a_call, (_FOUR, _FOUR.clone(), _half), {1}),
        (
            _write_one_of_two_after_a_call,
            (_FOUR, _FOUR.clone(), _FOUR.clone(), 1, _half),
            {1, 2},
        ),
        pytest.param(
            _write_through_a_pointer,
            (
                torch.zeros(1, 4),
                torch.zeros(1, dtype=torch.uint64),
                torch.zeros(1, 4),
            ),
            set(),
            marks=pytest.mark.skipif(
                _get_backend() == "pallas",
                reason="Pallas binds no kernel with hl.stacktensor_like",
            ),
        ),
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_an_argument_that_the_code_may_write_counts_as_written(kernel, args, written):
    """A tensor that the host code picks at run time is one of several, and an
    opaque op may write what it is given. A call that the host code makes hides where
    the tensors come from, but not that this one is stored to. No argument counts for
    what a device pointer leads to: its copy would hold the same pointer."""
    with cpu_render_target():
        assert cpu_bind(kernel, args).written_arg_indices(args) == written


@helion.kernel(autotune_effort="none")
def _sum_in_a_loop(x, index, out):
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile])
        for part in hl.tile(x.size(0)):
            acc = acc + x[part].sum() * index[tile]
        out[tile] = acc > 0


@helion.kernel(autotune_effort="none")
def _gather(x, index, out):
    for tile in hl.tile(x.size(0)):
        out[tile] = x[index[tile]] > 0


@helion.kernel(autotune_effort="none")
def _gather_by_a_number(x, index, out):
    for tile in hl.tile(x.size(0)):
        out[tile] = index[(x[tile] * 3).long()] > 0


@helion.kernel(autotune_effort="none")
def _count_by_a_number(x, count, out):
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(count, [(x[tile] * 3).long()], 1)


@helion.kernel(autotune_effort="none")
def _gather_by_a_carried_index(x, index, out):
    for tile in hl.tile(x.size(0)):
        at = index[tile]
        for _step in hl.grid(2):
            out[tile] = x[at] > 0
            at = index[at]


@helion.kernel(autotune_effort="none")
def _gather_by_a_number_of_a_loop(x, index, out):
    for tile in hl.tile(x.size(0)):
        at = hl.zeros([tile], dtype=torch.int64)
        for part in hl.tile(x.size(0)):
            at = at + (x[part].sum() * 3).long()
        out[tile] = index[at] > 0


@helion.kernel(autotune_effort="none")
def _gather_by_a_number_in_memory(x, index, out):
    at = torch.empty([x.size(0)], dtype=torch.int64, device=x.device)
    for tile in hl.tile(x.size(0)):
        at[tile] = (x[tile] * 3).long()
    hl.barrier()
    for tile in hl.tile(x.size(0)):
        out[tile] = index[at[tile]] > 0


@helion.kernel(autotune_effort="none")
def _gather_by_a_number_of_the_host(x, index, out):
    at = (x * 3).long()
    for tile in hl.tile(x.size(0)):
        out[tile] = index[at[tile]] > 0


@helion.kernel(autotune_effort="none")
def _gather_by_a_number_in_an_argument(x, index, out):
    index.copy_((x * 3).long())
    for tile in hl.tile(x.size(0)):
        out[tile] = x[index[tile]] > 0


@helion.kernel(autotune_effort="none")
def _gather_by_the_bits_of_a_number(x, index, out):
    bits = x.view(torch.int32)
    for tile in hl.tile(x.size(0)):
        out[tile] = (x[tile] > 0) & (index[bits[tile]] > 0)


@helion.kernel(autotune_effort="none")
def _loop_to_a_number(x, index, out):
    for tile in hl.grid(x.size(0)):
        acc = hl.zeros([])
        for part in hl.tile(0, (x[tile] * 3).long()):
            acc = acc + index[part].sum()
        out[tile] = acc > 0


@helion.kernel(autotune_effort="none")
def _store_under_a_sign(x, index, out):
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], index[tile] > 0, extra_mask=x[tile] > 0)


@helion.kernel(autotune_effort="none")
def _double_in_place(x, index, out):
    for tile in hl.tile(x.size(0)):
        x[tile] = x[tile] * 2
        out[tile] = index[tile] > 0


@helion.kernel(autotune_effort="none")
def _largest_index(x, index, out):
    for tile in hl.tile(x.size(0)):
        out[tile] = index[tile] > x[:].argmax() * 2


@helion.kernel(autotune_effort="none")
def _look_up_in_a_snippet(x, index, out):
    for tile in hl.tile(x.size(0)):
        near = hl.inline_triton(
            "tl.load({0} + tl.cast({1} * 3, tl.int32))",
            (x, x[tile]),
            output_like=x[tile],
        )
        out[tile] = near > index[tile]


@helion.kernel(autotune_effort="none")
def _count_steps(x, index, out):
    for tile in hl.tile(x.size(0)):
        step = hl.zeros([], dtype=torch.int64)
        value = x[tile]
        while step < 3:
            value = value / 2
            step = step + 1
        out[tile] = value > 0.6


@helion.kernel(autotune_effort="none")
def _halve_until_small(x, index, out):
    for tile in hl.tile(x.size(0)):
        value = x[tile].abs().sum()
        while value > 1:
            value = value / 2
        out[tile] = value > 0.6


@helion.kernel(autotune_effort="none")
def _drop_half(x, index, out):
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.rand_like(x[tile]) > x[tile]


@pytest.mark.parametrize(
    "kernel, takes",
    # (one for each way in which a float can steer a kernel, or seems to)
    [
        (_sum_in_a_loop, True),
        (_largest_index, True),
        (_double_in_place, True),
        (_gather, True),
        (_gather_by_a_number_of_a_loop, False),
        (_gather_by_a_number_in_memory, False),
        (_gather_by_a_number_of_the_host, False),
        (_gather_by_a_number_in_an_argument, False),
        (_gather_by_the_bits_of_a_number, False),
        (_loop_to_a_number, False),
        (_store_under_a_sign, False),
        (_gather_by_a_number, False),
        (_count_by_a_number, False),
        (_gather_by_a_carried_index, True),
        (_look_up_in_a_snippet, False),
        (_halve_until_small, False),
        (_count_steps, True),
        (_drop_half, False),
    ],
)
@pytest.mark.skipif(
    _get_backend() == "pallas", reason="Pallas binds no gather at such indices"
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_kernel_may_take_other_floats(kernel, takes):
    """Other floats leave the addresses and the end of a run alone."""
    args = (_FOUR, torch.zeros(4, dtype=torch.int64), torch.zeros(4, dtype=torch.bool))
    with cpu_render_target():
        assert cpu_bind(kernel, args).takes_other_floats is takes


@pytest.mark.skipif(
    _get_backend() == "pallas",
    reason="Pallas binds no kernel with hl.stacktensor_like",
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_kernel_that_writes_through_a_pointer_takes_no_other_floats():
    """It writes the caller's own memory, of which a run has no copy."""
    args = torch.zeros(1, 4), torch.zeros(1, dtype=torch.uint64), torch.zeros(1, 4)
    with cpu_render_target():
        assert not cpu_bind(_write_through_a_pointer, args).takes_other_floats
        assert cpu_bind(_read_through_a_pointer, args).takes_other_floats


@helion.kernel(autotune_effort="none")
def _write_an_entry(x, state):
    for tile in hl.tile(x.size(0)):
        state["out"][tile] = x[tile] * state["scale"][tile]


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_written_entry_of_a_dict_is_found_in_any_order():
    """One binding serves the calls whose dicts have their entries in another
    order."""
    out, scale = torch.zeros(4), torch.ones(4)
    with cpu_render_target():
        bound = cpu_bind(_write_an_entry, (_FOUR, {"out": out, "scale": scale}))
    # (of the flattened arguments x, scale, out)
    args = (_FOUR, {"scale": scale, "out": out})
    assert bound.written_arg_indices(args) == {2}


@helion.kernel(autotune_effort="none", autotune_precompile=None)
def _write_everywhere(x, out, pair, total):
    head = pair[0][: x.size(0)]
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2
        head[tile] = x[tile] + pair[1][tile]
        hl.atomic_add(total, [tile], x[tile])


def _write(x, out, pair, total):
    out.copy_(x * 2)
    pair[0][: x.size(0)].copy_(x + pair[1])
    total.add_(x)


def _write_and_append_a_list(x, out, pair, total):
    _write(x, out, pair, total)
    pair.append([])


def _write_and_insert(x, out, pair, total):
    _write(x, out, pair, total)
    pair.insert(0, x)


def _write_and_insert_a_list(x, out, pair, total):
    _write(x, out, pair, total)
    pair.insert(0, [])


def _write_and_drop(x, out, pair, total):
    _write(x, out, pair, total)
    pair.pop()


def _write_and_drop_the_first(x, out, pair, total):
    _write(x, out, pair, total)
    pair.pop(0)


def _replace(x, out, pair, total):
    out.copy_(x * 2)
    pair[0] = torch.cat([x + pair[1], torch.zeros(4)])
    total.add_(x)


def _replace_and_append_a_list(x, out, pair, total):
    _replace(x, out, pair, total)
    pair.append([])


def _replace_by_an_input_and_append_a_list(x, out, pair, total):
    pair[0] = x
    pair.append([])


def _provider_of(monkeypatch, baseline_fn, holds_the_result):
    x = torch.arange(1.0, 5.0)
    out, head = torch.zeros(4), torch.zeros(8)
    if holds_the_result:
        out, head[:4] = x * 2, x + 1
    args = (x, out, [head, torch.ones(4)], x.clone())
    with cpu_render_target():
        bound = cpu_bind(_write_everywhere, args)
    provider = object.__new__(LocalBenchmarkProvider)
    provider.kernel = bound
    provider.settings = replace(bound.settings, autotune_baseline_fn=baseline_fn)
    provider.config_spec = bound.config_spec
    provider.args = args
    monkeypatch.setattr(benchmark_provider, "synchronize_device", lambda: None)
    monkeypatch.setattr(bound, "compile_config", lambda *a, **k: _write)
    return provider


# (Each function with buffers that hold the result, which only the version counter or
# a new tensor shows to be written, and with others, which a stale copy would show.)
@pytest.mark.parametrize("holds_the_result", [True, False])
@pytest.mark.parametrize(
    "baseline_fn",
    [
        None,
        _write,
        _write_and_append_a_list,
        _write_and_insert_a_list,
        _write_and_drop,
        _replace,
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_what_the_baseline_wrote_is_compared(
    monkeypatch, baseline_fn, holds_the_result
):
    """An output buffer can hold the baseline's result before the search: an
    earlier call filled it, or the allocator made it of a freed result. The
    baseline's run then leaves it as it was, and it is compared all the same. The
    default config wrote what the kernel stores to: a tensor, one that the host code
    takes a view of, and the target of an atomic. A custom baseline wrote the
    tensors whose version counter moved and those that it put into the arguments.
    It may add an entry to a list, or drop one, whose tensor then counts."""
    provider = _provider_of(monkeypatch, baseline_fn, holds_the_result)
    # (An inference tensor has no version counter.)
    with torch.inference_mode(baseline_fn is not None):
        _output, mutated, post_args = provider._compute_baseline()
    # (of the flattened arguments x, out, pair[0], pair[1], total)
    x = provider.args[0]
    assert mutated == [1, 2, 4]
    pair = [torch.cat([x + 1, torch.zeros(4)]), torch.ones(4)]
    assert_close((x, x * 2, pair, x * 2), post_args, atol=0, rtol=0)


@pytest.mark.parametrize(
    "baseline_fn",
    [
        _write_and_insert,
        _write_and_drop_the_first,
        _replace_and_append_a_list,
        _replace_by_an_input_and_append_a_list,
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_baseline_that_moves_entries_is_refused(monkeypatch, baseline_fn):
    """It also adds an entry or drops one. What it computed for which argument is not
    known."""
    provider = _provider_of(monkeypatch, baseline_fn, False)
    with pytest.raises(helion.exc.AutotuneError, match="moved or replaced others"):
        provider._compute_baseline()


def _write_the_second_and_drop_the_first(x, out, pair, total):
    pair[1].add_(1)
    pair.pop(0)


@pytest.mark.parametrize(
    "checks",
    [
        {"CHECK_INPUT_ACCURACY": "0"},
        {"autotune_accuracy_check": False},
        {"autotune_baseline_accuracy_check_fn": lambda actual, expected: None},
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_baseline_may_move_entries_that_are_not_compared(monkeypatch, checks):
    """No candidate may write the caller's tensor then either, nor the one whose place
    another took."""
    provider = _provider_of(monkeypatch, _write_the_second_and_drop_the_first, False)
    if "CHECK_INPUT_ACCURACY" in checks:
        monkeypatch.setenv("CHECK_INPUT_ACCURACY", "0")
    else:
        provider.settings = replace(provider.settings, **checks)
    _output, provider.mutated_arg_indices, _post_args = provider._compute_baseline()
    assert provider.mutated_arg_indices == [2, 3]
    x, _out, pair, _total = provider.fresh_benchmark_args()
    assert x is provider.args[0]
    assert all(own is not old for own, old in zip(pair, provider.args[2], strict=True))


def _replace_and_append_to_the_pair(x, out, pair, total):
    pair[0] = pair[0] + 1
    pair.append([])


def test_a_replaced_entry_is_copied_where_it_is_not_compared(monkeypatch):
    provider = _provider_of(monkeypatch, _replace_and_append_to_the_pair, False)
    check = {"autotune_baseline_accuracy_check_fn": lambda actual, expected: None}
    provider.settings = replace(provider.settings, **check)
    assert provider._compute_baseline()[1] == [2]


def _provider_of_a_rank(monkeypatch, args, symmetric):
    """A provider of one rank of two, and the other one's answers. (``symmetric``: the
    ids of the tensors in such memory.)"""
    provider = object.__new__(LocalBenchmarkProvider)
    provider.kernel = Mock(env=Mock(process_group_name="group"))
    provider.args = args
    peer = Mock()
    is_symmetric = lambda t, name=None: id(t) in symmetric  # noqa: E731
    monkeypatch.setattr(benchmark_provider.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(benchmark_provider, "is_symm_mem_tensor", is_symmetric)
    monkeypatch.setattr(kernel_args, "is_symm_mem_tensor", is_symmetric)
    monkeypatch.setattr(
        benchmark_provider,
        "all_gather_object",
        lambda own, process_group_name=None: [own, peer(own)],
    )
    return provider, peer


def test_every_rank_copies_symmetric_memory_that_one_wrote(monkeypatch):
    """The copy is a collective, in which each takes part. Whether a rank compares its
    arguments stays its own matter, as do the tensors in ordinary memory."""
    x, out = torch.zeros(4), torch.zeros(4)
    args = ({"x": x, "out": out},)
    provider, peer = _provider_of_a_rank(monkeypatch, args, {id(out)})
    # (By its path: the peer may have the dict in the other order.)
    _x_path, out_path = map(kernel_args.path_order, kernel_args._leaf_paths(args))
    peer.side_effect = lambda own: [out_path]
    for own, compared in (([], []), ([0], [0]), ([1], [1])):
        provider.mutated_arg_indices = provider._with_symmetric_memory_of_other_ranks(
            own
        )
        assert provider.mutated_arg_indices == sorted({*own, 1})
        assert provider._compared_arg_indices == compared


@pytest.mark.parametrize("fault", [None, "device", "gather"])
def test_execution_copy_of_a_peers_mutation(monkeypatch, fault):
    out = torch.ones(1)
    provider, peer = _provider_of_a_rank(monkeypatch, (out, out), {id(out)})
    peer.return_value = [
        kernel_args.path_order(kernel_args._leaf_paths(provider.args)[0])
    ]
    provider.mutated_arg_indices = provider._with_symmetric_memory_of_other_ranks([])
    peer.reset_mock()
    peer.return_value = None
    rendezvous = Mock()
    monkeypatch.setattr(kernel_args, "get_signal_pad_ptrs_dev", lambda t, name: 0)
    monkeypatch.setattr(symm_mem, "rendezvous", rendezvous)
    monkeypatch.setattr(symm_mem, "empty", torch.empty)
    if fault is None:
        first, alias = provider.fresh_benchmark_args()
        assert first is alias and first is not out and torch.equal(first, out)
        rendezvous.assert_called_once_with(first, "group")
        assert peer.call_count == 2  # Before the one rendezvous and before launch.
        return

    # An unusable device cannot gather. A failed gather must not be retried.
    if fault == "device":
        error = RuntimeError("CUDA error: an illegal memory access was encountered")
        monkeypatch.setattr(symm_mem, "empty", Mock(side_effect=error))
    else:
        error = RuntimeError("gather failed")
        peer.side_effect = error
    with pytest.raises(RuntimeError) as raised:
        provider.fresh_benchmark_args()
    assert raised.value is error
    assert peer.call_count == (0 if fault == "device" else 1)
    rendezvous.assert_not_called()


# Baseline and custom runs copy everything. A candidate copies its
# mutations twice, once for compilation and again for a successful
# compile's launch. Fail an allocation, a copy before rendezvous, or
# an ordinary clone after the last symmetric rendezvous.
@pytest.mark.parametrize(
    "run, fault",
    [
        ("baseline", "empty"),
        ("baseline", "copy"),
        ("candidate", "empty"),
        ("candidate", "copy"),
        ("candidate", "ordinary"),
        ("launch", "empty"),
        ("launch", "copy"),
        ("launch", "ordinary"),
        ("custom", "empty"),
    ],
)
def test_symmetric_execution_copy_failure(monkeypatch, run, fault):
    """Replay the failing rank's gathers on its peer. The copies for the
    precompile succeed. Neither rank may rendezvous a failed execution
    copy or launch alone. Both skip a failed candidate together."""
    config = helion.Config(block_sizes=[1])
    first, second, ordinary = torch.zeros(1), torch.ones(1), torch.ones(2)
    launch = Mock()
    provider = mock_search(
        helion.Settings(
            autotune_precompile="fork",
            autotune_accuracy_check=False,
            autotune_baseline_fn=launch if run == "custom" else None,
        ),
        args=(first, second, ordinary),
        env=SimpleNamespace(device=torch.device("cpu"), process_group_name="group"),
        compile_config=Mock(return_value=launch),
    ).benchmark_provider
    error = torch.OutOfMemoryError("CUDA out of memory")
    rendezvous = Mock()
    gathered = []
    original_copy = torch.Tensor.copy_
    original_clone = torch.Tensor.clone

    def gather(obj, process_group_name):
        assert process_group_name == "group"
        if local:
            gathered.append((rendezvous.call_count, obj))
            return [obj, obj]
        count, other = next(peer)
        assert count == rendezvous.call_count
        return [other, obj]

    def precompile(**kwargs):
        nonlocal executing
        executing = run != "launch"
        return PrecompileFuture.skip(kwargs["ctx"], config, True)

    def compile_in_process(*args):
        nonlocal executing
        assert run == "launch"
        executing = True

    def allocate(*args, **kwargs):
        if executing and local and fault == "empty":
            raise error
        return torch.empty(*args, **kwargs)

    def copy(tensor, source):
        if executing and local and fault == "copy" and source is second:
            raise error
        return original_copy(tensor, source)

    def clone(tensor):
        if executing and local and fault == "ordinary" and tensor.numel() == 2:
            raise error
        return original_clone(tensor)

    monkeypatch.setattr(
        kernel_args, "is_symm_mem_tensor", lambda t, name: t is not ordinary
    )
    monkeypatch.setattr(kernel_args, "get_signal_pad_ptrs_dev", lambda t, name: 0)
    monkeypatch.setattr(symm_mem, "empty", allocate)
    monkeypatch.setattr(symm_mem, "rendezvous", rendezvous)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    monkeypatch.setattr(torch.Tensor, "clone", clone)
    monkeypatch.setattr(benchmark_provider, "all_gather_object", gather)
    monkeypatch.setattr(_dist_utils, "all_gather_object", gather)
    monkeypatch.setattr(PrecompileFuture, "create", staticmethod(precompile))
    try:
        for local in (True, False):
            peer = iter(gathered)
            executing = run == "custom"
            rendezvous.reset_mock()
            if run in ("candidate", "launch"):
                provider.mutated_arg_indices = [0, 1, 2]
                provider._copies_symmetric_memory = True
                _, ok = provider._precompile_candidates([config], [launch], None)
                assert ok == [True]
                # The failure is already shared. Skip the config without
                # a second vote. Only the failing rank records the error.
                before = provider._autotune_metrics.num_compile_failures
                debug = Mock()
                with monkeypatch.context() as executing_rank:
                    executing_rank.setattr(dist, "is_initialized", lambda: True)
                    executing_rank.setattr(
                        benchmark_provider, "_triton_compile", compile_in_process
                    )
                    executing_rank.setattr(provider.log, "debug", debug)
                    assert provider._benchmark_function(config, launch) == math.inf
                assert provider._autotune_metrics.num_compile_failures == before + int(
                    local
                )
                if not local:
                    assert "failed on a peer rank" in debug.call_args.args[0]()
                assert gathered[-1] == (
                    rendezvous.call_count,
                    f"OutOfMemoryError: {error}",
                )
            else:
                with pytest.raises(
                    torch.OutOfMemoryError if local else helion.exc.AutotuneError
                ) as raised:
                    if run == "baseline":
                        provider._run_baseline_config(config, "Reference")
                    else:
                        provider._custom_baseline()
                if local:
                    assert raised.value is error
                else:
                    assert (
                        str(raised.value)
                        == f"on a peer rank, OutOfMemoryError: {error}"
                    )
            if not local:
                assert list(peer) == []
            launch.assert_not_called()
            assert executing
            precompiled = {"custom": 0, "launch": 4}.get(run, 2)
            assert (
                rendezvous.call_count
                == precompiled + {"empty": 0, "copy": 1, "ordinary": 2}[fault]
            )
    finally:
        provider.cleanup()


def test_candidate_propagates_a_failed_copy_agreement(monkeypatch):
    provider = mock_search(
        helion.Settings(autotune_precompile=None, autotune_accuracy_check=False),
        args=(torch.ones(1),),
        env=SimpleNamespace(device=torch.device("cpu"), process_group_name="group"),
    ).benchmark_provider
    provider.mutated_arg_indices = [0]
    provider._copies_symmetric_memory = True
    gather = Mock(side_effect=RuntimeError("gather failed"))
    rendezvous = Mock()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(kernel_args, "is_symm_mem_tensor", lambda t, name: True)
    monkeypatch.setattr(symm_mem, "empty", torch.empty)
    monkeypatch.setattr(symm_mem, "rendezvous", rendezvous)
    monkeypatch.setattr(benchmark_provider, "all_gather_object", gather)
    launch = Mock()
    try:
        with pytest.raises(RuntimeError, match="gather failed"):
            provider._benchmark_function(helion.Config(), launch)
        gather.assert_called_once_with(None, process_group_name="group")
        rendezvous.assert_not_called()
        launch.assert_not_called()
    finally:
        provider.cleanup()


def test_execution_copies_without_symmetric_memory_need_no_agreement(monkeypatch):
    x = torch.ones(1)
    provider = mock_search(
        helion.Settings(autotune_precompile=None, autotune_accuracy_check=False),
        args=(x,),
        compile_config=lambda config, allow_print: lambda value: value,
    ).benchmark_provider
    # An ordinary kernel may run with torch.distributed initialized. The
    # process group belongs to other work and cannot be used for a copy.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(kernel_args, "is_symm_mem_tensor", lambda t, name: False)
    gather = Mock(side_effect=AssertionError("unexpected agreement"))
    monkeypatch.setattr(benchmark_provider, "all_gather_object", gather)
    monkeypatch.setattr(_dist_utils, "all_gather_object", gather)
    result, _args = provider._run_baseline_config(helion.Config(), "Reference")
    assert result is not x and torch.equal(result, x)
    provider.mutated_arg_indices = [0]
    assert provider.fresh_benchmark_args()[0] is not x
    with monkeypatch.context() as failed:
        error = torch.OutOfMemoryError("no group")
        failed.setattr(benchmark_provider, "_clone_args", Mock(side_effect=error))
        with pytest.raises(torch.OutOfMemoryError, match="no group"):
            provider._benchmark_function(helion.Config(), Mock())
    # Within a group one rank alone can mutate an ordinary tensor.
    provider.kernel.env.process_group_name = "group"
    assert provider.fresh_benchmark_args()[0] is not x
    # A poisoned device cannot participate in the compile agreement.
    error = RuntimeError("CUDA error: an illegal memory access was encountered")
    monkeypatch.setattr(benchmark_provider, "_clone_args", Mock(side_effect=error))
    with pytest.raises(RuntimeError, match="illegal memory access"):
        provider._benchmark_function(helion.Config(), Mock())
    gather.assert_not_called()


@pytest.mark.parametrize("compile_error", [None, RuntimeError("peer compile failed")])
def test_ordinary_copy_failure_meets_the_peer_compile(monkeypatch, compile_error):
    # Only rank zero mutates the ordinary output. Rank one has nothing
    # to clone and goes straight to the in-process compile agreement.
    config = helion.Config(block_sizes=[1])
    out = torch.ones(2)
    launch = Mock()
    provider = mock_search(
        helion.Settings(autotune_precompile=None, autotune_accuracy_check=False),
        args=(out,),
        env=SimpleNamespace(device=torch.device("cpu"), process_group_name="group"),
        compile_config=Mock(return_value=launch),
    ).benchmark_provider
    error = torch.OutOfMemoryError("ordinary copy failed")
    compile_fn = Mock(return_value=compile_error)
    clone = Mock(side_effect=error)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(benchmark_provider, "_triton_compile", compile_fn)
    monkeypatch.setattr(benchmark_provider, "_clone_args", clone)
    compiled = compile_error is None
    gather = Mock(side_effect=lambda obj, process_group_name: [obj, compiled])
    monkeypatch.setattr(benchmark_provider, "all_gather_object", gather)
    try:
        provider.mutated_arg_indices = [0]
        assert provider._benchmark_function(config, launch) == math.inf
        compile_fn.assert_not_called()
        gather.assert_called_once_with(False, process_group_name="group")

        provider.mutated_arg_indices = []
        gather.reset_mock()
        gather.side_effect = lambda obj, process_group_name: [False, obj]
        assert provider._benchmark_function(config, launch) == math.inf
        gather.assert_called_once_with(compiled, process_group_name="group")
        clone.assert_called_once()
        compile_fn.assert_called_once()
        launch.assert_not_called()
    finally:
        provider.cleanup()


def test_codegen_failure_without_pool_prevents_execution_copy(monkeypatch):
    # With no precompile, the very next copies are for the baseline run.
    config = helion.Config(block_sizes=[1])
    error = helion.exc.InvalidConfig("refused on one rank")
    compile_config = Mock(side_effect=[error, Mock()])
    provider = mock_search(
        helion.Settings(autotune_precompile=None, autotune_accuracy_check=False),
        args=(torch.zeros(1),),
        env=SimpleNamespace(device=torch.device("cpu"), process_group_name="group"),
        compile_config=compile_config,
    ).benchmark_provider
    clone = Mock(side_effect=AssertionError("unexpected copy"))
    monkeypatch.setattr(benchmark_provider, "_clone_args", clone)
    gather = Mock(side_effect=lambda obj, process_group_name: [obj, None])
    monkeypatch.setattr(benchmark_provider, "all_gather_object", gather)
    assert provider._compile_baseline_config(config) is error
    failure = gather.call_args.args[0]
    gather.side_effect = lambda obj, process_group_name: [failure, obj]
    with pytest.raises(benchmark_provider._BaselineAttemptError, match="peer rank"):
        provider._run_baseline_config(config, "Reference", shrink=False)
    clone.assert_not_called()


def test_ranks_whose_copies_would_not_match_are_refused(monkeypatch):
    """A rank would wait alone in the copy of a tensor that the other one does not copy,
    holds once in two places, has elsewhere in a record or in another size, or cannot
    copy."""

    @dataclass
    class Record:
        parts: dict[str, object]

    class Pair(NamedTuple):
        parts: object

    a, b, ordinary = (torch.zeros(4) for _ in range(3))
    larger, whole, gaps = torch.zeros(5), torch.zeros(4).int(), torch.zeros(8)[::2]
    held = lambda x: x + b  # noqa: E731
    symmetric = {id(tensor) for tensor in (a, b, larger, whole, gaps)}
    provider, peer = _provider_of_a_rank(monkeypatch, (), symmetric)

    def agree(one, other):
        """Whether a rank with the arguments ``one`` and one with ``other`` go on."""
        peer.side_effect = lambda plan: plan
        provider.args = other
        provider._agree_on_copies()
        peer.side_effect = [peer.call_args.args[0]]
        provider.args = one
        provider._agree_on_copies()

    own = Record({"a": a, "b": b}), held, [a, b], ordinary
    agree(own, (Record({"b": b, "a": a}), held, [a, b], torch.zeros(4)))
    # (One record in two entries, whose order may differ.)
    part = Record({"a": a})
    agree((Record({"x": part, "y": part}),), (Record({"y": part, "x": part}),))
    for one, other in (
        (own, (Record({"a": a, "b": a}), held, [a, b], ordinary)),
        (own, (Record({"a": a, "b": b}), held, [b, a], ordinary)),
        (own, (Record({"a": a, "b": b}), held, [b], ordinary)),
        (own, (Record({"a": a, "b": b}), lambda x: x + a, [a, b], ordinary)),
        (own, (Record({"a": a, "b": b}), held, [a, b], a)),
        *(([a], [other]) for other in (larger, whole, gaps)),
        # (The first one's field is an argument of its own.)
        (Pair(a), Record(a)),
    ):
        with pytest.raises(helion.exc.AutotuneError, match="cannot copy them together"):
            agree(one, other)


def test_a_rank_copies_what_its_baseline_left_alone(monkeypatch):
    """Its baseline may put a tensor in the place of another one that no other rank has
    made. A copy in symmetric memory would wait for them."""
    out, fresh = torch.zeros(4), torch.ones(4)
    provider, _peer = _provider_of_a_rank(monkeypatch, ([out],), {id(out), id(fresh)})
    collective = Mock(side_effect=AssertionError("a collective"))
    monkeypatch.setattr(kernel_args, "_clone_symm_mem_tensor", collective)
    monkeypatch.setattr(kernel_args, "get_signal_pad_ptrs_dev", lambda t, name: -1)
    monkeypatch.setattr(provider, "_agree_on_copies", lambda: None)
    monkeypatch.setattr(provider, "_warn_unpoisoned_allocator", lambda: None)
    monkeypatch.setattr(provider, "_warn_about_nan_baseline", lambda *args: None)
    monkeypatch.setattr(
        provider, "_with_symmetric_memory_of_other_ranks", lambda own: own
    )
    provider._baseline_args_may_cycle = False
    provider.settings = helion.Settings(autotune_baseline_fn=lambda outs: None)
    provider.kernel.possibly_written_arg_indices = lambda args: frozenset()
    monkeypatch.setattr(
        provider, "_custom_baseline", lambda: (None, ([fresh],), [fresh], {0})
    )
    _output, written, ((copy,),) = provider._compute_baseline()
    assert written == [0]
    assert copy is not fresh and copy.tolist() == fresh.tolist()
    assert not collective.called


def test_every_rank_copies_symmetric_memory_in_the_same_order(monkeypatch):
    """Each copy is a collective, and the ranks may have the entries of a dict in another
    order, in a record as well. Each has signal pads of its own, which are no result of
    the kernel."""

    @dataclass
    class Record:
        parts: dict[str, torch.Tensor]
        pads: int
        rank: int

    copied = []

    def clone(tensor, name, *, before_rendezvous=None):
        copied.append(tensor.tolist())
        return tensor.clone()

    pads = lambda tensor, name: tensor.data_ptr() + 1  # noqa: E731
    monkeypatch.setattr(kernel_args, "is_symm_mem_tensor", lambda t, name: True)
    monkeypatch.setattr(kernel_args, "_clone_symm_mem_tensor", clone)
    monkeypatch.setattr(kernel_args, "get_signal_pad_ptrs_dev", pads)
    a, b = torch.zeros(1), torch.ones(1)
    of_a = pads(a, "group")
    args = ({"b": b, "a": a}, of_a, 7, Record({"b": b, "a": a}, of_a, 7))
    copy = _clone_args(args, "group")
    _clone_args(({"a": a, "b": b},), "group")
    _clone_args((Record({"b": b, "a": a}, of_a, 7),), "group")
    assert copied == [[0.0], [1.0]] * 3
    assert copy[1] == copy[3].pads == pads(copy[0]["a"], "group") != of_a
    places = kernel_args.signal_pad_places(args, "group")
    without = kernel_args.without_signal_pads(copy, places)
    assert without[1:3] == (None, 7)
    assert (without[3].pads, without[3].rank) == (None, 7)
    assert kernel_args.signal_pad_places(args, None) == frozenset()
    assert kernel_args.without_signal_pads(copy, frozenset()) is copy
    # Checks compare them so, also behind a run of the baseline or of the kernel that put
    # an ordinary tensor in the place of the one whose pads the number points to.
    provider = object.__new__(LocalBenchmarkProvider)
    provider.kernel = Mock(env=Mock(process_group_name="group"))
    provider.mutated_arg_indices = [0]
    provider._signal_pad_places = places
    provider._effective_atol = provider._effective_rtol = 0.0
    provider._scale_atol = False
    exactly = {"autotune_baseline_atol": 0.0, "autotune_baseline_rtol": 0.0}
    replaced, ran = (
        (dict(of[0], a=torch.zeros(1)), *of[1:3], replace(of[3], parts={}))
        for of in (copy, args)
    )
    kept = (*args[:3], replace(args[3], parts={}))
    for check in (None, AccuracyCheck(atol=0, rtol=0)):
        provider.settings = helion.Settings(
            autotune_baseline_accuracy_check_fn=check, **exactly
        )
        for left, candidate in ((copy, args), (replaced, kept), (replaced, ran)):
            provider._baseline_for_config = lambda config, left=left: (None, left)
            assert provider._validate_against_baseline(helion.Config(), None, candidate)


@helion.kernel(
    autotune_effort="none", autotune_baseline_fn=lambda x, hits, sums, calls: x * 2
)
def _count(x, hits, sums, calls):
    calls.add_(1)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2
        hl.atomic_add(hits, [tile], 1.0)
        hl.atomic_add(sums, [0, tile], x[tile])
    return out


def _run_count(x, hits, sums, calls):
    # (A write of the device code moves no version counter. One of the host code does,
    # and it can change more than values.)
    hits.data.add_(1)
    sums.data[0].add_(x)
    calls.add_(1)
    calls.t_()


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_search_restores_what_only_the_kernel_wrote(monkeypatch):
    """A custom baseline may return the kernel's result and leave alone what the
    kernel writes beside it. Candidates that run in this process write the caller's
    memory there. After the search it holds what it did before, also that of a tensor
    that repeats its elements and of one with gaps between them, and a backward pass
    that needs what the device code wrote has the right values."""
    weight = torch.ones(4, requires_grad=True)
    hits, calls = torch.zeros(8)[::2], torch.zeros(2, 3)
    loss = (weight * hits).sum()
    args = (torch.ones(4), hits, torch.zeros(1, 4).expand(2, -1), calls)
    before = _clone_args(args, None)
    with cpu_render_target():
        bound = cpu_bind(_count, args)
    provider = object.__new__(LocalBenchmarkProvider)
    provider.kernel = bound
    provider.settings = bound.settings
    provider.args = args
    monkeypatch.setattr(benchmark_provider, "synchronize_device", lambda: None)
    _output, provider.mutated_arg_indices, _post_args = provider._compute_baseline()
    assert provider.mutated_arg_indices == []
    for _candidate in range(3):
        _run_count(*provider.fresh_benchmark_args())
    provider._caller_snapshot.restore()
    assert_close(args, before, atol=0, rtol=0)
    loss.backward()
    assert weight.grad.tolist() == [0.0] * 4


@pytest.mark.parametrize(
    "layout",
    [
        lambda memory: memory.unfold(0, 64, 1),
        lambda memory: memory[::2].unfold(0, 4, 1),
        lambda memory: memory[:12].view(3, 4).t(),
        lambda memory: memory[:1].expand(4),
        lambda memory: memory[1:4:2][:1],
        # (18 elements in 14 places)
        lambda memory: memory.as_strided((7, 2), (2, 3)).unfold(0, 3, 2),
        # (12 elements in 11 places, which span 13)
        lambda memory: memory.as_strided((4, 3), (2, 3)),
    ],
)
def test_a_snapshot_has_the_places_of_a_tensor(layout):
    """And none between them, which other code may write meanwhile. It is no larger than
    the memory that they span, though the windows of an unfold share places."""
    memory = torch.arange(127.0)
    before = memory.tolist()
    tensor = layout(memory)
    places = {int(place) for place in tensor.flatten()}
    snapshot = ArgsSnapshot((tensor,), {0})
    ((*_views, kept),) = snapshot._kept
    assert kept.numel() <= 1 + max(places) - min(places)
    memory += 0.5
    snapshot.restore()
    assert memory.tolist() == [
        value if place in places else value + 0.5 for place, value in enumerate(before)
    ]


def test_a_tensor_that_cannot_be_restored_does_not_keep_the_others(monkeypatch):
    """A backward pass that needs it raises then."""
    first, second = torch.zeros(4), torch.zeros(4)
    weight = torch.ones(4, requires_grad=True)
    loss = (weight * first).sum()
    snapshot = ArgsSnapshot((first, second), {0, 1})
    for own in snapshot.args:
        own.data.add_(1)  # (as the device code does, which moves no version counter)
    equal = Mock(side_effect=[RuntimeError("the device is in a bad state"), False])
    monkeypatch.setattr(torch, "equal", equal)
    with pytest.raises(RuntimeError, match="bad state"):
        snapshot.restore()
    assert second.tolist() == [0.0] * 4
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


def test_a_run_on_a_snapshot_leaves_the_callers_tensor_objects_alone():
    """The host code can give a tensor another layout or an autograd history. It can
    also ask for what it does: the static dims that torch.compile was told of are a part
    of a cache key."""
    x = torch.ones(3, 2, requires_grad=True)
    y, hits = x * 2, torch.zeros(2, 3)
    torch._dynamo.mark_static(hits, 0)
    snapshot = ArgsSnapshot((x, y, [hits]), {2})
    own_x, own_y, (own_hits,) = snapshot.args
    for own, tensor in ((own_x, x), (own_y, y), (own_hits, hits)):
        assert own.data_ptr() == tensor.data_ptr()
        assert (own.requires_grad, own.is_leaf) == (
            tensor.requires_grad,
            tensor.is_leaf,
        )
    assert own_hits._dynamo_static_indices == hits._dynamo_static_indices
    own_hits.t_()
    own_hits.add_(own_x)
    assert own_hits.grad_fn is not None
    snapshot.restore()
    assert (hits.shape, hits.grad_fn) == ((2, 3), None)
    assert hits.tolist() == [[0.0] * 3] * 2


def test_a_write_beside_the_elements_fails_a_pending_backward_pass():
    """It is not put back. The backward pass would silently use what is there now."""
    buffer, weight = torch.ones(3), torch.ones((), requires_grad=True)
    loss = weight * buffer[1]
    snapshot = ArgsSnapshot((buffer[::2],), {0})
    snapshot.args[0].as_strided((1,), (1,), 1).add_(1)
    snapshot.restore()
    assert buffer.tolist() == [1.0, 2.0, 1.0]
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


def test_a_snapshot_is_freed_with_its_last_reference():
    """It holds the caller's tensors and copies of them."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        snapshot = ArgsSnapshot((torch.zeros(4),), {0})
        snapshot.restore()
        gone = weakref.ref(snapshot)
        del snapshot
        assert gone() is None
    finally:
        if was_enabled:
            gc.enable()


@pytest.mark.parametrize("inside", [False, True])
def test_an_inference_tensor_is_restored(inside):
    """It has no version counter that could be read in inference mode."""
    with torch.inference_mode():
        x, hits = torch.ones(4), torch.zeros(4)
    with torch.inference_mode(inside):
        snapshot = ArgsSnapshot((x, hits), {1})
        own_x, own_hits = snapshot.args
        with torch.inference_mode():
            own_hits.add_(own_x)
        snapshot.restore()
        assert hits.tolist() == [0.0] * 4


@pytest.mark.parametrize("stopped", [True, False])
def test_a_search_that_cannot_restore_an_argument_raises(stopped):
    """And still releases what it holds. The call would go on with wrong values, also
    where a worker cannot be stopped either: after that error alone the caller of a
    search keeps the config."""
    provider = object.__new__(LocalBenchmarkProvider)
    provider._release = Mock()
    other = Mock()
    if not stopped:
        error = BenchmarkWorkerUnkillable("worker survived kill")
        provider._release.side_effect = other.cleanup.side_effect = error
    of_shapes = object.__new__(MultiShapeBenchmarkProvider)
    of_shapes.children = [provider, other]
    for cleanup in (provider.cleanup, of_shapes._cleanup_children):
        provider._caller_snapshot = Mock()
        provider._caller_snapshot.restore.side_effect = RuntimeError("bad state")
        provider._release.reset_mock()
        with pytest.raises(
            helion.exc.AutotuneError, match="cannot restore them: bad state"
        ):
            cleanup()
        provider._release.assert_called_once_with()
        assert provider._caller_snapshot is None


@helion.kernel(autotune_effort="none")
def _call_on_the_host(x, out, hits):
    hits.add_(1)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]


@helion.kernel(
    autotune_effort="none", ignore_warnings=[helion.exc.TensorOperationInWrapper]
)
def _store_on_the_host(x, out, hits):
    hits[1:] = hits[1:] + 1
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]


@helion.kernel(
    autotune_effort="none", ignore_warnings=[helion.exc.TensorOperationInWrapper]
)
def _store_into_a_tensor_of_the_host(x, out, hits):
    own = torch.zeros_like(x)
    own[1:] = 1
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + own[tile]


_FOUND = []


def _call(function):
    """(A function that holds no tensor, but calls one that may, or finds one.)"""
    function()
    for tensor in _FOUND:
        tensor.add_(1)


@helion.kernel(
    autotune_effort="none", ignore_warnings=[helion.exc.TensorOperationInWrapper]
)
def _call_back(x, out, count):
    _call(count)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]


@helion.kernel(
    autotune_effort="none", ignore_warnings=[helion.exc.TensorOperationInWrapper]
)
def _call_back_alone(device, count):
    _call(count)
    out = torch.empty(4, device=device)
    for tile in hl.tile(4):
        out[tile] = 1
    return out


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_an_argument_may_be_written_where_the_code_does_not_tell():
    """What the host code writes is not known by argument, and an external kernel's
    code says nothing."""
    args = (_FOUR, _FOUR.clone(), _FOUR.clone())
    with cpu_render_target():
        for kernel in (_call_on_the_host, _store_on_the_host):
            bound = cpu_bind(kernel, args)
            assert bound.written_arg_indices(args) == {1}
            assert bound.possibly_written_arg_indices(args) == {0, 1, 2}
        bound = cpu_bind(_write_in_a_snippet, args)
        assert bound.possibly_written_arg_indices(args) == {1, 2}
        bound = cpu_bind(_store_into_a_tensor_of_the_host, args)
        assert bound.possibly_written_arg_indices(args) == {1}
        hits = torch.zeros(4)
        with_a_callback = (_FOUR, _FOUR.clone(), lambda: hits.add_(1))
        bound = cpu_bind(_call_back, with_a_callback)
        assert bound.possibly_written_arg_indices(with_a_callback) == {0, 1, 2}
        without_a_tensor = (torch.device("cpu"), with_a_callback[2])
        bound = cpu_bind(_call_back_alone, without_a_tensor)
        assert bound.possibly_written_arg_indices(without_a_tensor) == {0, 1}
    external = _ExternalKernelAdapter(create_user_config_spec({}), Mock(), args)
    assert external.possibly_written_arg_indices(args) == {0, 1, 2}


@helion.kernel(backend="triton", autotune_effort="none")
def _wait_for_a_peer(x, peer):
    for _ in hl.grid(1):
        hl.remote_barrier(peer[0])
        for tile in hl.tile(x.size(0)):
            x[tile] = x[tile] + 1


@helion.kernel(autotune_effort="none")
def _load_through_a_pointer(x, pointers, like):
    for row, tile in hl.tile([like.size(0), like.size(1)]):
        tensors = hl.stacktensor_like(like, pointers[:])
        x[row, tile] = tensors[row, tile].sum(0)


@helion.kernel(autotune_effort="none")
def _count_at_an_address(x, addresses, pure: hl.constexpr):
    for tile in hl.tile(x.size(0)):
        x[tile] = hl.inline_asm_elementwise(
            "mov.f32 $0, $2;" if pure else "st.global.u32 [$1], 0; mov.f32 $0, $2;",
            "=f,l,f",
            [addresses[tile], x[tile]],
            torch.float32,
            pure,
            1,
        )


@skipIfRefEager("reads compiler state, which ref mode does not build")
@skipUnlessBackends(["triton", "cute"])
def test_which_kernels_reach_past_their_arguments():
    through = (
        torch.zeros(1, 4),
        torch.zeros(1, dtype=torch.uint64),
        torch.zeros(1, 4),
    )
    peer = torch.zeros(1, dtype=torch.int32)
    addresses = torch.zeros(4, dtype=torch.int64)
    with cpu_render_target():
        for kernel, args, reaches in (
            (_store_on_the_host, (_FOUR, _FOUR.clone(), _FOUR.clone()), False),
            (_write_through_a_pointer, through, True),
            (_load_through_a_pointer, through, False),
            (_wait_for_a_peer, (_FOUR.clone(), peer), True),
            (_count_at_an_address, (_FOUR.clone(), addresses, False), True),
            (_count_at_an_address, (_FOUR.clone(), addresses, True), False),
        ):
            assert cpu_bind(kernel, args).reaches_past_its_arguments is reaches, kernel
    external = _ExternalKernelAdapter(create_user_config_spec({}), Mock(), ())
    assert external.reaches_past_its_arguments is False
    assert external.takes_launcher is False


def test_an_argument_that_cannot_be_compared_is_not_taken_as_unchanged(monkeypatch):
    """The comparison takes memory. Without any, it does not show that the baseline
    left the argument alone."""
    provider = object.__new__(LocalBenchmarkProvider)
    provider.args = (torch.zeros(4),)
    error = torch.OutOfMemoryError("CUDA out of memory.")
    monkeypatch.setattr(torch, "equal", Mock(side_effect=error))
    with pytest.raises(torch.OutOfMemoryError):
        provider._baseline_mutations([torch.ones(4)], frozenset())


@dataclass
class _MutableRecord:
    tensor: torch.Tensor
    untouched: torch.Tensor | None = None


def _mutate_record_reference(marker, direct, record, tail):
    record.tensor.add_(marker)
    return record.tensor.clone()


@helion.kernel(autotune_baseline_fn=_mutate_record_reference, autotune_effort="none")
def _mutate_record(marker, direct, record, tail):
    values = record.tensor
    for tile in hl.tile(values.numel()):
        values[tile] = values[tile] + marker
    return values


@pytest.mark.parametrize("alias", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_dataclass_baseline_is_private_and_reports_original_leaf_indices(
    monkeypatch, alias
):
    original = torch.arange(8, dtype=torch.float32)
    direct = original if alias else torch.zeros(8)
    tail = torch.ones(8)
    untouched = torch.arange(3)
    args = (3, direct, _MutableRecord(original, untouched), tail)
    with cpu_render_target():
        bound = cpu_bind(_mutate_record, args)
        code = bound.to_code(helion.Config(block_sizes=[16]))
    assert "record.tensor" in code
    provider = object.__new__(LocalBenchmarkProvider)
    provider.kernel = bound
    provider.settings = bound.settings
    provider.args = args
    monkeypatch.setattr(benchmark_provider, "synchronize_device", lambda: None)
    output, mutated, post_args = provider._compute_baseline()
    assert torch.equal(original, torch.arange(8, dtype=torch.float32))
    assert torch.equal(output, original + 3)
    assert mutated == ([1, 2] if alias else [2])
    assert torch.equal(post_args[2].tensor, original + 3)
    assert torch.equal(post_args[2].untouched, untouched)
    working = _clone_args(args, None, idx_to_clone=mutated)
    assert working[3] is tail
    if alias:
        assert working[1] is working[2].tensor
    _mutate_record_reference(*working)
    assert torch.equal(original, torch.arange(8, dtype=torch.float32))


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("corrupt_mutation", [False, True])
def test_dataclass_worker_accuracy_checks_post_call_fields(
    monkeypatch, alias, corrupt_mutation
):
    tensor = torch.arange(8, dtype=torch.float32)
    direct = tensor if alias else torch.zeros_like(tensor)
    args = (3, direct, _MutableRecord(tensor, torch.ones(3)), torch.zeros(4))
    expected_args = _clone_args(args, None)
    output = _mutate_record_reference(*expected_args)

    def candidate(marker, direct, record, tail):
        assert (direct is record.tensor) is alias
        result = _mutate_record_reference(marker, direct, record, tail)
        if corrupt_mutation:
            record.tensor.add_(1)
        return result

    monkeypatch.setattr(
        benchmark_job, "_load_compiled_fn_for_worker", lambda spec: candidate
    )
    monkeypatch.setattr(benchmark_job, "_unload_compiled_fn", lambda fn: None)
    monkeypatch.setattr(benchmark_job, "load_trusted_kernel_args", lambda path: args)
    monkeypatch.setattr(
        benchmark_job,
        "_load_trusted_baseline_output",
        lambda path: output if path == "output" else expected_args,
    )
    monkeypatch.setattr(benchmark_job, "synchronize_device", lambda: None)
    job = benchmark_job.AccuracyCheckJob(
        None,
        "args",
        "output",
        atol=0,
        rtol=0,
        mutated_arg_indices=(1, 2) if alias else (2,),
        baseline_post_args_path="post-args",
    )
    result = job()
    assert result.ok is not corrupt_mutation
    assert torch.equal(tensor, torch.arange(8, dtype=torch.float32))
    assert torch.equal(args[2].untouched, torch.ones(3))


def test_record_post_call_comparison_checks_fields_and_types():
    original = _MutableRecord(torch.arange(8, dtype=torch.float32))
    copy = _clone_args((original,), None)[0]
    assert_close(copy, original, atol=0, rtol=0)
    assert relative_l2_disagreement(copy, original, 0.0) is None
    copy.tensor.add_(1)
    with pytest.raises(AssertionError):
        assert_close(copy, original, atol=0, rtol=0)
    assert relative_l2_disagreement(copy, original, 0.0) is not None
    with pytest.raises(AssertionError, match="Dataclass type mismatch"):
        assert_close(original, original.tensor, atol=0, rtol=0)
    assert relative_l2_disagreement(original, original.tensor, 0.0) is not None


def _record_tolerances(output, *, post_args=None, written=(0,), settings=None):
    provider = object.__new__(LocalBenchmarkProvider)
    provider.settings = settings or helion.Settings(autotune_fp8_accuracy="bitwise")
    provider._baseline_output = output
    provider._baseline_post_args = post_args
    provider.mutated_arg_indices = [] if post_args is None else [*written]
    provider.log = lambda message: None
    return provider._compute_effective_tolerances()


@pytest.mark.parametrize("mutated", [False, True])
def test_dataclass_fp8_bitwise_accuracy_rejects_changed_bytes(mutated):
    @dataclass(frozen=True, slots=True)
    class Record:
        values: object

    expected = torch.tensor([100], dtype=torch.uint8).view(torch.float8_e4m3fn)
    actual = torch.tensor([101], dtype=torch.uint8).view(torch.float8_e4m3fn)
    direct_tolerances = _record_tolerances(expected)
    assert direct_tolerances == (0.0, 0.0)
    with pytest.raises(AssertionError):
        assert_close(actual, expected, *direct_tolerances, fp8_accuracy="bitwise")

    reference, candidate = Record({"tensor": expected}), Record({"tensor": actual})
    tolerances = (
        _record_tolerances(None, post_args=(reference,))
        if mutated
        else _record_tolerances(reference)
    )
    assert_close(reference, reference, *tolerances, fp8_accuracy="bitwise")
    with pytest.raises(AssertionError):
        assert_close(candidate, reference, *tolerances, fp8_accuracy="bitwise")
    assert tolerances == direct_tolerances


def test_an_input_does_not_loosen_the_tolerances_of_an_fp8_output():
    """Identical bytes are asked for where every output is fp8: one that the kernel
    returns, and an argument that it writes. An fp32 input is none."""
    x, fp8 = torch.ones(1), torch.ones(1).to(torch.float8_e4m3fn)
    assert _record_tolerances(fp8, post_args=(x, fp8), written=[1]) == (0.0, 0.0)
    assert _record_tolerances(fp8, post_args=(x, fp8), written=[0, 1]) == (0.01, 0.01)


def test_an_input_that_holds_a_nan_does_not_loosen_them_either(monkeypatch):
    """It is compared, since values alone do not tell that it was not written."""
    x = torch.tensor([float("nan"), 1.0])
    out = torch.zeros(2, dtype=torch.float8_e4m3fn)
    provider = object.__new__(LocalBenchmarkProvider)
    provider.args = (x, out)
    provider.settings = helion.Settings(autotune_fp8_accuracy="bitwise")
    provider.log = lambda message: None
    provider._baseline_output, provider._baseline_post_args = None, (x, out)
    for left, tolerances in ((x.clone(), (0.0, 0.0)), (x + 1, (0.01, 0.01))):
        provider.mutated_arg_indices = provider._baseline_mutations([left, out], {1})
        assert provider.mutated_arg_indices == [0, 1]
        assert provider._compute_effective_tolerances() == tolerances


def test_record_tolerances_follow_compared_fields_and_handle_cycles():
    @dataclass
    class Record:
        values: object
        link: object = None

    @dataclass
    class CallableRecord:
        ignored: torch.Tensor

        def __call__(self):
            raise AssertionError("dtype discovery must not call inputs")

    fp8 = torch.ones(1).to(torch.float8_e4m3fn)
    record = Record(fp8)
    record.link = record
    # Non-field metadata and callable fields are not accuracy operands.
    vars(record)["metadata"] = torch.ones(1)
    output = (record, CallableRecord(torch.ones(1)))
    assert _record_tolerances(output) == (0.0, 0.0)
    record.link = Record(torch.ones(1))
    assert _record_tolerances(output) == (0.01, 0.01)


def test_record_tolerances_preserve_registered_pytree_contract():
    @dataclass
    class Record:
        values: torch.Tensor
        ignored: torch.Tensor

    rebuilt = []

    def unflatten(children, context):
        rebuilt.append(True)
        return Record(children[0], context)

    register_pytree_node(
        Record,
        lambda record: ([record.values], record.ignored),
        unflatten,
    )
    record = Record(torch.ones(1).to(torch.float8_e4m3fn), torch.ones(1))
    assert _record_tolerances(record) == (0.0, 0.0)
    assert rebuilt == []


@pytest.mark.parametrize(
    ("mode", "explicit_atol", "expected"),
    [("ulp", None, (0.01, 0.01)), ("bitwise", 0.25, (0.25, 0.01))],
)
def test_record_tolerances_preserve_mode_and_explicit_values(
    mode, explicit_atol, expected
):
    record = _MutableRecord(torch.ones(1).to(torch.float8_e4m3fn))
    settings = helion.Settings(
        autotune_fp8_accuracy=mode, autotune_baseline_atol=explicit_atol
    )
    assert _record_tolerances(record, settings=settings) == expected


def test_record_accuracy_cycles_compare_every_record_pair():
    @dataclass
    class Record:
        link: object
        tensor: torch.Tensor

    first = Record(None, torch.zeros(4))
    second = Record(first, torch.zeros(4))
    first.link = (first, second)
    clone = _clone_args((first,), None)[0]
    assert clone.link[0] is clone and clone.link[1].link is clone
    assert_close(first, clone, atol=0, rtol=0)
    assert relative_l2_disagreement(first, clone, 0.0) is None
    clone.link[1].tensor.add_(1)
    with pytest.raises(AssertionError):
        assert_close(first, clone, atol=0, rtol=0)
    assert relative_l2_disagreement(first, clone, 0.0) is not None

    # Visiting one actual record must not suppress comparison against a
    # different expected record at a later occurrence.
    first.link = first
    equal, different = _clone_args((first,), None)[0], _clone_args((first,), None)[0]
    different.tensor.add_(1)
    with pytest.raises(AssertionError):
        assert_close((first, first), (equal, different), atol=0, rtol=0)
    assert relative_l2_disagreement((first, first), (equal, different), 0.0) is not None


def _storage_id(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage()._cdata


def test_clone_args_preserves_shared_storage_views_and_duplicate_refs() -> None:
    storage = torch.arange(128, dtype=torch.uint8)
    int16_view = storage.view(torch.int16).as_strided((3, 4), (6, 1), 2)
    float32_view = storage[8:72].view(torch.float32)[::2]
    broadcast_view = storage[20:21].expand(3, 4)
    unrelated = torch.ones(4)
    args = ([int16_view, float32_view, int16_view, broadcast_view], unrelated)

    cloned = cast(
        "tuple[list[torch.Tensor], torch.Tensor]",
        _clone_args(args, process_group_name=None, idx_to_clone=(0,)),
    )
    cloned_views, cloned_unrelated = cloned

    assert cloned_views[0] is cloned_views[2]
    assert len({_storage_id(tensor) for tensor in cloned_views}) == 1
    assert _storage_id(cloned_views[0]) != _storage_id(int16_view)
    assert cloned_unrelated is unrelated
    for original, copy_ in zip(
        (int16_view, float32_view, int16_view, broadcast_view),
        cloned_views,
        strict=True,
    ):
        assert copy_.dtype is original.dtype
        assert copy_.shape == original.shape
        assert copy_.stride() == original.stride()
        assert copy_.storage_offset() == original.storage_offset()
        assert copy_.untyped_storage().nbytes() == original.untyped_storage().nbytes()

    original_bytes = storage.clone()
    cloned_views[0].fill_(0)
    assert torch.equal(storage, original_bytes)


@pytest.mark.parametrize("selection", [(0,), (1,), (0, 1)])
def test_private_clones_of_separately_wrapped_storage(selection) -> None:
    x = torch.arange(32, dtype=torch.float32)
    y = torch.from_dlpack(x)
    a, b = _clone_args((x, y), None, idx_to_clone=selection)
    assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
    assert a.data_ptr() == b.data_ptr() != x.data_ptr()
    b[3] = -11
    assert a[3] == -11 and x[3] == 3


@pytest.mark.parametrize("private_bank", [False, True])
def test_clone_transitive_storage_overlaps_and_restore(private_bank: bool) -> None:
    # No storage covers the union. The middle one connects both ends.
    buf = torch.arange(64, dtype=torch.uint8)
    a = torch.from_dlpack(buf[1:19])
    b = torch.from_dlpack(buf[16:48].view(torch.int32))
    c = torch.from_dlpack(buf[40:56])
    other = torch.from_dlpack(buf[56:])
    args = (c, a[1::2], b, other, a, b)
    clones = cast(
        "tuple[torch.Tensor, ...]",
        _clone_tensor_leaves(args)
        if private_bank
        else _clone_args(args, None, idx_to_clone=(0,)),
    )
    assert (clones[3] is other) is not private_bank
    assert clones[2] is clones[5]
    assert clones[4].untyped_storage() is clones[1].untyped_storage()
    for original, copy_ in zip(args, clones, strict=True):
        assert torch.equal(original, copy_)
        assert copy_.stride() == original.stride()
        assert copy_.storage_offset() == original.storage_offset()
        assert copy_.untyped_storage().nbytes() == original.untyped_storage().nbytes()
        assert copy_.data_ptr() % copy_.element_size() == 0
    clones[2].zero_()
    assert not clones[0][:8].any() and not clones[4][-3:].any()
    assert torch.equal(buf, torch.arange(64, dtype=torch.uint8))
    for target, source in kernel_args._clone_restore_pairs(clones, args):
        target.copy_(source)
    for original, copy_ in zip(args, clones, strict=True):
        assert torch.equal(original, copy_)


def test_worker_preserves_overlapping_storage_regions(tmp_path) -> None:
    x = torch.arange(64, dtype=torch.uint8)
    left = torch.from_dlpack(x[1:19])
    mid = torch.from_dlpack(x[16:48].view(torch.int32))
    right = torch.from_dlpack(x[40:56])
    path = tmp_path / "args.pt"
    save_tensor_tree((right, left[1::2], mid, left, mid), path)
    actual = kernel_args.load_trusted_kernel_args(str(path))
    a, view, b, c, repeat = actual
    assert b is repeat and view.untyped_storage() is c.untyped_storage()
    assert view.storage_offset() == 1 and view.stride() == (2,)
    assert b.data_ptr() % 4 == 0
    assert torch.equal(b, mid)
    b.zero_()
    assert not a[:8].any() and not c[-3:].any()
    assert torch.equal(x, torch.arange(64, dtype=x.dtype))


def test_smaller_wrapper_first_during_widening() -> None:
    x = torch.arange(16.0)
    args = (torch.from_dlpack(x[:4]), x, torch.from_dlpack(x[2:]))
    small, full, tail = widened(_clone_args(args, None))
    torch.testing.assert_close(full, x.double())
    small[2] = -4
    assert full[2] == tail[0] == -4


def test_storage_wrappers_beside_a_tensor_subclass() -> None:
    class Derived(torch.Tensor):
        pass

    x = torch.arange(8.0)
    args = (x, torch.from_dlpack(x), x.as_subclass(Derived))
    a, b, c = _clone_args(args, None, idx_to_clone=(1,))
    assert isinstance(c, Derived)
    b[0] = -3
    assert a[0] == c[0] == -3 and x[0] == 0


def test_lazy_zero_does_not_require_an_address() -> None:
    zero = torch._efficientzerotensor((4,))
    x = torch.ones(4)
    a, b = _clone_args((x, zero), None, idx_to_clone=(0,))
    assert a is not x and b is zero


def test_clone_args_creates_candidate_private_alias_groups() -> None:
    storage = torch.arange(64, dtype=torch.float32)
    even = storage[3:35:2]
    overlapping = storage[7:23]
    args = (even, overlapping)

    first = cast(
        "tuple[torch.Tensor, torch.Tensor]",
        _clone_args(args, process_group_name=None, idx_to_clone=(0,)),
    )
    second = cast(
        "tuple[torch.Tensor, torch.Tensor]",
        _clone_args(args, process_group_name=None, idx_to_clone=(0,)),
    )

    assert _storage_id(first[0]) == _storage_id(first[1])
    assert _storage_id(second[0]) == _storage_id(second[1])
    assert _storage_id(first[0]) != _storage_id(second[0])
    assert _storage_id(first[0]) != _storage_id(storage)
    first[1].zero_()
    assert not torch.equal(first[0], second[0])
    assert torch.equal(storage, torch.arange(64, dtype=torch.float32))


@pytest.mark.parametrize(
    "wrapped,selection,symmetric",
    pairwise(
        wrapped=(False, True), selection=(None, (1,), ()), symmetric=(False, True)
    ),
)
def test_clone_args_retains_registered_temporary_views(
    wrapped, selection, symmetric, monkeypatch
):
    """(Symmetric memory has a copy of its own kind, also through such a view.)"""

    @dataclass
    class ViewBox:
        tensor: torch.Tensor
        metadata: object

    @dataclass
    class Holder:
        value: object

    class Pair(NamedTuple):
        value: object

    references = []

    def flatten(value):
        assert all(reference() is not None for reference in references)
        tensor = value.tensor.view_as(value.tensor)
        references.append(weakref.ref(tensor))
        return [tensor], value.metadata

    register_pytree_node(
        ViewBox,
        flatten,
        lambda children, metadata: ViewBox(children[0], metadata),
    )
    original = torch.arange(8, dtype=torch.float32)
    unrelated = torch.ones(3)
    metadata = object()
    box = ViewBox(original[1::2], metadata)
    copies = []
    if symmetric:
        box = ViewBox(torch.arange(4, dtype=torch.float32), metadata)
        there = box.tensor.untyped_storage()._cdata
        is_symmetric = lambda t, name: t.untyped_storage()._cdata == there  # noqa: E731
        monkeypatch.setattr(kernel_args, "is_symm_mem_tensor", is_symmetric)
        monkeypatch.setattr(kernel_args, "get_signal_pad_ptrs_dev", lambda t, name: -1)

        def clone(tensor, name, *, before_rendezvous=None):
            copies.append(tensor.clone())
            return copies[-1]

        monkeypatch.setattr(kernel_args, "_clone_symm_mem_tensor", clone)
    if wrapped:
        pair = Pair(box)
        values = {"record": Holder(box), "pairs": OrderedDict(a=pair, b=pair)}
    else:
        values = box
    cloned = _clone_args((17, values, original, unrelated), None, selection)
    if wrapped:
        result = cloned[1]["record"].value
        pairs = cloned[1]["pairs"]
        assert type(pairs) is OrderedDict and list(pairs) == ["a", "b"]
        assert type(pairs["a"]) is Pair and pairs["a"] is pairs["b"]
        assert result is pairs["a"].value
    else:
        result = cloned[1]
    assert result.metadata is metadata
    if symmetric:
        assert len(references) == 1 and len(copies) == (selection != ())
        assert not copies or result.tensor is copies[0]
        return
    assert result.tensor.stride() == box.tensor.stride()
    assert result.tensor.storage_offset() == box.tensor.storage_offset()
    assert _storage_id(result.tensor) == _storage_id(cloned[2])
    assert (_storage_id(result.tensor) != _storage_id(original)) is (selection != ())
    assert (cloned[3] is unrelated) is (selection is not None)
    if selection != ():
        result.tensor.add_(10)
        assert torch.equal(cloned[2][1::2], original[1::2] + 10)
        assert torch.equal(original, torch.arange(8, dtype=torch.float32))
    assert len(references) == 1


def _callback_alias_reference(x, callback):
    x.add_(3)
    return callback().clone()


@helion.kernel(autotune_baseline_fn=_callback_alias_reference, autotune_effort="none")
def _callback_alias_kernel(x, callback):
    value = callback()
    for tile in hl.tile(x.numel()):
        x[tile] = x[tile] + 3
    return value


@pytest.mark.parametrize("capture", ["closure", "default", "keyword_default"])
def test_mutated_argument_keeps_callback_alias_in_baseline_and_banks(
    monkeypatch, capture
):
    x = torch.arange(8, dtype=torch.float32)
    captured = x[1::2]
    if capture == "closure":

        def callback():
            return captured
    elif capture == "default":

        def callback(value=captured):
            return value
    else:

        def callback(*, value=captured):
            return value

    args = (x, callback)
    with cpu_render_target():
        bound = cpu_bind(_callback_alias_kernel, args)
    provider = object.__new__(LocalBenchmarkProvider)
    provider.kernel = bound
    provider.settings = bound.settings
    provider.args = args
    monkeypatch.setattr(benchmark_provider, "synchronize_device", lambda: None)
    output, mutated, post_args = provider._compute_baseline()
    torch.testing.assert_close(output, captured + 3)
    assert mutated == [0, 1]
    assert _storage_id(post_args[0]) == _storage_id(post_args[1]())
    torch.testing.assert_close(post_args[1](), captured + 3)

    unrelated = torch.ones(3)

    def unchanged():
        return unrelated

    args_for_benchmark = _clone_args(
        (x, callback, callback, unchanged), None, idx_to_clone=mutated
    )
    assert args_for_benchmark[1] is args_for_benchmark[2]
    assert args_for_benchmark[1] is not callback
    assert args_for_benchmark[3] is unchanged
    banks = clone_input_banks(args_for_benchmark, 3)
    assert len({_storage_id(bank[0]) for bank in banks} | {_storage_id(x)}) == 4
    for direct, first, second, other in banks:
        assert first is second
        torch.testing.assert_close(other(), unrelated)
        view = first()
        assert _storage_id(direct) == _storage_id(view)
        assert view.stride() == captured.stride()
        assert view.storage_offset() == captured.storage_offset()
        torch.testing.assert_close(
            _callback_alias_reference(direct, first), captured + 3
        )
    torch.testing.assert_close(x, torch.arange(8, dtype=torch.float32))


@pytest.mark.parametrize("exhaust", [True, False])
def test_input_tree_iterator_releases_its_snapshot(exhaust):
    collecting = gc.isenabled()
    gc.disable()
    try:
        source = torch.arange(4)
        ref = weakref.ref(source)
        iterator = _input_tree_leaves((source, 1))
        assert next(iterator) is source
        if exhaust:
            assert list(iterator) == [1]
        del source, iterator
        assert ref() is None
    finally:
        if collecting:
            gc.enable()


@pytest.mark.parametrize(
    "clone", [_clone_tensor_leaves, lambda args: _clone_args(args, None)]
)
def test_clone_args_holds_neither_its_source_nor_its_clones(clone):
    # With automatic collection off, the clones die with the caller's last
    # reference to them, and the source with its own: the helpers that walk
    # the arguments leave no cycle behind that holds either.
    collecting = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        source = torch.arange(4)
        base = torch.arange(8)
        cloned = clone((source, base[:4], base[4:]))
        references = [weakref.ref(source), *(weakref.ref(leaf) for leaf in cloned)]
        del cloned
        assert [ref() is not None for ref in references] == [True, False, False, False]
        del source
        assert references[0]() is None
    finally:
        if collecting:
            gc.enable()


def test_selected_callback_preserves_record_cycle_and_ordinary_leaf_positions():
    @dataclass
    class Record:
        tensor: torch.Tensor
        callback: object = None

    x = torch.arange(4)
    record = Record(x)
    empty = object()

    def callback(read_empty=False):
        if read_empty:
            return empty  # noqa: F821 - deliberately empty closure cell
        return record

    record.callback = callback
    del empty
    unrelated = torch.ones(2)
    # A function remains one ordinary pytree slot, even when its operands
    # contain a cycle and an empty closure cell.
    direct, fn, tail = _clone_args((x, callback, unrelated), None, idx_to_clone=(1,))
    assert direct is not x
    assert fn is not callback and fn().callback is fn
    assert fn().tensor is direct
    assert tail is unrelated
    with pytest.raises(NameError, match="empty"):
        fn(True)
    direct.add_(5)
    torch.testing.assert_close(x, torch.arange(4))
