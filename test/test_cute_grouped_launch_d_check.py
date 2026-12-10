"""The launch check of the destination of a device-built D TensorMap.

A grouped tcgen05 worklist with a dynamic D TensorMap builds each group's
descriptor on the device, from the destination's pointer and the strides of
the layout that the launch passes. A TensorMap addresses a base on a 16-byte
boundary, outer strides that are multiples of 16 bytes and an innermost
dimension that is contiguous. The bind judges the destination it traced by
what it knows of it, and a bind that is not held keeps the worklist configs
that it had. And the compiled kernel can be launched with another
destination. So the launcher holds every launch, the kernel's own
destination included, to the three requirements where it validates A and
the weights, and to the rows, the columns and the row offsets that the
kernel's schedule reaches. It raises ``BackendUnsupported`` before the
grouped kernel launches and before any write to the destination.
"""

from __future__ import annotations

import functools
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch
import weakref

import pytest
import torch

from test import test_cute_rank3_rhs_b_tma as static_layout

import helion
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler.ast_extension import unparse
from helion._compiler.cute import host_metadata
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import tcgen05_target
from helion._testing.cute_codegen import with_index_type
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_grouped_gemm import _observed_logical_k
from helion._testing.cute_grouped_gemm import fresh_grouped_offsets_k64
from helion._testing.cute_grouped_gemm import grouped_ab_k_args
from helion._testing.cute_grouped_gemm import grouped_ab_k_config
from helion._testing.cute_grouped_gemm import grouped_d_shift_args
from helion._testing.cute_grouped_gemm import grouped_d_shift_config
from helion._testing.cute_launcher import mock_cute_launcher_runtime
from helion.exc import BackendUnsupported
import helion.language as hl
from helion.runtime.cute import launcher

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

GROUPS, ROWS, COLUMNS, REDUCTION = 4, 256, 512, 256


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _into(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The masked device-offset worklist into the caller's output."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        length = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < length
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


# The plain M,N worklist of the same kernel: the other orientation in which
# the device builds the destination's descriptor.
_M_N: dict[str, object] = {
    "block_sizes": [256, 128, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_grouped_mode": "worklist_nm",
    "tcgen05_grouped_worklist_orientation": "mn",
    "tcgen05_grouped_worklist_mma_n": 256,
    "tcgen05_grouped_worklist_source_m_tile": 128,
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 1,
    "tcgen05_ab_stages": 4,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_num_epi_warps": 4,
}


# The N,M worklist of the same kernel, pinned: what a bind promotes to its
# default may change, the launcher's check of this plan may not.
_N_M: dict[str, object] = {
    key: value
    for key, value in _M_N.items()
    if key
    not in (
        "tcgen05_grouped_worklist_orientation",
        "tcgen05_grouped_worklist_mma_n",
        "tcgen05_grouped_worklist_source_m_tile",
    )
}


class _HostStorage(torch.Tensor):
    """A host tensor that the launch validation takes for a device tensor:
    its pointer, strides and element size are real."""

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", 0)


class _Spread(_HostStorage):
    """A destination that reports rows 2**25 elements apart (16 GiB of BF16
    for 256 rows, which no test allocates)."""

    row_stride = 1 << 25

    def stride(self, dim: int | None = None):  # type: ignore[override]
        strides = (self.row_stride, 1)
        return strides if dim is None else strides[dim]


class _SpreadLess(_Spread):
    """Rows 5,500,000 elements apart: the offset of row 390 fits 32 bits,
    that of row 391 does not."""

    row_stride = 5_500_000


def _aligned(count: int, *, off: int = 0) -> torch.Tensor:
    """``count`` BF16 elements that start ``off`` elements past a 16-byte
    boundary."""
    raw = torch.empty(count + 16, dtype=torch.bfloat16)
    start = (-raw.data_ptr() % 16) // 2 + off
    tensor = raw[start : start + count]
    assert tensor.data_ptr() % 16 == 2 * off
    return tensor


def _destination(
    strides: tuple[int, int],
    *,
    off: int = 0,
    shape: tuple[int, int] = (ROWS, COLUMNS),
) -> torch.Tensor:
    """A BF16 destination of ``shape`` laid out with ``strides``."""
    extent = (shape[0] - 1) * strides[0] + (shape[1] - 1) * strides[1] + 1
    return _aligned(extent, off=off).as_strided(shape, strides)


def _operands() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        _aligned(ROWS * REDUCTION).view(ROWS, REDUCTION),
        _aligned(GROUPS * COLUMNS * REDUCTION).view(GROUPS, COLUMNS, REDUCTION),
        torch.tensor([0, 64, 64, 200, ROWS]),
    )


def _indexed(index_dtype: torch.dtype) -> helion.Kernel:
    """The test's kernel with its index type named: without the setting a
    bind chooses 32 bits for these tensors, unless ``HELION_INDEX_DTYPE``
    says otherwise."""
    return helion.kernel(
        _into.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=index_dtype,
    )


@functools.cache
def _worklist() -> tuple[BoundKernel, helion.Config, str]:
    """The kernel with 32-bit indices bound on a compact destination on CPU,
    its default config (the promoted N,M worklist) and the code of that
    config, which the bound kernel compiles here: one bind and one render
    for the module. Further renders of the bound kernel go inside the CPU
    target."""
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        bound = cpu_bind(
            _indexed(torch.int32), (*_operands(), _destination((COLUMNS, 1)))
        )
        config = bound.config_spec.default_config()
        assert config["tcgen05_grouped_mode"] == "worklist_nm"
        bound.compile_config(config)
        path = bound.get_cached_path(config)
        assert path is not None
        return bound, config, Path(path).read_text()


@functools.cache
def _plans(orientation: str) -> list[dict[str, object]]:
    """The wrapper plans of the kernel's promoted N,M worklist ("nm") or of
    its plain M,N worklist ("mn"), rendered once on CPU."""
    bound, _, code = _worklist()
    if orientation == "mn":
        with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
            spec = bound.config_spec
            code = bound.to_code(
                spec.normalized_config(helion.Config.from_dict(dict(_M_N)))
            )
    plans = wrapper_plans(code)
    (grouped,) = (
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    # The device builds D's descriptor: no direct pointers, no fixed map.
    assert grouped["device_split_sizes"] and grouped["dynamic_d_tensormap"]
    assert not grouped.get("direct_pointer_metadata")
    assert grouped.get("orientation", "mn") == orientation
    return plans


def _launch_on_cpu(monkeypatch: pytest.MonkeyPatch, parameters: int) -> None:
    """Let the launcher build the arguments of a launch on CPU: host
    pointers for device ones, and a host TensorMap workspace."""
    mock_cute_launcher_runtime(
        monkeypatch,
        lambda dtype, address, space, *, assumed_align: address,
        constexpr=(False,) * parameters,
    )
    workspace = torch.empty((1, 3, 128), dtype=torch.uint8).as_subclass(_HostStorage)
    monkeypatch.setattr(
        launcher,
        "_tcgen05_grouped_dynamic_tensormap_workspace",
        lambda *args, **kwargs: workspace,
    )


@pytest.fixture
def build(monkeypatch: pytest.MonkeyPatch) -> Callable[..., object]:
    """Build the launch arguments of ``_plans(orientation)`` for the
    operands and a destination, on CPU."""
    _launch_on_cpu(monkeypatch, 4)
    a, weights, offsets = _operands()

    def build(orientation: str, out: torch.Tensor, **other: torch.Tensor) -> object:
        kernel = SimpleNamespace(_helion_cute_wrapper_plans=_plans(orientation))
        operands = {"offsets": offsets, "a": a, "weights": weights, **other}
        # The launch passes (offsets, A, weights, D), as the plans index them.
        args = tuple(t.as_subclass(_HostStorage) for t in (*operands.values(), out))
        return launcher._build_cute_schema_and_args(kernel, args, (2, 1, 8))

    return build


@pytest.mark.parametrize("orientation", ["nm", "mn"])
def test_destinations_a_tensormap_addresses_are_launched(
    build: Callable[..., object], orientation: str
) -> None:
    """A compact destination, and one whose rows are padded by a multiple of
    16 bytes: contiguous columns on an aligned base and row stride."""
    build(orientation, _destination((COLUMNS, 1)))
    build(orientation, _destination((COLUMNS + 8, 1)))


# (the destination's strides, its offset from a 16-byte boundary in elements,
# its shape, the refusal)
_EXTENT = "at least the rows and columns"
REFUSED = {
    "columns eight elements apart": (
        (8 * COLUMNS, 8),
        0,
        (ROWS, COLUMNS),
        "requires N-contiguous D",
    ),
    "stored along M": ((1, ROWS), 0, (ROWS, COLUMNS), "requires N-contiguous D"),
    "a row stride off 16 bytes": (
        (COLUMNS + 1, 1),
        0,
        (ROWS, COLUMNS),
        "16-byte-aligned D base and row stride",
    ),
    "a base off a boundary": (
        (COLUMNS, 1),
        1,
        (ROWS, COLUMNS),
        "16-byte-aligned D base and row stride",
    ),
    # (the device sizes each group's map by the schedule: its later groups
    # would store past the view)
    "half the kernel's rows": ((COLUMNS, 1), 0, (ROWS // 2, COLUMNS), _EXTENT),
    "fewer columns than the kernel's": (
        (COLUMNS, 1),
        0,
        (ROWS, COLUMNS - 64),
        _EXTENT,
    ),
}


# Twelve cases. Each entry of REFUSED is one requirement of the check (the
# contiguous axis twice: columns apart, and a destination stored along M),
# and the two orientations are the two plans in which the device builds the
# destination's map: the N,M plan stages the destination as (N, M), the M,N
# plan as (M, N), and both must be held to the destination's own layout.
@pytest.mark.parametrize("orientation", ["nm", "mn"])
@pytest.mark.parametrize("name", REFUSED)
def test_destination_the_kernel_does_not_address_is_refused_at_the_launch(
    build: Callable[..., object], name: str, orientation: str
) -> None:
    strides, off, shape, refusal = REFUSED[name]
    out = _destination(strides, off=off, shape=shape)
    with pytest.raises(BackendUnsupported, match=refusal):
        build(orientation, out)


def test_larger_destination_is_launched(build: Callable[..., object]) -> None:
    """More rows and columns than the kernel's are no problem of the map:
    the kernel stores its own rows and columns of them."""
    build("nm", _destination((COLUMNS + 64, 1), shape=(ROWS + 8, COLUMNS + 64)))


def _operand(*shape: int) -> torch.Tensor:
    """A compact BF16 operand of ``shape`` on a 16-byte boundary."""
    count = 1
    for size in shape:
        count *= size
    return _aligned(count).view(shape)


# What a launch passes in place of A (``a``) or of the weights, by the size
# that is not the kernel's: its rows, its K, its groups and its columns.
# Each is compact on an aligned base, so that only the size is wrong.
_OTHER_OPERANDS = {
    "half the kernel's rows of A": ("a", (ROWS // 2, REDUCTION)),
    "half the kernel's K of A": ("a", (ROWS, REDUCTION // 2)),
    "half the kernel's groups": ("weights", (GROUPS // 2, COLUMNS, REDUCTION)),
    "fewer columns than the kernel's": ("weights", (GROUPS, COLUMNS - 64, REDUCTION)),
    "half the kernel's K of the weights": (
        "weights",
        (GROUPS, COLUMNS, REDUCTION // 2),
    ),
    "more rows of A than the kernel's": ("a", (ROWS + 8, REDUCTION)),
    "one group more than the kernel's": ("weights", (GROUPS + 1, COLUMNS, REDUCTION)),
}


@pytest.mark.parametrize("orientation", ["nm", "mn"])
def test_operands_of_other_shapes_are_refused_at_the_launch(
    build: Callable[..., object], orientation: str
) -> None:
    """A device worklist reads the rows, groups, columns and K that it was
    compiled for, through maps that the device builds from the pointers and
    strides of the launch: the first half of the kernel's rows of A under
    offsets that reach every row, or weights of half its groups, would be
    read past their end. The plan of a device worklist fixes the four sizes,
    and the launch is held to them where A and the weights are validated,
    before anything is launched: fewer are refused, and so are more, which
    are the shapes of another bind. The offsets are on the device, where
    the host does not read them: fewer rows of A under offsets that end
    inside them, more rows of A and more groups of weights computed the
    right rows, and are refused with the launches that did not, which the
    host cannot tell from them (an ordinary call binds anew for them)."""
    out = _destination((COLUMNS, 1))
    build(orientation, out)
    a, _, _ = _operands()
    with pytest.raises(BackendUnsupported, match="shapes it was compiled for"):
        build(orientation, out, a=a[: ROWS // 2])
    for operand, shape in _OTHER_OPERANDS.values():
        with pytest.raises(BackendUnsupported, match="shapes it was compiled for"):
            build(orientation, out, **{operand: _operand(*shape)})


# The kernel names its index type, the type of the tables that the tests hand
# it: a table of another integer type than the row indices is no tcgen05
# worklist, and ``HELION_INDEX_DTYPE`` would otherwise decide which kernel
# these tests bind.
@helion.kernel(backend="cute", static_shapes=False, index_dtype=torch.int32)
def _tiles(a: torch.Tensor, weights: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """A worklist the caller builds: a row of ``table`` names a group, the
    first of its rows in ``a`` and how many they are, one tile of at most 128
    rows (and a zero). The host reads the table at the launch."""
    rows, reduction = a.shape
    _, columns, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty(rows, columns, dtype=a.dtype, device=a.device)
    for work_tile, row_tile, column_tile in hl.tile(
        [table.size(0), 256, columns], block_size=[1, block_m, block_n]
    ):
        work = work_tile.begin
        group = table[work, 0]
        start = table[work, 1]
        extent = table[work, 2]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


# The caller's worklist on one CTA under the grouped mode ``dynamic``: the
# kernel rewrites a map of A's rows and one of the weights per tile.
_TILES: dict[str, object] = {
    "block_sizes": [128, 128, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_grouped_mode": "dynamic",
    "tcgen05_cluster_m": 1,
    "tcgen05_ab_stages": 2,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_num_epi_warps": 4,
}
# Four tiles of 32 rows, one a group.
_TILE_TABLE = [[group, 32 * group, 32, 0] for group in range(GROUPS)]
_PAD = 8


def _rows_apart(*shape: int) -> torch.Tensor:
    """A BF16 operand of ``shape`` on a 16-byte boundary whose rows (runs of
    its last dimension) lie ``_PAD`` elements apart: not compact."""
    *outer, row = shape
    strides = [1]
    count = row + _PAD
    for size in reversed(outer):
        strides.insert(0, count)
        count *= size
    return _aligned(count).as_strided(shape, tuple(strides))


# The binds of ``_tiles`` whose maps the kernel rewrites, by the grouped
# mode, the layout of A and the rank of the maps: rank 2 where the bind
# proves A and the weights compact under ``dynamic``, rank 3 where A's rows
# lie apart and under ``direct``, which reads pointers and strides a group.
_TILES_BINDS = {
    "compact operands": ("dynamic", _operand, 2),
    "rows of A apart": ("dynamic", _rows_apart, 3),
    "the grouped mode direct": ("direct", _operand, 3),
}
_OTHER_N_OR_K = "of the N and K the kernel was compiled for"


def _tiles_plan(code: str, rank: int) -> dict[str, object]:
    """The launch plan of ``_tiles`` under ``_TILES``: the host builds the
    schedule, and the kernel rewrites maps of ``rank``."""
    (plan,) = (
        plan
        for plan in wrapper_plans(code)
        if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert plan["worklist_metadata"] and not plan.get("device_split_sizes")
    assert plan["dynamic_ab_tensormaps"]
    assert launcher._tcgen05_grouped_dynamic_ab_tensormap_rank(plan) == rank
    assert (plan["n_size"], plan["k_total_size"]) == (128, REDUCTION)
    return plan


@pytest.mark.parametrize("bind", _TILES_BINDS)
def test_a_callers_worklist_is_held_to_the_n_and_k_it_was_compiled_for(
    bind: str,
) -> None:
    """A caller's worklist names rows and groups, and its schedule gives
    every group the N and K the kernel was compiled for: a kernel that
    rewrites its maps reads K elements of every row of A, and N rows of K
    elements of each group's weights, at the strides of the launch,
    whatever the rank of its maps. Of these sizes the launch compared only,
    under the grouped mode ``direct``, each group's N and K with the
    weights' (the worklist is held, row by row, to A's rows and the
    weights' groups): rows of half the K were read to twice their length,
    and under ``dynamic`` weights of fewer rows a group into the next
    group, the last of either past its operand. They are refused where A
    and the weights are validated, and so are larger ones: the kernel reads
    the compiled N and K of them, which is not the product of the operands
    that were passed. (A static layout sizes each group and is held to what
    its schedule reaches,
    ``test_a_static_layout_is_held_to_what_its_schedule_reaches``. A call
    of the kernel, or of a binding its cache holds, binds anew for such
    operands; a compiled function and a binding made outside the cache
    launch what they are handed.)"""
    mode, make_a, rank = _TILES_BINDS[bind]
    table = torch.tensor(_TILE_TABLE, dtype=torch.int32)
    config = helion.Config.from_dict({**_TILES, "tcgen05_grouped_mode": mode})
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        bound = cpu_bind(
            _tiles, (make_a(ROWS, REDUCTION), _operand(GROUPS, 128, REDUCTION), table)
        )
        plan = _tiles_plan(bound.to_code(config), rank)
    assert bool(plan.get("direct_pointer_metadata")) == (mode == "direct")

    def check(a: tuple[int, int], weights: tuple[int, int, int]) -> None:
        args: list[object] = [None] * 3
        args[plan["lhs_idx"]] = make_a(*a).as_subclass(_HostStorage)
        args[plan["rhs_idx"]] = _operand(*weights).as_subclass(_HostStorage)
        launcher._validate_tcgen05_grouped_dynamic_ab_tensormaps(plan, tuple(args))

    compiled = (GROUPS, 128, REDUCTION)
    check((ROWS, REDUCTION), compiled)
    # Other rows of A and other groups of the compiled sizes pass here: the
    # layout is held to them where the schedule is built.
    check((ROWS // 2, REDUCTION), compiled)
    check((ROWS, REDUCTION), (GROUPS + 1, 128, REDUCTION))
    for reduction in (REDUCTION // 2, 2 * REDUCTION):
        with pytest.raises(BackendUnsupported, match=_OTHER_N_OR_K):
            check((ROWS, reduction), compiled)
        with pytest.raises(BackendUnsupported, match=_OTHER_N_OR_K):
            check((ROWS, REDUCTION), (GROUPS, 128, reduction))
    for columns in (64, 192):
        with pytest.raises(BackendUnsupported, match=_OTHER_N_OR_K):
            check((ROWS, REDUCTION), (GROUPS, columns, REDUCTION))


class _TorchOnHost:
    """``torch`` for the launcher's module where there is no device: the
    launcher makes the tensors of a schedule that the host builds on the
    layout's device, and here they are made on the host and report that
    device. ``made`` counts them: a launch that finds its schedule cached
    makes none."""

    def __init__(self) -> None:
        self.made = 0

    def __getattr__(self, name: str) -> object:
        return getattr(torch, name)

    def tensor(
        self, data: object, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        self.made += 1
        return torch.tensor(data, dtype=dtype).as_subclass(_HostStorage)


_REACH = "schedule of this launch reaches"
_OWN_N, _OWN_K = (64, 128, 64, 80), (32, 1536, 16, 16)
_K_64 = (64, 64, 64, 64)
# Launches of the static layout's kernel, which is compiled for an A of
# (512, 1536) and weights of (4, 128, 1536) under a layout whose four groups
# end at row 400: A's shape, the weights' shape and the sizes a group
# (``n_sizes``, ``k_sizes``; the kernel's own give a widest group of 128
# columns and a largest of K 1536). Where the schedule of the launch leaves
# the operands, the refusal where the kernel builds each group's maps at
# the schedule's rows (the grouped mode ``dynamic``) and the refusal where
# it takes them from tables that the host writes (``direct``).
_STATIC_LAYOUT_LAUNCHES = {
    "the kernel's operands": ((512, 1536), (4, 128, 1536), _OWN_N, _OWN_K, None),
    "eight more rows of A": ((520, 1536), (4, 128, 1536), _OWN_N, _OWN_K, None),
    "K 2048 of both": ((512, 2048), (4, 128, 2048), _OWN_N, _OWN_K, None),
    "192 columns": ((512, 1536), (4, 192, 1536), _OWN_N, _OWN_K, None),
    "K 768 of both, groups of K 64": ((512, 768), (4, 128, 768), _OWN_N, _K_64, None),
    "K 768 of both, groups of K 32, 768, 16 and 16": (
        (512, 768),
        (4, 128, 768),
        _OWN_N,
        (32, 768, 16, 16),
        None,
    ),
    "K 768 of A, groups of K 64": ((512, 768), (4, 128, 1536), _OWN_N, _K_64, None),
    "K 768 of the weights, groups of K 64": (
        (512, 1536),
        (4, 128, 768),
        _OWN_N,
        _K_64,
        None,
    ),
    "96 columns, groups of 64, 64, 64 and 80": (
        (512, 1536),
        (4, 96, 1536),
        (64, 64, 64, 80),
        _OWN_K,
        None,
    ),
    "the first 256 rows of A": (
        (256, 1536),
        (4, 128, 1536),
        _OWN_N,
        _OWN_K,
        (_REACH, "A segment exceeds"),
    ),
    "eight rows short of the last group": (
        (392, 1536),
        (4, 128, 1536),
        _OWN_N,
        _OWN_K,
        (_REACH, "A segment exceeds"),
    ),
    "the first two groups of the weights": (
        (512, 1536),
        (2, 128, 1536),
        _OWN_N,
        _OWN_K,
        (_REACH, "B group is out of range"),
    ),
    "K 768 of both under a group of K 1536": (
        (512, 768),
        (4, 128, 768),
        _OWN_N,
        _OWN_K,
        (_REACH, "A segment exceeds"),
    ),
    "K 768 of A under a group of K 1536": (
        (512, 768),
        (4, 128, 1536),
        _OWN_N,
        _OWN_K,
        (_REACH, "A segment exceeds"),
    ),
    "K 768 of the weights under a group of K 1536": (
        (512, 1536),
        (4, 128, 768),
        _OWN_N,
        _OWN_K,
        (_REACH, "B segment exceeds"),
    ),
    "96 columns under a group of 128": (
        (512, 1536),
        (4, 96, 1536),
        _OWN_N,
        _OWN_K,
        (_REACH, "B segment exceeds"),
    ),
}


@pytest.mark.parametrize("direct", [False, True], ids=["dynamic", "direct"])
def test_a_static_layout_is_held_to_what_its_schedule_reaches(
    monkeypatch: pytest.MonkeyPatch, direct: bool
) -> None:
    """A static layout names the group of every row, and the host builds
    the schedule from the layout and the sizes a group (``n_sizes``,
    ``k_sizes``) of the launch. Where the kernel builds each group's maps
    itself, it starts them at the group's first row of A and at the group's
    weights, with the group's own extents: launched with the first 256 rows
    of A under a layout that reaches row 400, with two of the four groups
    of weights, or with rows of half the largest group's K, it read behind
    the view, and nothing compared the launch's A and weights with the
    schedule. Every launch is asked, the schedule being cached by the
    layout and size tensors alone: the launches of one schedule pass the
    same three tensors here, so that each schedule is built once and the
    later launches, the refused ones among them, find it cached. Where the
    host writes each group's pointers into tables it holds each segment to
    the launch's operands there, A's K among them. Operands of other sizes
    than the kernel was compiled for are launched where every group fits
    them, larger ones and, under sizes a group that fit them, smaller ones:
    the kernel reads a group's own N and K."""
    monkeypatch.setattr(static_layout, "DEVICE", torch.device("cpu"))
    bound_on = static_layout._make_documented_mixed_k_args(dtype=torch.bfloat16)
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        bound = cpu_bind(
            static_layout._rank3_rhs_grouped_nt_with_mn_tails_and_k_sizes, bound_on
        )
        plans = wrapper_plans(
            bound.to_code(static_layout._dynamic_bk64_config(direct=direct))
        )
    (plan,) = (
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert plan["dynamic_ab_tensormaps"] and not plan.get("worklist_metadata")
    assert not plan.get("device_split_sizes") and "m_size" not in plan
    assert bool(plan.get("direct_pointer_metadata")) == direct
    assert (plan["n_size"], plan["k_total_size"]) == (128, 1536)
    (d_plan,) = (plan for plan in plans if plan["kind"] == "tcgen05_d_tma")

    _launch_on_cpu(monkeypatch, 6)
    monkeypatch.setattr(
        launcher, "_cuda_stream_capture_context", lambda device: (None, None)
    )
    host = _TorchOnHost()
    monkeypatch.setattr(launcher, "torch", host)
    layout = bound_on[2]
    assert tuple(map(tuple, (bound_on[3].tolist(), bound_on[4].tolist()))) == (
        _OWN_N,
        _OWN_K,
    )
    out = _operand(512, 128)
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=plans)
    # The three tensors of each schedule, by its sizes a group.
    schedules: dict[tuple[tuple[int, ...], ...], tuple[torch.Tensor, ...]] = {}

    def build(name: str) -> object:
        a, weights, n_values, k_values, _ = _STATIC_LAYOUT_LAUNCHES[name]
        if (n_values, k_values) not in schedules:
            sizes = (torch.tensor(v, dtype=torch.int32) for v in (n_values, k_values))
            schedules[n_values, k_values] = tuple(
                t.as_subclass(_HostStorage) for t in (layout, *sizes)
            )
        kept = schedules[n_values, k_values]
        args: list[torch.Tensor] = [kept[0]] * 6
        args[plan["n_sizes_idx"]], args[plan["k_sizes_idx"]] = kept[1:]
        args[plan["lhs_idx"]] = _operand(*a).as_subclass(_HostStorage)
        args[plan["rhs_idx"]] = _operand(*weights).as_subclass(_HostStorage)
        args[d_plan["d_idx"]] = out.as_subclass(_HostStorage)
        return launcher._build_cute_schema_and_args(kernel, tuple(args), (2, 1, 8))

    build("the kernel's operands")
    built_once = host.made
    assert built_once
    for name, (*_, refusals) in _STATIC_LAYOUT_LAUNCHES.items():
        if refusals is None:
            build(name)
            continue
        with pytest.raises(BackendUnsupported, match=refusals[direct]):
            build(name)
    build("the kernel's operands")
    assert len(schedules) == 4
    if not direct:
        # (tables of pointers are cached with the operands they point into)
        assert host.made == built_once * len(schedules)

    # Where A and the weights are validated, an axis is compared with the
    # compiled size only where the schedule takes no sizes a group for it:
    # this plan has both, and the same plan without ``n_sizes`` is held to
    # its N, in both directions, and to no K.
    def validate(plan: dict[str, object], *weights: int) -> None:
        args: list[object] = [None] * 6
        args[plan["lhs_idx"]] = _operand(512, 768).as_subclass(_HostStorage)
        args[plan["rhs_idx"]] = _operand(*weights).as_subclass(_HostStorage)
        launcher._validate_tcgen05_grouped_dynamic_ab_tensormaps(plan, tuple(args))

    validate(plan, 4, 96, 768)
    compiled_n = {key: value for key, value in plan.items() if key != "n_sizes_idx"}
    validate(compiled_n, 4, 128, 768)
    for columns in (96, 192):
        with pytest.raises(BackendUnsupported, match=_OTHER_N_OR_K):
            validate(compiled_n, 4, columns, 768)


def test_host_built_schedule_holds_the_destination_to_its_reach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A schedule that the host builds (a static layout, a host worklist)
    sizes each group's map by the group as well. The launcher keeps the rows
    and columns that the schedule reaches beside its metadata, which is
    cached by the layout tensors alone, and holds the destination of every
    launch to them: fewer rows or columns are refused, and a view narrower
    than the plan's ``n_size`` that every group fits is launched. The index
    type is asked for the first row of the schedule's last group, the row
    that the device multiplies by the row stride: not for the last row that
    the group reaches, and not for the destination's."""
    _launch_on_cpu(monkeypatch, 2)
    layout = torch.zeros(4, dtype=torch.int32)
    plan = {
        "kind": "tcgen05_grouped_static_persistent",
        "dynamic_d_tensormap": True,
        "d_tensormaps_arg": "d_tensormaps",
        "n_size": COLUMNS,
        "problem_sizes_arg": "problem_sizes",
        "starts_arg": "starts",
        "total_clusters_arg": "total_clusters",
    }
    d_plan = {"kind": "tcgen05_d_tma", "d_idx": 1}
    monkeypatch.setattr(
        launcher, "_tcgen05_grouped_static_layout_arg", lambda *args: layout
    )

    def build(
        reach: tuple[int, int], out: torch.Tensor, start: int = 0, **record: int
    ) -> object:
        result = launcher._Tcgen05GroupedStaticMetadataResult(
            problem_sizes=layout,
            starts=layout,
            total_clusters=2,
            destination_rows=reach[0],
            destination_columns=reach[1],
            destination_last_start=start,
        )
        entry = launcher._Tcgen05GroupedStaticMetadataCacheEntry(
            layout_ref=weakref.ref(layout),
            n_sizes_ref=None,
            k_sizes_ref=None,
            has_m_tail=False,
            has_n_tail=False,
            result=result,
        )
        monkeypatch.setattr(
            launcher, "_build_tcgen05_grouped_static_metadata", lambda *args: entry
        )
        kernel = SimpleNamespace(_helion_cute_wrapper_plans=[plan, d_plan], **record)
        return launcher._build_cute_schema_and_args(kernel, (layout, out), (2, 1, 8))

    def compact(shape: tuple[int, int] = (ROWS, COLUMNS)) -> torch.Tensor:
        return _destination((COLUMNS, 1), shape=shape).as_subclass(_HostStorage)

    # The schedule's last group ends at row 200, its widest group has 384 of
    # the plan's 512 columns.
    reach = (200, COLUMNS - 128)
    build(reach, compact())
    build(reach, compact(reach))
    for shape in ((reach[0] - 8, COLUMNS), (ROWS, reach[1] - 64)):
        with pytest.raises(BackendUnsupported, match="schedule of this launch"):
            build(reach, compact(shape))
    # Rows 2**25 elements apart: the offset of a group that starts at row
    # 128 passes 32 bits, that of one at row 63 does not.
    spread = _destination((COLUMNS, 1)).as_subclass(_Spread)
    with pytest.raises(BackendUnsupported, match="kernel's index type"):
        build(reach, spread, 128, _helion_cute_index_bits=32)
    build(reach, spread, 63, _helion_cute_index_bits=32)
    build(reach, spread, 128, _helion_cute_index_bits=64)
    # Rows 5,500,000 elements apart, the last group in rows 384 to 399: the
    # offset of its first row fits 32 bits (2,112,000,000) and that of its
    # last row does not, and the launch is right. A group that starts at
    # row 391 is past the type.
    rows = (400, reach[1])
    less = _destination((COLUMNS, 1), shape=(400, COLUMNS)).as_subclass(_SpreadLess)
    build(rows, less, 384, _helion_cute_index_bits=32)
    build(rows, less, 390, _helion_cute_index_bits=32)
    with pytest.raises(BackendUnsupported, match="kernel's index type"):
        build(rows, less, 391, _helion_cute_index_bits=32)


def _along_n(weights: torch.Tensor) -> torch.Tensor:
    """``weights`` [G, N, K] in a storage that holds them along N (strides
    (N * K, 1, N)) on a 16-byte boundary."""
    groups, columns, reduction = weights.shape
    stored = _aligned(weights.numel()).view(groups, reduction, columns)
    stored.copy_(weights.transpose(1, 2))
    return stored.transpose(1, 2)


@functools.cache
def _plans_along(axis: str) -> list[dict[str, object]]:
    """The wrapper plans of the kernel's N,M worklist where the bind's
    weights are stored along ``axis``: the module's bind for K, and one more
    bind and render for N."""
    if axis == "K":
        return _plans("nm")
    a, weights, offsets = _operands()
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        bound = cpu_bind(
            _indexed(torch.int32),
            (a, _along_n(weights), offsets, _destination((COLUMNS, 1))),
        )
        config = bound.config_spec.default_config()
        assert config["tcgen05_grouped_mode"] == "worklist_nm"
        return wrapper_plans(bound.to_code(config))


def _over_weights(plans: list[dict[str, object]]) -> dict[str, object]:
    """The A/B TensorMap plan of the worklist of ``plans``, whose physical A
    operand is the worklist's weights."""
    (grouped,) = (
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    (over,) = (plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
    assert grouped["orientation"] == over["orientation"] == "nm"
    assert over["lhs_idx"] == grouped["rhs_idx"]
    return over


@pytest.mark.parametrize("axis", ["K", "N"])
def test_weights_stored_along_the_other_axis_are_refused_at_the_launch(
    monkeypatch: pytest.MonkeyPatch, axis: str
) -> None:
    """The weights of an N,M worklist are the physical A operand of its MMA.
    The plan over them names the mode that the kernel was compiled for, K or
    N as the bind's weights were stored, and the launch of the bind's own
    layout is taken. Weights of the same sizes that are compact along the
    other axis meet every other requirement of the launch; the kernel would
    read them by the compiled mode, and the launch is refused."""
    plans = _plans_along(axis)
    assert _over_weights(plans).get("a_k_major", True) is (axis == "K")
    _launch_on_cpu(monkeypatch, 4)
    a, weights, offsets = _operands()
    stored = {"K": weights, "N": _along_n(weights)}
    assert stored["N"].stride() == (COLUMNS * REDUCTION, 1, COLUMNS)
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=plans)

    def launch(given: torch.Tensor) -> object:
        out = _destination((COLUMNS, 1))
        args = tuple(t.as_subclass(_HostStorage) for t in (offsets, a, given, out))
        return launcher._build_cute_schema_and_args(kernel, args, (2, 1, 8))

    launch(stored[axis])
    other = "N" if axis == "K" else "K"
    with pytest.raises(
        BackendUnsupported,
        match=f"require grouped B stored along {axis}, the axis its binding stages",
    ):
        launch(stored[other])


@pytest.mark.parametrize("axis", ["K", "N"])
def test_the_mode_of_the_weights_is_compiled_where_their_strides_are_read(
    axis: str,
) -> None:
    """What the refusal of the other axis rests on, read from the wrapper
    that the launch compiles: the TensorMap tensor of the worklist's weights
    is built from the sizes and strides of the launch, and the tiled MMA
    takes the mode of its A operand from the plan, which the bind wrote."""
    over = _over_weights(_plans_along(axis))
    body: list[str] = []
    launcher._append_cute_wrapper_plan(body, [], over)
    wrapper = "\n".join(body)
    weights = f"arg{over['lhs_idx']}"
    assert (
        f"cute.make_tensor({weights}.iterator, layout=cute.make_layout(("
        f"{weights}_shape1, {weights}_shape2), stride=({weights}_stride1, "
        f"{weights}_stride2)))"
    ) in wrapper
    mode = "K" if axis == "K" else "MN"
    assert (
        "make_trivial_tiled_mma(cutlass.BFloat16, cutlass.BFloat16, "
        f"cute.nvgpu.OperandMajorMode.{mode}, cute.nvgpu.OperandMajorMode.K, "
    ) in wrapper


def test_column_major_plan_is_refused() -> None:
    """A D plan that stages the destination column-major (``d_column_major``)
    is not validated under a device-built map: each group's map starts at a
    row of the destination, and rows one element apart put a group that
    starts at an odd row off a 16-byte boundary. It is refused by name,
    whatever the destination. No bind makes such a plan with a device-built
    map: bound on a destination stored along M, the kernel takes no worklist
    (``test_destination_stored_along_m_binds_the_generic_lowering``)."""
    d_plan = {"kind": "tcgen05_d_tma", "d_idx": 0, "d_column_major": True}
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=[d_plan])
    plan = {"dynamic_d_tensormap": True, "m_size": ROWS, "n_size": COLUMNS}
    check = launcher._validate_tcgen05_grouped_dynamic_d_tensormap
    for strides in ((1, ROWS), (COLUMNS, 1)):
        out = _destination(strides).as_subclass(_HostStorage)
        with pytest.raises(BackendUnsupported, match="column-major D plan"):
            check(kernel, plan, (out,))


def test_destination_stored_along_m_binds_the_generic_lowering() -> None:
    """Bound from the start on a destination stored along M, the kernel
    takes no worklist. Each group's TensorMap would start at a row of the
    destination, two bytes a row, and map columns that lie a row apart as
    contiguous ones: the bind judges the destination it traced, seeds
    neither orientation and refuses both where an explicit config is
    compiled. The default renders without a TensorMap plan: for this
    destination nothing is left to the launch check."""
    out = _destination((1, ROWS))
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_into), (*_operands(), out))
        spec = bound.config_spec
        for explicit, refusal in (
            (_M_N, "N-contiguous storage expected"),
            (_N_M, "columns that are not contiguous"),
        ):
            config = spec.normalized_config(helion.Config.from_dict(dict(explicit)))
            with pytest.raises(BackendUnsupported, match=refusal):
                bound.to_code(config)
        assert not [
            seed
            for seed in spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_mode")
        ]
        default = spec.default_config()
        assert "tcgen05_grouped_mode" not in default.config
        assert "_helion_cute_wrapper_plans" not in bound.to_code(default)


def test_direct_pointer_destination_needs_contiguous_columns() -> None:
    """Direct pointer metadata hands the device both strides of the
    destination for each group's map: columns that lie apart are refused
    there as well, on a base and a row stride that pass."""
    check = launcher._validate_tcgen05_grouped_direct_d_tensormap
    check(_destination((COLUMNS, 1)))
    check(_destination((COLUMNS + 8, 1)))
    with pytest.raises(BackendUnsupported, match="requires N-contiguous D"):
        check(_destination((8 * COLUMNS, 8)))


@pytest.mark.parametrize("orientation", ["nm", "mn"])
def test_destination_of_another_rank_is_refused(
    build: Callable[..., object], orientation: str
) -> None:
    """The device builds the map from the first two dimensions of the tensor
    that the launch passes, whatever its rank: half the kernel's rows under
    a third dimension of one element would be stored behind the view as the
    rank-2 view is, which the check refuses by its rows. A destination that
    is no matrix is refused by its rank, the kernel's own rows and columns
    under a third dimension among them: the kernel stores a matrix."""
    half = _destination((COLUMNS, 1), shape=(ROWS // 2, COLUMNS))
    with pytest.raises(BackendUnsupported, match=_EXTENT):
        build(orientation, half)
    whole = _destination((COLUMNS, 1))
    build(orientation, whole)
    for other in (
        half.unsqueeze(-1),
        whole.unsqueeze(-1),
        whole.unsqueeze(0),
        whole[0],
        whole.reshape(-1),
    ):
        with pytest.raises(BackendUnsupported, match="of two dimensions"):
            build(orientation, other)


def test_other_plans_are_left_as_they_are() -> None:
    """The check reads the one destination a device-built descriptor maps.
    Two D plans of one destination are two maps of it (the full tiles' and
    the edge tiles'), and the destination is judged. A plan with direct
    pointer metadata is checked where the host builds its tables (tables
    that a caller supplies are the caller's contract); a plan without a
    dynamic D TensorMap, D plans of two destinations and a destination that
    is no tensor argument are not judged; a tensor that is no matrix is
    refused."""
    out = _destination((8 * COLUMNS, 8)).as_subclass(_HostStorage)
    d_plan = {"kind": "tcgen05_d_tma", "d_idx": 0}
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=[d_plan])
    check = launcher._validate_tcgen05_grouped_dynamic_d_tensormap
    with pytest.raises(BackendUnsupported, match="requires N-contiguous D"):
        check(kernel, {"dynamic_d_tensormap": True}, (out,))
    edge = SimpleNamespace(_helion_cute_wrapper_plans=[d_plan, dict(d_plan)])
    with pytest.raises(BackendUnsupported, match="requires N-contiguous D"):
        check(edge, {"dynamic_d_tensormap": True}, (out,))
    check(kernel, {}, (out,))
    check(
        kernel,
        {"dynamic_d_tensormap": True, "direct_pointer_metadata": True},
        (out,),
    )
    check(kernel, {"dynamic_d_tensormap": True}, ())
    check(kernel, {"dynamic_d_tensormap": True}, (None,))
    with pytest.raises(BackendUnsupported, match="of two dimensions"):
        check(kernel, {"dynamic_d_tensormap": True}, (out[0],))
    two = SimpleNamespace(
        _helion_cute_wrapper_plans=[d_plan, {"kind": "tcgen05_d_tma", "d_idx": 1}]
    )
    check(two, {"dynamic_d_tensormap": True}, (out, out))


def test_row_offsets_past_the_index_type_are_refused() -> None:
    """The kernel forms a group's row offset in the index type that the bind
    compiled it for. A destination whose rows lie so far apart that the
    offset of its last row passes 32 bits is refused for a kernel compiled
    with 32-bit indices, and launched for one compiled with 64-bit indices
    (a kernel without the record is not judged)."""
    fits = launcher._tcgen05_grouped_row_span_fits_index_type
    narrow = SimpleNamespace(_helion_cute_index_bits=32)
    wide = SimpleNamespace(_helion_cute_index_bits=64)
    limit = torch.iinfo(torch.int32).max
    assert fits(narrow, ROWS, limit // (ROWS - 1))
    assert not fits(narrow, ROWS, limit // (ROWS - 1) + 1)
    assert fits(narrow, 1, 1 << 40)
    assert fits(wide, ROWS, 1 << 40)
    assert fits(SimpleNamespace(), ROWS, 1 << 40)

    d_plan = {"kind": "tcgen05_d_tma", "d_idx": 0}
    plan = {"dynamic_d_tensormap": True, "m_size": ROWS, "n_size": COLUMNS}
    out = _destination((COLUMNS, 1)).as_subclass(_Spread)
    check = launcher._validate_tcgen05_grouped_dynamic_d_tensormap
    for bits, refused in ((32, True), (64, False)):
        kernel = SimpleNamespace(
            _helion_cute_wrapper_plans=[d_plan], _helion_cute_index_bits=bits
        )
        if refused:
            with pytest.raises(BackendUnsupported, match="kernel's index type"):
                check(kernel, plan, (out,))
        else:
            check(kernel, plan, (out,))
    check(SimpleNamespace(_helion_cute_wrapper_plans=[d_plan]), plan, (out,))


class _GroupsApart(_HostStorage):
    """Weights that report groups ``group_stride`` elements apart (a few
    GiB of BF16, which no test allocates), each a compact K-major matrix."""

    group_stride = 1 << 29

    def stride(self, dim: int | None = None):  # type: ignore[override]
        strides = (self.group_stride, self.size(2), 1)
        return strides if dim is None else strides[dim]


def _apart(tensor: torch.Tensor, stride: int) -> torch.Tensor:
    """``tensor`` reporting its rows (a matrix) or its groups (weights)
    ``stride`` elements apart."""
    if tensor.ndim == 2:
        return tensor.as_subclass(type("_Rows", (_Spread,), {"row_stride": stride}))
    return tensor.as_subclass(
        type("_Groups", (_GroupsApart,), {"group_stride": stride})
    )


def test_a_and_weight_offsets_past_the_index_type_are_refused() -> None:
    """A kernel that rewrites its maps forms the base of each group's A map
    and of its weight map as it forms its row offset in the destination: the
    group's first row times A's row stride and the group's index times the
    weights' group stride, in the index type that the bind compiled it for.
    Rows of A 2**26 elements apart pass 32 bits for a group that starts at
    row 32, and weights whose groups lie 2**29 elements apart for the fifth
    group: such a launch is refused for a kernel compiled with 32-bit
    indices and launched for one compiled with 64-bit indices (a kernel
    without the record is not judged). The device forms no product, and the
    launch is not asked, where tables hold each group's 64-bit address,
    under the immutable maps of the bounded output shift, and for an
    operand of which the plans say that it keeps one descriptor the host
    builds: the flags here are the ones the emitter writes under M,N (a
    full-allocation A map, with the weights' map kept or rewritten) and for
    shared weights, which are the first map of an N,M worklist. What the
    N,M plans record is held on rendered plans
    (``test_no_n_m_plan_records_that_a_keeps_its_map``)."""
    check = launcher._validate_tcgen05_grouped_dynamic_ab_base_offsets
    a = _apart(_operand(ROWS, REDUCTION), 1 << 26)
    weights = _apart(_operand(GROUPS, 128, REDUCTION), 1 << 29)
    plan = {"dynamic_ab_tensormaps": True, "lhs_idx": 0, "rhs_idx": 1}
    refusal = "offsets that the kernel's index type holds"

    def kernel(bits: int | None = 32, **ab_plan: bool) -> SimpleNamespace:
        plans = [{"kind": "tcgen05_ab_tma", **ab_plan}]
        if bits is None:
            return SimpleNamespace(_helion_cute_wrapper_plans=plans)
        return SimpleNamespace(
            _helion_cute_wrapper_plans=plans, _helion_cute_index_bits=bits
        )

    # (31 * 2**26 and 3 * 2**29 are below 2**31; 32 * 2**26 and 4 * 2**29
    # are 2**31)
    check(kernel(), plan, (a, weights), 31, 3)
    with pytest.raises(BackendUnsupported, match=refusal):
        check(kernel(), plan, (a, weights), 32, 0)
    with pytest.raises(BackendUnsupported, match=refusal):
        check(kernel(), plan, (a, weights), 0, 4)
    check(kernel(64), plan, (a, weights), 255, GROUPS)
    check(kernel(None), plan, (a, weights), 255, GROUPS)

    # Plans whose bases are no products of the device.
    for other in (
        {"lhs_idx": 0, "rhs_idx": 1},
        {**plan, "direct_pointer_metadata": True},
        {**plan, "bounded_output_shift": True},
    ):
        check(kernel(), other, (a, weights), 255, GROUPS)

    # An operand of which the plans say that it keeps one host-built
    # descriptor. Under M,N the emitter writes ``full_allocation_b`` beside
    # every ``full_allocation_a``, false where the weights' map is
    # rewritten; a shared-weights worklist is an N,M one whose grouped plan
    # says ``shared_rhs`` (and its A/B plan with it, unless it is a row
    # union: ``test_cute_shared_rhs_grouped.py`` holds both on a render).
    past_a, past_weights = (32, 0), (0, 4)
    shared = {**plan, "orientation": "nm", "shared_rhs": True}
    for grouped, ab_plan, not_asked, asked in (
        (
            plan,
            {"full_allocation_a": True, "full_allocation_b": False},
            past_a,
            past_weights,
        ),
        (shared, {"shared_rhs": True}, past_weights, past_a),
        (shared, {}, past_weights, past_a),
    ):
        check(kernel(**ab_plan), grouped, (a, weights), *not_asked)
        with pytest.raises(BackendUnsupported, match=refusal):
            check(kernel(**ab_plan), grouped, (a, weights), *asked)
    check(
        kernel(full_allocation_a=True, full_allocation_b=True),
        plan,
        (a, weights),
        255,
        GROUPS,
    )


# The N,M device worklists of a kernel that allocates its output, by the
# CTAs of a tile and whether the config asks for a full-allocation A: the
# device forms A's base, and the weights' base.
_N_M_WORKLISTS = {
    "one CTA": (1, False, False, True),
    "one CTA, full-allocation A": (1, True, False, False),
    "two CTAs": (2, False, True, True),
}


@functools.cache
def _n_m_worklist_bound() -> BoundKernel:
    """The device-offset worklist of ``fresh_grouped_offsets_k64`` with
    32-bit indices, bound once on CPU."""
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        return cpu_bind(
            fresh_grouped_offsets_k64(index_dtype=torch.int32), grouped_ab_k_args()
        )


@functools.cache
def _n_m_worklist_code(name: str) -> str:
    """That bind's code under the config of ``_N_M_WORKLISTS[name]``: a case
    renders its own config and no other."""
    cluster_m, full_allocation_a, _, _ = _N_M_WORKLISTS[name]
    config = dict(grouped_ab_k_config(cluster_m))
    if full_allocation_a:
        config["tcgen05_grouped_full_allocation_a"] = True
    bound = _n_m_worklist_bound()
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config.from_dict(config))
        )


@pytest.mark.parametrize("name", list(_N_M_WORKLISTS))
def test_no_n_m_plan_records_that_a_keeps_its_map(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under the N,M orientation the device's second map is A's, and an A/B
    plan records a kept second map (``full_allocation_b``) under M,N alone.
    So the launcher asks about A's row product for every N,M plan, also
    where the device forms none: a one-CTA device worklist reaches A
    through one map of its allocation (``cute.domain_offset``), with or
    without a full-allocation A, where a two-CTA one rewrites A's map from
    ``a.iterator + start * stride``. The question refuses no launch: these
    maps have rank 2, the checks before it admit a compact A of the
    compiled shape alone, whose last row starts within 31 bits, and refuse
    every other A themselves. The weights are asked where the device forms
    their base, and not under a full-allocation A, which the plan records."""
    _, full_allocation_a, forms_a, forms_weights = _N_M_WORKLISTS[name]
    code = _n_m_worklist_code(name)
    plans = wrapper_plans(code)
    (grouped,) = (
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    (ab_plan,) = (plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
    (d_plan,) = (plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
    assert grouped["orientation"] == "nm" and grouped["device_split_sizes"]
    assert grouped["dynamic_ab_tensormaps"]
    assert grouped["dynamic_ab_tensormap_rank"] == 2
    rows, reduction = grouped["m_size"], grouped["k_total_size"]
    groups, columns = grouped["group_count"], grouped["n_size"]

    # What the plans record, and what the device does.
    assert bool(ab_plan.get("full_allocation_a")) is full_allocation_a
    assert "full_allocation_b" not in ab_plan
    assert ("tcgen05_grouped_tensormap_b_base = a.iterator + " in code) is forms_a
    assert (
        "tcgen05_grouped_tensormap_a_base = weights.iterator + " in code
    ) is forms_weights
    assert ("cute.domain_offset((tcgen05_grouped_global_m_start" in code) is (
        not forms_a
    )
    assert "_helion_cute_index_bits = 32" in code

    def operands(
        a: torch.Tensor | None = None, weights: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, ...]:
        args = [torch.tensor([0, 0, 1, 129, rows], dtype=torch.int32)] * 4
        args[grouped["lhs_idx"]] = _operand(rows, reduction) if a is None else a
        args[grouped["rhs_idx"]] = (
            _operand(groups, columns, reduction) if weights is None else weights
        )
        args[d_plan["d_idx"]] = _operand(rows, columns)
        return tuple(
            tensor
            if isinstance(tensor, _HostStorage)
            else tensor.as_subclass(_HostStorage)
            for tensor in args
        )

    far_a = _apart(_operand(rows, reduction), 1 << 26)
    far_weights = _apart(_operand(groups, columns, reduction), 1 << 30)
    refusal = "offsets that the kernel's index type holds"
    kernel = SimpleNamespace(
        _helion_cute_wrapper_plans=plans, _helion_cute_index_bits=32
    )

    # The check alone, as the launch of a device worklist calls it: A is
    # asked under every N,M plan, the weights where the plan keeps no map.
    check = launcher._validate_tcgen05_grouped_dynamic_ab_base_offsets
    check(kernel, grouped, operands(), rows - 1, groups - 1)
    with pytest.raises(BackendUnsupported, match=refusal):
        check(kernel, grouped, operands(a=far_a), rows - 1, groups - 1)
    if forms_weights:
        with pytest.raises(BackendUnsupported, match=refusal):
            check(kernel, grouped, operands(weights=far_weights), rows - 1, groups - 1)
    else:
        check(kernel, grouped, operands(weights=far_weights), rows - 1, groups - 1)

    # The launch: the bind's operands are built, and no other A comes as
    # far as the question (the bound of rows times K for an A that keeps
    # its map is ``test_absolute_b_signed_index_domain``'s).
    _launch_on_cpu(monkeypatch, 4)
    launcher._build_cute_schema_and_args(kernel, operands(), (2, 1, 8))
    for other in (far_a, _rows_apart(rows, reduction)):
        with pytest.raises(BackendUnsupported, match=r"contiguous A\[M,K\] outer"):
            launcher._build_cute_schema_and_args(kernel, operands(a=other), (2, 1, 8))


@functools.cache
def _tiles_code_of_rank_3() -> str:
    """The caller's worklist bound on rows of A that lie apart, under
    ``_TILES``: its maps have rank 3. One bind and one render for the
    module's launches of it."""
    bound_on = (
        _rows_apart(ROWS, REDUCTION),
        _operand(GROUPS, 128, REDUCTION),
        torch.tensor(_TILE_TABLE, dtype=torch.int32),
    )
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        return cpu_bind(_tiles, bound_on).to_code(helion.Config.from_dict(_TILES))


@pytest.mark.parametrize(
    ("table", "launched", "refused"),
    [
        # Four tiles that start at rows 0, 32, 64 and 96 of groups 0 to 3:
        # the device multiplies the last START (96), not the last row (127),
        # by A's row stride, and the last GROUP (3) by the weights' stride.
        (
            _TILE_TABLE,
            (("a", 20_000_000), ("weights", 700_000_000)),
            (("a", 23_000_000), ("weights", 720_000_000)),
        ),
        # The same tiles of groups 1, 0, 1 and 0: the largest group that the
        # schedule names is the second, whatever the plan's count.
        (
            [[1 - index % 2, 32 * index, 32, 0] for index in range(GROUPS)],
            (("weights", 2_000_000_000),),
            (("weights", 2_200_000_000),),
        ),
    ],
    ids=["groups in order", "the first two groups"],
)
def test_a_callers_worklist_is_held_to_base_offsets_the_index_type_holds(
    monkeypatch: pytest.MonkeyPatch,
    table: list[list[int]],
    launched: tuple[tuple[str, int], ...],
    refused: tuple[tuple[str, int], ...],
) -> None:
    """Through the launch of a caller's worklist whose maps have rank 3
    (rows of A that lie apart at the bind), with 32-bit indices: A and the
    weights report strides under which the products of the schedule's last
    start and of its largest group stay below 2**31, and are launched; under
    strides that carry either product past it the launch is refused, after
    the schedule is built and before anything is launched."""
    code = _tiles_code_of_rank_3()
    plans = wrapper_plans(code)
    plan = _tiles_plan(code, 3)
    (d_plan,) = (plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
    _launch_on_cpu(monkeypatch, 4)
    monkeypatch.setattr(
        launcher, "_cuda_stream_capture_context", lambda device: (None, None)
    )
    monkeypatch.setattr(launcher, "torch", _TorchOnHost())
    kernel = SimpleNamespace(
        _helion_cute_wrapper_plans=plans, _helion_cute_index_bits=32
    )
    rows = torch.tensor(table, dtype=torch.int32)

    def launch(**apart: int) -> object:
        operands = {
            "a": _rows_apart(ROWS, REDUCTION).as_subclass(_HostStorage),
            "weights": _operand(GROUPS, 128, REDUCTION).as_subclass(_HostStorage),
        }
        for name, stride in apart.items():
            operands[name] = _apart(operands[name], stride)
        args: list[torch.Tensor] = [rows.as_subclass(_HostStorage)] * 4
        args[plan["lhs_idx"]] = operands["a"]
        args[plan["rhs_idx"]] = operands["weights"]
        args[d_plan["d_idx"]] = _operand(ROWS, 128).as_subclass(_HostStorage)
        return launcher._build_cute_schema_and_args(kernel, tuple(args), (2, 1, 8))

    launch()
    for name, stride in launched:
        launch(**{name: stride})
    for name, stride in refused:
        with pytest.raises(BackendUnsupported, match="kernel's index type holds"):
            launch(**{name: stride})


def test_each_schedule_is_asked_for_its_last_start_and_its_largest_group(
    monkeypatch: pytest.MonkeyPatch, build: Callable[..., object]
) -> None:
    """What the launch passes to the check. A device worklist's layout is on
    the device, where the host does not read it: a group may start at any
    of the plan's rows and be any of its groups, and the launch passes the
    last of each. A schedule that the host builds passes the first row of
    its last group and its largest group: for a static layout, whose groups
    are its schedule's records in order, the last group."""
    asked: list[tuple[int, int]] = []
    monkeypatch.setattr(
        launcher,
        "_validate_tcgen05_grouped_dynamic_ab_base_offsets",
        lambda kernel, plan, args, last_start, last_group: asked.append(
            (last_start, last_group)
        ),
    )
    for orientation in ("nm", "mn"):
        build(orientation, _destination((COLUMNS, 1)))
    assert asked == [(ROWS - 1, GROUPS - 1)] * 2

    # The static layout of test/test_cute_rank3_rhs_b_tma.py: four groups,
    # the last of which starts at row 384.
    monkeypatch.setattr(static_layout, "DEVICE", torch.device("cpu"))
    bound_on = static_layout._make_documented_mixed_k_args(dtype=torch.bfloat16)
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        bound = cpu_bind(
            static_layout._rank3_rhs_grouped_nt_with_mn_tails_and_k_sizes, bound_on
        )
        plans = wrapper_plans(bound.to_code(static_layout._dynamic_bk64_config()))
    (plan,) = (
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    (d_plan,) = (plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
    _launch_on_cpu(monkeypatch, 6)
    monkeypatch.setattr(
        launcher, "_cuda_stream_capture_context", lambda device: (None, None)
    )
    monkeypatch.setattr(launcher, "torch", _TorchOnHost())
    _, _, layout, n_sizes, k_sizes, _ = bound_on
    args: list[torch.Tensor] = [layout] * 6
    args[plan["n_sizes_idx"]], args[plan["k_sizes_idx"]] = n_sizes, k_sizes
    args[plan["lhs_idx"]] = _operand(512, 1536)
    args[plan["rhs_idx"]] = _operand(4, 128, 1536)
    args[d_plan["d_idx"]] = _operand(512, 128)
    asked.clear()
    launcher._build_cute_schema_and_args(
        SimpleNamespace(_helion_cute_wrapper_plans=plans),
        tuple(t.as_subclass(_HostStorage) for t in args),
        (2, 1, 8),
    )
    assert asked == [(384, 3)]


def test_compiled_kernel_records_the_index_width_of_its_bind() -> None:
    """The module that a bound kernel compiles records on the kernel object
    the width of the type that the kernel computes its indices in: the
    bind's index type, which CuTe widens to 32 bits where it is narrower. A
    kernel with 16-bit indices forms the offset of row 64 of rows 512
    elements apart, 32,768, in 32 bits, and is not refused it. An unsigned
    index type is recorded by its width as well: the device adds the offset
    to the pointer as a signed number, so the launcher holds it to half the
    type's range, as for the signed type."""
    bound, config, _ = _worklist()
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        unsigned = cpu_bind(
            _indexed(torch.uint32), (*_operands(), _destination((COLUMNS, 1)))
        )
        assert unsigned.env.index_type() == "cutlass.Uint32"
        assert host_metadata.index_width(unsigned.env) == 32
        compiled = [bound.compile_config(config).__globals__["_helion__into"]]
        wide = cpu_bind(
            _indexed(torch.int64), (*_operands(), _destination((COLUMNS, 1)))
        )
        launch = wide.compile_config(wide.config_spec.default_config())
        compiled.append(launch.__globals__["_helion__into"])
        # (every tensor of a bind with 16-bit indices has at most 32,767
        # elements)
        narrow = cpu_bind(
            _indexed(torch.int16),
            (
                _aligned(64 * 64).view(64, 64),
                _aligned(GROUPS * 64 * 64).view(GROUPS, 64, 64),
                torch.tensor([0, 16, 16, 32, 64]),
                _aligned(64 * 64).view(64, 64),
            ),
        )
        assert narrow.env.index_dtype is torch.int16
        # (the default of these tensors is no worklist; the pinned N,M
        # worklist is one, with a D TensorMap that the device builds)
        pinned = narrow.config_spec.normalized_config(
            helion.Config.from_dict(dict(_N_M))
        )
        launch = narrow.compile_config(pinned)
        compiled.append(launch.__globals__["_helion__into"])
    assert [kernel._helion_cute_index_bits for kernel in compiled] == [32, 64, 32]
    assert launcher._tcgen05_grouped_row_span_fits_index_type(compiled[2], 65, 512)


_RECORD = "_helion__into._helion_cute_index_bits = 32"


def _module_refuses_rows_past_its_index_type(text: str) -> None:
    """Execute ``text``, a module of the worklist with 32-bit indices, and
    ask the launcher's check for its kernel: a destination whose rows lie
    2**25 elements apart is refused, a compact one is not."""
    module: dict[str, object] = {}
    exec(compile(text, "<a module of the worklist>", "exec"), module)
    kernel = module["_helion__into"]
    assert kernel._helion_cute_index_bits == 32  # type: ignore[attr-defined]
    (grouped,) = (
        plan
        for plan in wrapper_plans(text)
        if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    a, weights, offsets = _operands()
    out = _destination((COLUMNS, 1)).as_subclass(_Spread)
    args = (*(t.as_subclass(_HostStorage) for t in (offsets, a, weights)), out)
    check = launcher._validate_tcgen05_grouped_dynamic_d_tensormap
    with pytest.raises(BackendUnsupported, match="kernel's index type"):
        check(kernel, grouped, args)
    check(
        kernel,
        grouped,
        (*args[:3], _destination((COLUMNS, 1)).as_subclass(_HostStorage)),
    )


def test_text_of_the_kernel_states_the_index_width() -> None:
    """The record is a statement of the generated module, beside the wrapper
    plans, so every module of the kernel is judged: the text of ``to_code``,
    executed by a caller that no bound kernel compiles for, refuses a
    destination whose rows lie 2**25 elements apart as the compiled kernel
    does. The N,M and the M,N worklist state it, once each. A kernel whose D
    TensorMap the host builds has no row offset for the launcher to hold,
    and its text is as it was: no record."""
    bound, _, code = _worklist()
    assert code.count(_RECORD) == 1 and code.count("_helion_cute_index_bits") == 1
    _module_refuses_rows_past_its_index_type(code)
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        spec = bound.config_spec
        pinned = spec.normalized_config(helion.Config.from_dict(dict(_M_N)))
        m_n = bound.to_code(pinned)
        dense = cpu_bind(plain_mm_into, bf16_mm_args(256, 256, 256))
        host_built = dense.to_code(dense.config_spec.default_config())
    assert m_n.count(_RECORD) == 1 and m_n.count("_helion_cute_index_bits") == 1
    assert [plan["kind"] for plan in wrapper_plans(host_built)] == [
        "tcgen05_ab_tma",
        "tcgen05_d_tma",
    ]
    assert "_helion_cute_index_bits" not in host_built


# The kernel names its index type: the test reads the width that the
# generated text states, which ``HELION_INDEX_DTYPE`` would otherwise set.
@helion.kernel(backend="cute", index_dtype=torch.int32)
def _k_sizes_only(
    a: torch.Tensor,
    weights: torch.Tensor,
    layout: torch.Tensor,
    k_sizes: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """A static layout with K sizes a group and no M or N tails: under the
    grouped mode ``dynamic`` the kernel rewrites its A and B maps for each
    group, and stores through one D map that the host builds."""
    rows, reduction = a.size()
    _, columns, _ = weights.size()
    for row_tile, column_tile in hl.tile([rows, columns]):
        group = layout[row_tile.begin]
        group = torch.where(group >= 0, group, 0)
        group_k = k_sizes[group]
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction):
            valid = inner.index < group_k
            left = a[row_tile, inner]
            right = weights[group, column_tile, inner]
            left = torch.where(valid[None, :], left, torch.zeros_like(left))
            right = torch.where(valid[None, :], right, torch.zeros_like(right))
            acc = torch.addmm(acc, left, right.T)
        out[row_tile, column_tile] = acc.to(out.dtype)
    return out


def test_a_kernel_states_the_index_width_where_the_device_forms_a_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kernel that rewrites its A and B maps forms each group's bases in
    its index type whether or not it builds a D map as well: a static layout
    with K sizes and no tails rewrites the two maps under the grouped mode
    ``dynamic`` and stores through a D map of the host's, and its text
    states the width, once, so that the launcher can hold its row and group
    offsets. Under ``direct`` the bases are 64-bit addresses that the host
    writes into tables, for A, the weights and D alike, and nothing is
    stated; nor under the bounded output shift, whose plan has the flag of
    rewritten maps and maps that the device leaves as the host built them."""
    monkeypatch.setattr(static_layout, "DEVICE", torch.device("cpu"))
    operands = (
        _operand(512, 256),
        _operand(GROUPS, 128, 256),
        torch.arange(GROUPS, dtype=torch.int32).repeat_interleave(128),
        torch.tensor([64, 256, 128, 64], dtype=torch.int32),
        _operand(512, 128),
    )
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        bound = cpu_bind(_k_sizes_only, operands)
        bound.env.config_spec.tcgen05.search_enabled = True
        code = bound.to_code(static_layout._dynamic_bk64_config())
        tables = cpu_bind(
            static_layout._rank3_rhs_grouped_nt_with_mn_tails_and_k_sizes,
            static_layout._make_documented_mixed_k_args(dtype=torch.bfloat16),
        ).to_code(static_layout._dynamic_bk64_config(direct=True))
        shifted = cpu_bind(
            helion.kernel(
                _observed_logical_k.fn,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
                index_dtype=torch.int32,
            ),
            grouped_d_shift_args("fp32", torch.int32),
        )
        unrewritten = shifted.to_code(
            shifted.config_spec.normalized_config(grouped_d_shift_config("nm"))
        )
    (plan,) = (
        plan
        for plan in wrapper_plans(code)
        if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert plan["dynamic_ab_tensormaps"] and not plan.get("dynamic_d_tensormap")
    assert "tensormap_a_base = a.iterator + " in code
    assert code.count("_helion__k_sizes_only._helion_cute_index_bits = 32") == 1
    assert code.count("_helion_cute_index_bits") == 1
    (plan,) = (
        plan
        for plan in wrapper_plans(tables)
        if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert plan["dynamic_ab_tensormaps"] and plan["direct_pointer_metadata"]
    assert "_helion_cute_index_bits" not in tables
    (plan,) = (
        plan
        for plan in wrapper_plans(unrewritten)
        if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert plan["dynamic_ab_tensormaps"] and plan["bounded_output_shift"] is True
    assert not plan.get("dynamic_d_tensormap")
    assert "_helion_cute_index_bits" not in unrewritten


@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="this PyTorch build lacks Helion's Inductor template lowering",
)
def test_inductor_rendered_kernel_states_the_index_width() -> None:
    """Inductor loads the module that the lowering renders itself: no bound
    kernel compiles it. The record is in that module as it is in every text
    of the kernel, once: the lowering adds no statement of its own. The
    kernel of the lowered module is refused a destination whose rows lie
    2**25 elements apart."""
    from helion._compiler._inductor.template_buffer import render_inductor_ast

    bound, config, _ = _worklist()
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        lowered = unparse(
            render_inductor_ast(bound, config, symbolic_input_layouts=True)
        )
    assert lowered.count(_RECORD) == 1
    assert lowered.count("_helion_cute_index_bits") == 1
    _module_refuses_rows_past_its_index_type(lowered)


def test_destination_is_validated_once_for_an_argument_signature(
    build: Callable[..., object],
) -> None:
    """The check runs where the launch arguments are built. A launch whose
    arguments are cached for its signature (the pointer, shape and strides
    of every tensor) pays nothing for it; another layout over the same
    pointer is another signature, and is checked."""
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=_plans("nm"))
    a, weights, offsets = _operands()
    backing = _aligned((ROWS - 1) * (COLUMNS + 1) + COLUMNS)
    out = backing.as_strided((ROWS, COLUMNS), (COLUMNS, 1))
    args = tuple(t.as_subclass(_HostStorage) for t in (offsets, a, weights, out))
    with (
        patch.object(launcher, "_cute_dynamic_tensormap_contexts", return_value=()),
        patch.object(launcher, "_cute_grouped_launch_contexts", return_value=()),
        patch.object(launcher, "_retain_cute_capture_owned_launch_tensors"),
        patch.object(
            launcher,
            "_validate_tcgen05_grouped_dynamic_d_tensormap",
            wraps=launcher._validate_tcgen05_grouped_dynamic_d_tensormap,
        ) as check,
    ):
        first = launcher._build_cached_cute_schema_and_args(kernel, args, (2, 1, 8))
        again = launcher._build_cached_cute_schema_and_args(kernel, args, (2, 1, 8))
        assert again is first
        assert check.call_count == 1
        # The same storage, pointer and shape, the rows one element further
        # apart.
        strided = backing.as_strided((ROWS, COLUMNS), (COLUMNS + 1, 1))
        assert strided.data_ptr() == out.data_ptr()
        with pytest.raises(BackendUnsupported, match="D base and row stride"):
            launcher._build_cached_cute_schema_and_args(
                kernel, (*args[:3], strided.as_subclass(_HostStorage)), (2, 1, 8)
            )
        assert check.call_count == 2


# The tensors that ``_eight`` moves.
_MOVED: list[torch.Tensor] = []


def _eight() -> int:
    """A function of the host code that the compiler does not know. It moves
    each tensor of ``_MOVED`` one element on in its storage, in place."""
    for tensor in _MOVED:
        tensor.set_(
            tensor.untyped_storage(),
            tensor.storage_offset() + 1,
            tensor.shape,
            tensor.stride(),
        )
    return 8


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    index_dtype=torch.int32,
)
def _into_behind_a_call(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_into`` with a call of the host code ahead of the loop."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    _eight()
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        length = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < length
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


def test_destination_that_the_host_code_moves_is_judged_as_it_is_launched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call of the host code that the compiler does not know could move a
    tensor it reaches, in place. Behind one the bind is not held, and the
    tensor it was given says nothing of a caller's output: the kernel keeps
    the worklist it had, without what the heuristic adds. And the host code
    hands the launcher its tensors where it launches, after that code ran,
    so the check judges the destination as the device would get it: moved
    two bytes off a boundary, it is refused."""
    a, weights, offsets = _operands()
    out = _destination((COLUMNS, 1))
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        bound = cpu_bind(_into_behind_a_call, (a, weights, offsets, out))
        spec = bound.config_spec
        assert not spec.tcgen05.grouped_worklist_index_reach_proven
        assert spec.compiler_seed_configs
        assert all(
            seed.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"
            and seed["tcgen05_ab_stages"] <= 7
            for seed in spec.compiler_seed_configs
        )
        config = spec.default_config()
        assert config["tcgen05_grouped_mode"] == "worklist_nm"
        launch = bound.compile_config(config)
    _launch_on_cpu(monkeypatch, 4)
    # (the host code asks the device for its SM count)
    monkeypatch.setattr(helion.runtime, "get_num_sm", lambda device: 148)
    bases = []

    def host_launch(kernel: object, grid: tuple[int, ...], *args: torch.Tensor, **_):
        bases.append(args[3].data_ptr() % 16)
        launcher._build_cute_schema_and_args(
            kernel, tuple(t.as_subclass(_HostStorage) for t in args), grid
        )

    launch(a, weights, offsets, out, _launcher=host_launch)
    monkeypatch.setattr(sys.modules[__name__], "_MOVED", [out])
    with pytest.raises(BackendUnsupported, match="16-byte-aligned D base"):
        launch(a, weights, offsets, out, _launcher=host_launch)
    assert bases == [0, 2]


def _reference(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    expected = torch.zeros((ROWS, COLUMNS), dtype=a.dtype, device=a.device)
    for group in range(GROUPS):
        rows = slice(int(offsets[group]), int(offsets[group + 1]))
        expected[rows] = (a[rows].float() @ weights[group].float().T).to(a.dtype)
    return expected


def _device_operands() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    a = torch.randint(-2, 3, (ROWS, REDUCTION), device=DEVICE).bfloat16()
    weights = torch.randint(-2, 3, (GROUPS, COLUMNS, REDUCTION), device=DEVICE)
    return a, weights.bfloat16(), torch.tensor([0, 64, 64, 200, ROWS], device=DEVICE)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_kernel_bound_on_a_destination_stored_along_m_is_right() -> None:
    """On a device: bound on a destination stored along M, the kernel's
    default is the generic lowering and stores PyTorch's values."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the tcgen05 worklist needs an sm100-family device")
    a, weights, offsets = _device_operands()
    out = torch.zeros((COLUMNS, ROWS), dtype=torch.bfloat16, device=DEVICE).T
    assert out.stride() == (1, ROWS)
    bound = with_index_type(_into).bind((a, weights, offsets, out))
    config = bound.config_spec.default_config()
    assert "tcgen05_grouped_mode" not in config.config
    bound.compile_config(config)(a, weights, offsets, out)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, _reference(a, weights, offsets), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_launch_refuses_a_destination_no_tensormap_addresses() -> None:
    """On a device: the compiled worklist stores a compact destination, a
    launch with a destination that no TensorMap addresses raises before
    anything is launched, and the next launch is right again."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the tcgen05 worklist needs an sm100-family device")
    a, weights, offsets = _device_operands()
    out = torch.zeros((ROWS, COLUMNS), dtype=torch.bfloat16, device=DEVICE)
    bound = _into.bind((a, weights, offsets, out))
    config = bound.config_spec.default_config()
    assert config["tcgen05_grouped_mode"] == "worklist_nm"
    launch = bound.compile_config(config)
    expected = _reference(a, weights, offsets)

    launch(a, weights, offsets, out)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    for strides, off, shape, refusal in REFUSED.values():
        # (room for the kernel's rows and columns behind a smaller view)
        extent = (ROWS - 1) * strides[0] + (COLUMNS - 1) * strides[1] + 1
        backing = torch.zeros(extent + 8, dtype=torch.bfloat16, device=DEVICE)
        assert backing.data_ptr() % 16 == 0
        refused = backing[off : off + extent].as_strided(shape, strides)
        with pytest.raises(BackendUnsupported, match=refusal):
            launch(a, weights, offsets, refused)
        assert not backing.any()

    out.zero_()
    launch(a, weights, offsets, out)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_launch_refuses_operands_of_another_k() -> None:
    """On a device: the compiled function of the caller's worklist is handed
    rows of half the K it was compiled for with weights to match, and then
    its own rows with weights of half and of twice the K, each with the
    table it was bound on. The launcher refuses them before anything is
    compiled for the device or launched; the operands it was bound on pass
    the same validation. Once for compact rows of A (rank-2 maps) and once
    for rows that lie ``_PAD`` elements apart (rank-3 maps)."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the tcgen05 worklist needs an sm100-family device")

    def operands(
        pad: int, reduction: int, weights_reduction: int | None = None
    ) -> tuple[torch.Tensor, ...]:
        rows = torch.zeros(
            ROWS * (reduction + pad), dtype=torch.bfloat16, device=DEVICE
        )
        return (
            rows.as_strided((ROWS, reduction), (reduction + pad, 1)),
            torch.zeros(
                (GROUPS, 128, weights_reduction or reduction),
                dtype=torch.bfloat16,
                device=DEVICE,
            ),
            torch.tensor(_TILE_TABLE, dtype=torch.int32, device=DEVICE),
        )

    config = helion.Config.from_dict(dict(_TILES))
    for pad, rank in ((0, 2), (_PAD, 3)):
        a, weights, table = operands(pad, REDUCTION)
        bound = _tiles.bind((a, weights, table))
        plan = _tiles_plan(bound.to_code(config), rank)
        args: list[object] = [None] * 3
        args[plan["lhs_idx"]], args[plan["rhs_idx"]] = a, weights
        launcher._validate_tcgen05_grouped_dynamic_ab_tensormaps(plan, tuple(args))
        launch = bound.compile_config(config)
        with pytest.raises(BackendUnsupported, match=_OTHER_N_OR_K):
            launch(*operands(pad, REDUCTION // 2))
        for reduction in (REDUCTION // 2, 2 * REDUCTION):
            with pytest.raises(BackendUnsupported, match=_OTHER_N_OR_K):
                launch(*operands(pad, REDUCTION, reduction))
