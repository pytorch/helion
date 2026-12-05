"""What compiling a grouped tcgen05 worklist does, by the type of the row
indices and the type of the layout.

The schedule of a grouped tcgen05 worklist replaces the scalar statements of
the row index and of the row masks. The lowering writes them in the type of
the row indices: where the layout has another type it casts a group's start
and its sizes first, each in a statement of its own. The schedule takes that
cast for a device layout (offsets, split sizes): of int64 under int32 row
indices and, under four conditions, of int32 under int64 row indices. It
takes no other cast, and none for a host worklist
(``cute_mma.worklist_schedule_reads_layout`` is the rule). A kernel has
64-bit row indices by its ``index_dtype``, or because one of its inputs has
more than ``2**31 - 1`` elements. A kernel whose layout the schedule does not
read is planned as a worklist all the same, unless it writes the storage of
its worklist's records (``cute_mma._kernel_writes_tensor``: no worklist is
planned for such a kernel): its seeds are worklists, its
default config is the worklist's where a worklist is the default, and each
is refused when it is compiled (KNOWN_GAPS.md,
``grouped-worklist-refused-by-its-layout-type``).

All but the tests marked ``cuda`` render on the CPU, for the GB300 model (the
jagged example of ``examples/grouped_gemm.py`` for the B200 model, the device
that its dense row union is offered on). Each of their binds is
``kernel.bind`` under ``_target``, which models every fact the planner reads;
no fixture of this module models a device. The ``cuda`` tests launch the
worklists and the row union that the cast of an int32 device layout
compiles, and compare them with PyTorch."""

from __future__ import annotations

import ast
import functools
import itertools
import re
from typing import TYPE_CHECKING
from typing import ContextManager
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _hardware
from helion import exc
from helion._compiler.cute import cute_mma
from helion._compiler.cute import target_facts
from helion._compiler.cute import thread_budget
from helion._compiler.cute.autotune.heuristics.cute import (
    _tcgen05_grouped_worklist_config,
)
from helion._compiler.cute.cute_mma import worklist_schedule_reads_layout
from helion._compiler.cute.target_facts import B200
from helion._compiler.cute.target_facts import GB300
from helion._compiler.cute.target_facts import TargetFacts
from helion._compiler.cute.tcgen05 import search_plan
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_FULL_COVERAGE_DENSE
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_FULL_COVERAGE_DENSE_LOCAL,
)
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing import import_example
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessTcgen05RuntimeNPtx
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_device_layout import device_layout_table
from helion._testing.cute_grouped_gemm import grouped_d_shift_args
from helion._testing.cute_grouped_gemm import grouped_d_shift_config
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated code; ref mode has none"),
]

_GROUPS, _ROWS, _N, _K = 4, 256, 128, 128
_I32, _I64 = torch.int32, torch.int64


def _case_id(value: object) -> str:
    return str(value).removeprefix("torch.")


def _target(model: TargetFacts) -> ContextManager[None]:
    """The CPU model of one device with every fact the planner reads set to
    the device's own: its SM count as the matmul SM count too, and its opt-in
    shared memory as the budget of the reductions. Nothing is left to the
    host or to a surrounding model."""
    assert model.num_sm is not None and model.smem_capacity_bytes is not None
    return cpu_render_target(
        model,
        mma_support=default_cute_mma_support(),
        matmul_num_sm=model.num_sm,
        reduction_smem_budget_bytes=model.smem_capacity_bytes,
    )


def _launch_plans(code: str) -> list[dict[str, object]]:
    """The launch plans generated code declares (none: the generic lowering)."""
    marker = "._helion_cute_wrapper_plans = "
    line = next((line for line in code.splitlines() if marker in line), None)
    return [] if line is None else ast.literal_eval(line.split(marker, 1)[1])


def _worklist_plan(code: str) -> dict[str, object] | None:
    """The launch plan of a grouped tcgen05 worklist in generated code, or
    None where the code launches none (the generic lowering's)."""
    return next(
        (
            plan
            for plan in _launch_plans(code)
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        ),
        None,
    )


def _offsets(
    a: torch.Tensor, weights: torch.Tensor, ends: torch.Tensor
) -> torch.Tensor:
    """Row ``start + m`` of ``a`` against the weights of its group, the
    groups given by their offsets."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = ends[g]
        size = ends[g + 1] - ends[g]
        rows = start + m.index
        live = m.index < size
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(out, [rows, n], accum.to(out.dtype), extra_mask=live[:, None])
    return out


def _offsets_into(
    a: torch.Tensor, weights: torch.Tensor, ends: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_offsets`` storing into an argument, not into a tensor of its own."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = ends[g]
        size = ends[g + 1] - ends[g]
        rows = start + m.index
        live = m.index < size
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(out, [rows, n], accum.to(out.dtype), extra_mask=live[:, None])
    return out


def _offsets_in_place(
    a: torch.Tensor, weights: torch.Tensor, ends: torch.Tensor
) -> torch.Tensor:
    """``_offsets`` loading its rows from the tensor that it allocates and
    stores into: the kernel's own tensor is an operand of the product."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.zeros((a.size(0), a.size(1)), dtype=a.dtype, device=a.device)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = ends[g]
        size = ends[g + 1] - ends[g]
        rows = start + m.index
        live = m.index < size
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(out, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(out, [rows, n], accum.to(out.dtype), extra_mask=live[:, None])
    return out


def _offsets_over_its_layout(
    a: torch.Tensor, weights: torch.Tensor, ends: torch.Tensor
) -> torch.Tensor:
    """``_offsets`` over offsets that it copies into memory of its own, which
    it also stores into: the first elements of the copy are the offsets, and
    the output begins at the last of them."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    buffer = ends.clone()
    offsets = buffer[: weights.size(0) + 1]
    out = buffer[weights.size(0) :].view(a.dtype).reshape(a.size(0), weights.size(1))
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = offsets[g]
        size = offsets[g + 1] - offsets[g]
        rows = start + m.index
        live = m.index < size
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(out, [rows, n], accum.to(out.dtype), extra_mask=live[:, None])
    return out


def _split_sizes(
    a: torch.Tensor, weights: torch.Tensor, sizes: torch.Tensor
) -> torch.Tensor:
    """The same contraction, the groups given by their sizes."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = (
            torch.where(g > 0, sizes[0], 0)
            + torch.where(g > 1, sizes[1], 0)
            + torch.where(g > 2, sizes[2], 0)
        )
        size = sizes[g]
        rows = start + m.index
        live = m.index < size
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(out, [rows, n], accum.to(out.dtype), extra_mask=live[:, None])
    return out


def _host(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> torch.Tensor:
    """The same contraction over a host worklist: a row gives a group, its
    start, and the rows to load and to store."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        rows = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [rows, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
    return out


def _host_one_mask(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> torch.Tensor:
    """``_host`` with one mask for the load and the store, the form whose
    worklist needs no worklist config: the tcgen05 pipeline takes it under
    plain block sizes as well."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        local = m.index
        rows = start + local
        live = local < worklist[w, 2]
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(out, [rows, n], accum.to(out.dtype), extra_mask=live[:, None])
    return out


def _host_one_mask_into(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_host_one_mask`` storing into a tensor of its caller's: the kernel of
    the gap ``cute-segment-worklist-zero-fills-unloaded-rows`` in
    KNOWN_GAPS.md."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for work, m, n in hl.tile(
        [worklist.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        local = m.index
        rows = start + local
        live = local < worklist[w, 2]
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(out, [rows, n], accum.to(out.dtype), extra_mask=live[:, None])
    return out


_HOST_ROWS = [[group, 64 * group, 64, 64] for group in range(_GROUPS)]
# The table of that gap's reproducer: its second and its third record load
# fewer rows (48 and 32) than their extent of 64.
_PARTIAL_ROWS = [[2, 0, 64, 64], [0, 64, 48, 64], [3, 128, 32, 64], [1, 192, 64, 64]]
_FORMS = {
    "offsets": (_offsets, [0, 64, 128, 192, 256]),
    "split_sizes": (_split_sizes, [64, 64, 64, 64]),
    "host": (_host, _HOST_ROWS),
    "host_one_mask": (_host_one_mask, _HOST_ROWS),
}


def _operands(
    form: str, layout: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The activations, the weights and the layout of a form."""
    return (
        torch.empty((_ROWS, _K), dtype=torch.bfloat16),
        torch.empty((_GROUPS, _N, _K), dtype=torch.bfloat16),
        torch.tensor(_FORMS[form][1], dtype=layout),
    )


@functools.cache
def _bind_form(
    form: str, index: torch.dtype, layout: torch.dtype
) -> BoundKernel[torch.Tensor]:
    """The bind of one form with ``index`` row indices over a ``layout``
    tensor, made once for the tests that ask it."""
    function, _entries = _FORMS[form]
    kernel = helion.kernel(
        function, backend="cute", static_shapes=True, index_dtype=index
    )
    with _target(GB300):
        return kernel.bind(_operands(form, layout))


@functools.cache
def _bind_partial(columns: int) -> BoundKernel[torch.Tensor]:
    """The gap's kernel bound over its table of partial records, over weights
    of ``columns`` columns and an output of the caller's."""
    kernel = helion.kernel(
        _host_one_mask_into, backend="cute", static_shapes=True, index_dtype=_I32
    )
    operands = (
        torch.empty((_ROWS, _K), dtype=torch.bfloat16),
        torch.empty((_GROUPS, columns, _K), dtype=torch.bfloat16),
        torch.tensor(_PARTIAL_ROWS, dtype=_I32),
        torch.empty((_ROWS, columns), dtype=torch.bfloat16),
    )
    with _target(GB300):
        return kernel.bind(operands)


@functools.cache
def _bound(
    form: str, index: torch.dtype, layout: torch.dtype
) -> tuple[BoundKernel[torch.Tensor], str]:
    """That bind and the code of its default config, rendered once."""
    bound = _bind_form(form, index, layout)
    with _target(GB300):
        return bound, bound.to_code(bound.config_spec.default_config())


def _worklist_config() -> helion.Config:
    return helion.Config.from_dict(
        {
            "block_sizes": [256, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_grouped_mode": "worklist_nm",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 7,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_num_epi_warps": 4,
        }
    )


def _worklist_coordinates(bound: BoundKernel[torch.Tensor]) -> list[str]:
    """What only a grouped tcgen05 form brings to a bind beside its seeds: the
    fields of its search space, and the facts of its key that read the rows
    of a host worklist."""
    return [
        *(
            name
            for name in bound.config_spec._flat_fields()
            if name.startswith("tcgen05_grouped_")
        ),
        *(
            name
            for name in map(str, bound.env.runtime_input_specializations)
            if name.startswith("cute_tcgen05_grouped_worklist")
        ),
    ]


def _reads(bound: BoundKernel[torch.Tensor], form: str, layout: torch.dtype) -> bool:
    """The rule's answer for a layout of ``layout`` in a bind: for a host
    worklist with ``host_worklist``, and for a device layout with the facts
    that the pipeline hands the rule for the kernels of this module under a
    config that does not name the D shift
    (``test_the_pipeline_hands_the_rule_the_facts_of_its_plan`` holds that it
    does): a store into a tensor of the kernel's own and counts that fit
    int32."""
    with bound.env as env:
        if form.startswith("host"):
            return worklist_schedule_reads_layout(env, layout, host_worklist=True)
        return worklist_schedule_reads_layout(
            env, layout, stores_own_tensor=True, counts_fit_int32=True
        )


def _assert_worklist_default(
    form: str, index: torch.dtype, layout: torch.dtype
) -> None:
    bound, code = _bound(form, index, layout)
    assert bound.env.index_dtype is index
    assert _reads(bound, form, layout)
    default = bound.config_spec.default_config()
    assert default.config["tcgen05_grouped_mode"] == "worklist_nm"
    assert _worklist_coordinates(bound)
    plan = _worklist_plan(code)
    assert plan is not None and plan["orientation"] == "nm"


def test_a_bind_reads_the_device_model_it_is_made_under() -> None:
    """The bound kernel records the capability and the SM count of the model
    it was bound under, and under ``_target`` the helpers that the planner
    asks answer with that model's facts: the model of this module is a GB300
    in each."""
    require_cute_codegen()
    bound = _bind_form("offsets", _I32, _I32)
    spec = bound.config_spec
    assert spec.target_device_capability == GB300.capability
    assert spec._cute_tcgen05_config.device_sm_count == GB300.num_sm
    with _target(GB300):
        device = bound.env.device
        assert search_plan._cuda_num_sms_or_zero(device) == GB300.num_sm
        assert helion.runtime.get_num_sm(device) == GB300.num_sm
        capacity = GB300.smem_capacity_bytes
        assert capacity is not None
        assert target_facts.per_cta_smem_capacity_bytes(device) == capacity
        assert target_facts.per_cta_smem_budget_bytes(device) == (
            capacity - TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
        )
        assert thread_budget.shared_memory_budget_bytes() == capacity
        assert _hardware.get_hardware_info(device).compute_capability == "sm103"


# The cases are pairs of types of each form, not a product: a device layout
# (each of the two has its own scalar statements of a group's start and size)
# has its worklist under the four pairs here (these kernels meet the four
# conditions of the last one, an int32 layout under int64 row indices), a
# host worklist under the two with equal types (the form with one mask under
# one of them: its statements are the other form's but for the store's mask);
# the remaining pairs are among the binds below that the schedule does not
# read.
# Each of the eight device cases also renders the worklist config that a
# caller names: that its text is the default's is a fact of the bind (the
# default holds fields which the named config leaves to code generation), and
# one form or pair does not show it for another.
_DEVICE_READ = [
    ("offsets", _I32, _I32),
    ("offsets", _I32, _I64),
    ("offsets", _I64, _I64),
    ("offsets", _I64, _I32),
    ("split_sizes", _I32, _I32),
    ("split_sizes", _I32, _I64),
    ("split_sizes", _I64, _I64),
    ("split_sizes", _I64, _I32),
]
_HOST_READ = [
    ("host", _I32, _I32),
    ("host", _I64, _I64),
    ("host_one_mask", _I32, _I32),
]


@pytest.mark.parametrize(("form", "index", "layout"), _DEVICE_READ, ids=_case_id)
def test_a_device_layout_the_schedule_reads_is_the_default(
    form: str, index: torch.dtype, layout: torch.dtype
) -> None:
    """Over offsets or split sizes of the row indices' type, over int64 ones
    under int32 row indices and over int32 ones under int64 row indices, the
    kernel's default config is the worklist and renders its launch plan. A
    worklist config that a caller names (``_worklist_config``) renders the
    default's text here, although it names fewer fields than the default
    holds."""
    require_cute_codegen()
    _assert_worklist_default(form, index, layout)
    bound, code = _bound(form, index, layout)
    with _target(GB300):
        named = bound.config_spec.normalized_config(_worklist_config())
        assert bound.to_code(named) == code


@skipUnlessTcgen05RuntimeNPtx
@pytest.mark.parametrize(("form", "index", "layout"), _HOST_READ, ids=_case_id)
def test_a_host_worklist_of_the_row_indices_type_is_the_default(
    form: str, index: torch.dtype, layout: torch.dtype
) -> None:
    """A host worklist of the row indices' type is the kernel's default on the
    CuTe DSL release its runtime-N instruction is validated for (on another
    release the heuristic seeds no host worklist)."""
    require_cute_codegen()
    _assert_worklist_default(form, index, layout)


# The host cases: for a device layout the test above renders the config that
# a caller names and finds the default's text.
@pytest.mark.parametrize(("form", "index", "layout"), _HOST_READ, ids=_case_id)
def test_a_host_worklist_the_schedule_reads_renders_a_worklist_config(
    form: str, index: torch.dtype, layout: torch.dtype
) -> None:
    """A worklist config a caller names renders the worklist's launch plan
    for a host worklist that the schedule reads. Its text is not the
    default's: the config names a cluster of two M tiles."""
    require_cute_codegen()
    bound, default_code = _bound(form, index, layout)
    assert _reads(bound, form, layout)
    with _target(GB300):
        code = bound.to_code(bound.config_spec.normalized_config(_worklist_config()))
    assert code != default_code
    plan = _worklist_plan(code)
    assert plan is not None and plan["orientation"] == "nm"


_REWRITE_REFUSAL = "segment scalar scaffold replacement failed"


def _names_worklist(config: helion.Config) -> bool:
    return config.config.get("tcgen05_grouped_mode") is not None


def _assert_planned_and_refused(
    form: str, index: torch.dtype, layout: torch.dtype
) -> None:
    """The bind is planned as a worklist although the schedule does not read
    its layout: the rule says no, its seeds are worklists, its search space
    has a worklist's coordinates, its default config is the worklist's, and
    the schedule's rewrite refuses that default when it is compiled, and a
    worklist config that a caller names as well."""
    bound = _bind_form(form, index, layout)
    assert bound.env.index_dtype is index
    assert not _reads(bound, form, layout)
    with _target(GB300):
        spec = bound.config_spec
        assert spec.compiler_seed_configs
        assert all(map(_names_worklist, spec.compiler_seed_configs))
        assert _worklist_coordinates(bound)
        default = spec.default_config()
        assert default.config["tcgen05_grouped_mode"] == "worklist_nm"
        named = spec.normalized_config(_worklist_config())
        for config in (default, named):
            with pytest.raises(exc.BackendUnsupported, match=_REWRITE_REFUSAL):
                bound.to_code(config)


# The binds that the schedule does not read. For a device layout they are
# the ones under unsigned row indices, pairs of types of each form and not a
# product: a case differs from the others in the cast that the lowering
# writes ahead of the row index and the mask (``cutlass.Int64`` under uint64
# row indices, ``cutlass.Uint32`` under uint32 ones), in whether the
# schedule's rewrite is shown the two statements at all (it is for an int64
# device layout, and refuses the cast's name), or in the form whose
# statements they are. (An int32 layout under int64 row indices that misses
# one of the cast's four conditions has a test of its own below.)
# Each case compiles its default and the worklist config that a caller names:
# the rewrite refuses a config when it is compiled, the two differ in the
# fields they hold, and a case differs from the others in its cast.
_DEVICE_REFUSED = [
    ("offsets", torch.uint64, _I64),
    ("offsets", torch.uint32, _I64),
    ("offsets", torch.uint32, _I32),
    ("split_sizes", torch.uint32, _I64),
]
# For a host worklist, twelve cases: each of its two forms under every pair of
# unlike types. The pair decides the cast: ``cutlass.Int32`` of the int64
# table that ``torch.tensor`` makes, under the default row indices;
# ``cutlass.Int64`` of an int32 table under 64-bit row indices, and of an
# int64 table under uint64 ones, where it converts nothing; ``cutlass.Uint32``
# of either table. The form decides the statements behind the cast: a mask of
# its own for the store, or the load's.
_UNLIKE_PAIRS = [
    (_I32, _I64),
    (_I64, _I32),
    (torch.uint64, _I32),
    (torch.uint64, _I64),
    (torch.uint32, _I32),
    (torch.uint32, _I64),
]
_HOST_REFUSED = [
    (form, *pair) for form in ("host", "host_one_mask") for pair in _UNLIKE_PAIRS
]


@pytest.mark.parametrize(("form", "index", "layout"), _DEVICE_REFUSED, ids=_case_id)
def test_a_device_layout_the_schedule_refuses_is_planned_and_refused(
    form: str, index: torch.dtype, layout: torch.dtype
) -> None:
    """A kernel whose offsets or split sizes the schedule does not read is
    planned as a worklist all the same: its seeds are worklists, its default
    is the worklist's, and the schedule's rewrite refuses that default and
    the worklist config a caller names, each when it is compiled
    (KNOWN_GAPS.md, ``grouped-worklist-refused-by-its-layout-type``)."""
    require_cute_codegen()
    _assert_planned_and_refused(form, index, layout)


@skipUnlessTcgen05RuntimeNPtx
@pytest.mark.parametrize(("form", "index", "layout"), _HOST_REFUSED, ids=_case_id)
def test_a_host_worklist_the_schedule_refuses_is_planned_and_refused(
    form: str, index: torch.dtype, layout: torch.dtype
) -> None:
    """A host worklist of another type than the row indices is planned and
    refused as the device layouts are, its default and the worklist config a
    caller names, each: on the CuTe DSL release that the runtime-N
    instruction is validated for (on another release the heuristic seeds no
    host worklist)."""
    require_cute_codegen()
    _assert_planned_and_refused(form, index, layout)


def _assert_cast_text(code: str, offsets: str = "ends") -> None:
    """Generated code is a worklist's with the ``cutlass.Int64`` cast taken:
    its launch plan under 64-bit row indices, with a group search that reads
    the offsets (the argument ``offsets``) in their int32."""
    assert _worklist_plan(code) is not None
    assert "._helion_cute_index_bits = 64" in code
    assert f"tcgen05_grouped_raw_start = cutlass.Int32(({offsets}.iterator + " in code


def _assert_refused(bound: BoundKernel[torch.Tensor], config: helion.Config) -> None:
    with pytest.raises(exc.BackendUnsupported, match=_REWRITE_REFUSAL):
        bound.to_code(config)


def test_an_int32_layout_under_int64_rows_is_read_under_four_conditions() -> None:
    """The schedule takes the ``cutlass.Int64`` cast of an int32 layout under
    int64 row indices where four things hold together; with one of them off,
    alone, the kernel keeps the refusal (KNOWN_GAPS.md,
    ``grouped-worklist-refused-by-its-layout-type``), or, where it writes the
    storage of its worklist's records, has no worklist.

    The worklist stores into a tensor that the kernel allocates and that is
    proved apart from the bind's inputs, from the product's two operands and
    from the layout. ``_offsets_into`` stores into an argument and
    ``_offsets_in_place`` into a tensor of its own that it also loads its
    rows from: each is planned as a worklist, and its default is refused.
    ``_offsets_over_its_layout`` stores into the memory that it has copied
    its offsets into: a kernel that writes the storage of its worklist's
    records is planned no worklist (``_kernel_writes_tensor``), and its
    default renders without one. The cast asks the same of its own
    account: with that line of the plan switched off the kernel is planned
    as a worklist and its default is refused, the store apart from the
    inputs and the operands and not from the layout (the two answers of
    ``_worklist_stores_own_tensor``; the pipeline asks the second).

    The config does not name ``tcgen05_grouped_d_shift``: a config with the
    shift is refused by the rewrite (the shift's own conditions refuse with
    another exception), and the same config without it renders the worklist.
    Nor does it name full coverage, which has a test of its own below.

    The worklist counts in int32 all that it counts in that type
    (``_worklist_counts_fit_int32``, which has a test of its own below): a
    bind whose counts do not fit, which the helper is made to say here for
    that one bind, keeps the refusal. No bind of this module has such counts
    by itself: a contiguous bfloat16 source of ``2**31`` rows takes 4 GiB a
    column."""
    require_cute_codegen()
    _bound_kernel, code = _bound("offsets", _I64, _I32)
    _assert_cast_text(code)
    kernel = helion.kernel(
        _offsets, backend="cute", static_shapes=True, index_dtype=_I64
    )
    operands = _operands("offsets", _I32)
    with _target(GB300):
        # The store goes into an argument, or into an operand of the product.
        out = torch.empty((_ROWS, _N), dtype=torch.bfloat16)
        for function, arguments in (
            (_offsets_into, (*operands, out)),
            (_offsets_in_place, operands),
        ):
            stored = helion.kernel(
                function, backend="cute", static_shapes=True, index_dtype=_I64
            ).bind(arguments)
            default = stored.config_spec.default_config()
            assert default.config["tcgen05_grouped_mode"] == "worklist_nm"
            _assert_refused(stored, default)
        # The store goes into the memory that holds the offsets: no worklist
        # is planned, and the default renders without one.
        layout = torch.zeros(_GROUPS + _ROWS * _N // 2, dtype=_I32)
        over_its_layout = helion.kernel(
            _offsets_over_its_layout,
            backend="cute",
            static_shapes=True,
            index_dtype=_I64,
            ignore_warnings=[exc.TensorOperationInWrapper],
        )
        unplanned = over_its_layout.bind((*operands[:2], layout))
        spec = unplanned.config_spec
        assert not spec.compiler_seed_configs
        default = spec.default_config()
        assert not _names_worklist(default)
        assert _worklist_plan(unplanned.to_code(default)) is None
        # With that line of the plan switched off, the cast's own question.
        answers = []
        stores_own_tensor = cute_mma._worklist_stores_own_tensor

        def asked(env: object, proof: object, **facts: bool) -> bool:
            answers.append(
                (
                    stores_own_tensor(env, proof),
                    stores_own_tensor(env, proof, apart_from_layout=True),
                    facts,
                )
            )
            return stores_own_tensor(env, proof, **facts)

        with (
            patch.object(cute_mma, "_kernel_writes_tensor", return_value=False),
            patch.object(cute_mma, "_worklist_stores_own_tensor", asked),
        ):
            over_layout = helion.kernel(
                _offsets_over_its_layout,
                backend="cute",
                static_shapes=True,
                index_dtype=_I64,
                ignore_warnings=[exc.TensorOperationInWrapper],
            ).bind((*operands[:2], layout))
            default = over_layout.config_spec.default_config()
            assert default.config["tcgen05_grouped_mode"] == "worklist_nm"
            _assert_refused(over_layout, default)
        assert (True, False, {"apart_from_layout": True}) in answers
        assert all(own and not apart for own, apart, _facts in answers)
        # The config names the D shift.
        named = grouped_d_shift_config("nm")
        unnamed = helion.Config.from_dict(
            {
                key: value
                for key, value in named.config.items()
                if key != "tcgen05_grouped_d_shift"
            }
        )
        shifted = kernel.bind(grouped_d_shift_args("offsets", _I32))
        _assert_refused(shifted, shifted.config_spec.normalized_config(named))
        _assert_cast_text(
            shifted.to_code(shifted.config_spec.normalized_config(unnamed))
        )
        # The worklist's counts do not fit int32.
        with patch.object(cute_mma, "_worklist_counts_fit_int32", return_value=False):
            over = kernel.bind(operands)
            default = over.config_spec.default_config()
            assert default.config["tcgen05_grouped_mode"] == "worklist_nm"
            _assert_refused(over, default)


_JAGGED_ROWS = 640
_ROW_UNION_KEY = "tcgen05_grouped_dense_row_union"


@functools.cache
def _jagged(index: torch.dtype) -> BoundKernel[torch.Tensor]:
    """``grouped_gemm_jagged`` of ``examples/grouped_gemm.py`` as the example
    declares it, without static shapes, under ``index`` row indices: 640 rows
    in four groups by int32 offsets, weights that the groups share. Bound for
    a B200, the device that a dense row union is offered on."""
    kernel = helion.kernel(
        import_example("grouped_gemm").grouped_gemm_jagged.fn,
        backend="cute",
        static_shapes=False,
        index_dtype=index,
        cute_segmented_matmul_tiling=True,
    )
    with _target(B200):
        return kernel.bind(
            (
                torch.empty((_JAGGED_ROWS, _K), dtype=torch.bfloat16),
                torch.empty((_K, _N), dtype=torch.bfloat16),
                torch.arange(_GROUPS + 1, dtype=_I32) * (_JAGGED_ROWS // _GROUPS),
            )
        )


def _row_union_config(bound: BoundKernel[torch.Tensor]) -> helion.Config:
    """The config of a dense row union: the witness that the bind's coverage
    group of the row union's key carries, with the key set."""
    group = next(
        group
        for group in bound.config_spec.compiler_coverage_groups
        if group.key == _ROW_UNION_KEY
    )
    config = helion.Config.from_dict(dict(group.witnesses[0].carrier.config))
    config.config[_ROW_UNION_KEY] = True
    return config


def _row_union_intervals(code: str) -> list[str]:
    """The statements of a dense row union that read the offsets and clip a
    group's interval of rows, as generated code has them."""
    return [
        line.strip()
        for line in code.splitlines()
        if line.strip().startswith(
            (
                "for row_union_group in ",
                "row_union_raw_",
                "row_union_extent",
                "row_union_start",
                "row_union_length",
                "row_union_ends",
            )
        )
    ]


def test_the_example_as_declared_compiles_under_int64_rows() -> None:
    """``grouped_gemm_jagged`` as the example declares it has the row count
    of its source as a symbol at the bind, and the cast is taken for the
    count that the text is compiled for. Under int64 row indices over its
    int32 offsets the first worklist seed of the bind renders the worklist
    with the cast, for the 640 rows of the bind, and the rule is asked the
    scheduler's bound for that count. And the dense row union renders: it
    creates no group scheduler, so the scheduler's bound is not asked for it,
    and it reads the offsets and clips the groups' intervals in the
    statements that it has under int32 row indices."""
    require_cute_codegen()
    bound = _jagged(_I64)
    source = bound.fake_args[0]
    assert isinstance(source, torch.Tensor)
    assert isinstance(source.size(0), torch.SymInt)
    rule = cute_mma.worklist_schedule_reads_layout
    counts = cute_mma._worklist_counts_fit_int32
    facts = {
        "stores_own_tensor": True,
        "names_d_shift": False,
        "names_full_coverage": False,
        "counts_fit_int32": True,
    }
    with _target(B200):
        seed = next(
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if _names_worklist(seed)
        )
        with patch.object(
            cute_mma, "_worklist_counts_fit_int32", wraps=counts
        ) as counted:
            code = bound.to_code(seed)
        _assert_cast_text(code, offsets="group_offsets")
        plan = _worklist_plan(code)
        assert plan is not None and plan["m_size"] == _JAGGED_ROWS
        assert counted.call_args_list
        for call in counted.call_args_list:
            assert call.args == (_GROUPS, _JAGGED_ROWS, _N)
        with (
            patch.object(
                cute_mma, "worklist_schedule_reads_layout", wraps=rule
            ) as asked,
            patch.object(
                cute_mma, "_worklist_counts_fit_int32", wraps=counts
            ) as counted,
        ):
            union = bound.to_code(_row_union_config(bound))
        assert asked.call_args_list and not counted.call_args_list
        for call in asked.call_args_list:
            assert call.args[1] is _I32 and call.kwargs == facts
        assert _worklist_plan(union) is None
        assert "StaticPersistentGroupTileScheduler" not in union
        narrow = _jagged(_I32)
        intervals = _row_union_intervals(union)
        assert f"cutlass.Int32({_JAGGED_ROWS})" in " ".join(intervals)
        assert intervals == _row_union_intervals(
            narrow.to_code(_row_union_config(narrow))
        )


@pytest.mark.parametrize(
    "mode",
    [TCGEN05_GROUPED_FULL_COVERAGE_DENSE, TCGEN05_GROUPED_FULL_COVERAGE_DENSE_LOCAL],
)
def test_a_config_that_names_full_coverage_keeps_the_refusal(mode: str) -> None:
    """Full coverage (``tcgen05_grouped_full_coverage`` of ``fixed_tma_dense``
    or ``fixed_tma_dense_local``, which a B200 is offered) has a prologue and
    a store of its own, and the cast does not take it. Over the example's
    int32 offsets under int64 row indices a config that names it is refused
    by the rewrite, the rule having been handed that the config names it and
    every other fact of the cast; the same config renders its full coverage
    under int32 row indices, where the schedule reads the layout without a
    cast."""
    require_cute_codegen()
    config = _tcgen05_grouped_worklist_config(
        32, 64, 2, 240, runtime_direct=False, l2_swizzle_size=1
    )
    config.config[TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY] = mode
    rule = cute_mma.worklist_schedule_reads_layout
    with _target(B200):
        narrow = _jagged(_I32)
        code = narrow.to_code(narrow.config_spec.normalized_config(config))
        assert "tcgen05_grouped_full_coverage" in code
        wide = _jagged(_I64)
        with patch.object(
            cute_mma, "worklist_schedule_reads_layout", wraps=rule
        ) as asked:
            _assert_refused(wide, wide.config_spec.normalized_config(config))
        assert asked.call_args_list
        for call in asked.call_args_list:
            assert call.args[1] is _I32
            assert call.kwargs == {
                "stores_own_tensor": True,
                "names_d_shift": False,
                "names_full_coverage": True,
                "counts_fit_int32": True,
            }


def _for_rows(code: str, rows: int) -> str:
    """Generated code of a bind of this module's forms with ``rows`` as the
    row count of its source: the text with that count in place of the
    bind's, in each of the two integer types that the prologue writes it
    in."""
    assert f"cutlass.Int32({_ROWS})" in code
    return re.sub(rf"cutlass\.Int(32|64)\({_ROWS}\)", rf"cutlass.Int\1({rows})", code)


def _int32_tiles(extent: int, tile: int) -> int:
    """``(extent + tile - 1) // tile`` in int32: the tiles of a group on one
    axis as the scheduler of the CuTe DSL counts them
    (``StaticPersistentGroupTileScheduler._get_cluster_tile_count_mn``). The
    sum wraps where the device's does."""
    total = torch.tensor(extent, dtype=_I32) + torch.tensor(tile - 1, dtype=_I32)
    return int(torch.div(total, tile, rounding_mode="floor"))


def test_the_counts_of_a_worklist_fit_int32_as_its_scheduler_counts_them() -> None:
    """``_worklist_counts_fit_int32`` holds a worklist over an int32 layout to
    what its scheduler counts in int32: a group's rows and the columns, each
    rounded up to its tile, the product of the two counts, and the sum of the
    products over the groups, each group holding at most every row.

    The rounding, with a row tile of 224: ``2**31 - 224`` rows fit, and one
    row more does not. The tile is the config's, so the bound is: the same
    rows under a row tile of 256 do not fit. The prologue of the offsets
    kernel, run on the host
    with the row count of its text at that bound, stores the bound as the
    rows of a group that holds every row, and the scheduler's expression
    counts that group's tiles right in int32. For one row more, and for
    ``2**31 - 1`` rows, which the prologue's own int32 literal still holds,
    the expression's sum wraps and the count is negative.

    The product: 64 groups of 2**17 row tiles and 2**8 column tiles are
    2**31 tiles, one more than int32 holds, and 63 such groups fit. No rows,
    no groups and no columns fit nothing."""
    require_cute_codegen()
    fits = cute_mma._worklist_counts_fit_int32
    tile = 224
    most = 2**31 - tile
    assert fits(_GROUPS, most, _N, row_tile=tile, column_tile=256)
    assert not fits(_GROUPS, most + 1, _N, row_tile=tile, column_tile=256)
    assert not fits(_GROUPS, most, _N, row_tile=256, column_tile=256)
    _kernel, code = _bound("offsets", _I64, _I32)
    whole = torch.tensor([0, most, most, most, most], dtype=_I32)
    table = device_layout_table(_for_rows(code, most), "ends", whole)
    assert table == [(0, most), (most, 0), (most, 0), (most, 0)]
    assert _int32_tiles(most, tile) == -(-most // tile)
    for more in (most + 1, 2**31 - 1):
        assert _int32_tiles(more, tile) < 0
    assert not fits(64, 2**20, 2**15, row_tile=8, column_tile=128)
    assert fits(63, 2**20, 2**15, row_tile=8, column_tile=128)
    for groups, source_rows, columns in ((_GROUPS, 0, _N), (0, _ROWS, _N), (1, 1, 0)):
        assert not fits(groups, source_rows, columns, row_tile=tile, column_tile=256)


def test_the_rule_asks_every_condition_of_the_cast() -> None:
    """The rule's answers by the facts it is given, under int64 and under
    int32 row indices. A device layout of int32 under int64 row indices is
    read where the four facts of its cast hold, and with any one of them
    off it is not. A pair that the schedule reads without a condition (equal
    types; an int64 device layout under int32 row indices) is read whatever
    the facts. A host table of the other signed width is read under no
    facts, and under unsigned row indices neither a device layout nor a host
    table is."""
    require_cute_codegen()
    device = {
        "stores_own_tensor": True,
        "names_d_shift": False,
        "names_full_coverage": False,
        "counts_fit_int32": True,
    }
    for index in (torch.uint64, torch.uint32):
        with _bind_form("offsets", index, _I64).env as env:
            for layout in (_I32, _I64):
                assert not worklist_schedule_reads_layout(env, layout, **device)
                assert not worklist_schedule_reads_layout(
                    env, layout, host_worklist=True, **device
                )
    for index, other in ((_I64, _I32), (_I32, _I64)):
        bound, _code = _bound("offsets", index, index)
        with bound.env as env:
            assert worklist_schedule_reads_layout(env, index)
            assert worklist_schedule_reads_layout(env, index, host_worklist=True)
            assert not worklist_schedule_reads_layout(
                env, other, host_worklist=True, **device
            )
            if index is _I32:
                assert worklist_schedule_reads_layout(env, other)
                continue
            assert worklist_schedule_reads_layout(env, other, **device)
            assert not worklist_schedule_reads_layout(env, other)
            for fact, value in device.items():
                assert not worklist_schedule_reads_layout(
                    env, other, **{**device, fact: not value}
                )


_SCHEDULER_TILES = re.compile(
    r"\((\d+), (\d+), \d+\), cutlass\.utils\.create_initial_search_state\(\), (\d+), "
)


def test_the_pipeline_hands_the_rule_the_facts_of_its_plan() -> None:
    """What the pipeline gives the rule when it compiles a worklist config
    over int32 offsets under int64 row indices: the store's fact, the
    shift's and full coverage's, and the counts of the plan's own groups,
    rows and columns by the
    cluster tile that the text creates its scheduler with. An N,M worklist
    counts the columns on the scheduler's first axis and the rows on its
    second, and a worklist of the other orientation (the first seed of the
    bind that is one) the rows on the first."""
    require_cute_codegen()
    rule = cute_mma.worklist_schedule_reads_layout
    counts = cute_mma._worklist_counts_fit_int32
    with _target(GB300):
        bound = helion.kernel(
            _offsets, backend="cute", static_shapes=True, index_dtype=_I64
        ).bind(_operands("offsets", _I32))
        with (
            patch.object(
                cute_mma, "worklist_schedule_reads_layout", wraps=rule
            ) as asked,
            patch.object(
                cute_mma, "_worklist_counts_fit_int32", wraps=counts
            ) as counted,
        ):
            code = bound.to_code(
                bound.config_spec.normalized_config(_worklist_config())
            )
        assert asked.call_args_list
        for call in asked.call_args_list:
            assert call.args[1] is _I32
            assert call.kwargs == {
                "stores_own_tensor": True,
                "names_d_shift": False,
                "names_full_coverage": False,
                "counts_fit_int32": True,
            }
        (created,) = set(_SCHEDULER_TILES.findall(code))
        column_tile, row_tile, groups = map(int, created)
        assert groups == _GROUPS
        assert counted.call_args_list
        for call in counted.call_args_list:
            assert call.args == (_GROUPS, _ROWS, _N)
            assert call.kwargs == {"row_tile": row_tile, "column_tile": column_tile}
        # A worklist of the other orientation counts the rows on the
        # scheduler's first axis: the first seed of the bind that is one.
        seed = next(
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("tcgen05_grouped_worklist_orientation") == "mn"
        )
        with patch.object(
            cute_mma, "_worklist_counts_fit_int32", wraps=counts
        ) as counted:
            code = bound.to_code(seed)
        plan = _worklist_plan(code)
        assert plan is not None and plan.get("orientation") != "nm"
        _assert_cast_text(code)
        (created,) = set(_SCHEDULER_TILES.findall(code))
        row_tile, column_tile, groups = map(int, created)
        assert groups == _GROUPS
        assert counted.call_args_list
        for call in counted.call_args_list:
            assert call.args == (_GROUPS, _ROWS, _N)
            assert call.kwargs == {"row_tile": row_tile, "column_tile": column_tile}


# Layouts of the 256 rows of ``_operands`` over its four groups, by form:
# the entries of the layout and, for every group, the first row and the rows
# that the worklist reads, which are the rows of the source among the rows
# that the kernel's source names. Rows of the source alone in the first three
# (an empty group, a group of one row and ragged ones in the second); a start
# in front of row 0 in the fourth (for split sizes: a size below zero, which
# starts the next group there); rows behind the last row in the fifth.
_LAYOUTS = {
    "offsets": {
        "four groups of 64 rows": (
            [0, 64, 128, 192, 256],
            [(0, 64), (64, 64), (128, 64), (192, 64)],
        ),
        "an empty group, one row and two ragged groups": (
            [0, 0, 1, 129, 256],
            [(0, 0), (0, 1), (1, 128), (129, 127)],
        ),
        "one group of every row": (
            [0, 256, 256, 256, 256],
            [(0, 256), (256, 0), (256, 0), (256, 0)],
        ),
        "a start in front of row 0": (
            [-50, 60, 60, 200, 250],
            [(0, 60), (60, 0), (60, 140), (200, 50)],
        ),
        "rows behind the last row": (
            [0, 100, 100, 300, 300],
            [(0, 100), (100, 0), (100, 156), (256, 0)],
        ),
    },
    "split_sizes": {
        "four groups of 64 rows": (
            [64, 64, 64, 64],
            [(0, 64), (64, 64), (128, 64), (192, 64)],
        ),
        "an empty group, one row and two ragged groups": (
            [0, 1, 128, 127],
            [(0, 0), (0, 1), (1, 128), (129, 127)],
        ),
        "one group of every row": (
            [256, 0, 0, 0],
            [(0, 256), (256, 0), (256, 0), (256, 0)],
        ),
        "a start in front of row 0": (
            [-50, 110, 140, 50],
            [(0, 0), (0, 60), (60, 140), (200, 50)],
        ),
        "rows behind the last row": (
            [100, 0, 200, 50],
            [(0, 100), (100, 0), (100, 156), (256, 0)],
        ),
    },
}
_LAYOUT_ARGUMENT = {"offsets": "ends", "split_sizes": "sizes"}


@pytest.mark.parametrize("form", ["offsets", "split_sizes"])
def test_the_prologue_of_the_cast_fills_the_table_of_the_equal_types(form: str) -> None:
    """The prologue of a worklist over an int32 layout under int64 row
    indices, run on the host on integers that wrap as the device's do
    (``helion._testing.cute_device_layout``), fills the table of each group's
    first row and rows that the prologues of the two pairs of equal types
    fill, for every layout of ``_LAYOUTS``: the rows of the source that the
    kernel's source names."""
    require_cute_codegen()
    for entries, expected in _LAYOUTS[form].values():
        tables = [
            device_layout_table(
                _bound(form, index, layout)[1],
                _LAYOUT_ARGUMENT[form],
                torch.tensor(entries, dtype=layout),
            )
            for index, layout in ((_I64, _I32), (_I64, _I64), (_I32, _I32))
        ]
        assert tables == [expected] * 3, (entries, tables)


# A source of ``2**30 + 1`` rows, and for each form a layout whose second
# group starts at the source's last row and has ``2**30`` rows by the
# source's arithmetic in the layout's int32: the split sizes say so, and the
# difference of the two offsets wraps to it. The start plus those rows is
# ``2**31``, which int32 does not hold.
_TALL_ROWS = 2**30 + 1
_TALL_LAYOUTS = {
    "offsets": [0, 2**30, -(2**31), -(2**31), -(2**31)],
    "split_sizes": [2**30, 2**30, 0, 0],
}


@pytest.mark.parametrize("form", ["offsets", "split_sizes"])
def test_the_prologue_of_the_cast_forms_a_groups_end_in_int64(form: str) -> None:
    """Under int64 row indices the source adds a row index to a group's start
    in int64, so the second group of ``_TALL_LAYOUTS`` names the last row of
    a source of ``_TALL_ROWS`` rows. The prologue over the int32 layout
    forms that group's end in int64 and fills the table with the one row.
    The prologue of the pair of int32 types forms the end in int32, where it
    wraps below zero, and gives the group no row.

    Each text is its bind's with that row count in place of its own, run on
    the host on integers that wrap as the device's do: no bind of this
    module has such a source (a contiguous bfloat16 one of that many rows
    takes 2 GiB a column), and none under int32 row indices can have one.
    The groups behind the second start where the source's int32 sum or
    entry lies, below row 0, and have no rows."""
    require_cute_codegen()
    tables = [
        device_layout_table(
            _for_rows(_bound(form, index, _I32)[1], _TALL_ROWS),
            _LAYOUT_ARGUMENT[form],
            torch.tensor(_TALL_LAYOUTS[form], dtype=_I32),
        )
        for index in (_I64, _I32)
    ]
    assert tables == [
        [(0, 2**30), (2**30, 1), (0, 0), (0, 0)],
        [(0, 2**30), (2**30, 0), (0, 0), (0, 0)],
    ]


def test_the_rule_reads_no_layout_of_a_third_type() -> None:
    """The rule answers by the two types, whoever asks: of a layout that is
    neither int32 nor int64 it says no, for a device layout and for a host
    worklist, under int32 row indices, which read an int64 device layout, and
    under int64 ones. It says no as well where such a layout has the row
    indices' own type: a uint32 layout under uint32 row indices, a uint64 one
    under uint64 ones. The binds asked are over int32 and int64 offsets: the
    rule is asked about a type, whatever layout the bind has."""
    require_cute_codegen()
    for index in (_I32, _I64):
        bound = _bind_form("offsets", index, index)
        assert bound.env.index_dtype is index
        for layout in (torch.int16, torch.uint8):
            assert not _reads(bound, "offsets", layout)
            assert not _reads(bound, "host", layout)
    for index in (torch.uint32, torch.uint64):
        unsigned = _bind_form("offsets", index, _I64)
        assert unsigned.env.index_dtype is index
        assert not _reads(unsigned, "offsets", index)
        assert not _reads(unsigned, "host", index)


def test_the_rule_reads_a_narrower_index_type_as_int32_row_indices() -> None:
    """The row indices of a kernel whose index type is narrower than 32 bits
    are int32 (the backend's ``tile_index_dtype``), and the rule answers by
    them: over int32 offsets and over int64 ones, a worklist config a caller
    names renders the worklist. The bind is a small one: every tensor of it
    has to fit the index type."""
    require_cute_codegen()
    kernel = helion.kernel(
        _offsets, backend="cute", static_shapes=True, index_dtype=torch.int16
    )
    for layout in (_I32, _I64):
        operands = (
            torch.empty((128, 64), dtype=torch.bfloat16),
            torch.empty((2, 128, 64), dtype=torch.bfloat16),
            torch.tensor([0, 64, 128], dtype=layout),
        )
        with _target(GB300):
            bound = kernel.bind(operands)
            assert bound.env.index_dtype is torch.int16
            assert bound.env.backend.tile_index_dtype(torch.int16) == _I32
            assert _reads(bound, "offsets", layout)
            config = bound.config_spec.normalized_config(_worklist_config())
            plan = _worklist_plan(bound.to_code(config))
        assert plan is not None and plan["orientation"] == "nm"


# The select of a tile's loaded rows against zero, ahead of the tile's store.
_ZERO_SELECT = re.compile(
    r"cute\.where\(tcgen05_selected_valid_row_mask_\d+\.load\(\), "
    r"\w+\.load\(\), 0\.0\)"
)


@skipUnlessTcgen05RuntimeNPtx
def test_a_one_mask_host_worklist_stores_zero_beyond_the_loaded_rows() -> None:
    """Pins the gap ``cute-segment-worklist-zero-fills-unloaded-rows`` of
    KNOWN_GAPS.md, as far as generated code shows it, over the gap's own
    kernel and table: a store into the caller's output under the load's mask,
    and two records that load fewer rows than their extent. Over 256 columns
    the bind's default is the worklist, here with one destination map of the
    whole output, and its code selects zero for the rows of a tile at or
    beyond the tile's loaded rows and stores the tile whole, in one TMA
    store. The source stores the loaded rows alone."""
    require_cute_codegen()
    bound = _bind_partial(256)
    with _target(GB300):
        default = bound.config_spec.default_config()
        assert default.config["tcgen05_grouped_mode"] == "worklist_nm"
        code = bound.to_code(default)
    plan = _worklist_plan(code)
    assert plan is not None and plan.get("fixed_tensormaps") is True
    assert len(_ZERO_SELECT.findall(code)) == 1
    assert code.count("cute.copy(tcgen05_tma_store_atom, ") == 1


def test_a_one_mask_host_worklist_stores_zero_through_a_records_own_map() -> None:
    """The same gap, kernel and table where the worklist keeps a destination
    map for each record (KNOWN_GAPS.md,
    ``cute-segment-worklist-zero-fills-unloaded-rows``). Over weights of 96
    columns, no multiple of the MMA tile, the bind plans no worklist: its
    default and its seeds name none. A worklist config a caller names renders
    one whose launch plan has a destination map for each record and not the
    one map of the whole output. The record's map has
    ``tcgen05_grouped_problem_m`` rows, which the launch takes from the
    table's fourth column (KNOWN_GAPS.md names where; this test does not read
    the launcher), and the code selects zero for a tile's rows at or beyond
    its loaded rows ahead of the one TMA store of the tile, which goes through
    that map."""
    require_cute_codegen()
    bound = _bind_partial(96)
    with _target(GB300):
        spec = bound.config_spec
        assert not _names_worklist(spec.default_config())
        assert not any(map(_names_worklist, spec.compiler_seed_configs))
        code = bound.to_code(spec.normalized_config(_worklist_config()))
    plan = _worklist_plan(code)
    assert plan is not None and plan["orientation"] == "nm"
    assert plan.get("dynamic_d_tensormap") is True
    assert not plan.get("fixed_tensormaps")
    assert len(_ZERO_SELECT.findall(code)) == 1
    stores = [
        line
        for line in code.splitlines()
        if "cute.copy(tcgen05_tma_store_atom, " in line
    ]
    assert len(stores) == 1
    assert "tma_desc_ptr=tcgen05_grouped_d_tensormap_desc_ptr" in stores[0]
    assert (
        "cute.make_layout((tcgen05_grouped_problem_n, tcgen05_grouped_problem_m, "
        "cutlass.Int32(1))"
    ) in code


_COLLECTIVE_REFUSAL = (
    "statements beside a collective matmul read per-element tile coordinates"
)


def test_a_one_mask_host_worklist_is_refused_under_plain_block_sizes_too() -> None:
    """The host worklist with one mask is a tcgen05 pipeline under plain block
    sizes as well, through the same rewrite of its row index and its mask.
    Over a table of the row indices' type a plain tile renders that pipeline,
    with no worklist plan. Over an int64 table under int32 row indices the
    tile is refused, with another sentence than a worklist config; and where
    such a tile is the kernel's default (a table that gets no worklist seed),
    its default config does not compile."""
    require_cute_codegen()
    plain = helion.Config(block_sizes=[128, 64, 64])
    kernel = helion.kernel(
        _host_one_mask, backend="cute", static_shapes=True, index_dtype=_I32
    )
    # An instance whose table names two of the four groups: no worklist seed.
    small = (
        torch.empty((_ROWS, 16), dtype=torch.bfloat16),
        torch.empty((_GROUPS, 16, 16), dtype=torch.bfloat16),
    )
    rows = [[1, 0, 40, 0], [3, 40, 64, 0]]
    binds = {
        layout: _bind_form("host_one_mask", _I32, layout) for layout in (_I32, _I64)
    }
    with _target(GB300):
        for layout in (_I32, _I64):
            bound = binds[layout]
            tile = bound.config_spec.normalized_config(plain)
            unseeded = kernel.bind((*small, torch.tensor(rows, dtype=layout)))
            default = unseeded.config_spec.default_config()
            assert not _names_worklist(default)
            assert not any(
                map(_names_worklist, unseeded.config_spec.compiler_seed_configs)
            )
            if layout is _I32:
                for code in (bound.to_code(tile), unseeded.to_code(default)):
                    assert "nvgpu.tcgen05" in code
                    assert _worklist_plan(code) is None
                continue
            for refused, config in ((bound, tile), (unseeded, default)):
                with pytest.raises(exc.BackendUnsupported, match=_COLLECTIVE_REFUSAL):
                    refused.to_code(config)


# The device tests: the worklists and the row union that the cast of an
# int32 device layout compiles, launched and compared with PyTorch. A launch
# stores into a tensor that the kernel allocates; a captured graph keeps that
# tensor, so a replay shows the rows that no group stores: they hold what the
# test wrote there.
_UNSTORED = -4096.0


def _require_tcgen05_device() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family tcgen05")
    require_cute_codegen()


def _device_operands() -> tuple[torch.Tensor, torch.Tensor]:
    """Activations and weights of the forms' sizes on the device; the weights
    of two groups differ."""
    generator = torch.Generator(device=DEVICE).manual_seed(815)
    a = torch.randn((_ROWS, _K), generator=generator, device=DEVICE).bfloat16()
    weights = torch.randn((_GROUPS, _N, _K), generator=generator, device=DEVICE)
    weights.add_(torch.arange(_GROUPS, device=DEVICE)[:, None, None])
    return a, weights.bfloat16()


def _stored(
    a: torch.Tensor, weights: torch.Tensor, groups: list[tuple[int, int]]
) -> torch.Tensor:
    """What the kernel's source stores for ``groups``, the first row and the
    rows of each group in turn: the products of the group's rows with its
    weights, and ``_UNSTORED`` in the rows of no group."""
    expected = torch.full(
        (a.size(0), weights.size(1)), _UNSTORED, dtype=a.dtype, device=a.device
    )
    for group, (first, rows) in enumerate(groups):
        loaded = a[first : first + rows].float()
        expected[first : first + rows] = (loaded @ weights[group].float().T).to(a.dtype)
    return expected


def _replays_store(
    launch: Callable[[], torch.Tensor],
    cases: list[tuple[Callable[[], None], torch.Tensor]],
) -> None:
    """Capture ``launch`` in a graph and replay it for each case: its change
    of the layout, then the rows that the replay is to leave in the launch's
    output, which holds ``_UNSTORED`` before each replay."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = launch()
    for change, expected in cases:
        change()
        output.fill_(_UNSTORED)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.cuda
@pytest.mark.parametrize("form", ["offsets", "split_sizes"])
def test_the_cast_of_an_int32_device_layout_stores_what_torch_computes(
    form: str,
) -> None:
    """On the device, under int64 row indices over an int32 layout: the
    worklist that the cast compiles stores the products of each group's rows
    with its group's weights, as PyTorch computes them, and leaves the rows
    of no group as they were, for every layout of ``_LAYOUTS``: an empty
    group and a group of one row, a start in front of row 0, rows behind the
    last row. The worklist config that a caller names is launched, and the
    bind's default config where that is a worklist; each is launched once
    and then replayed from a captured graph after each change of the
    layout."""
    _require_tcgen05_device()
    a, weights = _device_operands()
    function, entries = _FORMS[form]
    layout = torch.tensor(entries, dtype=_I32, device=DEVICE)
    bound = helion.kernel(
        function,
        backend="cute",
        static_shapes=True,
        index_dtype=_I64,
        autotune_effort="none",
    ).bind((a, weights, layout))
    spec = bound.config_spec
    cases = [
        (
            lambda entries=entries: layout.copy_(layout.new_tensor(entries)),
            _stored(a, weights, table),
        )
        for entries, table in _LAYOUTS[form].values()
    ]
    launched = 0
    for config in (spec.normalized_config(_worklist_config()), spec.default_config()):
        code = bound.to_code(config)
        if _worklist_plan(code) is None:
            continue
        assert "._helion_cute_index_bits = 64" in code
        launched += 1
        worklist = bound.compile_config(config)
        layout.copy_(layout.new_tensor(entries))
        torch.testing.assert_close(
            worklist(a, weights, layout), cases[0][1], rtol=1e-2, atol=1e-2
        )
        _replays_store(lambda worklist=worklist: worklist(a, weights, layout), cases)
    assert launched


@pytest.mark.cuda
def test_the_cast_stores_what_torch_computes_for_the_example_as_declared() -> None:
    """On the device: ``grouped_gemm_jagged`` of ``examples/grouped_gemm.py``
    as the example declares it, without static shapes, under int64 row
    indices over int32 offsets. The row count of its bind is a symbol, and
    the cast is taken for the count that the text is compiled for. The
    worklist stores, for the rows of each group, the product of the source
    with the weights that the groups share, and leaves the other rows as
    they were: for an empty group and a group of one row, for groups that
    overlap and rows that no group holds, for a start in front of row 0 with
    an end behind the last row, and for no rows at all."""
    _require_tcgen05_device()
    generator = torch.Generator(device=DEVICE).manual_seed(836)
    rows, columns = 313, 352
    a = torch.randn((rows, _K), generator=generator, device=DEVICE).bfloat16()
    b = torch.randn((_K, columns), generator=generator, device=DEVICE).bfloat16()
    first = [0, 0, 1, 129, rows]
    offsets = torch.tensor(first, dtype=_I32, device=DEVICE)
    bound = helion.kernel(
        import_example("grouped_gemm").grouped_gemm_jagged.fn,
        backend="cute",
        static_shapes=False,
        index_dtype=_I64,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
    ).bind((a, b, offsets))
    source = bound.fake_args[0]
    assert isinstance(source, torch.Tensor)
    assert isinstance(source.size(0), torch.SymInt)
    config = bound.config_spec.normalized_config(_worklist_config())
    code = bound.to_code(config)
    plan = _worklist_plan(code)
    assert plan is not None and plan["shared_rhs"] is True
    assert "._helion_cute_index_bits = 64" in code
    worklist = bound.compile_config(config)
    product = (a.float() @ b.float()).bfloat16()

    def stored(routing: list[int]) -> torch.Tensor:
        expected = torch.full_like(product, _UNSTORED)
        for begin, end in itertools.pairwise(routing):
            first_row, behind = max(0, begin), min(rows, end)
            if behind > first_row:
                expected[first_row:behind] = product[first_row:behind]
        return expected

    torch.testing.assert_close(
        worklist(a, b, offsets), stored(first), rtol=1e-2, atol=1e-2
    )
    _replays_store(
        lambda: worklist(a, b, offsets),
        [
            (
                lambda routing=routing: offsets.copy_(offsets.new_tensor(routing)),
                stored(routing),
            )
            for routing in (
                first,
                [5, 171, 171, 9, 287],
                [-50, 363, 380, 380, 400],
                [7, 7, 7, 7, 7],
            )
        ],
    )


@pytest.mark.cuda
def test_the_cast_stores_what_torch_computes_for_a_dense_row_union() -> None:
    """On the device: the dense row union of ``grouped_gemm_jagged`` as the
    example declares it, under int64 row indices over int32 offsets. A B200
    offers it, so the test runs on a device of capability (10, 0) and is
    skipped on another. It stores, for the rows of each group, the product
    of the source with the weights that the groups share, and leaves the
    other rows as they were: for groups of equal sizes, for an empty group
    and a group of one row, for groups that overlap and rows that no group
    holds, for a start in front of row 0 with an end behind the last row,
    and for no rows at all."""
    _require_tcgen05_device()
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("a dense row union is offered on a B200")
    generator = torch.Generator(device=DEVICE).manual_seed(843)
    rows = _JAGGED_ROWS
    a = torch.randn((rows, _K), generator=generator, device=DEVICE).bfloat16()
    b = torch.randn((_K, _N), generator=generator, device=DEVICE).bfloat16()
    first = [0, 160, 320, 480, rows]
    offsets = torch.tensor(first, dtype=_I32, device=DEVICE)
    bound = helion.kernel(
        import_example("grouped_gemm").grouped_gemm_jagged.fn,
        backend="cute",
        static_shapes=False,
        index_dtype=_I64,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
    ).bind((a, b, offsets))
    config = _row_union_config(bound)
    code = bound.to_code(config)
    assert _worklist_plan(code) is None and "row_union_starts" in code
    union = bound.compile_config(config)
    product = (a.float() @ b.float()).bfloat16()

    def stored(routing: list[int]) -> torch.Tensor:
        expected = torch.full_like(product, _UNSTORED)
        for begin, end in itertools.pairwise(routing):
            first_row, behind = max(0, begin), min(rows, end)
            if behind > first_row:
                expected[first_row:behind] = product[first_row:behind]
        return expected

    torch.testing.assert_close(
        union(a, b, offsets), stored(first), rtol=1e-2, atol=1e-2
    )
    _replays_store(
        lambda: union(a, b, offsets),
        [
            (
                lambda routing=routing: offsets.copy_(offsets.new_tensor(routing)),
                stored(routing),
            )
            for routing in (
                first,
                [0, 0, 1, 129, rows],
                [5, 171, 171, 9, 600],
                [-50, 363, 380, 380, 700],
                [7, 7, 7, 7, 7],
            )
        ],
    )
