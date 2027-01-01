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
64-bit row indices by its ``index_dtype`` or when its input sizes or strides
require them. The hand-written kernels here are planned as worklists
even where the schedule cannot read the layout, unless they write the
storage of their records (``cute_mma._kernel_writes_tensor``). Normalized
int64 offsets under uint32 indices fail an earlier proof and get no
worklist (``test_normalized_uint32_worklist_admission``). For a kernel
planned as a worklist its seeds are worklists, its
default config is the worklist's where a worklist is the default, and each
is refused when it is compiled (KNOWN_GAPS.md,
``grouped-worklist-refused-by-its-layout-type``).

The second part of the module is about the proof that a plan needs before
it hands a kernel code in the type of its row indices: which binds hold
their trace's sizes and strides at every launch of their key, and whether
every tensor of such a bind lies within the reach of its row indices
(``cute_mma._index_reach_proven``, ``host_values.unheld_host_value``). No
plan asks it yet, so those tests read the answers of the bind itself: the
closed list that the host code is written in, construct by construct; the
arguments that the trace has as a launch reads them; the caller's two
facts in the bind's key; and the reach over the tensors.

All but the tests marked ``cuda`` render on the CPU, for the GB300 model (the
jagged example of ``examples/grouped_gemm.py`` for the B200 model, the device
that its dense row union is offered on). Each of their binds is
``kernel.bind`` under ``_target``, which models every fact the planner reads;
no fixture of this module models a device. The ``cuda`` tests launch the
worklists and the row union that the cast of an int32 device layout
compiles, and compare them with PyTorch."""

from __future__ import annotations

import ast
import contextlib
import functools
import itertools
import math  # noqa: F401  a kernel of ``_REFUSED``
import re
import textwrap
import types
from typing import TYPE_CHECKING
from typing import ContextManager
from typing import NamedTuple
from unittest.mock import patch

import pytest
import torch
from torch._dynamo.source import LocalSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.experimental.symbolic_shapes import StatelessSymbolicContext
from torch.utils._device import DeviceContext
from torch.utils._python_dispatch import TorchDispatchMode

import helion
from helion import _hardware
from helion import exc
from helion._compiler import output_code_utils
from helion._compiler._inductor.template_buffer import inductor_call_facts
from helion._compiler.backend import DeviceIRStage
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.compile_environment import tensor_input_sources
from helion._compiler.cute import cute_mma
from helion._compiler.cute import host_values
from helion._compiler.cute import ir_passes
from helion._compiler.cute import target_facts
from helion._compiler.cute import thread_budget
from helion._compiler.cute.atomic_output_promotions import (
    rewrite_cute_half_atomic_output_allocations,
)
from helion._compiler.cute.autotune.heuristics.cute import (
    _tcgen05_grouped_worklist_config,
)
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.cute_mma import _index_reach_limit
from helion._compiler.cute.cute_mma import _index_reach_proven
from helion._compiler.cute.cute_mma import worklist_schedule_reads_layout
from helion._compiler.cute.cutedsl_compat import tcgen05_runtime_n_ptx_compatible
from helion._compiler.cute.ir_passes import index_reach_is_asked
from helion._compiler.cute.state import cute_env_state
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
from helion._compiler.host_function import HostFunction
from helion._compiler.kernel_compiler import KernelCompiler
from helion._compiler.tensor_utils import call_modes_held
from helion._compiler.tensor_utils import host_modes_trusted
from helion._compiler.type_info import LiteralType
from helion._compiler.variable_origin import GlobalOrigin
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing import import_example
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessTcgen05RuntimeNPtx
from helion._testing.cute_codegen import RejectNativeCuda
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_device_layout import device_layout_table
from helion._testing.cute_grouped_gemm import grouped_d_shift_args
from helion._testing.cute_grouped_gemm import grouped_d_shift_config
from helion._testing.cute_source import function_from_ast
from helion.autotuner import PowerOfTwoFragment
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl
from helion.runtime.kernel import BoundKernel
from helion.runtime.kernel import OutputCodeOptions
from helion.runtime.kernel import _HostModesTrustedExtractor

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from helion.runtime.kernel import Kernel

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
    """``_host_one_mask`` storing into a tensor of its caller's."""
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
# The second and third records load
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


def _partial_config(bound: BoundKernel, columns: int) -> helion.Config:
    if columns == 256 and tcgen05_runtime_n_ptx_compatible():
        return bound.config_spec.default_config()
    # A per-record map. Choose a tile that divides all reserved lengths.
    config = _worklist_config()
    config.config["tcgen05_grouped_worklist_source_m_tile"] = 32
    return bound.config_spec.normalized_config(config)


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


def test_record_store_helper_preserves_unloaded_rows() -> None:
    """A 256-row source tile reaches the two-CTA diagnostic helper layout."""
    require_cute_codegen()
    kernel = helion.kernel(
        _host_one_mask_into, backend="cute", static_shapes=True, index_dtype=_I32
    )
    records = [[g, 256 * g, 128, 256] for g in range(_GROUPS)]
    operands = (
        torch.empty((_GROUPS * 256, _K), dtype=torch.bfloat16),
        torch.empty((_GROUPS, 256, _K), dtype=torch.bfloat16),
        torch.tensor(records, dtype=_I32),
        torch.empty((_GROUPS * 256, 256), dtype=torch.bfloat16),
    )
    config = _worklist_config()
    config.config.update(
        tcgen05_ab_stages=3,
        tcgen05_grouped_worklist_source_m_tile=256,
        tcgen05_epilogue_layout="module_helper_store_tail",
    )
    with _target(GB300):
        code = kernel.bind(operands).to_code(config)
    (branch,) = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "tcgen05_grouped_valid_m == cutlass.Int32(256)"
    ]
    assert code.count("cute.copy(tcgen05_tma_store_atom, ") == 1
    assert "cute.copy(tcgen05_tma_store_atom, " in ast.unparse(
        ast.Module(body=branch.body, type_ignores=[])
    )
    tail = ast.unparse(branch.orelse[-1])
    assert "tcgen05_record_coord[1] < tcgen05_grouped_valid_m" in tail
    assert "out[tcgen05_record_row, tcgen05_record_col] =" in tail


@pytest.mark.parametrize(
    "columns,index",
    [
        (256, _I32),
        (256, _I64),
        (96, _I64),
        (192, _I32),
    ],
)
def test_record_stores_only_loaded_rows(columns: int, index: torch.dtype) -> None:
    """Execute the generated tail stores with the lanes' (N, M) coordinates.
    The table includes a partial tile and a completely unloaded tile."""
    require_cute_codegen()
    kernel = helion.kernel(
        _host_one_mask_into, backend="cute", static_shapes=True, index_dtype=index
    )
    operands = (
        torch.empty((_ROWS, _K), dtype=torch.bfloat16),
        torch.empty((_GROUPS, columns, _K), dtype=torch.bfloat16),
        torch.tensor(_PARTIAL_ROWS, dtype=index),
        torch.empty((_ROWS, columns), dtype=torch.bfloat16),
    )
    with _target(GB300):
        bound = kernel.bind(operands)
        if columns == 96:
            spec = bound.config_spec
            assert not _names_worklist(spec.default_config())
            assert not any(map(_names_worklist, spec.compiler_seed_configs))
        code = bound.to_code(_partial_config(bound, columns))
    plan = _worklist_plan(code)
    assert plan is not None and plan["orientation"] == "nm"
    assert plan["source_m_tile"] == 32
    if columns == 256:
        assert plan.get("fixed_tensormaps") is True
        if tcgen05_runtime_n_ptx_compatible():
            assert plan["scheduler_mode"] == "runtime_direct"
    else:
        assert plan.get("dynamic_d_tensormap") is True
        assert "tma_desc_ptr=tcgen05_grouped_d_tensormap_desc_ptr" in code
    assert "tcgen05_selected_valid_row_mask" not in code
    assert code.count("cute.copy(tcgen05_tma_store_atom, ") == 1
    (branch,) = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "tcgen05_grouped_valid_m == cutlass.Int32(32)"
    ]
    assert "cute.copy(tcgen05_tma_store_atom, " in ast.unparse(
        ast.Module(body=branch.body, type_ignores=[])
    )
    loop = branch.orelse[-1]
    assert isinstance(loop, ast.For)
    tail = compile(ast.Module(body=[loop], type_ignores=[]), "<tail>", "exec")
    width = plan["bm"]
    assert isinstance(width, int)
    coords = list(itertools.product(range(width), range(32)))
    stores: dict[tuple[int, int], int] = {}
    for _, start, loaded, reserved in _PARTIAL_ROWS:
        for m in range(reserved // 32):
            valid = max(0, min(loaded - 32 * m, 32))
            if valid == 32:
                continue
            for n in range(helion.cdiv(columns, width)):
                exec(
                    tail,
                    {
                        "cutlass": types.SimpleNamespace(
                            Int64=int, range_constexpr=range
                        ),
                        "cute": types.SimpleNamespace(size=len),
                        "tcgen05_tRS_cC_subtile": coords,
                        "tcgen05_tRS_rD": list(range(len(coords))),
                        "tcgen05_grouped_global_m_start": start,
                        "tcgen05_grouped_cta_tile_idx_m": m,
                        "tcgen05_grouped_cta_tile_idx_n": n,
                        "tcgen05_grouped_valid_m": valid,
                        "tcgen05_grouped_problem_n": columns,
                        "out": stores,
                    },
                )
    assert stores == {
        (96 + row, col): (col % width) * 32 + row
        for row in range(16)
        for col in range(columns)
    }


@pytest.mark.cuda
@pytest.mark.parametrize(
    "columns,index", [(256, _I32), (256, _I64), (96, _I64), (192, _I32)]
)
def test_record_preserves_unloaded_rows_on_device(
    columns: int, index: torch.dtype
) -> None:
    _require_tcgen05_device()
    rows = torch.arange(_ROWS, device=DEVICE)
    a = torch.zeros((_ROWS, _K), device=DEVICE, dtype=torch.bfloat16)
    a[rows, (7 * rows + 3) % _K] = 1
    weights = torch.randint(1, 40, (_GROUPS, columns, _K), device=DEVICE).bfloat16()
    records = torch.tensor(_PARTIAL_ROWS, device=DEVICE, dtype=index)
    out = torch.full((_ROWS, columns), -3.0, dtype=a.dtype, device=DEVICE)
    expected = out.clone()
    for group, start, load, _reserved in _PARTIAL_ROWS:
        live = slice(start, start + load)
        expected[live] = a[live] @ weights[group].T
    args = (a, weights, records, out)
    bound = helion.kernel(
        _host_one_mask_into, backend="cute", static_shapes=True, index_dtype=index
    ).bind(args)
    config = _partial_config(bound, columns)
    assert _worklist_plan(bound.to_code(config)) is not None
    launch = bound.compile_config(config)
    launch(*args)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch(*args)
    out.fill_(-3.0)
    graph.replay()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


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


# --- which binds hold their trace's sizes and strides ----------------------
#
# ``cute_mma._index_reach_proven`` and ``host_values.unheld_host_value``: the
# two answers that a planner reads of a bind. No planner of this module's
# kernels asks them here, so each test reads them of the bind itself.

_META = torch.device("meta")


def _meta(
    shape: tuple[int, ...], dtype: torch.dtype, apart: int | None = None
) -> torch.Tensor:
    """A tensor of ``shape`` with sizes and strides and no storage (a meta
    tensor), so that a view of few elements far apart costs nothing:
    contiguous, or with the entries of its leading dimension ``apart``
    elements apart."""
    strides = torch.empty(shape, dtype=dtype, device=_META).stride()
    if apart is not None:
        strides = (apart, *strides[1:])
    return torch.empty_strided(shape, strides, dtype=dtype, device=_META)


def _outer_trace_offsets(layout: torch.dtype, apart: int) -> torch.Tensor:
    """The offsets as an input from an outer trace: a FakeTensor of that
    trace whose stride is a symbol, with ``apart`` as its value there."""
    mode = FakeTensorMode(shape_env=ShapeEnv())
    ends = mode.from_tensor(
        _meta((_GROUPS + 1,), layout, apart),
        symbolic_context=StatelessSymbolicContext(
            dynamic_sizes=[DimDynamic.STATIC],
            dynamic_strides=[DimDynamic.DYNAMIC],
            constraint_sizes=[None],
            constraint_strides=[None],
        ),
    )
    assert isinstance(ends.stride(0), torch.SymInt)
    return ends


def _reach_is_proven(bound: BoundKernel[object]) -> bool:
    """Whether every tensor of a bind is proven to lie within the reach of
    its row indices."""
    assert bound.host_function is not None
    with bound.env as env, bound.host_function:
        return _index_reach_proven(env)


def _unlisted(bound: BoundKernel[object]) -> str | None:
    """The first construct of a bind's host code that is not on the list of
    ``unheld_host_value``, or None: the answer that the bind keeps from
    before its passes."""
    return cute_env_state(bound.env).unlisted_host_code


def _unheld(bound: BoundKernel[object]) -> str | None:
    """What the index reach proof may not rest on in a bind, or None: the
    construct above, or the caller, as the bind settles it once its graphs
    are lowered (``ir_passes.key_host_values_pass``)."""
    return cute_env_state(bound.env).unheld_host_value


# The offsets kernel with host code of a test's own: ``parameters`` behind
# its tensors, ``statements`` for the host code ahead of the group loop,
# which binds ``out``, ``extents`` for what the group loop iterates over and
# ``returned`` for what the kernel returns.
_HOSTED = """\
def {name}(a, weights, ends{parameters}):
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
{statements}    for group, m, n in hl.tile({extents}, block_size=[1, bm, bn]):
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
    return {returned}
"""
_ALLOCATED = (
    "out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)\n"
)
_EXTENTS = "[weights.size(0), a.size(0), weights.size(1)]"


def _hosted(
    name: str,
    statements: str = _ALLOCATED,
    parameters: str = "",
    extents: str = _EXTENTS,
    returned: str = "out",
    scope: dict[str, object] | None = None,
) -> Callable[..., torch.Tensor]:
    """``_HOSTED`` as a function of this module, whose globals are the
    module's: what its host code reads from the module's scope it reads
    here. With ``scope``, as a function of a module of its own that binds
    those names beside this module's."""
    (function,) = ast.parse(
        _HOSTED.format(
            name=name,
            parameters=parameters,
            statements=textwrap.indent(statements, " " * 4),
            extents=extents,
            returned=returned,
        )
    ).body
    assert isinstance(function, ast.FunctionDef)
    return function_from_ast(
        function,
        globals() if scope is None else {**globals(), **scope},
        f"<{__name__}.{name}>",
        copy_namespace=False,
    )


def _tensors(
    a: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    ends: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The operands of the offsets kernel without a storage: the module's
    sizes, contiguous, where none is given."""
    return (
        _meta((_ROWS, _K), torch.bfloat16) if a is None else a,
        _meta((_GROUPS, _N, _K), torch.bfloat16) if weights is None else weights,
        _meta((_GROUPS + 1,), _I64) if ends is None else ends,
    )


def _bind(
    function: Callable[..., object],
    *args: object,
    tensors: Sequence[torch.Tensor] | None = None,
    index: torch.dtype = torch.uint32,
    static: bool = True,
    **settings: object,
) -> BoundKernel[object]:
    """``function`` bound under ``index`` row indices to ``tensors``, the
    module's operands where none are given, and ``args`` behind them."""
    kernel = helion.kernel(
        function, backend="cute", static_shapes=static, index_dtype=index, **settings
    )
    return kernel.bind((*(_tensors() if tensors is None else tensors), *args))


# What the kernels of ``_HELD`` and ``_REFUSED`` read from this module's
# scope: a number, an element type, a function of the host code that the
# compiler does not know, and torch, the language and a class of fragments
# under names of the module.
_FOUR = 4
_KIND = torch.float32
_torch = torch
_language = hl
_Fragment = PowerOfTwoFragment


def _four() -> int:
    return _FOUR


# Host code in the constructs of the list, one case a row or a form of one:
# the statements that bind ``out`` (None for an output among the arguments),
# the parameters behind the tensors with the arguments of the bind, what the
# group loop iterates over and what the kernel returns.
_HELD: dict[str, tuple[str | None, str, tuple[object, ...], str, str]] = {
    "torch.empty of two sizes": (_ALLOCATED, "", (), _EXTENTS, "out"),
    "torch.zeros": (
        "out = torch.zeros((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)\n",
        "",
        (),
        _EXTENTS,
        "out",
    ),
    "the sizes of a tensor assigned to names": (
        (
            "groups, width, depth = weights.shape\n"
            "tall, columns = a.size()\n"
            "out = torch.empty((tall, width), dtype=a.dtype, device=a.device)\n"
        ),
        "",
        (),
        "[groups, tall, width]",
        "out",
    ),
    "a size divided by a literal": (
        _ALLOCATED
        + "half = weights.size(1) // 2\n"
        + "spare = torch.empty((a.size(0), half), dtype=a.dtype, device=a.device)\n",
        "",
        (),
        _EXTENTS,
        "(out, spare)",
    ),
    "arithmetic of sizes": (
        (
            "groups = ends.size(0) - 1\n"
            "twice = 2 * a.size(0)\n"
            "more = a.size(0) + weights.size(1)\n"
            "part = a.size(0) // weights.size(0)\n"
            "out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype)\n"
            "spare = torch.empty((twice, part), dtype=a.dtype, device=a.device)\n"
        ),
        "",
        (),
        "[groups, a.size(0), weights.size(1)]",
        "(out, spare)",
    ),
    "sizes as arguments of their own, no device written": (
        "out = torch.empty(a.size(0), weights.size(1), dtype=a.dtype)\n",
        "",
        (),
        _EXTENTS,
        "out",
    ),
    "an element type of the library": (
        "out = torch.empty((a.size(0), weights.size(1)), dtype=torch.bfloat16)\n",
        "",
        (),
        _EXTENTS,
        "out",
    ),
    "an element type of the library under a name": (
        (
            "kind = torch.bfloat16\n"
            "out = torch.zeros((a.size(0), weights.size(1)), dtype=kind)\n"
        ),
        "",
        (),
        _EXTENTS,
        "out",
    ),
    "an output among the arguments": (None, ", out", (), _EXTENTS, "out"),
    "the element type that two promote to": (
        (
            "kind = torch.promote_types(a.dtype, torch.float32)\n"
            "out = torch.empty(\n"
            "    (a.size(0), weights.size(1)),\n"
            "    dtype=torch.promote_types(a.dtype, weights.dtype),\n"
            "    device=a.device,\n"
            ")\n"
            "spare = torch.zeros((2, 2), dtype=kind)\n"
        ),
        "",
        (),
        _EXTENTS,
        "(out, spare)",
    ),
    "asserts of integers": (
        _ALLOCATED
        + "depth = weights.size(2)\n"
        + "assert a.size(1) == depth\n"
        + "assert a.size(0) == tall, 'the rows differ'\n"
        + "assert 0 < weights.size(0) <= 8\n"
        + "assert a.size(0) != 0\n",
        ", tall: hl.constexpr",
        (_ROWS,),
        _EXTENTS,
        "out",
    ),
    "an assert that the sizes of the bind fail": (
        _ALLOCATED + "assert a.size(0) == 0, 'no launch gets past this'\n",
        "",
        (),
        _EXTENTS,
        "out",
    ),
    "constants among the arguments": (
        _ALLOCATED,
        ", tall: hl.constexpr, scale: hl.constexpr, name, kind, nothing",
        (_ROWS, 0.5, "rows", torch.bfloat16, None),
        "[weights.size(0), tall, weights.size(1)]",
        "out",
    ),
}


@pytest.mark.parametrize("form", _HELD)
def test_host_code_of_the_list_is_held(form: str) -> None:
    """A bind whose host code is written in the constructs of the list
    (``host_values.unheld_host_value``), over plain tensors and constants
    and under no torch mode of the caller's, is held, and its reach is
    proven where its tensors lie within it."""
    require_cute_codegen()
    statements, parameters, args, extents, returned = _HELD[form]
    function = _hosted(
        "_held_" + re.sub(r"\W+", "_", form),
        statements or "",
        parameters,
        extents,
        returned,
    )
    if statements is None:
        args = (_meta((_ROWS, _N), torch.bfloat16), *args)
    with _target(GB300):
        bound = _bind(function, *args)
        assert _unlisted(bound) is None
        assert _unheld(bound) is None
        assert _reach_is_proven(bound)


def test_the_jagged_example_is_held_as_its_tests_bind_it() -> None:
    """The jagged kernel of the grouped GEMM example is written in the
    constructs of the list: the sizes of its operands, an ``assert`` of two
    of them with a message, an output of the element type that the
    operands' types promote to, and the number of its groups, a size less
    one. Bound under static shapes, as origin/main's tests of its seeds
    bind it (test/test_cute_grouped_output_ring_seeds.py), and with int32
    row indices, which those tests have unless HELION_INDEX_DTYPE says
    otherwise, its host code is of the list, its bind is asked about its
    caller and held, and its reach is proven. The example itself declares
    no static shapes, and no bind without them is of the list: its sizes
    are symbols of the trace. With int64 row indices the proof does not
    rest on host code and the bind is not asked about its caller
    (``test_only_a_bind_that_a_planner_can_prove_is_asked_about_its_caller``)."""
    require_cute_codegen()
    values = (
        torch.empty((640, 128), dtype=torch.bfloat16),
        torch.empty((128, 128), dtype=torch.bfloat16),
        torch.empty((5,), dtype=_I32),
    )
    binds = {}
    with _target(GB300):
        for static in (True, False):
            binds[static] = helion.kernel(
                import_example("grouped_gemm").grouped_gemm_jagged.fn,
                backend="cute",
                autotune_effort="none",
                static_shapes=static,
                index_dtype=_I32,
                cute_region_fission=True,
                cute_full_slice_matmul_tiling=True,
                cute_segmented_matmul_tiling=True,
                cute_flatten_nested_reductions=True,
                cute_materialize_transformed_operands=True,
            )._bind_isolated(values)
        held, dynamic = binds[True], binds[False]
        assert _unlisted(held) is None
        assert _unheld(held) is None
        assert not held.env.torch_mode_sensitive
        assert _reach_is_proven(held)
        assert _unlisted(dynamic) is not None
        assert _unheld(dynamic) == _unlisted(dynamic)
        assert not _reach_is_proven(dynamic)


# Host code outside the list, one case a construct: the statements ahead of
# the allocation (or, with ``out`` among their names, in its place), and the
# construct that the list refuses, as the bind names it. Each case is a
# refusal of its own in ``host_values._HostCode``: a statement, a value, a
# name, an attribute, a call, a method, an operator or an allocation that
# the list does not have.
_REFUSED: dict[str, tuple[str, str]] = {
    "a conditional": ("if a.size(0):\n    spare = 1\n", "if a.size(0): spare = 1"),
    "a conditional expression": (
        "spare = 1 if a.size(0) else 2\n",
        "1 if a.size(0) else 2",
    ),
    "a comparison": (
        "same = a.size(0) == weights.size(0)\n",
        "a.size(0) == weights.size(0)",
    ),
    "a truth": ("some = not a.size(0)\n", "not a.size(0)"),
    "a remainder": ("rest = a.size(0) % 2\n", "a.size(0) % 2"),
    "a size divided by a name of the module": (
        "part = a.size(0) // _FOUR\n",
        "_FOUR",
    ),
    "a block size divided": ("part = bm // 2\n", "bm // 2"),
    # Two spellings of a size that are not of the list, though a key holds
    # what they read as it holds ``t.size(0)``: a bind that writes a size
    # this way is not held. A place below zero is refused by its value,
    # whichever way the host code comes by it.
    "a size at a negative place": ("columns = a.size(-1)\n", "-1"),
    "a size at a place computed below zero": (
        "columns = a.size(0 - 1)\n",
        "a.size(0 - 1)",
    ),
    "a size by subscript": ("tall = a.shape[0]\n", "a.shape[0]"),
    "a dict": ("sizes = {'rows': a.size(0)}\n", "{'rows': a.size(0)}"),
    "a starred value": ("sizes = [*a.shape]\n", "*a.shape"),
    "a walrus": ("spare = (tall := a.size(0))\n", "(tall := a.size(0))"),
    "a builtin": ("tall = len(a)\n", "len(a)"),
    "a function of math": ("tall = math.ceil(a.size(0))\n", "math.ceil(a.size(0))"),
    "a function of the module": ("four = _four()\n", "_four()"),
    "a name of the module": ("four = _FOUR\n", "_FOUR"),
    "torch under another name": (
        "out = _torch.empty((a.size(0), weights.size(1)), dtype=a.dtype)\n",
        "_torch.empty((a.size(0), weights.size(1)), dtype=a.dtype)",
    ),
    "an element type of torch under another name": (
        "out = torch.empty((a.size(0), weights.size(1)), dtype=_torch.bfloat16)\n",
        "_torch",
    ),
    "a function of a library that is not called": (
        "make = torch.empty\n",
        "torch.empty",
    ),
    "a number of a library": ("pi = torch.pi\n", "torch.pi"),
    "a module of a library": ("nn = torch.nn\n", "torch.nn"),
    "an allocation without an element type": (
        "spare = torch.empty((a.size(0), 2), device=a.device)\n",
        "torch.empty((a.size(0), 2), device=a.device)",
    ),
    "an allocation with another keyword": (
        "spare = torch.empty((2, 2), dtype=a.dtype, requires_grad=False)\n",
        "torch.empty((2, 2), dtype=a.dtype, requires_grad=False)",
    ),
    "an allocation of a block size": (
        "spare = torch.empty((bm, 2), dtype=a.dtype)\n",
        "torch.empty((bm, 2), dtype=a.dtype)",
    ),
    "promote_types by keyword": (
        "kind = torch.promote_types(type1=a.dtype, type2=weights.dtype)\n",
        "torch.promote_types(type1=a.dtype, type2=weights.dtype)",
    ),
    "promote_types of an element type of the module": (
        "kind = torch.promote_types(a.dtype, _KIND)\n",
        "_KIND",
    ),
    "the result type of two tensors": (
        "kind = torch.result_type(a, weights)\n",
        "torch.result_type(a, weights)",
    ),
    "an allocation like a tensor": (
        "spare = torch.zeros_like(a)\n",
        "torch.zeros_like(a)",
    ),
    "an allocation of given strides": (
        "spare = torch.empty_strided((2, 2), (4, 1), dtype=a.dtype)\n",
        "torch.empty_strided((2, 2), (4, 1), dtype=a.dtype)",
    ),
    "an allocation by a method": (
        "spare = a.new_empty((2, 2))\n",
        "a.new_empty((2, 2))",
    ),
    "a view": (
        "turned = a.view(a.size(1), a.size(0))\n",
        "a.view(a.size(1), a.size(0))",
    ),
    "a copy": ("copy = a.clone()\n", "a.clone()"),
    "a tensor that an operator computes": ("twice = a * 2\n", "a * 2"),
    "a tensor that a method computes": ("wide = a.float()\n", "a.float()"),
    "the strides of a tensor": ("apart = a.stride(0)\n", "a.stride(0)"),
    "the number of dimensions": ("rank = a.dim()\n", "a.dim()"),
    "another attribute of a tensor": ("rank = a.ndim\n", "a.ndim"),
    "a method under a name": ("sized = a.size\ntall = sized(0)\n", "a.size"),
    "a fragment of the autotuner": (
        "tuned = hl.register_tunable('tuned', _Fragment(1, 2, 1))\n",
        "_Fragment(1, 2, 1)",
    ),
    "an assert of a value": ("assert a.size(0)\n", "assert a.size(0)"),
    "an assert of two comparisons": (
        "assert a.size(0) > 0 and a.size(1) > 0\n",
        "assert a.size(0) > 0 and a.size(1) > 0",
    ),
    "an assert of a value outside the list": (
        "assert a.stride(0) == a.size(1)\n",
        "a.stride(0)",
    ),
    "an assert by identity": (
        "assert a.size(0) is a.size(0)\n",
        "assert a.size(0) is a.size(0)",
    ),
    "an assert of element types": (
        "assert a.dtype == weights.dtype\n",
        "assert a.dtype == weights.dtype",
    ),
    "an assert of a block size": ("assert bm > 0\n", "assert bm > 0"),
    "an assert with a computed message": (
        "assert a.size(0) > 0, str(a.size(0))\n",
        "assert a.size(0) > 0, str(a.size(0))",
    ),
    "a pass": ("pass\n", "pass"),
    "an annotated assignment": ("tall: int = a.size(0)\n", "tall: int = a.size(0)"),
    "an augmented assignment": ("tall = a.size(0)\ntall //= 2\n", "tall //= 2"),
    "a parameter assigned": ("ends = ends\n", "ends = ends"),
    "a parameter among assigned names": (
        "ends, columns = ends, a.size(1)\n",
        "ends, columns = (ends, a.size(1))",
    ),
    "a host loop": (
        _ALLOCATED + "for step in range(2):\n    spare = step\n",
        "for step in range(2): spare = step",
    ),
    "a call as a statement": ("_four()\n", "_four()"),
    "a name of the module divided": ("part = _FOUR // 2\n", "_FOUR"),
    "a divisor that is no integer": (
        "part = a.size(0) // 2.0\n",
        "a.size(0) // 2.0",
    ),
    "an allocation whose element type is None": (
        "spare = torch.empty((2, 2), dtype=None)\n",
        "torch.empty((2, 2), dtype=None)",
    ),
    "the sizes of a tensor of the module": (
        "sizes = _GLOBAL_ENDS.shape\n",
        "_GLOBAL_ENDS",
    ),
    "the size of a tensor of the module": (
        "tall = _GLOBAL_ENDS.size(0)\n",
        "_GLOBAL_ENDS",
    ),
    "an assignment to an item": (
        "sizes = [a.size(0), 2]\nsizes[0] = 4\n",
        "sizes[0] = 4",
    ),
    "an assignment of a sequence to an item": (
        "sizes = [a.size(0), 2]\nsizes[0] = (4, 2)\n",
        "sizes[0] = (4, 2)",
    ),
    "the sizes at a place that is None": ("sizes = a.size(None)\n", "a.size(None)"),
}


# One case a refusal of its own (the comment of ``_REFUSED``): the list is
# closed, so what it does not have is shown construct by construct.
@pytest.mark.parametrize("construct", _REFUSED)
def test_host_code_outside_the_list_is_not_held(construct: str) -> None:
    """Whatever else the host code is written in leaves the bind without
    the proof: the bind names the first construct that is not of the list,
    by its source, and its reach is not proven, whatever its tensors."""
    require_cute_codegen()
    statements, refused = _REFUSED[construct]
    if not re.search(r"^out = ", statements, re.MULTILINE):
        statements += _ALLOCATED
    function = _hosted("_refused_" + re.sub(r"\W+", "_", construct), statements)
    with _target(GB300):
        bound = _bind(function)
        assert _unlisted(bound) == refused
        assert _unheld(bound) == refused
        assert not _reach_is_proven(bound)


def test_a_device_loop_and_a_return_are_asked_of_their_values() -> None:
    """What a device loop iterates over and what the kernel returns are
    values of the host: each is of the list or leaves the bind without the
    proof. The body of a device loop is not asked: it lays out no tensor of
    the host."""
    require_cute_codegen()
    with _target(GB300):
        loop = _bind(
            _hosted(
                "_loop_over_a_builtin",
                extents="[weights.size(0), len(a), weights.size(1)]",
            )
        )
        assert _unheld(loop) == "len(a)"
        returned = _bind(_hosted("_returned_copy", returned="out.clone()"))
        assert _unheld(returned) == "out.clone()"
        assert _unheld(_bind(_hosted("_no_value_returned", returned=""))) is None


def test_a_library_is_the_module_that_the_generated_code_imports() -> None:
    """A function is called through a library where the trace knows the
    module by a name under which the generated code imports that very
    module. The trace knows the language as ``hl`` whatever the kernel's
    module calls it, so a registration under ``_language`` is of the list;
    torch under another name of the module is a name of the module's scope,
    which a launch reads again. A library's own name counts while the
    kernel's module binds it to the library: a launch takes the name of the
    library, whatever the module binds it to by then."""
    require_cute_codegen()
    renamed = _ALLOCATED + "spare = _language.register_block_size(32)\n"
    with _target(GB300):
        assert _unheld(_bind(_hosted("_language_renamed", renamed))) is None
        other = _bind(
            _hosted("_torch_renamed", _REFUSED["torch under another name"][0])
        )
        assert _unheld(other) == _REFUSED["torch under another name"][1]
        # A kernel is refused where its module binds a library's name
        # otherwise when the kernel is made (``NamingConflict``), and a module
        # can bind the name later: to another module, through which the trace
        # reaches the language all the same, or to a number.
        through = _ALLOCATED + "spare = helion.language.register_block_size(32)\n"
        another = types.ModuleType("helion")
        vars(another)["language"] = hl
        for case, (statements, later, refused) in enumerate(
            (
                (through, helion, None),
                (through, another, "helion.language.register_block_size(32)"),
                (_ALLOCATED + "one = helion\n", 1, "helion"),
            )
        ):
            kernel = helion.kernel(
                _hosted(f"_library_bound_later_{case}", statements, scope={}),
                backend="cute",
                static_shapes=True,
                index_dtype=torch.uint32,
            )
            kernel.fn.__globals__["helion"] = later
            assert _unlisted(kernel.bind(_tensors())) == refused


class _Pair(NamedTuple):
    """A named tuple among the arguments: a number and a string."""

    spacing: int
    name: str


class _Viewing(torch.Tensor):
    """A tensor of a subclass, whose methods are its own."""


class _Wrapper(hl.constexpr):  # type: ignore[misc, valid-type]
    """An ``hl.constexpr`` of a subclass."""


def _marked() -> torch.Tensor:
    """A plain tensor with an attribute of its own."""
    tensor = _meta((2, 2), torch.float32)
    vars(tensor)["mark"] = 1
    return tensor


# An argument behind the tensors that the trace is not shown to have as a
# launch reads it, one case a kind (``host_values._as_called``): a number,
# of which the trace has a symbol; a container, which the trace makes anew;
# a function; a record; a tensor of a subclass or with an attribute of its
# own; and a constant of a class that is not exactly the builtin one.
_NOT_AS_CALLED: dict[str, Callable[[], object]] = {
    "an integer": lambda: 2,
    "a float": lambda: 0.5,
    "a boolean": lambda: True,
    "a list": lambda: [1, 2],
    "a tuple": lambda: (1, 2),
    "a dict": lambda: {"rows": 1},
    "a function": lambda: _four,
    "a record": lambda: _Pair(1, "rows"),
    "a tensor of a subclass": lambda: _meta((2, 2), torch.float32).as_subclass(
        _Viewing
    ),
    "a tensor with an attribute": _marked,
    "a wrapper of a subclass": lambda: _Wrapper(2),
}


@pytest.mark.parametrize("kind", _NOT_AS_CALLED)
def test_an_argument_is_held_where_the_trace_has_what_a_launch_reads(kind: str) -> None:
    """A bind is held over the arguments that the trace takes as a launch
    reads them: plain tensors and constants of exactly a builtin type
    (``_HELD``, "constants among the arguments"). Over any other argument,
    which the host code need not read, the bind is not held and names the
    argument; its host code is of the list all the same."""
    require_cute_codegen()
    function = _hosted("_extra_" + re.sub(r"\W+", "_", kind), parameters=", extra")
    with _target(GB300):
        bound = _bind(function, _NOT_AS_CALLED[kind]())
        assert _unlisted(bound) is None
        assert _unheld(bound) == f"{host_values.ARGUMENT_NOT_AS_CALLED}: extra"
        assert not _reach_is_proven(bound)


def test_a_constant_in_the_callers_wrapper_is_held_as_the_constant() -> None:
    """An argument that the call wraps as an ``hl.constexpr`` is in the
    trace the wrapped value itself, as under a parameter that is declared
    one (``_HELD``, "constants among the arguments"): the bind is held over
    it. Under a wrapper of a subclass it is not (``_NOT_AS_CALLED``). The
    constant is asked as a literal of the source is: as the place of a size
    it is of the list at 1, and at -1 it is refused by its value."""
    require_cute_codegen()
    function = _hosted("_extra_in_a_wrapper", parameters=", extra")
    placed = _hosted(
        "_extra_as_a_place", "columns = a.size(extra)\n" + _ALLOCATED, ", extra"
    )
    with _target(GB300):
        bound = _bind(function, hl.constexpr(2))
        assert _unlisted(bound) is None
        assert _unheld(bound) is None
        assert _reach_is_proven(bound)
        first = _bind(placed, hl.constexpr(1))
        assert _unlisted(first) is None
        assert _unheld(first) is None
        last = _bind(placed, hl.constexpr(-1))
        assert _unlisted(last) == _unheld(last) == "a.size(extra)"
        assert not _reach_is_proven(last)


class _Shaped(NamedTuple):
    """A record with a field under a name that a tensor has too."""

    shape: int


# Host code outside the list that names an argument of its own behind the
# tensors, one case a construct: the argument, the statement that names it
# and the construct that the list refuses. (No bind over such an argument
# is held either: ``_NOT_AS_CALLED``.)
_REFUSED_OF_AN_ARGUMENT: dict[str, tuple[Callable[[], object], str, str]] = {
    "a function under another name": (lambda: _four, "kept = extra\n", "extra"),
    "a field of a record that is named like a tensor's": (
        lambda: _Shaped(2),
        "tall = extra.shape\n",
        "extra.shape",
    ),
    "the characters of a string assigned to names": (
        lambda: "ab",
        "first, second = extra\n",
        "first, second = extra",
    ),
}


@pytest.mark.parametrize("construct", _REFUSED_OF_AN_ARGUMENT)
def test_the_list_takes_of_an_argument_what_it_takes_of_a_tensor(
    construct: str,
) -> None:
    """A function is no value of the list wherever the host code names it,
    an argument too, and the attributes of the list are a tensor's: a field
    of a record under the name of one is refused."""
    require_cute_codegen()
    made, statement, refused = _REFUSED_OF_AN_ARGUMENT[construct]
    function = _hosted(
        "_argument_" + re.sub(r"\W+", "_", construct),
        statement + _ALLOCATED,
        ", extra",
    )
    with _target(GB300):
        bound = _bind(function, made())
        assert _unlisted(bound) == refused
        assert _unheld(bound) == refused
        assert not _reach_is_proven(bound)


def _says_it_is(builtin: type) -> type:
    """A metaclass whose classes answer ``==`` and a hash as ``builtin``
    does: a lookup or a membership test among classes takes such a class
    for the builtin, as the lookup of the kernel's key does."""

    class Same(type(builtin)):
        def __eq__(cls, other: object) -> bool:
            return other is builtin or type.__eq__(cls, other)

        def __hash__(cls) -> int:
            return hash(builtin)

    return Same


class _Claiming(int, metaclass=_says_it_is(int)):
    """An integer of a subclass that says it is ``int``."""


class _Count(int):
    """An integer of a subclass."""


class _Word(str):
    """A string of a subclass."""

    __slots__ = ()


def test_a_value_is_held_by_what_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """The questions that the list and the arguments rest on, asked on their
    own. ``_literal``: a concrete value of the trace of exactly a builtin
    kind. ``_constant``: a value that the trace takes as it is, of exactly
    a builtin kind, a device, or a tuple of those (one level). ``_as_called``: the
    caller's object itself where it is a constant, or the fake of the
    caller's own tensor under the parameter's name; a subclass, an equal
    object that is another one and the fake of another argument are not
    shown. A class is asked by identity: one that says it equals the
    builtin, which a lookup among classes takes for it, is not the builtin.
    ``_argument_not_as_called`` asks every argument of the trace for its
    example among the values of the call and every value of the call for
    its argument, and ``_key_not_held`` asks for the bind that the
    environment was made for."""
    require_cute_codegen()
    literal, constant = host_values._literal, host_values._constant
    as_called = host_values._as_called
    origin = GlobalOrigin("value")
    assert {int: "int"}.get(_Claiming) == "int"
    assert literal(LiteralType(origin, 7), int)
    assert literal(LiteralType(origin, torch.float32), (int, torch.dtype))
    for value in (True, _Count(7), _Claiming(7), 7.0):
        assert not literal(LiteralType(origin, value), int)
    assert not literal(None, int)
    near = "near"
    for value in (
        7,
        0.5,
        True,
        1j,
        near,
        torch.float32,
        None,
        torch.device("cpu"),
        (7, near, None),
    ):
        assert constant(value)
        assert as_called(value, value)
    for value in (
        _Count(7),
        _Claiming(7),
        _Word(near),
        [7],
        {"rows": 7},
        (7, [7]),
        _four,
        _Pair(7, near),
    ):
        assert not constant(value)
        assert not as_called(value, value)
    # A tuple is asked one level deep: one that holds a tuple is no
    # constant, however deep it goes on, so the question recurses nowhere.
    nested: tuple[object, ...] = ()
    for _ in range(5000):
        nested = (nested,)
    for value in ((7, (near, None)), nested):
        assert not constant(value)
    # What the trace has of a constant is the caller's object itself.
    other = near[:2] + near[2:]
    assert other == near and other is not near
    assert not as_called(near, other)

    tensors = _tensors()
    kernel = helion.kernel(
        _hosted("_hosted_for_its_arguments"),
        backend="cute",
        static_shapes=True,
        index_dtype=torch.uint32,
    )
    with _target(GB300):
        bound = kernel.bind(tensors)
    assert _unheld(bound) is None
    assert bound.host_function is not None
    fakes = bound.host_function.params.arguments
    a, weights, _ = tensors
    values = dict(zip(kernel.signature.parameters, tensors, strict=True))
    with bound.env as env, bound.host_function:
        # The arguments of the call are the bind's example inputs, which the
        # environment has while the bind is made: without them nothing is
        # shown of the first argument.
        assert not env.runtime_arg_values_by_name
        assert host_values._argument_not_as_called() == "a"
        with env.use_runtime_arg_values(values):
            assert host_values._argument_not_as_called() is None
            # The fake of the caller's own tensor, under the parameter's name.
            assert as_called(fakes["a"], a)
            assert not as_called(fakes["a"], weights)
            assert not as_called(fakes["weights"], a)
            assert not as_called(a, a)
            assert not as_called(fakes["a"], a.as_subclass(_Viewing))
        # A value of the call that the trace has no argument for is not shown.
        with env.use_runtime_arg_values({**values, "more": 1}):
            assert host_values._argument_not_as_called() == "more"
        # An environment that no bind of a call was made for holds nothing.
        assert host_values._key_not_held() is None
        monkeypatch.setattr(cute_env_state(env), "bound_kernel", None)
        assert host_values._key_not_held() == host_values.CALLER_NOT_KEYED
        # The reach is asked of every input of the trace, also of one that
        # the host function gave no origin.
        assert _index_reach_proven(env)
        far = _meta((2, 2), torch.float32, apart=2**33)
        monkeypatch.setitem(env.input_sources, far, LocalSource("far", is_input=True))
        assert far in cute_mma._reach_tensors(env)
        assert not _index_reach_proven(env)


def test_a_method_under_a_name_is_refused_where_it_is_called() -> None:
    """A method of a tensor that the host code keeps under a name
    (``sized = a.size``) is refused where it is assigned, which is the
    list's answer for the host code. The call of the name is refused as
    well, asked on its own, and raises nothing: a method is asked as one
    only under the attribute that names it."""
    require_cute_codegen()
    statements, refused = _REFUSED["a method under a name"]
    with _target(GB300):
        bound = _bind(_hosted("_method_called_under_a_name", statements + _ALLOCATED))
        assert _unlisted(bound) == refused
        assert bound.host_function is not None
        named, called = (
            node
            for node in bound.host_function.body
            if isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) in ("sized", "tall")
        )
        with bound.env, bound.host_function:
            reading = host_values._HostCode()
            assert reading.statement(named) == "a.size"
            assert reading.statement(called) == "sized(0)"


def _keyed_caller(bound: BoundKernel[object]) -> tuple[bool, int]:
    """What a bind's key asks about the caller of a call: whether it
    records the torch modes (the fact of a host ``torch.ops`` call), and
    how many extractors of the modes the bind adds to the kernel's
    dispatch. The proof adds neither to any key."""
    kinds = [type(extractor) for extractor in bound._specialize_extra()]
    return (
        bound.env.torch_mode_sensitive,
        kinds.count(_HostModesTrustedExtractor),
    )


_UNKEYED = (False, 0)


def _publish(bound: BoundKernel[object]) -> None:
    """Render plain block sizes: a render that succeeds is what publishes a
    bind's guards to the kernel's dispatch."""
    plain = helion.Config(block_sizes=[128, 64, 64])
    bound.to_code(bound.config_spec.normalized_config(plain))


def _ids(args: tuple[object, ...]) -> list[int]:
    """The arguments of a call, each by its ``id``."""
    return [id(arg) for arg in args]


def _launches(
    bound: BoundKernel[object], monkeypatch: pytest.MonkeyPatch
) -> list[list[int]]:
    """Set ``bound`` to its default config with a stand-in for the compiled
    callable, which launches nothing, and return the list that the stand-in
    appends the arguments of every call that reaches it to, each by its
    ``id`` (``_ids``): a call of the kernel on a CPU up to where the bind
    would launch."""
    reached: list[list[int]] = []
    monkeypatch.setattr(
        bound, "compile_config", lambda config: lambda *args: reached.append(_ids(args))
    )
    bound.set_config(bound.config_spec.default_config())
    return reached


def _refused(what: str) -> ContextManager[object]:
    """A call that the held bind refuses for ``what``."""
    return pytest.raises(exc.BackendUnsupported, match=re.escape(what))


@pytest.mark.parametrize("first", ["plain", "subclass"])
def test_a_later_call_with_a_tensor_subclass_is_refused_by_a_held_bind(
    first: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trace shows a tensor of a subclass as a plain fake tensor, and
    the key holds the element type, sizes and strides of a tensor: no more
    of it than of a plain one. The proof asks the classes of the tensors of
    the call that the bind is made for: a bind made for plain tensors is
    held, and one made with a tensor of a subclass is not and names the
    argument. It adds nothing to the key, so in either order the second
    call reaches the bind of the first. A held bind asks every call again
    before it launches (``host_values.refuse_unheld_launches``): a call
    with a tensor of a subclass is refused and names the argument's
    position, and nothing of it runs; a plain call, and one with a
    ``Parameter``, which is a plain tensor, are launched. A bind without
    the proof asks nothing and launches both by the compiled callable
    itself."""
    require_cute_codegen()
    kernel = helion.kernel(
        _hosted(f"_hosted_over_a_{first}_first"),
        backend="cute",
        static_shapes=True,
        index_dtype=torch.uint32,
    )
    a, weights, ends = _tensors()
    calls = {
        "plain": (a, weights, ends),
        "subclass": (a, weights.as_subclass(_Viewing), ends),
    }
    parameter = (a, torch.nn.Parameter(weights, requires_grad=False), ends)
    with _target(GB300):
        bound = kernel.bind(calls[first])
        _publish(bound)
        assert _unlisted(bound) is None
        assert _keyed_caller(bound) == _UNKEYED
        if first == "plain":
            assert _unheld(bound) is None
            assert _reach_is_proven(bound)
        else:
            assert _unheld(bound) == f"{host_values.ARGUMENT_NOT_AS_CALLED}: weights"
            assert not _reach_is_proven(bound)
        for call in (*calls.values(), parameter):
            assert kernel.bind(call) is bound
        reached = _launches(bound, monkeypatch)
        kernel(*calls["plain"])
        kernel(*parameter)
        assert reached == [_ids(calls["plain"]), _ids(parameter)]
        if first == "plain":
            with _refused(f"{host_values.SUBCLASS_AT_A_LAUNCH} (argument 1)"):
                kernel(*calls["subclass"])
            assert len(reached) == 2
        else:
            kernel(*calls["subclass"])
            assert reached[2:] == [_ids(calls["subclass"])]
            stand_in = bound._run
            assert stand_in is not None and stand_in.__name__ == "<lambda>"
        # A search launches the compiled callables themselves, so it asks
        # its arguments the same before it begins.
        host_values.refuse_an_unheld_search(bound, calls["plain"])
        if first == "plain":
            with _refused(f"{host_values.SUBCLASS_AT_A_LAUNCH} (argument 1)"):
                bound.env.backend.autotune(bound, calls["subclass"])
        else:
            host_values.refuse_an_unheld_search(bound, calls["subclass"])


class _Restriding:
    """What a caller can leave under a tensor's ``_dynamo_static_indices``,
    which the key of a call iterates: iterated, it restrides another
    argument in place, takes itself off its tensor again and yields
    nothing."""

    def __init__(self, marked: torch.Tensor, other: torch.Tensor) -> None:
        self.marked = marked
        self.other = other

    def __iter__(self) -> Iterator[int]:
        self.other.as_strided_(self.other.size(), (1,))
        del self.marked._dynamo_static_indices
        return iter(())


def test_a_tensor_is_held_as_the_stored_key_has_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The key of a call is taken before its bind is made, and taking it
    runs code that a caller can supply: it iterates the
    ``_dynamo_static_indices`` of every tensor argument. Here that code
    restrides an earlier argument (two elements
    ``2**31`` apart, which is out of the reach of 32-bit row indices) to a
    compact one and takes its own mark off. The key reads the strides
    after the marker runs, so it agrees with the compact trace. The
    compact call is held and proven, and a later far call still gets a
    binding that is held and out of reach."""
    require_cute_codegen()
    far = 2**31

    def bind(name: str, apart: int | None, marked: bool) -> BoundKernel[object]:
        args = (
            *_tensors(),
            _meta((2,), torch.bfloat16, apart),
            _meta((2,), torch.bfloat16),
        )
        probe, trigger = args[-2:]
        if marked:
            trigger._dynamo_static_indices = _Restriding(trigger, probe)  # type: ignore[attr-defined]
        bound = helion.kernel(
            _hosted(name, parameters=", probe, trigger"),
            backend="cute",
            static_shapes=True,
            index_dtype=torch.uint32,
        ).bind(args)
        assert probe.stride() == ((1,) if marked else (apart or 1,))
        assert vars(trigger) == {}
        assert _unlisted(bound) is None
        return bound

    with _target(GB300):
        compact = bind("_hosted_beside_a_compact_probe", None, False)
        assert compact._keyed_argument(3)[2] == (1,)
        assert _unheld(compact) is None
        assert _reach_is_proven(compact)
        restrided = bind("_hosted_beside_a_restrided_probe", far, True)
        assert restrided._keyed_argument(3)[2] == (1,)
        assert _unheld(restrided) is None
        assert _reach_is_proven(restrided)
        honest = bind("_hosted_beside_a_far_probe", far, False)
        assert honest._keyed_argument(3)[2] == (far,)
        assert _unheld(honest) is None
        assert not _reach_is_proven(honest)
        # A call that leaves a default out is keyed twice, before the
        # default is applied and after. Both readings now see the compact
        # strides, so the shorter call can safely alias this binding.
        defaulted = helion.kernel(
            _hosted(
                "_hosted_beside_a_restrided_probe_and_a_default",
                parameters=", probe, trigger, flag: hl.constexpr = False",
            ),
            backend="cute",
            static_shapes=True,
            index_dtype=torch.uint32,
        )
        probe = _meta((2,), torch.bfloat16, far)
        trigger = _meta((2,), torch.bfloat16)
        trigger._dynamo_static_indices = _Restriding(trigger, probe)  # type: ignore[attr-defined]
        restrided = defaulted.bind((*_tensors(), probe, trigger))
        assert probe.stride() == (1,)
        assert vars(trigger) == {}
        assert restrided._keyed_argument(3)[2] == (1,)
        (alias,) = defaulted._specialization_aliases.values()
        assert alias.canonical_signature == restrided._base_spec_key
        assert defaulted.bind((*_tensors(), probe, trigger)) is restrided
        assert _unheld(restrided) is None
        assert _reach_is_proven(restrided)

        def far_call() -> tuple[object, ...]:
            return (
                *_tensors(),
                _meta((2,), torch.bfloat16, far),
                _meta((2,), torch.bfloat16),
            )

        # Before the bind's first render as after it (a render publishes
        # the bind's guards and can evict cached binds).
        before = defaulted.bind(far_call())
        assert before is not restrided
        assert before._keyed_argument(3)[2] == (far,)
        _publish(restrided)
        later = defaulted.bind(far_call())
        assert later is before
        assert later._keyed_argument(3)[2] == (far,)
        assert _unheld(later) is None
        assert not _reach_is_proven(later)
        # Whichever key a call comes by, the held bind launches only tensors
        # of the element type, sizes and strides that its own key holds.
        reached = _launches(restrided, monkeypatch)
        launch = restrided._run
        assert launch is not None
        compact_call = (*_tensors(), probe, trigger)
        launch(*compact_call)
        assert reached == [_ids(compact_call)]
        for position, other in (
            (3, _meta((2,), torch.bfloat16, far)),
            (3, _meta((2,), torch.float16)),
            (4, _meta((3,), torch.bfloat16)),
        ):
            call = list(compact_call)
            call[position] = other
            with _refused(f"{host_values.LAYOUT_AT_A_LAUNCH} (argument {position})"):
                launch(*call)
        assert len(reached) == 1
    # Sizes are compared with sizes and strides with strides: a key of
    # another rank whose sizes and strides read the same in a row as the
    # trace's is not the trace's.
    traced = FakeTensorMode().from_tensor(torch.empty((2, 3)))
    kept = frozenset[int]()
    as_traced = (traced.dtype, torch.Size((2, 3)), (3, 1), kept)
    assert host_values._keyed_as_traced(as_traced, traced)
    in_a_row = (traced.dtype, torch.Size((2, 3, 3)), (1,), kept)
    assert not host_values._keyed_as_traced(in_a_row, traced)


class _RestridingAt(_Restriding):
    """``_Restriding`` at the ``at``-th time that it is iterated: a call
    reads its key several times on its way to a launch."""

    def __init__(self, marked: torch.Tensor, other: torch.Tensor, at: int) -> None:
        super().__init__(marked, other)
        self.at = at

    def __iter__(self) -> Iterator[int]:
        self.at -= 1
        return iter(()) if self.at else super().__iter__()


@pytest.mark.parametrize("at", [1, 2, 3, 4, 5, 6])
def test_a_far_call_is_never_served_by_a_bind_of_a_compact_trace(
    at: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call of a kernel that leaves a default out reads its key several
    times before its bind is made and once it is (the dispatch's, the
    shorter key's, the bind's own). The kernel can keep the bind under
    both keys when they agree. Here the caller's code restrides
    a far argument to a compact one at one of those readings, the ``at``-th
    (six is more than a call makes). Whichever it is, a later call with the
    far argument, by the kernel's call path up to the launch, is served by
    a bind whose own key holds the far strides and which is not proven: at
    no reading is a bind that traced the compact tensor, held or not, left
    where the far call finds it. (A restride while the bind traces is
    refused by the trace itself, and that call fails.)"""
    require_cute_codegen()
    far = 2**31
    served: list[BoundKernel[object]] = []
    monkeypatch.setattr(
        BoundKernel,
        "compile_config",
        lambda self, config: lambda *args: served.append(self),
    )
    with _target(GB300):
        kernel = helion.kernel(
            _hosted(
                f"_hosted_beside_a_probe_restrided_at_{at}",
                parameters=", probe, trigger, flag: hl.constexpr = False",
            ),
            backend="cute",
            static_shapes=True,
            index_dtype=torch.uint32,
            config=helion.Config(block_sizes=[128, 64, 64]),
        )
        probe = _meta((2,), torch.bfloat16, far)
        trigger = _meta((2,), torch.bfloat16)
        trigger._dynamo_static_indices = _RestridingAt(trigger, probe, at)  # type: ignore[attr-defined]
        try:
            kernel(*_tensors(), probe, trigger)
        except AssertionError as refused:
            assert "metadata mutating ops" in str(refused)
            assert not served
            return
        kernel(
            *_tensors(), _meta((2,), torch.bfloat16, far), _meta((2,), torch.bfloat16)
        )
        assert len(served) == 2
        assert served[1]._keyed_argument(3)[2] == (far,)
        assert not _reach_is_proven(served[1])


class _Watching(torch.overrides.TorchFunctionMode):
    """A torch function mode of a caller's: Python of its own inside every
    torch call, which here passes the call on."""

    def __torch_function__(
        self,
        func: Callable[..., object],
        types: object,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("first", ["plain", "mode"])
@pytest.mark.parametrize("mode", [_Watching, FakeTensorMode])
def test_a_later_call_under_a_torch_mode_is_refused_by_a_held_bind(
    first: str,
    mode: Callable[[], ContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The trace is the host code run once, and a torch mode of the caller's
    that runs Python of its own inside a torch call can answer a call of the
    host code otherwise at a launch than the trace has it. The proof asks
    the modes of the call that the bind is made for: a bind made under no
    mode is held, and one made under the mode is not. It adds nothing to
    the key, so in either order the second call reaches the bind of the
    first. A held bind asks every call again before it launches
    (``host_values.refuse_unheld_launches``): a call under the mode is
    refused, and nothing of it runs; a call under no mode, and one under a
    stock ``torch.device`` context, which runs no Python of the caller's,
    are launched. A bind without the proof asks nothing and launches every
    one of them. The same of a stock ``FakeTensorMode`` of the caller's, a
    dispatch mode whose hook hands a call to a method that a caller can
    replace on the instance."""
    require_cute_codegen()
    kernel = helion.kernel(
        _hosted(f"_hosted_{first}_first_{mode.__name__}"),
        backend="cute",
        static_shapes=True,
        index_dtype=torch.uint32,
    )
    tensors = _tensors()
    callers = {"plain": contextlib.nullcontext, "mode": mode}
    with _target(GB300):
        with callers[first]():
            bound = kernel.bind(tensors)
        _publish(bound)
        assert _unlisted(bound) is None
        assert _keyed_caller(bound) == _UNKEYED
        if first == "plain":
            assert _unheld(bound) is None
            assert _reach_is_proven(bound)
        else:
            assert _unheld(bound) == "a torch mode of the caller"
            assert not _reach_is_proven(bound)
        for caller in callers.values():
            with caller():
                assert kernel.bind(tensors) is bound
        reached = _launches(bound, monkeypatch)
        kernel(*tensors)
        with torch.device("cpu"):
            kernel(*tensors)
        assert reached == [_ids(tensors)] * 2
        if first == "plain":
            with mode(), _refused(host_values.MODE_AT_A_LAUNCH):
                kernel(*tensors)
            assert len(reached) == 2
        else:
            with mode():
                kernel(*tensors)
            assert reached[2:] == [_ids(tensors)]
        # A search launches the compiled callables themselves, so it asks
        # its arguments the same before it begins.
        host_values.refuse_an_unheld_search(bound, tensors)
        with mode():
            if first == "plain":
                with _refused(host_values.MODE_AT_A_LAUNCH):
                    bound.env.backend.autotune(bound, tensors)
            else:
                host_values.refuse_an_unheld_search(bound, tensors)


@pytest.mark.cuda
def test_a_held_bind_asks_every_call_before_it_launches_on_the_device() -> None:
    """On the device: the offsets kernel under int32 row indices and static
    shapes, whose bind is held, called by the kernel's own call path. A
    plain call is launched and stores what PyTorch computes, twice; between
    the two, a call with a tensor of a subclass and a call under a torch
    function mode of the caller's reach the same bind and are refused
    before anything is launched."""
    _require_tcgen05_device()
    a, weights = _device_operands()
    function, entries = _FORMS["offsets"]
    layout = torch.tensor(entries, dtype=_I32, device=DEVICE)
    kernel = helion.kernel(
        function,
        backend="cute",
        static_shapes=True,
        index_dtype=_I32,
        autotune_effort="none",
    )
    expected = _stored(a, weights, _LAYOUTS["offsets"]["four groups of 64 rows"][1])
    first = kernel(a, weights, layout)
    torch.testing.assert_close(first, expected, rtol=1e-2, atol=1e-2)
    bound = kernel.bind((a, weights, layout))
    assert _unheld(bound) is None
    with _refused(f"{host_values.SUBCLASS_AT_A_LAUNCH} (argument 1)"):
        kernel(a, weights.as_subclass(_Viewing), layout)
    with _Watching(), _refused(host_values.MODE_AT_A_LAUNCH):
        kernel(a, weights, layout)
    second = kernel(a, weights, layout)
    assert second is not first
    torch.testing.assert_close(second, expected, rtol=1e-2, atol=1e-2)


class _PosingTensor(torch.Tensor, metaclass=_says_it_is(torch.Tensor)):
    """A tensor of a subclass whose class says that it is ``torch.Tensor``."""


@pytest.mark.parametrize("first", ["plain", "posing"])
@pytest.mark.parametrize("poses", ["a mode", "a tensor"])
def test_a_bind_is_asked_about_its_caller_by_builtin_objects(
    first: str, poses: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bind is asked about its caller by two functions that read builtin
    objects alone: the class of a tensor by identity
    (``tensor_utils.exact_tensor``), and a mode's class and the type of its
    ``__dict__`` before a name is asked of it
    (``tensor_utils.call_modes_held``). A call that only says that it is a
    plain one is not held: one under a stock device context that holds a
    ``__torch_function__`` of its own in a dict which denies it, and one
    with a tensor of a subclass whose class says that it is
    ``torch.Tensor`` (a membership test among classes takes it for that).
    The key is asked nothing of either, so the second call reaches the bind
    of the first, held where the first was the plain one; and a held bind,
    which asks every call the same two questions again before it launches,
    refuses the call that only says so."""
    require_cute_codegen()
    kernel = helion.kernel(
        _hosted(f"_hosted_with_{first}_first_and_{poses[2:]}_posing"),
        backend="cute",
        static_shapes=True,
        index_dtype=torch.uint32,
    )
    a, weights, ends = _tensors()
    plain = (a, weights, ends)
    calls: dict[str, tuple[Callable[[], ContextManager[object]], tuple[object, ...]]]
    if poses == "a mode":
        calls = {"plain": (contextlib.nullcontext, plain), "posing": (_denying, plain)}
        unheld = "a torch mode of the caller"
    else:
        posing = (a, weights.as_subclass(_PosingTensor), ends)
        assert type(posing[1]) in (torch.Tensor, torch.nn.Parameter)
        assert type(posing[1]) is not torch.Tensor
        calls = {
            "plain": (contextlib.nullcontext, plain),
            "posing": (contextlib.nullcontext, posing),
        }
        unheld = f"{host_values.ARGUMENT_NOT_AS_CALLED}: weights"
    with _target(GB300):
        caller, args = calls[first]
        with caller():
            bound = kernel.bind(args)
        _publish(bound)
        assert _unlisted(bound) is None
        assert _keyed_caller(bound) == _UNKEYED
        if first == "plain":
            assert _unheld(bound) is None
            assert _reach_is_proven(bound)
        else:
            assert _unheld(bound) == unheld
            assert not _reach_is_proven(bound)
        for caller, args in calls.values():
            with caller():
                assert kernel.bind(args) is bound
        reached = _launches(bound, monkeypatch)
        caller, args = calls["posing"]
        if first == "plain":
            refusal = (
                host_values.MODE_AT_A_LAUNCH
                if poses == "a mode"
                else f"{host_values.SUBCLASS_AT_A_LAUNCH} (argument 1)"
            )
            with caller(), _refused(refusal):
                kernel(*args)
            assert reached == []
        else:
            with caller():
                kernel(*args)
            assert reached == [_ids(args)]


class _Placing(DeviceContext):
    """A device context of a subclass: a torch function mode of the
    caller's, which a ``DeviceContext`` entered by its Python protocol takes
    off the stack (``with torch.device(...)``, as the compiler enters its
    own, leaves it there)."""


@pytest.mark.parametrize("compiler", ["as it is", "by the Python protocol"])
def test_the_callers_modes_are_read_where_the_bind_begins(
    monkeypatch: pytest.MonkeyPatch, compiler: str
) -> None:
    """A device context of a subclass is a torch function mode of the
    caller's. The compiler traces and lowers a kernel inside a device
    context of its own. ``with torch.device(...)``, as the compiler enters
    it, leaves the caller's on the stack; a ``DeviceContext`` that is
    entered by its Python protocol takes every device context of the
    caller's off the stack until it exits, an instance of a subclass too,
    and from inside it the caller's modes look trusted. The bind reads the
    modes where it begins (``host_values.remember_the_bind``), so its answer
    is the same under either: a bind that is made under a device context of
    a subclass is not held and a bind under the stock context is, each of a
    kernel of its own: the key of a bind holds nothing of the modes."""
    require_cute_codegen()
    device = torch.device("cpu")
    with _Placing(device):
        assert not host_modes_trusted()
        with torch.device(device):
            assert not host_modes_trusted()
        with DeviceContext(device):
            # (the caller's is off the stack until this one exits)
            assert host_modes_trusted()
        assert not host_modes_trusted()

    @contextlib.contextmanager
    def hiding(self: KernelCompiler) -> Iterator[None]:
        # ``KernelCompiler._compilation_context`` with its device context
        # entered by the Python protocol.
        with (
            torch._C._DisableAutocast(),
            HostFunction._suppress_guards_if_profiler_enabled(self.env),
            DeviceContext(self.env.device),
        ):
            yield

    if compiler == "by the Python protocol":
        monkeypatch.setattr(KernelCompiler, "_compilation_context", hiding)
    kernel = helion.kernel(
        _hosted("_hosted_under_a_device_context"),
        backend="cute",
        static_shapes=True,
        index_dtype=torch.uint32,
    )
    tensors = _tensors()
    with _target(GB300):
        with _Placing(device):
            placed = kernel.bind(tensors)
        _publish(placed)
        assert not cute_env_state(placed.env).caller_modes_held
        assert _unlisted(placed) is None
        assert _unheld(placed) == "a torch mode of the caller"
        assert not _reach_is_proven(placed)
        stocked = helion.kernel(
            _hosted("_hosted_under_a_stock_device_context"),
            backend="cute",
            static_shapes=True,
            index_dtype=torch.uint32,
        )
        with torch.device(device):
            stock = stocked.bind(tensors)
        assert cute_env_state(stock.env).caller_modes_held
        assert _unheld(stock) is None
        assert _reach_is_proven(stock)
        with _Placing(device):
            assert stocked.bind(tensors) is stock
            assert kernel.bind(tensors) is placed


class _Names(dict[str, object]):
    """A dict of a subclass, which can answer a name by code of its own."""


class _Denying(dict[str, object]):
    """A dict of a subclass that says of every name that it does not hold
    it."""

    def __contains__(self, name: object) -> bool:
        return False


def _denying() -> DeviceContext:
    """A stock device context that holds a ``__torch_function__`` of its own
    in a ``__dict__`` which denies it: asked for the name, the mode looks
    like one that runs no Python of its own inside a torch call."""
    mode = DeviceContext(torch.device("cpu"))
    own = _Denying(vars(mode))
    own["__torch_function__"] = mode.__torch_function__
    mode.__dict__ = own
    return mode


class _PosingFake(FakeTensorMode, metaclass=_says_it_is(FakeTensorMode)):
    """A ``FakeTensorMode`` of a subclass whose class says that it is the
    mode itself."""


class _Dispatching(TorchDispatchMode):
    """A torch dispatch mode of a caller's, which passes every call on."""

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: object,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        return func(*args, **(kwargs or {}))


def test_a_mode_is_trusted_by_its_class_itself() -> None:
    """Whether the torch modes of the caller of a bind run no Python of
    their own is asked by one function (``tensor_utils.call_modes_held``)
    where the bind begins (``host_values.remember_the_bind``): of each
    mode's class by identity and of its ``__dict__`` by its type, before a
    name is asked of it, and then of a known class what Helion trusts of it
    (not an instance that holds a ``__torch_dispatch__`` of its own). A
    function mode of another class than the stock device context, a
    dispatch mode of another class than Helion's, a mode whose class says
    that it is one of Helion's (which a membership test among classes takes
    for it), a device context whose attributes are in a dict of a subclass
    and one that holds a ``__torch_function__`` there which the dict denies
    are not trusted. Nor is a ``FakeTensorMode``, a stock one included,
    which the question of a host ``torch.ops`` call trusts."""
    require_cute_codegen()
    with _target(GB300):
        bound = _bind(_hosted("_hosted_for_the_modes"))
    state = cute_env_state(bound.env)

    def answers(mode: ContextManager[object]) -> set[object]:
        """What the function and the bind say under ``mode``."""
        with mode:
            host_values.remember_the_bind(bound)
            return {call_modes_held(), state.caller_modes_held}

    assert answers(contextlib.nullcontext()) == {True}
    assert answers(torch.device("cpu")) == {True}
    with torch.device("cpu"):
        # A stock fake tensor mode runs no Python of a caller's as the
        # question of a host call reads it, and is not trusted for this
        # fact: its hook hands a call to a method of the instance.
        assert answers(FakeTensorMode()) == {False}
        with FakeTensorMode():
            assert _HostModesTrustedExtractor()(()) is True
        # The dispatch mode of Helion's own under which these tests bind.
        assert answers(RejectNativeCuda()) == {True}
    renamed = DeviceContext(torch.device("cpu"))
    renamed.__dict__ = _Names(vars(renamed))
    for mode in (_Watching(), _Dispatching(), _PosingFake(), renamed, _denying()):
        assert answers(mode) == {False}
    # A mode of a known class that holds a ``__torch_dispatch__`` of its own.
    patched = FakeTensorMode()
    vars(patched)["__torch_dispatch__"] = patched.__torch_dispatch__
    assert answers(patched) == {False}
    assert answers(contextlib.nullcontext()) == {True}


def _two_loops(
    a: torch.Tensor,
    spare: torch.Tensor,
    weights: torch.Tensor,
    ends: torch.Tensor,
    tall: hl.constexpr,
) -> torch.Tensor:
    """The host code of a kernel that moves rows ahead of its group loop: a
    device loop over a constant and a size, a barrier of the language, and
    the group loop of ``_offsets``."""
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    groups, width, depth = weights.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([tall, a.size(1)], block_size=[1, None]):
        spare[r, d] = spare[r, d] + 1
    hl.barrier()
    for group, m, n in hl.tile([groups, a.size(0), width], block_size=[1, bm, bn]):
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


def test_a_barrier_between_two_device_loops_is_of_the_list() -> None:
    """The host code of a kernel of two device loops is of the list: what
    each loop iterates over, a constant among the arguments and sizes, and a
    barrier of the language between them, an expression of the host."""
    require_cute_codegen()
    a, weights, ends = _tensors()
    spare = _meta((_ROWS, _K), torch.bfloat16)
    with _target(GB300):
        bound = _bind(_two_loops, 16, tensors=(a, spare, weights, ends), index=_I32)
        assert _unlisted(bound) is None


_DEFAULT_OUTPUT = _meta((_ROWS, _N), torch.bfloat16)


def test_a_default_of_the_kernel_is_held_where_it_is_a_constant() -> None:
    """The shorter key of a call that omits a fixed default holds nothing
    of the default itself. The proof holds a constant default
    (``host_values._constant``) whether the call passes it or leaves it
    out. A tensor default prevents the proof in both cases."""
    require_cute_codegen()
    constant = helion.kernel(
        _hosted("_constant_default", parameters=", flag: hl.constexpr = False"),
        backend="cute",
        static_shapes=True,
        index_dtype=torch.uint32,
    )
    tensor = _hosted("_tensor_default", "", ", out=_DEFAULT_OUTPUT")
    tensors = _tensors()
    with _target(GB300):
        for args in ((), (True,)):
            bound = constant.bind((*tensors, *args))
            assert _unheld(bound) is None
            assert _reach_is_proven(bound)
            assert constant.bind((*tensors, *args)) is bound
        for args in ((), (_meta((_ROWS, _N), torch.bfloat16),)):
            bound = _bind(tensor, *args)
            assert _unlisted(bound) is None
            assert _unheld(bound) == f"{host_values.DEFAULT_NOT_HELD}: out"
            assert _keyed_caller(bound) == _UNKEYED
            assert not _reach_is_proven(bound)


def test_a_specialized_plain_int_opens_only_guarded_offset_pairs() -> None:
    require_cute_codegen()
    function = _hosted(
        "_specialized_int_default",
        statements="width = hl.specialize(repeat)\n"
        + _ALLOCATED.replace("a.dtype", "out_dtype"),
        parameters=', repeat: int = 2, out_dtype: torch.dtype = torch.bfloat16, tag: str = "{rows}"',
    )
    kernel = helion.kernel(
        function, backend="cute", static_shapes=True, index_dtype=torch.int32
    )
    plain = _hosted("_plain_int_default", parameters=", repeat: int = 2")
    args = _tensors(
        a=_meta((128, 512), torch.bfloat16),
        weights=_meta((4, 512, 512), torch.bfloat16),
        ends=_meta((5,), torch.int64),
    )
    with _target(GB300):
        two = kernel.bind(args)
        three = kernel.bind((*args, 3))
        assert kernel.bind((*args, 2)) is two and kernel.bind(args) is two
        assert two is not three
        assert _unheld(two) is not None and not _reach_is_proven(two)
        assert _unheld(three) is not None and not _reach_is_proven(three)
        # A static AOT guard checks tensor metadata. The specialized
        # integer pair also needs the ordinary per-call scalar check.
        assert two.host_function is not None
        with (
            two.env as env,
            two.host_function,
            env.without_per_call_facts(static_aot=True),
            patch.object(
                host_values, "has_static_worklist_call_guard", return_value=True
            ),
        ):
            assert not _index_reach_proven(env, scalar_worklist=True)
        assert two.config_spec.tcgen05.grouped_offset_m_pair_reopened
        plain_bound = _bind(plain, tensors=args, index=torch.int32)
        assert _unheld(plain_bound) is not None
        assert not plain_bound.config_spec.tcgen05.grouped_offset_m_pair_reopened

        default = two.config_spec.default_config()
        pair = next(
            config
            for config in two.config_spec.compiler_seed_configs
            if config.block_sizes[0] == 256
            and config.get("tcgen05_cluster_m") == 2
            and config.get("tcgen05_grouped_mode") == "worklist_nm"
        )
        key = "tcgen05_grouped_specialized_int"
        assert pair.get(key) is True
        unmarked = helion.Config.from_dict(
            {k: v for k, v in pair.config.items() if k != key}
        )
        assert key not in two.config_spec.normalized_config(unmarked)
        generation = ConfigGeneration(two.config_spec)
        flat = generation.flatten(unmarked)
        flat[generation.block_size_indices[0]] = 128
        repaired = generation.unflatten(flat)
        assert repaired.block_sizes[0] == 256 and repaired.get(key) is True
        overridden = ConfigGeneration(
            two.config_spec, overrides=unmarked.config
        ).layer_overrides(default)
        assert overridden.get(key) is True
        with pytest.raises(
            helion.exc.InvalidConfig,
            match="requires tcgen05_grouped_specialized_int=True",
        ):
            ConfigGeneration(
                two.config_spec, overrides={**unmarked.config, key: False}
            ).layer_overrides(default)
        too_small = helion.Config.from_dict(
            {**unmarked.config, "block_sizes": [128, *unmarked.block_sizes[1:]]}
        )
        proposed, _ = two.config_spec.search_proposal(too_small)
        assert proposed.block_sizes[0] == 256 and proposed.get(key) is True
        already_marked = helion.Config.from_dict({**too_small.config, key: True})
        repaired_marked, _ = two.config_spec.search_proposal(already_marked)
        assert (
            repaired_marked.block_sizes[0] == 256 and repaired_marked.get(key) is True
        )
        with pytest.raises(
            helion.exc.BackendUnsupported, match="specialized integer differs"
        ):
            two.compile_config(repaired)(
                *args, repeat=3, _launcher=lambda *items, **kw: pytest.fail("launched")
            )
        legacy = two.compile_config(unmarked)
        default_raw = two.compile_config(default)
        pair_raw = two.compile_config(pair)
        other_raw = three.compile_config(pair)
        assert "_cute_check_held_grouped_call" not in default_raw.__code__.co_names
        assert "_cute_check_held_grouped_call" in pair_raw.__code__.co_names
        assert two.env.backend.guard_launches(two, default_raw) is default_raw
        # The generic config and the pre-search dispatch keep accepting a
        # pass-through mode. Each candidate checks the facts it actually uses.
        with _Dispatching():
            host_values.refuse_an_unheld_search(two, args)
            default_raw(*args, _launcher=lambda *items, **kw: None)
            legacy(*args, _launcher=lambda *items, **kw: None)
            with pytest.raises(helion.exc.BackendUnsupported, match="torch mode"):
                pair_raw(*args)

        class IntWithComparison(int):
            def __eq__(self, other):
                raise AssertionError("do not call the subclass's comparison")

        with patch.object(
            torch, "empty", side_effect=AssertionError("allocation before the guard")
        ):
            for incorrect in (3, True, IntWithComparison(2)):
                for by_keyword in (False, True):
                    with pytest.raises(
                        helion.exc.BackendUnsupported,
                        match="specialized integer differs",
                    ):
                        if by_keyword:
                            pair_raw(*args, repeat=incorrect)
                        else:
                            pair_raw(*args, incorrect)
            with pytest.raises(
                helion.exc.BackendUnsupported, match="specialized integer differs"
            ):
                other_raw(*args)
            with pytest.raises(helion.exc.BackendUnsupported, match="constant differs"):
                pair_raw(*args, out_dtype=torch.float32)
            with pytest.raises(helion.exc.BackendUnsupported, match="constant differs"):
                pair_raw(*args, out_dtype=hl.constexpr(torch.bfloat16))
            with pytest.raises(helion.exc.BackendUnsupported, match="constant differs"):
                pair_raw(*args, tag="{other}")
            with (
                patch.object(
                    args[0],
                    "size",
                    side_effect=AssertionError("called the tensor's own size"),
                ),
                pytest.raises(
                    helion.exc.BackendUnsupported, match="callable instance attribute"
                ),
            ):
                pair_raw(*args)
        calls = []
        pair_raw(*args, repeat=2, _launcher=lambda *items, **kw: calls.append(1))
        other_raw(*args, repeat=3, _launcher=lambda *items, **kw: calls.append(3))
        assert calls == [1, 3]

        # A checked saved winner cannot outlive the launch proof. The explicit
        # unmarked config keeps its legacy export and ordinary mode behavior.
        for context in (
            two.env.without_per_call_facts(),
            two.env.without_per_call_facts(static_aot=True),
            inductor_call_facts(two, symbolic_input_layouts=False),
        ):
            with context:
                with pytest.raises(helion.exc.InvalidConfig, match="per-call checks"):
                    two.to_code(pair)
                source = two.to_code(unmarked)
                assert "_cute_check_held_grouped_call(" not in source
                assert "device_layout_dtype" not in source
        # M,N describes the same logical 256 rows with a physical M128 MMA.
        mn = next(
            seed
            for seed in two.config_spec.compiler_seed_configs
            if seed.get(key)
            and seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            and seed.get("tcgen05_cluster_m") == 2
            and seed.get("tcgen05_grouped_worklist_source_m_tile") == 128
        )
        mn_raw = two.compile_config(mn)
        with pytest.raises(
            helion.exc.BackendUnsupported, match="specialized integer differs"
        ):
            mn_raw(
                *args, repeat=3, _launcher=lambda *items, **kw: pytest.fail("launched")
            )


@pytest.mark.cuda
def test_specialized_offset_pair_runs_and_checks_the_scalar_on_device() -> None:
    _require_tcgen05_device()
    fn = _hosted(
        "_specialized_int_device",
        statements="width = hl.specialize(repeat)\n" + _ALLOCATED,
        parameters=", repeat: int = 2",
    )
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, index_dtype=torch.int32
    )
    a = torch.ones((128, 512), dtype=torch.bfloat16, device=DEVICE)
    groups = torch.arange(1, 5, device=DEVICE, dtype=torch.bfloat16)
    weights = groups[:, None, None].expand(4, 512, 512).contiguous()
    offsets = torch.arange(0, 129, 32, dtype=torch.int64, device=DEVICE)
    args = (a, weights, offsets)
    bound = kernel.bind(args)
    pairs = [
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.block_sizes[0] == 256
        and seed.get("tcgen05_cluster_m") == 2
        and seed.get("tcgen05_grouped_mode") == "worklist_nm"
    ]
    if not pairs:
        pytest.skip("no grouped 256-row CTA pair on this device")
    raw = bound.compile_config(pairs[0])
    result = raw(*args)
    expected = (groups.repeat_interleave(32)[:, None] * 512).expand_as(result)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    with pytest.raises(
        helion.exc.BackendUnsupported, match="specialized integer differs"
    ):
        raw(*args, repeat=3)


def test_a_kernel_with_a_key_function_has_no_held_bind() -> None:
    """A key function of the kernel's (``key=``) is code of the caller's
    that runs with the arguments in its hands where the key of a call is
    taken, before the bind is made. No bind of such a kernel is held, and
    its key gets no fact about the caller."""
    require_cute_codegen()
    function = _hosted("_keyed_by_a_function")
    with _target(GB300):
        bound = _bind(function, key=lambda a, weights, ends: 0)
        assert _unlisted(bound) is None
        assert _unheld(bound) == host_values.KEY_FUNCTION
        assert _keyed_caller(bound) == _UNKEYED
        assert not _reach_is_proven(bound)
        assert _unheld(_bind(function)) is None


def test_a_later_call_with_a_method_assigned_to_a_tensor_is_not_modelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stated limit of what a held bind asks of a later call
    (KNOWN_GAPS.md,
    cute-held-bind-launches-a-tensor-with-a-method-of-its-own): a method
    that the caller has assigned to the instance of a plain tensor, which a
    launch finds on the instance first. The call that a bind is made for is
    not held with such a tensor
    (``test_an_argument_is_held_where_the_trace_has_what_a_launch_reads``).
    A later call with one has the class, the metadata and the modes of any
    other call, reaches the held bind and is launched: an attribute of a
    tensor's own is not asked of a later call, since plain tensors of
    torch's own carry them (an ``nn.Buffer``, a tensor that Dynamo marked),
    and those launch too."""
    require_cute_codegen()
    kernel = helion.kernel(
        _hosted("_hosted_for_a_later_call"),
        backend="cute",
        static_shapes=True,
        index_dtype=torch.uint32,
    )
    a, weights, ends = _tensors()
    with _target(GB300):
        bound = kernel.bind((a, weights, ends))
        _publish(bound)
        assert _unheld(bound) is None
        assigned = _meta((_ROWS, _K), torch.bfloat16)
        vars(assigned)["new_empty"] = lambda *args, **kwargs: None
        buffer = torch.nn.Buffer(_meta((_ROWS, _K), torch.bfloat16))
        assert type(buffer) is torch.Tensor and vars(buffer)
        marked = _meta((_ROWS, _K), torch.bfloat16)
        vars(marked)["_dynamo_dynamic_indices"] = set()
        reached = _launches(bound, monkeypatch)
        for later in (assigned, buffer, marked):
            assert kernel.bind((later, weights, ends)) is bound
            kernel(later, weights, ends)
        assert reached == [
            _ids((later, weights, ends)) for later in (assigned, buffer, marked)
        ]


def test_the_reach_of_32_bit_row_indices_ends_at_the_last_signed_offset() -> None:
    """The reach of 32-bit row indices is the signed range, ``2**31 - 1``
    elements, for unsigned ones too: the DSL adds an element's offset to a
    pointer as a signed number. 64-bit row indices have no limit. An ``a``
    whose last element lies at the last offset within reach leaves the
    bind proven; offsets whose last entry lies one element further,
    ``2**31`` from the first (four steps of ``2**29``), do not, although the
    bind is held: every input counts, not the layout alone."""
    require_cute_codegen()
    apart = (2**31 - _K) // (_ROWS - 1)
    assert (_ROWS - 1) * apart + _K - 1 == 2**31 - 1
    function = _hosted("_hosted_at_the_reach")
    with _target(GB300):
        for index in (_I32, torch.uint32):
            within = _bind(
                function,
                tensors=_tensors(a=_meta((_ROWS, _K), torch.bfloat16, apart)),
                index=index,
            )
            with within.env as env:
                assert _index_reach_limit(env) == 2**31 - 1
            assert _unheld(within) is None
            assert _reach_is_proven(within)
            beyond = _bind(
                function,
                tensors=_tensors(ends=_meta((_GROUPS + 1,), _I64, 2**29)),
                index=index,
            )
            assert _unheld(beyond) is None
            assert not _reach_is_proven(beyond)
        for index in (_I64, torch.uint64):
            wide = _bind(
                function,
                tensors=_tensors(ends=_meta((_GROUPS + 1,), _I64, 2**29)),
                index=index,
            )
            with wide.env as env:
                assert _index_reach_limit(env) is None
            assert _reach_is_proven(wide)


def test_the_output_counts_toward_the_reach_as_the_inputs_do() -> None:
    """The tensors a kernel allocates are addressed as its inputs are, and
    the index type does not count them: the output of the offsets kernel has
    the rows of ``a`` by the weights' output columns, which can be more
    elements than any input has. With 1024 output columns every input here
    is within the reach of 32-bit row indices. Over ``2**21`` rows of ``a``
    the output's last element lies ``2**31 - 1`` elements from its first,
    the last offset within reach, and the bind is proven. Over ``2**22``
    rows it lies ``2**32 - 1`` elements from the first, and the bind is
    not."""
    require_cute_codegen()
    weights = _meta((_GROUPS, 1024, _K), torch.bfloat16)
    function = _hosted("_hosted_with_a_large_output")
    with _target(GB300):
        within = _bind(
            function, tensors=_tensors(_meta((2**21, _K), torch.bfloat16), weights)
        )
        assert _unheld(within) is None
        assert _reach_is_proven(within)
        beyond = _bind(
            function, tensors=_tensors(_meta((2**22, _K), torch.bfloat16), weights)
        )
        assert _unheld(beyond) is None
        assert not _reach_is_proven(beyond)


def test_an_outer_traces_stride_proves_no_reach() -> None:
    """An input bound from an outer trace has that trace's sizes and strides,
    and a symbolic one has no value that the bind fixes. Over offsets that
    are an outer trace's FakeTensor with a symbolic stride the bind is not
    held (the trace has no argument of a call to show), and its reach is not
    proven: where the stride is ``2**29`` and where it is 2 there."""
    require_cute_codegen()
    function = _hosted("_hosted_in_an_outer_trace")
    with _target(GB300):
        for apart in (2**29, 2):
            bound = _bind(
                function, tensors=_tensors(ends=_outer_trace_offsets(_I64, apart))
            )
            assert _unlisted(bound) is None
            assert _unheld(bound) == f"{host_values.ARGUMENT_NOT_AS_CALLED}: ends"
            assert not _reach_is_proven(bound)
            assert bound.host_function is not None
            traced = bound.host_function.params.arguments
            with bound.env as env, bound.host_function:
                assert cute_mma._proven_span(env, traced["a"]) == _ROWS * _K - 1
                assert cute_mma._proven_span(env, traced["ends"]) is None


def test_a_stride_that_does_not_hold_proves_no_reach() -> None:
    """A concrete stride is the trace's, and it is the stride of every call
    only where the traced strides hold
    (``CompileEnvironment.traced_strides_hold``): code generated without
    the bind's dispatch guards for an input at any strides
    (``CompileEnvironment.without_dispatch_guards``, as Inductor renders a
    graph that keeps them symbolic) has that input's stride as a placeholder
    read it. There the offsets kernel, proven at its bind over contiguous
    operands, has nothing proven; without the dispatch guards for inputs at
    the traced strides it stays proven."""
    require_cute_codegen()
    a, weights, ends = _tensors()
    operands = {"a": a, "weights": weights, "ends": ends}
    with _target(GB300):
        bound = _bind(_hosted("_hosted_at_any_strides"), tensors=(a, weights, ends))
        assert _unheld(bound) is None
        assert _reach_is_proven(bound)
        any_strides = tensor_input_sources(operands, [a])
        assert len(any_strides) == 1
        with bound.env.without_dispatch_guards():
            assert _reach_is_proven(bound)
        with bound.env.without_dispatch_guards(any_strides):
            assert not _reach_is_proven(bound)


# The group ends that ``_ends_of_the_module`` reads in place of an argument:
# a module global, which a device loop reads at each launch.
_GLOBAL_ENDS = _meta((_GROUPS + 1,), _I64)


def _ends_of_the_module(a: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``_offsets`` over group ends that the device loop reads from the
    module's scope."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = _GLOBAL_ENDS[g]
        size = _GLOBAL_ENDS[g + 1] - _GLOBAL_ENDS[g]
        rows = start + m.index
        live = m.index < size
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(out, [rows, n], accum.to(out.dtype), extra_mask=live[:, None])
    return out


def test_a_tensor_of_the_modules_scope_proves_no_reach() -> None:
    """A tensor that a device loop reads from the module's scope is no
    construct of the host code, which the list does not ask of a loop's
    body. It is asked of the tensors (``cute_mma._proven_span``): the
    generated code reads the tensor behind the name at each launch, at
    whatever sizes and strides it has then, and no key holds it."""
    require_cute_codegen()
    a, weights, _ = _tensors()
    with _target(GB300):
        bound = _bind(_ends_of_the_module, tensors=(a, weights))
        assert _unlisted(bound) is None
        assert any(
            bound.env.tensor_input_source(tensor) is None
            for tensor in bound.env.input_sources
        )
        assert not _reach_is_proven(bound)


def test_the_proof_asks_its_own_conditions_whatever_is_settled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What ``key_host_values_pass`` settles decides two conditions of the
    proof ahead of the proof: it keys a caller only under static shapes, and
    a bind whose trace took a tensor that no argument supplies has no example
    of that tensor to show its class. The proof asks both itself all the
    same, so that a bind which a later change settles as held is proven no
    sooner. With the settled answer replaced by None, the offsets kernel is
    still not proven where it is bound without static shapes to operands
    whose every size and stride the bind keeps a literal within reach (as
    Inductor's lowering binds the placeholders of a graph of static sizes,
    ``lower_helion_kernel``), nor where its device loop reads its group ends
    from the module's scope, nor where the rows of its output lie an integer
    argument apart: a stride that the trace holds as a symbol, whatever the
    argument is at the bind (2, or 1, for which a question of the planner
    replaces the symbol by the number in torch's environment)."""
    require_cute_codegen()
    operands = (
        torch.zeros((_ROWS, _K), dtype=torch.bfloat16),
        torch.zeros((_GROUPS, _N, _K), dtype=torch.bfloat16),
        torch.tensor(_FORMS["offsets"][1], dtype=_I64),
    )
    for operand in operands:
        setattr(operand, HELION_STATIC_DIMS_ATTR, frozenset(range(operand.dim())))
    with _target(GB300):
        placeholders = helion.kernel(
            _hosted("_hosted_over_placeholders"),
            backend="cute",
            static_shapes=False,
            index_dtype=torch.uint32,
        )._bind_isolated(operands)
        assert all(
            isinstance(extent, int)
            for tensor in placeholders.env.input_sources
            for extent in (*tensor.shape, *tensor.stride())
        )
        a, weights, _ = _tensors()
        over_a_global = _bind(_ends_of_the_module, tensors=(a, weights))
        for bound in (placeholders, over_a_global):
            assert _unlisted(bound) is None
            assert _unheld(bound) is not None
            monkeypatch.setattr(cute_env_state(bound.env), "unheld_host_value", None)
            assert not _reach_is_proven(bound)
        spaced = _hosted(
            "_hosted_spaced_by_an_argument",
            "out = torch.empty_strided(\n"
            "    (a.size(0), weights.size(1)),\n"
            "    (spacing * weights.size(1), 1),\n"
            "    dtype=a.dtype,\n"
            "    device=a.device,\n"
            ")\n",
            ", spacing: int",
        )
        for spacing in (2, 1):
            bound = _bind(spaced, spacing)
            assert bound.host_function is not None
            (output,) = (
                tensor
                for tensor in bound.host_function.tensor_to_origin
                if not isinstance(tensor.stride(0), int)
            )
            assert output.shape == (_ROWS, _N)
            assert _unheld(bound) is not None
            monkeypatch.setattr(cute_env_state(bound.env), "unheld_host_value", None)
            assert not _reach_is_proven(bound)


def test_only_a_bind_that_a_planner_can_prove_is_asked_about_its_caller() -> None:
    """A bind is asked about its caller where a planner can hand it the
    proof: a kernel with a grouped layout, under static shapes and row
    indices with a limit, whose host code is of the list. Every other bind
    is not asked and has no proof: one whose host code is not of the list
    (a name of the module's scope; an allocation without static shapes,
    whose sizes are symbols), one without static shapes whose host code
    allocates nothing, and one under 64-bit row indices, which reach every
    element whoever calls. It is asked ahead of the search gate, which
    makes a kernel a tcgen05 candidate by proofs that ask: the kernel over
    float32 operands, which is none in the end, is asked too. No bind's key
    gets anything by it."""
    require_cute_codegen()
    function = _hosted("_hosted_for_its_key")
    given = _hosted("_hosted_into_its_argument", "", ", out")
    output = _meta((_ROWS, _N), torch.bfloat16)
    with _target(GB300):
        bound = _bind(function)
        assert bound.config_spec.tcgen05.search_enabled
        assert _keyed_caller(bound) == _UNKEYED
        assert _unheld(bound) is None
        single = _bind(
            function,
            tensors=(
                _meta((_ROWS, _K), torch.float32),
                _meta((_GROUPS, _N, _K), torch.float32),
                _meta((_GROUPS + 1,), _I64),
            ),
        )
        assert not single.config_spec.tcgen05.search_enabled
        assert _keyed_caller(single) == _UNKEYED
        assert _unheld(single) is None
        refused = _bind(
            _hosted(
                "_hosted_by_the_module",
                _REFUSED["a name of the module"][0] + _ALLOCATED,
            )
        )
        assert _unheld(refused) == _unlisted(refused) == "_FOUR"
        assert _keyed_caller(refused) == _UNKEYED
        dynamic = _bind(function, static=False)
        allocation = _ALLOCATED.strip().removeprefix("out = ")
        assert _unheld(dynamic) == _unlisted(dynamic) == allocation
        assert _keyed_caller(dynamic) == _UNKEYED
        for static in (True, False):
            literal = _bind(given, output, static=static)
            assert _unlisted(literal) is None
            assert _unheld(literal) == (
                None if static else host_values.CALLER_NOT_KEYED
            )
            assert _keyed_caller(literal) == _UNKEYED
            assert _reach_is_proven(literal) == static
        wide = _bind(function, index=_I64)
        assert wide.config_spec.tcgen05.search_enabled
        assert _unlisted(wide) is None
        assert _unheld(wide) == host_values.CALLER_NOT_KEYED
        assert _keyed_caller(wide) == _UNKEYED
        assert _reach_is_proven(wide)


def _asked(bound: BoundKernel[object]) -> bool:
    """Whether the bind's kernel is of the kind that is named ahead
    of the first plan that reads the proof (``index_reach_is_asked``)."""
    assert bound.host_function is not None
    with bound.env, bound.host_function:
        return index_reach_is_asked(bound.host_function.device_ir)


def test_a_bind_whose_layout_no_schedule_reads_keeps_every_seed_it_had() -> None:
    """Into a caller's output that no guard covers, the planner gives a held
    bind no immutable input descriptor, and the N,M seeds on one are not
    listed for it (``_nm_seeds_on_admitted_inputs``): under signed 32-bit
    row indices, which read the layout, the kernel is listed no one-CTA
    worklist. A bind whose layout no worklist schedule reads is served
    nothing by a shorter list: each of its worklist configs is refused where
    it is compiled, and it keeps the seeds it had, every one and in their
    order. Under unsigned row indices the kernel's list is the one it has
    under 64-bit row indices, where no bind is held and each keeps the plan
    it had, the one-CTA worklists among them."""
    require_cute_codegen()
    given = _hosted("_hosted_into_an_output_it_is_given", "", ", out")
    output = _meta((_ROWS, _N), torch.bfloat16)
    with _target(GB300):
        unread, kept, read = (
            _bind(given, output, index=index).config_spec.compiler_seed_configs
            for index in (torch.uint32, _I64, torch.int32)
        )
    assert unread == kept
    assert any(seed["tcgen05_cluster_m"] == 1 for seed in unread)
    assert not any(seed["tcgen05_cluster_m"] == 1 for seed in read)


def test_the_caller_is_asked_where_the_device_ir_is_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What follows the complete device IR plans by it, and the search gate
    makes a kernel a tcgen05 candidate by proofs that may ask whether its
    reach is proven. So a bind's answer is settled, and its caller asked,
    ahead of the first stage after it. Asked before it, the
    proof holds nothing."""
    require_cute_codegen()
    seen = []

    def record(func: object, device_ir: object, analysis: object) -> None:
        env = CompileEnvironment.current()
        seen.append(
            (
                cute_env_state(env).unheld_host_value,
                env.torch_mode_sensitive,
                _index_reach_proven(env),
            )
        )

    for stage in (
        DeviceIRStage.BEFORE_GRAPH_LOWERINGS,
        DeviceIRStage.AFTER_EPILOGUE_SUBTILE_DETECTION,
    ):
        monkeypatch.setitem(
            ir_passes._STAGE_PASSES, stage, (record, *ir_passes._STAGE_PASSES[stage])
        )
    with _target(GB300):
        bound = _bind(_hosted("_hosted_through_the_stages"))
    assert seen == [("unjudged", False, False), (None, False, True)]
    assert _unheld(bound) is None


def test_nothing_is_proven_where_no_host_function_is_current() -> None:
    """A proof is of a bind's host code. Asked where no host function is
    being compiled (a check of a config that is called on its own), under
    row indices with a limit, there is no host code to hold and nothing is
    proven."""
    require_cute_codegen()
    with _target(GB300):
        bound = _bind(_hosted("_hosted_and_asked_alone"))
        assert _reach_is_proven(bound)
        with bound.env as env:
            assert not HostFunction.has_current()
            assert not _index_reach_proven(env)


def test_the_host_code_is_judged_before_a_pass_rewrites_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The list is about the host code as the trace typed it, and a pass may
    rewrite that code in place: the half-precision atomic output promotion
    turns the ``dtype=`` of an allocation that an atomic add accumulates
    into, into a ``torch.float32`` that the trace never typed, which is no
    construct of the list. With that rewrite applied to an allocation of
    this bind in the stage where the promotion applies it, between the two
    passes of the proof, the bind keeps the answer from before its passes
    and is held; asked again of the code as the pass left it, the list
    refuses the element type."""
    require_cute_codegen()
    statements = _ALLOCATED + (
        "sums = torch.zeros((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)\n"
    )
    function = _hosted("_hosted_before_the_passes", statements, returned="(out, sums)")

    def promote(func: HostFunction | None, device_ir: object, analysis: object) -> None:
        assert func is not None
        rewrite_cute_half_atomic_output_allocations(func, {"sums": torch.float32})

    stage = DeviceIRStage.BEFORE_GRAPH_LOWERINGS
    monkeypatch.setitem(
        ir_passes._STAGE_PASSES, stage, (promote, *ir_passes._STAGE_PASSES[stage])
    )
    with _target(GB300):
        bound = _bind(function)
        assert _unlisted(bound) is None
        assert _unheld(bound) is None
        assert bound.host_function is not None
        with bound.env, bound.host_function:
            assert host_values.unheld_host_value() == "torch.float32"


def _gemm_by_literals(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for m, n in hl.tile([256, 128]):
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(128):
            accum = torch.addmm(accum, a[m, k], b[k, n])
        out[m, n] = accum.to(out.dtype)
    return out


def _gemm_by_sizes(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for m, n in hl.tile([a.size(0), b.size(1)]):
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            accum = torch.addmm(accum, a[m, k], b[k, n])
        out[m, n] = accum.to(out.dtype)
    return out


# A GEMM of 256 by 128 by 128 by where its extents come from.
_PLAIN_GEMMS: dict[str, Callable[..., torch.Tensor]] = {
    "literals": _gemm_by_literals,
    "sizes": _gemm_by_sizes,
}


@pytest.mark.parametrize("extents", list(_PLAIN_GEMMS))
def test_a_kernel_without_a_grouped_layout_keeps_its_key(extents: str) -> None:
    """The binds that are asked about their caller ahead of the first plan
    that reads the proof are those of a kernel with a grouped layout
    (``index_reach_is_asked``). A plain GEMM under static shapes and int32
    row indices whose host code is of the list, a tcgen05 candidate, is not
    asked and has no proof, and its key is the one that it had."""
    require_cute_codegen()
    shapes = ((256, 128), (128, 128), (256, 128))
    plain = tuple(_meta(shape, torch.bfloat16) for shape in shapes)
    wrapped = tuple(
        _meta(shape, torch.bfloat16).as_subclass(_Viewing) for shape in shapes
    )
    kernel = helion.kernel(
        _PLAIN_GEMMS[extents], backend="cute", static_shapes=True, index_dtype=_I32
    )
    with _target(GB300):
        bound = kernel.bind(plain)
        assert bound.config_spec.tcgen05.search_enabled
        assert _unlisted(bound) is None
        assert not _asked(bound)
        assert _unheld(bound) == host_values.CALLER_NOT_KEYED
        assert _keyed_caller(bound) == _UNKEYED
        assert not _reach_is_proven(bound)
        bound.to_code(
            bound.config_spec.normalized_config(helion.Config(block_sizes=[16, 16, 16]))
        )
        extras = _cache_extras(kernel, bound, plain)
        assert kernel.bind(wrapped) is bound
        assert _cache_extras(kernel, bound, wrapped) == extras
        with _Watching():
            assert kernel.bind(plain) is bound
            assert _cache_extras(kernel, bound, plain) == extras


def _cache_extras(
    kernel: Kernel[object], bound: BoundKernel[object], args: Sequence[object]
) -> tuple[object, ...]:
    """What the key of a bind's entry in the autotuner's cache holds of a
    call beside the arguments' metadata (``LocalAutotuneCache._generate_key``
    takes it from this key)."""
    return kernel._create_bound_kernel_cache_key(
        bound, tuple(args), kernel._base_specialization_key(args)
    ).extra_results


def test_a_plain_contraction_is_read_as_the_search_gate_reads_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``index_reach_is_asked`` reads a kernel's operands in the order of the
    search gate (``analyze_cute_mma_node``): the grouped reading is asked only
    of operands that the plain reading does not take. So a plain GEMM that is
    a tcgen05 candidate binds without the grouped reading being run at all."""
    require_cute_codegen()

    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("the grouped reading must not run")

    shapes = ((256, 128), (128, 128), (256, 128))
    kernel = helion.kernel(
        _gemm_by_sizes, backend="cute", static_shapes=True, index_dtype=_I32
    )
    with _target(GB300):
        monkeypatch.setattr(
            cute_mma, "_analyze_rank3_rhs_grouped_search_operands", never
        )
        bound = kernel.bind(tuple(_meta(shape, torch.bfloat16) for shape in shapes))
        assert bound.config_spec.tcgen05.search_enabled
        assert not _asked(bound)
        assert _unheld(bound) == host_values.CALLER_NOT_KEYED


@pytest.mark.parametrize("specialized_int", [False, True])
def test_a_module_without_the_binds_dispatch_is_generated_without_the_proof(
    monkeypatch: pytest.MonkeyPatch,
    specialized_int: bool,
) -> None:
    """The proof is of the calls that come through the kernel's dispatch,
    which holds each to the bind's key. A dependency-free export is
    launched by a launcher of its own, which validates the element types,
    sizes and strides of its arguments and holds no key: while its code is
    generated nothing is proven
    (``CompileEnvironment.per_call_facts_enforced``), and the proof holds
    again for the bind's own code. Inductor launches the code that it
    renders of a bind from its graph, past the bind's dispatch and what a
    held bind asks of every call (``host_values.refuse_unheld_launches``):
    nothing is proven while it renders either (``inductor_call_facts``)."""
    require_cute_codegen()
    enforced = []
    begin = CuteBackend.before_codegen

    def record(self: CuteBackend, bound: BoundKernel[object], config: object) -> None:
        enforced.append(bound.env.per_call_facts_enforced)
        begin(self, bound, config)

    monkeypatch.setattr(CuteBackend, "before_codegen", record)
    # (the export's module is assembled from launches that a device captures;
    # this test reads the code generation ahead of it)
    monkeypatch.setattr(
        output_code_utils,
        "build_dependency_free_code",
        lambda bound, options, imports, body: body,
    )
    with _target(GB300):
        function = (
            _hosted(
                "_default_int_and_exported",
                statements="width = hl.specialize(repeat)\n" + _ALLOCATED,
                parameters=", repeat: int = 2",
            )
            if specialized_int
            else _hosted("_hosted_and_exported")
        )
        bound = _bind(function)
        plain = bound.config_spec.normalized_config(
            helion.Config(block_sizes=[128, 64, 64])
        )
        assert _reach_is_proven(bound) == (not specialized_int)
        with bound.env.without_per_call_facts():
            assert not _reach_is_proven(bound)
        assert _reach_is_proven(bound) == (not specialized_int)
        ordinary = bound.to_code(plain)
        detached = bound.to_code(
            plain, options=OutputCodeOptions(allow_helion_deps=False)
        )
        assert "_cute_check_held_grouped_call(" not in ordinary
        assert "_cute_check_held_grouped_call(" not in detached
        bound.to_code(plain)
        assert enforced == [True, False, True]
        assert bound.env.per_call_facts_enforced
        with inductor_call_facts(bound, symbolic_input_layouts=False):
            assert not bound.env.per_call_facts_enforced
            assert not _reach_is_proven(bound)
        assert _reach_is_proven(bound) == (not specialized_int)
