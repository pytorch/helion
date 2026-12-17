"""A dense tcgen05 GEMM asks the bind's TensorMap proofs again of the layout
of each launch.

The bind loads an operand or an auxiliary input, and stores the output,
through TMA only where it proves a TensorMap over the tensor: a 16-byte base,
one unit stride, every other stride a 16-byte multiple
(``cute_mma._tcgen05_tma_tensor_is_aligned``), and it stages the tile along
the contiguous axis, which the wrapper plan records. ``Kernel`` binds each
layout anew, so a call of the kernel never launches a layout other than the
proved one. The bound host function handed tensors laid out otherwise would
build the bind's maps over them, so every static map of the dense plans is
asked again of the launch (``plan_facts.Tcgen05StaticTensorMap``): by the
wrapper's emitter where the launch's key bakes the layout, by the launcher's
marshalling where the key keeps the layout a runtime value. The stride of a
dimension of one element addresses nothing: a key that bakes it is asked
nothing of it, and where it stays a runtime value it is asked as the bind's
proof asks it. Two kinds of map take their extents from the plan and not
from the launch's tensor, which then has to hold them: a radix store's, and
that of a destination larger than the GEMM.

Nothing here is launched. Each case hands the generated host function its
operands on a CPU and marshals the launch as the launcher does
(``launcher._build_cute_schema_and_args``, then the wrapper of every plan for
that key), with host pointers for device ones.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

import helion
from helion._compiler.cute.grouped_row_union import PAIRED_CLC_SCHEDULE
from helion._compiler.cute.grouped_row_union import TRANSPOSED_SCHEDULE
from helion._compiler.cute.tcgen05_constants import TCGEN05_AUX_LOAD_MODE_EPI_TMA
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_cp_async_a import residual_gemm
from helion._testing.cute_dense_tcgen05 import batched_gemm
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import column_major_args
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_dense_tcgen05 import scaled_bmm_args
from helion._testing.cute_dense_tcgen05 import scaled_bmm_into
from helion._testing.cute_dense_tcgen05 import scaled_mm_column_major
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_launcher import mock_cute_launcher_runtime
from helion._testing.cute_radix_store import ONE_CTA_CONFIG
from helion._testing.cute_radix_store import head_split_args
from helion._testing.cute_radix_store import head_split_mm
from helion.exc import BackendUnsupported
import helion.language as hl
from helion.runtime.cute import arg_signature
from helion.runtime.cute import launch_descriptor
from helion.runtime.cute import launcher
from helion.runtime.cute import plan_facts

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Sequence
    from pathlib import Path

    # A launch's key; the strides (in elements) and the elements past a
    # 16-byte boundary of a tensor laid out otherwise; a launch of a form.
    _Key = tuple[tuple[object, ...], ...]
    _Change = Callable[[torch.Tensor], tuple[list[int], int]]
    _Launch = tuple[str, str | None, _Change | None, str | None]
    # Outputs by name: a part of the bind's output or an allocation, by sizes.
    _Outputs = dict[str, tuple[str, tuple[int, ...]]]

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

CPU_DEVICE = "cpu"

# The word of each static map in its refusals, and the kinds of refusal: of a
# base, of the strides of a tensor that the map takes as laid out, of the
# layout of a radix store's output, which the map takes from its bind, of a
# destination with fewer rows or columns than the GEMM that the map covers,
# and of extents and strides that the driver's encoder does not take.
_MAPS = {"A": "A/B", "B": "A/B", "the aux input": "aux", "the output": "output"}
_KINDS = {
    "base": "require 16-byte-aligned bases",
    "strides": (
        "require the binding's contiguous axis and 16-byte-aligned outer strides"
    ),
    "bound": (
        "over a hierarchical (view/permute) destination require the binding's layout"
    ),
    "extents": "over a destination larger than the GEMM require one that holds",
    "encoder": (
        "take 1 to 2**32 elements along each dimension and outer strides under "
        "2**40 bytes"
    ),
}
_REFUSALS = {
    f"tcgen05 {maps} TensorMaps {text}"
    for maps in _MAPS.values()
    for text in _KINDS.values()
}


def _refusal(maps: str, kind: str | None) -> str | None:
    """The refusal of ``kind`` of the maps named ``maps``; None for None."""
    return None if kind is None else f"tcgen05 {maps} TensorMaps {_KINDS[kind]}"


def _refused(maps: str, kind: str) -> Any:
    return pytest.raises(
        BackendUnsupported, match=re.escape(f"tcgen05 {maps} TensorMaps {_KINDS[kind]}")
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_mm(a_t: torch.Tensor, b_t: torch.Tensor, out: torch.Tensor) -> None:
    """``a_t.T @ b_t.T``: both operands transposed in the kernel."""
    k, m = a_t.shape
    n = b_t.shape[0]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a_t[inner, rows].T, b_t[cols, inner].T, acc=acc)
        out[rows, cols] = acc.to(out.dtype)


@helion.kernel(backend="cute", autotune_effort="none")
def _grouped_b_mm(
    a: torch.Tensor, b_grouped: torch.Tensor, layout: torch.Tensor
) -> torch.Tensor:
    """Each row tile times the transposed matrix of its group, one (N, K)
    matrix of ``b_grouped``."""
    m, k = a.size()
    n = b_grouped.size(1)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        group = layout[tile_m.begin]
        safe_group = torch.where(group >= 0, group, 0)
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[tile_m, tile_k], b_grouped[safe_group, tile_n, tile_k].T
            )
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_into(
    a: torch.Tensor, b: torch.Tensor, r: torch.Tensor, out: torch.Tensor
) -> None:
    """``out = a @ b + r``: ``r`` is an auxiliary input of the epilogue."""
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + r[tile_m, tile_n].to(torch.float32)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scores_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``out = 0.125 * bmm(a, b)`` into an output whose rows may be longer
    than the GEMM's N."""
    batch, m, k = a.shape
    n = b.shape[2]
    for tile_b, tile_m, tile_n in hl.tile((batch, m, n)):
        acc = hl.zeros((tile_b, tile_m, tile_n), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.baddbmm(acc, a[tile_b, tile_m, inner], b[tile_b, inner, tile_n])
        out[tile_b, tile_m, tile_n] = (acc * 0.125).to(out.dtype)


_bmm = helion.kernel(
    batched_gemm, backend="cute", static_shapes=True, autotune_effort="none"
)
_residual_mm = helion.kernel(
    residual_gemm, backend="cute", static_shapes=True, autotune_effort="none"
)
# The example's grouped GEMM over packed rows, which the dense row union takes.
_grouped_rows_mm = helion.kernel(
    import_example("grouped_gemm").grouped_gemm_jagged.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_segmented_matmul_tiling=True,
    index_dtype=torch.int32,
)


def _zeros(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.bfloat16)


@dataclass(frozen=True)
class _Form:
    """A dense kernel and the launch of its bind.

    ``maps`` names the host arguments under a static TensorMap, by position
    (None for an output that the kernel allocates). ``ab`` and ``d`` are what
    the A/B and the output plans record of them; the keys they leave out are
    the defaults: A staged along K, B and the output along N, each tensor in
    its own order. ``config`` is the config of the code (None: the default),
    and ``asks`` who asks the launch: the emitter of a key that bakes the
    layouts, else the launcher."""

    kernel: Any
    operands: Callable[[], tuple[Any, ...]]
    maps: dict[str, int | None]
    ab: dict[str, Any] = field(default_factory=dict)
    d: dict[str, Any] = field(default_factory=dict)
    config: helion.Config | None = None
    asks: str = "the emitter"


def _row_union(schedule: str, asks: str) -> _Form:
    return _Form(
        _grouped_rows_mm,
        lambda: (
            _zeros(2560, 512),
            _zeros(512, 512),
            torch.arange(9, dtype=torch.int32) * 320,
        ),
        {"A": 0, "B": 1, "the output": None},
        {
            "orientation": "nm",
            "a_k_major": False,
            "b_k_major": True,
            "lhs_tma_order": (1, 0),
            "rhs_tma_order": (0, 1),
        },
        {"orientation": "nm", "d_column_major": True, "rank3_mnl_tensor": True},
        helion.Config(
            block_sizes=[128, 64, 128],
            pid_type="persistent_interleaved",
            tcgen05_grouped_dense_row_union=True,
            tcgen05_grouped_row_union_schedule=schedule,
        ),
        asks,
    )


_PLAIN = {"A": 0, "B": 1, "the output": 2}
_FORMS = {
    "A along K, B along N": _Form(
        plain_mm_into, lambda: bf16_mm_args(512, 512, 256, rhs_k_major=False), _PLAIN
    ),
    "A along M, B along K": _Form(
        plain_mm_into,
        lambda: bf16_mm_args(512, 512, 256, lhs_k_major=False),
        _PLAIN,
        {"a_k_major": False, "b_k_major": True},
    ),
    "transposed in the kernel": _Form(
        _transposed_mm,
        lambda: (_zeros(256, 512), _zeros(512, 256), _zeros(512, 512)),
        _PLAIN,
        {
            "a_k_major": False,
            "b_k_major": True,
            "lhs_tma_order": (1, 0),
            "rhs_tma_order": (0, 1),
        },
    ),
    # One static map over the whole (G, N, K) tensor of a grouped B.
    "grouped B": _Form(
        _grouped_b_mm,
        lambda: (
            _zeros(512, 128),
            _zeros(4, 256, 128),
            torch.arange(4).repeat_interleave(128),
        ),
        {"A": 0, "B": 1},
        {"b_k_major": True, "rhs_rank3_grouped_nt": True},
        config=helion.Config(
            block_sizes=[128, 128, 128],
            l2_groupings=[1],
            loop_orders=[[0, 1]],
            num_stages=2,
            num_warps=8,
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
        ),
    ),
    "batched": _Form(
        _bmm,
        lambda: (_zeros(4, 256, 256), _zeros(4, 256, 256).mT),
        {"A": 0, "B": 1},
        {"b_k_major": True, "lhs_tma_order": (1, 2, 0), "rhs_tma_order": (2, 1, 0)},
        {"d_leading_passthrough": True},
    ),
    "batched into an output": _Form(
        scaled_bmm_into,
        lambda: scaled_bmm_args(4, 256, 256, 256, row=256, device=CPU_DEVICE)[0],
        {"A": 0, "B": 1, "the output": 3},
        {"b_k_major": True, "lhs_tma_order": (1, 2, 0), "rhs_tma_order": (2, 1, 0)},
        {"d_leading_passthrough": True},
    ),
    # A batch of one: the batch dimension of each tensor has one element.
    "a batch of one": _Form(
        scaled_bmm_into,
        lambda: scaled_bmm_args(1, 256, 256, 256, row=256, device=CPU_DEVICE)[0],
        {"A": 0, "B": 1, "the output": 3},
        {"b_k_major": True, "lhs_tma_order": (1, 2, 0), "rhs_tma_order": (2, 1, 0)},
        {"d_leading_passthrough": True},
    ),
    # 300 rows on the 256-row tiles of a pair: interior tiles are stored
    # through TMA, fringe tiles are not, and the layouts stay runtime values.
    "a batch of one, part tiles": _Form(
        scaled_bmm_into,
        lambda: scaled_bmm_args(1, 300, 512, 128, row=512, device=CPU_DEVICE)[0],
        {"A": 0, "B": 1, "the output": 3},
        {"b_k_major": True, "lhs_tma_order": (1, 2, 0), "rhs_tma_order": (2, 1, 0)},
        {"d_leading_passthrough": True},
        helion.Config(
            block_sizes=[1, 256, 256, 64],
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_persistence_model="static_persistent",
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=2,
            tcgen05_strategy="role_local_with_scheduler",
            tcgen05_warp_spec_scheduler_warps=1,
            tcgen05_aux_load_placement="pre_acc_wait",
        ),
        "the launcher",
    ),
    # 1000 rows on a pure-TMA clipped-edge pair: TMA clips the partial M tile
    # in hardware, so ``tma_clipped_edges=True`` bakes static layouts and the
    # emitter validates launches just as for whole tiles.
    "part tiles, clipped": _Form(
        plain_mm_into,
        lambda: bf16_mm_args(1000, 512, 256, rhs_k_major=False),
        _PLAIN,
    ),
    # 1000 rows with a ``pre_acc_wait`` residual (hybrid TMA interior + SIMT
    # fringe store): the wrapper keeps the layouts runtime values and serves
    # every layout.
    "part tiles": _Form(
        _residual_into,
        lambda: (
            _zeros(1000, 256),
            _zeros(256, 512),
            _zeros(1000, 512),
            _zeros(1000, 512),
        ),
        {"A": 0, "B": 1, "the output": 3},
        config=helion.Config(
            block_sizes=[256, 256, 64],
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_persistence_model="static_persistent",
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=2,
            tcgen05_strategy="role_local_with_scheduler",
            tcgen05_warp_spec_scheduler_warps=1,
            tcgen05_aux_load_placement="pre_acc_wait",
        ),
        asks="the launcher",
    ),
    # ``x.T`` of 1026-element rows (2052 bytes): no TensorMap addresses A,
    # and the kernel copies it with cp.async.
    "A copied by cp.async": _Form(
        _residual_mm,
        lambda: (
            _zeros(512, 1026)[:, :1024].T,
            _zeros(512, 128),
            torch.zeros((1024, 128), dtype=torch.float32),
        ),
        {"B": 1},
        {"a_k_major": False, "a_cp_async": True},
    ),
    # The residual's tiles are loaded through a TensorMap of their own; no
    # kernel here plans that load under its default config.
    "a residual staged through TMA": _Form(
        _residual_into,
        lambda: (
            _zeros(512, 256),
            _zeros(256, 512),
            _zeros(512, 512),
            _zeros(512, 512),
        ),
        {"A": 0, "B": 1, "the aux input": 2, "the output": 3},
        config=helion.Config(
            block_sizes=[128, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_strategy="role_local_monolithic",
            tcgen05_persistence_model="static_persistent",
            tcgen05_aux_load_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
        ),
    ),
    # 512 columns of the GEMM stored to the rows of a 640-column output: the
    # output's map stops at the GEMM's columns.
    "into a wider output": _Form(
        plain_mm_into,
        lambda: (*bf16_mm_args(512, 512, 256)[:2], _zeros(512, 640)),
        _PLAIN,
        {"b_k_major": True},
        {"d_extents": [512, 512]},
    ),
    # 64 columns of each matrix stored to rows of 96 elements, in whole tiles:
    # the output's (M, N, L) map stops at the GEMM's columns.
    "batched into wider rows": _Form(
        _scores_into,
        lambda: (
            _zeros(4, 128, 128),
            _zeros(4, 64, 128).transpose(1, 2),
            _zeros(4, 128, 96),
        ),
        _PLAIN,
        {"b_k_major": True, "lhs_tma_order": (1, 2, 0), "rhs_tma_order": (2, 1, 0)},
        {"d_leading_passthrough": True, "d_extents": [128, 64]},
        helion.Config(block_sizes=[1, 128, 64, 64], pid_type="flat"),
    ),
    # A head split stores through the hierarchical layout of its view; the
    # launches that move its output are in the radix store's own tests.
    "a radix store": _Form(
        head_split_mm,
        head_split_args,
        {"A": 0, "B": 1},
        {"b_k_major": True},
        {
            "d_hier_layout": ["((512, 2), (64, 4))", "((64, 131072), (1, 32768))"],
            "d_hier_reach": [2, 4, 512, 64],
            "d_hier_stride_bytes": [262144, 65536, 128, 2],
        },
        ONE_CTA_CONFIG,
    ),
    # One batch of the head split: the store never moves along the batch
    # dimension, the layout has no mode for it, and the plan records no
    # stride for it.
    "a radix store, a batch of one": _Form(
        head_split_mm,
        lambda: head_split_args(1, 4),
        {"A": 0, "B": 1},
        {"b_k_major": True},
        {
            "d_hier_layout": ["(512, (64, 4))", "(64, (1, 32768))"],
            "d_hier_reach": [1, 4, 512, 64],
            "d_hier_stride_bytes": [None, 65536, 128, 2],
        },
        ONE_CTA_CONFIG,
    ),
    # The same GEMM stored to the first of two batches: the same store, and
    # so the same plan, over a batch dimension of two elements.
    "a radix store into the first of two batches": _Form(
        head_split_mm,
        lambda: (*head_split_args(1, 4)[:2], _zeros(2, 4, 512, 64)),
        {"A": 0, "B": 1},
        {"b_k_major": True},
        {
            "d_hier_layout": ["(512, (64, 4))", "(64, (1, 32768))"],
            "d_hier_reach": [1, 4, 512, 64],
            "d_hier_stride_bytes": [None, 65536, 128, 2],
        },
        ONE_CTA_CONFIG,
    ),
    # The kernel stores through the transposed view of its own allocation.
    "column-major output": _Form(
        scaled_mm_column_major,
        column_major_args,
        {"the output": None},
        {"b_k_major": True},
        {"d_column_major": True, "rank3_mnl_tensor": True},
    ),
    # 2,560 rows are whole tiles of the first schedule's 80 rows and no whole
    # number of the second's 192.
    "row union, " + TRANSPOSED_SCHEDULE: _row_union(TRANSPOSED_SCHEDULE, "the emitter"),
    "row union, " + PAIRED_CLC_SCHEDULE: _row_union(
        PAIRED_CLC_SCHEDULE, "the launcher"
    ),
}
_RECORDED_AB = (
    "a_k_major",
    "b_k_major",
    "lhs_tma_order",
    "rhs_tma_order",
    "a_cp_async",
    "rhs_rank3_grouped_nt",
    "orientation",
    "dynamic_ab_tensormaps",
    "fixed_ab_tensormaps",
)
_RECORDED_D = (
    "orientation",
    "d_column_major",
    "rank3_mnl_tensor",
    "d_leading_passthrough",
    "d_hier_layout",
    "d_hier_reach",
    "d_hier_stride_bytes",
    "d_extents",
    "fixed_tensormap",
    "bounded_output_shift",
)
_SOURCES: dict[tuple[str, str], str] = {}


@contextmanager
def _target(model: str) -> Generator[None, None, None]:
    """CPU codegen for the model of a device, with CUDA work forbidden."""
    with (
        gb300_target() if model == "GB300" else cpu_codegen_target(),
        forbid_cuda_work(),
    ):
        yield


def _host(form: str, tmp_path: Path, model: str = "B200") -> Callable[..., object]:
    """The host function that the bind of ``form`` generates on the CPU model
    of a device: bound once a module, loaded anew for each test (the launcher
    keeps its caches on the device kernel of the loaded module)."""
    case = _FORMS[form]
    if (form, model) not in _SOURCES:
        with _target(model):
            bound = case.kernel._bind_isolated(case.operands())
            source = bound.to_code(
                bound.config_spec.default_config()
                if case.config is None
                else case.config
            )
        plans = wrapper_plans(source)
        ab = next(plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
        d = next(plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
        assert {key: ab[key] for key in _RECORDED_AB if key in ab} == case.ab
        assert {key: d[key] for key in _RECORDED_D if key in d} == case.d
        assert ("the aux input" in case.maps) == any(
            plan["kind"] == "tcgen05_aux_tma" for plan in plans
        )
        _SOURCES[form, model] = source
    path = tmp_path / "generated.py"
    path.write_text(_SOURCES[form, model])
    return getattr(load_generated_module(path), case.kernel.fn.__name__)


def _laid_out(like: torch.Tensor, strides: Sequence[int], moved: int) -> torch.Tensor:
    """A tensor of ``like``'s shape stored with ``strides`` (in elements),
    ``moved`` elements past a 16-byte boundary."""
    span = sum((n - 1) * step for n, step in zip(like.shape, strides, strict=True))
    backing = torch.zeros(span + moved + 9, dtype=like.dtype)
    first = -backing.data_ptr() % 16 // like.element_size() + moved
    return backing.as_strided(tuple(like.shape), tuple(strides), first)


def _marshalled(
    host: Callable[..., object],
    operands: Sequence[object],
    monkeypatch: pytest.MonkeyPatch,
    model: str = "B200",
    output: _Change | None = None,
) -> tuple[list[dict[str, object]], _Key]:
    """Hand ``operands`` to the bound host function and marshal its launch as
    the launcher does, with host pointers for device ones: the wrapper plans
    of the kernel it launches and the launch's key.

    ``output`` lays the tensor of the output plan out otherwise in the launch
    itself. That is how an output of the kernel's own allocation is shown
    here: the host code allocates it afresh for every call, so no caller can
    hand one in."""
    mock_cute_launcher_runtime(
        monkeypatch, lambda dtype, address, space, *, assumed_align: address
    )
    launches = []

    def launch(device_kernel: Any, grid: Any, *args: Any, **_: object) -> None:
        plans = device_kernel._helion_cute_wrapper_plans
        if output is not None:
            (d_idx,) = {p["d_idx"] for p in plans if p["kind"] == "tcgen05_d_tma"}
            relaid = _laid_out(args[d_idx], *output(args[d_idx]))
            args = (*args[:d_idx], relaid, *args[d_idx + 1 :])
        built = launcher._build_cute_schema_and_args(
            device_kernel, args, (*grid, *(1,) * (3 - len(grid)))
        )
        launches.append((plans, tuple(built.schema)))

    with _target(model):
        host(*operands, _launcher=launch)
    (launched,) = launches
    return launched


def _emit(plans: Sequence[dict[str, object]], key: _Key) -> None:
    """The wrapper of every plan for a launch's key, as the launcher appends
    them. A refusal of an emitter raises."""
    for plan in plans:
        launcher._append_cute_wrapper_plan(
            [], [], plan, num_sm=152, schema_key=key, kernel_plans=plans
        )


def _asked(
    host: Callable[..., object],
    operands: Sequence[object],
    monkeypatch: pytest.MonkeyPatch,
    model: str = "B200",
    output: _Change | None = None,
) -> tuple[str | None, str | None]:
    """What a launch is told and by whom: the refusal of the launcher's
    marshalling or of a wrapper's emitter, or ``(None, None)`` where the
    launch is marshalled and the wrapper of every plan is emitted."""
    try:
        plans, key = _marshalled(host, operands, monkeypatch, model, output)
    except BackendUnsupported as refusal:
        (text,) = (text for text in _REFUSALS if text in str(refusal))
        return text, "the launcher"
    try:
        _emit(plans, key)
    except BackendUnsupported as refusal:
        (text,) = (text for text in _REFUSALS if text in str(refusal))
        return text, "the emitter"
    return None, None


def _matrix_axes(tensor: torch.Tensor) -> tuple[int, int]:
    """The contiguous dimension of ``tensor`` and the other one of its
    matrix (the last two dimensions)."""
    along = tensor.stride().index(1)
    (across,) = {tensor.ndim - 2, tensor.ndim - 1} - {along}
    return along, across


def _rows(apart: int) -> _Change:
    """The rows of each matrix ``apart`` elements further apart (0: every
    row at the first one), and the matrices of a batch as much further apart
    as their rows take."""

    def change(tensor: torch.Tensor) -> tuple[list[int], int]:
        strides = list(tensor.stride())
        _, across = _matrix_axes(tensor)
        strides[across] = strides[across] + apart if apart else 0
        if tensor.ndim == 3:
            strides[0] += apart * tensor.size(across)
        return strides, 0

    return change


def _every_second_element(tensor: torch.Tensor) -> tuple[list[int], int]:
    return [2 * stride for stride in tensor.stride()], 0


def _along_its_other_axis(tensor: torch.Tensor) -> tuple[list[int], int]:
    strides = list(tensor.stride())
    along, across = _matrix_axes(tensor)
    strides[along], strides[across] = tensor.size(across), 1
    return strides, 0


# Layouts of one tensor that the bind did not have, as strides in elements of
# two bytes and elements past a 16-byte boundary, each with the kind of its
# refusal (None: the launch is taken) and whether an output is given it. A
# TensorMap takes a 16-byte-aligned base and strides that are multiples of 16
# bytes for every dimension but the contiguous one, which has no stride; the
# tile is staged along the axis that was contiguous at the bind. A tensor
# that is only read may repeat a row.
_LAYOUTS: dict[str, tuple[_Change, str | None, bool]] = {
    "one element on": (lambda t: (list(t.stride()), 1), "base", True),
    "four elements on": (lambda t: (list(t.stride()), 4), "base", True),
    "rows 16 bytes further apart": (_rows(8), None, True),
    "rows 2 bytes further apart": (_rows(1), "strides", True),
    "one row repeated": (_rows(0), None, False),
    "every second element": (_every_second_element, "strides", True),
    "along its other axis": (_along_its_other_axis, "strides", True),
}


def _launches(form: str) -> list[_Launch]:
    """The launches of ``form`` by name: its bind's operands, then one for
    each layout of ``_LAYOUTS`` given to each tensor under a static map.
    Each is its name, the tensor laid out otherwise (None: the bind's
    operands), the layout, and the refusal that the launch is to meet."""
    launches: list[_Launch] = [("as bound", None, None, None)]
    for name in _FORMS[form].maps:
        for layout, (change, kind, to_output) in _LAYOUTS.items():
            if name != "the output" or to_output:
                launches.append(
                    (f"{name} {layout}", name, change, _refusal(_MAPS[name], kind))
                )
    return launches


def _operands(
    form: str, tensor: str | None, change: _Change | None
) -> tuple[tuple[Any, ...], _Change | None]:
    """The operands of a launch of ``form`` that lays ``tensor`` out by
    ``change``, and the layout that the launch itself is to give an output
    of the kernel's own allocation."""
    case = _FORMS[form]
    args = list(case.operands())
    if tensor is None or change is None:
        return tuple(args), None
    index = case.maps[tensor]
    if index is None:
        return tuple(args), change
    args[index] = _laid_out(args[index], *change(args[index]))
    return tuple(args), None


def _verdicts(
    form: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str = "B200"
) -> dict[str, tuple[str | None, str | None]]:
    """What each launch of ``form`` is told, and by whom. Each verdict is the
    refusal that ``_launches`` names, by the one who asks the form: asserted
    here, launch by launch."""
    case = _FORMS[form]
    host = _host(form, tmp_path, model)
    verdicts = {}
    for name, tensor, change, refusal in _launches(form):
        operands, output = _operands(form, tensor, change)
        verdicts[name] = _asked(host, operands, monkeypatch, model, output)
        assert verdicts[name] == (refusal, None if refusal is None else case.asks), name
    return verdicts


# Each form is a view order or a staged axis of its own in the A/B or the
# output plan (or an auxiliary input's map), which the rule reads; the first
# four are rendered for both device models, whose default configs differ, and
# the others for the B200 model alone.
@pytest.mark.parametrize(
    ("form", "model", "launches", "refused"),
    [
        ("A along K, B along N", "B200", 21, 15),
        ("A along K, B along N", "GB300", 21, 15),
        ("A along M, B along K", "B200", 21, 15),
        ("A along M, B along K", "GB300", 21, 15),
        ("transposed in the kernel", "B200", 21, 15),
        ("transposed in the kernel", "GB300", 21, 15),
        ("grouped B", "B200", 15, 10),
        ("grouped B", "GB300", 15, 10),
        ("batched", "B200", 15, 10),
        ("batched into an output", "B200", 21, 15),
        ("a residual staged through TMA", "B200", 28, 20),
        ("column-major output", "B200", 7, 5),
        ("part tiles, clipped", "B200", 21, 15),
    ],
)
def test_a_dense_gemm_is_launched_by_what_its_tensor_maps_address(
    form: str,
    model: str,
    launches: int,
    refused: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of the launches that lay one tensor out otherwise than at the bind, the
    wrapper's emitter refuses those that the bind's TensorMap does not
    describe (a base off its 16-byte boundary, rows no multiple of 16 bytes
    apart, no unit stride, the unit stride on the other axis than the staged
    one) and the others are taken (rows another multiple of 16 bytes apart,
    one row of a tensor that is only read repeated), as the bind's own
    operands are. The staged axis is the plan's, in the order in which the
    map takes the tensor: the same launches are judged alike whichever axis
    the bind staged, wherever the kernel transposes, for a grouped B of rank
    three under its one map, for the matrices of a batch, for an auxiliary
    input, and for an output staged along its rows or its columns."""
    verdicts = _verdicts(form, tmp_path, monkeypatch, model)
    assert len(verdicts) == launches
    assert sum(text is not None for text, _ in verdicts.values()) == refused


def test_the_matrices_of_a_batch_lie_a_multiple_of_16_bytes_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The maps of a batched GEMM take each tensor's matrix first and the
    batch last: the stride of the batch is an outer one of the map."""
    form = "batched into an output"
    host = _host(form, tmp_path)
    a, b, mask, out = _FORMS[form].operands()
    assert a.stride() == out.stride() == (65536, 256, 1)
    for index, maps in ((0, "A/B"), (3, "output")):
        for apart, kind in ((8, None), (1, "strides")):
            args = [a, b, mask, out]
            args[index] = _laid_out(args[index], (65536 + apart, 256, 1), 0)
            assert _asked(host, args, monkeypatch) == (
                _refusal(maps, kind),
                None if kind is None else "the emitter",
            )


# The same launches through a key that bakes the layouts, which the emitter
# asks, and through the live tensors of a plan with part tiles, which the
# launcher asks: the strides of the batch dimension in elements of two bytes
# (None: 16 bytes more than the bind's; the last two are 16 bytes under 2**40
# bytes, and 2**40 bytes), each with the refusal it meets.
@pytest.mark.parametrize(
    ("form", "strides"),
    [
        (
            "a batch of one",
            {None: None, 7: None, 1: None, 0: None, (1 << 39) - 8: None, 1 << 39: None},
        ),
        (
            "a batch of one, part tiles",
            {
                None: None,
                7: "strides",
                1: "strides",
                0: None,
                (1 << 39) - 8: None,
                1 << 39: "encoder",
            },
        ),
    ],
)
def test_the_stride_of_a_dimension_of_one_element_is_asked_where_it_is_passed_on(
    form: str,
    strides: dict[int | None, str | None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The batch dimension of a batch of one has one element, and its stride
    addresses nothing. A key that bakes the layouts compiles to the same
    wrapper whatever that stride is, and the emitter asks nothing of it: 16
    bytes more, 14 bytes, one element, none and 2**40 bytes are taken for
    every tensor under a map. A plan with part tiles hands its wrapper every
    stride as a runtime value, the batch dimension's too, so the launcher
    asks it as the bind's proof does and as the driver's encoder takes it: 14
    bytes and one element (a second unit stride) are refused, and so are
    2**40 bytes; another multiple of 16 bytes under that and none are taken.
    The matrix of each tensor is asked as in any batch."""
    case = _FORMS[form]
    host = _host(form, tmp_path)
    verdicts = _verdicts(form, tmp_path, monkeypatch)
    assert {who for _, who in verdicts.values()} == {None, case.asks}
    assert sum(text is not None for text, _ in verdicts.values()) == 15
    asked = 0
    for name, index in case.maps.items():
        assert index is not None
        tensor = case.operands()[index]
        assert tensor.size(0) == 1
        for stride, kind in strides.items():
            batch_stride = tensor.stride(0) + 8 if stride is None else stride
            args = list(case.operands())
            args[index] = _laid_out(tensor, (batch_stride, *tensor.stride()[1:]), 0)
            assert _asked(host, args, monkeypatch) == (
                _refusal(_MAPS[name], kind),
                None if kind is None else case.asks,
            ), (name, stride)
            asked += 1
    assert asked == 18


def test_a_staged_dimension_of_one_element_is_asked_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a key that bakes the layout, a dimension of one element stands as
    the map has it also where it is the staged one, and the other dimension
    is asked as ever. (The keys are written here: no bind of these kernels
    proves a TensorMap over a matrix with a dimension of one element.)"""
    form = "A along K, B along N"
    host = _host(form, tmp_path)
    plans, key = _marshalled(host, _FORMS[form].operands(), monkeypatch)
    assert key[0] == ("tensor", "torch.bfloat16", 2, (512, 256), (256, 1))

    def with_a(sizes: tuple[int, int], strides: tuple[int, int]) -> _Key:
        return (("tensor", "torch.bfloat16", 2, sizes, strides), *key[1:])

    # One element along K, the staged dimension, and one row: any stride.
    _emit(plans, with_a((512, 1), (8, 3)))
    _emit(plans, with_a((1, 256), (7, 1)))
    # Rows 14 bytes apart; a column stored along M; every second element.
    for sizes, strides in (((512, 1), (7, 3)), ((512, 1), (1, 3)), ((1, 256), (7, 2))):
        with _refused("A/B", "strides"):
            _emit(plans, with_a(sizes, strides))


def test_a_launch_with_part_tiles_is_asked_by_the_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hybrid TMA + SIMT-fringe partial-tile plan keeps the tensors' layouts
    runtime values of its wrapper: one wrapper serves every layout, and the key
    shows the alignment of each base and nothing else. The launcher asks the
    live tensors what the emitter asks a key that bakes the layout, and refuses
    the same launches. The emitter is left the base, which the key shows."""
    form = "part tiles"
    host = _host(form, tmp_path)
    plans, key = _marshalled(host, _FORMS[form].operands(), monkeypatch)
    assert key == (("tensor", "torch.bfloat16", 2),) * 4
    verdicts = _verdicts(form, tmp_path, monkeypatch)
    assert {who for _, who in verdicts.values()} == {None, "the launcher"}
    # The launches and their refusals are those of the plain form.
    assert _launches(form) == _launches("A along K, B along N")
    assert sum(text is not None for text, _ in verdicts.values()) == 15
    _emit(plans, key)
    # ``_residual_into`` takes ``(a, b, r, out)`` on the host, while the
    # compiled device kernel orders ``(a, b, out, r)`` so ``out`` sits at 2.
    for index, maps in ((0, "A/B"), (1, "A/B"), (2, "output")):
        moved = (*key[:index], (*key[index], 2), *key[index + 1 :])
        with _refused(maps, "base"):
            _emit(plans, moved)


def test_the_launcher_asks_at_the_first_launch_of_a_set_of_tensors_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The launcher asks where it marshals a launch, which it does once for
    each set of tensors: a relaunch with the same tensors is served by the
    last launch or by the launch-argument cache, and neither asks again. A
    refused launch is marshalled, and refused, every time. Shown through
    ``default_cute_launcher`` itself, with what it builds (the compiled
    wrapper) and what it issues (the launch on a stream) replaced."""
    form = "part tiles"
    host = _host(form, tmp_path)
    mock_cute_launcher_runtime(
        monkeypatch, lambda dtype, address, space, *, assumed_align: address
    )
    asked: list[tuple[str, int]] = []
    issued: list[int] = []
    rule = plan_facts.Tcgen05StaticTensorMap.refuse_unless_described

    def spy(tensor_map: Any, alignment: int, layout: Any, *, baked: bool) -> None:
        asked.append((tensor_map.maps, tensor_map.index))
        assert baked is False
        rule(tensor_map, alignment, layout, baked=baked)

    monkeypatch.setattr(
        plan_facts.Tcgen05StaticTensorMap, "refuse_unless_described", spy
    )
    monkeypatch.setattr(launcher, "_cute_current_stream", lambda: "stream")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        launcher,
        "_get_compiled_cute_launcher",
        lambda *args, **kwargs: lambda *launch_args: issued.append(len(launch_args)),
    )

    def launch(operands: Sequence[object]) -> list[tuple[str, int]]:
        asked.clear()
        with _target("B200"):
            host(*operands, _launcher=launcher.default_cute_launcher)
        return list(asked)

    first, other = _FORMS[form].operands(), _FORMS[form].operands()
    every_map = [("A/B", 0), ("A/B", 1), ("output", 2)]
    assert launch(first) == every_map
    assert launch(first) == []
    assert launch(other) == every_map
    assert launch(first) == []
    assert launch(other) == []
    assert len(issued) == 5
    a, b, res, out = first
    refused = (_laid_out(a, (257, 1), 0), b, res, out)
    for _ in range(2):
        with _refused("A/B", "strides"):
            launch(refused)
        assert asked == [("A/B", 0)]
    assert len(issued) == 5


def test_an_operand_copied_by_cp_async_is_not_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An A that no TensorMap addresses is copied by ``cp.async`` in the
    kernel, beside a B loaded through TMA: the wrapper builds B's atom alone.
    The launch is taken with A's layout of the bind, whose rows of 2052 bytes
    no TensorMap describes, and a B laid out otherwise is refused as in a
    plain GEMM."""
    form = "A copied by cp.async"
    host = _host(form, tmp_path)
    a, b, residual = _FORMS[form].operands()
    assert a.stride() == (1, 1026)
    plans, key = _marshalled(host, (a, b, residual), monkeypatch)
    assert key[0] == ("tensor", "torch.bfloat16", 2, (1024, 512), (1, 1026))
    _emit(plans, key)
    verdicts = _verdicts(form, tmp_path, monkeypatch)
    assert sum(text is not None for text, _ in verdicts.values()) == 5


# For each form: the outputs that hold the GEMM, inside which the map stays,
# and those with fewer rows or columns than it; then the GEMM's rows and
# columns and the last two sizes that the refusal names for the first of the
# smaller ones. An output is the sizes of a part of the bind's output (its
# first elements along each dimension, at the bind's strides) or of an
# allocation of its own.
_LARGER_OUTPUTS: dict[str, tuple[_Outputs, _Outputs, str, str]] = {
    # The map covers 512 x 512: of the bind's 512 x 640, of its own 512
    # columns, and of 600 x 640.
    "into a wider output": (
        {
            "the bind's own output": ("part", (512, 640)),
            "the GEMM's own columns": ("part", (512, 512)),
            "88 more rows": ("own", (600, 640)),
        },
        {
            "300 of the 512 columns": ("part", (512, 300)),
            "300 of the 512 rows": ("part", (300, 640)),
            "an allocation of 304 columns": ("own", (512, 304)),
            "an allocation of 304 rows": ("own", (304, 640)),
        },
        "(512, 512)",
        "(512, 300)",
    ),
    # The map covers 128 x 64 of each matrix and as many batches as the
    # tensor has: of the bind's 4 x 128 x 96, of its own 64 columns, of two
    # of its batches, and of 6 x 160 x 96.
    "batched into wider rows": (
        {
            "the bind's own output": ("part", (4, 128, 96)),
            "the GEMM's own columns": ("part", (4, 128, 64)),
            "2 of the 4 batches": ("part", (2, 128, 96)),
            "more batches and rows": ("own", (6, 160, 96)),
        },
        {
            "48 of the 64 columns": ("part", (4, 128, 48)),
            "100 of the 128 rows": ("part", (4, 100, 96)),
            "an allocation of 56 columns": ("own", (4, 128, 56)),
            "an allocation of 120 rows": ("own", (4, 120, 96)),
        },
        "(128, 64)",
        "(128, 48)",
    ),
}


@pytest.mark.parametrize("form", list(_LARGER_OUTPUTS))
def test_an_output_larger_than_the_gemm_holds_the_gemms_rows_and_columns(
    form: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GEMM stored to the rows of an output with more columns than it has:
    the plan records the GEMM's rows and columns, and the wrapper's map stops
    there whatever tensor a launch brings. A tensor with fewer rows or
    columns than the GEMM would be written past, and is refused by name: a
    part of the bind's output, and an allocation of its own. One that holds
    the GEMM is taken, and the map stays inside it: the bind's own output,
    the GEMM's own columns of it, and a larger allocation. The map of a
    batched output takes each matrix first and the batch last: the GEMM's
    rows and columns are the fewest elements of the tensor's last two
    dimensions, and the batch dimension, whose extent the map takes from the
    launch, is asked no size. The other launches are judged as those of any
    output."""
    holds, fewer, extents, launched = _LARGER_OUTPUTS[form]
    case = _FORMS[form]
    host = _host(form, tmp_path)
    verdicts = _verdicts(form, tmp_path, monkeypatch)
    assert len(verdicts) == 21
    assert sum(text is not None for text, _ in verdicts.values()) == 15
    index = case.maps["the output"]
    assert index is not None

    def launch(kind: str, sizes: tuple[int, ...]) -> tuple[Any, ...]:
        args = list(case.operands())
        bound = args[index]
        if kind == "own":
            args[index] = _zeros(*sizes)
        else:
            args[index] = bound[tuple(slice(size) for size in sizes)]
            assert args[index].shape == sizes
            assert args[index].stride() == bound.stride()
        return tuple(args)

    for name, output in holds.items():
        assert _asked(host, launch(*output), monkeypatch) == (None, None), name
    for name, output in fewer.items():
        assert _asked(host, launch(*output), monkeypatch) == (
            _refusal("output", "extents"),
            "the emitter",
        ), name
    plans, key = _marshalled(host, launch(*next(iter(fewer.values()))), monkeypatch)
    with pytest.raises(BackendUnsupported) as refusal:
        _emit(plans, key)
    assert (
        "tcgen05 output TensorMaps over a destination larger than the GEMM "
        f"require one that holds the GEMM's {extents} rows and columns, not "
        f"{launched}"
    ) in str(refusal.value)


def test_a_radix_store_is_held_to_the_sizes_and_strides_of_its_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A head split stores through the hierarchical layout of its view. The
    bind proves that layout over its destination, and the wrapper's map is
    the layout's whatever tensor a launch brings: it writes the bind's
    elements at the bind's addresses, and clips at nothing of the launch's
    tensor. So the plan records the fewest elements that hold the store along
    each dimension and the stride of each dimension along which the store
    moves, and the output is held to both. A layout that the map of a plain
    output takes (rows 16 bytes further apart) is refused with every other
    one, and a base off its boundary as everywhere. A tensor that keeps the
    base and every stride and has fewer columns, rows, heads or batches than
    the store reaches would be written past, and is refused; one with more
    batches holds the store and is taken. The operands are asked as in a
    plain GEMM."""
    form = "a radix store"
    host = _host(form, tmp_path)
    verdicts = _verdicts(form, tmp_path, monkeypatch)
    assert sum(text is not None for text, _ in verdicts.values()) == 10
    a, b, out = _FORMS[form].operands()
    assert out.shape == (2, 4, 512, 64) and out.stride() == (131072, 32768, 64, 1)
    refusals = []
    for layout, (change, kind, to_output) in _LAYOUTS.items():
        if to_output:
            relaid = _laid_out(out, *change(out))
            expected = _refusal("output", "base" if kind == "base" else "bound")
            assert _asked(host, (a, b, relaid), monkeypatch) == (
                expected,
                "the emitter",
            ), layout
            refusals.append(expected)
    assert len(refusals) == 6 and len(set(refusals)) == 2
    fewer = {
        "32 of the 64 columns": out[..., :32],
        "256 of the 512 rows": out[:, :, :256],
        "2 of the 4 heads": out[:, :2],
        "one of the 2 batches": out[:1],
    }
    for name, tensor in fewer.items():
        assert tensor.stride() == out.stride(), name
        assert tensor.data_ptr() == out.data_ptr(), name
        assert _asked(host, (a, b, tensor), monkeypatch) == (
            _refusal("output", "bound"),
            "the emitter",
        ), name
    assert _asked(host, (a, b, _zeros(3, 4, 512, 64)), monkeypatch) == (None, None)
    # A tensor of another rank is not the destination: one batch of it, and
    # the whole of it with a fifth dimension of one element.
    for other_rank in (out[0], out.unsqueeze(-1)):
        assert _asked(host, (a, b, other_rank), monkeypatch) == (
            _refusal("output", "bound"),
            "the emitter",
        )
    plans, key = _marshalled(host, (a, b, out[..., :32]), monkeypatch)
    with pytest.raises(BackendUnsupported) as refusal:
        _emit(plans, key)
    assert (
        "tcgen05 output TensorMaps over a hierarchical (view/permute) "
        "destination require the binding's layout: this compiled function "
        "stores to (2, 4, 512, 64) elements along the destination's dimensions, "
        "at strides of (262144, 65536, 128, 2) bytes (None: a dimension along "
        "which it never moves), not to (2, 4, 512, 32) elements at (262144, "
        "65536, 128, 2); a call of the kernel binds for the layout it is given"
    ) in str(refusal.value)


# One batch of the head split, stored to a destination of one batch and to
# the first of two: the same store, and the same plan.
@pytest.mark.parametrize(
    "form",
    ["a radix store, a batch of one", "a radix store into the first of two batches"],
)
def test_a_radix_store_is_asked_no_stride_of_a_dimension_it_never_moves_along(
    form: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store never moves along the batch dimension: the hierarchical
    layout has no mode for it, no address that the kernel writes depends on
    its stride, and the plan records one element and no stride for it. A
    destination whose batches lie otherwise apart, and one of one batch or
    of three, hold the same elements at the same addresses and are taken.
    Another stride on a dimension along which the store moves is refused,
    and so are fewer columns than the store reaches."""
    host = _host(form, tmp_path)
    a, b, out = _FORMS[form].operands()
    assert out.shape[1:] == (4, 512, 64) and out.stride() == (131072, 32768, 64, 1)
    for batch_stride in (131072, 131080, 262144, 7, 1, 0):
        relaid = _laid_out(out, (batch_stride, 32768, 64, 1), 0)
        assert _asked(host, (a, b, relaid), monkeypatch) == (None, None)
    for batches in (1, 2, 3):
        other = _zeros(batches, 4, 512, 64)
        assert _asked(host, (a, b, other), monkeypatch) == (None, None)
    refused = (_refusal("output", "bound"), "the emitter")
    for strides in (
        (131072, 65536, 64, 1),
        (131072, 32768, 128, 1),
        (131072, 32768, 64, 2),
    ):
        relaid = _laid_out(out, strides, 0)
        assert _asked(host, (a, b, relaid), monkeypatch) == refused
    assert _asked(host, (a, b, out[..., :32]), monkeypatch) == refused


def test_a_radix_store_whose_plan_does_not_record_the_store_is_not_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A program whose radix store's plan has the hierarchical layout and not
    the store's sizes and strides was generated before the plan recorded
    them. Nothing says what a launch's tensor must have for it, so no map of
    its output is asked, as before: the program launches as it did, with the
    tensors of its bind and with others, until its code is generated again.
    Its operands' maps are asked as ever."""
    form = "a radix store"
    host = _host(form, tmp_path)
    a, b, out = _FORMS[form].operands()
    plans, key = _marshalled(host, (a, b, out), monkeypatch)
    _, fewer_columns = _marshalled(host, (a, b, out[..., :32]), monkeypatch)
    (d,) = (plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
    (recorded,) = plan_facts.tcgen05_static_tensor_maps(d)
    assert recorded.radix_store == (
        (2, 262144),
        (4, 65536),
        (512, 128),
        (64, 2),
    )
    with _refused("output", "bound"):
        _emit(plans, fewer_columns)
    for left_out in (
        {"d_hier_reach"},
        {"d_hier_stride_bytes"},
        {"d_hier_reach", "d_hier_stride_bytes"},
    ):
        earlier = {name: value for name, value in d.items() if name not in left_out}
        assert plan_facts.tcgen05_static_tensor_maps(earlier) == ()
        kernel_plans = [earlier if plan is d else plan for plan in plans]
        _emit(kernel_plans, key)
        _emit(kernel_plans, fewer_columns)
        kernel = SimpleNamespace(_helion_cute_wrapper_plans=kernel_plans)
        static = launch_descriptor.cute_launch_descriptor(kernel).static_tensor_maps
        assert [tensor_map.maps for tensor_map in static] == ["A/B", "A/B"]
        with _refused("A/B", "base"):
            _emit(kernel_plans, ((*key[0], 2), *key[1:]))


# The two schedules stage the same views: the first's key bakes the layouts
# (the emitter asks), the second's keeps them runtime values (the launcher).
@pytest.mark.parametrize("schedule", [TRANSPOSED_SCHEDULE, PAIRED_CLC_SCHEDULE])
def test_a_dense_row_union_is_asked_by_the_one_who_sees_its_layout(
    schedule: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dense row union's N,M schedules build static maps over the packed
    rows, the shared matrix and the output, in the MMA's N,M orientation:
    the shared matrix is the MMA's A, staged along N, and the output is
    stored through a column-major tile. Of nine launches that lay an operand
    out otherwise, seven are refused and two taken; of six that lay the
    output out otherwise (in the launch itself: the kernel allocates it),
    five are refused and one taken. Strides are in elements of two bytes."""
    monkeypatch.setattr(
        helion.runtime,
        "get_max_active_clusters",
        lambda device, cluster_size, **_: 148 // cluster_size,
    )
    form = "row union, " + schedule
    case = _FORMS[form]
    host = _host(form, tmp_path)
    plans, key = _marshalled(host, case.operands(), monkeypatch)
    assert (len(key[1]) > 3) == (case.asks == "the emitter")
    _emit(plans, key)
    # The emitter stores an N,M output through the column-major tile whether
    # or not the plan also names it column-major, and the rule reads it so.
    (d_plan,) = (plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
    unnamed = {
        name: value for name, value in d_plan.items() if name != "d_column_major"
    }
    assert plan_facts.tcgen05_static_tensor_maps(
        unnamed
    ) == plan_facts.tcgen05_static_tensor_maps(d_plan)
    operands = {
        "b along K": (1, (1, 512), 0, "strides"),
        "b along neither": (1, (1024, 2), 0, "strides"),
        "b rows 2,048 bytes apart": (1, (1024, 1), 0, None),
        "b rows 1,026 bytes apart": (1, (513, 1), 0, "strides"),
        "b 2 bytes past a boundary": (1, (512, 1), 1, "base"),
        "a along neither": (0, (1024, 2), 0, "strides"),
        "a rows 2,048 bytes apart": (0, (1024, 1), 0, None),
        "a rows 1,026 bytes apart": (0, (513, 1), 0, "strides"),
        "a 2 bytes past a boundary": (0, (512, 1), 1, "base"),
    }
    verdicts = {}
    for name, (index, strides, moved, kind) in operands.items():
        args = list(case.operands())
        args[index] = _laid_out(args[index], strides, moved)
        verdicts[name] = _asked(host, args, monkeypatch)
        assert verdicts[name] == (
            _refusal("A/B", kind),
            None if kind is None else case.asks,
        ), name
    assert sum(text is not None for text, _ in verdicts.values()) == 7
    outputs: dict[str, tuple[tuple[int, int], int, str | None]] = {
        "out 2 bytes past a boundary": ((512, 1), 1, "base"),
        "out 8 bytes past a boundary": ((512, 1), 4, "base"),
        "out rows 2,048 bytes apart": ((1024, 1), 0, None),
        "out rows 1,026 bytes apart": ((513, 1), 0, "strides"),
        "out along neither": ((1024, 2), 0, "strides"),
        "out along its columns": ((1, 2560), 0, "strides"),
    }
    for name, (strides, moved, kind) in outputs.items():
        assert _asked(
            host,
            case.operands(),
            monkeypatch,
            output=lambda _, strides=strides, moved=moved: (list(strides), moved),
        ) == (_refusal("output", kind), None if kind is None else case.asks), name


def test_a_kernel_with_a_worklists_tensor_maps_is_not_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worklists' TensorMaps are made or re-pointed for each group in the
    kernel, or fixed over a whole allocation, and the launcher holds them to
    their live tensors itself. A kernel one of whose plans names such a map
    is asked nothing here, with every map of it: shown on the plans of a
    plain GEMM with each mark added to the plan itself or to another plan of
    the kernel (no kernel is bound for them), under a key that the plain
    plans refuse. A wrapper emitted without a key is asked nothing either."""
    form = "a residual staged through TMA"
    host = _host(form, tmp_path)
    plans, key = _marshalled(host, _FORMS[form].operands(), monkeypatch)
    refused = tuple((*entry, 2) for entry in key)
    kinds = {
        "tcgen05_ab_tma": "A/B",
        "tcgen05_d_tma": "output",
        "tcgen05_aux_tma": "aux",
    }
    assert sorted(plan["kind"] for plan in plans) == sorted(kinds)
    marks = (
        "dynamic_ab_tensormaps",
        "fixed_ab_tensormaps",
        "dynamic_d_tensormap",
        "fixed_tensormaps",
        "fixed_tensormap",
        "bounded_output_shift",
    )
    # The marks that a plan of each kind carries itself, in the forms that its
    # emitter takes.
    own: dict[str, tuple[dict[str, object], ...]] = {
        "tcgen05_ab_tma": (
            {"dynamic_ab_tensormaps": True},
            {
                "orientation": "nm",
                "fixed_ab_tensormaps": True,
                "lhs_rank3_grouped_nt": True,
            },
        ),
        "tcgen05_d_tma": (
            {"fixed_tensormap": True},
            {"bounded_output_shift": True, "rank3_mnl_tensor": True},
        ),
        "tcgen05_aux_tma": (),
    }
    for plan in plans:
        maps = kinds[str(plan["kind"])]
        emit = launcher._append_cute_wrapper_plan
        with _refused(maps, "base"):
            emit([], [], plan, schema_key=refused, kernel_plans=plans)
        emit([], [], plan, kernel_plans=plans)
        for marked in own[str(plan["kind"])]:
            emit([], [], {**plan, **marked}, schema_key=refused)
        grouped = {"kind": "tcgen05_grouped_static_persistent"}
        for mark in marks:
            emit(
                [], [], plan, schema_key=refused, kernel_plans=[{**grouped, mark: True}]
            )

    def kernel_of(kernel_plans: list[dict[str, object]]) -> object:
        return type("Kernel", (), {"_helion_cute_wrapper_plans": kernel_plans})()

    static = launcher.cute_launch_descriptor(kernel_of(plans)).static_tensor_maps
    assert sorted(tensor_map.maps for tensor_map in static) == [
        "A/B",
        "A/B",
        "aux",
        "output",
    ]
    for mark in marks:
        kernel = kernel_of([*plans[:-1], {**plans[-1], mark: True}])
        assert launcher.cute_launch_descriptor(kernel).static_tensor_maps == ()


def test_the_wrapper_of_a_kernel_hands_each_emitter_all_its_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan need not carry the mark of its kernel's worklist itself (the
    grouped plan holds the output's), so each emitter is handed the plans of
    the whole kernel with the key: shown on the wrapper of a plain GEMM as
    the launcher creates it, with the emitters replaced by a record."""
    form = "A along K, B along N"
    host = _host(form, tmp_path)
    mock_cute_launcher_runtime(
        monkeypatch, lambda dtype, address, space, *, assumed_align: address
    )
    handed: list[tuple[object, object, object]] = []

    def emit(body: object, call_args: object, plan: object, **named: object) -> None:
        handed.append((plan, named.get("schema_key"), named.get("kernel_plans")))

    def launch(
        device_kernel: Any, grid: Any, *args: Any, block: Any, **_: object
    ) -> None:
        built = launcher._build_cute_schema_and_args(
            device_kernel, args, (*grid, *(1,) * (3 - len(grid)))
        )
        monkeypatch.setattr(launcher, "_append_cute_wrapper_plan", emit)
        launcher._create_cute_wrapper(device_kernel, built.schema, block, num_sm=152)
        plans = device_kernel._helion_cute_wrapper_plans
        assert [plan for plan, _, _ in handed] == plans
        assert all(
            key == built.schema and kernel_plans == plans
            for _, key, kernel_plans in handed
        )

    with _target("B200"):
        host(*_FORMS[form].operands(), _launcher=launch)
    assert len(handed) == 2


def test_a_key_of_another_rank_than_the_map_takes_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The map of a plain GEMM takes A as (M, K). A key that gives A a third
    dimension is not that operand, though its second stride is one element
    and the others are multiples of 16 bytes. (The key is written here: the
    host function of this kernel unpacks two sizes of A.) An auxiliary input
    is staged as an (M, N) matrix: one of rank one or three, which the host
    function passes on (it unpacks no size of it), is refused as well, though
    its last stride is one element."""
    form = "A along K, B along N"
    host = _host(form, tmp_path)
    plans, key = _marshalled(host, _FORMS[form].operands(), monkeypatch)
    assert key[0] == ("tensor", "torch.bfloat16", 2, (512, 256), (256, 1))
    _emit(plans, key)
    other = ("tensor", "torch.bfloat16", 3, (512, 256, 1), (256, 1, 16))
    with _refused("A/B", "strides"):
        _emit(plans, (other, *key[1:]))
    form = "a residual staged through TMA"
    host = _host(form, tmp_path)
    a, b, residual, out = _FORMS[form].operands()
    plans, key = _marshalled(host, (a, b, residual, out), monkeypatch)
    assert key[2] == ("tensor", "torch.bfloat16", 2, (512, 512), (512, 1))
    for other_rank in (_zeros(512), _zeros(1, 512, 512), _zeros(2, 512, 512)):
        assert _asked(host, (a, b, other_rank, out), monkeypatch) == (
            _refusal("aux", "strides"),
            "the emitter",
        )


def test_a_tensor_that_the_drivers_encoder_does_not_take_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``cuTensorMapEncodeTiled`` takes 1 to 2**32 elements along each
    dimension and, for every dimension but the innermost, a stride under
    2**40 bytes. A map that takes its extents and strides from the launch's
    tensor is asked both. An empty output of a GEMM that is not empty keeps
    its layout a runtime value, and the launcher refuses it. The keys with
    more than 2**32 rows or with rows 2**40 bytes apart are written here; a
    dimension of one element in a key that bakes the layout is asked no
    stride."""
    form = "A along K, B along N"
    host = _host(form, tmp_path)
    a, b, out = _FORMS[form].operands()
    assert _asked(host, (a, b, out[:0]), monkeypatch) == (
        _refusal("output", "encoder"),
        "the launcher",
    )
    plans, key = _marshalled(host, (a, b, out), monkeypatch)

    def with_a(sizes: tuple[int, int], strides: tuple[int, int]) -> _Key:
        return (("tensor", "torch.bfloat16", 2, sizes, strides), *key[1:])

    # Strides are in elements of two bytes.
    _emit(plans, with_a((1 << 32, 256), (256, 1)))
    _emit(plans, with_a((512, 256), ((1 << 39) - 8, 1)))
    _emit(plans, with_a((1, 256), (1 << 39, 1)))
    for sizes, strides in (
        (((1 << 32) + 1, 256), (256, 1)),
        ((512, 256), (1 << 39, 1)),
    ):
        with _refused("A/B", "encoder"):
            _emit(plans, with_a(sizes, strides))
    # The map of an output larger than the GEMM takes the GEMM's rows and
    # columns for its extents, not the tensor's: more than 2**32 rows of it
    # hold the GEMM and are taken.
    form = "into a wider output"
    host = _host(form, tmp_path)
    plans, key = _marshalled(host, _FORMS[form].operands(), monkeypatch)
    assert key[2] == ("tensor", "torch.bfloat16", 2, (512, 640), (640, 1))
    more_rows = ("tensor", "torch.bfloat16", 2, ((1 << 32) + 1, 640), (640, 1))
    _emit(plans, (*key[:2], more_rows))


def test_a_tensor_map_describes_one_dimension_of_adjacent_elements() -> None:
    """The one function of the bind's proofs and of the launch's rule, asked
    directly with ``(stride == 1, stride in bytes)`` of each dimension. A
    tensor without a dimension of adjacent elements is not described, though
    each of its strides is a multiple of 16 bytes. (The kernel's own bind of
    such an operand plans no map over it with or without this clause, so no
    bind here shows it.)"""
    describes = arg_signature.tensor_map_describes
    rows, adjacent = (False, 512), (True, 2)
    assert describes(0, [rows, adjacent])
    assert describes(0, [adjacent, rows])
    assert describes(32, [(False, 1 << 20), rows, adjacent])
    # One row repeated.
    assert describes(0, [(False, 0), adjacent])
    # A base off its boundary; rows 14 bytes past a multiple of 16; two
    # dimensions of adjacent elements; none (every eighth element).
    assert not describes(8, [rows, adjacent])
    assert not describes(0, [(False, 526), adjacent])
    assert not describes(0, [adjacent, adjacent])
    assert not describes(0, [rows, (False, 16)])


def test_a_key_that_holds_its_dtypes_is_asked_as_one_that_names_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launch's key names the dtype of each tensor (``str(dtype)``). A key
    written with the dtypes themselves, which the wrapper's emitters take
    too, is asked the same: its strides are counted in the same bytes."""
    form = "A along K, B along N"
    host = _host(form, tmp_path)
    plans, key = _marshalled(host, _FORMS[form].operands(), monkeypatch)
    assert key[0] == ("tensor", "torch.bfloat16", 2, (512, 256), (256, 1))
    held = tuple(("tensor", torch.bfloat16, *entry[2:]) for entry in key)
    _emit(plans, held)
    # Rows 16 bytes further apart are taken, rows 2 bytes further refused.
    _emit(plans, (("tensor", torch.bfloat16, 2, (512, 256), (264, 1)), *held[1:]))
    with _refused("A/B", "strides"):
        _emit(plans, (("tensor", torch.bfloat16, 2, (512, 256), (257, 1)), *held[1:]))


def test_a_plan_that_names_no_tensor_argument_has_no_map_over_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan that leaves out the tensor argument of an operand (the
    launcher's tests write such plans by hand) has no map over it, and the
    descriptor of its kernel is built as before. No wrapper is built for it
    either: the plan's emitter reads the same key."""
    form = "a residual staged through TMA"
    host = _host(form, tmp_path)
    plans, key = _marshalled(host, _FORMS[form].operands(), monkeypatch)
    arguments = {
        "tcgen05_ab_tma": ("lhs_idx", "rhs_idx"),
        "tcgen05_d_tma": ("d_idx",),
        "tcgen05_aux_tma": ("c_idx",),
    }
    left_out = []
    for plan in plans:
        names = arguments.get(str(plan["kind"]), ())
        maps = plan_facts.tcgen05_static_tensor_maps(plan)
        assert [each.index for each in maps] == [plan[name] for name in names]
        for name in names:
            without = {k: v for k, v in plan.items() if k != name}
            kept = plan_facts.tcgen05_static_tensor_maps(without)
            assert [each.index for each in kept] == [
                plan[other] for other in names if other != name
            ]
            with pytest.raises(KeyError, match=name):
                _emit([without], key)
            left_out.append(name)
    assert sorted(left_out) == ["c_idx", "d_idx", "lhs_idx", "rhs_idx"]
    bare = [{"kind": kind} for kind in arguments]
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=bare)
    assert launch_descriptor.cute_launch_descriptor(kernel).static_tensor_maps == ()


def test_the_kernel_binds_a_refused_layout_anew_and_proves_no_map_over_it() -> None:
    """How a launch comes to meet the refusal: only through the host function
    of another bind. A call of the kernel binds each refused layout anew, and
    that bind proves no TensorMap over the tensor: its default code has no
    A/B plan for an operand, and no output plan for the output. The
    exception is the tensor stored along its other axis, which its own bind
    stages along that axis."""
    form = "A along K, B along N"
    kernel = helion.kernel(
        plain_mm_into.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    operands = _FORMS[form].operands
    with _target("B200"):
        first = kernel.bind(operands())
        assert kernel.bind(operands()) is first
        for name, tensor, change, refusal in _launches(form):
            if refusal is None:
                continue
            relaid, _ = _operands(form, tensor, change)
            bound = kernel.bind(relaid)
            assert bound is not first, name
            source = bound.to_code(bound.config_spec.default_config())
            plans = (
                wrapper_plans(source) if "_helion_cute_wrapper_plans" in source else []
            )
            ab = [plan for plan in plans if plan["kind"] == "tcgen05_ab_tma"]
            d = [plan for plan in plans if plan["kind"] == "tcgen05_d_tma"]
            if name.startswith("the output"):
                if name.endswith("along its other axis"):
                    (plan,) = d
                    assert plan.get("d_column_major") is True, name
                else:
                    assert d == [], name
            elif name.endswith("along its other axis"):
                (plan,) = ab
                assert (plan.get("a_k_major", True), plan.get("b_k_major", False)) == (
                    (False, False) if name.startswith("A") else (True, True)
                ), name
            elif name in ("A one element on", "A four elements on"):
                # A misaligned-base 2-D K-major 16-bit A beside N-major B now
                # lowers via the boundary-masked ``tma_shifted`` prologue
                # (16B-aligned backed-up TensorMap + SMEM boundary zero-mask).
                (plan,) = ab
                assert plan.get("prologue_raw_mode") == "tma_shifted", name
                assert plan.get("prologue_tma_row_group") == 1, name
                assert plan.get("prologue_tma_base_shift") == (
                    1 if "one" in name else 4
                ), name
            else:
                assert ab == [], name
