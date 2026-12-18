"""Emit the ragged-K grouped GEMM of a proved per-group row contraction.

``out[g] = lhs[rows_g].T @ rhs[rows_g]`` (``ragged_k_gemm.py``) is a grouped
GEMM whose M and N are static and whose K is the group's row count.  The
kernel is compiled from a private packed grouped-GEMM template through the
existing grouped worklist lowering (a persistent two-CTA N,M worklist with
device group metadata and per-group TensorMaps), then rewritten to read both
row-major operands in place:

- the group metadata gives every group the full output extent and its row
  count as K: its interval from the first row some operand holds to the last;
- the A/B TensorMaps of a group cover each operand's rows from its first to
  the group's last, as M/N-major matrices (the feature axis is contiguous),
  and a tile reads them at the group's rows: TMA fills a row the operand
  does not hold, and the box rows past ``K``, with zeros, and no row is
  packed or copied (``rewrite_operands``);
- the operand loops run over the group's K;
- groups with no work for tensor cores have K set to zero. The spare warp
  zero-fills an empty output plane or evaluates a potentially wrapped flat
  index when the group start is the INT32_MIN sentinel
  (``rewrite_rowless_tiles``);
- the D TensorMap of a group is its ``[m, n]`` plane of the output;
- the epilogue stores the configured box (``cute_ragged_k_store_rows`` output
  rows by 128 columns) through the configured ring
  (``cute_ragged_k_store_stages``); the template's own are 32 rows and two
  stages.

An operand that is a window of a flat buffer (``RaggedKWindow``) adds one
kernel argument, the tensor its position is read from: every CTA loads the
position beside the group metadata, which lays the source's rows on the
buffer's.

No user function is retraced and no nested bound kernel is created; the outer
host program keeps its statements and launches the rewritten kernel where its
device loop was.
"""

from __future__ import annotations

import ast
import hashlib
import math
import re
import symtable
import textwrap
from typing import TYPE_CHECKING
from typing import cast

import torch

from ... import exc
from ... import language as hl
from ...runtime.config import Config
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..inductor_lowering_extra import patch_inductor_lowerings
from ..kernel_compiler import KernelCompiler
from ..variable_origin import ArgumentOrigin
from . import target_facts
from .compile_options import CONFIG_COMPILE_OPTION_KEYS
from .materialized_fission_codegen import _empty_graph
from .materialized_fission_codegen import _module_source
from .materialized_fission_codegen import prepend_missing_imports
from .memory_ops import tensor_has_specialized_tma_alignment
from .packet_flush_names import RAGGED_K_STORE_DESCRIPTOR
from .ragged_k_gemm import analyze_ragged_k_gemm
from .ragged_k_gemm import ragged_k_schedule
from .ragged_k_gemm import window_can_cut_a_row
from .split_k_workspace import cutlass_dtype_name
from .state import cute_env_state

if TYPE_CHECKING:
    from ..host_function import HostFunction
    from .ragged_k_gemm import RaggedKGemmProof
    from .ragged_k_gemm import RaggedKGemmSchedule
    from .ragged_k_gemm import RaggedKWindow

_TEMPLATE_NAME = "_ragged_k_grouped_gemm"
# The wrapper-plan flag of the rewritten kernel: the launcher validates the
# in-place operands against it (``_validate_tcgen05_ragged_k_operands``).
RAGGED_K_PLAN_KEY = "ragged_k_rows"
# The template's kernel arguments, in launch order; the position tensors of
# flat-buffer operands follow them.
_TEMPLATE_KERNEL_ARGS = ("offsets", "a", "weight", "out")
# The epilogue the grouped worklist template is compiled with: the output
# rows of a stored box (twice in its plan) and the stages of its store ring.
_TEMPLATE_BOX = (32, 32)
_TEMPLATE_RING = 2


def _field_name(operand: str) -> str:
    return f"ragged_k_{operand}_field"


def proof_windows(
    proof: RaggedKGemmProof,
) -> list[tuple[str, str, RaggedKWindow, int]]:
    """``(template operand, its TensorMap, window, features)`` of the
    flat-buffer operand, if the proof has one: the template's ``a`` is the
    proof's ``lhs`` and its ``weight`` the ``rhs`` (kernel operands B and A
    of the N,M worklist)."""
    return [
        (operand, tensormap, window, features)
        for operand, tensormap, window, features in (
            ("a", "b", proof.lhs_window, proof.m),
            ("weight", "a", proof.rhs_window, proof.n),
        )
        if window is not None
    ]


def _ragged_k_grouped_gemm(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The packed form the grouped worklist lowering compiles: group ``g``
    owns rows ``[offsets[g], offsets[g + 1])`` of ``a`` and ``out`` and the
    matrix ``weight[g]``."""
    groups, columns, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([groups, a.size(0), columns], block_size=[1, bm, bn]):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def template_config(schedule: RaggedKGemmSchedule, owner_config: Config) -> Config:
    """The grouped worklist config of the template: the two-CTA M tile is the
    output's ``bn`` columns, the N tile its ``bm`` rows."""
    config = Config(
        block_sizes=[schedule.bm, schedule.bn // 2, schedule.bk],
        l2_groupings=[1],
        loop_orders=[[0, 1, 2]],
        num_stages=schedule.stages,
        num_warps=8,
        pid_type="persistent_interleaved",
        tcgen05_grouped_mode="worklist_nm",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=schedule.stages,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
        tcgen05_grouped_worklist_source_m_tile=schedule.bm,
    )
    for key in CONFIG_COMPILE_OPTION_KEYS:
        if key in owner_config:
            config.config[key] = owner_config[key]
    return config


def _template_module(
    proof: RaggedKGemmProof,
    schedule: RaggedKGemmSchedule,
    owner: CompileEnvironment,
    owner_config: Config,
) -> tuple[ast.Module, list[dict[str, object]]]:
    """Compile the packed template on metadata-only tensors of the proved
    shapes: ``a`` one K tile wide with every group's ``m`` rows, ``weight``
    one K tile per group.

    The template's tensors are stand-ins that are made here and that no
    launch uses, and its bind has no example inputs. So where the worklist
    lowering asks whether the bind is held (``cute_mma._held_bind_proven``:
    every tensor within the reach of its row indices, in a bind whose key
    holds its host code and its caller), the answer for the template is no
    under either index type: under 32-bit row indices a bind without
    examples is not held (``host_values.key_the_caller``), and under 64-bit
    ones no bind is. The template is the worklist that a bind without that
    proof has. The kernel does not rest on the answer. What bounds the
    tensors that it addresses, the owner's, is this lowering's own proof
    (``analyze_ragged_k_gemm``: static sizes, operands that are row-major
    matrices, whose rows may lie further apart than their features, or one
    of them a window of a flat buffer, a dense output, and rows and output
    elements that stay below 2**31) and the launcher's row contract at each
    call. One worklist config asks for that proof, an N,M ring of more than
    ``TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES`` stages, and the
    template refuses that depth whatever the proof says: such a ring needs
    the base of its destination proved too, which a stand-in's is not. The
    tile of this lowering holds six stages at most on a B200 and on a
    GB300."""
    from ...runtime.kernel import maybe_skip_dtype_check_in_meta_registrations
    from ..autotuner_heuristics import compiler_seed_configs
    from ..generate_ast import generate_ast

    child = CompileEnvironment(
        owner.device,
        owner.settings.copy(static_shapes=True),
        index_dtype=owner.index_dtype,
        is_distributed=False,
    )
    child.config_spec.num_sm = owner.config_spec.num_sm
    groups, m, n, bk = proof.groups, proof.m, proof.n, schedule.bk
    dtype = proof.lhs.dtype
    metadata = (
        ("a", (groups * m, bk), dtype),
        ("weight", (groups, n, bk), dtype),
        ("offsets", (groups + 1,), proof.offsets.dtype),
        ("out", (groups * m, n), dtype),
    )
    with owner.suspend(), child:
        arguments = [
            torch.empty(shape, dtype=dtype, device=child.device)
            for _name, shape, dtype in metadata
        ]
        for (name, _shape, _dtype), tensor in zip(metadata, arguments, strict=True):
            child.input_sources[tensor] = ArgumentOrigin(name).to_source()
        # The owner's operands carry the cache-key-backed base and row-stride
        # alignment checked before this compile; the rewritten descriptors
        # address whole rows of them, and the launcher checks every call.
        child_state = cute_env_state(child)
        child_state.proven_tma_inputs.update(arguments)
        compiler = KernelCompiler(child)
        with (
            maybe_skip_dtype_check_in_meta_registrations(),
            patch_inductor_lowerings(),
        ):
            host = compiler.compile(_ragged_k_grouped_gemm, list(arguments), {})
        with host:
            child.backend.host_structural_facts(host, child.config_spec)
            child.config_spec.compiler_seed_configs = compiler_seed_configs(
                child, host.device_ir
            )
            config = child.config_spec.normalized_config(
                template_config(schedule, owner_config)
            )
            module = generate_ast(host, config, False)
            return module, child_state.resolved_wrapper_plans


def _replace(source: str, old: str, new: str, count: int = 1) -> str:
    """Replace the ``count`` occurrences of ``old`` the template must hold."""
    if source.count(old) != count:
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped GEMM: the grouped worklist template no longer "
            f"holds {count} of {old[:72]!r}",
        )
    return source.replace(old, new)


_ROW_SHIFT = "tcgen05_grouped_tensormap_row_shift"
# The small class of an operand's template: one statement behind the
# template's initialization (``grouped_windowless_templates``).
_OPERAND_SMALL_CLASS = re.compile(
    r"^[ \t]*_cute_select_small_alloc_class\("
    r"tcgen05_grouped_tensormap_[ab]_smem_ptr, \d+\)\n",
    re.MULTILINE,
)
# That statement in any other text.
_OPERAND_SMALL_CLASS_LEFT = re.compile(
    r"_cute_select_small_alloc_class\(.*tcgen05_grouped_tensormap_[ab]_"
)


def without_row_window(source: str) -> str:
    """The packed template with every group's row map at the group's own rows
    and every operand's template in the class the host gave it.

    The template decides from its own operands what a row map holds of the
    device's fetch window (``_emit_mma_pipeline``,
    ``grouped_row_maps_windowed``): where its rows hold the window, the map
    of a short group starts ``row_shift`` rows in front of the group; where
    they do not, the rows' template takes the small class. Its operands are
    stand-ins, so neither is a fact of the in-place kernel's operands. The
    kernel maps its operands by other axes, where that shift does not apply,
    and the edits of ``rewrite_in_place`` name the template's statements
    without it. Its own descriptors start at an operand's first row for
    every group (``rewrite_operands``), and what they hold of the window is
    the proof's to say (``fetch_window_refusal``). The D template keeps the
    small class that every grouped kernel's has: the kernel stores whole
    tiles of a group's plane, and no box of a store leaves its map.

    Either statement in a text other than the one named here is refused by
    name: the kernel would keep it otherwise.
    """
    source = _OPERAND_SMALL_CLASS.sub("", source)
    if _OPERAND_SMALL_CLASS_LEFT.search(source):
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped GEMM: the grouped worklist template puts an "
            "operand's template into the small class in a text the in-place "
            "kernel cannot drop",
        )
    if _ROW_SHIFT not in source:
        return source
    source = re.sub(rf"^[ \t]*{_ROW_SHIFT} = .*\n", "", source, flags=re.MULTILINE)
    source = source.replace(
        f"(tcgen05_grouped_global_m_start - {_ROW_SHIFT})",
        "(tcgen05_grouped_global_m_start)",
    )
    source = source.replace(
        f"(tcgen05_grouped_problem_m + {_ROW_SHIFT}, ", "(tcgen05_grouped_problem_m, "
    )
    source = re.sub(
        rf"cute\.domain_offset\(\({_ROW_SHIFT}, 0(?:, 0)?\), (tma_tensor_[ab])\)",
        r"\1",
        source,
    )
    source = source.replace(f" + {_ROW_SHIFT}, 0), ", ", 0), ")
    if _ROW_SHIFT in source:
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped GEMM: the grouped worklist template keeps a row "
            "window the in-place kernel cannot drop",
        )
    return source


_PLANS_LINE = re.compile(
    rf"^(_helion__{_TEMPLATE_NAME[1:]}\._helion_cute_wrapper_plans = )(.*)$",
    re.MULTILINE,
)


def rewrite_plans(
    plans: list[dict[str, object]],
    proof: RaggedKGemmProof,
    schedule: RaggedKGemmSchedule,
) -> list[dict[str, object]]:
    """The wrapper plans of the in-place kernel: both physical operands are
    M/N-major views of the row-major matrices (the wrapper's descriptors
    permute them), the grouped plan names the row contract the launcher
    checks, and the store plan carries the schedule's box and ring.

    The template's tensors are stand-ins, none of which its bind proves
    apart from another, so its worklist carries the launch guard of a
    stored tensor that may share bytes with a loaded one
    (``helion_mma_dag_alias``, ``cute_mma._grouped_worklist_alias_plan``).
    The in-place kernel keeps that plan: a launch hands it the owner's
    tensors under the template's names and at the template's positions, and
    the guard compares their spans. The vector that the device reads a
    window's position from (``_field_name``) is the caller's memory too and
    is loaded: it joins the plan's tensors at the position the launch
    passes it. The guard's plan follows the three plans of the worklist."""
    plans = [dict(plan) for plan in plans]
    guards = [plan for plan in plans if plan.get("kind") == "helion_mma_dag_alias"]
    plans = [plan for plan in plans if plan.get("kind") != "helion_mma_dag_alias"]
    kinds = [plan.get("kind") for plan in plans]
    if len(guards) > 1 or kinds != [
        "tcgen05_grouped_static_persistent",
        "tcgen05_ab_tma",
        "tcgen05_d_tma",
    ]:
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped GEMM: unexpected template plans "
            f"{[plan.get('kind') for plan in guards] + kinds}",
        )
    for guard in guards:
        for key in ("tensor_names", "tensor_idx", "stored"):
            if not isinstance(guard.get(key), list):
                raise exc.BackendUnsupported(
                    "cute", "ragged-K grouped GEMM: unexpected template guard plan"
                )
            guard[key] = list(cast("list[object]", guard[key]))
    grouped, operands, store = plans
    a_idx = _TEMPLATE_KERNEL_ARGS.index("a")
    weight_idx = _TEMPLATE_KERNEL_ARGS.index("weight")
    if (
        operands.get("b_k_major") is not True
        or operands.get("lhs_rank3_grouped_nt") is not True
        or "a_k_major" in operands
        or "lhs_tma_order" in operands
        or "rhs_tma_order" in operands
        or grouped.get("device_layout_kind") != "offsets"
        or grouped.get("orientation") != "nm"
        or (grouped.get("lhs_idx"), grouped.get("rhs_idx")) != (a_idx, weight_idx)
        # Kernel operand A of the N,M worklist is the template's ``weight``.
        or (operands.get("lhs_idx"), operands.get("rhs_idx")) != (weight_idx, a_idx)
        or store.get("d_idx") != _TEMPLATE_KERNEL_ARGS.index("out")
        or (store.get("epi_tile_n"), store.get("d_store_box_n")) != _TEMPLATE_BOX
        or store.get("c_stage_count") != _TEMPLATE_RING
    ):
        raise exc.BackendUnsupported(
            "cute", "ragged-K grouped GEMM: unexpected template operand plan"
        )
    # The template records the rows that its row maps keep of the device's
    # fetch window (``row_fetch_window_rows``), for the launcher's check of
    # a compiled kernel's row operand: a count of its stand-in operands,
    # like the row shift that ``without_row_window`` takes out of its
    # source. The in-place kernel's descriptors start at an operand's first
    # row for every group, and what they hold of the window is the proof's
    # to say.
    grouped.pop("row_fetch_window_rows", None)
    store.update(
        epi_tile_n=schedule.store_rows,
        d_store_box_n=schedule.store_rows,
        c_stage_count=schedule.store_stages,
    )
    operands.update(a_k_major=False, b_k_major=False)
    views = {"a": "rhs_tma", "weight": "lhs_tma"}
    for view in views.values():
        operands[f"{view}_order"] = (1, 0)
    for position, (operand, _tensormap, window, features) in enumerate(
        proof_windows(proof)
    ):
        # A flat buffer has no axes to permute: its descriptor view is the
        # plan's static geometry (the rows the matrix operand has, where the
        # buffer holds them), and the launcher checks the buffer and the
        # tensor its position is read from.
        view = views[operand]
        del operands[f"{view}_order"]
        operands[f"{view}_flat"] = (
            features,
            min(proof.rows, window.rows(features)),
            window.pitch,
        )
        # (the kernel computes the position in the vector's integer type, as
        # the source does: a launch keeps that type)
        grouped["ragged_k_lhs_window" if operand == "a" else "ragged_k_rhs_window"] = (
            len(_TEMPLATE_KERNEL_ARGS) + position,
            window.index,
            window.pitch,
            window.elements,
            str(window.field.dtype),
        )
        for guard in guards:
            cast("list[object]", guard["tensor_names"]).append(_field_name(operand))
            cast("list[object]", guard["tensor_idx"]).append(
                len(_TEMPLATE_KERNEL_ARGS) + position
            )
            cast("list[object]", guard["stored"]).append(False)
    # The rows each operand was bound with (left, right): a matrix of a
    # launch holds at least its own, which the kernel's descriptors cover.
    grouped[RAGGED_K_PLAN_KEY] = (proof.lhs_rows, proof.rhs_rows)
    grouped["ragged_k_d_idx"] = store["d_idx"]
    # The element type of the operands and the output: the MMA, the staged
    # tiles and the descriptors' boxes are compiled for it, whatever the
    # tensors of a launch hold.
    grouped["ragged_k_dtype"] = str(proof.lhs.dtype)
    # The integer type of the offsets: the kernel keeps a group's first row
    # and the row behind its last in it, so a launch is held to that type
    # (``CuteLaunchDescriptor.held_layouts``). The template's plan names it
    # only for the worklists that a held bind is offered
    # (``cute_mma._worklist_names_layout_type``), and the template's bind is
    # not held.
    grouped["device_layout_dtype"] = str(proof.offsets.dtype)
    return plans + guards


# The first of the operands' rows to the last, [low, high): once per CTA, in
# 64 bits.
_HULL = ("ragged_k_rows_low", "ragged_k_rows_high")


def rewrite_operands(source: str, proof: RaggedKGemmProof, index: str) -> str:
    """Read both operands through descriptors of the rows they hold: one
    rule, for a matrix and for a flat buffer.

    Every operand has a grid of rows, once per CTA, in 64 bits: ``lead``,
    the operand's rows in front of the source's row 0 (below zero where row
    0 lies in front of the operand), ``first``, the element its row 0 starts
    at, and ``rows``, the rows it holds whole from there.  Row ``r`` of the
    source is the grid's row ``r + lead``, and ``skew`` is ``lead`` as a
    tile's 32-bit row coordinate takes it.

    - A matrix: ``lead`` and ``first`` are zero and ``rows`` its row count.
    - A flat buffer: the source reads row ``r`` at element ``base + r *
      pitch``, ``base`` the position it computes from device data.  The
      kernel computes the same ``base``: in the position's integer type as
      the source does (``//`` rounds a negative position toward negative
      infinity and a 32-bit product wraps, here as there), then narrowed to
      the kernel's 32-bit index type where the source adds it to the row
      term (that term is made of tile indices, and a value without
      dimensions takes their type, so a 64-bit base keeps its low 32 bits).
      ``lead`` is the floored quotient of ``base`` by the pitch and
      ``first`` the remainder, an element of the buffer's first row (on a
      16-byte unit, as the position and the pitch are); the proof keeps a
      whole row behind every such element, so ``rows`` is at least one.

    An operand holds the whole rows ``[-lead, rows - lead)``. Its covered
    interval also includes either adjacent row if any feature is present.
    The hull ``[low, high)`` runs from the first covered row to the last.
    A group's K is its run from the first of its rows that some operand
    holds to the last one (``rewrite_in_place``): no operand's extent takes
    a row out of a group, and the rows a group has in front of the first
    row that is held, or behind the last, are no rows of it.

    Every group's descriptor of an operand starts at ``first``.  It ends at
    the group's last row or at the operand's last row, whichever comes
    first, and a tile's row coordinate is its row on the grid.  A row of
    the group that the operand holds is therefore read in place, a buffer's
    at the source's elements (the proof keeps the source's positions inside
    the index type).  A row in front of the operand, past its end or cut by
    a buffer's end has a coordinate outside the descriptor, which TMA fills
    with zeros: no element outside the operand is read, and the row stays a
    row of the group, in which the other operand's row meets zeros (a NaN
    there stays one, as in the source's ordinary lowering, which masks a
    read past a tensor's end to zero). When a buffer boundary cuts a row,
    ``rewrite_cut_rows`` accumulates that part of K with per-element bounds.
    The box rows behind the group's last row are outside
    the descriptor as well: no row of another group enters a tile.  A
    descriptor has no empty axis, so the one of a group that ends in front
    of the operand keeps the operand's first row, and the group's tiles
    take their coordinates behind it.

    The descriptor starts at the operand's first row whatever the group, so
    the device's fetch window behind it (``tensormap_fetch_window``) is the
    operand's own memory wherever the operand holds the window: no
    descriptor starts at a short group's rows (``fetch_window_refusal``)."""
    i32, i64 = "cutlass.Int32", "cutlass.Int64"
    start, k = "tcgen05_grouped_global_m_start", "tcgen05_grouped_problem_k"
    # Once per CTA, with the group metadata (after the kernel's dependency
    # wait): a position's load overlaps the offset loads.
    metadata = "    tcgen05_grouped_metadata_thread_idx = cute.arch.thread_idx()\n"
    # Every tile of the TMA warp: the tile views are made for each tile, the
    # descriptors only when the group changes.
    changed = (
        "tcgen05_grouped_tensormap_group_changed = tcgen05_grouped_metadata_idx "
        "!= tcgen05_grouped_tensormap_last_group\n"
    )
    indent = " " * 12
    grid: list[str] = []
    tiles: list[str] = []
    lows: list[str] = []
    highs: list[str] = []
    for operand, tensormap, base_row, extents, window, features, held in (
        # The packed template maps ``a`` by its rows from the group's first
        # and ``weight`` by the group's own matrix.
        (
            "a",
            "b",
            "tcgen05_grouped_global_m_start",
            ("tcgen05_grouped_problem_m", "(a.layout.stride[0], a.layout.stride[1])"),
            proof.lhs_window,
            proof.m,
            proof.lhs_rows,
        ),
        (
            "weight",
            "a",
            "tcgen05_grouped_group_idx",
            (
                "tcgen05_grouped_problem_n",
                "(weight.layout.stride[1], weight.layout.stride[2])",
            ),
            proof.rhs_window,
            proof.n,
            proof.rhs_rows,
        ),
    ):
        lead = f"ragged_k_{operand}_lead"
        first = f"ragged_k_{operand}_first"
        rows = f"ragged_k_{operand}_rows"
        skew = f"ragged_k_{operand}_skew"
        end = f"ragged_k_{operand}_end"
        row = f"ragged_k_{operand}_row"
        if window is None:
            grid += [
                f"{lead} = {i64}(0)",
                f"{first} = {i64}(0)",
                f"{rows} = {i64}({held})",
            ]
            # The feature axis first.
            strides = f"({operand}.layout.stride[1], {operand}.layout.stride[0])"
        else:
            origin = f"ragged_k_{operand}_origin"
            field = _field_name(operand)
            loaded = (
                f"({field}.iterator + {i64}({window.index}) * "
                f"{i64}({field}.layout.stride[0])).load()"
            )
            if window.field.dtype is torch.int64:
                position = (
                    f"{i64}({i32}({i64}({loaded}) // {i64}({window.divisor}) * "
                    f"{i64}({window.scale})))"
                )
            else:
                position = (
                    f"{i64}({i32}({loaded}) // {i32}({window.divisor}) * "
                    f"{i32}({window.scale}))"
                )
            # The positioned origin is already signed Int32. Its floored
            # quotient fits, and the wrapped multiply/subtract still gives
            # the mathematical remainder in [0, pitch). The flat allocation
            # and its row count also fit the index type. Keep the widened
            # names for interval comparisons with the other operand.
            grid += [
                f"{origin} = {position}",
                f"{lead} = {i64}({i32}({origin}) // {i32}({window.pitch}))",
                f"{first} = {i64}({i32}({origin}) - {i32}({lead}) * {i32}({window.pitch}))",
                (
                    f"{rows} = {i64}(({i32}({window.elements - features}) - {i32}({first})) // "
                    f"{i32}({window.pitch}) + {i32}(1))"
                ),
            ]
            strides = f"({i32}(1), {i32}({window.pitch}))"
        # (a 32-bit position lies fewer rows away than 32 bits count)
        grid.append(f"{skew} = {i32}({lead})")
        covered_lead, covered_rows = lead, rows
        if window is not None and window_can_cut_a_row(proof):
            # The descriptor contains whole rows. The group's interval also
            # includes the row on either side if any of its features exist.
            covered_lead, covered_rows = (
                "ragged_k_covered_lead",
                "ragged_k_covered_rows",
            )
            grid += [
                f"ragged_k_has_head = {first} > {i64}({window.pitch - features})",
                f"ragged_k_has_tail = {first} + {rows} * {i64}({window.pitch}) < {i64}({window.elements})",
                f"{covered_lead} = {lead} + {i64}(ragged_k_has_head)",
                f"{covered_rows} = {rows} + {i64}(ragged_k_has_head) + {i64}(ragged_k_has_tail)",
                f"ragged_k_head = {i32}(-{lead} - {i64}(1)) if ragged_k_has_head else {i32}({2**31 - 1})",
                f"ragged_k_tail = {i32}({rows} - {lead}) if ragged_k_has_tail else {i32}({2**31 - 1})",
            ]
        lows.append(f"{i64}(0) - {covered_lead}")
        highs.append(f"{covered_rows} - {covered_lead}")
        # Per tile: the grid's row behind the group's last row, and the
        # grid's row of the group's first, where the tile's row coordinate
        # starts.  A group that ends in front of the operand has no row on
        # the grid: its coordinates start behind the one row its descriptor
        # keeps.
        tiles += [
            f"{end} = {start} + {k} + {skew}",
            f"{row} = {start} + {skew} if {end} > {i32}(0) else {i32}(1)",
        ]
        base = f"tcgen05_grouped_tensormap_{tensormap}_base = {operand}.iterator + "
        source = _replace(
            source,
            f"{base}{index}({base_row}) * {index}({operand}.layout.stride[0])\n",
            f"{base}{first}\n",
        )
        # The grid's rows in front of the group's last row, at least one
        # and at most the operand's.  K is at least one row: the tiles of a
        # group without rows never reach these roles
        # (``rewrite_rowless_tiles``).
        extent, packed = extents
        source = _replace(
            source,
            f"cute.make_layout(({extent}, {k}), stride={packed})",
            f"cute.make_layout(({extent}, min(max({end}, {i32}(1)), "
            f"{i32}({rows}))), stride={strides})",
        )
        view = f"g{tensormap.upper()}_tma = cute.local_tile("
        source = _replace(
            source,
            f"{view}tma_tensor_{tensormap}, ",
            f"{view}cute.domain_offset((0, {row}), tma_tensor_{tensormap}), ",
        )
    low, high = _HULL
    grid += [f"{low} = min({', '.join(lows)})", f"{high} = max({', '.join(highs)})"]
    source = _replace(
        source, metadata, "".join(f"    {line}\n" for line in grid) + metadata
    )
    source = _replace(
        source,
        f"{indent}{changed}",
        "".join(f"{indent}{line}\n" for line in tiles) + f"{indent}{changed}",
    )
    windows = proof_windows(proof)
    if not windows:
        return source
    # The position tensors are kernel arguments after the template's own.
    fields = ", ".join(_field_name(operand) for operand, *_ in windows)
    kernel_args = ", ".join(_TEMPLATE_KERNEL_ARGS)
    source = _replace(source, f"({kernel_args}, ", f"({kernel_args}, {fields}, ")
    source = _replace(
        source, f", {kernel_args}, block=", f", {kernel_args}, {fields}, block="
    )
    return _replace(
        source,
        "out: torch.Tensor, *, _launcher=",
        f"out: torch.Tensor, {fields}, *, _launcher=",
    )


def _tma_store_policy(source: str, config: Config) -> str:
    """Apply the output priority before the cut-row path duplicates the store."""
    policy = config.cute_store_policy
    if policy == "default":
        return source
    priority = "evict_first" if policy == "streaming" else "evict_last"
    helper = f"_cute_tma_l2_{priority}"
    statement = CompileEnvironment.current().backend.library_imports[helper]
    source = _replace(source, "import torch\n", f"import torch\n{statement}\n")
    descriptor = RAGGED_K_STORE_DESCRIPTOR
    return _replace(source, f"{descriptor})", f"{descriptor}, cache_policy={helper}())")


def rewrite_epilogue(source: str, schedule: RaggedKGemmSchedule) -> str:
    """Store the schedule's box through the schedule's ring: the accumulator
    load, the staging buffers and the TMA store all follow the epilogue tile,
    whose 128 columns are a CTA's half of the two-CTA M tile."""
    rows, ring = schedule.store_rows, schedule.store_stages
    if rows != _TEMPLATE_BOX[0]:
        tile = "(cute.make_layout(128), cute.make_layout(%d))"
        source = _replace(source, tile % _TEMPLATE_BOX[0], tile % rows, 2)
        # Eight accumulator columns of every row per repetition.
        load = "cute.nvgpu.tcgen05.Ld16x256bOp(cute.nvgpu.tcgen05.Repetition.x%d)"
        source = _replace(source, load % (_TEMPLATE_BOX[0] // 8), load % (rows // 8))
    if ring != _TEMPLATE_RING:
        for statement in (
            "cutlass.utils.layout.LayoutEnum.COL_MAJOR, tcgen05_store_epi_tile, %d)",
            "cutlass.pipeline.PipelineTmaStore.create(num_stages=%d, ",
            "+ cutlass.Int32(_tcgen05_subtile)) %% cutlass.Int32(%d)\n",
        ):
            source = _replace(source, statement % _TEMPLATE_RING, statement % ring)
    return source


def rewrite_cut_rows(
    source: str, proof: RaggedKGemmProof, schedule: RaggedKGemmSchedule
) -> str:
    """Keep the ordinary store loop for groups made entirely of whole rows.

    The scheduler carries the per-group cut flag in its mailbox. Only the
    epilogue of an affected group loads a scalar product at either edge.
    A finite matrix element times the descriptor's zero contributed zero
    to MMA. The runtime helper handles a nonfinite opposite element.
    """
    ((operand, _, window, _),) = proof_windows(proof)
    left = operand == "a"
    matrix = "weight" if left else "a"
    matrix_rows = proof.rhs_rows if left else proof.lhs_rows
    start, count = "tcgen05_grouped_global_m_start", "tcgen05_grouped_problem_k"
    read_start = f"            {start} = tcgen05_work_tile_smem[cutlass.Int32(8)]\n"
    selected = "            tcgen05_grouped_selected_tile_start = "
    source = _replace(
        source,
        read_start + selected,
        read_start
        + f"            {count} = tcgen05_work_tile_smem[cutlass.Int32(7)]\n"
        + "            ragged_k_group_cut = tcgen05_work_tile_smem[cutlass.Int32(4)] != 0\n"
        + selected,
    )
    loops = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "_tcgen05_subtile"
    ]
    if len(loops) != 1 or loops[0].end_lineno is None:
        raise exc.BackendUnsupported(
            "cute", "ragged-K grouped GEMM: expected one epilogue subtile loop"
        )
    loop = loops[0]
    lines = source.splitlines(keepends=True)
    plain = "".join(lines[loop.lineno - 1 : loop.end_lineno])
    indent = " " * loop.col_offset
    body = indent + "    "
    transfer = (
        body
        + "cute.copy(tcgen05_tiled_copy_t2r, tcgen05_tTR_tAcc_nm, tcgen05_tTR_rAcc)\n"
    )
    correction = (
        f"{body}ragged_k_coords = _ragged_k.epilogue_coordinates(thr_mma, tcgen05_thr_copy_t2r, tcgen05_tiled_copy_r2s, "
        f"({schedule.bn}, {schedule.bm}), tcgen05_store_epi_tile, cutlass.Int32(_tcgen05_subtile))\n"
        f"{body}_ragged_k.accumulate_edges(tcgen05_tRS_rAcc, ragged_k_coords, {matrix}, {operand}, "
        f"ragged_k_{operand}_origin, {window.pitch}, {window.elements}, {matrix_rows}, {left}, "
        f"tcgen05_grouped_cta_tile_idx_m * {schedule.bm}, tcgen05_grouped_cta_tile_idx_n * {schedule.bn}, "
        f"{start}, {count}, ragged_k_head_offset, ragged_k_tail_offset)\n"
    )
    # The cold loop handles each subtile with the same instruction sequence.
    cold = _replace(plain, transfer, transfer + correction)
    cold = _replace(
        cold,
        "cutlass.range(tcgen05_subtile_count, unroll_full=True)",
        "cutlass.range(tcgen05_subtile_count, unroll=1)",
    )
    offsets = "".join(
        f"{body}ragged_k_{edge}_offset = ragged_k_{edge} - {start} if {start} <= ragged_k_{edge} and ragged_k_{edge} < {start} + {count} else cutlass.Int32(-1)\n"
        for edge in ("head", "tail")
    )
    return _replace(
        source,
        plain,
        f"{indent}if not ragged_k_group_cut:\n"
        + textwrap.indent(plain, "    ")
        + f"{indent}else:\n"
        + offsets
        + textwrap.indent(cold, "    "),
    )


# The warp of the template's block that has no role: the epilogue warps are
# 0 to 3, the MMA warp 4, the TMA warp 5 and the scheduler warp 6.
_SPARE_WARP = 7


def rewrite_rowless_tiles(
    source: str, proof: RaggedKGemmProof, schedule: RaggedKGemmSchedule
) -> str:
    """Use the spare warp for groups scheduled with K zero.

    A persistent worker owns a fixed sequence of tiles. The scheduler sends
    its TMA, MMA and epilogue warps only groups with ordinary contraction
    work. The spare warp visits the same sequence independently and writes
    its CTA's half of each K-zero tile. This overlaps the spare warp's
    stores with the other roles' work on live groups.

    A genuinely empty group has a zero output plane. The spare warp writes
    it in 16-byte stores, two row segments per warp instruction. For a flat
    buffer, an INT32_MIN group start designates an index that may wrap into
    an operand. The spare warp calls ``wrapped_fragment`` for those tiles;
    a wrapped nonfinite value can contribute NaN even beyond the matrix.

    A launch with no K-zero groups pays the spare warp's walk over its tile
    indices.

    The stores are plain global writes, where every other output byte leaves
    through the group's D TensorMap, so what the TensorMap would bound is
    refused here by name: an output of partial tiles (a raw store does not
    clip), an element offset past ``Int32``, an output of another dtype than
    the operands', and a kernel that waits for the stream's previous kernel
    in its roles only (the template waits in every thread at the kernel's
    entry, ahead of its group layout reads; the spare warp has no wait of its
    own).  The spare warp runs with the lowered register count of the
    template's non-epilogue warps.
    """
    i32 = "cutlass.Int32"
    element = proof.output.dtype
    dtype = cutlass_dtype_name(element)
    bm, bn = schedule.bm, schedule.bn
    if (
        proof.m % bm
        or proof.n % bn
        or proof.groups * proof.m * proof.n >= 1 << 31
        or element != proof.lhs.dtype
    ):
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped GEMM: the zero stores of rowless tiles need an "
            "output of whole tiles, fewer than 2**31 elements and the "
            "operands' dtype",
        )
    # A 16-byte store holds ``width`` elements; a CTA's half of a tile row
    # (``bn // 2`` columns) is ``chunks`` of them.
    width = 16 // element.itemsize
    chunks = bn // 2 // width
    steps = bm * chunks // 32
    if (
        16 % element.itemsize
        or bn // 2 % width
        or bm * chunks % 32
        # The block's own tuple: compile options follow it in the call.
        or f"block=(32, {_SPARE_WARP + 1}, 1)" not in source
    ):
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped GEMM: the template's block or tile no longer "
            "leaves the rowless tiles a spare warp of whole 16-byte stores",
        )
    roles_end = (
        "    if tcgen05_tma_warp:\n"
        "        tcgen05_ab_pipeline.producer_tail(tcgen05_ab_producer_state)\n"
    )
    wait = "cute.arch.griddepcontrol_wait()"
    if source.count(roles_end) == 1 and (
        wait in source and f"\n    {wait}\n" not in source[: source.index(roles_end)]
    ):
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped GEMM: the zero stores of rowless tiles need the "
            "dependent launch's wait at the kernel's entry, in every thread",
        )
    scheduler = "tcgen05_grouped_selected_sched"
    tile = "tcgen05_grouped_selected_work_tile"
    head = f"        while {tile}.is_valid_tile:\n"
    publish = f"            if cute.arch.lane_idx() == {i32}(0):\n"
    advance = f"            {scheduler}.advance_to_next_work()\n"
    tail = (
        "            tcgen05_sched_pipeline_producer_state.advance()\n"
        "            cute.arch.sync_warp()\n"
    )
    create = re.search(rf"^        {scheduler} = (.*)$", source, re.MULTILINE)
    # A published tile's coordinates: the statements between the search
    # result and the mailbox.
    first = f"\n                tcgen05_grouped_selected_group_search_result = {tile}.group_search_result\n"
    last = f"\n                tcgen05_work_tile_smem[{i32}(0)] = tcgen05_grouped_selected_cta_tile_idx_m\n"
    if (
        create is None
        or source.count(head + publish) != 1
        or source.count(tail + advance) != 1
        or source.count(first) != 1
        or source.count(last) != 1
        or not source.index(head + publish) < source.index(first) < source.index(last)
    ):
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped GEMM: the grouped worklist template no longer "
            "holds the scheduler loop the rowless tiles are taken out of",
        )
    # The spare warp walks as the scheduler warp does and reads a tile's
    # coordinates with the scheduler warp's statements, renamed.
    prefix = "ragged_k_rowless"
    coordinates = (
        source[source.index(first) + 1 : source.index(last) + 1]
        .replace(tile, f"{prefix}_tile")
        .replace("tcgen05_grouped_selected_", f"{prefix}_")
    )
    # The scheduler warp: a tile is published when its group has rows.
    begin = source.index(head + publish) + len(head)
    end = source.index(tail + advance) + len(tail)
    published = "".join(
        f"    {line}" for line in source[begin:end].splitlines(keepends=True)
    )
    live = f"            if {tile}.group_search_result.problem_shape_k != {i32}(0):\n"
    source = source[:begin] + live + published + source[end:]
    result = f"{prefix}_group_search_result"
    row = f"{i32}(out.layout.stride[0])"
    zero = f"{dtype}(0.0)" if element.is_floating_point else f"{dtype}(0)"
    fragments = (
        f"for {prefix}_step in cutlass.range({i32}(0), {i32}({steps}), {i32}(1), unroll=4):\n"
        f"    {prefix}_chunk = {prefix}_step * {i32}(32) + {prefix}_lane\n"
        f"    {prefix}_at = {prefix}_base + ({prefix}_chunk // {i32}({chunks})) * {row} + ({prefix}_chunk % {i32}({chunks})) * {i32}({width})\n"
        f"    {prefix}_store = cute.make_tensor(cute.make_ptr({dtype}, {prefix}_at.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(({width},), stride=(1,)))\n"
    )
    zero_stores = fragments + f"    cute.autovec_copy({prefix}_zeros, {prefix}_store)\n"
    plain_stores = textwrap.indent(zero_stores, " " * 16)
    stores = plain_stores
    sentinel = f"{i32}({-(1 << 31)})"
    window_args = proof_windows(proof)
    if window_args:
        ((operand, _, window, features),) = window_args
        matrix = "weight" if operand == "a" else "a"
        matrix_rows = proof.rhs_rows if operand == "a" else proof.lhs_rows
        divisor = math.gcd(window.pitch, 1 << 32)
        inverse = pow(window.pitch // divisor, -1, (1 << 32) // divisor)
        # The 32-bit flat subscript may wrap back to a valid element even
        # when a row is outside both nominal grids. Route just such groups
        # to the spare warp. INT32_MIN cannot be on a window's row grid:
        # its 32-bit origin and elements are in units of at least 8 elements
        # per row. Matrix rows start at zero.
        origin = f"ragged_k_{operand}_origin"
        slot = f"{i32}(tcgen05_grouped_metadata_group)"
        starts = f"        tcgen05_grouped_starts[{slot}] = "
        extent = f"        tcgen05_grouped_problem_sizes[{slot}, {i32}(2)] = "
        visible_start = f"{i32}(tcgen05_grouped_visible_start)"
        if window_can_cut_a_row(proof):
            # The ordinary starts span at most the matrix and the buffer
            # on its grid. Their features are at least one 256-wide tile,
            # so their 32-bit element bounds leave a spare bit in the row.
            visible_start += (
                f" * {i32}(2) + {i32}((tcgen05_grouped_visible_start <= ragged_k_head and ragged_k_head < tcgen05_grouped_visible_end) or "
                "(tcgen05_grouped_visible_start <= ragged_k_tail and ragged_k_tail < tcgen05_grouped_visible_end))"
            )
            # Slot 4 repeated the group ID in slot 3. The in-place B map
            # no longer uses that copy. Publish the cut flag and unpack
            # the original start for the TMA and epilogue roles.
            read = "(tcgen05_grouped_starts.iterator + tcgen05_grouped_selected_metadata_idx * cutlass.Int32(tcgen05_grouped_starts.layout.stride[0])).load()"
            slot = "                    tcgen05_work_tile_smem[cutlass.Int32(4)] = "
            source = _replace(
                source,
                slot + "tcgen05_grouped_selected_group_idx\n",
                f"                    ragged_k_start_flags = {read}\n"
                + slot
                + "ragged_k_start_flags & 1\n",
            )
            source = _replace(
                source,
                "tcgen05_work_tile_smem[cutlass.Int32(8)] = " + read + "\n",
                "tcgen05_work_tile_smem[cutlass.Int32(8)] = ragged_k_start_flags >> 1\n",
            )
            source = _replace(
                source,
                "            tcgen05_grouped_group_idx = tcgen05_work_tile_smem[cutlass.Int32(4)]\n",
                "",
            )
            if re.search(r"\btcgen05_grouped_group_idx\b", source):
                raise exc.BackendUnsupported(
                    "cute",
                    "ragged-K grouped GEMM: the operand map still uses the scheduler's duplicate group ID",
                )
        source = _replace(
            source,
            starts + f"{i32}(tcgen05_grouped_visible_start)\n",
            starts + f"{sentinel} if ragged_k_wrap else {visible_start}\n",
        )
        source = _replace(
            source,
            extent + f"{i32}(tcgen05_grouped_visible_extent)\n",
            extent
            + f"{i32}(0) if ragged_k_wrap else {i32}(tcgen05_grouped_visible_extent)\n",
        )
        m = f"{prefix}_cta_tile_idx_m * {bm} + {prefix}_chunk // {chunks}"
        n = f"{prefix}_cta_tile_idx_n * {bn} + ({result}.cta_tile_idx_m & 1) * {bn // 2} + ({prefix}_chunk % {chunks}) * {width}"
        wrapped_stores = (
            fragments
            + f"    _ragged_k.wrapped_fragment({prefix}_store, {matrix}, {operand}, offsets, "
            f"{prefix}_metadata_idx, {origin}, {m}, {n}, {window.pitch}, {window.elements}, "
            f"{matrix_rows}, {operand == 'a'}, {divisor}, {inverse}, {schedule.bk})\n"
        )
        # The tag is fixed for the whole group. Keep its shared load and
        # the wrapped-address arithmetic outside the ordinary zero-store loop.
        stores = (
            f"                if tcgen05_grouped_starts[{prefix}_metadata_idx] == {sentinel}:\n"
            + textwrap.indent(wrapped_stores, " " * 20)
            + "                else:\n"
            + textwrap.indent(zero_stores, " " * 20)
        )
    body = (
        f"    if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == {i32}({_SPARE_WARP}):\n"
        f"        {prefix}_sched = {create.group(1)}\n"
        f"        {prefix}_tile = {prefix}_sched.initial_work_tile_info()\n"
        f"        {prefix}_lane = cute.arch.lane_idx()\n"
        f"        {prefix}_zeros = cute.make_rmem_tensor({width}, {dtype})\n"
        f"        for {prefix}_element in cutlass.range_constexpr({width}):\n"
        f"            {prefix}_zeros[{prefix}_element] = {zero}\n"
    )

    def visit_tiles(output_stores: str) -> str:
        return (
            f"        while {prefix}_tile.is_valid_tile:\n"
            f"            if {prefix}_tile.group_search_result.problem_shape_k == {i32}(0):\n"
            f"{coordinates}"
            # The group's plane, the tile's first row, and the columns of this
            # CTA's half: the CTA's rank in the cluster is the low bit of its
            # own tile index along the two-CTA dimension.
            f"                {prefix}_base = out.iterator + ({i32}({prefix}_metadata_idx * {i32}({proof.m})) + {prefix}_cta_tile_idx_m * {i32}({bm})) * {row} + {prefix}_cta_tile_idx_n * {i32}({bn}) + ({result}.cta_tile_idx_m & {i32}(1)) * {i32}({bn // 2})\n"
            f"{output_stores}"
            f"            {prefix}_sched.advance_to_next_work()\n"
            f"            {prefix}_tile = {prefix}_sched.get_current_work()\n"
        )

    if window_args and 0 < proof.groups <= 32:
        # All group tags fit in one warp vote. A kernel without a wrapped
        # group can use the original zero-streaming traversal throughout.
        body += (
            f"        {prefix}_tag = tcgen05_grouped_starts[{prefix}_lane % {i32}({proof.groups})]\n"
            f"        if not cute.arch.vote_any_sync({prefix}_tag == {sentinel}):\n"
            + textwrap.indent(visit_tiles(plain_stores), " " * 4)
            + "        else:\n"
            + textwrap.indent(visit_tiles(stores), " " * 4)
        )
    else:
        body += visit_tiles(stores)
    return _replace(source, roles_end, body + roles_end)


def rewrite_in_place(
    source: str,
    proof: RaggedKGemmProof,
    schedule: RaggedKGemmSchedule,
    plans: list[dict[str, object]],
    index: str,
) -> tuple[str, list[dict[str, object]]]:
    """Turn the packed template kernel into the in-place ragged-K kernel
    (module docstring).  Every edit names the exact statement it replaces and
    fails the compile when the template no longer holds it.  ``index`` is the
    kernel's index type: the template adds its descriptor bases in it, and
    a group's interval is taken from a start and a count narrowed to the
    index type, as the source's are where they meet the row tile's indices
    (a count the index type cannot hold: the comment at the statement)."""
    total = proof.groups * proof.m
    source = without_row_window(source)
    bm, bn, bk, stages = schedule.bm, schedule.bn, schedule.bk, schedule.stages
    dtype = cutlass_dtype_name(proof.lhs.dtype)
    i32 = "cutlass.Int32"
    layout = "cutlass.Int64" if proof.offsets.dtype is torch.int64 else i32
    group = f"{i32}(tcgen05_grouped_metadata_group)"
    k = "tcgen05_grouped_problem_k"
    # Group metadata: a group's rows are the run of its interval, [start,
    # start + count), from the first of its rows that some operand holds to
    # the last one (``rewrite_operands``): their count becomes its K, and its
    # M is the output's (static) row extent.  No operand's own extent takes
    # a row out of that run: a row one operand does not hold is a row of
    # zeros beside the other's, and a row between two operands that lie
    # apart is one on both sides.  The rows in front of the first held row
    # and behind the last are zeros on both sides wherever they lie, and are
    # no rows of the group: one that holds no row of either operand has no
    # row, and none of its tiles enters the MMA pipeline
    # (``rewrite_rowless_tiles``).  The template's statements clip the count
    # before they add the start, which would end a group that starts in
    # front of an operand early, by the rows it has there.
    raw_start, raw_count = "tcgen05_grouped_raw_start", "tcgen05_grouped_raw_extent"
    ahead, first, last = (
        "ragged_k_rows_ahead",
        "ragged_k_rows_first",
        "ragged_k_rows_last",
    )
    low, high = _HULL
    i64 = "cutlass.Int64"
    zero = f"{layout}(0)"
    clipped = f"{layout}({total})"
    template_end = (
        f"tcgen05_grouped_source_end = {raw_start} + min({raw_count}, {clipped})\n"
    )
    if index == i32:
        # The source's rows are ``start + r.index`` in the 32-bit index
        # type, where the sum wraps: the group is a run of ``count`` rows
        # around the 2**32 values of that type.  An operand's rows are a
        # run as well, and the group and the operands' rows from the first
        # to the last are each shorter than half of the type's values (the
        # proof's bound): a group meets an operand in one run, and it meets
        # two operands in the order of their rows (one that left the upper
        # operand does not come round to the lower).  Per operand, on its
        # grid: ``gap``, the group's first row counted forward from the
        # operand's first row around the type.  A group that starts inside
        # the operand has its rows from there; any other reaches the
        # operand's first row after the ``2**32 - gap`` rows it has ahead
        # of it, if it has more (a group that starts below the operand, or
        # one whose rows wrap around the type into the rows in front of row
        # 0 that a buffer holds).  ``count`` is the rows of the group the
        # operand holds, ``first`` the source's row of the first of them
        # and ``last`` the row behind the last; an operand that holds none
        # takes part in neither end (its ``first`` is ``high`` and its
        # ``last`` is ``low``).  The group's rows run from the lower
        # ``first`` to the higher ``last``, and a group no operand holds a
        # row of has none.
        turn = f"{i64}({1 << 32})"
        run: list[str] = []
        for operand in ("a", "weight"):
            lead, rows = f"ragged_k_{operand}_lead", f"ragged_k_{operand}_rows"
            window = proof.lhs_window if operand == "a" else proof.rhs_window
            if window is not None and window_can_cut_a_row(proof):
                lead, rows = "ragged_k_covered_lead", "ragged_k_covered_rows"
            shift, gap, before, row, count, begin, end = (
                f"ragged_k_rows_{operand}_{name}"
                for name in ("shift", "gap", "ahead", "row", "count", "first", "last")
            )
            held = f"if {count} > {i64}(0) else"
            run += [
                f"{shift} = {i64}({raw_start}) + {lead}",
                f"{gap} = {shift} + {turn} if {shift} < {i64}(0) else {shift}",
                (
                    f"{before} = min({turn} - {gap}, {i64}({raw_count})) "
                    f"if {gap} >= {rows} else {i64}(0)"
                ),
                f"{row} = {gap} if {gap} < {rows} else {i64}(0)",
                f"{count} = min({i64}({raw_count}) - {before}, {rows} - {row})",
                f"{begin} = {row} - {lead} {held} {high}",
                f"{end} = {row} - {lead} + {count} {held} {low}",
            ]
        run += [
            f"{first} = min(ragged_k_rows_a_first, ragged_k_rows_weight_first)",
            f"{last} = max(max(ragged_k_rows_a_last, ragged_k_rows_weight_last), {first})",
        ]
        windows = proof_windows(proof)
        if windows:
            ((operand, _, window, features),) = windows
            # Keep the original wide predicate for a window. The scalar
            # path and the ordinary lowering activate the same final tile.
            wide_layout = proof.offsets.dtype is torch.int64
            full_count = "ragged_k_wide_count" if wide_layout else raw_count
            if wide_layout:
                run.insert(
                    0,
                    f"{raw_count} = min(ragged_k_wide_count, (({raw_count} + {bk - 1}) // {bk}) * {bk})",
                )
            wrap = [
                f"ragged_k_linear_first = ragged_k_{operand}_origin + {i64}({raw_start}) * {i64}({window.pitch})",
                f"ragged_k_linear_last = ragged_k_linear_first + ({i64}({raw_count}) - 1) * {i64}({window.pitch}) + {features - 1}",
                f"ragged_k_wrap = {raw_count} > 0 and (ragged_k_linear_first < {i64}({window.elements - (1 << 32)}) or ragged_k_linear_last >= {i64}({1 << 32}))",
            ]
            if window_can_cut_a_row(proof):
                # The matrix covers this whole group, so its rows already
                # give the full interval. The proof bounds matrix_rows *
                # pitch below 2**31, so no flat sum can wrap back in bounds.
                matrix_rows = proof.rhs_rows if operand == "a" else proof.lhs_rows
                run = [
                    f"{first} = {i64}({raw_start})",
                    f"{last} = {first} + {i64}({raw_count})",
                    "ragged_k_wrap = cutlass.Boolean(False)",
                    f"if not ({raw_start} >= 0 and {full_count} > 0 and {i64}({full_count}) <= {i64}({matrix_rows}) - {i64}({raw_start})):",
                    *("    " + line for line in (*run, *wrap)),
                ]
            else:
                run.extend(wrap)
        source = _replace(
            source, template_end, "".join(f"{line}\n        " for line in run)[:-8]
        )
    else:
        # A 64-bit index type: the rows are 64-bit and both operands are
        # matrices (a window is declined), whose rows start at row 0: the
        # rows some operand holds are [low, high) whole, and a group's run
        # among them is its rows there.  A run that wraps around the type
        # comes back below zero.  The intersection takes the rows in front
        # of ``low`` off the count first, and adds nothing that can leave
        # the type (a start at the type's lowest value has more rows in
        # front of row 0 than any count).
        source = _replace(
            source,
            template_end,
            f"{ahead} = min(max({low} - max({raw_start}, {i64}({-((1 << 63) - 1)})), "
            f"{i64}(0)), {raw_count})\n"
            f"        {first} = min(max({raw_start}, {low}), {high})\n"
            f"        {last} = {first} + min({i64}({raw_count}) - {ahead}, "
            f"{high} - {first})\n",
        )
    source = _replace(
        source,
        f"tcgen05_grouped_visible_start = min(max({raw_start}, {zero}), {clipped})\n",
        f"tcgen05_grouped_visible_start = {layout}({first})\n",
    )
    source = _replace(
        source,
        "tcgen05_grouped_visible_end = min(max(tcgen05_grouped_source_end, "
        f"{zero}), {clipped})\n",
        f"tcgen05_grouped_visible_end = {layout}({last})\n",
    )
    # Where a 64-bit value of the offsets meets the row tile's indices, which
    # have the kernel's index type, the source narrows it: a value without
    # dimensions takes the type of the tensor it is added to or compared
    # with.  Under a 32-bit index type the kernel therefore narrows both:
    # - the start: the rows are ``start + r.index``, so a 64-bit start keeps
    #   its low 32 bits (offsets [2**32, 2**32 + 5] name rows 0 to 4);
    # - the count.  Where the offsets' 64-bit difference is zero or below,
    #   the row tile is empty, whatever its low 32 bits are.  A count above
    #   zero that the index type holds is the tile's row count, and
    #   narrowing leaves it as it is.  A count of 2**31 or more is no value
    #   of the index type, and the source names no rows the kernel could
    #   follow: interpreted, its tile walks every row of the count, past
    #   the operands. Matrix-only kernels keep the positive low count,
    #   eight at 2**32 + 8. A flat window has the ordinary unmasked
    #   lowering's final tile: the low count determines how many K tiles
    #   run and the original wide count determines their active lanes.
    # The interval the worklist clips is the one of those two values.
    #
    # The template narrows by itself, as its own sources do, where a group's
    # size meets the row indices in a comparison: both entries at their
    # reads and the low 32 bits of their difference
    # (``_emit_tcgen05_device_segments_setup``).  That is another count
    # where the 64-bit difference is zero or below and its low 32 bits are
    # not (offsets [5, 8 - 2**32]: three rows there, no row of this source).
    # The kernel reads both entries whole and narrows the two values itself.
    if index == i32 and layout != i32:
        source, reads = re.subn(
            rf"^([ \t]*tcgen05_grouped_raw_(?:start|end) = )"
            rf"{re.escape(layout)}\({re.escape(i32)}\((.*\.load\(\))\)\)\n",
            rf"\g<1>{layout}(\g<2>)\n",
            source,
            flags=re.MULTILINE,
        )
        if reads != 2:
            raise exc.BackendUnsupported(
                "cute",
                "ragged-K grouped GEMM: the grouped worklist template no longer "
                f"narrows its two offsets where it reads them ({reads} of 2)",
            )
        template_extent = (
            "        tcgen05_grouped_raw_extent = max("
            f"{layout}({i32}(tcgen05_grouped_raw_end - tcgen05_grouped_raw_start)), "
            f"{layout}(0))\n"
        )
        extent = (
            "        tcgen05_grouped_raw_extent = max(tcgen05_grouped_raw_end - "
            f"tcgen05_grouped_raw_start, {layout}(0))\n"
        )
        if proof_windows(proof):
            extent += "        ragged_k_wide_count = tcgen05_grouped_raw_extent\n"
        count = (
            "        tcgen05_grouped_raw_extent = max("
            f"{layout}({i32}(tcgen05_grouped_raw_extent)), {layout}(0))\n"
        )
        narrowed = (
            "        tcgen05_grouped_raw_start = "
            f"{layout}({i32}(tcgen05_grouped_raw_start))\n"
        )
        source = _replace(source, template_extent, extent + count + narrowed)
    source = _replace(
        source,
        f"tcgen05_grouped_problem_sizes[{group}, {i32}(1)] = {i32}(tcgen05_grouped_visible_extent)\n",
        f"tcgen05_grouped_problem_sizes[{group}, {i32}(1)] = {i32}({proof.m})\n",
    )
    source = _replace(
        source,
        f"tcgen05_grouped_problem_sizes[{group}, {i32}(2)] = {i32}({bk})\n",
        f"tcgen05_grouped_problem_sizes[{group}, {i32}(2)] = {i32}(tcgen05_grouped_visible_extent)\n",
    )
    # Both operands are M/N-major in shared memory, as they are in memory.
    major = "cute.nvgpu.OperandMajorMode."
    tail = ", cutlass.Float32, cute.nvgpu.tcgen05.CtaGroup.TWO"
    source = _replace(
        source, f"{major}K, {major}K{tail}", f"{major}MN, {major}MN{tail}"
    )
    layout_b = f"make_smem_layout_b(tiled_mma, ({bn}, {bm}, {bk}), {dtype}, {stages}"
    source = _replace(source, f"{layout_b}, is_k_major=True)", f"{layout_b})")
    # The operand loops of the TMA and MMA warps run over the group's rows.
    source = _replace(
        source,
        f"for tile_offset_2 in cutlass.range({i32}(0), {i32}({bk}), {i32}(_BLOCK_SIZE_2), unroll=1):\n",
        f"for tile_offset_2 in cutlass.range({i32}(0), {k}, {i32}(_BLOCK_SIZE_2), unroll=1):\n",
        2,
    )
    source = _replace(
        source,
        f"and (tile_offset_2 < {i32}({bk}))\n",
        f"and (tile_offset_2 < {k})\n",
        2,
    )
    source = _replace(
        source,
        f"tcgen05_tma_next_consumer_tile = tile_offset_2 + {i32}({bk}) < {i32}({bk})\n",
        f"tcgen05_tma_next_consumer_tile = tile_offset_2 + {i32}({bk}) < {k}\n",
    )
    release = "tcgen05_sched_pipeline.consumer_release(tcgen05_sched_pipeline_consumer_state)\n"
    indent = " " * 12
    mma_head = (
        f"{indent}tcgen05_grouped_problem_m = tcgen05_work_tile_smem[{i32}(5)]\n"
        f"{indent}tcgen05_grouped_problem_n = tcgen05_work_tile_smem[{i32}(6)]\n"
    )
    source = _replace(
        source,
        f"{mma_head}{indent}{release}",
        f"{mma_head}{indent}{k} = tcgen05_work_tile_smem[{i32}(7)]\n{indent}{release}",
    )
    # Every group's D descriptor is its own [m, n] plane of the output.
    source = _replace(
        source,
        f"tcgen05_grouped_d_tensormap_base = out.iterator + {index}(tcgen05_grouped_global_m_start) * {index}(out.layout.stride[0])\n",
        f"tcgen05_grouped_d_tensormap_base = out.iterator + {index}(tcgen05_grouped_metadata_idx * {i32}({proof.m})) * {index}(out.layout.stride[0])\n",
    )
    # The host entry takes the row-major operands themselves.
    source = _replace(
        source, "\n    groups, columns, reduction = weight.shape\n", "\n    pass\n"
    )
    source = rewrite_operands(source, proof, index)
    source = rewrite_epilogue(source, schedule)
    if proof_windows(proof):
        source = _replace(
            source,
            "import cutlass.cute as cute\n",
            "import cutlass.cute as cute\n"
            "import helion._compiler.cute._ragged_k_runtime as _ragged_k\n",
        )
    if window_can_cut_a_row(proof):
        source = rewrite_cut_rows(source, proof, schedule)
    source = rewrite_rowless_tiles(source, proof, schedule)
    plans = rewrite_plans(plans, proof, schedule)
    source, count = _PLANS_LINE.subn(lambda match: match.group(1) + repr(plans), source)
    if count != 1:
        raise exc.BackendUnsupported(
            "cute", "ragged-K grouped GEMM: the template declares no wrapper plans"
        )
    return source, plans


def generate_ragged_k_gemm(
    func: HostFunction, config: Config, emit_repro_caller: bool
) -> ast.Module:
    from ..generate_ast import GenerateAST
    from ..generate_ast import emit_main_def

    env = CompileEnvironment.current()
    proof = analyze_ragged_k_gemm(env, func.device_ir)
    if proof is None:
        raise exc.BackendUnsupported(
            "cute", "ragged-K grouped GEMM: the row contraction proof declined"
        )
    capacity = target_facts.per_cta_smem_capacity_bytes(env.device)
    schedule = ragged_k_schedule(proof, env, config, capacity_bytes=capacity)
    if schedule is None:
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped GEMM requires one of its tiles over whole output "
            "tiles and a pipeline depth that fits shared memory",
        )
    # A flat buffer's base is checked the same way; its rows start at a
    # position the source keeps on 16-byte boundaries.
    if not all(
        tensor_has_specialized_tma_alignment(env, tensor)
        for tensor in (proof.lhs, proof.rhs, proof.output)
    ):
        raise exc.BackendUnsupported(
            "cute", "ragged-K grouped GEMM operands lack TensorMap alignment proof"
        )
    # Keep the ordinary host lowering, scalar bindings and assertions; the
    # device loop is replaced before any device or launcher emission.
    shell = GenerateAST(
        func,
        config,
        codegen_graphs=[_empty_graph(info.graph_id) for info in func.device_ir.graphs],
    )
    launch_marker = ast.Pass()
    roots = 0
    with shell.device_function:
        for statement in func.body:
            if (
                isinstance(statement, ExtendedAST)
                and statement._loop_type is LoopType.GRID
            ):
                shell.add_statement(launch_marker)
                roots += 1
            else:
                shell.add_statement(shell.visit(statement))
    host = func.codegen_function_def(shell.host_statements)
    if roots != 1:
        raise exc.BackendUnsupported(
            "cute", "ragged-K grouped GEMM requires one ordered host launch"
        )
    module, plans = _template_module(proof, schedule, env, config)
    source, plans = rewrite_in_place(
        _tma_store_policy(_module_source(module), config),
        proof,
        schedule,
        plans,
        env.index_type(),
    )
    # The device kernel carries the name the ordinary lowering gives the
    # user's function, so profiles attribute its time to that function.
    kernel_name = f"_helion_{func.name}"
    source = source.replace(f"_helion_{_TEMPLATE_NAME}", kernel_name)
    tables = [symtable.symtable(ast.unparse(host), "<helion ragged-K host>", "exec")]
    used: set[str] = set()
    while tables:
        table = tables.pop()
        used.update(table.get_identifiers())
        tables.extend(table.get_children())
    native_module = "_helion_ragged_k_native"
    while native_module in used:
        native_module += "_"
    kernel = f"{native_module}.{kernel_name}"
    output = f"({proof.output_expression}).view({proof.groups * proof.m}, {proof.n})"
    fields = "".join(
        f"{window.field_expression}, " for _, _, window, _ in proof_windows(proof)
    )
    index = host.body.index(launch_marker)
    host.body[index : index + 1] = ast.parse(
        f"{native_module}.{_TEMPLATE_NAME}({proof.lhs_expression}, "
        f"{proof.rhs_expression}, {proof.offsets_expression}, {output}, "
        f"{fields}_launcher=_launcher)\n"
    ).body
    metadata = {
        "tile": (schedule.bm, schedule.bn, schedule.bk),
        "ab_stages": schedule.stages,
        "groups": proof.groups,
        "rows": proof.rows,
    }
    result = ast.Module(
        body=[
            *func.codegen_imports(),
            statement_from_string("from torch._inductor.codecache import PyCodeCache"),
            statement_from_string(f"{native_module} = PyCodeCache.load({source!r})"),
            statement_from_string(
                f"{kernel}._helion_cute_source_hash = {hashlib.sha256(source.encode()).hexdigest()!r}"
            ),
            host,
            statement_from_string(f"{func.name}._helion_cute_kernels = ({kernel},)"),
            statement_from_string(
                f"{func.name}._helion_cute_ragged_k_gemm = {metadata!r}"
            ),
            *(
                [func.codegen_call_function(), emit_main_def()]
                if emit_repro_caller
                else []
            ),
        ],
        type_ignores=[],
    )
    prepend_missing_imports(result)
    cute_env_state(env).resolved_wrapper_plans = cast("list[dict[str, object]]", plans)
    return result
