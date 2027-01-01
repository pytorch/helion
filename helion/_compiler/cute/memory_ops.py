"""CuTe-backend codegen for ops defined in ``helion.language.memory_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "cute")``
registrations; ``helion/_compiler/cute/_codegen_modules.py`` imports it once
from ``backend_registry.import_backend_codegen`` after the language ops exist.
The index/mask and lane-packet helpers live in ``..emitters.memory_access`` /
``..emitters.lane_packets`` and the tcgen05 store emitter in
``..tcgen05.store_epilogue``.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import itertools
import logging
import math
import operator
import re
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch._prims_common import is_integer_dtype
from torch._subclasses import FakeTensor
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.fx.node import map_arg

from ... import exc
from ..._utils import eval_guard_source
from ...language import _decorators
from ...language import _tracing_ops
from ...language import tile_ops
from ...language import view_ops
from ...language.atomic_ops import ATOMIC_OPS
from ...language.creation_ops import full
from ...language.matmul_ops import dot as hl_dot
from ...language.matmul_ops import dot_scaled as hl_dot_scaled
from ...language.memory_ops import CAPTURED_LOAD_META
from ...language.memory_ops import is_tile_index_load
from ...language.memory_ops import load
from ...language.memory_ops import prefetch
from ...language.memory_ops import store
from ...runtime.cute.arg_signature import tensor_map_describes
from ..ast_extension import clone_ast
from ..ast_extension import expr_from_string
from ..ast_extension import iter_statements
from ..ast_extension import statement_from_string
from ..ast_read_writes import HELION_ACCESS_REGIONS_ATTR
from ..ast_read_writes import HELION_RAW_BARRIER_TENSORS_ATTR
from ..ast_read_writes import ReadWrites
from ..ast_read_writes import binding_names
from ..ast_read_writes import binding_targets
from ..compile_environment import CompileEnvironment
from ..compile_environment import RuntimeInputSpecialization
from ..compile_environment import _is_supported_tensor_input_source
from ..compile_environment import _replay_tensor_input_source
from ..compile_environment import _symint_expr
from ..compile_environment import _to_sympy
from ..fx_side_effects import is_impure_node
from ..indexing_strategy import SubscriptIndexing
from ..indexing_strategy import _get_tile_with_offset_info
from ..indexing_strategy import is_block_size_index
from ..indexing_strategy import unit_tile_scalar_origin
from ..indexing_strategy import value_dim_positions
from ..lane_loop_context import lane_context
from ..runtime_tensor_guards import _prepared_guard_source
from ..utils import compute_slice_size
from ..utils import indexed_dims
from . import target_facts
from ._ast_pass_utils import HELION_STORE_SLICE_LOOP_ATTR
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import is_name_assign
from ._ast_pass_utils import names_read
from ._ast_pass_utils import names_stored_or_deleted
from ._ast_pass_utils import rename_names
from .bounded_gather import integer_bounds
from .cache_policy_loads import CachePolicy
from .cache_policy_loads import element_load_hint
from .cache_policy_loads import hint_wide_packets
from .cache_policy_loads import record_element_packet_policy
from .cache_policy_loads import spelled_hint_excludes_element_hints
from .chunk_lanes import LaneChunk
from .chunk_lanes import contiguous_lanes
from .chunk_lanes import lane_form
from .chunk_lanes import loads_integer
from .chunk_lanes import one_truth
from .chunk_lanes import one_value
from .chunk_lanes import reads_name
from .cute_epilogue import _ZERO_ARG_TARGETS
from .cute_epilogue import analyze_tcgen05_aux_only_store_chain
from .cute_epilogue import analyze_tcgen05_unary_epilogue_chain
from .cute_epilogue import store_tile_index_nodes
from .cute_fx_walk import build_inner_outputs_index
from .cute_fx_walk import reach_matmul_anchors
from .cute_fx_walk import reach_tcgen05_matmul_anchors
from .cute_reshape import _resolve_tile_extent
from .cute_reshape import _subscript_slot_dims
from .cute_reshape import check_memory_mask_rebound
from .cute_reshape import codegen_cute_load_mask_rebound
from .cute_reshape import codegen_cute_store_rebound_value
from .cute_reshape import cute_affine_rows_keep_thread_elements
from .cute_reshape import describe_rebound_block_dims
from .cute_reshape import describe_store_slices
from .cute_reshape import flattened_tile_partner
from .cute_reshape import flattened_tile_strategy
from .cute_reshape import is_cute_thread_moving_reshape_value
from .cute_reshape import run_deferred_rebound_checks
from .cute_reshape import store_rebound_dims
from .cute_reshape import store_slice_context
from .cute_reshape import tcgen05_rebound_store_error
from .dtypes import CUTLASS_INTEGER_TYPE_NAMES
from .dtypes import cute_cast_text
from .dtypes import cute_unsigned_read
from .emitters.lane_packets import _CUTE_BYTE_PACKET_WIDTHS
from .emitters.lane_packets import _CUTE_TILE_BYTE_PACKET_WIDTHS
from .emitters.lane_packets import _CUTE_VECTOR_DTYPES
from .emitters.lane_packets import _CUTE_VECTOR_UNROLL_DTYPES
from .emitters.lane_packets import _FLAT_GATHER_SINK_MAX_BYTES
from .emitters.lane_packets import PREDICATED_LANE_DTYPES
from .emitters.lane_packets import CuteTileVecStoreSite
from .emitters.lane_packets import FlatRowPacket
from .emitters.lane_packets import LanePacketEmitter
from .emitters.lane_packets import PacketGuard
from .emitters.lane_packets import _cute_is_unroll_dtype
from .emitters.lane_packets import _cute_register_reduction_unroll_vec_store
from .emitters.lane_packets import _cute_register_tile_component_store
from .emitters.lane_packets import _cute_register_tile_unroll_vec_hoist
from .emitters.lane_packets import _cute_register_tile_unroll_vec_store
from .emitters.lane_packets import _cute_unroll_vec_extract
from .emitters.lane_packets import cute_is_byte_word_packet
from .emitters.memory_access import AccessSite
from .emitters.memory_access import CuteDimResolution
from .emitters.memory_access import CuteSubscriptResolution
from .emitters.memory_access import _cute_access_regions
from .emitters.memory_access import _cute_active_index_var
from .emitters.memory_access import _cute_active_mask_var
from .emitters.memory_access import _cute_combined_mask
from .emitters.memory_access import _cute_index_exprs
from .emitters.memory_access import _cute_index_tuple
from .emitters.memory_access import _cute_make_rolled_replica
from .emitters.memory_access import _cute_resolve_subscript
from .emitters.memory_access import _cute_scalar_load_expr
from .emitters.memory_access import _cute_scalar_pointer_expr
from .emitters.memory_access import _cute_scalar_storage_dtype
from .emitters.memory_access import _cute_slice_index_expr
from .emitters.memory_access import _cute_tag_access_regions
from .emitters.memory_access import _cute_tensor_dim_size_expr
from .emitters.memory_access import _cute_unique_graph_block_id
from .emitters.memory_access import _matching_block_ids
from .emitters.memory_access import _maybe_codegen_cute_packed_affine_lhs_load
from .emitters.memory_access import cute_mask_beside_dims
from .emitters.memory_access import protect_numeric_coordinates
from .emitters.memory_access import resolve_tensor_index_args
from .gathered_bounds import mask_bounded_gather_positions
from .gathered_bounds import proven_gather_positions
from .indexing import CUTE_GATHER_INDEX_BARRIER
from .indexing import CUTE_SCALAR_LOAD_SITE_META
from .indexing import CuteScalarLoadSite
from .indexing import is_cute_direct_iota_index
from .indexing import is_cute_unit_stride_iota_index
from .indexing import match_cute_flat_row_tile_index
from .indexing import match_cute_lane_remainder
from .indexing import match_cute_shifted_tile_index
from .indexing import unwrap_cute_broadcast_index
from .iota_utils import cute_free_arange_lanes
from .lane_memory_order import unversioned_aot_holds_the_code
from .scalar_integer import _integer_expression
from .scalar_integer import integer_address_parameter_kinds
from .split_exchange import tile_thread_limits
from .state import UnevenTile
from .state import cute_codegen_state
from .state import cute_env_state
from .store_only_loads import load_fill_is_dead
from .store_only_loads import reduction_lane_fill_is_dead
from .store_only_loads import rolled_reduction_copies
from .table_column_masks import capture_load as capture_table_mask_load
from .table_column_masks import column_axis as table_mask_column_axis
from .table_column_masks import member_columns
from .table_column_masks import serial_table_destination
from .tcgen05.row_placement_store import codegen_row_placement_store
from .tcgen05.store_epilogue import _codegen_cute_store_tcgen05_tile
from .tcgen05.worklist_program_store import codegen_worklist_program_store
from .thread_budget import row_of_ranks_guard
from .thread_budget import row_thread_guard
from .tile_ops import cute_masked_block_end
from .tile_ops import cute_tile_begin_expr
from .topk_store_mask import cute_topk_store_mask_lane
from .topk_store_mask import index_of_the_column
from .topk_store_mask import top_1s_fill_their_columns

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Hashable
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    from torch._dynamo.source import AttrSource
    from torch._dynamo.source import GetItemSource
    from torch._guards import Source

    from ...autotuner.config_spec import ConfigSpec
    from ...runtime.config import Config
    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from ..inductor_lowering import CodegenState
    from ..lane_loop_context import LaneLoopContext
    from ..reduction_strategy import LoopedReductionStrategy
    from ..reduction_strategy import PersistentReductionStrategy
    from ..reduction_strategy import ReductionStrategy
    from ..tile_strategy import BlockSizeTileStrategy
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopOrGridState
    from ..tile_strategy import DeviceLoopState
    from ..tile_strategy import LoopDimInfo
    from ..tile_strategy import PerThreadFlattenedTileStrategy
    from ..tile_strategy import PerThreadNDTileStrategy
    from ..tile_strategy import TileStrategy
    from .cute_epilogue import Tcgen05UnaryEpilogueChain
    from .device_state import CuteVloopWrapperFact
    from .emitters.memory_access import _CuteAccessRegions
    from .tcgen05.row_reduction import Tcgen05RowReductionSink

    CuteLaneTileStrategy = PerThreadNDTileStrategy | PerThreadFlattenedTileStrategy

log = logging.getLogger(__name__)


_CUTE_ALIGNMENT_MAX_BYTES = 32
# Byte-sized storage dtypes whose scalar loads at consecutive literal offsets
# merge into one vector load (``literal_offset_loads``): the merge needs the
# same cache-key-backed base alignment the packet lowerings read.
_CUTE_BYTE_PACKED_DTYPES = frozenset({torch.uint8, torch.int8, torch.float4_e2m1fn_x2})


# The widest packet one load or store instruction moves.
_CUTE_ROW_PACKET_BYTES = 16


def _has_off_grid_rows(tensor: torch.Tensor) -> bool:
    """Whether rows of ``tensor`` along its last dim can start off a packet
    boundary: one of its other static strides is no multiple of a 16-byte
    packet of its elements (a static size-1 dim exempt)."""
    packet = _CUTE_ROW_PACKET_BYTES // tensor.dtype.itemsize
    if packet < 2:
        return False
    for dim in range(tensor.ndim - 1):
        size, stride = tensor.shape[dim], tensor.stride(dim)
        if isinstance(size, int) and size == 1:
            continue
        if isinstance(stride, int) and stride % packet:
            return True
    return False


def rolled_reduction_row_blocks(
    env: CompileEnvironment, device_ir: DeviceIR, config_spec: ConfigSpec
) -> tuple[frozenset[int], frozenset[int]]:
    """The reduction blocks that ``reduction_loops`` may roll along the last
    dim of a tensor of several dims that a load reads, and those of them
    whose tensor's rows can start off a 16-byte packet boundary
    (``_has_off_grid_rows``).  The first is the kernel's structure, the
    same at every shape: where ``cute_realign_reduction_rows`` is offered.
    The second is the binding's layout: where the knob can change the
    code.  Not the block of an argmin/argmax: the loop's first chunk starts
    ahead of the row, and a masked lane there has an index below every
    element's, which wins a tie on the identity (a row that is all ``-inf``)
    where the loop as written, whose masked lanes lie past the row, returns
    the first element.  Called while the kernel's environment and host
    function are current (``_reduction_row_blocks``)."""
    indexed = frozenset(config_spec.cute_indexed_reduction_block_ids)
    return (
        _reduction_row_blocks(
            env, device_ir, config_spec, lambda t: t.ndim > 1, rolled_only=True
        )
        - indexed,
        _reduction_row_blocks(
            env, device_ir, config_spec, _has_off_grid_rows, rolled_only=True
        )
        - indexed,
    )


def bool_reduction_row_blocks(
    env: CompileEnvironment, device_ir: DeviceIR, config_spec: ConfigSpec
) -> frozenset[int]:
    """The reduction blocks along which a load reads a bool tensor in its
    last dim, which a lane's packet walks (``lane_on_stride1``): where
    ``cute_bool_byte_packets`` can apply.  They are the blocks that
    ``reduction_loops`` may roll (a pinned slot's dim stays persistent), and
    the persistent rows without a slot there that take a vector width (a row
    whose lanes carry values through a device loop, which runs as one vector
    per thread).  Structure only: a dim is matched by its block's size
    symbol, and a slot-less row also by its static extent, which is what a
    load of a power-of-two row is traced with.  Called while the kernel's
    environment and host function are current, as the subscript mapping it
    asks needs them (``_reduction_row_blocks``)."""
    return _reduction_row_blocks(
        env, device_ir, config_spec, lambda tensor: tensor.dtype is torch.bool
    )


def _reduction_row_blocks(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    config_spec: ConfigSpec,
    admits: Callable[[torch.Tensor], bool],
    *,
    rolled_only: bool = False,
) -> frozenset[int]:
    """The reduction blocks along which a load reads the last dim of a
    tensor that ``admits`` takes: the blocks that ``reduction_loops`` may
    roll and, unless ``rolled_only``, the persistent rows without a slot
    there that take a vector width (``bool_reduction_row_blocks``)."""
    rows = {
        env.block_sizes[spec.block_id].symbol(): spec.block_id
        for spec in config_spec.reduction_loops
        if not spec.pinned
    }
    slots = set(config_spec.reduction_loops.valid_block_ids())
    extents: dict[int, int] = {}
    for block_id in config_spec.cute_vector_widths.valid_block_ids():
        if rolled_only:
            break
        if block_id in config_spec.reduction_block_ids and block_id not in slots:
            rows[env.block_sizes[block_id].symbol()] = block_id
            numel = env.block_sizes[block_id].numel
            if isinstance(numel, (int, sympy.Integer)):
                extents[int(numel)] = block_id
    blocks: set[int] = set()
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.op != "call_function" or node.target is not load:
                continue
            source = node.args[0]
            value = node.meta.get("val")
            index = node.args[1]
            if not (
                isinstance(source, torch.fx.Node)
                and isinstance(tensor := source.meta.get("val"), torch.Tensor)
                and admits(tensor)
                and isinstance(value, torch.Tensor)
                and value.ndim
                and isinstance(index, (list, tuple))
                and any(k is not None for k in index)
            ):
                continue
            # The value's dim along the tensor's last dim: the last one that
            # the entry on that dim makes (``value_dim_positions``).  A
            # scalar index there makes none (an integer, a scalar such as
            # ``tile.begin`` or a kernel argument, a 0-d index tensor), and
            # the new axes behind the subscript (``mask[tile, :, None]``)
            # are the value's last dims.  A subscript that stops short of
            # the last dim leaves it whole, the value's last.  The dims are
            # those of the value as it is typed: the mapping is asked with
            # the subscript's values.
            positions = value_dim_positions(
                [k.meta["val"] if isinstance(k, torch.fx.Node) else k for k in index]
            )
            if len(positions) < value.ndim:
                size = value.shape[-1]
            else:
                last = max(
                    position for position, k in enumerate(index) if k is not None
                )
                along = [
                    dim for dim, position in enumerate(positions) if position == last
                ]
                if not along:
                    continue
                size = value.shape[along[-1]]
            if isinstance(size, torch.SymInt):
                if (expr := _symint_expr(size)) in rows:
                    blocks.add(rows[expr])
            elif size in extents:
                blocks.add(extents[size])
    return frozenset(blocks)


# Packet-store dtypes lowered to one packet flush per lane loop:
# - Tile-unroll stores (``BlockSizeTileStrategy``) flush fp16/bf16/int16/uint16
#   via ``_cute_store_u16_vec``, fp32/int32/uint32 via ``_cute_store_u32_vec``,
#   int64/uint64/float64 via ``_cute_store_u64_vec``, bool/int8/uint8 via
#   ``_cute_store_u8_vec``, and FP8 via ``_cute_store_fp8*_vec``
#   (``LanePacketEmitter.flush_store``).
# - Looped reductions keep their existing fp16/bf16/fp32/FP8 store set;
#   persistent rows also pack bool and, for pointwise kernels, fresh
#   int64 outputs (``persistent_branch_vec``).
_CUTE_FP8_STORE_DTYPES = frozenset({torch.float8_e4m3fn, torch.float8_e5m2})
_CUTE_FP8_STORE_WIDTHS = frozenset({2, 4, 8, 16})
_CUTE_BYTE_STORE_WIDTHS = _CUTE_FP8_STORE_WIDTHS
_CUTE_BYTE_STORE_DTYPES = frozenset(
    {*_CUTE_FP8_STORE_DTYPES, torch.bool, torch.int8, torch.uint8}
)
_CUTE_WIDER_PACKET_STORE_DTYPES = frozenset(
    {
        torch.int16,
        torch.uint16,
        torch.int32,
        torch.uint32,
        torch.int64,
        torch.uint64,
        torch.float64,
    }
)
_CUTE_PERSISTENT_BYTE_STORE_DTYPES = frozenset({*_CUTE_FP8_STORE_DTYPES, torch.bool})
_CUTE_LOOPED_REDUCTION_STORE_DTYPES = frozenset(
    {torch.float16, torch.bfloat16, torch.float32, *_CUTE_FP8_STORE_DTYPES}
)
_CUTE_PERSISTENT_REDUCTION_STORE_DTYPES = frozenset(
    {*_CUTE_LOOPED_REDUCTION_STORE_DTYPES, torch.bool}
)
_CUTE_PACKET_STORE_DTYPES = frozenset(
    {*_CUTE_BYTE_STORE_DTYPES, *_CUTE_WIDER_PACKET_STORE_DTYPES}
)
_CUTE_TILE_PACKET_STORE_DTYPES = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        *_CUTE_PACKET_STORE_DTYPES,
    }
)


def _specialized_int(
    env: CompileEnvironment, value: int | torch.SymInt | sympy.Expr
) -> int | None:
    """Resolve only shape facts already covered by the kernel's cache key."""
    expression = env.specialize_expr(env.shape_env.replace(_to_sympy(value)))
    return int(expression) if not expression.free_symbols else None


_VecAlignment = tuple[int, tuple[int, ...] | None, tuple[tuple[bool, int], ...], bool]


def _persistent_vec_alignment_signature(
    values: Sequence[object],
) -> _VecAlignment | None:
    """Cache-key facts needed by persistent vector alignment/extent checks."""
    if (
        len(values) != 1
        or not isinstance(values[0], torch.Tensor)
        or isinstance(values[0], FakeTensor)
    ):
        return None
    tensor = values[0]
    element_size = tensor.element_size()
    max_vector_elements = max(_CUTE_ALIGNMENT_MAX_BYTES // element_size, 1)
    residue = int(tensor.data_ptr()) % _CUTE_ALIGNMENT_MAX_BYTES
    # The shifted TensorMap starts at ptr - ptr % 16. A storage that
    # starts at ptr itself cannot supply those bytes, even for the same
    # pointer, sizes and strides as a slice with an aligned prefix.
    has_prefix = (
        residue % 16 == 0 or int(tensor.storage_offset()) * element_size >= residue % 16
    )
    return (
        residue,
        tuple(int(size) % max_vector_elements for size in tensor.shape),
        tuple(
            (
                int(stride) == 1,
                (int(stride) * element_size) % _CUTE_ALIGNMENT_MAX_BYTES,
            )
            for stride in tensor.stride()
        ),
        has_prefix,
    )


_PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY = "cute_persistent_vec_alignment_matrix_v4"
# The same inputs' base residues and stride facts without their size residues:
# what a runtime-owner binding registers in place of the key above
# (``key_vec_alignment_by_bases``).  One binding registers one of the two
# (``_vec_alignment_key``).
_VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY = "cute_persistent_vec_alignment_bases_v2"


def _vec_alignment_key(env: CompileEnvironment) -> str:
    """The key of the vector-alignment specialization ``env`` registers:
    the bases-only one of a runtime-owner binding, else the full one."""
    if _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY in env.runtime_input_specializations:
        return _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY
    return _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY


def _persistent_vec_alignment_matrix_signature(
    values: Sequence[object],
) -> Hashable:
    return tuple(_persistent_vec_alignment_signature((value,)) for value in values)


def _base_alignment_matrix_signature(values: Sequence[object]) -> Hashable:
    """``_persistent_vec_alignment_matrix_signature`` without the size
    residues: each input's base residue and stride facts, with ``None`` in
    place of its sizes (the key of a runtime-owner binding,
    ``key_vec_alignment_by_bases``)."""
    return tuple(
        None if signature is None else (signature[0], None, signature[2], signature[3])
        for signature in (
            _persistent_vec_alignment_signature((value,)) for value in values
        )
    )


def _persistent_vec_alignment_prepared_guard(
    source_extractors: Sequence[Callable[[Sequence[object]], Hashable]],
    expected: Hashable,
) -> Callable[[Sequence[object]], bool]:
    """Prepared-call predicate for ``_persistent_vec_alignment_matrix_signature``.

    The prepared argument guard pins each source's type, dtype, shape and
    stride. Check the address residue and, when needed, the storage
    prefix the shifted TensorMap reads.
    """
    namespace: dict[str, object] = {}
    checks: list[str] = []
    for index, (extract, signature) in enumerate(
        zip(
            source_extractors,
            cast("tuple[_VecAlignment | None, ...]", expected),
            strict=True,
        )
    ):
        if signature is None:
            continue
        residue, _, _, has_prefix = signature
        source = _prepared_guard_source(namespace, f"extract_{index}", extract)
        checks.append(f"{source}.data_ptr() % {_CUTE_ALIGNMENT_MAX_BYTES} == {residue}")
        if residue % 16:
            comparison = ">=" if has_prefix else "<"
            checks.append(
                f"{source}.storage_offset() * {source}.element_size() {comparison} {residue % 16}"
            )
    return eval_guard_source(
        f"lambda args: {' and '.join(checks) or 'True'}", namespace
    )


def dtype_has_vec_alignment_specialization(dtype: torch.dtype) -> bool:
    """Whether ``register_persistent_vec_alignment_specializations`` keys on
    runtime pointer alignment for tensors of ``dtype``."""
    return (
        dtype in _CUTE_VECTOR_DTYPES
        or dtype in _CUTE_BYTE_PACKED_DTYPES
        or dtype in _CUTE_PACKET_STORE_DTYPES
        or _cute_is_unroll_dtype(dtype)
    )


def register_persistent_vec_alignment_specializations(
    env: CompileEnvironment,
) -> None:
    """Specialize vector-packet candidates on runtime pointer alignment.

    Dynamic FakeTensors intentionally carry symbolic storage offsets, so the
    branch-local vectorizer and the tile-packet admission read the bound
    residues instead, whether or not the example inputs are still alive.
    Register the address/stride residue of every input whose dtype has a
    packet lowering (explicit vectors, unroll carriers and byte packets) in
    the bound kernel cache key before any config is compiled, so a later
    unaligned view can never reuse code emitted for an aligned tensor.
    """
    sources = tuple(
        source
        for tensor in env.input_sources
        if dtype_has_vec_alignment_specialization(tensor.dtype)
        and (source := env.tensor_input_source(tensor)) is not None
    )
    if not sources:
        return
    env.register_runtime_input_specialization(
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY,
        _vec_alignment_specialization(sources, size_residues=True),
    )


def key_vec_alignment_by_bases(env: CompileEnvironment) -> None:
    """Key a binding whose every config an MMA dataflow owner lowers over a
    runtime extent (``ir_passes.key_runtime_owner_pass``) by its inputs'
    base residues and strides and not their size residues: only the
    ordinary lowering's packets read those
    (``tensor_has_specialized_dim_multiple``), and the binding then serves
    every size of its bucket.  The bases-only key replaces the full one
    under a key of its own (``_VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY``), so
    that bindings of one signature that decide either way share its schema
    (``_vec_alignment_specialization``)."""
    specialization = env.runtime_input_specializations.pop(
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY, None
    )
    if specialization is not None:
        env.register_runtime_input_specialization(
            _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY,
            _vec_alignment_specialization(specialization.sources, size_residues=False),
        )


def _vec_alignment_specialization(
    sources: tuple[Source, ...], *, size_residues: bool
) -> RuntimeInputSpecialization:
    """The vector-alignment key of ``sources``: each input's base residue,
    sizes modulo its widest vector (unless not ``size_residues``) and stride
    facts.

    Bindings of one signature can register either form: a call whose layout
    the MMA dataflow owner declines (a query whose columns are strided) and
    one it lowers can share a bucket.  Each form is optional in the
    signature's schema (``RuntimeInputSpecialization
    .optional_in_schema``): a binding is keyed by both once both are
    published, and its code reads its own form's results only."""
    if size_residues:
        name, classifier = (
            "byte_alignment_matrix_v4",
            _persistent_vec_alignment_matrix_signature,
        )
    else:
        name, classifier = "byte_alignment_bases_v2", _base_alignment_matrix_signature
    return RuntimeInputSpecialization(
        sources=sources,
        classifier_identity=(
            name,
            _CUTE_ALIGNMENT_MAX_BYTES,
            tuple(map(repr, sources)),
        ),
        classifier=classifier,
        reusable_tensor_properties=frozenset(("data_ptr", "storage_span")),
        prepared_guard_factory=_persistent_vec_alignment_prepared_guard,
        optional_in_schema=True,
    )


_CAPTURED_TMA_ALIGNMENT_SPECIALIZATION_KEY = "cute_captured_tma_alignment_v1"


def _captured_tma_operand_signature(
    values: Sequence[object], *, cells_pinned: bool, static_shapes: bool
) -> Hashable:
    """Each captured operand's alignment signature
    (``_persistent_vec_alignment_signature``), followed by what the keys of
    the callables leave open.  Plain functions' cells key like arguments:
    nothing, where every operand's owner is one (``cells_pinned``).  A
    callable record's key does not cover the tensors its ``__closure__``
    returns: with such an owner among them, every operand's dtype and, as
    the base key holds for an argument, the exact shape of a static-shape
    kernel and the rank of any other."""
    signatures: list[Hashable] = []
    for value in values:
        signature = _persistent_vec_alignment_signature((value,))
        if signature is None:
            signatures.append(None)
        elif cells_pinned:
            signatures.append((signature, None))
        else:
            tensor = cast("torch.Tensor", value)
            signatures.append(
                (
                    signature,
                    (
                        tensor.dtype,
                        tuple(tensor.shape) if static_shapes else tensor.ndim,
                    ),
                )
            )
    return tuple(signatures)


def _captured_tma_operand_prepared_guard(
    source_extractors: Sequence[Callable[[Sequence[object]], Hashable]],
    expected: Hashable,
) -> Callable[[Sequence[object]], bool]:
    """Prepared-call predicate for ``_captured_tma_operand_signature`` of
    cells the prepared argument guard pins (dtype, shape and strides): the
    base pointer residue, and whether the storage ahead of it holds the
    packet's prefix, are all that is left open."""
    return _persistent_vec_alignment_prepared_guard(
        source_extractors,
        tuple(
            None if entry is None else cast("tuple[object, ...]", entry)[0]
            for entry in cast("tuple[object, ...]", expected)
        ),
    )


def register_captured_tma_alignment_specialization(
    env: CompileEnvironment, tensors: Iterable[torch.Tensor]
) -> None:
    """Key the binding on the pointer and stride residues of the captured
    ``tensors`` that a TensorMap may address.

    A tensor that a callable argument captures (the residual of
    ``lambda acc, tile: acc + residual[tile[0], tile[1]]``) is read from the
    callable's closure cell on every call
    (``CompileEnvironment.captured_tensor_source``).  The callable's key
    pins its dtype, shape and strides but not its base address, so the
    persistent-vector specialization above, which reads input sources,
    leaves it out and no TensorMap over it is provable.  This keys the same
    signature for the named captures alone, under a key of its own: a
    kernel that stages no captured operand through a TensorMap pays no
    extra dispatch guard.  A capture is keyed only where its cell replays
    to a real tensor of the traced dtype and rank in the binding's
    arguments (a wrapper object without ``__closure__`` does not).

    A prepared call re-reads the pointer residue, and off a 16-byte boundary
    whether the storage ahead of it holds the packet's prefix, where the
    prepared argument guard pins the cell's dtype, shape and strides: the
    cells of a plain function, which that guard walks.  A callable record that exposes
    ``__closure__`` as a property is guarded through its fields, which need
    not determine what the property returns (a numeric field is pinned by
    type, not by value), so its captures re-evaluate the whole signature,
    which for them holds the operand's dtype and shape as well
    (``_captured_tma_operand_signature``).
    """
    if _CAPTURED_TMA_ALIGNMENT_SPECIALIZATION_KEY in env.runtime_input_specializations:
        return
    sources: list[Source] = []
    cells_pinned = True
    for tensor in tensors:
        source = env.captured_tensor_source(tensor)
        if source is None or source in sources:
            continue
        live = env.live_example_input(source)
        if live is None or live.dtype != tensor.dtype or live.ndim != tensor.ndim:
            continue
        sources.append(source)
        # ``owner.__closure__[index].cell_contents``
        closure = cast("GetItemSource", cast("AttrSource", source).base).base
        owner = _replay_tensor_input_source(
            cast("AttrSource", closure).base, env.runtime_arg_values_by_name
        )
        cells_pinned = cells_pinned and type(owner) is types.FunctionType
    if not sources:
        return
    env.register_runtime_input_specialization(
        _CAPTURED_TMA_ALIGNMENT_SPECIALIZATION_KEY,
        RuntimeInputSpecialization(
            sources=tuple(sources),
            classifier_identity=(
                "captured_tma_operand_signature_v1",
                _CUTE_ALIGNMENT_MAX_BYTES,
                cells_pinned,
                env.settings.static_shapes,
                tuple(map(repr, sources)),
            ),
            classifier=functools.partial(
                _captured_tma_operand_signature,
                cells_pinned=cells_pinned,
                static_shapes=env.settings.static_shapes,
            ),
            reusable_tensor_properties=frozenset(("data_ptr", "storage_span")),
            prepared_guard_factory=(
                _captured_tma_operand_prepared_guard if cells_pinned else None
            ),
        ),
    )


def _alignment_source(env: CompileEnvironment, tensor: torch.Tensor) -> Source | None:
    """The source whose bound alignment signature describes ``tensor``: its
    input source, or the closure cell of a captured tensor."""
    source = env.tensor_input_source(tensor)
    if source is None:
        source = env.captured_tensor_source(tensor)
    return source


def _is_keyed_input_size(env: CompileEnvironment, symbol: sympy.Symbol) -> bool:
    """Whether a guard fact on ``symbol`` reads the size of an input's dim.

    The bound kernel evaluates a guard fact on a symbol through the first
    tensor property of an input that the symbol names
    (``BoundKernel._guarded_input_facts``); a symbol that names none has no
    such fact (the extent of a tensor that the wrapper sizes by an argument).
    """
    for source in env.shape_env.var_to_sources.get(symbol, ()):
        if isinstance(
            source, TensorPropertySource
        ) and _is_supported_tensor_input_source(source.base):
            return source.prop == TensorProperty.SIZE
    return False


def key_masked_load_zero_extents(env: CompileEnvironment, device_ir: DeviceIR) -> None:
    """Key the binding on which extents of the tensors that it loads under
    an ``extra_mask`` are zero.

    Such a load can name a tensor without elements, and where their mask
    fails its packets read an element of the tensor
    (``cute_tensor_holds_first_packet``).  The size residues of the packet
    specialization do not tell an extent of zero from a whole multiple of
    the vector.  With dynamic shapes each input size that such a tensor's
    extents are made of therefore becomes a guard fact of the binding
    (``CompileEnvironment.keyed_size_equalities``, the fact that the size is
    zero): a call that differs from the binding's in one of them binds
    apart, as it does for the other guards on input sizes that code
    generation relies on.  A static or specialized extent is in the key
    already, and a kernel without such a load reads no tensor that a valid
    program leaves empty: it keys nothing here.

    The facts are recorded while the kernel is bound, before any call is
    dispatched to the binding, so every call that reaches its code has
    passed them (``_bound_extent_is_zero``).
    """
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.target is not load:
                continue
            extra_mask = (
                node.args[2] if len(node.args) >= 3 else node.kwargs.get("extra_mask")
            )
            tensor = node.args[0]
            if extra_mask is None or not isinstance(tensor, torch.fx.Node):
                continue
            value = tensor.meta.get("val")
            if not isinstance(value, torch.Tensor):
                continue
            for size in value.size():
                extent = env.specialize_expr(env.shape_env.replace(_to_sympy(size)))
                for symbol in extent.free_symbols:
                    if _is_keyed_input_size(env, cast("sympy.Symbol", symbol)):
                        env.keyed_size_equalities.add(
                            (cast("sympy.Symbol", symbol), sympy.Integer(0))
                        )


def runtime_tensor_has_specialized_alignment(
    env: CompileEnvironment,
    tensor: torch.Tensor,
    required_alignment: int,
) -> bool:
    """``tensor_has_specialized_base_alignment``, refusing a live example
    input whose own signature (base residue, size residues and strides)
    differs from the bound one, every input of a binding from an outer
    trace's FakeTensors, alive or not, and every input of a binding whose key
    holds no size residues.

    The bound signature decides, so the proof does not depend on which of the
    bound kernel's weakly held example inputs a direct ``to_code`` still finds
    alive.  The refusal is for callers that go on to read live sizes and
    strides (the direct affine lowering, the rank-1 recurrences): an example
    input whose metadata changed in place after binding is not a call the
    bound kernel serves.  Each input the signature covers is compared, at the
    signature's residues, where it is still alive.
    """
    if not tensor_has_specialized_base_alignment(env, tensor, required_alignment):
        return False
    if env._binds_outer_trace_inputs:
        # An outer trace's inputs (Dynamo, make_fx): those callers would read
        # that trace's chosen sizes and strides as this tensor's.
        return False
    specialization = env.runtime_input_specializations.get(_vec_alignment_key(env))
    assert specialization is not None  # the base alignment above read it
    for source in specialization.sources:
        bound = _bound_vec_alignment_signature(env, source)
        if bound is not None and bound[1] is None:
            # A runtime-owner binding keys no size residues
            # (``key_vec_alignment_by_bases``): it serves calls of other
            # sizes than its example inputs', whose live sizes prove nothing.
            return False
        live = env.live_example_input(source)
        if live is not None and _persistent_vec_alignment_signature((live,)) != bound:
            return False
    return True


def tensor_has_specialized_tma_alignment(
    env: CompileEnvironment,
    tensor: torch.Tensor,
) -> bool:
    """Prove TensorMap alignment through the host wrapper."""
    return env.tensor_placement_is_known(tensor) and input_had_tma_alignment(
        env, tensor
    )


def input_had_tma_alignment(env: CompileEnvironment, tensor: torch.Tensor) -> bool:
    """Read TensorMap alignment on entry, for plans that recheck at launch.

    Use the immutable binding facts: code generation may run after the weakly
    held example inputs have expired. The dispatch cache checks these same
    facts before reusing this specialization with later tensors, so a
    symbolic stride's residue holds only while its dispatch guards are
    enforced (``CompileEnvironment.dispatch_guards_enforced``; Inductor's
    render of a dynamic-shape graph took it from a placeholder's stride of
    1), and a static traced stride only where it is the graph's own
    (``CompileEnvironment.traced_strides_hold``). Physical alignment is
    unchanged by logical axis permutations or group indexing.
    """
    if not env.traced_strides_hold(tensor) or (
        not env.dispatch_guards_enforced
        and not all(isinstance(stride, int) for stride in tensor.stride())
    ):
        return False
    signature = _bound_vec_alignment_signature(env, _alignment_source(env, tensor))
    if signature is None:
        return False
    base_residue, _size_residues, stride_facts, _has_prefix = signature
    # The shared signature retains wider packet-alignment residues, while
    # TensorMap bases and non-contiguous strides require 16-byte alignment.
    return env.input_residues_hold_modulo(16) and tensor_map_describes(
        base_residue, stride_facts
    )


def _bound_vec_alignment_signature(
    env: CompileEnvironment, source: Source | None
) -> _VecAlignment | None:
    """The bound alignment signature of an input source, if it was specialized.

    ``_persistent_vec_alignment_signature`` records ``(data_ptr % 32,
    size % max_vector_elements per dim, (stride == 1, stride_bytes % 32) per
    dim, aligned prefix in storage)``, with ``None`` for sizes in a binding that does not
    key them (``key_vec_alignment_by_bases``); the readers below each
    derive one cache-key-backed fact from it without retaining the example
    inputs.
    """
    if source is None:
        return None
    for key in (
        _vec_alignment_key(env),
        # (captured TensorMap operands: their sources are closure cells, which
        # the key above never names)
        _CAPTURED_TMA_ALIGNMENT_SPECIALIZATION_KEY,
    ):
        specialization = env.runtime_input_specializations.get(key)
        facts = env.bound_runtime_input_specialization_results.get(key)
        if (
            specialization is None
            or facts is None
            or source not in specialization.sources
        ):
            continue
        entry = cast("tuple[object, ...]", facts)[specialization.sources.index(source)]
        if entry is not None and key == _CAPTURED_TMA_ALIGNMENT_SPECIALIZATION_KEY:
            # (``_captured_tma_operand_signature``: the alignment signature
            # comes first)
            entry = cast("tuple[object, ...]", entry)[0]
        return cast("_VecAlignment | None", entry)
    return None


def tensor_has_specialized_base_alignment(
    env: CompileEnvironment, tensor: torch.Tensor, alignment: int
) -> bool:
    """Read a cache-key-backed pointer residue without retaining example inputs.

    Every packet a caller admits on this also reads the tensor's traced
    strides, so a tensor whose traced strides are a dynamic graph's
    placeholders (``CompileEnvironment.traced_strides_hold``) proves nothing.
    """
    return env.tensor_placement_is_known(tensor) and input_base_was_aligned(
        env, tensor, alignment
    )


def input_base_was_aligned(
    env: CompileEnvironment, tensor: torch.Tensor, alignment: int
) -> bool:
    """The argument's alignment on entry to the wrapper. Only a hint for
    transfers that check the launched pointer independently."""
    if (
        alignment <= 0
        or _CUTE_ALIGNMENT_MAX_BYTES % alignment
        or not env.input_residues_hold_modulo(alignment)
        or not env.traced_strides_hold(tensor)
    ):
        return False
    signature = _bound_vec_alignment_signature(env, env.tensor_input_source(tensor))
    return signature is not None and signature[0] % alignment == 0


def tensor_proven_base_alignment(
    env: CompileEnvironment,
    tensor: torch.Tensor,
    candidates: tuple[int, ...] = (16, 8, 4),
    *,
    input_aligned: Callable[
        [CompileEnvironment, torch.Tensor, int], bool
    ] = tensor_has_specialized_base_alignment,
) -> int | None:
    """The widest of ``candidates`` (bytes, widest first) that ``tensor``'s
    data pointer is proven aligned to, or None: the residue of its offset
    into a proven fresh allocation (16-byte aligned), or of
    its offset from an input viewing the same storage whose base alignment
    the cache key backs (``tensor_has_specialized_base_alignment``).

    ``input_aligned`` reads an input's base instead, for a caller ahead of
    the binding, which has not recorded the residues yet
    (``flat_gather_lane.base_aligned_for_seed``, as the seeds read it)."""
    if not env.tensor_placement_is_known(tensor) or not env.traced_strides_hold(tensor):
        return None
    if tensor in env.input_sources:
        return next(
            (width for width in candidates if input_aligned(env, tensor, width)), None
        )
    source = None
    if not env.tensor_storage_is_compiler_allocated(tensor):
        storage = tensor.untyped_storage()
        inputs = [src for src in env.input_sources if src.untyped_storage() == storage]
        # Different input objects can share fake storage without a keyed
        # distance between them. A view needs one unambiguous owner.
        if len(inputs) != 1:
            return None
        source = inputs[0]
    offset = tensor.storage_offset() * tensor.element_size()
    if source is not None:
        offset = offset - source.storage_offset() * source.element_size()
    for alignment in candidates:
        if (
            source is None or input_aligned(env, source, alignment)
        ) and statically_known_true(offset % alignment == 0):
            return alignment
    return None


def tensor_has_specialized_dim_multiple(
    env: CompileEnvironment, tensor: torch.Tensor, dim: int, multiple: int
) -> bool:
    """Read a cache-key-backed proof that ``tensor.shape[dim] % multiple == 0``.

    The signature records every input size modulo the widest vector of the
    tensor's dtype (16 bf16/fp16 lanes, 8 fp32 lanes), so any vector width up
    to that maximum is decidable.  The bound kernel is keyed on that residue:
    a later call whose size has a different residue binds separately and
    never reuses this code.  That holds only while the binding's dispatch
    guards are enforced (``CompileEnvironment.dispatch_guards_enforced``):
    Inductor's render of a dynamic-shape graph took the residue from a
    placeholder input and runs at every size the graph accepts.  A
    runtime-owner binding keys no size residues
    (``key_vec_alignment_by_bases``) and proves none.
    """
    if (
        not env.dispatch_guards_enforced
        or multiple <= 0
        or dim < 0
        or dim >= tensor.ndim
    ):
        return False
    max_vector_elements = max(_CUTE_ALIGNMENT_MAX_BYTES // tensor.dtype.itemsize, 1)
    if max_vector_elements % multiple:
        return False
    signature = _bound_vec_alignment_signature(env, env.tensor_input_source(tensor))
    return (
        signature is not None
        and signature[1] is not None
        and dim < len(signature[1])
        and signature[1][dim] % multiple == 0
    )


def _bound_extent_is_zero(env: CompileEnvironment, extent: sympy.Symbol) -> bool | None:
    """Whether the input extent ``extent`` is zero in every call the binding
    serves (True), at least 1 in every one (False), or the cache key does not
    say (None).

    A kernel keys the extents of zero of the tensors that it loads under an
    ``extra_mask`` (``key_masked_load_zero_extents``): a call that differs
    from the binding's in one of them binds apart, so whether such an extent
    is zero is the same in every call of this binding and the trace's own
    value says which (``CompileEnvironment.keyed_hint``: while the binding's
    dispatch guards are enforced, and not for inputs bound from an outer
    trace).  The fact reads the input and the dim that the symbol is the
    size of, whatever the wrapper has done to the traced tensor's metadata
    since.  Code that is launched without the binding's guard facts is the
    caller's to answer for (``cute_tensor_is_empty``).
    """
    if (extent, sympy.Integer(0)) not in env.keyed_size_equalities:
        return None
    size = env.keyed_hint(extent)
    return None if size is None else size == 0


def _extent_is_zero(env: CompileEnvironment, extent: sympy.Basic) -> bool | None:
    """Whether the extent ``extent`` is zero in every call the binding
    serves (True), at least 1 in every one (False), or neither is known
    (None): an integer, an input extent the cache key fixes as one or the
    other (``_bound_extent_is_zero``), or a product, power or sum of those
    (the extent of a view that reshapes its input, of a concatenation)."""
    if isinstance(extent, sympy.Integer):
        return None if extent < 0 else bool(extent == 0)
    if isinstance(extent, sympy.Symbol):
        return _bound_extent_is_zero(env, extent)
    if isinstance(extent, sympy.Pow):
        if isinstance(extent.exp, sympy.Integer) and extent.exp > 0:
            return _extent_is_zero(env, extent.base)
        return None
    if isinstance(extent, sympy.Mul):
        factors = [_extent_is_zero(env, factor) for factor in extent.args]
        if any(factor is True for factor in factors):
            return True
        return None if any(factor is None for factor in factors) else False
    if isinstance(extent, sympy.Add):
        # No term is negative where each one is known, so the sum is zero
        # when every term is and at least 1 when one of them is.
        terms = [_extent_is_zero(env, term) for term in extent.args]
        return None if any(term is None for term in terms) else all(terms)
    return None


def cute_tensor_is_empty(env: CompileEnvironment, tensor: torch.Tensor) -> bool | None:
    """Whether ``tensor`` has no element in the calls this binding serves:
    True when an extent of it is zero in every one, False when every extent
    is at least 1 in every one, None when the cache key does not say.

    The key says for static and specialized extents, for the input sizes
    whose being zero the binding keys (``_bound_extent_is_zero``), and for
    products and sums of those.  It
    does not for any other size the binding leaves symbolic (a slice of a
    dynamic extent can be empty where its input is not, and so can a tensor
    that the wrapper sizes by an argument).  A literal extent counts as
    static here whatever it comes from, a value that a guard of the trace
    only bounds included (a size of a dynamic-shape binding, a number
    argument), which the key does not hold (KNOWN_GAPS.md,
    dispatch-does-not-key-guarded-values).

    Code that is called without the binding's dispatch guards (Inductor's
    render of a graph with symbolic sizes or strides) or without its guard
    facts (a dynamic-shape binding that an AOT cache holds to its export's
    code) serves calls that the key does not describe, and nothing is known
    there.  A dynamic size is any size.  A literal one is no better: it can
    come from a size that the trace fixed (an ``hl.specialize``d size, one
    that a guard of the trace equates with a constant or bounds by one),
    since every size computed from such a size (a concatenation's, a
    view's) is a literal that no symbol stands behind, and such a call can
    bring the fixed size at another value.  That holds for a kernel input
    whose dims the graph keeps static as well: the wrapper can resize it in
    place to a size of that kind, and a resize to the size that the input
    has in the trace leaves no mark.
    """
    if not (env.dispatch_guards_enforced and env.guard_facts_enforced):
        return None
    extents = [
        _extent_is_zero(
            env, env.specialize_expr(env.shape_env.replace(_to_sympy(size)))
        )
        for size in tensor.size()
    ]
    if any(extent is True for extent in extents):
        return True
    return None if any(extent is None for extent in extents) else False


def cute_tensor_holds_first_packet(
    env: CompileEnvironment, tensor: torch.Tensor, lane_dim: int, vec_width: int
) -> bool:
    """Whether ``tensor`` holds ``vec_width`` elements along ``lane_dim``
    from its first element on, in every call this binding serves.

    That is what a packet reads where a mask of its load sends it to its
    anchor (``PacketGuard``, the tensor's first element under a row mask).
    A valid program can mask every element of a tensor with an
    ``extra_mask``, so nothing but the binding says that the tensor has that
    many: it holds elements (``cute_tensor_is_empty``, which also says
    where no extent is known at all), and its extent along the lane is a
    static or specialized one of ``vec_width`` or more, or a whole multiple
    of ``vec_width`` by the size residues the cache key fixes.
    """
    if cute_tensor_is_empty(env, tensor) is not False:
        return False
    extent = _specialized_int(env, tensor.size(lane_dim))
    if extent is not None:
        return extent >= vec_width
    return tensor_has_specialized_dim_multiple(env, tensor, lane_dim, vec_width)


def tensor_has_specialized_stride_multiple(
    env: CompileEnvironment, tensor: torch.Tensor, dim: int, multiple: int
) -> bool:
    """Read a cache-key-backed proof that ``tensor.stride(dim) % multiple == 0``.

    The signature records each stride in bytes modulo the widest vector
    transaction, so any vector width of the tensor's dtype is decidable,
    while the binding's dispatch guards are enforced (as for
    ``tensor_has_specialized_dim_multiple``).
    """
    if (
        not env.dispatch_guards_enforced
        or multiple <= 0
        or dim < 0
        or dim >= tensor.ndim
    ):
        return False
    vector_bytes = multiple * tensor.dtype.itemsize
    if _CUTE_ALIGNMENT_MAX_BYTES % vector_bytes:
        return False
    signature = _bound_vec_alignment_signature(env, env.tensor_input_source(tensor))
    return (
        signature is not None
        and dim < len(signature[2])
        and signature[2][dim][1] % vector_bytes == 0
    )


def cute_tensor_base_mod16(
    env: CompileEnvironment,
    tensor: torch.Tensor,
) -> int | None:
    """Cache-key-backed ``data_ptr % 16`` residue of ``tensor``, or ``None``
    when the aligned prefix might be outside storage or the base is unknown.

    Reads only ``_bound_vec_alignment_signature`` and compiler-allocation facts,
    so the result is invariant after the example inputs are garbage-collected.
    """
    if not env.tensor_placement_is_known(tensor) or not env.traced_strides_hold(tensor):
        return None
    owner = env.tensor_alignment_owner(tensor)
    if owner is not None:
        if (
            env._binds_outer_trace_inputs
            or env._binds_inductor_lowering
            or env.inputs_are_graph_buffers
            or not env.input_residues_hold_modulo(16)
        ):
            return None
        source, offset_bytes = owner
        signature = _bound_vec_alignment_signature(env, source)
        if signature is None or not signature[3]:
            return None
        return (signature[0] + offset_bytes) % 16
    if env.tensor_storage_is_compiler_allocated(tensor):
        offset = tensor.storage_offset()
        if isinstance(offset, int):
            return (offset * tensor.dtype.itemsize) % 16
    return None


def cute_tensor_base_is_aligned(
    env: CompileEnvironment,
    tensor: torch.Tensor,
    alignment: int,
    *,
    symbolic_sizes: bool = False,
) -> bool:
    """Whether ``tensor``'s base pointer is a multiple of ``alignment`` bytes.

    The base is proven by provenance, as for tensor descriptors: an input, or
    a statically exact view that exactly one input owns, reads that input's
    bound pointer residue plus the view's static byte offset, and a fresh
    wrapper allocation is aligned to the allocator granularity less its
    static storage offset.  Anything else (a view of a storage two inputs
    share, whose residue also needs their storage bases, which only tensor
    descriptors key) is refused rather than trusted.  So is a tensor whose
    traced strides are a dynamic graph's placeholders
    (``CompileEnvironment.traced_strides_hold``): every packet admitted on
    this proof also reads them (the unit lane stride, the other strides'
    residues).  ``symbolic_sizes`` also admits a view with symbolic sizes
    (``CompileEnvironment.tensor_alignment_owner``).
    """
    return env.tensor_placement_is_known(tensor) and traced_base_is_aligned(
        env, tensor, alignment, symbolic_sizes=symbolic_sizes
    )


def traced_base_is_aligned(
    env: CompileEnvironment,
    tensor: torch.Tensor,
    alignment: int,
    *,
    symbolic_sizes: bool = False,
) -> bool:
    """Choose a packet width when the launcher independently checks the base."""
    if (
        alignment <= 0
        or _CUTE_ALIGNMENT_MAX_BYTES % alignment
        or not env.traced_strides_hold(tensor)
    ):
        return False
    owner = env.traced_tensor_alignment_owner(tensor, symbolic_sizes=symbolic_sizes)
    if owner is not None:
        if not env.input_residues_hold_modulo(alignment):
            return False
        source, offset_bytes = owner
        signature = _bound_vec_alignment_signature(env, source)
        return signature is not None and (signature[0] + offset_bytes) % alignment == 0
    if env.tensor_storage_is_compiler_allocated(tensor):
        offset = tensor.storage_offset()
        return (
            isinstance(offset, int)
            and (offset * tensor.dtype.itemsize) % alignment == 0
        )
    return False


def cute_reduction_vector_layout_aligned(
    env: CompileEnvironment, tensor: torch.Tensor, lane_dim: int, vec_width: int
) -> bool:
    """Whether every V-wide chunk along ``lane_dim`` is naturally aligned.

    A chunk base is a multiple of V along the lane dim, so the packet is
    aligned exactly when the tensor's base is (``cute_tensor_base_is_aligned``)
    and every other stride is a multiple of V elements: a 4100-wide bf16 row
    is only 8-byte aligned, and an LDG.128 at the start of its second row
    faults.  Static strides are checked directly; a symbolic stride is proven
    either as a multiple of V through the size residues (the contiguous
    ``stride == extent`` case) or through the bound stride residue of an
    input tensor.  A static size-1 dim is exempt: it never contributes to an
    address, and PyTorch gives it an arbitrary stride (``x.view(s, 1)`` and
    ``torch.empty([n, 1])`` both have strides ``(1, 1)``).
    """
    if vec_width <= 1:
        return True
    return cute_tensor_base_is_aligned(
        env, tensor, vec_width * tensor.dtype.itemsize
    ) and cute_vector_strides_aligned(env, tensor, lane_dim, vec_width)


def cute_vector_strides_aligned(
    env: CompileEnvironment,
    tensor: torch.Tensor,
    lane_dim: int,
    vec_width: int,
    *,
    dims: Sequence[int] | None = None,
) -> bool:
    """The stride half of ``cute_reduction_vector_layout_aligned``: whether
    every stride of ``tensor`` but ``lane_dim``'s (of ``dims`` alone, when
    given) is a multiple of ``vec_width`` elements, static or proven, a
    static size-1 dim exempt."""
    for dim in range(tensor.ndim) if dims is None else dims:
        if dim == lane_dim:
            continue
        size = tensor.shape[dim]
        if isinstance(size, int) and size == 1:
            continue
        stride = tensor.stride(dim)
        if isinstance(stride, int):
            if stride % vec_width:
                return False
            continue
        if cute_known_multiple(env, stride, vec_width):
            continue
        if not tensor_has_specialized_stride_multiple(env, tensor, dim, vec_width):
            return False
    return True


def cute_known_multiple(env: CompileEnvironment, extent: object, multiple: int) -> bool:
    """``extent % multiple == 0`` for a static or cache-key-specialized extent.

    Static extents use the shape environment.  A symbolic extent is matched
    against the symbolic sizes of the kernel's input tensors and proven from
    their bound residues (``tensor_has_specialized_dim_multiple``); the
    dispatch cache key already separates inputs whose residues differ, while
    its guards are enforced.
    """
    if multiple <= 0:
        return False
    if multiple == 1:
        return True
    if isinstance(extent, torch.SymInt):
        extent = extent._sympy_()
    if isinstance(extent, (int, sympy.Integer)):
        return int(extent) % multiple == 0
    if not isinstance(extent, sympy.Expr):
        return False
    target = env.shape_env.replace(extent)
    for tensor in env.input_sources:
        for dim, size in enumerate(tensor.shape):
            if not isinstance(size, torch.SymInt):
                continue
            if env.shape_env.replace(size._sympy_()) != target:
                continue
            if tensor_has_specialized_dim_multiple(env, tensor, dim, multiple):
                return True
    return False


def stores_into_input_storage(
    graphs: Sequence[GraphInfo], env: CompileEnvironment
) -> bool:
    """Whether a device store or atomic may target a kernel input's storage.

    Only stores with entirely proved fresh origins can skip storage-overlap
    dispatch guards. A host join can include an input despite its synthetic
    storage. Unknown or invalidated origins also require registration, but
    registering a guard cannot repair invalidated provenance.
    """
    for graph_info in graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or (
                node.target is not store and node.target not in ATOMIC_OPS
            ):
                continue
            target = node.args[0]
            if not isinstance(target, torch.fx.Node):
                continue
            value = target.meta.get("val")
            if isinstance(value, torch.Tensor):
                origins = env.tensor_storage_provenance(value)
                if not origins or any(not fresh for _storage, fresh in origins):
                    return True
    return False


def _maybe_codegen_cute_packed_rhs_load(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    extra_mask: ast.AST | None,
) -> ast.AST | None:
    from .indexing import match_cute_duplicate_stack_reshape_rhs

    fx_node = state.fx_node
    if fx_node is None or len(subscript) not in (2, 3) or len(fx_node.users) != 1:
        return None
    # The packed load takes the subscript's entries for the tensor's dims by
    # their number: the last one for the column, the one ahead of it for the
    # packed row, a third for a leading dim.  A new axis is an entry and no
    # dim (``b[tile_k, None, tile_n]`` got three coordinates on two dims,
    # ``b[None, tile_k]`` two on one), so such a load is the plain one.
    if any(idx is None for idx in subscript):
        return None

    user = next(iter(fx_node.users))
    if user.op != "call_function" or user.target is not torch.ops.aten.stack.default:
        return None
    stack_users = list(user.users)
    if len(stack_users) != 1 or not isinstance(stack_users[0], torch.fx.Node):
        return None
    rhs_node = stack_users[0]
    packed_rhs = match_cute_duplicate_stack_reshape_rhs(rhs_node)
    if packed_rhs != (
        fx_node,
        len(user.args[0]) if isinstance(user.args[0], (list, tuple)) else 0,
    ):
        return None

    packed_block_id = _cute_unique_graph_block_id(state)
    if packed_block_id is None:
        return None
    packed_index = _cute_active_index_var(state, packed_block_id)
    if packed_index is None:
        return None

    leading_subscript = [*subscript[:-2]]
    col_index_exprs = _cute_index_exprs(
        state,
        [subscript[-1]],
        tensor=tensor,
        inactive_slice_expr="None",
        inactive_singleton_slice_expr="0",
    )
    if len(col_index_exprs) != 1:
        return None
    (col_index,) = col_index_exprs
    leading_index_exprs = _cute_index_exprs(
        state,
        leading_subscript,
        tensor=tensor,
        inactive_slice_expr="None",
        inactive_singleton_slice_expr="0",
    )
    if len(leading_index_exprs) != len(leading_subscript):
        return None
    tensor_name = state.device_function.tensor_arg(tensor).name
    load_index_expr = ", ".join([*leading_index_exprs, packed_index, col_index])
    load_expr: ast.AST = expr_from_string(f"{tensor_name}[{load_index_expr}]")
    mask_terms: list[str] = []
    col_mask = _cute_combined_mask(
        state,
        [*leading_subscript, subscript[-1]],
        extra_mask,
        tensor=tensor,
    )
    if col_mask is not None:
        mask_terms.append(col_mask)
    if packed_mask := _cute_active_mask_var(state, packed_block_id):
        mask_terms.append(f"({packed_mask})")
    if not mask_terms:
        return load_expr
    zero = CompileEnvironment.current().backend.dtype_str(tensor.dtype)
    return expr_from_string(
        f"({{value}} if {' and '.join(mask_terms)} else {zero}(0))",
        value=load_expr,
    )


def _cute_fp8_store_source_expr(
    state: CodegenState, value_node: object, store_dtype: torch.dtype
) -> str | None:
    """Return the unconverted FP32/FP16/BF16 expression feeding an FP8 cast.

    ``vec_utils._store_fp8_vec`` converts a full vector of FP32/FP16/BF16
    lanes through one MLIR ``arith.truncf`` (lowering to packed
    ``cvt.rn.satfinite.e4m3x2`` / ``e5m2x2`` pairs and a single bitcast),
    whereas already-converted ``cutlass.Float8*`` lanes fall back to per-lane
    bitcasts and 64-bit shift-OR packing.  Returns ``None`` when the stored
    value is not a same-graph cast from a supported float tensor dtype.
    """
    if store_dtype not in _CUTE_FP8_STORE_DTYPES:
        return None
    if not isinstance(value_node, torch.fx.Node) or value_node.op != "call_function":
        return None
    src_node: object = None
    if (
        value_node.target is torch.ops.prims.convert_element_type.default
        and len(value_node.args) == 2
        and value_node.args[1] is store_dtype
    ) or (
        value_node.target is torch.ops.aten._to_copy.default
        and len(value_node.args) >= 1
        and value_node.kwargs.get("dtype") is store_dtype
    ):
        src_node = value_node.args[0]
    if (
        not isinstance(src_node, torch.fx.Node)
        or src_node.graph is not value_node.graph
    ):
        return None
    src_val = src_node.meta.get("val")
    if not (
        isinstance(src_val, torch.Tensor)
        and src_val.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return None
    src_expr = state.env.get(src_node)
    if not isinstance(src_expr, ast.AST):
        return None
    return ast.unparse(src_expr)


def _cute_masked_value_expr(
    load_expr: str,
    mask_expr: str | None,
    *,
    dtype: torch.dtype,
    zero: str,
    **placeholders: ast.AST,
) -> ast.AST:
    """The value of a scalar load: ``load_expr`` where ``mask_expr`` holds,
    ``zero(0)`` elsewhere (the plain load without a mask).  A bool load reads
    a byte and compares it against zero; its masked-off value is
    ``cutlass.Boolean(0)``."""
    if dtype is torch.bool:
        load_expr = f"({load_expr} != cutlass.Uint8(0))"
        zero = "cutlass.Boolean"
    if mask_expr is None:
        return expr_from_string(load_expr, **placeholders)
    return expr_from_string(
        f"({load_expr} if {mask_expr} else {zero}(0))", **placeholders
    )


class _PlaneOperands(NamedTuple):
    """Assignments local to a slice loop and the operands they replace.

    When the lane must keep its value, ``column`` gives the index position
    and the name loaded there instead.
    """

    body: list[ast.stmt]
    value: str | None
    mask: str | None
    column: tuple[int, str] | None = None


class _SliceLoop(NamedTuple):
    lane: str
    extent: str
    target: str | None
    description: str
    index_peer: bool
    plane: _PlaneOperands | None


_SliceLoops = tuple[_SliceLoop, ...]


def _cancels_index(node: torch.fx.Node) -> bool:
    """Integer differences of parallel ranges and identical operands."""
    subtract = node.target is torch.ops.aten.sub.Tensor
    if node.kwargs or not (
        subtract or node.target is torch.ops.aten.bitwise_xor.Tensor
    ):
        return False
    left, right = node.args
    if not (isinstance(left, torch.fx.Node) and isinstance(right, torch.fx.Node)):
        return False
    if left is right:
        return True
    if left.target is right.target is load and left.next is right:
        # The same read with no intervening operation.
        return left.args == right.args and left.kwargs == right.kwargs
    a = _cute_affine_arange(left, tile_index=True)
    b = _cute_affine_arange(right, tile_index=True)
    if a is None or b is None or a[1] != b[1] or (not subtract and a != b):
        return False

    # A range and a tile can use different lanes even at the same size.
    # Follow the integer arithmetic back to the coordinate itself.
    def source(term: torch.fx.Node) -> torch.fx.Node:
        while term.target not in (tile_ops.tile_index, torch.ops.prims.iota.default):
            (term,) = term.all_input_nodes
        return term

    x, y = source(left), source(right)
    return x is y or (x.target is y.target is tile_ops.tile_index and x.args == y.args)


def _store_index_predicate(
    condition: object, captured: dict[torch.fx.Node, tuple[int, int]]
) -> bool | None:
    """A monotone comparison that holds or fails over the entire index range."""
    if not isinstance(condition, torch.fx.Node):
        return None
    comparisons: dict[object, Callable[[int, int], bool]] = {
        torch.ops.aten.ge.Scalar: operator.ge,
        torch.ops.aten.gt.Scalar: operator.gt,
        torch.ops.aten.le.Scalar: operator.le,
        torch.ops.aten.lt.Scalar: operator.lt,
    }
    compare = comparisons.get(condition.target)
    if compare is None:
        return None
    operand, limit = condition.args
    span = integer_bounds(operand, captured_bounds=captured)
    if span is None or type(limit) is not int or not isinstance(operand, torch.fx.Node):
        return None
    # PyTorch converts the scalar to the operand dtype before comparing.
    held = torch.iinfo(operand.meta["val"].dtype)
    if not held.min <= limit <= held.max:
        return None
    lo, hi = (compare(end, limit) for end in span)
    return lo if lo == hi else None


def _uniform_store_index(
    entry: torch.fx.Node, axis: int, complete_tile: tuple[int, int] | None
) -> bool:
    """Whether every element along this index axis selects the same point.

    For example, ``t.index - t.index`` still has t's shape but always
    selects zero, leaving the tile's lanes free to index a whole slice.
    Follow broadcasts and pointwise ops as in ``_cute_constant_along``.
    Integer expressions can also collapse a varying coordinate to one
    value, including when that value indexes a table.
    """
    env = CompileEnvironment.current()
    captured: dict[torch.fx.Node, tuple[int, int]] = {}

    def tile_index(node: object) -> bool:
        return (
            complete_tile is not None
            and isinstance(node, torch.fx.Node)
            and node.target is tile_ops.tile_index
            and env.get_block_id(node.meta["val"].shape[0]) == complete_tile[0]
        )

    @functools.cache
    def uniform(node: object, dim: int) -> bool:
        if not isinstance(node, torch.fx.Node):
            return False
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor):
            return False
        if complete_tile is not None and tile_index(node):
            # The complete tile starts at zero. Its bound can be the
            # guarded upper bound of a symbolic extent.
            captured[node] = (0, complete_tile[1] - 1)
        elif node.target is load:
            if value.dtype in (torch.int32, torch.int64):
                limits = torch.iinfo(value.dtype)
                captured[node] = (limits.min, limits.max)
            # A vector gathered at a single repeated point.
            indices = node.args[1]
            if (
                value.ndim == 1
                and isinstance(indices, (list, tuple))
                and len(indices) == 1
                and node.args[2] is None
                and isinstance(indices[0], torch.fx.Node)
                and isinstance(index := indices[0].meta.get("val"), torch.Tensor)
                and index.ndim == 1
            ):
                return uniform(indices[0], 0)
        needs = _cute_constant_along_needs(node, dim)
        if needs is not None and all(itertools.starmap(uniform, needs)):
            return True
        if not is_integer_dtype(value.dtype):
            return False
        if _cancels_index(node):
            return True
        if complete_tile is not None and node.target is torch.ops.aten.div.Tensor_mode:
            # On every live lane i of this tile, 0 <= i < size, even
            # when both the loop bound and the divisor are symbolic.
            dividend, divisor = node.args
            size = env.block_sizes[complete_tile[0]].size
            if (
                tile_index(dividend)
                and node.kwargs.get("rounding_mode") in ("floor", "trunc")
                and isinstance(divisor, torch.fx.Node)
                and isinstance(limit := divisor.meta.get("val"), torch.SymInt)
                and isinstance(size, (int, torch.SymInt))
                and env.known_equal(limit, size)
            ):
                return True
        if node.target is torch.ops.aten.where.self:
            condition, yes, no = node.args
            if (take := _store_index_predicate(condition, captured)) is not None:
                branch = yes if take else no
                if isinstance(branch, torch.fx.Node):
                    offset = dim - value.ndim + branch.meta["val"].ndim
                    return offset < 0 or uniform(branch, offset)
        interval = integer_bounds(node, captured_bounds=captured)
        if interval is not None:
            captured[node] = interval
            return interval[0] == interval[1]
        affine = _cute_affine_arange(node, tile_index=True)
        return affine is not None and affine[1] == 0

    return uniform(entry, axis)


def _store_operand_owner(
    state: CodegenState, entry: object, axis: int, size: int | torch.SymInt
) -> int | None:
    """The block carried by an operand, even after a view fixes its size."""
    if isinstance(size, int) and size > 1 and isinstance(entry, torch.fx.Node):
        # An expand can turn a block symbol into a literal. Follow the
        # position through views and arithmetic to its unique block.
        return cute_free_arange_lanes(state.codegen).block(entry, axis)
    return CompileEnvironment.current().get_block_id(size)


def _store_index_blocks(
    state: CodegenState, *, complete_tile: tuple[int, int] | None = None
) -> dict[int, int | None]:
    """Reduction coordinates taken by indices, or those of a candidate tile.

    Map each block to a tensor dim whose index carries that block. A
    pointer table or a match by length alone reserves the block for a
    repeated slice but does not identify such a dim.

    ``complete_tile`` is the block and its proved upper bound from
    ``_store_tile_covers_slice``. A stack's pointer table is an index too.
    """
    node = state.fx_node
    assert node is not None
    index = node.args[1]
    assert isinstance(index, (list, tuple))
    env = CompileEnvironment.current()
    blocks: dict[int, int | None] = {}
    # A range sized by t.block_size (or a vector loaded at that range)
    # can have t's shape and still run on its own thread axis or lane
    # loop. Only count the tile if the range did not get its own lane.
    cg = cute_codegen_state(state.codegen)
    independent = {
        key[0]
        for key in (*cg.synthetic_arange_axes, *cg.synthetic_arange_lane_exprs)
        if len(key) == 2  # (FreeArangeLanes class, length)
    }

    def reserve(entry: object, value: torch.Tensor, dim: int | None) -> None:
        for axis, size in enumerate(value.shape):
            owner = _store_operand_owner(state, entry, axis, size)
            block = owner if owner is not None else env.resolve_block_id(size)
            if block is None or env.known_equal(value.stride(axis), 0):
                continue
            if complete_tile is None:
                if env.block_sizes[block].is_tile:
                    continue
            elif block != complete_tile[0]:
                continue
            if isinstance(entry, torch.fx.Node):
                if (
                    independent
                    and value.ndim == 1
                    and complete_tile is not None
                    and cute_free_arange_lanes(state.codegen).root(entry) in independent
                ):
                    continue
                if _uniform_store_index(entry, axis, complete_tile):
                    continue
            blocks.setdefault(block, None)
            if dim is not None and isinstance(entry, torch.fx.Node):
                # A free range can have a separate coordinate even
                # through a gather or with the same padded block symbol.
                coord = cg.range_coordinates.get((entry, axis))
                if (owner if coord is None else coord[0]) == block:
                    blocks[block] = dim

    target = state.proxy_arg(0)
    if isinstance(target, tuple):
        assert isinstance(node.args[0], tuple)
        reserve(node.args[0][1], target[1], None)
    tensor = state.proxy_tensor_arg(0)
    for dim, entry in zip(indexed_dims(tensor.ndim, index), index, strict=True):
        if dim is None or not isinstance(entry, torch.fx.Node):
            continue
        value = entry.meta.get("val")
        if isinstance(value, torch.Tensor) and not env.known_equal(
            tensor.shape[dim], 1
        ):
            reserve(entry, value, dim)
    return blocks


def _store_tile_covers_slice(state: CodegenState, block: int, slice_block: int) -> bool:
    """Can an enclosing tile supply a second equal slice of this store?

    In ``out[a, :, :] = x[a, :, b]``, a tile b spanning the whole axis
    supplies all the columns. Combining columns across iterations would
    assume that the destination, value and mask stay the same across
    them. Even the control flow can depend on the tile.
    Require one live, zero-based tile covering the entire slice, with
    no other index using its element coordinate.
    """
    from ..reduction_strategy import PersistentReductionStrategy
    from ..tile_strategy import PerThreadNDTileStrategy
    from ..tile_strategy import _stepped_grid_block

    node = state.fx_node
    if node is None or node.target is not store:
        return True
    index = node.args[1]
    assert isinstance(index, (list, tuple))
    if sum(isinstance(entry, slice) for entry in index) < 2:
        return True
    env = CompileEnvironment.current()
    width = state.device_function.resolved_block_size(block)
    strategy = _cute_lane_strategy(state, block)
    info = _cute_tile_loop_info(state.codegen, block)
    if (
        not isinstance(width, int)
        or _stepped_grid_block(block, width)
        or info is None
        or info.begin_expr != 0
        or info.end_expr is None
        or not isinstance(env.block_sizes[slice_block].size, (int, torch.SymInt))
        or (
            isinstance(strategy, PerThreadNDTileStrategy)
            and block in strategy.inactive_block_ids
        )
    ):
        return False
    size = env.block_sizes[slice_block].numel
    if env.shape_env.replace(info.end_expr) != env.shape_env.replace(size):
        return False
    extent = _specialized_int(env, size)
    if extent is None:
        # For a dynamic axis the persistent reduction's host guard
        # bounds every call by the bucket this layout covers.
        owner = _cute_lane_strategy(state, slice_block)
        if isinstance(owner, PersistentReductionStrategy):
            extent = owner._cute_hint_bucket
    return (
        extent is not None
        and width >= extent
        and block not in _store_index_blocks(state, complete_tile=(block, extent))
    )


def _store_slice_loops(
    state: CodegenState,
    tensor: torch.Tensor,
    resolution: CuteSubscriptResolution,
    index_exprs: list[str],
    *,
    allow_plane: bool = False,
) -> _SliceLoops:
    """Give slices sharing a lane independent store coordinates.

    Look at the address *after* the store's rewrites. Equal slices can
    already have different blocks, or a split view, a pointer table or topk
    can supply a coordinate of its own. Keep each available lane (and its
    mask) for the dim the stored element or its mask varies along, preferring
    the innermost dim when both are constant. The remaining dims walk their
    exact slice lengths. With an index on that lane, an ordinary store
    can compute a varying operand inside the slice loop as well.
    """
    slices: dict[int, list[CuteDimResolution]] = {}
    for dim in resolution.dims:
        if (
            dim.kind in ("slice", "replica", "partial_slice")
            and dim.block_id is not None
            and dim.index_expr == index_exprs[dim.tensor_dim]
        ):
            slices.setdefault(dim.block_id, []).append(dim)
    if not slices:
        return ()

    env = CompileEnvironment.current()
    subscript = state.proxy_arg(1)
    assert isinstance(subscript, (list, tuple))
    node = state.fx_node
    assert node is not None
    index = node.args[1]
    assert isinstance(index, (list, tuple))
    if sum(map(len, slices.values())) == 1 and not any(
        dim.kind == "tensor"
        and isinstance(value := subscript[dim.pos], torch.Tensor)
        and any(
            _store_operand_owner(state, index[dim.pos], axis, size) in slices
            for axis, size in enumerate(value.shape)
        )
        for dim in resolution.dims
    ):
        return ()
    indexed = None
    positions = value_dim_positions(subscript)

    def varying_blocks(dim: CuteDimResolution, *, index_peer: bool) -> list[int | None]:
        # Each operand broadcasts from the right against the region.
        offset = positions.index(dim.pos) - len(positions)
        blocks: list[int | None] = []
        for operand in node.args[2:4]:
            if not isinstance(operand, torch.fx.Node):
                continue
            value = operand.meta.get("val")
            if not isinstance(value, torch.Tensor):
                continue
            axis = offset + value.ndim
            if axis < 0 or _cute_constant_along(operand, axis):
                continue
            # A tile of one element broadcasts its current element over a
            # slice, even when its traced size is a block symbol.
            block = env.resolve_block_id(value.shape[axis])
            if block is None and index_peer:
                block = _store_operand_owner(state, operand, axis, value.shape[axis])
            if (
                block is not None
                and env.block_sizes[block].is_tile
                and _resolve_tile_extent(value.shape[axis], env, state.config) == 1
            ):
                continue
            blocks.append(block)
        return blocks

    # Barriers compare device argument names. A stack member reached
    # through a pointer has no such name (the example only gives its layout).
    name = (
        state.device_function.tensor_arg(tensor).name
        if isinstance(state.proxy_arg(0), torch.Tensor)
        else None
    )

    loops: list[_SliceLoop] = []
    for block, group in slices.items():
        size = env.block_sizes[block].size
        if isinstance(size, (int, torch.SymInt)) and (
            env.known_equal(size, 1) or env.known_equal(size, 0)
        ):
            continue
        if len(group) == 1:
            # The resolver already proved a borrowed tile independent.
            if env.block_sizes[block].is_tile:
                continue
            # Even with a complete tile for the second slice, the first
            # can share its lane with a range or a table index of the
            # same length.
            peer = next(
                (
                    slices[b][0]
                    for b in _matching_block_ids(env, size)
                    if b != block and b in slices
                ),
                None,
            )
        else:
            peer = group[1]
        if indexed is None:
            indexed = _store_index_blocks(state)
        index_peer = peer is None
        if peer is None:
            # In out[:, row, cols[:]], the load of cols already takes
            # the lane of the lone slice. Length alone is not enough.
            index_dim = indexed.get(block)
            if index_dim is None:
                continue
            peer = resolution.dims[index_dim]
            if peer.kind != "tensor" or peer.index_expr != index_exprs[index_dim]:
                continue
        occupied = block in indexed
        if len(group) == 1 and not occupied:
            continue
        if env.block_sizes[block].is_tile:
            occupied = not _store_tile_covers_slice(state, block, block)
        keep: CuteDimResolution | None = None
        varying_plane = False
        description = describe_store_slices(node, group[0].tensor_dim, peer.tensor_dim)
        for dim in group:
            blocks = varying_blocks(dim, index_peer=index_peer)
            if not blocks:
                continue
            if index_peer and allow_plane and all(b == block for b in blocks):
                varying_plane = True
                allow_plane = False
                continue
            # A literal extent can run on its own free range, separate
            # from a symbolic slice of the same length at bind time.
            if keep is not None or occupied or any(b != block for b in blocks):
                if keep is not None:
                    description = describe_store_slices(
                        node, keep.tensor_dim, dim.tensor_dim
                    )
                raise exc.BackendUnsupported(
                    "cute",
                    f"{description} needs independent coordinates: the value, "
                    "mask and indices cannot share one slice lane",
                )
            keep = dim
        if keep is None:
            if not occupied:
                keep = group[-1]
            elif env.block_sizes[block].is_tile:
                # Outside a rolled reduction only the enclosing tile may be
                # active. Reuse the reduction's threads for the inner slice
                # as for a single slice without an active coordinate.
                replica = _cute_make_rolled_replica(
                    state, size, indexed.keys() | slices.keys(), whole_lanes=True
                )
                if replica is not None:
                    lane = _cute_active_index_var(state, replica)
                    assert lane is not None
                    keep = group[-1]
                    idx = subscript[keep.pos]
                    assert isinstance(idx, slice)
                    index_exprs[keep.tensor_dim] = _cute_slice_index_expr(
                        state, idx, lane
                    )
        for dim in group:
            if dim is keep:
                continue
            idx = subscript[dim.pos]
            assert isinstance(idx, slice)
            extent = compute_slice_size(idx, tensor.shape[dim.tensor_dim])
            lane = state.device_function.new_var(
                "plane_lane" if varying_plane else "slice_lane", dce=True
            )
            plane = None
            if varying_plane:
                plane = _store_plane_operands(state, positions, dim, peer, lane, extent)
                if plane is None:
                    raise exc.BackendUnsupported(
                        "cute",
                        f"{description} needs independent coordinates: "
                        "cannot read the value and mask at each slice position",
                    )
            if plane is not None and plane.column is not None:
                index_exprs[peer.tensor_dim] = f"{env.index_type()}({plane.column[1]})"
            else:
                index_exprs[dim.tensor_dim] = _cute_slice_index_expr(state, idx, lane)
            loops.append(
                _SliceLoop(
                    lane,
                    state.device_function.literal_expr(extent),
                    name,
                    description,
                    index_peer,
                    plane,
                )
            )
    return tuple(loops)


def _wrap_slice_loops(loops: _SliceLoops, stmt: ast.stmt) -> ast.stmt:
    for loop in reversed(loops):
        stmt = statement_from_string(
            f"for {loop.lane} in range({loop.extent}):\n    {{store}}", store=stmt
        )
        setattr(stmt, HELION_STORE_SLICE_LOOP_ATTR, (loop.target, loop.description))
    return stmt


def _cute_guarded_store(
    state: CodegenState,
    store_expr: ast.AST,
    mask_expr: str | None,
    loops: _SliceLoops = (),
) -> ast.AST:
    """Emit the store and its slice loops under their common mask. A plain
    store with neither loops nor mask remains an expression."""
    if mask_expr is None and not loops:
        return store_expr
    assert isinstance(store_expr, ast.expr)
    plane_loop = (
        next((loop for loop in loops if loop.plane is not None), None)
        if loops
        else None
    )
    if plane_loop is not None:
        loops = tuple(loop for loop in loops if loop is not plane_loop)
    stmt = _wrap_slice_loops(loops, ast.Expr(value=store_expr))
    if mask_expr is not None:
        mask_ast = expr_from_string(mask_expr)
        assert isinstance(mask_ast, ast.expr)
        stmt = ast.If(test=mask_ast, body=[stmt], orelse=[])
    if plane_loop is not None:
        # Only the store and its varying inputs need this loop. A grid
        # lane would also repeat unrelated reductions and their effects.
        assert plane_loop.plane is not None
        stmt = _wrap_slice_loops((plane_loop,), stmt)
        assert isinstance(stmt, ast.For)
        stmt.body[:0] = plane_loop.plane.body
    state.add_statement(ast.fix_missing_locations(stmt))
    return ast.Constant(value=None)


def _cute_under_masks(state: CodegenState, stores: ast.stmt) -> ast.stmt:
    """``stores``, a loop over the elements that a thread stores, under the masks of the
    tiles that the store has no dim of (``elements_beside_dims``)."""
    mask = cute_mask_beside_dims(state)
    if mask is None:
        return stores
    test = cast("ast.expr", expr_from_string(mask))
    return ast.fix_missing_locations(ast.If(test=test, body=[stores], orelse=[]))


_PERSISTENT_BRANCH_VEC_LOAD = "_helion_persistent_branch_vec_load"
_PERSISTENT_BRANCH_VEC_STORE = "_helion_persistent_branch_vec_store"


def _persistent_branch_vec_load_marker(
    block_id: int,
    vec_width: int,
    dtype: torch.dtype,
    eviction_suffix: str,
    pointer: str,
    scalar_value: ast.expr,
    regions: _CuteAccessRegions | None,
) -> ast.expr:
    """Preserve a proven vec candidate until its branch-local loop exists."""
    pointer_expr = expr_from_string(pointer)
    assert isinstance(pointer_expr, ast.expr)
    marker = ast.Call(
        func=ast.Name(id=_PERSISTENT_BRANCH_VEC_LOAD, ctx=ast.Load()),
        args=[
            ast.Constant(value=block_id),
            ast.Constant(value=vec_width),
            ast.Constant(value=_cute_scalar_storage_dtype(dtype)),
            ast.Constant(value=eviction_suffix),
            pointer_expr,
            scalar_value,
        ],
        keywords=[],
    )
    if regions is not None:
        setattr(marker, HELION_ACCESS_REGIONS_ATTR, regions)
    return ast.fix_missing_locations(marker)


def _persistent_branch_vec_store_marker(
    block_id: int,
    vec_width: int,
    dtype: torch.dtype,
    pointer: str,
    value: ast.expr,
    mask_expr: str | None,
    regions: _CuteAccessRegions | None,
) -> ast.stmt:
    """Emit a removable marker for a branch-local exact-fragment store, which hands
    the access regions of the store to its packets."""
    pointer_expr = expr_from_string(pointer)
    assert isinstance(pointer_expr, ast.expr)
    mask = expr_from_string(mask_expr) if mask_expr is not None else ast.Constant(None)
    assert isinstance(mask, ast.expr)
    marker = ast.Call(
        func=ast.Name(id=_PERSISTENT_BRANCH_VEC_STORE, ctx=ast.Load()),
        args=[
            ast.Constant(value=block_id),
            ast.Constant(value=vec_width),
            ast.Constant(value=CompileEnvironment.current().backend.dtype_str(dtype)),
            pointer_expr,
            value,
            mask,
        ],
        keywords=[],
    )
    if regions is not None:
        setattr(marker, HELION_ACCESS_REGIONS_ATTR, regions)
    return ast.fix_missing_locations(ast.Expr(value=marker))


def _cute_scalar_store_expr(
    tensor_name: str, index_exprs: list[str], value: str
) -> str:
    if "None" in index_exprs:
        return f"{tensor_name}.__setitem__({_cute_index_tuple(index_exprs)}, {value})"
    return f"{_cute_scalar_pointer_expr(tensor_name, index_exprs)}.store({value})"


def _cute_register_unroll_vec_hoist(
    state: CodegenState,
    strategy: LoopedReductionStrategy | PersistentReductionStrategy,
    tensor: torch.Tensor,
    tensor_name: str,
    index_exprs: list[str],
    vec_width: int,
    mask_expr: str | None = None,
    eviction_suffix: str = "",
    lane_axis_pos: int | None = None,
    reloaded: Sequence[CuteTileVecStoreSite] = (),
) -> tuple[str, list[str], bool] | None:
    """Register a packed vec load (an integer carrier, or the V bytes of one
    packed integer) to be hoisted above the constexpr V-loop in the active
    lane body and return the per-element extract expression with the
    packet's variable, or those of several
    (``_cute_looped_unroll_uniform_definitions``).

    The hoist runs once per outer-lane iter; the constexpr V-loop's body
    receives the lane's element as a scalar (``_cute_unroll_vec_extract``: a
    carrier lane bitcast back, or a byte shifted and masked out of a packed
    integer) so the existing cast/mul/accumulate pipeline keeps working
    unchanged.

    Under ``cute_guarded_lanes`` a guarded packet leaves zeros where its guard fails,
    unless a chunk may straddle the extent. The guard is each lane's mask, so
    the lane is then the load's whole masked value (the third result).

    None for a load that keeps to its element, as one behind a store that it has to see
    (``reloaded``).
    """
    context = strategy.lane_context
    lane_body = context.lane_body
    assert context.base_index_var is not None
    assert lane_body is not None
    from ..reduction_strategy import PersistentReductionStrategy

    if isinstance(strategy, PersistentReductionStrategy):
        # Persistent memory order is only complete after lane splitting.  The
        # caller leaves an exact-fragment marker for the late pass instead of
        # installing a wrapper-global hoist that could cross a later write.
        return None
    from ..reduction_strategy import LoopedReductionStrategy

    assert isinstance(strategy, LoopedReductionStrategy)
    lane_pos = len(index_exprs) - 1 if lane_axis_pos is None else lane_axis_pos
    proof = _cute_looped_unroll_uniform_definitions(
        state,
        strategy,
        index_exprs,
        mask_expr,
        lane_axis_pos=lane_pos,
        loaded=tensor_name,
        tensor=tensor,
    )
    for site in reloaded if proof is not None else ():
        site.spares_a_packet = True
    if proof is None or reloaded:
        return None
    scope, packets = proof
    width = vec_width // len(packets)
    emitter = LanePacketEmitter(context)
    # A packet of 4 bytes keeps the anchor and the selects of its few lanes: on a GB200
    # a predicate made 7 of 17 rolled rows 2% to 4% slower there, and none of 11 with
    # wider packets.  (An unversioned AOT export has no import of the helper.)
    predicated = (
        width * tensor.dtype.itemsize > 4
        and _cute_tile_packet_loads_predicated(state, tensor, width)
        and not unversioned_aot_holds_the_code(CompileEnvironment.current())
        and context.chunk_full_var is None
        and _noted_only_loaded(state.codegen, tensor)
    )
    hoist_vars: list[str] = []
    for definitions in packets:
        _cute_relocate_above_vloop(scope, definitions.moved)
        coordinate = definitions.lane_base_expr
        if coordinate is not None and len(packets) > 1:
            coordinate = emitter.coordinate(state, coordinate)
        base_ptr_expr = emitter.base_pointer(
            tensor_name, definitions.index_exprs, lane_pos, coordinate
        )
        # A mask predicates the whole packet.  Outer terms such as the row mask
        # (proven uniform across the chunk by the caller) apply whether or not
        # the roll itself is masked: a partially filled row tile must not read
        # rows past the tensor even when its extent divides the block.  A masked
        # roll adds the chunk term spelled on the chunk base (the chunk decides
        # every lane when ``numel % V == 0``, otherwise its last lane must be in
        # bounds); the compare is inlined rather than read through the mask
        # variable so a later software pipelining pass that rebases the packet
        # address rebases its guard too.  A masked-off thread reads the tensor's
        # first element instead; the per-element mask gate discards those bytes.
        guard_terms: list[str] = []
        if definitions.uniform_mask is not None:
            guard_terms.append(definitions.uniform_mask)
        if strategy._mask_var is not None:
            # The hoist rebuilds the lane mask above the vector loop. Its
            # thread bound still applies even if the next chunk is in range.
            if row_guard := row_thread_guard(state.codegen, strategy):
                guard_terms.append(row_guard)
            guard_terms.append(strategy.cute_chunk_in_bounds_expr(state))
        on_grid = _cute_row_phase_term(
            strategy,
            tensor,
            tensor_name,
            definitions.index_exprs,
            lane_pos,
            width,
            definitions.uniform_mask,
        )
        if on_grid is not None:
            guard_terms.append(on_grid)
        guard = " and ".join(f"({term})" for term in guard_terms) or None
        predicated = predicated and guard is not None
        anchor_ptr_expr = (
            _cute_scalar_pointer_expr(tensor_name, ["0"] * len(index_exprs))
            if guard is not None
            else ""
        )
        hoist_var, _hoist_stmt = emitter.hoist_load(
            state,
            tensor_name=tensor_name,
            dtype=tensor.dtype,
            base_ptr_expr=base_ptr_expr,
            vec_width=width,
            eviction_suffix=eviction_suffix,
            cache_tag=f"predicated {guard}" if predicated else guard,
            guard=PacketGuard(guard, anchor_ptr_expr),
            var_prefix="_unroll_vec_",
            wide_packets=hint_wide_packets(state.config.cute_wide_packet_hints),
            predicated=predicated,
        )
        hoist_vars.append(hoist_var)
    # The constexpr V-loop: the node recorded by codegen_device_loop (vec-store
    # flushes may sit after it, so it is not guaranteed to be the last
    # lane_body entry).
    constexpr_loop = context.vloop
    if constexpr_loop is None or constexpr_loop not in lane_body:
        constexpr_loop = lane_body[-1]
    assert isinstance(constexpr_loop, ast.For)
    assert isinstance(constexpr_loop.target, ast.Name)
    vec_lane_var = constexpr_loop.target.id
    if len(hoist_vars) == 1:
        packet, lane = hoist_vars[0], vec_lane_var
    else:
        packet = f"({', '.join(hoist_vars)})[{vec_lane_var} // {width}]"
        lane = f"{vec_lane_var} % {width}"
    extract = _cute_unroll_vec_extract(packet, lane, tensor.dtype, width)
    chunk_full_var = context.chunk_full_var
    if strategy._mask_var is not None and chunk_full_var is not None:
        # The straddling tail chunk holds anchor bytes: its in-bounds lanes
        # re-read their element individually (at most one chunk per row).
        scalar_load = _cute_scalar_load_expr(
            tensor_name, index_exprs, tensor.dtype, eviction_suffix=eviction_suffix
        )
        if tensor.dtype is torch.bool:
            # A bool element loads as Int8; the select's branches must agree
            # with the extract's Uint8.
            scalar_load = f"cutlass.Uint8({scalar_load})"
        return f"({extract} if {chunk_full_var} else {scalar_load})", hoist_vars, False
    return extract, hoist_vars, predicated


def _cute_wrapper_may_move(state: CodegenState, tensor: torch.Tensor) -> bool:
    """Whether a launch may have ``tensor`` at another base residue than
    the trace proved (``affine_vector_io._moved_tensors``)."""
    from .affine_vector_io import _moved_tensors

    device_function = state.device_function
    return device_function.tensor_arg(tensor).name in _moved_tensors(
        CompileEnvironment.current(), device_function
    )


def _cute_row_phase_is_static(
    env: CompileEnvironment, tensor: torch.Tensor, lane_dim: int, vec_width: int
) -> bool:
    """Whether the phase of ``tensor``'s rows along ``lane_dim`` is a term
    of the row's indices alone (``_cute_row_phase_term``): every other
    stride is a static integer or a proven multiple of ``vec_width``."""
    return all(
        dim == lane_dim
        or isinstance(tensor.stride(dim), int)
        or cute_vector_strides_aligned(env, tensor, lane_dim, vec_width, dims=[dim])
        for dim in range(tensor.ndim)
    )


# ``_cute_row_phase_term``: the row's phase reads a value of the lane body.
ROW_PHASE_UNPLACED = "<unplaced>"


class _RowShift(str):
    """The phase that ``_cute_row_phase_term(register=False)`` would give a
    shifted loop as its shift: the caller sets it once the access is a
    packet (``_cute_accept_row_phase``)."""

    __slots__ = ()


def _cute_accept_row_phase(context: LaneLoopContext, phase: str | None) -> None:
    """Take what ``_cute_row_phase_term(register=False)`` returned for an
    access that has become a packet: the loop's shift, or the access's
    term of the whole-chunk predicate."""
    if isinstance(phase, _RowShift):
        assert context.row_shift_stmt is not None
        context.row_shift_stmt.value = cast("ast.expr", expr_from_string(phase))
        context.row_shift_set = True
        context.row_shift_phase = str(phase)
    elif phase is not None and phase not in context.row_phase_terms:
        context.row_phase_terms.append(phase)


def _cute_row_phase_term(
    strategy: LoopedReductionStrategy,
    tensor: torch.Tensor,
    tensor_name: str,
    index_exprs: list[str],
    lane_pos: int,
    vec_width: int,
    non_lane: str | None = None,
    *,
    register: bool = True,
) -> str | None:
    """Whether the packets of an access are on their boundary in a looped
    reduction whose row loop is shifted (``cute_realign_reduction_rows``),
    as source; None where they always are (no shift, or an access whose
    row has the phase the shift is taken from).

    With ``register`` false nothing of the loop changes: the caller hands
    what this returns (the shift the access would give the loop, or its
    term under its own mask) to ``_cute_accept_row_phase`` once the access
    is a packet, and gets ``ROW_PHASE_UNPLACED`` where the row is addressed
    by a value that the lane body binds, which the statements ahead of the
    V-loop cannot read.

    The loop's chunks start ``shift`` elements ahead of the row, at
    multiples of ``vec_width`` from there, so an access's packets are
    aligned exactly where its row starts ``shift`` elements past a packet
    boundary of its tensor (whose base is aligned).  The first access whose
    row is addressed by values from around the loop gives the loop its
    shift; every other access compares its own row's phase with it, and the
    comparison joins the loop's whole-chunk predicate (unless ``non_lane``,
    the access's own mask over the chunk, is false: it then loads no
    packet), so a chunk moves by element where an access is off its grid.

    A phase is the row's offset modulo the packet (Python's modulo: an
    index under a mask may be negative), over the dims whose strides are no
    multiple of it; a static stride counts by its residue, so the term
    reads no layout and names only the indices that move the phase.
    """
    context = strategy.lane_context
    shift = context.row_shift_var
    if shift is None:
        return None
    env = CompileEnvironment.current()
    terms: list[str] = []
    for dim, index in enumerate(index_exprs):
        if dim == lane_pos or cute_vector_strides_aligned(
            env, tensor, lane_pos, vec_width, dims=[dim]
        ):
            continue
        stride = tensor.stride(dim)
        # (``_cute_vector_load_ctx`` admits no other tensor to a shifted row)
        assert isinstance(stride, int)
        terms.append(f"cutlass.Int32({index}) * {stride % vec_width}")
    if terms:
        row = " + ".join(terms)
        phase = f"_cute_python_mod({row}, {vec_width})"
        statement = context.row_shift_stmt
        assert statement is not None and context.lane_body is not None
        written: set[str] = set()
        for stmt in context.lane_body:
            written.update(ReadWrites.from_ast(stmt).writes)
        in_lane = bool(set(ReadWrites.from_ast(expr_from_string(row)).reads) & written)
        if not context.row_shift_set and not in_lane:
            if not register:
                return _RowShift(phase)
            statement.value = cast("ast.expr", expr_from_string(phase))
            context.row_shift_set = True
            context.row_shift_phase = phase
        if phase == context.row_shift_phase:
            return None
        if in_lane and not register:
            return ROW_PHASE_UNPLACED
        term = f"{phase} == {shift}"
    else:
        # Every row of the tensor starts on a boundary.
        term = f"{shift} == 0"
    whole = term if non_lane is None else f"not ({non_lane}) or {term}"
    if not register:
        return whole
    if whole not in context.row_phase_terms:
        context.row_phase_terms.append(whole)
    return term


def _cute_reduction_packet_fill_is_dead(
    state: CodegenState,
    strategy: object,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    mask_expr: str | None,
    extra_mask: ast.AST | None,
) -> bool:
    """Whether a looped reduction's packet lane needs no ``value if mask
    else 0`` select: the packet (``_cute_register_unroll_vec_hoist``, with
    no straddling tail re-read) reads an in-bounds anchor where its guard is
    off, and no consumer observes such a lane
    (``store_only_loads.reduction_lane_fill_is_dead``) in any sweep that
    re-reads the load (``rolled_reduction_copies``): the sweeps then compute
    the same values from it, which is what lets the register reloads hand a
    value of one sweep to the next (``fuse_two_pass_loads``).  That proof
    follows the value, not the subscript, so each term of the mask the load
    renders must be one it covers: the mask of a block of a dim of the load's
    value, the ``extra_mask``, or the ``index < size`` term of a gathered
    coordinate that the masks of its tiles keep inside its dim
    (``gathered_bounds.proven_gather_positions``, which the mask builder only
    drops under ``cute_guarded_lanes`` and ``cute_vloop_sink``, and in a rolled
    row under ``cute_indexed_packets``); and the
    reduction's bounds mask is among them only where the sweep is one trip
    (one chunk of one lane)."""
    from ..reduction_strategy import LoopedReductionStrategy

    env = CompileEnvironment.current()
    fx_node = state.fx_node
    if (
        mask_expr is None
        or fx_node is None
        or tensor.dtype is torch.bool
        or not isinstance(strategy, LoopedReductionStrategy)
        or (
            strategy._mask_var is not None
            and strategy.lane_context.chunk_full_var is not None
        )
        or not all(
            reduction_lane_fill_is_dead(copy, state.codegen.codegen_graphs)
            for copy in rolled_reduction_copies(fx_node, state.codegen.codegen_graphs)
        )
    ):
        return False
    covered: set[str] = set()
    value = fx_node.meta.get("val")
    assert isinstance(value, torch.Tensor)
    for size in value.shape:
        block_id = env.get_block_id(size)
        if block_id is not None and (
            mask_var := _cute_active_mask_var(state, block_id)
        ):
            covered.add(ast.dump(expr_from_string(mask_var)))
    if isinstance(extra_mask, ast.Name):
        covered.add(ast.dump(expr_from_string(extra_mask.id)))
    ast_subscript = state.ast_args[1]
    assert isinstance(ast_subscript, (list, tuple))
    # The bound term of a tensor index as ``_cute_combined_mask`` writes it.
    index_dtype = env.index_type()
    proven = proven_gather_positions(state, tensor, subscript, through_loop_inputs=True)
    tensor_dim = 0
    for position, index in enumerate(subscript):
        if index is None:
            continue
        if position in proven and isinstance(ast_subscript[position], ast.Name):
            index_var = ast_subscript[position].id
            dim_size = _cute_tensor_dim_size_expr(state, tensor, tensor_dim)
            covered.add(
                ast.dump(expr_from_string(f"{index_dtype}({index_var}) < {dim_size}"))
            )
        tensor_dim += 1
    terms = _cute_and_terms(cast("ast.expr", expr_from_string(mask_expr)))
    if strategy._mask_var is not None and any(
        isinstance(term, ast.Name) and term.id == strategy._mask_var for term in terms
    ):
        # The reduction's own bounds mask takes another value on each trip
        # of a sweep of several: NVVM unrolls such a short sweep and folds
        # the selects of its full trips, and without them it keeps the
        # sweep rolled (a G02 sum over 5804 lanes ran 20% slower).  The
        # select goes only where that mask is one value for the thread.
        numel = env.specialize_expr(env.block_sizes[strategy.block_index].numel)
        if not (
            numel.is_Integer
            and int(numel) <= strategy._loop_block_size
            and strategy._cute_reduction_lane_extent == 1
        ):
            return False
    return all(ast.dump(term) in covered for term in terms)


def _persistent_assignments(state: CodegenState) -> dict[str, list[ast.expr | None]]:
    """The values that the code so far assigns to each name, at any depth; None
    for one that is no plain assignment (a loop's target)."""
    grid = state.codegen.current_grid_state
    assigned: dict[str, list[ast.expr | None]] = {}
    for statements in (
        *state.codegen.statements_stack,
        *(() if grid is None else (grid.lane_setup_statements,)),
    ):
        for statement in iter_statements(statements):
            value = statement.value if is_name_assign(statement) else None
            for target in binding_targets(statement):
                if isinstance(target, ast.Name):
                    assigned.setdefault(target.id, []).append(value)
    return assigned


class _AddressDefinitions(NamedTuple):
    """What a proof over the lanes of a row reads an address through."""

    definitions: dict[str, ast.expr]
    # The names that hold integers, and the tensors that do.
    integers: frozenset[str]
    integer_tensors: frozenset[str]
    # The names that vary from lane to lane.  All of them have definitions.
    varying: set[str]


def _address_definitions(
    state: CodegenState,
    strategy: ReductionStrategy,
    lane_var: str | None,
    expressions: Iterable[str],
    vec_width: int,
    *,
    plain: bool = False,
) -> _AddressDefinitions | None:
    """The definitions through which the ``expressions`` of an access, its index
    and its mask, may be proven over the lanes ``lane_var`` of a reduced row.

    A variable has no definition where its text need not say its value.  A
    loop or a branch may assign it again, here for packets of 8 elements::

        row = 672 * i.index
        for t in range(3):
            row = row + 1  # after ``row + 8`` a packet begins at ``row``
        y[row[:, None] + r] = v  # no packet
        y[row[:, None] * 672 + r] = v  # one packet

    Inside of the loop nothing is known of ``row`` either
    (``GenerateAST.open_loop_names``).  Nor is it of a name that is assigned
    from its own value, as the program id is where a second root loop begins
    (``pid_shared = pid_shared - cutlass.Int32(2048)``).

    It may also be an integer that is converted from a float, here 3 for a
    ``w[i]`` of 0.005::

        start = (w[i] * 672).to(torch.int64)
        y[start[:, None] + r] = v

    None where such a variable varies from lane to lane: no address that
    reads it is proven.  ``plain`` is for the rules of plain arithmetic
    (``LaneChunk.plain``), which prove nothing of a name that is assigned from its
    own value."""
    assigned = _persistent_assignments(state)
    unfinished = state.codegen.open_loop_names()
    merged = {**state.device_function.merged_values, **unfinished}
    names, integer_tensors = _index_integers(state)
    integers = set(names)
    index_var = strategy.index_var(strategy.block_index)
    varying = {index_var}
    if lane_var is not None:
        varying.add(lane_var)
    definitions: dict[str, ast.expr] = {}
    unknown: set[str] = set()
    # What the assignments of each name read.
    reads: dict[str, set[str]] = {}

    def is_integer(node: ast.expr) -> bool:
        return (not plain and loads_integer(node, integer_tensors)) or (
            _integer_expression(node, "", integers, integer_tensors=integer_tensors)
        )

    def from_integers(value: ast.expr) -> bool:
        return all(
            is_integer(node.args[0])
            for node in ast.walk(value)
            if isinstance(node, ast.Call) and _is_integer_cast(node)
        )

    def define(name: str) -> None:
        """Enter ``name``, after the names that it is computed from."""
        if name in definitions or name in unknown or name in varying:
            return
        unknown.add(name)
        if name in merged:
            define_merged(name, merged[name])
            return
        values = assigned.get(name, [None])
        value = values[-1]
        if value is None:
            return
        updated = name in names_read(value)
        reads[name] = {
            read
            for each in (values if updated and not plain else [value])
            if each is not None
            for read in names_read(each)
        }
        for read in reads[name]:
            define(read)
        if updated and not plain:
            return
        if from_integers(value):
            unknown.remove(name)
            definitions[name] = value
        if is_integer(value) or isinstance(value, ast.Call) and _is_integer_cast(value):
            integers.add(name)

    def define_merged(name: str, fx_value: object) -> None:
        """Enter a variable that a loop or a branch assigns, by the FX value that
        it has behind them."""
        if _varies_along_row(fx_value, strategy.block_index):
            varying.add(name)
        if not (
            isinstance(fx_value, torch.Tensor) and is_integer_dtype(fx_value.dtype)
        ) and (plain or not isinstance(fx_value, torch.SymInt)):
            return
        integers.add(name)
        # The variable is a multiple of the width where each assignment gives it
        # one if its last value was one: its definition is the width times some
        # other integer.  In an open loop some of them are still to come, also
        # for a variable that an earlier loop has merged.
        aliases = state.device_function.variable_aliases(name)
        values = [value for alias in aliases for value in assigned.get(alias, ())]
        if name in varying or name in unfinished or not values:
            return
        quotient = f"_{name}_quotient"
        multiple = ast.parse(f"{vec_width} * {quotient}", mode="eval").body
        known = dict.fromkeys(aliases, multiple)
        for value in values:
            if value is None:
                return
            if isinstance(value, ast.Call) and (
                call_path_str(value.func) == "_cute_join_cast"
            ):
                # The value, in the type that the variable has ahead of the loop.
                value = value.args[0]
            for read in names_read(value):
                define(read)
            chunk = LaneChunk(
                index_var,
                vec_width,
                definitions | known,
                integers=frozenset({*integers, quotient}),
                integer_tensors=integer_tensors,
                plain="row" if plain else "",
            )
            if not from_integers(value) or lane_form(value, chunk) != (0, 0, vec_width):
                return
        integers.add(quotient)
        unknown.remove(name)
        definitions[name] = multiple

    try:
        address = ast.parse(f"({', '.join(expressions)},)", mode="eval")
    except SyntaxError:
        return None
    for name in names_read(address):
        define(name)
    readers: dict[str, set[str]] = {}
    for name, read in reads.items():
        for each in read:
            readers.setdefault(each, set()).add(name)
    spread = [*varying]
    while spread:
        more = readers.get(spread.pop(), set()) - varying
        varying |= more
        spread.extend(more)
    if unknown & varying:
        return None
    return _AddressDefinitions(
        definitions, frozenset(integers), integer_tensors, varying
    )


def _varies_along_row(value: object, block_id: int) -> bool:
    """Whether the lanes of the reduced row ``block_id`` may hold different
    values of the FX value ``value``: a tensor with the row's dim, or with one
    that no block is known for."""
    if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return False
    if not isinstance(value, torch.Tensor):
        return True
    env = CompileEnvironment.current()
    row = env.canonical_block_id(block_id)
    for size in value.shape:
        if env.known_equal(size, 1):
            continue
        block = env.resolve_block_id(size)
        if block is None or env.canonical_block_id(block) == row:
            return True
    return False


def _coordinate_names(strategies: Iterable[TileStrategy]) -> frozenset[str]:
    return frozenset(
        name
        for strategy in strategies
        for variables in (strategy.index_vars, strategy.offset_vars)
        for name in variables.values()
    )


def _tile_coordinates(state: CodegenState) -> frozenset[str]:
    """The indices and offsets of the tiles around the place where an index is
    lowered."""
    strategies = [
        loop.strategy
        for loops in state.codegen.active_device_loops.values()
        for loop in loops
    ]
    if (grid := state.codegen.current_grid_state) is not None:
        strategies.append(grid.strategy)
    return _coordinate_names(strategies)


def _index_integers(state: CodegenState) -> tuple[frozenset[str], frozenset[str]]:
    """The names and the tensors that hold integers where an index is lowered:
    the coordinates of the tiles and the rows, the integer parameters."""
    rows = _coordinate_names(
        cast("ReductionStrategy", strategy)
        for block in CompileEnvironment.current().block_sizes
        if block.reduction
        and (strategy := _cute_lane_strategy(state, block.block_id)) is not None
    )
    arguments = state.device_function.arguments
    parameters, _ = integer_address_parameter_kinds(
        state.device_function, arguments, {}
    )
    return parameters | _tile_coordinates(state) | rows, _integer_tensors(state)


def _integer_tensors(state: CodegenState) -> frozenset[str]:
    from ..device_function import TensorArg

    return frozenset(
        argument.name
        for argument in state.device_function.arguments
        if isinstance(argument, TensorArg)
        and not argument.fake_value.dtype.is_floating_point
        and not argument.fake_value.dtype.is_complex
    )


def _persistent_vec_base_index_exprs(
    state: CodegenState,
    strategy: ReductionStrategy,
    index_exprs: list[str],
    definitions: Mapping[str, ast.expr],
    varying: AbstractSet[str],
    *,
    require_unit_affine: bool = True,
) -> list[str] | None:
    """Rebase affine persistent-lane indices at the vector chunk start.

    Packed tensors commonly index a K slice as ``head * K + k_offset``.  The
    scalar index arrives here through generated aliases, while the vector
    transaction is emitted before the constexpr lane loop that defines those
    aliases.  Inline pure assignment chains and replace the reduction index by
    its chunk base.  A chain containing a memory load remains scalar.
    """
    base_index_var = strategy.lane_context.base_index_var
    block_index = getattr(strategy, "block_index", None)
    if not isinstance(base_index_var, str) or not isinstance(block_index, int):
        return None
    reduction_index_var = cast("Any", strategy).index_var(block_index)
    lane_var = strategy.lane_context.vec_lane_var

    @functools.cache
    def scope_safe(name: str) -> bool:
        return _persistent_vec_scope_safe(state, strategy, name)

    class _InlineIndexAliases(ast.NodeTransformer):
        def __init__(self) -> None:
            super().__init__()
            self.expanding: set[str] = set()
            self.rebased = False

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if not isinstance(node.ctx, ast.Load):
                return node
            if node.id == reduction_index_var:
                self.rebased = True
                return ast.copy_location(
                    ast.Name(id=base_index_var, ctx=ast.Load()), node
                )
            if node.id == lane_var:
                self.rebased = True
                return ast.copy_location(ast.Constant(value=0), node)
            if node.id not in varying or node.id in self.expanding:
                # A late branch-local hoist can retain a scalar/load-derived
                # outer index as an opaque value.  Expand only aliases that
                # carry the reduction lane so the affine proof below still
                # rejects reversed, strided, or otherwise non-unit access.
                return node
            # Stop at a symbol already defined in the hoist's enclosing
            # scope.  Expanding outer grid aliases such as ``tile_offset_*``
            # or host scalar arguments can expose host-only expressions (for
            # example ``tensor.size(0)``) inside the CuTe device function.
            if scope_safe(node.id):
                return node
            self.expanding.add(node.id)
            value = ast.unparse(definitions[node.id])
            replacement = self.visit(ast.parse(value, mode="eval").body)
            self.expanding.remove(node.id)
            return ast.copy_location(replacement, node)

    def unit_affine_in_reduction_index(node: ast.AST) -> tuple[bool, bool]:
        """Return ``(depends_on_reduction_index, is_unit_affine)``."""
        if isinstance(node, ast.Name):
            return node.id == base_index_var, True
        if isinstance(node, ast.BinOp):
            left_depends, left_valid = unit_affine_in_reduction_index(node.left)
            right_depends, right_valid = unit_affine_in_reduction_index(node.right)
            depends = left_depends or right_depends
            if not depends:
                return False, left_valid and right_valid
            if not left_valid or not right_valid or left_depends and right_depends:
                return True, False
            if isinstance(node.op, ast.Add):
                return True, True
            if isinstance(node.op, ast.Sub) and left_depends:
                return True, True
            return True, False
        if isinstance(node, ast.Call):
            dependencies = [unit_affine_in_reduction_index(arg) for arg in node.args]
            depends = any(item[0] for item in dependencies)
            if not depends:
                return False, all(item[1] for item in dependencies)
            return True, _is_integer_cast(node) and dependencies[0][1]
        dependencies = [
            unit_affine_in_reduction_index(child)
            for child in ast.iter_child_nodes(node)
        ]
        depends = any(item[0] for item in dependencies)
        return depends, not depends and all(item[1] for item in dependencies)

    rewritten: list[str] = []
    rebased = False
    for expression in index_exprs:
        try:
            parsed = ast.parse(expression, mode="eval").body
        except SyntaxError:
            return None
        rewriter = _InlineIndexAliases()
        parsed = rewriter.visit(parsed)
        rebased = rebased or rewriter.rebased
        depends, is_unit_affine = unit_affine_in_reduction_index(parsed)
        if depends and not is_unit_affine and require_unit_affine:
            return None
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("load", "store")
            for node in ast.walk(parsed)
        ):
            return None
        rewritten.append(ast.unparse(parsed))
    return rewritten if rebased else None


def _is_integer_cast(node: ast.Call) -> bool:
    """Whether ``node`` converts a value to an integer type.  That keeps the
    low bits of an integer: V consecutive ones from a multiple of V stay so,
    also where a narrow type wraps.  Of 256 to 259 ``cutlass.BFloat16`` makes
    256, 256, 258 and 260, and ``cutlass.Boolean`` four times one."""
    name = call_path_str(node.func)
    return (
        len(node.args) == 1
        and not node.keywords
        and name in CUTLASS_INTEGER_TYPE_NAMES
        and name != "cutlass.Boolean"
    )


def _unrolled_masked_row(strategy: object) -> bool:
    """Whether ``strategy`` is a persistent row that unrolls its masked lanes
    (``CutePersistentReductionEmitter._plan_unrolled_masked_row``)."""
    from ..reduction_strategy import PersistentReductionStrategy

    return (
        isinstance(strategy, PersistentReductionStrategy)
        and strategy._cute_unrolled_masked_row
    )


def _unversioned_aot_declines_store_packet(
    env: CompileEnvironment, tensor: torch.Tensor
) -> bool:
    """Whether an unversioned AOT bundle must decline a newly-widened store packet.

    An unversioned AOT bundle launches a binding's code for inputs at any base
    residue (KNOWN_GAPS.md, ``aot-export-serves-other-input-classes``).  Before
    tile-unroll packet stores for FP8, bool, integer, and float64 outputs (and
    looped-reduction FP8 packet stores), those stores wrote one element at a
    time at any address; keep input-backed tensors scalar in such a binding
    and in a stage of one (``unversioned_aot_holds_the_code``) so the gap
    does not widen.  Fresh compiler-allocated outputs remain aligned to
    allocator granularity.
    """
    return (
        unversioned_aot_holds_the_code(env)
        and tensor.dtype in _CUTE_PACKET_STORE_DTYPES
        and not env.tensor_storage_is_compiler_allocated(tensor)
    )


def _unversioned_aot_declines_fp8_store_packet(
    env: CompileEnvironment, tensor: torch.Tensor
) -> bool:
    return (
        tensor.dtype in _CUTE_FP8_STORE_DTYPES
        and _unversioned_aot_declines_store_packet(env, tensor)
    )


def _persistent_vec_is_exact_aligned(
    state: CodegenState,
    strategy: ReductionStrategy,
    index_exprs: list[str],
    tensor: torch.Tensor,
    vec_width: int,
) -> bool:
    """Whether the lane tensor dimension starts at a complete aligned fragment.

    The late branch-local pass cannot scalarize a partially valid vector.  In
    particular, ``cols + 1`` leaves seven valid values in the final fragment;
    guarding the transaction as a whole would either read one element OOB or
    drop those seven stores.  Restrict late vectorization to the reduction
    coordinate plus an offset provably divisible by the vector width.  The
    late pass separately turns the scalar bounds into a whole-fragment guard.
    """
    if tensor.dtype is torch.float8_e5m2 and _unversioned_aot_declines_fp8_store_packet(
        CompileEnvironment.current(), tensor
    ):
        return False
    if strategy.lane_context.base_index_var is None:
        return False
    # The rules that every tensor has its packets by come first, so that none is lost.
    more = _indexed_packets(
        state, strategy.block_index, tensor
    ) or _cute_takes_proven_packets(state.codegen, tensor)
    for plain in (True, False) if more else (True,):
        if _row_steps_over_packets(
            state, strategy, index_exprs, tensor, vec_width, plain=plain
        ):
            if not plain:
                note_proven_packet()
            return True
    return False


def _row_steps_over_packets(
    state: CodegenState,
    strategy: ReductionStrategy,
    index_exprs: list[str],
    tensor: torch.Tensor,
    vec_width: int,
    *,
    plain: bool,
) -> bool:
    """``_persistent_vec_is_exact_aligned`` by the rules of plain arithmetic or by
    all that ``chunk_lanes`` proves."""
    base_var = strategy.lane_context.base_index_var
    assert base_var is not None
    known = _address_definitions(
        state,
        strategy,
        strategy.lane_context.vec_lane_var,
        index_exprs,
        vec_width,
        plain=plain,
    )
    if known is None:
        return False
    packets = _packet_row(state, strategy, tensor)
    for unit_affine in (True, False) if packets else (True,):
        rebased = _persistent_vec_base_index_exprs(
            state,
            strategy,
            index_exprs,
            known.definitions,
            known.varying,
            require_unit_affine=unit_affine,
        )
        if rebased is not None:
            break
    else:
        return False
    chunk = LaneChunk(
        base_var,
        vec_width,
        known.definitions,
        integers=known.integers,
        integer_tensors=known.integer_tensors,
        plain="" if not plain else "line" if unit_affine else "row",
    )
    dependent: list[int] = []
    for dim, expression in enumerate(rebased):
        parsed = ast.parse(expression, mode="eval").body
        if not reads_name(parsed, base_var, chunk.definitions):
            continue
        # An NCHW tensor's channel row, ``784 * c + 100352 * (r // 784) + r %
        # 784``, steps by one over a chunk's lanes from a multiple of the
        # width: its runs of 784 elements hold whole packets.
        if not contiguous_lanes(parsed, chunk):
            return False
        dependent.append(dim)
    if len(dependent) != 1:
        return False
    return _persistent_vec_tensor_admits(tensor, len(rebased), dependent[0], vec_width)


def _indexed_packets(state: CodegenState, row: int, tensor: torch.Tensor) -> bool:
    """Whether the config loads packets of ``tensor`` in the row of the block ``row``
    wherever ``chunk_lanes`` proves them
    (``reduction_coordinates.loads_indexed_packets``)."""
    from .reduction_coordinates import loads_indexed_packets

    return loads_indexed_packets(
        state.config, state.codegen, row
    ) and _noted_only_loaded(state.codegen, tensor)


def _persistent_vec_tensor_admits(
    tensor: torch.Tensor, index_dims: int, lane_dim: int, vec_width: int
) -> bool:
    """Whether ``tensor``, indexed in ``index_dims`` dims of which
    ``lane_dim`` carries the lane, holds aligned packets of ``vec_width``
    elements there: its base is aligned to the packet, the lane dim is a
    stride-1 multiple of the width and every other stride keeps the
    alignment (``_persistent_vec_is_exact_aligned``)."""
    env = CompileEnvironment.current()
    element_size = tensor.element_size()
    required_alignment = vec_width * element_size
    # The cache key decides, never a live example input, so a direct
    # ``to_code`` renders the same packets whichever of them the caller still
    # holds.  Lacking an input source does not make a tensor kernel-owned: a
    # host-side view of an input inherits that input's runtime base.
    if not cute_tensor_base_is_aligned(env, tensor, required_alignment):
        return False
    strides = tensor.stride()
    if len(strides) != index_dims:
        return False

    # Without ``static_shapes`` a size or stride may be symbolic; the
    # tensor's bound signature records it modulo the packet width.
    lane_size = _specialized_int(env, tensor.shape[lane_dim])
    if lane_size is None:
        if not tensor_has_specialized_dim_multiple(env, tensor, lane_dim, vec_width):
            return False
    elif lane_size % vec_width:
        return False
    for dim, stride in enumerate(strides):
        stride_value = _specialized_int(env, stride)
        if dim == lane_dim:
            # A symbolic stride is 1 at binding only through inner dims of
            # size 1, and the innermost one's literal stride of 1 then fails
            # the packet anyway, so a symbolic lane stride is not proven.
            if stride_value != 1:
                return False
        elif stride_value is None:
            if not tensor_has_specialized_stride_multiple(env, tensor, dim, vec_width):
                return False
        elif stride_value * element_size % required_alignment:
            return False
    return True


def _persistent_vec_scope_safe(
    state: CodegenState,
    strategy: ReductionStrategy,
    expression: str,
) -> bool:
    """Whether ``expression`` is available outside a persistent V-loop.

    Persistent reductions wrap a complete root graph rather than a dedicated
    device-loop graph.  A vec transaction is spliced before their constexpr
    V-loop, so it may only reference kernel/global values or coordinates from
    an *outer* grid lane.  Definitions emitted in the root body itself, and
    setup definitions that depend on this reduction's synthetic lane, are not
    available there.
    """
    try:
        expr = ast.parse(expression, mode="eval").body
    except SyntaxError:
        return False
    reads = set(ReadWrites.from_ast(expr).reads)

    statement_stack = getattr(state.codegen, "statements_stack", None)
    if isinstance(statement_stack, list) and statement_stack:
        # The persistent wrapper is appended to ``hoist_parent_statements``.
        # Existing definitions in that exact list dominate it; every list
        # pushed after that point is a nested branch/loop body that will sit
        # below the wrapper.  Inspect all of those nested parent scopes, not
        # merely the current innermost list.
        grid = state.codegen.current_grid_state
        hoist_parent = getattr(grid, "hoist_parent_statements", None)
        try:
            hoist_parent_index = next(
                index
                for index, statements in enumerate(statement_stack)
                if statements is hoist_parent
            )
        except StopIteration:
            hoist_parent_index = -1
        locally_written = {
            name
            for statements in statement_stack[hoist_parent_index + 1 :]
            if isinstance(statements, list)
            for stmt in statements
            for name in ReadWrites.from_ast(stmt).writes
        }
        if reads & locally_written:
            return False

    grid = state.codegen.current_grid_state
    if grid is None:
        return False
    lane_var = getattr(strategy, "_synthetic_cute_lane_var", None)
    base_var = strategy.lane_context.base_index_var

    # A persistent wrapper is inserted according to ``lane_loops`` nesting.
    # Targets belonging to a deeper lane loop do not exist at its hoist site.
    # Earlier lane targets are outer scopes and remain available (for example
    # the row lane in a row-by-K reduction).
    persistent_depth = next(
        (
            depth
            for depth, (candidate, _extent) in enumerate(grid.lane_loops)
            if candidate == lane_var
        ),
        None,
    )
    if persistent_depth is None:
        return False

    # Resolve the exact lane nesting depth of every setup definition.  Merely
    # checking a setup statement's direct reads is insufficient: a seemingly
    # harmless alias can transitively read an inner lane (``b = a + 1`` where
    # ``a = inner_lane + 7``) and would then be referenced by the hoist before
    # either definition exists.  Unknown/fallback setup belongs to the
    # innermost scope, matching ``DeviceGridState.wrap_body`` conservatively.
    lane_scope_names: list[set[str]] = []
    for candidate, _extent in grid.lane_loops:
        names = {candidate}
        wrapper = grid.vec_lane_wrappers.get(candidate)
        if wrapper is not None:
            names.update((wrapper.vec_lane_var, wrapper.base_index_var))
        lane_scope_names.append(names)
    setup_name_depths: dict[str, int] = {}
    innermost_depth = len(grid.lane_loops) - 1
    for stmt in grid.lane_setup_statements:
        rw = ReadWrites.from_ast(stmt)
        stmt_reads = set(rw.reads)
        dependency_depths = [
            depth for depth, names in enumerate(lane_scope_names) if stmt_reads & names
        ]
        dependency_depths.extend(
            setup_name_depths[name] for name in stmt_reads if name in setup_name_depths
        )
        definition_depth = (
            max(dependency_depths) if dependency_depths else innermost_depth
        )
        for name in rw.writes:
            setup_name_depths[name] = definition_depth

    for depth, names in enumerate(lane_scope_names):
        if depth < persistent_depth:
            continue
        unavailable_names = set(names)
        if depth == persistent_depth and isinstance(base_var, str):
            # The wrapper defines its chunk base immediately before the
            # hoisted transaction; only its constexpr lane target is local to
            # the loop body.
            unavailable_names.discard(base_var)
        if reads & unavailable_names:
            return False
    if any(
        name in setup_name_depths and setup_name_depths[name] >= persistent_depth
        for name in reads
    ):
        return False

    # Device-loop induction variables are definitions owned by an enclosing
    # ``for`` node, rather than assignments in ``statements_stack``.  Treat
    # them as local: the persistent wrapper may be emitted outside that loop
    # when grid/lane bodies are reconstructed later.
    seen_loop_states: set[int] = set()
    for loop_states in state.codegen.active_device_loops.values():
        for loop_state in loop_states:
            if id(loop_state) in seen_loop_states:
                continue
            seen_loop_states.add(id(loop_state))
            for_node = getattr(loop_state, "for_node", None)
            if isinstance(for_node, ast.For):
                loop_writes = set(ReadWrites.from_ast(for_node.target).writes)
                if reads & loop_writes:
                    return False
    return True


def _cute_lane_strategy(state: CodegenState, block_id: int) -> object | None:
    """Return the live lane strategy, including persistent reductions.

    A persistent reduction contributes its synthetic lane wrapper to the
    current grid but is not itself pushed into ``active_device_loops``.  Look
    it up through the tile dispatcher when the active loop belongs only to the
    enclosing free-tile strategy.
    """
    loops = state.codegen.active_device_loops.get(block_id)
    if loops:
        return loops[-1].strategy
    env = CompileEnvironment.current()
    if env.block_sizes[block_id].reduction:
        from ..reduction_strategy import PersistentReductionStrategy

        strategy = state.device_function.tile_strategy.get_reduction_strategy(block_id)
        if isinstance(strategy, PersistentReductionStrategy):
            return strategy
    return None


def _cute_stack_tensor_resolution(
    state: CodegenState,
    tensor_like: torch.Tensor,
    subscript: list[object],
    ast_subscript: list[object] | tuple[object, ...],
    *,
    for_store: bool = False,
) -> CuteSubscriptResolution:
    """Resolve the coordinate and address block of each indexed member axis."""
    resolution = _cute_resolve_subscript(
        state,
        subscript,
        ast_subscript,
        tensor=tensor_like,
        inactive_slice_expr="None",
        inactive_singleton_slice_expr="0",
        for_store=for_store,
    )
    if "None" in resolution.index_exprs:
        raise exc.BackendUnsupported("cute", "inactive stack tensor load dimension")
    return resolution


def _cute_stack_tensor_offset_expr(
    state: CodegenState, tensor_like: torch.Tensor, index_exprs: Sequence[str]
) -> str:
    """The element offset of a stack-tensor access at `index_exprs`
    (the resolved coordinates of each member axis)."""
    env = CompileEnvironment.current()
    index_dtype = env.index_type()
    terms = []
    for dim, index in enumerate(index_exprs):
        stride_expr = state.device_function.tensor_stride(tensor_like, dim).name
        terms.append(f"({index_dtype}({index}) * {index_dtype}({stride_expr}))")
    return " + ".join(terms) if terms else "0"


def _cute_stack_tensor_mask_expr(
    state: CodegenState,
    tensor_like: torch.Tensor,
    dev_ptrs: torch.Tensor,
    subscript: list[object],
    extra_mask: ast.AST | None,
    *,
    for_store: bool = False,
) -> tuple[str | None, str | None]:
    terms = []
    tensor_mask = _cute_combined_mask(
        state,
        subscript,
        extra_mask,
        tensor=tensor_like,
        include_tensor_index_masks=False,
        for_store=for_store,
    )
    if tensor_mask is not None:
        terms.append(tensor_mask)
    stack_mask = _cute_combined_mask(
        state,
        [slice(None)] * dev_ptrs.ndim,
        None,
        tensor=dev_ptrs,
    )
    if stack_mask is not None and stack_mask not in terms:
        terms.append(stack_mask)
    mask = " and ".join(f"({term})" for term in terms) if terms else None
    return tensor_mask, mask


def _cute_stack_tensor_pointer_expr(
    target_dtype: str,
    dev_ptrs_ast: ast.AST,
    offset_expr: str,
) -> ast.AST:
    return expr_from_string(
        f"(cute.make_ptr({target_dtype}, cutlass.Int64({{base}}), "
        f"cute.AddressSpace.gmem) + ({offset_expr}))",
        base=dev_ptrs_ast,
    )


@dataclasses.dataclass(frozen=True)
class StackTensorAddress:
    """The address and mask of one stack-tensor (pointer table) access.

    ``hl.load`` / ``hl.store`` on ``(tensor_like, dev_ptrs)`` read the device
    pointer out of the table and offset it by ``tensor_like[subscript]``:
    ``pointer`` is ``cute.make_ptr(T, cutlass.Int64(<table entry>), gmem) +
    offset`` with ``T`` the ``target_dtype``, and ``mask`` the conjunction of
    ``tensor_like``'s and the table's bounds, None when both are complete.
    A store can walk broadcast member dimensions with ``loops``.
    Built in the order the load and store lowerings always used (offset, then
    mask), which fixes the numbering of the lifted ``tile_begin_N`` /
    ``mask_N`` names.
    """

    target_dtype: str
    pointer: ast.AST
    mask: str | None
    loops: _SliceLoops

    @classmethod
    def from_site(
        cls,
        state: CodegenState,
        tensor: tuple[torch.Tensor, torch.Tensor],
        subscript: list[object] | tuple[object, ...],
        ast_subscript: list[object] | tuple[object, ...],
        extra_mask: ast.AST | None,
        *,
        for_store: bool,
        raw_bool: bool = False,
    ) -> StackTensorAddress:
        stack_tensor_ast = state.ast_args[0]
        assert isinstance(stack_tensor_ast, tuple)
        assert len(stack_tensor_ast) == 2
        _tensor_like_ast, dev_ptrs_ast = stack_tensor_ast
        assert isinstance(dev_ptrs_ast, ast.AST)
        tensor_like, dev_ptrs = tensor
        resolution = _cute_stack_tensor_resolution(
            state, tensor_like, [*subscript], ast_subscript, for_store=for_store
        )
        index_exprs = resolution.index_exprs
        loops = (
            _store_slice_loops(state, tensor_like, resolution, index_exprs)
            if for_store
            else ()
        )
        offset_expr = _cute_stack_tensor_offset_expr(state, tensor_like, index_exprs)
        target_dtype = CompileEnvironment.current().backend.dtype_str(tensor_like.dtype)
        pointer = _cute_stack_tensor_pointer_expr(
            "cutlass.Uint8" if raw_bool else target_dtype, dev_ptrs_ast, offset_expr
        )
        mask_indices = _cute_resolve_full_slices(
            state,
            tensor_like,
            subscript,
            resolution.index_exprs,
            "store" if for_store else "load",
        )
        member_mask, mask = _cute_stack_tensor_mask_expr(
            state, tensor_like, dev_ptrs, mask_indices, extra_mask, for_store=for_store
        )
        if (
            not for_store
            and dev_ptrs.ndim == 2
            and state.fx_node is not None
            and (
                protect_numeric_coordinates(state)
                or any(
                    isinstance(index, torch.Tensor) and index.ndim == 0
                    for index in subscript
                )
            )
        ):
            # The store can follow a branch or loop which rebinds the
            # names in these expressions. Give the source site its own values.
            if table_mask_column_axis(state.fx_node) is not None:
                # A replay changes columns. Its member-index bound still
                # applies, but the current lane's explicit mask does not.
                member_mask = _cute_combined_mask(
                    state,
                    mask_indices,
                    None,
                    tensor=tensor_like,
                    include_tensor_index_masks=False,
                )
            offset = state.device_function.new_var("member_offset", dce=True)
            state.add_statement(statement_from_string(f"{offset} = {offset_expr}"))
            if member_mask is not None:
                bound = state.device_function.new_var("member_valid", dce=True)
                state.add_statement(statement_from_string(f"{bound} = {member_mask}"))
                member_mask = bound
            cute_codegen_state(state.codegen).table_load_coordinates[state.fx_node] = (
                offset,
                member_mask,
            )
        return cls(target_dtype, pointer, mask, loops)


def _cute_tile_loop_info(cg: GenerateAST, block_id: int) -> LoopDimInfo | None:
    """The bounds of the loop that the current tile of ``block_id`` walks."""
    loops = cg.active_device_loops.get(block_id)
    if not loops:
        return None
    return loops[-1].block_id_to_info.get(block_id)


def cute_tile_begins_at_zero_or_above(cg: GenerateAST, block_id: int) -> bool:
    """Whether the current tile of ``block_id`` begins at zero or at a literal
    above it.  ``hl.tile(-4, 4)`` begins below zero, and a begin that the
    trace holds as a symbol or that the kernel loads is not known."""
    info = _cute_tile_loop_info(cg, block_id)
    if info is None:
        return False
    if info.begin_expr is None:
        # A loop without an explicit begin starts at zero; a lifted begin
        # without a symbolic value is data dependent.
        return info.begin_var_name is None
    return isinstance(info.begin_expr, sympy.Integer) and int(info.begin_expr) >= 0


def cute_tile_ends_within(cg: GenerateAST, block_id: int, size: int) -> bool:
    """Whether the loop of the current tile of ``block_id`` ends at a number
    of the bind that is at most ``size``: no element of the tile lies behind
    a dim of ``size`` elements.  An end that the trace holds as a symbol or
    that the kernel computes is not known."""
    info = _cute_tile_loop_info(cg, block_id)
    return (
        info is not None
        and isinstance(info.end_expr, sympy.Integer)
        and int(info.end_expr) <= size
    )


def cute_shifted_tile_index_stays_in_its_type(
    cg: GenerateAST, index_node: object
) -> bool:
    """Whether no lane of the index tensor ``index_node`` computes can be
    negative, by how the index is built; asked inside the tile's loop.

    The form is closed: the index of a tile that begins at zero or at a
    literal above it, alone; or that index plus numbers of zero or more,
    where the tile's loop ends at a number of the bind and its last index
    plus the numbers fits the index type (``tile.index + width`` under static
    shapes).  Any other index is taken as able to hold a negative lane: a sum
    with a size that is a symbol, a sum that can wrap (``tile.index +
    2147483647``, a short index type), a difference, the index of a tile
    that begins below zero or at a value of the launch, and every index
    under an unsigned index type, which generated code may hold in the signed
    type of its width (``CUTLASS_RESPELLED_DTYPES``).
    """
    shifted = match_cute_shifted_tile_index(index_node)
    if shifted is None:
        return False
    env = CompileEnvironment.current()
    if not env.index_dtype.is_signed:
        return False
    block_id = _cute_tile_index_block_id(env, shifted[0])
    if block_id is None or not cute_tile_begins_at_zero_or_above(cg, block_id):
        return False
    shifts = shifted[1]
    if not shifts:
        return True
    if not all(type(shift) is int and shift >= 0 for shift in shifts):
        return False
    info = _cute_tile_loop_info(cg, block_id)
    if info is None or not isinstance(info.end_expr, sympy.Integer):
        return False
    last = int(info.end_expr) - 1 + sum(int(shift) for shift in shifts)
    return last <= torch.iinfo(env.index_dtype).max


def _cute_refuse_table_longer_than_destination(
    state: CodegenState,
    dev_ptrs: torch.Tensor,
    target: torch.Tensor,
    value_node: torch.fx.Node,
) -> None:
    """Refuse the loop over a pointer table of two dims where it runs past
    the destination's second dim.

    The loop stores entry ``[i, j]`` of the table at ``[i, j]`` of the
    destination and runs to the table's second extent.  Where the value has
    the dims of its selection one for one, that extent meets the
    destination's second, and a table extent of two or more that is the
    longer of the two is a shape that PyTorch refuses.  The loop's steps
    inside the destination's extent store inside it, and its later steps
    would store at indices that the dim does not have, behind the dim where
    its stride is not zero: a 1 x 2 table into ``[1, 1, 4]`` stores four
    elements inside and four behind.  Over a dim without elements the store
    stands under that dim's mask, which never holds, and stores nothing (a
    1 x 2 table into ``[1, 0, 4]``); the shapes are refused all the same.

    Judged where both extents are numbers of the trace and the binding's
    dispatch guards are in force
    (``CompileEnvironment.dispatch_guards_enforced``): such a number is then
    the size of every call.  An argument's extent is a number of the trace
    under static shapes and, under dynamic shapes, at a dim that a
    ``torch.compile`` graph keeps static (``HELION_STATIC_DIMS_ATTR``).
    Nothing else is judged, and the loop is written as it was
    (KNOWN_GAPS.md, cute-pointer-table-load-read-at-its-store): a size of
    the call, which an argument's extent is at every other dim under
    dynamic shapes; Inductor's render of a kernel into a graph with a
    symbolic size or stride, which is made without the guards
    (``inductor_call_facts``); a table extent that is not the longer; a
    table extent of one over a destination dim without elements, which
    PyTorch broadcasts and whose store stands under that dim's mask, which
    never holds; and a value of another rank than its selection, which
    ``hl.store`` aligns from the right.
    """
    table_extent, target_extent = dev_ptrs.shape[1], target.shape[1]
    if not (
        CompileEnvironment.current().dispatch_guards_enforced
        and isinstance(table_extent, int)
        and isinstance(target_extent, int)
        and table_extent > max(target_extent, 1)
    ):
        return
    assert state.fx_node is not None
    selection = SubscriptIndexing.node_shape(state.fx_node)
    if len(selection) != value_node.meta["val"].ndim:
        return
    raise exc.ShapeMismatch(
        f"pointer table dim 1 of extent {table_extent}",
        f"destination dim 1 of extent {target_extent}",
    )


def _cute_refuse_number_past_full_dim(
    coordinate: str, target: torch.Tensor, dim: int
) -> None:
    """Refuse the store of a load through a pointer table where a full dim
    of the destination takes a number at or past its extent.

    ``coordinate`` is the table's coordinate at the place of the full dim
    ``dim`` of ``target``, the table's and the destination's subscripts read
    by position.  Where that is a number (a number of the table's subscript,
    ``dev_ptrs[2]``, a negative one counted from the table's end; 0 for a
    table dim of one entry), the copy stored every element at that one index
    of the dim while it paired the two subscripts so, and at or past the
    dim's extent the dim has no such index.  The store now pairs its entries
    with the value's dims and gives such a dim its own index
    (``_codegen_cute_store_stack_load``); the refusal still takes the copies
    it took then.  Among them are shapes that PyTorch refuses (a member of
    two rows into one row) and some that it accepts (a member that
    ``dev_ptrs[1]`` selects copied into a part of the destination,
    ``out[:, 1:4, col]``, or through ``dev_ptrs[None, 1]`` into
    ``[1, 2, 8]``).  The refusal judges the number alone, and not which
    memory the store would then reach.  With a stride of zero every index
    of the dim is one memory (one row of an expanded tensor,
    ``torch.zeros(8).expand(3, 8)[1:2]``).

    Judged where the dim's extent is a number of the trace, of at least one
    element, and the binding's dispatch guards are in force
    (``CompileEnvironment.dispatch_guards_enforced``): such a number is then
    the size of every call.  An argument's extent is a number of the trace
    under static shapes and, under dynamic shapes, at a dim that a
    ``torch.compile`` graph keeps static (``HELION_STATIC_DIMS_ATTR``).
    Nothing else is judged (KNOWN_GAPS.md,
    cute-pointer-table-load-read-at-its-store): a number inside its dim; a
    destination whose stride at the dim is the number zero in
    the trace, of one row or of several (PyTorch refuses to write into
    several rows of one memory); a size of the call, which an argument's
    extent is at every other dim under dynamic shapes; Inductor's render of
    a kernel into a graph with a symbolic size or stride, which is made
    without the guards (``inductor_call_facts``); a destination dim without
    elements, whose mask never holds, so that the store under it stores
    nothing; and a coordinate that is no number (a tile, a part or a tensor
    of indices of the table).  A store under an ``extra_mask`` is judged
    like any other, whether or not the mask ever holds.
    """
    extent, stride = target.shape[dim], target.stride(dim)
    if (
        coordinate.isdecimal()
        and CompileEnvironment.current().dispatch_guards_enforced
        and isinstance(extent, int)
        and 0 < extent <= int(coordinate)
        and not (isinstance(stride, int) and stride == 0)
    ):
        raise exc.BackendUnsupported(
            "cute",
            f"a store of a load through a pointer table that gives dim {dim} "
            f"of the destination, of extent {extent}, the index {coordinate} "
            "of the table's subscript: the dim has no such index",
        )


def _require_independent_member_copy_axes(
    device_function: DeviceFunction, shape: Sequence[int | torch.SymInt]
) -> None:
    env = CompileEnvironment.current()
    axes: set[int] = set()
    for size in shape:
        block = env.get_block_id(size)
        if block is None or env.known_equal(size, 1):
            continue
        axis = env.canonical_block_id(block)
        if axis in axes:
            width = device_function.resolved_block_size(axis)
            if env.block_sizes[block].is_tile and isinstance(width, int) and width <= 1:
                continue
            raise exc.BackendUnsupported(
                "cute",
                "a copy of a selected pointer-table member requires independent "
                "coordinates for its non-singleton dimensions",
            )
        axes.add(axis)


def _cute_member_copy_broadcasts_to_destination(
    device_function: DeviceFunction,
    store_node: torch.fx.Node,
    load_node: torch.fx.Node,
    selected_ptr: object,
) -> bool:
    """Whether a selected member can broadcast onto the destination's axes."""
    if not isinstance(selected_ptr, torch.Tensor) or selected_ptr.ndim != 0:
        return False
    source_indices, destination_indices = load_node.args[1], store_node.args[1]
    if not isinstance(source_indices, (list, tuple)) or not isinstance(
        destination_indices, (list, tuple)
    ):
        return False
    # A part of a destination keeps the copy at the store
    # (``_codegen_cute_store_stack_load``), which writes the loaded value at
    # the part's own coordinates under the masks of their axes.
    if any(
        isinstance(index, slice) and index != slice(None)
        for index in destination_indices
    ):
        return False
    for index in (*source_indices, *destination_indices):
        if isinstance(index, slice) and any(
            end is not None and not isinstance(end, int)
            for end in (index.start, index.stop, index.step)
        ):
            return False
        if isinstance(index, torch.fx.Node) and isinstance(
            index.meta.get("val"), torch.Tensor
        ):
            return False
    selection = SubscriptIndexing.node_shape(store_node)
    value_shape = load_node.meta["val"].shape
    env = CompileEnvironment.current()
    excess = max(0, len(value_shape) - len(selection))
    if any(not env.known_equal(size, 1) for size in value_shape[:excess]) or any(
        not env.known_equal(src, 1) and not env.known_equal(dest, src)
        for dest, src in zip(reversed(selection), reversed(value_shape), strict=False)
    ):
        return False
    for shape in (value_shape, selection):
        _require_independent_member_copy_axes(device_function, shape)
    return True


def _table_copy_has_own_lanes(
    state: CodegenState,
    pointer_load: torch.fx.Node,
    pointers: torch.Tensor,
    destination: torch.Tensor,
    coordinates: Sequence[str],
    loaded: torch.Tensor,
) -> bool:
    """Whether the two table dimensions own independent, complete store axes."""
    site = pointer_load.meta.get(CUTE_SCALAR_LOAD_SITE_META)
    if (
        not isinstance(site, CuteScalarLoadSite)
        or site.output_dims is None
        or site.index_exprs != tuple(coordinates[:2])
    ):
        return False
    env = CompileEnvironment.current()
    assert state.fx_node is not None
    selected = SubscriptIndexing.node_shape(state.fx_node)
    if len(selected) != loaded.ndim or any(
        not env.known_equal(a, b) for a, b in zip(selected, loaded.shape, strict=True)
    ):
        return False
    # A gathered coordinate is a register name. Its tensor's logical lane,
    # rather than its spelled expression, can be the pointer table's column.
    slots = state.proxy_arg(1)
    assert isinstance(slots, (tuple, list))
    dims, blocks = _subscript_slot_dims(state, destination, slots)
    if len(dims) != len(selected):
        return False
    owners: set[int] = set()
    coordinates_in_use = set(coordinates[2:])
    for size, block in zip(dims[2:], blocks[2:], strict=True):
        if not env.known_equal(size, 1):
            if block is None:
                return False
            owners.add(env.canonical_block_id(block))
    for dim, owner in enumerate(site.output_dims):
        size = pointers.shape[dim]
        if not env.known_equal(size, destination.shape[dim]):
            return False
        if env.known_equal(size, 1):
            continue
        if owner is None or owner[1] is None:
            return False
        coordinate = site.index_exprs[dim]
        block = env.canonical_block_id(owner[1])
        if block in owners or coordinate in coordinates_in_use:
            return False
        owners.add(block)
        coordinates_in_use.add(coordinate)
        size = _cute_static_size(env, state.config, size)
        width = state.device_function.resolved_block_size(owner[1])
        if not isinstance(size, int) or not isinstance(width, int) or width < size:
            return False
    return True


def _codegen_cute_store_stack_load(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: tuple[object, ...] | list[object],
    ast_subscript: tuple[object, ...] | list[object],
    value: ast.AST,
    extra_mask: ast.AST | None,
    value_node: torch.fx.Node,
) -> ast.AST | None:
    if value_node.op != "call_function" or value_node.target is not load:
        return None
    stack_arg = value_node.args[0]
    if not isinstance(stack_arg, tuple) or len(stack_arg) != 2:
        return None
    ptr_node = stack_arg[1]
    if (
        not isinstance(ptr_node, torch.fx.Node)
        or ptr_node.op != "call_function"
        or ptr_node.target is not load
        or len(ptr_node.args) < 2
    ):
        return None
    dev_ptrs = (
        ptr_node.args[0].meta.get("val")
        if isinstance(ptr_node.args[0], torch.fx.Node)
        else None
    )
    ptr_subscript = ptr_node.args[1]
    if not isinstance(dev_ptrs, torch.Tensor) or not isinstance(
        ptr_subscript, (list, tuple)
    ):
        return None
    tensor_like_node = stack_arg[0]
    tensor_like = (
        tensor_like_node.meta.get("val")
        if isinstance(tensor_like_node, torch.fx.Node)
        else tensor_like_node
    )
    if not isinstance(tensor_like, torch.Tensor):
        return None

    # Selecting one table entry contributes no dimension to the loaded
    # member. A compatible copy writes its already loaded value at the
    # destination's own coordinates, broadcasting singleton source axes.
    assert state.fx_node is not None
    if _cute_member_copy_broadcasts_to_destination(
        state.device_function, state.fx_node, value_node, ptr_node.meta.get("val")
    ):
        return None

    if (
        dev_ptrs.ndim == 2
        and len(ptr_subscript) == 2
        and all(isinstance(idx, slice) and idx == slice(None) for idx in ptr_subscript)
        and serial_table_destination(subscript)
    ):
        stack_value_subscript = value_node.args[1]
        if not isinstance(stack_value_subscript, (list, tuple)):
            return None
        captured = cute_codegen_state(state.codegen).table_load_coordinates.get(
            value_node
        )
        member_mask = None
        if captured is not None:
            tensor_offset_expr, member_mask = captured
        else:
            proxy_indices = map_arg(stack_value_subscript, lambda arg: arg.meta["val"])
            ast_indices = map_arg(stack_value_subscript, lambda arg: state.env[arg])
            tensor_offset_expr = _cute_stack_tensor_offset_expr(
                state,
                tensor_like,
                _cute_stack_tensor_resolution(
                    state, tensor_like, [*proxy_indices], [*ast_indices]
                ).index_exprs,
            )
        resolution = _cute_resolve_subscript(
            state,
            [*subscript],
            ast_subscript,
            tensor=tensor,
            inactive_singleton_slice_expr="0",
            for_store=True,
        )
        target_index_exprs = resolution.index_exprs
        if len(target_index_exprs) != tensor.ndim:
            return None
        _cute_refuse_table_longer_than_destination(state, dev_ptrs, tensor, value_node)
        if captured is not None and _table_copy_has_own_lanes(
            state,
            ptr_node,
            dev_ptrs,
            tensor,
            target_index_exprs,
            value_node.meta["val"],
        ):
            # Each destination lane has already loaded its own table entry
            # and evaluated its own mask. Keep that value across the copy.
            return None
        first_stack_index = target_index_exprs[0]
        target_tail = target_index_exprs[2:]
        loop_var = state.device_function.new_var("stack_dim", dce=True)
        env = CompileEnvironment.current()
        index_dtype = env.index_type()
        dev_ptrs_name = state.device_function.tensor_arg(dev_ptrs).name
        tensor_name = state.device_function.tensor_arg(tensor).name
        target_dtype = env.backend.dtype_str(tensor.dtype)
        fn = state.device_function
        dev_ptr_offset = (
            f"{index_dtype}({first_stack_index}) * "
            f"{index_dtype}({fn.tensor_stride(dev_ptrs, 0).name}) + "
            f"{index_dtype}({loop_var}) * "
            f"{index_dtype}({fn.tensor_stride(dev_ptrs, 1).name})"
        )
        stack_ptr_expr = (
            f"(cute.make_ptr({target_dtype}, "
            f"cutlass.Int64(({dev_ptrs_name}.iterator + {dev_ptr_offset}).load()), "
            f"cute.AddressSpace.gmem) + ({tensor_offset_expr}))"
        )
        target_indices = [first_stack_index, loop_var, *target_tail]
        member_value = f"({stack_ptr_expr}).load()"
        column_masks = member_columns(state, value_node)
        if column_masks is not None:
            by_column = f"({column_masks}[{loop_var}] != cutlass.Uint8(0))"
            member_mask = (
                f"({member_mask}) and {by_column}" if member_mask else by_column
            )
        if member_mask is not None:
            member_value = f"{target_dtype}({member_value}) if {member_mask} else {target_dtype}(0)"
        mask_expr = _cute_resolved_store_mask(
            state, tensor, subscript, target_indices, extra_mask
        )
        loops = _store_slice_loops(state, tensor, resolution, target_indices)
        store_expr = _cute_scalar_store_expr(tensor_name, target_indices, member_value)
        if mask_expr is None:
            body = f"    {store_expr}"
        else:
            body = f"    if {mask_expr}:\n        {store_expr}"
        copy = statement_from_string(
            f"for {loop_var} in range({fn.tensor_size(dev_ptrs, 1).name}):\n{body}"
        )
        state.add_statement(_wrap_slice_loops(loops, copy))
        return ast.Constant(value=None)

    ptr_subscript_proxy = map_arg(ptr_subscript, lambda arg: arg.meta["val"])
    ptr_subscript_ast = map_arg(ptr_subscript, lambda arg: state.env[arg])
    ptr_index_exprs = _cute_index_exprs(
        state,
        [*ptr_subscript_proxy],
        [*ptr_subscript_ast],
        tensor=dev_ptrs,
        inactive_slice_expr="None",
        inactive_singleton_slice_expr="0",
    )
    if "None" in ptr_index_exprs:
        return None

    resolution = _cute_resolve_subscript(
        state,
        [*subscript],
        ast_subscript,
        tensor=tensor,
        inactive_singleton_slice_expr="0",
        for_store=True,
    )
    target_index_exprs = resolution.index_exprs
    # An inserted axis of the destination's subscript is no dim of the
    # destination and takes no coordinate: the subscript's entries are then
    # not the destination's coordinates one for one, and the code below,
    # which reads them by position, has no place for it.
    if len(subscript) != len(target_index_exprs):
        raise exc.BackendUnsupported(
            "cute",
            "an inserted axis (None) in the destination's subscript of a store "
            "of a load through a pointer table",
        )
    # The table's coordinates against the destination's full dims, the two
    # subscripts read by position, as the copy was lowered before it paired
    # the store's entries with the value's dims below: a number there at or
    # past the dim's extent is refused (``_cute_refuse_number_past_full_dim``).
    full_dims = [
        dim
        for dim, idx in enumerate(subscript)
        if isinstance(idx, slice) and idx == slice(None)
    ]
    for dim, coordinate in zip(full_dims, ptr_index_exprs, strict=False):
        _cute_refuse_number_past_full_dim(coordinate, tensor, dim)

    # The loaded value's leading dims are the pointers', made by the entries
    # of the subscript that loads them (``value_dim_positions``: a scalar
    # makes no dim, a new axis a unit dim that is none of the table's, an
    # index tensor its own).  The dims of the stored region are made by the
    # store's entries in the same way, and stand against the value's dims
    # from the right, as the value broadcasts into the region.  A ``:`` of
    # the store that stands against pointers taken in the table's own order
    # from its first (the whole dim, a tile, a range from 0) takes the
    # table's coordinate along that dim, which is the pointer's position in
    # the value.  Any other ``:`` keeps the coordinate of its own block: one
    # against a new axis's unit dim, one against a dim of the stacked
    # tensors, and one along which the value broadcasts (ahead of the
    # value's dims, or against a dim of one pointer).
    from ..device_ir_analysis import enclosing_graph_fixed_value

    env = CompileEnvironment.current()
    graphs = state.device_function.graph_infos()
    pointer_positions = value_dim_positions(ptr_subscript_proxy)
    table_dims = indexed_dims(dev_ptrs.ndim, [*ptr_subscript_proxy])
    loaded = value_node.meta.get("val")
    if not isinstance(loaded, torch.Tensor):
        return None
    region = value_dim_positions(subscript)
    broadcast_dims = len(region) - loaded.ndim
    rewritten_index_exprs = list(target_index_exprs)
    table_positions: set[int] = set()
    for number, position in enumerate(region):
        idx = subscript[position]
        if not (isinstance(idx, slice) and idx == slice(None)):
            continue
        value_dim = number - broadcast_dims
        if not 0 <= value_dim < len(pointer_positions):
            continue
        pointer_position = pointer_positions[value_dim]
        entry = ptr_subscript_proxy[pointer_position]
        if entry is None:
            continue
        if env.known_equal(loaded.shape[value_dim], 1):
            # One pointer along this dim (a table of one, a slice of one
            # element): the value broadcasts along the ``:``, or the ``:``
            # has that one element.  The table's coordinate there is the
            # pointer's number, no row of the target.
            continue
        if isinstance(entry, slice):
            in_order = (entry.start is None or env.known_equal(entry.start, 0)) and (
                entry.step is None or env.known_equal(entry.step, 1)
            )
        elif isinstance(entry, torch.Tensor):
            # A range made in an enclosing loop reaches this graph as a
            # placeholder: the question is asked of the node it stands for.
            # A tile's index is the range of its dim, so ``tile.index + 0``
            # and a copy of the index name the tile's own pointers, as the
            # tile does.
            in_order = _cute_affine_arange(
                ptr_subscript[pointer_position],
                resolve=lambda node: enclosing_graph_fixed_value(graphs, node),
                tile_index=True,
            ) == (0, 1)
        else:
            in_order = is_block_size_index(entry)
        table_dim = table_dims[pointer_position]
        if table_dim is None or not in_order:
            # The pointers of a slice that begins behind the table's first or
            # skips some, and those that an index tensor names: the table's
            # coordinate there is the pointer's number in the table, no
            # position of the value.
            raise exc.BackendUnsupported(
                "cute",
                "a store of a stack-tensor load through a ':' along pointers "
                "that a shifted or stepped slice of the pointer table, or an "
                "index tensor that is no range from 0, selects; store through "
                "the table's tile or its whole dim",
            )
        rewritten_index_exprs[position] = ptr_index_exprs[table_dim]
        table_positions.add(position)

    tensor_name = state.device_function.tensor_arg(tensor).name
    backend = CompileEnvironment.current().backend
    target_dtype = backend.dtype_str(tensor.dtype)
    value = expr_from_string(
        backend.ast_to_dtype_expr("{value}", target_dtype),
        value=value,
    )
    assert isinstance(value, ast.expr)
    mask_expr = _cute_resolved_store_mask(
        state, tensor, subscript, rewritten_index_exprs, extra_mask
    )
    # Keep the coordinates that selected the pointers, even when their
    # spelling matches the original slice lane. Only the member's slices
    # can be walked without selecting another pointer.
    member = CuteSubscriptResolution(
        tuple(dim for dim in resolution.dims if dim.pos not in table_positions)
    )
    loops = _store_slice_loops(state, tensor, member, rewritten_index_exprs)
    if any(
        isinstance(idx, slice)
        and idx == slice(None)
        and index_expr != "0"
        and rewritten_index_exprs.count(index_expr) > 1
        for idx, index_expr in zip(subscript, rewritten_index_exprs, strict=True)
    ):
        raise exc.BackendUnsupported(
            "cute",
            "a store of a stack-tensor load whose ':' entries take one "
            "coordinate (two dims of one size)",
        )
    store_expr = expr_from_string(
        _cute_scalar_store_expr(tensor_name, rewritten_index_exprs, "{value}"),
        value=value,
    )
    return _cute_guarded_store(state, store_expr, mask_expr, loops)


def _cute_affine_range_block_id(state: CodegenState, affine: object) -> int | None:
    from .indexing import CuteAffineRangeIndex

    if not isinstance(affine, CuteAffineRangeIndex):
        return None
    env = CompileEnvironment.current()
    base_meta = getattr(affine.base, "meta", {})
    base_val = base_meta.get("val") if isinstance(base_meta, dict) else None
    block_id = env.resolve_block_id(base_val) if base_val is not None else None
    if block_id is None:
        codegen = base_meta.get("codegen") if isinstance(base_meta, dict) else None
        if isinstance(codegen, ast.Name) and codegen.id.startswith("_BLOCK_SIZE_"):
            with contextlib.suppress(ValueError):
                block_id = int(codegen.id.removeprefix("_BLOCK_SIZE_"))
    if block_id is None:
        return None
    if state.fx_node is not None:
        return env.resolve_codegen_block_id(
            block_id, state.codegen, state.fx_node.graph
        )
    return block_id


def _cute_affine_range_expr(
    state: CodegenState,
    affine: object,
    lane_var: str,
    *,
    dtype: torch.dtype | None = None,
) -> str | None:
    from .indexing import CuteAffineRangeIndex

    if not isinstance(affine, CuteAffineRangeIndex):
        return None
    if affine.step != 1 or affine.factor <= 0:
        return None
    block_id = _cute_affine_range_block_id(state, affine)
    if block_id is None:
        return None
    index_var = _cute_active_index_var(state, block_id)
    if index_var is None:
        return None
    expr = f"({affine.factor}) * ({index_var}) + cutlass.Int32({lane_var})"
    if dtype is not None:
        expr = cute_cast_text(
            expr, CompileEnvironment.current().backend.dtype_str(dtype)
        )
    return expr


def _is_masked_load(node: torch.fx.Node) -> bool:
    """Whether the load ``node`` has an ``extra_mask`` and reads zero where it is unset."""
    return len(node.args) > 2 and node.args[2] is not None


def _store_can_read_the_source(
    state: CodegenState, load_node: torch.fx.Node, store_node: torch.fx.Node
) -> bool:
    """Whether the store of a loaded value finds the loaded elements when it reads
    the source itself: no mask chose among them, and neither the store nor what
    stands between the two writes the source."""
    from .view_ops import _tensor_written_until

    return not _is_masked_load(load_node) and not _tensor_written_until(
        state.codegen, load_node, store_node
    )


def _codegen_cute_affine_range_store(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    ast_subscript: list[object] | tuple[object, ...],
    value: object,
    extra_mask: ast.AST | None,
    value_node: torch.fx.Node | None = None,
) -> ast.AST | None:
    from ..ast_extension import create
    from .indexing import CuteAffineRangeIndex
    from .view_ops import _tensor_written_until

    affine_positions = [
        (pos, idx)
        for pos, idx in enumerate(ast_subscript)
        if isinstance(idx, CuteAffineRangeIndex)
    ]
    if len(affine_positions) != 1 or len(subscript) != 1 or extra_mask is not None:
        return None
    _pos, affine = affine_positions[0]
    block_id = _cute_affine_range_block_id(state, affine)
    if block_id is None:
        return None

    lane_var = state.device_function.new_var("affine_lane", dce=True)
    env = CompileEnvironment.current()
    # The positions of the store and of its source are coordinates, of the
    # coordinate type whatever the iota's dtype: at least 32 bits wide
    # (``CuteBackend.tile_index_dtype``).
    index_dtype = env.backend.tile_index_dtype(env.index_dtype)
    index_expr = _cute_affine_range_expr(state, affine, lane_var, dtype=index_dtype)
    if index_expr is None:
        return None
    backend = env.backend
    # What a thread does for each of its elements, one loop for each statement.
    body: list[str] = []
    if (
        value_node is not None
        and value_node.op == "call_function"
        and value_node.target is load
    ):
        source_tensor_node = value_node.args[0]
        if not isinstance(source_tensor_node, torch.fx.Node):
            return None
        source_tensor = source_tensor_node.meta.get("val")
        if not isinstance(source_tensor, torch.Tensor):
            return None
        source_subscript = value_node.args[1]
        if (
            not isinstance(source_subscript, (list, tuple))
            or len(source_subscript) != 1
        ):
            return None
        source_subscript_args = tuple(cast("Any", source_subscript))
        ast_source_subscript = list(
            map_arg(source_subscript_args, lambda arg: state.env[arg])
        )
        (source_affine,) = ast_source_subscript
        if not isinstance(source_affine, CuteAffineRangeIndex):
            return None
        if source_affine.factor != affine.factor:
            return None
        source_index_expr = _cute_affine_range_expr(
            state, source_affine, lane_var, dtype=index_dtype
        )
        if source_index_expr is None:
            return None
        source_name = state.device_function.tensor_arg(source_tensor).name
        value_expr = f"{source_name}[{source_index_expr}]"
        storage_dtype = (
            "cutlass.Uint8"
            if source_tensor.dtype is torch.bool
            else backend.dtype_str(source_tensor.dtype)
        )
        assert state.fx_node is not None
        if _tensor_written_until(state.codegen, value_node, state.fx_node):
            # The thread may store an element that it has yet to read: it reads all of
            # its elements first.
            held = state.device_function.new_var("affine_held", dce=False)
            declaration = statement_from_string(
                f"{held} = cute.make_rmem_tensor(({affine.factor},), {storage_dtype})"
            )
            grid = state.codegen.current_grid_state
            if grid is None or grid.hoist_parent_statements is None:
                state.add_statement(declaration)
            else:
                # Not in the body, where each loop over a thread's lanes would repeat it
                # along with all that reads it.
                grid.hoist_parent_statements.append(declaration)
            body.append(f"{held}[{lane_var}] = {storage_dtype}({value_expr})")
            value_expr = f"{held}[{lane_var}]"
        if source_tensor.dtype is torch.bool:
            value_expr = f"({value_expr} != cutlass.Uint8(0))"
    elif isinstance(value, CuteAffineRangeIndex):
        value_expr = _cute_affine_range_expr(state, value, lane_var, dtype=value.dtype)
        if value_expr is None:
            return None
    elif isinstance(value, ast.AST):
        # Every row lane stores this thread's one value: only a constant
        # tile is the same at all of them.
        value_val = None if value_node is None else value_node.meta.get("val")
        if (
            isinstance(value_val, torch.Tensor)
            and value_val.ndim > 0
            and value_node is not None
            and value_node.target is not full
        ):
            return None
        value_expr = ast.unparse(value)
    elif isinstance(value, (int, float, bool)):
        value_expr = repr(value)
    else:
        return None

    target_dtype = backend.dtype_str(tensor.dtype)
    value_expr = backend.ast_to_dtype_expr(value_expr, target_dtype)
    tensor_name = state.device_function.tensor_arg(tensor).name
    store_expr = (
        f"{tensor_name}.__setitem__({_cute_index_tuple([index_expr])}, {value_expr})"
    )
    mask_var = _cute_active_mask_var(state, block_id)
    if mask_var is not None and not body:
        store_expr = f"{store_expr} if {mask_var} else None"
    body.append(store_expr)
    loops = [
        create(
            ast.For,
            target=create(ast.Name, id=lane_var, ctx=ast.Store()),
            iter=expr_from_string(f"range({affine.factor})"),
            body=[statement_from_string(statement)],
            orelse=[],
            type_comment=None,
        )
        for statement in body
    ]
    if len(loops) == 1:
        return _cute_under_masks(state, loops[0])
    # One statement, which a loop over the lanes of the thread repeats as a whole.
    return _cute_under_masks(
        state,
        create(
            ast.If, test=expr_from_string(mask_var or "True"), body=loops, orelse=[]
        ),
    )


def _cute_reread_moved_reshape(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    value_node: torch.fx.Node,
) -> ast.AST | None:
    """A moved reshape's value (``is_cute_thread_moving_reshape_value``) at
    the slot this thread stores, re-read from the loads its shape chain
    bottoms out in (``shape_chain_rereader``): each thread fetches the element
    its slot names instead of storing the one it holds.  None unless every
    value dim is addressed by its own block of the value's extent and every
    leaf is a re-readable load.
    """
    from .cute_reshape import _flat_index_from_coords
    from .cute_reshape import _get_block_local_coord
    from .cute_reshape import _get_tile_shape
    from .cute_reshape import _subscript_slot_dims
    from .cute_reshape import resolve_cute_shape_chain_value_at
    from .view_ops import record_rereads
    from .view_ops import shape_chain_rereader

    value = value_node.meta.get("val")
    cg = state.codegen
    if not isinstance(value, torch.Tensor) or not _cute_reread_extents_exact(
        cg, value_node
    ):
        return None
    df = cg.device_function
    shape = _get_tile_shape(value, CompileEnvironment.current(), df.config)
    _, slot_block_ids = _subscript_slot_dims(state, tensor, subscript)
    if len(shape) > len(slot_block_ids):
        return None
    # A store value is right-aligned to its slot dims.
    coords: list[str] = []
    used: set[int] = set()
    for extent, block_id in zip(
        shape, slot_block_ids[len(slot_block_ids) - len(shape) :], strict=True
    ):
        if extent == 1:
            coords.append("cutlass.Int32(0)")
            continue
        if block_id is None or block_id in used:
            return None
        local = _get_block_local_coord(cg, block_id)
        if local is None or df.resolved_block_size(block_id) != extent:
            return None
        used.add(block_id)
        coords.append(local)
    loads: set[torch.fx.Node] = set()
    result = resolve_cute_shape_chain_value_at(
        state,
        value_node,
        _flat_index_from_coords(coords, shape),
        leaf_resolver=shape_chain_rereader(loads, split_pair=False),
    )
    if result is not None:
        record_rereads(cg, *loads)
    return result


def _cute_reread_extents_exact(cg: GenerateAST, value_node: torch.fx.Node) -> bool:
    """Whether the re-read's index math (the flat position of the slot, split
    up again through the shape chain to its loads) reads every dim at its
    true size.

    A tile dim is positional within its block.  Any other dim is laid out at
    a size fixed at compile time, which must be its real one: a full slice
    at its reduction block's extent, a padded power of two of a smaller slice
    splitting the flat position up wrongly; and no runtime size, which a
    dynamic-shape kernel reused at another size would not see (sizes fixed
    by ``hl.specialize`` or the config are fine).
    """
    from .cute_reshape import _CHAIN_PROOF_VIEW_TARGETS
    from .view_ops import _CAST_TARGETS

    env = CompileEnvironment.current()
    config = cg.device_function.config
    pending = [value_node]
    seen: set[torch.fx.Node] = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor):
            return False
        for size in value.shape:
            block_id = env.get_block_id(size)
            if block_id is not None and env.block_sizes[block_id].is_tile:
                continue
            logical = size if block_id is None else env.block_sizes[block_id].size
            static = _cute_static_size(env, config, logical)
            if static is None or (
                block_id is not None
                and env.block_sizes[block_id].from_config(config) != static
            ):
                return False
        if node.op != "call_function" or node.target is load:
            continue
        if node.target is torch.ops.aten.stack.default:
            sources = node.args[0]
        elif (
            node.target in _CHAIN_PROOF_VIEW_TARGETS
            or node.target in _CAST_TARGETS
            or node.target is torch.ops.aten.clone.default
        ):
            sources = node.args[:1]
        else:
            continue
        if not isinstance(sources, (list, tuple)):
            return False
        pending.extend(
            source for source in sources if isinstance(source, torch.fx.Node)
        )
    return True


def _cute_static_size(
    env: CompileEnvironment, config: Config, size: object
) -> int | None:
    """``size`` once ``hl.specialize`` values and the config's block sizes are
    substituted, or None if a runtime size remains."""
    if isinstance(size, int):
        return size
    if not isinstance(size, torch.SymInt) or (expr := _symint_expr(size)) is None:
        return None
    return _resolve_tile_extent(env.specialize_expr(expr), env, config)


def _codegen_cute_affine_reshape_store(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    ast_subscript: list[object] | tuple[object, ...],
    extra_mask: ast.AST | None,
    value_node: torch.fx.Node | None,
) -> ast.AST | None:
    """Lower a 2-D affine-row store fed by a reshape/stack chain.

    Handles ``out[(begin*K):(begin*K + block*K), tile_n] = reshaped`` where the
    leading index is a ``CuteAffineRangeIndex`` (factor ``K``) over the m-tile,
    the trailing index is the n-tile, and the value is a row-major shape chain
    (e.g. ``stack([a, b], dim=1).reshape(block*K, block_n)``).

    Each m-tile thread owns row ``m_local`` of the source; the reshaped tensor
    has ``K`` rows per source row, so the thread loops ``s in range(K)`` and
    writes the value resolved at flat index ``(K*m_local + s)*block_n + n_local``
    to output row ``K*m_global + s``, column ``n_global``.
    """
    from ..ast_extension import create
    from ..generate_ast import GenerateAST
    from .cute_reshape import _get_block_local_coord
    from .cute_reshape import resolve_cute_shape_chain_value_at
    from .indexing import CuteAffineRangeIndex
    from .indexing import is_cute_shape_chain_target

    if (
        tensor.ndim != 2
        or len(subscript) != 2
        or len(ast_subscript) != 2
        or extra_mask is not None
        or value_node is None
        or not isinstance(state.codegen, GenerateAST)
    ):
        return None
    affine = ast_subscript[0]
    if not isinstance(affine, CuteAffineRangeIndex):
        return None
    if affine.step != 1 or affine.factor <= 0:
        return None
    n_index = subscript[1]
    if not isinstance(n_index, torch.SymInt):
        return None
    env = CompileEnvironment.current()
    block_id_n = env.get_block_id(n_index)
    if block_id_n is None:
        return None
    block_id_m = _cute_affine_range_block_id(state, affine)
    if block_id_m is None:
        return None

    if value_node.op != "call_function" or not is_cute_shape_chain_target(
        value_node.target
    ):
        return None
    value_val = value_node.meta.get("val")
    if not isinstance(value_val, torch.Tensor) or value_val.ndim != 2:
        return None

    m_global = _cute_active_index_var(state, block_id_m)
    n_global = _cute_active_index_var(state, block_id_n)
    if m_global is None or n_global is None:
        return None
    m_local = _get_block_local_coord(state.codegen, block_id_m)
    n_local = _get_block_local_coord(state.codegen, block_id_n)
    if m_local is None or n_local is None:
        return None
    block_n = state.device_function.resolved_block_size(block_id_n)
    if not isinstance(block_n, int):
        return None
    # The store walks the n tile.  A scalar of that block is one column
    # (``block_scalar_origin``): it is the tile only where this config gives
    # the tile one element and the scalar names it.
    if not is_block_size_index(n_index) and not (
        block_n == 1 and unit_tile_scalar_origin(n_index) is not None
    ):
        return None

    factor = affine.factor
    # Each lane resolves the chain at its own row; only a stack may select by
    # the lane, every leaf must be read where this thread holds it.
    if is_cute_thread_moving_reshape_value(
        state.codegen, value_node
    ) and not cute_affine_rows_keep_thread_elements(
        state, value_node, block_id_m, factor, block_id_n
    ):
        return None
    lane_var = state.device_function.new_var("affine_lane", dce=True)
    row_local = f"cutlass.Int32({factor}) * ({m_local}) + cutlass.Int32({lane_var})"
    flat_index = (
        f"(({row_local}) * cutlass.Int32({block_n})) + ({n_local})"
        if block_n != 1
        else f"({row_local}) + ({n_local})"
    )
    value_ast = resolve_cute_shape_chain_value_at(state, value_node, flat_index)
    if value_ast is None:
        return None

    backend = env.backend
    # The row and the column are coordinates, of the coordinate type whatever
    # the iota's dtype: at least 32 bits wide (``CuteBackend.tile_index_dtype``).
    index_dtype = env.index_type()
    target_dtype = backend.dtype_str(tensor.dtype)
    value_expr = backend.ast_to_dtype_expr(ast.unparse(value_ast), target_dtype)

    # Bind the resolved (possibly select-based) value to a variable so the CuTe
    # DSL sees the stack `ifexp` as its own assignment rather than nested inside
    # the `.store(...)` call / masked store ternary.
    value_var = state.device_function.new_var("affine_value", dce=True)

    row_index = (
        f"{index_dtype}(cutlass.Int32({factor}) * ({m_global}) "
        f"+ cutlass.Int32({lane_var}))"
    )
    col_index = f"{index_dtype}({n_global})"
    tensor_name = state.device_function.tensor_arg(tensor).name
    store_expr = _cute_scalar_store_expr(tensor_name, [row_index, col_index], value_var)

    store_stmt: ast.stmt = create(ast.Expr, value=expr_from_string(store_expr))
    mask_parts = [
        mask
        for mask in (
            _cute_active_mask_var(state, block_id_m),
            _cute_active_mask_var(state, block_id_n),
        )
        if mask is not None
    ]
    if mask_parts:
        # Use a guard statement (not a ternary) so the CuTe DSL accepts the
        # device-value mask condition.
        mask_ast = expr_from_string(" and ".join(mask_parts))
        assert isinstance(mask_ast, ast.expr)
        store_stmt = ast.fix_missing_locations(
            ast.If(test=mask_ast, body=[store_stmt], orelse=[])
        )

    return _cute_under_masks(
        state,
        create(
            ast.For,
            target=create(ast.Name, id=lane_var, ctx=ast.Store()),
            iter=expr_from_string(f"range({factor})"),
            body=[
                statement_from_string(f"{value_var} = {value_expr}"),
                store_stmt,
            ],
            orelse=[],
            type_comment=None,
        ),
    )


def _cute_load_only_feeds_stores(
    state: CodegenState, store_predicate: Callable[[torch.fx.Node], bool]
) -> bool:
    """Every user of the load is an unmasked ``store`` of the loaded value whose
    site also satisfies ``store_predicate`` (the per-path subscript check)."""

    def compatible_store_user(user: torch.fx.Node) -> bool:
        if (
            user.op != "call_function"
            or user.target is not store
            or len(user.args) < 4
            or user.args[2] is not state.fx_node
            or user.args[3] is not None
        ):
            return False
        return store_predicate(user)

    return (
        state.fx_node is not None
        and len(state.fx_node.users) > 0
        and all(compatible_store_user(user) for user in state.fx_node.users)
    )


def _is_cute_affine_range_load_for_store(
    state: CodegenState,
    subscript: list[object] | tuple[object, ...],
    ast_subscript: list[object] | tuple[object, ...],
) -> bool:
    """Whether ``_codegen_cute_affine_range_store`` copies the loaded range of a tile
    at every store of it, and the load needs no value.

    Each thread copies several elements, which no one value stands for.  So a copy
    whose load a mask or a store behind it sets apart from the source is refused."""
    from .indexing import CuteAffineRangeIndex
    from .indexing import match_cute_affine_range_iota
    from .view_ops import _tensor_written_until

    def stores_affine_range(user: torch.fx.Node) -> bool:
        store_subscript = user.args[1]
        return (
            isinstance(store_subscript, (list, tuple))
            and len(store_subscript) == 1
            and isinstance(store_subscript[0], torch.fx.Node)
            and match_cute_affine_range_iota(store_subscript[0]) is not None
        )

    if not (
        _cute_load_only_feeds_stores(state, stores_affine_range)
        and len(subscript) == 1
        and len(ast_subscript) == 1
        and isinstance(ast_subscript[0], CuteAffineRangeIndex)
    ):
        return False
    load_node = state.fx_node
    assert load_node is not None
    if _is_masked_load(load_node):
        raise exc.BackendUnsupported(
            "cute", "an extra_mask on the load of an hl.arange() range of a tile"
        )
    if any(
        _tensor_written_until(state.codegen, load_node, user, store_counts=False)
        for user in load_node.users
    ):
        raise exc.BackendUnsupported(
            "cute",
            "a copy along an hl.arange() range of a tile whose source may be written "
            "between the load and the store",
        )
    return True


def _cute_positive_1d_slice_bounds(
    tensor: torch.Tensor, index: object
) -> tuple[int, int, int, int] | None:
    if not isinstance(index, slice) or index == slice(None):
        return None
    with contextlib.suppress(TypeError):
        dim_size = int(tensor.shape[0])
        start, stop, step = index.indices(dim_size)
        if step <= 0:
            return None
        length = max(0, (stop - start + step - 1) // step)
        return start, stop, step, length
    return None


def _is_cute_strided_slice_load_for_store(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
) -> bool:
    """Whether ``_codegen_cute_strided_slice_store`` copies the loaded slice at every
    store of it, and the load needs no value.

    It has the answer from the same arguments, those of the nodes: a bound that a node
    computes is no number there, whatever its value.  The bounds are asked for last,
    where all else holds: ``_cute_positive_1d_slice_bounds`` compiles the program for
    the one size that a dynamic tensor has now.
    """
    load_node = state.fx_node
    if load_node is None or tensor.ndim != 1 or len(subscript) != 1:
        return False
    source_subscript = load_node.args[1]
    assert isinstance(source_subscript, (list, tuple))
    if not isinstance(source_subscript[0], slice):
        return False
    slices: list[tuple[torch.Tensor, object]] = [(tensor, source_subscript[0])]

    def stores_a_slice(user: torch.fx.Node) -> bool:
        target_node = user.args[0]
        if not isinstance(target_node, torch.fx.Node):
            return False
        target_tensor = target_node.meta.get("val")
        if not isinstance(target_tensor, torch.Tensor) or target_tensor.ndim != 1:
            return False
        store_subscript = user.args[1]
        if (
            not isinstance(store_subscript, (list, tuple))
            or len(store_subscript) != 1
            or not isinstance(store_subscript[0], slice)
        ):
            return False
        slices.append((target_tensor, store_subscript[0]))
        return _store_can_read_the_source(state, load_node, user)

    if not _cute_load_only_feeds_stores(state, stores_a_slice):
        return False
    lengths = set()
    for sliced, index in slices:
        bounds = _cute_positive_1d_slice_bounds(sliced, index)
        if bounds is None:
            return False
        lengths.add(bounds[3])
    return len(lengths) == 1


def _codegen_cute_strided_slice_store(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    value: object,
    extra_mask: ast.AST | None,
    value_node: torch.fx.Node | None = None,
) -> ast.AST | None:
    from ..ast_extension import create

    if tensor.ndim != 1 or len(subscript) != 1 or extra_mask is not None:
        return None
    target_bounds = _cute_positive_1d_slice_bounds(tensor, subscript[0])
    if target_bounds is None:
        return None
    target_start, _target_stop, target_step, target_length = target_bounds

    env = CompileEnvironment.current()
    backend = env.backend
    index_dtype = env.index_type()
    loop_var = state.device_function.new_var("slice_idx", dce=True)
    target_index = f"{index_dtype}({target_start} + {loop_var} * {target_step})"
    # The position of the lane that holds the value along its row, for a top-1.
    holding_lane: str | None = None

    if (
        value_node is not None
        and value_node.op == "call_function"
        and value_node.target is load
    ):
        source_tensor_node = value_node.args[0]
        if not isinstance(source_tensor_node, torch.fx.Node):
            return None
        source_tensor = source_tensor_node.meta.get("val")
        if not isinstance(source_tensor, torch.Tensor) or source_tensor.ndim != 1:
            return None
        source_subscript = value_node.args[1]
        if (
            not isinstance(source_subscript, (list, tuple))
            or len(source_subscript) != 1
            or not isinstance(source_subscript[0], slice)
            or state.fx_node is None
            or not _store_can_read_the_source(state, value_node, state.fx_node)
        ):
            return None
        source_bounds = _cute_positive_1d_slice_bounds(
            source_tensor, source_subscript[0]
        )
        if source_bounds is None:
            return None
        source_start, _source_stop, source_step, source_length = source_bounds
        if source_length != target_length:
            return None
        source_index = f"{index_dtype}({source_start} + {loop_var} * {source_step})"
        source_name = state.device_function.tensor_arg(source_tensor).name
        value_expr = f"{source_name}[{source_index}]"
        if source_tensor.dtype is torch.bool:
            value_expr = f"({value_expr} != cutlass.Uint8(0))"
    elif isinstance(value, ast.AST):
        # The loop writes the one per-thread value to every slot, so only a
        # value with a single element is broadcast here; a tile value
        # (``out[0:16:2] = x[:] * 2``) takes the generic store, which pairs
        # slot ``j`` with the value's element ``j``.
        value_proxy = value_node.meta.get("val") if value_node is not None else None
        if isinstance(value_proxy, torch.Tensor) and not all(
            env.known_equal(size, 1) for size in value_proxy.shape
        ):
            return None
        if (topk := _cute_topk_output(value_node)) is not None:
            # The others would write over it.  (None if every lane holds the element.)
            holding_lane = topk.all_input_nodes[0].meta.get("cute_topk_lane_expr")
        value_expr = ast.unparse(value)
    elif isinstance(value, (int, float, bool)):
        value_expr = repr(value)
    else:
        return None

    target_name = state.device_function.tensor_arg(tensor).name
    target_dtype = backend.dtype_str(tensor.dtype)
    value_expr = backend.ast_to_dtype_expr(value_expr, target_dtype)
    store_expr = f"{target_name}.__setitem__(({target_index},), {value_expr})"
    loop = create(
        ast.For,
        target=create(ast.Name, id=loop_var, ctx=ast.Store()),
        iter=expr_from_string(f"range({target_length})"),
        body=[create(ast.Expr, value=expr_from_string(store_expr))],
        orelse=[],
        type_comment=None,
    )
    if holding_lane is not None:
        guard = expr_from_string(f"{holding_lane} < 1")
        loop = create(ast.If, test=guard, body=[loop], orelse=[])
    return _cute_under_masks(state, loop)


def _codegen_cute_store_loaded_index_trailing_slices(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    ast_subscript: list[object] | tuple[object, ...],
    extra_mask: ast.AST | None,
    value_node: torch.fx.Node,
) -> ast.AST | None:
    from ..ast_extension import create

    if value_node.target is not load or len(value_node.args) < 2:
        return None
    source_tensor_node = value_node.args[0]
    if not isinstance(source_tensor_node, torch.fx.Node):
        return None
    source_tensor = source_tensor_node.meta.get("val")
    if not isinstance(source_tensor, torch.Tensor):
        return None
    source_subscript = value_node.args[1]
    if not isinstance(source_subscript, (list, tuple)) or not source_subscript:
        return None
    indexer = source_subscript[0]
    if not isinstance(indexer, torch.fx.Node):
        return None
    indexer_value = indexer.meta.get("val")
    if not isinstance(indexer_value, torch.Tensor) or indexer_value.ndim == 0:
        return None
    source_subscript_args = tuple(cast("Any", source_subscript))
    trailing_source = list(source_subscript_args[1:])
    if not trailing_source or not all(idx == slice(None) for idx in trailing_source):
        return None
    if len(subscript) != indexer_value.ndim + len(trailing_source):
        return None
    trailing_store = subscript[indexer_value.ndim :]
    if not all(idx == slice(None) for idx in trailing_store):
        return None
    if state.fx_node is None or not _store_can_read_the_source(
        state, value_node, state.fx_node
    ):
        # The copy below reads the source again and masks it by its index alone.
        # The regular store takes what the load found.
        return None
    env = CompileEnvironment.current()
    # A trailing slice whose block a lane strategy holds (any full slice's
    # block that a reduction or a device loop tiles, whether or not a
    # reduction reads it) is stored a lane at a time by the regular store,
    # each lane its own elements: a gathered embedding row stored back inside
    # the LayerNorm that reads it, out1[tile_y, tile_x, :] = in2[tmp6, :],
    # copied its whole 768-element row in every lane, 768 times the row per
    # element (GPT-2's embedding + dropout + LayerNorm took 1.46 ms instead
    # of tens of microseconds). The slice copy below is left for slices no
    # lane strategy holds.
    for dim in range(indexer_value.ndim, tensor.ndim):
        if any(
            _cute_lane_strategy(state, block_id) is not None
            for block_id in _matching_block_ids(env, tensor.shape[dim])
        ):
            return None

    ast_source_subscript = list(
        map_arg(source_subscript_args, lambda arg: state.env[arg])
    )
    index_exprs = _cute_index_exprs(
        state,
        [indexer_value],
        [ast_source_subscript[0]],
        tensor=source_tensor,
        inactive_singleton_slice_expr="0",
    )
    if len(index_exprs) != 1:
        return None

    prefix_subscript = [*subscript[: indexer_value.ndim]]
    prefix_ast_subscript = [*ast_subscript[: indexer_value.ndim]]
    resolution = _cute_resolve_subscript(
        state,
        prefix_subscript,
        prefix_ast_subscript,
        tensor=tensor,
        inactive_singleton_slice_expr="0",
        for_store=True,
    )
    target_prefix = resolution.index_exprs
    if len(target_prefix) != indexer_value.ndim:
        return None

    index_dtype = env.index_type()
    source_loop_vars = [
        state.device_function.new_var("slice_idx", dce=True) for _ in trailing_source
    ]
    source_indices = [
        index_exprs[0],
        *[f"{index_dtype}({var})" for var in source_loop_vars],
    ]
    target_indices = [
        *target_prefix,
        *[f"{index_dtype}({var})" for var in source_loop_vars],
    ]
    if len(source_indices) != source_tensor.ndim or len(target_indices) != tensor.ndim:
        return None

    source_name = state.device_function.tensor_arg(source_tensor).name
    target_name = state.device_function.tensor_arg(tensor).name
    source_dtype = env.backend.dtype_str(source_tensor.dtype)
    target_dtype = env.backend.dtype_str(tensor.dtype)
    source_mask = _cute_combined_mask(
        state,
        [indexer_value],
        None,
        tensor=source_tensor,
    )
    target_mask = _cute_resolved_store_mask(
        state, tensor, prefix_subscript, target_prefix, extra_mask
    )
    slice_loops = _store_slice_loops(state, tensor, resolution, target_indices)
    masks = [mask for mask in (source_mask, target_mask) if mask is not None]
    mask_expr = " and ".join(f"({mask})" for mask in masks) if masks else None
    load_expr = cute_unsigned_read(
        f"{source_name}[{', '.join(source_indices)}]", source_tensor.dtype
    )
    if mask_expr is not None:
        load_expr = f"({load_expr} if {mask_expr} else {source_dtype}(0))"
    store_expr = (
        f"{target_name}.__setitem__({_cute_index_tuple(target_indices)}, "
        f"{env.backend.ast_to_dtype_expr(load_expr, target_dtype)})"
    )
    if mask_expr is not None:
        store_expr = f"{store_expr} if {mask_expr} else None"

    tensor_dim = 0
    for idx in prefix_subscript:
        block_id = None
        if isinstance(idx, torch.SymInt):
            block_id = env.get_block_id(idx)
        elif idx == slice(None) and tensor_dim < tensor.ndim:
            block_id = next(
                (
                    candidate
                    for candidate in _matching_block_ids(env, tensor.shape[tensor_dim])
                    if candidate in state.codegen.active_device_loops
                ),
                None,
            )
        tensor_dim += 1
        if block_id is None:
            continue
        axis = None
        grid_state = state.codegen.current_grid_state
        if grid_state is not None:
            axis = grid_state.block_thread_axes.get(block_id)
        if axis is None:
            loops = state.codegen.active_device_loops.get(block_id)
            if loops:
                axis = loops[-1].block_thread_axes.get(block_id)
        if axis is None or not (0 <= axis < 3):
            continue
        block_size = state.device_function.resolved_block_size(block_id)
        if not isinstance(block_size, int):
            continue
        state.codegen.max_thread_block_dims[axis] = max(
            state.codegen.max_thread_block_dims[axis],
            block_size,
        )
        state.codegen.referenced_thread_block_dims[axis] = max(
            state.codegen.referenced_thread_block_dims[axis],
            block_size,
        )

    stmt: ast.stmt = create(ast.Expr, value=expr_from_string(store_expr))
    for loop_var, source_pos in reversed(
        [*zip(source_loop_vars, range(1, len(source_subscript)), strict=True)]
    ):
        extent = _cute_tensor_dim_size_expr(state, source_tensor, source_pos)
        stmt = create(
            ast.For,
            target=create(ast.Name, id=loop_var, ctx=ast.Store()),
            iter=expr_from_string(f"range({extent})"),
            body=[stmt],
            orelse=[],
            type_comment=None,
        )
    state.add_statement(_wrap_slice_loops(slice_loops, stmt))
    return ast.Constant(value=None)


def _cute_expand_broadcast_dim(value_node: torch.fx.Node) -> int | None:
    """Return the dim an ``aten.expand`` broadcasts (input size 1 -> >1).

    Returns ``None`` unless ``value_node`` is an ``aten.expand`` whose value has
    exactly one broadcast dimension — i.e. the expanded value carries a stride-0
    mode at exactly one position whose pre-expand extent was 1. This is the
    signal that the stored value replicates one source element across that dim.
    """
    if value_node.target is not torch.ops.aten.expand.default:
        return None
    input_arg = value_node.args[0]
    if not isinstance(input_arg, torch.fx.Node):
        return None
    out_val = value_node.meta.get("val")
    in_val = input_arg.meta.get("val")
    if not isinstance(out_val, torch.Tensor) or not isinstance(in_val, torch.Tensor):
        return None
    if out_val.ndim != in_val.ndim:
        return None
    env = CompileEnvironment.current()
    broadcast_dims = [
        dim
        for dim in range(out_val.ndim)
        if env.known_equal(in_val.shape[dim], 1)
        and not env.known_equal(out_val.shape[dim], 1)
        and out_val.stride(dim) == 0
    ]
    if len(broadcast_dims) != 1:
        return None
    return broadcast_dims[0]


def _cute_pointwise(target: object) -> bool:
    """Whether ``target`` computes each element of its result from its
    operands' elements at that place, as they broadcast: the ops PyTorch tags
    as pointwise (dtype conversion, arithmetic, comparisons, ``where``,
    ``clamp``, math functions), but for the seeded random ones and those
    that write into an operand; and Helion's own unary ops, which are no
    PyTorch overloads (the two GELU forms)."""
    if not isinstance(target, torch._ops.OpOverload):
        return target in _ZERO_ARG_TARGETS
    return (
        torch.Tag.pointwise in target.tags
        and torch.Tag.nondeterministic_seeded not in target.tags
        and not target._schema.is_mutable
    )


# Reshapes that keep a value's elements in order.  Where one only adds or
# drops dims of one element, the other dims are the operand's, in order.
_CUTE_RESHAPES = frozenset(
    {
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
    }
)


def _cute_entry_value_dims(
    subscript: Sequence[object], positions: Sequence[int]
) -> list[list[int]]:
    """For each entry of a load's or store's subscript, the dims of the
    subscript's result (the loaded value; the region a stored value stands
    against from the right) that the entry has elements of its own along.
    ``positions`` gives, for each of those dims, the position of the entry
    that stands for it.

    A new axis, a tile and a slice have the dim they make; an index tensor
    its own dims.  Index tensors that broadcast together make their
    broadcast shape at the first one's place, and a tensor has every dim of
    that shape that it sizes, whichever tensor stands for the dim; a dim
    that none of them sizes (one element in each) is no entry's.  A 0-d
    index tensor, an integer and a scalar index have none."""
    env = CompileEnvironment.current()
    dims: list[list[int]] = [[] for _ in subscript]
    indexers = [
        (position, idx)
        for position, idx in enumerate(subscript)
        if isinstance(idx, torch.Tensor)
    ]
    together = bool(indexers) and env.should_broadcast_tensor_indexers(subscript)
    tensors = {position for position, _ in indexers}
    for dim, position in enumerate(positions):
        if not (together and position in tensors):
            dims[position].append(dim)
    if together:
        # The broadcast shape stands behind the dims of the entries ahead of
        # the first index tensor.
        first = indexers[0][0]
        base = sum(position < first for position in positions)
        for offset, sized_by in enumerate(
            env.tensor_indexer_broadcast_sources([tensor for _, tensor in indexers])
        ):
            for which, _ in sized_by:
                dims[indexers[which][0]].append(base + offset)
    return dims


def _cute_constant_along_needs(
    node: torch.fx.Node, dim: int
) -> list[tuple[object, int]] | None:
    """One step of ``_cute_constant_along``: the values, each with a dim,
    that all have to hold one element along that dim for ``node``'s value to
    hold one along ``dim`` (an empty list: it does), or None when no rule
    shows it."""
    from ...language.view_ops import subscript as subscript_op

    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor) or not 0 <= dim < value.ndim:
        return None
    env = CompileEnvironment.current()
    if env.known_equal(value.shape[dim], 1):
        return []
    if node.target in (full, torch.ops.aten.full.default):
        return []
    if node.target is torch.ops.aten.permute.default:
        dims = node.args[1]
        assert isinstance(dims, (list, tuple))
        source_dim = dims[dim]
        assert isinstance(source_dim, int)
        return [(node.args[0], source_dim % value.ndim)]
    if node.target in _CUTE_RESHAPES:
        inner = node.args[0]
        inner_value = (
            inner.meta.get("val") if isinstance(inner, torch.fx.Node) else None
        )
        if not isinstance(inner_value, torch.Tensor):
            return None
        kept, inner_kept = (
            [n for n, size in enumerate(shape) if not env.known_equal(size, 1)]
            for shape in (value.shape, inner_value.shape)
        )
        if len(kept) != len(inner_kept) or not all(
            env.known_equal(value.shape[made], inner_value.shape[given])
            for made, given in zip(kept, inner_kept, strict=True)
        ):
            return None
        return [(inner, inner_kept[kept.index(dim)])]
    if node.target is subscript_op and isinstance(node.args[1], (list, tuple)):
        value_dim = inner_dim = 0
        for entry in node.args[1]:
            if entry is None:
                value_dim += 1
            elif isinstance(entry, slice):
                if value_dim == dim:
                    break
                value_dim += 1
                inner_dim += 1
            elif isinstance(entry, int):
                inner_dim += 1
            else:
                return None
        return [(node.args[0], inner_dim + dim - value_dim)]
    if node.target is torch.ops.aten.where.self and node.args[1] is node.args[2]:
        # ``where(c, x, x)`` is ``x``, whatever the condition.
        operands = [node.args[1]]
    elif node.target is torch.ops.aten.expand.default:
        operands = [node.args[0]]
    elif _cute_pointwise(node.target):
        operands = [*node.args, *node.kwargs.values()]
    else:
        return None
    # The operands line up from the right, as they broadcast (``expand``
    # likewise).  A tensor operand without the dim is broadcast along it; a
    # number, a dtype and a scalar operand hold one element along every dim.
    needs: list[tuple[object, int]] = []
    for operand in operands:
        if isinstance(operand, (list, tuple)):
            return None
        if not isinstance(operand, torch.fx.Node):
            continue
        operand_value = operand.meta.get("val")
        if isinstance(operand_value, torch.Tensor):
            operand_dim = dim - (value.ndim - operand_value.ndim)
            if operand_dim >= 0:
                needs.append((operand, operand_dim))
        elif not isinstance(
            operand_value, (int, float, torch.SymInt, torch.SymFloat, torch.SymBool)
        ):
            return None
    return needs


def _cute_constant_along(node: object, dim: int) -> bool:
    """Whether the value of ``node`` provably holds one element along its
    dim ``dim``: a dim of one element, a fill, a dim that an ``expand``
    broadcasts, and the same seen through an ``expand``, a subscript of
    slices, integers and new axes, a reshape that only adds or drops dims of
    one element, a permutation or a pointwise op (``_cute_pointwise``) whose
    every operand holds one element along it. Read ``where(c, x, x)`` as ``x``.

    The proof stops at a load, an index tensor or a reduction over
    another dim, even when the value happens to be constant.

    Every rule asks the same of other values, so the proof is a walk over
    (value, dim) pairs that looks at each pair once: a value that is used
    twice at every step of a chain (``v = v + v``) is proved once, not once
    per path to it.
    """
    pending: list[tuple[object, int]] = [(node, dim)]
    seen: set[tuple[torch.fx.Node, int]] = set()
    while pending:
        value_node, value_dim = pending.pop()
        if not isinstance(value_node, torch.fx.Node):
            return False
        if (value_node, value_dim) in seen:
            continue
        seen.add((value_node, value_dim))
        needs = _cute_constant_along_needs(value_node, value_dim)
        if needs is None:
            return False
        pending.extend(needs)
    return True


def _cute_expand_broadcast_refusal(
    subscript: Sequence[object], value_node: torch.fx.Node, broadcast_dim: int
) -> str | None:
    """Why the lane loop of ``_codegen_cute_store_expand_broadcast_tile``
    would not store ``value_node``'s value (an ``expand`` that broadcasts its
    dim ``broadcast_dim``) through ``subscript``, or None.

    The lowering reads ``broadcast_dim``, a dim of the VALUE, as the position
    of the tile entry it repeats each thread's element along, and as that
    entry's dim of the target.  Two things have to hold for that reading:

    - no new axis stands ahead of that position: behind one an entry's
      position is one more than its dim of the target, and the loop would
      walk the next dim;
    - the value holds one element along the dim that the tile entry makes.
      The value's dims stand against the region's from the right, and the
      entries ahead make the region's dims by their kind
      (``value_dim_positions``), so behind a scalar entry, or for
      a value of lower rank than the region, that dim is another than
      ``broadcast_dim``: a value that varies along it has one element per
      row of the tile, and the loop would repeat each thread's own.
    """
    if any(idx is None for idx in subscript[:broadcast_dim]):
        return (
            "a store broadcast across a reused tile through a new axis (None) "
            "ahead of the tile's index"
        )
    value = value_node.meta["val"]
    positions = value_dim_positions(subscript)
    ahead = sum(position < broadcast_dim for position in positions)
    value_dim = ahead - (len(positions) - value.ndim)
    if value_dim >= 0 and not _cute_constant_along(value_node, value_dim):
        return (
            "a store broadcast across a reused tile whose value varies along "
            "that tile: its dims stand against the subscript's from the right"
        )
    return None


def _cute_block_tile_begin_expr(state: CodegenState, block_id: int) -> str | None:
    """Return the *per-block* tile start of ``block_id``, uniform over the tile.

    In the CuTe SIMT model the strategy's ``index_var`` is this thread's (and
    lane's) element of the tile, so the tile start is the anchor a broadcast
    lane loop sweeps from, whether the tile is spread over a thread axis or
    walked by one thread's lane loop (``num_threads=[1]``).  Returns ``None``
    when the block is not active here, and for a flattened multi-dim tile,
    a run of the flat iteration space with no per-dim tile start.
    """
    from ..tile_strategy import PerThreadFlattenedTileStrategy

    loops = state.codegen.active_device_loops.get(block_id)
    if not loops:
        return None
    strategy = loops[-1].strategy
    if (
        isinstance(strategy, PerThreadFlattenedTileStrategy)
        and len(strategy.block_ids) > 1
    ):
        return None
    return cute_tile_begin_expr(state.codegen, block_id)


def _cute_affine_arange(
    node: object,
    *,
    resolve: Callable[[torch.fx.Node], torch.fx.Node] | None = None,
    tile_index: bool = False,
) -> tuple[int, int] | None:
    """``(start, step)`` of an index that holds ``start + step * j`` at ``j``.

    An ``hl.arange`` (``prims.iota``) and integer ``+``, ``-`` and ``*`` of it
    (``hl.arange(4) * 2 + 3``, ``3 - hl.arange(4)``), with static constants.
    ``resolve`` gives the node a node of the walk stands for (the value an
    enclosing graph passes in for a placeholder).  With ``tile_index`` a
    tile's index counts as the range of its dim: ``tile.index`` is
    ``(0, 1)`` and ``tile.index * 2 + 1`` is ``(1, 2)``, ``j`` being the
    element's index in its dim.
    """

    if not isinstance(node, torch.fx.Node):
        return None
    if resolve is not None:
        node = resolve(node)
    if tile_index and node.target is tile_ops.tile_index:
        return 0, 1
    if node.target is torch.ops.prims.iota.default:
        start = node.kwargs.get("start", 0)
        step = node.kwargs.get("step", 1)
        if isinstance(start, int) and isinstance(step, int):
            return start, step
        return None
    if (
        node.target
        not in (
            torch.ops.aten.add.Tensor,
            torch.ops.aten.sub.Tensor,
            torch.ops.aten.mul.Tensor,
        )
        or node.kwargs.get("alpha", 1) != 1
    ):
        return None
    lhs, rhs = node.args

    def operand(value: object) -> tuple[int, int] | None:
        return _cute_affine_arange(value, resolve=resolve, tile_index=tile_index)

    if isinstance(rhs, int) and (form := operand(lhs)) is not None:
        start, step = form
        if node.target is torch.ops.aten.add.Tensor:
            return start + rhs, step
        if node.target is torch.ops.aten.sub.Tensor:
            return start - rhs, step
        return start * rhs, step * rhs
    if isinstance(lhs, int) and (form := operand(rhs)) is not None:
        start, step = form
        if node.target is torch.ops.aten.add.Tensor:
            return lhs + start, step
        if node.target is torch.ops.aten.sub.Tensor:
            return lhs - start, -step
        return lhs * start, lhs * step
    return None


def _cute_topk_cast_input(node: torch.fx.Node) -> torch.fx.Node | None:
    """Prove a dtype conversion preserves the top-k value's physical lane."""
    if (
        node.target is not torch.ops.prims.convert_element_type.default
        or len(node.args) != 2
        or node.kwargs
    ):
        return None
    source, dtype = node.args
    if (
        not isinstance(source, torch.fx.Node)
        or not isinstance(dtype, torch.dtype)
        or node.all_input_nodes != [source]
    ):
        return None
    value = node.meta.get("val")
    source_value = source.meta.get("val")
    if (
        not isinstance(value, torch.Tensor)
        or not isinstance(source_value, torch.Tensor)
        or value.dtype != dtype
        or value.ndim != source_value.ndim
    ):
        return None
    env = CompileEnvironment.current()
    if not all(
        itertools.starmap(
            env.known_equal, zip(value.shape, source_value.shape, strict=True)
        )
    ):
        return None
    return source


def _cute_topk_output(value: object) -> torch.fx.Node | None:
    """The output of a ``torch.topk`` that ``value`` is, behind its casts."""
    while (
        isinstance(value, torch.fx.Node)
        and (source := _cute_topk_cast_input(value)) is not None
    ):
        value = source
    if (
        isinstance(value, torch.fx.Node)
        and value.target is operator.getitem
        and isinstance(value.args[0], torch.fx.Node)
        and value.args[0].target is torch.ops.aten.topk.default
    ):
        return value
    return None


def _cute_topk_store_index_exprs(
    state: CodegenState,
    tensor: torch.Tensor,
    index_exprs: list[str],
    value_node: torch.fx.Node,
    lane_expr: str,
) -> tuple[list[str], str | None, str | None]:
    """Address the stored ``torch.topk`` output at the lane that holds it, which is
    returned with the address and its bound.

    The rank sort leaves output ``j`` on the lane at position ``j`` of the
    sorted input dim (``lane_expr``), not on the output dim's own lane.  An
    affine ``hl.arange`` index of the output dim (``hl.arange(4) * 2 + 3``)
    holds ``start + step * j`` at ``j``, which is the address, bounded by the
    tensor dim (returned) as the arange's own lane mask bounds it.  Otherwise
    the store's last index is a function of one active block index variable
    (``2 + indices_3`` for ``out[t, 2:6]``), which takes ``lane_expr`` rather
    than the whole index being replaced: a slice's start and step are kept.

    The one output of a top-1 goes into the column that the store's own index names
    (``top_1s_fill_their_columns``), as in ``out[t] = value``.  No lane is returned then.
    """
    env = CompileEnvironment.current()
    k = value_node.meta["val"].shape[-1]
    assert state.fx_node is not None
    store_index = state.fx_node.args[1]
    assert isinstance(store_index, (list, tuple))
    codegen = state.codegen
    block_ids = [*codegen.active_device_loops]
    if codegen.current_grid_state is not None:
        block_ids.extend(codegen.current_grid_state.block_ids)
    index_vars = {
        index_var
        for block_id in block_ids
        if (index_var := _cute_active_index_var(state, block_id)) is not None
    }
    patterns = [
        pattern
        for index_var in sorted(index_vars)
        if index_exprs
        and (pattern := re.compile(rf"\b{re.escape(index_var)}\b")).search(
            index_exprs[-1]
        )
    ]
    # (``perm[tile]`` is loaded into a variable of its own, and the last dim of
    # ``out[tile, 0]`` has none.)
    column = index_of_the_column(state.fx_node)
    named = column.meta["val"] if isinstance(column, torch.fx.Node) else None
    sizes = [*named.shape] if isinstance(named, torch.Tensor) else [named]
    follows_lanes = bool(patterns) or any(
        isinstance(size, torch.SymInt) and env.get_block_id(size) in block_ids
        for size in sizes
    )
    if follows_lanes and env.known_equal(k, 1) and top_1s_fill_their_columns(codegen):
        return index_exprs, None, None
    if (
        len(store_index) == len(index_exprs) > 0
        and isinstance(arange := store_index[-1], torch.fx.Node)
        and (form := _cute_affine_arange(arange)) is not None
        and env.known_equal(arange.meta["val"].shape[0], k)
    ):
        start, step = form
        address = (
            f"({lane_expr})"
            if (start, step) == (0, 1)
            else f"{start} + {step} * ({lane_expr})"
        )
        size = _cute_tensor_dim_size_expr(state, tensor, tensor.ndim - 1)
        bound = f"({address}) >= 0 and ({address}) < {size}"
        return [*index_exprs[:-1], address], bound, lane_expr
    if not index_exprs:
        return index_exprs, None, lane_expr
    if len(patterns) == 1:
        index = patterns[0].sub(f"({lane_expr})", index_exprs[-1])
        return [*index_exprs[:-1], index], None, lane_expr
    if not patterns and env.known_equal(k, 1):
        # One output: the store's own index addresses it; the ``lane < k``
        # store mask leaves it to the first lane.
        return index_exprs, None, lane_expr
    raise exc.BackendUnsupported(
        "cute",
        "a store of torch.topk output whose last index is neither an affine "
        "hl.arange nor follows one block index",
    )


def _cute_unsqueeze_expand_load_source(
    value_node: torch.fx.Node,
) -> tuple[torch.fx.Node, list[int | None]] | None:
    """Return the ``hl.load`` feeding ``expand(val[..., None, ...])``, and for
    each dim of the expanded value the dim of the loaded value it is (None
    for a new axis of the value's own subscript).

    Walks ``value_node`` (an ``aten.expand``) back through at most one
    unsqueeze-style subscript op to the originating ``hl.load``:
    ``val[:, None, :]`` inserts the broadcast dim; further new axes
    (``val[:, None, :, None]``) are dims of the value and none of the load,
    an integer takes a dim of the load away, and the load can have the
    broadcast dim itself (a new axis of ITS subscript, expanded as it is).
    Returns ``None`` unless the chain is that shape, so the caller falls back
    to the load-agnostic path.
    """
    from ...language.view_ops import subscript as subscript_op

    inner = value_node.args[0]
    if not isinstance(inner, torch.fx.Node):
        return None
    value = value_node.meta["val"]
    loaded_dims: list[int | None] = []
    if inner.op == "call_function" and inner.target is subscript_op:
        index_arg = inner.args[1] if len(inner.args) > 1 else None
        if not isinstance(index_arg, (list, tuple)):
            return None
        loaded_dim = 0
        for entry in cast("Any", index_arg):
            if entry is None:
                loaded_dims.append(None)
            elif isinstance(entry, slice):
                loaded_dims.append(loaded_dim)
                loaded_dim += 1
            elif isinstance(entry, int):
                loaded_dim += 1
            else:
                return None
        loaded_dims.extend(
            range(loaded_dim, loaded_dim + value.ndim - len(loaded_dims))
        )
        load_node = inner.args[0]
    else:
        load_node = inner
        loaded_dims.extend(range(value.ndim))
    if (
        isinstance(load_node, torch.fx.Node)
        and load_node.op == "call_function"
        and load_node.target is load
        and len(load_node.args) >= 2
        and len(loaded_dims) == value.ndim
    ):
        return load_node, loaded_dims
    return None


def _codegen_cute_store_expand_broadcast_tile(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    ast_subscript: list[object] | tuple[object, ...],
    value: ast.AST,
    extra_mask: ast.AST | None,
    value_node: torch.fx.Node,
) -> ast.AST | None:
    """Lower a store whose value is broadcast across a reused tile dimension.

    Handles the pattern::

        val = hl.load(src, [tile, hl.arange(k)])  # (block, k)
        val_3d = val[:, None, :].expand(block, block, k)  # stride-0 middle dim
        hl.store(out, [idx[tile], tile.index, hl.arange(k)], val_3d)

    Here ``tile`` appears twice in the store index — once as a tensor indexer
    (``idx[tile]``) and once as the bare tile index (``tile.index``) — while the
    value is broadcast (stride 0) along the second (``tile.index``) position. The
    generic SIMT store lowers both positions onto ``tile``'s single thread axis,
    so each thread only writes the ``a == b`` diagonal of the ``(block, block)``
    block. Instead emit a sequential lane loop over the broadcast position so a
    thread holding ``val[a]`` writes the full ``out[idx[a], begin+b, :]`` row for
    every ``b`` in the tile, filling the block. ``val`` is broadcast, so every
    lane reads the same per-thread register.

    Returns ``None`` (a strict no-op) unless every gate matches, so existing
    kernels are byte-for-byte unchanged.
    """
    env = CompileEnvironment.current()
    broadcast_dim = _cute_expand_broadcast_dim(value_node)
    if broadcast_dim is None:
        return None
    if broadcast_dim >= len(subscript):
        return None
    broadcast_idx = subscript[broadcast_dim]
    # The broadcast position must be a bare tile index (the tile of its block,
    # which spans the tile: a scalar of the block, ``tile.begin`` or
    # ``tile.id``, selects one element and is no tile to sweep), and that same
    # block id must be reused by another (tensor) index position — the
    # collision the generic path mis-handles.
    if not isinstance(broadcast_idx, torch.SymInt) or not is_block_size_index(
        broadcast_idx
    ):
        return None
    broadcast_block_id = env.get_block_id(broadcast_idx)
    assert broadcast_block_id is not None
    block_size = state.device_function.resolved_block_size(broadcast_block_id)
    if not isinstance(block_size, int) or block_size <= 1:
        return None
    reused = False
    for pos, idx in enumerate(subscript):
        if pos == broadcast_dim:
            continue
        if isinstance(idx, torch.Tensor):
            for dim_size in idx.shape:
                if broadcast_block_id in _matching_block_ids(env, dim_size):
                    reused = True
                    break
        if reused:
            break
    if not reused:
        return None

    # Walk the value chain ``expand -> unsqueeze(None) -> load`` to recover the
    # source load. The stored value is a per-thread register holding ``val[a, c]``
    # whose coordinates live on the *load*'s thread axes; the store's own free
    # ``hl.arange`` index entries are distinct nodes that the synthetic-axis
    # machinery assigns to *different* axes. Reusing the load's coordinate for
    # those non-broadcast positions keeps the register and the store address on
    # the same thread axis (otherwise thread ``(a, c_load, c_store)`` would write
    # ``out[..., c_store] = val[a, c_load]`` for ``c_load != c_store``).
    load_source = _cute_unsqueeze_expand_load_source(value_node)
    load_coords: list[str] | None = None
    load_subscript_args: tuple[Any, ...] = ()
    load_subscript_proxy: tuple[object, ...] | None = None
    loaded_dims: list[int | None] = []
    load_along_tile = False
    if load_source is not None:
        load_node, loaded_dims = load_source
        loaded_value = load_node.meta.get("val")
        # By the block's own symbol: a dim that only has the tile's extent
        # (columns of length ``m`` beside ``hl.tile(m)``) is no dim of it.
        load_along_tile = isinstance(loaded_value, torch.Tensor) and any(
            env.get_block_id(size) == broadcast_block_id for size in loaded_value.shape
        )
        load_tensor_node = load_node.args[0]
        load_subscript = load_node.args[1]
        if isinstance(load_tensor_node, torch.fx.Node) and isinstance(
            load_subscript, (list, tuple)
        ):
            load_tensor = load_tensor_node.meta.get("val")
            if isinstance(load_tensor, torch.Tensor):
                load_subscript_args = tuple(cast("Any", load_subscript))
                load_subscript_proxy = tuple(
                    map_arg(load_subscript_args, lambda arg: arg.meta["val"])
                )
                load_subscript_ast = map_arg(
                    load_subscript_args, lambda arg: state.env[arg]
                )
                load_coords = _cute_index_exprs(
                    state,
                    [*load_subscript_proxy],
                    [*load_subscript_ast],
                    tensor=load_tensor,
                    inactive_singleton_slice_expr="0",
                )
                if len(load_coords) != load_tensor.ndim:
                    load_coords = None
                    load_subscript_proxy = None

    resolution = _cute_resolve_subscript(
        state,
        subscript,
        ast_subscript,
        tensor=tensor,
        inactive_singleton_slice_expr="0",
        for_store=True,
    )
    index_exprs = resolution.index_exprs
    if len(index_exprs) != tensor.ndim or "None" in index_exprs:
        return None
    # ``broadcast_dim`` is a dim of the stored value.  Below it is read as the
    # tile entry's position in the subscript and as its dim of the target
    # (the lane loop's coordinate and its bound go to
    # ``index_exprs[broadcast_dim]``, one coordinate per dim).  The stores
    # for which that reading is wrong are refused: behind a new axis the
    # loop walked the dim after the tile's (``[None, rows[tile], tile.index,
    # hl.arange(4)]`` swept the range's dim and stored the tile's diagonal),
    # and a value that varies along the tile entry's dim was stored as if
    # broadcast along it.
    refusal = _cute_expand_broadcast_refusal(subscript, value_node, broadcast_dim)
    if refusal is not None:
        raise exc.BackendUnsupported("cute", refusal)

    # Re-align each non-broadcast free-``hl.arange`` store position onto the
    # load's matching coordinate.  A store entry and a load entry match when
    # they make the same dim of the stored value, and each side is read by
    # the dims its entries make (``value_dim_positions``), never by
    # an entry's position: an integer is an entry and no dim of the value, a new
    # axis is a dim of the value and none of the tensor, and the value has
    # the load's dims with the new axes of its own subscript between them.
    # Only positions where
    # *both* the store and the matching load entry are index tensors are
    # considered.  Dims on one lane (``FreeArangeLanes``) already agree, as do
    # two tensor indexers on tile axes (``idx[tile]``), and the load's
    # coordinate addresses the store only when both entries are the same range:
    # ``hl.arange(4) + 4`` loaded and stored at ``hl.arange(4)`` writes element
    # ``j`` at ``j``, not at the load's ``j + 4``.
    if load_coords is not None and load_subscript_proxy is not None:
        assert state.fx_node is not None
        store_subscript = state.fx_node.args[1]
        assert isinstance(store_subscript, (list, tuple))
        lanes = cute_free_arange_lanes(state.codegen)
        region = value_dim_positions(subscript)
        lead = len(region) - value_node.meta["val"].ndim
        loaded = value_dim_positions(load_subscript_proxy)
        if not lanes.can_realign and not load_along_tile:
            # Loaded columns have no dim along the tile. The store's
            # realignment needs a one-dimensional placement proof even
            # where the load has a coordinate of its own. Check the load's
            # side, ahead of the pairing below, whose filters are no way
            # around it: on a dim of the value that an index tensor of the
            # load makes, the store may have no index tensor of any shape
            # (the same range, another, a tensor of several dims).  Through
            # a slice there the load's range takes the slice's coordinate.
            # A value of more dims than the region (leading dims of one
            # element) has no entry of the store for those dims.
            for value_dim, loaded_dim in enumerate(loaded_dims):
                if (
                    value_dim == broadcast_dim
                    or lead + value_dim < 0
                    or loaded_dim is None
                    or loaded_dim >= len(loaded)
                ):
                    continue
                if isinstance(
                    load_subscript_proxy[loaded[loaded_dim]], torch.Tensor
                ) and isinstance(subscript[region[lead + value_dim]], torch.Tensor):
                    raise exc.BackendUnsupported(
                        "cute",
                        "a store broadcast across a reused tile of a value "
                        "loaded through a range and without that tile, in "
                        "a kernel whose ranges are not all on one lane",
                    )
        stored_along = _cute_entry_value_dims(subscript, region)
        loaded_along = _cute_entry_value_dims(load_subscript_proxy, loaded)
        for pos, idx in enumerate(subscript):
            if pos == broadcast_dim or not isinstance(idx, torch.Tensor):
                continue
            store_index = store_subscript[pos]
            # Every dim of the region that this entry has elements along (the
            # value stands against the region from the right), then the load's
            # dim of it.  An index tensor of several dims is compared along
            # each of them, and one of a broadcast along every dim it sizes,
            # whichever entry stands for that dim; a 0-d one has none, and
            # nothing to compare.
            for region_dim in stored_along[pos]:
                value_dim = region_dim - lead
                if value_dim < 0 or value_dim == broadcast_dim:
                    continue
                loaded_dim = loaded_dims[value_dim]
                if loaded_dim is None or loaded_dim >= len(loaded):
                    continue
                # The index tensors of the load with elements along that dim.
                # None: a slice or a tile makes it, and there is no index
                # tensor to differ from.
                load_positions = [
                    load_pos
                    for load_pos, along in enumerate(loaded_along)
                    if loaded_dim in along
                    and isinstance(load_subscript_proxy[load_pos], torch.Tensor)
                ]
                if not load_positions:
                    continue
                load_indexes = [load_subscript_args[p] for p in load_positions]
                # What may stand for the load's index tensors along the dim
                # is listed, and everything else is refused.  The load's own
                # node, where it is the load's one index tensor along the
                # dim.  In a modeled kernel, a node on the lane of each of
                # them (``None`` for all: none is an arange).  And a plain
                # range of one dim for the load's one plain range of the same
                # arguments, whose coordinate the load's replaces.
                if len(load_indexes) == 1 and load_indexes[0] is store_index:
                    continue
                if isinstance(store_index, torch.fx.Node) and all(
                    isinstance(load_index, torch.fx.Node) for load_index in load_indexes
                ):
                    if lanes.can_realign and all(
                        lanes.root(load_index) == lanes.root(store_index)
                        for load_index in load_indexes
                    ):
                        continue
                    load_pos = load_positions[0]
                    load_index = load_indexes[0]
                    if (
                        len(load_indexes) == 1
                        and len(stored_along[pos]) == 1
                        and len(loaded_along[load_pos]) == 1
                        and load_index.target is torch.ops.prims.iota.default
                        and store_index.target is torch.ops.prims.iota.default
                        and load_index.args == store_index.args
                        and load_index.kwargs == store_index.kwargs
                    ):
                        # The tensor's dim the load's entry indexes (the
                        # load's coordinates are per dim of its tensor).
                        # ``index_exprs`` has one coordinate per dim of the
                        # target: a new axis ahead of ``pos`` is an entry and
                        # no dim (behind the tile's index it is allowed).
                        load_dim = sum(
                            entry is not None
                            for entry in load_subscript_proxy[:load_pos]
                        )
                        new_axes = sum(entry is None for entry in subscript[:pos])
                        index_exprs[pos - new_axes] = load_coords[load_dim]
                        continue
                raise exc.BackendUnsupported(
                    "cute",
                    "a store broadcast across a reused tile whose index tensor "
                    "differs from the loaded value's",
                )

    # Replace the broadcast position's coordinate (currently the reused tile's
    # per-thread global index) with ``block_begin + lane`` so the lane loop sweeps
    # the full tile block, identically for every element of the tile.
    # ``block_begin`` is the *per-block* tile start, not this element's index.
    block_begin = _cute_block_tile_begin_expr(state, broadcast_block_id)
    if block_begin is None:
        return None
    lane_var = state.device_function.new_var("bcast_lane", dce=True)
    index_dtype = env.index_type()
    broadcast_coord = f"({block_begin}) + {index_dtype}({lane_var})"
    index_exprs[broadcast_dim] = broadcast_coord

    backend = env.backend
    target_dtype = backend.dtype_str(tensor.dtype)
    tensor_name = state.device_function.tensor_arg(tensor).name
    value = expr_from_string(
        backend.ast_to_dtype_expr("{value}", target_dtype),
        value=value,
    )
    # Base mask excludes the broadcast position (its bound is enforced by the lane
    # bound below); other positions keep their tile/tensor masks.
    base_subscript = [
        slice(None) if pos == broadcast_dim else idx
        for pos, idx in enumerate(subscript)
    ]
    mask_expr = _cute_resolved_store_mask(
        state, tensor, base_subscript, index_exprs, extra_mask
    )
    loops = _store_slice_loops(state, tensor, resolution, index_exprs)
    store_expr = expr_from_string(
        _cute_scalar_store_expr(tensor_name, index_exprs, "{value}"),
        value=value,
    )
    dim_size = _cute_tensor_dim_size_expr(state, tensor, broadcast_dim)
    lane_bound = f"({broadcast_coord}) < {dim_size}"
    # A partial tile holds fewer indices than its block: lanes past the tile's
    # end are no element of ``tile.index`` (an output dim wider than the tile
    # range would take them).
    block_end = cute_masked_block_end(
        state.codegen, broadcast_block_id, "a broadcast tile store"
    )
    if block_end is not None:
        lane_bound = f"{lane_bound} and ({broadcast_coord}) < ({block_end})"
    mask_expr = lane_bound if mask_expr is None else f"({mask_expr}) and {lane_bound}"

    from ..ast_extension import create

    mask_ast = expr_from_string(mask_expr)
    assert isinstance(mask_ast, ast.expr)
    assert isinstance(store_expr, ast.expr)
    body_stmt: ast.stmt = ast.fix_missing_locations(
        ast.If(
            test=mask_ast,
            body=[ast.Expr(value=store_expr)],
            orelse=[],
        )
    )
    loop_stmt = create(
        ast.For,
        target=create(ast.Name, id=lane_var, ctx=ast.Store()),
        iter=expr_from_string(f"range({block_size})"),
        body=[body_stmt],
        orelse=[],
        type_comment=None,
    )
    state.add_statement(_wrap_slice_loops(loops, loop_stmt))
    return ast.Constant(value=None)


def _pure_epilogue_ancestors(value_node: torch.fx.Node) -> tuple[torch.fx.Node, ...]:
    """Pure pointwise definitions that may become dead after an epilogue splice.

    Stop at memory operations and graph/loop boundaries. Only making these
    assignments DCE candidates, rather than deleting the FX slice, preserves
    scalar definitions shared with an unfused use.
    """
    from ...language import view_ops

    pending = [value_node]
    visited: set[torch.fx.Node] = set()
    result = []
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        if node.graph is not value_node.graph or node.op != "call_function":
            continue
        target = node.target
        # Follow the broadcast in scale[rows].float().reshape([rows, 1])
        # so the cast is removed with the load, as for .float()[:, None].
        if target in (
            view_ops.subscript,
            torch.ops.aten.unsqueeze.default,
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
            # A second name of the value (``result = acc``).
            _tracing_ops._new_var,
        ):
            pass
        elif not _cute_pointwise(target) or (
            isinstance(target, torch._ops.OpOverload) and node.is_impure()
        ):
            continue
        result.append(node)
        pending.extend(node.all_input_nodes)
    return tuple(result)


def _try_splice_tcgen05_dual_b_epilogue(
    state: CodegenState,
    tensor: torch.Tensor,
    value_node: torch.fx.Node | None,
) -> tuple[bool, bool]:
    """Handle stores belonging to a dual-accumulator stacked-B tcgen05 matmul.

    Returns ``(handled, finish_store_needed)`` where ``handled`` is True when
    this store was either absorbed (an interleaved pre-activation slot store
    preceding the final combined store) or lowered as the fused dual-B
    epilogue.
    """
    from .tcgen05.dual_b_epilogue import emit_tcgen05_dual_b_epilogue

    df = state.device_function
    tcgen05 = df.cute_state.tcgen05
    if not tcgen05.dual_b_matches or state.fx_node is None:
        return False, False
    store_node = state.fx_node
    for anchor, dual_match in tcgen05.dual_b_matches.items():
        if store_node not in dual_match.all_stores:
            continue
        if value_node is not None:
            state.codegen.allow_dead_assignments_owned_by_nodes(
                _pure_epilogue_ancestors(value_node)
            )
        if store_node is not dual_match.final_store:
            # Absorbed pre-activation store; emitted alongside the final store.
            return True, False
        result_var = tcgen05.matmul_fx_node_result_vars.get(anchor)
        assert result_var is not None, "dual-B primary matmul missing result_var"
        tcgen05_value = df.cute_state.get_tcgen05_store_value((result_var,))
        assert tcgen05_value is not None and tcgen05_value.dual_b, (
            "dual-B primary matmul missing CuteTcgen05StoreValue"
        )
        m_bid, n_bid = tcgen05_value.output_block_ids[-2:]
        m_index = cute_tile_begin_expr(state.codegen, m_bid)
        n_index = cute_tile_begin_expr(state.codegen, n_bid)
        matmul_plan = df.cute_state.tcgen05.matmul_plan
        stmts = emit_tcgen05_dual_b_epilogue(
            state,
            tensor=tensor,
            m_index=m_index,
            n_index=n_index,
            tcgen05_value=tcgen05_value,
            matmul_plan=matmul_plan,
            dual_match=dual_match,
        )
        for stmt in stmts:
            state.add_statement(stmt)
        return True, True
    return False, False


def _try_splice_tcgen05_unary_epilogue(
    state: CodegenState,
    tensor: object,
    subscript: list[object] | tuple[object, ...],
    ast_subscript: list[object] | tuple[object, ...],
    extra_mask: ast.AST | None,
    value_node: torch.fx.Node | None,
) -> ast.AST | None:
    """Splice attempt for ``out[tile] = chain(acc)[.to(x.dtype)]``.

    Returns the splice-completion sentinel (``ast.Constant(value=None)``)
    on a successful splice (the caller should return it directly), and
    ``None`` if the splice did not fire — the caller should continue to
    the loud-failure backstop or the SIMT fallback.

    Splice is attempted only when the kernel has a tcgen05-registered
    matmul fx_node (``cute_state.matmul_fx_nodes`` non-empty), the
    store value has a backing FX node, the store target is a 2-D
    ``torch.Tensor``, and the chain analyzer accepts the value chain
    (returning ``(chain, anchor)`` for a chain rooted at a tcgen05
    matmul). A chain without steps is spliced where it ends in a dtype
    conversion or is another name of the matmul (``result = acc``); the
    caller stores the matmul itself. Chains the
    analyzer declines (unsupported aux load shapes, reductions, index
    remapping, unsupported store destinations, etc.) leave the analyzer
    returning ``None`` and the splice does not fire — the loud-failure
    backstop then catches them.
    """
    cute_state = state.device_function.cute_state
    if not cute_state.tcgen05.matmul_fx_nodes:
        return None
    if value_node is None:
        return None
    if not isinstance(tensor, torch.Tensor):
        return None
    for result_var, tv in cute_state.tcgen05.store_values.items():
        gepi = tv.grouped_epilogue
        if (
            gepi is not None
            and gepi.sink_kind == "store"
            and gepi.sink_node is state.fx_node
        ):
            rewritten_stmt = _codegen_cute_store_tcgen05_tile(
                state,
                tensor,
                subscript,
                ast_subscript,
                extra_mask,
                result_var,
            )
            if rewritten_stmt is not None:
                state.codegen.allow_dead_assignments_owned_by_nodes(
                    tuple(gepi.owned_nodes)
                )
                stmts = (
                    rewritten_stmt
                    if isinstance(rewritten_stmt, list)
                    else [rewritten_stmt]
                )
                for stmt in stmts:
                    state.add_statement(stmt)
                return ast.Constant(value=None)
    from .aux_tensor import unwrap_terminal_transpose_2d

    unwrapped_value_node, is_store_transposed = unwrap_terminal_transpose_2d(value_node)
    analyzed = analyze_tcgen05_unary_epilogue_chain(
        state,
        unwrapped_value_node,
        output_global_shape=tuple(tensor.shape),
        store_index_nodes=(
            store_tile_index_nodes(state.fx_node) if state.fx_node is not None else None
        ),
    )
    if analyzed is None:
        return None
    chain, anchor = analyzed
    # A terminal conversion alone can have a non-name scalar lowering,
    # e.g. Uint8(Int64(acc)). The fragment cast belongs to the store even
    # when there are no pointwise steps before it. So does the copy that a
    # second name is (``result = acc``): the store's value is not ``acc`` by
    # name, which the caller looked up.
    if not chain.steps and unwrapped_value_node.target not in (
        torch.ops.prims.convert_element_type.default,
        _tracing_ops._new_var,
    ):
        return None
    if is_store_transposed and chain.auxiliary_tensor_loads:
        return None
    anchor_result_var = cute_state.tcgen05.matmul_fx_node_result_vars.get(anchor)
    if anchor_result_var is None:
        return None
    rewritten_stmt = _codegen_cute_store_tcgen05_tile(
        state,
        tensor,
        subscript,
        ast_subscript,
        extra_mask,
        anchor_result_var,
        epilogue_chain=chain,
    )
    if rewritten_stmt is None:
        return None
    # The splice computes these pure operations from TMEM. Their earlier
    # scalar lowering may use the accumulator's placeholder value, whose
    # dtype intentionally does not track intermediate casts. Remove it only
    # when no actual emitted consumer remains; shared CSE values stay live.
    # The chain's rank-0 device scalars (``scale[()]``) are re-read by the
    # splice inside the epilogue role, so their hoisted loads are dead too;
    # left in the prologue they are global reads ahead of every role wait and
    # force ``cute_pdl`` to wait at kernel entry instead of in the roles.
    spliced_nodes = _spliced_value_nodes(unwrapped_value_node, chain)
    if is_store_transposed:
        spliced_nodes = (value_node, *spliced_nodes)
    state.codegen.allow_dead_assignments_owned_by_nodes(spliced_nodes)
    stmts = rewritten_stmt if isinstance(rewritten_stmt, list) else [rewritten_stmt]
    for stmt in stmts:
        state.add_statement(stmt)
    return ast.Constant(value=None)


def _spliced_value_nodes(
    value_node: torch.fx.Node, chain: Tcgen05UnaryEpilogueChain
) -> tuple[torch.fx.Node, ...]:
    """The nodes a spliced store's scalar lowering computed that the epilogue
    recomputes: the pure ancestors of its value, its rank-0 device scalar loads
    (``scale[()]``), and any column-vector or pre-K-loop auxiliary tensor loads
    (which are not suppressed to a post-K-loop placeholder), all of which the
    epilogue re-reads per tile."""
    # Post-K-loop 2-D/rowvec aux loads emit a benign ``load = dtype(0)``
    # placeholder preserved by existing role-local render goldens; colvec loads
    # and any aux load hoisted before a ``_for_loop`` must DCE cleanly so they
    # do not leave lane-loop reads or dead prologue math behind.
    nodes_before_loop: set[torch.fx.Node] = set()
    for node in value_node.graph.nodes:
        if node.op == "call_function" and _tracing_ops.is_for_loop_target(node.target):
            break
        nodes_before_loop.add(node)
    return (
        *_pure_epilogue_ancestors(value_node),
        *(
            leaf.load_node
            for leaf in chain.auxiliary_tensor_loads
            if leaf.broadcast_axis == 2 or leaf.load_node in nodes_before_loop
        ),
        *(
            leaf.source
            for leaf in chain.runtime_scalars
            if isinstance(leaf.source, torch.fx.Node)
        ),
    )


def _try_splice_tcgen05_aux_only_epilogue(
    state: CodegenState,
    tensor: object,
    subscript: list[object] | tuple[object, ...],
    ast_subscript: list[object] | tuple[object, ...],
    extra_mask: ast.AST | None,
    value_node: torch.fx.Node | None,
) -> ast.AST | None:
    """Splice ``out1[tile] = in2[tile].to(torch.float32)``, a store of
    epilogue inputs alone, into the epilogue of the matmul that adopted it
    (``tcgen05_aux_only_store_anchor``).

    Its load is a placeholder (``cutlass.BFloat16(0)``) once the collective
    matmul suppresses the lane loops, and the generic store has no per-element
    coordinates either; the epilogue walks the matmul's output subtiles and
    reads ``in2`` through the accumulator's partition as an auxiliary leaf.
    Returns the splice sentinel, or ``None`` when the store is not adopted.
    """
    if (
        state.fx_node is None
        or value_node is None
        or (anchor := tcgen05_aux_only_store_anchor(state, state.fx_node)) is None
    ):
        return None
    chain = analyze_tcgen05_aux_only_store_chain(state.fx_node)
    if chain is None or extra_mask is not None:
        raise exc.BackendUnsupported(
            "cute",
            f"{state.fx_node.name} lost the proof that adopted it into a "
            "collective matmul's epilogue",
        )
    assert isinstance(tensor, torch.Tensor)  # the adopted store's host tensor
    result_var = state.device_function.cute_state.tcgen05.matmul_fx_node_result_vars[
        anchor
    ]
    rewritten_stmt = _codegen_cute_store_tcgen05_tile(
        state,
        tensor,
        subscript,
        ast_subscript,
        extra_mask,
        result_var,
        epilogue_chain=chain,
    )
    if rewritten_stmt is None:
        raise exc.BackendUnsupported(
            "cute",
            f"{state.fx_node.name} stores epilogue inputs alone beside a "
            "collective matmul, whose epilogue could not render it",
        )
    # The scalar lowering of the value read the placeholder loads; the
    # epilogue re-reads them, so the definitions above them are dead.
    state.codegen.allow_dead_assignments_owned_by_nodes(
        _spliced_value_nodes(value_node, chain)
    )
    stmts = rewritten_stmt if isinstance(rewritten_stmt, list) else [rewritten_stmt]
    for stmt in stmts:
        state.add_statement(stmt)
    return ast.Constant(value=None)


def _try_codegen_tcgen05_staged_epilogue(state: CodegenState) -> tuple[bool, bool]:
    """Handle stores owned by a unified :class:`Tcgen05StagedEpilogue`.

    Earlier stores in the plan are absorbed (``(True, False)``) and the final
    store in graph order emits the complete staged/sub-group epilogue
    (``(True, True)``).
    """
    from .tcgen05.staged_epilogue import codegen_tcgen05_staged_epilogue

    cute_state = state.device_function.cute_state
    store = state.fx_node
    if store is None or not cute_state.tcgen05.matmul_fx_nodes:
        return False, False
    plan = cute_state.tcgen05_staged_epilogue(state.codegen.codegen_graphs, store)
    if plan is None or store not in plan.all_store_nodes:
        return False, False
    state.codegen.allow_dead_assignments_owned_by_nodes(tuple(plan.owned_nodes))
    if store is not plan.final_store:
        return True, False
    result_var = cute_state.tcgen05.matmul_fx_node_result_vars[plan.anchor]
    value = cute_state.get_tcgen05_store_value(
        state.device_function.variable_aliases(result_var)
    )
    if value is None:
        raise exc.BackendUnsupported(
            "cute", "tcgen05 staged epilogue store has no matmul epilogue"
        )
    if store not in cute_state.tcgen05.emitted_staged_stores:
        for stmt in codegen_tcgen05_staged_epilogue(state, plan=plan, value=value):
            state.add_statement(stmt)
        cute_state.tcgen05.emitted_staged_stores.update(plan.all_store_nodes)
    return True, True


def _try_codegen_tcgen05_row_reduction(state: CodegenState) -> ast.AST | None:
    """Emit the store of a tcgen05 row-reduction sink (``tcgen05.row_reduction``).

    The first sink store of an accumulator emits the walk that stores every
    sink of it in its graph; the later ones find their store emitted.
    """
    from .tcgen05.row_reduction_epilogue import codegen_tcgen05_row_reductions
    from .tcgen05.row_reduction_epilogue import tcgen05_rides_embeddable

    cute_state = state.device_function.cute_state
    store = state.fx_node
    if store is None or not cute_state.tcgen05.matmul_fx_nodes:
        return None
    sink = cute_state.tcgen05_row_reduction_sink(state.codegen.codegen_graphs, store)
    if sink is None or sink.store is not store:
        return None
    result_var = cute_state.tcgen05.matmul_fx_node_result_vars[sink.anchor]
    value = cute_state.get_tcgen05_store_value(
        state.device_function.variable_aliases(result_var)
    )
    if value is None:
        raise exc.BackendUnsupported(
            "cute", "tcgen05 row-reduction store has no matmul epilogue"
        )
    rides = cute_state.tcgen05.row_reduction_rides

    def _is_embedded_rider(candidate_sink: Tcgen05RowReductionSink) -> bool:
        ride = rides.get(candidate_sink.store)
        if ride is None:
            return False
        riders = cute_state.tcgen05_row_reduction_riders(
            state.codegen.codegen_graphs, ride.store
        )
        return bool(riders) and tcgen05_rides_embeddable(state, value, riders)

    emitted = cute_state.tcgen05.emitted_row_reduction_stores
    if _is_embedded_rider(sink):
        # The tile store it rides folds it in its own walk, before or after
        # this point (``Tcgen05RowReductionRiders``).
        state.codegen.allow_dead_assignments_owned_by_nodes(
            _spliced_value_nodes(sink.value, sink.chain)
        )
        return ast.Constant(value=None)
    if store not in emitted:
        group = [
            other
            for other in cute_state.tcgen05.row_reduction_sinks[sink.anchor]
            if other.store.graph is store.graph
            and other.store not in emitted
            and not _is_embedded_rider(other)
        ]
        for statement in codegen_tcgen05_row_reductions(state, group, value):
            state.add_statement(statement)
        emitted.update(other.store for other in group)
        # The chain's scalar lowering read the accumulator placeholder; the
        # walk recomputes it from TMEM.
        for other in group:
            state.codegen.allow_dead_assignments_owned_by_nodes(
                _spliced_value_nodes(other.value, other.chain)
            )
    return ast.Constant(value=None)


def _try_codegen_tcgen05_row_scatter(state: CodegenState) -> ast.AST | None:
    """Emit the scatter walk of a tcgen05 row-scatter sink (``tcgen05.row_scatter``).

    Handles both relaxed ``hl.atomic_add(out, [idx[tile_m], tile_n], chain(acc))``
    and indirect row stores ``cache[pos[tile_m], tile_n] = chain(acc)``.
    """
    from .tcgen05.row_scatter_epilogue import codegen_tcgen05_row_scatters

    cute_state = state.device_function.cute_state
    store = state.fx_node
    if store is None or not cute_state.tcgen05.matmul_fx_nodes:
        return None
    sink = cute_state.tcgen05_row_scatter_sink(state.codegen.codegen_graphs, store)
    if sink is None or sink.store is not store:
        return None
    result_var = cute_state.tcgen05.matmul_fx_node_result_vars[sink.anchor]
    value = cute_state.get_tcgen05_store_value(
        state.device_function.variable_aliases(result_var)
    )
    if value is None:
        raise exc.BackendUnsupported(
            "cute", "tcgen05 row-scatter store has no matmul epilogue"
        )
    emitted = cute_state.tcgen05.emitted_row_scatter_stores
    if store not in emitted:
        group = [
            other
            for other in cute_state.tcgen05.row_scatter_sinks[sink.anchor]
            if other.store.graph is store.graph and other.store not in emitted
        ]
        for statement in codegen_tcgen05_row_scatters(state, group, value):
            state.add_statement(statement)
        emitted.update(other.store for other in group)
        for other in group:
            state.codegen.allow_dead_assignments_owned_by_nodes(
                _spliced_value_nodes(other.value, other.chain)
            )
    return ast.Constant(value=None)


def _try_codegen_tcgen05_fragment_epilogue(
    state: CodegenState,
    tensor: object,
    subscript: list[object] | tuple[object, ...],
    ast_subscript: list[object] | tuple[object, ...],
    extra_mask: ast.AST | None,
) -> ast.AST | None:
    plan = state.device_function.cute_state.tcgen05_fragment_epilogue_plan_for_store(
        state.fx_node
    )
    if plan is None:
        return None
    if not isinstance(tensor, torch.Tensor):
        raise exc.BackendUnsupported("cute", "planned tcgen05 store is not a tensor")
    from .device_state import is_deferred_tcgen05_fragment_epilogue

    value_node = state.fx_node.args[2] if state.fx_node is not None else None
    if value_node is not plan.value_node or not is_deferred_tcgen05_fragment_epilogue(
        state.ast_args[2]
    ):
        raise exc.BackendUnsupported(
            "cute",
            "committed tcgen05 thread-local epilogue received the wrong store value",
        )
    result_var = (
        state.device_function.cute_state.tcgen05.matmul_fx_node_result_vars.get(
            plan.anchor
        )
    )
    if result_var is None:
        raise exc.BackendUnsupported(
            "cute", "tcgen05 thread-local epilogue store ran before its MMA anchor"
        )
    rewritten = _codegen_cute_store_tcgen05_tile(
        state,
        tensor,
        subscript,
        ast_subscript,
        extra_mask,
        result_var,
        fragment_epilogue=plan,
    )
    if rewritten is None:
        raise exc.BackendUnsupported(
            "cute", "committed tcgen05 thread-local epilogue could not render its store"
        )
    for statement in rewritten if isinstance(rewritten, list) else [rewritten]:
        state.add_statement(statement)
    return ast.Constant(value=None)


def _try_splice_tcgen05_grouped_tail_epilogue(
    state: CodegenState,
    tensor: object,
    subscript: list[object] | tuple[object, ...],
    ast_subscript: list[object] | tuple[object, ...],
    extra_mask: ast.AST | None,
    value_node: torch.fx.Node | None,
) -> ast.AST | None:
    """Splice grouped preserve-output M/N tail stores into tcgen05."""
    cute_state = state.device_function.cute_state
    if not cute_state.tcgen05.matmul_fx_nodes:
        return None
    if value_node is None or state.fx_node is None:
        return None
    if not isinstance(tensor, torch.Tensor):
        return None
    grouped_tail = cute_state.grouped_tail_proof_for_store(state.fx_node)
    if grouped_tail is None:
        return None
    if grouped_tail.store_mask is not None:
        if extra_mask is None or state.fx_node.args[3] is not grouped_tail.store_mask:
            return None
        # The proved grouped scheduler/store extent owns this exact M/N mask.
        # Its producer nodes are removed after the collective store is emitted.
        extra_mask = None
    anchor_result_var = cute_state.tcgen05.matmul_fx_node_result_vars.get(
        grouped_tail.anchor
    )
    if anchor_result_var is None:
        return None
    rewritten_stmt = _codegen_cute_store_tcgen05_tile(
        state,
        tensor,
        subscript,
        ast_subscript,
        extra_mask,
        anchor_result_var,
        grouped_tail_epilogue=grouped_tail,
    )
    if rewritten_stmt is None:
        return None
    state.codegen.remove_statements_owned_by_nodes(grouped_tail.producer_nodes)
    stmts = rewritten_stmt if isinstance(rewritten_stmt, list) else [rewritten_stmt]
    for stmt in stmts:
        state.add_statement(stmt)
    return ast.Constant(value=None)


@dataclasses.dataclass(frozen=True)
class _TopkStoreLanes:
    """A store of a ``topk`` result: each thread's ``k`` lanes hold its
    selected values (``cute_topk_lane_expr`` counts them, along the block
    ``sorted_row``), so the store is guarded by ``lane < k`` and, past a
    partial tile, ``bound``.

    A top-1 that every lane holds (``every_lane_holds_a_top_1``) has no
    ``lane_expr``: each lane stores the column that the store's own index gives.
    ``column`` is the lane whose column is stored, None where that index gives it."""

    lane_expr: str | None
    k: int
    bound: str | None
    sorted_row: int
    column: str | None

    @property
    def mask(self) -> str | None:
        if self.lane_expr is None:
            return self.bound
        mask = f"({self.lane_expr}) < {self.k}"
        if self.bound is not None:
            mask = f"{mask} and {self.bound}"
        return mask


def _bounds_of_unmasked_rows(
    state: CodegenState, tensor: torch.Tensor, subscript: Sequence[object]
) -> str | None:
    """The bounds of the rows that slices of ``subscript`` address and that have no
    mask, as one of a static power of two.  Beside a root loop with a wider row the
    launch has more threads than such a row has columns."""
    env = CompileEnvironment.current()
    sizes, block_ids = _subscript_slot_dims(state, tensor, subscript)
    terms = [
        f"({index}) < {state.device_function.literal_expr(size)}"
        for size, block_id in zip(sizes, block_ids, strict=True)
        if block_id is not None
        and env.block_sizes[block_id].reduction
        and _cute_active_mask_var(state, block_id) is None
        and (index := _cute_active_index_var(state, block_id)) is not None
    ]
    return " and ".join(terms) or None


def _bounds_of_positions(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    expressions: Sequence[object],
    index_exprs: Sequence[str],
) -> list[str]:
    """Both bounds of each non-slice position of a store that fills
    additional columns of a top-1 or planes beside a loaded index.

    Other stores have the upper bound alone, and none beside the mask of a tile
    (KNOWN_GAPS.md, index-tensor-out-of-bounds).  But where one lane stores the top-1
    through ``positions[row, :]``, only its first position counts, and the others may be
    -1, or past the end.  They are compared as they are: an address has 32 bits, and is 0
    in a dim of one element."""
    env = CompileEnvironment.current()
    terms = []
    dims = [at for at, entry in enumerate(subscript) if entry is not None]
    for dim, (at, address) in enumerate(zip(dims, index_exprs, strict=True)):
        entry, size = subscript[at], tensor.shape[dim]
        if not isinstance(entry, (torch.SymInt, torch.Tensor)):
            continue
        tile = _get_tile_with_offset_info(entry, state.fx_node, at)
        # (``tile.id`` is one place for all lanes.)
        block = None if tile is None else tile.block_id
        if isinstance(entry, torch.SymInt) and is_block_size_index(entry):
            block = env.get_block_id(entry)
        if isinstance(entry, torch.Tensor) and tile is None:
            expression = expressions[at]
            assert isinstance(expression, ast.AST)
            position = state.codegen.lift(expression, dce=True, prefix="position").id
        elif block is not None and (lane := _cute_active_index_var(state, block)):
            offset = state.device_function.literal_expr(
                0 if tile is None else tile.offset
            )
            position = f"({lane}) + ({offset})"
        else:
            position = address
        limit = state.device_function.literal_expr(size)
        wide = f"cutlass.Int64({position})"
        terms.append(f"(0 <= {wide} and {wide} < cutlass.Int64({limit}))")
    return terms


def _compressed_split_bounds(
    state: CodegenState,
    tensor: torch.Tensor,
    indices: list[str],
    mask: str | None,
) -> str | None:
    if not state.device_function.cute_state.split_store_owners:
        return mask
    if len(indices) != tensor.ndim or "None" in indices:
        raise exc.BackendUnsupported(
            "cute",
            "compressed split requires scalar coordinates for every indexed tensor",
        )
    terms = [mask] if mask is not None else []
    for dim, index in enumerate(indices):
        size = _cute_tensor_dim_size_expr(state, tensor, dim)
        terms.append(f"(0 <= ({index}) and ({index}) < {size})")
    return " and ".join(f"({term})" for term in terms) or None


def _plane_load(
    state: CodegenState,
    node: torch.fx.Node,
    axis: int,
    lane: str,
    extent: int | torch.SymInt,
    renames: dict[str, str],
) -> ast.AST | None:
    """Read the same logical slice at the plane position. Keep the lane
    mask, which still bounds the column table, and substitute the plane's
    own predicate for a varying extra mask.
    """
    site = node.meta.get(CUTE_SCALAR_LOAD_SITE_META)
    source, index = node.args[:2]
    if (
        not isinstance(site, CuteScalarLoadSite)
        or not isinstance(source, torch.fx.Node)
        or not isinstance(index, (list, tuple))
    ):
        return None
    tensor = source.meta["val"]
    positions = value_dim_positions(index)
    if axis >= len(positions):
        return None
    pos = positions[axis]
    dim = indexed_dims(tensor.ndim, index)[pos]
    idx = index[pos]
    if dim is None or not isinstance(idx, slice):
        return None
    idx = map_arg(idx, lambda n: n.meta["val"])
    env = CompileEnvironment.current()
    if not env.known_equal(compute_slice_size(idx, tensor.size(dim)), extent):
        return None
    coords = list(site.index_exprs)
    coords[dim] = _cute_slice_index_expr(state, idx, lane)
    read = _cute_scalar_load_expr(
        site.tensor_name, coords, tensor.dtype, eviction_suffix=site.eviction_suffix
    )
    expr = _cute_masked_value_expr(
        read,
        site.mask_expr,
        dtype=tensor.dtype,
        zero=_cute_scalar_storage_dtype(tensor.dtype),
    )
    if renames and not renames.keys() <= names_read(expr):
        return None
    return rename_names(expr, renames)


def _store_column_operand(
    state: CodegenState,
    positions: Sequence[int],
    peer: CuteDimResolution,
    lane: str,
    extent: int | torch.SymInt,
) -> _PlaneOperands | None:
    """Keep each lane's value when another lane could change its source.

    If only a single index uses the column, walk the read-only table
    instead. The value and predicate must broadcast over that column.
    """
    from .view_ops import _tensor_written_anywhere

    user = state.fx_node
    assert user is not None
    index = user.args[1]
    assert isinstance(index, (list, tuple))
    table = index[peer.pos]
    subscript = state.proxy_arg(1)
    assert isinstance(subscript, (list, tuple))
    if (
        not isinstance(table, torch.fx.Node)
        or table.target is not load
        or table.meta["val"].ndim != 1
        or table.meta["val"].dtype not in (torch.int32, torch.int64)
        or not _store_can_read_the_source(state, table, user)
        or _tensor_written_anywhere(state.codegen, table)
        or any(
            pos != peer.pos and isinstance(entry, torch.Tensor)
            for pos, entry in enumerate(subscript)
        )
        or peer.pos not in positions
    ):
        return None
    offset = positions.index(peer.pos) - len(positions)
    for arg in user.args[2:4]:
        if (
            isinstance(arg, torch.fx.Node)
            and isinstance(value := arg.meta.get("val"), torch.Tensor)
            and (axis := value.ndim + offset) >= 0
            and not _cute_constant_along(arg, axis)
        ):
            return None
    expr = _plane_load(state, table, 0, lane, extent, {})
    if expr is None:
        return None
    name = state.device_function.new_var("column", dce=True)
    state.codegen.allow_dead_assignments_owned_by_nodes((table,))
    return _PlaneOperands(
        [statement_from_string(f"{name} = {{read}}", read=expr)],
        None,
        None,
        (peer.pos, name),
    )


def _plane_pointwise(
    state: CodegenState,
    node: torch.fx.Node,
    arguments: dict[torch.fx.Node, str],
    body: list[ast.stmt],
) -> str | None:
    """Lower a pointwise op whose plane and column inputs share a scalar name."""
    from torch._inductor.virtualized import V

    from .scalar_lowering import scalar_lowering_context

    if not _cute_pointwise(node.target):
        return None
    cg = state.codegen
    exchanged = state.device_function.exchanged_operands.get(node, {})
    if arguments.keys() & exchanged.keys():
        return None
    operands = {
        arg: expr_from_string(arguments[arg])
        if arg in arguments
        else exchanged.get(arg, state.env[arg])
        for arg in node.all_input_nodes
    }
    ctx = scalar_lowering_context(cg, operands)
    with cg.set_statements(cast("list[ast.AST]", body)), V.set_current_node(node):
        result = node.meta["lowering"].codegen(ctx, node)
        if not isinstance(result, ast.expr):
            return None
        return cg.lift(result, prefix="plane_value", dce=True).id


def _store_plane_operands(
    state: CodegenState,
    positions: Sequence[int],
    dim: CuteDimResolution,
    peer: CuteDimResolution,
    lane: str,
    extent: int | torch.SymInt,
) -> _PlaneOperands | None:
    """Evaluate the varying value and mask at one plane of a store.

    A load can feed both the plane and the column (or a reduction). Keep
    its original result for the other uses. Follow each plane operand back
    through views and pointwise operations, copying just the assignments
    that depend on the new scalar reads, with their original conversions.
    """
    from .view_ops import _may_write_loaded_tensor
    from .view_ops import _tensor_written_anywhere
    from .view_ops import _tensor_written_until

    user = state.fx_node
    assert user is not None
    cg = state.codegen
    body: list[ast.stmt] = []
    pending: list[tuple[object, int]] = []

    def operand(arg: object, offset: int) -> torch.fx.Node | None:
        if (
            isinstance(arg, torch.fx.Node)
            and isinstance(value := arg.meta.get("val"), torch.Tensor)
            and value.ndim + offset >= 0
        ):
            pending.append((arg, value.ndim + offset))
            return arg
        return None

    offset = positions.index(dim.pos) - len(positions)
    value = operand(user.args[2], offset)
    mask = operand(user.args[3], offset)
    grid = cg.current_grid_state
    serial = grid is not None and dim.block_id in grid.lane_loop_blocks
    walk_columns = False
    # Map the logical plane to each producer's dimension. A missing
    # dimension broadcasts, as does an operand of size one.
    axes: dict[torch.fx.Node, int] = {}
    inputs: dict[torch.fx.Node, set[object]] = {}
    while pending:
        node, axis = pending.pop()
        if not isinstance(node, torch.fx.Node):
            return None
        if node in axes:
            if axes[node] != axis:
                return None
            continue
        needs = _cute_constant_along_needs(node, axis)
        if needs is not None:
            if not needs:
                continue
            pending.extend(needs)
            inputs[node] = {arg for arg, _ in needs}
        elif node.target is load:
            if _tensor_written_until(cg, node, user):
                # An intervening write leaves the original lane's value
                # intact. An alias of the destination itself may race.
                if (
                    not CompileEnvironment.current().storage_facts_enforced
                    or _may_write_loaded_tensor(user, node)
                ):
                    return None
                walk_columns = True
            # A write before the load or after the store can interleave
            # with other positions of a row split across serial lanes.
            elif serial and _tensor_written_anywhere(cg, node):
                walk_columns = True
            predicate = operand(node.args[2], axis - node.meta["val"].ndim)
            inputs[node] = {predicate} if predicate is not None else set()
        else:
            return None
        axes[node] = axis

    if walk_columns:
        return _store_column_operand(state, positions, peer, lane, extent)

    # Use a new name only on edges that actually carry the plane.
    # A different use of the same load can still need its column.
    replacements: dict[torch.fx.Node, str] = {}
    for node in user.graph.nodes:
        if node not in axes:
            continue
        _, result = cg.codegen_result_for_node(node)
        if not isinstance(result, ast.Name):
            return None
        arguments = {
            arg: replacements[arg]
            for arg in node.all_input_nodes
            if arg in inputs[node] and arg in replacements
        }
        renames: dict[str, str] = {}
        collision = False
        for arg in node.all_input_nodes:
            _, original = cg.codegen_result_for_node(arg)
            if isinstance(original, ast.Name):
                # A size-one axis can appear in the dependency walk but
                # broadcast the original column value over every plane.
                target = arguments.get(arg, original.id)
                if renames.setdefault(original.id, target) != target:
                    collision = True
        renames = {old: new for old, new in renames.items() if old != new}
        if collision:
            # Renaming the copied statement would replace both views.
            name = _plane_pointwise(state, node, arguments, body)
            if name is None:
                return None
            replacements[node] = name
        elif node.target is load:
            expr = _plane_load(state, node, axes[node], lane, extent, renames)
            if expr is None:
                return None
            name = state.device_function.new_var("plane_load", dce=True)
            body.append(statement_from_string(f"{name} = {{read}}", read=expr))
            replacements[node] = name
        elif renames:
            # A view can return its operand's name without an assignment.
            for block, stmt in cg.statements_owned_by_node(node):
                if names_read(stmt).isdisjoint(renames):
                    continue
                name = assigned_name(stmt)
                if name is None or block is not cg.statements_stack[-1]:
                    return None
                renames[name] = state.device_function.new_var("plane_value", dce=True)
                body.append(rename_names(cast("ast.stmt", clone_ast(stmt)), renames))
            if result.id not in renames:
                return None
            replacements[node] = renames[result.id]

    if not replacements:
        return None
    cg.allow_dead_assignments_owned_by_nodes(tuple(replacements))
    return _PlaneOperands(
        body,
        replacements.get(value) if value is not None else None,
        replacements.get(mask) if mask is not None else None,
    )


def _load_access_site(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    ast_subscript: list[object] | tuple[object, ...],
    extra_mask: ast.AST | None,
) -> AccessSite:
    """The ``AccessSite`` of an ``hl.load``: an inactive full slice reads
    ``None`` (a ``T[...]`` subscript form), a singleton one ``0``; the mask
    is bound to the same axes that supply the addresses
    (``_cute_resolved_load_mask``)."""
    tensor_name = state.device_function.tensor_arg(tensor).name
    index_exprs = _cute_index_exprs(
        state,
        subscript,
        ast_subscript,
        tensor=tensor,
        inactive_slice_expr="None",
        inactive_singleton_slice_expr="0",
    )
    regions = _cute_access_regions(state, subscript, tensor)
    # Under ``cute_guarded_lanes`` and ``cute_vloop_sink`` a gathered
    # coordinate that the masks of its tiles keep inside its dim carries no
    # bound of its own (the sink can then load the gather in packets).
    guarded = state.config.config.get("cute_guarded_lanes") is True
    sink = state.config.config.get("cute_vloop_sink") is True
    # Neither does one that a rolled row steps through: each of its packets would
    # repeat the bound.
    indexed = _steps_through_a_rolled_row(state, tensor, subscript)
    proven_index_bounds = (
        proven_gather_positions(
            state,
            tensor,
            subscript,
            through_loop_inputs=indexed,
            in_rolled_row=indexed,
            require_nonnegative=protect_numeric_coordinates(state),
        )
        if guarded or sink or indexed
        else frozenset()
    )
    if proven_index_bounds and sink and not guarded and not indexed:
        # The knob shaped this mask: where nothing sinks, the kernel is
        # generated again with the knob off, bounds and all
        # (``VloopSinkNotApplied``).
        state.device_function.cute_state.lanes.vloop_sink_shaped_code = True
    # Under ``cute_predicated_element_loads`` neither does one whose bound
    # the load's own ``extra_mask`` states.
    if state.config.config.get("cute_predicated_element_loads") is True:
        proven_index_bounds |= mask_bounded_gather_positions(
            state,
            tensor,
            subscript,
            require_nonnegative=protect_numeric_coordinates(state),
        )
    mask_expr = _cute_resolved_load_mask(
        state, tensor, subscript, index_exprs, extra_mask, proven_index_bounds
    )
    mask_expr = _compressed_split_bounds(state, tensor, index_exprs, mask_expr)
    return AccessSite(tensor_name, index_exprs, regions, mask_expr)


def _steps_through_a_rolled_row(
    state: CodegenState, tensor: torch.Tensor, subscript: Sequence[object]
) -> bool:
    """Whether an index tensor of a load of ``tensor`` spans a rolled row that takes
    packets through an index (``_rolled_vector_row``)."""
    env = CompileEnvironment.current()
    return state.config.config.get("cute_indexed_packets") is True and any(
        (block_id := env.resolve_block_id(size)) is not None
        # (Only a rolled row has a loop.  A block of a constant branch that is not
        # taken has no strategy to ask for.)
        and state.codegen.active_device_loops.get(block_id)
        and _rolled_vector_row(state, _cute_lane_strategy(state, block_id), tensor)
        for index in subscript
        if isinstance(index, torch.Tensor)
        for size in index.shape
    )


def _note_uneven_tile(state: CodegenState, subscript: Sequence[object]) -> None:
    """Record the lane loop of a flattened tile whose vector lanes do not divide its
    elements, as 4 lanes in a tile of ``[1021, 1021]``.

    Its last packet is partial, so no access has a packet of its own.
    ``vectorize_affine_tile_lanes`` makes packets of what steps by one from lane to
    lane, with a branch for the last one.  It sees no such step in a row and a column::

        indices_1 = offsets_0_1 % 1021
        indices_0 = offsets_0_1 // 1021
        load = (x.iterator + indices_0 * x.layout.stride[0] + indices_1 * ...).load()

    so it is told which offset they are made of (``UnevenTile``), if that fits an Int32.
    With indices of any other type that pass makes no packet."""
    from ..tile_strategy import PerThreadFlattenedTileStrategy

    env = CompileEnvironment.current()
    # (``x[tile_y, tile_x, None]`` steps by one as well.)
    last = next((index for index in reversed(subscript) if index is not None), None)
    block_id = env.get_block_id(last) if isinstance(last, torch.SymInt) else None
    if block_id is None:
        return
    strategy = _cute_lane_strategy(state, block_id)
    context = lane_context(state, block_id)
    if (
        not isinstance(strategy, PerThreadFlattenedTileStrategy)
        or context is None
        or context.vec_lane_var is None
    ):
        return
    blocks = [env.block_sizes[one] for one in strategy.block_ids]
    # (The packets check each length at the launch, so the one of the trace will do.)
    if math.prod(block.size_hint() for block in blocks) % context.vec_width == 0:
        return
    extents = [env.specialize_expr(block.numel) for block in blocks]
    numel = sympy.Mul(*extents)
    tile = UnevenTile()
    if (
        context.flat_multi
        and isinstance(numel, sympy.Integer)
        and int(numel) < 1 << 31
        and list(strategy.loop_order) == list(range(len(strategy.block_ids)))
        # (Inductor traces an input whose stride the graph keeps symbolic with a
        # stride of 1, and launches the code with others: ``traced_strides_hold``.)
        and not env.symbolic_stride_sources
    ):
        tile = UnevenTile(
            strategy.offset_var(block_id),
            tuple(map(strategy.index_var, strategy.block_ids)),
            tuple(int(cast("sympy.Integer", extent)) for extent in extents),
        )
    state.device_function.cute_state.lanes.uneven_tiles[context.vec_lane_var] = tile


def _storage_byte_view(node: torch.fx.Node) -> bool:
    from ..aten_lowering import is_full_slice
    from .handler_ops import _SAME_ELEMENTS

    if node.target is torch.ops.aten.view.dtype:
        source = node.args[0]
        return (
            node.args[1] is torch.bool
            and isinstance(source, torch.fx.Node)
            and source.meta["val"].dtype is torch.bool
        )
    return (
        is_full_slice(node)
        or node.target in _SAME_ELEMENTS
        or node.target
        in (
            torch.ops.aten.contiguous.default,
            torch.ops.aten.t.default,
            torch.ops.aten.transpose.int,
            torch.ops.aten._unsafe_view.default,
        )
    )


def _needs_bool_byte(node: torch.fx.Node) -> bool:
    """Only keep a second value when a view observes the stored bits."""
    return any(
        (user.target is torch.ops.aten.view.dtype and user.args[1] is not torch.bool)
        or (_storage_byte_view(user) and _needs_bool_byte(user))
        for user in node.users
    )


def _tuple_byte_inputs(
    call: torch.fx.Node, index: int, device_function: DeviceFunction
) -> list[torch.fx.Node]:
    """The inputs that can feed one result, including earlier scan steps."""
    from ...language.reduce_ops import _reduce
    from ...language.scan_ops import _associative_scan

    if call.target not in (_associative_scan, _reduce):
        return call.all_input_nodes
    graph_id, inputs = call.args[:2]
    assert isinstance(graph_id, int) and isinstance(inputs, (tuple, list))
    graph = device_function.codegen.codegen_graphs[graph_id].graph
    (output,) = graph.find_nodes(op="output")
    results = torch.utils._pytree.tree_leaves(output.args)
    # A scan seeds result i from input i. The combine can also read other
    # streams: left and right placeholder j both lead to input and result j.
    arguments = graph.find_nodes(op="placeholder")
    streams = {arg: i % len(inputs) for i, arg in enumerate(arguments)}
    needed = {index}
    pending = [results[index]]
    seen: set[torch.fx.Node] = set()
    while pending:
        value = pending.pop()
        if not isinstance(value, torch.fx.Node) or value in seen:
            continue
        seen.add(value)
        if value in streams:
            slot = streams[value]
            needed.add(slot)
            pending.append(results[slot])
        elif value.target is torch.ops.aten.where.self:
            # where(mask, a, b) can pass on a or b, never the byte of mask.
            pending.extend(value.args[1:3])
        elif _storage_byte_view(value):
            pending.append(value.args[0])
    return [cast("torch.fx.Node", inputs[i]) for i in needed]


def _joined_representations(
    node: torch.fx.Node, device_function: DeviceFunction, dtype: torch.dtype
) -> set[bool]:
    """What can reach this value through loops and branches: a storage byte
    (True), a value computed in its own dtype (False), or both."""
    from ..device_ir import NodeArgsGraphInfo
    from ..device_ir import control_flow_child_graph_ids
    from ..node_masking import if_result_source

    found: set[bool] = set()
    pending = [node]
    seen: set[torch.fx.Node] = set()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        if value.op == "placeholder":
            info = device_function.graph_info(value.graph)
            if not isinstance(info, NodeArgsGraphInfo):
                # What the argument of any other graph stands for is not
                # known. Decline a bool and keep Float8E4M3FN(value).
                found.add(dtype is torch.bool)
                continue
            outer = info.placeholder_to_outer_arg(value)
            pending.append(outer)
            # From iteration two on, a carried argument holds the update,
            # e.g. flags = x.view(bool), even if initially flags = x > 0.
            for phi in outer.users:
                if phi.target is not _tracing_ops._phi or phi.args[0] is not outer:
                    continue
                update = phi.args[1]
                if (
                    isinstance(update, torch.fx.Node)
                    and update.target is operator.getitem
                ):
                    loop = update.args[0]
                    if (
                        isinstance(loop, torch.fx.Node)
                        and loop.target is not _tracing_ops._if
                        and info.graph_id in control_flow_child_graph_ids(loop)
                    ):
                        pending.append(update)
        elif value.target is _tracing_ops._phi or (
            # Each thread keeps one of the two rows of hl.join(a, b).
            dtype is torch.float8_e4m3fn and value.target is view_ops.join
        ):
            pending.extend(value.all_input_nodes)
        elif value.target is operator.getitem:
            call, index = value.args
            if not isinstance(call, torch.fx.Node) or not isinstance(index, int):
                found.add(True)
                continue
            children = control_flow_child_graph_ids(call)
            if not children:
                # torch.sort reads its keys as x[row, k], a Float8E4M3FN.
                # hl.split loads the byte of a pair element again.
                if dtype is torch.float8_e4m3fn and call.target is not view_ops.split:
                    found.add(False)
                    continue
                # A split or tuple scan can exchange a computed predicate
                # (x > 0) or a stored byte (x.view(bool)). Only the latter
                # would change bits when staged as Uint8(predicate).
                for arg in _tuple_byte_inputs(call, index, device_function):
                    tensor = arg.meta.get("val")
                    if isinstance(tensor, torch.Tensor) and tensor.dtype is dtype:
                        pending.append(arg)
                continue
            graphs = device_function.codegen.codegen_graphs
            if call.target is _tracing_ops._if:
                source = if_result_source(call, index, graphs)
                if source is None:
                    continue
                if isinstance(source, torch.fx.Node):
                    pending.append(source)
                    continue
                graph_id, index = source
            else:
                graph_id = children[1 if call.target is _tracing_ops._while_loop else 0]
            (output,) = graphs[graph_id].graph.find_nodes(op="output")
            result = torch.utils._pytree.tree_leaves(output.args)[index]
            if isinstance(result, torch.fx.Node):
                pending.append(result)
        elif _storage_byte_view(value):
            pending.append(cast("torch.fx.Node", value.args[0]))
        elif value.target is load:
            # A pointer table gives a typed Float8E4M3FN. A loop can
            # assign it as-is. An ordinary E4M3 load gives a Uint8.
            found.add(dtype is torch.bool or not isinstance(value.args[0], tuple))
        else:
            # A byte viewed as bool keeps its storage separately. A view
            # into E4M3 already produces a typed Float8E4M3FN bitcast.
            found.add(dtype is torch.bool and value.target is torch.ops.aten.view.dtype)
    return found


def bool_byte_source(
    node: torch.fx.Node,
    env: Mapping[torch.fx.Node, object],
    device_function: DeviceFunction,
) -> torch.fx.Node | None:
    """A copy can give a scalar a new name. A shape change must pass it through."""
    same_thread = True
    while _storage_byte_view(node):
        parent = node.args[0]
        if not isinstance(parent, torch.fx.Node):
            return None
        if node.target not in (
            _tracing_ops._new_var,
            torch.ops.aten.clone.default,
            torch.ops.aten.lift_fresh_copy.default,
            torch.ops.aten.contiguous.default,
        ):
            same_thread &= env.get(parent) is not None and env.get(parent) is env.get(
                node
            )
        node = parent
    # A loop captures `flags = byte != 0` alone. Staging Uint8(flags)
    # in the child would silently turn 0x80 into 1.
    if (
        node.op == "placeholder" or node.target in (_tracing_ops._phi, operator.getitem)
    ) and True in _joined_representations(node, device_function, torch.bool):
        raise exc.BackendUnsupported(
            "cute", "captured bool or exchanged bool without its storage byte"
        )
    # A numeric-to-bool view introduces its own storage byte. An identity
    # bool view was transparent to the walk above.
    if (
        node.target not in (load, torch.ops.aten.view.dtype)
        or node.meta["val"].dtype is not torch.bool
    ):
        return None
    if not same_thread:
        raise exc.BackendUnsupported("cute", "bool byte moved between threads")
    return node


def _load_bool_byte(state: CodegenState, read: str, mask: str | None) -> ast.AST:
    assert state.fx_node is not None
    raw = _cute_masked_value_expr(read, mask, dtype=torch.uint8, zero="cutlass.Uint8")
    return preserve_bool_byte(state.codegen, state.fx_node, raw)


def preserve_bool_byte(cg: GenerateAST, node: torch.fx.Node, raw: ast.AST) -> ast.AST:
    # Keep the byte before the predicate conversion. For a stored 0x80,
    # `byte != 0` is true but `Uint8(byte != 0)` would give 1.
    byte = cg.device_function.new_var("bool_byte")
    cg.add_statement(statement_from_string(f"{byte} = {{value}}", value=raw))
    cute_codegen_state(cg).bool_storage_bytes[node] = byte
    return expr_from_string(f"{byte} != cutlass.Uint8(0)")


def is_raw_e4m3fn_load_value(node: object, device_function: DeviceFunction) -> bool:
    """Does this E4M3 value still hold the byte loaded by CuTe?

    Its uses reinterpret a loaded ``cutlass.Uint8``. The constructor
    ``Float8E4M3FN(row)`` would convert the number, 0x01 to 0x38, and
    NVVM has no such conversion.
    """
    from ..inductor_lowering_extra import value_before_copies

    while isinstance(node, torch.fx.Node):
        if node.target is load:
            val = node.meta.get("val")
            return isinstance(val, torch.Tensor) and val.dtype is torch.float8_e4m3fn
        if _storage_byte_view(node) and node.args:
            node = node.args[0]
            continue
        # A read-only capture of x[t, :] still holds a Uint8. Emit
        # row.bitcast(Uint8), including through a no-op full slice.
        if node.op == "placeholder":
            source = value_before_copies(node, device_function)
            if source is not None:
                node = source
                continue
        if node.op != "placeholder" and node.target not in (
            _tracing_ops._phi,
            operator.getitem,
            view_ops.join,
        ):
            return False
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.dtype is not torch.float8_e4m3fn:
            return False
        # row = x[t, :] on every path stays a Uint8, and q = q * 0.5
        # with a computed seed stays a Float8E4M3FN(q). No single
        # expression reads a row that is x[t, :] on one path only.
        found = _joined_representations(node, device_function, torch.float8_e4m3fn)
        if len(found) > 1:
            raise exc.BackendUnsupported(
                "cute", "E4M3 value that is a loaded byte on some paths only"
            )
        return found == {True}
    return False


def _store_access_site(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    ast_subscript: list[object] | tuple[object, ...],
    extra_mask: ast.AST | None,
) -> tuple[AccessSite, bool, _TopkStoreLanes | None, _SliceLoops]:
    """Build the address, mask, topk guard and broadcast loops of a store.

    The flag disables packet stores when an ``hl.split`` view or a broadcast
    loop replaced an address. The mask uses the original lane for a pair
    of equal slices, even when a loop takes over one of the two.
    """
    tensor_name = state.device_function.tensor_arg(tensor).name
    resolution = _cute_resolve_subscript(
        state,
        subscript,
        ast_subscript,
        tensor=tensor,
        inactive_singleton_slice_expr="0",
        for_store=True,
    )
    index_exprs = resolution.index_exprs
    # Regions come from the subscript as written: a re-addressed full-slice
    # dim (below) stays inside the slice's extent, so they remain an
    # over-approximation of the elements this store touches.
    regions = _cute_access_regions(state, subscript, tensor)
    mask_subscript: list[object] | tuple[object, ...] = subscript
    if state.fx_node is not None and len(state.fx_node.args) > 2:
        mask_subscript = _apply_cute_value_coord_meta(
            state, tensor, subscript, index_exprs, state.fx_node.args[2]
        )
    value_readdressed = mask_subscript != list(subscript)
    topk: _TopkStoreLanes | None = None
    if state.fx_node is not None and len(state.fx_node.args) > 2:
        value_node = state.fx_node.args[2]
        if (value_node := _cute_topk_output(value_node)) is not None:
            assert isinstance(value_node.args[0], torch.fx.Node)
            topk_lane_expr = value_node.args[0].meta.get("cute_topk_lane_expr")
            topk_k = value_node.args[0].meta.get("cute_topk_k")
            if isinstance(topk_k, int):
                sorted_row = value_node.args[0].meta["cute_sort_axis"].block_id
                column = None
                if topk_lane_expr is None:
                    bound = _bounds_of_unmasked_rows(state, tensor, subscript)
                else:
                    index_exprs, bound, column = _cute_topk_store_index_exprs(
                        state, tensor, index_exprs, value_node, topk_lane_expr
                    )
                if column is None:
                    bounds = _bounds_of_positions(
                        state, tensor, subscript, ast_subscript, index_exprs
                    )
                    bounds += [] if bound is None else [bound]
                    bound = " and ".join(bounds) or None
                topk = _TopkStoreLanes(
                    topk_lane_expr, topk_k, bound, sorted_row, column
                )
    # A full slice the value did not re-address is masked by the axis that
    # supplies its address, as a load's is (``_cute_resolve_full_slices``).
    mask_subscript = _cute_resolve_full_slices(
        state, tensor, mask_subscript, index_exprs, "store"
    )
    split = state.device_function.cute_state.split_store_owners
    original_indices = index_exprs.copy() if split else index_exprs
    loops = _store_slice_loops(
        state, tensor, resolution, index_exprs, allow_plane=topk is None and not split
    )
    for loop in loops:
        if loop.plane is None:
            continue
        if loop.plane.column is not None:
            pos, name = loop.plane.column
            ast_subscript = list(ast_subscript)
            ast_subscript[pos] = expr_from_string(name)
            state = state._replace(
                ast_args=[state.ast_args[0], ast_subscript, *state.ast_args[2:]]
            )
        if loop.plane.mask is not None:
            extra_mask = expr_from_string(loop.plane.mask)
    mask_expr = _cute_combined_mask(
        state, mask_subscript, extra_mask, tensor=tensor, for_store=True
    )
    if topk is None:
        _, slot_blocks = _subscript_slot_dims(state, tensor, subscript)
        for block_id in slot_blocks:
            active = (
                None
                if block_id is None
                else state.codegen.active_device_loops.get(block_id)
            )
            if active and (
                own := row_of_ranks_guard(state.codegen, active[-1].strategy)
            ):
                mask_expr = f"({mask_expr}) and ({own})" if mask_expr else own
    mask_expr = _compressed_split_bounds(state, tensor, original_indices, mask_expr)
    if any(loop.index_peer for loop in loops):
        # The slice mask bounds the table position, not the column it
        # contains. Check the index before narrowing the address.
        terms = _bounds_of_positions(
            state, tensor, subscript, ast_subscript, index_exprs
        )
        if mask_expr:
            terms.append(mask_expr)
        mask_expr = " and ".join(terms) or None
    _note_uneven_tile(state, subscript)
    site = AccessSite(tensor_name, index_exprs, regions, mask_expr)
    return site, value_readdressed or bool(loops), topk, loops


@_decorators.codegen(store, "cute")
def _(state: CodegenState) -> ast.AST:
    def drain_deferred_rebound_checks() -> None:
        # The pointwise checks deferred to the epilogue classifier, for this
        # chain's ancestors only: another chain's store keeps the first word.
        run_deferred_rebound_checks(
            state.codegen,
            _pure_epilogue_ancestors(value_node)
            if isinstance(value_node, torch.fx.Node)
            else (),
        )

    def finish_tcgen05_store() -> None:
        # A tcgen05 store path accepted the chain: a re-bound value has no
        # per-thread element to exchange, and the pointwise checks deferred
        # to the classifier run now.
        if rebound_tcgen05:
            raise tcgen05_rebound_store_error(state, rebound)
        drain_deferred_rebound_checks()

    state = resolve_tensor_index_args(state)
    tensor = state.proxy_arg(0)
    subscript = state.proxy_arg(1)
    assert isinstance(subscript, (list, tuple))
    ast_subscript = state.ast_args[1]
    assert isinstance(ast_subscript, (list, tuple))
    raw_value = state.ast_args[2]
    # One rounding of float scalars stored to a float tensor: the float
    # rounding, with no Int64 in between (a whole float from 2**63 is
    # itself; ``DeviceFunction.float_rounding_expr``).
    float_rounding: ast.AST | None = None
    if isinstance(tensor, torch.Tensor) and tensor.dtype.is_floating_point:
        rounding_text = state.device_function.float_rounding_expr(
            state.proxy_arg(2), raw_value
        )
        if rounding_text is not None:
            float_rounding = expr_from_string(rounding_text)
            raw_value = float_rounding
    extra_mask = state.ast_args[3]
    if (
        state.fx_node is not None
        and (
            owner := state.device_function.cute_state.split_store_owners.get(
                state.fx_node
            )
        )
        is not None
    ):
        from .cute_mma import _add_alias_plan
        from .cute_mma import _host_tensor_loads_and_stores
        from .cute_mma import grouped_sink_alias_plan
        from .cute_reshape import _get_block_local_coord
        from .state import cute_codegen_state

        assert isinstance(tensor, torch.Tensor)
        reads, _stores = _host_tensor_loads_and_stores(state.codegen)
        alias = grouped_sink_alias_plan(
            state.codegen,
            state.device_function,
            tensor,
            additional_reads=[read for _, read in reads],
        )
        alias["family"] = "compressed tile split"
        alias["exact_dtypes"] = True
        alias["compiled_strides"] = {
            state.device_function.tensor_arg(arg).name: [
                int(stride) for stride in arg.stride()
            ]
            for arg in (tensor, *(read for _, read in reads))
        }
        _add_alias_plan(cute_codegen_state(state.codegen).wrapper_plans, alias)
        coord = _get_block_local_coord(state.codegen, owner)
        if coord is None:
            raise exc.BackendUnsupported(
                "cute", "compressed split store without a lane owner"
            )
        unique = expr_from_string(f"({coord}) % cutlass.Int32(2) == cutlass.Int32(0)")
        extra_mask = (
            expr_from_string(
                "({original}) and ({unique})", original=extra_mask, unique=unique
            )
            if isinstance(extra_mask, ast.AST)
            else unique
        )
    if (
        state.device_function.cute_state.tcgen05_fragment_epilogue_plan_for_store(
            state.fx_node
        )
        is not None
    ):
        # The committed thread-local epilogue owns its store's mask: the plan
        # renders the row predicate itself.
        extra_mask = None
    assert isinstance(extra_mask, (type(None), ast.AST))
    value_node = None
    if state.fx_node is not None and len(state.fx_node.args) > 2:
        maybe_value_node = state.fx_node.args[2]
        if isinstance(maybe_value_node, torch.fx.Node):
            value_node = maybe_value_node
    if value_node is None or not reach_tcgen05_matmul_anchors(state, value_node):
        # The matmul's own store (its epilogue) is taken over with its
        # addressing; any other store must not read a placeholder.
        reject_reads_of_collective_placeholders(state, "a store")
    # A grouped worklist's placed store (``grouped_row_placement``): the
    # epilogue addresses the rows itself, through the tables the kernel reads.
    if (placed := codegen_row_placement_store(state)) is not None:
        drain_deferred_rebound_checks()
        return placed
    # A grouped worklist that stores a program of its accumulator
    # (``worklist_program``): the epilogue's lanes compute and store it.
    if (programmed := codegen_worklist_program_store(state)) is not None:
        drain_deferred_rebound_checks()
        return programmed

    # A tcgen05 row-scatter sink owns its indirect row-index load (deferred
    # via ``DEFERRED_TCGEN05_ROW_SCATTER``), so intercept it before inspecting
    # subscript expressions.
    if (row_scatter := _try_codegen_tcgen05_row_scatter(state)) is not None:
        return row_scatter

    # Before any store path: a subscript that binds a value dim to another
    # block id needs the exchanged value, whichever path stores it.  On a
    # tcgen05 epilogue chain there is no per-thread value to exchange (the
    # value may still be the deferred fragment-epilogue marker here): the
    # chain is refused where a tcgen05 store path would accept it, and the
    # classifier's own diagnostic wins where it rejects the chain.
    rebound: list[tuple[int, int, int]] = []
    rebound_tcgen05 = False
    exchanged: ast.AST | None = None
    if isinstance(tensor, torch.Tensor):
        rebound = store_rebound_dims(state, tensor, subscript)
    elif isinstance(tensor, tuple):
        # A stack tensor store writes ``value`` through the pointer table's
        # dims and ``tensor_like[subscript]``; it has no exchange, so a
        # re-bound value is refused.
        tensor_like, dev_ptrs = tensor
        if extra_mask is not None:
            # Under an ``extra_mask`` the store has no spelling but
            # ``hl.store``, which takes a stack tensor only since its fake
            # unpacks the pair: no such store compiled before, and its kernel
            # compiles in listed forms alone.  Without one the store is the
            # one ``tensors[i] = v`` spells and keeps main's code.
            from .view_ops import refuse_unlisted_forms

            refuse_unlisted_forms(state.codegen)
        rebound = store_rebound_dims(
            state, tensor_like, subscript, leading_sizes=dev_ptrs.shape
        )
        if rebound:
            raise exc.BackendUnsupported(
                "cute",
                f"{store_slice_context(state, tensor_like, subscript)}"
                f"stack tensor store re-binds {describe_rebound_block_dims(rebound)}; "
                "the value must be held by the thread that owns the destination lane",
            )
    if rebound:
        rebound_tcgen05 = bool(
            value_node is not None
            and state.device_function.cute_state.tcgen05.matmul_fx_nodes
            and reach_tcgen05_matmul_anchors(state, value_node)
        )
        if not rebound_tcgen05:
            assert isinstance(tensor, torch.Tensor)
            exchanged = codegen_cute_store_rebound_value(
                state, tensor, subscript, state.ast_arg(2), rebound
            )
            raw_value = exchanged
    staged_handled, staged_finish = _try_codegen_tcgen05_staged_epilogue(state)
    if staged_handled:
        if staged_finish:
            finish_tcgen05_store()
        return ast.Constant(value=None)
    if (row_reduction := _try_codegen_tcgen05_row_reduction(state)) is not None:
        return row_reduction
    if (
        planned := _try_codegen_tcgen05_fragment_epilogue(
            state, tensor, subscript, ast_subscript, extra_mask
        )
    ) is not None:
        finish_tcgen05_store()
        return planned

    if isinstance(tensor, torch.Tensor):
        # An exchanged value must not be rebuilt from its FX node: the paths
        # below see no node for it and store ``raw_value`` (= the exchange).
        store_value_node = value_node if exchanged is None else None
        # The 1-D affine store writes one per-thread value to each of its row
        # lanes, which a moved reshape's elements are not.
        affine_range_store = (
            None
            if value_node is not None
            and is_cute_thread_moving_reshape_value(state.codegen, value_node)
            else _codegen_cute_affine_range_store(
                state,
                tensor,
                subscript,
                ast_subscript,
                raw_value,
                extra_mask,
                store_value_node,
            )
        )
        if affine_range_store is not None:
            state.add_statement(affine_range_store)
            return ast.Constant(value=None)
        # The paths below rebuild the value from its FX node; an exchanged
        # value must take the generic store, which writes ``exchanged``.
        affine_reshape_store = (
            None
            if exchanged is not None
            else _codegen_cute_affine_reshape_store(
                state,
                tensor,
                subscript,
                ast_subscript,
                extra_mask,
                value_node,
            )
        )
        if affine_reshape_store is not None:
            state.add_statement(affine_reshape_store)
            return ast.Constant(value=None)
        strided_slice_store = _codegen_cute_strided_slice_store(
            state,
            tensor,
            subscript,
            raw_value,
            extra_mask,
            store_value_node,
        )
        if strided_slice_store is not None:
            state.add_statement(strided_slice_store)
            return ast.Constant(value=None)

    if exchanged is not None:
        value = exchanged
    elif float_rounding is not None:
        value = float_rounding
    else:
        value = state.ast_arg(2)

    if value_node is not None and exchanged is None:
        if value_node.op == "call_function":
            if isinstance(tensor, torch.Tensor):
                rewritten_stmt = _codegen_cute_store_stack_load(
                    state,
                    tensor,
                    subscript,
                    ast_subscript,
                    value,
                    extra_mask,
                    value_node,
                )
                if rewritten_stmt is not None:
                    return rewritten_stmt
                rewritten_stmt = _codegen_cute_store_loaded_index_trailing_slices(
                    state,
                    tensor,
                    subscript,
                    ast_subscript,
                    extra_mask,
                    value_node,
                )
                if rewritten_stmt is not None:
                    return rewritten_stmt
                rewritten_stmt = _codegen_cute_store_expand_broadcast_tile(
                    state,
                    tensor,
                    subscript,
                    ast_subscript,
                    value,
                    extra_mask,
                    value_node,
                )
                if rewritten_stmt is not None:
                    return rewritten_stmt

    if isinstance(tensor, tuple):
        address = StackTensorAddress.from_site(
            state, tensor, subscript, ast_subscript, extra_mask, for_store=True
        )
        backend = CompileEnvironment.current().backend
        # A pointer table stores into a member of the example's dtype.
        stored = state.proxy_arg(2)
        if tensor[0].dtype is torch.bfloat16 and isinstance(
            stored, (int, torch.SymInt)
        ):
            from .handler_ops import bf16_integer_operand

            value = bf16_integer_operand(value, stored, state.device_function)
        else:
            value = expr_from_string(
                backend.ast_to_dtype_expr("{value}", address.target_dtype),
                value=value,
            )
        store_expr = expr_from_string(
            "({ptr}).store({value})", ptr=address.pointer, value=value
        )
        return _cute_guarded_store(state, store_expr, address.mask, address.loops)
    if not isinstance(tensor, torch.Tensor):
        raise exc.BackendUnsupported("cute", f"store target type: {type(tensor)}")

    dual_handled, dual_finish = _try_splice_tcgen05_dual_b_epilogue(
        state, tensor, value_node
    )
    if dual_handled:
        if dual_finish:
            finish_tcgen05_store()
        return ast.Constant(value=None)

    # A scalar accumulator name may also stand for a narrowed then
    # widened tile. The plain store below only converts once (to the
    # output dtype), losing the first cast in
    #     scores[z.begin, y, x] = acc.to(torch.bfloat16).float()
    # Let the epilogue classifier handle the inner cast for both the
    # returned scores and any tile reductions that share their store.
    round_trip = (
        value_node is not None
        and value_node.target is torch.ops.prims.convert_element_type.default
        and isinstance(inner := value_node.args[0], torch.fx.Node)
        and inner.target is torch.ops.prims.convert_element_type.default
    )
    if isinstance(value, ast.Name) and not round_trip:
        rewritten_stmt = _codegen_cute_store_tcgen05_tile(
            state,
            tensor,
            subscript,
            ast_subscript,
            extra_mask,
            value.id,
        )
        if rewritten_stmt is not None:
            stmts = (
                rewritten_stmt if isinstance(rewritten_stmt, list) else [rewritten_stmt]
            )
            finish_tcgen05_store()
            for stmt in stmts:
                state.add_statement(stmt)
            return ast.Constant(value=None)

    # Try to splice a whitelisted chain epilogue
    # (`out[tile] = chain(acc)[.to(x.dtype)]`) into the role-local
    # tcgen05 epilogue's per-thread T2R loop. Implementation in
    # ``_try_splice_tcgen05_unary_epilogue``. Chains the whitelist
    # rejects (broadcast aux loads, reductions, etc.) leave the
    # splice off and fall through to the loud-failure backstop
    # below.
    spliced = _try_splice_tcgen05_unary_epilogue(
        state, tensor, subscript, ast_subscript, extra_mask, value_node
    ) or _try_splice_tcgen05_aux_only_epilogue(
        state, tensor, subscript, ast_subscript, extra_mask, value_node
    )
    if spliced is not None:
        finish_tcgen05_store()
        return spliced
    spliced = _try_splice_tcgen05_grouped_tail_epilogue(
        state, tensor, subscript, ast_subscript, extra_mask, value_node
    )
    if spliced is not None:
        finish_tcgen05_store()
        return spliced

    # Loud-failure backstop for fused-epilogue stores that follow a
    # tcgen05 matmul. The tcgen05 grid-emission path (in `program_id.py`)
    # does not bind the per-block-id `indices_<n>` / `mask_<n>` variable
    # names that the SIMT-fallback store path expects, so falling through
    # here would emit a kernel that crashes inside the cute DSL with
    # `name 'mask_0' is not defined`. Detect the pattern here — any
    # store value whose FX user chain transitively reaches a
    # tcgen05-registered matmul fx node — and raise a structured error
    # so the caller sees the actionable message instead of a cute-DSL
    # crash. Fixing this requires either (a) extending the tcgen05 grid
    # to emit per-block-id index/mask vars, or (b) per-subtile lambda
    # emission in `_codegen_cute_store_tcgen05_tile`.
    if (
        state.device_function.cute_state.tcgen05.matmul_fx_nodes
        and value_node is not None
        and reach_tcgen05_matmul_anchors(state, value_node)
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 MMA path does not yet emit per-block-id indices "
            "and masks for non-whitelisted fused epilogues that follow "
            "the MMA. The store target's value chain depends on a "
            "tcgen05 matmul result through ops the chain analyzer "
            "rejects (e.g. aux tensors with a 3-D underlying shape "
            "and a static collapse like `aux3d[tile_m, tile_n, 0]`, "
            "loads whose index expression is not exactly the "
            "carrier tile-id symbol, "
            "`aten.add.Tensor` with `alpha=k`, or an intermediate "
            "`.to(d_inter)` cast where `d_inter` differs from the "
            "store-target dtype). Identity stores "
            "(`out[tile] = acc.to(x.dtype)`), whitelisted unary chains "
            "(relu/tanh/exp/log/sqrt/abs/neg + scalar add/sub/mul/div "
            "on the accumulator carrier), exact-shape 2-D "
            "auxiliary-tensor binary ops (`acc + residual[tile_m, "
            "tile_n]`), rank-1 trailing-axis (rowvec) broadcast "
            "aux loads (`acc + bias[tile_n]`), and tile-uniform scalars "
            "(`alpha * acc` with a captured Python float, "
            "`acc * scale[()]`, 0-d constants), boolean masks and "
            "`torch.where` selects (`torch.where(mask[tile_m, tile_n], "
            "acc, 0.0)`), and steps that read the accumulator more than "
            "once (`acc * torch.sigmoid(acc)`) all work via the "
            "fused-epilogue splice path. The leading-axis rank-1 "
            "form (`acc + bias[tile_m]`) is rejected because a bare "
            "rank-1 RHS aligns to the trailing axis under PyTorch "
            "broadcasting; an explicit colvec broadcast must be "
            "written with `bias[tile_m][:, None]` / "
            "`.unsqueeze(-1)`.",
        )

    if value_node is not None and is_cute_thread_moving_reshape_value(
        state.codegen, value_node
    ):
        reread = (
            None
            if exchanged is not None
            else _cute_reread_moved_reshape(state, tensor, subscript, value_node)
        )
        if reread is None:
            raise exc.BackendUnsupported(
                "cute",
                "a store of a reshape that moves elements between threads: each "
                "thread would store the element it holds, not the one at its "
                "coordinates",
            )
        value = state.codegen.lift(reread, prefix="reread")

    drain_deferred_rebound_checks()

    site, value_readdressed, topk, slice_loops = _store_access_site(
        state, tensor, subscript, ast_subscript, extra_mask
    )
    for loop in slice_loops:
        if loop.plane is not None and loop.plane.value is not None:
            value = expr_from_string(loop.plane.value)
    from .handler_ops import converted_scalar
    from .handler_ops import scalar_value_dtype

    backend = CompileEnvironment.current().backend
    target_dtype = backend.dtype_str(tensor.dtype)
    # A scalar is converted as the operand of a pointwise operation is
    # (``converted_scalar``).  To a 16-bit float dtype it is rounded as
    # eager stores it, by eager: a literal here, a constant of the config
    # when the kernel is traced.  An fp32 store keeps the DSL's conversion
    # of a float, and takes an int as eager converts it.  An integer or a
    # bool scalar (a SymInt) becomes a float as in the pointwise lowering,
    # where MLIR could fold an 8-bit float conversion into it; a tensor
    # value already has the target's dtype.
    converted = converted_scalar(
        value,
        tensor.dtype,
        scalar_value_dtype(state.proxy_arg(2)),
        state.device_function,
    )
    if (
        converted is None
        and tensor.dtype is torch.float8_e4m3fn
        and is_raw_e4m3fn_load_value(value_node, state.device_function)
    ):
        # ``float8_e4m3fn`` loads (including through pass-through view/alias/
        # squeeze/permute/transpose/clone/_new_var/subscript ops) carry raw
        # ``cutlass.Uint8`` bytes; ``.bitcast(cutlass.Float8E4M3FN)`` preserves
        # the FP8 bit pattern instead of emitting ``arith.uitofp``.
        value = expr_from_string("({value}).bitcast(cutlass.Float8E4M3FN)", value=value)
    else:
        value = (
            expr_from_string(
                backend.ast_to_dtype_expr("{value}", target_dtype),
                value=value,
            )
            if converted is None
            else converted
        )
    assert isinstance(value, ast.expr)
    store_uses_pointer = "None" not in site.index_exprs
    branch_vec_store_candidate: tuple[int, int] | None = None

    if (
        store_uses_pointer
        and topk is None
        and not value_readdressed
        and tensor.dtype in _CUTE_PERSISTENT_BYTE_STORE_DTYPES
    ):
        packet_context = _cute_vector_load_ctx(
            state, tensor, subscript, site.index_exprs, extra_mask, for_store=True
        )
        if packet_context is not None and packet_context.mode == "unroll":
            from ..reduction_strategy import PersistentReductionStrategy

            width, block_id = packet_context.vec_width, packet_context.block_id
            packet_strategy = _cute_lane_strategy(state, block_id)
            if (
                width in _CUTE_FP8_STORE_WIDTHS
                and isinstance(packet_strategy, PersistentReductionStrategy)
                and _persistent_vec_is_exact_aligned(
                    state, packet_strategy, site.index_exprs, tensor, width
                )
            ):
                branch_vec_store_candidate = (block_id, width)

    # Component packet: the lane sits on a dim of stride K and this store
    # names components of its K contiguous trailing elements.  The sibling
    # stores of the lane body share one list and one flush of V * K values
    # (``_cute_component_store_ctx`` proves the packet,
    # ``component_group_refusal`` the group once the body is complete).
    if (
        store_uses_pointer
        and topk is None
        and not value_readdressed
        and extra_mask is None
        and (
            component := _cute_component_store_ctx(
                state, tensor, subscript, site.index_exprs
            )
        )
        is not None
    ):
        component_context = lane_context(state, component.block_id)
        assert component_context is not None
        component_scalar = _cute_masked_scalar_store(site, value)

        def emit_component_store() -> ast.AST | None:
            return _cute_register_tile_component_store(
                state,
                component_context,
                site.tensor_name,
                site.index_exprs,
                ast.unparse(value),
                site.mask_expr,
                tensor.dtype,
                scalar_stmt=component_scalar,
                lane_axis_pos=component.lane_axis_pos,
                first=component.first,
                count=component.count,
                components=component.components,
            )

        if _cute_defer_grid_vector_op(
            state, component_context, component_scalar, emit_component_store
        ):
            state.add_statement(component_scalar)
            return ast.Constant(value=None)
        component_stmt = emit_component_store()
        if component_stmt is not None:
            state.add_statement(component_stmt)
            return ast.Constant(value=None)

    # Vectorized store: when this store's stride-1 axis is a vec-partitioned
    # lane loop (same predicates as the vec-load hoist, so the per-element
    # mask is provably uniform across the V lanes), collect the per-lane
    # values and emit one ST.64/ST.128 after the constexpr V-loop instead of
    # V scalar 2-byte stores.
    if (
        store_uses_pointer
        and topk is None
        and not value_readdressed
        and tensor.dtype in _CUTE_TILE_PACKET_STORE_DTYPES
    ):
        vec_ctx = (
            _cute_vector_load_ctx(
                state,
                tensor,
                subscript,
                site.index_exprs,
                None,
                for_store=True,
                allow_flat_rows=True,
            )
            if extra_mask is None
            else None
        )
        # What the packet's flush, behind the lanes' loop, reads of the store's
        # address and mask.
        flush_indices, flush_guard = site.index_exprs, site.mask_expr
        if picked := vec_ctx is None:
            vec_ctx = _cute_picked_row_store_ctx(
                state, tensor, subscript, site, extra_mask
            )
            if vec_ctx is not None:
                flush_indices, flush_guard = _cute_keep_store_operands(
                    state, site, vec_ctx
                )
        if vec_ctx is not None and vec_ctx.mode == "tile_unroll":
            from ..tile_strategy import BlockSizeTileStrategy

            _vec_width, vec_block_id = vec_ctx.vec_width, vec_ctx.block_id
            flat_rows = vec_ctx.flat_rows
            flat_row_shifted = vec_ctx.flat_row_shifted
            strategy = _cute_lane_strategy(state, vec_block_id)
            assert isinstance(strategy, BlockSizeTileStrategy)
            context = lane_context(state, vec_block_id)
            assert context is not None
            from .signed_bitfield import packed_store_value
            from .signed_bitfield import signed_byte_site

            lane_axis_pos = context.lane_axis(site.index_exprs)
            # A grid-owned flush is emitted when the root body is wrapped, after
            # the deferred hoist has recorded its signed-byte packet. Resolve the
            # packed value then, but prove scope with this store's own site.
            store_site = signed_byte_site(state)
            scalar_store = _cute_masked_scalar_store(site, value)
            vloop_scope = (
                _cute_tile_unroll_vloop_scope(state, strategy, vec_block_id, tensor)
                if flat_rows is None
                and site.index_exprs[lane_axis_pos]
                != _cute_active_index_var(state, vec_block_id)
                else None
            )

            fp8_source_expr = _cute_fp8_store_source_expr(
                state, value_node, tensor.dtype
            )
            store_value_expr = (
                fp8_source_expr if fp8_source_expr is not None else ast.unparse(value)
            )

            def emit_tile_store() -> ast.AST | None:
                packed_values = (
                    None
                    if tensor.dtype not in (torch.float16, torch.bfloat16)
                    else packed_store_value(
                        state,
                        context,
                        _vec_width,
                        tensor,
                        site.index_exprs,
                        site.mask_expr,
                        site=store_site,
                        lane_pos=lane_axis_pos,
                    )
                )
                base_ptr_override: str | None = None
                if flat_rows is None and site.index_exprs[
                    lane_axis_pos
                ] != _cute_active_index_var(state, vec_block_id):
                    if vloop_scope is None:
                        return None
                    definitions = _cute_scope_definitions(
                        vloop_scope,
                        _cute_tile_unroll_preceding_statements(
                            vloop_scope.body, scalar_store
                        ),
                    )
                    lane_coord = _cute_lane_base_coordinate(
                        vloop_scope, site.index_exprs[lane_axis_pos], definitions
                    )
                    if (
                        lane_coord is None
                        and flat_row_shifted
                        and vloop_scope.lane is not None
                        and vloop_scope.lane.aligned
                    ):
                        # ``_cute_vector_load_ctx`` already proved the sum of
                        # ``lane_shift_terms`` a multiple of ``vec_width``: a
                        # step of one keeps the packet aligned at the lane
                        # base, and the names the terms read count as aligned
                        # behind a cast.
                        expanded = _cute_expanded(
                            site.index_exprs[lane_axis_pos], definitions
                        )
                        lanes = vloop_scope.lane.chunk
                        lanes = dataclasses.replace(
                            lanes, aligned=lanes.aligned | names_read(expanded)
                        )
                        form = lane_form(expanded, lanes)
                        if form is not None and form.step == 1:
                            lane_coord = _cute_at_lane_base(expanded, vloop_scope.lane)
                    if lane_coord is None:
                        return None
                    vloop_writes = {
                        name
                        for stmt in vloop_scope.body
                        for name in names_stored_or_deleted(stmt)
                    }
                    if (
                        names_read(ast.parse(lane_coord, mode="eval").body)
                        & vloop_writes
                    ):
                        return None
                    rebased = [
                        lane_coord if pos == lane_axis_pos else expr
                        for pos, expr in enumerate(site.index_exprs)
                    ]
                    base_ptr_override = _cute_scalar_pointer_expr(
                        site.tensor_name, rebased
                    )
                return _cute_register_tile_unroll_vec_store(
                    state,
                    context,
                    site.tensor_name,
                    flush_indices,
                    store_value_expr,
                    flush_guard,
                    tensor.dtype,
                    scalar_stmt=scalar_store,
                    lane_axis_pos=lane_axis_pos,
                    packed_values=packed_values,
                    flat_rows=flat_rows,
                    base_ptr_override=base_ptr_override,
                    picked=picked,
                )

            if _cute_defer_grid_vector_op(
                state, context, scalar_store, emit_tile_store
            ):
                # Should the grid keep the scalar store (one nested in a lane
                # loop of another axis), the sinking pass may still pack it.
                _cute_record_sinkable_scalar_store(
                    state, tensor, subscript, site.index_exprs, site.tensor_name
                )
                state.add_statement(scalar_store)
                return ast.Constant(value=None)
            append_stmt = emit_tile_store()
            if append_stmt is not None:
                state.add_statement(append_stmt)
                return ast.Constant(value=None)
        elif vec_ctx is not None and vec_ctx.mode == "unroll":
            from ..reduction_strategy import LoopedReductionStrategy
            from ..reduction_strategy import PersistentReductionStrategy

            _vec_width, vec_block_id = vec_ctx.vec_width, vec_ctx.block_id
            red_strategy = _cute_lane_strategy(state, vec_block_id)
            append_stmt = None
            if isinstance(
                red_strategy,
                (LoopedReductionStrategy, PersistentReductionStrategy),
            ):
                can_vectorize = True
                if isinstance(red_strategy, PersistentReductionStrategy):
                    # Delay persistent stores until the complete lane body is
                    # visible. The late pass keeps interleaved stores in place
                    # when a later potentially-aliasing load needs ordering.
                    can_vectorize = False
                    if _persistent_vec_is_exact_aligned(
                        state,
                        red_strategy,
                        site.index_exprs,
                        tensor,
                        _vec_width,
                    ):
                        branch_vec_store_candidate = (vec_block_id, _vec_width)
                tail_store: ast.stmt | None = None
                store_phase: str | None = None
                flush_mask = flush_guard
                if can_vectorize:
                    assert isinstance(red_strategy, LoopedReductionStrategy)
                    mask_var = red_strategy._mask_var
                    if mask_var is not None and not _cute_looped_vec_mask_is_uniform(
                        red_strategy, site.mask_expr, mask_var
                    ):
                        # A per-element outer term cannot predicate the
                        # whole flush; keep the scalar stores.
                        can_vectorize = False
                    elif (
                        mask_var is not None
                        and red_strategy.lane_context.chunk_full_var is not None
                    ):
                        # Unknown ``numel % V``: full chunks flush one vector,
                        # the straddling tail chunk stores its in-bounds
                        # elements individually.
                        chunk_full = red_strategy.lane_context.chunk_full_var
                        non_lane = (
                            _cute_vector_load_non_lane_mask(flush_guard, mask_var)
                            if flush_guard is not None
                            else None
                        )
                        # (a shifted row: the store's own phase joins the
                        # whole-chunk predicate once the store is a packet;
                        # a store whose row the lane body addresses stays
                        # single elements)
                        store_phase = _cute_row_phase_term(
                            red_strategy,
                            tensor,
                            site.tensor_name,
                            site.index_exprs,
                            vec_ctx.lane_axis_pos
                            if vec_ctx.lane_axis_pos is not None
                            else len(site.index_exprs) - 1,
                            _vec_width,
                            non_lane,
                            register=False,
                        )
                        if store_phase == ROW_PHASE_UNPLACED:
                            can_vectorize = False
                        flush_mask = (
                            f"({non_lane}) and ({chunk_full})"
                            if non_lane is not None
                            else chunk_full
                        )
                        tail_predicate = (
                            f"not {chunk_full} and ({site.mask_expr})"
                            if site.mask_expr is not None
                            else f"not {chunk_full}"
                        )
                        tail_store = statement_from_string(
                            f"if {tail_predicate}:\n    {{store}}",
                            store=statement_from_string(
                                _cute_scalar_store_expr(
                                    site.tensor_name, site.index_exprs, "{value}"
                                ),
                                value=value,
                            ),
                        )
                if can_vectorize:
                    assert isinstance(red_strategy, LoopedReductionStrategy)
                    fp8_red_source = _cute_fp8_store_source_expr(
                        state, value_node, tensor.dtype
                    )
                    red_value_expr = (
                        fp8_red_source
                        if fp8_red_source is not None
                        else ast.unparse(value)
                    )
                    append_stmt = _cute_register_reduction_unroll_vec_store(
                        state,
                        red_strategy.lane_context,
                        site.tensor_name,
                        flush_indices,
                        red_value_expr,
                        flush_mask,
                        tensor.dtype,
                        lane_axis_pos=vec_ctx.lane_axis_pos,
                        scalar_stmt=_cute_masked_scalar_store(site, value),
                        tail_stmt=tail_store,
                        picked=picked,
                    )
                if append_stmt is not None:
                    _cute_accept_row_phase(red_strategy.lane_context, store_phase)
                    state.add_statement(append_stmt)
                    if tail_store is not None:
                        state.add_statement(tail_store)
                    return ast.Constant(value=None)

    if branch_vec_store_candidate is not None:
        vec_block_id, vec_width = branch_vec_store_candidate
        state.add_statement(
            _persistent_branch_vec_store_marker(
                vec_block_id,
                vec_width,
                tensor.dtype,
                _cute_scalar_pointer_expr(site.tensor_name, site.index_exprs),
                value,
                site.mask_expr,
                site.regions,
            )
        )
        return ast.Constant(value=None)

    store_expr = _cute_scalar_store_expr(site.tensor_name, site.index_exprs, "{value}")
    if (
        store_uses_pointer
        and topk is None
        and not value_readdressed
        and (
            flat_gather := _cute_flat_gather_sink_pointer(
                state, tensor, subscript, site.index_exprs, site.tensor_name
            )
        )
        is not None
    ):
        from .device_state import CuteVloopStoreFact

        pointer, wrapper, _whole_chunks = flat_gather
        # As for the load below: the knob respelled the address.
        state.device_function.cute_state.lanes.vloop_sink_shaped_code = True
        state.device_function.cute_state.lanes.vloop_sink_shaped_lanes.add(
            wrapper.vec_lane_var
        )
        store_expr = f"({pointer}).store({{value}})"
        state.device_function.cute_state.lanes.vloop_sink_stores[pointer] = (
            CuteVloopStoreFact(
                vec_lane_var=wrapper.vec_lane_var,
                tensor_name=site.tensor_name,
                vec_width=wrapper.vec_width,
                dtype=tensor.dtype,
            )
        )
    elif store_uses_pointer and topk is None and not value_readdressed:
        # A tile store nested in the loops a sunk V-loop encloses: the
        # sinking pass may flush its V lanes as one packet.
        _cute_record_sinkable_scalar_store(
            state, tensor, subscript, site.index_exprs, site.tensor_name
        )
    assign_expr = expr_from_string(store_expr, value=value)
    _cute_tag_access_regions(assign_expr, site.tensor_name, site.regions)
    if topk is not None:
        mask_lane = cute_topk_store_mask_lane(
            state, tensor, subscript, topk.column, topk.k, topk.sorted_row
        )
        topk_mask = " and ".join(filter(None, (topk.mask, mask_lane)))
        if site.mask_expr is None:
            site.mask_expr = topk_mask or None
        elif topk_mask:
            site.mask_expr = f"({site.mask_expr}) and {topk_mask}"
    if site.mask_expr is None or store_uses_pointer or slice_loops:
        return _cute_guarded_store(state, assign_expr, site.mask_expr, slice_loops)
    return expr_from_string(
        f"({store_expr} if {site.mask_expr} else None)",
        value=value,
    )


def _cute_tile_packet_loads_predicated(
    state: CodegenState, tensor: torch.Tensor, vec_width: int
) -> bool:
    """Whether a masked tile packet of ``tensor`` loads predicated, reading
    nothing where its mask fails, rather than from its anchor.

    Under ``cute_guarded_lanes`` a packet whose fill is observed (a padding
    ``extra_mask``, a gathered coordinate) does: its lanes then take no
    select, which is what lets the arithmetic that consumes them fuse its
    half-precision widening.  The byte dtypes that load one packed integer
    keep the anchored form, and so does fp16, whose select-free lanes ptxas
    widens from the wrong half of the loaded word
    (``PREDICATED_LANE_DTYPES``).  So does a load that feeds a sort or a
    top-k, whose lowering takes the load's masked value as the load lowering
    records it (``CuteSortableLoad``), which a whole-value return would skip,
    and a load whose fill no store observes (``load_fill_is_dead``), which
    goes without the select.

    A byte packet of 32-bit words (``cute_is_byte_word_packet``) loads
    predicated with or without the knob: the predicated load returns the
    words it is made of, and the anchored form would select its address per
    packet and every byte per lane (a gathered row's bound costs one select
    per byte of the row).
    """
    return (
        not load_fill_is_dead(state.fx_node)
        and (
            cute_is_byte_word_packet(tensor.dtype, vec_width)
            or (
                state.config.config.get("cute_guarded_lanes") is True
                and tensor.dtype in PREDICATED_LANE_DTYPES
            )
        )
        and not _cute_load_feeds_sort_or_scan(state.fx_node)
    )


def _cute_load_feeds_sort_or_scan(load_node: object) -> bool:
    """Return True if ``load_node`` feeds a sort/topk/_associative_scan.

    Direct users (sort/topk and the scalar ``_associative_scan`` path) are
    matched immediately.  For a tuple ``_associative_scan`` the index stream is
    typically a ``load`` that flows through a chain of dtype-cast / shape ops
    (e.g. ``indices[tile].float().unsqueeze(1).expand_as(vals)``) before
    reaching the scan.  To recover a scalar load for that stream we follow the
    forward chain through those pass-through ops.
    """
    from torch.fx.node import Node

    from .indexing import is_cute_shape_chain_target

    if not isinstance(load_node, Node):
        return False

    passthrough_targets = (torch.ops.prims.convert_element_type.default,)
    seen: set[Node] = set()
    stack: list[Node] = [load_node]
    while stack:
        node = stack.pop()
        for user in node.users:
            if not isinstance(user, Node):
                continue
            target = user.target
            if (
                target
                in (
                    torch.ops.aten.sort.default,
                    torch.ops.aten.sort.stable,
                    torch.ops.aten.topk.default,
                )
                or getattr(target, "__name__", None) == "_associative_scan"
            ):
                return True
            if (
                is_cute_shape_chain_target(target) or target in passthrough_targets
            ) and user not in seen:
                seen.add(user)
                stack.append(user)
    return False


def _cute_flat_tile_extents(
    env: CompileEnvironment,
    strategy: BlockSizeTileStrategy,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    block_of: Callable[[torch.SymInt], int | None],
) -> list[int] | None:
    """The static extents of ``tensor``'s dims when a flattened multi-dim
    tile walks them row-major, else None.

    That is: the tile decodes its flat offset with the last block fastest
    (``reorder[0]``, the ``offsets % n`` dim, is the last block under the
    identity ``loop_order``), and the tensor's dims are the tile's blocks in
    order, each subscripted by its block's index (``block_of``) and of the
    block's static extent, with static strides.  The flat offset ``e`` is
    then the element ``(e // prod(extents[d + 1:])) % extents[d]`` of
    ``tensor``.

    ``block_of`` is each caller's own lookup.  The flat pointer resolves a
    block from any index of it, tile edges included (``env.get_block_id``);
    the row packet needs a tile's own index, since a tile edge is one
    scalar for the whole tile (``_cute_tile_axis_block_id``).
    """
    block_ids = list(strategy.block_ids)
    if list(strategy.loop_order) != list(range(len(block_ids))):
        return None
    sub_blocks = [
        block_of(idx) if isinstance(idx, torch.SymInt) else None
        for idx in subscript
        if idx is not None
    ]
    if sub_blocks != block_ids or tensor.ndim != len(block_ids):
        return None
    extents: list[int] = []
    for dim in range(tensor.ndim):
        size = tensor.shape[dim]
        numel = env.block_sizes[block_ids[dim]].numel
        if (
            not isinstance(size, int)
            or not isinstance(tensor.stride(dim), int)
            or not isinstance(numel, sympy.Integer)
            or size != int(numel)
        ):
            return None
        extents.append(size)
    return extents


def _cute_flat_multi_cover_ok(
    env: CompileEnvironment,
    strategy: BlockSizeTileStrategy,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
) -> bool:
    """True when a flat base pointer equals the per-dim indexed pointer for
    every element of a flattened multi-dim tile: the tile walks the tensor's
    dims row-major (``_cute_flat_tile_extents``) and the tensor is row-major
    contiguous."""
    extents = _cute_flat_tile_extents(
        env, strategy, tensor, subscript, env.get_block_id
    )
    if extents is None:
        return False
    expected_stride = 1
    for dim in reversed(range(tensor.ndim)):
        if tensor.stride(dim) != expected_stride:
            return False
        expected_stride *= extents[dim]
    return True


def _cute_flat_row_packet(
    env: CompileEnvironment,
    strategy: PerThreadFlattenedTileStrategy,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    vec_width: int,
) -> FlatRowPacket | None:
    """Row addressing for a flattened multi-dim tile's packet on a tensor the
    tile does not walk contiguously (``x.permute(0, 2, 1, 3)`` indexed by the
    tile's four dims), or None when the packet cannot be proven.

    ``_cute_flat_multi_cover_ok`` admits the flat pointer ``t.iterator +
    lane_base`` only for a tensor that is contiguous in iteration order.  A
    V-wide packet needs less: its V elements must be V consecutive elements
    of one row.  That holds when

    * the tile decodes its flat offset row-major with the last block fastest
      (the identity ``loop_order``) and starts at zero (a multi-block
      flattened tile always does),
    * the tensor's dims are the tile's blocks in order, each indexed by its
      block's own tile index and of the block's static extent, so the flat
      offset ``e`` is the element ``(e // prod(extents[d + 1:])) %
      extents[d]`` (``_cute_flat_tile_extents``),
    * the tensor's innermost dim has unit stride (the caller's check: the
      tensor's unit-stride dim is its innermost) and an extent that is a
      multiple of V: a lane base is a multiple of V (the caller checks the
      tile start; the strategy sizes threads and lanes in whole packets), so
      ``lane_base % extent <= extent - V`` and the packet stays in its row,
    * every lane base, including those of the masked tail of the last tile,
      is below 2**31, which makes the unsigned 32-bit decode of
      ``FlatRowPacket`` exact.

    The caller still proves the packet's alignment (the tensor base and
    every other stride, ``_cute_tile_packet_is_aligned(flat=False)``).  A
    stride-0 (expanded) outer dim satisfies all of this: its coordinate adds
    nothing to the address.  Symbolic extents or strides, another loop
    order, a broadcast operand of lower rank, a tile edge or scalar
    coordinate, an innermost extent V does not divide and a tile of 2**31
    elements or more are declined (per-element loads and stores).
    """
    extents = _cute_flat_tile_extents(
        env, strategy, tensor, subscript, _cute_tile_axis_block_id
    )
    block_size = strategy.block_size
    if (
        extents is None
        or not isinstance(block_size, int)
        or block_size <= 0
        or min(extents) <= 0
        or extents[-1] % vec_width
    ):
        return None
    # Lane bases run to the end of the last tile, masked tail included.
    tiles = -(-math.prod(extents) // block_size)
    if tiles * block_size > torch.iinfo(torch.int32).max:
        return None
    return FlatRowPacket(tuple(extents))


def _cute_flat_row_packet_meets_no_write(
    state: CodegenState, tensor: torch.Tensor
) -> bool:
    """Whether no other access of the kernel pairs with this one of ``tensor``
    with a write on either side.

    The barrier pass (``lane_loops.barriers.add_thread_barriers``) must
    confine two accesses of one tensor, one of them writing, to one lane of
    the lane loop, and it reads that off their addresses.  It follows the
    per-element form (each index a function of ``lane_base + vec_lane``) but
    not a row packet, whose base is decoded on every dim, so it would refuse
    the kernel (``x[tile] = x[tile] * 2 + 1`` on a permuted view: "an access
    of x ... conflicts with another access of it across the lanes of one
    lane loop") where the per-element accesses compile.  Such a tensor keeps
    them: a load takes a row packet only when no store or atomic of the
    kernel names its tensor, a store only when it is the tensor's sole
    access.  The pass takes every host tensor viewing one storage for one
    tensor (``tile_strategy._current_rename_groups``: ``dst = x.permute(...)``
    beside ``src = x.permute(...)``), so the storage is what is compared
    here.  It is the storage the trace sees: one argument, or the views the
    kernel makes of it.  Two arguments that share a storage at run time are
    two storages here, as they are two tensors to the pass, and take their
    row packets: a thread loads and stores the same addresses, load first.
    An access whose tensor cannot be named (a stack tensor, a tensor made
    on the device) counts as one of ``tensor``.  Two loads never pair.
    """
    from ..device_ir import reachable_graphs
    from .register_loads import _host_memory_effects

    node = state.fx_node
    # ``_cute_vector_load_ctx`` has declined an access without a node.
    assert node is not None
    storage = tensor.untyped_storage()
    graphs = reachable_graphs(list(state.codegen.codegen_graphs))
    for effect, target in _host_memory_effects(graphs, loads=True):
        if effect is node or (
            target is not None and target.untyped_storage() is not storage
        ):
            continue
        if node.target is not load or effect.target is not load:
            return False
    return True


def _cute_tile_unroll_scope_safe(
    state: CodegenState,
    context: LaneLoopContext,
    index_exprs: list[str],
    lane_axis_pos: int,
) -> bool:
    """Require one memory operation per V lane, with a dominating address.

    Tile-vector loads are inserted before the V-loop and stores after it.
    A nested loop/branch changes execution count or strands its indices below
    that boundary. Keep such sites scalar instead of moving their operations.
    """
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState

    loops = state.codegen.active_device_loops.get(context.block_id)
    if not loops:
        return False
    owner = loops[-1]
    stack = state.codegen.statements_stack
    body = stack[-1]
    vloop = context.vloop
    if vloop is None:
        return False
    inner_names: set[str] = set()
    if isinstance(owner, DeviceGridState):
        if len(stack) < 2 or stack[-2] is not owner.hoist_parent_statements:
            return False
        if not owner.lane_loops:
            return False
        if not any(
            wrapper.vloop is vloop for wrapper in owner.vec_lane_wrappers.values()
        ):
            return False
        # Component loops nest inside this V-loop: their coordinates are
        # defined below the packet's place too.
        inner_names = _cute_component_lane_names(owner)
    elif isinstance(owner, DeviceLoopState):
        if body is not owner.inner_statements or vloop.body is not body:
            return False
    else:
        return False
    # The vectorized axis is replaced by its already-defined lane base.
    # Other coordinates must not depend on definitions inside this V-loop.
    reads = {
        name
        for axis, expression in enumerate(index_exprs)
        if axis != lane_axis_pos
        for name in ReadWrites.from_ast(ast.parse(expression, mode="eval")).reads
    }
    local_writes = {name for stmt in body for name in ReadWrites.from_ast(stmt).writes}
    return not (reads & (local_writes | inner_names))


def _cute_masked_scalar_store(site: AccessSite, value: ast.AST) -> ast.stmt:
    """The scalar store of ``value`` at ``site``, tagged with the site's
    access regions and under its mask: the statement a collected store
    stands in for and returns to."""
    store = statement_from_string(
        _cute_scalar_store_expr(site.tensor_name, site.index_exprs, "{value}"),
        value=value,
    )
    _cute_tag_access_regions(store, site.tensor_name, site.regions)
    if site.mask_expr is not None:
        store = statement_from_string(
            f"if {site.mask_expr}:\n    {{store}}", store=store
        )
    return store


@dataclasses.dataclass(frozen=True)
class _CuteComponentStoreCtx:
    """A store of trailing components of a tile lane's elements
    (``_cute_component_store_ctx``): the lane block and its ``index_exprs``
    position, and the ``count`` components from ``first`` this store names
    of the ``components`` each lane element holds (one named by literal
    indices, or all of them through component tiles)."""

    block_id: int
    lane_axis_pos: int
    first: int
    count: int
    components: int


def _cute_component_lane_extent(
    state: CodegenState,
    tensor: torch.Tensor,
    dim: int,
    index: object,
    index_expr: str,
) -> tuple[int, int] | None:
    """``(block id, extent)`` when subscript entry ``index`` of ``tensor``'s
    dim ``dim`` is a tile whose lane loop may walk the components of an
    enclosing lane's elements at trace time, else None.

    The tile is an axis of a root grid that one thread walks whole, with no
    vector loop of its own: its block size, the axis's extent and the
    tensor's dim are one static size, it begins at zero and has no mask, so
    its only tile starts at zero and its index is its lane variable.
    """
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import PerThreadNDTileStrategy

    if not isinstance(index, torch.SymInt):
        return None
    block_id = _cute_tile_axis_block_id(index)
    if block_id is None:
        return None
    loops = state.codegen.active_device_loops.get(block_id)
    if not loops or not isinstance(owner := loops[-1], DeviceGridState):
        return None
    strategy = owner.strategy
    if (
        not isinstance(strategy, PerThreadNDTileStrategy)
        or strategy.mma_mode
        or block_id not in strategy.block_ids
        or block_id in strategy.inactive_block_ids
        or strategy.lane_cluster_n(block_id) > 1
    ):
        return None
    lane_var = strategy._lane_var_by_block.get(block_id)
    if lane_var is None or lane_var in owner.vec_lane_wrappers:
        return None
    env = CompileEnvironment.current()
    block_size = strategy.block_size[strategy.block_ids.index(block_id)]
    extent = _specialized_int(env, tensor.shape[dim])
    numel = env.block_sizes[block_id].size
    if (
        extent is None
        or extent < 2
        or type(numel) is not int
        or numel != extent
        or strategy._configured_block_size_int(block_size) != extent
        or strategy._uses_thread_axis_for_block(block_id, block_size)
        or strategy._elements_per_thread_for_block(block_id) != extent
        or (lane_var, extent) not in owner.lane_loops
        or strategy.mask_vars.get(block_id) is not None
    ):
        return None
    info = owner.block_id_to_info.get(block_id)
    if info is None or not (
        info.begin_expr == 0
        if info.begin_expr is not None
        else info.begin_var_name is None
    ):
        return None
    if index_expr != _cute_active_index_var(state, block_id):
        return None
    return block_id, extent


def _cute_component_lane_names(grid: DeviceGridState) -> set[str]:
    """The component lane variables of ``grid`` and the lane-setup names
    defined from them (the component tiles' indices): all defined inside
    the V-loop of the lane whose elements the components belong to."""
    names = set(grid.component_lane_vars)
    if not names:
        return names
    for statement in grid.lane_setup_statements:
        rw = ReadWrites.from_ast(statement)
        if names & set(rw.reads):
            names.update(rw.writes)
    return names


def _cute_convert_component_lanes(
    state: CodegenState, lane_block_id: int, component_blocks: Sequence[int]
) -> bool:
    """Make the lane loops of ``component_blocks`` trace-time component
    loops of the vectorized lane of ``lane_block_id``; False (and no change)
    when the grid's nest does not hold them innermost, in that order, right
    inside that lane.

    Each such tile has one tile starting at zero
    (``_cute_component_lane_extent``), so its index is its lane variable: the
    index is defined as the literal lane and the loop becomes a constexpr
    loop, which makes the store's append run once per component at trace
    time and lets a comparison of the tile's index fold per lane.  The
    grid's deferred vector operations of the enclosing lane stay live past
    these loops (``DeviceGridState.component_lane_vars``); the ones queued
    before the conversion whose address reads a component coordinate keep
    their scalar form, since that coordinate is defined inside the V-loop
    their packet would be hoisted above (later ones are refused where they
    are lowered, ``_cute_tile_unroll_scope_safe``).
    """
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import PerThreadNDTileStrategy

    loops = state.codegen.active_device_loops.get(lane_block_id)
    if not loops or not isinstance(owner := loops[-1], DeviceGridState):
        return False
    strategy = owner.strategy
    if not isinstance(strategy, PerThreadNDTileStrategy):
        return False
    lane_vars = [strategy._lane_var_by_block.get(bid) for bid in component_blocks]
    nest: list[str | None] = [lane_var for lane_var, _extent in owner.lane_loops]
    depth = len(nest) - len(lane_vars)
    if (
        depth < 1
        or nest[depth:] != lane_vars
        or nest[depth - 1] != strategy._lane_var_by_block.get(lane_block_id)
    ):
        return False
    converted = owner.component_lane_vars
    if converted:
        # An earlier store of this grid made them component loops; its queued
        # operation reads their coordinates and stays.
        return converted == set(lane_vars)
    setup = owner.lane_setup_statements
    positions = []
    for block_id in component_blocks:
        index_var = strategy.index_var(block_id)
        defined = [
            position
            for position, statement in enumerate(setup)
            if index_var in ReadWrites.from_ast(statement).writes
        ]
        if len(defined) != 1:
            return False
        positions.append(defined[0])
    backend = CompileEnvironment.current().backend
    for block_id, lane_var, position in zip(
        component_blocks, lane_vars, positions, strict=True
    ):
        assert lane_var is not None
        setup[position] = statement_from_string(
            f"{strategy.index_var(block_id)} = {backend.lane_offset_expr(lane_var)}"
        )
        owner.constexpr_lane_vars.add(lane_var)
        owner.component_lane_vars.add(lane_var)
    names = _cute_component_lane_names(owner)
    vloop = strategy.lane_context(lane_block_id).vloop
    owner.deferred_vector_ops[:] = [
        (op_vloop, scalar, emit)
        for op_vloop, scalar, emit in owner.deferred_vector_ops
        if op_vloop is not vloop or not names & set(ReadWrites.from_ast(scalar).reads)
    ]
    return True


def _cute_component_store_ctx(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    index_exprs: list[str],
) -> _CuteComponentStoreCtx | None:
    """A tile store that may join a component packet, or None.

    ``out[..., tile, c]`` on a tensor whose trailing dims hold K contiguous
    elements per element of the tile's dim (stride K).  The trailing
    coordinates are either literals, naming one of the K components of every
    lane element (its sibling stores name the others), or tiles that cover
    those dims whole on the lane's own thread
    (``_cute_component_lane_extent``: ``out[tile_e, tile_c]`` with K
    components per element), which name all K: their lane loops become
    trace-time component loops when the store is lowered
    (``_cute_convert_component_lanes``).  The packet
    (``CuteComponentGroup``) holds the ``V * K`` elements of a V-lane chunk,
    which must be

    - contiguous: the trailing dims are static and row-major with unit
      innermost stride, the lane dim's stride is their extent K, and every
      trailing index is a literal inside its dim or the index of a tile
      covering it;
    - whole and in bounds: the tile's extent and start are multiples of V
      (as for a stride-1 tile packet, so the tile mask is uniform across a
      chunk and predicates the flush), and the lane coordinate is the
      block's own index;
    - one vector store: ``V * K`` elements of the dtype are a power-of-two
      number of bytes no wider than the device's widest store;
    - aligned to its own size: the tensor's base (an input's bound pointer
      residue, a view's static offset from it, or a fresh allocation) and
      every stride before the lane dim, the lane base being a multiple of V.

    The coordinates before the lane dim must be available above the V-loop
    (``_cute_tile_unroll_scope_safe``).  Whether the stores of the lane body
    together form the packet is decided once the body is complete
    (``component_group_refusal``).

    Component tiles are not converted in a lane whose vector loop
    ``cute_vloop_sink`` is to move inside them: a flattened gather that is
    contiguous along the lane, respelled for the sink
    (``CuteLaneState.vloop_sink_shaped_lanes``), loads one packet per
    component there (an unfold's window slots), and the store keeps the
    scalar form the sink and ``cute_staged_store`` take.  The knob picks
    between the two nests; neither is faster everywhere (on B200 a two-slot
    bf16 window read faster staged, an fp32 one as fast as or faster than
    that as a component packet).
    """
    from ..tile_strategy import BlockSizeTileStrategy

    env = CompileEnvironment.current()
    if env.backend.name != "cute" or state.fx_node is None or "None" in index_exprs:
        return None
    if tensor.dtype not in target_facts.COMPONENT_PACKET_DTYPES:
        return None
    if len(subscript) != tensor.ndim or len(index_exprs) != tensor.ndim:
        return None
    if not all(type(idx) is int or isinstance(idx, torch.SymInt) for idx in subscript):
        return None
    # The trailing coordinates: literals (one component of a contiguous
    # group) or component tiles (all of them), not a mix.
    components = 1
    first = 0
    component_blocks: list[int] = []
    lane_dim = tensor.ndim - 1
    while lane_dim >= 0:
        index = subscript[lane_dim]
        if type(index) is int and not component_blocks:
            size = _specialized_int(env, tensor.shape[lane_dim])
            if size is None or not 0 <= index < size:
                return None
            first += index * components
        elif components == 1 or component_blocks:
            lane = _cute_component_lane_extent(
                state, tensor, lane_dim, index, index_exprs[lane_dim]
            )
            if lane is None:
                break
            block, size = lane
            component_blocks.insert(0, block)
        else:
            break
        if _specialized_int(env, tensor.stride(lane_dim)) != components:
            return None
        components *= size
        lane_dim -= 1
    if lane_dim < 0 or components < 2:
        return None
    lane_index = subscript[lane_dim]
    if not isinstance(lane_index, torch.SymInt):
        return None
    block_id = _cute_tile_axis_block_id(lane_index)
    if block_id is None or _specialized_int(env, tensor.stride(lane_dim)) != components:
        return None
    if not isinstance(_cute_lane_strategy(state, block_id), BlockSizeTileStrategy):
        return None
    subtile = state.config.config.get("epilogue_subtile")
    if isinstance(subtile, int) and subtile > 1:
        return None
    context = lane_context(state, block_id)
    if context is None or context.flat_multi:
        return None
    vec_width = context.vec_width
    if (
        vec_width <= 1
        or context.base_index_var is None
        or context.lane_body is None
        or context.vec_lane_var is None
    ):
        return None
    packet_bytes = vec_width * components * tensor.dtype.itemsize
    max_bytes = target_facts.widest_packet_bytes(
        env.config_spec.target_device_capability
    )
    if packet_bytes > max_bytes or max_bytes % packet_bytes:
        return None
    if index_exprs[lane_dim] != _cute_active_index_var(state, block_id):
        return None
    if not _cute_tile_unroll_scope_safe(
        state, context, index_exprs[: lane_dim + 1], lane_dim
    ):
        return None
    if not env.block_sizes[block_id].known_multiple(vec_width):
        return None
    if not _cute_tile_start_is_multiple(state, block_id, vec_width):
        return None
    if not (
        cute_tensor_base_is_aligned(env, tensor, packet_bytes)
        and cute_vector_strides_aligned(
            env, tensor, lane_dim, vec_width * components, dims=range(lane_dim)
        )
    ):
        return None
    if component_blocks:
        # Component tiles become loops inside the lane's vector loop, and
        # ``cute_vloop_sink`` asks for the other nest: the vector loop inside
        # them, where a flattened gather along the lane loads one packet per
        # component.  Where the knob has respelled such a gather of this
        # lane, the tiles stay lane loops for the sink.  (Converted, they
        # would hold the packet's appends in a loop of the vector loop's
        # body, which the sink refuses, and the kernel would be generated
        # again without the knob: the knob would do nothing here.)
        lanes = state.device_function.cute_state.lanes
        if context.vec_lane_var in lanes.vloop_sink_shaped_lanes:
            return None
        if not _cute_convert_component_lanes(state, block_id, component_blocks):
            return None
        return _CuteComponentStoreCtx(block_id, lane_dim, 0, components, components)
    return _CuteComponentStoreCtx(block_id, lane_dim, first, 1, components)


def _cute_defer_grid_vector_op(
    state: CodegenState,
    context: LaneLoopContext,
    scalar: ast.AST,
    emit: Callable[[], ast.AST | None],
) -> bool:
    from ..tile_strategy import DeviceGridState

    owner = state.codegen.active_device_loops[context.block_id][-1]
    if not isinstance(owner, DeviceGridState):
        return False
    vloop = context.vloop
    assert vloop is not None
    owner.deferred_vector_ops.append((vloop, scalar, emit))
    return True


def _cute_vector_load_mask_is_lane_only(
    mask_expr: str | None, lane_mask: str | None
) -> bool:
    """The hoist's anchor pointer only protects its own vectorized axis.

    Other masks can invalidate an outer row or gather address even when the
    contiguous vector lies wholly within its column extent. Keep those loads
    behind their original scalar predicate; masking their extracted values
    after an unconditional vector load does not protect memory accesses.
    """
    if mask_expr is None:
        return True

    def lane_only(node: ast.expr) -> bool:
        if isinstance(node, ast.Name):
            return node.id == lane_mask
        if isinstance(node, ast.Constant):
            return node.value is True
        return (
            isinstance(node, ast.BoolOp)
            and isinstance(node.op, ast.And)
            and all(lane_only(value) for value in node.values)
        )

    return lane_only(ast.parse(mask_expr, mode="eval").body)


def _cute_reduction_masked_vec_ok(
    strategy: object,
    tensor: torch.Tensor,
    *,
    byte_packets: bool = False,
    for_store: bool = False,
) -> bool:
    """Whether a masked rolled-reduction lattice may still emit vector packets.

    Only the ``unroll`` protocol of ``LoopedReductionStrategy`` knows how to
    predicate a packet on its chunk (``codegen_device_loop`` placed either a
    chunk-level mask or the whole-chunk predicates in the lane body).  The
    persistent strategy keeps its own late branch-local vectorizer.  The
    integer-carrier dtypes take it, and so do byte packets of a bool row
    under ``cute_bool_byte_packets`` and FP8 packet stores (``byte_packets``):
    their straddling tail chunk handles its in-bounds lanes per element.
    """
    from ..reduction_strategy import LoopedReductionStrategy

    if _unrolled_masked_row(strategy):
        # The row's width divides its extent (``unrolled_masked_row_lanes``):
        # each packet lies wholly inside the row or past it, which the
        # branch-local vectorizer's guard of the packet decides.
        return tensor.dtype in _CUTE_VECTOR_UNROLL_DTYPES or (
            for_store and tensor.dtype is torch.int64
        )
    if not isinstance(strategy, LoopedReductionStrategy):
        return False
    if tensor.dtype not in _CUTE_VECTOR_UNROLL_DTYPES and not byte_packets:
        return False
    if strategy.lane_context.base_index_var is None:
        return False
    return (
        strategy._cute_reduction_chunk_uniform_mask
        or strategy.lane_context.chunk_full_var is not None
    )


def _cute_looped_vec_mask_is_uniform(
    strategy: LoopedReductionStrategy, mask_expr: str | None, lane_mask: str | None
) -> bool:
    """Whether the non-lane mask terms hold one value for the whole V-chunk.

    An outer row mask is defined by the grid prefix and is uniform across the
    chunk, so it may predicate the packet pointer and the vector flush.  A
    term reading a value defined inside the lane body (a per-element gather
    bound) is not, and such a site keeps its scalar accesses.
    """
    if mask_expr is None:
        return True
    non_lane = _cute_vector_load_non_lane_mask(mask_expr, lane_mask)
    if non_lane is None:
        return True
    lane_body = strategy.lane_context.lane_body
    if lane_body is None:
        return False
    written: set[str] = set()
    for stmt in lane_body:
        written.update(ReadWrites.from_ast(stmt).writes)
    reads = set(ReadWrites.from_ast(expr_from_string(non_lane)).reads)
    return not (reads & written)


def _cute_keep_store_operands(
    state: CodegenState, site: AccessSite, context: CuteVectorAccess
) -> tuple[list[str], str | None]:
    """The index expressions and the mask of a picked store for its flush, over
    copies of the kernel's values made at the store's own place.

    The flush runs behind the lanes' loop, where the kernel may have given the row
    or the mask another value::

        row_kept = row
        _tile_store_vals_1_0.append(value)
        row = last - row  # (a step of a loop)
    """
    lane_pos = context.lane_axis_pos
    if lane_pos is None:
        lanes = lane_context(state, context.block_id)
        assert lanes is not None
        lane_pos = lanes.lane_axis(site.index_exprs)
    # (The tiles' own coordinates and masks have one definition.)
    fixed = {site.tensor_name}
    for strategy in state.device_function.tile_strategy.strategies:
        fixed.update(strategy.index_vars.values(), strategy.offset_vars.values())
        fixed.update(strategy.tile_mask_names())
    lane_index = _cute_active_index_var(state, context.block_id)
    lane_mask = _cute_active_mask_var(state, context.block_id)
    fixed.update(name for name in (lane_index, lane_mask) if name is not None)
    texts = [
        expression
        for position, expression in enumerate(site.index_exprs)
        if position != lane_pos
    ]
    if site.mask_expr is not None:
        texts.append(site.mask_expr)
    nodes = [node for text in texts for node in ast.walk(expr_from_string(text))]
    # (``cutlass`` in ``cutlass.Int32(row)`` is no value, and neither is the helper
    # that ``_cute_python_mod(row, 32)`` calls.)
    for node in nodes:
        part = (
            node.value
            if isinstance(node, ast.Attribute)
            else node.func
            if isinstance(node, ast.Call)
            else None
        )
        if isinstance(part, ast.Name):
            fixed.add(part.id)
    names = sorted({node.id for node in nodes if isinstance(node, ast.Name)})
    kept = {
        name: state.device_function.new_var(f"{name}_kept")
        for name in names
        if name not in fixed
    }
    for name, copy in kept.items():
        state.add_statement(statement_from_string(f"{copy} = {name}"))

    def of_the_copies(text: str) -> str:
        return ast.unparse(rename_names(expr_from_string(text), kept))

    return (
        [
            expression if position == lane_pos else of_the_copies(expression)
            for position, expression in enumerate(site.index_exprs)
        ],
        None if site.mask_expr is None else of_the_copies(site.mask_expr),
    )


def _lane_body_belongs_to_packet_passes(
    state: CodegenState, scope: _CuteVloopScope
) -> bool:
    """Whether the passes over the finished lane loop may form the packets of a
    V-loop's body: ``affine_vector_io``, with ``cute_masked_packets``,
    ``cute_pointer_packets`` and ``cute_asm_packets``.  They take loads and stores
    together and find no loop of single elements once a store has left it.

    The body, up to the current site, is theirs when it calls assembly, or still
    loads an element for each lane, every one at a fixed step from lane to lane.
    A load at another place (``scale[page, d // 32]``) or of 64-bit integers (the
    mask of a tokenizer) keeps those passes away, and a body whose loads all
    became packets here leaves them only the store.
    """
    from ..device_function import TensorArg

    # How a name changes from lane to lane: not at all (absent), by a fixed step
    # (True), in another way (False).
    steps: dict[str, bool] = dict.fromkeys(scope.unavailable, True)

    def step(node: ast.AST) -> bool | None:
        match node:
            case ast.Name(id=name):
                return steps.get(name)
            case ast.BinOp(left=left, op=ast.Add() | ast.Sub(), right=right):
                sides = {step(left), step(right)} - {None}
                return None if not sides else sides == {True}
            case ast.BinOp(left=left, op=ast.Mult(), right=right):
                first, second = step(left), step(right)
                if first is None or second is None:
                    return first if second is None else second
                return False
            case ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id="cutlass"), attr="Int32" | "Int64"
                ),
                args=[value],
                keywords=[],
            ):
                return step(value)
        return None if steps.keys().isdisjoint(names_read(node)) else False

    wide = {
        argument.name
        for argument in state.device_function.arguments
        if isinstance(argument, TensorArg)
        and argument.fake_value.dtype in (torch.int64, torch.uint64)
    }
    loads: set[bool] = set()
    for statement in scope.body:
        for node in ast.walk(statement):
            if not isinstance(node, ast.Call):
                continue
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "_cute_inline_asm_elementwise"
            ):
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr == "load":
                pointer = node.args[0] if node.args else node.func.value
                moves = step(pointer)
                if moves is not None:
                    # (Their packets hold no 64-bit integers.)
                    loads.add(moves and wide.isdisjoint(names_read(pointer)))
        written = ReadWrites.from_ast(statement).writes
        moves = step(
            statement.value if isinstance(statement, ast.Assign) else statement
        )
        if moves is not None:
            steps.update(dict.fromkeys(written, moves))
    return loads == {True}


def _cute_picked_row_store_ctx(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    site: AccessSite,
    extra_mask: ast.AST | None,
) -> CuteVectorAccess | None:
    """The packets in which a lane loop or a rolled reduction stores a row that
    an index picks or the kernel masks, None where it cannot.

    The flush runs once, after the V-loop, under the store's whole predicate.
    So the mask, the picked row and its bound must hold one value for the V
    lanes: ``hl.store(out, [row, :], q, extra_mask=(row >= 0)[:, None])``
    writes a packet or none of it, a mask along the row stays per element.
    """
    from ..reduction_strategy import LoopedReductionStrategy

    env = CompileEnvironment.current()
    if not _cute_address_is_traced(env, tensor):
        # (These rows were stored one element at a time.)
        return None
    context = _cute_vector_load_ctx(
        state,
        tensor,
        subscript,
        site.index_exprs,
        extra_mask,
        allow_gathered_index=True,
        for_store=True,
    )
    if context is None:
        return None
    strategy = _cute_lane_strategy(state, context.block_id)
    if context.mode == "tile_unroll":
        lanes = lane_context(state, context.block_id)
        if lanes is None or site.index_exprs[
            lanes.lane_axis(site.index_exprs)
        ] != _cute_active_index_var(state, context.block_id):
            # (A shifted or folded column: no such store was a packet before.)
            return None
        scope = _cute_tile_unroll_vloop_scope(state, strategy, context.block_id, tensor)
        if (
            scope is None
            or context.flat_rows is not None
            or _lane_body_belongs_to_packet_passes(state, scope)
            or _cute_tile_unroll_uniform_definitions(
                scope,
                site.index_exprs,
                lanes.lane_axis(site.index_exprs),
                None
                if site.mask_expr is None
                else _cute_vector_load_non_lane_mask(
                    site.mask_expr, _cute_active_mask_var(state, context.block_id)
                ),
                across_stores=True,
                mask_along_lanes=False,
            )
            is None
        ):
            return None
        return context
    if (
        # (A roll's picked rows without a mask go out in the packets that check
        # their address as they run, ``affine_vector_io``.)
        extra_mask is None
        or not isinstance(strategy, LoopedReductionStrategy)
        or _cute_looped_unroll_uniform_definitions(
            state,
            strategy,
            site.index_exprs,
            site.mask_expr,
            lane_axis_pos=context.lane_axis_pos,
        )
        is None
    ):
        return None
    return context


def _cute_vector_load_non_lane_mask(
    mask_expr: str, lane_mask: str | None
) -> str | None:
    """Conjunction of the mask terms other than the lane mask (None if none).

    A surviving term (an outer tile mask, the ``index < size`` bound of a
    gathered coordinate) still predicates a whole V-wide packet once
    ``_cute_tile_unroll_uniform_definitions`` proves it reads only values
    available above the constexpr V-loop.
    """
    terms: list[str] = []

    def collect(node: ast.expr) -> None:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            for value in node.values:
                collect(value)
        elif not (
            (isinstance(node, ast.Name) and node.id == lane_mask)
            or (isinstance(node, ast.Constant) and node.value is True)
        ):
            terms.append(ast.unparse(node))

    collect(ast.parse(mask_expr, mode="eval").body)
    if not terms:
        return None
    return " and ".join(f"({term})" for term in terms)


@dataclasses.dataclass(frozen=True)
class _CuteLaneIndexFacts:
    """How the vectorized block's per-element index relates to its lane base.

    The lane setup defines ``index_var = base_var + cutlass.Int32(vec_lane_var)``
    for the constexpr lane ``vec_lane_var`` in ``[0, vec_width)``.  ``aligned``
    records that ``base_var`` is provably a multiple of ``vec_width`` (the tile
    begins at a multiple of V and the block, the per-thread span and the lane
    stride are multiples of V), so a predicate on ``index_var`` whose truth
    cannot change inside an aligned V-wide span can be evaluated once at the
    base.
    """

    index_var: str
    base_var: str
    vec_lane_var: str
    vec_width: int
    aligned: bool
    aligned_vars: frozenset[str] = frozenset()
    # Names known to hold integers: the index and offset vars of the active
    # tiles (``chunk_lanes.lane_form``).
    integer_vars: frozenset[str] = frozenset()
    # True when the per-element lane index is proven nonnegative (e.g. a
    # flattened multi-dim grid starting at 0), so C-style ``%`` matches
    # floored modulo for positive divisors.
    nonnegative: bool = False
    # What the names assigned above the lanes stand for, each one value for
    # the packet: ``v_1 = indices_1 * 32`` is a multiple of 8.  Most tiles load at
    # their own index, which asks for none.
    outer: Callable[[], Mapping[str, ast.expr]] = dict
    # The tensors of integers a coordinate may load from (``idx[y]``).
    integer_tensors: frozenset[str] = frozenset()
    # The least and greatest index of a chunk with a live lane, where the loop
    # says them: ``index + 3`` does not wrap in a short tile.
    index_range: tuple[int, int] = (-(1 << 63), (1 << 63) - 1)
    # Whether the kernel's ``index_dtype`` is, and the index with it.
    unsigned: bool = False
    # Whether the access takes the packets of plain arithmetic only
    # (``LaneChunk.plain``).
    plain: bool = False
    # The facts that a tensor has instead which the kernel writes, for one that it
    # only loads (``_cute_only_loaded``).
    if_written: _CuteLaneIndexFacts | None = None
    # The lane that the packet starts at.  The lanes of a rolled row can load in
    # several packets (``_cute_looped_unroll_uniform_definitions``).
    first: int = 0

    @functools.cached_property
    def chunk(self) -> LaneChunk:
        """The V lanes as ``chunk_lanes`` proves index forms over them."""
        return LaneChunk(
            self.index_var,
            self.vec_width,
            self.outer(),
            aligned=self.aligned_vars,
            integers=self.integer_vars | {self.base_var, *self.aligned_vars},
            integer_tensors=self.integer_tensors,
            plain="tile" if self.plain else "",
            nonnegative=self.nonnegative,
            low=self.index_range[0],
            high=self.index_range[1],
            unsigned=self.unsigned,
        )


@dataclasses.dataclass(frozen=True)
class CuteLaneRelocation:
    """Body definitions a packet hoist reads above a lane loop's V-loop.

    ``statements`` are V-loop body statements (a gathered row index, a mask
    term) whose values the hoisted packet load in ``lane_body`` needs before
    the constexpr V-loop ``vloop``.  A device loop applies the relocation at
    once, and restores what it moved when its body is complete.  A grid body is
    placed around its lane loops later by ``DeviceGridState.wrap_body``, which
    leaves the definitions in the body when its placement emits them before the
    loop and applies the relocation otherwise.
    """

    lane_body: list[ast.AST]
    vloop: ast.For
    statements: list[ast.AST]

    def apply(self, body: list[ast.AST]) -> None:
        """Move the statements still in ``body`` above their first reader."""
        moved = [
            statement
            for statement in self.statements
            if any(statement is candidate for candidate in body)
        ]
        if not moved:
            return
        for statement in moved:
            body.remove(statement)
        written = {
            name
            for statement in moved
            for name in ReadWrites.from_ast(statement).writes
        }
        position = len(self.lane_body)
        for index, statement in enumerate(self.lane_body):
            if (
                statement is self.vloop
                or set(ReadWrites.from_ast(statement).reads) & written
            ):
                position = index
                break
        self.lane_body[position:position] = moved

    def restore(self, body: list[ast.AST] | list[ast.stmt], fn: DeviceFunction) -> None:
        """Start each lane from the value that the packet read of a variable
        that the complete ``body`` of the V-loop assigns again::

            v_1 = indices_0 + 0
            vec = cute.arch.load(x.iterator + v_1 * 128 + lane_base_1, ...)
            v_1_first = v_1
            for vec_lane_1 in cutlass.range_constexpr(8):
                v_1 = v_1_first  # or a lane goes on from the ``v_1`` before it
                value = vec[vec_lane_1]
                for tile_offset_2 in range(0, 3):
                    v_1_copy_0 = v_1
                    v_3 = 3 - v_1_copy_0  # ``v_1`` itself in the end
        """
        if not self.statements:
            return
        moved, again = (
            set().union(*(cute_written_variables(s, fn.variable_aliases) for s in part))
            for part in (self.statements, body)
        )
        position = self.lane_body.index(self.vloop)
        for variable in sorted(moved & again):
            first = fn.new_var(f"{variable}_first")
            self.lane_body.insert(
                position, statement_from_string(f"{first} = {variable}")
            )
            body.insert(0, statement_from_string(f"{variable} = {first}"))


def _own_name(name: str) -> tuple[str, ...]:
    """The names of the variable ``name`` where no two names share one."""
    return (name,)


@dataclasses.dataclass(frozen=True)
class _CuteVloopScope:
    """The statement list a tile-vector site lowers into.

    ``unavailable`` holds the names that only exist per V lane (the constexpr
    lane variable and, for a grid, the lane setup ``wrap_body`` will place
    inside this V-loop).  ``deferred`` is the grid's deferred vector-op list,
    whose scalar placeholders must not be relocated.  ``lane_body`` is the
    outer lane body holding ``vloop``; ``lane`` describes the per-element
    lane index when its setup has the recognized form.  ``relocations`` is
    the grid's pending-relocation list (``None`` for a device loop, whose
    relocations apply at once).  ``index_var`` names the block's per-element
    index, the one lane coordinate a packet may take at the block's own lane
    base without ``lane``.  ``aliases`` gives the names of one variable
    (``DeviceFunction.variable_aliases``): the loop below assigns ``v_1`` by the
    name ``v_3``, so the load reads row ``v_3``::

        v_1 = indices_0 + 0
        for tile_offset_2 in range(0, 3):
            v_1_copy_0 = v_1
            v_3 = 3 - v_1_copy_0
        load = (x.iterator + v_1 * 128 + indices_1).load()
    """

    body: list[ast.AST]
    unavailable: frozenset[str]
    deferred: list[tuple[ast.For, ast.AST, Callable[[], ast.AST | None]]]
    lane_body: list[ast.AST]
    vloop: ast.For
    lane: _CuteLaneIndexFacts | None = None
    relocations: list[CuteLaneRelocation] | None = None
    index_var: str = dataclasses.field(kw_only=True)
    setup: tuple[ast.AST, ...] = ()
    aliases: Callable[[str], tuple[str, ...]] = _own_name


@dataclasses.dataclass(frozen=True)
class _CuteTileUnrollHoist:
    """What a tile-vector load needs above the V-loop.

    ``moved`` are the V-loop body statements to relocate above the loop,
    ``uniform_mask`` the packet guard re-expressed at the lane base and
    ``lane_base_expr`` the lane-axis coordinate at the lane base (``None``
    when the coordinate is the block's own index and the base var applies).
    ``index_exprs`` are the packet's coordinates: the site's, except that a
    non-lane coordinate reading the per-element index (the quotient row of
    a de-linearized subscript) is evaluated at the lane base;
    ``rows_at_lane_base`` says whether any was.
    """

    moved: list[ast.AST]
    uniform_mask: str | None
    lane_base_expr: str | None
    index_exprs: list[str]
    rows_at_lane_base: bool = False


def _cute_rolled_lane_index_facts(
    state: CodegenState,
    strategy: LoopedReductionStrategy,
    tensor: torch.Tensor,
    vec_lane_var: str,
    expressions: Iterable[str],
    width: int,
) -> _CuteLaneIndexFacts | None:
    """What the lanes of a rolled reduction's V-loop
    (``CuteLoopedReductionEmitter.emit_lane_loop_body``) make of the
    ``expressions`` of a load of ``tensor``, its index and its mask:

        for roffset_1 in range(0, 4096, 1024):
            for reduction_lane_1 in range(1):
                reduction_lane_base_1 = roffset_1 + thread_idx * 8 + ...
                for reduction_vec_lane_1 in range_constexpr(8):
                    rindex_1 = reduction_lane_base_1 + reduction_vec_lane_1

    Each chunk starts at a multiple of the vector width, and so of ``width``, which
    divides it: the loop starts at 0 and steps by whole chunks of every thread.  The
    facts are those of the first ``width`` lanes, and hold for the next ones from
    ``reduction_lane_base_1 + width``."""
    block_index = strategy.block_index
    base_var = strategy.lane_context.base_index_var
    vloop = strategy.lane_context.vloop
    if (
        base_var is None
        or vloop is None
        or not _indexed_packets(state, block_index, tensor)
    ):
        return None
    known = _address_definitions(state, strategy, vec_lane_var, expressions, width)
    if known is None:
        return None
    own = {name for stmt in vloop.body for name in ReadWrites.from_ast(stmt).writes}
    return _CuteLaneIndexFacts(
        strategy.index_var(block_index),
        base_var,
        vec_lane_var,
        width,
        aligned=True,
        aligned_vars=frozenset((base_var, strategy.offset_var(block_index))),
        integer_vars=known.integers,
        integer_tensors=known.integer_tensors,
        index_range=_cute_index_range(
            [
                (
                    sympy.S.Zero,
                    CompileEnvironment.current().block_sizes[block_index].numel,
                )
            ],
            # (The packets of a chunk have one guard, that of all its lanes.)
            strategy._cute_reduction_vec_width,
        ),
        unsigned=not CompileEnvironment.current().index_dtype.is_signed,
        outer=lambda: {
            name: value for name, value in known.definitions.items() if name not in own
        },
    )


def _cute_reloaded_stores(
    state: CodegenState, tensor: torch.Tensor, tensor_name: str, index_exprs: list[str]
) -> list[CuteTileVecStoreSite]:
    """The collected stores of a rolled reduction whose element a load of the same lane
    loads again, with no barrier between the two.

    The walk that places the barriers has none for a ``while`` body or a branch, and
    marks the load instead (``INTRA_LOOP_UNFENCED_META``)::

        while step < n:
            x[i, :] = x[i, :] + y[i, :]  # vals_0.append(vec_0[lane] + ...)
            x[i, :] = x[i, :] * 2  # vals_1.append(vec_0[lane] * 2)

    ``vec_0`` is loaded ahead of the V-loop and ``vals_0`` stored behind it, so that the row
    would end as twice what it was before the first store.  The second load has to take its
    element where it stands, and the store to leave its packet (``check_reloaded_stores``).

    At another address the element may be another lane's, which stores it later, as in a
    view that is shifted along the row: such a load is refused.  A store that is proven to
    reach nothing that the load does, as ``x[i, 0, :]`` for ``x[i, 1, :]``, is not among
    them.  Nor is that of a row that an index picks or a mask guards: it leaves its packet
    for any later access, and no load behind it has one."""
    from ..device_function import TensorArg
    from ..loop_dependency_checker import INTRA_LOOP_UNFENCED_META
    from ..loop_dependency_checker import _storage_id
    from ..reduction_strategy import LoopedReductionStrategy
    from .scan_ops import _lie_apart

    load_node = state.fx_node
    if load_node is None or INTRA_LOOP_UNFENCED_META not in load_node.meta:
        return []
    contexts = {
        id(loop.strategy): loop.strategy.lane_context
        for loops in state.codegen.active_device_loops.values()
        for loop in loops
        if isinstance(loop.strategy, LoopedReductionStrategy)
    }
    sites = [
        site
        for context in contexts.values()
        for site in context.vec_stores
        if not site.picked
    ]
    if not sites:
        return []
    env = CompileEnvironment.current()
    evaluator = state.device_function._config_evaluator()
    tensors = {
        argument.name: argument.fake_value
        for argument in state.device_function.arguments
        if isinstance(argument, TensorArg)
    }
    found = []
    for site in sites:
        stored = tensors[site.tensor_name]
        if _storage_id(stored) != _storage_id(tensor) or (
            site.node is not None
            # ``_lie_apart`` compares the traced offsets within one storage.  A launch may
            # have others for a view that the host code places by an offset of the
            # storage, as in ``x.as_strided(size, stride, 64)``.  It also takes strides
            # that it does not know for usual ones.
            and stored.untyped_storage() is tensor.untyped_storage()
            and env.tensor_placement_is_known(tensor)
            and env.tensor_placement_is_known(stored)
            and env.rows_lie_apart(tensor)
            and env.rows_lie_apart(stored)
            and _lie_apart(evaluator, load_node, site.node)
        ):
            continue
        own = _cute_store_address(site)
        pointer = expr_from_string(_cute_scalar_pointer_expr(tensor_name, index_exprs))
        if own is None or ast.unparse(own) != ast.unparse(pointer):
            raise exc.BackendUnsupported(
                "cute",
                f"packets of a row that {site.tensor_name} stores and {tensor_name} may "
                "load again, in a loop or branch where no barrier orders the two",
            )
        site.reloaded = True
        found.append(site)
    return found


def _cute_store_address(site: CuteTileVecStoreSite) -> ast.expr | None:
    """The address of a collected store in its lane.  A component group stores several
    elements per lane, and an atomic's site is no store: neither has the one address."""
    from .lane_loops.owner_guards import _memory_write_calls
    from .packet_access import match_packet_access

    calls = _memory_write_calls(site.scalar_stmt)
    if site.group is None and len(calls) == 1:
        access = match_packet_access(calls[0])
        if access is not None and access.kind == "store":
            return access.pointer
    return None


def check_reloaded_stores(
    context: LaneLoopContext,
    device_function: DeviceFunction,
    body: Sequence[ast.AST],
    restored: Sequence[CuteTileVecStoreSite],
) -> None:
    """Refuse a roll with a store that is still in its packet, behind the load that has to
    see it (``CuteTileVecStoreSite.reloaded``).

    Where that load gave up a packet of its own, no other lane may reach the stored
    elements:

    - Ahead of the store, as in ``z[i, :] = ahead[i, :]``, ``x[i, :] = y[i, :]``,
      ``w[i, :] = x[i, :]`` with ``ahead`` the elements next to those of ``x``.  The store
      would have to come behind the first statement of the next lane.
    - Behind the store, through an argument or a pointer that the walk takes for other
      memory.  If it is the same after all, such an access may miss the store.  As long as
      the load did, too, ``x[i, :] - other[i, :]`` was right."""
    from ..device_function import TensorArg
    from ..loop_dependency_checker import _storage_id

    sites = [site for site in (*context.vec_stores, *restored) if site.reloaded]
    if not sites:
        return
    storages = {
        argument.name: _storage_id(argument.fake_value)
        for argument in device_function.arguments
        if isinstance(argument, TensorArg)
    }
    disjoint = device_function.proven_disjoint_tensor_pairs()
    others: set[str] = set()
    for site in sites:
        place = next(
            (i for i, each in enumerate(body) if each is site.scalar_stmt), None
        )
        if place is None:
            others.add(site.tensor_name)
        elif site.spares_a_packet:
            ahead, behind = (
                _cute_accesses_ahead_of_site(
                    site, part, context.vec_stores, {*storages}, disjoint
                )
                for part in (body[:place], body[place + 1 :])
            )
            packets = (
                name
                for name, *_ in context.vec_loads
                if frozenset((name, site.tensor_name)) not in disjoint
            )
            others.update(ahead)
            others.update(
                name
                for name in (*behind, *packets)
                if storages.get(name) != storages[site.tensor_name]
            )
    if others:
        names = ", ".join(sorted({site.tensor_name for site in sites}))
        raise exc.BackendUnsupported(
            "cute",
            f"packets of a row of {names} that is stored and loaded again, in a loop or "
            "branch where no barrier orders the two, beside another access of "
            f"{', '.join(sorted(others))} that may reach the row",
        )


def _cute_looped_unroll_uniform_definitions(
    state: CodegenState,
    strategy: LoopedReductionStrategy,
    index_exprs: list[str],
    mask_expr: str | None,
    *,
    lane_axis_pos: int | None = None,
    loaded: str | None = None,
    tensor: torch.Tensor | None = None,
) -> tuple[_CuteVloopScope, list[_CuteTileUnrollHoist]] | None:
    """Prove the row pointer and mask above a rolled reduction's V-loop.

    Generated copies of an outer row coordinate may sit inside the V-loop.
    Reuse the tile protocol's pure single-assignment proof to relocate those
    copies and their dependencies. The actual lane index and constexpr lane
    stay unavailable; a mask or row gather depending on either remains scalar.

    The packet loads before every statement the V-loop body holds so far.
    Besides register computations and loads, it may pass a packet store's
    per-lane append (a trace-time list: the store reaches memory after the
    V-loop, or in it once the roll restores its scalar form, behind the
    packet either way) and, when no write in the kernel can alias the
    tensor ``loaded``, a read-after-write barrier
    (``HELION_RAW_BARRIER_TENSORS_ATTR``) ordering another tensor's stores
    before that tensor's load.  The packet of a load of ``tensor`` may also step
    through an index (``_cute_rolled_lane_index_facts``).

    Where such an index steps by one over fewer lanes, they load in several packets of
    the widest width that it does so over.  The row below has blocks of 30 elements
    at a pitch of 32.  Lane 6 of 8 can be the first one of a block, two elements
    further on, but pairs of lanes stay together::

        # x[32 * (r // 30) + r % 30], for the lanes r = base + 0, ..., base + 7
        vec_0 = cute.arch.load(x.iterator + 32 * (base // 30) + base % 30, ...)
        vec_1 = cute.arch.load(
            x.iterator + 32 * ((base + 2) // 30) + (base + 2) % 30, ...
        )
        ...
        for lane in cutlass.range_constexpr(8):
            load = (vec_0, vec_1, vec_2, vec_3)[lane // 2][lane % 2]

    Returned are the scope and what each packet needs above the V-loop.
    """
    from ..device_function import TensorArg
    from ._ast_pass_utils import _is_proven_relocatable_assignment

    vloop = strategy.lane_context.vloop
    lane_body = strategy.lane_context.lane_body
    appends = {
        id(statement): site
        for site in strategy.lane_context.vec_stores
        for statement in site.site_statements()
    }

    @functools.cache
    def never_written() -> bool:
        return _cute_load_source_is_never_written(state)

    @functools.cache
    def written_alone(name: str) -> bool:
        """Whether no other tensor argument may overlap ``name``."""
        disjoint = state.device_function.proven_disjoint_tensor_pairs()
        return all(
            frozenset((name, argument.name)) in disjoint
            for argument in state.device_function.arguments
            if isinstance(argument, TensorArg) and argument.name != name
        )

    def passable(statement: ast.stmt) -> bool:
        if _is_proven_relocatable_assignment(statement, allow_load=True):
            return True
        if (site := appends.get(id(statement))) is not None:
            # (A row that an index picks or a mask guards was stored in the lanes
            # before it had packets, where every later load saw it.)
            return not site.picked or (
                site.tensor_name != loaded and written_alone(site.tensor_name)
            )
        return (
            getattr(statement, HELION_RAW_BARRIER_TENSORS_ATTR, None) is not None
            and never_written()
        )

    if (
        vloop is None
        or lane_body is None
        or not isinstance(vloop.target, ast.Name)
        or state.codegen.statements_stack[-1] is not vloop.body
        or vloop not in lane_body
        or not all(passable(statement) for statement in vloop.body)
    ):
        return None
    index_var = strategy.index_var(strategy.block_index)
    scope = _CuteVloopScope(
        cast("list[ast.AST]", vloop.body),
        frozenset((vloop.target.id, index_var)),
        [],
        lane_body,
        vloop,
        index_var=index_var,
        aliases=state.device_function.variable_aliases,
    )
    non_lane = (
        _cute_vector_load_non_lane_mask(mask_expr, strategy._mask_var)
        if mask_expr is not None
        else None
    )
    lane_pos = len(index_exprs) - 1 if lane_axis_pos is None else lane_axis_pos
    lanes = width = strategy._cute_reduction_vec_width
    while True:
        facts = (
            None
            if tensor is None
            else _cute_rolled_lane_index_facts(
                state,
                strategy,
                tensor,
                vloop.target.id,
                index_exprs if mask_expr is None else [*index_exprs, mask_expr],
                width,
            )
        )
        packets: list[_CuteTileUnrollHoist] = []
        for first in range(0, lanes, width):
            packet = _cute_tile_unroll_uniform_definitions(
                dataclasses.replace(
                    scope, lane=facts and dataclasses.replace(facts, first=first)
                ),
                index_exprs,
                lane_pos,
                non_lane,
            )
            if packet is None:
                break
            packets.append(packet)
        else:
            return scope, packets
        width //= 2
        if facts is None or width == 1:
            return None


def _cute_grid_lane_setup_names_from_depth(
    grid: DeviceGridState, depth: int
) -> set[str]:
    """Lane-setup names ``DeviceGridState.wrap_body`` defines at ``depth`` or deeper.

    Replays the placement rule of ``wrap_body``: a setup statement lives in the
    deepest lane scope whose lane / base / constexpr-lane variable it reads
    (transitively through earlier setup), and in the innermost scope when it
    reads none.  Definitions at the vectorized lane's own depth land inside
    its V-loop, so a packet hoisted above that loop cannot read them.
    """
    lane_scope_names: list[set[str]] = []
    for lane_var, _extent in grid.lane_loops:
        names = {lane_var}
        wrapper = grid.vec_lane_wrappers.get(lane_var)
        if wrapper is not None:
            names.update((wrapper.vec_lane_var, wrapper.base_index_var))
        lane_scope_names.append(names)
    innermost = len(grid.lane_loops) - 1
    setup_depths: dict[str, int] = {}
    result: set[str] = set()
    for statement in grid.lane_setup_statements:
        rw = ReadWrites.from_ast(statement)
        reads = set(rw.reads)
        depths = [
            index for index, names in enumerate(lane_scope_names) if reads & names
        ]
        depths.extend(setup_depths[name] for name in reads if name in setup_depths)
        statement_depth = max(depths) if depths else innermost
        for name in rw.writes:
            setup_depths[name] = statement_depth
            if statement_depth >= depth:
                result.add(name)
    return result


def _cute_tile_unroll_vloop_scope(
    state: CodegenState, strategy: object, block_id: int, tensor: torch.Tensor
) -> _CuteVloopScope | None:
    """Locate the V-loop body of ``block_id``'s lane loop at the current site, an
    access of ``tensor``.

    Same structural requirements as ``_cute_tile_unroll_scope_safe``: the
    current statement list is the V-loop body (device loop) or the grid body
    that ``DeviceGridState.wrap_body`` later plugs into the pre-built V-loop.
    """
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState
    from ..tile_strategy import PerThreadFlattenedTileStrategy
    from ..tile_strategy import PerThreadNDTileStrategy

    if not isinstance(
        strategy, (PerThreadNDTileStrategy, PerThreadFlattenedTileStrategy)
    ):
        return None
    loops = state.codegen.active_device_loops.get(block_id)
    if not loops:
        return None
    owner = loops[-1]
    stack = state.codegen.statements_stack
    body = stack[-1]
    context = strategy.lane_context(block_id)
    vloop = context.vloop
    vec_lane_var = context.vec_lane_var
    if vloop is None or vec_lane_var is None:
        return None
    unavailable = {vec_lane_var}
    deferred: list[tuple[ast.For, ast.AST, Callable[[], ast.AST | None]]] = []
    relocations: list[CuteLaneRelocation] | None = None
    if isinstance(owner, DeviceGridState):
        if len(stack) < 2 or stack[-2] is not owner.hoist_parent_statements:
            return None
        depth = None
        for index, (lane_var, _extent) in enumerate(owner.lane_loops):
            wrapper = owner.vec_lane_wrappers.get(lane_var)
            if wrapper is not None and wrapper.vloop is vloop:
                depth = index
        if depth is None:
            return None
        unavailable |= _cute_grid_lane_setup_names_from_depth(owner, depth)
        deferred = owner.deferred_vector_ops
        relocations = owner.pending_relocations
    elif isinstance(owner, DeviceLoopState):
        if body is not owner.inner_statements or vloop.body is not body:
            return None
    else:
        return None
    setup = owner.lane_setup_statements if isinstance(owner, DeviceGridState) else body
    lane_body = context.lane_body
    assert lane_body is not None
    return _CuteVloopScope(
        body,
        frozenset(unavailable),
        deferred,
        lane_body,
        vloop,
        _cute_lane_index_facts(state, strategy, block_id, owner, setup, tensor),
        relocations,
        index_var=strategy.index_var(block_id),
        setup=tuple(setup) if context.flat_multi else (),
        aliases=state.device_function.variable_aliases,
    )


def _cute_flat_multi_inner_block(
    strategy: object, block_id: int, vec_width: int
) -> bool:
    """Whether ``strategy`` is a multi-block flattened tile whose fastest dim is
    the vectorized ``block_id`` with V-aligned flat lane bases."""
    from ..tile_strategy import PerThreadFlattenedTileStrategy

    return (
        isinstance(strategy, PerThreadFlattenedTileStrategy)
        and len(strategy.block_ids) > 1
        and block_id == strategy.block_ids[-1]
        and strategy._reorder(strategy.block_ids)[0] == block_id
        and isinstance(strategy.block_size, int)
        and vec_width > 1
        and strategy.block_size % vec_width == 0
        and strategy._elements_per_thread % vec_width == 0
    )


def _cute_lane_index_facts(
    state: CodegenState,
    strategy: CuteLaneTileStrategy,
    block_id: int,
    owner: DeviceLoopOrGridState,
    setup: list[ast.AST],
    tensor: torch.Tensor,
) -> _CuteLaneIndexFacts | None:
    """Recognize ``index = base + cutlass.Int32(vec_lane)`` in the lane setup."""
    context = strategy.lane_context(block_id)
    base_var = context.base_index_var
    vec_lane_var = context.vec_lane_var
    vec_width = context.vec_width
    is_flat_multi = _cute_flat_multi_inner_block(strategy, block_id, vec_width)
    index_var = (
        strategy.offset_var(-1)
        if is_flat_multi
        else _cute_active_index_var(state, block_id)
    )
    if index_var is None or base_var is None or vec_lane_var is None or vec_width <= 1:
        return None
    definitions = [
        statement for statement in setup if assigned_name(statement) == index_var
    ]
    if len(definitions) != 1:
        return None
    definition = definitions[0]
    assert isinstance(definition, ast.Assign)
    if ast.unparse(definition.value) != f"{base_var} + cutlass.Int32({vec_lane_var})":
        return None
    aligned = (
        True
        if is_flat_multi
        else _cute_lane_base_is_vec_aligned(strategy, block_id, owner, vec_width)
    )
    aligned_vars = (
        frozenset((base_var,))
        if is_flat_multi
        else frozenset((strategy.offset_var(block_id),))
    )
    plain = _CuteLaneIndexFacts(
        index_var,
        base_var,
        vec_lane_var,
        vec_width,
        aligned,
        aligned_vars,
        _tile_coordinates(state),
        nonnegative=is_flat_multi,
        index_range=_cute_index_range(
            [
                (None, None) if info is None else (_loop_begin(info), info.end_expr)
                for info in map(
                    owner.block_id_to_info.get,
                    strategy.block_ids if is_flat_multi else [block_id],
                )
            ],
            vec_width,
        ),
        unsigned=not CompileEnvironment.current().index_dtype.is_signed,
        plain=True,
    )
    if not _cute_takes_proven_packets(state.codegen, tensor):
        return plain
    single = _single_definitions(state)
    return dataclasses.replace(
        plain,
        # (The index itself stays what the proof counts by.)
        outer=lambda: {
            name: value
            for name, value in single().items()
            if name not in (index_var, base_var, vec_lane_var)
        },
        integer_tensors=_integer_tensors(state),
        plain=False,
        if_written=plain,
    )


def _single_definitions(state: CodegenState) -> Callable[[], dict[str, ast.expr]]:
    """What the names that the code so far assigns once stand for: ``row = 64 *
    idx[y]`` is a multiple of 8.  A name that a loop or a branch assigns again
    has no one value, and one that is assigned from itself has another before, as
    the program id has where a second grid begins (``_address_definitions``).

    The answer is that of now whenever it is asked for: a grid asks when its body is
    complete and no longer the code so far."""
    changed = {**state.device_function.merged_values, **state.codegen.open_loop_names()}
    assigned = _persistent_assignments(state)
    return lambda: {
        name: value
        for name, (value, *more) in assigned.items()
        if value is not None
        and not more
        and name not in changed
        and name not in names_read(value)
    }


def _loop_begin(info: LoopDimInfo) -> sympy.Expr | None:
    """Where the loop begins, None where that is data dependent: a grid without
    an explicit begin starts at zero, a lifted begin without a symbolic value
    is loaded."""
    if info.begin_expr is None and info.begin_var_name is None:
        return sympy.S.Zero
    return info.begin_expr


def _cute_index_range(
    loops: Sequence[tuple[sympy.Expr | None, int | torch.SymInt | sympy.Expr | None]],
    vec_width: int,
) -> tuple[int, int]:
    """The least and greatest index of a V-aligned chunk with a live lane, of a
    loop from ``begin`` to ``end`` or of the flat index over several; the ends
    of its dtype where the loops do not say.  A flat index that may pass 32 bits
    is 64-bit whatever the kernel's index dtype (``_wide_flat_index``)."""
    env = CompileEnvironment.current()
    limits = torch.iinfo(env.index_dtype if len(loops) == 1 else torch.int64)
    begin, end = (
        None if value is None else _specialized_int(env, value) for value in loops[0]
    )
    if len(loops) > 1:
        # The flat index counts the elements from 0.
        begin, end = 0, 1
        for first, last in loops:
            if first is None or last is None or end is None:
                end = None
                continue
            start, stop = _specialized_int(env, first), _specialized_int(env, last)
            end = None if start is None or stop is None else end * (stop - start)
    low = limits.min if begin is None else max(limits.min, begin)
    high = limits.max if end is None else min(limits.max, end + vec_width - 1)
    return low, high


def _cute_lane_base_is_vec_aligned(
    strategy: CuteLaneTileStrategy,
    block_id: int,
    owner: DeviceLoopOrGridState,
    vec_width: int,
) -> bool:
    """Whether every per-thread lane base of ``block_id`` is a multiple of V.

    The base is ``tile_offset + thread * EPT + lane * V`` (or the strided
    ``tile_offset + (lane * NT + thread) * V``): a multiple of V when the tile
    begins at a multiple of V (zero for ``hl.tile(size)``), the block and any
    cluster slice are multiples of V and the per-thread span is too.  The
    flattened strategy derives its per-dim indices from a flat base and is
    not covered.
    """
    from ..tile_strategy import PerThreadNDTileStrategy

    if not isinstance(strategy, PerThreadNDTileStrategy):
        return False
    if block_id not in strategy.block_ids:
        return False
    block_size = strategy.block_size
    if isinstance(block_size, (list, tuple)):
        block_size = block_size[strategy.block_ids.index(block_id)]
    static_block = strategy._configured_block_size_int(block_size)
    if static_block is None or static_block % vec_width != 0:
        return False
    if strategy._elements_per_thread_for_block(block_id) % vec_width != 0:
        return False
    cluster_n = strategy.lane_cluster_n(block_id)
    if cluster_n > 1 and (static_block // cluster_n) % vec_width != 0:
        return False
    return _cute_tile_begins_at_multiple(owner, block_id, vec_width)


def _cute_tile_begins_at_multiple(
    owner: DeviceLoopOrGridState, block_id: int, vec_width: int
) -> bool:
    """Whether ``owner``'s tile of ``block_id`` begins at a known multiple of
    ``vec_width``."""
    info = owner.block_id_to_info.get(block_id)
    if info is None or (begin := _loop_begin(info)) is None:
        return False
    return begin == 0 or CompileEnvironment.current().known_multiple(begin, vec_width)


def _cute_clone_expr(node: ast.AST) -> ast.expr:
    return ast.parse(ast.unparse(node), mode="eval").body


def cute_written_variables(
    statement: ast.AST, aliases: Callable[[str], tuple[str, ...]]
) -> set[str]:
    """The variables that ``statement`` assigns at any depth, each by the first
    of its names (``_CuteVloopScope.aliases``)."""
    names = {*ReadWrites.from_ast(statement).writes, *binding_names(statement)}
    return {aliases(name)[0] for name in names}


def _cute_single_definitions(
    scope: _CuteVloopScope, statements: Sequence[ast.AST]
) -> dict[str, ast.expr]:
    """The values behind ``statements`` of the variables that they assign once,
    by a pure, load-free statement whose operands they do not assign afterwards.

    Inlining a value duplicates its computation into the packet guard that
    runs above the V-loop.  A load or an atomic result there would escape the
    checks a relocated statement gets (purity, position before the first
    effect, tensors the body writes), so such names stay names: the guard
    then reads them and the relocation pass proves or rejects their
    definitions.  The per-element lane index stays a name as well (a device
    loop defines it in the body) so the uniformity proof sees it.
    """
    from ._ast_pass_utils import _is_proven_relocatable_assignment

    definitions: dict[str, ast.expr] = {}
    # The definitions that end where a variable is assigned: its own and those
    # that read it.
    ends: dict[str, list[str]] = {}
    written: set[str] = set()
    for statement in statements:
        assigned = cute_written_variables(statement, scope.aliases)
        for variable in assigned:
            for name in ends.pop(variable, ()):
                definitions.pop(name, None)
        name = assigned_name(statement)
        if (
            name is not None
            and assigned.isdisjoint(written)
            and (scope.lane is None or name != scope.lane.index_var)
            and _is_proven_relocatable_assignment(statement, allow_load=False)
        ):
            assert isinstance(statement, ast.Assign)
            definitions[name] = statement.value
            for read in (name, *names_read(statement.value)):
                ends.setdefault(scope.aliases(read)[0], []).append(name)
        written |= assigned
    return definitions


class _CuteInlineDefinitions(ast.NodeTransformer):
    """Inline pure single-assignment body definitions into a cloned expression."""

    def __init__(self, definitions: dict[str, ast.expr]) -> None:
        super().__init__()
        self.definitions = definitions
        self.expanding: set[str] = set()

    def visit_Name(self, node: ast.Name) -> ast.AST:
        value = self.definitions.get(node.id)
        if (
            not isinstance(node.ctx, ast.Load)
            or value is None
            or node.id in self.expanding
        ):
            return node
        self.expanding.add(node.id)
        result = self.visit(_cute_clone_expr(value))
        self.expanding.discard(node.id)
        return result


class _CuteReplaceLoad(ast.NodeTransformer):
    def __init__(self, old: str, new: ast.AST) -> None:
        super().__init__()
        self.old = old
        self.new = new

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if isinstance(node.ctx, ast.Load) and node.id == self.old:
            return _cute_clone_expr(self.new)
        return node


def _cute_inline_definitions(
    node: ast.AST, definitions: dict[str, ast.expr]
) -> ast.expr:
    result = _CuteInlineDefinitions(definitions).visit(_cute_clone_expr(node))
    assert isinstance(result, ast.expr)
    return result


def _cute_scope_definitions(
    scope: _CuteVloopScope, preceding: Sequence[ast.AST] | None = None
) -> dict[str, ast.expr]:
    """``scope``'s V-loop body definitions to inline into the coordinates and the
    guard of a packet behind the statements ``preceding``, by default all of the
    body (``_cute_single_definitions``)."""
    definitions = _cute_single_definitions(
        scope, scope.body if preceding is None else preceding
    )
    if scope.setup and scope.lane is not None:
        for name, value in _cute_single_definitions(scope, scope.setup).items():
            definitions.setdefault(name, value)
    return definitions


def _cute_expanded(expression: str, definitions: dict[str, ast.expr]) -> ast.expr:
    """``expression`` parsed, with ``definitions`` inlined."""
    return _cute_inline_definitions(
        ast.parse(expression, mode="eval").body, definitions
    )


def _cute_at_lane_base(node: ast.expr, lane: _CuteLaneIndexFacts) -> str:
    """``node`` with the per-element index replaced by that of the packet's first lane."""
    first = expr_from_string(
        f"{lane.base_var} + {lane.first}" if lane.first else lane.base_var
    )
    result = _CuteReplaceLoad(lane.index_var, first).visit(_cute_clone_expr(node))
    return ast.unparse(result)


# The largest value every integer cast keeps.
_CUTE_INT32_MAX = (1 << 31) - 1


def _cute_lane_contiguous(node: ast.expr, lane: _CuteLaneIndexFacts) -> bool:
    """Whether ``node`` is ``index + k`` with ``k`` a multiple of V, so the
    lanes of an aligned packet take consecutive values from a multiple of V."""
    return lane.aligned and _proven(contiguous_lanes, node, lane)


def _cute_lane_invariant(node: ast.expr, lane: _CuteLaneIndexFacts) -> bool:
    """Whether ``node`` holds one value on every lane of the packet: it does not
    read the per-element index, or it is ``chunk_lanes.one_value`` of an aligned
    packet.  Index terms that only cancel each other are not trusted."""
    if lane.index_var not in names_read(node):
        return True
    return lane.aligned and _proven(one_value, node, lane)


def _proven(
    proof: Callable[[ast.AST, LaneChunk], bool],
    node: ast.expr,
    lane: _CuteLaneIndexFacts,
) -> bool:
    """``proof`` of ``node`` over the packet's lanes, noted where a tensor that the
    kernel writes would not get it (``note_proven_packet``)."""
    if not proof(node, lane.chunk):
        return False
    if lane.if_written is not None and not proof(node, lane.if_written.chunk):
        note_proven_packet()
    return True


def _cute_and_terms(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return [term for value in node.values for term in _cute_and_terms(value)]
    return [node]


def _cute_lane_uniform_mask(
    scope: _CuteVloopScope,
    uniform_mask: str,
    definitions: dict[str, ast.expr] | None = None,
    *,
    along_lanes: bool = True,
) -> str | None:
    """Re-express ``uniform_mask`` without reading the per-element index.

    Terms that do not read the index are kept verbatim (the relocation pass
    then proves their definitions can move above the V-loop).  A term that
    does read it is inlined through the body's pure single-assignment
    definitions (``_cute_single_definitions``; a loaded flag or an atomic
    result stays a name the relocation pass must prove) and must be a boolean
    combination of comparisons proven uniform across the aligned V-wide span
    (an ``extra_mask`` such as ``tile.index < n`` with ``n % V == 0``, or
    ``(flag > 0) & (tile.index < n)``); it is then evaluated at the lane
    base.  ``None`` when a term varies per lane, keeping the site on scalar
    loads, and without ``along_lanes`` when it reads the index at all.
    ``definitions`` are ``_cute_scope_definitions(scope)``, computed here when not
    given.
    """
    lane = scope.lane
    if definitions is None:
        definitions = _cute_scope_definitions(scope)
    terms: list[str] = []
    for term in _cute_and_terms(ast.parse(uniform_mask, mode="eval").body):
        expanded = _cute_inline_definitions(term, definitions)
        if lane is None or lane.index_var not in names_read(expanded):
            terms.append(ast.unparse(term))
            continue
        if (
            not along_lanes
            or not lane.aligned
            or not _proven(one_truth, expanded, lane)
        ):
            return None
        terms.append(_cute_at_lane_base(expanded, lane))
    return " and ".join(f"({term})" for term in terms)


def _cute_lane_base_coordinate(
    scope: _CuteVloopScope, coordinate: str, definitions: dict[str, ast.expr]
) -> str | None:
    """The lane-axis coordinate of a packet evaluated at its lane base.

    The block's own index maps to the base var.  ``index + k`` (``tile.index -
    n1`` addressing the second half of a concatenation) maps to ``base + k``
    when ``k`` is a multiple of V, so the shifted packet stays aligned and
    contiguous; so does the remainder ``(index + k) mod d`` of a
    de-linearized subscript when ``d`` is one too (``_cute_lane_contiguous``).
    ``None`` keeps the site scalar.  ``definitions`` are
    ``_cute_scope_definitions(scope)``.
    """
    lane = scope.lane
    if lane is None:
        return None
    if coordinate == lane.index_var and not lane.first:
        return lane.base_var
    expanded = _cute_expanded(coordinate, definitions)
    if not _cute_lane_contiguous(expanded, lane):
        return None
    return _cute_at_lane_base(expanded, lane)


def _cute_lane_base_row(
    scope: _CuteVloopScope, coordinate: str, definitions: dict[str, ast.expr]
) -> tuple[str, bool] | None:
    """A non-lane coordinate of a packet, at its lane base where it must be,
    and whether it was moved there.

    A coordinate that does not read the per-element index once the body's
    pure definitions (``definitions``, ``_cute_scope_definitions(scope)``)
    are inlined is kept as written (an outer row, or a gathered index the
    relocation proof places above the V-loop).  One that does must hold one
    value across the aligned packet -- the row ``e // d`` of a de-linearized
    ``[e // d, e % d]`` subscript -- and is evaluated at the lane base.
    ``None`` when it varies per lane, keeping the site scalar.
    """
    lane = scope.lane
    if lane is None:
        return coordinate, False
    expanded = _cute_expanded(coordinate, definitions)
    if lane.index_var not in names_read(expanded):
        return coordinate, False
    if not _cute_lane_invariant(expanded, lane):
        return None
    return _cute_at_lane_base(expanded, lane), True


def _cute_tensor_access_names(node: ast.AST) -> set[str]:
    """Generated tensor names addressed (``t.iterator`` / ``t[...]``) in ``node``."""
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute):
            if child.attr in ("iterator", "__setitem__") and isinstance(
                child.value, ast.Name
            ):
                names.add(child.value.id)
        elif isinstance(child, ast.Subscript) and isinstance(child.value, ast.Name):
            names.add(child.value.id)
    return names


# Calls without memory effects that ``_is_proven_relocatable_call`` does not
# vouch for: loop ranges, and the layout arithmetic of an atomic's pointer.
_CUTE_EFFECT_FREE_CALLS = frozenset(
    {
        "range",
        "cutlass.range",
        "cutlass.range_constexpr",
        "cutlass.range_dynamic",
        "cute.crd2idx",
    }
)


def _cute_write_call_roots(call: ast.Call) -> set[str]:
    """Generated tensor names addressed by a recognized memory-write call.

    Pointer-method writes (``(ptr).store(v)``, ``t.__setitem__(...)``,
    ``(ptr).atomic_add(v)``) carry their pointer in the callee receiver;
    ``cute.arch.atomic_*`` and the helper stores/atomics take it as the first
    argument.  An empty result means the pointer does not name its tensor.
    """
    func = call.func
    if isinstance(func, ast.Attribute) and ast.unparse(func.value) != "cute.arch":
        pointer: ast.AST | None = func.value
    else:
        pointer = call.args[0] if call.args else None
    if pointer is None:
        return set()
    roots = _cute_tensor_access_names(pointer)
    if isinstance(pointer, ast.Name):
        roots.add(pointer.id)
    return roots


def _cute_statement_written_tensors(
    statement: ast.AST, sites: Sequence[CuteTileVecStoreSite]
) -> set[str] | None:
    """Generated tensor names ``statement`` may write; None for unknown effects.

    A collected vector store (``sites``) writes the tensor its flush
    addresses: its site statement, and the scalar store a grid keeps in its
    place until the wrap, are decided by identity first because a packed site
    is a plain name assignment that would otherwise pass as pure.  A proven
    pure assignment writes nothing.  Otherwise every call in the
    statement must be proven pure, effect-free (a loop range, layout
    arithmetic), or a recognized memory write whose pointer names its tensor,
    and every subscript assignment must name its target; a barrier, a helper
    of unknown purity, or an unfamiliar statement kind leaves the effects
    unknown.  The cross-thread reduction helpers synchronize the CTA like a
    barrier and are left unknown too.
    """
    from ._ast_pass_utils import _is_proven_relocatable_assignment
    from ._ast_pass_utils import _is_proven_relocatable_call
    from .lane_loops.owner_guards import _memory_write_calls

    for site in sites:
        if any(
            statement is candidate
            for candidate in (*site.site_statements(), *site.scalar_statements())
        ):
            return {site.tensor_name}
    if _is_proven_relocatable_assignment(statement, allow_load=True):
        return set()
    write_calls = {id(call) for call in _memory_write_calls(statement)}
    written: set[str] = set()
    for node in ast.walk(statement):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    continue
                roots = _cute_tensor_access_names(target)
                if not roots:
                    return None
                written |= roots
        elif isinstance(node, ast.stmt):
            if not isinstance(node, (ast.Expr, ast.If, ast.For, ast.Pass)):
                return None
        elif isinstance(node, ast.Call):
            if id(node) in write_calls:
                roots = _cute_write_call_roots(node)
                if not roots:
                    return None
                written |= roots
            elif not (
                _is_proven_relocatable_call(node, allow_load=True)
                or call_path_str(node.func) in _CUTE_EFFECT_FREE_CALLS
            ):
                return None
    return written


def _cute_tile_unroll_preceding_statements(
    body: list[ast.AST], placeholder: ast.AST | None
) -> list[ast.AST] | None:
    """Statements of a V-loop body that run before a tile-vector load site.

    A device-loop site is lowered while its body is being built, so every
    statement present precedes it.  A grid site is emitted once the root body
    is wrapped, so the statements before the one holding its scalar
    ``placeholder`` precede it; None when the placeholder is not in the body.
    """
    if placeholder is None:
        return list(body)
    for index, statement in enumerate(body):
        if any(node is placeholder for node in ast.walk(statement)):
            return body[:index]
    return None


def _cute_tile_unroll_hoist_allowed(
    state: CodegenState,
    context: LaneLoopContext,
    preceding: list[ast.AST],
    tensor_name: str,
) -> bool:
    """Whether a packet of ``tensor_name`` may be loaded above the V-loop.

    The hoisted packet reads before every statement of the body, so each
    preceding statement must be proven not to write ``tensor_name``: it is
    pure, or writes only tensors proven disjoint from it.  A statement of
    unknown effect (a barrier, a helper call), a write to the same tensor, or a
    write to a tensor that may alias it keeps the site on its scalar load.
    """
    sites = context.vec_stores
    disjoint: set[frozenset[str]] | None = None
    for statement in preceding:
        written = _cute_statement_written_tensors(statement, sites)
        if written is None:
            return False
        for name in written:
            if name == tensor_name:
                return False
            if disjoint is None:
                disjoint = state.device_function.proven_disjoint_tensor_pairs()
            if frozenset((name, tensor_name)) not in disjoint:
                return False
    return True


def component_group_refusal(
    site: CuteTileVecStoreSite,
    context: LaneLoopContext,
    scope: Sequence[ast.AST],
    tensor_names: set[str],
    disjoint: set[frozenset[str]],
    component_scope: tuple[Sequence[ast.AST], Sequence[ast.AST]] = ((), ()),
) -> str | None:
    """Why the component packet of ``site`` may not flush after the V-loop;
    None when it may.

    The flush writes every component of the V lane elements at once, after
    the V-loop, where the scalar stores ran one component at a time in their
    lanes.  That is the same program only when

    - the group is whole: its siblings store components 0 to K - 1 of the
      lane element once each, in that order, under one mask (a sibling that
      could not join in turn marked the group broken), and each is still a
      statement of the lane loop (``scope``): a store that names every
      component through component tiles runs inside each of their trace-time
      loops, so it appends once per component, in component order, and one
      that names a single component runs inside none (``component_scope``:
      the statements inside every component loop of the grid, the loops
      walking their components upwards, and those inside any);
    - nothing but register work runs between the first sibling and the last:
      a statement with effects there (a store, a barrier, a reduction's
      combine, a loop) could be what a later pass splits the lane body at,
      leaving the siblings' appends in different sweeps and the list out of
      memory order;
    - the lane loop touches the tensor, or one not proven disjoint from it,
      nowhere else: not in a statement before, between or after the
      siblings (the next lane's read of an earlier lane's element would see
      memory before the flush), not through another collected store, and not
      through a packet loaded above the V-loop.

    The last condition is proved on the statements, not read off the names
    alone: every other statement of the lane loop must have known memory
    effects (``_cute_statement_written_tensors``: no barrier, no helper of
    unknown purity) and every load in it must address a tensor argument
    by name, so an access the names do not show cannot hide in it.  A name
    in a pointer's offset shows nothing of where the pointer points: a load
    or a store behind the siblings whose address is not built on a tensor
    argument (``_cute_unnamed_access``) may reach the group's elements
    ahead of the flush, and refuses the group too.  It does not where such
    an access also stands ahead of the last sibling: a scalar store would
    run ahead of that one in the lane's next elements, and the group stays
    as it was.
    """
    from ._ast_pass_utils import _is_proven_relocatable_assignment
    from .packet_access import match_packet_access

    group = site.group
    assert group is not None
    if group.broken:
        return "a sibling store did not join in component order"
    if group.collected() != group.components:
        return (
            f"components {group.collected()} to {group.components - 1} are not stored"
        )
    members = {id(member.body_stmt) for member in group.members}
    positions = [
        index for index, statement in enumerate(scope) if id(statement) in members
    ]
    if len(positions) != len(members) or any(
        scope[position] is not member.body_stmt
        for position, member in zip(positions, group.members, strict=True)
    ):
        return "a sibling store is not a statement of the lane loop, in order"
    every_component, some_component = component_scope
    for member in group.members:
        if member.count > 1:
            if not any(member.body_stmt is statement for statement in every_component):
                return "a store of every component does not run once per component, in order"
        elif any(member.body_stmt is statement for statement in some_component):
            return "a sibling store repeats in a component loop"

    def aliases(name: str) -> bool:
        return (
            name == site.tensor_name
            or frozenset((name, site.tensor_name)) not in disjoint
        )

    unnamed_ahead = any(
        isinstance(node, ast.Call)
        and _cute_unnamed_access(node, tensor_names) is not None
        for statement in scope[: positions[-1]]
        if id(statement) not in members
        for node in ast.walk(statement)
    )
    for index, statement in enumerate(scope):
        if id(statement) in members:
            continue
        if positions[0] < index < positions[
            -1
        ] and not _is_proven_relocatable_assignment(statement, allow_load=True):
            return "a statement with effects runs between its sibling stores"
        written = _cute_statement_written_tensors(statement, context.vec_stores)
        if written is None:
            return "a statement of unknown memory effect runs in its lane loop"
        accessed = set(written)
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and node.id in tensor_names:
                accessed.add(node.id)
            elif not isinstance(node, ast.Call):
                continue
            elif (
                (access := match_packet_access(node)) is not None
                and access.is_load
                and not _cute_tensor_access_names(access.pointer) & tensor_names
            ):
                return "a load in its lane loop names no tensor"
            elif (
                index > positions[-1]
                and not unnamed_ahead
                and (unnamed := _cute_unnamed_access(node, tensor_names)) is not None
            ):
                return f"{unnamed} accessed behind its sibling stores"
        observers = sorted(name for name in accessed if aliases(name))
        if observers:
            return f"{', '.join(observers)} accessed in its lane loop"
    packets = sorted(
        name for name, _pointer, _tag, _width in context.vec_loads if aliases(name)
    )
    if packets:
        return f"a packet of {', '.join(packets)} is loaded above its lanes"
    return None


def _cute_address_tensor(
    address: ast.expr | None, tensor_names: set[str]
) -> str | None:
    """The tensor argument that ``address`` is built on: the ``T`` of
    ``T.iterator`` plus or minus offsets, which is the leftmost term of that
    chain (an atomic takes the chain's ``.llvm_ptr``), or of the receiver of
    ``T.__setitem__``.  A guarded packet's ``(address if inside else
    anchor)`` is built on the tensor both of its arms are built on.  None
    for any other base, whatever tensors its offsets name: a device pointer
    (``cute.make_ptr``), a pointer held in a name, no address at all."""
    if isinstance(address, ast.Attribute) and address.attr == "llvm_ptr":
        address = address.value
    base = address
    while isinstance(base, ast.BinOp) and isinstance(base.op, (ast.Add, ast.Sub)):
        base = base.left
    if isinstance(base, ast.IfExp):
        arms = {
            _cute_address_tensor(arm, tensor_names) for arm in (base.body, base.orelse)
        }
        return arms.pop() if len(arms) == 1 else None
    if isinstance(base, ast.Attribute) and base.attr == "iterator":
        base = base.value
    elif base is not address:
        return None
    if isinstance(base, ast.Name) and base.id in tensor_names:
        return base.id
    return None


def _cute_unnamed_access(call: ast.Call, tensor_names: set[str]) -> str | None:
    """What ``call`` is when it may reach memory that no name in it says:
    None for a call that accesses no memory, and for a load or a store
    whose address is built on a tensor argument (``_cute_address_tensor``),
    which reaches that tensor's storage.

    The accesses are the load and store forms of ``packet_access``
    (``match_packet_access``; ``is_store_call``, which holds the atomics,
    the helper stores and the writes without an address operand), any other
    call of a ``load``, and ``cute.make_ptr``, which makes a pointer of an
    integer: a stack tensor's element.
    """
    from .packet_access import is_store_call
    from .packet_access import match_packet_access
    from .packet_access import store_pointer

    if call_path_str(call.func) == "cute.make_ptr":
        return "a device pointer"
    access = match_packet_access(call)
    if access is not None:
        address: ast.expr | None = access.pointer
    elif is_store_call(call):
        address = store_pointer(call)
    elif isinstance(call.func, ast.Attribute) and call.func.attr == "load":
        address = None
    else:
        return None
    if _cute_address_tensor(address, tensor_names) is not None:
        return None
    if address is not None and any(
        isinstance(node, ast.Call) and call_path_str(node.func) == "cute.make_ptr"
        for node in ast.walk(address)
    ):
        return "a device pointer"
    return "an address that is no tensor argument's"


def _cute_accesses_ahead_of_site(
    site: CuteTileVecStoreSite,
    ahead: Sequence[ast.AST],
    sites: Sequence[CuteTileVecStoreSite],
    tensor_names: set[str],
    disjoint: set[frozenset[str]],
) -> list[str]:
    """What the statements ``ahead`` of ``site`` in its lane body access
    that may be elements it stores, other than the element its own lane
    stores; nothing when they leave the stored elements alone.

    - The stored tensor, or one not proven disjoint from it, wherever a
      statement names it, except as the whole address of a per-element load
      or store that is the address of the site's scalar store as its
      subscripts spell it.  That is the lane's own element; the same
      element spelled otherwise (through a tensor passed under a second
      name) counts as another.
    - The tensor of another collected store (``sites``) of such a tensor at
      another address.
    - Any load or store whose address is not built on a tensor argument
      (``_cute_unnamed_access``: a stack tensor's element behind a device
      pointer, a pointer held in a name, whatever its offsets name):
      nothing says which elements those reach.
    """
    from .packet_access import match_packet_access

    def address(stored: CuteTileVecStoreSite) -> str | None:
        pointer = _cute_store_address(stored)
        return None if pointer is None else ast.unparse(pointer)

    def shares(name: str) -> bool:
        return (
            name == site.tensor_name
            or frozenset((name, site.tensor_name)) not in disjoint
        )

    own = address(site)
    found: set[str] = set()
    for statement in ahead:
        other = next(
            (
                candidate
                for candidate in sites
                if any(statement is member for member in candidate.site_statements())
            ),
            None,
        )
        if other is not None:
            if shares(other.tensor_name) and (own is None or address(other) != own):
                found.add(other.tensor_name)
            continue
        pending = [statement]
        while pending:
            node = pending.pop()
            if isinstance(node, ast.Call):
                unnamed = _cute_unnamed_access(node, tensor_names)
                if unnamed is not None:
                    found.add(unnamed)
                elif (
                    own is not None
                    and (access := match_packet_access(node)) is not None
                    and access.kind in ("load", "store")
                    and ast.unparse(access.pointer) == own
                ):
                    # The lane's own element: only a stored value is left
                    # to look at.
                    pending.extend(node.args)
                    continue
            if (
                isinstance(node, ast.Name)
                and node.id in tensor_names
                and shares(node.id)
            ):
                found.add(node.id)
            pending.extend(ast.iter_child_nodes(node))
    return sorted(found)


def demote_reordered_tile_vec_stores(
    context: LaneLoopContext,
    device_function: DeviceFunction,
    body: list[ast.AST] | list[ast.stmt],
    *,
    inside: Sequence[ast.AST] | None = None,
    component_scope: tuple[Sequence[ast.AST], Sequence[ast.AST]] = ((), ()),
    elementwise: bool = False,
) -> list[CuteTileVecStoreSite]:
    """Restore scalar stores whose deferred flush would run past a later access.

    A tile-vector store of ``context``'s block runs after the V-loop instead of
    in its lane, so a later statement of its lane loop (nested statements included)
    that names the stored tensor, or a tensor not proven disjoint from it,
    would observe memory before the store.  So would one that loads or
    stores through an address that is not built on a tensor argument
    (``_cute_unnamed_access``: a stack tensor's element behind a device
    pointer), which may be any tensor's; where nothing else observes the
    store, it is restored for such an access only while the statements
    ahead of it leave the stored elements alone
    (``_cute_accesses_ahead_of_site``), since it then runs ahead of them in
    the lane's next elements.  ``inside`` lists the statements of
    ``body`` that run inside the loop, in order, when the caller has placed
    the others around it (``distribute_lane_loops`` orders those against the
    flush); by default every statement of ``body`` does.  Only the other
    collected stores, which flush in source order, are exempt, and with them
    the tail statements of a rolled reduction's sites
    (``CuteTileVecStoreSite.tail_stmt``): one stores, in its lane, the chunk
    that the site's flush leaves out, so it never runs ahead of that flush,
    and a demoted site's scalar store takes its place.  A component
    packet, whose flush also gathers the sibling stores of each lane, has its
    own conditions (``component_group_refusal``) and returns all its siblings
    to scalar stores together.  ``component_scope`` holds the statements
    inside every trace-time component loop of the grid (none when a loop
    runs its components downwards) and those inside any
    (``DeviceGridState.component_lane_vars``): a store collected once per
    lane that ended up in such a loop would append once per component, and
    returns to its scalar form.  Later sites are decided first, so a demoted
    one counts as an access for the sites before it.  Returns the demoted
    sites.

    ``elementwise`` says that ``body`` is a rolled reduction's lane body:
    its statements run element by element, and nothing orders a restored
    store against the other elements' statements afterwards (a tile lane's
    nest is checked and redistributed once its body is complete).  There a
    restored store also runs, in the next elements, ahead of the statements
    that precede it in the body, where its flush ran behind them for the V
    lanes it gathers.  That is the same program only while those statements
    leave the stored elements alone.  So when one of them accesses the
    stored tensor, or one not proven disjoint from it, at another address
    than the lane's store, or anything through an address that is not
    built on a tensor argument (``_cute_accesses_ahead_of_site``; two views
    shifted against each other read and write each other's elements this
    way), no such site of the body is restored and the roll renders as it did:
    which order such views need is not decided here.  Only the sites of a
    row that an index picks or a mask guards are (``picked``), whose stores
    the roll made one by one before they had packets; they do not count as
    a reason to restore none either.  And those that a load gave up its packet
    to see (``spares_a_packet``): where that is another program, the roll is
    refused afterwards (``check_reloaded_stores``).
    """
    from ..device_function import TensorArg

    sites = context.vec_stores
    if not sites:
        return []
    lane_body = context.lane_body
    assert lane_body is not None
    scope = body if inside is None else inside
    tensor_names = {
        arg.name for arg in device_function.arguments if isinstance(arg, TensorArg)
    }
    decided = list(sites)

    @functools.cache
    def disjoint() -> set[frozenset[str]]:
        # It tests every pair of the arguments, and a launch of 128 fills comes
        # here for each of its loops, whose stores have nothing to compare.
        return device_function.proven_disjoint_tensor_pairs()

    if elementwise:
        for site in sites:
            if site.picked:
                continue
            index = next(
                (i for i, statement in enumerate(scope) if statement is site.body_stmt),
                None,
            )
            if index is None:
                continue
            shared = _cute_accesses_ahead_of_site(
                site, scope[:index], sites, tensor_names, disjoint()
            )
            if shared:
                log.debug(
                    "deferred stores keep their packets: %s accessed ahead of "
                    "the store of %s",
                    ", ".join(shared),
                    site.tensor_name,
                )
                # But for the rows that an index picks or a mask guards: the roll
                # stored those element by element before they had packets.  And but for
                # those that a load gave up its packet to see (``check_reloaded_stores``).
                decided = [
                    each for each in sites if each.picked or each.spares_a_packet
                ]
                break
    demoted: list[CuteTileVecStoreSite] = []
    for site in reversed(decided):
        if site.group is not None:
            if not any(
                statement is member
                for statement in body
                for member in site.site_statements()
            ):
                continue
            reason = component_group_refusal(
                site, context, scope, tensor_names, disjoint(), component_scope
            )
            if reason is None:
                continue
        elif any(site.body_stmt is statement for statement in component_scope[1]):
            reason = "its store runs in a component loop"
        else:
            index = next(
                (i for i, statement in enumerate(scope) if statement is site.body_stmt),
                None,
            )
            if index is None:
                continue
            exempt = {
                id(statement)
                for other in sites
                if other is not site
                for statement in other.site_statements()
            }
            exempt.update(
                id(other.tail_stmt) for other in sites if other.tail_stmt is not None
            )
            accessed: set[str] = set()
            unnamed: set[str] = set()
            for statement in scope[index + 1 :]:
                if id(statement) in exempt:
                    continue
                for node in ast.walk(statement):
                    if isinstance(node, ast.Name) and node.id in tensor_names:
                        accessed.add(node.id)
                    elif (
                        isinstance(node, ast.Call)
                        and (what := _cute_unnamed_access(node, tensor_names))
                        is not None
                    ):
                        unnamed.add(what)
            observers = sorted(
                name
                for name in accessed
                if name == site.tensor_name
                or frozenset((name, site.tensor_name)) not in disjoint()
            )
            if not observers:
                if not unnamed:
                    continue
                # Nothing but an address that names no tensor observes the
                # store.  Restored, it would run ahead of the statements
                # that precede it, in the lane's next elements, so they
                # have to leave the stored elements alone (a roll's were
                # checked above, for all its sites).
                if not (elementwise or site.picked) and (
                    shared := _cute_accesses_ahead_of_site(
                        site, scope[:index], sites, tensor_names, disjoint()
                    )
                ):
                    log.debug(
                        "deferred store of %s keeps its packet: %s accessed "
                        "ahead of it",
                        site.tensor_name,
                        ", ".join(shared),
                    )
                    continue
            observers.extend(sorted(unnamed))
            reason = f"{', '.join(observers)} accessed later"
        log.debug(
            "deferred store of %s restored to its scalar form: %s",
            site.tensor_name,
            reason,
        )
        for statement, scalar in zip(
            site.site_statements(), site.scalar_statements(), strict=True
        ):
            position = next(
                (i for i, candidate in enumerate(body) if candidate is statement),
                None,
            )
            # The store lowering adds a group's members to one body, and
            # nothing nests them: all of them are here, or none.
            assert position is not None, "a collected store left its lane body"
            body[position] = scalar
        if site.tail_stmt is not None:
            body.remove(site.tail_stmt)
        if site.init_stmt is not None:
            lane_body.remove(site.init_stmt)
        lane_body.remove(site.flush_stmt)
        sites.remove(site)
        demoted.append(site)
    return demoted


def _cute_tile_unroll_uniform_definitions(
    scope: _CuteVloopScope,
    index_exprs: list[str],
    lane_axis_pos: int,
    uniform_mask: str | None,
    preceding: Sequence[ast.AST] | None = None,
    *,
    across_stores: bool = False,
    mask_along_lanes: bool = True,
) -> _CuteTileUnrollHoist | None:
    """What must happen above the V-loop for a tile-vector hoist.

    The hoisted packet's base pointer uses every coordinate other than the
    lane axis and its pointer guard uses ``uniform_mask``; both must be
    computable before the constexpr V-loop.  Names defined outside the body
    already are.  A name the body defines qualifies when its statement is
    proven pure (loads included), does not have to cross a statement with
    effects (a store, a barrier), unless it computes in registers alone and
    the caller says ``across_stores`` (its packet's address is one that the
    trace knows: ``_cute_address_is_traced``), reads no tensor the body
    writes, and reads only names that qualify in turn.  A
    loop or a branch may assign a variable again.  All its assignments move
    that stand ahead of the place where it is read (for the packet, behind the
    statements ``preceding``, by default all),
    and so does each statement between them that reads it.  Here ``a`` is a
    packet that stays between the two rows, so ``b`` is none::

        v_1 = indices_0 + 0
        a = (x.iterator + v_1 * 128 + indices_1).load()  # row ``i``
        for tile_offset_2 in range(0, 3):
            v_1_copy_0 = v_1
            v_3 = 3 - v_1_copy_0  # ``v_1`` itself in the end
        b = (x.iterator + v_1 * 128 + indices_1).load()  # row ``3 - i``

    The assignments behind the packet's statement stay in the lanes too
    (``CuteLaneRelocation.restore``).

    Mask terms, the lane coordinate and the other coordinates (rows) that read
    the per-element index are instead re-expressed at the lane base when
    they are provably uniform across the aligned packet
    (``_cute_lane_uniform_mask``, ``_cute_lane_base_coordinate``,
    ``_cute_lane_base_row``).  Without ``mask_along_lanes`` a mask that reads
    that index is none.  Without the lane facts (``scope.lane``) the
    packet goes at the block's own lane base, which only the block's own
    index takes as its lane coordinate.  Returns the statements to relocate
    in source order (possibly none) with the rewritten guard, lane
    coordinate and coordinates (``index_exprs``, and ``rows_at_lane_base``
    when a row moved), or ``None`` when a coordinate or mask term varies per
    V lane or depends on something that cannot move -- the site then keeps
    its scalar load.
    """
    from ._ast_pass_utils import _is_proven_relocatable_assignment
    from .lane_loops.owner_guards import _memory_write_calls

    # One scan of the body for the lane coordinate, every row and the mask.
    inline = _cute_scope_definitions(scope, preceding)
    lane_base_expr: str | None = None
    if scope.lane is None:
        # Without the lane facts the packet goes at the block's own lane base,
        # which only the block's own index takes.
        if index_exprs[lane_axis_pos] != scope.index_var:
            return None
    elif index_exprs[lane_axis_pos] != scope.lane.index_var or scope.lane.first:
        lane_base_expr = _cute_lane_base_coordinate(
            scope, index_exprs[lane_axis_pos], inline
        )
        if lane_base_expr is None:
            return None
    packet_exprs = list(index_exprs)
    rows_at_lane_base = False
    for axis, expression in enumerate(index_exprs):
        if axis != lane_axis_pos:
            row = _cute_lane_base_row(scope, expression, inline)
            if row is None:
                return None
            packet_exprs[axis], moved_row = row
            rows_at_lane_base = rows_at_lane_base or moved_row
    if uniform_mask is not None:
        # (A packet that only ``across_stores`` admits trusts no comparison along
        # the lanes: its elements were loaded each under its own mask before.)
        across_stores = across_stores and (
            _cute_lane_uniform_mask(scope, uniform_mask, inline, along_lanes=False)
            is not None
        )
        uniform_mask = _cute_lane_uniform_mask(
            scope, uniform_mask, inline, along_lanes=mask_along_lanes
        )
        if uniform_mask is None:
            return None
    body = scope.body
    roots: set[str] = set()
    for axis, expression in enumerate(packet_exprs):
        if axis != lane_axis_pos:
            roots |= set(ReadWrites.from_ast(ast.parse(expression, mode="eval")).reads)
    for expression in (uniform_mask, lane_base_expr):
        if expression is not None:
            roots |= set(ReadWrites.from_ast(ast.parse(expression, mode="eval")).reads)
    ahead = body if preceding is None else body[: len(preceding)]
    reads: dict[str, list[int]] = {}
    writes: dict[str, list[int]] = {}
    first_effect = len(ahead)
    for index, statement in enumerate(ahead):
        for name in ReadWrites.from_ast(statement).reads:
            reads.setdefault(scope.aliases(name)[0], []).append(index)
        for variable in cute_written_variables(statement, scope.aliases):
            writes.setdefault(variable, []).append(index)
        if (
            first_effect == len(ahead)
            and _cute_statement_written_tensors(statement, ()) != set()
        ):
            first_effect = index
    placeholders = {id(scalar) for _vloop, scalar, _emit in scope.deferred}
    selected: set[int] = set()
    # The names to compute above the V-loop, each with the place where it is
    # read: only the assignments ahead of that one count.
    pending = [(name, len(ahead)) for name in roots]
    position: dict[str, int] = {}
    while pending:
        name, before = pending.pop()
        names = scope.aliases(name)
        if not scope.unavailable.isdisjoint(names):
            return None
        if before <= position.get(names[0], -1):
            continue
        position[names[0]] = before
        # A variable that the body does not assign is defined above the V-loop
        # (kernel argument, outer tile coordinate, enclosing lane).
        assignments = [i for i in writes.get(names[0], ()) if i < before]
        last = max(assignments, default=-1)
        readers = (i for i in reads.get(names[0], ()) if i < last)
        for index in {*assignments, *readers} - selected:
            statement = body[index]
            if (
                index >= first_effect
                # (A row number behind the store of another row: arithmetic on
                # registers reads nothing that the store writes.)
                and not (
                    across_stores
                    and _is_proven_relocatable_assignment(statement, allow_load=False)
                )
            ) or any(id(node) in placeholders for node in ast.walk(statement)):
                return None
            selected.add(index)
            read_writes = ReadWrites.from_ast(statement)
            pending.extend((read, index) for read in read_writes.reads)
            pending.extend((written, index + 1) for written in read_writes.writes)
    # No statement may assign a variable above the V-loop that an earlier packet
    # took there: what reads it for that packet would get the later value.
    above = [
        *(statement for statement in scope.lane_body if statement is not scope.vloop),
        *(
            statement
            for relocation in scope.relocations or ()
            if relocation.vloop is scope.vloop
            for statement in relocation.statements
        ),
    ]
    taken = set().union(*(cute_written_variables(s, scope.aliases) for s in above))
    relocated = {id(statement) for statement in above}
    new = [index for index in sorted(selected) if id(body[index]) not in relocated]
    if any(
        not taken.isdisjoint(cute_written_variables(body[index], scope.aliases))
        for index in new
    ):
        return None
    moved = [body[index] for index in new]
    if not moved:
        return _CuteTileUnrollHoist(
            moved, uniform_mask, lane_base_expr, packet_exprs, rows_at_lane_base
        )
    # A relocated load runs once before every V lane instead of after the
    # lanes preceding it; refuse when the body writes a tensor it reads.
    loaded = set().union(*(_cute_tensor_access_names(stmt) for stmt in moved))
    for statement in body:
        for call in _memory_write_calls(statement):
            if loaded & _cute_tensor_access_names(call):
                return None
    return _CuteTileUnrollHoist(
        moved, uniform_mask, lane_base_expr, packet_exprs, rows_at_lane_base
    )


def _cute_relocate_above_vloop(scope: _CuteVloopScope, moved: list[ast.AST]) -> None:
    """Move ``moved`` from the V-loop body to just before the V-loop.

    The statements of a device loop move now, before its body is complete.  A
    grid body is placed around its lane loops later by
    ``DeviceGridState.wrap_body``, which either emits the definitions before
    the loop or applies the recorded relocation (see ``CuteLaneRelocation``).
    """
    if not moved:
        return
    relocation = CuteLaneRelocation(scope.lane_body, scope.vloop, list(moved))
    if scope.relocations is not None:
        scope.relocations.append(relocation)
    else:
        relocation.apply(scope.body)


def _cute_tile_packet_is_aligned(
    env: CompileEnvironment,
    tensor: torch.Tensor,
    lane_axis: int,
    vec_width: int,
    *,
    flat: bool,
    for_store: bool = False,
) -> bool:
    """Prove a tile packet's addresses from the bound pointer/stride residues.

    The hoist reads ``vec_width`` contiguous elements at a lane base that is
    a multiple of V (``_cute_tile_start_is_multiple``), so the packet is
    naturally aligned exactly when the tensor base is aligned to the packet
    and every other stride is a multiple of V elements
    (``cute_reduction_vector_layout_aligned``); a flat packet
    addresses a contiguous tensor (``_cute_flat_multi_cover_ok``) and needs
    only the base.  A 132-wide bf16 row or a view four elements into its
    storage faults the 16-byte access, so an unprovable site stays on scalar
    loads.  The lane axis must be the unit-stride dim, and byte packets ride
    a packed integer carrier of at most eight bytes or the four words of a
    16-byte packet (``_CUTE_TILE_BYTE_PACKET_WIDTHS``).

    The word packet is not formed for a binding whose code an unversioned
    AOT bundle may hold, nor for a stage of one
    (``unversioned_aot_holds_the_code``): the bundle launches a binding's
    code for inputs at any base residue, and its configs of that width
    loaded a byte at a time, at any address, before the word packet.  When
    ``for_store`` is set, input-backed FP8 store packets are declined there
    for the same reason.
    """
    vector_bytes = vec_width * tensor.dtype.itemsize
    capability = env.config_spec.target_device_capability
    max_bytes = 32 if capability is not None and capability >= (10, 0) else 16
    if vec_width < 2 or max_bytes % vector_bytes:
        return False
    if tensor.dtype.itemsize == 1 and vec_width not in _CUTE_TILE_BYTE_PACKET_WIDTHS:
        return False
    word_packet = cute_is_byte_word_packet(tensor.dtype, vec_width)
    if word_packet and unversioned_aot_holds_the_code(env):
        return False
    if for_store and _unversioned_aot_declines_fp8_store_packet(env, tensor):
        return False
    if flat:
        return cute_tensor_base_is_aligned(env, tensor, vector_bytes)
    lane_stride = tensor.stride(lane_axis)
    if not isinstance(lane_stride, int) or lane_stride != 1:
        return False
    return cute_reduction_vector_layout_aligned(env, tensor, lane_axis, vec_width)


def _cute_tile_start_is_multiple(
    state: CodegenState, block_id: int, vec_width: int
) -> bool:
    """Whether the current tile of ``block_id`` starts at a known multiple of
    ``vec_width``.  A tile packet's lane base is that start plus multiples of
    V, so the packets of ``hl.tile(1, n)`` all sit one element off their
    alignment; a start read from a tensor is not known.
    """
    # The grid's blocks are active device loops too, with the grid state.
    loops = state.codegen.active_device_loops.get(block_id)
    return bool(loops) and _cute_tile_begins_at_multiple(loops[-1], block_id, vec_width)


def _cute_tile_axis_block_id(idx: torch.SymInt) -> int | None:
    """Block id when ``idx`` is a tile's own index (its block-size symbol).

    ``CompileEnvironment.get_block_id`` also resolves tile edges (``tile.begin``
    / ``tile.end`` / ``tile.id``) and ``hl.grid`` indices to their block, but
    those are uniform scalar coordinates, not a lane axis: ``w[tile.begin]``
    must load one element, never a per-lane vector.
    """
    from ..host_function import HostFunction
    from ..variable_origin import BlockSizeOrigin

    expr = idx._sympy_()
    if not isinstance(expr, sympy.Symbol):
        return None
    origin_info = HostFunction.current().expr_to_origin.get(expr)
    if origin_info is None or not isinstance(origin_info.origin, BlockSizeOrigin):
        return None
    return origin_info.origin.block_id


def _cute_raw_subscript_index(state: CodegenState, position: int) -> object:
    """Subscript entry ``position`` of the access being lowered, as traced."""
    raw_subscript = (
        state.fx_node.args[1]
        if state.fx_node is not None and len(state.fx_node.args) > 1
        else None
    )
    if isinstance(raw_subscript, (list, tuple)) and position < len(raw_subscript):
        return raw_subscript[position]
    return None


def _cute_tile_index_block_id(
    env: CompileEnvironment, tile_index_node: torch.fx.Node
) -> int | None:
    """Block of a ``tile_index`` node, read from its block-size symbol."""
    tile_symbol = tile_index_node.args[0]
    if isinstance(tile_symbol, torch.fx.Node):
        tile_symbol = tile_symbol.meta.get("val")
    if not isinstance(tile_symbol, (int, torch.SymInt)):
        return None
    return env.get_block_id(tile_symbol)


class CuteVectorAccess(NamedTuple):
    """A memory access ``_cute_vector_load_ctx`` admitted as a vector packet.

    ``mode`` is ``"unroll"`` (per-element scalar bitcast inside a constexpr
    V-loop) on a reduction lane loop or ``"tile_unroll"`` on a tile lane loop.
    ``flat_rows`` is set when a flattened multi-dim tile's packet must be
    addressed at the tensor element its lane base decodes to rather than by
    the flat lane base (``_cute_flat_row_packet``): the emitters take the
    addressing from here, so it cannot diverge from what was admitted.
    ``lane_axis_pos`` records the stride-1 lane position in ``index_exprs``
    for ``"unroll"`` mode so rolled-reduction loads and stores replace the
    actual lane coordinate even when it is not the trailing subscript.
    """

    vec_width: int
    block_id: int
    mode: str
    flat_rows: FlatRowPacket | None = None
    # True when a 1-D tile load or store uses a flat-row shifted index
    # (``match_cute_flat_row_tile_index``) whose shift terms are V-multiples.
    flat_row_shifted: bool = False
    lane_axis_pos: int | None = None
    # Per-packet inner-dim base ``lane_base % inner_extent`` hoisted above the
    # V-loop of a flattened multi-dim tile when the tensor does not cover the
    # full flattened iteration space (e.g. a cat input) but stays aligned
    # inside one inner row.
    flat_inner_base: str | None = None


def _masked_vector_row(
    state: CodegenState, strategy: object, tensor: torch.Tensor
) -> bool:
    """Whether ``strategy`` is a persistent row of packets that pads nothing
    and loads a part of a cat under its channel range
    (``CuteLaneState.vector_row_lanes``) or, for a load of ``tensor``, through an
    index (``CuteLaneState.indexed_row_lanes``): one V-wide chunk per thread, or
    several ``threads * V`` elements apart, each from a multiple of V with
    every lane live, as an unrolled masked row's live chunks are
    (``_plan_unrolled_masked_row``).  So a flat index that steps by one over
    a chunk's lanes (``chunk_lanes.lane_form``) reads one packet there."""
    from ..reduction_strategy import PersistentReductionStrategy

    if not isinstance(strategy, PersistentReductionStrategy):
        return False
    lanes = state.device_function.cute_state.lanes
    lane_var = strategy._synthetic_cute_lane_var
    return lane_var in lanes.vector_row_lanes or (
        lane_var in lanes.indexed_row_lanes and _cute_only_loaded(state.codegen, tensor)
    )


def _picks_its_row(state: CodegenState, strategy: object, tensor: torch.Tensor) -> bool:
    """Whether ``strategy`` is a persistent row of packets that loads of ``tensor`` take
    at the place an index names, ``x[idx[tile], :]``
    (``CuteLaneState.picked_row_lanes``)."""
    from ..reduction_strategy import PersistentReductionStrategy

    if (
        isinstance(strategy, PersistentReductionStrategy)
        and strategy._synthetic_cute_lane_var
        in state.device_function.cute_state.lanes.picked_row_lanes
        and picks_rows_in_packets(state.codegen, tensor)
    ):
        note_proven_packet()
        return True
    return False


def _rolled_vector_row(
    state: CodegenState, strategy: object, tensor: torch.Tensor
) -> bool:
    """Whether ``strategy`` is a rolled reduction whose lanes are V-wide
    chunks, each from a multiple of V, that load ``tensor`` through an index as
    packets (``cute_indexed_packets``; ``_cute_rolled_lane_index_facts``)."""
    from ..reduction_strategy import LoopedReductionStrategy

    return (
        isinstance(strategy, LoopedReductionStrategy)
        and _indexed_packets(state, strategy.block_index, tensor)
        and strategy._cute_reduction_vec_width > 1
        and strategy.lane_context.base_index_var is not None
    )


def _packet_row(state: CodegenState, strategy: object, tensor: torch.Tensor) -> bool:
    """Whether ``strategy`` is a row whose lanes are V-wide chunks, each from
    a multiple of V, that a flat index of ``tensor`` may take as packets."""
    return (
        _unrolled_masked_row(strategy)
        or _masked_vector_row(state, strategy, tensor)
        or _rolled_vector_row(state, strategy, tensor)
    )


def _cute_unrolled_row_index_block(
    state: CodegenState, tensor: torch.Tensor, index: torch.Tensor
) -> int | None:
    """The block of the row whose chunks are packets of ``tensor``
    (``_packet_row``) that one dim of the tensor ``index`` spans, when no other
    dim spans a reduction block; None otherwise."""
    env = CompileEnvironment.current()
    found: int | None = None
    for size in index.shape:
        if env.known_equal(size, 1):
            continue
        block_id = env.resolve_block_id(size)
        if block_id is None:
            continue
        strategy = _cute_lane_strategy(state, block_id)
        if _packet_row(state, strategy, tensor):
            if found is not None:
                return None
            found = block_id
        elif env.block_sizes[block_id].reduction:
            return None
    return found


def _cute_address_is_traced(env: CompileEnvironment, tensor: torch.Tensor) -> bool:
    """Whether every launch has ``tensor`` at the residue that the trace has it at.
    An unversioned AOT bundle launches a binding's code for inputs at any address,
    the code of a stage of that binding with it (``unversioned_aot_holds_the_code``)."""
    from .promote_output_axis import traced_base_test

    return not unversioned_aot_holds_the_code(env) and traced_base_test(env)(tensor)


def _known_shift_multiple(
    env: CompileEnvironment, shift: sympy.Expr, width: int
) -> bool:
    """Whether a shift of the lane coordinate is a multiple of ``width``: a sum of
    integers with a multiple of the width before each of its symbols
    (``512 - 8 * tile.begin``)."""
    expression = sympy.expand(env.specialize_expr(shift))
    return all(
        factor.is_Integer and int(factor) % width == 0 and rest.is_integer is True  # pyrefly: ignore[missing-attribute]
        for factor, rest in (
            cast("sympy.Expr", term).as_coeff_Mul()
            for term in sympy.Add.make_args(expression)
        )
    )


def _cute_only_loaded(codegen: GenerateAST, tensor: torch.Tensor) -> bool:
    """Whether the kernel only loads ``tensor``: no store or atomic of it may write the
    tensor's storage.  A packet reads its elements at once and maybe a trip ahead, so
    that a store between two of them, or behind the last one, would come too late::

        for n in hl.tile(cols):
            y[m, n] = x[m, 64 * (n.index // 32) + n.index % 32]
            x[m, n] = f(y[m, n])  # maybe what a later packet reads

    What ``chunk_lanes`` proves beyond plain arithmetic, the predicates of a rolled
    row's packets and the early loads of packets with one are therefore for such
    tensors.  Every other one keeps the accesses it had, and so does every tensor
    of a kernel that is refused with such packets (``CuteRegeneration.run``)."""
    from .register_loads import storages_never_written

    env = CompileEnvironment.current()
    if cute_env_state(env).proven_packets_disabled:
        return False
    known = cute_codegen_state(codegen)
    if known.storages_never_written is None:
        known.storages_never_written = storages_never_written(
            env, codegen.codegen_graphs
        )
    return tensor.untyped_storage() in known.storages_never_written


def note_proven_packet() -> None:
    """Note that an access gets something which no access of a tensor that the kernel
    writes gets (``_cute_only_loaded``).  Should the kernel be refused, it is
    generated once more without (``CuteRegeneration.run``)."""
    cute_env_state(CompileEnvironment.current()).proven_packets_noted += 1


def _noted_only_loaded(codegen: GenerateAST, tensor: torch.Tensor) -> bool:
    """``_cute_only_loaded``, noted where it holds (``note_proven_packet``)."""
    if only_loaded := _cute_only_loaded(codegen, tensor):
        note_proven_packet()
    return only_loaded


def _cute_takes_proven_packets(codegen: GenerateAST, tensor: torch.Tensor) -> bool:
    """Whether loads of ``tensor`` take every packet that ``chunk_lanes`` proves: the
    kernel only loads it, and every launch has it where the trace has it."""
    return _cute_only_loaded(codegen, tensor) and _cute_address_is_traced(
        CompileEnvironment.current(), tensor
    )


def picks_rows_in_packets(codegen: GenerateAST, tensor: torch.Tensor) -> bool:
    """Whether the rows of ``tensor`` that an index picks load in packets
    (``CuteLaneState.picked_row_lanes``): the kernel only loads it, and every launch has
    each row where the trace has it.  In ``table = x.new_ones((12, 128 + (n > 64)))`` the
    first row is there (``_cute_takes_proven_packets``), and the others follow at a
    distance that the key of the binding does not hold."""
    from .promote_output_axis import traced_tensor_test

    return _cute_takes_proven_packets(codegen, tensor) and traced_tensor_test()(tensor)


def _cute_vector_load_ctx(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    index_exprs: list[str],
    extra_mask: ast.AST | None,
    *,
    allow_gathered_index: bool = False,
    for_store: bool = False,
    allow_flat_rows: bool = False,
) -> CuteVectorAccess | None:
    """Return the ``CuteVectorAccess`` when a vec load may be emitted.

    Returns None when any predicate for a 128-bit gmem load fails, in which
    case the caller falls back to ``_cute_scalar_load_expr``.

    ``allow_gathered_index`` (loads, and the stores of
    ``_cute_picked_row_store_ctx``) admits a ``"tile_unroll"``
    site whose coordinate on a non-lane dim is a gathered tensor value
    (``weight[idx[tile_b], tile_e]``) or is defined inside the V-loop body,
    provided ``_cute_tile_unroll_uniform_definitions`` can relocate those
    definitions above the V-loop, and a site whose lane coordinate is the
    tile index shifted by a multiple of V (``y[tile0, tile1.index - n1]``;
    the index may be a whole re-read, ``tile1.index[None, :]``, beside
    index tensors on the other dims) or the remainder ``e % d`` of a
    de-linearized ``x[e // d, e % d]`` whose
    dividend adds one tile's index (``match_cute_lane_remainder``); the
    proof on the lowered expression then needs ``d`` and the shift to be
    multiples of V and evaluates the row ``e // d`` at the lane base.

    An ``extra_mask`` does not disqualify a site here: the load lowering
    keeps the packet only when every mask term other than the lane mask is
    uniform across the V lanes (``_cute_vector_load_mask_is_lane_only`` /
    ``_cute_lane_uniform_mask``), and falls back to scalar loads otherwise.

    ``for_store`` (store sites only) also admits ``_CUTE_PACKET_STORE_DTYPES``
    on ``BlockSizeTileStrategy`` (bool/int8/uint8 via ``_cute_store_u8_vec``,
    int16/uint16 via ``_cute_store_u16_vec``, int32/uint32 via
    ``_cute_store_u32_vec``, int64/uint64/float64 via ``_cute_store_u64_vec``,
    and FP8 via ``_cute_store_fp8*_vec`` in ``LanePacketEmitter.flush_store``),
    while keeping looped reductions on fp16/bf16/fp32/FP8 and persistent
    rows on fp16/bf16/fp32/FP8/bool or, for pointwise kernels, fresh int64 outputs
    (``persistent_branch_vec``), and
    gates the unmasked destination-multiple check for 1-D flat-row shifted
    tile stores.

    ``allow_flat_rows`` (callers that pass the returned ``flat_rows`` /
    ``flat_inner_base`` to the packet emitters) also admits a flattened
    multi-dim tile's access of a tensor that is not contiguous in iteration
    order when ``_cute_flat_row_packet`` proves each packet inside one row, a
    masked/gathered multi-dim load whose stride-1 trailing dim is the
    flattened tile's fastest block with ``inner_extent % V == 0``, or a 1-D
    ``flat_row_shifted`` load (``match_cute_flat_row_tile_index``) under the
    same fastest-block ``inner_extent % V == 0`` and V-aligned shift-factor
    conditions.
    """
    from ..reduction_strategy import LoopedReductionStrategy
    from ..reduction_strategy import PersistentReductionStrategy

    env = CompileEnvironment.current()
    if env.backend.name != "cute":
        return None
    if "None" in index_exprs:
        return None
    packet_store = for_store and tensor.dtype in _CUTE_PACKET_STORE_DTYPES
    if (
        tensor.dtype not in _CUTE_VECTOR_DTYPES
        and not _cute_is_unroll_dtype(tensor.dtype)
        and not packet_store
    ):
        return None
    if state.fx_node is None:
        return None
    # A packet whose mask fails reads the tensor from its anchor instead (its
    # first element under a row mask: ``PacketGuard``), and a tensor without
    # elements has no anchor.  A valid program still loads from it, with
    # every element behind an ``extra_mask``: those loads stay scalar, each
    # behind its predicate.  So do the masked loads of a tensor that the
    # binding does not show to hold a packet (below).
    if cute_tensor_is_empty(env, tensor):
        return None
    # An ``extra_mask`` is the one mask a valid program can fail for every
    # element of a tensor: a tile's own mask and the bound of a gathered
    # coordinate leave the elements the program reads.
    user_masked = extra_mask is not None and not (
        isinstance(extra_mask, ast.Constant) and extra_mask.value is True
    )
    # The lane/vec axis must be a tensor dim that is stride-1 so that
    # consecutive lane iters fetch consecutive bytes.  For a row-major lhs
    # the reduction axis is the LAST subscript position; for a column-major
    # rhs (e.g. the K-major ``y`` of a tcgen05 fp8 matmul) it is the FIRST.
    # ``LaneLoopContext.lane_axis_pos`` records the index_exprs position of that
    # stride-1 lane axis so the hoist substitutes the per-lane base there
    # (not blindly at ``[-1]``).
    # Find the stride-1 dim without implicitly specializing a symbolic
    # stride. Explicitly specialized shape variables are safe to resolve:
    # they are already represented in the BoundKernel cache key.
    stride1_tensor_dim: int | None = None
    for d in range(tensor.ndim):
        s = tensor.stride(d)
        stride = _specialized_int(env, s)
        if stride == 1:
            stride1_tensor_dim = d
            break
    if stride1_tensor_dim is None:
        return None
    # Locate the non-None subscript carrying an active lane block.  Slices
    # resolve to the matching tensor-dim block via the strategy that's
    # currently active for that block.  Prefer the block sitting on the
    # stride-1 tensor dim (the true lane axis), and record its index_exprs
    # position.
    inner_block_id: int | None = None
    lane_axis_pos: int | None = None
    lane_on_stride1 = False
    gathered_index = False
    # Scalar shifts of a ``tile.index + k`` lane coordinate; the packet is
    # admitted only when their sum keeps it aligned to the vector width.
    lane_shift_terms: tuple[int | torch.SymInt, ...] | None = None
    # The lane coordinate is a remainder ``e % d`` of a de-linearized
    # subscript; its packet must be proved on the lowered expression.
    lane_remainder = False
    flat_row_shifted = False
    expr_pos = -1
    tensor_dim = 0
    for subscript_pos, idx in enumerate(subscript):
        if idx is None:
            continue
        expr_pos += 1
        if isinstance(idx, torch.SymInt):
            bid = _cute_tile_axis_block_id(idx)
            if bid is not None and _cute_lane_strategy(state, bid) is not None:
                if tensor_dim == stride1_tensor_dim or inner_block_id is None:
                    inner_block_id = bid
                    lane_axis_pos = expr_pos
                    lane_on_stride1 = tensor_dim == stride1_tensor_dim
        elif (
            isinstance(idx, torch.Tensor)
            and allow_gathered_index
            and tensor_dim == stride1_tensor_dim
            and (
                remainder_tiles := match_cute_lane_remainder(
                    _cute_raw_subscript_index(state, subscript_pos)
                )
            )
            is not None
            # A remainder that a row steps through, ``w[(r + 160 * y) %
            # 10240]``, is the row's flat index below.
            and not (
                (row_bid := _cute_unrolled_row_index_block(state, tensor, idx))
                is not None
                and _indexed_packets(state, row_bid, tensor)
            )
        ):
            # ``x[e // d, e % d]`` with ``e = row * d + tile.index`` reads the
            # flat element ``e`` of rows of ``d`` contiguous elements: the
            # remainder is the lane axis of the one lane tile ``e`` adds.  A
            # V-wide packet stays inside one row and is contiguous when the
            # other terms of ``e`` and ``d`` are multiples of V, which
            # ``_cute_lane_base_coordinate`` proves on the lowered expression
            # (and the quotient on another dim, one row for the whole packet,
            # through ``_cute_tile_unroll_uniform_definitions``).
            lane_bids = {
                bid
                for node in remainder_tiles
                if (bid := _cute_tile_index_block_id(env, node)) is not None
                and _cute_lane_strategy(state, bid) is not None
            }
            if len(lane_bids) != 1:
                return None
            (inner_block_id,) = lane_bids
            lane_axis_pos = expr_pos
            lane_on_stride1 = True
            lane_remainder = True
        elif (
            isinstance(idx, torch.Tensor)
            and tensor_dim == stride1_tensor_dim
            and (row_bid := _cute_unrolled_row_index_block(state, tensor, idx))
            is not None
        ):
            # The flat index of a persistent row whose chunks are packets (an
            # NCHW channel row ``784 * c + 100352 * (r // 784) + r % 784``, its
            # tile dims beside the row's): the packet is contiguous where
            # ``_persistent_vec_is_exact_aligned`` proves the lowered index
            # steps by one inside each V-aligned chunk of the row.
            inner_block_id = row_bid
            lane_axis_pos = expr_pos
            lane_on_stride1 = True
        elif (
            isinstance(idx, torch.Tensor)
            and tensor.ndim == 1
            and tensor_dim == stride1_tensor_dim
            and (
                flat_row_match := match_cute_flat_row_tile_index(
                    env, _cute_raw_subscript_index(state, subscript_pos)
                )
            )
            is not None
        ):
            tile_index_node, lane_shift_terms = flat_row_match
            shift_bid = _cute_tile_index_block_id(env, tile_index_node)
            if shift_bid is None or _cute_lane_strategy(state, shift_bid) is None:
                return None
            inner_block_id = shift_bid
            lane_axis_pos = expr_pos
            lane_on_stride1 = True
            flat_row_shifted = True
        elif isinstance(idx, torch.Tensor) and (
            idx.ndim == 1
            or sum(not env.known_equal(size, 1) for size in idx.shape) == 1
        ):
            # ``hl.arange(K)`` reaches indexing lowering as a 1-D FakeTensor,
            # not as the SymInt that identifies K. Resolve its static extent
            # back to the persistent reduction block.
            bid = env.resolve_block_id(idx.numel())
            candidate = _cute_lane_strategy(state, bid) if bid is not None else None
            # Matching the index tensor's extent identifies its lane axis,
            # but does not prove contiguous addressing.  A gather such as
            # x[tile.index // 64] has exactly the same extent as tile.index.
            # Hoisting it at the raw lane base changes the address and can
            # read beyond x.  Require a direct lane index unless the persistent
            # reduction's affine rebasing preserves a unit-stride offset.
            raw_index = unwrap_cute_broadcast_index(
                _cute_raw_subscript_index(state, subscript_pos)
            )
            valid_iota = (
                is_cute_unit_stride_iota_index(raw_index)
                if isinstance(candidate, PersistentReductionStrategy)
                else is_cute_direct_iota_index(raw_index)
            )
            shifted_tile_index = (
                match_cute_shifted_tile_index(raw_index)
                if not valid_iota
                and allow_gathered_index
                and tensor_dim == stride1_tensor_dim
                else None
            )
            if shifted_tile_index is not None:
                # ``tile.index + k`` on the lane axis addresses a contiguous
                # span shifted by ``k`` elements (the second half of a
                # concatenation); the tile strategy below admits it when
                # ``k`` keeps the packet aligned and the load lowering places
                # the packet at ``lane_base + k``.  The block comes from the
                # ``tile_index`` node itself, not from the extent match.  A
                # subscript of index tensors names the lane's own index as a
                # whole re-read, ``x[row // d, row % d, tile.index[None, :]]``
                # (no shift): the rows are gathered coordinates of the dims
                # before it, one per packet.
                tile_index_node, lane_shift_terms = shifted_tile_index
                shift_bid = _cute_tile_index_block_id(env, tile_index_node)
                if shift_bid is None or _cute_lane_strategy(state, shift_bid) is None:
                    return None
                inner_block_id = shift_bid
                lane_axis_pos = expr_pos
                lane_on_stride1 = True
            elif not valid_iota:
                # A gathered coordinate on a dim other than the stride-1 lane
                # axis (``weight[idx[tile_b], tile_e]``) selects one row per
                # thread and is constant across the V contiguous lanes, so a
                # hoisted packet can carry it in its base pointer as-is.  Load
                # sites accept it here; whether its value (and its bounds
                # mask) is available above the V-loop is decided by
                # ``_cute_tile_unroll_uniform_definitions``.  A gather along
                # the lane axis itself is not contiguous and stays scalar.
                if not allow_gathered_index or tensor_dim == stride1_tensor_dim:
                    return None
                gathered_index = True
            elif bid is not None and candidate is not None:
                if tensor_dim == stride1_tensor_dim or inner_block_id is None:
                    inner_block_id = bid
                    lane_axis_pos = expr_pos
                    lane_on_stride1 = tensor_dim == stride1_tensor_dim
        elif isinstance(idx, slice) and idx != slice(None):
            # A bounded unit-step slice (``x[tile_b, :, tile_t, :half]`` /
            # ``half:``) addresses the reduction block of its extent at an
            # offset of ``start`` elements (the indexing lowering spells it
            # ``start + index``).  The persistent vectorizer admits such a
            # site when the offset is a multiple of the vector width
            # (``_persistent_vec_is_exact_aligned``); the rolled hoist
            # replaces the whole lane coordinate and cannot carry an offset,
            # so only a persistent block qualifies.
            if tensor_dim < tensor.ndim and idx.step in (None, 1):
                from ..reduction_strategy import PersistentReductionStrategy

                slice_size = compute_slice_size(idx, tensor.shape[tensor_dim])
                matches = [
                    cand_bid
                    for cand_bid in _matching_block_ids(env, slice_size)
                    if env.block_sizes[cand_bid].reduction
                    and isinstance(
                        _cute_lane_strategy(state, cand_bid),
                        PersistentReductionStrategy,
                    )
                ]
                if matches and (
                    tensor_dim == stride1_tensor_dim or inner_block_id is None
                ):
                    inner_block_id = matches[0]
                    lane_axis_pos = expr_pos
                    lane_on_stride1 = tensor_dim == stride1_tensor_dim
        elif isinstance(idx, slice) and idx == slice(None):
            if tensor_dim < tensor.ndim:
                # Same extent matching as the mask builder: ``known_equal``
                # on the block's size handles static and symbolic extents
                # alike (a symbolic reduction extent has a sympy ``numel``
                # that no ``int()`` coercion could compare).
                matches: list[int] = [
                    cand_bid
                    for cand_bid in _matching_block_ids(env, tensor.shape[tensor_dim])
                    if _cute_lane_strategy(state, cand_bid) is not None
                ]
                if matches:
                    # Matching by extent alone is ambiguous when a
                    # non-reduction tile dim happens to have the same
                    # extent (e.g. a square MxN input): a full-slice
                    # subscript is a reduction axis whenever a reduction
                    # block of that extent exists, so prefer it.
                    cand = next(
                        (bid for bid in matches if env.block_sizes[bid].reduction),
                        matches[0],
                    )
                    if tensor_dim == stride1_tensor_dim or inner_block_id is None:
                        inner_block_id = cand
                        lane_axis_pos = expr_pos
                        lane_on_stride1 = tensor_dim == stride1_tensor_dim
        tensor_dim += 1
    # The lane coordinate is shifted or a remainder: its packet is proved on
    # the lowered expression, re-expressed at the lane base.
    lane_rebased = lane_shift_terms is not None or lane_remainder
    if inner_block_id is None or lane_axis_pos is None:
        return None
    strategy = _cute_lane_strategy(state, inner_block_id)
    byte_packet_store = for_store and tensor.dtype in _CUTE_BYTE_STORE_DTYPES
    fp8_packet_store = for_store and tensor.dtype in _CUTE_FP8_STORE_DTYPES
    if for_store and isinstance(strategy, PersistentReductionStrategy):
        if tensor.dtype not in _CUTE_PERSISTENT_REDUCTION_STORE_DTYPES and not (
            tensor.dtype is torch.int64
            and env.config_spec.pointwise_facts
            and env.tensor_storage_is_compiler_allocated(tensor)
        ):
            return None
    elif for_store and isinstance(strategy, LoopedReductionStrategy):
        # Looped reductions keep their existing FP8/fp16/bf16/fp32 store set
        # (bool/integer/64-bit packet stores stay tile-unroll only).
        if tensor.dtype not in _CUTE_LOOPED_REDUCTION_STORE_DTYPES:
            return None
    if isinstance(
        strategy,
        (LoopedReductionStrategy, PersistentReductionStrategy),
    ):
        # The rolled integer-carrier protocol accepts a gathered row whose
        # coordinates and mask are already available above the V-loop. Its
        # caller proves both invariants before placing the packet; for the
        # gathered row of a persistent strategy the branch-local vectorizer
        # does. Shifted lane coordinates use the separate tile protocol.
        if (
            not lane_on_stride1
            or (
                gathered_index
                and not (
                    isinstance(strategy, LoopedReductionStrategy)
                    and lane_axis_pos == len(index_exprs) - 1
                )
                and not _picks_its_row(state, strategy, tensor)
                and not (
                    _masked_vector_row(state, strategy, tensor)
                    and _indexed_packets(
                        state, cast("ReductionStrategy", strategy).block_index, tensor
                    )
                )
            )
            or lane_rebased
            or (
                extra_mask is not None
                and not (
                    isinstance(extra_mask, ast.Constant) and extra_mask.value is True
                )
                and not isinstance(strategy, LoopedReductionStrategy)
                # A packet store keeps a user mask only where the persistent
                # vectorizer proves it uniform across the packet
                # (``_uniform_guard``); other stores stay scalar.  So does
                # every access of a persistent row whose chunks are packets,
                # an unrolled masked row or a masked vector row (a part of a
                # cat loaded under its channel range): the vectorizer
                # predicates the packet with the mask it proves uniform, or
                # keeps the access scalar.
                and not packet_store
                and not _unrolled_masked_row(strategy)
                and not _masked_vector_row(state, strategy, tensor)
            )
        ):
            return None
        vec_width = getattr(strategy, "_cute_reduction_vec_width", 1)
        if vec_width <= 1:
            return None
        if (fp8_packet_store and vec_width not in _CUTE_BYTE_STORE_WIDTHS) or (
            fp8_packet_store
            and isinstance(strategy, LoopedReductionStrategy)
            and _unversioned_aot_declines_store_packet(env, tensor)
        ):
            return None
        # A looped reduction loads a bool row as byte packets under
        # ``cute_bool_byte_packets``, at the widths one packed integer holds,
        # and so does a persistent vector row that has no ``reduction_loops``
        # slot to roll in (through the branch-local vectorizer's marker); a
        # row that could roll and does not, fp8 and int8 rows and wider
        # packets keep their per-element loads.
        byte_packets = (
            not for_store
            and tensor.dtype is torch.bool
            and (
                isinstance(strategy, LoopedReductionStrategy)
                or inner_block_id
                not in env.config_spec.reduction_loops.valid_block_ids()
            )
            and vec_width in _CUTE_BYTE_PACKET_WIDTHS
            and state.config.config.get("cute_bool_byte_packets") is True
        )
        if strategy._mask_var is not None and not _cute_reduction_masked_vec_ok(
            strategy,
            tensor,
            byte_packets=byte_packets or byte_packet_store,
            for_store=for_store,
        ):
            return None
        if isinstance(
            strategy, LoopedReductionStrategy
        ) and not cute_reduction_vector_layout_aligned(
            env, tensor, stride1_tensor_dim, vec_width
        ):
            # The rolled hoist addresses each packet from the row start; a
            # V-misaligned base or row stride would fault the vector access.
            # A shifted row (``cute_realign_reduction_rows``) runs on the
            # packets' grid of the row its shift is taken from, and each
            # access checks its own row against that at run time
            # (``_cute_row_phase_term``): only the base has to be aligned.
            # The proof of the base is for the pointer the trace saw, and
            # these rows loaded single elements at any base: a tensor that
            # the wrapper may have moved since (``_cute_wrapper_may_move``)
            # keeps them.
            if (
                strategy.lane_context.row_shift_var is None
                or not cute_tensor_base_is_aligned(
                    env, tensor, vec_width * tensor.dtype.itemsize
                )
                or not _cute_row_phase_is_static(
                    env, tensor, stride1_tensor_dim, vec_width
                )
                or _cute_wrapper_may_move(state, tensor)
            ):
                return None
        if strategy._cute_reduction_lane_extent <= 0:
            return None
        if not (
            tensor.dtype in _CUTE_VECTOR_UNROLL_DTYPES or packet_store or byte_packets
        ):
            return None
        capability = env.config_spec.target_device_capability
        max_bytes = 32 if capability is not None and capability >= (10, 0) else 16
        if vec_width * tensor.dtype.itemsize > max_bytes:
            return None
        # Need a lane base index var + a constexpr V-loop var; both
        # are set up by the strategy's codegen_device_loop.
        reduction_context = strategy.lane_context
        if (
            reduction_context.base_index_var is None
            or reduction_context.lane_body is None
        ):
            return None
        if (
            user_masked
            and not packet_store
            and not cute_tensor_holds_first_packet(
                env, tensor, stride1_tensor_dim, vec_width
            )
        ):
            # The rolled hoist sends a masked-off thread to the tensor's
            # first element (``_cute_register_unroll_vec_hoist``); a packet
            # store runs under its guard.
            return None
        return CuteVectorAccess(
            vec_width, inner_block_id, "unroll", lane_axis_pos=lane_axis_pos
        )
    # CuTe N-D tile strategy with lane loops: vec is set up per-block in
    # ``PerThreadNDTileStrategy.__init__`` when the autotuner picks
    # ``cute_vector_widths[block_id]`` > 1 and EPT is divisible by V.  The
    # per-element bitcast keeps the consume-sweep code on the scalar
    # pipeline (subscripting a bf16/fp16 vector in the CuTe DSL is unsafe).
    from ..tile_strategy import BlockSizeTileStrategy

    if isinstance(strategy, BlockSizeTileStrategy):
        # The hoisted load reads V CONTIGUOUS elements from the per-thread
        # base, so the lane axis must actually be the tensor's stride-1
        # dim.  A lane block accepted via the ``inner_block_id is None``
        # fallback (e.g. ``x[tile_m, 0]`` where dim 1 is contiguous) would
        # vectorize along the wrong dim and read garbage.
        if not lane_on_stride1:
            return None
        # Epilogue subtiling stages stores through smem with sync_threads
        # inside the per-element pipeline; the vec hoist/flush protocol
        # silently corrupts that form — stay scalar (matches pre-vec
        # behavior, which is correct under subtiling).
        subtile = state.config.config.get("epilogue_subtile")
        if isinstance(subtile, int) and subtile > 1:
            return None
        context = lane_context(state, inner_block_id)
        if context is None:
            return None
        vec_width = context.vec_width
        if vec_width <= 1:
            return None
        if byte_packet_store:
            if vec_width not in _CUTE_BYTE_STORE_WIDTHS:
                return None
        elif not packet_store and not _cute_is_unroll_dtype(tensor.dtype):
            return None
        if packet_store and _unversioned_aot_declines_store_packet(env, tensor):
            return None
        capability = env.config_spec.target_device_capability
        max_bytes = 32 if capability is not None and capability >= (10, 0) else 16
        if vec_width * tensor.dtype.itemsize > max_bytes:
            return None
        flat_row_multi = (
            flat_row_shifted
            and context.flat_multi
            and allow_flat_rows
            and not for_store
            and _cute_flat_multi_inner_block(strategy, inner_block_id, vec_width)
        )
        if lane_rebased and (
            tensor.dtype is torch.int8
            or (context.flat_multi and not flat_row_multi)
            or not all(
                env.known_multiple(_to_sympy(term), vec_width)
                or (
                    not for_store
                    # (A mask that reads the column may change inside a packet
                    # that the elements were not loaded in before.)
                    and not user_masked
                    and _cute_address_is_traced(env, tensor)
                    # (Of a tensor that is only loaded the lowered index says
                    # whether it is one, below.)
                    and (
                        _known_shift_multiple(env, _to_sympy(term), vec_width)
                        or _noted_only_loaded(state.codegen, tensor)
                    )
                )
                for term in lane_shift_terms or ()
            )
            or (
                flat_row_shifted
                and for_store
                and (
                    user_masked
                    or not env.known_multiple(_to_sympy(tensor.size(0)), vec_width)
                )
            )
        ):
            # A shifted packet is aligned only when every shift term is a
            # multiple of V; signed-byte packets and flat bases place the
            # canonical lane base and carry neither a shift nor a remainder.
            # For 1-D shifted stores, also require an unmasked store whose
            # destination extent is a multiple of V so the destination bound
            # mask is identical across all V lanes (no partial-packet drop).
            return None
        if (
            context.base_index_var is None
            or context.lane_body is None
            or context.vec_lane_var is None
        ):
            return None
        if lane_rebased or not _cute_tile_unroll_scope_safe(
            state, context, index_exprs, lane_axis_pos
        ):
            # The non-lane coordinates read definitions of this V-loop body
            # (a gathered row index loaded in the same body, a per-thread row
            # coordinate of a device loop, the quotient row of a
            # de-linearized subscript), or the lane coordinate is shifted or
            # a remainder and must be re-expressed at the lane base.  A load
            # site may still vectorize when those definitions can be
            # relocated above the V-loop or evaluated at the lane base; the
            # load codegen does so when it emits the packet.
            scope = (
                _cute_tile_unroll_vloop_scope(state, strategy, inner_block_id, tensor)
                if allow_gathered_index or flat_row_shifted
                else None
            )
            if (
                scope is None
                or _cute_tile_unroll_uniform_definitions(
                    scope,
                    index_exprs,
                    lane_axis_pos,
                    None,
                    across_stores=_cute_address_is_traced(env, tensor),
                )
                is None
            ):
                return None
        if tensor.dtype is torch.int8 and index_exprs[
            lane_axis_pos
        ] != _cute_active_index_var(state, inner_block_id):
            # The hoist substitutes the canonical lane base. Do not discard
            # an affine/gather offset for a signed input.
            return None
        flat_multi = context.flat_multi
        flat_rows: FlatRowPacket | None = None
        flat_inner_base: str | None = None
        if flat_multi:
            numel = functools.reduce(  # pyrefly: ignore [incompatible-overload-residual]
                operator.mul,
                [
                    env.block_sizes[bid].numel
                    for bid in strategy.block_ids  # pyrefly: ignore
                ],
            )
            if not env.known_multiple(numel, vec_width):
                return None
            # Flattened multi-dim tile: the hoist emits FLAT base pointers
            # (``t.iterator + lane_base``), which is only sound when the
            # tensor is contiguous and covers the whole iteration space in
            # iteration order (then a V-chunk that straddles a row boundary
            # is still memory-contiguous).  A tensor that fails the cover
            # check but keeps every packet inside one row (a permuted view
            # whose innermost dim is the tile's, or a partial/masked/gathered
            # multi-dim load whose trailing stride-1 dim is the flattened
            # tile's fastest block with ``extent % V == 0``) takes the packet
            # at the element its lane base decodes to.  Broadcast operands
            # (bias[N]) fail all three and stay on per-element scalar loads.
            if not _cute_flat_multi_cover_ok(env, strategy, tensor, subscript):
                from ..tile_strategy import PerThreadFlattenedTileStrategy

                if (
                    not allow_flat_rows
                    or stride1_tensor_dim != tensor.ndim - 1
                    or not isinstance(strategy, PerThreadFlattenedTileStrategy)
                ):
                    return None
                flat_rows = _cute_flat_row_packet(
                    env, strategy, tensor, subscript, vec_width
                )
                if flat_rows is None:
                    # Masked or gathered multi-dim load (e.g. a cat/pad input)
                    # or 1-D flat-row shifted load inside a flattened multi-dim
                    # tile whose fastest dim is the vectorized block with
                    # ``inner_extent % V == 0`` and an int32 flat decode: every
                    # V-wide packet stays inside one inner row at
                    # ``lane_base % inner_extent`` and outer coordinates are
                    # uniform across V.
                    inner_numel = env.specialize_expr(
                        env.block_sizes[inner_block_id].numel
                    )
                    total_flat = env.specialize_expr(numel)
                    flat_inner_ok = (
                        not for_store
                        and tensor.dtype is not torch.int8
                        and _cute_flat_multi_inner_block(
                            strategy, inner_block_id, vec_width
                        )
                        and isinstance(inner_numel, (int, sympy.Integer))
                        and int(inner_numel) > 0
                        and int(inner_numel) % vec_width == 0
                        and isinstance(total_flat, (int, sympy.Integer))
                        and 0 < int(total_flat) <= _CUTE_INT32_MAX
                        and context.base_index_var is not None
                    )
                    if (
                        flat_inner_ok
                        and tensor.ndim >= 2
                        and (user_masked or gathered_index)
                    ):
                        flat_inner_base = (
                            f"({context.base_index_var}) % ({int(inner_numel)})"
                        )
                    elif not (
                        flat_inner_ok
                        and flat_row_multi
                        and cute_tensor_holds_first_packet(
                            env, tensor, stride1_tensor_dim, vec_width
                        )
                    ):
                        # A 1-D flat-row shifted load inside a flattened
                        # multi-dim tile (e.g. ``in0[tile_x + 40 * row]`` with
                        # ``inner_numel=36, vec=4``) is admitted only when all
                        # guards above hold, emitting:
                        #   cute.arch.load(
                        #       in0.iterator + ((lane_base % 36) + 40 * row),
                        #       ir.VectorType.get([4], cutlass.Uint16.mlir_type),
                        #   )
                        # Without ``inner_numel % V == 0`` and shift factors
                        # divisible by ``V``, a packet would straddle a row
                        # discontinuity (reading padding elements at 36..39) or
                        # emit an unaligned vector load that faults; without
                        # ``cute_tensor_holds_first_packet``, the masked anchor
                        # ``in0.iterator + 0`` would read past a tiny tensor.
                        return None
        else:
            # When the per-thread vec base could straddle the tensor edge
            # (e.g. ``numel`` not a multiple of V), the masked-tail iter
            # could load garbage in some lanes.  Gate the per-element mask
            # path correctly by requiring ``numel % V == 0`` so partial-vec
            # straddles are impossible.  A jagged axis has no static extent
            # and stays scalar.
            if not env.block_sizes[inner_block_id].known_multiple(vec_width):
                return None
        if not _cute_tile_start_is_multiple(state, inner_block_id, vec_width):
            # A tile from column 1 would read and write every packet one
            # element off its alignment.  (A flattened multi-dim tile always
            # begins at 0.)
            return None
        if not _cute_tile_packet_is_aligned(
            env,
            tensor,
            stride1_tensor_dim,
            vec_width,
            flat=flat_multi
            and flat_rows is None
            and flat_inner_base is None
            and not flat_row_multi,
            for_store=for_store,
        ):
            # The lane base is a multiple of V, but the packet also needs an
            # aligned tensor base and non-lane strides (a row packet of a
            # flattened tile included); prove both from the bound residues or
            # stay scalar.
            return None
        if (
            flat_rows is not None or flat_inner_base is not None or flat_row_multi
        ) and not _cute_flat_row_packet_meets_no_write(state, tensor):
            # The pairing check walks the kernel's graphs, so it runs last,
            # for a row packet every other check admits.
            return None
        if (user_masked or flat_row_multi) and not _cute_tile_packet_loads_predicated(
            state, tensor, vec_width
        ):
            # Where its mask fails, the packet reads the tensor's first
            # element (``TilePacketGuard``), unless it loads predicated and
            # reads nothing there.
            if cute_is_byte_word_packet(tensor.dtype, vec_width):
                # The word packet would be the one form of that read which
                # the bytes of this width did not have before it.  They
                # loaded one at a time behind the mask and still do: what
                # shows that a tensor holds a packet goes by the extents of
                # the trace, which are not the tensor's in every call that
                # the binding serves (KNOWN_GAPS.md,
                # dispatch-does-not-key-guarded-values).
                return None
            if not cute_tensor_holds_first_packet(
                env, tensor, stride1_tensor_dim, vec_width
            ):
                return None
        # Record the index_exprs position of the stride-1 lane axis so the
        # hoist substitutes the per-lane base there.  Row-major lhs loads
        # use the last position; a column-major rhs (K-major ``y``) uses
        # position 0.
        context.lane_axis_pos = lane_axis_pos
        return CuteVectorAccess(
            vec_width,
            inner_block_id,
            "tile_unroll",
            flat_rows,
            flat_row_shifted,
            lane_axis_pos=lane_axis_pos,
            flat_inner_base=flat_inner_base,
        )
    return None


def _cute_flat_gather_sink_pointer(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    index_exprs: Sequence[str],
    tensor_name: str,
    *,
    graphs: Sequence[GraphInfo] = (),
) -> tuple[str, CuteVloopWrapperFact, bool] | None:
    """Pointer of a flattened gather with the lane block's index as its own term.

    ``x_flat[(rows[:, None] + tile_k.index[None, :])[:, :, None] * M +
    tile_m.index[None, None, :]]`` indexes the tensor's stride-1 dim with one
    integer tensor whose value is ``row + tile_m.index`` (see
    ``cute/flat_gather_lane.py``): along ``tile_m`` the addresses are
    contiguous.  When ``tile_m`` is a grid axis the strategy partitioned into
    a lane loop and a constexpr V-loop, the tensor's base is aligned for a
    V-wide packet and ``row`` is a multiple of V elements, the per-lane
    address is ``base + (row * stride) + (index_m * stride)``: the same value
    as the lifted index (the sum is taken modulo the index width either way)
    with the block's per-element index variable visible to
    ``cute/sink_vector_loops.py``, which then loads V lanes at once.  Returns
    the pointer expression, the V-loop fact and whether the sink may load a
    chunk straddling the tile's extent (``whole_chunks_in_tensor``), or None
    when any part of the proof fails (the ordinary lifted-index pointer is
    used).

    With ``graphs``, those being lowered, a gather in the loop of a rolled
    reduction finds the tile index that was traced ahead of the loop.  Without
    them it loads one element at a time, at any address.  So they are read only
    where every launch has the tensor where the trace has it
    (``sink_grid_vector_loops``, ``traced_tensors``).
    """
    from ..tile_strategy import DeviceGridState
    from .flat_gather_lane import match_flat_gather_lane
    from .flat_gather_lane import row_is_multiple_of
    from .promote_output_axis import traced_tensor_test

    env = CompileEnvironment.current()
    if state.device_function.cute_state.split_store_owners:
        # Keep the complete logical sum and the 64-bit physical stride
        # product as emitted by the scalar pointer builder.
        return None
    if state.device_function.config.config.get("cute_vloop_sink") is not True:
        # Only the sink consumes this pointer form; the lane-loop passes that
        # run without it (barrier placement, lane confinement) know the
        # lifted form.
        return None
    wrappers = state.device_function.cute_state.lanes.vloop_sink_wrappers
    if (
        state.fx_node is None
        or not wrappers
        or not isinstance(state.codegen.current_grid_state, DeviceGridState)
        or tensor.dtype not in _CUTE_VECTOR_UNROLL_DTYPES
        or "None" in index_exprs
        or len(index_exprs) != tensor.ndim
    ):
        return None
    raw_subscript = state.fx_node.args[1] if len(state.fx_node.args) > 1 else None
    if not isinstance(raw_subscript, (list, tuple)) or len(raw_subscript) != len(
        subscript
    ):
        return None
    tensor_positions = [
        pos for pos, idx in enumerate(subscript) if isinstance(idx, torch.Tensor)
    ]
    if len(tensor_positions) != 1:
        return None
    (position,) = tensor_positions
    tensor_dim = sum(1 for idx in subscript[:position] if idx is not None)
    stride = tensor.stride(tensor_dim)
    if not (isinstance(stride, int) and stride == 1):
        return None
    if graphs and (
        env.config_spec.unversioned_aot_code or not traced_tensor_test()(tensor)
    ):
        return None
    split = match_flat_gather_lane(raw_subscript[position], env, graphs=graphs)
    if split is None:
        return None
    wrapper = next(
        (fact for fact in wrappers.values() if fact.block_id == split.lane_block_id),
        None,
    )
    if (
        wrapper is None
        or wrapper.vec_width <= 1
        or wrapper.vec_width * tensor.dtype.itemsize > _FLAT_GATHER_SINK_MAX_BYTES
        or _cute_active_index_var(state, split.lane_block_id) != wrapper.index_var
        or not cute_reduction_vector_layout_aligned(
            env, tensor, tensor_dim, wrapper.vec_width
        )
        or not row_is_multiple_of(split.row, wrapper.vec_width, env)
    ):
        return None
    # A chunk of a tile whose extent is not a multiple of V (a jagged feature
    # tile) may straddle the extent; with V-aligned chunk bases and a lane
    # extent that is a multiple of V, a chunk whose first lane the program
    # reads still lies inside the tensor, so the sink may load it under the
    # mask of its first lane and keep the per-lane selects.
    whole_chunks_in_tensor = (
        not wrapper.uniform_vector_mask
        and wrapper.chunk_base_aligned
        and env.specialized_multiple(tensor.shape[tensor_dim], wrapper.vec_width)
    )
    if not wrapper.uniform_vector_mask and not whole_chunks_in_tensor:
        return None
    row_ast = state.env.get(split.row)
    if not isinstance(row_ast, ast.AST):
        return None
    if not isinstance(row_ast, ast.Name):
        row_ast = state.codegen.lift(row_ast, dce=True, prefix="index")
    index_type = env.index_type()
    stride_expr = f"{index_type}({tensor_name}.layout.stride[{tensor_dim}])"
    terms = [
        f"({index_type}({index}) * {index_type}({tensor_name}.layout.stride[{dim}]))"
        for dim, index in enumerate(index_exprs)
        if dim != tensor_dim
    ]
    terms.extend(
        (
            f"({index_type}({row_ast.id}) * {stride_expr})",
            f"({index_type}({wrapper.index_var}) * {stride_expr})",
        )
    )
    pointer = f"({tensor_name}.iterator + {' + '.join(terms)})"
    return ast.unparse(ast.parse(pointer, mode="eval")), wrapper, whole_chunks_in_tensor


def _cute_scalar_load_through_pointer(
    pointer: str, dtype: torch.dtype, eviction_suffix: str
) -> str:
    """``_cute_scalar_load_expr`` for an explicit pointer of a 2- or 4-byte dtype."""
    # The L2 policy helpers only exist in vector form: their marker renders
    # no keyword.
    kwargs = CachePolicy.from_suffix(eviction_suffix).load_kwargs
    if kwargs and dtype.itemsize >= 4:
        dtype_str = CompileEnvironment.current().backend.dtype_str(dtype)
        return f"cute.arch.load({pointer}, {dtype_str}{kwargs})"
    return f"({pointer}).load()"


def cute_first_unit_stride_dim(tensor: torch.Tensor) -> int | None:
    """The first dim of ``tensor`` with a plain ``int`` stride of 1 (a
    symbolic stride is not specialized here), or None: the dim along which
    ``_cute_sinkable_tile_wrapper`` takes a tile access as a packet.  A seed
    that counts on that packet asks for the same dim."""
    return next(
        (
            dim
            for dim in range(tensor.ndim)
            if isinstance(tensor.stride(dim), int) and tensor.stride(dim) == 1
        ),
        None,
    )


def _cute_sinkable_tile_wrapper(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    index_exprs: Sequence[str],
    *,
    bool_bytes: bool = False,
) -> CuteVloopWrapperFact | None:
    """The vectorized grid axis a scalar tile access may join as a packet once
    ``cute/sink_vector_loops.py`` interchanges its V-loop into the loops
    around the access, or None.

    A bool load (``bool_bytes``) joins as one packed integer of its V bytes
    (``_CUTE_BYTE_PACKET_WIDTHS``), from which each lane extracts its byte and
    compares it against zero, as its scalar load does.

    The access must address that axis at the tensor's stride-1 dim with the
    plain per-element index, and no other dim with it (``out[c, r, c]``), so
    consecutive V lanes touch consecutive bytes.
    The axis is a zero-origin tile whose extent is a multiple of V (every
    V-wide chunk is V-aligned and lies entirely inside or outside the
    extent), the tensor's base and every other stride are proven aligned for
    the packet (the tile hoist's ``cute_reduction_vector_layout_aligned``, so
    a misaligned input view the hoist left on scalar accesses is not widened
    here either; its base proof reaches 32 bytes) and the packet spans at
    most ``_FLAT_GATHER_SINK_MAX_BYTES``.  A packet load or store wider than
    the target's widest access (16 bytes before SM100, 32 from it) lowers to
    consecutive aligned accesses.
    """
    from ..tile_strategy import DeviceGridState

    env = CompileEnvironment.current()
    wrappers = state.device_function.cute_state.lanes.vloop_sink_wrappers
    if (
        env.backend.name != "cute"
        or not wrappers
        or not isinstance(state.codegen.current_grid_state, DeviceGridState)
        or (
            tensor.dtype not in _CUTE_VECTOR_UNROLL_DTYPES
            and not (bool_bytes and tensor.dtype is torch.bool)
        )
        or "None" in index_exprs
    ):
        return None
    stride1_dim = cute_first_unit_stride_dim(tensor)
    if stride1_dim is None:
        return None
    tensor_dim = 0
    lane_axis_pos: int | None = None
    block_id: int | None = None
    expr_pos = -1
    for idx in subscript:
        if idx is None:
            continue
        expr_pos += 1
        if tensor_dim == stride1_dim:
            if not isinstance(idx, torch.SymInt):
                return None
            block_id = env.get_block_id(idx)
            lane_axis_pos = expr_pos
        tensor_dim += 1
    if block_id is None or lane_axis_pos is None:
        return None
    wrapper = next(
        (fact for fact in wrappers.values() if fact.block_id == block_id), None
    )
    if (
        wrapper is None
        or not wrapper.uniform_vector_mask
        or (
            tensor.dtype is torch.bool
            and wrapper.vec_width not in _CUTE_BYTE_PACKET_WIDTHS
        )
        or wrapper.vec_width * tensor.dtype.itemsize > _FLAT_GATHER_SINK_MAX_BYTES
        or index_exprs[lane_axis_pos] != wrapper.index_var
        or any(
            {wrapper.index_var, wrapper.vec_lane_var}
            & names_read(ast.parse(expr, mode="eval"))
            for pos, expr in enumerate(index_exprs)
            if pos != lane_axis_pos
        )
        or not cute_reduction_vector_layout_aligned(
            env, tensor, stride1_dim, wrapper.vec_width
        )
    ):
        return None
    return wrapper


def _cute_sink_pointer_key(tensor_name: str, index_exprs: Sequence[str]) -> str:
    """The scalar pointer of an access as the sinking pass sees it after
    ``ast.unparse``."""
    return ast.unparse(
        ast.parse(
            _cute_scalar_pointer_expr(tensor_name, list(index_exprs)), mode="eval"
        )
    )


def _cute_record_sinkable_scalar_store(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    index_exprs: Sequence[str],
    tensor_name: str,
) -> None:
    """Record a scalar tile store the vector-loop sinking pass may flush as
    one packet: the store-side twin of :func:`_cute_record_sinkable_scalar_load`."""
    wrapper = _cute_sinkable_tile_wrapper(state, tensor, subscript, index_exprs)
    if wrapper is None:
        return
    from .device_state import CuteVloopStoreFact

    state.device_function.cute_state.lanes.vloop_sink_stores[
        _cute_sink_pointer_key(tensor_name, index_exprs)
    ] = CuteVloopStoreFact(
        vec_lane_var=wrapper.vec_lane_var,
        tensor_name=tensor_name,
        vec_width=wrapper.vec_width,
        dtype=tensor.dtype,
    )


def _cute_record_sinkable_scalar_load(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    index_exprs: Sequence[str],
    tensor_name: str,
    eviction_suffix: str,
) -> None:
    """Record a scalar tile load the vector-loop sinking pass may widen.

    The ordinary tile hoist needs the load directly in the grid body so the
    packet can move above the constexpr V-loop.  A load nested in a serial or
    lane loop inside that V-loop keeps its scalar form here; when it
    addresses the vectorized grid axis as ``_cute_sinkable_tile_wrapper``
    requires, ``cute/sink_vector_loops.py`` can load the whole chunk once per
    row after interchanging the V-loop into those loops.  The fact is keyed
    by the scalar pointer expression the pass will find in the AST.
    """
    wrapper = _cute_sinkable_tile_wrapper(
        state, tensor, subscript, index_exprs, bool_bytes=True
    )
    if wrapper is None:
        return
    from .device_state import CuteVloopLoadFact

    state.device_function.cute_state.lanes.vloop_sink_loads[
        _cute_sink_pointer_key(tensor_name, index_exprs)
    ] = CuteVloopLoadFact(
        vec_lane_var=wrapper.vec_lane_var,
        tensor_name=tensor_name,
        vec_width=wrapper.vec_width,
        dtype=tensor.dtype,
        eviction_suffix=eviction_suffix,
    )


def _cute_resolve_full_slices(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    index_exprs: Sequence[str],
    access: str,
) -> list[object]:
    """``subscript`` with each full slice replaced by the block that supplies
    its address, for the mask builder.

    Equal logical extents can belong to different active axes. The address
    resolver prefers a unique reduction axis for a full slice; choosing the
    first equal extent again while masking can instead capture another axis's
    mask: an output-row mask, unavailable in collective staging, or the mask
    of a tile later in the subscript (``out[tile_z, :, tile_x]`` with a
    reduction dim and ``tile_x`` of one extent), which then masks both and
    leaves the reduction lanes past the extent unmasked.  ``access`` names the
    access in the error raised for ambiguous bounds.
    """
    env = CompileEnvironment.current()
    mask_subscript = list(subscript)
    tensor_dim = 0
    for pos, index in enumerate(subscript):
        if index is None:
            continue
        if isinstance(index, slice) and index == slice(None):
            candidates = [
                block_id
                for block_id in _matching_block_ids(env, tensor.shape[tensor_dim])
                if _cute_active_index_var(state, block_id) == index_exprs[tensor_dim]
            ]
            if candidates:
                # Operand remapping can give multiple block IDs the same
                # address. They are interchangeable only with identical masks.
                if (
                    len(
                        {
                            _cute_active_mask_var(state, block_id)
                            for block_id in candidates
                        }
                    )
                    != 1
                ):
                    raise exc.BackendUnsupported(
                        "cute",
                        f"full-slice {access} mask has ambiguous coordinate bounds",
                    )
                mask_subscript[pos] = env.block_sizes[candidates[0]].var
        tensor_dim += 1
    return mask_subscript


def _cute_resolved_store_mask(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    index_exprs: Sequence[str],
    extra_mask: ast.AST | None,
) -> str | None:
    """Mask full slices with the axis that supplies their address, and keep the
    bound of an index tensor behind them.

    For the stores that made their masks of the subscript as written, where a
    full slice took the mask of the first block of its extent.  Where that was
    the tile of an index tensor, the tensor's bound stood beside it.
    """
    resolved = _cute_resolve_full_slices(state, tensor, subscript, index_exprs, "store")
    return _cute_combined_mask(
        state,
        resolved,
        extra_mask,
        tensor=tensor,
        for_store=True,
        resolved_slices=frozenset(
            pos
            for pos, (written, index) in enumerate(
                zip(subscript, resolved, strict=True)
            )
            if index is not written
        ),
    )


def _cute_resolved_load_mask(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    index_exprs: Sequence[str],
    extra_mask: ast.AST | None,
    proven_index_bounds: frozenset[int] = frozenset(),
) -> str | None:
    """Mask full slices with the same axis that supplies their address
    (``_cute_resolve_full_slices``)."""
    return _cute_combined_mask(
        state,
        _cute_resolve_full_slices(state, tensor, subscript, index_exprs, "load"),
        extra_mask,
        tensor=tensor,
        include_tensor_index_masks=False,
        proven_index_bounds=proven_index_bounds,
    )


def _cute_load_output_dims(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    index_exprs: Sequence[str],
) -> tuple[tuple[int, int | None] | None, ...] | None:
    """Map each load-output dim to ``(tensor_dim, block_id)``.

    Mirrors ``SubscriptIndexing.compute_shape``: ``None`` adds a unit axis,
    ints and scalar SymInts drop a dim, tiles and slices keep one. Returns
    ``None`` for tensor (gather) indices.
    """
    env = CompileEnvironment.current()
    result: list[tuple[int, int | None] | None] = []
    tensor_dim = 0
    for pos, idx in enumerate(subscript):
        if idx is None:
            result.append(None)
            continue
        if isinstance(idx, torch.Tensor) or tensor_dim >= tensor.ndim:
            return None
        block_id: int | None = None
        keeps_dim = False
        tile_info = _get_tile_with_offset_info(idx, state.fx_node, pos)
        if tile_info is not None and tile_info.block_size is not None:
            keeps_dim = True
            block_id = tile_info.block_id
        elif isinstance(idx, torch.SymInt):
            # A tile keeps its dim; a scalar of a block (``tile.begin``, a
            # grid index: ``block_scalar_origin``) drops it like any scalar.
            keeps_dim = is_block_size_index(idx)
            block_id = env.get_block_id(idx) if keeps_dim else None
        elif isinstance(idx, slice):
            keeps_dim = True
            for candidate in _matching_block_ids(env, tensor.shape[tensor_dim]):
                if _cute_active_index_var(state, candidate) == index_exprs[tensor_dim]:
                    block_id = candidate
                    break
        elif not isinstance(idx, int):
            return None
        if env.known_equal(tensor.shape[tensor_dim], 1):
            # ``_cute_index_exprs`` addresses size-1 tensor dims with a literal
            # ``0``; there is no block coordinate to swap there.
            block_id = None
        if keeps_dim:
            result.append((tensor_dim, block_id))
        tensor_dim += 1
    return tuple(result)


def _record_cute_scalar_load_site(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    tensor_name: str,
    index_exprs: Sequence[str],
    mask_expr: str | None,
    extra_mask: ast.AST | None,
    eviction_suffix: str,
) -> None:
    """Remember the scalar address so ``hl.split`` can re-read this tile."""
    assert state.fx_node is not None
    value = state.fx_node.meta.get("val")
    if "None" in index_exprs or not isinstance(value, torch.Tensor):
        return
    capture_table_mask_load(
        state, tensor, subscript, tensor_name, index_exprs, mask_expr, extra_mask
    )
    output_dims = _cute_load_output_dims(state, tensor, subscript, index_exprs)
    if output_dims is None:
        # A gather has no flat mapping for hl.split, but a store can
        # still vary one slice while keeping the gathered index fixed.
        if not any(isinstance(entry, slice) for entry in subscript):
            return
    elif len(output_dims) != value.ndim:
        return
    site = CuteScalarLoadSite(
        tensor_name=tensor_name,
        index_exprs=tuple(index_exprs),
        mask_expr=mask_expr,
        has_extra_mask=extra_mask is not None,
        eviction_suffix=eviction_suffix,
        output_dims=output_dims,
    )
    state.fx_node.meta[CUTE_SCALAR_LOAD_SITE_META] = site


def _apply_cute_value_coord_meta(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    index_exprs: list[str],
    value_node: object,
) -> list[object]:
    """Address store dims by the stored value's subtile coordinates.

    Dims created by a split view (``x[tile, :].view(..., 2, half)`` feeding
    ``hl.split``) are not owned by a block; their per-thread coordinate lives
    in ``CUTE_DIM_LOCAL_COORD_META``. A full-slice store of such a value would
    otherwise be addressed by an unrelated reduction dim of the same size, so
    substitute the value's coordinate. Returns the subscript to build the
    mask from: a re-addressed dim drops the original slice's mask.
    A narrower source row still needs its own thread mask.

    The value's dims are the trailing dims of the access: ``hl.store`` takes
    a value of fewer dims than its subscript and broadcasts it over the
    leading ones. Only a subscript that ``_cute_load_output_dims`` maps is
    re-addressed, which leaves out every subscript with a tensor index.
    There a view dim whose coordinate varies would be stored at each
    thread's own lane of a full slice; ``view_subtile._memory_op_conflict``
    refuses that store before it gets here. It also refuses an
    ``extra_mask`` with a split-view dim over a full slice that the value
    does not re-address: the mask is read at the view's coordinate, the
    slice at its own lane. A store into a stack tensor takes its address
    from ``StackTensorAddress`` and does not come here: the same check
    refuses a view dim of it on a full slice.
    """
    from .cute_reshape import CUTE_DIM_LOCAL_COORD_META
    from .cute_reshape import _get_block_local_coord
    from .cute_reshape import _get_tile_shape
    from .cute_reshape import _subtile_coord_expr
    from .view_subtile import block_lane
    from .view_subtile import view_lane_conflict

    mask_subscript = list(subscript)
    if not isinstance(value_node, torch.fx.Node):
        return mask_subscript
    meta = value_node.meta.get(CUTE_DIM_LOCAL_COORD_META)
    value = value_node.meta.get("val")
    if (
        not isinstance(meta, (list, tuple))
        or not isinstance(value, torch.Tensor)
        or len(meta) != value.ndim
        or not any(isinstance(info, dict) for info in meta)
    ):
        return mask_subscript
    output_dims = _cute_load_output_dims(state, tensor, subscript, index_exprs)
    if output_dims is None or len(output_dims) < value.ndim:
        return mask_subscript
    # A value of fewer dims than the access (``hl.store`` takes one)
    # broadcasts over the leading dims: its own are the trailing ones.
    value_dims = output_dims[len(output_dims) - value.ndim :]
    from ..generate_ast import GenerateAST

    cg = state.codegen
    assert isinstance(cg, GenerateAST)
    env = CompileEnvironment.current()
    value_shape = _get_tile_shape(value, env, cg.device_function.config)
    positions = [pos for pos, idx in enumerate(subscript) if idx is not None]
    # The tensor dims addressed by a coordinate of the value's dim.
    readdressed: dict[int, int] = {}
    for dim, (info, mapping, extent) in enumerate(
        zip(meta, value_dims, value_shape, strict=True)
    ):
        if not isinstance(info, dict) or mapping is None:
            continue
        tensor_dim, block_id = mapping
        idx = subscript[positions[tensor_dim]]
        if not (isinstance(idx, slice) and idx == slice(None)):
            continue
        size = tensor.shape[tensor_dim]
        if not env.known_equal(size, extent):
            if env.known_equal(extent, 1):
                # The store broadcasts the dim's one element along the slice,
                # as an op would (``view_subtile._unwidened``): every thread
                # holds that element and stores it at its own lane.
                continue
            # The coordinate counts the view dim's elements from the slice's
            # start with no mask: a narrower dim leaves the rest of the slice
            # to every tile at once, a wider one writes past it.
            raise exc.BackendUnsupported(
                "cute",
                f"store of {value_node.name}: its hl.split view dim of {extent} "
                f"elements fills a slice of {size}",
            )
        coord = _subtile_coord_expr(cg, info)
        if coord is None:
            raise exc.BackendUnsupported(
                "cute",
                f"store of {value_node.name}: its hl.split view dim has no lane "
                "coordinate here",
            )
        own_coord = (
            _get_block_local_coord(cg, block_id) if block_id is not None else None
        )
        if own_coord is None:
            index_exprs[tensor_dim] = coord
        else:
            # Keep the slice's tile base, swap in the value's coordinate.
            index_exprs[tensor_dim] = (
                f"({index_exprs[tensor_dim]}) - ({own_coord}) + ({coord})"
            )
        # A split of a 16-column row stores column x % 8. Under a
        # 32-thread launch x=16 holds a masked zero and would overwrite
        # x=0. Keep the source block's mask before the coordinate wraps.
        source = info["block_id"]
        mask_subscript[positions[tensor_dim]] = (
            env.block_sizes[source].var if tile_thread_limits(cg, coord) else 0
        )
        readdressed[tensor_dim] = dim
    # The other dims of the access keep the lane of their own block: none of
    # them, and no two coordinates, may ride one thread axis where a thread
    # would store only the pairs of its own lanes.
    lanes = [
        block_lane(cg, mapping[1])
        for mapping in output_dims
        if mapping is not None
        and mapping[1] is not None
        and mapping[0] not in readdressed
    ]
    conflict = view_lane_conflict(cg, value_node, value, readdressed.values(), lanes)
    if conflict is not None:
        raise exc.BackendUnsupported("cute", f"store of {value_node.name}: {conflict}")
    return mask_subscript


def cute_reindexed_scalar_load_expr(
    cg: GenerateAST,
    load_node: torch.fx.Node,
    flat_index: str,
    *,
    keep_own_mask: bool = True,
) -> ast.AST | None:
    """Re-read ``load_node``'s tile at row-major ``flat_index`` of its tile shape.

    ``hl.split`` uses this to fetch both pair elements of a loaded tile with
    fresh scalar loads (the register-layout equivalent of ``tl.split``) rather
    than exchanging the whole tile through shared memory. Only dims addressed
    by a block index are re-coordinated. The original mask is kept (a thread
    whose own element is out of bounds has its outputs masked too) and, on a
    dim whose tile does not provably span the tensor, the partner's own bound
    check is added so an element past a partial edge tile reads as 0, exactly
    as ``tl.split`` sees the zero-filled tail of a masked tile load.  A load
    with ``extra_mask`` is not re-read: its mask is a per-thread value that
    cannot be re-evaluated at the partner's coordinates, so the partner would
    read raw memory where ``tl.split`` sees a zero.

    Without ``keep_own_mask`` (a store re-reading the element its slot names,
    which has nothing to do with the thread's own element) only the partner's
    bounds gate the read, checked on every dim.
    """
    from .cute_reshape import _coords_from_flat_index
    from .cute_reshape import _get_block_local_coord
    from .cute_reshape import _get_tile_shape

    site = load_node.meta.get(CUTE_SCALAR_LOAD_SITE_META)
    value = load_node.meta.get("val")
    tensor_node = load_node.args[0]
    tensor = (
        tensor_node.meta.get("val") if isinstance(tensor_node, torch.fx.Node) else None
    )
    if (
        not isinstance(site, CuteScalarLoadSite)
        or site.output_dims is None
        or site.has_extra_mask
        or not isinstance(value, torch.Tensor)
        or not isinstance(tensor, torch.Tensor)
    ):
        return None
    env = CompileEnvironment.current()
    shape = _get_tile_shape(value, env, cg.device_function.config)
    flat_var = cg.lift(expr_from_string(flat_index), dce=True, prefix="split_index")
    coords = _coords_from_flat_index(flat_var.id, shape)
    index_exprs = list(site.index_exprs)
    mask_terms = (
        [site.mask_expr] if keep_own_mask and site.mask_expr is not None else []
    )
    flattened: PerThreadFlattenedTileStrategy | None = None
    # block id -> (value dim, tensor dim)
    flattened_dims: dict[int, tuple[int, int]] = {}
    for dim, mapping in enumerate(site.output_dims):
        if mapping is None and shape[dim] != 1 and not keep_own_mask:
            return None
        if shape[dim] == 1 or mapping is None:
            continue
        tensor_dim, block_id = mapping
        if block_id is None:
            return None
        if (strategy := flattened_tile_strategy(cg, block_id)) is not None:
            # No uniform tile base per block there; see below.
            flattened = strategy
            flattened_dims[block_id] = (dim, tensor_dim)
            continue
        own_coord = _get_block_local_coord(cg, block_id)
        if own_coord is None:
            return None
        # The emitted index is ``tile base + this thread's local coordinate``;
        # keep the base and substitute the requested coordinate.
        partner = f"({index_exprs[tensor_dim]}) - ({own_coord}) + ({coords[dim]})"
        index_exprs[tensor_dim] = partner
        dim_size = tensor.size(tensor_dim)
        if not keep_own_mask or not env.known_equal(dim_size, shape[dim]):
            size_expr = (
                str(dim_size)
                if isinstance(dim_size, int)
                else cg.device_function.sympy_expr(dim_size._sympy_())
            )
            mask_terms.append(f"(({partner}) < {size_expr})")
    if flattened is not None:
        # A flattened tile is a range of the flattened iteration space: move
        # the flat position and decode each block's index from it.
        partner_indices = flattened_tile_partner(
            cg,
            flattened,
            {block_id: coords[dim] for block_id, (dim, _) in flattened_dims.items()},
        )
        if partner_indices is None:
            return None
        indices, in_bounds = partner_indices
        for block_id, (_, tensor_dim) in flattened_dims.items():
            index_exprs[tensor_dim] = (
                f"({index_exprs[tensor_dim]}) - ({flattened.index_var(block_id)})"
                f" + ({indices[block_id]})"
            )
        if in_bounds is not None:
            mask_terms.append(f"({in_bounds})")
    load_expr = _cute_scalar_load_expr(
        site.tensor_name,
        index_exprs,
        value.dtype,
        eviction_suffix=site.eviction_suffix,
    )
    return _cute_masked_value_expr(
        load_expr,
        " and ".join(mask_terms) if mask_terms else None,
        dtype=value.dtype,
        zero=_cute_scalar_storage_dtype(value.dtype),
    )


def _cute_load_eviction_slot(
    device_fn: DeviceFunction, node: torch.fx.Node | None
) -> int:
    """Take the next slot in site order, keeping a node's slot when
    lowering it again or after a gather moved it."""
    slots = device_fn.cute_state.load_eviction_slots
    if node is not None:
        node = node.meta.get(CAPTURED_LOAD_META, node)
    if node is not None and node in slots:
        return slots[node]
    slot = device_fn.device_load_index
    device_fn.device_load_index += 1
    if node is not None:
        slots[node] = slot
    return slot


def reserve_load_eviction_slots(cg: GenerateAST) -> None:
    """Number live sites before moving loads out of config order.

    A move can cross a call into another graph. Walk the same graphs in
    the same order as config_memory_op_fact_pairs, after rolling and
    folding branches. Keep slots already taken, including the offset of
    any earlier stage of a fissioned kernel.
    """
    from ..device_ir import memory_op_slots
    from ..device_ir_analysis import _load_needs_eviction_tunable

    df = cg.device_function
    for _, node, _ in memory_op_slots(
        cg.codegen_graphs,
        cg.host_function.device_ir.root_ids,
        unreached=False,
        live_graph_ids=df.tile_strategy._constexpr_live_graph_ids,
    ):
        if node.target is load and _load_needs_eviction_tunable(node):
            _cute_load_eviction_slot(df, node)


_CUTE_MATMUL_TARGETS = frozenset(
    {
        torch.ops.aten.mm.default,
        torch.ops.aten.addmm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.baddbmm.default,
        hl_dot,
        hl_dot_scaled,
    }
)


def reject_reads_of_collective_placeholders(state: CodegenState, what: str) -> None:
    """Refuse an access computed from a load a collective matmul reads itself.

    Such a load (an operand, or a worklist entry its grouped scheduler reads
    from its own tables) stands in as a zero placeholder, so any other
    statement computed from it, a side store of ``worklist[work_id, 3]`` for
    instance, would read 0.
    """
    node = state.fx_node
    handled = state.device_function.cute_state.collective_handled_loads
    if node is None or not handled:
        return
    # A matmul's result is not a read of its operands: stop the walk there.
    matmuls = {
        candidate
        for graph_info in state.codegen.codegen_graphs
        for candidate in graph_info.graph.nodes
        if candidate.target in _CUTE_MATMUL_TARGETS
    }
    inner_outputs = build_inner_outputs_index(state)
    for operand in node.all_input_nodes:
        if reached := handled & reach_matmul_anchors(
            operand,
            target_fx_nodes={*handled, *matmuls},
            inner_outputs_by_graph_id=inner_outputs,
        ):
            raise exc.BackendUnsupported(
                "cute",
                f"{what} reads {min(n.name for n in reached)}, a load the "
                "collective matmul reads itself (only a placeholder here)",
            )


def _cute_load_source_is_never_written(state: CodegenState) -> bool:
    """Whether no write in the kernel can alias this load's source.

    Every store and atomic must be proven disjoint from the source
    (``host_load_is_readonly``).  Inline assembly outside the scalar
    arithmetic envelope could hide a store and declines as well.
    """
    from .register_loads import has_opaque_inline_asm
    from .register_loads import host_load_is_readonly

    env = CompileEnvironment.current()
    graphs = state.codegen.codegen_graphs
    return (
        state.fx_node is not None
        and host_load_is_readonly(state.fx_node, env, graphs)
        and not has_opaque_inline_asm(graphs)
    )


def _cute_load_source_is_readonly(state: CodegenState) -> bool:
    """Whether the source is read-only throughout this grid's execution."""
    from .cutedsl_compat import readonly_packet_load_supported
    from .pdl_ops import pdl_allows_noncoherent_loads

    env = CompileEnvironment.current()
    return (
        readonly_packet_load_supported(
            env.config_spec.target_device_capability, torch.version.cuda
        )
        and pdl_allows_noncoherent_loads(state.config)
        and _cute_load_source_is_never_written(state)
    )


def _cute_load_has_placeholder_value(state: CodegenState) -> bool:
    """Whether a collective matmul makes this load a placeholder.

    The matmul reads its operand loads itself.  Once it has suppressed the
    root lane loops, the rest of the tile body runs once per thread: a load
    with a scalar result (``w[0]``, ``w[tile.id]``) is uniform across the tile
    and is lowered, but a per-element load has no lane coordinates to read.
    It may only feed the matmul's fused epilogue, which re-reads it per
    accumulator element; anything else is refused.
    """
    node = state.fx_node
    if node is None:
        return False
    cute_state = state.device_function.cute_state
    if cute_state.is_collective_handled_load(node):
        return True
    reject_reads_of_collective_placeholders(state, f"{node.name}'s index")
    if not cute_state.lanes.suppress_root_lane_loops:
        return False
    val = node.meta["val"]
    if isinstance(val, torch.Tensor) and val.ndim == 0:
        return False
    if _cute_value_reaches_beyond_matmul_epilogue(
        node,
        graphs=state.codegen.codegen_graphs,
        depends_on_matmul=lambda value: bool(
            reach_tcgen05_matmul_anchors(state, value)
        ),
        is_output_store=lambda store_node: (
            _tcgen05_output_store_anchor(state, store_node) is not None
        ),
    ):
        raise exc.BackendUnsupported(
            "cute",
            f"{node.name} reads per-element tile coordinates beside a "
            "collective matmul, which runs the rest of the tile body once per "
            "thread; only the matmul's fused epilogue can consume such a load",
        )
    return True


def tcgen05_aux_only_store_anchor(
    state: CodegenState, store_node: torch.fx.Node
) -> torch.fx.Node | None:
    """The tcgen05 matmul whose epilogue stores ``store_node``, a store of
    epilogue inputs alone (``aux_tensor.tcgen05_aux_only_epilogue_stores``,
    which put it in the matmul's ``output_stores``), or ``None``."""
    anchor = _tcgen05_output_store_anchor(state, store_node)
    value = store_node.args[2] if len(store_node.args) > 2 else None
    if (
        anchor is None
        or not isinstance(value, torch.fx.Node)
        or reach_tcgen05_matmul_anchors(state, value)
    ):
        return None
    return anchor


def _tcgen05_output_store_anchor(
    state: CodegenState, store_node: torch.fx.Node
) -> torch.fx.Node | None:
    """The registered tcgen05 matmul whose ``output_stores`` hold
    ``store_node``, or ``None``."""
    tcgen05 = state.device_function.cute_state.tcgen05
    for anchor, result_var in tcgen05.matmul_fx_node_result_vars.items():
        store_value = tcgen05.store_values.get(result_var)
        if store_value is not None and store_node in (store_value.output_stores or ()):
            return anchor
    return None


def _cute_value_reaches_beyond_matmul_epilogue(
    node: torch.fx.Node,
    *,
    graphs: Sequence[GraphInfo],
    depends_on_matmul: Callable[[torch.fx.Node], bool],
    is_output_store: Callable[[torch.fx.Node], bool],
) -> bool:
    """Whether a value computed from ``node`` reaches anything but the value
    of a store or atomic whose value depends on a collective matmul
    (``depends_on_matmul``), or of a store of epilogue inputs alone that the
    matmul's epilogue stores (``is_output_store``;
    ``tcgen05_aux_only_store_anchor``): another store or atomic, an address,
    a call kept for its effect, control flow or a graph output.

    Code generation asks it of a load beside a collective matmul, by the
    matmuls it has registered and their stores
    (``_cute_load_has_placeholder_value``).  The grouped worklist's plan asks
    it of the same loads at bind time, by the product it found and the store
    its proof matched (``cute_mma._per_element_statement_beside_the_product``)."""
    seen: set[torch.fx.Node] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        for user in current.users:
            if user.target in (
                torch.ops.aten.sym_size.int,
                torch.ops.aten.sym_stride.int,
            ):
                # Querying a tile's static metadata never reads its elements.
                continue
            if user.target is _tracing_ops._while_loop:
                # device_ir imports Config while the backend registers its lowerings.
                from ..device_ir import control_flow_child_graph_ids

                # A while captures invariant values as well as loop-carried
                # state. Follow this value into its condition and body; a
                # capture consumed only by a prefetch does not escape.
                args = user.args[2]
                assert isinstance(args, (list, tuple))
                for graph_id in control_flow_child_graph_ids(user):
                    assert isinstance(graph_id, int)
                    child = next(
                        info.graph for info in graphs if info.graph_id == graph_id
                    )
                    placeholders = child.find_nodes(op="placeholder")
                    stack.extend(
                        p
                        for arg, p in zip(args, placeholders, strict=False)
                        if arg is current
                    )
                continue
            if user.target is store or user.target in ATOMIC_OPS:
                addressing: list[torch.fx.Node] = []
                map_arg((user.args[:2], user.args[3:]), addressing.append)
                if current in addressing or (
                    not depends_on_matmul(cast("torch.fx.Node", user.args[2]))
                    and not is_output_store(user)
                ):
                    return True
                continue
            if (
                user.op != "call_function"
                or _tracing_ops.is_for_loop_target(user.target)
                or user.target is _tracing_ops._if
                or (
                    isinstance(user.target, torch._ops.OpOverload)
                    and user.target._schema.is_mutable
                )
                or (
                    user.target not in (_tracing_ops._phi, prefetch)
                    and is_impure_node(user, impure_random=False)
                )
            ):
                return True
            if user not in seen:
                seen.add(user)
                stack.append(user)
    return False


def _cute_raw_barrier_hoist_loop(
    state: CodegenState,
    flushed: tuple[torch.Tensor | None, ...],
) -> DeviceLoopState | None:
    """When a read-after-write CTA barrier sits directly inside a non-reduction
    device loop (``ForLoopGraphInfo``, excluding ``ReductionLoopGraphInfo``)
    that writes nothing aliasing ``flushed``, return that loop so the barrier
    can be hoisted into ``outer_prefix`` (once before the loop) instead of
    running inside the loop's lane body on every iteration.

    Rolled reduction sweeps (``ReductionLoopGraphInfo``) are excluded: their
    workspace reloads pair with ``fuse_two_pass_loads`` /
    ``cute_scratch_forwarding``, which forwards a first sweep's packet store
    into a later sweep's per-lane scalar loads before ``drop_scratch_stores``
    removes the workspace.  Hoisting the barrier out of the rolled sweep turns
    the workspace reload into a packet load and bypasses scratch forwarding.
    """
    from ..device_function import tensor_pairs_with_proven_disjoint_storage
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import ReductionLoopGraphInfo
    from ..host_function import HostFunction
    from ..loop_dependency_checker import _THROUGH_POINTERS
    from ..loop_dependency_checker import graph_accesses
    from ..tile_strategy import DeviceLoopState

    if state.fx_node is None or not flushed:
        return None
    graphs = state.codegen.codegen_graphs
    loop_info = next(
        (
            info
            for info in graphs
            if isinstance(info, ForLoopGraphInfo)
            and not isinstance(info, ReductionLoopGraphInfo)
            and info.graph is state.fx_node.graph
        ),
        None,
    )
    if loop_info is None or not loop_info.block_ids:
        return None
    active = state.codegen.active_device_loops.get(loop_info.block_ids[0])
    if not active:
        return None
    device_loop = active[-1]
    if not isinstance(device_loop, DeviceLoopState) or list(
        device_loop.block_ids
    ) != list(loop_info.block_ids):
        return None
    writes_tensors: dict[int, torch.Tensor] = {}
    writes = graph_accesses(
        graphs, loop_info.graph_id, atomics=True, tensors=writes_tensors
    ).writes()
    written_tensors: list[torch.Tensor] = []
    for storage_id in writes.storages():
        if storage_id == _THROUGH_POINTERS or storage_id not in writes_tensors:
            return None
        written_tensors.append(writes_tensors[storage_id])
    loaded = state.proxy_arg(0)
    flushed_tensors = [tensor for tensor in flushed if isinstance(tensor, torch.Tensor)]
    if isinstance(loaded, torch.Tensor) and all(
        loaded is not t for t in flushed_tensors
    ):
        flushed_tensors.append(loaded)
    if not flushed_tensors:
        return None
    if written_tensors:
        # Written tensors in the loop may not have been visited by codegen yet,
        # so calling ``tensor_arg(t)`` here would register them out of order;
        # synthetic keys check the bound runtime disjointness facts without
        # mutating ``device_function.arguments``.
        tensors_by_name: dict[str, torch.Tensor] = {}
        fnames: list[str] = []
        for idx, t in enumerate(flushed_tensors):
            k = f"_f{idx}"
            tensors_by_name[k] = t
            fnames.append(k)
        wnames: list[str] = []
        for idx, t in enumerate(written_tensors):
            k = f"_w{idx}"
            tensors_by_name[k] = t
            wnames.append(k)
        disjoint = tensor_pairs_with_proven_disjoint_storage(
            CompileEnvironment.current(),
            tensors_by_name,
            views_of=HostFunction.current().device_ir,
        )
        for wn in wnames:
            for fn in fnames:
                if frozenset((wn, fn)) not in disjoint:
                    return None
    return device_loop


@_decorators.codegen(load, "cute")
def _(state: CodegenState) -> object:
    # A store that may reach this load, earlier in the same loop body or in an
    # earlier iteration, or through device pointers, is a cross-thread
    # read-after-write on global memory; emit a CTA barrier so the store is
    # visible before the read.  Marked loads sit in
    # uniform control flow (mark_intra_loop_raw_barriers skips divergent
    # branches for cute, and loops that threads run a different number of
    # times, ``cute/loop_lengths.py``; masks are ternary expressions), so the
    # convergent barrier is legal here.
    from ..loop_dependency_checker import INTRA_LOOP_RAW_BARRIER_FLUSHES_META
    from ..loop_dependency_checker import INTRA_LOOP_RAW_BARRIER_META

    if state.fx_node is not None and CUTE_GATHER_INDEX_BARRIER in state.fx_node.meta:
        from .lane_loops.placement import ATOMIC_SWEEP_LANES

        # The barrier orders a store through another argument. It must
        # remain here even if the index itself is otherwise read-only.
        barrier = statement_from_string("cute.arch.sync_threads()")
        if lanes := state.fx_node.meta[CUTE_GATHER_INDEX_BARRIER]:
            setattr(barrier, ATOMIC_SWEEP_LANES, lanes)
        state.add_statement(barrier)
    elif state.fx_node is not None and state.fx_node.meta.get(
        INTRA_LOOP_RAW_BARRIER_META
    ):
        barrier = statement_from_string("cute.arch.sync_threads()")
        loaded = state.proxy_arg(0)
        flushed = state.fx_node.meta[INTRA_LOOP_RAW_BARRIER_FLUSHES_META]
        flushed_names: frozenset[str] | None = None
        if isinstance(loaded, torch.Tensor) and not any(
            tensor is None for tensor in flushed
        ):
            # The tensor whose stores it orders
            # (``HELION_RAW_BARRIER_TENSORS_ATTR``); one that flushes a store
            # through device pointers orders stores no tensor names.
            flushed_names = frozenset({state.device_function.tensor_arg(loaded).name})
            setattr(
                barrier,
                HELION_RAW_BARRIER_TENSORS_ATTR,
                flushed_names,
            )
        hoist_target = (
            _cute_raw_barrier_hoist_loop(state, flushed)
            if flushed_names is not None
            else None
        )
        if hoist_target is not None:
            assert flushed_names is not None
            existing_barrier = next(
                (
                    stmt
                    for stmt in hoist_target.outer_prefix
                    if getattr(stmt, HELION_RAW_BARRIER_TENSORS_ATTR, None) is not None
                ),
                None,
            )
            if existing_barrier is not None:
                prior_flushed = getattr(
                    existing_barrier, HELION_RAW_BARRIER_TENSORS_ATTR
                )
                setattr(
                    existing_barrier,
                    HELION_RAW_BARRIER_TENSORS_ATTR,
                    prior_flushed | flushed_names,
                )
            else:
                hoist_target.outer_prefix.insert(0, barrier)
        else:
            state.add_statement(barrier)

    if state.fx_node is not None and any(
        user.target is torch.ops.aten.gather.default and user.args[0] is state.fx_node
        for user in state.fx_node.users
    ):
        # Remember the load's position. The gather computes the selected
        # coordinates, including the masks of the dimensions it leaves alone.
        body = state.codegen.statements_stack[-1]
        cute_codegen_state(state.codegen).gather_sites[state.fx_node] = (
            body,
            tuple(body),
        )

    # Every load without an explicit eviction policy owns a
    # load_eviction_policies slot (``_load_needs_eviction_tunable``), whichever
    # form below lowers it: take it before the early returns, as the Triton
    # lowering does, so the later loads keep their slots.
    explicit_policy = state.ast_args[3] if len(state.ast_args) > 3 else None
    eviction_slot = (
        _cute_load_eviction_slot(state.device_function, state.fx_node)
        if explicit_policy is None and state.codegen.on_device
        else None
    )
    if state.fx_node is not None and not state.fx_node.users:
        # A load nothing reads: the full slice that names a reduction dim
        # (``rdim = x[:].size(0)``), whose size the device IR takes.  A
        # rolled row's loop graph leaves it out, but a persistent row runs
        # the graph as traced, where the load's value would stand as a bare
        # call, which the lane split cannot tell from a write
        # (``_validated_owner_store``).  It reads memory only, so nothing
        # more is emitted; its slot above keeps the later loads' slots, and
        # its barrier above stays: the barrier walk
        # (``_IntraLoopRawBarrierMarker``) gave it the pending stores, and
        # the accesses after it take none of their own.
        return None

    state = resolve_tensor_index_args(state)
    tensor = state.proxy_arg(0)
    subscript = state.proxy_arg(1)
    assert isinstance(subscript, (list, tuple))
    ast_subscript = state.ast_args[1]
    assert isinstance(ast_subscript, (list, tuple))
    extra_mask = state.ast_args[2]
    assert isinstance(extra_mask, (type(None), ast.AST))
    if isinstance(tensor, torch.Tensor):
        extra_mask = codegen_cute_load_mask_rebound(
            state, tensor, subscript, extra_mask
        )
    elif isinstance(tensor, tuple):
        # A stack tensor load ANDs the mask through _cute_stack_tensor_mask_expr
        # over the pointer table's dims and tensor_like[subscript].
        stack_tensor_like, stack_dev_ptrs = tensor
        check_memory_mask_rebound(
            state,
            stack_tensor_like,
            subscript,
            state.proxy_arg(2),
            mask_index=2,
            what="stack tensor load",
            leading_sizes=stack_dev_ptrs.shape,
        )

    member = tensor[0] if isinstance(tensor, tuple) else tensor
    raw_bool = (
        isinstance(member, torch.Tensor)
        and member.dtype is torch.bool
        and state.fx_node is not None
        and _needs_bool_byte(state.fx_node)
    )
    if isinstance(tensor, tuple):
        address = StackTensorAddress.from_site(
            state,
            tensor,
            subscript,
            ast_subscript,
            extra_mask,
            for_store=False,
            raw_bool=raw_bool,
        )
        read = f"({ast.unparse(address.pointer)}).load()"
        if raw_bool:
            return _load_bool_byte(state, f"cutlass.Uint8({read})", address.mask)
        restored = cute_unsigned_read("{value}", tensor[0].dtype)
        if (
            restored == "{value}"
            or cute_env_state(CompileEnvironment.current()).uses_unsigned_member_values
        ):
            # Restore the declared unsigned type before the masked zero
            # joins the read, and before a raw selection such as hl.join.
            return _cute_masked_value_expr(
                cute_unsigned_read(read, tensor[0].dtype),
                address.mask,
                dtype=tensor[0].dtype,
                zero=address.target_dtype,
            )
        # The DSL reads an unsigned element as the signed integer of its
        # width: the masked zero joins the read in that type, and the
        # selected value takes the element's type, so the load stays an arm
        # of the select.
        signed = restored.removesuffix("({value})").replace("Uint", "Int")
        masked = _cute_masked_value_expr(
            read, address.mask, dtype=tensor[0].dtype, zero=signed
        )
        return expr_from_string(restored, value=masked)
    if not isinstance(tensor, torch.Tensor):
        raise exc.BackendUnsupported("cute", f"load tensor type: {type(tensor)}")

    if state.fx_node is not None and is_tile_index_load(state.fx_node):
        env = CompileEnvironment.current()
        block_id = env.get_block_id(tensor.size(0))
        if block_id is None:
            raise exc.BackendUnsupported("cute", "tile_index load block id")
        index_var = _cute_active_index_var(state, block_id)
        if index_var is None:
            raise exc.BackendUnsupported("cute", "inactive tile_index load")
        for idx in subscript:
            if idx is None or idx == slice(None):
                continue
            raise exc.BackendUnsupported(
                "cute", f"tile_index load index type: {type(idx)}"
            )
        if extra_mask is not None:
            assert isinstance(extra_mask, ast.AST)
            # Match the active index's width, which can exceed the
            # tensor's traced dtype. The index variable has no effects.
            return expr_from_string(
                f"({index_var} if {{mask}} else {index_var} * 0)", mask=extra_mask
            )
        return expr_from_string(index_var)

    if _cute_load_has_placeholder_value(state):
        zero = CompileEnvironment.current().backend.dtype_str(tensor.dtype)
        return expr_from_string(f"{zero}(0)")

    packed_affine_lhs = _maybe_codegen_cute_packed_affine_lhs_load(
        state, tensor, subscript, extra_mask
    )
    if packed_affine_lhs is not None:
        if state.device_function.cute_state.split_store_owners:
            raise exc.BackendUnsupported(
                "cute", "compressed split requires a scalar affine LHS load"
            )
        return packed_affine_lhs

    packed_rhs_load = _maybe_codegen_cute_packed_rhs_load(
        state, tensor, subscript, extra_mask
    )
    if packed_rhs_load is not None:
        if state.device_function.cute_state.split_store_owners:
            raise exc.BackendUnsupported(
                "cute", "compressed split requires a scalar RHS load"
            )
        return packed_rhs_load

    if _is_cute_affine_range_load_for_store(state, subscript, ast_subscript):
        zero = _cute_scalar_storage_dtype(tensor.dtype)
        return expr_from_string(f"{zero}(0)")
    if _is_cute_strided_slice_load_for_store(state, tensor, subscript):
        zero = _cute_scalar_storage_dtype(tensor.dtype)
        return expr_from_string(f"{zero}(0)")

    site = _load_access_site(state, tensor, subscript, ast_subscript, extra_mask)
    reloaded = _cute_reloaded_stores(state, tensor, site.tensor_name, site.index_exprs)
    # Autotunable per-load-site cache hint, applied to the ``cute.arch.load``
    # forms (vectorized, and scalar when a hint is set).  "first"/"last" are
    # L1 eviction priorities; "streaming" is the ``ld.global.cs`` cache
    # operator (evict-first at both L1 and L2 — single-use streaming reads
    # stop displacing useful L2 lines).  Same site-order indexing scheme as
    # the Triton backend: a scalar policy applies to every load, and an
    # explicit ``hl.load(eviction_policy=...)`` (Triton's ``evict_*`` L1
    # priority spelling, which ``cute.arch.load`` shares) wins over the tunable
    # and owns no tunable slot.
    cache_policy = CachePolicy.NONE
    if state.codegen.on_device:
        if explicit_policy is not None:
            assert isinstance(explicit_policy, str)
            cache_policy = CachePolicy.explicit(explicit_policy)
        else:
            assert eviction_slot is not None
            policies = state.config.load_eviction_policies
            if isinstance(policies, str):
                policy = policies
            else:
                policy = (
                    policies[eviction_slot] if eviction_slot < len(policies) else ""
                )
            if policy == "nc_l2_first" and not _cute_load_source_is_readonly(state):
                policy = ""
            # Inline-PTX L2 hints apply to aligned packets of 16, 8 and
            # 4 bytes (32 under ``cute_wide_packet_hints``).
            cache_policy = CachePolicy.tunable(policy)
        # A 2-byte element load cannot carry the hint itself: the passes that
        # merge such loads into packets read it here.
        record_element_packet_policy(
            state.device_function.cute_state.element_packet_policies,
            site.tensor_name,
            tensor.dtype,
            cache_policy,
        )
    eviction_suffix = cache_policy.suffix
    element_hints = state.device_function.cute_state.element_load_hints
    if explicit_policy is not None:
        # A policy the kernel spells out is its load's alone and no slot's.
        # Where that load stays a plain load (a 2-byte element), the final
        # pass cannot tell it from the tensor's other loads, so the tensor
        # takes no hint, whichever of its loads is lowered first.
        if spelled_hint_excludes_element_hints(
            tensor.dtype, narrow_elements=state.config.cute_narrow_load_hints
        ):
            element_hints[site.tensor_name] = None
    elif (
        element_hint := element_load_hint(
            tensor.dtype,
            cache_policy,
            l2_elements=state.config.cute_scalar_load_hints,
            narrow_elements=state.config.cute_narrow_load_hints,
        )
    ) is not None:
        # The tensor's element loads that stay plain take the policy after
        # every pass has run (``hint_element_loads``): the first slot of the
        # tensor that names one decides. A gather can lower a later
        # slot first. An explicit exclusion above still wins.
        assert eviction_slot is not None
        hint_slots = state.device_function.cute_state.element_load_hint_slots
        name = site.tensor_name
        if name not in element_hints or (
            element_hints[name] is not None and eviction_slot < hint_slots[name]
        ):
            hint_slots[name] = eviction_slot
            element_hints[name] = (
                _cute_scalar_storage_dtype(tensor.dtype),
                element_hint,
            )
    if state.fx_node is not None:
        _record_cute_scalar_load_site(
            state,
            tensor,
            subscript,
            site.tensor_name,
            site.index_exprs,
            site.mask_expr,
            extra_mask,
            eviction_suffix,
        )
    if raw_bool:
        read = _cute_scalar_load_expr(
            site.tensor_name,
            site.index_exprs,
            torch.uint8,
            eviction_suffix=eviction_suffix,
        )
        return _load_bool_byte(state, read, site.mask_expr)

    load_expr: str | None = None
    load_placeholders: dict[str, ast.AST] = {}
    # The finished value of a packet load that needs no masked-lane select.
    value_expr: ast.AST | None = None
    branch_vec_candidate: tuple[int, int] | None = None
    vec_ctx = _cute_vector_load_ctx(
        state,
        tensor,
        subscript,
        site.index_exprs,
        extra_mask,
        allow_gathered_index=True,
        allow_flat_rows=True,
    )
    # Mask terms other than the lane mask that predicate the whole packet of a
    # ``tile_unroll`` site (see below); None when the mask is lane-only.
    uniform_mask: str | None = None
    if vec_ctx is not None and not _cute_vector_load_mask_is_lane_only(
        site.mask_expr, _cute_active_mask_var(state, vec_ctx.block_id)
    ):
        from ..reduction_strategy import LoopedReductionStrategy
        from ..reduction_strategy import PersistentReductionStrategy

        vec_width, vec_block_id = vec_ctx.vec_width, vec_ctx.block_id
        vec_mode = vec_ctx.mode
        strategy = _cute_lane_strategy(state, vec_block_id)
        if vec_mode == "tile_unroll":
            context = lane_context(state, vec_block_id)
            assert context is not None
            # An outer tile mask or the bound of a gathered coordinate is
            # uniform across the V lanes when it only reads values available
            # above the constexpr V-loop.  Such a site keeps its packet: the
            # terms select a safe anchor pointer for the whole load (see
            # ``_cute_register_tile_unroll_vec_hoist``) while the per-element
            # gate below still zeroes the masked values.  Anything else stays
            # behind its scalar predicate.
            assert site.mask_expr is not None
            uniform_mask = _cute_vector_load_non_lane_mask(
                site.mask_expr, _cute_active_mask_var(state, vec_block_id)
            )
            scope = _cute_tile_unroll_vloop_scope(state, strategy, vec_block_id, tensor)
            if (
                uniform_mask is None
                or scope is None
                or _cute_tile_unroll_uniform_definitions(
                    scope,
                    site.index_exprs,
                    context.lane_axis(site.index_exprs),
                    uniform_mask,
                    across_stores=_cute_address_is_traced(
                        CompileEnvironment.current(), tensor
                    ),
                )
                is None
            ):
                uniform_mask = None
                vec_ctx = None
        elif (
            vec_mode == "unroll"
            and isinstance(strategy, LoopedReductionStrategy)
            and (
                _cute_looped_vec_mask_is_uniform(
                    strategy, site.mask_expr, _cute_active_mask_var(state, vec_block_id)
                )
                or _cute_looped_unroll_uniform_definitions(
                    state,
                    strategy,
                    site.index_exprs,
                    site.mask_expr,
                    lane_axis_pos=vec_ctx.lane_axis_pos,
                    loaded=site.tensor_name,
                    tensor=tensor,
                )
                is not None
            )
        ):
            # The outer terms (a row mask) are defined above the lane body, so
            # the rolled hoist folds them into its packet guard.
            pass
        else:
            if (
                vec_mode == "unroll"
                and isinstance(strategy, PersistentReductionStrategy)
                and _persistent_vec_is_exact_aligned(
                    state, strategy, site.index_exprs, tensor, vec_width
                )
            ):
                # A resolved tensor-index mask can protect an outer row/gather
                # as well as the lane. Keep it on the scalar marker: the late
                # local pass proves whole-fragment validity and a safe inactive
                # pointer before placing the vector transaction inside its
                # legal scope.
                branch_vec_candidate = (vec_block_id, vec_width)
            vec_ctx = None
    if vec_ctx is not None:
        vec_width = vec_ctx.vec_width
        vec_block_id = vec_ctx.block_id
        vec_mode = vec_ctx.mode
        flat_rows = vec_ctx.flat_rows
        flat_inner_base = vec_ctx.flat_inner_base
        rolled_lane_axis_pos = vec_ctx.lane_axis_pos
        from ..reduction_strategy import LoopedReductionStrategy
        from ..reduction_strategy import PersistentReductionStrategy

        strategy = _cute_lane_strategy(state, vec_block_id)
        if vec_mode == "unroll":
            # Register (or reuse) a hoisted U16 vec load for this (tensor,
            # base_index) pair, then return ``hoist_var[vi].bitcast(dtype)``
            # so the existing scalar pipeline sees a scalar of the original
            # dtype.
            assert isinstance(
                strategy,
                (LoopedReductionStrategy, PersistentReductionStrategy),
            )
            hoisted = _cute_register_unroll_vec_hoist(
                state,
                strategy,
                tensor,
                site.tensor_name,
                site.index_exprs,
                vec_width,
                mask_expr=site.mask_expr,
                eviction_suffix=eviction_suffix,
                lane_axis_pos=rolled_lane_axis_pos,
                reloaded=reloaded,
            )
            load_expr = None if hoisted is None else hoisted[0]
            # A persistent vec wrapper cannot hoist an address component
            # produced by its own root body. ``None`` keeps that site scalar
            # until the late branch-local vectorizer can place it legally.
            if (
                hoisted is None
                and isinstance(strategy, PersistentReductionStrategy)
                and _persistent_vec_is_exact_aligned(
                    state, strategy, site.index_exprs, tensor, vec_width
                )
            ):
                branch_vec_candidate = (vec_block_id, vec_width)
            elif hoisted is not None and hoisted[2]:
                value_expr = expr_from_string(hoisted[0])
            elif hoisted is not None and _cute_reduction_packet_fill_is_dead(
                state, strategy, tensor, subscript, site.mask_expr, extra_mask
            ):
                # Every consumer masks the lanes the packet's guard turns
                # off: the packet lane is the load's whole value, and the
                # packet one whose masked-off lanes hold the anchor's bytes
                # (whatever the extract's form: a carrier lane, or a byte
                # shifted out of a packed integer).
                value_expr = expr_from_string(hoisted[0])
                state.device_function.cute_state.lanes.unselected_packets.update(
                    hoisted[1]
                )
        else:
            assert vec_mode == "tile_unroll"
            # Same hoist protocol as ``LoopedReductionStrategy``'s
            # ``unroll`` mode but for ``PerThreadNDTileStrategy`` lane loops.
            from ..tile_strategy import DeviceGridState
            from ..tile_strategy import PerThreadFlattenedTileStrategy
            from ..tile_strategy import PerThreadNDTileStrategy

            assert isinstance(
                strategy, (PerThreadNDTileStrategy, PerThreadFlattenedTileStrategy)
            )
            context = lane_context(state, vec_block_id)
            assert context is not None
            lane_axis_pos = context.lane_axis(site.index_exprs)
            # The hoist may be emitted when the root body is wrapped; record a
            # signed-byte packet against the load's original lowering site.
            load_site = None
            if tensor.dtype is torch.int8:
                from .signed_bitfield import signed_byte_site

                load_site = signed_byte_site(state)
            # Coordinates and mask terms this packet needs but the V-loop body
            # defines (a gathered row index and its bound) are relocated above
            # the V-loop when the packet is emitted, so they run once per
            # packet and the hoist can read them; a shifted lane coordinate
            # and mask terms on the per-element index are re-expressed at the
            # lane base.  Sites whose coordinates are already available and
            # whose mask is lane-only need no relocation and keep their
            # existing lowering untouched.
            needs_hoist_plan = (
                flat_inner_base is not None
                or uniform_mask is not None
                or site.index_exprs[lane_axis_pos]
                != _cute_active_index_var(state, vec_block_id)
                or not _cute_tile_unroll_scope_safe(
                    state, context, site.index_exprs, lane_axis_pos
                )
            )
            # The memory-effect gate in ``emit_tile_load`` reads the V-loop
            # body whether or not the packet needs a relocation plan.
            vloop_scope = _cute_tile_unroll_vloop_scope(
                state, strategy, vec_block_id, tensor
            )
            relocation_scope = vloop_scope if needs_hoist_plan else None
            # A grid emits the packet once its root body is wrapped; the
            # scalar placeholder then marks where this load sits in that body.
            deferred_site = isinstance(
                state.codegen.active_device_loops[vec_block_id][-1], DeviceGridState
            )
            scalar_load = expr_from_string(
                _cute_scalar_load_expr(
                    site.tensor_name,
                    site.index_exprs,
                    tensor.dtype,
                    eviction_suffix=eviction_suffix,
                )
            )

            # A packet lane the load masks off is a lane no store writes when
            # the value reaches only stores of the same tiles
            # (``store_only_loads``): the packet then goes without the
            # per-lane select.  A scalar load keeps it, since there the
            # select is what keeps a masked-off thread from reading.
            fill_is_dead = site.mask_expr is not None and load_fill_is_dead(
                state.fx_node
            )
            # A packet whose fill is observed loads predicated where
            # ``_cute_tile_packet_loads_predicated`` says so: its mask is
            # uniform across the lanes of the packet (the tile's extent, its
            # start and the per-thread span are multiples of V,
            # ``_cute_vector_load_ctx``; every other term was proven uniform
            # above), so the packet guard is each lane's mask and the zeros
            # the predicated load leaves are the lanes' fill (+0.0 and
            # integer 0 are all-zero bits).
            predicated = (
                site.mask_expr is not None
                and _cute_tile_packet_loads_predicated(state, tensor, vec_width)
            )
            # The packet lane replaces the whole masked value.
            whole_value = fill_is_dead or predicated

            def emit_tile_load() -> ast.AST | None:
                # The packet reads before every statement of the V-loop body,
                # so a store, atomic or barrier that precedes this load in the
                # body must be proven not to touch this tensor.
                preceding = (
                    _cute_tile_unroll_preceding_statements(
                        vloop_scope.body, scalar_load if deferred_site else None
                    )
                    if vloop_scope is not None
                    else None
                )
                if preceding is None or not _cute_tile_unroll_hoist_allowed(
                    state, context, preceding, site.tensor_name
                ):
                    return None
                packet_mask = uniform_mask
                lane_base_expr = None
                packet_exprs = site.index_exprs
                rows_at_lane_base = False
                if needs_hoist_plan:
                    if relocation_scope is None:
                        return None
                    plan = _cute_tile_unroll_uniform_definitions(
                        relocation_scope,
                        site.index_exprs,
                        lane_axis_pos,
                        uniform_mask,
                        preceding,
                        across_stores=_cute_address_is_traced(
                            CompileEnvironment.current(), tensor
                        ),
                    )
                    if plan is None:
                        # The body changed since admission; keep the scalar load.
                        return None
                    _cute_relocate_above_vloop(relocation_scope, plan.moved)
                    if not deferred_site:
                        context.relocated.extend(plan.moved)
                    packet_mask = plan.uniform_mask
                    lane_base_expr = plan.lane_base_expr or flat_inner_base
                    packet_exprs = plan.index_exprs
                    rows_at_lane_base = plan.rows_at_lane_base or (
                        flat_inner_base is not None
                    )
                extract, zero_filled = _cute_register_tile_unroll_vec_hoist(
                    state,
                    context,
                    strategy,
                    tensor,
                    site.tensor_name,
                    packet_exprs,
                    vec_width,
                    eviction_suffix=eviction_suffix,
                    lane_axis_pos=lane_axis_pos,
                    mask_expr=site.mask_expr,
                    signed_byte_site=load_site,
                    uniform_mask=packet_mask,
                    lane_base_expr=lane_base_expr,
                    rows_at_lane_base=rows_at_lane_base,
                    flat_rows=flat_rows,
                    predicated=predicated,
                )
                vector_load = expr_from_string(extract)
                if not whole_value:
                    return vector_load
                # The packet lane is the load's whole value, so it still
                # takes the rest of ``_cute_masked_value_expr``: a bool byte
                # is compared against zero, as in every other bool load.  A
                # packet meant to load predicated that has no guard of its
                # own (every thread's packet is in bounds) keeps the select.
                return _cute_masked_value_expr(
                    "{tile_vector_load}",
                    None if fill_is_dead or zero_filled else site.mask_expr,
                    dtype=tensor.dtype,
                    zero=_cute_scalar_storage_dtype(tensor.dtype),
                    tile_vector_load=vector_load,
                )

            deferred: ast.AST = scalar_load
            if whole_value:
                # The scalar fallback keeps its select.
                deferred = _cute_masked_value_expr(
                    "{tile_vector_load}",
                    site.mask_expr,
                    dtype=tensor.dtype,
                    zero=_cute_scalar_storage_dtype(tensor.dtype),
                    tile_vector_load=scalar_load,
                )
            if _cute_defer_grid_vector_op(state, context, deferred, emit_tile_load):
                if whole_value:
                    value_expr = deferred
                else:
                    load_placeholders["tile_vector_load"] = scalar_load
                    load_expr = "{tile_vector_load}"
                # Should the grid keep the scalar load (one nested in a lane
                # loop of another axis), the sinking pass may still widen it.
                _cute_record_sinkable_scalar_load(
                    state,
                    tensor,
                    subscript,
                    site.index_exprs,
                    site.tensor_name,
                    eviction_suffix,
                )
            else:
                vector_load = emit_tile_load()
                if vector_load is not None:
                    if whole_value:
                        value_expr = vector_load
                    else:
                        load_expr = ast.unparse(vector_load)
    if value_expr is not None:
        assert isinstance(value_expr, ast.expr)
        _cute_tag_access_regions(value_expr, site.tensor_name, site.regions)
        return value_expr
    if load_expr is None:
        flat_gather = _cute_flat_gather_sink_pointer(
            state, tensor, subscript, site.index_exprs, site.tensor_name
        )
        through_graphs = flat_gather is None
        if through_graphs:
            flat_gather = _cute_flat_gather_sink_pointer(
                *(state, tensor, subscript, site.index_exprs, site.tensor_name),
                graphs=state.codegen.codegen_graphs,
            )
        if flat_gather is not None:
            from .device_state import CuteVloopLoadFact

            pointer, wrapper, whole_chunks = flat_gather
            # The knob respelled the address: should the sink widen nothing
            # after all, the kernel is regenerated with it off
            # (``VloopSinkNotApplied``), so the knob alone never changes the
            # code and a config that sinks nothing is its knob-off twin.
            state.device_function.cute_state.lanes.vloop_sink_shaped_code = True
            state.device_function.cute_state.lanes.vloop_sink_shaped_lanes.add(
                wrapper.vec_lane_var
            )
            load_expr = _cute_scalar_load_through_pointer(
                pointer, tensor.dtype, eviction_suffix
            )
            state.device_function.cute_state.lanes.vloop_sink_loads[pointer] = (
                CuteVloopLoadFact(
                    vec_lane_var=wrapper.vec_lane_var,
                    tensor_name=site.tensor_name,
                    vec_width=wrapper.vec_width,
                    dtype=tensor.dtype,
                    eviction_suffix=eviction_suffix,
                    whole_chunks_in_tensor=whole_chunks,
                    through_graphs=through_graphs,
                )
            )
        else:
            load_expr = _cute_scalar_load_expr(
                site.tensor_name,
                site.index_exprs,
                tensor.dtype,
                eviction_suffix=eviction_suffix,
            )
            _cute_record_sinkable_scalar_load(
                state,
                tensor,
                subscript,
                site.index_exprs,
                site.tensor_name,
                eviction_suffix,
            )
    zero = _cute_scalar_storage_dtype(tensor.dtype)
    if tensor.dtype is torch.bool:
        # A bool load is not sortable and carries no access site.regions.
        # It is a branch-vec candidate in a persistent vector row under
        # ``cute_bool_byte_packets`` only (``_cute_vector_load_ctx``): the
        # marker keeps the compare against zero around the byte.
        value = _cute_masked_value_expr(
            load_expr,
            site.mask_expr,
            dtype=tensor.dtype,
            zero=zero,
            **load_placeholders,
        )
        if branch_vec_candidate is None:
            return value
        assert isinstance(value, ast.expr)
        vec_block_id, vec_width = branch_vec_candidate
        return _persistent_branch_vec_load_marker(
            vec_block_id,
            vec_width,
            tensor.dtype,
            eviction_suffix,
            _cute_scalar_pointer_expr(site.tensor_name, site.index_exprs),
            value,
            None,
        )
    if (
        state.fx_node is not None
        # (The scan of a row in packets reads no element again.)
        and not state.device_function.cute_state.lanes.packet_scan_rows
        and _cute_load_feeds_sort_or_scan(state.fx_node)
    ):
        from .indexing import CuteSortableLoad

        extra_mask_value = state.proxy_arg(2)
        assert isinstance(extra_mask_value, (torch.Tensor, type(None)))
        statements = state.codegen.statements_stack[-1]
        sortable_load = CuteSortableLoad(
            node=state.fx_node,
            statements=statements,
            ahead=tuple(statements),
            expr=_cute_masked_value_expr(
                load_expr,
                site.mask_expr,
                dtype=tensor.dtype,
                zero=zero,
                **load_placeholders,
            ),
            tensor=tensor,
            value=state.fx_node.meta["val"],
            extra_mask=extra_mask_value,
            tensor_name=site.tensor_name,
            index_exprs=tuple(site.index_exprs),
            mask_expr=site.mask_expr,
            dtype=tensor.dtype,
        )
        state.fx_node.meta["cute_sortable_load"] = sortable_load
        return sortable_load.expr
    result = _cute_masked_value_expr(
        load_expr, site.mask_expr, dtype=tensor.dtype, zero=zero, **load_placeholders
    )
    assert isinstance(result, ast.expr)
    _cute_tag_access_regions(result, site.tensor_name, site.regions)
    if branch_vec_candidate is not None:
        vec_block_id, vec_width = branch_vec_candidate
        return _persistent_branch_vec_load_marker(
            vec_block_id,
            vec_width,
            tensor.dtype,
            eviction_suffix,
            _cute_scalar_pointer_expr(site.tensor_name, site.index_exprs),
            result,
            site.regions,
        )
    return result
