"""Share a typed, rounded epilogue prefix across fresh output stores.

The proof consumes the original typed host and complete FX fanout. The emitter
consumes structured pieces from the ordinary store lowering; it does not match
generated variable names or search generated source for an arithmetic pattern.
All outputs of a proved fanout share one C-SMEM ring and one ``PipelineTmaStore``
(each output acquires its next slot, writes its registers to SMEM, synchronizes
at store 0's named barrier, then fences SMEM visibility and issues its TMA
store and commit in the leader warp), and only the final shared TMEM traversal
releases the accumulator producer.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import textwrap
from typing import TYPE_CHECKING

import torch

from ... import exc
from .math_templates import float_literal
from .tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from .tcgen05_constants import tcgen05_role_local_schedule

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..compile_environment import CompileEnvironment
    from ..device_ir import GraphInfo
    from ..host_function import HostFunction
    from .cute_epilogue import Tcgen05UnaryEpilogueChain
    from .cute_epilogue import _AuxiliaryTensorExprStep
    from .cute_epilogue import _LeafBindings
    from .device_state import CuteTcgen05StoreValue


FANOUT_CONFIG_KEY = "tcgen05_epilogue_fanout"
FANOUT_MODES = ("off", "shared")


def _fresh_returned_tensors(host: HostFunction) -> frozenset[torch.Tensor]:
    """Prove direct fresh factories and a host without intervening alias effects.

    Fake storage identity alone is insufficient: an opaque host helper or a
    later ``set_`` could change ownership on the next call. Admit only direct
    known factories, metadata assignments, device roots and a literal return of
    names. This also works for the typed stage views of materialized fission,
    which retain the owning host's allocation prelude.
    """
    from ... import language as hl
    from ...language.constexpr import specialize
    from ...language.tunable_ops import register_block_size
    from ..ast_extension import ExtendedAST
    from ..ast_extension import LoopType
    from ..type_info import CallableType
    from ..type_info import LiteralType
    from ..type_info import PythonModuleType
    from ..type_info import SequenceType
    from ..type_info import SymIntType
    from ..type_info import TensorType
    from .promote_output_axis import _FRESH_FACTORIES

    tensors = {
        name
        for name, value in host.params.arguments.items()
        if isinstance(value, torch.Tensor)
    }
    occupied = set(host.params.arguments)
    allocations: dict[str, torch.Tensor] = {}
    metadata_names: set[str] = set()
    seen_root = False

    def literal(node: ast.AST) -> bool:
        return (
            isinstance(node, ExtendedAST)
            and isinstance(info := node._type_info, LiteralType)
            and type(info.value)
            in (
                int,
                float,
                bool,
                str,
                type(None),
                torch.dtype,
                torch.device,
                torch.layout,
                torch.memory_format,
            )
        )

    def torch_attribute(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and isinstance(node.value, ExtendedAST)
            and isinstance(info := node.value._type_info, PythonModuleType)
            and info.value is torch
        )

    def integer_metadata_type(info: object, *, sequence: bool) -> bool:
        if isinstance(info, SymIntType):
            return True
        if isinstance(info, LiteralType):
            return type(info.value) in (int, bool)
        return (
            sequence
            and isinstance(info, SequenceType)
            and all(
                integer_metadata_type(element, sequence=True)
                for element in info.element_types
            )
        )

    def builtin_metadata_call(node: ast.AST, *, register: bool) -> bool:
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ExtendedAST)
            and isinstance(callee := node.func._type_info, CallableType)
            and (
                isinstance(node.func, ast.Name)
                or (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and isinstance(node.func.value, ExtendedAST)
                    and isinstance(
                        module := node.func.value._type_info, PythonModuleType
                    )
                    and module.value is hl
                )
            )
            and not node.keywords
        ):
            return False
        if callee.value is specialize:
            if len(node.args) != 1:
                return False
            sequence = True
        elif register and callee.value is register_block_size:
            if len(node.args) not in (1, 2):
                return False
            sequence = False
        else:
            return False
        return all(
            isinstance(arg, ExtendedAST)
            and integer_metadata_type(arg._type_info, sequence=sequence)
            and metadata(arg)
            for arg in node.args
        )

    def metadata(node: ast.AST) -> bool:
        # A sampled LiteralType is not an effect proof: an opaque callback or
        # property can return an int while changing a fresh output's storage.
        # Track only pure local definitions, immutable scalar names, standard
        # tensor metadata and direct torch constants, recursively.
        if isinstance(node, ast.Name):
            return node.id in tensors or node.id in metadata_names or literal(node)
        if isinstance(node, ast.Constant):
            return type(node.value) in (int, float, bool, str, type(None))
        if isinstance(node, (ast.Tuple, ast.List)):
            return all(metadata(item) for item in node.elts)
        if isinstance(node, ast.Attribute):
            return (
                isinstance(node.value, ast.Name)
                and node.value.id in tensors
                and node.attr in ("shape", "dtype", "device", "ndim")
            ) or (torch_attribute(node) and literal(node))
        if isinstance(node, ast.Call):
            if builtin_metadata_call(node, register=True):
                return True
            return (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in tensors
                and node.func.attr in ("size", "stride", "dim", "ndimension")
                and not node.keywords
                and all(metadata(arg) for arg in node.args)
            )
        if isinstance(node, ast.Subscript):
            return metadata(node.value) and metadata(node.slice)
        if isinstance(node, ast.BinOp):
            return (
                isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod))
                and metadata(node.left)
                and metadata(node.right)
            )
        return False

    def returned(node: ast.AST | None) -> set[str] | None:
        if isinstance(node, ast.Name):
            return {node.id}
        if isinstance(node, (ast.Tuple, ast.List)):
            names: set[str] = set()
            for item in node.elts:
                child = returned(item)
                if child is None:
                    return None
                names.update(child)
            return names
        return None

    for index, stmt in enumerate(host.body):
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if (
            not seen_root
            and isinstance(stmt, ast.Expr)
            and builtin_metadata_call(stmt.value, register=False)
        ):
            continue
        if (
            isinstance(stmt, ast.For)
            and isinstance(stmt, ExtendedAST)
            and stmt._loop_type is LoopType.GRID
        ):
            seen_root = True
            continue
        if isinstance(stmt, ast.Return) and index == len(host.body) - 1:
            returned_names = returned(stmt.value)
            if not seen_root or returned_names is None:
                return frozenset()
            return frozenset(
                value for name, value in allocations.items() if name in returned_names
            )
        if seen_root or not isinstance(stmt, ast.Assign):
            return frozenset()
        names: list[str] = []
        for target in stmt.targets:
            elements = (
                target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
            )
            if any(not isinstance(element, ast.Name) for element in elements):
                return frozenset()
            names.extend(
                element.id for element in elements if isinstance(element, ast.Name)
            )
        if len(set(names)) != len(names) or occupied.intersection(names):
            return frozenset()
        occupied.update(names)
        value = stmt.value
        if isinstance(value, ExtendedAST) and isinstance(value._type_info, TensorType):
            if not (
                isinstance(value, ast.Call)
                and isinstance(value.func, ExtendedAST)
                and (isinstance(value.func, ast.Name) or torch_attribute(value.func))
                and isinstance(callee := value.func._type_info, CallableType)
                and any(callee.value is factory for factory in _FRESH_FACTORIES)
                and len(names) == 1
                and all(metadata(arg) for arg in value.args)
                and all(
                    kw.arg not in (None, "out") and metadata(kw.value)
                    for kw in value.keywords
                )
            ):
                return frozenset()
            allocations[names[0]] = value._type_info.proxy()
            tensors.add(names[0])
        else:
            if not metadata(value):
                return frozenset()
            metadata_names.update(names)
    return frozenset()


_FANOUT_SUPPORTED_OUTPUT_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.bool,
)


def fanout_storage_dtype_str(dtype: torch.dtype) -> str:
    """CuTe DSL SMEM/TMA storage dtype string for a fanout output."""
    if dtype is torch.bool:
        return "cutlass.Uint8"
    if dtype is torch.float16:
        return "cutlass.Float16"
    if dtype is torch.bfloat16:
        return "cutlass.BFloat16"
    if dtype is torch.float32:
        return "cutlass.Float32"
    raise AssertionError(f"unsupported fanout output dtype {dtype}")


def fanout_output_itemsize(dtype: torch.dtype) -> int:
    return 1 if dtype is torch.bool else dtype.itemsize


@dataclass(frozen=True)
class FanoutSharedRing:
    """Shared C-SMEM ring and TMA-store pipeline owned by store 0 of a fanout."""

    c_pipeline: str
    smem_d_ptr: str
    smem_d: str
    storage_dtype: str
    c_stage_count: int
    epilog_sync_barrier: str


@dataclass(frozen=True)
class PairedFanoutPlan:
    stores: tuple[torch.fx.Node, ...]
    chains: tuple[Tcgen05UnaryEpilogueChain, ...]
    output_dtype: torch.dtype
    block_ids: tuple[int, int]
    shape: tuple[int, int]
    prefix_steps: int
    # True: the second chain consumes the first output's rounded value. False:
    # both chains are identical and the second output copies that value directly.
    rounded_suffix: bool
    pre_wait_aux_safe: bool = False
    # True: the second chain continues from the shared prefix's FP32 value (the
    # value the first store rounds), e.g. ``aux = pre.to(f16); out = gelu(pre)``.
    unrounded_prefix: bool = False
    # Per-store extensions for N >= 2 outputs (defaulting cleanly for 2-store
    # callers and unit tests).
    output_dtypes: tuple[torch.dtype, ...] = ()
    parent_indices: tuple[int | None, ...] = ()
    prefix_steps_per_store: tuple[int, ...] = ()
    rounded_suffixes: tuple[bool, ...] = ()
    unrounded_prefixes: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        n = len(self.stores)
        assert n >= 2
        if not self.output_dtypes:
            object.__setattr__(self, "output_dtypes", (self.output_dtype,) * n)
        if not self.parent_indices:
            assert n == 2
            object.__setattr__(self, "parent_indices", (None, 0))
        if not self.prefix_steps_per_store:
            assert n == 2
            object.__setattr__(self, "prefix_steps_per_store", (0, self.prefix_steps))
        if not self.rounded_suffixes:
            assert n == 2
            object.__setattr__(self, "rounded_suffixes", (False, self.rounded_suffix))
        if not self.unrounded_prefixes:
            assert n == 2
            object.__setattr__(
                self, "unrounded_prefixes", (False, self.unrounded_prefix)
            )

    @property
    def max_output_itemsize(self) -> int:
        return max(fanout_output_itemsize(dt) for dt in self.output_dtypes)

    @property
    def max_storage_dtype(self) -> str:
        widest = max(self.output_dtypes, key=fanout_output_itemsize)
        return fanout_storage_dtype_str(widest)


def _output_rounding_step(dtype: torch.dtype) -> _AuxiliaryTensorExprStep:
    from .cute_epilogue import _FLOAT_CAST_TYPES
    from .cute_epilogue import _AuxiliaryTensorExprStep
    from .cute_epilogue import _CurrentTensorExpr
    from .cute_epilogue import _round_epilogue_expression
    from .cute_epilogue import _UnaryOp
    from .cute_epilogue import _UnaryTensorExpr

    assert dtype in _FLOAT_CAST_TYPES
    cast_template = (
        "{inner}.to(cutlass.Float32)"
        if dtype is torch.float32
        else _round_epilogue_expression("{inner}", dtype, packed_bf16=True)
    )
    return _AuxiliaryTensorExprStep(
        _UnaryTensorExpr(_UnaryOp(f"to_{dtype}", cast_template), _CurrentTensorExpr())
    )


def shared_prefix(
    first: Tcgen05UnaryEpilogueChain,
    second: Tcgen05UnaryEpilogueChain,
    dtype: torch.dtype,
    prefix_dtype: torch.dtype | None,
    child_dtype: torch.dtype | None = None,
) -> tuple[int, bool, bool] | None:
    """Compare complete typed expression nodes, including rounding templates.

    Returns ``(prefix_steps, rounded_suffix, unrounded_prefix)``. The whole
    first chain is the shared prefix (including an empty chain when the first
    output stores the accumulator directly, e.g. ``raw = acc.to(bf16)``). The
    second chain either repeats the prefix with the same output dtype (the
    second output copies the first's rounded value), consumes the first
    output's rounded value (an explicit cast to the output dtype, or a prefix
    already computed in it), or continues from the prefix's FP32 value as the
    FX graph does (``aux = pre.to(f16); out = gelu(pre)``, or equal-length
    chains with different output dtypes such as ``(bf16, fp32)`` or
    ``(fp16, bool)``).
    """
    if child_dtype is None:
        child_dtype = dtype
    if dtype is torch.bool:
        # A bool store's rounded value is 0/1 Uint8, so any subsequent output
        # sharing its pre-cast chain (including another bool output or a float
        # output like ``mask = r.to(bool); out = r``) continues from the
        # pre-cast FP32 chain value (``unrounded_prefix``).
        if prefix_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return None
        count = len(first.steps)
        if count and _chain_key(second)[:count] != _chain_key(first):
            return None
        if len(second.steps) == count:
            return count, False, True
        return count, True, True
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    count = len(first.steps)
    # Aux leaves are identity-keyed and rebuilt per walker; compare the stable
    # chain keys (FX load identity, broadcast axis, template) instead.
    if count and _chain_key(second)[:count] != _chain_key(first):
        return None
    if len(second.steps) == count:
        if child_dtype is dtype:
            return count, False, False
        return count, False, True
    # A low-precision operation already rounds its result. Its consumer need
    # not contain a redundant explicit cast to the first output's dtype.
    if (
        second.steps[count] != _output_rounding_step(dtype)
        and prefix_dtype is not dtype
    ):
        return count, True, True
    return count, True, False


def suffix_used_load_nodes(
    plan: PairedFanoutPlan, store_index: int
) -> frozenset[torch.fx.Node]:
    """FX ``load`` nodes referenced by secondary store ``store_index``'s unshared suffix."""
    assert store_index > 0
    if not plan.rounded_suffixes[store_index]:
        return frozenset()
    chain = plan.chains[store_index]
    start = plan.prefix_steps_per_store[store_index]
    return frozenset(
        leaf.load_node for step in chain.steps[start:] for leaf in step.operands
    )


def prove_paired_fanout(
    env: CompileEnvironment,
    host: HostFunction,
    graphs: Sequence[GraphInfo],
    stores: Sequence[torch.fx.Node],
    anchors: set[torch.fx.Node],
) -> PairedFanoutPlan | None:
    from ...language import _tracing_ops
    from ...language import memory_ops
    from ..indexing_strategy import exact_tile_block_ids
    from .cute_epilogue import _ZERO_ARG_TARGETS
    from .cute_epilogue import _node_tensor_dtype
    from .cute_epilogue import analyze_tcgen05_unary_epilogue_chain
    from .cute_fx_walk import build_inner_outputs_index_from_graphs
    from .promote_output_axis import _access_tensor
    from .promote_output_axis import _ordinary_operation

    if len(stores) < 2 or len(set(stores)) != len(stores):
        return None
    graph = stores[0].graph
    if any(store.graph is not graph for store in stores[1:]):
        return None
    store_set = set(stores)
    ordered = tuple(node for node in graph.nodes if node in store_set)
    if len(ordered) != len(stores):
        return None
    fresh = _fresh_returned_tensors(host)
    tensors: list[torch.Tensor] = []
    axes: list[tuple[int, ...]] = []
    chains: list[Tcgen05UnaryEpilogueChain] = []
    producer: torch.fx.Node | None = None
    inner_outputs = build_inner_outputs_index_from_graphs(graphs)
    for store in ordered:
        if (
            store.target is not memory_ops.store
            or store.kwargs
            or len(store.args) != 4
            or store.args[3] is not None
        ):
            return None
        tensor = _access_tensor(store)
        indices, value = store.args[1:3]
        if (
            tensor is None
            or tensor not in fresh
            or tensor.ndim != 2
            or tensor.dtype not in _FANOUT_SUPPORTED_OUTPUT_DTYPES
            or any(type(size) is not int or size <= 0 for size in tensor.shape)
            or not env.known_equal(tensor.stride(1), 1)
            or not env.known_equal(tensor.stride(0), tensor.shape[1])
            or not isinstance(indices, (list, tuple))
            or not isinstance(value, torch.fx.Node)
        ):
            return None
        block_ids = exact_tile_block_ids(env, indices)
        if block_ids is None or len(block_ids) != 2:
            return None
        analyzed = analyze_tcgen05_unary_epilogue_chain(
            None,
            value,
            output_global_shape=tuple(tensor.shape),
            target_fx_nodes=anchors,
            inner_outputs_by_graph_id=inner_outputs,
        )
        if analyzed is None or producer is not None and analyzed[1] is not producer:
            return None
        chain, producer = analyzed
        tensors.append(tensor)
        axes.append(block_ids)
        chains.append(chain)
    first = tensors[0]
    output_storage = {tensor.untyped_storage()._cdata for tensor in tensors}
    if len(output_storage) != len(tensors):
        return None
    for tensor, axis in zip(tensors[1:], axes[1:], strict=True):
        if (
            tensor.shape != first.shape
            or tensor.stride() != first.stride()
            or axis != axes[0]
        ):
            return None
    # Each output store i >= 1 must extend some earlier store p < i through a
    # proved shared prefix (maximizing the shared prefix length so 3-output
    # chains like raw -> pre -> act reuse pre for act rather than raw).
    prefix_dtypes: list[torch.dtype | None] = []
    for store in ordered:
        val = store.args[2]
        assert isinstance(val, torch.fx.Node)
        if val.target is torch.ops.prims.convert_element_type.default:
            val = val.args[0]
        assert isinstance(val, torch.fx.Node)
        prefix_dtypes.append(_node_tensor_dtype(val))
    parent_indices: list[int | None] = [None]
    prefix_steps_list: list[int] = [0]
    rounded_suffixes: list[bool] = [False]
    unrounded_prefixes: list[bool] = [False]
    for i in range(1, len(ordered)):
        best: tuple[int, int, tuple[int, bool, bool]] | None = None
        for p in range(i):
            common = shared_prefix(
                chains[p],
                chains[i],
                tensors[p].dtype,
                prefix_dtypes[p],
                child_dtype=tensors[i].dtype,
            )
            if common is None:
                continue
            # Prefer longer shared prefix, then a rounded match over an
            # unrounded-FP32 one, then the closest preceding store.
            rank = (common[0], 0 if common[2] else 1, p)
            if best is None or rank > (best[0], 0 if best[2][2] else 1, best[1]):
                best = (common[0], p, common)
        if best is None:
            return None
        _, parent, common = best
        parent_indices.append(parent)
        prefix_steps_list.append(common[0])
        rounded_suffixes.append(common[1])
        unrounded_prefixes.append(common[2])
    writes: set[int] = set()
    between = False
    for node in graph.nodes:
        if node is ordered[0]:
            between = True
        if node is ordered[-1]:
            between = False
        if node.target is memory_ops.store:
            target = _access_tensor(node)
            if target is None or between and node not in store_set:
                return None
            writes.add(target.untyped_storage()._cdata)
        elif node.target is memory_ops.load:
            target = _access_tensor(node)
            if target is None or target.untyped_storage()._cdata in output_storage:
                return None
        elif between and (
            # The chain's own elementwise helpers (``_gelu_erf`` ...) are pure
            # Python-level targets the aten predicate does not know.
            not (_ordinary_operation(node) or node.target in _ZERO_ARG_TARGETS)
            or _tracing_ops.is_for_loop_target(node.target)
            or node.target is _tracing_ops._if
        ):
            return None
    for chain in chains[1:]:
        for load in chain.auxiliary_tensor_loads:
            target = _access_tensor(load.load_node)
            if target is None or target.untyped_storage()._cdata in writes:
                return None
    assert len(axes[0]) == 2
    return PairedFanoutPlan(
        ordered,
        tuple(chains),
        first.dtype,
        (axes[0][0], axes[0][1]),
        (int(first.shape[0]), int(first.shape[1])),
        prefix_steps_list[1],
        rounded_suffixes[1],
        # Moving a read ahead of the ACC wait must not cross an aliased writer.
        # Fresh factories are disjoint on every call, unlike sampled argument
        # storage IDs. Reject other writers throughout the enclosing regions.
        all(
            (_ordinary_operation(node) or node.target in _ZERO_ARG_TARGETS)
            and (node.target is not memory_ops.store or _access_tensor(node) in fresh)
            for info in graphs
            for node in info.graph.nodes
        ),
        unrounded_prefix=unrounded_prefixes[1],
        output_dtypes=tuple(tensor.dtype for tensor in tensors),
        parent_indices=tuple(parent_indices),
        prefix_steps_per_store=tuple(prefix_steps_list),
        rounded_suffixes=tuple(rounded_suffixes),
        unrounded_prefixes=tuple(unrounded_prefixes),
    )


def fanout_schedule() -> dict[str, object]:
    """The pins ``schedule_supported`` checks type-strictly (the epilogue-load
    warp count is left to the strategy's default)."""
    return {
        "pid_type": "persistent_interleaved",
        **tcgen05_role_local_schedule(without=("tcgen05_warp_spec_epi_load_warps",)),
        "tcgen05_epilogue_layout": "normal",
        "tcgen05_c_store_mode": "normal",
        "tcgen05_acc_wait_placement": "subtile_loop",
    }


def schedule_supported(
    config: dict[str, object], *, allow_extra_schedules: bool = False
) -> bool:
    """Standard role-local stores, with one CTA or an M-paired CTA group.

    Coverage-group carrier selectors pass ``allow_extra_schedules=False`` so
    only the canonical ``persistent_interleaved`` schedule feeds single-output
    hoist and swizzle witnesses. Shared fanout validation and codegen pass
    ``allow_extra_schedules=True`` to also admit ``persistent_blocked`` and
    CLC ``role_local_with_scheduler`` schedules with one scheduler warp.
    """
    expected = fanout_schedule()
    clc_extra = (
        allow_extra_schedules
        and config.get("tcgen05_persistence_model") == "clc_persistent"
        and config.get("tcgen05_strategy") == "role_local_with_scheduler"
        and config.get("tcgen05_warp_spec_scheduler_warps") == 1
    )
    for key, default in expected.items():
        if allow_extra_schedules and key == "pid_type":
            if config.get(key, default) not in (
                "persistent_interleaved",
                "persistent_blocked",
            ):
                return False
            continue
        if clc_extra and key in (
            "tcgen05_persistence_model",
            "tcgen05_strategy",
            "tcgen05_warp_spec_scheduler_warps",
        ):
            continue
        val = config.get(key, default)
        if type(val) is not type(default) or val != default:
            return False
    return (
        # The register (SIMT) aux reads and the epilogue-issued aux TMA ring
        # both live inside the standard store body; the producer-warp ring
        # (``tma``) needs the scheduler strategy the fanout does not merge.
        config.get("tcgen05_aux_load_mode", "simt") in ("simt", "epi_tma")
        and type(config.get("tcgen05_cluster_m", 1)) is int
        and config.get("tcgen05_cluster_m", 1) in (1, 2)
        # The cluster's N multicast only shapes the mainloop and the tile
        # scheduler; the shared store traversal is per CTA.
        and type(config.get("tcgen05_cluster_n", 1)) is int
        and config.get("tcgen05_cluster_n", 1) in (1, 2)
        and config.get("tcgen05_cta_group", "auto")
        in (
            ("auto", "two")
            if config.get("tcgen05_cluster_m", 1) == 2
            else ("auto", "one")
        )
        and config.get("tcgen05_c_acquire_placement", "pre_loop")
        in ("pre_loop", "before_store")
        and config.get("tcgen05_aux_load_placement", "post_acc_wait")
        in ("post_acc_wait", "pre_acc_wait")
        # One C stage per epilogue warp group is legal with two or more groups
        # (``tcgen05_config.repair._normalize_epilogue_groups``); the shared C
        # ring is priced per group by ``_pair_fanout_refusal`` and
        # ``_normalize_c_rings``.
        and config.get("tcgen05_c_stages", 2) in (1, 2, 4)
        and (
            config.get("tcgen05_cluster_m", 1) == 1
            or config.get("tcgen05_acc_stages", 2) == 2
        )
        and not config.get("tcgen05_grouped_mode")
        and not config.get("tcgen05_flat_role_coordinates")
        and not config.get("tcgen05_diagnostic_invalid_output")
        and all(
            value is None
            for key, value in config.items()
            if key.startswith("tcgen05_layout_overrides_")
        )
    )


def store_protocol_supported(
    value: CuteTcgen05StoreValue, *, mixed_dtype: bool = False
) -> bool:
    from .device_state import Tcgen05Orientation

    return (
        value.use_role_local_epi
        and value.use_tma_store_epilogue
        and not value.tma_store_full_tiles_only
        and (not mixed_dtype or value.bm >= 128)
        # A CTA pair stores its 128-row half of the 256-row pair tile (or two
        # 256-row M subtiles on M-paired bm=512; the same fact
        # ``tcgen05_config.repair._pair_fanout_refusal`` requires of the
        # config, which admits the pair's N tile and ring depth from the
        # SMEM budget); the ring depth is judged per epilogue warp group.
        and (
            not value.lifecycle_context.is_two_cta
            or value.bm in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M)
            and value.c_stages_per_group in (1, 2, 4)
        )
        and value.orientation is Tcgen05Orientation.MN
        and not value.output_column_major
        and not value.segment_store_m_offset
        # The configured epilogue subtile (``tcgen05_epi_subtile_n``) and the
        # plan's own narrow subtiles ride the explicit-tile path with the
        # per-CTA M; the layout-override surface is pinned out by
        # ``schedule_supported``.
        and (
            not value.has_explicit_epilogue_tile
            or value.explicit_epi_tile_m
            == (
                TCGEN05_TWO_CTA_BLOCK_M // 2
                if value.lifecycle_context.is_two_cta
                else min(value.bm, 128)
            )
        )
        and bool(value.role_local_tile_counter)
        and value.epi_warp_count == 4
        and value.c_stages_per_group in (1, 2, 4)
    )


@dataclass(frozen=True)
class RenderedChain:
    chain: Tcgen05UnaryEpilogueChain
    source: str
    result: str
    # Every old name is allocated in its old order, even for a shared-away step.
    # Later regions, wrapper plans and unaffected setup consequently keep names.
    step_variables: tuple[tuple[tuple[str, str], ...], ...]


def render_chain(
    chain: Tcgen05UnaryEpilogueChain,
    carrier: str,
    new_var: Callable[[str], str],
    indent: str,
    aux: _LeafBindings,
) -> RenderedChain:
    source: list[str] = []
    all_variables: list[tuple[tuple[str, str], ...]] = []
    for step in chain.steps:
        variables: list[tuple[str, str]] = []

        def record(prefix: str, variables: list[tuple[str, str]] = variables) -> str:
            name = new_var(prefix)
            variables.append((prefix, name))
            return name

        prelude, carrier = step.render_prelude_and_expr(carrier, aux, record, indent)
        source.append(prelude)
        all_variables.append(tuple(variables))
    return RenderedChain(chain, "".join(source), carrier, tuple(all_variables))


def _chain_key(chain: Tcgen05UnaryEpilogueChain) -> tuple[object, ...]:
    """Aux leaves are rebuilt by each walker; their FX load identity is stable."""
    from .cute_epilogue import _AuxiliaryTensorLoadExpr
    from .cute_epilogue import _BinaryTensorExpr
    from .cute_epilogue import _CurrentTensorExpr
    from .cute_epilogue import _PointwiseTensorExpr
    from .cute_epilogue import _RuntimeScalarExpr
    from .cute_epilogue import _SelectTensorExpr
    from .cute_epilogue import _tensor_expr_children
    from .cute_epilogue import _UnaryTensorExpr

    def step_key(root: object) -> tuple[object, ...]:
        # Flat post-order records with integer child indices: two independent
        # chains of arbitrary depth (e.g. 2,000 nested selects) compare in O(N)
        # with constant tuple nesting depth (no CPython recursion limit hit).
        index_of: dict[int, int] = {}
        interned: dict[tuple[object, ...], int] = {}
        records: list[tuple[object, ...]] = []
        stack: list[tuple[object, bool]] = [(root, False)]
        while stack:
            expr, ready = stack.pop()
            if id(expr) in index_of:
                continue
            if not ready:
                stack.append((expr, True))
                for child in reversed(_tensor_expr_children(expr)):  # type: ignore[arg-type]
                    if id(child) not in index_of:
                        stack.append((child, False))
                continue
            record: tuple[object, ...]
            if isinstance(expr, _CurrentTensorExpr):
                record = (
                    ("current",)
                    if expr.actual_dtype is torch.float32
                    else ("current", expr.actual_dtype)
                )
            elif isinstance(expr, _RuntimeScalarExpr):
                record = ("runtime_scalar", expr.source)
            elif isinstance(expr, _AuxiliaryTensorLoadExpr):
                record = (
                    "aux",
                    expr.load_node,
                    expr.broadcast_axis,
                    expr.template,
                )
            elif isinstance(expr, _UnaryTensorExpr):
                record = ("unary", expr.step, index_of[id(expr.operand)])
            elif isinstance(expr, _BinaryTensorExpr):
                record = (
                    "binary",
                    expr.op_name,
                    expr.op_template,
                    index_of[id(expr.lhs)],
                    index_of[id(expr.rhs)],
                )
            elif isinstance(expr, _SelectTensorExpr):
                record = (
                    "select",
                    index_of[id(expr.condition)],
                    *(
                        # spelled, so 0.0 and -0.0 differ
                        ("literal", float_literal(branch))
                        if isinstance(branch, float)
                        else index_of[id(branch)]
                        for branch in (expr.on_true, expr.on_false)
                    ),
                )
            elif isinstance(expr, _PointwiseTensorExpr):
                record = (
                    "pointwise",
                    expr.op_name,
                    expr.program,
                    expr.result_expr,
                    expr.result_dtype,
                    expr.actual_dtype,
                    tuple(index_of[id(operand)] for operand in expr.operands),
                )
            else:
                raise AssertionError(
                    f"unexpected typed epilogue expression {type(expr)}"
                )
            idx = interned.get(record)
            if idx is None:
                idx = len(records)
                interned[record] = idx
                records.append(record)
            index_of[id(expr)] = idx
        return tuple(records)

    return tuple(step_key(step.expr) for step in chain.steps)


def render_shared_suffix(
    plan: PairedFanoutPlan,
    rendered: RenderedChain,
    first_value: str,
    indent: str,
    aux: _LeafBindings,
    *,
    store_index: int = 1,
) -> tuple[str, str]:
    """Replay the old suffix names, replacing only its proved redundant cast.

    ``first_value`` is the parent output's rounded value, or the prefix's FP32
    value when the plan continues from it (``unrounded_prefixes[store_index]``).
    """
    assert _chain_key(rendered.chain) == _chain_key(plan.chains[store_index])
    if not plan.rounded_suffixes[store_index]:
        return "", first_value
    from .cute_epilogue import _AuxiliaryTensorExprStep
    from .cute_epilogue import _CurrentTensorExpr
    from .cute_epilogue import _UnaryOp
    from .cute_epilogue import _UnaryTensorExpr

    parent_index = plan.parent_indices[store_index]
    assert parent_index is not None
    parent_dtype = plan.output_dtypes[parent_index]
    prefix_steps = plan.prefix_steps_per_store[store_index]
    unrounded_prefix = plan.unrounded_prefixes[store_index]
    source: list[str] = []
    has_cast = not unrounded_prefix and rendered.chain.steps[
        prefix_steps
    ] == _output_rounding_step(parent_dtype)
    if unrounded_prefix:
        carrier = first_value
    else:
        carrier = first_value if has_cast else f"{first_value}.to(cutlass.Float32)"
    for index in range(prefix_steps, len(rendered.chain.steps)):
        step = rendered.chain.steps[index]
        if index == prefix_steps and has_cast:
            step = _AuxiliaryTensorExprStep(
                _UnaryTensorExpr(
                    _UnaryOp("promote_rounded_output", "{inner}.to(cutlass.Float32)"),
                    _CurrentTensorExpr(),
                )
            )
        variables = iter(rendered.step_variables[index])

        def reuse(prefix: str, variables: Iterator[tuple[str, str]] = variables) -> str:
            expected, name = next(variables)
            assert expected == prefix
            return name

        prelude, carrier = step.render_prelude_and_expr(carrier, aux, reuse, indent)
        assert next(variables, None) is None
        source.append(prelude)
    return "".join(source), carrier


@dataclass(frozen=True)
class FanoutIteration:
    tmem_read: str
    auxiliary_loads: str
    arithmetic: str
    assignment: str
    value_name: str
    target_dtype: str
    release: str
    register_store: str
    chain: RenderedChain
    auxiliary_names: _LeafBindings
    pre_wait_aux: bool = False
    bool_source_is_boolean: bool = True


@dataclass(frozen=True)
class FanoutStore:
    plan: PairedFanoutPlan
    site: torch.fx.Node
    main: ast.If
    setup: tuple[str, ...]
    setup_without_acquire: tuple[str, ...]
    iteration: FanoutIteration
    subtile_count: str
    acquire: str
    wait: str
    barrier: str
    buffer: str
    buffer_expr: str
    c_stages: int
    r2s: str
    tma: str
    commit: str
    advance: str
    late_acquire: str = ""
    # The epilogue warp groups' ring offset (``group * c_stages + ``), the
    # per-store lines ahead of the subtile loop (the auxiliary prefetch ring's
    # buffers and first reads), the first store's pre-loop accumulator wait,
    # the loop header (with the group-local subtile index and ragged guard),
    # the body's extra indent under that guard and the final store's
    # post-loop accumulator release. All empty / the plain header without
    # groups or a ring.
    buffer_prefix: str = ""
    pre_loop: str = ""
    pre_loop_wait: str = ""
    loop_header: str = ""
    body_indent: str = ""
    post_loop: str = ""
    # M-paired subtile count (2 for block_m=512, else 1).
    msub_count: int = 1
    # Shared C-ring protocol: per-output leader acquire and leader-gated
    # fence + TMA store + commit block on the single shared ``PipelineTmaStore``.
    leader_acquire: str = ""
    tma_commit_block: str = ""


def combine_stores(*stores: FanoutStore) -> None:
    """Replace the first marked body with one ordered N-output traversal sharing
    a single TMEM read and a single C-SMEM ring."""
    if len(stores) < 2:
        raise exc.BackendUnsupported("cute", "incomplete shared epilogue lifetime")
    first = stores[0]
    last = stores[-1]
    plan = first.plan
    n_outputs = len(plan.stores)
    if len(stores) != n_outputs:
        raise exc.BackendUnsupported("cute", "incomplete shared epilogue lifetime")
    for idx, store in enumerate(stores):
        is_last = idx == n_outputs - 1
        if (
            store.site is not plan.stores[idx]
            or store.plan.stores != plan.stores
            or store.c_stages != first.c_stages
            or (not is_last and (store.iteration.release or store.post_loop))
            or (is_last and not (store.iteration.release or store.post_loop))
            or (not is_last and store.advance)
            or (is_last and not store.advance)
            or store.iteration.pre_wait_aux != first.iteration.pre_wait_aux
            or bool(store.late_acquire) != bool(first.late_acquire)
            or (store.iteration.pre_wait_aux and not plan.pre_wait_aux_safe)
            or store.body_indent != first.body_indent
            or bool(store.buffer_prefix) != bool(first.buffer_prefix)
            or (idx > 0 and store.pre_loop_wait)
        ):
            raise exc.BackendUnsupported("cute", "incomplete shared epilogue lifetime")
        assert _chain_key(store.iteration.chain.chain) == _chain_key(plan.chains[idx])

    pre_wait_aux = first.iteration.pre_wait_aux
    late_acquire = bool(first.late_acquire)
    slot_acquire = (
        first.late_acquire if late_acquire else (first.leader_acquire or first.acquire)
    )
    fp32_results: list[str] = [first.iteration.chain.result]
    rounded_names: list[str] = [first.iteration.value_name]

    parts: list[str] = []
    if pre_wait_aux:
        for store in stores:
            parts.append(store.iteration.auxiliary_loads)
    if not late_acquire:
        parts.append(slot_acquire)
    # Release TMEM immediately after the last subtile's T2R copy lands in
    # registers (before activation math and TMA stores), freeing TMEM earlier
    # for the next MMA tile.
    parts.extend((first.wait, first.iteration.tmem_read, last.iteration.release))

    for idx, store in enumerate(stores):
        it = store.iteration
        if idx == 0:
            if not pre_wait_aux:
                parts.append(it.auxiliary_loads)
            parts.extend((it.arithmetic, it.assignment, it.register_store))
        else:
            parent_index = plan.parent_indices[idx]
            assert parent_index is not None
            parent_val = (
                fp32_results[parent_index]
                if plan.unrounded_prefixes[idx]
                else rounded_names[parent_index]
            )
            if not pre_wait_aux:
                parts.append(it.auxiliary_loads)
            suffix, result = render_shared_suffix(
                plan,
                it.chain,
                parent_val,
                "        ",
                it.auxiliary_names,
                store_index=idx,
            )
            # Keep the true unrounded FP32 value for a copy store (whose
            # ``result`` is the parent's rounded output) so any later output
            # continuing from this store with ``unrounded_prefix=True`` never
            # reads a prematurely rounded value.
            fp32_results.append(
                fp32_results[parent_index] if not plan.rounded_suffixes[idx] else result
            )
            rounded_names.append(it.value_name)
            parts.append(suffix)
            if (
                not plan.rounded_suffixes[idx]
                and not plan.unrounded_prefixes[idx]
                and plan.output_dtypes[idx] is plan.output_dtypes[parent_index]
            ):
                parts.append(f"        {it.value_name} = {result}\n")
            elif (
                plan.output_dtypes[idx] is torch.bool and not it.bool_source_is_boolean
            ):
                parts.append(
                    f"        {it.value_name} = (({result}).to(cutlass.Float32) != 0.0).to({it.target_dtype})\n"
                )
            else:
                parts.append(
                    f"        {it.value_name} = ({result}).to({it.target_dtype})\n"
                )
            parts.append(it.register_store)
        if late_acquire:
            parts.append(slot_acquire)
        if not store.tma_commit_block:
            raise exc.BackendUnsupported("cute", "incomplete shared epilogue lifetime")
        tma_guard, tma_body = store.tma_commit_block.split("\n", 1)
        assert tma_guard.lstrip().startswith("if "), store.tma_commit_block
        parts.extend(
            (
                f"        {first.barrier}.arrive_and_wait()\n",
                (
                    f"        {store.buffer} = {first.buffer_prefix}"
                    f"(({first.buffer_expr}) * cutlass.Int32({n_outputs}) + cutlass.Int32({idx}))"
                    f" % cutlass.Int32({first.c_stages})\n"
                ),
                store.r2s,
                f"        {first.barrier}.arrive_and_wait()\n",
                f"{tma_guard}\n",
                "            cute.arch.fence_view_async_shared()\n",
                tma_body,
            )
        )
        if not late_acquire and idx + 1 < n_outputs:
            parts.append(slot_acquire)

    body = "".join(parts)
    assertions = "".join(
        f"assert cutlass.const_expr({first.subtile_count} == {store.subtile_count})\n"
        for store in stores[1:]
    )
    loop = (
        assertions
        + "".join(store.pre_loop for store in stores)
        + first.pre_loop_wait
        + (
            first.loop_header
            or f"for _tcgen05_subtile in cutlass.range({first.subtile_count}, unroll_full=True):\n"
        )
        + textwrap.indent(textwrap.dedent(body), "    " + first.body_indent)
        + last.post_loop
        + last.advance
    )
    setup_lines = [line for store in stores for line in store.setup_without_acquire]
    source = "\n".join((*setup_lines, loop))
    if first.msub_count > 1:
        source = (
            f"for _tcgen05_msub in cutlass.range({first.msub_count}, unroll_full=True):\n"
            + textwrap.indent(source, "    ")
        )
    first.main.body[:] = ast.parse(textwrap.dedent(source)).body
