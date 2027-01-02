from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from collections.abc import Mapping
from dataclasses import dataclass
import json
from keyword import iskeyword
import math
import os
from pathlib import Path
import struct
from typing import Hashable
from typing import Literal
from typing import TypeVar
from typing import cast
import uuid


@dataclass(frozen=True, eq=False)
class _ConfigObjectIdentity:
    value: object

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ConfigObjectIdentity) and self.value is other.value


def _config_value_key(value: object) -> Hashable:
    """In-memory identity for values that may affect generated code.

    Preserve order in mappings and bits in floating-point values. Hashable
    opaque objects retain their equality contract: this includes complex
    numbers, frozensets, and numeric types that are not Python float subclasses.
    Unhashable list and dict subclasses use identity plus their contents:
    sharing less is safer than
    dropping their custom equality or invoking arbitrary copy hooks. As with
    other opaque tunables, mutation of custom attributes or external state is
    outside the cache contract.
    """
    kind = type(value)
    if kind is float:
        return kind, struct.pack("!d", cast("float", value))
    if isinstance(value, float):
        return kind, struct.pack("!d", value), value
    if kind in (list, tuple):
        return kind, tuple(
            _config_value_key(item)
            for item in cast("list[object] | tuple[object, ...]", value)
        )
    if kind in (dict, OrderedDict):
        return kind, tuple(
            (_config_value_key(key), _config_value_key(item))
            for key, item in cast("dict[object, object]", value).items()
        )
    if kind.__hash__ is None:
        if isinstance(value, list):
            return (
                kind,
                _ConfigObjectIdentity(value),
                tuple(_config_value_key(item) for item in value),
            )
        if isinstance(value, dict):
            return (
                kind,
                _ConfigObjectIdentity(value),
                tuple(
                    (_config_value_key(key), _config_value_key(item))
                    for key, item in value.items()
                ),
            )
    return kind, cast("Hashable", value)


def _config_key(config: Config) -> frozenset[tuple[str, Hashable]]:
    """Ignore option order; preserve code-relevant identity within each value."""
    return frozenset(
        (name, _config_value_key(value)) for name, value in config.config.items()
    )


_ConfigValue = TypeVar("_ConfigValue")


def _copy_config_structure(value: _ConfigValue) -> _ConfigValue:
    """Copy known config containers while preserving opaque leaf objects."""
    if type(value) is OrderedDict:
        return cast(
            "_ConfigValue",
            OrderedDict(
                (key, _copy_config_structure(item)) for key, item in value.items()
            ),
        )
    if type(value) is dict:
        return cast(
            "_ConfigValue",
            {key: _copy_config_structure(item) for key, item in value.items()},
        )
    if type(value) is list:
        return cast("_ConfigValue", [_copy_config_structure(item) for item in value])
    if type(value) is tuple:
        return cast(
            "_ConfigValue", tuple(_copy_config_structure(item) for item in value)
        )
    return value


# The key of a float that JSON has no number for (``exact_config_json``).
_FLOAT_BITS = "float64 bits"


def _with_float_bits(value: object) -> object:
    """``value`` with every NaN and infinity in it as its bits, ``{"float64 bits":
    "7ff8000000000001"}``.  A dict of that one key goes into another one, so that no
    two values become the same."""
    if isinstance(value, float) and not math.isfinite(value):
        return {_FLOAT_BITS: struct.pack("!d", value).hex()}
    if isinstance(value, dict):
        items = {key: _with_float_bits(item) for key, item in value.items()}
        return {_FLOAT_BITS: items} if items.keys() == {_FLOAT_BITS} else items
    if isinstance(value, list):
        return [_with_float_bits(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_with_float_bits(item) for item in value)
    return value


def _from_float_bits(value: object) -> object:
    """The value that ``_with_float_bits`` wrote as ``value``, a tuple as a list."""
    if isinstance(value, (list, tuple)):
        return [_from_float_bits(item) for item in value]
    if not isinstance(value, dict):
        return value
    items = value[_FLOAT_BITS] if value.keys() == {_FLOAT_BITS} else value
    if isinstance(items, str):
        return struct.unpack("!d", bytes.fromhex(items))[0]
    return {key: _from_float_bits(item) for key, item in items.items()}


def same_config_values(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    """Whether ``left == right``, where a NaN equals one of the same bits:
    ``read_exact_config`` makes a new NaN each time, unequal to all others."""
    return _with_float_bits(dict(left)) == _with_float_bits(dict(right))


def exact_config_json(config: Mapping[str, object]) -> str:
    """``config`` as JSON, whose value ``read_exact_config`` reads as the same options.

    A tunable can take a NaN or an infinity, for which JSON has no number, and two NaNs
    of other bits are two kernels.  They are written by their bits, ``{"factor":
    {"float64 bits": "7ff8000000000001"}}``."""
    options = {name: _with_float_bits(value) for name, value in config.items()}
    return json.dumps(options, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_exact_config(options: Mapping[str, object]) -> dict[str, object]:
    """The options of a config from the value of its ``exact_config_json``."""
    return {name: _from_float_bits(value) for name, value in options.items()}


def _python_text(value: object) -> str:
    """``repr(value)``, but a NaN or an infinity in it as Python reads it back,
    ``float('inf')``: a search prints its winner to be pasted into a kernel.  Of the
    bits of a NaN it keeps the sign."""
    if isinstance(value, float) and not math.isfinite(value):
        sign = "-" if math.copysign(1.0, value) < 0 else ""
        return f"float('{sign}{'nan' if math.isnan(value) else 'inf'}')"
    if type(value) is dict:
        items = (f"{key!r}: {_python_text(item)}" for key, item in value.items())
        return f"{{{', '.join(items)}}}"
    if type(value) is list:
        return f"[{', '.join(map(_python_text, value))}]"
    if type(value) is tuple:
        items = ", ".join(map(_python_text, value))
        return f"({items},)" if len(value) == 1 else f"({items})"
    return repr(value)


IndexingLiteral = Literal["pointer", "tensor_descriptor", "block_ptr"]
PidTypeLiteral = Literal[
    "flat",
    "xyz",
    "persistent_blocked",
    "persistent_interleaved",
]
CrossLoopPipelineLiteral = Literal["barrier", "static", "dynamic", "companion"]
_CommonEvictionPolicy = Literal["", "first", "last"]
EvictionPolicyLiteral = Literal[
    _CommonEvictionPolicy,
    "streaming",
    "l2_last",
    "l1_l2_first",
    "l1_l2_last",
    "nc_l2_first",
]
# Keep direct list literals contextually typed even with the larger scalar union.
_ScalarEvictionPolicy = TypeVar("_ScalarEvictionPolicy", bound=EvictionPolicyLiteral)
_EvictionPolicyList = list[EvictionPolicyLiteral] | list[_CommonEvictionPolicy]
LoadCacheModifierLiteral = Literal["", ".cg"]
StoreCacheModifierLiteral = Literal["", ".cs", ".wt"]
CuteAsyncLoadCacheLiteral = Literal["cg", "ca"]
CuteAsyncStorePolicyLiteral = Literal["default", "l2_evict_last"]
CuteStorePolicyLiteral = Literal["default", "streaming", "l2_evict_last"]
CuteScalarStorePolicyLiteral = Literal[
    "default", "l2_evict_last", "l2_evict_first", "streaming"
]
CuteCompilerPipelineLiteral = Literal["default", "opt2"]
CuteExactDivFormLiteral = Literal["redo", "plain"]
CuteAffineScanScheduleLiteral = Literal[
    "ordinary",
    "direct_m16n8_v1",
    "direct_m16n16_v1",
]
CuteHostPairedSumLiteral = Literal["off", "mapped", "narrow", "epilogue"]
CuteReductionRowValuesLiteral = Literal["stage", "register"]
CuteReductionRepeatedLoadsLiteral = Literal["row", "block"]
CutePdlReleaseLiteral = Literal[
    "auto", "entry", "none", "exit", "last_wave", "loader_tail", "launch"
]
NumSmMultiplierLiteral = int
MaxnregLiteral = int | None


class Config(Mapping[str, object]):
    config: dict[str, object]

    def __init__(
        self,
        *,
        # Core properties
        block_sizes: list[int] | None = None,
        num_threads: list[int] | int | None = None,
        loop_orders: list[list[int]] | None = None,
        flatten_loops: list[bool] | None = None,
        l2_groupings: list[int] | None = None,
        reduction_loops: list[int | None] | None = None,
        range_unroll_factors: list[int] | None = None,
        range_warp_specializes: list[bool | None] | None = None,
        range_num_stages: list[int] | None = None,
        range_multi_buffers: list[bool | None] | None = None,
        range_flattens: list[bool | None] | None = None,
        static_ranges: list[bool] | None = None,
        pallas_load_buffer_count: list[int] | None = None,
        pallas_worklist_buffer_count: list[int] | None = None,
        pallas_worklist_bucket_rows: int | None = None,
        load_eviction_policies: (
            _ScalarEvictionPolicy | _EvictionPolicyList | None
        ) = None,
        load_cache_modifiers: list[LoadCacheModifierLiteral] | None = None,
        store_cache_modifiers: list[StoreCacheModifierLiteral] | None = None,
        cute_store_policy: CuteStorePolicyLiteral | None = None,
        cute_scalar_store_policy: CuteScalarStorePolicyLiteral | None = None,
        cute_compiler_pipeline: CuteCompilerPipelineLiteral | None = None,
        cute_exact_div_form: CuteExactDivFormLiteral | None = None,
        cute_async_load_stages: int | None = None,
        cute_async_load_lookahead: int | None = None,
        cute_async_load_group_rows: int | None = None,
        cute_async_load_cache: CuteAsyncLoadCacheLiteral | None = None,
        cute_async_store_policy: CuteAsyncStorePolicyLiteral | None = None,
        cute_row_lookahead_stages: int | None = None,
        cute_bf16x2_recurrence: bool | None = None,
        cute_signed_bitfield_bf16: bool | None = None,
        cute_proven_bounds: bool | None = None,
        cute_affine_scan_schedule: CuteAffineScanScheduleLiteral | None = None,
        cute_rng_packet: bool | None = None,
        cute_independent_reduction: bool | None = None,
        cute_replicated_reduction: bool | None = None,
        cute_vector_packet_unroll: bool | None = None,
        cute_vloop_sink: bool | None = None,
        cute_grid_lane_jam: bool | None = None,
        cute_scratch_forwarding: bool | None = None,
        cute_share_invariant_operands: bool | None = None,
        cute_pair_lane_math: bool | None = None,
        cute_end_idle_blocks: bool | None = None,
        cute_fixed_point_sums: bool | None = None,
        cute_fixed_point_fold: bool | None = None,
        cute_compensated_sums: bool | None = None,
        cute_unswitch_selects: bool | None = None,
        cute_realign_reduction_rows: bool | None = None,
        cute_lane_quotients: bool | None = None,
        cute_owner_epilogue: bool | None = None,
        cute_lane_unroll: int | None = None,
        cute_unrolled_lane_packets: bool | None = None,
        cute_unpadded_rows: bool | None = None,
        cute_bool_byte_packets: bool | None = None,
        cute_uniform_lane_compares: bool | None = None,
        cute_tail_peel: bool | None = None,
        cute_fold_valid_groups: bool | None = None,
        cute_guarded_lanes: bool | None = None,
        cute_indexed_packets: bool | None = None,
        cute_fmnmx_extrema: bool | None = None,
        cute_predicated_element_loads: bool | None = None,
        cute_early_sweep_loads: bool | None = None,
        cute_cached_gathers: bool | None = None,
        cute_store_packet_tiers: bool | None = None,
        cute_realign_packet_loads: bool | None = None,
        cute_merged_flat_packets: bool | None = None,
        cute_defer_tile_reduce: bool | None = None,
        cute_accumulate_stores: bool | None = None,
        cute_staged_store: bool | None = None,
        cute_staged_load: bool | None = None,
        cute_wide_packet_hints: bool | None = None,
        cute_scalar_load_hints: bool | None = None,
        cute_narrow_load_hints: bool | None = None,
        cute_pointer_packets: bool | None = None,
        cute_asm_packets: bool | None = None,
        cute_scan_warp_totals: bool | None = None,
        cute_mixed_tile_order: bool | None = None,
        cute_masked_packets: bool | None = None,
        cute_pdl: bool | None = None,
        cute_pdl_capture_overlap: bool | None = None,
        cute_pdl_release: CutePdlReleaseLiteral | None = None,
        cute_pdl_spread: bool | None = None,
        cute_pdl_defer_wait: bool | None = None,
        cute_pdl_detach: bool | None = None,
        cute_warp_aggregated_atomics: bool | None = None,
        cute_privatize_atomics: bool | None = None,
        cute_atomic_add_slots: int | None = None,
        cute_packet_prefetch: int | None = None,
        cute_reduction_pipeline_depth: int | None = None,
        cute_reduction_row_values: CuteReductionRowValuesLiteral | None = None,
        cute_reduction_repeated_loads: CuteReductionRepeatedLoadsLiteral | None = None,
        cute_host_paired_sum: CuteHostPairedSumLiteral | None = None,
        num_warps: int | None = None,
        num_stages: int | None = None,
        pid_type: PidTypeLiteral | None = None,
        cross_loop_pipeline: CrossLoopPipelineLiteral | None = None,
        num_sm_multiplier: NumSmMultiplierLiteral | None = None,
        maxnreg: MaxnregLiteral = None,
        host_tensor_descriptors: bool | None = None,
        indexing: IndexingLiteral | list[IndexingLiteral] | None = None,
        atomic_indexing: IndexingLiteral | list[IndexingLiteral] | None = None,
        prefetch_indexing: IndexingLiteral | list[IndexingLiteral] | None = None,
        advanced_controls_file: str | None = None,
        epilogue_subtile: int | None = None,
        xcd_remap: bool | None = None,
        flatten_dot_stores: bool | None = None,
        reduction_fusion: bool | None = None,
        transposed_dot_loads: bool | None = None,
        reduction_splits: list[int] | None = None,
        # For user-defined properties
        **kwargs: object,
    ) -> None:
        """
        Initialize a Config object.

        Args:
            block_sizes: Controls tile sizes for hl.tile invocations.
            num_threads: Target thread count per axis (backend-specific).
            loop_orders: Permutes iteration order of tiles.
            l2_groupings: Reorders program IDs for L2 cache locality.
            reduction_loops: Configures reduction loop behavior.
            range_unroll_factors: Loop unroll factors for tl.range calls.
            range_warp_specializes: Warp specialization for tl.range calls.
            range_num_stages: Number of stages for tl.range calls.
            range_multi_buffers: Controls disallow_acc_multi_buffer for tl.range calls.
            range_flattens: Controls flatten parameter for tl.range calls.
            static_ranges: Whether to use tl.static_range instead tl.range.
            pallas_load_buffer_count: Pallas-only load buffer count (1 or 2) for
                each input tensor. Tensors without an existing DMA route use the
                ordinary path.
            pallas_worklist_buffer_count: Pallas-only pipeline buffer count (2 to
                8) for each input tensor of a compact-worklist kernel
                (``pallas_worklist_grouping`` 1 or 2). Inputs the worklist
                pipeline does not prefetch (e.g. SMEM offsets) ignore it.
            pallas_worklist_bucket_rows: Pallas-only row bucket of a
                compact-worklist kernel whose compact tile holds only static
                inner loops (``pallas_worklist_grouping`` 1). A positive value
                smaller than the compact block runs each work item's body on
                its live rows rounded up to a multiple of it instead of the
                whole block.
                0 (the default) runs the whole block.
            load_eviction_policies: Eviction policies for load operations. A single
                value applies to every load; a list specifies one value per load.
                Common values are "", "first", and "last". CuTe also supports
                "streaming" and "l1_l2_first" (evict first at both levels),
                "l2_last" (retain in L2), "l1_l2_last" (retain at both levels),
                and "nc_l2_first" for eligible read-only loads. The selected
                memory operation determines which hints it can carry.
            load_cache_modifiers: Cache modifiers for load operations ("", ".cg").
            store_cache_modifiers: Cache modifiers for store operations ("", ".cs", ".wt").
            cute_store_policy: Cache policy for proven full aligned 16-byte CuTe
                global store packets ("default", "streaming" = evict-first
                ``st.global.cs`` for outputs written once, or "l2_evict_last").
                The packets ``cute_staged_store`` flushes are not covered:
                they keep the default policy.
                The paired paged-attention schedule also honors these policies
                for its outputs. With ``cute_ragged_k_gemm=True``, grouped GEMM
                can stream its TMA output stores. The "l2_evict_last" choice
                for those stores requires SM103 and CUDA 13. Stores that zero
                empty groups keep the default policy.
            cute_scalar_store_policy: Cache policy for the CuTe stores of
                single elements to global tensors (the stores no packet
                takes, which keep the default policy under
                ``cute_store_policy``): "default" (the plain store),
                "l2_evict_last" (retain in L2), "l2_evict_first" or
                "streaming" (evict-first ``st.global.cs``). It applies to
                every store of the kernel's body whose value is an explicit
                scalar conversion (``cutlass.Float32(...)`` and the like)
                and whose address is the element pointer of a tensor
                argument. The other stores keep the default policy: stores
                of a ``cutlass.Boolean`` or of a value of another form (an
                element of a register fragment, a named value), stores
                through a device pointer or a rebound tensor name, stores in
                a helper function (a body outlined per cluster shape among
                them), and stores that are not plain element stores
                (atomics, TMA, ordered ``cute.arch.store``). The two L2
                policies pass a fixed policy descriptor and require SM103
                and CUDA 13; elsewhere a config normalizes them to
                "default", as it does any value for a kernel that stores to
                no global tensor. A hint changes no stored value and no
                memory ordering. The autotuner does not search it: a config
                names it, and ``autotune_config_overrides`` carries it onto
                every candidate of a search (the search's flat layout has no
                slot for it, so the value of a seed config does not reach
                the candidates, and an LLM-guided search drops it from the
                configs it proposes unless the overrides name it).
            cute_compiler_pipeline: CuTe compiler optimization pipeline. "default"
                leaves SDK options unchanged; "opt2" requests optimization level 2.
                Explicit SDK compiler environment overrides still take precedence.
            cute_async_load_stages: Shared-memory ring stages for eligible CuTe
                in-place 16-byte state loads. Zero disables the transformation.
            cute_async_load_lookahead: Async-copy groups kept ahead of compute.
            cute_async_load_group_rows: Per-thread row iterations in each group.
            cute_exact_div_form: Under ``Settings.cute_exact_division``
                (IEEE fp32 division, off by default), how CuTe lowers an fp32
                division by a loop-invariant divisor (a row sum, a scalar
                argument); both forms give the IEEE quotient bit for bit.
                ``"redo"`` (default) speculates the Markstein sequence over
                the loop and re-runs the loop with ``div.rn`` on a hard case
                (a loop the redo cannot take keeps its plain division),
                ``"plain"`` keeps one ``div.rn`` per element.
            cute_async_load_cache: PTX cp.async cache policy ("cg" or "ca").
            cute_async_store_policy: Cache policy for the matching in-place
                16-byte state store ("default" or "l2_evict_last").
            cute_row_lookahead_stages: Copy the next trip's packets of a
                kernel's row loop into shared memory while the current trip
                runs: 0 (default) or 1.  For a top-level loop over a static
                ``range`` (``for v in hl.grid(n)`` inside the tile loop),
                every 16-byte packet load the loop reads at an address that
                changes from trip to trip becomes a read of the thread's own
                16-byte slot of a shared-memory buffer (packets x threads x
                16 bytes); each thread copies the next trip's packets into
                its slots with ``cp.async.cg`` right after its reads of the
                current trip, waits for them at the start of the next trip,
                copies the first trip's before the loop and none past the
                loop's last trip.  The values are bitwise unchanged: a thread
                reads only bytes it copied, after waiting for them, from
                tensors no write of the kernel can reach.  A copy bypasses
                L1 and keeps the L2 policy of the load it replaces (none for
                an L1 priority alone) on SM103 with CUDA 13 where the
                launcher can verify the hinted ``cp.async`` encoding (a
                disassembler that runs), and is a plain copy otherwise.
                1 requires a target with ``cp.async``, a kernel without a
                matmul, ``pid_type="flat"``, no ``hl.pdl_*`` marker and
                ``cute_min_blocks_per_mp`` of at least 2 (the launch then
                passes the driver's carveout preference); the render
                requires a kernel without ``cute_pdl``'s wait and without
                other ``cp.async``, and exactly one such loop, with static
                ``Int32`` bounds, at least one trip, a last trip whose sum
                with the step fits ``Int32`` and no early exit, whose
                varying packets are unmasked, unconditional, at addresses
                affine in the loop index and of values fixed over the loop,
                from tensors the kernel never writes, with a buffer that
                fits beside the kernel's other shared memory at the declared
                CTAs per SM.  Anything else is refused with
                ``InvalidConfig``.  The loop's
                other loads (element loads, packets every trip reads at the
                same address) are unchanged.  The autotuner does not search
                it: a config names it, and ``autotune_config_overrides``
                carries it onto every candidate of a search (a candidate
                whose loop does not admit it is refused; the value of a
                seed config does not reach the candidates, and an LLM-guided
                search drops it from the configs it proposes unless the
                overrides name it).
            cute_bf16x2_recurrence: Pack a structurally proven BF16 rank-one
                recurrence into native BF16x2 operations.
            cute_signed_bitfield_bf16: Convert proved signed byte fields to BF16
                using the existing vector load/store packets. Disabled by default.
            cute_proven_bounds: Remove CuTe index guards only when exact launch
                dimensions and cache-specialized tensor sizes prove them true,
                and divide the Int32 indices those facts prove nonnegative
                (``//``, ``%``) in unsigned arithmetic.
            cute_affine_scan_schedule: Physical schedule for a compatible affine
                scan. ``"ordinary"`` disables the direct lowering;
                ``"direct_m16n8_v1"`` and ``"direct_m16n16_v1"`` select the
                measured direct schedule profiles.
            cute_independent_reduction: Sum each vector lane independently in
                FP32 before combining lanes, preserving the element expression.
                This changes summation order. Disabled by default.
            cute_replicated_reduction: Replicate single-use whole-CTA sums in
                each warp using one shared-memory barrier. Disabled by default.
            cute_vector_packet_unroll: Fully unroll small straight-line vector
                packet loops. Disabled by default to retain compact code.
            cute_vloop_sink: Sink a grid constexpr vector loop into the serial
                reduction nest it wraps (column sums): one vector load per row,
                per-lane register accumulators, one grouped cross-thread combine
                per row tile. A gathered coordinate that the masks of its tiles
                keep inside its dim carries no bound of its own, so the sink can
                load the gather in packets; every lane reads the same element as
                before. Disabled by default. Kernels where nothing can be sunk
                generate exactly the knob-off code.
            cute_grid_lane_jam: Interleave the lanes of a grid lane loop into
                the device loops it wraps: the lanes' copies of each
                statement run side by side, their loads of consecutive
                elements become one vector load and their grouped reduces
                one fragment reduce. The results are bitwise unchanged,
                except that the lanes' adds into a ``cute_privatize_atomics``
                copy are summed per cell before one shared-memory add (that
                knob leaves their order unspecified). Disabled by default; a
                lane loop the pass cannot prove independent across lanes
                keeps the knob-off code.
            cute_scratch_forwarding: Serve a later sweep's reload of what an
                earlier sweep stored into a kernel-local scratch tensor (a
                host ``torch.empty`` only the kernel's loads and stores
                reach) from the earlier sweep's registers, and drop the
                stores, the kernel argument and the allocation of a scratch
                tensor nothing reads any more.  The results are bitwise
                unchanged: the forwarded value passes through an opaque
                register move, as the reload did.  It saves the workspace's
                traffic but keeps its values live across the sweeps.
                Disabled by default.
            cute_share_invariant_operands: In a CTA of several row groups
                (``num_threads [R, T]``), load an operand indexed by the
                reduction lanes alone (a LayerNorm's weight and bias,
                ``w[:]``) once per CTA: the first group loads it into shared
                memory, every group reads it there after one CTA barrier,
                instead of each group loading it again.  The results are
                bitwise unchanged: each group reads the values the first
                group loaded with the same loads.  It saves the groups'
                repeated loads at the cost of the barrier and the staging,
                which lose on some layouts (eight groups a CTA, a single
                packet a lane).  Disabled by default.  It is live only at
                shapes that hold the persistent row on 2 or 4 one-warp rows
                a CTA at the row's 16-byte packet, whose row-invariant
                operands carry at least the bytes each row streams in, and
                where none of the staging's known declines applies on that
                layout (the kernel draws a dropout's random cutoff, has a
                side effect other than its loads and stores, reads an
                operand in the row's first reduction, stores a statistic of
                the row before an operand loads, or stores no row before its
                reductions, such as a residual sum, without which the
                staging measured slower); at any other shape it is
                normalized off, an explicit True included (with a warning).
                Where it is live, a one-row CTA, a looped row, an operand
                with a row term, a load the proofs do not cover and an image
                past the target's per-block shared memory keep the knob-off
                code.
            cute_pair_lane_math: Run the exps, erfs, log1ps, tanhs, exact
                divisions and fp32 products, sums, differences and fmas of
                adjacent vector lanes together as Blackwell's packed fp32
                instructions (sm_100): fewer instructions per element, at the
                cost of the registers the second lane holds early. Each paired
                operation returns the bits of its scalar form. The last bits of a
                result can still change: beside paired operations the compiler may
                fuse other products into other sums of the kernel. A sum or a
                difference that reads a quotient the kernel writes with ``/``
                stays scalar: the default fp32 division ends in a product,
                which the scalar code contracts into its reader (under
                ``Settings.cute_exact_division`` only a quotient by what
                may be a power of two does). The rounded division of a
                ``torch.mean`` is no such product. It also folds
                the maxima and minima of bf16 and f16 vector lanes as packed half2
                words.
                It applies to kernels with fp32 exps, sigmoids, erfs, log1ps,
                tanhs, divisions or arithmetic, or bf16/f16 max or min
                reductions, without ``fast_math`` or a matmul, and is on by
                default where it is part of the kernel's autotune search space;
                a kernel whose search space is another one (the register top-k
                selection's) has it off unless the config sets it. It does not
                apply under ``cute_guarded_lanes``, whose pass leaves packed
                pairs where they are.
            cute_end_idle_blocks: End a block at once whose stores would all
                be masked off, one past the end of its list in a kernel over
                lists of unequal length, say. It applies to a loop whose only
                effects are stores, each under an ``extra_mask`` that a block
                can tell to be false for its whole tile: comparisons of a
                tile's index with integers that the block shares (arguments,
                elements of integer tensors, sums of those), under ``&`` and
                ``|``. The blocks are launched one by one (``pid_type`` is
                ``"flat"`` or ``"xyz"``) and share no work in a cluster. The
                results do not change. Every other block waits for those integers
                before it loads anything else, so the option can cost a little
                where no block is idle. On by default where it is part of the
                kernel's autotune search space.
            cute_fixed_point_sums: Take the fp64 sums of bf16, fp16 or fp32
                elements' deviations from a pivot, and of their squares, in
                64-bit integers: each thread scales the elements it meets
                onto one grid, sums them exactly and converts once after
                its loop, where the fp64 statements round at each add past
                53 bits. Elements outside the thread's window (27 bits wide
                for 16-bit elements, 54 bits in two limbs for fp32 ones,
                raised over the largest element), infinities and NaNs take
                the fp64 statements, so every result is the kernel's sum
                with part of it exact and the adds of the rest in another
                order (a thread that holds more than 255 elements folds its
                integer sums into the fp64 ones in between). For GPUs whose
                fp64 unit is far slower than their integer units. Disabled
                by default; offered to the autotuner for kernels with an
                fp64 sum that hold a bf16, fp16 or fp32 tensor value. A
                binding whose code an AOT bundle without versions may hold
                keeps its fp64 statements under the option: the integer
                sums are calls of a runtime module that the bundle's export
                does not take.
            cute_fixed_point_fold: Under ``cute_fixed_point_sums``, fold the
                integer sums of fp32 values over a cell's warps in integers
                and convert the cell's total to fp64 once, where each thread
                converted its own sums and the kernel folded them in fp64.
                The threads of a cell start in one window around their pivot
                (with eight binades more room above it, and as many fewer
                below), and a warp whose threads still hold one window adds
                their sums exactly; a warp with a thread that raised its
                window, or that summed an element in fp64, folds in fp64 as
                before. A cell's sums are exact and rounded once where its
                elements lie in that window. An element below it that
                ``cute_fixed_point_sums`` alone would hold (2**-27 to 2**-20
                of its pivot's binade) is summed in fp64, as the kernel sums
                it without either option. For GPUs whose fp64 unit runs one warp
                instruction at a time, where every warp of a cell pays the
                conversions and the fp64 adds of the fold. Disabled by
                default; offered to the autotuner for kernels with an fp64
                sum that hold an fp32 tensor value, under
                ``cute_fixed_point_sums``, which it requires.
            cute_compensated_sums: Take the fp64 sums of fp32 terms that a
                loop adds to one accumulator a thread in three fp32
                registers: the fp32 sum, the sum of its rounding errors and
                the sum of that sum's rounding errors, the first two taken
                by error-free additions (thirteen fp32 instructions a term,
                no branch). A thread widens the three and adds them to its
                fp64 accumulator once every window of at most 1024 terms.
                Not exact, not bit for bit the fp64 statements' sum, and
                not at least as accurate as they are on every input. The
                first two registers are exact and the third rounds: a
                window's error is at most 2**-43 of its largest partial
                sum, the bound of the fp64 statements over 1024 terms, and
                its total takes two more fp64 roundings on its way into
                the accumulator. While the third register adds exactly
                the three hold the window's sum exactly, past the 53 bits
                of an fp64 accumulator; it holds 24 bits below its own
                magnitude and rounds away the error of a later, smaller
                term that the fp64 statements add exactly
                (one window of 1.0, 256 terms of 2**-24, 256 of 2**-40,
                -255/256 and 256 of 2**-56 is 2**-48 off, where the
                statements are exact). A thread whose fp32 partial sums
                leave fp32, or that meets an infinity or a NaN, runs the
                kernel's own fp64 loop, so those sums are the statements'
                bit for bit. For GPUs whose fp64 unit is far slower than
                their fp32 units. Disabled by default; offered to the
                autotuner for kernels with an fp64 sum of widened fp32 or
                16-bit float terms. A binding whose code an AOT bundle
                without versions may hold keeps its fp64 statements under
                the option: the registers' helpers are imports that the
                bundle's export does not take.
            cute_unswitch_selects: Run a loop once per value of a condition
                it does not change, where it selects on one: a
                ``torch.where(cond, a, b)`` (or ``extra_mask=cond`` loads)
                whose condition is a comparison computed ahead of the loop
                from values the loop does not write, such as the tile's
                row or channel. The loop is copied under the condition, and
                each copy keeps only the loads and the arithmetic of the
                side it takes, where the one loop loads the other side's
                packets from an in-bounds anchor and computes it on zeros.
                Every statement that is kept computes the value it computed
                before, in the same order. Only a loop whose statements are
                one thread's own is taken: values, loads and stores, no
                cross-thread reduce or barrier. A loop that calls the helper
                of another option's sums (``cute_compensated_sums``,
                ``cute_fixed_point_sums``) stays one loop: with both
                options the kernel has the sums' code. Disabled by default;
                offered to the autotuner for kernels with a select, inside
                a loop, on a condition from around the loop.
            cute_realign_reduction_rows: Run a rolled reduction's row loop
                on the 16-byte packet grid of its row. A reduction over a
                full slice (``x[tile, :].sum(-1)``, with or without stores
                along the slice) loads and stores packets only where every
                row starts on a packet boundary; rows of a length that is no
                multiple of the packet start off it (rows of 92842 bf16 are
                4 bytes apart modulo 16), and their loop moves narrower
                packets or single elements. With this option the loop
                starts ``shift`` elements ahead of the row, the elements its
                first element lies past a packet boundary, so every chunk
                is on the grid: a chunk inside the row moves whole packets
                of every tensor whose row has that phase, and the row's
                first and last chunks, or a chunk of a row whose tensors
                differ in phase, move by element. The elements, their
                arithmetic and the stored values are the same; a sum adds
                its terms in another order. Only a masked roll on one CTA
                whose trips are static, over tensors whose other strides
                are static, and not the loop of an argmin/argmax. Disabled
                by default; offered to the autotuner for kernels with a
                reduction, other than an argmin/argmax, that may roll along
                the rows of a tensor, and read as off (an explicit ``True``
                included) where every such row starts on a 16-byte packet
                boundary.  No row loop is shifted in code that an
                unversioned AOT bundle may hold, nor where a tensor the
                kernel stores through is not proven disjoint, for every
                call of the code, from the other tensors it names (two
                arguments that may be one memory), or is loaded or
                stored at more than one subscript (two planes of one
                output): the packets of a chunk load ahead of its
                stores, which flush behind its lanes. Such a config
                generates the code it generates without the option. The
                shift is counted from the row strides as they were
                traced, also those of a tensor the kernel allocates
                outside its device loops with a size that a plain number
                argument decides, which a kernel is not bound to: a
                later call with another number can then stop with a
                misaligned address.
            cute_lane_quotients: Take two fp64 quotients of values that
                every thread of a reduction's thread group holds (sums folded
                across the group, and fp64 arithmetic on them) by one
                division: the lower half of the group's lanes divides the
                first pair of operands, the upper half the second, and a
                shuffle hands each half the other's quotient. The quotients
                are the kernel's own divisions, bit for bit. For GPUs whose
                fp64 unit runs one warp instruction at a time, where a
                kernel's second division costs what its first does whatever
                the number of lanes that need it. Disabled by default;
                offered to the autotuner for kernels with two fp64
                divisions. A binding whose code an AOT bundle without
                versions may hold keeps its two divisions under the option:
                the pair is a call of a runtime module that the bundle's
                export does not take.
            cute_owner_epilogue: Run the statements behind a kernel's last
                fold across a thread group of several warps (the scalar
                arithmetic on the folded sums and the stores of its results)
                on one lane for each result, the fold's owner lanes, where
                every thread of the group ran them and stored the same
                values. The stores are the kernel's own, bit for bit; the
                warps without an owner lane skip the statements. For GPUs
                whose fp64 unit runs one warp instruction at a time, where
                fp64 statistics behind a fold occupy the SM once for every
                warp of the group. Disabled by default; offered to the
                autotuner for kernels with an fp64 sum or mean.
            cute_lane_unroll: Unroll factor (1, 2, 4, 8, 16) for per-thread
                lane loops: every unrolled lane's loads, the scalar loads of
                its vector loop included, issue before the first of them
                computes, except one that a store, an atomic, a barrier, a call
                whose effects are not known or an address computed in a loop or
                a branch keeps in its place,
                and a vector loop's scalar loads issue before the
                stores it makes after them even when the lane loop has a
                single trip or stays rolled. It takes the row lane loop of a
                sunk vector nest (with cute_vloop_sink), else the lane loops
                of tile axes the config gives fewer threads than elements, of
                looped reductions whose chunk spans more than one vector per
                thread and of persistent reduction rows their threads do not
                cover; kernels where no loop takes it generate exactly the
                knob-off code. For a row of static length that the kernel scans
                (``torch.cumsum(x[r, :], dim=1)``) with a vector width above 1,
                it is the number of vectors that a thread holds in one round of
                the scan, of up to 32 elements: the thread scans them in its
                registers, and the threads combine once a round. A lane whose
                packets load under a guard (the complete fragments of a
                gathered tile) loads them predicated on that guard in the load
                phase: no memory is read where the guard is false. That needs
                every tensor the kernel stores through proven apart from its
                other tensors for every call the code serves; elsewhere such
                packets stay in their branch. A persistent row whose explicit
                thread count,
                at most a warp, walks its static extent in whole lanes keeps
                that layout under the knob beside a tile axis of several rows
                per CTA (the rows in registers), in a kernel none of whose
                memory accesses can need an order across threads. That test
                is conservative: a tensor the kernel writes must be touched
                by that one store only or by atomics alone, and must share
                no buffer with another tensor the kernel accesses (a row
                written in place rolls). Without the knob, with more threads,
                under cute_vloop_sink or in any other kernel, such a row is
                rolled in chunks of the threads the tile leaves. With the loads
                apart from the arithmetic, LLVM may contract into one FMA a
                float multiply and add that the knob-off code rounds
                separately (a product feeding an add
                whose other operand is a masked load stays in that load's
                branch there), so float results can round differently, and so
                can values computed from them (a comparison, an integer cast,
                an argmax). Integer and boolean values that do not depend on
                such arithmetic, masks drawn from Philox words included, do
                not change.
            cute_spare_warp_row_prefetch: On SM100, allow idle warps in a
                cooperative CTA to prefetch an aligned, contiguous BF16 matrix
                row into L2 while the first warp reduces it. The row must be
                immutable and fully in bounds. Off when omitted.
            cute_unrolled_lane_packets: Load the lanes that cute_lane_unroll
                issues first as packets where a thread's lanes are
                neighbours in memory: a run of 2, 4 or 8 element loads of a
                bf16 or 32-bit tensor (16 bytes at most) becomes one load at
                the run's first lane, under that lane's guard (no memory is
                read where it is false), when the run's lanes are proven to
                share the guard and to lie one element apart from an aligned
                address (a flat tile over an NCHW channel's (n, h, w)
                elements, a tile along a contiguous dim). The lanes hold the
                values the element loads read, so the kernel computes the
                same bits; a kernel without such lanes generates exactly the
                knob-off code. Disabled by default; offered to the autotuner
                for kernels without a matmul that load a bf16 or 32-bit
                tensor through a computed or gathered coordinate or under an
                extra mask.
            cute_unpadded_rows: Run a persistent reduction row whose static
                length is not a power of two unpadded and unmasked when the
                config gives it a whole number of warps that one vector per
                thread covers exactly (768 = 96 threads x 8): the multi-warp
                vector row, combined across warps through shared memory,
                instead of one warp walking the padded row in masked scalar
                lanes. Normalized away where no row has such a layout; a row
                an ``hl.reduce`` reduces keeps its padded slots, which fold
                the reduce's ``other``. A kept row that the code generator
                then runs on another row's threads (a full slice beside
                another) refuses the config. A resident reduction does not
                read the knob: it runs its row unpadded whenever the config's
                threads tile it in whole lanes. Off by default.
                The sums run in another order (a fold of each thread's vector,
                then across lanes and warps, rather than across 32 scalar lanes
                and one warp), and without the masked loads' branches LLVM may
                contract float multiply-adds differently, so results can differ
                from the padded row's by more than an ulp.
            cute_bool_byte_packets: Load a bool row that a looped reduction,
                or a persistent row of vectors that has no ``reduction_loops``
                slot, reads along its reduction dim as byte packets: one
                integer of 2, 4 or 8 bytes per lane, each element a byte
                compared against zero, instead of one byte load per element.
                The packets cost fewer instructions and load requests; where a
                later sweep reloads the row from L2, the faster first sweep
                can leave less of it there. Results are bitwise unchanged. Off
                by default; offered to the autotuner for kernels whose looped
                reduction, or persistent row without a ``reduction_loops``
                slot, reads a bool row.
            cute_uniform_lane_compares: Compare a vector's lane base, once per
                vector, instead of each lane where a lane index meets a
                bound that is a multiple of the vector width (a chunk's tile
                mask, the bounds of a de-linearized ``x[r // hw, r % hw]``):
                no lane reaches the next multiple.  Both multiples are
                proven on the generated code (constants, constexpr extents,
                block sizes); a bound only known at run time, as under
                dynamic shapes, keeps the per-lane compare.  The knob also
                gives a Python remainder by a positive constant a known
                factor, so quotients and remainders of one (``(e % 64) //
                32``, ``(e % 64) % 32``) take the vector base's as well;
                those are exact integer identities, behind the knob only so
                that the code with it off is the code without it.  Integer
                and boolean results, masks included, do not change.
                Its only numeric effect is FMA contraction where per-lane
                selects kept products unfused: with the masks one value per
                vector, LLVM may fuse into one FMA a float multiply and add
                that the knob-off code rounds separately, and those
                elements can differ by about one ulp.  Off by default;
                offered to the autotuner on kernels with CuTe lane loops.
            cute_tail_peel: Run a device loop's complete tiles apart from its
                partial last tile (a static extent that is not a multiple of
                the tile, such as an odd vocabulary) so that their lanes load
                8- or 16-byte packets instead of masked scalars; the last tile
                keeps its masks.  Each value is computed as before, from the same
                elements in the same order; like ``cute_uniform_lane_compares``
                its only possible numeric effect is FMA contraction where
                per-lane selects kept products unfused.  In a nest that
                ``cute_vloop_sink`` interchanged, whose lanes load predicated
                packets already, the complete tiles load them unpredicated
                (under the same cache hints) and drop the selects of every
                mask that the loop's bounds, the launch shape and the
                launch's block grid imply (the grid where it is exact: static,
                or over input sizes the bound kernel is specialized on), the
                kernel's own index masks included; tiles that divide the
                extent are unmasked without a split.  Off by default;
                offered to the autotuner on kernels with an ``hl.tile`` loop
                over a static extent that loads a float tensor along its tile
                and no matmul, and elsewhere rejected (an explicit False is
                dropped).
            cute_fold_valid_groups: Where a tile loop folds its tiles'
                ``hl.reduce`` into loop-carried values with the reduction's
                own combine function (a carried fold, which CuTe lowers as
                one reduction over the loop), emit each group of trace-time
                lanes (``cute_lane_unroll``, and the vector lanes of the
                packets that ``cute_vector_widths`` gives the tile) twice:
                one copy for a group in
                which every index condition its lanes test holds (the masks
                of a partial tile and of the loads, the conditions of
                ``torch.where``), with those selects resolved and the
                constants they leave folded through the combine, and the
                general copy for any other group.  Every element is folded
                as before, in the same tree.  A select that the general
                copy runs on the device hands on a value of the device of
                its operand's type; wherever such a select stood, the
                second copy holds a value of the device too (the operand
                that the resolved select keeps, a node of the fold's tree,
                a literal that is folded from them, each rounded to its
                type as the select rounds it), so the CuTe DSL never
                computes with a constant when it traces the kernel where
                the general copy computes on the device.  Constants are
                folded here only where the device computes the same value:
                an add, a subtraction, a product, a negation or a
                comparison of fp32 constants whose operands and result fp32
                holds exactly, of fp64 constants (Python's doubles round as
                the device's) and of integers within Int32, a division by a
                power of two, and a select on a constant condition (one
                on a bare constant of a CuTe DSL type stays as it is
                written, as the general copy has it).  A
                group with an index condition that Python decides when the
                kernel is traced, or that is a constant of a CuTe DSL
                type, runs the general copy alone.  So like
                ``cute_tail_peel`` its only possible
                numeric effect is FMA contraction where selects kept
                products apart.
                Offered to the autotuner on kernels with a carried fold
                over a tile whose block size a config sets, and rejected on
                any other kernel (an explicit False is dropped; a fold over
                a tile of a fixed block size is lowered the same way but
                has no knob).  Off in the option's own default; where the
                fold's layouts are seeded, the first seed is the default
                config and turns it on.  A config that sets it where no
                fold's lanes are unrolled or loaded as packets is
                normalized to off.
            cute_guarded_lanes: Run the loads and the arithmetic of a tile's
                lanes under the guard of the stores they feed, so a thread
                that the tile masks turn off (a partial last tile, a block
                with more threads than the extent has elements) skips them
                instead of loading from an in-bounds anchor and computing a
                value no store writes.  Selects and load predicates that the
                stores' guard implies are dropped; a packet whose mask the
                guard does not imply (a padding ``extra_mask``) loads
                predicated and reads as zeros where masked off, instead of
                through one select per lane (an fp16 packet never loads
                predicated: the assembler widens the wrong half of a
                predicated packet's word for an fp16 lane without a select,
                so it keeps its plain load and the selects the guard does
                not imply), as do the masked packets of a row that
                ``reduction_loops`` rolls, only packets of 8 bytes or more, of
                tensors that no store or atomic of the kernel may write, and in
                rows whose length is a known multiple of the packet; and a
                gathered coordinate that the masks of its tiles keep inside its
                dim carries no bound of its own.  Every stored value is computed as before from
                the same elements; like ``cute_uniform_lane_compares`` its
                only possible numeric effects are FMA contraction where
                per-lane selects kept products unfused, and which NaN (its
                sign and payload bits) a NaN result is: without the selects
                an fp32 chain over widened half-precision lanes can run in
                half-precision instructions.  Off by default;
                offered to the autotuner on kernels without a matmul that
                have a load through a computed or gathered coordinate or
                with an ``extra_mask``, and elsewhere rejected (an explicit
                False is dropped).
            cute_indexed_packets: Load a packet instead of single elements
                wherever the lowered index is proven to step by one over a
                vector's lanes from a multiple of its width, whatever the
                index is made of: a transposed row
                (``x[64 * (r // 32) + r % 32]``), a row at a loaded base
                (``x[1024 * idx[tile_y][:, None] + r]``, also where a
                negative ``idx`` wraps), and in a row that
                ``reduction_loops`` rolls a part of a cat, whose mask
                (``r < 4096``, ``r // 256 < 16``) is one value for the
                packet.  (A tile and a persistent row under a mask load such
                packets without it.)  In a rolled row the lanes of a vector
                load in several narrower packets where an index steps by one
                over fewer of them: in pairs for ``x[32 * (r // 30) + r %
                30]``, blocks of 30 elements at a pitch of 32, and an index
                that the row, its tile and constants keep inside the tensor
                is not compared with its size.  Only for
                tensors that no store or atomic
                of the kernel may write: every other one keeps its loads.  The
                same elements are read, so every value is unchanged.  A packet
                that is mostly masked off (one small part of a wide cat) can
                cost more than the elements it replaces, which the branch
                around each of them skips.  Off by default; offered to the
                autotuner on kernels that load along a reduced or copied row
                through an index tensor or, in a row that ``reduction_loops``
                can roll, with an ``extra_mask``, and elsewhere rejected (an
                explicit False is dropped).
            cute_fmnmx_extrema: Lower an fp32 ``torch.maximum`` /
                ``torch.minimum`` (and the ``relu`` and ``clamp`` beside it)
                to the single NaN-propagating instruction the extremum
                reductions use (FMNMX.NaN) instead of two compares and a
                select per element; over widened bf16 / fp16 lanes the
                assembler then folds the maxima into packed half-precision
                instructions.  NaN results are NaNs in the same places;
                which NaN (its sign and payload bits) is not part of the
                result and can differ.  The sign of a zero
                result can differ: the instruction orders ``-0.0`` below
                ``+0.0`` (IEEE 754-2019 maximum / minimum), where the
                compare-and-select form returns one of its operands by
                position, so ``maximum(-0.0, +0.0)`` is ``+0.0`` in either
                operand order.  Off by default; offered to the autotuner on
                pointwise kernels (no reduction, matmul or atomic) with an
                fp32 ``torch.maximum`` or ``torch.minimum`` of two tensors,
                and elsewhere rejected (an explicit False is dropped).
            cute_predicated_element_loads: Load a single element under a
                mask (a gathered or computed coordinate with an
                ``extra_mask``) with one predicated instruction instead of a
                load inside a conditional, which compiles to a branch around
                the load.  Where the load's only reader is a select under the
                same mask against a constant the element type holds exactly
                (``torch.where(mask, hl.load(x, [...], extra_mask=mask),
                -inf)``, also through widening casts), the load leaves that
                constant where the mask is false and the select is dropped.
                Every stored value is computed as before from the same
                elements; without the selects an fp32 chain over widened
                half-precision elements can run in half-precision
                instructions, so which NaN (its sign and payload bits) a NaN
                result is can differ, as under ``cute_guarded_lanes``.  A
                masked load whose address is not plain arithmetic, or whose
                element is not a 2-, 4- or 8-byte float or signed integer
                (a byte, a bool, an unsigned integer), keeps its
                conditional.  Off by default; offered to the autotuner on
                pointwise kernels (no reduction, matmul or atomic) with an
                ``hl.load`` under an ``extra_mask`` whose last subscript is
                a scaled or gathered coordinate (not a tile or a tile
                shifted by a constant, nor a row offset plus a tile's index
                into a tensor that vector lanes load in packets), and on
                kernels with a reduction and no matmul that load one tensor
                at subscripts a constant apart (the taps of a window,
                such as a 2 x 2 average pool's ahead of a BatchNorm's
                statistics), or, where ``cute_early_sweep_loads`` is
                offered, that load any tensor through a gathered or computed
                coordinate or under an ``extra_mask`` (the element loads the
                early sweep issues beside the reductions' own are masked
                where the row pads), and elsewhere rejected (an explicit
                False is dropped).
            cute_early_sweep_loads: In a reduction that sweeps its rows
                several times, load an operand that only a later sweep reads
                (the residual a BatchNorm adds to its normalized rows) in the
                first sweep, beside the loads the reductions read, and keep
                it in registers until the later sweep, instead of loading it
                after the reductions.  The same elements are read, so every
                value is unchanged; a load the register cache cannot take
                (``cute_reduction_reloads`` ``"gmem"``, a store in between
                that may write the element) stays in the later sweep.  Off
                by default; offered to the autotuner on kernels with a
                reduction and no matmul that load a tensor no reduction reads,
                indexed by the reduction dimension and every dimension of the
                grid (not a tensor every tile along a grid dimension shares),
                and elsewhere rejected (an explicit False is dropped).
            cute_cached_gathers: In a reduction that sweeps its rows
                several times and caches its first sweep's loads in
                registers (``cute_reduction_reloads``), also cache a gather
                through a loaded index (an embedding row, a relative-position
                bias) for the later sweeps that gather through the same index,
                instead of gathering again in each sweep.  The same elements
                are read, so every value is unchanged; the gathered values
                stay live across the sweeps, which can cost occupancy.  Off by
                default; offered to the autotuner on kernels with a reduction
                and no matmul that load through a value they load, and
                elsewhere rejected (an explicit False is dropped).
            cute_realign_packet_loads: Load a vector lane loop's elements in
                packets where a row does not start on a packet boundary (an
                input whose row stride is not a multiple of the packet, such
                as ``[N, C, 3025]`` bf16), instead of one element at a time:
                the two aligned packets that cover the lanes, shifted into
                place.  The loaded values are unchanged and only bytes
                between the tensor's first and last element are read (in
                a view with gaps between its rows, such as ``buf[:,
                :1021]``, also bytes of the gaps, whose values are
                dropped).  A loop whose loads are masked to
                complementary ranges of an index (the inputs of a
                concatenation; an index the kernel computes, not a value
                it loads) is split on the bound first where a part
                then takes such packets, so that each part loads its own
                input in packets.  Off by default;
                offered to the autotuner on pointwise kernels (no reduction,
                matmul or atomic) whose ``hl.tile`` loop loads along its
                tile from a float16, bfloat16, float32, int32 or uint32
                tensor of two or more dimensions, and elsewhere rejected (an
                explicit False is dropped).  It has an effect where the
                tensor's sizes and strides are static, the lanes hold
                eight bytes or more and some stride is not a multiple of
                the lanes: sixteen bytes for a loop of one sixteen-byte
                packet, the lanes' bytes for a loop of two (its fragments
                are aligned as a whole).  A loop gets such packets only
                where every tensor the kernel stores through is proven
                not to share storage with any other tensor of the kernel
                (not a kernel with a stack tensor): its loads then all
                run ahead of its stores, where the element loop ran them
                in turn.  And only in a kernel whose tensors every call
                has with the layout that was traced: arguments, passed
                on as they came, and tensors that the kernel makes ahead
                of its device loops by sizes that its binding is keyed
                by (a literal, a size of a tensor; ``torch.empty_like``),
                in host code that does no more than that and name
                sizes.  The packets rest on a tensor's base, strides and
                extent as they were traced, and a tensor that the kernel
                sizes by a number of the call or a module's value, picks
                or resizes there can differ from the trace at a later
                call.
            cute_merged_flat_packets: Load a flattened tile's elements in
                packets from a tensor that the tile does not cover where a
                packet crosses the tile's innermost dim (the inputs of a
                concatenation along the channels, tiled as ``[N, C, H * W]``
                with ``H * W`` not a multiple of the packet, such as 3025
                bf16), instead of one element at a time behind a division
                and a remainder: where the tensor is contiguous across the
                dims a packet crosses, it is addressed by the remainder of
                the tile's flat offset over those dims, and a bound on an
                outer dim's index (the channel range of an input) is a
                bound on that remainder, one value for a packet.  The
                loaded values, the masks and the addresses are unchanged.
                Off by default; offered to the autotuner on pointwise
                kernels (no reduction, matmul or atomic) whose ``hl.tile``
                loop over two or more dims can flatten and loads along its
                last dim from a float16, bfloat16, float32, int32 or uint32
                tensor of two or more dimensions, and elsewhere rejected (an
                explicit False is dropped).  It has that effect where the
                config flattens the tile with vector lanes that the last
                dim's extent is no multiple of, the tensor's strides are
                static and its rows follow one another without a gap, the
                lanes divide the extents the packet's remainder is taken
                over and each bound on it, and the launch's extents are
                proven.  It also reads an outer index that the lanes of a
                flattened tile share (a quotient of the tile's offset) as
                the integer it is, so the elements such a tile stores into
                a tensor it does not cover (an output of more channels than
                the tile walks) become one packet, whether or not a packet
                crosses the last dim.  A lane loop that both loads and
                stores takes these packets only where every tensor the
                kernel may store through is proven not to share storage
                with any other tensor of the kernel, as for
                ``cute_realign_packet_loads``: its loads then all run
                ahead of its stores.  And as for that option, only in a
                kernel whose tensors every call has with the layout that
                was traced, and not in a loop that accesses a view the
                kernel makes outside its device loops: the packets rest
                on a tensor's base and strides as they were traced.
            cute_store_packet_tiers: Store a vector lane loop's elements in
                narrower packets where a row fails the full packet's
                alignment check at run time (an output whose row stride is
                not a multiple of the packet, such as ``[rows, 30522]``
                bf16), instead of one element at a time with scalar reloads:
                sixteen-byte packets where the row is aligned to them, then
                packets of half the elements, each tier under its own guard,
                down to two elements (four bytes of a 16-bit dtype, eight of
                a 32-bit one), and the scalar loop last.  A load along the
                tile from rows that fail the check (an input of the stored
                rows' stride) takes the
                narrower packets of its tier too, where it would otherwise
                send the row to the scalar loop: in a loop that also
                stores, only where every tensor the kernel may store
                through is proven not to share storage with any other
                tensor of the kernel (its loads then all run ahead of its
                stores), and not in code that an unversioned AOT bundle
                may hold.  A loop that loads the tensor it stores keeps
                its whole-packet load.  Nor does a load narrow in a loop
                that accesses
                a view the kernel makes outside its device loops, or in
                any loop of a kernel that does more than read its tensors
                there: such a tensor can be placed by a number of the
                call, and a packet rests on its base and strides as they
                were traced.  Nor in a loop that accesses a tensor which
                not every call has with the layout that was traced: the
                loop's tensors are arguments, passed on as they came, and
                tensors that the kernel makes ahead of its device loops
                by sizes that its binding is keyed by (a literal, a size
                of a tensor; ``torch.empty_like``), in host code that
                does no more than that and name sizes.  A tensor that the
                kernel sizes by a number of the call or a module's value,
                picks or resizes there can differ from the trace at a
                later call.  The stored values
                and their order are unchanged.  Off by default; offered to the
                autotuner on kernels with a one-axis ``hl.tile`` loop inside
                the kernel's outer ``hl.tile`` loop that stores along its
                tile into the last dimension of a float16, bfloat16,
                float32, int32 or uint32 tensor of two or more dimensions
                and no matmul, and elsewhere rejected (an explicit False is
                dropped): the outer loop's own tiles do not open it, though
                their stores take the narrower packets too once it is on.
                Read as False in a config that gives no such loop vector
                lanes of four or more elements (two elements are already
                the narrowest packet); where the stored tensor takes no
                packet of those lanes (a view that is not unit-stride along
                that dimension, or whose base is off the packet's
                boundary); and where its row strides align every row to
                them, so that no check can fail.
            cute_defer_tile_reduce: Combine a carried tile sum across the
                threads once, after its ``hl.tile`` loop, instead of once per
                tile: in ``for tile in hl.tile(n): acc = acc + x[tile].sum(0)``
                each thread keeps the partial sum of its own elements through
                the whole loop, and the warp shuffles (or the shared-memory
                round) that combine the threads run once after it.  This
                changes the summation order: per-thread partial sums accumulate
                across the tiles before the single cross-thread combine, the
                order TorchInductor's looped split reductions use, where the
                knob-off code adds each tile's combined sum to the carried
                value.  The result differs by the rounding of another
                summation order, for which no bound independent of the length
                holds: each order's rounding error is at most ``n - 1`` unit
                roundoffs times the sum of the addends' magnitudes for ``n``
                addends (to first order), so the two results can differ by
                up to twice that, more the more elements are summed and by
                far more than the last bits where the addends cancel.  Only
                fp32 and fp64 sums added to a carried value of their own
                dtype are deferred; integer and half-precision sums stay per
                tile.  Off by default; offered to the autotuner on kernels
                with an ``hl.tile`` loop whose reductions over its tile are
                all such sums, each read only by its carried add, the carried
                value read nowhere else in the loop, and no matmul, and
                elsewhere rejected (an explicit False is dropped).  Where the
                config puts one thread on the tile (nothing to combine),
                gives each thread one element of the tile (as many threads as
                the tile is long) or folds the tile's lanes as vector lanes,
                the knob leaves the code as it is.
            cute_accumulate_stores: Run the stores of a reduction's loop
                that read no reduction result (``out[tile_r, tile_x] = y``
                beside ``acc = acc + y.sum(0)``) in the pass over a thread's
                elements that accumulates the reductions, with the values they
                store, instead of in the pass after the reductions combine,
                which computes those values a second time.  Each element is
                then computed once and stored in the order the loop gives it,
                but a store between one element's loads and the next one's
                holds the next element's loads behind it (the compiler cannot
                prove that they read other memory), unless the element loop's
                loads are issued ahead of it as vector packets.  It therefore
                takes effect only with ``cute_vloop_sink`` and a vector width
                of two or more: a searched config without them normalizes it
                off, and an explicit request is an error.  The stored
                values are bitwise the same; a sum can differ in its last
                bits, since a product the knob-off code reads once (in the
                accumulate pass) contracts into the accumulating add as an
                FMA, and one the store also reads stays rounded.  Off by
                default; offered to the autotuner on
                kernels with a store in the body of an ``hl.tile`` loop that
                also reduces, whose value reads no reduction of that body, and
                no matmul, and elsewhere rejected (an explicit False is
                dropped); a reduction over a whole rdim keeps its consume
                pass's values in registers with ``cute_reduction_reloads``
                instead.  A store into a tensor that another access of the
                loop may touch stays in the later pass.
            cute_staged_store: Write a pointwise kernel's output through a
                shared-memory image of each block's tile: the threads store
                their elements into the image, meet at one barrier, and
                flush it as 16-byte packets, each warp writing 32 consecutive
                packets, so that every 32-byte sector of the output is sent
                to L2 once however the threads' own elements lie in it.
                Several outputs get an image each and share the barrier.  For
                a kernel whose loads are contiguous along one tile and whose
                stores along another (an unfold or sliding window, ``out[n,
                k] = x[n + c * k]``) this is what lets the loads be packets.
                The values and the elements written are those of the
                knob-off code; the flushed packets take the default cache
                policy whatever ``cute_store_policy`` says, so on a staged
                kernel that option changes nothing.  Applied only where the
                generated kernel is proven to write one contiguous,
                16-byte-aligned span of each output per block, each
                element once, into a tensor that no load or other output can
                alias, at static shapes; a block with a partial tile keeps
                its direct stores, and where the proof fails for one output
                the code is the knob-off code.
                One barrier and ``tile elements x element size`` bytes of
                shared memory per block and output, plus gaps of one to four
                packets where the output's own layout would send a warp's
                stores to one shared-memory bank (rows a multiple of 128 bytes
                apart): at most 48 KiB in total, gaps included.  Off by default;
                offered to the autotuner on kernels with static shapes that
                gather a flattened tensor along one tile and store along
                another, and on pointwise kernels that store tensors of
                rank 3 or more, every dim a tile's, beside a load over the
                same tiles (the structure of a layout change such as NCHW
                to channels-last, which the knob is for; there the
                autotuner searches ``cute_vloop_sink`` too), for bf16, fp16,
                fp32, int16 or int32 tensors, without a matmul, and
                elsewhere rejected (an explicit False is dropped).
            cute_staged_load: Stage transposed loads and uncoalesced scalar
                stores of a pointwise kernel, or of one that reduces over a
                slice, through shared-memory images of
                each block's footprint: for staged inputs, the block copies
                each box into shared memory with coalesced 16-, 8-, or 4-byte
                packets (or bank-padded scalars when the row stride or masked
                extent is narrower), batching packet loads ahead of
                shared-memory stores (up to 64 bytes in flight) for masked,
                multi-tensor, and batch-loop fills, meets at a barrier, and
                each load reads its element from the image (with XOR swizzling
                on vector fills and optional thread relabeling and CTA
                reordering so stores coalesce); a thread whose loads are one
                aligned run of at most 64 bytes of an image row, of 1, 2, 4, 8,
                ... packets a row, reads them as 16-byte packets.  Where the
                compiler proves that the threads of every warp read whole blocks
                of 8 by 8 values of 2 bytes, in unrolled loops and from every
                image of the kernel, the hardware may transpose them.  For
                dual-layout kernels that also emit uncoalesced scalar stores to
                a disjoint output tensor never read by the kernel (or when only
                such stores qualify), each thread writes into a shared-memory
                store image, meets at a flush barrier, and flushes coalesced 16-
                or 8-byte packets back to global memory (narrower flushes are
                declined).  Where no
                box is staged and a block's loads of a tensor overlap (the taps
                of a pooling or stencil window, in a tile of whole planes), the
                block copies the span they read in aligned 16-byte packets,
                from the packet boundary at or below its first element, and
                each load reads its element from that image.  The values
                loaded, computed, and stored match the knob-off code but for
                FMA contraction.  The
                box forms apply where the generated kernel is proven to read
                or bijectively write an exact rectangular box (unmasked, or
                with proven upper-bound masks) of each staged tensor with no
                alias conflicts; single-row boxes stage only with unmasked
                16-byte packets, and batch-loop staging allocates shared
                memory once above the loop and inserts the required
                per-iteration barriers.  The span form applies where two or
                more statements load the tensor, under any masks, a block's
                loads are at least one and a half times the distinct
                elements they read, those elements are at least half of the
                span they lie in, and the tensor is not written and is
                proven disjoint from every tensor the kernel writes; not in
                code that an unversioned AOT bundle may hold, and not for
                a view the kernel makes outside its device loops or a
                tensor that not every call has with the layout that was
                traced (one that the kernel sizes by a number of the call
                or a module's value, picks or resizes there, as for
                ``cute_store_packet_tiers``): a number of the call can
                place or size such a tensor otherwise than it was
                traced.  Nor in a kernel that
                reduces over a slice of a transposed tensor, which keeps
                the tile form's staging alone.
                Where the proof fails, the code is the knob-off code.  Costs
                one barrier for load-only staging plus a flush barrier when
                stores are staged (two per iteration in batch-loop mode, or
                three if a staged load follows the last staged store), and the
                aligned shared-memory image bytes per staged tensor (including
                scalar row padding when applied).
                Off by default; offered to the autotuner on kernels with
                static shapes and without a matmul that load a tensor (bf16,
                fp16, fp32, int16 or int32) contiguous along another tile than
                a store, or that reduce over a slice of tensors contiguous
                along different dims, one of them of these dtypes. Beside a
                reduction the kernel needs one root loop and no atomic. Ahead
                of the loop, and for its sizes, the host code may hold only
                literals, tensor arguments with their sizes, strides, dtypes
                and devices, their views by the methods ``view``, ``reshape``,
                ``flatten``, ``t``, ``transpose``, ``permute``, ``squeeze``,
                ``unsqueeze`` and ``detach``, ``torch.promote_types``, and new
                tensors by ``torch.empty``, ``zeros``, ``ones`` and ``full``
                with a ``dtype`` or by their ``_like`` forms: no subscript
                (``x.size(0)``, not ``x.shape[0]``), no arithmetic and no
                comparison (``assert x.size(0) == n``). Behind the loop it may
                only read its tensors. Each launch runs this code again, and
                other code could place a tensor elsewhere than the binding has
                it.
                Dropped from the config of another kernel with static shapes
                and without a matmul, so that bindings with different strides
                can share one config, and elsewhere rejected (an explicit
                False is dropped).
            cute_wide_packet_hints: Carry the ``l2_last`` / ``l1_l2_first`` /
                ``l1_l2_last`` load eviction policies onto 32-byte CuTe packets
                (``cute_vector_widths`` 8 for fp32, 16 for bf16/fp16) through
                one 256-bit cache-hinted load; SM100+ with CUDA 13 or newer,
                elsewhere inert. Off by default: a hinted 32-byte packet then
                loads without the hint, as it always has. The autotuner sets
                it on every config it tries that names one of those policies.
            cute_scalar_load_hints: Carry ``load_eviction_policies`` onto the
                CuTe loads of single 4- and 8-byte elements (a gather, a lane
                on a strided dim) in full: the element loads of a tensor take
                the first ``l2_last`` / ``l1_l2_first`` / ``l1_l2_last`` its
                load slots name, and a hinted element load under a mask
                becomes one predicated load. Off by default: an L2 policy
                then reaches packets only and a masked hinted element keeps
                its conditional, as they always have. The autotuner sets it
                on every config it tries that names a policy an element load
                takes (any but ``nc_l2_first``).
            cute_narrow_load_hints: Carry ``load_eviction_policies`` onto the
                CuTe loads of single 2-byte elements (bf16, fp16, int16): the
                element loads of such a tensor take the first policy its load
                slots name (``first`` / ``last`` / ``streaming`` / ``l2_last``
                / ``l1_l2_first`` / ``l1_l2_last``), a masked one as one
                predicated load. A tensor one of whose loads spells out its
                own policy (``hl.load(..., eviction_policy=...)``) takes none.
                Off by default: those loads then go without a hint, as they
                always have. The autotuner neither searches nor sets it (an
                LLM-guided search drops it from the configs it proposes
                unless the search's ``autotune_config_overrides`` name it):
                the hinted 2-byte load costs instructions of its own and has
                measured slower than the plain one.
            cute_pointer_packets: Move the elements of a stack tensor
                (``hl.stacktensor_like``: rows at addresses the kernel reads
                on the device) in packets where a vector lane loop walks them
                (``cute_vector_widths``), as the lanes of an ordinary tensor
                already move: loads and stores of up to 16 bytes instead of
                one per element. Nothing is known about such an address when
                the kernel is compiled, so what an ordinary tensor has proofs
                for is checked at run time, for the lanes of one thread at a
                time: the address is a multiple of the packet's bytes, and
                the bytes a store writes are apart from the bytes of every
                other access of the loop that no proof separates from it.
                Two accesses that each move those lanes as one aligned
                packet of the same size are the same bytes or apart, so the
                second check is skipped for a packet that is loaded before
                it is stored and for two packets stored one after the
                other: there the packets do what the elements do. (A packet
                loaded after a store of the loop keeps the check.) Lanes
                that fail a check are moved one element at a time, as
                before; under ``cute_store_packet_tiers`` a store that is
                not aligned to its packet takes narrower packets first.
                Values and their order are unchanged. Off by default: the
                lanes of a stack tensor then load and store single elements,
                as they always have. The autotuner sets it on every config
                it tries that gives vector lanes to a kernel with an access
                of a stack tensor whose elements those lanes pack (16- and
                32-bit floats and 32-bit integers), a kernel with a matrix
                multiply apart; where the lane loop of such a config takes
                no packets (another access of the loop keeps it scalar) the
                option changes nothing. A load of unsigned 32-bit integers
                keeps its element loads: the backend reads one as the signed
                integer of its width. It acts in a
                kernel with static shapes whose index type is ``torch.int32``
                (``index_dtype``, declared or chosen for the arguments) only:
                under ``static_shapes=False`` or another index type, 64-bit or
                narrower (which the backend widens to 32 bits), the autotuner
                does not set it, and the lanes of a stack tensor
                keep their element loads and stores under every config.
            cute_asm_packets: Keep the packets of a vector lane loop
                (``cute_vector_widths``) whose arithmetic has inline assembly
                (``hl.inline_asm_elementwise``) that is declared pure and is
                scalar arithmetic on registers alone: no memory operand, no
                branch, no special register. Such a call computes one lane's
                value from that lane's values, as any other arithmetic does,
                and stays as written, once per lane; the loads and stores
                around it move in the packets a loop without the call takes.
                Values and their order are unchanged. The loops it concerns
                are all but those the plain packet staging takes first, and
                those with ``hl.rand``, which another pass owns. That
                staging runs only in a kernel of pointwise facts and takes
                only a loop of 4, 8 or 16 lanes with ordinary loads, one
                store that no other lane loads and no packed call (``pack``);
                what it takes, it takes around unpacked assembly with or without
                the option. Off by default: in every other loop (rows of a stack
                tensor, a packed call, two lanes, a kernel without pointwise
                facts, among those the staging declines) such a call keeps
                the loads and stores to single elements, as it always has.
                A product that rounds on its own, ``mul.rn`` over two
                registers, needs no option in a kernel whose tensors every
                call has with the layout and the type of the first one: it
                moves in packets as ``*`` does. That holds if the wrapper has
                only root loops, names for sizes and names for tensors that it
                makes by sizes of its arguments, as ``torch.empty_like(x)`` or
                ``x.new_zeros((x.size(0), 64))``. With static shapes it may
                have views by such sizes and slices by literals, too. (Sizes
                are literals, constexpr arguments, what ``x.shape``,
                ``x.numel()`` and the like give, and sums, products and
                quotients of them. A name may also hold a number of the call, a
                block size or a tunable, but no tensor may be made by one, and
                numbers read from globals of the module do not count: a later
                call can have another one.) In any other
                kernel, such as one that takes its tensors in a list, it is
                one of the calls above: a loop that the staging declines and
                whose last packet can be partial keeps single elements, unless
                the option is on for other assembly of the kernel.
                A loop that takes its packets around either kind of call keeps
                the masks of its loads and stores as the run-time values they
                are: where a loop without assembly drops a select whose mask
                is known to hold, this one keeps it, since assembly cannot
                take the constant such a mask would become. The
                autotuner sets it on every config it tries that gives vector
                lanes to a kernel with such assembly and no matmul; for a
                kernel with a matmul it leaves the option out, and a config
                keeps the value it names. A kernel without such assembly
                (and without a matmul) renders the same code with or without
                it, and a config that turns it on there is the config that
                does not; so is, in a kernel with such assembly, a config
                that turns it on without vector lanes. A binding whose code
                an AOT bundle without versions may hold keeps the single
                elements around both kinds of call, with the option too: the
                bundle runs the code for inputs at any address, and the
                packets need an aligned one.
            cute_scan_warp_totals: Controls how a scan over more than one warp of
                threads (``torch.cumsum`` / ``hl.associative_scan`` along a
                tile axis) carries between its warps. Each warp scans its own
                elements with shuffles and publishes its total; a thread then
                needs the combination of the totals of the warps before its
                own. On, each warp scans the totals once with shuffles (one
                read and ``log2(warps)`` merges per thread). Off, every
                thread folds them itself, one shared-memory read and merge
                per warp of the scan: work that grows with the square of the
                warps. Off also keeps complete integer rows on the ordinary
                lowering instead of the blocked prefix. Every merge keeps its
                operands in scan order, so an associative combine gives the
                same result either way (integers exactly); a floating-point
                scan may round differently between the two, because the warp
                scan groups the totals as a tree instead of left to right. A
                config that does not name the option therefore takes the warp
                scan for a scan that computes in integers, where the choice
                changes no bit, and the fold for a scan with a floating-point
                value (a stream of it, or a value its combine function
                computes on the way), which keeps the rounding of a config
                written before the option existed. The default config and every
                config the autotuner tries name the warp scan, whatever the
                elements, for a kernel with a scan and no matrix multiply,
                unless ``autotune_config_overrides`` name the option, which
                then holds the value they give; the configs of a kernel with
                a matrix multiply do not name it.
                Nothing is exchanged, and the option changes nothing, where
                a scan stays inside one warp or is not lowered to the warps
                at all (a boolean stream over several warps is scanned
                serially). The warp scan is for a kernel with static shapes:
                under ``static_shapes=False`` every scan folds its warp
                totals: the autotuner does not name the option for such a
                kernel, and a value given for it, an override included,
                changes nothing.
            cute_mixed_tile_order: Run the tiles of a flat grid
                (``pid_type="flat"``, no L2 grouping) in a mixed order. Block
                ``b`` otherwise runs tile ``b``; where blocks start in the
                order of their index (observed on the devices this was
                measured on, not promised by CUDA), the blocks in flight are
                a run of neighbouring tiles, and where the cost of a tile
                differs along the grid in long runs (rows reached through
                device pointers, some on another device), the launch works
                through the slow runs and the fast runs one after the other.
                On, block ``b`` of a grid coordinate with ``n`` tiles runs
                tile ``(b * s) % n``, ``s`` the integer coprime to ``n``
                nearest ``round(n * (sqrt(5) - 1) / 2)`` (the golden section
                of the range; the lower of two equally near;
                each coordinate of a grid of several on its own; one with
                fewer than five tiles, or whose count is not known when the
                kernel is compiled, keeps its order). Guaranteed is a
                permutation of each coordinate: every tile still runs
                exactly once, and what a tile computes and stores is
                unchanged; only which block runs it is. That consecutive
                blocks of the fastest coordinate then run tiles far apart,
                so slow and fast tiles are in flight together, is what the
                step is chosen for; what it saves depends on the workload.
                Off by default, and never set by the autotuner: a search on
                one device does not see what it is for. A config that turns
                it on (``True``) with another ``pid_type`` or with an
                ``l2_groupings`` above 1 is invalid. Compilation refuses it
                for a kernel with several root loops, one whose launch a host
                wrapper plans (a matrix multiply on tensor cores, for one),
                one a whole-kernel generator emits, and one that reads the
                block index, the index of its cluster or the block's place in
                its cluster outside its tile coordinates, inline assembly
                that names a register of these (``%ctaid``, ``%clusterid``,
                ``%cluster_ctaid``, ``%cluster_ctarank``) included.
            cute_masked_packets: Let a mask that does not depend on an
                element's place in its tile decide the packets of its own
                load or store. A vector lane loop moves a fragment in
                packets when every mask of the loop holds for it, and
                element by element otherwise: a row that one ``extra_mask``
                turns off (a row past the live count, a store only some
                launches need) then costs the loop over its elements, and so
                does every other access of that row. On, such a mask
                conditions its own access: a load it turns off is a
                predicated packet that reads as zeros, a store it turns off
                is skipped, the alignment and overlap checks of an access
                count only where it is on, and a fragment whose stores are
                all off runs nothing where the loop leaves no value behind.
                The masks that differ between the elements of a tile (its
                bounds) still choose between the packets and the element
                loop. Values are unchanged. An access keeps its mask on the
                fragment where its packets would evaluate, with the mask
                false, what the mask may be there to guard: a load whose
                address is more than sums and products of integers, a store
                whose value converts a float to an integer, a mask any part
                of which divides, takes a remainder or converts a float
                (``live and count // n > 0`` stays on the fragment); and so
                does a load of fp16 elements or of a packet narrower than
                four bytes. A binding whose code an AOT bundle without
                versions may hold renders the same code with or without
                the option: a predicated packet needs a helper that a
                standalone export of such a bundle does not import. Off by
                default. A search has it among its
                fields for a kernel with static shapes and without a matmul
                that has a masked load or store through a device pointer
                (``hl.stacktensor_like``) of a dtype the lanes move in
                packets. The autotuner tries it there where the kernel's
                index type is ``torch.int32`` (named, or chosen for its
                shapes where ``index_dtype`` is left automatic), the one
                under which lanes move in packets through a device pointer,
                and its seeds then name it on the row tiles of a launch
                whose rows may be off; under another index type the search
                leaves it off. A config may name it for any kernel and
                keeps what it names.
            cute_pdl: Launch the kernel as a programmatic dependent of the
                previous kernel in the stream: its launch and prologue overlap
                that kernel's tail and it waits (``griddepcontrol.wait``) ahead
                of its first global memory access; when its own host zero fills
                launch as dependent fill kernels, ahead of its first access to a
                filled tensor instead (the fill kernel releases only after its
                own wait, so every earlier kernel has completed), which lets a
                split-K kernel's operand loads overlap the fill of its atomic
                output. Off by default, with one exception: a proved
                single-root paired attention kernel whose config sets none
                of this option, ``cute_pdl_capture_overlap``,
                ``cute_pdl_release`` and ``cute_pdl_spread`` launches as a
                dependent, with the guarded capture overlap that
                ``cute_pdl_capture_overlap`` describes together with its
                condition on captured graphs and its opt-outs. Kernels that
                already take part in dependent launch (native plans launched
                with it, bodies with their own wait or release, the
                materialized-fission producer) and pre-sm_90 targets generate
                exactly the knob-off code. The single-token rank-1 recurrence
                schedules, including the split schedule, keep stream order
                because their noncoherent loads can issue before the wait.
                Explicit PDL markers select ordinary lowering for these
                recurrences so the kernel can honor the wait.
            cute_pdl_capture_overlap: During CUDA graph capture, permit a proved
                paired attention kernel to read inputs before its PDL dependency
                completes when none of its known pending ancestors can write
                those storages. It still waits before every global write.
                Requires ``cute_pdl=True`` without ``cute_pdl_spread`` and an
                automatic, entry, loader-tail or last-wave release.
                Unknown predecessors, aliases, unsupported wrappers and eager
                calls retain the ordinary early wait.
                Default: a proved single-root paired attention kernel whose
                config sets none of ``cute_pdl``, this option,
                ``cute_pdl_release`` and ``cute_pdl_spread`` gets
                ``cute_pdl=True``, this overlap and the ``loader_tail``
                release. Setting any of the four, to any value, keeps exactly
                the configured policy, in which an absent ``cute_pdl`` is off
                as for every other kernel. Off for every other kernel.
                With this policy enabled, captured topology and parameter
                addresses must remain immutable; tensor contents may change
                between replays. Recapture after rewiring a graph or replacing
                its pointer arguments. Applications that edit captured graphs
                turn the policy off in one of two ways: with ``cute_pdl=False``
                or ``cute_pdl_capture_overlap=False`` in a config they pass
                to the kernel, which is compiled as written, or with either
                entry in ``autotune_config_overrides``, which holds for every
                config the kernel selects itself (the candidates and the
                result of a search, a result read back from an autotune cache
                or from AOT tuning data, the default of a kernel that does not
                autotune).
                A seed or a stored config that names either option does not
                opt a search out.
                ``docs/deployment_autotuning.md`` ("Capture overlap of paired
                attention kernels") describes how searches and caches treat
                the policy.
            cute_pdl_release: Where a ``cute_pdl`` kernel releases its own
                dependents (``griddepcontrol.launch_dependents``), which is what
                lets the next kernel of a sequence launch early too. ``entry``
                releases right after the wait, so the dependents' CTAs become
                resident while this kernel runs; ``exit`` releases after the
                body's last statement; ``none`` leaves the implicit trigger at
                grid completion, after which a dependent starts later than a
                plain stream edge would have launched it; ``last_wave`` releases
                at entry in the CTAs of the launch's last wave only (the CTAs
                whose dispatch-order index lies within the resident capacity of
                the grid's end; the earlier CTAs count as released when they
                exit), so the dependents launch as the last wave starts and
                fill the slots its tail frees, which is plain ``entry`` for a
                grid that fits in one wave and keeps the middle waves of a
                larger grid undisturbed. ``auto`` (the default) picks ``entry``
                while the launch grid is known to fit in one wave of resident
                CTAs (the SM count times the CTAs an SM holds, from the launch
                block, the occupancy the kernel's lowering launches with or
                ``cute_min_blocks_per_mp``) and ``last_wave`` past it
                or when the grid is sized at runtime. One exception: a paired
                attention kernel that launches one unit per CTA on a grid
                known to take more than one wave keeps ``entry`` in every
                CTA, since each of its CTAs holds an SM for its whole life,
                so the dependents launch as its last CTA enters and take SMs
                only as its CTAs leave them (the last wave's guard would
                wait for the first CTAs in particular). ``loader_tail``
                requires proved paired capture overlap: while the grid is
                known to fit in one wave the loader releases with four
                logical pages left to issue, or after a shorter/empty loop
                (``cute_mma_dag_release_lead`` names another lead); past one
                wave, or when the grid is sized at runtime, it releases as
                ``auto`` does (at entry in every CTA of that kernel's one
                unit per CTA on a static grid, from the last wave's CTAs on
                a grid sized at runtime), since a tail release there would
                leave the SMs a partial last wave frees idle until that
                wave's loaders finish. Its waits and
                ancestor-storage proof are unchanged. It is the placement of
                the default capture overlap policy above. ``launch``
                releases right ahead of the kernel's own wait, so the
                dependents launch once this grid's CTAs are all resident,
                while its own predecessor may still run: a small kernel
                between two large ones lets the second launch while the
                first finishes, but a chain of small kernels that all release
                this way parks the CTAs of every later kernel, so no default
                takes it and only a search timed in back-to-back cycles
                behind a prelude (``autotune_prelude_regime="cycle"``)
                samples it; paged attention kernels and the kernels that
                ``cute_pdl_defer_wait`` gives a wait mode take ``entry`` for
                it. Every placement reads the same data: a dependent's own wait
                blocks until this grid has completed and flushed. On the
                tcgen05 GEMM kernels, whose lowering waits in its warp roles
                and releases after the last MMA, ``entry``, ``last_wave``
                and ``launch`` add the release right after each of those
                waits and ``exit`` / ``none`` keep the late release alone.
                Inert when ``cute_pdl`` is off.
            cute_pdl_spread: Pad a ``cute_pdl`` kernel's shared memory so that
                at most ``ceil(CTAs / SMs)`` of its CTAs fit on one SM, its
                density on an idle device. A programmatic dependent launches
                while its primary runs and the hardware dispatches its CTAs
                onto whatever SMs have room; when the primary's CTAs leave none
                beside them, a small dependent's CTAs all land on the few SMs
                the primary left idle and run packed there once it completes.
                With the pad the CTAs beyond the idle SMs wait for the
                primary's to retire and take their SMs one each. Off by
                default; inert when ``cute_pdl`` is off, when the kernel's own
                allocation already holds its CTAs to that density, when the
                grid is sized at runtime, and on the families that own their
                dependent launch.
            cute_pdl_defer_wait: Let a ``cute_pdl`` kernel that is captured into
                a CUDA graph run ahead of its dependency wait. The kernel takes
                one more argument, its wait mode, and waits in one of two
                places: at entry (the mode every launch starts with), or ahead
                of its first access to a tensor it writes, with everything it
                reads from its other tensors and computes before that
                overlapping the kernel launched before it. The launcher picks
                the second place for a captured launch whose one predecessor
                in the graph is a kernel whose launch it recorded (one with
                this option, or a paired attention kernel under
                ``cute_pdl_capture_overlap``: the two share one record of a
                capture's launches and their writes), when neither that
                kernel nor a kernel still running behind it writes a storage
                this kernel reads (the proof of ``cute_pdl_capture_overlap``,
                from the tensors the launches were given). Eager launches, a
                predecessor the launcher has no record of and several
                predecessors keep the wait at entry, and so does a kernel
                that touches a written tensor in its first statement.
                Results are those of the wait at entry: every write still
                follows the completion of every earlier kernel. As with that
                option, the captured graph's topology and parameter addresses
                must stay as captured. Off by default; inert when ``cute_pdl``
                is off and on kernels the option cannot shape: the families
                that own their dependent launch or launch through a host
                wrapper, kernels with host zero fills that launch as fill
                kernels, with a random number stream or scratch arguments,
                and kernels whose writes cannot all be named. The autotuner
                does not search it: a kernel's isolated timing cannot see it.
            cute_pdl_detach: Let a ``cute_pdl_defer_wait`` kernel that is
                captured into a CUDA graph leave the launches ahead of it
                that it is independent of: neither writes a storage the
                other reads or writes. A stream orders every kernel behind
                the one launched before it, so a kernel behind two small
                kernels it has nothing to do with is launched by the second
                of them, also with the deferred wait. With this option the
                launcher makes the captured launch depend, in the graph, on
                the nearest earlier launches that read or write a storage
                it writes, or write one it reads (and on any node the
                launcher has no record of), instead of on the launches it
                is independent of, which then run beside it. Only launches
                of kernels whose effects are loads and stores of their
                tensor arguments leave one another this way (no atomic, no
                distributed operation, no device print), judged by the
                allocations of the tensors the launches were given:
                distinct address ranges are taken for distinct memory, so
                tensors that map one physical allocation at two addresses
                must not be passed to such kernels. Every kernel of the
                graph that writes a storage of such a launch, or reads one
                that it writes, is ordered with it as the stream ordered
                them, so replays return what the stream's order returns
                (two launches that only read a tensor may leave each
                other); what changes is the
                order in which launches that are independent write, which
                only a reader outside the graph that does not wait for it
                could see. The launch is captured on a stream of the
                launcher's own and the capturing stream then depends on it
                as well as on the launches it left, so an event recorded on
                the capturing stream by any thread covers everything
                submitted before it. A launch during whose capture another
                thread submits to the capturing stream is ordered behind
                what that thread submitted. The launcher looks at the
                stream once ahead of joining the launch to it and once
                behind; a capture in which another thread changes what
                the stream depends on between those two looks (it captures
                a node there, or makes the stream wait on a node it did
                not follow) raises ``RuntimeError`` instead of leaving a
                graph to replay (ahead of the join that is not ordered
                with the launch, and behind it a wait cannot be told from
                one ahead). As with ``cute_pdl_defer_wait``, the captured
                graph's topology and parameter addresses must stay as
                captured. Off by default; inert without
                ``cute_pdl_defer_wait``, on the kernels that option cannot
                shape, for eager launches, and where the launch conflicts
                with every launch ahead of it. The autotuner does not
                search it.
            cute_warp_aggregated_atomics: Combine relaxed Int32 zero/one ticket
                reservations for equal addresses within each active warp. Each
                lane retains its own valid fetch-add return value. Off by default.
            cute_privatize_atomics: Accumulate the relaxed ``hl.atomic_add``
                updates of a small fp32 or int32 tensor (16 KiB in all) that the
                kernel touches only through such adds in a shared-memory copy
                per CTA, and add each changed cell to the tensor once after the
                CTA's last tile. This changes the fp32 summation order. Off by
                default; offered only for tensors of static shape and rank at
                least 1, proven not to alias the kernel's other tensors, whose
                views share one dtype, in kernels without a matmul,
                ``hl.barrier()``, an atomic that is not relaxed, asm not
                declared pure, an access through a stack tensor
                (``hl.stacktensor_like``) or a remote copy or barrier.
            cute_atomic_add_slots: Registers in which a thread adds up its relaxed
                ``hl.atomic_add`` updates to the same elements, and adds each sum
                to the tensor once: 2, 4 or 8 sums for each ``hl.atomic_add``, or
                0 (the default) for none. For kernels that add many rows to a few
                rows of a table, picked by loaded indices. This changes the order
                of floating-point additions, and a bf16 tensor gets one rounding
                for each sum. Offered only for tensors that the kernel touches
                only through such adds (their results unused), proven not to alias
                its other tensors, in kernels without a matmul, ``hl.barrier()``,
                an atomic that is not relaxed, asm not declared pure, an access
                through a stack tensor or a remote copy or barrier. A call
                that leaves no such tensor, as one that passes the memory of the
                only one as another argument, too, refuses a config that sets
                it. A thread's sum can overflow where the single adds do not, as
                2e38 twice to an fp32 element that holds -3e38; fp16 tensors,
                whose numbers end at 65504, have none.
            cute_packet_prefetch: Prefetch 2, 4, or 8 independent vector packets
                in a proved complete tile; 0 (the default) keeps the original order.
                Requires cute_proven_bounds and storage-disjointness proof.
            cute_reduction_pipeline_depth: Shared-memory ring depth (2 or 4) for
                the proved CuTe pipelined resident-reduction schedule. Defaults
                to 2. Depth 4 prefetches three row groups ahead. A tensor whose
                slots do not fit into the shared memory beside the others and
                the reduction scratch is loaded from global memory instead, and
                a config that stages no row is refused.
            cute_reduction_row_values: Where the pipelined resident-reduction
                schedule keeps a row's own values (its mean or scale, one
                element a row) until the row runs. ``"stage"`` (the default)
                has one thread copy them to shared memory beside the row, if
                they fit there; ``"register"`` has every thread load them ahead
                into registers, which the features' copies do not wait for.
            cute_reduction_repeated_loads: How often the resident-reduction
                schedules load what every row reads alike (a normalization's
                weight). ``"row"`` (the default) loads it for each row,
                ``"block"`` once for all rows of the block, into registers or
                into the stage, as ``cute_reduction_reloads`` says. Each row
                loads it all the same where it does not fit into the stage, and
                in the ``"resident"`` schedule with ``"gmem"``.
            cute_host_paired_sum: Fuse a proved host FP32 sum(0)/cast pair or
                terminal sum/cast. ``"off"`` (the default) retains Torch calls;
                ``"mapped"`` and ``"narrow"`` change independent-column
                ownership while preserving the audited FP32 sum tree. Unknown
                Torch implementations or unsupported bindings use the original
                operations. Available only for typed, independent host pairs
                or a terminal sum/cast with an effect-free return prefix.
                ``"epilogue"`` has the kernel itself compute a proved
                ``partial.sum(0)`` of a tensor it stores: the last CTAs to
                finish sum the rows, in another order of the adds than
                Torch's, and no second kernel is launched. It applies on
                every Torch build, to a fresh FP32 tensor of static row
                length and at most 4096 rows that the host only sums, in a
                launch whose grid is a constant. Under a Torch function or
                dispatch mode, a replaced ``Tensor.sum``, or for a tensor
                of a subclass, the host sums the rows as written.
            num_warps: Number of warps per block.
            num_stages: Number of stages for software pipelining.
            pid_type: Program ID type strategy ("flat", "xyz", "persistent_blocked", "persistent_interleaved").
            cross_loop_pipeline: Execution strategy for kernels with
                compiler-inferred cross-loop dependencies. ``"barrier"`` uses
                grid synchronization. ``"static"`` and ``"dynamic"`` (Triton
                only) execute the same compiler-derived dependency schedule
                with fixed worker ownership or one-shot packet dispatch,
                respectively (under the gluon ring, dynamic workers claim the
                tasks of a data-dependent task count past a fixed first wave).
                ``"companion"`` (CuTe only) runs row-mover loops on extra
                warps of the loop that reads the rows of one, a grouped
                tcgen05 worklist or a batched MXFP8 contraction
                (``hl.dot_scaled``), in one launch; ``cute_companion_warps``,
                ``cute_companion_chunk``, ``cute_companion_rows`` and
                ``cute_companion_configs`` (the loops' own configs, the
                reading loop's last) shape it. Where a mover reads at
                addresses it loads and another loop stores into a tensor of
                the caller's, a worklist's launch compares those addresses
                with the stored tensors and keeps the loops in the order of
                the source where one lies inside; it compares virtual
                addresses, so one buffer mapped at two addresses is the
                caller's to rule out, it waits for every block of the launch
                before any loop stores, so two such launches must not run on
                one device at the same time (from two streams), and a search
                takes this form for such a kernel only where
                ``autotune_config_overrides`` names it. Where a mover and
                the worklist store windows of one flat tensor of the
                caller's, the launch compares the windows, with the same
                wait for its blocks and the same rule for a search. A
                batched MXFP8 contraction takes neither kind of kernel: it
                rejects this value there.
                Unsupported kernels reject this field.
                A launch that compares addresses or windows is for a context
                that holds the whole device: in one that holds a part of its
                SMs (a green context, an MPS limit on the active threads)
                its blocks may never all start.
            cute_loop_configs: CuTe only. The configs of a kernel's top-level
                loops in the order of the source, each a dict: every loop is
                launched on its own, with its own tiles, threads and shared
                memory, instead of one launch for all of them. It stands
                alone: the other fields describe one launch for all loops.
                An untuned kernel of several loops starts from it where they
                wait for each other, have many elements or compute a matrix
                product, and the autotuner tunes each loop (``LoopSearch``).
                Kernels whose loops cannot
                be told apart (a value computed beside them, a shared index
                or a loop inside a condition) reject it; where the generated
                code may not call other modules (ahead-of-time exports), and
                under ``torch.compile``, the loops share one launch.
            num_sm_multiplier: Positive integer multiplier for the number of SMs
                in persistent kernels. The autotuner searches powers of two, but
                explicit configurations may use intermediate values.
                Controls multi-occupancy by launching N * num_sms thread blocks instead of just num_sms.
            maxnreg: None or a positive integer maximum number of registers per
                thread (1--256). The autotuner searches None, 32, 64, 128, and
                256, but explicit configurations may use intermediate values.
                Lower values allow higher occupancy but may hurt performance.
                Used with persistent kernels to ensure multi-occupancy can be
                achieved.
            host_tensor_descriptors: Construct tensor descriptors once in the host
                launcher instead of independently in every device program. This
                only affects operations using tensor-descriptor indexing.
            indexing: Indexing strategy for load and store operations. Can be:
                - A single strategy string (all loads/stores use this strategy):
                  indexing="block_ptr"  # backward compatible
                - A list of strategies (one per load/store operation, must specify all):
                  indexing=["pointer", "block_ptr", "tensor_descriptor"]
                - Empty/omitted (all loads/stores default to "pointer")
                Valid strategies: "pointer", "tensor_descriptor", "block_ptr"
                ("block_ptr" needs Triton < 3.9; newer Triton lowers it as "pointer")
            atomic_indexing: Indexing strategy for atomic operations (e.g., hl.atomic_add).
                Same format as ``indexing`` (a single string or a list per atomic op).
                Defaults to "pointer" when omitted.
            prefetch_indexing: Form of each ``hl.prefetch`` on NVIDIA targets of the
                Triton and Gluon backends. Same format as ``atomic_indexing`` (a single
                string or a list per prefetch). "pointer" (the default) issues bulk or
                per-element L2 prefetches; "tensor_descriptor" issues TMA box prefetches
                from a host-built tensor map where a box can describe the subscript.
            advanced_controls_file: Path to a PTXAS control file applied during compilation, or empty string for none.
            epilogue_subtile: Split factor for the epilogue (post-matmul pointwise + store) along
                the N dimension. None = disabled (default), valid values are 2 or 4.
            xcd_remap: AMD CDNA only. Remap program IDs into contiguous per-XCD regions to
                improve L2 locality on multi-XCD GPUs (MI300/MI350). Supported for pid_type
                "flat", "persistent_blocked", and "persistent_interleaved"; composes with
                ``l2_groupings``.
            flatten_dot_stores: AMD CDNA only (Triton backend). Store a tile
                that holds a matmul result (a dot accumulator, possibly through
                pointwise ops) as a flat 1-D tensor, for stores with "pointer"
                indexing; other stores keep their form. Triton's AMD backend
                then rearranges the tile through shared memory, so that each
                lane usually writes 16 contiguous bytes of a contiguous output,
                instead of storing it straight from the MFMA register layout.
                Pairs well with the ".cs" store cache modifier. Results are
                unchanged. Defaults to False.
            reduction_fusion: When multiple independent reductions in a looped
                (rolled) reduction read the same operand, fold them into one loop
                with a single shared load instead of re-reading the operand per
                reduction. On Metal, and on Triton in a kernel that sets
                ``fast_math`` (the online softmax's rescales can round a sum less
                accurately than two loops), it also folds a max and the sum of
                ``exp(x - max)`` over the same row (softmax, log_softmax, cross
                entropy) into one loop with an online softmax. Trades
                global-memory bandwidth for register pressure and arithmetic, so
                it is autotuned. Defaults to False.
            transposed_dot_loads: ROCm Triton only. Load a 2-D tile whose one
                use is its transpose into ``hl.dot`` (``hl.dot(k[t, :].T, v)``)
                in the transposed order, inside device loops, instead of
                transposing the loaded tile, so it can be pipelined through
                shared memory. Faster for some kernels and schedules, slower for
                others, so it is autotuned. Defaults to False.
            reduction_splits: ROCm Triton only. For a kernel whose one root
                loop over one ``hl.tile`` stores a row reduction (a sum, amax
                or amin of rows of loaded tiles, of a static length) straight
                into a 1-D output, ``out[tile] = x[tile, :].sum(-1)``, the
                number of programs per tile that split the reduced dim, a
                power of two (no more than the row's elements): each reduces
                one chunk of the row into a workspace in the reduction's
                accumulator dtype, and the generated host code combines the
                partials after the launch (one more launch, and one more
                for each cast to the output's dtype). That host step adds
                about 5.5 us of host time per call on an MI350 host, which
                graphs hide but eager calls pay, so a split is faster for
                few long rows. Other kernels ignore it. Defaults to 1 (no
                split); autotuned for rows the kernel's loads read at least
                2 MiB of, fewer than eight per compute unit.
            **kwargs: Additional user-defined configuration parameters.
        """
        self.config = {}
        core_props = {
            "block_sizes": block_sizes,
            "num_threads": num_threads,
            "loop_orders": loop_orders,
            "flatten_loops": flatten_loops,
            "l2_groupings": l2_groupings,
            "reduction_loops": reduction_loops,
            "range_unroll_factors": range_unroll_factors,
            "range_warp_specializes": range_warp_specializes,
            "range_num_stages": range_num_stages,
            "range_multi_buffers": range_multi_buffers,
            "range_flattens": range_flattens,
            "static_ranges": static_ranges,
            "pallas_load_buffer_count": pallas_load_buffer_count,
            "pallas_worklist_buffer_count": pallas_worklist_buffer_count,
            "pallas_worklist_bucket_rows": pallas_worklist_bucket_rows,
            "load_eviction_policies": load_eviction_policies,
            "load_cache_modifiers": load_cache_modifiers,
            "store_cache_modifiers": store_cache_modifiers,
            "cute_store_policy": cute_store_policy,
            "cute_scalar_store_policy": cute_scalar_store_policy,
            "cute_compiler_pipeline": cute_compiler_pipeline,
            "cute_exact_div_form": cute_exact_div_form,
            "cute_async_load_stages": cute_async_load_stages,
            "cute_async_load_lookahead": cute_async_load_lookahead,
            "cute_async_load_group_rows": cute_async_load_group_rows,
            "cute_async_load_cache": cute_async_load_cache,
            "cute_async_store_policy": cute_async_store_policy,
            "cute_row_lookahead_stages": cute_row_lookahead_stages,
            "cute_bf16x2_recurrence": cute_bf16x2_recurrence,
            "cute_signed_bitfield_bf16": cute_signed_bitfield_bf16,
            "cute_proven_bounds": cute_proven_bounds,
            "cute_affine_scan_schedule": cute_affine_scan_schedule,
            "cute_rng_packet": cute_rng_packet,
            "cute_independent_reduction": cute_independent_reduction,
            "cute_replicated_reduction": cute_replicated_reduction,
            "cute_vector_packet_unroll": cute_vector_packet_unroll,
            "cute_vloop_sink": cute_vloop_sink,
            "cute_grid_lane_jam": cute_grid_lane_jam,
            "cute_scratch_forwarding": cute_scratch_forwarding,
            "cute_share_invariant_operands": cute_share_invariant_operands,
            "cute_pair_lane_math": cute_pair_lane_math,
            "cute_end_idle_blocks": cute_end_idle_blocks,
            "cute_fixed_point_sums": cute_fixed_point_sums,
            "cute_fixed_point_fold": cute_fixed_point_fold,
            "cute_compensated_sums": cute_compensated_sums,
            "cute_unswitch_selects": cute_unswitch_selects,
            "cute_realign_reduction_rows": cute_realign_reduction_rows,
            "cute_lane_quotients": cute_lane_quotients,
            "cute_owner_epilogue": cute_owner_epilogue,
            "cute_lane_unroll": cute_lane_unroll,
            "cute_unrolled_lane_packets": cute_unrolled_lane_packets,
            "cute_unpadded_rows": cute_unpadded_rows,
            "cute_bool_byte_packets": cute_bool_byte_packets,
            "cute_uniform_lane_compares": cute_uniform_lane_compares,
            "cute_tail_peel": cute_tail_peel,
            "cute_fold_valid_groups": cute_fold_valid_groups,
            "cute_guarded_lanes": cute_guarded_lanes,
            "cute_indexed_packets": cute_indexed_packets,
            "cute_fmnmx_extrema": cute_fmnmx_extrema,
            "cute_predicated_element_loads": cute_predicated_element_loads,
            "cute_early_sweep_loads": cute_early_sweep_loads,
            "cute_cached_gathers": cute_cached_gathers,
            "cute_store_packet_tiers": cute_store_packet_tiers,
            "cute_realign_packet_loads": cute_realign_packet_loads,
            "cute_merged_flat_packets": cute_merged_flat_packets,
            "cute_defer_tile_reduce": cute_defer_tile_reduce,
            "cute_accumulate_stores": cute_accumulate_stores,
            "cute_staged_store": cute_staged_store,
            "cute_staged_load": cute_staged_load,
            "cute_wide_packet_hints": cute_wide_packet_hints,
            "cute_scalar_load_hints": cute_scalar_load_hints,
            "cute_narrow_load_hints": cute_narrow_load_hints,
            "cute_pointer_packets": cute_pointer_packets,
            "cute_asm_packets": cute_asm_packets,
            "cute_scan_warp_totals": cute_scan_warp_totals,
            "cute_mixed_tile_order": cute_mixed_tile_order,
            "cute_masked_packets": cute_masked_packets,
            "cute_pdl": cute_pdl,
            "cute_pdl_capture_overlap": cute_pdl_capture_overlap,
            "cute_pdl_release": cute_pdl_release,
            "cute_pdl_spread": cute_pdl_spread,
            "cute_pdl_defer_wait": cute_pdl_defer_wait,
            "cute_pdl_detach": cute_pdl_detach,
            "cute_warp_aggregated_atomics": cute_warp_aggregated_atomics,
            "cute_privatize_atomics": cute_privatize_atomics,
            "cute_atomic_add_slots": cute_atomic_add_slots,
            "cute_packet_prefetch": cute_packet_prefetch,
            "cute_reduction_pipeline_depth": cute_reduction_pipeline_depth,
            "cute_reduction_row_values": cute_reduction_row_values,
            "cute_reduction_repeated_loads": cute_reduction_repeated_loads,
            "cute_host_paired_sum": cute_host_paired_sum,
            "num_warps": num_warps,
            "num_stages": num_stages,
            "indexing": indexing,
            "atomic_indexing": atomic_indexing,
            "prefetch_indexing": prefetch_indexing,
            "pid_type": pid_type,
            "cross_loop_pipeline": cross_loop_pipeline,
            "num_sm_multiplier": num_sm_multiplier,
            "maxnreg": maxnreg,
            "host_tensor_descriptors": host_tensor_descriptors,
            "advanced_controls_file": advanced_controls_file,
            "epilogue_subtile": epilogue_subtile,
            "xcd_remap": xcd_remap,
            "flatten_dot_stores": flatten_dot_stores,
            "reduction_fusion": reduction_fusion,
            "transposed_dot_loads": transposed_dot_loads,
            "reduction_splits": reduction_splits,
        }
        for key, value in core_props.items():
            if value is not None:
                self.config[key] = value
        self.config.update(kwargs)

    def __getitem__(self, key: str) -> object:
        return self.config[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.config)

    def __len__(self) -> int:
        return len(self.config)

    def __repr__(self) -> str:
        return f"helion.{self.__str__()}"

    def __str__(self) -> str:
        if not all(name.isidentifier() and not iskeyword(name) for name in self.config):
            # ``Config(lambda=1)`` is a syntax error.
            return (
                f"Config.from_dict({_python_text(dict(sorted(self.config.items())))})"
            )
        args = [
            f"{key}={_python_text(value)}" for key, value in sorted(self.config.items())
        ]
        return f"Config({', '.join(args)})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Config):
            return NotImplemented
        return self.config == other.config

    def __hash__(self) -> int:
        return hash(frozenset([(k, _to_hashable(v)) for k, v in self.config.items()]))

    def __getstate__(self) -> dict[str, object]:
        return dict(self.config)

    def __setstate__(self, state: dict[str, object]) -> None:
        self.config = dict(state)

    def to_json(self) -> str:
        """Convert the config to a JSON string."""
        return json.dumps(self.config, indent=2)

    @classmethod
    def from_dict(cls, config_dict: Mapping[str, object]) -> Config:
        """Create a Config from a plain dictionary."""
        obj = cls()
        obj.config = dict(config_dict)
        return obj

    @classmethod
    def from_json(cls, json_str: str) -> Config:
        """Create a Config object from a JSON string."""
        config_dict = json.loads(json_str)
        return cls(**config_dict)  # Changed to use dictionary unpacking

    def minimize(self, config_spec: object) -> Config:
        """
        Return a new Config with values matching effective defaults removed.

        Matching defaults are removed only when normalization preserves the
        selected config. Dependent or unprovable forms retain their fields.

        Args:
            config_spec: The ConfigSpec that defines the defaults for this kernel.

        Returns:
            A new Config with default values removed.
        """
        from ..autotuner.config_fragment import _plain_builtin_fragment_key
        from ..autotuner.config_spec import ConfigSpec
        from ..exc import InvalidConfig

        assert isinstance(config_spec, ConfigSpec)
        default_config = config_spec.default_config()

        # Arbitrary default protocols may have side effects. Keep explicit
        # custom values while minimizing the independent schedule fields.
        custom_keys = {
            key
            for key, fragment in config_spec.user_defined_tunables.items()
            if _plain_builtin_fragment_key(fragment) is None
        }
        if not custom_keys.issubset(self.config):
            # Proving an omitted custom value would call its default again.
            return Config.from_dict(self.config)
        required_keys = {"block_sizes"} | custom_keys

        minimal: dict[str, object] = {}
        for key, value in self.config.items():
            # Keep value if it differs from the default or is required
            default_value = default_config.config.get(key)
            if (
                _config_value_key(value) != _config_value_key(default_value)
                or key in required_keys
            ):
                minimal[key] = value

        candidate = Config.from_dict(minimal)
        try:
            expected = config_spec.normalized_config(self)
            normalized = config_spec.normalized_config(candidate)
            if _config_key(normalized) == _config_key(expected):
                return candidate

            # Effective search defaults may differ from normalization's omitted
            # defaults (for example after shrinking a small kernel's warp count).
            # Restore those fields rather than change the selected configuration.
            for key, value in self.config.items():
                if key not in minimal and (
                    (key in expected) != (key in normalized)
                    or _config_value_key(expected.config.get(key))
                    != _config_value_key(normalized.config.get(key))
                ):
                    minimal[key] = value
            candidate = Config.from_dict(minimal)
            if _config_key(config_spec.normalized_config(candidate)) == _config_key(
                expected
            ):
                return candidate
        except InvalidConfig:
            # Minimization is optional; leave rejected or dependent forms for
            # the usual compilation validation instead of guessing defaults.
            pass
        return Config.from_dict(self.config)

    def save(self, path: str | Path) -> None:
        """Save the config to a JSON file."""
        # Serialize before creating a temporary file so invalid configs do not
        # leave behind orphan files, and use os.replace for cross-platform
        # atomic replacement.
        payload = self.to_json()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        tmp = target.parent / f"tmp.{uuid.uuid4()!s}"
        try:
            tmp.write_text(payload)
            os.replace(str(tmp), str(target))
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: str | Path) -> Config:
        """Load a config from a JSON file."""
        return cls.from_json(Path(path).read_text())

    @property
    def block_sizes(self) -> list[int]:
        # (A config with a part for each loop, ``cute_loop_configs``, has no others.)
        return cast("list[int]", self.config.get("block_sizes", []))

    @property
    def loop_orders(self) -> list[list[int]]:
        return cast("list[list[int]]", self.config.get("loop_orders", []))

    @property
    def num_threads(self) -> list[int]:
        value = self.config.get("num_threads", [])
        if isinstance(value, int):
            return [value]
        return cast("list[int]", value)

    @property
    def flatten_loops(self) -> list[bool]:
        return cast("list[bool]", self.config.get("flatten_loops", []))

    @property
    def reduction_loops(self) -> list[int | None]:
        return cast("list[int | None]", self.config.get("reduction_loops", []))

    @property
    def num_warps(self) -> int:
        from ..autotuner.config_spec import DEFAULT_NUM_WARPS

        return cast("int", self.config.get("num_warps", DEFAULT_NUM_WARPS))

    @property
    def num_stages(self) -> int:
        from ..autotuner.config_spec import DEFAULT_NUM_STAGES

        return cast("int", self.config.get("num_stages", DEFAULT_NUM_STAGES))

    @property
    def l2_groupings(self) -> list[int]:
        return cast("list[int]", self.config.get("l2_groupings", []))

    @property
    def pid_type(self) -> PidTypeLiteral:
        return cast("PidTypeLiteral", self.config.get("pid_type", "flat"))

    @property
    def cross_loop_pipeline(self) -> CrossLoopPipelineLiteral:
        return cast(
            "CrossLoopPipelineLiteral",
            self.config.get("cross_loop_pipeline", "barrier"),
        )

    @property
    def xcd_remap(self) -> bool:
        return cast("bool", self.config.get("xcd_remap", False))

    @property
    def flatten_dot_stores(self) -> bool:
        return cast("bool", self.config.get("flatten_dot_stores", False))

    @property
    def num_sm_multiplier(self) -> int:
        from ..autotuner.config_spec import DEFAULT_NUM_SM_MULTIPLIER

        return cast(
            "int", self.config.get("num_sm_multiplier", DEFAULT_NUM_SM_MULTIPLIER)
        )

    @property
    def maxnreg(self) -> int | None:
        from ..autotuner.config_spec import DEFAULT_MAXNREG

        return cast("int | None", self.config.get("maxnreg", DEFAULT_MAXNREG))

    @property
    def host_tensor_descriptors(self) -> bool:
        return cast("bool", self.config.get("host_tensor_descriptors", False))

    @property
    def reduction_fusion(self) -> bool:
        return cast("bool", self.config.get("reduction_fusion", False))

    @property
    def transposed_dot_loads(self) -> bool:
        return cast("bool", self.config.get("transposed_dot_loads", False))

    @property
    def reduction_splits(self) -> list[int]:
        return cast("list[int]", self.config.get("reduction_splits", []))

    @property
    def range_unroll_factors(self) -> list[int]:
        return cast("list[int]", self.config.get("range_unroll_factors", []))

    @property
    def advanced_controls_file(self) -> str:
        return cast("str", self.config.get("advanced_controls_file", ""))

    @property
    def range_warp_specializes(self) -> list[bool | None]:
        return cast("list[bool | None]", self.config.get("range_warp_specializes", []))

    @property
    def range_num_stages(self) -> list[int]:
        return cast("list[int]", self.config.get("range_num_stages", []))

    @property
    def range_multi_buffers(self) -> list[bool | None]:
        return cast("list[bool | None]", self.config.get("range_multi_buffers", []))

    @property
    def range_flattens(self) -> list[bool | None]:
        return cast("list[bool | None]", self.config.get("range_flattens", []))

    @property
    def static_ranges(self) -> list[bool]:
        return cast("list[bool]", self.config.get("static_ranges", []))

    @property
    def pallas_load_buffer_count(self) -> list[int]:
        return cast("list[int]", self.config.get("pallas_load_buffer_count", []))

    @property
    def pallas_worklist_buffer_count(self) -> list[int]:
        return cast("list[int]", self.config.get("pallas_worklist_buffer_count", []))

    @property
    def pallas_worklist_bucket_rows(self) -> int:
        return cast("int", self.config.get("pallas_worklist_bucket_rows", 0))

    @property
    def load_eviction_policies(
        self,
    ) -> _EvictionPolicyList | EvictionPolicyLiteral:
        return cast(
            "_EvictionPolicyList | EvictionPolicyLiteral",
            self.config.get("load_eviction_policies", []),
        )

    @property
    def load_cache_modifiers(self) -> list[LoadCacheModifierLiteral]:
        return cast(
            "list[LoadCacheModifierLiteral]",
            self.config.get("load_cache_modifiers", []),
        )

    @property
    def store_cache_modifiers(self) -> list[StoreCacheModifierLiteral]:
        return cast(
            "list[StoreCacheModifierLiteral]",
            self.config.get("store_cache_modifiers", []),
        )

    @property
    def cute_row_lookahead_stages(self) -> int:
        return cast("int", self.config.get("cute_row_lookahead_stages", 0))

    @property
    def cute_async_load_stages(self) -> int:
        return cast("int", self.config.get("cute_async_load_stages", 0))

    @property
    def cute_async_load_lookahead(self) -> int:
        return cast("int", self.config.get("cute_async_load_lookahead", 4))

    @property
    def cute_async_load_group_rows(self) -> int:
        return cast("int", self.config.get("cute_async_load_group_rows", 2))

    @property
    def cute_async_load_cache(self) -> CuteAsyncLoadCacheLiteral:
        return cast(
            "CuteAsyncLoadCacheLiteral",
            self.config.get("cute_async_load_cache", "cg"),
        )

    @property
    def cute_async_store_policy(self) -> CuteAsyncStorePolicyLiteral:
        return cast(
            "CuteAsyncStorePolicyLiteral",
            self.config.get("cute_async_store_policy", "default"),
        )

    @property
    def cute_store_policy(self) -> CuteStorePolicyLiteral:
        return cast(
            "CuteStorePolicyLiteral",
            self.config.get("cute_store_policy", "default"),
        )

    @property
    def cute_scalar_store_policy(self) -> CuteScalarStorePolicyLiteral:
        return cast(
            "CuteScalarStorePolicyLiteral",
            self.config.get("cute_scalar_store_policy", "default"),
        )

    @property
    def cute_compiler_pipeline(self) -> CuteCompilerPipelineLiteral:
        return cast(
            "CuteCompilerPipelineLiteral",
            self.config.get("cute_compiler_pipeline", "default"),
        )

    @property
    def cute_wide_packet_hints(self) -> bool:
        return self.config.get("cute_wide_packet_hints") is True

    @property
    def cute_scalar_load_hints(self) -> bool:
        return self.config.get("cute_scalar_load_hints") is True

    @property
    def cute_narrow_load_hints(self) -> bool:
        return self.config.get("cute_narrow_load_hints") is True

    @property
    def cute_pointer_packets(self) -> bool:
        return self.config.get("cute_pointer_packets") is True

    @property
    def cute_asm_packets(self) -> bool:
        return self.config.get("cute_asm_packets") is True

    @property
    def cute_scan_warp_totals(self) -> bool | None:
        # None where the config does not name it: the scan then decides.
        value = self.config.get("cute_scan_warp_totals")
        return value if type(value) is bool else None

    @property
    def cute_mixed_tile_order(self) -> bool:
        return self.config.get("cute_mixed_tile_order") is True

    @property
    def cute_masked_packets(self) -> bool:
        return self.config.get("cute_masked_packets") is True

    @property
    def cute_exact_div_form(self) -> CuteExactDivFormLiteral:
        return cast(
            "CuteExactDivFormLiteral",
            self.config.get("cute_exact_div_form", "redo"),
        )

    @property
    def cute_bf16x2_recurrence(self) -> bool:
        return cast("bool", self.config.get("cute_bf16x2_recurrence", False))

    @property
    def cute_proven_bounds(self) -> bool:
        return cast("bool", self.config.get("cute_proven_bounds", False))

    @property
    def cute_affine_scan_schedule(self) -> CuteAffineScanScheduleLiteral:
        return cast(
            "CuteAffineScanScheduleLiteral",
            self.config.get("cute_affine_scan_schedule", "ordinary"),
        )

    @property
    def cute_atomic_add_slots(self) -> int:
        return cast("int", self.config.get("cute_atomic_add_slots", 0))

    @property
    def cute_packet_prefetch(self) -> int:
        return cast("int", self.config.get("cute_packet_prefetch", 0))

    @property
    def cute_reduction_pipeline_depth(self) -> int:
        return cast("int", self.config.get("cute_reduction_pipeline_depth", 2))

    @property
    def indexing(self) -> IndexingLiteral | list[IndexingLiteral]:
        return cast(
            "IndexingLiteral | list[IndexingLiteral]", self.config.get("indexing", [])
        )

    @property
    def atomic_indexing(self) -> IndexingLiteral | list[IndexingLiteral]:
        return cast(
            "IndexingLiteral | list[IndexingLiteral]",
            self.config.get("atomic_indexing", []),
        )

    @property
    def prefetch_indexing(self) -> IndexingLiteral | list[IndexingLiteral]:
        return cast(
            "IndexingLiteral | list[IndexingLiteral]",
            self.config.get("prefetch_indexing", []),
        )

    @property
    def epilogue_subtile(self) -> int | None:
        return cast("int | None", self.config.get("epilogue_subtile", None))


def _to_hashable(x: object) -> object:
    if isinstance(x, list):
        return tuple([_to_hashable(i) for i in x])
    if isinstance(x, dict):
        return tuple(sorted([(k, _to_hashable(v)) for k, v in x.items()]))
    return x
