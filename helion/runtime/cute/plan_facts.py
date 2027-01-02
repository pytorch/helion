"""Typed reads of CuTe wrapper-plan fields shared by the host emitters and
the launch-time validators.

A wrapper plan is the ``dict[str, object]`` literal the compiler renders into
``_helion_cute_wrapper_plans``; these helpers assert or re-prove the field
types the launcher relies on.  Leaf module: imports ``helion.exc``,
``arg_signature`` and the scheduler-mode enum only.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import cast

from ... import exc
from ..._compiler.cute.device_state import Tcgen05GroupedSchedulerMode
from .arg_signature import tensor_map_describes

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence


def uses_dedicated_mxfp8_consumer(plan: Mapping[str, object]) -> bool:
    """Whether this plan runs the dedicated, single-matrix MXFP8 pipeline."""
    return (
        plan.get("format") == "mxfp8"
        and "block_scaled_batch_size" not in plan
        and plan.get("fused") is None
    )


def plan_int_value(plan: dict[str, object], key: str) -> int:
    value = plan[key]
    assert isinstance(value, int)
    return value


def plan_optional_merge_k_dims(
    plan: dict[str, object], key: str
) -> tuple[int, int] | None:
    """Read an optional ``[slot_dim, k_dim]`` merged-K pair from a wrapper plan."""
    value = plan.get(key)
    if value is None:
        return None
    assert isinstance(value, (list, tuple)) and len(value) == 2
    assert type(value[0]) is int and type(value[1]) is int
    return (int(value[0]), int(value[1]))


def plan_str_value(plan: dict[str, object], key: str) -> str:
    value = plan[key]
    assert isinstance(value, str)
    return value


def tcgen05_plan_orientation(plan: dict[str, object]) -> str:
    orientation = plan.get("orientation", "mn")
    if orientation not in ("mn", "nm"):
        raise exc.BackendUnsupported(
            "cute", f"unsupported tcgen05 plan orientation {orientation!r}"
        )
    return cast("str", orientation)


def tcgen05_grouped_dynamic_ab_tensormap_rank(plan: dict[str, object]) -> int:
    rank = plan.get("dynamic_ab_tensormap_rank", 3)
    if (
        not isinstance(rank, int)
        or rank not in (2, 3)
        or (
            rank == 2
            and not bool(plan.get("dynamic_ab_tensormaps"))
            and not bool(plan.get("fixed_ab_tensormaps"))
            and not bool(plan.get("fixed_tensormaps"))
        )
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped A/B TensorMap rank must be 2 or 3, and rank 2 "
            "requires dynamic or fixed full-allocation A/B TensorMaps",
        )
    return rank


def tcgen05_grouped_scheduler_mode(
    plan: dict[str, object],
) -> Tcgen05GroupedSchedulerMode:
    value = plan.get("scheduler_mode", Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH)
    mode: Tcgen05GroupedSchedulerMode | None = None
    if isinstance(value, Tcgen05GroupedSchedulerMode):
        mode = value
    elif isinstance(value, str):
        with suppress(ValueError):
            mode = Tcgen05GroupedSchedulerMode(value)
    if mode is None:
        choices = ", ".join(
            candidate.value for candidate in Tcgen05GroupedSchedulerMode
        )
        raise exc.BackendUnsupported(
            "cute",
            f"tcgen05 grouped scheduler mode must be one of: {choices}",
        )
    uses_runtime_table = mode in (
        Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT,
        Tcgen05GroupedSchedulerMode.RUNTIME_CLC,
    )
    has_runtime_table = isinstance(plan.get("runtime_tile_records_arg"), str)
    if uses_runtime_table != has_runtime_table:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped runtime scheduler state requires matching tile-table metadata",
        )
    if uses_runtime_table and tcgen05_plan_orientation(plan) != "nm":
        raise exc.BackendUnsupported(
            "cute", "tcgen05 grouped runtime scheduling requires N,M orientation"
        )
    if mode is Tcgen05GroupedSchedulerMode.RUNTIME_CLC and not bool(
        plan.get("fixed_tensormaps")
    ):
        raise exc.BackendUnsupported(
            "cute", "grouped runtime CLC requires fixed full-allocation TensorMaps"
        )
    return mode


# The plan keys of a worklist's TensorMaps: made or re-pointed for each group
# in the kernel (dynamic), or fixed over a whole allocation.
_TCGEN05_WORKLIST_TENSORMAP_KEYS = (
    "dynamic_ab_tensormaps",
    "fixed_ab_tensormaps",
    "dynamic_d_tensormap",
    "fixed_tensormaps",
    "fixed_tensormap",
    "bounded_output_shift",
)


def tcgen05_has_worklist_tensormaps(plans: Iterable[dict[str, object]]) -> bool:
    """Whether a kernel's TensorMaps are a worklist's: one of its plans (the
    grouped plan carries the output's ``dynamic_d_tensormap``) names a dynamic
    or fixed TensorMap.  Those are not static maps over the argument tensors
    as a launch lays them out; the launcher validates the grouped worklists'
    live tensors itself."""
    return any(
        plan.get(key) for plan in plans for key in _TCGEN05_WORKLIST_TENSORMAP_KEYS
    )


# ``cuTensorMapEncodeTiled`` takes 1 to 2**32 elements along each dimension
# and, for every dimension but the innermost, a stride under 2**40 bytes.
_TENSOR_MAP_MAX_EXTENT = 1 << 32
_TENSOR_MAP_STRIDE_BYTES_END = 1 << 40


@dataclass(frozen=True)
class Tcgen05StaticTensorMap:
    """A static TensorMap of a dense tcgen05 kernel, built over the whole
    tensor argument ``index``.

    The bind loads an operand or an auxiliary input, and stores the output,
    through TMA only where it proves the map over the tensor
    (``cute_mma._tcgen05_tma_tensor_is_aligned`` and the axis its callers
    ask), and the plan records the axis that is staged contiguous.
    ``contiguous`` is the tensor's dimension that the atom's view pairs with
    that axis and ``rank`` the number of dimensions the view fixes.

    A map takes its extents from the launch's tensor and clips at them, but
    for two kinds whose extents are the plan's whatever tensor a launch
    brings, so that the tensor has to hold them.  Over a destination of another
    size than the GEMM the map stops at the rows and columns that both have:
    ``extents`` are those, the fewest elements of the tensor's last two
    dimensions.  A
    radix store's map is the hierarchical layout of the plan, which the bind
    proved over its destination: ``radix_store`` gives each dimension of the
    tensor the fewest elements that hold the store and, in bytes, the stride
    that the layout was proved over (None for a dimension along which the
    store never moves: the layout does not depend on that stride), and
    ``contiguous`` is not read.  ``maps`` is the word of its refusals.
    """

    maps: str
    index: int
    contiguous: int
    rank: int
    extents: tuple[int, int] | None = None
    radix_store: tuple[tuple[int, int | None], ...] | None = None
    interleaved_pair: bool = False
    chunk_pair: bool = False
    pair_min_sizes: tuple[int, ...] | None = None
    rhs_slot_axis: int | None = None
    # ``(outer_dim, inner_dim, contig_checks, min_sizes)`` for a flat 2-D TMA
    # view over a higher-rank tensor (``rhs_flat_view`` / ``d_flat_view``).
    flat_view: (
        tuple[
            int,
            int,
            tuple[tuple[int, int, int], ...],
            tuple[int, ...],
        ]
        | None
    ) = None
    # Minimum required sizes per tensor dim ``(dim, min_size)`` for views that
    # bake compile-time extents (e.g. ``lhs_hier_k_view`` / ``rhs_hier_k_view``).
    hier_min_sizes: tuple[tuple[int, int], ...] = ()
    # Matrix dim indices checked against ``extents`` (default trailing two dims;
    # ``(0, 2)`` when a rank-3 batched destination places its batch axis at dim 1).
    extent_dims: tuple[int, int] = (-2, -1)
    merge_k_dims: tuple[int, int] | None = None

    def refuse_unless_described(
        self,
        alignment: int,
        layout: Sequence[tuple[int, bool, int]] | None,
        *,
        baked: bool,
    ) -> None:
        """Refuse a launch whose tensor the map cannot describe.

        The proof is of the tensors the kernel was bound with, and ``Kernel``
        binds each layout anew; but the bound host function can be handed a
        tensor laid out otherwise, and the map would then be the bind's over
        another layout: a base off a 16-byte boundary or an outer stride off
        a 16-byte multiple addresses other memory than the tensor's, which a
        store writes, a tensor contiguous along another dimension than the
        staged one is not the SMEM layout's, and a map whose extents are the
        plan's reaches past a tensor with fewer elements.  So the proof is
        asked again of the launch: of the base's proved ``alignment`` and of
        the layout as ``arg_signature.launch_layout_facts`` gives it (None
        where the caller does not know it: the base alone is asked), with
        the extents and strides that ``cuTensorMapEncodeTiled`` takes.

        ``baked`` says whether the launch's key bakes the layout into its
        wrapper.  The wrapper compiled for such a key is the same whatever
        stride a dimension of one element has, so that stride is asked
        nothing.  Where the layout stays a runtime value of the wrapper,
        every stride is asked, as the bind's proof asks it.
        """
        if alignment % 16:
            raise exc.BackendUnsupported(
                "cute", f"tcgen05 {self.maps} TensorMaps require 16-byte-aligned bases"
            )
        if layout is None:
            return
        sizes = tuple(size for size, _unit, _stride_bytes in layout)
        if self.radix_store is not None:
            if len(layout) != self.rank or any(
                size < fewest or (held is not None and stride_bytes != held)
                for (size, _unit, stride_bytes), (fewest, held) in zip(
                    layout, self.radix_store, strict=True
                )
            ):
                fewest = tuple(fewest for fewest, _held in self.radix_store)
                held = tuple(held for _fewest, held in self.radix_store)
                strides = tuple(stride_bytes for _size, _unit, stride_bytes in layout)
                raise exc.BackendUnsupported(
                    "cute",
                    f"tcgen05 {self.maps} TensorMaps over a hierarchical "
                    "(view/permute) destination require the binding's layout: "
                    f"this compiled function stores to {fewest} elements along "
                    f"the destination's dimensions, at strides of {held} bytes "
                    "(None: a dimension along which it never moves), not to "
                    f"{sizes} elements at {strides}; a call of the kernel binds "
                    "for the layout it is given",
                )
            return
        if self.pair_min_sizes is not None and (
            len(sizes) != len(self.pair_min_sizes)
            or any(
                size < fewest
                for size, fewest in zip(sizes, self.pair_min_sizes, strict=True)
            )
        ):
            raise exc.BackendUnsupported(
                "cute",
                f"tcgen05 paired stores require at least {self.pair_min_sizes} "
                f"elements along the destination dimensions, not {sizes}",
            )
        if self.interleaved_pair:
            # Contiguous interleaved-pair destination: [M, I, 2] (rank 3) viewed
            # as [M, 2*I], or batched [M, H, J, 2] (rank 4) viewed as [M, 2*J, H].
            # Trailing pair dim has size 2 & unit stride, the penultimate dim
            # has stride 2 elements, and all outer dims have 16B-aligned strides.
            if (
                len(layout) != self.rank
                or self.rank not in (3, 4)
                or layout[-1][0] != 2
                or not layout[-1][1]
                or layout[-2][2] != 2 * layout[-1][2]
                or any(
                    layout[d][2] % 16 != 0 and not (baked and layout[d][0] == 1)
                    for d in range(self.rank - 2)
                )
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    f"tcgen05 {self.maps} interleaved-pair TensorMaps require "
                    f"a contiguous rank-{self.rank} [..., 2] destination with "
                    "16-byte-aligned outer strides",
                )
            return
        if self.chunk_pair:
            # Chunk pair destination [M, 2, I] viewed as two [M, I] slices:
            # dim 2 has unit stride, dim 1 has size 2 with non-overlapping
            # 16B-aligned slot offset (>= I elements), and outer row stride is
            # 16B-aligned and >= 2 slots when M > 1.
            if (
                len(layout) != 3
                or layout[1][0] != 2
                or not layout[2][1]
                or layout[1][2] % 16 != 0
                or layout[1][2] < layout[2][0] * layout[2][2]
                or (
                    not (baked and layout[0][0] == 1)
                    and (
                        layout[0][2] % 16 != 0
                        or (layout[0][0] > 1 and layout[0][2] < 2 * layout[1][2])
                    )
                )
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    f"tcgen05 {self.maps} chunk-pair TensorMaps require "
                    "a contiguous [M, 2, I] destination with 16-byte-aligned "
                    "slot and row strides",
                )
            return
        if self.rhs_slot_axis is not None:
            # 2-slot RHS view (rank 3 [2, J, K]/[J, 2, K] or rank 4
            # [H, 2, J, K]/[H, J, 2, K]): contiguous trailing K dim, static
            # size-2 slot axis with 16B-aligned slot offset, and 16B-aligned
            # outer strides.
            slot_ax = self.rhs_slot_axis
            if (
                len(layout) != self.rank
                or self.rank not in (3, 4)
                or not (0 <= slot_ax < self.rank - 1)
                or not layout[-1][1]
                or layout[slot_ax][0] != 2
                or layout[slot_ax][2] % 16 != 0
                or any(
                    d != slot_ax
                    and layout[d][2] % 16 != 0
                    and not (baked and layout[d][0] == 1)
                    for d in range(self.rank - 1)
                )
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    f"tcgen05 {self.maps} 2-slot RHS TensorMaps require a "
                    f"rank-{self.rank} tensor with contiguous K, size-2 slot "
                    f"axis {slot_ax}, and 16-byte-aligned non-K strides",
                )
            return
        if self.flat_view is not None:
            outer_dim, inner_dim, contig_checks, min_sizes = self.flat_view
            if (
                len(layout) != self.rank
                or (
                    min_sizes
                    and (
                        len(min_sizes) != self.rank
                        or any(
                            layout[d][0] < fewest for d, fewest in enumerate(min_sizes)
                        )
                    )
                )
                or not layout[inner_dim][1]
                or layout[outer_dim][2] % 16 != 0
                or any(
                    layout[o][2] != factor * layout[i][2]
                    for o, i, factor in contig_checks
                )
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    f"tcgen05 {self.maps} TensorMaps over a flattened view require "
                    "matching extents, contiguous merged dims, unit inner stride, "
                    "and 16-byte-aligned outer stride",
                )
            return
        if self.merge_k_dims is not None:
            slot_dim, k_dim = self.merge_k_dims
            if (
                len(layout) != self.rank
                or not (0 <= slot_dim < self.rank)
                or not (0 <= k_dim < self.rank)
                or slot_dim == k_dim
                or layout[slot_dim][0] != 2
                or layout[slot_dim][2] != layout[k_dim][0] * layout[k_dim][2]
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    f"tcgen05 {self.maps} paired-K TensorMaps require a rank-{self.rank} "
                    f"tensor with size-2 slot axis {slot_dim} contiguous with K axis {k_dim}",
                )
            merged_layout = tuple(
                (layout[slot_dim][0] * size, unit, stride_bytes)
                if d == k_dim
                else (size, unit, stride_bytes)
                for d, (size, unit, stride_bytes) in enumerate(layout)
                if d != slot_dim
            )
            adj_contig = (
                self.contiguous - 1 if self.contiguous > slot_dim else self.contiguous
            )
            if not Tcgen05StaticTensorMap(
                self.maps, self.index, adj_contig, self.rank - 1
            )._takes(alignment, merged_layout, baked):
                raise exc.BackendUnsupported(
                    "cute",
                    f"tcgen05 {self.maps} paired-K TensorMaps require a contiguous "
                    f"axis {self.contiguous} and 16-byte-aligned non-contiguous strides",
                )
            return
        if not self._takes(alignment, layout, baked):
            raise exc.BackendUnsupported(
                "cute",
                f"tcgen05 {self.maps} TensorMaps require the binding's contiguous "
                "axis and 16-byte-aligned outer strides",
            )
        if self.extents is not None:
            actual_extents = (
                sizes[self.extent_dims[0]],
                sizes[self.extent_dims[1]],
            )
            if any(
                size < fewest
                for size, fewest in zip(actual_extents, self.extents, strict=True)
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    f"tcgen05 {self.maps} TensorMaps over a destination larger than "
                    f"the GEMM require one that holds the GEMM's {self.extents} rows "
                    f"and columns, not {actual_extents}",
                )
        if self.hier_min_sizes and any(
            sizes[dim] < fewest for dim, fewest in self.hier_min_sizes
        ):
            raise exc.BackendUnsupported(
                "cute",
                f"tcgen05 {self.maps} hierarchical-K TensorMaps require extents "
                f"at least {self.hier_min_sizes}, not {sizes}",
            )
        if not self._encodes(layout, baked):
            raise exc.BackendUnsupported(
                "cute",
                f"tcgen05 {self.maps} TensorMaps take 1 to 2**32 elements along "
                "each dimension and outer strides under 2**40 bytes",
            )

    def _takes(
        self, alignment: int, layout: Sequence[tuple[int, bool, int]], baked: bool
    ) -> bool:
        """Whether the map over a tensor as the launch lays it out is the
        bind's: the view's rank, the unit stride on the staged dimension and
        what ``tensor_map_describes`` asks.  A dimension of one element of a
        baked layout stands as the map has it: the unit stride where it is
        the staged one, a repeated element elsewhere."""
        if len(layout) != self.rank:
            return False
        staged = range(self.rank)[self.contiguous]
        asked = [
            (index == staged, 0) if baked and size == 1 else (unit, stride_bytes)
            for index, (size, unit, stride_bytes) in enumerate(layout)
        ]
        return asked[staged][0] and tensor_map_describes(alignment, asked)

    def _encodes(self, layout: Sequence[tuple[int, bool, int]], baked: bool) -> bool:
        """Whether the driver's encoder takes what the map takes from the
        launch's tensor: its extents (but the two that ``extents`` replace)
        and its strides (the contiguous dimension's is one element), but
        that of a baked dimension of one element, which is asked nothing."""
        from_the_launch = layout if self.extents is None else layout[:-2]
        return all(
            0 < size <= _TENSOR_MAP_MAX_EXTENT
            for size, _unit, _stride_bytes in from_the_launch
        ) and all(
            (baked and size == 1) or stride_bytes < _TENSOR_MAP_STRIDE_BYTES_END
            for size, _unit, stride_bytes in layout
        )


def _plan_order(plan: dict[str, object], key: str) -> tuple[int, ...] | None:
    value = plan.get(key)
    return None if value is None else tuple(cast("Sequence[int]", value))


def _plan_argument(plan: dict[str, object], key: str) -> int | None:
    """The tensor argument that ``plan`` names under ``key``; None where it
    names none.  The plan's emitter reads the same key, so no wrapper, and no
    map, is built for a plan without it."""
    value = plan.get(key)
    return value if isinstance(value, int) else None


def tcgen05_static_tensor_maps(
    plan: dict[str, object],
) -> tuple[Tcgen05StaticTensorMap, ...]:
    """The static TensorMaps that the dense emitters build for ``plan`` in a
    kernel without a worklist's (``tcgen05_has_worklist_tensormaps``): over
    each operand that TMA loads (``tcgen05_ab_tma``), over the output
    (``tcgen05_d_tma``) and over an auxiliary input (``tcgen05_aux_tma``);
    none for another kind, none over a tensor argument that the plan does not
    name, and none for a radix store whose plan does not record the store's
    sizes and strides.  The flat grouped kinds that share the A/B emitter
    always name a worklist's maps."""
    kind = plan.get("kind")
    if kind == "tcgen05_ab_tma":
        # The views of ``emit_ab_tma``: the MMA's A as (M, K[, L]) and its B
        # as (N, K[, L]), each staged along K or along the other axis of its
        # matrix. A side copied by the epilogue warps has no map.
        lhs_view = _plan_order(plan, "lhs_tma_order") or (0, 1)
        rhs_view = _plan_order(plan, "rhs_tma_order") or (
            (1, 2, 0) if plan.get("rhs_rank3_grouped_nt") else (1, 0)
        )
        prologue_side = plan.get("prologue_side")
        prologue_raw_mode = plan.get("prologue_raw_mode") or "inplace"
        skip_a = bool(plan.get("a_cp_async")) or (
            prologue_side == "A"
            and prologue_raw_mode in ("ldg", "row_gather", "tma_shifted")
        )
        skip_b = bool(plan.get("b_cp_async")) or (
            prologue_side == "B"
            and prologue_raw_mode in ("ldg", "row_gather", "tma_shifted")
        )
        operands = (
            *(
                ()
                if skip_a or prologue_side in ("A", "AB")
                else (("lhs_idx", lhs_view, bool(plan.get("a_k_major", True))),)
            ),
            *(
                ()
                if skip_b or prologue_side in ("B", "AB")
                else (("rhs_idx", rhs_view, bool(plan.get("b_k_major"))),)
            ),
            *(
                (("rhs2_idx", rhs_view, bool(plan.get("b_k_major"))),)
                if plan.get("rhs2_idx") is not None
                else ()
            ),
        )
        slot_axis = plan.get("rhs_slot_axis")
        slot_rank = plan.get("rhs_slot_rank")
        maps: list[Tcgen05StaticTensorMap] = []
        lhs_flat_view = plan.get("lhs_flat_view")
        rhs_flat_view = plan.get("rhs_flat_view")
        lhs_hier_k_view = plan.get("lhs_hier_k_view")
        rhs_hier_k_view = plan.get("rhs_hier_k_view")
        for key, view, k_major in operands:
            index = _plan_argument(plan, key)
            if index is not None:
                hier_view = (
                    lhs_hier_k_view
                    if key == "lhs_idx"
                    else rhs_hier_k_view
                    if key == "rhs_idx"
                    else None
                )
                if isinstance(hier_view, dict):
                    staged = int(
                        hier_view["k_in_dim"] if k_major else hier_view["mn_dim"]
                    )
                    min_dims: list[tuple[int, int]] = [
                        (int(hier_view["mn_dim"]), int(hier_view["mn_size"])),
                        (int(hier_view["k_in_dim"]), int(hier_view["k_in"])),
                        (int(hier_view["k_out_dim"]), int(hier_view["k_out"])),
                    ]
                    if isinstance(hier_view.get("batch_dim"), int) and isinstance(
                        hier_view.get("batch_size"), int
                    ):
                        min_dims.append(
                            (int(hier_view["batch_dim"]), int(hier_view["batch_size"]))
                        )
                    maps.append(
                        Tcgen05StaticTensorMap(
                            "A/B",
                            index,
                            staged,
                            int(hier_view["rank"]),
                            hier_min_sizes=tuple(min_dims),
                        )
                    )
                elif key == "rhs_idx" and isinstance(slot_axis, int):
                    assert isinstance(slot_rank, int), (
                        "rhs_slot_rank is required whenever rhs_slot_axis is set"
                    )
                    maps.append(
                        Tcgen05StaticTensorMap(
                            "A/B",
                            index,
                            slot_rank - 1,
                            slot_rank,
                            rhs_slot_axis=slot_axis,
                        )
                    )
                elif isinstance(
                    (
                        flat_view := (
                            lhs_flat_view
                            if key == "lhs_idx"
                            else rhs_flat_view
                            if key == "rhs_idx"
                            else None
                        )
                    ),
                    dict,
                ):
                    sdims = cast("Sequence[int]", flat_view["stride_dims"])
                    checks = tuple(
                        (int(c[0]), int(c[1]), int(c[2]))
                        for c in cast(
                            "Sequence[Sequence[int]]",
                            flat_view.get("contig_checks", ()),
                        )
                    )
                    outer_d, inner_d = (
                        (int(sdims[0]), int(sdims[1]))
                        if k_major
                        else (int(sdims[1]), int(sdims[0]))
                    )
                    min_sizes = tuple(
                        int(s)
                        for s in cast("Sequence[int]", flat_view.get("min_sizes", ()))
                    )
                    maps.append(
                        Tcgen05StaticTensorMap(
                            "A/B",
                            index,
                            inner_d,
                            int(flat_view["rank"]),
                            flat_view=(outer_d, inner_d, checks, min_sizes),
                        )
                    )
                else:
                    staged = view[1 if k_major else 0]
                    rhs_merge = (
                        plan_optional_merge_k_dims(plan, "rhs_merge_k_dims")
                        if key == "rhs_idx"
                        else None
                    )
                    maps.append(
                        Tcgen05StaticTensorMap(
                            "A/B",
                            index,
                            staged,
                            len(view) + (1 if rhs_merge is not None else 0),
                            merge_k_dims=rhs_merge,
                        )
                    )
        # a members loop's (or 1-CTA dual-B's) own operands, one map each: its
        # B tensors (``rhs_member_idxs``) or its A tensors (``lhs_member_idxs``)
        b_staged = rhs_view[1 if plan.get("b_k_major") else 0]
        seen_member_b: set[int] = set()
        for index in cast("Sequence[int]", plan.get("rhs_member_idxs") or ()):
            if isinstance(slot_axis, int):
                if index in seen_member_b:
                    continue
                seen_member_b.add(index)
                assert isinstance(slot_rank, int), (
                    "rhs_slot_rank is required whenever rhs_slot_axis is set"
                )
                maps.append(
                    Tcgen05StaticTensorMap(
                        "A/B",
                        index,
                        slot_rank - 1,
                        slot_rank,
                        rhs_slot_axis=slot_axis,
                    )
                )
            else:
                maps.append(
                    Tcgen05StaticTensorMap("A/B", index, b_staged, len(rhs_view))
                )
        a_staged = lhs_view[1 if plan.get("a_k_major", True) else 0]
        maps.extend(
            Tcgen05StaticTensorMap("A/B", index, a_staged, len(lhs_view))
            for index in cast("Sequence[int]", plan.get("lhs_member_idxs") or ())
        )
        if prologue_side in ("A", "B", "AB"):
            raw_uses_tma = prologue_raw_mode not in ("row_gather", "tma_shifted") and (
                prologue_raw_mode != "ldg"
                or (
                    bool(plan.get("a_source_tmem"))
                    and prologue_side == "A"
                    and plan.get("prologue_raw_major", "k") == "k"
                    and not bool(plan.get("prologue_is_packed_int4"))
                )
            )
            if raw_uses_tma:
                raw_idx = _plan_argument(plan, "prologue_raw_arg_idx")
                if raw_idx is not None:
                    raw_order = _plan_order(plan, "prologue_raw_tma_order") or (0, 1)
                    raw_staged = (
                        raw_order[0]
                        if (
                            prologue_raw_mode == "inplace"
                            and plan.get("prologue_raw_major") == "mn"
                        )
                        else raw_order[1]
                    )
                    raw_merge = plan_optional_merge_k_dims(
                        plan, "prologue_raw_merge_k_dims"
                    )
                    maps.append(
                        Tcgen05StaticTensorMap(
                            "A/B",
                            raw_idx,
                            raw_staged,
                            len(raw_order) + (1 if raw_merge is not None else 0),
                            merge_k_dims=raw_merge,
                        )
                    )
            if prologue_side == "AB":
                b_raw_idx = _plan_argument(plan, "prologue_b_raw_arg_idx")
                if b_raw_idx is not None:
                    b_raw_order = _plan_order(plan, "prologue_b_raw_tma_order") or (
                        0,
                        1,
                    )
                    maps.append(
                        Tcgen05StaticTensorMap(
                            "A/B", b_raw_idx, b_raw_order[1], len(b_raw_order)
                        )
                    )
            for s_entry in cast(
                "Sequence[dict[str, object]]", plan.get("prologue_side_2d") or ()
            ):
                s_idx = _plan_argument(s_entry, "arg_idx")
                if s_idx is not None:
                    s_order = _plan_order(s_entry, "tma_order") or (0, 1)
                    s_staged = (
                        s_order[0]
                        if (s_entry.get("mode") == "sw128" and s_entry.get("mn_major"))
                        else s_order[1]
                    )
                    maps.append(
                        Tcgen05StaticTensorMap("A/B", s_idx, s_staged, len(s_order))
                    )
            # TMEM-A TMA-staged 1-D K-vectors: rank-1, contiguous on dim 0,
            # 16-byte aligned base.
            for kv_entry in cast(
                "Sequence[dict[str, object]]", plan.get("prologue_a_kvecs") or ()
            ):
                kv_idx = _plan_argument(kv_entry, "arg_idx")
                if kv_idx is not None:
                    maps.append(Tcgen05StaticTensorMap("A/B", kv_idx, 0, 1))
        return tuple(maps)
    if kind == "tcgen05_d_tma":
        # The view of ``emit_d_tma``: (M, N[, L]) of the MMA's orientation,
        # staged along M (the column-major D tile, which the N,M orientation
        # stores) or along N.
        d_idx = _plan_argument(plan, "d_idx")
        if d_idx is None:
            return ()
        nm = tcgen05_plan_orientation(plan) == "nm"
        chunk = plan.get("d_chunk_slot") is not None
        if chunk or plan.get("d_interleaved_pair"):
            rank = 4 if plan.get("d_leading_passthrough") else 3
            return (
                Tcgen05StaticTensorMap(
                    "D",
                    d_idx,
                    rank - 1,
                    rank,
                    chunk_pair=chunk,
                    interleaved_pair=not chunk,
                    pair_min_sizes=_plan_order(plan, "d_pair_min_sizes"),
                ),
            )
        if isinstance((d_flat_view := plan.get("d_flat_view")), dict):
            sdims = cast("Sequence[int]", d_flat_view["stride_dims"])
            checks = tuple(
                (int(c[0]), int(c[1]), int(c[2]))
                for c in cast(
                    "Sequence[Sequence[int]]", d_flat_view.get("contig_checks", ())
                )
            )
            outer_d, inner_d = (
                (int(sdims[1]), int(sdims[0]))
                if plan.get("d_column_major")
                else (int(sdims[0]), int(sdims[1]))
            )
            min_sizes = tuple(
                int(s) for s in cast("Sequence[int]", d_flat_view.get("min_sizes", ()))
            )
            return (
                Tcgen05StaticTensorMap(
                    "output",
                    d_idx,
                    inner_d,
                    int(d_flat_view["rank"]),
                    flat_view=(outer_d, inner_d, checks, min_sizes),
                ),
            )
        if plan.get("rank3_mnl_tensor"):
            # (a swapped GEMM's map addresses the destination's transposed
            # view too, ``d_transposed``: its M is the destination's N)
            view = (1, 0) if nm or plan.get("d_transposed") else (0, 1)
        elif plan.get("d_hier_layout") is not None:
            # A radix store's map is the hierarchical layout of the plan,
            # which records with it what a tensor must have to hold the
            # store: how far the store reaches along each dimension, and the
            # strides of the dimensions along which it moves.  A program
            # generated before the plan recorded them has nothing to hold a
            # launch to: no map is asked for it, as before.
            fewest = plan.get("d_hier_reach")
            held = plan.get("d_hier_stride_bytes")
            if fewest is None or held is None:
                return ()
            radix_store = tuple(
                zip(
                    cast("Sequence[int]", fewest),
                    cast("Sequence[int | None]", held),
                    strict=True,
                )
            )
            return (
                Tcgen05StaticTensorMap(
                    "output", d_idx, 0, len(radix_store), radix_store=radix_store
                ),
            )
        elif plan.get("d_leading_passthrough"):
            d_lp_count = int(cast("int", plan.get("d_leading_passthrough_count", 1)))
            view = (
                (2, 3, 1, 0)
                if d_lp_count == 2
                else ((0, 2, 1) if plan.get("d_batch_dim") == 1 else (1, 2, 0))
            )
        else:
            view = (0, 1)
        along_m = nm or bool(plan.get("d_column_major"))
        # A destination of another size than the GEMM, which the plan records in
        # the M,N orientation: the view stops at the rows and columns of both.
        extents = cast("tuple[int, int] | None", _plan_order(plan, "d_extents"))
        extent_dims = (
            (0, 2)
            if plan.get("d_leading_passthrough") and plan.get("d_batch_dim") == 1
            else (-2, -1)
        )
        return (
            Tcgen05StaticTensorMap(
                "output",
                d_idx,
                view[0 if along_m else 1],
                len(view),
                extents,
                extent_dims=extent_dims,
            ),
        )
    if kind == "tcgen05_aux_tma":
        # The contiguous axis follows the auxiliary tensor's own layout.
        c_idx = _plan_argument(plan, "c_idx")
        rank = 3 if plan.get("c_leading_passthrough") else 2
        contiguous = rank - (2 if plan.get("c_column_major") else 1)
        return (
            ()
            if c_idx is None
            else (Tcgen05StaticTensorMap("aux", c_idx, contiguous, rank),)
        )
    return ()
