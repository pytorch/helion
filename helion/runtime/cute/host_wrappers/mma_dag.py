"""Host side of the ``cute_mma_dag`` emitters: the alias guard over the
tensor arguments of a mma_dag launch (and, from the registry, the host
wrapper emitters of its TMA, alias, fixup and split-K plan kinds).
"""

from __future__ import annotations

import bisect
import operator
from typing import TYPE_CHECKING
from typing import NoReturn
from typing import cast

import torch

from .... import exc
from ..arg_signature import schema_pointer_alignment
from ..launch_descriptor import cute_launch_descriptor
from .context import HostWrapperContext
from .context import HostWrapperEmitter
from .flash import ROW_MMA_DEPENDENCIES

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence


def tensor_byte_span(tensor: torch.Tensor) -> int:
    """Bytes from the tensor's first element to one past its last (the span
    of storage its view can touch; 0 for an empty tensor)."""
    if tensor.numel() == 0:
        return 0
    last = 0
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        last += (size - 1) * stride
    return (last + 1) * tensor.element_size()


def _byte_layout(tensor: torch.Tensor) -> tuple[tuple[int, int], ...]:
    """(stride in bytes, extent) of every dim of ``tensor`` that has more than one
    element, and of the bytes of an element."""
    width = tensor.element_size()
    dims = zip(tensor.shape, tensor.stride(), strict=True)
    return (1, width), *((stride * width, size) for size, stride in dims if size > 1)


def _laid_out_as(tensor: torch.Tensor, compiled: object) -> bool:
    """Whether a kernel that was compiled for ``compiled``, the bytes of an element, the
    sizes and the strides, addresses the elements that ``tensor`` has."""
    if not isinstance(compiled, tuple):
        return False
    width, sizes, strides = compiled
    return (
        width == tensor.element_size()
        and sizes == tuple(tensor.shape)
        and all(
            size <= 1 or stride == want
            for size, stride, want in zip(sizes, tensor.stride(), strides, strict=True)
        )
    )


def columns_are_disjoint(
    first: tuple[tuple[int, int], ...],
    second: tuple[tuple[int, int], ...],
    offset: int,
) -> bool:
    """Whether two tensors whose spans overlap share no byte, because they are
    different columns of one matrix (``dk[..., :128]`` and ``dk[..., 128:]``).

    ``second`` starts ``offset`` bytes behind ``first``, both as ``_byte_layout``.
    For a row pitch that divides every wider stride of the two, each tensor's bytes
    have the residues of one row of it: a window as long as the span of its narrower
    dims.  Two windows that do not meet, nor wrap around the pitch, share no byte.
    """
    for pitch in {stride for stride, _size in (*first, *second) if stride > 0}:
        windows = []
        for layout in (first, second):
            wide = [stride for stride, _size in layout if stride >= pitch]
            if any(stride % pitch for stride in wide):
                break
            windows.append(
                1
                + sum(stride * (size - 1) for stride, size in layout if stride < pitch)
            )
        if len(windows) < 2:
            continue
        start = offset % pitch
        if start >= windows[0] and start + windows[1] <= pitch:
            return True
    return False


_COMPILED_FOR = (
    "the kernel addresses the tensor by what it was compiled for (the tensor "
    "is another than the kernel was bound for, or a function that the "
    "kernel's host code calls laid it out otherwise than it did in the trace)"
)
_INTEGER_TYPES = {
    str(dtype): torch.iinfo(dtype)
    for dtype in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    )
}


def _reads_every_value(compiled: str, live: str) -> bool:
    """Whether a kernel that was compiled for the integer type ``compiled``
    reads every element of another integer type ``live`` as its value: a
    signed type that is narrower than a signed ``compiled``. An unsigned
    ``live`` is none: a schedule loads an element by the launch's width as
    a signed number (the pointer that it is handed carries no sign), which
    reads 128 of eight unsigned bits as -128.

    That each value is read right says nothing of what the source computes
    of the values in the launch's type. The kernel converts an element to
    ``compiled`` and runs the source's arithmetic in that type, so a
    difference that wraps in a narrower ``live`` does not wrap in the
    kernel: of the int16 offsets -32768 and 256 the source's count in int16
    is -32512, and the count of a kernel compiled for int32 is 33024."""
    want, have = _INTEGER_TYPES.get(compiled), _INTEGER_TYPES.get(live)
    return want is not None and have is not None and want.min <= have.min < 0


def _check_compiled_layout(
    name: str,
    tensor: torch.Tensor,
    stored: bool,
    dtype: object,
    sizes: object,
    strides: object,
    *,
    exact_dtype: bool = False,
) -> None:
    """Refuses a launch that lays a guarded tensor out otherwise than its
    kernel addresses it. The guard measures the launch's tensor, and the
    kernel addresses it in elements of the trace's type, by the sizes that
    the trace held as constants and, where a schedule compiled them, by the
    trace's strides. ``dtype``, ``sizes`` and ``strides`` are what the plan
    names for the tensor: the element type, a number a dimension, and None
    for a size that the kernel reads at the launch; ``strides`` is None
    where no schedule compiled them. What is compared is what the kernel's
    addresses and arithmetic depend on:

    - The compressed scalar split requires the traced type at every
      access. The grouped schedules explicitly convert their integer
      loads, so the following compatibility applies to those schedules.
    - The element type, a type of the same width too. A loaded tensor of
      integers may have a signed integer type that is narrower than its
      signed compiled type (``_reads_every_value``): it is one that the
      kernel indexes by (a layout's offsets), and every schedule loads its
      elements by the launch's width, as signed numbers, and converts them
      to the compiled type before it computes with them. Each value of
      such a tensor is read right, and the source's arithmetic runs in the
      compiled type: a table of the narrower type whose own subtraction
      would wrap is computed without the wrap. That is the contract of a
      launch with a layout of another type: its entries convert exactly,
      and the arithmetic on them is the bind's. The conversion changes a
      value that the compiled type does not hold, and the signed load one
      in the upper half of an unsigned type, so a wider type and an
      unsigned type are refused, whatever values the launch holds. A plan
      names no type for the layout of a worklist that reads its groups on
      the device: the worklist's own plan names it where its config holds
      a launch to the bind's type (``device_layout_dtype``, asked by
      ``launcher._validate_held_layouts``), and the layout of a worklist
      that names none is not compared.
    - Every size of a loaded tensor. A ``stored`` tensor may have more
      elements than the compiled size in a dimension: the elements that
      the kernel was compiled for lie where it addresses them, and the
      guard measures the whole tensor of the launch.
    - The strides, where the plan names them, whatever the sizes. A stride
      that addresses nothing is not compared: that of a dimension of fewer
      than two elements, and every stride of a tensor without elements.

    What a TensorMap of the launch's layout addresses is not judged here:
    the base, the stored axis and the row stride of an operand or an output
    that a dense row union reads or stores through one. Every static
    TensorMap of the dense plans is asked that where its wrapper is emitted
    or its launch is marshalled (``tcgen05_static_tensor_maps``)."""
    live_dtype = str(tensor.dtype)
    if (
        isinstance(dtype, str)
        and live_dtype != dtype
        and (exact_dtype or stored or not _reads_every_value(dtype, live_dtype))
    ):
        raise exc.BackendUnsupported(
            "cute",
            f"cute_mma_dag argument {name!r} has the element type "
            f"{live_dtype} at this launch, and its kernel was compiled for "
            f"{dtype}, the type of its trace; {_COMPILED_FOR}",
        )
    live_sizes = tuple(tensor.shape)
    if isinstance(sizes, list) and live_sizes != tuple(sizes):
        _refuse_other_layout(name, "size", live_sizes, sizes, live_sizes, stored)
    if isinstance(strides, list) and 0 not in live_sizes:
        live_strides = tensor.stride()
        if live_strides != tuple(strides):
            _refuse_other_layout(
                name, "stride", live_strides, strides, live_sizes, False
            )


def _refuse_other_layout(
    name: str,
    what: str,
    live: tuple[int, ...],
    compiled: list[object],
    live_sizes: tuple[int, ...],
    more_passes: bool,
) -> None:
    """The refusal of ``_check_compiled_layout`` for the first dimension
    whose ``live`` number is not the ``compiled`` one, if one is compared;
    with ``more_passes`` a larger number than the compiled one passes, and
    the refusal of a smaller one says so."""
    if len(compiled) != len(live):
        raise exc.BackendUnsupported(
            "cute",
            f"cute_mma_dag argument {name!r} has {len(live)} dimensions at "
            f"this launch, and its kernel was compiled for {len(compiled)}",
        )
    for dim, (have, want) in enumerate(zip(live, compiled, strict=True)):
        if (
            want is None
            or have == want
            or (what == "stride" and live_sizes[dim] < 2)
            or (more_passes and isinstance(want, int) and have > want)
        ):
            continue
        compiled_for = (
            f"fewer than the {what} {want} of its trace, which its kernel writes"
            if more_passes
            else f"and its kernel was compiled for the {what} {want} of its trace"
        )
        raise exc.BackendUnsupported(
            "cute",
            f"cute_mma_dag argument {name!r} has the {what} {have} in "
            f"dimension {dim} at this launch, {compiled_for}; {_COMPILED_FOR}",
        )


ALIAS_PASSED_LIMIT = 64


class MmaDagAliasGuard:
    """Refuses a cute_mma_dag launch whose tensor arguments alias.

    The planner admits a program whose loads and stores touch distinct
    storages and the emitter hoists side loads and stages tiles ahead of
    the stores on that proof.  The proof is over the fake tensors the
    kernel is compiled against (one storage per argument), so a caller
    passing one tensor, or two views of one buffer, under two names is
    only visible here: the byte span of every stored argument must not
    overlap any other tensor argument's.  Two loads may alias freely (the
    engine passes views of one tensor and the same tensor twice).

    A grouped worklist whose bind does not prove its stored tensors apart
    from the tensors it loads carries the same guard, and its plan names
    its own ``family`` for the refusal's words.  So does a fused tcgen05
    epilogue whose calls are not checked against the bind's storage facts,
    over its destination and the tensors that its program loads.

    The spans follow from the pinned tensor metadata, so a guard built for
    one launch holds for the fast relaunches that share that metadata; the
    per-launch work is the pointers, and a launch repeating a pointer set
    that passed recently (the allocator cycles through a few blocks for a
    workload's fresh outputs) is not checked again.  A stored span overlaps
    another iff more than one span (its own) begins before it ends and
    does not end before it begins: two bisections per store over the
    sorted begins and ends; only a failure names the pair.

    Spans of two sets of columns of one matrix overlap although they share no byte.
    Where a cute_mma_dag kernel takes such views of a tensor itself (``dk[..., :128]``)
    or gets one as an argument, its plan names the layouts that it was compiled for
    (``column_layouts``, by tensor name), and a pair that both have at the launch may be
    such columns
    (``columns_are_disjoint``).  Every other overlap of a stored span is refused.

    A plan may name the layout that its kernel was compiled for
    (``compiled_dtypes``, ``compiled_sizes`` and ``compiled_strides``, by
    tensor name: the plan of a grouped output that is not proved fresh). The
    spans are of the launch's tensors and such a kernel addresses by its own
    element types and numbers, so the guard is built only for a launch that
    lays those tensors out as the kernel addresses them
    (``_check_compiled_layout``).
    """

    __slots__ = (
        "aligned",
        "family",
        "indices",
        "layouts",
        "names",
        "passed",
        "pick",
        "spans",
        "stores",
    )

    def __init__(self, plan: dict[str, object], args: tuple[object, ...]) -> None:
        indices = plan.get("tensor_idx")
        names = plan.get("tensor_names")
        stored = plan.get("stored")
        if (
            not isinstance(indices, list)
            or not isinstance(names, list)
            or not isinstance(stored, list)
            or len(indices) != len(names)
            or len(indices) != len(stored)
        ):
            raise exc.BackendUnsupported("cute", "invalid mma_dag alias plan")
        dtypes = plan.get("compiled_dtypes", {})
        sizes = plan.get("compiled_sizes", {})
        strides = plan.get("compiled_strides", {})
        aligned_spec = plan.get("aligned_bytes", {})
        columns = plan.get("column_layouts", {})
        if (
            not isinstance(columns, dict)
            or not isinstance(dtypes, dict)
            or not isinstance(sizes, dict)
            or not isinstance(strides, dict)
            or not isinstance(aligned_spec, dict)
        ):
            raise exc.BackendUnsupported("cute", "invalid mma_dag alias plan")
        kept: list[int] = []
        kept_names: list[str] = []
        stores: list[int] = []
        spans: list[int] = []
        layouts: list[tuple[tuple[int, int], ...] | None] = []
        aligned: list[tuple[int, int]] = []
        for index, name, is_store in zip(indices, names, stored, strict=True):
            if type(index) is not int or not isinstance(name, str):
                raise exc.BackendUnsupported("cute", "invalid mma_dag alias plan")
            if not 0 <= index < len(args):
                raise exc.BackendUnsupported(
                    "cute", f"missing mma_dag argument {name!r}"
                )
            tensor = args[index]
            if not isinstance(tensor, torch.Tensor):
                raise exc.BackendUnsupported(
                    "cute", f"mma_dag argument {name!r} is not a tensor"
                )
            if name in sizes:
                _check_compiled_layout(
                    name,
                    tensor,
                    bool(is_store),
                    dtypes.get(name),
                    sizes.get(name),
                    strides.get(name),
                    exact_dtype=plan.get("exact_dtypes") is True,
                )
            span = tensor_byte_span(tensor)
            if span == 0:
                continue
            if name in aligned_spec:
                req = aligned_spec[name]
                if type(req) is not int or req <= 0:
                    raise exc.BackendUnsupported("cute", "invalid mma_dag alias plan")
                aligned.append((len(kept), req))
            if is_store:
                stores.append(len(kept))
            kept.append(index)
            kept_names.append(name)
            spans.append(span)
            layouts.append(
                _byte_layout(tensor)
                if _laid_out_as(tensor, columns.get(name))
                else None
            )
        # The kernel family that the refusal names. A plan may state its own:
        # the block-scaled contraction's alias plan does, and its names are
        # tensor roles.
        self.family = str(plan.get("family", "cute_mma_dag"))
        self.indices = tuple(kept)
        self.names = tuple(kept_names)
        self.spans = tuple(spans)
        self.layouts = tuple(layouts)
        self.stores = tuple(stores)
        self.aligned = tuple(aligned)
        # The guarded tensors of a launch (``args[index]`` for each index).
        self.pick = cast(
            "Callable[[tuple[object, ...]], Sequence[torch.Tensor]]",
            operator.itemgetter(*kept)
            if len(kept) > 1
            else (lambda args: tuple(args[index] for index in kept)),
        )
        self.passed: set[tuple[int, ...]] = set()

    def check(self, args: tuple[object, ...]) -> None:
        self.check_begins(tuple(map(torch.Tensor.data_ptr, self.pick(args))))

    def check_begins(self, begins: tuple[int, ...]) -> None:
        """``check`` on the guarded tensors' data pointers in ``indices``
        order (the fast relaunch gathers them once for every guard)."""
        if begins in self.passed:
            return
        for pos, align in self.aligned:
            if begins[pos] % align != 0:
                raise exc.BackendUnsupported(
                    "cute",
                    f"{self.family} argument {self.names[pos]!r} base pointer "
                    f"is not {align}-byte aligned",
                )
        ends = tuple(map(operator.add, begins, self.spans))
        sorted_begins = sorted(begins)
        sorted_ends = sorted(ends)
        for store in self.stores:
            if (
                bisect.bisect_left(sorted_begins, ends[store])
                - bisect.bisect_right(sorted_ends, begins[store])
                > 1
            ):
                self.check_columns(store, begins, ends)
        if len(self.passed) >= ALIAS_PASSED_LIMIT:
            self.passed.clear()
        self.passed.add(begins)

    def check_columns(
        self, store: int, begins: tuple[int, ...], ends: tuple[int, ...]
    ) -> None:
        """Refuse the launch unless every tensor whose span meets that of ``store``
        holds other columns of the same rows."""
        own = self.layouts[store]
        for index, layout in enumerate(self.layouts):
            if (
                index != store
                and begins[index] < ends[store]
                and begins[store] < ends[index]
                and (
                    own is None
                    or layout is None
                    or not columns_are_disjoint(
                        own, layout, begins[index] - begins[store]
                    )
                )
            ):
                self.refuse(store, index)

    def refuse(self, store: int, other: int) -> NoReturn:
        first, second = sorted((store, other))
        raise exc.BackendUnsupported(
            "cute",
            f"{self.family} arguments {self.names[first]!r} and "
            f"{self.names[second]!r} alias (their storage overlaps); the "
            "kernel reads and writes them as distinct tensors",
        )


def mma_dag_alias_guard(
    cute_kernel: object, args: tuple[object, ...]
) -> MmaDagAliasGuard | None:
    plan = cute_launch_descriptor(cute_kernel).alias_plan
    if plan is None:
        return None
    return MmaDagAliasGuard(plan, args)


def emit_alias(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``helion_mma_dag_alias``: launch-time argument metadata for the alias guard; nothing to prepare on the host."""
    # cute_mma_dag: launch-time argument metadata for the alias guard
    # (``MmaDagAliasGuard``); nothing to prepare on the host.


def emit_split_k(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``helion_tcgen05_split_k``: the partial/counter workspace pointer, a wrapper host scalar passed on after the ordinary arguments."""
    # tcgen05 split-K: the partial/counter workspace pointer, a wrapper
    # host scalar of ``_build_cute_schema_and_args`` passed on to the
    # kernel after the ordinary arguments (and the tensor maps).
    param = plan.get("param")
    if not isinstance(param, str):
        raise exc.BackendUnsupported("cute", "invalid tcgen05 split-K wrapper plan")
    ctx.call_args.append(param)


def emit_merged_sync(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``helion_tcgen05_merged_sync``: the inter-phase counter workspace
    pointer, a wrapper host scalar passed on after the ordinary arguments."""
    param = plan.get("param")
    if not isinstance(param, str):
        raise exc.BackendUnsupported("cute", "invalid tcgen05 merged-sync wrapper plan")
    ctx.call_args.append(param)


def emit_side_k_stats(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``helion_tcgen05_side_k_stats``: the read-only side-K stats cache workspace pointer, a wrapper host scalar passed on after the ordinary arguments."""
    param = plan.get("param")
    if not isinstance(param, str):
        raise exc.BackendUnsupported(
            "cute", "invalid tcgen05 side-K stats wrapper plan"
        )
    ctx.call_args.append(param)


def emit_fixup(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``helion_mma_dag_fixup``: the exchange workspace's pointer, a wrapper host scalar passed on after the ordinary arguments."""
    # cute_mma_dag fixup split: the exchange workspace's pointer, a
    # wrapper host scalar of ``_build_cute_schema_and_args`` passed on
    # to the kernel after the ordinary arguments (and the tensor maps).
    param = plan.get("param")
    if not isinstance(param, str):
        raise exc.BackendUnsupported("cute", "invalid mma_dag fixup wrapper plan")
    ctx.call_args.append(param)


def emit_tma(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``helion_mma_dag_tma``: one tiled TMA descriptor per operand, built over the wrapper's tensor views and passed as grid constants."""
    # cute_mma_dag tcgen05 mode: one tiled TMA descriptor per operand,
    # built here over the wrapper's tensor views and passed to the kernel
    # as grid constants after the ordinary arguments.  The launch keeps
    # the generic flat grid.
    count = ctx.plan_int("tma_count")
    if count <= 0 or count > 16:
        raise exc.BackendUnsupported("cute", "invalid mma_dag tensor-map count")
    tma_params: list[str] = []
    for index in range(count):
        param = plan.get(f"tma{index}_param")
        dims = plan.get(f"tma{index}_dims")
        box = plan.get(f"tma{index}_box")
        swizzle = plan.get(f"tma{index}_swizzle")
        tensor_idx = ctx.plan_int(f"tma{index}_idx")
        if (
            not isinstance(param, str)
            or not isinstance(dims, (list, tuple))
            or not isinstance(box, (list, tuple))
            or len(dims) != len(box)
            or not 1 <= len(dims) <= 5
            or not all(type(d) is int and d >= 0 for d in dims)
            or len(set(dims)) != len(dims)
            or not all(type(b) is int and 1 <= b <= 256 for b in box)
            or swizzle not in ("none", "s32b", "s64b", "s128b", "s128b_atom_32b")
        ):
            raise exc.BackendUnsupported(
                "cute", "invalid mma_dag tensor-map wrapper plan"
            )
        if ctx.schema_key is not None and (
            schema_pointer_alignment(ctx.schema_key[tensor_idx]) % 16
        ):
            raise exc.BackendUnsupported(
                "cute", "mma_dag tensor maps require 16-byte-aligned bases"
            )
        tf32 = ", tf32=True" if plan.get(f"tma{index}_tf32") is True else ""
        ctx.body.append(
            f"    {param} = _helion_mma_dag_tensor_map(arg{tensor_idx}, "
            f"{tuple(dims)!r}, {tuple(box)!r}, {swizzle!r}{tf32})"
        )
        tma_params.append(param)
    ctx.call_args.extend(tma_params)


def emit_register_subblocks(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``helion_register_subblocks``: ``warps`` consecutive work items per CTA."""
    # Register sub-block programs: ``warps`` consecutive work items
    # (batch row, channel tile, independent group) per CTA.
    ctx.body.extend(
        [
            f"    grid_x = cutlass.Int32({ctx.plan_int('total_ctas')})",
            "    grid_y = cutlass.Int32(1)",
            "    grid_z = cutlass.Int32(1)",
        ]
    )


def emit_warp_mma_gemm(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``helion_warp_mma_gemm``: one CTA per (batch, m, n) output tile."""
    # Register-MMA GEMM tiles: one CTA per (batch, m, n) output tile,
    # plain tensor arguments, no host-side descriptors. The body moves A and
    # B as 16-byte cp.async packets from their bases. Codegen takes the
    # family only for a bind that proves both bases on a 16-byte boundary,
    # and a wrapper schema that proves one under-aligned (the compiled
    # function handed another tensor, host code that moves an operand at the
    # launch alone) is refused here rather than faulting on the device.
    # The same holds for the outputs and auxiliary rows that the body moves
    # two elements at a time (``pair_idx``, each with the bytes of its pair
    # in ``pair_bytes``): the bind proved each base on that boundary, and an
    # argument that the body moves element by element is not named.
    if ctx.schema_key is not None:
        for key in ("lhs_idx", "rhs_idx"):
            if schema_pointer_alignment(ctx.schema_key[ctx.plan_int(key)]) % 16:
                raise exc.BackendUnsupported(
                    "cute",
                    "the register-MMA GEMM requires 16-byte-aligned A and B "
                    "bases, which its kernel copies 16 bytes at a time",
                )
        for name, place, pair in zip(
            cast("list[str]", plan.get("pair_names", [])),
            cast("list[int]", plan.get("pair_idx", [])),
            cast("list[int]", plan.get("pair_bytes", [])),
            strict=True,
        ):
            if schema_pointer_alignment(ctx.schema_key[place]) % pair:
                raise exc.BackendUnsupported(
                    "cute",
                    f"the register-MMA GEMM requires the base of {name!r} on a "
                    f"{pair}-byte boundary: its kernel moves that tensor two "
                    "elements at a time",
                )
    ctx.body.extend(
        [
            f"    grid_x = cutlass.Int32({ctx.plan_int('total_tiles')})",
            "    grid_y = cutlass.Int32(1)",
            "    grid_z = cutlass.Int32(1)",
        ]
    )


def tma_namespace(plan: dict[str, object]) -> dict[str, object]:
    from ...._compiler.cute._mma_dag_tcgen05_runtime import make_tensor_map

    return {"_helion_mma_dag_tensor_map": make_tensor_map}


def emit_paged_attention(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """Build raw-byte and packed-scale maps over the actual argument views."""
    params: list[str] = []
    indices: list[int] = []
    for index in range(4):
        param = plan.get(f"tma{index}_param")
        tensor_idx = ctx.plan_int(f"tma{index}_idx")
        if not isinstance(param, str):
            raise exc.BackendUnsupported(
                "cute", "invalid paged attention map parameter"
            )
        if ctx.schema_key is not None and (
            schema_pointer_alignment(ctx.schema_key[tensor_idx]) % 16
        ):
            raise exc.BackendUnsupported(
                "cute", "paged attention tensor maps require 16-byte-aligned bases"
            )
        params.append(param)
        indices.append(tensor_idx)
    for pair in (0, 2):
        raw, scale = (f"arg{indices[pair + offset]}" for offset in (0, 1))
        ctx.body.append(
            f"    {params[pair]}, {params[pair + 1]} = _helion_paged_maps("
            f"{raw}, {scale}, "
            f"tuple({raw}.shape[i] for i in (4, 2, 3, 1, 0)), "
            f"tuple({raw}.stride[i] for i in (4, 2, 3, 1, 0)), "
            f"tuple({scale}.shape[i] for i in (2, 3, 1, 0)), "
            f"tuple({scale}.stride[i] // 4 for i in (2, 3, 1, 0)), 128)"
        )
    ctx.call_args.extend(params)
    if "query_tma_param" in plan:
        param = cast("str", plan["query_tma_param"])
        tensor_idx = ctx.plan_int("tma4_idx")
        shape, strides, box = cast(
            "tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]",
            plan["query_tma_layout"],
        )
        if (
            ctx.schema_key is not None
            and schema_pointer_alignment(ctx.schema_key[tensor_idx]) % 16
        ):
            raise exc.BackendUnsupported(
                "cute", "query TMA requires a 16-byte-aligned base"
            )
        ctx.body.append(
            f"    {param} = _helion_paged_query_map(arg{tensor_idx}, {shape!r}, {strides!r}, {box!r})"
        )
        ctx.call_args.append(param)
    if "capture_pdl_mode_param" in plan:
        # Every enqueue is safe first. Capture-only proof may replace this
        # typed runtime argument on the verified node before graph execution.
        ctx.call_args.append("cutlass.Int32(0)")


def paged_attention_namespace(plan: dict[str, object]) -> dict[str, object]:
    from ...._compiler.cute._paged_attention_runtime import make_paged_query_map
    from ...._compiler.cute._paged_attention_runtime import make_paged_tma_operands

    return {
        "_helion_paged_maps": make_paged_tma_operands,
        "_helion_paged_query_map": make_paged_query_map,
    }


MMA_TMA_DEPENDENCIES = (
    "_compiler/cute/_mma_dag_runtime.py",
    "_compiler/cute/_mma_dag_tcgen05_runtime.py",
    "_compiler/cute/_warp_mma_runtime.py",
    *ROW_MMA_DEPENDENCIES,
)

EMITTERS = (
    HostWrapperEmitter("helion_mma_dag_alias", emit_alias),
    HostWrapperEmitter(
        "helion_paged_attention",
        emit_paged_attention,
        namespace=paged_attention_namespace,
        source_dependencies=(
            "_compiler/cute/_paged_attention_runtime.py",
            "_compiler/cute/_paged_attention_compute.py",
            "_compiler/cute/_paged_attention_pipeline.py",
            "_compiler/cute/_paged_attention_partial_compute.py",
            "_compiler/cute/_paged_attention_partial_pipeline.py",
            "_compiler/cute/_paged_attention_paired_pipeline.py",
            "_compiler/cute/_paged_attention_page_order.py",
            "_compiler/cute/_paged_attention_partition.py",
            "_compiler/cute/_paged_attention_prefetch.py",
            "_compiler/cute/_paged_attention_reference_compute.py",
            "_compiler/cute/_paged_attention_io.py",
            "_compiler/cute/paged_attention_page_order.py",
            "_compiler/cute/paged_attention_partition_bounds.py",
            "_compiler/cute/paged_attention_prefetch.py",
            "_compiler/cute/paged_attention_registers.py",
            "_compiler/cute/paged_attention_release.py",
            "_compiler/cute/paged_attention_shared_memory.py",
            "_compiler/cute/device/warp_reduce.py",
            *MMA_TMA_DEPENDENCIES,
        ),
    ),
    HostWrapperEmitter("helion_tcgen05_split_k", emit_split_k),
    HostWrapperEmitter("helion_tcgen05_merged_sync", emit_merged_sync),
    HostWrapperEmitter("helion_tcgen05_side_k_stats", emit_side_k_stats),
    HostWrapperEmitter("helion_mma_dag_fixup", emit_fixup),
    HostWrapperEmitter(
        "helion_mma_dag_tma",
        emit_tma,
        namespace=tma_namespace,
        source_dependencies=MMA_TMA_DEPENDENCIES,
    ),
    HostWrapperEmitter(
        "helion_register_subblocks",
        emit_register_subblocks,
        source_dependencies=(
            "_compiler/cute/_warp_mma_runtime.py",
            "_compiler/cute/_mma_dag_runtime.py",
            *ROW_MMA_DEPENDENCIES,
        ),
    ),
    HostWrapperEmitter(
        "helion_warp_mma_gemm",
        emit_warp_mma_gemm,
        source_dependencies=(
            "_compiler/cute/_warp_mma_runtime.py",
            *ROW_MMA_DEPENDENCIES,
        ),
    ),
)
