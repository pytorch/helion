"""Device helpers that shorten the tcgen05 kernel prologue.

Two things cost the TMA-load warp of a one-tile-per-CTA tcgen05 kernel a few
hundred nanoseconds between CTA entry and its first TMA issue, which is the
critical path of the CTAs the hardware dispatches last (their prologue runs
after the dependent-launch release):

* ``cutlass.Int32`` ``//`` and ``%`` lower to Python floor semantics
  (``arith.floordivsi`` / ``arith.remsi`` plus sign fix-ups, six to eight
  uniform-datapath instructions each).  Tile indices, tile offsets and virtual
  pids are never negative, so :func:`floordiv_nonneg` / :func:`mod_nonneg`
  emit a shift / mask for power-of-two divisors and the truncating
  ``arith.divsi`` / ``arith.remsi`` otherwise.
* The DSL pipeline constructors initialize every mbarrier from one elected
  thread of warp 0 in a serial loop (18 barriers for a 7-stage AB ring and a
  2-stage accumulator pipeline), and every warp joins the cluster rendezvous
  behind that chain.  :func:`make_tma_umma_pipeline` /
  :func:`make_umma_async_pipeline` build the pipeline objects without the
  init and :func:`init_pipeline_barriers` spreads the inits over the warps
  the caller names (the epilogue warps are idle during the prologue), the
  way cuBLAS's nvjet kernels do.

The module is the one runtime every tcgen05 kernel imports, so it also hands
the generated code the L2 cache policy words of the AB pipeline's TMA copies
(``l2_policy_evict_first`` / ``l2_policy_evict_last``, for
``tcgen05_l2_policy_a`` / ``_b``).
"""

from __future__ import annotations

import dataclasses
from functools import cache
import inspect
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import cutlass
from cutlass._mlir.dialects import arith
from cutlass._mlir.dialects import cute as _cute_ir
from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cutlass_dsl import if_generate
from cutlass.pipeline import CooperativeGroup
from cutlass.pipeline import PipelineOp
from cutlass.pipeline import PipelineTmaUmma
from cutlass.pipeline import PipelineUmmaAsync
from cutlass.pipeline.helpers import MbarrierArray
from cutlass.pipeline.helpers import MbarrierLayout
from cutlass.pipeline.helpers import _get_thread_arrive_count
from cutlass.pipeline.profiling import register_barrier
from packaging.version import Version

from .cutedsl_compat import installed_cute_dsl_version
from .device.ptx import l2_policy_evict_first  # noqa: F401
from .device.ptx import l2_policy_evict_last  # noqa: F401

if TYPE_CHECKING:
    from collections.abc import Sequence

# The DSL releases whose private pipeline surface the constructors below
# mirror: ``PipelineTmaUmma.create`` / ``PipelineUmmaAsync.create`` minus the
# serial warp-0 mbarrier init (``MbarrierArray.__init__``'s fields and
# validation, the ``_compute_*`` mask helpers, ``_get_thread_arrive_count``,
# ``MbarrierLayout.V0``, ``register_barrier``), each with the parameters of its
# ``MbarrierArray.__init__``. 4.9.0 adds ``defer_init``, which skips the same
# inits, and the payload barriers of ``MbarrierLayout.V1``, which these
# pipelines do not use; the rest of the surface is 4.8.1's.
_MBARRIER_ARRAY_INIT_PARAMETERS = {
    Version("4.8.1"): (
        "self",
        "barrier_storage",
        "num_stages",
        "agent",
        "tx_count",
        "mbarrier_layout",
        "name",
        "loc",
        "ip",
    ),
    Version("4.9.0"): (
        "self",
        "barrier_storage",
        "num_stages",
        "agent",
        "tx_count",
        "mbarrier_layout",
        "name",
        "defer_init",
        "loc",
        "ip",
    ),
}
SPLIT_INIT_VALIDATED_DSL_VERSIONS = frozenset(_MBARRIER_ARRAY_INIT_PARAMETERS)
# The two pipeline dataclasses' field order (positional construction below).
_PIPELINE_TMA_UMMA_FIELDS = (
    "sync_object_full",
    "sync_object_empty",
    "num_stages",
    "producer_mask",
    "consumer_mask",
    "is_leader_cta",
    "cta_group",
)
_PIPELINE_UMMA_ASYNC_FIELDS = (
    "sync_object_full",
    "sync_object_empty",
    "num_stages",
    "producer_mask",
    "consumer_mask",
    "cta_group",
)


@cache
def _private_surface_matches(installed: Version | None) -> bool:
    """Whether ``installed`` is a validated DSL release and the loaded DSL
    still exposes exactly the private surface the constructors mirror.  When
    it does not, :func:`split_barrier_init_supported` is False and the codegen
    falls back to the DSL constructors (``create(..., defer_sync=True)``, the
    serial warp-0 inits; ``cute_mma`` ``tcgen05_split_barrier_init``)."""
    if installed is None or installed not in SPLIT_INIT_VALIDATED_DSL_VERSIONS:
        return False
    # The DSL pins a documentation signature ``(self)`` on the decorated
    # ``__init__``; the wrapped function carries the real one.
    init_parameters = tuple(
        inspect.signature(inspect.unwrap(MbarrierArray.__init__)).parameters
    )
    if init_parameters != _MBARRIER_ARRAY_INIT_PARAMETERS[installed]:
        return False
    tma_umma_fields = tuple(f.name for f in dataclasses.fields(PipelineTmaUmma))
    umma_async_fields = tuple(f.name for f in dataclasses.fields(PipelineUmmaAsync))
    if (
        tma_umma_fields != _PIPELINE_TMA_UMMA_FIELDS
        or umma_async_fields != _PIPELINE_UMMA_ASYNC_FIELDS
    ):
        return False
    helpers = (
        PipelineTmaUmma._compute_mcast_arrival_mask,
        PipelineTmaUmma._compute_is_leader_cta,
        PipelineUmmaAsync._compute_tmem_sync_mask,
        PipelineUmmaAsync._compute_peer_cta_rank,
        _get_thread_arrive_count,
        register_barrier,
        MbarrierLayout.V0,
    )
    return all(helper is not None for helper in helpers)


def split_barrier_init_supported() -> bool:
    """Whether the clustered kernels may build their pipelines through the
    no-init constructors below.  Probed on first use and cached per installed
    DSL version (never at import), so a process that patches the version
    probe gets the answer for the version it reports while the patch is in
    effect, and the real one afterwards."""
    return _private_surface_matches(installed_cute_dsl_version())


def _const_like(value: int, like: object, *, loc: object, ip: object) -> object:
    """An ``arith.constant`` of ``like``'s integer type."""
    return arith.constant(
        cast("Any", like).type,
        value,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def floordiv_nonneg(
    x: object, d: object, *, loc: object = None, ip: object = None
) -> object:
    """``x // d`` for ``x >= 0`` and a positive divisor ``d``.

    A power-of-two Python ``d`` is a right shift, another Python ``d`` the
    truncating ``arith.divsi`` (equal to the floor division when ``x >= 0``);
    anything else keeps the DSL's ``//``.

    The result is the number of a tile. The offset of a tile can be Int64, its number is
    Int32, as TMA's coordinates are. With an axis of one tile an Int64 number folds to a
    constant::

        gA_tma = cute.local_tile(tma_tensor_a, (256, 64), (cutlass.Int64(0), None))

    and CuTe DSL 4.9.0 leaves an ``unrealized_conversion_cast`` that NVVM refuses.
    """
    if isinstance(x, int) or not isinstance(d, int):
        return cast("Any", x) // d
    numeric = cast("Any", x)
    if d == 1:
        quotient = numeric
    elif d & (d - 1) == 0:
        quotient = numeric >> (d.bit_length() - 1)
    else:
        value = numeric.ir_value(loc=loc, ip=ip)
        quotient = type(numeric)(
            arith.divsi(value, _const_like(d, value, loc=loc, ip=ip), loc=loc, ip=ip)
        )
    return cutlass.Int32(quotient) if isinstance(quotient, cutlass.Int64) else quotient


@dsl_user_op
def mod_nonneg(
    x: object, d: object, *, loc: object = None, ip: object = None
) -> object:
    """``x % d`` for ``x >= 0`` and a positive divisor ``d`` (see
    :func:`floordiv_nonneg`)."""
    if isinstance(x, int) or not isinstance(d, int):
        return cast("Any", x) % d
    numeric = cast("Any", x)
    if d == 1:
        return type(numeric)(0)
    if d & (d - 1) == 0:
        return numeric & (d - 1)
    value = numeric.ir_value(loc=loc, ip=ip)
    return type(numeric)(
        arith.remsi(value, _const_like(d, value, loc=loc, ip=ip), loc=loc, ip=ip)
    )


@cute.jit
def copy_shifted_operand(
    tensor: cute.Tensor,
    smem: cute.Tensor,
    pipeline: PipelineTmaUmma,
    state: cutlass.pipeline.PipelineState,
    tid: cutlass.Int32,
    start: cutlass.Int64,
    k_offset: cutlass.Int64,
    extent: cutlass.Constexpr[int],
    width: cutlass.Constexpr[int],
    depth: cutlass.Constexpr[int],
    k_stride: cutlass.Constexpr[int],
    residue: cutlass.Constexpr[int],
) -> None:
    """Fill an MN-major stage alongside the other operand's TMA load.

    Each lane owns eight contiguous halves of several K rows. Each group
    straddles two aligned packets. Load both before waiting for the stage
    and take the requested halves in registers. A packet is wholly inside
    or outside the matrix since its extent is a multiple of eight.
    """
    dtype = tensor.element_type
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=128
    )
    lanes = width // 8
    step = 128 // lanes
    count = depth // step
    mn = (tid & (lanes - 1)) * 8
    k = tid >> (lanes.bit_length() - 1)
    base = start - residue + mn
    raw = cute.make_rmem_tensor((8, 2, count), dtype)
    for part in cutlass.range_constexpr(2):
        col = base + 8 * part
        if col >= 0 and col < extent:
            offset = (k_offset + k) * k_stride + col
            ptr = tensor.iterator + cute.assume(offset, divby=8)
            src = cute.make_tensor(
                ptr, cute.make_layout((8, count), stride=(1, k_stride * step))
            )
            cute.copy(atom, src, raw[None, part, None])
        else:
            raw[None, part, None].fill(dtype(0))

    pipeline.sync_object_empty.wait(state.index, state.phase)
    # The MMA stage's first mode is the (MN, K) atom. Each packet lies
    # within the atom and the swizzle leaves its low four byte bits alone.
    atom_mn = cute.size(smem, mode=[0, 0])
    atom_k = cute.size(smem, mode=[0, 1])
    for i in cutlass.range_constexpr(count):
        vals = cute.make_rmem_tensor((8,), dtype)
        for j in cutlass.range_constexpr(8):
            vals[j] = raw[(j + residue) % 8, (j + residue) // 8, i]
        row = k + i * step
        coord = (
            (mod_nonneg(mn, atom_mn), mod_nonneg(row, atom_k)),
            floordiv_nonneg(mn, atom_mn),
            floordiv_nonneg(row, atom_k),
        )
        idx = cute.crd2idx(coord, smem.layout)
        dst = cute.make_tensor(
            smem.iterator + cute.assume(idx, divby=8), cute.make_layout(8)
        )
        cute.copy(atom, vals, dst)
    cute.arch.fence_view_async_shared()
    cute.arch.sync_warp()
    if cute.arch.lane_idx() == 0:
        cute.arch.mbarrier_arrive(pipeline.producer_get_barrier(state))


def _uninitialized_mbarrier_array(
    barrier_storage: cute.Pointer,
    num_stages: int,
    agent: tuple[PipelineOp, CooperativeGroup],
    tx_count: object = 0,
    *,
    name: str = "",
    loc: object = None,
    ip: object = None,
) -> MbarrierArray:
    """An ``MbarrierArray`` whose barriers the caller initializes later
    (``MbarrierArray.__init__`` initializes them from warp 0 at once); the
    DSL constructor's fields and validation otherwise."""
    assert split_barrier_init_supported(), (
        "the installed CuTe DSL is not the release these constructors mirror"
    )
    if num_stages <= 0:
        raise ValueError("Error: Mbarrier stage count must be greater than 0.")
    op_type, group = agent
    arrive_count = _get_thread_arrive_count(group, loc=loc, ip=ip)
    if isinstance(arrive_count, int) and arrive_count <= 0:
        raise ValueError("Error: Mbarrier arrive count must be greater than 0.")
    if op_type is PipelineOp.TmaLoad and isinstance(tx_count, int) and tx_count < 0:
        raise ValueError(
            "Error: Mbarrier tx count must not be less than 0 for TMA ops."
        )
    array = cast("Any", object.__new__(MbarrierArray))
    array.barrier_storage = barrier_storage
    array.tx_count = tx_count
    array.num_stages = num_stages
    array.op_type, array.cg = op_type, group
    array.arrive_count = arrive_count
    array.mbarrier_layout = MbarrierLayout.V0
    array.name = name
    array.mbarrier_base = barrier_storage
    return array


@dsl_user_op
def make_tma_umma_pipeline(
    *,
    num_stages: int,
    producer_group: CooperativeGroup,
    consumer_group: CooperativeGroup,
    tx_count: object,
    barrier_storage: cute.Pointer,
    cta_layout_vmnk: cute.Layout,
    mcast_mode_mn: tuple[int, int] = (1, 1),
    name: str = "",
    loc: object = None,
    ip: object = None,
) -> PipelineTmaUmma:
    """``PipelineTmaUmma.create(..., defer_sync=True)`` without the mbarrier
    inits: pair with :func:`init_pipeline_barriers` and the caller's
    ``pipeline_init_arrive`` / ``pipeline_init_wait``.  The DSL constructor's
    validation and ``register_barrier`` (profiling) semantics otherwise;
    ``mcast_mode_mn`` is its arrival-mask selector ((A multicast peers, B
    multicast peers): ``(0, 1)`` leaves out the cluster's other N lane)."""
    storage = barrier_storage.align(min_align=8)
    sync_object_full = _uninitialized_mbarrier_array(
        storage,
        num_stages,
        (PipelineOp.TmaLoad, producer_group),
        tx_count,
        name=f"{name}.full" if name else name,
        loc=loc,
        ip=ip,
    )
    sync_object_empty = _uninitialized_mbarrier_array(
        storage + num_stages,
        num_stages,
        (PipelineOp.TCGen05Mma, consumer_group),
        name=f"{name}.empty" if name else name,
        loc=loc,
        ip=ip,
    )
    if name:
        register_barrier(name, num_stages, "PipelineTmaUmma")
    if cute.size(cta_layout_vmnk, loc=loc, ip=ip) == 1:
        producer_mask = None
        is_leader_cta = True
    else:
        producer_mask = PipelineTmaUmma._compute_mcast_arrival_mask(
            cta_layout_vmnk, mcast_mode_mn, loc=loc, ip=ip
        )
        is_leader_cta = PipelineTmaUmma._compute_is_leader_cta(
            cta_layout_vmnk, loc=loc, ip=ip
        )
    cta_group = (
        cute.nvgpu.tcgen05.CtaGroup.ONE
        if cute.size(cta_layout_vmnk, mode=[0], loc=loc, ip=ip) == 1
        else cute.nvgpu.tcgen05.CtaGroup.TWO
    )
    return PipelineTmaUmma(
        sync_object_full,
        sync_object_empty,
        num_stages,
        producer_mask,
        producer_mask,
        is_leader_cta,
        cta_group,
    )


@dsl_user_op
def make_umma_async_pipeline(
    *,
    num_stages: int,
    producer_group: CooperativeGroup,
    consumer_group: CooperativeGroup,
    barrier_storage: cute.Pointer,
    cta_layout_vmnk: cute.Layout,
    name: str = "",
    loc: object = None,
    ip: object = None,
) -> PipelineUmmaAsync:
    """``PipelineUmmaAsync.create(..., defer_sync=True)`` without the mbarrier
    inits (see :func:`make_tma_umma_pipeline`)."""
    storage = barrier_storage.align(min_align=8)
    sync_object_full = _uninitialized_mbarrier_array(
        storage,
        num_stages,
        (PipelineOp.TCGen05Mma, producer_group),
        name=f"{name}.full" if name else name,
        loc=loc,
        ip=ip,
    )
    sync_object_empty = _uninitialized_mbarrier_array(
        storage + num_stages,
        num_stages,
        (PipelineOp.AsyncThread, consumer_group),
        name=f"{name}.empty" if name else name,
        loc=loc,
        ip=ip,
    )
    if name:
        register_barrier(name, num_stages, "PipelineUmmaAsync")
    if cute.size(cta_layout_vmnk, loc=loc, ip=ip) == 1:
        producer_mask = None
    else:
        producer_mask = PipelineUmmaAsync._compute_tmem_sync_mask(
            cta_layout_vmnk, loc=loc, ip=ip
        )
    if cute.size(cta_layout_vmnk, mode=[0], loc=loc, ip=ip) == 1:
        consumer_mask = None
        cta_group = cute.nvgpu.tcgen05.CtaGroup.ONE
    else:
        consumer_mask = PipelineUmmaAsync._compute_peer_cta_rank(loc=loc, ip=ip)
        cta_group = cute.nvgpu.tcgen05.CtaGroup.TWO
    return PipelineUmmaAsync(
        sync_object_full,
        sync_object_empty,
        num_stages,
        producer_mask,
        consumer_mask,
        cta_group,
    )


@dsl_user_op
def init_pipeline_barriers(
    warp_idx: object,
    warps: Sequence[int],
    *pipelines: object,
    loc: object = None,
    ip: object = None,
) -> None:
    """Initialize the mbarriers of ``pipelines`` (built by the constructors
    above), spreading their full / empty arrays round-robin over ``warps``;
    one elected thread per warp issues its arrays' ``mbarrier.init``.  The
    caller fences and synchronizes afterwards (``pipeline_init_arrive`` /
    ``pipeline_init_wait``), exactly as after the DSL's own constructors."""
    arrays: list[Any] = []
    for pipeline in pipelines:
        arrays.extend(
            (
                cast("Any", pipeline).sync_object_full,
                cast("Any", pipeline).sync_object_empty,
            )
        )
    arrays.sort(key=lambda array: -array.num_stages)
    per_warp: dict[int, list[MbarrierArray]] = {warp: [] for warp in warps}
    loads = dict.fromkeys(warps, 0)
    for array in arrays:
        warp = min(warps, key=lambda w: loads[w])
        per_warp[warp].append(array)
        loads[warp] += array.num_stages
    for warp, owned in per_warp.items():
        if not owned:
            continue

        def then_body(owned: list[MbarrierArray] = owned) -> None:
            with cute.arch.elect_one(loc=loc, ip=ip):
                for array in owned:
                    for index in range(array.num_stages):
                        cute.arch.mbarrier_init(
                            array.get_barrier(index, loc=loc, ip=ip),
                            array.arrive_count,
                            loc=loc,
                            ip=ip,
                        )

        if_generate(warp_idx == cutlass.Int32(warp), then_body, loc=loc, ip=ip)


@dsl_user_op
def end_pass(
    *barriers: object, tma: bool, loc: object = None, ip: object = None
) -> None:
    """End a pass of a loop whose body sets up ``barriers``: pipelines, or the
    pointer of one mbarrier.

    The next pass initializes the same mbarriers again. PTX leaves
    ``mbarrier.init`` of a valid mbarrier undefined, and a GB300 hung. So lane ``i``
    of warp 0 invalidates barrier ``i`` of each array, by a predicate:

        @%p284 mbarrier.inval.shared.b64 [%r692];

    No thread may use a barrier meanwhile. All threads meet before it, as the warps
    of the TMA loads and of the MMA may still wait on the barriers in
    ``producer_tail``. They meet again after it, as other threads may initialize the
    barriers in the next pass.

    With a branch around it instead (``elect_one``), ptxas 13.4 takes the addresses
    of the kernel's TMA loads for different in each thread, too. It then issues such
    a load in a loop over the threads:

        UTMALDG.2D [UR8], [UR34], desc[URZ]        # with the predicate

        0xef0: @P3 ELECT P4, URZ, PT               # with the branch
        @UP1 UTMALDG.2D [UR4], [UR22], desc[URZ]
        @P3 BRA.U.ANY 0xef0

    Two matmuls in a loop took 143 instead of 96 us.

    With ``tma``, the pass loads or stores through TMA. The next one may read what
    this one stored, so the stores have to be in memory, and visible to TMA."""
    if tma:
        cute.arch.cp_async_bulk_wait_group(0, read=False, loc=loc, ip=ip)
        cute.arch.fence_proxy("async.global", loc=loc, ip=ip)
    cute.arch.sync_threads(loc=loc, ip=ip)

    def then_body() -> None:
        lane = cute.arch.lane_idx(loc=loc, ip=ip)
        for owner in barriers:
            if isinstance(owner, cute.Pointer):
                arrays = [(owner, 1)]
            else:
                pipeline = cast("Any", owner)
                arrays = [
                    (array.mbarrier_base, array.num_stages)
                    for array in (pipeline.sync_object_full, pipeline.sync_object_empty)
                ]
            for base, count in arrays:
                assert count <= 32
                cute.arch.inline_ptx(
                    "mbarrier.inval.shared.b64 [{$r0}];",
                    read_only_args=[
                        cutlass.Int32(cast("Any", base).toint(loc=loc, ip=ip))
                        + lane * cutlass.Int32(8)
                    ],
                    predicate=lane < cutlass.Int32(count),
                    loc=loc,
                    ip=ip,
                )

    warp_idx = cute.arch.make_warp_uniform(
        cute.arch.warp_idx(loc=loc, ip=ip), loc=loc, ip=ip
    )
    if_generate(warp_idx == 0, then_body, loc=loc, ip=ip)
    cute.arch.sync_threads(loc=loc, ip=ip)
    if tma:
        cute.arch.fence_proxy("async.global", loc=loc, ip=ip)


@dsl_user_op
def init_pipeline_barriers_pair(
    warp_idx: object,
    first_warp: int,
    pipeline: object,
    *,
    loc: object = None,
    ip: object = None,
) -> None:
    """Initialize one pipeline's full barriers from warp ``first_warp`` and its
    empty barriers from warp ``first_warp + 1`` inside ONE guarded block: the
    two arrays are contiguous (``storage`` and ``storage + num_stages``) and
    the warp selects its base and arrive count arithmetically, so the other
    warps skip a single branch (each skipped block costs the TMA warp a far
    branch) while the init chain of any one warp halves."""
    full = cast("Any", pipeline).sync_object_full
    empty = cast("Any", pipeline).sync_object_empty
    num_stages = full.num_stages
    assert empty.num_stages == num_stages
    which = warp_idx - cutlass.Int32(first_warp)

    def then_body() -> None:
        base = full.mbarrier_base + which * num_stages
        count = cutlass.Int32(full.arrive_count) + which * (
            cutlass.Int32(empty.arrive_count) - cutlass.Int32(full.arrive_count)
        )
        with cute.arch.elect_one(loc=loc, ip=ip):
            for index in range(num_stages):
                cute.arch.mbarrier_init(base + index, count, loc=loc, ip=ip)

    if_generate(
        (warp_idx >= cutlass.Int32(first_warp))
        & (warp_idx <= cutlass.Int32(first_warp + 1)),
        then_body,
        loc=loc,
        ip=ip,
    )


def _descriptor_type() -> object:
    return cast("Any", _cute_ir).PtrType.get(
        cast("Any", _cute_nvgpu_ir).TmaDescriptorTiledType.get(),
        cute.AddressSpace.generic,
        64,
    )


@dsl_user_op
def descriptor_address(
    atom: cute.CopyAtom, like: cute.CopyAtom, *, loc: object = None, ip: object = None
) -> cutlass.Int64:
    """The address of the descriptor of a TMA atom, for copies that name ``like``: the
    two differ in the descriptor alone (``shared_tile_body``)."""
    value, other = (cast("Any", item)._trait.value for item in (atom, like))
    if str(value.type) != str(other.type):
        raise TypeError(f"TMA atoms of unlike types: {value.type} and {other.type}")
    dialect = cast("Any", _cute_nvgpu_ir)
    copy = dialect.atom_make_exec_tma(value, loc=loc, ip=ip)
    pointer = dialect.get_tma_desc_addr(_descriptor_type(), copy, loc=loc, ip=ip)
    return pointer.toint(loc=loc, ip=ip)


def _axes(shape: object, stride: object) -> list[tuple[object, object]]:
    if isinstance(shape, tuple):
        axes = zip(shape, cast("tuple[object, ...]", stride), strict=True)
        return [leaf for axis in axes for leaf in _axes(*axis)]
    return [(shape, stride)]


def same_coordinates(tensor: cute.Tensor, *others: cute.Tensor) -> None:
    """Refuse to compile if a tile has other coordinates in one of ``others`` than in
    ``tensor``. They may differ in the number of tiles, and an axis of one tile needs no
    stride."""
    axes, *rest = (
        _axes(item.layout.shape, item.layout.stride)
        for item in cast("tuple[Any, ...]", (tensor, *others))
    )
    for other, there in zip(others, rest, strict=True):
        if len(axes) != len(there) or any(
            not (type(size) is int and size == 1) and str(step) != str(wanted)
            for (size, step), (_, wanted) in zip(there, axes, strict=True)
        ):
            raise TypeError(f"TMA coordinates: {other.layout} beside {tensor.layout}")


@dsl_user_op
def descriptor_at(
    address: cutlass.Int64, *, loc: object = None, ip: object = None
) -> cute.Pointer:
    """The descriptor at an address of ``descriptor_address``."""
    value = cast("Any", address).ir_value(loc=loc, ip=ip)
    dialect = cast("Any", _cute_ir)
    aligned = dialect.ConstrainedIntType.get(64, value.type.width)
    value = dialect.assume(aligned, value, loc=loc, ip=ip)
    return dialect.inttoptr(_descriptor_type(), value, loc=loc, ip=ip)
