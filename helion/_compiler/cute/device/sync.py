"""Device helpers for mbarrier waits, ring advance and cluster (DSM) exchange.

Device helper (see the package doc).  The mbarrier idioms every vendored
schedule spelled for itself -- a ``try_wait`` parity spin, the same spin
returning the flipped phase, an elected single-thread arrival, the
division-free ring advance and the cluster-acquire and suspend-hinted
``try_wait`` spins -- are declared once here; the distributed
shared-memory primitives of the cluster reductions (``mapa`` + ``st.async``
/ ``ld.shared::cluster`` with ``mbarrier::complete_tx``) and the cluster-scope
handoff of generic shared-memory stores to a peer CTA's reader follow.  The
helpers keep the import paths generated code names (the ``cluster_helpers``
re-exports, ``_helion_mma_dag_tc.st_async_remote_f32``, ...), so rendered
kernels are unchanged and their disk-cache fingerprints follow this file
through the helpers' ``__module__``.

The asm strings, constraints and ``~{memory}`` clobbers of the vendored
idioms are each site's original text: the cluster_helpers variants take ``cute.Pointer`` operands
and map them with a separate ``mapa``; the mma_dag variants take integer
shared addresses and fuse the ``mapa`` into the asm block.
"""

# The CuTe DSL leaves its traced value types implicit, as in the other
# device modules.
# ruff: noqa: ANN001, ANN202

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import cutlass
from cutlass import Float32
from cutlass import Int32
from cutlass import Int64
from cutlass._mlir.dialects import llvm
import cutlass.cute as cute
from cutlass.cutlass_dsl import T
from cutlass.cutlass_dsl import dsl_user_op
import cutlass.experimental.primitives as prims

if TYPE_CHECKING:
    from .._mlir_compat import ir

# The inline-asm flags of the integer-address variants.  ``device.ptx`` imports
# them from here rather than the other way round: this module is in the common
# fingerprint set, ``ptx.py`` is keyed per family (the ptx family-isolation
# cases). Any compiler-side device helper imported by a fingerprinted helper
# must itself be declared in that family or in the common fingerprint set.
ASM_KW = {
    "is_align_stack": False,
    "asm_dialect": llvm.AsmDialect.AD_ATT,
}


# --------------------------------------------------------------- mbarriers


@cute.jit
def mbar_wait(mbar, parity) -> None:
    """Spin until the mbarrier phase with ``parity`` has completed."""
    while not prims.mbarrier_wait_parity(mbar, parity, prims.MBarrierWait.TRY):
        pass


@cute.jit
def mbar_wait_flip(mbar, phase):
    """Spin until the mbarrier phase ``phase`` has completed; the next phase."""
    while not prims.mbarrier_wait_parity(mbar, phase, prims.MBarrierWait.TRY):
        pass
    return phase ^ cutlass.Int32(1)


@cute.jit
def mbar_arrive_elected(mbar) -> None:
    """One arrival on ``mbar`` from the warp's elected lane."""
    if prims.elect_sync():
        prims.mbarrier_arrive(mbar)


@cute.jit
def ring_advance(stage, phase, STAGES: cutlass.Constexpr):
    """Next ring slot and its parity without a division."""
    wrapped = stage == STAGES - 1
    next_stage = cutlass.Int32(0) if wrapped else stage + 1
    next_phase = phase ^ 1 if wrapped else phase
    return next_stage, next_phase


# ------------------------------------------ distributed shared memory (DSM)


@dsl_user_op
def _set_block_rank(
    smem_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Int32:
    """Map an SMEM pointer to the address at another CTA rank in the cluster."""

    smem_ptr_i32 = cast("Any", smem_ptr).toint(loc=loc, ip=ip).ir_value()
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [smem_ptr_i32, peer_cta_rank_in_cluster.ir_value()],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


@dsl_user_op
def load_shared_remote_f32(
    smem_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32:
    """Read a published FP32 word; the caller owns both cluster rendezvous."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                cast("Any", smem_ptr).toint(loc=loc, ip=ip).ir_value(),
                peer_cta_rank_in_cluster.ir_value(),
            ],
            "{ .reg .u32 peer_addr; mapa.shared::cluster.u32 peer_addr, $1, $2; "
            "ld.shared::cluster.f32 $0, [peer_addr]; }",
            "=f,r,r",
            has_side_effects=True,
            is_align_stack=False,
        )
    )


@dsl_user_op
def store_shared_remote_x4(
    val0: Float32 | Int32,
    val1: Float32 | Int32,
    val2: Float32 | Int32,
    val3: Float32 | Int32,
    *,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Store four scalars into another CTA's SMEM and complete the async tx."""

    remote_smem_ptr_i32 = _set_block_rank(
        smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    remote_mbar_ptr_i32 = _set_block_rank(
        mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    assert isinstance(val0, (Float32, Int32)), "val must be Float32 or Int32"
    dtype = Float32 if isinstance(val0, Float32) else Int32
    suffix = {Float32: "f32", Int32: "s32"}[dtype]
    constraint = {Float32: "f", Int32: "r"}[dtype]
    llvm.inline_asm(
        None,
        [
            remote_smem_ptr_i32,
            remote_mbar_ptr_i32,
            dtype(val0).ir_value(loc=loc, ip=ip),
            dtype(val1).ir_value(loc=loc, ip=ip),
            dtype(val2).ir_value(loc=loc, ip=ip),
            dtype(val3).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        f".reg .v4 .{suffix} abcd;\n\t"
        f"mov.{suffix} abcd.x, $2;\n\t"
        f"mov.{suffix} abcd.y, $3;\n\t"
        f"mov.{suffix} abcd.z, $4;\n\t"
        f"mov.{suffix} abcd.w, $5;\n\t"
        f"st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.{suffix} [$0], abcd, [$1];\n\t"
        "}\n",
        f"r,r,{constraint},{constraint},{constraint},{constraint}",
        has_side_effects=True,
        is_align_stack=False,
    )


@dsl_user_op
def store_shared_remote_f32(
    val: Float32,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Store one f32 into another CTA's SMEM and complete the mbarrier tx."""

    remote_smem_ptr_i32 = _set_block_rank(
        smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    remote_mbar_ptr_i32 = _set_block_rank(
        mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    llvm.inline_asm(
        None,
        [
            remote_smem_ptr_i32,
            Float32(val).ir_value(loc=loc, ip=ip),
            remote_mbar_ptr_i32,
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [$0], $1, [$2];",
        "r,f,r",
        has_side_effects=True,
        is_align_stack=False,
    )


@dsl_user_op
def store_shared_remote_i64(
    val: Int64,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Store one i64 into another CTA's SMEM and complete the mbarrier tx
    (eight bytes).  ``smem_ptr`` must be 8-byte aligned (allocate the
    receive buffer as ``Int64`` slots)."""

    remote_smem_ptr_i32 = _set_block_rank(
        smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    remote_mbar_ptr_i32 = _set_block_rank(
        mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    llvm.inline_asm(
        None,
        [
            remote_smem_ptr_i32,
            Int64(val).ir_value(loc=loc, ip=ip),
            remote_mbar_ptr_i32,
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.s64 [$0], $1, [$2];",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
    )


@dsl_user_op
def store_shared_remote_f32x2(
    val0: Float32,
    val1: Float32,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Store an (f32, f32) pair into another CTA's SMEM and complete the
    mbarrier tx.  ``smem_ptr`` must be 8-byte aligned (allocate the receive
    buffer as ``Int64`` slots)."""

    remote_smem_ptr_i32 = _set_block_rank(
        smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    remote_mbar_ptr_i32 = _set_block_rank(
        mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    llvm.inline_asm(
        None,
        [
            remote_smem_ptr_i32,
            Float32(val0).ir_value(loc=loc, ip=ip),
            Float32(val1).ir_value(loc=loc, ip=ip),
            remote_mbar_ptr_i32,
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [$0], {$1, $2}, [$3];",
        "r,f,f,r",
        has_side_effects=True,
        is_align_stack=False,
    )


@dsl_user_op
def st_async_remote_f32(
    smem_address,
    mbar_address,
    peer_rank,
    value,
    *,
    loc=None,
    ip=None,
) -> None:
    """``st.async`` of one fp32 into the shared memory of cluster peer
    ``peer_rank`` at this CTA's shared address ``smem_address``, completing
    four transaction bytes on the peer's mbarrier at ``mbar_address``."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_address).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar_address).ir_value(loc=loc, ip=ip),
            cutlass.Int32(peer_rank).ir_value(loc=loc, ip=ip),
            cutlass.Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b32 remote, rbar;\n\tmapa.shared::cluster.u32 remote, $0, $2;"
        "\n\tmapa.shared::cluster.u32 rbar, $1, $2;"
        "\n\tst.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [remote], $3, [rbar];\n\t}",
        "r,r,r,f,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
        **ASM_KW,
    )


@dsl_user_op
def _try_wait_cluster(addr, parity, *, loc=None, ip=None) -> object:
    """``mbarrier.try_wait.parity.acquire.cluster``: the peers' shared
    memory writes released by their arrivals are visible afterwards."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32(0).ir_value(loc=loc, ip=ip).type,
            [
                cutlass.Int32(addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(parity).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [$1], $2;"
            "\n\tselp.b32 $0, 1, 0, P1;\n\t}",
            "=r,r,r,~{memory}",
            has_side_effects=True,
            loc=loc,
            ip=ip,
            **ASM_KW,
        )
    )


@cute.jit
def mbar_wait_cluster(mbar, parity) -> None:
    """Spin until the cluster-scope mbarrier phase ``parity`` completed."""
    addr = cutlass.Int32(mbar.toint())
    while _try_wait_cluster(addr, parity) == 0:
        pass


# ------------------------------- cluster-scope handoff of shared memory
#
# A peer CTA's reader -- the leader's 2-CTA ``tcgen05.mma`` / ``tcgen05.cp``
# reading both CTAs' shared memory, or a peer thread -- consumes shared memory
# that this CTA's threads wrote with generic stores.  The PTX memory model
# orders those stores before the reads only through a release and an acquire
# that are morally strong, "each operation is strong and specifies a scope
# that includes the thread executing the other operation" (PTX ISA, Memory
# Consistency Model, "Morally strong operations").  The DSL's defaults,
# ``mbarrier.arrive.release.cta`` (``cute.arch.mbarrier_arrive(mbar, rank)``,
# the ``PipelineAsync*`` producers) and ``mbarrier.try_wait.acquire.cta``
# (the pipelines' waits), are CTA-scoped, so a peer's arrival does not
# synchronize with the leader's wait.  The cluster-scope forms below release
# exactly this CTA's shared memory and acquire exactly ``shared::cluster``
# accesses, and lower to the instructions of the CTA-scoped forms (ptxas 13.0,
# sm_100a and sm_103a):
#
#     fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster
#         MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S  (as fence.proxy.async.shared::cta)
#     mbarrier.arrive.relaxed.cluster.shared::cluster
#         SYNCS.ARRIVE.TRANS64.RED.A1T0  (or .ART0 with a count; as .release.cta)
#     mbarrier.try_wait.parity.relaxed.cluster.shared::cta (+ suspend hint)
#         SYNCS.PHASECHK.TRANS64.TRYWAIT  (as the .acquire.cta wait)
#     fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster
#         nothing
#
# whereas ``mbarrier.arrive.release.cluster`` and
# ``fence.proxy.async.shared::cluster`` each add a ``MEMBAR.ALL.GPU`` and
# ``mbarrier.try_wait.parity.acquire.cluster`` a ``CCTL.IVALL``.  A release
# fence covers the stores that precede it in causality order, so a thread
# releasing other threads' stores issues it after their barrier.  The DSL has
# equivalents (``cute.arch.mbarrier_arrive(..., relaxed=True,
# scope=CLUSTER)``, the experimental ``prims.fence_proxy_async_*_sync_restrict``
# and ``prims.mbarrier_wait_parity(..., scope=, order=)``); the helpers spell
# the PTX out so its text is pinned (``test_cute_device_helper_names``) and the
# arrival fuses its ``mapa`` as the integer-address variants above do.  They
# cover shared memory written with generic stores; a tensor-memory handoff
# (``tcgen05.st`` in one CTA, the pair's MMA reading it) takes the tcgen05
# fences around relaxed cluster-scope arrivals and waits instead (PTX ISA,
# tcgen05 "Canonical synchronization patterns").


@dsl_user_op
def fence_release_shared_cluster(*, loc=None, ip=None) -> None:
    """Release this thread's earlier accesses to its CTA's shared memory at
    cluster scope, for the generic and the async proxy; a later
    ``mbar_arrive_relaxed_cluster`` publishes them."""
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
        **ASM_KW,
    )


@dsl_user_op
def mbar_arrive_relaxed_cluster(mbar, cta_rank, count=1, *, loc=None, ip=None) -> None:
    """Relaxed cluster-scope arrival of ``count`` on the mbarrier at ``mbar``'s
    offset in CTA ``cta_rank`` of the cluster."""
    operands = [
        cast("Any", mbar).toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
        cutlass.Int32(cta_rank).ir_value(loc=loc, ip=ip),
    ]
    if type(count) is int and count == 1:
        asm = (
            "{\n\t.reg .b32 ra;\n\tmapa.shared::cluster.u32 ra, $0, $1;"
            "\n\tmbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [ra];\n\t}"
        )
        constraints = "r,r,~{memory}"
    else:
        operands.append(cutlass.Int32(count).ir_value(loc=loc, ip=ip))
        asm = (
            "{\n\t.reg .b32 ra;\n\tmapa.shared::cluster.u32 ra, $0, $1;"
            "\n\tmbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [ra], $2;\n\t}"
        )
        constraints = "r,r,r,~{memory}"
    llvm.inline_asm(
        None,
        operands,
        asm,
        constraints,
        has_side_effects=True,
        loc=loc,
        ip=ip,
        **ASM_KW,
    )


@dsl_user_op
def mbar_wait_shared_cluster(mbar, parity, *, loc=None, ip=None) -> None:
    """Wait for the mbarrier phase with ``parity`` (suspend-hinted cluster-scope
    ``try_wait``, as ``cute.arch.mbarrier_wait``), then acquire, for the generic
    and the async proxy, the shared-memory accesses its arrivals released."""
    llvm.inline_asm(
        None,
        [
            cast("Any", mbar).toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(parity).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 P1, [$0], $1, 10000000;"
        "\n\t@!P1 bra LAB_WAIT;\n\t"
        "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;\n\t}",
        "r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
        **ASM_KW,
    )


@dsl_user_op
def _try_wait_suspend(addr, parity, *, loc=None, ip=None) -> object:
    """``mbarrier.try_wait.parity`` with a suspend-time hint: the thread
    sleeps in the barrier unit instead of polling shared memory."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32(0).ir_value(loc=loc, ip=ip).type,
            [
                cutlass.Int32(addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(parity).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [$1], $2, 10000000;"
            "\n\tselp.b32 $0, 1, 0, P1;\n\t}",
            "=r,r,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
            **ASM_KW,
        )
    )


@cute.jit
def mbar_wait_sleep(mbar, parity) -> None:
    """``mbar_wait`` for warps with slack (the pass warps between tiles):
    suspended waits, so their polling does not load the shared-memory
    pipe the chain's warps use."""
    addr = cutlass.Int32(mbar.toint())
    while _try_wait_suspend(addr, parity) == 0:
        pass
