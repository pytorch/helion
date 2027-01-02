"""Unified side-parameterized (A or B) pointwise & dequant operand prologues
for Blackwell ``tcgen05`` persistent matmuls.

Matches and lowers fused pointwise / dequantization subgraphs feeding either
operand A or operand B through one FX-level engine:

- **One representation** (:class:`OperandPrologueMatch`) parameterized by
  ``side: Literal["A", "B"]`` covering inplace SW128, compact-TMA (K-major,
  MN-major, bool->Uint8, and K-contiguous packed 4-bit), and coalesced LDG modes.
- **Shared FX-to-TensorSSA lowering**: both the K-loop pointwise body and any
  hoisted MN-only subexpressions (e.g. ``1.0 / ssum`` in ``softmax_pv`` or
  per-channel ``s[tile_n].to(f32)``) lower directly through
  :func:`.pointwise_epilogue.lower_fx_dag_to_tensorssa` /
  :func:`.pointwise_epilogue.emit_fx_dag`.
- **Direct FX fixed-K & packed 4-bit matching**: fixed-group-K loops
  (``hl.tile(k, block_size=g)``) and 2x-packed 4-bit nibble loops
  (``hl.tile(k // 2, block_size=g // 2)`` with ``x[tile_m, kb:kb + bk]`` and
  ``torch.stack([lo, hi], dim=1).reshape(...)``) are matched directly on the
  traced FX graph and subtiled inside ``plan_tcgen05_pipeline``.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
from itertools import starmap
import math
import operator
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast

import sympy
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import Node

from ....language import _gelu_tanh_approx as _gelu_ops
from ....language import _tracing_ops
from ....language import memory_ops
from ....language import tile_ops
from ...compile_environment import CompileEnvironment
from ...compile_environment import FixedBlockSizeSource
from ...host_function import HostFunction
from ...indexing_strategy import exact_tile_block_ids
from ...inductor_lowering import PointwiseLowering
from ..memory_ops import tensor_has_specialized_base_alignment
from ..register_loads import host_load_is_readonly
from ..tcgen05_constants import TCGEN05_PROLOGUE_SWAP_AB_MAX_M
from ..tcgen05_constants import TCGEN05_PROLOGUE_XFORM_BARRIER_ID
from .pointwise_epilogue import LoweredFxDag
from .pointwise_epilogue import PointwiseInputSpec
from .pointwise_epilogue import _is_transparent_broadcast_subscript
from .pointwise_epilogue import emit_fx_dag
from .pointwise_epilogue import is_tensorssa_dtype
from .pointwise_epilogue import lower_fx_dag_to_tensorssa

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...device_function import DeviceFunction
    from ...device_ir import DeviceIR
    from ...device_ir import ForLoopGraphInfo
    from ...device_ir import GraphInfo

PrologueSide = Literal["A", "B"]
PrologueRawMode = Literal["inplace", "compact_tma", "ldg", "row_gather", "tma_shifted"]
PrologueSideMode = Literal["sw128", "compact_tma", "ldg"]
NibbleFastKind = Literal["none", "sym8_bf16", "u4_bias128_bf16"]

_MMA_PROLOGUE_OUT_DTYPES = frozenset({torch.bfloat16, torch.float16})
_PRIMARY_2D_DTYPES = frozenset(
    {
        torch.bfloat16,
        torch.float16,
        torch.int8,
        torch.float8_e4m3fn,
        torch.float32,
    }
)
_SIDE_2D_DTYPES = frozenset(
    {
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.int8,
        torch.uint8,
        torch.bool,
    }
)
_VEC_DTYPES = frozenset(
    {
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.bool,
        torch.int8,
        torch.uint8,
        torch.int32,
    }
)
_GROUP_K_SIZES = frozenset({64, 128, 256})
_MAX_SIDE_2D = 2

_DTYPE_STR: dict[torch.dtype, str] = {
    torch.bfloat16: "cutlass.BFloat16",
    torch.float16: "cutlass.Float16",
    torch.float32: "cutlass.Float32",
    torch.float8_e4m3fn: "cutlass.Float8E4M3FN",
    torch.float8_e5m2: "cutlass.Float8E5M2",
    torch.int8: "cutlass.Int8",
    torch.uint8: "cutlass.Uint8",
    torch.int16: "cutlass.Int16",
    torch.int32: "cutlass.Int32",
    torch.bool: "cutlass.Boolean",
}

_TRANSPARENT_WRAPPERS = (
    _tracing_ops._mask_to,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.expand.default,
    torch.ops.aten.broadcast_to.default,
    torch.ops.aten.alias.default,
)


def dtype_str(dtype: torch.dtype) -> str:
    return _DTYPE_STR[dtype]


def tma_raw_dtype_str(dtype: torch.dtype) -> str:
    """CuTeDSL storage dtype for raw TMA/LDG buffers (``bool`` transfers as
    ``Uint8`` because TMA does not accept 1-bit boolean element types)."""
    if dtype is torch.bool:
        return "cutlass.Uint8"
    return _DTYPE_STR[dtype]


def prologue_effective_bk(prologue: OperandPrologueMatch | None, raw_bk: int) -> int:
    """Resolve the hardware MMA K-tile width for a prologue candidate.

    Fixed-K group loops (``for tk in hl.tile(k, block_size=g)`` with
    ``g in {64, 128, 256}``, or packed 4-bit ``g // 2``) subtile directly
    to ``prologue.effective_fixed_bk`` (``64`` by default, or ``128`` for
    swapped decode packed int4 with ``g >= 128`` on TMEM-A) at the
    FX/pipeline layer with zero AST rewriting.
    Paired-K contractions (``half_k in {32, 64}``) merge both K halves into a
    single ``2 * half_k`` tile when ``raw_bk`` covers the full half.
    """
    if prologue is not None and prologue.paired_k is not None:
        half_k = prologue.paired_k.half_k
        return 2 * half_k if raw_bk == half_k else raw_bk
    if prologue is not None and prologue.fixed_k_block_size is not None:
        return prologue.effective_fixed_bk
    return raw_bk


def xform_groups(xform_warps: int) -> int:
    """Number of independent 4-warp transform groups (1 for 4 warps, 2 for 8)."""
    return max(1, xform_warps // 4)


def wait_for_other_group(
    indent: str, pipeline: str, state: str, stages: int, groups: int
) -> list[str]:
    """Keep a transform group off a stage that the other group has yet to read.

    Two groups take the K tiles in turn. With 3 stages, group 1 reads K tile 3
    from the stage from which group 0 reads K tile 0:

        if step % 2 == group:
            pipe.sync_object_empty.wait(state.index, state.phase ^ 1)
            pipe.consumer_wait(state)

    TMA may deliver tile 1 before tile 0. Then group 1 is here for tile 3 while
    the barrier of the stage still waits for tile 0. A barrier counts phases
    modulo 2, so consumer_wait takes "before tile 0" for "tile 3 has arrived".
    Without the first wait, which ends when tile 0 was read, group 1 converts the
    old bytes and frees the stage too early, and the launch fails on GB300. An
    even number of stages gives each stage to one group.
    """
    if stages % groups == 0:
        return []
    released = f"{state}.index, {state}.phase ^ cutlass.Int32(1)"
    return [f"{indent}{pipeline}.sync_object_empty.wait({released})"]


def prologue_register_budget(
    xform_warps: int, *, is_side_k: bool = False
) -> tuple[int, int, int]:
    """Per-thread ``setmaxregister`` budgets ``(epi_regs, ctrl_regs, xform_regs)``.

    All budgets are multiples of 8 (PTX ``setmaxnreg`` granularity) and satisfy
    ``4 * epi + 4 * ctrl + xform_warps * xform <= 2048`` (65,536 regs/CTA).
    Ordinary 4-warp operand prologues keep ``(200, 56, 232)``; 4-warp side-K
    reductions use ``(192, 96, 208)`` so TMA/MMA control warps hold 96 regs
    for ``mbarrier_test_wait`` and ``2x2`` A-multicast without spilling.
    """
    if xform_warps == 8:
        return (152, 40, 160)
    if is_side_k:
        return (192, 96, 208)
    return (200, 56, 232)


def _tensor_is_16b_aligned(env: CompileEnvironment, tensor: torch.Tensor) -> bool:
    """Check 16-byte base pointer, row/column stride, and offset alignment for TMA."""
    if tensor.ndim < 2 or not env.tensor_placement_is_known(tensor):
        return False
    elem_bytes = tensor.element_size()
    if elem_bytes <= 0:
        return False
    strides = tensor.stride()
    shape = tensor.shape
    if not all(type(s) is int for s in (*strides, *shape)):
        return False
    unit_dims = [i for i, st in enumerate(strides) if st == 1 and shape[i] > 1]
    if not unit_dims:
        return False
    for i, st in enumerate(strides):
        if st == 1 or shape[i] <= 1:
            continue
        if (cast("int", st) * elem_bytes) % 16 != 0:
            return False
    offset = tensor.storage_offset()
    if type(offset) is int and (offset * elem_bytes) % 16 != 0:
        return False
    if tensor_has_specialized_base_alignment(env, tensor, 16):
        return True
    if env.tensor_input_source(tensor) is not None:
        if not env.bound_runtime_input_specialization_results:
            rt = env.runtime_value_for_tensor(tensor)
            if isinstance(rt, torch.Tensor) and not isinstance(rt, FakeTensor):
                return (rt.data_ptr() % 16) == 0
        return False
    from ..input_view_layout import input_view_copy_facts

    if input_view_copy_facts(env, tensor) is not None:
        return True
    if not env.bound_runtime_input_specialization_results:
        storage = tensor.untyped_storage()._cdata
        sources = [
            src for src in env.input_sources if src.untyped_storage()._cdata == storage
        ]
        if len(sources) == 1:
            src_rt = env.runtime_value_for_tensor(sources[0])
            if isinstance(src_rt, torch.Tensor) and not isinstance(src_rt, FakeTensor):
                src_off = sources[0].storage_offset()
                if type(offset) is int and type(src_off) is int:
                    return (
                        src_rt.data_ptr() + (offset - src_off) * elem_bytes
                    ) % 16 == 0
    from ..promote_output_axis import _fresh_tensors

    if tensor in _fresh_tensors(
        HostFunction.current(), integer_metadata_calls=True, allow_barrier=True
    ):
        return type(offset) is int and offset >= 0 and (offset * elem_bytes) % 16 == 0
    return False


@dataclasses.dataclass(frozen=True)
class Prologue2DLeaf:
    """One 2-D (or batched 3-D/4-D) host tensor read by an operand prologue."""

    load_node: Node
    tensor: torch.Tensor
    tensor_name: str
    raw_dtype: torch.dtype
    raw_major: Literal["k", "mn"]
    shape_mn_first: bool
    is_batched: bool
    batch_block_ids: tuple[int, ...]
    batch_sizes: tuple[int, ...]
    batch_dim_indices: tuple[int, ...]
    mode: PrologueSideMode = "sw128"
    k_stride_factor: int = 1


@dataclasses.dataclass(frozen=True)
class PrologueVecLeaf:
    """One per-MN or per-K 1-D/2-D/3-D broadcast vector read by a prologue."""

    load_node: Node
    tensor: torch.Tensor
    tensor_name: str
    dtype: torch.dtype
    axis: Literal["mn", "k"]
    ndim: int
    row_major_2d: bool
    is_batched: bool
    batch_dim_indices: tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True)
class GroupScaleLeaf:
    """One per-(MN, K-group) scale or zero-point tensor indexed by ``tile_k.id``
    or ``tile_k.begin // (group_k // k_stride_factor)``."""

    load_node: Node
    tensor: torch.Tensor
    tensor_name: str
    dtype: torch.dtype
    group_k: int
    group_first: bool


@dataclasses.dataclass(frozen=True)
class NibbleUnpackSpec:
    """Packed 4-bit nibble unpack specification (``lo = b & 0xF``, ``hi = b >> 4``,
    interleaved along K via ``stack([lo, hi], dim=...).reshape(...)``).

    Any isomorphic pointwise DAG over the two nibble leaves lowers through
    ``LoweredFxDag``; ``fast_kind`` additionally enables SM100 packed PTX
    dequant for ``(nibble - 8) * sc`` and ``(nibble - zp) * sc``.
    """

    lo_nibble_node: Node
    hi_nibble_node: Node
    fast_kind: NibbleFastKind
    scale_group_idx: int = -1
    zp_group_idx: int = -1


@dataclasses.dataclass(frozen=True)
class TmaShiftedSpec:
    """IEEE-754-exact boundary-masked shifted-TMA specification for an unaligned
    2-D K-major 16-bit operand A beside an N-major TMA-aligned operand B.

    - ``row_group == 1``: misaligned base with 16B-aligned row stride (e.g.
      ``slice_mm`` ``x[:, off:off+K]``); host backs A's pointer up by
      ``base_shift = (data_ptr % 16) // 2`` elements and shifts B's K by
      ``-base_shift``.
    - ``row_group > 1``: contiguous odd-K tensor (e.g. ``pad_k_mm``); host
      views A as ``(M // g, g * K)`` and D as ``(M // g, N, g)`` so each M-tile
      shares one sub-row ``j`` and shift ``d = (j * K) % 8``.

    On K-tile 0 and trailing K-tiles ``>= K // bk``, the 4 prologue warps
    bitwise zero-mask out-of-range lanes (``< d`` or ``>= K + d``) in SW128
    SMEM before ``tcgen05`` reads ``sA``, eliminating the ``0 * inf = NaN``
    hazard while interior K-tiles execute zero SMEM work at full TMA speed.
    """

    row_group: int
    k_extent: int
    base_shift: int

    @property
    def max_shift(self) -> int:
        if self.row_group == 1:
            return self.base_shift
        return 8 - math.gcd(self.k_extent, 8)

    def total_k_tiles(self, bk: int) -> int:
        return (self.k_extent + self.max_shift + bk - 1) // bk

    def effective_k_total_size(self, bk: int) -> int:
        return self.total_k_tiles(bk) * bk


@dataclasses.dataclass(frozen=True)
class RowGatherSpec:
    """Verified 2-D row-gathered operand ``x[idx[tile_mn], tile_k]`` loaded by
    4 dedicated ``cp.async`` warps straight into SW128 SMEM without a TensorMap."""

    x_load_node: Node
    x_host_node: Node
    idx_host_node: Node
    mn_src_size: int
    x_stride0: int
    idx_stride0: int
    x_dtype: torch.dtype
    identity_only: bool


@dataclasses.dataclass(frozen=True)
class PairedKSlotSpec:
    """Coupled 2-slot K-pair contraction inside a single K loop:

    ``acc1 = addmm(acc, f0(x0, x1, aux...), b0)``
    ``acc2 = addmm(acc1, f1(x0, x1, aux...), b1)``

    where ``(x0, x1)`` and ``(b0, b1)`` index slots 0 and 1 along contiguous
    size-2 axes immediately preceding the K tile axis, merging into one
    ``K = 2 * half_k`` ``tcgen05`` contraction with an in-place paired-half
    SW128 transform on ``sA`` (e.g. rotate-half RoPE, complex/butterfly pairs).
    """

    primary_slot_dim: int
    primary_k_dim: int
    primary_load_1: Node
    rhs_slot_dim: int
    rhs_k_dim: int
    rhs_n_dim: int
    rhs_batch_dims: tuple[int, ...]
    rhs_load_1: Node
    rhs_tensor: torch.Tensor
    rhs_k_major: bool
    dag_1_root: Node
    half_k: int


@dataclasses.dataclass(frozen=True)
class PrologueSideStore:
    """Guarded K-loop side store of a prologue's converted 2-D operand tile.

    Matches ``if tile_other.begin == 0: dst[tile_mn, tile_k] = transformed``
    inside the contraction's K-loop (e.g. caching ``wb = w.to(bf16)`` once for
    a second GEMM consumer). The transform warps write ``dst`` directly from
    their converted register chunks when ``other_tile_origin == 0``.
    """

    if_node: Node
    if_graph_id: int
    else_graph_id: int
    condition_nodes: frozenset[Node]
    dst_tensor: torch.Tensor
    dst_tensor_name: str
    other_mn_block_id: int


@dataclasses.dataclass(frozen=True)
class DualPrologueBArgs:
    """Operand-B inputs paired with an operand-A ``inplace`` prologue when both
    operands share one transform warpgroup and one ``raw_full``/``ready`` pair."""

    match: OperandPrologueMatch
    s_dst_var: str
    side_s_vars: Sequence[str | None]
    raw_arg_name: str
    side_arg_names: Sequence[str]
    k_vec_arg_names: Sequence[str]
    mn_vec_arg_names: Sequence[str]
    group_vec_arg_names: Sequence[str]
    scalar_locals: dict[Node, str]
    cta_mn: int
    mn_tile_origin_expr: str


@dataclasses.dataclass(frozen=True)
class OperandPrologueMatch:
    """Unified side-parameterized operand prologue plan (side ``"A"`` or ``"B"``)."""

    side: PrologueSide
    root_node: Node
    dag_root: Node
    mma_dtype: torch.dtype
    raw_mode: PrologueRawMode
    primary_2d: Prologue2DLeaf
    side_2d: tuple[Prologue2DLeaf, ...]
    mn_vecs: tuple[PrologueVecLeaf, ...]
    k_vecs: tuple[PrologueVecLeaf, ...]
    group_vecs: tuple[GroupScaleLeaf, ...]
    scalars: tuple[Node, ...]
    dag: LoweredFxDag | None
    hoisted_mn_dag: LoweredFxDag | None
    hoisted_mn_bindings: tuple[tuple[Node, Node], ...]
    nibble_unpack: NibbleUnpackSpec | None
    fixed_k_block_size: int | None
    owned_inner_nodes: frozenset[Node]
    owned_outer_nodes: frozenset[Node]
    mn_block_id: int
    k_block_id: int
    mn_size: int
    k_size: int
    batch_block_ids: tuple[int, ...]
    batch_sizes: tuple[int, ...]
    fast_int8_identity: bool = False
    fast_int8_bf16_scale: tuple[Literal["none", "mn", "group"], int] = ("none", -1)
    row_gather: RowGatherSpec | None = None
    paired_k: PairedKSlotSpec | None = None
    side_store: PrologueSideStore | None = None
    tma_shifted: TmaShiftedSpec | None = None
    primary_tma_aligned: bool = True
    # MMA K-tile width for fixed-K group loops: 64 by default; 128 on swapped
    # decode (M <= 128) views for bf16 K-major packed int4 with group_k >= 128
    # (applies to both TMEM-A and SMEM-A paths).
    effective_fixed_bk: int = 64

    @property
    def is_i4_tmem_compact(self) -> bool:
        """Whether this prologue uses the bf16 K-major packed-int4 compact_tma
        TMEM-A path (0.5B/elem raw sA staging + 16-elem nibble unpack)."""
        return (
            self.raw_mode == "compact_tma"
            and self.is_packed_int4
            and not self.is_mn_major
            and not self.side_2d
            and self.mma_dtype is torch.bfloat16
            and not self.k_vecs
        )

    # Inner K-loop users outside this prologue + ``mma_node`` allowed only when
    # claimed by a co-matched side K-reduction (validated in ``cute_mma.py``).
    escaping_inner_users: frozenset[Node] = frozenset()

    @property
    def raw_dtype(self) -> torch.dtype:
        return self.primary_2d.raw_dtype

    @property
    def raw_major(self) -> Literal["k", "mn"]:
        return self.primary_2d.raw_major

    @property
    def is_mn_major(self) -> bool:
        return self.primary_2d.raw_major == "mn"

    @property
    def is_batched(self) -> bool:
        return bool(self.batch_block_ids)

    @property
    def is_packed_int4(self) -> bool:
        return self.nibble_unpack is not None

    @property
    def k_stride_factor(self) -> int:
        return self.primary_2d.k_stride_factor

    @property
    def side_2d_modes(self) -> tuple[PrologueSideMode, ...]:
        return tuple(leaf.mode for leaf in self.side_2d)

    def can_swap_ab(self) -> bool:
        """Whether this prologue can flip between operand A and operand B under
        ``tcgen05_swap_ab`` (non-batched rank-2 non-row-gather prologues, plus
        single-batch ``inplace`` prologues for skinny-M batched decode)."""
        return (
            (
                not self.is_batched
                or (len(self.batch_block_ids) == 1 and self.raw_mode == "inplace")
            )
            and not (self.is_mn_major and self.raw_mode == "inplace")
            and self.row_gather is None
            and self.paired_k is None
            and self.side_store is None
            and self.raw_mode != "tma_shifted"
            and not self.escaping_inner_users
        )

    @property
    def skips_standard_tma_proof(self) -> bool:
        """Whether this prologue replaces the standard 16-byte TMA operand
        alignment proof on its side (``tma_shifted`` handles misaligned-base
        and odd-K A directly via shifted TMA + boundary masking)."""
        return self.raw_mode == "tma_shifted"

    @property
    def uses_tma_load(self) -> bool:
        """Whether the TMA warp issues a TensorMap load for this operand."""
        return self.raw_mode not in ("ldg", "row_gather")

    def swapped(self, *, effective_fixed_bk: int | None = None) -> OperandPrologueMatch:
        """Return this prologue re-targeted to the opposite MMA operand side
        (``"A" <-> "B"``) for ``tcgen05_swap_ab``."""
        new_side: PrologueSide = "B" if self.side == "A" else "A"
        if effective_fixed_bk is None:
            return dataclasses.replace(self, side=new_side)
        return dataclasses.replace(
            self, side=new_side, effective_fixed_bk=effective_fixed_bk
        )

    def can_coop_n2(self) -> bool:
        """Whether a 2-CTA ``cluster_n=2`` side-A prologue can split A-transform
        work across the two N-cluster CTAs via DSMEM bulk broadcast."""
        return (
            self.side == "A"
            and not self.is_batched
            and not self.is_mn_major
            and not self.is_packed_int4
            and self.paired_k is None
            and self.side_store is None
            and not self.escaping_inner_users
            and self.raw_mode in ("inplace", "ldg")
            and all(leaf.mode in ("sw128", "compact_tma") for leaf in self.side_2d)
        )

    def tensors_base_aligned(self, env: CompileEnvironment) -> bool:
        """Check whether all 16B-aligned primary/side 2-D tensors pass alignment."""
        if self.raw_mode in (
            "inplace",
            "compact_tma",
            "row_gather",
        ) and not _tensor_is_16b_aligned(env, self.primary_2d.tensor):
            return False
        if self.paired_k is not None and not _tensor_is_16b_aligned(
            env, self.paired_k.rhs_tensor
        ):
            return False
        return all(
            leaf.mode == "ldg" or _tensor_is_16b_aligned(env, leaf.tensor)
            for leaf in self.side_2d
        )


# ---------------------------------------------------------------------------
# FX pattern helpers (zero Python-AST rewriting)
# ---------------------------------------------------------------------------


def _block_id_from_node(node: object, env: CompileEnvironment) -> int | None:
    """Extract the Helion block_id referenced by a tile/size FX node."""
    if not isinstance(node, Node):
        return None
    val = node.meta.get("val")
    if isinstance(val, torch.SymInt):
        bid = env.get_block_id(val)
        if bid is not None:
            return bid
    if node.op == "call_function" and node.target is _tracing_ops._get_symnode:
        if isinstance(val, torch.SymInt):
            return env.get_block_id(val)
    if node.op == "call_function" and node.target is torch.ops.aten.sym_size.int:
        if isinstance(val, torch.SymInt):
            return env.get_block_id(val)
    return None


def _tile_begin_block_id_of(node: object, env: CompileEnvironment) -> int | None:
    """Return ``block_id`` if ``node`` is ``tile_ops.tile_begin(block_size_i)``."""
    if (
        isinstance(node, Node)
        and node.op == "call_function"
        and node.target is tile_ops.tile_begin
        and len(node.args) == 1
    ):
        return _block_id_from_node(node.args[0], env)
    return None


def _tile_id_block_id_of(node: object, env: CompileEnvironment) -> int | None:
    """Return ``block_id`` if ``node`` is ``tile_ops.tile_id(block_size_i)``."""
    if (
        isinstance(node, Node)
        and node.op == "call_function"
        and node.target is tile_ops.tile_id
        and len(node.args) == 1
    ):
        return _block_id_from_node(node.args[0], env)
    return None


def _match_mul_by_const(node: object, factor: int) -> Node | None:
    """Match ``x * factor`` or ``factor * x`` in FX."""
    if not isinstance(node, Node) or node.op != "call_function":
        return None
    if node.target not in (operator.mul, torch.ops.aten.mul.Tensor):
        return None
    if len(node.args) != 2 or node.kwargs:
        return None
    a, b = node.args
    if isinstance(a, Node) and type(b) is int and b == factor:
        return a
    if isinstance(b, Node) and type(a) is int and a == factor:
        return b
    return None


def match_doubled_k_iota(node: object, env: CompileEnvironment) -> int | None:
    """Match ``prims.iota.default(2 * block_size_k, start=2 * tile_begin(k), step=1)``
    produced by Helion when slicing ``x[tile_m, kb : kb + bk]`` with
    ``kb = tile_kp.begin * 2`` and ``bk = tile_kp.block_size * 2``.

    Returns the packed K ``block_id`` if matched, else ``None``.
    """
    if (
        not isinstance(node, Node)
        or node.op != "call_function"
        or node.target is not torch.ops.prims.iota.default
        or len(node.args) != 1
    ):
        return None
    step = node.kwargs.get("step", 1)
    if type(step) is not int or step != 1:
        return None
    length_src = _match_mul_by_const(node.args[0], 2)
    start_src = _match_mul_by_const(node.kwargs.get("start"), 2)
    if length_src is None or start_src is None:
        return None
    len_bid = _block_id_from_node(length_src, env)
    start_bid = _tile_begin_block_id_of(start_src, env)
    if len_bid is None or len_bid != start_bid:
        return None
    return len_bid


def _peel_transpose_2d(node: Node) -> tuple[Node, bool]:
    """Strip any chain of 2-D transposes and transparent ``_mask_to``/``alias``
    wrappers, returning ``(inner_node, is_transposed)``."""
    cur = node
    transposed = False
    while cur.op == "call_function":
        tgt = cur.target
        if tgt in (_tracing_ops._mask_to, torch.ops.aten.alias.default) and cur.args:
            nxt = cur.args[0]
            if isinstance(nxt, Node):
                cur = nxt
                continue
        if tgt is torch.ops.aten.t.default and len(cur.args) == 1:
            nxt = cur.args[0]
            if isinstance(nxt, Node):
                cur = nxt
                transposed = not transposed
                continue
        if (
            tgt is torch.ops.aten.permute.default
            and len(cur.args) == 2
            and isinstance(cur.args[0], Node)
            and isinstance(cur.args[1], (list, tuple))
        ):
            dims = list(cur.args[1])
            n_dims = len(dims)
            if (
                n_dims >= 2
                and dims[:-2] == list(range(n_dims - 2))
                and dims[-2:] == [n_dims - 1, n_dims - 2]
            ):
                cur = cur.args[0]
                transposed = not transposed
                continue
        if (
            tgt is torch.ops.aten.transpose.int
            and len(cur.args) == 3
            and isinstance(cur.args[0], Node)
            and type(cur.args[1]) is int
            and type(cur.args[2]) is int
        ):
            val = cur.meta.get("val")
            if isinstance(val, torch.Tensor) and val.ndim >= 2:
                d0 = cur.args[1] % val.ndim
                d1 = cur.args[2] % val.ndim
                if {d0, d1} == {val.ndim - 2, val.ndim - 1}:
                    cur = cur.args[0]
                    transposed = not transposed
                    continue
        break
    return cur, transposed


def _fixed_block_size_of(env: CompileEnvironment, block_id: int) -> int | None:
    """Return the fixed int block size if ``block_id`` has a
    ``FixedBlockSizeSource``, else ``None``."""
    bs = env.block_sizes[block_id]
    src = bs.block_size_source
    if (
        isinstance(src, FixedBlockSizeSource)
        and type(src.value) is int
        and src.value > 0
    ):
        return src.value
    return None


def _match_group_index_expr(
    idx: object,
    k_block_id: int,
    env: CompileEnvironment,
    k_stride_factor: int,
) -> int | None:
    """Match a K-group index expression:
    - ``tile_k.id`` -> ``group_k = fixed_k_block_size * k_stride_factor``
    - ``tile_k.begin // raw_group_step`` -> ``group_k = raw_group_step * k_stride_factor``

    Returns physical ``group_k`` in ``{64, 128, 256}``, else ``None``.
    """
    if not isinstance(idx, Node):
        return None
    tid = _tile_id_block_id_of(idx, env)
    if tid == k_block_id:
        fixed_raw = _fixed_block_size_of(env, k_block_id)
        if fixed_raw is not None:
            gk = fixed_raw * k_stride_factor
            return gk if gk in _GROUP_K_SIZES else None
        return None
    if (
        idx.op == "call_function"
        and idx.target in (operator.floordiv, torch.ops.aten.floor_divide.default)
        and len(idx.args) == 2
        and not idx.kwargs
    ):
        num, den = idx.args
        if _tile_begin_block_id_of(num, env) == k_block_id and type(den) is int:
            gk = den * k_stride_factor
            fixed_raw = _fixed_block_size_of(env, k_block_id)
            if fixed_raw is not None and gk % (fixed_raw * k_stride_factor) != 0:
                return None
            return gk if gk in _GROUP_K_SIZES else None
    return None


def _resolve_placeholder_to_outer(
    node: Node,
    loop_info: ForLoopGraphInfo | None,
    graphs: Sequence[GraphInfo],
) -> tuple[Node, GraphInfo] | None:
    """If ``node`` is a K-loop ``placeholder`` (or ``_new_var(placeholder)``)
    whose value is a loop-invariant argument passed from the enclosing root
    graph, return ``(outer_node, outer_graph_info)``."""
    if loop_info is None or not graphs:
        return None
    ph = node
    if (
        ph.op == "call_function"
        and ph.target is _tracing_ops._new_var
        and len(ph.args) == 1
        and isinstance(ph.args[0], Node)
    ):
        ph = ph.args[0]
    if ph.op != "placeholder":
        return None
    # Locate the placeholder index among this loop graph's placeholders.
    phs = [n for n in loop_info.graph.nodes if n.op == "placeholder"]
    try:
        ph_idx = phs.index(ph)
    except ValueError:
        return None
    # Check that this placeholder is NOT mutated across loop iterations (i.e.
    # loop output does not carry a different value back into this slot).
    from ...device_ir import RootGraphInfo

    loop_graph_id = loop_info.graph_id
    for ginfo in graphs:
        if not isinstance(ginfo, RootGraphInfo):
            continue
        for call in ginfo.graph.nodes:
            if (
                call.op == "call_function"
                and call.target is _tracing_ops._for_loop
                and len(call.args) >= 4
                and call.args[0] == loop_graph_id
                and isinstance(call.args[3], (list, tuple))
                and ph_idx < len(call.args[3])
            ):
                outer_arg = call.args[3][ph_idx]
                if not isinstance(outer_arg, Node):
                    return None
                # A carried loop variable (e.g. the accumulator) is paired with
                # ``_phi(outer_arg, getitem(_for_loop, ...))`` in the outer graph.
                for user in outer_arg.users:
                    if (
                        user.op == "call_function"
                        and user.target is _tracing_ops._phi
                        and len(user.args) >= 2
                        and isinstance(user.args[1], Node)
                        and user.args[1].target is operator.getitem
                        and user.args[1].args
                        and user.args[1].args[0] is call
                    ):
                        return None
                return outer_arg, ginfo
    return None


def _is_nibble_extract(
    node: Node,
) -> tuple[Node, Literal["lo", "hi"]] | None:
    """Match ``b & 0xF`` (``"lo"``) or ``b >> 4`` (``"hi"``) on a ``uint8`` load."""
    if node.op != "call_function" or len(node.args) != 2 or node.kwargs:
        return None
    src, imm = node.args
    if not isinstance(src, Node) or src.target is not memory_ops.load:
        return None
    val = src.meta.get("val")
    if not isinstance(val, torch.Tensor) or val.dtype is not torch.uint8:
        return None
    if (
        node.target
        in (torch.ops.aten.bitwise_and.Scalar, torch.ops.aten.bitwise_and.Tensor)
        and type(imm) is int
        and imm == 0xF
    ):
        return src, "lo"
    if (
        node.target
        in (
            torch.ops.aten.__rshift__.Scalar,
            torch.ops.aten.bitwise_right_shift.Tensor_Scalar,
        )
        and type(imm) is int
        and imm == 4
    ):
        return src, "hi"
    return None


def _fx_node_reaches(root: Node, target: Node, seen: set[Node] | None = None) -> bool:
    """Return True if FX node ``root`` transitively depends on ``target``."""
    if root is target:
        return True
    if seen is None:
        seen = set()
    if root in seen:
        return False
    seen.add(root)
    stack: list[object] = [*root.args, *root.kwargs.values()]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Node):
            if cur is target:
                return True
            if cur not in seen:
                seen.add(cur)
                stack.extend(cur.args)
                stack.extend(cur.kwargs.values())
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
    return False


def _fx_subgraphs_isomorphic(
    a: Node,
    b: Node,
    paired_a: Node,
    paired_b: Node,
    memo: dict[tuple[Node, Node], bool],
) -> bool:
    """Return True iff FX subgraph ``a`` and ``b`` perform the exact same
    operations with ``paired_a`` in ``a`` mapped 1-to-1 to ``paired_b`` in ``b``
    and all other external nodes shared identically."""
    if a is paired_a and b is paired_b:
        return True
    if a is paired_a or b is paired_b:
        return False
    if a is b:
        return not _fx_node_reaches(a, paired_a) and not _fx_node_reaches(a, paired_b)
    key = (a, b)
    if key in memo:
        return memo[key]
    if (
        a.op != b.op
        or a.target != b.target
        or len(a.args) != len(b.args)
        or set(a.kwargs.keys()) != set(b.kwargs.keys())
    ):
        memo[key] = False
        return False
    memo[key] = True

    def _eq_arg(xa: object, xb: object) -> bool:
        if isinstance(xa, Node) and isinstance(xb, Node):
            return _fx_subgraphs_isomorphic(xa, xb, paired_a, paired_b, memo)
        if isinstance(xa, (list, tuple)) and isinstance(xb, (list, tuple)):
            return len(xa) == len(xb) and all(
                starmap(_eq_arg, zip(xa, xb, strict=True))
            )
        return type(xa) is type(xb) and xa == xb

    ok = all(starmap(_eq_arg, zip(a.args, b.args, strict=True))) and all(
        _eq_arg(a.kwargs[k], b.kwargs[k]) for k in a.kwargs
    )
    memo[key] = ok
    return ok


def _find_nibble_leaf_in(
    root: Node, kind: Literal["lo", "hi"]
) -> tuple[Node, Node] | None:
    """Find the unique nibble extract node ``(extract_node, packed_load)`` of
    ``kind`` reachable from ``root``."""
    found: list[tuple[Node, Node]] = []
    seen: set[Node] = set()

    def _walk(n: Node) -> None:
        if n in seen:
            return
        seen.add(n)
        ext = _is_nibble_extract(n)
        if ext is not None:
            if ext[1] == kind:
                found.append((n, ext[0]))
            return
        if n.op != "call_function" or n.target is memory_ops.load:
            return
        for a in n.args:
            if isinstance(a, Node):
                _walk(a)
        for v in n.kwargs.values():
            if isinstance(v, Node):
                _walk(v)

    _walk(root)
    if len(found) != 1:
        return None
    return found[0]


def _match_nibble_unpack_root(
    node: Node,
    k_block_id: int,
    mn_block_id: int,
    env: CompileEnvironment,
) -> tuple[Node, Node, Node, Node, Node] | None:
    """Match ``reshape/view(stack([lo, hi], dim=1), [2*bk, mn])`` (or
    ``dim=2`` for ``[mn, bk, 2] -> [mn, 2*bk]``) with isomorphic ``lo`` / ``hi``
    branches reading ``b & 0xF`` and ``b >> 4`` from the same packed ``uint8``
    load ``b``.

    Returns ``(lo_root, hi_root, lo_nibble, hi_nibble, packed_load)`` or None.
    """
    if (
        node.op != "call_function"
        or node.target
        not in (torch.ops.aten.view.default, torch.ops.aten.reshape.default)
        or len(node.args) != 2
        or not isinstance(node.args[0], Node)
        or not isinstance(node.args[1], (list, tuple))
        or len(node.args[1]) != 2
    ):
        return None
    stack_node = node.args[0]
    shape_args = node.args[1]
    if (
        stack_node.op != "call_function"
        or stack_node.target is not torch.ops.aten.stack.default
        or len(stack_node.args) < 1
        or not isinstance(stack_node.args[0], (list, tuple))
        or len(stack_node.args[0]) != 2
    ):
        return None
    stack_dim = (
        stack_node.args[1]
        if len(stack_node.args) >= 2
        else stack_node.kwargs.get("dim", 0)
    )
    if type(stack_dim) is not int:
        return None
    lo_root, hi_root = stack_node.args[0]
    if not isinstance(lo_root, Node) or not isinstance(hi_root, Node):
        return None
    # Verify exact reshape target matches [2*bk, mn] (dim=1) or [mn, 2*bk] (dim=2).
    k_dim_idx = 0 if stack_dim == 1 else (1 if stack_dim == 2 else -1)
    if k_dim_idx < 0:
        return None
    mn_dim_idx = 1 - k_dim_idx
    k_mul_src = _match_mul_by_const(shape_args[k_dim_idx], 2)
    if k_mul_src is None or _block_id_from_node(k_mul_src, env) != k_block_id:
        return None
    if _block_id_from_node(shape_args[mn_dim_idx], env) != mn_block_id:
        return None
    lo_found = _find_nibble_leaf_in(lo_root, "lo")
    hi_found = _find_nibble_leaf_in(hi_root, "hi")
    if lo_found is None or hi_found is None:
        return None
    lo_nib, lo_load = lo_found
    hi_nib, hi_load = hi_found
    if lo_load is not hi_load:
        return None
    if not _fx_subgraphs_isomorphic(lo_root, hi_root, lo_nib, hi_nib, {}):
        return None
    return lo_root, hi_root, lo_nib, hi_nib, lo_load


def _strip_single_broadcast(node: Node) -> Node:
    cur = node
    while cur.op == "call_function" and (
        cur.target in _TRANSPARENT_WRAPPERS or _is_transparent_broadcast_subscript(cur)
    ):
        if cur.args and isinstance(cur.args[0], Node):
            cur = cur.args[0]
        else:
            break
    return cur


def _strip_cast(node: Node, target_dtype: torch.dtype | None = None) -> Node | None:
    if (
        node.op == "call_function"
        and node.target is torch.ops.prims.convert_element_type.default
        and len(node.args) == 2
        and isinstance(node.args[0], Node)
        and (target_dtype is None or node.args[1] is target_dtype)
    ):
        return node.args[0]
    return None


def _detect_nibble_fast_kind(
    lo_dag_root: Node,
    lo_nib: Node,
    group_vecs: Sequence[GroupScaleLeaf],
    mma_dtype: torch.dtype,
) -> tuple[NibbleFastKind, int, int]:
    """Check whether ``lo_dag_root`` (after peeling terminal output cast) matches
    the exact SM100 fast packed-PTX forms:
    - ``sym8_bf16``: ``((lo_nib.to(int32) - 8).to(f32) * sc)``
    - ``u4_bias128_bf16``: ``((lo_nib.to(f32) - zp) * sc)``
    """
    if mma_dtype is not torch.bfloat16:
        return ("none", -1, -1)
    gv_by_load = {g.load_node: i for i, g in enumerate(group_vecs)}

    def _as_gv_index(n: Node) -> int:
        cur = _strip_single_broadcast(n)
        inner = _strip_cast(cur, torch.float32)
        if inner is not None:
            cur = _strip_single_broadcast(inner)
        return gv_by_load.get(cur, -1)

    cur = _strip_single_broadcast(lo_dag_root)
    if (
        cur.op != "call_function"
        or cur.target is not torch.ops.aten.mul.Tensor
        or len(cur.args) != 2
        or not isinstance(cur.args[0], Node)
        or not isinstance(cur.args[1], Node)
    ):
        return ("none", -1, -1)
    a, b = cur.args[0], cur.args[1]
    assert isinstance(a, Node) and isinstance(b, Node)
    sc_idx = _as_gv_index(b)
    lhs = a
    if sc_idx < 0:
        sc_idx = _as_gv_index(a)
        lhs = b
    if sc_idx < 0:
        return ("none", -1, -1)
    lhs = _strip_single_broadcast(lhs)

    # Pattern 1: ((lo_nib.to(int32) - 8).to(f32)) * sc
    lhs_inner = _strip_cast(lhs, torch.float32)
    if (
        lhs_inner is not None
        and lhs_inner.op == "call_function"
        and lhs_inner.target is torch.ops.aten.sub.Tensor
        and len(lhs_inner.args) == 2
        and isinstance(lhs_inner.args[0], Node)
        and type(lhs_inner.args[1]) is int
        and lhs_inner.args[1] == 8
    ):
        sub_lhs = _strip_cast(lhs_inner.args[0], torch.int32)
        if sub_lhs is lo_nib:
            return ("sym8_bf16", sc_idx, -1)

    # Pattern 2: (lo_nib.to(f32) - zp) * sc
    if (
        lhs.op == "call_function"
        and lhs.target is torch.ops.aten.sub.Tensor
        and len(lhs.args) == 2
        and isinstance(lhs.args[0], Node)
        and isinstance(lhs.args[1], Node)
    ):
        sub_lhs = _strip_cast(_strip_single_broadcast(lhs.args[0]), torch.float32)
        zp_idx = _as_gv_index(lhs.args[1])
        if sub_lhs is lo_nib and zp_idx >= 0:
            return ("u4_bias128_bf16", sc_idx, zp_idx)

    return ("none", -1, -1)


def _detect_fast_int8_bf16_patterns(
    dag_root: Node,
    primary: Prologue2DLeaf,
    mn_vecs: Sequence[PrologueVecLeaf],
    group_vecs: Sequence[GroupScaleLeaf],
    mma_dtype: torch.dtype,
    hoisted_mn_bindings: Sequence[tuple[Node, Node]] = (),
) -> tuple[bool, tuple[Literal["none", "mn", "group"], int]]:
    """Detect bit-identical BF16 fast paths for ``int8`` weights/activations:
    - identity: ``w.to(bf16)`` or ``w.to(f32).to(bf16)`` (0 rounding error)
    - bf16 scale: ``(w.to(f32) * sc_bf16.to(f32)).to(bf16)`` (int8 * bf16 product
      has <= 16 sig bits, exact in fp32 so single-rounding bf16 mul is bit-exact).
    """
    if primary.raw_dtype is not torch.int8 or mma_dtype is not torch.bfloat16:
        return False, ("none", -1)
    cur = _strip_single_broadcast(dag_root)
    if cur is primary.load_node:
        return True, ("none", -1)
    inner = _strip_cast(cur, torch.float32)
    if inner is primary.load_node:
        return True, ("none", -1)
    if (
        cur.op == "call_function"
        and cur.target is torch.ops.aten.mul.Tensor
        and len(cur.args) == 2
        and isinstance(cur.args[0], Node)
        and isinstance(cur.args[1], Node)
    ):
        mv_by_load = {
            m.load_node: i for i, m in enumerate(mn_vecs) if m.dtype is torch.bfloat16
        }
        gv_by_load = {
            g.load_node: i
            for i, g in enumerate(group_vecs)
            if g.dtype is torch.bfloat16
        }
        hoisted_outer = dict(hoisted_mn_bindings)
        a, b = cur.args[0], cur.args[1]
        assert isinstance(a, Node) and isinstance(b, Node)
        for x_side, s_side in ((a, b), (b, a)):
            x_in = _strip_cast(_strip_single_broadcast(x_side), torch.float32)
            if x_in is not primary.load_node:
                continue
            s_cur = _strip_single_broadcast(s_side)
            s_cur = hoisted_outer.get(s_cur, s_cur)
            s_in = _strip_cast(s_cur, torch.float32)
            if s_in is not None:
                s_cur = _strip_single_broadcast(s_in)
            if s_cur in mv_by_load:
                return False, ("mn", mv_by_load[s_cur])
            if s_cur in gv_by_load:
                return False, ("group", gv_by_load[s_cur])
    return False, ("none", -1)


# ---------------------------------------------------------------------------
# Unified load classification & FX matcher (side-parameterized A / B)
# ---------------------------------------------------------------------------


def _host_tensor_of_load(load_node: Node) -> tuple[torch.Tensor, str] | None:
    if (
        load_node.op != "call_function"
        or load_node.target is not memory_ops.load
        or len(load_node.args) < 2
        or (len(load_node.args) >= 3 and load_node.args[2] is not None)
        or load_node.kwargs.get("extra_mask") is not None
    ):
        return None
    src = load_node.args[0]
    if (
        not isinstance(src, Node)
        or src.op != "call_function"
        or src.target is not _tracing_ops._host_tensor
        or not src.args
        or not isinstance(src.args[0], str)
    ):
        return None
    tensor = src.meta.get("val")
    if not isinstance(tensor, torch.Tensor):
        return None
    return tensor, src.args[0]


def _classify_load_leaf(
    load_node: Node,
    *,
    env: CompileEnvironment,
    graphs: Sequence[GraphInfo],
    mn_block_id: int,
    k_block_id: int,
    batch_block_ids: tuple[int, ...],
    mn_size: int,
    k_size: int,
    k_stride_factor: int,
) -> Prologue2DLeaf | PrologueVecLeaf | GroupScaleLeaf | None:
    """Classify one ``memory_ops.load`` FX node into a 2-D tile leaf, an MN/K
    broadcast vector leaf, or a group-K scale leaf."""
    host = _host_tensor_of_load(load_node)
    if host is None:
        return None
    tensor, tensor_name = host
    if graphs and not host_load_is_readonly(load_node, env, graphs, allow_unbound=True):
        return None
    subs = load_node.args[1]
    if not isinstance(subs, (list, tuple)) or len(subs) != tensor.ndim:
        return None

    mn_dims: list[int] = []
    k_dims: list[int] = []
    grp_dims: list[tuple[int, int]] = []  # (dim, group_k)
    batch_dims: list[tuple[int, int]] = []  # (dim, batch_block_id)
    unit_dims: list[int] = []

    for dim, sub in enumerate(subs):
        dim_sz = tensor.shape[dim]
        if (
            isinstance(sub, slice)
            and sub.start is None
            and sub.stop is None
            and sub.step is None
            and type(dim_sz) is int
            and dim_sz == 1
        ):
            unit_dims.append(dim)
            continue
        gk = _match_group_index_expr(sub, k_block_id, env, k_stride_factor)
        if gk is not None:
            grp_dims.append((dim, gk))
            continue
        tbid = _tile_begin_block_id_of(sub, env)
        if tbid is not None:
            if tbid in batch_block_ids:
                batch_dims.append((dim, tbid))
                continue
            return None
        bid = _block_id_from_node(sub, env)
        if bid is not None:
            if bid == mn_block_id:
                mn_dims.append(dim)
                continue
            if bid == k_block_id:
                k_dims.append(dim)
                continue
            if bid in batch_block_ids:
                batch_dims.append((dim, bid))
                continue
            return None
        return None

    # Validate batch axes match the expected batch_block_ids in order if present.
    if batch_dims:
        if len(batch_dims) != len(batch_block_ids):
            return None
        found_bids = tuple(b for _, b in batch_dims)
        if set(found_bids) != set(batch_block_ids):
            return None

    # Case 1: 2-D (or batched 3-D/4-D) tile leaf: 1 MN dim + 1 K dim.
    if len(mn_dims) == 1 and len(k_dims) == 1 and not grp_dims and not unit_dims:
        mn_d, k_d = mn_dims[0], k_dims[0]
        raw_k_expected = k_size // k_stride_factor
        if (
            type(tensor.shape[mn_d]) is not int
            or type(tensor.shape[k_d]) is not int
            or tensor.shape[mn_d] != mn_size
            or tensor.shape[k_d] != raw_k_expected
        ):
            return None
        st_mn = tensor.stride(mn_d)
        st_k = tensor.stride(k_d)
        if type(st_mn) is not int or type(st_k) is not int:
            return None
        if st_k == 1:
            raw_major: Literal["k", "mn"] = "k"
        elif st_mn == 1:
            raw_major = "mn"
        else:
            return None
        ordered_bdims = (
            tuple(
                next(d for d, b in batch_dims if b == req_b)
                for req_b in batch_block_ids
            )
            if batch_dims
            else ()
        )
        b_sizes = tuple(cast("int", tensor.shape[d]) for d in ordered_bdims)
        return Prologue2DLeaf(
            load_node=load_node,
            tensor=tensor,
            tensor_name=tensor_name,
            raw_dtype=tensor.dtype,
            raw_major=raw_major,
            shape_mn_first=(mn_d < k_d),
            is_batched=bool(batch_dims),
            batch_block_ids=batch_block_ids if batch_dims else (),
            batch_sizes=b_sizes,
            batch_dim_indices=ordered_bdims,
            k_stride_factor=k_stride_factor,
        )

    # Case 2: Group-K scale/zero-point leaf: 1 MN dim + 1 group-K dim (no batch).
    if (
        len(mn_dims) == 1
        and len(grp_dims) == 1
        and not k_dims
        and not batch_dims
        and not unit_dims
        and tensor.ndim == 2
        and tensor.dtype in _VEC_DTYPES
    ):
        mn_d = mn_dims[0]
        g_d, gk = grp_dims[0]
        if (
            type(tensor.shape[mn_d]) is not int
            or type(tensor.shape[g_d]) is not int
            or tensor.shape[mn_d] != mn_size
            or tensor.shape[g_d] * gk != k_size
        ):
            return None
        return GroupScaleLeaf(
            load_node=load_node,
            tensor=tensor,
            tensor_name=tensor_name,
            dtype=tensor.dtype,
            group_k=gk,
            group_first=(g_d < mn_d),
        )

    # Case 3: Per-MN broadcast vector (1-D [MN], 2-D [MN, 1]/[1, MN], or batched [B, MN, 1]).
    if (
        len(mn_dims) == 1
        and not k_dims
        and not grp_dims
        and tensor.dtype in _VEC_DTYPES
        and tensor.ndim <= (2 + len(batch_dims))
    ):
        mn_d = mn_dims[0]
        if type(tensor.shape[mn_d]) is not int or tensor.shape[mn_d] != mn_size:
            return None
        ordered_bdims = (
            tuple(
                next(d for d, b in batch_dims if b == req_b)
                for req_b in batch_block_ids
            )
            if batch_dims
            else ()
        )
        row_major_2d = tensor.ndim == 2 and mn_d == 1
        return PrologueVecLeaf(
            load_node=load_node,
            tensor=tensor,
            tensor_name=tensor_name,
            dtype=tensor.dtype,
            axis="mn",
            ndim=tensor.ndim,
            row_major_2d=row_major_2d,
            is_batched=bool(batch_dims),
            batch_dim_indices=ordered_bdims,
        )

    # Case 4: Per-K broadcast vector (1-D [K], 2-D [1, K]/[K, 1], or batched [B, 1, K]).
    if (
        len(k_dims) == 1
        and not mn_dims
        and not grp_dims
        and k_stride_factor == 1
        and tensor.dtype in _VEC_DTYPES
        and tensor.ndim <= (2 + len(batch_dims))
    ):
        k_d = k_dims[0]
        if type(tensor.shape[k_d]) is not int or tensor.shape[k_d] != k_size:
            return None
        ordered_bdims = (
            tuple(
                next(d for d, b in batch_dims if b == req_b)
                for req_b in batch_block_ids
            )
            if batch_dims
            else ()
        )
        rem_non_batch = [d for d in range(tensor.ndim) if d not in ordered_bdims]
        return PrologueVecLeaf(
            load_node=load_node,
            tensor=tensor,
            tensor_name=tensor_name,
            dtype=tensor.dtype,
            axis="k",
            ndim=tensor.ndim,
            row_major_2d=(len(rem_non_batch) == 2 and k_d == rem_non_batch[1]),
            is_batched=bool(batch_dims),
            batch_dim_indices=ordered_bdims,
        )

    return None


def _select_raw_mode(
    env: CompileEnvironment,
    primary: Prologue2DLeaf,
    mma_dtype: torch.dtype,
    is_packed_int4: bool,
    *,
    side: PrologueSide = "A",
    is_batched: bool = False,
    mn_size: int = 0,
) -> PrologueRawMode:
    """Choose ``inplace``, ``compact_tma``, or ``ldg`` for the primary 2-D tile."""
    aligned = _tensor_is_16b_aligned(env, primary.tensor)
    if is_packed_int4:
        return "compact_tma" if (primary.raw_major == "k" and aligned) else "ldg"
    if primary.raw_major == "mn":
        if (
            aligned
            and side == "A"
            and not is_batched
            and primary.raw_dtype is mma_dtype
            and mn_size > TCGEN05_PROLOGUE_SWAP_AB_MAX_M
            and mn_size >= 64
        ):
            return "inplace"
        if aligned and primary.raw_dtype.itemsize <= 2:
            return "compact_tma"
        return "ldg"
    # K-major primary:
    if primary.raw_dtype is mma_dtype and aligned:
        return "inplace"
    if primary.raw_dtype.itemsize == 1 and aligned:
        return "compact_tma"
    # FP32 K-major streams directly via vectorized 128-bit LDG (avoids 2x SMEM).
    return "ldg"


def _select_side_mode(
    env: CompileEnvironment,
    leaf: Prologue2DLeaf,
    primary_mode: PrologueRawMode,
    primary_major: Literal["k", "mn"],
    mma_dtype: torch.dtype,
) -> PrologueSideMode:
    if primary_major == "mn":
        if (
            primary_mode == "inplace"
            and leaf.raw_major == "mn"
            and _tensor_is_16b_aligned(env, leaf.tensor)
        ):
            if leaf.raw_dtype is mma_dtype:
                return "sw128"
            if leaf.raw_dtype.itemsize == 1:
                return "compact_tma"
        return "ldg"
    if leaf.raw_major == "mn":
        return "ldg"
    if not _tensor_is_16b_aligned(env, leaf.tensor):
        return "ldg"
    if leaf.raw_dtype is mma_dtype and primary_mode in ("inplace", "row_gather"):
        return "sw128"
    if leaf.raw_dtype.itemsize == 1:
        return "compact_tma"
    return "ldg"


def _loaded_ssa_dtype(raw_dtype: torch.dtype, mma_dtype: torch.dtype) -> torch.dtype:
    """Register ``TensorSSA`` dtype produced immediately after loading ``raw_dtype``."""
    if raw_dtype is torch.float8_e4m3fn:
        return torch.float32
    if raw_dtype is torch.int8 and mma_dtype is torch.bfloat16:
        return torch.bfloat16
    if raw_dtype is torch.bool:
        return torch.bool
    return raw_dtype


def _raw_load_to_expr_ssa(
    raw_dtype: torch.dtype, mma_dtype: torch.dtype, loaded_expr: str
) -> str:
    """Convert an 8-element loaded register tensor to its prologue-DAG SSA value."""
    if raw_dtype is torch.float8_e4m3fn:
        return f"_cute_e4m3x8_to_f32x8({loaded_expr})"
    if raw_dtype is torch.int8 and mma_dtype is torch.bfloat16:
        return f"_cute_i8x8_to_bf16x8({loaded_expr})"
    if raw_dtype is torch.bool:
        return f"({loaded_expr} != cutlass.Uint8(0))"
    return loaded_expr


def _final_convert_to_mma(
    expr: str,
    actual_dtype: torch.dtype,
    mma_dtype: torch.dtype,
    *,
    is_tensor: bool = True,
) -> str:
    if actual_dtype is mma_dtype:
        return expr
    if actual_dtype is torch.float32 and mma_dtype is torch.bfloat16 and is_tensor:
        return f"_cute_f32x8_to_bf16x8({expr})"
    dt = dtype_str(mma_dtype)
    return f"{expr}.to({dt})" if is_tensor else f"{dt}({expr})"


def _find_first_2d_load(
    root: Node,
    *,
    env: CompileEnvironment,
    graphs: Sequence[GraphInfo],
    mn_block_id: int,
    k_block_id: int,
    batch_block_ids: tuple[int, ...],
    mn_size: int,
    k_size: int,
    k_stride_factor: int,
) -> Prologue2DLeaf | None:
    """DFS to locate the first valid 2-D primary load leaf in ``root``."""
    seen: set[Node] = set()
    stack: list[Node] = [root]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.op == "call_function" and n.target is memory_ops.load:
            leaf = _classify_load_leaf(
                n,
                env=env,
                graphs=graphs,
                mn_block_id=mn_block_id,
                k_block_id=k_block_id,
                batch_block_ids=batch_block_ids,
                mn_size=mn_size,
                k_size=k_size,
                k_stride_factor=k_stride_factor,
            )
            if (
                isinstance(leaf, Prologue2DLeaf)
                and leaf.raw_dtype in _PRIMARY_2D_DTYPES
            ):
                return leaf
            continue
        if n.op != "call_function":
            continue
        for a in reversed(n.args):
            if isinstance(a, Node):
                stack.append(a)
        for v in reversed(list(n.kwargs.values())):
            if isinstance(v, Node):
                stack.append(v)
    return None


def _match_row_gather_load(
    load_node: Node,
    *,
    env: CompileEnvironment,
    graphs: Sequence[GraphInfo],
    loop_info: ForLoopGraphInfo | None,
    mn_block_id: int,
    k_block_id: int,
    mn_size: int,
    k_size: int,
    mma_dtype: torch.dtype,
    k_loop_graph: torch.fx.Graph,
) -> tuple[RowGatherSpec, list[Node], list[Node]] | None:
    """Match an unmasked K-major 16B-aligned BF16/FP16 2-D row-gather load
    ``x[idx[tile_mn], tile_k]`` (with ``idx[tile_mn]`` either hoisted outside
    the K-loop or inline inside it)."""
    if (
        not env.settings.static_shapes
        or load_node.op != "call_function"
        or load_node.target is not memory_ops.load
        or load_node.graph is not k_loop_graph
        or len(load_node.args) < 2
        or (len(load_node.args) > 2 and load_node.args[2] is not None)
        or load_node.kwargs.get("extra_mask") is not None
    ):
        return None
    x_src, subscripts = load_node.args[0], load_node.args[1]
    if (
        not isinstance(x_src, Node)
        or not isinstance(subscripts, (list, tuple))
        or len(subscripts) != 2
    ):
        return None
    load_val = load_node.meta.get("val")
    if not isinstance(load_val, torch.Tensor) or load_val.ndim != 2:
        return None
    x_tensor = x_src.meta.get("val")
    if (
        not isinstance(x_tensor, torch.Tensor)
        or x_tensor.ndim != 2
        or x_tensor.dtype != mma_dtype
        or x_tensor.dtype not in _MMA_PROLOGUE_OUT_DTYPES
        or type(x_tensor.size(0)) is not int
        or x_tensor.size(0) <= 0
        or x_tensor.size(1) != k_size
        or type(x_tensor.stride(0)) is not int
        or type(x_tensor.stride(1)) is not int
        or x_tensor.stride(1) != 1
        or x_tensor.stride(0) <= 0
        or not _tensor_is_16b_aligned(env, x_tensor)
    ):
        return None
    k_bids = exact_tile_block_ids(env, [subscripts[1]])
    if k_bids is None or env.canonical_block_id(k_bids[0]) != env.canonical_block_id(
        k_block_id
    ):
        return None
    rows_sub = subscripts[0]
    if not isinstance(rows_sub, Node):
        return None
    extra_k: list[Node] = [load_node]
    extra_outer: list[Node] = []
    cur: Node = rows_sub
    seen: set[Node] = set()
    while cur not in seen:
        seen.add(cur)
        if (
            cur.op == "call_function"
            and cur.target is _tracing_ops._new_var
            and len(cur.args) == 1
            and isinstance(cur.args[0], Node)
        ):
            if cur.graph is k_loop_graph:
                extra_k.append(cur)
            cur = cur.args[0]
            continue
        if cur.op == "placeholder":
            resolved = _resolve_placeholder_to_outer(cur, loop_info, graphs)
            if resolved is None:
                return None
            cur = resolved[0]
            continue
        break
    if (
        cur.op != "call_function"
        or cur.target is not memory_ops.load
        or len(cur.args) < 2
        or (len(cur.args) > 2 and cur.args[2] is not None)
        or cur.kwargs.get("extra_mask") is not None
    ):
        return None
    idx_load_val = cur.meta.get("val")
    if not isinstance(idx_load_val, torch.Tensor) or idx_load_val.ndim != 1:
        return None
    idx_src, idx_subs = cur.args[0], cur.args[1]
    if (
        not isinstance(idx_src, Node)
        or not isinstance(idx_subs, (list, tuple))
        or len(idx_subs) != 1
    ):
        return None
    m_bids = exact_tile_block_ids(env, idx_subs)
    if (
        m_bids is None
        or env.canonical_block_id(m_bids[0]) != env.canonical_block_id(mn_block_id)
        or env.canonical_block_id(m_bids[0]) == env.canonical_block_id(k_block_id)
    ):
        return None
    idx_tensor = idx_src.meta.get("val")
    if (
        not isinstance(idx_tensor, torch.Tensor)
        or idx_tensor.ndim != 1
        or idx_tensor.dtype not in (torch.int32, torch.int64)
        or type(idx_tensor.size(0)) is not int
        or idx_tensor.size(0) < mn_size
        or type(idx_tensor.stride(0)) is not int
        or idx_tensor.stride(0) < 0
    ):
        return None
    if not host_load_is_readonly(
        load_node, env, graphs, allow_unbound=True
    ) or not host_load_is_readonly(cur, env, graphs, allow_unbound=True):
        return None
    if cur.graph is k_loop_graph:
        extra_k.append(cur)
    else:
        extra_outer.append(cur)
    spec = RowGatherSpec(
        x_load_node=load_node,
        x_host_node=x_src,
        idx_host_node=idx_src,
        mn_src_size=int(x_tensor.size(0)),
        x_stride0=int(x_tensor.stride(0)),
        idx_stride0=int(idx_tensor.stride(0)),
        x_dtype=x_tensor.dtype,
        identity_only=False,
    )
    return spec, extra_k, extra_outer


def _find_first_row_gather_load(
    root: Node,
    *,
    env: CompileEnvironment,
    graphs: Sequence[GraphInfo],
    loop_info: ForLoopGraphInfo | None,
    mn_block_id: int,
    k_block_id: int,
    mn_size: int,
    k_size: int,
    mma_dtype: torch.dtype,
    k_loop_graph: torch.fx.Graph,
) -> tuple[RowGatherSpec, list[Node], list[Node]] | None:
    """DFS inside ``k_loop_graph`` for the first valid row-gather load."""
    seen: set[Node] = set()
    stack: list[Node] = [root]
    while stack:
        n = stack.pop()
        if n in seen or n.graph is not k_loop_graph:
            continue
        seen.add(n)
        if n.op == "call_function" and n.target is memory_ops.load:
            matched = _match_row_gather_load(
                n,
                env=env,
                graphs=graphs,
                loop_info=loop_info,
                mn_block_id=mn_block_id,
                k_block_id=k_block_id,
                mn_size=mn_size,
                k_size=k_size,
                mma_dtype=mma_dtype,
                k_loop_graph=k_loop_graph,
            )
            if matched is not None:
                return matched
            continue
        if n.op != "call_function":
            continue
        for a in reversed(n.args):
            if isinstance(a, Node):
                stack.append(a)
        for v in reversed(list(n.kwargs.values())):
            if isinstance(v, Node):
                stack.append(v)
    return None


def _row_gather_primary_leaf(spec: RowGatherSpec) -> Prologue2DLeaf:
    x_tensor = spec.x_host_node.meta["val"]
    assert isinstance(x_tensor, torch.Tensor)
    return Prologue2DLeaf(
        load_node=spec.x_load_node,
        tensor=x_tensor,
        tensor_name=spec.x_host_node.name,
        raw_dtype=spec.x_dtype,
        raw_major="k",
        shape_mn_first=True,
        is_batched=False,
        batch_block_ids=(),
        batch_sizes=(),
        batch_dim_indices=(),
        mode="sw128",
        k_stride_factor=1,
    )


def _verify_no_escaping_users(
    root_node: Node,
    owned_nodes: frozenset[Node],
    mma_node: Node,
) -> bool:
    """Return True when no intermediate owned node escapes ``mma_node``."""
    return not _collect_escaping_inner_users(root_node, owned_nodes, mma_node)


def _match_prologue_side_store(
    if_node: Node,
    *,
    expected_vals: set[Node],
    raw_tensor_name: str,
    mn_block_id: int,
    k_block_id: int,
    mn_size: int,
    k_size: int,
    mma_dtype: torch.dtype,
    graphs: Sequence[GraphInfo],
    env: CompileEnvironment,
) -> PrologueSideStore | None:
    """Match ``if tile_other.begin == 0: dst[tile_mn, tile_k] = wt`` inside a
    K-loop operand prologue."""
    if (
        if_node.op != "call_function"
        or if_node.target is not _tracing_ops._if
        or len(if_node.args) != 5
    ):
        return None
    cond_node, if_gid, else_gid, true_args, false_args = if_node.args
    graph_by_id = {g.graph_id: g for g in graphs}
    if (
        not isinstance(cond_node, Node)
        or not isinstance(if_gid, int)
        or not isinstance(else_gid, int)
        or not isinstance(true_args, (list, tuple))
        or len(true_args) != 1
        or true_args[0] not in expected_vals
        or (isinstance(false_args, (list, tuple)) and len(false_args) != 0)
        or if_gid not in graph_by_id
        or else_gid not in graph_by_id
    ):
        return None
    # Condition must be ``tile_begin(other_tile) == 0``.
    if cond_node.op != "call_function" or cond_node.target is not operator.eq:
        return None
    if len(cond_node.args) != 2:
        return None
    c_lhs, c_rhs = cond_node.args
    if c_rhs == 0 and isinstance(c_lhs, Node):
        tb_node = c_lhs
    elif c_lhs == 0 and isinstance(c_rhs, Node):
        tb_node = c_rhs
    else:
        return None
    other_bid = _tile_begin_block_id_of(tb_node, env)
    if other_bid is None or not isinstance(tb_node.args[0], Node):
        return None
    other_sym_node = tb_node.args[0]
    other_bid = env.canonical_block_id(other_bid)
    if other_bid in (
        env.canonical_block_id(mn_block_id),
        env.canonical_block_id(k_block_id),
    ):
        return None

    # Else graph must be empty (no side effects).
    else_g = graph_by_id[else_gid].graph
    if any(n.op not in ("placeholder", "output") for n in else_g.nodes):
        return None

    # If graph must contain only one unmasked store of the passed value into a
    # distinct contiguous 2-D host tensor matching (mn_size, k_size, mma_dtype).
    if_g = graph_by_id[if_gid].graph
    placeholders = [n for n in if_g.nodes if n.op == "placeholder"]
    if len(placeholders) != 1:
        return None
    arg0 = placeholders[0]
    stores: list[Node] = []
    for n in if_g.nodes:
        if n.op in ("placeholder", "output"):
            continue
        if n.op != "call_function":
            return None
        if n.target is memory_ops.store:
            stores.append(n)
        elif n.target not in (
            _tracing_ops._new_var,
            _tracing_ops._host_tensor,
            torch.ops.aten.sym_size.int,
        ):
            return None
    if len(stores) != 1:
        return None
    st = stores[0]
    if len(st.args) < 3 or (len(st.args) >= 4 and st.args[3] is not None):
        return None
    dst_node, idx_list, val_node = st.args[0], st.args[1], st.args[2]
    if not isinstance(dst_node, Node) or not isinstance(val_node, Node):
        return None
    cur_v = val_node
    while cur_v.op == "call_function" and cur_v.target is _tracing_ops._new_var:
        if not cur_v.args or not isinstance(cur_v.args[0], Node):
            return None
        cur_v = cur_v.args[0]
    if cur_v is not arg0:
        return None
    if (
        dst_node.op != "call_function"
        or dst_node.target is not _tracing_ops._host_tensor
        or not dst_node.args
        or not isinstance(dst_node.args[0], str)
    ):
        return None
    dst_name = dst_node.args[0]
    dst_tensor = dst_node.meta.get("val")
    if (
        not isinstance(dst_tensor, torch.Tensor)
        or dst_tensor.ndim != 2
        or not dst_tensor.is_contiguous()
        or dst_tensor.dtype != mma_dtype
        or tuple(dst_tensor.shape) != (mn_size, k_size)
        or dst_name == raw_tensor_name
    ):
        return None
    if not isinstance(idx_list, (list, tuple)) or len(idx_list) != 2:
        return None
    b0 = (
        env.resolve_block_id(idx_list[0].meta.get("val"))
        if isinstance(idx_list[0], Node)
        else None
    )
    b1 = (
        env.resolve_block_id(idx_list[1].meta.get("val"))
        if isinstance(idx_list[1], Node)
        else None
    )
    if (
        b0 is None
        or b1 is None
        or env.canonical_block_id(b0) != env.canonical_block_id(mn_block_id)
        or env.canonical_block_id(b1) != env.canonical_block_id(k_block_id)
    ):
        return None
    cond_nodes = {if_node, cond_node, tb_node}
    if all(u in cond_nodes for u in other_sym_node.users):
        cond_nodes.add(other_sym_node)
    return PrologueSideStore(
        if_node=if_node,
        if_graph_id=if_gid,
        else_graph_id=else_gid,
        condition_nodes=frozenset(cond_nodes),
        dst_tensor=dst_tensor,
        dst_tensor_name=dst_name,
        other_mn_block_id=other_bid,
    )


def _tensor_is_4b_aligned(env: CompileEnvironment, tensor: torch.Tensor) -> bool:
    """Whether ``tensor``'s base pointer and non-unit strides are 4-byte aligned.

    Uses the cache-key-backed alignment specialization when available (codegen),
    falling back during bind-time search-surface registration (before
    ``BoundKernel`` snapshots ``bound_runtime_input_specialization_results``) to
    the active concrete example tensor's ``data_ptr() % 4 == 0`` check, matching
    ``_tensor_is_16b_aligned``.
    """
    if not env.tensor_placement_is_known(tensor):
        return False
    itemsize = tensor.dtype.itemsize
    for size, stride in zip(tensor.size(), tensor.stride(), strict=True):
        if size <= 1:
            continue
        if type(stride) is not int:
            return False
        if stride != 1 and (stride * itemsize) % 4 != 0:
            return False
    if tensor_has_specialized_base_alignment(env, tensor, 4):
        return True
    if not env.bound_runtime_input_specialization_results:
        rt = env.runtime_value_for_tensor(tensor)
        if isinstance(rt, torch.Tensor) and not isinstance(rt, FakeTensor):
            return (rt.data_ptr() % 4) == 0
    return False


def _enclosing_k_loop_call_node(
    loop_info: ForLoopGraphInfo | None,
    graphs: Sequence[GraphInfo] | None,
) -> Node | None:
    """Return the outer-graph ``_for_loop`` call node invoking ``loop_info``."""
    if loop_info is None or graphs is None:
        return None
    for g in graphs:
        for n in g.graph.nodes:
            if (
                n.op == "call_function"
                and n.target is _tracing_ops._for_loop
                and n.args
                and n.args[0] == loop_info.graph_id
            ):
                return n
    return None


def _collect_escaping_inner_users(
    root_node: Node,
    owned_nodes: frozenset[Node],
    mma_node: Node,
) -> frozenset[Node]:
    """Return every inner-graph user of an owned node (including ``root_node``)
    outside ``owned_nodes`` and ``mma_node``."""
    allowed = owned_nodes | {root_node, mma_node}
    escaping: set[Node] = set()
    for n in owned_nodes | {root_node}:
        for user in n.users:
            if user not in allowed:
                escaping.add(user)
    return frozenset(escaping)


def tma_shifted_spec_for_shape(
    m_size: int,
    n_size: int,
    k_size: int,
    *,
    stride0: int,
    base_ptr_mod16: int,
    plain_row_major_tma_output: bool,
) -> TmaShiftedSpec | None:
    """Match a 16-bit A row that TMA can read from an aligned start.

    The host copy and the device prologue must agree on admission. The
    device matcher only considers static matrices with all axes at
    least 64. A shifted row can use clipped output tiles. Packing several
    odd-stride rows into one TMA row still needs whole tiles.
    """
    if min(m_size, n_size, k_size) < 64 or stride0 < k_size:
        return None
    if (stride0 * 2) % 16 == 0 and base_ptr_mod16 != 0 and base_ptr_mod16 % 2 == 0:
        return TmaShiftedSpec(
            row_group=1,
            k_extent=k_size,
            base_shift=base_ptr_mod16 // 2,
        )
    if (
        stride0 == k_size
        and (stride0 * 2) % 16 != 0
        and base_ptr_mod16 == 0
        and n_size % 256 == 0
        and plain_row_major_tma_output
    ):
        g = 8 // math.gcd(k_size, 8)
        if g > 1 and m_size % (g * 256) == 0:
            return TmaShiftedSpec(
                row_group=g,
                k_extent=k_size,
                base_shift=0,
            )
    return None


def match_tma_shifted_prologue(
    *,
    load_node: Node,
    terminal_node: Node,
    mma_node: Node,
    tensor: torch.Tensor,
    tensor_name: str,
    mma_dtype: torch.dtype,
    mn_block_id: int,
    k_block_id: int,
    mn_size: int,
    k_size: int,
    n_size: int,
    b_is_n_major: bool = False,
    base_ptr_mod16: int | None = None,
    plain_row_major_tma_output: bool = False,
) -> OperandPrologueMatch | None:
    """Build an ``OperandPrologueMatch`` (``raw_mode="tma_shifted"``) for an
    unaligned 2-D K-major 16-bit operand-A tensor beside an N-major TMA-aligned
    operand B when :func:`tma_shifted_spec_for_shape` admits the problem shape.

    Returns ``None`` when shift migration does not apply (including unknown
    ``base_ptr_mod16``, non-contiguous odd stride, K-major B, or shapes without
    a planned default ``tma_shifted`` seed) so those shapes keep their existing
    staging or lowering path.
    """
    if (
        not b_is_n_major
        or base_ptr_mod16 is None
        or tensor.ndim != 2
        or mma_dtype not in _MMA_PROLOGUE_OUT_DTYPES
        or tensor.dtype is not mma_dtype
        or tensor.stride(1) != 1
        or type(tensor.stride(0)) is not int
    ):
        return None
    tma_shifted_spec = tma_shifted_spec_for_shape(
        mn_size,
        n_size,
        k_size,
        stride0=int(tensor.stride(0)),
        base_ptr_mod16=base_ptr_mod16,
        plain_row_major_tma_output=plain_row_major_tma_output,
    )
    if tma_shifted_spec is None:
        return None
    owned: set[Node] = {load_node}
    cur = terminal_node
    while cur is not load_node and cur.op == "call_function":
        owned.add(cur)
        if cur.args and isinstance(cur.args[0], Node):
            cur = cur.args[0]
        else:
            break
    if cur is not load_node:
        return None
    if not _verify_no_escaping_users(terminal_node, frozenset(owned), mma_node):
        return None
    primary = Prologue2DLeaf(
        load_node=load_node,
        tensor=tensor,
        tensor_name=tensor_name,
        raw_dtype=mma_dtype,
        raw_major="k",
        shape_mn_first=True,
        is_batched=False,
        batch_block_ids=(),
        batch_sizes=(),
        batch_dim_indices=(),
        mode="sw128",
        k_stride_factor=1,
    )
    return OperandPrologueMatch(
        side="A",
        root_node=terminal_node,
        dag_root=load_node,
        mma_dtype=mma_dtype,
        raw_mode="tma_shifted",
        primary_2d=primary,
        side_2d=(),
        mn_vecs=(),
        k_vecs=(),
        group_vecs=(),
        scalars=(),
        dag=None,
        hoisted_mn_dag=None,
        hoisted_mn_bindings=(),
        nibble_unpack=None,
        fixed_k_block_size=None,
        owned_inner_nodes=frozenset(owned),
        owned_outer_nodes=frozenset(),
        mn_block_id=mn_block_id,
        k_block_id=k_block_id,
        mn_size=mn_size,
        k_size=k_size,
        batch_block_ids=(),
        batch_sizes=(),
        tma_shifted=tma_shifted_spec,
        primary_tma_aligned=False,
    )


def match_operand_prologue(
    operand_node: Node,
    *,
    side: PrologueSide,
    mma_node: Node,
    mn_block_id: int,
    k_block_id: int,
    mn_size: int,
    k_size: int,
    batch_block_ids: tuple[int, ...] = (),
    batch_sizes: tuple[int, ...] = (),
    k_stride_factor: int = 1,
    loop_info: ForLoopGraphInfo | None = None,
    device_ir: DeviceIR | None = None,
    graphs: Sequence[GraphInfo] | None = None,
) -> OperandPrologueMatch | None:
    """Attempt to match ``operand_node`` (LHS when ``side="A"``, RHS when
    ``side="B"``) as a fused ``tcgen05`` operand prologue lowered through
    :func:`.pointwise_epilogue.lower_fx_dag_to_tensorssa`.

    Returns ``None`` on plain loads (handled by standard TMA) or any
    unsupported operation/layout.
    """
    env = CompileEnvironment.current()
    val = operand_node.meta.get("val")
    if not isinstance(val, torch.Tensor) or val.dtype not in _MMA_PROLOGUE_OUT_DTYPES:
        return None
    mma_dtype = val.dtype

    search_graphs: Sequence[GraphInfo] = (
        graphs
        if graphs is not None
        else (device_ir.graphs if device_ir is not None else ())
    )
    graphs = search_graphs
    k_loop_graph = loop_info.graph if loop_info is not None else operand_node.graph

    # Peel terminal 2-D transpose & _mask_to.
    inner, was_transposed = _peel_transpose_2d(operand_node)
    # Plain direct load: standard TMA handles ordinary loads, while an unmasked
    # 2-D row-gather ``x[idx[tile_mn], tile_k]`` is lowered via cp.async warps.
    if inner.op == "call_function" and inner.target is memory_ops.load:
        if batch_block_ids or k_stride_factor != 1:
            return None
        if (side == "A" and was_transposed) or (side == "B" and not was_transposed):
            return None
        direct_rg = _match_row_gather_load(
            inner,
            env=env,
            graphs=graphs,
            loop_info=loop_info,
            mn_block_id=mn_block_id,
            k_block_id=k_block_id,
            mn_size=mn_size,
            k_size=k_size,
            mma_dtype=mma_dtype,
            k_loop_graph=k_loop_graph,
        )
        if direct_rg is None:
            return None
        rg_spec, rg_extra_k, rg_extra_outer = direct_rg
        rg_spec = dataclasses.replace(rg_spec, identity_only=True)
        fixed_raw = _fixed_block_size_of(env, k_block_id)
        if fixed_raw is not None and fixed_raw not in _GROUP_K_SIZES:
            return None
        if fixed_raw is None and (k_size < 64 or k_size % 64 != 0):
            return None
        owned_inner_rg: set[Node] = set(rg_extra_k)
        cur_rg = operand_node
        while cur_rg is not inner and cur_rg.op == "call_function":
            owned_inner_rg.add(cur_rg)
            if cur_rg.args and isinstance(cur_rg.args[0], Node):
                cur_rg = cur_rg.args[0]
            else:
                break
        if not _verify_no_escaping_users(
            operand_node, frozenset(owned_inner_rg), mma_node
        ):
            return None
        enclosing_loop_call = _enclosing_k_loop_call_node(loop_info, graphs)
        owned_outer_rg: set[Node] = (
            {
                on
                for on in rg_extra_outer
                if not any(
                    u not in rg_extra_outer and u is not enclosing_loop_call
                    for u in on.users
                )
            }
            if enclosing_loop_call is not None
            else set()
        )
        return OperandPrologueMatch(
            side=side,
            root_node=operand_node,
            dag_root=inner,
            mma_dtype=mma_dtype,
            raw_mode="row_gather",
            primary_2d=_row_gather_primary_leaf(rg_spec),
            side_2d=(),
            mn_vecs=(),
            k_vecs=(),
            group_vecs=(),
            scalars=(),
            dag=None,
            hoisted_mn_dag=None,
            hoisted_mn_bindings=(),
            nibble_unpack=None,
            fixed_k_block_size=fixed_raw,
            owned_inner_nodes=frozenset(owned_inner_rg),
            owned_outer_nodes=frozenset(owned_outer_rg),
            mn_block_id=mn_block_id,
            k_block_id=k_block_id,
            mn_size=mn_size,
            k_size=k_size,
            batch_block_ids=(),
            batch_sizes=(),
            row_gather=rg_spec,
            primary_tma_aligned=False,
        )

    # Check optional packed 4-bit nibble unpack (stack([lo, hi], dim=1/2).reshape).
    nibble_tuple = (
        _match_nibble_unpack_root(inner, k_block_id, mn_block_id, env)
        if k_stride_factor == 2
        else None
    )
    if k_stride_factor == 2 and nibble_tuple is None:
        return None

    if nibble_tuple is not None:
        lo_root, hi_root, lo_nib, hi_nib, packed_load = nibble_tuple
        dag_root_full = lo_root
    else:
        lo_root = hi_root = lo_nib = hi_nib = packed_load = None
        dag_root_full = inner

    # Peel optional terminal ``fp32 -> mma_dtype`` cast so we lower with packed
    # ``_cute_f32x8_to_bf16x8`` instead of round-tripping bf16 -> f32 -> bf16.
    dag_root = dag_root_full
    unwrapped_cast = _strip_cast(dag_root, mma_dtype)
    if unwrapped_cast is not None:
        uval = unwrapped_cast.meta.get("val")
        if isinstance(uval, torch.Tensor) and uval.dtype in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
            torch.int8,
            torch.float8_e4m3fn,
        ):
            dag_root = unwrapped_cast

    # Locate primary 2-D load (checking 2-D row-gather before plain 2-D loads
    # so composed gather + side-2D DAGs always make the gather the primary).
    rg_spec_opt: RowGatherSpec | None = None
    rg_extra_k_nodes: list[Node] = []
    rg_extra_outer_nodes: list[Node] = []
    if packed_load is not None:
        prim_leaf = _classify_load_leaf(
            packed_load,
            env=env,
            graphs=graphs,
            mn_block_id=mn_block_id,
            k_block_id=k_block_id,
            batch_block_ids=batch_block_ids,
            mn_size=mn_size,
            k_size=k_size,
            k_stride_factor=2,
        )
        if not isinstance(prim_leaf, Prologue2DLeaf) or prim_leaf.raw_major != "k":
            return None
        primary = prim_leaf
    else:
        found_rg = (
            _find_first_row_gather_load(
                dag_root,
                env=env,
                graphs=graphs,
                loop_info=loop_info,
                mn_block_id=mn_block_id,
                k_block_id=k_block_id,
                mn_size=mn_size,
                k_size=k_size,
                mma_dtype=mma_dtype,
                k_loop_graph=k_loop_graph,
            )
            if not batch_block_ids and k_stride_factor == 1
            else None
        )
        if found_rg is not None:
            rg_spec_opt, rg_extra_k_nodes, rg_extra_outer_nodes = found_rg
            primary = _row_gather_primary_leaf(rg_spec_opt)
        else:
            primary_opt = _find_first_2d_load(
                dag_root,
                env=env,
                graphs=graphs,
                mn_block_id=mn_block_id,
                k_block_id=k_block_id,
                batch_block_ids=batch_block_ids,
                mn_size=mn_size,
                k_size=k_size,
                k_stride_factor=1,
            )
            if primary_opt is None or primary_opt.raw_dtype not in _PRIMARY_2D_DTYPES:
                return None
            primary = primary_opt

    if batch_block_ids and not primary.is_batched:
        return None

    # Check primary orientation vs transpose consistency.
    if side == "A":
        # Logical A is [M, K]; if raw shape is [K, M] it must be transposed.
        if primary.shape_mn_first == was_transposed:
            return None
    else:
        # Logical B is [K, N]; if raw shape is [N, K] it must be transposed.
        if primary.shape_mn_first != was_transposed:
            return None

    if rg_spec_opt is not None:
        raw_mode: PrologueRawMode = "row_gather"
    else:
        raw_mode = _select_raw_mode(
            env,
            primary,
            mma_dtype,
            nibble_tuple is not None,
            side=side,
            is_batched=bool(batch_block_ids),
            mn_size=mn_size,
        )
        if (
            nibble_tuple is not None
            and raw_mode == "ldg"
            and not _tensor_is_4b_aligned(env, primary.tensor)
        ):
            return None
        primary = dataclasses.replace(
            primary,
            mode=(
                "sw128"
                if raw_mode == "inplace"
                else ("compact_tma" if raw_mode == "compact_tma" else "ldg")
            ),
        )

    # Collect all leaves reachable from dag_root (and outer-graph hoisted MN DAGs).
    side_2d: list[Prologue2DLeaf] = []
    mn_vecs: list[PrologueVecLeaf] = []
    k_vecs: list[PrologueVecLeaf] = []
    group_vecs: list[GroupScaleLeaf] = []
    scalars: list[Node] = []
    leaf_specs: dict[Node, PointwiseInputSpec] = {}
    hoisted_mn_specs: dict[Node, PointwiseInputSpec] = {}
    hoisted_mn_roots: list[tuple[Node, Node]] = []  # (inner_leaf, outer_root)
    owned_inner: set[Node] = set(rg_extra_k_nodes)
    owned_outer: set[Node] = set(rg_extra_outer_nodes)

    if nibble_tuple is not None:
        assert lo_nib is not None and hi_nib is not None and packed_load is not None
        # Bind nibble leaf as TensorSSA(uint8); fast PTX paths override emission.
        leaf_specs[lo_nib] = PointwiseInputSpec(
            name=lo_nib.name,
            fx_dtype=torch.uint8,
            actual_dtype=torch.uint8,
            is_tensor=True,
            operand_index=None,
        )
        owned_inner.add(packed_load)
        owned_inner.add(lo_nib)
        owned_inner.add(hi_nib)
        # Collect hi-branch + stack/reshape nodes into owned_inner (without
        # walking ``inner.args[1]`` shape SymInts shared with the other operand).
        assert hi_root is not None
        owned_inner.add(inner)
        if inner.args and isinstance(inner.args[0], Node):
            owned_inner.add(inner.args[0])
        hi_stack = [hi_root]
        while hi_stack:
            hn = hi_stack.pop()
            if hn in owned_inner:
                continue
            owned_inner.add(hn)
            if hn.op == "call_function" and hn.target is not memory_ops.load:
                for a in hn.args:
                    if isinstance(a, Node):
                        hi_stack.append(a)
                    elif isinstance(a, (list, tuple)):
                        for it in a:
                            if isinstance(it, Node):
                                hi_stack.append(it)
    else:
        loaded_dt = _loaded_ssa_dtype(primary.raw_dtype, mma_dtype)
        leaf_specs[primary.load_node] = PointwiseInputSpec(
            name=primary.load_node.name,
            fx_dtype=primary.raw_dtype,
            actual_dtype=loaded_dt,
            is_tensor=True,
            operand_index=None,
        )
        owned_inner.add(primary.load_node)

    def _register_mn_vec(leaf: PrologueVecLeaf) -> PointwiseInputSpec:
        if leaf.load_node not in {m.load_node for m in mn_vecs}:
            mn_vecs.append(leaf)
        return PointwiseInputSpec(
            name=leaf.load_node.name,
            fx_dtype=leaf.dtype,
            actual_dtype=leaf.dtype,
            is_tensor=False,
            operand_index=None,
        )

    def _register_symnode_scalar(
        snode: Node, target_specs: dict[Node, PointwiseInputSpec]
    ) -> bool:
        sval = snode.meta.get("val")
        if isinstance(sval, (float, torch.SymFloat)):
            if snode not in scalars:
                scalars.append(snode)
            target_specs[snode] = PointwiseInputSpec(
                name=snode.name,
                fx_dtype=torch.float32,
                actual_dtype=torch.float32,
                is_tensor=False,
                operand_index=None,
            )
            return True
        if isinstance(sval, (int, torch.SymInt)) and not isinstance(sval, bool):
            # Compile-time integer constants stay unfolded so
            # ``lower_fx_dag_to_tensorssa`` preserves ``constant_value`` (and
            # enforces int32 bounds).
            if isinstance(sval, int):
                return True
            sexpr = sval.node.expr
            if isinstance(sexpr, sympy.Integer):
                return True
            if env.get_block_id(sval) is not None:
                return False
            # Runtime integer arguments are Int64 in CuTe; decline fusion unless
            # a signed 32-bit range is proven so lowering to cutlass.Int32 never
            # truncates values outside [-2**31, 2**31 - 1].
            if not isinstance(sexpr, sympy.Symbol):
                return False
            vr = env.shape_env.var_to_range.get(sexpr)
            if vr is None or not (
                isinstance(vr.lower, (int, sympy.Integer))
                and isinstance(vr.upper, (int, sympy.Integer))
                and int(vr.lower) >= -(1 << 31)
                and int(vr.upper) <= (1 << 31) - 1
            ):
                return False
            if snode not in scalars:
                scalars.append(snode)
            target_specs[snode] = PointwiseInputSpec(
                name=snode.name,
                fx_dtype=torch.int32,
                actual_dtype=torch.int32,
                is_tensor=False,
                operand_index=None,
            )
            return True
        return False

    def _collect_outer_mn(outer_node: Node) -> bool:
        """Walk an outer-graph expression verifying it depends only on MN-vec
        loads and scalars/constants."""
        if outer_node in hoisted_mn_specs:
            return True
        if outer_node.op != "call_function":
            return False
        if outer_node.target is memory_ops.load:
            leaf = _classify_load_leaf(
                outer_node,
                env=env,
                graphs=graphs,
                mn_block_id=mn_block_id,
                k_block_id=k_block_id,
                batch_block_ids=batch_block_ids,
                mn_size=mn_size,
                k_size=k_size,
                k_stride_factor=k_stride_factor,
            )
            if not isinstance(leaf, PrologueVecLeaf) or leaf.axis != "mn":
                return False
            hoisted_mn_specs[outer_node] = _register_mn_vec(leaf)
            owned_outer.add(outer_node)
            return True
        if outer_node.target is _tracing_ops._get_symnode:
            if not _register_symnode_scalar(outer_node, hoisted_mn_specs):
                return False
            owned_outer.add(outer_node)
            return True
        owned_outer.add(outer_node)
        for a in outer_node.args:
            if isinstance(a, Node) and not _collect_outer_mn(a):
                return False
        for v in outer_node.kwargs.values():
            if isinstance(v, Node) and not _collect_outer_mn(v):
                return False
        return True

    visited: set[Node] = set()

    def _collect_inner(n: Node) -> bool:
        if n in leaf_specs:
            owned_inner.add(n)
            return True
        if n in visited:
            return True
        visited.add(n)
        # Resolve K-loop invariant placeholders back to outer graph (e.g. sc, rcp, mx).
        resolved = _resolve_placeholder_to_outer(n, loop_info, search_graphs)
        if resolved is not None:
            outer_node, _ = resolved
            oval = outer_node.meta.get("val")
            if outer_node.op == "placeholder" and isinstance(oval, (int, float, bool)):
                sdt = (
                    torch.bool
                    if isinstance(oval, bool)
                    else (torch.int32 if type(oval) is int else torch.float32)
                )
                if n not in scalars:
                    scalars.append(n)
                leaf_specs[n] = PointwiseInputSpec(
                    name=outer_node.name,
                    fx_dtype=sdt,
                    actual_dtype=sdt,
                    is_tensor=False,
                    operand_index=None,
                )
                return True
            if not _collect_outer_mn(outer_node):
                return False
            if not isinstance(oval, torch.Tensor) or not is_tensorssa_dtype(oval.dtype):
                return False
            hoisted_mn_roots.append((n, outer_node))
            actual_dt = (
                torch.float32
                if (
                    outer_node.target is not memory_ops.load
                    and oval.dtype in (torch.bfloat16, torch.float16)
                )
                else oval.dtype
            )
            leaf_specs[n] = PointwiseInputSpec(
                name=n.name,
                fx_dtype=oval.dtype,
                actual_dtype=actual_dt,
                is_tensor=False,
                operand_index=None,
            )
            return True
        if n.op != "call_function":
            return False

        tgt = n.target
        if tgt is memory_ops.load:
            leaf = _classify_load_leaf(
                n,
                env=env,
                graphs=graphs,
                mn_block_id=mn_block_id,
                k_block_id=k_block_id,
                batch_block_ids=batch_block_ids,
                mn_size=mn_size,
                k_size=k_size,
                k_stride_factor=k_stride_factor,
            )
            if leaf is None:
                return False
            owned_inner.add(n)
            if isinstance(leaf, Prologue2DLeaf):
                if (
                    nibble_tuple is not None
                    or leaf.raw_dtype not in _SIDE_2D_DTYPES
                    or len(side_2d) >= _MAX_SIDE_2D
                    or leaf.shape_mn_first != primary.shape_mn_first
                    or leaf.raw_major != primary.raw_major
                    or leaf.is_batched != primary.is_batched
                ):
                    return False
                smode = _select_side_mode(
                    env, leaf, raw_mode, primary.raw_major, mma_dtype
                )
                leaf = dataclasses.replace(leaf, mode=smode)
                side_2d.append(leaf)
                leaf_specs[n] = PointwiseInputSpec(
                    name=n.name,
                    fx_dtype=leaf.raw_dtype,
                    actual_dtype=_loaded_ssa_dtype(leaf.raw_dtype, mma_dtype),
                    is_tensor=True,
                    operand_index=None,
                )
                return True
            if isinstance(leaf, GroupScaleLeaf):
                if leaf.load_node not in {g.load_node for g in group_vecs}:
                    group_vecs.append(leaf)
                leaf_specs[n] = PointwiseInputSpec(
                    name=n.name,
                    fx_dtype=leaf.dtype,
                    actual_dtype=leaf.dtype,
                    is_tensor=False,
                    operand_index=None,
                )
                return True
            if leaf.axis == "mn":
                leaf_specs[n] = _register_mn_vec(leaf)
                return True
            # K-vector leaf (loaded as 8-element TensorSSA along K).
            if leaf.load_node not in {k.load_node for k in k_vecs}:
                k_vecs.append(leaf)
            leaf_specs[n] = PointwiseInputSpec(
                name=n.name,
                fx_dtype=leaf.dtype,
                actual_dtype=leaf.dtype,
                is_tensor=True,
                operand_index=None,
            )
            return True

        if tgt is _tracing_ops._get_symnode:
            if not _register_symnode_scalar(n, leaf_specs):
                return False
            owned_inner.add(n)
            return True
        if tgt in (
            torch.ops.aten.scalar_tensor.default,
            torch.ops.aten.full.default,
            torch.ops.aten.full_like.default,
        ):
            fill_idx = 0 if tgt is torch.ops.aten.scalar_tensor.default else 1
            if len(n.args) <= fill_idx or not isinstance(
                n.args[fill_idx], (int, float, bool)
            ):
                return False
            owned_inner.add(n)
            return True

        # Reject non-pointwise / reduction / side-effect ops cleanly.
        if (
            tgt not in _TRANSPARENT_WRAPPERS
            and not _is_transparent_broadcast_subscript(n)
            and tgt is not torch.ops.aten.where.self
            and not isinstance(n.meta.get("lowering"), PointwiseLowering)
            and tgt not in (_gelu_ops._gelu_erf, _gelu_ops._gelu_tanh_approx)
        ):
            return False

        owned_inner.add(n)
        for a in n.args:
            if isinstance(a, Node) and not _collect_inner(a):
                return False
            if isinstance(a, (list, tuple)):
                for it in a:
                    if isinstance(it, Node) and not _collect_inner(it):
                        return False
        for v in n.kwargs.values():
            if isinstance(v, Node) and not _collect_inner(v):
                return False
        return True

    if not _collect_inner(dag_root):
        return None

    # MN-major in-place SW128 (MajorMode.MN) supports pure elementwise and
    # aligned MN-major side-2D DAGs (e.g. wgrad relu_bwd / gelu_bwd); downgrade
    # MN-major DAGs with 1-D/group vectors or LDG side leaves back to
    # compact_tma transpose so their existing path stays intact.
    if (
        raw_mode == "inplace"
        and primary.raw_major == "mn"
        and (mn_vecs or k_vecs or group_vecs or any(lf.mode == "ldg" for lf in side_2d))
    ):
        raw_mode = "compact_tma"
        primary = dataclasses.replace(primary, mode="compact_tma")
        side_2d = [dataclasses.replace(lf, mode="ldg") for lf in side_2d]

    # Include terminal cast + transpose nodes in owned_inner.
    cur_own = operand_node
    while cur_own is not dag_root and cur_own.op == "call_function":
        owned_inner.add(cur_own)
        if cur_own.args and isinstance(cur_own.args[0], Node):
            cur_own = cur_own.args[0]
        else:
            break
    owned_inner.add(dag_root_full)

    escaping_users = _collect_escaping_inner_users(
        operand_node, frozenset(owned_inner), mma_node
    )
    side_store: PrologueSideStore | None = None
    if escaping_users:
        if (
            len(escaping_users) == 1
            and raw_mode == "ldg"
            and not batch_block_ids
            and primary.raw_major == "k"
            and k_stride_factor == 1
            and k_size % 8 == 0
            and graphs is not None
        ):
            (only_esc,) = tuple(escaping_users)
            expected_store_vals = {dag_root_full, operand_node}
            if (
                operand_node.op == "call_function"
                and operand_node.target
                in (torch.ops.aten.permute.default, torch.ops.aten.t.default)
                and operand_node.args
                and isinstance(operand_node.args[0], Node)
            ):
                expected_store_vals.add(operand_node.args[0])
            matched_ss = _match_prologue_side_store(
                only_esc,
                expected_vals=expected_store_vals,
                raw_tensor_name=primary.tensor_name,
                mn_block_id=mn_block_id,
                k_block_id=k_block_id,
                mn_size=mn_size,
                k_size=k_size,
                mma_dtype=mma_dtype,
                graphs=graphs,
                env=env,
            )
            if matched_ss is not None:
                side_store = matched_ss
                owned_inner.update(matched_ss.condition_nodes)
                escaping_users = frozenset()
    if escaping_users:
        from .side_k_reduction import is_side_k_reduction_loop_graph

        if (
            side != "A"
            or any(u.graph is not mma_node.graph for u in escaping_users)
            or not is_side_k_reduction_loop_graph(mma_node.graph)
        ):
            return None

    # Only suppress outer MN nodes that have no consumers outside owned_outer
    # and the enclosing K-loop call (so an MN vector also read by an epilogue
    # or a second loop in the same tile stays materialized in the outer root
    # graph).
    if owned_outer:
        enclosing_loop_call = _enclosing_k_loop_call_node(loop_info, graphs)
        if enclosing_loop_call is None:
            owned_outer = set()
        else:
            suppressible_outer: set[Node] = set(owned_outer)
            changed = True
            while changed:
                changed = False
                for on in list(suppressible_outer):
                    if any(
                        u not in suppressible_outer and u is not enclosing_loop_call
                        for u in on.users
                    ):
                        suppressible_outer.discard(on)
                        changed = True
            owned_outer = suppressible_outer

    # Lower optional hoisted outer MN-only DAG (e.g. rcp = 1.0 / ssum).
    hoisted_mn_dag: LoweredFxDag | None = None
    non_load_hoisted = [
        outer_r
        for _, outer_r in hoisted_mn_roots
        if outer_r.target is not memory_ops.load
    ]
    if non_load_hoisted:
        hoisted_mn_dag = lower_fx_dag_to_tensorssa(
            non_load_hoisted,
            hoisted_mn_specs,
            packed_math=True,
        )
        if hoisted_mn_dag is None:
            return None
        # Refresh actual_dtype for inner leaf placeholders whose outer root was
        # lowered into hoisted_mn_dag.
        for inner_n, outer_r in hoisted_mn_roots:
            if outer_r in hoisted_mn_dag.output_specs:
                ospec = hoisted_mn_dag.output_specs[outer_r]
                leaf_specs[inner_n] = PointwiseInputSpec(
                    name=inner_n.name,
                    fx_dtype=ospec.fx_dtype,
                    actual_dtype=ospec.actual_dtype,
                    is_tensor=False,
                    operand_index=None,
                )

    # Lower main K-loop pointwise DAG directly via lower_fx_dag_to_tensorssa!
    dag_root_val = dag_root.meta.get("val")
    dag_root_is_mma_dt = (
        isinstance(dag_root_val, torch.Tensor) and dag_root_val.dtype is mma_dtype
    )
    dag = lower_fx_dag_to_tensorssa(
        [dag_root],
        leaf_specs,
        packed_math=True,
        elide_root_narrow_roundtrip=dag_root_is_mma_dt,
    )
    if dag is None:
        return None

    # Check fast PTX peepholes (int4 sym8/zp and int8->bf16 identity/scale).
    nibble_spec: NibbleUnpackSpec | None = None
    if nibble_tuple is not None:
        assert lo_nib is not None and hi_nib is not None
        fkind, sc_i, zp_i = _detect_nibble_fast_kind(
            dag_root, lo_nib, group_vecs, mma_dtype
        )
        nibble_spec = NibbleUnpackSpec(
            lo_nibble_node=lo_nib,
            hi_nibble_node=hi_nib,
            fast_kind=fkind,
            scale_group_idx=sc_i,
            zp_group_idx=zp_i,
        )

    fast_i8_id, fast_i8_scale = (
        (False, ("none", -1))
        if nibble_spec is not None
        else _detect_fast_int8_bf16_patterns(
            dag_root, primary, mn_vecs, group_vecs, mma_dtype, hoisted_mn_roots
        )
    )

    fixed_raw = _fixed_block_size_of(env, k_block_id)
    fixed_k_phys = fixed_raw * k_stride_factor if fixed_raw is not None else None
    if k_stride_factor > 1 and fixed_k_phys is None:
        return None
    if fixed_k_phys is not None and fixed_k_phys not in _GROUP_K_SIZES:
        return None
    if fixed_k_phys is None and (k_size < 64 or k_size % 64 != 0):
        return None

    return OperandPrologueMatch(
        side=side,
        root_node=operand_node,
        dag_root=dag_root,
        mma_dtype=mma_dtype,
        raw_mode=raw_mode,
        primary_2d=primary,
        side_2d=tuple(side_2d),
        mn_vecs=tuple(mn_vecs),
        k_vecs=tuple(k_vecs),
        group_vecs=tuple(group_vecs),
        scalars=tuple(scalars),
        dag=dag,
        hoisted_mn_dag=hoisted_mn_dag,
        hoisted_mn_bindings=tuple(hoisted_mn_roots),
        nibble_unpack=nibble_spec,
        fixed_k_block_size=fixed_k_phys,
        owned_inner_nodes=frozenset(owned_inner),
        owned_outer_nodes=frozenset(owned_outer),
        mn_block_id=mn_block_id,
        k_block_id=k_block_id,
        mn_size=mn_size,
        k_size=k_size,
        batch_block_ids=batch_block_ids,
        batch_sizes=batch_sizes,
        fast_int8_identity=fast_i8_id,
        fast_int8_bf16_scale=fast_i8_scale,
        row_gather=rg_spec_opt,
        side_store=side_store,
        primary_tma_aligned=_tensor_is_16b_aligned(env, primary.tensor),
        escaping_inner_users=escaping_users,
    )


def _match_paired_slot_load_pair(
    load0: Node,
    load1: Node,
    *,
    env: CompileEnvironment,
    mn_block_id: int,
    k_block_id: int,
    mn_size: int,
    half_k: int,
    batch_block_ids: tuple[int, ...],
    batch_sizes: tuple[int, ...],
    mma_dtype: torch.dtype,
    require_k_major: bool,
) -> (
    tuple[
        Node,
        torch.Tensor,
        str,
        int,
        int,
        int,
        tuple[int, ...],
        bool,
    ]
    | None
):
    """Verify two ``memory_ops.load`` nodes read slots 0 and 1 along a
    contiguous size-2 axis immediately coupled with ``k_block_id`` on the
    same host tensor.

    Returns ``(host_node, tensor, tensor_name, slot_dim, k_dim, mn_dim,
    ordered_batch_dims, is_k_major)`` or ``None``.
    """
    if (
        load0.op != "call_function"
        or load0.target is not memory_ops.load
        or load1.op != "call_function"
        or load1.target is not memory_ops.load
        or len(load0.args) < 2
        or len(load1.args) < 2
    ):
        return None
    if (
        (len(load0.args) >= 3 and load0.args[2] is not None)
        or (len(load1.args) >= 3 and load1.args[2] is not None)
        or load0.kwargs.get("extra_mask") is not None
        or load1.kwargs.get("extra_mask") is not None
    ):
        return None
    host0 = load0.args[0]
    host1 = load1.args[0]
    if not isinstance(host0, Node) or host0 is not host1:
        return None
    hinfo = _host_tensor_of_load(load0)
    if hinfo is None:
        return None
    tensor, tensor_name = hinfo
    if tensor.dtype is not mma_dtype:
        return None
    expected_ndim = 3 + len(batch_block_ids)
    if tensor.ndim != expected_ndim:
        return None
    idx0 = load0.args[1]
    idx1 = load1.args[1]
    if (
        not isinstance(idx0, (list, tuple))
        or not isinstance(idx1, (list, tuple))
        or len(idx0) != expected_ndim
        or len(idx1) != expected_ndim
    ):
        return None
    slot_dims = [
        d
        for d in range(expected_ndim)
        if type(idx0[d]) is int
        and type(idx1[d]) is int
        and idx0[d] == 0
        and idx1[d] == 1
    ]
    if len(slot_dims) != 1:
        return None
    slot_dim = slot_dims[0]
    for d in range(expected_ndim):
        if d != slot_dim and idx0[d] is not idx1[d]:
            return None
    if type(tensor.shape[slot_dim]) is not int or tensor.shape[slot_dim] != 2:
        return None
    cmn = env.canonical_block_id(mn_block_id)
    ck = env.canonical_block_id(k_block_id)
    cbatch = tuple(env.canonical_block_id(b) for b in batch_block_ids)
    mn_dim = -1
    k_dim = -1
    batch_found: dict[int, int] = {}
    for d in range(expected_ndim):
        if d == slot_dim:
            continue
        sub = idx0[d]
        bid = _block_id_from_node(sub, env)
        if bid is not None and env.canonical_block_id(bid) == cmn:
            if mn_dim != -1:
                return None
            mn_dim = d
            continue
        if bid is not None and env.canonical_block_id(bid) == ck:
            if k_dim != -1:
                return None
            k_dim = d
            continue
        tb = _tile_begin_block_id_of(sub, env)
        if tb is not None and env.canonical_block_id(tb) in cbatch:
            ctb = env.canonical_block_id(tb)
            if ctb in batch_found:
                return None
            batch_found[ctb] = d
            continue
        return None
    if mn_dim == -1 or k_dim == -1 or len(batch_found) != len(batch_block_ids):
        return None
    ordered_batch_dims = tuple(batch_found[cb] for cb in cbatch)
    if (
        type(tensor.shape[mn_dim]) is not int
        or type(tensor.shape[k_dim]) is not int
        or tensor.shape[mn_dim] != mn_size
        or tensor.shape[k_dim] != half_k
    ):
        return None
    for bd, bsz in zip(ordered_batch_dims, batch_sizes, strict=True):
        if type(tensor.shape[bd]) is not int or tensor.shape[bd] != bsz:
            return None
    st_slot = tensor.stride(slot_dim)
    st_k = tensor.stride(k_dim)
    st_mn = tensor.stride(mn_dim)
    if type(st_slot) is not int or type(st_k) is not int or type(st_mn) is not int:
        return None
    if st_slot != half_k * st_k:
        return None
    if st_k == 1:
        is_k_major = True
    elif st_mn == 1 and not require_k_major:
        is_k_major = False
    else:
        return None
    return (
        host0,
        tensor,
        tensor_name,
        slot_dim,
        k_dim,
        mn_dim,
        ordered_batch_dims,
        is_k_major,
    )


def match_paired_k_slot_prologue(
    dot1: Node,
    *,
    mn_block_id: int,
    n_block_id: int,
    k_block_id: int,
    mn_size: int,
    n_size: int,
    half_k: int,
    batch_block_ids: tuple[int, ...] = (),
    batch_sizes: tuple[int, ...] = (),
    loop_info: ForLoopGraphInfo | None = None,
    device_ir: DeviceIR | None = None,
    graphs: Sequence[GraphInfo] | None = None,
) -> OperandPrologueMatch | None:
    """Match a coupled 2-slot K-pair contraction inside a single K loop:

    ``dot0 = addmm(acc_in, a0, b0)``
    ``dot1 = addmm(dot0,   a1, b1)``

    where ``(a0, a1)`` are arbitrary pointwise FX DAGs sharing a paired
    ``(slot 0, slot 1)`` K-major primary load (plus optional shared ``ldg``
    2-D side tables) and ``(b0, b1)`` are paired ``(slot 0, slot 1)`` loads
    from a contiguous ``[2, half_k]`` K axis with ``2 * half_k in {64, 128}``.
    """
    env = CompileEnvironment.current()
    if not env.settings.static_shapes or half_k not in (32, 64):
        return None
    fixed_raw = _fixed_block_size_of(env, k_block_id)
    if fixed_raw is not None and fixed_raw != half_k:
        return None
    if (
        dot1.op != "call_function"
        or dot1.target is not torch.ops.aten.addmm.default
        or len(dot1.args) < 3
    ):
        return None
    dot0 = dot1.args[0]
    a1_node = dot1.args[1]
    b1_node = dot1.args[2]
    if (
        not isinstance(dot0, Node)
        or dot0.op != "call_function"
        or dot0.target is not torch.ops.aten.addmm.default
        or len(dot0.args) < 3
        or dot0.graph is not dot1.graph
        or len(dot0.users) != 1
        or not isinstance(a1_node, Node)
        or not isinstance(b1_node, Node)
    ):
        return None
    a0_node = dot0.args[1]
    b0_node = dot0.args[2]
    if not isinstance(a0_node, Node) or not isinstance(b0_node, Node):
        return None
    v0 = a0_node.meta.get("val")
    v1 = a1_node.meta.get("val")
    if (
        not isinstance(v0, torch.Tensor)
        or not isinstance(v1, torch.Tensor)
        or v0.dtype not in _MMA_PROLOGUE_OUT_DTYPES
        or v1.dtype is not v0.dtype
    ):
        return None
    mma_dtype = v0.dtype
    k_loop_graph = loop_info.graph if loop_info is not None else dot1.graph
    search_graphs: Sequence[GraphInfo] = (
        graphs
        if graphs is not None
        else (device_ir.graphs if device_ir is not None else ())
    )
    # RHS pair: plain loads of slots 0 and 1 (optionally matching 2-D transpose).
    b0_load, b0_t = _peel_transpose_2d(b0_node)
    b1_load, b1_t = _peel_transpose_2d(b1_node)
    if b0_t != b1_t:
        return None
    rhs_pair = _match_paired_slot_load_pair(
        b0_load,
        b1_load,
        env=env,
        mn_block_id=n_block_id,
        k_block_id=k_block_id,
        mn_size=n_size,
        half_k=half_k,
        batch_block_ids=batch_block_ids,
        batch_sizes=batch_sizes,
        mma_dtype=mma_dtype,
        require_k_major=False,
    )
    if rhs_pair is None:
        return None
    (
        rhs_host,
        rhs_tensor,
        _rhs_name,
        rhs_slot_dim,
        rhs_k_dim,
        rhs_n_dim,
        rhs_batch_dims,
        rhs_k_major,
    ) = rhs_pair
    # Check logical (K, N) orientation of b0/b1 matches its shape & transpose.
    b_shape_k_first = rhs_k_dim < rhs_n_dim
    if b0_t != (not b_shape_k_first):
        return None

    # Peel terminal casts/transposes on a0 and a1 (no transpose supported on A).
    a0_inner, a0_t = _peel_transpose_2d(a0_node)
    a1_inner, a1_t = _peel_transpose_2d(a1_node)
    if a0_t or a1_t:
        return None
    a0_root = _strip_cast(a0_inner, mma_dtype) or a0_inner
    a1_root = _strip_cast(a1_inner, mma_dtype) or a1_inner
    if (
        a0_root.op == "call_function"
        and a0_root.target is memory_ops.load
        and a1_root.op == "call_function"
        and a1_root.target is memory_ops.load
    ):
        return None

    # Walk both a0_root and a1_root inside k_loop_graph.
    owned_inner: set[Node] = {dot0, b0_node, b1_node, b0_load, b1_load}
    for term_n, stop_n in (
        (b0_node, b0_load),
        (b1_node, b1_load),
        (a0_node, a0_root),
        (a1_node, a1_root),
    ):
        cur = term_n
        while cur is not stop_n and cur.op == "call_function":
            owned_inner.add(cur)
            if cur.args and isinstance(cur.args[0], Node):
                cur = cur.args[0]
            else:
                break
    loads_in_a: list[Node] = []
    scalars: list[Node] = []
    leaf_specs: dict[Node, PointwiseInputSpec] = {}
    visited: set[Node] = set()

    def _walk_a(n: Node) -> bool:
        if n.graph is not k_loop_graph:
            return False
        if n in visited:
            return True
        visited.add(n)
        resolved = _resolve_placeholder_to_outer(n, loop_info, search_graphs)
        if resolved is not None:
            outer_node, _ = resolved
            oval = outer_node.meta.get("val")
            if outer_node.op == "placeholder" and isinstance(oval, (int, float, bool)):
                sdt = (
                    torch.bool
                    if isinstance(oval, bool)
                    else (torch.int32 if type(oval) is int else torch.float32)
                )
                if n not in scalars:
                    scalars.append(n)
                leaf_specs[n] = PointwiseInputSpec(
                    name=outer_node.name,
                    fx_dtype=sdt,
                    actual_dtype=sdt,
                    is_tensor=False,
                    operand_index=None,
                )
                return True
            return False
        if n.op != "call_function":
            return False
        owned_inner.add(n)
        if n.target is memory_ops.load:
            loads_in_a.append(n)
            return True
        if n.target in (
            _tracing_ops._get_symnode,
            _tracing_ops._host_tensor,
            _tracing_ops._for_loop,
            memory_ops.store,
            torch.ops.aten.addmm.default,
        ):
            return False
        for a in n.args:
            if isinstance(a, Node):
                if not _walk_a(a):
                    return False
            elif isinstance(a, (list, tuple)):
                for it in a:
                    if isinstance(it, Node) and not _walk_a(it):
                        return False
        for v in n.kwargs.values():
            if isinstance(v, Node) and not _walk_a(v):
                return False
        return True

    if not _walk_a(a0_root) or not _walk_a(a1_root):
        return None

    # Locate the unique primary paired-slot load pair (x0, x1) among loads_in_a.
    primary_match = None
    x0_node: Node | None = None
    x1_node: Node | None = None
    for i in range(len(loads_in_a)):
        for j in range(len(loads_in_a)):
            if i == j:
                continue
            pair = _match_paired_slot_load_pair(
                loads_in_a[i],
                loads_in_a[j],
                env=env,
                mn_block_id=mn_block_id,
                k_block_id=k_block_id,
                mn_size=mn_size,
                half_k=half_k,
                batch_block_ids=batch_block_ids,
                batch_sizes=batch_sizes,
                mma_dtype=mma_dtype,
                require_k_major=True,
            )
            if pair is not None:
                if primary_match is not None:
                    return None
                primary_match = pair
                x0_node = loads_in_a[i]
                x1_node = loads_in_a[j]
    if primary_match is None or x0_node is None or x1_node is None:
        return None
    (
        _a_host,
        a_tensor,
        a_name,
        a_slot_dim,
        a_k_dim,
        a_mn_dim,
        a_batch_dims,
        _a_k_major,
    ) = primary_match
    if a_mn_dim > a_k_dim:
        return None

    primary_leaf = Prologue2DLeaf(
        load_node=x0_node,
        tensor=a_tensor,
        tensor_name=a_name,
        raw_dtype=mma_dtype,
        raw_major="k",
        shape_mn_first=True,
        is_batched=bool(batch_block_ids),
        batch_block_ids=batch_block_ids,
        batch_sizes=batch_sizes,
        batch_dim_indices=a_batch_dims,
        mode="sw128",
        k_stride_factor=2,
    )
    leaf_specs[x0_node] = PointwiseInputSpec(
        name=x0_node.name,
        fx_dtype=mma_dtype,
        actual_dtype=mma_dtype,
        is_tensor=True,
        operand_index=None,
    )
    leaf_specs[x1_node] = PointwiseInputSpec(
        name=x1_node.name,
        fx_dtype=mma_dtype,
        actual_dtype=mma_dtype,
        is_tensor=True,
        operand_index=None,
    )

    # Classify every remaining load in (a0, a1) as a shared LDG side-2D leaf.
    side_2d: list[Prologue2DLeaf] = []
    for ln in loads_in_a:
        if ln is x0_node or ln is x1_node:
            continue
        leaf = _classify_load_leaf(
            ln,
            env=env,
            graphs=search_graphs,
            mn_block_id=mn_block_id,
            k_block_id=k_block_id,
            mn_size=mn_size,
            k_size=half_k,
            batch_block_ids=batch_block_ids,
            k_stride_factor=1,
        )
        if not isinstance(leaf, Prologue2DLeaf) or leaf.raw_major != "k":
            return None
        if (
            leaf.raw_dtype not in _MMA_PROLOGUE_OUT_DTYPES
            and leaf.raw_dtype is not torch.float32
        ):
            return None
        s_leaf = dataclasses.replace(leaf, mode="ldg")
        side_2d.append(s_leaf)
        s_actual_dt = (
            torch.float32
            if s_leaf.raw_dtype not in (mma_dtype, torch.float32)
            else s_leaf.raw_dtype
        )
        leaf_specs[ln] = PointwiseInputSpec(
            name=ln.name,
            fx_dtype=s_leaf.raw_dtype,
            actual_dtype=s_actual_dt,
            is_tensor=True,
            operand_index=None,
        )

    # Ensure no owned node escapes to consumers outside the paired contraction.
    allowed = owned_inner | {a1_node, dot1}
    for n in owned_inner:
        for u in n.users:
            if u not in allowed:
                return None

    # Lower both a0_root and a1_root in ONE shared DAG so shared conversions
    # (e.g. x0.to(f32), cos.to(f32), sin.to(f32)) are emitted only once.
    dag = lower_fx_dag_to_tensorssa([a0_root, a1_root], leaf_specs, packed_math=True)
    if dag is None:
        return None

    k_full = 2 * half_k
    paired_spec = PairedKSlotSpec(
        primary_slot_dim=a_slot_dim,
        primary_k_dim=a_k_dim,
        primary_load_1=x1_node,
        rhs_slot_dim=rhs_slot_dim,
        rhs_k_dim=rhs_k_dim,
        rhs_n_dim=rhs_n_dim,
        rhs_batch_dims=rhs_batch_dims,
        rhs_load_1=b1_load,
        rhs_tensor=rhs_tensor,
        rhs_k_major=rhs_k_major,
        dag_1_root=a1_root,
        half_k=half_k,
    )
    return OperandPrologueMatch(
        side="A",
        root_node=a1_node,
        dag_root=a0_root,
        mma_dtype=mma_dtype,
        raw_mode="inplace",
        primary_2d=primary_leaf,
        side_2d=tuple(side_2d),
        mn_vecs=(),
        k_vecs=(),
        group_vecs=(),
        scalars=tuple(scalars),
        dag=dag,
        hoisted_mn_dag=None,
        hoisted_mn_bindings=(),
        nibble_unpack=None,
        fixed_k_block_size=None,
        owned_inner_nodes=frozenset(owned_inner),
        owned_outer_nodes=frozenset(),
        mn_block_id=mn_block_id,
        k_block_id=k_block_id,
        mn_size=mn_size,
        k_size=k_full,
        batch_block_ids=batch_block_ids,
        batch_sizes=batch_sizes,
        paired_k=paired_spec,
    )


# ---------------------------------------------------------------------------
# Unified codegen emitters (side-parameterized A / B)
# ---------------------------------------------------------------------------


def _batch_idx_prefix(
    batch_exprs: Sequence[str],
    dim_indices: Sequence[int],
    ndim: int,
) -> list[str]:
    """Build index tuple slots for a batched tensor (supports 3-D and 4-D)."""
    slots = [""] * ndim
    for b_expr, d_idx in zip(batch_exprs, dim_indices, strict=True):
        slots[d_idx] = b_expr
    return slots


def _emit_mn_vec_preload_and_hoist(
    df: DeviceFunction,
    match: OperandPrologueMatch,
    *,
    lines: list[str],
    pfx: str,
    mn_base_var: str,
    mn_local_base_var: str,
    mn_step: int,
    mn_slots: int,
    mn_size: int,
    mn_vec_arg_names: Sequence[str],
    batch_exprs: Sequence[str],
    scalar_locals: dict[Node, str],
) -> list[dict[Node, str]]:
    """Preload all per-MN vectors once per output tile and evaluate any
    ``hoisted_mn_dag`` per MN slot, returning ``slot -> {leaf_node: ssa_var}``."""
    mn_vec_slot_vars: list[list[str]] = []
    for vi, (mv, arg_name) in enumerate(
        zip(match.mn_vecs, mn_vec_arg_names, strict=True)
    ):
        mv_dt = dtype_str(mv.dtype)
        slot_names: list[str] = []
        for slot in range(mn_slots):
            sv = df.new_var(f"{pfx}_mv{vi}_s{slot}")
            row_expr = (
                f"cutlass.min({mn_base_var} + {mn_local_base_var} "
                f"+ cutlass.Int32({slot * mn_step}), cutlass.Int32({mn_size - 1}))"
            )
            if mv.is_batched:
                slots = _batch_idx_prefix(batch_exprs, mv.batch_dim_indices, mv.ndim)
                # Remaining non-batch dims: MN dim and optional unit dim (0).
                rem = [d for d in range(mv.ndim) if not slots[d]]
                if len(rem) == 2:
                    if mv.tensor.shape[rem[1]] == 1:
                        slots[rem[0]] = row_expr
                        slots[rem[1]] = "cutlass.Int32(0)"
                    else:
                        slots[rem[0]] = "cutlass.Int32(0)"
                        slots[rem[1]] = row_expr
                else:
                    slots[rem[0]] = row_expr
                idx_expr = ", ".join(slots)
            elif mv.ndim == 2:
                idx_expr = (
                    f"(cutlass.Int32(0), {row_expr})"
                    if mv.row_major_2d
                    else f"({row_expr}, cutlass.Int32(0))"
                )
            else:
                idx_expr = row_expr
            lines.append(f"{sv} = {mv_dt}({arg_name}[{idx_expr}])")
            slot_names.append(sv)
        mn_vec_slot_vars.append(slot_names)

    hoist_slot_maps: list[dict[Node, str]] = []
    skip_hoist_dag = match.fast_int8_bf16_scale[0] == "mn"
    for slot in range(mn_slots):
        outer_leaf_vars: dict[Node, str] = dict(scalar_locals)
        for vi, mv in enumerate(match.mn_vecs):
            outer_leaf_vars[mv.load_node] = mn_vec_slot_vars[vi][slot]
        if match.hoisted_mn_dag is not None and not skip_hoist_dag:
            outer_bound = emit_fx_dag(
                match.hoisted_mn_dag,
                outer_leaf_vars,
                df.new_var,
                lines,
                indent="",
                prefix=f"{pfx}_hm_s{slot}",
            )
        else:
            outer_bound = outer_leaf_vars
        inner_map: dict[Node, str] = {}
        for vi, mv in enumerate(match.mn_vecs):
            inner_map[mv.load_node] = mn_vec_slot_vars[vi][slot]
        for inner_n, outer_r in match.hoisted_mn_bindings:
            if outer_r in outer_bound:
                inner_map[inner_n] = outer_bound[outer_r]
        hoist_slot_maps.append(inner_map)
    return hoist_slot_maps


def _emit_row_reciprocals(
    df: DeviceFunction,
    match: OperandPrologueMatch,
    *,
    lines: list[str],
    pfx: str,
    scalar_locals: dict[Node, str],
    hoist_slot_maps: Sequence[dict[Node, str]],
) -> tuple[str, list[dict[Node, str]]]:
    """Emit the reciprocal of each divisor that has one value per row, and whether
    x * rcp(d) has the bits of x / d for all of them: a softmax in the loop over K,
    ``torch.exp(s[m, k] - high[m][:, None]) / total[m][:, None]``. Return that flag,
    with ``slot -> {quotient: product in {x}}``.

    x / d is ``div.full.f32``, which scales x and d by 2**-2 where |d| > 2**126 and
    by 2**24 where d is subnormal, then multiplies by the reciprocal. In the loop
    the scaling is four instructions per element. (By a d of 0, the total of a row
    that is masked out, both give an infinity, or NaN for 0 / 0.)"""
    settings = CompileEnvironment.current().settings
    if (
        match.dag is None
        or match.is_packed_int4
        or match.paired_k is not None
        or settings.fast_math
        or settings.cute_exact_division
    ):
        return "", []
    # The values that stay the same along K, and what the loop computes from them,
    # such as total[m] + 1e-6.
    fixed = {*scalar_locals, *hoist_slot_maps[0]}
    quotients: dict[Node, tuple[Node, str]] = {}
    for step in match.dag.steps:
        inputs = [match.dag.aliases.get(n, n) for n in step.input_nodes]
        if fixed.issuperset(inputs):
            fixed.add(step.node)
        elif (
            step.node.target is torch.ops.aten.div.Tensor
            # (The division of a silu is one step with one input.)
            and len(inputs) == 2
            and inputs[1] in fixed
            and step.node.meta["val"].dtype is torch.float32
        ):
            single = inputs[0].meta["val"].dtype is torch.float32
            dividend = "{x}" if single else "({x}).to(cutlass.Float32)"
            quotients[step.node] = inputs[1], dividend
    if not quotients:
        return "", []
    in_loop = frozenset(s.node for s in match.dag.steps if s.node not in fixed)
    products: list[dict[Node, str]] = []
    in_range: list[str] = []
    for slot, values in enumerate(hoist_slot_maps):
        row = emit_fx_dag(
            match.dag,
            {**scalar_locals, **values},
            df.new_var,
            lines,
            prefix=f"{pfx}_row_s{slot}",
            skip_nodes=in_loop,
        )
        values.update(row)
        reciprocals: dict[Node, str] = {}
        for divisor in dict.fromkeys(d for d, _ in quotients.values()):
            d = df.new_var(f"{pfx}_div_s{slot}")
            size = df.new_var(f"{pfx}_abs_s{slot}")
            rcp = reciprocals[divisor] = df.new_var(f"{pfx}_rcp_s{slot}")
            lines.extend(
                (
                    f"{d} = cutlass.Float32({row[divisor]})",
                    f"{size} = cute.math.absf({d})",
                    f"{rcp} = cute.math.rcp({d}, approx=True, ftz=True)",
                )
            )
            in_range.append(
                f"(({size} == cutlass.Float32(0.0))"
                f" | (({size} >= cutlass.Float32({2.0**-126}))"
                f" & ({size} <= cutlass.Float32({2.0**126}))))"
            )
        products.append(
            {
                q: f"_cute_rounded_mul_f32x2({x}, {reciprocals[d]})"
                for q, (d, x) in quotients.items()
            }
        )
    flag = df.new_var(f"{pfx}_unscaled")
    lines.append(f"{flag} = {' & '.join(in_range)}")
    return flag, products


def _emit_with_products(
    lines: list[str],
    ind: str,
    pfx: str,
    reciprocals: tuple[str, list[dict[Node, str]]],
    emit: Callable[..., None],
) -> None:
    """``emit`` the chunks of a K tile with the products of ``_emit_row_reciprocals``
    where they have the bits of the quotients, and with the quotients elsewhere."""
    unscaled, products = reciprocals
    if unscaled:
        lines.append(f"{ind}if {unscaled}:")
        emit(ind=ind + "    ", pfx=f"{pfx}u", quotients=products)
        lines.append(f"{ind}else:")
        ind += "    "
    emit(ind=ind, pfx=pfx)


def _emit_group_vec_preloads(
    df: DeviceFunction,
    match: OperandPrologueMatch,
    *,
    lines: list[str],
    ind: str,
    pfx: str,
    k_idx_var: str,
    bk: int,
    mn_base_var: str,
    mn_local_base_var: str,
    mn_step: int,
    mn_slots: int,
    mn_size: int,
    group_vec_arg_names: Sequence[str],
) -> list[list[str]]:
    """Preload per-(MN, K-group) scales/zero-points for the current K tile."""
    grp_slot_vars: list[list[str]] = []
    for gi, (gv, gv_arg) in enumerate(
        zip(match.group_vecs, group_vec_arg_names, strict=True)
    ):
        gv_dt = dtype_str(gv.dtype)
        g_div = gv.group_k // bk
        g_idx = k_idx_var if g_div == 1 else f"({k_idx_var} // cutlass.Int32({g_div}))"
        slot_names: list[str] = []
        for slot in range(mn_slots):
            sv = df.new_var(f"{pfx}_gv{gi}_s{slot}")
            row_expr = (
                f"cutlass.min({mn_base_var} + {mn_local_base_var} "
                f"+ cutlass.Int32({slot * mn_step}), cutlass.Int32({mn_size - 1}))"
            )
            idx_expr = (
                f"({g_idx}, {row_expr})" if gv.group_first else f"({row_expr}, {g_idx})"
            )
            lines.append(f"{ind}{sv} = {gv_dt}({gv_arg}[{idx_expr}])")
            slot_names.append(sv)
        grp_slot_vars.append(slot_names)
    return grp_slot_vars


def _gmem_row_1d_expr(
    arg_name: str,
    leaf: Prologue2DLeaf,
    row_expr: str,
    batch_exprs: Sequence[str],
) -> str:
    """Slice a 2-D/3-D/4-D K-major tensor to a 1-D row along K."""
    target = arg_name
    if leaf.raw_dtype is torch.bool:
        target = (
            f"cute.make_tensor("
            f"cute.recast_ptr({arg_name}.iterator, dtype=cutlass.Uint8), "
            f"{arg_name}.layout)"
        )
    if leaf.is_batched:
        slots = _batch_idx_prefix(batch_exprs, leaf.batch_dim_indices, leaf.tensor.ndim)
        rem = [d for d in range(leaf.tensor.ndim) if not slots[d]]
        if leaf.shape_mn_first:
            slots[rem[0]] = row_expr
            slots[rem[1]] = "None"
        else:
            slots[rem[0]] = "None"
            slots[rem[1]] = row_expr
        return f"({target})[{', '.join(slots)}]"
    if leaf.shape_mn_first:
        return f"({target})[{row_expr}, None]"
    return f"({target})[None, {row_expr}]"


def _k_vec_1d_expr(kv_arg: str, kv: PrologueVecLeaf, batch_exprs: Sequence[str]) -> str:
    """Slice a 1-D/2-D/3-D/4-D K-vector tensor to a 1-D view along K."""
    if kv.is_batched:
        slots = _batch_idx_prefix(batch_exprs, kv.batch_dim_indices, kv.ndim)
        rem = [d for d in range(kv.ndim) if not slots[d]]
        if len(rem) == 2:
            slots[rem[0]] = "cutlass.Int32(0)" if kv.row_major_2d else "None"
            slots[rem[1]] = "None" if kv.row_major_2d else "cutlass.Int32(0)"
        else:
            slots[rem[0]] = "None"
        return f"{kv_arg}[{', '.join(slots)}]"
    if kv.ndim == 2:
        return (
            f"{kv_arg}[cutlass.Int32(0), None]"
            if kv.row_major_2d
            else f"{kv_arg}[None, cutlass.Int32(0)]"
        )
    return kv_arg


def _gmem_2d_elem_expr(
    arg_name: str,
    leaf: Prologue2DLeaf,
    mn_expr: str,
    k_expr: str,
    batch_exprs: Sequence[str],
) -> str:
    """Index one scalar element from a 2-D/3-D/4-D operand tensor (recasting
    ``torch.bool`` to ``cutlass.Uint8``)."""
    target = arg_name
    if leaf.raw_dtype is torch.bool:
        target = (
            f"cute.make_tensor("
            f"cute.recast_ptr({arg_name}.iterator, dtype=cutlass.Uint8), "
            f"{arg_name}.layout)"
        )
    if leaf.is_batched:
        slots = _batch_idx_prefix(batch_exprs, leaf.batch_dim_indices, leaf.tensor.ndim)
        rem = [d for d in range(leaf.tensor.ndim) if not slots[d]]
        slots[rem[0]], slots[rem[1]] = (
            (mn_expr, k_expr) if leaf.shape_mn_first else (k_expr, mn_expr)
        )
        idx = ", ".join(slots)
    elif leaf.shape_mn_first:
        idx = f"({mn_expr}, {k_expr})"
    else:
        idx = f"({k_expr}, {mn_expr})"
    return f"({target})[{idx}]" if leaf.raw_dtype is torch.bool else f"{target}[{idx}]"


def _eval_prologue_chunk(
    df: DeviceFunction,
    match: OperandPrologueMatch,
    *,
    lines: list[str],
    ind: str,
    prefix: str,
    p0_ssa: str,
    mn_slot: int,
    hoist_slot_maps: Sequence[dict[Node, str]],
    grp_slot_vars: Sequence[Sequence[str]],
    leaf_vars: dict[Node, str],
    dag_out_dt: torch.dtype,
    quotients: Mapping[Node, str] | None = None,
) -> str:
    """Evaluate fast-int8 peephole or general ``emit_fx_dag`` for one 8-element
    chunk and convert to ``match.mma_dtype``."""
    fast_kind_i8, fast_idx_i8 = match.fast_int8_bf16_scale
    if match.fast_int8_identity:
        return p0_ssa
    if fast_kind_i8 == "mn":
        return f"({p0_ssa} * {hoist_slot_maps[mn_slot][match.mn_vecs[fast_idx_i8].load_node]})"
    if fast_kind_i8 == "group":
        return f"({p0_ssa} * {grp_slot_vars[fast_idx_i8][mn_slot]})"
    assert match.dag is not None
    bound = emit_fx_dag(
        match.dag,
        leaf_vars,
        df.new_var,
        lines,
        indent=ind,
        prefix=prefix,
        quotients=quotients,
    )
    return _final_convert_to_mma(bound[match.dag_root], dag_out_dt, match.mma_dtype)


def _emit_ready_arrive_and_advance(
    lines: list[str],
    *,
    outer_ind: str,
    lane_var: str,
    ready_mbar: str,
    s_var: str,
    is_two_cta: bool,
    leader_rank_var: str,
    xform_cons_state: str,
    xform_step_var: str,
) -> None:
    """Publish transformed SMEM writes, arrive on ``ready_mbar``, and advance."""
    arrive = (
        f"cute.arch.mbarrier_arrive({ready_mbar} + {s_var}, {leader_rank_var})"
        if is_two_cta
        else f"cute.arch.mbarrier_arrive({ready_mbar} + {s_var})"
    )
    lines.extend(
        (
            f"{outer_ind}cute.arch.fence_proxy('async.shared', space='cta')",
            f"{outer_ind}cute.arch.sync_warp()",
            f"{outer_ind}if {lane_var} == cutlass.Int32(0):",
            f"{outer_ind}    {arrive}",
            f"    {xform_cons_state}.advance()",
            f"    {xform_step_var} = {xform_step_var} + cutlass.Int32(1)",
        )
    )


@dataclasses.dataclass(frozen=True)
class _PrologueEmitCtx:
    df: DeviceFunction
    match: OperandPrologueMatch
    lines: list[str]
    pfx: str
    xt_var: str
    grp_var: str
    lane_var: str
    s_dst_flat_var: str
    s_raw_var: str | None
    raw_arg_name: str
    side_arg_names: Sequence[str]
    raw_full_mbar: str
    ready_mbar: str
    ab_pipeline: str
    xform_cons_state: str
    xform_step_var: str
    leader_rank_var: str
    k_idx_var: str
    s_var: str
    mn_base_var: str
    mn_vec_arg_names: Sequence[str]
    k_vec_arg_names: Sequence[str]
    group_vec_arg_names: Sequence[str]
    batch_exprs: Sequence[str]
    scalar_locals: dict[Node, str]
    cta_mn: int
    bk: int
    k_tiles: int
    ab_stages: int
    groups: int
    threads_per_group: int
    is_two_cta: bool
    mn_size: int
    k_size: int
    mma_dt_str: str
    raw_dt_str: str
    k_tile_begin_expr: str | None = None
    k_tile_end_expr: str | None = None


def _unwrap_b16_mask_operand(
    n: object,
    *,
    allowed_cast: tuple[torch.dtype, torch.dtype] | None = None,
) -> object:
    """Peel transparent wrappers/broadcasts (and an optional exact cast pair
    ``(src_dtype, dst_dtype)``, e.g. ``(bf16, fp32)`` widening or
    ``(fp32, bf16)`` terminal narrow) when matching
    ``where(mask_bool, 0.0, x_b16)`` / ``where(mask_bool, x_b16, 0.0)``."""
    while isinstance(n, Node) and n.op == "call_function":
        tgt = n.target
        if tgt in _TRANSPARENT_WRAPPERS or _is_transparent_broadcast_subscript(n):
            if n.args:
                n = n.args[0]
                continue
        if (
            allowed_cast is not None
            and tgt is torch.ops.prims.convert_element_type.default
            and len(n.args) >= 2
            and isinstance(n.args[0], Node)
        ):
            src_val = n.args[0].meta.get("val")
            if (
                isinstance(src_val, torch.Tensor)
                and src_val.dtype is allowed_cast[0]
                and n.args[1] is allowed_cast[1]
            ):
                n = n.args[0]
                allowed_cast = None
                continue
        break
    return n


def _is_zero_const_arg(n: object) -> bool:
    if isinstance(n, (int, float)) and not isinstance(n, bool):
        return float(n) == 0.0
    if isinstance(n, Node) and n.op == "call_function":
        tgt = n.target
        if tgt is torch.ops.aten.scalar_tensor.default and n.args:
            return isinstance(n.args[0], (int, float)) and float(n.args[0]) == 0.0
        if (
            tgt in (torch.ops.aten.full.default, torch.ops.aten.full_like.default)
            and len(n.args) >= 2
        ):
            return isinstance(n.args[1], (int, float)) and float(n.args[1]) == 0.0
    return False


def _match_b16_bool_zero_mask_dag(match: OperandPrologueMatch) -> bool | None:
    """Return ``True`` for ``where(mask_bool, 0.0, primary)``, ``False`` for
    ``where(mask_bool, primary, 0.0)``, else ``None`` (exact 16-bit bitwise
    mask fast path over packed ``ld.shared.v4.b32`` / ``ld.shared.v2.b32``)."""
    if (
        match.mma_dtype not in (torch.bfloat16, torch.float16)
        or match.primary_2d.raw_dtype is not match.mma_dtype
        or len(match.side_2d) != 1
        or match.side_2d[0].mode != "compact_tma"
        or match.side_2d[0].raw_dtype is not torch.bool
        or match.mn_vecs
        or match.k_vecs
        or match.group_vecs
        or match.scalars
    ):
        return None
    root = _unwrap_b16_mask_operand(
        match.dag_root, allowed_cast=(torch.float32, match.mma_dtype)
    )
    if (
        not isinstance(root, Node)
        or root.op != "call_function"
        or root.target is not torch.ops.aten.where.self
        or len(root.args) != 3
    ):
        return None
    cond = _unwrap_b16_mask_operand(root.args[0])
    if cond is not match.side_2d[0].load_node:
        return None
    a_arg = _unwrap_b16_mask_operand(
        root.args[1], allowed_cast=(match.mma_dtype, torch.float32)
    )
    b_arg = _unwrap_b16_mask_operand(
        root.args[2], allowed_cast=(match.mma_dtype, torch.float32)
    )
    if _is_zero_const_arg(a_arg) and b_arg is match.primary_2d.load_node:
        return True
    if a_arg is match.primary_2d.load_node and _is_zero_const_arg(b_arg):
        return False
    return None


def _emit_operand_mn_major_inplace_role_stmts(
    *,
    df: DeviceFunction,
    match: OperandPrologueMatch,
    lines: list[str],
    pfx: str,
    xt_var: str,
    grp_var: str,
    lane_var: str,
    s_dst_var: str,
    s_dst_flat_var: str,
    side_smem_vars: Sequence[str | None],
    raw_full_mbar: str,
    ready_mbar: str,
    ab_pipeline: str,
    xform_cons_state: str,
    xform_step_var: str,
    leader_rank_var: str,
    k_idx_var: str,
    s_var: str,
    scalar_locals: dict[Node, str],
    cta_mn: int,
    bk: int,
    k_tiles: int,
    ab_stages: int,
    groups: int,
    threads_per_group: int,
    is_two_cta: bool,
    mma_dt_str: str,
    k_tile_begin_expr: str | None = None,
    k_tile_end_expr: str | None = None,
) -> None:
    """In-place MN-major SW128 (``MajorMode.MN``) vectorized 8-element transform
    loop for aligned MN-major operand-A prologues (e.g. wgrad ``relu_bwd`` /
    ``gelu_bwd``): reads 8 contiguous ``mma_dtype`` elements along M from ``sA``,
    loads aligned MN-major ``sw128`` or 1-byte ``compact_tma`` side-2D tiles in
    lockstep, and writes the transformed 8-element vector back in place with zero
    transpose and zero raw staging buffer."""
    assert match.dag is not None
    assert not match.mn_vecs and not match.k_vecs and not match.group_vecs
    assert cta_mn % 64 == 0 and bk % 16 == 0
    n_m_blks = cta_mn // 64
    total_k_rows = bk * n_m_blks
    step = threads_per_group // 8
    assert total_k_rows % step == 0
    iters = total_k_rows // step
    stage_elems = cta_mn * bk
    total_chunks = stage_elems // 8

    k_base_var = df.new_var(f"{pfx}_kbase")
    pos_var = df.new_var(f"{pfx}_pos")
    m_chk_base = df.new_var(f"{pfx}_mchk")
    lines.extend(
        (
            f"{k_base_var} = {xt_var} // cutlass.Int32(8)",
            f"{pos_var} = {xt_var} % cutlass.Int32(8)",
            f"{m_chk_base} = {pos_var} ^ ({k_base_var} % cutlass.Int32(8))",
        )
    )

    bool_mask_zero_true = _match_b16_bool_zero_mask_dag(match)
    dst_base_var = ""
    msk_base_var = ""
    side_flat_vars: list[str] = []
    if bool_mask_zero_true is not None:
        side0_ptr = side_smem_vars[0]
        assert side0_ptr is not None
        dst_base_var = df.new_var(f"{pfx}_dst_baddr")
        msk_base_var = df.new_var(f"{pfx}_msk_baddr")
        lines.extend(
            (
                (
                    f"{dst_base_var} = cutlass.Int32(cute.recast_ptr({s_dst_var}, dtype=cutlass.Uint8).toint()) "
                    f"+ {k_base_var} * cutlass.Int32(128) + {pos_var} * cutlass.Int32(16)"
                ),
                (
                    f"{msk_base_var} = cutlass.Int32(cute.recast_ptr({side0_ptr}, dtype=cutlass.Uint8).toint()) "
                    f"+ {k_base_var} * cutlass.Int32({cta_mn}) + {m_chk_base} * cutlass.Int32(8)"
                ),
            )
        )
    else:
        for j, (sf_leaf, sf_smem) in enumerate(
            zip(match.side_2d, side_smem_vars, strict=True)
        ):
            assert sf_smem is not None
            sf_flat = df.new_var(f"{pfx}_sf{j}_mnflat")
            if sf_leaf.mode == "sw128":
                lines.append(
                    f"{sf_flat} = cute.make_tensor("
                    f"cute.recast_ptr({sf_smem}, dtype={mma_dt_str}), "
                    f"cute.make_layout((8, {total_chunks}, {ab_stages}), "
                    f"stride=(1, 8, {stage_elems})))"
                )
            else:
                assert sf_leaf.mode == "compact_tma"
                sf_dt = tma_raw_dtype_str(sf_leaf.raw_dtype)
                lines.append(
                    f"{sf_flat} = cute.make_tensor("
                    f"cute.recast_ptr({sf_smem}, dtype={sf_dt}), "
                    f"cute.make_layout((8, {cta_mn // 8}, {bk}, {ab_stages}), "
                    f"stride=(1, 8, {cta_mn}, {stage_elems})))"
                )
            side_flat_vars.append(sf_flat)

    k_lo = k_tile_begin_expr or "cutlass.Int32(0)"
    k_hi = k_tile_end_expr or f"cutlass.Int32({k_tiles})"
    lines.append(f"for {k_idx_var} in cutlass.range({k_lo}, {k_hi}, 1, unroll=1):")
    ind = "    "
    lines.append(f"{ind}{s_var} = {xform_cons_state}.index")
    if groups > 1:
        lines.append(
            f"{ind}if ({xform_step_var} % cutlass.Int32({groups})) == {grp_var}:"
        )
        ind = "        "
        lines.extend(
            wait_for_other_group(ind, ab_pipeline, xform_cons_state, ab_stages, groups)
        )
    lines.append(
        f"{ind}cute.arch.mbarrier_wait({raw_full_mbar} + {s_var}, {xform_cons_state}.phase)"
    )

    batch_sz = min(4, iters)
    if bool_mask_zero_true is not None:
        stage_dst_bytes = stage_elems * 2
        stage_msk_bytes = stage_elems
        dst_s = df.new_var(f"{pfx}_dst_s")
        msk_s = df.new_var(f"{pfx}_msk_s")
        lines.extend(
            (
                f"{ind}{dst_s} = {dst_base_var} + {s_var} * cutlass.Int32({stage_dst_bytes})",
                f"{ind}{msk_s} = {msk_base_var} + {s_var} * cutlass.Int32({stage_msk_bytes})",
            )
        )
        mask_fn = (
            "_cute_mask_bool_zero_true_u4_b16"
            if bool_mask_zero_true
            else "_cute_mask_bool_zero_false_u4_b16"
        )
        for b_start in range(0, iters, batch_sz):
            b_end = min(b_start + batch_sz, iters)
            loaded: list[tuple[str, tuple[str, str, str, str], tuple[str, str]]] = []
            for i in range(b_start, b_end):
                off = step * i
                m_blk = off // bk
                k_off = off % bk
                dst_off_b = off * 128
                msk_off_b = k_off * cta_mn + m_blk * 64
                dst_e = (
                    f"{dst_s} + cutlass.Int32({dst_off_b})" if dst_off_b > 0 else dst_s
                )
                msk_e = (
                    f"{msk_s} + cutlass.Int32({msk_off_b})" if msk_off_b > 0 else msk_s
                )
                w = (
                    df.new_var(f"{pfx}_w0_{i}"),
                    df.new_var(f"{pfx}_w1_{i}"),
                    df.new_var(f"{pfx}_w2_{i}"),
                    df.new_var(f"{pfx}_w3_{i}"),
                )
                m = (df.new_var(f"{pfx}_m0_{i}"), df.new_var(f"{pfx}_m1_{i}"))
                lines.extend(
                    (
                        f"{ind}{w[0]}, {w[1]}, {w[2]}, {w[3]} = _cute_lds_v4_b32({dst_e})",
                        f"{ind}{m[0]}, {m[1]} = _cute_lds_v2_b32({msk_e})",
                    )
                )
                loaded.append((dst_e, w, m))
            for dst_e, w, m in loaded:
                lines.extend(
                    (
                        f"{ind}{w[0]}, {w[1]}, {w[2]}, {w[3]} = {mask_fn}({w[0]}, {w[1]}, {w[2]}, {w[3]}, {m[0]}, {m[1]})",
                        f"{ind}_cute_sts_v4_b32({dst_e}, {w[0]}, {w[1]}, {w[2]}, {w[3]})",
                    )
                )
    else:
        dag_out_dt = match.dag.output_specs[match.dag_root].actual_dtype
        r_out_var = df.new_var(f"{pfx}_r_out")
        lines.append(f"{ind}{r_out_var} = cute.make_rmem_tensor((8,), {mma_dt_str})")
        r_p0_batch = [df.new_var(f"{pfx}_r_p0_b{bi}") for bi in range(batch_sz)]
        for rb in r_p0_batch:
            lines.append(f"{ind}{rb} = cute.make_rmem_tensor((8,), {mma_dt_str})")
        r_side_batches: list[list[str]] = []
        for j, sf_leaf in enumerate(match.side_2d):
            sf_dt = tma_raw_dtype_str(sf_leaf.raw_dtype)
            s_batch = [df.new_var(f"{pfx}_r_sf{j}_b{bi}") for bi in range(batch_sz)]
            for rs in s_batch:
                lines.append(f"{ind}{rs} = cute.make_rmem_tensor((8,), {sf_dt})")
            r_side_batches.append(s_batch)

        for b_start in range(0, iters, batch_sz):
            b_end = min(b_start + batch_sz, iters)
            meta_list: list[tuple[int, str]] = []
            for i in range(b_start, b_end):
                off = step * i
                m_blk = off // bk
                k_off = off % bk
                q_dst = f"({k_base_var} + cutlass.Int32({off})) * cutlass.Int32(8) + {pos_var}"
                m_chk = (
                    f"({m_chk_base} + cutlass.Int32({m_blk * 8}))"
                    if m_blk > 0
                    else m_chk_base
                )
                k_row = (
                    f"({k_base_var} + cutlass.Int32({k_off}))"
                    if k_off > 0
                    else k_base_var
                )
                bi = i - b_start
                lines.append(
                    f"{ind}cute.autovec_copy({s_dst_flat_var}[(None, {q_dst}, {s_var})], {r_p0_batch[bi]})"
                )
                for j, (sf_leaf, sf_flat) in enumerate(
                    zip(match.side_2d, side_flat_vars, strict=True)
                ):
                    rs = r_side_batches[j][bi]
                    if sf_leaf.mode == "sw128":
                        lines.append(
                            f"{ind}cute.autovec_copy({sf_flat}[(None, {q_dst}, {s_var})], {rs})"
                        )
                    else:
                        lines.append(
                            f"{ind}cute.autovec_copy({sf_flat}[(None, {m_chk}, {k_row}, {s_var})], {rs})"
                        )
                meta_list.append((i, q_dst))

            for i, q_dst in meta_list:
                bi = i - b_start
                p0_ssa = df.new_var(f"{pfx}_p0_i{i}")
                lines.append(f"{ind}{p0_ssa} = {r_p0_batch[bi]}.load()")
                leaf_vars: dict[Node, str] = {
                    **scalar_locals,
                    match.primary_2d.load_node: p0_ssa,
                }
                for j, sf_leaf in enumerate(match.side_2d):
                    sf_ssa = df.new_var(f"{pfx}_sf{j}_i{i}")
                    rs = r_side_batches[j][bi]
                    if sf_leaf.mode == "sw128":
                        lines.append(f"{ind}{sf_ssa} = {rs}.load()")
                    else:
                        lines.append(
                            f"{ind}{sf_ssa} = {_raw_load_to_expr_ssa(sf_leaf.raw_dtype, match.mma_dtype, f'{rs}.load()')}"
                        )
                    leaf_vars[sf_leaf.load_node] = sf_ssa
                res_var = emit_fx_dag(
                    match.dag,
                    leaf_vars,
                    df.new_var,
                    lines,
                    indent=ind,
                )[match.dag_root]
                res_var = _final_convert_to_mma(res_var, dag_out_dt, match.mma_dtype)
                lines.extend(
                    (
                        f"{ind}{r_out_var}.store({res_var})",
                        f"{ind}cute.autovec_copy({r_out_var}, {s_dst_flat_var}[(None, {q_dst}, {s_var})])",
                    )
                )

    arrive_expr = (
        f"cute.arch.mbarrier_arrive({ready_mbar} + {s_var}, {leader_rank_var})"
        if is_two_cta
        else f"cute.arch.mbarrier_arrive({ready_mbar} + {s_var})"
    )
    lines.extend(
        (
            f'{ind}cute.arch.fence_proxy("async.shared", space="cta")',
            f"{ind}cute.arch.sync_warp()",
            f"{ind}if {lane_var} == cutlass.Int32(0):",
            f"{ind}    {arrive_expr}",
            f"    {xform_cons_state}.advance()",
            f"    {xform_step_var} = {xform_step_var} + cutlass.Int32(1)",
        )
    )


def _emit_operand_mn_major_role_stmts(ctx: _PrologueEmitCtx) -> None:
    """Unified MN-major ``[K, MN]`` transform loop (from linear compact-TMA
    ``s_raw_mn`` or coalesced GMEM LDG): consecutive threads own consecutive MN
    columns for bank-conflict-free SMEM and 100%-coalesced GMEM reads, gathering
    8 consecutive K elements in registers before storing a 16-byte SW128 chunk."""
    df, match, lines, pfx = ctx.df, ctx.match, ctx.lines, ctx.pfx
    mn_stride = min(ctx.cta_mn, ctx.threads_per_group)
    chunks_per_row = ctx.bk // 8
    c_groups = min(ctx.threads_per_group // mn_stride, chunks_per_row)
    active_threads = mn_stride * c_groups
    mn_slots = ctx.cta_mn // mn_stride
    assert chunks_per_row % c_groups == 0
    chunks_per_thread = chunks_per_row // c_groups

    mn_loc_base = df.new_var(f"{pfx}_mnloc")
    c_grp_var = df.new_var(f"{pfx}_cgrp")
    if c_groups > 1:
        lines.extend(
            (
                f"{mn_loc_base} = {ctx.xt_var} % cutlass.Int32({mn_stride})",
                f"{c_grp_var} = {ctx.xt_var} // cutlass.Int32({mn_stride})",
            )
        )
    else:
        lines.append(f"{mn_loc_base} = {ctx.xt_var}")

    s_raw_mn_var: str | None = None
    if ctx.s_raw_var is not None:
        s_raw_mn_var = df.new_var(f"{pfx}_sraw_mn")
        lines.append(
            f"{s_raw_mn_var} = cute.make_tensor("
            f"cute.recast_ptr({ctx.s_raw_var}, dtype={ctx.raw_dt_str}), "
            f"cute.make_layout(({ctx.bk}, {ctx.cta_mn}, {ctx.ab_stages}), "
            f"stride=({ctx.cta_mn}, 1, {ctx.bk * ctx.cta_mn})))"
        )

    hoist_slot_maps = _emit_mn_vec_preload_and_hoist(
        df,
        match,
        lines=lines,
        pfx=pfx,
        mn_base_var=ctx.mn_base_var,
        mn_local_base_var=mn_loc_base,
        mn_step=mn_stride,
        mn_slots=mn_slots,
        mn_size=ctx.mn_size,
        mn_vec_arg_names=ctx.mn_vec_arg_names,
        batch_exprs=ctx.batch_exprs,
        scalar_locals=ctx.scalar_locals,
    )

    k_lo = ctx.k_tile_begin_expr or "cutlass.Int32(0)"
    k_hi = ctx.k_tile_end_expr or f"cutlass.Int32({ctx.k_tiles})"
    lines.append(f"for {ctx.k_idx_var} in cutlass.range({k_lo}, {k_hi}, 1, unroll=1):")
    ind = "    "
    lines.append(f"{ind}{ctx.s_var} = {ctx.xform_cons_state}.index")
    if ctx.groups > 1:
        lines.append(
            f"{ind}if ({ctx.xform_step_var} % cutlass.Int32({ctx.groups})) == {ctx.grp_var}:"
        )
        ind = "        "
        lines.extend(
            wait_for_other_group(
                ind, ctx.ab_pipeline, ctx.xform_cons_state, ctx.ab_stages, ctx.groups
            )
        )

    grp_slot_vars = _emit_group_vec_preloads(
        df,
        match,
        lines=lines,
        ind=ind,
        pfx=pfx,
        k_idx_var=ctx.k_idx_var,
        bk=ctx.bk,
        mn_base_var=ctx.mn_base_var,
        mn_local_base_var=mn_loc_base,
        mn_step=mn_stride,
        mn_slots=mn_slots,
        mn_size=ctx.mn_size,
        group_vec_arg_names=ctx.group_vec_arg_names,
    )
    lines.append(
        f"{ind}cute.arch.mbarrier_wait({ctx.raw_full_mbar} + {ctx.s_var}, {ctx.xform_cons_state}.phase)"
    )

    outer_ind = ind
    if active_threads < ctx.threads_per_group:
        lines.append(f"{ind}if {ctx.xt_var} < cutlass.Int32({active_threads}):")
        ind += "    "

    r_p0 = df.new_var(f"{pfx}_r_p0")
    r_out = df.new_var(f"{pfx}_r_out")
    lines.extend(
        (
            f"{ind}{r_p0} = cute.make_rmem_tensor((8,), {ctx.raw_dt_str})",
            f"{ind}{r_out} = cute.make_rmem_tensor((8,), {ctx.mma_dt_str})",
        )
    )
    r_sides = [df.new_var(f"{pfx}_r_sf{j}") for j in range(len(match.side_2d))]
    for rs, leaf in zip(r_sides, match.side_2d, strict=True):
        lines.append(
            f"{ind}{rs} = cute.make_rmem_tensor((8,), {tma_raw_dtype_str(leaf.raw_dtype)})"
        )
    r_kvecs = [df.new_var(f"{pfx}_r_kv{ki}") for ki in range(len(match.k_vecs))]
    for rk, kv in zip(r_kvecs, match.k_vecs, strict=True):
        lines.append(f"{ind}{rk} = cute.make_rmem_tensor((8,), {dtype_str(kv.dtype)})")

    assert match.dag is not None
    dag_out_dt = match.dag.output_specs[match.dag_root].actual_dtype
    for ci in range(chunks_per_thread):
        k_chunk = (
            f"({c_grp_var} + cutlass.Int32({ci * c_groups}))"
            if c_groups > 1
            else f"cutlass.Int32({ci})"
        )
        k_blk = f"({k_chunk} // cutlass.Int32(8))"
        k_in_blk = f"({k_chunk} % cutlass.Int32(8))"
        k_local_base = f"({k_chunk} * cutlass.Int32(8))"
        k_global_base = f"({ctx.k_idx_var} * cutlass.Int32({ctx.bk}) + {k_local_base})"

        kvec_ssas: list[str] = []
        for ki, (kv, kv_arg, rk) in enumerate(
            zip(match.k_vecs, ctx.k_vec_arg_names, r_kvecs, strict=True)
        ):
            src_1d = _k_vec_1d_expr(kv_arg, kv, ctx.batch_exprs)
            kv_chunk = (
                f"({ctx.k_idx_var} * cutlass.Int32({chunks_per_row}) + {k_chunk})"
            )
            lv = df.new_var(f"{pfx}_kv{ki}_c{ci}")
            lines.extend(
                (
                    f"{ind}cute.autovec_copy(cute.local_tile({src_1d}, (8,), ({kv_chunk},)), {rk})",
                    f"{ind}{lv} = {rk}.load()",
                )
            )
            kvec_ssas.append(lv)

        for ms in range(mn_slots):
            mn_local = f"({mn_loc_base} + cutlass.Int32({ms * mn_stride}))"
            mn_global = f"cutlass.min({ctx.mn_base_var} + {mn_local}, cutlass.Int32({ctx.mn_size - 1}))"
            for kk in range(8):
                gk_expr = f"cutlass.min({k_global_base} + cutlass.Int32({kk}), cutlass.Int32({ctx.k_size - 1}))"
                if s_raw_mn_var is not None:
                    lines.append(
                        f"{ind}{r_p0}[{kk}] = {s_raw_mn_var}[({k_local_base} + cutlass.Int32({kk}), {mn_local}, {ctx.s_var})]"
                    )
                else:
                    lines.append(
                        f"{ind}{r_p0}[{kk}] = {_gmem_2d_elem_expr(ctx.raw_arg_name, match.primary_2d, mn_global, gk_expr, ctx.batch_exprs)}"
                    )
                for sf_leaf, sf_arg, rs in zip(
                    match.side_2d, ctx.side_arg_names, r_sides, strict=True
                ):
                    lines.append(
                        f"{ind}{rs}[{kk}] = {_gmem_2d_elem_expr(sf_arg, sf_leaf, mn_global, gk_expr, ctx.batch_exprs)}"
                    )

            p0_ssa = df.new_var(f"{pfx}_p0_c{ci}_m{ms}")
            lines.append(
                f"{ind}{p0_ssa} = {_raw_load_to_expr_ssa(match.raw_dtype, match.mma_dtype, f'{r_p0}.load()')}"
            )
            leaf_vars: dict[Node, str] = {
                **ctx.scalar_locals,
                **hoist_slot_maps[ms],
                match.primary_2d.load_node: p0_ssa,
            }
            for j, (sf_leaf, rs) in enumerate(zip(match.side_2d, r_sides, strict=True)):
                sv = df.new_var(f"{pfx}_sf{j}_c{ci}_m{ms}")
                lines.append(
                    f"{ind}{sv} = {_raw_load_to_expr_ssa(sf_leaf.raw_dtype, match.mma_dtype, f'{rs}.load()')}"
                )
                leaf_vars[sf_leaf.load_node] = sv
            for ki, kv in enumerate(match.k_vecs):
                leaf_vars[kv.load_node] = kvec_ssas[ki]
            for gi, gv in enumerate(match.group_vecs):
                leaf_vars[gv.load_node] = grp_slot_vars[gi][ms]

            store_val = _eval_prologue_chunk(
                df,
                match,
                lines=lines,
                ind=ind,
                prefix=f"{pfx}_d_c{ci}_m{ms}",
                p0_ssa=p0_ssa,
                mn_slot=ms,
                hoist_slot_maps=hoist_slot_maps,
                grp_slot_vars=grp_slot_vars,
                leaf_vars=leaf_vars,
                dag_out_dt=dag_out_dt,
            )
            swiz_pos = f"({k_in_blk} ^ ({mn_local} % cutlass.Int32(8)))"
            q_swiz = (
                f"(({k_blk} * cutlass.Int32({ctx.cta_mn}) + {mn_local}) "
                f"* cutlass.Int32(8) + {swiz_pos})"
            )
            lines.extend(
                (
                    f"{ind}{r_out}.store({store_val})",
                    f"{ind}cute.autovec_copy({r_out}, {ctx.s_dst_flat_var}[(None, {q_swiz}, {ctx.s_var})])",
                )
            )

    _emit_ready_arrive_and_advance(
        lines,
        outer_ind=outer_ind,
        lane_var=ctx.lane_var,
        ready_mbar=ctx.ready_mbar,
        s_var=ctx.s_var,
        is_two_cta=ctx.is_two_cta,
        leader_rank_var=ctx.leader_rank_var,
        xform_cons_state=ctx.xform_cons_state,
        xform_step_var=ctx.xform_step_var,
    )


def _emit_side_flat_views(
    df: DeviceFunction,
    match: OperandPrologueMatch,
    *,
    lines: list[str],
    pfx: str,
    side_s_vars: Sequence[str | None],
    mma_dt_str: str,
    slice_rows: int,
    n_k_blks: int,
    k_chunks_per_row: int,
    bk: int,
    ab_stages: int,
) -> list[str | None]:
    """Emit flat ``(8, chunks, ab_stages)`` SMEM views for TMA-staged side 2-D
    operands of one prologue side."""
    side_flat_vars: list[str | None] = []
    for i, (sf_leaf, side_s) in enumerate(zip(match.side_2d, side_s_vars, strict=True)):
        if side_s is None:
            side_flat_vars.append(None)
            continue
        sf_var = df.new_var(f"{pfx}_sf_flat_{i}")
        side_flat_vars.append(sf_var)
        sf_dt = (
            mma_dt_str
            if sf_leaf.mode == "sw128"
            else tma_raw_dtype_str(sf_leaf.raw_dtype)
        )
        sf_chunks = (
            slice_rows * n_k_blks * 8
            if sf_leaf.mode == "sw128"
            else slice_rows * k_chunks_per_row
        )
        lines.append(
            f"{sf_var} = cute.make_tensor("
            f"cute.recast_ptr({side_s}, dtype={sf_dt}), "
            f"cute.make_layout((8, {sf_chunks}, {ab_stages}), "
            f"stride=(1, 8, {slice_rows * bk})))"
        )
    return side_flat_vars


def _emit_k_vec_preloads(
    df: DeviceFunction,
    match: OperandPrologueMatch,
    *,
    lines: list[str],
    ind: str,
    pfx: str,
    k_vec_arg_names: Sequence[str],
    batch_exprs: Sequence[str],
    n_k_blks: int,
    k_idx_var: str,
    k_chunks_per_row: int,
    l_chunk_var: str,
) -> list[list[str]]:
    """Preload per-K vectors for one prologue side ahead of ``mbarrier_wait``."""
    k_vec_blk_vars: list[list[str]] = []
    for ki, (kv, kv_arg) in enumerate(zip(match.k_vecs, k_vec_arg_names, strict=True)):
        kv_dt = dtype_str(kv.dtype)
        src_1d = _k_vec_1d_expr(kv_arg, kv, batch_exprs)
        blk_names: list[str] = []
        for kb in range(n_k_blks):
            rv = df.new_var(f"{pfx}_kv_rm{ki}_b{kb}")
            lv = df.new_var(f"{pfx}_kv{ki}_b{kb}")
            chunk_idx = (
                f"({k_idx_var} * cutlass.Int32({k_chunks_per_row}) "
                f"+ cutlass.Int32({kb * 8}) + {l_chunk_var})"
            )
            lines.extend(
                (
                    f"{ind}{rv} = cute.make_rmem_tensor((8,), {kv_dt})",
                    f"{ind}cute.autovec_copy(cute.local_tile({src_1d}, (8,), ({chunk_idx},)), {rv})",
                    f"{ind}{lv} = {rv}.load()",
                )
            )
            blk_names.append(lv)
        k_vec_blk_vars.append(blk_names)
    return k_vec_blk_vars


def _emit_paired_k_sw128_chunks(
    df: DeviceFunction,
    match: OperandPrologueMatch,
    *,
    lines: list[str],
    ind: str,
    pfx: str,
    s_dst_flat_var: str,
    side_arg_names: Sequence[str],
    scalar_locals: dict[Node, str],
    batch_exprs: Sequence[str],
    xt_var: str,
    r_base_var: str,
    pos_var: str,
    l_chunk_var: str,
    s_var: str,
    mn_base_var: str,
    cta_mn: int,
    bk: int,
    mn_size: int,
    mma_dt_str: str,
    raw_dt_str: str,
) -> None:
    """In-place paired-K-half SW128 transform for coupled 2-slot contractions.

    Each thread pairs one 8-element SW128 chunk ``q0`` in the first K half
    ``[0, half_k)`` with its partner ``q1`` in the second K half
    ``[half_k, 2 * half_k)``, loads shared LDG side-2D tables once, evaluates
    both output roots from the single CSE'd FX DAG, and writes both halves back
    into ``s_dst_flat`` in place.
    """
    pk = match.paired_k
    assert pk is not None and match.dag is not None and bk in (64, 128)
    r_p0 = df.new_var(f"{pfx}_pk_rp0")
    r_p1 = df.new_var(f"{pfx}_pk_rp1")
    r_out0 = df.new_var(f"{pfx}_pk_ro0")
    r_out1 = df.new_var(f"{pfx}_pk_ro1")
    lines.extend(
        (
            f"{ind}{r_p0} = cute.make_rmem_tensor((8,), {raw_dt_str})",
            f"{ind}{r_p1} = cute.make_rmem_tensor((8,), {raw_dt_str})",
            f"{ind}{r_out0} = cute.make_rmem_tensor((8,), {mma_dt_str})",
            f"{ind}{r_out1} = cute.make_rmem_tensor((8,), {mma_dt_str})",
        )
    )
    r_sides = [df.new_var(f"{pfx}_pk_rsf{j}") for j in range(len(match.side_2d))]
    for rs, leaf in zip(r_sides, match.side_2d, strict=True):
        lines.append(
            f"{ind}{rs} = cute.make_rmem_tensor((8,), {tma_raw_dtype_str(leaf.raw_dtype)})"
        )
    if bk == 64:
        pk_rbase = df.new_var(f"{pfx}_pk_rb")
        pk_lchk = df.new_var(f"{pfx}_pk_lc")
        pk_pos0 = df.new_var(f"{pfx}_pk_p0")
        pk_pos1 = df.new_var(f"{pfx}_pk_p1")
        lines.extend(
            (
                f"{ind}{pk_rbase} = {xt_var} // cutlass.Int32(4)",
                f"{ind}{pk_lchk} = {xt_var} % cutlass.Int32(4)",
                f"{ind}{pk_pos0} = {pk_lchk} ^ ({pk_rbase} % cutlass.Int32(8))",
                f"{ind}{pk_pos1} = {pk_pos0} ^ cutlass.Int32(4)",
            )
        )
        pk_step = 32
    else:
        pk_rbase = r_base_var
        pk_lchk = l_chunk_var
        pk_pos0 = pos_var
        pk_pos1 = ""
        pk_step = 16
    assert cta_mn % pk_step == 0
    pk_iters = cta_mn // pk_step
    dag_out0_dt = match.dag.output_specs[match.dag_root].actual_dtype
    dag_out1_dt = match.dag.output_specs[pk.dag_1_root].actual_dtype

    for i in range(pk_iters):
        mn_loc = f"({pk_rbase} + cutlass.Int32({i * pk_step}))"
        q0 = f"({mn_loc} * cutlass.Int32(8) + {pk_pos0})"
        if bk == 64:
            q1 = f"({mn_loc} * cutlass.Int32(8) + {pk_pos1})"
        else:
            q1 = (
                f"(({mn_loc} + cutlass.Int32({cta_mn})) * cutlass.Int32(8) + {pk_pos0})"
            )
        p0_ssa = df.new_var(f"{pfx}_pk_x0_i{i}")
        p1_ssa = df.new_var(f"{pfx}_pk_x1_i{i}")
        lines.extend(
            (
                f"{ind}cute.autovec_copy({s_dst_flat_var}[(None, {q0}, {s_var})], {r_p0})",
                f"{ind}cute.autovec_copy({s_dst_flat_var}[(None, {q1}, {s_var})], {r_p1})",
                f"{ind}{p0_ssa} = {r_p0}.load()",
                f"{ind}{p1_ssa} = {r_p1}.load()",
            )
        )
        leaf_vars: dict[Node, str] = {
            **scalar_locals,
            match.primary_2d.load_node: p0_ssa,
            pk.primary_load_1: p1_ssa,
        }
        g_row = f"cutlass.min({mn_base_var} + {mn_loc}, cutlass.Int32({mn_size - 1}))"
        for j, (sf_leaf, rs, sf_arg) in enumerate(
            zip(match.side_2d, r_sides, side_arg_names, strict=True)
        ):
            sf_ssa = df.new_var(f"{pfx}_pk_sf{j}_i{i}")
            s_row = _gmem_row_1d_expr(sf_arg, sf_leaf, g_row, batch_exprs)
            lines.extend(
                (
                    f"{ind}cute.autovec_copy(cute.local_tile({s_row}, (8,), ({pk_lchk},)), {rs})",
                    f"{ind}{sf_ssa} = {_raw_load_to_expr_ssa(sf_leaf.raw_dtype, match.mma_dtype, f'{rs}.load()')}",
                )
            )
            leaf_vars[sf_leaf.load_node] = sf_ssa
        bound = emit_fx_dag(
            match.dag,
            leaf_vars,
            df.new_var,
            lines,
            indent=ind,
            prefix=f"{pfx}_pk_d_i{i}",
        )
        out0 = _final_convert_to_mma(
            bound[match.dag_root], dag_out0_dt, match.mma_dtype
        )
        out1 = _final_convert_to_mma(bound[pk.dag_1_root], dag_out1_dt, match.mma_dtype)
        lines.extend(
            (
                f"{ind}{r_out0}.store({out0})",
                f"{ind}cute.autovec_copy({r_out0}, {s_dst_flat_var}[(None, {q0}, {s_var})])",
                f"{ind}{r_out1}.store({out1})",
                f"{ind}cute.autovec_copy({r_out1}, {s_dst_flat_var}[(None, {q1}, {s_var})])",
            )
        )


def _emit_k_major_sw128_chunks(
    df: DeviceFunction,
    match: OperandPrologueMatch,
    *,
    lines: list[str],
    ind: str,
    pfx: str,
    s_dst_flat_var: str,
    s_raw_view_var: str,
    side_flat_vars: Sequence[str | None],
    raw_arg_name: str,
    side_arg_names: Sequence[str],
    scalar_locals: dict[Node, str],
    hoist_slot_maps: Sequence[dict[Node, str]],
    k_vec_blk_vars: Sequence[Sequence[str]],
    grp_slot_vars: Sequence[Sequence[str]],
    batch_exprs: Sequence[str],
    r_base_var: str,
    pos_var: str,
    l_chunk_var: str,
    s_var: str,
    k_idx_var: str,
    mn_base_var: str,
    coop_j_var: str,
    coop_n: int,
    slice_rows: int,
    step: int,
    iters: int,
    k_chunks_per_row: int,
    mn_size: int,
    mma_dt_str: str,
    raw_dt_str: str,
    side_store_arg_name: str = "",
    quotients: Sequence[Mapping[Node, str]] = (),
) -> None:
    """Shared K-major SW128 chunk-transform loop for ``inplace``, ``row_gather``
    (composed), ``compact_tma`` (1-byte), and K-major ``ldg`` prologues."""
    assert match.dag is not None
    r_out_var = df.new_var(f"{pfx}_r_out")
    lines.append(f"{ind}{r_out_var} = cute.make_rmem_tensor((8,), {mma_dt_str})")
    dag_out_dt = match.dag.output_specs[match.dag_root].actual_dtype
    r_sides = [df.new_var(f"{pfx}_r_sf{j}") for j in range(len(match.side_2d))]
    for rs, leaf in zip(r_sides, match.side_2d, strict=True):
        lines.append(
            f"{ind}{rs} = cute.make_rmem_tensor((8,), {tma_raw_dtype_str(leaf.raw_dtype)})"
        )
    if match.raw_mode == "ldg" and not any(s.mode == "ldg" for s in match.side_2d):
        batch_sz = min(4, iters)
    elif (
        match.raw_mode in ("inplace", "compact_tma", "row_gather")
        and not match.side_2d
        and match.raw_dtype.itemsize <= 2
    ):
        batch_sz = min(4, iters) if match.dag.transcendental_count > 0 else iters
    else:
        batch_sz = 1

    r_p0_batch = [df.new_var(f"{pfx}_r_p0_b{bi}") for bi in range(batch_sz)]
    for rb in r_p0_batch:
        lines.append(f"{ind}{rb} = cute.make_rmem_tensor((8,), {raw_dt_str})")

    for b_start in range(0, iters, batch_sz):
        b_end = min(b_start + batch_sz, iters)
        meta_list: list[tuple[int, int, int, str, str, str, str, str]] = []
        for i in range(b_start, b_end):
            off = step * i
            k_blk = off // slice_rows
            mn_slot = (off % slice_rows) // step
            mn_loc = f"({r_base_var} + cutlass.Int32({mn_slot * step}))"
            k_chk = (
                f"({l_chunk_var} + cutlass.Int32({k_blk * 8}))"
                if k_blk > 0
                else l_chunk_var
            )
            q_sf = (
                f"({r_base_var} + cutlass.Int32({off})) * cutlass.Int32(8) + {pos_var}"
            )
            if coop_n > 1:
                q_dst = (
                    f"({coop_j_var} * cutlass.Int32({slice_rows}) "
                    f"+ {r_base_var} + cutlass.Int32({off})) * cutlass.Int32(8) + {pos_var}"
                )
            else:
                q_dst = q_sf
            q_lin = f"({mn_loc} * cutlass.Int32({k_chunks_per_row}) + {k_chk})"
            meta_list.append((i, k_blk, mn_slot, mn_loc, k_chk, q_dst, q_sf, q_lin))
            rb = r_p0_batch[i - b_start]
            if match.raw_mode == "ldg":
                g_row = f"cutlass.min({mn_base_var} + {mn_loc}, cutlass.Int32({mn_size - 1}))"
                g_k_chk = f"({k_idx_var} * cutlass.Int32({k_chunks_per_row}) + {k_chk})"
                row_1d = _gmem_row_1d_expr(
                    raw_arg_name, match.primary_2d, g_row, batch_exprs
                )
                lines.append(
                    f"{ind}cute.autovec_copy(cute.local_tile({row_1d}, (8,), ({g_k_chk},)), {rb})"
                )
            elif match.raw_mode in ("inplace", "row_gather"):
                lines.append(
                    f"{ind}cute.autovec_copy({s_dst_flat_var}[(None, {q_dst}, {s_var})], {rb})"
                )
            else:
                lines.append(
                    f"{ind}cute.autovec_copy({s_raw_view_var}[(None, {k_chk}, {mn_loc}, {s_var})], {rb})"
                )

        for i, k_blk, mn_slot, mn_loc, k_chk, q_dst, q_sf, q_lin in meta_list:
            rb = r_p0_batch[i - b_start]
            p0_ssa = df.new_var(f"{pfx}_p0_i{i}")
            if match.raw_mode in ("inplace", "row_gather"):
                lines.append(f"{ind}{p0_ssa} = {rb}.load()")
            else:
                lines.append(
                    f"{ind}{p0_ssa} = {_raw_load_to_expr_ssa(match.raw_dtype, match.mma_dtype, f'{rb}.load()')}"
                )

            leaf_vars = {
                **scalar_locals,
                **hoist_slot_maps[mn_slot],
                match.primary_2d.load_node: p0_ssa,
            }
            for j, (sf_leaf, sf_flat, rs, sf_arg) in enumerate(
                zip(
                    match.side_2d,
                    side_flat_vars,
                    r_sides,
                    side_arg_names,
                    strict=True,
                )
            ):
                sf_ssa = df.new_var(f"{pfx}_sf{j}_i{i}")
                if sf_leaf.mode == "sw128":
                    assert sf_flat is not None
                    lines.extend(
                        (
                            f"{ind}cute.autovec_copy({sf_flat}[(None, {q_sf}, {s_var})], {rs})",
                            f"{ind}{sf_ssa} = {rs}.load()",
                        )
                    )
                elif sf_leaf.mode == "compact_tma":
                    assert sf_flat is not None
                    lines.extend(
                        (
                            f"{ind}cute.autovec_copy({sf_flat}[(None, {q_lin}, {s_var})], {rs})",
                            f"{ind}{sf_ssa} = {_raw_load_to_expr_ssa(sf_leaf.raw_dtype, match.mma_dtype, f'{rs}.load()')}",
                        )
                    )
                else:
                    g_row = f"cutlass.min({mn_base_var} + {mn_loc}, cutlass.Int32({mn_size - 1}))"
                    g_k_chk = (
                        f"({k_idx_var} * cutlass.Int32({k_chunks_per_row}) + {k_chk})"
                    )
                    s_row = _gmem_row_1d_expr(sf_arg, sf_leaf, g_row, batch_exprs)
                    lines.extend(
                        (
                            f"{ind}cute.autovec_copy(cute.local_tile({s_row}, (8,), ({g_k_chk},)), {rs})",
                            f"{ind}{sf_ssa} = {_raw_load_to_expr_ssa(sf_leaf.raw_dtype, match.mma_dtype, f'{rs}.load()')}",
                        )
                    )
                leaf_vars[sf_leaf.load_node] = sf_ssa

            for ki, kv in enumerate(match.k_vecs):
                leaf_vars[kv.load_node] = k_vec_blk_vars[ki][k_blk]
            for gi, gv in enumerate(match.group_vecs):
                leaf_vars[gv.load_node] = grp_slot_vars[gi][mn_slot]

            store_val = _eval_prologue_chunk(
                df,
                match,
                lines=lines,
                ind=ind,
                prefix=f"{pfx}_d_i{i}",
                p0_ssa=p0_ssa,
                mn_slot=mn_slot,
                hoist_slot_maps=hoist_slot_maps,
                grp_slot_vars=grp_slot_vars,
                leaf_vars=leaf_vars,
                dag_out_dt=dag_out_dt,
                quotients=quotients[mn_slot] if quotients else None,
            )
            lines.extend(
                (
                    f"{ind}{r_out_var}.store({store_val})",
                    f"{ind}cute.autovec_copy({r_out_var}, {s_dst_flat_var}[(None, {q_dst}, {s_var})])",
                )
            )
            if side_store_arg_name:
                ss_row = f"({mn_base_var} + {mn_loc})"
                ss_k_chk = (
                    f"({k_idx_var} * cutlass.Int32({k_chunks_per_row}) + {k_chk})"
                )
                ss_row_1d = f"({side_store_arg_name})[{ss_row}, None]"
                lines.extend(
                    (
                        f"{ind}if {ss_row} < cutlass.Int32({mn_size}):",
                        f"{ind}    cute.autovec_copy({r_out_var}, cute.local_tile({ss_row_1d}, (8,), ({ss_k_chk},)))",
                    )
                )


def build_operand_prologue_role_stmts(
    df: DeviceFunction,
    match: OperandPrologueMatch,
    *,
    s_dst_var: str,
    s_raw_var: str | None,
    side_s_vars: Sequence[str | None],
    raw_arg_name: str,
    side_arg_names: Sequence[str],
    raw_full_mbar: str,
    ready_mbar: str,
    ab_pipeline: str,
    xform_cons_state: str,
    xform_step_var: str,
    k_vec_arg_names: Sequence[str],
    mn_vec_arg_names: Sequence[str],
    group_vec_arg_names: Sequence[str],
    scalar_locals: dict[Node, str],
    cta_mn: int,
    bk: int,
    ab_stages: int,
    is_two_cta: bool,
    xform_warp_begin: int,
    xform_warps: int,
    mn_size: int,
    k_size: int,
    mn_tile_origin_expr: str,
    mma_slice_linear_var: str,
    batch_exprs: Sequence[str] = (),
    coop_n: int = 1,
    coop_rx_mbar: str = "",
    k_tile_begin_expr: str | None = None,
    k_tile_end_expr: str | None = None,
    gather_idx_arg_name: str = "",
    xform_issue_state: str = "",
    secondary: DualPrologueBArgs | None = None,
    side_store_arg_name: str = "",
    other_tile_origin_expr: str = "",
) -> list[ast.stmt]:
    """Unified side-parameterized transform-warp emitter for operand A,
    operand B, ``cp.async`` row-gather (bare or composed), and simultaneous
    dual A+B ``inplace`` prologues across ``compact_tma``, ``ldg``, MN-major,
    batched 3-D/4-D, K-contiguous packed 4-bit, ``coop_n=2``, and split-K."""
    assert cta_mn in (8, 16, 32, 64, 128, 256) and bk in (64, 128)
    assert match.raw_mode == "tma_shifted" or k_size % bk == 0
    k_tiles = (
        match.tma_shifted.total_k_tiles(bk)
        if match.tma_shifted is not None
        else (k_size + bk - 1) // bk
    )
    groups = 1 if match.raw_mode == "tma_shifted" else xform_groups(xform_warps)
    threads_per_group = 32 * xform_warps // groups
    pfx = "_ap" if match.side == "A" else "_bp"
    mma_dt_str = dtype_str(match.mma_dtype)
    raw_dt_str = tma_raw_dtype_str(match.raw_dtype)

    tidx_var = df.new_var(f"{pfx}_tidx")
    xt_var = df.new_var(f"{pfx}_xt")
    grp_var = df.new_var(f"{pfx}_grp")
    lane_var = df.new_var(f"{pfx}_lane")
    s_dst_flat_var = df.new_var(f"{pfx}_sdst_flat")
    leader_rank_var = df.new_var(f"{pfx}_leader_rank")
    k_idx_var = df.new_var(f"{pfx}_k")
    s_var = df.new_var(f"{pfx}_s")
    mn_base_var = df.new_var(f"{pfx}_mn_base")
    coop_j_var = df.new_var(f"{pfx}_coop_j") if coop_n > 1 else ""
    peer_rank_var = df.new_var(f"{pfx}_peer_rank") if coop_n > 1 else ""

    n_k_blks = bk // 64
    slice_rows = cta_mn // coop_n if coop_n > 1 else cta_mn
    total_rows = slice_rows * n_k_blks
    stage_elems = cta_mn * bk
    slice_elems = slice_rows * bk
    slice_bytes = slice_elems * match.mma_dtype.itemsize
    total_chunks = cta_mn * n_k_blks * 8

    lines: list[str] = [
        (
            f"{tidx_var} = cutlass.Int32(cute.arch.thread_idx()[0]) "
            "+ cutlass.Int32(cute.arch.thread_idx()[1]) * cutlass.Int32(32) "
            f"- cutlass.Int32({32 * xform_warp_begin})"
        )
    ]
    if groups > 1:
        lines.extend(
            (
                f"{grp_var} = {tidx_var} // cutlass.Int32({threads_per_group})",
                f"{xt_var} = {tidx_var} % cutlass.Int32({threads_per_group})",
            )
        )
    else:
        lines.append(f"{xt_var} = {tidx_var}")
    lines.append(f"{lane_var} = {xt_var} % cutlass.Int32(32)")
    if is_two_cta:
        lines.append(
            f"{leader_rank_var} = "
            "(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) "
            "// cutlass.Int32(2)) * cutlass.Int32(2)"
        )
    if coop_n > 1:
        assert coop_n == 2 and is_two_cta and match.side == "A"
        lines.extend(
            (
                (
                    f"{coop_j_var} = cute.arch.make_warp_uniform("
                    "cute.arch.block_idx_in_cluster()) // cutlass.Int32(2)"
                ),
                (
                    f"{peer_rank_var} = cute.arch.make_warp_uniform("
                    "cute.arch.block_idx_in_cluster()) ^ cutlass.Int32(2)"
                ),
            )
        )

    rg = match.row_gather
    is_tma_shifted = match.raw_mode == "tma_shifted"
    if not is_tma_shifted and (rg is None or not rg.identity_only):
        lines.append(
            f"{s_dst_flat_var} = cute.make_tensor("
            f"cute.recast_ptr({s_dst_var}, dtype={mma_dt_str}), "
            f"cute.make_layout((8, {total_chunks}, {ab_stages}), "
            f"stride=(1, 8, {stage_elems})))"
        )

    base_expr = (
        f"({mn_tile_origin_expr}) + cutlass.Int32({mma_slice_linear_var}) * cutlass.Int32({cta_mn})"
        if is_two_cta
        else mn_tile_origin_expr
    )
    if coop_n > 1:
        base_expr = f"({base_expr}) + {coop_j_var} * cutlass.Int32({slice_rows})"
    need_mn_base = (
        rg is not None
        or bool(match.mn_vecs)
        or bool(match.group_vecs)
        or match.raw_mode == "ldg"
        or any(m == "ldg" for m in match.side_2d_modes)
    )
    if need_mn_base:
        lines.append(f"{mn_base_var} = {base_expr}")

    if is_tma_shifted:
        ts = match.tma_shifted
        assert ts is not None and groups == 1 and coop_n == 1
        full_step = threads_per_group // 8
        assert slice_rows >= full_step and slice_rows % full_step == 0
        step = full_step
        mn_slots = slice_rows // step
        bm_full = cta_mn * (2 if is_two_cta else 1)
        stage_bytes = stage_elems * 2
        chunk_bytes = cta_mn * 128
        r_base_ts = df.new_var("_ts_rbase")
        l_chk_ts = df.new_var("_ts_lchk")
        pos_ts = df.new_var("_ts_pos")
        s_base_ts = df.new_var("_ts_sA_base")
        dsh_ts = df.new_var("_ts_dsh")
        kend_ts = df.new_var("_ts_kend")
        lines.extend(
            (
                f"{r_base_ts} = {xt_var} // cutlass.Int32(8)",
                f"{l_chk_ts} = {xt_var} % cutlass.Int32(8)",
                f"{pos_ts} = {l_chk_ts} ^ ({r_base_ts} % cutlass.Int32(8))",
                (
                    f"{s_base_ts} = cutlass.Int32(cute.recast_ptr({s_dst_var}, dtype=cutlass.Uint8).toint()) "
                    f"+ {r_base_ts} * cutlass.Int32(128) + {pos_ts} * cutlass.Int32(16)"
                ),
            )
        )
        if ts.row_group == 1:
            lines.append(f"{dsh_ts} = cutlass.Int32({ts.base_shift})")
        else:
            n_gb = (mn_size // ts.row_group) // bm_full
            rj_ts = df.new_var("_ts_rj")
            lines.extend(
                (
                    f"{rj_ts} = (({mn_tile_origin_expr}) // cutlass.Int32({bm_full})) // cutlass.Int32({n_gb})",
                    f"{dsh_ts} = ({rj_ts} * cutlass.Int32({ts.k_extent})) % cutlass.Int32(8)",
                )
            )
        lines.append(f"{kend_ts} = cutlass.Int32({ts.k_extent}) + {dsh_ts}")
        k_lo = k_tile_begin_expr or "cutlass.Int32(0)"
        k_hi = k_tile_end_expr or f"cutlass.Int32({k_tiles})"
        last_full_k = ts.k_extent // bk
        arrive_ts = (
            f"cute.arch.mbarrier_arrive({ready_mbar} + {s_var}, {leader_rank_var})"
            if is_two_cta
            else f"cute.arch.mbarrier_arrive({ready_mbar} + {s_var})"
        )
        lines.extend(
            (
                f"for {k_idx_var} in cutlass.range({k_lo}, {k_hi}, 1, unroll=1):",
                f"    {s_var} = {xform_cons_state}.index",
                f"    cute.arch.mbarrier_wait({raw_full_mbar} + {s_var}, {xform_cons_state}.phase)",
                # Zero-cost on interior K-tiles: only K-tile 0 (leading < dsh)
                # and trailing K-tiles >= K // bk (trailing >= K + dsh) can hold
                # adjacent rows' / parent columns' inf/NaN bits.
                f"    if {k_idx_var} == cutlass.Int32(0) or {k_idx_var} >= cutlass.Int32({last_full_k}):",
            )
        )
        dst_ts = df.new_var("_ts_dst")
        lines.append(
            f"        {dst_ts} = {s_base_ts} + {s_var} * cutlass.Int32({stage_bytes})"
        )
        for c in range(n_k_blks):
            ke_ts = df.new_var(f"_ts_ke_{c}")
            lines.extend(
                (
                    (
                        f"        {ke_ts} = {k_idx_var} * cutlass.Int32({bk}) "
                        f"+ cutlass.Int32({c * 64}) + {l_chk_ts} * cutlass.Int32(8)"
                    ),
                    f"        if {ke_ts} < {dsh_ts} or {ke_ts} + cutlass.Int32(8) > {kend_ts}:",
                )
            )
            lo_ts = df.new_var(f"_ts_lo_{c}")
            hi_ts = df.new_var(f"_ts_hi_{c}")
            lines.extend(
                (
                    f"            {lo_ts} = {dsh_ts} - {ke_ts}",
                    f"            {hi_ts} = {kend_ts} - {ke_ts}",
                )
            )
            for ms in range(mn_slots):
                off_b = c * chunk_bytes + ms * step * 128
                dst_e = f"{dst_ts} + cutlass.Int32({off_b})" if off_b > 0 else dst_ts
                w0, w1, w2, w3 = (df.new_var(f"_ts_w{j}_{c}_{ms}") for j in range(4))
                lines.extend(
                    (
                        f"            {w0}, {w1}, {w2}, {w3} = _cute_lds_v4_b32({dst_e})",
                        (
                            f"            {w0}, {w1}, {w2}, {w3} = _cute_mask_range_u4_b16("
                            f"{w0}, {w1}, {w2}, {w3}, {lo_ts}, {hi_ts})"
                        ),
                        f"            _cute_sts_v4_b32({dst_e}, {w0}, {w1}, {w2}, {w3})",
                    )
                )
        lines.extend(
            (
                '        cute.arch.fence_proxy("async.shared", space="cta")',
                "        cute.arch.sync_warp()",
                f"    if {lane_var} == cutlass.Int32(0):",
                f"        {arrive_ts}",
                f"    {xform_cons_state}.advance()",
            )
        )
        return ast.parse("\n".join(lines)).body

    if match.is_mn_major and match.raw_mode == "inplace":
        _emit_operand_mn_major_inplace_role_stmts(
            df=df,
            match=match,
            lines=lines,
            pfx=pfx,
            xt_var=xt_var,
            grp_var=grp_var,
            lane_var=lane_var,
            s_dst_var=s_dst_var,
            s_dst_flat_var=s_dst_flat_var,
            side_smem_vars=side_s_vars,
            raw_full_mbar=raw_full_mbar,
            ready_mbar=ready_mbar,
            ab_pipeline=ab_pipeline,
            xform_cons_state=xform_cons_state,
            xform_step_var=xform_step_var,
            leader_rank_var=leader_rank_var,
            k_idx_var=k_idx_var,
            s_var=s_var,
            scalar_locals=scalar_locals,
            cta_mn=cta_mn,
            bk=bk,
            k_tiles=k_tiles,
            ab_stages=ab_stages,
            groups=groups,
            threads_per_group=threads_per_group,
            is_two_cta=is_two_cta,
            mma_dt_str=mma_dt_str,
            k_tile_begin_expr=k_tile_begin_expr,
            k_tile_end_expr=k_tile_end_expr,
        )
        return ast.parse("\n".join(lines)).body

    if match.is_mn_major:
        _emit_operand_mn_major_role_stmts(
            _PrologueEmitCtx(
                df=df,
                match=match,
                lines=lines,
                pfx=pfx,
                xt_var=xt_var,
                grp_var=grp_var,
                lane_var=lane_var,
                s_dst_flat_var=s_dst_flat_var,
                s_raw_var=s_raw_var if match.raw_mode == "compact_tma" else None,
                raw_arg_name=raw_arg_name,
                side_arg_names=side_arg_names,
                raw_full_mbar=raw_full_mbar,
                ready_mbar=ready_mbar,
                ab_pipeline=ab_pipeline,
                xform_cons_state=xform_cons_state,
                xform_step_var=xform_step_var,
                leader_rank_var=leader_rank_var,
                k_idx_var=k_idx_var,
                s_var=s_var,
                mn_base_var=mn_base_var,
                mn_vec_arg_names=mn_vec_arg_names,
                k_vec_arg_names=k_vec_arg_names,
                group_vec_arg_names=group_vec_arg_names,
                batch_exprs=batch_exprs,
                scalar_locals=scalar_locals,
                cta_mn=cta_mn,
                bk=bk,
                k_tiles=k_tiles,
                ab_stages=ab_stages,
                groups=groups,
                threads_per_group=threads_per_group,
                is_two_cta=is_two_cta,
                mn_size=mn_size,
                k_size=k_size,
                mma_dt_str=mma_dt_str,
                raw_dt_str=raw_dt_str,
                k_tile_begin_expr=k_tile_begin_expr,
                k_tile_end_expr=k_tile_end_expr,
            )
        )
        return ast.parse("\n".join(lines)).body

    # K-major path (inplace SW128, row_gather, compact_tma 1B / packed-int4,
    # K-major LDG, and simultaneous dual A+B inplace).
    full_step = threads_per_group // 8
    narrow_active_guard = slice_rows < full_step
    step = slice_rows if narrow_active_guard else full_step
    assert total_rows % step == 0 and slice_rows % step == 0
    iters = total_rows // step
    mn_slots = slice_rows // step
    k_chunks_per_row = bk // 8

    r_base_var = df.new_var(f"{pfx}_rbase")
    pos_var = df.new_var(f"{pfx}_pos")
    l_chunk_var = df.new_var(f"{pfx}_lchk")
    lines.extend(
        (
            f"{r_base_var} = {xt_var} // cutlass.Int32(8)",
            f"{pos_var} = {xt_var} % cutlass.Int32(8)",
            f"{l_chunk_var} = {pos_var} ^ ({r_base_var} % cutlass.Int32(8))",
        )
    )

    # Row-gather preload: compute source byte addresses and OOB zero-fill byte
    # counts once per output tile outside the K loop.
    rg_swz_var = ""
    rg_s_base_var = ""
    rg_rowaddr_var = ""
    rg_nbytes_var = ""
    rg_pending_var = ""
    rg_cp_lag = 0
    if rg is not None:
        assert groups == 1 and step == 16 and gather_idx_arg_name and xform_issue_state
        itemsize = rg.x_dtype.itemsize
        row_stride_bytes = rg.x_stride0 * itemsize
        rg_cp_lag = (
            min(2, ab_stages - 1)
            if (rg.identity_only and k_tiles > 2 and k_tile_begin_expr is None)
            else 0
        )
        rg_swz_var = df.new_var("_ag_swz")
        rg_x_base_var = df.new_var("_ag_x_base")
        rg_s_base_var = df.new_var("_ag_sA_base")
        rg_rowaddr_var = df.new_var("_ag_rowaddr")
        rg_nbytes_var = df.new_var("_ag_nbytes")
        # (the type of a tile's offset, which both sides of a select have to give)
        integer = CompileEnvironment.current().index_type()
        lines.extend(
            (
                f"{rg_swz_var} = {l_chunk_var} * cutlass.Int32(16)",
                f"{rg_x_base_var} = cutlass.Int64({raw_arg_name}.iterator.toint())",
                f"{rg_s_base_var} = cutlass.Int32(cute.recast_ptr({s_dst_var}, dtype=cutlass.Uint8).toint())",
                f"{rg_rowaddr_var} = cute.make_rmem_tensor(({mn_slots},), cutlass.Int64)",
                f"{rg_nbytes_var} = cute.make_rmem_tensor(({mn_slots},), cutlass.Int32)",
            )
        )
        for ms in range(mn_slots):
            mr_v = df.new_var(f"_ag_mr_{ms}")
            inm_v = df.new_var(f"_ag_inm_{ms}")
            msafe_v = df.new_var(f"_ag_msafe_{ms}")
            rraw_v = df.new_var(f"_ag_rraw_{ms}")
            rok_v = df.new_var(f"_ag_rok_{ms}")
            rsafe_v = df.new_var(f"_ag_rsafe_{ms}")
            idx_load_expr = (
                f"({gather_idx_arg_name}.iterator + cutlass.Int64({msafe_v}) "
                f"* cutlass.Int64({rg.idx_stride0})).load()"
                if rg.idx_stride0 != 1
                else f"{gather_idx_arg_name}[{msafe_v}]"
            )
            lines.extend(
                (
                    f"{mr_v} = {mn_base_var} + {r_base_var} + cutlass.Int32({ms * step})",
                    f"{inm_v} = {mr_v} < cutlass.Int32({mn_size})",
                    f"{msafe_v} = cutlass.select_({inm_v}, {mr_v}, {integer}(0))",
                    f"{rraw_v} = cutlass.Int64({idx_load_expr})",
                    (
                        f"{rok_v} = {inm_v} & ({rraw_v} >= cutlass.Int64(0)) "
                        f"& ({rraw_v} < cutlass.Int64({rg.mn_src_size}))"
                    ),
                    f"{rsafe_v} = cutlass.select_({rok_v}, {rraw_v}, cutlass.Int64(0))",
                    f"{rg_nbytes_var}[{ms}] = cutlass.select_({rok_v}, cutlass.Int32(16), cutlass.Int32(0))",
                    (
                        f"{rg_rowaddr_var}[{ms}] = {rg_x_base_var} "
                        f"+ {rsafe_v} * cutlass.Int64({row_stride_bytes}) "
                        f"+ cutlass.Int64({pos_var} * cutlass.Int32(16))"
                    ),
                )
            )
        if rg_cp_lag > 0:
            rg_pending_var = df.new_var("_ag_pending")
            lines.append(f"{rg_pending_var} = cutlass.Int32(0)")

    side_flat_vars = _emit_side_flat_views(
        df,
        match,
        lines=lines,
        pfx=pfx,
        side_s_vars=side_s_vars,
        mma_dt_str=mma_dt_str,
        slice_rows=slice_rows,
        n_k_blks=n_k_blks,
        k_chunks_per_row=k_chunks_per_row,
        bk=bk,
        ab_stages=ab_stages,
    )

    s_raw_view_var = ""
    if match.raw_mode == "compact_tma":
        assert s_raw_var is not None
        s_raw_view_var = df.new_var(f"{pfx}_sraw_view")
        if match.is_packed_int4:
            words_per_row = bk // 8
            lines.append(
                f"{s_raw_view_var} = cute.make_tensor("
                f"cute.recast_ptr({s_raw_var}, dtype=cutlass.Uint32), "
                f"cute.make_layout(({words_per_row}, {cta_mn}, {ab_stages}), "
                f"stride=(1, {words_per_row}, {cta_mn * words_per_row})))"
            )
        else:
            lines.append(
                f"{s_raw_view_var} = cute.make_tensor("
                f"cute.recast_ptr({s_raw_var}, dtype={raw_dt_str}), "
                f"cute.make_layout((8, {k_chunks_per_row}, {cta_mn}, {ab_stages}), "
                f"stride=(1, 8, {bk}, {cta_mn * bk})))"
            )

    hoist_slot_maps = (
        _emit_mn_vec_preload_and_hoist(
            df,
            match,
            lines=lines,
            pfx=pfx,
            mn_base_var=mn_base_var,
            mn_local_base_var=r_base_var,
            mn_step=step,
            mn_slots=mn_slots,
            mn_size=mn_size,
            mn_vec_arg_names=mn_vec_arg_names,
            batch_exprs=batch_exprs,
            scalar_locals=scalar_locals,
        )
        if rg is None or not rg.identity_only
        else [{} for _ in range(mn_slots)]
    )
    # (Tiles that store the operand too have a loop of their own.)
    splits_tiles = bool(side_store_arg_name and other_tile_origin_expr)
    reciprocals = (
        ("", [])
        if splits_tiles
        else _emit_row_reciprocals(
            df,
            match,
            lines=lines,
            pfx=pfx,
            scalar_locals=scalar_locals,
            hoist_slot_maps=hoist_slot_maps,
        )
    )

    # Optional simultaneous operand-B prologue tile setup (dual A+B inplace).
    s_dst_b_flat_var = ""
    mn_base_b_var = ""
    side_flat_vars_b: list[str | None] = []
    hoist_slot_maps_b: list[dict[Node, str]] = []
    reciprocals_b: tuple[str, list[dict[Node, str]]] = "", []
    b_narrow_guard = False
    b_step = full_step
    b_iters = 0
    b_mn_slots = 0
    if secondary is not None:
        bm = secondary.match
        assert bm.raw_mode == "inplace" and not bm.is_mn_major
        b_narrow_guard = secondary.cta_mn < full_step
        b_step = secondary.cta_mn if b_narrow_guard else full_step
        b_total_rows = secondary.cta_mn * n_k_blks
        assert b_total_rows % b_step == 0 and secondary.cta_mn % b_step == 0
        b_iters = b_total_rows // b_step
        b_mn_slots = secondary.cta_mn // b_step
        s_dst_b_flat_var = df.new_var("_bp_sdst_flat")
        lines.append(
            f"{s_dst_b_flat_var} = cute.make_tensor("
            f"cute.recast_ptr({secondary.s_dst_var}, dtype={mma_dt_str}), "
            f"cute.make_layout((8, {b_total_rows * 8}, {ab_stages}), "
            f"stride=(1, 8, {secondary.cta_mn * bk})))"
        )
        need_mn_base_b = (
            bool(bm.mn_vecs)
            or bool(bm.group_vecs)
            or any(m == "ldg" for m in bm.side_2d_modes)
        )
        if need_mn_base_b:
            mn_base_b_var = df.new_var("_bp_mn_base")
            b_base_expr = (
                f"({secondary.mn_tile_origin_expr}) + cutlass.Int32({mma_slice_linear_var}) * cutlass.Int32({secondary.cta_mn})"
                if is_two_cta
                else secondary.mn_tile_origin_expr
            )
            lines.append(f"{mn_base_b_var} = {b_base_expr}")
        side_flat_vars_b = _emit_side_flat_views(
            df,
            bm,
            lines=lines,
            pfx="_bp",
            side_s_vars=secondary.side_s_vars,
            mma_dt_str=mma_dt_str,
            slice_rows=secondary.cta_mn,
            n_k_blks=n_k_blks,
            k_chunks_per_row=k_chunks_per_row,
            bk=bk,
            ab_stages=ab_stages,
        )
        hoist_slot_maps_b = _emit_mn_vec_preload_and_hoist(
            df,
            bm,
            lines=lines,
            pfx="_bp",
            mn_base_var=mn_base_b_var,
            mn_local_base_var=r_base_var,
            mn_step=b_step,
            mn_slots=b_mn_slots,
            mn_size=bm.mn_size,
            mn_vec_arg_names=secondary.mn_vec_arg_names,
            batch_exprs=batch_exprs,
            scalar_locals=secondary.scalar_locals,
        )
        reciprocals_b = _emit_row_reciprocals(
            df,
            bm,
            lines=lines,
            pfx="_bp",
            scalar_locals=secondary.scalar_locals,
            hoist_slot_maps=hoist_slot_maps_b,
        )

    k_lo = k_tile_begin_expr or "cutlass.Int32(0)"
    k_hi = k_tile_end_expr or f"cutlass.Int32({k_tiles})"
    lines.append(f"for {k_idx_var} in cutlass.range({k_lo}, {k_hi}, 1, unroll=1):")
    ind = "    "
    if rg is not None:
        is_var = df.new_var("_ag_is")
        dst0_var = df.new_var("_ag_dst0")
        kb_var = df.new_var("_ag_kb")
        itemsize = rg.x_dtype.itemsize
        stage_bytes = stage_elems * itemsize
        chunk_bytes = cta_mn * 128
        lines.extend(
            (
                f"{ind}{is_var} = {xform_issue_state}.index",
                f"{ind}{ab_pipeline}.sync_object_empty.wait({is_var}, {xform_issue_state}.phase)",
                (
                    f"{ind}{dst0_var} = {rg_s_base_var} + {is_var} * cutlass.Int32({stage_bytes}) "
                    f"+ {r_base_var} * cutlass.Int32(128) + {rg_swz_var}"
                ),
                f"{ind}{kb_var} = cutlass.Int64({k_idx_var}) * cutlass.Int64({bk * itemsize})",
            )
        )
        for c in range(n_k_blks):
            for ms in range(mn_slots):
                dst_off = c * chunk_bytes + ms * step * 128
                src_off = c * 64 * itemsize
                lines.append(
                    f"{ind}_cute_ring_cp_async_16_zfill("
                    f"{dst0_var} + cutlass.Int32({dst_off}), "
                    f"{rg_rowaddr_var}[{ms}] + {kb_var} + cutlass.Int64({src_off}), "
                    f"{rg_nbytes_var}[{ms}])"
                )
        lines.extend(
            (
                f"{ind}cute.arch.cp_async_commit_group()",
                f"{ind}{xform_issue_state}.advance()",
            )
        )
        if rg.identity_only:
            arrive_stmt = (
                f"cute.arch.mbarrier_arrive({ready_mbar} + {{st}}.index, {leader_rank_var})"
                if is_two_cta
                else f"cute.arch.mbarrier_arrive({ready_mbar} + {{st}}.index)"
            )
            if rg_cp_lag > 0:
                drain_var = df.new_var("_ag_dr")
                lines.extend(
                    (
                        f"{ind}if {rg_pending_var} == cutlass.Int32({rg_cp_lag}):",
                        f"{ind}    cute.arch.cp_async_wait_group({rg_cp_lag})",
                        f'{ind}    cute.arch.fence_proxy("async.shared", space="cta")',
                        f"{ind}    cute.arch.sync_warp()",
                        f"{ind}    if {lane_var} == cutlass.Int32(0):",
                        f"{ind}        {arrive_stmt.format(st=xform_cons_state)}",
                        f"{ind}    {xform_cons_state}.advance()",
                        f"{ind}else:",
                        f"{ind}    {rg_pending_var} = {rg_pending_var} + cutlass.Int32(1)",
                        "cute.arch.cp_async_wait_group(0)",
                        'cute.arch.fence_proxy("async.shared", space="cta")',
                        "cute.arch.sync_warp()",
                        f"for {drain_var} in cutlass.range(cutlass.Int32(0), {rg_pending_var}, 1, unroll=1):",
                        f"    if {lane_var} == cutlass.Int32(0):",
                        f"        {arrive_stmt.format(st=xform_cons_state)}",
                        f"    {xform_cons_state}.advance()",
                    )
                )
            else:
                lines.extend(
                    (
                        f"{ind}cute.arch.cp_async_wait_group(0)",
                        f'{ind}cute.arch.fence_proxy("async.shared", space="cta")',
                        f"{ind}cute.arch.sync_warp()",
                        f"{ind}if {lane_var} == cutlass.Int32(0):",
                        f"{ind}    {arrive_stmt.format(st=xform_cons_state)}",
                        f"{ind}{xform_cons_state}.advance()",
                    )
                )
            return ast.parse("\n".join(lines)).body

    lines.append(f"{ind}{s_var} = {xform_cons_state}.index")
    if groups > 1:
        lines.append(
            f"{ind}if ({xform_step_var} % cutlass.Int32({groups})) == {grp_var}:"
        )
        ind = "        "
        lines.extend(
            wait_for_other_group(ind, ab_pipeline, xform_cons_state, ab_stages, groups)
        )

    # Preload per-K vectors and group scales BEFORE waiting on raw_full_mbar.
    k_vec_blk_vars = _emit_k_vec_preloads(
        df,
        match,
        lines=lines,
        ind=ind,
        pfx=pfx,
        k_vec_arg_names=k_vec_arg_names,
        batch_exprs=batch_exprs,
        n_k_blks=n_k_blks,
        k_idx_var=k_idx_var,
        k_chunks_per_row=k_chunks_per_row,
        l_chunk_var=l_chunk_var,
    )
    grp_slot_vars = _emit_group_vec_preloads(
        df,
        match,
        lines=lines,
        ind=ind,
        pfx=pfx,
        k_idx_var=k_idx_var,
        bk=bk,
        mn_base_var=mn_base_var,
        mn_local_base_var=r_base_var,
        mn_step=step,
        mn_slots=mn_slots,
        mn_size=mn_size,
        group_vec_arg_names=group_vec_arg_names,
    )
    k_vec_blk_vars_b: list[list[str]] = []
    grp_slot_vars_b: list[list[str]] = []
    if secondary is not None:
        k_vec_blk_vars_b = _emit_k_vec_preloads(
            df,
            secondary.match,
            lines=lines,
            ind=ind,
            pfx="_bp",
            k_vec_arg_names=secondary.k_vec_arg_names,
            batch_exprs=batch_exprs,
            n_k_blks=n_k_blks,
            k_idx_var=k_idx_var,
            k_chunks_per_row=k_chunks_per_row,
            l_chunk_var=l_chunk_var,
        )
        grp_slot_vars_b = _emit_group_vec_preloads(
            df,
            secondary.match,
            lines=lines,
            ind=ind,
            pfx="_bp",
            k_idx_var=k_idx_var,
            bk=bk,
            mn_base_var=mn_base_b_var,
            mn_local_base_var=r_base_var,
            mn_step=b_step,
            mn_slots=b_mn_slots,
            mn_size=secondary.match.mn_size,
            group_vec_arg_names=secondary.group_vec_arg_names,
        )

    if rg is not None:
        # Complete cp.async writes into the generic shared proxy and synchronize
        # the warp before the composed transform reads physical chunk ``pos``
        # (which another lane in the same 8-lane row group wrote whenever
        # ``r_base % 8 != 0``). Wait on ``raw_full_mbar`` only when side 2-D
        # operands are TMA-staged.
        lines.extend(
            (
                f"{ind}cute.arch.cp_async_wait_group(0)",
                f"{ind}cute.arch.fence_proxy('async.shared', space='cta')",
                f"{ind}cute.arch.sync_warp()",
            )
        )
        if any(v is not None for v in side_flat_vars):
            lines.append(
                f"{ind}cute.arch.mbarrier_wait({raw_full_mbar} + {s_var}, {xform_cons_state}.phase)"
            )
    else:
        lines.append(
            f"{ind}cute.arch.mbarrier_wait({raw_full_mbar} + {s_var}, {xform_cons_state}.phase)"
        )

    outer_ind = ind
    a_ind = ind
    if narrow_active_guard:
        lines.append(f"{ind}if {r_base_var} < cutlass.Int32({slice_rows}):")
        a_ind = ind + "    "

    if match.is_packed_int4:
        assert match.nibble_unpack is not None and match.dag is not None
        r_out_var = df.new_var(f"{pfx}_r_out")
        lines.append(f"{a_ind}{r_out_var} = cute.make_rmem_tensor((8,), {mma_dt_str})")
        dag_out_dt = match.dag.output_specs[match.dag_root].actual_dtype
        nib = match.nibble_unpack
        w32_vars = [df.new_var(f"{pfx}_w32_i{i}") for i in range(iters)]
        for i in range(iters):
            off = step * i
            k_blk = off // cta_mn
            mn_loc = f"({r_base_var} + cutlass.Int32({off % cta_mn}))"
            k_chk = f"(cutlass.Int32({k_blk * 8}) + {l_chunk_var})"
            if match.raw_mode == "compact_tma":
                lines.append(
                    f"{a_ind}{w32_vars[i]} = {s_raw_view_var}[({k_chk}, {mn_loc}, {s_var})]"
                )
            else:
                g_row = f"cutlass.min({mn_base_var} + {mn_loc}, cutlass.Int32({mn_size - 1}))"
                g_w32_idx = (
                    f"({k_idx_var} * cutlass.Int32({k_chunks_per_row}) + {k_chk})"
                )
                row_u8 = _gmem_row_1d_expr(
                    raw_arg_name, match.primary_2d, g_row, batch_exprs
                )
                u32_row = (
                    f"cute.make_tensor("
                    f"cute.recast_ptr(({row_u8}).iterator, dtype=cutlass.Uint32), "
                    f"cute.make_layout(({k_size // 8},), stride=(1,)))"
                )
                lines.append(f"{a_ind}{w32_vars[i]} = ({u32_row})[{g_w32_idx}]")

        for i in range(iters):
            off = step * i
            mn_slot = (off % cta_mn) // step
            q_dst = (
                f"({r_base_var} + cutlass.Int32({off})) * cutlass.Int32(8) + {pos_var}"
            )
            w32_v = w32_vars[i]
            u4_v = df.new_var(f"{pfx}_u4_i{i}")
            if nib.fast_kind == "sym8_bf16":
                sc_leaf = match.group_vecs[nib.scale_group_idx]
                sc_v = grp_slot_vars[nib.scale_group_idx][mn_slot]
                lines.append(f"{a_ind}{u4_v} = _cute_u4sym_x8_to_bf16x8({w32_v})")
                store_val = (
                    f"({u4_v} * {sc_v})"
                    if sc_leaf.dtype is torch.bfloat16
                    else _final_convert_to_mma(
                        f"({u4_v}.to(cutlass.Float32) * cutlass.Float32({sc_v}))",
                        torch.float32,
                        match.mma_dtype,
                    )
                )
            elif nib.fast_kind == "u4_bias128_bf16":
                sc_leaf = match.group_vecs[nib.scale_group_idx]
                zp_leaf = match.group_vecs[nib.zp_group_idx]
                sc_v = grp_slot_vars[nib.scale_group_idx][mn_slot]
                zp_v = grp_slot_vars[nib.zp_group_idx][mn_slot]
                lines.append(f"{a_ind}{u4_v} = _cute_u4_x8_to_bf16x8_bias128({w32_v})")
                store_val = (
                    f"((({u4_v} - cutlass.BFloat16(128.0)) - cutlass.BFloat16({zp_v})) * {sc_v})"
                    if sc_leaf.dtype is torch.bfloat16
                    and zp_leaf.dtype in (torch.uint8, torch.int8)
                    else _final_convert_to_mma(
                        f"((({u4_v}.to(cutlass.Float32) - cutlass.Float32(128.0)) "
                        f"- cutlass.Float32({zp_v})) * cutlass.Float32({sc_v}))",
                        torch.float32,
                        match.mma_dtype,
                    )
                )
            else:
                nib_u8 = df.new_var(f"{pfx}_nibu8_i{i}")
                lines.extend(
                    (
                        f"{a_ind}{u4_v} = _cute_u4_x8_to_bf16x8_bias128({w32_v})",
                        f"{a_ind}{nib_u8} = ({u4_v} - cutlass.BFloat16(128.0)).to(cutlass.Int32).to(cutlass.Uint8)",
                    )
                )
                leaf_vars: dict[Node, str] = {
                    **scalar_locals,
                    **hoist_slot_maps[mn_slot],
                    nib.lo_nibble_node: nib_u8,
                }
                for gi, gv in enumerate(match.group_vecs):
                    leaf_vars[gv.load_node] = grp_slot_vars[gi][mn_slot]
                bound = emit_fx_dag(
                    match.dag,
                    leaf_vars,
                    df.new_var,
                    lines,
                    indent=a_ind,
                    prefix=f"{pfx}_d_i{i}",
                )
                store_val = _final_convert_to_mma(
                    bound[match.dag_root], dag_out_dt, match.mma_dtype
                )
            lines.extend(
                (
                    f"{a_ind}{r_out_var}.store({store_val})",
                    f"{a_ind}cute.autovec_copy({r_out_var}, {s_dst_flat_var}[(None, {q_dst}, {s_var})])",
                )
            )
    elif match.paired_k is not None:
        _emit_paired_k_sw128_chunks(
            df,
            match,
            lines=lines,
            ind=a_ind,
            pfx=pfx,
            s_dst_flat_var=s_dst_flat_var,
            side_arg_names=side_arg_names,
            scalar_locals=scalar_locals,
            batch_exprs=batch_exprs,
            xt_var=xt_var,
            r_base_var=r_base_var,
            pos_var=pos_var,
            l_chunk_var=l_chunk_var,
            s_var=s_var,
            mn_base_var=mn_base_var,
            cta_mn=cta_mn,
            bk=bk,
            mn_size=mn_size,
            mma_dt_str=mma_dt_str,
            raw_dt_str=raw_dt_str,
        )
    else:
        emit_chunks = functools.partial(
            _emit_k_major_sw128_chunks,
            df,
            match,
            lines=lines,
            s_dst_flat_var=s_dst_flat_var,
            s_raw_view_var=s_raw_view_var,
            side_flat_vars=side_flat_vars,
            raw_arg_name=raw_arg_name,
            side_arg_names=side_arg_names,
            scalar_locals=scalar_locals,
            hoist_slot_maps=hoist_slot_maps,
            k_vec_blk_vars=k_vec_blk_vars,
            grp_slot_vars=grp_slot_vars,
            batch_exprs=batch_exprs,
            r_base_var=r_base_var,
            pos_var=pos_var,
            l_chunk_var=l_chunk_var,
            s_var=s_var,
            k_idx_var=k_idx_var,
            mn_base_var=mn_base_var,
            coop_j_var=coop_j_var,
            coop_n=coop_n,
            slice_rows=slice_rows,
            step=step,
            iters=iters,
            k_chunks_per_row=k_chunks_per_row,
            mn_size=mn_size,
            mma_dt_str=mma_dt_str,
            raw_dt_str=raw_dt_str,
        )
        if splits_tiles:
            # Split the chunk loop once on ``other_tile_origin == 0`` so the
            # vast majority of tiles run the fast path without side-store
            # pointer/branch pressure inside the vectorized LDG/SMEM batches.
            lines.append(f"{a_ind}if ({other_tile_origin_expr}) == cutlass.Int32(0):")
            emit_chunks(
                ind=a_ind + "    ",
                pfx=f"{pfx}s",
                side_store_arg_name=side_store_arg_name,
            )
            lines.append(f"{a_ind}else:")
            emit_chunks(ind=a_ind + "    ", pfx=pfx)
        else:
            _emit_with_products(lines, a_ind, pfx, reciprocals, emit_chunks)

    if secondary is not None:
        b_ind = outer_ind
        if b_narrow_guard:
            lines.append(
                f"{outer_ind}if {r_base_var} < cutlass.Int32({secondary.cta_mn}):"
            )
            b_ind = outer_ind + "    "
        emit_chunks_b = functools.partial(
            _emit_k_major_sw128_chunks,
            df,
            secondary.match,
            lines=lines,
            s_dst_flat_var=s_dst_b_flat_var,
            s_raw_view_var="",
            side_flat_vars=side_flat_vars_b,
            raw_arg_name=secondary.raw_arg_name,
            side_arg_names=secondary.side_arg_names,
            scalar_locals=secondary.scalar_locals,
            hoist_slot_maps=hoist_slot_maps_b,
            k_vec_blk_vars=k_vec_blk_vars_b,
            grp_slot_vars=grp_slot_vars_b,
            batch_exprs=batch_exprs,
            r_base_var=r_base_var,
            pos_var=pos_var,
            l_chunk_var=l_chunk_var,
            s_var=s_var,
            k_idx_var=k_idx_var,
            mn_base_var=mn_base_b_var,
            coop_j_var="",
            coop_n=1,
            slice_rows=secondary.cta_mn,
            step=b_step,
            iters=b_iters,
            k_chunks_per_row=k_chunks_per_row,
            mn_size=secondary.match.mn_size,
            mma_dt_str=mma_dt_str,
            raw_dt_str=tma_raw_dtype_str(secondary.match.raw_dtype),
        )
        _emit_with_products(lines, b_ind, "_bp", reciprocals_b, emit_chunks_b)

    if coop_n > 1:
        assert coop_rx_mbar
        lines.append(f"{outer_ind}cute.arch.fence_proxy('async.shared', space='cta')")
        if groups == 1:
            lines.append(
                f"{outer_ind}cute.arch.barrier("
                f"barrier_id={TCGEN05_PROLOGUE_XFORM_BARRIER_ID}, "
                f"number_of_threads={threads_per_group})"
            )
        else:
            for gi in range(groups):
                lines.extend(
                    (
                        f"{outer_ind}if {grp_var} == cutlass.Int32({gi}):",
                        (
                            f"{outer_ind}    cute.arch.barrier("
                            f"barrier_id={TCGEN05_PROLOGUE_XFORM_BARRIER_ID + gi}, "
                            f"number_of_threads={threads_per_group})"
                        ),
                    )
                )
        src_ptr_var = df.new_var(f"{pfx}_coop_src")
        lines.extend(
            (
                f"{outer_ind}if {xt_var} == cutlass.Int32(0):",
                (
                    f"{outer_ind}    {src_ptr_var} = cute.recast_ptr({s_dst_var}, dtype={mma_dt_str}) "
                    f"+ ({s_var} * cutlass.Int32({stage_elems}) "
                    f"+ {coop_j_var} * cutlass.Int32({slice_elems}))"
                ),
                (
                    f"{outer_ind}    _cute_cpasync_bulk_s2cluster({src_ptr_var}, {src_ptr_var}, "
                    f"{coop_rx_mbar} + {s_var}, {slice_bytes}, {peer_rank_var})"
                ),
                (
                    f"{outer_ind}    cute.arch.mbarrier_arrive_and_expect_tx("
                    f"{coop_rx_mbar} + {s_var}, cutlass.Int32({slice_bytes}))"
                ),
                f"    {xform_cons_state}.advance()",
                f"    {xform_step_var} = {xform_step_var} + cutlass.Int32(1)",
            )
        )
    else:
        _emit_ready_arrive_and_advance(
            lines,
            outer_ind=outer_ind,
            lane_var=lane_var,
            ready_mbar=ready_mbar,
            s_var=s_var,
            is_two_cta=is_two_cta,
            leader_rank_var=leader_rank_var,
            xform_cons_state=xform_cons_state,
            xform_step_var=xform_step_var,
        )
    return ast.parse("\n".join(lines)).body


def build_prologue_coop_fwd_role_stmts(
    df: DeviceFunction,
    *,
    coop_rx_mbar: str,
    ready_mbar: str,
    fwd_cons_state: str,
    k_tiles: int,
    is_two_cta: bool,
) -> list[ast.stmt]:
    """Emit the cooperative N-cluster forwarder warp role body: waits on
    ``coop_rx_mbar[s]`` (local transform + peer DSMEM copy) and arrives on the
    M-pair leader's ``ready_mbar[s]``."""
    fk_var = df.new_var("_ap_fk")
    fs_var = df.new_var("_ap_fs")
    leader_var = df.new_var("_ap_fwd_leader")
    lines: list[str] = []
    if is_two_cta:
        lines.append(
            f"{leader_var} = "
            "(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) "
            "// cutlass.Int32(2)) * cutlass.Int32(2)"
        )
    lines.extend(
        (
            f"for {fk_var} in cutlass.range(cutlass.Int32(0), cutlass.Int32({k_tiles}), 1, unroll=1):",
            f"    {fs_var} = {fwd_cons_state}.index",
            f"    cute.arch.mbarrier_wait({coop_rx_mbar} + {fs_var}, {fwd_cons_state}.phase)",
            "    with cute.arch.elect_one():",
            (
                f"        cute.arch.mbarrier_arrive({ready_mbar} + {fs_var}, {leader_var})"
                if is_two_cta
                else f"        cute.arch.mbarrier_arrive({ready_mbar} + {fs_var})"
            ),
            f"    {fwd_cons_state}.advance()",
        )
    )
    return ast.parse("\n".join(lines)).body
