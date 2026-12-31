"""Few-row matmuls on 8x8 simdgroup-matrix fragments built in registers.

``metal_matmul="fragment"`` lowers each cooperative group of
:mod:`mpp_matmul` on Apple's 8x8 matrix atom instead of on ``matmul2d``:
lane ``l`` of the SIMD group holds elements ``(fm, fn)`` and ``(fm, fn + 1)``
of every 8x8 fragment (``fm = ((l / 4) & 4) + ((l / 2) % 4)``, ``fn = ((l /
4) & 2) * 2 + (l % 2) * 2``), and ``simdgroup_multiply_accumulate(D, A, B,
C)`` is ``D = A @ B + C``.  This is CuTe's ``partition_fragment`` and TiledMMA
for that atom.  A K tile's op is its 8-deep MMA steps, unrolled; in each,
every lane computes the two elements it holds of each A and B fragment in
registers and the SIMD group multiplies them.  No operand goes through
threadgroup memory and the op needs no barrier, which is what a computed
(dequantized) operand costs ``matmul2d`` at few rows.

The planner, the accumulator's storage and the element loops are
:mod:`mpp_matmul`'s; three things change:

- the accumulator (``_helion_mpp_acc(..., fragment=(rows, cols,
  transposed))``) is ``rows * cols`` float fragments, and an element loop
  visits the elements a lane holds of them (:func:`fragment_elements`);
- the op (``_helion_mpp_run(..., fragment=[...])``, :func:`codegen_fragment_run`)
  carries each operand as a device view (loads at the element, masked or
  clamped at the view's extents: :func:`_dim_mode`) or as the name of its
  value, cast to the operand's dtype as staging would; a 16-bit operand
  that rounds a float32 load (``x.to(float16)``) is the float32 view, read
  as a 16-bit view is (elements, four at a time, or a tile copy), each
  element rounded as the conversion rounds it (``_Operand.narrowed``); and
- :func:`fragment_run` (``elementize``) replaces the op with its loops: an
  operand element of a computed operand re-runs the Scalar statements that
  compute it, with the thread and lanes that hold it in the Scalar layout
  bound, by the element loops' rules, now over the operand's K as well.

The accumulator is transposed (``C^T = B^T A^T``) when only the rhs is
computed, so the computed operand is the MMA's A, whose lane elements lie
in one row; over a tile's steps a lane's are one run of K positions
(:func:`emit_fragment_run`), a few words and scales of a quantized weight.
The planner admits a group when the SIMD group can recompute each computed
operand element from loads, iotas and element-wise ops alone, or build it
from another group's result fragments (a chained operand,
:func:`_chain_refusal`) (:func:`check_fragment_group`); a tile laid out over
one SIMD group's 32 threads (``check_mpp_launch``) and multiples of 8
(:func:`fragment_grid`).

On an M5 a plan's runs take a 16x16 atom instead where its tiles allow
(:class:`FragmentAtom`, :func:`nax_refusal`): ``matmul2d`` on the GPU's
neural accelerators, fed from the same per-lane elements, in whole 16x16
blocks and 32-deep K steps.

A few-row matmul whose activation the planner reads as the 16-bit view it
widens (``mpp_matmul._widen``) is transposed, the weight the MMA's A, and
its runs (the accumulator's ``by_fragment``) order the MMAs as MLX's
few-row kernel (``affine_qmv_mma``) does: the tile's B fragments first,
then each A fragment computed and multiplied at each step in turn
(:func:`_emit_by_fragment`).

``num_warps`` SIMD groups split each K loop (the plan's ``split``): each
runs the tile's 32-thread layout over every ``num_warps``-th K tile, from
its own, and after the loop the first adds the others' accumulators to
its own (:func:`emit_split_combine`) and alone writes memory.  The others
run the same code beside it, so every barrier is reached by all of them.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
from fractions import Fraction
import re
from typing import TYPE_CHECKING
from typing import NoReturn
from typing import TypeVar
from typing import cast

import sympy
import torch

from ...language import _tracing_ops
from ...language.creation_ops import full
from ...language.matmul_ops import dot
from ...language.memory_ops import load
from ..ast_extension import expr_from_string
from ..compile_environment import CompileEnvironment
from ..compile_environment import _to_sympy
from ..host_function import HostFunction
from ..inductor_lowering import ReductionLowering
from ..variable_origin import GridOrigin
from ..variable_origin import TileBeginOrigin
from ..variable_origin import TileIdOrigin
from ._constants import MAX_THREADGROUP_MEMORY_BYTES
from ._constants import SIMD_WIDTH
from .affine_fold import Affine
from .affine_fold import Fact
from .affine_fold import evaluate
from .affine_fold import render
from .backend import static_extent
from .bit_windows import Code
from .bit_windows import code_windows
from .bit_windows import find_codes
from .bit_windows import plan_windows
from .coop_layout import fast_half_inputs
from .element_offsets import split_element_offsets
from .factored_dims import FactoredValue
from .free_arange import live_graphs
from .lane_fold import INSIDE_LOAD
from .lane_fold import load_mask_other
from .lane_fold import tl_load
from .mpp_matmul import ACC_SEED
from .mpp_matmul import FRAG_A
from .mpp_matmul import FRAG_B
from .mpp_matmul import FRAG_HOIST
from .mpp_matmul import FRAG_RUN
from .mpp_matmul import PUT
from .mpp_matmul import RUN
from .mpp_matmul import WRITES
from .mpp_matmul import Dim
from .mpp_matmul import Graphs
from .mpp_matmul import MppGroup
from .mpp_matmul import MppPlan
from .mpp_matmul import View
from .mpp_matmul import _few_rows
from .mpp_matmul import assigned_names
from .mpp_matmul import call_name
from .mpp_matmul import current_plan
from .mpp_matmul import group_sides
from .mpp_matmul import inside_dim
from .mpp_matmul import is_tile_product
from .mpp_matmul import matmul_operands
from .mpp_matmul import metal_unsupported
from .mpp_matmul import names_read
from .mpp_matmul import op_dims
from .mpp_matmul import outer_inside
from .mpp_matmul import run_outer
from .mpp_matmul import static_tile
from .mpp_matmul import storage_key
from .mpp_matmul import view_args
from .mpp_matmul import virtual_thread
from .msl_expr import float_selects
from .operand_elements import SIMDGROUP
from .operand_elements import SPLIT_BUFFER
from .operand_elements import ElementBody
from .operand_elements import OperandRecomputable
from .operand_elements import clamp_past_end
from .operand_elements import element_body
from .operand_elements import emit_split_adds
from .operand_elements import is_additive_fold
from .operand_elements import keyword
from .operand_elements import offset_fact
from .operand_elements import parse_expr
from .operand_elements import src
from .operand_elements import static_int
from .operand_elements import static_loop
from .operand_elements import tile_mask
from .operand_elements import tiles_in_range
from .operand_elements import true_masks
from .operand_elements import unmask_loads
from .reduction import alloc_threadgroup_buffer
from .search_surface import fragment_stages
from .search_surface import metal_tabulate_max_entries

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Mapping

    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from ..inductor_lowering import CodegenState
    from .mpp_matmul import _Operand
    from .msl_ast_walker import EmitState
    from .msl_ast_walker import _RunStore as RunStore


#: Preamble of a kernel with fragment groups: the lane's row and first
#: column in every 8x8 fragment, from its index in the SIMD group (the
#: element loops shadow ``tid``).
LANE = "_frag_lane"
LANE_PREAMBLE = (
    f"const short _fm = (({LANE} / 4) & 4) + (({LANE} / 2) % 4);",
    f"const short _fn = (({LANE} / 4) & 2) * 2 + ({LANE} % 2) * 2;",
)
#: A guarded vector read of a fragment run's view (:func:`_vector_reads`):
#: four 16-bit elements at the 2-byte alignment any such view has, read in
#: the pointer's own address space (:data:`PACKED_READ_PREAMBLE`).
PACKED_READ = "_helion_packed4"
PACKED_READ_PREAMBLE = f"""// Read a packed vector in the pointer's own address space: MLX binds a short
// input in constant memory.
template <typename V, typename E>
inline V {PACKED_READ}(device const E* p) {{
    return *(device const V*)p;
}}
template <typename V, typename E>
inline V {PACKED_READ}(constant E* p) {{
    return *(constant V*)p;
}}"""
#: A node :func:`_substituted` copies.
_Node = TypeVar("_Node", bound=ast.AST)

#: What the fold (``affine_fold``) knows of ``_fm`` and ``_fn``.
_LANE_FACTS = {"_fm": Fact(1, 0, 7), "_fn": Fact(2, 0, 6)}

#: Metal's compiler (macOS 27.2.1, M5 Max) computed some large unrolled
#: fragment runs over computed bfloat operands wrong from right MSL: the MSL
#: evaluated exactly on the CPU, the results were deterministic, and Metal's
#: shader validation found no stray access.  Rewrites that keep the MSL's
#: meaning flipped results either way; three of them together fixed every
#: case of ``test_grouped_scales``, so a guarded run (``_Run.guarded``)
#: takes them all: copies into the 16x16 atom's cooperative tensors at
#: constant indices (:func:`_nax_mmas`), selects of bfloat values made in
#: float (``msl_expr.float_selects``, which every run takes: it changes only
#: bfloat selects), and this fence before each group of MMAs, after the
#: elements they read.  They work around the defect rather than fix it, and
#: other kernels may still meet it.  The fence orders no memory, and a SIMD
#: group's lanes run together anyway; the 8x8 atom needs it, and the 16x16
#: atom keeps it as a precaution (no case there failed without it).  Half
#: runs never met the defect and keep their code.
MMA_FENCE = "simdgroup_barrier(mem_flags::mem_none);"


def lane_facts(state: EmitState) -> dict[str, Fact]:
    """What the fold knows of a lane's names: ``_fm`` and ``_fn``, and its
    SIMD group's index when SIMD groups split the fragment rows."""
    facts = dict(_LANE_FACTS)
    if state.row_split > 1:
        facts[SIMDGROUP] = Fact(1, 0, state.row_split - 1)
    return facts


#: The M5 atom's op (:class:`FragmentAtom`) is ``matmul2d`` of 16x16x32 at
#: SIMD-group scope, its inputs cooperative tensors (one of M, N and K must
#: then be 32, which 16x16x32 is the fastest choice for: 60 TFLOP/s against
#: 39 for 16x32x16 on a 40-core M5 Max, copies included).
def nax_descriptor(b_trans: bool) -> str:
    """The 16x16 atom's ``matmul2d`` descriptor, its B input transposed
    (held as N x K) when ``b_trans``."""
    return (
        f"matmul2d_descriptor(16, 16, 32, false, {str(b_trans).lower()}, false, "
        "matmul2d_descriptor::mode::multiply_accumulate)"
    )


#: ``EmitState.put_type`` of a write of a bfloat element to its bits
#: (:func:`nax_storage`).
BF16_BITS = "bfloat bits"


def nax_storage(element: str) -> str:
    """The type a lane keeps its 16x16-atom fragment elements of type
    ``element`` in: a bfloat element as its bits.  Metal miscompiles
    thread arrays of bfloat (read back wrong once a thread holds eight of
    them, on an M4 Max and an M5 Max alike), and a lane's elements are such
    arrays; 16-bit integer ones are exact."""
    return "ushort" if element == "bfloat" else element


def nax_read(element: str, value: str) -> str:
    """A lane's kept fragment element ``value`` (:func:`nax_storage`) as
    its ``element`` type."""
    if element == "bfloat":
        return f"as_type<bfloat>({value})"
    if element == "char":
        return f"static_cast<int8_t>({value})"
    return value


@dataclasses.dataclass(frozen=True)
class FragmentAtom:
    """The MMA atom of a plan's fragment runs and where a lane holds the
    elements of its fragments.  Both atoms hold two elements per lane of
    every 8x8 unit of a grid, in the same rows, so a grid's ``rows`` and
    ``cols`` count 8x8 units, element ``_fi`` of a lane's accumulator runs
    over ``2 * rows * cols`` of them, and a row value (``fragment_lines``)
    is held alike: slot ``r`` of a lane holds row ``8 r + fm``.

    - The 8x8 atom (``nax`` false): ``simdgroup_multiply_accumulate`` on
      8x8 ``simdgroup_matrix`` fragments, an 8-deep K step; lane ``l``
      holds ``(fm, fn)`` and ``(fm, fn + 1)`` of each fragment.
    - The 16x16 atom (``nax``) of the M5's neural accelerators
      (:func:`nax_descriptor`), a 32-deep K step, on cooperative tensors
      copied from a lane's registers, as MLX's M5 kernels run it
      (``steel/gemm/nax.h``).  Each of its operands, probed on an M5
      (``coop_layout.probe``), is a row-major grid of 16x16 blocks, in
      each of which lane ``l`` holds rows ``fm`` and ``fm + 8`` by columns
      ``2 fn`` to ``2 fn + 3``, in that order: an accumulator element
      ``_fi`` is element ``_fi & 7`` of block ``_fi >> 3``; an A fragment
      (16 rows by the step's 32 K) holds two blocks side by side and a B
      fragment (32 K by 16 columns) two stacked, 16 elements each.

    The M5 runs half and bfloat inputs at over three times the 8x8 atom's
    rate (56 to 60 against 16 TFLOP/s on a 40-core M5 Max) and float
    inputs at the 8x8 atom's, so a plan takes the 16x16 atom where it pays
    (:func:`nax_refusal`)."""

    nax: bool

    @property
    def edge(self) -> int:
        """The rows and columns a fragment takes of a grid."""
        return 16 if self.nax else 8

    @property
    def depth(self) -> int:
        """The K positions of an MMA step."""
        return 32 if self.nax else 8

    def side_elements(self, count: int) -> int:
        """A lane's elements of an operand's fragments at one step, over
        ``count`` 8-row (A) or 8-column (B) units of the grid."""
        return (8 if self.nax else 2) * count

    def element(self, array: str, fi: str = "_fi") -> str:
        """Element ``fi`` of a lane's fragments in ``array``: the 8x8
        atom's are ``simdgroup_matrix`` fragments holding two each, the
        16x16 atom's a lane's plain array of them."""
        if self.nax:
            return f"{array}[{fi}]"
        return f"{array}[{fi} >> 1].thread_elements()[{fi} & 1]"

    def acc_position(self, cols: int, row_base: str) -> tuple[str, str]:
        """Accumulator element ``_fi``'s grid row (this SIMD group's, past
        ``row_base``) and column, in a grid of ``cols`` column units."""
        if self.nax:
            blocks = cols // 2
            return (
                f"16 * ((_fi >> 3) / {blocks}) + 8 * ((_fi >> 2) & 1) + _fm{row_base}",
                f"16 * ((_fi >> 3) % {blocks}) + 2 * _fn + (_fi & 3)",
            )
        return (
            f"8 * ((_fi >> 1) / {cols}) + _fm{row_base}",
            f"8 * ((_fi >> 1) % {cols}) + _fn + (_fi & 1)",
        )

    def row_unit(self, cols: int) -> str:
        """The 8-row unit, a line's slot (``fragment_lines``), of
        accumulator element ``_fi`` in a grid of ``cols`` column units."""
        if self.nax:
            return f"(2 * ((_fi >> 3) / {cols // 2}) + ((_fi >> 2) & 1))"
        return f"((_fi >> 1) / {cols})"

    def row_elements(self, r: int, cols: int) -> list[tuple[int, str]]:
        """The accumulator elements a lane holds of row unit ``r`` (row ``8
        r + fm``), each as its index ``_fi`` and its column."""
        if self.nax:
            block, half = divmod(r, 2)
            return [
                (
                    8 * (block * (cols // 2) + c) + 4 * half + j,
                    f"16 * {c} + 2 * _fn + {j}",
                )
                for c in range(cols // 2)
                for j in range(4)
            ]
        return [
            (2 * (r * cols + c) + e, f"8 * {c} + _fn + {e}")
            for c in range(cols)
            for e in range(2)
        ]

    def side_decls(
        self,
        role: int,
        position: str,
        row_base: str,
        natural: bool,
        n_steps: int,
        b_trans: bool = False,
        lanes: bool = False,
        kperm: int = 1,
    ) -> tuple[str, str]:
        """The declarations of an operand element ``_fi`` at step ``_fs``:
        its A fragment's (``role`` 0) row in ``position`` (past
        ``row_base``) and its K, or its B fragment's K and column.  In
        natural order step ``s`` takes K positions ``depth * s`` to
        ``depth * (s + 1) - 1``; otherwise a fragment's K position ``j``
        at step ``s`` is ``n_steps * j + s`` (:func:`emit_fragment_run`).
        A 16x16 atom's B fragment held transposed (``b_trans``, N x K, the
        op's ``transpose_right``) is laid out as an A fragment: a lane's
        four adjacent elements run along K, not N (:func:`b_transposed`).
        In lane order (``lanes``, a 16x16 atom's run whose both sides are
        so laid out, :func:`_lane_order`) step ``s`` gives the lanes of
        column group ``g = fn / 2`` K positions ``8 n_steps g + 8 s`` to
        ``8 n_steps g + 8 s + 7``, the element's ``4 ((_fi >> 3) & 1) +
        (_fi & 3)``: a lane's elements of a row over the steps are its run
        of ``8 n_steps`` adjacent K positions, as MLX's ``affine_qmv_nax``
        gives a thread 32 of a weight row.

        A 16x16 atom's run over a K held as two parts (``kperm`` 2: two
        4-bit codes to a byte, ``mpp_matmul.MppGroup.k_factor``) takes,
        within each 16-deep half of a step, the K positions in the order
        ``pi(c) = 2 (c % 8) + c / 8`` of its natural ones ``c``: a lane's B
        fragment rows ``fm`` and ``fm + 8`` are then K positions ``2 fm`` and
        ``2 fm + 1``, the two parts of one index of the K block (one byte
        per column), and an A fragment's four adjacent columns of a lane run
        two positions apart.  Both sides take the order, so the products
        are the same.  A shared B side (``MppGroup.share``) keeps natural
        order: its threads build the tile in runs of adjacent K positions
        (:func:`_share_row_writes`), each byte's two codes in turn, and its
        lanes read B from the tile, four adjacent K positions at a time."""
        if lanes:
            assert self.nax and (role == 0 or b_trans), (role, b_trans)
            k_decl = (
                f"_e_k = {4 * n_steps} * _fn + 8 * _fs + 4 * ((_fi >> 3) & 1)"
                " + (_fi & 3)"
            )
            pos = f"16 * (_fi >> 4) + 8 * ((_fi >> 2) & 1) + _fm{row_base}"
            pos_decl = f"{position} = {pos}"
            return (pos_decl, k_decl) if role == 0 else (k_decl, pos_decl)
        if self.nax:
            if role == 0 or b_trans:
                # Columns ``c = 2 fn + (_fi & 3)`` of a 16-deep half; under
                # ``kperm`` 2, ``pi(c)``.
                within = (
                    "4 * (_fn & 3) + 2 * (_fi & 3) + (_fn >> 2)"
                    if kperm == 2
                    else "2 * _fn + (_fi & 3)"
                )
                k = f"16 * ((_fi >> 3) & 1) + {within}"
                pos = f"16 * (_fi >> 4) + 8 * ((_fi >> 2) & 1) + _fm{row_base}"
            else:
                # Rows ``c = 8 ((_fi >> 2) & 1) + fm`` of a 16-deep half;
                # under ``kperm`` 2, ``pi(c)``.
                within = (
                    "2 * _fm + ((_fi >> 2) & 1)"
                    if kperm == 2
                    else "8 * ((_fi >> 2) & 1) + _fm"
                )
                k = f"16 * ((_fi >> 3) & 1) + {within}"
                pos = "16 * (_fi >> 4) + 2 * _fn + (_fi & 3)"
        elif role == 0:
            k, pos = "_fn + (_fi & 1)", f"8 * (_fi >> 1) + _fm{row_base}"
        else:
            k, pos = "_fm", "8 * (_fi >> 1) + _fn + (_fi & 1)"
        if natural:
            k_decl = f"_e_k = {self.depth} * _fs + {k}"
        else:
            k_decl = f"_e_k = {n_steps} * {k if k == '_fm' else f'({k})'} + _fs"
        pos_decl = f"{position} = {pos}"
        return (pos_decl, k_decl) if role == 0 else (k_decl, pos_decl)


ATOM_8X8 = FragmentAtom(False)
ATOM_NAX = FragmentAtom(True)


def nax_available() -> bool:
    """Whether the kernel runs on a GPU whose neural accelerators run half
    inputs fast (``coop_layout.fast_half_inputs``): the M5's and M6's.
    Codegen bound on CPU tensors runs on no GPU.  The 16x16 atom's layout
    (:class:`FragmentAtom`) is the M5's, which an M6 shares, so a GPU family that
    ``coop_layout.FAST_HALF_FAMILIES`` adds needs its cooperative tensors'
    layout checked against it (``coop_layout.probe``) first."""
    return CompileEnvironment.current().device.type == "mps" and fast_half_inputs()


def same_16bit_operands(group: MppGroup) -> bool:
    """Whether ``group``'s two operands share ``float16`` or ``bfloat16``."""
    return group.lhs.dtype == group.rhs.dtype and group.lhs.dtype in (
        torch.float16,
        torch.bfloat16,
    )


def same_int8_operands(group: MppGroup) -> bool:
    """Whether ``group``'s two operands are both ``int8``."""
    return group.lhs.dtype == torch.int8 and group.rhs.dtype == torch.int8


def nax_operands(groups: Iterable[MppGroup]) -> bool:
    """Whether each of ``groups`` has operands both half, both bfloat, or
    both int8, the cooperative tensors' types the 16x16 atom runs fast."""
    return all(same_16bit_operands(g) or same_int8_operands(g) for g in groups)


def nax_refusal(cg: GenerateAST, plan: MppPlan) -> str | None:
    """Why the plan's fragment runs take the 8x8 atom rather than the M5's
    16x16 one (:class:`FragmentAtom`), or None when they take the 16x16
    one: on a GPU whose neural accelerators run half inputs fast
    (:func:`nax_available`), every group's operands both half or both
    bfloat (float ones run no faster there, and the operand types are the
    cooperative tensors'), not a few-row group (whose MMAs go fragment by
    fragment), its op's M and N whole 16x16 blocks, a SIMD group's share of
    the rows included (``metal_fragment_row_split``), and its K tile whole
    32-deep steps, at most :data:`MAX_STEPS` of them.  A plan's groups take
    one atom, so a chained operand reads its source's fragments in its own
    layout.

    An op dim cut to its loop's extent (``mpp_matmul.op_dims``: M = 8 rows
    of a decode step under a 16-row block) rounds up to the atom's 16, as
    MLX's few-row kernel (``affine_qmv_nax``) pads its 16-row fragments:
    a row or column of the product depends on its own operand row or
    column alone, the loads past the extent are masked or clamped as at a
    loop's last tile, and the element loops store nothing there.  Only in
    a plan of plain products (:func:`_padding_refusal`)."""
    if not nax_available():
        return "the GPU has no neural accelerators that run half inputs fast"
    if not nax_operands(plan.groups()):
        return "a group's operands are not both half or both bfloat"
    for group in plan.groups():
        if group.lhs.few_rows:
            return "a few-row group orders its MMAs fragment by fragment"
        block_m, block_n, k = static_tile(
            cg, (group.m_block, group.n_block, group.k_block)
        )
        # The op's K: a K held as parts is ``k_factor`` positions per index.
        k *= group.k_factor
        m, n = op_dims(group, block_m, block_n, edge=16)
        rows = n if transposed(group) else m
        if m % 16 or n % 16 or (rows // plan.row_split) % 16:
            return f"a {m}x{n} tile over {plan.row_split} SIMD groups"
        if (m, n) != op_dims(group, block_m, block_n, edge=8) and (
            why := _padding_refusal(plan)
        ):
            return why
        if k % 32 or k // 32 > MAX_STEPS:
            return f"a K tile of {k}"
    return None


def _padding_refusal(plan: MppPlan) -> str | None:
    """Why the plan's ops don't pad a dim past its loop's extent to the
    16x16 atom's 16 (:func:`nax_refusal`), or None when they do: none of
    its results is read but through its element loops' stores, which skip
    the padding.  A row value (``fragment_lines``) reduces over a row's
    columns, and a chained or carried operand reads another op's result
    fragments; those mask the positions past a tail tile's end, but such a
    plan keeps the 8x8 atom it took before padding, conservatively."""
    if plan.lines or plan.line_reds or plan.line_seeds or plan.holds:
        return "a padded 16x16 tile under row values"
    if plan.carried or any(
        side.elements is not None for g in plan.groups() for side in (g.lhs, g.rhs)
    ):
        return "a padded 16x16 tile whose result another op reads"
    return None


def plan_atom(cg: GenerateAST) -> FragmentAtom:
    """The atom of the current plan's fragment runs (:func:`nax_refusal`),
    decided once per plan."""
    plan = current_plan()
    if plan.nax is None:
        plan.nax = nax_refusal(cg, plan) is None
    return ATOM_NAX if plan.nax else ATOM_8X8


def state_atom(state: EmitState) -> FragmentAtom:
    """The atom of the kernel's fragment runs, as its accumulators declare
    it (``metal_jit._fragment_row_split``)."""
    return ATOM_NAX if state.nax else ATOM_8X8


def b_transposed(group: MppGroup, atom: FragmentAtom) -> bool:
    """Whether a 16x16 atom's run holds its B fragments transposed
    (``FragmentAtom.side_decls``): the MMA's B operand (the rhs, or the lhs
    of a group transposed for its computed rhs) is a device view, or the
    tile copied from one, whose K is its unit-stride dim, so a lane's four
    adjacent elements are adjacent in memory (attention's ``k`` read as
    ``k^T``), or a computed rhs the SIMD groups share (``MppGroup.share``),
    whose lanes then build four adjacent K positions of a weight row.  A
    chained or other computed B keeps the accumulator's layout."""
    if not atom.nax:
        return False
    if group.share:
        # Built N x K, a lane's four adjacent elements of a weight row along
        # K, so its packed codes read through windows (``bit_windows``).
        return True
    side = 0 if transposed(group) else 1
    operand = (group.lhs, group.rhs)[side]
    if operand.elements is not None or operand.hoist is not None:
        return False
    view = tile_view(group, side) if tile_side(group, side) else operand.view
    return view is not None and view.strides[1 - side] == 1


def check_fragment_group(group: MppGroup, plan: MppPlan, graphs: Graphs) -> None:
    """Raise ``BackendUnsupported`` unless the fragment run lowers the group:
    a matmul whose K is a block, accumulated across its K loop, a per-K-tile
    product, or one run over a ``:`` K whose extent fits a fragment K tile
    (:func:`k_tile_refusal`; a config can't change it, so the search offers
    fragments only when it fits), whose result is read only by element
    loops (stores and in-place updates, no Scalar read and no staged
    vector), whose computed operands a lane recomputes at any element: from
    loads, iotas, tile indices, constants, 0-d values and element-wise ops,
    none of them reading the accumulator or another matmul's result but
    through a chain (an operand built from that result's fragments,
    :func:`_chain_refusal`), and
    none a load of a tensor the kernel writes, which a lane would re-run at
    the op, after a write the Scalar load preceded.  A batched matmul runs
    on its batch tile's one index (``_check_batch``), which its views read
    as an outer index and its computed operands' elements as a uniform
    value."""

    def refuse(what: str) -> NoReturn:
        raise metal_unsupported(
            f"metal_matmul='fragment' can't lower {what}; use metal_matmul='mpp'"
        )

    if not group.lhs.dtype.is_floating_point:
        if not (same_int8_operands(group) and nax_available()):
            # MSL's is_simdgroup_matrix_element: half, bfloat and float only;
            # int8 x int8 -> int32 runs only on the M5's 16x16 NAX atom.
            refuse(f"{group.lhs.dtype} operands, which simdgroup_matrix can't hold")
    if group.k_factor != 1 and whole_k(group):
        # A ':' K held as parts is a merged stack over a persistent dim,
        # whose parts the elements would read by a slice's lanes.
        refuse("a matmul over a ':' K held as per-thread parts")
    if group.k_factor != 1 and any(
        o.elements is not None for o in (group.lhs, group.rhs)
    ):
        # A chained side reads its source's fragments in natural K order,
        # which a K held as parts permutes (``FragmentAtom.side_decls``).
        refuse("a chained operand over a K held as per-thread parts")
    if whole_k(group):
        k = _whole_k_tile(group.k_block)
        if k is not None and (why := k_tile_refusal(k)) is not None:
            refuse(f"a matmul over a ':' K: {why}")
    if group.mats:
        refuse("a matmul whose result is read in the Scalar layout")
    if any(g is group for g in plan.by_vec.values()):
        refuse("a matmul whose element loop reads a staged row or column vector")
    if group.stage_uses and transposed(group):
        refuse(
            "a matmul transposed for its computed rhs whose result another "
            "matmul's operand is computed from"
        )
    _, lhs, rhs = matmul_operands(group.matmul)
    for side, (operand, node, block) in enumerate(
        ((group.lhs, lhs, group.m_block), (group.rhs, rhs, group.n_block))
    ):
        if operand.elements is not None:
            if (why := _chain_refusal(group, side, plan)) is not None:
                refuse(f"an operand computed from another matmul's result: {why}")
            continue
        if not operand.staged:
            continue
        blocks = {block, group.k_block}
        if group.batch_block is not None:
            # One index, the same at every element (``_check_batch``).
            blocks.add(group.batch_block)
        recomputable = OperandRecomputable(group, graphs, blocks)
        if not recomputable(node):
            refuse(
                f"the operand {node.name}, which a lane can't recompute at each "
                "of its elements from loads, iotas and element-wise ops"
            )
        if any(
            ld.target is load and storage_key(ld) in plan.written
            for ld in recomputable.nodes(node)
        ):
            refuse(
                f"the operand {node.name}, computed from a load of a tensor the "
                "kernel writes"
            )


def chain_source(group: MppGroup, side: int, plan: MppPlan) -> MppGroup:
    """The group whose result the operand on ``side`` (0 lhs, 1 rhs) is
    computed from (``mpp_matmul._link_element_staging``)."""
    operand = group.lhs if side == 0 else group.rhs
    (source,) = [h for h in plan.by_matmul.values() if h.gid == operand.elements]
    return source


def _chain_refusal(group: MppGroup, side: int, plan: MppPlan) -> str | None:
    """Why the operand on ``side``, computed element-wise from another
    group's result, can't be built from that result's fragments, or None.
    A, B and C fragments share one lane mapping, so the operand's fragment
    at (row, col) is the source's at the same (row, col) when its two dims
    are the source's M and N blocks, in order, in an accumulator that is
    not transposed (:func:`transposed`); the consumer then takes K in its
    natural order (:func:`_run_setup`).  The side reads the registers of
    the source's op, so the op runs first, in the consumer's graph: a
    consumer that reads the source's loop carry before the op (or from
    another graph) is refused."""
    source = chain_source(group, side, plan)
    nodes = list(group.matmul.graph.nodes)
    if source.matmul not in nodes or nodes.index(source.matmul) > nodes.index(
        group.matmul
    ):
        return "it reads the source's result before the source's op runs"
    if transposed(source):
        return "the source is transposed for its computed rhs"
    if transposed(group):
        return "the consumer is transposed for its computed rhs"
    dims = (
        (group.m_block, group.k_block) if side == 0 else (group.k_block, group.n_block)
    )
    if dims != (source.m_block, source.n_block):
        return "its dims are not the source's M and N blocks, in order"
    return None


def row_split_refusal(plan: MppPlan, graphs: list[GraphInfo]) -> str | None:
    """Why the SIMD groups of a threadgroup can't split the grid rows of
    the plan's fragment groups (``metal_fragment_row_split``), or None when
    they can.  The SIMD groups stack along z as a K split's do, each
    running the kernel's one-SIMD-group code, on its own rows of every
    fragment grid (``EmitState.row_base``): its element loops visit, and
    its row reductions fold, those rows only, and it re-runs every Scalar
    statement, which is why the kernel may write only from those loops.  So
    the groups' grid rows lie over one block (M, or N for a group
    transposed for its computed rhs), and no operand is built from another
    group's rows (a chained rhs takes the source's rows as its K); the
    kernel writes memory only from element loops, at their rows, and reads
    no tensor it writes; and nothing passes through threadgroup memory,
    which every SIMD group would write: no reduction but the row
    reductions of fragment results, no ``hl.dot`` the runs don't take, no
    ``torch.topk`` (whose selection merges through it), no seed tile or
    update vector; and it has no ``hl.barrier()`` phases, whose ticket,
    wait and arrival each threadgroup's first thread takes alone
    (``ticketed_phases``), where each SIMD group's ``tid`` starts from 0.
    SIMD groups splitting the K loops (``split_refusal``) are a different
    launch."""
    if len(HostFunction.current().device_ir.phases) > 1:
        return "the kernel has hl.barrier() phases"
    groups = list(plan.by_matmul.values())
    if len({g.n_block if transposed(g) else g.m_block for g in groups}) > 1:
        return "the fragment groups' rows lie over different blocks"
    if any(g.rhs.elements is not None and not transposed(g) for g in groups):
        return "an operand is built from another matmul's rows"
    # A fragment group's ``stage_uses`` are chains (``check_fragment_group``),
    # which read registers.
    if any(g.vecs for g in groups) or any(
        g.seed is not None and g.seed.target is not full and g.seed not in plan.carried
        for g in groups
    ):
        return "a fragment group stages values in threadgroup memory"
    live = live_graphs(graphs)
    nodes = [node for info in live for node in info.graph.nodes]
    if any(
        isinstance(node.meta.get("lowering"), ReductionLowering)
        and node not in plan.line_reds
        for node in nodes
    ):
        return "the kernel has a reduction its fragment rows don't hold"
    if any(node.target is dot and node not in plan.by_matmul for node in nodes):
        return (
            "the kernel has an hl.dot the fragment runs don't take, whose "
            "contraction reduces across threads"
        )
    if any(node.target is torch.ops.aten.topk.default for node in nodes):
        return (
            "the kernel has a torch.topk, whose selection merges across the "
            "threadgroup's threads through threadgroup memory"
        )
    element_stores = plan.line_stores.union(*(g.stores for g in groups))
    if any(node.target in WRITES and node not in element_stores for node in nodes):
        return "the kernel writes memory outside a fragment element loop"
    if any(node.target is load and storage_key(node) in plan.written for node in nodes):
        return "the kernel reads a tensor it writes"
    return None


def row_block(plan: MppPlan) -> int:
    """The block the plan's fragment grid rows lie over, which
    ``row_split_refusal`` admits only when it is one."""
    (block,) = {
        g.n_block if transposed(g) else g.m_block for g in plan.by_matmul.values()
    }
    return block


def column_loops(plan: MppPlan) -> frozenset[int]:
    """The loops whose indices set the output columns of the plan's K-loop
    matmuls: an N tile's own loop, or the loops whose index (an ``hl.grid``
    coordinate, a tile's ``begin`` or ``id``) a ``base + hl.arange``
    column's base reads (a jagged grouped GEMM's ``n_tile * block_n``)."""
    origins = HostFunction.current().expr_to_origin
    loops: set[int] = set()
    for group in plan.by_matmul.values():
        if not group.levels and not (
            group.fold is not None
            and is_additive_fold(group.fold, allow_float_bits=True)
        ):
            continue
        for operand in (group.lhs, group.rhs):
            if operand.view is None:
                continue
            for dim in operand.view.dims:
                if dim.block_id != group.n_block:
                    continue
                if dim.iota is None:
                    loops.add(dim.block_id)
                    continue
                if not isinstance(dim.base, torch.fx.Node):
                    continue
                value = dim.base.meta.get("val")
                if not isinstance(value, torch.SymInt):
                    continue
                for symbol in value.node.expr.free_symbols:
                    origin = origins.get(symbol)
                    # A loop's index (as ``mpp_matmul._scalar_index`` takes
                    # it): an ``hl.grid`` coordinate, a tile's begin or id.
                    if origin is not None and (
                        type(origin.origin) is GridOrigin
                        or isinstance(origin.origin, (TileBeginOrigin, TileIdOrigin))
                    ):
                        loops.add(origin.origin.block_id)
    return frozenset(loops)


def transposed(group: MppGroup) -> bool:
    """Whether the group computes ``C^T = B^T A^T``: only its rhs is computed
    by each lane at its elements, which then takes the MMA's A, whose lane
    elements lie in one row.  A rhs built from another group's fragments
    (a chain, :func:`_chain_refusal`) keeps the orientation, as does a rhs
    the SIMD groups share through a threadgroup tile (``MppGroup.share``),
    whose lanes build each element once for all of them, and a rhs over a K
    held as per-thread parts (``k_factor``, int4_gemm's two codes to a
    byte), whose lanes then hold its B fragments' rows in pairs of parts of
    one index (:attr:`FragmentAtom.side_decls`' ``kperm``) and their four
    adjacent elements along N: the bytes' unit-stride dim."""
    return (
        group.rhs.staged
        and group.rhs.elements is None
        and not group.lhs.staged
        and not group.share
        and group.k_factor == 1
    )


#: Most MMA steps in a K tile (a K block of 128).  The steps are unrolled
#: (:func:`emit_fragment_run`), so the kernel's source and compile time grow
#: with them: a dequantized operand's run at 8 steps is thousands of lines.
#: A bound on the unrolled code (codegen and compile time), not a hardware
#: or performance limit.  Crossing it is graceful: codegen raises
#: ``BackendUnsupported`` before any MSL compile, and the autotuner skips
#: that config.
MAX_STEPS = 16


def k_tile_refusal(k: int, atom: FragmentAtom = ATOM_8X8) -> str | None:
    """Why a fragment run can't take a K tile of ``k``, or None when it can:
    whole MMA steps of ``atom`` (8-deep for the 8x8 atom), at most
    :data:`MAX_STEPS` of them."""
    depth = atom.depth
    if k % depth:
        return f"a fragment matmul K tile of {k}: K must be a multiple of {depth}"
    if k // depth > MAX_STEPS:
        return (
            f"a fragment matmul K tile of {k}: its {k // depth} MMA steps are "
            f"unrolled (max {MAX_STEPS})"
        )
    return None


def _whole_k_tile(block: int) -> int | None:
    """The K tile of a run over the ``:`` K of ``block`` when no config
    changes it: the extent a persistent reduction dim takes
    (``ReductionLoopBlockSizeSource``), or None when ``reduction_loops`` can
    roll the dim or it takes a tiled axis's size."""
    env = CompileEnvironment.current()
    if (
        block in env.config_spec.reduction_loops.valid_block_ids()
        or env.registered_extent_owner(block) is not None
    ):
        return None
    return env.backend.static_rdim_size(max(1, env.block_sizes[block].size_hint()))


def fragment_grid(
    group: MppGroup, m: int, n: int, k: int, atom: FragmentAtom = ATOM_8X8
) -> tuple[int, int, int]:
    """The accumulator's ``(rows, cols, transposed)``: its 8x8 units over
    the op's M and N (N and M when transposed), for an op of ``m`` x ``n``
    over a K tile of ``k`` on ``atom``'s fragments, the rows those of one
    SIMD group's share when SIMD groups split them
    (``MppPlan.row_split``).  A wide tile keeps many fragments live in each
    lane; that is slower, not wrong, and the autotuner times it."""
    edge = atom.edge
    if m % edge or n % edge:
        raise metal_unsupported(
            f"a fragment matmul tile {m}x{n}x{k}: M and N must be multiples of {edge}"
        )
    if (why := k_tile_refusal(k, atom)) is not None:
        raise metal_unsupported(f"{why}; use a smaller K block")
    rows, cols, flipped = (
        (n // 8, m // 8, 1) if transposed(group) else (m // 8, n // 8, 0)
    )
    split = current_plan().row_split
    if rows % split or (rows // split) % (edge // 8):
        raise metal_unsupported(
            f"a fragment matmul tile of {rows * 8} rows split over {split} SIMD "
            "groups (metal_fragment_row_split): each takes whole "
            f"{edge}-row fragments"
        )
    return rows // split, cols, flipped


#: How a view's element load treats a dim (:func:`_dim_mode`).
_UNMASKED, _MASKED, _BROADCAST, _CLAMPED, _SIGNED = 0, 1, 2, 3, 4


def _dim_mode(
    cg: GenerateAST, view: View, d: int, dim: Dim, op: int, k_block: int
) -> int:
    """How a view's element loads index dim ``d`` (``op`` positions from the
    view's origin): a tile over a dim of size 1 broadcasts it (index 0, K
    masked at the loop's end only); otherwise the dim's extent masks it
    unless a tile dim's positions stay inside it at every tile, or a ``:``
    dim's inside its size.  A dim whose index adds a base that may be
    negative (one loaded from data) is masked below 0 as well.  An M or N
    tile whose loop's end is the dim's size clamps it instead of masking it
    (:func:`_view_element`): a position past the size is past the loop's
    end, where the element loops store nothing."""
    size = static_extent(view.tensor.size(view.positions[d]))
    if dim.full:
        return _MASKED if size is None or op > size else _UNMASKED
    if dim.base is not None and not (isinstance(dim.base, int) and dim.base >= 0):
        return _SIGNED
    k_end = None
    if dim.block_id == k_block:
        # The view's K extent is the loop's end (view_args), ``c`` times it
        # for a widened hl.arange over K, which covers [c * begin, c * end).
        states = cg.active_device_loops[k_block]
        k_end = static_int(states[-1].block_id_to_info[k_block].end_expr)
    if dim.factor != 1 and dim.base is None and k_end is not None:
        # Every position lies inside where every tile of the loop does.
        return _UNMASKED if tiles_in_range(cg, k_block, op, k_end) else _MASKED
    if dim.iota is not None or dim.base is not None or dim.factor != 1:
        return _MASKED
    if size == 1:
        return _BROADCAST
    if k_end is not None:
        size = k_end
    if tiles_in_range(cg, dim.block_id, op, size):
        return _UNMASKED
    if dim.block_id != k_block:
        info = cg.active_device_loops[dim.block_id][-1].block_id_to_info.get(
            dim.block_id
        )
        end = None if info is None else info.end_expr
        extent = _to_sympy(view.tensor.size(view.positions[d]))
        # The tile's origin, which a position past the extent reads, lies
        # inside the dim only where the loop begins at 0 or past it.
        begin = None if info is None else static_int(info.begin_expr)
        # The same size, not two sizes equal at these inputs only: keying the
        # bound kernel on their equality (is_end_matching_keyed) would rebind
        # it for inputs where they differ, to save a select.
        if (
            end is not None
            and begin is not None
            and begin >= 0
            and _specialized(end) == _specialized(extent)
        ):
            return _CLAMPED
    return _MASKED


def _max_offset(tensor: torch.Tensor) -> int | None:
    """The largest element offset from ``tensor``'s data pointer that its
    indices reach, ``sum((size - 1) * |stride|)``: what decides whether its
    offsets fit an ``int`` (a strided view's can pass 2**31 at few
    elements).  None when a size or stride isn't known at codegen."""
    reach = 0
    for size, stride in zip(tensor.size(), tensor.stride(), strict=True):
        n, step = static_extent(size), static_extent(stride)
        if n is None or step is None:
            return None
        reach += max(n - 1, 0) * abs(step)
    return reach


def _specialized(end: object) -> object:
    """A loop end with the sizes ``hl.specialize`` pins substituted."""
    if isinstance(end, sympy.Expr):
        return CompileEnvironment.current().specialize_expr(end)
    return end


def loads_ahead(begin: object, end: object) -> bool:
    """Whether a K loop from ``begin`` to ``end`` can load its fragment
    runs' operands a tile ahead (``range_num_stages=2``): both are known,
    the begin isn't negative and the end is past it, so the loop runs and
    its first tile's loads can go before it.  ``register_search_surface``
    offers the loop a stages slot only where its call's bounds pass, and
    codegen checks its loop's again under the slot, refusing the config
    (``BackendUnsupported``) where they don't."""
    first, last = static_int(begin), static_int(end)
    return first is not None and first >= 0 and last is not None and last > first


def whole_masks(cg: GenerateAST, dims: Iterable[tuple[int, int]]) -> list[str]:
    """The tile masks of the ``(block, op extent)`` dims of a computed operand
    whose every position lies inside its loop's range at every tile
    (:func:`tiles_in_range`): the loop's begin and end are known at codegen
    and its last tile ends by the end.  A lane's elements lie inside the
    op's tile and act as a thread inside the Scalar layout's
    (``virtual_thread``), so each such mask holds at every element, which
    builds it as true (``operand_elements.true_masks``) instead of comparing
    its index."""
    names = []
    for block, size in dims:
        mask = cg.mask_var(block)
        loop = static_loop(cg, block)
        if mask is None or loop is None:
            continue
        if tiles_in_range(cg, block, size, static_int(loop[0].end_expr)):
            names.append(mask)
    return names


def _share_tile(cg: GenerateAST, dtype: torch.dtype, n: int, k: int) -> _Share:
    """A shared rhs's two threadgroup tiles (:func:`can_share`): their name,
    a row's pitch in elements (the K tile, padded by :data:`SHARE_PAD`), the
    SIMD groups that build them, one per row share
    (``metal_fragment_row_split``, which ``MetalBackend.pre_codegen``
    requires), and a tile's size; ``n`` is the op's N, a tile's rows.
    Every SIMD group builds a share of the K tile's B fragments into the
    tile :data:`SHARE_PHASE` picks and reads all of them back
    (:func:`_emit_nax_steps`)."""
    plan = current_plan()
    if not plan_atom(cg).nax:
        raise metal_unsupported(
            "metal_fragment_share builds the 16x16 atom's B fragments; this plan "
            f"runs the 8x8 atom ({nax_refusal(cg, plan)})"
        )
    backend = CompileEnvironment.current().backend
    pitch = k + SHARE_PAD
    size = n * pitch
    buf = alloc_threadgroup_buffer(
        backend.dtype_str(dtype), 2 * size, prefix=SHARE_PREFIX
    )
    return buf, pitch, plan.row_split, size


def codegen_fragment_run(
    cg: GenerateAST, group: MppGroup, acc: ast.Name, values: tuple[object, object]
) -> ast.AST:
    """``_helion_mpp_run(acc, gid, lhs..., rhs..., ..., fragment=[lhs, rhs])``
    of a fragment group: each operand as a view's nine run arguments
    (``view_args``) or the names of its value cast to the operand's dtype,
    one per part over a K held as parts (:func:`_computed_parts`), and per
    operand ``(computed, view dims masked, bindings, wide, past, chain,
    hoisted, tile, share, whole, parts, narrow)``, where the bindings make a lane
    act as the
    thread holding the element at
    ``(_e_m or _e_n, _e_k)`` of a computed operand, ``wide`` marks a view
    whose indices may pass 2**31 and ``past`` names a computed operand's M
    or N tile's mask, index and offset when the mask is live
    (:func:`tile_mask`), for its loads past the tile's loop end
    (:func:`clamp_past_end`); ``chain`` names the result a chained operand
    is built from (:func:`_chain_name`), ``hoisted`` the fragments a hoisted
    one was built into (:func:`codegen_fragment_hoist`), ``tile`` the
    layout of a tile side's copy (:data:`TILE_COPY`), ``share`` a shared
    rhs's tiles (:func:`_share_tile`), ``whole`` the masks of a computed
    operand's blocks whose every tile is whole (:func:`whole_masks`) and
    ``narrow`` the type a narrowed view's elements are rounded to
    (``mpp_matmul._Operand.narrowed``).
    ``steps`` is the K tile's MMA steps, ``k_live`` its live length, which
    masks a computed operand's K tail
    (None when every tile is whole), ``facts`` the tile offsets' ``(offset,
    multiple, least, most)`` (:func:`offset_fact`), over which the run
    folds its elements' index arithmetic, ``tables`` the
    config's
    ``metal_tabulate_max_entries``, ``k_step`` the K loop's offset and
    step when it loads its operands a tile ahead (``range_num_stages=2``),
    else None, ``split`` the K loop's offset and the SIMD groups that
    split it (:func:`_split`), None for one, and ``kperm`` 2 where a 16x16
    atom's run over a K held as two parts takes K in permuted order
    (:meth:`FragmentAtom.side_decls`), else 1."""
    backend = CompileEnvironment.current().backend
    m, n, k = static_tile(cg, (group.m_block, group.n_block, group.k_block))
    op = dict(
        zip((group.m_block, group.n_block), op_dims(group, m, n, cg), strict=True)
    )
    op[group.k_block] = k
    parts: list[str] = []
    anchors: list[tuple[int, str | None]] = []
    outers: list[str] = []
    sides: list[str] = []
    plan = current_plan()
    for side, ((operand, blocks, k_pos), value, e) in enumerate(
        zip(group_sides(group), values, ("_e_m", "_e_n"), strict=True)
    ):
        view = operand.view
        if view is None and tile_side(group, side):
            # A widened view: copied into its tile like a view, as its 16-bit
            # elements, which the fragment loads widen (``_tile_loads``).
            view = operand.widened
        chain = None
        if operand.elements is not None:
            chain = _chain_name(cg, group, side, plan, op, k)
        hoisted = None if operand.hoist is None else hoist_name(group, side)
        tile = None
        whole: list[str] = []
        factor = 1
        if view is None:
            values_of = _computed_parts(group, operand, side, k_pos, value)
            op_parts = [
                cg.lift(backend.cast_ast(v, operand.dtype), prefix="_mpp_fv").id
                for v in values_of
            ]
            factor = len(op_parts)
            masks: list[int] = []
            wide = 0
            # Element ``_e_k`` of a K held as ``factor`` parts is part
            # ``_e_k % factor`` at index ``_e_k / factor`` of the K block.
            k_index = "_e_k" if factor == 1 else f"_e_k / {factor}"
            binds = virtual_thread(
                cg, ((blocks[1 - k_pos], e), (group.k_block, k_index))
            )
            outer = ""
            whole = whole_masks(
                cg, ((blocks[1 - k_pos], op[blocks[1 - k_pos]]), (group.k_block, k))
            )
            past = tile_mask(cg, blocks[1 - k_pos])
            if past is not None and past[0] in whole:
                # No load of the tile passes its loop's end.
                past = None
        else:
            op_parts, op_anchors, _, view_outer = view_args(
                cg, view, group.k_block, value
            )
            anchors += [(2 + len(parts) + i, a) for i, a in op_anchors]
            masks = [
                _dim_mode(cg, view, d, dim, op[dim.block_id], group.k_block)
                for d, dim in enumerate(view.dims)
            ]
            reach = _max_offset(view.tensor)
            wide = int(reach is None or reach >= 2**31)
            binds = []
            # An outer index inside its dim needs no check in each element's
            # load, where its select costs the load its address arithmetic.
            outer = "".join(
                f"({x}, {'None' if inside else s}, {st}, {a}), "
                for (x, s, st, a), inside in zip(
                    view_outer, outer_inside(cg, view), strict=True
                )
            )
            past = None
            if tile_side(group, side):
                shape = (op[group.m_block], k) if side == 0 else (k, op[group.n_block])
                # A narrowed view's tile holds the operand's type, which the
                # copy rounds each element to (``_TileCopy``); a widened
                # view's holds the view's type, which each lane widens its
                # fragment elements from as it loads them.
                held = (
                    operand.dtype if operand.narrowed is not None else view.tensor.dtype
                )
                tile_outer, pitch, vector = _tile_layout(view, shape, masks, held)
                buf = tile_buffer(
                    plan, group, backend.dtype_str(held), shape[tile_outer] * pitch
                )
                widen = backend.dtype_str(held) if held != operand.dtype else None
                tile = (
                    buf,
                    shape,
                    tile_outer,
                    pitch,
                    vector,
                    _TILE_TYPES[held],
                    widen,
                    backend.dtype_str(held) if operand.narrowed is not None else None,
                )
        share = None
        if side == 1 and group.share:
            # The tile's rows hold the op's K positions: ``k_factor`` per
            # index of a K block held as parts.
            share = _share_tile(
                cg, operand.dtype, op[group.n_block], k * group.k_factor
            )
        parts += op_parts
        outers.append(f"[{outer}]")
        # A narrowed view's elements are rounded to the operand's type.
        narrow = None
        if operand.view is not None and operand.narrowed is not None:
            narrow = backend.dtype_str(operand.dtype)
        sides.append(
            f"({int(operand.staged)}, {masks}, [{', '.join(binds)}], {wide}, "
            f"{past!r}, {chain!r}, {hoisted!r}, {tile!r}, {share!r}, {whole!r}, "
            f"{factor}, {narrow!r})"
        )
    k_live = _k_live(cg, group, k) if group.lhs.staged or group.rhs.staged else "None"
    if group.k_factor != 1 and k_live != "None":
        # In the op's K positions, ``k_factor`` per index of the K block.
        k_live = f"{group.k_factor} * ({k_live})"
    anchor_list = ", ".join(f"({p}, {a})" for p, a in anchors)
    facts = [
        fact
        for block in (group.m_block, group.n_block, group.k_block)
        if (fact := offset_fact(cg, block)) is not None
    ]
    config = cg.device_function.config
    stages = fragment_stages(
        CompileEnvironment.current().config_spec, config, group.k_block
    )
    # Loading a tile ahead needs the K offset's first value, the least of
    # its fact, which the first tile's loads before the loop read, and a
    # loop that runs.  The search offers 2 stages only on a K loop whose
    # call's bounds loads_ahead admits (``register_search_surface``); this
    # checks the loop codegen sees.
    k_step = None
    k_tiles = None
    # Tile sides load a tile ahead through their copies, between any bounds
    # (``pipeline_tile_copies``); the other sides' element loads need known
    # ones, unless no side loads per lane (chained or hoisted sides).
    tiles = [tile_side(group, side) for side in (0, 1)]
    pipe = stages >= 2 and any(tiles)
    per_lane = any(
        not tiles[side] and operand.elements is None and operand.hoist is None
        for side, operand in enumerate((group.lhs, group.rhs))
    )
    if stages >= 2 and (per_lane or not pipe):
        k_fact = offset_fact(cg, group.k_block)
        k_loop = static_loop(cg, group.k_block)
        end = None if k_loop is None else static_int(_specialized(k_loop[0].end_expr))
        if k_fact is None or k_loop is None or not loads_ahead(k_fact[2], end):
            raise metal_unsupported(
                "range_num_stages=2 on a K loop without known bounds it runs between"
            )
        assert end is not None  # loads_ahead admits known bounds only
        k_step = (k_fact[0], k_loop[2])
        k_tiles = -(-(end - k_loop[1]) // k_loop[2])
    atom = plan_atom(cg)
    natural, element = run_form(group, atom)
    return expr_from_string(
        f"{RUN}({acc.id}, {group.gid}, {', '.join(parts)}, "
        f"anchors=[{anchor_list}], outer=[{', '.join(outers)}], "
        f"steps={k * group.k_factor // atom.depth}, "
        f"k_live={k_live}, facts={facts!r}, "
        f"tables={metal_tabulate_max_entries(cg.device_function.config)}, "
        f"k_step={k_step!r}, split={_split(cg, group, k_tiles)!r}, "
        f"natural={int(natural)}, element={element!r}, pipe={int(pipe)}, "
        f"b_trans={int(b_transposed(group, atom))}, "
        f"kperm={_kperm(group, atom)}, "
        f"fragment=[{', '.join(sides)}])"
    )


def _kperm(group: MppGroup, atom: FragmentAtom) -> int:
    """The K order of the group's run (:meth:`FragmentAtom.side_decls`'
    ``kperm``): 2, a byte's two codes to a lane's B rows ``fm`` and ``fm +
    8``, for a 16x16 atom's run over a K held as two parts whose lanes build
    their own B elements; 1, natural order, otherwise, a shared B side's
    included (:func:`can_share`)."""
    return 2 if atom.nax and group.k_factor == 2 and not group.share else 1


def _computed_parts(
    group: MppGroup, operand: _Operand, side: int, k_pos: int, value: object
) -> list[ast.AST]:
    """A computed operand's value as the expressions a lane's elements read:
    the value itself, or, over a K held as ``k_factor`` per-thread parts
    (``factored_dims``: a ``torch.stack`` merged into K, the computed form
    ``operand_elements.OperandRecomputable`` admits), its parts, part ``r``
    the elements at the op's K positions ``k_factor * k + r``
    (:func:`fragment_run`).  Refuses (``BackendUnsupported``) parts over
    another dim, which an element computed at its own K position would read
    in only one of each ``factor`` rows, and a value of a K that long held
    as no parts, which has no thread layout."""
    if isinstance(value, FactoredValue):
        # The op's dims are the value's last two, after a batched op's batch.
        dim = value.dim - (value.part_fake.ndim - 2)
        if (value.block_id, value.factor, dim) != (
            group.k_block,
            group.k_factor,
            k_pos,
        ):
            raise metal_unsupported(
                f"a fragment operand held as {value.factor} parts over a dim "
                "other than its K (only a torch.stack merged into K is held as "
                "parts over K)"
            )
        # An operand over its K loop's block is never hoisted
        # (``mpp_matmul._hoist_invariant``).  A shared rhs's threads build
        # its tile from the parts as each lane would (``_share_row_writes``).
        assert operand.hoist is None
        return list(value.parts)
    if group.k_factor != 1:
        raise metal_unsupported(
            f"a fragment operand over a K of {group.k_factor} * a block that is "
            "not held as per-thread parts (only a merged torch.stack is)"
        )
    assert isinstance(value, ast.AST)
    return [value]


def run_form(group: MppGroup, atom: FragmentAtom) -> tuple[bool, str]:
    """Whether the group's run takes K in its natural order, and its
    operand fragments' element type.  A chained side reads its source's
    fragments a K step at a time, in order, and a tile side loads them so
    (:func:`tile_side`); such a run's operand fragments hold the operands'
    own type (half or bfloat) when both operands have it.  Any other 8x8 run
    keeps the K order :func:`emit_fragment_run` describes and float fragments
    by default, or holds matching half or bfloat operands in their own
    16-bit fragment type under ``metal_fragment_native_dtype``.  Operands of
    two float dtypes (``mpp_matmul._check_dtypes``) take float fragments,
    which hold either operand's values exactly, so each product and the float
    accumulation are those of a mixed MMA.  A 16x16 atom's run takes K in
    order, so a lane's four adjacent elements of a fragment that run along K
    are adjacent K positions (two apart over a K held as two parts whose
    lanes build their own B elements, whose order
    ``FragmentAtom.side_decls``' ``kperm`` permutes, :func:`_kperm`), and
    holds the operands' type (:func:`nax_refusal`), the cooperative tensors'
    input type, which their values take exactly."""
    natural = (
        atom.nax
        or any(o.elements is not None for o in (group.lhs, group.rhs))
        or any(tile_side(group, side) for side in (0, 1))
    )
    element = "float"
    if atom.nax and same_int8_operands(group):
        element = "char"
    elif (natural or current_plan().native_fragment_dtype) and same_16bit_operands(
        group
    ):
        element = CompileEnvironment.current().backend.dtype_str(group.lhs.dtype)
    return natural, element


def hoist_name(group: MppGroup, side: int) -> str:
    """The fragments a hoisted operand is built into before its loop."""
    return f"_frag_h{group.gid}_{side}"


def tile_buffer(plan: MppPlan, group: MppGroup, dtype: str, slots: int) -> str:
    """The threadgroup tile of a group's tile side, ``slots`` elements of
    ``dtype``: a tile an earlier loop's runs copy into, where that loop and
    the one the group's matmul runs in are sibling loops (both owned in one
    graph, so one ends before the other starts) and the group's loop copies
    into it nothing else, else a new tile.  Every copy into a tile follows
    a barrier that orders it after each SIMD group's reads of the tile's
    previous contents (:func:`emit_tile_copies`), the reads of an earlier
    loop's runs included, so the loops' tiles share storage as the copies
    of one loop's steps do (and as ``tile_sharing.share_tiles`` shares MPP
    tiles); a pipelined loop names its registers apart
    (:func:`pipeline_tile_copies`).  Attention over two key ranges in turn,
    as the DFlash drafter's over its context's keys and then its block's,
    then needs the threadgroup memory of one range's tiles."""
    assert plan.graphs is not None
    loop = plan.graphs.owner(group.matmul)
    if loop is not None and not _tracing_ops.is_for_loop_target(loop.target):
        loop = None
    if loop is not None:
        for buf, (key, loops) in plan.frag_tiles.items():
            if key == (dtype, slots) and all(
                other is not loop and other.graph is loop.graph for other in loops
            ):
                loops.append(loop)
                return buf
    buf = alloc_threadgroup_buffer(dtype, slots, prefix=TILE_PREFIX)
    if loop is not None:
        plan.frag_tiles[buf] = ((dtype, slots), [loop])
    return buf


#: The element types a tile side copies as raw bits: their bytes.
_TILE_TYPES = {torch.float16: 2, torch.bfloat16: 2, torch.float32: 4}
#: The threadgroup tiles of tile sides (:func:`tile_side`).
TILE_PREFIX = "_frag_tile"
#: A tile side's copy, ``_helion_frag_tile_copy(tile, (shape, outer, pitch,
#: vector, element bytes, widen, narrow), view..., masks=, wide=, outer=)``: the third argument of its
#: side's loop marker (:func:`fragment_run`), emitted by
#: :func:`emit_tile_copy`.
TILE_COPY = "_helion_frag_tile_copy"


def tile_view(group: MppGroup, side: int) -> View | None:
    """The device view the operand on ``side`` would copy into a tile: its
    own, or the half or bfloat view a float32 operand converts from
    (``mpp_matmul._Operand.widened``), copied as its 16-bit elements and
    widened at the fragment loads."""
    operand = (group.lhs, group.rhs)[side]
    return operand.view if operand.view is not None else operand.widened


def can_stage(group: MppGroup, side: int) -> bool:
    """Whether the operand on ``side`` can load its fragments from a
    threadgroup tile (``metal_fragment_stage``, :func:`tile_side`): a device
    view (:func:`tile_view`), not hoisted, the tile holding the run's
    operand type (both operands half, bfloat or float), over two dims of
    more than one element (a size-1 dim broadcasts, which a tile row
    can't).  In a transposed group (:func:`transposed`) the lhs view's
    fragments are the MMA's B side (:func:`_tile_loads`).  Not a few-row
    activation (``_Operand.few_rows``), which a transposed group reads as
    its 16-bit view, widened at each element in the order of
    :func:`_emit_by_fragment`, and whose tile was never checked against
    the GPU."""
    operand = (group.lhs, group.rhs)[side]
    view = tile_view(group, side)
    if (
        view is None
        or operand.hoist is not None
        or operand.few_rows
        or group.k_factor != 1
    ):
        # A tile side's loads take K in natural order, which a K held as
        # parts permutes (``FragmentAtom.side_decls``).
        return False
    dtype = operand.dtype
    if dtype not in _TILE_TYPES or {group.lhs.dtype, group.rhs.dtype} != {dtype}:
        return False
    return all(static_extent(view.tensor.size(p)) != 1 for p in view.positions)


def tile_side(group: MppGroup, side: int) -> bool:
    """Whether the run loads the operand on ``side`` from a threadgroup tile
    that every thread of the threadgroup copies from its view each time the
    run's loop body runs (``metal_fragment_stage``; :func:`emit_tile_copy`),
    with ``simdgroup_load``: one copy shared by the SIMD groups that split
    the rows, coalesced, in place of each lane's element loads."""
    return current_plan().stage and can_stage(group, side)


def can_share(group: MppGroup) -> bool:
    """Whether the SIMD groups splitting the group's rows can share its rhs through
    one threadgroup tile (``metal_fragment_share``): a rhs each lane
    computes at its elements (a dequantized weight; a few-row activation is
    a view), not chained, beside an lhs device view, both half or bfloat
    (the 16x16 atom's operands, :func:`nax_operands`), over a K held as one
    block or as per-thread parts (two 4-bit codes to a byte,
    ``MppGroup.k_factor``), whose element at the op's K position ``k`` is
    part ``k % factor`` of the block's index ``k / factor``
    (:func:`_computed_parts`): a shared tile holds the op's K positions, in
    natural order (:func:`_kperm`).  A shared rhs is built at each run,
    never hoisted (``mpp_matmul._hoist_invariant``).  Its group then keeps
    the lhs as the MMA's A, its rows (M) split over the SIMD groups, where a
    transposed group (:func:`transposed`) splits the rhs's rows and has each
    SIMD group reload the lhs."""
    rhs, lhs = group.rhs, group.lhs
    return (
        rhs.staged
        and rhs.elements is None
        and not lhs.staged
        and lhs.view is not None
        and {lhs.dtype, rhs.dtype} in ({torch.float16}, {torch.bfloat16})
    )


def whole_k(group: MppGroup) -> bool:
    """Whether the group runs once over a ``:`` K (no K loop accumulates it,
    nor is it a per-K-tile product), whose K tile is the whole extent."""
    return not group.levels and not is_tile_product(group)


def share_operands(plan: MppPlan) -> None:
    """Mark each group whose rhs the SIMD groups can share (:func:`can_share`)
    under ``metal_fragment_share``, before the planner reads the groups'
    orientation.  That is before it links a chained rhs
    (``mpp_matmul._link_element_staging``), which :func:`can_share` can't see
    yet: a group marked whose rhs it then chains fails, as any row split of a
    chained rhs does (:func:`row_split_refusal`)."""
    for group in plan.groups():
        if can_share(group):
            group.share = True


#: The threadgroup tiles a shared rhs is built into (:func:`can_share`).
SHARE_PREFIX = "_frag_share"
#: Which of the two shared tiles a shared run builds and reads: 0 at the
#: kernel's start, flipped after every such run.  Every SIMD group runs the
#: kernel's runs in one order, so it holds one value across them.
SHARE_PHASE = "_frag_phase"
#: Halves a shared tile's rows are padded by, so the rows a lane group reads
#: start in different banks.
SHARE_PAD = 8
#: A shared rhs's tiles (:func:`_share_tile`): name, row pitch, building
#: SIMD groups, a tile's size.
_Share = tuple[str, int, int, int]


def _tile_layout(
    view: View, shape: tuple[int, int], modes: list[int], held: torch.dtype
) -> tuple[int, int, int]:
    """A tile side's ``(outer, pitch, vector)`` for a tile of ``held``
    elements: the op dim its tile rows run over (the other, its tile
    columns, is the view's unit-stride dim when it has one), its row pitch
    in elements, padded by 16 bytes so the rows of an 8 x 8 load start in
    different banks, and the elements each thread copies at a time: 8 bytes'
    worth of the tile where the columns are unit stride, unmasked and a
    multiple of it, else 1."""
    inner = 1 if view.strides[1] == 1 or view.strides[0] != 1 else 0
    outer = 1 - inner
    size = _TILE_TYPES[held]
    vector = 8 // size
    if view.strides[inner] != 1 or modes[inner] != _UNMASKED or shape[inner] % vector:
        vector = 1
    return outer, shape[inner] + 16 // size, vector


def _k_live(cg: GenerateAST, group: MppGroup, k: int) -> str:
    """The live length of the group's K tile, ``end - offset``, where its
    last tile may pass the K extent (:func:`tiles_in_range`), else
    ``"None"``: the bound past which a computed operand's elements are 0."""
    info = cg.active_device_loops[group.k_block][-1].block_id_to_info[group.k_block]
    if tiles_in_range(cg, group.k_block, k, static_int(info.end_expr)):
        return "None"
    return f"{info.end_var_name} - {cg.offset_var(group.k_block)}"


def codegen_fragment_hoist(state: CodegenState, group: MppGroup, side: int) -> ast.AST:
    """``_helion_mpp_frag_hoist(value, name, role, position, steps, count,
    natural, element, k_live, binds)`` before the loop of a hoisted operand
    (``mpp_matmul._hoist_invariant``, under ``metal_fragment_hoist``): the
    operand's fragments for every MMA step of its op, built once into
    ``name``, ``steps * count`` of them, the MMA's A fragments (``role`` 0)
    or B fragments (1), over M (``position`` ``_e_m``, the lhs) or N, in
    the order and type of its run
    (:func:`run_form`); ``k_live`` is the live length of a K tile past
    the operand's extent, whose elements there are 0, as a run's are
    (:func:`fragment_run`), or None; ``binds`` make a lane act as the thread
    holding an element.  Its run reads them (:func:`emit_fragment_run`)."""
    cg = state.codegen
    backend = CompileEnvironment.current().backend
    # An operand over its K loop's block is never hoisted
    # (``mpp_matmul._hoist_invariant``), and one over a K held as parts is.
    assert group.k_factor == 1
    m, n, k = static_tile(cg, (group.m_block, group.n_block, group.k_block))
    atom = plan_atom(cg)
    rows, cols, flipped = fragment_grid(group, *op_dims(group, m, n, cg), k, atom)
    role = side ^ flipped
    operand, blocks, k_pos = group_sides(group)[side]
    position = "_e_m" if side == 0 else "_e_n"
    binds = virtual_thread(cg, ((blocks[1 - k_pos], position), (group.k_block, "_e_k")))
    value = cg.lift(backend.cast_ast(state.ast_arg(0), operand.dtype), prefix="_mpp_fv")
    natural, element = run_form(group, atom)
    k_live = _k_live(cg, group, k)
    # A hoisted B is never held transposed (:func:`b_transposed`).
    return cg.lift(
        expr_from_string(
            f"{FRAG_HOIST}({value.id}, {hoist_name(group, side)!r}, {role}, "
            f"{position!r}, {k // atom.depth}, {cols if role else rows}, "
            f"{int(natural)}, {element!r}, {k_live}, [{', '.join(binds)}])"
        ),
        prefix="_frag_hv",
    )


def _chain_name(
    cg: GenerateAST,
    group: MppGroup,
    side: int,
    plan: MppPlan,
    op: Mapping[int, int],
    k: int,
) -> str:
    """The name of the result a chained side is built from, after checking
    that the source's op covers the side's fragments: its M and N op dims
    are the side's (the consumer's M or N, and its K tile)."""
    source = chain_source(group, side, plan)
    sm, sn, _ = static_tile(cg, (source.m_block, source.n_block, source.k_block))
    sm, sn = op_dims(source, sm, sn, cg)
    if side == 0:
        want = (op[group.m_block], k)
    else:
        want = (k, op[group.n_block])
    if (sm, sn) != want:
        raise metal_unsupported(
            f"a fragment operand built from another op's {sm}x{sn} result over "
            f"a {want[0]}x{want[1]} tile"
        )
    # The source's op, ``_helion_mpp_run(acc, ...)``: its accumulator is the
    # cooperative root the side reads.
    code = source.matmul.meta["codegen"]
    if isinstance(code, ast.Name):
        return code.id
    assert isinstance(code, ast.Call) and isinstance(code.args[0], ast.Name)
    return code.args[0].id


def _loop_owner(group: MppGroup) -> object:
    """The K loop node ``group`` accumulates in (its fold's for a folded
    per-tile product)."""
    if group.levels:
        return group.levels[0].owner
    assert group.fold is not None
    return group.fold.levels[0].owner


def _loop_fragments(cg: GenerateAST, group: MppGroup) -> int:
    """The accumulator fragments of the fragment groups of ``group``'s K
    loop, its own included: what a split's combine adds."""
    loop = _loop_owner(group)
    total = 0
    for other in current_plan().by_matmul.values():
        if _loop_owner(other) is loop:
            m, n, _ = static_tile(cg, (other.m_block, other.n_block, other.k_block))
            m, n = op_dims(other, m, n, cg)
            total += (m // 8) * (n // 8)
    return total


def _split(
    cg: GenerateAST, group: MppGroup, tiles: int | None
) -> tuple[str, int] | None:
    """A fragment run's K loop's offset and the SIMD groups that split the
    loop (the plan's ``split``), or None when one SIMD group runs it.
    Refuses (``BackendUnsupported``) a split whose combine needs more
    threadgroup memory than there is, and one into more SIMD groups than
    the loop's ``tiles`` when it loads a tile ahead (``tiles`` given): a
    SIMD group without a tile would load past the loop's end before it."""
    split = current_plan().split
    if split == 1:
        return None
    fragments = _loop_fragments(cg, group)
    combine = (split - 1) * fragments * SIMD_WIDTH * 8
    if combine > MAX_THREADGROUP_MEMORY_BYTES:
        raise metal_unsupported(
            f"a fragment K loop split over {split} SIMD groups (num_warps): adding "
            f"their {fragments} accumulator fragments takes {combine} bytes of "
            f"threadgroup memory (max {MAX_THREADGROUP_MEMORY_BYTES}); lower num_warps"
        )
    if tiles is not None and split > tiles:
        raise metal_unsupported(
            f"range_num_stages=2 on a K loop of {tiles} tiles split over {split} "
            "SIMD groups (num_warps): a SIMD group without a tile would load "
            "past the loop's end"
        )
    return cg.offset_var(group.k_block), split


def is_fragment_acc(call: ast.Call) -> bool:
    """Whether a ``_helion_mpp_acc`` call declares a fragment group's
    accumulator (:func:`emit_fragment_acc`)."""
    return keyword(call, "fragment") is not None


def fragment_run_binds(call: ast.Call) -> list[list[ast.Tuple]]:
    """A ``_helion_mpp_run``'s per-operand bindings when it is a fragment
    run; ``[]`` for an MPP run."""
    sides = keyword(call, "fragment")
    if sides is None:
        return []
    assert isinstance(sides, ast.List)
    out: list[list[ast.Tuple]] = []
    for side in sides.elts:
        assert isinstance(side, ast.Tuple)
        binds = side.elts[2]
        assert isinstance(binds, ast.List)
        out.append(cast("list[ast.Tuple]", binds.elts))
    return out


def _view_element(
    args: list[ast.expr],
    masks: list[int],
    outer: list[list[ast.expr]],
    index: tuple[str, str],
    wide: int,
    element: str = "float",
    narrow: str | None = None,
) -> ast.expr:
    """A view's element at ``index`` (the op's two positions from its
    origin) as an ``element`` (the run's fragment type), rounded first to
    ``narrow`` for a narrowed view (``mpp_matmul._Operand.narrowed``): a load, masked to
    0 past each masked dim's extent, below 0 on a dim whose base may be
    negative, and where an outer index lies outside its dim; a broadcast
    dim reads index 0, and a clamped dim its origin past its extent
    (:func:`_dim_mode`).

    The masks compare positions in their own type, an ``hl.grid``
    coordinate's ``long`` included.  The address takes each position once
    it lies inside its dim, in ``long`` for a ``wide`` view, one that may
    hold 2**31 elements or more, and in ``int`` otherwise, which keeps the
    per-element index arithmetic 32-bit.

    A masked load also carries the pointer with each masked position moved
    inside its dim (``INSIDE_LOAD``): a position below 0 reads index 0, one
    past the tensor's size its last index, an outer index outside its dim
    index 0.  Where the walker loads unconditionally
    (``msl_ast_walker.select_masked_loads``), it loads there and selects 0
    for the masked elements; a lane's elements that run along an unmasked
    dim then stay consecutive, which Metal loads together, where a select of
    the whole offset makes each element's address its own."""
    tensor = args[0]
    offset, inside, terms = _view_terms(args, masks, outer, index, wide)
    if not terms:
        value = f"tl.load({src(tensor)} + ({' + '.join(offset) or '0'}), None)"
    else:
        value = (
            f"tl.load({src(tensor)} + ({' + '.join(offset) or '0'}), "
            f"{' and '.join(terms)}, other=0, "
            f"{INSIDE_LOAD}={src(tensor)} + ({' + '.join(inside) or '0'}))"
        )
    if narrow is not None:
        value = f"static_cast({narrow}, {value})"
    return parse_expr(f"static_cast({element}, {value})")


def _view_terms(
    args: list[ast.expr],
    masks: list[int],
    outer: list[list[ast.expr]],
    index: tuple[str, str],
    wide: int,
) -> tuple[list[str], list[str], list[str]]:
    """A view element's load (:func:`_view_element`) as its offset's terms,
    the terms with each masked position moved inside its dim, and the
    mask's terms (none for a load that needs no mask)."""
    _, *dims = args

    def term(position: str, stride: ast.expr, narrow: bool = True) -> str:
        """A position inside its dim times its stride, in the address's
        type; an outer index (not ``narrow``) keeps its own unless wide."""
        if wide:
            position = f"static_cast(long, {position})"
        elif narrow:
            position = f"static_cast(int, {position})"
        return f"{position} * {src(stride)}"

    offset: list[str] = []
    # The offset with each masked position moved inside its dim, for an
    # unconditional load (``INSIDE_LOAD``).
    inside: list[str] = []
    terms: list[str] = []
    for d, i in enumerate(index):
        o, e, size, stride = dims[4 * d : 4 * d + 4]
        at = f"({src(o)} + {i})"
        if masks[d] == _BROADCAST:
            # K past the loop's end (the view's K extent) reads 0; rows and
            # columns past M's and N's are never stored.
            if i == "_e_k":
                terms.append(f"{at} < {src(e)}")
            continue
        if masks[d] == _CLAMPED:
            # A row or column past the extent, the tile's loop end, is never
            # stored, so its value is free: it reads the tile's first, which
            # lies inside the extent at every tile the loop runs (or 0, where
            # every lane's lies past a constant extent: element_offsets).
            at = f"({at} if {at} < {src(e)} else {src(o)})"
        offset.append(term(at, stride))
        if masks[d] in (_MASKED, _SIGNED):
            if masks[d] == _SIGNED:
                terms.append(f"0 <= {at}")
            terms.append(f"{at} < {src(e)}")
            if ast.dump(e) != ast.dump(size):
                terms.append(f"{at} < {src(size)}")
            # An unmasked element lies inside the dim, so its own offset is
            # exact in ``int``; a masked one may lie anywhere.
            moved = f"(0 if {at} < 0 else ({at} if {at} < {src(size)} else {src(size)} - 1))"
            inside.append(term(moved, stride))
        else:
            inside.append(offset[-1])
    for x, size, stride in outer:
        offset.append(term(src(x), stride, narrow=False))
        if not inside_dim(size):
            live = f"0 <= {src(x)} and {src(x)} < {src(size)}"
            terms.append(live)
            inside.append(term(f"({src(x)} if {live} else 0)", stride, narrow=False))
        else:
            inside.append(offset[-1])
    return offset, inside, terms


def _literal_view(
    args: list[ast.expr],
    masks: list[int],
    outer: list[list[ast.expr]],
    index: tuple[str, str],
    wide: int,
    narrow: str | None,
) -> ast.expr:
    """A view side's view as its marker carries it (:func:`_side_view`): the
    tensor by its name as a string, which the walker's counts of a buffer's
    uses (``select_masked_loads``) then don't see as a use."""
    tensor = args[0]
    if not isinstance(tensor, ast.Name):
        return ast.Constant(None)
    return ast.Tuple(
        [
            ast.Tuple([ast.Constant(tensor.id), *args[1:]], ast.Load()),
            _literal(tuple(masks)),
            ast.List([ast.Tuple(list(o), ast.Load()) for o in outer], ast.Load()),
            _literal(index),
            ast.Constant(wide),
            ast.Constant(narrow),
        ],
        ast.Load(),
    )


def fragment_run(
    call: ast.Call,
    acc_call: ast.Call,
    rerun: Callable[[Mapping[str, ast.expr], set[str], list[ast.AST]], list[ast.stmt]],
) -> ast.For:
    """The loop that replaces a fragment run ``call`` (after
    ``_Copies.rewrite_run``) of the group whose accumulator ``acc_call``
    declares: over the K tile's MMA steps, the loop over the elements each
    lane holds of the MMA's A fragments, then of its B fragments, each
    writing the operand's value at the element (``_helion_mpp_put``).  A
    computed operand's element is its value's name with the Scalar
    statements it reads re-run by ``rerun(binds, reads, checked)``, under
    its bindings, their loads past the M or N tile's loop end read at the
    tile's first position (:func:`clamp_past_end`), and is 0 past the K
    tile's live length; a view's is a load masked or clamped at the view's
    extents (:func:`_view_element`)."""
    grid = keyword(acc_call, "fragment")
    assert grid is not None
    (
        steps,
        k_live,
        facts,
        tables,
        k_step,
        split,
        natural,
        element_arg,
        pipe,
        b_trans,
        kperm,
        sides,
    ) = (
        keyword(call, name)
        for name in (
            "steps",
            "k_live",
            "facts",
            "tables",
            "k_step",
            "split",
            "natural",
            "element",
            "pipe",
            "b_trans",
            "kperm",
            "fragment",
        )
    )
    assert grid is not None and steps is not None and facts is not None
    assert tables is not None and k_step is not None and split is not None
    assert natural is not None and element_arg is not None and pipe is not None
    assert b_trans is not None and kperm is not None and isinstance(sides, ast.List)
    element = ast.literal_eval(element_arg)
    flipped = ast.literal_eval(grid)[2]
    outer = run_outer(call)
    pos = 2
    computed = False
    loops: list[list[ast.stmt]] = []
    chains: list[str | None] = []
    hoists: list[str | None] = []
    tiles: list[ast.expr] = []
    shares: list[_Share | None] = []
    # A view side's view, which its emission may read four elements at a
    # time (:func:`_vector_reads`).
    views: list[ast.expr] = []
    for i, (side, binds_list) in enumerate(
        zip(sides.elts, fragment_run_binds(call), strict=True)
    ):
        assert isinstance(side, ast.Tuple)
        staged, masks, wide, past, chain, hoisted, share, whole, factor, narrow = (
            ast.literal_eval(side.elts[j]) for j in (0, 1, 3, 4, 5, 6, 8, 9, 10, 11)
        )
        chains.append(chain)
        hoists.append(hoisted)
        shares.append(share)
        computed |= bool(staged)
        tile = ast.literal_eval(side.elts[7])
        if tile is not None:
            # Copied into its tile (:func:`emit_tile_copy`) and loaded from
            # it, with no element loop.
            buf, *layout = tile
            tiles.append(
                ast.Call(
                    ast.Name(TILE_COPY, ast.Load()),
                    [
                        ast.Name(buf, ast.Load()),
                        _literal(tuple(layout)),
                        *call.args[pos : pos + 9],
                    ],
                    [
                        ast.keyword("masks", _literal(tuple(masks))),
                        ast.keyword("wide", ast.Constant(wide)),
                        ast.keyword(
                            "outer",
                            ast.List(
                                [ast.Tuple(list(o), ast.Load()) for o in outer[i]],
                                ast.Load(),
                            ),
                        ),
                    ],
                )
            )
            pos += 9
            loops.append([])
            views.append(ast.Constant(None))
            continue
        tiles.append(ast.Constant(None))
        index = ("_e_m", "_e_k") if i == 0 else ("_e_k", "_e_n")
        views.append(ast.Constant(None))
        if staged:
            # Over a K held as ``factor`` parts (:func:`_computed_parts`), the
            # element at K position ``_e_k`` is part ``_e_k % factor``, which
            # the fold resolves where a lane's K positions have known
            # residues.
            names = call.args[pos : pos + factor]
            pos += factor
            picked = src(names[-1])
            for r in range(factor - 2, -1, -1):
                picked = f"({src(names[r])} if _e_k % {factor} == {r} else {picked})"
            value = parse_expr(f"static_cast({element}, {picked})")
            if not (isinstance(k_live, ast.Constant) and k_live.value is None):
                assert k_live is not None
                # 0 of the fragments' type: a half or bfloat select of a
                # float 0 would be float.
                zero = "0.0" if element == "float" else f"static_cast({element}, 0.0)"
                value = parse_expr(
                    f"({src(value)} if _e_k < {src(k_live)} else {zero})"
                )
        else:
            value = _view_element(
                call.args[pos : pos + 9], masks, outer[i], index, wide, element, narrow
            )
            views[-1] = _literal_view(
                call.args[pos : pos + 9], masks, outer[i], index, wide, narrow
            )
            pos += 9
        put = ast.Expr(ast.Call(ast.Name(PUT, ast.Load()), [value], []))
        binds: dict[str, ast.expr] = {}
        for b in binds_list:
            name, expr = b.elts
            binds[cast("str", ast.literal_eval(name))] = expr
        stmts = rerun(binds, names_read(put), [value])
        if whole:
            stmts = unmask_loads(true_masks(stmts, set(whole)), set(whole))
        if past is not None:
            mask, tile_index, offset = past
            position = index[0] if i == 0 else index[1]
            stmts = clamp_past_end(stmts, mask, tile_index, offset, binds, position)
        # A hoisted side's fragments were built before the loop.  An
        # element makes its selects of bfloat values in float
        # (``msl_expr.float_selects``, ``MMA_FENCE``).
        loops.append([] if hoisted is not None else float_selects([*stmts, put]))
    assert pos == len(call.args)
    a_side = 1 if flipped else 0
    body: list[ast.stmt] = [
        ast.For(
            ast.Name("_it", ast.Store()),
            ast.Call(
                ast.Name(marker, ast.Load()),
                [
                    ast.Constant(chains[side]),
                    ast.Constant(hoists[side]),
                    tiles[side],
                    _share_arg(shares[side]),
                    views[side],
                ],
                [],
            ),
            loops[side],
            [],
        )
        for marker, side in ((FRAG_A, a_side), (FRAG_B, 1 - a_side))
    ]
    loop = ast.For(
        ast.Name("_it", ast.Store()),
        ast.Call(
            ast.Name(FRAG_RUN, ast.Load()),
            [
                call.args[0],
                steps,
                facts,
                tables,
                k_step,
                split,
                natural,
                element_arg,
                pipe,
                b_trans,
                # Whether it works around Metal's compiler (``_Run.guarded``):
                # bfloat fragments over a computed operand.
                ast.Constant(computed and element == "bfloat"),
                kperm,
            ],
            [],
        ),
        body,
        [],
    )
    ast.fix_missing_locations(loop)
    return loop


# MSL emission (msl_ast_walker).


def _grid(state: EmitState, root: str) -> tuple[int, int, bool]:
    rows, cols, flipped = state.fragments[root]
    return rows, cols, bool(flipped)


def _element_names(flipped: bool) -> tuple[str, str]:
    """The names of an accumulator element's position along a fragment's
    rows and along its columns."""
    return ("_e_n", "_e_m") if flipped else ("_e_m", "_e_n")


def _copies(pad: str, count: int, lines: list[str]) -> list[str]:
    """``lines``, written for an index ``_fi``, once per ``_fi < count``, each
    in a block of its own with ``_fi`` a constant, so every fragment index is
    one and the fragments stay in registers."""
    out: list[str] = []
    for i in range(count):
        out += [f"{pad}{{", f"{pad}    constexpr short _fi = {i};", *lines, f"{pad}}}"]
    return out


def frag_acc_type(state: EmitState, root: str) -> str:
    """The C++ element type of fragment accumulator ``root``: ``"float"``
    for float accumulators and float32 folds of int32 products
    (``coop_fold_float``), ``"int"`` for int32 accumulators and int32 folds."""
    if root in state.coop_fold_float:
        return "float"
    entry = state.coop_group.get(root)
    if entry is not None and entry[1][2] == "int":
        return "int"
    return "float"


def fragment_elements(
    coop: str,
    root: str,
    pad: str,
    state: EmitState,
    body: Callable[..., list[str]],
    read: bool = True,
    runs: RunStore | None = None,
) -> list[str]:
    """A loop over the accumulator elements a lane holds, inside its block,
    unrolled (:func:`_copies`): each element's row and column in ``_e_m`` and
    ``_e_n``, its value in ``_fv`` (unless the body doesn't ``read`` it) and
    its lvalue in ``state.put`` around the lines ``body(indent)`` emits.
    With ``runs``, the store that ends ``body`` (``body(indent, True)``
    captures it) writes four elements at a time (``msl_ast_walker._RunStore``):
    on the 16x16 atom a lane's elements ``4 q`` to ``4 q + 3`` lie in one
    row at four adjacent columns (:meth:`FragmentAtom.acc_position`)."""
    rows, cols, flipped = _grid(state, root)
    row, col = _element_names(flipped)
    block_m, block_n = state.coop_tile[root]
    inner = pad + "    "
    atom = state_atom(state)
    element = atom.element(coop)
    row_at, col_at = atom.acc_position(cols, state.row_base)
    lines = [f"{inner}int {row} = {row_at};", f"{inner}int {col} = {col_at};"]
    saved = state.put
    state.put = element
    acc_t = frag_acc_type(state, root)
    value = [f"{acc_t} _fv = {element};"] if read else []
    captured = runs is not None
    if root in state.coop_rounded:
        lines += [
            f"{inner}if (_e_m < {block_m} && _e_n < {block_n}) {{",
            *(f"{inner}    {line}" for line in value),
            *body(len(inner) + 4, *([True] if captured else [])),
            f"{inner}}}",
        ]
    else:
        lines += [
            *(f"{inner}{line}" for line in value),
            *body(len(inner), *([True] if captured else [])),
        ]
    state.put = saved
    count = 2 * rows * cols
    if runs is None:
        return _copies(pad, count, lines)
    out: list[str] = []
    for first in range(0, count, 4):
        out += [f"{pad}{{", *runs.declarations(pad + "    ")]
        for r in range(4):
            out += [
                f"{pad}    {{",
                f"{pad}        constexpr short _fi = {first + r};",
                f"{pad}        constexpr ushort _er = {r};",
                *(f"    {line}" for line in lines),
                f"{pad}    }}",
            ]
        out += [*runs.store(pad + "    "), f"{pad}}}"]
    return out


def emit_fragment_acc(
    name: str, call: ast.Call, parts: list[str], pad: str, state: EmitState
) -> None:
    """Declare a fragment group's accumulator, its ``rows * cols`` float
    8x8 fragments or, on the 16x16 atom, a lane's ``2 * rows * cols`` float
    elements of its blocks (:class:`FragmentAtom`), filled with the seed
    value or from the staged seed tile, or copied from another fragment
    group's elements (``carry``, ``mpp_matmul._carry_seeds``).  When SIMD
    groups split the K loops, only the first starts from the seed value;
    the others add their tiles to 0 (:func:`emit_split_combine`)."""
    grid = keyword(call, "fragment")
    assert grid is not None
    rows, cols, flipped, split, nax = ast.literal_eval(grid)
    # This SIMD group's rows of the tile and the plan's atom, set before the
    # kernel's first statement (``metal_jit._fragment_row_split``).
    assert state.row_split == split, (state.row_split, split)
    assert state.row_base == (f" + {SIMDGROUP} * {8 * rows}" if split > 1 else "")
    assert state.nax == bool(nax), (state.nax, nax)
    fill = ast.literal_eval(call.args[7])
    block_m, block_n = (ast.literal_eval(a) for a in call.args[11:ACC_SEED])
    tm, tn = (ast.literal_eval(a) for a in call.args[1:3])
    seed = ast.literal_eval(call.args[ACC_SEED])
    state.declare(name)
    state.coop[name] = name
    state.coop_group[name] = (
        ast.literal_eval(call.args[0]),
        ast.literal_eval(call.args[4]),
    )
    if keyword(call, "fold") is not None:
        # A fold's update reads its product's element at the same slot: both
        # are fragments of one grid, whose lane layout is fixed.
        state.coop_fold.add(name)
        bits = keyword(call, "bits")
        if bits is not None and ast.literal_eval(bits) == "float":
            # Float32 carry over an int32 product is stored natively as float[].
            state.coop_fold_float.add(name)
    state.coop_tile[name] = (block_m, block_n)
    state.fragments[name] = (rows, cols, flipped)
    if keyword(call, "by_fragment") is not None:
        state.by_fragment.add(name)
    # The fragments cover the op's M and N, which are cut to the loops'
    # extents and so lie inside the blocks unless a block of 1 grew to 8.
    if tm > block_m or tn > block_n:
        state.coop_rounded.add(name)
    acc_t = frag_acc_type(state, name)
    if acc_t == "int":
        ival = int(fill if seed is None else 0)
        start = repr(ival)
        if ival and state.split > 1:
            start = f"{SIMDGROUP} == 0 ? {start} : 0"
    else:
        value = float(fill if seed is None else 0.0)
        start = f"{value!r}f"
        if value and state.split > 1:
            start = f"{SIMDGROUP} == 0 ? {start} : 0.0f"
    # Another fragment group's result (``mpp_matmul._carry_seeds``), which
    # a lane holds at the same slots when both grids are one; a K loop SIMD
    # groups split starts from a filled accumulator alone
    # (``operand_elements``).
    carry = keyword(call, "carry")
    source = None if carry is None else state.coop[ast.literal_eval(carry)]
    if source is not None and state.fragments[source] != (rows, cols, flipped):
        raise metal_unsupported(
            "a fragment accumulator that starts from another fragment group's "
            "result over another grid"
        )
    count = 2 * rows * cols if nax else rows * cols
    if nax:
        parts.append(f"{pad}{acc_t} {name}[{count}];")
    else:
        parts.append(f"{pad}simdgroup_float8x8 {name}[{count}];")
    if source is not None:
        parts += [f"{pad}{name}[{i}] = {source}[{i}];" for i in range(count)]
    elif nax:
        parts += [f"{pad}{name}[{i}] = {start};" for i in range(count)]
    else:
        parts += [
            f"{pad}{name}[{i}] = make_filled_simdgroup_matrix<float, 8, 8>({start});"
            for i in range(count)
        ]
    if seed is not None:
        # As ``_emit_coop_acc``'s staged seed: between barriers.
        parts += [
            f"{pad}threadgroup_barrier(mem_flags::mem_threadgroup);",
            *fragment_elements(
                name,
                name,
                pad,
                state,
                lambda indent: [
                    f"{' ' * indent}{state.put} = {seed}[_e_m * {block_n} + _e_n];"
                ],
                read=False,
            ),
            f"{pad}threadgroup_barrier(mem_flags::mem_threadgroup);",
        ]


def _run_setup(
    stmt: ast.For, state: EmitState, root: str
) -> tuple[
    int, list[tuple[ast.For, str, int, tuple[str, str]]], dict[str, Fact], int, bool
]:
    """A fragment run's step count, its sides ``(loop, fragment array,
    units, position declarations)``, the facts its elements fold over, its
    table cap (``metal_tabulate_max_entries``) and whether it takes lane
    order (:func:`_lane_order`); ``root`` is its accumulator's.  A side's
    units are the grid's 8-row (A) or 8-column (B) units its fragments
    cover.  A run in natural K order (a chained side,
    :func:`_chain_refusal`) takes K positions ``depth * s`` to ``depth * (s
    + 1) - 1`` at step ``s`` (:class:`FragmentAtom`); one in lane order a
    lane's run of K positions over the steps; any other the order
    :func:`emit_fragment_run` describes."""
    assert isinstance(stmt.iter, ast.Call)
    _, steps, facts_arg, tables, _, _, natural, _, _, b_trans, _, kperm_arg = (
        stmt.iter.args
    )
    rows, cols, flipped = _grid(state, root)
    row, col = _element_names(flipped)
    a_loop, b_loop = stmt.body
    assert isinstance(a_loop, ast.For) and isinstance(b_loop, ast.For)
    facts = lane_facts(state)
    for name, multiple, least, most in ast.literal_eval(facts_arg):
        facts[name] = Fact(multiple, least, most)
    n_steps = ast.literal_eval(steps)
    in_order = bool(ast.literal_eval(natural))
    atom = state_atom(state)
    transposed = bool(ast.literal_eval(b_trans))
    table_cap = ast.literal_eval(tables)
    kperm = ast.literal_eval(kperm_arg)

    def make(lanes: bool) -> list[tuple[ast.For, str, int, tuple[str, str]]]:
        return [
            (
                a_loop,
                "_frag_a",
                rows,
                atom.side_decls(
                    0, row, state.row_base, in_order, n_steps, lanes=lanes, kperm=kperm
                ),
            ),
            (
                b_loop,
                "_frag_b",
                cols,
                atom.side_decls(
                    1, col, "", in_order, n_steps, transposed, lanes, kperm=kperm
                ),
            ),
        ]

    sides = make(False)
    # Not in a K loop that loads a tile ahead, whose elements read the
    # registers loaded the iteration before and take no window, nor with a
    # shared B side, whose SIMD groups each build some of its fragments.
    lanes = (
        atom.nax
        and in_order
        and transposed
        and kperm == 1
        and ast.literal_eval(stmt.iter.args[4]) is None
        and _side_share(b_loop) is None
        and _lane_order(sides, lambda: make(True), n_steps, facts, table_cap, state)
    )
    if lanes:
        sides = make(True)
    return n_steps, sides, facts, table_cap, lanes


def _lane_order(
    sides: list[tuple[ast.For, str, int, tuple[str, str]]],
    lane_sides: Callable[[], list[tuple[ast.For, str, int, tuple[str, str]]]],
    n_steps: int,
    facts: dict[str, Fact],
    tables: int,
    state: EmitState,
) -> bool:
    """Whether a 16x16-atom run whose sides are both laid out as A
    fragments takes lane order (:meth:`FragmentAtom.side_decls`, the sides
    ``lane_sides`` builds) rather than natural order (``sides``): where a
    side's elements read packed sub-byte codes (straddling or single-word,
    ``bit_windows.find_codes(..., folded=True)``) that in lane order form an
    array window of 32-bit words with constant shifts
    (``bit_windows._array_window``); and no side is chained,
    hoisted or a tile, which read their fragments in natural order (nor,
    :func:`_run_setup`, in a K loop that loads a tile ahead).  On an
    M5 Max the 5-bit 202048 x 6656 projection at 8 rows ([16, 16, 128] over
    8 SIMD groups) took 1568 us so, 1798 us in natural order with a window
    per step."""
    for loop, *_ in sides:
        assert isinstance(loop.iter, ast.Call)
        if (
            ast.literal_eval(loop.iter.args[0]) is not None
            or _hoisted(loop) is not None
            or _side_tile(loop) is not None
        ):
            return False
    packed = []
    for side, (loop, _, _, decls) in enumerate(sides):
        if not loop.body:
            continue
        body, env, element_facts = element_body(loop, decls, 0, 0, facts, tables, state)
        if find_codes(body, env, element_facts, state.tensor_types, True):
            packed.append(side)
    atom = state_atom(state)
    for side in packed:
        loop, _, count, decls = lane_sides()[side]
        codes: list[list[Code]] = []
        merged: dict[str, Fact] = {}
        for step in range(n_steps):
            for i in range(atom.side_elements(count)):
                body, env, element_facts = element_body(
                    loop, decls, step, i, facts, tables, state
                )
                # The finder adds the facts of the floor terms it resolves.
                codes.append(
                    find_codes(body, env, element_facts, state.tensor_types, True)
                )
                merged.update(element_facts)
        if any(w.words for w in plan_windows(codes, merged, lambda: "_probe")):
            return True
    return False


def emit_fragment_run(
    stmt: ast.For,
    parts: list[str],
    indent: int,
    state: EmitState,
    emit_body: Callable[
        [list[ast.stmt], list[str], int, EmitState, dict[str, str]], None
    ],
    expr: Callable[[ast.expr], str],
) -> None:
    """A fragment run's loop (:func:`fragment_run`): per MMA step, the A and
    B fragments of every lane's operand elements, or of a tile side's tile
    (:func:`tile_side`, copied first unless its statement list's copies
    were, :func:`tile_copy_groups`), then each accumulator fragment's
    ``simdgroup_multiply_accumulate``.  Lane ``l``'s elements of
    an A fragment are row ``fm``, columns ``j = fn`` and ``fn + 1``; of a B
    fragment, row ``j = fm`` and columns ``fn`` and ``fn + 1``.  Column (row)
    ``j`` of step ``s`` is K position ``steps * j + s`` of the tile: any
    bijection works, because the A and B fragments use the same one, and this
    one gives each lane one run of K positions over the steps (``2 * steps``
    adjacent ones on the A side, ``steps`` on the B side), so a lane reads a
    few words of packed codes and their scales per tile, and adjacent
    elements of an operand row over its steps.

    The steps and the operand loops are unrolled, each in a block of its own
    with its step ``_fs`` and element ``_fi`` constants, and each element's
    index arithmetic is folded (``affine_fold``) over its position, the
    lane's facts, the tile offsets' (codegen's ``facts``) and the kernel's
    integer constants: elements that read one word of packed codes, or one
    scale, then read it through one expression, whose loads the compiler
    shares.  Under a table cap (``metal_tabulate_max_entries``) each folded
    element's chains from a low-bit field read their tables
    (``tabulate``).  In a K loop that loads a tile ahead
    (``range_num_stages=2``), the run reuses the elements the prefetch
    planner built (:func:`prefetch_loads`, through ``state.prefetch``), and
    their early loads read the registers loaded the iteration before.  A
    few-row group's runs (``_Operand.few_rows``, the accumulator's
    ``by_fragment``) order their MMAs fragment by fragment
    (:func:`_emit_by_fragment`) instead of step by step
    (:func:`_emit_steps`)."""
    assert isinstance(stmt.iter, ast.Call)
    acc = stmt.iter.args[0]
    assert isinstance(acc, ast.Name)
    split = _run_split(stmt)
    # Its K loop, which it lies in, splits it (``split_range``).
    assert split is None or split[0] in state.split_loops, split
    rows, cols, flipped = _grid(state, state.coop[acc.id])
    n_steps, sides, facts, tables, lanes = _run_setup(stmt, state, state.coop[acc.id])
    copies = [_side_tile(loop) for loop, _, _, _ in sides]
    pending = [
        c
        for c in copies
        if c is not None and cast("ast.Name", c.args[0]).id not in state.tiles_copied
    ]
    if pending:
        parts += emit_tile_copies(pending, " " * indent, state, expr)
    elem_type = ast.literal_eval(stmt.iter.args[7])
    atom = state_atom(state)
    if atom.nax:
        # A lane's elements, which the MMAs copy into cooperative tensors.
        frag_type = elem_type
    elif elem_type == "float":
        frag_type = "simdgroup_float8x8"
    else:
        frag_type = f"simdgroup_matrix<{elem_type}, 8, 8>"
    k, early, elements, early_sides = state.prefetch.get(
        stmt, ("", {}, {}, frozenset())
    )
    elements = dict(elements)
    for step in range(n_steps):
        for side, (loop, _, count, decls) in enumerate(sides):
            if not loop.body:
                # Hoisted, or loaded from its tile.
                continue
            for i in range(atom.side_elements(count)):
                if (side, step, i) not in elements:
                    elements[side, step, i] = element_body(
                        loop, decls, step, i, facts, tables, state
                    )
    subs = [_chain_subs(loop, side, state) for side, (loop, *_) in enumerate(sides)]
    by_fragment = state.coop[acc.id] in state.by_fragment and not any(
        c is not None or _hoisted(loop) is not None
        for c, (loop, *_) in zip(copies, sides, strict=True)
    )
    # Each computed side's packed codes of a step, read from windows of
    # words loaded once at the step (``bit_windows``): the 16x16 atom gives
    # a lane four adjacent K positions of each fragment row.  Not on a side
    # whose elements read registers a prefetch loaded (``prefetch_loads``
    # loads none of a side whose codes take windows), nor where the
    # elements go fragment by fragment, nor on the 8x8 atom, whose K order
    # puts a lane's codes of a row ``n_steps`` positions apart.
    # In lane order (``_lane_order``) a lane's codes of a row over the
    # steps are one run, whose window loads before the first step (step
    # key -1).
    windows: dict[tuple[int, int], list[str]] = {}
    share = _side_share(sides[1][0])
    share_windows: dict[tuple[int, int], list[str]] = {}
    # Sides a K loop loads a tile ahead four elements at a time, and a
    # shared side it builds a tile ahead (``prefetch_loads``).
    vector_early = state.vector_early.get(stmt, {})
    pipe = state.share_pipes.get(stmt)
    row_runs = None if share is None else _row_runs(share, sides[1][2], n_steps)
    if pipe is not None:
        row_runs = None
    # A shared side built in row runs at its own K tile: its words, scale and
    # bias loads, then its build (:func:`_share_row_writes`).
    row_build: tuple[list[str], list[str]] | None = None
    if row_runs is not None:
        assert share is not None
        row_build = _pipe_row_build(
            sides[1][0],
            None,
            None,
            sides[1][2],
            n_steps,
            row_runs,
            facts,
            tables,
            frag_type,
            share,
            SHARE_PHASE,
            "",
            state,
            emit_body,
            expr,
            subs=subs[1],
        )
    if atom.nax and not by_fragment:
        for side, (loop, _, count, _) in enumerate(sides):
            if not loop.body or side in early_sides:
                continue
            per_step = range(atom.side_elements(count))
            if side == 1 and (row_runs is not None or pipe is not None):
                # The tile is built in row runs (:func:`_share_row_writes`).
                continue
            if any(key[0] == side for key in vector_early):
                continue
            if side == 1 and share is not None:
                # A window per B fragment, which its builder loads alone.
                for s in range(n_steps):
                    for b in range(count // 2):
                        keys = [(side, s, i) for i in range(16 * b, 16 * (b + 1))]
                        bodies, lines = code_windows(
                            [elements[key] for key in keys], state, expr, False
                        )
                        if lines:
                            share_windows[s, b] = lines
                            for key, body in zip(keys, bodies, strict=True):
                                elements[key] = (body, *elements[key][1:])
                continue
            groups = (
                [(-1, [(side, s, i) for s in range(n_steps) for i in per_step])]
                if lanes
                else [(s, [(side, s, i) for i in per_step]) for s in range(n_steps)]
            )
            for step, keys in groups:
                bodies, lines = code_windows(
                    [elements[key] for key in keys], state, expr, lanes
                )
                if lines:
                    windows[side, step] = lines
                    for key, body in zip(keys, bodies, strict=True):
                        elements[key] = (body, *elements[key][1:])

    def element_lines(side: int, step: int, i: int, at: str) -> list[str]:
        """The block, at indent ``at``, that writes lane element ``i`` of a
        ``side`` fragment at ``step``: its constant and declarations, then
        its statements, which in a K loop that loads a tile ahead read the
        registers loaded the iteration before."""
        decls = sides[side][3]
        body, env, element_facts = elements[side, step, i]
        view = _side_view(sides[side][0])
        if early:
            body = _read_early(body, env, element_facts, k, early)
        elif view is not None:
            # A view's loads at a lane base plus the element's constant,
            # over its dims other than one adding a base from data; 0 past a
            # clamped dim's constant extent.
            _, masks, _, index, _, _ = view
            body = split_element_offsets(
                body,
                decls,
                step,
                i,
                {n for n, mode in zip(index, masks, strict=True) if mode != _SIGNED},
                {n for n, mode in zip(index, masks, strict=True) if mode == _CLAMPED},
            )
        lines = [
            f"{at}{{",
            f"{at}    constexpr short _fi = {i};",
            *(f"{at}    int {decl};" for decl in decls),
        ]
        with state.isolated_scope():
            emit_body(body, lines, len(at) + 4, state, subs[side])
        return [*lines, f"{at}}}"]

    # Each side's fragment ``i`` of step ``s``: built at the step, or
    # hoisted, built before the loop (``codegen_fragment_hoist``), as its
    # array and its index there.  On the 16x16 atom, the index of its first
    # element: a lane holds 16 elements of each 16-row A or 16-column B
    # fragment, in turn.
    names: list[Callable[[int, int], tuple[str, int]]] = []
    for loop, array, count, _ in sides:
        hoisted = _hoisted(loop)
        if atom.nax:
            per_step = atom.side_elements(count)
            if hoisted is None:
                names.append(lambda s, i, a=array: (a, 16 * i))
            else:
                names.append(lambda s, i, h=hoisted, e=per_step: (h, s * e + 16 * i))
        elif hoisted is None:
            names.append(lambda s, i, a=array: (a, i))
        else:
            names.append(lambda s, i, h=hoisted, c=count: (h, s * c + i))
    # A view side read four elements at a time (:func:`vector_view`): not
    # one whose loads issue a tile early (``prefetch_loads``).
    vectors = [
        vector_view(loop, elem_type, state, expr)
        if atom.nax
        and not by_fragment
        and side not in early_sides
        and not any(key[0] == side for key in vector_early)
        else None
        for side, (loop, *_) in enumerate(sides)
    ]
    run = _Run(
        acc.id,
        frag_type,
        rows,
        cols,
        n_steps,
        sides,
        copies,
        names,
        int(flipped),
        element_lines,
        atom,
        bool(ast.literal_eval(stmt.iter.args[9])),
        windows,
        share,
        share_windows,
        bool(ast.literal_eval(stmt.iter.args[10])),
        vectors,
        facts,
        row_runs,
        row_build,
        vector_early,
        pipe,
        _share_base(share, sides, n_steps, atom, facts),
    )
    saved = state.put, state.put_type
    if by_fragment:
        assert not early, "the planner keeps a prefetching K loop's x computed"
        # A few-row group takes the 8x8 atom (``nax_refusal``).
        assert not atom.nax
        _emit_by_fragment(run, parts, indent, state)
    else:
        _emit_steps(run, parts, indent, state)
    state.put, state.put_type = saved


def _share_base(
    share: _Share | None,
    sides: list[tuple[ast.For, str, int, tuple[str, str]]],
    n_steps: int,
    atom: FragmentAtom,
    facts: dict[str, Fact],
) -> tuple[str, dict[tuple[int, int], int]] | None:
    """A shared B side's reads (:func:`_share_reads`) off one pointer into
    its tile: each four elements' offset (``_e_n * pitch + _e_k``) as the
    lane's part, the same for every four, plus a constant per step and
    four, which the loads take as an immediate.  Each load's own index
    expression instead cost the 6-bit [64, 64, 64] share kernel 1-2% on an
    M5 Max.  None where some four's lane part differs."""
    if share is None or not atom.nax:
        return None
    _, pitch, _, _ = share
    _, _, count, decls = sides[1]
    lane: Affine | None = None
    consts: dict[tuple[int, int], int] = {}
    for step in range(n_steps):
        for i in range(0, atom.side_elements(count), 4):
            at = _positions(decls, step, i, facts)
            n, k = at.get("_e_n"), at.get("_e_k")
            if n is None or k is None:
                return None
            offset = n.scale(Fraction(pitch)) + k
            part = Affine(Fraction(0), offset.terms)
            if (lane is not None and part != lane) or offset.const.denominator != 1:
                return None
            lane = part
            consts[step, i] = int(offset.const)
    assert lane is not None
    if any(c.denominator != 1 for _, c in lane.terms):
        return None
    terms = [name if c == 1 else f"{int(c)} * {name}" for name, c in lane.terms]
    return " + ".join(terms) or "0", consts


def _hoisted(loop: ast.For) -> str | None:
    """The array a hoisted run side's fragments were built in before the
    loop (``codegen_fragment_hoist``), None for a side built at its steps."""
    assert isinstance(loop.iter, ast.Call)
    return ast.literal_eval(loop.iter.args[1])


@dataclasses.dataclass
class _Run:
    """A fragment run as :func:`emit_fragment_run` emits it: its
    accumulator, the fragments' ``simdgroup_matrix`` type (the 16x16
    atom's element type), the grid's rows and columns (8x8 units), its MMA
    steps, its sides (:func:`_run_setup`), each side's tile copy or None
    (:func:`_side_tile`), where each side's fragment ``i`` of step ``s``
    is (``names``: its array and index, :meth:`fragment` and
    :meth:`element`), the side the A fragments come from (``flipped``), the
    block that writes a lane's element of a fragment at a side, step,
    element and indent (``element_lines``), the atom, whether B is held
    transposed, and the windows of packed codes its steps load."""

    acc: str
    frag_type: str
    rows: int
    cols: int
    n_steps: int
    sides: list[tuple[ast.For, str, int, tuple[str, str]]]
    copies: list[ast.Call | None]
    names: list[Callable[[int, int], tuple[str, int]]]
    flipped: int
    element_lines: Callable[[int, int, int, str], list[str]]
    atom: FragmentAtom
    b_trans: bool
    #: Each side's and step's windows of packed codes (``bit_windows``),
    #: loaded at the step before its elements (the 16x16 atom's runs), or
    #: before the first step (step -1, a run in lane order).
    windows: dict[tuple[int, int], list[str]]
    #: The B side's shared tiles (:func:`_side_share`), or None.
    share: _Share | None = None
    #: A shared B side's windows of each step and B fragment, loaded by the
    #: SIMD group that builds the fragment.
    share_windows: dict[tuple[int, int], list[str]] = dataclasses.field(
        default_factory=dict
    )
    #: Whether the run works around Metal's compiler (``MMA_FENCE``), as a
    #: run of bfloat fragments over a computed operand does: an MMA fence
    #: before each group of its MMAs, and each copy into the 16x16 atom's
    #: cooperative tensors at a constant index (:func:`_nax_mmas`).
    guarded: bool = False

    #: Each side's view read four elements at a time (:func:`vector_view`),
    #: or None, and the facts its positions fold over.
    vectors: list[_VectorView | None] = dataclasses.field(default_factory=list)
    facts: dict[str, Fact] = dataclasses.field(default_factory=dict)
    #: A shared B side built in row runs (:func:`_row_runs`): a thread's run
    #: length and the threads per tile row, or None; and the lines that load
    #: and build its K tile (:func:`_pipe_row_build`).
    row_runs: tuple[int, int] | None = None
    row_build: tuple[list[str], list[str]] | None = None
    #: The registers a K loop loaded a side's fours into a tile early, by
    #: ``(side, step, first element)``, and its shared side's build a tile
    #: ahead (``prefetch_loads``).
    vector_early: dict[tuple[int, int, int], str] = dataclasses.field(
        default_factory=dict
    )
    pipe: SharePipe | None = None
    #: A shared B side's reads off one pointer (:func:`_share_base`): the
    #: lane's offset into the tile and each step's four elements' offsets
    #: past it.
    share_base: tuple[str, dict[tuple[int, int], int]] | None = None

    @property
    def share_pointer(self) -> str:
        """The pointer a shared B side's reads go through
        (:func:`_share_base`), named for the run's accumulator: another
        shared run of the same loop body declares its own."""
        return f"_frag_sb_{self.acc}"

    def fence(self, pad: str) -> list[str]:
        """The fence before a group of the run's MMAs, if it takes one."""
        return [f"{pad}{MMA_FENCE}"] if self.guarded else []

    def fragment(self, side: int, step: int, i: int) -> str:
        """The 8x8 atom's ``simdgroup_matrix`` of a side's fragment ``i``
        at ``step``."""
        array, at = self.names[side](step, i)
        return f"{array}[{at}]"

    def element(self, side: int, step: int, i: int, e: int | str) -> str:
        """Element ``e`` (a constant, or a loop's index) of a lane's 16 of a
        side's 16x16-atom fragment ``i`` at ``step``."""
        array, at = self.names[side](step, i)
        return f"{array}[{_plus(at, e)}]"


def _emit_steps(run: _Run, parts: list[str], indent: int, state: EmitState) -> None:
    """A run's steps in turn: each declares the fragments its sides build at
    the step, loads a tile side's from its tile (:func:`_tile_loads`) and
    computes the others', then runs its MMAs (:func:`emit_fragment_run`)."""
    pad = " " * indent
    inner = pad + "    "
    atom = run.atom
    if atom.nax:
        _emit_nax_steps(run, parts, indent, state)
        return
    for step in range(run.n_steps):
        parts += [f"{pad}{{", f"{inner}constexpr short _fs = {step};"]
        for loop, array, count, _ in run.sides:
            if _hoisted(loop) is None:
                parts.append(f"{inner}{run.frag_type} {array}[{count}];")
        # ``run.sides`` hold the A fragments, then the B fragments; the A
        # fragments come from the rhs in a transposed run (``flipped``).
        for slot, (copy_call, (_, array, count, _)) in enumerate(
            zip(run.copies, run.sides, strict=True)
        ):
            if copy_call is not None:
                side = slot ^ run.flipped
                parts += [
                    f"{inner}{line}"
                    for line in _tile_loads(
                        copy_call,
                        side,
                        run.flipped,
                        step,
                        array,
                        count,
                        state,
                        run.b_trans,
                    )
                ]
        for side, (loop, array, count, _) in enumerate(run.sides):
            if not loop.body:
                # Hoisted, or loaded from its tile.
                continue
            state.put = atom.element(array)
            for i in range(atom.side_elements(count)):
                parts += run.element_lines(side, step, i, inner)
        parts += run.fence(inner)
        parts += [
            f"{inner}simdgroup_multiply_accumulate({run.acc}[{a * run.cols + b}], "
            f"{run.fragment(0, step, a)}, {run.fragment(1, step, b)}, "
            f"{run.acc}[{a * run.cols + b}]);"
            for a in range(run.rows)
            for b in range(run.cols)
        ]
        parts.append(f"{pad}}}")


def _emit_nax_steps(run: _Run, parts: list[str], indent: int, state: EmitState) -> None:
    """A 16x16 atom's run steps in turn (:func:`_emit_steps`): each builds
    its A fragments, then per B fragment that fragment's 16 elements and
    the MMAs that read it (:func:`_nax_mmas`), so a lane holds one B
    fragment at a time rather than the step's whole B side (attention's
    ``v`` tile is 128 elements a lane)."""
    pad = " " * indent
    inner = pad + "    "
    atom = run.atom
    for side in range(len(run.sides)):
        parts += [f"{pad}{line}" for line in run.windows.get((side, -1), [])]
    if run.pipe is not None:
        # The next tile's words, scales and biases, loading while this
        # tile multiplies, and the steps under the rows' test
        # (:func:`_live_rows`).
        parts += [f"{pad}{line}" for line in run.pipe.fetch]
        parts.append(f"{pad}if ({run.pipe.live}) {{")
        parts += [f"{pad}{line}" for line in run.pipe.ahead]
    if run.share is not None and run.share_base is not None:
        buf, _, _, size = run.share
        # A bfloat tile read as its bits (``nax_storage``).
        storage = f"threadgroup const {nax_storage(run.frag_type)}*"
        parts.append(
            f"{pad}{storage} {run.share_pointer} = reinterpret_cast<{storage}>("
            f"&{buf}[{SHARE_PHASE} * {size} + {run.share_base[0]}]);"
        )
    for step in range(run.n_steps):
        parts += [f"{pad}{{", f"{inner}constexpr short _fs = {step};"]
        for loop, array, count, _ in run.sides:
            if _hoisted(loop) is None:
                parts.append(
                    f"{inner}{nax_storage(run.frag_type)} {array}"
                    f"[{atom.side_elements(count)}];"
                )
        # Both sides' windows load at the step's start: a computed B side's
        # stay live while the A side is built (the tested layouts compute A).
        for side in range(len(run.sides)):
            parts += [f"{inner}{line}" for line in run.windows.get((side, step), [])]

        def build(side: int, first: int, end: int, step: int = step) -> list[str]:
            """Elements ``first`` to ``end - 1`` of the side's fragments at
            ``step``: loaded from its tile or its shared tile, or computed,
            or built before the loop."""
            loop, array, count, decls = run.sides[side]
            if side == 1 and run.share is not None:
                return _share_reads(run, array, decls, first, end, inner, step)
            if (side, step, first) in run.vector_early:
                return [
                    f"{inner}{atom.element(array, str(g + c))} = "
                    f"{run.vector_early[side, step, g]}[{c}];"
                    for g in range(first, end, VECTOR)
                    for c in range(VECTOR)
                ]
            copy_call = run.copies[side]
            if copy_call is not None:
                return [
                    f"{inner}{line}"
                    for line in _tile_loads(
                        copy_call,
                        side ^ run.flipped,
                        run.flipped,
                        step,
                        array,
                        count,
                        state,
                        run.b_trans,
                        range(first, end),
                        run.frag_type,
                    )
                ]
            if not loop.body:
                return []

            def element(i: int, at: str) -> list[str]:
                """Element ``i`` loaded on its own, at indent ``at``."""
                state.put = atom.element(array)
                if run.frag_type == "bfloat":
                    state.put_type = BF16_BITS
                return run.element_lines(side, step, i, at)

            vector = run.vectors[side] if run.vectors else None
            if vector is not None:
                reads = _vector_reads(
                    vector,
                    array,
                    decls,
                    step,
                    first,
                    end,
                    inner,
                    run.facts,
                    atom,
                    state,
                    element,
                )
                if reads is not None:
                    return reads
            return [line for i in range(first, end) for line in element(i, inner)]

        parts += build(0, 0, atom.side_elements(run.sides[0][2]))
        if run.share is not None and step == 0 and run.pipe is None:
            parts += _share_writes(run, inner, state)
        for b in range(run.cols // 2):
            parts += build(1, 16 * b, 16 * (b + 1))
            parts += run.fence(inner)
            parts += _nax_mmas(run, step, b, inner)
        parts.append(f"{pad}}}")
    if run.pipe is not None:
        parts.append(f"{pad}}}")
        # The next tile, built into the other tile from the loaded words.
        parts += [
            f"{pad}if ({run.pipe.next_tile}) {{",
            *(f"{pad}    {line}" for line in run.pipe.build),
            f"{pad}}}",
        ]
        state.barrier(parts, pad)
    if run.share is not None:
        # The next run builds the other tile (``_share_writes``).
        parts.append(f"{pad}{SHARE_PHASE} ^= 1;")


def _share_writes(run: _Run, pad: str, state: EmitState) -> list[str]:
    """A shared B side's builds of the K tile (``MppGroup.share``), at the
    first step: SIMD group ``b % split`` builds B fragment ``b`` of every
    step with its lanes, as each SIMD group would build it for itself, its
    windows included, and writes its elements into the K tile's tile
    (:func:`_share_at`) at their K and column (``_e_k`` and ``_e_n``, held N
    x K), four at a time: a shared run's B side (the 16x16 atom's, held
    transposed, in natural K order: :func:`_share_layout`) gives a lane four
    adjacent K positions of one column at each four elements ``4 q`` to
    ``4 q + 3``, the first a multiple of 4, so each four are built into a
    vector (of a bfloat's bits, :func:`nax_storage`), which one store
    writes.  The barrier after orders the reads
    (:func:`_share_reads`) after the writes.  The runs alternate between
    the two tiles (:data:`SHARE_PHASE`, flipped after each run's reads), so
    a run's writes reach a tile whose reads, two runs before, every SIMD
    group finished before the barrier of the run between: one barrier a
    run, in any loop nest the runs lie in (a persistent launch's tiles, a
    run over a ``:`` K)."""
    assert run.share is not None
    _share_layout(run)
    if run.row_runs is not None:
        return _share_row_writes(run, pad, state)
    _, _, split, *_ = run.share
    _, _, count, decls = run.sides[1]
    lines: list[str] = []
    saved = state.put, state.put_type
    # Each element writes its slot of the vector, a bfloat as its bits: a
    # thread array of bfloat is miscompiled (``nax_storage``).
    bits = run.frag_type == "bfloat"
    vector = f"{nax_storage(run.frag_type)}4"
    state.put, state.put_type = "_sv[_fi & 3]", BF16_BITS if bits else None
    inner = pad + "    "
    for step in range(run.n_steps):
        lines += [f"{pad}{{", f"{inner}constexpr short _fs = {step};"]
        for b in range(count // 2):
            at = inner + "    "
            lines.append(f"{inner}if ({SIMDGROUP} == {b % split}) {{")
            lines += [f"{at}{line}" for line in run.share_windows.get((step, b), [])]
            for first in range(16 * b, 16 * (b + 1), 4):
                lines += [f"{at}{{", f"{at}    {vector} _sv;"]
                for i in range(first, first + 4):
                    lines += run.element_lines(1, step, i, at + "    ")
                lines += [
                    f"{at}    {{",
                    f"{at}        constexpr short _fi = {first};",
                    *(f"{at}        int {decl};" for decl in decls),
                    (
                        f"{at}        *reinterpret_cast<threadgroup "
                        f"{vector}*>(&{_share_at(run.share)}) = _sv;"
                    ),
                    f"{at}    }}",
                    f"{at}}}",
                ]
            lines.append(f"{inner}}}")
        lines.append(f"{pad}}}")
    state.put, state.put_type = saved
    state.barrier(lines, pad)
    return lines


#: A row-run build's thread names (:func:`_share_row_writes`): its tile row
#: and the first K position of its run, and an element's positions.
_BUILD_ROW = "_frag_br"
_BUILD_K = "_frag_bk"
_ROW_DECLS = (f"_e_k = {_BUILD_K} + _fi", f"_e_n = {_BUILD_ROW}")
#: Elements a row-run build writes at a time, the widest that divides its
#: run.
_ROW_VECTORS = (8, 4)


def _row_runs(share: _Share, count: int, n_steps: int) -> tuple[int, int] | None:
    """A shared B side's row runs (:func:`_share_row_writes`): each of the
    building SIMD groups' threads builds ``length`` adjacent K positions of
    one tile row, ``threads_per_row`` threads to a row, where the tile's
    elements split so (into whole runs of a multiple of 4 that tile its
    rows); None otherwise.  ``count`` is the side's 8-column units (the
    tile's rows, N), ``n_steps`` its 32-deep K steps."""
    _, _, split, _ = share
    threads = SIMD_WIDTH * split
    n, k = 8 * count, ATOM_NAX.depth * n_steps
    if (n * k) % threads:
        return None
    length = n * k // threads
    if length % _ROW_VECTORS[-1] or k % length:
        return None
    return length, k // length


def _share_row_writes(run: _Run, pad: str, state: EmitState) -> list[str]:
    """A shared B side's K tile built in row runs (:func:`_row_runs`): each
    thread of the building SIMD groups loads its run's packed codes' words,
    scale and bias once, computes its run of adjacent K positions of one tile
    row (``_e_n``), the elements as each SIMD group would compute them for
    itself, and writes them into the tile eight (or four) at a time, a
    vector store each (:func:`_pipe_row_build`).  MLX's
    ``QuantizedBlockLoader`` gives a thread its run of a row the same way.
    The barrier after orders the reads (:func:`_share_reads`) after the
    writes."""
    assert run.share is not None and run.row_runs is not None
    assert run.row_build is not None
    inner = pad + "    "
    fetch, build = run.row_build
    lines = [
        f"{pad}{{",
        *_row_thread(run.share[2], run.row_runs, inner),
        *(f"{inner}{line}" for line in fetch),
        *(f"{inner}{line}" for line in build),
        f"{pad}}}",
    ]
    state.barrier(lines, pad)
    return lines


def _share_layout(run: _Run) -> None:
    """Check the layout a shared B side has by construction, which its
    vector stores and loads rely on (:func:`_share_writes`): the 16x16 atom,
    B held transposed (``b_transposed``), in natural K order (``run_form``)
    and not lane order (``_run_setup``), whose position declarations
    (``FragmentAtom.side_decls``) give element ``_fi`` K position ``32 _fs +
    16 ((_fi >> 3) & 1) + 2 _fn + (_fi & 3)`` with ``_fn`` even; and tiles
    whose pitch and size are multiples of 4."""
    assert run.share is not None
    _, pitch, _, size = run.share
    k_decl = run.sides[1][3][0]
    assert run.atom.nax and run.b_trans, (run.atom, run.b_trans)
    assert k_decl == "_e_k = 32 * _fs + 16 * ((_fi >> 3) & 1) + 2 * _fn + (_fi & 3)", (
        k_decl
    )
    assert pitch % 4 == 0 and size % 4 == 0, (pitch, size)


def _share_at(share: _Share) -> str:
    """The element of a shared tile at a lane element's K and column: in the
    tile :data:`SHARE_PHASE` picks."""
    buf, pitch, _, size = share
    return f"{buf}[{SHARE_PHASE} * {size} + _e_n * {pitch} + _e_k]"


def _share_reads(
    run: _Run,
    array: str,
    decls: tuple[str, str],
    first: int,
    end: int,
    pad: str,
    step: int | None = None,
) -> list[str]:
    """A lane's elements ``first`` to ``end - 1`` of a shared B side's
    fragments, read from the tile its SIMD groups built
    (:func:`_share_writes`) at the same K and column, four at a time, one
    vector load each."""
    assert run.share is not None
    # A bfloat as its bits, as the fragment holds it (``nax_storage``).
    vector = f"{nax_storage(run.frag_type)}4"
    load = f"*reinterpret_cast<threadgroup const {vector}*>(&{_share_at(run.share)})"
    lines: list[str] = []
    if step is not None and run.share_base is not None:
        _, consts = run.share_base
        for i in range(first, end, 4):
            lines += [
                f"{pad}{{",
                (
                    f"{pad}    const auto _sv = *reinterpret_cast<threadgroup const "
                    f"{vector}*>({run.share_pointer} + {consts[step, i]});"
                ),
                *(
                    f"{pad}    {run.atom.element(array, str(i + t))} = _sv[{t}];"
                    for t in range(4)
                ),
                f"{pad}}}",
            ]
        return lines
    for i in range(first, end, 4):
        lines += [
            f"{pad}{{",
            f"{pad}    constexpr short _fi = {i};",
            *(f"{pad}    int {decl};" for decl in decls),
            f"{pad}    const auto _sv = {load};",
            *(
                f"{pad}    {run.atom.element(array, str(i + t))} = _sv[{t}];"
                for t in range(4)
            ),
            f"{pad}}}",
        ]
    return lines


def _nax_mmas(run: _Run, step: int, b: int, pad: str) -> list[str]:
    """Step ``step``'s MMAs on the 16x16 atom that read B fragment ``b``:
    per accumulator block of its column, its A fragment's 16 elements, the
    B fragment's 16 and its own 8 copied into the op's cooperative
    tensors, whose layout is the lane's (:class:`FragmentAtom`), the op
    run, and the block copied back.  The copies are register moves, which
    MLX's M5 kernels make the same way.

    A guarded run (``_Run.guarded``) names each copy's element by a
    constant, one statement per element, as MLX's loops unrolled at the
    source do; any other copies in loops.  Metal's compiler gets some loops'
    copies wrong: an op whose input tensors a loop fills at its run-time
    index multiplied wrong values on an M5 Max (macOS 27.2.1), from right
    MSL that is right with the same copies unrolled (an attention over K
    and V it dequantizes per head-dim element, ``test_grouped_scales``;
    ``matmul2d_copy_repro`` in ``helion/_testing/metal_fragment.py``)."""
    t = run.frag_type
    op_t = "int8_t" if t == "char" else t
    dst_t = "int" if t == "char" else "float"
    blocks = run.cols // 2
    op = f"matmul2d<{nax_descriptor(run.b_trans)}, execution_simdgroup> _nax_op;"
    tensors = [
        f"auto _nax_a = _nax_op.get_left_input_cooperative_tensor<{op_t}, {op_t}, {dst_t}>();",
        f"auto _nax_b = _nax_op.get_right_input_cooperative_tensor<{op_t}, {op_t}, {dst_t}>();",
        # The operands' types without their address space: in a template
        # function, as MLX's export wraps the body (``MetalLaunch.to_mlx``),
        # decltype keeps ``thread`` and no destination overload matches.
        (
            "auto _nax_c = _nax_op.get_destination_cooperative_tensor"
            "<metal::remove_addrspace_t<decltype(_nax_a)>, "
            f"metal::remove_addrspace_t<decltype(_nax_b)>, {dst_t}>();"
        ),
    ]

    def each(count: int, copy: Callable[[int | str], str]) -> str:
        """``copy`` of each of ``count`` elements: at constant indices in a
        guarded run, else in a loop over ``_e``."""
        if run.guarded:
            return " ".join(copy(e) for e in range(count))
        return f"for (short _e = 0; _e < {count}; _e++) {copy('_e')}"

    def block(a: int, c: int) -> list[str]:
        """The op of A fragment ``a`` whose accumulator block starts at
        element ``c``."""
        return [
            op,
            *tensors,
            each(
                16,
                lambda e: f"_nax_a[{e}] = {nax_read(t, run.element(0, step, a, e))};",
            ),
            each(
                16,
                lambda e: f"_nax_b[{e}] = {nax_read(t, run.element(1, step, b, e))};",
            ),
            each(8, lambda e: f"_nax_c[{e}] = {run.acc}[{_plus(c, e)}];"),
            "_nax_op.run(_nax_a, _nax_b, _nax_c);",
            each(8, lambda e: f"{run.acc}[{_plus(c, e)}] = _nax_c[{e}];"),
        ]

    lines: list[str] = []
    for a in range(run.rows // 2):
        body = block(a, 8 * (a * blocks + b))
        lines += [f"{pad}{{", *(f"{pad}    {line}" for line in body), f"{pad}}}"]
    return lines


def _plus(base: int, e: int | str) -> str:
    """Index ``base + e``: folded for a constant ``e``, else ``e`` added."""
    return str(base + e) if isinstance(e, int) else f"{base} + {e}"


def _emit_by_fragment(
    run: _Run, parts: list[str], indent: int, state: EmitState
) -> None:
    """A few-row run's MMAs fragment by fragment, as MLX's few-row kernel
    orders them: first the B fragments (the activation's) of every step,
    then per A fragment (a weight row's) that fragment at each step,
    computed and followed by its MMAs, so the compiler overlaps one
    fragment's decode with the MMAs before it.  Each accumulator adds its
    steps in the order :func:`_emit_steps` does.  A run with a hoisted or
    tile side takes the step order."""
    acc, frag_type, rows, cols = run.acc, run.frag_type, run.rows, run.cols
    element_lines = run.element_lines
    pad = " " * indent
    inner = pad + "    "
    parts.append(f"{pad}{{")
    for step in range(run.n_steps):
        parts += [
            f"{inner}{frag_type} _frag_b{step}[{cols}];",
            f"{inner}{{",
            f"{inner}    constexpr short _fs = {step};",
        ]
        state.put = ATOM_8X8.element(f"_frag_b{step}")
        for i in range(2 * cols):
            parts += element_lines(1, step, i, inner + "    ")
        parts.append(f"{inner}}}")
    for a in range(rows):
        for step in range(run.n_steps):
            parts += [
                f"{inner}{{",
                f"{inner}    constexpr short _fs = {step};",
                f"{inner}    {frag_type} _frag_a[{rows}];",
            ]
            state.put = ATOM_8X8.element("_frag_a")
            for i in (2 * a, 2 * a + 1):
                parts += element_lines(0, step, i, inner + "    ")
            parts += run.fence(inner + "    ")
            parts += [
                f"{inner}    simdgroup_multiply_accumulate({acc}[{a * cols + b}], "
                f"_frag_a[{a}], _frag_b{step}[{b}], {acc}[{a * cols + b}]);"
                for b in range(cols)
            ]
            parts.append(f"{inner}}}")
    parts.append(f"{pad}}}")


def _share_arg(share: _Share | None) -> ast.expr:
    """A run side marker's shared tiles (:func:`_side_share`), the tiles as a
    name, so the kernel's threadgroup declarations, which hold the buffers
    its body references (``metal_jit._threadgroup_buffers``), hold them."""
    if share is None:
        return ast.Constant(None)
    buf, *rest = share
    return ast.Tuple(
        [ast.Name(buf, ast.Load()), *(ast.Constant(v) for v in rest)], ast.Load()
    )


def _side_share(loop: ast.For) -> _Share | None:
    """A run side's shared tiles (``MppGroup.share``, :func:`_share_tile`);
    None for a side each lane builds for itself."""
    assert isinstance(loop.iter, ast.Call)
    arg = loop.iter.args[3]
    if isinstance(arg, ast.Constant):
        assert arg.value is None
        return None
    assert isinstance(arg, ast.Tuple)
    buf, *rest = arg.elts
    assert isinstance(buf, ast.Name)
    pitch, split, size = (ast.literal_eval(v) for v in rest)
    return buf.id, pitch, split, size


def _side_view(
    loop: ast.For,
) -> (
    tuple[
        list[ast.expr],
        list[int],
        list[list[ast.expr]],
        tuple[str, str],
        int,
        str | None,
    ]
    | None
):
    """A view side's view (:func:`_literal_view`): its nine run arguments,
    masks, outer indices, element positions, whether it is wide and the
    type a narrowed view's elements are rounded to; None for a side that
    computes, copies or hoists its fragments."""
    assert isinstance(loop.iter, ast.Call)
    arg = loop.iter.args[4]
    if isinstance(arg, ast.Constant):
        assert arg.value is None
        return None
    assert isinstance(arg, ast.Tuple)
    args, masks, outer, index, wide, narrow = arg.elts
    assert isinstance(args, ast.Tuple) and isinstance(outer, ast.List)
    return (
        list(args.elts),
        list(ast.literal_eval(masks)),
        [list(cast("ast.Tuple", o).elts) for o in outer.elts],
        ast.literal_eval(index),
        ast.literal_eval(wide),
        ast.literal_eval(narrow),
    )


#: Elements a vector read takes (:func:`_vector_reads`): the 16x16 atom
#: gives a lane runs of four adjacent positions along one of an operand's
#: dims.
VECTOR = 4


@dataclasses.dataclass
class _VectorDim:
    """A unit-stride dim of a :class:`_VectorView` that a lane's four
    adjacent elements may run along (:func:`_runs_along`): the position
    names of it and of the other dim, the elements' offset over the
    positions (``_e_m``, ``_e_n``, ``_e_k``) as MSL with this dim's
    position unclamped, and, for a view whose loads are masked, the MSL test
    that the four are all live, under which they load as one vector (None:
    every four that run along it do)."""

    along: str
    across: str
    offset: str
    #: The offset as an expression, which a load a tile ahead reads at
    #: another K offset (:func:`prefetch_loads`).
    offset_ast: ast.expr
    guard: str | None = None
    #: Whether a false ``guard`` masks all four elements to zero (``masks[d]``
    #: is ``_UNMASKED``, so every test in ``guard`` is constant across the four
    #: elements along ``d`` and no partial-vector element can be live).
    zero_else: bool = False


@dataclasses.dataclass
class _VectorView:
    """A view side whose lane elements a run reads four at a time
    (:func:`vector_view`): the tensor, the type a lane keeps the elements in
    (:func:`nax_storage`: ``half``, or a bfloat's bits as ``ushort``), the
    dims they may run along, and whether the view holds float32 elements
    that a lane rounds to the fragments' type (a narrowed view,
    ``mpp_matmul._Operand.narrowed``)."""

    tensor: str
    storage: str
    dims: tuple[_VectorDim, ...]
    narrowed: bool = False

    def packed(self) -> str:
        """The packed four-element type a read loads."""
        return "packed_float4" if self.narrowed else f"packed_{self.storage}4"

    def convert(self, read: str) -> str:
        """Four elements ``read`` as :meth:`packed` loads them, as four of
        the storage type: a narrowed view's rounded to the fragments' type
        (to nearest even, as the conversion rounds), a bfloat kept as its
        bits."""
        vec = f"{self.storage}4"
        if not self.narrowed:
            return f"{vec}({read})"
        element = "half" if self.storage == "half" else "bfloat"
        rounded = f"{element}4(float4({read}))"
        return rounded if self.storage == element else f"as_type<{vec}>({rounded})"


def vector_view(
    loop: ast.For, element: str, state: EmitState, expr: Callable[[ast.expr], str]
) -> _VectorView | None:
    """A view side whose elements the run reads with one vector load per
    four (:func:`_vector_reads`): a 16-bit view of the fragments' type (no
    conversion; a bfloat as its bits, :func:`nax_storage`), or a float32
    view a narrowed operand rounds to it, each element a plain load, along
    a unit-stride dim that a lane's four adjacent elements run along.  The
    four then sit at consecutive offsets, which a ``packed`` (element
    aligned) four-element load reads.

    A view whose loads need no mask (the dim the four run along unmasked,
    the other unmasked or clamped, :func:`_dim_mode`, and every outer index
    inside its dim) reads every run so.  A masked one (a dim the four run
    along that its extent masks or clamps, the other or an outer index
    masked: a jagged GEMM's rows bounded by their group's end) reads a run
    as one vector where its four elements are all live (``guard``), the
    four positions taken unclamped; elsewhere, a false guard zeroes all
    four directly when the unit-stride dim is unmasked (``zero_else``),
    and loads each element masked on its own when the unit-stride dim is
    masked, clamped or signed."""
    view = _side_view(loop)
    if view is None or element not in ("half", "bfloat", "char") or len(loop.body) != 1:
        return None
    args, masks, outer, index, wide, narrow = view
    tensor = args[0]
    assert isinstance(tensor, ast.Constant) and isinstance(tensor.value, str)
    # A narrowed view (float32, rounded to the fragments' type) reads four
    # float32 elements and rounds them together.
    held = "float" if narrow == element else element
    if state.tensor_types.get(tensor.value) != held:
        return None
    if tensor.value in state.coherent:
        # The body reads a buffer that phases hand on through its coherent
        # alias, which the view's name (a string, ``_literal_view``) doesn't
        # follow: its elements load one at a time, through the alias.
        return None
    args = [ast.Name(tensor.value, ast.Load()), *args[1:]]
    dims = args[1:]
    found: list[_VectorDim] = []
    for d in range(2):
        o, e, size, stride = dims[4 * d : 4 * d + 4]
        if masks[d] == _BROADCAST or not (
            isinstance(stride, ast.Constant) and stride.value == 1
        ):
            continue
        # The four run along d: its positions unclamped, as a guarded run
        # loads only where all four lie inside it; the other dim's and the
        # outer indices' as each element's load takes them, with their tests.
        rest = [_UNMASKED if i == d else m for i, m in enumerate(masks)]
        offset, _, tests = _view_terms(args, rest, outer, index, wide)
        # d's own bounds, as ``_view_terms`` tests each element: the four
        # positions are consecutive, so its lower bound holds for all four
        # where it holds at the first, and its upper bounds where they hold
        # at the last (the position plus 3).
        pos = index[d]
        at_first = f"({src(o)} + {pos})"
        at_last = f"({src(o)} + ({pos} + {VECTOR - 1}))"
        if masks[d] == _SIGNED:
            tests.append(f"0 <= {at_first}")
        if masks[d] != _UNMASKED:
            tests.append(f"{at_last} < {src(e)}")
        if masks[d] in (_MASKED, _SIGNED) and ast.dump(e) != ast.dump(size):
            tests.append(f"{at_last} < {src(size)}")
        guard = None
        if tests:
            guard = expr(parse_expr(" and ".join(dict.fromkeys(tests))))
        offset_ast = parse_expr(" + ".join(offset) or "0")
        found.append(
            _VectorDim(
                pos,
                index[1 - d],
                expr(offset_ast),
                offset_ast,
                guard,
                zero_else=masks[d] == _UNMASKED,
            )
        )
    if not found:
        return None
    # Both dims may qualify; the positions (:func:`_runs_along`) pick the one
    # a lane's runs lie along.
    return _VectorView(
        tensor.value, nax_storage(element), tuple(found), narrow == element
    )


def _positions(
    decls: tuple[str, ...], step: int, i: int, facts: dict[str, Fact]
) -> dict[str, Affine | None]:
    """A lane element's positions (its declarations' values) at ``step``."""
    env: dict[str, object] = {"_fs": Affine.of(step), "_fi": Affine.of(i)}
    out: dict[str, Affine | None] = {}
    for decl in decls:
        stmt = ast.parse(decl).body[0]
        assert isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
        value = evaluate(stmt.value, env, dict(facts))
        out[stmt.targets[0].id] = value
        if value is not None:
            env[stmt.targets[0].id] = value
    return out


def _runs_along(
    vector: _VectorView,
    decls: tuple[str, ...],
    step: int,
    first: int,
    facts: dict[str, Fact],
) -> _VectorDim | None:
    """The dim of the view along which a lane's elements ``first`` to
    ``first + 3`` at ``step`` lie at consecutive positions (the other dim's
    fixed), so at consecutive offsets; None where they lie along none."""
    at = [_positions(decls, step, first + c, facts) for c in range(VECTOR)]
    for dim in vector.dims:
        first_at, first_other = at[0].get(dim.along), at[0].get(dim.across)
        if first_at is None or first_other is None:
            continue
        if all(
            (p := at[c].get(dim.along)) is not None
            and p + first_at.scale(Fraction(-1)) == Affine.of(c)
            and at[c].get(dim.across) == first_other
            for c in range(1, VECTOR)
        ):
            return dim
    return None


def _vector_load(
    vector: _VectorView,
    decls: tuple[str, ...],
    step: int,
    first: int,
    target: str,
    offset: str,
    pad: str,
) -> list[str]:
    """The block that loads a lane's four elements from ``first`` at
    ``step`` into ``target``, a four-element vector of the view's storage
    type, at ``offset``, through a device pointer."""
    read = vector.convert(
        f"*reinterpret_cast<device const {vector.packed()}*>"
        f"({vector.tensor} + ({offset}))"
    )
    return [
        f"{pad}{{",
        f"{pad}    constexpr short _fs = {step};",
        f"{pad}    constexpr short _fi = {first};",
        *(f"{pad}    int {decl};" for decl in decls),
        f"{pad}    {target} = {read};",
        f"{pad}}}",
    ]


def _vector_reads(
    vector: _VectorView,
    array: str,
    decls: tuple[str, ...],
    step: int,
    first: int,
    end: int,
    pad: str,
    facts: dict[str, Fact],
    atom: FragmentAtom,
    state: EmitState,
    fallback: Callable[[int, str], list[str]],
) -> list[str] | None:
    """A view side's lane elements ``first`` to ``end - 1`` at ``step``,
    four at a time: each four, whose positions run along a dim of the view
    (:func:`_runs_along`), one ``packed`` four-element load at the first's
    offset; None where the elements' positions don't run so.

    Where the view's loads are masked (the dim's ``guard``), the four load
    so under the guard, in the pointer's own address space (MLX binds a
    short input in ``constant`` memory: :data:`PACKED_READ`), and else either
    zero directly (``dim.zero_else``: the unit-stride dim is unmasked, so a
    false guard masks all four elements) or each element as
    ``fallback(i, indent)`` writes it.  An unguarded load reads through a
    device pointer (``MSLKernel.device_views``)."""
    if (end - first) % VECTOR or first % VECTOR:
        return None
    vec = f"{vector.storage}4"
    lines: list[str] = []
    device = guarded = False
    for g in range(first, end, VECTOR):
        dim = _runs_along(vector, decls, step, g, facts)
        if dim is None:
            return None
        head = [
            f"{pad}{{",
            f"{pad}    constexpr short _fi = {g};",
            *(f"{pad}    int {decl};" for decl in decls),
        ]
        puts = [f"{atom.element(array, str(g + c))} = _fv[{c}];" for c in range(VECTOR)]
        if dim.guard is None:
            device = True
            read = vector.convert(
                f"*reinterpret_cast<device const {vector.packed()}*>"
                f"({vector.tensor} + ({dim.offset}))"
            )
            lines += [
                *head,
                f"{pad}    const {vec} _fv = {read};",
                *(f"{pad}    {put}" for put in puts),
                f"{pad}}}",
            ]
            continue
        guarded = True
        read = vector.convert(
            f"{PACKED_READ}<{vector.packed()}>({vector.tensor} + ({dim.offset}))"
        )
        else_lines = (
            [
                f"{pad}        {atom.element(array, str(g + c))} = 0;"
                for c in range(VECTOR)
            ]
            if dim.zero_else
            else [
                line
                for c in range(VECTOR)
                for line in fallback(g + c, pad + "        ")
            ]
        )
        lines += [
            *head,
            f"{pad}    if ({dim.guard}) {{",
            f"{pad}        const {vec} _fv = {read};",
            *(f"{pad}        {put}" for put in puts),
            f"{pad}    }} else {{",
            *else_lines,
            f"{pad}    }}",
            f"{pad}}}",
        ]
    if device:
        state.device_views.add(vector.tensor)
    if guarded:
        state.packed_reads = True
    return lines


def _side_tile(loop: ast.For) -> ast.Call | None:
    """A run side's tile copy (:func:`fragment_run`), None for a side that
    builds its fragments otherwise."""
    assert isinstance(loop.iter, ast.Call)
    copy_call = loop.iter.args[2]
    if isinstance(copy_call, ast.Constant):
        return None
    assert isinstance(copy_call, ast.Call)
    return copy_call


def _tile_loads(
    call: ast.Call,
    side: int,
    flipped: int,
    step: int,
    array: str,
    count: int,
    state: EmitState,
    b_trans: bool = False,
    elements: range | None = None,
    element: str = "",
) -> list[str]:
    """A tile side's ``simdgroup_load`` of each of its ``count`` fragments of
    MMA step ``step`` (K positions ``8 step`` to ``8 step + 7``, the run's
    natural order) into ``array``, for the operand on ``side`` (0 the lhs,
    1 the rhs); on the 16x16 atom, each lane's ``elements`` loaded one by
    one (:func:`_nax_tile_loads`, a B fragment transposed when
    ``b_trans``, of fragment type ``element``).  The operand's two dims are
    the op's (M, K) on the lhs and (K, N) on the rhs; its A fragments (the
    side ``flipped`` names) run over the grid rows, this SIMD group's share
    (``EmitState.row_base``), its B fragments over the grid columns.  A
    fragment whose rows are the tile's columns loads transposed."""
    buf = cast("ast.Name", call.args[0]).id
    _, outer, pitch, _, _, widen, _ = ast.literal_eval(call.args[1])
    k_dim = 1 - side
    role_a = side == flipped
    if state.nax:
        assert elements is not None
        return _nax_tile_loads(
            buf,
            outer,
            pitch,
            k_dim,
            role_a or b_trans,
            role_a,
            step,
            array,
            elements,
            state,
            element,
            widen,
        )
    lines = []
    for i in range(count):
        at = [""] * 2
        at[k_dim] = f"{8 * step}"
        at[1 - k_dim] = f"{8 * i}{state.row_base if role_a else ''}"
        rows = 1 - k_dim if role_a else k_dim
        first, second = (rows, 1 - rows) if rows == outer else (1 - rows, rows)
        offset = f"({at[first]}) * {pitch} + {at[second]}"
        transpose = "false" if rows == outer else "true"
        load = f"{buf} + {offset}, {pitch}, ulong2(0, 0), {transpose});"
        if widen is None:
            lines.append(f"simdgroup_load({array}[{i}], {load}")
            continue
        # A widened view's tile (``tile_view``): loaded in its own type, each
        # lane's two elements widened (all fragment types share the lanes).
        lines += [
            "{",
            f"    simdgroup_matrix<{widen}, 8, 8> _frag_w;",
            f"    simdgroup_load(_frag_w, {load}",
            f"    {array}[{i}].thread_elements()[0] = _frag_w.thread_elements()[0];",
            f"    {array}[{i}].thread_elements()[1] = _frag_w.thread_elements()[1];",
            "}",
        ]
    return lines


def _nax_tile_loads(
    buf: str,
    outer: int,
    pitch: int,
    k_dim: int,
    k_runs: bool,
    role_a: bool,
    step: int,
    array: str,
    elements: range,
    state: EmitState,
    element: str,
    widen: str | None,
) -> list[str]:
    """A tile side's loads on the 16x16 atom (:func:`_tile_loads`): each
    of a lane's ``elements`` of its fragments at step ``step`` read from
    the tile at its position (``FragmentAtom.side_decls``:
    a lane's adjacent elements run along K, ``k_runs``, for an A fragment
    and a transposed B one, else along N), an A fragment's rows from this
    SIMD group's.  The tile holds the fragments' ``element`` type, or a
    widened view's type, ``widen``, which each element is converted from,
    and a lane keeps each element as :func:`nax_storage` says."""
    lines = []
    base = state.row_base if role_a else ""
    for i in elements:
        block, half, pair, j = i >> 4, (i >> 3) & 1, (i >> 2) & 1, i & 3
        at = [""] * 2
        if k_runs:
            at[1 - k_dim] = f"{16 * block + 8 * pair} + _fm{base}"
            at[k_dim] = f"{32 * step + 16 * half + j} + 2 * _fn"
        else:
            at[k_dim] = f"{32 * step + 16 * half + 8 * pair} + _fm"
            at[1 - k_dim] = f"{16 * block + j} + 2 * _fn"
        value = f"{buf}[({at[outer]}) * {pitch} + {at[1 - outer]}]"
        if widen is not None:
            value = f"static_cast<{element}>({value})"
        if nax_storage(element) != element:
            value = f"as_type<{nax_storage(element)}>({value})"
        lines.append(f"{array}[{i}] = {value};")
    return lines


def tile_copy_groups(stmts: list[ast.stmt]) -> dict[int, list[ast.Call]]:
    """The tile copies (:func:`tile_side`) of the fragment runs among
    ``stmts``, grouped at the first run of each group: a run's copy joins
    the group before it unless it reads a name a statement since that
    group's first run assigns.  Each group's copies run together between
    one barrier pair (:func:`emit_tile_copies`), each into its own tile, so
    a loop body whose runs read the same tensors' tiles (attention's K and
    V) waits once per iteration.  A view reads no tensor the kernel writes
    (``mpp_matmul._order_memory``), so moving its copy up reads the same
    values."""
    groups: dict[int, list[ast.Call]] = {}
    first: int | None = None
    assigned: set[str] = set()
    for index, stmt in enumerate(stmts):
        copies: list[ast.Call] = []
        if isinstance(stmt, ast.For) and call_name(stmt.iter) == FRAG_RUN:
            for loop in stmt.body:
                assert isinstance(loop, ast.For)
                if (copy_call := _side_tile(loop)) is not None:
                    copies.append(copy_call)
        if copies:
            reads = {
                n.id for c in copies for n in ast.walk(c) if isinstance(n, ast.Name)
            }
            if first is None or reads & assigned:
                first, assigned = index, set()
            groups.setdefault(first, []).extend(copies)
        if first is not None:
            assigned |= {
                n.id
                for n in ast.walk(stmt)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            }
    return groups


#: The raw-bits type a tile copy moves ``(element bytes, vector)`` as, and
#: its zero.
_TILE_BITS = {
    (2, 1): ("ushort", "0"),
    (2, 4): ("packed_ushort4", "packed_ushort4(0, 0, 0, 0)"),
    (4, 1): ("uint", "0u"),
    (4, 2): ("packed_uint2", "packed_uint2(0u, 0u)"),
}
#: The float32 type a narrowing tile copy (:class:`_TileCopy`) reads
#: ``vector`` elements of a view as, and the raw-bits type of as many 16-bit
#: elements it writes them as.
_NARROW_BITS = {1: ("float", "ushort"), 4: ("packed_float4", "ushort4")}


def _literal(value: tuple[object, ...]) -> ast.expr:
    """``value`` as the expression ``ast.literal_eval`` reads it back from."""
    return ast.parse(repr(value), mode="eval").body


def emit_tile_copies(
    calls: list[ast.Call], pad: str, state: EmitState, expr: Callable[[ast.expr], str]
) -> list[str]:
    """Tile copies (:func:`emit_tile_copy`) between a barrier that keeps
    their writes after every SIMD group's reads of the tiles' previous
    contents and one that keeps the runs' loads after the writes."""
    barrier = f"{pad}threadgroup_barrier(mem_flags::mem_threadgroup);"
    lines = [barrier]
    for call in calls:
        lines += emit_tile_copy(call, pad, state, expr)
        state.tiles_copied.add(cast("ast.Name", call.args[0]).id)
    return [*lines, barrier]


def emit_tile_copy(
    call: ast.Call, pad: str, state: EmitState, expr: Callable[[ast.expr], str]
) -> list[str]:
    """Every thread of the threadgroup copies a tile side's view (the op's
    two dims from their origins, ``mpp_matmul.view_args``) into its tile as
    raw bits, ``vector`` elements at a time, in tile-row order, so
    consecutive threads read consecutive addresses; an element past a
    masked or clamped dim's extent (a clamped one's value is free:
    :func:`_dim_mode`), below 0 on a dim whose base may be negative, or
    where an outer index lies outside its dim, is written as 0.  A pipelined tile (:func:`pipeline_tile_copies`) is
    written from the registers its copy loaded the iteration before."""
    copy = _TileCopy(call, state, expr)
    regs = state.tile_regs.get(copy.buf)
    if regs is not None:
        return copy.unrolled(pad, [f"{copy.dst} = {reg};" for reg in regs])
    inner = pad + "    "
    lines = [
        f"{pad}for (uint _c = {copy.thread}; _c < {copy.total}; _c += {copy.threads}) {{",
        *copy.position(inner),
        *copy.assign(inner, copy.dst),
    ]
    return [*lines, f"{pad}}}"]


class _TileCopy:
    """A tile copy's pieces (:func:`emit_tile_copy`): the tile, its chunks
    (``vector`` elements each, ``total`` in all, the threads taking chunks
    ``thread``, ``thread + threads``, ...), each chunk's tile and device
    addresses at ``_tr`` and ``_tc`` and the terms that keep it in bounds."""

    def __init__(
        self, call: ast.Call, state: EmitState, expr: Callable[[ast.expr], str]
    ) -> None:
        self.buf = cast("ast.Name", call.args[0]).id
        shape, outer, pitch, vector, element_bytes, _, narrow = ast.literal_eval(
            call.args[1]
        )
        tensor, *dims = call.args[2:11]
        keywords = {k.arg: k.value for k in call.keywords}
        masks = ast.literal_eval(keywords["masks"])
        wide = ast.literal_eval(keywords["wide"])
        outer_dims = cast("ast.List", keywords["outer"]).elts
        inner = 1 - outer
        self.chunks = shape[inner] // vector
        self.vector = vector
        self.total = shape[outer] * self.chunks
        position = {outer: "_tr", inner: "_tc"}
        offset: list[str] = []
        self.terms: list[str] = []
        for d in range(2):
            o, e, size, stride = (expr(x) for x in dims[4 * d : 4 * d + 4])
            at = f"({o} + {position[d]})"
            offset.append(f"{f'static_cast<long>({at})' if wide else at} * {stride}")
            if masks[d] != _UNMASKED:
                if masks[d] == _SIGNED:
                    self.terms.append(f"0 <= {at}")
                self.terms.append(f"{at} < {e}")
                if e != size:
                    self.terms.append(f"{at} < {size}")
        for item in outer_dims:
            entry = cast("ast.Tuple", item).elts
            x, size, stride = (expr(v) for v in entry)
            offset.append(f"{f'static_cast<long>({x})' if wide else x} * {stride}")
            if not inside_dim(entry[1]):
                self.terms.append(f"0 <= {x} && {x} < {size}")
        self.threads = SIMD_WIDTH * state.row_split
        self.thread = (
            LANE if state.row_split == 1 else f"{SIMDGROUP} * {SIMD_WIDTH} + {LANE}"
        )
        self.bits, self.zero = _TILE_BITS[element_bytes, vector]
        self.dst = (
            f"*reinterpret_cast<threadgroup {self.bits}*>"
            f"({self.buf} + _tr * {pitch} + _tc)"
        )
        if narrow is None:
            self.src = (
                f"*reinterpret_cast<device const {self.bits}*>({expr(tensor)} + "
                f"{' + '.join(offset)})"
            )
        else:
            # A narrowed view (``mpp_matmul._Operand.narrowed``): its float32
            # elements, each rounded to the tile's type as the conversion
            # rounds it (to nearest even), written as that type's bits.
            read, bits = _NARROW_BITS[vector]
            lanes = "" if vector == 1 else str(vector)
            self.src = (
                f"as_type<{bits}>({narrow}{lanes}(float{lanes}("
                f"*reinterpret_cast<device const {read}*>({expr(tensor)} + "
                f"{' + '.join(offset)}))))"
            )
        # The copy reads the tensor through a device pointer, which a runtime
        # that binds a small input in constant memory (MLX) can't give it.
        root = tensor
        while isinstance(root, ast.BinOp):
            root = root.left
        if isinstance(root, ast.Name):
            state.device_views.add(root.id)

    def position(self, pad: str) -> list[str]:
        """The chunk ``_c``'s tile row and column."""
        return [
            f"{pad}int _tr = int(_c / {self.chunks});",
            f"{pad}int _tc = int(_c % {self.chunks}) * {self.vector};",
        ]

    def assign(self, pad: str, target: str) -> list[str]:
        """``target`` set to the chunk's device bits, or 0 out of bounds."""
        if not self.terms:
            return [f"{pad}{target} = {self.src};"]
        return [
            f"{pad}if ({' && '.join(self.terms)}) {{",
            f"{pad}    {target} = {self.src};",
            f"{pad}}} else {{",
            f"{pad}    {target} = {self.zero};",
            f"{pad}}}",
        ]

    @property
    def per_thread(self) -> int:
        """The chunks a thread takes at most."""
        return -(-self.total // self.threads)

    def unrolled(self, pad: str, bodies: list[list[str]] | list[str]) -> list[str]:
        """Each of a thread's chunks in turn, its ``_c``, ``_tr`` and ``_tc``
        bound around its body (a line, or lines); a chunk past the tile's
        last runs nothing."""
        lines: list[str] = []
        inner = pad + "    "
        for j, body in enumerate(bodies):
            body_lines = [body] if isinstance(body, str) else body
            lines += [
                f"{pad}{{",
                f"{inner}uint _c = {self.thread} + {j * self.threads};",
            ]
            guard = self.total % self.threads != 0
            at = inner + ("    " if guard else "")
            if guard:
                lines.append(f"{inner}if (_c < {self.total}) {{")
            lines += self.position(at) + [f"{at}{line}" for line in body_lines]
            if guard:
                lines.append(f"{inner}}}")
            lines.append(f"{pad}}}")
        return lines


def pipeline_tile_copies(
    body: list[ast.stmt],
    loop_var: str,
    start: str,
    end: str,
    counter: str,
    next_offset: str,
    pad: str,
    state: EmitState,
    expr: Callable[[ast.expr], str],
) -> tuple[list[str], list[str]]:
    """Software pipelining of a K loop's tile copies (a fragment run's
    ``pipe``, ``range_num_stages=2`` on a run with tile sides): the lines
    to emit before the loop and at the top of its body.  Each thread loads
    its chunks of the first tile into registers before the loop (when the
    loop runs), and at the top of each iteration copies them out and loads
    the next tile's, so those loads are in flight across this tile's
    barriers and multiplies; the copy writes the tile from the registers
    (:func:`emit_tile_copy`).  A copy that reads a name the loop body
    assigns (a view origin computed in the loop) stays unpipelined.  The
    loop pipelines when a run whose K it is takes ``pipe``."""
    assigned = {
        n.id
        for s in body
        for n in ast.walk(s)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    before: list[str] = []
    top: list[str] = []
    ahead: list[str] = []
    runs = [
        stmt
        for stmt in body
        if isinstance(stmt, ast.For) and call_name(stmt.iter) == FRAG_RUN
    ]
    # The loop's stages (its slot) reach the runs whose K it is; a run over
    # another K (a ``:`` K, or one this loop is N of) copies its tiles in
    # the same loop body, so the loop pipelines every copy in it.
    if not any(ast.literal_eval(cast("ast.Call", r.iter).args[8]) for r in runs):
        return before, top
    for stmt in runs:
        for loop in stmt.body:
            assert isinstance(loop, ast.For)
            call = _side_tile(loop)
            if call is None:
                continue
            buf = cast("ast.Name", call.args[0]).id
            reads = {
                n.id
                for a in [*call.args[2:], *(k.value for k in call.keywords)]
                for n in ast.walk(a)
                if isinstance(n, ast.Name)
            }
            if buf in state.tile_regs or (reads & assigned) - {loop_var}:
                continue
            copy = _TileCopy(call, state, expr)
            # A sibling loop that shares the tile (:func:`tile_buffer`)
            # declares its registers in the same scope: another name.
            n = state.tile_pipes.get(buf, 0)
            state.tile_pipes[buf] = n + 1
            suffix = f"_l{n}" if n else ""
            regs = [f"_pipe{j}{buf}{suffix}" for j in range(copy.per_thread)]
            state.tile_regs[buf] = regs
            loads = copy.unrolled(
                "    ", [copy.assign("", f"{reg}_next") for reg in regs]
            )
            before += [f"{pad}{copy.bits} {reg}_next = {copy.zero};" for reg in regs]
            before += [
                f"{pad}if ({start} < {end}) {{",
                f"{pad}    const {counter} {loop_var} = {start};",
            ]
            before += [f"{pad}{line}" for line in loads] + [f"{pad}}}"]
            top += [f"{pad}    {copy.bits} {reg} = {reg}_next;" for reg in regs]
            ahead += [f"{pad}    {line}" for line in loads]
    if ahead:
        top += [
            f"{pad}    if ({next_offset} < {end}) {{",
            f"{pad}        const {counter} _pipe_next = {next_offset};",
            f"{pad}        {{",
            f"{pad}            const {counter} {loop_var} = _pipe_next;",
            *(f"{pad}        {line}" for line in ahead),
            f"{pad}        }}",
            f"{pad}    }}",
        ]
    return before, top


def _chain_subs(loop: ast.For, side: int, state: EmitState) -> dict[str, str]:
    """The names a chained side's elements read in place (an A side's
    element ``_fi`` of step ``_fs`` is its source's element at row fragment
    ``_fi >> 1`` and column fragment ``_fs``, a B side's at row fragment
    ``_fs`` and column fragment ``_fi >> 1``): the source result's names,
    its row values (``fragment_lines``) at their row slot and its held
    values at the element's slot; none for another side.  On the 16x16
    atom (:class:`FragmentAtom`) an A side's element ``_fi`` is element
    ``_fi & 7`` of the source's block at block row ``_fi >> 4`` and block
    column ``2 _fs + ((_fi >> 3) & 1)``, a B side's of the block at block
    row ``2 _fs + ((_fi >> 3) & 1)`` and block column ``_fi >> 4``: the
    layouts agree within a block, as the 8x8 atom's do within a
    fragment."""
    assert isinstance(loop.iter, ast.Call)
    chain = ast.literal_eval(loop.iter.args[0])
    if chain is None:
        return {}
    root = state.coop[chain]
    _, cols, flipped = _grid(state, root)
    assert not flipped
    subs = _chain_root_subs(root, cols, side, state)
    # A chained side reads its source alone: a read of another group's
    # result, a partner's (``mpp_matmul._classify_partner_uses``) included,
    # is refused rather than emitted bare.
    reads = {n.id for n in ast.walk(loop) if isinstance(n, ast.Name)}
    others = sorted(
        name
        for name in reads - set(subs)
        if (name in state.coop and state.coop[name] != root) or name in state.held
    )
    if others:
        raise metal_unsupported(
            f"a chained fragment operand that reads another group's result ({others[0]})"
        )
    return subs


def _chain_root_subs(
    root: str, cols: int, side: int, state: EmitState
) -> dict[str, str]:
    """:func:`_chain_subs`'s names of one source ``root``: its accumulator's,
    its row values' and its held values'."""
    if state.nax:
        blocks = cols // 2
        half = "((_fi >> 3) & 1)"
        pair = "((_fi >> 2) & 1)"
        if side == 0:
            block = f"((_fi >> 4) * {blocks} + 2 * _fs + {half})"
            unit = f"(2 * (_fi >> 4) + {pair})"
        else:
            block = f"((2 * _fs + {half}) * {blocks} + (_fi >> 4))"
            unit = f"(4 * _fs + 2 * {half} + {pair})"
        index = f"(8 * {block} + (_fi & 7))"
        subs = {name: f"{root}[{index}]" for name, r in state.coop.items() if r == root}
        subs |= {name: f"{name}[{unit}]" for name in state.lines}
        subs |= {
            name: f"{name}[{index}]" for name, r in state.held.items() if r == root
        }
        return subs
    row, col = ("(_fi >> 1)", "_fs") if side == 0 else ("_fs", "(_fi >> 1)")
    slot = f"({row} * {cols} + {col})"
    subs = {
        name: f"{root}[{slot}].thread_elements()[_fi & 1]"
        for name, r in state.coop.items()
        if r == root
    }
    subs |= {name: f"{name}[{row}]" for name in state.lines}
    subs |= {
        name: f"{name}[2 * {slot} + (_fi & 1)]"
        for name, r in state.held.items()
        if r == root
    }
    return subs


def emit_fragment_hoist(
    stmt: ast.For,
    parts: list[str],
    indent: int,
    state: EmitState,
    emit_body: Callable[
        [list[ast.stmt], list[str], int, EmitState, dict[str, str]], None
    ],
) -> None:
    """A hoisted operand's loop (``mpp_matmul.elementize`` of
    :func:`codegen_fragment_hoist`'s marker): its fragments for every MMA
    step, declared before the loop that runs the op, each element computed
    by the loop's body at its position, as its run would compute it at the
    step, with the same position declarations (:func:`_run_setup`)."""
    pad = " " * indent
    inner = pad + "    "
    assert isinstance(stmt.iter, ast.Call)
    name, role, position, n_steps, count, natural, element = (
        ast.literal_eval(a) for a in stmt.iter.args
    )
    atom = state_atom(state)
    decls = atom.side_decls(
        role, position, state.row_base if role == 0 else "", bool(natural), n_steps
    )
    per_step = atom.side_elements(count)
    if atom.nax:
        # A lane's elements of every step's fragments (:func:`_nax_mmas`).
        parts.append(f"{pad}{nax_storage(element)} {name}[{n_steps * per_step}];")
    else:
        frag_type = (
            "simdgroup_float8x8"
            if element == "float"
            else f"simdgroup_matrix<{element}, 8, 8>"
        )
        parts.append(f"{pad}{frag_type} {name}[{n_steps * count}];")
    facts = lane_facts(state)
    saved = state.put, state.put_type
    if atom.nax and element == "bfloat":
        state.put_type = BF16_BITS
    for step in range(n_steps):
        for i in range(per_step):
            if atom.nax:
                state.put = f"{name}[{step * per_step + i}]"
            else:
                state.put = (
                    f"{name}[{step * count + (i >> 1)}].thread_elements()[{i & 1}]"
                )
            lines = [
                f"{pad}{{",
                f"{inner}constexpr short _fs = {step};",
                f"{inner}constexpr short _fi = {i};",
                *(f"{inner}int {decl};" for decl in decls),
            ]
            body, _, _ = element_body(stmt, decls, step, i, facts, 0, state)
            with state.isolated_scope():
                emit_body(body, lines, indent + 4, state, {})
            parts += [*lines, f"{pad}}}"]
    state.put, state.put_type = saved


#: A load a fragment run reads a K tile early: its tensor, its index without
#: the K offset's term, and that term's coefficient.
EarlyLoad = tuple[str, Affine, Fraction]


def _assigned_from(body: list[ast.stmt]) -> list[set[str]]:
    """For each statement of ``body``, the names it or a later statement
    assigns (or binds).  ``env`` holds a name's last value, which a load in
    such a statement may not read."""
    out: list[set[str]] = []
    names: set[str] = set()
    for stmt in reversed(body):
        names = names.union(*(assigned_names(n) for n in ast.walk(stmt)))
        out.append(names)
    return out[::-1]


def _early_load(
    node: ast.AST,
    env: Mapping[str, object],
    facts: Mapping[str, Fact],
    k: str,
    unstable: set[str],
) -> EarlyLoad | None:
    """``node``'s key when it is an unmasked load whose index is affine in
    the K offset ``k`` and names the K loop doesn't change: the lane's,
    the other tiles' offsets and floor terms of those.  It reads none of
    the names ``unstable`` (:func:`_assigned_from`), whose values in ``env``
    may not be the ones it reads."""
    load = tl_load(node)
    if not (
        load is not None
        and len(load.args) >= 1
        and load_mask_other(load) is None
        and isinstance(ptr := load.args[0], ast.BinOp)
        and isinstance(ptr.op, ast.Add)
        and isinstance(ptr.left, ast.Name)
    ):
        return None
    if any(isinstance(n, ast.Name) and n.id in unstable for n in ast.walk(ptr.right)):
        return None
    facts = dict(facts)
    index = evaluate(ptr.right, env, facts)
    if index is None:
        return None
    terms = dict(index.terms)
    coeff = terms.pop(k, Fraction(0))
    # Every term is a fact's name: a lane coordinate, a tile offset or a
    # floor term of those.  Of these, only the K offset and floor terms
    # over it change in the K loop.
    if not coeff or any(k in facts[name].depends for name in terms):
        return None
    return ptr.left.id, Affine(index.const, tuple(sorted(terms.items()))), coeff


def _read_early(
    body: list[ast.stmt],
    env: Mapping[str, object],
    facts: Mapping[str, Fact],
    k: str,
    early: Mapping[EarlyLoad, str],
) -> list[ast.stmt]:
    """``body`` with each load the K loop issued a tile early
    (:func:`prefetch_loads`) read from the register that holds it."""

    class Rewrite(ast.NodeTransformer):
        def __init__(self, unstable: set[str]) -> None:
            self.unstable = unstable

        def visit_Call(self, node: ast.Call) -> ast.AST:
            key = _early_load(node, env, facts, k, self.unstable)
            name = None if key is None else early.get(key)
            if name is not None:
                return ast.Name(name, ast.Load())
            return self.generic_visit(node)

    return [
        Rewrite(unstable).visit(copy.deepcopy(s))
        for s, unstable in zip(body, _assigned_from(body), strict=True)
    ]


@dataclasses.dataclass
class SharePipe:
    """A shared B side built a K tile ahead (:func:`prefetch_loads`), as
    MLX's ``qmm_t_nax_staged_impl`` builds its weight tile: the loop's test
    for a next tile; the lines that load the next tile's words, scales and
    biases into registers under the test (:func:`_guarded_fetch`), which go
    before the run's MMAs; and the lines that build the next tile from them
    into the other phase's tile, which go after the MMAs, under the test,
    before the run's one barrier."""

    next_tile: str
    fetch: list[str]
    build: list[str]
    #: The test that the SIMD group's rows of the A side start inside it,
    #: which the run's steps (its loads and MMAs) go under; see
    #: :func:`_live_rows`.
    live: str
    #: The lines that copy out this tile's activations loaded a tile early
    #: and load the next tile's, at the start of the steps.
    ahead: list[str] = dataclasses.field(default_factory=list)


#: The K offset of the tile a K loop loads ahead (:func:`prefetch_loads`):
#: the next tile's, or this one's at the last tile, whose loads stay inside
#: the operands.
NEXT_K = "_frag_kn"


def _substituted(node: _Node, names: Mapping[str, ast.expr]) -> _Node:
    """A copy of ``node`` with each read of a name in ``names`` replaced by
    (a copy of) its expression: a K offset read as another tile's, or a
    kernel constant as its value."""

    class Sub(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if isinstance(node.ctx, ast.Load) and node.id in names:
                return copy.deepcopy(names[node.id])
            return node

    out = Sub().visit(copy.deepcopy(node))
    return ast.fix_missing_locations(out)


def _hoist_loads(
    elements: list[ElementBody], names: Callable[[], str]
) -> tuple[list[list[ast.stmt]], dict[tuple[str, Affine], str]]:
    """The elements' statements with each unmasked load whose index is
    affine over their facts read from a register instead, one register per
    distinct load, and those registers by load: a row run's scale and bias,
    which every element of the run reads."""
    loads: dict[tuple[str, Affine], str] = {}
    bodies: list[list[ast.stmt]] = []
    for body, env, facts in elements:

        class Rewrite(ast.NodeTransformer):
            def __init__(
                self,
                unstable: set[str],
                env: Mapping[str, object],
                facts: dict[str, Fact],
            ) -> None:
                self.unstable = unstable
                self.env = env
                self.facts = facts

            def visit_Call(self, node: ast.Call) -> ast.AST:
                load = tl_load(node)
                if (
                    load is not None
                    and len(load.args) >= 1
                    and load_mask_other(load) is None
                    and isinstance(ptr := load.args[0], ast.BinOp)
                    and isinstance(ptr.op, ast.Add)
                    and isinstance(ptr.left, ast.Name)
                    and not any(
                        isinstance(n, ast.Name) and n.id in self.unstable
                        for n in ast.walk(ptr.right)
                    )
                ):
                    index = evaluate(ptr.right, self.env, dict(self.facts))
                    if index is not None:
                        key = (ptr.left.id, index)
                        if key not in loads:
                            loads[key] = names()
                        return ast.Name(loads[key], ast.Load())
                return self.generic_visit(node)

        bodies.append(
            [
                Rewrite(unstable, env, facts).visit(copy.deepcopy(stmt))
                for stmt, unstable in zip(body, _assigned_from(body), strict=True)
            ]
        )
    return bodies, loads


def _pipe_row_build(
    loop: ast.For,
    k: str | None,
    value: ast.expr | None,
    count: int,
    n_steps: int,
    rows: tuple[int, int],
    facts: dict[str, Fact],
    tables: int,
    frag_type: str,
    share: _Share,
    phase: str,
    pad: str,
    state: EmitState,
    emit_body: Callable[
        [list[ast.stmt], list[str], int, EmitState, dict[str, str]], None
    ],
    expr: Callable[[ast.expr], str],
    guard: str | None = None,
    subs: dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """A shared B side's K tile at K offset ``value`` built in row runs
    (:func:`_share_row_writes`) as two parts: the lines that load its
    packed codes' words (``bit_windows``, a run's array window) and its
    other loads (a run's scale and bias, :func:`_hoist_loads`) into
    registers, and the lines that build the run's elements from those and
    write them into the tile ``phase`` picks, eight (or four) at a time.  At
    the loop's own K tile ``k`` and ``value`` are None; ``subs`` are the
    side's substitutions (a chained side's, :func:`_chain_subs`); ``guard``
    puts the loads under a test (:func:`_guarded_fetch`)."""
    length, _ = rows
    shifted = loop
    if value is not None:
        assert k is not None
        shifted = _substituted(loop, {k: value})
    row_facts = dict(facts)
    row_facts[_BUILD_ROW] = Fact(1, 0, 8 * count - 1)
    row_facts[_BUILD_K] = Fact(length, 0, ATOM_NAX.depth * n_steps - length)
    elements = [
        element_body(shifted, _ROW_DECLS, 0, i, row_facts, tables, state)
        for i in range(length)
    ]
    windowed, window_lines = code_windows(elements, state, expr, True)
    elements = [
        (body, env, element_facts)
        for body, (_, env, element_facts) in zip(windowed, elements, strict=True)
    ]

    def name() -> str:
        state.early_count += 1
        return f"_frag_pf{state.early_count - 1}"

    bodies, loads = _hoist_loads(elements, name)
    if isinstance(value, ast.Constant):
        # Before the K loop, out of its body's scope: the kernel's constants
        # the body declares are read as their values.
        values = {n: ast.Constant(v) for n, v in state.constants.items()}
        bodies = [[_substituted(stmt, values) for stmt in body] for body in bodies]
    fetch = [f"{pad}{line}" for line in window_lines]
    fetch += [
        f"{pad}const auto {reg} = {tensor}[{expr(render(index))}];"
        for (tensor, index), reg in loads.items()
    ]
    if guard is not None:
        types = {
            reg: state.tensor_types.get(tensor) for (tensor, _), reg in loads.items()
        }
        fetch = _guarded_fetch(fetch, guard, types, pad)
    buf, pitch, _, size = share
    vec = next(v for v in _ROW_VECTORS if length % v == 0)
    vector = f"vec<{nax_storage(frag_type)}, {vec}>"
    saved = state.put, state.put_type
    state.put = f"_sv[_fi & {vec - 1}]"
    state.put_type = BF16_BITS if frag_type == "bfloat" else None
    inner = pad + "    "
    build: list[str] = []
    for first in range(0, length, vec):
        build += [f"{pad}{{", f"{inner}{vector} _sv;"]
        for i in range(first, first + vec):
            lines = [
                f"{inner}{{",
                f"{inner}    constexpr short _fi = {i};",
                *(f"{inner}    int {decl};" for decl in _ROW_DECLS),
            ]
            with state.isolated_scope():
                emit_body(bodies[i], lines, len(inner) + 4, state, subs or {})
            build += [*lines, f"{inner}}}"]
        build += [
            (
                f"{inner}*reinterpret_cast<threadgroup {vector}*>(&{buf}"
                f"[({phase}) * {size} + {_BUILD_ROW} * {pitch} + {_BUILD_K}"
                f" + {first}]) = _sv;"
            ),
            f"{pad}}}",
        ]
    state.put, state.put_type = saved
    return fetch, build


def _guarded_fetch(
    lines: list[str], test: str, types: Mapping[str, str | None], pad: str
) -> list[str]:
    """A next tile's loads (``const T name = value;`` lines) under ``if
    (test)``, a block of their own: the registers the build reads (the
    windows' words and the hoisted loads, typed by ``types``) declared
    before it and assigned in it, a window's address helpers declared in
    it.  The loads then issue only where a next tile exists, and in their
    own block the Metal compiler keeps them ahead of the MMAs that follow,
    as MLX's ``qmm_t_nax_staged_impl`` loads under ``if (more)``: issued
    with this tile's activations instead, the 6-bit [64, 64, 64] share
    kernel on an M5 Max ran 3.5% slower.  The lines unguarded where a
    register's type is unknown."""
    decls: list[str] = []
    body: list[str] = []
    for line in lines:
        m = re.fullmatch(r"(\s*)const (uint|ulong|auto) (\w+) = (.*);", line)
        if m is None:
            body.append(f"    {line}")
            continue
        indent, kind, reg, value = m.groups()
        ctype = types.get(reg) if kind == "auto" else kind
        if ctype is None:
            return lines
        decls.append(f"{indent}{ctype} {reg} = 0;")
        body.append(f"{indent}    {reg} = {value};")
    return [*decls, f"{pad}if ({test}) {{", *body, f"{pad}}}"]


def _live_rows(
    loop: ast.For, state: EmitState, expr: Callable[[ast.expr], str]
) -> str | None:
    """The test that a SIMD group's first row of an A side view lies inside
    the view (``o + row base < extent``): the rows past it are never
    stored, so a SIMD group whose rows all lie past it may skip its loads
    and MMAs, as MLX's ``qmm_t_nax_staged_impl`` skips them where ``rows <=
    0``.  The branch also keeps the run's MMAs in a block of their own: the
    Metal compiler otherwise schedules the next tile's build (a
    :class:`SharePipe`'s, after the MMAs) into the MMAs and holds their
    operands longer, which on an M5 Max took the 6-bit [64, 64, 64] share
    kernel from 84 registers to the 126 cap and spilled.  None for an A
    side that isn't a view whose rows are a clamped or unmasked dim."""
    view = _side_view(loop)
    if view is None:
        return None
    args, masks, _, index, _, _ = view
    if "_e_m" not in index:
        return None
    d = index.index("_e_m")
    if masks[d] not in (_UNMASKED, _CLAMPED):
        return None
    origin, extent = args[1 + 4 * d], args[2 + 4 * d]
    return f"{expr(origin)}{state.row_base} < {expr(extent)}"


def _row_thread(split: int, rows: tuple[int, int], pad: str) -> list[str]:
    """A row-run build's thread names (:data:`_BUILD_ROW`, :data:`_BUILD_K`)."""
    length, per_row = rows
    thread = LANE if split == 1 else f"({SIMDGROUP} * {SIMD_WIDTH} + {LANE})"
    return [
        f"{pad}const short {_BUILD_ROW} = {thread} / {per_row};",
        f"{pad}const short {_BUILD_K} = ({thread} % {per_row}) * {length};",
    ]


def prefetch_loads(
    body: list[ast.stmt],
    loop_var: str,
    end: str,
    counter: str,
    saturated_next: str | None,
    pad: str,
    state: EmitState,
    emit_body: Callable[
        [list[ast.stmt], list[str], int, EmitState, dict[str, str]], None
    ],
    expr: Callable[[ast.expr], str],
) -> tuple[list[str], list[str]]:
    """Software pipelining of the fragment runs in a K loop's ``body``: the
    lines to emit before the loop and at the top of its body.  A run's
    element loads that the loop may issue a tile early (:func:`_early_load`)
    are each loaded for the first tile before the loop into a register,
    and at the top of each iteration copied out and loaded for the next
    tile, so the next tile's loads are in flight while this tile decodes and
    multiplies.  The run's elements read the copies (:func:`_read_early`).
    No such load reads a tensor the kernel writes: the planner stages a view
    of one (``mpp_matmul._order_memory``), and ``check_fragment_group``
    refuses a staged operand's loads of one."""
    before: list[str] = []
    top: list[str] = []
    ahead: list[str] = []
    # The loop's test for a next tile, once a run loads ahead.
    next_tile: str | None = None
    # The loop body's references to an accumulator (``acc_copy = acc``),
    # which it declares before its runs.
    alias = {
        s.targets[0].id: s.value.id
        for s in body
        if isinstance(s, ast.Assign)
        and len(s.targets) == 1
        and isinstance(s.targets[0], ast.Name)
        and isinstance(s.value, ast.Name)
    }
    runs = [
        stmt
        for stmt in body
        if isinstance(stmt, ast.For) and call_name(stmt.iter) == FRAG_RUN
    ]
    # A shared side builds a tile ahead only as the loop's one shared run:
    # the runs' phase flips after each run's reads (``_share_writes``), so a
    # second run would read the tile the first built ahead.
    shared_runs = sum(
        _side_share(cast("ast.For", stmt.body[1])) is not None for stmt in runs
    )
    for stmt in runs:
        assert isinstance(stmt.iter, ast.Call)
        k_step = ast.literal_eval(stmt.iter.args[4])
        if k_step is None or k_step[0] != loop_var:
            continue
        k, step = k_step
        split = _run_split(stmt)
        # SIMD groups that split the loop each start at their own tile and
        # step over the others'.
        simdgroups = 1 if split is None else split[1]
        acc = stmt.iter.args[0]
        assert isinstance(acc, ast.Name)
        root = acc.id
        while root not in state.coop and root in alias:
            root = alias[root]
        if root not in state.coop:
            # An accumulator the loop body declares: a run per tile.
            continue
        n_steps, sides, facts, tables, _ = _run_setup(stmt, state, state.coop[root])
        begin = facts[k].lo
        assert begin is not None
        early: dict[EarlyLoad, str] = {}
        # The elements built here, which the run's emission reuses.
        elements: dict[tuple[int, int, int], ElementBody] = {}
        atom = state_atom(state)
        per_unit = atom.side_elements(1)
        for s in range(n_steps):
            for side, (loop, _, count, decls) in enumerate(sides):
                for i in range(per_unit * count):
                    elements[side, s, i] = element_body(
                        loop, decls, s, i, facts, tables, state
                    )
        early_sides: set[int] = set()
        # A view side read four elements at a time loads them a tile early
        # as vectors (below; a masked view's guarded reads stay at the
        # steps), and a shared side built in row runs builds the next tile
        # during this tile's MMAs (:class:`SharePipe`).  A run whose shared
        # tile is built before its MMAs, where vector registers held across
        # the build spill, keeps its views' loads as before: scalar early
        # loads over whole M tiles, else four at a time at the steps
        # (:func:`_vector_reads`).
        piped = atom.nax and simdgroups == 1
        elem_type = ast.literal_eval(stmt.iter.args[7])
        share = _side_share(sides[1][0]) if piped and shared_runs == 1 else None
        rows = None if share is None else _row_runs(share, sides[1][2], n_steps)
        live_rows = _live_rows(sides[0][0], state, expr) if rows is not None else None
        if live_rows is None:
            rows = None
        vectored = piped and (_side_share(sides[1][0]) is None or rows is not None)
        # A side's vector view, and the dim each four of its lane elements
        # run along at each step: loaded early only for a half view where no
        # four needs a guard (a masked view's load at its step tests its
        # elements).  A bfloat view keeps its element loads early where they
        # can go, else reads vectors at its steps: flash_attention's bfloat v
        # as vectors a tile ahead held 64 a lane and ran 5x slower (M5 Max).
        vector_sides: dict[int, tuple[_VectorView, dict[tuple[int, int], _VectorDim]]]
        vector_sides = {}
        for side, (loop, _, count, decls) in enumerate(sides):
            vector = (
                vector_view(loop, elem_type, state, expr)
                if vectored and elem_type == "half"
                else None
            )
            if vector is None:
                continue
            runs = {
                (s, g): _runs_along(vector, decls, s, g, facts)
                for s in range(n_steps)
                for g in range(0, per_unit * count, VECTOR)
            }
            if all(dim is not None and dim.guard is None for dim in runs.values()):
                vector_sides[side] = (
                    vector,
                    cast("dict[tuple[int, int], _VectorDim]", runs),
                )
                # Read through a device pointer (``MSLKernel.device_views``).
                state.device_views.add(vector.tensor)
        for side, (loop, _, count, _) in enumerate(sides):
            per_step = [
                [elements[side, s, i] for i in range(per_unit * count)]
                for s in range(n_steps)
            ]
            # A shared side's SIMD groups each build some of its fragments
            # (``_share_writes``), and on the 16x16 atom a side whose codes
            # read windows of words (``bit_windows``) would take none if its
            # own loads went early: their loads stay at the elements.
            if (
                side in vector_sides
                or _side_share(loop) is not None
                or (
                    atom.nax and any(_takes_windows(group, state) for group in per_step)
                )
            ):
                continue
            for group in per_step:
                for stmts, env, element_facts in group:
                    for line, unstable in zip(
                        stmts, _assigned_from(stmts), strict=True
                    ):
                        for node in ast.walk(line):
                            key = _early_load(node, env, element_facts, k, unstable)
                            if key is None:
                                continue
                            early_sides.add(side)
                            if key not in early:
                                early[key] = f"_early_{state.early_count + len(early)}"
        # The emission reuses the elements whether or not any load moves.
        state.prefetch[stmt] = (k, early, elements, frozenset(early_sides))
        # Even the test for a next tile executes on the last iteration.
        # Use the loop's saturating increment where an add could overflow.
        nxt_offset = saturated_next or f"{loop_var} + {step * simdgroups}"
        ahead_test = f"{nxt_offset} < {end}"
        if vector_sides or rows is not None:
            if not any(
                line.strip().startswith(f"const {counter} {NEXT_K} ") for line in top
            ):
                top.append(
                    f"{pad}    const {counter} {NEXT_K} = ({ahead_test}) ? "
                    f"{nxt_offset} : {loop_var};"
                )
            next_facts = dict(facts)
            next_facts[NEXT_K] = facts[k]
            registers: dict[tuple[int, int, int], str] = {}
            # A pipelined run's activations load at the start of its steps,
            # under its rows' test (``SharePipe.ahead``); another run's at
            # the top of the loop body.
            steps_ahead: list[str] = []
            at = steps_ahead if rows is not None else top
            body_pad = "" if rows is not None else pad + "    "
            for side, (vector, runs) in vector_sides.items():
                _, _, count, decls = sides[side]
                for s in range(n_steps):
                    for g in range(0, per_unit * count, VECTOR):
                        name = f"_early_v{state.early_count}"
                        state.early_count += 1
                        registers[side, s, g] = name
                        offset = runs[s, g].offset_ast
                        first = expr(_substituted(offset, {k: ast.Constant(begin)}))
                        nxt = expr(
                            _substituted(offset, {k: ast.Name(NEXT_K, ast.Load())})
                        )
                        vec = f"{vector.storage}4"
                        before.append(f"{pad}{vec} {name}_next;")
                        before += _vector_load(
                            vector, decls, s, g, f"{name}_next", first, pad
                        )
                        at.append(f"{body_pad}const {vec} {name} = {name}_next;")
                        at += _vector_load(
                            vector, decls, s, g, f"{name}_next", nxt, body_pad
                        )
            state.vector_early[stmt] = registers
            if rows is not None:
                assert share is not None and live_rows is not None
                loop, _, count, _ = sides[1]
                inner = pad + "    "
                chain = _chain_subs(loop, 1, state)
                fetch0, build0 = _pipe_row_build(
                    loop,
                    k,
                    ast.Constant(begin),
                    count,
                    n_steps,
                    rows,
                    facts,
                    tables,
                    elem_type,
                    share,
                    SHARE_PHASE,
                    inner,
                    state,
                    emit_body,
                    expr,
                    subs=chain,
                )
                before += [f"{pad}{{", *_row_thread(share[2], rows, inner)]
                before += [*fetch0, *build0, f"{pad}}}"]
                state.barrier(before, pad)
                fetch, build = _pipe_row_build(
                    loop,
                    k,
                    ast.Name(NEXT_K, ast.Load()),
                    count,
                    n_steps,
                    rows,
                    next_facts,
                    tables,
                    elem_type,
                    share,
                    f"{SHARE_PHASE} ^ 1",
                    "",
                    state,
                    emit_body,
                    expr,
                    ahead_test,
                    subs=chain,
                )
                thread = _row_thread(share[2], rows, inner)
                if not any(line.strip() == thread[0].strip() for line in top):
                    top += thread
                state.share_pipes[stmt] = SharePipe(
                    ahead_test, fetch, build, live_rows, steps_ahead
                )
        if not early:
            continue
        next_tile = ahead_test
        state.early_count += len(early)
        for (ptr, rest, coeff), name in early.items():
            first = rest + Affine.of(int(coeff * begin))
            if simdgroups > 1:
                # The index is an integer at every tile, so ``coeff * step``
                # is one.
                first += Affine.term(SIMDGROUP, int(coeff * step))
            nxt = (
                rest
                + Affine.term(k, 1).scale(coeff)
                + Affine.of(int(coeff * step * simdgroups))
            )
            before.append(
                f"{pad}auto {name}_next = {ptr}[{ast.unparse(render(first))}];"
            )
            top.append(f"{pad}    auto {name} = {name}_next;")
            ahead.append(
                f"{pad}        {name}_next = {ptr}[{ast.unparse(render(nxt))}];"
            )
    if next_tile is not None:
        top += [f"{pad}    if ({next_tile}) {{", *ahead, f"{pad}    }}"]
    return before, top


def _takes_windows(elements: list[ElementBody], state: EmitState) -> bool:
    """Whether a step's elements of a side read packed codes that windows of
    words would take (``bit_windows.code_windows``, which a 16x16 atom's run
    builds for a side none of whose loads issue early)."""
    # The finder adds the facts of the floor terms it resolves, to copies:
    # the elements' own stay as the emission builds them.
    filled = [dict(facts) for _, _, facts in elements]
    codes = [
        find_codes(body, env, facts, state.tensor_types)
        for (body, env, _), facts in zip(elements, filled, strict=True)
    ]
    if not any(codes):
        return False
    merged: dict[str, Fact] = {}
    for facts in filled:
        merged.update(facts)
    return bool(plan_windows(codes, merged, lambda: "_w"))


def _run_split(stmt: ast.For) -> tuple[str, int] | None:
    """A fragment run loop's ``split`` (:func:`fragment_run`): its K loop's
    offset and the SIMD groups that split the loop, None for one."""
    assert isinstance(stmt.iter, ast.Call)
    return ast.literal_eval(stmt.iter.args[5])


def split_runs(body: list[ast.stmt], loop_var: str) -> list[ast.For]:
    """The fragment runs in a K loop's ``body`` that SIMD groups split over
    the loop (``loop_var``): their ``split`` names its offset."""
    runs: list[ast.For] = []
    for stmt in body:
        if isinstance(stmt, ast.For) and call_name(stmt.iter) == FRAG_RUN:
            assert isinstance(stmt.iter, ast.Call)
            split = _run_split(stmt)
            if split is not None and split[0] == loop_var:
                runs.append(stmt)
    return runs


def emit_split_combine(
    runs: list[ast.For], parts: list[str], pad: str, state: EmitState
) -> None:
    """After a K loop the SIMD groups split, add their accumulators (those
    the loop's ``runs`` update) into the first's (``emit_split_adds``): a
    lane's two elements of each 8x8 fragment, or each of its elements of
    the 16x16 atom's accumulator, then refilled with 0."""
    fold_by_gid = {
        state.coop_group[name][0]: name
        for name in state.coop_fold
        if name in state.coop_group
    }
    fragments: list[str] = []
    int_flags: list[bool] = []
    for run in runs:
        assert isinstance(run.iter, ast.Call)
        acc = run.iter.args[0]
        assert isinstance(acc, ast.Name)
        root = state.coop[acc.id]
        if root in state.coop_group:
            root = fold_by_gid.get(state.coop_group[root][0], root)
        rows, cols, _ = _grid(state, root)
        # The 16x16 atom's accumulator is a lane's elements, two per unit.
        held = [f"{root}[{i}]" for i in range((1 + state.nax) * rows * cols)]
        if held[0] not in fragments:
            fragments += held
            int_flags += [frag_acc_type(state, root) == "int"] * len(held)
    if state.nax:
        count = len(fragments)
        state.split_slots = max(
            state.split_slots, (state.split - 1) * count * SIMD_WIDTH
        )
        # Reinterpret the shared float scratch as threadgroup int* for int32
        # accumulators so int bits are never treated as float NaNs under fast
        # math, while keeping emit_split_adds's leading barrier intact.
        emit_split_adds(
            fragments,
            [
                f"{element} = {'0' if is_int else '0.0f'};"
                for element, is_int in zip(fragments, int_flags, strict=True)
            ],
            lambda simdgroup, i: (
                f"reinterpret_cast<threadgroup int*>({SPLIT_BUFFER})"
                f"[({simdgroup} * {count} + {i}) * {SIMD_WIDTH} + {LANE}]"
                if int_flags[i]
                else f"{SPLIT_BUFFER}[({simdgroup} * {count} + {i}) * {SIMD_WIDTH} + {LANE}]"
            ),
            state.split,
            parts,
            pad,
        )
        return
    count = len(fragments)
    lanes = 2 * SIMD_WIDTH
    state.split_slots = max(state.split_slots, (state.split - 1) * count * lanes)

    def slot(simdgroup: str, i: int) -> str:
        f, e = divmod(i, 2)
        return f"{SPLIT_BUFFER}[({simdgroup} * {count} + {f}) * {lanes} + 2 * {LANE} + {e}]"

    emit_split_adds(
        [
            f"{fragment}.thread_elements()[{e}]"
            for fragment in fragments
            for e in range(2)
        ],
        [
            f"{fragment} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
            for fragment in fragments
        ],
        slot,
        state.split,
        parts,
        pad,
    )


def fragment_acc_keywords(
    cg: GenerateAST, group: MppGroup, m: int, n: int, k: int
) -> str:
    """The keywords of a fragment group's ``_helion_mpp_acc``: its grid
    (:func:`fragment_grid`), the SIMD groups splitting its rows and whether
    the plan takes the 16x16 atom (:func:`plan_atom`), and
    ``by_fragment=True`` for a few-row group (``_Operand.few_rows``)."""
    atom = plan_atom(cg)
    if same_int8_operands(group) and not atom.nax:
        why = nax_refusal(cg, current_plan()) or "16x16 NAX atom unavailable"
        raise metal_unsupported(
            f"metal_matmul='fragment' needs the 16x16 NAX atom for int8 operands ({why}); use metal_matmul='mpp'"
        )
    grid = fragment_grid(group, m, n, k, atom)
    plan = current_plan()
    # A few-row group's runs order their MMAs fragment by fragment
    # (:func:`_emit_by_fragment`): the case that order was measured in, and
    # under ``metal_fragment_native_dtype`` on the 8x8 atom for native 16-bit
    # few-row views beside a computed rhs too.  A transposed group whose
    # activation is already a float32 view keeps the step order, though the
    # overlap the order buys doesn't depend on it.
    native_few_rows = (
        not atom.nax
        and plan.native_fragment_dtype
        and transposed(group)
        and group.lhs.view is not None
        and same_16bit_operands(group)
        and _few_rows(group.lhs.view)
    )
    by_fragment = ", by_fragment=True" if group.lhs.few_rows or native_few_rows else ""
    rows, cols, flipped = grid
    return (
        f", fragment={(rows, cols, flipped, plan.row_split, int(atom.nax))!r}"
        f"{by_fragment}"
    )


def plan_fragment_lines(plan: MppPlan, graphs: Graphs) -> None:
    """``fragment_lines.plan_lines``: the plan's row values."""
    # Imported here: fragment_lines builds on this module.
    from .fragment_lines import plan_lines

    plan_lines(plan, graphs)


def plan_fragment_holds(plan: MppPlan, graphs: Graphs) -> None:
    """``fragment_lines.plan_holds``: the element values to compute once."""
    from .fragment_lines import plan_holds

    plan_holds(plan, graphs)


@dataclasses.dataclass(frozen=True)
class FragmentLowering:
    """What :mod:`mpp_matmul` calls to lower a fragment group: the planner's
    row values (``fragment_lines``) and check, the accumulator's keywords,
    the op's codegen and its loops in ``elementize``.
    ``MetalBackend.pre_codegen`` gives it to the planner and ``metal_jit``
    to ``elementize``, so :mod:`mpp_matmul`, which this module builds on,
    doesn't import it.  ``hoist`` is the config's ``metal_fragment_hoist``:
    the planner hoists loop-invariant operands
    (:func:`codegen_fragment_hoist`); ``share`` its
    ``metal_fragment_share`` (:func:`share_operands`)."""

    hoist: bool = False
    #: The config's ``metal_fragment_share``: the planner marks the groups
    #: whose rhs the SIMD groups share (:func:`share_operands`).
    share: bool = False
    #: Whether the planner holds a 16-bit operand that rounds a float32 view
    #: as that view (``mpp_matmul._Operand.narrowed``).  Not for a config
    #: that splits the grid rows (``metal_fragment_row_split``) or shares
    #: an rhs among them (``metal_fragment_share``): a view beside a
    #: computed rhs transposes its group (:func:`transposed`), which moves
    #: the rows the config splits from M to N, so such a config keeps the
    #: operand computed, as it compiled before views were read so.
    narrow: bool = True

    codegen_hoist = staticmethod(codegen_fragment_hoist)
    share_operands = staticmethod(share_operands)
    plan_lines = staticmethod(plan_fragment_lines)
    plan_holds = staticmethod(plan_fragment_holds)
    check_group = staticmethod(check_fragment_group)
    acc_keywords = staticmethod(fragment_acc_keywords)
    codegen_run = staticmethod(codegen_fragment_run)
    atom = staticmethod(plan_atom)
    run = staticmethod(fragment_run)
    run_binds = staticmethod(fragment_run_binds)


FRAGMENT_LOWERING = FragmentLowering()
