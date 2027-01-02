"""Stage TensorMap-unaligned GEMM operands through padded host copies.

The tcgen05 pipeline loads A and B through TMA only when both operands pass
the TensorMap proof (``_tcgen05_tma_tensor_is_aligned``: a 16-byte base, one
unit stride, every other stride a 16-byte multiple). An operand whose rows
are odd-sized fails it -- bf16 rows of ``K = 4097`` are 8194 bytes -- and
``_emit_mma_pipeline`` then keeps the scalar shared-memory producers for both
operands: one load warp copying elements one at a time, which ran a 4097^3
bf16 GEMM in 22 ms on a B200 (cuBLAS 0.87 ms, the Triton backend 0.5 ms, the
TMA pipeline at 4096^3 0.12 ms).

This source-level pass (``Backend.customize_ast``, before type propagation)
rewrites such kernels to re-lay the offending operand out on the host::

    x = torch.constant_pad_nd(x, [0, 63])[..., :4097]

a row-major copy whose row stride is a 128-byte multiple and whose logical
shape is unchanged (the slice bounds the view, so the pad columns are not
read by a kernel that stays inside its operand). The copy is a fresh
allocation at storage offset 0, which the TMA proof accepts
(``_fresh_tensors`` lists ``torch.constant_pad_nd`` as a fresh factory). It
costs one read and one write of the operand per call, against a GEMM that
reads the operand once per output tile column.

That statement is what type propagation and every proof over the host code
read. ``torch.constant_pad_nd`` itself fills the padded rows and then copies
the operand into them through PyTorch's generic strided copy, which computes
every element's offset: 20 + 65 us for a bf16 [768, 197, 197] operand on
GB300 (394-byte rows), ahead of a 23 us GEMM. The generated host function
makes the copy another way (``CuteBackend.finalize_host_statements``), and
each staging statement has one lowering:

* An operand of a 16-bit dtype, or an fp32 one of a tcgen05 GEMM, whose
  rows have a small positive last-axis stride (at most 16 bytes between
  consecutive elements along the inner axis, so each 32-byte L2 sector
  serves at least two elements: strides 1..8 at 16 bits), or run along the
  axis before it (``w.mT``, copied as ``w`` unless it is a large A that no
  tcgen05 program loads, or shares its left operand with a right operand
  stored or copied by rows), with
  offsets that fit Int32 (``_admitted_staged_copy``), is copied
  by a small kernel emitted into the same module
  (``lower_host_staged_copies``): the host allocates the padded rows
  uninitialized and the kernel writes each row once with 16-byte stores,
  23 us there. The pad columns stay unwritten: every reader addresses the
  K-wide slice, whose TensorMap zero-fills the K tail itself.
* Every other operand staged by rows (one whose inner stride is wider than
  those 16 bytes; an fp32 one off tcgen05, which the copy kernel leaves to
  PyTorch; an FP8 or int8 one, whose dtype the copy kernel does not spell)
  is handed to the runtime's copy (``lower_host_staging_copies``), here
  fp32 rows of K = 4097::

      x = _cute_padded_rows(x, 31, (4097, 4097))[..., :4097]

  which returns what ``torch.constant_pad_nd(x, [0, 31])`` returns but for
  its pad columns, which may stay unwritten, and makes it with less work for
  the operand the kernel was bound with: ``torch.cat`` of a contiguous
  operand and a block of zero pad columns that lives across calls is one
  launch of a kernel that walks rows, and ``copy_`` of any other operand is
  one launch too (``helion.runtime.cute.staged_operand``, which also says
  which operands keep the constant pad).
* Of those, an operand whose pad is wider than its rows keeps the statement
  as the pass wrote it: the block of zero columns that the runtime keeps
  would be larger than the operand. So does a copy by columns that the copy
  kernel does not take, and every operand of a binding
  whose code an unversioned AOT bundle may hold: the bundle's standalone
  export takes the constant pad and not the import of the runtime's copy.

The kernel object records how many operands a call copies, whichever
lowering makes the copy (``<kernel>._helion_cute_host_staging_copies``,
``host_metadata.post_kernel_metadata_statements``): each copy runs launches
ahead of the kernel's own (the module's copy kernel, or PyTorch's), which
the autotuner's timers read (``benchmarking.host_staging_copies``).

The statements are the first of the generated host function, so a copy holds
the operand as the call passed it, and the device code reads the copy. An
operand that host code of the kernel may change afterwards through another
name of the same tensor (a second argument, a global, a helper) is therefore
left in place: condition (5) below.

An argument is eligible for staging when it (1) has rank 2 or 3, static
strides and nonempty dimensions, (2) fails the
TensorMap stride rule or -- when a concrete bound argument is available outside
an outer trace or Inductor lowering and its dtype is covered by
``register_persistent_vec_alignment_specializations`` -- starts off a 16-byte
base address (``bound.data_ptr() % 16 != 0``; the pointer-alignment
specialization separates misaligned and aligned bases in the bound-kernel cache
key), (3) is read as a matmul operand -- the bare name or its
tile subscript inside a device loop (``x[tile_m, tile_k]`` or
``x[tile_z.begin, tile_m, tile_k]``) passed to ``torch.addmm`` / ``baddbmm`` /
``matmul`` / ``mm`` / ``bmm``, ``hl.dot`` or ``@`` -- (4) is mentioned nowhere else
except through such device-loop reads and its logical metadata (``size``,
``shape``, ``dtype``, ...): a store, a rebinding, an alias, a view, a host
subscript (``x[0]`` is a view of the copy), a layout query, a ``return`` or
any other call would observe the copy as a different tensor or write into
it instead of the caller's (``_uses_are_benign``), and (5) is distinct from
and proven storage-disjoint from every tensor leaf of every non-benign host
argument and every other non-benign input tensor (with
``register_tensor_alias_specializations`` guarding concrete bindings), and
``host.body`` references no non-benign global tensor or module-attribute
global tensor (since globals sit outside ``env.input_sources``) and makes
no unchecked host calls (callable arguments, global/nested Python helpers,
or methods on non-tensor objects), so the
copy inserted at ``host.body[:0]`` cannot hide host-body writes made through
an alias.

Unconditional staging before type propagation still requires at least
``STAGING_MIN_ELEMENTS`` elements, in the operand or in the one beside it: TMA
loads both operands of a GEMM or neither (``stages_in_pairs``). On GB300 the
bf16 ``x @ w.mT`` of five 50x1002x514 took 46 us with a copy of ``w`` alone and
12 us with copies of both. Two device producers can skip it:
(1) an M-contiguous 16-bit A beside an aligned B at most ``CP_ASYNC_MAX_N``
wide on a 16-byte bound base (the flat one-CTA kernel's epilogue warps copy it
with ``cp.async``, ``_cp_async_lhs_names``), and (2) a K-major 16-bit A beside
an N-major TMA-aligned B admitted by
``tcgen05.operand_prologue.tma_shifted_spec_for_shape`` (misaligned-base or
contiguous odd-K shapes served directly by the boundary-masked ``tma_shifted``
prologue, ``_tma_shifted_lhs_names``). For an ordinary GEMM with an
unaligned row stride or a shifted A with aligned row pitch, the search can
also time the copy and the dot together. ``generate_precopied_gemm`` only
changes a stride if the GEMM reads the copy through a TensorMap. Dynamic shapes are left alone;
``cute_stage_unaligned_operands=False`` disables the pass.
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import math
import types
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._subclasses.fake_tensor import FakeTensor

from ... import exc
from ..ast_extension import ExtendedAST
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..runtime_tensor_guards import _tensor_alias_sources
from ..runtime_tensor_guards import register_tensor_alias_specializations
from ..runtime_tensor_guards import runtime_tensors_have_disjoint_storage
from ..type_info import TensorType
from ..zero_fill_kernels import helper_kernel_names
from ..zero_fill_kernels import stage_copy_kernel_name
from . import mma_support
from ._ast_pass_utils import name_assignment
from .compile_options import compile_options_keyword
from .cp_async_operand import tcgen05_cp_async_a_strided_layout
from .full_slice_matmul import _bound_names
from .full_slice_matmul import _global_value
from .memory_ops import dtype_has_vec_alignment_specialization
from .state import cute_env_state
from .tcgen05.operand_prologue import tma_shifted_spec_for_shape
from .tcgen05_config.knobs import _tcgen05_mma_impl_allowed
from .tcgen05_constants import RAGGED_BATCHED_MIN_BLOCK_N
from .tcgen05_constants import TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...runtime.config import Config
    from ..host_function import HostFunction
    from ..source_location import SourceLocation

# The existing bind-time policy re-lays out inputs before type
# propagation. Keep its threshold for multi-dot, batched and ordered
# schedules: a new prelude can disable their barrier or MMA plans.
# Tunable copies of single GEMMs do not consult this threshold.
STAGING_MIN_ELEMENTS = 1 << 18
# TensorMap bases and outer strides must be 16-byte multiples; a 128-byte
# row stride additionally keeps every 64-element bf16 TMA box row inside one
# 128-byte line (4097^3 bf16 on the pre-existing two-CTA edge family:
# 0.315 ms at 128 vs 0.333 ms at a 32-byte stride) and satisfies the
# packet-alignment facts.
STAGED_ALIGNMENT_BYTES = 128
_TMA_ALIGNMENT_BYTES = 16
# The generated module's name of ``staged_operand.padded_rows``
# (``CuteBackend.library_imports``).
PADDED_ROWS = "_cute_padded_rows"

# (function, positional operand indices, keyword operand names): the two
# MMA operands only, never the accumulator (``addmm``'s ``input``).
_MATMUL_OPERANDS: tuple[tuple[object, tuple[int, ...], tuple[str, ...]], ...] = (
    (torch.addmm, (1, 2), ("mat1", "mat2")),
    (torch.baddbmm, (1, 2), ("batch1", "batch2")),
    (torch.matmul, (0, 1), ("input", "other")),
    (torch.mm, (0, 1), ("input", "mat2")),
    (torch.bmm, (0, 1), ("input", "mat2")),
    (hl.dot, (0, 1), ("mat1", "mat2")),
)
# The accumulator operand of the matmul-family calls that take one: its
# position and keyword.
_MATMUL_ACCUMULATORS: tuple[tuple[object, int, str], ...] = (
    (torch.addmm, 0, "input"),
    (torch.baddbmm, 0, "input"),
    (hl.dot, 2, "acc"),
)
# Tensor attributes the padded copy answers like the original: its logical
# shape and dtype. Layout queries (``stride``, ``is_contiguous``,
# ``storage_offset``, ``data_ptr``) and ``data`` are not among them.
_METADATA_ATTRIBUTES = frozenset(
    {
        "size",
        "shape",
        "dtype",
        "device",
        "ndim",
        "dim",
        "numel",
        "element_size",
        "is_cuda",
    }
)


def _tma_aligned(tensor: torch.Tensor) -> bool:
    """Whether ``tensor``'s static layout passes the TMA rule, whatever its
    size: a 16-byte aligned base, one unit stride, and every other stride a
    multiple of 16 bytes (axes of extent one ignored)."""
    strides = tensor.stride()
    sizes = tensor.size()
    offset = tensor.storage_offset()
    if not all(type(value) is int for value in (*strides, *sizes, offset)):
        return False
    element_size = tensor.element_size()
    if offset * element_size % _TMA_ALIGNMENT_BYTES:
        return False
    unit_strides = 0
    for size, stride in zip(sizes, strides, strict=True):
        if size == 1:
            continue
        if stride == 1:
            unit_strides += 1
        elif stride == 0 or stride * element_size % _TMA_ALIGNMENT_BYTES:
            return False
    return unit_strides == 1


def _bound_base_misaligned(env: CompileEnvironment, tensor: torch.Tensor) -> bool:
    """Whether ``tensor``'s concrete bound argument starts off a 16-byte boundary.

    Skipped for outer-trace bindings (Dynamo / ``make_fx``), Inductor lowering
    bindings (whose example inputs reflect coarse unaligned-buffer tracking
    rather than Dynamo capture's storage offsets, so skipping keeps both binds
    on matching host semantic fingerprints), and tensors whose input source or
    dtype is not keyed by ``register_persistent_vec_alignment_specializations``
    (so the bound-kernel cache key always separates misaligned and aligned
    bases).
    """
    if (
        env._binds_outer_trace_inputs
        or env._binds_inductor_lowering
        or env.tensor_input_source(tensor) is None
        or not dtype_has_vec_alignment_specialization(tensor.dtype)
    ):
        return False
    bound = env.runtime_value_for_tensor(tensor)
    return (
        isinstance(bound, torch.Tensor)
        and not isinstance(bound, FakeTensor)
        and bound.data_ptr() % _TMA_ALIGNMENT_BYTES != 0
    )


def stages_by_default(numel: int) -> bool:
    """Whether an unaligned operand warrants an unconditional copy."""
    return numel >= STAGING_MIN_ELEMENTS


def stages_in_pairs(
    numel: int,
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    tf32: bool,
    alone: bool = True,
    batch: int | None = None,
) -> bool:
    """Whether a small operand of a GEMM is copied beside one of ``numel`` elements.

    TMA loads both operands or neither. In x @ w.mT with x [5, 50, 514] and
    w [5, 1002, 514], neither has whole 16-byte rows. A copy of w alone leaves
    the loops that stage both of them one element at a time:

        for _load_i in range((1024 + 64 - 1) // 64):
            sB_mma[...] = in1[pid_0, _gn, _gk]

    So a large operand, copied or aligned to begin with, takes a small one along
    if the GEMM can run on tcgen05 then (``tcgen05_shape_rejected``, with ``alone``).
    """
    from .tcgen05.search_plan import tcgen05_shape_rejected

    if not stages_by_default(numel) or tcgen05_shape_rejected(
        m, n, k, dtype, tf32=tf32, alone=alone, batch=batch
    ):
        return False
    if tf32:
        return True
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    # A batch of fewer than 32 columns needs whole tiles.
    return (
        batch is None
        or n >= RAGGED_BATCHED_MIN_BLOCK_N
        or not (m % 64 or n % 8 or k % 16)
    )


def _tcgen05_multiplies(dtype: torch.dtype) -> bool:
    """Whether the tcgen05 pipelines multiply matrices of ``dtype`` that TMA loads."""
    if dtype == torch.float32:
        return (
            mma_support.cute_fp32_dot_uses_tf32()
            and mma_support.get_cute_mma_support().tcgen05_tf32
        )
    return (
        dtype in (torch.float16, torch.bfloat16)
        and mma_support.get_cute_mma_support().tcgen05_f16bf16
    )


def _tcgen05_computes(a: torch.Tensor, b: torch.Tensor, *, alone: bool) -> bool:
    """Whether a tcgen05 program computes ``a @ b``, two matrices, if TMA loads both."""
    from .tcgen05.search_plan import tcgen05_shape_rejected

    return (
        # (``w[offsets]`` with a matrix of offsets is an operand, too.)
        a.ndim == b.ndim == 2
        and a.dtype == b.dtype
        and _tcgen05_mma_impl_allowed()
        and _tcgen05_multiplies(a.dtype)
        and not tcgen05_shape_rejected(
            a.size(0),
            b.size(1),
            a.size(1),
            a.dtype,
            tf32=a.dtype == torch.float32,
            alone=alone,
        )
    )


def _pair_is_staged(a: torch.Tensor, b: torch.Tensor, *, alone: bool) -> bool:
    """``stages_in_pairs`` for the GEMM of ``a`` and ``b``."""
    tf32 = a.dtype == torch.float32 and mma_support.cute_fp32_dot_uses_tf32()
    support = mma_support.get_cute_mma_support()
    if not _tcgen05_mma_impl_allowed() or not (
        support.tcgen05_tf32 if tf32 else support.tcgen05_f16bf16
    ):
        # No tcgen05 MMA would load the copy. It would only add a launch.
        return False
    return a.dtype == b.dtype and stages_in_pairs(
        max(a.numel(), b.numel()),
        a.size(-2),
        b.size(-1),
        a.size(-1),
        a.dtype,
        tf32=tf32,
        alone=alone,
        batch=a.size(0) if a.ndim == 3 else None,
    )


def _device_filling_fp32_operands(
    env: CompileEnvironment,
    matmuls: list[list[str | None]],
    tensors: dict[str, torch.Tensor],
    pads: dict[str, int],
) -> set[str]:
    """The operands in ``pads`` of exact fp32 GEMMs whose 16x16 tiles use every SM.

    Their threads load one element at a time, so aligned rows save them nothing.
    On GB300 the untuned 1541x5141x2545 took 34.8 ms with copies of both operands
    and 14.9 ms without. Smaller grids keep the copies: 302x1754x29 took 147 us
    with them and 203 us without.
    """
    if mma_support.cute_fp32_dot_uses_tf32() or mma_support.cute_fp32_dot_uses_3xtf32():
        return set()
    filling: set[str] = set()
    others: set[str] = set()
    for pair in matmuls:
        fp32 = {
            name
            for name in pair
            if name in pads and tensors[name].dtype == torch.float32
        }
        if not fp32:
            continue
        a, b = (
            tensor if tensor is not None and tensor.ndim in (2, 3) else None
            for tensor in (tensors.get(name or "") for name in pair)
        )
        batch = max(
            (t.size(0) for t in (a, b) if t is not None and t.ndim == 3), default=1
        )
        rows = 1 if a is None else -(-a.size(-2) // 16)
        columns = 1 if b is None else -(-b.size(-1) // 16)
        # 960x1001x32 has 120 tiles, so A is copied for 132 SMs and not for 114.
        # A kernel bound for the one must not serve the other.
        cute_env_state(env).stages_by_num_sm = True
        fills = batch * rows * columns >= env.config_spec.num_sm
        (filling if fills else others).update(fp32)
    return filling - others


def _stores_batch_in_both_orders(
    host: HostFunction, tensors: dict[str, torch.Tensor]
) -> bool:
    """Whether the kernel stores a batch of matrices by rows and one by columns.

    The tcgen05 epilogue of a batched GEMM stores its tile in one order. For z and
    z.mT the kernel keeps the other lowerings, which gain nothing from TMA.
    """
    by_rows = {
        tensor.stride(-1) == 1
        for node in ast.walk(ast.Module(body=host.body, type_ignores=[]))
        if isinstance(node, ast.Subscript)
        and isinstance(node.ctx, ast.Store)
        and isinstance(node.value, ast.Name)
        and (tensor := tensors.get(node.value.id)) is not None
        and tensor.ndim == 3
        and min(tensor.size(-1), tensor.size(-2)) > 1
    }
    return len(by_rows) > 1


def _needs_staging(
    tensor: torch.Tensor, *, bound_misaligned: bool = False
) -> int | None:
    """Pad (in elements of the last axis) when ``tensor`` fails the TMA rule.

    Returns None for tensors the TensorMap proof accepts (including a 16-byte
    aligned bound base), whose strides are symbolic, that are not rank 2 or 3,
    that are empty, or that broadcast an axis (a stride-0 axis: the copy would
    materialize every repeat). Axes of extent one carry no addressable stride and are
    ignored, but for the only row of a matrix.
    """
    # GEMM operands: a matrix or a batch of matrices. Rank-4 attention
    # operands go through the flash matcher, which has its own layout rules.
    if tensor.ndim not in (2, 3):
        return None
    strides = tensor.stride()
    sizes = tensor.size()
    offset = tensor.storage_offset()
    if not all(type(value) is int for value in (*strides, *sizes, offset)):
        return None
    if not math.prod(sizes):
        return None
    if any(
        size != 1 and stride == 0 for size, stride in zip(sizes, strides, strict=True)
    ):
        return None
    if not bound_misaligned and _tma_aligned(tensor):
        # (A tensor map has a stride for the row of x[1, 250] as well.)
        if (
            tensor.ndim != 2
            or sizes[0] != 1
            or strides[1] != 1
            or strides[0] * tensor.element_size() % _TMA_ALIGNMENT_BYTES == 0
        ):
            return None
    align_elements = STAGED_ALIGNMENT_BYTES // tensor.element_size()
    # A whole alignment block when the extent is already a multiple: the
    # operand then fails the rule through its layout (a misaligned base or a
    # non-unit inner stride), and a zero pad would clone that layout.
    return (-sizes[-1]) % align_elements or align_elements


def _plain_tile_subscript(node: ast.Subscript) -> bool:
    """A tile read with plain names, including a scalar batch plane.
    Grouped, row-union, attention and full-slice lowerings use offset
    arithmetic, slices and ``hl.load`` with their own operand protocols."""
    indices = (
        list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
    )
    # Inductor uses a[z.begin, m, k] for batched addmm. The staged view
    # has the same logical shape, so z.begin selects the same plane.
    if (
        len(indices) == 3
        and isinstance(batch := indices[0], ast.Attribute)
        and batch.attr == "begin"
        and isinstance(batch.value, ast.Name)
    ):
        indices = indices[1:]
    return all(isinstance(index, ast.Name) for index in indices)


def _matmul_operands(
    call: ast.Call, host: HostFunction, local_names: set[str]
) -> list[ast.AST]:
    """The MMA operand expressions of a matmul-family call (else empty), in
    operand order (A, then B) whether passed by position or by keyword
    (``torch.addmm(input=acc, mat2=b, mat1=a)`` reads ``a`` as A)."""
    callee = _global_value(call.func, host, local_names)
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    for function, positions, keyword_names in _MATMUL_OPERANDS:
        if callee is function:
            operands = (
                call.args[position] if position < len(call.args) else keywords.get(name)
                for position, name in zip(positions, keyword_names, strict=True)
            )
            return [operand for operand in operands if operand is not None]
    return []


def _tile_read_aliases(module: ast.Module) -> dict[str, str]:
    """Names bound exactly once to a plain tile read of another name
    (``x_tile = x[tile_m, tile_k]``), mapped to that name."""
    aliases: dict[str, str | None] = {}
    for node in ast.walk(module):
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            continue
        target = node.targets[0].id
        root = None
        if (
            isinstance(node.value, ast.Subscript)
            and _plain_tile_subscript(node.value)
            and isinstance(node.value.value, ast.Name)
        ):
            root = node.value.value.id
        aliases[target] = None if target in aliases else root
    return {name: root for name, root in aliases.items() if root is not None}


def _root_name(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """The argument a matmul operand reads: a name, its plain tile subscript,
    or a name bound once to such a subscript."""
    if isinstance(node, ast.Subscript) and _plain_tile_subscript(node):
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return aliases.get(node.id, node.id)


def _matmul_operand_roots(
    host: HostFunction, local_names: set[str]
) -> list[list[str | None]]:
    """The arguments each matmul of the kernel reads as its operands, in
    operand order (``None`` for an operand that is not a plain read)."""
    module = ast.Module(body=host.body, type_ignores=[])
    aliases = _tile_read_aliases(module)
    matmuls: list[list[str | None]] = []
    for node in ast.walk(module):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            operands: list[ast.AST] = [node.left, node.right]
        elif isinstance(node, ast.Call):
            operands = _matmul_operands(node, host, local_names)
            if not operands:
                continue
        else:
            continue
        matmuls.append([_root_name(operand, aliases) for operand in operands])
    return matmuls


def _transposed_operands(
    host: HostFunction, local_names: set[str], tensors: dict[str, torch.Tensor]
) -> tuple[str | None, str | None]:
    """The arguments that the only product of a kernel reads transposed, as its left and
    as its right operand: ``x`` of ``x[k, m].T @ w[k, n]``, and ``w`` of
    ``x[m, k] @ w[n, k].T``, which has its rows along K as the weight of a ``Linear``."""
    module = ast.Module(body=host.body, type_ignores=[])
    aliases = _tile_read_aliases(module)
    products: list[list[ast.AST]] = []
    for node in ast.walk(module):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            products.append([node.left, node.right])
        elif isinstance(node, ast.Call) and (
            operands := _matmul_operands(node, host, local_names)
        ):
            products.append(operands)

    def transposed(operand: ast.AST) -> str | None:
        if not (isinstance(operand, ast.Attribute) and operand.attr in ("T", "mT")):
            return None
        tile = operand.value
        if not (
            isinstance(tile, ast.Subscript)
            or (isinstance(tile, ast.Name) and tile.id in aliases)
        ):
            return None
        name = _root_name(tile, aliases)
        if (
            name not in tensors
            or tensors[name].ndim != 2
            or tensors[name].stride(1) != 1
        ):
            return None
        return name

    if len(products) != 1 or len(products[0]) != 2:
        return None, None
    left, right = products[0]
    return transposed(left), transposed(right)


def _matmul_operand_names(matmuls: list[list[str | None]]) -> set[str]:
    """Argument names read as a matmul operand somewhere in the kernel (of
    ``_matmul_operand_roots``)."""
    return {root for roots in matmuls for root in roots if root is not None}


def _device_loop_nodes(
    module: ast.Module, host: HostFunction, local_names: set[str]
) -> set[int]:
    """ids of the nodes inside ``for ... in hl.tile(...)`` / ``hl.grid(...)``
    loops: the code that runs on the device, where a tile subscript is a
    load and not a view."""
    inside: set[int] = set()
    for node in ast.walk(module):
        if (
            isinstance(node, ast.For)
            and isinstance(node.iter, ast.Call)
            and _global_value(node.iter.func, host, local_names) in (hl.tile, hl.grid)
        ):
            for statement in node.body:
                inside.update(id(child) for child in ast.walk(statement))
    return inside


def _has_plain_loops(host: HostFunction, local_names: set[str]) -> bool:
    """``CuteTcgen05Config.plain_loops`` of the source: whether every device loop starts at
    0 in steps of one, and none has an ``if``."""
    from ..device_ir import _root_loop_has_canonical_task_origin

    module = ast.Module(body=host.body, type_ignores=[])
    inside = _device_loop_nodes(module, host, local_names)
    for node in ast.walk(module):
        if isinstance(node, ast.If) and id(node) in inside:
            return False
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            func, target = node.iter.func, node.target
            loop = _global_value(func, host, local_names)
            if (
                loop in (hl.tile, hl.grid)
                # A ``range`` of the device is a grid. (One ahead of it is the host's.)
                or id(node) in inside
                and (
                    loop is range
                    or isinstance(func, ast.Name)
                    and func.id == "range"
                    and loop is None
                )
            ) and not _root_loop_has_canonical_task_origin(
                node.iter,
                len(target.elts) if isinstance(target, (ast.List, ast.Tuple)) else 1,
                supports_step=loop is not hl.tile,
            ):
                return False
    return True


def _uses_are_benign(
    host: HostFunction, name: str, local_names: set[str], *, single_read: bool = False
) -> bool:
    """Whether every mention of the argument ``name`` reads it in a form the
    padded copy answers like the original.

    Allowed: a plain tile subscript read inside a device loop, a metadata
    attribute (``_METADATA_ATTRIBUTES``), and the bare name as an MMA
    operand (``@`` or a ``_MATMUL_OPERANDS`` call). Everything else -- a
    store or augmented assignment, a rebinding, an alias of any form
    (``s = a.detach()``, tuple unpacking, an annotated assignment), a view,
    a host subscript (``row = a[0]`` is a view of the copy), a layout
    query, a ``return``, or the name passed to any other call -- keeps the
    argument unstaged: the copy would then be observed as a different
    tensor, or a write into it would never reach the caller. With
    ``single_read``, only the GEMM may read its data. Logical metadata
    such as ``x.shape`` is unchanged and does not count as a read.
    """
    module = ast.Module(body=host.body, type_ignores=[])
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(module):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    device_nodes = _device_loop_nodes(module, host, local_names)
    reads = 0
    for node in ast.walk(module):
        if not (isinstance(node, ast.Name) and node.id == name):
            continue
        if not isinstance(node.ctx, ast.Load):
            return False
        parent = parents.get(id(node))
        if (
            isinstance(parent, ast.Attribute)
            and parent.value is node
            and parent.attr in _METADATA_ATTRIBUTES
        ):
            continue
        reads += 1
        if single_read and reads > 1:
            return False
        if isinstance(parent, ast.Subscript) and parent.value is node:
            if (
                isinstance(parent.ctx, ast.Load)
                and id(parent) in device_nodes
                and _plain_tile_subscript(parent)
            ):
                continue
            return False
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.MatMult):
            continue
        call = parent
        if isinstance(parent, ast.keyword):
            call = parents.get(id(parent))
        if isinstance(call, ast.Call) and any(
            operand is node for operand in _matmul_operands(call, host, local_names)
        ):
            continue
        return False
    return True


# A narrow GEMM reads A once per tile column; up to two 128-wide columns the
# padded copy (one more read and one write of A) costs more than the
# ``cp.async`` producer's slower loads (``cp_async_operand``).
CP_ASYNC_MAX_N = 256


def _fixes_a_tile_block_size(host: HostFunction, *, precopy: bool) -> bool:
    """Does a tile axis lack a configurable block size?"""
    local_names = _bound_names(host)
    module = ast.Module(body=host.body, type_ignores=[])
    registered: set[str] = set()
    if precopy:
        # In `bm = hl.register_block_size(m); hl.tile(m, block_size=bm)`
        # the copy and direct-load candidates share a configurable tile.
        # The cp.async and shifted-TMA proofs still need the implicit
        # tile order, which named registrations can change.
        writes = _assigned_name_counts(host, module)
        for stmt in host.body:
            if (binding := name_assignment(stmt)) is None:
                continue
            name, value = binding
            if (
                writes[name] == 1
                and isinstance(value, ast.Call)
                and _global_value(value.func, host, local_names)
                is hl.register_block_size
            ):
                registered.add(name)
    for node in ast.walk(module):
        if not (
            isinstance(node, ast.Call)
            and _global_value(node.func, host, local_names) is hl.tile
        ):
            continue
        sizes = [kw.value for kw in node.keywords if kw.arg == "block_size"]
        sizes += node.args[2:3]
        for size in sizes:
            entries = size.elts if isinstance(size, (ast.List, ast.Tuple)) else [size]
            if any(
                not (isinstance(entry, ast.Constant) and entry.value is None)
                and not (isinstance(entry, ast.Name) and entry.id in registered)
                for entry in entries
            ):
                return True
    return False


def _matmuls_are_zero_seeded_mmas(host: HostFunction) -> bool:
    """Whether every matmul has the form of an MMA the ``cp.async``
    producer's proof (``cute_mma.host_function_cp_async_a_layouts``)
    decodes: a ``torch.addmm``, ``torch.baddbmm`` or ``hl.dot(..., acc=)``
    (``@``, ``torch.mm``, ``torch.matmul`` and an ``hl.dot`` without an
    accumulator take no tcgen05 MMA) whose accumulator is a name bound only
    to ``hl.zeros`` or to a matmul-family call (its loop-carried update),
    not a seeded one (``acc = residual[tile_m, tile_n].to(torch.float32)``).
    Any other matmul keeps its A on the staged copy. A syntactic check: a K
    loop that also stores A elsewhere passes it yet leaves the kernel off
    tcgen05, where A is read through scalar loads either way."""
    local_names = _bound_names(host)
    module = ast.Module(body=host.body, type_ignores=[])
    accumulators: set[str] = set()
    for node in ast.walk(module):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            return False
        if not isinstance(node, ast.Call):
            continue
        callee = _global_value(node.func, host, local_names)
        if callee in (torch.matmul, torch.mm, torch.bmm):
            return False
        for function, position, keyword in _MATMUL_ACCUMULATORS:
            if callee is not function:
                continue
            accumulator = (
                node.args[position]
                if position < len(node.args)
                else next((kw.value for kw in node.keywords if kw.arg == keyword), None)
            )
            if accumulator is None:
                # ``hl.dot`` without ``acc=`` (its product added outside)
                # decodes to no MMA
                if function is hl.dot:
                    return False
                continue
            if not isinstance(accumulator, ast.Name):
                return False
            accumulators.add(accumulator.id)
    starts = {hl.zeros, *(function for function, _, _ in _MATMUL_OPERANDS)}
    for node in ast.walk(module):
        if isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name) and node.target.id in accumulators:
                return False
            continue
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(
            isinstance(target, ast.Name) and target.id in accumulators
            for target in targets
        ) and not (
            isinstance(node.value, ast.Call)
            and _global_value(node.value.func, host, local_names) in starts
        ):
            return False
    return True


def _uses_a_dot_itself(host: HostFunction, local_names: set[str]) -> bool:
    """Whether the kernel has the product of an ``hl.dot`` without an accumulator, to add
    it or for anything else. No tcgen05 program takes such a kernel, where the dot of a
    plain product has got an accumulator before (``plain_products``)."""

    def accumulates(call: ast.Call) -> bool:
        # (``*args`` and ``**options`` may hold one.)
        given = [
            *(arg for arg in call.args[:2] if isinstance(arg, ast.Starred)),
            *call.args[2:3],
            *(k.value for k in call.keywords if k.arg in ("acc", None)),
        ]
        return any(
            not (isinstance(acc, ast.Constant) and acc.value is None) for acc in given
        )

    return any(
        isinstance(node, ast.Call)
        and _global_value(node.func, host, local_names) is hl.dot
        and not accumulates(node)
        for node in ast.walk(ast.Module(body=host.body, type_ignores=[]))
    )


def _uses_a_matmul_itself(host: HostFunction, local_names: set[str]) -> bool:
    """Whether the kernel has an ``x @ y``, or a call that returns one, to add it or for
    anything else. No tcgen05 program takes it, as with the dots of ``_uses_a_dot_itself``."""
    return any(
        isinstance(node.op, ast.MatMult)
        if isinstance(node, ast.BinOp)
        else isinstance(node, ast.Call)
        and any(
            _global_value(node.func, host, local_names) is function
            for function in (torch.matmul, torch.mm, torch.bmm)
        )
        for node in ast.walk(ast.Module(body=host.body, type_ignores=[]))
    )


def _cp_async_lhs_names(
    env: CompileEnvironment,
    host: HostFunction,
    matmuls: list[list[str | None]],
    tensors: dict[str, torch.Tensor],
    pads: dict[str, int],
) -> set[str]:
    """Unaligned A operands the tcgen05 kernel copies with ``cp.async``.

    The first operand of the kernel's only matmul (the default's gate,
    ``host_function_cp_async_a_layouts``, proves every MMA) when its layout
    is one the flat one-CTA kernel's epilogue-warp producer serves
    (``tcgen05_cp_async_a_strided_layout``) on a 16-byte aligned base: the
    bound argument's pointer, whose residue the kernel's cache key records
    (``register_persistent_vec_alignment_specializations``) and codegen
    re-proves (``tcgen05_cp_async_a_operand_layout``); the fake tensor's
    storage offset is always zero. Beside a B operand that needs no staging
    and is at most ``CP_ASYNC_MAX_N`` wide:
    staging copies all of A, which a narrow
    GEMM reads only once or twice. A batched GEMM (A and B both rank 3)
    qualifies the same way: bf16 ``bmm(a, b)`` with ``a`` [768, 196, 196]
    strides (38464, 1, 196) (392-byte K rows) beside ``b`` [768, 196, 64]
    copied A through PyTorch fill and copy kernels (20 + 97 us on GB300)
    ahead of a 22 us GEMM. The producer runs whole tiles or the
    flat-edge TMA path (``cute_flat_edge_tma``); without that path A is
    staged.
    """
    pair = _plain_unaligned_lhs_pair(host, matmuls, tensors, pads)
    if pair is None:
        return set()
    lhs, lhs_tensor, rhs_tensor = pair
    bound = env.runtime_value_for_tensor(lhs_tensor)
    if (
        env.settings.cute_flat_edge_tma
        # a GEMM, or a batched one over matrices of A and B alike
        and rhs_tensor.ndim == lhs_tensor.ndim
        and isinstance(rhs_tensor.size(-1), int)
        and rhs_tensor.size(-1) <= CP_ASYNC_MAX_N
        and isinstance(bound, torch.Tensor)
        # a FakeTensor bind (Dynamo's output-spec capture) proves no pointer
        and not isinstance(bound, FakeTensor)
        and bound.data_ptr() % 16 == 0
        and tcgen05_cp_async_a_strided_layout(lhs_tensor) is not None
    ):
        return {lhs}
    return set()


def _tunable_mma(
    host: HostFunction, matmuls: list[list[str | None]], *, precopy: bool = False
) -> bool:
    """One zero-seeded tcgen05 MMA with tunable tile sizes.

    A device without tcgen05 or a forced universal MMA keeps its
    original layout policy. A fixed tile can leave its axis out of
    the config, so the search cannot reconstruct the launch geometry.
    """
    return (
        len(matmuls) == 1
        and len(matmuls[0]) == 2
        and mma_support.get_cute_mma_support().tcgen05_f16bf16
        and _tcgen05_mma_impl_allowed()
        and not _fixes_a_tile_block_size(host, precopy=precopy)
        and _matmuls_are_zero_seeded_mmas(host)
    )


def _single_gemm_launch(
    host: HostFunction, local_names: set[str], operands: set[str]
) -> bool:
    """Only defer copies for a launch that owns its operand reads.

    A side reduction such as ss += sum(xk * xk) also consumes the
    xk = x[m, k] load. It needs the layout before planning. Additional
    roots and explicit PDL markers also own their launch protocol.
    """
    module = ast.Module(body=host.body, type_ignores=[])
    device = _device_loop_nodes(module, host, local_names)
    aliases = {
        name for name, root in _tile_read_aliases(module).items() if root in operands
    }
    seen: set[str] = set()
    roots = 0
    for node in ast.walk(module):
        if isinstance(node, ast.For) and id(node) not in device:
            roots += 1
        elif isinstance(node, ast.Call):
            op = _global_value(node.func, host, local_names)
            if op is hl.pdl_wait or op is hl.pdl_launch_dependents:
                return False
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in aliases:
                if node.id in seen:
                    return False
                seen.add(node.id)
    return roots == 1


def _plain_unaligned_lhs_pair(
    host: HostFunction,
    matmuls: list[list[str | None]],
    tensors: dict[str, torch.Tensor],
    pads: dict[str, int],
) -> tuple[str, torch.Tensor, torch.Tensor] | None:
    """Shared guard for unaligned-A tcgen05 producers (``cp_async`` and
    ``tma_shifted``): one zero-seeded matmul whose LHS needs staging beside a
    TMA-aligned RHS."""
    if not _tunable_mma(host, matmuls):
        return None
    lhs, rhs = matmuls[0]
    if (
        lhs is None
        or lhs not in pads
        or rhs is None
        or rhs not in tensors
        or not _tma_aligned(tensors[rhs])
    ):
        return None
    return lhs, tensors[lhs], tensors[rhs]


def _assigned_name_counts(host: HostFunction, module: ast.AST) -> dict[str, int]:
    """Count every binding write to each name across ``host``: parameter
    bindings in the signature count as one write, and every ``ast.Name`` in
    ``ast.Store`` context anywhere in ``module`` (``Assign``, ``AnnAssign``,
    ``AugAssign``, ``For``, ``With``, ``NamedExpr``, unpacking targets) adds
    one (subscript mutations leave the base name in ``ast.Load``)."""
    counts: dict[str, int] = dict.fromkeys(host.params.arguments, 1)
    for node in ast.walk(module):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            counts[node.id] = counts.get(node.id, 0) + 1
    return counts


def _is_tensor_dim_expr(expr: ast.expr, tensor_name: str, dim: int) -> bool:
    """Whether ``expr`` is ``tensor_name.size(dim)`` or ``tensor_name.shape[dim]``."""
    if (
        isinstance(expr, ast.Call)
        and len(expr.args) == 1
        and isinstance(expr.args[0], ast.Constant)
        and expr.args[0].value == dim
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "size"
        and isinstance(expr.func.value, ast.Name)
        and expr.func.value.id == tensor_name
    ):
        return True
    return (
        isinstance(expr, ast.Subscript)
        and isinstance(expr.slice, ast.Constant)
        and expr.slice.value == dim
        and isinstance(expr.value, ast.Attribute)
        and expr.value.attr == "shape"
        and isinstance(expr.value.value, ast.Name)
        and expr.value.value.id == tensor_name
    )


def _dim_aliases(
    stmts: list[ast.stmt],
    tensor_name: str,
    dim: int,
    write_counts: dict[str, int],
) -> set[str]:
    """Single-assignment top-level local variable names bound before the output
    allocation to ``tensor_name.size()[dim]``, ``tensor_name.shape[dim]``, or
    ``tensor_name.size(dim)`` (never a parameter and never reassigned anywhere
    in ``host.body``)."""
    names: set[str] = set()
    for stmt in stmts:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        val = stmt.value
        # ``m, k = x.size()`` or ``m, k = x.shape``
        if isinstance(target, (ast.Tuple, ast.List)) and dim < len(target.elts):
            elt = target.elts[dim]
            if not isinstance(elt, ast.Name) or write_counts.get(elt.id, 0) != 1:
                continue
            is_size_call = (
                isinstance(val, ast.Call)
                and not val.args
                and isinstance(val.func, ast.Attribute)
                and val.func.attr == "size"
                and isinstance(val.func.value, ast.Name)
                and val.func.value.id == tensor_name
            )
            is_shape_attr = (
                isinstance(val, ast.Attribute)
                and val.attr == "shape"
                and isinstance(val.value, ast.Name)
                and val.value.id == tensor_name
            )
            if is_size_call or is_shape_attr:
                names.add(elt.id)
        # ``m = x.size(0)`` or ``m = x.shape[0]``
        elif (
            isinstance(target, ast.Name)
            and write_counts.get(target.id, 0) == 1
            and _is_tensor_dim_expr(val, tensor_name, dim)
        ):
            names.add(target.id)
    return names


def _matches_tensor_dim(
    expr: ast.expr,
    tensor_name: str,
    dim: int,
    expected_int: int,
    aliases: set[str],
) -> bool:
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value == expected_int
    if isinstance(expr, ast.Name):
        return expr.id in aliases
    return _is_tensor_dim_expr(expr, tensor_name, dim)


def _has_plain_16bit_tma_gemm_store(
    host: HostFunction,
    lhs_name: str,
    rhs_name: str,
    m_size: int,
    n_size: int,
) -> bool:
    """Whether ``host`` has exactly one subscript store, writing a zero-seeded
    accumulator (or ``acc.to(...)``) directly into a freshly allocated
    contiguous 2-D 16-bit ``torch.empty([M, N], ...)`` destination — matching
    ``tma_shifted`` row-group's ``plain_row_major_tma_output`` predicate."""
    local_names = _bound_names(host)
    module = ast.Module(body=host.body, type_ignores=[])
    write_counts = _assigned_name_counts(host, module)
    accumulators: set[str] = set()
    for node in ast.walk(module):
        if not isinstance(node, ast.Call):
            continue
        callee = _global_value(node.func, host, local_names)
        for function, position, keyword in _MATMUL_ACCUMULATORS:
            if callee is not function:
                continue
            acc_arg = (
                node.args[position]
                if position < len(node.args)
                else next((kw.value for kw in node.keywords if kw.arg == keyword), None)
            )
            if isinstance(acc_arg, ast.Name):
                accumulators.add(acc_arg.id)
    stores: list[ast.Assign] = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Subscript)
    ]
    if len(stores) != 1:
        return False
    store_sub = stores[0].targets[0]
    assert isinstance(store_sub, ast.Subscript)
    if not isinstance(store_sub.value, ast.Name):
        return False
    out_name = store_sub.value.id
    val = stores[0].value
    if (
        isinstance(val, ast.Call)
        and isinstance(val.func, ast.Attribute)
        and val.func.attr == "to"
        and isinstance(val.func.value, ast.Name)
    ):
        val = val.func.value
    if not (isinstance(val, ast.Name) and val.id in accumulators):
        return False

    # Prove ``out_name`` is bound exactly once in the entire host body (no
    # AnnAssign, AugAssign, nested-block reassignment, or NamedExpr) to a
    # top-level contiguous 2-D 16-bit ``torch.empty([M, N], dtype=...)``.
    if write_counts.get(out_name, 0) != 1:
        return False
    out_defs = [
        (idx, stmt.value)
        for idx, stmt in enumerate(host.body)
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == out_name
    ]
    if len(out_defs) != 1 or not isinstance(out_defs[0][1], ast.Call):
        return False
    alloc_idx, alloc = out_defs[0]
    if not isinstance(alloc, ast.Call):
        return False
    if _global_value(alloc.func, host, local_names) is not torch.empty:
        return False
    if len(alloc.args) == 1 and isinstance(alloc.args[0], (ast.List, ast.Tuple)):
        shape_elts = alloc.args[0].elts
    elif len(alloc.args) == 2:
        shape_elts = list(alloc.args)
    else:
        return False
    if len(shape_elts) != 2:
        return False
    preceding = host.body[:alloc_idx]
    m_aliases = _dim_aliases(preceding, lhs_name, 0, write_counts)
    n_aliases = _dim_aliases(preceding, rhs_name, 1, write_counts)
    if not (
        _matches_tensor_dim(shape_elts[0], lhs_name, 0, m_size, m_aliases)
        and _matches_tensor_dim(shape_elts[1], rhs_name, 1, n_size, n_aliases)
    ):
        return False
    dtype_kw = next((kw.value for kw in alloc.keywords if kw.arg == "dtype"), None)
    if dtype_kw is None:
        return False
    is_16bit_attr = (
        isinstance(dtype_kw, ast.Attribute)
        and dtype_kw.attr == "dtype"
        and isinstance(dtype_kw.value, ast.Name)
        and dtype_kw.value.id in (lhs_name, rhs_name)
    )
    if is_16bit_attr:
        return True
    resolved_dt = _global_value(dtype_kw, host, local_names)
    return resolved_dt in (torch.bfloat16, torch.float16)


def _tma_shifted_lhs_names(
    env: CompileEnvironment,
    host: HostFunction,
    matmuls: list[list[str | None]],
    tensors: dict[str, torch.Tensor],
    pads: dict[str, int],
) -> set[str]:
    """2-D K-major 16-bit A operands handled directly in hardware by the
    ``tcgen05`` IEEE-754-exact ``tma_shifted`` producer (zero DRAM staging
    copy, full TMA speed, boundary-masked ``inf``/``NaN`` safe), gated by
    :func:`tma_shifted_spec_for_shape` so host staging and device matching stay
    in lockstep."""
    if (
        env._binds_outer_trace_inputs
        or env._binds_inductor_lowering
        or env.inputs_are_graph_buffers
    ):
        return set()
    pair = _plain_unaligned_lhs_pair(host, matmuls, tensors, pads)
    if pair is None or len(tensors) != 2 or len(host.params.arguments) != 2:
        return set()
    lhs, lhs_tensor, rhs_tensor = pair
    rhs = matmuls[0][1]
    assert rhs is not None
    bound = env.runtime_value_for_tensor(lhs_tensor)
    rhs_bound = env.runtime_value_for_tensor(rhs_tensor)
    if not (
        isinstance(bound, torch.Tensor)
        and not isinstance(bound, FakeTensor)
        and isinstance(rhs_bound, torch.Tensor)
        and not isinstance(rhs_bound, FakeTensor)
        and rhs_bound.data_ptr() % 16 == 0
        and lhs_tensor.ndim == 2
        and rhs_tensor.ndim == 2
        and lhs_tensor.dtype in (torch.bfloat16, torch.float16)
        and lhs_tensor.dtype is rhs_tensor.dtype
        and lhs_tensor.stride(1) == 1
        and rhs_tensor.stride(1) == 1
        and type(lhs_tensor.stride(0)) is int
        and type(rhs_tensor.stride(0)) is int
        and type(lhs_tensor.size(0)) is int
        and type(lhs_tensor.size(1)) is int
        and type(rhs_tensor.size(1)) is int
        and (int(rhs_tensor.stride(0)) * 2) % 16 == 0
    ):
        return set()
    m_size = int(lhs_tensor.size(0))
    k_size = int(lhs_tensor.size(1))
    n_size = int(rhs_tensor.size(1))
    ptr_mod16 = bound.data_ptr() % 16
    if bound.storage_offset() * bound.element_size() < ptr_mod16:
        return set()
    s0 = int(lhs_tensor.stride(0))
    plain_output = ptr_mod16 == 0 and _has_plain_16bit_tma_gemm_store(
        host, lhs, rhs, m_size, n_size
    )
    if (
        tma_shifted_spec_for_shape(
            m_size,
            n_size,
            k_size,
            stride0=s0,
            base_ptr_mod16=ptr_mod16,
            plain_row_major_tma_output=plain_output,
        )
        is not None
    ):
        return {lhs}
    return set()


def _collect_tensor_leaves(
    value: object,
    out: list[torch.Tensor],
    visited: set[int] | None = None,
) -> None:
    """Collect every ``torch.Tensor`` leaf nested inside a host value."""
    if isinstance(value, torch.Tensor):
        out.append(value)
        return
    if visited is None:
        visited = set()
    obj_id = id(value)
    if obj_id in visited:
        return
    visited.add(obj_id)
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            _collect_tensor_leaves(item, out, visited)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_tensor_leaves(item, out, visited)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            _collect_tensor_leaves(getattr(value, field.name), out, visited)


_SAFE_HOST_BUILTINS = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "divmod",
        "enumerate",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "max",
        "min",
        "pow",
        "range",
        "round",
        "set",
        "sorted",
        "sum",
        "tuple",
        "zip",
    }
)


def _is_tensor_only_container(value: object, visited: set[int] | None = None) -> bool:
    """Whether ``value`` is a ``torch.Tensor``, safe scalar/metadata value
    (including symbolic scalars, ``torch.dtype``, ``torch.device``), or a
    container whose leaves are all such values (no callables or opaque objects)."""
    if isinstance(
        value,
        (
            torch.Tensor,
            int,
            float,
            bool,
            str,
            bytes,
            type(None),
            torch.SymInt,
            torch.SymFloat,
            torch.SymBool,
            torch.dtype,
            torch.device,
        ),
    ):
        return True
    if visited is None:
        visited = set()
    obj_id = id(value)
    if obj_id in visited:
        return False
    visited.add(obj_id)
    if isinstance(value, (list, tuple, set, frozenset)):
        return all(_is_tensor_only_container(item, visited) for item in value)
    if isinstance(value, dict):
        return all(_is_tensor_only_container(item, visited) for item in value.values())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return all(
            _is_tensor_only_container(getattr(value, f.name), visited)
            for f in dataclasses.fields(value)
        )
    return False


def _is_known_safe_module(value: object) -> bool:
    return isinstance(value, types.ModuleType) and value.__name__.split(".", 1)[0] in (
        "torch",
        "helion",
        "math",
    )


_SAFE_HOST_BUILTIN_IDS = frozenset(
    id(getattr(builtins, name))
    for name in _SAFE_HOST_BUILTINS
    if hasattr(builtins, name)
)


def _is_safe_module_name(value: object) -> bool:
    mod = getattr(value, "__module__", None)
    return isinstance(mod, str) and mod.split(".", 1)[0] in (
        "torch",
        "helion",
        "math",
    )


def _is_pure_host_data(value: object, visited: set[int] | None = None) -> bool:
    """Whether ``value`` is pure non-tensor, non-callable data (primitives,
    ``torch.dtype``, ``torch.device``, or containers thereof) with cycle guard."""
    if isinstance(
        value, (int, float, bool, str, bytes, type(None), torch.dtype, torch.device)
    ):
        return True
    if visited is None:
        visited = set()
    obj_id = id(value)
    if obj_id in visited:
        return False
    visited.add(obj_id)
    if isinstance(value, (list, tuple, set, frozenset)):
        return all(_is_pure_host_data(item, visited) for item in value)
    if isinstance(value, dict):
        return all(
            _is_pure_host_data(k, visited) and _is_pure_host_data(v, visited)
            for k, v in value.items()
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return all(
            _is_pure_host_data(getattr(value, f.name), visited)
            for f in dataclasses.fields(value)
        )
    return False


def _has_unchecked_host_call(host: HostFunction, local_names: set[str]) -> bool:
    """Whether ``host.body`` outside device loops can execute an unchecked
    callable or read an opaque/callable object into host code.

    By induction over host statements outside ``hl.tile``/``hl.grid`` device
    loops: if no local function/lambda/class is defined, every loaded parameter
    holds only tensors or primitives (``_is_tensor_only_container``, covered by
    the alias proof), and every loaded global resolves to a safe builtin, a
    ``torch``/``helion``/``math`` module/callable, or pure data
    (``_is_pure_host_data``), then no unchecked callable or opaque object can
    enter any local variable, container slot, or call argument before the GEMM.

    Calls inside ``hl.tile``/``hl.grid`` device loops are skipped: device-loop
    epilogue callables run per tile, where writing to a staged input operand
    would already race with sibling tiles' reads.
    """
    module = ast.Module(body=host.body, type_ignores=[])
    device_nodes = _device_loop_nodes(module, host, local_names)
    for node in ast.walk(module):
        if id(node) in device_nodes:
            continue
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            return True
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in host.params.arguments:
                if not _is_tensor_only_container(host.params.arguments[node.id]):
                    return True
                continue
            if node.id in local_names:
                continue
            if node.id not in host.fn.__globals__:
                if node.id in _SAFE_HOST_BUILTINS:
                    continue
                bval = getattr(builtins, node.id, None)
                if bval is not None and _is_pure_host_data(bval):
                    continue
                return True
            val = host.fn.__globals__[node.id]
            if (
                id(val) in _SAFE_HOST_BUILTIN_IDS
                or _is_known_safe_module(val)
                or _is_safe_module_name(val)
                or _is_pure_host_data(val)
            ):
                continue
            return True
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id in local_names:
                    return True
                val = _global_value(func, host, local_names)
                if not (
                    (val is None and func.id in _SAFE_HOST_BUILTINS)
                    or id(val) in _SAFE_HOST_BUILTIN_IDS
                    or _is_safe_module_name(val)
                ):
                    return True
            elif not isinstance(func, ast.Attribute):
                return True
    return False


def _has_non_benign_global_tensor(host: HostFunction, local_names: set[str]) -> bool:
    """Whether ``host.body`` references a global tensor (bare name or module
    attribute chain) that could alias and mutate a staged operand.

    Globals sit outside ``env.input_sources`` (so the bind cache cannot guard
    them across calls). A bare global tensor is allowed only when all of its
    uses are benign (``_uses_are_benign``; a read through a non-plain subscript
    also declines conservatively); any module-attribute chain resolving to a
    tensor (or a container holding one) declines conservatively.
    """
    seen_bare: set[str] = set()
    for stmt in host.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name):
                if node.id in local_names or node.id in seen_bare:
                    continue
                seen_bare.add(node.id)
                gval = _global_value(node, host, local_names)
                if gval is None:
                    continue
                leaves: list[torch.Tensor] = []
                _collect_tensor_leaves(gval, leaves)
                if leaves and not _uses_are_benign(host, node.id, local_names):
                    return True
            elif isinstance(node, ast.Attribute):
                gval = _global_value(node, host, local_names)
                if gval is None:
                    continue
                leaves = []
                _collect_tensor_leaves(gval, leaves)
                if leaves:
                    return True
    return False


def stage_unaligned_matmul_operands(host: HostFunction) -> bool:
    """Pad TensorMap-unaligned matmul operands on the host; True when rewritten."""
    env = CompileEnvironment.current()
    if not env.settings.cute_stage_unaligned_operands or not env.settings.static_shapes:
        return False
    tensors = {
        name: value
        for name, value in host.params.arguments.items()
        if isinstance(value, torch.Tensor)
    }
    pads = {
        name: pad
        for name, tensor in tensors.items()
        if (
            pad := _needs_staging(
                tensor, bound_misaligned=_bound_base_misaligned(env, tensor)
            )
        )
        is not None
    }
    if not pads:
        return False
    local_names = _bound_names(host)
    matmuls = _matmul_operand_roots(host, local_names)
    # The tensors as the products read them.
    factors = tensors
    flipped, weight = _transposed_operands(host, local_names, tensors)
    if weight is not None:
        matmuls[0][1] = weight
        factors = {**tensors, weight: tensors[weight].mT}
    for name in _device_filling_fp32_operands(env, matmuls, factors, pads):
        del pads[name]
    if not pads:
        return False
    operands = _matmul_operand_names(matmuls)
    columns = _has_plain_loops(host, local_names)

    def loads_columns(lhs: str) -> bool:
        """Whether the tcgen05 pipeline of ``lhs @ b`` can load the columns of ``lhs``."""
        return columns or tensors[lhs].dtype != torch.float32

    # (A left operand that the loop transposes: for the tensor cores alone.)
    turned = (
        flipped is not None
        and loads_columns(flipped)
        and (right := matmuls[0][1]) in tensors
        and _tcgen05_computes(
            tensors[flipped].mT,
            factors[right],
            alone=not _uses_a_matmul_itself(host, local_names),
        )
    )
    if turned:
        operands.add(flipped)
    # For example, a[tile_y, tile_x] + b[tile_y, tile_x] needs no staging
    # even with odd row strides. Avoid walking the whole AST per argument.
    candidates = [name for name in pads if name in operands]
    if not candidates:
        return False
    cp_async = _cp_async_lhs_names(env, host, matmuls, factors, pads)
    tma_shifted = _tma_shifted_lhs_names(env, host, matmuls, factors, pads)
    if turned:
        # (The producers above load an A with its rows along K.)
        matmuls[0][0] = flipped
    benign_by_name = {
        name: _uses_are_benign(host, name, local_names) for name in tensors
    }
    stageable = [name for name in candidates if benign_by_name[name]]
    # A staged copy at ``host.body[:0]`` freezes the operand ahead of every
    # host statement, so any other tensor referenced non-benignly in the host
    # body (direct argument, container leaf, or global tensor / module
    # attribute) that shares storage with ``name`` could have its writes hidden
    # from the copy. Globals are outside ``env.input_sources`` (so the bind
    # cache cannot guard them across calls): decline staging whenever the host
    # body references any non-benign bare global tensor or any module-attribute
    # global tensor.
    if stageable and (
        _has_non_benign_global_tensor(host, local_names)
        or _has_unchecked_host_call(host, local_names)
    ):
        stageable = []
    checked_disjoint = False
    if stageable:
        benign_direct_ids = {
            id(tensor) for name, tensor in tensors.items() if benign_by_name[name]
        }
        non_benign_tensors = [
            tensor
            for tensor in env.input_sources
            if isinstance(tensor, torch.Tensor) and id(tensor) not in benign_direct_ids
        ]
        if non_benign_tensors:
            recordable = _tensor_alias_sources(env)
            disjoint_stageable: list[str] = []
            for name in stageable:
                tensor = tensors[name]
                if all(
                    other is not tensor
                    and tensor.untyped_storage() is not other.untyped_storage()
                    and (
                        env._binds_outer_trace_inputs
                        or runtime_tensors_have_disjoint_storage(
                            env, tensor, other, recordable
                        )
                    )
                    for other in non_benign_tensors
                ):
                    disjoint_stageable.append(name)
                    checked_disjoint = True
            stageable = disjoint_stageable
    # (With more than one product, as attention has them, other programs may take it.)
    if off_tcgen05 := len(matmuls) == 1 and _uses_a_dot_itself(host, local_names):
        # No TensorMap reads a copy. The warp MMAs load a copy in 16-byte packets,
        # and take a partial last tile of 42 FP32 or 130 BF16 columns only from the
        # rows as they are (``ragged_root_axes``): with a copy of its B,
        # 500000 x 256 x 42 had no tensor-core config.
        stageable = [
            name
            for name in stageable
            if tensors[name].size(-1)
            * tensors[name].element_size()
            % _TMA_ALIGNMENT_BYTES
            == 0
        ]
    eager = [name for name in stageable if stages_by_default(tensors[name].numel())]
    # A left for the cp.async producer that would have been padded: the
    # producer's envelope is then the only fast one (``validate_cp_async_a_config``).
    env.config_spec.tcgen05.cp_async_a_unstaged = any(
        name in cp_async for name in eager
    )
    # Threads compute a product that is still one here. For few rows the warp MMAs load the
    # operands as they are: M x N x K = 32 x 12 x 8192 takes 33.3 us so in bf16, and 566
    # with a copy of B.
    multiplied_by_threads = _uses_a_matmul_itself(host, local_names)
    # The operands of GEMMs that can run on tcgen05 once both have aligned rows.
    paired = [
        names
        for pair in matmuls
        if len(names := [name for name in pair if name in tensors]) == 2
        and all(name in stageable or name not in pads for name in names)
        and (
            # (A copy of a can have its rows along K.)
            names[0] in pads
            or tensors[names[0]].stride(-1) == 1
            or loads_columns(names[0])
        )
        and _pair_is_staged(
            tensors[names[0]].mT if turned else factors[names[0]],
            factors[names[1]],
            alone=not multiplied_by_threads,
        )
    ]
    # A small operand goes along with a large one (stages_in_pairs). An A whose
    # columns the epilogue warps can copy with cp.async stays, and so does one
    # beside an operand that cannot be staged.
    joined = {
        name
        for names in paired
        if len(matmuls) == 1
        and not off_tcgen05
        and not (
            tensors[names[0]].ndim == 3 and _stores_batch_in_both_orders(host, tensors)
        )
        for name in names
        if name != names[0] or tcgen05_cp_async_a_strided_layout(tensors[name]) is None
    }
    staged = [
        name
        for name in stageable
        if (name in eager or name in joined)
        and name not in cp_async
        and name not in tma_shifted
    ]
    # A TensorMap consumes the launch stride. For example, b[k, n] in
    # rows of 34 can use staged[:, :34] in rows of 64. A second read
    # could bake in 34. Only defer copies for sole reads of the GEMM.
    if (
        stageable
        and not cp_async
        and "torch" not in local_names
        and operands.intersection(pads) == set(stageable)
        and _tunable_mma(host, matmuls, precopy=True)
        and _single_gemm_launch(host, local_names, operands)
        and (lhs := matmuls[0][0]) is not None
        and lhs in tensors
        and tensors[lhs].ndim == 2
        # (The copy keeps the axis of A that is contiguous.)
        and (
            tensors[lhs].stride(1) == 1
            or (tensors[lhs].stride(0) == 1 and loads_columns(lhs))
        )
        and all(
            name is not None
            and name in tensors
            and tensors[name].ndim == 2
            and _tcgen05_multiplies(tensors[name].dtype)
            for name in matmuls[0]
        )
    ):
        copies = []
        for name in stageable:
            if not _uses_are_benign(host, name, local_names, single_read=True):
                break
            copy = _operand_copy(name, tensors[name], shifted=name in tma_shifted)
            if copy is None:
                break
            copies.append(copy)
        else:
            # When a plain view already has whole 16-byte rows,
            # changing the pitch before planning can recover warp
            # MMA and the direct FFI entry. Ragged physical rows
            # cannot supply these whole packets in either layout.
            #
            # Large operands are copied in any case. Plan on their copies:
            # the default for a[1024, 1025] @ b[1025, 1024] is a CTA pair
            # with tiles of [128, 128, 64]. The ragged rows alone would
            # leave a flat [64, 16, 16]. Beside a[1024, 1025] a b[1025, 6],
            # which no tcgen05 tile takes, remains a choice of the search.
            copies = [copy for copy in copies if copy.target not in staged]
            if tma_shifted or any(copy.sizes[-1] % copy.packet for copy in copies):
                env.config_spec.tcgen05.precopies = tuple(copies)
    if checked_disjoint and (staged or env.config_spec.tcgen05.precopies):
        register_tensor_alias_specializations(env)
    if not staged:
        return False
    torch_alias = next(
        (
            name
            for name, value in host.fn.__globals__.items()
            if value is torch and name.isidentifier() and name not in local_names
        ),
        None,
    )
    if torch_alias is None:
        return False
    statements = []
    left = {pair[0] for pair in matmuls}
    # The threads of an fp32 GEMM off tcgen05 get the copies of PyTorch. After
    # the copy kernel, 12814x179x4 takes 171 us untuned on GB300 and not 58.
    torch_copied = {
        name
        for name in staged
        if tensors[name].dtype == torch.float32
        and not any(name in names for names in paired)
    }
    cute_env_state(env).torch_copied_operands = frozenset(torch_copied)
    on_tcgen05 = set() if off_tcgen05 else {name for names in paired for name in names}

    def keeps_columns(name: str) -> bool:
        """Whether a copy of ``name`` by columns serves the products it is in. Other MMAs
        than that of tcgen05 load a large A faster by rows."""
        return name not in left or (
            loads_columns(name) and (name in on_tcgen05 or name not in eager)
        )

    # The copy of x.mT keeps its order, for one pass over the rows of x.
    by_columns = {
        name
        for name in staged
        if tensors[name].stride(-2) == 1
        and tensors[name].stride(-1) * tensors[name].element_size()
        > _STAGE_COPY_MAX_INNER_STRIDE_BYTES
        and name not in torch_copied
        and keeps_columns(name)
    }
    groups = [
        {pair[1] for pair in matmuls if len(pair) == 2 and pair[0] == lhs}
        for lhs in left
        if lhs is not None
    ]

    def ends_in_rows(name: str | None) -> bool:
        return (
            name in tensors
            and name not in by_columns
            and (name in staged or tensors[name].stride(-1) == 1)
        )

    # One MMA computes x @ a.mT and x @ b if their copies have the same order.
    # Without tuning, 2000x1572x278 lost its tensor cores to a copy of a by
    # columns beside one of b by rows:
    #     tile_y, tile_x, tile_r = 16, 16, 16
    # If another loop computes y @ b and y @ c, c follows b. So repeat.
    while mixed := [
        group
        for group in groups
        if group & by_columns and any(map(ends_in_rows, group))
    ]:
        by_columns = by_columns.difference(*mixed)
    for name in staged:
        operand, view = tensors[name], ""
        if name in by_columns:
            operand, view = operand.mT, ".mT"
        align = STAGED_ALIGNMENT_BYTES // operand.element_size()
        width = operand.size(-1)
        pad = (-width) % align or align
        statement = statement_from_string(
            f"{name} = {torch_alias}.constant_pad_nd({name}{view}, [0, {pad}])"
            f"[..., :{width}]{view}"
        )
        for node in ast.walk(statement):
            if isinstance(node, ExtendedAST):
                node._compiler_inserted = True
        statements.append(statement)
    host.body[:0] = statements
    cute_env_state(env).host_staging_copies = len(statements)
    return True


# The staging copy kernel (``lower_host_staged_copies``): CTAs of 256 threads,
# at most eight per SM in one grid-stride wave, each thread copying two
# 16-byte packets of padded row a round. The GB300 study of the copy of a bf16
# [768, 197, 197] operand into 256-column rows (CUDA graphs, per copy): two
# packets a round 23.3 us, four 28.4 us, eight (four CTAs an SM) 42.9 us; 128-
# and 512-thread CTAs at four packets 28.3 and 29.2 us; PyTorch's
# ``constant_pad_nd`` 84.3 us, a contiguous ``clone`` of the operand 39.2 us.
_STAGE_COPY_DTYPES: dict[torch.dtype, str] = {
    torch.float16: "cutlass.Float16",
    torch.bfloat16: "cutlass.BFloat16",
    torch.float32: "cutlass.Float32",
}
_STAGE_COPY_THREADS = 256
_STAGE_COPY_PACKETS = 2
_STAGE_COPY_CTAS_PER_SM = 8
_STAGE_COPY_PACKET_BYTES = 16
# Admit positive inner strides of at most one 16-byte packet between adjacent
# elements along the inner axis (strides 1..8 for 16-bit dtypes, so each
# 32-byte L2 cache sector serves >= 2 elements). Larger strides (such as
# an M-major matrix copied by rows) go to the runtime's copy
# (``lower_host_staging_copies``).
_STAGE_COPY_MAX_INNER_STRIDE_BYTES = _STAGE_COPY_PACKET_BYTES
# The copy kernel counts packets and element offsets in Int32, with room
# above the last packet for the grid-stride loop's final step.
_STAGE_COPY_MAX_OFFSET = 2**30


@dataclasses.dataclass(frozen=True)
class _StagedCopy:
    """A staging statement the copy kernel takes: the staged argument's
    name, the static sizes and strides of the operand, the padded row width
    (in elements) of the copy and the element type. For a transposed
    operand, sizes and strides describe its physical rows, and the
    slice of the padded allocation is transposed back before the dot."""

    target: str
    sizes: tuple[int, ...]
    strides: tuple[int, ...]
    width: int
    dtype: torch.dtype
    transposed: bool = False

    @property
    def packet(self) -> int:
        """Elements of a 16-byte packet."""
        return _STAGE_COPY_PACKET_BYTES // self.dtype.itemsize

    @property
    def packets_per_row(self) -> int:
        """Packets of padded row a row of K elements takes."""
        return -(-self.sizes[-1] // self.packet)

    @property
    def packets(self) -> int:
        """Packets of the whole copy."""
        return math.prod(self.sizes[:-1]) * self.packets_per_row


def _staging_call(
    statement: ast.AST,
) -> tuple[str, ast.Subscript, ast.Call, bool] | None:
    """``(target, view, call, transposed)`` for ``target =
    <torch>.constant_pad_nd(target, ...)[...]``, the form
    ``stage_unaligned_matmul_operands`` inserts (and code generation keeps, the
    slice spelled out per axis). ``transposed`` for
    ``<torch>.constant_pad_nd(target.mT, ...)[...].mT``."""
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(target := statement.targets[0], ast.Name)
    ):
        return None
    view = statement.value
    transposed = isinstance(view, ast.Attribute) and view.attr == "mT"
    if transposed:
        view = cast("ast.Attribute", view).value
    if not (
        isinstance(view, ast.Subscript)
        and isinstance(call := view.value, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "constant_pad_nd"
        and len(call.args) == 2
    ):
        return None
    source = call.args[0]
    if transposed:
        if not (isinstance(source, ast.Attribute) and source.attr == "mT"):
            return None
        source = source.value
    if not (isinstance(source, ast.Name) and source.id == target.id):
        return None
    return target.id, view, call, transposed


def _admitted_staged_copy(statement: ast.AST) -> _StagedCopy | None:
    """The staging copy of ``statement`` (a typed host statement the pass
    inserted) when the copy kernel can take it: an operand whose innermost
    axis in the order the statement copies it in (its last axis, or its
    second-to-last where the statement copies by columns, ``.mT``) has a
    small positive constant stride (at most
    ``_STAGE_COPY_MAX_INNER_STRIDE_BYTES`` bytes between consecutive
    elements: misaligned bases, odd row widths, or small-stride slices such
    as stride 2, 3, 4, or 8), of a dtype the kernel spells, whose packets
    and element offsets fit Int32. Of the staged operands it does not take
    (one of another dtype; a wider inner stride; an fp32 one off tcgen05),
    those copied by rows are the runtime copy's
    (``lower_host_staging_copies``); one copied by columns keeps its
    ``torch.constant_pad_nd``."""
    if not (
        isinstance(statement, ExtendedAST)
        and statement._compiler_inserted
        and (found := _staging_call(statement)) is not None
    ):
        return None
    target, _, call, transposed = found
    source, pads = call.args
    if not (
        isinstance(source, ExtendedAST)
        and isinstance(source_type := source._type_info, TensorType)
        and isinstance(pads, ast.List)
        and len(pads.elts) == 2
        and all(
            isinstance(pad_value, ast.Constant) and type(pad_value.value) is int
            for pad_value in pads.elts
        )
    ):
        return None
    # (the check above admits int constants only)
    leading, pad = (
        cast("int", cast("ast.Constant", value).value) for value in pads.elts
    )
    fake = source_type.fake_value
    sizes, strides = tuple(fake.size()), tuple(fake.stride())
    if not all(type(value) is int for value in (*sizes, *strides)):
        return None
    if (
        leading != 0
        or pad <= 0
        or fake.dtype not in _STAGE_COPY_DTYPES
        or target in cute_env_state(CompileEnvironment.current()).torch_copied_operands
        or strides[-1] < 1
        or strides[-1] * fake.dtype.itemsize > _STAGE_COPY_MAX_INNER_STRIDE_BYTES
        or any(stride < 0 for stride in strides)
    ):
        return None
    copy = _StagedCopy(target, sizes, strides, sizes[-1] + pad, fake.dtype, transposed)
    return _bounded_copy(copy)


def _operand_copy(
    name: str, tensor: torch.Tensor, *, shifted: bool
) -> _StagedCopy | None:
    """Pad the physical rows without changing which operand axis is contiguous."""
    sizes = tuple(tensor.size())
    strides = tuple(tensor.stride())
    if strides.count(1) != 1:
        return None
    transposed = strides[0] == 1
    if transposed:
        sizes, strides = sizes[::-1], strides[::-1]
    # The shifted producer handles misaligned bases on aligned rows.
    # Its grouped odd-K variant has its own layout and scheduling rules.
    aligned_rows = strides[0] * tensor.element_size() % _TMA_ALIGNMENT_BYTES == 0
    if shifted != aligned_rows:
        return None
    align = STAGED_ALIGNMENT_BYTES // tensor.element_size()
    width = sizes[-1] + ((-sizes[-1]) % align or align)
    return _bounded_copy(
        _StagedCopy(name, sizes, strides, width, tensor.dtype, transposed)
    )


def _bounded_copy(copy: _StagedCopy) -> _StagedCopy | None:
    sizes, strides = copy.sizes, copy.strides
    span = sum((size - 1) * stride for size, stride in zip(sizes, strides, strict=True))
    if (
        # every padded row starts 16-byte aligned and holds the last packet
        copy.width % copy.packet
        or copy.width < copy.packets_per_row * copy.packet
        or max(copy.packets, math.prod(sizes[:-1]) * copy.width, span + 1)
        >= _STAGE_COPY_MAX_OFFSET
    ):
        return None
    return copy


def _admitted_staged_copies(
    host: HostFunction,
) -> dict[tuple[SourceLocation, str], _StagedCopy]:
    """The staging statements of ``host.body`` that the copy kernel takes
    (``_admitted_staged_copy``), by source location and target: what tells
    their generated statements, in the form code generation kept, from the
    others."""
    return {
        (statement._location, copy.target): copy
        for statement in host.body
        if (copy := _admitted_staged_copy(statement)) is not None
        and isinstance(statement, ExtendedAST)
    }


def stage_copy_kernel_source(name: str, copy: _StagedCopy, *, use_pdl: bool) -> str:
    """The copy kernel ``name`` of a staged operand. Launched as a
    programmatic dependent (``use_pdl``), it waits for the stream's previous
    kernel and releases its own dependents at entry (the kernel the copy
    stages for, whose wait orders it behind the copy). It copies every row
    into the padded destination, each thread a 16-byte packet of a padded
    row at a time: scalar loads from the source row, whose start may be
    2-byte aligned only, and one vector store into the destination row,
    which is 16-byte aligned. The last packet of a row loads only the
    columns before K and stores, past K, whatever its registers held into
    the pad columns, which nothing reads. bf16 [768, 197, 197] into rows of
    256::

        sc_row = sc_item // 25
        sc_col = (sc_item - sc_row * 25) * 8
        sc_off = sc_row // 197 * 38809 + sc_row % 197 * 197 + sc_col
        ...
        cute.copy(sc_atom, sc_vals[None, 0], sc_dst)  # 16-byte store
    """
    element = _STAGE_COPY_DTYPES[copy.dtype]
    packet = copy.packet
    k = copy.sizes[-1]
    packets_per_row = copy.packets_per_row
    items = copy.packets
    per_cta = _STAGE_COPY_THREADS * _STAGE_COPY_PACKETS
    if len(copy.sizes) == 3:
        row_offset = (
            f"sc_row // {copy.sizes[1]} * {copy.strides[0]}"
            f" + sc_row % {copy.sizes[1]} * {copy.strides[1]}"
        )
    else:
        row_offset = f"sc_row * {copy.strides[0]}"
    unrolled = f"cutlass.range_constexpr({_STAGE_COPY_PACKETS})"
    dependent = (
        "    cute.arch.griddepcontrol_wait()\n"
        "    cute.arch.griddepcontrol_launch_dependents()\n"
        if use_pdl
        else ""
    )
    col_stride = copy.strides[-1]
    col_off = "sc_col" if col_stride == 1 else f"sc_col * {col_stride}"
    j_off = "sc_j" if col_stride == 1 else f"sc_j * {col_stride}"
    if k % packet == 0:
        inner_load = (
            f"                for sc_j in cutlass.range_constexpr({packet}):\n"
            "                    sc_vals[sc_j, sc_u] = "
            f"(sc_src.iterator + sc_off + {j_off}).load()\n"
        )
    else:
        inner_load = (
            f"                for sc_j in cutlass.range_constexpr({packet}):\n"
            f"                    if sc_col + sc_j < {k}:\n"
            "                        sc_vals[sc_j, sc_u] = "
            f"(sc_src.iterator + sc_off + {j_off}).load()\n"
        )
    return (
        "@cute.kernel\n"
        f"def {name}(sc_src, sc_dst):\n"
        f"{dependent}"
        f"    sc_first = cutlass.Int32(cute.arch.block_idx()[0]) * {per_cta}"
        " + cutlass.Int32(cute.arch.thread_idx()[0])\n"
        f"    sc_step = cutlass.Int32(cute.arch.grid_dim()[0]) * {per_cta}\n"
        "    sc_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), "
        f"{element}, num_bits_per_copy={_STAGE_COPY_PACKET_BYTES * 8})\n"
        "    sc_vals = cute.make_rmem_tensor("
        f"({packet}, {_STAGE_COPY_PACKETS}), {element})\n"
        f"    for sc_start in range(sc_first, {items}, sc_step):\n"
        f"        for sc_u in {unrolled}:\n"
        f"            sc_item = sc_start + sc_u * {_STAGE_COPY_THREADS}\n"
        f"            if sc_item < {items}:\n"
        f"                sc_row = sc_item // {packets_per_row}\n"
        f"                sc_col = (sc_item - sc_row * {packets_per_row}) * {packet}\n"
        f"                sc_off = {row_offset} + {col_off}\n"
        f"{inner_load}"
        f"        for sc_u in {unrolled}:\n"
        f"            sc_item = sc_start + sc_u * {_STAGE_COPY_THREADS}\n"
        f"            if sc_item < {items}:\n"
        f"                sc_row = sc_item // {packets_per_row}\n"
        f"                sc_col = (sc_item - sc_row * {packets_per_row}) * {packet}\n"
        "                sc_dst_packet = cute.make_tensor("
        f"sc_dst.iterator + cute.assume(sc_row * {copy.width} + sc_col, "
        f"divby={packet}), "
        f"cute.make_layout(({packet},), stride=(1,)))\n"
        "                cute.copy(sc_atom, sc_vals[None, sc_u], sc_dst_packet)\n"
    )


def _resliced(subscript: ast.Subscript, name: str) -> str:
    """``subscript``'s slice applied to ``name`` (``a_staged[:, :, :197]``)."""
    return ast.unparse(
        ast.Subscript(
            value=ast.Name(id=name, ctx=ast.Load()),
            slice=subscript.slice,
            ctx=ast.Load(),
        )
    )


def generate_precopied_gemm(
    host: HostFunction, config: Config, emit_repro_caller: bool
) -> ast.Module:
    """Generate the ordinary GEMM over aligned copies of its operands."""
    from ..generate_ast import generate_ast

    env = CompileEnvironment.current()
    copies = env.config_spec.tcgen05.precopies
    if not copies:
        raise exc.InvalidConfig("no stageable GEMM operand")
    tensors = {host.params.arguments[copy.target] for copy in copies}
    proven = cute_env_state(env).proven_tma_inputs
    ordinary = type(config).from_dict(
        {
            k: v
            for k, v in config.config.items()
            if k != TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY
        }
    )
    # Both loop planning and MMA lowering must see the alignment of the
    # copy. The host launch consumes that proof. Never publish a module
    # that assumed alignment without first emitting the copy.
    assert proven.isdisjoint(tensors)
    proven.update(tensors)
    try:
        module = generate_ast(host, ordinary, emit_repro_caller)
        if proven.isdisjoint(tensors):
            return module
    except exc.BackendUnsupported:
        # An aligned copy cannot fix an illegal shared-memory TMA
        # destination (e.g. a narrow K-major B box). Retry the same
        # tile on the original operands, without assuming alignment.
        if env.config_spec.tcgen05.prologue_active:
            raise
    finally:
        proven.difference_update(tensors)
    # A legal flat tile can lower to a scalar K loop. Without a TensorMap
    # it must use the original strides and the original alignment proof.
    return generate_ast(host, ordinary, emit_repro_caller)


def _materialize_negative_view(owner: str, target: str) -> str:
    # resolve_neg can compact a slice. Both load paths need the exact
    # strides seen at bind time, even when the tuner skips staging.
    return (
        f"{target} if not {target}.is_neg() else "
        f"{owner}.empty_strided({target}.size(), {target}.stride(), "
        f"dtype={target}.dtype, device={target}.device).copy_({target})"
    )


def launches_with_helpers(host_def: ast.stmt, kernel_name: str) -> int:
    """Count a launch and its staging copies and dependent zero fills.

    Each helper runs once per call. A fill with a dynamic size can fall
    back to a memset, which still precedes the main launch. Use the same
    name check as precompilation so a user kernel named zero_fill_demo
    or stage_copy_demo never counts as its own helper.
    """
    launched = {
        node.args[0].id: None
        for node in ast.walk(host_def)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_launcher"
        and node.args
        and isinstance(node.args[0], ast.Name)
    }
    return 1 + len(helper_kernel_names(launched, kernel_name))


def lower_host_staged_copies(
    host: HostFunction,
    body: list[ast.AST],
    *,
    new_var: Callable[[str], str],
    kernel_name: str,
    num_sm: int | None,
    use_pdl: bool,
    launcher: str = "_launcher",
    compile_options: str = "",
) -> tuple[list[ast.AST], list[ast.AST]]:
    """Rewrite the staging statements of ``body`` that the copy kernel takes
    (``_admitted_staged_copy``) into an uninitialized padded allocation, the
    launch of the copy kernel and the K-wide slice of the copy::

        a_staged = torch.empty((768, 197, 256), dtype=a.dtype, device=a.device)
        _launcher(
            _helion_stage_copy_0_helion_bmm,
            (1216,),
            a if not a.is_neg() else ...,
            a_staged,
            block=(256, 1, 1),
        )
        a = a_staged[:, :, :197]

    in place of ``a = torch.constant_pad_nd(a, [0, 59])[:, :, :197]``, which
    fills the padded rows and then copies through PyTorch's generic strided
    copy. A lazily negated view (``torch._neg_view``) is first materialized
    with its own strides (``torch.empty_strided(a.size(), a.stride(), ...)
    .copy_(a)``): the copy kernel reads the operand through the strides it
    was compiled for, which ``resolve_neg()`` does not keep for rows with
    gaps between them, and the CuTe launcher takes no negated view. Every
    call launches the copy kernel, so the kernel compiles at the module's
    first call, while its source is where the module was loaded from. The
    staged tensor keeps the strides and the fresh 16-byte aligned base the
    TensorMap proof read off ``constant_pad_nd``, and every reader addresses
    the K-wide slice, so the pad columns are never read: a TensorMap built on
    it zero-fills the K tail of its last box itself.

    Optional operand copies open the body when the GEMM consumes
    the new layouts through TensorMaps. The unconditional staging statements
    are found by their source location and target among the typed statements of ``host.body`` the pass inserted, and rewritten where
    code generation kept their form. Returns the new host statements and the
    module statements defining the copy kernels, named by
    ``stage_copy_kernel_name`` after the device kernel ``kernel_name``. A
    copy kernel launches as a programmatic dependent (``use_pdl``) where the
    kernel it stages for does. The staging statements open the host body
    (``stage_unaligned_matmul_operands`` inserts them first), so every copy
    kernel launches ahead of the host zero fills' kernels: a kernel whose
    wait moves down behind them (``passes.pdl._late_pdl_wait_names``) starts
    only once their entry waits saw the copies complete.

    Of the staging statements this leaves as they are (operands the copy
    kernel does not take), those that copy by rows are
    ``lower_host_staging_copies``'s; one that copies by columns keeps its
    ``torch.constant_pad_nd``.
    """
    admitted = _admitted_staged_copies(host)
    env = CompileEnvironment.current()
    precopies = env.config_spec.tcgen05.precopies
    state = cute_env_state(env)
    if precopies:
        tensors = {host.params.arguments[copy.target] for copy in precopies}
        if tensors.issubset(state.proven_tma_inputs) and any(
            plan["kind"] == "tcgen05_ab_tma" and not plan.get("a_cp_async")
            for plan in state.resolved_wrapper_plans
        ):
            state.proven_tma_inputs.difference_update(tensors)
        else:
            if not env.config_spec.tcgen05.prologue_active:
                body = [
                    statement_from_string(
                        f"{copy.target} = {_materialize_negative_view('torch', copy.target)}"
                    )
                    for copy in precopies
                ] + body
            precopies = ()
    if not admitted and not precopies:
        return body, []
    max_ctas = _STAGE_COPY_CTAS_PER_SM * max(1, num_sm or 1)
    option = compile_options_keyword(compile_options)
    # Every name the host code binds or reads: the staged temporary must
    # shadow none of them (a parameter returned or read only on the host is
    # no device argument, so the device namespace does not reserve it).
    taken = {
        *host.params.arguments,
        *(
            node.id
            for statement in body
            for node in ast.walk(statement)
            if isinstance(node, ast.Name)
        ),
    }
    result: list[ast.AST] = []
    module: list[ast.AST] = []
    index = 0

    def emit(copy: _StagedCopy, owner: str, view: ast.Subscript | None) -> None:
        nonlocal index
        target = copy.target
        name = stage_copy_kernel_name(index, kernel_name)
        index += 1
        module.extend(
            ast.parse(stage_copy_kernel_source(name, copy, use_pdl=use_pdl)).body
        )
        if use_pdl:
            module.append(statement_from_string(f"{name}._helion_cute_use_pdl = True"))
        staged = new_var(f"{target}_staged")
        while staged in taken:
            staged = new_var(f"{target}_staged")
        taken.add(staged)
        sliced = (
            _resliced(view, staged)
            if view is not None
            else f"{staged}[:, :{copy.sizes[-1]}]"
        )
        if copy.transposed:
            sliced += ".T" if len(copy.sizes) == 2 else ".mT"
        shape = ", ".join(str(size) for size in (*copy.sizes[:-1], copy.width))
        per_cta = _STAGE_COPY_THREADS * _STAGE_COPY_PACKETS
        grid = max(1, min(-(-copy.packets // per_cta), max_ctas))
        result.extend(
            (
                statement_from_string(
                    f"{staged} = {owner}.empty(({shape},), dtype={target}.dtype, "
                    f"device={target}.device)"
                ),
                statement_from_string(
                    f"{launcher}({name}, ({grid},), {_materialize_negative_view(owner, target)}, {staged}, "
                    f"block=({_STAGE_COPY_THREADS}, 1, 1){option})"
                ),
                statement_from_string(f"{target} = {sliced}"),
            )
        )

    for precopy in precopies:
        emit(precopy, "torch", None)
    for statement in body:
        found = _staging_call(statement) if isinstance(statement, ExtendedAST) else None
        copy = (
            admitted.get((statement._location, found[0]))
            if found is not None and isinstance(statement, ExtendedAST)
            else None
        )
        if found is None or copy is None:
            result.append(statement)
            continue
        _, view, call, _ = found
        assert isinstance(call.func, ast.Attribute)
        emit(copy, ast.unparse(call.func.value), view)
    return result, module


def lower_host_staging_copies(
    host: HostFunction, statements: list[ast.AST]
) -> list[ast.AST]:
    """The generated host statements, with the ``torch.constant_pad_nd(x,
    [0, pad])`` of each staged operand that the copy kernel does not take
    handed to the runtime's copy: ``PADDED_ROWS(x, pad, <the extents x was
    bound with>)``.

    One rule gives a staging statement its lowering. The copy kernel takes
    the operands it admits (``_admitted_staged_copy``: an inner stride of
    at most 16 bytes in the order the operand is copied in, by rows or by
    columns, fp16, bf16 or fp32 on tcgen05, offsets within Int32), and
    ``lower_host_staged_copies`` rewrites their statements. This lowering
    takes the others that are copied by rows: a wider inner stride along
    the rows, an fp32 operand off tcgen05, which the copy kernel leaves to
    PyTorch, and the MMA dtypes that the copy kernel does not spell (FP8,
    int8); a copy by columns that the copy kernel does not take keeps the
    constant pad. It leaves an admitted statement alone,
    so the two never lower one statement, whichever runs first
    (``CuteBackend.finalize_host_statements`` runs the copy kernel's first).

    The runtime's copy is the constant pad's tensor but for its pad columns,
    which may stay unwritten and which the statement's slice leaves out
    (``helion.runtime.cute.staged_operand.padded_rows``). So the statement
    this pass wrote stays what type propagation and the host proofs read,
    and only the generated host function names the other call. A staging
    statement is one that this pass inserted, still in the form the pass
    gave it (``_runtime_copy_operand``). An operand whose pad is wider than
    its rows (rows of under 64 bytes: fewer than 32 bf16 elements) keeps the
    constant pad: the block of zero columns that the runtime keeps would be
    larger than the operand. So does every operand of a host function that
    binds ``PADDED_ROWS`` itself: a parameter or a local of that name, or
    the kernel's own name, which the generated module defines behind its
    imports. The call would read that in the import's place.
    """
    if PADDED_ROWS in _bound_names(host) or host.name == PADDED_ROWS:
        return statements
    copied = _admitted_staged_copies(host)
    result: list[ast.AST] = []
    for statement in statements:
        operand = _runtime_copy_operand(statement)
        if operand is not None:
            name, pad, call = operand
            tensor = host.params.arguments.get(name)
            if (
                isinstance(tensor, torch.Tensor)
                and pad <= tensor.size(-1)
                and (cast("ExtendedAST", statement)._location, name) not in copied
            ):
                # Only the call is replaced: the statement, its slice and
                # their source locations stay as codegen wrote them.
                with cast("ExtendedAST", call):
                    copy = expr_from_string(
                        f"{PADDED_ROWS}({name}, {pad}, {tuple(tensor.size())!r})"
                    )
                assignment = cast("ExtendedAST", statement)
                subscript = cast("ExtendedAST", cast("ast.Assign", statement).value)
                statement = cast(
                    "ast.AST", assignment.copy(value=subscript.copy(value=copy))
                )
        result.append(statement)
    return result


def _runtime_copy_operand(statement: ast.AST) -> tuple[str, int, ast.Call] | None:
    """``(name, pad, call)`` of a generated staging statement that still
    names the constant pad, ``name = <torch>.constant_pad_nd(name, [0,
    pad])[...]``, as ``stage_unaligned_matmul_operands`` inserted it
    (``_staging_call``, on a statement the compiler inserted): a constant
    pad that the program wrote stays the program's.  So does a copy by
    columns (``name = <torch>.constant_pad_nd(name.mT, ...)[...].mT``, the
    copy kernel's but for a dtype or a stride it does not take): the
    runtime's copy pads the rows of the operand as it is passed."""
    if not (
        isinstance(statement, ExtendedAST)
        and statement._compiler_inserted
        and (found := _staging_call(statement)) is not None
    ):
        return None
    name, _view, call, transposed = found
    if transposed:
        return None
    pads = call.args[1]
    if not (
        not call.keywords
        and isinstance(pads, ast.List)
        and len(pads.elts) == 2
        and all(
            isinstance(element, ast.Constant) and type(element.value) is int
            for element in pads.elts
        )
        and cast("ast.Constant", pads.elts[0]).value == 0
    ):
        return None
    return name, cast("int", cast("ast.Constant", pads.elts[1]).value), call
