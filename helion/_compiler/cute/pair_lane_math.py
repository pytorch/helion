"""Pair the exponentials, ``log1p`` calls, exact divisions and fp32 arithmetic
of adjacent V-lanes into Blackwell's packed fp32 instructions, bit for bit.

A vectorized lane loop (``for v in cutlass.range_constexpr(V)``) computes
every element of its packet with the same statements.  Blackwell issues two
fp32 FMAs, adds or multiplies as one instruction (``FFMA2``, ``FADD2``,
``FMUL2``), but NVVM leaves the scalar code the backend generates scalar.  An
fp32 ``exp`` is eight instructions and the exact-division fast path three;
two lanes at once take twelve and three.

Every lane's result stays bit for bit what the scalar code computes:

- ``cute.math.exp(x)`` lowers to libdevice's ``__nv_expf``;
  ``_cute_exp_f32x2_parts`` (``device.ptx``) runs that sequence on both lanes
  with its FMAs and its subtraction packed, each lane rounded as the scalar
  instruction rounds it, and returns each lane's ex2 result ``p`` and scale
  factor ``s``.  The product ``p * s`` stays a plain multiply in the lane's
  code, so the compiler contracts it into a following add (a running sum's
  ``FFMA``) exactly as it contracts the product inside the scalar exp.
- ``cute.math.log1p(x)`` of an fp32 value lowers to libdevice's
  ``__nv_log1pf``; ``_cute_log1p_f32x2`` (``epilogue_helpers``) runs that
  sequence on both lanes with its polynomial packed.  It ends in an fma and
  selects, so neither form leaves a product for a following add to contract.
- ``_cute_exact_div_fast_f32(a, b, y)`` (``exact_division``) becomes
  ``_cute_exact_div_fast_f32x2`` when ``b`` and ``y`` are loop invariants.
- An fp32 product, sum or difference and an explicit ``cute.math.fma``
  become ``cute.arch.{mul,add,sub,fma}_packed_f32x2``, which round each lane
  once to nearest as the scalar instruction does.  What could differ is FMA
  contraction: NVVM fuses a scalar product into the sum that reads it, never
  a packed ``.rn`` operation.  So a product pairs only when no sum, no
  difference and no call that could inline one reads it (also through
  ``* 1``, ``/ 1`` or their -1 forms, which NVVM folds away), and a sum or a
  difference only when no operand may be a product (a ``*``, a call other
  than a load, a conversion, an extremum, an fma or a sum, a quotient by a
  constant, a select of either, or a value of unknown type or origin): the
  scalar forms of the paired operations had nothing to contract with, and
  the operations left scalar keep their partners.  An element of a register
  fragment or list may be a product when the kernel puts one into it (read
  in the store's own block) or uses it in any way that could write it
  unseen, through an alias or a view included; a loaded packet's element
  is none.  A sum or difference of
  a widened bf16 lane stays scalar too, for speed: ptxas reads the bf16 half
  of a register straight into a scalar add (``FHADD.BF16``), while a packed
  add needs both lanes widened first.  For the same reason an fma stays
  scalar whose scalar form reads both factors from their halves (``FHFMA``:
  two 16-bit lanes of one type, no fp16 square and no negated addend), unless
  other arithmetic of the loop widens both anyway (``_pairs_worth_widening``).

How the lanes interleave: the rewritten loop runs ``V // 2`` trips, each the
body for lane ``2p`` (``a``), then for lane ``2p + 1`` (``b``) with ``b``'s
local names renamed.  At each pair, lane ``b``'s paired call and the
statements that compute its operands move up to lane ``a``'s call.  They must
be pure register computations of loop invariants, the lane index and ``b``'s
own earlier locals that index only fragments, packets and lists the body
cannot write (no store, append or call reaches them, under their own name or
another), so running them before the rest of lane ``a`` changes nothing.  A
name read before it is assigned in the body (a running sum or extremum) or
read after the loop keeps its name in both lanes, and the statements that
touch it keep their order: lane ``a``'s, then lane ``b``'s; so do stores and
call statements.  Lane ``b``'s exp product is emitted where ``b``'s exp was,
or right after the pair when a later pair of lane ``b`` reads it (NVVM
contracts a product into the sums that read it wherever it sits in the
unrolled body); a pair whose lane ``b`` operands cannot be computed that
early keeps both lanes scalar.  A body with anything but assignments,
register stores and call statements (a branch, a nested loop) stays scalar.

What the pass takes its input to be.  Moving a statement is sound only if
every way another statement can change what it reads is known, and the pass
does not work that out for Python at large.  Its input is a kernel body
that the CuTe printer and the passes ahead of this one generate, and it
pairs only where that body keeps to the forms they emit.  The forms are
checked, and a kernel, a container or a statement outside them stays
scalar; what the syntax cannot show is assumed, and listed last.

- The kernel (``_kernel_forms``).  Its statements are ``name = value``,
  ``name[index] = value``, ``a, b = value``, a call statement, ``for name
  in ...``, ``while``, ``if`` and ``pass``; its expressions are names,
  constants, attributes, calls, arithmetic, comparisons, boolean and
  conditional expressions, subscripts and slices, list and tuple displays,
  and lambdas of plain parameters (the combine of a warp reduction).  So
  only an assignment statement or a ``for`` binds a name, a store is a
  statement, and no statement runs out of sight.  A body with any other
  node (a nested function, a comprehension, a walrus, an augmented
  assignment, ``del``, ``with``, a starred argument, a lambda's default) is
  returned as it is.  So is one that binds a name the pass reads or
  writes as the generated module's (``cute``, ``cutlass``, ``operator``,
  the helpers it knows by name), as a target or a parameter; and the
  pipeline runs neither this pass nor the half fold for a kernel whose
  host function has such a name, since the module defines that function
  after its imports (``binds_module_name``).
- The containers (``_followed_containers``).  The pass reads an element
  early, takes it for no product or reuses a call that reads it only for a
  container of one of three kinds, which every occurrence of its name in
  the kernel decides.  A register fragment: each binding is ``name =
  cute.make_rmem_tensor(...)`` or a resident load (which fills a fragment
  of its own), and each other occurrence is an element read ``name[i]`` or
  the target of ``name[i] = value``.  A packet: each binding is a packet
  load (``cute.arch.load``, ``_cute_load*``), the name of a packet or an
  element of a list of packets, and nothing stores through the name.  A
  list: each binding is a display, each other occurrence is
  ``name.append(value)`` as a statement, an element read ``name[i]`` or
  the target of ``name[i] = value``, and each item is a packet or a scalar
  (``_immutable_value``).  ``i`` is an integer (``_integer_index``), and
  the name is no parameter, not read in a lambda and bound by plain
  assignments only.  A fragment or a list is then reachable under its own
  name alone (no alias, view, display, call or closure holds it), so the
  statements that store into it name it; a packet is a value.  Any other
  container counts as escaped: its elements are read in place and may
  hold anything, but for those "Device values" below accounts for.
- What moves (``_registers_only``).  A statement that moves and a call that
  is reused read names and elements: no attribute but the path of a
  module's function or type and ``bitcast``, and no name that may hold
  storage.  That is a name the kernel indexes, takes an attribute of,
  stores into, appends to or binds to a display, an allocation or a load,
  unless it is a packet; every name whose storage such a name may be, by
  what it is bound to (an alias, an element or an attribute of one, an
  arm of a selection, an item of a display, an argument of a call) or by
  what the kernel puts into a container whose elements may be written;
  and every name bound to what may be one of those, hold it or reach it.
- The parameters.  ``constexpr_parameters`` are the ``cutlass.Constexpr``
  ones, constants when the kernel is traced; the others are runtime
  values, tensors among them, two of which may be one tensor.  No
  parameter takes a value from ``constants`` (a host literal of the same
  name need not be what the launch passes) or counts as an integer index
  (it may be a coordinate that takes a view), a constexpr parameter is a
  constant of unknown value, and one the kernel assigns is unknown
  wherever it is read.

Device values.  A product by 1, a sum with -0.0 and a quotient by a power
of two fold away or turn into a product where NVVM knows the operand for
that constant, so the pass has to tell an operand that may be a constant
from a value the device computes.  A device value is what one of a closed
list of producers gives, or a function of one; anything else may be a
constant, of unknown value where its value is not plain to see
(``_constants``).  The producers, each with what keeps NVVM from folding
it:

- A load reads memory, which holds what other code wrote: a packet load
  (``cute.arch.load``; the ``_cute_load*`` helpers, the loads with a cache
  policy or a predicate of ``cache_policy_loads.PACKET_LOAD_HELPERS``;
  ``_cute_resident_load_vector``; ``_cute_scalar_policy_load``), a lane of
  a packet, and a scalar load
  ``(t.iterator + i).load()`` or an element ``t[i]`` of a tensor ``t`` the
  caller passes.  What the kernel itself stores into ``t`` by element, by a
  scalar store ``(t.iterator + i).store(c)`` or by ``t.fill(c)``, under the
  name ``t`` or one that may hold that tensor, counts wherever an element
  or a scalar load reads ``t``; a scalar store through a name for such an
  address counts for the tensors the name may point into, and one through
  any other address for every tensor the caller passes.
- A parameter the launch passes (one that is not ``cutlass.Constexpr``):
  NVVM compiles the kernel without the arguments.
- The indices of the thread and of its block (``cute.arch.thread_idx``,
  ``block_idx``, ``lane_idx``, ``warp_idx``, ``block_idx_in_cluster``),
  read from the special registers.
- A shuffle (``cute.arch.shuffle_sync`` and its ``up``, ``down`` and
  ``bfly`` forms) returns the register of another lane.  So a shuffle
  reduction over more than one lane (``cute.arch.warp_reduction``,
  ``warp_reduction_sum`` and ``warp_reduction_max``, with
  ``threads_in_group`` an int of at least 2 or left to the DSL's default
  of a warp) is a combine of its operand with device values, where the
  combine is a sum, an extremum or a bitwise operation of both lanes.
  Over one lane the DSL returns the operand, which the reduction then is.
- The reductions over the warps of a group or of a cluster
  (``_cute_grouped_reduce_shared_two_stage``, ``_cute_grouped_reduce_block``,
  ``_cute_grouped_reduce_cluster``) read their result from shared memory
  behind a barrier, or shuffle it over a warp.  So does each result of the
  column reduction (``_cute_grouped_reduce_shared_columns``) where its
  ``pre`` and ``group_span`` give it a read to fold (``_device_call``),
  and the sums of a fragment's elements over the threads of a group
  (``_cute_resident_sums`` and its ``disjoint`` form, with a count of at
  least 2) are sums of shuffles or of such reads.
- Inline PTX (``_cute_inline_asm_elementwise``): NVVM folds nothing
  through an asm block.
- An element of a container whose elements are accounted for, where every
  value the kernel stores into it is a device value: a container of the
  three kinds above, and three that are read in place, each decided by
  every occurrence of its name as those are (``_followed_containers``).  A
  register fragment that is also filled (``name.fill(value)``, a store of
  ``value``) or given to the fragment reduction
  (``_cute_grouped_reduce_shared_two_stage_fragment``, which reads its
  first fragment and stores reads of shared memory into its second).  A
  shared-memory tensor of the kernel's own, ``cute.make_tensor(pointer,
  ...)`` with ``pointer`` a ``cute.arch.alloc_smem(...)`` that nothing
  else reads: the threads of the block store into it what this kernel
  stores.  And a name for the several values a producer returns (the
  indices of the thread, the results of the column reduction, the sums
  above).

A function of a device value counts as a device value: a conversion, a
bitcast, arithmetic, a comparison, an extremum, a pure call, and a
selection on one unless both arms may be constants.  Without fast-math
flags LLVM folds a floating-point sum, difference, product or quotient
over an operand it does not know into that operand or a NaN, neither of
which the pass takes for 1, a zero or a power of two.  An integer
operation is a constant where one operand decides it alone, which the
pass counts (``_decided``): a value combined with itself (``x - x``), a
product or a mask by what may be zero, a remainder by what may be 1; so
is a comparison of a value with itself, and a power, whose zero exponent
gives 1.  For the rest this is taken, not shown.  Operations that are
each harmless compose to a constant (``(x * 2) & 1``), and LLVM decides a
comparison or an extremum from the range of an operand (a thread index
below the largest block, a maximum with an infinity).  Telling takes the
known bits and ranges that LLVM computes, of a value and along the
branches that lead to a statement.

Everything else is a constant of unknown value, which may be 1, a zero or
a power of two: the index of a loop (a number in each trip that is traced,
unrolled or peeled), an attribute, an element of any other container, and
every other call, a function of ``cute.arch``, a runtime helper
(``_cute_*``, ``_helion_*``) and a method included.  Such a call may
return a constant or its operand: a helper applied to numbers, a
reduction over one lane, a method that reads back what the kernel filled.

Assumed, as they hold for a generated kernel and cannot be read off it:

- The names a kernel reads and never binds are its module's or builtins.
  The module is what ``generate_ast`` builds: the imports (the DSL,
  ``cute`` and ``cutlass``; ``operator``; the runtime helpers,
  ``_cute_*``), the statements of ``codegen.module_statements`` (the int
  constants the printer inlines, ``constants``, and data that helpers read,
  such as the register maps of ``emit_replicated_register_gather``), the
  helper functions, the kernel and the host function.  These names mean
  what the DSL and the runtime define, and nothing writes what they hold
  while the kernel runs: no helper writes the module's data, and a name
  the kernel itself stores into or appends to counts as storage.
- A value that is no container (a DSL scalar, a Python number, a pointer)
  cannot change; an element of a fragment and a lane of a packet are such
  values; a packet load returns a vector value, which has no store;
  ``cute.make_rmem_tensor`` returns storage that nothing else holds; and
  indexing, arithmetic, comparisons and the pure calls (``_pure_call``)
  have no effect and keep no reference to an operand.
- A call reaches storage through its arguments, and keeps no argument in
  another: none inspects the kernel's frame, a tensor holds scalars, and
  the kernel's lists are written by its own stores and ``append``
  statements.
- A load reads no constant the kernel stored itself, but for the stores
  "Device values" counts: a packet load reads what other code wrote, and
  a call that is given a tensor of the caller's (a vector store, a copy)
  writes what the kernel loaded or computed.
- A kernel reads no element of a fragment before it stores one there: the
  uninitialized element is undefined with or without the pairs.

Kernels with ``fast_math`` keep their scalar exps here: fast math already
pairs whole loops (``factor_affine_reductions.pack_fp32_constexpr_loops``)
and lowers ``exp`` through ``exp2``.  Targets before sm_100 have no packed
fp32 instructions.
"""

from __future__ import annotations

import ast
import dataclasses
from itertools import starmap
import math
import operator
import re
import struct
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import torch

from ..ast_extension import ExtendedAST
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ._ast_pass_utils import _PURE_OPERATOR_CALLS
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import is_constexpr_range
from ._ast_pass_utils import live_in
from ._ast_pass_utils import loop_extent
from ._ast_pass_utils import loop_live_end
from ._ast_pass_utils import names_read
from ._ast_pass_utils import names_written
from ._ast_pass_utils import substitute_names
from .half_extremum_folds import HELPER as HALF_FOLD_HELPER
from .half_extremum_folds import loaded_packets
from .half_extremum_folds import loads_packet
from .hoist_loop_invariant_recip import EXACT_DIV_FAST_HELPER
from .packet_access import SWEEP_LIST_PREFIX

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..device_ir import DeviceIR

EXP_PAIR_HELPER = "_cute_exp_f32x2_parts"
LOG1P_PAIR_HELPER = "_cute_log1p_f32x2"
_RESIDENT_LOAD = "_cute_resident_load_vector"
DIV_PAIR_HELPER = "_cute_exact_div_fast_f32x2"
_EXP_CALL = "cute.math.exp"
_LOG1P_CALL = "cute.math.log1p"
_FMA_CALL = "cute.math.fma"
_FP32_CTOR = "cutlass.Float32"
_FP64_CTOR = "cutlass.Float64"
_BF16_CTOR = "cutlass.BFloat16"
_HALF_CTORS = frozenset({_BF16_CTOR, "cutlass.Float16"})
# The packed fp32 operation of each paired arithmetic kind.
_PACKED_ARITHMETIC = {
    "mul": "cute.arch.mul_packed_f32x2",
    "add": "cute.arch.add_packed_f32x2",
    "sub": "cute.arch.sub_packed_f32x2",
    "fma": "cute.arch.fma_packed_f32x2",
}
# The calls that this pass and ``pack_half_extremum_folds`` put into a lane
# loop in place of code the relocation proofs take for pure
# (``_is_proven_relocatable_call``): an fp32 ``*``, ``+`` or ``-``,
# ``cute.math.fma``, ``cute.math.exp``, ``cute.math.log1p`` and
# ``cute.arch.fmax`` / ``fmin``.
# Each computes register values from register values, with no memory
# access, barrier or collective, whichever lowering emits it (the packed
# fp32 operations are not this pass's alone); the half fold's helper does
# so for the loaded packet the fold gives it, and would read memory for a
# tensor.  The staged loads and stores, which run after the two passes and
# prove a body's effects, take them as they take that code, where the
# names are the generated module's and the fold reads a loaded packet
# (``staged_stores.effect_free_call``): a kernel that stages with scalar
# lanes stages with paired ones.  ``DIV_PAIR_HELPER`` is left out: those
# proofs decline the scalar helper it replaces as well.
PACKED_LANE_CALLS = frozenset(
    {
        *_PACKED_ARITHMETIC.values(),
        EXP_PAIR_HELPER,
        LOG1P_PAIR_HELPER,
        HALF_FOLD_HELPER,
    }
)
_ARITHMETIC_KINDS: tuple[tuple[type[ast.operator], str], ...] = (
    (ast.Mult, "mul"),
    (ast.Add, "add"),
    (ast.Sub, "sub"),
)
# The calls whose exp or log1p the pairs take (``has_pairable_calls``).
_TRACED_CALLS = frozenset(
    {
        torch.ops.aten.exp.default,
        torch.ops.aten.sigmoid.default,
        torch.ops.aten.log1p.default,
    }
)
# The traced operations the generated code computes as fp32 products, sums,
# differences or fmas.
_TRACED_ARITHMETIC = frozenset(
    {
        torch.ops.aten.add.Scalar,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.addcmul.default,
        torch.ops.aten.mul.Scalar,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.rsub.Scalar,
        torch.ops.aten.sub.Scalar,
        torch.ops.aten.sub.Tensor,
    }
)

# The calls a moved statement may make: conversions and pure arithmetic.  A
# statement of lane ``b`` that makes any other call (a load, a shuffle, a store
# helper) keeps its place, and the pairs that need it keep both lanes scalar.
_PURE_CALL_PREFIXES = ("cute.math.",)
_PURE_CALLS = frozenset(
    {"abs", "cute.arch.fmax", "cute.arch.fmin", EXACT_DIV_FAST_HELPER}
)
# The comparisons the printer writes as calls: a truth value, whatever the
# operands.
_COMPARISON_CALLS = frozenset(
    {
        "operator.eq",
        "operator.ge",
        "operator.gt",
        "operator.le",
        "operator.lt",
        "operator.ne",
    }
)
_CUTLASS_TYPE = re.compile(r"cutlass\.[A-Z]\w*")
# The cutlass types that convert a value to a scalar (``cutlass.Array`` and
# its kin allocate storage).
_INTEGER_TYPES = frozenset(
    {
        "cutlass.Int8",
        "cutlass.Int16",
        "cutlass.Int32",
        "cutlass.Int64",
        "cutlass.Uint8",
        "cutlass.Uint16",
        "cutlass.Uint32",
        "cutlass.Uint64",
    }
)
_SCALAR_TYPES = _INTEGER_TYPES | frozenset(
    {
        "cutlass.Boolean",
        "cutlass.BFloat16",
        "cutlass.Float16",
        "cutlass.Float32",
        "cutlass.Float64",
        "cutlass.TFloat32",
        "cutlass.Float4E2M1FN",
        "cutlass.Float8E4M3FN",
        "cutlass.Float8E5M2",
        "cutlass.Float8E8M0FNU",
    }
)
# The operators that keep integers integers.
_INTEGER_OPERATORS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Mod,
    ast.LShift,
    ast.RShift,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
)
# The largest stored value ``_definitions`` reads through its block's
# assignments, in AST nodes.
_INLINE_LIMIT = 64


def has_pairable_calls(device_ir: DeviceIR, *, exact_division: bool) -> bool:
    """Whether the kernel traces an exp, a sigmoid (which lowers through one)
    or a log1p below float64, or, with ``exact_division``
    (``Settings.cute_exact_division``), a true division: with its fp32
    arithmetic, what offers ``cute_pair_lane_math`` to the autotuner.  The
    pass pairs a division only as the exact division's fast path, which the
    default ``div.full.f32`` does not have.  Structure only, like
    ``has_fp32_arithmetic``."""
    from ..inductor_lowering import _is_plain_true_division

    for info in device_ir.graphs:
        for node in info.graph.nodes:
            value = node.meta.get("val")
            if (
                node.op == "call_function"
                and isinstance(value, torch.Tensor)
                and value.dtype.is_floating_point
                and (
                    (node.target in _TRACED_CALLS and value.dtype != torch.float64)
                    or (exact_division and _is_plain_true_division(node))
                )
            ):
                return True
    return False


def has_fp32_arithmetic(device_ir: DeviceIR) -> bool:
    """Whether the kernel traces an fp32 product, sum or difference: with its
    exps and divisions, what offers ``cute_pair_lane_math`` to the
    autotuner.  Structure only, no extents; the pass proves each pair on the
    generated code, and a kernel with none renders the same either way."""
    return any(
        node.op == "call_function"
        and node.target in _TRACED_ARITHMETIC
        and isinstance(value := node.meta.get("val"), torch.Tensor)
        and value.dtype is torch.float32
        for info in device_ir.graphs
        for node in info.graph.nodes
    )


def pair_lane_math(
    body: list[ast.stmt],
    *,
    fast_math: bool,
    target_device_capability: tuple[int, int] | None,
    tensor_dtypes: Mapping[str, str] | None = None,
    constants: Mapping[str, int] | None = None,
    parameters: frozenset[str] | None = None,
    constexpr_parameters: frozenset[str] = frozenset(),
) -> list[ast.stmt]:
    """Pair the exps, log1ps, exact divisions and fp32 arithmetic of the V-loops in
    ``body``; ``tensor_dtypes`` maps tensor arguments to their element types
    (``cutlass.Float32``), the types of their scalar loads
    (``(t.iterator + ...).load()``).  ``constants`` gives the values of the
    module's constants ``body`` reads (``_BLOCK_SIZE_0 = 1``), Python
    numbers when the kernel is traced; given the kernel's ``parameters``,
    any other name ``body`` reads but never assigns is such a constant, of
    unknown value, and so is each of the ``constexpr_parameters`` (the
    ``cutlass.Constexpr`` ones among ``parameters``).  The other parameters
    are runtime values, which may alias each other.  ``body`` is returned
    as it is unless it is in the forms the module docstring gives."""
    if (
        fast_math
        or target_device_capability is None
        or target_device_capability < (10, 0)
    ):
        return body
    known_parameters = parameters or frozenset()
    if not _kernel_forms(body, known_parameters):
        return body
    # The analyses below share one walk of the body and one map of each
    # node's parent: none of them changes the body.
    walked = _walked(body)
    parents = _parents(body, walked)
    occupied = {node.id for node in walked if isinstance(node, ast.Name)}
    # The module's constants whose values are known to be ints: a name the
    # kernel merely reads is not taken for one, and no parameter is.
    integers = _integer_names(
        body,
        frozenset(
            name
            for name, value in (constants or {}).items()
            if type(value) is int and name not in known_parameters
        ),
        known_parameters,
        walked,
    )
    values = _definitions(body, integers, walked)
    for name, value in (constants or {}).items():
        # (no parameter: ``constants`` may hold a host literal of the same
        # name, which need not be the value the launch passes)
        if name in occupied and name not in values and name not in known_parameters:
            values[name] = [ast.Constant(value=value)]
    # The tensors the caller passes: what the kernel stores into one under
    # another name that may hold it (``alias = xs``, then ``alias[0] = 1.0``)
    # is in that tensor too.
    tensors = occupied - values.keys() - constexpr_parameters
    if parameters is not None:
        tensors &= parameters
    aliased = [
        value
        # (and what it stores through an address that may point anywhere)
        for holder in (
            *sorted(_parameter_holders(body, frozenset(tensors), walked) - tensors),
            _ANY_TENSOR,
        )
        for value in values.get(_stored_key(holder), ())
    ]
    if aliased:
        for name in tensors:
            values.setdefault(_stored_key(name), []).extend(aliased)
    for name in known_parameters & values.keys():
        # A parameter the kernel assigns has the caller's value until then.
        values[name].append(ast.Name(id=name, ctx=ast.Load()))
    unknown: set[str] = set()
    if parameters is not None:
        # (a constexpr parameter also where the kernel assigns it: it is one
        # until then)
        unknown = (occupied - values.keys() - parameters) | constexpr_parameters
    escaped, shared, taken = _escaped_containers(
        body,
        loaded_packets(body, walked, parents),
        known_parameters,
        integers,
        walked,
        parents,
    )
    definitions = _Definitions(
        values,
        dict(tensor_dtypes or {}),
        escaped,
        shared,
        (_constexpr_indices(body, values, walked) - known_parameters) | unknown,
        taken,
        integers,
        unpacked=_unpacked(body, walked),
    )
    # Every container outside the input's forms counts as escaped.
    followed, storage, accounted = _followed_containers(
        body, known_parameters, definitions, walked, parents
    )
    definitions = dataclasses.replace(
        definitions,
        escaped=escaped | (occupied - followed),
        storage=storage,
        accounted=accounted,
        # (the walks read ``escaped``)
        walks={},
        reads=_reads(walked),
        parents=parents,
    )
    return _rewrite_block(body, set(), occupied, definitions)


def _walked(body: list[ast.stmt]) -> list[ast.AST]:
    """Every node of ``body``, statement after statement, each in
    ``ast.walk`` order: what the whole-body analyses below iterate over
    (``walked``), so that ``pair_lane_math`` walks the body once for all of
    them."""
    return [node for statement in body for node in ast.walk(statement)]


def _unpacked(
    body: list[ast.stmt], walked: Sequence[ast.AST] | None = None
) -> dict[str, list[ast.expr]]:
    """Each name ``body`` binds by an unpacking or a loop -> the values it
    is unpacked from and the iterators it runs over."""
    if walked is None:
        walked = _walked(body)
    result: dict[str, list[ast.expr]] = {}
    for node in walked:
        if isinstance(node, ast.Assign) and isinstance(
            target := node.targets[0], ast.Tuple
        ):
            for item in target.elts:
                result.setdefault(cast("ast.Name", item).id, []).append(node.value)
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            result.setdefault(node.target.id, []).append(node.iter)
    return result


def _is_range(iterator: ast.expr) -> bool:
    """Whether ``iterator`` is the range of a loop, traced or on the
    device."""
    return isinstance(iterator, ast.Call) and call_path_str(iterator.func) in (
        "range",
        "cutlass.range",
        "cutlass.range_constexpr",
    )


def _constexpr_indices(
    body: list[ast.stmt],
    values: dict[str, list[ast.expr]],
    walked: Sequence[ast.AST] | None = None,
) -> frozenset[str]:
    """The targets of the ``cutlass.range_constexpr`` loops in ``body`` that
    nothing else assigns: Python ints when the kernel is traced."""
    if walked is None:
        walked = _walked(body)
    targets = {
        node.target.id
        for node in walked
        if is_constexpr_range(node)
        and isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
    }
    return frozenset(
        name
        for name in targets
        if all(
            isinstance(value, ast.Name) and value.id == name
            for value in values.get(name, ())
        )
    )


@dataclasses.dataclass(frozen=True)
class _Definitions:
    """What the kernel assigns (``_definitions``), the element types of its
    tensor arguments, and the containers it uses in ways the analysis does
    not follow or whose storage another name writes
    (``_escaped_containers``); every name that is no container of the
    input's three kinds is among the escaped (``_followed_containers``)."""

    values: dict[str, list[ast.expr]]
    tensor_dtypes: dict[str, str]
    escaped: frozenset[str] = frozenset()
    shared: frozenset[str] = frozenset()
    # The names only ``cutlass.range_constexpr`` loops bind: Python ints at
    # trace time (``_constexpr_indices``); and the module's constants and
    # the constexpr parameters, of unknown value (``pair_lane_math``).
    constexpr_indices: frozenset[str] = frozenset()
    # The containers an element of which the kernel takes as a value
    # (``slot = seen[0]``; ``_escaped_containers``), with their aliases.
    taken: frozenset[str] = frozenset()
    # The names that hold integers (``_integer_names``): an index of these
    # takes an element, any other index may take a view.
    integers: frozenset[str] = frozenset()
    # The names that may hold storage (``_followed_containers``): no operand
    # of a statement that moves.
    storage: frozenset[str] = frozenset()
    # The names bound by an unpacking or a loop, each with the values or
    # iterators it is bound from (``_unpacked``).
    unpacked: dict[str, list[ast.expr]] = dataclasses.field(default_factory=dict)
    # What each name may be as a constant, filled as it is asked
    # (``_Kinds.constants``).
    summaries: dict[str, frozenset[str]] = dataclasses.field(default_factory=dict)
    # The containers whose elements are what the kernel stores under their
    # own names, or memory reads (``_followed_containers``): the followed
    # ones and the others of the module docstring's "Device values".
    accounted: frozenset[str] = frozenset()
    # The answers of the walks over what the kernel binds its names to
    # (``_packet_valued`` and its kin), each name decided once.
    walks: dict[str, _Fixpoint] = dataclasses.field(default_factory=dict)
    # The kernel's reads of each name, and each node's parent (``_Uses``).
    reads: dict[str, list[ast.Name]] = dataclasses.field(default_factory=dict)
    parents: dict[int, ast.AST] = dataclasses.field(default_factory=dict)

    def walk(self, kind: str, start: bool, decide: Callable[[str], bool]) -> _Fixpoint:
        """The answers of the walk ``kind``."""
        if kind not in self.walks:
            self.walks[kind] = _Fixpoint(start, decide)
        return self.walks[kind]


class _Fixpoint:
    """Answers that depend on each other, each decided once.

    ``decide(key)`` gives the answer of ``key`` from the answers of other
    keys, which it asks this table for.  A key that is asked for before it
    is decided answers ``start``, and the keys reached are decided again
    until no answer changes: the greatest solution from True, the least
    from False.  A walk that follows every path instead, cutting a cycle
    at ``start``, gives the same answers in time exponential in the length
    of a chain of names each of which reads the one before twice."""

    def __init__(self, start: bool, decide: Callable[[str], bool]) -> None:
        self.start = start
        self.decide = decide
        self.settled: dict[str, bool] = {}
        # The answers being decided, in the order their keys were reached.
        self.pending: dict[str, bool] | None = None

    def __call__(self, key: str) -> bool:
        if key in self.settled:
            return self.settled[key]
        if self.pending is not None:
            return self.pending.setdefault(key, self.start)
        pending = self.pending = {key: self.start}
        try:
            visited = 0
            changed = True
            while changed or visited < len(pending):
                # Each key found since the last pass, once, as it is found
                # (``decide`` adds the keys it asks for) ...
                while visited < len(pending):
                    found = list(pending)[visited:]
                    self._decide(found)
                    visited += len(found)
                # ... then all of them, the last found first, while an answer
                # changes or a key is found: an answer moves away from
                # ``start`` and stays.
                changed = self._decide(list(pending)[::-1])
        finally:
            self.pending = None
        self.settled.update(pending)
        return self.settled[key]

    def _decide(self, keys: list[str]) -> bool:
        """Decide each of ``keys`` that still answers ``start``; whether an
        answer changed."""
        pending = self.pending
        assert pending is not None
        changed = False
        for key in keys:
            if pending[key] is self.start and self.decide(key) is not self.start:
                pending[key] = not self.start
                changed = True
        return changed


# --------------------------------------------------------------------------
# The forms of the input (module docstring)
# --------------------------------------------------------------------------

_KERNEL_STATEMENTS = (ast.Assign, ast.Expr, ast.For, ast.If, ast.Pass, ast.While)
_KERNEL_EXPRESSIONS = (
    ast.Attribute,
    ast.BinOp,
    ast.BoolOp,
    ast.Call,
    ast.Compare,
    ast.Constant,
    ast.IfExp,
    ast.Lambda,
    ast.List,
    ast.Name,
    ast.Slice,
    ast.Subscript,
    ast.Tuple,
    ast.UnaryOp,
)
# The modules whose functions and types a kernel names by path.
_DSL_MODULES = ("cute", "cutlass", "operator")
# The names the pass reads, or writes, as the generated module's.
_MODULE_NAMES = frozenset(
    {
        *_DSL_MODULES,
        "abs",
        "float",
        "int",
        "max",
        "min",
        "range",
        EXP_PAIR_HELPER,
        LOG1P_PAIR_HELPER,
        DIV_PAIR_HELPER,
        EXACT_DIV_FAST_HELPER,
        HALF_FOLD_HELPER,
        _RESIDENT_LOAD,
        "_cute_inline_asm_elementwise",
        "_cute_resident_sums",
        "_cute_resident_sums_disjoint",
        "_cute_scalar_policy_load",
        "_cute_nan_max",
        "_cute_nan_min",
    }
)
_MODULE_NAME_PREFIXES = ("_cute_load", "_cute_grouped_reduce_")


def binds_module_name(names: Iterable[str]) -> bool:
    """Whether one of ``names`` is a name this pass or the half fold
    (``half_extremum_folds``) reads or writes as the generated module's:
    bound another way, by the kernel or by the module after its imports,
    it is no longer what the passes take it for."""
    return any(
        name in _MODULE_NAMES or name.startswith(_MODULE_NAME_PREFIXES)
        for name in names
    )


def _kernel_forms(body: list[ast.stmt], parameters: frozenset[str]) -> bool:
    """Whether ``body`` is made of the statements and expressions the
    printer emits (module docstring, "The kernel") and binds none of the
    module's names the pass knows (``binds_module_name``), as a parameter,
    a target or a lambda's parameter."""
    bound = set(parameters)
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.stmt):
                if not isinstance(node, _KERNEL_STATEMENTS):
                    return False
                if isinstance(node, ast.Assign):
                    if len(node.targets) != 1:
                        return False
                    target = node.targets[0]
                    if isinstance(target, ast.Subscript):
                        if not isinstance(target.value, ast.Name):
                            return False
                        continue
                    names = target.elts if isinstance(target, ast.Tuple) else [target]
                    if not all(isinstance(name, ast.Name) for name in names):
                        return False
                    bound.update(cast("ast.Name", name).id for name in names)
                elif isinstance(node, ast.Expr):
                    if not isinstance(node.value, ast.Call):
                        return False
                elif isinstance(node, ast.For):
                    if not isinstance(node.target, ast.Name):
                        return False
                    bound.add(node.target.id)
            elif isinstance(node, ast.expr):
                if not isinstance(node, _KERNEL_EXPRESSIONS):
                    return False
                if isinstance(node, ast.Call) and any(
                    keyword.arg is None for keyword in node.keywords
                ):
                    return False
                if isinstance(node, ast.Lambda) and (
                    # (a default is evaluated outside the lambda, where a
                    # lane copy does not rewrite it)
                    node.args.defaults
                    or node.args.kwonlyargs
                    or node.args.vararg
                    or node.args.kwarg
                ):
                    return False
            elif isinstance(node, ast.arg):
                bound.add(node.arg)
    return not binds_module_name(bound)


def _followed_containers(
    body: list[ast.stmt],
    parameters: frozenset[str],
    definitions: _Definitions,
    walked: Sequence[ast.AST] | None = None,
    parents: dict[int, ast.AST] | None = None,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """The containers the pass follows (module docstring, "The containers":
    register fragments, packets and lists, each decided by every occurrence
    of its name in ``body``, which ``_kernel_forms`` holds), the names
    that may hold storage (module docstring, "What moves"), and the
    containers whose elements are accounted for (module docstring, "Device
    values"): the followed ones, and those that are read in place but hold
    what the kernel stores under their own names and nothing else.
    ``walked`` and ``parents`` are ``body``'s nodes (``_walked``) and their
    parents (``_parents``) where the caller has them."""
    integers = definitions.integers
    if walked is None:
        walked = _walked(body)
    if parents is None:
        parents = _parents(body, walked)
    bindings: dict[str, list[ast.expr]] = {}
    # The names bound another way, each with the value or iterator it is
    # bound from.
    others: list[tuple[str, ast.expr]] = []
    targets: set[int] = set()
    # The names a lambda reads, where a parameter of the lambda may stand
    # for the name or for its index.
    closed: set[str] = set()
    for node in walked:
        if isinstance(node, ast.Assign):
            target = node.targets[0]
            if isinstance(target, ast.Name):
                bindings.setdefault(target.id, []).append(node.value)
                targets.add(id(target))
            elif isinstance(target, ast.Tuple):
                others.extend(
                    (cast("ast.Name", item).id, node.value) for item in target.elts
                )
                targets.update(id(item) for item in target.elts)
        elif isinstance(node, ast.For):
            assert isinstance(node.target, ast.Name)
            others.append((node.target.id, node.iter))
            targets.add(id(node.target))
        elif isinstance(node, ast.Lambda):
            closed.update(
                inner.id for inner in ast.walk(node) if isinstance(inner, ast.Name)
            )
    # No container of the three kinds: a parameter, a name bound by anything
    # but ``name = value``, and one a lambda reads.
    rebound = bindings.keys() | {name for name, _ in others}
    excluded = parameters | closed | {name for name, _ in others}
    bound = parameters | rebound
    uses: dict[str, list[ast.Name]] = {}
    for node in walked:
        if isinstance(node, ast.Name) and id(node) not in targets:
            uses.setdefault(node.id, []).append(node)

    def element(use: ast.Name) -> ast.Subscript | None:
        """``use[i]`` for an integer ``i``, itself not indexed."""
        subscript = parents.get(id(use))
        outer = parents.get(id(subscript))
        if (
            isinstance(subscript, ast.Subscript)
            and subscript.value is use
            and _integer_index(subscript.slice, integers)
            and not (isinstance(outer, ast.Subscript) and outer.value is subscript)
        ):
            return subscript
        return None

    def stored(subscript: ast.AST | None) -> bool:
        """Whether ``subscript`` is the target of ``name[i] = value``."""
        assign = parents.get(id(subscript))
        return isinstance(assign, ast.Assign) and assign.targets[0] is subscript

    def appended(use: ast.Name) -> bool:
        """Whether ``use`` is the list of a statement ``use.append(value)``
        (``_appended``, which ``_definitions`` records)."""
        attribute = parents.get(id(use))
        call = parents.get(id(attribute))
        statement = parents.get(id(call))
        return (
            isinstance(call, ast.Call)
            and call.func is attribute
            and isinstance(statement, ast.stmt)
            and _appended(statement) is not None
        )

    def packet_load(value: ast.expr) -> bool:
        # (a resident load fills a register fragment, which has stores)
        return (
            loads_packet(value)
            and isinstance(value, ast.Call)
            and call_path_str(value.func) != _RESIDENT_LOAD
        )

    fragments = {
        name
        for name, values in bindings.items()
        if name not in excluded
        and all(
            isinstance(value, ast.Call)
            and call_path_str(value.func) in (_RMEM_TENSOR, _RESIDENT_LOAD)
            for value in values
        )
        and all(element(use) is not None for use in uses.get(name, ()))
    }
    packets = {
        name
        for name, values in bindings.items()
        if name not in excluded
        and all(
            packet_load(value)
            or isinstance(value, ast.Name)
            or (
                isinstance(value, ast.Subscript)
                and isinstance(value.value, ast.Name)
                and _integer_index(value.slice, integers)
            )
            for value in values
        )
        and not any(
            isinstance(subscript := parents.get(id(use)), ast.Subscript)
            and subscript.value is use
            and stored(subscript)
            for use in uses.get(name, ())
        )
    }
    # Each with what the kernel puts into it, read in the store's own block
    # (``_definitions``, which records these three forms).
    lists = {
        name: definitions.values.get(_stored_key(name), [])
        for name, values in bindings.items()
        if name not in excluded
        and all(isinstance(value, (ast.List, ast.Tuple)) for value in values)
        and all(appended(use) or element(use) is not None for use in uses.get(name, ()))
    }

    def packet_item(item: ast.expr) -> bool:
        return packet_load(item) or (isinstance(item, ast.Name) and item.id in packets)

    # The largest sets that hold: a packet bound to a name or to an element
    # of a list is one where that name is a packet, that list one of packets.
    changed = True
    while changed:
        changed = False
        for name in sorted(packets):
            if not all(
                packet_load(value)
                or (isinstance(value, ast.Name) and value.id in packets)
                or (
                    isinstance(value, ast.Subscript)
                    and isinstance(value.value, ast.Name)
                    and value.value.id in lists
                    and all(map(packet_item, lists[value.value.id]))
                )
                for value in bindings[name]
            ):
                packets.discard(name)
                changed = True
        for name in sorted(lists):
            if not all(
                packet_item(item) or _immutable_value(item, definitions, packets=False)
                for item in lists[name]
            ):
                del lists[name]
                changed = True
    followed = fragments | packets | lists.keys()

    # The other containers whose elements are accounted for.  Each is read in
    # place, since a call may write it or a barrier may stand before a read,
    # and holds only what ``_definitions`` records under its name.
    def only(name: str, allowed: Callable[[ast.Name], bool]) -> bool:
        return name not in excluded and all(
            element(use) is not None or allowed(use) for use in uses.get(name, ())
        )

    def no_other_use(use: ast.Name) -> bool:
        return False

    def makes_tensor(use: ast.Name, name: str) -> bool:
        """Whether ``use`` is the pointer of a binding ``name =
        cute.make_tensor(use, ...)``."""
        call = parents.get(id(use))
        assign = parents.get(id(call))
        return (
            isinstance(call, ast.Call)
            and call_path_str(call.func) == _MAKE_TENSOR
            and call.args[:1] == [use]
            and isinstance(assign, ast.Assign)
            and assign.value is call
            and isinstance(target := assign.targets[0], ast.Name)
            and target.id == name
        )

    def shared_memory(name: str, value: ast.expr) -> bool:
        """``cute.make_tensor(pointer, ...)`` over shared memory that only
        ``name`` reaches: ``pointer`` is ``cute.arch.alloc_smem(...)``, or
        a name bound to such calls alone that only the bindings of ``name``
        read."""
        if not (
            isinstance(value, ast.Call)
            and call_path_str(value.func) == _MAKE_TENSOR
            and value.args
        ):
            return False
        pointer = value.args[0]
        if isinstance(pointer, ast.Name):
            return (
                pointer.id not in excluded
                and bool(bindings.get(pointer.id))
                and all(map(_allocates_shared, bindings[pointer.id]))
                and all(makes_tensor(use, name) for use in uses.get(pointer.id, ()))
            )
        return _allocates_shared(pointer)

    def filled(use: ast.Name) -> bool:
        """Whether ``use`` is the fragment of a statement ``use.fill(value)``
        (``_filled``, which ``_definitions`` records), or one of the two
        fragments of the fragment reduction, which reads the first and
        stores reads of shared memory into the second."""
        parent = parents.get(id(use))
        if isinstance(parent, ast.Call):
            return (
                call_path_str(parent.func) == _FRAGMENT_REDUCTION
                and use in parent.args[:2]
            )
        call = parents.get(id(parent))
        statement = parents.get(id(call))
        return (
            isinstance(call, ast.Call)
            and call.func is parent
            and isinstance(statement, ast.stmt)
            and _filled(statement) is not None
        )

    accounted = set(followed)
    for name, values in bindings.items():
        if name in followed:
            continue
        if all(
            isinstance(value, ast.Call) and call_path_str(value.func) == _RMEM_TENSOR
            for value in values
        ):
            # A register fragment with fills or reduced as a whole.
            kept = only(name, filled)
        elif all(
            isinstance(value, ast.Call)
            and (_device_call(value) or _copied_fragment(value) is not None)
            for value in values
        ):
            # The several values a device producer returns (the indices of
            # the thread, the results of a column reduction, the sums of a
            # fragment's elements), or the sums over one thread, for which
            # ``_definitions`` records an element of the summed fragment.
            kept = only(name, no_other_use)
        else:
            # A shared-memory tensor of the kernel's own.
            kept = all(shared_memory(name, value) for value in values) and only(
                name, no_other_use
            )
        if kept:
            accounted.add(name)

    # What may hold storage.  A name the kernel binds, or takes as a
    # parameter, where the kernel indexes it, takes an attribute other than
    # ``bitcast`` of it, or binds it to a display, an allocation or a load;
    # any name the kernel stores into or appends to; no packet.
    used = {name for statement in body for name in _subscripted(statement)}
    used.update(
        name
        for name, nodes in uses.items()
        if any(
            isinstance(parent := parents.get(id(node)), ast.Attribute)
            and parent.attr != "bitcast"
            for node in nodes
        )
    )
    used.update(
        name
        for name, values in bindings.items()
        if any(
            isinstance(value, (ast.List, ast.Tuple)) or _fills_container(value)
            for value in values
        )
    )
    storage = used & bound
    for node in walked:
        if isinstance(node, ast.Assign) and isinstance(
            target := node.targets[0], ast.Subscript
        ):
            storage.add(cast("ast.Name", target.value).id)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "append"
        ):
            storage.update(
                inner.id
                for inner in ast.walk(node.func.value)
                if isinstance(inner, ast.Name)
            )
    storage -= packets

    def sources(value: ast.expr) -> Iterator[str]:
        """The names whose storage ``value`` may be, hold or reach: a
        name, an element or an attribute of what may, an arm of a selection
        or of a boolean expression, an item of a display, an operand of a
        sum or a product (of sequences), an argument or the receiver of a
        call (which may return it), and a name a lambda reads.  A value of
        its own has none: a number, a comparison, other arithmetic, an
        element of a followed container (a scalar or a packet), a
        conversion to a scalar type, a load, an allocation, a bitcast, and
        the result of a pure call or of a function of the DSL's
        ``cute.arch``: of those only a shuffle reduction returns an
        operand as it is, over one lane (``_shuffles``)."""
        if isinstance(value, ast.Name):
            yield value.id
        elif isinstance(value, (ast.Constant, ast.Compare, ast.UnaryOp)):
            pass
        elif isinstance(value, ast.BinOp):
            if isinstance(value.op, (ast.Add, ast.Mult)):
                yield from sources(value.left)
                yield from sources(value.right)
        elif isinstance(value, ast.IfExp):
            yield from sources(value.body)
            yield from sources(value.orelse)
        elif isinstance(value, (ast.BoolOp, ast.List, ast.Tuple)):
            parts = value.values if isinstance(value, ast.BoolOp) else value.elts
            for part in parts:
                yield from sources(part)
        elif isinstance(value, ast.Subscript):
            if not (
                isinstance(value.value, ast.Name)
                and value.value.id in followed
                and _integer_index(value.slice, integers)
            ):
                yield from sources(value.value)
        elif isinstance(value, ast.Attribute):
            yield from sources(value.value)
        elif isinstance(value, ast.Call):
            func = value.func
            path = call_path_str(func)
            if not (
                (isinstance(func, ast.Attribute) and func.attr == "bitcast")
                or (
                    # (``pointer.load()``, ``fragment.load()``)
                    isinstance(func, ast.Attribute)
                    and func.attr == "load"
                    and not value.args
                    and not value.keywords
                )
                or path in _SCALAR_TYPES
                or path in _COMPARISON_CALLS
                or path in _PURE_CALLS
                or (
                    (path or "").startswith((*_PURE_CALL_PREFIXES, "cute.arch."))
                    and not (
                        (path or "").startswith(_WARP_REDUCTION)
                        and not _shuffles(value)
                    )
                )
                or _fills_container(value)
            ):
                for part in (func, *value.args, *(k.value for k in value.keywords)):
                    yield from sources(part)
        else:
            # (a lambda, a slice)
            yield from (
                node.id for node in ast.walk(value) if isinstance(node, ast.Name)
            )

    # ... every name whose storage one of them may be: what a name that the
    # kernel uses as storage is bound to, and what the kernel puts into a
    # container whose elements may be written (one such a name was reached
    # from, or one a call is given) ...
    def holds_values(container: str) -> bool:
        """Whether ``container`` holds scalars and packets alone: a tensor
        (a parameter, what the DSL allocates) or a followed container."""
        values = bindings.get(container, ())
        return (
            container in followed
            # (a parameter the kernel binds holds what it is bound to)
            or (container in parameters and container not in rebound)
            or bool(values)
            and all(
                _fills_container(value)
                or (
                    isinstance(value, ast.Call)
                    and (call_path_str(value.func) or "").startswith("cute.")
                )
                for value in values
            )
        )

    def reached(value: ast.expr) -> set[str]:
        # (no root of the DSL's modules, which is no operand)
        return set(sources(value)) - set(_DSL_MODULES) - packets

    bound_to = [
        (name, reached(value))
        for name, value in (
            *((key, value) for key, values in bindings.items() for value in values),
            *others,
        )
        if name not in packets
    ]
    put_into: list[tuple[str, set[str]]] = []
    # The containers whose elements may be written under another name.
    opened: set[str] = set()
    for node in walked:
        if isinstance(node, ast.Assign) and isinstance(
            target := node.targets[0], ast.Subscript
        ):
            container = cast("ast.Name", target.value).id
            if not holds_values(container):
                put_into.append((container, reached(node.value)))
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "append":
                receivers = {
                    inner.id
                    for inner in ast.walk(func.value)
                    if isinstance(inner, ast.Name)
                }
                if not isinstance(func.value, ast.Name):
                    opened |= receivers
                put_into.extend(
                    (container, reached(value))
                    for container in receivers
                    if not holds_values(container)
                    for value in node.args
                )
            else:
                opened.update(
                    value.id
                    for value in (*node.args, *(k.value for k in node.keywords))
                    if isinstance(value, ast.Name)
                )
    changed = True
    while changed:
        changed = False
        for name, names in bound_to:
            if name in storage and not names <= storage & opened:
                storage |= names
                opened |= names
                changed = True
            if name not in opened and names & opened:
                # (a name for a container whose elements may be written
                # under another name: so may this one's, by that writer)
                opened.add(name)
                changed = True
        for name, names in put_into:
            if name in storage and name in opened and not names <= storage & opened:
                storage |= names
                opened |= names
                changed = True
    # ... and every name bound to what may be, hold or reach one of those.
    changed = True
    while changed:
        changed = False
        for name, names in bound_to:
            if name not in storage and names & storage:
                storage.add(name)
                changed = True
    return frozenset(followed), frozenset(storage), frozenset(accounted)


def _registers_only(value: ast.expr, storage: frozenset[str] | set[str]) -> bool:
    """Whether ``value`` reads names and elements only (module docstring,
    "What moves"): each attribute is ``bitcast`` or on the path of a
    function or a type of the DSL's modules, and each name is the root of
    such a path, a container ``value`` indexes (the caller's to hold to
    those it may read) or an operand that holds no ``storage``
    (``_followed_containers``)."""
    indexed = _subscripted(value)
    roots: set[int] = set()
    for node in ast.walk(value):
        if isinstance(node, ast.Attribute) and node.attr != "bitcast":
            path = call_path_str(node)
            if path is None or path.split(".", 1)[0] not in _DSL_MODULES:
                return False
            roots.add(id(node.value))
    return not any(
        isinstance(node, ast.Name)
        and id(node) not in roots
        and node.id in storage
        and node.id not in indexed
        for node in ast.walk(value)
    )


def _rewrite_block(
    body: list[ast.stmt],
    live_out: set[str],
    occupied: set[str],
    definitions: _Definitions,
) -> list[ast.stmt]:
    live_after: list[set[str]] = [set() for _ in body]
    live = set(live_out)
    for index in reversed(range(len(body))):
        live_after[index] = set(live)
        live = live_in([body[index]], live)
    result: list[ast.stmt] = []
    for index, statement in enumerate(body):
        if isinstance(statement, ast.For):
            statement.body = _rewrite_block(
                statement.body,
                loop_live_end(statement, live_after[index])
                if isinstance(statement.target, ast.Name)
                # ``live_in`` reads such a loop whole: all its reads stay live.
                else live_after[index] | names_read(statement),
                occupied,
                definitions,
            )
            statement.orelse = _rewrite_block(
                statement.orelse, live_after[index], occupied, definitions
            )
            paired = _pair_lanes(statement, live_after[index], occupied, definitions)
            result.append(statement if paired is None else paired)
            continue
        if isinstance(statement, ast.If):
            statement.body = _rewrite_block(
                statement.body, live_after[index], occupied, definitions
            )
            statement.orelse = _rewrite_block(
                statement.orelse, live_after[index], occupied, definitions
            )
        result.append(statement)
    return result


@dataclasses.dataclass
class _Pair:
    """A pairable statement: ``kind`` ``"exp"`` or ``"log1p"`` (operands: the
    argument), ``"div"`` (the dividend, divisor and reciprocal) or a
    ``_PACKED_ARITHMETIC`` kind (its operands) assigning ``target``."""

    kind: str
    target: str
    operands: list[ast.expr]


def _match_pair(statement: ast.stmt, assigned: set[str]) -> _Pair | None:
    """``x = [cutlass.Float32](cute.math.exp(cutlass.Float32(e)))`` or ``x =
    [cutlass.Float32](_cute_exact_div_fast_f32(a, b, y))`` with ``b`` and
    ``y`` loop invariants (not in ``assigned``); both calls return fp32."""
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
    ):
        return None
    target = statement.targets[0].id
    value = statement.value
    if _is_call(value, _FP32_CTOR, 1):
        assert isinstance(value, ast.Call)
        value = value.args[0]
    if _is_exp_call(value):
        assert isinstance(value, ast.Call)
        return _Pair("exp", target, [value.args[0]])
    if _is_call(value, EXACT_DIV_FAST_HELPER, 3):
        assert isinstance(value, ast.Call)
        invariant = all(
            isinstance(operand, ast.Constant)
            or (isinstance(operand, ast.Name) and operand.id not in assigned)
            for operand in value.args[1:]
        )
        if invariant:
            return _Pair("div", target, list(value.args))
    return None


def _is_call(node: ast.AST, path: str, arity: int) -> bool:
    return (
        isinstance(node, ast.Call)
        and call_path_str(node.func) == path
        and len(node.args) == arity
        and not node.keywords
    )


def _is_exp_call(node: ast.AST) -> bool:
    """``cute.math.exp`` of an explicitly fp32 operand: the form whose
    lowering ``_cute_exp_f32x2_parts`` reproduces."""
    return (
        _is_call(node, _EXP_CALL, 1)
        and isinstance(node, ast.Call)
        and _is_call(node.args[0], _FP32_CTOR, 1)
    )


def _is_pairable_call(node: ast.AST) -> bool:
    return _is_exp_call(node) or _is_call(node, EXACT_DIV_FAST_HELPER, 3)


def _fresh(occupied: set[str], base: str) -> str:
    name = base
    suffix = 0
    while name in occupied:
        suffix += 1
        name = f"{base}_{suffix}"
    occupied.add(name)
    return name


def _simple_statement(statement: ast.stmt) -> bool:
    """``name = value``, ``tensor[index] = value`` or a call statement (a
    packet's ``append``, a store): the statements a lane copy keeps
    verbatim."""
    if isinstance(statement, ast.Expr):
        return isinstance(statement.value, ast.Call)
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return False
    target = statement.targets[0]
    if isinstance(target, ast.Subscript):
        return isinstance(target.value, ast.Name)
    return isinstance(target, ast.Name)


def _written(statement: ast.stmt) -> str | None:
    """The name ``statement`` assigns or stores into; None for a call
    statement."""
    if isinstance(statement, ast.Expr):
        return None
    assert isinstance(statement, ast.Assign)
    target = statement.targets[0]
    if isinstance(target, ast.Subscript):
        target = target.value
    assert isinstance(target, ast.Name)
    return target.id


def _touched(statement: ast.stmt) -> set[str]:
    """The names whose values ``statement`` may change: its target, and
    every name a call with effects sees, in a call statement or in the value
    of an assignment (``ignored = buf.append(v)``): such a call may mutate
    any object it is passed."""
    if isinstance(statement, ast.Expr):
        return names_read(statement)
    written = _written(statement)
    assert written is not None and isinstance(statement, ast.Assign)
    if _pure_value(statement.value):
        return {written}
    return {written} | names_read(statement.value)


class _Exposed(ast.NodeVisitor):
    """The pairable calls of an expression outside the arms of conditional
    expressions and boolean operators (where hoisting would evaluate them
    unconditionally) and outside nested scopes, innermost first."""

    def __init__(self) -> None:
        self.calls: list[ast.Call] = []

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.test)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self.visit(node.values[0])

    def visit(self, node: ast.AST) -> None:
        if not isinstance(
            node,
            (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
        ):
            super().visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        if _is_pairable_call(node):
            self.calls.append(node)


class _ReplaceCall(ast.NodeTransformer):
    def __init__(self, call: ast.Call, name: str) -> None:
        self.call = call
        self.name = name

    def visit_Call(self, node: ast.Call) -> ast.expr:
        if node is self.call:
            return ast.Name(id=self.name, ctx=ast.Load())
        self.generic_visit(node)
        return node


def _hoist_pairable_calls(
    body: list[ast.stmt], occupied: set[str], definitions: _Definitions
) -> list[ast.stmt]:
    """Give every pairable call nested in a larger expression its own
    assignment, reusing an earlier assignment of the same call when nothing
    it reads changed in between (the reduction folds keep a dead ``v =
    exp(d)`` beside the ``acc + exp(d)`` that uses the same exp).  The call
    then runs ahead of the rest of its statement, so it is taken out only
    where that changes nothing: it is a pure value (``_pure_value``: a call
    with effects under it would run early, and once where it is reused),
    and whatever else has effects in the statement is a call it is an
    operand of, which runs after it either way (``vals.append(exp(d))``).
    A call with a call with effects beside it in its expression (``f(p) +
    exp(x[v])``, where ``f`` may write what ``x[v]`` reads) stays there; no
    lane of one that is no pure value moves either (``_movable``)."""
    result: list[ast.stmt] = []
    for statement in body:
        assert isinstance(statement, (ast.Assign, ast.Expr))
        top = statement.value
        finder = _Exposed()
        finder.visit(top)
        # What each node with effects holds: a hoisted call must be in all.
        effects = [
            {id(inner) for inner in ast.walk(node)}
            for node in ast.walk(top)
            if isinstance(node, _EFFECT_NODES)
            or (isinstance(node, ast.Call) and not _pure_call(node))
        ]
        for call in finder.calls:
            if isinstance(statement, ast.Assign) and (
                call is top
                or (
                    _is_call(top, _FP32_CTOR, 1)
                    and isinstance(top, ast.Call)
                    and call is top.args[0]
                )
            ):
                continue
            if not _pure_value(call) or not all(id(call) in held for held in effects):
                continue
            name = _reusable(result, call, definitions)
            if name is None:
                name = _fresh(occupied, "_helion_paired_call")
                result.append(
                    _at(statement, f"{name} = {{call}}", call=deep_clone(call))
                )
            statement.value = _ReplaceCall(call, name).visit(statement.value)
        result.append(statement)
    return result


def _reusable(
    earlier: list[ast.stmt], call: ast.Call, definitions: _Definitions
) -> str | None:
    """The name an earlier statement assigned ``call`` to, when neither it
    nor anything ``call`` reads was assigned since, by that statement
    either (``y = exp(y)`` holds the exp of the earlier ``y``).  None when
    ``call`` indexes a container another name may write
    (``_escaped_containers``), one whose storage the analysis does not
    follow (``_storage_followed``, as for a read that moves) or one that is
    no plain name, or reads anything but names and elements
    (``_registers_only``)."""
    indexed = _subscripted(call)
    if (
        _indexes_unnamed(call)
        or indexed & (definitions.escaped | definitions.shared)
        or not all(_storage_followed(name, definitions) for name in indexed)
        or not _registers_only(call, definitions.storage)
    ):
        return None
    key = ast.dump(call)
    reads = names_read(call)
    for index in reversed(range(len(earlier))):
        statement = earlier[index]
        if (
            isinstance(statement, ast.Assign)
            and isinstance(statement.targets[0], ast.Name)
            and statement.targets[0].id not in reads
            and ast.dump(statement.value) == key
        ):
            written = statement.targets[0].id
            if not any(
                _touched(later) & (reads | {written}) for later in earlier[index + 1 :]
            ):
                return written
        if _touched(statement) & reads:
            return None
    return None


class _LaneCopy(ast.NodeTransformer):
    def __init__(self, lane: str, index: str, renames: dict[str, str]) -> None:
        self.lane = lane
        self.index = index
        self.renames = renames

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        # A lambda's parameters shadow the lane index and the renamed names
        # in its body (``lambda a, b: cute.arch.fmax(a, b)``).
        arguments = node.args
        params = {
            arg.arg
            for arg in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                *filter(None, (arguments.vararg, arguments.kwarg)),
            )
        }
        outer = self.lane, self.renames
        if self.lane in params:
            self.lane = ""
        self.renames = {k: v for k, v in self.renames.items() if k not in params}
        try:
            return self.generic_visit(node)
        finally:
            self.lane, self.renames = outer

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self.lane and isinstance(node.ctx, ast.Load):
            return expr_from_string(self.index)
        if node.id in self.renames:
            return ast.copy_location(
                ast.Name(id=self.renames[node.id], ctx=node.ctx), node
            )
        return node


def _lane_copy(
    statement: ast.stmt, lane: str, index: str, renames: dict[str, str]
) -> ast.stmt:
    return _LaneCopy(lane, index, renames).visit(deep_clone(statement))


# The expressions that bind a name, suspend or open a scope: none is a pure
# value, and a pairable call outside one stays in its statement.
_EFFECT_NODES = (
    ast.Await,
    ast.Lambda,
    ast.NamedExpr,
    ast.Yield,
    ast.YieldFrom,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _pure_call(call: ast.Call) -> bool:
    """Whether ``call`` itself is a conversion or pure arithmetic (its
    operands aside): any other call may load, store or have another
    effect."""
    path = call_path_str(call.func)
    if path is None:
        return isinstance(call.func, ast.Attribute) and call.func.attr == "bitcast"
    return bool(
        path in _PURE_CALLS
        or path.startswith(_PURE_CALL_PREFIXES)
        or (
            path.startswith("operator.")
            and path.rsplit(".", 1)[-1] in _PURE_OPERATOR_CALLS
        )
        or path in _SCALAR_TYPES
    )


def _pure_value(node: ast.expr) -> bool:
    """Only conversions and pure arithmetic under ``node``: no call that may
    load, store or have another effect.  (An element read ``c[i]`` is one;
    what may write ``c`` is the caller's to rule out.)"""
    return not any(
        isinstance(child, _EFFECT_NODES)
        or (isinstance(child, ast.Call) and not _pure_call(child))
        for child in ast.walk(node)
    )


def _movable(
    statement: ast.stmt, carried: set[str], readable: set[str], storage: set[str]
) -> bool:
    """A lane ``b`` statement that may run before the rest of lane ``a``: a
    pure register computation into a local that reads none of the
    ``carried`` names (running values), indexes only ``readable``
    containers (``_readable_containers``) and reads nothing else that a
    statement could change (``_registers_only``, of the kernel's
    ``storage``)."""
    return (
        isinstance(statement, ast.Assign)
        and isinstance(statement.targets[0], ast.Name)
        and _pure_value(statement.value)
        and not names_read(statement) & carried
        and not _indexes_unnamed(statement.value)
        and _subscripted(statement.value) <= readable
        and _registers_only(statement.value, storage)
    )


def _indexed(node: ast.AST) -> ast.expr | None:
    """The container ``node`` indexes: ``c`` of ``c[i]`` or
    ``operator.getitem(c, i)``."""
    if isinstance(node, ast.Subscript):
        return node.value
    if (
        isinstance(node, ast.Call)
        and call_path_str(node.func) == "operator.getitem"
        and node.args
    ):
        return node.args[0]
    return None


def _index_root(node: ast.expr) -> ast.expr:
    """The container at the root of an index chain (``c`` of ``c[i][j]``)."""
    while (inner := _indexed(node)) is not None:
        node = inner
    return node


def _subscripted(node: ast.AST) -> set[str]:
    """The names ``node`` indexes (``c[i]``, ``c[i][j]``, ``operator.getitem(c,
    i)``), by the root of each index chain."""
    return {
        name
        for child in ast.walk(node)
        if (container := _indexed(child)) is not None
        for name in (_root_names(_index_root(container)) or ())
    }


def _root_names(root: ast.expr) -> list[str] | None:
    """The names an index chain's root ``root`` stands for: a plain name, or
    the names of a list or tuple display of names (``(v0, v1)[i][j]``
    indexes ``v0`` or ``v1``); None for any other container."""
    if isinstance(root, ast.Name):
        return [root.id]
    if isinstance(root, (ast.List, ast.Tuple)) and all(
        isinstance(item, ast.Name) for item in root.elts
    ):
        return [cast("ast.Name", item).id for item in root.elts]
    return None


def _indexes_unnamed(node: ast.AST) -> bool:
    """Whether ``node`` indexes a container that is no plain name nor a
    display of names (``holder.frag[v]``), whose writes the analysis cannot
    see."""
    return any(
        (container := _indexed(child)) is not None
        and _root_names(_index_root(container)) is None
        for child in ast.walk(node)
    )


def _readable_containers(
    body: list[ast.stmt], stored: set[str], definitions: _Definitions
) -> set[str]:
    """The containers ``body`` indexes whose elements a moved statement may
    read early: ``body`` does not store into, append to or pass to a call
    any of them (``stored``), and no write elsewhere in ``body`` can reach
    one under another name.  So each is a container of the input's three
    kinds (``_followed_containers``: any other is among the escaped), none
    is used in a way the analysis does not follow, none shares its storage
    with a name that writes it (an alias ``d = c``, a view ``d = c[None]``,
    a list it is in or appended to, ``_escaped_containers``), and the
    kernel gives one no value that might share another's storage
    (``_storage_followed``)."""
    return {
        name
        for statement in body
        for name in _subscripted(statement)
        if name not in stored
        and name not in definitions.escaped
        and name not in definitions.shared
        and _storage_followed(name, definitions)
    }


def _storage_followed(name: str, definitions: _Definitions) -> bool:
    """Whether every value the kernel gives ``name`` is storage the analysis
    follows: an allocation, a loaded packet, an alias or a view of a name
    whose values are such (a cycle of names passes values around and adds
    none), or a list display.

    A list is followed by a closed rule: every occurrence of its name is a
    form the analysis models, and everything put into it is a value no
    store changes.  The forms are its assignment to a display,
    ``name.append(v)`` as a statement, an element store ``name[i] = v``, an
    element read, an alias or a view, and its listing in another display;
    any other use, binding or store makes it escaped or unfollowed
    (``_escaped_containers``, ``_definitions``), for a call that is reused
    (``_reusable``) as for a read that moves.  What is put into it
    (``_immutable_value``) is scalars and loaded packets, as the lane
    unroll stashes its loads; a list that holds storage (an allocation, a
    fragment a resident load fills, a view, another list, a name of one)
    is not followed, since that storage may be written under another name.

    A name the kernel never assigns is a constant of the module, unless an
    element of it or of an alias of it is taken as a value
    (``_escaped_containers``); one standing for itself (a loop variable,
    any binding but a plain assignment) is not followed."""

    def followed(name: str) -> bool:
        values = definitions.values.get(name, ())
        if not values:
            return name not in definitions.taken
        listed = False
        for value in values:
            if _fills_container(value) or _packet_valued(value, definitions):
                continue
            if isinstance(value, (ast.List, ast.Tuple)):
                listed = True
                continue
            if isinstance(value, ast.Subscript) and (
                _is_view(value) or not _integer_index(value.slice, definitions.integers)
            ):
                value = _index_root(value)
            if not isinstance(value, ast.Name) or value.id == name:
                return False
            if not table(value.id):
                return False
        return not listed or all(
            _immutable_value(item, definitions)
            for item in definitions.values.get(_stored_key(name), ())
        )

    table = definitions.walk("storage followed", True, followed)
    return table(name)


def _resident_fragment(value: ast.expr, definitions: _Definitions) -> bool:
    """Whether ``value`` may be a fragment ``_cute_resident_load_vector``
    fills: a register tensor the kernel can store into, where the other
    packet loads are values (``loads_packet`` takes both).  The call, a name
    some value of which is one, or an element of a list that holds one (a
    cycle of names adds none)."""
    if isinstance(value, ast.Call):
        return call_path_str(value.func) == _RESIDENT_LOAD
    if isinstance(value, ast.Name):
        key = value.id
    elif isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name):
        key = _stored_key(value.value.id)
    else:
        return False
    return definitions.walk(
        "resident fragment",
        False,
        lambda key: any(
            _resident_fragment(item, definitions)
            for item in definitions.values.get(key, ())
        ),
    )(key)


# The key of a list's elements in the walks over names.
_ELEMENTS_OF = "elements of "


def _immutable_value(
    value: ast.expr, definitions: _Definitions, *, packets: bool = True
) -> bool:
    """Whether ``value``, put into a list, is one of the values no store
    changes that the kernels put there, by this list and nothing else: a
    number; an element load (``(t.iterator + offset).load()``); with
    ``packets``, a loaded packet that is no resident fragment
    (``_packet_valued``: the load, a name of one, an element of a list of
    them; ``_followed_containers`` decides the packets itself and asks for
    the scalars alone); a conversion to a scalar
    type (``_SCALAR_TYPES``: a scalar whatever it converts) or the bitcast
    of such a value; a comparison, also as the printer writes one
    (``operator.eq``); arithmetic, a select or a math call of
    such values; an element of a list that hands an unrolled sweep's values
    on (``x = _swept_x[lane]``) and holds only these; a name every value of
    which is one of these (a cycle of names passes values around and adds
    none).  An element or a view of any other container, a display,
    an allocation, a name the kernel does not assign, an operator function
    other than a comparison and every other call are not on it."""

    def immutable(part: ast.expr) -> bool:
        return _immutable_value(part, definitions, packets=packets)

    kind = "immutable value" if packets else "immutable scalar"

    def named(name: str) -> bool:
        values = definitions.values.get(name, ())
        if name.startswith(_ELEMENTS_OF):
            name = name.removeprefix(_ELEMENTS_OF)
            values = definitions.values.get(name, ())
            return (
                name not in definitions.escaped
                and bool(values)
                and all(
                    isinstance(item, ast.List) and all(map(immutable, item.elts))
                    for item in values
                )
                and all(map(immutable, definitions.values.get(_stored_key(name), ())))
            )
        return bool(values) and all(
            (
                name in definitions.constexpr_indices
                if isinstance(item, ast.Name) and item.id == name
                else immutable(item)
            )
            for item in values
        )

    if isinstance(value, ast.Constant):
        return type(value.value) in (int, float, bool)
    if isinstance(value, ast.Compare):
        return True
    if isinstance(value, ast.BinOp):
        return immutable(value.left) and immutable(value.right)
    if isinstance(value, ast.UnaryOp):
        return immutable(value.operand)
    if isinstance(value, ast.IfExp):
        return immutable(value.body) and immutable(value.orelse)
    if packets and _packet_valued(value, definitions):
        return not _resident_fragment(value, definitions)
    if isinstance(value, ast.Call):
        func = value.func
        if isinstance(func, ast.Attribute) and func.attr == "load":
            # ``t.iterator.load()`` as ``_Abstract`` leaves it.
            return (
                not value.args
                and not value.keywords
                and (
                    _scalar_load_tensor(value) is not None
                    or (
                        isinstance(func.value, ast.Attribute)
                        and func.value.attr == "iterator"
                    )
                )
            )
        if isinstance(func, ast.Attribute) and func.attr == "bitcast":
            return immutable(func.value)
        path = call_path_str(func)
        if path in _SCALAR_TYPES or path in _COMPARISON_CALLS:
            return True
        return (
            path is not None
            and (path in _PURE_CALLS or path.startswith(_PURE_CALL_PREFIXES))
            and all(
                immutable(operand)
                for operand in (
                    *value.args,
                    *(keyword.value for keyword in value.keywords),
                )
            )
        )
    if isinstance(value, ast.Name):
        return definitions.walk(kind, True, named)(value.id)
    if (
        isinstance(value, ast.Subscript)
        and isinstance(value.value, ast.Name)
        and value.value.id.startswith(SWEEP_LIST_PREFIX)
        and _integer_index(value.slice, definitions.integers)
    ):
        return definitions.walk(kind, True, named)(_ELEMENTS_OF + value.value.id)
    return False


def _integer_index(index: ast.expr, integers: frozenset[str] | set[str]) -> bool:
    """Whether ``index`` is known to be an integer, so that ``c[index]`` is
    an element of ``c``: an int constant, a name of ``integers``
    (``_integer_names``), arithmetic or a conversion to an integer type of
    these, or a tuple of them.  Anything else may be a view (``None``, a
    slice, a coordinate a call builds, a name bound to one)."""
    if isinstance(index, ast.Constant):
        return type(index.value) in (int, bool)
    if isinstance(index, ast.Tuple):
        return all(_integer_index(part, integers) for part in index.elts)
    if isinstance(index, ast.Name):
        return index.id in integers
    if isinstance(index, ast.BinOp):
        return (
            isinstance(index.op, _INTEGER_OPERATORS)
            and _integer_index(index.left, integers)
            and _integer_index(index.right, integers)
        )
    if isinstance(index, ast.UnaryOp):
        return isinstance(
            index.op, (ast.USub, ast.UAdd, ast.Invert)
        ) and _integer_index(index.operand, integers)
    if isinstance(index, ast.IfExp):
        return _integer_index(index.body, integers) and _integer_index(
            index.orelse, integers
        )
    if isinstance(index, ast.Call):
        return call_path_str(index.func) in _INTEGER_TYPES
    return False


def _integer_names(
    body: list[ast.stmt],
    known: frozenset[str],
    parameters: frozenset[str] = frozenset(),
    walked: Sequence[ast.AST] | None = None,
) -> frozenset[str]:
    """The names that hold an integer wherever the kernel reads them:
    those of ``known`` the kernel does not bind (the module's constants
    whose values are ints), the variables of ``range`` loops, and the names
    every plain assignment of which gives an integer (``_integer_index``).
    A name bound any other way, or read and never bound, is not one, nor is
    one of the kernel's ``parameters``, which has the caller's value until
    the kernel assigns it: a coordinate that takes a view, for all the
    kernel shows."""
    if walked is None:
        walked = _walked(body)
    values: dict[str, list[ast.expr]] = {}
    plain: set[int] = set()
    for node in walked:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            values.setdefault(node.targets[0].id, []).append(node.value)
            plain.add(id(node.targets[0]))
        elif (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and isinstance(node.iter, ast.Call)
            and call_path_str(node.iter.func)
            in ("range", "cutlass.range", "cutlass.range_constexpr")
        ):
            values.setdefault(node.target.id, [])
            plain.add(id(node.target))
    other = {
        node.id
        for node in walked
        if isinstance(node, ast.Name)
        and not isinstance(node.ctx, ast.Load)
        and id(node) not in plain
    }
    integers = (set(values) - other - parameters) | (set(known) - set(values) - other)
    changed = True
    while changed:
        changed = False
        for name, items in values.items():
            if name in integers and not all(
                _integer_index(item, integers) for item in items
            ):
                integers.discard(name)
                changed = True
    return frozenset(integers)


def _packet_valued(value: ast.expr, definitions: _Definitions) -> bool:
    """Whether ``value`` is a loaded packet: a packet load, a name every value
    of which is one, or an element of a list that holds only them and goes
    nowhere the analysis does not follow (a cycle of names and lists passes
    values around and adds none)."""
    if loads_packet(value):
        return True
    if isinstance(value, ast.Name):
        key = value.id
    elif (
        isinstance(value, ast.Subscript)
        and isinstance(value.value, ast.Name)
        and not _is_view(value)
        # (``packets[span]`` may be a list of them; a view's index is
        # ``None`` where ``_Abstract`` wrote it)
        and _integer_index(value.slice, definitions.integers)
        # (what an alias of the list puts into it is under the alias's key;
        # a name bound to anything but a display may be such an alias)
        and value.value.id not in definitions.escaped
        and value.value.id not in definitions.shared
        and bool(definitions.values.get(value.value.id))
        and all(
            isinstance(bound, (ast.List, ast.Tuple))
            for bound in definitions.values[value.value.id]
        )
    ):
        key = _stored_key(value.value.id)
    else:
        return False

    def keyed(key: str) -> bool:
        values = definitions.values.get(key)
        return bool(values) and all(
            _packet_valued(item, definitions) for item in values
        )

    return definitions.walk("packet valued", True, keyed)(key)


# --------------------------------------------------------------------------
# Plain fp32 arithmetic
# --------------------------------------------------------------------------

# Calls whose result is a DSL fp32 value when an argument is one.
_FP32_RESULT_CALLS = frozenset(
    {
        "cute.math.abs",
        "cute.math.absf",
        "cute.math.atan2",
        "cute.math.cos",
        "cute.math.div",
        "cute.math.erf",
        "cute.math.exp",
        "cute.math.exp2",
        _FMA_CALL,
        "cute.math.log",
        _LOG1P_CALL,
        "cute.math.log2",
        "cute.math.rsqrt",
        "cute.math.sin",
        "cute.math.sqrt",
        "cute.math.tanh",
        "cute.arch.fmax",
        "cute.arch.fmin",
    }
)
# Calls that read an fp32 argument without contracting it into a sum: value
# conversions and the explicit fma (whose operands are already unfused).
_NON_CONTRACTING_CONSUMERS = frozenset(
    {
        "cutlass.BFloat16",
        "cutlass.Float16",
        "cutlass.Int32",
        "cutlass.Int64",
        "cutlass.Uint16",
        "cutlass.Uint32",
        _FMA_CALL,
        "cute.arch.fmax",
        "cute.arch.fmin",
    }
)
# Calls whose result is no product: the fma and the exact division's fast
# path (which ends in one) round once, min and max select an operand, and
# the rest load.  Any other call, a math function or an inlined ``@cute.jit``
# helper alike, may end in an ``fmul`` (``_ends_without_product``); a
# shuffle reduction ends in its combine or returns its operand
# (``_Products.reduction_may_be_product``).
_NON_PRODUCT_CALLS = frozenset(
    {
        _FMA_CALL,
        "cute.arch.fmax",
        "cute.arch.fmin",
        "cute.math.max",
        "cute.math.min",
        EXACT_DIV_FAST_HELPER,
        HALF_FOLD_HELPER,
        "_cute_scalar_policy_load",
        "cute.arch.load",
    }
)
# The reductions of the ``_cute_grouped_reduce_*`` helpers that end in no
# product (``reduce_helpers._OP_TABLE``).
_NON_PRODUCT_REDUCTIONS = frozenset({"sum", "max", "min", "any"})
_RMEM_TENSOR = "cute.make_rmem_tensor"
_MAKE_TENSOR = "cute.make_tensor"
_SHARED_ALLOCATION = "cute.arch.alloc_smem"
# The helpers that return the sums of a fragment's elements over the threads
# of a group, in a fragment of their own (``resident_reduction_runtime``).
_FRAGMENT_SUMS = frozenset({"_cute_resident_sums", "_cute_resident_sums_disjoint"})
# The reduction of a fragment's elements into another fragment
# (``reduce_helpers``).
_FRAGMENT_REDUCTION = "_cute_grouped_reduce_shared_two_stage_fragment"
# Conversions between integer types of the same width as a bitcast's, which
# keep its bits (``_Products._bitcast_source``).
_INTEGER_BIT_CASTS = frozenset({"cutlass.Int32", "cutlass.Uint32"})
# What an expression's value is: a DSL fp32 value, or a Python float or int
# the trace folds.
_F32 = "f32"
_PY_FLOAT = "float"
_PY_INT = "int"


def _definitions(
    body: list[ast.stmt],
    integers: frozenset[str] = frozenset(),
    walked: Sequence[ast.AST] | None = None,
) -> dict[str, list[ast.expr]]:
    """Each name the kernel assigns -> the values it assigns, a name bound
    any other way (a loop variable, an augmented or unpacked name, a walrus
    or ``with`` target) standing for itself (no one value); and
    ``_stored_key(name)`` -> the values the kernel puts into the container
    ``name`` (``name[i] = v``, ``name[i] op= v`` as ``name[i] op v``,
    ``name.append(v)``, ``name.fill(v)``, the scalar store ``(name.iterator
    + offset).store(v)``, also through a name for such a pointer, the items
    of a list display), read in the store's own block: the names that block
    assigned
    before the store are replaced by their values there, since a temporary
    such as ``load`` holds something else in every loop that assigns it.
    The fragment a ``_FRAGMENT_SUMS`` helper returns over one thread, or
    over a count that is not plain, may hold what the summed fragment
    holds: an element of that one stands for its sums
    (``_copied_fragment``)."""
    if walked is None:
        walked = _walked(body)
    definitions: dict[str, list[ast.expr]] = {}
    pointers = _pointer_names(body, walked)
    # The targets of the plain assignments recorded below.
    plain: set[int] = set()

    def stand_alone(target: ast.expr) -> None:
        for child in ast.walk(target):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                definitions.setdefault(child.id, []).append(
                    ast.Name(id=child.id, ctx=ast.Load())
                )

    def visit(block: list[ast.stmt]) -> None:
        local: dict[str, ast.expr] = {}
        for statement in block:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target = statement.targets[0]
                if isinstance(target, ast.Name):
                    plain.add(id(target))
                    definitions.setdefault(target.id, []).append(statement.value)
                    local[target.id] = _inline(statement.value, local, integers)
                    if isinstance(statement.value, (ast.List, ast.Tuple)):
                        definitions.setdefault(_stored_key(target.id), []).extend(
                            _inline(item, local, integers)
                            for item in statement.value.elts
                        )
                    copied = _copied_fragment(statement.value)
                    if copied is not None:
                        definitions.setdefault(_stored_key(target.id), []).append(
                            ast.Subscript(
                                value=ast.Name(id=copied, ctx=ast.Load()),
                                slice=ast.Constant(value=0),
                                ctx=ast.Load(),
                            )
                        )
                    continue
                if isinstance(target, ast.Subscript) and isinstance(
                    target.value, ast.Name
                ):
                    definitions.setdefault(_stored_key(target.value.id), []).append(
                        _inline(statement.value, local, integers)
                    )
                    # (the name no longer holds what it was assigned)
                    local.pop(target.value.id, None)
                    continue
            appended = _appended(statement) or _filled(statement)
            if appended is not None:
                container, value = appended
                definitions.setdefault(_stored_key(container), []).append(
                    _inline(value, local, integers)
                )
                local.pop(container, None)
            stored = _stored(statement, pointers)
            if stored is not None:
                tensors, value = stored
                for tensor in sorted(tensors):
                    definitions.setdefault(_stored_key(tensor), []).append(
                        _inline(value, local, integers)
                    )
                    local.pop(tensor, None)
            if (
                isinstance(statement, ast.AugAssign)
                and isinstance(statement.target, ast.Subscript)
                and isinstance(statement.target.value, ast.Name)
            ):
                # ``c[i] *= w`` stores ``c[i] * w``.
                element = deep_clone(statement.target)
                element.ctx = ast.Load()
                definitions.setdefault(
                    _stored_key(statement.target.value.id), []
                ).append(
                    _inline(
                        ast.BinOp(left=element, op=statement.op, right=statement.value),
                        local,
                        integers,
                    )
                )
                local.pop(statement.target.value.id, None)
            if isinstance(statement, (ast.For, ast.AugAssign, ast.AnnAssign)):
                stand_alone(statement.target)
            elif isinstance(statement, ast.Assign):
                for target in statement.targets:
                    stand_alone(target)
            for field in ("body", "orelse", "finalbody"):
                nested = getattr(statement, field, None)
                if isinstance(nested, list):
                    visit(nested)
            if isinstance(statement, ast.Try):
                for handler in statement.handlers:
                    visit(handler.body)
            for name in names_written(statement):
                local.pop(name, None)

    visit(body)
    # Any other binding (a walrus, a ``with`` or ``except`` target, a
    # ``del``, an assignment in a block not visited above) gives its name a
    # value not seen here: the name stands for itself.
    for node in walked:
        if (
            isinstance(node, ast.Name)
            and not isinstance(node.ctx, ast.Load)
            and id(node) not in plain
        ):
            definitions.setdefault(node.id, []).append(
                ast.Name(id=node.id, ctx=ast.Load())
            )
    return definitions


def _appended(statement: ast.stmt) -> tuple[str, ast.expr] | None:
    """``(container, value)`` of a statement ``container.append(value)``."""
    return _method_statement(statement, "append")


def _filled(statement: ast.stmt) -> tuple[str, ast.expr] | None:
    """``(container, value)`` of a statement ``container.fill(value)``, which
    stores ``value`` into every element."""
    return _method_statement(statement, "fill")


def _method_statement(statement: ast.stmt, method: str) -> tuple[str, ast.expr] | None:
    if (
        isinstance(statement, ast.Expr)
        and isinstance(call := statement.value, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == method
        and isinstance(call.func.value, ast.Name)
        and len(call.args) == 1
        and not call.keywords
    ):
        return call.func.value.id, call.args[0]
    return None


def _stored(
    statement: ast.stmt, pointers: dict[str, set[str]]
) -> tuple[set[str], ast.expr] | None:
    """``(tensors, value)`` of a scalar store ``pointer.store(value)``, the
    store of what a scalar load reads (``_scalar_load_tensor``): the
    tensors ``pointer`` may point into (``_pointed``), ``_ANY_TENSOR``
    among them where it may point anywhere."""
    if (
        isinstance(statement, ast.Expr)
        and isinstance(call := statement.value, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "store"
        and len(call.args) == 1
        and not call.keywords
    ):
        tensors = _pointed(call.func.value, pointers)
        return {_ANY_TENSOR} if tensors is None else tensors, call.args[0]
    return None


# The tensor an address stands for where it is not known which it points
# into: any of those the caller passes (``pair_lane_math``).
_ANY_TENSOR = "*"


def _pointed(pointer: ast.expr, pointers: dict[str, set[str]]) -> set[str] | None:
    """The tensors the address ``pointer`` points into: the tensor whose
    ``iterator`` it is, those a name for an address points into
    (``_pointer_names``), and those an address with an offset added to or
    taken from it does.  None for anything else: a call (a pointer made of
    a loaded address), a name bound another way."""
    if isinstance(pointer, ast.Attribute):
        if pointer.attr == "iterator" and isinstance(pointer.value, ast.Name):
            return {pointer.value.id}
        return None
    if isinstance(pointer, ast.Name):
        return pointers.get(pointer.id)
    if isinstance(pointer, ast.BinOp) and isinstance(pointer.op, (ast.Add, ast.Sub)):
        sides = [_pointed(pointer.left, pointers), _pointed(pointer.right, pointers)]
        if sides == [None, None]:
            return None
        return set().union(*(side for side in sides if side is not None))
    return None


def _pointer_names(
    body: list[ast.stmt], walked: Sequence[ast.AST] | None = None
) -> dict[str, set[str]]:
    """Each name the kernel assigns an address into a tensor (``p =
    t.iterator + i``, ``_pointed``) -> the tensors it may point into;
    ``_ANY_TENSOR`` is among them where another value of the name is no
    such address."""
    if walked is None:
        walked = _walked(body)
    values: dict[str, list[ast.expr]] = {}
    for node in walked:
        if isinstance(node, ast.Assign) and isinstance(
            target := node.targets[0], ast.Name
        ):
            values.setdefault(target.id, []).append(node.value)
    pointers: dict[str, set[str]] = {}
    changed = True
    while changed:
        changed = False
        for name, items in values.items():
            found = [_pointed(item, pointers) for item in items]
            if all(tensors is None for tensors in found):
                continue
            tensors = set().union(
                *({_ANY_TENSOR} if item is None else item for item in found)
            )
            if not tensors <= pointers.get(name, set()):
                pointers.setdefault(name, set()).update(tensors)
                changed = True
    return pointers


def _copied_fragment(value: ast.expr) -> str | None:
    """The fragment whose elements a ``_FRAGMENT_SUMS`` call ``value`` may
    return as they are: over one thread the helper copies them, where over
    more it sums shuffles (``_device_call``)."""
    if (
        isinstance(value, ast.Call)
        and call_path_str(value.func) in _FRAGMENT_SUMS
        and not _device_call(value)
        and value.args
        and isinstance(value.args[0], ast.Name)
    ):
        return value.args[0].id
    return None


def _at_least_two(count: ast.expr | None) -> bool:
    """Whether ``count`` (of lanes, of threads) is an int of at least 2."""
    return (
        isinstance(count, ast.Constant)
        and type(count.value) is int
        and count.value >= 2
    )


def _allocates_shared(value: ast.expr) -> bool:
    """Whether ``value`` allocates shared memory, which nothing else
    holds."""
    return (
        isinstance(value, ast.Call) and call_path_str(value.func) == _SHARED_ALLOCATION
    )


def _escaped_containers(
    body: list[ast.stmt],
    loaded: frozenset[str],
    parameters: frozenset[str] = frozenset(),
    integers: frozenset[str] = frozenset(),
    walked: Sequence[ast.AST] | None = None,
    parents: dict[int, ast.AST] | None = None,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """The names the kernel uses other than as containers whose elements
    ``_definitions`` sees, the names whose storage another name writes, and
    the containers an element of which is taken as a value (used other than
    as a scalar, ``_scalar_use``).
    The first are the names used in any way but ``c[i]``, ``c.append(v)``,
    an assignment to ``c``, an alias ``d = c`` or ``d = c[None]`` (a view,
    an index with ``None``, a slice or an ellipsis), an item of a list
    display assigned to a name or a value appended to a container, or ``c``
    folded by ``HALF_FOLD_HELPER``: a call taking ``c``, a method or
    attribute of it may write elements the analysis never sees, and so may
    a write through an alias.  The second are the names of an alias group
    (aliases, views, and the containers a name is listed in or appended to,
    unless it is a loaded packet, ``loaded``, an SSA value; transitively)
    that one of them writes or uses in such a way; a store through an index
    chain (``c[i][j] = v``) writes its root.  The kernel's ``parameters``
    are among the second, with every name that may hold the storage of one
    (``_parameter_holders``): two of them may be one tensor, so a store
    into one may write what a name holding the other reads.  ``walked`` and
    ``parents`` are ``body``'s nodes (``_walked``) and their parents
    (``_parents``) where the caller has them."""
    if walked is None:
        walked = _walked(body)
    if parents is None:
        parents = _parents(body, walked)
    # The names indexed somewhere: storage, where a scalar value is not.
    containers = {name for statement in body for name in _subscripted(statement)}
    # The names bound to a list display or appended to.
    lists = {
        target.id
        for node in walked
        if isinstance(node, ast.Assign)
        and isinstance(node.value, (ast.List, ast.Tuple))
        for target in node.targets
        if isinstance(target, ast.Name)
    } | {
        node.func.value.id
        for node in walked
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
        and isinstance(node.func.value, ast.Name)
    }
    escaped: set[str] = set()
    aliases: list[tuple[str, str]] = []
    written: set[str] = set()
    taken: set[str] = set()
    for node in walked:
        if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Load):
            continue
        parent = parents.get(id(node))
        if isinstance(parent, ast.Subscript) and parent.value is node:
            chain = [parent]
            while (
                isinstance(outer := parents.get(id(chain[-1])), ast.Subscript)
                and outer.value is chain[-1]
            ):
                chain.append(outer)
            if not isinstance(chain[-1].ctx, ast.Load):
                written.add(node.id)
                target = parents.get(id(chain[-1]))
                if not (
                    len(chain) == 1
                    and (
                        (
                            isinstance(target, ast.Assign)
                            and target.targets == [chain[0]]
                        )
                        or (
                            isinstance(target, ast.AugAssign)
                            and target.target is chain[0]
                        )
                    )
                ):
                    # A store ``_definitions`` does not record (through
                    # an index chain, an unpacking, a loop target, a
                    # ``del``): what the container holds is not known.
                    escaped.add(node.id)
            elif any(
                _is_view(index) or not _integer_index(index.slice, integers)
                for index in chain
            ):
                # A view: by its index, or by one not known to be an
                # integer (``c[coord]`` with ``coord = None``).
                assign = parents.get(id(chain[-1]))
                if (
                    isinstance(assign, ast.Assign)
                    and assign.value is chain[-1]
                    and len(assign.targets) == 1
                    and isinstance(assign.targets[0], ast.Name)
                ):
                    aliases.append((assign.targets[0].id, node.id))
                else:
                    escaped.add(node.id)
            elif not _scalar_use(chain[-1], parents):
                # ``slot = table[0]``: where the element is storage,
                # what is written through ``slot`` is written into
                # ``table`` (``_storage_followed``).
                taken.add(node.id)
            continue
        if (
            isinstance(parent, ast.Attribute)
            and parent.attr == "append"
            and isinstance(call := parents.get(id(parent)), ast.Call)
            and call.func is parent
        ):
            written.add(node.id)
            statement = parents.get(id(call))
            if not (
                isinstance(statement, ast.Expr) and _appended(statement) is not None
            ):
                # An append inside an expression (``r = c.append(v)``):
                # ``_definitions`` records the statements only.
                escaped.add(node.id)
            continue
        if isinstance(parent, ast.Assign) and parent.value is node:
            if len(parent.targets) == 1 and isinstance(parent.targets[0], ast.Name):
                aliases.append((parent.targets[0].id, node.id))
                continue
        if (
            isinstance(parent, (ast.List, ast.Tuple))
            and isinstance(display_parent := parents.get(id(parent)), ast.Subscript)
            and display_parent.value is parent
        ):
            # An element of a name the display indexes (``(v0, v1)[i]``),
            # read or, through a store, written.
            chain = [display_parent]
            while (
                isinstance(outer := parents.get(id(chain[-1])), ast.Subscript)
                and outer.value is chain[-1]
            ):
                chain.append(outer)
            if not isinstance(chain[-1].ctx, ast.Load):
                written.add(node.id)
                if node.id in lists:
                    # A store into a list that ``_definitions`` does not
                    # record: what the list holds is not known.
                    escaped.add(node.id)
            elif any(
                _is_view(index) or not _integer_index(index.slice, integers)
                for index in chain
            ):
                escaped.add(node.id)
            elif len(chain) == 1 and not _scalar_use(chain[0], parents):
                # ``alias = (items,)[0]``: the element is ``items``.
                assign = parents.get(id(chain[0]))
                if (
                    isinstance(assign, ast.Assign)
                    and assign.value is chain[0]
                    and len(assign.targets) == 1
                    and isinstance(assign.targets[0], ast.Name)
                ):
                    aliases.append((assign.targets[0].id, node.id))
                else:
                    escaped.add(node.id)
            continue
        if (
            isinstance(parent, (ast.List, ast.Tuple))
            and isinstance(assign := parents.get(id(parent)), ast.Assign)
            and assign.value is parent
            and len(assign.targets) == 1
            and isinstance(assign.targets[0], ast.Name)
        ):
            # A container listed shares its storage with the list
            # (``frags = [frag]``), unless a loaded packet.
            if node.id in containers and node.id not in loaded:
                aliases.append((assign.targets[0].id, node.id))
            continue
        if isinstance(parent, ast.Call) and node in parent.args:
            if call_path_str(parent.func) == HALF_FOLD_HELPER:
                continue
            if (
                isinstance(parent.func, ast.Attribute)
                and parent.func.attr == "append"
                and isinstance(parent.func.value, ast.Name)
            ):
                # So does a container appended to one.
                if node.id in containers and node.id not in loaded:
                    aliases.append((parent.func.value.id, node.id))
                continue
        escaped.add(node.id)
    changed = True
    while changed:
        changed = False
        for alias, original in aliases:
            if original not in escaped and (alias in escaped or alias in written):
                escaped.add(original)
                changed = True
    groups: dict[str, set[str]] = {}
    for alias, original in aliases:
        group = groups.get(alias, {alias}) | groups.get(original, {original})
        for name in group:
            groups[name] = group
    holders = _parameter_holders(body, parameters, walked)
    shared = {
        name for name, group in groups.items() if group & (written | escaped | holders)
    }
    taken |= {name for name, group in groups.items() if group & taken}
    return frozenset(escaped), frozenset(shared | holders), frozenset(taken)


def _scalar_use(element: ast.expr, parents: dict[int, ast.AST]) -> bool:
    """Whether the element read ``element`` is used as a scalar: computed
    with, compared, converted by a pure call, or an index of another
    container.  Used any other way (assigned to a name, listed, passed to a
    call with effects, chosen by a conditional expression) it may be storage
    that is then written under another name."""
    parent = parents.get(id(element))
    if isinstance(parent, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.Expr)):
        return True
    if isinstance(parent, ast.IfExp):
        return parent.test is element
    if isinstance(parent, ast.Call):
        if element not in parent.args or not _pure_call(parent):
            return False
        if call_path_str(parent.func) == "operator.getitem":
            # ``operator.getitem(seen[0], i)``: an element of the element,
            # used as the call is, or a view of it.
            if parent.args[0] is not element:
                return True
            index = parent.args[1] if len(parent.args) == 2 else None
            return (
                index is not None
                and not isinstance(index, (ast.Slice, ast.Tuple, ast.Call))
                and not (
                    isinstance(index, ast.Constant) and index.value in (None, Ellipsis)
                )
                and _scalar_use(parent, parents)
            )
        return True
    if isinstance(parent, ast.Attribute):
        return parent.attr == "bitcast"
    if isinstance(parent, ast.Subscript):
        return parent.slice is element
    if isinstance(parent, ast.Tuple):
        # One index of several (``c[i, j]``).
        outer = parents.get(id(parent))
        return isinstance(outer, ast.Subscript) and outer.slice is parent
    return False


def _held_names(value: ast.expr) -> Iterator[str]:
    """The names whose storage ``value`` may be or hold: a name, an element
    or a view of one (an element of a tensor of several dims is a tensor),
    an item of a display, an arm of a conditional or boolean expression.  A
    call or an operation is a value of its own."""
    if isinstance(value, ast.Name):
        yield value.id
    elif isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        for item in value.elts:
            yield from _held_names(item)
    elif isinstance(value, ast.Dict):
        for item in value.values:
            yield from _held_names(item)
    elif isinstance(value, ast.Starred):
        yield from _held_names(value.value)
    elif isinstance(value, ast.IfExp):
        yield from _held_names(value.body)
        yield from _held_names(value.orelse)
    elif isinstance(value, ast.BoolOp):
        for item in value.values:
            yield from _held_names(item)
    elif (container := _indexed(value)) is not None:
        yield from _held_names(container)


def _parameter_holders(
    body: list[ast.stmt],
    parameters: frozenset[str],
    walked: Sequence[ast.AST] | None = None,
) -> set[str]:
    """``parameters`` and the names that may hold the storage of one: a name
    assigned one (``_held_names``: an alias, a view, a display with one in
    it at any depth), a container one is stored into or appended to, and so
    on from those names, in both directions: a parameter stored into
    ``slot`` is in ``seen`` too after ``slot = seen[0]``."""
    holders = set(parameters)
    if not parameters:
        return holders
    if walked is None:
        walked = _walked(body)
    holds: list[set[str]] = []
    for node in walked:
        if isinstance(node, ast.Assign):
            targets = {
                name
                for target in node.targets
                for item in (
                    target.elts
                    if isinstance(target, (ast.List, ast.Tuple))
                    else [target]
                )
                for name in _held_names(item)
            }
            holds.append(targets | set(_held_names(node.value)))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "append"
        ):
            holds.append(
                set(_held_names(node.func.value))
                | {name for item in node.args for name in _held_names(item)}
            )
    changed = True
    while changed:
        changed = False
        for names in holds:
            if names & holders and not names <= holders:
                holders |= names
                changed = True
    return holders


def _is_view(subscript: ast.Subscript) -> bool:
    """Whether ``subscript`` takes a view of its container (an index with
    ``None``, a slice or an ellipsis) rather than one element."""
    index = subscript.slice
    return any(
        isinstance(part, ast.Slice)
        or (isinstance(part, ast.Constant) and part.value in (None, Ellipsis))
        for part in (index.elts if isinstance(index, ast.Tuple) else [index])
    )


class _Abstract(ast.NodeTransformer):
    """Drop what the type and product analyses never read: a scalar load's
    address offsets (``(t.iterator + i).load()`` becomes
    ``t.iterator.load()``), subscript indices (an element's becomes 0, a
    view's ``None``; ``integers``: ``_integer_names``) and select tests."""

    def __init__(self, integers: frozenset[str]) -> None:
        self.integers = integers

    def visit_Call(self, node: ast.Call) -> ast.expr:
        tensor = _scalar_load_tensor(node)
        if tensor is None:
            self.generic_visit(node)
            return node
        load = expr_from_string(f"{tensor}.iterator.load()")
        assert isinstance(load, ast.expr)
        return load

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        node.value = self.visit(node.value)
        # (a view stays one, ``c[None]`` or an index not known to be an
        # integer: it is storage, not an element)
        element = not _is_view(node) and _integer_index(node.slice, self.integers)
        node.slice = ast.Constant(value=0 if element else None)
        return node

    def visit_IfExp(self, node: ast.IfExp) -> ast.expr:
        node.body = self.visit(node.body)
        node.orelse = self.visit(node.orelse)
        node.test = ast.Constant(value=True)
        return node


def _inline(
    value: ast.expr, local: dict[str, ast.expr], integers: frozenset[str]
) -> ast.expr:
    """``value``, abstracted (``_Abstract``), with the names of ``local``
    replaced by their values, or without the replacement when that grows past
    ``_INLINE_LIMIT`` nodes (its names then stand for every value the kernel
    gives them)."""
    abstract = _Abstract(integers).visit(deep_clone(value))
    assert isinstance(abstract, ast.expr)
    if not any(
        isinstance(node, ast.Name) and node.id in local for node in ast.walk(abstract)
    ):
        return abstract
    inlined = substitute_names(deep_clone(abstract), local, clone=deep_clone)
    if sum(1 for _ in ast.walk(inlined)) > _INLINE_LIMIT:
        return abstract
    return inlined


def _stored_key(name: str) -> str:
    """The ``_definitions`` key of what the kernel stores into ``name[...]``."""
    return f"{name}[]"


class _Half(NamedTuple):
    """A 16-bit float lane that is widened to fp32: its type and its source
    text (of a widened lane that a fragment holds, the element's)."""

    type: str
    lane: str


class _Kinds:
    """Which expressions of a loop body are DSL fp32 values: ``local``
    assignments of the body first, then the kernel's ``definitions``."""

    def __init__(
        self,
        local: dict[str, ast.expr],
        definitions: dict[str, list[ast.expr]],
        lane: str,
        tensor_dtypes: Mapping[str, str] | None = None,
        escaped: frozenset[str] = frozenset(),
        constexpr_indices: frozenset[str] = frozenset(),
        accounted: frozenset[str] = frozenset(),
        unpacked: Mapping[str, list[ast.expr]] | None = None,
        summaries: dict[str, frozenset[str]] | None = None,
    ) -> None:
        self.local = local
        self.definitions = definitions
        self.lane = lane
        self.tensor_dtypes = tensor_dtypes or {}
        self.escaped = escaped
        self.constexpr_indices = constexpr_indices
        self.accounted = accounted
        self.unpacked = unpacked or {}
        # (``constants``: of the kernel's names, of the loop body's locals,
        # and of the names being settled)
        self.summaries: dict[str, frozenset[str]] = (
            {} if summaries is None else summaries
        )
        self.local_summaries: dict[str, frozenset[str]] = {}
        self.pending: dict[str, frozenset[str]] = {}
        # Whether each fp32 fragment holds widened bf16 lanes alone (a cycle
        # of fragments proves nothing).
        self.widened = _Fixpoint(False, self._holds_widened_lanes)
        # The same of each 16-bit type, and the lane that each local widens
        # (``widened_lane``).
        self.holds_halves = _Fixpoint(False, self._holds_halves)
        self.halves: dict[str, _Half | None] = {}
        self.cache: dict[str, str | None] = {}
        self.resolving: set[str] = set()
        self._kernel_wide: _Kinds | None = None

    def kernel_wide(self) -> _Kinds:
        """These kinds without the loop body's own assignments, for the
        values stored into register fragments (``_definitions`` reads them
        in the stores' blocks)."""
        if not self.local:
            return self
        if self._kernel_wide is None:
            self._kernel_wide = _Kinds(
                {},
                self.definitions,
                "",
                self.tensor_dtypes,
                self.escaped,
                self.constexpr_indices,
                self.accounted,
                self.unpacked,
                self.summaries,
            )
        return self._kernel_wide

    def constants(self, name: str) -> frozenset[str]:
        """What ``name`` may be as a constant when the kernel is traced
        (``_constants``): what a value of it may be, or an item of what it
        is unpacked from; not plain where it has several values that may
        all be constants and none of them updates it.  A local of the loop
        body has its one value
        there; the kernel's names are settled once, to a fixpoint over the
        names their values read (``_settle``)."""
        if name in self.local:
            if name not in self.local_summaries:
                # (no local reads itself: it would be a running value)
                self.local_summaries[name] = _NO_CONSTANT
                self.local_summaries[name] = _constants(self.local[name], self)
            return self.local_summaries[name]
        wide = self.kernel_wide()
        if name in wide.pending:
            return wide.pending[name]
        if name not in wide.summaries:
            wide._settle(name)
        return wide.summaries[name]

    def _settle(self, name: str) -> None:
        """Fill ``summaries`` for ``name`` and every name and container
        (``_stored_key``) its values read."""
        reached: list[str] = []
        stack = [name]
        seen: set[str] = set()
        while stack:
            current = stack.pop()
            if current in seen or current in self.summaries:
                continue
            seen.add(current)
            reached.append(current)
            for value in (
                *self.definitions.get(current, ()),
                *self.unpacked.get(current, ()),
            ):
                for node in ast.walk(value):
                    if isinstance(node, ast.Name):
                        stack.extend((node.id, _stored_key(node.id)))
        self.pending = dict.fromkeys(reached, _NO_CONSTANT)
        # (what a name reads first, as far as the order found says)
        reached.reverse()
        changed = True
        while changed:
            changed = False
            for current in reached:
                values = self.definitions.get(current, ())
                parts = [_constants(value, self) for value in values]
                parts.extend(
                    # An item of a display; what a call returns; or the
                    # index of a loop, a number in each trip that is traced
                    # or that LLVM unrolls or peels, and an item of anything
                    # else: a constant of unknown value.
                    frozenset().union(*(_constants(item, self) for item in source.elts))
                    if isinstance(source, (ast.List, ast.Tuple))
                    else _constants(source, self)
                    if isinstance(source, ast.Call) and not _is_range(source)
                    else _ANY_CONSTANT
                    for source in self.unpacked.get(current, ())
                )
                tags = frozenset().union(*parts)
                if not current.endswith("[]") and (
                    current in self.constexpr_indices
                    # (which of several constants reaches a read is not
                    # followed; a running value, which a value of its own
                    # updates, is what those may be)
                    or (
                        len(parts) > 1
                        and all(parts)
                        and not any(current in names_read(value) for value in values)
                    )
                    or (
                        not tags
                        and self.kind(ast.Name(id=current, ctx=ast.Load()))
                        in (_PY_INT, _PY_FLOAT)
                    )
                ):
                    tags |= _ANY_CONSTANT
                if tags != self.pending[current]:
                    self.pending[current] = tags
                    changed = True
        self.summaries.update(self.pending)
        self.pending = {}

    def element_constants(self, container: str) -> frozenset[str]:
        """What an element of ``container`` may be as a constant: what the
        kernel stores into it and nothing else where its elements are
        accounted for (``_followed_containers``) or it is a tensor the
        caller passes, whose other elements are memory reads (module
        docstring, "Device values").  The module's data and any other
        container may hold anything."""
        stored = self.constants(_stored_key(container))
        if container in self.accounted or not (
            container in self.definitions or container in self.constexpr_indices
        ):
            return stored
        return stored | _ANY_CONSTANT

    def load_dtype(self, node: ast.Call) -> str | None:
        """The element type of a scalar load's tensor argument."""
        tensor = _scalar_load_tensor(node)
        return None if tensor is None else self.tensor_dtypes.get(tensor)

    def bf16_lane(self, node: ast.expr) -> bool:
        """Whether ``node`` is a bf16 value the loop body computes (a lane,
        not a loop invariant)."""
        if isinstance(node, ast.Name):
            value = self.local.get(node.id)
            return value is not None and self._resolve(
                f"bf16 {node.id}", lambda: self.bf16_lane(value)
            )
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            return self.fragment_type(node.value.id) == _BF16_CTOR
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "bitcast"
                and len(node.args) == 1
            ):
                return call_path_str(node.args[0]) == _BF16_CTOR
            return (
                call_path_str(node.func) == _BF16_CTOR
                or self.load_dtype(node) == _BF16_CTOR
            )
        return False

    def widened_bf16_lane(self, node: ast.expr) -> bool:
        """Whether ``node`` is a bf16 lane widened to fp32, directly, through
        the body's names or through an fp32 fragment that holds only such
        values.  ptxas reads the bf16 half of a register straight into a
        scalar add (``FHADD.BF16``); a packed add needs both lanes widened
        first, two more instructions per pair."""
        if isinstance(node, ast.Name):
            value = self.local.get(node.id)
            return value is not None and self._resolve(
                f"widened {node.id}", lambda: self.widened_bf16_lane(value)
            )
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            tensor = node.value.id
            if self.fragment_type(tensor) != _FP32_CTOR:
                return False
            return self.kernel_wide().widened(tensor)
        if (
            isinstance(node, ast.Call)
            and call_path_str(node.func) == _FP32_CTOR
            and len(node.args) == 1
        ):
            (operand,) = node.args
            return self.bf16_lane(operand) or (
                self.kind(operand) == _F32 and self.widened_bf16_lane(operand)
            )
        return False

    def _holds_widened_lanes(self, tensor: str) -> bool:
        """Whether every value the kernel stores into the fp32 fragment
        ``tensor`` is a widened bf16 lane (of these kernel-wide kinds)."""
        stored = self.definitions.get(_stored_key(tensor), [])
        return bool(stored) and all(map(self.widened_bf16_lane, stored))

    def local_value(self, node: ast.expr) -> ast.expr:
        """What the loop body computes under the name ``node``; ``node`` where
        it is no name of the body.  (No local reads itself: it would be a
        running value.)"""
        while isinstance(node, ast.Name) and node.id in self.local:
            node = self.local[node.id]
        return node

    def half_lane(self, node: ast.expr) -> str | None:
        """The type of ``node`` when it is a 16-bit float the loop body
        computes (a lane, not a loop invariant), else None."""
        node = self.local_value(node)
        path = None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            path = self.fragment_type(node.value.id)
        elif isinstance(node, ast.Call):
            path = call_path_str(node.func)
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "bitcast"
                and len(node.args) == 1
            ):
                path = call_path_str(node.args[0])
            elif path not in _HALF_CTORS:
                path = self.load_dtype(node)
        return path if path in _HALF_CTORS else None

    def widened_lane(self, node: ast.expr) -> _Half | None:
        """The 16-bit lane that ``node`` widens to fp32: directly, through the
        body's names, an fp32 conversion of it or an operation NVVM folds away
        (``x * 1``), or as an element of an fp32 fragment that holds only such
        lanes of one type.  None for any other value.  (Unlike
        ``widened_bf16_lane`` it asks for no type: what a cycle of names is typed
        as depends on the one asked for first, and what pairs on that.)"""
        names: list[str] = []
        half: _Half | None = None
        while True:
            if isinstance(node, ast.Name):
                if node.id not in self.local or node.id in self.halves:
                    half = self.halves.get(node.id)
                    break
                names.append(node.id)
                node = self.local[node.id]
            elif isinstance(node, ast.BinOp):
                operand = _folds_to_operand(node, self)
                if operand is None:
                    break
                node = operand
            elif _is_call(node, _FP32_CTOR, 1):
                assert isinstance(node, ast.Call)
                (operand,) = node.args
                if (type_ := self.half_lane(operand)) is not None:
                    half = _Half(type_, ast.unparse(operand))
                    break
                node = operand
            else:
                if (
                    isinstance(node, ast.Subscript)
                    and isinstance(node.value, ast.Name)
                    and self.fragment_type(node.value.id) == _FP32_CTOR
                ):
                    wide = self.kernel_wide()
                    for type_ in sorted(_HALF_CTORS):
                        if wide.holds_halves(f"{type_} {node.value.id}"):
                            half = _Half(type_, ast.unparse(node))
                break
        self.halves.update(dict.fromkeys(names, half))
        return half

    def _holds_halves(self, key: str) -> bool:
        """Whether every value the kernel stores into the fp32 fragment of
        ``key`` (``<type> <fragment>``) is a widened lane of that 16-bit type
        (of these kernel-wide kinds)."""
        type_, tensor = key.split()
        stored = self.definitions.get(_stored_key(tensor), [])
        return bool(stored) and all(
            (half := self.widened_lane(value)) is not None and half.type == type_
            for value in stored
        )

    def fragment_type(self, tensor: str) -> str | None:
        """The element type of the register fragment ``tensor`` when every
        allocation of it gives the same one, and of the list of a sweep's
        values (``carry_unrolled_sweeps``) when all of them have the same
        one."""
        if tensor.startswith(SWEEP_LIST_PREFIX):
            return self.kernel_wide().list_type(tensor)
        types = {
            call_path_str(value.args[1])
            if isinstance(value, ast.Call)
            and call_path_str(value.func) == _RMEM_TENSOR
            and len(value.args) == 2
            else None
            for value in self.definitions.get(tensor, [])
        }
        return types.pop() if len(types) == 1 else None

    def list_type(self, name: str) -> str | None:
        key = f"list {name}"
        if name in self.escaped or key in self.resolving:
            return None
        if key not in self.cache:
            self.resolving.add(key)
            types = {
                _FP32_CTOR if self.kind(value) == _F32 else self.half_lane(value)
                for value in self.definitions.get(_stored_key(name), [])
            }
            self.resolving.discard(key)
            self.cache[key] = types.pop() if len(types) == 1 else None
        return self.cache[key]

    def _resolve(self, key: str, compute: Callable[[], bool]) -> bool:
        """``compute()``, or False when ``key`` is already being resolved
        (a cycle proves nothing)."""
        if key in self.resolving:
            return False
        self.resolving.add(key)
        try:
            return compute()
        finally:
            self.resolving.discard(key)

    def values(self, name: str) -> list[ast.expr]:
        if name in self.local:
            return [self.local[name]]
        return self.definitions.get(name, [])

    def name(self, name: str) -> str | None:
        if name == self.lane:
            return _PY_INT
        if name in self.cache:
            return self.cache[name]
        if name in self.resolving:
            return None
        values = self.values(name)
        if not values:
            return None
        self.resolving.add(name)
        kinds = {self.kind(value) for value in values}
        self.resolving.discard(name)
        result = kinds.pop() if len(kinds) == 1 else None
        self.cache[name] = result
        return result

    def kind(self, node: ast.expr) -> str | None:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return None
            if isinstance(node.value, float):
                return _PY_FLOAT
            return _PY_INT if isinstance(node.value, int) else None
        if isinstance(node, ast.Name):
            return self.name(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.kind(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            kinds = {self.kind(node.left), self.kind(node.right)}
            if None in kinds:
                return None
            if _F32 in kinds:
                return _F32
            if isinstance(node.op, ast.Div) or _PY_FLOAT in kinds:
                return _PY_FLOAT
            return _PY_INT
        if isinstance(node, ast.IfExp):
            kinds = {self.kind(node.body), self.kind(node.orelse)}
            return _F32 if _F32 in kinds and kinds <= {_F32, _PY_FLOAT} else None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            # An element of an fp32 register fragment or list.
            return _F32 if self.fragment_type(node.value.id) == _FP32_CTOR else None
        if isinstance(node, ast.Call):
            path = call_path_str(node.func)
            if path == _FP32_CTOR:
                return _F32
            if path == "_cute_scalar_policy_load":
                return (
                    _F32
                    if len(node.args) > 1 and call_path_str(node.args[1]) == _FP32_CTOR
                    else None
                )
            if path in _FP32_RESULT_CALLS:
                return (
                    _F32
                    if any(self.kind(argument) == _F32 for argument in node.args)
                    else None
                )
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "bitcast"
                and len(node.args) == 1
                and call_path_str(node.args[0]) == _FP32_CTOR
            ):
                return _F32
            if self.load_dtype(node) == _FP32_CTOR:
                return _F32
        return None


# What a constant operand lets NVVM fold (``_constants``): ±1, a zero of
# either sign, another power of two (its reciprocal is exact), any other
# constant, and one of unknown value, which may be any of them.
_ONE = "one"
_PLUS_ZERO = "+0"
_MINUS_ZERO = "-0"
_POWER_OF_TWO = "power of two"
_OTHER = "other"
_UNKNOWN = "unknown"
_NO_CONSTANT: frozenset[str] = frozenset()
_ANY_CONSTANT = frozenset({_UNKNOWN})
_ZEROS = frozenset({_PLUS_ZERO, _MINUS_ZERO})
# The device producers that are calls (module docstring, "Device values"):
# each returns a device value whatever its operands are.
_DEVICE_CALLS = frozenset(
    {
        # The indices of the thread and of its block, read from the
        # special registers.
        "cute.arch.thread_idx",
        "cute.arch.block_idx",
        "cute.arch.lane_idx",
        "cute.arch.warp_idx",
        "cute.arch.block_idx_in_cluster",
        # A shuffle, the register of another lane.
        "cute.arch.shuffle_sync",
        "cute.arch.shuffle_sync_up",
        "cute.arch.shuffle_sync_down",
        "cute.arch.shuffle_sync_bfly",
        # A load with a cache policy (``l2_policy``).
        "_cute_scalar_policy_load",
        # The reductions over the warps of a group or of a cluster, which
        # read their result from shared memory behind a barrier, or shuffle
        # it over a whole warp (``reduce_helpers``).
        "_cute_grouped_reduce_shared_two_stage",
        "_cute_grouped_reduce_block",
        "_cute_grouped_reduce_cluster",
        # Inline PTX, through which NVVM folds nothing
        # (``inline_asm_helpers``).
        "_cute_inline_asm_elementwise",
    }
)
# The reduction of several partials at once, each over the threads of a group,
# through shared memory (``reduce_helpers``).
_COLUMN_REDUCTION = "_cute_grouped_reduce_shared_columns"
# The shuffle reductions of the DSL: over one lane each returns its operand.
_WARP_REDUCTION = "cute.arch.warp_reduction"
_WARP_REDUCTIONS = frozenset(
    {_WARP_REDUCTION, f"{_WARP_REDUCTION}_max", f"{_WARP_REDUCTION}_sum"}
)
# The reduction over the lanes of a group within a warp: over one lane it
# returns its operand too, with the identities of masked lanes combined in.
_GROUPED_WARP_REDUCTION = "_cute_grouped_reduce_warp"
# The functions of their operands besides the pure calls: a device value
# where an operand is one.
_OPERAND_FUNCTIONS = _COMPARISON_CALLS | {"max", "min"}
# The arithmetic of ``_arithmetic``: any other operator (a power, which is 1
# for a zero exponent whatever its base) gives a constant of unknown value.
_ARITHMETIC_OPERATORS = (*_INTEGER_OPERATORS, ast.Div)
# The extrema a warp reduction's combine may call.
_EXTREMA = frozenset(
    {
        "cute.arch.fmax",
        "cute.arch.fmin",
        "cute.math.max",
        "cute.math.min",
        "max",
        "min",
    }
)


def _tag(value: float) -> str:
    """The fold the constant ``value`` allows, as fp32."""
    value = _as_f32(value)
    if value in (1.0, -1.0):
        return _ONE
    if value == 0:
        return _MINUS_ZERO if math.copysign(1.0, value) < 0 else _PLUS_ZERO
    return _POWER_OF_TWO if _exact_reciprocal(value) else _OTHER


def _number_tags(value: float) -> frozenset[str]:
    """What the Python number ``value`` may be as a constant: its fp32 tag,
    and, where fp32 rounds it to a zero or to ±1 that it is not, a constant
    of unknown value too, since Python arithmetic and a conversion to
    another type see the number itself (``1e-50 / 1e-50`` is 1,
    ``cutlass.Boolean(1e-50)`` is True, ``int(0.99999999)`` is 0)."""
    tag = _tag(value)
    if tag in (_ONE, *_ZEROS) and _as_f32(value) != value:
        return frozenset({tag, _UNKNOWN})
    return frozenset({tag})


def _converted(tags: frozenset[str], path: str) -> frozenset[str]:
    """``tags`` of a constant after the conversion ``path``.  A truth value
    is 1 unless the constant is a zero.  In an integer and in a 16-bit or
    wider float, ±1 and the zeros stay what they are (an integer has one
    zero), and a power of two stays one where the type has the exponents
    of fp32 (bf16, tf32); any other value may round to anything, and so
    may every value in the 8- and 4-bit formats."""
    if path in (_FP32_CTOR, _FP64_CTOR, "float"):
        return tags
    if path == "cutlass.Boolean":
        return frozenset(
            _PLUS_ZERO if tag in _ZEROS else tag if tag == _UNKNOWN else _ONE
            for tag in tags
        )
    integer = path in _INTEGER_TYPES or path == "int"
    wide = path in (_BF16_CTOR, "cutlass.TFloat32")
    if not (integer or wide or path == "cutlass.Float16"):
        return _ANY_CONSTANT if tags else _NO_CONSTANT
    return frozenset(
        tag
        if tag == _ONE or (tag == _POWER_OF_TWO and wide)
        else _PLUS_ZERO
        if tag == _PLUS_ZERO or (tag == _MINUS_ZERO and integer)
        else _MINUS_ZERO
        if tag == _MINUS_ZERO
        else _UNKNOWN
        for tag in tags
    )


def _arithmetic(
    op: ast.operator, left: frozenset[str], right: frozenset[str]
) -> frozenset[str]:
    """What ``left op right`` may be for constants of these kinds.  Only a
    zero decides it (a running sum starts at one): a sum or a difference
    with a zero is the other operand, a product with one a zero, a quotient
    of one a zero and by one an infinity or a NaN.  Any other arithmetic
    gives a constant of unknown value."""
    zeros = (_PLUS_ZERO, _MINUS_ZERO)
    result: set[str] = set()
    for a in left:
        for b in right:
            if isinstance(op, (ast.Add, ast.Sub)) and a in zeros and b in zeros:
                # -0.0 only from -0.0 + -0.0 and -0.0 - +0.0.
                minus = _MINUS_ZERO if isinstance(op, ast.Add) else _PLUS_ZERO
                negative = a == _MINUS_ZERO and b == minus
                result.add(_MINUS_ZERO if negative else _PLUS_ZERO)
            elif isinstance(op, (ast.Add, ast.Sub)) and (a in zeros or b in zeros):
                # (the other operand, or its negation, which is of its kind)
                result.add(a if b in zeros else b)
            elif isinstance(op, ast.Div) and b in zeros:
                result.add(_OTHER)
            elif isinstance(op, (ast.Mult, ast.Div)) and (a in zeros or b in zeros):
                # (a zero of either sign; by an infinity or a NaN, a NaN)
                result.update(zeros)
                if {a, b} & {_OTHER, _UNKNOWN}:
                    result.add(_OTHER)
            else:
                result.add(_UNKNOWN)
    return frozenset(result)


def _same(left: ast.expr, right: ast.expr) -> bool:
    """Whether the two expressions are spelled the same, so that they are
    one value where they have no effect between them."""
    return ast.dump(left) == ast.dump(right)


def _decided(
    node: ast.BinOp, left: frozenset[str], right: frozenset[str]
) -> frozenset[str]:
    """What the integer arithmetic ``node`` of a device value may be as a
    constant because one operand decides it alone (``left`` and ``right``:
    what its operands may be).  A value combined with itself: ``x - x``,
    ``x ^ x`` and ``x % x`` are 0 and ``x // x`` is 1.  A constant that may
    be a zero or -1: ``x * 0``, ``x & 0`` and ``0 // x`` are 0, ``x % 1`` is
    0, ``x | -1`` is -1.  A sum or a difference with a constant, and ``x ^
    c``, take as many values as ``x`` does."""
    op = node.op
    if _same(node.left, node.right):
        if isinstance(op, (ast.Sub, ast.BitXor, ast.FloorDiv, ast.Mod)):
            return _ANY_CONSTANT
        return _NO_CONSTANT
    if bool(left) == bool(right):
        return _NO_CONSTANT
    constant = left or right
    zero = bool(constant & (_ZEROS | {_UNKNOWN}))
    unit = bool(constant & {_ONE, _UNKNOWN})
    if isinstance(op, (ast.Mult, ast.BitAnd)):
        decided = zero
    elif isinstance(op, ast.BitOr):
        return frozenset({_ONE}) if unit else _NO_CONSTANT
    elif isinstance(op, ast.Mod):
        decided = zero if left else unit
    elif isinstance(op, (ast.FloorDiv, ast.Div, ast.LShift, ast.RShift)):
        decided = bool(left) and zero
    else:
        decided = False
    return frozenset({_PLUS_ZERO}) if decided else _NO_CONSTANT


def _constants(node: ast.expr, kinds: _Kinds) -> frozenset[str]:
    """What ``node`` may be as a constant when the kernel is traced
    (``_tag``; ``_UNKNOWN`` for a value that is not plain to see): empty
    where it is shown to be a device value on every path (module docstring,
    "Device values").

    A device value is one of the producers (``_produced``: a load, an
    index of the thread, a shuffle, a reduction read from shared memory,
    inline PTX), a parameter the launch passes, an element of a packet, of
    a tensor the caller passes or of a container the kernel fills with
    device values (``_Kinds.element_constants``), or a function of a device
    value: a conversion, a bitcast, arithmetic, a comparison, an extremum
    or a pure call of one, and a selection on one unless both arms may be
    constants.

    A constant is a literal, arithmetic, a comparison, a conversion or a
    pure call of constants, an arm of a conditional expression that a
    constant decides, an operand of a boolean expression (which is one of
    its operands), and an item of an indexed display.  A name may be one
    where a value of it may (``_Kinds.constants``: the value that reaches a
    read is not followed), and an element of a container where the kernel
    stores one into it.  Anything else is a constant of unknown value: the
    index of a loop, an attribute, a lambda, and every call that is not
    named here, a function of ``cute.arch`` and a runtime helper
    included."""
    bits = _fp32_bits(node)
    if bits is not None:
        return frozenset({_tag(struct.unpack("f", struct.pack("I", bits))[0])})

    def constants(part: ast.expr) -> frozenset[str]:
        return _constants(part, kinds)

    def function_of(operands: list[ast.expr]) -> frozenset[str]:
        # (of constants it is one, of unknown value; of a device value none)
        return _ANY_CONSTANT if all(map(constants, operands)) else _NO_CONSTANT

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, (bool, int, float)):
            return _number_tags(value)
        return frozenset({_OTHER})
    if isinstance(node, ast.Name):
        return kinds.constants(node.id)
    if isinstance(node, ast.UnaryOp):
        tags = constants(node.operand)
        if isinstance(node.op, ast.UAdd):
            return tags
        if isinstance(node.op, ast.USub):
            flipped = {_PLUS_ZERO: _MINUS_ZERO, _MINUS_ZERO: _PLUS_ZERO}
            negated = {flipped.get(tag, tag) for tag in tags}
            if kinds.kind(node.operand) not in (_F32, _PY_FLOAT):
                # (an integer has one zero, which its negation is too)
                negated |= tags & _ZEROS
            return frozenset(negated)
        return _ANY_CONSTANT if tags else _NO_CONSTANT
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ARITHMETIC_OPERATORS):
            return _ANY_CONSTANT
        left, right = constants(node.left), constants(node.right)
        tags = _arithmetic(node.op, left, right)
        if kinds.kind(node) not in (_F32, _PY_FLOAT):
            # (no floating-point arithmetic, for all the pass knows)
            tags |= _decided(node, left, right)
        return tags
    if isinstance(node, ast.Compare):
        if len(node.comparators) == 1 and _same(node.left, node.comparators[0]):
            # (a value compared with itself)
            return _ANY_CONSTANT
        return function_of([node.left, *node.comparators])
    if isinstance(node, ast.IfExp):
        body, orelse = constants(node.body), constants(node.orelse)
        if constants(node.test) or (body and orelse):
            # (a constant decides it, or a select of two constants folds
            # where they are one)
            return body | orelse
        return _NO_CONSTANT
    if isinstance(node, ast.BoolOp):
        # It is one of its operands: the first that decides it, also where
        # a device value stands before that one (``mask or 1`` is 1 for a
        # truth value ``mask``, ``mask and 0`` is 0).
        return frozenset().union(*map(constants, node.values))
    if isinstance(node, ast.Subscript):
        base = node.value
        if isinstance(base, (ast.List, ast.Tuple)):
            return frozenset().union(*map(constants, base.elts))
        return _element_constants(base, kinds)
    if isinstance(node, ast.Call):
        func = node.func
        path = call_path_str(func)
        operands = [*node.args, *(keyword.value for keyword in node.keywords)]
        if isinstance(func, ast.Attribute) and func.attr == "bitcast":
            return _ANY_CONSTANT if constants(func.value) else _NO_CONSTANT
        if path is not None and (
            path in _PURE_CALLS or path.startswith(_PURE_CALL_PREFIXES)
        ):
            return function_of(operands) if operands else _ANY_CONSTANT
        produced = _produced(node, path, kinds)
        if produced is not None:
            return produced
        if path is not None and (path in _SCALAR_TYPES or path in ("float", "int")):
            if len(operands) != 1:
                return function_of(operands)
            (operand,) = operands
            if isinstance(operand, ast.Constant) and isinstance(operand.value, str):
                # (``float('-inf')``)
                try:
                    return _converted(_number_tags(float(operand.value)), path)
                except ValueError:
                    return _ANY_CONSTANT
            return _converted(constants(operand), path)
        if path in _OPERAND_FUNCTIONS and operands:
            return function_of(operands)
    # An attribute, a lambda, and every call not named above: a builtin
    # whose result its operands' values do not decide (``len``), a function
    # of ``cute.arch`` or a runtime helper that may return a constant or
    # its operand, a method.
    return _ANY_CONSTANT


def _element_constants(container: ast.expr, kinds: _Kinds) -> frozenset[str]:
    """What an element of the value ``container`` may be as a constant: of a
    name, what ``_Kinds.element_constants`` gives; of an item of an indexed
    display, of an arm of a conditional expression and of an operand of a
    boolean one, what an element of any of those may be (a lane of one of
    several packets); of anything else, a constant of unknown value unless
    that is a device value (``cute.arch.thread_idx()[0]``)."""
    if isinstance(container, ast.Name):
        return kinds.element_constants(container.id)
    if isinstance(container, ast.Subscript) and isinstance(
        container.value, (ast.List, ast.Tuple)
    ):
        parts = container.value.elts
    elif isinstance(container, ast.IfExp):
        parts = [container.body, container.orelse]
    elif isinstance(container, ast.BoolOp):
        parts = container.values
    else:
        return _ANY_CONSTANT if _constants(container, kinds) else _NO_CONSTANT
    return frozenset().union(*(_element_constants(part, kinds) for part in parts))


def _produced(node: ast.Call, path: str | None, kinds: _Kinds) -> frozenset[str] | None:
    """What the call ``node`` (at ``path``) may be as a constant where it is
    a device producer or reads one (module docstring, "Device values"),
    else None.

    A scalar load reads an element of its tensor, and the extremum of a
    packet's lanes is one of them: what the kernel stores there, or a
    memory read.  A device call returns device values whatever it is given
    (``_device_call``).  A shuffle reduction that is none returns its
    operand, over one lane, or anything, with a combine the pass does not
    know."""
    tensor = _scalar_load_tensor(node)
    if tensor is not None:
        return kinds.element_constants(tensor)
    if _device_call(node):
        return _NO_CONSTANT
    if path == HALF_FOLD_HELPER and node.args and isinstance(node.args[0], ast.Name):
        return kinds.element_constants(node.args[0].id)
    if path in _WARP_REDUCTIONS:
        if not (node.args and _combines_lanes(node, path)):
            return _ANY_CONSTANT
        return _constants(node.args[0], kinds)
    if path == _GROUPED_WARP_REDUCTION and node.args:
        # Its operand, as it is or with an identity added to it (a ``-0.0``
        # becomes ``+0.0``), or a shuffle reduction of it.
        tags = _constants(node.args[0], kinds)
        return tags | _arithmetic(ast.Add(), tags, frozenset({_PLUS_ZERO}))
    return None


def _device_call(node: ast.Call) -> bool:
    """Whether the call ``node`` returns device values whatever its operands
    are (module docstring, "Device values"): a packet load; one of the
    ``_DEVICE_CALLS``; a shuffle reduction over more than one lane, which
    combines its operand with the registers of other lanes by a sum, an
    extremum or a bitwise operation; the sums of a fragment's elements over
    more than one thread, sums of shuffles or of reads of shared memory;
    and a column reduction each result of which folds at least one read of
    shared memory."""
    path = call_path_str(node.func)
    if loads_packet(node) or path in _DEVICE_CALLS:
        return True
    if path in _WARP_REDUCTIONS:
        return bool(node.args) and _combines_lanes(node, path) and _shuffles(node)
    keywords = {keyword.arg: keyword.value for keyword in node.keywords}
    if path in _FRAGMENT_SUMS:
        threads = node.args[1] if len(node.args) > 1 else None
        return _at_least_two(keywords.get("threads", threads))
    if path == _COLUMN_REDUCTION:
        # ``group_span // pre`` reads by the fold it has unless it is told
        # another, of siblings ``pre`` threads apart; else, and over
        # consecutive threads, a read for each of ``group_span // 32`` warps.
        pre, span = keywords.get("pre"), keywords.get("group_span")
        if not (
            isinstance(pre, ast.Constant)
            and isinstance(span, ast.Constant)
            and type(pre.value) is int
            and type(span.value) is int
            and pre.value >= 1
        ):
            return False
        if "fold" not in keywords and pre.value > 1:
            return span.value >= pre.value
        return span.value >= 32
    return False


def _shuffles(node: ast.Call) -> bool:
    """Whether the DSL's warp reduction ``node`` runs over more than one
    lane, so that it combines its operand with a shuffle of it: its
    ``threads_in_group`` is an int of at least 2, or is left to the DSL's
    default, a warp.  ``cute.arch.warp_reduction`` halves that count for
    its first offset and skips the shuffles where the offset is 0."""
    for keyword in node.keywords:
        if keyword.arg == "threads_in_group":
            return _at_least_two(keyword.value)
    return True


def _reduction_combine(node: ast.Call) -> ast.expr | None:
    """The combine the DSL's warp reduction ``node`` is given, as its ``op``
    keyword or its second argument; None where it is left to the DSL."""
    return next(
        (keyword.value for keyword in node.keywords if keyword.arg == "op"),
        node.args[1] if len(node.args) > 1 else None,
    )


def _combines_lanes(node: ast.Call, path: str | None) -> bool:
    """Whether the DSL's warp reduction ``node`` (at ``path``) combines two
    lanes by an operation of both that the pass knows: a sum, an extremum
    or a bitwise operation.  The combine is the ``op`` keyword or the
    second argument, else the DSL's own (``warp_reduction_sum`` adds,
    ``warp_reduction_max`` takes the maximum): an extremum helper, or a
    lambda of the two lanes' values whose body is that operation of the
    two."""
    combine = _reduction_combine(node)
    if combine is None:
        return path != _WARP_REDUCTION
    if isinstance(combine, ast.Name):
        return combine.id in ("_cute_nan_max", "_cute_nan_min")
    if not (
        isinstance(combine, ast.Lambda)
        and len(combine.args.args) == 2
        and not combine.args.posonlyargs
    ):
        return False
    body = combine.body
    if isinstance(body, ast.BinOp) and isinstance(
        body.op, (ast.Add, ast.BitOr, ast.BitAnd, ast.BitXor)
    ):
        operands = [body.left, body.right]
    elif isinstance(body, ast.Call) and call_path_str(body.func) in _EXTREMA:
        operands = body.args[:2]
    else:
        return False
    lanes = sorted(arg.arg for arg in combine.args.args)
    named = sorted(operand.id for operand in operands if isinstance(operand, ast.Name))
    return named == lanes and lanes[0] != lanes[1]


def _fp32_bits(node: ast.expr) -> int | None:
    """The bits of ``cutlass.Int32(n).bitcast(cutlass.Float32)`` (or of a
    ``cutlass.Uint32``), as the printer spells an fp32 constant whose sign
    a literal would lose (negative zero); None for anything else."""
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "bitcast"
        and len(node.args) == 1
        and not node.keywords
        and call_path_str(node.args[0]) == _FP32_CTOR
    ):
        return None
    source = node.func.value
    if not (
        isinstance(source, ast.Call)
        and call_path_str(source.func) in ("cutlass.Int32", "cutlass.Uint32")
        and len(source.args) == 1
        and not source.keywords
    ):
        return None
    bits = source.args[0]
    negative = isinstance(bits, ast.UnaryOp) and isinstance(bits.op, ast.USub)
    if isinstance(bits, ast.UnaryOp) and negative:
        bits = bits.operand
    if not (isinstance(bits, ast.Constant) and type(bits.value) is int):
        return None
    return (-bits.value if negative else bits.value) & 0xFFFFFFFF


def _trace_value(
    node: ast.expr, kinds: _Kinds, seen: frozenset[str] = frozenset()
) -> int | float | None:
    """The value of the trace-time constant ``node`` when it is plain to
    see (a literal, a sign, a ``cutlass.Float32`` of one, the bits of one,
    a name with that one value), else None; a ``cutlass.Float32`` rounds to
    fp32."""
    bits = _fp32_bits(node)
    if bits is not None:
        return struct.unpack("f", struct.pack("I", bits))[0]
    if isinstance(node, ast.Constant):
        value = node.value
        return (
            value
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            else None
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _trace_value(node.operand, kinds, seen)
        if value is None or isinstance(node.op, ast.UAdd):
            return value
        return -value
    if _is_call(node, _FP32_CTOR, 1):
        assert isinstance(node, ast.Call)
        value = _trace_value(node.args[0], kinds, seen)
        return None if value is None else _as_f32(value)
    if isinstance(node, ast.Name) and node.id not in seen:
        values = kinds.values(node.id)
        if len(values) == 1:
            return _trace_value(values[0], kinds, seen | {node.id})
    return None


def _exact_reciprocal(value: float) -> bool:
    """Whether the fp32 ``value`` has an exact fp32 reciprocal (a power of
    two, either sign): the divisors LLVM turns into a multiply."""
    value = _as_f32(value)
    if value == 0 or not math.isfinite(value):
        return False
    mantissa, _ = math.frexp(abs(value))
    return (
        mantissa == 0.5
        and math.isfinite(_as_f32(1.0 / value))
        and (_as_f32(1.0 / value) != 0)
    )


def _as_f32(value: float) -> float:
    """``value`` rounded to fp32, as a trace-time constant becomes one."""
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _fold_operand(node: ast.BinOp, kinds: _Kinds) -> tuple[ast.expr, bool] | None:
    """``(x, certain)`` when NVVM may fold ``node`` to ``x`` or ``-x``:
    ``x * 1``, ``1 * x``, ``x / 1`` and their ``-1`` forms, ``x + -0.0``,
    ``-0.0 + x``, ``x - 0.0`` and ``-0.0 - x``, whose constant (as fp32)
    LLVM folds away whatever ``x`` holds, so a product reaching a sum
    through one still fuses into it.  ``certain`` is False for an operand
    that may be such a constant (``_constants``) and is not plainly one
    (``_trace_value``): one of unknown value, or one on some path only;
    the lane index of the constexpr loop is one, a different constant in
    each lane."""
    if isinstance(node.op, (ast.Mult, ast.Div)):
        # The unit: on either side of a product, on the right of a quotient.
        sides = [(node.right, node.left)]
        if isinstance(node.op, ast.Mult):
            sides.append((node.left, node.right))
        for constant, operand in sides:
            value = _trace_value(constant, kinds)
            if value is not None and _as_f32(value) in (1.0, -1.0):
                return operand, True
            if _constants(constant, kinds) & {_ONE, _UNKNOWN}:
                return operand, False
        return None
    if not isinstance(node.op, (ast.Add, ast.Sub)):
        return None
    # The zero, and whether it must be -0.0: added on either side, -0.0 (an
    # added +0.0 turns -0.0 into +0.0); subtracted, +0.0, the int 0 too; a
    # -0.0 minus ``x`` is ``-x``.
    if isinstance(node.op, ast.Add):
        sides = [(node.right, node.left, True), (node.left, node.right, True)]
    else:
        sides = [(node.right, node.left, False), (node.left, node.right, True)]
    for constant, operand, negative in sides:
        zero = _MINUS_ZERO if negative else _PLUS_ZERO
        value = _trace_value(constant, kinds)
        if value is not None and _tag(value) == zero:
            return operand, True
        if _constants(constant, kinds) & {zero, _UNKNOWN}:
            return operand, False
    return None


def _plain_constant(node: ast.expr, kinds: _Kinds) -> int | float | None:
    """The trace-time constant that ``node`` plainly is, else None.  As
    ``_trace_value`` tells it, but in a loop, since a chain of names may be
    longer than Python's stack, and by what a name set ahead of the loop read
    there: ``saved = x`` is not the ``x`` that the loop assigns."""
    local: Mapping[str, ast.expr] = kinds.local
    seen: set[str] = set()
    # What is done to the constant, the last first.
    steps: list[Callable[[float], float]] = []
    while True:
        if isinstance(node, ast.Name) and node.id in local:
            node = local[node.id]
        elif isinstance(node, ast.Name):
            values = kinds.definitions.get(node.id, [])
            if len(values) != 1 or node.id in seen:
                return None
            seen.add(node.id)
            local = {}
            node = values[0]
        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.USub, ast.UAdd)
        ):
            if isinstance(node.op, ast.USub):
                steps.append(operator.neg)
            node = node.operand
        elif _is_call(node, _FP32_CTOR, 1):
            assert isinstance(node, ast.Call)
            steps.append(_as_f32)
            node = node.args[0]
        else:
            break
    value = _trace_value(node, kinds)
    if value is not None:
        for step in reversed(steps):
            value = step(value)
    return value


def _fold_sides(node: ast.BinOp) -> list[tuple[ast.expr, ast.expr, str]]:
    """``(constant, x, tag)`` for each side of ``node`` where a constant that
    allows the fold ``tag`` (as fp32) makes it ``x`` or ``-x``."""
    if isinstance(node.op, (ast.Mult, ast.Div)):
        # The unit: on either side of a product, on the right of a quotient.
        sides = [(node.right, node.left, _ONE)]
        if isinstance(node.op, ast.Mult):
            sides.append((node.left, node.right, _ONE))
    elif isinstance(node.op, ast.Add):
        # -0.0 on either side (an added +0.0 turns -0.0 into +0.0).
        sides = [
            (node.right, node.left, _MINUS_ZERO),
            (node.left, node.right, _MINUS_ZERO),
        ]
    elif isinstance(node.op, ast.Sub):
        # +0.0 subtracted, the int 0 too; a -0.0 minus ``x`` is ``-x``.
        sides = [
            (node.right, node.left, _PLUS_ZERO),
            (node.left, node.right, _MINUS_ZERO),
        ]
    else:
        return []
    return sides


def _folds_to_operand(node: ast.BinOp, kinds: _Kinds) -> ast.expr | None:
    """``x`` when NVVM certainly folds ``node`` to it, by a constant that is
    plain to see; None for a fold to ``-x``.  Asks for no type."""
    for constant, operand, tag in _fold_sides(node):
        value = _plain_constant(constant, kinds)
        if value is not None and _tag(value) == tag:
            return None if _negates(node, value, constant) else operand
    return None


def _negates(node: ast.BinOp, value: float, constant: ast.expr) -> bool:
    """Whether the fold of ``node`` by its ``constant`` of this value gives
    ``-x``: ``x * -1``, ``x / -1`` and ``-0.0 - x``."""
    return _as_f32(value) == -1.0 or (
        isinstance(node.op, ast.Sub) and constant is node.left
    )


def _fma_folds(node: ast.Call, kinds: _Kinds) -> frozenset[str]:
    """What LLVM may fold the fma ``node`` into: ``"add"`` for a
    multiplicand of 1 or -1 (``fma(x, 1.0, z)`` is ``x + z``), ``"mul"``
    for an addend of -0.0 (``fma(x, y, -0.0)`` is ``x * y``); an operand
    that may be a constant of unknown value (``_constants``) may be
    either."""
    folds: set[str] = set()
    *multiplicands, addend = node.args
    for constant in multiplicands:
        if _constants(constant, kinds) & {_ONE, _UNKNOWN}:
            folds.add("add")
    if _constants(addend, kinds) & {_MINUS_ZERO, _UNKNOWN}:
        folds.add("mul")
    return frozenset(folds)


class _Products:
    """Whether an expression's value may be a product NVVM can contract."""

    def __init__(self, kinds: _Kinds) -> None:
        self.kinds = kinds
        # Whether each name may be a product and each container may hold
        # one (``holds <container>``): a cycle of names may pass one around.
        self.decided = _Fixpoint(True, self._decide)
        self._kernel_wide: _Products | None = None

    def kernel_wide(self) -> _Products:
        """The analysis without the loop body's own assignments, for the
        values stored into fragments: they are read in the stores' blocks."""
        if not self.kinds.local:
            return self
        if self._kernel_wide is None:
            self._kernel_wide = _Products(self.kinds.kernel_wide())
        return self._kernel_wide

    def holds_product(self, container: str) -> bool:
        """Whether an element of ``container`` may be a product: what the
        kernel puts into it (``_definitions``), or what the packet or
        container it is loaded, allocated or taken from holds.  Anything
        else defining it, or a use that may write it unseen
        (``_escaped_containers``), may give it any element."""
        return container in self.kinds.escaped or self.decided(f"holds {container}")

    def _decide(self, key: str) -> bool:
        """Whether the name ``key`` may be a product, or the container of
        ``holds <container>`` may hold one."""
        kinds = self.kinds
        if not key.startswith("holds "):
            return any(self.may_be_product(value) for value in kinds.values(key))
        container = key.removeprefix("holds ")
        for value in kinds.definitions.get(container, []):
            if isinstance(value, (ast.List, ast.Tuple)) or _fills_container(value):
                continue
            if isinstance(value, ast.Name):
                if self.holds_product(value.id):
                    return True
                continue
            if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name):
                # A packet taken from a container of packets.
                if any(
                    self.packet_holds_product(packet)
                    for packet in kinds.definitions.get(_stored_key(value.value.id), [])
                ) or self.holds_product(value.value.id):
                    return True
                continue
            return True
        return any(
            self.may_be_product(value)
            for value in kinds.definitions.get(_stored_key(container), [])
        )

    def packet_holds_product(self, packet: ast.expr) -> bool:
        """Whether an element of the container value ``packet`` may be a
        product."""
        if _fills_container(packet):
            return False
        if isinstance(packet, ast.Name):
            return self.holds_product(packet.id)
        return True

    def may_be_product(self, node: ast.expr) -> bool:
        kinds = self.kinds
        if isinstance(node, ast.Constant):
            return False
        if isinstance(node, ast.Subscript):
            # An element of a container: of a loaded packet no product, of a
            # register fragment or list what the kernel puts there.
            if not isinstance(node.value, ast.Name):
                return True
            return self.kernel_wide().holds_product(node.value.id)
        if isinstance(node, ast.Name):
            return node.id != kinds.lane and self.decided(node.id)
        if isinstance(node, ast.UnaryOp):
            return self.may_be_product(node.operand)
        if isinstance(node, ast.BinOp):
            folded = _fold_operand(node, kinds)
            if folded is not None:
                # NVVM folds it to ``operand`` or its negation, or may.
                operand, certain = folded
                if certain:
                    return self.may_be_product(operand)
                if self.may_be_product(operand):
                    return True
            if kinds.kind(node) in (_PY_INT, _PY_FLOAT):
                # Computed at trace time.
                return False
            if isinstance(node.op, ast.Div):
                # LLVM turns a division by a power of two into the multiply
                # by its exact reciprocal, which a following add then fuses:
                # a quotient by what may be a trace-time constant may be a
                # product, unless every value it may have shows that it is
                # no power of two.  A value of unknown type counts as fp32.
                return bool(
                    _constants(node.right, kinds) & {_ONE, _POWER_OF_TWO, _UNKNOWN}
                )
            return isinstance(node.op, ast.Mult)
        if isinstance(node, ast.IfExp):
            return self.may_be_product(node.body) or self.may_be_product(node.orelse)
        if isinstance(node, ast.Call):
            path = call_path_str(node.func)
            if path in (_FP32_CTOR, _FP64_CTOR):
                # Widening to fp64 is exact, and LLVM folds the round trip
                # ``Float32(Float64(x))`` back to ``x``.
                return bool(node.args) and self.may_be_product(node.args[0])
            if path is not None and path.startswith(_WARP_REDUCTION):
                return self.reduction_may_be_product(node, path)
            if (
                path == _GROUPED_WARP_REDUCTION
                and node.args
                and self.may_be_product(node.args[0])
            ):
                # Over one lane it returns its operand (``_produced``).
                return True
            if (source := self._bitcast_source(node)) is not None:
                # LLVM folds ``bitcast(bitcast(x))`` back to ``x``.
                return self.may_be_product(source)
            if _is_call(node, _FMA_CALL, 3) and "mul" in _fma_folds(node, kinds):
                # Folded into the product of its multiplicands.
                return True
            return not _ends_without_product(node, path)
        return True

    def reduction_may_be_product(self, node: ast.Call, path: str) -> bool:
        """Whether the DSL's shuffle reduction ``node`` (at ``path``) may be
        a product.  Over more than one lane it ends in its combine, a
        product only when that multiplies or is unknown: the DSL's own
        combine is a sum or a maximum.  Over one lane it returns its
        operand (``_shuffles``)."""
        if not _shuffles(node):
            return not node.args or self.may_be_product(node.args[0])
        combine = _reduction_combine(node)
        if combine is None:
            return path == _WARP_REDUCTION
        return not _combines_without_product(combine)

    def _bitcast_source(self, node: ast.Call) -> ast.expr | None:
        """For a bitcast ``node`` of a value that is itself a bitcast (through
        integer conversions, which keep its bits, and names of one value),
        what that inner bitcast reinterprets, else None."""
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "bitcast"):
            return None
        value: ast.expr = node.func.value
        seen: set[str] = set()
        while True:
            if (
                isinstance(value, ast.Call)
                and call_path_str(value.func) in _INTEGER_BIT_CASTS
                and len(value.args) == 1
            ):
                value = value.args[0]
            elif isinstance(value, ast.Name) and value.id not in seen:
                values = self.kinds.values(value.id)
                if len(values) != 1:
                    return None
                seen.add(value.id)
                value = values[0]
            else:
                break
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "bitcast"
        ):
            return value.func.value
        return None


def _ends_without_product(node: ast.Call, path: str | None) -> bool:
    """Whether the call ``node`` (at ``path``) is known to end in no product:
    a load, an allocation or a bitcast, a conversion to a type other than
    fp32, a ``_NON_PRODUCT_CALLS`` call, or a grouped reduction by sum,
    max, min or any."""
    if isinstance(node.func, ast.Attribute) and node.func.attr == "bitcast":
        return True
    if _scalar_load_tensor(node) is not None or _fills_container(node):
        return True
    if path is None:
        return False
    if path in _NON_PRODUCT_CALLS or (
        path != _FP32_CTOR and _CUTLASS_TYPE.fullmatch(path) is not None
    ):
        return True
    return (
        path.startswith("_cute_grouped_reduce_")
        and len(node.args) > 1
        and isinstance(reduction := node.args[1], ast.Constant)
        and reduction.value in _NON_PRODUCT_REDUCTIONS
    )


def _combines_without_product(combine: ast.expr) -> bool:
    """Whether a warp reduction's combine is a known one that multiplies
    nothing: a lambda adding, or-ing or taking a max or min, or a
    NaN-propagating extremum helper."""
    if isinstance(combine, ast.Name):
        return combine.id in ("_cute_nan_max", "_cute_nan_min")
    if not isinstance(combine, ast.Lambda):
        return False
    body = combine.body
    if isinstance(body, ast.BinOp):
        return isinstance(body.op, (ast.Add, ast.BitOr, ast.BitAnd, ast.BitXor))
    return isinstance(body, ast.Call) and call_path_str(body.func) in (
        "cute.arch.fmax",
        "cute.arch.fmin",
        "max",
        "min",
    )


def _fills_container(value: ast.expr) -> bool:
    """Whether ``value`` allocates a register fragment or loads a packet:
    its elements are what the kernel stores there, or memory reads."""
    return loads_packet(value) or (
        isinstance(value, ast.Call) and call_path_str(value.func) == _RMEM_TENSOR
    )


def _scalar_load_tensor(node: ast.Call) -> str | None:
    """The tensor of a scalar load ``(t.iterator + offset).load()``, a read
    of one element of ``t``."""
    if not (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
        and not node.args
        and not node.keywords
    ):
        return None
    return _iterator_tensor(node.func.value)


def _iterator_tensor(pointer: ast.expr) -> str | None:
    """The one tensor whose ``iterator`` the address ``pointer`` is computed
    from."""
    tensors = {
        sub.value.id
        for sub in ast.walk(pointer)
        if isinstance(sub, ast.Attribute)
        and sub.attr == "iterator"
        and isinstance(sub.value, ast.Name)
    }
    return next(iter(tensors)) if len(tensors) == 1 else None


def _parents(
    statements: list[ast.stmt], walked: Sequence[ast.AST] | None = None
) -> dict[int, ast.AST]:
    parents: dict[int, ast.AST] = {}
    for parent in _walked(statements) if walked is None else walked:
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    return parents


@dataclasses.dataclass(frozen=True)
class _Uses:
    """The reads in a run of statements, by name, with every node's parent:
    of a loop body, whose ``carried`` names are read outside it too (after
    the loop, or by the next lane), or of the whole kernel (``kernel`` is
    None)."""

    reads: dict[str, list[ast.Name]]
    parents: dict[int, ast.AST]
    kinds: _Kinds
    carried: set[str] = dataclasses.field(default_factory=set)
    kernel: _Uses | None = None


def _reads(walked: Iterable[ast.AST]) -> dict[str, list[ast.Name]]:
    reads: dict[str, list[ast.Name]] = {}
    for node in walked:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            reads.setdefault(node.id, []).append(node)
    return reads


def _feeds_a_sum(
    name: str, uses: _Uses, seen: set[tuple[str, bool]] | None = None
) -> bool:
    """Whether ``name`` (or a value that only forwards it) is an operand of a
    sum or a difference, or reaches a consumer that could contract it.  A
    ``carried`` name may be either where it is read outside the statements."""
    seen = set() if seen is None else seen
    if name in uses.carried:
        return True
    # A later loop reads an element of a list under the name it had in this one
    # (``p = _swept_p[lane]``): its reads there are not visited yet.
    key = name, uses.kernel is None
    if key in seen:
        return False
    seen.add(key)
    return any(_use_feeds_a_sum(node, uses, seen) for node in uses.reads.get(name, ()))


def _use_feeds_a_sum(node: ast.expr, uses: _Uses, seen: set[tuple[str, bool]]) -> bool:
    parent = uses.parents.get(id(node))
    if isinstance(parent, ast.Assign):
        # A plain forward ``u = t``: follow ``u``.
        target = parent.targets[0] if len(parent.targets) == 1 else None
        if isinstance(target, ast.Name) and parent.value is node:
            return _feeds_a_sum(target.id, uses, seen)
        return True
    if isinstance(parent, ast.BinOp):
        if isinstance(parent.op, (ast.Add, ast.Sub)):
            return True
        if (
            isinstance(parent.op, (ast.Mult, ast.Div))
            and (folded := _fold_operand(parent, uses.kinds)) is not None
            and folded[0] is node
        ):
            return _use_feeds_a_sum(parent, uses, seen)
        return not isinstance(parent.op, (ast.Mult, ast.Div))
    if isinstance(parent, ast.UnaryOp):
        return _use_feeds_a_sum(parent, uses, seen)
    if isinstance(parent, ast.IfExp):
        if parent.test is node:
            return False
        return _use_feeds_a_sum(parent, uses, seen)
    if isinstance(parent, ast.Compare):
        return False
    if isinstance(parent, ast.Call):
        if node not in parent.args:
            return True
        path = call_path_str(parent.func)
        if path == _FP32_CTOR:
            return _use_feeds_a_sum(parent, uses, seen)
        if _is_call(parent, _FMA_CALL, 3) and "add" in _fma_folds(parent, uses.kinds):
            # Folded into the sum of its other operands.
            return True
        statement = uses.parents.get(id(parent))
        if (
            isinstance(statement, ast.Expr)
            and (appended := _appended(statement)) is not None
            and appended[0].startswith(SWEEP_LIST_PREFIX)
        ):
            return _elements_feed_a_sum(appended[0], uses.kernel or uses, seen)
        # Any other call may add it, a container it is appended to included
        # (a later loop may read the element into a sum).
        return path not in _NON_CONTRACTING_CONSUMERS
    return True


def _fhfma_lanes(
    factors: Sequence[ast.expr], kinds: _Kinds
) -> tuple[_Half, _Half] | None:
    """The lanes of ``factors`` when ``FHFMA`` reads both from their half of a
    register: two widened lanes of one 16-bit type."""
    x, y = map(kinds.widened_lane, factors)
    if x is None or y is None or x.type != y.type:
        return None
    return x, y


def _direct_halves(value: ast.expr, kinds: _Kinds) -> list[ast.expr]:
    """The operands of ``value``, widened 16-bit lanes, that its scalar
    instruction reads straight from their half of a register: ``x`` and ``y``
    of ``fma(x, y, r)`` (``FHFMA``) and of ``x + r``, ``x - r`` and ``x + y``
    (``FHADD``).  ptxas has none for an fma with one factor of 32 bits or a
    negated addend, for the addend, for the subtrahend or for a sum with a
    constant: those it widens first.

    The square of an fp16 lane (``fma(x, x, r)``) is left out although it has
    one: packed, it needs one lane widened, not two, and was up to 1.04x
    faster (GB200)."""
    if isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Add, ast.Sub)):
        sides = [(value.left, value.right)]
        if isinstance(value.op, ast.Add):
            sides.append((value.right, value.left))
        return [
            lane
            for lane, other in sides
            if kinds.widened_lane(lane) is not None
            and _plain_constant(other, kinds) is None
        ]
    if _is_call(value, _FMA_CALL, 3):
        assert isinstance(value, ast.Call)
        *factors, addend = value.args
        addend = kinds.local_value(addend)
        negated = (
            isinstance(addend, ast.UnaryOp)
            and isinstance(addend.op, ast.USub)
            and _plain_constant(addend, kinds) is None
        )
        lanes = _fhfma_lanes(factors, kinds)
        if lanes is not None and not negated:
            x, y = lanes
            if x != y or x.type == _BF16_CTOR:
                return factors
    return []


def _widened_anyway(
    walked: Iterable[ast.AST], paired: set[int], kinds: _Kinds
) -> set[_Half]:
    """The 16-bit lanes that a loop body computes with in 32 bits: the operands
    of the ``paired`` operations (by node), and those of each other sum,
    product, quotient, fma, extremum and math function that its scalar
    instruction does not read as halves (``_direct_halves``).  A scalar sum
    contracts a product that it reads: that widens the sum's other operand
    (``FFMA``), and the factors unless they are two lanes and no difference
    reads the product (``FHFMA``).  Not a lane that is only compared, selected,
    narrowed again or handed on."""
    # The product that each name of the body stands for.
    product_of: dict[str, ast.BinOp] = {}

    def product(node: ast.expr) -> ast.BinOp | None:
        while True:
            if _is_call(node, _FP32_CTOR, 1):
                assert isinstance(node, ast.Call)
                node = node.args[0]
            elif (
                isinstance(node, ast.BinOp)
                and (operand := _folds_to_operand(node, kinds)) is not None
            ):
                node = operand
            else:
                break
        if isinstance(node, ast.Name):
            return product_of.get(node.id)
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Mult):
            return None
        # (NVVM folds ``x * -1`` to a negation)
        values = [_plain_constant(side, kinds) for side in (node.left, node.right)]
        return (
            None if -1.0 in [v if v is None else _as_f32(v) for v in values] else node
        )

    # (in the body's order: a name reads those before it)
    for name, value in kinds.local.items():
        if (found := product(value)) is not None:
            product_of[name] = found
    # Each operation with the operands that it widens, and the products that
    # sums and that differences read.
    operations: list[tuple[ast.expr, list[ast.expr]]] = []
    added: set[int] = set()
    subtracted: set[int] = set()
    for node in walked:
        if isinstance(node, ast.BinOp):
            if _folds_to_operand(node, kinds) is not None:
                continue
            operands = [node.left, node.right]
            if isinstance(node.op, (ast.Add, ast.Sub)):
                products = [p for each in operands if (p := product(each)) is not None]
                read = added if isinstance(node.op, ast.Add) else subtracted
                read.update(map(id, products))
                if products:
                    operations.append((node, operands))
                    continue
        elif isinstance(node, ast.Call) and (
            (path := call_path_str(node.func) or "").startswith("cute.math.")
            or path in ("cute.arch.fmax", "cute.arch.fmin")
        ):
            operands = node.args
        else:
            continue
        halves = [] if id(node) in paired else _direct_halves(node, kinds)
        direct = set(map(id, halves))
        operations.append((node, [each for each in operands if id(each) not in direct]))
    contracted = added - subtracted
    return {
        half
        for node, operands in operations
        if not (
            id(node) in contracted
            and isinstance(node, ast.BinOp)
            and _fhfma_lanes([node.left, node.right], kinds) is not None
        )
        for operand in operands
        if (half := kinds.widened_lane(operand)) is not None
    }


def _pairs_worth_widening(
    pairs: dict[int, str],
    body: list[ast.stmt],
    carried: set[str],
    kinds: _Kinds,
) -> dict[int, str]:
    """``pairs`` (``_arithmetic_pairs``) without the fmas of two 16-bit lanes
    that nothing else of the loop widens: ``FHFMA`` reads both from their half
    of a register, and the packed fma needs both widened first.

    Not the sums, although ``FHADD`` reads one half too: packing ``x + y`` of
    two fp16 lanes made one kernel 1.3x slower and another 1.2x faster (GB300),
    so the search decides for them (``cute_pair_lane_math``).

    Asked last, and of the operands' spelling alone, so that what may pair at
    all is decided as if there were no such lanes."""
    halves: dict[int, set[_Half | None]] = {}
    paired: set[int] = set()
    for index, kind in pairs.items():
        statement = cast("ast.Assign", body[index])
        value = statement.value
        if kind == "fma":
            halves[index] = set(map(kinds.widened_lane, _direct_halves(value, kinds)))
        elif not names_read(statement) & carried:
            # (one that reads a running value stays in its lane, ``_pair_lanes``)
            paired.add(id(value))
    if not any(halves.values()):
        return pairs
    widened = _widened_anyway(_walked(body), paired, kinds)
    return {
        index: kind
        for index, kind in pairs.items()
        if halves.get(index, set()) <= widened
    }


def _elements_feed_a_sum(
    container: str, kernel: _Uses, seen: set[tuple[str, bool]]
) -> bool:
    """Whether an element of the list ``container`` reaches a sum: another
    loop may read it, as a later sweep of an unrolled row reads what an
    earlier one computed (``x = _swept_x[lane]``)."""
    if container in kernel.kinds.escaped:
        return True
    key = _ELEMENTS_OF + container, True
    if key in seen:
        return False
    seen.add(key)
    for name in kernel.reads.get(container, ()):
        use = kernel.parents.get(id(name))
        if isinstance(use, ast.Attribute):
            # ``container.append``: a list the kernel does not follow has
            # escaped.
            continue
        if not isinstance(use, ast.Subscript) or _use_feeds_a_sum(use, kernel, seen):
            return True
    return False


def _arithmetic_pairs(
    body: list[ast.stmt],
    lane: str,
    carried: set[str],
    definitions: _Definitions,
) -> dict[int, str]:
    """The kind of each statement of ``body`` that pairs (module docstring:
    fp32, and nothing to contract), by index: one of ``_PACKED_ARITHMETIC``,
    or ``"log1p"``."""
    local = {
        statement.targets[0].id: statement.value
        for statement in body
        if isinstance(statement, ast.Assign)
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id not in carried
    }
    kinds = _Kinds(
        local,
        definitions.values,
        lane,
        definitions.tensor_dtypes,
        definitions.escaped,
        definitions.constexpr_indices,
        definitions.accounted,
        definitions.unpacked,
        definitions.summaries,
    )
    products = _Products(kinds)
    walked = _walked(body)
    uses = _Uses(
        _reads(walked),
        _parents(body, walked),
        kinds,
        carried,
        _Uses(definitions.reads, definitions.parents, kinds.kernel_wide()),
    )
    result: dict[int, str] = {}
    for index, statement in enumerate(body):
        if not (
            isinstance(statement, ast.Assign)
            and isinstance(statement.targets[0], ast.Name)
        ):
            continue
        name = statement.targets[0].id
        value = statement.value
        if name in carried or kinds.kind(value) != _F32:
            continue
        if _is_call(value, _LOG1P_CALL, 1):
            result[index] = "log1p"
            continue
        if _is_call(value, _FMA_CALL, 3):
            # Unless LLVM may fold it into a sum or a product, which NVVM
            # then contracts with its neighbours (``_fma_folds``).
            assert isinstance(value, ast.Call)
            if not _fma_folds(value, kinds):
                result[index] = "fma"
            continue
        if not isinstance(value, ast.BinOp):
            continue
        kind = next(
            (kind for op, kind in _ARITHMETIC_KINDS if isinstance(value.op, op)), None
        )
        if kind is None or _F32 not in (
            kinds.kind(value.left),
            kinds.kind(value.right),
        ):
            continue
        if _fold_operand(value, kinds) is not None:
            # NVVM folds ``x * 1``, ``x - 0.0`` and their kin away, keeping
            # ``x`` bit for bit (a NaN's payload too), where a packed
            # operation would compute.
            continue
        if kind == "mul":
            if _feeds_a_sum(name, uses):
                continue
        elif any(
            products.may_be_product(operand) or kinds.widened_bf16_lane(operand)
            for operand in (value.left, value.right)
        ):
            continue
        result[index] = kind
    return _pairs_worth_widening(result, body, carried, kinds)


def _match_arithmetic(statement: ast.stmt, kind: str) -> _Pair:
    """``statement``'s pair of ``kind`` (``_arithmetic_pairs``)."""
    assert isinstance(statement, ast.Assign)
    target = statement.targets[0]
    value = statement.value
    assert isinstance(target, ast.Name)
    if kind in ("fma", "log1p"):
        assert isinstance(value, ast.Call)
        return _Pair(kind, target.id, list(value.args))
    assert isinstance(value, ast.BinOp)
    return _Pair(kind, target.id, [value.left, value.right])


def _as_fp32(operand: ast.expr) -> ast.expr:
    """``operand`` as a DSL fp32 value: ``cutlass.Float32(operand)``, unless
    it is one already."""
    if _is_call(operand, _FP32_CTOR, 1):
        return deep_clone(operand)
    value = expr_from_string(f"{_FP32_CTOR}({{operand}})", operand=deep_clone(operand))
    assert isinstance(value, ast.expr)
    return value


def _fp32_pair(operand_a: ast.expr, operand_b: ast.expr) -> ast.expr:
    """``(cutlass.Float32(a), cutlass.Float32(b))``, a packed operand."""
    value = expr_from_string("({a}, {b})", a=_as_fp32(operand_a), b=_as_fp32(operand_b))
    assert isinstance(value, ast.expr)
    return value


def _operand_closure(
    statement: ast.stmt, lane_b: list[ast.stmt], defs: dict[str, int], stop: set[int]
) -> set[int]:
    """The indices of lane ``b``'s statements whose values ``statement``'s
    operands depend on, not looking through the statements in ``stop``."""
    assert isinstance(statement, ast.Assign)
    result: set[int] = set()
    todo = list(names_read(statement.value))
    while todo:
        index = defs.get(todo.pop())
        if index is None or index in result:
            continue
        result.add(index)
        if index not in stop:
            body_statement = lane_b[index]
            assert isinstance(body_statement, ast.Assign)
            todo.extend(names_read(body_statement.value))
    return result


def _pair_lanes(
    loop: ast.For,
    live_after: set[str],
    occupied: set[str],
    definitions: _Definitions,
) -> ast.For | None:
    """``loop`` with its exps, log1ps, exact divisions and fp32 arithmetic paired
    over adjacent lanes, or None when nothing pairs."""
    extent = loop_extent(loop, kinds=("constexpr",), minimum=2)
    if extent is None or extent % 2:
        return None
    assert isinstance(loop.target, ast.Name)
    lane = loop.target.id
    if lane in live_after:
        # A read after the loop sees its last lane; the paired loop binds
        # another name.
        return None
    if not all(_simple_statement(statement) for statement in loop.body):
        return None
    if not any(
        _is_pairable_call(node)
        or _is_call(node, _LOG1P_CALL, 1)
        or isinstance(node, ast.BinOp)
        or _is_call(node, _FMA_CALL, 3)
        for statement in loop.body
        for node in ast.walk(statement)
    ):
        return None
    body = _hoist_pairable_calls(
        [deep_clone(statement) for statement in loop.body], occupied, definitions
    )
    assigned = {
        statement.targets[0].id
        for statement in body
        if isinstance(statement, ast.Assign)
        and isinstance(statement.targets[0], ast.Name)
    }
    if lane in assigned:
        return None
    defs: dict[str, int] = {}
    carried: set[str] = set()
    stored: set[str] = set()
    for index, statement in enumerate(body):
        carried |= (names_read(statement) & assigned) - set(defs)
        if isinstance(statement, ast.Assign) and isinstance(
            statement.targets[0], ast.Name
        ):
            name = statement.targets[0].id
            if name in defs and name not in carried:
                return None
            # A running value, read before its first assignment, may be
            # updated more than once per lane: its statements keep their
            # order and none of them moves.
            defs.setdefault(name, index)
            # (what a call with effects in its value may have written)
            stored |= _touched(statement) - {name}
        else:
            stored |= _touched(statement)
    carried |= assigned & live_after
    local = assigned - carried
    arithmetic = _arithmetic_pairs(body, lane, carried, definitions)

    def match(index: int, statement: ast.stmt, assigned: set[str]) -> _Pair | None:
        kind = arithmetic.get(index)
        if kind is not None:
            return _match_arithmetic(statement, kind)
        return _match_pair(statement, assigned)

    # The lane index varies per lane like the names the body assigns: no
    # invariant divisor (its lane copies would not match either).
    varying = assigned | {lane}
    pairs = [
        index
        for index, statement in enumerate(body)
        if (pair := match(index, statement, varying)) is not None
        and pair.target in local
    ]
    if not pairs:
        return None

    pair_lane = _fresh(occupied, f"{lane}_pair")
    renames = {name: _fresh(occupied, f"{name}_b") for name in sorted(local)}
    lane_a = [_lane_copy(statement, lane, f"2 * {pair_lane}", {}) for statement in body]
    lane_b = [
        _lane_copy(statement, lane, f"2 * {pair_lane} + 1", renames)
        for statement in body
    ]
    defs_b = {renames[name]: index for name, index in defs.items() if name in renames}
    assigned_b = {renames.get(name, name) for name in assigned}
    readable_b = {
        renames.get(name, name)
        for name in _readable_containers(body, stored, definitions)
    }
    storage_b = {renames.get(name, name) for name in definitions.storage}

    result: list[ast.stmt] = []
    next_a = 0
    done_b: set[int] = set()
    # Lane ``b``'s exp products not yet emitted: index -> (name, statement).
    deferred_b: dict[int, tuple[str, ast.stmt]] = {}
    formed = False
    for index in pairs:
        # Each lane's own copy: an operand may read the lane index.
        pair = match(index, lane_a[index], assigned)
        pair_b = match(index, lane_b[index], assigned_b)
        assert pair is not None and pair_b is not None and pair_b.kind == pair.kind
        closure = _operand_closure(
            lane_b[index], lane_b, defs_b, done_b | set(deferred_b)
        )
        products = {i for i in closure if i in deferred_b}
        moved = closure - done_b - products
        # The paired call itself runs early too: it must not read a running
        # value either.
        if not all(
            _movable(lane_b[i], carried, readable_b, storage_b) for i in moved | {index}
        ):
            continue
        formed = True
        result.extend(lane_a[next_a:index])
        next_a = index + 1
        # In body order: a moved statement may read a deferred product.
        result.extend(
            deferred_b.pop(i)[1] if i in products else lane_b[i]
            for i in sorted(moved | products)
        )
        done_b |= moved | products
        if pair.kind == "exp":
            parts = [
                _fresh(occupied, f"{pair.target}_{part}")
                for part in ("pa", "pb", "sa", "sb")
            ]
            result.extend(
                (
                    _call_statement(
                        lane_a[index],
                        parts,
                        EXP_PAIR_HELPER,
                        [pair.operands[0], pair_b.operands[0]],
                    ),
                    _at(lane_a[index], f"{pair.target} = {parts[0]} * {parts[2]}"),
                )
            )
            deferred_b[index] = (
                pair_b.target,
                _at(lane_b[index], f"{pair_b.target} = {parts[1]} * {parts[3]}"),
            )
        elif pair.kind == "log1p":
            result.append(
                _call_statement(
                    lane_a[index],
                    [pair.target, pair_b.target],
                    LOG1P_PAIR_HELPER,
                    [_as_fp32(pair.operands[0]), _as_fp32(pair_b.operands[0])],
                )
            )
            done_b.add(index)
        elif pair.kind == "div":
            dividend, divisor, reciprocal = pair.operands
            result.append(
                _call_statement(
                    lane_a[index],
                    [pair.target, pair_b.target],
                    DIV_PAIR_HELPER,
                    [dividend, pair_b.operands[0], divisor, reciprocal],
                )
            )
            done_b.add(index)
        else:
            result.append(
                _call_statement(
                    lane_a[index],
                    [pair.target, pair_b.target],
                    _PACKED_ARITHMETIC[pair.kind],
                    list(
                        starmap(
                            _fp32_pair, zip(pair.operands, pair_b.operands, strict=True)
                        )
                    ),
                )
            )
            done_b.add(index)
    if not formed:
        return None
    result.extend(lane_a[next_a:])
    for index, statement in enumerate(lane_b):
        if index in deferred_b:
            result.append(deferred_b[index][1])
        elif index not in done_b:
            result.append(statement)
    target = ast.Name(id=pair_lane, ctx=ast.Store())
    iterator = expr_from_string(f"cutlass.range_constexpr({extent // 2})")
    assert isinstance(iterator, ast.expr)
    if isinstance(loop, ExtendedAST):
        return cast("ast.For", loop.copy(target=target, iter=iterator, body=result))
    return ast.copy_location(
        ast.For(target=target, iter=iterator, body=result, orelse=[]), loop
    )


def _at(origin: ast.stmt, template: str, **placeholders: ast.AST) -> ast.stmt:
    """``statement_from_string`` at ``origin``'s source location (the
    location comments the generated code shows)."""
    if isinstance(origin, ExtendedAST):
        with origin:
            return statement_from_string(template, **placeholders)
    return statement_from_string(template, **placeholders)


def _call_statement(
    origin: ast.stmt, targets: list[str], helper: str, operands: list[ast.expr]
) -> ast.stmt:
    """``targets = helper(*operands)`` at ``origin``'s location."""
    arguments = {
        f"operand{i}": deep_clone(operand) for i, operand in enumerate(operands)
    }
    call = ", ".join("{" + name + "}" for name in arguments)
    return _at(origin, f"{', '.join(targets)} = {helper}({call})", **arguments)
