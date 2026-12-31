"""Vectorize affine scalar memory operations in constexpr tile-lane loops.

Address analysis happens after scalar code generation, where indirect index
arithmetic and its definitions are visible together. A complete-fragment
guard selects the vector path; partial tails retain the original scalar loop.
Unknown effects, aliased stores other than updates in place (``p[i] = p[i] -
step``), and non-unit lane mappings other than exact interleaved stride-2 load
pairs are left intact.

Copied rows (``copied_rows``).  A full slice is walked in the chunks of a
rolled loop (``reduction_vec_lane_1``) or by lanes that hold it whole
(``synthetic_lane_1``, in several vectors where a thread has more lanes than
one).  The loads of both are packets before this pass; their stores were too
only where the row's own tile dimensions address it.  A row that an index
tensor places (``cache[index[rows], :] = keys[rows, :]``) stored one element at
a time.  Here the lanes of such a row take the packets that a tile's lanes
take, under the same guards and two more, if nothing reduces or scans along the
row: a sum over it keeps its order of additions with its loop.  The arm tests
the alignment of a pointer that the wrapper may have moved since the trace
(``_moved_tensors``) and, for an unproved layout, the traced strides the
packet relies on.  Where a packet of the row may cross the row's end,
whose lanes then load their elements instead (``reduction_chunk_full_1``,
``CuteLaneState.whole_chunk_flags``), the arm is for the whole chunks.

Store tiers (``cute_store_packet_tiers``).  A store or a load whose packet
alignment is not proven is guarded at run time, and a fragment that fails
the guard runs the scalar loop: one element per store and one scalar load
per element.  A tensor whose row stride is no multiple of the packet (a
``[rows, 30522]`` bf16 tensor: its rows are 61044 bytes apart, so three rows
in four start 4, 8 or 12 bytes past a sixteen-byte boundary) then moves most
of its rows that way.  With the knob on, the fragment that fails a guard is
vectorized again with the guarded access split into packets of half the
lanes, down to two lanes (``_tiers``; eight bf16 lanes here)::

    if <masks> and row * stride % 8 == 0:    # one 16-byte packet
    elif <masks> and row * stride % 4 == 0:  # two 8-byte packets
    elif <masks>:                            # four 4-byte packets (stride even)
    else: <scalar loop>

Every tier proves what the first one does, at its own packet: all lanes
active, the tensor base aligned to the full packet, every pointer prefix and
the lane-zero offset a multiple of the tier's lanes (proven, or a guard of
that tier).  A tier whose accesses need no guard ends the chain.

The stores and the loads of one loop step through their tiers together,
each only as far as its own alignment asks (``_store_tier``): in arm ``k``
of the chain an access is at its ``k``-th tier, or at the first one that
proves its alignment without a guard (it is not narrowed for another
access's sake: a load of padded rows keeps its whole packet beside a store
into rows that are not), or at its last one.  Accesses of different element
sizes have chains of different lengths (sixteen lanes: four tiers of a
16-bit dtype, down to 4-byte packets; three of a 32-bit one, down to 8-byte
packets).  The chain goes on while an access that this tier guards has a
narrower tier.  A load takes the tiers where its packet is a plain one: a
realigned load (below) needs no guard, and a stride-2 pair, a load through
a device pointer and a load under a predicate of its own keep the whole
packet and its guard, behind which the fragment runs the scalar loop as
without the knob.  A fragment that failed a load's guard ran the element
loop, one load and one store at a time, and with a narrower load it takes
the packets' order, every load ahead of its stores: so a loop that both
loads and stores narrows its loads only where every tensor the kernel may
store through is proven disjoint from every other tensor the device
function can reach (``MemoryFacts.proven_apart``, as for the realigned
loads below), and no loop does in code that an unversioned AOT bundle may
hold (``ConfigSpec.unversioned_aot_code``), which is launched for inputs
at any base residue.  (The caller says which code that is,
``unversioned_aot``: the lane loops' pass, and the random-number packets'
own call, ``pipeline._lower_philox_packets``, whose loops narrow their
loads and pack an extremum's lanes by the same rules.)
The loads of such a loop keep their whole packets,
as before the tiers reached them.  The lanes that accumulate an fp32
extremum (``cute.arch.fmax(acc, x, nan=True)``) take packets under the
same two conditions, with or without the knob: elsewhere such a loop is
the element loop it was.  A loop that loads and stores one tensor (an
update in place, the loop's own output read back) keeps its whole-packet
load.  A narrower load and the packets of an extremum's
lanes rest on their tensor as the trace saw it, its base and its strides,
like every packet, and the loops that take them loaded single elements,
which is right for any tensor: so a loop with a tensor that the wrapper
may have moved since the trace (``_moved_tensors``) narrows no
load and gives an extremum's lanes no packets, as the realigned loads
below leave it alone.  Nor does a loop with a tensor that not every launch
has with the layout of the trace (``_untraced_tensors``; KNOWN_GAPS.md,
dispatch-does-not-key-guarded-values), whose rows may not be the
traced stride apart: what the wrapper picks, resizes or makes by a value
that the key of the binding does not hold, it may by a value that it
reads at each call and the trace has as a literal.  These limits are for
the loops that the extremum's calls newly admit: a private fragment's loop
and the lanes of a tile that its lanes do not divide
(``CuteLaneState.uneven_tiles``) had their packets before and keep them,
in place and beside such a tensor too.  A loop that the calls admit also
declines where the guard of its packets has more terms than a marked
tile's may (``_UNEVEN_GUARD_TERMS``).

A fragment whose first lane's offset is a multiple of all its lanes cannot
cross the Int32 wrap of that offset, which is why the whole loop's packets
are pointer steps from the first one.  A narrower tier aligns the first lane
to its own packet only, so where the whole-loop alignment is not proven each
of its packets, stored or loaded, takes the offset the scalar code computes
for the packet's first lane.

Device pointers (``cute_pointer_packets``).  A stack tensor
(``hl.stacktensor_like``) is accessed through an address the kernel read on
the device: ``cute.make_ptr(T, cutlass.Int64(address), gmem) + offset``.
Nothing about that address is known when the kernel is compiled, so with the
knob on every fact a tensor root has a proof for is a guard of the fast arm
instead: the address is a multiple of the packet's bytes, and the fragment
of every store is apart from the fragment of every other access whose
tensors are not proven disjoint (two fragments that do not overlap read and
write the same bytes in packets as lane by lane).  The second guard is
dropped where the first already decides it: two fragments that are each one
packet of the same size on its own boundary are the same bytes or apart,
and the same bytes are safe unless a store precedes the load of them
(``_fragments_coincide_or_apart``).  A fragment that fails a guard runs the
scalar loop, so a row at an odd address, or one that overlaps its
destination by part of a fragment, is copied as before.  A load of unsigned
words stays scalar: the DSL reads through a pointer to an unsigned integer
as the signed integer of its width, which the lanes of a packet are not.
A loop with a device pointer takes neither of two forms that a loop of
tensors has.  A load of one address for every lane, which has no packet and
would keep its place in the loop, keeps such a loop scalar; and no load of
it takes a packet under a mask of its own: every mask is a guard of the
fast arm, and the arm reads through no pointer of such a loop where its
mask is false. CuTe evaluates a dynamic conjunction eagerly. For a
masked pointer whose integer conversion can consume a runtime float, a
device branch establishes the masks before evaluating address checks.
A division that may be undefined, a conditional conversion inside a mask,
or a conversion of a non-integer constexpr keeps the element loop. These
rules cover tensor and device pointers. A predicated packet itself
requires an address that can also be formed when its predicate is false.
The knob reaches this pass in a kernel with static shapes and
``index_dtype=torch.int32`` only
(``passes.pipeline._vectorize_affine_tile_lanes``): a device pointer's offset
is of the index type, and the pass takes a pointer offset of the 32-bit one
only (``_i32_offset``).  The condition is the kernel's index type as it is
bound, not the type of the offsets: a narrower index type, which the backend
widens to 32 bits in generated code, does not get the knob.

Masked packets (``cute_masked_packets``).  The fast arm's guard is the
conjunction of every mask of the loop, so one false mask sends the fragment
to the scalar loop with all its accesses: a row past the live count runs the
loop over its elements to store nothing, and a store that only some launches
need takes the packets of every other access when it is off.  With the knob
on, the terms of a mask that read no lane (one value for the whole fragment)
stay with their access instead of joining the guard::

    if <a store is on>:                      # where the loop's values are its own
        if <lane masks> and (not <on> or <address checks>) ...:
            v = _cute_load_v16b_if(ptr, <on>, ...)   # zeros where off
            <lanes>
            if <on>: _cute_store_u16_vec(ptr, values)
        else: <scalar loop>

A load that is off is a predicated packet (``masked_packet_load``: zeros,
and no memory access, whatever its address), and the select of its lanes
against that zero goes; a store that is off is not flushed; the alignment
and overlap guards of an access hold the arm back only where the access is
on.  Where every store has such a condition and the loop's names are
temporaries of one pass over its body (``_lane_values_stay_inside``), the
whole statement, packets and scalar loop alike, runs only where a store is
on, and an access under the one condition all stores share needs no test of
its own.  The lane-dependent terms (a tile's bounds) still choose between
the arms.

The arm then runs where a site's condition is false, so a site takes one
only where everything the arm evaluates for it ahead of the condition is
defined without the mask (``_takes_own_condition``): a load's address,
which its predicated packet computes whatever the predicate
(``_plain_address``: sums and products, and conversions of integers only);
the value a store appends for its flush (``_stored_value_defined``); and
every term of the mask (``_defined_for_any_values``: no quotient, remainder
or converted float): the terms that read the lane stay in the guard, where
the others no longer stand in front of them, and the others are evaluated
by the statement around the fragment ahead of the lane's terms.  A load
also needs a predicated packet, and there is none for fp16 lanes, which the
assembler misreads without a select, or for a packet narrower than four
bytes.  A site that fails one of these keeps its whole mask in the guard,
as without the knob.  A load written inside the value of a store is a site
of its own and reads its packet's element.

Inline assembly (``cute_asm_packets``).  A call this pass does not know to
be free of effects leaves its loop alone, and ``hl.inline_asm_elementwise``
was such a call whatever its text: one explicitly rounded sum in a lane's
arithmetic (``add.rn.f32``, which the assembler may not contract into a
fused multiply-add) kept the loads and stores of a loop that reaches this
pass at one element.  (Every lane loop reaches it that ``pure_lane_packets``
does not take ahead of it.  That staging runs only in a kernel of pointwise
facts and takes only a loop of 4, 8 or 16 lanes with ordinary loads, one
store that no other lane loads and no packed call; what it takes, it takes around
unpacked pure assembly with or without the knob.  Rows of a stack tensor,
a packed call, two lanes, a kernel without pointwise facts: those loops,
among the others it declines, come here.)  With the knob on, a
call whose assembly is proven scalar arithmetic
(``pure_lane_packets.is_pure_inline_asm_call``: declared pure, and every
instruction an arithmetic one on registers, with no memory operand, branch
or special register) is one more pure operation on the lane's values, as a
``cute.math`` call is.  The call itself is unchanged and stays per lane.
The compiler's own rounded products are taken without the knob
(``mul.rn.f32`` and its 16-bit forms, ``scalar_recipe.is_rounded_multiply``):
``hl._mul_rn``, and a product that a cast rounds ahead of an add.  (Only in a kernel
whose tensors every launch has as the trace has them, ``fixed_bases``.)
A loop with either kind of call keeps every mask as the run-time value it is: the
arm of complete fragments, which elsewhere folds the masks it has proven to
Python constants, folds none there, and neither does the path of a fragment
proven inactive.  Assembly asks each operand for its IR value, which a
Python constant does not have, and what the kernel's own arithmetic makes
of a folded mask may be such a constant too.  The selects on a proven mask
stay in the arm and choose the loaded value.

Realigned loads (``cute_realign_packet_loads``).  A load whose fragment is
not proven to start on a boundary of its lanes (the packet's, for a loop
of one packet; a loop of two packets guards its fragment as a whole) is
guarded like a store, and a fragment that fails the guard runs the scalar
loop.  With the knob on,
such a load of a tensor with a static layout takes the two aligned packets
that cover its fragment instead and shifts the lanes into place
(``realigned_packet_load``), with no alignment guard: a tensor whose rows
are no multiple of the packet apart loads every row in packets.  The
second packet ends inside the tensor's extent (``static_tensor_extent``:
its first element to its last, the gaps of a view with gaps between its
rows included) when the extent is a multiple of the packet (both end on a
boundary); otherwise the fragment that could reach past the extent is
left to the scalar loop by a guard.  The two packets are aligned by the
tensor's base, end inside its extent and, like the packets beside them in
an arm that the knob opens (the stores, a load proven aligned, the packets
of an unswitched arm), start where the tensor's strides put them: all of
it as the trace saw the tensor, and the fragments off the boundary ran the
element loop without the knob, which is right for any tensor.  A tensor
that the wrapper may have moved since the trace (``_moved_tensors``: it
can place a view by numbers of the call, its base, its strides) is not
proven to launch as traced, so a loop that accesses one, a copied row's
among them, is the loop the config generates without the knob.  So is
every loop of a kernel with a tensor that not every launch has with the
layout of the trace (``promote_output_axis.launches_traced_tensors``: each
is an argument of the wrapper, passed as it came, or made there by sizes
that the key of the binding holds).  What the wrapper makes by another
value, picks or resizes, it may by one that it reads at each call and the
trace has as a literal (KNOWN_GAPS.md,
dispatch-does-not-key-guarded-values), and the knob opens no packet
beside such a tensor.
A fragment off the boundary ran the element loop before, one load and one
store at a time, and takes the packets' order with the knob: every load of
the fragment ahead of its stores.  A loop gets that order, and the
unswitched arms below, only where every tensor the kernel may store
through, the loop's stores among them, is proven disjoint from every
other tensor the device function can reach
(``lane_memory_order.MemoryFacts.proven_apart``: all its tensor arguments,
whatever the kernel does with them, and not only the tensors the loop
accesses); a store through a device pointer names no tensor, so a loop
with one, and every loop of a kernel with a stack tensor, is the loop the
config generates without the knob.

Complementary masks, under the same knob.  The vector path needs every
access of the loop active, so two loads whose lane-uniform masks exclude
each other (the branches of a concatenation: ``c < 64`` and ``c >= 64``)
leave it a guard that never holds, realigned or not.  With the knob on
such a loop is unswitched on the bound first (``_mask_switch``): each arm
is the loop with the comparisons that the bound decides folded
(``_specialize_bound``), which removes the other branch's load, and is
vectorized on its own.  The value the masks bound is register arithmetic
(an index): the test is evaluated again ahead of the loop and the masks
are compared by the source of their definitions, neither of which holds
of a value that a load defines.  The loop is unswitched only where an arm then
takes realigned packets: where the knob has nothing to realign (rows on
a boundary of the config's lanes, lanes narrower than the packets it
shifts) the loop is the one the config generates without it.  Without the knob the loop
keeps its one guard: unswitched alone, a concatenation of rows off the
packet boundary takes packets for the few rows that pass the alignment
guard, which measured slower than the scalar loop for all of them.

Merged flat coordinates (``cute_merged_flat_packets``).  A flattened tile
decodes every dim's coordinate from one flat offset, and a tensor it does
not cover (a part of a concatenation) is addressed coordinate by
coordinate.  Where the innermost extent is no multiple of the lanes (rows
of 3025 elements) a packet crosses rows, so no coordinate is the lane's
base plus the lane and the loop declines, in its copy with the lane
quotients divided too.  With the knob on that copy also joins the
coordinates across which a tensor is contiguous into the remainder of the
offset, and compares a bound on a coordinate on the base's remainder
(``flat_coordinates``; ``lane_invariant_division.uniform_load_predicates``
makes the copy): integer identities, after which the pointers step by one
from an aligned base and the parts' masks are one value a fragment, so
each part loads its packet under its own mask (the predicated loads of
masks that differ, above).  The copy's outer coordinate is a quotient of
the lane's base, a name of the enclosing scope, in the pointer's prefix:
with the knob a prefix is an integer by that scope's definitions
(``pointer_prefix_guards``).  The loop as written is tried first, so a
loop that takes packets without the knob takes the same ones with it.
The packets the knob adds rest on their tensor as the trace saw it, its
base and its strides, as every packet does, and where the wrapper may have
moved a tensor since the trace (``_moved_tensors``) the launch is not
proven to be that tensor:
so a loop that accesses such a tensor is the one the config generates
without the knob, as for the realigned loads above, and so is every loop
of a kernel with a tensor that not every launch has with the layout of the
trace (``promote_output_axis.launches_traced_tensors``).
That rule for a prefix holds for the loop as written too, so the knob can
change a loop that joins nothing: the elements a flat tile stores into an
output it does not cover (more channels than the tile walks) become one
packet, behind loads that were packets without the knob.
A loop that both loads and stores ran the element loop where it declined,
one load and one store at a time, and as packets it loads every lane ahead
of its stores.  So what the knob adds (the copy that joined coordinates,
the prefix read by the scope's definitions) is for a loop that only loads
or only stores, and for one that does both only where every tensor the
kernel may store through, the loop's stores among them, is proven disjoint
from every other tensor the device function can reach
(``MemoryFacts.proven_apart``, as for the realigned loads above): any other
loop is the one the config generates without the knob, by the copy that
only divides where the proof makes one without the knob.
"""

from __future__ import annotations

import ast
from collections import Counter
import copy
import dataclasses
import math
import re
from typing import TYPE_CHECKING

import torch

from ..ast_extension import iter_statements
from ..ast_read_writes import ReadWrites
from ..ast_read_writes import _carries_a_value
from ..ast_read_writes import ast_rename
from ..compile_environment import CompileEnvironment
from ._ast_pass_utils import COMPARISON_CALLS
from ._ast_pass_utils import _bound_names
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import name_assignment
from ._ast_pass_utils import statement_lists
from .cache_policy_loads import LOAD_POLICY_KEYWORDS
from .cache_policy_loads import MASKED_PACKET_LOAD_HELPERS
from .cache_policy_loads import CachePolicy
from .cache_policy_loads import element_packet_policy
from .dtypes import CUTLASS_UNSIGNED_DTYPE_NAMES
from .fold_lane_reductions import folds_lane_loop
from .lane_invariant_division import LaunchExtents
from .lane_invariant_division import uniform_load_predicates
from .lane_memory_order import REALIGNED_PACKET_LOAD
from .lane_memory_order import MemoryFacts
from .lane_memory_order import device_memory_facts
from .lane_statements import emitted_forms_only
from .memory_ops import tensor_proven_base_alignment
from .packet_access import PacketAccess
from .packet_access import match_packet_access
from .packet_access import render_masked_packet_load
from .packet_access import render_packet_load
from .persistent_branch_vec import _DTYPE_INFO
from .persistent_branch_vec import _and_terms
from .persistent_branch_vec import _binding_write_roots
from .persistent_branch_vec import _clone_expr
from .persistent_branch_vec import _definition_snapshots
from .persistent_branch_vec import _expand
from .persistent_branch_vec import _lane_scale_value
from .persistent_branch_vec import _memory_definition_snapshots
from .persistent_branch_vec import _plain_scalar_load_pointer
from .persistent_branch_vec import _plain_scalar_store_pointer
from .persistent_branch_vec import _pointer_integer_affine_form
from .persistent_branch_vec import _range_extent
from .persistent_branch_vec import _single_tensor_iterator_root
from .persistent_branch_vec import _tensor_stride_reference
from .scalar_integer import _integer_expression
from .scalar_policy_loads import _MaskedAddressFacts
from .scalar_recipe import PURE_HELPERS
from .scalar_recipe import is_rounded_multiply
from .state import cute_env_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet

    from ..device_function import DeviceFunction
    from .bounded_loop_cache import OwnedFragment
    from .state import UnevenTile

# A flat tile's V-loop is named for every block id it joins (``vec_lane_0_1``).
_LANE = re.compile(r"(?:vec_lane_|synthetic_lane_)(\d+(?:_\d+)*)(?:_v)?")
# The compile-time list a lane-packet store fills in its V-loop and flushes
# after it (``LanePacketEmitter``: ``_tile_store_vals_1_0.append(v)``, then one
# ``_cute_store_u16_vec``): an append is no memory access, and the vector path
# keeps the loop's statements, so it appends the same values in the same order.
_STORE_LIST = re.compile(r"_tile_store_vals_\d+_\d+")
# Set on the loops of what the plain packet staging emitted (its packet arm
# and the element loop it keeps for the fragments its guard turns away).
_PLAIN_STAGED = "_helion_plain_staged"
# The name (a prefix: fresh names append underscores) of each packet the
# vectorizer loads in place of a V-loop's element loads.  The loads-first lane
# unroll counts such packets as the element loads they replace: not at all
# (``unroll_lane_loads._MAX_LIVE_PACKETS``).
AFFINE_PACKET_NAME = "_helion_affine_load"
# The same of the list that gathers the lanes of a packet store.
_AFFINE_STORE_NAME = "_helion_affine_store"
# Dtypes whose elements ``vectorize_affine_tile_lanes`` loads and stores in
# packets; the search offers ``cute_store_packet_tiers`` on stores of the
# same ones (``store_tier_blocks``).
PACKET_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int32,
    torch.uint32,
)

# Packet sizes ``realigned_packet_load`` shifts into place: one or two
# 64-bit words (``cute_realign_packet_loads``).
REALIGNED_PACKET_BYTES = (8, 16)

_CASTS = frozenset(
    f"cutlass.{name}"
    for name in (
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "Uint8",
        "Uint16",
        "Uint32",
        "Uint64",
        "Float32",
        "Float16",
        "BFloat16",
        "Boolean",
    )
)
_COORDINATE_CALLS = frozenset(("cute.arch.thread_idx", "cute.arch.block_idx"))
# The integer remainder the printer emits for an index's ``%``: an
# ``i % d`` whose lane-invariance proof (``lane_invariant_division``) took
# the remainder at the fragment's first lane, ``(base % d) + lane``.
_PYTHON_MOD = "_cute_python_mod"
# The names of _ast_pass_utils.COMPARISON_CALLS, for the set unions below.
_COMPARISON_CALLS = frozenset(COMPARISON_CALLS)
# Elementwise ``cute.math`` calls, including the fast-math forms the setting
# rewrites exp/division into (``exp2((x - m) * log2e, fastmath=True)``,
# ``div(a, b, approx=True, ftz=True)``): all pure, so a body using them still
# vectorizes its loads and stores.
# The fp32 extrema of the DSL (``cute.arch.fmax(a, b, nan=True)``, the form
# an ``amax`` or ``amin`` over the lanes accumulates in): a value of their
# operands, like the ``cute.math`` calls below (``_Vectorizer.accesses``
# says where a loop with one takes packets).
_EXTREMA = frozenset(("cute.arch.fmax", "cute.arch.fmin"))
_PURE = frozenset(
    f"cute.math.{name}"
    for name in (
        "abs",
        "div",
        "exp",
        "exp2",
        "fma",
        "log",
        "log2",
        "max",
        "min",
        "rcp",
        "rsqrt",
        "sqrt",
        "tanh",
    )
)


def _offset_affine_form(
    node: ast.AST,
    definitions: dict[str, ast.expr],
    strides: dict[tuple[str, int], int],
    constexpr: dict[str, int],
    *,
    depth: int = 0,
) -> tuple[dict[str, int], int] | None:
    """``(linear, constant)`` of an integer pointer offset in elements.

    Names are read through ``definitions`` (the loop's and the enclosing
    scopes') and ``constexpr`` (the module constants); a name without either,
    and any expression this parser does not model (an integer division, a
    coordinate call, a product of two non-constant factors), is a leaf keyed
    by its source text, so two offsets built from the same definitions agree
    on every leaf.  ``cutlass.Int32`` / ``Int64`` casts are transparent and a
    ``T.layout.stride[d]`` reference takes its proven value.  ``None`` only
    when the definition chain is too deep.
    """
    if depth > 32:
        return None
    stride = _tensor_stride_reference(node)
    if stride is not None:
        value = strides.get(stride)
        return ({ast.unparse(node): 1}, 0) if value is None else ({}, value)
    if isinstance(node, ast.Constant):
        value = node.value
        return ({}, value) if type(value) is int else ({ast.unparse(node): 1}, 0)
    if isinstance(node, ast.Name):
        if node.id in constexpr:
            return {}, constexpr[node.id]
        definition = definitions.get(node.id)
        if definition is None:
            return ({node.id: 1}, 0)
        return _offset_affine_form(
            definition, definitions, strides, constexpr, depth=depth + 1
        )
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) in ("cutlass.Int32", "cutlass.Int64")
        and len(node.args) == 1
        and not node.keywords
    ):
        return _offset_affine_form(
            node.args[0], definitions, strides, constexpr, depth=depth + 1
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        form = _offset_affine_form(
            node.operand, definitions, strides, constexpr, depth=depth + 1
        )
        if form is None or isinstance(node.op, ast.UAdd):
            return form
        return {k: -v for k, v in form[0].items()}, -form[1]
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult)
    ):
        left = _offset_affine_form(
            node.left, definitions, strides, constexpr, depth=depth + 1
        )
        right = _offset_affine_form(
            node.right, definitions, strides, constexpr, depth=depth + 1
        )
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Mult):
            if left[0] and right[0]:
                return ({ast.unparse(node): 1}, 0)
            scale, (linear, constant) = (
                (left[1], right) if not left[0] else (right[1], left)
            )
            return (
                {k: v * scale for k, v in linear.items() if v * scale},
                constant * scale,
            )
        sign = -1 if isinstance(node.op, ast.Sub) else 1
        linear = dict(left[0])
        for k, v in right[0].items():
            linear[k] = linear.get(k, 0) + sign * v
        return {k: v for k, v in linear.items() if v}, left[1] + sign * right[1]
    return ({ast.unparse(node): 1}, 0)


# Lane-loop extents the vectorizer packs: every ``cute_vector_widths`` choice
# above one.  A width wider than one sixteen-byte packet (16 lanes of a 16-bit
# dtype) issues several packets per access site (``memory_width``).
_LANE_EXTENTS = (2, 4, 8, 16)


def _policy_scalar_load_pointer(call: ast.Call) -> ast.expr | None:
    """The pointer of an element load carrying an L1 eviction priority or
    the streaming operator, ``cute.arch.load(PTR, cutlass.T, level1_eviction_
    priority='evict_last')`` (the placeholder ``cache_policy_loads`` describes;
    ``scalar_policy_loads`` lowers it at the end of the pipeline), else None.
    Its packet takes the same hint."""
    if (
        isinstance(call.func, ast.Attribute)
        and ast.unparse(call.func) == "cute.arch.load"
        and len(call.args) == 2
        and isinstance(call.args[1], ast.Attribute)
        and ast.unparse(call.args[1]).startswith("cutlass.")
        and call.keywords
        and all(keyword.arg in LOAD_POLICY_KEYWORDS for keyword in call.keywords)
    ):
        return call.args[0]
    return None


def _store_list_append(node: ast.AST) -> bool:
    """Whether ``node`` is ``LIST.append(value)`` on a lane-packet store's
    compile-time value list (``_STORE_LIST``)."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
        and isinstance(node.func.value, ast.Name)
        and _STORE_LIST.fullmatch(node.func.value.id) is not None
        and len(node.args) == 1
        and not node.keywords
    )


def _device_pointer_call(node: ast.AST) -> ast.Call | None:
    """``cute.make_ptr(cutlass.T, cutlass.Int64(address), cute.AddressSpace.gmem)``:
    the pointer the stack-tensor lowering builds from a device address
    (``memory_ops._cute_stack_tensor_pointer_expr``), else ``None``."""
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "cute.make_ptr"
        and len(node.args) == 3
        and not node.keywords
        and ast.unparse(node.args[2]) == "cute.AddressSpace.gmem"
        and isinstance(node.args[1], ast.Call)
        and ast.unparse(node.args[1].func) == "cutlass.Int64"
        and len(node.args[1].args) == 1
        and not node.args[1].keywords
    ):
        return node
    return None


def _device_pointer_root(node: ast.AST) -> ast.Call | None:
    """The device pointer a pointer expression offsets (``pointer + offset``)."""
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        node = node.left
    return _device_pointer_call(node)


def _walks_copied_row(loop: ast.For, copied_rows: AbstractSet[str]) -> bool:
    """Whether ``loop`` walks the lanes of a copied row, or those of one of its
    vectors (``_split_chunked_lanes``)."""
    return (
        isinstance(loop.target, ast.Name)
        and loop.target.id.removesuffix("_v") in copied_rows
    )


def _take_whole_chunks(loop: ast.For, flags: AbstractSet[str]) -> set[str]:
    """Take, in ``loop``, the packet of each load that reads its elements where
    the packet crosses the row's end; those of ``flags`` that must hold for it."""
    taken: set[str] = set()

    class Take(ast.NodeTransformer):
        def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
            self.generic_visit(node)
            if isinstance(node.test, ast.Name) and node.test.id in flags:
                taken.add(node.test.id)
                return node.body
            return node

    Take().visit(loop)
    return taken


def _affine_loop_candidate(
    loop: ast.For, copied_rows: AbstractSet[str] = frozenset()
) -> bool:
    return (
        isinstance(loop.target, ast.Name)
        and (
            _LANE.fullmatch(loop.target.id) is not None
            or _walks_copied_row(loop, copied_rows)
        )
        and _range_extent(loop) in _LANE_EXTENTS
    )


@dataclasses.dataclass
class _Access:
    call: ast.Call
    pointer: ast.expr
    mask: ast.expr | None
    statement: int
    store: bool
    inner_masks: tuple[ast.expr, ...]


class _Decline(Exception):
    pass


def _register_tensor_accesses(
    body: list[ast.stmt], parameters: Iterable[str] = ()
) -> frozenset[str]:
    """The subscripts of the kernel's thread-private register tensors.

    A name bound once, to ``cute.make_rmem_tensor(...)``, names registers of
    its own thread (the register cache ``fuse_two_pass_loads`` fills in a
    reduction's first pass and reads in the next ones, ``_fuse_cache_0[lane]
    = load``): its reads and writes touch no memory another access can see,
    so a loop that caches its loads there vectorizes them as one without the
    cache would.  ``body`` is the kernel's body and ``parameters`` its
    parameters, whose binding counts: a parameter bound to registers in the
    body names the parameter's tensor before that.  A name bound more than
    once, or to anything else (an alias of a register tensor, a shared-memory
    tensor other threads read), keeps every subscript of it an unknown
    access."""
    tree = ast.Module(body=body, type_ignores=[])
    bindings: Counter[str] = Counter(parameters)
    tensors: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bindings[node.id] += 1
        if (
            (assignment := name_assignment(node)) is not None
            and isinstance(assignment[1], ast.Call)
            and ast.unparse(assignment[1].func) == "cute.make_rmem_tensor"
        ):
            tensors.add(assignment[0])
    registers = {name for name in tensors if bindings[name] == 1}
    return frozenset(
        ast.dump(node, include_attributes=False)
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in registers
    )


def _loaded_vectors(
    body: list[ast.stmt], *, hinted: bool, predicated: AbstractSet[str] = frozenset()
) -> set[str]:
    """The names of the immutable MLIR vectors that ``body`` loads, with those
    loaded under a cache hint or a predicate (zeros where it is false) if
    ``hinted``, and those loaded from the tensors ``predicated`` under a predicate."""
    tree = ast.Module(body=body, type_ignores=[])
    writes = Counter(
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
    )
    mutations = {
        name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Subscript, ast.Attribute))
        and isinstance(node.ctx, (ast.Store, ast.Del))
        for name in _binding_write_roots(node)
    }
    kinds = {"packet", "hinted_packet"} | ({"masked_packet"} if hinted else set())

    def loads(access: PacketAccess) -> bool:
        return access.kind in kinds or (
            access.kind == "masked_packet"
            and _single_tensor_iterator_root(access.pointer) in predicated
        )

    return {
        node.targets[0].id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and writes[node.targets[0].id] == 1
        and node.targets[0].id not in mutations
        and (access := match_packet_access(node.value)) is not None
        and loads(access)
        and access.width
        and (
            not access.keywords
            or (
                hinted and all(kw.arg in LOAD_POLICY_KEYWORDS for kw in access.keywords)
            )
        )
    }


def _loaded_vector_register_reads(
    body: list[ast.stmt], predicated: AbstractSet[str] = frozenset()
) -> frozenset[str]:
    """Recognize extracts from immutable, already loaded MLIR vectors
    (``_loaded_vectors``).

    These reads retain their lane order. The vector's global load remains at
    its original location; only a later disjoint output store can be packed.
    A rebound or mutated binding cannot establish this register value.
    """
    vectors = _loaded_vectors(body, hinted=False, predicated=predicated)
    return frozenset(
        ast.dump(node, include_attributes=False)
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Subscript)
        and isinstance(node.ctx, ast.Load)
        and isinstance(node.value, ast.Name)
        and node.value.id in vectors
    )


def _copied_row_register_reads(
    body: list[ast.stmt], copied_rows: AbstractSet[str]
) -> frozenset[str]:
    """What the lanes of a copied row read of loaded vectors: also of one loaded
    with a cache hint, and of one of several, ``(v0, v1)[lane // V][lane % V]``.
    """
    loops = [
        stmt
        for stmt in iter_statements(body)
        if isinstance(stmt, ast.For) and _walks_copied_row(stmt, copied_rows)
    ]
    if not loops:
        return frozenset()
    vectors = _loaded_vectors(body, hinted=True)

    def loaded(node: ast.expr) -> bool:
        return isinstance(node, ast.Name) and node.id in vectors

    reads: list[ast.expr] = []
    for loop in loops:
        for node in ast.walk(loop):
            if not (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)):
                continue
            chunk = node.value
            if loaded(chunk):
                reads.append(node)
            elif (
                isinstance(chunk, ast.Subscript)
                and isinstance(chunk.value, ast.Tuple)
                and all(map(loaded, chunk.value.elts))
            ):
                reads += node, chunk
    return frozenset(ast.dump(node, include_attributes=False) for node in reads)


def _has_dsl_scalar(node: ast.expr) -> bool:
    """Whether this guard arithmetic necessarily produces a CuTe scalar."""
    if isinstance(node, ast.Call):
        fn = ast.unparse(node.func)
        return (
            fn in _CASTS
            or fn == _PYTHON_MOD
            and any(_has_dsl_scalar(arg) for arg in node.args)
        )
    if isinstance(node, ast.BinOp):
        return _has_dsl_scalar(node.left) or _has_dsl_scalar(node.right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _has_dsl_scalar(node.operand)
    return _launch_coordinate(node)


def _pure_boolean_guard(
    node: ast.expr, *, boolean_names: frozenset[str] = frozenset(), packet: bool = False
) -> bool:
    """Recognize effect-free Boolean scalar guards without evaluating them.

    Arithmetic can still raise (for example, division or a NaN conversion).
    The caller must retain operand order and short-circuit evaluation.
    """

    def address(value: ast.expr, *, of_tensor: bool) -> bool:
        # ``pointer.toint()``: pointer arithmetic, no memory access.  The
        # pointer is a device pointer plus scalar offsets, or (``of_tensor``)
        # a tensor's iterator plus scalar offsets.
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "toint"
            and not value.args
            and not value.keywords
        ):
            return False
        pointer = value.func.value
        while isinstance(pointer, ast.BinOp) and isinstance(pointer.op, ast.Add):
            if not scalar(pointer.right):
                return False
            pointer = pointer.left
        if (
            isinstance(pointer, ast.Attribute)
            and pointer.attr == "iterator"
            and isinstance(pointer.value, ast.Name)
        ):
            return of_tensor
        device = _device_pointer_call(pointer)
        # The element type scales the offsets: a packet element type, never
        # a call.
        return (
            device is not None
            and ast.unparse(device.args[0]) in _DTYPE_INFO
            and scalar(device.args[1])
        )

    def scalar(value: ast.expr) -> bool:
        if isinstance(value, ast.Constant):
            return type(value.value) in (bool, int, float)
        if isinstance(value, ast.Name):
            return True
        if isinstance(value, ast.UnaryOp) and isinstance(
            value.op, (ast.UAdd, ast.USub, ast.Invert, ast.Not)
        ):
            return scalar(value.operand)
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Sub):
            # The distance of two fragments, which an overlap guard of the
            # device pointers compares: one of them is at a device pointer,
            # the other at one or at a tensor.  The distance of two tensors
            # is no scalar here, as it was none before the device pointers.
            sides = (value.left, value.right)
            if all(address(side, of_tensor=True) for side in sides) and any(
                address(side, of_tensor=False) for side in sides
            ):
                return True
        if isinstance(value, ast.BinOp) and isinstance(
            value.op,
            (
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.FloorDiv,
                ast.Mod,
                ast.BitAnd,
                ast.BitOr,
                ast.BitXor,
                ast.LShift,
                ast.RShift,
            ),
        ):
            return scalar(value.left) and scalar(value.right)
        if isinstance(value, ast.Compare) and all(
            isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE))
            for op in value.ops
        ):
            return all(scalar(part) for part in (value.left, *value.comparators))
        if isinstance(value, ast.BoolOp):
            return all(
                _pure_boolean_guard(part, boolean_names=boolean_names, packet=packet)
                for part in value.values
            )
        if isinstance(value, ast.Call):
            if ast.unparse(value.func) in _COMPARISON_CALLS:
                return (
                    len(value.args) == 2
                    and not value.keywords
                    and all(scalar(argument) for argument in value.args)
                )
            if ast.unparse(value.func) == _PYTHON_MOD:
                # Python's remainder of two scalars, as ``%`` above: a mask
                # that varies with the lane holds one a lane, and a flat
                # conjunction of them would grow as ``_conjunction`` says.
                return (
                    len(value.args) == 2
                    and not value.keywords
                    and all(scalar(argument) for argument in value.args)
                )
            if address(value, of_tensor=False):
                # A device address computed from another device pointer.
                # The address of a tensor's iterator on its own is no scalar
                # here: it was none before the device pointers, and a guard
                # that holds one (the alignment check of a vector epilogue,
                # ``out.iterator.toint() % 16 == 0``) keeps its grouping.
                return True
            return (
                ast.unparse(value.func) in _CASTS
                and len(value.args) == 1
                and not value.keywords
                and scalar(value.args[0])
            )
        if (
            isinstance(value, ast.Subscript)
            and isinstance(value.slice, ast.Constant)
            and type(value.slice.value) is int
            and value.slice.value >= 0
        ):
            base = value.value
            if (
                isinstance(base, ast.Attribute)
                and base.attr == "stride"
                and isinstance(base.value, ast.Attribute)
                and base.value.attr == "layout"
                and isinstance(base.value.value, ast.Name)
            ):
                return True
            return (
                isinstance(base, ast.Call)
                and ast.unparse(base.func) in _COORDINATE_CALLS
                and not base.args
                and not base.keywords
                and value.slice.value < 3
            )
        return False

    if isinstance(node, ast.Constant):
        return type(node.value) is bool
    if isinstance(node, ast.Name):
        return node.id in boolean_names
    if isinstance(node, ast.Compare):
        return scalar(node)
    if isinstance(node, ast.BinOp) and (
        isinstance(node.op, ast.BitAnd) or packet and isinstance(node.op, ast.BitOr)
    ):
        # Elementwise mask combinations preserve Boolean type when both
        # operands are Boolean. An integer bitwise expression can be numeric.
        return all(
            _pure_boolean_guard(part, boolean_names=boolean_names, packet=packet)
            for part in (node.left, node.right)
        )
    if packet and isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        operand = node.operand
        # Python's bitwise complement of a bool is an int. Only a
        # comparison involving an actual DSL scalar yields a Boolean here.
        if (
            isinstance(operand, ast.Call)
            and ast.unparse(operand.func) == "cutlass.Boolean"
        ):
            return _pure_boolean_guard(
                operand, boolean_names=boolean_names, packet=True
            )
        if isinstance(operand, ast.Compare) and len(operand.ops) == 1:
            values = [operand.left, *operand.comparators]
        elif (
            isinstance(operand, ast.Call)
            and ast.unparse(operand.func) in _COMPARISON_CALLS
        ):
            values = operand.args
        else:
            return False
        return any(_has_dsl_scalar(value) for value in values) and _pure_boolean_guard(
            operand, boolean_names=boolean_names, packet=True
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return scalar(node)
    if isinstance(node, ast.BoolOp):
        return all(
            _pure_boolean_guard(value, boolean_names=boolean_names, packet=packet)
            for value in node.values
        )
    return (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) in _COMPARISON_CALLS | {"cutlass.Boolean"}
        and scalar(node)
    )


def _pure_address(address: ast.expr) -> bool:
    """Whether a device address is arithmetic on scalar values, by the bar
    of ``_pure_boolean_guard``: no call but a cast and no memory read, so
    that evaluating it in a guard and again behind it reads one value."""
    return _pure_boolean_guard(
        ast.Compare(left=address, ops=[ast.Eq()], comparators=[ast.Constant(value=0)])
    )


_DIVISIONS = (ast.Div, ast.FloorDiv, ast.Mod)


# The integer conversions a literal divisor may stand in, each with the
# first positive value its type does not hold.
_LITERAL_CAST_LIMITS = {
    "cutlass.Int32": 1 << 31,
    "cutlass.Uint32": 1 << 32,
    "cutlass.Int64": 1 << 63,
    "cutlass.Uint64": 1 << 64,
}


def _nonzero_constant(
    node: ast.expr, constants: Callable[[str], ast.expr | None] | None = None
) -> bool:
    """Whether ``node`` is a positive integer literal, or a conversion of one
    to a 32- or 64-bit integer type that holds it (``cutlass.Int32(4)``; a
    literal out of the type's range is narrowed, possibly to zero), or a
    name that the enclosing scope binds to such a value (``constants``: a
    block size or a ``hl.constexpr`` argument, ``v_2 = 196``)."""
    limit = 1 << 31
    for _ in range(2):
        if (
            isinstance(node, ast.Call)
            and not node.keywords
            and len(node.args) == 1
            and ast.unparse(node.func) in _LITERAL_CAST_LIMITS
        ):
            limit = min(limit, _LITERAL_CAST_LIMITS[ast.unparse(node.func)])
            node = node.args[0]
        if constants is None or not isinstance(node, ast.Name):
            break
        definition = constants(node.id)
        if definition is None:
            return False
        node = definition
    return (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and 0 < node.value < limit
    )


def _divides(
    node: ast.expr, constants: Callable[[str], ast.expr | None] | None = None
) -> bool:
    """Whether ``node`` holds a division or a remainder that is not defined
    for every value of its operands, so one that a mask of the access may
    be there to guard: any but one by a positive integer literal that its
    type holds, written out or bound to a name of the enclosing scope
    (``_nonzero_constant``; the lanes of a chunked loop,
    ``lane // 4 * 128 + lane % 4``, and the rows of a part,
    ``lane_base // hw``)."""
    for part in ast.walk(node):
        if isinstance(part, ast.BinOp) and isinstance(part.op, _DIVISIONS):
            divisor = part.right
        elif (
            isinstance(part, ast.Call)
            and ast.unparse(part.func) == _PYTHON_MOD
            and len(part.args) == 2
        ):
            divisor = part.args[1]
        elif isinstance(part, ast.Call) and ast.unparse(part.func) == _PYTHON_MOD:
            return True
        else:
            continue
        if not _nonzero_constant(divisor, constants):
            return True
    return False


def _lane_mask_spells_or(mask: ast.expr, lane: str) -> bool:
    """Whether the conjunction ``mask`` varies with the lane and one of its
    terms holds ``|`` or ``~``. A uniform term of a varying mask also counts."""
    return lane in ReadWrites.from_ast(mask).reads and any(
        isinstance(part, ast.BinOp)
        and isinstance(part.op, ast.BitOr)
        or isinstance(part, ast.UnaryOp)
        and isinstance(part.op, ast.Invert)
        for part in ast.walk(mask)
    )


def _mask_guards_a_division(
    mask: ast.expr, constants: Callable[[str], ast.expr | None] | None = None
) -> bool:
    """Whether a term of the conjunction ``mask`` may be there to guard a
    division of another term (``d != 0 and 32 // d > 1``, the tests of two
    nested conditional expressions folded into one mask).  A mask of one
    term is computed for every element by the element loop too."""
    terms = _and_terms(mask)
    return len(terms) > 1 and any(_divides(term, constants) for term in terms)


def _conjunction(
    values: list[ast.expr], *, require_nested: bool = False
) -> ast.expr | None:
    unique = {ast.dump(value, include_attributes=False): value for value in values}
    if not unique:
        return None
    if len(unique) == 1:
        return next(iter(unique.values()))
    terms = list(unique.values())
    if len(terms) > 2 and all(
        _pure_boolean_guard(value, packet=True) for value in terms
    ):
        # CuTe's BoolOp preprocessor duplicates its accumulated LHS four times
        # per term. A flat conjunction therefore expands exponentially during
        # ordinary Python AST traversal. A right-associated tree keeps each
        # duplicated LHS small while preserving every term's order, Boolean
        # value and short-circuit protection. Numeric-valued/unknown guards
        # retain the original representation and conversion order.
        result = terms[-1]
        for value in reversed(terms[:-1]):
            result = ast.BoolOp(op=ast.And(), values=[value, result])
        return result
    if require_nested and len(terms) > 2:
        # A varying bitwise mask may have a numeric operand. Keep its
        # element loop if a bounded Boolean tree cannot represent this guard.
        raise _Decline
    return ast.BoolOp(op=ast.And(), values=terms)


# The terms of a flat ``and`` that ``chain_in_parts`` leaves together.
_GUARD_TERMS = 4
# The most terms that a mark of ``CuteLaneState.uneven_tiles`` adds packets behind.
_UNEVEN_GUARD_TERMS = 100


def chain_in_parts(
    chain: ast.BoolOp, prefix: str, fresh: Callable[[str], str]
) -> tuple[list[ast.stmt], ast.expr]:
    """``chain`` with at most ``_GUARD_TERMS`` terms, and what runs ahead of it.

    A longer flat ``and`` or ``or`` is computed in parts, each of which starts with
    the one before.  The DSL evaluates it from left to right too, so every term
    keeps its type and its place, whatever it is, but the parts ahead of a term are
    a name where the DSL would repeat them four times (``_conjunction``)."""
    setup: list[ast.stmt] = []
    while len(chain.values) > _GUARD_TERMS:
        name = fresh(f"{prefix}_{len(setup)}")
        first, rest = chain.values[:_GUARD_TERMS], chain.values[_GUARD_TERMS:]
        part = ast.Assign(
            targets=[ast.Name(name, ast.Store())],
            value=ast.BoolOp(op=chain.op, values=first),
        )
        # Located, as the assignments of ``_Vectorizer._emit`` are.
        setup.append(ast.fix_missing_locations(part))
        chain = ast.BoolOp(op=chain.op, values=[ast.Name(name, ast.Load()), *rest])
    return setup, chain


def _disjunction(values: list[ast.expr]) -> ast.expr:
    unique = {ast.dump(value, include_attributes=False): value for value in values}
    terms = [_clone_expr(value) for value in unique.values()]
    # Right-associated, as ``_conjunction``'s pure terms are and for its
    # reason (the preprocessor repeats the left operand of every term it
    # adds); ``a or (b or c)`` evaluates what ``a or b or c`` does, in its
    # order.
    result = terms[-1]
    for value in reversed(terms[:-1]):
        result = ast.BoolOp(op=ast.Or(), values=[value, result])
    return result


def _unless_inactive(condition: ast.expr, requirement: ast.expr) -> ast.expr:
    """``requirement`` of a site its ``condition`` turns on, true of one it
    turns off.  Both operands are evaluated (the DSL lowers a dynamic ``or``
    to a call on both), so ``requirement`` has to be defined where
    ``condition`` is false; only the result depends on it."""
    return ast.BoolOp(
        op=ast.Or(),
        values=[
            ast.UnaryOp(op=ast.Not(), operand=_clone_expr(condition)),
            requirement,
        ],
    )


_ADDRESS_CASTS = frozenset(
    f"cutlass.{name}" for name in ("Int32", "Int64", "Uint32", "Uint64")
)


def _launch_coordinate(node: ast.expr) -> bool:
    """Whether ``node`` is one coordinate of the thread or of the block:
    ``cute.arch.thread_idx()[k]`` or ``cute.arch.block_idx()[k]``."""
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and type(node.slice.value) is int
        and 0 <= node.slice.value < 3
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) in _COORDINATE_CALLS
        and not node.value.args
        and not node.value.keywords
    )


def _plain_address(
    node: ast.expr,
    integer: Callable[[str], bool],
    *,
    converted: bool = False,
    coordinates: bool = False,
) -> bool:
    """Whether ``node`` is pointer arithmetic that is defined for any values
    of its names: sums, differences and products of names, constants,
    strides and integer conversions of such, on a tensor's iterator or a
    device pointer.  A predicated packet computes its address where its
    predicate is false too, which a division or a conversion of a float
    under the mask does not allow: a conversion (``converted``: ``node`` is
    its operand) is plain only of names that hold integers on evidence
    (``integer``), since what the mask guards may be the conversion of a
    NaN or an infinity.  ``coordinates`` (a mask term's arithmetic,
    ``_defined_for_any_values``) also takes a coordinate of the thread or
    of the block, an integer a launch always has."""
    if isinstance(node, ast.Constant):
        return type(node.value) is int
    if isinstance(node, ast.Name):
        return not converted or integer(node.id)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult)
    ):
        return all(
            _plain_address(
                operand, integer, converted=converted, coordinates=coordinates
            )
            for operand in (node.left, node.right)
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _plain_address(
            node.operand, integer, converted=converted, coordinates=coordinates
        )
    if isinstance(node, ast.Attribute):
        return (
            not converted
            and node.attr == "iterator"
            and isinstance(node.value, ast.Name)
        )
    if isinstance(node, ast.Subscript):
        return _tensor_stride_reference(node) is not None or (
            coordinates and _launch_coordinate(node)
        )
    if isinstance(node, ast.Call) and not node.keywords:
        if ast.unparse(node.func) in _ADDRESS_CASTS and len(node.args) == 1:
            return _plain_address(
                node.args[0], integer, converted=True, coordinates=coordinates
            )
        device = _device_pointer_call(node)
        return (
            not converted
            and device is not None
            and _plain_address(device.args[1], integer, coordinates=coordinates)
        )
    return False


def _defined_for_any_values(node: ast.expr, integer: Callable[[str], bool]) -> bool:
    """Whether the mask term ``node`` can be evaluated whatever its names
    hold: comparisons and conjunctions of sums, differences and products of
    names, constants, strides, coordinates of the thread and the block and
    conversions of integers (``_plain_address``).  A quotient, a remainder,
    a converted float or any other call may be what another term of its
    mask guards."""
    if isinstance(node, ast.Compare):
        return all(
            _defined_for_any_values(value, integer)
            for value in (node.left, *node.comparators)
        )
    if isinstance(node, ast.BoolOp):
        return all(_defined_for_any_values(value, integer) for value in node.values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _defined_for_any_values(node.operand, integer)
    if (
        isinstance(node, ast.Call)
        and not node.keywords
        and ast.unparse(node.func) in _COMPARISON_CALLS
    ):
        return all(_defined_for_any_values(value, integer) for value in node.args)
    if isinstance(node, ast.Constant) and type(node.value) is bool:
        return True
    return _plain_address(node, integer, coordinates=True)


_FLOAT_CASTS = frozenset(
    f"cutlass.{name}" for name in ("Float16", "BFloat16", "Float32")
)


# The loads that name the type of the element they read as their second
# argument, and the integer element types.
_TYPED_LOADS = frozenset(
    {"cute.arch.load", "_cute_scalar_policy_load", "_cute_element_policy_load"}
)
_INTEGER_ELEMENTS = frozenset(
    f"cutlass.{sign}{bits}" for sign in ("Int", "Uint") for bits in (8, 16, 32, 64)
)


def _integer_element_load(node: ast.expr) -> bool:
    """Whether ``node`` is one load of an element of an integer type:
    ``cute.arch.load(pointer, cutlass.Int64, ...)`` and the policy loads of
    its form."""
    return (
        isinstance(node, ast.Call)
        and len(node.args) >= 2
        and ast.unparse(node.func) in _TYPED_LOADS
        and ast.unparse(node.args[1]) in _INTEGER_ELEMENTS
    )


class _IntegerLoadsAsConstants(ast.NodeTransformer):
    """An expression with an integer constant for each load of an integer
    element: what ``_integer_expression`` judges the same, the kind of the
    value being all it asks."""

    def visit_Call(self, node: ast.Call) -> ast.expr:
        if _integer_element_load(node):
            return ast.Constant(value=0)
        self.generic_visit(node)
        return node


def integer_element_load_names(
    body: list[ast.stmt],
    parameters: Iterable[str],
    renames: Mapping[str, str] | None = None,
) -> frozenset[str]:
    """The variables of a kernel that only ever hold a loaded element of an
    integer type: every binding of the variable in ``body`` is the single
    target of ``name = <load of an integer element>``, and it is no
    parameter.  Such a value is an integer whatever the memory holds, so
    sums and products of it are defined for any values, as an address
    computed where its mask is false has to be (``_plain_address``).

    The definition snapshots do not serve here: they forget what reads
    memory at the loop's first store.  Variables are named as the kernel's
    rename groups (``renames``) merge them, so a name sharing its variable
    with another binding does not count."""
    renames = renames or {}
    bindings: Counter[str] = Counter()
    loads: Counter[str] = Counter()
    excluded = {renames.get(name, name) for name in parameters}
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                bindings[renames.get(node.id, node.id)] += 1
            elif isinstance(
                node,
                (
                    ast.arg,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.alias,
                    ast.Global,
                    ast.Nonlocal,
                    ast.ExceptHandler,
                ),
            ):
                # (bindings without a Name node: ``_bound_names`` knows
                # their names, and a nested scope's own names with them)
                excluded.update(renames.get(name, name) for name in _bound_names(node))
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and _integer_element_load(node.value)
            ):
                name = node.targets[0].id
                loads[renames.get(name, name)] += 1
    return frozenset(
        name
        for name, count in loads.items()
        if bindings[name] == count and name not in excluded
    )


def _stored_value_defined(node: ast.expr, integer: Callable[[str], bool]) -> bool:
    """Whether the value a store appends for its flush can be evaluated
    where the store's mask is false: names, constants, their sums,
    differences and products, conversions to a float, bit casts, conversions
    of integers (``_plain_address``), and loads, which are sites of their
    own.  The body evaluates the value under the store's mask; the arm of a
    store with its own condition evaluates it on every lane."""
    if isinstance(node, (ast.Name, ast.Constant)):
        return True
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult)
    ):
        return _stored_value_defined(node.left, integer) and _stored_value_defined(
            node.right, integer
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _stored_value_defined(node.operand, integer)
    if not isinstance(node, ast.Call) or node.keywords:
        return False
    if _plain_scalar_load_pointer(node) is not None:
        return True
    if len(node.args) != 1:
        return False
    if isinstance(node.func, ast.Attribute) and node.func.attr == "bitcast":
        return _stored_value_defined(node.func.value, integer)
    name = ast.unparse(node.func)
    if name in _FLOAT_CASTS:
        return _stored_value_defined(node.args[0], integer)
    return name in _ADDRESS_CASTS and _plain_address(
        node.args[0], integer, converted=True
    )


def _zero_constant(node: ast.expr, dtype: str) -> bool:
    """Whether ``node`` is ``dtype(0)``: the element of an all-zero packet."""
    if not (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == dtype
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
    ):
        return False
    value = node.args[0].value
    if type(value) is int:
        return value == 0
    return type(value) is float and value == 0.0 and math.copysign(1.0, value) > 0


def _expression_reads(value: ast.expr) -> frozenset[str]:
    return frozenset(ReadWrites.from_ast(value).reads)


def _forget_definitions(
    definitions: dict[str, ast.expr],
    writes: set[str],
    reads: Callable[[ast.expr], frozenset[str]] = _expression_reads,
) -> None:
    """Drop expressions that no longer denote their assignment-time value."""
    pending = set(writes)
    while pending:
        invalidated = {
            name
            for name, value in definitions.items()
            if name in pending or not pending.isdisjoint(reads(value))
        }
        for name in invalidated:
            definitions.pop(name)
        pending = invalidated


def _i32_offset(node: ast.expr, names: frozenset[str] = frozenset()) -> bool:
    """Require one final modular index width before reasoning about adjacency.

    Widening an intermediate signed wrap can create a discontinuity even when
    its algebraic lane coefficient is one. Generated Int32 pointer offsets
    avoid this: an aligned power-of-two fragment cannot cross their wrap.
    """
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return -(1 << 31) <= node.value < (1 << 31)
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Call):
        return (
            ast.unparse(node.func) == "cutlass.Int32"
            and len(node.args) == 1
            and not node.keywords
        )
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult)
    ):
        return _i32_offset(node.left, names) and _i32_offset(node.right, names)
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.FloorDiv)
        and isinstance(node.right, ast.Constant)
        and type(node.right.value) is int
        and 0 < node.right.value < (1 << 31)
    ):
        return _i32_offset(node.left, names)
    return False


def _specialize_fragment_mask(
    loop: ast.For, predicate: ast.expr, lane: str, value: bool
) -> ast.For:
    """Keep scalar live-outs and arithmetic while folding a uniform mask.

    In particular, adding masked zero to a reduction carry is retained. Simply
    dropping the inactive loop could change signed-zero or NaN behavior.
    """
    key = ast.dump(predicate, include_attributes=False)
    result = ast.parse(ast.unparse(loop)).body[0]
    assert isinstance(result, ast.For)

    # Truthiness of a numeric predicate does not identify its value or type.
    # Only replace expressions whose value itself is known to be Boolean.
    # Otherwise an arithmetic use of a mask such as Int32(2) would become 1.
    def boolean_value(node: ast.expr) -> bool:
        if isinstance(node, ast.Constant):
            return type(node.value) is bool
        if isinstance(node, ast.Compare):
            return True
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return True
        if isinstance(node, ast.BoolOp):
            return all(boolean_value(value) for value in node.values)
        return (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "cutlass.Boolean"
            and len(node.args) == 1
            and not node.keywords
        )

    if not boolean_value(predicate):
        return result
    snapshots = _definition_snapshots(result.body)
    if snapshots is None:
        return result

    class Fold(ast.NodeTransformer):
        def __init__(self, definitions: dict[str, ast.expr]) -> None:
            self.definitions = definitions

        def visit(self, node: ast.AST) -> ast.AST | list[ast.stmt] | None:
            if isinstance(node, ast.expr):
                expanded = _expand(node, self.definitions, lane)
                if ast.dump(expanded, include_attributes=False) == key:
                    return ast.Constant(value=value)
            return super().visit(node)

        def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
            test = self.visit(node.test)
            if isinstance(test, ast.Constant) and type(test.value) is bool:
                branch = self.visit(node.body if test.value else node.orelse)
                assert isinstance(branch, ast.expr)
                return branch
            return self.generic_visit(node)

        def visit_If(self, node: ast.If) -> ast.AST | list[ast.stmt]:
            test = self.visit(node.test)
            if isinstance(test, ast.Constant) and type(test.value) is bool:
                body = node.body if test.value else node.orelse
                return [item for item in body if not isinstance(item, ast.Pass)]
            return self.generic_visit(node)

    body: list[ast.stmt] = []
    for statement, definitions in zip(result.body, snapshots, strict=True):
        rewritten = Fold(definitions).visit(statement)
        if isinstance(rewritten, list):
            body.extend(rewritten)
        elif isinstance(rewritten, ast.stmt):
            body.append(rewritten)
    result.body = body or [ast.Pass()]
    return result


def _calls_lane_assembly(loop: ast.For) -> bool:
    """Whether ``loop`` calls inline assembly that is scalar arithmetic: a rounded
    product, or what ``cute_asm_packets`` admits."""
    # ``pure_lane_packets`` builds on this module.
    from .pure_lane_packets import is_pure_inline_asm_call

    return any(
        isinstance(node, ast.Call) and is_pure_inline_asm_call(node)
        for node in ast.walk(loop)
    )


# Unswitched bounds per lane loop: every one doubles the loop's code.
_MAX_MASK_SWITCHES = 3
_BOUND_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def _bound_fact(
    term: ast.expr,
    definitions: dict[str, ast.expr],
    integer: Callable[[ast.expr, dict[str, ast.expr]], int | None],
    depth: int = 0,
) -> tuple[ast.expr, int, bool] | None:
    """``(value, bound, below)`` when ``term`` compares an expression with an
    integer constant on its right (``integer``): ``value < bound`` if
    ``below``, else ``value >= bound``.  Names are read through
    ``definitions``.  The forms are equivalent for an integer ``value``
    only, which the caller proves.
    """
    if depth > 8:
        return None
    if isinstance(term, ast.Name):
        definition = definitions.get(term.id)
        if definition is None:
            return None
        return _bound_fact(definition, definitions, integer, depth + 1)
    if isinstance(term, ast.UnaryOp) and isinstance(term.op, ast.Not):
        fact = _bound_fact(term.operand, definitions, integer, depth + 1)
        return None if fact is None else (fact[0], fact[1], not fact[2])
    if isinstance(term, ast.Compare) and len(term.ops) == 1:
        operator, left, right = type(term.ops[0]), term.left, term.comparators[0]
    elif (
        isinstance(term, ast.Call)
        and ast.unparse(term.func) in COMPARISON_CALLS
        and len(term.args) == 2
        and not term.keywords
    ):
        operator = COMPARISON_CALLS[ast.unparse(term.func)]
        left, right = term.args
    else:
        return None
    if operator not in _BOUND_OPS:
        return None
    bound = integer(right, definitions)
    if bound is None:
        return None
    if operator in (ast.LtE, ast.Gt):
        bound += 1
    return left, bound, operator in (ast.Lt, ast.LtE)


def _conjuncts(
    term: ast.expr,
    definitions: dict[str, ast.expr],
    depth: int = 0,
    names: frozenset[str] = frozenset(),
) -> list[ast.expr]:
    """Terms that all hold where ``term`` does: the operands of ``and`` and
    of ``&`` (the spelling of a conjunction of two Boolean tensors), read
    through ``definitions``.  An operand of ``&`` that is no Boolean may be
    true where the conjunction is zero, so the converse holds only when
    every term is a comparison.

    The terms are final: a caller reads each as it stands and does not
    take it apart again.  A name is read through its definition once on a
    path (``names``): one that is defined by itself (``lo = lo & (row <
    64)``, whose definition reads the value from before it) comes back as
    a term, and so does a conjunction below the depth this reads to."""
    if depth <= 8:
        if isinstance(term, ast.Name):
            definition = definitions.get(term.id)
            if term.id not in names and isinstance(definition, (ast.BoolOp, ast.BinOp)):
                parts = _conjuncts(
                    definition, definitions, depth + 1, names | {term.id}
                )
                if len(parts) > 1:
                    return parts
        elif isinstance(term, ast.BoolOp) and isinstance(term.op, ast.And):
            return [
                part
                for value in term.values
                for part in _conjuncts(value, definitions, depth + 1, names)
            ]
        elif isinstance(term, ast.BinOp) and isinstance(term.op, ast.BitAnd):
            return [
                part
                for value in (term.left, term.right)
                for part in _conjuncts(value, definitions, depth + 1, names)
            ]
    return [term]


def _float_literal(node: ast.Call) -> bool:
    """Whether ``node`` is ``float('-inf')``, ``float('inf')`` or
    ``float('nan')``: the identity of an extremum as the scalar lowering
    spells it, a constant."""
    return (
        isinstance(node.func, ast.Name)
        and node.func.id == "float"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value in ("-inf", "inf", "nan")
    )


def _holds_extremum(body: list[ast.stmt]) -> bool:
    """Whether ``body`` calls an fp32 extremum of the DSL or spells the
    identity of one (``_EXTREMA``, ``_float_literal``): what
    ``_Vectorizer.accesses`` reads as a value outside a private fragment,
    so that a lane loop which accumulates an extremum takes packets.  The
    test goes by the call and the constant, not by their role: a pointwise
    loop that fills or masks with ``float('-inf')`` takes packets by it
    too, under the same conditions."""
    return any(
        isinstance(node, ast.Call)
        and (ast.unparse(node.func) in _EXTREMA or _float_literal(node))
        for statement in body
        for node in ast.walk(statement)
    )


def _constant_test(node: ast.expr) -> bool | None:
    if isinstance(node, ast.Constant) and type(node.value) is bool:
        return node.value
    return None


def _accesses(
    body: list[ast.stmt],
    extra_pure_call: Callable[[ast.Call], bool] | None = None,
    private_access: Callable[[ast.Subscript], bool] | None = None,
) -> list[_Access]:
    result: list[_Access] = []

    # Named CuTe tensor subscripts can read global memory. Only the pointer
    # operations below participate in our alias and ordering proof, so reject
    # every other subscript except immutable layout and thread coordinates.
    # Inspect predicates and pointer expressions too: visit() handles those
    # specially and does not recursively traverse all their children.
    for statement in body:
        for node in ast.walk(statement):
            if not isinstance(node, ast.Subscript):
                continue
            if private_access is not None and private_access(node):
                continue
            if not (
                isinstance(node.ctx, ast.Load)
                and isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int
                and node.slice.value >= 0
            ):
                raise _Decline
            value = node.value
            if (
                isinstance(value, ast.Attribute)
                and value.attr == "stride"
                and isinstance(value.value, ast.Attribute)
                and value.value.attr == "layout"
                and isinstance(value.value.value, ast.Name)
            ):
                continue
            if (
                isinstance(value, ast.Call)
                and ast.unparse(value.func)
                in ("cute.arch.thread_idx", "cute.arch.block_idx")
                and not value.args
                and not value.keywords
                and node.slice.value < 3
            ):
                continue
            raise _Decline

    def visit(node: ast.AST, statement: int, guards: list[ast.expr]) -> None:
        if isinstance(node, ast.IfExp):
            # A predicate may not itself perform memory accesses or effects.
            if any(
                isinstance(item, ast.Call)
                and ast.unparse(item.func)
                not in _CASTS | PURE_HELPERS | _COMPARISON_CALLS
                and not (extra_pure_call is not None and extra_pure_call(item))
                for item in ast.walk(node.test)
            ):
                raise _Decline
            visit(node.body, statement, [*guards, node.test])
            visit(
                node.orelse,
                statement,
                [*guards, ast.UnaryOp(op=ast.Not(), operand=node.test)],
            )
            return
        if isinstance(node, ast.If):
            if not (
                len(node.body) == 1
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Call)
                and _plain_scalar_store_pointer(node.body[0].value) is not None
                and all(isinstance(item, ast.Pass) for item in node.orelse)
            ):
                raise _Decline
            visit(node.body[0], statement, [*guards, node.test])
            return
        if isinstance(
            node,
            (ast.For, ast.While, ast.Break, ast.Continue, ast.Return, ast.AugAssign),
        ):
            raise _Decline
        if isinstance(node, ast.Assign) and not all(
            isinstance(target, ast.Name)
            or isinstance(target, ast.Subscript)
            and private_access is not None
            and private_access(target)
            for target in node.targets
        ):
            raise _Decline
        if isinstance(node, ast.Call):
            load = _plain_scalar_load_pointer(node) or _policy_scalar_load_pointer(node)
            store = _plain_scalar_store_pointer(node)
            if load is not None or store is not None:
                pointer = load if load is not None else store
                assert pointer is not None
                result.append(
                    _Access(
                        node,
                        pointer,
                        _conjunction(guards),
                        statement,
                        store is not None,
                        tuple(guards[1:]),
                    )
                )
                # Visit the receiver pointer expression so impure calls inside
                # an inline address expression still decline (e.g. a load kept
                # scalar under partial load vectorization).
                if isinstance(node.func, ast.Attribute) and node.func.value is pointer:
                    visit(pointer, statement, guards)
                for arg in node.args:
                    visit(arg, statement, guards)
                return
            if _store_list_append(node):
                for arg in node.args:
                    visit(arg, statement, guards)
                return
            if _device_pointer_call(node):
                for arg in node.args:
                    visit(arg, statement, guards)
                return
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "toint"
                and not node.args
                and not node.keywords
            ):
                visit(node.func.value, statement, guards)
                return
            name = ast.unparse(node.func)
            # Scalar comparisons (``operator.ge(a, b)``) are pure like the
            # ``ast.Compare`` forms the scalar lowering also emits.
            if name not in _CASTS | _PURE | PURE_HELPERS | _COMPARISON_CALLS and (
                name not in ("cute.arch.thread_idx", "cute.arch.block_idx")
            ):
                if not (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "bitcast"
                    and len(node.args) == 1
                    and not node.keywords
                ) and not (extra_pure_call is not None and extra_pure_call(node)):
                    raise _Decline
        for child in ast.iter_child_nodes(node):
            visit(child, statement, guards)

    for index, statement in enumerate(body):
        visit(statement, index, [])
    return result


class _FlatOffsets(ast.NodeTransformer):
    """``x.iterator + indices_0 * stride[0] + indices_1 * stride[1]`` as ``x.iterator +
    offsets_0_1`` for a tensor with the strides of a dense one of the tile's extents, so
    that the address steps by one from lane to lane."""

    def __init__(
        self, tile: UnevenTile, strides: Mapping[tuple[str, int], int]
    ) -> None:
        self.tile = tile
        self.strides = strides

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        root = _single_tensor_iterator_root(node)
        if root is not None and self.is_flat(root, ast.unparse(node)):
            return ast.parse(
                f"{root}.iterator + cutlass.Int32({self.tile.offset})", mode="eval"
            ).body
        self.generic_visit(node)
        return node

    def is_flat(self, tensor: str, address: str) -> bool:
        extents = self.tile.extents
        flat = [{f"{tensor}.iterator"}]
        for dim, index in enumerate(self.tile.indices):
            if extents[dim] == 1:
                # ``x`` of ``[1, 1021]`` has a 0 for its row, and any stride there.
                names = (index, "0")
            elif self.strides.get((tensor, dim)) == math.prod(extents[dim + 1 :]):
                names = (index,)
            else:
                return False
            stride = f"cutlass.Int32({tensor}.layout.stride[{dim}])"
            flat.append({f"cutlass.Int32({name}) * {stride}" for name in names})
        terms = address.split(" + ")
        return len(terms) == len(flat) and all(
            term in same for term, same in zip(terms, flat, strict=True)
        )


class _Vectorizer:
    def __init__(
        self,
        body: list[ast.stmt],
        *,
        strides: dict[tuple[str, int], int],
        alignments: dict[str, int],
        dtypes: dict[str, str],
        disjoint: set[frozenset[str]],
        constexpr: dict[str, int],
        non_integer_constexprs: frozenset[str] = frozenset(),
        parameter_names: frozenset[str] = frozenset(),
        comparison_literals: frozenset[str] = frozenset(),
        float_names: frozenset[str] = frozenset(),
        nonboolean_parameters: frozenset[str] = frozenset(),
        integer_parameters: frozenset[str] = frozenset(),
        integer_locals: frozenset[str] = frozenset(),
        numeric_scope: list[ast.stmt] | None = None,
        tensor_ranks: Mapping[str, int] | None = None,
        integer_tensors: frozenset[str] = frozenset(),
        private_accesses: frozenset[str] = frozenset(),
        storage: frozenset[str] = frozenset(),
        register_accesses: frozenset[str] = frozenset(),
        unshadowed_abs: bool = False,
        store_tiers: bool = False,
        divided: Mapping[int, ast.For] | None = None,
        packet_policies: Mapping[str, CachePolicy | None] | None = None,
        device_pointers: bool = False,
        inline_asm: bool = False,
        masked_packets: bool = False,
        renames: Mapping[str, str] | None = None,
        integer_loads: frozenset[str] = frozenset(),
        copied_rows: frozenset[str] = frozenset(),
        whole_chunk_flags: AbstractSet[str] = frozenset(),
        moved: frozenset[str] = frozenset(),
        unplaced: frozenset[str] = frozenset(),
        fixed_bases: bool = False,
        rounded_products: bool = False,
        uneven_tiles: Mapping[str, UnevenTile] | None = None,
        resized: frozenset[str] = frozenset(),
        extents: dict[str, int] | None = None,
        memory: MemoryFacts | None = None,
        merged_flat: bool = False,
        joined: Mapping[int, ast.For | None] | None = None,
        fold_sites: Mapping[str, Collection[str]] | None = None,
        unversioned_aot: bool = False,
    ) -> None:
        self.store_tiers = store_tiers
        self.copied_rows = copied_rows
        self.whole_chunk_flags = whole_chunk_flags
        self.moved = moved
        self.unplaced = unplaced
        self.fixed_bases = fixed_bases
        self.uneven_tiles = dict(uneven_tiles or {})
        # The tensors whose traced strides a call may not have
        # (``_untraced_tensors``): a loop that accesses one narrows no
        # load and gives an extremum's lanes no packets.
        self.resized = resized
        # Whether an unversioned AOT bundle may hold the code
        # (``ConfigSpec.unversioned_aot_code``).  Such a bundle launches it
        # for inputs at any base residue, so a loop that loaded single
        # elements there keeps them: its loads take no narrower tier
        # (``_emit``) and the lanes of an extremum no packets
        # (``accesses``).
        self.unversioned_aot = unversioned_aot
        # ``CuteLaneState.lane_fold_reduce_sites``: the reduces recorded in
        # each lane loop, by which ``fold_lane_reductions`` knows the loops
        # it folds, and how many such loops enclose the statements ``body``
        # is rewriting (``accesses``).
        self.fold_sites = fold_sites or {}
        self._folded_lane_depth = 0
        # ``cute_merged_flat_packets``: the copy of a loop that is tried
        # where the loop declines joins a flat tile's coordinates
        # (``flat_coordinates``; ``joined``: the ``id`` of each copy that
        # joined some, with the copy of its loop that only divides), and a
        # pointer prefix that the copy leaves as a quotient of the lane's
        # base is an integer by the enclosing scope's definitions
        # (``pointer_prefix_guards``).  Both for the loop being emitted only
        # where ``_emit`` allows them (``_merged_flat_loop``): a loop that
        # loads and stores needs its storage proven apart, and without the
        # proof takes the copy that only divides.
        self.merged_flat = merged_flat
        self.joined = joined or {}
        self._merged_flat_loop = False
        self._allow_partial_loads = False
        # ``integer_element_load_names``: the variables that only ever hold
        # a loaded integer element, integers on evidence (``integer_valued``).
        self.integer_loads = integer_loads
        # ``CuteDeviceFunctionState.element_packet_policies``: the hint of a
        # 2-byte tensor's loads, which its element loads cannot carry.
        self.packet_policies = dict(packet_policies or {})
        # ``lane_invariant_division.uniform_load_predicates``: the copy of a
        # vector loop whose lane quotients and remainders divide the lane
        # base, by the ``id`` of the loop, tried where the loop declines.
        self.divided = dict(divided or {})
        # ``cute_masked_packets``: a mask term that reads no lane conditions
        # its site's packets instead of the arm (see the module docstring).
        self.masked_packets = masked_packets
        # The device function's rename groups, each name to the one its
        # group becomes: a carried value has several names (the two sides of
        # ``v_3 = acc + x``) until the final rename makes them one.
        self.renames = dict(renames or {})
        self.proof_renames = {
            name: target for name, target in self.renames.items() if name != target
        }
        # ``cute_asm_packets``: inline assembly proven to be scalar arithmetic
        # is a pure call of the lane loop (see the module docstring).
        self.inline_asm = inline_asm
        # ``mul.rn``, as pure as the ``*`` that it replaces.
        self.rounded_products = rounded_products
        # ``cute_pointer_packets``: packets through device pointers too, their
        # alignment and their distance from the other accesses checked at run
        # time (see the module docstring).
        self.device_pointers = device_pointers
        # ``cute_realign_packet_loads``: on when ``extents`` is given, the
        # elements from each tensor's first to one past its last for the
        # tensors whose loads may be realigned (``static_tensor_extent``).
        # ``memory`` holds the device function's tensor arguments, the
        # pairs proven disjoint and the arguments the kernel may store
        # through (``device_memory_facts``): a loop takes realigned
        # packets, or is unswitched for them, only where every tensor the
        # kernel may store through is proven apart from all the others
        # (``MemoryFacts.proven_apart``; without ``memory`` none is).  Both
        # are decided on the names the kernel's statements bind (what a
        # loop writes, the definitions ahead of it), so they are for a
        # kernel that holds nothing but what the emitters write
        # (``lane_statements.emitted_forms_only``): any other is vectorized
        # as it is without the knob.
        self.realign_loads = extents is not None and emitted_forms_only(body)
        self.extents = extents or {}
        self.memory = memory or MemoryFacts()
        self.strides = strides
        self.alignments = alignments
        self.dtypes = dtypes
        self.disjoint = disjoint
        formals = (
            parameter_names
            | dtypes.keys()
            | integer_parameters
            | non_integer_constexprs
            | constexpr.keys()
        )
        runtime = formals - non_integer_constexprs - constexpr.keys()
        constexpr_names = non_integer_constexprs | constexpr.keys()
        # A Philox callback hands the vectorizer a single replacement loop.
        # Determine the ranges and runtime provenance of its captured
        # values in the containing kernel, as for an ordinary lane loop.
        numeric_body = body if numeric_scope is None else numeric_scope
        constants = dict(constexpr)
        if self.proof_renames:
            # The emitted function merges the names of a carried value.
            # Bound every assignment to that final name in a private AST.
            numeric_body = ast_rename(
                deep_clone(ast.Module(body=numeric_body, type_ignores=[])),
                self.proof_renames,
            ).body
            formals = {self.canonical(name) for name in formals}
            runtime = {self.canonical(name) for name in runtime}
            constexpr_names = {self.canonical(name) for name in constexpr_names}
            constants = {
                name: value
                for name, value in constexpr.items()
                if self.aliases({name}) == {name}
            }
        self.address_facts = _MaskedAddressFacts.from_body(
            numeric_body,
            formals,
            integer_parameters={
                self.canonical(name) for name in integer_parameters | integer_locals
            },
            integer_tensors={self.canonical(name) for name in integer_tensors},
            constexpr_names=constexpr_names,
            constexpr_values=constants,
            runtime_parameters=runtime - constexpr_names,
            tensor_ranks={
                self.canonical(name): rank
                for name, rank in (tensor_ranks or {}).items()
                if self.aliases({name}) == {name}
            },
            numeric_parameters={
                self.canonical(name)
                for name in float_names | integer_parameters | comparison_literals
                if self.aliases({name}) == {name}
            },
            nonboolean_parameters={
                self.canonical(name)
                for name in nonboolean_parameters | float_names
                if self.aliases({name}) == {name}
            },
            nonboolean_tensors={
                self.canonical(name)
                for name, dtype in dtypes.items()
                if dtype != "cutlass.Boolean" and self.aliases({name}) == {name}
            }
            | {
                self.canonical(name)
                for name in integer_tensors
                if self.aliases({name}) == {name}
            },
        )
        self.loads = Counter(
            self.canonical(node.id)
            for statement in body
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        )
        self.used = {
            node.id
            for statement in body
            for node in ast.walk(statement)
            if isinstance(node, ast.Name)
        }
        # These prove integer kind, not a narrowing width. Any write removes
        # the parameter fact, even when it occurs in a conditional scope.
        local_writes = self.aliases(
            {name for statement in body for name in _binding_write_roots(statement)}
        )
        writes = (
            local_writes
            if numeric_scope is None
            else self.aliases(
                {
                    name
                    for statement in numeric_scope
                    for name in _binding_write_roots(statement)
                }
            )
        )
        # An incoming constant can prove alignment or an integer offset only
        # while it retains its value across all the emitted name's writes.
        self.constexpr = {
            name: value
            for name, value in constexpr.items()
            if name not in writes and self.aliases({name}) == {name}
        }
        # A literal name is safe to compare only while it still denotes
        # that constexpr in the final device function.
        self.comparison_literals = frozenset(
            name
            for name in (comparison_literals | float_names) - writes
            if self.aliases({name}) == {name}
        )
        self.float_names = self.comparison_literals & float_names
        # A Philox loop can read a local carried from a later write in a
        # prior iteration. Its incoming type must hold across its full
        # enclosing scope before it can justify consecutive addresses.
        self.integer_parameters = (integer_parameters - writes) | {
            name
            for name in integer_locals - local_writes
            if self.address_facts.is_integer(self.canonical(name))
        }
        self.integer_tensors = integer_tensors - writes
        # The caller proves the generated function/module bindings; reject
        # local rebindings visible in the supplied body as well.
        self.unshadowed_abs = (
            unshadowed_abs
            and "abs" not in (writes | dtypes.keys() | constexpr.keys())
            and not any(
                isinstance(
                    node,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                        ast.ClassDef,
                        ast.Import,
                        ast.ImportFrom,
                        ast.Global,
                        ast.Nonlocal,
                    ),
                )
                and "abs" in _bound_names(node)
                for statement in body
                for node in ast.walk(statement)
            )
        )
        self.private_accesses = private_accesses
        # Register fragments proven private (bound once, read and written
        # through subscripts alone): storage the definition snapshots never
        # freeze, so a write to their slots invalidates what reads them by
        # name and nothing else.  Frozen, the allocation would make the write
        # a mutation through an alias of what the call reads, the ``cute``
        # and ``cutlass`` modules every address reads.
        self.storage = storage
        self.register_accesses = register_accesses
        # Definitions are frozen clones that no pass mutates, so their read
        # sets can be memoized by node identity for the scope invalidation.
        self._definition_reads: dict[ast.expr, frozenset[str]] = {}
        self.changed = 0

    def canonical(self, name: str) -> str:
        """The name ``name`` has once the kernel's rename groups are merged."""
        return self.renames.get(name, name)

    def aliases(self, names: AbstractSet[str]) -> set[str]:
        """``names`` with every other name of their rename groups: all the
        names their variables have until the kernel's final rename."""
        variables = {self.canonical(name) for name in names}
        return {
            *names,
            *variables,
            *(name for name in self.renames if self.canonical(name) in variables),
        }

    def fresh(self, prefix: str) -> str:
        name = prefix
        while name in self.used:
            name += "_"
        self.used.add(name)
        return name

    def in_parts(self, guard: ast.expr) -> tuple[list[ast.stmt], ast.expr]:
        """``guard`` with at most ``_GUARD_TERMS`` terms, and what runs ahead of it
        (``chain_in_parts``)."""
        if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And):
            return chain_in_parts(guard, "_helion_packet_guard", self.fresh)
        return [], guard

    def accesses(self, body: list[ast.stmt], lane: str) -> list[_Access]:
        uneven = lane in self.uneven_tiles
        # An extremum over the lanes (``acc = cute.arch.fmax(acc, x,
        # nan=True)`` from the identity ``float('-inf')``) is a value of
        # its operands, so a loop that accumulates one takes packets.  Not
        # inside a lane loop whose reductions ``fold_lane_reductions`` folds
        # across its lanes: that pass reads straight-line lane bodies, and
        # the guard of a packet arm around the accumulate is not one.  (A
        # private fragment's loop is no such body.)  Nor in code that an
        # unversioned AOT bundle may hold, where such a loop loaded single
        # elements; ``_emit`` asks the storage proof of the loops this
        # admits (``_holds_extremum``).
        extrema = bool(self.private_accesses) or not (
            self._folded_lane_depth or self.unversioned_aot
        )
        if not (
            self.register_accesses
            or self.unshadowed_abs
            or self.inline_asm
            or self.rounded_products
            or uneven
            or extrema
        ):
            return _accesses(body)
        # ``pure_lane_packets`` builds on this module.
        from .pure_lane_packets import is_pure_inline_asm_call

        return _accesses(
            body,
            extra_pure_call=lambda call: (
                self.inline_asm
                and is_pure_inline_asm_call(call)
                or self.rounded_products
                and is_rounded_multiply(call)
                or uneven
                and ast.unparse(call.func).startswith("cute.math.")
                or self.unshadowed_abs
                and isinstance(call.func, ast.Name)
                and call.func.id == "abs"
                and len(call.args) == 1
                and not isinstance(call.args[0], ast.Starred)
                and not call.keywords
                or (uneven or extrema)
                and (ast.unparse(call.func) in _EXTREMA or _float_literal(call))
                # The RNG scalar comparison is still an operator call here;
                # these are exactly the already supported ast.Compare forms.
                or bool(self.register_accesses)
                and ast.unparse(call.func) in _COMPARISON_CALLS
                and len(call.args) == 2
                and not call.keywords
            ),
            private_access=lambda node: (
                ast.dump(node, include_attributes=False)
                in self.private_accesses | self.register_accesses
            ),
        )

    def snapshots(
        self, body: list[ast.stmt], outer: dict[str, ast.expr] | None = None
    ) -> list[dict[str, ast.expr]] | None:
        """The definitions ahead of each statement of ``body``, with those that
        ``outer``, the enclosing scope, has for the names that ``body`` assigns.
        Each root loop but the first updates the program id::

            pid_shared = cutlass.Int32(cute.arch.block_idx()[0])
            if pid_shared < 882:
                ...
            else:
                pid_shared = pid_shared - cutlass.Int32(882)
                tile_offset_1 = pid_shared * _BLOCK_SIZE_0

        Its offsets are Int32 because the enclosing definition is.  Without that,
        its loads and stores would stay single elements, as they do without
        ``fixed_bases``.  The other names of ``outer`` stay names: written out, they
        could make a definition too large to freeze."""
        assigned = {
            assignment[0]
            for assignment in map(name_assignment, body)
            if self.fixed_bases and assignment is not None
        }
        return _memory_definition_snapshots(
            body,
            admit=lambda name, _value: name not in self.storage,
            written_aliases=self.aliases if self.proof_renames else None,
            entry={k: v for k, v in (outer or {}).items() if k in assigned},
        )

    def memory_width(self, width: int, itemsize: int) -> int:
        # Lanes per memory transaction: a lane loop wider than sixteen bytes
        # (an eight-lane RNG packet of fp32, a ``cute_vector_widths`` of 16
        # on a 16-bit dtype) issues several sixteen-byte packets per access
        # site instead of declining to a scalar loop.  Alignment and the
        # complete-fragment guard still cover all lanes.
        return min(width, 16 // itemsize)

    def specialize_mask(
        self, loop: ast.For, predicate: ast.expr, lane: str, value: bool
    ) -> ast.For:
        return _specialize_fragment_mask(loop, predicate, lane, value)

    def divisible(
        self,
        node: ast.expr,
        width: int,
        definitions: dict[str, ast.expr],
        multiples: dict[str, int],
        active: frozenset[str] = frozenset(),
    ) -> bool:
        exact = _lane_scale_value(node, self.strides)
        if exact is not None:
            return exact % width == 0
        if isinstance(node, ast.Name):
            if node.id in multiples and multiples[node.id] % width == 0:
                return True
            if node.id in self.constexpr:
                return self.constexpr[node.id] % width == 0
            value = definitions.get(node.id)
            return (
                value is not None
                and node.id not in active
                and self.divisible(
                    value, width, definitions, multiples, active | {node.id}
                )
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return self.divisible(node.operand, width, definitions, multiples, active)
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func)
            in ("cutlass.Int32", "cutlass.Int64", "cutlass.Uint32", "cutlass.Uint64")
            and len(node.args) == 1
            and not node.keywords
        ):
            return self.divisible(node.args[0], width, definitions, multiples, active)
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == _PYTHON_MOD
            and len(node.args) == 2
            and not node.keywords
        ):
            # a % d = a - d * (a // d): a multiple of width when a and d are.
            return all(
                self.divisible(arg, width, definitions, multiples, active)
                for arg in node.args
            )
        if isinstance(node, ast.BinOp):
            left = self.divisible(node.left, width, definitions, multiples, active)
            right = self.divisible(node.right, width, definitions, multiples, active)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return left and right
            if isinstance(node.op, ast.Mult):
                if left or right:
                    return True
                for factor, other in ((node.left, node.right), (node.right, node.left)):
                    exact_factor = _lane_scale_value(factor, self.strides)
                    if exact_factor is not None and exact_factor != 0:
                        g = math.gcd(width, abs(exact_factor))
                        if g > 1 and self.divisible(
                            other, width // g, definitions, multiples, active
                        ):
                            return True
                return False
            if isinstance(node.op, ast.Mod):
                # a % d = a - d * q for an integer q (truncating or floor
                # division alike): a multiple of width when a and d are.
                return left and right
        return False

    def _spelled_out(
        self, node: ast.expr, definitions: dict[str, ast.expr]
    ) -> ast.expr:
        return _expand(
            node,
            {
                **{
                    name: ast.Constant(value=value)
                    for name, value in self.constexpr.items()
                },
                **definitions,
            },
            "",
        )

    def integer(self, node: ast.expr, definitions: dict[str, ast.expr]) -> int | None:
        return _lane_scale_value(self._spelled_out(node, definitions), self.strides)

    def bound(self, node: ast.expr, definitions: dict[str, ast.expr]) -> int | None:
        """``integer`` for the bound of a comparison (``_bound_fact``): None
        also where the device may compare with another value.  ``integer``
        reads through a cast, but ``cutlass.Int32(...)`` narrows its operand
        to 32 bits (``cutlass.Int32(1 << 32)`` is 0), Int32 arithmetic
        wraps there, and a comparison with an unsigned value that is at
        least as wide as the bound's type converts the bound to unsigned
        (``cutlass.Uint32(row) >= cutlass.Int32(-1)`` compares with
        4294967295; against an Int64 bound a Uint32 is compared as an
        Int64).  So every part of the expression that has an integer value
        has one from 0 to the largest Int32: then no cast narrows, no
        operation wraps and no conversion of the comparison changes the
        bound, whatever integer type the compared value has (the bound is
        of literals, Int32 and Int64 casts and proven strides, which is all
        that ``integer`` reads through: no part of it is unsigned)."""
        value = self._spelled_out(node, definitions)
        for part in ast.walk(value):
            if isinstance(part, ast.expr):
                exact = _lane_scale_value(part, self.strides)
                if exact is not None and not 0 <= exact < 2**31:
                    return None
        return _lane_scale_value(value, self.strides)

    def prefix_divisible(
        self,
        node: ast.expr,
        width: int,
        definitions: dict[str, ast.expr],
        int32_names: frozenset[str],
        active: frozenset[str] = frozenset(),
    ) -> bool:
        """Prove alignment of an unchanged pointer-prefix offset.

        Do not infer divisibility through a float-to-integer conversion:
        Int32(x * 4) need not be divisible by four when x is floating point.
        Separate Int32 multiplication can wrap, but its modulus is a multiple
        of every supported power-of-two vector width.
        """
        exact = _lane_scale_value(node, self.strides)
        if exact is not None:
            return exact % width == 0
        if isinstance(node, ast.Name):
            if node.id in self.constexpr:
                return self.constexpr[node.id] % width == 0
            value = definitions.get(node.id)
            return (
                value is not None
                and node.id not in active
                and self.prefix_divisible(
                    value, width, definitions, int32_names, active | {node.id}
                )
            )
        names = int32_names | frozenset(self.constexpr)
        if not _i32_offset(node, names):
            return False
        if isinstance(node, ast.Call):
            return _i32_offset(node.args[0], names) and self.prefix_divisible(
                node.args[0], width, definitions, int32_names, active
            )
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Mult):
                return self.prefix_divisible(
                    node.left, width, definitions, int32_names, active
                ) or self.prefix_divisible(
                    node.right, width, definitions, int32_names, active
                )
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return self.prefix_divisible(
                    node.left, width, definitions, int32_names, active
                ) and self.prefix_divisible(
                    node.right, width, definitions, int32_names, active
                )
            return False
        return False

    def pointer_prefix_guards(
        self,
        node: ast.expr,
        width: int,
        lane: str,
        writes: set[str],
        definitions: dict[str, ast.expr],
        int32_names: frozenset[str],
    ) -> list[ast.expr]:
        """Keep independent aligned row/batch additions in pointer arithmetic.

        Combining them into an Int32 scalar offset would introduce a different
        overflow boundary. Retain each original pointer addition and prove its
        alignment independently; only the final offset varies across lanes.
        """
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "iterator"
            and isinstance(node.value, ast.Name)
        ):
            return []
        if self.device_pointers and _device_pointer_call(node) is not None:
            # The address itself is guarded where the site is emitted.
            return []
        if (
            not isinstance(node, ast.BinOp)
            or not isinstance(node.op, ast.Add)
            or set(ReadWrites.from_ast(node.right).reads) & (writes | {lane})
            or not _i32_offset(node.right, int32_names | frozenset(self.constexpr))
            or not (
                _integer_expression(
                    node.right,
                    lane,
                    int32_names | self.constexpr.keys(),
                    integer_tensors=self.integer_tensors,
                )
                # A flat tile's outer coordinate is a quotient of the lane's
                # base once its lanes share it (``indices_0 = lane_base //
                # 387200``), and the base is a name of the enclosing scope:
                # an integer by what that scope binds it to.  (The kind is
                # all the definitions are read for: the prefix reads nothing
                # the loop writes, so its value is the one it has there.)
                # Only where the prefix as written is not proven: a prefix
                # that is an integer without the knob is one with it.
                or (
                    self._merged_flat_loop
                    and _integer_expression(
                        _expand(node.right, definitions, lane),
                        lane,
                        int32_names | self.constexpr.keys() | self.integer_parameters,
                        integer_tensors=self.integer_tensors,
                    )
                )
            )
        ):
            raise _Decline
        guards = self.pointer_prefix_guards(
            node.left, width, lane, writes, definitions, int32_names
        )
        if not self.prefix_divisible(node.right, width, definitions, int32_names):
            exact = _lane_scale_value(node.right, self.strides)
            if exact is not None:
                raise _Decline
            # A prefix is part of the pointer checked by the caller.
            # Its conversion runs under the masks whenever required.
            guards.append(
                ast.Compare(
                    left=ast.BinOp(
                        left=_clone_expr(node.right),
                        op=ast.Mod(),
                        right=ast.Constant(value=width),
                    ),
                    ops=[ast.Eq()],
                    comparators=[ast.Constant(value=0)],
                )
            )
        return guards

    def guard(
        self,
        mask: ast.expr | None,
        local: dict[str, ast.expr],
        outer: dict[str, ast.expr],
        multiples: dict[str, int],
        lane: str,
        width: int,
        writes: set[str],
        int32_names: frozenset[str],
        own: list[ast.expr] | None = None,
    ) -> tuple[list[ast.expr], bool]:
        """The terms a fragment's guard takes from ``mask`` and whether they
        make the mask one value for all lanes.  With ``own``
        (``cute_masked_packets``) the terms that read no lane go there
        instead: they condition the site's packets by themselves."""
        if mask is None:
            return [], True
        expanded = _expand(mask, local, lane)
        result = []
        uniform = True
        for term in _and_terms(expanded):
            destination = result
            if lane not in ReadWrites.from_ast(term).reads:
                candidates = [term]
                if own is not None:
                    destination = own
            elif (
                isinstance(term, ast.Compare)
                and len(term.ops) == 1
                and isinstance(term.ops[0], ast.Lt)
                and lane not in ReadWrites.from_ast(term.comparators[0]).reads
                and (
                    form := _pointer_integer_affine_form(
                        term.left, lane, self.strides, set(), "mask"
                    )
                )
                is not None
                and form[0] == 1
                # (12 lanes from a multiple of 12 on can lie on both sides of 2**31,
                # where the index wraps)
                and width & (width - 1) == 0
                and _i32_offset(
                    _expand(term.left, outer, lane),
                    int32_names
                    | frozenset(
                        k
                        for k, v in self.constexpr.items()
                        if -(1 << 31) <= v < (1 << 31)
                    ),
                )
                and all(
                    _integer_expression(
                        _expand(value, outer, lane),
                        lane,
                        int32_names | self.constexpr.keys() | self.integer_parameters,
                        integer_tensors=self.integer_tensors,
                    )
                    for value in (term.left, term.comparators[0])
                )
                and self.divisible(
                    _expand(term.left, {}, lane, ast.Constant(value=0)),
                    width,
                    outer,
                    multiples,
                )
                and self.divisible(term.comparators[0], width, outer, multiples)
            ):
                # Two aligned boundaries make this predicate identical for
                # every lane in the fragment, including signed index wrapping.
                candidates = [_expand(term, {}, lane, ast.Constant(value=0))]
            else:
                # Checking all finite lanes also handles non-monotone masks;
                # endpoints alone would be unsound for predicates with holes.
                candidates = [
                    _expand(term, {}, lane, ast.Constant(value=value))
                    for value in range(width)
                ]
                uniform = False
            for candidate in candidates:
                if set(ReadWrites.from_ast(candidate).reads) & writes or any(
                    isinstance(item, ast.Call)
                    and ast.unparse(item.func) not in _CASTS
                    and not (
                        ast.unparse(item.func) in _COORDINATE_CALLS
                        and not item.args
                        and not item.keywords
                    )
                    and not (
                        ast.unparse(item.func) == _PYTHON_MOD
                        and len(item.args) == 2
                        and not item.keywords
                    )
                    for item in ast.walk(candidate)
                ):
                    raise _Decline
                destination.append(candidate)
        return result, uniform

    def candidate_loop(self, loop: ast.For) -> bool:
        """Check necessary syntax before constructing definition snapshots."""
        return _affine_loop_candidate(loop, self.copied_rows)

    def loop(
        self,
        original: ast.For,
        outer: dict[str, ast.expr],
        multiples: dict[str, int],
        int32_names: frozenset[str],
    ) -> list[ast.stmt] | None:
        if getattr(original, _PLAIN_STAGED, False) and _calls_lane_assembly(original):
            # What the plain staging took is the staging's.  This is the
            # element loop that it keeps for the fragments its guard turns
            # away: one with assembly stays as it is, with or without
            # ``cute_asm_packets``.
            return None
        return self._emit(original, outer, multiples, int32_names, 0)

    @staticmethod
    def _tiers(width: int, memory_width: int) -> list[tuple[int, int]]:
        """``(guard lanes, packet lanes)`` of each store tier of a site:
        first the whole loop (every packet of ``memory_width`` lanes aligned
        to ``width`` lanes, the only tier without the knob), then the packet
        itself where the loop holds several, then halves down to two lanes.
        """
        tiers = [(width, memory_width)]
        if memory_width < width:
            tiers.append((memory_width, memory_width))
        lanes = memory_width // 2
        while lanes >= 2:
            tiers.append((lanes, lanes))
            lanes //= 2
        return tiers

    def _store_tier(
        self,
        tiers: list[tuple[int, int]],
        tier: int,
        pointer: ast.BinOp,
        lane: str,
        writes: set[str],
        outer: dict[str, ast.expr],
        multiples: dict[str, int],
        int32_names: frozenset[str],
    ) -> int:
        """Which of its ``tiers`` a store takes in arm ``tier`` of the chain.

        The stores of a loop step through their chains together, but each
        one only as far as its own alignment asks: a store whose alignment
        an earlier tier proves without a guard keeps that tier's packets
        while another store's guard fails (rows 1024 elements apart beside
        rows 1018 apart), and a store past the end of a shorter chain (a
        32-bit dtype beside a 16-bit one) stays at its narrowest packet.
        """
        last = min(tier, len(tiers) - 1)
        offset = _expand(pointer.right, {}, lane, ast.Constant(value=0))
        for index in range(last):
            lanes = tiers[index][0]
            try:
                guarded = bool(
                    self.pointer_prefix_guards(
                        pointer.left, lanes, lane, writes, outer, int32_names
                    )
                )
            except _Decline:
                continue
            if not guarded and self.divisible(offset, lanes, outer, multiples):
                return index
        return last

    def _emit(
        self,
        original: ast.For,
        outer: dict[str, ast.expr],
        multiples: dict[str, int],
        int32_names: frozenset[str],
        tier: int,
        switches: int = 0,
    ) -> list[ast.stmt] | None:
        """Vectorize ``original`` with its stores at ``tier`` (``_tiers``;
        0 without ``cute_store_packet_tiers``).  The fragment that fails a
        store's alignment guard runs the next tier, the base emitter's (not a
        subclass's broadened traversal), instead of the scalar loop.
        ``switches`` counts the mask bounds this loop is an arm of."""
        # Subclasses can broaden traversal, but this emitter's intrinsic
        # preconditions also apply when called through super().loop().
        if not _affine_loop_candidate(original, self.copied_rows):
            return None
        width = _range_extent(original)
        assert width is not None and isinstance(original.target, ast.Name)
        lane = original.target.id
        tile = self.uneven_tiles.get(lane)
        unmarked = original
        if tile is not None and tile.indices:
            original = _FlatOffsets(tile, self.strides).visit(deep_clone(original))
        # Work on a private clone. A failed proof leaves the original intact.
        loop = ast.parse(ast.unparse(original)).body[0]
        assert isinstance(loop, ast.For)
        copied_row = _walks_copied_row(original, self.copied_rows)
        whole_chunks = (
            _take_whole_chunks(loop, self.whole_chunk_flags) if copied_row else set()
        )
        try:
            sites = self.accesses(loop.body, lane)
            if not sites:
                return None
            tensors = [_single_tensor_iterator_root(site.pointer) for site in sites]
            if not self.device_pointers and any(
                tensor is None or tensor not in self.dtypes for tensor in tensors
            ):
                return None
            snapshots = self.snapshots(loop.body)
            if snapshots is None:
                return None
            # A site's root is the device pointer its pointer offsets, under
            # ``cute_pointer_packets`` (``devices``; keyed by its text, which
            # is no tensor's name), or else the tensor it offsets.  The
            # device pointer is looked for first, by what the pointer's
            # additions start from: a tensor that its address reads is no
            # root of the site.
            roots: list[str] = []
            devices: dict[int, ast.Call] = {}
            for index, (site, tensor) in enumerate(zip(sites, tensors, strict=True)):
                device = (
                    _device_pointer_root(
                        _expand(site.pointer, snapshots[site.statement], lane)
                    )
                    if self.device_pointers
                    else None
                )
                if device is not None:
                    if ast.unparse(device.args[0]) not in _DTYPE_INFO:
                        return None
                    devices[index] = device
                    roots.append(ast.unparse(device))
                elif tensor is None or tensor not in self.dtypes:
                    return None
                else:
                    roots.append(tensor)
            # Every store's tensor must be disjoint from every other access's
            # tensor, except another store into the same tensor whose
            # addresses provably never meet this one's for any pair of lanes
            # (``_disjoint_store_pair``: an interleaved operand written as
            # rows ``2k`` and ``2k + 1`` from two sites), and except a load of
            # the element that its own lane stores afterwards
            # (``_updates_in_place``).  Stores flush after
            # the loop in site order, so two sites that never alias may
            # reorder freely.  A narrower store tier takes the distance as
            # the Int32 offsets see it.
            # A pair with a device pointer has no proof of either kind: the
            # fast arm then checks that the two fragments are apart
            # (``overlaps``), which is what the lane order needs here: a
            # store's fragment that meets no other access's fragment writes
            # no byte another lane of this loop reads or writes.  Two
            # accesses through one device pointer stay scalar.
            overlaps: list[tuple[int, int]] = []
            in_place = False
            for left, site in enumerate(sites):
                if not site.store:
                    continue
                for index, (other, root) in enumerate(zip(sites, roots, strict=True)):
                    if index == left or frozenset((roots[left], root)) in self.disjoint:
                        continue
                    if (
                        other.store
                        and root == roots[left]
                        and self._disjoint_store_pair(
                            site, other, snapshots, outer, lane, width, bool(tier)
                        )
                    ):
                        continue
                    if (
                        self.fixed_bases
                        and root == roots[left]
                        and left not in devices
                        and not other.store
                        and self._updates_in_place(other, site, snapshots, lane)
                    ):
                        in_place = True
                        continue
                    if root == roots[left] or (
                        left not in devices and index not in devices
                    ):
                        return None
                    pair = (min(left, index), max(left, index))
                    if pair not in overlaps:
                        overlaps.append(pair)
            # The variables the loop writes, under every name they have: the
            # update of a carried value reads one name of its rename group
            # and writes another (``total_1 = total + 1``), and a guard term,
            # an offset or an address that reads ``total`` is not one value
            # for the fragment.
            writes = self.aliases(
                {
                    name
                    for statement in loop.body
                    for name in ReadWrites.from_ast(statement).writes
                }
            )

            def constant(name: str) -> ast.expr | None:
                # What the enclosing scope binds ``name`` to, for a divisor
                # (``_nonzero_constant``): nothing the loop writes, and no
                # name of a rename group, whose variable an enclosing loop
                # may bind again under another of its names.
                if name in writes or self.aliases({name}) != {name}:
                    return None
                if name in self.constexpr:
                    return ast.Constant(value=self.constexpr[name])
                return outer.get(name)

            # ``cute_realign_packet_loads`` gives a fragment off the packet
            # boundary the packets' order of accesses (every load of the
            # fragment ahead of its stores) where it ran the element loop,
            # and unswitching evaluates a mask's bound once for the loop.
            # Both are taken only where no other tensor the device function
            # can reach may share storage with a tensor the kernel stores
            # through, this loop's stores among them
            # (``MemoryFacts.proven_apart``; a store through a device
            # pointer names no tensor): a loop without that proof is the
            # one the config generates without the knob.  So is a loop that
            # accesses a tensor the wrapper may have moved since the trace:
            # the packets the knob opens rest on its traced base, strides
            # and extent, where the element loop is right for any.  Nor is a
            # loop that updates a tensor in place (``_updates_in_place``),
            # whose packets are the fragment's own.
            as_traced = self.moved.isdisjoint(roots)
            stores_apart = self.memory.proven_apart(
                None if index in devices else roots[index]
                for index, site in enumerate(sites)
                if site.store
            )
            realign = self.realign_loads and not in_place and as_traced and stores_apart
            # ``cute_merged_flat_packets`` gives the same order to a loop
            # that declined without it and holds loads beside its stores,
            # by the copy that joined coordinates or by a prefix read by
            # the enclosing scope's definitions, so it asks the same proof
            # there.  A loop that only loads has no such order to change,
            # and one that only stores is moved towards the program's:
            # where two of its stores overlap, the packets finish one store
            # of the fragment before the next begins, which the element
            # loop does lane by lane (KNOWN_GAPS.md,
            # cute-lane-loop-runs-accesses-lane-by-lane).  And the knob
            # leaves a loop with a tensor the wrapper may have moved alone,
            # as the realigned loads do: its packets rest on the traced
            # base and strides too.
            # (A loop that updates a tensor in place holds a load beside
            # a store of one tensor, which a proof about the other tensors
            # does not cover: it keeps the packets it has.)
            reorders = in_place or (
                not stores_apart
                and any(site.store for site in sites)
                and not all(site.store for site in sites)
            )
            self._merged_flat_loop = self.merged_flat and as_traced and not reorders
            if id(unmarked) in self.joined and not self._merged_flat_loop:
                # The copy the knob joined holds what the proof divides
                # without it too: where it is refused, the copy of the same
                # loop that only divides is tried in its place, as without
                # the knob.
                divided = self.joined[id(unmarked)]
                if divided is None:
                    return None
                return self._emit(
                    divided, outer, multiples, int32_names, tier, switches
                )
            # So do the narrower tiers of a load under
            # ``cute_store_packet_tiers`` (a fragment that failed a load's
            # guard ran the element loop) and the packets of an extremum's
            # lanes (``accesses``: such a loop declined), neither of them in
            # code that an unversioned AOT bundle may hold, nor in a loop
            # with a tensor the wrapper may have moved, nor in one with a
            # tensor that not every launch has with the layout of the trace
            # (``resized``): both rest on the traced strides, where the loop
            # they replace tested the launched ones or moved single elements.
            # Nor do the loads narrow inside a lane loop whose reductions
            # ``fold_lane_reductions`` folds: a chain of tiers is an ``if``
            # in an ``else``, and that pass reads straight-line lane bodies.
            as_it_was = reorders or not as_traced or not self.resized.isdisjoint(roots)
            load_tiers = (
                self.store_tiers
                and not self.unversioned_aot
                and not as_it_was
                and not self._folded_lane_depth
            )
            # (the loops that the extremum's calls newly admit: a private
            # fragment's and the lanes of an uneven tile took them before)
            extremum_lanes = (
                not self.private_accesses
                and lane not in self.uneven_tiles
                and _holds_extremum(loop.body)
            )
            if as_it_was and extremum_lanes:
                return None
            if realign and switches < _MAX_MASK_SWITCHES:
                unswitched = self._unswitch(
                    original,
                    sites,
                    snapshots,
                    outer,
                    multiples,
                    int32_names,
                    lane,
                    writes,
                    tier,
                    switches,
                )
                if unswitched is not None:
                    return unswitched
            before: list[ast.stmt] = []
            after: list[ast.stmt] = []
            guards: list[ast.expr] = [
                ast.Name(id=flag, ctx=ast.Load()) for flag in sorted(whole_chunks)
            ]
            # The packet bytes of each moved tensor that a copied row accesses.
            launched: dict[str, int] = {}
            protect_addresses = False
            lane_bitwise_mask = False
            alignment_guards: list[ast.expr] = []
            prefix_guards: list[ast.expr] = []
            replacements: dict[int, ast.expr] = {}
            stores: set[int] = set()
            vectors: dict[str, list[str]] = {}
            uniform_masks: list[ast.expr] = []
            inactive_proven = not whole_chunks
            # Whether a store whose alignment this tier checks at run time
            # has a narrower tier to fall back to.
            narrower_tier = False
            # Loads under masks that differ (the parts of a cat, one active
            # per channel): each loads its packet under its own mask when that
            # is one value for the fragment, as no fragment would satisfy all.
            predicate_loads = (
                len(
                    {
                        ast.dump(
                            _expand(site.mask, snapshots[site.statement], lane),
                            include_attributes=False,
                        )
                        for site in sites
                        if not site.store and site.mask is not None
                    }
                )
                > 1
            )
            # The bytes each site accesses in this arm, for the overlap
            # guards: the pointer and the size of each contiguous piece.
            fragments: dict[int, list[tuple[str, int]]] = {}
            # The bytes of a site whose fragment is one packet on its own
            # boundary (``_fragments_coincide_or_apart``).  A realigned load
            # has none: its fragment starts anywhere inside a packet.
            whole: dict[int, int] = {}
            # ``cute_masked_packets``: the condition of each site that has
            # one, what the arm proves only for sites that are on, and the
            # loads whose masked lanes are the zeros of their packet.
            conditions: dict[int, ast.expr] = {}
            conditional_guards: list[tuple[ast.expr, ast.expr]] = []
            # The names this scope proves integers: what a site with a
            # condition evaluates without its mask may convert only those.
            # A fact or a definition from around the loop says nothing of a
            # name the loop writes: only a definition inside it does.  Nor
            # does a definition from around it that reads such a name: it
            # was evaluated with the value the name had then.
            known = (
                int32_names | self.constexpr.keys() | self.integer_parameters
            ) - writes
            # Built for the first site that asks for a condition of its own.
            unwritten: dict[str, ast.expr] | None = None
            zero_selects: dict[int, tuple[ast.expr | None, str]] = {}
            # Each store's flush and each predicated load, finished once the
            # conditions of all stores are known.
            flushes: list[tuple[int, list[ast.stmt]]] = []
            predicated: list[tuple[int, ast.Assign, str]] = []
            # The loads that stay scalar loads in the arm: here those of one
            # address for every lane, and below each that finds no packet beside a
            # store.  The stores are looked at last, when all are known.
            scalar_loads = {
                id(site.call)
                for site in sites
                if not site.store
                and lane
                not in ReadWrites.from_ast(
                    _expand(site.pointer, snapshots[site.statement], lane)
                ).reads
            }
            # Partial load vectorization applies only when requested as a
            # fallback after strict vectorization fails (including the divided
            # copy), and only in pure-load loops (no stores, no device
            # pointers, and no lane-packet store list appends, whose tests and
            # lowering require all operands to pack together).  In a tile that
            # its lanes do not divide it applies beside stores as well: such a
            # tile has no packet store of its own that the loads could stay
            # elements for (``CuteLaneState.uneven_tiles``).  The stores
            # write no element that another lane loads (checked above), so a load
            # may stay in the lanes, ahead of their flush.
            all_or_none = (
                any(other.store for other in sites) and lane not in self.uneven_tiles
            ) or any(
                isinstance(n, ast.Call) and _store_list_append(n)
                for stmt in loop.body
                for n in ast.walk(stmt)
            )
            # Match exact interleaved stride-2 load pairs from the same tensor,
            # base pointer, mask, and cache policy so they share one 2*width
            # packet load and select lanes 2*lane and 2*lane + 1.
            stride2_pairs: dict[int, tuple[ast.BinOp, int]] = {}
            if not devices:
                s2_candidates: dict[
                    tuple[str, str, str, tuple[str, ...], str],
                    dict[int, list[tuple[int, ast.BinOp]]],
                ] = {}
                for pos_i, (site_i, root_i) in enumerate(
                    zip(sites, roots, strict=True)
                ):
                    if (
                        site_i.store
                        or root_i is None
                        or id(site_i.call) in scalar_loads
                    ):
                        continue
                    loc_i = snapshots[site_i.statement]
                    ptr_i = _expand(site_i.pointer, loc_i, lane)
                    if not (
                        isinstance(ptr_i, ast.BinOp)
                        and isinstance(ptr_i.op, ast.Add)
                        and isinstance(ptr_i.left, ast.BinOp)
                        and isinstance(ptr_i.left.op, ast.Add)
                        and lane not in ReadWrites.from_ast(ptr_i.right).reads
                    ):
                        continue
                    phase_i = _lane_scale_value(ptr_i.right, self.strides)
                    if phase_i not in (0, 1):
                        continue
                    form_i = _pointer_integer_affine_form(
                        ptr_i.left.right, lane, self.strides, set(), "pointer"
                    )
                    if form_i is None or form_i[0] != 2:
                        continue
                    mask_dump_i = (
                        ast.dump(
                            _expand(site_i.mask, loc_i, lane),
                            include_attributes=False,
                        )
                        if site_i.mask is not None
                        else ""
                    )
                    inner_masks_dump_i = tuple(
                        ast.dump(
                            _expand(m, loc_i, lane),
                            include_attributes=False,
                        )
                        for m in site_i.inner_masks
                    )
                    pol_key_i = (
                        ast.dump(
                            ast.Tuple(
                                elts=[kw.value for kw in site_i.call.keywords],
                                ctx=ast.Load(),
                            ),
                            include_attributes=False,
                        )
                        if _policy_scalar_load_pointer(site_i.call) is not None
                        else ""
                    )
                    grp_key = (
                        root_i,
                        ast.dump(ptr_i.left, include_attributes=False),
                        mask_dump_i,
                        inner_masks_dump_i,
                        pol_key_i,
                    )
                    s2_candidates.setdefault(grp_key, {}).setdefault(
                        phase_i, []
                    ).append((pos_i, ptr_i.left))
                for phases in s2_candidates.values():
                    if 0 in phases and 1 in phases:
                        for phase_val, entries in phases.items():
                            for pos_i, inner_ptr in entries:
                                stride2_pairs[pos_i] = (inner_ptr, phase_val)
            for position, (site, root) in sorted(
                enumerate(zip(sites, roots, strict=True)),
                key=lambda entry: not all_or_none and entry[1][0].store,
            ):
                assert root is not None
                if id(site.call) in scalar_loads:
                    # One address for every lane (a per-channel parameter
                    # beside an NCHW tile): the scalar load stays where it
                    # is, under its own predicate, and the lanes' copies of
                    # it read one element.  The stores, which move after
                    # the loop, write no tensor it reads (checked above).
                    if devices:
                        # Not in a loop with a device pointer.  The load
                        # that stays is kept apart from the stores by a
                        # proof about the one tensor its pointer names,
                        # which says nothing of an address read on the
                        # device or of what else the pointer reads, and the
                        # fast arm checks the bytes of packets, of which
                        # this load has none.  Such a loop keeps its
                        # element accesses.
                        raise _Decline
                    continue
                can_stay_scalar = (
                    self._allow_partial_loads
                    and not site.store
                    and not devices
                    and not all_or_none
                )
                try:
                    device = devices.get(position)
                    dtype = (
                        self.dtypes[root]
                        if device is None
                        else ast.unparse(device.args[0])
                    )
                    info = _DTYPE_INFO.get(dtype)
                    if info is None:
                        raise _Decline
                    if (
                        device is not None
                        and not site.store
                        and dtype in CUTLASS_UNSIGNED_DTYPE_NAMES
                    ):
                        # The DSL reads through a pointer to an unsigned integer
                        # as the signed integer of its width, and the lanes of a
                        # packet have the element's type: a word with its high
                        # bit set would be one value in a packet and another in
                        # the scalar loop.  The load stays scalar.
                        raise _Decline
                    carrier, itemsize, helper = info
                    s2_info = stride2_pairs.get(position)
                    site_width = 2 * width if s2_info is not None else width
                    memory_width = self.memory_width(site_width, itemsize)
                    if (
                        memory_width * itemsize > 16
                        or site_width % memory_width
                        or device is None
                        # For an unknown placement the copied row's fast
                        # arm checks the launched address and strides below.
                        # Still skip packets known to be misaligned.
                        and not (
                            copied_row and root in self.moved and root in self.unplaced
                        )
                        and self.alignments.get(root, 1) % (memory_width * itemsize)
                    ):
                        raise _Decline
                    local = snapshots[site.statement]
                    pointer = _expand(site.pointer, local, lane)
                    if not isinstance(pointer, ast.BinOp) or not isinstance(
                        pointer.op, ast.Add
                    ):
                        raise _Decline
                    # Both packet predicates and eager Boolean checks can
                    # evaluate their operands on an inactive lane. Preserve
                    # the scalar conditional around a possibly undefined division.
                    if site.mask is not None and (
                        _divides(pointer, constant)
                        or _mask_guards_a_division(
                            _expand(site.mask, local, lane), constant
                        )
                    ):
                        raise _Decline
                    # Preserve the scalar path for lane-varying bitwise masks
                    # in loops that also dereference a device pointer. Tensor-only
                    # loops require a bounded Boolean tree for such a guard.
                    site_lane_bitwise_mask = False
                    if site.mask is not None and _lane_mask_spells_or(
                        _expand(site.mask, local, lane), lane
                    ):
                        if devices:
                            raise _Decline
                        site_lane_bitwise_mask = True
                    # The mask terms that read no lane are the site's own
                    # condition where its packets can carry one
                    # (``_takes_own_condition``): a store's flush goes under it,
                    # a load takes the predicated packet.
                    own: list[ast.expr] | None = None
                    needs_mask = False
                    if site.mask is not None:
                        if unwritten is None:
                            unwritten = dict(outer)
                            _forget_definitions(
                                unwritten, writes, self.definition_reads
                            )
                        for term in _and_terms(_expand(site.mask, local, lane))[1:]:
                            if not self._mask_term_fits(
                                term, {**unwritten, **local}, lane
                            ):
                                # A comparison itself can implicitly convert a
                                # Python operand. Preserve its short circuit.
                                raise _Decline
                        if any(
                            self._address_cast_needs_mask(
                                _expand(term, local, lane),
                                lane,
                                known,
                                unwritten,
                                local,
                            )
                            for term in site.inner_masks
                        ):
                            # The scalar access may use a nested conditional
                            # expression. Its later tests are not unconditional.
                            raise _Decline
                        if not self._pointer_offsets_fit(
                            pointer, {**unwritten, **local}, lane
                        ):
                            raise _Decline
                        needs_mask = self._address_cast_needs_mask(
                            pointer, lane, known, unwritten, local
                        )
                        # A store whose value holds a load that stays scalar
                        # keeps its mask on the fragment: the arm of a store
                        # with its own condition evaluates the value on every
                        # lane, and that load has no packet to take a predicate.
                        if (
                            self.masked_packets
                            and not needs_mask
                            and not (
                                site.store
                                and any(
                                    id(node) in scalar_loads
                                    for node in ast.walk(site.call.args[0])
                                )
                            )
                            and self._takes_own_condition(
                                site,
                                pointer,
                                dtype,
                                memory_width * itemsize,
                                lane,
                                local,
                                unwritten,
                                known,
                            )
                        ):
                            own = []
                    site_guards, uniform = self.guard(
                        site.mask,
                        local,
                        outer,
                        multiples,
                        lane,
                        width,
                        writes,
                        int32_names,
                        own,
                    )
                    condition = _conjunction(own) if own else None
                    # The alignment guards of a site with a condition hold the arm
                    # back only where the site is on.
                    site_alignment: list[ast.expr] = []
                    site_prefix: list[ast.expr] = []
                    site_inactive_proven = True
                    site_narrower_tier = False
                    # Lanes the site's alignment is proven or guarded for, and
                    # lanes per store packet (``_store_tier``).
                    aligned_width = width
                    splittable = False
                    if site.store:
                        tiers = self._tiers(width, memory_width)
                        index = (
                            # No tier proves a device address: every arm guards it.
                            min(tier, len(tiers) - 1)
                            if device is not None
                            else self._store_tier(
                                tiers,
                                tier,
                                pointer,
                                lane,
                                writes,
                                outer,
                                multiples,
                                int32_names,
                            )
                        )
                        aligned_width, memory_width = tiers[index]
                        splittable = index + 1 < len(tiers)
                    if device is not None:
                        # The address is a value of the enclosing scope: one for
                        # all lanes, and what the scalar loop dereferences.  The
                        # guard and the fast arm each evaluate it, so it is
                        # arithmetic on such values, with no call but a cast and
                        # no memory read (``_pure_address``).
                        address = device.args[1]
                        reads = set(ReadWrites.from_ast(address).reads)
                        # (``writes`` holds the rename groups of what the loop
                        # writes: the element loop would move an address of
                        # such a group between its lanes.)
                        if reads & (writes | {lane}) or not _pure_address(address):
                            raise _Decline
                        site_inactive_proven = False
                        site_narrower_tier |= splittable
                        site_alignment.append(
                            ast.Compare(
                                left=ast.BinOp(
                                    left=_clone_expr(address),
                                    op=ast.Mod(),
                                    right=ast.Constant(value=memory_width * itemsize),
                                ),
                                ops=[ast.Eq()],
                                comparators=[ast.Constant(value=0)],
                            )
                        )
                    eff_pointer = s2_info[0] if s2_info is not None else pointer
                    expected_stride = 2 if s2_info is not None else 1
                    form = _pointer_integer_affine_form(
                        eff_pointer.right, lane, self.strides, set(), "pointer"
                    )
                    # A final integer conversion does not make floating lane
                    # arithmetic affine: truncation or rounding can merge lanes.
                    # Require the arithmetic before each varying cast to be integral.
                    if (
                        form is None
                        or form[0] != expected_stride
                        or not _i32_offset(eff_pointer.right)
                        or not _integer_expression(
                            _expand(eff_pointer.right, outer, lane),
                            lane,
                            int32_names
                            | self.constexpr.keys()
                            | self.integer_parameters,
                            integer_tensors=self.integer_tensors,
                        )
                    ):
                        raise _Decline
                    offset = _expand(eff_pointer.right, {}, lane, ast.Constant(value=0))
                    if set(ReadWrites.from_ast(offset).reads) & writes:
                        raise _Decline
                    # The elements from the tensor's first to the fragment's, as
                    # source, where the load takes realigned packets
                    # (``cute_realign_packet_loads``): a load of a tensor's
                    # consecutive elements with no condition and no policy
                    # keywords of its own (a device pointer, a stride of two,
                    # a mask of ``cute_masked_packets`` and a load that spells
                    # its policy keep the guarded form).  Its two packets are
                    # plain loads: the hint a 2-byte tensor's packets take
                    # from its element loads (``element_packet_policy``) is
                    # not carried by a realigned one.
                    realigned = None
                    if (
                        realign
                        and not site.store
                        and root in self.extents
                        and device is None
                        and s2_info is None
                        and condition is None
                        and _policy_scalar_load_pointer(site.call) is None
                    ):
                        realigned = self._realigned_offset(
                            pointer,
                            offset,
                            memory_width * itemsize,
                            width,
                            lane,
                            writes,
                            outer,
                            multiples,
                            int32_names,
                        )
                    # A load steps through the tiers as a store does
                    # (``_store_tier``), so a row that fails its guard loads
                    # narrower packets instead of elements.  Not a realigned
                    # load, which needs no guard, a stride-2 pair or a load
                    # through a device pointer, and not a load that takes a
                    # predicated packet (its own condition, or the one
                    # predicate of loads whose masks differ): those have no
                    # form at every packet size.
                    tiered_load = (
                        load_tiers
                        and not site.store
                        and realigned is None
                        and device is None
                        and s2_info is None
                        and condition is None
                        and not predicate_loads
                    )
                    if tiered_load:
                        tiers = self._tiers(width, memory_width)
                        index = self._store_tier(
                            tiers,
                            tier,
                            pointer,
                            lane,
                            writes,
                            outer,
                            multiples,
                            int32_names,
                        )
                        aligned_width, memory_width = tiers[index]
                        splittable = index + 1 < len(tiers)
                    # The lanes the site's packets are aligned to.
                    guard_width = (
                        aligned_width if site.store or tiered_load else site_width
                    )
                    site_prefix_guards: list[ast.expr] = []
                    # (not proven: a realigned load takes no predicate below)
                    aligned = False
                    if realigned is not None:
                        reach = width + memory_width
                        if self.extents[root] % memory_width:
                            site_inactive_proven = False
                            # (the bound is folded here: an Int32 sum of the
                            # offset and the reach could wrap at an extent
                            # near 2**31)
                            site_alignment.append(
                                ast.parse(
                                    f"{realigned} <= {self.extents[root] - reach}",
                                    mode="eval",
                                ).body
                            )
                    else:
                        site_prefix_guards = self.pointer_prefix_guards(
                            eff_pointer.left,
                            guard_width,
                            lane,
                            writes,
                            outer,
                            int32_names,
                        )
                        site_narrower_tier |= splittable and bool(site_prefix_guards)
                        site_prefix.extend(site_prefix_guards)
                        aligned = self.divisible(offset, guard_width, outer, multiples)
                        if not aligned:
                            site_inactive_proven = False
                            site_narrower_tier |= splittable
                            site_alignment.append(
                                ast.Compare(
                                    left=ast.BinOp(
                                        left=_clone_expr(offset),
                                        op=ast.Mod(),
                                        right=ast.Constant(value=guard_width),
                                    ),
                                    ops=[ast.Eq()],
                                    comparators=[ast.Constant(value=0)],
                                )
                            )
                except _Decline:
                    if can_stay_scalar:
                        # The loop has no effectful calls, and of a tensor that
                        # it stores into it loads no element that another lane
                        # writes (checked above), so a load that cannot vectorize
                        # stays safely in place as a scalar load inside the
                        # loop while contiguous loads still hoist into packets
                        # before the loop.
                        inactive_proven = False
                        scalar_loads.add(id(site.call))
                        continue
                    raise
                if copied_row and root in self.moved:
                    inactive_proven = False
                    size = memory_width * itemsize
                    launched[root] = max(launched.get(root, size), size)
                inactive_proven &= site_inactive_proven
                narrower_tier |= site_narrower_tier
                protect_addresses |= needs_mask
                lane_bitwise_mask |= site_lane_bitwise_mask
                if condition is None:
                    alignment_guards.extend(site_alignment)
                    prefix_guards.extend(site_prefix)
                predicate: ast.expr | None = None
                if (
                    # A site with a condition of its own loads under that
                    # (``cute_masked_packets``): the one predicate of loads
                    # whose masks differ is for the sites that have none.
                    condition is None
                    and predicate_loads
                    and not needs_mask
                    and not site.store
                    # In a loop with a device pointer every mask stays
                    # among the guards: the arm reads through no pointer
                    # of such a loop where its mask is false.
                    and not devices
                    and uniform
                    and site_guards
                    and aligned
                    and not site_prefix_guards
                    and memory_width * itemsize in MASKED_PACKET_LOAD_HELPERS
                ):
                    # One value for the whole fragment (the channel range of
                    # one part of a cat, an aligned bound): the packet loads
                    # under it, zeros where it is false, and the site's select
                    # keeps choosing.
                    predicate = _conjunction(site_guards)
                    inactive_proven = False
                else:
                    guards.extend(site_guards)
                    if condition is None:
                        inactive_proven &= uniform and site.mask is not None
                        if site.mask is not None:
                            uniform_masks.append(_expand(site.mask, local, lane))
                    else:
                        # The arm does not prove this mask: a fragment it
                        # turns off takes the arm too, and does nothing at
                        # this site.
                        inactive_proven = False
                        conditions[position] = condition
                        conditional_guards.extend(
                            (condition, requirement)
                            for requirement in (*site_alignment, *site_prefix)
                        )
                base = ast.BinOp(
                    left=_clone_expr(eff_pointer.left), op=ast.Add(), right=offset
                )
                fragments[position] = [(ast.unparse(base), site_width * itemsize)]
                if memory_width == site_width and realigned is None:
                    whole[position] = site_width * itemsize
                if site.store:
                    values = self.fresh(_AFFINE_STORE_NAME)
                    # Parsed, so that it has a location: ``ast.unparse`` reads
                    # an assignment's (for a type comment), and the affine
                    # vectorizer clones the packet vectorizer's result
                    # through it when it takes an enclosing loop.
                    before.extend(ast.parse(f"{values} = []").body)
                    replacements[id(site.call)] = ast.Call(
                        func=ast.Attribute(
                            value=ast.Name(id=values, ctx=ast.Load()),
                            attr="append",
                            ctx=ast.Load(),
                        ),
                        args=[
                            ast.Call(
                                func=ast.Attribute(
                                    value=site.call.args[0],
                                    attr="bitcast",
                                    ctx=ast.Load(),
                                ),
                                args=[ast.parse(carrier, mode="eval").body],
                                keywords=[],
                            )
                        ],
                        keywords=[],
                    )
                    stores.add(id(site.call))
                    # A fragment whose first lane's offset is a multiple of
                    # all its lanes cannot cross the Int32 wrap of that
                    # offset, so its later packets are pointer steps from
                    # the first.  A narrower tier aligns the first lane to
                    # its own packet only: each packet then takes the offset
                    # the scalar code computes for its first lane, which
                    # wraps where the scalar code's does.
                    stepped = aligned_width == width or self.divisible(
                        offset, width, outer, multiples
                    )
                    if not stepped:
                        # Packets that are not pointer steps apart are
                        # separate pieces of memory.
                        fragments[position] = []
                    flush: list[ast.stmt] = []
                    for start in range(0, width, memory_width):
                        selected = values
                        if memory_width != width:
                            selected = f"{values}[{start}:{start + memory_width}]"
                        if stepped or not start:
                            address = ast.unparse(base)
                            if memory_width != width:
                                address = f"({address}) + {start}"
                        else:
                            address = ast.unparse(
                                ast.BinOp(
                                    left=_clone_expr(pointer.left),
                                    op=ast.Add(),
                                    right=_expand(
                                        pointer.right,
                                        {},
                                        lane,
                                        ast.Constant(value=start),
                                    ),
                                )
                            )
                        if not stepped:
                            fragments[position].append(
                                (address, memory_width * itemsize)
                            )
                        flush.extend(ast.parse(f"{helper}({address}, {selected})").body)
                    flushes.append((position, flush))
                else:
                    # The packet takes the hint of the loads it replaces: a
                    # 4- or 8-byte placeholder's keywords (no predicated
                    # form), or the one every load of a 2-byte tensor names,
                    # which its element loads cannot carry.
                    if _policy_scalar_load_pointer(site.call) is not None:
                        policy = CachePolicy.from_load_keywords(site.call.keywords)
                        if policy is None or predicate is not None:
                            raise _Decline
                    else:
                        policy = element_packet_policy(self.packet_policies, root)
                    key = ast.dump(base, include_attributes=False) + dtype
                    if s2_info is not None:
                        key += f":s2:{site_width}"
                    if tiered_load:
                        key += f":tier:{memory_width}"
                    key += policy.suffix
                    # What the packet loads under, zeros where it is false: the
                    # site's own condition, or the one predicate of loads whose
                    # masks differ.  Two loads of one address under different
                    # ones are two packets.
                    under = condition if condition is not None else predicate
                    if under is not None:
                        key += ast.dump(under, include_attributes=False)
                    if condition is not None:
                        zero_selects[id(site.call)] = (site.mask, dtype)
                    # The packets of a narrower tier are pointer steps from
                    # the first only where the whole loop's alignment is
                    # proven, as a store's are (above): elsewhere each takes
                    # the offset the scalar code computes for its first lane.
                    stepped = (
                        not tiered_load
                        or aligned_width == width
                        or self.divisible(offset, width, outer, multiples)
                    )
                    if not stepped:
                        fragments[position] = [
                            (
                                ast.unparse(
                                    ast.BinOp(
                                        left=_clone_expr(eff_pointer.left),
                                        op=ast.Add(),
                                        right=_expand(
                                            eff_pointer.right,
                                            {},
                                            lane,
                                            ast.Constant(value=start),
                                        ),
                                    )
                                ),
                                memory_width * itemsize,
                            )
                            for start in range(0, site_width, memory_width)
                        ]
                    loaded = vectors.get(key)
                    if loaded is None:
                        loaded = []
                        vectors[key] = loaded
                        for piece, start in enumerate(
                            range(0, site_width, memory_width)
                        ):
                            vector = self.fresh(AFFINE_PACKET_NAME)
                            loaded.append(vector)
                            if not stepped:
                                pointer = fragments[position][piece][0]
                            else:
                                pointer = ast.unparse(base)
                                if start:
                                    pointer = f"({pointer}) + {start}"
                            plain = (
                                render_packet_load(
                                    pointer,
                                    memory_width,
                                    carrier,
                                    helper=policy.vector_helper(
                                        memory_width * itemsize
                                    ),
                                    kwargs=policy.load_kwargs,
                                )
                                if realigned is None
                                else f"{REALIGNED_PACKET_LOAD}({pointer}, ({realigned}) & {memory_width - 1}, {memory_width}, {carrier})"
                            )
                            load = (
                                plain
                                if under is None
                                # Zeros where it fails
                                # (``masked_packet_load``).
                                else render_masked_packet_load(
                                    MASKED_PACKET_LOAD_HELPERS[memory_width * itemsize],
                                    pointer,
                                    ast.unparse(under),
                                    memory_width,
                                    carrier,
                                    policy.masked_priority,
                                )
                            )
                            packet = ast.parse(f"{vector} = {load}").body
                            before.extend(packet)
                            if condition is not None:
                                assign = packet[0]
                                assert isinstance(assign, ast.Assign)
                                predicated.append((position, assign, plain))
                    if s2_info is not None:
                        lane_index = (
                            f"2 * {lane} + {s2_info[1]}"
                            if s2_info[1]
                            else f"2 * {lane}"
                        )
                    else:
                        lane_index = lane
                    selected = (
                        f"{loaded[0]}[{lane_index}]"
                        if len(loaded) == 1
                        else f"({', '.join(loaded)})[({lane_index}) // {memory_width}][({lane_index}) % {memory_width}]"
                    )
                    replacements[id(site.call)] = ast.parse(
                        f"{carrier}({selected}).bitcast({dtype})", mode="eval"
                    ).body

            if not replacements:
                raise _Decline
            alignment_guards.extend(
                ast.parse(f"{root}.iterator.toint() % {size} == 0", mode="eval").body
                for root, size in launched.items()
            )
            if launched and self.unplaced:
                # The lane step, row alignment and disjointness proofs
                # all used these strides. A wrapper can change any of
                # them while leaving the base pointer aligned.
                alignment_guards.extend(
                    ast.parse(
                        f"{root}.layout.stride[{dim}] == {stride}", mode="eval"
                    ).body
                    for (root, dim), stride in self.strides.items()
                    if root in launched and root in self.unplaced
                )

            class Replace(ast.NodeTransformer):
                def visit_Call(self, node: ast.Call) -> ast.AST:
                    replacement = replacements.get(id(node))
                    if replacement is None:
                        return self.generic_visit(node)
                    if id(node) in stores:
                        # The value a store appends is the body's own
                        # expression.  A load written inside it is a site
                        # like any other and takes its packet's element:
                        # left a scalar load, it would read on every lane
                        # of the arm, where its store's condition may be
                        # false and the body read nothing.
                        assert isinstance(replacement, ast.Call)
                        replacement.args[0] = self.visit(replacement.args[0])
                    return replacement

                def visit_If(self, node: ast.If) -> ast.AST | list[ast.stmt]:
                    if (
                        len(node.body) == 1
                        and isinstance(node.body[0], ast.Expr)
                        and id(node.body[0].value) in stores
                    ):
                        return [self.visit(node.body[0])]
                    return self.generic_visit(node)

                def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
                    # A load with a condition of its own: the arm proves the
                    # lanes' terms of its mask, and where the condition is
                    # false its packet holds zeros, the value the select
                    # would choose.
                    fold = zero_selects.get(id(node.body))
                    if (
                        fold is not None
                        and node.test is fold[0]
                        and _zero_constant(node.orelse, fold[1])
                    ):
                        return self.visit(node.body)
                    return self.generic_visit(node)

            # The folds below put Python constants where the masks stand.
            # Assembly asks each operand for its IR value, which a constant
            # does not have, and the kernel's arithmetic can make one of a
            # folded mask in ways this pass does not model (``not`` of a
            # constant Boolean is a Python ``bool``).  A loop with assembly
            # keeps every mask as the run-time value it is: no fold, in the
            # arm or in the inactive path.
            fold_masks = not _calls_lane_assembly(loop)
            # When every access has the same lane-uniform predicate, a false
            # guard means all lanes are inactive, not a partially active tail.
            # Fold that predicate in the inactive path, retaining every scalar
            # live-out and the original zero arithmetic.
            fallback = original
            if (
                fold_masks
                and inactive_proven
                and not prefix_guards
                and len(
                    {ast.dump(mask, include_attributes=False) for mask in uniform_masks}
                )
                == 1
            ):
                specialized = self.specialize_mask(
                    original, uniform_masks[0], lane, False
                )
                if not self.accesses(specialized.body, lane):
                    fallback = specialized
            rewritten = Replace().visit(loop)
            assert isinstance(rewritten, ast.For)
            # The vector guard has checked every memory predicate for every
            # finite lane, even when the predicate is not lane-uniform. Inside
            # this branch each is true, so remove redundant scalar selects.
            if fold_masks:
                for mask in uniform_masks:
                    rewritten = self.specialize_mask(rewritten, mask, lane, True)
            # Where every store has a condition and the loop leaves no value
            # behind, a fragment that stores nothing runs nothing: the loop,
            # its packets and its element arm alike, sits under the stores'
            # conditions (the outermost tier wraps the narrower ones).
            store_sites = [index for index, site in enumerate(sites) if site.store]
            # (the values a lane-packet store appends for its flush after the
            # loop are left behind too, in a list no binding names)
            skippable = (
                bool(store_sites)
                and all(index in conditions for index in store_sites)
                and self._lane_values_stay_inside(original)
                and not any(_store_list_append(node) for node in ast.walk(original))
            )
            active = (
                _disjunction([conditions[index] for index in store_sites])
                if skippable
                else None
            )
            # The one condition all stores share holds wherever the loop
            # runs: an access under it needs no test of its own.
            shared = (
                {
                    ast.dump(conditions[index], include_attributes=False)
                    for index in store_sites
                }
                if skippable
                else set()
            )
            implied = next(iter(shared)) if len(shared) == 1 else None

            def holds(condition: ast.expr) -> bool:
                return ast.dump(condition, include_attributes=False) == implied

            for position, flush in flushes:
                condition = conditions.get(position)
                if condition is None or implied is not None:
                    after.extend(flush)
                else:
                    after.append(
                        ast.If(test=_clone_expr(condition), body=flush, orelse=[])
                    )
            for position, assign, plain in predicated:
                if holds(conditions[position]):
                    # The packet without a predicate, with its hint in that
                    # form (a keyword of ``cute.arch.load`` or an L2 helper;
                    # the predicated helper takes it as an argument).
                    assign.value = ast.parse(plain, mode="eval").body
            fast: list[ast.stmt] = [*before, rewritten, *after]
            # Two pieces of memory are apart when the first one starts at or
            # past the end of the second or ends at or before its start; the
            # accesses of a pair without a disjointness proof are apart when
            # all their pieces are.
            overlap_guards: list[ast.expr] = []
            for first, second in overlaps:
                if self._fragments_coincide_or_apart(
                    sites[first], sites[second], whole.get(first), whole.get(second)
                ):
                    continue
                for first_base, first_bytes in fragments[first]:
                    for second_base, second_bytes in fragments[second]:
                        distance = f"(({first_base}).toint() - ({second_base}).toint())"
                        apart = ast.parse(
                            f"{distance} >= {second_bytes}"
                            f" or {distance} <= {-first_bytes}",
                            mode="eval",
                        ).body
                        # Two fragments meet only where both sites are on.
                        for index in (second, first):
                            if index in conditions and not holds(conditions[index]):
                                apart = _unless_inactive(conditions[index], apart)
                        overlap_guards.append(apart)
            checks = [
                *alignment_guards,
                *prefix_guards,
                *(
                    requirement
                    if holds(condition)
                    else _unless_inactive(condition, requirement)
                    for condition, requirement in conditional_guards
                ),
                *overlap_guards,
            ]
            terms = {
                ast.dump(term, include_attributes=False) for term in guards + checks
            }
            if tile is not None and len(terms) > _UNEVEN_GUARD_TERMS:
                # ``_conjunction`` nests one level a term, and the printer runs out of
                # stack at 163, or at 113 if it is called 300 frames deeper.  The sine
                # of a sum of nine loads at offsets of their own has 160 lane bounds and
                # nine tests of an alignment on 16 lanes.  Lowered again without the
                # mark, it keeps its single elements.  The sum without the sine has
                # packets then, for up to eight loads.
                del self.uneven_tiles[lane]
                return self._emit(
                    unmarked, outer, multiples, int32_names, tier, switches
                )
            if extremum_lanes and len(terms) > _UNEVEN_GUARD_TERMS:
                # A loop that the extremum's calls admit declined before, and
                # does where its guard is that long (KNOWN_GAPS.md,
                # cute-guard-of-many-boolean-terms-nests-too-deep).
                return None
            guard_setup: list[ast.stmt] = []

            def in_parts(whole_guard: ast.expr) -> tuple[list[ast.stmt], ast.expr]:
                # The guard of a tile's packets keeps its form: later passes
                # find it by that.
                return self.in_parts(whole_guard) if copied_row else ([], whole_guard)

            if protect_addresses and checks and guards:
                # A dynamic ``and`` evaluates every operand. Only evaluate
                # the checks after each masked address can be formed.
                name = self.fresh("_helion_packet_checks")
                mask = _conjunction(guards, require_nested=lane_bitwise_mask)
                check = _conjunction(checks, require_nested=lane_bitwise_mask)
                assert mask is not None and check is not None
                mask_setup, mask = in_parts(mask)
                check_setup, check = in_parts(check)
                guard_setup = [
                    *mask_setup,
                    ast.parse(f"{name} = cutlass.Boolean(False)").body[0],
                    ast.If(
                        test=mask,
                        body=[
                            *check_setup,
                            # Located, as the store buffer's assignment is:
                            # the affine vectorizer clones an enclosing loop
                            # through ``ast.unparse``, which reads it.
                            ast.fix_missing_locations(
                                ast.Assign(
                                    targets=[ast.Name(name, ast.Store())],
                                    value=check,
                                )
                            ),
                        ],
                        orelse=[],
                    ),
                ]
                guard = ast.Name(name, ast.Load())
            else:
                guard = _conjunction(
                    [*guards, *checks], require_nested=lane_bitwise_mask
                )
                if guard is not None:
                    guard_setup, guard = in_parts(guard)
            if guard is not None and any(
                _store_list_append(node) for node in ast.walk(original)
            ):
                # Both sides of a run-time guard are traced: each would append
                # the fragment's values to the same compile-time list.
                return None
            if not tier:
                self.changed += 1
            if guard is not None:
                orelse: list[ast.stmt] = [fallback]
                if self.store_tiers and narrower_tier:
                    narrower = self._emit(
                        original, outer, multiples, int32_names, tier + 1, switches
                    )
                    if narrower is not None:
                        orelse = narrower
                fast = [*guard_setup, ast.If(test=guard, body=fast, orelse=orelse)]
            if active is not None and not tier:
                fast = [ast.If(test=active, body=fast, orelse=[])]
            return fast
        except _Decline:
            return None

    def _trace_operands_fit(
        self,
        expr: ast.expr,
        definitions: dict[str, ast.expr],
        lane: str,
        *,
        integral: bool = False,
    ) -> bool:
        # An existing register can be safe even when replaying its definition
        # would speculate the load or predicate that produced it.
        def fits(value: ast.expr) -> bool:
            if self.proof_renames:
                value = ast_rename(_clone_expr(value), self.proof_renames)
            return (
                not integral or self.address_facts.integer_result(value)
            ) and self.address_facts.python_operands_fit(value)

        return fits(expr) or fits(_expand(expr, definitions, lane))

    def _mask_term_fits(
        self, term: ast.expr, definitions: dict[str, ast.expr], lane: str
    ) -> bool:
        """Can a later mask term be evaluated without its original short circuit?"""

        def floating(value: ast.expr) -> bool:
            if isinstance(value, ast.Constant):
                return type(value.value) is float
            if isinstance(value, ast.Name):
                return value.id in self.float_names
            if isinstance(value, ast.Call):
                return ast.unparse(value.func) in _FLOAT_CASTS
            if isinstance(value, ast.UnaryOp) and isinstance(
                value.op, (ast.UAdd, ast.USub)
            ):
                return floating(value.operand)
            return (
                isinstance(value, ast.BinOp)
                and isinstance(
                    value.op,
                    (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod),
                )
                and (floating(value.left) or floating(value.right))
            )

        def safe(value: ast.expr) -> bool:
            if isinstance(value, ast.BinOp) and floating(value):
                # The scalar mask's totality check already rejects an
                # unproved divisor. A floating operand promotes its own
                # arithmetic. Check each integer subtree at the point it
                # would convert to a device value.
                return safe(value.left) and safe(value.right)
            if isinstance(value, ast.UnaryOp):
                if isinstance(value.op, ast.USub) and floating(value):
                    return safe(value.operand)
                if isinstance(value.op, ast.UAdd):
                    if isinstance(value.operand, ast.Constant) and type(
                        value.operand.value
                    ) in (bool, float):
                        return True
                    # The DSL has no unary plus. The shared proof still
                    # accepts it on a bounded plain Python integer.
                    return self.address_facts.python_operands_fit(value)
            if isinstance(value, ast.BoolOp):
                return all(safe(item) for item in value.values)
            if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.Not):
                return safe(value.operand)
            if isinstance(value, ast.Compare):
                return all(safe(item) for item in (value.left, *value.comparators))
            if (
                isinstance(value, ast.Call)
                and ast.unparse(value.func) in _COMPARISON_CALLS
            ):
                return all(safe(item) for item in value.args)
            # CuTe comparisons promote Python floats as floats, including
            # infinities and NaNs. The pointer proof still checks every
            # conversion of such a value to an integer.
            if (
                isinstance(value, ast.Call)
                and ast.unparse(value.func) in _FLOAT_CASTS | {"cutlass.Boolean"}
                and len(value.args) == 1
                and not value.keywords
            ):
                # Follow the exact operand of the cast, including its
                # sign. A float constructor cannot make +device_x valid.
                return safe(value.args[0])
            if isinstance(value, ast.Constant) and type(value.value) in (float, bool):
                return True
            if isinstance(value, ast.Name) and value.id in self.comparison_literals:
                return True
            return self.address_facts.python_operands_fit(value)

        # The original guard reads its local values. Only consult their
        # definitions when those held operands alone do not establish safety.
        raw = (
            ast_rename(_clone_expr(term), self.proof_renames)
            if self.proof_renames
            else term
        )
        if safe(raw):
            return True
        expanded = _expand(term, definitions, lane)
        if self.proof_renames:
            expanded = ast_rename(expanded, self.proof_renames)
        return safe(expanded)

    def _pointer_offsets_fit(
        self, pointer: ast.expr, definitions: dict[str, ast.expr], lane: str
    ) -> bool:
        """The pointer addition implicitly converts its Python numeric offsets."""
        while isinstance(pointer, ast.BinOp) and isinstance(
            pointer.op, (ast.Add, ast.Sub)
        ):
            offset = pointer.right
            if isinstance(pointer.op, ast.Sub):
                offset = ast.UnaryOp(op=ast.USub(), operand=offset)
            if not self._trace_operands_fit(offset, definitions, lane, integral=True):
                return False
            pointer = pointer.left
        return not (
            isinstance(pointer, ast.Call)
            and ast.unparse(pointer.func) == "cute.make_ptr"
            and len(pointer.args) > 1
        ) or self._trace_operands_fit(pointer.args[1], definitions, lane, integral=True)

    def _address_cast_needs_mask(
        self,
        pointer: ast.expr,
        lane: str,
        known: AbstractSet[str],
        outer: dict[str, ast.expr],
        local: dict[str, ast.expr],
    ) -> bool:
        """Whether forming the pointer can convert a nonfinite float to an integer."""
        definitions = {**outer, **local}
        proven: dict[str, bool] = {}
        needs_mask = False
        for part in ast.walk(pointer):
            if not (
                isinstance(part, ast.Call)
                and len(part.args) == 1
                and ast.unparse(part.func) in _INTEGER_ELEMENTS
            ):
                continue
            argument = part.args[0]
            if not self._trace_operands_fit(argument, definitions, lane):
                # The DSL traces each region of an scf.if. Keep a Python
                # conversion under its original lazy conditional.
                raise _Decline
            if _integer_expression(
                argument, lane, known, integer_tensors=self.integer_tensors
            ):
                continue
            integers = {
                name
                for name in ReadWrites.from_ast(argument).reads
                if self.integer_valued(
                    name, lane, definitions, known, proven=proven, loaded=True
                )
            }
            if not _integer_expression(
                argument, lane, integers, integer_tensors=self.integer_tensors
            ):
                needs_mask = True
        return needs_mask

    def _takes_own_condition(
        self,
        site: _Access,
        pointer: ast.expr,
        dtype: str,
        packet_bytes: int,
        lane: str,
        local: dict[str, ast.expr],
        outer: dict[str, ast.expr],
        known: AbstractSet[str],
    ) -> bool:
        """Whether the terms of ``site``'s mask that read no lane may leave
        the arm's guard and condition the site's packets by themselves
        (``cute_masked_packets``).

        The arm then runs where that condition is false too, so everything
        it evaluates for the site ahead of the condition has to be defined
        without it:

        * a load's address, which its predicated packet computes whatever
          the predicate (``_plain_address``); and the load needs a
          predicated packet at all: there is none for fp16, whose lanes the
          assembler misreads without a select, or narrower than four bytes;
        * the value a store appends for its flush
          (``_stored_value_defined``), and the store's address
          (``_plain_address``), which the arm's alignment and overlap
          checks compute whatever the condition (``_unless_inactive``);
        * every term of the mask (``_defined_for_any_values``): the terms
          that read the lane stay in the arm's guard, where the others are
          no longer in front of them, and the others condition the site's
          packets and the test around the fragment, where the lane's terms
          are no longer in front of them.

        A site that fails one keeps its whole mask in the guard, as without
        the knob.  ``local`` and ``outer`` are the definitions in reach of
        the site, inside the lane loop and around it (``outer`` without the
        definitions the loop's writes invalidate: of a name it writes, or
        reading one); ``known`` the names the scope proves integers
        (``integer_valued``)."""
        assert site.mask is not None
        definitions = {**outer, **local}
        proven: dict[str, bool] = {}

        def integer(name: str) -> bool:
            return self.integer_valued(name, lane, definitions, known, proven=proven)

        # A store's address also counts what the kernel loaded as an
        # integer element (``integer_element_load_names``): an arena's
        # offsets.  Only there: a load's address and the mask's terms are
        # judged as before.
        loaded: dict[str, bool] = {}

        def address_integer(name: str) -> bool:
            return self.integer_valued(
                name, lane, definitions, known, proven=loaded, loaded=True
            )

        if site.store:
            if not (
                _stored_value_defined(site.call.args[0], integer)
                and _plain_address(pointer, address_integer)
            ):
                return False
        elif not (
            dtype != "cutlass.Float16"
            and packet_bytes in MASKED_PACKET_LOAD_HELPERS
            # (a load that carries a hint of its own has no predicated
            # packet)
            and _policy_scalar_load_pointer(site.call) is None
            and _plain_address(pointer, integer)
        ):
            return False
        return all(
            _defined_for_any_values(term, integer)
            for term in _and_terms(_expand(site.mask, local, lane))
        )

    def integer_valued(
        self,
        name: str,
        lane: str,
        definitions: dict[str, ast.expr],
        known: AbstractSet[str],
        active: frozenset[str] = frozenset(),
        proven: dict[str, bool] | None = None,
        loaded: bool = False,
    ) -> bool:
        """Whether ``name`` holds an integer on evidence: it is the lane, a
        fact of the scope (``known``: its Int32 names, constant expressions
        and integer parameters), or its definition makes an integer
        (``_integer_expression``, the names of the definition judged the
        same way); with ``loaded`` also a variable that only ever holds a
        loaded integer element (``integer_element_load_names``), and such a
        load in a definition.  Only the kind of the value is asked: the definition is
        evaluated where the kernel evaluates it.  ``proven`` keeps the
        answers of one set of definitions, so a name many definitions read
        is judged once."""
        if name == lane or name in known:
            return True
        if loaded and self.canonical(name) in self.integer_loads:
            return True
        if proven is None:
            proven = {}
        if name in proven:
            return proven[name]
        definition = definitions.get(name)
        if definition is None or name in active:
            return False
        integers = {
            node.id
            for node in ast.walk(definition)
            if isinstance(node, ast.Name)
            and self.integer_valued(
                node.id, lane, definitions, known, active | {name}, proven, loaded
            )
        }
        if loaded:
            # (the snapshots substitute a definition's names, so a loaded
            # integer element may stand in the expression itself: for the
            # kind of the value it is any integer)
            definition = _IntegerLoadsAsConstants().visit(copy.deepcopy(definition))
        proven[name] = _integer_expression(
            definition,
            lane,
            known | integers,
            integer_tensors=self.integer_tensors,
        )
        return proven[name]

    def _lane_values_stay_inside(self, loop: ast.For) -> bool:
        """Whether the variables ``loop`` binds are temporaries of one pass
        over its body: no pass reads what an earlier one wrote
        (``_carries_a_value``) and the kernel reads none of them anywhere
        else.  Skipping such a loop, its stores aside, changes nothing.

        Variables, not names: the two are compared through the kernel's
        rename groups.  The update of a carried value reads one name of its
        group and writes another (``v_3 = acc + x``), and by its raw names it
        would pass for a temporary whose loop may be skipped."""
        written = {self.canonical(name) for name in _binding_write_roots(loop)}
        inside = Counter(
            self.canonical(node.id)
            for node in ast.walk(loop)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        )
        if any(self.loads[name] != inside[name] for name in written):
            return False
        return not _carries_a_value(loop.body, self.renames)

    @staticmethod
    def _fragments_coincide_or_apart(
        first: _Access,
        second: _Access,
        first_bytes: int | None,
        second_bytes: int | None,
    ) -> bool:
        """Whether two accesses of the fast arm need no overlap guard: each
        moves its whole fragment as one packet on that packet's boundary
        (``first_bytes``, ``second_bytes``; None for several packets or a
        narrower tier) and the packets are the same size, so the two
        fragments are the same bytes or apart, and where they are the same
        the packets leave what the lanes leave.  Lane ``l`` of both accesses
        is then one element, which no other lane of the two touches: two
        stores flush in site order, the order each lane stores in, and a
        load reads what the lanes read when no store of the pair precedes it
        in the body (the packet is loaded before any store of the arm).  A
        store before the load of the same bytes is what the lanes read back
        and the packet does not, so that pair keeps its guard."""
        if first_bytes is None or first_bytes != second_bytes:
            return False
        if first.store and second.store:
            return True
        store, load = (first, second) if first.store else (second, first)
        return load.statement <= store.statement

    @staticmethod
    def _updates_in_place(
        load: _Access,
        store: _Access,
        snapshots: list[dict[str, ast.expr]],
        lane: str,
    ) -> bool:
        """Whether ``store`` writes the element that ``load`` has read in the same
        lane, as in ``p[i] = p[i] - step``: both have one pointer.  ``_emit`` takes
        a pointer only if it moves on by an element a lane and reads nothing that
        the loop writes, so no other lane touches that element.  One packet ahead of
        the loop then loads what the lanes read, and one behind it stores what they
        leave."""
        first, second = (
            ast.dump(_expand(site.pointer, snapshots[site.statement], lane))
            for site in (load, store)
        )
        return load.statement <= store.statement and first == second

    def _realigned_offset(
        self,
        pointer: ast.BinOp,
        offset: ast.expr,
        packet_bytes: int,
        width: int,
        lane: str,
        writes: set[str],
        outer: dict[str, ast.expr],
        multiples: dict[str, int],
        int32_names: frozenset[str],
    ) -> str | None:
        """The source of a load's first lane's distance from its tensor's
        first element, in elements, where the load takes realigned packets
        (``realigned_packet_load``): a packet of a size the helper shifts,
        whose alignment is not proven as it stands.  The distance is the
        sum of the pointer's Int32 offsets, each one the scalar code's, so
        its low bits are the fragment's distance from a packet boundary
        (the tensor's base is on one) wherever the sum wraps.
        """
        if packet_bytes not in REALIGNED_PACKET_BYTES:
            return None
        try:
            if not self.pointer_prefix_guards(
                pointer.left, width, lane, writes, outer, int32_names
            ) and self.divisible(offset, width, outer, multiples):
                return None
        except _Decline:
            pass
        terms = [offset]
        node = pointer.left
        names = int32_names | frozenset(self.constexpr)
        while not (
            isinstance(node, ast.Attribute)
            and node.attr == "iterator"
            and isinstance(node.value, ast.Name)
        ):
            if (
                not isinstance(node, ast.BinOp)
                or not isinstance(node.op, ast.Add)
                or set(ReadWrites.from_ast(node.right).reads) & (writes | {lane})
                or not _i32_offset(node.right, names)
                or not _integer_expression(
                    node.right, lane, names, integer_tensors=self.integer_tensors
                )
            ):
                return None
            terms.append(node.right)
            node = node.left
        return " + ".join(f"({ast.unparse(term)})" for term in reversed(terms))

    def _unswitch(
        self,
        original: ast.For,
        sites: list[_Access],
        snapshots: list[dict[str, ast.expr]],
        outer: dict[str, ast.expr],
        multiples: dict[str, int],
        int32_names: frozenset[str],
        lane: str,
        writes: set[str],
        tier: int,
        switches: int,
    ) -> list[ast.stmt] | None:
        """``original`` as two arms under a bound that its accesses' masks
        disagree on (``_mask_switch``), each vectorized on its own; None
        without such a bound or when no arm takes a realigned packet: the
        knob then has nothing to realign (rows on a boundary of the
        config's lanes, lanes narrower than the packets it shifts) and
        leaves the loop as it is without it."""
        if any(_store_list_append(node) for node in ast.walk(original)):
            # Both arms of the run-time test are traced, as both sides of a
            # run-time guard are: each would append the fragment's values to
            # the one compile-time list that the flush behind the loop takes.
            return None
        switch = self._mask_switch(sites, snapshots, outer, lane, writes, int32_names)
        if switch is None:
            return None
        test, value, bound = switch
        arms: list[list[ast.stmt]] = []
        # (the names the arms take, their count of rewritten loops and the
        # mark of an uneven tile that an arm gave up for a guard too long are
        # given back with arms that are dropped: the loop's own attempt, which
        # goes on, still has its tile)
        used = set(self.used)
        changed = self.changed
        marks = dict(self.uneven_tiles)
        for below in (True, False):
            arm = self._specialize_bound(original, value, bound, below, outer)
            if arm is None:
                self.used, self.changed = used, changed
                self.uneven_tiles = marks
                return None
            emitted = self._emit(arm, outer, multiples, int32_names, tier, switches + 1)
            arms.append([arm] if emitted is None else emitted)
        if not any(
            isinstance(node, ast.Name) and node.id == REALIGNED_PACKET_LOAD
            for arm in arms
            for statement in arm
            for node in ast.walk(statement)
        ):
            self.used, self.changed = used, changed
            self.uneven_tiles = marks
            return None
        return [ast.If(test=_clone_expr(test), body=arms[0], orelse=arms[1])]

    def _mask_switch(
        self,
        sites: list[_Access],
        snapshots: list[dict[str, ast.expr]],
        outer: dict[str, ast.expr],
        lane: str,
        writes: set[str],
        int32_names: frozenset[str],
    ) -> tuple[ast.expr, ast.expr, int] | None:
        """An integer ``value`` and a ``bound`` such that one access of the
        loop is masked to ``value < bound`` and another to ``value >=
        bound``, both for every lane: the guard of the vector path, which
        needs both, never holds.  The first result is the mask term that
        says ``value < bound``, which the caller evaluates again ahead of
        the loop.

        The masks are held to compare one value where they spell it alike,
        and the names they read are spelled as their definitions ahead of
        the loop.  That is a replay of those definitions, sound for
        register arithmetic alone: a definition is dropped when a name it
        reads is bound again, never when memory it loads is stored to.  So
        the value takes no tensor facts (``_integer_expression``) and is
        arithmetic of names the loop does not write: a value that a load
        defines is no value to unswitch on, whatever the kernel stores.
        The term then reads no memory either (its other side is a
        constant), so the test loads nothing and has, ahead of the loop,
        the value the masks have in every lane.
        """
        known = int32_names | self.constexpr.keys() | self.integer_parameters
        sides: dict[tuple[str, int], set[bool]] = {}
        below_terms: dict[tuple[str, int], tuple[ast.expr, ast.expr]] = {}
        for site in sites:
            if site.mask is None:
                continue
            local = snapshots[site.statement]
            definitions = {**outer, **local}
            for term in _conjuncts(_expand(site.mask, local, lane), definitions):
                if set(ReadWrites.from_ast(term).reads) & (writes | {lane}):
                    continue
                fact = _bound_fact(term, definitions, self.bound)
                if fact is None:
                    continue
                value, bound, below = fact
                if set(ReadWrites.from_ast(value).reads) & (
                    writes | {lane}
                ) or not _integer_expression(_expand(value, outer, lane), lane, known):
                    continue
                key = ast.dump(value, include_attributes=False), bound
                sides.setdefault(key, set()).add(below)
                if below:
                    below_terms.setdefault(key, (term, value))
        disputed = sorted(key for key, side in sides.items() if len(side) == 2)
        if not disputed:
            return None
        return (*below_terms[disputed[0]], disputed[0][1])

    def _specialize_bound(
        self,
        loop: ast.For,
        value: ast.expr,
        bound: int,
        below: bool,
        outer: dict[str, ast.expr],
    ) -> ast.For | None:
        """``loop`` where ``value < bound`` is known to be ``below``: every
        test of a conditional that the fact decides is folded, and with it
        the loads and stores of the arm that cannot run.  Only tests are
        rewritten, as truth values; the loop's other statements stay.
        """
        key = ast.dump(value, include_attributes=False)
        result = ast.parse(ast.unparse(loop)).body[0]
        assert isinstance(result, ast.For)
        snapshots = self.snapshots(result.body)
        if snapshots is None:
            return None

        def truth(term: ast.expr, definitions: dict[str, ast.expr]) -> bool | None:
            fact = _bound_fact(term, definitions, self.bound)
            if fact is None or ast.dump(fact[0], include_attributes=False) != key:
                return None
            if below and fact[1] >= bound:
                return fact[2]
            if not below and fact[1] <= bound:
                return not fact[2]
            return None

        def decided(term: ast.expr, definitions: dict[str, ast.expr]) -> bool | None:
            # False with one false comparison; true only when every term is
            # a comparison that holds.  The terms are read as they stand
            # (``_conjuncts``): one that is no comparison (a name defined by
            # itself, a conjunction too deep to read) is decided by nothing.
            parts = _conjuncts(term, definitions)
            truths = [truth(part, definitions) for part in parts]
            if False in truths:
                return False
            return True if all(truths) else None

        def simplify(test: ast.expr, definitions: dict[str, ast.expr]) -> ast.expr:
            if isinstance(test, ast.BoolOp):
                absorbing = isinstance(test.op, ast.Or)
                kept = []
                for operand in test.values:
                    operand = simplify(operand, definitions)
                    constant = _constant_test(operand)
                    if constant is None:
                        kept.append(operand)
                    elif constant is absorbing:
                        return ast.Constant(value=absorbing)
                if not kept:
                    return ast.Constant(value=not absorbing)
                if len(kept) == 1:
                    return kept[0]
                return ast.BoolOp(op=test.op, values=kept)
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                operand = simplify(test.operand, definitions)
                constant = _constant_test(operand)
                if constant is None:
                    return ast.UnaryOp(op=ast.Not(), operand=operand)
                return ast.Constant(value=not constant)
            truth = decided(test, definitions)
            return test if truth is None else ast.Constant(value=truth)

        class Fold(ast.NodeTransformer):
            def __init__(self, definitions: dict[str, ast.expr]) -> None:
                self.definitions = definitions

            def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
                node.test = simplify(node.test, self.definitions)
                constant = _constant_test(node.test)
                if constant is not None:
                    return self.visit(node.body if constant else node.orelse)
                node.body = self.visit(node.body)
                node.orelse = self.visit(node.orelse)
                return node

            def visit_If(self, node: ast.If) -> ast.AST | list[ast.stmt]:
                node.test = simplify(node.test, self.definitions)
                constant = _constant_test(node.test)
                if constant is None:
                    return self.generic_visit(node)
                taken: list[ast.stmt] = []
                for statement in node.body if constant else node.orelse:
                    rewritten = self.visit(statement)
                    taken.extend(
                        rewritten if isinstance(rewritten, list) else [rewritten]
                    )
                return [item for item in taken if not isinstance(item, ast.Pass)]

        body: list[ast.stmt] = []
        for statement, local in zip(result.body, snapshots, strict=True):
            rewritten = Fold({**outer, **local}).visit(statement)
            if isinstance(rewritten, list):
                body.extend(rewritten)
            elif isinstance(rewritten, ast.stmt):
                body.append(rewritten)
        result.body = body or [ast.Pass()]
        return ast.fix_missing_locations(result)

    def _disjoint_store_pair(
        self,
        first: _Access,
        second: _Access,
        snapshots: list[dict[str, ast.expr]],
        outer: dict[str, ast.expr],
        lane: str,
        width: int,
        int32_wrap: bool = False,
    ) -> bool:
        """Whether two stores into one tensor never address the same element
        for any pair of lanes ``l, l'`` of the V-loop.

        Both pointer offsets, read through the loop's and the enclosing
        scopes' definitions (``_offset_affine_form``), must advance one
        element per lane, agree on every other term and differ by a constant
        of at least ``width`` elements: ``l - l' + delta`` is then never zero.

        The constant is an integer of the offsets as written; the Int32
        offsets the code computes differ by it modulo ``2**32`` (``2**32 +
        2`` is two elements).  The whole packet's tier is safe either way:
        both stores are then a multiple of ``width`` lanes in, by proof or
        by guard, so they write the same elements from the same lanes, in
        site order, or are whole packets apart.  A narrower store tier
        aligns each store to its own packet only (``int32_wrap``): there the
        distance is taken modulo ``2**32``, and a pair it brings within
        ``width`` elements keeps the scalar loop.
        """
        forms = []
        for site in (first, second):
            # ``T.iterator + term + ... + term``: the root, then the offset.
            terms: list[ast.expr] = []
            node = site.pointer
            while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                terms.insert(0, node.right)
                node = node.left
            if not terms:
                return False
            definitions = {**outer, **snapshots[site.statement]}
            linear: dict[str, int] = {}
            constant = 0
            for term in terms:
                form = _offset_affine_form(
                    term, definitions, self.strides, self.constexpr
                )
                if form is None:
                    return False
                for key, value in form[0].items():
                    linear[key] = linear.get(key, 0) + value
                constant += form[1]
            linear = {key: value for key, value in linear.items() if value}
            if linear.get(lane) != 1:
                return False
            forms.append((ast.unparse(node), (linear, constant)))
        (
            (first_base, (first_linear, first_constant)),
            (
                second_base,
                (second_linear, second_constant),
            ),
        ) = forms
        delta = first_constant - second_constant
        if int32_wrap:
            delta = (delta + 2**31) % 2**32 - 2**31
        return (
            first_base == second_base
            and first_linear == second_linear
            and abs(delta) >= width
        )

    def definition_reads(self, value: ast.expr) -> frozenset[str]:
        reads = self._definition_reads.get(value)
        if reads is None:
            reads = _expression_reads(value)
            self._definition_reads[value] = reads
        return reads

    def body(
        self,
        statements: list[ast.stmt],
        outer: dict[str, ast.expr] | None = None,
        multiples: dict[str, int] | None = None,
        int32_names: frozenset[str] = frozenset(),
    ) -> list[ast.stmt]:
        # Only loop() can rewrite this scope. Avoid expanding unrelated scalar
        # definitions, while retaining nested candidates and subclass rules.
        if not any(
            isinstance(node, ast.For) and self.candidate_loop(node)
            for statement in statements
            for node in ast.walk(statement)
        ):
            return statements
        outer = dict(outer or {})
        multiples = dict(multiples or {})
        snapshots = self.snapshots(statements, outer)
        if snapshots is None:
            return statements
        result = []
        # Outer definitions whose bindings are overwritten in this scope are
        # not valid after that write, even if it occurred in a branch. Forget
        # them incrementally: replaying every earlier statement for each
        # statement is quadratic in the scope length.
        scope_definitions = dict(outer)
        scope_int32_names = set(int32_names)
        scope_multiples = dict(multiples)
        for index, statement in enumerate(statements):
            if index:
                writes = self.aliases(_binding_write_roots(statements[index - 1]))
                _forget_definitions(scope_definitions, writes, self.definition_reads)
                for name in writes:
                    scope_int32_names.discard(name)
                    scope_multiples.pop(name, None)
            definitions = dict(scope_definitions)
            active_int32_names = set(scope_int32_names)
            active_multiples = dict(scope_multiples)
            definitions.update(snapshots[index])
            if isinstance(statement, ast.For):
                divided = self.divided.get(id(statement))
                replacement = self.loop(
                    statement,
                    definitions,
                    active_multiples,
                    frozenset(active_int32_names),
                )
                if replacement is None and divided is not None:
                    replacement = self.loop(
                        divided,
                        definitions,
                        active_multiples,
                        frozenset(active_int32_names),
                    )
                # Mixed-layout pure-load loops (e.g. one contiguous load paired
                # with a strided/transposed load) fail strict vectorization on
                # both the plain and divided copies.  Retry with partial load
                # vectorization (divided copy first, then plain) so contiguous
                # loads still hoist into packets while non-contiguous loads
                # stay scalar.
                if replacement is None and divided is not None:
                    self._allow_partial_loads = True
                    try:
                        replacement = self.loop(
                            divided,
                            definitions,
                            active_multiples,
                            frozenset(active_int32_names),
                        )
                    finally:
                        self._allow_partial_loads = False
                if replacement is None:
                    self._allow_partial_loads = True
                    try:
                        replacement = self.loop(
                            statement,
                            definitions,
                            active_multiples,
                            frozenset(active_int32_names),
                        )
                    finally:
                        self._allow_partial_loads = False
                if replacement is not None:
                    result.extend(replacement)
                    continue
                child_definitions = dict(definitions)
                child_multiples = dict(active_multiples)
                child_int32_names = set(active_int32_names)
                # A later write in the loop may reach its next iteration.
                # Forget enclosing facts for all loop-carried bindings and
                # shadowed targets before learning fresh induction facts.
                loop_writes = self.aliases(_binding_write_roots(statement))
                _forget_definitions(
                    child_definitions, loop_writes, self.definition_reads
                )
                for name in loop_writes:
                    child_multiples.pop(name, None)
                    child_int32_names.discard(name)
                if (
                    isinstance(statement.target, ast.Name)
                    and isinstance(statement.iter, ast.Call)
                    # A constexpr loop's index is a compile-time integer (the
                    # vectors of a split chunked lane loop, _split_chunked_lanes).
                    and ast.unparse(statement.iter.func)
                    in ("range", "cutlass.range_constexpr")
                ):
                    args = statement.iter.args
                    if len(args) in (1, 2, 3):
                        if all(
                            _i32_offset(
                                _expand(arg, definitions, ""),
                                frozenset(active_int32_names),
                            )
                            for arg in args
                        ):
                            child_int32_names.add(statement.target.id)
                        start = (
                            self.integer(args[0], definitions) if len(args) > 1 else 0
                        )
                        step = (
                            self.integer(args[2], definitions) if len(args) == 3 else 1
                        )
                        if start is not None and step is not None:
                            child_multiples[statement.target.id] = math.gcd(start, step)
                folded = folds_lane_loop(statement, self.fold_sites)
                self._folded_lane_depth += folded
                try:
                    statement.body = self.body(
                        statement.body,
                        child_definitions,
                        child_multiples,
                        frozenset(child_int32_names),
                    )
                finally:
                    self._folded_lane_depth -= folded
            elif isinstance(statement, ast.If):
                statement.body = self.body(
                    statement.body,
                    definitions,
                    active_multiples,
                    frozenset(active_int32_names),
                )
                statement.orelse = self.body(
                    statement.orelse,
                    definitions,
                    active_multiples,
                    frozenset(active_int32_names),
                )
            result.append(statement)
        return result


def _chunked_lane_mapping(loop: ast.For) -> tuple[int, int, int, str] | None:
    """``(E, V, S, base)`` of a persistent reduction's lane loop over several
    vectors (``reduction_emitter``'s chunked lanes): ``for L in
    cutlass.range_constexpr(E)`` whose first statement is ``index = base +
    cutlass.Int32(L // V * S + L % V)``, each vector V contiguous lanes, the
    vectors S apart (the thread count times V), ``E // V`` of them; ``base``
    is the source of the base."""
    extent = _range_extent(loop)
    if (
        extent is None
        or not isinstance(loop.target, ast.Name)
        or _LANE.fullmatch(loop.target.id) is None
        or not loop.body
        or not isinstance(loop.body[0], ast.Assign)
        or len(loop.body[0].targets) != 1
        or not isinstance(loop.body[0].targets[0], ast.Name)
    ):
        return None
    lane = loop.target.id
    value = loop.body[0].value
    match = re.fullmatch(
        rf"(.+) \+ cutlass\.Int32\({lane} // (\d+) \* (\d+) \+ {lane} % (\d+)\)",
        ast.unparse(value),
    )
    if match is None or match.group(2) != match.group(4):
        return None
    width, step = int(match.group(2)), int(match.group(3))
    if width not in _LANE_EXTENTS or extent % width or extent == width or step % width:
        return None
    return extent, width, step, match.group(1)


class _LaneQuotient(ast.NodeTransformer):
    """``lane // width`` as the variable of the split loop that holds it: the mask of a
    vector (``base + cutlass.Int32(lane // V * S) < extent``) then reads no lane."""

    def __init__(self, lane: str, width: int, chunk: str) -> None:
        self.quotient = ast.dump(ast.parse(f"{lane} // {width}", mode="eval").body)
        self.chunk = chunk

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        if ast.dump(node) == self.quotient:
            return ast.copy_location(ast.Name(id=self.chunk, ctx=ast.Load()), node)
        return self.generic_visit(node)


def _split_chunked_lanes(body: list[ast.stmt]) -> dict[int, ast.For]:
    """Split each chunked lane loop of ``body`` (``_chunked_lane_mapping``) in
    place into a loop over its vectors around a vector loop of V lanes::

        for L_chunk in cutlass.range_constexpr(E // V):
            for L_v in cutlass.range_constexpr(V):
                L = L_chunk * V + L_v
                index = base + cutlass.Int32(L_chunk * S) + cutlass.Int32(L_v)
                ...

    Both loops unroll as the DSL traces them, in the same lane order, so
    the traced code is the original's.  The vector loop is a plain one: its
    lane offset is a base, a multiple of V where ``base`` and S are, plus the
    lane, which ``uniform_load_predicates`` and the vectorizer read (an index
    gathered through ``// c`` and ``% c`` with V dividing c stays contiguous
    over the vector).  Returns the original loop by the id of each split
    loop, for ``_unsplit_chunked_lanes``."""
    originals: dict[int, ast.For] = {}
    # The names a split binds must be new to the kernel: one it already uses
    # would be captured.  Sibling loops of one lane split under the same
    # names, each loop binding them afresh.
    used = {
        node.id
        for statement in body
        for node in ast.walk(statement)
        if isinstance(node, ast.Name)
    }

    # Nested lists first: a split copies a loop with its inner loops split.
    for stmts in statement_lists(body):
        for index, stmt in enumerate(stmts):
            if not isinstance(stmt, ast.For):
                continue
            mapping = _chunked_lane_mapping(stmt)
            if mapping is None:
                continue
            extent, width, step, base = mapping
            assert isinstance(stmt.target, ast.Name)
            lane = stmt.target.id
            chunk, vec = f"{lane}_chunk", f"{lane}_v"
            if chunk in used or vec in used:
                continue
            first = stmt.body[0]
            assert isinstance(first, ast.Assign)
            copy = ast.parse(ast.unparse(stmt)).body[0]
            assert isinstance(copy, ast.For)
            index_name = ast.unparse(first.targets[0])
            split = ast.parse(
                f"for {chunk} in cutlass.range_constexpr({extent // width}):\n"
                f"    for {vec} in cutlass.range_constexpr({width}):\n"
                f"        {lane} = {chunk} * {width} + {vec}\n"
                f"        {index_name} = {base} + cutlass.Int32({chunk} * {step})"
                f" + cutlass.Int32({vec})\n"
            ).body[0]
            assert isinstance(split, ast.For) and isinstance(split.body[0], ast.For)
            split.body[0].body.extend(
                _LaneQuotient(lane, width, chunk).visit(stmt) for stmt in copy.body[1:]
            )
            for node in ast.walk(split):
                if isinstance(node, (ast.stmt, ast.expr)):
                    ast.copy_location(node, stmt)
            originals[id(split)] = stmt
            stmts[index] = split
    return originals


def _unsplit_chunked_lanes(
    body: list[ast.stmt],
    originals: dict[int, ast.For],
    copied_rows: AbstractSet[str] = frozenset(),
) -> None:
    """Put back, in place, each split loop whose vector loop the vectorizer
    left as it was: the split is kept only where it packs a load, or a store of
    a copied row."""

    # Outer lists first: a split put back takes its inner splits with it.
    for stmts in statement_lists(body, outer_first=True):
        for index, stmt in enumerate(stmts):
            original = originals.get(id(stmt))
            if original is None:
                continue
            packets: tuple[str, ...] = (AFFINE_PACKET_NAME,)
            if _walks_copied_row(original, copied_rows):
                packets += (_AFFINE_STORE_NAME,)
            if not any(
                isinstance(node, ast.Name) and node.id.startswith(packets)
                for node in ast.walk(stmt)
            ):
                stmts[index] = original


def _moved_tensors(
    env: CompileEnvironment, device_function: DeviceFunction
) -> frozenset[str]:
    """The tensors that a launch may have at another residue than the trace
    (``traced_base_test``)."""
    from ..device_function import TensorArg
    from .promote_output_axis import traced_base_test

    stays = traced_base_test(env)
    return frozenset(
        argument.name
        for argument in device_function.arguments
        if isinstance(argument, TensorArg) and not stays(argument.fake_value)
    )


def _untraced_tensors(device_function: DeviceFunction) -> frozenset[str]:
    """The tensors that a call may have with other strides than the trace
    did: each that fails ``promote_output_axis.traced_tensor_test``, asked
    with the host function current.  What the wrapper picks, resizes or
    makes by a value that the key of the binding does not hold, it may by
    a value that it reads at each call and the trace has as a literal: a
    module's attribute (``torch.empty((m, limits.pitch))``), or a plain
    number argument, which a binding keys by its type alone (KNOWN_GAPS.md,
    dispatch-does-not-key-guarded-values)."""
    from ..device_function import TensorArg
    from .promote_output_axis import traced_tensor_test

    is_traced = traced_tensor_test()
    return frozenset(
        argument.name
        for argument in device_function.arguments
        if isinstance(argument, TensorArg) and not is_traced(argument.fake_value)
    )


def static_tensor_extent(tensor: torch.Tensor) -> int | None:
    """The elements from ``tensor``'s first to one past its last, when its
    sizes and strides are static, no stride is negative and every offset
    fits the Int32 the generated code computes it in; None otherwise.
    Every element in that range belongs to the tensor's storage."""
    sizes = list(tensor.shape)
    strides = list(tensor.stride())
    if not all(type(value) is int for value in (*sizes, *strides)):
        return None
    if any(size < 1 for size in sizes) or any(stride < 0 for stride in strides):
        return None
    extent = 1 + sum(
        (size - 1) * stride for size, stride in zip(sizes, strides, strict=True)
    )
    return extent if extent < 2**31 else None


def packet_tensor_facts(
    device_function: DeviceFunction,
) -> tuple[dict[tuple[str, int], int], dict[str, int], dict[str, str]]:
    """``(strides, alignments, dtypes)`` of the kernel's tensor arguments
    whose elements load and store in packets (``PACKET_DTYPES``): the stride
    of each dim whose value is cache-safe or static, the bytes the tensor's
    base is proven aligned to (``tensor_proven_base_alignment``; absent
    where none is), and its element type as generated code spells it."""
    from ..device_function import TensorArg

    env = CompileEnvironment.current()
    strides = device_function.proven_tensor_stride_values()
    alignments = {}
    dtypes = {}
    for arg in device_function.arguments:
        if not isinstance(arg, TensorArg) or arg.fake_value.dtype not in PACKET_DTYPES:
            continue
        tensor = arg.fake_value
        dtypes[arg.name] = env.backend.dtype_str(tensor.dtype)
        for dim, stride in enumerate(tensor.stride()):
            if isinstance(stride, int):
                strides[arg.name, dim] = stride
        alignment = tensor_proven_base_alignment(env, tensor)
        if alignment is not None:
            alignments[arg.name] = alignment
    return strides, alignments, dtypes


def vectorize_affine_tile_lanes(
    body: list[ast.stmt],
    device_function: DeviceFunction,
    constexpr_values: dict[str, int],
    *,
    private_fragments: tuple[OwnedFragment, ...] = (),
    register_accesses: frozenset[str] = frozenset(),
    integer_names: frozenset[str] = frozenset(),
    float_names: frozenset[str] = frozenset(),
    numeric_scope: list[ast.stmt] | None = None,
    store_tiers: bool = False,
    launch: LaunchExtents | None = None,
    device_pointers: bool = False,
    inline_asm: bool = False,
    masked_packets: bool = False,
    copied_rows: frozenset[str] = frozenset(),
    predicated_tensors: AbstractSet[str] = frozenset(),
    moved: frozenset[str] = frozenset(),
    fixed_bases: bool = False,
    rounded_products: bool = False,
    uneven_tiles: Mapping[str, UnevenTile] | None = None,
    realign_loads: bool = False,
    merged_flat: bool = False,
    fold_sites: Mapping[str, Collection[str]] | None = None,
    unversioned_aot: bool = False,
) -> list[ast.stmt]:
    """``store_tiers`` (``cute_store_packet_tiers``): a fragment that fails
    an alignment guard moves narrower packets instead of elements
    (see the module docstring).  ``fold_sites``
    (``CuteLaneState.lane_fold_reduce_sites``): the reduces recorded in each
    lane loop; a loop that ``fold_lane_reductions`` folds keeps the lanes
    that accumulate an extremum as they are (``_Vectorizer.accesses``) and
    narrows no load (``_Vectorizer._emit``).
    ``unversioned_aot``: whether an unversioned AOT bundle may hold the
    code, which then keeps its element loads where a load's guard fails
    and in the lanes of an extremum (see the module docstring).
    ``launch``: the launch's proven extents,
    which bound the lane offsets ``uniform_load_predicates`` proves
    nonnegative.  ``device_pointers`` (``cute_pointer_packets``): the
    accesses through a device pointer take packets too, guarded at run time
    (see the module docstring).  ``inline_asm`` (``cute_asm_packets``):
    inline assembly proven to be scalar arithmetic does not keep a loop
    from its packets (see the module docstring).  ``copied_rows``: the lane
    variables of the full slices that only copies walk (see the module
    docstring).  ``predicated_tensors``: a loop that reads their packets with a
    predicate packs its stores too (``_loaded_vectors``).  ``moved``: the tensors
    that a launch may have at another residue than the trace.  ``fixed_bases``:
    there are none, the code runs for inputs of these residues only, and every tensor
    passes ``traced_tensor_test``.  ``rounded_products``: a loop with
    ``mul.rn`` takes packets as one with ``*`` does.
    ``uneven_tiles``: the tiles whose lane loops keep element loads beside packet stores
    (``CuteLaneState.uneven_tiles``).  ``realign_loads``
    (``cute_realign_packet_loads``): a load off a packet boundary takes the
    two aligned packets that cover it (see the module docstring).
    ``merged_flat`` (``cute_merged_flat_packets``): the copy of a loop that
    is tried where the loop declines also joins the coordinates a flat tile
    decodes from its offset (see the module docstring)."""
    from ..device_function import ConstExprArg
    from ..device_function import TensorArg
    from .scalar_integer import integer_address_parameter_kinds

    env = CompileEnvironment.current()
    strides, alignments, dtypes = packet_tensor_facts(device_function)
    packet_policies = device_function.cute_state.element_packet_policies
    unplaced = set()
    extents: dict[str, int] | None = {} if realign_loads else None
    disjoint = device_function.proven_disjoint_tensor_pairs()
    # Every tensor argument, of any dtype and whatever the kernel does with
    # it: what a loop's stores are held against before it takes realigned
    # packets (``MemoryFacts.proven_apart``).  A site's tensor is the
    # argument whose name its address spells, so the facts are built from
    # the kernel's statements: a kernel that binds such a name again has
    # no known stores.  ``cute_merged_flat_packets`` asks the same of a
    # loop that loads and stores, and so do the narrower tiers of a load
    # (``store_tiers``) and the packets of an extremum's lanes, which need
    # no knob (``_Vectorizer._emit``).
    memory = None
    if (
        realign_loads
        or merged_flat
        or not unversioned_aot
        and (store_tiers or _holds_extremum(body))
    ):
        memory = device_memory_facts(device_function, disjoint, body)
    # The tensors the wrapper may have moved since the trace: a copied
    # row's arm tests their launched pointers, and in either vectorizer a
    # loop that accesses one takes no realigned packets, nothing that
    # ``cute_merged_flat_packets`` adds, no packets for an extremum's lanes
    # and no load at a narrower tier (the loops that ``memory`` is built
    # for).
    if not copied_rows and memory is None:
        moved = frozenset()
    # ... and the tensors whose traced strides a call may not have, for the
    # last two of those.
    resized = _untraced_tensors(device_function) if memory is not None else frozenset()
    for arg in device_function.arguments:
        if not isinstance(arg, TensorArg) or arg.name not in dtypes:
            continue
        tensor = arg.fake_value
        if extents is not None:
            extent = static_tensor_extent(tensor)
            if extent is not None:
                extents[arg.name] = extent
        if (
            arg.name not in alignments
            and copied_rows
            and not env.tensor_placement_is_known(tensor)
            and env.traced_strides_hold(tensor)
            and tensor.untyped_storage()
            not in cute_env_state(env).variable_dtype_storages
        ):
            # Only the copied-row arm checks the actual layout at launch.
            unplaced.add(arg.name)
    # The kernel's rename groups, each name to the one its group becomes:
    # both passes below judge what a loop writes by variables.
    renames = {
        name: aliases[0] for name, aliases in device_function._variable_renames.items()
    }
    parameter_names = frozenset(arg.name for arg in device_function.arguments)
    tensor_ranks = {
        arg.name: arg.fake_value.ndim
        for arg in device_function.arguments
        if isinstance(arg, TensorArg)
    }
    non_integer_constexprs = frozenset(
        arg.name
        for arg in device_function.arguments
        if isinstance(arg, ConstExprArg) and arg.name not in constexpr_values
    )
    # The host expression can be arbitrary. Recognize the literal spellings
    # emitted for floats and Booleans, including exponent notation.
    comparison_literals = frozenset(
        arg.name
        for arg in device_function.arguments
        if isinstance(arg, ConstExprArg) and arg.host_str() in ("True", "False")
    )
    float_names |= frozenset(
        arg.name
        for arg in device_function.arguments
        if isinstance(arg, ConstExprArg)
        and re.fullmatch(
            r"[+-]?(?:[0-9]+\.[0-9]*(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)",
            arg.host_str(),
        )
    )
    integer_parameters, nonboolean_parameters = integer_address_parameter_kinds(
        device_function, device_function.arguments, constexpr_values
    )
    if env.config_spec.pointwise_facts:
        from .pure_lane_packets import _PacketVectorizer

        packetizer = _PacketVectorizer(
            body,
            moved=moved,
            resized=resized,
            strides=strides,
            alignments=alignments,
            dtypes=dtypes,
            disjoint=disjoint,
            constexpr=constexpr_values,
            non_integer_constexprs=non_integer_constexprs,
            parameter_names=parameter_names,
            comparison_literals=comparison_literals,
            float_names=float_names,
            nonboolean_parameters=nonboolean_parameters,
            integer_locals=integer_names,
            numeric_scope=numeric_scope,
            tensor_ranks=tensor_ranks,
            packet_policies=packet_policies,
            renames=renames,
            fixed_bases=fixed_bases,
            uneven_tiles=uneven_tiles,
            extents=extents,
            memory=memory,
        )
        unstaged = {
            id(node)
            for statement in body
            for node in ast.walk(statement)
            if isinstance(node, ast.If)
        }
        body = packetizer.body(body)
        # The staging's guards are the branches it added.
        for statement in body:
            for guard in ast.walk(statement):
                if isinstance(guard, ast.If) and id(guard) not in unstaged:
                    for node in ast.walk(guard):
                        if isinstance(node, ast.For):
                            setattr(node, _PLAIN_STAGED, True)
    if not any(
        isinstance(stmt, ast.For)
        and (
            _affine_loop_candidate(stmt, copied_rows)
            or (
                _walks_copied_row(stmt, copied_rows)
                and _chunked_lane_mapping(stmt) is not None
            )
        )
        for stmt in iter_statements(body)
    ):
        # ``_Vectorizer.body`` rewrites only such loops; without one, skip the
        # binding, register-read and integer-fact analyses it would consume.
        # Keep the location fix-up the full path applies, so that both
        # callers (the pipeline's entry and the Philox lowering's
        # ``vectorize_packet``) get the same tree either way: the packetizer's
        # ``ast.If`` and the expressions it builds have no location until then.
        return ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])).body
    originals = _split_chunked_lanes(body)
    private_accesses: frozenset[str] = frozenset()
    renamed_writes = {
        renames.get(name, name)
        for statement in body
        for name in _binding_write_roots(statement)
    }
    integer_tensors = {
        argument.name
        for argument in device_function.arguments
        if isinstance(argument, TensorArg)
        and argument.fake_value.dtype
        in (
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
    if private_fragments:
        from .bounded_loop_cache import private_fragment_accesses

        private_accesses = private_fragment_accesses(body, private_fragments)
    # Imported here like the bounded cache's: fuse_two_pass_loads reaches
    # this module through sweep_values and pure_lane_packets.
    from .fuse_two_pass_loads import private_register_caches

    caches = private_register_caches(body)
    private_accesses = private_accesses.union(*caches.values())
    # The ``id`` of each copy whose coordinates ``cute_merged_flat_packets``
    # joined, with the copy of its loop that only divides, filled as the
    # copies are made (``uniform_load_predicates``).
    joined: dict[int, ast.For | None] = {}
    vectorizer = _Vectorizer(
        body,
        strides=strides,
        alignments=alignments,
        dtypes=dtypes,
        disjoint=disjoint,
        constexpr=constexpr_values,
        non_integer_constexprs=non_integer_constexprs,
        parameter_names=parameter_names,
        comparison_literals=comparison_literals,
        float_names=float_names,
        nonboolean_parameters=nonboolean_parameters,
        numeric_scope=numeric_scope,
        tensor_ranks=tensor_ranks,
        integer_locals=integer_names,
        integer_parameters=frozenset(
            name
            for name in integer_parameters
            if renames.get(name, name) not in renamed_writes
        ),
        integer_tensors=frozenset(
            name
            for name in integer_tensors
            if renames.get(name, name) not in renamed_writes
        ),
        private_accesses=private_accesses,
        storage=frozenset(caches),
        register_accesses=register_accesses
        | _loaded_vector_register_reads(body, predicated_tensors)
        | _copied_row_register_reads(body, copied_rows)
        | _register_tensor_accesses(
            body, (argument.name for argument in device_function.arguments)
        ),
        # Only the compiler-emitted scalar builtin is pure here. A parameter
        # or any generated module reference with this name keeps the refusal.
        unshadowed_abs=(
            all(argument.name != "abs" for argument in device_function.arguments)
            and "abs"
            not in _bound_names(
                ast.Module(
                    body=device_function.codegen.module_statements, type_ignores=[]
                )
            )
        ),
        store_tiers=store_tiers,
        packet_policies=packet_policies,
        divided=uniform_load_predicates(
            body,
            constexpr_values=constexpr_values,
            rename_groups=renames,
            launch=launch,
            merged_flat_strides=strides if merged_flat else None,
            joined=joined,
        ),
        device_pointers=device_pointers,
        inline_asm=inline_asm,
        masked_packets=masked_packets,
        renames=renames,
        integer_loads=integer_element_load_names(
            body, (argument.name for argument in device_function.arguments), renames
        ),
        copied_rows=copied_rows,
        whole_chunk_flags=(
            device_function.cute_state.lanes.whole_chunk_flags
            if copied_rows
            else frozenset()
        ),
        moved=moved,
        unplaced=frozenset(unplaced),
        fixed_bases=fixed_bases,
        rounded_products=rounded_products,
        uneven_tiles=uneven_tiles,
        resized=resized,
        extents=extents,
        memory=memory,
        merged_flat=merged_flat,
        joined=joined,
        fold_sites=fold_sites,
        unversioned_aot=unversioned_aot,
    )
    result = vectorizer.body(body)
    _unsplit_chunked_lanes(result, originals, copied_rows)
    return ast.fix_missing_locations(ast.Module(body=result, type_ignores=[])).body
