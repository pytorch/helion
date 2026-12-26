"""Stage a CTA's transposed loads and uncoalesced scalar stores through shared memory.

Role: kernel-definition pass (``cute_staged_load``), before
``cute_staged_store``.

A pointwise kernel whose stores are contiguous along one tile and whose loads
are contiguous along another (a transposing copy, ``out[z, y, x] = in[z, y,
x]`` with ``in`` of stride 1 along ``y``) has no thread layout that makes both
sides packets.  With the stores in 16-byte packets (a thread holds V
consecutive ``x``), a thread's loads are V scalars ``stride`` elements apart,
and each warp-level load instruction reads a 32-byte sector from each of up to
32 lines.  Yet the CTA as a whole reads a box of the input: R rows of L
contiguous elements, S elements apart.  With the knob on, the CTA first copies
that box into a shared-memory image with coalesced packets (16, 8, or 4 bytes,
or scalar elements when the row stride or masked extent is narrower), thread
``t`` taking packets ``t``, ``t + T``, ... in the box's row-major order,
issuing loads in waves before storing them into shared memory to overlap global
memory latency, meets at one barrier, and each load reads its element from the
image.

Four choices make the image cheap to read:

* The index.  A load's address is a sum of ``index * stride`` terms; the
  terms whose stride is a multiple of S give the element's image row, the
  others its column, so the image index is a sum of the same indices with
  other coefficients: no division per element.  A term that every thread
  shares and whose stride is above S (a batch index) moves the box, not an
  element in it: for masked and batch-loop loads it goes to the box's base,
  where S divides its stride or, with ``cute_matrix_transpose``, at any
  stride.
* The reads.  With ``cute_matrix_transpose``, a thread whose loads of an fp16
  or bf16 tensor are one aligned run of an image row (``_read_strip``) or
  the lanes of transposed 8x8 matrices (``_matrix_read``) reads them right
  after the barrier, as 16-byte packets or with ``ldmatrix``, and each load
  picks its element from those registers by the variables of its loops.
* The swizzle.  For vector fills (4, 8, or 16 bytes), chunk ``c`` of row ``r``
  sits at ``c ^ ((r >> s) & (C - 1))`` (C chunks a row), with the shift ``s``
  (or none) under which the warp's reads of every load touch the fewest
  shared-memory wavefronts.  A strip read takes the ``s`` that spreads eight
  packets of a warp over the banks, and a matrix read XORs whole 16-byte
  matrix rows by a rule of its own (``_emit``).  For scalar fills
  (``width == 1``), a padded row stride eliminates bank conflicts when the
  padded image fits the budget.
* The warp.  A kernel without warp-level collectives computes nothing that
  depends on which hardware thread holds which coordinates, so the pass may
  relabel the CTA's threads (a bijection of the linear thread id onto the
  coordinates ``cute.arch.thread_idx()`` returns): it picks the order of the
  thread axes under which the warp-level stores touch the fewest 128-byte
  lines, the store packets' axis fastest.  The fill then reads, and the
  stores write, whole lines per warp instruction.

Soundness.  The pass replaces the loads of one or more tensors ``T`` — and
optionally stages uncoalesced scalar stores of one or more disjoint output
tensors ``S`` through shared-memory store images flushed with coalesced
packets of at least 8 bytes (narrower 4-byte or scalar flushes are declined
because the extra shared-memory round-trip and barrier outweigh their gain) —
only when it proves, for the generated body:

* Effects.  Every load of ``T`` is a statement ``name = (T.iterator +
  ...).load()`` or masked ``name = (T.iterator + ...).load() if mask else fill``,
  run outside any branch the threads of a CTA may disagree on; ``T`` is named
  nowhere else and is proven not to overlap any tensor the kernel writes, so
  no store can change what the image holds.  Every staged store of ``S`` is a
  scalar ``(S.iterator + ...).store(...)`` (unmasked or under a uniform/exact
  bound mask) on a tensor ``S`` that is never read in the kernel and is proven
  disjoint from every other tensor read or written, where every active element
  in the image box is written by exactly one thread (bijective write coverage)
  and is not already coalesced along both thread and inner axes.  The body has
  no early ``return`` or other irregular control flow, no barrier, shared
  memory or warp collective, and every other call is a load, a store, one
  the relocation proofs call pure or a packed call of paired lanes
  (``staged_stores.effect_free_call``).
* Footprint and bounds.  The body is run symbolically over the thread block as
  ``cute_staged_store``'s proof runs it.  Every load's element offset must be
  the same combination of CTA-uniform symbols plus a per-thread number, and
  the loads' addresses, ignoring their masks, are exactly the elements of a box
  ``{lo + r * S + c : r < R, c < L}`` (each at least once) within the static
  shared-memory budget.  For masked loads, ``_extract_box_bounds`` proves each
  mask item equivalent to an exact upper bound ``row < R_max`` or
  ``col < C_max`` (via ``_match_axis_bound`` or ``_match_const_bool_bound``),
  and the fill predicates every packet or element with those exact bounds so
  the fill reads only elements the original kernel reads.  Every CTA's box
  starts on a ``fill_bytes`` boundary of ``T``, whose base is proven aligned;
  single-row boxes (``R == 1``) stage only with unmasked 16-byte packets.
  With ``cute_matrix_transpose`` a tile that is one contiguous run (whole
  rows of the input) is a box of those rows, not a single row.
* Outer batch loop.  When every load of ``T`` sits inside a single static
  top-level ``for var in range(B):`` loop with ``CTA_count * B <= _MAX_BLOCKS``,
  the proof treats ``var`` as a CTA-uniform symbol over ``0 .. B - 1`` (while
  forgetting every name written inside the loop so loop-carried variables
  cannot be treated as constant).  Shared memory is allocated once before the
  loop and filled before each iteration's first read; a trailing
  ``sync_threads()`` at the end of the loop body protects the image before the
  next iteration refills it (omitted only when staged stores are also present
  and every staged load precedes the store flush, whose own leading barrier
  already protects the load image).
* Multi-tensor staging.  Every qualifying 2D+ tensor that fits in the
  remaining shared-memory budget, shares the same staging scope, thread axis
  order, and CTA order, and has its symbols defined before the earliest fill
  point stages together under one shared barrier, thread relabeling, and CTA
  reordering.
* Index.  Each term of every load's address is ``index * stride`` with a
  proven stride, or a stride-1 index; the row part of the offset divides by
  S exactly, and for every thread of every load its row and column lie in the
  box.  A load that picks its element from a packet reads that row and column
  for every thread, under the values its loop variables hold there.  Every
  integer of the proof and of the staged code stays within signed 32 bits at
  every CTA (and batch iteration), as ``cute_staged_store`` requires.

Anything else declines (dynamic shapes, unsupported masks, a footprint with
holes, a tensor the kernel also writes), and the body is left as it was.  The
staged kernel reads and writes the same values and computes the same results;
with ``cute_matrix_transpose``, a thread's packet reads of the image also move
above the lane loops, which unroll to index the resulting registers.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
from typing import TYPE_CHECKING
from typing import cast

import numpy as np
import torch

from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import is_name_assign
from ._ast_pass_utils import loop_target_names
from ._ast_pass_utils import names_stored_or_deleted
from .cache_policy_loads import MASKED_PACKET_LOAD_HELPERS
from .cache_policy_loads import element_packet_policy
from .emitters.lane_packets import _CUTE_VECTOR_UNROLL_CARRIER
from .literal_offset_loads import _stride_reference
from .packet_access import is_store_call
from .packet_access import match_packet_access
from .packet_access import render_masked_packet_load
from .packet_access import render_packet_load
from .packet_access import store_pointer
from .packet_access import vector_type_source
from .staged_stores import _INDEX_RANGE
from .staged_stores import _LOOP_CALLS
from .staged_stores import _PDL_CALLS
from .staged_stores import _SIGNED_CASTS
from .staged_stores import PACKET_BYTES
from .staged_stores import _Affine
from .staged_stores import _Bound
from .staged_stores import _cast_operand
from .staged_stores import _combination_source
from .staged_stores import _Decline
from .staged_stores import _Grid
from .staged_stores import _if
from .staged_stores import _in_range
from .staged_stores import _index_axis
from .staged_stores import _Interpreter
from .staged_stores import _Mask
from .staged_stores import _pointer_terms
from .staged_stores import _Symbol
from .staged_stores import _Value
from .staged_stores import _with_static_strides
from .staged_stores import effect_free_call
from .staged_stores import grid_admitted
from .staged_stores import lane_pair_packets

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR
    from .cache_policy_loads import CachePolicy

# Shared-memory banks and their width, and the lines the stores are counted in.
_BANKS = 32
_BANK_BYTES = 4
_LINE_BYTES = 128
_WARP = 32


_BATCH_LOAD_BYTES = 64


@dataclasses.dataclass(frozen=True)
class _Load:
    """One execution of a staged load or store statement by every thread: its
    terms (the index expression and stride of each, the stride 1 for a bare
    index), the value of each term, the evaluated mask (None when unmasked)
    and the counted loops it ran in, outermost first, each with its trip."""

    site: ast.Assign | ast.Expr
    terms: tuple[tuple[ast.expr, int], ...]
    values: tuple[_Affine, ...]
    mask: _Mask | None = None
    loops: tuple[tuple[str, int], ...] = ()


@dataclasses.dataclass(frozen=True)
class _Store:
    """One execution of a store by every thread: its element offset in the
    stored tensor and the bytes it writes per thread."""

    offset: _Affine
    itemsize: int
    width: int


class _LoadInterpreter(_Interpreter):
    """``cute_staged_store``'s interpreter, recording the loads of ``sites``
    (their terms' values and optional IfExp masks) and the stores of the other
    tensors."""

    def __init__(
        self,
        *,
        tensor: str,
        sites: Collection[int],
        terms: Mapping[int, tuple[tuple[ast.expr, int], ...]],
        site_tests: Mapping[int, ast.expr | None],
        stores: Mapping[int, tuple[str, int, int]],
        load_calls: Mapping[int, tuple[str, ast.expr, int, int]] | None = None,
        strides: Mapping[tuple[str, int], int],
        constexpr_values: Mapping[str, int],
        thread_block_dims: tuple[int, int, int],
    ) -> None:
        super().__init__(
            tensor=tensor,
            sites=sites,
            strides=strides,
            constexpr_values=constexpr_values,
            thread_block_dims=thread_block_dims,
        )
        self.site_terms = terms
        self.site_tests = site_tests
        self.store_calls = stores
        self.load_calls = {} if load_calls is None else dict(load_calls)
        self.loads: list[_Load] = []
        self.stores: list[_Store] = []
        self.masked_stores: list[_Store] = []
        self.observed_loads: list[_Store] = []
        # Names holding CTA-uniform integer values inside counted loops whose
        # non-affine expressions (e.g. ``_cute_python_mod(indices_0, 16)``)
        # cannot be promoted to top-level ``_Symbol``s: used only as zero
        # thread-delta terms in ``record_pointer_access`` for warp layout.
        self.uniform_names: set[str] = set()
        self._warp_eval_values: dict[str, _Affine] = {}

    def _record_site(
        self, statement: ast.Assign | ast.Expr, mask: _Mask | None
    ) -> None:
        self.steps += 1
        terms = self.site_terms[id(statement)]
        values = []
        for index, stride in terms:
            value = self.eval(index)
            if not isinstance(value, _Affine):
                raise _Decline
            scaled = self.held(value.scaled(stride))
            if scaled is None:
                raise _Decline
            values.append(scaled)
        self.loads.append(
            _Load(statement, terms, tuple(values), mask, tuple(self.loops))
        )

    def bind(self, name: str, value: _Value) -> None:
        self.uniform_names.discard(name)
        self._warp_eval_values.pop(name, None)
        super().bind(name, value)

    def execute(self, statement: ast.stmt) -> None:
        if isinstance(statement, ast.Assign) and id(statement) in self.sites:
            target = statement.targets[0]
            assert isinstance(target, ast.Name)
            test = self.site_tests.get(id(statement))
            mask: _Mask | None = None
            if test is not None:
                evaluated = self.eval(test)
                if not isinstance(evaluated, tuple):
                    raise _Decline
                mask = evaluated
            self._record_site(statement, mask)
            self.bind(target.id, None)
            return
        if isinstance(statement, ast.Assign) and id(statement) in self.load_calls:
            name, pointer, itemsize, width = self.load_calls[id(statement)]
            self.record_pointer_access(
                pointer, name, itemsize, width, self.observed_loads
            )
            target = statement.targets[0]
            if isinstance(target, ast.Name):
                self.bind(target.id, None)
            return
        if isinstance(statement, ast.Expr) and id(statement) in self.sites:
            self._record_site(statement, None)
            return
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            store = self.store_calls.get(id(statement.value))
            if store is not None:
                self.record_store(statement.value, store)
                return
        super().execute(statement)
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Name):
                name = target.id
                if self.env.get(name) is None:
                    if self._is_warp_uniform(statement.value):
                        self.uniform_names.add(name)
                        self._warp_eval_values.pop(name, None)
                    else:
                        self.uniform_names.discard(name)
                        warp_val = self._eval_warp_offset(statement.value)
                        if warp_val is not None:
                            self._warp_eval_values[name] = warp_val
                        else:
                            self._warp_eval_values.pop(name, None)
                else:
                    self.uniform_names.discard(name)
                    self._warp_eval_values.pop(name, None)

    def _is_warp_uniform(self, node: ast.AST) -> bool:
        """Whether ``node`` evaluates to the same integer on every thread of a
        CTA, including non-affine loop-body intermediates in ``uniform_names``."""
        if isinstance(node, ast.Name) and node.id in self.uniform_names:
            return True
        if isinstance(node, ast.BinOp):
            return (
                isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod))
                and self._is_warp_uniform(node.left)
                and self._is_warp_uniform(node.right)
            )
        if (
            isinstance(node, ast.Call)
            and call_path_str(node.func) == "_cute_python_mod"
            and len(node.args) == 2
            and not node.keywords
        ):
            return self._is_warp_uniform(node.args[0]) and self._is_warp_uniform(
                node.args[1]
            )
        converted = _cast_operand(node, _SIGNED_CASTS)
        if converted is not None:
            return self._is_warp_uniform(converted)
        return self.uniform(node)

    def _eval_warp_offset(self, node: ast.AST) -> _Affine | None:
        """Evaluate the per-thread offset of ``node`` within one CTA for
        warp-layout selection, treating CTA-uniform non-affine terms as 0."""
        exact = self.evaluate(node)
        if isinstance(exact, _Affine):
            return _Affine(exact.const)
        if self._is_warp_uniform(node):
            return _Affine(0)
        if isinstance(node, ast.Name):
            return self._warp_eval_values.get(node.id)
        converted = _cast_operand(node, _SIGNED_CASTS)
        if converted is not None:
            return self._eval_warp_offset(converted)
        if isinstance(node, ast.BinOp):
            left = self._eval_warp_offset(node.left)
            right = self._eval_warp_offset(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Add):
                return left.plus(right)
            if isinstance(node.op, ast.Sub):
                return left.plus(right, -1)
            if isinstance(node.op, ast.Mult):
                # Only scale by an exact CTA-constant integer; an unknown
                # CTA-uniform factor evaluates to a placeholder _Affine(0)
                # above and must not zero out a thread-varying operand.
                exact_left = self.evaluate(node.left)
                exact_right = self.evaluate(node.right)
                if (
                    isinstance(exact_right, _Affine)
                    and isinstance(exact_right.const, int)
                    and not exact_right.symbols
                ):
                    return left.scaled(exact_right.const)
                if (
                    isinstance(exact_left, _Affine)
                    and isinstance(exact_left.const, int)
                    and not exact_left.symbols
                ):
                    return right.scaled(exact_left.const)
        return None

    def branch(self, branch: ast.If) -> None:
        # Undecided masked stores (``if mask: _cute_store_...(ptr, vals) else:
        # pass`` or ``if mask: (T.iterator + ...).store(v) else: pass``) are
        # observed for warp-layout, swizzle, and CTA-order selection on masked
        # 2D+ boxes, and staged store sites under ``if mask:`` record their
        # mask directly.  Always-true branches still run through
        # ``super().branch``.
        mask = self.eval(branch.test)
        if (
            isinstance(mask, tuple)
            and self.decided(mask) is None
            and branch.body
            and all(
                isinstance(s, ast.Expr)
                and (
                    id(s) in self.sites
                    or (
                        isinstance(s.value, ast.Call)
                        and id(s.value) in self.store_calls
                    )
                )
                for s in branch.body
            )
            and all(isinstance(s, ast.Pass) for s in branch.orelse)
        ):
            for s in branch.body:
                assert isinstance(s, ast.Expr)
                if id(s) in self.sites:
                    self._record_site(s, mask)
                else:
                    assert isinstance(s.value, ast.Call)
                    self.record_store(
                        s.value, self.store_calls[id(s.value)], masked=True
                    )
            return
        super().branch(branch)

    def record(self, site: ast.Expr, mask: object) -> None:
        # ``_Interpreter.branch`` records the statements of an undecided
        # ``if`` that are all sites, as masked stores: a staged load runs
        # under no mask.
        raise _Decline

    def record_pointer_access(
        self,
        pointer: ast.expr,
        name: str,
        itemsize: int,
        width: int,
        target: list[_Store],
    ) -> None:
        """Record an unstaged global access offset for warp-layout selection:
        an address the proof cannot follow just leaves it out of the count."""
        if isinstance(pointer, ast.IfExp):
            pointer = pointer.body
        terms = _pointer_terms(pointer, name)
        if terms is None:
            return
        offset = _Affine(0)
        used_fallback = False
        for term in terms:
            value = self.evaluate(term)
            if not isinstance(value, _Affine):
                value = self._eval_warp_offset(term)
                if value is None:
                    return
                used_fallback = True
            offset = offset.plus(value)
        if used_fallback:
            # Drop all CTA symbols once any warp-only fallback term enters so
            # ``_cta_order`` does not read an incomplete CTA offset.
            offset = _Affine(offset.const)
        target.append(_Store(offset, itemsize, width))

    def record_store(
        self, call: ast.Call, store: tuple[str, int, int], *, masked: bool = False
    ) -> None:
        """A store of another tensor, for the warp layout choice only: an
        address the proof cannot follow just leaves it out of the count."""
        name, itemsize, width = store
        pointer = store_pointer(call)
        if pointer is None:
            return
        self.record_pointer_access(
            pointer,
            name,
            itemsize,
            width,
            self.masked_stores if masked else self.stores,
        )


def _root_tensor(pointer: ast.expr) -> str | None:
    root = pointer
    while isinstance(root, ast.BinOp) and isinstance(root.op, ast.Add):
        root = root.left
    name = call_path_str(root)
    if name is None or not name.endswith(".iterator"):
        return None
    return name.removesuffix(".iterator")


def _term_parts(
    term: ast.expr, strides: Mapping[tuple[str, int], int]
) -> tuple[ast.expr, int] | None:
    """``(index, stride)`` of an address term ``index * stride`` with a proven
    stride, or ``(term, 1)`` for a term without one."""
    if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult):
        for index, stride in ((term.left, term.right), (term.right, term.left)):
            node = stride
            if isinstance(node, ast.Call) and len(node.args) == 1:
                node = node.args[0]
            reference = _stride_reference(node)
            if reference is not None:
                # ``x.layout.stride[1]`` the binding does not prove: no site.
                if reference not in strides:
                    return None
                return index, strides[reference]
            if isinstance(node, ast.Constant) and type(node.value) is int:
                return index, node.value
    return term, 1


def _site_load_call(site: ast.Assign) -> tuple[ast.Call, ast.expr | None] | None:
    """The load call and optional mask expression of ``name = load()`` or
    ``name = load() if mask else fill``."""
    if isinstance(site.value, ast.IfExp) and isinstance(site.value.body, ast.Call):
        return site.value.body, site.value.test
    if isinstance(site.value, ast.Call):
        return site.value, None
    return None


def _sites(
    body: Sequence[ast.stmt],
    tensors: Mapping[str, torch.Tensor],
    strides: Mapping[tuple[str, int], int],
) -> tuple[
    dict[str, list[ast.Assign]],
    dict[str, list[ast.Expr]],
    dict[int, tuple[tuple[ast.expr, int], ...]],
    dict[int, ast.expr | None],
    dict[int, tuple[str, int, int]],
    dict[int, tuple[str, ast.expr, int, int]],
    set[str],
    set[str],
]:
    """Per tensor, its load statements and scalar store statements of the
    staged form; their terms; optional load mask tests; all stores (call,
    tensor, itemsize, packet width); all observed load assigns (for store_mode
    warp-layout and CTA-order selection); the tensors read; the tensors written.
    ``_Decline`` when the body's effects allow no staging."""
    loads: dict[str, list[ast.Assign]] = {}
    scalar_stores: dict[str, list[ast.Expr]] = {}
    other_loads: set[str] = set()
    other_stores: set[str] = set()
    read_tensors: set[str] = set()
    terms: dict[int, tuple[tuple[ast.expr, int], ...]] = {}
    site_tests: dict[int, ast.expr | None] = {}
    site_calls: set[int] = set()
    store_site_calls: set[int] = set()
    stores: dict[int, tuple[str, int, int]] = {}
    load_assigns: dict[int, tuple[str, ast.expr, int, int]] = {}
    written: set[str] = set()
    for node in ast.walk(ast.Module(body=list(body), type_ignores=[])):
        if isinstance(
            node, (ast.Return, ast.While, ast.With, ast.Try, ast.Break, ast.Continue)
        ):
            raise _Decline
        if is_name_assign(node):
            extracted = _site_load_call(node)
            if extracted is not None:
                load_call, test = extracted
                access = match_packet_access(load_call)
                if access is not None and access.is_load:
                    base_ptr = (
                        access.pointer.body
                        if isinstance(access.pointer, ast.IfExp)
                        else access.pointer
                    )
                    name = _root_tensor(base_ptr)
                    if name is not None:
                        read_tensors.add(name)
                    if name in tensors:
                        load_assigns[id(node)] = (
                            name,
                            base_ptr,
                            tensors[name].dtype.itemsize,
                            access.width or 1,
                        )
                    if access.kind == "load" and not isinstance(
                        access.pointer, ast.IfExp
                    ):
                        pointer_terms = (
                            None
                            if name is None
                            else _pointer_terms(access.pointer, name)
                        )
                        if name in tensors and pointer_terms is not None:
                            parts = [
                                _term_parts(term, strides) for term in pointer_terms
                            ]
                            if all(part is not None for part in parts):
                                loads.setdefault(name, []).append(node)
                                terms[id(node)] = tuple(
                                    cast("tuple[ast.expr, int]", part) for part in parts
                                )
                                site_tests[id(node)] = test
                                site_calls.add(id(load_call))
                                continue
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "store"
            and len(node.value.args) == 1
            and not node.value.keywords
        ):
            store_call = node.value
            access = match_packet_access(store_call)
            if access is not None and access.kind == "store" and not access.is_vector:
                name = _root_tensor(access.pointer)
                pointer_terms = (
                    None if name is None else _pointer_terms(access.pointer, name)
                )
                if name in tensors and pointer_terms is not None:
                    parts = [_term_parts(term, strides) for term in pointer_terms]
                    if all(part is not None for part in parts):
                        scalar_stores.setdefault(name, []).append(node)
                        terms[id(node)] = tuple(
                            cast("tuple[ast.expr, int]", part) for part in parts
                        )
                        store_site_calls.add(id(store_call))
        if isinstance(node, ast.Call) and id(node) not in site_calls:
            access = match_packet_access(node)
            if access is not None and access.kind != "store":
                name = _root_tensor(access.pointer)
                if name is not None:
                    read_tensors.add(name)
                    other_loads.add(name)
            if is_store_call(node):
                pointer = store_pointer(node)
                name = None if pointer is None else _root_tensor(pointer)
                # ``(other.iterator + 0).store(v)``: a store of no kernel
                # tensor may write anything.
                if name is None or name not in tensors:
                    raise _Decline
                written.add(name)
                if id(node) not in store_site_calls:
                    other_stores.add(name)
                itemsize = tensors[name].dtype.itemsize
                width = (
                    len(node.args[1].elts)
                    if (len(node.args) > 1 and isinstance(node.args[1], ast.List))
                    else 1
                )
                stores[id(node)] = (name, itemsize, width)
    for name in other_loads:
        loads.pop(name, None)
    for name in other_stores | read_tensors:
        scalar_stores.pop(name, None)
    return (
        loads,
        scalar_stores,
        terms,
        site_tests,
        stores,
        load_assigns,
        read_tensors,
        written,
    )


def _effects_allow(
    body: Sequence[ast.stmt],
    tensor: str,
    sites: Collection[ast.Assign | ast.Expr],
    stores: Mapping[int, tuple[str, int, int]],
    tensors: Collection[str],
    packets: frozenset[str] | None,
    *,
    store_mode: bool = False,
) -> bool:
    """No call but loads, the stores of other tensors, pure ones, the packed
    calls of paired lanes (``effect_free_call`` with the body's
    ``lane_pair_packets``), trace-time list appends and dependent-launch
    markers; ``tensor`` named only in its staged accesses' addresses."""
    if store_mode:
        access_calls = [
            cast("ast.Call", cast("ast.Expr", site).value) for site in sites
        ]
    else:
        access_calls = [
            cast(
                "tuple[ast.Call, ast.expr | None]",
                _site_load_call(cast("ast.Assign", site)),
            )[0]
            for site in sites
        ]
    pointers = {
        id(node) for access_call in access_calls for node in ast.walk(access_call.func)
    }
    calls = {id(access_call) for access_call in access_calls}
    loop_calls = {
        id(node.iter)
        for statement in body
        for node in ast.walk(statement)
        if isinstance(node, ast.For)
        and isinstance(node.iter, ast.Call)
        and call_path_str(node.iter.func) in _LOOP_CALLS
    }
    trace_lists = {
        node.targets[0].id
        for statement in body
        for node in ast.walk(statement)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.List)
        and not node.value.elts
    } - set(tensors)
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Call):
                if id(node) in calls or id(node) in loop_calls:
                    continue
                # The caller stages no tensor the body stores, so a store
                # here writes another tensor.
                if id(node) in stores:
                    continue
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "append"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in trace_lists
                ):
                    continue
                # ``cute.arch.griddepcontrol_wait()`` touches no tensor; a call
                # the relocation proofs do not clear (``side_effect()``) may.
                if call_path_str(node.func) in _PDL_CALLS:
                    continue
                if not effect_free_call(node, packets):
                    return False
            elif isinstance(node, ast.Name) and node.id == tensor:
                # ``alias = x``: the staged tensor read past its loads.
                if id(node) not in pointers:
                    return False
    return True


@dataclasses.dataclass(frozen=True)
class _Plan:
    """What the proof found: the load statements, the box (``lo`` less the
    symbols ``symbols``; ``rows`` x ``length`` elements, rows ``stride``
    apart), the row and column bases of the image index, the fill packet size
    in bytes, the SMEM row stride, optional upper bounds on row/col for masked
    loads, the swizzle shift (None for none, and with ``matrix_read``, whose
    image ``_emit`` swizzles by whole matrix rows), the thread axis order and
    the first statement holding a staged load."""

    sites: tuple[ast.Assign | ast.Expr, ...]
    symbols: tuple[tuple[str, int], ...]
    lo: int
    rows: int
    length: int
    stride: int
    row_symbols: tuple[tuple[str, int], ...]
    row_lo: int
    col_symbols: tuple[tuple[str, int], ...]
    col_lo: int
    # Per-site term role ("batch", "row", or "col") for each address term.
    site_roles: Mapping[int, tuple[str, ...]]
    fill_bytes: int
    smem_stride: int
    row_bound: int | None
    col_bound: int | None
    swizzle: int | None
    # The swizzle as one value per thread, when every load of a thread
    # takes the same: ``(coordinate[axis] >> shift) & (C - 1)``.
    swizzle_coordinate: tuple[int, int] | None
    axis_order: tuple[int, ...]
    first_site: int
    last_site: int = 0
    max_symbol_position: int = -1
    # Top-level batch loop index when staging runs per-iteration inside one
    # outer ``for lane_k in range(B):`` loop; None when staging at top level.
    loop_index: int | None = None
    # The CTA order: the block index's mixed-radix digits (radix of each, in
    # the kernel's order, fastest first) and the order to run them in.
    cta_radices: tuple[int, ...] = ()
    cta_order: tuple[int, ...] = ()
    # A proven packet-aligned run per hardware thread (see _read_strip).
    read_strip: tuple[ast.For, str, int] | None = None
    matrix_read: _MatrixRead | None = None


@dataclasses.dataclass(frozen=True)
class _MatrixRead:
    """The ``count`` packets that ``_matrix_read`` proved per thread. The
    variable of ``outer`` picks the packet (None: there is one) and ``lane``,
    the vector loop's variable, the halfword in it."""

    lane: str
    outer: ast.For | None
    count: int


class _LoopGrid(_Grid):
    """``_Grid`` extended with one CTA-uniform outer batch loop variable taking
    values ``0 .. loop_trips - 1``, so every symbol combination and alignment
    check spans all ``(cta, batch_iter)`` pairs."""

    def __init__(
        self,
        symbols: Mapping[str, _Symbol],
        constexpr_values: Mapping[str, int],
        block_grid_dims: tuple[int, int, int],
        loop_var: str,
        loop_trips: int,
    ) -> None:
        super().__init__(symbols, constexpr_values, block_grid_dims)
        self.shape = (*self.shape, loop_trips)
        self.block_index = [arr[..., None] for arr in self.block_index]
        self.values[loop_var] = np.broadcast_to(
            np.arange(loop_trips, dtype=np.int64).reshape(1, 1, 1, loop_trips),
            self.shape,
        )


def _outer_batch_loop(
    body: Sequence[ast.stmt],
    sites: Collection[ast.Assign | ast.Expr],
    constexpr_values: Mapping[str, int],
) -> tuple[int, ast.For, str, int] | None:
    """If every load of ``sites`` sits inside one top-level
    ``for var in range(B):`` loop with static integer ``B > 1``, return
    ``(index, loop, var, B)``, else None."""
    site_ids = {id(site) for site in sites}
    found: tuple[int, ast.For] | None = None
    for idx, stmt in enumerate(body):
        if any(id(node) in site_ids for node in ast.walk(stmt)):
            if not isinstance(stmt, ast.For) or found is not None:
                return None
            found = (idx, stmt)
    if found is None:
        return None
    idx, loop = found
    if (
        loop.orelse
        or not isinstance(loop.target, ast.Name)
        or not isinstance(loop.iter, ast.Call)
        or call_path_str(loop.iter.func) not in _LOOP_CALLS
        or len(loop.iter.args) != 1
        or loop.iter.keywords
    ):
        return None
    arg = loop.iter.args[0]
    if isinstance(arg, ast.Constant) and type(arg.value) is int:
        trips = arg.value
    elif isinstance(arg, ast.Name) and arg.id in constexpr_values:
        trips = constexpr_values[arg.id]
    else:
        return None
    if trips <= 1:
        return None
    return idx, loop, loop.target.id, trips


def _picks_a_register(loop: ast.For) -> bool:
    """Whether ``regs[i]`` in the body of ``loop``, with ``i`` its variable,
    is the register of the loop's trip: nothing in the body binds ``i`` again,
    neither a statement (``i = i + 1``) nor a nested loop."""
    body = ast.Module(body=loop.body, type_ignores=[])
    bound = names_stored_or_deleted(body)
    bound.update(target.id for target in loop_target_names(body))
    return isinstance(loop.target, ast.Name) and loop.target.id not in bound


def _matrix_read(
    body: Sequence[ast.stmt],
    sites: Sequence[ast.Assign | ast.Expr],
    loads: Sequence[_Load],
    linear: np.ndarray,
    rows: int,
    length: int,
    image_rows: Sequence[np.ndarray],
    image_cols: Sequence[np.ndarray],
    constexpr_values: Mapping[str, int],
) -> _MatrixRead | None:
    """One or two transposed 8-element strips per vector store.

    ldmatrix.x4.trans gives lane 4*g+c two rows, 2*c and 2*c+1,
    at column g of each matrix. For a vector of V halfwords supply rows
    V*c + 2*k + {0,1} to matrix k. Then each lane holds consecutive
    rows in a single column; a second instruction starts 8 rows later
    when V=16.

    The code picks the packet and the halfword by the loops' variables:

        regs = [ldmatrix(columns 0-7), ldmatrix(columns 8-15)]
        for i in cutlass.range_constexpr(2):
            for v in cutlass.range_constexpr(8):
                a = halfword v % 2 of regs[i][v // 2]

    So compare the coordinates of every load, for every thread, with the
    values of i and v it runs under, not with its place among the loads.
    A body that reads both packets under one i (``if i < 1:`` around a
    loop over j) would get regs[0] for columns 8-15 as well.
    """
    vector = rows // 4
    if rows not in (4 * 8, 4 * 16):
        return None
    count, rem = divmod(len(loads), vector)
    if (
        rem
        or not count
        or count * vector * 2 > _BATCH_LOAD_BYTES
        or length % (8 * count)
        or linear.size * count != 4 * length
        or len(sites) != 1
    ):
        return None
    outer = packet = None
    if count > 1:
        info = _outer_batch_loop(body, sites, constexpr_values)
        if info is None or info[3] != count or not _picks_a_register(info[1]):
            return None
        _, outer, packet, _ = info
    lane = next(
        (
            loop.target.id
            for stmt in body
            for loop in ast.walk(stmt)
            if isinstance(loop, ast.For)
            and sites[0] in loop.body
            and isinstance(loop.target, ast.Name)
            and isinstance(loop.iter, ast.Call)
            and call_path_str(loop.iter.func) == "cutlass.range_constexpr"
            and len(loop.iter.args) == 1
            and isinstance(loop.iter.args[0], ast.Constant)
            and loop.iter.args[0].value == vector
            and not loop.iter.keywords
            and _picks_a_register(loop)
        ),
        None,
    )
    if lane is None:
        return None
    first = linear % 4 * vector
    col = linear // 4
    for load, r, c in zip(loads, image_rows, image_cols, strict=True):
        trips = dict(load.loops)
        i = 0 if packet is None else trips[packet]
        if not (
            np.array_equal(r, first + trips[lane])
            and np.array_equal(c, col + i * (length // count))
        ):
            return None
    return _MatrixRead(lane, outer, count)


def _read_strip(
    body: Sequence[ast.stmt],
    sites: Sequence[ast.Assign | ast.Expr],
    loads: Sequence[_Load],
    constexpr_values: Mapping[str, int],
    linear: np.ndarray,
    rows: int,
    length: int,
    image_rows: Sequence[np.ndarray],
    image_cols: Sequence[np.ndarray],
    width: int,
) -> tuple[ast.For, str, int] | None:
    """One aligned strip of the staged input per thread, in lane order.

    With 32 threads along x and 2 along y, each computing 16 y's,
    out[y, x] = f(a[x, y]) can use two 16-byte shared loads per thread
    instead of sixteen scalar loads. Check the *executed* addresses: a
    strided lane loop can cover the same box with y = thread_y + 2*lane
    rather than 16*thread_y + lane. Reading the same two packets for that
    loop would give thread 0 y=1 instead of y=2 on its second iteration.
    The code reads strip[lane // 8][lane % 8]: ``lane`` is the value of the
    loop's variable at the load, as in ``_matrix_read``.
    """
    if len(sites) != 1 or rows % _WARP or length % width:
        return None
    outer = _outer_batch_loop(body, sites, constexpr_values)
    if outer is None:
        return None
    _, loop, lane, count = outer
    if (
        sites[0] not in loop.body
        or not _picks_a_register(loop)
        or count % width
        or count * linear.size != rows * length
        or count * (PACKET_BYTES // width) > _BATCH_LOAD_BYTES
    ):
        return None
    row = linear % rows
    col = linear // rows * count
    if not all(
        np.array_equal(r, row) and np.array_equal(c, col + dict(load.loops)[lane])
        for load, r, c in zip(loads, image_rows, image_cols, strict=True)
    ):
        return None
    return loop, lane, count


def _linear_ids(interpreter: _LoadInterpreter, order: Sequence[int]) -> np.ndarray:
    """The hardware linear thread id of each thread coordinate (an array
    over ``[z, y, x]``) when the axes ``order`` run fastest first."""
    linear = np.zeros(interpreter.shape, dtype=np.int64)
    scale = 1
    for axis in order:
        linear = linear + interpreter.thread_index[axis] * scale
        scale *= interpreter.thread_index[axis].size
    return linear


def _store_lines(
    stores: Sequence[_Store], warps: np.ndarray, shape: tuple[int, ...]
) -> int:
    """The 128-byte lines the warp-level stores touch, summed."""
    total = 0
    for store in stores:
        offsets = np.broadcast_to(np.asarray(store.offset.const), shape).ravel()
        lines = offsets * store.itemsize // _LINE_BYTES
        last = (offsets * store.itemsize + store.itemsize * store.width - 1) // (
            _LINE_BYTES
        )
        pairs = np.unique(
            np.concatenate(
                [np.stack([warps.ravel(), lines]), np.stack([warps.ravel(), last])],
                axis=1,
            ),
            axis=1,
        )
        total += pairs.shape[1]
    return total


def _wavefronts(addresses: Sequence[np.ndarray], warps: np.ndarray) -> int:
    """The shared-memory wavefronts the warp-level loads at ``addresses``
    (byte addresses per thread, one array per load) take, summed: per warp,
    the most distinct 4-byte words any one bank serves."""
    total = 0
    flat_warps = warps.ravel()
    for address in addresses:
        words = address.ravel() // _BANK_BYTES
        for warp in np.unique(flat_warps):
            mine = np.unique(words[flat_warps == warp])
            counts = np.bincount(mine % _BANKS, minlength=_BANKS)
            total += int(counts.max())
    return total


def _thread_index_subscripted_only(body: Sequence[ast.stmt]) -> bool:
    """Whether the body reads the thread's identity only as
    ``cute.arch.thread_idx()[k]`` with a literal ``k``, which the relabeling
    rewrites: no lane or warp index, no ``thread_idx()`` unpacked whole or
    subscripted by a name."""
    subscripted: set[int] = set()
    for statement in body:
        for node in ast.walk(statement):
            # ``thread_idx()[k]`` with a literal axis: what
            # ``_Relabel`` rewrites (``thread_idx()[axis]`` is not).
            if _index_axis(node, "cute.arch.thread_idx") is not None:
                assert isinstance(node, ast.Subscript)
                subscripted.add(id(node.value))
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Call):
                name = call_path_str(node.func)
                if name in ("cute.arch.lane_idx", "cute.arch.warp_idx"):
                    return False
                if name == "cute.arch.thread_idx" and id(node) not in subscripted:
                    return False
    return True


def _scaled_bound_limit(
    diff_vals: np.ndarray, axis_vals: np.ndarray, mult: int
) -> int | None:
    """Return ``limit`` when ``ceil((mult * axis_vals - diff_vals) / mult)``
    is a single in-range integer across every thread (so ``diff_vals < 0`` holds
    if and only if ``axis_vals < limit``), else None."""
    offset = mult * axis_vals - diff_vals
    limits = (offset + (mult - 1)) // mult
    limit = int(limits.min())
    if int(limits.max()) != limit or not _INDEX_RANGE[0] <= limit < _INDEX_RANGE[1]:
        return None
    return limit


def _match_axis_bound(
    diff: _Affine, axis_part: _Affine, shape: tuple[int, ...], grid: _Grid
) -> int | None:
    """If ``diff < 0`` is equivalent to ``axis_part < limit`` for every integer
    value of the CTA-uniform symbols, return ``limit``, else None.

    When ``axis_part = k * diff + limit + delta`` with integer ``k >= 1`` and
    ``0 <= delta < k`` for every thread (e.g. ``indices_2 < 116`` where
    ``col = 2 * indices_2 + indices_3`` and ``indices_3 in {0, 1}``),
    ``diff < 0`` holds if and only if ``axis_part < limit``.  Dually, when
    ``diff = m * axis_part - offset`` with integer ``m >= 2`` and a single
    ``ceil(offset / m)`` across threads (e.g. ``2 * indices_2 + 1 < 58`` on a
    transposed channel-shuffle load), ``diff < 0`` holds if and only if
    ``axis_part < (offset + m - 1) // m``.  Grid-constant symbols (such as a
    single-tile ``tile_offset_3 == 0``) fold into the constant offset before
    matching.
    """
    diff_syms: dict[str, int] = {}
    diff_const_shift = 0
    for name, coeff in diff.symbols:
        vals = grid.symbol(name)
        vmin = int(vals.min())
        if vmin == int(vals.max()):
            diff_const_shift += coeff * vmin
        else:
            diff_syms[name] = coeff
    axis_syms: dict[str, int] = {}
    axis_const_shift = 0
    for name, coeff in axis_part.symbols:
        vals = grid.symbol(name)
        vmin = int(vals.min())
        if vmin == int(vals.max()):
            axis_const_shift += coeff * vmin
        else:
            axis_syms[name] = coeff
    if set(diff_syms) != set(axis_syms):
        return None
    if not diff_syms:
        # Both sides folded to CTA-constant symbols (e.g. a full non-pow2 axis
        # fitting inside one CTA with pid == 0): match ``diff = m * axis - offset``
        # (``m >= 1``) when ``ceil(offset / m)`` is one constant across threads
        # (allowing ``offset`` to vary within one ``m``-wide bucket), so sibling
        # strided sub-lanes (e.g. even vs odd lanes of ``2*col + 1 < 58``) agree
        # on the same canonical bound ``(offset + m - 1) // m``.
        diff_vals = (
            np.broadcast_to(np.asarray(diff.const, dtype=object), shape)
            + diff_const_shift
        )
        axis_vals = (
            np.broadcast_to(np.asarray(axis_part.const, dtype=object), shape)
            + axis_const_shift
        )
        a_min, a_max = int(axis_vals.min()), int(axis_vals.max())
        d_min, d_max = int(diff_vals.min()), int(diff_vals.max())
        mult_c: int | None = None
        if a_max == a_min:
            mult_c = 1
        elif (d_max - d_min) % (a_max - a_min) == 0:
            candidate = (d_max - d_min) // (a_max - a_min)
            if candidate >= 1:
                mult_c = candidate
        if mult_c is None:
            return None
        return _scaled_bound_limit(diff_vals, axis_vals, mult_c)
    scale: int | None = None
    for name, dc in diff_syms.items():
        ac = axis_syms[name]
        if dc == 0 or ac % dc != 0:
            scale = None
            break
        k = ac // dc
        if k < 1 or (scale is not None and k != scale):
            scale = None
            break
        scale = k
    if scale is not None:
        rem = (
            np.broadcast_to(np.asarray(axis_part.const, dtype=object), shape)
            + axis_const_shift
        ) - scale * (
            np.broadcast_to(np.asarray(diff.const, dtype=object), shape)
            + diff_const_shift
        )
        # Round down to a multiple of scale when scale > 1 so sibling loads for
        # different sub-lanes (e.g. lane_3=0 giving 116 and lane_3=1 giving 117
        # with scale=2) produce the same canonical bound 116.
        limit = (int(rem.min()) // scale) * scale
        if int(rem.max()) >= limit + scale:
            return None
        if not _INDEX_RANGE[0] <= limit < _INDEX_RANGE[1]:
            return None
        return limit

    mult: int | None = None
    for name, dc in diff_syms.items():
        ac = axis_syms[name]
        if ac == 0 or dc % ac != 0:
            return None
        q = dc // ac
        if q < 2 or (mult is not None and q != mult):
            return None
        mult = q
    assert mult is not None
    diff_vals = (
        np.broadcast_to(np.asarray(diff.const, dtype=object), shape) + diff_const_shift
    )
    axis_vals = (
        np.broadcast_to(np.asarray(axis_part.const, dtype=object), shape)
        + axis_const_shift
    )
    return _scaled_bound_limit(diff_vals, axis_vals, mult)


def _match_const_bool_bound(mask_arr: np.ndarray, axis_const: np.ndarray) -> int | None:
    """If a symbol-free per-thread bool mask equals ``axis_const < limit``,
    return ``limit``, else None."""
    false_vals = axis_const[~mask_arr]
    if false_vals.size == 0:
        return None
    limit = int(false_vals.min())
    if not np.array_equal(mask_arr, axis_const < limit):
        return None
    if not _INDEX_RANGE[0] <= limit < _INDEX_RANGE[1]:
        return None
    return limit


def _extract_box_bounds(
    loads: Sequence[_Load],
    row_parts: Sequence[_Affine],
    col_parts: Sequence[_Affine],
    row_consts: Sequence[np.ndarray],
    col_consts: Sequence[np.ndarray],
    shape: tuple[int, ...],
    grid: _Grid,
) -> tuple[int | None, int | None]:
    """Extract common ``(row_bound, col_bound)`` upper bounds from masked loads,
    or ``(None, None)`` when all loads are unmasked.  Raises ``_Decline`` if any
    mask item does not reduce cleanly to an exact box bound."""
    if all(load.mask is None for load in loads):
        return None, None
    bounds_per_load: list[tuple[int | None, int | None]] = []
    for load, rp, cp, rc, cc in zip(
        loads, row_parts, col_parts, row_consts, col_consts, strict=True
    ):
        if load.mask is None:
            bounds_per_load.append((None, None))
            continue
        rb: int | None = None
        cb: int | None = None
        for item in load.mask:
            if isinstance(item, bool):
                if not item:
                    raise _Decline
                continue
            if isinstance(item, np.ndarray):
                arr = np.broadcast_to(item, shape)
                if bool(np.all(arr)):
                    continue
                if not bool(np.any(arr)):
                    raise _Decline
                matched = False
                if not rp.symbols:
                    lim = _match_const_bool_bound(arr, rc)
                    if lim is not None:
                        rb = lim if rb is None else min(rb, lim)
                        matched = True
                if not matched and not cp.symbols:
                    lim = _match_const_bool_bound(arr, cc)
                    if lim is not None:
                        cb = lim if cb is None else min(cb, lim)
                        matched = True
                if not matched:
                    raise _Decline
                continue
            if isinstance(item, _Bound):
                if not item.less:
                    raise _Decline
                lim = _match_axis_bound(item.value, rp, shape, grid)
                if lim is not None:
                    rb = lim if rb is None else min(rb, lim)
                    continue
                lim = _match_axis_bound(item.value, cp, shape, grid)
                if lim is not None:
                    cb = lim if cb is None else min(cb, lim)
                    continue
                raise _Decline
            raise _Decline
        bounds_per_load.append((rb, cb))
    first = bounds_per_load[0]
    if any(b != first for b in bounds_per_load[1:]):
        raise _Decline
    return first


def _prove(
    body: Sequence[ast.stmt],
    *,
    tensor: str,
    sites: Sequence[ast.Assign | ast.Expr],
    terms: Mapping[int, tuple[tuple[ast.expr, int], ...]],
    site_tests: Mapping[int, ast.expr | None],
    stores: Mapping[int, tuple[str, int, int]],
    itemsize: int,
    strides: Mapping[tuple[str, int], int],
    constexpr_values: Mapping[str, int],
    thread_block_dims: tuple[int, int, int],
    block_grid_dims: tuple[int, int, int],
    smem_budget: int,
    loop_info: tuple[int, ast.For, str, int] | None = None,
    store_mode: bool = False,
    fixed_axis_order: tuple[int, ...] | None = None,
    load_calls: Mapping[int, tuple[str, ast.expr, int, int]] | None = None,
    matrix_transpose: bool = False,
) -> _Plan:
    interpreter = _LoadInterpreter(
        tensor=tensor,
        sites={id(site) for site in sites},
        terms=terms,
        site_tests=site_tests,
        stores=stores,
        load_calls=load_calls if store_mode else None,
        strides=strides,
        constexpr_values=constexpr_values,
        thread_block_dims=thread_block_dims,
    )
    if loop_info is None:
        target_body: Sequence[ast.stmt] = body
        interpreter.run(body)
        grid: _Grid = _Grid(interpreter.symbols, constexpr_values, block_grid_dims)
        cta_grid = grid
        loop_index: int | None = None
    else:
        loop_idx, loop_stmt, loop_var, loop_trips = loop_info
        if not grid_admitted(int(np.prod(block_grid_dims)) * loop_trips):
            raise _Decline
        interpreter.run(body[:loop_idx])
        if loop_var in interpreter.symbols or loop_var in interpreter.env:
            raise _Decline
        # Invalidate every name written inside the batch loop without removing
        # pre-loop symbol records: pre-loop aliases keep their original symbol
        # definitions while any symbol name reassigned inside the loop is
        # marked rebound, and any loop-carried read before assignment sees None.
        for name in names_stored_or_deleted(
            ast.Module(body=loop_stmt.body, type_ignores=[])
        ):
            interpreter.bind(name, None)
        # Every symbol defined before the batch loop is available at position 0
        # of loop.body.
        for name, sym in list(interpreter.symbols.items()):
            interpreter.symbols[name] = dataclasses.replace(sym, position=-1)
        interpreter.symbols[loop_var] = _Symbol(
            loop_var, ast.Name(id=loop_var, ctx=ast.Load()), {}, -1
        )
        interpreter.env[loop_var] = _Affine(0, ((loop_var, 1),))
        interpreter.position = 0
        target_body = loop_stmt.body
        interpreter.run(target_body)
        grid = _LoopGrid(
            interpreter.symbols,
            constexpr_values,
            block_grid_dims,
            loop_var,
            loop_trips,
        )
        cta_grid = _Grid(
            interpreter.symbols,
            {**constexpr_values, loop_var: 0},
            block_grid_dims,
        )
        loop_index = loop_idx
    loads = interpreter.loads
    if not loads:
        raise _Decline
    shape = interpreter.shape
    offsets = []
    symbols = None
    for load in loads:
        total = _Affine(0)
        for value in load.values:
            total = total.plus(value)
        if symbols is None:
            symbols = total.symbols
        elif total.symbols != symbols:
            raise _Decline
        offsets.append(np.broadcast_to(np.asarray(total.const), shape))
    assert symbols is not None
    for combination, (low, high) in interpreter.spans.items():
        values = grid.combination(combination)
        if not _in_range(
            np.asarray([int(values.min()) + low, int(values.max()) + high]),
            _INDEX_RANGE,
        ):
            raise _Decline

    # The box: R rows of L contiguous elements, S apart, accessed exactly.
    # For stores, require a bijection (every box element written by exactly one
    # thread/site, so the staged image is race-free and fully initialized).
    raw_elements = np.concatenate([offset.ravel() for offset in offsets])
    elements = np.unique(raw_elements)
    if store_mode and raw_elements.size != elements.size:
        raise _Decline
    lo = int(elements[0])
    run = 1
    while run < elements.size and int(elements[run]) == lo + run:
        run += 1
    length = run
    if elements.size % length:
        raise _Decline
    rows = elements.size // length
    if (store_mode or matrix_transpose) and rows == 1:
        # When a full contiguous inner axis is tiled in one CTA (e.g.
        # ``block_y == stride(tile_x) == 64``), the 2D transposed tile forms
        # one contiguous 1D span ``[0, R*L)``; recover its 2D ``(rows, length)``
        # from the smallest non-uniform row stride so XOR swizzling and 2D
        # transposition checks still apply.
        non_uniform_strides = sorted(
            {
                ts
                for load in loads
                for (_, ts), val in zip(load.terms, load.values, strict=True)
                if 1 < ts < length
                and length % ts == 0
                and np.asarray(val.const).ndim > 0
                and not bool(
                    np.all(np.asarray(val.const) == np.asarray(val.const).flat[0])
                )
            }
        )
        if non_uniform_strides:
            length = non_uniform_strides[0]
            rows = elements.size // length
    if store_mode and rows <= 1:
        raise _Decline
    stride = int(elements[length]) - lo if rows > 1 else length
    relative = elements - lo
    if (
        stride < length
        or np.any(relative % stride >= length)
        or not np.array_equal(
            np.unique(relative // stride), np.arange(rows, dtype=relative.dtype)
        )
        or rows * length * itemsize > smem_budget
    ):
        raise _Decline

    # Each load's row and column, from its terms: the image index.
    # CTA-uniform outer terms contribute to the base, not the box masks.
    # For example, with z*B + x*S + y and a gap between batches (B % S != 0),
    # treating z*B as part of the column would fail to match `y < end`.
    # With matrix_transpose even a scalar read of the image can use this
    # base. The proof below checks r*S+c against every original offset,
    # and packet alignment still includes z*B at *every* CTA. Never round
    # B down to a whole number of rows.
    drop_batch_terms = loop_info is not None or any(
        load.mask is not None for load in loads
    )
    row_parts: list[_Affine] = []
    col_parts: list[_Affine] = []
    site_roles: dict[int, tuple[str, ...]] = {}
    for load in loads:
        row = _Affine(0)
        col = _Affine(0)
        roles: list[str] = []
        for (_, term_stride), value in zip(load.terms, load.values, strict=True):
            const_arr = np.asarray(value.const)
            is_thread_uniform = const_arr.ndim == 0 or bool(
                np.all(const_arr == const_arr.flat[0])
            )
            if (
                drop_batch_terms
                and is_thread_uniform
                and (term_stride % stride == 0 or matrix_transpose)
                and term_stride > stride
            ):
                roles.append("batch")
                continue
            if rows > 1 and term_stride % stride == 0:
                # ``index * stride`` with stride a multiple of S: the row
                # part ``index * (stride / S)``, exactly.
                if np.any(const_arr % stride) or any(
                    c % stride for _, c in value.symbols
                ):
                    raise _Decline
                row = row.plus(
                    _Affine(
                        const_arr // stride,
                        tuple((name, c // stride) for name, c in value.symbols),
                    )
                )
                roles.append("row")
            else:
                col = col.plus(value)
                roles.append("col")
        roles_tuple = tuple(roles)
        prev_roles = site_roles.get(id(load.site))
        if prev_roles is not None and prev_roles != roles_tuple:
            raise _Decline
        site_roles[id(load.site)] = roles_tuple
        row_parts.append(row)
        col_parts.append(col)
    if len(site_roles) != len(sites):
        raise _Decline
    row_symbols = row_parts[0].symbols
    col_symbols = col_parts[0].symbols
    if any(part.symbols != row_symbols for part in row_parts) or any(
        part.symbols != col_symbols for part in col_parts
    ):
        raise _Decline
    row_consts = [np.broadcast_to(np.asarray(part.const), shape) for part in row_parts]
    col_consts = [np.broadcast_to(np.asarray(part.const), shape) for part in col_parts]
    row_lo = min(int(const.min()) for const in row_consts)
    col_lo = min(int(const.min()) for const in col_consts)
    image_rows: list[np.ndarray] = []
    image_cols: list[np.ndarray] = []
    for row_const, col_const, offset in zip(
        row_consts, col_consts, offsets, strict=True
    ):
        r = row_const - row_lo
        c = col_const - col_lo
        if (
            np.any(r < 0)
            or np.any(r >= rows)
            or np.any(c < 0)
            or np.any(c >= length)
            or not np.array_equal(r * stride + c, offset - lo)
        ):
            raise _Decline
        image_rows.append(r)
        image_cols.append(c)
    # The staged code computes the bases from the symbols and each row and
    # column as the sum of its terms: within signed 32 bits at every CTA.
    row_base_vals = row_lo + grid.combination(row_symbols)
    col_base_vals = col_lo + grid.combination(col_symbols)
    for values in (
        lo + grid.combination(symbols),
        row_base_vals,
        col_base_vals,
    ):
        top = values + max(stride * rows, length)
        if not (_in_range(values, _INDEX_RANGE) and _in_range(top, _INDEX_RANGE)):
            raise _Decline

    # Optional rectangular bounds for masked loads.
    row_bound, col_bound = _extract_box_bounds(
        loads, row_parts, col_parts, row_consts, col_consts, shape, grid
    )
    if row_bound is not None:
        if rows == 1 or bool(np.any(row_base_vals < 0)):
            raise _Decline
        if bool(np.all(row_base_vals + rows <= row_bound)):
            row_bound = None
    if col_bound is not None:
        if rows == 1 or bool(np.any(col_base_vals < 0)):
            raise _Decline
        if bool(np.all(col_base_vals + length <= col_bound)):
            col_bound = None

    # Widest aligned fill width in (16, 8, 4, itemsize) bytes: 16B packets when
    # aligned, narrower coalesced packets or scalar loads when a 2D+ box's row
    # stride or masked extent is not 16B-aligned.  A single-row box (rows == 1)
    # stages only with full 16B unmasked packets (preserving MobileViT-style
    # 1-row relabeled copies while never staging 0D scalars or 1D vectors).
    starts = (lo + grid.combination(symbols)) * itemsize
    fill_candidates: list[int] = [PACKET_BYTES]
    if rows > 1:
        for b in (8, 4, itemsize):
            if b >= itemsize and b % itemsize == 0 and b not in fill_candidates:
                fill_candidates.append(b)
    if store_mode:
        # Staging a transposed store adds an SMEM allocation, CTA barrier, and
        # SMEM round-trip; only >= 8-byte coalesced flushes recover that cost
        # (4-byte or scalar flushes on narrow/odd channels such as C=58 bf16 or
        # C=49 fp32/bf16 are slower than writing directly).
        fill_candidates = [b for b in fill_candidates if b >= 8]
    fill_bytes: int | None = None
    for cand in fill_candidates:
        w = cand // itemsize
        if w > 1 and cand not in MASKED_PACKET_LOAD_HELPERS:
            continue
        if (
            (length * itemsize) % cand
            or (rows > 1 and (stride * itemsize) % cand)
            or bool(np.any(starts % cand))
        ):
            continue
        if col_bound is not None and (col_bound % w or bool(np.any(col_base_vals % w))):
            continue
        fill_bytes = cand
        break
    if fill_bytes is None:
        raise _Decline

    width = fill_bytes // itemsize
    smem_stride = length
    if width == 1 and (length * itemsize) % _BANK_BYTES == 0:
        pad = _BANK_BYTES // itemsize if itemsize < _BANK_BYTES else 1
        if rows * (length + pad) * itemsize <= smem_budget:
            smem_stride = length + pad
    if rows * smem_stride * itemsize > smem_budget:
        raise _Decline

    # The thread axis order: the one whose warps' unstaged global accesses
    # touch the fewest 128-byte lines (the order as generated wins ties).
    # For staged loads, the unstaged global accesses are the stores; for staged
    # stores, the unstaged global accesses are the loads.  Masked stores inform
    # layout selection on masked 2D+ boxes where every store is under the tile
    # mask.
    observed_stores = (
        [*interpreter.stores, *interpreter.masked_stores]
        if (rows > 1 and any(load.mask is not None for load in loads))
        else interpreter.stores
    )
    order_accesses: Sequence[_Store] = (
        [*interpreter.observed_loads, *observed_stores]
        if (store_mode and interpreter.observed_loads)
        else observed_stores
    )
    if fixed_axis_order is not None:
        best_order = fixed_axis_order
    else:
        dims = thread_block_dims
        axes = [axis for axis in range(3) if dims[axis] > 1]
        orders = [tuple(range(3))]
        if _thread_index_subscripted_only(body):
            orders += [
                tuple(order) + tuple(a for a in range(3) if a not in order)
                for order in itertools.permutations(axes)
            ]
        best_order = orders[0]
        best_lines = None
        for order in orders:
            warps = _linear_ids(interpreter, order) // _WARP
            lines = _store_lines(order_accesses, warps, shape)
            if best_lines is None or lines < best_lines:
                best_order, best_lines = order, lines
    linear = _linear_ids(interpreter, best_order)
    warps = linear // _WARP
    if store_mode:
        # Only stage a scalar store when it is genuinely transposed (uncoalesced)
        # under ``best_order``: skip stores whose fastest thread axis and inner
        # consecutive lane both stay within a single row (already contiguous in
        # global memory, e.g. a scalar int32 copy beside a staged load).
        fastest_dim = next((a for a in best_order if thread_block_dims[a] > 1), None)
        thread_same_row = fastest_dim is None or all(
            int(np.ptp(r, axis=2 - fastest_dim).max()) == 0 for r in image_rows
        )
        inner_same_row = len(image_rows) == 1 or np.array_equal(
            image_rows[0], image_rows[1]
        )
        if thread_same_row and inner_same_row:
            raise _Decline

    # A thread's reads as whole packets of the image, where the proof finds
    # them.  They and the scalar reads swizzle by XOR, over a power of two of
    # chunks.
    chunks = length // width
    swizzles = chunks & (chunks - 1) == 0
    read_strip = matrix_read = None
    if matrix_transpose and loop_info is None and swizzles:
        if fill_bytes == PACKET_BYTES:
            read_strip = _read_strip(
                body,
                sites,
                loads,
                constexpr_values,
                linear,
                rows,
                length,
                image_rows,
                image_cols,
                width,
            )
        if read_strip is None and fill_bytes >= 8:
            matrix_read = _matrix_read(
                body,
                sites,
                loads,
                linear,
                rows,
                length,
                image_rows,
                image_cols,
                constexpr_values,
            )

    # The swizzle: the shift whose reads take the fewest wavefronts (vector
    # fills use XOR swizzling over power-of-two chunk counts; scalar fills use
    # padded row strides above).  The score is that of scalar reads: a strip
    # takes its own shift below and a matrix read the one of ``_emit``.
    candidates: list[int | None] = [None]
    if width > 1 and chunks > 1 and swizzles and not (read_strip or matrix_read):
        candidates += list(range(max(1, rows).bit_length()))

    def image(r: np.ndarray, c: np.ndarray, shift: int | None) -> np.ndarray:
        if width == 1:
            return (r * smem_stride + c) * itemsize
        chunk = c // width
        if shift is not None:
            chunk = chunk ^ ((r >> shift) & (chunks - 1))
        return (r * smem_stride + chunk * width + c % width) * itemsize

    # No swizzle where it ties with the best (no XOR per load); among shifts
    # that tie, the largest: its swizzle changes least along a
    # thread's own run of rows (a lane loop over 8 consecutive rows keeps one
    # chunk under a shift of 3, two under a shift of 2), so fewer addresses
    # are computed per load (35b8's copy: 5.4 us under the larger of two
    # tied shifts, 6.2 us under the smaller).
    fronts = {
        shift: _wavefronts(
            [image(r, c, shift) for r, c in zip(image_rows, image_cols, strict=True)],
            warps,
        )
        for shift in candidates
    }
    fewest = min(fronts.values())
    tied = [shift for shift in candidates if fronts[shift] == fewest]
    best_shift = None if None in tied else max(cast("list[int]", tied))
    if read_strip is not None:
        # A 128-byte shared transaction now reads eight whole packets,
        # not 32 scalars. For four packets per row, r*4 + (c ^ (r//2))
        # visits all eight banks of packets in each group of eight rows.
        packets = _BANKS * _BANK_BYTES // fill_bytes
        best_shift = max(0, packets.bit_length() - chunks.bit_length())
    swizzle_coordinate = None
    if best_shift is not None and read_strip is None:
        # With 8 aligned rows per thread, bits 3-5 of each row are the
        # same. If the swizzle uses just those bits, compute the XOR
        # mask once from the thread coordinate, outside the lane loop.
        mask = chunks - 1
        values = [(r >> best_shift) & mask for r in image_rows]
        if all(np.array_equal(value, values[0]) for value in values[1:]):
            for axis in range(3):
                if thread_block_dims[axis] <= 1:
                    continue
                coordinate = np.broadcast_to(interpreter.thread_index[axis], shape)
                found = next(
                    (
                        shift
                        for shift in range(max(1, thread_block_dims[axis]).bit_length())
                        if np.array_equal((coordinate >> shift) & mask, values[0])
                    ),
                    None,
                )
                if found is not None:
                    swizzle_coordinate = (axis, found)
                    break

    cta_radices, cta_order = _cta_order(
        interpreter, cta_grid, block_grid_dims, order_accesses
    )

    staged = {id(site) for site in sites}
    site_positions = [
        position
        for position, statement in enumerate(target_body)
        if any(id(node) in staged for node in ast.walk(statement))
    ]
    first_site = min(site_positions)
    last_site = max(site_positions)
    used = {name for name, _ in symbols}
    used.update(name for name, _ in row_symbols)
    used.update(name for name, _ in col_symbols)
    if any(
        name in interpreter.rebound or interpreter.symbols[name].position >= first_site
        for name in used
    ):
        raise _Decline
    max_sym_pos = max((interpreter.symbols[name].position for name in used), default=-1)
    return _Plan(
        sites=tuple(sites),
        symbols=symbols,
        lo=lo,
        rows=rows,
        length=length,
        stride=stride,
        row_symbols=row_symbols,
        row_lo=row_lo,
        col_symbols=col_symbols,
        col_lo=col_lo,
        site_roles=site_roles,
        fill_bytes=fill_bytes,
        smem_stride=smem_stride,
        row_bound=row_bound,
        col_bound=col_bound,
        swizzle=best_shift,
        swizzle_coordinate=swizzle_coordinate,
        axis_order=best_order,
        first_site=first_site,
        last_site=last_site,
        max_symbol_position=max_sym_pos,
        loop_index=loop_index,
        cta_radices=cta_radices,
        cta_order=cta_order,
        read_strip=read_strip,
        matrix_read=matrix_read,
    )


def _cta_order(
    interpreter: _LoadInterpreter,
    grid: _Grid,
    block_grid_dims: tuple[int, int, int],
    stores: Sequence[_Store] | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The block index's digits and the order to run them in: the digits
    are the CTA-uniform symbols the kernel computes from the block index
    alone, when the index is their mixed-radix number (``bid = d0 + n0 * (d1
    + n1 * d2)``, the flat grid's form); the order puts the digit along which
    the stores' addresses move least first, so consecutive CTAs write
    neighbouring memory.  ``((), ())`` when the grid is not one-dimensional,
    the digits are not found, or the order is the kernel's."""
    active_stores = interpreter.stores if stores is None else stores
    total = int(np.prod(block_grid_dims))
    if block_grid_dims[1] != 1 or block_grid_dims[2] != 1 or not active_stores:
        return (), ()
    names = [
        name
        for name, symbol in interpreter.symbols.items()
        if any(
            _index_axis(node, "cute.arch.block_idx") is not None
            for node in ast.walk(symbol.definition)
        )
        and all(not value.symbols for value in symbol.inputs.values())
    ]
    if not 1 < len(names) <= 3:
        return (), ()
    try:
        values = {name: grid.symbol(name).reshape(-1) for name in names}
    except _Decline:
        return (), ()
    bid = np.arange(total, dtype=np.int64)
    digits: list[str] | None = None
    radices: list[int] = []
    for candidate in itertools.permutations(names):
        sizes = [int(values[name].max()) + 1 for name in candidate]
        composed = np.zeros(total, dtype=np.int64)
        scale = 1
        for name, size in zip(candidate, sizes, strict=True):
            composed = composed + values[name] * scale
            scale *= size
        if scale == total and np.array_equal(composed, bid):
            digits, radices = list(candidate), sizes
            break
    if digits is None:
        return (), ()
    # The address step per digit of the first store's base (its symbols'
    # value at each CTA): the base must be linear in the digits.
    store = active_stores[0]
    base = grid.combination(store.offset.symbols).reshape(-1)
    steps: list[int] = []
    origin = int(base[0])
    scale = 1
    for size in radices:
        steps.append(int(base[scale]) - origin if size > 1 else 0)
        scale *= size
    predicted = np.full(total, origin, dtype=np.int64)
    for name, step in zip(digits, steps, strict=True):
        predicted = predicted + values[name] * step
    if not np.array_equal(predicted, base):
        return (), ()
    order = tuple(
        sorted(
            range(len(digits)),
            key=lambda k: (abs(steps[k]) if radices[k] > 1 else 0, k),
        )
    )
    if order == tuple(range(len(digits))):
        return (), ()
    return tuple(radices), order


class _Relabel(ast.NodeTransformer):
    """``CALL()[k]`` as the name ``coordinates[k]``: ``cute.arch.thread_idx``'s
    coordinate ``k`` of the hardware linear thread id under the plan's order,
    or ``cute.arch.block_idx()[0]`` as the reordered block index."""

    def __init__(self, call: str, coordinates: Mapping[int, str]) -> None:
        self.call = call
        self.coordinates = coordinates

    def body(self, body: list[ast.stmt]) -> None:
        body[:] = [cast("ast.stmt", self.visit(statement)) for statement in body]

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if (
            isinstance(node.value, ast.Call)
            and call_path_str(node.value.func) == self.call
            and isinstance(node.slice, ast.Constant)
            and node.slice.value in self.coordinates
        ):
            return ast.Name(id=self.coordinates[node.slice.value], ctx=ast.Load())
        return self.generic_visit(node)


def stage_cta_loads(
    body: list[ast.stmt],
    *,
    tensors: Mapping[str, torch.Tensor],
    parameters: Collection[str],
    base_aligned: Callable[[torch.Tensor], bool],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    constexpr_values: Mapping[str, int],
    thread_block_dims: tuple[int, int, int] | None,
    block_grid_dims: tuple[int, int, int] | None,
    index_type: str,
    dtype_str: Callable[[torch.dtype], str],
    smem_budget: int,
    new_var: Callable[[str], str],
    packet_policies: Mapping[str, CachePolicy | None],
    matrix_transpose: bool = False,
) -> bool:
    """Stage the loads (and any eligible uncoalesced scalar stores) of one or
    more tensors of the kernel ``body`` (in place) when the proofs of the
    module docstring hold; False, with ``body`` as it was, when neither loads
    nor stores are staged.  The arguments are ``stage_cta_stores``'s;
    ``packet_policies``, the kernel's ``element_packet_policies`` under the
    names of ``tensors``: the image's packet fills take the hint the loads they
    replace name (``element_packet_policy``); and ``matrix_transpose``
    (``cute_matrix_transpose``), which changes the fp16 and bf16 images alone:
    one of any other dtype is what it is without the option."""
    # The proofs walk every thread of an exact launch and every CTA of a
    # bounded grid.
    if thread_block_dims is None or block_grid_dims is None:
        return False
    if not grid_admitted(int(np.prod(block_grid_dims))):
        return False
    try:
        (
            loads,
            scalar_stores,
            terms,
            site_tests,
            stores,
            load_assigns,
            read_tensors,
            written,
        ) = _sites(body, tensors, proven_tensor_stride_values)
    except _Decline:
        return False
    packets = lane_pair_packets(body, parameters)
    plans: list[tuple[str, _Plan]] = []
    lead_loop_info: tuple[int, ast.For, str, int] | None = None
    remaining_smem = smem_budget
    for tensor, sites in loads.items():
        dtype = tensors[tensor].dtype
        if (
            tensor in written
            or dtype not in _CUTE_VECTOR_UNROLL_CARRIER
            or not base_aligned(tensors[tensor])
            or any(
                frozenset((tensor, other)) not in proven_disjoint_tensor_pairs
                for other in written
            )
            or not _effects_allow(body, tensor, sites, stores, tensors, packets)
        ):
            continue
        plan: _Plan | None = None
        matched_loop_info: tuple[int, ast.For, str, int] | None = None
        candidates: list[tuple[int, ast.For, str, int] | None] = [None]
        loop_info = _outer_batch_loop(body, sites, constexpr_values)
        if loop_info is not None:
            candidates.append(loop_info)
        for cand_loop in candidates:
            try:
                plan = _prove(
                    body,
                    tensor=tensor,
                    sites=sites,
                    terms=terms,
                    site_tests=site_tests,
                    stores=stores,
                    itemsize=dtype.itemsize,
                    strides=proven_tensor_stride_values,
                    constexpr_values=constexpr_values,
                    thread_block_dims=thread_block_dims,
                    block_grid_dims=block_grid_dims,
                    smem_budget=remaining_smem,
                    loop_info=cand_loop,
                    matrix_transpose=matrix_transpose
                    and dtype in (torch.float16, torch.bfloat16),
                )
                matched_loop_info = cand_loop
                break
            except _Decline:
                continue
        if plan is None:
            continue
        # Only stage secondary tensors when they share the same staging scope,
        # agree on thread/CTA layout, and have all their symbols defined before
        # the earliest fill insertion point.
        if plans and (
            plan.rows == 1
            or plan.loop_index != plans[0][1].loop_index
            or plan.axis_order != plans[0][1].axis_order
            or plan.cta_order != plans[0][1].cta_order
        ):
            continue
        insert_pos = min(
            [plan.first_site, *(existing.first_site for _, existing in plans)]
        )
        if plan.max_symbol_position >= insert_pos or any(
            existing.max_symbol_position >= insert_pos for _, existing in plans
        ):
            continue
        image_bytes = plan.rows * plan.smem_stride * dtype.itemsize
        remaining_smem -= (image_bytes + 15) & ~15
        if not plans:
            lead_loop_info = matched_loop_info
        plans.append((tensor, plan))

    # Also stage transposed 2D+ scalar stores (e.g. a channels-last output
    # written beside a contiguous output in the same dual-layout kernel) into
    # shared memory and flush them with coalesced packets.
    store_plans: list[tuple[str, _Plan]] = []
    all_other_tensors = read_tensors | written
    for tensor, s_sites in scalar_stores.items():
        dtype = tensors[tensor].dtype
        if (
            dtype not in _CUTE_VECTOR_UNROLL_CARRIER
            or not base_aligned(tensors[tensor])
            or any(
                frozenset((tensor, other)) not in proven_disjoint_tensor_pairs
                for other in all_other_tensors
                if other != tensor
            )
            or not _effects_allow(
                body, tensor, s_sites, stores, tensors, packets, store_mode=True
            )
        ):
            continue
        splan: _Plan | None = None
        existing_plans = [*plans, *store_plans]
        if existing_plans:
            cand_loops: list[tuple[int, ast.For, str, int] | None] = [lead_loop_info]
            fixed_order: tuple[int, ...] | None = existing_plans[0][1].axis_order
        else:
            cand_loops = [None]
            s_loop_info = _outer_batch_loop(body, s_sites, constexpr_values)
            if s_loop_info is not None:
                cand_loops.append(s_loop_info)
            fixed_order = None
        matched_s_loop: tuple[int, ast.For, str, int] | None = None
        for cand_loop in cand_loops:
            try:
                splan = _prove(
                    body,
                    tensor=tensor,
                    sites=s_sites,
                    terms=terms,
                    site_tests=site_tests,
                    stores=stores,
                    itemsize=dtype.itemsize,
                    strides=proven_tensor_stride_values,
                    constexpr_values=constexpr_values,
                    thread_block_dims=thread_block_dims,
                    block_grid_dims=block_grid_dims,
                    smem_budget=remaining_smem,
                    loop_info=cand_loop,
                    store_mode=True,
                    fixed_axis_order=fixed_order,
                    load_calls=load_assigns,
                )
                matched_s_loop = cand_loop
                break
            except _Decline:
                continue
        if splan is None:
            continue
        if existing_plans and (
            splan.loop_index != existing_plans[0][1].loop_index
            or splan.axis_order != existing_plans[0][1].axis_order
        ):
            continue
        insert_pos = min(
            [splan.first_site, *(existing.first_site for _, existing in existing_plans)]
        )
        if splan.max_symbol_position >= insert_pos or any(
            existing.max_symbol_position >= insert_pos for _, existing in existing_plans
        ):
            continue
        image_bytes = splan.rows * splan.smem_stride * dtype.itemsize
        remaining_smem -= (image_bytes + 15) & ~15
        if not existing_plans:
            lead_loop_info = matched_s_loop
        store_plans.append((tensor, splan))

    if not plans and not store_plans:
        return False
    _emit(
        body,
        plans,
        store_plans=store_plans,
        tensors=tensors,
        terms=terms,
        strides=proven_tensor_stride_values,
        thread_block_dims=thread_block_dims,
        index_type=index_type,
        dtype_str=dtype_str,
        new_var=new_var,
        packet_policies=packet_policies,
    )
    return True


def _replace_load(site: ast.Assign | ast.Expr, value: str) -> None:
    """``name = value`` for ``name = load()``, and ``name = value if mask else
    fill`` for ``name = load() if mask else fill``: the mask stays."""
    assert isinstance(site, ast.Assign)
    expression = cast("ast.expr", expr_from_string(value))
    if isinstance(site.value, ast.IfExp):
        site.value.body = expression
    else:
        site.value = expression


def _emit(
    body: list[ast.stmt],
    plans: Sequence[tuple[str, _Plan]],
    *,
    store_plans: Sequence[tuple[str, _Plan]] = (),
    tensors: Mapping[str, torch.Tensor],
    terms: Mapping[int, tuple[tuple[ast.expr, int], ...]],
    strides: Mapping[tuple[str, int], int],
    thread_block_dims: tuple[int, int, int],
    index_type: str,
    dtype_str: Callable[[torch.dtype], str],
    new_var: Callable[[str], str],
    packet_policies: Mapping[str, CachePolicy | None],
) -> None:
    lead = plans[0][1] if plans else store_plans[0][1]
    dims = thread_block_dims
    threads = int(np.prod(dims))
    tid = new_var("_cta_image_thread")
    hardware = " + ".join(
        f"cutlass.Int32(cute.arch.thread_idx()[{axis}]) * {scale}"
        for axis, scale in enumerate((1, dims[0], dims[0] * dims[1]))
        if dims[axis] > 1
    )
    # The thread id and the relabeled coordinates read nothing but the
    # thread index: they open the body, ahead of any statement that reads a
    # coordinate; the image's bases read the symbols, defined before the
    # first staged access.
    head = [f"{tid} = {hardware or 'cutlass.Int32(0)'}"]
    relabeled = lead.axis_order != tuple(range(3))
    coordinates: dict[int, str] = {}
    if relabeled:
        scale = 1
        for axis in lead.axis_order:
            if dims[axis] <= 1:
                continue
            name = new_var(f"_cta_thread_{axis}")
            coordinates[axis] = name
            head.append(f"{name} = ({tid} // {scale}) % {dims[axis]}")
            scale *= dims[axis]

    insert_at = min(plan.first_site for _, plan in (*plans, *store_plans))
    pre_loop_statements: list[ast.stmt] = []
    statements: list[ast.stmt] = []
    after_barrier: list[ast.stmt] = []
    for tensor, plan in plans:
        dtype = tensors[tensor].dtype
        policy = element_packet_policy(packet_policies, tensor)
        stage = new_var("_cta_image")
        base = new_var("_cta_image_base")
        row_base = new_var("_cta_image_row")
        col_base = new_var("_cta_image_col")
        width = plan.fill_bytes // dtype.itemsize
        chunks = plan.length // width
        log_width = width.bit_length() - 1
        carrier = _CUTE_VECTOR_UNROLL_CARRIER[dtype]
        swizzle_name = (
            new_var("_cta_image_swizzle") if plan.swizzle_coordinate else None
        )

        def swizzled(
            row: str,
            chunk: str,
            *,
            _plan: _Plan = plan,
            _chunks: int = chunks,
            _swizzle_name: str | None = swizzle_name,
            _width: int = width,
            per_thread: bool = False,
        ) -> str:
            if _plan.matrix_read is not None:
                # Swizzle in whole m8n8 rows (8 halfwords): both halves
                # of a 16-byte matrix row must remain adjacent even if
                # the aligned fill took two 8-byte global loads.
                groups = _plan.length // 8
                bits = f"((({row}) // {_plan.rows // 4}) + (({row}) & 1) * 4)"
                return f"(({chunk}) ^ (({bits} & {groups - 1}) * {8 // _width}))"
            if _plan.swizzle is None:
                return chunk
            if per_thread and _swizzle_name is not None:
                return f"(({chunk}) ^ {_swizzle_name})"
            return f"(({chunk}) ^ ((({row}) >> {_plan.swizzle}) & {_chunks - 1}))"

        # With a strip per thread the original lane loop reads e.g.
        #     packet = cute.arch.load(image + ..., vector8)
        #     for i in cutlass.range_constexpr(8):
        #         v = cutlass.Uint16(packet[i]).bitcast(cutlass.BFloat16)
        # in place of eight (image + ...).load() calls. The original mask
        # still selects the fill, and all threads reach the same barrier.
        for site in plan.sites:
            if plan.matrix_read is not None:
                lane = plan.matrix_read.lane
                count = plan.matrix_read.count
                outer = plan.matrix_read.outer
                index = "0"
                if outer is not None:
                    assert isinstance(outer.target, ast.Name)
                    index = outer.target.id
                    outer.iter = ast.parse(
                        f"cutlass.range_constexpr({count})", mode="eval"
                    ).body
                regs = new_var("_cta_matrix")
                # All 32 lanes issue the same unpredicated instruction. The
                # original `v = load if mask else fill` becomes `v = word
                # if mask else fill`, not a predicated ldmatrix.
                vector = plan.rows // 4
                groups = vector // 8
                after_barrier.append(statement_from_string(f"{regs} = []"))
                for i in range(count * groups):
                    row = f"(({tid} // 2 % 4) * {vector} + ({tid} // 8 % 4) * 2 + {tid} % 2 + {i % groups * 8})"
                    chunk = f"({tid} // 32 * {8 // width} + {i // groups * chunks // count})"
                    address = (
                        f"{row} * {plan.smem_stride} + {swizzled(row, chunk)} * {width}"
                    )
                    after_barrier.append(
                        statement_from_string(
                            f"{regs}.append(_cute_ldmatrix_x4_trans({stage} + ({address})))"
                        )
                    )
                _replace_load(
                    site,
                    f"cutlass.Uint16(cutlass.Uint32({regs}[{index} * {groups} + {lane} // 8]"
                    f"[{lane} % 8 // 2]) >> "
                    f"(({lane} % 2) * 16)).bitcast({dtype_str(dtype)})",
                )
                continue
            if plan.read_strip is not None:
                loop, lane, count = plan.read_strip
                strip = new_var("_cta_strip")
                after_barrier.append(statement_from_string(f"{strip} = []"))
                row = f"({tid} % {plan.rows})"
                for i in range(count // width):
                    chunk = f"({tid} // {plan.rows} * {count // width} + {i})"
                    address = (
                        f"{row} * {plan.smem_stride} + {swizzled(row, chunk)} * {width}"
                    )
                    after_barrier.append(
                        statement_from_string(
                            f"{strip}.append(cute.arch.load({stage} + ({address}), "
                            f"ir.VectorType.get([{width}], {carrier}.mlir_type)))"
                        )
                    )
                loop.iter = ast.parse(
                    f"cutlass.range_constexpr({count})", mode="eval"
                ).body
                _replace_load(
                    site,
                    f"{carrier}({strip}[{lane} // {width}][{lane} % {width}])"
                    f".bitcast({dtype_str(dtype)})",
                )
                continue
            row_terms: list[str] = []
            col_terms: list[str] = []
            for (index, term_stride), role in zip(
                terms[id(site)], plan.site_roles[id(site)], strict=True
            ):
                if role == "batch":
                    continue
                source = ast.unparse(_with_static_strides(index, strides))
                if role == "row":
                    factor = term_stride // plan.stride
                    row_terms.append(
                        f"({source}) * {factor}" if factor != 1 else f"({source})"
                    )
                else:
                    col_terms.append(
                        f"({source}) * {term_stride}"
                        if term_stride != 1
                        else f"({source})"
                    )
            row = f"(({' + '.join(row_terms) or '0'}) - {row_base})"
            col = f"(({' + '.join(col_terms) or '0'}) - {col_base})"
            if width == 1:
                index_expr = f"{row} * {plan.smem_stride} + {col}"
            else:
                index_expr = (
                    f"{row} * {plan.smem_stride} + "
                    f"{swizzled(row, f'({col} >> {log_width})', per_thread=True)} * {width} + "
                    f"({col} & {width - 1})"
                )
            _replace_load(site, f"({stage} + ({index_expr})).load()")

        alloc_lines = [
            (
                f"{stage} = cute.arch.alloc_smem({dtype_str(dtype)}, "
                f"{plan.rows * plan.smem_stride}, alignment={PACKET_BYTES})"
            ),
        ]
        setup = [
            f"{base} = {_combination_source(plan.symbols, index_type, plan.lo)}",
            f"{row_base} = {_combination_source(plan.row_symbols, index_type, plan.row_lo)}",
            f"{col_base} = {_combination_source(plan.col_symbols, index_type, plan.col_lo)}",
        ]
        if swizzle_name is not None:
            assert plan.swizzle_coordinate is not None
            axis, shift = plan.swizzle_coordinate
            coordinate = coordinates.get(
                axis, f"cutlass.Int32(cute.arch.thread_idx()[{axis}])"
            )
            swizzle_line = f"{swizzle_name} = ({coordinate} >> {shift}) & {chunks - 1}"
            if lead.loop_index is not None:
                alloc_lines.append(swizzle_line)
            else:
                setup.append(swizzle_line)
        if lead.loop_index is not None:
            pre_loop_statements.extend(
                statement_from_string(line) for line in alloc_lines
            )
            statements.extend(statement_from_string(line) for line in setup)
        else:
            statements.extend(
                statement_from_string(line) for line in [*alloc_lines, *setup]
            )

        packets = plan.rows * chunks
        log_chunks = chunks.bit_length() - 1 if chunks & (chunks - 1) == 0 else None
        is_masked = plan.row_bound is not None or plan.col_bound is not None
        # Batch packet loads ahead of their SMEM stores (up to _BATCH_LOAD_BYTES
        # = 64 bytes = 16 registers in flight per wave) for masked, multi-tensor,
        # and batch-loop vector fills so global loads overlap without hurting
        # occupancy.  Unmasked single-tensor non-loop fills keep their existing
        # round-by-round emission order.
        batch_loads = width > 1 and (
            is_masked or len(plans) > 1 or lead.loop_index is not None
        )
        pending_stores: list[ast.stmt] = []
        in_flight_bytes = 0
        for first in range(0, packets, threads):
            row_of = (
                f"(({tid} + {first}) >> {log_chunks})"
                if log_chunks is not None
                else f"(({tid} + {first}) // {chunks})"
            )
            chunk_of = (
                f"(({tid} + {first}) & {chunks - 1})"
                if log_chunks is not None
                else f"(({tid} + {first}) % {chunks})"
            )
            ptr_src = (
                f"{tensor}.iterator + ({base} + "
                f"{index_type}({row_of} * {plan.stride} + {chunk_of} * {width}))"
                if width > 1
                else f"{tensor}.iterator + ({base} + "
                f"{index_type}({row_of} * {plan.stride} + {chunk_of}))"
            )
            pred_parts: list[str] = []
            if plan.row_bound is not None:
                pred_parts.append(f"(({row_base} + {row_of}) < {plan.row_bound})")
            if plan.col_bound is not None:
                col_off = f"{chunk_of} * {width}" if width > 1 else chunk_of
                pred_parts.append(f"(({col_base} + {col_off}) < {plan.col_bound})")
            pred_src = " and ".join(pred_parts)

            if width > 1:
                packet = new_var("_cta_image_packet")
                if is_masked:
                    load = render_masked_packet_load(
                        MASKED_PACKET_LOAD_HELPERS[plan.fill_bytes],
                        ptr_src,
                        pred_src,
                        width,
                        carrier,
                        policy.masked_priority,
                    )
                else:
                    load = render_packet_load(
                        ptr_src,
                        width,
                        carrier,
                        helper=policy.vector_helper(plan.fill_bytes),
                        kwargs=policy.load_kwargs,
                    )
                load_stmt = statement_from_string(f"{packet} = {load}")
                store_stmt = statement_from_string(
                    f"cute.arch.store({stage} + ({row_of} * {plan.smem_stride} + "
                    f"{swizzled(row_of, chunk_of)} * {width}), {packet})"
                )
                if first + threads > packets:
                    if pending_stores:
                        statements.extend(pending_stores)
                        pending_stores.clear()
                        in_flight_bytes = 0
                    statements.append(
                        _if(
                            f"({tid} + {first}) < {packets}",
                            [load_stmt, store_stmt],
                            [],
                        )
                    )
                elif batch_loads:
                    statements.append(load_stmt)
                    pending_stores.append(store_stmt)
                    in_flight_bytes += plan.fill_bytes
                    if in_flight_bytes >= _BATCH_LOAD_BYTES:
                        statements.extend(pending_stores)
                        pending_stores.clear()
                        in_flight_bytes = 0
                else:
                    statements.extend([load_stmt, store_stmt])
            else:
                smem_ptr = f"{stage} + ({row_of} * {plan.smem_stride} + {chunk_of})"
                store_stmt = statement_from_string(
                    f"({smem_ptr}).store(({ptr_src}).load())"
                )
                moves: list[ast.stmt] = (
                    [_if(pred_src, [store_stmt], [])] if is_masked else [store_stmt]
                )
                if first + threads > packets:
                    statements.append(_if(f"({tid} + {first}) < {packets}", moves, []))
                else:
                    statements.extend(moves)
        if pending_stores:
            statements.extend(pending_stores)

    if plans:
        statements.append(statement_from_string("cute.arch.sync_threads()"))
        statements.extend(after_barrier)

    flush_statements: list[ast.stmt] = []
    if store_plans:
        flush_statements.append(statement_from_string("cute.arch.sync_threads()"))
    for tensor, plan in store_plans:
        dtype = tensors[tensor].dtype
        stage = new_var("_cta_store")
        base = new_var("_cta_store_base")
        row_base = new_var("_cta_store_row")
        col_base = new_var("_cta_store_col")
        width = plan.fill_bytes // dtype.itemsize
        chunks = plan.length // width
        log_width = width.bit_length() - 1
        carrier = _CUTE_VECTOR_UNROLL_CARRIER[dtype]
        swizzle_name = (
            new_var("_cta_store_swizzle") if plan.swizzle_coordinate else None
        )

        def store_swizzled(
            row: str,
            chunk: str,
            *,
            _plan: _Plan = plan,
            _chunks: int = chunks,
            _swizzle_name: str | None = swizzle_name,
            per_thread: bool = False,
        ) -> str:
            if _plan.swizzle is None:
                return chunk
            if per_thread and _swizzle_name is not None:
                return f"(({chunk}) ^ {_swizzle_name})"
            return f"(({chunk}) ^ ((({row}) >> {_plan.swizzle}) & {_chunks - 1}))"

        # Redirect each staged scalar store to write into the SMEM image.
        for site in plan.sites:
            assert isinstance(site, ast.Expr)
            assert isinstance(site.value, ast.Call)
            assert isinstance(site.value.func, ast.Attribute)
            row_terms: list[str] = []
            col_terms: list[str] = []
            for (index, term_stride), role in zip(
                terms[id(site)], plan.site_roles[id(site)], strict=True
            ):
                if role == "batch":
                    continue
                source = ast.unparse(_with_static_strides(index, strides))
                if role == "row":
                    factor = term_stride // plan.stride
                    row_terms.append(
                        f"({source}) * {factor}" if factor != 1 else f"({source})"
                    )
                else:
                    col_terms.append(
                        f"({source}) * {term_stride}"
                        if term_stride != 1
                        else f"({source})"
                    )
            row = f"(({' + '.join(row_terms) or '0'}) - {row_base})"
            col = f"(({' + '.join(col_terms) or '0'}) - {col_base})"
            if width == 1:
                index_expr = f"{row} * {plan.smem_stride} + {col}"
            else:
                index_expr = (
                    f"{row} * {plan.smem_stride} + "
                    f"{store_swizzled(row, f'({col} >> {log_width})', per_thread=True)} * {width} + "
                    f"({col} & {width - 1})"
                )
            site.value.func.value = cast(
                "ast.expr",
                cast(
                    "ast.Expr",
                    statement_from_string(f"{stage} + ({index_expr})"),
                ).value,
            )

        alloc_lines = [
            (
                f"{stage} = cute.arch.alloc_smem({dtype_str(dtype)}, "
                f"{plan.rows * plan.smem_stride}, alignment={PACKET_BYTES})"
            ),
        ]
        setup = [
            f"{base} = {_combination_source(plan.symbols, index_type, plan.lo)}",
            f"{row_base} = {_combination_source(plan.row_symbols, index_type, plan.row_lo)}",
            f"{col_base} = {_combination_source(plan.col_symbols, index_type, plan.col_lo)}",
        ]
        if swizzle_name is not None:
            assert plan.swizzle_coordinate is not None
            axis, shift = plan.swizzle_coordinate
            coordinate = coordinates.get(
                axis, f"cutlass.Int32(cute.arch.thread_idx()[{axis}])"
            )
            swizzle_line = f"{swizzle_name} = ({coordinate} >> {shift}) & {chunks - 1}"
            if lead.loop_index is not None:
                alloc_lines.append(swizzle_line)
            else:
                setup.append(swizzle_line)
        if lead.loop_index is not None:
            pre_loop_statements.extend(
                statement_from_string(line) for line in alloc_lines
            )
            statements.extend(statement_from_string(line) for line in setup)
        else:
            statements.extend(
                statement_from_string(line) for line in [*alloc_lines, *setup]
            )

        packets = plan.rows * chunks
        log_chunks = chunks.bit_length() - 1 if chunks & (chunks - 1) == 0 else None
        is_masked = plan.row_bound is not None or plan.col_bound is not None
        vector = vector_type_source(width, carrier) if width > 1 else ""
        for first in range(0, packets, threads):
            row_of = (
                f"(({tid} + {first}) >> {log_chunks})"
                if log_chunks is not None
                else f"(({tid} + {first}) // {chunks})"
            )
            chunk_of = (
                f"(({tid} + {first}) & {chunks - 1})"
                if log_chunks is not None
                else f"(({tid} + {first}) % {chunks})"
            )
            ptr_src = (
                f"{tensor}.iterator + ({base} + "
                f"{index_type}({row_of} * {plan.stride} + {chunk_of} * {width}))"
                if width > 1
                else f"{tensor}.iterator + ({base} + "
                f"{index_type}({row_of} * {plan.stride} + {chunk_of}))"
            )
            pred_parts: list[str] = []
            if plan.row_bound is not None:
                pred_parts.append(f"(({row_base} + {row_of}) < {plan.row_bound})")
            if plan.col_bound is not None:
                col_off = f"{chunk_of} * {width}" if width > 1 else chunk_of
                pred_parts.append(f"(({col_base} + {col_off}) < {plan.col_bound})")
            pred_src = " and ".join(pred_parts)
            if width > 1:
                packet = new_var("_cta_store_packet")
                smem_ptr = (
                    f"{stage} + ({row_of} * {plan.smem_stride} + "
                    f"{store_swizzled(row_of, chunk_of)} * {width})"
                )
                moves: list[ast.stmt] = [
                    statement_from_string(
                        f"{packet} = cute.arch.load({smem_ptr}, {vector})"
                    ),
                    statement_from_string(f"cute.arch.store({ptr_src}, {packet})"),
                ]
            else:
                smem_ptr = f"{stage} + ({row_of} * {plan.smem_stride} + {chunk_of})"
                moves = [
                    statement_from_string(f"({ptr_src}).store(({smem_ptr}).load())")
                ]
            if is_masked:
                moves = [_if(pred_src, moves, [])]
            if first + threads > packets:
                flush_statements.append(
                    _if(f"({tid} + {first}) < {packets}", moves, [])
                )
            else:
                flush_statements.extend(moves)

    if relabeled:
        _Relabel("cute.arch.thread_idx", coordinates).body(body)
    if lead.loop_index is not None:
        loop_stmt = body[lead.loop_index]
        assert isinstance(loop_stmt, ast.For)
        if store_plans:
            # Place the flush right after the last staged store statement (so
            # it runs before any trailing PDL dependent-launch release).
            # ``flush_statements`` opens with ``sync_threads()``; when staged
            # loads are present AND every staged load precedes that flush, that
            # leading barrier protects ``_cta_image`` from the next iteration's
            # refill and the next iteration's load-fill barrier separates this
            # flush from the next compute's ``_cta_store`` writes.  Otherwise
            # (store-only staging, or any staged load appearing after the last
            # staged store) keep a trailing ``sync_threads()`` at loop end.
            max_store_site = max(plan.last_site for _, plan in store_plans)
            flush_at = max_store_site + 1
            all_loads_before_flush = bool(plans) and all(
                plan.last_site <= max_store_site for _, plan in plans
            )
            loop_stmt.body[flush_at:flush_at] = flush_statements
            if not all_loads_before_flush:
                loop_stmt.body.append(statement_from_string("cute.arch.sync_threads()"))
        else:
            loop_stmt.body.append(statement_from_string("cute.arch.sync_threads()"))
        loop_stmt.body[insert_at:insert_at] = statements
        body[lead.loop_index : lead.loop_index] = pre_loop_statements
    else:
        if flush_statements:
            flush_at = max(plan.last_site for _, plan in store_plans) + 1
            body[flush_at:flush_at] = flush_statements
        body[insert_at:insert_at] = statements
    body[0:0] = [statement_from_string(line) for line in head]
    if lead.cta_order:
        _reorder_ctas(body, lead, new_var)


def transposed_load_sites(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether a graph loads a tensor of a dtype the image's fill moves in
    16-byte packets whose stride-1 dims a store of that graph does not share:
    the tiles on the dims of stride 1 of the load and of the store (size-1
    dims included, whose stride may be 1 or not) are not the same set, so no
    thread layout need make both sides packets and ``cute_staged_load`` is
    tunable.  Also matches non-reduction kernels where a gathered/windowed load
    has bare-tile subscripts that are a strict subset of a pure-tile store's
    tiles while the load's result spans all of that store's tiles (checked
    purely from the subscripts and result tile symbols, without reading strides
    or extents, so the offer stays invariant across all shapes including size-1
    dims).  Because this gathered branch checks no layout strides, it also
    offers ``cute_staged_load`` on non-transposing gathered pointwise kernels
    (such as embedding lookups); where the store is already coalesced,
    ``stage_cta_loads`` declines store-mode staging and leaves the code as it
    is.  For direct loads, a dim of size 1 changes neither set's meaning across
    shapes: a copy keeps equal sets at every shape, and a transposing kernel
    unequal ones unless every dim but one has size 1, so the search space stays
    the same for the shapes a kernel runs at.  Only static strides are read; a
    symbolic one is left alone (comparing it would add a guard)."""
    from ...language import memory_ops
    from .analysis.match_common import node_tensor
    from .flat_gather_lane import _block_id_of_size
    from .flat_gather_lane import _scalar
    from .indexing import _tile_index_block_id
    from .indexing import match_cute_flat_row_tile_index

    def unit_blocks(subscript: object, tensor: torch.Tensor) -> frozenset[int] | None:
        if not isinstance(subscript, (list, tuple)):
            return None
        if not all(type(value) is int for value in (*tensor.stride(), *tensor.size())):
            return None
        items = [item for item in subscript if item is not None]
        if tensor.ndim == 1 and len(items) == 1 and tensor.stride(0) == 1:
            flat_match = match_cute_flat_row_tile_index(env, items[0])
            if flat_match is not None:
                bid = _tile_index_block_id(env, flat_match[0])
                if bid is not None:
                    return frozenset({bid})
            return None
        if len(items) != tensor.ndim or tensor.ndim < 2:
            return None
        blocks = [_block_id_of_size(env, _scalar(item)) for item in items]
        if None in blocks or len(set(blocks)) != tensor.ndim:
            return None
        unit_dims = [dim for dim in range(tensor.ndim) if tensor.stride(dim) == 1]
        if not unit_dims:
            return None
        return frozenset(cast("int", blocks[dim]) for dim in unit_dims)

    def structural_blocks(
        subscript: object, tensor: torch.Tensor, *, gathered: bool
    ) -> frozenset[int] | None:
        """Purely structural (stride- and extent-free) tile block IDs of a
        rank >= 2 subscript: requires at least one non-tile dim and one bare
        tile dim when ``gathered=True``, or all bare distinct tile dims when
        ``gathered=False``."""
        if not isinstance(subscript, (list, tuple)) or tensor.ndim < 2:
            return None
        items = [item for item in subscript if item is not None]
        if len(items) != tensor.ndim:
            return None
        blocks = [_block_id_of_size(env, _scalar(item)) for item in items]
        if gathered:
            if None not in blocks:
                return None
            non_none = [b for b in blocks if b is not None]
            if not non_none or len(set(non_none)) != len(non_none):
                return None
            return frozenset(non_none)
        if None in blocks or len(set(blocks)) != tensor.ndim:
            return None
        return frozenset(cast("int", b) for b in blocks)

    def result_blocks(node: torch.fx.Node) -> frozenset[int]:
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor):
            return frozenset()
        syms = {
            s
            for d in val.shape
            if isinstance(d, torch.SymInt)
            for s in d._sympy_().free_symbols
        }
        return frozenset(
            block.block_id for block in env.block_sizes if block.symbol() in syms
        )

    for graph_info in device_ir.graphs:
        loads: set[frozenset[int]] = set()
        stores: set[frozenset[int]] = set()
        gathered_loads: set[tuple[frozenset[int], frozenset[int]]] = set()
        pure_stores: set[frozenset[int]] = set()
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or node.target not in (
                memory_ops.load,
                memory_ops.store,
            ):
                continue
            tensor = node_tensor(node.args[0])
            if tensor is None:
                continue
            if node.target is memory_ops.store:
                units = unit_blocks(node.args[1], tensor)
                if units is not None:
                    stores.add(units)
                s_blocks = structural_blocks(node.args[1], tensor, gathered=False)
                if s_blocks is not None:
                    pure_stores.add(s_blocks)
            elif tensor.dtype in _CUTE_VECTOR_UNROLL_CARRIER:
                units = unit_blocks(node.args[1], tensor)
                if units is not None:
                    loads.add(units)
                else:
                    g_blocks = structural_blocks(node.args[1], tensor, gathered=True)
                    if g_blocks is not None:
                        gathered_loads.add((g_blocks, result_blocks(node)))
        if any(load != store for load in loads for store in stores):
            return True
        if (
            not env.config_spec.reduction_loops
            and not env.config_spec.reduction_block_ids
            and any(
                load_tiles < store_blocks and store_blocks <= load_res_blocks
                for load_tiles, load_res_blocks in gathered_loads
                for store_blocks in pure_stores
            )
        ):
            return True
    return False


def _reorder_ctas(
    body: list[ast.stmt], plan: _Plan, new_var: Callable[[str], str]
) -> None:
    """Run the CTAs in ``plan.cta_order``: the hardware block index ``h`` is
    read as the mixed-radix number of the digits in that order, and the
    kernel's block index becomes the number of the same digits in its own
    order (a bijection of the grid: the CTAs share nothing)."""
    hardware = new_var("_cta_order_block")
    lines = [f"{hardware} = cutlass.Int32(cute.arch.block_idx()[0])"]
    digit_names = [
        new_var(f"_cta_order_digit_{k}") for k in range(len(plan.cta_radices))
    ]
    rest = hardware
    for position, k in enumerate(plan.cta_order):
        size = plan.cta_radices[k]
        if position == len(plan.cta_order) - 1:
            lines.append(f"{digit_names[k]} = {rest}")
        else:
            lines.append(f"{digit_names[k]} = {rest} % {size}")
            nxt = new_var("_cta_order_rest")
            lines.append(f"{nxt} = {rest} // {size}")
            rest = nxt
    composed = digit_names[-1]
    for k in range(len(plan.cta_radices) - 2, -1, -1):
        composed = f"({digit_names[k]} + {plan.cta_radices[k]} * {composed})"
    block = new_var("_cta_order_index")
    lines.append(f"{block} = {composed}")
    _Relabel("cute.arch.block_idx", {0: block}).body(body)
    body[0:0] = [statement_from_string(line) for line in lines]
