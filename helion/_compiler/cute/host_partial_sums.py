"""Sink a host sum over a kernel's partial rows into the kernel.

``partial = x.new_empty([blocks, n]); <device loops store partial[tile, :]>;
return partial.sum(0)`` launches ATen's reduce kernel after the Helion kernel:
one more launch, whose host path costs more than the sum itself when the
partial rows are few.  Under ``cute_host_paired_sum="epilogue"`` the kernel
computes the sum: every CTA publishes its stores and counts its arrival, and
the last CTAs to arrive sum the rows of each such tensor into a fresh output
(``partial_sum_runtime``).  The host statement then reads that output where
it called ``sum(0)``, and the partial rows, which the host no longer reads,
live in a workspace that is kept across calls when they are small
(``helion.runtime.cute.partial_sums``).

The original statements stay in the host code and run where the rewrite
would not be the program as written: one call a launch decides
(``partial_sum_state``), and under a Torch function or dispatch mode, a
replaced ``Tensor.sum``, ``Tensor.to`` or ``Tensor.new_empty``, or a tensor
of a subclass, the binding allocates its tensor and the statement calls
``sum(0)`` on it as before.  The kernel has written the rows either way.
The call is given every tensor that the rewrite leaves unread: the one whose
``new_empty`` a workspace stands for, and those whose metadata the skipped
expressions read (the factory's size, the dtype of a cast that the output
replaces).  Such an expression does nothing but read (``_metadata_reads``),
and the tensors are parameters that the body never binds again, so the one
call sees the objects that the statements would.

The value is the sum of the same rows in another order of the adds, so it
can differ from ATen's in the last bits: the rows of a column go to eight
interleaved accumulators in blocks of 64, each block's accumulators are
combined pairwise, and the block sums are summed the same way.  With the
4096 rows a sum takes at most (``_MAX_ROWS``), no value passes more than 22
adds; ATen's reduce kernel chains up to 64 a thread.  The value does not
depend on the order in which the CTAs finish.

A cast of the sum that keeps its dtype (``partial.sum(0).to(x.dtype)`` with
FP32 ``x``) returns its operand, so the output stands for the cast as well.

Admission.  A site is a call ``name.sum(0)``, typed a 2-D FP32 tensor of
static row length reduced to 1-D, in the value of a top-level ``target =
...`` or ``return ...`` statement after the last device loop (read through
the constexpr branches the specialization fixes).  ``name`` is bound once, by a
tensor factory (a fresh tensor that autograd does not track), and the host
reads it in the site alone, so the rows the kernel leaves are the rows the
call would sum and nothing else sees them.  On the device the tensor is a
plain argument that the kernel only loads and stores.  The kernel is one
launch whose every CTA reaches the end of the body (no early return, no grid
barrier), without a host wrapper plan and outside the launches that manage
their dependents themselves; the epilogue is the last statement of its body,
which ``check_kernel_keeps_partial_sums`` confirms on the finished kernel.
Its grid is a constant under the config, of at least one CTA and fewer than
``2**24`` (``check_partial_sum_grid``): a launch without CTAs would leave the
outputs unwritten, and the arrivals share their word with the marks of the
helpers that gave up waiting.

The two counters of the arrivals are the only state: zero between launches.
The host fetches them, the workspaces and a prototype of every output with
one call a launch (``helion.runtime.cute.partial_sums.partial_sum_state``).
"""

from __future__ import annotations

import ast
import dataclasses
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING
from typing import cast

import torch

from ... import exc
from ...language import memory_ops
from ...runtime.config import Config
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..ast_extension import statement_from_string
from ..device_function import TensorArg
from ..type_info import BlockSizeType
from ..type_info import LiteralType
from ..type_info import SymIntType
from ..type_info import TensorAttributeType
from ..type_info import TensorType
from ._ast_pass_utils import body_end_follows_all_tiles
from .host_sum_site import PAIRED_SUM_KEY
from .host_sum_site import bound_names
from .host_sum_site import fresh_temporary
from .host_sum_site import node_type
from .host_sum_site import prove_host_body
from .host_sum_site import sum_cast_value
from .host_zero_fills import HostFillElision
from .host_zero_fills import _assigns
from .host_zero_fills import walk_proven_fills
from .state import cute_codegen_state

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..compile_environment import CompileEnvironment
    from ..device_function import DeviceFunction
    from ..generate_ast import GenerateAST
    from ..host_function import HostFunction
    from ..source_location import SourceLocation

# The knob's fourth choice, beside the helper layouts of
# ``host_sum_site.PAIRED_SUM_CHOICES``.
EPILOGUE = "epilogue"
HELPER = "_cute_partial_sum_helper"
LAST_HELPER = "_cute_partial_sum_last"
DONE_HELPER = "_cute_partial_sum_done"
RELEASE_HELPER = "_cute_partial_sum_release"
VECTOR_HELPER = "_cute_partial_column_sum_vector"
SCALAR_HELPER = "_cute_partial_column_sum_scalar"
STATE_HELPER = "_cute_partial_sum_state"
EMPTY_LIKE_HELPER = "_cute_partial_sum_empty_like"
_HELPERS = (
    HELPER,
    LAST_HELPER,
    DONE_HELPER,
    RELEASE_HELPER,
    VECTOR_HELPER,
    SCALAR_HELPER,
    STATE_HELPER,
    EMPTY_LIKE_HELPER,
)
# The CTAs that sum the rows together, at most: the last arrivals of a
# launch, of which all but one wait for the others and hold a slot of the
# device meanwhile (``partial_sum_runtime``).
_MAX_HELPERS = 64
# The polls of the arrivals after which a waiting helper gives up its slot
# and leaves its sums to the last arrival: tens of milliseconds, far past
# the wait of a launch that has the device to itself, and the bound on what
# launches that hold one another's slots lose.
_WAIT_POLLS = 1 << 16
# The partial rows a workspace keeps across calls, at most: larger ones are
# allocated by the host statement as written.
_WORKSPACE_BYTES = 1 << 23
# The device helpers address elements with Int32 offsets, and step past the
# last column by up to a block's threads of vectors and a chunk a helper
# before they compare with it: the elements leave that much room below 2**31.
_MAX_ELEMENTS = 2**31 - 2**16
# The CTAs of a launch, at most: the arrivals count below bit 24 of their
# word, the helpers that gave up waiting above it (``partial_sum_runtime``).
_MAX_CTAS = 1 << 24
# The rows of one sum, at most: the device helpers sum blocks of 64 rows and
# then at most 64 block sums, eight interleaved accumulators each time, which
# keeps every value within 22 adds of the result.
_MAX_ROWS = 4096
_FACTORY_METHODS = frozenset({"new_empty", "new_zeros", "new_ones", "new_full"})
_FACTORY_FUNCTIONS = frozenset(
    {
        "empty",
        "zeros",
        "ones",
        "full",
        "empty_like",
        "zeros_like",
        "ones_like",
        "full_like",
    }
)


@dataclass(frozen=True)
class PartialSum:
    """One proven ``name.sum(0)``: the tensor and the names the device and
    host halves agree on."""

    source: str
    fake: torch.Tensor
    # The statement that binds ``source`` to a fresh tensor, and its place in
    # the folded host body.
    binding: SourceLocation
    binding_position: int
    # When a workspace can stand for that statement's result: the tensor
    # whose ``new_empty`` method it calls, then the tensors whose metadata
    # the call's arguments read (``_workspace_tensors``).
    workspace: tuple[str, ...] | None
    # When the sum is the operand of a cast that keeps its dtype, which the
    # output replaces with it: the tensors whose dtype the cast reads (none
    # for a dtype of ``torch``).
    cast: tuple[str, ...] | None
    # Host names, set once the device half is reserved: the kernel's output,
    # and the flag that says whether the launch's sums are the kernel's.
    output: str = ""
    kernel_sums: str = ""
    # The workspace that stands for the binding's tensor when the rows are
    # kept across calls (None at run time where the binding runs as written),
    # and for the first such binding the statement that fetches the state.
    rows: str = ""
    fetch: str = ""


@dataclass(frozen=True)
class PartialSumStatement:
    """A host statement and the proven sums in its value."""

    location: SourceLocation
    # The statement's unparsed text, as the proof read it.
    statement: str
    sums: tuple[PartialSum, ...]


@dataclass(frozen=True)
class PartialSumProof:
    statements: tuple[PartialSumStatement, ...]
    # The folded host body the proof read.
    body: Sequence[ast.AST]


def _summed_name(call: ast.AST) -> ast.Name | None:
    """The name ``x`` of a call ``x.sum(0)``: the syntax of a site, which the
    proof and the rewrite of the final host statements both go by."""
    if (
        isinstance(call, ast.Call)
        and not call.keywords
        and len(call.args) == 1
        and isinstance(call.args[0], ast.Constant)
        and type(call.args[0].value) is int
        and call.args[0].value == 0
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "sum"
        and isinstance(source := call.func.value, ast.Name)
    ):
        return source
    return None


def _column_sum(call: ast.AST) -> tuple[str, torch.Tensor] | None:
    """``<2-D FP32 name>.sum(0)`` with every node typed as such."""
    source = _summed_name(call)
    if source is None:
        return None
    assert isinstance(call, ast.Call)
    source_type, method, result = (
        node_type(source),
        node_type(call.func),
        node_type(call),
    )
    if not (
        isinstance(source_type, TensorType)
        and source_type.fake_value.ndim == 2
        and source_type.fake_value.dtype == torch.float32
        and isinstance(method, TensorAttributeType)
        and method.attr() == "sum"
        and isinstance(result, TensorType)
        and result.fake_value.ndim == 1
        and result.fake_value.dtype == torch.float32
    ):
        return None
    return source.id, source_type.fake_value


def _stable_parameters(host: HostFunction) -> set[str]:
    """The kernel's parameters that its body never binds again: such a name
    is one object wherever a host statement reads it."""
    names = {node.arg for node in ast.walk(host.args) if isinstance(node, ast.arg)}
    for node in ast.walk(ast.Module(body=host.body, type_ignores=[])):
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                names.discard(node.id)
        elif isinstance(node, ast.arg):
            names.discard(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.discard(node.name)
        elif isinstance(node, ast.alias):
            names.discard(node.asname or node.name.split(".", 1)[0])
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            names.discard(node.name or "")
        elif isinstance(node, ast.MatchMapping):
            names.discard(node.rest or "")
    return names


def _is_int(node: ast.AST) -> bool:
    kind = node_type(node)
    return isinstance(kind, SymIntType) or (
        isinstance(kind, LiteralType) and type(kind.value) is int
    )


def _is_nonzero(node: ast.AST) -> bool:
    """An integer that is not zero in any call: a block size, or a constant
    of the source.  (A name whose value the binding found nonzero may hold
    another in a later call, where the binding does not key on it.)"""
    return isinstance(node_type(node), BlockSizeType) or (
        isinstance(node, ast.Constant) and type(node.value) is int and node.value != 0
    )


def _metadata_reads(node: ast.AST, stable: set[str]) -> list[str] | None:
    """The tensors whose metadata the expression ``node`` reads, where
    evaluating it does nothing else; None for any other expression.

    The rewrite leaves such an expression unevaluated (the size of a factory
    that a workspace stands for), so nothing may observe its evaluation: it
    is built of constants, names, lists and tuples of these, integer
    arithmetic (a division by a block size or a nonzero constant), dtypes of
    ``torch``, and the ``shape``, ``size(k)``, ``dtype`` and ``ndim`` of
    tensors that ``partial_sum_state`` finds to be plain (``stable`` names
    them: parameters that are the same objects where the launch's fetch
    reads them).  A call of anything else, or an attribute of another
    object, keeps its statement.
    """

    def tensor(base: ast.AST) -> list[str] | None:
        if (
            isinstance(base, ast.Name)
            and base.id in stable
            and isinstance(node_type(base), TensorType)
        ):
            return [base.id]
        return None

    def shape(value: ast.AST) -> list[str] | None:
        if isinstance(value, ast.Attribute) and value.attr == "shape":
            return tensor(value.value)
        return None

    if isinstance(node, ast.Constant):
        return []
    if isinstance(node, ast.Name):
        return [] if isinstance(node.ctx, ast.Load) else None
    if isinstance(node, (ast.List, ast.Tuple)):
        reads: list[str] = []
        for element in node.elts:
            inner = (
                shape(element.value)
                if isinstance(element, ast.Starred)
                else _metadata_reads(element, stable)
            )
            if inner is None:
                return None
            reads.extend(inner)
        return reads
    if isinstance(node, ast.Attribute):
        if node.attr in ("shape", "dtype", "ndim"):
            return tensor(node.value)
        module, value = node_type(node.value), node_type(node)
        if (
            isinstance(node.value, ast.Name)
            and isinstance(module, LiteralType)
            and module.value is torch
            and isinstance(value, LiteralType)
            and isinstance(value.value, torch.dtype)
        ):
            return []
        return None
    if isinstance(node, ast.Call):
        # ``x.size(k)``
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "size"
            and not node.keywords
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and type(node.args[0].value) is int
        ):
            return tensor(node.func.value)
        return None
    if isinstance(node, ast.Subscript):
        # ``x.shape[k]``
        if isinstance(node.slice, ast.Constant) and type(node.slice.value) is int:
            return shape(node.value)
        return None
    if isinstance(node, ast.BinOp):
        if not (
            isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod))
            and _is_int(node.left)
            and _is_int(node.right)
        ):
            return None
        # (Evaluating a division by zero raises.)
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and not _is_nonzero(node.right):
            return None
        left = _metadata_reads(node.left, stable)
        right = _metadata_reads(node.right, stable)
        return None if left is None or right is None else left + right
    return None


def _workspace_tensors(statement: ast.AST, stable: set[str]) -> tuple[str, ...] | None:
    """``(x, *others)`` of a binding ``name = x.new_empty(size[, dtype=...])``
    that a workspace can stand for: a tensor of undefined contents on
    ``x``'s device, where ``x`` is a parameter that the body never binds
    again and the arguments only read metadata, of the tensors ``others``
    (``_metadata_reads``).  A factory that fills the tensor (the kernel may
    leave some of it as filled), one that names another device, and one whose
    arguments compute anything keep their statement."""
    assert isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call)
    call = statement.value
    function = call.func
    assert isinstance(function, ast.Attribute)
    if not (
        function.attr == "new_empty"
        and isinstance(function.value, ast.Name)
        and function.value.id in stable
        and all(keyword.arg == "dtype" for keyword in call.keywords)
    ):
        return None
    tensors = [function.value.id]
    for argument in (*call.args, *(keyword.value for keyword in call.keywords)):
        reads = _metadata_reads(argument, stable)
        if reads is None:
            return None
        tensors.extend(reads)
    return tuple(dict.fromkeys(tensors))


def _host_loads(body: Sequence[ast.AST], name: str) -> int:
    """The reads of ``name`` in the host statements of ``body``: those
    outside the device loops, whose subscripts of the name are the kernel's
    accesses."""
    return sum(
        isinstance(node, ast.Name)
        and node.id == name
        and isinstance(node.ctx, ast.Load)
        for statement in body
        if not (
            isinstance(statement, ast.For)
            and isinstance(statement, ExtendedAST)
            and statement._loop_type is LoopType.GRID
        )
        for node in ast.walk(statement)
    )


def _fresh_tensor(statement: ast.AST, name: str) -> bool:
    """``name = <tensor factory>(...)``: a tensor that no other name views
    and that autograd does not track, so ``name.sum(0)`` is a plain sum of
    what the kernel stored."""
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(target := statement.targets[0], ast.Name)
        and target.id == name
        and isinstance(call := statement.value, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(node_type(call), TensorType)
    ):
        return False
    if any(keyword.arg in (None, "requires_grad", "out") for keyword in call.keywords):
        return False
    owner_type = node_type(call.func.value)
    if call.func.attr in _FACTORY_METHODS:
        return isinstance(owner_type, TensorType)
    return (
        call.func.attr in _FACTORY_FUNCTIONS
        and isinstance(owner_type, LiteralType)
        and owner_type.value is torch
    )


def _columns(fake: torch.Tensor) -> int | None:
    """The static row length of ``fake``: the kernel's output is allocated
    with it."""
    columns = fake.size(1)
    return columns if isinstance(columns, int) and columns >= 1 else None


def _whole_vectors(fake: torch.Tensor) -> bool:
    """Whether the rows of ``fake`` are whole 16-byte vectors in memory: a
    contiguous tensor whose row length is a multiple of 4."""
    columns = _columns(fake)
    strides = fake.stride()
    return (
        columns is not None
        and columns % 4 == 0
        and all(isinstance(stride, int) for stride in strides)
        and tuple(strides) == (columns, 1)
    )


def _device_use_is_plain(analysis: HostFillElision, fake: torch.Tensor) -> bool:
    """Whether the kernel touches ``fake``, and only by loads and stores."""
    nodes = analysis.host_tensors.get(fake, [])
    if not nodes:
        return False
    for tensor in nodes:
        for user in tensor.users:
            if user.target not in (memory_ops.load, memory_ops.store):
                return False
            if user.args[0] is not tensor or any(
                argument is tensor for argument in user.args[1:]
            ):
                return False
    return True


def prove_host_partial_sums(
    host: HostFunction, env: CompileEnvironment
) -> PartialSumProof:
    """The ``name.sum(0)`` sites of the host body that a kernel can compute.

    A property of the kernel alone: the knob's availability asks before any
    config exists, and ``reserve_device_partial_sums`` adds what depends on
    the config's lowering."""
    # The analysis keeps the config for its store coverage, which is not read.
    analysis = HostFillElision.analyze(host, env, Config())
    if analysis is None:
        return PartialSumProof((), ())
    body = analysis.body
    # The prelude of the host-sum proofs: the generated helpers are module
    # imports, which any binding of their names in the kernel shadows (its
    # own name, a parameter, a nested definition, an import alias), and
    # bodies with ``del``, ``try``, ``global`` or ``nonlocal`` are not
    # searched.
    if prove_host_body(host, _HELPERS) is None:
        return PartialSumProof((), body)
    # The launch needs a constant grid (``check_partial_sum_grid``): an extent
    # that an input sets at run time leaves no config with one.
    with host:
        if not all(
            env.config_may_fix(env.block_sizes[block_id].size)
            for block_ids in host.device_ir.grid_block_ids
            for block_id in block_ids
        ):
            return PartialSumProof((), body)
    stable = _stable_parameters(host)
    tail = analysis.host_statements_after_device_loops()
    found: list[tuple[int, str, torch.Tensor, tuple[str, ...] | None]] = []
    for position in tail:
        statement = body[position]
        if not (
            isinstance(statement, (ast.Assign, ast.Return))
            and isinstance(statement, ExtendedAST)
            and statement.value is not None
        ):
            continue
        values = list(ast.walk(statement.value))
        # The sums under a cast to FP32, their own dtype: ``Tensor.to``
        # returns such an operand itself.  The output then stands for the
        # cast, whose dtype goes unread: a dtype of ``torch``, or that of a
        # tensor that the launch's fetch can vouch for.
        casts: dict[int, tuple[str, ...]] = {}
        for node in values:
            value = sum_cast_value(node, (torch.float32,))
            if value is None:
                continue
            if not value.dtype_is_tensor:
                reads: tuple[str, ...] = ()
            elif value.dtype_argument in stable:
                reads = (value.dtype_argument,)
            else:
                continue
            casts[id(cast("ast.Attribute", cast("ast.Call", node).func).value)] = reads
        for node in values:
            site = _column_sum(node)
            if site is not None:
                found.append((position, *site, casts.get(id(node))))
    by_statement: dict[int, list[PartialSum]] = {}
    for position, name, fake, folded_cast in found:
        if sum(1 for _position, other, *_rest in found if other == name) != 1:
            continue
        if _columns(fake) is None or not _device_use_is_plain(analysis, fake):
            continue
        # A row count that no config changes and no sum takes: the choice
        # would be offered and seeded for configs that all refuse it.
        rows = fake.size(0)
        if isinstance(rows, int) and not 1 <= rows <= _MAX_ROWS:
            continue
        # The lowering needs the row count as a constant: under no config is
        # it one where an input size the kernel leaves dynamic sets it.  (The
        # block sizes are read from the host function, which the knob's
        # availability asks about before codegen enters it.)
        with host:
            fixed_by_a_config = env.config_may_fix(fake.size(0))
        if not fixed_by_a_config:
            continue
        bindings = [statement for statement in body if _assigns(statement, name)]
        if len(bindings) != 1 or not _fresh_tensor(bindings[0], name):
            continue
        # The host reads the name in the site alone: the rows the kernel
        # leaves are the rows the call sums, and no other value sees them.
        if _host_loads(body, name) != 1:
            continue
        binding = bindings[0]
        assert isinstance(binding, ExtendedAST)
        by_statement.setdefault(position, []).append(
            PartialSum(
                name,
                fake,
                binding._location,
                next(index for index, other in enumerate(body) if other is binding),
                _workspace_tensors(binding, stable),
                folded_cast,
            )
        )
    statements = []
    for position, sums in sorted(by_statement.items()):
        statement = body[position]
        assert isinstance(statement, ExtendedAST)
        statements.append(
            PartialSumStatement(
                statement._location, ast.unparse(statement), tuple(sums)
            )
        )
    return PartialSumProof(tuple(statements), body)


def _manages_dependent_launch(codegen: GenerateAST) -> bool:
    """Whether the kernel takes part in dependent launch outside the
    ``cute_pdl`` knob, whose wait precedes every global access of the body
    (``passes.pdl.pdl_applies``): a wrapper plan, a tcgen05 entry wait, or a
    body that waits on or releases its dependents itself.  Such a kernel may
    overlap the previous grid of its stream, which the shared counter does
    not allow."""
    fn = codegen.device_function
    if (
        cute_codegen_state(codegen).wrapper_plans
        or fn.cute_state.tcgen05.pdl_entry_wait
    ):
        return True
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr
        in ("griddepcontrol_wait", "griddepcontrol_launch_dependents")
        for statement in [*fn.preamble, *fn.body]
        for node in ast.walk(statement)
    )


def reserve_device_partial_sums(codegen: GenerateAST) -> None:
    """Ahead of the launch call: prove the sites, give the kernel its counters
    and one output a site, and allocate the outputs on the host.

    Runs when the device body is complete and before the launch call is
    rendered from the kernel's arguments.  The device statements follow in
    ``append_device_partial_sums``, after every other pass that appends to
    the body.
    """
    from ..compile_environment import CompileEnvironment

    fn = codegen.device_function
    if fn.config.get(PAIRED_SUM_KEY, "off") != EPILOGUE:
        return
    env = CompileEnvironment.current()
    host = codegen.host_function
    proof = prove_host_partial_sums(host, env)
    # The config asks for the kernel's own sum: a lowering that cannot give it
    # refuses the config, where it would run as ``"off"`` under another name.
    if not proof.statements:
        raise exc.InvalidConfig(
            f"{PAIRED_SUM_KEY}={EPILOGUE!r}: the host body has no sum(0) of "
            "partial rows that the kernel can compute"
        )
    if not body_end_follows_all_tiles(
        [*fn.preamble, *fn.body], host.device_ir
    ) or _manages_dependent_launch(codegen):
        raise exc.InvalidConfig(
            f"{PAIRED_SUM_KEY}={EPILOGUE!r}: under this config the kernel "
            "manages its dependent launch, or its CTAs do not all reach the "
            "end of its body"
        )
    arguments = {
        id(argument.fake_value): argument
        for argument in fn.arguments
        if type(argument) is TensorArg
    }
    names = bound_names(host, proof.body)
    names.update(argument.name for argument in fn.arguments)

    def rows_of(site: PartialSum) -> int | None:
        """The row count under the config (the number of row blocks follows
        its block size); None where a dynamic input size leaves it open."""
        return env.config_value(site.fake.size(0), fn.config)

    def strides_of(site: PartialSum) -> tuple[int, ...] | None:
        """The strides under the config, as ``rows_of``."""
        strides = [env.config_value(stride, fn.config) for stride in site.fake.stride()]
        return None if None in strides else tuple(cast("list[int]", strides))

    # Every sum of a statement or none.  The device helpers address the
    # elements with Int32 offsets and bound the adds a value passes by the
    # row count, so that count has to be a constant under the config; so do
    # the strides, which a launch compares with those of the tensor that the
    # host bound.
    lowered = [
        statement
        for statement in proof.statements
        if all(
            id(site.fake) in arguments
            and (rows := rows_of(site)) is not None
            and 1 <= rows <= _MAX_ROWS
            and rows * cast("int", _columns(site.fake)) < _MAX_ELEMENTS
            and strides_of(site) is not None
            for site in statement.sums
        )
    ]
    sites = [site for statement in lowered for site in statement.sums]
    if not sites:
        raise exc.InvalidConfig(
            f"{PAIRED_SUM_KEY}={EPILOGUE!r}: under this config no partial "
            f"tensor has between 1 and {_MAX_ROWS} rows of a static count"
        )
    # The host no longer reads the rows: contiguous tensors that ``new_empty``
    # of one named tensor allocates come from the workspaces of the kernel's
    # device instead.  All of the launch's rows or none: the one call that
    # fetches them decides whether the statements run as written
    # (``helion.runtime.cute.partial_sums.partial_sum_state``).
    owners = {None if site.workspace is None else site.workspace[0] for site in sites}
    kept = (
        sites
        if len(owners) == 1
        and None not in owners
        and all(
            4 * cast("int", rows_of(site)) * cast("int", _columns(site.fake))
            <= _WORKSPACE_BYTES
            and tuple(site.fake.stride()) == (_columns(site.fake), 1)
            for site in sites
        )
        else []
    )
    # One host call a launch fetches ``(counters, *workspaces, *prototypes,
    # kernel_sums)``.
    counters = fresh_temporary("_helion_partial_sum_counters", names)
    kernel_sums = fresh_temporary("_helion_partial_sums_in_kernel", names)
    rows = {id(site): fresh_temporary("_helion_partial_rows", names) for site in kept}
    prototypes = [fresh_temporary("_helion_partial_sum_like", names) for _site in sites]
    workspaces = tuple(
        (cast("int", rows_of(site)), cast("int", _columns(site.fake))) for site in kept
    )
    outputs = tuple(cast("int", _columns(site.fake)) for site in sites)
    targets = ", ".join(
        (counters, *(rows[id(site)] for site in kept), *prototypes, kernel_sums)
    )
    # The fetch runs where the host binds the first workspace, ahead of every
    # use of the state; without a workspace, ahead of the launch, where every
    # partial tensor is bound.  The call reads the type of every tensor that
    # the rewrite leaves unread: the workspaces' owner and the tensors whose
    # metadata their factories read, or the partial tensors themselves, and
    # then the tensors whose dtype the folded casts read.  The first is on
    # the launch's device.
    first = min(kept, key=lambda site: site.binding_position, default=None)
    tensors = (
        [arguments[id(site.fake)].host_str() for site in sites]
        if first is None
        else [name for site in kept for name in cast("tuple[str, ...]", site.workspace)]
    )
    tensors.extend(name for site in sites for name in site.cast or ())
    tensors = list(dict.fromkeys(tensors))
    like = tensors[0] if len(tensors) == 1 else f"({', '.join(tensors)})"
    # The partial tensors that the host binds as written are the program's:
    # the call compares each with the shape and strides that the kernel was
    # built for, and has the statements run as written where they differ.
    bound = (
        ""
        if first is not None
        else ", "
        + repr(
            tuple(
                ((rows_of(site), _columns(site.fake)), strides_of(site))
                for site in sites
            )
        )
    )
    fetch = f"({targets}) = {STATE_HELPER}({like}, {workspaces!r}, {outputs!r}{bound})"
    helper = fn.new_var("partial_sum_helper", dce=False)
    last = fn.new_var("partial_sum_last", dce=False)
    # The helpers wait on one another while they hold a slot of the device
    # each: fewer than the SMs, so the CTAs that have not started find one.
    helpers = max(1, min(_MAX_HELPERS, env.config_spec.num_sm // 2))
    if first is None:
        with lowered[0].location:
            codegen.host_statements.append(statement_from_string(fetch))
    calls: list[str] = []
    reserved: list[str] = []
    replaced: dict[str, PartialSum] = {}
    for position, site in enumerate(sites):
        source = arguments[id(site.fake)]
        columns = cast("int", _columns(site.fake))
        output = fresh_temporary("_helion_partial_sum", names)
        with env.fake_mode:
            fake = torch.empty((columns,), dtype=torch.float32, device=env.device)
        argument = TensorArg(fn.new_var("partial_sum"), fake, output)
        fn.arguments.append(argument)
        fn._tensor_args[fake] = argument
        # A fresh output a launch, allocated from its prototype; a launch
        # whose statements run as written was given a tensor of its own in
        # the prototype's place, which nothing reads.
        with lowered[0].location:
            codegen.host_statements.append(
                statement_from_string(
                    f"{output} = {EMPTY_LIKE_HELPER}({prototypes[position]}) "
                    f"if {kernel_sums} else {prototypes[position]}"
                )
            )
        vector = VECTOR_HELPER if _whole_vectors(site.fake) else SCALAR_HELPER
        calls.append(
            f"    {vector}({source.name}, {argument.name}, {helper}, {last}, "
            f"{helpers}, {position}, {len(sites)})"
        )
        reserved.append(argument.name)
        replaced[site.source] = dataclasses.replace(
            site,
            output=output,
            kernel_sums=kernel_sums,
            rows=rows.get(id(site), ""),
            fetch=fetch if site is first else "",
        )
    with env.fake_mode:
        fake = torch.empty((2,), dtype=torch.int32, device=env.device)
    ticket = TensorArg(fn.new_var("partial_sum_ticket"), fake, counters)
    fn.arguments.append(ticket)
    fn._tensor_args[fake] = ticket
    # The device statements come after dead code elimination.
    fn.placeholder_args.update((ticket.name, *reserved))
    flag = fn.new_var("partial_sum_flag", dce=False)
    done = fn.new_var("partial_sum_done", dce=False)
    codegen_state = cute_codegen_state(codegen)
    codegen_state.partial_sums = [
        PartialSumStatement(
            statement.location,
            statement.statement,
            tuple(replaced[site.source] for site in statement.sums),
        )
        for statement in lowered
    ]
    codegen_state.partial_sum_epilogue = (
        # Two words of static shared memory, which the footprint counts.
        (
            f"{flag} = cute.make_tensor("
            "cute.arch.alloc_smem(cutlass.Int32, 2), cute.make_layout(2))"
        ),
        f"{helper} = {HELPER}({ticket.name}, {flag}, {helpers}, {_WAIT_POLLS})",
        "\n".join(
            (
                f"if {helper} >= cutlass.Int32(0):",
                f"    {done} = {DONE_HELPER}({ticket.name})",
                f"    {last} = {LAST_HELPER}({flag})",
                *calls,
                f"    {RELEASE_HELPER}({ticket.name}, {done}, {helpers})",
            )
        ),
    )


def _constant_grid(node: ast.AST) -> tuple[int, ...] | int | None:
    """The value of a launch grid expression that is built of integer
    constants alone (tuples, their elements and products), else None."""
    if isinstance(node, ast.Constant):
        return node.value if type(node.value) is int else None
    if isinstance(node, ast.Tuple):
        result: list[int] = []
        for element in node.elts:
            starred = isinstance(element, ast.Starred)
            value = _constant_grid(element.value if starred else element)
            if value is None or isinstance(value, tuple) is not starred:
                return None
            result.extend(value if isinstance(value, tuple) else (value,))
        return tuple(result)
    if (
        isinstance(node, ast.Subscript)
        and isinstance(index := _constant_grid(node.slice), int)
        and isinstance(value := _constant_grid(node.value), tuple)
        and 0 <= index < len(value)
    ):
        return value[index]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.FloorDiv)):
        left, right = _constant_grid(node.left), _constant_grid(node.right)
        if isinstance(left, int) and isinstance(right, int):
            if isinstance(node.op, ast.Mult):
                return left * right
            return left // right if right > 0 else None
    return None


def check_partial_sum_grid(fn: DeviceFunction, grid: ast.AST) -> None:
    """The launch of a kernel that sums its partial rows has a grid that is a
    constant under the config, of at least one CTA and fewer than ``2**24``.

    A launch without CTAs is not issued, which would leave the outputs
    unwritten where the host's sum reads rows that a factory filled; and the
    helpers of a launch bound their wait by a mark in the word that counts
    its CTAs, which leaves 24 bits to the count."""
    if not cute_codegen_state(fn.codegen).partial_sums:
        return
    dims = _constant_grid(grid)
    if (
        isinstance(dims, tuple)
        and dims
        and all(dim >= 1 for dim in dims)
        and math.prod(dims) < _MAX_CTAS
    ):
        return
    raise exc.InvalidConfig(
        f"{PAIRED_SUM_KEY}={EPILOGUE!r}: under this config the launch grid "
        f"is not a constant of between 1 and {_MAX_CTAS - 1} CTAs"
    )


def append_device_partial_sums(codegen: GenerateAST) -> None:
    """The epilogue of the reserved sums, as the last statements of the body."""
    state = cute_codegen_state(codegen)
    if not state.partial_sums:
        return
    with state.partial_sums[0].location:
        codegen.device_function.body.extend(
            statement_from_string(text) for text in state.partial_sum_epilogue
        )


def check_kernel_keeps_partial_sums(
    fn: DeviceFunction, fn_def: ast.FunctionDef
) -> None:
    """The host reads the outputs of the epilogue, so the finished kernel has
    to run it once in every CTA: refuse a config whose later passes dropped,
    copied or nested it."""
    if not cute_codegen_state(fn.codegen).partial_sums:
        return
    top_level = sum(
        isinstance(statement, ast.Assign)
        and isinstance(call := statement.value, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == HELPER
        for statement in fn_def.body
    )
    total = sum(
        isinstance(node, ast.Name) and node.id == HELPER for node in ast.walk(fn_def)
    )
    releases = sum(
        isinstance(node, ast.Name) and node.id == RELEASE_HELPER
        for node in ast.walk(fn_def)
    )
    if top_level != 1 or total != 1 or releases != 1:
        raise exc.InvalidConfig(
            f"{PAIRED_SUM_KEY}={EPILOGUE!r}: the kernel does not run the "
            "epilogue sum once in every CTA"
        )


def lower_host_partial_sums(
    body: list[ast.AST], statements: Sequence[PartialSumStatement]
) -> list[ast.AST]:
    """Give each proven ``name.sum(0)`` the output the kernel wrote (for the
    cast that keeps its dtype as well, where it sits under one), and the
    binding of a tensor whose rows a workspace keeps that workspace.

    Either is a choice at run time, by what the launch's fetch of the state
    found: ``<output> if <kernel sums> else <the call as written>`` and
    ``<workspace> if <workspace> is not None else <the factory as written>``.

    The final statements are found by their location and by the syntax the
    rewrite needs (the sum calls of the proven names; the assignment to the
    bound name), not by their text: codegen has replaced the constexpr
    arguments and closure variables that they name.
    """
    if not statements:
        return body
    sites = {statement.location: statement for statement in statements}

    def sums_of(statement: ast.AST) -> set[str]:
        return {
            source.id
            for node in ast.walk(statement)
            if (source := _summed_name(node)) is not None
        }

    def holds_sums(statement: ast.AST, proven: PartialSumStatement) -> bool:
        return isinstance(statement, (ast.Assign, ast.Return)) and {
            site.source for site in proven.sums
        } <= sums_of(statement)

    def replace(statement: ast.AST, proven: PartialSumStatement) -> list[ast.AST]:
        del sites[proven.location]
        outputs = {site.source: site for site in proven.sums}
        replaced: set[str] = set()

        def summed(node: ast.AST) -> PartialSum | None:
            """The site of a call ``<source>.sum(0)``."""
            source = _summed_name(node)
            return None if source is None else outputs.get(source.id)

        class Rewrite(ast.NodeTransformer):
            def visit_Call(self, node: ast.Call) -> ast.AST:
                site = summed(node)
                if (
                    site is None
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "to"
                    and (operand := summed(node.func.value)) is not None
                    and operand.cast is not None
                ):
                    # The cast that the proof found to keep the dtype.
                    site = operand
                if site is None:
                    return self.generic_visit(node)
                replaced.add(site.source)
                return ast.copy_location(
                    ast.IfExp(
                        test=ast.Name(site.kernel_sums, ast.Load()),
                        body=ast.Name(site.output, ast.Load()),
                        orelse=node,
                    ),
                    node,
                )

        result = Rewrite().visit(statement)
        assert replaced == set(outputs), "partial sum call missing from its statement"
        return [ast.fix_missing_locations(result)]

    result = walk_proven_fills(body, sites, replace, holds_sums)
    assert not sites, "partial sum statement missing"
    bindings = {
        site.binding: _Binding(site.source, site.rows, site.fetch)
        for statement in statements
        for site in statement.sums
        if site.rows
    }

    def binds(statement: ast.AST, binding: _Binding) -> bool:
        return (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(target := statement.targets[0], ast.Name)
            and target.id == binding.statement
        )

    def fetch(statement: ast.AST, binding: _Binding) -> list[ast.AST]:
        del bindings[statement._location]  # pyrefly: ignore[missing-attribute]
        assert isinstance(statement, ast.Assign) and isinstance(statement, ExtendedAST)
        rows = ast.Name(binding.rows, ast.Load())
        statement.value = ast.copy_location(
            ast.IfExp(
                test=ast.Compare(rows, [ast.IsNot()], [ast.Constant(None)]),
                body=ast.Name(binding.rows, ast.Load()),
                orelse=statement.value,
            ),
            statement.value,
        )
        ast.fix_missing_locations(statement)
        if not binding.fetch:
            return [statement]
        with statement._location:
            return [statement_from_string(binding.fetch), statement]

    result = walk_proven_fills(result, bindings, fetch, binds)
    assert not bindings, "partial rows binding missing"
    return result


@dataclass(frozen=True)
class _Binding:
    """The name a binding statement assigns (``statement``: the walk's key
    for it), the workspace that can stand for its tensor, and for the
    launch's first such binding the statement that fetches the state."""

    statement: str
    rows: str
    fetch: str
