"""Join the companion pipeline into a batched block-scaled consumer.

``companion_codegen.py`` rewrites a grouped tcgen05 worklist as source.  The
native block-scaled GEMM has no rendered kernel to rewrite: its device root is
a stub, a wrapper plan describes the launch, and the template
(``block_scaled_runtime.Sm100BlockScaledGemm``) is the kernel.  So the join is
a plan entry and three device functions the template calls:

* ``arrive(state)``: count the CTA (``companion_device.arrival_lines``);
* ``role(state, *producer_args)``: what a companion warp runs, every
  producer's task of each row it claims (``companion_device.companion_lines``),
  past the rows the producers' task modules prove they store nothing for
  (``companion_codegen.idle_tails``: the rows above a product's count);
* ``wait(state, first, end)``: the TMA warp's wait for rows ``[first, end)``
  of the row operand, counted over the whole batch
  (``companion_device.wait_lines``).

The plan's ``companion`` entry holds the knobs, the source of the module that
defines the three (it loads the producers' task modules), and where the launch
state and the producers' arguments stand in the launch.  The template places
the calls; the host wrapper re-proves what the bound arguments can show
(``host_wrappers/block_scaled._check_companion``).

What this module proves about the roots, beyond ``companion_pipeline``'s
facts: the consumer is the batched direct MXFP8 form, it reads one tensor of
the producers, at one load (``block_scaled_refusal``: the same tensor as the
other operand of the contraction is a second load, whose rows no wait
covers), the only reader of that allocation is its row operand, and row
``r`` of that operand counted over the batch is the row task ``r`` writes.
The operand and the tensor the producers store may be two tensors of one
allocation (bytes against words), so the last step compares where each
starts.  Where the trace places a tensor is where every launch has it for
an argument and for a view of the prelude that starts where its owner does,
wherever the argument lies in its storage.  A tensor placed by a storage
offset (``as_strided``) lies as far from the argument as the trace says
only in a call whose argument starts its storage, and the facts key the
binding on no storage offset: they give such a tensor no offset
(``companion_pipeline._unplaced``) and the kernel is refused.

Limits, each a refusal by name: a launch that needs the alias guard (a
producer reads at addresses it loads while another root stores into the
caller's storage, ``CompanionFacts.addresses``): the guard's barriers need a
grid that is resident at once, which this template does not promise; a
consumer that contracts a K prefix or stores its rows from a row base; more
than ``WARPS_MAX`` companion warps.  What ``block_scaled_refusal`` names
shows when the kernel is bound (the facts' rules, the alias guard, a K
prefix, a row base, where the operand starts): such a kernel is not offered
the pipeline (``autotune/heuristics/cute_companion_pipeline.py``).  The join
asks the consumer's plan for the two forms again, and the offered choice
holds no more than ``WARPS_MAX`` warps.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast

from . import companion_device as device
from .companion_codegen import _fail
from .companion_codegen import _parse_root
from .companion_codegen import entry_source
from .companion_codegen import idle_tails
from .companion_codegen import producer_parameters
from .companion_codegen import task_module_lines

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .companion_pipeline import CompanionFacts

# Kernels outside the repository probe the marker by module and name: a row
# mover and the batched MXFP8 contraction of its rows share a launch where
# it reads 1.
BLOCK_SCALED_COMPANION_ABI = 1
# The role passes the tickets of the rows its movers prove they store nothing
# for (``hooks_source``): where it reads 1, a launch over a slab whose
# products fill a prefix of their rows costs the same under any ticket size.
BLOCK_SCALED_COMPANION_IDLE_TAILS_ABI = 1
# A config that names the pipeline alone takes its roots' configs from the
# first seed list when the kernel is bound: where it reads 1, that list is
# the same in a process of several ranks (a mover's row is one task there
# too, ``companion_config._row_block``), so a kernel may be declared that way.
BLOCK_SCALED_COMPANION_BOUND_ROOTS_ABI = 1
PLAN_KEY = "companion"
# One or two companion warps fit the half-used 128-thread group the register
# file is handed out by: the consumer's threads keep their registers.
WARPS_MAX = 2


def block_scaled_refusal(
    facts: CompanionFacts,
    *,
    k_prefix: bool = False,
    row_base: bool = False,
    shape: tuple[int, int, int] | None = None,
    operand: str | None = None,
) -> str | None:
    """Why a batched block-scaled contraction cannot be the consumer of
    ``facts``'s producers, or None.  Its load warp waits for the rows of its
    row operand a tile reads: that is the one tensor it may read of the
    producers, written task ``r`` row ``r``.  A producer it reads nothing of
    only has to finish with the launch.

    ``k_prefix``, ``row_base``, ``shape`` and ``operand`` are what the
    consumer's own binding shows before any config (the heuristic passes
    them: a kernel refused for one of them is not offered the pipeline):
    whether it contracts a K prefix, whether it stores its rows from a row
    base (a flat destination), its ``(batches, m, k)`` and the host name of
    the tensor its row operand is loaded from."""
    if facts.addresses:
        return (
            "a producer reads at addresses it loads while another root stores "
            "into the caller's storage: the launch needs the alias guard, "
            "whose barriers a block-scaled grid does not keep"
        )
    if facts.windows:
        # A window is a store of a worklist's program, and the launch that
        # compares two of them is one with the alias guard.
        return (
            "a producer and the consumer store windows of one tensor: the "
            "launch needs the alias guard, whose barriers a block-scaled "
            "grid does not keep"
        )
    if k_prefix:
        return (
            "the block-scaled consumer contracts a K prefix, a form the joined "
            "entry does not launch"
        )
    if row_base:
        return (
            "the block-scaled consumer stores its rows from a row base, a form "
            "the joined entry does not launch"
        )
    read = [tensor for producer in facts.producers for tensor in producer.shared]
    if len(read) != 1:
        return (
            "a batched block-scaled contraction waits for the rows of one "
            f"tensor, and this one reads {len(read)} the producers write"
        )
    if not read[0].by_row:
        return (
            f"a producer task does not write one row of {read[0].name!r}, which "
            "a batched block-scaled contraction waits for"
        )
    (rows,) = facts.rows
    if rows.loads != 1:
        # ``a[e, m, :]`` against ``a[e, n, :].T``: a tile would wait for its
        # rows of the row operand while the load warp reads the other
        # operand's.
        return (
            f"the consumer has {rows.loads} loads of the tensor the producers "
            f"store as {read[0].name!r}, and a tile waits for the rows of its "
            "row operand only"
        )
    # One load: one reader.
    ((reader, start),) = rows.readers
    if operand is not None and reader != operand:
        # The contraction's other operand: a tile waits for rows of its row
        # operand.
        return _not_a_row(read[0].name)
    # The operand and the stored tensor are two tensors of the allocation,
    # and row ``r`` of one is row ``r`` of the other where both start at one
    # byte in every launch.
    if rows.row_offset is None or start != rows.row_offset:
        return (
            "the consumer's row operand is not proven to start where the "
            f"producers' rows of {read[0].name!r} start in every launch (a "
            "tensor placed by a storage offset, or a load from elsewhere in "
            "the allocation)"
        )
    if shape is not None:
        batches, m, k = shape
        if facts.tasks != batches * m or rows.row_bytes != k:
            return _not_a_row(read[0].name)
    return None


# The offer's rule is read on the binding: without the batch's extents no
# task of the producers is proved a row of the operand.
UNRESOLVED_SHAPE = (
    "the batch's extents do not resolve when the kernel is bound (a column "
    "extent that is not a multiple of 128, a tile bounded on the device, or "
    "a batch count outside 2 to 65535): no producer task is proved a row of "
    "the consumer's row operand"
)


# The contraction reads its row operand through a TMA descriptor, whose
# address is a 16-byte one: the launcher hands a kernel an aligned copy of
# an operand that starts elsewhere, and a joined launch has no use for a
# copy, since its movers write the caller's rows while the contraction
# reads them.  The join is for a binding whose key holds the row operand
# to a 16-byte boundary (``block_scaled_dot.row_operand_base_is_aligned``),
# and the launch refuses a direct call with another
# (``runtime/cute/launcher``).
UNALIGNED_ROWS = (
    "the binding's key does not hold the row operand to a 16-byte boundary: "
    "the contraction reads it through a TMA descriptor, and a joined launch, "
    "which writes the operand's rows while it reads them, cannot read an "
    "aligned copy in its place"
)


def _not_a_row(name: str) -> str:
    return (
        f"the consumer's row operand does not read {name!r} one producer task "
        "per row of its batch"
    )


def _function(name: str, parameters: list[str], lines: list[str]) -> str:
    body = "".join(f"    {line}\n" for line in lines)
    return f"@cute.jit\ndef {name}({', '.join(parameters)}):\n{body}\n\n"


def hooks_source(
    producers: Sequence[tuple[str, int]],
    *,
    tasks: int,
    warps: int,
    chunk: int,
    rows: int = 1,
) -> str:
    """The module of the device functions the template calls (module
    docstring); ``producers`` holds each producer's task module and number of
    launch arguments.  Its warp test is the template's: every warp that calls
    ``role`` is a companion warp."""
    arguments = producer_parameters([count for _, count in producers])
    # The task modules under the names the role calls them by.
    modules = "".join(
        f"{device.producer_module(index)} = _helion_companion_code_cache.load({source!r})\n"
        for index, (source, _) in enumerate(producers)
    )
    return (
        "import cutlass\n"
        "import cutlass.cute as cute\n"
        "from torch._inductor.codecache import PyCodeCache as _helion_companion_code_cache\n"
        "\n"
        + modules
        + "\n\n"
        + _function("arrive", [device.STATE], device.arrival_lines(dependent=False))
        + _function(
            "role",
            [device.STATE, *(name for names in arguments for name in names)],
            device.companion_lines(
                first_warp=0,
                warps=warps,
                chunk=chunk,
                tasks=tasks,
                producers=arguments,
                dependent=False,
                rows=rows,
                # A task module that says where its idle tasks end: the role
                # passes the tickets of the rows past a product's bound.
                idle=idle_tails([source for source, _ in producers]),
            ),
        )
        + _function(
            "wait",
            [device.STATE, "companion_rows_first", "companion_rows_end"],
            device.wait_lines(
                first_row="companion_rows_first",
                end_row="companion_rows_end",
                chunk=chunk,
                tasks=tasks,
                dependent=False,
            ),
        )
    )


def join_block_scaled(
    consumer_source: str,
    producers: Sequence[tuple[str, int]],
    *,
    name: str,
    facts: CompanionFacts,
    warps: int,
    chunk: int,
    rows: int = 1,
) -> tuple[str, str, list[dict[str, object]]]:
    """The consumer's module with the companion pipeline joined in: its
    source, the name of its kernel and its wrapper plans.  ``producers`` holds
    each producer's task module and number of launch arguments
    (``companion_codegen.producer_task_module``)."""
    root = _parse_root(consumer_source, name, "consumer")
    kernel, lines = root.kernel, root.lines
    if len(root.plans) != 1 or root.plans[0].get("kind") != "block_scaled_mma":
        raise _fail("the block-scaled consumer does not own its device root")
    (plan,) = root.plans
    if not (plan.get("format") == "mxfp8" and "block_scaled_batch_size" in plan):
        raise _fail(
            "the block-scaled consumer is not a batched MXFP8 contraction, the "
            "form whose TMA warp reads the row operand as the producer writes it"
        )
    if plan.get("pdl") is not False:
        raise _fail("the block-scaled consumer launches more than its own grid")
    if "k_prefix_idx" in plan or "row_base_idx" in plan:
        # The template takes the launch state behind every operand of the
        # consumer and places the companion's calls for the forms without
        # these two operands only (it asserts that they are absent).
        raise _fail(
            "the block-scaled consumer contracts a K prefix or stores its rows "
            "from a row base, forms the joined entry does not launch"
        )
    if warps > WARPS_MAX:
        raise _fail(
            f"{warps} companion warps: a block-scaled consumer's threads keep "
            f"their registers beside at most {WARPS_MAX}"
        )
    if (refusal := block_scaled_refusal(facts)) is not None:
        raise _fail(refusal)
    (shared,) = facts.rows

    # Row ``r`` of the row operand, counted over the batch, is task ``r``: the
    # operand is the one reader of the shared allocation, it starts where the
    # producer's first row does, and a row of it is a row of the producer's.
    # (The host wrapper proves the operand dense, a plane of ``m`` rows of
    # ``k`` one-byte elements per product.)
    arguments = root.launch_args
    index = plan.get("lhs_idx")
    batches, m, k = (plan[key] for key in ("block_scaled_batch_size", "m", "k"))
    if not (
        isinstance(index, int)
        and index < len(arguments)
        and isinstance(operand := arguments[index], ast.Name)
        and shared.row_offset is not None
        and shared.readers == ((operand.id, shared.row_offset),)
        and shared.row_bytes == k
        and isinstance(batches, int)
        and isinstance(m, int)
        and facts.tasks == batches * m
    ):
        raise _fail(_not_a_row(shared.name))

    parameters = [argument.arg for argument in kernel.args.args]
    user = len(arguments)
    if len(parameters) != user:
        raise _fail("the block-scaled consumer's kernel takes launcher-built arguments")
    arguments_by_producer = producer_parameters([count for _, count in producers])
    total = sum(count for _, count in producers)
    joined: dict[str, object] = {
        **plan,
        PLAN_KEY: {
            "warps": warps,
            "chunk": chunk,
            "tasks": facts.tasks,
            # What the host wrapper's check of the plan still names: a launch
            # finds the state of the launch before it by its launch number.
            "reset": "epoch",
            "module": hooks_source(
                producers,
                tasks=facts.tasks,
                warps=warps,
                chunk=chunk,
                rows=rows,
            ),
            # The launch appends the producers' arguments, producer by
            # producer, then the state.
            "args": tuple(range(user, user + total)),
            "state": user + total,
        },
    }

    target = f"{kernel.name}._helion_cute_wrapper_plans"
    assignment = root.plans_node
    assert assignment is not None and assignment.end_lineno is not None
    decorator = kernel.decorator_list[0].lineno - 1
    # (No parameter of the kernel bears one of the appended names: the facts
    # decline a kernel with a name of the join's, ``companion_device.OWN_NAMES``.)
    signature = [
        *parameters,
        *(argument for names in arguments_by_producer for argument in names),
        device.STATE,
    ]
    # Bottom-up: line numbers above an edit stay valid.
    edits: list[tuple[int, int, list[str]]] = [
        (assignment.lineno - 1, assignment.end_lineno, [f"{target} = {[joined]!r}\n"]),
        (
            kernel.lineno - 1,
            kernel.lineno,
            [f"def {kernel.name}({', '.join(signature)}):\n"],
        ),
        (
            decorator,
            decorator,
            [*task_module_lines([source for source, _ in producers]), "\n"],
        ),
    ]
    for first, last, new in sorted(edits, key=lambda edit: -edit[0]):
        lines[first:last] = new
    # The template sizes its own block (the plan's warps): the launch keeps
    # the consumer's.
    source = "".join(lines) + entry_source(
        name,
        len(producers),
        warps=0,
        tasks=facts.tasks,
        state_bytes=device.state_bytes(facts.tasks, chunk),
        apart=facts.apart,
    )
    return source, kernel.name, [cast("dict[str, object]", joined)]
