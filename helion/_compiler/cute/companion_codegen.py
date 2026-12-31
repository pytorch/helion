"""Generate the one-launch kernel of ``cross_loop_pipeline="companion"``.

The roots are rendered as the kernels they are on their own
(``companion_pipeline.py`` binds them; ``cute_companion_configs`` holds their
configs), then joined:

* a producer's kernel becomes a ``@cute.jit`` task function in a module of
  its own: its program id is the task the companion warp passes in, its 32
  threads are the warp's lanes, named as lanes (a companion warp is 32
  threads of a block of any shape);
* the consumer's kernel (a grouped tcgen05 worklist) takes the producers'
  launch arguments and the launch state as parameters, gives up its per-warp
  register split (the launch has more warps than the split was sized for),
  waits in its TMA warp for the rows a work tile reads, and ends with the
  companion role (``companion_device.py``); with address tables
  (``CompanionFacts.addresses``) or a flat tensor two roots store
  (``CompanionFacts.windows``) the launch has the alias guard: the role
  checks them first and the TMA warp stands at the guard's gate ahead of its
  tiles;
* the host function calls each producer's host wrapper to collect its launch
  arguments and the consumer's to launch (``runtime/cute/companion_launch``).

A worklist waits for rows of its row operand: that is the one tensor it reads
of the producers, written a row a task (``worklist_refusal``).
The pieces of the join that do not depend on the consumer's form are
functions of their own: the task modules (``producer_task_module``), whether
they say where their idle tasks end (``idle_tails``), the kernel's parameters
for the producers' arguments (``producer_parameters``), the lines that load
the task modules (``task_module_lines``) and the entry (``entry_source``).

The consumer is rewritten as source, at statements this module names and
checks; a consumer that does not hold them is refused, not guessed at.  The
worklist emitter itself is not changed, and a kernel that does not select the
pipeline renders as before.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import re
from typing import TYPE_CHECKING
from typing import cast

from ... import exc
from ...runtime.config import Config
from ...runtime.cute.host_wrappers.grouped_static import RESIDENT_GRID_PLAN_KEY
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from . import companion_device as device
from .companion_config import CHUNK_KEY
from .companion_config import CONFIGS_KEY
from .companion_config import ROWS_KEY
from .companion_config import WARPS_KEY
from .companion_config import companion_state_of
from .companion_task_loads import idle_end_function
from .companion_task_loads import issue_guarded_loads_first
from .companion_task_loads import keep_rows_in_flight
from .companion_task_loads import skip_rows_that_store_nothing
from .device_state import Tcgen05GroupedSchedulerMode
from .hoist_warp_reduce import refuse_reductions_left_in_a_kernel
from .materialized_fission_codegen import prepend_missing_imports
from .state import cute_env_state
from .state import rendered_lane_reduces

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..host_function import HostFunction
    from .companion_pipeline import ArgumentPath
    from .companion_pipeline import CompanionAddresses
    from .companion_pipeline import CompanionFacts
    from .companion_pipeline import CompanionWindowBase
    from .companion_pipeline import CompanionWindowRows
    from .companion_pipeline import CompanionWindows

ENTRY = "_helion_companion_entry"
# Wrapper-plan keys naming the launch argument of the worklist's A / B operand.
_OPERAND_PLAN_KEY = {"a": "lhs_idx", "b": "rhs_idx"}
# What a producer task may not use: it runs on one warp of another kernel's CTA.
_TASK_FORBIDDEN = re.compile(
    r"cute\.arch\.(?:block_idx|grid_dim|block_dim|block_idx_in_cluster|alloc_smem|"
    r"sync_threads|barrier|warp_idx|griddepcontrol\w*|setmaxregister\w*)\b"
)
_PROGRAM_ID = "cute.arch.block_idx()[0]"
# A thread of the producer's one-warp block, and the same thread as a lane of
# a companion warp: in the consumer's block the warp's threads are not
# ``thread_idx()[0]`` 0 to 31 unless the block is 32 threads wide.
_THREAD = "cute.arch.thread_idx()[0]"
_LANE = "cute.arch.lane_idx()"
# A statement every thread of a block has to reach before one may pass.
_BLOCK_WIDE = re.compile(r"cute\.arch\.(?:sync_threads|barrier)\b")


def _fail(detail: str) -> exc.BackendUnsupported:
    return exc.BackendUnsupported("cute", f"companion pipeline: {detail}")


@dataclasses.dataclass
class _Root:
    """A rendered root: its module source and the statements the join reads."""

    source: str
    lines: list[str]
    kernel: ast.FunctionDef
    host: ast.FunctionDef
    launch: ast.Call
    plans: list[dict[str, object]]
    # The statement that gives the kernel its wrapper plans (None: it has
    # none).
    plans_node: ast.Assign | None

    @property
    def launch_args(self) -> list[ast.expr]:
        return self.launch.args[2:]

    @property
    def block(self) -> tuple[int, int, int]:
        for keyword in self.launch.keywords:
            if keyword.arg == "block":
                value = ast.literal_eval(keyword.value)
                if isinstance(value, tuple) and len(value) == 3:
                    return cast("tuple[int, int, int]", value)
        raise _fail("a root's launch names no block shape")


def _parse_root(source: str, name: str, role: str) -> _Root:
    tree = ast.parse(source)
    kernels = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
    ]
    hosts = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(kernels) != 1 or len(hosts) != 1:
        raise _fail(f"the {role} must render as one kernel and its host function")
    (kernel,), (host,) = kernels, hosts
    launches = [
        node
        for node in ast.walk(host)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_launcher"
    ]
    if (
        len(launches) != 1
        or len(launches[0].args) < 2
        or ast.unparse(launches[0].args[0]) != kernel.name
    ):
        raise _fail(f"the {role} must launch its kernel once")
    plans: list[dict[str, object]] = []
    plans_node = None
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0])
            == f"{kernel.name}._helion_cute_wrapper_plans"
        ):
            plans, plans_node = ast.literal_eval(node.value), node
    header = source.splitlines(keepends=True)[kernel.lineno - 1]
    if not (header.startswith(f"def {kernel.name}(") and header.endswith("):\n")):
        raise _fail(f"the {role} kernel's signature spans several lines")
    return _Root(
        source=source,
        lines=source.splitlines(keepends=True),
        kernel=kernel,
        host=host,
        launch=launches[0],
        plans=plans,
        plans_node=plans_node,
    )


def producer_task_module(
    source: str, name: str, tasks: int, *, lane_unroll: int = 1, rows: int = 1
) -> tuple[str, int]:
    """The producer's module with its kernel turned into the task function
    companion warps call, and the number of its launch arguments.

    The task takes its program id and the launch's anchor address ahead of the
    kernel's parameters, and names its thread as a lane of its warp.
    ``lane_unroll`` is the producer config's ``cute_lane_unroll``: a task that
    walks guarded packets issues that many lanes' loads first, and runs none
    of them for a row whose mask lets it store nothing
    (``companion_task_loads.py``).  ``rows`` is the number of consecutive
    tasks one call runs, the first of them its program id: a task whose
    lanes are one loads-first block keeps the loads of all of them in flight,
    any other runs them one after another.

    Where the task's source proves it, the module also says where the tasks
    that store nothing end (``device.PRODUCER_IDLE_END``, called as the task
    is; ``companion_task_loads.idle_end_function``): the companion role then
    passes their tickets (``idle_tails``).
    """
    root = _parse_root(source, name, "producer")
    grid = ast.unparse(root.launch.args[1])
    if root.block != (32, 1, 1) or grid != f"({tasks},)":
        raise _fail(
            "the producer must launch one warp per task on a one-dimensional "
            f"grid of its {tasks} tasks (block (32, 1, 1)); its config launches "
            f"grid {grid}, block {root.block}"
        )
    parameters = [argument.arg for argument in root.kernel.args.args]
    if root.plans or len(parameters) != len(root.launch_args):
        raise _fail("the producer's kernel takes launcher-built arguments")
    lines = root.lines
    first, last = root.kernel.lineno, root.kernel.end_lineno
    assert last is not None
    decorator = root.kernel.decorator_list[0].lineno
    if lines[decorator - 1] != "@cute.kernel\n":
        raise _fail("the producer kernel's decorator is not '@cute.kernel'")
    lines[decorator - 1] = "@cute.jit\n"
    signature = [device.PRODUCER_PID, device.PRODUCER_ANCHOR, *parameters]
    lines[first - 1] = f"def {root.kernel.name}({', '.join(signature)}):\n"
    for index in range(first, last):
        lines[index] = lines[index].replace(_PROGRAM_ID, device.PRODUCER_PID)
    lines.insert(last, f"\n{device.PRODUCER_TASK} = {root.kernel.name}\n")
    # The module's helpers run on the companion warp too: what a task cannot
    # use, no function of the module may, and a thread is a lane in each.
    task = "".join(lines).replace(_THREAD, _LANE)
    for line in task.splitlines():
        code = line.split("#", 1)[0]
        if match := _TASK_FORBIDDEN.search(code):
            raise _fail(
                f"the producer's module uses {match.group(0)}, which a task on "
                "a companion warp cannot"
            )
        if "thread_idx" in code:
            raise _fail(
                "the producer reads its thread index in a form that is not its "
                "lane on a companion warp"
            )
    task = skip_rows_that_store_nothing(task, root.kernel.name)
    task = issue_guarded_loads_first(
        task, root.kernel.name, lane_unroll, device.PRODUCER_ANCHOR
    )
    # Read off the task of one row, ahead of the pass that rewrites it for
    # several.
    task += (
        idle_end_function(task, root.kernel.name, tasks, device.PRODUCER_IDLE_END) or ""
    )
    if rows > 1:
        flight = keep_rows_in_flight(task, root.kernel.name, rows)
        if flight == task:
            flight += _task_of_rows(root.kernel.name, signature, rows)
        task = flight
    return task, len(parameters)


def _task_of_rows(name: str, signature: Sequence[str], rows: int) -> str:
    """Module lines that make the task ``rows`` calls of the function
    ``name``, one consecutive program id each."""
    pid, *rest = signature
    row = "_helion_companion_row"
    return (
        f"\n@cute.jit\ndef {name}_rows({', '.join(signature)}):\n"
        f"    for {row} in cutlass.range_constexpr({rows}):\n"
        f"        {name}({', '.join([f'{pid} + {row}', *rest])})\n"
        f"\n{device.PRODUCER_TASK} = {name}_rows\n"
    )


def idle_tails(sources: Sequence[str]) -> bool:
    """Whether every task module of ``sources`` says where its idle tasks end
    (``companion_device.companion_lines(..., idle=True)`` then passes their
    tickets)."""
    return all(
        any(
            isinstance(node, ast.FunctionDef) and node.name == device.PRODUCER_IDLE_END
            for node in ast.parse(source).body
        )
        for source in sources
    )


def producer_parameters(counts: Sequence[int]) -> list[list[str]]:
    """The joined kernel's parameters for the producers' launch arguments,
    producer by producer (``counts`` holds each producer's number): the launch
    appends them in this order (``runtime/cute/companion_launch``)."""
    names = iter(f"companion_arg_{index}" for index in range(sum(counts)))
    return [[next(names) for _ in range(count)] for count in counts]


def task_module_lines(sources: Sequence[str]) -> list[str]:
    """Module lines that load the producers' task modules
    (``companion_device.producer_module`` names them) and the launch helper."""
    return [
        "from torch._inductor.codecache import PyCodeCache as _helion_companion_code_cache\n",
        "from helion.runtime.cute.companion_launch import companion_launch as _helion_companion_launch\n",
        *(
            f"{device.producer_module(index)} = _helion_companion_code_cache.load({source!r})\n"
            for index, source in enumerate(sources)
        ),
    ]


def entry_source(
    name: str,
    producers: int,
    *,
    warps: int,
    tasks: int,
    state_bytes: int,
    apart: Sequence[tuple[ArgumentPath, ArgumentPath]] | None = None,
) -> str:
    """The joined module's entry: the host wrappers of the ``producers`` task
    modules and the consumer's (all named ``name``) as one launch that adds
    ``warps`` warps to the consumer's block.  ``apart``: the pairs of
    arguments whose storages the roots' orders rest on lying apart
    (``CompanionFacts.apart``); the launch refuses a call in which the
    storages of a pair overlap."""
    hosts = "".join(
        f"{device.producer_module(index)}.{name}, " for index in range(producers)
    )
    return (
        f"\n\ndef {ENTRY}(args, launcher):\n"
        f"    return _helion_companion_launch(\n"
        f"        launcher,\n"
        f"        ({hosts.rstrip()}),\n"
        f"        {name},\n"
        f"        args,\n"
        f"        warps={warps},\n"
        f"        tasks={tasks},\n"
        f"        state_bytes={state_bytes},\n"
        + ("" if apart is None else f"        apart={tuple(apart)!r},\n")
        + "    )\n"
    )


def worklist_refusal(facts: CompanionFacts) -> str | None:
    """Why a grouped tcgen05 worklist cannot be the consumer of ``facts``'s
    producers, or None.  Its TMA warp waits for the rows of its row operand a
    work tile reads: that is the one tensor it may read of the producers,
    written task ``r`` row ``r``, and the operand's load its one read of that
    storage.  What another warp reads, or the worklist reads through another
    tensor over the same storage, has no wait."""
    read = [tensor for producer in facts.producers for tensor in producer.shared]
    if len(read) != 1:
        return (
            "a grouped tcgen05 worklist waits for the rows of one tensor, and "
            f"this one reads {len(read)} the producers write"
        )
    if not read[0].by_row:
        return (
            f"a producer task does not write one row of {read[0].name!r}, which "
            "a grouped tcgen05 worklist waits for"
        )
    (rows,) = facts.rows
    if rows.readers != ((rows.name, rows.row_offset),) or rows.loads != 1:
        through = ", ".join(sorted(repr(name) for name, _ in rows.readers))
        return (
            f"the consumer has {rows.loads} loads of the storage of "
            f"{rows.name!r}, through {through}: a grouped tcgen05 worklist "
            "waits where its row operand loads the tensor the producer writes, "
            "and nowhere else"
        )
    return None


def _launch_names(source: str, name: str) -> list[str | None]:
    """The launch arguments of the host function ``name`` in a root's module,
    by name (None for one that is no plain name)."""
    launches = [
        node
        for host in ast.parse(source).body
        if isinstance(host, ast.FunctionDef) and host.name == name
        for node in ast.walk(host)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_launcher"
    ]
    if len(launches) != 1:
        raise _fail("a root's host function must launch once")
    return [
        argument.id if isinstance(argument, ast.Name) else None
        for argument in launches[0].args[2:]
    ]


def guard_tables(
    addresses: Sequence[CompanionAddresses],
    names: Sequence[Sequence[str | None]],
    parameters: Sequence[Sequence[str]],
) -> list[device.AddressTable]:
    """The address tables of the launch's alias guard as the joined kernel
    names them.  ``names`` holds the launch arguments of every root by host
    name, the producers' then the consumer's (``_launch_names``), and
    ``parameters`` the joined kernel's parameters for them.

    Producers that load their addresses from one tensor share its scan: an
    address of the table is then compared with what the roots other than any
    one of its readers store, and reads the most bytes any of them may."""

    def first_byte(root: int, name: str) -> str:
        if name not in names[root]:
            raise _fail(
                f"the alias guard needs {name!r} as a launch argument of the "
                "root that uses it"
            )
        parameter = parameters[root][names[root].index(name)]
        return f"cutlass.Int64({parameter}.iterator.toint())"

    tables: dict[str, device.AddressTable] = {}
    for item in addresses:
        stored = {first_byte(root, name): nbytes for root, name, nbytes in item.stored}
        table = tables.get(item.table)
        if table is None:
            first, nbytes = first_byte(item.producer, item.table), item.nbytes
        else:
            assert table.entries == item.entries, (table, item)
            first, nbytes = table.first, max(table.nbytes, item.nbytes)
            stored = {**dict(table.stored), **stored}
        tables[item.table] = device.AddressTable(
            first=first,
            entries=item.entries,
            nbytes=nbytes,
            stored=tuple(stored.items()),
        )
    return list(tables.values())


def guard_windows(
    windows: Sequence[CompanionWindows],
    names: Sequence[Sequence[str | None]],
    parameters: Sequence[Sequence[str]],
) -> list[device.GuardWindows]:
    """The windows of the launch's alias guard as the joined kernel names
    them (``guard_tables`` describes ``names`` and ``parameters``)."""

    def parameter(root: int, table: str) -> str:
        if table not in names[root]:
            raise _fail(
                f"the alias guard needs {table!r} as a launch argument of the "
                "root that reads it"
            )
        return parameters[root][names[root].index(table)]

    def base(root: int, item: CompanionWindowBase) -> device.GuardBase:
        return device.GuardBase(
            address=(
                f"cutlass.Int64({parameter(root, item.table)}.iterator.toint()) + "
                f"cutlass.Int64({item.index * item.itemsize})"
            ),
            itemsize=item.itemsize,
            divisor=item.divisor,
            scale=item.scale,
        )

    def rows(root: int, item: CompanionWindowRows | None) -> device.GuardRows | None:
        if item is None:
            return None
        return device.GuardRows(
            address=(
                f"cutlass.Int64({parameter(root, item.table)}.iterator.toint()) + "
                f"cutlass.Int64({item.first * item.itemsize})"
            ),
            itemsize=item.itemsize,
            count=item.count,
        )

    return [
        device.GuardWindows(
            mover=base(item.producer, item.mover),
            mover_elements=item.mover_elements,
            worklist=base(len(names) - 1, item.worklist),
            worklist_elements=item.worklist_elements,
            elements=item.elements,
            mover_rows=item.mover_rows,
            mover_pitch=item.mover_pitch,
            mover_live=rows(item.producer, item.mover_live),
            worklist_rows=item.worklist_rows,
            worklist_pitch=item.worklist_pitch,
            worklist_live=rows(len(names) - 1, item.worklist_live),
        )
        for item in windows
    ]


def _sole(nodes: Sequence[ast.stmt], what: str) -> ast.stmt:
    if len(nodes) != 1:
        raise _fail(f"the consumer's kernel holds {len(nodes)} of {what}")
    return nodes[0]


def _assignments(node: ast.AST, name: str) -> list[ast.stmt]:
    return [
        item
        for item in ast.walk(node)
        if isinstance(item, ast.Assign)
        and len(item.targets) == 1
        and isinstance(item.targets[0], ast.Name)
        and item.targets[0].id == name
    ]


def _enclosing_body(node: ast.AST, statement: ast.stmt) -> list[ast.stmt] | None:
    for field in ("body", "orelse"):
        body = getattr(node, field, None)
        if not isinstance(body, list):
            continue
        if statement in body:
            return body
        for child in body:
            found = _enclosing_body(child, statement)
            if found is not None:
                return found
    return None


def _waits_before(kernel: ast.FunctionDef, anchor: ast.stmt) -> bool:
    """Whether every path to ``anchor`` passes a grid-dependency wait: a wait
    statement ahead of ``anchor`` in a body that holds ``anchor`` after it."""
    for statement in ast.walk(kernel):
        if (
            isinstance(statement, ast.Expr)
            and ast.unparse(statement) == device.DEPENDENCY_WAIT
            and statement.lineno < anchor.lineno
        ):
            body = _enclosing_body(kernel, statement)
            assert body is not None
            if any(
                node is anchor
                for later in body[body.index(statement) + 1 :]
                for node in ast.walk(later)
            ):
                return True
    return False


def _resident_grid_plans(plans: list[dict[str, object]]) -> list[dict[str, object]]:
    """The wrapper plans of a worklist whose launch carries an alias guard.
    The guard's barriers end once every CTA of the grid has started
    (``companion_device``, Alias guard), so the plan that sizes the grid asks
    for one the device holds at once (``RESIDENT_GRID_PLAN_KEY``): the
    worklist's own count of SMs over the CTAs of a cluster is above what a
    device holds of clusters larger than a pair, and the clusters past that
    would wait for the first ones to end, which wait for them."""
    grids = [
        plan
        for plan in plans
        if plan.get("kind") == "tcgen05_grouped_static_persistent"
    ]
    if len(grids) != 1:
        raise _fail(
            "an alias guard needs the consumer's whole grid on the device at "
            f"once, and {len(grids)} of its wrapper plans size a grid"
        )
    (grid,) = grids
    if grid.get("scheduler_mode") == Tcgen05GroupedSchedulerMode.RUNTIME_CLC.value:
        raise _fail(
            "an alias guard needs the consumer's whole grid on the device at "
            "once, and a CLC worklist launches a cluster per work item"
        )
    return [
        {**plan, RESIDENT_GRID_PLAN_KEY: True} if plan is grid else plan
        for plan in plans
    ]


def _indent(lines: list[str], spaces: int) -> list[str]:
    return [" " * spaces + line + "\n" for line in lines]


def join_roots(
    consumer_source: str,
    producers: Sequence[tuple[str, int]],
    *,
    name: str,
    shared: str,
    tasks: int,
    warps: int,
    chunk: int,
    rows: int = 1,
    addresses: Sequence[CompanionAddresses] = (),
    windows: Sequence[CompanionWindows] = (),
) -> tuple[str, str, list[dict[str, object]]]:
    """The consumer's module with the companion pipeline joined in: its
    source, the name of its kernel and its wrapper plans.  ``producers`` holds
    each producer's task module and number of launch arguments
    (``producer_task_module``); ``shared`` is the tensor whose rows the
    consumer waits for; ``addresses`` are the address tables of the launch's
    alias guard (``CompanionFacts.addresses``) and ``windows`` the flat
    tensors two roots store, which it compares (``CompanionFacts.windows``)."""
    root = _parse_root(consumer_source, name, "consumer")
    kernel, lines = root.kernel, root.lines
    block = root.block
    if block[0] != 32 or block[2] != 1:
        raise _fail("the consumer must launch warps of 32 threads")
    threads = 32 * (block[1] + warps)
    if threads > 1024:
        raise _fail(f"{block[1]} + {warps} warps exceed a block's 1024 threads")

    # The row operand: the worklist's operand whose tiles run along M.
    tiles = [
        statement
        for operand in ("gA_tma", "gB_tma")
        for statement in _assignments(kernel, operand)
        if isinstance(statement, ast.Assign)
        and isinstance(call := statement.value, ast.Call)
        and ast.unparse(call.func) == "cute.local_tile"
        and len(call.args) == 3
        and ast.unparse(call.args[2]) == "(tcgen05_grouped_cta_tile_idx_m, None)"
    ]
    tile = _sole(tiles, "row-operand tiles of a grouped tcgen05 worklist")
    assert isinstance(tile, ast.Assign) and isinstance(tile.value, ast.Call)
    assert isinstance(tile.targets[0], ast.Name)
    operand = tile.targets[0].id[1].lower()
    shape = ast.literal_eval(tile.value.args[1])
    row_tile = shape[0]
    # The plan that builds the tile's TMA tensor names the launch arguments of
    # the worklist's A and B operands (the kernel's lhs and rhs in M,N
    # orientation, swapped in N,M).
    descriptors = {
        node.id for node in ast.walk(tile.value.args[0]) if isinstance(node, ast.Name)
    }
    plan = next(
        (
            plan
            for plan in root.plans
            if _OPERAND_PLAN_KEY[operand] in plan
            and descriptors & set(cast("list[str]", plan.get("kernel_args", ())))
        ),
        None,
    )
    if plan is None:
        raise _fail("the consumer's wrapper plans do not name its operands")
    index = plan[_OPERAND_PLAN_KEY[operand]]
    arguments = root.launch_args
    if not (
        isinstance(index, int)
        and index < len(arguments)
        and isinstance(argument := arguments[index], ast.Name)
        and argument.id == shared
    ):
        raise _fail(
            f"the consumer's row operand is not {shared!r}, the tensor a "
            "producer writes"
        )
    parameters = [argument.arg for argument in kernel.args.args]
    row_parameter = parameters[index]
    allowed = re.compile(
        rf"^\s*tcgen05_grouped_tensormap_(?:{operand}_base|real_{operand}) = "
    )
    assert kernel.end_lineno is not None
    for line in lines[kernel.lineno : kernel.end_lineno]:
        code = line.split("#", 1)[0]
        if re.search(rf"\b{re.escape(row_parameter)}\b", code) and not allowed.match(
            code
        ):
            raise _fail(
                f"the consumer reads {shared!r} outside its row TensorMap: "
                f"{code.strip()[:80]}"
            )

    # The wait: before the tile's first operand load, where the TMA warp has
    # the tile's group start, M tile index and group extent.
    anchor = _sole(_assignments(kernel, "gA_tma"), "operand tile bindings")
    body = _enclosing_body(kernel, anchor)
    assert body is not None
    known = {
        target.id
        for statement in body[: body.index(anchor)]
        if isinstance(statement, ast.Assign)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }
    needed = {
        "tcgen05_grouped_global_m_start",
        "tcgen05_grouped_cta_tile_idx_m",
        "tcgen05_grouped_problem_m",
    }
    if not needed <= known:
        raise _fail(
            "the consumer's TMA warp does not bind " + ", ".join(sorted(needed - known))
        )
    first_row = (
        "tcgen05_grouped_global_m_start + tcgen05_grouped_cta_tile_idx_m * "
        f"cutlass.Int32({row_tile})"
    )
    if any("row_placement_slots" in plan for plan in root.plans):
        # A placed group can begin before the row operand. Those TMA rows
        # are zero-filled and have no producer ticket or count word.
        first_row = f"max({first_row}, cutlass.Int32(0))"
    tile_end = (
        "(tcgen05_grouped_cta_tile_idx_m + cutlass.Int32(1)) * "
        f"cutlass.Int32({row_tile})"
    )
    # A TensorMap offset by the global row start spans the allocation.
    # Its last box can read rows the mover is writing for the next group,
    # even though the store drops them. Only a per-group map zero-fills
    # that tail. wait_lines clips either interval to the producer's tasks.
    if "tcgen05_grouped_global_m_start" not in descriptors:
        tile_end = f"min({tile_end}, tcgen05_grouped_problem_m)"
    end_row = f"tcgen05_grouped_global_m_start + {tile_end}"
    # A consumer launched as a programmatic dependent waits for the kernel
    # before it in the roles that touch global memory.  The code joined in
    # runs on threads and at places of its own, so it waits itself (the TMA
    # warp ahead of its tiles, only where the role has not waited by then).
    dependent = f"{kernel.name}._helion_cute_use_pdl = True\n" in lines
    # The TMA warp's loop over its work tiles: what its waits know of the
    # launch is computed once ahead of it.
    loops = [
        loop
        for loop in ast.walk(kernel)
        if isinstance(loop, ast.While) and anchor in loop.body
    ]
    loop = _sole(loops, "loops over the TMA warp's work tiles")
    assert loop.end_lineno is not None
    setup = _indent(
        device.wait_setup_lines(
            chunk=chunk,
            tasks=tasks,
            dependent=dependent and not _waits_before(kernel, loop),
            warps=warps,
            guard=len(producers) if addresses or windows else 0,
        ),
        loop.col_offset,
    )
    wait = _indent(
        device.wait_lines(
            first_row=first_row,
            end_row=end_row,
            chunk=chunk,
            tasks=tasks,
            dependent=False,
            warps=warps,
        ),
        anchor.col_offset,
    )

    # The per-warp register split is sized for the consumer's own warps: with
    # the companion warps the launch keeps one allocation for every thread.
    splits = [
        statement
        for statement in ast.walk(kernel)
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and ast.unparse(statement.value.func).startswith("cute.arch.setmaxregister_")
    ]

    arguments_by_producer = producer_parameters([count for _, count in producers])
    launch_names = (
        [
            *(_launch_names(source, name) for source, _ in producers),
            [
                argument.id if isinstance(argument, ast.Name) else None
                for argument in arguments
            ],
        ]
        if addresses or windows
        else []
    )
    guard = guard_tables(addresses, launch_names, [*arguments_by_producer, parameters])
    compared = guard_windows(
        windows, launch_names, [*arguments_by_producer, parameters]
    )
    role = device.companion_lines(
        first_warp=block[1],
        warps=warps,
        chunk=chunk,
        tasks=tasks,
        producers=arguments_by_producer,
        dependent=dependent,
        rows=rows,
        guard=guard,
        windows=compared,
        idle=idle_tails([source for source, _ in producers]),
    )

    # Apply bottom-up: line numbers above an edit stay valid.
    edits: list[tuple[int, int, list[str]]] = [
        (kernel.end_lineno, kernel.end_lineno, _indent(role, kernel.col_offset + 4)),
        (anchor.lineno - 1, anchor.lineno - 1, wait),
        (loop.lineno - 1, loop.lineno - 1, setup),
    ]
    plans = root.plans
    if addresses or windows:
        plans = _resident_grid_plans(plans)
        assert root.plans_node is not None and root.plans_node.end_lineno is not None
        edits.append(
            (
                root.plans_node.lineno - 1,
                root.plans_node.end_lineno,
                [f"{kernel.name}._helion_cute_wrapper_plans = {plans!r}\n"],
            )
        )
    for statement in splits:
        assert statement.end_lineno is not None
        edits.append(
            (
                statement.lineno - 1,
                statement.end_lineno,
                [" " * statement.col_offset + "pass\n"],
            )
        )
    # The CTA's arrival, ahead of the kernel's first block-wide sync.
    syncs = [
        statement
        for statement in kernel.body
        if isinstance(statement, ast.Expr)
        and ast.unparse(statement) == "cute.arch.sync_threads()"
    ]
    if not syncs:
        raise _fail("the consumer's kernel has no block-wide sync to count from")
    # The companion warps take none of the consumer's warp roles: they run
    # the kernel's top level down to their own role, at its end.  A
    # block-wide sync on the way would hold them until the consumer's warps
    # arrive there, which wait for the rows the companion warps have not
    # moved (a one-CTA worklist meets so before it frees its tensor memory).
    roles = [
        statement
        for statement in kernel.body
        if statement.end_lineno is not None
        and statement.lineno <= loop.lineno <= statement.end_lineno
    ]
    role_end = _sole(roles, "warp roles that hold the TMA warp's loop").end_lineno
    assert role_end is not None
    if any(
        statement.lineno > role_end and _BLOCK_WIDE.search(ast.unparse(statement))
        for statement in kernel.body
        if not isinstance(statement, ast.If)
    ):
        raise _fail(
            "the consumer's kernel meets at a block-wide sync behind its warp "
            "roles (a one-CTA worklist): the companion warps would wait there "
            "for the warps that wait for their rows"
        )
    line = syncs[0].lineno - 1
    edits.append(
        (
            line,
            line,
            _indent(device.arrival_lines(dependent=dependent), kernel.col_offset + 4),
        )
    )
    user = len(arguments)
    signature = [
        *parameters[:user],
        *(argument for names in arguments_by_producer for argument in names),
        device.STATE,
        *parameters[user:],
    ]
    edits.append(
        (
            kernel.lineno - 1,
            kernel.lineno,
            [f"def {kernel.name}({', '.join(signature)}):\n"],
        )
    )
    decorator = kernel.decorator_list[0].lineno - 1
    prelude = [*task_module_lines([source for source, _ in producers]), "\n"]
    edits.append((decorator, decorator, prelude))
    for first, last, new in sorted(edits, key=lambda edit: -edit[0]):
        lines[first:last] = new
    source = "".join(lines) + entry_source(
        name,
        len(producers),
        warps=warps,
        tasks=tasks,
        state_bytes=device.state_bytes(tasks, chunk),
    )
    return source, kernel.name, plans


def generate_companion_pipeline(
    func: HostFunction, config: Config, emit_repro_caller: bool
) -> ast.Module:
    from ..generate_ast import emit_main_def

    env = CompileEnvironment.current()
    state = companion_state_of(env.config_spec)
    if state is None or state.roots is None:
        raise _fail("this kernel's roots are not producers and their consumer")
    if not env.storage_facts_enforced:
        # The roots' stores lie apart by what the bind proved of its call's
        # arguments (``_stores_lie_apart``): a module whose calls are not
        # asked which of their tensors share memory cannot rest on that.
        raise _fail(
            "its calls are not asked which of their tensors share memory, "
            "and the join rests on the stores of its roots lying apart"
        )
    facts, roots = state.facts, state.roots
    warps, chunk, rows = (
        config.config[key] for key in (WARPS_KEY, CHUNK_KEY, ROWS_KEY)
    )
    assert isinstance(warps, int) and isinstance(chunk, int) and isinstance(rows, int)
    *producer_configs, consumer_config = cast(
        "list[dict[str, object]]", config.config[CONFIGS_KEY]
    )
    with env.suspend():
        producer_sources = [
            root.to_code(Config.from_dict(item))
            for root, item in zip(roots.producers, producer_configs, strict=True)
        ]
        consumer_source = roots.consumer.to_code(Config.from_dict(consumer_config))
        plans = list(cute_env_state(roots.consumer.env).resolved_wrapper_plans)
    # The roots are device functions of one kernel: each root's render has
    # handed its own to this kernel's.
    refuse_reductions_left_in_a_kernel(rendered_lane_reduces())
    producers = []
    for producer_source, item in zip(producer_sources, producer_configs, strict=True):
        lane_unroll = item.get("cute_lane_unroll", 1)
        assert isinstance(lane_unroll, int)
        producers.append(
            producer_task_module(
                producer_source,
                func.name,
                facts.tasks,
                lane_unroll=lane_unroll,
                rows=rows,
            )
        )
    # The offer admits a consumer that reads one tensor of the producers
    # (``worklist_refusal``, ``companion_block_scaled.block_scaled_refusal``).
    (shared,) = (
        tensor.name for producer in facts.producers for tensor in producer.shared
    )
    if any(plan.get("kind") == "block_scaled_mma" for plan in plans):
        # A stub root under a wrapper plan: the plan is what is joined.
        from .companion_block_scaled import join_block_scaled

        source, kernel_name, plans = join_block_scaled(
            consumer_source,
            producers,
            name=func.name,
            facts=facts,
            warps=warps,
            chunk=chunk,
            rows=rows,
        )
    else:
        source, kernel_name, plans = join_roots(
            consumer_source,
            producers,
            name=func.name,
            shared=shared,
            tasks=facts.tasks,
            warps=warps,
            chunk=chunk,
            rows=rows,
            addresses=facts.addresses,
            windows=facts.windows,
        )

    parameters = [
        argument.arg for argument in (*func.args.posonlyargs, *func.args.args)
    ]
    native_module = "_helion_companion_native"
    while native_module in parameters:
        native_module += "_"
    host = func.codegen_function_def(
        [
            statement_from_string(
                f"return {native_module}.{ENTRY}(({', '.join(parameters)},), _launcher)"
            )
        ]
    )
    kernel = f"{native_module}.{kernel_name}"
    metadata: dict[str, object] = {
        "warps": warps,
        "chunk": chunk,
        "tasks": facts.tasks,
        "shared": shared,
        "producers": len(producers),
    }
    if facts.addresses:
        # The address tables the launch checks before any root stores.
        metadata["guard"] = sorted({item.table for item in facts.addresses})
    if facts.windows:
        # The flat tensors two roots store, whose windows it compares.
        metadata["windows"] = sorted(item.name for item in facts.windows)
    result = ast.Module(
        body=[
            *func.codegen_imports(),
            statement_from_string("from torch._inductor.codecache import PyCodeCache"),
            statement_from_string(f"{native_module} = PyCodeCache.load({source!r})"),
            statement_from_string(
                f"{kernel}._helion_cute_source_hash = {hashlib.sha256(source.encode()).hexdigest()!r}"
            ),
            host,
            statement_from_string(f"{func.name}._helion_cute_kernels = ({kernel},)"),
            statement_from_string(
                f"{func.name}._helion_cute_companion_pipeline = {metadata!r}"
            ),
            *(
                [func.codegen_call_function(), emit_main_def()]
                if emit_repro_caller
                else []
            ),
        ],
        type_ignores=[],
    )
    prepend_missing_imports(result)
    cute_env_state(env).resolved_wrapper_plans = plans
    return result
