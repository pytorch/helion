"""Device protocol of the CuTe companion pipeline, as kernel source lines.

One launch runs the roots: the consumer's CTAs carry extra *companion* warps
that run the producers' tasks.  The protocol is independent of what any root
computes:

* **Ticket.**  A launch-wide counter hands out chunks of ``chunk`` consecutive
  tasks in ascending order.  Lane 0 of a companion warp claims a ticket (one
  atomic add) and broadcasts it to its warp; the warp runs the chunk's tasks
  and claims again until the tickets are used up.  The producers share the
  task space (task ``r`` is each one's work for row ``r``), so a warp runs
  every producer's task of a row before the next row: a row is complete as a
  whole, and one ticket and one count serve any number of producers.  With
  ``rows`` above one a warp takes the chunk's tasks that many at a time, and
  a producer's task is its work for all of them
  (``companion_task_loads.keep_rows_in_flight``): every producer's work for
  the rows before the next rows.
* **Count.**  One word per ``COUNT_TICKETS`` consecutive tickets: how many of
  them are complete.  After a chunk's stores the warp fences (the consumer
  reads through the async proxy, another CTA may read) and lane 0 adds one to
  the ticket's word with release semantics.
* **Wait.**  Before the consumer's TMA warp loads a work tile it spins on the
  words of the tickets that cover the rows the tile reads: an acquire load of
  one word per lane and a warp vote, so a tile reads its words in one turn
  whatever the chunk (a turn is a trip to memory, which the tile's loads
  stand behind: a word per ticket cost a 256-row tile two turns at a chunk of
  four rows and eight at one row, 45 us over a call of 2,688 such tiles).  A
  lane has acquired the word it loaded, not its neighbours': behind the last
  turn the warp meets at a barrier, which orders every lane behind the
  stores each of them saw counted, and only then fences and loads the tile.
  A wait depends only on companion work, which waits for nothing, so no
  config can deadlock.
* **Launch values and the last claim.**  What a wait knows of its launch (the
  launch number, what a complete word holds) is the same for every tile, so a
  consumer whose TMA warp loops over its tiles computes it once ahead of the
  loop (``wait_setup_lines``).  That consumer's waits also end for good once
  every companion warp has drawn its last, failed claim: a warp claims again
  only behind its ticket's stores and count, so the ticket then says that
  every row is written.  Every lane of a turn reads the ticket beside its
  word (an acquire of the 64 bits the claims release, in flight with the
  word's), and once every lane has read the last claim the warp's tiles wait
  for nothing.
* **Idle tails** (``idle``).  A task space is sized for the rows a launch
  may hold: a launch with fewer still draws the tickets of the rows past
  them, a claim and a count each, and while a warp draws them it moves
  nothing (a slab of four planes that holds a quarter of its rows spends
  three tickets in four that way).  Where every producer's task module says
  where the tasks that store nothing end (``PRODUCER_IDLE_END``: from a task
  whose mask is off to the end of its plane, ``companion_task_loads.py``), a
  warp asks before it runs a ticket.  A ticket inside such a tail runs no
  task: the warp raises the launch's ticket to the tail's end (an atomic
  maximum) and counts its own ticket and the tickets the maximum passed,
  which no warp can claim any more, a word at a time.  Every ticket is still
  counted once and every warp still ends with one failed claim, so the
  ticket and the count words hold what they hold without idle tails, and
  the waits read them as before.
* **Alias guard** (``guard``, the address tables of ``AddressTable``).  A
  producer that reads memory at addresses it loads (a stack tensor) may read
  what another root stores when that root stores into the caller's storage:
  the roots then have the order the program states, and nothing but the
  addresses says whether they do.  So the launch looks.  Before any task the
  lanes of every companion warp read a share of each table and compare every
  address with the storage the other roots write; a warp that finds one
  inside raises the launch's alias word, and every warp counts its arrival in
  the guard word.  Behind the last arrival the alias word is the launch's
  answer, the same for every thread.

  - No address names that storage: the launch runs as without a guard.
  - One does: the launch runs the roots in the order of the source.  Every
    companion warp runs its share of the first producer's tasks and counts
    its arrival, behind the last arrival its share of the next producer's,
    and so on; behind its share of the last producer's a warp counts its
    arrival and draws the tickets, with no task left to run.

  Two roots may also store into one flat tensor of the caller, each rows
  from a base the launch reads (``GuardWindows``: a producer that saves its
  rows and a worklist that stores a window of its program).  Neither loads
  the tensor, so the stores need no order where the two windows are apart,
  and nothing but the two bases says whether they are.  The check compares
  them with the tables: windows that meet, a field of the worklist that is
  negative or whose rows would end past the tensor (the worklist stores
  what lies inside the tensor of them, not a whole window), or a base of the
  producer that is negative or whose rows would not end inside the tensor
  (its store places them in the kernel's index type, which holds the
  tensor's elements; an Int32 one wraps past them) raise the alias word as
  an address inside a store does.
  A window is the rows its root can store: where every store of a root is
  masked by a row count the launch reads (``GuardRows``: a producer's tasks
  below an integer, a worklist's rows below its layout's largest), the
  check reads that too, so a tensor laid out for the rows of the call takes
  both.  An integer of a worklist's layout that is negative or past the
  worklist's rows raises the alias word as well: its group has rows
  outside the window.

  A consumer's first tile (and its first store) stands behind the answer:
  ahead of its tiles the TMA warp waits for the arrivals of the check and,
  where an address names the storage, for those of the last producer, which
  say that every task has run (``gate_lines``).  The waits of its tiles then
  end as in any launch.  A gate depends only on companion work, which waits
  for nothing a consumer does.  The guard costs a launch that has it one
  barrier of the companion warps ahead of the first task; a launch without
  address tables has none of these lines.  The guard's barriers end only
  once every CTA of the launch has started, so its grid must be one the
  device holds at once: the join has the worklist's host wrapper bound the
  grid by the clusters the driver says are co-resident (fewer than the SMs
  over the CTAs of a cluster for clusters above a pair), and joins no guard
  to a grid of a cluster per work item
  (``companion_codegen._resident_grid_plans``).  That count is the
  device's alone: two guarded launches at once on one device (two streams)
  would each wait for a grid the other holds a part of.  Blocks are
  dispatched in the order of the launches, which lets the first one fill
  and end, but nothing promises that order: the caller runs such launches
  one after another, as launches of one stream are.  And it is the whole
  device's: the host wrapper asks for the device, not for the context of
  the launch, so in a context that holds a part of the device's SMs (a
  green context, an MPS limit on the active threads) fewer clusters may be
  resident than the grid has, and a guarded launch then waits for blocks
  that never start.  A guarded launch is for a context with the whole
  device.  The launches without a guard need no such grid: their waits
  stand behind the companion warps of the CTAs that run.
* **Launch state** (``companion_launch.py`` owns the tensor): words 0-1 the
  ticket, 2-3 the arrivals, 8-9 the guard's arrivals, 10-11 its alias word
  (4-7 and 12-15 are spare), then the count words from word
  ``COUNTS_WORD``.  It is
  zero before the first launch and nothing resets it, neither the host nor a
  launch: a CUDA graph replays the launch with no host work.  The launches
  that share a state run one after another.  A consumer launched as a
  programmatic dependent starts under the kernel before it, which may be the
  previous launch of the same state: every piece of this protocol that a
  thread can reach first waits for the grid dependency before it touches the
  state (``dependent=True``).
* **Epoch.**  Thread 0 of every CTA counts its arrival before the kernel's
  first block-wide sync; ``(arrivals - 1) // CTAs`` is then the same launch
  number (the epoch) in every CTA, because the launches that share a state
  run one after another.  Every launch completes every ticket, so a word is
  complete when it holds ``epoch + 1`` times its tickets, and a launch's
  tickets are counted from ``epoch * claims``, where ``claims`` (the tickets
  plus one failed claim per companion warp) is what every launch draws.  The
  guard word counts the same arrivals in every launch (one per companion
  warp for the check and one per producer; a launch that finds no alias adds
  the producers' at once at its end), and the alias word holds the last
  launch that found one (``epoch + 1``, a maximum).

The functions return lines at indentation 0; the generator indents them.
"""

from __future__ import annotations

import dataclasses
import textwrap
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

# int32 words of the launch state.
TICKET_WORD = 0
ARRIVALS_WORD = 2
GUARD_WORD = 8
ALIAS_WORD = 10
COUNTS_WORD = 16
# Tickets a count word serves, and the lanes of a warp (a turn of a wait
# reads a word per lane).
COUNT_TICKETS = 32
_LANES = 32

# How the names begin that the join gives the roots' kernels (parameters and
# variables) and modules: it joins no kernel that has a name of its own
# beginning so (``companion_pipeline.analyze_companion_roots``).
OWN_NAMES = ("companion_", "_helion_companion_")
STATE = "companion_state"
# The first producer's task module (``producer_module`` names the others').
PRODUCER_MODULE = "_helion_companion_producer"
PRODUCER_TASK = "_helion_companion_task"
PRODUCER_PID = "_helion_companion_pid"
# An address every thread of the launch may read a packet from without using
# it (the launch state): where a task points a load it issues ahead of the
# check that it is wanted (``companion_task_loads.py``).
PRODUCER_ANCHOR = "_helion_companion_anchor"
# A task module's function that says where the tasks that store nothing end:
# called as the task is, it returns its task where that one may store, and
# otherwise the end of the tasks from it on that store nothing.
PRODUCER_IDLE_END = "_helion_companion_idle_end"

_I32 = "cutlass.Int32"
_I64 = "cutlass.Int64"
_U32 = "cutlass.Uint32"
_GMEM = "cute.AddressSpace.gmem"
_STATE_ADDR = f"{_I64}({STATE}.iterator.toint())"


@dataclasses.dataclass(frozen=True)
class AddressTable:
    """Addresses a producer reads memory at and the storage other roots
    write, which none of them may name (module docstring, Alias guard)."""

    # ``Int64`` expression of the joined kernel: where the table's first
    # entry lies.  The entries are consecutive 64-bit addresses.
    first: str
    entries: int
    # Bytes a read may touch from an address.
    nbytes: int
    # The storage: an ``Int64`` expression of its first byte, and its bytes.
    stored: tuple[tuple[str, int], ...]


@dataclasses.dataclass(frozen=True)
class GuardBase:
    """The first element of a root's rows in a flat tensor, as the joined
    kernel reads it: ``(value // divisor) * scale`` of the integer at
    ``address``.  A producer's base counts elements: its ``scale`` is 1."""

    # ``Int64`` expression of the joined kernel: where the integer lies, and
    # its bytes (4 or 8).
    address: str
    itemsize: int
    divisor: int
    scale: int


@dataclasses.dataclass(frozen=True)
class GuardRows:
    """The rows of its window a root can store, as the joined kernel reads
    them: those below the largest of ``count`` consecutive integers from
    ``address`` on.  A producer's limit that is negative reads as zero; an
    integer of a worklist's layout that is negative, or past the worklist's
    rows, raises the hit."""

    # ``Int64`` expression of the joined kernel: where the first integer
    # lies, and the bytes of one (4 or 8).
    address: str
    itemsize: int
    count: int


@dataclasses.dataclass(frozen=True)
class GuardWindows:
    """The windows of one flat tensor that a producer and the consumer
    store (module docstring, Alias guard), in elements of the tensor."""

    # The producer's rows: from its base, this many elements, which end
    # inside the tensor's ``elements`` or the check raises the hit.
    mover: GuardBase
    mover_elements: int
    # The worklist's rows: from its base, this many elements, which end
    # inside the tensor's ``elements`` or the check raises the hit.
    worklist: GuardBase
    worklist_elements: int
    elements: int
    # The rows each root can store, where its stores say (None: every row):
    # the producer's are ``mover_rows`` of ``mover_pitch`` elements, the
    # worklist's ``worklist_rows`` of ``worklist_pitch``.
    mover_rows: int = 0
    mover_pitch: int = 0
    mover_live: GuardRows | None = None
    worklist_rows: int = 0
    worklist_pitch: int = 0
    worklist_live: GuardRows | None = None


def producer_module(index: int) -> str:
    """The name the joined module loads producer ``index``'s task module
    under."""
    return PRODUCER_MODULE if index == 0 else f"{PRODUCER_MODULE}_{index}"


def tickets(tasks: int, chunk: int) -> int:
    return -(-tasks // chunk)


def count_words(tasks: int, chunk: int) -> int:
    """The words that count the complete tickets."""
    return -(-tickets(tasks, chunk) // COUNT_TICKETS)


def state_bytes(tasks: int, chunk: int) -> int:
    """Bytes of the launch state, a whole number of 64-byte lines."""
    return -(-4 * (COUNTS_WORD + count_words(tasks, chunk)) // 64) * 64


def _lines(template: str, **values: object) -> list[str]:
    """``template`` (indented source with ``{name}`` fields) as lines at
    indentation 0."""
    return textwrap.dedent(template).strip("\n").format(**values).splitlines()


def _word_ptr(dtype: str, address: str, word: int) -> str:
    return f"cute.make_ptr({dtype}, {address} + {_I64}({4 * word}), {_GMEM})"


def _count_address(address: str, word: str) -> str:
    return f"{address} + {_I64}({4 * COUNTS_WORD}) + {_I64}({word}) * {_I64}(4)"


def _count_ptr(address: str, word: str) -> str:
    return f"cute.make_ptr({_U32}, {_count_address(address, word)}, {_GMEM})"


def _ctas_lines(prefix: str) -> list[str]:
    """``{prefix}_ctas``: the CTAs of the launch."""
    return _lines(
        """
        {p}_grid = cute.arch.grid_dim()
        {p}_ctas = {i64}({p}_grid[0] * {p}_grid[1] * {p}_grid[2])
        """,
        p=prefix,
        i64=_I64,
    )


def _epoch_lines(prefix: str, address: str) -> list[str]:
    """``{prefix}_epoch``: the launch number, the same in every CTA."""
    return _ctas_lines(prefix) + _lines(
        """
        {p}_epoch = (cute.arch.load({arrivals}, {i64}, sem="acquire", scope="gpu") - {i64}(1)) // {p}_ctas
        """,
        p=prefix,
        i64=_I64,
        arrivals=_word_ptr(_I64, address, ARRIVALS_WORD),
    )


DEPENDENCY_WAIT = "cute.arch.griddepcontrol_wait()"


def _task_call(index: int, arguments: list[str]) -> str:
    """Producer ``index``'s task of ``companion_task``, with its launch
    ``arguments``."""
    return (
        f"{producer_module(index)}.{PRODUCER_TASK}"
        f"({', '.join(['companion_task', 'companion_addr', *arguments])})"
    )


def _idle_lines(
    *,
    chunk: int,
    tasks: int,
    producers: list[list[str]],
    claim: str,
    work: list[str],
) -> list[str]:
    """A ticket of the companion role where the producers' task modules say
    where their idle tasks end (module docstring, Idle tails): ``work`` (the
    ticket's tasks, its fences, its count and the next claim, ``claim``)
    unless the ticket lies in a tail of tasks no producer stores anything
    for."""
    count = tickets(tasks, chunk)
    ends = [
        f"{producer_module(index)}.{PRODUCER_IDLE_END}"
        f"({', '.join(['companion_first', 'companion_addr', *arguments])})"
        for index, arguments in enumerate(producers)
    ]
    end = ends[0] if len(ends) == 1 else f"min({', '.join(ends)})"
    # What the launch's ticket held, counted from the launch's first ticket.
    raised = f"companion_base + {_I64}(companion_skip)"
    passed = f'cute.arch.atomic_max(companion_ticket_ptr, {raised}, sem="relaxed", scope="gpu") - companion_base'
    # Tickets whose every task lies inside the tail: the ticket that holds
    # the tail's end runs, unless the tail ends with the tasks.  The maximum
    # returns what the launch's ticket held, which is past the warp's own
    # ticket: the tickets from there to the tail's end are the ones no warp
    # has drawn, and none can draw them now.  Nothing was stored for any of
    # these tickets, so the maximum and their counts release nothing: the
    # warp's next claim follows them without a barrier between two counts.
    return _lines(
        """
        companion_idle = {end}
        companion_skip = {i32}({count}) if companion_idle >= {i32}({tasks}) else companion_idle // {i32}({chunk})
        if companion_skip > companion_ticket:
            if companion_lane == {i32}(0):
                companion_mine = {i32}({passed})
                cute.arch.atomic_add({own}, {u32}(1), sem="relaxed", scope="gpu")
                for companion_word in range(companion_mine // {i32}({per}), (companion_skip + {i32}({last})) // {i32}({per})):
                    companion_gain = min(companion_skip, (companion_word + {i32}(1)) * {i32}({per})) - max(companion_mine, companion_word * {i32}({per}))
                    if companion_gain > {i32}(0):
                        cute.arch.atomic_add({word}, {u32}(companion_gain), sem="relaxed", scope="gpu")
                companion_ticket = {claim}
        else:
        """,
        i32=_I32,
        u32=_U32,
        end=end,
        count=count,
        tasks=tasks,
        chunk=chunk,
        passed=passed,
        claim=claim,
        per=COUNT_TICKETS,
        last=COUNT_TICKETS - 1,
        own=_count_ptr(
            "companion_addr", f"companion_ticket // {_I32}({COUNT_TICKETS})"
        ),
        word=_count_ptr("companion_addr", "companion_word"),
    ) + ["    " + line for line in work]


def _guard_words_lines(
    root: str, address: str, *, warps: int, stages: int
) -> list[str]:
    """What a thread knows of its launch's alias guard, as ``{root}_guard_*``:
    the pointers of the guard's two words, the companion warps of the launch
    (``warps``), what the guard word held before the launch (``base``) and
    what the alias word holds once the launch has found an alias
    (``launch``).  ``stages`` is the number of producers.  ``{root}_ctas``
    and ``{root}_epoch`` are bound."""
    guard = f"{root}_guard"
    base = f"{root}_epoch * ({guard}_warps * {_I64}({1 + stages}))"
    launch = f"{root}_epoch + {_I64}(1)"
    return [
        f"{guard}_ptr = {_word_ptr(_I64, address, GUARD_WORD)}",
        f"{guard}_alias_ptr = {_word_ptr(_I64, address, ALIAS_WORD)}",
        f"{guard}_warps = {root}_ctas * {_I64}({warps})",
        f"{guard}_base = {base}",
        f"{guard}_launch = {launch}",
    ]


def _guard_arrivals_lines(root: str, arrivals: str) -> list[str]:
    """Spin until the guard word counts ``arrivals`` (an ``Int64``
    expression) of this launch."""
    return _lines(
        """
        {p}_open = cutlass.Boolean(False)
        while not {p}_open:
            {p}_seen = cute.arch.load({p}_ptr, {i64}, sem="acquire", scope="gpu") - {p}_base
            {p}_open = cute.arch.vote_all_sync({p}_seen >= {arrivals})
        """,
        p=f"{root}_guard",
        i64=_I64,
        arrivals=arrivals,
    )


_GUARD_ARRIVAL = _lines(
    """
    if companion_lane == {i32}(0):
        cute.arch.atomic_add(companion_guard_ptr, {i64}(1), sem="release", scope="gpu")
    """,
    i32=_I32,
    i64=_I64,
)


def _guard_lines(
    *,
    first_warp: int,
    warps: int,
    tasks: int,
    producers: list[list[str]],
    rows: int,
    guard: Sequence[AddressTable],
    windows: Sequence[GuardWindows] = (),
) -> list[str]:
    """The alias guard of the companion role (module docstring), ahead of its
    first claim: the check of the address tables and of the ``windows`` two
    roots store, the barrier behind it and, where an address names what
    another root stores or two windows meet, the producers' tasks in the
    order of the source.  ``companion_guard_aliased`` says which launch it
    is."""
    body = _guard_words_lines(
        "companion", "companion_addr", warps=warps, stages=len(producers)
    )
    # A lane's share of a table: every ``slots``-th entry from its own.
    body += _lines(
        """
        companion_guard_block = cute.arch.block_idx()
        companion_guard_warp = {i64}({warps}) * {i64}(companion_guard_block[0] + companion_grid[0] * (companion_guard_block[1] + companion_grid[1] * companion_guard_block[2])) + {i64}(cute.arch.make_warp_uniform(cute.arch.warp_idx()) - {i32}({first_warp}))
        companion_guard_slot = companion_guard_warp * {i64}({lanes}) + {i64}(companion_lane)
        companion_guard_slots = companion_guard_warps * {i64}({lanes})
        companion_guard_hit = cutlass.Boolean(False)
        """,
        i32=_I32,
        i64=_I64,
        warps=warps,
        first_warp=first_warp,
        lanes=_LANES,
    )
    for table in guard:
        if not table.entries or not table.stored:
            continue
        # An address reads ``nbytes`` from itself: it names a storage that
        # starts less than that above it and ends above it.  Nothing is
        # added to the address, which may be any 64 bits.
        inside = " | ".join(
            f"((companion_guard_at < {low} + {_I64}({nbytes})) & "
            f"(companion_guard_at > {low} - {_I64}({table.nbytes})))"
            for low, nbytes in table.stored
        )
        # A lane past the table's end reads its last entry and drops it.
        body += _lines(
            """
            for companion_guard_turn in range({i32}(({i64}({entries}) + companion_guard_slots - {i64}(1)) // companion_guard_slots)):
                companion_guard_entry = companion_guard_slot + {i64}(companion_guard_turn) * companion_guard_slots
                companion_guard_at = cute.arch.load(cute.make_ptr({i64}, {first} + min(companion_guard_entry, {i64}({last})) * {i64}(8), {gmem}), {i64})
                companion_guard_hit = companion_guard_hit | ((companion_guard_entry < {i64}({entries})) & ({inside}))
            """,
            i32=_I32,
            i64=_I64,
            gmem=_GMEM,
            entries=table.entries,
            last=table.entries - 1,
            first=table.first,
            inside=inside,
        )
    for index, pair in enumerate(windows):
        body += _window_lines(index, pair)
    body += _lines(
        """
        companion_guard_found = cute.arch.vote_any_sync(companion_guard_hit)
        if companion_lane == {i32}(0):
            if companion_guard_found:
                cute.arch.atomic_max(companion_guard_alias_ptr, companion_guard_launch, sem="release", scope="gpu")
            cute.arch.atomic_add(companion_guard_ptr, {i64}(1), sem="release", scope="gpu")
        """,
        i32=_I32,
        i64=_I64,
    )
    # Every warp raises the alias word ahead of its arrival: behind the last
    # arrival the word is the launch's answer.
    body += _guard_arrivals_lines("companion", "companion_guard_warps")
    body += _lines(
        """
        companion_guard_tag = cute.arch.load(companion_guard_alias_ptr, {i64}, sem="acquire", scope="gpu")
        companion_guard_aliased = cute.arch.vote_any_sync(companion_guard_tag == companion_guard_launch)
        """,
        i64=_I64,
    )
    # The order of the source: a producer's tasks, every warp's share, and
    # the warps' arrivals behind their stores before the next producer's.
    # The last producer's arrivals are the consumer's to wait for.
    stages: list[str] = []
    for index, arguments in enumerate(producers):
        stages += _lines(
            """
            for companion_guard_group in range({i32}(companion_guard_warp), {i32}({groups}), {i32}(companion_guard_warps)):
                companion_task = companion_guard_group * {i32}({rows})
                {call}
            cute.arch.fence_proxy("async.global")
            cute.arch.fence_acq_rel_gpu()
            cute.arch.sync_warp()
            """,
            i32=_I32,
            groups=tasks // rows,
            rows=rows,
            call=_task_call(index, arguments),
        )
        stages += _GUARD_ARRIVAL
        if index + 1 < len(producers):
            stages += _guard_arrivals_lines(
                "companion", f"companion_guard_warps * {_I64}({index + 2})"
            )
    return [
        *body,
        "if companion_guard_aliased:",
        *("    " + line for line in stages),
    ]


def _window_lines(index: int, pair: GuardWindows) -> list[str]:
    """The check of two windows of one flat tensor (``GuardWindows``): every
    lane reads the two bases and raises ``companion_guard_hit`` unless the
    producer's rows and the worklist's lie apart, the worklist's where its
    field says.

    Where a root's stores say which rows it can store (``GuardRows``) the
    check compares those: the producer's to the end of the last task below
    its integer, the worklist's to the end of the row below the largest of
    its integers.  A window grows with its integer, so the largest decides,
    and the lanes share the integers as they share an address table: each
    checks the window of its own."""

    def value(address: str, itemsize: int) -> str:
        if itemsize == 8:
            return f"cute.arch.load(cute.make_ptr({_I64}, {address}, {_GMEM}), {_I64})"
        assert itemsize == 4, itemsize
        return (
            f"{_I64}(cute.arch.load(cute.make_ptr({_I32}, {address}, {_GMEM}), {_I32}))"
        )

    p = f"companion_guard_window_{index}"
    # The worklist places the rows of every group at the one position its
    # field names (``worklist_program_store._window_position``) and stores
    # the elements of them that lie inside the tensor.  A negative field, or
    # one whose rows would end past the tensor, names no window of the
    # tensor that holds every row: it raises the hit by itself.
    # The producer places its rows in the index type of its store, which
    # holds the tensor's elements; an Int32 one wraps past them.  Rows that
    # would not end inside the tensor are stored wherever that arithmetic
    # lands, if anywhere, and raise the hit by themselves, as a negative
    # base does.
    # The two integers may be any 64 bits, and nothing below leaves 64 bits:
    # a base of the producer's counts elements (no scale) and a negative one
    # compares as zero; a field is cut to the unit behind the tensor's last,
    # where its rows are past the end whatever they are; and the windows are
    # compared by differences of these, never by the sum of a base and a
    # window.
    assert pair.mover.scale == 1, pair
    past = pair.elements // pair.worklist.scale + 1
    lines = _lines(
        """
        {p}_saved = {mover}
        {p}_save = max({p}_saved, {i64}(0)) // {i64}({unit})
        {p}_field = {worklist}
        {p}_rows = min(max({p}_field, {i64}(0)) // {i64}({divisor}), {i64}({past})) * {i64}({scale})
        """,
        p=p,
        i64=_I64,
        mover=value(pair.mover.address, pair.mover.itemsize),
        unit=pair.mover.divisor,
        worklist=value(pair.worklist.address, pair.worklist.itemsize),
        divisor=pair.worklist.divisor,
        past=past,
        scale=pair.worklist.scale,
    )
    # The producer's elements, whether it stores any, and whether its rows
    # end past the tensor.
    kept, keeps = f"{_I64}({pair.mover_elements})", ""
    past_end = f"({p}_save > {_I64}({pair.elements - pair.mover_elements}))"
    if pair.mover_live is not None:
        assert pair.mover_live.count == 1, pair
        gap = pair.mover_rows * pair.mover_pitch - pair.mover_elements
        lines += _lines(
            """
            {p}_tasks = min(max({live}, {i64}(0)), {i64}({rows}))
            {p}_kept = min({p}_tasks, {i64}(1)) * max({p}_tasks * {i64}({pitch}) - {i64}({gap}), {i64}(0))
            """,
            p=p,
            i64=_I64,
            live=value(pair.mover_live.address, pair.mover_live.itemsize),
            rows=pair.mover_rows,
            pitch=pair.mover_pitch,
            gap=gap,
        )
        kept, keeps = f"{p}_kept", f"({p}_kept > {_I64}(0)) & "
        past_end = f"({keeps}({p}_save > {_I64}({pair.elements}) - {p}_kept))"
    if pair.worklist_live is None:
        # Windows without the worklist's row counts: the analysis names none
        # (``companion_pipeline._stored_windows``), the model tests do.
        return lines + _lines(
            """
            {p}_moved = {p}_rows > {i64}({room})
            {p}_meet = {keeps}({p}_save - {p}_rows < {i64}({taken})) & ({p}_rows - {p}_save < {kept})
            companion_guard_hit = companion_guard_hit | ({p}_saved < {i64}(0)) | ({p}_field < {i64}(0)) | {past_end} | {p}_moved | {p}_meet
            """,
            p=p,
            i64=_I64,
            taken=pair.worklist_elements,
            kept=kept,
            keeps=keeps,
            past_end=past_end,
            room=pair.elements - pair.worklist_elements,
        )
    # A lane past the integers' end reads the last one and drops it.
    # An integer of the layout that is negative or past the worklist's rows
    # raises the hit by itself: a group that starts or ends there has rows
    # ahead of the window's first or behind its last, which the worklist
    # stores wherever their index lies inside the tensor.
    live = pair.worklist_live
    return lines + _lines(
        """
        companion_guard_hit = companion_guard_hit | ({p}_saved < {i64}(0)) | ({p}_field < {i64}(0)) | {past_end}
        for {p}_turn in range({i32}(({i64}({count}) + companion_guard_slots - {i64}(1)) // companion_guard_slots)):
            {p}_entry = companion_guard_slot + {i64}({p}_turn) * companion_guard_slots
            {p}_end = {end}
            {p}_outside = ({p}_end < {i64}(0)) | ({p}_end > {i64}({rows}))
            {p}_taken = min(max({p}_end, {i64}(0)), {i64}({rows})) * {i64}({pitch})
            {p}_moved = {p}_rows > {i64}({elements}) - {p}_taken
            {p}_meet = {keeps}({p}_taken > {i64}(0)) & ({p}_save - {p}_rows < {p}_taken) & ({p}_rows - {p}_save < {kept})
            companion_guard_hit = companion_guard_hit | (({p}_entry < {i64}({count})) & ({p}_outside | {p}_moved | {p}_meet))
        """,
        p=p,
        i32=_I32,
        i64=_I64,
        count=live.count,
        end=value(
            f"{live.address} + min({p}_entry, {_I64}({live.count - 1})) * "
            f"{_I64}({live.itemsize})",
            live.itemsize,
        ),
        rows=pair.worklist_rows,
        pitch=pair.worklist_pitch,
        kept=kept,
        keeps=keeps,
        past_end=past_end,
        elements=pair.elements,
    )


def _gate_lines(root: str, address: str, *, warps: int, stages: int) -> list[str]:
    """A consumer's gate (module docstring, Alias guard): the arrivals of the
    check and, where the alias word then says that an address names what
    another root stores, of every producer.  The guard word is read first: a
    warp raises the alias word ahead of its arrival."""
    return _guard_words_lines(root, address, warps=warps, stages=stages) + _lines(
        """
        {p}_open = cutlass.Boolean(False)
        while not {p}_open:
            {p}_seen = cute.arch.load({p}_ptr, {i64}, sem="acquire", scope="gpu") - {p}_base
            {p}_tag = cute.arch.load({p}_alias_ptr, {i64}, sem="acquire", scope="gpu")
            {p}_need = {p}_warps * ({i64}({all}) if {p}_tag == {p}_launch else {i64}(1))
            {p}_open = cute.arch.vote_all_sync({p}_seen >= {p}_need)
        """,
        p=f"{root}_guard",
        i64=_I64,
        all=1 + stages,
    )


def gate_lines(*, warps: int, producers: int, dependent: bool) -> list[str]:
    """The gate of the alias guard (module docstring) for a consumer whose
    waits stand alone: ahead of its first tile and of its first store.
    ``wait_setup_lines(..., guard=producers)`` holds it for a consumer whose
    TMA warp loops over its tiles."""
    body = [DEPENDENCY_WAIT] * dependent + [f"companion_gate_addr = {_STATE_ADDR}"]
    body += _epoch_lines("companion_gate", "companion_gate_addr")
    return body + _gate_lines(
        "companion_gate", "companion_gate_addr", warps=warps, stages=producers
    )


def arrival_lines(*, dependent: bool) -> list[str]:
    """Count this CTA's arrival (before the first block-wide sync of the
    kernel)."""
    return [DEPENDENCY_WAIT] * dependent + _lines(
        """
        companion_arrival_thread = cute.arch.thread_idx()
        if companion_arrival_thread[0] == 0 and companion_arrival_thread[1] == 0 and companion_arrival_thread[2] == 0:
            cute.arch.atomic_add({arrivals}, {i64}(1), sem="release", scope="gpu")
        """,
        i64=_I64,
        arrivals=_word_ptr(_I64, _STATE_ADDR, ARRIVALS_WORD),
    )


def companion_lines(
    *,
    first_warp: int,
    warps: int,
    chunk: int,
    tasks: int,
    producers: list[list[str]],
    dependent: bool,
    rows: int = 1,
    guard: Sequence[AddressTable] = (),
    windows: Sequence[GuardWindows] = (),
    idle: bool = False,
) -> list[str]:
    """The companion role: warps ``first_warp`` and up claim tickets, run the
    producers' tasks and count the tickets they complete.  ``producers``
    holds the names of
    each producer's launch arguments, in the order their tasks run for a row.
    ``rows`` is the number of consecutive tasks
    one call of a producer's task runs: it divides the chunk and the tasks.
    With a ``guard`` (address tables) or ``windows`` (of a flat tensor two
    roots store) the role checks them first, and runs the producers in the
    order of the source where an address names what another root stores or
    two windows meet (module docstring, Alias guard).  ``idle`` says that every
    producer's task module defines ``PRODUCER_IDLE_END``: the role then
    passes the tickets of tasks that store nothing (module docstring, Idle
    tails)."""
    assert chunk % rows == 0 and tasks % rows == 0, (chunk, tasks, rows)
    count = tickets(tasks, chunk)
    claim = f'cute.arch.atomic_add(companion_ticket_ptr, {_I64}(1), sem="release", scope="gpu")'
    body = [DEPENDENCY_WAIT] * dependent + _lines(
        """
        companion_lane = cute.arch.lane_idx()
        companion_addr = {state}
        companion_ticket_ptr = {ticket}
        """,
        state=_STATE_ADDR,
        ticket=_word_ptr(_I64, "companion_addr", TICKET_WORD),
    )
    body += _epoch_lines("companion", "companion_addr")
    body += _lines(
        """
        companion_base = companion_epoch * ({i64}({count}) + companion_ctas * {i64}({warps}))
        """,
        i64=_I64,
        count=count,
        warps=warps,
    )
    claim = f"{_I32}({claim} - companion_base)"
    guarded = bool(guard) or bool(windows)
    if guarded:
        body += _guard_lines(
            first_warp=first_warp,
            warps=warps,
            tasks=tasks,
            producers=producers,
            rows=rows,
            guard=guard,
            windows=windows,
        )
    # A ticket's work: its tasks, the fences behind their stores, its count
    # and the warp's next claim.
    work = _lines(
        """
        {calls}
        cute.arch.fence_proxy("async.global")
        cute.arch.fence_acq_rel_gpu()
        cute.arch.sync_warp()
        if companion_lane == {i32}(0):
            cute.arch.atomic_add({word}, {u32}(1), sem="release", scope="gpu")
            companion_ticket = {claim}
        """,
        i32=_I32,
        u32=_U32,
        claim=claim,
        word=_count_ptr(
            "companion_addr", f"companion_ticket // {_I32}({COUNT_TICKETS})"
        ),
        calls="{calls}",
    )
    if idle:
        work = _idle_lines(
            chunk=chunk,
            tasks=tasks,
            producers=producers,
            claim=claim,
            work=work,
        )
    body += _lines(
        """
        companion_ticket = {i32}(0)
        if companion_lane == {i32}(0):
            companion_ticket = {claim}
        companion_ticket = cute.arch.shuffle_sync(companion_ticket, {i32}(0))
        while companion_ticket < {i32}({count}):
            companion_first = companion_ticket * {i32}({chunk})
        """,
        i32=_I32,
        claim=claim,
        count=count,
        chunk=chunk,
    )
    body += ["    " + line for line in work]
    body.append(
        f"    companion_ticket = cute.arch.shuffle_sync(companion_ticket, {_I32}(0))"
    )
    end = f"min(companion_first + {_I32}({chunk}), {_I32}({tasks}))"
    if rows == 1:
        calls = [f"for companion_task in range(companion_first, {end}):"]
    else:
        # Full groups: the chunk and the tasks are multiples of ``rows``.
        calls = [
            f"for companion_group in range(({end} - companion_first) // {_I32}({rows})):",
            f"    companion_task = companion_first + companion_group * {_I32}({rows})",
        ]
    calls += [
        "    " + _task_call(index, arguments)
        for index, arguments in enumerate(producers)
    ]
    if guarded:
        # The launch that runs the source order has run every task.
        calls = ["if not companion_guard_aliased:", *("    " + line for line in calls)]
    at, pad = next(
        (at, line[: -len("{calls}")])
        for at, line in enumerate(body)
        if line.lstrip() == "{calls}"
    )
    body[at : at + 1] = [pad + line for line in calls]
    if guarded:
        # Every launch adds the same arrivals to the guard word: the launch
        # that ran no producer on its own adds theirs here.
        body += _lines(
            """
            if not companion_guard_aliased:
                if companion_lane == {i32}(0):
                    cute.arch.atomic_add(companion_guard_ptr, {i64}({stages}), sem="release", scope="gpu")
            """,
            i32=_I32,
            i64=_I64,
            stages=len(producers),
        )
    return [
        f"if cute.arch.make_warp_uniform(cute.arch.warp_idx()) >= {_I32}({first_warp}):",
        *("    " + line for line in body),
    ]


def _wait_launch_lines(*, chunk: int, tasks: int, warps: int | None) -> list[str]:
    """What a wait knows of its launch: the state, what a count word holds
    per complete ticket (``companion_wait_ready``) and, with ``warps``
    companion warps a CTA, the ticket (``companion_wait_ticket_ptr``) and
    what it holds once every one of them has drawn its last claim
    (``companion_wait_drawn``), which no wait of the warp has seen yet
    (``companion_wait_all``)."""
    body = [f"companion_wait_addr = {_STATE_ADDR}"]
    body += _epoch_lines("companion_wait", "companion_wait_addr")
    launches = f"(companion_wait_epoch + {_I64}(1))"
    body.append(f"companion_wait_ready = {_U32}({launches})")
    if warps is not None:
        claims = (
            f"{_I64}({tickets(tasks, chunk)}) + companion_wait_ctas * {_I64}({warps})"
        )
        body += [
            f"companion_wait_ticket_ptr = {_word_ptr(_I64, 'companion_wait_addr', TICKET_WORD)}",
            f"companion_wait_drawn = {launches} * ({claims})",
            "companion_wait_all = cutlass.Boolean(False)",
        ]
    return body


def wait_setup_lines(
    *,
    chunk: int,
    tasks: int,
    dependent: bool,
    warps: int,
    guard: int = 0,
) -> list[str]:
    """Ahead of the loop over the tiles of a consumer's TMA warp: what its
    waits know of the launch (``wait_lines(..., warps=warps)`` then reads it
    instead of computing it per tile).  ``guard`` is the number of producers
    of a launch with an alias guard (0 without one): the warp then stands at
    the guard's gate first (module docstring)."""
    body = [DEPENDENCY_WAIT] * dependent + _wait_launch_lines(
        chunk=chunk, tasks=tasks, warps=warps
    )
    if guard:
        body += _gate_lines(
            "companion_wait", "companion_wait_addr", warps=warps, stages=guard
        )
    return body


def wait_lines(
    *,
    first_row: str,
    end_row: str,
    chunk: int,
    tasks: int,
    dependent: bool,
    warps: int | None = None,
) -> list[str]:
    """The consumer's wait for rows ``[first_row, end_row)`` (expressions of
    the TMA warp), one producer task per row: rows past the producer's
    ``tasks`` are not its to write and are not waited for.

    Without ``warps`` the wait stands alone.  With ``warps`` (the companion
    warps of a CTA) ``wait_setup_lines`` runs once ahead of the warp's waits:
    a wait then computes nothing of the launch, every lane reads the ticket
    beside its word, and the waits end for good once every companion warp has
    drawn its last claim.

    Every load is an acquire of the width the companion warps release at (a
    count word is 32 bits, the ticket 64: a load of a part of a word is no
    acquire of an atomic on the whole), and a lane acquires only what it
    loads itself: a vote passes what the lanes saw, not their order with the
    stores.  So every lane loads the ticket, and behind the last turn the
    warp meets at a barrier, which gives every lane the order every other
    lane's word has with the rows, ahead of the fence and the tile's loads."""
    body = [DEPENDENCY_WAIT] * dependent
    if warps is None:
        body += _wait_launch_lines(chunk=chunk, tasks=tasks, warps=None)
    count = tickets(tasks, chunk)
    hit = "companion_wait_seen == companion_wait_want"
    if warps is None:
        vote = [f"companion_wait_done = cute.arch.vote_all_sync({hit})"]
    else:
        vote = [
            f'companion_wait_claims = cute.arch.load(companion_wait_ticket_ptr, {_I64}, sem="acquire", scope="gpu")',
            "companion_wait_all = cute.arch.vote_all_sync(companion_wait_claims == companion_wait_drawn)",
            f"companion_wait_done = companion_wait_all | cute.arch.vote_all_sync({hit})",
        ]
    turn = _lines(
        """
        companion_wait_last = (companion_wait_end - {i32}(1)) // {i32}({rows})
        companion_wait_word = companion_wait_first // {i32}({rows})
        while companion_wait_word <= companion_wait_last:
            companion_wait_lane = cute.arch.lane_idx()
            companion_wait_mine = min(companion_wait_word + companion_wait_lane, companion_wait_last)
            companion_wait_want = companion_wait_ready * {u32}(min({i32}({per}), {i32}({count}) - companion_wait_mine * {i32}({per})))
            companion_wait_at = {address}
            companion_wait_done = cutlass.Boolean(False)
            while not companion_wait_done:
                companion_wait_seen = cute.arch.load(cute.make_ptr({u32}, companion_wait_at, {gmem}), {u32}, sem="acquire", scope="gpu")
                {vote}
            companion_wait_word = companion_wait_word + {i32}({words})
        cute.arch.sync_warp()
        cute.arch.fence_proxy("async.global")
        """,
        i32=_I32,
        u32=_U32,
        gmem=_GMEM,
        rows=chunk * COUNT_TICKETS,
        per=COUNT_TICKETS,
        count=count,
        address=_count_address("companion_wait_addr", "companion_wait_mine"),
        words=_LANES,
        vote="{vote}",
    )
    at = turn.index("        {vote}")
    turn[at : at + 1] = ["        " + line for line in vote]
    body += turn
    if warps is not None:
        body = ["if not companion_wait_all:", *("    " + line for line in body)]
    return [
        f"companion_wait_first = {first_row}",
        f"companion_wait_end = min({end_row}, {_I32}({tasks}))",
        "if companion_wait_end > companion_wait_first:",
        *("    " + line for line in body),
    ]
