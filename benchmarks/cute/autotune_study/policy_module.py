"""Print Helion's CuTe policy module from a derived policy.

    python policy_module.py POLICY.json [--source "what it was derived from"] \\
        > helion/_compiler/cute/autotune/heuristic_search_policy.py
    ./lint.sh helion/_compiler/cute/autotune/heuristic_search_policy.py

``POLICY.json`` is a policy derived from one-knob sweeps of CuTe kernels
(its ``all`` entry, where it has one): moves in order, the knobs to walk
first, to leave and to branch on, and bundles. A policy derived for a budget
of 20 timed configs or less has moves only and is refused. A move may name
more switches it sets in the same config as its own (``together``), say that
it stays unless it reads slower (``keep``), name the duration below which
it is tried (``below_us``) and, as a step, say that it is taken once where
a step is repeated while it helps (``follow`` false). ``lead_moves`` are the
moves a search tries
ahead of ``moves``, and ahead of the loop geometry where it starts from no
seed (the kernel has none, or none of them compiled and ran);
``burst_moves`` are the moves of a search that times bursts of back-to-back
calls, which go ahead of its lead moves; ``sequence_moves`` are those of a
search that reads its candidates from the trace behind the kernels that run
before them in a sequence. A list the policy lacks is empty in the module.

The module's docstring says of the lead moves and of the burst moves what
the policy says: each move with its bound and its ``measured`` text, and
for the lead moves the policy's ``lead_moves_measured`` (where and how they
were measured) ahead of them, so that the numbers are held once and a
policy without such moves prints a docstring that claims none. The rest of
the docstring is this file's own text (``MODULE_HEADER``): what each list
is for and, in the paragraphs on ``moves`` and ``sequence_moves``, what the
policies since ``policies/b200-bb33-budget100-round5.json`` measured, which
a module printed from an older policy says as well.

``policies/b200-fullset-round7.json`` is the policy the module in the tree
was generated from. ``--source`` is the text of the module docstring's
"This one:" sentence, line breaks included: print the module with the text
the one in the tree has there (or a new one that names the policy file) and
the result is that module, byte for byte, once ``./lint.sh`` has formatted
it. ``test/test_cute_heuristic_search_policy.py`` checks that.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import textwrap
from typing import Any

# The loop-geometry knobs and the loop-structure knobs of a CuTe kernel:
# walked first in a search that starts from no seed (the kernel has none, or
# none of them compiled and ran), and inside every branch.
GEOMETRY_KEYS = ("block_sizes", "num_threads", "reduction_loops", "cute_vector_widths")
LOOP_STRUCTURE_KEYS = ("loop_orders", "flatten_loops")

MODULE_HEADER = '''"""What ``HeuristicSearch`` tries first on a CuTe kernel.

The policy is measured, not designed: it comes from one-knob sweeps around
the best compiler seed and around the tuned config of CuTe kernels, and from
the configs that budgeted searches timed (``benchmarks/cute/autotune_study``).
This module is generated: the study's measurements give a policy file, and

    python benchmarks/cute/autotune_study/policy_module.py POLICY.json

prints this module from it (``./lint.sh`` then formats it). This one:
{source}.

{lead_moves}
- ``moves``: single changes of the best seed that gained on at least two
  kernels, most gain per attempt first. A move for a knob a kernel lacks, or
  whose value changes none of its code, costs that kernel nothing. A move
  with ``together`` turns on more switches in the same config, where the
  kernel has them: each computes what the kernel computes, up to rounding
  (the deferred reduce adds a sum in another order, and under the tail peel
  a multiply and an add can fuse into one FMA where per-lane selects kept
  them apart), so they share the move's trial. With ``keep`` the config
  stays unless it reads slower: the steps of the loop geometry after it are
  then judged with the switches on (a row tile that goes from two warps to
  one gains only with its tail peeled). Where the switches change none of
  the incumbent's code and the search drops source aliases
  (``_collapses_source_aliases``; the flash search, a multi-shape search and
  one under torch.distributed keep such a config as a candidate of its own),
  the config is the incumbent's kernel again: nothing is timed, and it stays
  as it does at a tie. The incumbent keeps its reading and the config it was
  timed with, and the steps after it start from the move's config as it was
  timed: with the switches on, unless the backend's repair or the user's
  filter took one back. (A config the search never asked for itself, and
  knows only as what the user's filter made of another one, does not stay:
  what the filter makes of it is not known, and the move leaves the config
  the later steps start from as it was.) ``keep`` is the move's and not the
  other switches': on a kernel that offers the move's own switch alone, that
  switch stays at a tie as well. A config that is slower is not tried again
  switch by switch (the walk visits each of them where the budget reaches
  it), and a kernel that lacks the move's own switch gets no trial for the
  others: as a trial of their own they showed no gain at ten configs (the
  searches with it and without it read within their run-to-run spread of
  each other).
- ``walk_first``: knobs where some other value gained on 4% or more of the
  kernels that have them.
- ``leave``: knobs whose other values alone never gained (a structure switch
  alone costs several times the kernel's time) or never changed the code.
- ``branch_keys``: the knobs left alone, each changed in a branch of its own
  with the geometry around it searched; the ones that never changed the code
  cost nothing there either.
- ``bundles``: values the tuned configs of several kernels needed together
  and their best seed lacked.

{burst_moves}

``sequence_moves`` come before every other move in a search that reads its
candidates from the CUDA activity trace behind the kernels that run before
them in a sequence (``benchmark_prelude.timed_behind``). The search says
when: it settles on its timer after its first configs
(``HeuristicSearch._reads_launch_gaps``), and one that keeps CUDA events
behind the same kernels reads a dependent launch as it reads a plain one.
A trace reading there runs from where the kernel before the candidate ends
when it runs alone, its start plus its duration in the runs of the work
alone that close each window (``benchmarking.KernelSequenceWork``), so it
holds the gap between the two launches and any delay of that kernel the
candidate causes. On a B200 the gap is 1.4 to 3.1 us where the device is
still running that kernel when the host has queued the candidate, and 0.0
to 0.4 us for a programmatic dependent, at the same kernel duration. The
move saves 1.0 to 3.1 us whatever the kernel's length, so its bound
(``below_us``) is on what that is of the incumbent's reading: at 100 us
the least saving is the 1% by which a config has to read faster to take
the incumbent's place (the search's ``tolerance``), and the largest is
3.1%, inside what two re-readings of one config differ by behind a
sequence (3.5% at the median). Where the device has finished the kernel
before the candidate when the host queues the candidate, the reading holds
the host's launch instead and no config moves it: the move costs such a
kernel one trial. The gain is that of a sequence launched call by call,
which is what the timer reads: in a CUDA-graph replay of the same sequence
plain launches leave no gap, and the dependent launch gains nothing there.
A search that is timed behind those kernels in such replays
(``autotune_prelude_regime="cycle"``) does not try them either.

Neither this move nor the burst move is a trial for an incumbent that is a
threaded resident or reload reduction sequence: a search keeps ``cute_pdl``
off for one (``_repair_reduction_sequence``), so the candidate comes back as
the incumbent and the search goes on to its next move.
"""

from __future__ import annotations

import dataclasses

from ....autotuner.heuristic_policy import HeuristicMove
from ....autotuner.heuristic_policy import HeuristicPolicy

'''

# What the module's docstring says of the lead moves and of the burst moves
# whatever the policy: what the policy says of its own follows each
# (``measured_moves``).
LEAD_MOVES = """
``lead_moves``: single changes tried ahead of ``moves`` in every search and,
in a search that starts from no seed (the kernel has none, the compiler's or
the user's, or none of them compiled and ran), ahead of the loop geometry
that such a search starts with (which left it no trial for any move inside
ten configs). As with ``moves``, a move for a knob a kernel lacks costs that
kernel nothing, and a branch tries each from its own start: a lead move that
lost on the incumbent costs every branch a trial again.
"""
BURST_MOVES = """
``CUTE_BURST_MOVES`` are the first of the lead moves in a search that times
its candidates as bursts of back-to-back calls behind one L2 flush
(``benchmarking.times_replay_bursts``): what a kernel does about its launch
shows there, and behind a flush before every call it does not. (Calls back
to back without any flush, the ``off`` regime, were not measured: such a
search gets the other moves alone.) A short kernel is bound by its launch,
and as a programmatic dependent its launch overlaps the call before it.
"""

MODULE_FOOTER = '''

def cute_heuristic_policy(bursts: bool) -> HeuristicPolicy:
    """The policy of a search that times its candidates as bursts of
    back-to-back calls behind one L2 flush (``bursts``), or of any other
    search."""
    if not bursts:
        return CUTE_HEURISTIC_POLICY
    return dataclasses.replace(
        CUTE_HEURISTIC_POLICY,
        lead_moves=(*CUTE_BURST_MOVES, *CUTE_HEURISTIC_POLICY.lead_moves),
    )
'''


def quoted(value: object) -> str:
    return repr(value).replace("'", '"')


def measured_moves(moves: list[dict[str, Any]]) -> str:
    """What the module's docstring says of a policy's lead moves or burst
    moves: a sentence for each, with the duration below which it is tried
    and what the policy says was measured (its ``measured``)."""
    if not moves:
        return "This policy has none."
    sentences = []
    for move in moves:
        kind = next(kind for kind in ("to", "step", "fill") if kind in move)
        change = {
            "to": "to ``{}``",
            "step": "by a step of ``{}``",
            "fill": "to ``{}`` at every site",
        }[kind].format(quoted(move[kind]))
        sentence = f"``{move['key']}`` {change}"
        if not move.get("follow", True):
            sentence += ", taken once"
        if move.get("together"):
            names = ", ".join(f"``{name}``" for name in move["together"])
            sentence += f", together with {names}"
        if move.get("keep"):
            sentence += ", kept unless it reads slower"
        if "below_us" in move:
            sentence += (
                f", while the incumbent reads under {move['below_us']:g} us "
                "(``below_us``)"
            )
        if "measured" in move:
            sentence += f": {move['measured']}"
        sentences.append(f"{sentence}.")
    return " ".join(sentences)


def docstring_lines(text: str, *, item: bool = False) -> str:
    """``text`` as a paragraph of the module's docstring (``item``: as an
    item of its list), filled to the width of the header's own lines."""
    lines = textwrap.fill(
        " ".join(text.split()),
        width=77,
        initial_indent="- " if item else "",
        subsequent_indent="  " if item else "",
        break_long_words=False,
        break_on_hyphens=False,
    )
    # (the text is a policy's: it ends up between the quotes of a docstring)
    return lines.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')


def module_source(policy: dict[str, Any], source: str) -> str:
    """The source of ``helion/_compiler/cute/autotune/heuristic_search_policy.py``
    for a policy: its moves in order (``moves``, and the ``lead_moves``,
    ``burst_moves`` and ``sequence_moves`` it has), the knobs to walk first
    (``tiers``), to leave (``skip``) and to branch on, and its bundles. A
    policy that has moves only (one derived for a budget of 20 timed configs
    or less) is refused."""
    missing = [key for key in ("skip", "branch_keys", "bundles") if key not in policy]
    if not policy.get("tiers"):
        missing.insert(0, "tiers")
    if missing:
        raise SystemExit(
            f"the policy has no {', '.join(missing)}: it was derived for a budget "
            "of 20 timed configs or less, which gives moves only; the module "
            "needs one derived for a larger budget"
        )

    def strings(values: list[str], indent: str) -> str:
        return "".join(f"{indent}{quoted(value)},\n" for value in values)

    def move_source(move: dict[str, Any], indent: str) -> str:
        kind = next(kind for kind in ("to", "step", "fill") if kind in move)
        arguments = [quoted(move["key"]), f"{kind}={quoted(move[kind])}"]
        if not move.get("follow", True):
            # (the study's search repeats a step that helps unless the file
            # says not to, as ``HeuristicMove`` does)
            arguments.append("follow=False")
        if move.get("together"):
            arguments.append(f"together={quoted(tuple(move['together']))}")
        if move.get("keep"):
            arguments.append("keep=True")
        if "below_us" in move:
            arguments.append(f"below_us={move['below_us']!r}")
        return f"{indent}HeuristicMove({', '.join(arguments)}),\n"

    moves = [move_source(move, "        ") for move in policy["moves"]]
    burst_moves = [move_source(move, "    ") for move in policy.get("burst_moves", ())]
    sequence_moves = [
        move_source(move, "        ") for move in policy.get("sequence_moves", ())
    ]
    lead_moves = [
        move_source(move, "        ") for move in policy.get("lead_moves", ())
    ]
    bundles = []
    for bundle in policy["bundles"]:
        items = ", ".join(
            f"{quoted(key)}: {value!r}" for key, value in sorted(bundle["set"].items())
        )
        bundles.append(f"        {{{items}}},\n")
    # What the docstring says of the lead moves and of the burst moves: the
    # header's own words, then the policy's (for the lead moves, where and
    # how they were measured ahead of what each one measured).
    lead = [LEAD_MOVES]
    if "lead_moves_measured" in policy:
        lead.append(f"{policy['lead_moves_measured']}.")
    lead.append(measured_moves(policy.get("lead_moves", [])))
    burst = [BURST_MOVES, measured_moves(policy.get("burst_moves", []))]
    return "".join(
        [
            MODULE_HEADER.format(
                source=source,
                lead_moves=docstring_lines(" ".join(lead), item=True),
                burst_moves=docstring_lines(" ".join(burst)),
            ),
            "CUTE_HEURISTIC_POLICY = HeuristicPolicy(\n    moves=(\n",
            *moves,
            "    ),\n    sequence_moves=(\n",
            *sequence_moves,
            "    ),\n    lead_moves=(\n",
            *lead_moves,
            "    ),\n    walk_first=(\n",
            strings(policy["tiers"][0], "        "),
            "    ),\n    leave=frozenset(\n        {\n",
            strings(sorted(policy["skip"]), "            "),
            "        }\n    ),\n    branch_keys=(\n",
            strings(policy["branch_keys"], "        "),
            "    ),\n    bundles=(\n",
            *bundles,
            "    ),\n    geometry=(\n",
            strings(list(GEOMETRY_KEYS), "        "),
            "    ),\n    loop_structure=(\n",
            strings(list(LOOP_STRUCTURE_KEYS), "        "),
            "    ),\n)\n\nCUTE_BURST_MOVES: tuple[HeuristicMove, ...] = (\n",
            *burst_moves,
            ")\n",
            MODULE_FOOTER,
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--source", default=None, help="where the policy is from")
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text())
    policy = policy.get("all", policy)
    kernels = policy.get("derived_from_kernels")
    source = args.source or f"{args.policy.name}: {kernels} kernels"
    sys.stdout.write(module_source(policy, source))


if __name__ == "__main__":
    main()
