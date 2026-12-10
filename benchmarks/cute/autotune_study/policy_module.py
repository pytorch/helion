"""Print Helion's CuTe policy module from a derived policy.

    python policy_module.py POLICY.json [--source "what it was derived from"] \\
        > helion/_compiler/cute/autotune/heuristic_search_policy.py
    ./lint.sh helion/_compiler/cute/autotune/heuristic_search_policy.py

``POLICY.json`` is a policy derived from one-knob sweeps of CuTe kernels
(its ``all`` entry, where it has one): moves in order, the knobs to walk
first, to leave and to branch on, and bundles. A policy derived for a budget
of 20 timed configs or less has moves only and is refused.
``policies/b200-bb33-budget100.json`` is the policy the module in the tree
was generated from.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

# The loop-geometry knobs and the loop-structure knobs of a CuTe kernel:
# walked first where the compiler has no seed, and inside every branch.
GEOMETRY_KEYS = ("block_sizes", "num_threads", "reduction_loops", "cute_vector_widths")
LOOP_STRUCTURE_KEYS = ("loop_orders", "flatten_loops")

MODULE_HEADER = '''"""What ``HeuristicSearch`` tries first on a CuTe kernel.

The policy is measured, not designed: it comes from one-knob sweeps around
the best compiler seed and around the tuned config of CuTe kernels
(``benchmarks/cute/autotune_study``). This module is generated: the study's
sweeps give a policy file, and

    python benchmarks/cute/autotune_study/policy_module.py POLICY.json

prints this module from it (``./lint.sh`` then formats it). This one:
{source}.

- ``moves``: single changes of the best seed that gained on at least two
  kernels, most gain per attempt first. A move for a knob a kernel lacks, or
  whose value changes none of its code, costs that kernel nothing.
- ``walk_first``: knobs where some other value gained on 4% or more of the
  kernels that have them.
- ``leave``: knobs whose other values alone never gained (a structure switch
  alone costs several times the kernel's time) or never changed the code.
- ``branch_keys``: the knobs left alone, each changed in a branch of its own
  with the geometry around it searched; the ones that never changed the code
  cost nothing there either.
- ``bundles``: values the tuned configs of several kernels needed together
  and their best seed lacked.
"""

from __future__ import annotations

from ....autotuner.heuristic_policy import HeuristicMove
from ....autotuner.heuristic_policy import HeuristicPolicy

'''


def module_source(policy: dict[str, Any], source: str) -> str:
    """The source of ``helion/_compiler/cute/autotune/heuristic_search_policy.py``
    for a policy: its moves in order, the knobs to walk first (``tiers``),
    to leave (``skip``) and to branch on, and its bundles. A policy that has
    moves only (one derived for a budget of 20 timed configs or less) is
    refused."""
    missing = [key for key in ("skip", "branch_keys", "bundles") if key not in policy]
    if not policy.get("tiers"):
        missing.insert(0, "tiers")
    if missing:
        raise SystemExit(
            f"the policy has no {', '.join(missing)}: it was derived for a budget "
            "of 20 timed configs or less, which gives moves only; the module "
            "needs one derived for a larger budget"
        )

    def quoted(value: object) -> str:
        return repr(value).replace("'", '"')

    def strings(values: list[str], indent: str) -> str:
        return "".join(f"{indent}{quoted(value)},\n" for value in values)

    moves = []
    for move in policy["moves"]:
        kind = next(kind for kind in ("to", "step", "fill") if kind in move)
        moves.append(
            f"        HeuristicMove({quoted(move['key'])}, {kind}={quoted(move[kind])}),\n"
        )
    bundles = []
    for bundle in policy["bundles"]:
        items = ", ".join(
            f"{quoted(key)}: {value!r}" for key, value in sorted(bundle["set"].items())
        )
        bundles.append(f"        {{{items}}},\n")
    return "".join(
        [
            MODULE_HEADER.format(source=source),
            "CUTE_HEURISTIC_POLICY = HeuristicPolicy(\n    moves=(\n",
            *moves,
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
            "    ),\n)\n",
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
