"""Ops of a TTGIR whose source location falls in a line range of the generated Python file.

    python region_ops.py TTGIR PYFILE_SUBSTR LO HI [--list]
Counts op kinds and the layouts of loads/stores/converts in the region (loc chains resolved: callsite/fused -> first
file loc)."""
import collections
import re
import sys

path, sub, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
lst = "--list" in sys.argv
text = open(path).read().split("\n")
locs = {}
for l in text:
    m = re.match(r"(#loc\d*) = loc\((.*)\)$", l)
    if m:
        locs[m.group(1)] = m.group(2)


def resolve(ref, depth=0):
    s = locs.get(ref, "")
    if depth > 20:
        return None
    m = re.match(r'"([^"]+)":(\d+):\d+', s)
    if m:
        return (m.group(1), int(m.group(2)))
    m = re.match(r'"[^"]*"\((#loc\d*)\)', s)  # name(loc)
    if m:
        return resolve(m.group(1), depth + 1)
    m = re.match(r"callsite\((#loc\d*) at (#loc\d*)\)", s)
    if m:
        return resolve(m.group(1), depth + 1)
    m = re.match(r"fused\[(#loc\d*)", s)
    if m:
        return resolve(m.group(1), depth + 1)
    return None


kinds = collections.Counter()
lay = collections.Counter()
for l in text:
    m = re.search(r"loc\((#loc\d*)\)\s*$", l)
    if not m or "=" not in l and "tt.store" not in l:
        continue
    r = resolve(m.group(1))
    if not r or sub not in r[0] or not (lo <= r[1] <= hi):
        continue
    om = re.search(r'(?:= |^\s*)"?([a-z_]+\.[a-z_.]+)', l)
    if not om:
        continue
    op = om.group(1)
    kinds[op] += 1
    if op in ("tt.load", "tt.store", "ttg.convert_layout", "ttg.local_alloc", "ttg.local_load", "ttg.local_store",
              "tt.reduce", "tt.broadcast", "tt.expand_dims"):
        ts = re.findall(r"tensor<([^>]*)>", l)
        lay[(op, " -> ".join(ts[-2:]) if op == "ttg.convert_layout" else (ts[-1] if ts else ""))] += 1
    if lst:
        print(r[1], l.strip()[:220])
print("ops:", sum(kinds.values()))
for k, v in kinds.most_common():
    print(f"  {v:5d} {k}")
print("layouts:")
for (op, t), v in sorted(lay.items()):
    print(f"  {v:4d} {op:20s} {t}")
