"""narrow.py CASE_PREFIX...: per root function of a gluon kernel's TTGIR (CASE.ttgir + CASE.py), the pattern of the
drafter CVM/CVA roots: a 2-D+ global load anchored with one element per thread along its fast dim (gather / low
contiguity) beside same-shape accesses vectorized there, and the blocked<->blocked converts of that shape.

For each function: loads/stores by (shape, sizePerThread along the fast dim), same-shape blocked converts (each one
an SMEM round trip), and FLAG when a narrow load shares a shape with a vectorized access and a same-shape convert
exists (Triton's coalesce would give the narrow load the wider size: one layout, no convert)."""
import collections
import re
import sys


def parse(prefix):
    text = open(prefix + ".ttgir").read().split("\n")
    lay, locs = {}, {}
    for l in text:
        m = re.match(r"(#blocked\d*) = #ttg\.blocked<\{sizePerThread = \[([\d, ]+)\], threadsPerWarp = \[([\d, ]+)\], "
                     r"warpsPerCTA = \[([\d, ]+)\], order = \[([\d, ]+)\]", l)
        if m:
            lay[m.group(1)] = dict(spt=[int(x) for x in m.group(2).split(",")],
                                   order=[int(x) for x in m.group(5).split(",")])
        m = re.match(r"(#loc\d*) = loc\((.*)\)$", l)
        if m:
            locs[m.group(1)] = m.group(2)
    py = open(prefix + ".py").read().split("\n")
    fn_at = []
    cur = "?"
    for i, l in enumerate(py, 1):
        m = re.match(r"def (\w+)\(", l)
        if m:
            cur = m.group(1)
        fn_at.append(cur)
    pyname = prefix.split("/")[-1]

    def resolve(ref, depth=0):
        s = locs.get(ref, "")
        if depth > 30:
            return None
        m = re.match(r'"([^"]+)":(\d+):\d+', s)
        if m:
            return int(m.group(2)) if m.group(1).endswith(".py") else None
        for pat in (r'"[^"]*"\((#loc\d*)\)', r"callsite\((#loc\d*) at", r"fused\[(#loc\d*)"):
            m = re.match(pat, s)
            if m:
                return resolve(m.group(1), depth + 1)
        return None

    per = collections.defaultdict(lambda: dict(loads=collections.Counter(), stores=collections.Counter(),
                                               conv=collections.Counter()))
    for l in text:
        m = re.search(r"loc\((#loc\d*)\)\s*$", l)
        if not m:
            continue
        line = resolve(m.group(1))
        fn = fn_at[line - 1] if line and line <= len(fn_at) else "?"
        fn = re.sub(r"_scheduled_task$", "", fn)
        if " tt.load " in l or "= tt.load" in l:
            ts = re.findall(r"tensor<([\dx]+)x!tt\.ptr<(\w+)>, (#blocked\d*)>", l)
            if ts:
                shape, ety, b = ts[0]
                if shape.count("x") >= 1 and b in lay:
                    L = lay[b]
                    per[fn]["loads"][(shape, ety, L["spt"][L["order"][0]])] += 1
        elif "tt.store " in l:
            ts = re.findall(r"tensor<([\dx]+)x!tt\.ptr<(\w+)>, (#blocked\d*)>", l)
            if ts:
                shape, ety, b = ts[0]
                if shape.count("x") >= 1 and b in lay:
                    L = lay[b]
                    per[fn]["stores"][(shape, ety, L["spt"][L["order"][0]])] += 1
        elif "ttg.convert_layout" in l:
            ts = re.findall(r"tensor<([\dx]+)x(\w+), (#blocked\d*)>", l)
            if len(ts) == 2 and ts[0][0] == ts[1][0] and ts[0][0].count("x") >= 1:
                a, b = lay.get(ts[0][2]), lay.get(ts[1][2])
                if a and b:
                    per[fn]["conv"][(ts[0][0], ts[0][1], a["spt"][a["order"][0]], b["spt"][b["order"][0]])] += 1
    return per


for prefix in sys.argv[1:]:
    per = parse(prefix)
    flagged = 0
    out = []
    for fn, d in sorted(per.items()):
        # Triton's coalesce on the same accesses (approximating the slice by the root): a load takes the widest width
        # of the same-shape accesses, a store keeps its own (it caps at its 128-bit vector).
        widths = collections.defaultdict(set)
        tri = collections.defaultdict(set)
        for (shape, ety, v), n in d["loads"].items():
            widths[shape].add(("L", ety, v))
        for (shape, ety, v), n in d["stores"].items():
            widths[shape].add(("S", ety, v))
        excess = 0
        conv_shapes = {k[0] for k in d["conv"]}
        d["bad_conv"] = 0
        for shape, acc in widths.items():
            mx = max(v for _, _, v in acc)
            got = {v for _, _, v in acc}
            want = {mx if k == "L" else v for k, _, v in acc}
            if len(got) > len(want) and shape in conv_shapes:
                excess += len(got) - len(want)
                d["bad_conv"] += sum(n for k, n in d["conv"].items() if k[0] == shape)
        d["excess"] = excess
        shapes = collections.defaultdict(set)
        for (shape, ety, v), n in list(d["loads"].items()) + list(d["stores"].items()):
            shapes[shape].add(v)
        narrow = [(s, e, v, n) for (s, e, v), n in d["loads"].items() if v == 1 and max(shapes[s]) > 1]
        conv = sum(d["conv"].values())
        flag = d["excess"] > 0
        flagged += flag
        if narrow or conv:
            out.append(f"  {'FLAG ' if flag else '     '}{fn}: narrow loads {[(s, e, n) for s, e, v, n in narrow]} "
                       f"accesses {dict((s, sorted(widths[s])) for s, v in shapes.items() if len(v) > 1)} excess {d['excess']} "
                       f"same-shape converts {conv} {dict(d['conv'])}")
    nconv = sum(d["bad_conv"] for d in per.values())
    print(f"{prefix.split('/')[-1]}: {flagged} flagged roots, {nconv} converts on their shapes")
    print("\n".join(out))
