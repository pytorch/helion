"""Per-root medians from HELION timelines, max over ranks of start/end, mean work: tlsum.py DIR..."""
import glob, re, sys
for d in sys.argv[1:]:
    rows = {}; spans = []
    for f in sorted(glob.glob(f"{d}/helion_timeline/timeline.*.rank*.txt")):
        t = open(f).read()
        spans.append(float(re.search(r"span median ([\d.]+)", t).group(1)))
        for m in re.finditer(r"^  (\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+\S+\s+([\d.]+)/\S+\s+([\d.]+)/\S+", t, re.M):
            r, n, s, e, w, k = int(m[1]), int(m[2]), float(m[3]), float(m[4]), float(m[5]), float(m[6])
            rows.setdefault(r, []).append((n, s, e, w, k))
    print(f"== {d.split('/')[-1]} span med (max over ranks) {max(spans):.2f}")
    for r, v in sorted(rows.items()):
        print(f"  root {r:2d} tasks {v[0][0]:4d} start {max(x[1] for x in v):6.2f} end {max(x[2] for x in v):6.2f} wait {sum(x[3] for x in v)/len(v):5.2f} work {sum(x[4] for x in v)/len(v):5.2f}")
