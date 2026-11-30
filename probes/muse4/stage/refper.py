"""Ref (sgl-muse-mega probe2) layer periods: t0 -> next layer's t0 by (image, next image), medians per rank over
layers x visits, then the mean over ranks. Unprobed estimate = x0.9925 (probe stamps' cost, 11-27).

    python refper.py REF.json [...]
"""

import collections
import json
import statistics
import sys

for path in sys.argv[1:]:
    every = json.load(open(path))
    per = collections.defaultdict(list)
    for e in every:
        vals = collections.defaultdict(list)
        for visit in e["per_layer"]:
            layers = sorted((int(L), m) for L, m in visit.items() if L != "None")
            for (la, a), (lb, b) in zip(layers, layers[1:]):
                if lb == la + 1 and "t0_ns" in a and "t0_ns" in b:
                    vals[f"{a['image']}->{b['image']}"].append((b["t0_ns"] - a["t0_ns"]) / 1e3)
        for k, v in vals.items():
            per[k].append(statistics.median(v))
    print(path, f"D={every[0]['distinct_mean']:.1f} step {statistics.median(every[0]['step_us']):.1f}")
    for k, v in sorted(per.items()):
        m = statistics.mean(v)
        print(f"  {k:16s} {m:7.2f} (unprobed {m * 0.9925:7.2f})")
