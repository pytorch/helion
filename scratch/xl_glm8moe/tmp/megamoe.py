"""Mega's MoE phase per layer from a served trace: kernels between OProjArConsume's end and MoeFoldArNorm's end."""
import collections, gzip, json, statistics as st, sys
ev = json.load(gzip.open(sys.argv[1]))
ev = ev["traceEvents"] if isinstance(ev, dict) else ev
k = sorted([e for e in ev if e.get("cat") == "kernel" and "dur" in e], key=lambda e: e["ts"])
out_end = None; cur = []; phases = []; per = collections.defaultdict(list)
for e in k:
    n = e["name"]
    if "OProjArConsume" in n:
        out_end = e["ts"] + e["dur"]; cur = []; continue
    if out_end is None: continue
    cur.append(e)
    if "MoeFoldArNorm" in n:
        end = e["ts"] + e["dur"]; phases.append(end - out_end)
        for c in cur:
            short = c["name"][-70:]
            per[short].append((c["ts"] - out_end, c["ts"] + c["dur"] - out_end, c["dur"]))
        out_end = None
q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
print(f"layers {len(phases)} MoE phase p10 {q(phases,.1):.2f} p50 {q(phases,.5):.2f} p90 {q(phases,.9):.2f} min {min(phases):.2f} max {max(phases):.2f}")
for n, v in sorted(per.items(), key=lambda kv: st.median(x[0] for x in kv[1])):
    s = [x[0] for x in v]; en = [x[1] for x in v]; d = [x[2] for x in v]
    print(f"  {n:40s} n {len(v):4d} start {st.median(s):6.2f} end {st.median(en):6.2f} dur p10/50/90 {q(d,.1):6.2f} {q(d,.5):6.2f} {q(d,.9):6.2f}")
