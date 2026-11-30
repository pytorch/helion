"""ptxspan.py PTX FILE_SUBSTR LO HI: all PTX instructions between the first and last .loc of the generated file's
lines LO..HI (inlined helpers included), by opcode (ld/st/bar/shfl/cvt keep their first qualifier)."""
import collections, re, sys
P, sub, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
L = open(P).read().split("\n")
fid = next(m.group(1) for l in L if (m := re.match(r'\s*\.file\s+(\d+)\s+"([^"]+)"', l)) and sub in m.group(2))
pat = re.compile(r"\s*\.loc\s+%s\s+(\d+)" % fid)
idx = [i for i, l in enumerate(L) if (m := pat.match(l)) and lo <= int(m.group(1)) <= hi]
c = collections.Counter()
for l in L[idx[0]: idx[-1] + 1]:
    l = l.strip().rstrip(";")
    if not l or l[0] in ".$/{}" or l.endswith(":"):
        continue
    toks = l.split()
    op = toks[1] if toks[0].startswith("@") else toks[0]
    parts = op.split(".")
    key = parts[0] + ("." + parts[1] if parts[0] in ("ld", "st", "bar", "shfl", "cvt", "rem", "div", "atom", "red") and len(parts) > 1 else "")
    c[key] += 1
print(f"span ptx lines {idx[0]}..{idx[-1]}  instructions {sum(c.values())}")
print("  " + "  ".join(f"{k} {v}" for k, v in c.most_common(24)))
