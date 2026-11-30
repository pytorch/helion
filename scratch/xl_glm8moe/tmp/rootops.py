"""rootops.py ALLOC.mlir GEN.py FUNC: op counts + reduce operand layouts of the MLIR ops located in FUNC's lines."""
import collections, re, sys
mlir, gen, func = sys.argv[1:4]
g = open(gen).read().splitlines()
start = next(i for i, l in enumerate(g, 1) if l.startswith(f"def {func}("))
end = next((i for i, l in enumerate(g, 1) if i > start and l.startswith("def ")), len(g))
text = open(mlir).read()
alias = {}
for m in re.finditer(r'^#(loc\d*) = loc\((.*)\)$', text, re.M):
    alias[m[1]] = m[2]
def lines_of(s, depth=0):
    out = []
    for f, l in re.findall(r'"([^"]*case0\.py)":(\d+):\d+', s):
        out.append(int(l))
    if depth < 6:
        for a in re.findall(r'#(loc\d*)', s):
            out += lines_of(alias.get(a, ""), depth + 1)
    return out
ops = collections.Counter(); reds = []
for line in text.splitlines():
    if line.startswith("#") or "loc(" not in line: continue
    m = re.search(r'loc\((.*)\)\s*$', line)
    ls = lines_of(m[1]) if m else []
    if not any(start <= x < end for x in ls): continue
    op = re.search(r'= (\"?[\w.]+\"?)', line) or re.search(r'^\s*(\"?[\w.]+\"?)', line)
    if op: ops[op[1]] += 1
    if "tt.reduce" in line: reds.append(line.strip()[:300])
print(f"{func}: gen lines {start}-{end}")
for k, v in ops.most_common(40): print(f"  {v:4d} {k}")
for r in reds[:6]: print("  RED", r)
