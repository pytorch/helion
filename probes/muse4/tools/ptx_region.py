"""PTX instructions attributed (by .loc) to a line range of the generated Python file.

    python ptx_region.py PTX PYFILE_SUBSTR LO HI"""
import collections
import re
import sys

path, sub, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
files, cur, cnt = {}, None, collections.Counter()
for l in open(path):
    m = re.match(r'\s*\.file\s+(\d+)\s+"([^"]+)"', l)
    if m:
        files[m.group(1)] = m.group(2)
for l in open(path):
    s = l.strip()
    m = re.match(r'\.file\s+(\d+)\s+"([^"]+)"', s)
    if m:
        files[m.group(1)] = m.group(2)
        continue
    m = re.match(r"\.loc\s+(\d+)\s+(\d+)\s+\d+", s)
    if m:
        cur = (files.get(m.group(1), ""), int(m.group(2)))
        continue
    if not s or s.startswith(("//", ".", "$", "{", "}")) or cur is None:
        continue
    if sub not in cur[0] or not (lo <= cur[1] <= hi):
        continue
    op = s.split()[0]
    if op.startswith("@"):
        op = s.split()[1]
    base = op.split(".")[0]
    key = op if base in ("ld", "st", "bar", "shfl", "cvt") else base
    key = re.sub(r"\.v\d|\.b\d+|\.u\d+|\.s\d+|\.f\d+|\.L1::\S+|\.L2::\S+", "", key) if base in ("ld", "st") else key
    cnt[key] += 1
print("instructions:", sum(cnt.values()))
for k, v in cnt.most_common(25):
    print(f"  {v:6d} {k}")
