"""ttgcheck.py A_DIR B_DIR: per case, TTGIR identical (locations stripped) or DIFF with convert / load / layout-def
counts and the PTX instruction-count change."""
import glob, os, re, sys
a_dir, b_dir = sys.argv[1:3]
def norm(p):
    t = open(p).read()
    t = re.sub(r"loc\([^()]*(\([^()]*\))*[^()]*\)", "", t)
    t = re.sub(r"#loc\d* = .*\n", "", t)
    return t
def ptx_n(p):
    return sum(1 for l in open(p) if l.strip() and not l.strip().startswith(("//", ".", "$", "{", "}", "@%")) and ";" in l) if os.path.exists(p) else 0
for f in sorted(glob.glob(f"{a_dir}/*.ttgir")):
    n = os.path.basename(f)[:-6]
    g = f"{b_dir}/{n}.ttgir"
    if not os.path.exists(g):
        print(f"{n:45s} missing"); continue
    a, b = norm(f), norm(g)
    if a == b:
        print(f"{n:45s} same"); continue
    c = lambda t, s: t.count(s)
    print(f"{n:45s} DIFF converts {c(a,'ttg.convert_layout')}->{c(b,'ttg.convert_layout')} loads {c(a,'tt.load')}->{c(b,'tt.load')} "
          f"local_alloc {c(a,'ttg.local_alloc')}->{c(b,'ttg.local_alloc')} ptx {ptx_n(f[:-6]+'.ptx')}->{ptx_n(g[:-6]+'.ptx')}")
