"""draft_codegen.py OUTDIR: the drafter layer / tail kernels' generated code at WORLD (env, default 4) per-rank TP
shapes, on a fake process group (rank 0, plain symmetric buffers, every rank's copy = this tensor): codegen only,
for deriving positional config lists (indexing, range_warp_specializes) at the served world size.
Env: CFG (json, as the bench), DRAFT_GLUON (kernels on the gluon backend), COMPILE=1 also compiles (TTGIR/PTX)."""
import inspect
import json
import os
import sys

import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
from torch.testing._internal.distributed.fake_pg import FakeStore

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
W = int(os.environ.get("WORLD", "4"))
dist.init_process_group(backend="fake", store=FakeStore(), rank=0, world_size=W)
import torch.distributed._symmetric_memory as symm_mem  # noqa: E402

symm_mem.empty = lambda *s, dtype=None, device=None, **_: torch.empty(*s, dtype=dtype, device=device)
symm_mem.rendezvous = lambda *a, **k: None


def _fake_remote(t, group_name):
    return [t] * c10d._resolve_process_group(group_name).size()


_fake_remote.default = torch.ops.symm_mem.get_remote_tensors.default
_REAL_REMOTE = torch.ops.symm_mem.get_remote_tensors


class _host_remote:
    # The fake only while the compiled host code runs: Helion's tracer must see the real op (else the ranks'
    # copies alias in its dependency analysis).
    def __enter__(self):
        torch.ops.symm_mem.get_remote_tensors = _fake_remote

    def __exit__(self, *exc):
        torch.ops.symm_mem.get_remote_tensors = _REAL_REMOTE

from sglang.kernels.ops.muse_spark.helion_megakernels.draft_megakernel import (  # noqa: E402
    DraftLayerWeights, DraftMegakernels, DraftScalars)

dev = torch.device("cuda", 0)
H, I, B, D, KVH, HQ = 8192, 28672 // W, 8, 128, 8 // W, 64 // W
NQ, V, L = (HQ + 2 * KVH) * D, 202048 // W, 5


def r(*s, scale=0.02):
    return (torch.randn(*s, device=dev) * 0.02).to(torch.bfloat16)


layers = [DraftLayerWeights(
    wo=r(H, HQ * D), w_post=r(H), wcm=r(2048, H), base_m0=r(2, H), base_m1=r(2, H), wgu=r(2, I, H), wd=r(H, I),
    w_in=r(H), wca=r(2048, H), base_a0=r(2, H), base_a1=r(2, H), wqkv=r(NQ, H), q_norm=r(D), k_norm=r(D))
    for _ in range(L)]
sc = DraftScalars(block=B, window=2047, attn_scale=D ** -0.5, eps=1e-5, qk_eps=1e-5, emb_eps=1e-5,
                  mult=0.1767766952966369, softcap=20.0, topk=16)
CFG = os.environ.get("CFG")
cfg = json.loads(CFG) if CFG else None
mk = DraftMegakernels(
    device=dev, group=dist.group.WORLD, scalars=sc, layers=layers, final_norm=r(H), hidden_norm=r(H),
    fc_rows=r(H // W, 5 * H), wkv=r(L * 2 * KVH * D, H), k_norms=r(L, D),
    cos_sin=torch.empty(65536, D, device=dev), lm_w=r(V, H), vocab_start=0, emb_w=r(V, H), mask_row=r(H),
    w_sel=r(256, H), pred_cb=r(202048, 256), succ_cb=r(202048, 256), num_kv_heads=KVH, head_dim=D, config=cfg)
slots, P = 64 * 128, 1000
kp = [r(slots, KVH, D) for _ in range(L)]
vp = [r(slots, KVH, D) for _ in range(L)]
common = dict(anchor=torch.tensor([5], device=dev), prefix=torch.tensor([P], device=dev),
              out_loc=torch.arange(P, P + B, device=dev), req_to_token=torch.zeros(1, slots, dtype=torch.int32, device=dev),
              kv_map=torch.arange(slots, device=dev), req_idx=torch.zeros(1, dtype=torch.int64, device=dev),
              k_pools=kp, v_pools=vp)
for name, kern, kw in (
        ("layer", mk._layer, mk._layer_args(0, attn=True, nxt=True, **common)),
        ("tail", mk._tail, dict(mk._layer_args(L - 1, attn=True, nxt=False, **common), y_q=mk.y_q, y_scale=mk.y_scale))):
    args = kern.normalize_args(**kw)
    bound = kern.bind(args)
    config = kern.configs[0]
    facts = [dict(i=f.indexing_index, kind=f.kind, t=f.tensor_name, mm=f.matmul_operand, nd=f.ndim)
             for f in bound.config_spec.memory_op_facts]
    json.dump(facts, open(f"{out}/{name}.facts.json", "w"))
    if os.environ.get("FACTS_ONLY"):
        print(name, len(facts), "memory ops", flush=True)
        continue
    code = bound.to_triton_code(config)
    open(f"{out}/{name}.py", "w").write(code)
    open(f"{out}/{name}.cfg", "w").write(repr(config) + "\n")
    print(name, len(code.splitlines()), "lines", flush=True)
    if os.environ.get("COMPILE"):
        import glob, shutil
        from helion.autotuner.benchmark_provider import _triton_compile
        from triton import knobs
        cache = f"{out}/_cache_{name}"
        shutil.rmtree(cache, ignore_errors=True)
        knobs.cache.dir = cache
        fn = bound.compile_config(config, allow_print=False)
        with _host_remote():
            err = _triton_compile(fn, args, config, bound)
        print(name, "compile", err)
        for ext in ("ttgir", "ptx", "json"):
            for f in glob.glob(f"{cache}/*/*.{ext}"):
                if not os.path.basename(f).startswith("__grp__"):
                    shutil.copy(f, f"{out}/{name}.{ext}")
