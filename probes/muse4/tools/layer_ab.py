"""layer_ab.py OUT.pt (FULL=1: the whole draft step, all layers + tail, and its outputs as res*): the drafter's entry + FIRST layer launch at W1 TP4-shape proxy (bench_chain_fused2's seeded
random weights and inputs, CTX env), then every layer workspace / pool dumped (compare two overlays with --cmp A B)."""
import os
import sys

import torch
import torch.distributed as dist

if sys.argv[1] == "--cmp":
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    for k in a:
        x, y = a[k], b[k]
        if x.dtype in (torch.float32, torch.bfloat16, torch.float16):
            d = (x.float() - y.float()).abs()
            n = int((d > 0).sum())
            print(f"  {k:14s} {tuple(x.shape)} diff {n}/{x.numel()}" + (f" max {d.max():.3g}" if n else ""))
        else:
            print(f"  {k:14s} equal {torch.equal(x, y)}")
    sys.exit()

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 300))
torch.cuda.set_device(0)
dist.init_process_group("nccl", world_size=1, rank=0, device_id=torch.device("cuda", 0))
from sglang.kernels.ops.muse_spark.helion_megakernels.draft_megakernel import (  # noqa: E402
    DraftLayerWeights, DraftMegakernels, DraftScalars)

dev = torch.device("cuda", 0)
sw = 4
H, I, B, D, KVH, HQ = 8192, 28672 // sw, 8, 128, 8 // sw, 64 // sw
NQ, V, L = (HQ + 2 * KVH) * D, 202048 // sw, 5
g = torch.Generator(device=dev).manual_seed(0)


def r(*s, scale=0.02):
    return (torch.randn(*s, generator=g, device=dev) * scale).to(torch.bfloat16)


layers = [DraftLayerWeights(
    wo=r(H, HQ * D), w_post=r(H, scale=1.0), wcm=r(2048, H), base_m0=r(2, H, scale=1.0),
    base_m1=r(2, H, scale=1.0), wgu=r(2, I, H), wd=r(H, I), w_in=r(H, scale=1.0), wca=r(2048, H),
    base_a0=r(2, H, scale=1.0), base_a1=r(2, H, scale=1.0), wqkv=r(NQ, H), q_norm=r(D, scale=1.0),
    k_norm=r(D, scale=1.0)) for _ in range(L)]
sc = DraftScalars(block=B, window=2047, attn_scale=D ** -0.5, eps=1e-5, qk_eps=1e-5, emb_eps=1e-5,
                  mult=0.1767766952966369, softcap=20.0, topk=16)
mk = DraftMegakernels(
    device=dev, group=dist.group.WORLD, scalars=sc, layers=layers, final_norm=r(H, scale=1.0),
    hidden_norm=r(H, scale=1.0), fc_rows=r(H, 5 * H), wkv=r(L * 2 * KVH * D, H),
    k_norms=r(L, D, scale=1.0), cos_sin=torch.randn(65536, D, generator=g, device=dev), lm_w=r(V, H), vocab_start=0,
    emb_w=r(V, H), mask_row=r(H, scale=1.0), w_sel=r(256, H), pred_cb=r(202048, 256), succ_cb=r(202048, 256),
    num_kv_heads=KVH, head_dim=D)
slots = 64 * 128
kp = [r(slots, KVH, D, scale=1.0) for _ in range(L)]
vp = [r(slots, KVH, D, scale=1.0) for _ in range(L)]
P = int(os.environ.get("CTX", "300"))
common = dict(anchor=torch.tensor([5], device=dev), prefix=torch.tensor([P], dtype=torch.int64, device=dev),
              out_loc=torch.arange(P, P + B, device=dev),
              req_to_token=torch.arange(slots, dtype=torch.int32, device=dev)[None, :],
              kv_map=torch.arange(slots, dtype=torch.int64, device=dev),
              req_idx=torch.zeros(1, dtype=torch.int64, device=dev), k_pools=kp, v_pools=vp)


class _Stop(Exception):
    pass


layer = mk._layer
calls = []


def first_layer_only(**kw):
    out = layer(**kw)
    calls.append(1)
    torch.cuda.synchronize()
    if len(calls) >= int(os.environ.get("STOP_AFTER", "1")):
        raise _Stop
    return out


res = None
if os.environ.get("FULL"):
    res = mk.draft(**common, ctx_commit=torch.zeros(1, dtype=torch.int32, device=dev))
    torch.cuda.synchronize()
else:
    mk._layer = first_layer_only
    try:
        mk.draft(**common, ctx_commit=torch.zeros(1, dtype=torch.int32, device=dev))
    except _Stop:
        pass
dump = {k: v.detach().clone().cpu() for k, v in mk.ws.items()}
for i, t in enumerate(res if isinstance(res, (tuple, list)) else [res] if res is not None else []):
    if isinstance(t, torch.Tensor):
        dump[f"res{i}"] = t.detach().clone().cpu()
for i, t in enumerate(mk.qkv):
    dump[f"qkv{i}"] = t.clone().cpu()
for i, t in enumerate(mk.residual):
    dump[f"residual{i}"] = t.clone().cpu()
for i, t in enumerate(mk.coef_a):
    dump[f"coef_a{i}"] = t.clone().cpu()
for i in range(L):
    dump[f"k{i}"] = kp[i].clone().cpu()
    dump[f"v{i}"] = vp[i].clone().cpu()
if os.environ.get("QC_CHECK"):
    qp = mk.ws["qkv_part"].float()  # [kq, rows, nq]
    xq = torch.zeros(B, NQ, device=dev)
    for kp_ in range(qp.shape[0]):
        xq = xq + qp[kp_, :B]
    xq = xq.bfloat16().float().view(B, -1, D)
    pos = P + torch.arange(B, device=dev)
    cs = mk.cos_sin if hasattr(mk, "cos_sin") else None
    for li, lw in enumerate(layers):
        qh = HQ
        wn = torch.cat([lw.q_norm.float()[None].expand(qh, D), lw.k_norm.float()[None].expand(KVH, D)])
        inv = 1.0 / torch.sqrt((xq[:, :qh + KVH] ** 2).sum(-1) / D + 1e-5)
        xn = (xq[:, :qh + KVH] * inv[..., None] * wn).bfloat16().float()
        half = D // 2
        xnp = torch.cat([xn[..., half:], xn[..., :half]], -1)
        csr = cs.float()[pos]
        cos = torch.cat([csr[:, :half], csr[:, :half]], -1)[:, None]
        sin = torch.cat([csr[:, half:], csr[:, half:]], -1)[:, None]
        sign = torch.cat([-torch.ones(half, device=dev), torch.ones(half, device=dev)])
        roped = (xn * cos + sign * xnp * sin).bfloat16().view(B, -1)
        for qi, qt in enumerate(mk.qkv):
            got = qt[:B, :(qh + KVH) * D]
            n = int((got != roped).sum())
            print(f"QC_CHECK layer w{li} vs qkv{qi}: mismatches {n}" + (f" e.g. {(got != roped).nonzero()[:3].tolist()} got {got[got != roped][:3].tolist()} ref {roped[got != roped][:3].tolist()}" if 0 < n < 50 else ""))
torch.save(dump, sys.argv[1])
print("dumped", len(dump), "tensors; layer calls", len(calls))
dist.destroy_process_group()
