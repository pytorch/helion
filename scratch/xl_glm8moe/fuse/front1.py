"""World-1 compile + check of the front (replicated q_a): torchrun --nproc-per-node 1 front1.py"""
import dataclasses, os, torch, torch.distributed as dist
from pretuned_kernels.megakernels._distributed import initialize_group
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_partials
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup, glm5_3_attn_front_tp4 as fm
_, _, group = initialize_group("front1")
dev = torch.device("cuda", torch.cuda.current_device())
SH = dataclasses.replace(_setup.AttnShape(), heads=int(os.environ.get("HEADS", "8")))
for T in (6, 1):
    w, x, cs, pos, kv, loc = fm._inputs(SH, 0, 0, T, dev)
    w["q_a_local"] = w["qkv_a"][: SH.q_lora].contiguous()
    part = symmetric_partials(T, SH.q_lora, group.group_name, dev)
    args = fm._args(w, x, cs, pos, kv, loc, part[0], group.group_name)
    ql, q8 = fm.compile_kernel(args)(*args)
    torch.cuda.synchronize()
    rl, rq, rk = _setup.front_reference(x, w, pos, cs, SH)
    rr = lambda a, b: ((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()).item()
    print(f"T={T} q_lora {rr(ql, rl):.2e} q8 {rr(q8, rq):.2e} cache {rr(kv[loc], rk):.2e}", flush=True)
    if os.environ.get("TIME"):
        from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
        L = [fm._inputs(SH, i, 0, T, dev) for i in range(8)]
        A = []
        for i, (w2, x2, cs2, pos2, kv2, loc2) in enumerate(L):
            w2["q_a_local"] = w2["qkv_a"][: SH.q_lora].contiguous()
            A.append(fm._args(w2, x2, cs2, pos2, kv2, loc2, part[i % 2], group.group_name))
        med, mn = graph_time(lambda: [fm.compile_kernel(a)(*a) for a in A], 8, 4)
        print(f"T={T} us/layer med {med:.2f} min {mn:.2f}", flush=True)
dist.destroy_process_group()
