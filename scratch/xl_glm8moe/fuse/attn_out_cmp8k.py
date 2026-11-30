"""[xl copy of glm8 attn_out_cmp8f.py: KTOP trees (top-k in out) pass the bias and check the out kernel's picks]
GLM-5.3 TP4 attention-out: stock SGLang chain vs the Helion megakernel (final tree) on IDENTICAL inputs.

Module boundary (both arms): FP8 query rows [T, 16, 576] + the FP8 MLA cache + each row's top-2048 slots ->
sparse MLA -> W_UV -> o_proj (this rank's partial) -> all-reduce over the 4 ranks + residual add -> post-attention
RMSNorm. Outputs: normed hidden, residual out (+ the sparse MLA / value rows for the check).

Stock = what SGLang main f4284f29ba runs for this boundary under the decode CUDA graph (DSA backend, trtllm decode,
production command defaults; verified from the served T=6 profile kernel names):
  flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla (trtllm-gen sparse MLA, dsa_backend.py call shape:
    q [rows, 1, heads, 576], kv [-1, 1, 64, 576], block_tables = top-k slots [rows, 1, 2048], sparse_mla_top_k 2048,
    max_seq_len = req_to_token width (served context_len 1048576 + 4), multi-CTA KV counter)
  -> torch.bmm(attn^T, w_vc) into the [rows, heads*256] buffer (forward_mla.py)
  -> o_proj: flashinfer mm_bf16(x, W^T, pdl=True, backend="cute-dsl") (unquant.py low-M autotune path; tactics from
     the served FlashInfer autotune cache)
  -> flashinfer allreduce_fusion kARResidualRMSNorm (mnnvl workspace, oneshot auto, PDL) (communicator).
Ours = pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_out_tp4 (one launch: all of the above).

Timing = the module benches' graph_time: LAYERS distinct weight/cache copies back to back, REPS times in one CUDA
graph, 10 replays, median / min us per layer; weights cold by footprint (8 x 54 MB). Rounds alternate stock / ours.
  torchrun --nproc-per-node=4 attn_out_cmp.py     env: TOKENS (6,1) CONTEXTS (2048,8192) LAYERS (8) REPS (4)
                                                       ROUNDS (3) PROF (1) MAXSEQ (1048580) CACHE
"""
import math
import os

import torch
import torch.distributed as dist

from pretuned_kernels.megakernels._qwen3_5_tp4 import (
    SIGNAL_PAD_BYTES,
    WORLD_SIZE,
    all_reduce_norm,
    graph_time,
    symmetric_partials,
)
from pretuned_kernels.megakernels._distributed import initialize, initialize_group
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup
from pretuned_kernels.megakernels.glm5_3_tp4._setup import NORM_EPS
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_out_tp4 import SCALE_LOG2, compile_kernel
import pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_out_tp4 as OUT_MOD
# [glm8] trees with the router fold: ours also computes the next MoE's router logits (stock: the MoE's router GEMM)
FOLD = hasattr(OUT_MOD, "router_fold_weights")
import inspect as _inspect  # noqa: E402
# [glm8] fold v2: o_proj carries Q_r's rows, the partial record the router words, logits are output 3
FOLD2 = "router_terms" in _inspect.signature(OUT_MOD.glm5_3_attn_out_tp4.fn).parameters
LOGITS = 3
KTOP = "topk_ids" in _inspect.signature(OUT_MOD.glm5_3_attn_out_tp4.fn).parameters

_, _, group = initialize_group("attn_out_cmp8")  # [glm8] any world, one node or two trays
rank, world = group.rank(), group.size()
dev = torch.device("cuda", torch.cuda.current_device())
TOKENS = [int(t) for t in os.environ.get("TOKENS", "6,1").split(",")]
CONTEXTS = [int(c) for c in os.environ.get("CONTEXTS", "2048,8192").split(",")]
LAYERS = int(os.environ.get("LAYERS", "8"))
REPS = int(os.environ.get("REPS", "4"))
ROUNDS = int(os.environ.get("ROUNDS", "3"))
PROF = int(os.environ.get("PROF", "1"))
MAXSEQ = int(os.environ.get("MAXSEQ", str(1048576 + 4)))
CACHE = os.environ.get(
    "CACHE",
    "/checkpoint/pytorch/eche/glm/cache/sglang_main/flashinfer/autotune/0.7.4/sm103/5cb866afb7faf50a")
import dataclasses  # noqa: E402
SH = dataclasses.replace(_setup.AttnShape(), heads=64 // world,  # [glm8] per-rank heads at this world
                         top_k=int(os.environ.get("TOPK", "2048")))  # [glm8] TOPK: a narrower pick list (probes)
H, HEADS, L, R, V, TOPK, PAGE = SH.hidden, SH.heads, SH.kv_lora, SH.rope, SH.v_head, SH.top_k, SH.page
D = L + R


def say(s):
    if rank == 0:
        print(s, flush=True)


import flashinfer.comm as fic  # noqa: E402
import flashinfer.decode  # noqa: E402
from flashinfer.autotuner import AutoTuner  # noqa: E402
from flashinfer.comm.mnnvl import TorchDistBackend  # noqa: E402
from flashinfer.gemm import mm_bf16  # noqa: E402
from sglang.srt.layers.attention.trtllm_mla_backend import make_persistent_multi_ctas_kv_counter_buffer  # noqa: E402

tuner = AutoTuner.get()
cache_file = os.path.join(CACHE, f"rank_tp{rank}_pp0_dp0.json")
say(f"autotune cache {cache_file}: loaded={tuner.load_configs(cache_file) if os.path.exists(cache_file) else 'MISSING'}")
cpu_group = dist.new_group(backend="gloo")


class _FixedTorchDistBackend(TorchDistBackend):
    """SGLang's flashinfer_comm_fusion wrapper: NCCL group for device mapping, gloo for broadcasts."""

    def __init__(self, device_group, cpu_group):
        super().__init__(group=device_group)
        self._cpu_group = cpu_group

    def bcast(self, data, root):
        ranks = dist.get_process_group_ranks(self._cpu_group)
        obj = [data]
        dist.broadcast_object_list(obj, src=ranks[root], group=self._cpu_group)
        return obj[0]


workspace = None
if world > 1:
    workspace = fic.create_allreduce_fusion_workspace(
        backend="mnnvl", world_size=world, rank=rank, max_token_num=2048, hidden_dim=H, dtype=torch.bfloat16,
        gpus_per_node=int(os.environ.get("LOCAL_WORLD_SIZE", world)), comm_backend=_FixedTorchDistBackend(group, cpu_group), group=group)
    say(f"allreduce fusion workspace backend={workspace.backend}")
trt_workspace = torch.zeros(384 << 20, dtype=torch.uint8, device=dev)
counter = make_persistent_multi_ctas_kv_counter_buffer(device=dev, num_q_heads=HEADS, max_batch_size=64)


class Layer:
    """One layer copy: this rank's W_UV / o_proj (the module benchmark's seeds) and its cache at (T, context)."""

    def __init__(self, i):
        w = _setup.out_weights(SH, seed=1000 * i + rank, device=dev)
        self.w_uv = w["w_uv"]  # [heads, v, latent] contiguous; stock's w_vc = its transpose view
        self.o_proj = w["o_proj"]  # [hidden, heads * v]
        self.w = w
        self.i = i
        gr = torch.Generator(device=dev).manual_seed(1000 * i + 5)  # the router: TP-replicated (no rank in the seed)
        self.router = (torch.randn(256, H, generator=gr, device=dev) * 0.02).to(torch.bfloat16)
        self.bias = torch.randn(256, generator=gr, device=dev) * 0.05
        self.fold = ()

    def set_point(self, T, context):
        c = _setup.make_cache(T, context, SH, seed=self.i, device=dev)
        self.q, self.kv, self.topk = c["q"], c["kv_cache"], c["topk"]
        self.lens = torch.tensor([context + t + 1 for t in range(T)], dtype=torch.int32, device=dev)
        self.attn_v = torch.empty(T, HEADS * V, dtype=torch.bfloat16, device=dev)
        self.partial = torch.empty(T, H, dtype=torch.bfloat16, device=dev)


def stock_layer(Lr, residual, norm_weight):
    T = Lr.q.shape[0]
    attn = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
        query=Lr.q.view(T, 1, HEADS, D), kv_cache=Lr.kv.view(-1, 1, PAGE, D), workspace_buffer=trt_workspace,
        qk_nope_head_dim=SH.nope, kv_lora_rank=L, qk_rope_head_dim=R, block_tables=Lr.topk.unsqueeze(1),
        seq_lens=Lr.lens, max_seq_len=MAXSEQ, sparse_mla_top_k=TOPK, bmm1_scale=_setup.SOFTMAX_SCALE,
        backend="trtllm-gen", skip_softmax_threshold_scale_factor=None, sparse_mla_top_k_lens=None,
        multi_ctas_kv_counter_buffer=counter).view(T, HEADS, L)
    torch.bmm(attn.transpose(0, 1), Lr.w_uv.transpose(1, 2), out=Lr.attn_v.view(T, HEADS, V).transpose(0, 1))
    mm_bf16(Lr.attn_v, Lr.o_proj.T, None, pdl=True, out=Lr.partial, backend="cute-dsl")
    if workspace is None:
        r = (Lr.partial.float() + residual.float()).to(torch.bfloat16)
        rf = r.float()
        norm = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + NORM_EPS) * norm_weight.float()).to(torch.bfloat16)
        return norm, r, attn
    norm_out = torch.empty_like(Lr.partial)
    res_out = torch.empty_like(residual)
    fic.allreduce_fusion(
        input=Lr.partial, workspace=workspace, pattern=fic.AllReduceFusionPattern.kARResidualRMSNorm,
        launch_with_pdl=True, trigger_completion_at_end=False, residual_out=res_out, norm_out=norm_out,
        residual_in=residual, rms_gamma=norm_weight, rms_eps=NORM_EPS, use_oneshot=None)
    return norm_out, res_out, attn


def ours_layer(Lr, residual, norm_weight, partial_buf):
    args = (Lr.q, Lr.kv, Lr.topk, Lr.w_uv, Lr.o_ext if FOLD2 else Lr.o_proj, SCALE_LOG2, residual, norm_weight,
            partial_buf, *((None, 0) if not Lr.fold and "rank" in _inspect.signature(OUT_MOD.glm5_3_attn_out_tp4.fn).parameters
                           else Lr.fold), group.group_name)
    return compile_kernel(args)(*args)  # [glm8] config derived at bind


def rel_rms(a, b):
    a, b = a.float(), b.float()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30)).item()


def slowest(x):
    t = torch.tensor([x], device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def kernel_table(step, calls):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    from contextlib import nullcontext
    from torch.profiler import ProfilerActivity, profile
    with (profile(activities=[ProfilerActivity.CUDA]) if rank == 0 else nullcontext()) as prof:
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
    dist.barrier()
    if rank != 0:
        return
    evs = [e for e in prof.events() if e.device_type.name == "CUDA"]
    stats = {}
    for e in evs:
        d = stats.setdefault(e.name[:100], [0, 0.0])
        d[0] += 1
        d[1] += e.time_range.end - e.time_range.start
    n = 3 * calls
    for name, (cnt, dur) in sorted(stats.items(), key=lambda kv: -kv[1][1]):
        print(f"    {dur / n:7.2f} us/layer  {cnt / n:4.1f}x  {name}", flush=True)
    t0 = min(e.time_range.start for e in evs)
    t1 = max(e.time_range.end for e in evs)
    print(f"    span {(t1 - t0) / n:7.2f} us/layer (3 replays, profiled)", flush=True)


layers = [Layer(i) for i in range(LAYERS)]
say(f"world {world} layers {LAYERS} reps {REPS} rounds {ROUNDS} max_seq_len {MAXSEQ}; "
    f"weights {(2 * H * HEADS * V + 2 * HEADS * V * L) / 1e6:.1f} MB/layer/rank")
g = torch.Generator(device=dev)
g.manual_seed(3)
for T in TOKENS:
    residual = torch.randn(T, H, generator=g, device=dev).to(torch.bfloat16)
    norm_weight = (1 + 0.1 * torch.randn(H, generator=g, device=dev)).to(torch.bfloat16)
    partials = symmetric_partials(T, H + 512 * FOLD2, group.group_name, dev)
    if FOLD2:
        for Lr in layers:
            Lr.o_ext, terms = OUT_MOD.router_fold_weights(Lr.router, norm_weight, Lr.o_proj, rank, world)
            Lr.fold = (terms, rank)
    elif FOLD:
        for Lr in layers:
            Lr.fold = (OUT_MOD.router_args(Lr.router, norm_weight, Lr.o_proj, residual, group, Lr.bias)
                       if KTOP else OUT_MOD.router_args(Lr.router, norm_weight, Lr.o_proj, residual, group))
    for context in CONTEXTS:
        for Lr in layers:
            Lr.set_point(T, context)
        torch.cuda.empty_cache()
        tag = f"T={T} ctx={context}"
        # ---- check (layer 0 and every copy's output): stock vs ours vs the torch reference
        miss0 = tuner.stats.cache_misses
        worst = [0.0] * 4
        fold_rms, fold_flips = 0.0, 0
        ktop_self, ktop_stock = 0, 0
        for i, Lr in enumerate(layers):
            s_norm, s_res, s_attn = stock_layer(Lr, residual, norm_weight)
            o = ours_layer(Lr, residual, norm_weight, partials[i % 2])
            torch.cuda.synchronize()
            # [glm8] trees whose W_UV merges the splits return no sparse MLA output (o = out, res, attn_v)
            o_attn, o_v = (None, o[2]) if len(o) == 3 or FOLD2 or FOLD else (o[2], o[3])
            worst[0] = max(worst[0], rel_rms(o_attn, s_attn) if o_attn is not None else 0.0)
            worst[1] = max(worst[1], rel_rms(o_v.reshape(T, -1), Lr.attn_v))
            worst[2] = max(worst[2], rel_rms(o[1], s_res))
            worst[3] = max(worst[3], rel_rms(o[0], s_norm))
            if FOLD:  # the folded logits vs stock's MoE gate on its normed output; picks as in the routing
                lref = s_norm.float() @ Lr.router.float().T
                fold_rms = max(fold_rms, rel_rms(o[LOGITS], lref))
                pick = lambda lg: torch.sort(torch.sigmoid(lg) + Lr.bias, dim=-1, descending=True, stable=True)[1][:, :8]  # noqa: E731
                fold_flips += int((pick(o[LOGITS]).sort(-1).values != pick(lref).sort(-1).values).any(-1).sum())
                if KTOP:  # the out kernel's picks vs a stable sort of its own logits (exact) and vs stock's gate
                    kid = Lr.fold[4][:T].long().sort(-1).values
                    ktop_self += int((kid != pick(o[LOGITS]).sort(-1).values).any(-1).sum())
                    ktop_stock += int((kid != pick(lref).sort(-1).values).any(-1).sum())
            if i == 0:
                attn_ref, v_ref, partial_ref = _setup.out_reference(Lr.q, Lr.kv, Lr.topk, Lr.w, SH)
                if world > 1:
                    norm_ref, res_ref = all_reduce_norm(partial_ref, residual, norm_weight, NORM_EPS)
                else:
                    res_ref = (partial_ref.float() + residual.float()).to(torch.bfloat16)
                    rf = res_ref.float()
                    norm_ref = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + NORM_EPS)
                                * norm_weight.float()).to(torch.bfloat16)
                say(f"[{tag}] layer0 vs torch reference (rel-rms): sparse MLA stock {rel_rms(s_attn, attn_ref):.2e} "
                    f"ours {rel_rms(o_attn, attn_ref) if o_attn is not None else float('nan'):.2e} | value rows stock "
                    f"{rel_rms(Lr.attn_v, v_ref.reshape(T, -1)):.2e} ours {rel_rms(o_v.reshape(T, -1), v_ref.reshape(T, -1)):.2e}"
                    f" | output stock {rel_rms(s_norm, norm_ref):.2e} "
                    f"ours {rel_rms(o[0], norm_ref):.2e} | residual_out stock {rel_rms(s_res, res_ref):.2e} "
                    f"ours {rel_rms(o[1], res_ref):.2e}")
        say(f"[{tag}] ours vs stock, worst over {LAYERS} copies (rel-rms): sparse MLA {worst[0]:.2e} value rows "
            f"{worst[1]:.2e} residual_out {worst[2]:.2e} output {worst[3]:.2e}; "
            f"autotune cache misses {tuner.stats.cache_misses - miss0}"
            + (f"; router fold logits rel-rms {fold_rms:.2e}, tokens whose picks differ {fold_flips}/{LAYERS * T}"
               if FOLD else "")
            + (f"; out-kernel picks differ from its logits' sort {ktop_self}/{LAYERS * T}, from stock's gate "
               f"{ktop_stock}/{LAYERS * T}" if KTOP else ""))

        def step_stock():
            for Lr in layers:
                stock_layer(Lr, residual, norm_weight)

        def step_ours():
            for i, Lr in enumerate(layers):
                ours_layer(Lr, residual, norm_weight, partials[i % 2])

        for rnd in range(ROUNDS):
            order = (("stock", step_stock), ("ours", step_ours)) if rnd % 2 == 0 else \
                (("ours", step_ours), ("stock", step_stock))
            res = {}
            for name, step in order:
                med, mn = graph_time(step, LAYERS, REPS)
                res[name] = (slowest(med), slowest(mn), med)
            say(f"[{tag}] r{rnd + 1} us/layer (slowest rank) stock med {res['stock'][0]:.2f} min {res['stock'][1]:.2f}"
                f" | ours med {res['ours'][0]:.2f} min {res['ours'][1]:.2f} | stock/ours {res['stock'][0] / res['ours'][0]:.3f}")
        if PROF:
            say(f"[{tag}] stock per-kernel (rank 0, one graph of {LAYERS} layers):")
            kernel_table(step_stock, LAYERS)
            say(f"[{tag}] ours per-kernel:")
            kernel_table(step_ours, LAYERS)
dist.barrier()
dist.destroy_process_group()
