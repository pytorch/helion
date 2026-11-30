"""torchrun --nproc-per-node=4 muse_chain.py OUTDIR  (TP4, or TP8 over 2 nodes)

Chained-layer timing of the Muse Spark verify layer megakernel from the tree in $TREE: a proxy for verify-step time,
where each layer launches under the previous layer's PDL tail (the served chain), not from an idle GPU.

Per image mix: CASES distinct layer cases (own weights / workspaces / KV, so each launch streams its own weights),
one CUDA graph of LAUNCHES back-to-back launches cycling through them (default pattern "sssg": 3 sliding-window
layers, then 1 global, as distinct cases; b / t: the bf16-expert first / last layer images), timed
  chainA = rank-aligned clean-flush cold replay of the whole graph (fabtime.cold_aligned) / LAUNCHES  (us/layer)
  chainW = back-to-back warm replays / LAUNCHES                                                  (us/layer)
Outputs OUTDIR/chain.json (rank 0) and OUTDIR/hash_rank{r}.json (digest of the last launch's outputs, for bitwise A/B).
Env: PATTERN (default sssg), ROUNDS (pattern repeats in the graph, default 3), SEQ (context, default 3000).
"""

import hashlib
import json
import os
import sys

tree = os.path.realpath(os.environ["TREE"])
outdir = sys.argv[1]
sys.path[:] = [p for p in sys.path if not os.path.isdir(os.path.join(p, "pretuned_kernels"))]
sys.path.insert(0, tree)
os.makedirs(outdir, exist_ok=True)
sys.path.insert(1, "/home/eche/local/fin/bench/lib")
import fabtime  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

import helion  # noqa: E402
from pretuned_kernels.megakernels.muse_spark import layer  # noqa: E402
layer.EXPERT_POOL = int(os.environ.get("MB_POOL", layer.EXPERT_POOL))  # harness copy: routing pool

PATTERN = os.environ.get("PATTERN", "sssg")
ROUNDS = int(os.environ.get("ROUNDS", "3"))
SEQ = int(os.environ.get("SEQ", "3000"))
rank = int(os.environ["RANK"])
for f in (helion.__file__, layer.__file__):
    if not os.path.realpath(f).startswith(tree + "/"):
        sys.exit(f"wrong tree: {f} not under {tree}")


def _digest(t):
    t = t.detach().contiguous()
    return hashlib.sha1(t.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]


@torch.inference_mode()
def main():
    _, _, group = layer.initialize_group("muse chain")
    world = group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    cos_sin = layer._rope_cache(device)
    attention, qkv = layer._attention_inputs(layer.LayerDims.of(world), SEQ, 1000 + 17 * rank, cos_sin)
    stream = torch.randn(layer.TOKENS, layer.HIDDEN, generator=torch.Generator().manual_seed(2)).to(device)
    cases = []
    for kind in PATTERN:
        # s / g: NVFP4 sliding-window / global; b: the bf16-expert first layer; t: the bf16-expert final-norm last layer
        case = layer._make_case(group, device, global_attn=(kind in "gt"), expert_bf16=(kind in "bt"),
                                final_norm=(kind == "t"))
        case.tensors.clear()
        cases.append(case)
        torch.cuda.empty_cache()
    torch.cuda.synchronize()
    dist.barrier()

    def call():
        out = None
        for _ in range(ROUNDS):
            for case in cases:
                out, s = case.host(qkv=qkv, stream=stream, weights=case.weights, attention=attention)
        return out, s

    graph, (out, s) = layer._capture(call)
    launches = ROUNDS * len(cases)
    graph.replay()
    torch.cuda.synchronize()
    with open(os.path.join(outdir, f"hash_rank{rank}.json"), "w") as f:
        json.dump({"out": _digest(out), "stream": _digest(s)}, f)
    res = {}
    for trial in range(3):
        cold = fabtime.cold_aligned(graph.replay, trials=31) / launches
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        dist.barrier()
        start.record()
        for _ in range(20):
            graph.replay()
        end.record()
        end.synchronize()
        warm = torch.tensor(start.elapsed_time(end) * 1e3 / 20 / launches, device="cuda", dtype=torch.float64)
        dist.all_reduce(warm, op=dist.ReduceOp.MAX)
        res.setdefault("chainA", []).append(round(cold, 3))
        res.setdefault("chainW", []).append(round(float(warm.item()), 3))
    if rank == 0:
        res.update(pattern=PATTERN, rounds=ROUNDS, seq=SEQ, world=world, launches=launches)
        with open(os.path.join(outdir, "chain.json"), "w") as f:
            json.dump(res, f, indent=1)
        print("CHAIN", json.dumps(res), flush=True)
    dist.destroy_process_group()


main()
