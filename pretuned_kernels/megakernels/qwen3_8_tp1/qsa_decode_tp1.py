# ruff: noqa: ANN001, ANN002, ANN201, ANN202
# pyrefly: ignore-errors
"""Qwen3.8-Flash-Next (TP1) MTP draft decode attention on the QSA chain megakernels
(``qsa_tp1``'s decode mode): a draft decode step's QSA layer (one row per
request; SGLang: qkv_proj -> fused_qk_gemma_rmsnorm_rope_gate -> the MTP shared
selection's lookup -> fused_kv_prepare + trtllm sparse decode -> sigmoid gate ->
o_proj) as ``q38_qsa_front`` + ``q38_qsa_out`` with ``decode`` set: the indexer
roots run no work, each row attends the draft extend's captured selection plus the
positions drafted since (``QSAMTPSharedSparseIndices.lookup``'s token list), dense
when the anchor took all its groups.

``main()`` checks the chain against an FP32 torch reference (SGLang's stages, the
lookup's token list) on synthetic pools (dense and > 512-group anchors, 0..3 drafted
positions; the output as BF16 and as the fold's FP32 o_proj sums) and times it::

    PYTHONPATH=. python pretuned_kernels/megakernels/qwen3_8_tp1/qsa_decode_tp1.py [--check]
"""

from __future__ import annotations

import sys

from pretuned_kernels.megakernels.qwen3_8_tp1 import _qsa as Q
from pretuned_kernels.megakernels.qwen3_8_tp1 import qsa_tp1 as K
import torch

TAIL_W = 4  # QSAMTPSharedSparseIndices.tail_width (speculative_num_steps + 1)
FROZEN = Q.TOKEN_TOPK + Q.RATIO - 1  # the expansion's width (2051)


def expansion(blocks, length):
    """SGLang's expanded token row of an anchor of ``length`` (its selected ``blocks``; all groups when
    length // 4 <= 512): the groups' tokens, the uncompressed tail, -1 past them ([FROZEN] int32)."""
    n = length // Q.RATIO
    row = torch.full((FROZEN,), -1, dtype=torch.int32)
    if n <= Q.BLOCK_TOPK:
        row[:length] = torch.arange(length, dtype=torch.int32)
        return row
    toks = (blocks.long()[:, None] * Q.RATIO + torch.arange(Q.RATIO)).reshape(-1)
    tail = torch.arange(n * Q.RATIO, length)
    vals = torch.cat([toks, tail]).to(torch.int32)
    row[: vals.numel()] = vals
    return row


def decode_case(anchors, steps, seed=3, dev="cuda"):
    """B requests (slots 1..B) with anchor lengths ``anchors`` and ``steps`` positions drafted since (the
    decode row's length = anchor + steps): the pool (K / V, req_to_token), the MTP state rows (sel [B + 2,
    FROZEN + TAIL_W], sel_len [B + 2]; slot B + 1 = the trash row), the step metadata."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    B = len(anchors)
    lens = [a + s for a, s in zip(anchors, steps, strict=True)]
    need = [(L + Q.PAGE - 1) // Q.PAGE for L in lens]
    width = (max(lens) + 2 * Q.PAGE) // Q.PAGE * Q.PAGE
    pages = sum(need) + 8
    perm = (torch.randperm(pages - 1, generator=g) + 1).tolist()
    r2t = torch.zeros(B + 2, width, dtype=torch.int32)
    i = 0
    for b in range(B):
        for p in range(need[b]):
            r2t[b + 1, p * Q.PAGE : (p + 1) * Q.PAGE] = perm[i] * Q.PAGE + torch.arange(
                Q.PAGE, dtype=torch.int32
            )
            i += 1
    slots = pages * Q.PAGE
    k = (torch.randn(slots, 2, 256, generator=g) * 1.0).to(torch.bfloat16)
    v = (torch.randn(slots, 2, 256, generator=g) * 0.5).to(torch.bfloat16)
    sel = torch.full((B + 2, FROZEN + TAIL_W), -1, dtype=torch.int32)
    sel_len = torch.ones(B + 2, dtype=torch.int32)
    sel[0, 0] = 0  # (never-captured rows attend token 0)
    for b, a in enumerate(anchors):
        n = a // Q.RATIO
        blocks = (
            torch.randperm(n, generator=g)[: Q.BLOCK_TOPK] if n > Q.BLOCK_TOPK else None
        )
        sel[b + 1, :FROZEN] = expansion(blocks, a)
        sel_len[b + 1] = a
    reqs = torch.arange(1, B + 1)
    pos = torch.tensor(lens) - 1
    loc = r2t[reqs, pos].long()
    st = {"k": k, "v": v, "r2t": r2t, "out_cache_loc": loc}
    md = {
        "row_len": torch.tensor(lens, dtype=torch.int32),
        "row_req": reqs.to(torch.int32),
    }
    positions = pos[None, :].expand(3, B).contiguous()
    to = lambda d: {key: t.to(dev) for key, t in d.items()}  # noqa: E731
    # ring / compressed stand-ins (unused by decode, read by front_args' views)
    st = to(st)
    st["ring_k"] = torch.zeros(8, 1, 128, dtype=torch.bfloat16, device=dev)
    st["ring_pos"] = torch.zeros(8, 3, dtype=torch.int64, device=dev)
    st["comp"] = torch.zeros(slots // Q.RATIO, 1, 128, dtype=torch.bfloat16, device=dev)
    return st, to(md), positions.to(dev), sel.to(dev), sel_len.to(dev)


def lookup_tokens(sel, sel_len, req, pos):
    """``QSAMTPSharedSparseIndices.lookup``'s valid entries for one row."""
    row = sel[req, :FROZEN]
    frozen = row[row >= 0].long()
    base = int(sel_len[req])
    tail = torch.arange(base, base + TAIL_W, device=sel.device)
    return torch.cat([frozen, tail[tail <= pos]])


def reference(x, w, st, md, positions, cos_sin, sel, sel_len):
    """FP32 reference of a draft decode step (mutates ``st``'s K / V as SGLang does): the o_proj output."""
    T = x.shape[0]
    xf = x.float()
    qkv = Q.bf(xf @ w["qkv"].float().T)
    qg = qkv[:, : 2 * Q.Q_SIZE].view(T, Q.HEADS, 2, Q.HEAD_DIM)
    q_raw, gate = qg[:, :, 0], qg[:, :, 1]
    k_raw = qkv[:, 2 * Q.Q_SIZE : 2 * Q.Q_SIZE + Q.KV_HEADS * Q.HEAD_DIM].view(
        T, Q.KV_HEADS, Q.HEAD_DIM
    )
    v = qkv[:, 2 * Q.Q_SIZE + Q.KV_HEADS * Q.HEAD_DIM :].view(T, Q.KV_HEADS, Q.HEAD_DIM)
    cos, sin = Q._rope_cos_sin(cos_sin, positions)
    q = Q.rope_attn(Q.gemma_norm(q_raw, w["q_norm"]), cos, sin)
    k = Q.rope_attn(Q.gemma_norm(k_raw, w["k_norm"]), cos, sin)
    loc = st["out_cache_loc"].long()
    live = loc != 0
    st["k"][loc[live]] = k[live].to(st["k"].dtype)
    st["v"][loc[live]] = v[live].to(st["v"].dtype)
    attn = torch.zeros(T, Q.HEADS, Q.HEAD_DIM, device=x.device)
    for t in range(T):
        req = int(md["row_req"][t])
        toks = lookup_tokens(sel, sel_len, req, int(md["row_len"][t]) - 1)
        sl = st["r2t"][req, toks].long()
        kk = st["k"][sl].float()
        vv = st["v"][sl].float()
        qq = q[t].view(Q.KV_HEADS, Q.GQA, Q.HEAD_DIM)
        p = (torch.einsum("hgd,nhd->hgn", qq, kk) * Q.SCALE).softmax(-1)
        attn[t] = torch.einsum("hgn,nhd->hgd", p, vv).reshape(Q.HEADS, Q.HEAD_DIM)
    gated = Q.bf(Q.bf(attn) * torch.sigmoid(gate))
    return Q.bf(gated.reshape(T, Q.Q_SIZE) @ w["o"].float().T)


def _weights(dev, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).to(dev)

    return {
        "qkv": rn(Q.QKV_ROWS, Q.HIDDEN, scale=0.02),
        "idx": rn(Q.IDX_ROWS, Q.HIDDEN, scale=0.02),
        "o": rn(Q.HIDDEN, Q.Q_SIZE, scale=0.02),
        "q_norm": rn(Q.HEAD_DIM, scale=0.1),
        "k_norm": rn(Q.HEAD_DIM, scale=0.1),
        "iq_norm": rn(Q.IDX_DIM, scale=0.1),
        "ik_norm": rn(Q.IDX_DIM, scale=0.1),
    }


CASES = (
    ([900], [1]),
    ([900], [0]),
    ([2051], [3]),  # the last dense anchor; its row crosses 512 groups
    ([2052], [2]),  # the first sparse anchor
    ([6000], [3]),
    ([700, 5000], [1, 2]),
    ([2047, 300, 9000, 1500], [3, 1, 2, 0]),
    # (every served row count: 3 / 5 / 6 / 7 too)
    ([1800, 2600, 400], [2, 0, 3]),
    ([500 + 611 * b for b in range(5)], [(b + 2) % 4 for b in range(5)]),
    ([2040 + 3 * b for b in range(6)], [b % 4 for b in range(6)]),
    ([800 + 1201 * b for b in range(7)], [(3 * b) % 4 for b in range(7)]),
    ([1000 + 97 * b for b in range(8)], [b % 4 for b in range(8)]),
    ([3000 + 517 * b for b in range(8)], [(b + 1) % 4 for b in range(8)]),
    # (long context: no length limit; 128K and 200K anchors beside a dense row)
    ([131072, 1500], [2, 1]),
    ([200000, 777, 64000], [3, 0, 2]),
)


def correctness_check(verbose: bool = True) -> bool:
    dev = torch.device("cuda")
    w = _weights(dev)
    pw = K.prepared_weights(w)
    cs = Q.rope_cache(max(a + 8 for anchors, _ in CASES for a in anchors), dev)
    am = Q.axis_map(dev)
    ok = True
    g = torch.Generator(device="cpu").manual_seed(7)
    for (anchors, steps), fold in [(c, f) for c in CASES for f in (False, True)]:
        st, md, positions, sel, sel_len = decode_case(anchors, steps)
        B = len(anchors)
        if not fold:
            x = (torch.randn(B, Q.HIDDEN, generator=g) * 1.0).to(torch.bfloat16).to(dev)
        st_ref = {key: t.clone() for key, t in st.items()}
        out = K.run_decode(
            x, pw, cs, am, positions, st, md, sel, sel_len, TAIL_W, fold=fold
        )
        ref = reference(x, w, st_ref, md, positions, cs, sel, sel_len)
        torch.cuda.synchronize()
        d = (out.float() - ref.float()).abs()
        rel = (d.norm() / ref.float().norm()).item()
        # (the written K / V rows: the projections' FP32 sums in K-chunk order vs the reference's: rare 1-ulp flips)
        loc = st["out_cache_loc"]
        kv_d = max(
            (
                (st[n][loc].float() - st_ref[n][loc].float()).abs()
                / st_ref[n][loc].float().abs().clamp_min(1e-3)
            ).max()
            for n in ("k", "v")
        ).item()
        kv_rest = torch.equal(
            st["k"].index_fill(0, loc, 0), st_ref["k"].index_fill(0, loc, 0)
        )
        good = rel < 1e-2 and kv_d <= 1e-2 and kv_rest
        ok &= good
        if verbose:
            print(
                f"decode{' fold' if fold else ''} anchors {anchors} steps {steps}: out rel {rel:.2e} max {d.max().item():.3g}; "
                f"K/V rows max rel {kv_d:.1e}, rest {'untouched' if kv_rest else 'WRITTEN'} {'ok' if good else 'FAIL'}",
                flush=True,
            )
    # a never-captured slot (sel_len 1) at a long position beside captured rows: its dense window stops at
    # tail_w (no read past the dense splits); the captured rows as the reference, its own output finite
    st, md, positions, sel, sel_len = decode_case([60000, 1500, 9000], [2, 1, 3])
    sel_len[1] = 1
    sel[1] = 0
    x = (torch.randn(3, Q.HIDDEN, generator=g) * 1.0).to(torch.bfloat16).to(dev)
    st_ref = {key: t.clone() for key, t in st.items()}
    cs2 = Q.rope_cache(60016, dev)
    out = K.run_decode(x, pw, cs2, am, positions, st, md, sel, sel_len, TAIL_W)
    ref = reference(x, w, st_ref, md, positions, cs2, sel, sel_len)
    torch.cuda.synchronize()
    rel = ((out[1:].float() - ref[1:].float()).norm() / ref[1:].float().norm()).item()
    good = rel < 1e-2 and bool(torch.isfinite(out[0].float()).all())
    ok &= good
    if verbose:
        print(
            f"decode never-captured slot at 60001: captured rows rel {rel:.2e}, its row finite "
            f"{bool(torch.isfinite(out[0].float()).all())} {'ok' if good else 'FAIL'}",
            flush=True,
        )
    # slots from 2**31 / 512 on (a slot's element offset in the pool passes int32): the case's pool shifted up
    # past them, when the GPU has room for the copies (~18 GB)
    if torch.cuda.mem_get_info(dev)[0] > (24 << 30):
        st, md, positions, sel, sel_len = decode_case([20000, 3000, 50000], [2, 1, 3])
        shift = (1 << 31) // (Q.KV_HEADS * Q.HEAD_DIM)
        n = st["k"].shape[0]
        for key in ("k", "v"):
            big = torch.zeros(
                shift + n, *st[key].shape[1:], dtype=st[key].dtype, device=dev
            )
            big[shift:] = st[key]
            st[key] = big
        st["r2t"] = torch.where(st["r2t"] != 0, st["r2t"] + shift, 0)
        st["out_cache_loc"] = st["out_cache_loc"] + shift
        x = (torch.randn(3, Q.HIDDEN, generator=g) * 1.0).to(torch.bfloat16).to(dev)
        st_ref = {key: t.clone() for key, t in st.items()}
        out = K.run_decode(x, pw, cs, am, positions, st, md, sel, sel_len, TAIL_W)
        ref = reference(x, w, st_ref, md, positions, cs, sel, sel_len)
        torch.cuda.synchronize()
        rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        good = rel < 1e-2
        ok &= good
        if verbose:
            print(
                f"decode slots from {shift} on: out rel {rel:.2e} {'ok' if good else 'FAIL'}",
                flush=True,
            )
        del st, st_ref
    print(f"QSA draft decode check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def benchmark() -> None:
    from pretuned_kernels.megakernels.qwen3_8_tp1.hc_tp1 import graph_time

    dev = torch.device("cuda")
    w = _weights(dev)
    pw = K.prepared_weights(w)
    cs = Q.rope_cache(65536, dev)
    am = Q.axis_map(dev)
    for B, fold in [(b, f) for b in (1, 2, 4, 8) for f in (False, True)]:
        st, md, positions, sel, sel_len = decode_case(
            [700 + 131 * b for b in range(B)], [2] * B
        )
        x = torch.randn(B, Q.HIDDEN, device=dev).to(torch.bfloat16)
        out = torch.empty(B, Q.HIDDEN, dtype=torch.bfloat16, device=dev)

        def run(
            x=x,
            positions=positions,
            st=st,
            md=md,
            sel=sel,
            sel_len=sel_len,
            out=out,
            fold=fold,
        ):
            K.run_decode(
                x, pw, cs, am, positions, st, md, sel, sel_len, TAIL_W, out, fold
            )

        med, mn = graph_time(run, 1, 20)
        print(
            f"KERNEL QSA draft decode{' fold' if fold else ''} B={B} (dense, ~{700 + 131 * (B - 1)} tokens) us med {med:.2f} min {mn:.2f}"
        )


def main(check_only: bool = False) -> None:
    if not correctness_check():
        raise AssertionError("QSA draft decode differs from the reference")
    if not check_only:
        benchmark()


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
