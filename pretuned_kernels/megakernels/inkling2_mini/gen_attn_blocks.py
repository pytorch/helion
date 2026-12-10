"""Writes attn_blocks.py: an Inkling-2-Mini layer's whole attention block (the attention input glue, the attention
sublayer, the MLP input glue) as one kernel, for local and global layers, without and with loop messages. The
kernels are spliced from glue.py (its roots, renamed per copy) and attn_local.py / attn_global.py (the sublayer).
Run after changing any of them: python gen_attn_blocks.py"""

from __future__ import annotations

import io
import keyword
from pathlib import Path
import re
import tokenize

HERE = Path(__file__).parent
SHARED = {
    "hl",
    "torch",
    "_first",
    "_next",
    "_tanh",
    "float",
    "tokens",
    "hidden",
    "chunks",
    "inv_h",
    "m0",
    "m1",
    "out",
    "boundary",
    "range",
}
GLUE_ARGS = [
    "s0",
    "s1",
    "s2",
    "s3",
    "last",
    "addend",
    "query",
    "m0",
    "m1",
    "mquery",
    "down",
    "gain_forget",
    "norm_w",
    "dest",
    "msg",
    "normed_d",
    "normed_m",
    "hid_part",
    "mixed",
    "sq_part",
]
BACK_ARGS = [
    "s0",
    "s1",
    "s2",
    "s3",
    "last",
    "query",
    "mquery",
    "down",
    "gain_forget",
    "norm_w",
    "dest",
    "msg",
    "normed_d",
    "normed_m",
    "hid_part",
    "mixed",
    "sq_part",
]
PLAIN_FRONT_ARGS = ["s0", "s1", "s2", "s3", "last", "query", "norm_w"]
PLAIN_BACK_ARGS = ["b0", "b1", "b2", "b3", "b_last", "b_query", "b_norm_w", "mlp_in"]

PLAIN_FRONT = """    # G. Stock: attn_res of the sources and the input norm of each output stream (glue._ink_mini_glue's R) -> x.
    for g_t, g_o in hl.tile([tokens, x.size(0)], block_size=[1, 1]):
        cc = hl.arange(16)[:, None] * 256 + hl.arange(256)[None, :]  # [16, 256]: the 9 chunks of the row
        live = cc < hidden
        gq = hl.load(query, [g_o.begin, cc], extra_mask=live)
        x0 = hl.load(s0, [g_t.begin, cc], extra_mask=live)
        if n_src > 1:
            x1 = hl.load(s1, [g_t.begin, cc], extra_mask=live)
        if n_src > 2:
            x2 = hl.load(s2, [g_t.begin, cc], extra_mask=live)
        if n_src > 3:
            x3 = hl.load(s3, [g_t.begin, cc], extra_mask=live)
        xl = hl.load(last, [g_t.begin, cc], extra_mask=live)
        gw = hl.load(norm_w, [g_o.begin, cc], extra_mask=live).to(torch.float32)
        mx, total, acc = _first(x0.to(torch.float32), gq, 1.0 / hidden)
        if n_src > 1:
            mx, total, acc = _next(x1.to(torch.float32), gq, 1.0 / hidden, mx, total, acc)
        if n_src > 2:
            mx, total, acc = _next(x2.to(torch.float32), gq, 1.0 / hidden, mx, total, acc)
        if n_src > 3:
            mx, total, acc = _next(x3.to(torch.float32), gq, 1.0 / hidden, mx, total, acc)
        mx, total, acc = _next(xl.to(torch.float32), gq, 1.0 / hidden, mx, total, acc)
        gd = acc * (1.0 / total)
        gss = torch.sum(torch.sum(gd * gd, dim=1), dim=0)
        gy = gd * torch.rsqrt(gss * (1.0 / hidden) + glue_eps) * gw
        hl.store(x, [g_o.begin, g_t.begin, cc], gy.to(torch.bfloat16), extra_mask=live)

"""
FIRST_FRONT = """    # G. Stock (a layer's first visit, before any attn_res block: the attention input is the partial itself, so no
    # attn_res; the sources and query are unused): the input norm of each output stream -> x.
    for g_t, g_o in hl.tile([tokens, x.size(0)], block_size=[1, 1]):
        cc = hl.arange(16)[:, None] * 256 + hl.arange(256)[None, :]  # [16, 256]: the 9 chunks of the row
        live = cc < hidden
        gd = hl.load(last, [g_t.begin, cc], extra_mask=live).to(torch.float32)
        gw = hl.load(norm_w, [g_o.begin, cc], extra_mask=live).to(torch.float32)
        gss = torch.sum(torch.sum(gd * gd, dim=1), dim=0)
        gy = gd * torch.rsqrt(gss * (1.0 / hidden) + glue_eps) * gw
        hl.store(x, [g_o.begin, g_t.begin, cc], gy.to(torch.bfloat16), extra_mask=live)

"""
PLAIN_BACK = """
    # B. Stock: the MLP input's attn_res (sources b0 .. b{b_src-1}, then out at a block boundary or b_last + out) and
    # mlp_norm (glue._ink_mini_glue's R).
    for b_t in hl.tile(tokens, block_size=1):
        bc = hl.arange(16)[:, None] * 256 + hl.arange(256)[None, :]
        b_live = bc < hidden
        bq = hl.load(b_query, [0, bc], extra_mask=b_live)
        y0 = hl.load(b0, [b_t.begin, bc], extra_mask=b_live)
        if b_src > 1:
            y1 = hl.load(b1, [b_t.begin, bc], extra_mask=b_live)
        if b_src > 2:
            y2 = hl.load(b2, [b_t.begin, bc], extra_mask=b_live)
        if b_src > 3:
            y3 = hl.load(b3, [b_t.begin, bc], extra_mask=b_live)
        ya = hl.load(out, [b_t.begin, bc], extra_mask=b_live).to(torch.float32)
        if not boundary:
            ya = ya + hl.load(b_last, [b_t.begin, bc], extra_mask=b_live).to(torch.float32)
        bw = hl.load(b_norm_w, [0, bc], extra_mask=b_live).to(torch.float32)
        bmx, btot, bacc = _first(y0.to(torch.float32), bq, 1.0 / hidden)
        if b_src > 1:
            bmx, btot, bacc = _next(y1.to(torch.float32), bq, 1.0 / hidden, bmx, btot, bacc)
        if b_src > 2:
            bmx, btot, bacc = _next(y2.to(torch.float32), bq, 1.0 / hidden, bmx, btot, bacc)
        if b_src > 3:
            bmx, btot, bacc = _next(y3.to(torch.float32), bq, 1.0 / hidden, bmx, btot, bacc)
        bmx, btot, bacc = _next(ya, bq, 1.0 / hidden, bmx, btot, bacc)
        bd = bacc * (1.0 / btot)
        bss = torch.sum(torch.sum(bd * bd, dim=1), dim=0)
        by = bd * torch.rsqrt(bss * (1.0 / hidden) + b_eps) * bw
        hl.store(mlp_in, [b_t.begin, bc], by.to(torch.bfloat16), extra_mask=b_live)
"""


def _section(src: str, start: str, end: str) -> str:
    a = src.index(start)
    return src[a : src.index(end, a)]


def _rename(code: str, suffix: str, keep: set[str]) -> str:
    """Every name token not after a dot, not a keyword argument, not a keyword and not in keep gets suffix."""
    toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    out = []
    depth = 0
    for i, tok in enumerate(toks):
        if tok.type == tokenize.OP and tok.string in "([{":
            depth += 1
        elif tok.type == tokenize.OP and tok.string in ")]}":
            depth -= 1
        prev = toks[i - 1] if i else None
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        kwarg = (
            depth > 0
            and nxt is not None
            and nxt.type == tokenize.OP
            and nxt.string == "="
        )
        if (
            tok.type == tokenize.NAME
            and not keyword.iskeyword(tok.string)
            and tok.string not in keep
            and not kwarg
            and not (
                prev is not None and prev.type == tokenize.OP and prev.string == "."
            )
        ):
            tok = tok._replace(string=tok.string + suffix)
        out.append(tok)
    return tokenize.untokenize(out)


def _loop_glue() -> tuple[str, str, str, str]:
    """(front, front setup, back, back setup): glue._ink_mini_glue_loop's roots, the front's into x, the back's into
    mlp_in with the attention output as the newest source (a block boundary) or added to the partial."""
    glue = (HERE / "glue.py").read_text()
    body = _section(glue, "    # Rd. Stock:", "    return out\n")
    setup = """    queries = query.size(0)
    outputs = x.size(0)
    q_step = queries // outputs
    rows = normed_d.size(1)
"""
    keep_f = SHARED | set(GLUE_ARGS) | {"eps", "n_src"}
    front = _rename(body, "_f", keep_f)
    # N's store (the formatter may break it across lines) into x
    front, n = re.subn(r"(hl\.store\(\s*)out(, \[n_o_f\.begin)", r"\1x\2", front)
    assert n == 1, "N's store"
    front = re.sub(r"\beps\b", "glue_eps", front)
    front_setup = _rename(setup, "_f", keep_f | {"x"})
    back = _rename(body, "_b", SHARED)
    old = re.search(
        r"        xl_b = hl\.load\(last_b, .*?\n        xa_b = hl\.load\(addend_b, .*?\n",
        back,
    )
    assert old, "Rd's last / addend loads"
    back = back.replace(
        old.group(0),
        (
            "        xl_b = hl.load(out, [r_t_b.begin, cc_b], extra_mask=live_b)\n"
            "        if boundary:\n"
            "            xa_b = xl_b * 0.0\n"
            "        else:\n"
            "            xa_b = hl.load(last_b, [r_t_b.begin, cc_b], extra_mask=live_b)\n"
        ),
    )
    back, n = re.subn(r"(hl\.store\(\s*)out(, \[n_o_b\.begin)", r"\1mlp_in\2", back)
    assert n == 1, "N's store"
    back = re.sub(r"\beps_b\b", "b_eps", back)
    back = re.sub(r"\bn_src_b\b", "b_src", back)
    for name in BACK_ARGS:
        back = re.sub(rf"\b{name}_b\b", f"b_{name}", back)
    back_setup = _rename(
        setup.replace("x.size(0)", "mlp_in.size(0)"), "_b", SHARED | {"x", "mlp_in"}
    )
    for name in BACK_ARGS:
        back_setup = re.sub(rf"\b{name}_b\b", f"b_{name}", back_setup)
    return front, front_setup, back, back_setup


def _sublayer(path: str, fn: str) -> tuple[str, str, str, str, str]:
    """(tensor args, constexpr args, specializations, setup, body) of an attention sublayer kernel."""
    src = (HERE / path).read_text()
    sig = _section(src, f"def {fn}(\n", ") -> torch.Tensor:\n")
    args = sig[sig.index("(\n") + 2 :]
    tensors, consts = args.split("    qk_threshold: hl.constexpr,")
    consts = "    qk_threshold: hl.constexpr," + consts
    spec = _section(src, "    hl.specialize(x.size())\n", "    streams = x.size(0)\n")
    setup = _section(src, "    streams = x.size(0)\n", "    hl.prefetch_code()\n")
    body = _section(src, "    # P. Stock:", "    return out\n")
    return tensors, consts, spec, setup, body


def _kernel(
    name: str,
    doc: str,
    sub: tuple[str, str, str, str, str],
    loop: bool,
    glue: tuple[str, str, str, str],
    first: bool = False,
) -> str:
    tensors, consts, spec, setup, body = sub
    if loop:
        front, front_setup, back, back_setup = glue
        f_args, b_args = GLUE_ARGS, [f"b_{n}" for n in BACK_ARGS] + ["mlp_in"]
        f_sig = "".join(f"    {n}: torch.Tensor,\n" for n in f_args)
        b_sig = "".join(f"    {n}: torch.Tensor,\n" for n in b_args)
    else:
        front, front_setup, back, back_setup = (
            FIRST_FRONT if first else PLAIN_FRONT,
            "",
            PLAIN_BACK,
            "",
        )
        f_args, b_args = PLAIN_FRONT_ARGS, PLAIN_BACK_ARGS
        f_sig = "".join(f"    {n}: torch.Tensor,\n" for n in f_args)
        b_sig = "".join(f"    {n}: torch.Tensor,\n" for n in b_args)
    more = "    n_src: hl.constexpr,\n    b_src: hl.constexpr,\n    boundary: hl.constexpr,\n    glue_eps: hl.constexpr,\n    b_eps: hl.constexpr,\n"
    specs = "".join(
        f"    hl.specialize({n}.size())\n    hl.specialize({n}.stride())\n"
        for n in f_args + b_args
    )
    return (
        f"\n\ndef {name}(\n"
        + f_sig
        + tensors
        + b_sig
        + consts.rstrip()
        + "\n"
        + more
        + ") -> torch.Tensor:\n"
        + f'    """{doc}"""\n'
        + specs
        + spec
        + setup
        + ("    chunks = hidden // 256\n    inv_h = 1.0 / hidden\n" if loop else "")
        + front_setup
        + back_setup
        + "\n    hl.prefetch_code()\n    hl.pdl_wait()\n\n"
        + front
        + "\n"
        + body
        + back
        + "    return out\n"
    )


def main() -> None:
    glue = _loop_glue()
    local = _sublayer("attn_local.py", "_ink_mini_attn_local")
    glob = _sublayer("attn_global.py", "_ink_mini_attn_global")
    head = '''"""GENERATED by gen_attn_blocks.py from glue.py, attn_local.py and attn_global.py: do not edit.

An Inkling-2-Mini layer's attention block of a batch-1 verify window as one Helion megakernel: the attention input
glue (attn_res + the input norms -> x; with loop messages glue._ink_mini_glue_loop's roots, suffix _f), the attention
sublayer (attn_local.py or attn_global.py, the new K/V rows stored by M; out) and the MLP input glue (the attention
output the newest source at a block boundary, else added to the partial; mlp_norm -> mlp_in; with loop messages the
loop glue's roots again, suffix _b, whose message roots wait for nothing of the attention's).
"""

from __future__ import annotations

from pretuned_kernels.megakernels.inkling2_mini.attn_global import _rel_r
from pretuned_kernels.megakernels.inkling2_mini.attn_global import _sconv_verify_dyn
from pretuned_kernels.megakernels.inkling2_mini.attn_global import _tau
from pretuned_kernels.megakernels.inkling2_mini.attn_local import _l2_clip
from pretuned_kernels.megakernels.inkling2_mini.attn_local import _q_rows
from pretuned_kernels.megakernels.inkling2_mini.attn_local import _rel_bias
from pretuned_kernels.megakernels.inkling2_mini.attn_local import _rel_tile
from pretuned_kernels.megakernels.inkling2_mini.attn_local import _rsqrt_approx
from pretuned_kernels.megakernels.inkling2_mini.attn_local import _sconv_verify
from pretuned_kernels.megakernels.inkling2_mini.attn_local import _sigmoid
from pretuned_kernels.megakernels.inkling2_mini.glue import _first
from pretuned_kernels.megakernels.inkling2_mini.glue import _next
from pretuned_kernels.megakernels.inkling2_mini.glue import _tanh
from pretuned_kernels.megakernels.inkling2_small._common import LN2
from pretuned_kernels.megakernels.inkling2_small._common import LOG2E
import torch

import helion.language as hl
'''
    text = head
    text += _kernel(
        "_ink_mini_attn_block",
        "A local layer's attention block without loop messages.",
        local,
        False,
        glue,
    )
    text += _kernel(
        "_ink_mini_attn_block_loop",
        "A local layer's attention block with loop messages.",
        local,
        True,
        glue,
    )
    text += _kernel(
        "_ink_mini_attn_block_global",
        "A global layer's attention block without loop messages.",
        glob,
        False,
        glue,
    )
    text += _kernel(
        "_ink_mini_attn_block_global_loop",
        "A global layer's attention block with loop messages.",
        glob,
        True,
        glue,
    )
    text += _kernel(
        "_ink_mini_attn_block_first",
        "A local layer's first visit (no attn_res block yet): attn_norm of the "
        "partial, the attention sublayer, the MLP input glue.",
        local,
        False,
        glue,
        first=True,
    )
    (HERE / "attn_blocks.py").write_text(text)


if __name__ == "__main__":
    main()
