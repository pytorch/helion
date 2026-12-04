"""SM120 prefill attention over a BF16 KV pool: proof of the Helion source and the whole-root plan.

Proves the GQA-packed prefill attention of one sequence over a KV pool in the batched-sequence layout of ExecuTorch's
off-graph KV cache, the kernel ``helion._testing.bf16_kv_attention.bf16_kv_prefill_attention`` (one program owns one
kv head and a tile of query positions for all ``G = H_q / H_kv`` q heads).  Its segment comes at run time from the
first row ``(0, q_len, col, kv_end)`` of the int32 device table ``seq_info``, so one compiled kernel serves every
chunk of a prefill:

    row(key)  = slot * C + col;  slot = key % LK on a sliding layer's ring, key on a global layer's flat history
    K, V      = k[row, h, :], v[row, h, :]  (bf16 as stored: the storage [LK, C, H_kv, D] viewed [LK * C, H_kv, D])
    S         = (q @ K^T) * F      F: a float scalar of the call or a float constant of the source (log2(e)
                                    folded in by the source)
    qpos      = kv_end - q_len + r;  visible = key <= qpos & key < kv_len & r < q_len [& key > qpos - window]
    kv_len    = kv_end, clamped to LK on a global layer
    online exp2 softmax over the visible keys (m, l, acc recurrences), P rounded to bf16 for the PV product,
    out = bf16(acc * (l > 0 ? 1/l : 0))

These are the semantics of ExecuTorch's ``triton::sdpa_varlen`` on BF16 storage for a step of one segment (causal,
the per-query window, every storage row backed), whose math is the same: bf16 operands, fp32 scores and softmax, bf16
probabilities.  The plan computes each query row over exactly its visible keys: for finite K and V that is the
source's value, while for a non-finite V value the source, whose PV dot spans its query tile's key range with p = 0
for the keys a row does not see, may give NaN in a row that does not see that key.

The proof is ``kv_attention_proof.KvAttentionProof``'s structural FX matcher with this format's steps: plain BF16
loads of the K and V rows of the pool (the row ``slot * C + col`` with ``col`` a load of ``seq_info``, ``C`` the
storage's columns, an integer constant of the source), the scores scaled by one float (the call's scalar, or a finite
float constant of the source: the tensor-only form, whose launch then passes the constant's value), the positions as
loads of ``seq_info`` and the rows of the segment (``r < q_len``) in the mask.  The root grid must cover
exactly ``[H_kv, Lq]`` from 0 with one kv head per program, and the output must be a fresh allocation (the source's
``torch.empty_like(q)``) or a kernel argument, its storage disjoint from the inputs'.  The plan then replaces the root
with one launch of the standalone CuTe-DSL kernel (``sm120_bf16_kv_attention_runtime``): mma.sync bf16 with the 16 q
heads of a kv head as the M rows, one query position per warp, the K and V rows of a CTA's positions' key blocks
staged through shared memory, each row computed over exactly its visible keys.

Limits of the runtime, checked by the matcher: ``G = H_q / H_kv = 16``, head dim 128, ``Lq`` a multiple of 8,
``(Lq / 4 + 3 * min(64, Lq / 4)) * H_kv`` below 2^31 (the most CTAs of the launch's one-dimensional grid at any knob
setting: 4 warps and the largest tail split; head and byte offsets are 64-bit), ``LK * C`` below 2^31 (the source's
int32 pool row ``slot * C + col`` does not overflow; the runtime's byte offsets are 64-bit). The caller keeps the
positions below 2^30, ``col`` in ``[0, C)`` and ``q_len`` at most ``Lq`` (``sdpa_varlen``'s contract: the runtime
writes such a ``seq_info``).
Other shapes, and other spellings of the source, are not proved (the generic lowering does not compile this kernel).

Autotuner knobs (``BF16_KV_ATTENTION_CHOICES``): ``cute_bf16_kv_attn_bn`` (keys per block), ``cute_bf16_kv_attn_rev``
(newest keys first), ``cute_bf16_kv_attn_warps`` (query positions per CTA), ``cute_bf16_kv_attn_ctas`` (the CTAs
per SM the launch declares to ptxas, which caps the registers per thread) and ``cute_bf16_kv_attn_tail`` (the last
position groups of each kv head that split their keys across a CTA's warps).
"""

from __future__ import annotations

import ast
import dataclasses
import logging
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language import matmul_ops
from ...language import memory_ops
from ...language import tile_ops
from ..compile_environment import CompileEnvironment
from ..device_function import DeviceFunction
from ..device_ir import RootGraphInfo
from .analysis.match_common import MatchFailure
from .bf16_kv_attention_config import BF16_KV_ATTENTION_CHOICES
from .bf16_kv_attention_config import bf16_kv_attention_knobs
from .block_scaled_mma import _metadata_resolver
from .fx_matcher import node_calling
from .fx_matcher import operand
from .fx_matcher import require_same
from .fx_matcher import through
from .kv_attention_proof import ALL
from .kv_attention_proof import KvAttentionProof
from .kv_attention_proof import canonical_kv_grid
from .kv_attention_proof import commuted
from .kv_attention_proof import contiguous
from .kv_attention_proof import kv_attention_candidate
from .kv_attention_proof import private_outputs
from .state import cute_codegen_state
from .state import cute_env_state

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST

log = logging.getLogger(__name__)
_aten = torch.ops.aten

BF16_KV_ATTENTION_KIND = "bf16_kv_attention_sm120"
_ROLES = ("k", "v", "q", "info", "out")
# The roles the runtime writes (``_private_outputs``).
_OUTPUT_ROLES = ("out",)
_HEAD_DIM = 128
_GROUPS = 16
# The source computes the pool row ``slot * C + col`` in int32 (the runtime's byte offsets are 64-bit).
_MAX_POOL_ROWS = 1 << 31
# The runtime launches a one-dimensional grid of (Lq / warps + 3 * min(tail, Lq / warps)) * H_kv CTAs (tail-split
# units take 4 CTAs each); CUDA caps grid X at 2^31 - 1. The matcher bounds it for every knob setting: 4 warps, the
# largest tail.
_MAX_GRID_X = (1 << 31) - 1
_MAX_TAIL = max(
    cast("int", t) for t in BF16_KV_ATTENTION_CHOICES["cute_bf16_kv_attn_tail"]
)


class _Proof(KvAttentionProof):
    """The structural proof of the BF16-KV pool attention source (``_prove_source``): ``KvAttentionProof``'s form
    with the queries as loaded, bf16 probabilities, the K and V rows of the pool, the scores scaled by the call's
    scalar or a float constant of the source, the positions of ``seq_info``'s first row and the segment's rows in the
    mask."""

    LOOP_ARGS = ("start", "end", "col", "q", "qpos", "live", "m", "l", "acc")
    PROBABILITY_DTYPE = torch.bfloat16
    MASKS_ROWS = True
    CONSTANT_SCALE = True

    def __init__(self, device_ir: DeviceIR) -> None:
        super().__init__(device_ir)
        # set by ``scores``: the pool row index of the KV loop's keys, and its kv head
        self.row: object = None
        self.head = cast("torch.fx.Node", None)

    def pool_row(self, index: object, what: str) -> tuple[object, torch.fx.Node]:
        """``(row, head)`` of the K/V load index ``[row, kvh, :]``: ``row = slot * C + col`` (``C`` the storage's
        columns, ``col`` the carried column), ``slot`` the key, modulo ``LK`` on a ring, ``kvh`` the root's
        ``tile_h.begin`` (a capture of its value)."""
        if not (isinstance(index, list) and len(index) == 3 and index[2] == ALL):
            raise MatchFailure(what)
        head = self.kv_head_of(index[1], "the kv head")
        for scaled, col in commuted(index[0], _aten.add.Tensor, what):
            try:
                self.carried(col, "col", what)
                for slot, columns in commuted(scaled, _aten.mul.Tensor, what):
                    try:
                        self.constant(columns, "C", what)
                        self.key_slot(through(slot))
                        break
                    except MatchFailure:
                        continue
                else:
                    raise MatchFailure(what)
                return through(index[0]), head
            except MatchFailure:
                continue
        raise MatchFailure(what)

    def scores(self, value: object, what: str) -> None:
        """``value = hl.dot(q, k.T, out_dtype=torch.float32) * F``, ``k = k_pool[row, kvh, :]``."""
        for dot_node, factor in commuted(value, _aten.mul.Tensor, what):
            try:
                q, kt, acc, out_dtype = node_calling(
                    dot_node, matmul_ops.dot, 4, what
                ).args
                if acc is not None or out_dtype != torch.float32:
                    raise MatchFailure(what)
                self.carried(q, "q", what)
                k = node_calling(
                    operand(kt, _aten.permute.default, what, [1, 0]),
                    memory_ops.load,
                    4,
                    "the K tile",
                )
                self.row, self.head = self.pool_row(k.args[1], "the K tile")
                self.load(k, "k", [self.row, self.head, ALL], "the K tile")
                self.score_scale(factor, what)
                return
            except MatchFailure:
                continue
        raise MatchFailure(what)

    def value_tile(self, value: object, what: str) -> None:
        """``value = v_pool[row, kvh, :]``, the K tile's row."""
        self.load(value, "v", [self.row, self.head, ALL], what)

    def kv_end(self, value: object, what: str) -> None:
        """``kv_len = seq_info[0, 3]``."""
        self.load(value, "info", [0, 3], what)

    def query_offset(self, value: object, what: str) -> None:
        """``q_offset = kv_len - q_len`` with ``q_len = seq_info[0, 1]``."""
        kv_end, q_len = node_calling(value, _aten.sub.Tensor, 2, what).args
        self.kv_end(kv_end, what)
        self.load(q_len, "info", [0, 1], what)

    def loop_args(
        self, args: Mapping[str, object], query: torch.fx.Node, what: str
    ) -> None:
        """``col = seq_info[0, 2]`` and ``live = tile_m.index < q_len``."""
        self.load(args["col"], "info", [0, 2], what)
        index, q_len = node_calling(args["live"], _aten.lt.Tensor, 2, what).args
        require_same(
            node_calling(index, tile_ops.tile_index, 1, what).args[0], query, what
        )
        self.load(q_len, "info", [0, 1], what)


def _prove_source(device_ir: DeviceIR) -> tuple[_Proof, bool]:
    """``(proof, sliding)`` when ``device_ir`` is the device IR of ``bf16_kv_prefill_attention``, op for op as it
    spells it, for either layer kind; else raises ``MatchFailure`` naming the value that differs
    (``KvAttentionProof.prove``: aliases, masking and the operand order of commutative ops are allowed; the
    kernel's only side effect is its output store)."""
    proof = _Proof(device_ir)
    return proof, proof.prove(device_ir)


@dataclasses.dataclass(frozen=True)
class Bf16KvAttentionMatch:
    q: torch.Tensor  # [Hkv, G, Lq, D] bf16 view of q [Hq, Lq, D]
    k: torch.Tensor  # [LK * C, Hkv, D] bf16 view of the K storage [LK, C, Hkv, D]
    v: torch.Tensor  # the same view of the V storage
    info: torch.Tensor  # int32 [S, 4]: the step's segments, of which the kernel serves the first (read at run time)
    out: torch.Tensor  # [Hkv, G, Lq, D] bf16 view of the output
    # the score scale F (log2(e) included): a scalar argument of the launch, or a float constant of the source
    scale: torch.SymFloat | float
    window: int  # 0: global layer (flat history)
    lk: int  # storage rows: the ring's slots on a sliding layer, the flat history's positions on a global one
    columns: int  # storage columns (C)
    hkv: int
    lq: int

    def tensors(self) -> dict[str, torch.Tensor]:
        """The match's tensors by role."""
        return {
            field.name: value
            for field in dataclasses.fields(self)
            if isinstance(value := getattr(self, field.name), torch.Tensor)
        }


def match_bf16_kv_attention_sm120(
    device_ir: DeviceIR,
) -> Bf16KvAttentionMatch | None:
    env = CompileEnvironment.current()
    if not kv_attention_candidate(device_ir):
        return None
    try:
        proof, sliding = _prove_source(device_ir)
    except MatchFailure as error:
        log.debug("not the BF16-KV attention source: %s", error)
        return None
    assert set(proof.tensors) == set(_ROLES) and proof.scale is not None
    scale = proof.scale if isinstance(proof.scale, float) else proof.scale.meta["val"]
    t = {role: cast("torch.Tensor", proof.tensors[role].meta["val"]) for role in _ROLES}
    resolve = _metadata_resolver(env)

    def shape(x: torch.Tensor) -> tuple[int | None, ...]:
        return tuple(resolve(s) for s in x.shape)

    qs = shape(t["q"])
    if (
        len(qs) != 4
        or None in qs
        or qs[1] != _GROUPS
        or qs[3] != _HEAD_DIM
        or shape(t["out"]) != qs
    ):
        return None
    hkv, groups, lq, d = cast("tuple[int, int, int, int]", qs)
    if lq <= 0 or lq % 8:
        return None
    if (lq // 4 + 3 * min(_MAX_TAIL, lq // 4)) * hkv > _MAX_GRID_X:
        log.debug("%d kv heads of %d query rows exceed the launch's grid X", hkv, lq)
        return None
    lk, columns = proof.constants["LK"], proof.constants["C"]
    if lk <= 0 or columns <= 0 or lk * columns >= _MAX_POOL_ROWS:
        return None
    segments = resolve(t["info"].shape[0]) if t["info"].dim() == 2 else None
    if (
        shape(t["k"]) != (lk * columns, hkv, d)
        or shape(t["v"]) != (lk * columns, hkv, d)
        or segments is None
        or segments < 1
        or shape(t["info"]) != (segments, 4)
    ):
        log.debug("tensor shapes differ from the pool's")
        return None
    dtypes = {"k": torch.bfloat16, "v": torch.bfloat16, "q": torch.bfloat16, "out": torch.bfloat16,
              "info": torch.int32}  # fmt: skip
    if any(t[r].dtype != dtypes[r] for r in _ROLES):
        log.debug("tensor dtypes differ")
        return None
    if not all(contiguous(x, resolve) for x in t.values()):
        log.debug("non-contiguous tensor")
        return None
    if not canonical_kv_grid(device_ir, hkv, lq, resolve):
        log.debug("root grid is not [Hkv, Lq] with one kv head per program")
        return None
    window = proof.constants.get("W", 0)
    if sliding != (window > 0):
        return None
    return Bf16KvAttentionMatch(t["q"], t["k"], t["v"], t["info"], t["out"], scale, window, lk, columns, hkv,
                                lq)  # fmt: skip


def _private_outputs(match: Bf16KvAttentionMatch, *, bound: bool) -> bool:
    """The output is a fresh host allocation (the source's ``torch.empty_like(q)``) or a kernel argument, with
    storage proven disjoint from every input (``kv_attention_proof.private_outputs``)."""
    return private_outputs(match.tensors(), _OUTPUT_ROLES, bound=bound)


def expose_bf16_kv_attention_sm120(device_ir: DeviceIR) -> bool:
    env = CompileEnvironment.current()
    match = match_bf16_kv_attention_sm120(device_ir)
    if match is not None and not _private_outputs(match, bound=False):
        log.debug(
            "the output is not a fresh allocation or argument disjoint from the inputs"
        )
        match = None
    cute_env_state(env).bf16_kv_attention_match = match
    if match is None:
        return False
    env.config_spec.cute_bf16_kv_attention_available = True
    return True


@dataclasses.dataclass(frozen=True)
class Bf16KvAttentionPlan:
    root_graph_id: int
    match: Bf16KvAttentionMatch
    bn: int
    rev: bool
    warps: int
    # the CTAs per SM the launch declares to ptxas (``min_blocks_per_mp``)
    ctas: int
    # the last position groups of each kv head that run as tail-split CTAs
    tail: int
    # ``Settings.fast_math``: exp2 may flush results below the normal fp32 range (``ex2.approx.ftz``)
    fast_math: bool


def plan_bf16_kv_attention_sm120(
    graphs: Sequence[GraphInfo],
) -> Bf16KvAttentionPlan | None:
    """The whole-root plan of a proved attention, when the binding's exact input sizes and strides hold in every
    call (``env.exact_input_metadata_holds()``: the proof read them); else None.  The generic lowering cannot
    compile the kernel, so a proved kernel bound without exact input metadata does not compile.  The launcher
    stages an operand whose base is not 16-byte aligned (``STAGED_PLAN_OPERANDS``) for the runtime's vector
    accesses."""
    env, df = CompileEnvironment.current(), DeviceFunction.current()
    match = cute_env_state(env).bf16_kv_attention_match
    if (
        match is None
        or not env.exact_input_metadata_holds()
        or not _private_outputs(match, bound=True)
    ):
        return None
    roots = [g for g in graphs if isinstance(g, RootGraphInfo)]
    if len(roots) != 1:
        return None
    # the config's knobs, and those it omits as normalization fills them (it drops the ones it did not receive)
    knobs = bf16_kv_attention_knobs(df.config)
    return Bf16KvAttentionPlan(
        roots[0].graph_id,
        match,
        cast("int", knobs["cute_bf16_kv_attn_bn"]),
        cast("bool", knobs["cute_bf16_kv_attn_rev"]),
        cast("int", knobs["cute_bf16_kv_attn_warps"]),
        cast("int", knobs["cute_bf16_kv_attn_ctas"]),
        cast("int", knobs["cute_bf16_kv_attn_tail"]),
        env.settings.fast_math,
    )


def codegen_bf16_kv_attention(cg: GenerateAST) -> bool:
    df = cg.device_function
    plan = df.cute_state.root_plans.bf16_kv_attention_plan
    if (
        plan is None
        or cg.current_root_graph_info is None
        or cg.current_root_graph_info.graph_id != plan.root_graph_id
    ):
        return False
    m = plan.match
    wrapper: dict[str, object] = {"kind": BF16_KV_ATTENTION_KIND}
    tensors = {"q": m.q, "k": m.k, "v": m.v, "info": m.info, "out": m.out}
    for role, tensor in tensors.items():
        wrapper[f"attn_{role}_name"] = df.tensor_arg(tensor).name
    names = [f"attn_{role}_name" for role in tensors]
    if isinstance(m.scale, float):
        # a constant of the source: the host call passes its value
        wrapper["scale"] = m.scale
    else:
        # F is a symbol (``KvAttentionProof.score_scale``), so its expression is the launch argument's name
        wrapper["attn_scale_name"] = df.literal_expr(m.scale)
        names.append("attn_scale_name")
    wrapper.update(window=m.window, lk=m.lk, columns=m.columns, hkv=m.hkv, lq=m.lq, bn=plan.bn, rev=plan.rev,
                   warps=plan.warps, ctas=plan.ctas, tail=plan.tail, fast_math=plan.fast_math)  # fmt: skip
    codegen_state = cute_codegen_state(cg)
    codegen_state.wrapper_plans.append(wrapper)
    df.placeholder_args.update(cast("str", wrapper[name]) for name in names)
    df.preamble = []
    df.body = [ast.Pass()]
    codegen_state.declare_matmul()
    return True


__all__ = [
    "BF16_KV_ATTENTION_CHOICES",
    "codegen_bf16_kv_attention",
    "expose_bf16_kv_attention_sm120",
    "match_bf16_kv_attention_sm120",
    "plan_bf16_kv_attention_sm120",
]
