"""Split-KV decode attention: the shared pieces of the attention megakernels' cache loop.

One implementation of what every paged decode / verify attention MK re-derives: how many split
tasks, which pages each takes, the online-softmax step, the partial + lse a split writes, and the
grouped merge. Parameters, not variants: head dim, page size, pages per step (1 or 2), P orientation
(P as operand A, or swap-AB with keys / head dim as M), FP8 or BF16 KV.

Host side: run in the CALLER (the kernel's Python wrapper), passed to the kernel as hl.constexpr
arguments. (A user Python call in a kernel's own host code makes Helion drop TMA descriptors, and
with them the ring, for every host tensor of the kernel; builtins and helion.runtime calls are fine.)
  plan(workers, groups, max_pages, row_tiles, head_dim)    -> Plan(splits, merge_cols, per_box, slots)
  plan_splits / merge_plan                                  its two halves
  split_workspace(...)                                       for MKs that take the workspaces as arguments

Device side (straight-line helpers on loaded tiles; they issue no memory ops, so a kernel's
memory-op list and positional ``indexing`` do not change when it adopts them):
  window_first     a sliding window's first page (the oldest query row's first key; 0 for full attention)
  active_splits    the active split count of a request (at most one per pages_per_step pages of [first, n_pages))
  split_pages      a split's balanced, contiguous page range of [first, n_pages)
  request_steps / proportional_plan / proportional_split / proportional_count
                   several requests: each request's contiguous run of the workers, in proportion to its steps
  interior_step    True when a step's pages need no mask (only the last step of a split can)
  interior_end     the end of a split's mask-free steps (peel: an unmasked loop, then a masked one)
  interior_begin   the start of a split's steps past every row's window start (a sliding window's head)
  step_scores      a step's raw QK tiles (attend_step's QKs)
  masked           a raw score tile with keys outside ``valid`` at -inf
  exp2_approx      2^x as one MUFU.EX2 (fused_step's exponentials)
  fused_step       the online step on raw scores, the scale folded into the exponent (one FFMA)
  attend_step      a whole step: step_scores, masks, fused_step (the form to use)
  scores           the scaled QK tile, optionally masked (online_step's input)
  online_step      the online-softmax update over a step's pages (one rescale per step)
  accumulate       the PVs of a step at a given max (the body of online_step and of the lazy form)
  lazy_max         the conditional-rescale form's running max (rescale only when a row max grows)
  split_finish     the split's normalized partial and its lse (log2)
  merge_group      the single-pass grouped merge step (online max over the active groups)
  merge_max / merge_add / merge_finish   the two-pass form
  merge_lse        the merged rows' lse (natural log): a sink's scale sigmoid(lse - sink) after the merge
  window_partial   a window kept out of the splits (Qwen3.5's form), merged with merge_add_one

Kernel recipe (the Qwen3.5 form): this step's window tokens stay out of the splits, so the split
loop masks only columns (keys past the committed cache) and the merge adds the window's own causal
partial. A column-only mask is cheaper than a 2-D causal mask in the loop (tc-1 tree, hd 128 B=8
128K: 63.8 vs 69.5 us), and on lc-v4 the column mask itself belongs behind an in-body ``if`` taken
only by the steps past interior_end (below). (Helion traces a helper with fake tensors, so a helper
cannot branch on a tensor value: such an ``if`` stays in the kernel body.)

    caller:  p = plan(get_num_sm(dev) * NUM_SM_MULTIPLIER, groups, max_pages, row_tiles, head_dim)
             kernel(..., splits=p.splits, merge_cols=p.merge_cols, per_box=p.per_box, slots=p.slots)
             (NUM_SM_MULTIPLIER: the same module constant the kernel's config uses)
    kernel:  att_ws = torch.empty((groups, slots, rows, head_dim), ...)   # inline in host code
    for cs_g, cs_s in hl.tile([groups, splits], block_size=[1, 1]):
        cache_end = seq_len - window
        n_pages = (cache_end + page - 1) // page
        lo, hi, active = split_pages(cs_s.begin, splits, n_pages, 2)
        for blk in hl.grid(lo, hi, 2):            # one TMA box per page, two pages a step
            (page ids, K / V page boxes as today)
            valid_a = (blk * page + keys < cache_end)[None, :]
            valid_b = ((blk * page + page + keys < cache_end) & (blk + 1 < hi))[None, :]
            run_max, run_sum, acc = attend_step(q, [k_a, k_b], [v_a, v_b], [valid_a, valid_b],
                                                run_max, run_sum, acc, scale_log2, kv_fp8)
        part, lse = split_finish(acc, run_max, run_sum, out_scale)
    masks only where needed (the form to use): mid = interior_end(lo, hi, cache_end, page, 2) and,
    in the loop above, s_a, s_b = step_scores(q, [k_a, k_b]); if blk + 2 > mid: s_a / s_b =
    masked(..., valid_a / valid_b); fused_step([s_a, s_b], [v_a, v_b], ...). The branch stays in the
    kernel body (a helper cannot branch on a tensor value) and compiles to a jump over the mask math
    on every mask-free step. Measured like for like (attnroot s56 / s53, lc-v4): never slower than
    masks on every step (minimal kernel hd 128 / 256, B=1 / 8, 8K..128K: -0.01..-6.0 us; Muse hd 64:
    R=4 128K 92.1 -> 73.6, R=8 197 -> 156). A second, peeled loop for the masked step loses at hd 256
    and B=1 (its loop boundary drains the MMAs and re-stages the accumulator and Q).
    merge root, per (group, row tile, merge_cols columns):
        w_part, w_lse = window_partial(q rows, window K, window V columns, causal valid, ...)
        m_max = w_lse, then merge_max over the active groups' lse
        m_den, m_num = merge_add_one(zeros, zeros, m_max, w_lse, w_part), then merge_add per group
        out = merge_finish(m_den, m_num)

Several requests (the one split planner): W workers per lane (plan_splits) are dealt to the requests by
proportional_plan(request_steps(seq_lens, R, window, page), W): request r gets the contiguous workers from
r + round((W - R) x (steps before r) / (steps of the batch)), one at least, the rest in proportion to its steps. A worker
takes (req, split, splits) = proportional_split(worker, first, count), then its pages with split_pages(split, splits,
n_pages, 2) as for one request; partials at slot req x slots + split (slots >= W - R + 1); the merge of request req
runs over active_splits(proportional_count(req, count), n_pages, 2). No worker crosses a request (merged splits
cannot), and a uniform batch reduces to the even per-request split. Qwen3.5 attention served (q35b gmix 3174754, 128K,
paired step p50): uniform C=4 / 8 +0.16% / +0.14% (noise), mixed 128K + 3 x 2K -1.77% / -3.06%.

KV pools over 2^31 elements: Helion compiles the whole kernel with int64 index math once any tensor
argument passes 2^31 elements (+60% at B=1 128K in Qwen3.5). Until the compiler fix (COORD 65q-17),
pass the pool as int64 words ([2, slots, head_dim * elt_bytes // 8]) and view it back to the KV dtype
in host code for the TMA page boxes (q35b's dv3w); the window's cache write copies words.

PDL: an MK on this block triggers its dependent launch (hl.pdl_launch_dependents) as soon as its own last access to
anything the dependent writes BEFORE its hl.pdl_wait is done (with read-only pre-wait code, weight prefetch, that is
right after the MK's own pdl_wait). Code after the dependent's pdl_wait sees this launch complete wherever the trigger
sits; only the dependent's pre-wait section overlaps this launch, from the trigger on. A trigger at exit forfeits that
overlap: Muse R=1 global attention alone (attnroot s640, back-to-back graph): trigger after pdl_wait -0.54 / -0.68 /
-0.74 / -0.65 us at 640 / 8K / 32K / 128K vs none.

At short context the build's splits exceed the pages: split_pages makes only one split per
``pages_per_step`` pages active (at least one), the inactive ones write nothing the merge reads
(their slots are selected away), and the merge walks only the active groups. (Measured, attnroot
s39 / s41: fewer, longer splits at short context and whole-step spans both lose at long context
(+8..12% at 128K, B=2..8) and win at most 0.4 us at 32K; balanced runs stay.)

fused_step (the form attend_step uses): the scale folded into one FFMA per score with P x P_SCALE in
the exponent and one MUFU.EX2 (exp2_approx): minimal kernel -0.2..-3.4 us or neutral at every point
(hd 128 / 256, B=1 / 8, 8K..128K; attnroot s43 / s46).

Measured on GB300 (tmp/attnroot/ROOTCAUSE.txt, minimal kernel, hd 256 FP8, 128K): SM-filling splits
-47% (B=1) / -20% (B=8) on the split loop; grouped merge vs one pass over the splits -14.6 / -20.5 us;
one wave of merge tasks -0.9..-2.2 us; column-only vs 2-D causal masks in the loop -8% at hd <= 128.
Several CTAs per SM (the config's num_sm_multiplier, with plan() given the same workers) is the big
lever at hd <= 128 (tc-1 tree, hd 128 B=8 128K: 68.9 -> 51.9 at 2 CTAs/SM).
"""

from __future__ import annotations

from typing import NamedTuple

import torch

import helion.language as hl

# P = e4m3(p * P_SCALE) keeps p in [0, 1] inside e4m3's normal range; the partial divides it out.
P_SCALE_FP8 = 256.0
LOG2_P_SCALE_FP8 = 8.0  # fused_step folds P_SCALE into the exponent
LN2 = 0.6931471805599453


# ----------------------------------------------------------------------------------------------
# Host side
# ----------------------------------------------------------------------------------------------


class Plan(NamedTuple):
    splits: int  # split tasks per (request, KV head) group, fixed per build
    merge_cols: int  # head-dim columns per merge task
    per_box: int  # split slots per merge group box
    slots: int  # split slots per group in the workspace (whole boxes)


def plan(
    workers: int,
    groups: int,
    max_pages: int,
    row_tiles: int,
    head_dim: int,
    page: int = 64,
    kv_bytes: int = 1,
    pages_per_step: int = 2,
    rows_per_task: int = 8,
) -> Plan:
    """The split count and the merge tile of one build (see plan_splits, merge_plan). The merge's
    group box is no bigger than a K/V page box (at most 16 KB): one ring holds every channel's
    boxes in slots of the largest, so a bigger merge box would shrink the K/V stream's depth."""
    box_bytes = min(16384, page * head_dim * kv_bytes)
    splits = plan_splits(workers, groups, max_pages, pages_per_step)
    cols, per_box, slots = merge_plan(
        workers, groups, row_tiles, head_dim, splits, rows_per_task, box_bytes
    )
    return Plan(splits, cols, per_box, slots)


def plan_splits(
    workers: int, groups: int, max_pages: int, pages_per_step: int = 2
) -> int:
    """Split tasks per (request, KV head) group: ``groups * splits`` fills the kernel's persistent
    workers (``get_num_sm(device) * num_sm_multiplier``, the config's own value), never more than
    one split per ``pages_per_step`` pages of the longest context the build serves."""
    per_group = max(1, workers // max(1, groups))
    return max(1, min(per_group, -(-max_pages // pages_per_step)))


def merge_plan(
    workers: int,
    groups: int,
    row_tiles: int,
    head_dim: int,
    splits: int,
    rows_per_task: int = 8,
    box_bytes: int = 16384,
    part_bytes: int = 2,
) -> tuple[int, int, int]:
    """(columns per merge task, splits per group box, slots per group).

    Merge tasks are (group, row tile, column block): the widest column block that still gives one
    wave of the workers (more, narrower tasks once a wave is not filled). A group box is
    [splits_per_box, rows_per_task, columns] partials of ``box_bytes`` (the ring slot it rides in;
    a bigger box grows every slot of the ring). ``slots`` pads the splits to whole groups."""
    cols = head_dim
    while (
        cols > max(16, 16 // part_bytes)
        and groups * row_tiles * (head_dim // cols) * 2 <= workers
    ):
        cols //= 2
    per_box = max(1, box_bytes // (rows_per_task * cols * part_bytes))
    per_box = min(per_box, 1 << (splits - 1).bit_length())
    slots = -(-splits // per_box) * per_box
    return cols, per_box, slots


def split_workspace(
    groups: int, slots: int, rows: int, head_dim: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The splits' partials [groups, slots, rows, head_dim] (BF16) and lse [groups, slots, rows]
    (FP32, log2). Slots past a group's active splits hold anything: the merge selects them away."""
    part = torch.empty(
        (groups, slots, rows, head_dim), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((groups, slots, rows), dtype=torch.float32, device=device)
    return part, lse


# ----------------------------------------------------------------------------------------------
# Device side: the split loop
# ----------------------------------------------------------------------------------------------


def _no_offset(first: int | torch.Tensor) -> bool:
    return isinstance(first, int) and first == 0


def active_splits(
    splits: int,
    n_pages: torch.Tensor,
    pages_per_step: int = 2,
    first: int | torch.Tensor = 0,
) -> torch.Tensor:
    """min(splits, ceil((n_pages - first) / pages_per_step)), at least 1 (int32 tensor): the merge's
    count over the pages [first, n_pages) (``first``: window_first's page, 0 for the whole cache)."""
    zero = n_pages * 0
    span = n_pages if _no_offset(first) else n_pages - first
    return torch.maximum(
        torch.minimum(zero + splits, (span + pages_per_step - 1) // pages_per_step),
        zero + 1,
    )


def split_pages(
    split: int | torch.Tensor,
    splits: int,
    n_pages: torch.Tensor,
    pages_per_step: int = 2,
    first: int | torch.Tensor = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(lo, hi, active): split ``split`` of ``splits`` takes pages [lo, hi) of [first, n_pages).
    ``active`` = min(splits, ceil((n_pages - first) / pages_per_step)), at least 1; the active
    splits take balanced, contiguous runs (the first (n_pages - first) % active one page more);
    inactive splits get lo = hi = n_pages. ``n_pages`` is an int32 tensor (a request's committed
    pages); ``first`` the window's first page (window_first; 0, the default, for the whole cache).
    lo / hi are page indices of the request (first included), so the interior_* helpers and the
    page table take them as they are. A split count of splits - 1 leaves the last split empty (a
    layout whose last split owns the window rows and no cache pages)."""
    zero = n_pages * 0
    active = active_splits(splits, n_pages, pages_per_step, first)
    span = n_pages if _no_offset(first) else n_pages - first
    if pages_per_step == 1:
        # One page a step: below `splits` pages every active split takes one page, so only a full
        # plan divides, by the build's constant split count (no division by the runtime count).
        full = span >= splits
        base = torch.where(full, span // splits, torch.minimum(span, zero + 1))
        extra = torch.where(full, span - base * splits, zero)
    else:
        base = span // active
        extra = span - base * active
    in_run = split < active
    run = split * base + torch.minimum(zero + split, extra)
    lo = torch.where(in_run, run if _no_offset(first) else first + run, n_pages)
    hi = torch.where(
        split < active, lo + base + (split < extra).to(torch.int32), n_pages
    )
    return lo, hi, active


def window_first(
    cache_end: torch.Tensor, window_left: int | torch.Tensor, page: int
) -> torch.Tensor:
    """The first page holding a key the oldest query row sees under a sliding window of
    ``window_left`` keys behind each row: (cache_end - window_left) // page, at least 0 (the
    oldest row sits at cache_end, the first position past the committed cache); window_left < 0
    is full attention, page 0. ``window_left``: an int (a build constant) or an int32 tensor (one
    image for both kinds of layers). split_pages / active_splits take it as ``first``; the keys
    of that page before the row's window start are the caller's mask (interior_begin)."""
    if isinstance(window_left, int):
        if window_left < 0:
            return cache_end * 0
        return torch.clamp_min(cache_end - window_left, 0) // page
    return (
        torch.where(window_left >= 0, torch.clamp_min(cache_end - window_left, 0), 0)
        // page
    )


def request_steps(
    seq_lens: torch.Tensor,
    n_req: int,
    window: int,
    tile: int,
    pages_per_step: int = 2,
) -> list[torch.Tensor]:
    """Each request's steps (``pages_per_step`` boxes of ``tile`` keys) over its committed keys
    (seq_len - window, at least 0): one int32 scalar per request, proportional_plan's input
    (scalar loads: R is a build constant; tile and pages_per_step powers of two)."""
    keys = tile * pages_per_step
    shift = keys.bit_length() - 1
    return [
        ((torch.clamp_min(hl.load(seq_lens, [r]) - window, 0) + keys - 1) >> shift)
        for r in range(n_req)
    ]


def proportional_plan(
    steps: list[torch.Tensor], workers: int
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """(first, count) per request: request r takes the contiguous workers [first_r, first_r + count_r) of the lane,
    first_r = r + round((W - R) x (steps before r) / (steps of the batch)) (to nearest, halves up), the last ending at
    W: one worker each, the other W - R in proportion to the requests' steps (cumulative rounding). Rounding down
    instead gives a batch of near-equal requests' first request one worker too few and its last one too many (B=8,
    128K: 18 and 20 of 152, the first request's splits 5% longer, its last split end the step's).
    No worker crosses a request: a worker runs one
    split of one request (proportional_split), and a request's splits are numbered 0 .. count_r - 1, so the caller
    lays its partials out as it did per request (slot req x slots + split, slots >= W - R + 1, the most one request
    can hold) and its merge runs per request over proportional_count's splits. Uniform batches reduce to the per-request
    even split. Against the balanced split (whose spans cross requests, a second segment on the critical path): the
    slowest worker's steps +6% at W = 36 and +1.7% at W = 152 on random batches of 2..8 requests (attnroot host
    simulation of the rounded-down plan; the min-max contiguous allocation is +3.4% / +1.0%). Rounding to nearest,
    the slowest worker's steps over the ideal (total / W), mean of random batches: 1.092 vs 1.110 rounded down at
    W = 36, 1.040 vs 1.044 at W = 152; near-equal requests 1.035 vs 1.080 and 1.043 vs 1.052.

    ``steps``: request_steps. Scalar math only (R is a build constant): one float32 reciprocal of the batch's steps,
    then per request a multiply and a +-1 integer fix-up, so first_r is the exact quotient of (W - R) x (steps before
    r) + (steps of the batch) // 2 by the batch's steps (W x steps < 2^24), the rounded share. The FP64 references
    mirror it with integer division."""
    n_req = len(steps)
    if n_req == 1:  # (R is a build constant: one request takes every worker)
        return [0], [workers]
    batch = steps[0]
    for s in steps[1:]:
        batch = batch + s
    batch = torch.clamp_min(batch, 1)
    inv = 1.0 / batch.to(torch.float32)
    half = batch >> 1  # (to nearest: floor((x + batch // 2) / batch) rounds halves up)
    first = []
    before = batch * 0
    for r, s in enumerate(steps):
        x = before * (workers - n_req) + half
        q = (x.to(torch.float32) * inv).to(torch.int32)
        q = (
            q
            + (x - q * batch >= batch).to(torch.int32)
            - (x - q * batch < 0).to(torch.int32)
        )
        first.append(q + r)
        before = before + s
    count = [first[r + 1] - first[r] for r in range(n_req - 1)] + [
        workers - first[n_req - 1]
    ]
    return first, count


def proportional_split(
    worker: int | torch.Tensor, first: list[torch.Tensor], count: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(req, split, splits): ``worker``'s request (the number of requests whose run starts at or before it, minus
    one), its split index there (worker - first_req) and the request's split count (count_req). The caller takes its
    range with split_pages(split, splits, n_pages, pages_per_step) as with a fixed split count."""
    zero = first[0] * 0
    req = zero
    for r in range(1, len(first)):
        req = req + (worker >= first[r]).to(torch.int32)
    base, n = first[0], count[0]
    for r in range(1, len(first)):
        base = torch.where(req == r, first[r], base)
        n = torch.where(req == r, count[r], n)
    return req, worker - base, n


def proportional_count(
    req: int | torch.Tensor, count: list[torch.Tensor]
) -> torch.Tensor:
    """Request ``req``'s split count (count_req): the merge's split count for the request, as a fixed split count
    was (active_splits(count, n_pages, pages_per_step) of them wrote partials). ``req`` may be an int, a SymInt (a
    tile index) or an int32 tensor."""
    req = count[0] * 0 + req
    n = count[0]
    for r in range(1, len(count)):
        n = torch.where(req == r, count[r], n)
    return n


def interior_step(
    blk: int | torch.Tensor,
    hi: torch.Tensor,
    seen_by_all: torch.Tensor,
    page: int,
    pages_per_step: int = 2,
) -> torch.Tensor:
    """True when every key of the step starting at page ``blk`` is real (inside [lo, hi)) and
    visible to every query row (below ``seen_by_all``, the key count every row attends: the
    committed cache length, or the first causal key + 1 when the window runs in the split loop)."""
    return ((blk + pages_per_step) * page <= seen_by_all) & (blk + pages_per_step <= hi)


def interior_end(
    lo: torch.Tensor,
    hi: torch.Tensor,
    seen_by_all: torch.Tensor,
    page: int,
    pages_per_step: int = 2,
) -> torch.Tensor:
    """The end of a split's mask-free steps: the steps from ``lo`` up to it have every page inside
    [lo, hi) and every key below ``seen_by_all``. The kernel body masks only the steps from it on,
    behind an in-body ``if blk + pages_per_step > end:`` (the module's recipe). With ``seen_by_all``
    the committed cache length (the column-mask recipe) that is at most one step (an odd last page,
    or the page holding the cache end) and most splits have none."""
    full = torch.minimum(hi, seen_by_all // page) - lo
    return lo + torch.clamp_min(full, 0) // pages_per_step * pages_per_step


def interior_begin(
    lo: torch.Tensor,
    hi: torch.Tensor,
    seen_from: torch.Tensor,
    page: int,
    pages_per_step: int = 2,
) -> torch.Tensor:
    """The start of a split's steps that need no window mask: the steps from it on hold only keys
    at or past ``seen_from`` (the first key every query row sees: the newest row's window start;
    0 for full attention, where it is ``lo``). The steps from ``lo`` up to it (a sliding window's
    first page or two) take the rows' lower-bound mask, the kernel body's
    ``if (blk < begin) | (blk + pages_per_step > end):`` with interior_end's end."""
    span = page * pages_per_step
    need = torch.clamp_min(seen_from - lo * page, 0)
    return torch.minimum(lo + (need + span - 1) // span * pages_per_step, hi)


def step_scores(
    q: torch.Tensor, k_list: list[torch.Tensor], swap: bool = False
) -> tuple[torch.Tensor, ...]:
    """The raw QK tiles of a step's pages as a tuple (unscaled, unmasked; fused_step folds the scale; a kernel body
    unpacks it, s_a, s_b = step_scores(...)). P as A: q [rows, D], k [keys, D] -> [rows, keys];
    swap-AB: K @ Q^T [keys, rows]. (Look-ahead by source order, the next step's step_scores written
    before this step's fused_step with S carried across the loop, LOSES through the compiler with two
    pages a step: the carried S tiles live in registers; Muse +0.6..3.3 us, the minimal kernel
    +0.5..3.5, attnroot s45 / s46. The look-ahead belongs to the MMA warp.)"""
    return tuple(
        hl.dot(k, q.T, out_dtype=torch.float32)
        if swap
        else hl.dot(q, k.T, out_dtype=torch.float32)
        for k in k_list
    )


def exp2_approx(x: torch.Tensor) -> torch.Tensor:
    """2^x as one MUFU.EX2 (ex2.approx.ftz.f32; torch.exp2 compiles to libdevice's exp2f, which adds
    denormal handling around it). Results below 2^-126 flush to 0, which P and the rescale never need."""
    return hl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=torch.float32,
        is_pure=True,
        pack=1,
    )


def masked(s: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """A raw score tile with the keys outside ``valid`` (broadcastable) at -inf."""
    return torch.where(valid, s, float("-inf"))


def scores(
    s: torch.Tensor, scale_log2: float | torch.Tensor, valid: torch.Tensor | None = None
) -> torch.Tensor:
    """The QK tile in log2 units; ``valid`` (broadcastable to ``s``) masks keys to -inf."""
    if valid is None:
        return s * scale_log2
    return torch.where(valid, s * scale_log2, float("-inf"))


def _p_cast(
    p: torch.Tensor, kv_fp8: bool, p_scale: float = P_SCALE_FP8
) -> torch.Tensor:
    return (p * p_scale).to(torch.float8_e4m3fn) if kv_fp8 else p.to(torch.bfloat16)


def _step_max(s_list: list[torch.Tensor], red: int) -> torch.Tensor:
    m = torch.amax(s_list[0], dim=red)
    for s in s_list[1:]:
        m = torch.maximum(m, torch.amax(s, dim=red))
    return m


def accumulate(
    s_list: list[torch.Tensor],
    v_list: list[torch.Tensor],
    use_max: torch.Tensor,
    run_sum: torch.Tensor,
    acc: torch.Tensor,
    kv_fp8: bool,
    p_scale: float = P_SCALE_FP8,
    swap: bool = False,
    corr: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(run_sum, acc) after P = exp2(s - use_max) of each page: one PV per page into ``acc``; with
    ``corr`` the first PV takes ``acc * corr`` as its accumulator (the rescale folded into the dot,
    the form tc-1 keeps in tensor memory). P as A: s [rows, keys], acc [rows, D] += P @ V; swap-AB:
    s [keys, rows], acc [D, rows] += V^T @ P^T."""
    red = 0 if swap else 1
    bcast = use_max[None, :] if swap else use_max[:, None]
    # (order as the MKs write it: every page's P, then the PVs, then the row sums)
    p_list = [torch.exp2(s - bcast) for s in s_list]
    for i, (p, v) in enumerate(zip(p_list, v_list, strict=True)):
        a_in = acc
        if i == 0 and corr is not None:
            a_in = acc * (corr[None, :] if swap else corr[:, None])
        if swap:
            acc = hl.dot(
                v.T, _p_cast(p, kv_fp8, p_scale), acc=a_in, out_dtype=torch.float32
            )
        else:
            acc = hl.dot(
                _p_cast(p, kv_fp8, p_scale), v, acc=a_in, out_dtype=torch.float32
            )
    for p in p_list:
        run_sum = run_sum + torch.sum(p, dim=red)
    return run_sum, acc


def online_step(
    s_list: list[torch.Tensor],
    v_list: list[torch.Tensor],
    run_max: torch.Tensor,
    run_sum: torch.Tensor,
    acc: torch.Tensor,
    kv_fp8: bool,
    swap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One online-softmax step over the step's pages (scores already scaled / masked): the exact
    max over all of them, one rescale (folded into the first PV's accumulator), one PV per page."""
    new_max = torch.maximum(run_max, _step_max(s_list, 0 if swap else 1))
    correction = torch.exp2(run_max - new_max)
    run_sum, acc = accumulate(
        s_list,
        v_list,
        new_max,
        run_sum * correction,
        acc,
        kv_fp8,
        swap=swap,
        corr=correction,
    )
    return new_max, run_sum, acc


def fused_step(
    s_list: list[torch.Tensor] | tuple[torch.Tensor, ...],
    v_list: list[torch.Tensor],
    run_max: torch.Tensor,
    run_sum: torch.Tensor,
    acc: torch.Tensor,
    scale_log2: float | torch.Tensor,
    kv_fp8: bool,
    swap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """online_step on RAW scores (step_scores, optionally masked) with the scale folded into the
    exponent: the step max is the raw max times ``scale_log2`` (> 0), P = 2^(s * scale_log2 -
    (max - log2 P_SCALE)), one FFMA per element with P already x P_SCALE for FP8 (x 1 for BF16),
    and the row sums are divided back once per row. run_max / run_sum / acc and split_finish's
    out_scale (1 / P_SCALE for FP8) are as with online_step."""
    red = 0 if swap else 1
    new_max = torch.maximum(run_max, _step_max(s_list, red) * scale_log2)
    correction = exp2_approx(run_max - new_max)
    off = new_max - (LOG2_P_SCALE_FP8 if kv_fp8 else 0.0)
    bcast = off[None, :] if swap else off[:, None]
    p_list = [exp2_approx(s * scale_log2 - bcast) for s in s_list]
    p_dtype = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16
    for i, (p, v) in enumerate(zip(p_list, v_list, strict=True)):
        a_in = acc
        if i == 0:
            a_in = acc * (correction[None, :] if swap else correction[:, None])
        if swap:
            acc = hl.dot(v.T, p.to(p_dtype), acc=a_in, out_dtype=torch.float32)
        else:
            acc = hl.dot(p.to(p_dtype), v, acc=a_in, out_dtype=torch.float32)
    step_sum = torch.sum(p_list[0], dim=red)
    for p in p_list[1:]:
        step_sum = step_sum + torch.sum(p, dim=red)
    run_sum = run_sum * correction + step_sum * ((1.0 / P_SCALE_FP8) if kv_fp8 else 1.0)
    return new_max, run_sum, acc


def attend_step(
    q: torch.Tensor,
    k_list: list[torch.Tensor],
    v_list: list[torch.Tensor],
    valid_list: list[torch.Tensor | None],
    run_max: torch.Tensor,
    run_sum: torch.Tensor,
    acc: torch.Tensor,
    scale_log2: float | torch.Tensor,
    kv_fp8: bool,
    swap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A whole step as the MKs write it (Qwen3.5's _pair_online): the QKs of the step's pages, the
    masks (a page's ``valid`` None: no mask), then fused_step. Masks are computed by the caller BEFORE the call:
    with Triton's LLVM SLP vectorizer on (sm_100 default) the mask compares can become <32 x i1>
    vectors that NVPTX packs into GPR bits (~4 SASS instructions per lane), and which compares get
    vectorized depends on instruction order; masks-first vectorizes fewest (attnroot s24). P as A:
    q [rows, D], k [keys, D];
    swap-AB: q [rows, D], scores K @ Q^T [keys, rows] (valid shaped to match)."""
    raw = step_scores(q, k_list, swap)
    s_list = [
        s if valid is None else masked(s, valid)
        for s, valid in zip(raw, valid_list, strict=True)
    ]
    return fused_step(s_list, v_list, run_max, run_sum, acc, scale_log2, kv_fp8, swap)


def lazy_max(
    run_max: torch.Tensor,
    s_list: list[torch.Tensor],
    tau: float = 3.0,
    swap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(use_max, correction, grow) of the conditional-rescale form: the running max moves only when
    some row's max grows by more than ``tau`` (log2). The kernel body then writes
        if grow:
            acc = acc * correction[:, None]
            run_sum = run_sum * correction
        run_sum, acc = accumulate(s_list, v_list, use_max, run_sum, acc, kv_fp8, P_SCALE_FP8 / 2**tau)
        run_max = use_max
    and the split's out_scale carries 2**tau / P_SCALE_FP8 (P is at most 2**tau)."""
    new_max = torch.maximum(run_max, _step_max(s_list, 0 if swap else 1))
    grow = (
        torch.amax(torch.where(new_max > run_max, new_max - run_max, 0.0), dim=0) > tau
    )
    use_max = torch.where(grow, new_max, run_max)
    return use_max, torch.exp2(run_max - use_max), grow


def split_finish(
    acc: torch.Tensor,
    run_max: torch.Tensor,
    run_sum: torch.Tensor,
    out_scale: float | torch.Tensor,
    swap: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(partial ``dtype``, lse FP32 log2) of a split. ``out_scale`` folds the V scale and, for FP8 P,
    1 / P_SCALE_FP8. A split that saw no key (run_sum 0) writes partial 0 and lse -inf."""
    seen = run_sum > 0.0
    inv = out_scale / torch.where(seen, run_sum, 1.0)
    part = (acc * (inv[None, :] if swap else inv[:, None])).to(dtype)
    lse = torch.where(
        seen, run_max + torch.log2(torch.where(seen, run_sum, 1.0)), float("-inf")
    )
    return part, lse


# ----------------------------------------------------------------------------------------------
# Device side: the merge (two passes over the active groups)
# ----------------------------------------------------------------------------------------------


def merge_group(
    m_max: torch.Tensor,
    m_den: torch.Tensor,
    m_num: torch.Tensor,
    lse_grp: torch.Tensor,
    part_grp: torch.Tensor,
    use: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single pass: one group of partials [splits_per_box, rows, cols] with its lse into the
    running (max, den, num), rescaling the sums when the max grows (one load pass over the groups;
    merge_max + merge_add is the two-pass form)."""
    lse = torch.where(use[:, None], lse_grp, float("-inf"))
    new_max = torch.maximum(m_max, torch.amax(lse, dim=0))
    corr = torch.exp2(m_max - new_max)
    w = torch.where(use[:, None], torch.exp2(lse - new_max[None, :]), 0.0)
    m_den = m_den * corr + torch.sum(w, dim=0)
    m_num = m_num * corr[:, None] + torch.sum(
        torch.where(
            use[:, None, None], w[:, :, None] * part_grp.to(torch.float32), 0.0
        ),
        dim=0,
    )
    return new_max, m_den, m_num


def merge_max(
    m_max: torch.Tensor, lse_grp: torch.Tensor, use: torch.Tensor
) -> torch.Tensor:
    """Pass 1: the running max over a group's lse [splits_per_box, rows]; ``use`` [splits_per_box]
    marks the active slots (the rest hold anything, NaN included, and are selected away)."""
    return torch.maximum(
        m_max, torch.amax(torch.where(use[:, None], lse_grp, float("-inf")), dim=0)
    )


def merge_add(
    m_den: torch.Tensor,
    m_num: torch.Tensor,
    m_max: torch.Tensor,
    lse_grp: torch.Tensor,
    part_grp: torch.Tensor,
    use: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass 2: one group's weights and weighted partials [splits_per_box, rows, cols] summed into
    the running sums (fixed order: by group, then by slot)."""
    w = torch.where(use[:, None], torch.exp2(lse_grp - m_max[None, :]), 0.0)
    m_den = m_den + torch.sum(w, dim=0)
    m_num = m_num + torch.sum(
        torch.where(
            use[:, None, None], w[:, :, None] * part_grp.to(torch.float32), 0.0
        ),
        dim=0,
    )
    return m_den, m_num


def merge_add_one(
    m_den: torch.Tensor,
    m_num: torch.Tensor,
    m_max: torch.Tensor,
    lse: torch.Tensor,
    part: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One extra partial [rows, cols] with its lse [rows] (e.g. a window computed outside the
    splits); include its lse in m_max before pass 2."""
    w = torch.exp2(lse - m_max)
    return m_den + w, m_num + w[:, None] * part.to(torch.float32)


def window_partial(
    q: torch.Tensor,
    k_win: torch.Tensor,
    v_win: torch.Tensor,
    valid: torch.Tensor,
    scale_log2: float | torch.Tensor,
    out_scale: float | torch.Tensor,
    kv_fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The partial (FP32, rounded through BF16 as a split's) and lse of a few query rows over a
    few window keys kept out of the splits (this step's tokens, causal), as Qwen3.5's merge
    computes it: q [rows, D], k_win [keys, D], v_win [keys, cols], valid [rows, keys]. With the
    window outside the splits, the split loop needs only a column ([1, page]) mask. The PV is a
    [rows, keys, cols] sum (keys <= 8: one small register temporary)."""
    s = torch.where(
        valid, hl.dot(q, k_win.T, out_dtype=torch.float32) * scale_log2, float("-inf")
    )
    w_max = torch.amax(s, dim=1)
    p = torch.exp2(s - w_max[:, None])
    p_q = _p_cast(p, kv_fp8).to(torch.float32)
    acc = torch.sum(
        torch.where(
            valid[:, :, None],
            p_q[:, :, None] * v_win.to(torch.float32)[None, :, :],
            0.0,
        ),
        dim=1,
    )
    w_sum = torch.sum(p, dim=1)
    part = (acc * (out_scale / w_sum)[:, None]).to(torch.bfloat16).to(torch.float32)
    return part, w_max + torch.log2(w_sum)


def merge_finish(m_den: torch.Tensor, m_num: torch.Tensor) -> torch.Tensor:
    """The merged output tile (rows with no key at all give 0)."""
    return m_num / torch.where(m_den > 0.0, m_den, 1.0)[:, None]


def merge_lse(m_max: torch.Tensor, m_den: torch.Tensor) -> torch.Tensor:
    """The merged rows' lse in natural log (the merge runs in log2 units): ln of the softmax
    denominator D, -inf for a row with no key. A sink (one more key with a logit and no value:
    GPT-OSS's attention sinks, Inkling's gate-sink) scales the merged output by D / (D + e^sink)
    = sigmoid(lse - sink), the sink in the scores' natural units (the softmax scale applied)."""
    seen = m_den > 0.0
    return torch.where(
        seen, (m_max + torch.log2(torch.where(seen, m_den, 1.0))) * LN2, float("-inf")
    )
