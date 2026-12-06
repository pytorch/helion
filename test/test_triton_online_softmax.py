"""A rolled max and the exp-sum that subtracts it fold into one loop on Triton
(``online_softmax``) when the config asks for ``reduction_fusion`` and the
kernel sets ``fast_math``, rendered on CPU."""

from __future__ import annotations

import ast
import dataclasses
import functools
import json
import textwrap

import pytest
import torch

import helion
from helion._compiler.triton.online_softmax import fold_online_softmax
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("inspects generated code, which ref eager does not emit"),
    skipUnlessBackends(["triton"]),
]

#: A rolled reduction, chunks of 256, whose config asks for the fold.
ROLLED = {"block_sizes": [1], "reduction_loops": [256], "reduction_fusion": True}
#: The cross_entropy example's (shape, config)s that fold: V a multiple of
#: the chunk, and not (the masked tail), over tiles of rows past the end of
#: the rows; and a persistent grid, which walks the rows in a loop of its own.
FOLDING_CROSS_ENTROPY = [
    ((16, 4096), ROLLED),
    ((15, 5000), {**ROLLED, "block_sizes": [4]}),
    ((16, 4096), {**ROLLED, "pid_type": "persistent_blocked"}),
]


@helion.kernel(static_shapes=True, fast_math=True)
def scaled_logsumexp(x: torch.Tensor) -> torch.Tensor:
    """exp((x - max) / 2): the term does not rescale by exp(old - new)."""
    n, _v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :]
        m = torch.amax(row, dim=-1, keepdim=True)
        s = torch.sum(torch.exp((row - m) * 0.5), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s)).squeeze(-1)
    return out


@helion.kernel(static_shapes=True, fast_math=True)
def other_rows_logsumexp(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The max of x, the exp-sum of y: the max does not bound y's terms."""
    n, _v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        m = torch.amax(x[tile_n, :], dim=-1, keepdim=True)
        s = torch.sum(torch.exp(y[tile_n, :] - m), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s)).squeeze(-1)
    return out


@helion.kernel(static_shapes=True, fast_math=True)
def logsumexp_row(x: torch.Tensor) -> torch.Tensor:
    """m without the keepdim, broadcast back by a subscript."""
    n, _v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :].to(torch.float32)
        m = torch.amax(row, dim=1)
        out[tile_n] = m + torch.log(torch.sum(torch.exp(row - m[:, None]), dim=1))
    return out


@helion.kernel(static_shapes=True, fast_math=True)
def logsumexp_row_inline(x: torch.Tensor) -> torch.Tensor:
    """logsumexp_row through an ``hl.inline_triton`` snippet whose local
    takes the exp wrapper's reserved name: the kernel calls its fast_math exp
    under another name."""
    n, _v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :].to(torch.float32)
        m = torch.amax(row, dim=1)
        lse = m + torch.log(torch.sum(torch.exp(row - m[:, None]), dim=1))
        out[tile_n] = hl.inline_triton(
            "_helion_fast_expf = {value}\n_helion_fast_expf",
            args={"value": lse},
            output_like=lse,
        )
    return out


@helion.kernel(static_shapes=True, fast_math=True)
def logsumexp_row_named(x: torch.Tensor) -> torch.Tensor:
    """logsumexp_row whose output takes the name ``fast_expf``: without raw
    code the kernel calls its fast_math exp under a plain reserved name."""
    n, _v = x.shape
    fast_expf = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :].to(torch.float32)
        m = torch.amax(row, dim=1)
        fast_expf[tile_n] = m + torch.log(torch.sum(torch.exp(row - m[:, None]), dim=1))
    return fast_expf


@helion.kernel(static_shapes=True, fast_math=True)
def torch_logsumexp(x: torch.Tensor) -> torch.Tensor:
    """torch.logsumexp subtracts the max with its infinities zeroed: no fold."""
    n, _v = x.shape
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = torch.logsumexp(x[tile_n, :], dim=1)
    return out


def _loops(code: str) -> int:
    return code.count("for roffset_1 ")


def _render(
    kernel: str,
    shape: tuple[int, int],
    dtype: torch.dtype,
    *,
    without_fast_math: bool = False,
    **config: object,
) -> str:
    """The Triton source of ``kernel`` (an example's name or one of this
    module's) over ``shape``, rendered once per module; ``without_fast_math``
    renders it without the setting, which every kernel here sets."""
    return _render_once(
        kernel, shape, dtype, json.dumps(config, sort_keys=True), without_fast_math
    )


@functools.cache
def _render_once(
    kernel: str,
    shape: tuple[int, int],
    dtype: torch.dtype,
    config: str,
    without_fast_math: bool,
) -> str:
    x = torch.randn(shape).to(dtype)
    if kernel == "cross_entropy":
        fn = import_example("cross_entropy").cross_entropy
        args: tuple[torch.Tensor, ...] = (x, torch.randint(shape[1], (shape[0],)))
    elif kernel in ("softmax", "log_softmax"):
        fn = (
            import_example("softmax").softmax
            if kernel == "softmax"
            else _log_softmax_kernel()
        )
        args = (x,)
    elif kernel == "other_rows_logsumexp":
        fn = other_rows_logsumexp
        args = (x, torch.randn(shape))
    else:
        fn = globals()[kernel]
        args = (x,)
    with cpu_render_target():
        return cpu_bind(_with_settings(fn, without_fast_math), args).to_code(
            helion.Config(**json.loads(config))
        )


def _with_settings(kernel: helion.Kernel, without_fast_math: bool) -> helion.Kernel:
    """``kernel`` without ``debug_dtype_asserts``, which the dtype-asserts CI
    job turns on for every kernel: its checks, in the loops and between them,
    are no plain assignments, so nothing folds under them; and, when asked,
    without ``fast_math``."""
    settings = dataclasses.replace(kernel.settings, debug_dtype_asserts=False)
    if without_fast_math:
        settings = dataclasses.replace(settings, fast_math=False)
    return type(kernel)(
        kernel.fn, configs=kernel.configs, settings=settings, key=kernel._key_fn
    )


@functools.cache
def _log_softmax_kernel() -> helion.Kernel:
    @helion.kernel(static_shapes=True, fast_math=True)
    def log_softmax(x: torch.Tensor) -> torch.Tensor:
        n, _m = x.size()
        out = torch.empty_like(x)
        for tile_n in hl.tile(n):
            out[tile_n, :] = torch.nn.functional.log_softmax(x[tile_n, :], dim=1)
        return out

    return log_softmax


@pytest.mark.parametrize("shape,config", FOLDING_CROSS_ENTROPY)
@skipIfTileIR("the fold runs on the Triton backend; TileIR keeps the loops")
def test_cross_entropy_reads_row_once(shape, config):
    code = _render("cross_entropy", shape, torch.float32, **config)
    assert _loops(code) == 1
    assert code.count("tl.load(logits + ") == 1
    # One exp per element in the loop (fast_math's fast_expf, as the second
    # loop's terms); the lanes' rescale to the row's max.
    loop = code[code.index("for roffset_1 ") : code.index("_row = tl.max(")]
    assert loop.count("fast_expf(") == 1
    assert "tl.fma(" in loop
    assert "tl.expand_dims(max_logits_acc_row, 1)" in code


@skipIfTileIR("the fold runs on the Triton backend; TileIR keeps the loops")
def test_cross_entropy_masked_terms():
    """Rows past the end (tiles of 4 over 15 rows) and the row's tail (5000
    columns in chunks of 256) are masked: a masked element adds no term, as
    in the second loop, so a row without an unmasked element sums 0."""
    code = _render(
        "cross_entropy", (15, 5000), torch.float32, **{**ROLLED, "block_sizes": [4]}
    )
    assert "max_logits_acc_mask = mask_0[:, None] & mask_1[None, :]" in code
    assert "tl.where(max_logits_acc_mask, logits_rows, " in code
    assert "tl.where(max_logits_acc_mask, tl.where(_mask_to == " in code
    assert "max_logits_acc_scale), 0.0))" in code


@pytest.mark.parametrize(
    "config",
    [
        # An old config without the knob, or with it off: two loops, as before.
        {"block_sizes": [1], "reduction_loops": [256]},
        {**ROLLED, "reduction_fusion": False},
    ],
)
def test_cross_entropy_without_fusion_keeps_two_loops(config):
    code = _render("cross_entropy", (16, 4096), torch.float32, **config)
    assert _loops(code) == 2
    assert "tl.fma(" not in code


@pytest.mark.parametrize("shape,config", FOLDING_CROSS_ENTROPY)
def test_cross_entropy_without_fast_math_unchanged(shape, config):
    """Without ``fast_math`` the configs that fold above keep the two loops,
    as the online softmax can round a smooth ascending row's sum worse than
    they do.  The code is that of the same config without the knob, the
    code both rendered before the fold: the knob changed nothing in this
    kernel then."""
    code = _render(
        "cross_entropy", shape, torch.float32, without_fast_math=True, **config
    )
    assert _loops(code) == 2
    assert "tl.fma(" not in code
    old_style = {k: v for k, v in config.items() if k != "reduction_fusion"}
    assert code == _render(
        "cross_entropy", shape, torch.float32, without_fast_math=True, **old_style
    )


def test_bf16_rows_keep_two_loops():
    """The example reduces bf16 logits in bf16: its max is a bf16 value and
    each term is rounded to bf16, which the fold would not round."""
    code = _render("cross_entropy", (16, 4096), torch.bfloat16, **ROLLED)
    assert _loops(code) == 2


def test_persistent_reduction_unchanged():
    """A persistent reduction (no loop) is the same with or without the knob."""
    persistent = {"block_sizes": [1], "reduction_loops": [None]}
    without = _render("cross_entropy", (16, 4096), torch.float32, **persistent)
    with_fusion = _render(
        "cross_entropy",
        (16, 4096),
        torch.float32,
        **persistent,
        reduction_fusion=True,
    )
    assert without == with_fusion
    assert _loops(without) == 0


@pytest.mark.parametrize(
    "kernel,dtype,loops",
    [
        # torch.softmax and log_softmax: the max and sum fold, the third loop
        # writes the output.
        ("softmax", torch.float16, 2),
        ("log_softmax", torch.float32, 2),
        # A row max without keepdim, read through x[:, None].
        ("logsumexp_row", torch.float32, 1),
        # Not a max and an exp-sum of the same values against it.
        ("scaled_logsumexp", torch.float32, 2),
        ("other_rows_logsumexp", torch.float32, 2),
        ("torch_logsumexp", torch.float32, 2),
    ],
)
@skipIfTileIR("the fold runs on the Triton backend; TileIR keeps the loops")
def test_kernels(kernel, dtype, loops):
    code = _render(kernel, (16, 1000), dtype, **ROLLED)
    assert _loops(code) == loops


@skipIfTileIR("the fold runs on the Triton backend; TileIR keeps the loops")
def test_fold_with_inline_triton():
    """In a kernel with raw ``hl.inline_triton`` code the fast_math exp
    calls its wrapper under a reserved name, which the snippet's local
    pushes to ``_helion_fast_expf_``: the pair still folds, and the rescales
    call the wrapper as the term does."""
    code = _render("logsumexp_row_inline", (16, 1000), torch.float32, **ROLLED)
    assert _loops(code) == 1
    assert "def _helion_fast_expf_(x):" in code
    calls = [
        node.func.id
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and "fast_expf" in node.func.id
    ]
    # The loop's one exp per element and the lanes' rescale to the row's
    # max; the wrapper's libdevice call.
    assert sorted(calls) == [
        "_helion_fast_expf_",
        "_helion_fast_expf_",
        "_helion_libdevice_fast_expf",
    ], code


@skipIfTileIR("the fold runs on the Triton backend; TileIR keeps the loops")
def test_fold_with_a_kernel_local_named_fast_expf():
    """A kernel local named ``fast_expf`` gives the wrapper the plain name
    ``_helion_fast_expf``, which the fold takes for the compiler's exp."""
    code = _render("logsumexp_row_named", (16, 1000), torch.float32, **ROLLED)
    assert _loops(code) == 1
    assert "def _helion_fast_expf(x):" in code
    calls = [
        node.func.id
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and "fast_expf" in node.func.id
    ]
    assert sorted(calls) == [
        "_helion_fast_expf",
        "_helion_fast_expf",
        "_helion_libdevice_fast_expf",
    ], code


@skipIfTileIR("the fold runs on the Triton backend; TileIR keeps the loops")
def test_row_max_copy_dropped():
    """The copy of the row max only the second loop read goes with it."""
    code = _render("logsumexp_row", (16, 1000), torch.float32, **ROLLED)
    assert "amax[:, None]" not in code
    unfolded = _render(
        "logsumexp_row",
        (16, 1000),
        torch.float32,
        **ROLLED | {"reduction_fusion": False},
    )
    assert "subscript = amax[:, None]" in unfolded


#: The two loops as codegen writes them (masked, fast_math); each case below
#: edits one line.
PAIR = """
def kernel(x, out):
    m_acc = tl.full([B0, RB], float('-inf'), tl.float32)
    for roffset_1 in tl.range(0, 1000, RB):
        rindex_1 = roffset_1 + tl.arange(0, RB).to(tl.int32)
        mask_1 = rindex_1 < 1000
        load = tl.load(x + (indices_0[:, None] * 1000 + rindex_1[None, :]), mask_1[None, :], other=0)
        v_0 = tl.cast(load, tl.float32)
        masked = tl.where(mask_1[None, :], v_0, tl.full([], float('-inf'), tl.float32))
        v_1 = tl.maximum(m_acc, masked)
        m_acc = v_1
    m = tl.cast(tl.reshape(tl.max(m_acc, 1), [B0, 1]), tl.float32)
    squeeze = tl.reshape(m, [B0])
    s_acc = tl.full([B0, RB], 0, tl.float32)
    for roffset_1 in tl.range(0, 1000, RB):
        rindex_1 = roffset_1 + tl.arange(0, RB).to(tl.int32)
        mask_1 = rindex_1 < 1000
        m_copy = m
        load_1 = tl.load(x + (indices_0[:, None] * 1000 + rindex_1[None, :]), mask_1[None, :], other=0, eviction_policy='evict_first')
        v_2 = tl.cast(load_1, tl.float32)
        v_3 = v_2 - m_copy
        v_4 = tl_math.exp(v_3)
        term = tl.where(mask_1[None, :], v_4, tl.full([], 0, tl.float32))
        v_5 = s_acc + term
        s_acc = v_5
    s = tl.cast(tl.reshape(tl.sum(s_acc.to(tl.float32), 1), [B0, 1]), tl.float32)
    tl.store(out + indices_0, squeeze + tl_math.log(tl.reshape(s, [B0])), None)
"""


def _folded(src: str) -> tuple[int, str]:
    """(folds, rewritten source) of ``src``'s function."""
    (fn,) = ast.parse(textwrap.dedent(src)).body
    assert isinstance(fn, ast.FunctionDef)
    return fold_online_softmax(fn), ast.unparse(fn)


def test_pair_folds():
    folds, code = _folded(PAIR)
    assert folds == 1
    assert code.count("for roffset_1") == 1
    # The second loop's names go with it; the first's load stays.
    assert "load_1" not in code
    assert "m_copy" not in code
    assert code.index("s_acc = tl.full") < code.index("for roffset_1")
    # The max's mask selects the term the update adds: 0 for a masked element.
    assert "m_acc_mask = mask_1[None, :]" in code
    assert "masked = tl.where(m_acc_mask, v_0, " in code
    assert (
        "tl.where(m_acc_mask, tl.where(masked == v_1, 1.0, m_acc_scale), 0.0)" in code
    )


def test_pair_folds_with_row_mask():
    """Rows past the end of a tile are masked on every trip."""
    src = PAIR.replace("mask_1[None, :]", "(mask_0[:, None] & mask_1[None, :])")
    folds, code = _folded(src)
    assert folds == 1
    assert "m_acc_mask = mask_0[:, None] & mask_1[None, :]" in code
    assert "tl.where(m_acc_mask, tl.where(masked == v_1, " in code


def test_pair_folds_unmasked():
    """Without a mask, every element adds its term."""
    src = PAIR.replace(
        "masked = tl.where(mask_1[None, :], v_0, tl.full([], float('-inf'), tl.float32))",
        "masked = v_0",
    ).replace(
        "term = tl.where(mask_1[None, :], v_4, tl.full([], 0, tl.float32))",
        "term = v_4",
    )
    folds, code = _folded(src)
    assert folds == 1
    assert "m_acc_mask" not in code
    assert "tl.where(masked == v_1, 1.0, m_acc_scale))" in code


def test_pair_folds_in_outer_loop():
    header, body = textwrap.dedent(PAIR).split("\n", 2)[1:]
    nested = f"{header}\n    for virtual_pid in tl.range(0, 4):\n" + textwrap.indent(
        body, "    "
    )
    folds, code = _folded(nested)
    assert folds == 1
    assert code.count("for roffset_1") == 1


def test_pair_single_statement_update():
    """``acc = tl.maximum(acc, t)`` without a name for the new max."""
    src = PAIR.replace(
        "        v_1 = tl.maximum(m_acc, masked)\n        m_acc = v_1\n",
        "        m_acc = tl.maximum(m_acc, masked)\n",
    ).replace(
        "        v_5 = s_acc + term\n        s_acc = v_5\n",
        "        s_acc = s_acc + term\n",
    )
    folds, code = _folded(src)
    assert folds == 1
    assert "m_acc_next = tl.maximum(m_acc, masked)" in code


def test_pair_with_reused_intermediates_kept():
    """Squaring a value 30 times doubles its inlined tree each time: the
    match gives up past its size cap instead of building 2**30 nodes."""
    chain = "".join(f"        sq{k + 1} = sq{k} * sq{k}\n" for k in range(30))
    src = PAIR.replace(
        "        masked = tl.where(mask_1[None, :], v_0,",
        "        sq0 = v_0\n"
        + chain
        + "        masked = tl.where(mask_1[None, :], sq30,",
    ).replace(
        "        v_3 = v_2 - m_copy\n",
        "        sq0 = v_2\n" + chain + "        v_3 = sq30 - m_copy\n",
    )
    assert _folded(src)[0] == 0


# One case per condition of the match (16): each edit breaks only that one.
@pytest.mark.parametrize(
    "old,new",
    [
        # The term's mask is not the max's.
        ("term = tl.where(mask_1[None, :]", "term = tl.where(mask_2[None, :]"),
        # The term reads another buffer.
        ("load_1 = tl.load(x +", "load_1 = tl.load(y +"),
        # The term is exp(m - t), not exp(t - m).
        ("v_3 = v_2 - m_copy", "v_3 = m_copy - v_2"),
        # The term subtracts another value than the row max.
        ("m_copy = m\n", "m_copy = squeeze\n"),
        # A statement between the loops moves what the term reads.
        ("    squeeze = tl.reshape(m, [B0])\n", "    indices_0 = indices_0 + 1\n"),
        # The second loop writes memory.
        (
            "        v_4 = tl_math.exp",
            "        tl.store(z + rindex_1, v_2)\n        v_4 = tl_math.exp",
        ),
        # The sum's accumulator is read again.
        ("tl.store(out + indices_0,", "tl.store(out + indices_0 + s_acc,"),
        # The max's accumulator does not start at -inf.
        ("m_acc = tl.full([B0, RB], float('-inf')", "m_acc = tl.full([B0, RB], 0.0"),
        # The accumulators are not float32.
        (
            "s_acc = tl.full([B0, RB], 0, tl.float32)",
            "s_acc = tl.full([B0, RB], 0, tl.float16)",
        ),
        # The max is cast to another dtype.
        (
            "m = tl.cast(tl.reshape(tl.max(m_acc, 1), [B0, 1]), tl.float32)",
            "m = tl.cast(tl.reshape(tl.max(m_acc, 1), [B0, 1]), tl.bfloat16)",
        ),
        # The sum reduces another axis.
        ("tl.sum(s_acc.to(tl.float32), 1)", "tl.sum(s_acc.to(tl.float32), 0)"),
        # The sum reduces its accumulator in another dtype.
        ("tl.sum(s_acc.to(tl.float32), 1)", "tl.sum(s_acc.to(tl.float16), 1)"),
        # The second loop calls a helper that asserts.
        (
            "        v_4 = tl_math.exp",
            (
                "        ok = triton_helpers.device_assert_then(v_3 <= 0, 'm', v_3)\n"
                "        v_4 = tl_math.exp"
            ),
        ),
        # The loops' ranges differ.
        (
            "for roffset_1 in tl.range(0, 1000, RB):\n        rindex_1 = roffset_1 + tl.arange(0, RB).to(tl.int32)\n        mask_1 = rindex_1 < 1000\n        m_copy",
            "for roffset_1 in tl.range(0, 1024, RB):\n        rindex_1 = roffset_1 + tl.arange(0, RB).to(tl.int32)\n        mask_1 = rindex_1 < 1000\n        m_copy",
        ),
        # The second loop carries another value.
        (
            "        v_5 = s_acc + term\n",
            "        k = k + 1\n        v_5 = s_acc + term\n",
        ),
        # A name of the second loop is read after it.
        ("    tl.store(out + indices_0,", "    tl.store(out + v_2,"),
    ],
)
def test_pair_kept(old, new):
    assert old in PAIR
    assert _folded(PAIR.replace(old, new, 1))[0] == 0


def test_pair_kept_when_bound_moves():
    """Both loops read ``n`` for their range, which a statement between them
    assigns: the second loop runs other trips than the first."""
    shared = PAIR.replace("tl.range(0, 1000, RB)", "tl.range(0, n, RB)")
    assert shared.count("tl.range(0, n, RB)") == 2
    assert _folded(shared)[0] == 1
    moved = shared.replace(
        "    squeeze = tl.reshape(m, [B0])\n",
        "    squeeze = tl.reshape(m, [B0])\n    n = n // 2\n",
    )
    assert _folded(moved)[0] == 0
    # A range whose bound is an atomic: each loop may run other trips.
    atomic = PAIR.replace(
        "tl.range(0, 1000, RB)", "tl.range(0, tl.atomic_add(n, 0), RB)"
    )
    assert _folded(atomic)[0] == 0
    # Both ranges read the loops' target, which the code before each loop
    # sets (in chunks of 256 the first loop runs four trips, the second
    # none) and the first loop leaves at its last trip.
    own = (
        PAIR.replace("tl.range(0, 1000, RB)", "tl.range(0, roffset_1, RB)")
        .replace("    m_acc = tl.full(", "    roffset_1 = 1000\n    m_acc = tl.full(")
        .replace("    s_acc = tl.full(", "    roffset_1 = 0\n    s_acc = tl.full(")
    )
    assert own.count("roffset_1 = ") == 2
    assert _folded(own)[0] == 0
