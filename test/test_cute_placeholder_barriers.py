"""Barriers placed beside placeholders whose expansion moves statements or not.

Threads that share a tile axis and race on a tensor get a CTA barrier
(``lane_loops/barriers.py``).  A lane nest holding a ``_helion_*``
placeholder that a later pass expands refused such a config, since the
expansion could move statements across the barrier.  Two placeholders move
none: a dropout's ``_helion_uniform_gt``, which ``lower_uniform_comparisons``
replaces where it stands, and a ``_helion_lane_reduce`` inside a device loop
of the nest, whose own lane loop ``split_lane_loop_reductions`` rewrites.
Beside them the barrier is placed.  A persistent nest's own lane reductions
move statements, but in an order the split keeps: a barrier their pair needs
defers past them (``_defer_past_lane_reduces``) and lands in the expanded
nest (``insert_deferred_barriers``).  Any other placeholder, such as a
resident sequence reduction's, keeps the refusal.  CPU code generation; the
``cuda`` tests run the kernels.
"""

from __future__ import annotations

import ast
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.ast_extension import statement_from_string
from helion._compiler.ast_read_writes import HELION_BLOCK_UNIFORM_ATTR
from helion._compiler.cute.access_regions import block_size_constants
from helion._compiler.cute.lane_loops import barriers
from helion._compiler.cute.lane_loops import nest_check
from helion._compiler.cute.lane_loops.barriers import HELION_BARRIER_BEFORE_ATTR
from helion._compiler.cute.lane_loops.barriers import LaterBarriersRefused
from helion._compiler.cute.lane_loops.barriers import _Block
from helion._compiler.cute.lane_loops.barriers import _defer_past_lane_reduces
from helion._compiler.cute.lane_loops.barriers import insert_deferred_barriers
from helion._compiler.cute.lane_loops.barriers import take_back_outer_barriers
from helion._compiler.cute.lane_loops.markers import _HELION_LANE_REDUCE_MARKER
from helion._compiler.cute.lane_loops.markers import HELION_BARRIER_ROUND_ATTR
from helion._compiler.cute.lane_loops.markers import _Round
from helion._compiler.cute.lane_loops.statements import HELION_LATER_ROOT_ATTR
from helion._compiler.cute.lane_loops.statements import LanePlacement
from helion._compiler.cute.lane_loops.statements import LaneScope
from helion._compiler.program_id import _ROOT_DISPATCH_TEST
from helion._compiler.program_id import PersistentPhase
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion._compiler.device_function import DeviceFunction

cutlass = pytest.importorskip("cutlass")

# Code-generation checks on CPU; the tests that run a kernel are ``cuda``.
pytestmark = pytest.mark.cpu_only

_HW, _C, _N = 64, 8, 4
_NHW = _N * _HW


@helion.kernel(backend="cute", static_shapes=True)
def _bn_train(
    x: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
    y: torch.Tensor,
) -> None:
    # A BatchNorm in training on an NCHW tensor read through one-channel
    # tiles: the statistics loop, the running statistics updated in place,
    # then the normalize loop.
    for tile_c in hl.tile(_C):
        acc = hl.zeros([tile_c], dtype=torch.float32)
        acc2 = hl.zeros([tile_c], dtype=torch.float32)
        for tile_r in hl.tile(_NHW):
            v = x[
                _HW * tile_c.index.reshape([tile_c, 1])
                + (_C * _HW) * (tile_r.index // _HW)
                + tile_r.index % _HW
            ].to(torch.float32)
            acc = acc + torch.sum(v, -1)
            acc2 = acc2 + torch.sum(v * v, -1)
        mean = acc / _NHW
        var = acc2 / _NHW - mean * mean
        rstd = torch.rsqrt(var + 1e-5)
        mean_out[tile_c] = mean
        rstd_out[tile_c] = rstd
        rm = running_mean[tile_c]
        rv = running_var[tile_c]
        running_mean[tile_c] = rm * 0.9 + mean * 0.1
        running_var[tile_c] = rv * 0.9 + var * (_NHW / (_NHW - 1)) * 0.1
        for tile_r in hl.tile(_NHW):
            index = (
                _HW * tile_c.index.reshape([tile_c, 1])
                + (_C * _HW) * (tile_r.index // _HW)
                + tile_r.index % _HW
            )
            v = x[index].to(torch.float32)
            out = (v - mean.reshape([tile_c, 1])) * rstd.reshape([tile_c, 1])
            out = out * weight[tile_c].reshape([tile_c, 1])
            y[index] = torch.relu(out + bias[tile_c].reshape([tile_c, 1])).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _bn_train_persistent(
    x: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
    y: torch.Tensor,
) -> None:
    # The same BatchNorm read as one block of the rdim per channel: the mean,
    # the squared deviations from it, the running statistics updated in place
    # and the normalized values, from the one block.  The lane loop holds the
    # reductions' placeholders itself.
    for tile_c in hl.tile(_C):
        rdim = hl.zeros([tile_c, 256]).size(1)  # _NHW, as a literal
        index = (
            _HW * tile_c.index.reshape([tile_c, 1])
            + (_C * _HW) * (hl.arange(rdim) // _HW)
            + hl.arange(rdim) % _HW
        )
        v = x[index].to(torch.float32)
        mean = torch.sum(v, -1) / _NHW
        d = v - mean.reshape([tile_c, 1])
        var = torch.sum(d * d, -1) / _NHW
        rstd = torch.rsqrt(var + 1e-5)
        mean_out[tile_c] = mean
        rstd_out[tile_c] = rstd
        rm = running_mean[tile_c]
        rv = running_var[tile_c]
        running_mean[tile_c] = rm * 0.9 + mean * 0.1
        running_var[tile_c] = rv * 0.9 + var * (_NHW / (_NHW - 1)) * 0.1
        out = d * rstd.reshape([tile_c, 1]) * weight[tile_c].reshape([tile_c, 1])
        y[index] = torch.relu(out + bias[tile_c].reshape([tile_c, 1])).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _row_then_flagged_read(
    x: torch.Tensor, y: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> None:
    # Every thread stores its lanes of a channel row; after the sum, a branch
    # every thread of the CTA takes alike (a flag nothing writes) reads an
    # element another thread stored.
    for tile_c in hl.tile(_C):
        v = x[tile_c, :].to(torch.float32)
        y[tile_c, :] = v * 2.0
        mean = torch.sum(v, -1) / _NHW
        head = hl.zeros([tile_c], dtype=torch.float32)
        if flags[tile_c.begin] > 0:
            head = y[tile_c, 5]
        out[tile_c] = mean + head


@helion.kernel(backend="cute", static_shapes=True)
def _row_read_then_written(
    x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    # Every thread reads its lanes of ``t`` before the sum, a statement the
    # sum does not need; after it, one thread writes an element of ``t``
    # another thread read.
    for tile_c in hl.tile(_C):
        v = x[tile_c, :].to(torch.float32)
        y[tile_c, :] = t[tile_c, :] * 2.0
        mean = torch.sum(v, -1) / _NHW
        out[tile_c] = mean
        t[tile_c, 5] = mean


_ROWS, _D = 64, 768


@helion.kernel(backend="cute", static_shapes=True, cute_rng_stream="word0")
def _dropout_layer_norm(
    seed: torch.Tensor,
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    keep: torch.Tensor,
    normed: torch.Tensor,
    out: torch.Tensor,
    out_bf16: torch.Tensor,
    rstd_out: torch.Tensor,
) -> None:
    # helion.inductor's dropout + residual + LayerNorm of a BERT layer.
    for tile_x in hl.tile(_ROWS):
        rdim = hl.zeros([tile_x, 768]).size(1)
        s = seed[()]
        v = x[tile_x, :].to(torch.float32)
        r = residual[tile_x, :]
        w = weight[:]
        b = bias[:]
        offsets = (hl.arange(rdim) + 768 * tile_x.index.reshape([tile_x, 1])).to(
            torch.int32
        )
        u = hl.rand([], seed=s, offsets=offsets.to(torch.int64) & 0xFFFFFFFF)
        k = u > 0.10009765625
        keep[tile_x, :] = k
        h = k.to(torch.float32) * v
        h = h * 1.1111111111111112
        h = h + r
        mean = (torch.sum(h, -1) / 768.0).reshape([tile_x, 1])
        c = h - mean
        var = torch.sum(c * c, -1) / 768.0
        rstd = torch.rsqrt(var + 1e-07)
        n = c * rstd.reshape([tile_x, 1])
        normed[tile_x, :] = n
        o = n * w + b
        out[tile_x, :] = o
        out_bf16[tile_x, :] = o.to(torch.bfloat16)
        rstd_out[tile_x] = rstd * 0.0006510416666666666


_GROUPS, _GROUP = 40, 90


@helion.kernel(backend="cute", static_shapes=True)
def _normalized_rows_behind_a_pad(x: torch.Tensor, out: torch.Tensor) -> None:
    # helion.inductor's F.pad(y.view(-1, 40, 90), (0, 6)), y a row of x over its RMS.
    for tile_x in hl.tile(x.size(0)):
        rdim = x[tile_x, :].size(1)
        v = x[tile_x, :]
        rms = torch.rsqrt(torch.sum(v * v, -1) / 3600.0 + 1e-05)
        e = hl.arange(rdim)
        row = 3840 * tile_x.index.reshape([tile_x, 1])
        out[96 * (e // 90) + row + e % 90] = v * rms.reshape([tile_x, 1])


_MIRROR_ROWS, _MIRROR_D = 32, 64


@helion.kernel(backend="cute", static_shapes=True, cute_rng_stream="word0")
def _mirrored_dropout(seed: torch.Tensor, x: torch.Tensor, keep: torch.Tensor) -> None:
    # Every row reversed in place, with a dropout: a thread reads the element
    # another thread of its row writes.
    for tile_r, tile_c in hl.tile([_MIRROR_ROWS, _MIRROR_D]):
        rows = tile_r.index.reshape([tile_r, 1])
        columns = tile_c.index.reshape([1, tile_c])
        offsets = (_MIRROR_D * rows + columns).to(torch.int64)
        kept = hl.rand([], seed=seed[()], offsets=offsets) > 0.25
        mirrored = x[tile_r, _MIRROR_D - 1 - tile_c.index]
        x[tile_r, tile_c] = torch.where(kept, mirrored, 0.0)
        keep[tile_r, tile_c] = kept


@pytest.fixture
def cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


def _bn_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    x = torch.randn(_N * _C * _HW, device=device).to(torch.bfloat16)
    channel = [torch.randn(_C, device=device) for _ in range(4)]
    channel[1] = channel[1].abs() + 0.5
    empty = [torch.empty(_C, device=device) for _ in range(2)]
    return (x, *channel, *empty, torch.empty_like(x))


def _dropout_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    shape = (_ROWS, _D)
    return (
        torch.tensor(7, dtype=torch.int64, device=device),
        torch.randn(shape, device=device).to(torch.bfloat16),
        torch.randn(shape, device=device),
        torch.randn(_D, device=device),
        torch.randn(_D, device=device),
        torch.empty(shape, dtype=torch.bool, device=device),
        torch.empty(shape, device=device),
        torch.empty(shape, device=device),
        torch.empty(shape, dtype=torch.bfloat16, device=device),
        torch.empty(_ROWS, device=device),
    )


def _mirror_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    shape = (_MIRROR_ROWS, _MIRROR_D)
    return (
        torch.tensor(7, dtype=torch.int64, device=device),
        torch.randn(shape, device=device),
        torch.empty(shape, dtype=torch.bool, device=device),
    )


# 64 threads share each channel of the BatchNorm's tile; the LayerNorm's 16
# threads along the row share it, as the 64 threads of a mirrored row do,
# each with two rows as lanes.
_BN_CONFIG = {"block_sizes": [2, 256, 64], "num_threads": [0, 1, 64]}
_DROPOUT_CONFIG = {
    "block_sizes": [4],
    "num_threads": [2, 16],
    "reduction_loops": [1024],
    "cute_vector_widths": [8, 4],
}
_MIRROR_CONFIG = {"block_sizes": [4, 64], "num_threads": [2, 64]}


def _code(kernel: helion.Kernel, args: tuple[object, ...], config: dict) -> str:
    bound = cpu_bind(kernel, args)
    normalized = bound.config_spec.normalized_config(helion.Config.from_dict(config))
    with patch(
        "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
        return_value=232448,
    ):
        code = bound.to_code(normalized)
    return code[code.index("@cute.kernel") :]


def test_running_statistics_written_after_a_reduction_loop_wait_at_a_barrier(
    cpu_only: None,
) -> None:
    """The statistics loop holds the reduction's placeholder; the running
    statistics' loads and stores sit after it, in the nest's own lists,
    which the reduction split leaves as they are."""
    kernel = _code(_bn_train, _bn_args(), _BN_CONFIG)
    load = kernel.index("running_mean.layout.stride[0])).load()")
    barrier = kernel.index("cute.arch.sync_threads()", load)
    store = kernel.index("running_mean.layout.stride[0])).store(", load)
    assert load < barrier < store, kernel


# 64 threads share each channel of the persistent BatchNorm's one block.
_BN_PERSISTENT_CONFIG = {"block_sizes": [1], "num_threads": [1, 64]}


def test_running_statistics_of_a_persistent_block_wait_at_a_deferred_barrier(
    cpu_only: None,
) -> None:
    """The lane loop holds the reductions' placeholders, so the reduction
    split rewrites the loop the barrier would sit in: the barrier goes before
    the in-place stores once the nest is expanded, after the reductions and
    the running statistics' loads (insert_deferred_barriers)."""
    kernel = _code(_bn_train_persistent, _bn_args(), _BN_PERSISTENT_CONFIG)
    assert "_helion_lane_reduce" not in kernel
    load = kernel.index("running_mean.layout.stride[0])).load()")
    barrier = kernel.index("cute.arch.sync_threads()", load)
    store = kernel.index("running_mean.layout.stride[0])).store(", load)
    assert load < barrier < store, kernel
    # The running variance's store shares the barrier.
    assert kernel.count("cute.arch.sync_threads()") == 1, kernel


def _row_args() -> tuple[torch.Tensor, ...]:
    return (
        torch.randn(_C, _NHW).to(torch.bfloat16),
        torch.randn(_C, _NHW),
        torch.empty(_C, _NHW),
        torch.empty(_C),
    )


def test_a_uniform_branch_after_the_reductions_waits_at_a_barrier_before_it(
    cpu_only: None,
) -> None:
    """The branch reading another thread's element is marked as a whole: the
    barrier goes before it, after the consume pass's stores."""
    x, _t, y, out = _row_args()
    kernel = _code(
        _row_then_flagged_read, (x, y, torch.ones(_C), out), _BN_PERSISTENT_CONFIG
    )
    store = kernel.index("y.layout.stride[1])).store(")
    barrier = kernel.index("cute.arch.sync_threads()", store)
    load = kernel.index("y.layout.stride[1])).load()", store)
    branch = kernel.rindex("\n    if ", 0, load)
    assert store < barrier < branch < load, kernel
    assert kernel.count("cute.arch.sync_threads()") == 1, kernel


def test_a_lane_dependent_read_before_the_reductions_precedes_the_barrier(
    cpu_only: None,
) -> None:
    """The read the sum does not need runs in the consume pass, after the
    reductions; the write of its tensor moves after that pass
    (``_lane_invariant_tail_after_consume``) and waits there."""
    kernel = _code(_row_read_then_written, _row_args(), _BN_PERSISTENT_CONFIG)
    load = kernel.index("t.layout.stride[1])).load()")
    barrier = kernel.index("cute.arch.sync_threads()", load)
    store = kernel.index("t.layout.stride[1])).store(", load)
    assert load < barrier < store, kernel
    assert kernel.count("cute.arch.sync_threads()") == 1, kernel


def test_a_marked_compound_statement_waits_at_a_barrier_before_it() -> None:
    """A device loop or a CTA-uniform branch marked as a whole: a barrier
    before it orders every access inside it."""
    body = [
        statement_from_string(line)
        for line in (
            "value = (ptr.iterator + 0).load()",
            "if cta_flag:\n    value = (ptr.iterator + 1).load()",
            "for i in range(4):\n    (ptr.iterator + i).store(value)",
        )
    ]
    setattr(body[1], HELION_BLOCK_UNIFORM_ATTR, True)
    for node in body[1:]:
        setattr(node, HELION_BARRIER_BEFORE_ATTR, True)
    heads = [
        ast.unparse(node).partition("\n")[0] for node in insert_deferred_barriers(body)
    ]
    assert heads == [
        "value = (ptr.iterator + 0).load()",
        "cute.arch.sync_threads()",
        "if cta_flag:",
        "cute.arch.sync_threads()",
        "for i in range(4):",
    ]
    # Marks below a marked device loop in a CTA-uniform branch: the branch's
    # body is visited, so each mark gets its own barrier, the loop's before
    # it and the load's after the store it follows.
    loop_source = (
        "if cta_flag:\n"
        "    for i in range(2):\n"
        "        (ptr.iterator + i).store(value)\n"
        "        value = (ptr.iterator + i).load()"
    )
    branch = statement_from_string(loop_source)
    assert isinstance(branch, ast.If) and isinstance(branch.body[0], ast.For)
    setattr(branch, HELION_BLOCK_UNIFORM_ATTR, True)
    for node in (branch.body[0], branch.body[0].body[1]):
        setattr(node, HELION_BARRIER_BEFORE_ATTR, True)
    (visited,) = insert_deferred_barriers([branch])
    assert ast.unparse(visited) == (
        "if cta_flag:\n"
        "    cute.arch.sync_threads()\n"
        "    for i in range(2):\n"
        "        (ptr.iterator + i).store(value)\n"
        "        cute.arch.sync_threads()\n"
        "        value = (ptr.iterator + i).load()"
    )
    # The same under a branch a thread may skip has no place for them: a
    # guard holds marked statements with no mark below them and no loop,
    # beside register arithmetic only (an owner guard holds its store).
    branch = statement_from_string(loop_source.replace("cta_flag", "thread_flag"))
    assert isinstance(branch, ast.If) and isinstance(branch.body[0], ast.For)
    for node in (branch.body[0], branch.body[0].body[1]):
        setattr(node, HELION_BARRIER_BEFORE_ATTR, True)
    with pytest.raises(helion.exc.BackendUnsupported, match="_helion_lane_reduce"):
        insert_deferred_barriers([branch])
    guard = statement_from_string(
        "if thread_flag:\n    scale = value * 2\n    (ptr.iterator + 0).store(scale)"
    )
    assert isinstance(guard, ast.If)
    setattr(guard.body[1], HELION_BARRIER_BEFORE_ATTR, True)
    heads = [
        ast.unparse(node).partition("\n")[0]
        for node in insert_deferred_barriers([guard])
    ]
    assert heads == ["cute.arch.sync_threads()", "if thread_flag:"]
    guard.body.insert(0, statement_from_string("value = (ptr.iterator + 1).load()"))
    with pytest.raises(helion.exc.BackendUnsupported, match="_helion_lane_reduce"):
        insert_deferred_barriers([guard])


def test_the_older_rules_keep_their_barrier_behind_one_of_the_newer_rules() -> None:
    """``a`` needs a barrier by the newer rules alone, and ``b`` by the older ones: the
    one ahead of the store to ``a`` would do for both, but ``a`` and ``b`` may be one
    tensor."""
    first, second = (
        statement_from_string(f"({tensor}.iterator + 0).store(total)")
        for tensor in "ab"
    )
    for node in (first, second):
        setattr(node, HELION_BARRIER_BEFORE_ATTR, True)
    texts = [ast.unparse(node) for node in insert_deferred_barriers([first, second])]
    sync = "cute.arch.sync_threads()"
    assert texts == [sync, ast.unparse(first), ast.unparse(second)]
    setattr(first, HELION_BARRIER_ROUND_ATTR, 1)
    texts = [ast.unparse(node) for node in insert_deferred_barriers([first, second])]
    assert texts == [sync, ast.unparse(first), sync, ast.unparse(second)]


@pytest.mark.parametrize(
    ("placed", "marked", "barriers"),
    [(0, 0, 1), (1, 0, 1), (2, 0, 2), (2, 1, 2), (2, 2, 1), (3, 0, 2), (3, 2, 2)],
)
def test_a_barrier_for_a_later_axis_does_for_no_other_statement(
    placed: int, marked: int, barriers: int
) -> None:
    """A barrier stands ahead of a statement that needs one.  If it is there for an axis
    that a later root loop claims (round 2), and the statement needs one without that
    axis too (rounds 0 and 1), the statement gets its own.  So it does behind one for the
    outer dim of a tile (round 3)."""
    sync = statement_from_string("cute.arch.sync_threads()")
    store = statement_from_string("(a.iterator + 0).store(total)")
    setattr(sync, HELION_BARRIER_ROUND_ATTR, placed)
    setattr(store, HELION_BARRIER_ROUND_ATTR, marked)
    setattr(store, HELION_BARRIER_BEFORE_ATTR, True)
    texts = [ast.unparse(node) for node in insert_deferred_barriers([sync, store])]
    assert texts == [ast.unparse(sync)] * barriers + [ast.unparse(store)]


def _two_root_loops(
    where: str, *, second_in_a_branch: bool = False, asked: int = 2
) -> list[ast.stmt]:
    """A store in each of two root loops waits for a barrier that round ``asked`` wants,
    the second one in a branch that some threads skip or in none.  The loops stand one
    behind the other, or as the two sides of a root selector, alone or in the loop of a
    phase, as ``ForEachProgramID`` makes them: all threads of a block take one side."""
    loops: list[list[ast.stmt]] = []
    for root, tensor in enumerate("ab"):
        store = statement_from_string(f"({tensor}.iterator + 0).store(total)")
        setattr(store, HELION_BARRIER_BEFORE_ATTR, True)
        setattr(store, HELION_BARRIER_ROUND_ATTR, asked)
        setattr(store, HELION_LATER_ROOT_ATTR, root)
        loops.append([store])
    if second_in_a_branch:
        branch = cast("ast.If", ast.parse("if v > 0:\n    c = load()").body[0])
        branch.body.extend(loops[1])
        loops[1] = [branch]
    if where == "one behind the other":
        return [*loops[0], *loops[1]]
    selector = cast("ast.If", ast.parse("if pid_shared < 4:\n    pass").body[0])
    selector.body, selector.orelse = loops
    setattr(selector, _ROOT_DISPATCH_TEST, ast.dump(selector.test))
    if where == "a root selector":
        return [selector]
    text = "for pid in range(0, 8, 1):\n    if pid >= 0 and pid < 8:\n        pass"
    phase = cast("ast.For", ast.parse(text).body[0])
    start = statement_from_string("pid_shared = pid")
    cast("ast.If", phase.body[0]).body = [start, selector]
    PersistentPhase.mark(phase, "0", "8", [], start)
    return [phase]


_PLACES = ("one behind the other", "a root selector", "a root selector in a phase")


@pytest.mark.parametrize("where", _PLACES)
def test_a_barrier_without_a_place_is_refused_for_its_own_root_loop(where: str) -> None:
    """In the second root loop the barrier would stand in a branch that some threads
    skip.  The first one can keep its own."""
    with pytest.raises(LaterBarriersRefused) as refusal:
        insert_deferred_barriers(_two_root_loops(where, second_in_a_branch=True))
    assert refusal.value.roots == {1}


def test_the_refusal_passes_over_a_barrier_of_the_same_round() -> None:
    """It stands in the branch already, and names no root loop."""
    first, branch = _two_root_loops(_PLACES[0], second_in_a_branch=True)
    sync = statement_from_string("cute.arch.sync_threads()")
    setattr(sync, HELION_BARRIER_ROUND_ATTR, 2)
    cast("ast.If", branch).body.insert(0, sync)
    with pytest.raises(LaterBarriersRefused) as refusal:
        insert_deferred_barriers([first, branch])
    assert refusal.value.roots == {1}


@pytest.mark.parametrize("where", _PLACES)
def test_a_barrier_for_an_outer_dim_without_a_place_is_left_out(where: str) -> None:
    """The kernel compiled without the round for the outer dims of a tile (round 3).  The
    first root loop still gets its barrier."""
    body = _two_root_loops(where, second_in_a_branch=True, asked=3)
    code = "\n".join(map(ast.unparse, insert_deferred_barriers(body)))
    lines = [line.strip() for line in code.splitlines()]
    assert lines.count("cute.arch.sync_threads()") == 1, code
    assert lines[lines.index("(a.iterator + 0).store(total)") - 1] == (
        "cute.arch.sync_threads()"
    )


@pytest.mark.parametrize("where", _PLACES[1:])
def test_a_barrier_for_a_later_axis_stands_in_its_root_loop(where: str) -> None:
    code = "\n".join(map(ast.unparse, insert_deferred_barriers(_two_root_loops(where))))
    lines = [line.strip() for line in code.splitlines()]
    for tensor in "ab":
        store = lines.index(f"({tensor}.iterator + 0).store(total)")
        assert lines[store - 1] == "cute.arch.sync_threads()", code


@pytest.mark.parametrize("where", _PLACES[1:])
def test_a_barrier_of_an_older_round_is_refused_below_a_root_selector(
    where: str,
) -> None:
    with pytest.raises(helion.exc.BackendUnsupported):
        insert_deferred_barriers(_two_root_loops(where, asked=0))


@pytest.mark.parametrize("reduces", [False, True])
def test_a_long_branch_is_searched_for_a_reduction_once(reduces: bool) -> None:
    """Each of its statements asks whether the branch that ends a nest has a lane
    reduction in it. A walk through the branch each time made a bind take minutes."""
    lines = [f"v_{i} = u_{i} + 1" for i in range(50)]
    if reduces:
        reduction = (
            f"{_HELION_LANE_REDUCE_MARKER}(v_0, 'sum', 0.0, threads_in_group=32)"
        )
        lines.append(f"total = {reduction}")
    branch = statement_from_string("if flag:\n" + "\n".join(f"    {s}" for s in lines))
    assert isinstance(branch, ast.If)
    leaves: list[barriers._Leaf] = []
    barriers._leaves([branch], {}, {}, (), [], leaves, divergent=False)
    find = barriers._find_lane_reduce_call
    with patch.object(barriers, "_find_lane_reduce_call", wraps=find) as search:
        found = [barriers._split_statement(leaf) for leaf in leaves]
    assert len(leaves) == len(lines)
    assert found == (branch.body if reduces else [branch] * len(lines))
    assert search.call_count == 1


def test_a_pair_from_a_deferred_statement_keeps_the_refusal() -> None:
    """Every thread reads an element after the reductions and its owner then
    overwrites it: the barrier before the read would serve the overwrite
    too, so the deferral refuses.  Where both pairs start before the
    reductions, one barrier orders both."""
    lines = (
        "load_0 = (t.iterator + indices_0).load()",
        "s = _helion_lane_reduce(v, 'sum', 0.0, threads_in_group=32)",
        "head = (t.iterator + indices_0).load()",
        "(t.iterator + indices_0).store(s)",
    )
    for requests, defers in (([(0, 2), (2, 3)], False), ([(0, 2), (0, 3)], True)):
        body = [statement_from_string(line) for line in lines]
        block = _Block(divergent=False, items=list(body), requests=requests)
        assert block.items is not None
        placement = LanePlacement("synthetic_lane_1", block.items)
        scope = LaneScope("synthetic_lane_1", frozenset())
        assert (
            _defer_past_lane_reduces(
                [placement], [scope], [block], {_HELION_LANE_REDUCE_MARKER}, {}
            )
            is defers
        )
        marked = [getattr(node, HELION_BARRIER_BEFORE_ATTR, False) for node in body]
        assert marked == [False, False, defers, defers]


@pytest.mark.parametrize(
    ("asked", "placed"), [(_Round.NEWER, False), (_Round.OUTER, True)]
)
def test_the_last_round_defers_two_pairs_that_share_a_statement(
    asked: _Round, placed: bool
) -> None:
    """The first store has a mark from an earlier round, which has found no race between it
    and the next one.  The barrier ahead of it does not order these two, so the last round
    adds a second one.  The older rounds refuse the kernel."""
    lines = (
        "load_0 = (t.iterator + indices_0).load()",
        "load_1 = (u.iterator + indices_0).load()",
        "s = _helion_lane_reduce(v, 'sum', 0.0, threads_in_group=32)",
        "(t.iterator + indices_0).store(s)",
        "(t.iterator + indices_1).store(9)",
        "(u.iterator + indices_0).store(s)",
    )
    body = [statement_from_string(line) for line in lines]
    setattr(body[3], HELION_BARRIER_BEFORE_ATTR, True)
    block = _Block(divergent=False, items=list(body), requests=[(3, 4), (1, 5)])
    assert block.items is not None
    found = _defer_past_lane_reduces(
        [LanePlacement("synthetic_lane_1", block.items)],
        [LaneScope("synthetic_lane_1", frozenset())],
        [block],
        {_HELION_LANE_REDUCE_MARKER},
        {},
        asked,
    )
    assert found is placed
    marked = [getattr(node, HELION_BARRIER_BEFORE_ATTR, False) for node in body]
    assert marked == [False, False, False, True, placed, placed]
    code = [ast.unparse(node) for node in insert_deferred_barriers(body)]
    barrier = "cute.arch.sync_threads()"
    own = [barrier] if placed else []
    assert code == [*lines[:3], barrier, lines[3], *own, lines[4], lines[5]]


def test_what_the_last_round_marks_can_be_taken_back() -> None:
    """Both stores have a mark from one earlier round, whose pairs share a barrier.  The last
    round wants one between them, too, as above."""
    lines = (
        "load = (t.iterator + indices_0).load()",
        "s = _helion_lane_reduce(v, 'sum', 0.0, threads_in_group=32)",
        "(t.iterator + indices_0).store(s)",
        "(t.iterator + indices_1).store(9)",
    )
    body = [statement_from_string(line) for line in lines]
    for node in body[2:]:
        setattr(node, HELION_BARRIER_BEFORE_ATTR, True)
        setattr(node, HELION_BARRIER_ROUND_ATTR, _Round.NEWER)
    block = _Block(divergent=False, items=list(body), requests=[(2, 3)])
    assert block.items is not None
    assert _defer_past_lane_reduces(
        [LanePlacement("synthetic_lane_1", block.items)],
        [LaneScope("synthetic_lane_1", frozenset())],
        [block],
        {_HELION_LANE_REDUCE_MARKER},
        {},
        _Round.OUTER,
    )
    take_back_outer_barriers(body)
    code = [ast.unparse(node) for node in insert_deferred_barriers(body)]
    assert code == [*lines[:2], "cute.arch.sync_threads()", *lines[2:]]


@pytest.mark.parametrize(
    ("start", "defers"), [("0", True), ("synthetic_lane_1", False)]
)
def test_a_store_that_the_split_runs_per_lane_is_not_deferred(
    start: str, defers: bool
) -> None:
    """The loop leaves its last ``j_1`` in ``j``, so the store at ``j`` runs once per
    lane where the loop starts at the lane: a barrier ahead of it would be in the lane
    loop."""
    lines = (
        "load_0 = (t.iterator + indices_0).load()",
        "j = 0",
        f"for tile_offset_2 in range(0, 1, 1):\n    j_1 = j + {start}",
        "s = _helion_lane_reduce(v, 'sum', 0.0, threads_in_group=32)",
        "(t.iterator + j).store(s)",
    )
    body = [statement_from_string(line) for line in lines]
    block = _Block(divergent=False, items=list(body), requests=[(0, 4)])
    assert block.items is not None
    placement = LanePlacement("synthetic_lane_1", block.items)
    scope = LaneScope("synthetic_lane_1", frozenset())
    markers = {_HELION_LANE_REDUCE_MARKER}
    assert (
        _defer_past_lane_reduces([placement], [scope], [block], markers, {"j_1": "j"})
        is defers
    )
    assert getattr(body[-1], HELION_BARRIER_BEFORE_ATTR, False) is defers


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reversed_columns_beside_a_sum(x: torch.Tensor, y: torch.Tensor) -> None:
    for r, c in hl.tile([y.size(0), 64]):
        total = x[r, c].sum(-1)
        y[r.index[:, None], (63 - c.index)[None, :]] = 1.0
        y[r, c] = total[:, None].expand(r, c)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _load_of_another_column_beside_a_sum(x: torch.Tensor, y: torch.Tensor) -> None:
    for r, c in hl.tile([y.size(0), 64]):
        total = x[r, c].sum(-1)
        y[r, c] = 2.0
        near = y[r.index[:, None], (63 - c.index)[None, :]]
        y[r, c] = near + total[:, None]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _own_columns_beside_a_sum(x: torch.Tensor, y: torch.Tensor) -> None:
    for r, c in hl.tile([y.size(0), 64]):
        total = x[r, c].sum(-1)
        y[r, c] = x[r, c]
        y[r, c] = y[r, c] / total[:, None]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gather_from_the_columns_beside_a_sum(x: torch.Tensor, y: torch.Tensor) -> None:
    for r, c in hl.tile([y.size(0), 64]):
        picked = torch.gather(y[r, c], -1, x[r, c].to(torch.int64))
        y[r, c] = picked / picked.sum(-1)[:, None]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gather_from_another_tensor_beside_a_sum(x: torch.Tensor, y: torch.Tensor) -> None:
    for r, c in hl.tile([y.size(0), 64]):
        picked = torch.gather(x[r, c], -1, x[r, c].to(torch.int64))
        y[r, c] = picked / picked.sum(-1)[:, None]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _load_in_a_branch_beside_a_sum(x: torch.Tensor, y: torch.Tensor) -> None:
    for r, c in hl.tile([y.size(0), 64]):
        total = x[r, c].sum(-1)
        near = y[r, c]
        if x[0, 0] > 0:
            near = y[r.index[:, None], (63 - c.index)[None, :]]
        y[r, c] = near + total[:, None]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_on_the_other_side_of_a_branch(x: torch.Tensor, y: torch.Tensor) -> None:
    for r, c in hl.tile([y.size(0), 64]):
        near = y[r.index[:, None], (63 - c.index)[None, :]]
        if x[0, 0] > 0:
            y[r, 0] = near.sum(-1)
        else:
            y[r, c] = near


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_of_a_value_that_the_other_side_rebinds(
    x: torch.Tensor, y: torch.Tensor
) -> None:
    for r, c in hl.tile([y.size(0), 64]):
        near = y[r.index[:, None], (63 - c.index)[None, :]]
        v = x[r, c]
        if r.begin == 0:
            v = near + 1.0
            x[r, c] = v
        else:
            y[r, c] = near + v.sum(-1)[:, None]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gather_for_a_sum_alone(x: torch.Tensor, y: torch.Tensor) -> None:
    for r, c in hl.tile([y.size(0), 64]):
        picked = torch.gather(y[r, c], -1, x[r, c].to(torch.int64))
        y[r, c] = picked.sum(-1)[:, None].expand(r, c)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stores_on_both_sides_of_a_branch(x: torch.Tensor, y: torch.Tensor) -> None:
    for r, c in hl.tile([y.size(0), 64]):
        if x[0, 0] > 0:
            y[r, c] = x[r, c] + x[r, c].sum(-1)[:, None]
        else:
            y[r.index[:, None], (63 - c.index)[None, :]] = x[r, c]


@pytest.mark.parametrize(
    ("kernel", "accepted"),
    [
        (_reversed_columns_beside_a_sum, False),
        (_load_of_another_column_beside_a_sum, False),
        (_own_columns_beside_a_sum, True),
        (_gather_from_the_columns_beside_a_sum, False),
        (_gather_for_a_sum_alone, False),
        (_gather_from_another_tensor_beside_a_sum, True),
        (_load_in_a_branch_beside_a_sum, False),
        # The loads of all lanes run ahead of the sum, but not on the other side.
        (_sum_on_the_other_side_of_a_branch, False),
        (_sum_of_a_value_that_the_other_side_rebinds, False),
        (_stores_on_both_sides_of_a_branch, True),
    ],
)
def test_the_lanes_beside_a_reduction_run_in_order(
    cpu_only: None, kernel: helion.Kernel, accepted: bool
) -> None:
    # One thread has all columns.  Behind the sum it runs all statements for a column
    # before it goes to the next one.  Each of the ten kernels is another way in which
    # the split places a statement.  Only their code is generated.
    args = (torch.empty(4, 64), torch.empty(4, 64))
    config = {
        "block_sizes": [1, 64],
        "num_threads": [1, 1],
        "cute_vector_widths": [1, 1],
    }
    if accepted:
        _code(kernel, args, config)
        return
    with pytest.raises(helion.exc.BackendUnsupported, match="across the lanes"):
        _code(kernel, args, config)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mirrored_parts_beside_a_sum_of_sums(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for row, col, part in hl.tile(x.shape[:3], block_size=[32, 32, 8]):
        inner = x[row, col, part, :].sum(-1)
        out[row, col] = inner.sum(-1)
        y[row, col, part] = 1.0
        rows, cols = row.index[:, None, None], col.index[None, :, None]
        y[rows, cols, (6 - part.index)[None, None, :]] = inner


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _own_parts_beside_a_sum_of_sums(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for row, col, part in hl.tile(x.shape[:3], block_size=[32, 32, 8]):
        inner = x[row, col, part, :].sum(-1)
        out[row, col] = inner.sum(-1)
        y[row, col, part] = 1.0
        y[row, col, part] = inner


@pytest.mark.parametrize(
    ("kernel", "accepted"),
    [
        (_mirrored_parts_beside_a_sum_of_sums, False),
        (_own_parts_beside_a_sum_of_sums, True),
    ],
)
def test_the_lanes_beside_a_sum_of_sums_run_in_order(
    cpu_only: None, kernel: helion.Kernel, accepted: bool
) -> None:
    """The seven parts and the last axis get a lane loop each.  The inner sum leaves
    the stores in the loop of the parts, which runs both for a part before it goes to
    the next one."""
    args = (torch.empty(33, 24, 7, 4), torch.empty(33, 24, 7), torch.empty(33, 24))
    if accepted:
        _code(kernel, args, {})
        return
    with pytest.raises(helion.exc.BackendUnsupported, match="across the lanes"):
        _code(kernel, args, {})


def test_a_dropout_comparison_leaves_the_barrier_in_place(cpu_only: None) -> None:
    """A thread reads the element another thread of its row overwrites: the
    barrier stands between the load and the store, in the lane loop of the
    comparison the placeholder became."""
    kernel = _code(_mirrored_dropout, _mirror_args(), _MIRROR_CONFIG)
    lanes = kernel.index("for lane_0 in range(2)")
    compared = kernel.index("_helion_uniform_first) < _helion_uniform_span", lanes)
    load = kernel.index("x.iterator", lanes)
    barrier = kernel.index("cute.arch.sync_threads()", lanes)
    store = kernel.index("x.layout.stride[1])).store(", lanes)
    assert load < barrier < store, kernel
    assert compared < store, kernel
    assert kernel.count("cute.arch.sync_threads()") == 1, kernel
    assert "_helion_uniform_gt" not in kernel


def test_the_mask_of_a_dropped_out_row_needs_no_barrier(cpu_only: None) -> None:
    """8 vector lanes, 16 threads and 8 lanes of a 1024 element chunk are the
    digits of the column, so one thread writes each element of the mask."""
    kernel = _code(_dropout_layer_norm, _dropout_args(), _DROPOUT_CONFIG)
    assert "keep.layout.stride[1])).store(" in kernel
    assert "cute.arch.sync_threads()" not in kernel, kernel
    assert "_helion_uniform_gt" not in kernel


def _pad_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    return (
        torch.randn(_ROWS, _GROUPS * _GROUP, device=device),
        torch.zeros(_ROWS * _GROUPS * (_GROUP + 6), device=device),
    )


def _pad_config(packet: int) -> dict:
    return {
        "block_sizes": [1],
        "num_threads": [1, 16],
        "reduction_loops": [256],
        "cute_vector_widths": [packet, 1],
    }


@pytest.mark.parametrize("packet", [1, 2, 4])
def test_a_row_stored_behind_a_pad_needs_no_barrier(
    cpu_only: None, packet: int
) -> None:
    """The element ``e // 90, e % 90`` of the row is one thread's: 2 vector lanes, 16
    threads and 8 lanes are the digits of ``e`` in a chunk of 256."""
    kernel = _code(_normalized_rows_behind_a_pad, _pad_args(), _pad_config(packet))
    assert "// 90" in kernel, kernel
    assert "cute.arch.sync_threads()" not in kernel, kernel


@helion.kernel(backend="cute", static_shapes=True)
def _digits_updated_in_place(x: torch.Tensor, y: torch.Tensor) -> None:
    for tile in hl.tile(y.size(0)):
        e = tile.index
        at = 64 * (e // 35) + 8 * (e // 7 % 5) + e % 7
        x[at] = x[at] + 1.0


@helion.kernel(backend="cute", static_shapes=True)
def _planes_updated_in_place(x: torch.Tensor, y: torch.Tensor) -> None:
    for tile_x, tile_y in hl.tile([y.size(0), x.size(0) // y.size(0)]):
        at = tile_x.index[:, None] * 64 + tile_y.index[None, :]
        x[at] = x[at] + 1.0


@helion.kernel(backend="cute", static_shapes=True)
def _two_tensors_updated_in_place(x: torch.Tensor, y: torch.Tensor) -> None:
    for tile_x in hl.tile(x.size(0)):
        x[tile_x] = x[tile_x] + 1.0
    for tile_y in hl.tile(y.size(0)):
        y[tile_y] = y[tile_y] + 1.0


@pytest.mark.parametrize(
    ("kernel", "rows", "static", "config", "grid"),
    [
        # 3,500 elements in tiles of 256.
        (
            _digits_updated_in_place,
            3500,
            True,
            {"block_sizes": [256], "num_threads": [64]},
            {0: 14},
        ),
        (
            _digits_updated_in_place,
            3500,
            False,
            {"block_sizes": [256], "num_threads": [64]},
            {},
        ),
        # 100 rows of 64 in tiles of 4 x 32.
        (
            _planes_updated_in_place,
            100,
            True,
            {"block_sizes": [4, 32], "num_threads": [4, 16], "pid_type": "flat"},
            {0: 50},
        ),
        (
            _planes_updated_in_place,
            100,
            True,
            {"block_sizes": [4, 32], "num_threads": [4, 16], "pid_type": "xyz"},
            {0: 25, 1: 2},
        ),
        # Each block finds its loop from its index.
        (_two_tensors_updated_in_place, 3500, True, {"block_sizes": [256, 256]}, {}),
    ],
)
def test_the_blocks_of_the_launch_bound_the_index_of_a_block(
    cpu_only: None,
    kernel: helion.Kernel,
    rows: int,
    static: bool,
    config: dict,
    grid: dict[int, int],
) -> None:
    """The digits of a tile's index name one element where the index stays in 32 bits,
    which takes the number of blocks."""
    launched = []

    def launch_grid() -> dict[int, int]:
        launched.append(blocks := found())
        return blocks

    found = nest_check.launch_grid
    kernel = helion.kernel(kernel.fn, backend="cute", static_shapes=static)
    args = (torch.empty(6400), torch.empty(rows))
    with patch.object(nest_check, "launch_grid", launch_grid):
        if static:
            assert "sync_threads()" not in _code(kernel, args, config)
        else:
            with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
                _code(kernel, args, config)
    assert launched and all(blocks == grid for blocks in launched), launched


@helion.kernel(backend="cute", static_shapes=True)
def _digits_updated_beside_an_arange(x: torch.Tensor, y: torch.Tensor) -> None:
    for tile in hl.tile(y.size(0)):
        e = tile.index
        at = 64 * (e // 35) + 8 * (e // 7 % 5) + e % 7
        for column in hl.tile(x.size(1), block_size=1):
            x[at, column] = x[at, column] + 1.0
        columns = hl.arange(8)
        y[tile, columns] = y[tile, columns] + 1.0


def test_the_round_for_a_later_axis_knows_the_blocks_too(cpu_only: None) -> None:
    """Eight threads along the axis of ``columns`` update one element of ``x``.  Codegen
    learns of that axis behind the update and places the barrier for them in a round of
    its own (``idle_threads.py``), here in a kernel of one root loop.  The threads along
    an axis do not change how many blocks there are."""
    place, rounds = nest_check.add_thread_barriers, []

    def add_thread_barriers(*args: object, **facts: object) -> None:
        rounds.append((facts["later_root"], facts["grid"]))
        place(*args, **facts)

    args = (torch.empty(6400, 4), torch.empty(3500, 8))
    config = {"block_sizes": [256], "num_threads": [64]}
    with patch.object(nest_check, "add_thread_barriers", add_thread_barriers):
        kernel = _code(_digits_updated_beside_an_arange, args, config)
    assert {root for root, _ in rounds} == {None, 0}, rounds
    assert all(grid == {0: 14} for _, grid in rounds), rounds
    load, store = kernel.index("(x.iterator"), kernel.index(").store(")
    assert "cute.arch.sync_threads()" in kernel[load:store], kernel


@helion.kernel(backend="cute", static_shapes=True)
def _doubled_in_place(x: torch.Tensor) -> None:
    for i, j in hl.tile(x.shape):
        x[i, j] = x[i, j] * 2


def _flat_config(blocks: tuple[int, int]) -> dict:
    """Two packets of four elements for each of 256 threads."""
    return {
        "block_sizes": [*blocks],
        "num_threads": [1, 256],
        "flatten_loops": [True],
        "cute_vector_widths": [1, 4],
    }


@pytest.mark.parametrize("blocks", [(1, 2048), (4, 512)])
def test_a_flat_tile_updates_several_packets_a_thread(
    cpu_only: None, blocks: tuple[int, int]
) -> None:
    """No other thread of the block has one of a thread's packets."""
    place, constants = nest_check.add_thread_barriers, []

    def add_thread_barriers(*args: object, **facts: object) -> None:
        constants.append(facts["constants"])
        place(*args, **facts)

    args = (torch.empty(8, 2048),)
    with patch.object(nest_check, "add_thread_barriers", add_thread_barriers):
        code = _code(_doubled_in_place, args, _flat_config(blocks))
    assert "cute.arch.load(x.iterator" in code, code
    assert "sync_threads()" not in code, code
    # The tile has one constant, for the 2,048 elements of its two blocks.
    assert constants and all([*values.values()] == [2048] for values in constants), (
        constants
    )


def test_the_constants_of_a_kernel_with_a_flattened_tile() -> None:
    """Blocks 0 and 1 are flattened together, and no config fixes block 3."""
    fn = SimpleNamespace(
        block_size_var_cache={
            (0, 1): "_A",
            (0,): "_A",
            (1,): "_A",
            (2,): "_B",
            (3,): "_C",
        },
        resolved_block_size={0: 4, 1: 512, 2: 64, 3: None}.get,
    )
    assert block_size_constants(cast("DeviceFunction", fn)) == {"_A": 2048, "_B": 64}


def test_a_resident_sequence_reduction_keeps_the_refusal(cpu_only: None) -> None:
    """``materialize_resident_sequences`` may move statements of the nest, so
    no barrier is placed beside its placeholder."""
    config = {
        "block_sizes": [4, 256, 256],
        "num_threads": [4, 32, 32],
        "cute_vector_widths": [1, 8, 8],
        "cute_reduction_sequence": "resident",
    }
    with pytest.raises(helion.exc.BackendUnsupported, match="_helion_sequence_reduce"):
        _code(_bn_train, _bn_args(), config)


def _bits(t: torch.Tensor) -> torch.Tensor:
    if not t.is_floating_point():
        return t
    return t.view({8: torch.int64, 4: torch.int32, 2: torch.int16}[t.element_size()])


def _run(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], config: dict
) -> list[torch.Tensor]:
    fresh = [a.clone() for a in args]
    bound = kernel.bind(tuple(fresh))
    bound.set_config(helion.Config(**config))
    bound(*fresh)
    torch.cuda.synchronize()
    return fresh


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
@pytest.mark.parametrize(
    ("kernel", "config"),
    [
        (_bn_train, _BN_CONFIG),
        (_bn_train_persistent, _BN_PERSISTENT_CONFIG),
    ],
    ids=["looped", "persistent"],
)
def test_running_statistics_match_eager_and_repeat_bitwise(
    kernel: helion.Kernel, config: dict
) -> None:
    torch.manual_seed(0)
    args = _bn_args(DEVICE)
    results = [_run(kernel, args, config) for _ in range(3)]
    for other in results[1:]:
        assert all(
            torch.equal(_bits(a), _bits(b))
            for a, b in zip(results[0], other, strict=True)
        )
    x, running_mean, running_var, weight, bias = (a.float() for a in args[:5])
    planes = x.view(_N, _C, _HW)
    mean = planes.mean(dim=(0, 2))
    var = planes.var(dim=(0, 2), unbiased=False)
    expected_y = torch.relu(
        (planes - mean[:, None]) * torch.rsqrt(var + 1e-5)[:, None] * weight[:, None]
        + bias[:, None]
    ).to(torch.bfloat16)
    _, rm, rv, _, _, mean_out, _, y = results[0]
    torch.testing.assert_close(mean_out, mean, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        rm, running_mean * 0.9 + mean * 0.1, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        rv,
        running_var * 0.9 + var * (_NHW / (_NHW - 1)) * 0.1,
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(y.view(_N, _C, _HW), expected_y, atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
def test_the_dropout_config_matches_the_default_config() -> None:
    torch.manual_seed(0)
    args = _dropout_args(DEVICE)
    default = dict(_dropout_layer_norm.bind(args).config_spec.default_config())
    reference = _run(_dropout_layer_norm, args, default)
    results = [_run(_dropout_layer_norm, args, _DROPOUT_CONFIG) for _ in range(3)]
    for other in results[1:]:
        assert all(
            torch.equal(_bits(a), _bits(b))
            for a, b in zip(results[0], other, strict=True)
        )
    keep, normed, out = (results[0][i] for i in (5, 6, 7))
    assert torch.equal(keep, reference[5])
    torch.testing.assert_close(normed, reference[6], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out, reference[7], atol=1e-4, rtol=1e-4)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
def test_a_row_mirrored_in_place_matches_eager() -> None:
    torch.manual_seed(0)
    args = _mirror_args(DEVICE)
    _, dropped, keep = _run(_mirrored_dropout, args, _MIRROR_CONFIG)
    assert 0 < int(keep.sum()) < keep.numel()
    assert torch.equal(dropped, torch.where(keep, args[1].flip(1), 0.0))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
def test_a_row_stored_behind_a_pad_matches_eager() -> None:
    torch.manual_seed(0)
    x, out = _pad_args(DEVICE)
    _, padded = _run(_normalized_rows_behind_a_pad, (x, out), _pad_config(2))
    rows = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
    expected = torch.nn.functional.pad(rows.view(_ROWS, _GROUPS, _GROUP), (0, 6))
    torch.testing.assert_close(padded.view_as(expected), expected)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
def test_a_flat_tile_that_updates_a_matrix_matches_eager() -> None:
    x = torch.randn(1000, 300, device=DEVICE)
    kernel = helion.kernel(
        _doubled_in_place.fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(_flat_config((4, 512))),
    )
    expected = x * 2
    kernel(x)
    assert torch.equal(x, expected)
