"""A tile spans an axis. Its block size selects one scalar coordinate."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import onlyBackends
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import interpret_triton_selection
from helion._testing.tunable_fragments import load_host_function
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated code, which reference mode does not make"),
]

BATCHES, M, K, N = 4, 512, 256, 512


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _store_at_the_block_size(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor, form: str
) -> torch.Tensor:
    """``out[batch.block_size] = a[batch.begin] @ w[batch.begin]`` over a root
    in tiles one batch wide: batch 1 on every tile.  The form ``scaled``
    multiplies the stored value by ``scale[batch.end]``."""
    batches, m, k = a.shape
    for batch, tile_m, tile_n in hl.tile(
        [batches, m, w.shape[2]], block_size=[1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[batch.begin, tile_m, tile_k], w[batch.begin, tile_k, tile_n]
            )
        if form == "scaled":
            out[batch.block_size, tile_m, tile_n] = (acc * scale[batch.end]).to(
                out.dtype
            )
        else:
            out[batch.block_size, tile_m, tile_n] = acc.to(out.dtype)
    return out


@onlyBackends(["triton"])
@pytest.mark.parametrize("form", ["plain", "scaled"])
def test_a_block_size_subscript_stores_one_batch_under_triton(
    form: str,
) -> None:
    a = torch.empty([BATCHES, M, K], dtype=torch.bfloat16)
    w = torch.empty([BATCHES, K, N], dtype=torch.bfloat16)
    scale = torch.empty([BATCHES + 1], dtype=torch.float32)
    out = torch.empty([BATCHES + 1, M, N], dtype=torch.bfloat16)
    bound = cpu_bind(_store_at_the_block_size, (a, w, scale, out, form))
    code = bound.to_code(bound.config_spec.default_config())
    assert "tl.store(out + (1 * 262144 + indices_1[:, None] * 512" in code


@helion.kernel(static_shapes=True, autotune_effort="none")
def _row_at_width(x, out):
    for tile in hl.tile(out.size(0)):
        width = hl.tile_block_size(tile)
        row = hl.load(x, [width, tile])
        out[tile] = row + hl.arange(tile.block_size)
    return out


@onlyBackends(["triton", "cute", "metal", "pallas"])
def test_a_configured_width_and_its_tile_are_distinct_indices(tmp_path, monkeypatch):
    x = torch.arange(65 * 64, dtype=torch.float32).reshape(65, 64)
    args = (x, torch.empty(64))
    bound = cpu_bind(_row_at_width, args)
    code = bound.to_code(helion.Config(block_sizes=[32]), output_origin_lines=False)
    if bound.env.backend.name == "pallas":
        assert "row = x[_BLOCK_SIZE_0, :]" in code
        assert "jnp.arange(0, _BLOCK_SIZE_0," in code
    elif bound.env.backend.name in ("triton", "tileir", "metal"):
        assert "tl.load(x + (_BLOCK_SIZE_0 * 64 + indices_0 * 1)" in code
        if bound.env.backend.name == "triton":
            actual = interpret_triton_selection(
                code, args, tmp_path / "width.py", monkeypatch
            )
            torch.testing.assert_close(actual, x[32] + torch.arange(32).repeat(2))
    else:
        assert (
            "x.iterator + cutlass.Int32(_BLOCK_SIZE_0) * cutlass.Int32(x.layout.stride[0])"
            in code
        )
        assert "cutlass.Int32(indices_0) * cutlass.Int32(x.layout.stride[1])" in code


@onlyBackends(["triton"])
def test_a_width_subscript_writes_only_the_selected_row(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True)
    def store(x, out):
        for batch, col in hl.tile(x.shape, block_size=[1, 4]):
            if batch.end < 2:
                out[batch.block_size, col] = x[batch.begin, col]
        return out

    x = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    out = torch.full_like(x, -1)
    expected = out.clone()
    expected[1] = x[0]
    bound = cpu_bind(store, (x, out))
    code = bound.to_code(bound.config_spec.default_config())
    actual = interpret_triton_selection(
        code, (x, out), tmp_path / "store.py", monkeypatch
    )
    torch.testing.assert_close(actual, expected)


@onlyBackends(["triton", "cute"])
def test_block_size_index_must_be_in_bounds():
    @helion.kernel(static_shapes=True)
    def fixed(out):
        for t in hl.tile(4, block_size=4):
            out[t.block_size] = 1.0
        return out

    with pytest.raises(helion.exc.TypeInferenceError, match="tile.block_size index"):
        cpu_bind(fixed, (torch.zeros(5)[:4],))
    x = torch.empty((32, 64))
    bound = cpu_bind(_row_at_width, (x, torch.empty(64)))
    with pytest.raises(helion.exc.InvalidConfig, match="tile.block_size index"):
        bound.to_code(helion.Config(block_sizes=[32]))


@onlyBackends(["triton", "cute"])
def test_dynamic_block_size_subscript_checks_the_launch():
    inputs = (torch.empty((65, 64)), torch.empty(64))
    bound = cpu_bind(helion.kernel(_row_at_width.fn, static_shapes=False), inputs)
    calls = []
    entry = load_host_function(
        bound, helion.Config(block_sizes=[32]), lambda *a, **kw: calls.append(True)
    )
    entry(*inputs)
    assert calls == [True]
    with pytest.raises(RuntimeError, match="tile.block_size index"):
        entry(inputs[0][:32], inputs[1])
    assert calls == [True]


@onlyBackends(["triton", "cute"])
def test_remote_index_cannot_exceed_rank():
    @helion.kernel(static_shapes=True)
    def remote(x):
        for t in hl.tile(4, block_size=4):
            transfer = hl.make_async_remote_copy(x, [0, t.block_size], 0)
            transfer.start()
            transfer.wait()
        return x

    with pytest.raises(
        helion.exc.TypeInferenceError, match="cannot exceed its tensor rank"
    ):
        cpu_bind(remote, (torch.empty(8),))


@onlyBackends(["triton", "cute"])
def test_block_size_bounds_match_the_addressed_tensor():
    @helion.kernel(static_shapes=True)
    def nested(out):
        for t in hl.tile(4, block_size=4):
            hl.store(out, [[t.block_size]], 1.0)
        return out

    @helion.kernel(static_shapes=True)
    def stack(x, ptrs):
        for t in hl.tile(4, block_size=4):
            members = hl.stacktensor_like(x, ptrs[:])
            members[t.block_size] = 1.0
        return x

    @helion.kernel(static_shapes=True)
    def remote(x, dst):
        for t in hl.tile(4, block_size=4):
            transfer = hl.make_async_remote_copy(x, [t.block_size], 0, dst)
            transfer.start()
            transfer.wait()
        return dst

    for kernel, args in (
        (nested, (torch.empty(4),)),
        (stack, (torch.empty(4), torch.empty(8, dtype=torch.uint64))),
        (remote, (torch.empty(5, 128), torch.empty(4, 128))),
    ):
        with pytest.raises(
            helion.exc.TypeInferenceError,
            match="tile.block_size index 4 is outside dimension 0 of size 4",
        ):
            cpu_bind(kernel, args)


@onlyBackends(["triton", "cute"])
def test_unreachable_width_index_does_not_reject_a_short_tensor(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True)
    def write(out):
        for t in hl.tile(out.size(0), block_size=4):
            if t.begin > 0:
                out[t.block_size] = 1.0
        return out

    for size in (4, 0, 8):
        x = torch.zeros(size)
        bound = cpu_bind(write, (x,))
        code = bound.to_code(bound.config_spec.default_config())
        if bound.env.backend.name == "triton":
            actual = interpret_triton_selection(
                code, (x,), tmp_path / f"write_{size}.py", monkeypatch
            )
            expected = torch.zeros(size)
            if size == 8:
                expected[4] = 1.0
            torch.testing.assert_close(actual, expected)


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("guard", ["begin", "id", "end", "count", "width"])
def test_configured_width_index_needs_a_second_tile(guard):
    @helion.kernel(static_shapes=True)
    def write(out, guard: hl.constexpr):
        for t in hl.tile(8):
            if guard == "begin":
                selected = t.begin == 0
            elif guard == "id":
                selected = t.id == 0
            elif guard == "end":
                selected = t.end == 8
            elif guard == "count":
                selected = t.count == 1
            else:
                selected = t.begin < t.block_size
            if selected:
                out[0] = 1.0
            else:
                out[t.block_size] = 2.0
        return out

    bound = cpu_bind(write, (torch.zeros(4), guard))
    bound.to_code(helion.Config(block_sizes=[8]))
    with pytest.raises(helion.exc.InvalidConfig, match="tile.block_size index 4"):
        bound.to_code(helion.Config(block_sizes=[4]))


@onlyBackends(["triton", "cute"])
def test_only_an_empty_loop_rules_out_a_device_guarded_access():
    @helion.kernel(static_shapes=True)
    def write(x, out):
        for t in hl.tile(x.size(0), block_size=4):
            if x[t.begin] > 0:
                out[t.block_size] = 1.0
        return out

    out = torch.zeros(4)
    bound = cpu_bind(write, (torch.empty(0), out))
    bound.to_code(bound.config_spec.default_config())
    with pytest.raises(helion.exc.TypeInferenceError, match="tile.block_size index 4"):
        cpu_bind(write, (torch.zeros(4), out))


def _check_width_guard(
    bound: BoundKernel[object],
    config: helion.Config,
    *,
    allowed: list[tuple[object, ...]],
    rejected: list[tuple[object, ...]],
) -> None:
    calls = []
    entry = load_host_function(bound, config, lambda *a, **kw: calls.append(True))
    for count, args in enumerate(allowed, 1):
        entry(*args)
        assert len(calls) == count
    for args in rejected:
        with pytest.raises(RuntimeError, match="tile.block_size index"):
            entry(*args)
    assert len(calls) == len(allowed)


@onlyBackends(["triton", "cute"])
def test_width_index_checks_the_live_loop_sizes():
    @helion.kernel(static_shapes=False)
    def write(x, out, count):
        for t in hl.tile(x.size(0)):
            if t.begin > 0:
                for _ in hl.grid(count):
                    out[t.block_size] = 1.0
        return out

    x, out = torch.empty(8), torch.zeros(4)
    _check_width_guard(
        cpu_bind(write, (x, out, 1)),
        helion.Config(block_sizes=[4]),
        allowed=[(x[:4], out, 1), (x, out, 0)],
        rejected=[(x[:5], out, 1)],
    )


@onlyBackends(["triton", "cute"])
def test_each_width_access_keeps_its_own_loop_guard():
    @helion.kernel(static_shapes=True)
    def write(out, rows, columns):
        for t in hl.tile(4, block_size=4):
            for _ in hl.grid(rows):
                out[t.block_size] = 1.0
            for _ in hl.grid(columns):
                out[t.block_size] = 2.0
        return out

    out = torch.zeros(4)
    bound = cpu_bind(write, (out, 2, 3))
    _check_width_guard(
        bound,
        bound.config_spec.default_config(),
        allowed=[(out, 0, 0)],
        rejected=[(out, 1, 0), (out, 0, 1)],
    )


@onlyBackends(["triton"])
def test_width_index_in_a_descending_grid():
    @helion.kernel(static_shapes=True)
    def write(out, start):
        for _ in hl.grid(start, 0, -1):
            for t in hl.tile(4, block_size=4):
                out[t.block_size] = 1.0
        return out

    out = torch.zeros(4)
    bound = cpu_bind(write, (out, 2))
    _check_width_guard(
        bound,
        bound.config_spec.default_config(),
        allowed=[(out, -1)],
        rejected=[(out, 1)],
    )


@onlyBackends(["triton", "cute"])
def test_width_guard_uses_the_actual_tile_begin():
    @helion.kernel(static_shapes=True)
    def write(out, start: hl.constexpr):
        for t in hl.tile(start, start + 4, block_size=4):
            if t.begin:
                out[t.block_size] = 1.0
        return out

    out = torch.zeros(4)
    bound = cpu_bind(write, (out, 0))
    bound.to_code(bound.config_spec.default_config())
    with pytest.raises(helion.exc.TypeInferenceError, match="tile.block_size index 4"):
        cpu_bind(write, (out, 4))


@onlyBackends(["triton", "cute"])
def test_guard_compares_the_configured_width_to_a_live_size():
    @helion.kernel(static_shapes=False)
    def write(x, out):
        for t in hl.tile(4):
            if t.block_size < x.size(0):
                out[t.block_size] = 1.0
        return out

    x, out = torch.empty(8), torch.zeros(4)
    _check_width_guard(
        cpu_bind(write, (x, out)),
        helion.Config(block_sizes=[4]),
        allowed=[(x[:4], out)],
        rejected=[(x[:5], out)],
    )


@onlyBackends(["triton", "cute"])
def test_guard_compares_the_configured_width_for_equality():
    @helion.kernel(static_shapes=False)
    def write(x, out, equal: hl.constexpr):
        for t in hl.tile(4):
            if equal:
                if t.block_size == x.size(0):
                    out[t.block_size] = 1.0
            else:
                if t.block_size != x.size(0):
                    out[t.block_size] = 1.0
        return out

    x, out = torch.empty(8), torch.zeros(4)
    for equal in (False, True):
        same = [(x[:4], out, equal)]
        different = [(x[:3], out, equal), (x[:5], out, equal)]
        _check_width_guard(
            cpu_bind(write, (x, out, equal)),
            helion.Config(block_sizes=[4]),
            allowed=different if equal else same,
            rejected=same if equal else different,
        )
