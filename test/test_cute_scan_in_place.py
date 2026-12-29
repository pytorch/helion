"""CuTe scans of tiles that the kernel also writes."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import output_only
from helion._testing import skipIfNotCUDA
from helion._testing.cluster_split_kernels import row_cumsum_in_place
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import kernel_body
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_BLOCKED = helion.Config(block_sizes=[1, 64], num_threads=[1, 8])
_ROWS = helion.Config(block_sizes=[4], num_threads=[1, 1])
_VECTORS = helion.Config(block_sizes=[128], num_threads=[32], cute_vector_widths=[4])


@helion.kernel(backend="cute", static_shapes=True)
def _into(x: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        for c in hl.tile(x.size(1)):
            out[r, c] = hl.cumsum(x[r, c], dim=1)


@helion.kernel(backend="cute", static_shapes=True)
def _less_total(x: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        row = x[r, :]
        x[r, :] = torch.cumsum(row, dim=1) - row.sum(-1, keepdim=True)


@helion.kernel(backend="cute", static_shapes=True)
def _less_prefix_total(x: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        prefix = hl.cumsum(x[r, :], dim=1)
        x[r, :] = prefix - prefix.sum(-1, keepdim=True)


@helion.kernel(backend="cute", static_shapes=True)
def _total_into_first(x: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        prefix = hl.cumsum(x[r, :], dim=1)
        out[r, :] = prefix
        x[r, 0] = prefix.sum(1)


@helion.kernel(backend="cute", static_shapes=True)
def _after_write(x: torch.Tensor, out: torch.Tensor) -> None:
    for r, c in hl.tile(x.shape, block_size=[4, 64]):
        row = x[r, c]
        x[r, c] = 0.0
        out[r, c] = hl.cumsum(row, dim=1)


@helion.kernel(backend="cute", static_shapes=True)
def _write_before_load(x: torch.Tensor, dst: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        for c in hl.tile(x.size(1)):
            dst[r, c] = 1.0
            row = x[r, c]
            out[r, c] = hl.cumsum(row, dim=1) - row


@helion.kernel(backend="cute", static_shapes=True)
def _shifted(x: torch.Tensor, y: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        x[r, 1:65] = hl.cumsum(x[r, :64], dim=1) - y[r, :].sum(1, keepdim=True)


@helion.kernel(backend="cute", static_shapes=True)
def _suffix_plus(x: torch.Tensor, z: torch.Tensor, out: torch.Tensor) -> None:
    for t in hl.tile(x.numel()):
        out[t] = hl.cumsum(x[t], 0, reverse=True) + z[t]


@helion.kernel(backend="cute", static_shapes=True)
def _store_then_suffix(
    x: torch.Tensor, z: torch.Tensor, dst: torch.Tensor, out: torch.Tensor
) -> None:
    for t in hl.tile(x.numel()):
        dst[t] = 1.0
        out[t] = hl.cumsum(x[t], 0, reverse=True) + z[t]


@helion.kernel(backend="cute", static_shapes=True)
def _store_then_size_and_suffix(
    x: torch.Tensor, z: torch.Tensor, dst: torch.Tensor, out: torch.Tensor
) -> None:
    for t in hl.tile(x.numel()):
        dst[t] = 1.0
        n = x[:].size(0)
        out[t] = hl.cumsum(x[t], 0, reverse=True) + z[t] + n / 128


# The slice naming n adds a reduction axis. Vector widths list that axis
# first, so the second entry gives the scanned tile four-wide vectors.
_SIZE_AND_SUFFIX = helion.Config(
    block_sizes=[128], num_threads=[1, 1], cute_vector_widths=[1, 4]
)


@helion.kernel(backend="cute", static_shapes=True)
def _two_axes(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    out: torch.Tensor,
    masked: hl.constexpr,
) -> None:
    for r, c in hl.tile(x.shape):
        x[r, c] = hl.cumsum(x[r, c], dim=0)
        y[r, c] = hl.cumsum(y[r, c], dim=1)
        if masked:
            out[r, c] = hl.load(z, [r, c], extra_mask=c.index % 2 == 0) + 1
        else:
            out[r, c] = z[r, c] + 1


@helion.kernel(backend="cute", static_shapes=True)
def _opposite(x: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        for c in hl.tile(x.size(1)):
            row = x[r, c].to(torch.int8)
            x[r, c] = hl.cumsum(row, dim=1).to(x.dtype)
            out[r, c] = hl.cumsum(row, dim=1, reverse=True)


def _add_pair(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return a + c, b + d


def _scaled_subtract(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sub(a, b, alpha=-1)


@helion.kernel(backend="cute", static_shapes=True)
def _reverse_pair(x: torch.Tensor, y: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        for c in hl.tile(x.size(1)):
            a, b = hl.associative_scan(
                _add_pair, (x[r, c], y[r, c]), dim=1, reverse=True
            )
            y[r, c] = b - a


def test_only_an_overlapping_binding_needs_to_save_the_row() -> None:
    x = torch.empty(3, 64)
    out = torch.empty_like(x)
    with cpu_target():
        separate = _into.bind((x, out))
        alias = _into.bind((x, x.view_as(x)))
        assert alias is not separate
        before = kernel_body(separate.to_code(_BLOCKED))
        assert "x[indices_0, tile_offset_1 + scan_i]" in before
        assert "scan_saved" not in before
        code = kernel_body(alias.to_code(_BLOCKED))
        assert "scan_saved" in code and "for scan_i in" not in code
        # The retry is local to one render. Disjoint inputs can still use
        # the original thread layout and serial walk.
        assert kernel_body(separate.to_code(_BLOCKED)) == before


def test_standalone_code_cannot_assume_separate_arguments() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def with_total(x: torch.Tensor, out: torch.Tensor) -> None:
        for r in hl.tile(x.size(0)):
            row = x[r, :]
            out[r, :] = hl.cumsum(row, dim=1) - row.sum(1, keepdim=True)

    x = torch.empty(4, 64)
    for kernel, config in ((_into, _BLOCKED), (with_total, _ROWS)):
        bound = cpu_bind(kernel, (x, torch.empty_like(x)))
        with bound.env.without_storage_facts():
            code = kernel_body(bound.to_code(config))
        assert "scan_saved" in code
        assert "_helion_lane_scan" not in code


def test_store_and_scan_in_opposite_uniform_branches() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def either(x: torch.Tensor, alias: torch.Tensor, out: torch.Tensor) -> None:
        for t in hl.tile(x.numel()):
            if t.begin == 0:
                out[t] = hl.cumsum(x[t], 0)
            else:
                alias[t] = 0.0

    x = torch.empty(128)
    bound = cpu_bind(either, (x, x.view_as(x), torch.empty_like(x)))
    code = kernel_body(bound.to_code(helion.Config(block_sizes=[64], num_threads=[8])))
    assert "for lane_0 in range(8)" in code and "for scan_i in" in code
    assert "scan_saved" not in code


def test_one_element_per_thread_orders_a_write_before_a_load() -> None:
    base = torch.empty(4, 128)
    args = (base[:, 1:65], base[:, :64], torch.empty(4, 64))
    code = kernel_body(cpu_bind(_write_before_load, args).to_code(_BLOCKED))
    assert "for lane_1 in" not in code
    # The unscanned use of the load in the exclusive prefix needs the
    # barrier as well as the serial walk.
    before, reads, after = code.split("cute.arch.sync_threads()")
    assert "(dst.iterator" in before
    assert reads.index("(x.iterator") < reads.index("for scan_i in")
    assert "(out.iterator" in after


def test_a_later_load_is_also_ordered_before_the_output() -> None:
    x = torch.empty(128)
    buf = torch.empty(160)
    args = (x, buf[32:], x.view_as(x), buf[:128])
    config = helion.Config(block_sizes=[128], num_threads=[1], cute_vector_widths=[4])
    code = kernel_body(cpu_bind(_store_then_suffix, args).to_code(config))
    barrier = "cute.arch.sync_threads()"
    assert code.index("(dst.iterator") < code.index(barrier) < code.index("(x.iterator")
    assert (
        code.index("(z.iterator") < code.rindex(barrier) < code.index("(out.iterator")
    )


def test_shape_only_load_keeps_its_eviction_slot_on_retry() -> None:
    x = torch.empty(128)
    buf = torch.empty(160)
    args = (x, buf[32:], x.view_as(x), buf[:128])
    config = helion.Config.from_dict(
        _SIZE_AND_SUFFIX.config | {"load_eviction_policies": ["", "first", "last"]}
    )
    code = kernel_body(cpu_bind(_store_then_size_and_suffix, args).to_code(config))
    # x[:] takes the first slot but needs no value. The two live loads
    # keep their own policies and the scan reads after the store to dst.
    (x_load,) = (line for line in code.splitlines() if "x.iterator" in line)
    (z_load,) = (line for line in code.splitlines() if "z.iterator" in line)
    assert "'first'" in x_load and "'last'" in z_load
    assert (
        code.index("dst.iterator") < code.index("sync_threads()") < code.index(x_load)
    )
    assert "for scan_i in" in code


def test_a_packet_on_the_other_axis_keeps_both_inputs() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def columns(x: torch.Tensor, z: torch.Tensor, out: torch.Tensor) -> None:
        for r, c in hl.tile(x.shape):
            out[r, c] = hl.cumsum(x[r, c], 0, reverse=True) + z[r, c]

    base = torch.empty(136, 4)
    bound = cpu_bind(columns, (base[8:], base[:128], base[4:132]))
    config = helion.Config(
        block_sizes=[128, 4], num_threads=[32, 1], cute_vector_widths=[1, 4]
    )
    code = kernel_body(bound.to_code(config))
    copies = [line for line in code.splitlines() if "scan_saved" in line]
    assert all(any(f" = {name}[" in line for line in copies) for name in ("x", "z"))


def test_indirect_input_keeps_its_index_in_the_synchronized_layout() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def indirect(
        x: torch.Tensor, z: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
    ) -> None:
        for t in hl.tile(x.numel()):
            out[t] = hl.cumsum(x[t], 0, reverse=True) + z[idx[t]]

    base = torch.empty(136)
    idx = torch.arange(128, dtype=torch.int32)
    args = (base[8:], base[:128], idx, base[4:132])
    code = kernel_body(cpu_bind(indirect, args).to_code(_VECTORS))
    assert code.index("(idx.iterator") < code.index("(z.iterator")
    assert (
        code.index("(z.iterator")
        < code.rindex("sync_threads()")
        < code.index("(out.iterator")
    )


def test_unsafe_walk_is_refused_if_threads_cannot_cover_both_axes() -> None:
    x = torch.empty(64, 64)
    base = torch.empty(64, 68)
    bound = cpu_bind(
        _two_axes, (x, torch.empty_like(x), base[:, :64], base[:, 4:], False)
    )
    config = helion.Config(block_sizes=[64, 64], num_threads=[2, 4])
    with pytest.raises(helion.exc.BackendUnsupported, match="hl.cumsum.*store to"):
        bound.to_code(config)


def test_each_pass_that_uses_the_scan_carries_its_prefix() -> None:
    x = torch.empty(7, 37)
    for kernel, steps in ((_less_total, 1), (_less_prefix_total, 2)):
        code = kernel_body(cpu_bind(kernel, (x,)).to_code(_ROWS))
        assert "for scan_i in" not in code
        assert "_helion_lane_scan" not in code
        assert code.count("scan_carry = scan_out") == steps
        assert code.count("scan_rest = scan_pos != cutlass.Int32(0)") == steps


def test_a_store_after_both_passes_keeps_the_serial_walk() -> None:
    x = torch.empty(7, 37)
    bound = cpu_bind(_total_into_first, (x, torch.empty_like(x)))
    code = kernel_body(bound.to_code(_ROWS))
    assert "for scan_i in" in code
    assert code.rindex("for scan_i in") < code.index("(x.iterator")


def _values(rows: int, columns: int) -> torch.Tensor:
    # Integer sums are exact in fp32. Vary the rows to expose a leaked carry.
    values = torch.arange(rows * columns, device=DEVICE) % 9 - 4
    return values.reshape(rows, columns).float()


@pytest.mark.cuda
@skipIfNotCUDA()
def test_blocked_tile_restarts_after_each_tile() -> None:
    x = _values(4, 509)
    expected = torch.cat([part.cumsum(1) for part in x.split(256, 1)], dim=1)
    output_only(
        helion.kernel(row_cumsum_in_place, backend="cute", static_shapes=True),
        (x,),
        block_sizes=[1, 256],
        num_threads=[1, 64],
    )
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_row_reduction_beside_unrolled_scan() -> None:
    x = _values(16, 104)
    expected = x.cumsum(1) - x.sum(1, keepdim=True)
    output_only(
        _less_total,
        (x,),
        block_sizes=[1],
        num_threads=[0, 1],
        cute_lane_unroll=8,
        cute_vector_widths=[4, 8],
    )
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_unrolled_scan_converts_its_input_in_both_passes() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def subtract_total(x: torch.Tensor) -> None:
        for r in hl.tile(x.size(0)):
            row = x[r, :].to(torch.int8).to(torch.int32)
            prefix = hl.associative_scan(_scaled_subtract, row, dim=1)
            x[r, :] = (prefix - prefix.sum(1, keepdim=True)).to(x.dtype)

    # Subtracting with alpha=-1 is addition. Both the reduction and
    # the store must run that combine on the narrowed values.
    x = torch.arange(4 * 104, device=DEVICE, dtype=torch.int32).view(4, 104) + 128
    prefix = x.to(torch.int8).cumsum(1)
    expected = (prefix - prefix.sum(1, keepdim=True)).int()
    output_only(
        subtract_total,
        (x,),
        block_sizes=[1],
        num_threads=[0, 1],
        cute_lane_unroll=8,
        cute_vector_widths=[4, 8],
    )
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_reduce_the_prefix_of_several_rows_per_thread() -> None:
    x = _values(7, 37)
    prefix = x.cumsum(1)
    output_only(_less_prefix_total, (x,), **_ROWS.config)
    torch.testing.assert_close(x, prefix - prefix.sum(1, keepdim=True), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_store_through_a_shifted_view() -> None:
    base = _values(3, 128)
    x, out = base[:, :64], base[:, 1:65]
    expected = base.clone()
    expected[:, 1:65] = x.cumsum(1)
    output_only(_into, (x, out), **_BLOCKED.config)
    torch.testing.assert_close(base, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_load_after_a_write_through_a_shifted_view() -> None:
    base = _values(4, 128)
    expected = base.clone()
    expected[:, :64] = 1
    row = expected[:, 1:65]
    out = torch.empty_like(row)
    output_only(
        _write_before_load, (base[:, 1:65], base[:, :64], out), **_BLOCKED.config
    )
    torch.testing.assert_close(out, row.cumsum(1) - row, rtol=0, atol=0)
    torch.testing.assert_close(base, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_shifted_store_in_a_reduction_pass() -> None:
    x = _values(4, 65)
    y = _values(4, 64)
    expected = x.clone()
    expected[:, 1:] = x[:, :64].cumsum(1) - y.sum(1, keepdim=True)
    output_only(_shifted, (x, y), block_sizes=[1], num_threads=[1, 1])
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("threads", [1, 32])
def test_suffix_preserves_the_order_of_other_loads(threads: int) -> None:
    base = _values(1, 136).flatten()
    x = base[8:]
    if threads == 1:
        # Reversing the lane loop lets out[127] clobber z[123].
        z, out = base[4:132], base[:128]
    else:
        # Giving one thread the whole row lets out[0] clobber z[4],
        # which the second thread used to read in its first vector.
        z, out = base[:128], base[4:132]
    expected = x.flip(0).cumsum(0).flip(0) + z
    output_only(
        _suffix_plus,
        (x, z, out),
        block_sizes=[128],
        num_threads=[threads],
        cute_vector_widths=[4],
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_suffix_with_a_boolean_view_of_the_output() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def add_flag(x: torch.Tensor, z: torch.Tensor, out: torch.Tensor) -> None:
        for t in hl.tile(x.numel()):
            suffix = hl.cumsum(x[t], 0, reverse=True)
            out[t] = (suffix + z[t].to(torch.int64)).to(torch.int8)

    base = torch.zeros(136, dtype=torch.int8, device=DEVICE)
    base[-1] = 1
    x, z, out = base[8:], base[:128].view(torch.bool), base[4:132]
    expected = (x.flip(0).cumsum(0).flip(0) + z.long()).to(out.dtype)
    output_only(add_flag, (x, z, out), **_VECTORS.config)
    torch.testing.assert_close(out, expected)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_suffix_with_a_mask_varying_by_lane() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def add_even(x: torch.Tensor, z: torch.Tensor, out: torch.Tensor) -> None:
        for t in hl.tile(x.numel()):
            v = hl.load(z, [t], extra_mask=t.index % 2 == 0)
            out[t] = hl.cumsum(x[t], 0, reverse=True) + v

    base = _values(1, 136).flatten()
    x, out = base[8:], base[4:132]
    expected = x.flip(0).cumsum(0).flip(0)
    expected[::2] += out[::2]
    output_only(add_even, (x, out.view_as(out), out), **_VECTORS.config)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_store_to_other_input_before_a_suffix() -> None:
    base = _values(1, 136).flatten()
    x, out = base[8:], base[4:132]
    z = torch.zeros_like(x)
    expected = x.flip(0).cumsum(0).flip(0) + 1
    output_only(_store_then_suffix, (x, z, z.view_as(z), out), **_VECTORS.config)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(z, torch.ones_like(z))


@pytest.mark.cuda
@skipIfNotCUDA()
def test_retry_with_a_shape_only_load_after_a_store() -> None:
    x = torch.zeros(128, device=DEVICE)
    buf = torch.zeros(160, device=DEVICE)
    z, out = buf[32:], buf[:128]
    stored = torch.ones_like(x)
    expected = stored.flip(0).cumsum(0).flip(0) + z + 1
    output_only(
        _store_then_size_and_suffix,
        (x, z, x.view_as(x), out),
        **_SIZE_AND_SUFFIX.config,
    )
    torch.testing.assert_close(x, stored)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_singleton_load_does_not_need_a_scan_coordinate() -> None:
    base = _values(1, 255).flatten()
    x, z, out = base[127:], base[127:128], base[:128]
    expected = x.flip(0).cumsum(0).flip(0) + z
    output_only(_suffix_plus, (x, z, out), **_VECTORS.config)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("masked", [False, True])
def test_a_copy_or_barrier_on_just_one_of_two_axes_is_insufficient(
    masked: bool,
) -> None:
    x, y = _values(8, 16), _values(8, 16) + 2
    base = torch.arange(160, device=DEVICE).reshape(8, 20).float()
    z, out = base[:, :16], base[:, 4:]
    expected = z + 1
    if masked:
        expected[:, 1::2] = 1
    columns, rows = x.cumsum(0), y.cumsum(1)
    output_only(
        _two_axes, (x, y, z, out, masked), block_sizes=[8, 16], num_threads=[2, 4]
    )
    torch.testing.assert_close(x, columns, rtol=0, atol=0)
    torch.testing.assert_close(y, rows, rtol=0, atol=0)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_default_with_a_write_before_the_scan() -> None:
    x = _values(5, 61)
    out = torch.empty_like(x)
    expected = x.cumsum(1)
    output_only(_after_write, (x, out))
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(x, torch.zeros_like(x))


@pytest.mark.cuda
@skipIfNotCUDA()
def test_same_tile_in_both_directions_with_an_intervening_write() -> None:
    # Both the saved element and the remaining elements must narrow to
    # int8 before the cumsum promotion to int64.
    x = _values(4, 59).int() + 256
    row = x.to(torch.int8)
    out = torch.empty_like(x, dtype=torch.int64)
    forward = row.cumsum(1).int()
    backward = row.flip(1).cumsum(1).flip(1)
    output_only(_opposite, (x, out), **_BLOCKED.config)
    torch.testing.assert_close(x, forward, rtol=0, atol=0)
    torch.testing.assert_close(out, backward, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_two_streams_convert_one_saved_load_differently() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def suffixes(x: torch.Tensor, out: torch.Tensor) -> None:
        for t in hl.tile(x.numel()):
            row = x[t]
            signed = row.to(torch.int8).to(torch.int32)
            unsigned = row.to(torch.uint8).to(torch.int32)
            a, b = hl.associative_scan(
                _add_pair, (signed, unsigned), dim=0, reverse=True
            )
            out[t] = a + 2 * b

    base = torch.arange(65, device=DEVICE, dtype=torch.int32) * 11 + 227
    x, out = base[:64], base[1:]
    values = x.to(torch.int8).int() + 2 * x.to(torch.uint8).int()
    expected = values.flip(0).cumsum(0).flip(0).int()
    output_only(suffixes, (x, out), block_sizes=[64], num_threads=[8])
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_only_second_stream_overwritten() -> None:
    x = _values(4, 59)
    y = x.roll(2, dims=1)
    expected = (y - x).flip(1).cumsum(1).flip(1)
    output_only(_reverse_pair, (x, y), **_BLOCKED.config)
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
