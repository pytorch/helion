"""The ``cute_scan_warp_totals`` knob: how a scan over several warps carries
between them.

Each warp scans its own elements with shuffles and publishes its total to
shared memory (``scan_ops.emit_cross_warp``).  A thread then needs the totals
of the warps before its own combined, and all of the group's for the carry of
a chunked scan.  With the knob off every thread folds the totals itself, one
read and merge per warp; with it on each warp scans the totals once
(``scan_ops.scan_warp_totals``).  A config that does not name the knob leaves
the choice to the scan: one that computes in integers takes the warp scan,
which gives the fold's bits and is what the default config and the configs
the search decodes name for a kernel with static shapes, a scan and no
matrix multiply (``open_scan_warp_totals``; the configs of a kernel with
one name nothing, and a kernel without static shapes folds in every case);
one with a floating-point value, among its streams or inside its combine,
keeps the fold, so a saved config renders the rounding it was tuned with.
A scan whose combine function the backend does not emit as the kernel wrote
it (``scan_ops._combine_emitted_as_written``) folds under every config,
the knob named or not: the emitted function is another one, and only the
grouping the scan had gives the values it gave.
The GPU numerics are at the end of the module.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.autotune.search_surface import open_scan_warp_totals
from helion._compiler.cute.target_facts import GB300
from helion._compiler.cute.target_facts import TargetFacts
from helion._testing import DEVICE
from helion._testing import patch_target_facts
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import kernel_body
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

# Source checks, in the CPU lane: CUDA hidden and native compilation
# forbidden.  The GPU numerics at the end of the module are marked ``cuda``.
pytestmark = [pytest.mark.cpu_only, pytest.mark.cpu_render(TargetFacts())]

_KNOB = "cute_scan_warp_totals"
_FOLD = "for scan_j in range("


def _segment_combine(
    left_values: torch.Tensor,
    left_indices: torch.Tensor,
    right_values: torch.Tensor,
    right_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Segmented sum: not commutative, the right index always wins."""
    return (
        torch.where(
            left_indices == right_indices, left_values + right_values, right_values
        ),
        right_indices,
    )


@helion.kernel(backend="cute", static_shapes=True)
def _segment_scan(indices: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    num_elements, num_features = x.shape
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile([num_elements, num_features]):
        vals = x[tile_e, tile_f]
        idxs = indices[tile_e].float().unsqueeze(1).expand_as(vals)
        out_vals, _ = hl.associative_scan(_segment_combine, (vals, idxs), dim=0)
        out[tile_e, tile_f] = out_vals
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _segment_scan_reverse(indices: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    num_elements, num_features = x.shape
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile([num_elements, num_features]):
        vals = x[tile_e, tile_f]
        idxs = indices[tile_e].float().unsqueeze(1).expand_as(vals)
        out_vals, _ = hl.associative_scan(
            _segment_combine, (vals, idxs), dim=0, reverse=True
        )
        out[tile_e, tile_f] = out_vals
    return out


def _indexed_segment_combine(
    left_indices: torch.Tensor,
    left_values: torch.Tensor,
    right_indices: torch.Tensor,
    right_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_segment_combine`` with the index stream first."""
    return (
        right_indices,
        torch.where(
            left_indices == right_indices, left_values + right_values, right_values
        ),
    )


@helion.kernel(backend="cute", static_shapes=True)
def _indexed_segment_scan(indices: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # The segmented sum with its indices left as integers: an integer stream
    # first, a floating-point one behind it.
    num_elements, num_features = x.shape
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile([num_elements, num_features]):
        vals = x[tile_e, tile_f]
        idxs = indices[tile_e].unsqueeze(1).expand_as(vals)
        _, out_vals = hl.associative_scan(_indexed_segment_combine, (idxs, vals), dim=0)
        out[tile_e, tile_f] = out_vals
    return out


def _rounded_add(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """An integer sum taken through fp32: associative up to its rounding."""
    return (left.float() + right.float()).to(torch.int32)


@helion.kernel(backend="cute", static_shapes=True)
def _rounded_scan(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for lane in hl.tile(x.size(0)):
        out[lane] = hl.associative_scan(_rounded_add, x[lane], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _column_cumsum(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for channel, row in hl.tile([x.size(1), x.size(0)], block_size=[1, 128]):
        out[row, channel] = hl.cumsum(x[row, channel], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _column_cumsum_reverse(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for channel, row in hl.tile([x.size(1), x.size(0)], block_size=[1, 128]):
        out[row, channel] = hl.cumsum(x[row, channel], dim=0, reverse=True)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _column_maximum_reverse(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for channel, row in hl.tile([x.size(1), x.size(0)], block_size=[1, 128]):
        out[row, channel] = hl.associative_scan(
            torch.maximum, x[row, channel], dim=0, reverse=True
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _positions(hits: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for lane in hl.tile(hits.size(0)):
        out[lane] = torch.cumsum(hits[lane], dim=0, dtype=torch.int32)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _positions_reverse(hits: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for lane in hl.tile(hits.size(0)):
        out[lane] = hl.cumsum(hits[lane], dim=0, reverse=True, dtype=torch.int32)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _add_rows(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for row in hl.tile(x.size(0)):
        out[row] = x[row] + 1
    return out


def _columns(rows: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros(rows, 3, device=device), torch.zeros(rows, 3, device=device)


def _segments(rows: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.zeros(rows, dtype=torch.int64, device=device),
        torch.zeros(rows, 128, device=device),
    )


def _hits(numel: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.zeros(numel, dtype=torch.bool, device=device),
        torch.zeros(numel, dtype=torch.int32, device=device),
    )


# A tile of 128 rows on 128 threads along x (4 warps), 4 such groups along y.
_GROUPS: dict[str, Any] = {"block_sizes": [128, 128], "num_threads": [128, 4]}
# 256 rows on 64 threads (2 warps), 4 strided chunks per thread.
_CHUNKS: dict[str, Any] = {
    "block_sizes": [256, 128],
    "num_threads": [64, 4],
    "cute_lane_layouts": ["strided", "blocked"],
}


def _one_block(numel: int) -> dict[str, Any]:
    return {"block_sizes": [numel], "num_threads": [numel]}


def _config(
    bound: helion.BoundKernel[Any], knob: bool | None, **overrides: Any
) -> helion.Config:
    config = {**bound.config_spec.default_config().config, **overrides}
    config.pop(_KNOB, None)
    if knob is not None:
        config[_KNOB] = knob
    return bound.config_spec.normalized_config(helion.Config.from_dict(config))


def _scan_key(
    kernel: helion.Kernel[Any], args: tuple[object, ...]
) -> tuple[object, ...]:
    """A kernel and its arguments as a render depends on them: the function,
    whether it has static shapes, the index type it names, and each argument
    by its shape and element type (a tensor) or by its value."""
    return (
        kernel.fn.__name__,
        kernel.settings.static_shapes,
        kernel.settings.index_dtype,
        tuple(
            (tuple(arg.shape), arg.dtype) if isinstance(arg, torch.Tensor) else arg
            for arg in args
        ),
    )


# The renders of this module, by kernel and arguments (``_scan_key``), knob
# and overrides: several tests read the same one.
_CODES: dict[tuple[object, ...], str] = {}


def _code(
    kernel: helion.Kernel[Any],
    args: tuple[object, ...],
    knob: bool | None,
    **overrides: Any,
) -> str:
    key = (*_scan_key(kernel, args), knob, repr(sorted(overrides.items())))
    if key not in _CODES:
        bound = cpu_bind(kernel, args)
        _CODES[key] = kernel_body(bound.to_code(_config(bound, knob, **overrides)))
    return _CODES[key]


def _shuffles(code: str, kind: str = "_up") -> int:
    return code.count(f"cute.arch.shuffle_sync{kind}(")


def test_the_knob_scans_the_warp_totals_instead_of_folding_them() -> None:
    fold = _code(_column_cumsum, _columns(128), False)
    scan = _code(_column_cumsum, _columns(128), True)
    # Both publish a total per warp and read the totals between two barriers.
    for code in (fold, scan):
        assert "scan_smem[scan_cta_warp] = scan_out_4" in code
        assert code.count("cute.arch.sync_threads()") == 2
    # The fold: every thread reads the four totals.
    assert (
        "for scan_j in range(cutlass.Int32(0), cutlass.Int32(4), cutlass.Int32(1)):"
        in fold
    )
    assert "scan_warp_total = scan_smem[scan_group_warp + scan_step]" in fold
    assert _shuffles(fold) == 5 and _shuffles(fold, "") == 0
    # The scan: lane p reads the total of warp p, two shuffle steps scan the
    # four, and a thread takes the prefix of the warp before its own and the
    # group's total from the lanes that hold them.
    assert _FOLD not in scan
    assert "scan_tot_slot = scan_lane if scan_lane < 4 else cutlass.Int32(3)" in scan
    assert "scan_tot_warp = scan_tot_slot" in scan
    assert "scan_tot = scan_smem[scan_group_warp + scan_tot_warp]" in scan
    assert "scan_tot_peer = cute.arch.shuffle_sync_up(scan_tot, 1)" in scan
    assert "scan_tot_peer_1 = cute.arch.shuffle_sync_up(scan_out_5, 2)" in scan
    assert _shuffles(scan) == 5 + 2
    assert "scan_tot_position = scan_warp" in scan
    assert (
        "scan_tot_before = scan_tot_position - cutlass.Int32(1) "
        "if scan_tot_position > 0 else cutlass.Int32(0)"
    ) in scan
    assert "scan_pre = cute.arch.shuffle_sync(scan_out_6, scan_tot_before)" in scan
    assert "scan_total = cute.arch.shuffle_sync(scan_out_6, 3)" in scan
    assert "scan_pre_valid = scan_tot_position > 0" in scan
    # The warp's own elements take the prefix as they take the fold's.
    assert "scan_combine_7 = scan_pre + scan_out_4" in scan


def test_a_config_without_the_knob_scans_the_totals_of_an_integer_scan() -> None:
    # Integers combine to the same bits in either grouping: a kernel declared
    # with a config that does not name the knob runs the code of the default
    # config and of every config a search decodes.
    args, block = _hits(128), _one_block(128)
    unnamed = _code(_positions, args, None, **block)
    assert unnamed == _code(_positions, args, True, **block)
    assert _FOLD not in unnamed
    assert _FOLD in _code(_positions, args, False, **block)


def test_a_scan_bound_as_a_gb300_scans_its_warp_totals_the_same() -> None:
    # The module binds as a B200 (``cpu_bind``).  The exchange is no fact of
    # that model: the scan bound, normalized and rendered as a GB300 is the
    # same code.
    args, block = _hits(128), _one_block(128)
    with patch_target_facts(GB300):
        bound = _positions._bind_isolated(args)
        spec = bound.config_spec
        code = kernel_body(bound.to_code(_config(bound, True, **block)))
    assert spec.target_device_capability == GB300.capability
    assert spec.num_sm == GB300.num_sm
    assert "scan_tot_position" in code
    assert code == _code(_positions, args, True, **block)


def test_a_config_without_the_knob_keeps_the_fold_of_a_floating_point_scan() -> None:
    # A floating-point sum rounds by its grouping: a config written without
    # the knob keeps the left-to-right fold it was run with.
    args = _columns(128)
    unnamed = _code(_column_cumsum, args, None)
    assert unnamed == _code(_column_cumsum, args, False)
    assert _FOLD in unnamed
    assert _FOLD not in _code(_column_cumsum, args, True)
    # One floating-point stream decides for the scan, also behind an
    # integer one.
    args = _segments(256)
    unnamed = _code(_indexed_segment_scan, args, None, **_GROUPS)
    assert unnamed == _code(_indexed_segment_scan, args, False, **_GROUPS)
    assert _FOLD in unnamed
    assert _FOLD not in _code(_indexed_segment_scan, args, True, **_GROUPS)


def test_a_config_without_the_knob_keeps_the_fold_of_a_combine_that_rounds() -> None:
    # Integer streams do not make a scan exact: a combine that computes in
    # floating point on the way is associative only up to its rounding, so
    # the tree of the warp scan and the fold can differ in a bit.
    args = (torch.zeros(128, dtype=torch.int32), torch.zeros(128, dtype=torch.int32))
    block = _one_block(128)
    unnamed = _code(_rounded_scan, args, None, **block)
    assert unnamed == _code(_rounded_scan, args, False, **block)
    assert _FOLD in unnamed
    assert _FOLD not in _code(_rounded_scan, args, True, **block)


@pytest.mark.parametrize(
    "dtype,name", [(torch.uint8, "Uint8"), (torch.uint32, "Uint32")]
)
def test_both_exchanges_read_an_unsigned_total_as_unsigned(
    dtype: torch.dtype, name: str
) -> None:
    # The DSL types a read through a pointer to an unsigned integer as the
    # signed integer of its width; a total takes its stream's type back
    # where it is read, in the fold and in the warp scan.
    args = (torch.zeros(128, 3, dtype=dtype), torch.zeros(128, 3, dtype=dtype))
    fold = _code(_column_maximum_reverse, args, False)
    assert f"scan_warp_total = cutlass.{name}(scan_smem[" in fold
    scan = _code(_column_maximum_reverse, args, True)
    assert f"scan_tot = cutlass.{name}(scan_smem[" in scan
    for code in (fold, scan):
        assert not re.search(r" = scan_smem\w*\[", code)


def test_a_block_of_32_warps_reads_its_totals_by_lane() -> None:
    # The kernel names the 32-bit index type, so that nothing of the scan is
    # Int64 whatever HELION_INDEX_DTYPE says: the streams are Int32, as the
    # source asks.
    kernel = helion.kernel(
        _positions.fn, backend="cute", static_shapes=True, index_dtype=torch.int32
    )
    scan = _code(kernel, _hits(1024), True, **_one_block(1024))
    assert _FOLD not in scan
    assert "scan_tot_slot" not in scan
    assert "scan_tot_warp = scan_lane" in scan
    # Five steps scan the 32 totals.
    assert _shuffles(scan) == 5 + 5
    assert re.search(r"scan_total = cute\.arch\.shuffle_sync\(scan_out_\d+, 31\)", scan)
    assert "cutlass.Int64" not in scan


def test_a_reverse_scan_reads_the_totals_in_scan_order() -> None:
    # 100 rows on 128 threads: the padded rows come first in scan order, so
    # validity rides next to the totals through the shuffles.
    scan = _code(_column_cumsum_reverse, _columns(100), True)
    assert _FOLD not in scan
    assert "scan_tot_warp = cutlass.Int32(3) - scan_tot_slot" in scan
    assert "scan_tot_position = cutlass.Int32(3) - scan_warp" in scan
    assert (
        "scan_tot_valid = scan_smem_valid[scan_group_warp + scan_tot_warp] "
        "!= cutlass.Int32(0) and scan_lane < 4"
    ) in scan
    # The warp's elements shuffle down; the totals, already in scan order, up.
    assert _shuffles(scan, "_down") == 10
    assert _shuffles(scan) == 4
    assert (
        "scan_tot_peer_valid = cute.arch.shuffle_sync_up("
        "cutlass.Int32(scan_tot_valid), 1) != cutlass.Int32(0)"
    ) in scan
    assert (
        "scan_pre_valid = scan_tot_position > 0 and cute.arch.shuffle_sync("
        "cutlass.Int32(scan_valid_6), scan_tot_before) != cutlass.Int32(0)"
    ) in scan
    assert (
        "scan_total_valid = cute.arch.shuffle_sync("
        "cutlass.Int32(scan_valid_6), 3) != cutlass.Int32(0)"
    ) in scan


def test_a_tuple_scan_shuffles_every_stream_of_the_totals() -> None:
    scan = _code(_segment_scan, _segments(256), True, **_GROUPS)
    assert _FOLD not in scan
    assert "scan_tot = scan_smem[scan_group_warp + scan_tot_warp]" in scan
    assert "scan_tot_1 = scan_smem_1[scan_group_warp + scan_tot_warp]" in scan
    # Two streams: five steps over the warp's elements, two over its totals.
    assert _shuffles(scan) == 2 * (5 + 2)
    # The combine keeps its operand order: the earlier total on the left.
    assert "scan_combine_15 = scan_tot_peer_1 == scan_tot_1" in scan
    assert "scan_combine_16 = scan_tot_peer + scan_tot" in scan
    assert _shuffles(scan, "") == 4


def test_a_chunked_scan_carries_the_scanned_group_total() -> None:
    fold = _code(_segment_scan, _segments(512), False, **_CHUNKS)
    scan = _code(_segment_scan, _segments(512), True, **_CHUNKS)
    assert _FOLD in fold and _FOLD not in scan
    assert "scan_total = cute.arch.shuffle_sync(scan_out_10, 1)" in scan
    # The carry into the next chunk merges the same names either way.
    carry = "scan_combine_25 = scan_prev + scan_total"
    assert carry in scan
    assert carry.replace("_25", "_28") in fold


@pytest.mark.parametrize("knob", [None, False])
def test_a_scan_inside_one_warp_renders_the_same_code(knob: bool | None) -> None:
    args = _hits(32)
    assert _code(_positions, args, True, **_one_block(32)) == _code(
        _positions, args, knob, **_one_block(32)
    )


def test_the_knob_is_a_boolean() -> None:
    bound = cpu_bind(_column_cumsum, _columns(128))
    spec = bound.config_spec
    base = dict(spec.default_config().config)
    base.pop(_KNOB)
    with pytest.raises(exc.InvalidConfig, match=f"{_KNOB} must be a boolean"):
        spec.normalize(helion.Config.from_dict(base | {_KNOB: 1}))
    for value in (False, True):
        normalized = spec.normalized_config(
            helion.Config.from_dict(base | {_KNOB: value})
        )
        assert normalized.config[_KNOB] is value
    assert _KNOB not in spec.normalized_config(helion.Config.from_dict(base)).config
    # Fixed instead of refused, a value that is no boolean is dropped: the
    # elements decide, as for a config that never named the knob.
    repaired = base | {_KNOB: 1}
    spec.normalize(repaired, _fix_invalid=True)
    assert _KNOB not in repaired


@pytest.mark.parametrize("sites", [False, True])
def test_decoded_configs_of_a_kernel_with_a_scan_take_the_knob(sites: bool) -> None:
    spec = SimpleNamespace(cute_scan_sites=sites)
    config: dict[str, object] = {"block_sizes": [128]}
    open_scan_warp_totals(spec, config)  # type: ignore[arg-type]
    assert config == {"block_sizes": [128]} | ({_KNOB: True} if sites else {})


@pytest.mark.parametrize("integers", [True, False])
def test_search_configs_scan_the_warp_totals(integers: bool) -> None:
    if integers:
        kernel, args, block = _positions, _hits(128), _one_block(128)
    else:
        kernel, args, block = _column_cumsum, _columns(128), {}
    bound = cpu_bind(kernel, args)
    spec = bound.config_spec
    assert spec.cute_scan_sites
    # The config a kernel runs without autotuning is one the search decodes.
    default = spec.default_config()
    assert default.config[_KNOB] is True
    with bound.env:
        generation = ConfigGeneration(spec)
        saved = _config(bound, None, **block)
        # A config that does not name the knob normalizes to itself.
        assert _KNOB not in saved.config
        # Through the search's flat layout it takes the warp scan.
        flat = generation.flatten(saved)
        decoded = generation.unflatten(flat)
        assert decoded.config[_KNOB] is True
        # The flat layout does not hold the knob, and the round trip is stable.
        assert _KNOB not in spec._flat_fields()
        assert generation.flatten(decoded) == flat
        # Overrides that name the knob hold their value on a candidate.
        fixed = spec.create_config_generation(overrides={_KNOB: False})
        assert fixed.unflatten(fixed.default_flat()).config[_KNOB] is False
    # The search times the warp scan, whatever the elements.
    assert _FOLD not in bound.to_code(decoded)
    assert _FOLD not in bound.to_code(_config(bound, True, **block))
    if integers:
        # A config that does not name the knob renders the same kernel: a
        # declared config of an integer scan is a point of its search.
        assert bound.to_code(saved) == bound.to_code(decoded)
    else:
        # The saved config of a floating-point scan keeps its code.
        assert _FOLD in bound.to_code(saved)
    # A config that asks for the fold gets it.
    assert _FOLD in bound.to_code(_config(bound, False, **block))


def test_a_kernel_without_a_scan_has_no_sites() -> None:
    x = torch.zeros(128)
    bound = cpu_bind(_add_rows, (x, x.clone()))
    spec = bound.config_spec
    assert not spec.cute_scan_sites
    default = spec.default_config()
    assert _KNOB not in default.config
    with bound.env:
        generation = ConfigGeneration(spec)
        decoded = generation.unflatten(generation.flatten(default))
    assert _KNOB not in decoded.config
    # ... and the knob, named by hand, changes nothing.
    assert bound.to_code(default) == bound.to_code(_config(bound, True))


def test_a_kernel_without_static_shapes_folds_its_warp_totals() -> None:
    # The warp scan is for a kernel with static shapes.  Without them a
    # kernel has no scan site, so its default config and the configs a search
    # decodes are the ones it had before the knob, and its scans fold
    # whatever a config names: here an integer scan, which takes the warp
    # scan in the same kernel with static shapes when the option is omitted.
    kernel = helion.kernel(_positions.fn, backend="cute", static_shapes=False)
    args, block = _hits(128), _one_block(128)
    bound = cpu_bind(kernel, args)
    spec = bound.config_spec
    assert not spec.cute_scan_sites
    default = spec.default_config()
    assert _KNOB not in default.config
    with bound.env:
        generation = ConfigGeneration(spec)
        decoded = generation.unflatten(generation.flatten(default))
    assert _KNOB not in decoded.config
    codes = [
        kernel_body(bound.to_code(_config(bound, knob, **block)))
        for knob in (None, False, True)
    ]
    assert _FOLD in codes[0]
    assert codes[0] == codes[1] == codes[2]
    assert _FOLD not in _code(_positions, args, None, **block)


# -- The scans and what decides their exchange --------------------------------


def _keyword(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.add(left, right, alpha=2)


def _default_keyword(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.add(left, right, alpha=1)


def _number(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return left + right + 0


def _two_types(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.where(left == left.to(torch.int8), right, left)


def _through_uint64(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    # The sum, in PyTorch: no unsigned value is below zero.
    nonnegative = left.to(torch.uint64).double() >= (left - left).double()
    return torch.where(nonnegative, left + right, left - right)


def _scan_of_fn(
    x: torch.Tensor, out: torch.Tensor, combine: hl.constexpr
) -> torch.Tensor:
    for lane in hl.tile(x.size(0)):
        if combine == "a sum":
            out[lane] = hl.associative_scan(torch.add, x[lane], dim=0)
        elif combine == "a maximum":
            out[lane] = hl.associative_scan(torch.maximum, x[lane], dim=0)
        elif combine == "a sum through floating point":
            out[lane] = hl.associative_scan(_rounded_add, x[lane], dim=0)
        elif combine == "a keyword":
            out[lane] = hl.associative_scan(_keyword, x[lane], dim=0)
        elif combine == "a default keyword":
            out[lane] = hl.associative_scan(_default_keyword, x[lane], dim=0)
        elif combine == "a Python number":
            out[lane] = hl.associative_scan(_number, x[lane], dim=0)
        elif combine == "a value through uint64":
            out[lane] = hl.associative_scan(_through_uint64, x[lane], dim=0)
        else:
            out[lane] = hl.associative_scan(_two_types, x[lane], dim=0)
    return out


_scan_of = helion.kernel(_scan_of_fn, backend="cute", static_shapes=True)
_scan_of_without_static_shapes = helion.kernel(
    _scan_of_fn, backend="cute", static_shapes=False
)

_SCANS, _FOLDS, _NOTHING = "the warp scan", "the fold", "no exchange"
_KNOBS: tuple[bool | None, ...] = (None, False, True)


def _elements(dtype: torch.dtype, combine: str) -> tuple[object, ...]:
    return torch.zeros(128, dtype=dtype), torch.zeros(128, dtype=dtype), combine


# A row is a scan by what decides how its warps exchange their totals; its
# three results are for a config that does not name the knob, one that names
# the fold and one that names the warp scan.
_EXCHANGES: list[
    tuple[str, helion.Kernel[Any], tuple[object, ...], int, tuple[str, ...]]
] = [
    # Integers combine to the same bits in either grouping: left to the scan,
    # the totals are scanned.
    (
        "a sum of integers",
        _scan_of,
        _elements(torch.int32, "a sum"),
        128,
        (_SCANS, _FOLDS, _SCANS),
    ),
    (
        "a maximum of integers",
        _scan_of,
        _elements(torch.int32, "a maximum"),
        128,
        (_SCANS, _FOLDS, _SCANS),
    ),
    # Unsigned totals take their type back in both exchanges
    # (``scan_ops._cute_warp_total``: such a scan compiles only since that).
    (
        "a sum of unsigned integers",
        _scan_of,
        _elements(torch.uint8, "a sum"),
        128,
        (_SCANS, _FOLDS, _SCANS),
    ),
    # A floating-point value rounds by its grouping: left to the scan, the
    # fold a config was run with stays; a config that names the warp scan
    # gets it.
    (
        "a sum of floating-point values",
        _scan_of,
        _elements(torch.float32, "a sum"),
        128,
        (_FOLDS, _FOLDS, _SCANS),
    ),
    (
        "a sum of integers through floating point",
        _scan_of,
        _elements(torch.int32, "a sum through floating point"),
        128,
        (_FOLDS, _FOLDS, _SCANS),
    ),
    # A combine function the emitter does not write as the kernel wrote it
    # is another function, and nothing says that one is associative: the
    # fold, whatever the config names.  The emitted maximum,
    # ``lhs if lhs > rhs else rhs``, drops a NaN on its left;
    (
        "a maximum of floating-point values",
        _scan_of,
        _elements(torch.float32, "a maximum"),
        128,
        (_FOLDS, _FOLDS, _FOLDS),
    ),
    # ``torch.add(a, b, alpha=2)`` is emitted as ``a + b``, without its
    # keyword;
    (
        "a keyword of the combine function",
        _scan_of,
        _elements(torch.int32, "a keyword"),
        128,
        (_FOLDS, _FOLDS, _FOLDS),
    ),
    # an alpha of 1, the call's default, leaves no keyword in the combine
    # graph: that scan is the sum of integers of the first row
    # (test_a_keyword_at_its_default_is_the_plain_sum);
    (
        "a keyword of the combine function at its default",
        _scan_of,
        _elements(torch.int32, "a default keyword"),
        128,
        (_SCANS, _FOLDS, _SCANS),
    ),
    # a Python number gives the emitted expression a type of its own;
    (
        "a Python number in the combine function",
        _scan_of,
        _elements(torch.int32, "a Python number"),
        128,
        (_FOLDS, _FOLDS, _FOLDS),
    ),
    # operands of two element types are promoted by the DSL's rule;
    (
        "operands of two element types in the combine function",
        _scan_of,
        _elements(torch.int32, "two element types"),
        128,
        (_FOLDS, _FOLDS, _FOLDS),
    ),
    # A value of ``torch.uint64`` is a ``cutlass.Uint64`` in generated code,
    # for which, as for the kernel, no unsigned value is below zero: the
    # emitted function is the kernel's, a sum through floating point, which
    # keeps the fold unless a config names the warp scan.
    (
        "a value through torch.uint64 in the combine function",
        _scan_of,
        _elements(torch.int64, "a value through uint64"),
        128,
        (_FOLDS, _FOLDS, _SCANS),
    ),
    # Unsigned 64-bit totals take their type back as the other unsigned
    # totals do (``scan_ops._cute_warp_total``).
    (
        "a sum of unsigned 64-bit integers",
        _scan_of,
        _elements(torch.uint64, "a sum"),
        128,
        (_SCANS, _FOLDS, _SCANS),
    ),
    # With unsigned elements such a scan is refused
    # (``scan_ops._unsigned_warp_scan_refusal``), before any exchange.
    (
        "a keyword of the combine function, unsigned elements",
        _scan_of,
        _elements(torch.uint8, "a keyword"),
        128,
        (r"combine function passes a keyword argument \(alpha\)",) * 3,
    ),
    # The warp scan is for a kernel with static shapes.
    (
        "a sum of integers without static shapes",
        _scan_of_without_static_shapes,
        _elements(torch.int32, "a sum"),
        128,
        (_FOLDS, _FOLDS, _FOLDS),
    ),
    # Inside one warp nothing is exchanged.
    (
        "a sum of integers inside one warp",
        _scan_of,
        _elements(torch.int32, "a sum"),
        32,
        (_NOTHING, _NOTHING, _NOTHING),
    ),
]


# Rows by knob: every row has a result under each of the knob's three
# values, and a row differs from the others in the one fact that decides it.
@pytest.mark.parametrize(
    ("kernel", "args", "threads", "knob", "exchange"),
    [
        pytest.param(kernel, args, threads, knob, exchange, id=f"{row} - {knob}")
        for row, kernel, args, threads, exchanges in _EXCHANGES
        for knob, exchange in zip(_KNOBS, exchanges, strict=True)
    ],
)
def test_the_scans_and_what_decides_their_exchange(
    kernel: helion.Kernel[Any],
    args: tuple[object, ...],
    threads: int,
    knob: bool | None,
    exchange: str,
) -> None:
    block = {"block_sizes": [128], "num_threads": [threads]}
    if exchange not in (_SCANS, _FOLDS, _NOTHING):
        with pytest.raises(exc.BackendUnsupported, match=exchange):
            _code(kernel, args, knob, **block)
        return
    code = _code(kernel, args, knob, **block)
    assert (_FOLD in code) == (exchange == _FOLDS)
    assert ("scan_tot_position" in code) == (exchange == _SCANS)


def test_no_two_rows_of_the_exchanges_are_one() -> None:
    # A row is its scan: the kernel, its arguments (their shapes and element
    # types, and the combine function they name) and the threads.  No two
    # rows scan the same, and no two have one name.
    scans = [
        (_scan_key(kernel, args), threads)
        for _row, kernel, args, threads, _exchanges in _EXCHANGES
    ]
    assert len(set(scans)) == len(scans)
    rows = [row for row, *_ in _EXCHANGES]
    assert len(set(rows)) == len(rows)


@pytest.mark.parametrize("knob", _KNOBS)
def test_a_keyword_at_its_default_is_the_plain_sum(knob: bool | None) -> None:
    # ``torch.add(a, b, alpha=1)`` reaches the combine graph as the sum of
    # its two operands, without a keyword: the kernel is the one of the plain
    # sum, line for line, so the scan gives that sum's values under either
    # exchange.
    block = {"block_sizes": [128], "num_threads": [128]}
    assert _code(
        _scan_of, _elements(torch.int32, "a default keyword"), knob, **block
    ) == _code(_scan_of, _elements(torch.int32, "a sum"), knob, **block)


# -- GPU numerics --------------------------------------------------------------


def _segment_reference(
    indices: torch.Tensor, x: torch.Tensor, *, reverse: bool, block: int
) -> torch.Tensor:
    """Fold ``combine(accumulated, current)`` in scan order, restarting at
    every ``block``-row tile as the kernel does."""
    out = torch.empty_like(x)
    for base in range(0, x.size(0), block):
        rows = range(base, min(base + block, x.size(0)))
        accumulated: tuple[torch.Tensor, torch.Tensor] | None = None
        for k in reversed(rows) if reverse else rows:
            current = (x[k], indices[k].float().expand_as(x[k]))
            if accumulated is None:
                accumulated = current
            else:
                accumulated = _segment_combine(*accumulated, *current)
            out[k] = accumulated[0]
    return out


def _run(
    kernel: helion.Kernel[Any],
    args: tuple[object, ...],
    *,
    holds: str = "scan_tot",
    **overrides: Any,
) -> torch.Tensor:
    bound = kernel.bind(args)
    config = _config(bound, True, **overrides)
    code = bound.to_code(config)
    assert _FOLD not in code
    # The exchange the case is about is in the kernel that runs.
    assert holds in code
    result = bound.compile_config(config)(*args)
    torch.cuda.synchronize()
    return result


def _segment_data(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(rows)
    # Segments of a few rows: several start and end inside every warp, some
    # span the warps of a tile.
    steps = (torch.rand(rows, generator=generator) < 0.05).long()
    values = torch.randint(-4, 5, (rows, 128), generator=generator).float()
    return steps.cumsum(0).to(DEVICE), values.to(DEVICE)


# One case per shape of the exchange: the warps of a group (2, 4, 32), the
# scan direction, a masked tail (validity through the totals), a warp with
# no valid row at all (its total must not enter the scan: a maximum over
# negative values shows a zero taken for one), a tuple combine that is not
# commutative, thread groups along y, and a chunked scan whose carry is the
# group total.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    "case",
    [
        "columns",
        "columns_reverse_masked",
        "maxima_reverse_masked_warp",
        "positions",
        "positions_reverse_masked",
        "sum_with_a_default_keyword",
        "segments",
        "segments_reverse_masked",
        "segments_chunked",
    ],
)
def test_the_warp_scan_of_the_totals_matches_the_reference(case: str) -> None:
    generator = torch.Generator().manual_seed(0)
    if case.startswith("columns"):
        reverse = case != "columns"
        rows = 100 if reverse else 128
        x = torch.randint(-8, 9, (rows, 3), generator=generator).float().to(DEVICE)
        out = torch.empty_like(x)
        kernel = _column_cumsum_reverse if reverse else _column_cumsum
        result = _run(kernel, (x, out))
        expected = x.flip(0).cumsum(0).flip(0) if reverse else x.cumsum(0)
    elif case == "maxima_reverse_masked_warp":
        # 65 rows of a 128-row tile on 128 threads: the third warp has one
        # valid row and the fourth none.  The exchange's own line says four
        # warps scan the totals.
        # Integers: a floating-point maximum is not emitted as the kernel
        # wrote it and folds under every config.
        x = torch.randint(-9, 0, (65, 3), generator=generator, dtype=torch.int32)
        x = x.to(DEVICE)
        out = torch.empty_like(x)
        result = _run(
            _column_maximum_reverse,
            (x, out),
            holds="scan_tot_slot = scan_lane if scan_lane < 4",
        )
        expected = torch.cummax(x.flip(0), 0).values.flip(0)
    elif case.startswith("positions"):
        reverse = case != "positions"
        numel = 1000 if reverse else 1024
        hits = (torch.rand(numel, generator=generator) < 0.3).to(DEVICE)
        out = torch.full((numel,), -1, dtype=torch.int32, device=DEVICE)
        kernel = _positions_reverse if reverse else _positions
        result = _run(kernel, (hits, out), **_one_block(1024))
        counts = hits.long()
        expected = counts.flip(0).cumsum(0).flip(0) if reverse else counts.cumsum(0)
        expected = expected.to(torch.int32)
    elif case == "sum_with_a_default_keyword":
        # ``torch.add(a, b, alpha=1)``: no keyword reaches the combine graph,
        # so the scan takes the warp scan and gives the fold's sums.
        x = torch.randint(-8, 9, (128,), generator=generator, dtype=torch.int32)
        x = x.to(DEVICE)
        out = torch.empty_like(x)
        result = _run(
            _scan_of,
            (x, out, "a default keyword"),
            block_sizes=[128],
            num_threads=[128],
        )
        expected = x.cumsum(0).to(torch.int32)
    else:
        reverse = case == "segments_reverse_masked"
        chunked = case == "segments_chunked"
        rows = 250 if reverse else 512
        indices, x = _segment_data(rows)
        kernel = _segment_scan_reverse if reverse else _segment_scan
        result = _run(kernel, (indices, x), **(_CHUNKS if chunked else _GROUPS))
        expected = _segment_reference(
            indices, x, reverse=reverse, block=256 if chunked else 128
        )
    # Small integers: every association of the sums is exact.
    assert torch.equal(result, expected)
