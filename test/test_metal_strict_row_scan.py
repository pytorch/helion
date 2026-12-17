"""CPU proof checks for complete counted strict sibling scans."""

from __future__ import annotations

import ast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.metal import metal_jit
from helion._compiler.metal.strict_row_scan import _row_max_store
from helion._compiler.metal.strict_row_scan import match_counted_pair
from helion._testing import skipUnlessBackends
from helion._testing.metal import explicit_stats
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


# Both passes run over [2**31 - 65536, 2**31 - 1): a 1024- or 512-wide scan's
# last step would take the loop's ``int`` counter to 2**31.
@helion.kernel(backend="metal", static_shapes=True)
def stats_near_int_max(
    x: torch.Tensor, peak: torch.Tensor, total: torch.Tensor
) -> None:
    m, n = x.shape
    for row in hl.tile(m):
        m_acc = hl.full([row], float("-inf"), dtype=torch.float32)
        for col in hl.tile(2**31 - 65536, 2**31 - 1):
            m_acc = torch.maximum(
                m_acc, x[row, col.index + (65536 - 2**31)].float().amax(-1)
            )
        s_acc = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(2**31 - 65536, 2**31 - 1):
            broadcast = m_acc.reshape([row, 1])  # pyrefly: ignore[no-matching-overload]
            shifted = x[row, col.index + (65536 - 2**31)].float() - broadcast
            s_acc = s_acc + torch.exp(shifted).sum(-1)
        peak[row] = m_acc
        total[row] = s_acc


# Both passes run over [1024, 1024 + 65536): the counted scan's matcher needs
# loops that start at 0.
@helion.kernel(backend="metal", static_shapes=True)
def stats_from_1024(x: torch.Tensor, peak: torch.Tensor, total: torch.Tensor) -> None:
    m, n = x.shape
    for row in hl.tile(m):
        m_acc = hl.full([row], float("-inf"), dtype=torch.float32)
        for col in hl.tile(1024, 1024 + 65536):
            m_acc = torch.maximum(m_acc, x[row, col.index + (-1024)].float().amax(-1))
        s_acc = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(1024, 1024 + 65536):
            broadcast = m_acc.reshape([row, 1])  # pyrefly: ignore[no-matching-overload]
            shifted = x[row, col.index + (-1024)].float() - broadcast
            s_acc = s_acc + torch.exp(shifted).sum(-1)
        peak[row] = m_acc
        total[row] = s_acc


@pytest.mark.parametrize(
    "kernel, extent, width",
    [
        (stats_near_int_max, 65535, None),
        (stats_from_1024, 64 * 1024, None),
        # [0, 2**31 - 600): past the 1024-wide scan's end bound, within the
        # 512-wide one's.
        (explicit_stats, 2**31 - 600, 512),
    ],
)
def test_counted_scan_default_needs_its_loop_bounds(
    kernel: helion.Kernel, extent: int, width: int | None
) -> None:
    meta = torch.device("meta")
    spec = kernel.bind(
        (
            torch.empty(256, extent, dtype=torch.bfloat16, device=meta),
            torch.empty(256, device=meta),
            torch.empty(256, device=meta),
        )
    ).env.config_spec
    # The strict seeds stay in the search either way.
    assert "metal_strict_row_scan" in spec.autotuner_heuristics
    assert ("metal_counted_row_scan" in spec.autotuner_heuristics) == bool(width)
    if width is not None:
        assert spec.compiler_default_config == helion.Config(
            block_sizes=[1, width, width],
            num_threads=[1, width, width],
            num_warps=width // 32,
        )


@pytest.mark.parametrize(
    "dtype, rows, extent, padding, strided, widths",
    # Cover both widths across packed, padded, overlapping and transposed
    # rows, plus the minimum row work and minimum extent checks.
    [
        (torch.bfloat16, 256, 64 * 1024, 0, False, (1024, 512)),
        (torch.float32, 257, 17 * 1024, 0, False, (1024, 512)),
        (torch.bfloat16, 256, 65 * 512, 0, False, (1024, 512)),
        # Width 512 is complete and would require a packed pitch.
        (torch.bfloat16, 256, 65 * 512, 8, False, (1024,)),
        (torch.bfloat16, 256, 64 * 1024 + 1, 7, False, (1024, 512)),
        (torch.bfloat16, 256, 64 * 1024 + 1, -1, False, ()),
        (torch.bfloat16, 256, 64 * 1024, 0, True, ()),
        (torch.bfloat16, 256, 16 * 1024, 0, False, ()),
        (torch.bfloat16, 64, 64 * 1024, 0, False, ()),
    ],
)
def test_strict_row_seed_supports_peelable_tails_and_promotes_a_full_group(
    dtype: torch.dtype,
    rows: int,
    extent: int,
    padding: int,
    strided: bool,
    widths: tuple[int, ...],
) -> None:
    stride = (1, rows) if strided else (extent + padding, 1)
    x = torch.empty_strided(
        (rows, extent), stride, dtype=dtype, device=torch.device("meta")
    )
    spec = explicit_stats.bind(
        (
            x,
            torch.empty(rows, device=torch.device("meta")),
            torch.empty(rows, device=torch.device("meta")),
        )
    ).env.config_spec
    assert ("metal_strict_row_scan" in spec.autotuner_heuristics) == bool(widths)
    for width in (1024, 512):
        seed = helion.Config(
            block_sizes=[1, width, width],
            num_threads=[1, width, width],
            num_warps=width // 32,
        )
        assert (seed in spec.compiler_seed_configs) == (width in widths)
        assert (spec.compiler_default_config == seed) == (widths[:1] == (width,))


@helion.kernel(backend="metal", static_shapes=True)
def explicit_stats_and_sum(
    x: torch.Tensor, peak: torch.Tensor, total: torch.Tensor, plain: torch.Tensor
) -> None:
    m, n = x.shape
    for row in hl.tile(m):
        m_acc = hl.full([row], float("-inf"), dtype=torch.float32)
        for col in hl.tile(n):
            m_acc = torch.maximum(m_acc, x[row, col].float().amax(-1))
        s_acc = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(n):
            broadcast = m_acc.reshape([row, 1])  # pyrefly: ignore[no-matching-overload]
            s_acc = s_acc + torch.exp(x[row, col].float() - broadcast).sum(-1)
        p_acc = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(n):
            p_acc = p_acc + x[row, col].float().sum(-1)
        peak[row] = m_acc
        total[row] = s_acc
        plain[row] = p_acc


def test_a_third_pass_defaults_to_the_reread_row() -> None:
    meta = torch.device("meta")
    spec = explicit_stats_and_sum.bind(
        (
            torch.empty(256, 64 * 1024, dtype=torch.bfloat16, device=meta),
            *(torch.empty(256, device=meta) for _ in range(3)),
        )
    ).env.config_spec
    assert "metal_strict_row_scan" in spec.autotuner_heuristics
    default = spec.compiler_default_config
    assert default is not None
    assert default.block_sizes == [1, 65536, 65536, 65536]
    assert default.num_threads == [0, 1024, 1024, 1024]
    assert default.num_warps == 32


@helion.kernel(backend="metal", static_shapes=True)
def _unrelated_max_and_sum(
    x: torch.Tensor, peak: torch.Tensor, total: torch.Tensor
) -> None:
    m, n = x.shape
    for row in hl.tile(m):
        m_acc = hl.full([row], float("-inf"), dtype=torch.float32)
        for col in hl.tile(n):
            m_acc = torch.maximum(m_acc, x[row, col].float().amax(-1))
        s_acc = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(n):
            s_acc = s_acc + x[row, col].float().sum(-1)
        peak[row] = m_acc
        total[row] = s_acc


def test_strict_row_seed_ignores_unrelated_sum() -> None:
    args = (
        torch.empty(
            (256, 64 * 1024), dtype=torch.bfloat16, device=torch.device("meta")
        ),
        torch.empty(256, device=torch.device("meta")),
        torch.empty(256, device=torch.device("meta")),
    )
    assert (
        "metal_strict_row_scan"
        not in _unrelated_max_and_sum.bind(args).env.config_spec.autotuner_heuristics
    )


@helion.kernel(backend="metal", static_shapes=True)
def _exp_sums_of_hidden_max(x: torch.Tensor, total: torch.Tensor) -> None:
    m, n = x.shape
    for row in hl.tile(m):
        m_acc = hl.full([row], float("-inf"), dtype=torch.float32)
        for col in hl.tile(n):
            m_acc = torch.maximum(m_acc, x[row, col].float().amax(-1))
        s_acc = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(n):
            broadcast = m_acc.reshape([row, 1])  # pyrefly: ignore[no-matching-overload]
            shifted = x[row, col].float() - broadcast
            s_acc = s_acc + torch.exp(shifted).sum(-1)
        total[row] = s_acc


def test_max_seen_only_through_exponents_keeps_both_scans() -> None:
    # The counted scans come with a visible max's replay proof. A softmax's
    # max moves without one: both loops and the input's binding stay.
    width = 128
    args = (
        torch.empty((2, 2 * width), dtype=torch.bfloat16, device=torch.device("cpu")),
        torch.empty(2, device=torch.device("cpu")),
    )
    config = helion.Config(
        block_sizes=[1, width, width],
        num_threads=[1, width, width],
        num_warps=width // 32,
    )
    msl = render_msl(_exp_sums_of_hidden_max, args, config)
    for axis in (1, 2):
        head = f"offset_{axis} < {2 * width}; offset_{axis} += _BLOCK_SIZE_{axis}"
        assert head in _loop(msl, axis)[0]
    assert "metal::isnan(m_acc)" not in msl
    assert "_carry_corrected" not in msl
    assert "device bfloat* x" in msl


def _loop(source: str, offset: int, n: int = 0) -> list[str]:
    lines = source.splitlines()
    starts = [
        i
        for i, line in enumerate(lines)
        if line.lstrip().startswith(f"for (int offset_{offset} =")
    ]
    start = starts[n]
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = next(
        i for i in range(start + 1, len(lines)) if lines[i] == " " * indent + "}"
    )
    return [line[indent:] for line in lines[start : end + 1]]


@pytest.mark.parametrize("width", [128, 256, 1024])
def test_counted_compensated_permutation_keeps_precise_exp_and_replay(
    width: int,
) -> None:
    args = (
        torch.empty((2, width * 2), dtype=torch.bfloat16, device=torch.device("cpu")),
        torch.empty(2, device=torch.device("cpu")),
        torch.empty(2, device=torch.device("cpu")),
    )
    config = helion.Config(
        block_sizes=[1, width, width],
        num_threads=[1, width, width],
        num_warps=width // 32,
    )
    with patch.object(metal_jit, "match_counted_pair", return_value=None):
        old = render_msl(explicit_stats, args, config)
    original_defer = metal_jit.defer_group_reductions

    def without_positive_compensation(*a, **kw):
        kw["compensate_positive_sum"] = None
        return original_defer(*a, **kw)

    with patch.object(
        metal_jit, "defer_group_reductions", without_positive_compensation
    ):
        generic = render_msl(explicit_stats, args, config)
    got = render_msl(explicit_stats, args, config)
    max_scan = _loop(got, 1)
    sum_scan = _loop(got, 2)
    assert "< 2; offset_1 += 1" in max_scan[0]
    assert "((2 * tid[0]) + offset_1)" in max_scan[1]
    assert "< 2; offset_2 += 1" in sum_scan[0]
    assert "((2 * tid[0]) + offset_2)" in sum_scan[1]
    assert _loop(got, 1, 1) == _loop(old, 1, 1)
    # Generic compensation is not a proof for transposing the denominator.
    assert f"(({width} * offset_2) + tid[0])" in _loop(generic, 2)[1]
    assert _loop(generic, 2)[2:] == _loop(old, 2)[2:]
    assert sum("metal::precise::exp" in line for line in sum_scan) == 1
    assert any("_corrected" in line and "_err" in line for line in sum_scan)
    assert "metal::isfinite" not in "\n".join(sum_scan)
    assert got.count("helion_red::group_sum(") == 1
    assert got.count("helion_red::group_sum_compensated") == 0
    assert generic.count("helion_red::group_sum_compensated") == 1


@pytest.mark.parametrize("width", [512, 1024])
def test_ragged_positive_scan_peels_one_tail_with_original_pitch(width: int) -> None:
    columns, pitch = 2 * width + 3, 2 * width + 8
    logits = torch.empty((2, pitch), dtype=torch.bfloat16, device=torch.device("cpu"))[
        :, :columns
    ]
    args = (
        logits,
        torch.empty(2, device=torch.device("cpu")),
        torch.empty(2, device=torch.device("cpu")),
    )
    cfg = helion.Config(
        block_sizes=[1, width, width],
        num_threads=[1, width, width],
        num_warps=width // 32,
    )
    with patch.object(metal_jit, "match_counted_pair", return_value=None):
        original = render_msl(explicit_stats, args, cfg)
    got = render_msl(explicit_stats, args, cfg)
    for axis in (1, 2):
        interior = _loop(got, axis)
        tail = _loop(got, axis, 1)
        assert f"offset_{axis} < 2; offset_{axis} += 1" in interior[0]
        assert f"((2 * tid[0]) + offset_{axis})" in interior[1]
        assert f"offset_{axis} = {2 * width}; offset_{axis} < {columns}" in tail[0]
        assert any(f"indices_{axis} < {columns}" in line for line in tail)
        assert all(f"indices_{axis} < {columns}" not in line for line in interior)
        assert any(f" * {pitch})" in line for line in interior)
    assert _loop(got, 1, 2) == _loop(original, 1, 1)
    assert "device bfloat* x" in got and "constant bfloat* x" not in got
    assert got.count("helion_red::group_sum(") == 1
    assert "_carry_corrected" in got


def test_observed_ragged_max_store_stays_between_replay_and_denominator() -> None:
    width, columns, pitch = 128, 259, 264
    x = torch.empty((2, pitch), dtype=torch.bfloat16, device=torch.device("cpu"))[
        :, :columns
    ]
    peak, total = (torch.empty(2, device=torch.device("cpu")) for _ in range(2))
    args = (x, peak, total, True)
    config = helion.Config(
        block_sizes=[1, width, width], num_threads=[1, width, width], num_warps=4
    )
    with patch.object(metal_jit, "match_counted_pair", return_value=None):
        original = render_msl(explicit_stats, args, config)
    result = render_msl(explicit_stats, args, config)
    store = next(
        line for line in original.splitlines() if "peak[" in line and " = " in line
    )
    assert result.count(store) == 1
    assert (
        result.index("metal::isnan(m_acc)")
        < result.index(store)
        < result.index("for (int offset_2")
    )
    assert _loop(result, 1, 2) == _loop(original, 1, 1)
    assert "offset_2 < 2; offset_2 += 1" in _loop(result, 2)[0]
    assert "_carry_corrected" in result
    assert "device float* peak" in result
    # A potential alias with either the input or the other writer must
    # prevent the observed-max specialization, including unclassified handles.
    for pair in ((0, 1), (1, 2)):
        with patch.object(
            metal_jit, "lane_arg_relations", return_value=((*pair, False),)
        ):
            rejected = render_msl(explicit_stats, args, config)
        assert "_carry_corrected" not in rejected
        assert "offset_2 < 259;" in _loop(rejected, 2)[0]


@pytest.mark.parametrize(
    "store,after",
    [
        ("tl.store(peak + row, m, row < 2)", ""),
        ("tl.store(peak + row, m, None, other=0)", ""),
        ("tl.store(peak + row, m + 1, None)", ""),
        ("tl.store(peak + row * 2, m, None)", ""),
        ("tl.store(peak + row, m, None)", "other = tl.load(peak + row, None)"),
        ("tl.store(peak + row, m, None)", "escaped = peak"),
        ("tl.store(peak + row, m, None)", "tl.store(peak + row, m, None)"),
        ("tl.atomic_add(peak + row, m)", ""),
    ],
)
def test_max_observer_must_be_one_direct_unmasked_write(store: str, after: str) -> None:
    stmts = ast.parse(f"row = tgid[0]\n{store}\n{after}").body
    assert isinstance(observed := stmts[1], ast.Expr)
    assert _row_max_store(observed, "m", stmts[:1], stmts, frozenset({"peak"})) is None


def test_possible_writer_overlap_never_nominates_compensated_scan() -> None:
    config = helion.Config(
        block_sizes=[1, 128, 128], num_threads=[1, 128, 128], num_warps=4
    )
    args = (
        torch.empty((2, 256), dtype=torch.bfloat16, device=torch.device("cpu")),
        torch.empty(2, device=torch.device("cpu")),
        torch.empty(2, device=torch.device("cpu")),
    )
    with patch.object(metal_jit, "lane_arg_relations", return_value=((0, 1, False),)):
        result = render_msl(explicit_stats, args, config)
    denominator = _loop(result, 2)[1]
    assert "_carry_corrected" not in denominator
    assert "_carry_err" not in denominator
    assert "(offset_2 + tid[0])" in denominator


_PAIR = """
row = tgid[0]
m = float(float('-inf'))
for i in tl.range(0, 64, 32):
    c = i + tid[0]
    a = static_cast(float, tl.load(x + (row * 64 + c), None))
    mx = static_cast(float, helion_red.group_max(ms, scratch_m, static_cast(float, a), tid, 0, 32, _TG_SIZE_X, _TG_SIZE_Y, _TG_SIZE_Z))
    m = c10.metal.max(m, mx)
s = float(0.0)
for j in tl.range(0, 64, 32):
    d = j + tid[0]
    b = static_cast(float, tl.load(x + (row * 64 + d), None))
    e = metal.precise.exp(b - m)
    ss = static_cast(float, helion_red.group_sum(xs, scratch_s, static_cast(float, e), tid, 0, 32, _TG_SIZE_X, _TG_SIZE_Y, _TG_SIZE_Z))
    s = s + ss
"""


def _match(source):
    stmts = ast.parse(source).body
    maximum = next(s for s in stmts if isinstance(s, ast.For))
    return match_counted_pair(
        stmts,
        maximum,
        "m",
        32,
        lambda s: ast.unparse(s.iter) == "tl.range(0, 64, 32)",
        lambda c: ast.unparse(c.args[5]) == "32",
    )


def test_match_requires_identical_lane_independent_numerator_and_bounds() -> None:
    assert _match(_PAIR) is not None
    for changed in (
        _PAIR.replace("metal.precise.exp", "metal.fast.exp"),
        _PAIR.replace("metal.precise.exp(b - m)", "metal.precise.exp(b / m)"),
        _PAIR.replace("metal.precise.exp(b - m)", "b - m"),
        _PAIR + "escaped = b\n",
        _PAIR.replace("row * 64 + d", "row * 64 + (2 * d)"),
        _PAIR.replace("row * 64 + d", "row * 64 + d", 1).replace(
            "for j in tl.range(0, 64, 32)", "for j in tl.range(0, 65, 32)"
        ),
        _PAIR.replace("    a =", "    row = tid[0]\n    a ="),
        _PAIR.replace("tid, 0, 32, _TG_SIZE_X", "tid, 0, 16, _TG_SIZE_X"),
        _PAIR.replace("    mx =", "    a = a + tid[0]\n    mx =").replace(
            "    e =", "    b = b + tid[0]\n    e ="
        ),
    ):
        assert _match(changed) is None


def test_compensation_fact_does_not_transfer_to_a_loop_with_same_name() -> None:
    plan = _match(_PAIR)
    assert plan is not None
    # Same source text, independent For objects. The real loop identity that
    # emitted compensation is the only fact that authorizes transposition.
    clone = ast.parse(_PAIR).body
    plan.lower(clone, {plan.denominator_loop})
    j = [s for s in clone if isinstance(s, ast.For)][1]
    assert ast.unparse(j.body[0]) == "d = 32 * j + tid[0]"


def _kahan_model(terms: torch.Tensor) -> torch.Tensor:
    # The same FP32 recurrence as the source, followed by one grouped sum.
    carry = torch.zeros_like(terms[0])
    error = torch.zeros_like(carry)
    for term in terms:
        corrected = term - error
        after = carry + corrected
        error = (after - carry) - corrected
        carry = after
    return carry.sum()


def test_positive_kahan_model_retains_tiny_exp_terms() -> None:
    terms = torch.full(
        (256, 1024), 2.0**-25, dtype=torch.float32, device=torch.device("cpu")
    )
    terms[0].fill_(1.0)
    plain = torch.zeros_like(terms[0])
    for term in terms:
        plain = plain + term
    reference = terms.double().sum().item()
    actual = _kahan_model(terms).item()
    assert abs(actual - reference) <= 2.0**-24 * reference
    assert abs(plain.sum().item() - reference) > 5e-6 * reference


@pytest.mark.parametrize("exceptional", [float("inf"), -float("inf"), float("nan")])
def test_normalized_nonfinite_row_poisons_compensated_sum(exceptional: float) -> None:
    fill = -float("inf") if exceptional == -float("inf") else -1.0
    row = torch.full((2, 32), fill, dtype=torch.float32, device=torch.device("cpu"))
    row[-1, -1] = exceptional
    terms = (row - row.amax()).exp()
    assert torch.isnan(terms.sum())
    assert torch.isnan(_kahan_model(terms))


def test_counted_indices_cover_same_columns_but_sum_keeps_lane_order() -> None:
    width, trips = 32, 7
    assert sorted(
        trips * lane + i for i in range(trips) for lane in range(width)
    ) == list(range(width * trips))
    for lane in range(width):
        old = [offset + lane for offset in range(0, width * trips, width)]
        new = [width * i + lane for i in range(trips)]
        assert old == new
