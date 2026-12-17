from __future__ import annotations

import ast
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from test._cute_grouped_gemm_split_sizes import _device_split_sizes_kernel
from test.cute_population_contracts import _target
from test.test_cute_grouped_d_shift import _plans
from test.test_cute_grouped_mn_224 import _args
from test.test_cute_grouped_mn_224 import _grouped
from test.test_cute_grouped_mn_224 import _profile

import helion
from helion._compiler.cute import cute_mma
from helion._compiler.cute.grouped_panel_raster import GROUPED_MIXED_ROWS_KEY
from helion._compiler.cute.grouped_panel_raster import grouped_device_panel_index_domain
from helion._compiler.cute.grouped_panel_raster import grouped_mixed_row_tile
from helion._testing import cute_epilogue
from helion._testing import cute_worklist_program
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.cute.launcher import _validate_tcgen05_grouped_device_split_sizes

pytestmark = pytest.mark.cpu_only


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    index_dtype=torch.int32,
)
def _grouped_held(
    a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """``_grouped`` without its parameter with a default: no bind of a
    kernel with a default is held, and what is added to a worklist (the
    mixed rows of a panel) is offered to a bind that is held. It names
    32-bit row indices: no bind is held under 64-bit ones."""
    m, k = a.shape
    groups, n, _ = b.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for expert, rows, columns in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        group = expert.index.sum()
        start = offsets[group]
        length = offsets[group + 1] - start
        indices = start + rows.index
        valid = rows.index < length
        acc = hl.zeros([rows, columns], dtype=torch.float32)
        for inner in hl.tile(k, block_size=bk):
            left = hl.load(a, [indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, b[group, columns, inner].T)
        hl.store(out, [indices, columns], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


def _config(swizzle=8, cluster_n=1):
    config = _profile(depth=2)
    config.config["tcgen05_l2_swizzle_size"] = swizzle
    config.config["tcgen05_cluster_n"] = cluster_n
    if cluster_n == 2:
        config.config["tcgen05_grouped_worklist_mma_n"] = 128
    return config


def _emit(config, args=None):
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        if args is None:
            args = _args()
            if config.get("tcgen05_cluster_n", 1) == 2:
                args = (
                    torch.empty((768, 256), dtype=torch.bfloat16),
                    args[1],
                    torch.arange(9, dtype=torch.int64) * 96,
                )
        bound = cpu_bind(_grouped, args)
        assert (
            bound.config_spec._cute_tcgen05_config.grouped_device_mn_swizzle_supported
        )
        normalized = bound.config_spec.normalized_config(config)
        assert (
            normalized["tcgen05_l2_swizzle_size"] == config["tcgen05_l2_swizzle_size"]
        )
        assert normalized.block_sizes[2] == 64
        return bound.to_code(normalized)


def _emit_held(config, args):
    """``_emit`` for ``_grouped_held``. A function of this module's own:
    other modules import ``_emit``, which stays as it was."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_grouped_held, args)
        assert (
            bound.config_spec._cute_tcgen05_config.grouped_device_mn_swizzle_supported
        )
        return bound.to_code(bound.config_spec.normalized_config(config))


def _panel_block(source):
    tree = ast.parse(source)
    local_name = "tcgen05_grouped_panel_local_index"
    leader = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(statement, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == local_name
                for target in statement.targets
            )
            for statement in node.body
        )
    )
    start = next(
        index
        for index, node in enumerate(leader.body)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == local_name
            for target in node.targets
        )
    )
    stop = next(
        index
        for index in range(start, len(leader.body))
        if isinstance(leader.body[index], ast.Assign)
        and isinstance(leader.body[index].targets[0], ast.Subscript)
    )
    # Panel decoding is dominated by the SDK's valid matched-group loop and
    # happens before the first mailbox write, so zero-tile groups never divide.
    assert any(
        isinstance(node, ast.While)
        and ast.unparse(node.test).endswith(".is_valid_tile")
        and leader in node.body
        for node in ast.walk(tree)
    )
    return ast.Module(body=leader.body[start:stop], type_ignores=[])


@pytest.mark.parametrize("cluster_n", [1, 2])
@pytest.mark.parametrize("swizzle", [2, 4, 8, 16])
def test_actual_decoder_is_a_complete_peer_preserving_bijection(cluster_n, swizzle):
    original = cute_mma.CuteTcgen05GroupedPlan

    def dynamic_plan(*args, **kwargs):
        return replace(original(*args, **kwargs), device_n_size=None)

    with patch.object(cute_mma, "CuteTcgen05GroupedPlan", side_effect=dynamic_plan):
        source = _emit(_config(swizzle, cluster_n))
    block = compile(_panel_block(source), "<actual bounded panel>", "exec")
    bm, bn = 256, 128 if cluster_n == 2 else 224
    # Includes a single panel, a short last panel, a one-row tail, and multiple
    # empty groups between live groups. Nonzero prefixes test SDK state reuse.
    for m_clusters in (1, 2, 3, 7, 16):
        for n_clusters in (1, 2, 3, 7, 9, 17):
            previous = 193
            rows = (m_clusters - 1) * bm + 1
            columns = n_clusters * bn * cluster_n
            observed = set()
            for local in range(m_clusters * n_clusters):
                for peer in range(cluster_n):
                    values = {
                        "cutlass": SimpleNamespace(Int32=int, min=min),
                        "tcgen05_grouped_selected_sched": SimpleNamespace(
                            _current_work_linear_idx=previous + local,
                            search_state=SimpleNamespace(
                                tile_count_prev_group=previous
                            ),
                        ),
                        "tcgen05_grouped_selected_group_search_result": SimpleNamespace(
                            problem_shape_m=rows, problem_shape_n=columns
                        ),
                        "tcgen05_grouped_selected_cta_tile_idx_m": local % m_clusters,
                        "tcgen05_grouped_selected_cta_tile_idx_n": (local // m_clusters)
                        * cluster_n
                        + peer,
                    }
                    exec(block, values)
                    m = values["tcgen05_grouped_selected_cta_tile_idx_m"]
                    n = values["tcgen05_grouped_selected_cta_tile_idx_n"]
                    assert 0 <= m < m_clusters and 0 <= n < n_clusters * cluster_n
                    assert n % cluster_n == peer
                    assert (m, n) not in observed
                    observed.add((m, n))
            assert observed == {
                (m, n) for m in range(m_clusters) for n in range(n_clusters * cluster_n)
            }


def test_uniform_two_by_seven_order_matches_baseline_along_n_panel():
    block = compile(
        _panel_block(_emit(_config(), _args(n=1536))), "<uniform panel>", "exec"
    )
    order = []
    for local in range(14):
        values = {
            "cutlass": SimpleNamespace(Int32=int, min=min),
            "tcgen05_grouped_selected_sched": SimpleNamespace(
                _current_work_linear_idx=local,
                search_state=SimpleNamespace(tile_count_prev_group=0),
            ),
            "tcgen05_grouped_selected_group_search_result": SimpleNamespace(
                problem_shape_m=512, problem_shape_n=1536
            ),
            "tcgen05_grouped_selected_cta_tile_idx_m": local % 2,
            "tcgen05_grouped_selected_cta_tile_idx_n": local // 2,
        }
        exec(block, values)
        order.append(
            (
                values["tcgen05_grouped_selected_cta_tile_idx_m"],
                values["tcgen05_grouped_selected_cta_tile_idx_n"],
            )
        )
    assert order == [(m, n) for m in range(2) for n in range(7)]


def test_mixed_row_order_takes_every_row_tile_once_from_alternate_halves():
    for row_tiles in range(1, 41):
        order = [grouped_mixed_row_tile(p, row_tiles) for p in range(row_tiles)]
        assert sorted(order) == list(range(row_tiles))
        first = (row_tiles + 1) // 2
        assert order[0::2] == list(range(first))
        assert order[1::2] == list(range(first, row_tiles))


# 3 cases, the three forms of the panel decoder on seven column tiles: the
# general panels (two column tiles a panel), two panels (four and three) and
# one panel of every column tile.
@pytest.mark.parametrize("swizzle", [2, 4, 8])
def test_mixed_rows_permute_the_row_tiles_of_every_panel_form(swizzle):
    """``tcgen05_grouped_mixed_rows`` maps the row index a panel decoded onto
    the mixed order: the same tiles, every one once, and where a panel walks
    its rows upwards consecutive rows of it come from the two halves of the
    group in turn. A config that omits the option, or sets it False, is the
    panel's own source. The order is offered to a bind that is held
    (``_grouped_held``)."""
    config = _config(swizzle)
    plain = _emit_held(config, _args(n=1536))
    config.config[GROUPED_MIXED_ROWS_KEY] = False
    assert _emit_held(config, _args(n=1536)) == plain
    config.config[GROUPED_MIXED_ROWS_KEY] = True
    source = _emit_held(config, _args(n=1536))
    order = [line for line in source.splitlines() if line not in plain.splitlines()]
    # The two lines of the mixed order, and the wrapper plans, whose worklist
    # names the type of its layout where its rows are mixed
    # (``device_layout_dtype``).
    (first, _second, plans) = order
    assert "tcgen05_grouped_mixed_m_clusters" in first
    assert "'device_layout_dtype'" in plans and "'device_layout_dtype'" not in plain
    block = compile(_panel_block(source), "<mixed panel>", "exec")
    unmixed = compile(_panel_block(plain), "<panel>", "exec")
    n_clusters = 7
    for m_clusters in (1, 2, 3, 7, 16):
        rows = (m_clusters - 1) * 256 + 1
        observed = []
        for local in range(m_clusters * n_clusters):
            tiles = []
            for code in (unmixed, block):
                values = {
                    "cutlass": SimpleNamespace(Int32=int, min=min),
                    "tcgen05_grouped_selected_sched": SimpleNamespace(
                        _current_work_linear_idx=41 + local,
                        search_state=SimpleNamespace(tile_count_prev_group=41),
                    ),
                    "tcgen05_grouped_selected_group_search_result": SimpleNamespace(
                        problem_shape_m=rows, problem_shape_n=1536
                    ),
                    "tcgen05_grouped_selected_cta_tile_idx_m": local % m_clusters,
                    "tcgen05_grouped_selected_cta_tile_idx_n": local // m_clusters,
                }
                exec(code, values)
                tiles.append(
                    (
                        values["tcgen05_grouped_selected_cta_tile_idx_m"],
                        values["tcgen05_grouped_selected_cta_tile_idx_n"],
                    )
                )
            (row, column), mixed = tiles
            assert mixed == (grouped_mixed_row_tile(row, m_clusters), column)
            observed.append(mixed)
        assert sorted(observed) == [
            (m, n) for m in range(m_clusters) for n in range(n_clusters)
        ]
        if swizzle == 8:
            # One panel: a row tile's column tiles, then the next row tile's.
            assert observed == [
                (grouped_mixed_row_tile(p, m_clusters), n)
                for p in range(m_clusters)
                for n in range(n_clusters)
            ]


def test_mixed_rows_need_a_named_panel_of_an_mn_worklist():
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_grouped_held, _args())
        for refused, reason in (
            # the worklist's own order
            ({"tcgen05_l2_swizzle_size": 1}, "names a panel"),
            # not a boolean
            ({GROUPED_MIXED_ROWS_KEY: 1}, "must be a boolean"),
        ):
            config = _config()
            config.config[GROUPED_MIXED_ROWS_KEY] = True
            config.config.update(refused)
            with pytest.raises(InvalidConfig, match=reason):
                bound.to_code(config)
        # The adaptive pair names a panel too: the rows of either width.
        config = _config(swizzle=1)
        config.config.update(
            {
                "tcgen05_grouped_l2_swizzle_alternate": 4,
                "tcgen05_grouped_l2_swizzle_mn_ratio": 1,
                GROUPED_MIXED_ROWS_KEY: True,
            }
        )
        source = bound.to_code(bound.config_spec.normalized_config(config))
        assert "tcgen05_grouped_mixed_m_clusters" in source
        # The search keeps the order to worklists that place their rows.
        state = bound.config_spec._cute_tcgen05_config
        assert not state.grouped_row_placement
        assert GROUPED_MIXED_ROWS_KEY not in bound.config_spec.default_config().config
        # A sample that lost its panel loses the order with it.
        repaired = dict(_config(swizzle=1).config)
        repaired[GROUPED_MIXED_ROWS_KEY] = True
        bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert GROUPED_MIXED_ROWS_KEY not in repaired


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_live_offset_metadata_remains_device_read_and_runtime_plan_is_checked(dtype):
    args = _args(dtype=dtype)
    source = _emit(_config(), args)
    plan, ab, output = _plans(source)
    assert plan["device_panel_swizzle"] is True
    assert plan["immutable_ab_tensormaps"] is True
    assert ab["full_allocation_b_rank3"] is True
    assert output["bounded_output_shift"] is True
    assert "StaticPersistentGroupTileScheduler.create" in source
    assert "tcgen05_grouped_problem_sizes_smem_ptr" in source
    with forbid_cuda_work():
        _validate_tcgen05_grouped_device_split_sizes(plan, args[2])
        for bad in (
            {"device_panel_swizzle": False},
            {"cluster_n": 2},
            {"orientation": "nm"},
        ):
            with pytest.raises(BackendUnsupported):
                _validate_tcgen05_grouped_device_split_sizes(plan | bad, args[2])


def test_default_swizzle_one_preserves_the_original_emission():
    config = _config(swizzle=1)
    explicit = _emit(config)
    config.config.pop("tcgen05_l2_swizzle_size")
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_grouped, _args())
        omitted = bound.to_code(config)
    assert omitted == explicit
    assert "tcgen05_grouped_panel_local_index" not in omitted
    assert "device_panel_swizzle" not in omitted


def test_empty_and_skewed_offsets_remain_live_inputs_to_the_same_generated_code():
    config = _config()
    uniform = _args(dtype=torch.int64)
    empty = (*uniform[:2], torch.zeros(9, dtype=torch.int64))
    skewed = (
        *uniform[:2],
        torch.tensor([0, 0, 1, 129, 257, 385, 513, 639, 640], dtype=torch.int64),
    )
    assert _emit(config, uniform) == _emit(config, empty) == _emit(config, skewed)


def test_quad_global_m_edge_keeps_the_existing_split_scheduler_guard():
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_grouped, _args())
        with pytest.raises(BackendUnsupported, match="split full/fringe scheduler"):
            bound.to_code(_config(cluster_n=2))


@pytest.mark.parametrize("variant", [1, 2, 3])
def test_noncanonical_loop_cannot_claim_device_swizzle(variant):
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_grouped, (*_args(), variant))
        assert not bound.config_spec._cute_tcgen05_config.grouped_device_mn_swizzle_supported
        with pytest.raises((InvalidConfig, BackendUnsupported)):
            bound.to_code(_config())


def test_split_sizes_and_nm_stay_on_their_existing_raster_routes():
    args = list(_args())
    args[2] = torch.full((8,), 80, dtype=torch.int32)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_device_split_sizes_kernel, tuple(args))
        assert not bound.config_spec._cute_tcgen05_config.grouped_device_mn_swizzle_supported
        with pytest.raises(InvalidConfig):
            bound.to_code(_config())
        bound = cpu_bind(_grouped, _args())
        config = _config()
        config.config["tcgen05_grouped_worklist_orientation"] = "nm"
        with pytest.raises(InvalidConfig):
            bound.to_code(config)


def test_incomplete_cluster_n_and_invalid_index_domains_are_rejected():
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(
            _grouped,
            (
                torch.empty((768, 256), dtype=torch.bfloat16),
                torch.empty((8, 160, 256), dtype=torch.bfloat16),
                torch.arange(9, dtype=torch.int32) * 96,
            ),
        )
        with pytest.raises(BackendUnsupported, match="mn_complete_n_clusters"):
            bound.to_code(_config(cluster_n=2))
        bound = cpu_bind(_grouped, _args())
        with (
            patch.object(
                cute_mma, "grouped_device_panel_index_domain", return_value=False
            ),
            pytest.raises(BackendUnsupported, match="bounded Int32 cluster prefixes"),
        ):
            bound.to_code(_config())
    assert grouped_device_panel_index_domain(16, 8192, 1536, 256, 224, 1)
    for values in (
        (0, 640, 512, 256, 224, 1),
        (8, 0, 512, 256, 224, 1),
        (1, 2**31 - 1, 1, 256, 224, 1),
        (2**31 - 1, 1, 2, 1, 1, 1),
        (8, 2**20, 2**12, 256, 224, 1),
    ):
        assert not grouped_device_panel_index_domain(*values)


def test_worklist_that_stores_a_program_names_its_panel():
    """The order of a group's tiles is as free when the epilogue's lanes
    compute what they store: under the worklist proof the panel policies
    need, an M,N worklist that stores a program takes a panel width, and at a
    panel of every column tile a row tile's column tiles go first.  The
    policies are neither searched nor seeded for it."""
    program = cute_worklist_program
    local = "tcgen05_grouped_panel_local_index"
    with cute_epilogue.gb300_render_target():
        bound = program.gated_fresh._bind_isolated((*program.operands()[:3], "swiglu"))
        state = bound.config_spec._cute_tcgen05_config
        assert state.grouped_worklist_program
        assert state.grouped_program_mn_panel_supported
        assert not state.grouped_device_mn_swizzle_supported
        default, panel = (
            bound.to_code(
                program.worklist_config("mn", **options), output_origin_lines=False
            )
            for options in ({}, {"tcgen05_l2_swizzle_size": 32})
        )
        for refused in (
            program.worklist_config("nm", tcgen05_l2_swizzle_size=32),
            program.worklist_config("mn", tcgen05_grouped_l2_swizzle_alternate=2),
        ):
            with pytest.raises(InvalidConfig):
                bound.to_code(refused)
        # A caller's output is not proved disjoint from what the tiles read:
        # no panel policy is searched for it, and a config that names a panel
        # takes it behind the launch guard, which the own order does not need.
        caller = program.gated._bind_isolated(
            (*program.operands(n=512, width=256), "swiglu")
        )
        guarded = caller.config_spec._cute_tcgen05_config
        assert guarded.grouped_worklist_program
        assert not guarded.grouped_program_mn_panel_supported
        assert guarded.grouped_named_mn_panel_supported
        own, named = (
            caller.to_code(
                program.worklist_config("mn", **options), output_origin_lines=False
            )
            for options in ({}, {"tcgen05_l2_swizzle_size": 32})
        )
        assert local in named and local not in own
        alias = [
            [plan for plan in _plans(code) if plan["kind"] == "helion_mma_dag_alias"]
            for code in (named, own)
        ]
        assert [len(plans) for plans in alias] == [1, 0]
    assert program.WORKLIST_PROGRAM in default
    assert local not in default
    row, column = [line.strip() for line in panel.splitlines() if local in line][-2:]
    # 512 columns in tiles of 224: three column tiles a row tile.
    selected = "tcgen05_grouped_selected_cta_tile_idx"
    assert row == f"{selected}_m = {local} // cutlass.Int32(3)"
    assert column.startswith(f"{selected}_n = {local} % cutlass.Int32(3)")
