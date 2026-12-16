from __future__ import annotations

import ast
from copy import deepcopy
import json
from textwrap import dedent
from types import SimpleNamespace
from typing import Annotated
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

from test._cute_grouped_gemm_split_sizes import _device_offsets_kernel
from test._cute_grouped_gemm_split_sizes import _device_split_sizes_kernel
from test.cute_population_contracts import _target

import helion
from helion._compiler.cute.cute_mma import _first_config_dependent_eviction_slot
from helion._compiler.cute.grouped_d_shift import bounded_d_shift_index_domain
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_d_shift_gate import d_shift_proposals
from helion._testing.cute_flash import seeds_per_codegen_branch
from helion._testing.cute_grouped_gemm import _observed_logical_k
from helion._testing.cute_grouped_gemm import grouped_d_shift_args as _args
from helion._testing.cute_grouped_gemm import grouped_d_shift_config as _config
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.llm.configs import parse_response_configs
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.cute.launcher import _append_cute_wrapper_plan
from helion.runtime.cute.launcher import _cute_dynamic_tensormap_contexts
from helion.runtime.cute.launcher import _validate_tcgen05_grouped_device_split_sizes
from helion.runtime.cute.launcher import _validate_tcgen05_grouped_dynamic_ab_tensormaps

# The launches at the end of the module carry the ``cuda`` marker and stay
# in the GPU lane; no other test of the module needs a device.
pytestmark = pytest.mark.cpu_only

KEY = "tcgen05_grouped_d_shift"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _unsafe_output(
    a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor, variant: int
) -> torch.Tensor:
    hl.specialize(variant)
    m, k = a.shape
    groups, n, _ = b.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = (
        a
        if variant == 0
        else torch.empty_strided((m, n), (n + 32, 1), dtype=a.dtype, device=a.device)
    )
    for group_tile, rows, columns in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        group = group_tile.index.sum()
        start = offsets[group]
        length = offsets[group + 1] - start
        row = start + rows.index
        valid = rows.index < length
        acc = hl.zeros([rows, columns], dtype=torch.float32)
        for inner in hl.tile(k, block_size=bk):
            left = hl.load(a, [row, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, b[group, columns, inner].T)
        hl.store(out, [row, columns], acc, extra_mask=valid[:, None])
    return out


def _plans(source: str):
    return next(
        ast.literal_eval(node.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Attribute)
        and node.targets[0].attr == "_helion_cute_wrapper_plans"
    )


def _assignment(tree: ast.AST, name: str):
    return next(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == name
    )


def _value(expression: ast.expr, values):
    return eval(
        compile(ast.Expression(expression), "<bounded TMA coordinate>", "eval"),
        {"cutlass": SimpleNamespace(Int32=int, Int64=int)},
        values,
    )


# 12 cases: each worklist orientation emits its own TMA store atom and
# coordinate order, each metadata kind is a different kernel (offsets, split
# sizes, fp32 output), and each metadata dtype loads the row bounds differently.
@pytest.mark.parametrize("orientation", ["mn", "nm"])
@pytest.mark.parametrize("kind", ["offsets", "sizes", "fp32"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_fixed_bounded_d_view_and_live_coordinates_mask_exact_rows(
    orientation: str, kind: str, dtype: torch.dtype
) -> None:
    kernel = {
        "offsets": _device_offsets_kernel,
        "sizes": _device_split_sizes_kernel,
        "fp32": _observed_logical_k,
    }[kind]
    args = _args(kind, dtype)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        assert bound.config_spec._cute_tcgen05_config.grouped_d_shift_supported
        config = bound.config_spec.normalized_config(_config(orientation))
        source = bound.to_code(config)
        assert config.block_sizes[2] == 64
        if kind == "fp32":
            assert bound.config_spec.block_sizes[2].declared_max_size == 64
    tree = ast.parse(source)
    grouped, ab, output = _plans(source)
    assert grouped["bounded_output_shift"] is True
    assert grouped["immutable_ab_tensormaps"] is True
    assert not grouped.get("dynamic_d_tensormap")
    assert "ab_tensormaps_arg" not in grouped
    assert "tcgen05_grouped_ab_tensormaps" not in source
    assert "TensorMapManager" not in source
    assert "update_tensormap" not in source
    assert "selected_valid_row_mask" not in source
    _validate_tcgen05_grouped_device_split_sizes(grouped, args[2])
    with patch(
        "helion.runtime.cute.launcher._tcgen05_grouped_dynamic_ab_tensor_arg",
        side_effect=lambda plan, values, key, operand: args[
            0 if key == "lhs_idx" else 1
        ],
    ):
        _validate_tcgen05_grouped_dynamic_ab_tensormaps(grouped, args)
    with patch(
        "helion.runtime.cute.launcher._cuda_stream_capture_context",
        side_effect=AssertionError("no mutable TensorMaps need a stream context"),
    ):
        assert (
            _cute_dynamic_tensormap_contexts(
                SimpleNamespace(_helion_cute_wrapper_plans=[grouped]), args
            )
            == ()
        )

    body, call_args = [], []
    _append_cute_wrapper_plan(body, call_args, output)
    wrapper = ast.parse(dedent("\n".join(body)))
    make_tensor = _assignment(
        wrapper,
        "tcgen05_tma_store_atom_d_nm"
        if orientation == "nm"
        else "tcgen05_tma_store_atom_gmem_mnl",
    )
    d_idx = output["d_idx"]
    values = {
        f"arg{d_idx}": SimpleNamespace(iterator=100000000),
        f"arg{d_idx}_shape0": 640,
        f"arg{d_idx}_shape1": 512,
        f"arg{d_idx}_stride0": 512,
        f"arg{d_idx}_stride1": 1,
    }
    assert _value(make_tensor.args[0], values) == 100000000 - 640 * 512
    layout = next(kw.value for kw in make_tensor.keywords if kw.arg == "layout")
    shape = _value(layout.args[0], values)
    stride = _value(
        next(kw.value for kw in layout.keywords if kw.arg == "stride"), values
    )
    assert shape == ((512, 640, 641) if orientation == "nm" else (640, 512, 641))
    assert stride == ((1, 512, 512) if orientation == "nm" else (512, 1, 512))
    shift = _assignment(tree, "tcgen05_bounded_output")
    tile = _assignment(tree, "tcgen05_gC")
    assert ast.unparse(shift.func) == "cute.domain_offset"
    assert ast.unparse(tile.args[0]) == "tcgen05_bounded_output"
    row_axis = 1 if orientation == "nm" else 0
    # Evaluate the emitted expressions against the original allocation and the
    # literal frontend's clipped intervals, including empty/negative/tail starts.
    for raw_start, raw_length in [
        (-64, 192),
        (0, 0),
        (1, 1),
        (1, 128),
        (129, 511),
        (639, 256),
        (640, 1),
        (641, 1),
    ]:
        start = min(max(raw_start, 0), 640)
        end = min(max(raw_start + min(max(raw_length, 0), 640), 0), 640)
        length = max(end - start, 0)
        for tile_m in range(6):
            for local_row in (0, 1, 63, 64, 127):
                for column in (0, 255, 511):
                    coordinates = list(
                        _value(
                            shift.args[0],
                            {
                                "tcgen05_grouped_problem_m": length,
                                "tcgen05_grouped_global_m_start": start,
                            },
                        )
                    )
                    tile_coordinates = _value(
                        tile.args[2],
                        {
                            "tcgen05_grouped_cta_tile_idx_m": tile_m,
                            "tcgen05_grouped_cta_tile_idx_n": column
                            // ab["bn" if orientation == "mn" else "bm"],
                        },
                    )
                    coordinates[row_axis] += (
                        tile_coordinates[row_axis] * 128 + local_row
                    )
                    feature_tile = ab["bn" if orientation == "mn" else "bm"]
                    coordinates[1 - row_axis] += (
                        tile_coordinates[1 - row_axis] * feature_tile
                        + column % feature_tile
                    )
                    valid = all(
                        0 <= coord < extent
                        for coord, extent in zip(coordinates, shape, strict=True)
                    )
                    row = tile_m * 128 + local_row
                    assert valid == (row < length)
                    address = (
                        100000000
                        - 640 * 512
                        + sum(c * s for c, s in zip(coordinates, stride, strict=True))
                    )
                    if valid:
                        assert address == 100000000 + (start + row) * 512 + column


@pytest.mark.parametrize("orientation", ["mn", "nm"])
def test_default_off_matches_the_original_source(orientation: str) -> None:
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_observed_logical_k, _args("fp32", torch.int32))
        config = _config(orientation)
        config.config.pop(KEY)
        explicit_off = deepcopy(config)
        explicit_off.config[KEY] = False
        assert bound.to_code(config) == bound.to_code(explicit_off)
        generated = bound.to_code(config)
        assert "TensorMapManager" in generated
        assert "bounded_output_shift" not in generated


@pytest.mark.parametrize("derived", [False, True])
def test_folded_load_precedes_only_later_operand_policy_sites(derived: bool) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def conditional(
        x: torch.Tensor, metadata: torch.Tensor, computed: Annotated[bool, hl.constexpr]
    ) -> torch.Tensor:
        out = torch.empty_like(x)
        width = hl.register_tunable("width", PowerOfTwoFragment(32, 128, 32))
        for rows in hl.tile(
            x.size(0), block_size=helion.next_power_of_2(width) if computed else None
        ):
            value = metadata[rows]
            if rows.block_size > 64:
                value = value + metadata[rows]
            out[rows] = x[rows] * value
        return out

    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        inputs = (torch.empty(256), torch.empty(256))
        bound = cpu_bind(conditional, (*inputs, derived))
        with bound.env, bound.host_function:
            assert (
                _first_config_dependent_eviction_slot(bound.host_function.device_ir)
                == 1
            )
        facts = bound.config_spec.memory_op_facts
        assert [
            (op.tensor_name, op.eviction_index) for op in facts if op.kind == "load"
        ] == [("metadata", 0), ("metadata", 1), ("x", 2)]
        if derived:
            assert [
                bound.to_code(helion.Config(width=w)).count("metadata.iterator +")
                for w in (32, 128)
            ] == [1, 2]


@pytest.mark.parametrize("orientation", ["mn", "nm"])
def test_grouped_tma_cache_policy_follows_logical_operand(orientation: str) -> None:
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_observed_logical_k, _args("fp32", torch.int32))
        config = _config(orientation)
        assert "_cute_tma_l2_" not in bound.to_code(config)
        sites = bound.config_spec.load_eviction_policies.length
        # The two offset reads precede the matrix operands in the program.
        policies = [""] * (sites - 2) + [
            "l2_last",
            "streaming",
        ]
        # This float32 diagnostic graph accepts a specified grouped config but
        # its flat search cannot choose that worklist.
        dimensions = {dim.name for dim in bound.config_spec.iter_search_dimensions()}
        assert "tcgen05_grouped_mode" not in dimensions
        assert "load_eviction_policies" not in dimensions
        key = "load_eviction_policies"
        assert key not in config.config
        candidates = parse_response_configs(
            json.dumps(
                {
                    "configs": [
                        {key: 7},
                        {key: ["streaming", 7]},
                        {key: "streaming"},
                        {key: policies},
                    ]
                }
            ),
            config_spec=bound.config_spec,
            default_config_dict=config.config,
            log=Mock(),
        )
        assert [candidate.get(key) for candidate in candidates] == [
            "streaming",
            policies,
        ]
        generated = bound.to_code(candidates[1])
    observed = {
        (ast.unparse(node.args[0]), ast.unparse(kw.value))
        for node in ast.walk(ast.parse(generated))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "cute.copy"
        for kw in node.keywords
        if kw.arg == "cache_policy"
    }
    a, b = (
        ("tma_atom_a", "tma_atom_b")
        if orientation == "mn"
        else ("tma_atom_b", "tma_atom_a")
    )
    assert observed == {
        (a, "_cute_tma_l2_evict_last()"),
        (b, "_cute_tma_l2_evict_first()"),
    }


@pytest.mark.parametrize("variant", [0, 1])
def test_owned_contiguous_output_is_required(variant: int) -> None:
    args = (
        torch.empty((640, 256), dtype=torch.bfloat16),
        torch.empty((8, 256, 256), dtype=torch.bfloat16),
        torch.tensor([0, 0, 1, 129, 257, 385, 513, 639, 640], dtype=torch.int32),
        variant,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_unsafe_output, args)
        assert not bound.config_spec._cute_tcgen05_config.grouped_d_shift_supported
        with pytest.raises((InvalidConfig, BackendUnsupported)):
            bound.to_code(_config("mn"))


@pytest.mark.parametrize("orientation", ["mn", "nm"])
def test_feature_tail_requires_exact_grouped_input_extents(orientation: str):
    args = list(_args("fp32", torch.int32))
    args[1] = torch.empty((8, 160, 256), dtype=torch.bfloat16)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_observed_logical_k, tuple(args))
        if orientation == "mn":
            source = bound.to_code(_config(orientation))
            _, ab, output = _plans(source)
            assert ab["full_allocation_b_rank3"] is True
            assert output["bounded_output_shift"] is True
        else:
            with pytest.raises((InvalidConfig, BackendUnsupported)):
                bound.to_code(_config(orientation))


@pytest.mark.parametrize("bad", [1, "true", "ptr_shift"])
def test_invalid_config_values_are_rejected(bad) -> None:
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_observed_logical_k, _args("fp32", torch.int32))
        config = _config("mn")
        config.config[KEY] = bad
        with pytest.raises(InvalidConfig):
            bound.config_spec.normalized_config(config)


@pytest.mark.parametrize(
    "m,n,row_tile",
    [
        (0, 512, 128),
        (640, 0, 128),
        (640, 512, 0),
        ((1 << 31) - 1, 1, 1),
        (1 << 20, 1 << 12, 128),
        ((1 << 31) - 64, 1, 128),
    ],
)
def test_signed_pointer_and_virtual_coordinate_bounds_fail_closed(
    m, n, row_tile
) -> None:
    assert not bounded_d_shift_index_domain(m, n, row_tile)


def test_shifted_compiler_seeds_keep_the_old_prefix_and_logical_cap() -> None:
    args = (
        torch.empty((2048, 512), dtype=torch.bfloat16),
        torch.empty((4, 512, 512), dtype=torch.bfloat16),
        torch.tensor([0, 0, 1, 129, 2048], dtype=torch.int32),
    )
    # The seeds a search proposes once the shift's gate is lifted
    # (test_cute_grouped_d_shift_gate.py covers the gate itself).
    with (
        forbid_cuda_work(),
        _target(),
        mock_cuda_unavailable(),
        d_shift_proposals(),
    ):
        bound = cpu_bind(_observed_logical_k, args)
        seeds = bound.config_spec.compiler_seed_configs
        original = [seed for seed in seeds if not seed.get(KEY)]
        shifted = [seed for seed in seeds if seed.get(KEY)]
        assert shifted and seeds[: len(original)] == original
        assert not bound.config_spec.compiler_default_config.get(KEY)
        assert bound.config_spec.block_sizes[2].declared_max_size == 64
        for seed in shifted:
            assert seed.block_sizes[2] == 64
            assert seed["tcgen05_grouped_full_allocation_a"] is True
            assert seed["tcgen05_grouped_mode"] == "worklist_nm"
        # The shifted codegen branches on the worklist orientation, the CTA
        # group, the cluster N, the source M tile and the MMA N; the other
        # seed axes (stage depths, L2 swizzle) re-parameterize the same text.
        # Render the first seed of each branch and the last seed instead of
        # all ~150.
        for seed in seeds_per_codegen_branch(
            shifted,
            lambda seed: (
                seed.get("tcgen05_grouped_worklist_orientation"),
                seed["tcgen05_cluster_m"],
                seed.get("tcgen05_cluster_n"),
                seed.get("tcgen05_grouped_worklist_source_m_tile"),
                seed.get("tcgen05_grouped_worklist_mma_n"),
            ),
        ):
            ast.parse(bound.to_code(seed))


def _live_empty_tail_rows_and_graph_replay(
    orientation: str, dtype: torch.dtype, *, shifted: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family tcgen05")
    require_cute_codegen()
    generator = torch.Generator(device=DEVICE).manual_seed(691)
    a = torch.randn((640, 256), generator=generator, device=DEVICE).bfloat16()
    b = torch.randn((8, 512, 256), generator=generator, device=DEVICE).bfloat16()
    b.add_(torch.arange(8, device=DEVICE)[:, None, None])
    boundaries = [0, 0, 1, 129, 257, 385, 513, 639, 640]
    offsets = torch.tensor(boundaries, device=DEVICE, dtype=dtype)
    args = (a, b, offsets)
    bound = _device_offsets_kernel._bind_isolated(args)
    config = _config(orientation)
    if not shifted:
        config.config.pop(KEY)
    bound.set_config(config)

    def reference():
        out = torch.empty((640, 512), device=DEVICE, dtype=torch.bfloat16)
        for group in range(8):
            begin, end = boundaries[group : group + 2]
            out[begin:end] = (a[begin:end].float() @ b[group].float().T).bfloat16()
        return out

    torch.testing.assert_close(bound(*args), reference(), rtol=1e-2, atol=1e-2)
    boundaries[1] = 1
    offsets[1] = 1
    torch.testing.assert_close(bound(*args), reference(), rtol=1e-2, atol=1e-2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = bound(*args)
    boundaries[1] = 0
    offsets[1] = 0
    graph.replay()
    torch.testing.assert_close(output, reference(), rtol=1e-2, atol=1e-2)


@pytest.mark.cuda
@pytest.mark.parametrize("orientation", ["mn", "nm"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_bounded_output_shift_live_empty_tail_rows_and_graph_replay(
    orientation: str, dtype: torch.dtype
) -> None:
    _live_empty_tail_rows_and_graph_replay(orientation, dtype, shifted=True)


@pytest.mark.cuda
@pytest.mark.parametrize("orientation", ["mn", "nm"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_the_worklist_without_the_shift_live_empty_tail_rows_and_graph_replay(
    orientation: str, dtype: torch.dtype
) -> None:
    """The same worklists on the group's own descriptor: what a search seeds
    and draws while the shift's gate is closed, the M,N tiles among them."""
    _live_empty_tail_rows_and_graph_replay(orientation, dtype, shifted=False)
