from __future__ import annotations

import ast
from contextlib import contextmanager
import operator
import random
from typing import TYPE_CHECKING
from typing import Annotated
from typing import NamedTuple
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.cute.autotune.heuristics import cute as heuristics
from helion._compiler.cute.target_facts import B200
from helion._compiler.cute.target_facts import GB300
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from helion._testing import cpu_render_target
from helion._testing import cute_worklist_program
from helion._testing import default_cute_mma_support
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import with_index_type
from helion._testing.cute_d_shift_gate import d_shift_proposals
from helion._testing.cute_epilogue import gate
from helion._testing.cute_grouped_gemm import _grouped_offsets_k64
from helion._testing.cute_grouped_gemm import _unsupported_k_loop
from helion._testing.cute_grouped_gemm import fresh_grouped_offsets_k64 as _kernel
from helion._testing.cute_population_contracts import _target
from helion._testing.cute_population_contracts import checked_initial_population
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import IntegerFragment
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.surrogate_pattern_search import LFBOTreeSearch
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion._compiler.cute.target_facts import TargetFacts
    from helion.autotuner.config_spec import ConfigSpec
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

ORIENTATION = "tcgen05_grouped_worklist_orientation"
ROW_TILE = "tcgen05_grouped_worklist_source_m_tile"
WIDTH = "tcgen05_grouped_worklist_mma_n"
FUSED_K = "tcgen05_grouped_ab_tile_k"
BALANCED = "tcgen05_grouped_balanced_workers"
PREFIX_ADAPTIVE_N = "tcgen05_grouped_prefix_adaptive_n"
PANEL_ALTERNATE = "tcgen05_grouped_l2_swizzle_alternate"
PANEL_RATIO = "tcgen05_grouped_l2_swizzle_mn_ratio"
NATIVE_WORKLIST = "'kind': 'tcgen05_grouped_static_persistent'"


@pytest.fixture(scope="module", autouse=True)
def _d_shift_proposed() -> Iterator[None]:
    # The M,N worklist tiles as these tests pin them, on the fixed
    # descriptors of the bounded D shift, which a search proposes only
    # behind its gate (test_cute_grouped_d_shift_gate.py has the tiles a
    # search gets meanwhile, without the shift). Module scope:
    # ``mn_seed_case`` binds under it as well.
    with d_shift_proposals():
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _grouped_offsets_into_callers_output(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


# (32-bit row indices, whatever ``HELION_INDEX_DTYPE`` says: no bind is held
# under 64-bit ones, and the kernel is no program worklist there)
@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    autotune_effort="none",
    index_dtype=torch.int32,
)
def _gate_into_fresh_output(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """The worklist storing a program of its accumulator, the gate of its
    paired columns (``cute_worklist_program.gated``), in an output it
    allocates."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty((rows, columns // 2), dtype=a.dtype, device=a.device)
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - start
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        panels = acc.to(torch.bfloat16).reshape(
            row_tile.block_size, column_tile.block_size // 16, 2, 8
        )
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(row_tile.block_size, column_tile.block_size // 2).float()
        y = y.reshape(row_tile.block_size, column_tile.block_size // 2).float()
        halves = column_tile.begin // 2 + hl.arange(column_tile.block_size // 2)
        hl.store(
            out,
            [row_indices[:, None], halves],
            gate(x, y, "swiglu").to(torch.bfloat16),
            extra_mask=valid[:, None],
        )
    return out


def _args(m: int, groups: int, n: int, k: int):
    return (
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((groups, n, k), dtype=torch.bfloat16),
        torch.arange(groups + 1, dtype=torch.int32) * (m // groups),
    )


@contextmanager
def _mn_target() -> Iterator[None]:
    with (
        forbid_cuda_work(),
        _target(),
        mock_cuda_unavailable(),
        patch.object(
            heuristics, "_tcgen05_grouped_prefix_adaptive_n_seeds", return_value=[]
        ),
    ):
        yield


class _MNSeedCase(NamedTuple):
    columns: int
    old: ConfigSpec
    bound: BoundKernel
    added: list[helion.Config]
    representatives: tuple[helion.Config, ...]


@pytest.fixture(
    scope="module",
    params=[(2048, 16, 1536, 2048), (8192, 16, 1536, 2048), (512, 4, 512, 256)],
    ids=lambda shape: "-".join(map(str, shape)),
)
def mn_seed_case(request: pytest.FixtureRequest) -> Iterator[_MNSeedCase]:
    m, groups, n, k = request.param
    args = _args(m, groups, n, k)
    with _mn_target():
        with patch.object(
            heuristics, "_tcgen05_grouped_mn_device_tile_seeds", return_value=[]
        ):
            old = cpu_bind(_kernel(), args).config_spec
        bound = cpu_bind(_kernel(), args)
    added = bound.config_spec.compiler_seed_configs[len(old.compiler_seed_configs) :]
    representatives: dict[tuple[object, ...], helion.Config] = {}
    for seed in added:
        # Pipeline depths resize the same source. Keep the first seed for
        # every worklist geometry and L2 swizzle.
        representatives.setdefault(
            (
                seed["tcgen05_grouped_worklist_source_m_tile"],
                seed["tcgen05_grouped_worklist_mma_n"],
                seed["tcgen05_cluster_n"],
                seed.get("tcgen05_grouped_balanced_workers"),
                seed.get("tcgen05_l2_swizzle_size"),
                seed.get("tcgen05_grouped_l2_swizzle_alternate"),
                seed.get("tcgen05_grouped_l2_swizzle_mn_ratio"),
            ),
            seed,
        )
    # BoundKernel weakly retains runtime inputs: keep args alive while any
    # batch may render from this binding, with no target mocks active.
    yield _MNSeedCase(n, old, bound, added, tuple(representatives.values()))


def test_mn_seeds_preserve_old_prefix_normalize_and_reach_native_source(
    mn_seed_case: _MNSeedCase,
) -> None:
    old_seeds = mn_seed_case.old.compiler_seed_configs
    added = mn_seed_case.added
    with _mn_target():
        spec = mn_seed_case.bound.config_spec
        assert spec.compiler_seed_configs[: len(old_seeds)] == old_seeds
        assert spec.compiler_default_config == mn_seed_case.old.compiler_default_config
        assert spec.block_sizes[2].declared_max_size == 64
        assert added
        for seed in added:
            assert seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            assert seed.block_sizes == [256, 128, 64]
            assert seed["tcgen05_grouped_full_allocation_a"] is True
            assert seed["tcgen05_grouped_d_shift"] is True
            assert spec.normalized_config(seed).block_sizes[2] == 64
        mn = [
            seed
            for seed in added
            if seed.get("tcgen05_grouped_balanced_workers") is not True
        ]
        assert {seed["tcgen05_grouped_worklist_source_m_tile"] for seed in mn} == {
            128,
            256,
        }
        assert {seed["tcgen05_grouped_worklist_mma_n"] for seed in mn} == {
            128,
            192,
            224,
            256,
        }
        if mn_seed_case.columns == 1536:
            assert any(
                seed["tcgen05_grouped_worklist_source_m_tile"] == 128
                and seed["tcgen05_grouped_worklist_mma_n"] == 192
                and seed["tcgen05_cluster_n"] == 2
                and seed["tcgen05_ab_stages"] == 10
                and seed["tcgen05_c_stages"] == 3
                for seed in mn
            )
            assert any(
                seed["tcgen05_grouped_worklist_source_m_tile"] == 256
                and seed["tcgen05_grouped_worklist_mma_n"] == 224
                and seed["tcgen05_cluster_n"] == 1
                and seed["tcgen05_ab_stages"] == 7
                for seed in mn
            )


# Cross the original three shapes with disjoint slices of their complete
# representative sets so one pytest item cannot spend minutes rendering them.
_RENDER_BATCHES = 8


@pytest.mark.parametrize("batch", range(_RENDER_BATCHES))
def test_mn_seed_native_sources(mn_seed_case: _MNSeedCase, batch: int) -> None:
    bound = mn_seed_case.bound
    with _mn_target():
        for seed in mn_seed_case.representatives[batch::_RENDER_BATCHES]:
            source = bound.to_code(bound.config_spec.normalized_config(seed))
            ast.parse(source)
            assert "'bounded_output_shift': True" in source
            assert "'immutable_ab_tensormaps': True" in source
            assert "TensorMapManager" not in source


def _callers_output_args(*, guarded: bool):
    """``guarded``: a contiguous output, which the launch guard keeps
    disjoint from the reads; otherwise one with padded rows, a layout the
    guard does not cover and that cannot be proved fresh either."""
    rows, groups, n, k = 256, 4, 1536, 2048
    out = (
        torch.empty((rows, n), dtype=torch.bfloat16)
        if guarded
        else torch.empty_strided((rows, n), (n + 32, 1), dtype=torch.bfloat16)
    )
    return (*_args(rows, groups, n, k), out)


def _callers_output_kernel():
    return helion.kernel(
        _grouped_offsets_into_callers_output.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )


@pytest.mark.parametrize("guarded", [False, True])
def test_callers_output_receives_mn_seeds_at_their_deepest_rings(guarded: bool) -> None:
    """The immutable input descriptor (full-allocation A) needs the pure
    worklist proof, into a fresh compiler-allocated output or into a
    caller's output behind the launch alias guard. A worklist that stores
    into a caller's tensor the guard cannot cover runs the same physical
    M,N tiles on its mutable descriptors: its seeds leave the option out,
    not the orientation, so the widths and the deep AB rings stay in its
    search. Behind the guard the seeds take it. The bounded D shift needs
    the fresh output: no seed into a caller's output carries it, behind the
    guard or not, in a search that proposes the shift (the module's
    fixture), and such a bind has no shift to search. Each seed sits at the
    deepest ring its own footprint admits, survives the seed transfer and
    renders the native worklist."""
    groups = 4
    args = _callers_output_args(guarded=guarded)
    geometry = operator.itemgetter(
        ROW_TILE, WIDTH, "tcgen05_cluster_n", "tcgen05_c_stages"
    )

    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        with patch.object(
            heuristics, "_tcgen05_grouped_mn_device_tile_seeds", return_value=[]
        ):
            previous = cpu_bind(with_index_type(_callers_output_kernel()), args)
            old_seeds = list(previous.config_spec.compiler_seed_configs)
            old_default = previous.config_spec.compiler_default_config
        # (until now no M,N seed, and with none no M,N orientation to search)
        assert not any(seed.get(ORIENTATION) == "mn" for seed in old_seeds)
        assert ORIENTATION not in previous.config_spec._flat_fields()
        bound = cpu_bind(with_index_type(_callers_output_kernel()), args)
        spec = bound.config_spec
        facts = spec._cute_tcgen05_config
        assert facts.grouped_device_worklist_supported
        assert not facts.grouped_d_shift_supported
        assert facts.grouped_guarded_d_shift_supported is guarded
        seeds = spec.compiler_seed_configs
        assert seeds[: len(old_seeds)] == old_seeds
        assert spec.compiler_default_config == old_default
        added = seeds[len(old_seeds) :]
        assert added
        deepest = {}
        for seed in added:
            assert seed.get(ORIENTATION) == "mn"
            assert seed.block_sizes == [256, 128, 64]
            assert seed.get("tcgen05_grouped_full_allocation_a", False) is guarded
            assert seed.get("tcgen05_grouped_d_shift") is None

            def footprint(ab_stages: int, seed: helion.Config = seed) -> int:
                return tcgen05_grouped_worklist_smem_bytes(
                    group_count=groups,
                    device_split_sizes=True,
                    sched_stage_count=1,
                    bm=seed[ROW_TILE],
                    bn=seed[WIDTH],
                    bk=64,
                    dtype_bytes=2,
                    output_dtype_bytes=2,
                    ab_stages=ab_stages,
                    acc_stages=2,
                    c_stages=seed["tcgen05_c_stages"],
                    cluster_m=2,
                    orientation="mn",
                )

            assert footprint(seed["tcgen05_ab_stages"]) <= 232448
            assert footprint(seed["tcgen05_ab_stages"] + 1) > 232448
            deepest.setdefault(geometry(seed)[:2], set()).add(seed["tcgen05_ab_stages"])
        # 128-row tiles of every width, down to two C stages
        assert {key: max(value) for key, value in deepest.items() if key[0] == 128} == {
            (128, 128): 13,
            (128, 192): 10,
            (128, 224): 9,
            (128, 256): 8,
        }
        assert {key[1] for key in deepest if key[0] == 256} == {128, 192, 224, 256}
        assert ORIENTATION in spec._flat_fields()
        # the D shift is searched only where the fresh-output proof admits it
        assert "tcgen05_grouped_d_shift" not in spec._flat_fields()
        generation = spec.create_config_generation()
        transferred = {
            geometry(config): config
            for _, config in generation.seed_flat_config_pairs()
            if config.get(ORIENTATION) == "mn"
            and config.get("tcgen05_l2_swizzle_size") in (None, 1)
            and config.get("tcgen05_grouped_balanced_workers") is not True
        }
        rendered = set()
        for seed in added:
            if (
                seed.get("tcgen05_l2_swizzle_size") is not None
                or seed.get("tcgen05_grouped_balanced_workers") is True
            ):
                continue
            moved = transferred[geometry(seed)]
            assert moved["tcgen05_ab_stages"] == seed["tcgen05_ab_stages"]
            assert bool(moved.get("tcgen05_grouped_full_allocation_a")) is guarded
            assert moved.get("tcgen05_grouped_d_shift") is None
            # one render per physical tile (the stage counts resize one source)
            if geometry(seed)[:2] in rendered:
                continue
            rendered.add(geometry(seed)[:2])
            source = bound.to_code(moved)
            ast.parse(source)
            assert NATIVE_WORKLIST in source
            # behind the guard: A's descriptor over its whole allocation
            # and the launch's alias check; either way the output map that
            # each group builds, and no fixed descriptors of a shift
            assert ("'full_allocation_a': True" in source) is guarded
            assert ("'kind': 'helion_mma_dag_alias'" in source) is guarded
            assert "'dynamic_d_tensormap': True" in source
            assert "TensorMapManager" in source
            assert "bounded_output_shift" not in source
            assert "immutable_ab_tensormaps" not in source
            assert f"'ab_stage_count': {seed['tcgen05_ab_stages']}" in source
        assert len(rendered) == 8


def _block_size_moves_return_to(generation, base: helion.Config) -> None:
    flat = generation.flatten(base)
    assert generation.unflatten(flat) == base
    moves = 0
    for index in generation.block_size_indices:
        for moved in generation.flat_spec[index].pattern_neighbors(flat[index]):
            neighbour = [*flat]
            neighbour[index] = moved
            assert generation.unflatten(neighbour) == base, (index, moved)
            moves += 1
    assert moves >= 3


def test_transposed_weights_receive_mn_seeds_on_mutable_descriptors() -> None:
    """Weights that are the transposed view of stored ones (an input
    gradient) are the M,N worklist's MN-major B, which the launch reads
    through the descriptor it rewrites for every group. Behind the launch
    guard K-major weights take the immutable descriptors; such weights keep
    the mutable ones, in every M,N seed and in a sampled M,N worklist. They
    take the column tiles that are whole 128-byte swizzle units (not 224
    columns of 2-byte elements), and one seed a tile in panels of eight
    column tiles, without the panel policies. The old seeds and the default
    stay as they were, and a seed renders the native worklist on that layout."""
    rows, _, offsets, out = _callers_output_args(guarded=True)
    groups, columns, reduction = 4, out.size(1), rows.size(1)
    transposed = torch.empty(
        (groups, reduction, columns), dtype=torch.bfloat16
    ).transpose(1, 2)
    args = (rows, transposed, offsets, out)
    panel = "tcgen05_l2_swizzle_size"

    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        with patch.object(
            heuristics, "_tcgen05_grouped_mn_device_tile_seeds", return_value=[]
        ):
            previous = cpu_bind(with_index_type(_callers_output_kernel()), args)
            old_seeds = list(previous.config_spec.compiler_seed_configs)
            old_default = previous.config_spec.compiler_default_config
        assert not any(seed.get(ORIENTATION) == "mn" for seed in old_seeds)
        # (32-bit row indices, whatever the environment's: no bind is held
        # under 64-bit ones, and these seeds are a held bind's)
        bound = cpu_bind(with_index_type(_callers_output_kernel()), args)
        spec = bound.config_spec
        facts = spec._cute_tcgen05_config
        assert facts.grouped_device_rhs_n_major
        assert facts.grouped_guarded_d_shift_supported
        assert facts.grouped_named_mn_panel_supported
        assert not facts.grouped_device_mn_swizzle_supported
        seeds = spec.compiler_seed_configs
        assert seeds[: len(old_seeds)] == old_seeds
        assert spec.compiler_default_config == old_default
        added = seeds[len(old_seeds) :]
        assert added and all(seed.get(ORIENTATION) == "mn" for seed in added)
        assert not any(
            "tcgen05_grouped_full_allocation_a" in seed.config
            or "tcgen05_grouped_d_shift" in seed.config
            or PANEL_ALTERNATE in seed.config
            for seed in added
        )
        tiles = {(seed[ROW_TILE], seed[WIDTH]) for seed in added}
        assert tiles == {(m, n) for m in (128, 256) for n in (128, 192, 256)}
        paneled = [seed for seed in added if panel in seed.config]
        assert sorted((seed[ROW_TILE], seed[WIDTH]) for seed in paneled) == sorted(
            tiles
        )
        assert all(
            seed[panel] == 8
            and seed.get("tcgen05_cluster_n", 1) == 1
            and seed.get("tcgen05_c_stages", 2) == 2
            for seed in paneled
        )
        # A sampled M,N worklist keeps the mutable descriptors with them.
        sample = helion.Config(
            **{**added[0].config, "tcgen05_grouped_full_allocation_a": True}
        )
        spec.normalize(sample, _fix_invalid=True)
        assert "tcgen05_grouped_full_allocation_a" not in sample.config
        source = bound.to_code(spec.normalized_config(paneled[0]))
        assert NATIVE_WORKLIST in source
        assert "cute.nvgpu.OperandMajorMode.MN" in source
        assert "update_tensormap(" in source
        assert "'full_allocation_a': True" not in source


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _grouped_offsets_beside(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    kept: torch.Tensor,
    beside: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``_grouped_offsets_into_callers_output`` with a statement of the
    kernel's own beside its store, on the tile's columns of the int32 vector
    ``kept`` [N]: ``beside`` names it (``"random"`` draws numbers nothing
    reads, which leaves no statement)."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
        if beside == "print":
            hl.device_print("column ", kept[column_tile])
        elif beside == "prefetch":
            hl.prefetch(kept, [column_tile])
        elif beside == "random":
            torch.rand_like(kept[column_tile], dtype=torch.float32)
    return out


def _transposed_binds(
    kernel: helion.Kernel, args: tuple[object, ...]
) -> tuple[BoundKernel, ConfigSpec]:
    """``kernel`` bound on ``args``, and the config spec of the same bind
    without the M,N tiles of the device worklist: the seeds and the default
    it had before those tiles took transposed weights. Both have 32-bit row
    indices, whatever the environment's: no bind is held under 64-bit ones,
    and the M,N tiles on such weights are a held bind's."""
    kernel = with_index_type(kernel)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        with patch.object(
            heuristics, "_tcgen05_grouped_mn_device_tile_seeds", return_value=[]
        ):
            previous = cpu_bind(kernel, args).config_spec
        return cpu_bind(kernel, args), previous


def _transposed_weights(padding: int = 0) -> torch.Tensor:
    """[4, 1536, 2048] weights that are the transposed view of stored ones,
    each row of the stored matrices ``padding`` elements longer than the
    view's."""
    stored = torch.empty((4, 2048, 1536 + padding), dtype=torch.bfloat16)
    return stored[:, :, :1536].transpose(1, 2)


@pytest.mark.parametrize("beside", ["prefetch", "random"])
def test_transposed_weights_beside_a_statement_keep_the_seeds_they_had(
    beside: str,
) -> None:
    """The M,N worklist on transposed weights is a lowering the kernel did
    not have, and the collective path runs a statement beside the
    contraction once a thread, not once an element.  A kernel with a
    statement of its own that has an effect (a prefetch: what dead-code
    elimination keeps; the print of an element leaves the kernel no
    worklist plan at all, ``test_cute_grouped_admissions.py``) is therefore
    offered none of it: the seeds
    and the default are the ones it has without the M,N tiles.  A config
    that names the M,N worklist is refused where it is compiled, by name.
    Random numbers nothing reads leave no statement in the graph, and the
    bind is the one of the kernel without them: it compiles that config."""
    rows, _, offsets, out = _callers_output_args(guarded=True)
    kept = torch.empty([out.size(1)], dtype=torch.int32)
    args = (rows, _transposed_weights(), offsets, out, kept, beside)
    bound, previous = _transposed_binds(_grouped_offsets_beside, args)
    spec = bound.config_spec
    facts = spec._cute_tcgen05_config
    assert facts.grouped_device_rhs_n_major
    old_seeds = list(previous.compiler_seed_configs)
    assert old_seeds and not any(seed.get(ORIENTATION) == "mn" for seed in old_seeds)
    assert spec.compiler_default_config == previous.compiler_default_config
    seeds = list(spec.compiler_seed_configs)
    named = cute_worklist_program.worklist_config("mn", **{WIDTH: 256})
    if beside == "random":
        assert facts.grouped_device_mn_major_b_offered
        assert seeds[: len(old_seeds)] == old_seeds
        added = seeds[len(old_seeds) :]
        assert added and all(seed.get(ORIENTATION) == "mn" for seed in added)
        with forbid_cuda_work(), _target(), mock_cuda_unavailable():
            assert NATIVE_WORKLIST in bound.to_code(spec.normalized_config(named))
        return
    assert not facts.grouped_device_mn_major_b_offered
    assert seeds == old_seeds
    with (
        forbid_cuda_work(),
        _target(),
        mock_cuda_unavailable(),
        pytest.raises(
            exc.BackendUnsupported,
            match="'mn' takes grouped weights stored along N only where every "
            "effect of the root loop is the worklist's own",
        ),
    ):
        bound.to_code(spec.normalized_config(named))


# 4 cases: the three other facts the M,N worklist on transposed weights is
# offered on, each alone (static shapes, compact weights, a compact ``A``),
# and the layout it does not ask: an output whose rows lie apart.
@pytest.mark.parametrize(
    ("case", "offered"),
    [
        ("dynamic", False),
        ("padded_weights", False),
        ("padded_a", False),
        ("padded_out", True),
    ],
)
def test_transposed_weights_get_mn_seeds_with_static_shapes_on_compact_operands(
    case: str, offered: bool
) -> None:
    """A kernel without static shapes is bound for calls it was not traced
    from (here as Inductor binds one whose graph holds every size and
    stride: the sizes are the tensors', the setting is not), and weights or
    an ``A`` whose rows lie apart in their storage (8 elements here: 16
    bytes, which a TensorMap addresses) are a layout the planner's
    contiguity checks refuse whatever the major of the weights.  Such a
    bind is offered no M,N worklist on transposed weights: its seeds and
    its default are the ones it has without the M,N tiles.

    The output's rows may lie apart: its descriptor is built over the
    output as the launch finds it.  That bind has the M,N seeds, and one
    renders."""
    rows, _, offsets, out = _callers_output_args(guarded=case != "padded_out")
    weights = _transposed_weights(8 if case == "padded_weights" else 0)
    if case == "padded_a":
        rows = torch.empty((rows.size(0), rows.size(1) + 8), dtype=rows.dtype)[
            :, : rows.size(1)
        ]
    args = (rows, weights, offsets, out)
    if case == "dynamic":
        for tensor in args:
            setattr(tensor, HELION_STATIC_DIMS_ATTR, frozenset(range(tensor.ndim)))
    kernel = helion.kernel(
        _grouped_offsets_into_callers_output.fn,
        backend="cute",
        static_shapes=case != "dynamic",
        autotune_effort="none",
    )
    bound, previous = _transposed_binds(kernel, args)
    spec = bound.config_spec
    facts = spec._cute_tcgen05_config
    assert facts.grouped_device_rhs_n_major
    assert facts.grouped_device_mn_major_b_offered == offered
    assert spec.compiler_default_config == previous.compiler_default_config
    seeds = list(spec.compiler_seed_configs)
    old_seeds = list(previous.compiler_seed_configs)
    assert not any(seed.get(ORIENTATION) == "mn" for seed in old_seeds)
    if offered:
        assert seeds[: len(old_seeds)] == old_seeds
        added = seeds[len(old_seeds) :]
        assert added and all(seed.get(ORIENTATION) == "mn" for seed in added)
        with forbid_cuda_work(), _target(), mock_cuda_unavailable():
            source = bound.to_code(spec.normalized_config(added[0]))
        assert NATIVE_WORKLIST in source
        assert "cute.nvgpu.OperandMajorMode.MN" in source
        return
    assert seeds == old_seeds
    # (operands that are not compact get no worklist seed of either
    # orientation, and no default from the worklist heuristic)
    assert bool(seeds) == (case == "dynamic")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _grouped_offsets_spelled(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    spelling: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``_grouped_offsets_into_callers_output`` with the weights' subscript
    in one of its spellings: the two tiles, or the index of one of them."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            if spelling == "tiles":
                right = weights[group, column_tile, inner]
            elif spelling == "column index":
                right = weights[group, column_tile.index, inner]
            else:
                right = weights[group, column_tile, inner.index]
            acc = torch.addmm(acc, left, right.T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


def test_transposed_weights_bind_alike_in_every_spelling_of_a_tile_subscript() -> None:
    """``weights[group, tile, inner]`` and the same subscript with the index
    of one tile (``tile.index``) are one program.  The worklist's facts are
    read from the device IR after it names a tile for its unneeded index, so
    each spelling is the same candidate, with the same default, the same
    seeds (the M,N tiles on transposed weights among them) and the same code
    for an M,N seed."""
    rows, _, offsets, out = _callers_output_args(guarded=True)
    found = []
    for spelling in ("tiles", "column index", "reduction index"):
        args = (rows, _transposed_weights(), offsets, out, spelling)
        with forbid_cuda_work(), _target(), mock_cuda_unavailable():
            bound = cpu_bind(with_index_type(_grouped_offsets_spelled), args)
            spec = bound.config_spec
            seeds = [seed.config for seed in spec.compiler_seed_configs]
            first = next(
                seed
                for seed in spec.compiler_seed_configs
                if seed.get(ORIENTATION) == "mn"
            )
            found.append(
                (
                    spec.tcgen05.search_enabled,
                    spec._cute_tcgen05_config.grouped_device_mn_major_b_offered,
                    spec.default_config().config,
                    seeds,
                    bound.to_code(spec.normalized_config(first)),
                )
            )
    assert found[0][:2] == (True, True)
    assert NATIVE_WORKLIST in found[0][4]
    assert found[1] == found[0]
    assert found[2] == found[0]


def test_neighbours_of_a_deep_ring_worklist_keep_its_ring_and_descriptors() -> None:
    """Every proposal of the neighbour generators moves one block size, and
    the search projects a sampled worklist back onto its logical tile. The
    AB ring was judged before that projection, on the moved block size,
    where no worklist matches: each neighbour of a deep-ring worklist came
    back as that worklist with a three-stage ring, in either orientation,
    and a search around the deepest seeds only ever timed three-stage
    pipelines. It is judged on the projected tile: a neighbour that moved
    only a block size is its base again, and one that moved another knob
    with it keeps the deepest ring its footprint admits. Behind the guard
    of a caller's output both orientations keep their immutable input
    descriptor through it, and the bind has no D shift to sample."""
    args = _callers_output_args(guarded=True)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_callers_output_kernel()), args)
        generation = bound.config_spec.create_config_generation()
        seeds = [config for _, config in generation.seed_flat_config_pairs()]

        def seed(**values: object) -> helion.Config:
            return next(
                config
                for config in seeds
                if all(config.get(key) == value for key, value in values.items())
            )

        mn = seed(
            **{ORIENTATION: "mn", ROW_TILE: 128, WIDTH: 192},
            tcgen05_cluster_n=1,
            tcgen05_c_stages=2,
        )
        nm = seed(
            **{ORIENTATION: "nm", ROW_TILE: 128, FUSED_K: None},
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=8,
            tcgen05_grouped_full_allocation_a=None,
        )
        assert mn["tcgen05_ab_stages"] == 10
        assert mn["tcgen05_grouped_full_allocation_a"] is True
        fields = list(generation.config_spec._flat_fields())
        assert "tcgen05_grouped_d_shift" not in fields
        c_stages = generation.flat_spec[fields.index("tcgen05_c_stages") + 2]
        assert isinstance(c_stages, EnumFragment) and 4 in c_stages.choices
        for base in (mn, nm):
            _block_size_moves_return_to(generation, base)
        immutable_index = fields.index("tcgen05_grouped_full_allocation_a") + 2
        flat = generation.flatten(mn)
        assert flat[immutable_index] is True
        # The M,N tiles run on their immutable input behind the guard, on
        # the output map that each group builds.
        source = bound.to_code(mn)
        assert "'kind': 'helion_mma_dag_alias'" in source
        assert "'full_allocation_a': True" in source
        assert "bounded_output_shift" not in source
        # Without it they are the same tiles at the same ring.
        neighbour = [*flat]
        neighbour[immutable_index] = False
        mutable = generation.unflatten(neighbour)
        assert not mutable.get("tcgen05_grouped_full_allocation_a")
        assert mutable["tcgen05_ab_stages"] == 10
        # The N,M worklist guards the borrowed output for its immutable A.
        flat = generation.flatten(nm)
        neighbour = [*flat]
        neighbour[immutable_index] = True
        repaired = generation.unflatten(neighbour)
        assert repaired["tcgen05_grouped_full_allocation_a"] is True
        assert repaired.get("tcgen05_grouped_d_shift") is None
        # A fourth C stage beside a moved block size: the ring that fits it.
        flat = generation.flatten(mn)
        neighbour = [*flat]
        neighbour[generation.block_size_indices[0]] = 128
        neighbour[fields.index("tcgen05_c_stages") + 2] = 4
        repaired = generation.unflatten(neighbour)
        assert repaired.block_sizes == [256, 128, 64]
        assert repaired[ORIENTATION] == "mn" and repaired[WIDTH] == 192
        assert (repaired["tcgen05_c_stages"], repaired["tcgen05_ab_stages"]) == (4, 9)
        assert repaired["tcgen05_grouped_full_allocation_a"] is True
        assert NATIVE_WORKLIST in bound.to_code(repaired)


def test_neighbours_of_a_shifted_worklist_keep_its_shift_on_a_fresh_output() -> None:
    """The bounded D shift was judged as the ring was, before the search's
    projection, so each neighbour of a shifted worklist came back on mutable
    output maps. On a fresh output, in a search that proposes the shift (the
    module's fixture), a neighbour that moved a block size and another knob
    keeps the shift at the deepest ring that its footprint admits; a sample
    without the shift keeps the immutable input descriptor, and one without
    that descriptor has no shift."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), _args(256, 4, 1536, 2048))
        assert bound.config_spec._cute_tcgen05_config.grouped_d_shift_supported
        generation = bound.config_spec.create_config_generation()
        mn = next(
            config
            for _, config in generation.seed_flat_config_pairs()
            if config.get(ORIENTATION) == "mn"
            and config.get(ROW_TILE) == 128
            and config.get(WIDTH) == 192
            and config.get("tcgen05_cluster_n") == 1
            and config.get("tcgen05_c_stages") == 2
        )
        assert mn["tcgen05_ab_stages"] == 10
        assert mn["tcgen05_grouped_full_allocation_a"] is True
        assert mn["tcgen05_grouped_d_shift"] is True
        _block_size_moves_return_to(generation, mn)
        fields = list(generation.config_spec._flat_fields())
        immutable_index = fields.index("tcgen05_grouped_full_allocation_a") + 2
        shift_index = fields.index("tcgen05_grouped_d_shift") + 2
        flat = generation.flatten(mn)
        assert flat[immutable_index] is True and flat[shift_index] is True
        # Without the shift the M,N tiles keep their immutable input, on
        # the output map that each group builds.
        neighbour = [*flat]
        neighbour[shift_index] = False
        unshifted = generation.unflatten(neighbour)
        assert unshifted["tcgen05_grouped_full_allocation_a"] is True
        assert not unshifted.get("tcgen05_grouped_d_shift")
        assert unshifted["tcgen05_ab_stages"] == 10
        source = bound.to_code(unshifted)
        assert "'full_allocation_a': True" in source
        assert "bounded_output_shift" not in source
        # The shift needs the immutable input.
        neighbour = [*flat]
        neighbour[immutable_index] = False
        mutable = generation.unflatten(neighbour)
        assert not mutable.get("tcgen05_grouped_full_allocation_a")
        assert not mutable.get("tcgen05_grouped_d_shift")
        # A fourth C stage beside a moved block size: the ring that fits it,
        # on the shift's fixed descriptors.
        neighbour = [*flat]
        neighbour[generation.block_size_indices[0]] = 128
        neighbour[fields.index("tcgen05_c_stages") + 2] = 4
        repaired = generation.unflatten(neighbour)
        assert repaired.block_sizes == [256, 128, 64]
        assert repaired[ORIENTATION] == "mn" and repaired[WIDTH] == 192
        assert (repaired["tcgen05_c_stages"], repaired["tcgen05_ab_stages"]) == (4, 9)
        assert repaired["tcgen05_grouped_d_shift"] is True
        source = bound.to_code(repaired)
        assert NATIVE_WORKLIST in source
        assert "'bounded_output_shift': True" in source


def test_sampled_immutable_descriptors_need_a_proved_output() -> None:
    """A sampled immutable A on M,N tiles that store into an output with
    neither proof is projected onto the mutable descriptors instead of
    failing its render; an explicit request keeps codegen's refusal."""
    args = _callers_output_args(guarded=False)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_callers_output_kernel()), args)
        generation = bound.config_spec.create_config_generation()
        mn = next(
            config
            for _, config in generation.seed_flat_config_pairs()
            if config.get(ORIENTATION) == "mn"
            and config.get(ROW_TILE) == 128
            and config.get(WIDTH) == 192
            and config.get("tcgen05_cluster_n") == 1
            and config.get("tcgen05_c_stages") == 2
        )
        assert mn["tcgen05_ab_stages"] == 10
        fields = list(generation.config_spec._flat_fields())
        assert "tcgen05_grouped_d_shift" not in fields
        immutable_index = fields.index("tcgen05_grouped_full_allocation_a") + 2
        flat = generation.flatten(mn)
        assert flat[immutable_index] is False
        neighbour = [*flat]
        neighbour[immutable_index] = True
        assert generation.unflatten(neighbour) == mn
        with pytest.raises(
            exc.BackendUnsupported, match="full-allocation physical A requires"
        ):
            bound.to_code(
                helion.Config.from_dict(
                    mn.config | {"tcgen05_grouped_full_allocation_a": True}
                )
            )
        with pytest.raises(exc.InvalidConfig, match="tcgen05_grouped_d_shift"):
            bound.to_code(
                helion.Config.from_dict(
                    mn.config
                    | {
                        "tcgen05_grouped_full_allocation_a": True,
                        "tcgen05_grouped_d_shift": True,
                    }
                )
            )


def test_block_size_moves_keep_a_seed_depth_ring_and_its_d_shift() -> None:
    """The deepest ring of the narrow M,N tile (13 stages) is beyond the
    sampled range of ``tcgen05_ab_stages``: a compiler seed's value, admitted
    for the worklist it fits. Judged on the moved block size it fitted
    nothing, so every neighbour of such a seed was an invalid config and its
    neighbourhood was never searched. On a fresh output too, a neighbour
    that moved only a block size is its base, D shift included."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), _args(512, 4, 256, 256))
        assert bound.config_spec._cute_tcgen05_config.grouped_d_shift_supported
        generation = bound.config_spec.create_config_generation()
        base = next(
            config
            for _, config in generation.seed_flat_config_pairs()
            if config.get(ORIENTATION) == "mn"
            and config.get(ROW_TILE) == 128
            and config.get(WIDTH) == 128
            and config.get("tcgen05_cluster_n") == 1
            and config.get("tcgen05_c_stages") == 2
            and config.get("tcgen05_l2_swizzle_size") in (None, 1)
            and not config.get("tcgen05_grouped_balanced_workers")
        )
        assert base["tcgen05_ab_stages"] == 13
        assert base["tcgen05_grouped_d_shift"] is True
        flat = generation.flatten(base)
        assert generation.unflatten(flat) == base
        moves = 0
        for index in generation.block_size_indices:
            for moved in generation.flat_spec[index].pattern_neighbors(flat[index]):
                neighbour = [*flat]
                neighbour[index] = moved
                assert generation.unflatten(neighbour) == base, (index, moved)
                moves += 1
        assert moves >= 3


def test_block_size_moves_keep_fused_k_worker_balance_and_prefix_adaptive_n() -> None:
    """A fused K tile, a worker balance and the prefix-adaptive N were judged
    as the ring and the D shift had been: on the moved block size, before the
    search's projection, where no worklist matches. No neighbour of a seed
    that carries one of them kept it (half of the seeds here), so the
    generations around those seeds only ever timed the plain worklists.
    Judged on the projected worklist, a neighbour that moved only a block
    size is its base, and one that moved another knob with it keeps the
    base's schedule."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), _args(512, 4, 256, 256))
        generation = bound.config_spec.create_config_generation()
        seeds = [config for _, config in generation.seed_flat_config_pairs()]
        carriers = {
            key: [seed for seed in seeds if seed.get(key)]
            for key in (FUSED_K, BALANCED, PREFIX_ADAPTIVE_N)
        }
        assert all(carriers.values())
        assert sum(map(len, carriers.values())) >= len(seeds) // 2
        for key, bases in carriers.items():
            for base in bases:
                flat = generation.flatten(base)
                assert generation.unflatten(flat) == base
                for index in generation.block_size_indices:
                    fragment = generation.flat_spec[index]
                    for moved in fragment.pattern_neighbors(flat[index]):
                        neighbour = [*flat]
                        neighbour[index] = moved
                        assert generation.unflatten(neighbour) == base, (
                            key,
                            index,
                            moved,
                        )
        fields = list(generation.config_spec._flat_fields())
        block_m, block_n, _ = generation.block_size_indices

        def beside_a_block_size(base: helion.Config, index: int, **values: object):
            neighbour = [*generation.flatten(base)]
            neighbour[index] = 128 if index == block_m else 64
            for name, value in values.items():
                neighbour[fields.index(name) + 2] = value
            return generation.unflatten(neighbour)

        # The fused K tile of an N,M worklist beside its immutable weights.
        fused = next(
            seed
            for seed in carriers[FUSED_K]
            if seed.get(ROW_TILE) == 128
            and not seed.get("tcgen05_grouped_full_allocation_a")
        )
        repaired = beside_a_block_size(
            fused, block_m, tcgen05_grouped_full_allocation_a=True
        )
        assert repaired != fused
        assert repaired == helion.Config.from_dict(
            fused.config | {"tcgen05_grouped_full_allocation_a": True}
        )
        assert NATIVE_WORKLIST in bound.to_code(repaired)
        # The worker balance of an M,N worklist beside a third C stage.
        balanced = next(
            seed
            for seed in carriers[BALANCED]
            if seed.get(WIDTH) == 192
            and seed.get("tcgen05_cluster_n") == 1
            and seed.get("tcgen05_c_stages") == 2
            and seed.get("tcgen05_l2_swizzle_size") in (None, 1)
            and not seed.get(PREFIX_ADAPTIVE_N)
        )
        repaired = beside_a_block_size(balanced, block_n, tcgen05_c_stages=3)
        assert repaired[BALANCED] is True
        assert repaired["tcgen05_c_stages"] == 3
        assert repaired.block_sizes == balanced.block_sizes
        assert NATIVE_WORKLIST in bound.to_code(repaired)


def test_a_neighbour_that_outgrows_a_seed_depth_ring_takes_the_deepest_it_fits() -> (
    None
):
    """The 13 stages of the narrow M,N tile are beyond the sampled range of
    ``tcgen05_ab_stages`` and admitted for the worklist they fit. A neighbour
    that moved a knob the depth depends on (the width, the C ring, the
    orientation) does not fit them, and the out-of-range depth made it an
    invalid config, which the search drops: the deepest seed had no
    neighbour on another width. Such a neighbour takes the deepest ring its
    own worklist fits."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), _args(512, 4, 256, 256))
        generation = bound.config_spec.create_config_generation()
        seeds = [config for _, config in generation.seed_flat_config_pairs()]

        def deepest(width: int) -> helion.Config:
            return next(
                config
                for config in seeds
                if config.get(ORIENTATION) == "mn"
                and config.get(ROW_TILE) == 128
                and config.get(WIDTH) == width
                and config.get("tcgen05_cluster_n") == 1
                and config.get("tcgen05_c_stages") == 2
                and config.get("tcgen05_l2_swizzle_size") in (None, 1)
                and not config.get(BALANCED)
            )

        base = deepest(128)
        assert base["tcgen05_ab_stages"] == 13
        fields = list(generation.config_spec._flat_fields())
        flat = generation.flatten(base)

        def moved(**values: object) -> helion.Config:
            neighbour = [*flat]
            for name, value in values.items():
                neighbour[fields.index(name) + 2] = value
            return generation.unflatten(neighbour)

        for width, stages in ((192, 10), (224, 9), (256, 8)):
            wide = moved(**{WIDTH: width})
            assert wide["tcgen05_ab_stages"] == stages
            assert wide == deepest(width)
        four = moved(tcgen05_c_stages=4)
        assert (four[WIDTH], four["tcgen05_c_stages"]) == (128, 4)
        assert four["tcgen05_ab_stages"] == 12
        assert four["tcgen05_grouped_d_shift"] is True
        assert NATIVE_WORKLIST in bound.to_code(four)
        nm = moved(**{ORIENTATION: "nm"})
        assert nm[ORIENTATION] == "nm"
        assert nm["tcgen05_ab_stages"] == 8
        assert NATIVE_WORKLIST in bound.to_code(nm)


def test_resource_and_complete_cluster_bounds_apply_to_each_proposal() -> None:
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), _args(512, 4, 256, 256))
        seeds = heuristics._tcgen05_grouped_mn_device_tile_seeds(
            bound.config_spec,
            groups=4,
            n=160,
            k=256,
            b_major="k",
            dtype_bytes=2,
            output_dtype_bytes=2,
            capacity_bytes=150_000,
        )
        assert seeds
        for seed in seeds:
            row_tile = seed["tcgen05_grouped_worklist_source_m_tile"]
            column_tile = seed["tcgen05_grouped_worklist_mma_n"]
            assert seed["tcgen05_cluster_n"] == 1
            assert (
                tcgen05_grouped_worklist_smem_bytes(
                    group_count=4,
                    device_split_sizes=True,
                    sched_stage_count=1,
                    bm=row_tile,
                    bn=column_tile,
                    bk=64,
                    dtype_bytes=2,
                    output_dtype_bytes=2,
                    ab_stages=seed["tcgen05_ab_stages"],
                    acc_stages=2,
                    c_stages=seed["tcgen05_c_stages"],
                    cluster_m=2,
                    orientation="mn",
                    immutable_ab_tensormaps=True,
                    immutable_d_tensormap=True,
                )
                <= 150_000
            )


def _n_pair(width: int | None = 224) -> dict[str, object]:
    """An M,N worklist on a CTA pair with two N peers of ``width``-column
    tiles; ``None`` names no width. A new config for every use: ``normalize``
    writes into its ``block_sizes``."""
    config: dict[str, object] = {
        "block_sizes": [256, 128, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_grouped_mode": "worklist_nm",
        "tcgen05_grouped_worklist_orientation": "mn",
        "tcgen05_grouped_worklist_source_m_tile": 256,
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 2,
        "tcgen05_ab_stages": 2,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
    }
    if width is not None:
        config["tcgen05_grouped_worklist_mma_n"] = width
    return config


def test_repair_keeps_the_n_pair_codegen_accepts_on_a_partial_logical_tile() -> None:
    """Two N peers of an M,N worklist split the physical tile of its width:
    224-column tiles on N=448 are two whole peers a cluster, although the
    logical 128-column tile leaves a partial last one. Codegen exempts
    grouped schedules from the dense N-edge refusal, and the repair's
    post-pass over a projected sample keeps the pair codegen runs: the
    repaired config is the kernel the explicit one renders."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(index_dtype=torch.int32), _args(512, 4, 448, 256))
        code = bound.to_code(helion.Config.from_dict(_n_pair()))
        assert "._helion_cute_cluster_shape = (2, 2, 1)" in code
        repaired = _n_pair()
        with bound.env:
            bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["tcgen05_cluster_n"] == 2
        assert repaired["tcgen05_grouped_worklist_mma_n"] == 224
        assert bound.to_code(helion.Config.from_dict(repaired)) == code


def test_one_seed_of_every_tile_leads_the_proposals() -> None:
    """A search that measures only the head of the seeds (a time budget, a
    population smaller than the seeds) reads each tile shape once before
    the variants of any: the plain seed of every tile comes first, in tile
    order, and the rest keep their order behind them."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), _args(2048, 16, 1536, 2048))
        seeds = heuristics._tcgen05_grouped_mn_device_tile_seeds(
            bound.config_spec,
            groups=16,
            n=1536,
            k=2048,
            b_major="k",
            dtype_bytes=2,
            output_dtype_bytes=2,
            capacity_bytes=232448,
        )
    tiles = [(seed[ROW_TILE], seed[WIDTH]) for seed in seeds]
    every_tile = [
        (rows, width) for rows in (128, 256) for width in (128, 192, 224, 256)
    ]
    assert tiles[:8] == every_tile
    assert len(seeds) > 8 and set(tiles) == set(every_tile)
    for seed in seeds[:8]:
        assert seed["tcgen05_cluster_n"] == 1 and seed["tcgen05_c_stages"] == 2
        assert BALANCED not in seed.config and PANEL_ALTERNATE not in seed.config
    # Behind the leaders the tiles follow each other as before.
    rest = [
        tile for index, tile in enumerate(tiles[8:]) if tile != tiles[8:][index - 1]
    ]
    assert rest == every_tile


def test_tall_groups_lead_with_the_256_row_tiles() -> None:
    """Where the groups average a 256-row tile or more, the leading seeds are
    the 256-row tiles, the ring that holds the most operand columns (stages
    times the column tile) first: a reader of the head, or of the first M,N
    seed alone, meets the tiles such a contraction runs fastest on. One row
    a group short of that the tile order stands, and the kernel's own seeds
    take the order from its binding's rows."""
    tall = [
        (256, 224, 7),
        (256, 256, 6),
        (256, 192, 6),
        (256, 128, 8),
        (128, 256, 8),
        (128, 224, 9),
        (128, 192, 10),
        (128, 128, 13),
    ]
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), _args(4096, 16, 1536, 2048))

        def leaders(rows: int) -> list[tuple[int, int, int]]:
            seeds = heuristics._tcgen05_grouped_mn_device_tile_seeds(
                bound.config_spec,
                groups=16,
                n=1536,
                k=2048,
                b_major="k",
                dtype_bytes=2,
                output_dtype_bytes=2,
                capacity_bytes=232448,
                rows=rows,
            )
            return [
                (seed[ROW_TILE], seed[WIDTH], seed["tcgen05_ab_stages"])
                for seed in seeds[:8]
            ]

        assert leaders(16 * 256) == tall
        assert leaders(16 * 256 - 1) == sorted(tall)
        assert leaders(0) == sorted(tall)
        proposals = [
            (seed[ROW_TILE], seed[WIDTH], seed["tcgen05_ab_stages"])
            for seed in bound.config_spec.compiler_seed_configs
            if seed.get(ORIENTATION) == "mn"
        ]
        assert proposals[:8] == tall
        short = cpu_bind(with_index_type(_kernel()), _args(2048, 16, 1536, 2048))
        proposals = [
            (seed[ROW_TILE], seed[WIDTH], seed["tcgen05_ab_stages"])
            for seed in short.config_spec.compiler_seed_configs
            if seed.get(ORIENTATION) == "mn"
        ]
        assert proposals[:8] == sorted(tall)


def test_a_program_on_a_fresh_output_seeds_mn_with_immutable_inputs() -> None:
    """A worklist that stores a program of its accumulator has no output
    descriptor, so the bounded D shift is not its choice. On an output it
    allocates the pure worklist proof still holds for its reads: every M,N
    seed takes full-allocation A alone, a sampled M,N worklist keeps it, and
    the kernel renders on fixed input maps. The same program into a caller's
    output has no such proof: its seeds leave the option out."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_gate_into_fresh_output, _args(1024, 4, 512, 128))
        spec = bound.config_spec
        facts = spec._cute_tcgen05_config
        assert facts.grouped_worklist_program
        assert facts.grouped_mn_full_allocation_supported
        assert not facts.grouped_d_shift_supported
        assert not facts.grouped_guarded_d_shift_supported
        proposals = [
            seed for seed in spec.compiler_seed_configs if seed.get(ORIENTATION) == "mn"
        ]
        assert proposals
        for seed in proposals:
            assert seed.get("tcgen05_grouped_full_allocation_a") is True
            assert "tcgen05_grouped_d_shift" not in seed.config
        assert "tcgen05_grouped_d_shift" not in spec._flat_fields()
        sample = helion.Config(**proposals[0].config)
        spec.normalize(sample, _fix_invalid=True)
        assert sample.config["tcgen05_grouped_full_allocation_a"] is True
        source = bound.to_code(proposals[0])
        assert NATIVE_WORKLIST in source
        assert cute_worklist_program.WORKLIST_PROGRAM in source
        assert "'full_allocation_a': True" in source
        assert "update_tensormap(" not in source

        callers = cpu_bind(
            cute_worklist_program.gated,
            (*cute_worklist_program.operands(width=256), "swiglu"),
        )
        facts = callers.config_spec._cute_tcgen05_config
        assert facts.grouped_worklist_program
        assert not facts.grouped_mn_full_allocation_supported
        proposals = [
            seed
            for seed in callers.config_spec.compiler_seed_configs
            if seed.get(ORIENTATION) == "mn"
        ]
        assert proposals
        assert not any(
            "tcgen05_grouped_full_allocation_a" in seed.config for seed in proposals
        )


@pytest.mark.parametrize(
    "columns,width,refusal",
    [
        # 448 columns are no whole cluster of two 128-column tiles, nor of
        # two 256-column ones, the width of a config that names none
        (448, 128, "mn_complete_n_clusters"),
        (448, None, "mn_complete_n_clusters"),
        # six 224-column tiles are three whole clusters, and eleven logical
        # 128-column tiles: the scheduler's grid would pad a cluster
        (1344, 224, "N tile count"),
        # the same two refusals on whole logical tiles: 512 columns are no
        # whole cluster of two 192-column tiles, and four 224-column tiles
        # are two whole clusters over seven logical tiles
        (512, 192, "mn_complete_n_clusters"),
        (896, 224, "N tile count"),
    ],
)
def test_repair_drops_the_n_pair_codegen_refuses(
    columns: int, width: int | None, refusal: str
) -> None:
    """The post-pass keeps an M,N worklist's pair only where codegen runs it:
    whole clusters of two physical tiles over an even count of logical ones.
    Any other pair takes one N peer, and the repaired config renders. On a
    partial last logical tile the pass did that before it knew the
    worklist's own tile; on whole logical tiles it left the refused pair."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(index_dtype=torch.int32), _args(512, 4, columns, 256))
        with pytest.raises(exc.BackendUnsupported, match=refusal):
            bound.to_code(helion.Config.from_dict(_n_pair(width)))
        repaired = _n_pair(width)
        with bound.env:
            bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["tcgen05_cluster_n"] == 1
        code = bound.to_code(helion.Config.from_dict(repaired))
        assert "._helion_cute_cluster_shape = (2, 1, 1)" in code


@pytest.mark.parametrize(
    "columns,width,peers",
    [
        # the two pairs codegen refuses on whole logical tiles,
        (512, 192, 1),
        (896, 224, 1),
        # and the pair it runs
        (448, 224, 2),
    ],
)
def test_repair_judges_the_n_pair_under_a_dynamic_row_count(
    columns: int, width: int, peers: int
) -> None:
    """The worklist's rule reads N and the tile, not M or K: the post-pass
    judges the pair of a worklist whose row count is no compile-time constant
    as well. The dense rule's guard on three static extents used to return
    before the worklist was looked at, and left the refused pair."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), _args(512, 4, columns, 256))
        state = bound.config_spec._cute_tcgen05_config
        assert state.matmul_compile_time_static_extents == (512, columns, 256)
        # what the preflight plan records for a dynamic M
        state.matmul_compile_time_static_extents = (None, columns, 256)
        repaired = _n_pair(width)
        with bound.env:
            bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["tcgen05_cluster_n"] == peers
        assert repaired["tcgen05_grouped_worklist_mma_n"] == width


def test_raw_seeds_name_no_n_pair_codegen_refuses() -> None:
    """The compiler's seeds are also read as they are (the autotuner's LLM
    prompt lists them, the search takes its choices of N peers from them), so
    the builder names two N peers only where codegen runs them. On 896
    columns the one width whose clusters are whole is 224, two clusters over
    seven logical tiles, a pair codegen refuses: no seed names two peers
    there, every width keeps its one-peer seeds, and the search has no second
    peer to sample, which the repair would only turn into the first."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        spec = cpu_bind(_kernel(), _args(512, 4, 896, 256)).config_spec
        mn = [
            seed
            for seed in spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
        ]
        assert {seed["tcgen05_grouped_worklist_mma_n"] for seed in mn} == {
            128,
            192,
            224,
            256,
        }
        assert all(seed["tcgen05_cluster_n"] == 1 for seed in mn)
        assert spec._flat_fields()["tcgen05_cluster_n"].choices == (1,)


@pytest.mark.parametrize(
    "updates",
    [
        {"b_major": "col"},
        {"dtype_bytes": 4},
        {"k": 96},
        {"groups": 1 << 30},
        {"capacity_bytes": 1},
    ],
)
def test_seed_helper_rejects_unproved_or_out_of_domain_inputs(updates) -> None:
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), _args(512, 4, 256, 256))
        values = {
            "groups": 4,
            "n": 256,
            "k": 256,
            "b_major": "k",
            "dtype_bytes": 2,
            "output_dtype_bytes": 2,
            "capacity_bytes": 232448,
        }
        values.update(updates)
        assert not heuristics._tcgen05_grouped_mn_device_tile_seeds(
            bound.config_spec, **values
        )


def test_list_a_bind_keeps_holds_its_panel_seeds_past_the_raster_domain() -> None:
    """The M,N seeds in panels are listed inside the index domain of the
    panel raster at the bind's rows (rows times columns in a signed 32-bit
    integer): past it they are left out.  A bind that keeps the list it had
    (``established``: not every tensor of it is proven within the reach of
    its row indices) loses no seed to that domain: its list does not read
    the rows, and holds the panel seeds."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        spec = cpu_bind(_kernel(), _args(512, 4, 256, 256)).config_spec
        assert spec.tcgen05.grouped_device_mn_swizzle_supported

        def seeds(rows: int, established: bool = False) -> list[helion.Config]:
            return heuristics._tcgen05_grouped_mn_device_tile_seeds(
                spec,
                groups=4,
                n=256,
                k=256,
                b_major="k",
                dtype_bytes=2,
                output_dtype_bytes=2,
                capacity_bytes=232448,
                rows=rows,
                established=established,
            )

        def panels(configs: list[helion.Config]) -> list[helion.Config]:
            return [
                config
                for config in configs
                if config.get("tcgen05_l2_swizzle_size", 1) > 1
            ]

        assert panels(seeds(512)) and not panels(seeds(1 << 24))
        kept = seeds(1 << 24, established=True)
        assert panels(kept) and kept == seeds(512, established=True)
        assert len(kept) == len(seeds(512))


def test_mn_seed_configs_are_in_a_fresh_full_search_population() -> None:
    args = _args(2048, 16, 1536, 2048)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), args)
        assert bound.config_spec.compiler_seed_overflow_requested
        rng_state = random.getstate()
        try:
            random.seed(9927)
            search = LFBOTreeSearch(
                bound,
                args,
                **LFBOTreeSearch.get_kwargs_from_profile(
                    get_effort_profile("full"), bound.settings
                ),
            )
            configs = [
                search.config_gen.unflatten(row)
                for row in checked_initial_population(search)
            ]
            mn = [
                config
                for _, config in search.config_gen.seed_flat_config_pairs()
                if config.get("tcgen05_grouped_worklist_orientation") == "mn"
            ]
            assert mn
            assert all(
                config in configs
                for _, config in search.config_gen.seed_flat_config_pairs()
            )
            missing = [config for config in mn if config not in configs]
            assert not missing, [
                (
                    config.block_sizes,
                    config["tcgen05_grouped_worklist_source_m_tile"],
                    config["tcgen05_grouped_worklist_mma_n"],
                    config["tcgen05_cluster_n"],
                    config["tcgen05_ab_stages"],
                    config["tcgen05_c_stages"],
                )
                for config in missing
            ]
            assert all(config.block_sizes[2] == 64 for config in mn)
            assert all(config.block_sizes == [256, 128, 64] for config in mn)
            for row, column, cluster_n, c_stages in (
                (128, 192, 2, 3),
                (256, 224, 1, 2),
            ):

                def matches(
                    config,
                    row=row,
                    column=column,
                    cluster_n=cluster_n,
                    c_stages=c_stages,
                ):
                    return (
                        config.get("tcgen05_grouped_worklist_orientation") == "mn"
                        and config.get("tcgen05_grouped_worklist_source_m_tile") == row
                        and config.get("tcgen05_grouped_worklist_mma_n") == column
                        and config.get("tcgen05_cluster_n") == cluster_n
                        and config.get("tcgen05_c_stages") == c_stages
                        and config.get("tcgen05_grouped_balanced_workers") is not True
                    )

                raw = next(
                    config
                    for config in bound.config_spec.compiler_seed_configs
                    if matches(config)
                )
                transferred = next(config for config in mn if matches(config))
                assert bound.to_code(raw) == bound.to_code(transferred)
        finally:
            random.setstate(rng_state)


@pytest.mark.parametrize(
    "rows",
    [
        128,  # packed rows under the 256-row logical tile
        512,  # whole 256-row tiles
    ],
)
def test_sampled_orientation_crossings_project_onto_a_physical_mn_worklist(
    rows: int,
) -> None:
    """The two worklist orientations share the flat search coordinates.

    A neighbor that crosses over carries the other orientation's row tile,
    CTA group, fused K tile or inactive width; codegen refuses each of them.
    The search projects such a sample onto a worklist it can render.
    """
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        # 512 complete columns under either buffer
        bound = cpu_bind(_kernel(index_dtype=torch.int32), _args(rows, 4, 512, 256))
        spec = bound.config_spec
        gen = spec.create_config_generation()

        def seed(**values: object) -> helion.Config:
            return next(
                config
                for config in spec.compiler_seed_configs
                if all(config.get(key) == value for key, value in values.items())
            )

        mn = seed(
            **{ORIENTATION: "mn", ROW_TILE: 128, WIDTH: 224, PANEL_ALTERNATE: None},
            tcgen05_cluster_n=1,
        )
        nm_fused = seed(**{ORIENTATION: None, ROW_TILE: 224, FUSED_K: 128})
        nm_one_cta = seed(
            **{ORIENTATION: None, ROW_TILE: 128, FUSED_K: None}, tcgen05_cluster_m=1
        )
        # (start, the sampled coordinates, the projected coordinates)
        cases: list[tuple[helion.Config, dict[str, object], dict[str, object]]] = [
            # Width 224 requires a 2-CTA M,N cluster (1-CTA M,N admits 128/256).
            (mn, {"tcgen05_cluster_m": 1}, {"tcgen05_cluster_m": 2, WIDTH: 224}),
            # ``None`` is the N,M orientation's inactive width.
            (mn, {WIDTH: None}, {WIDTH: 256, "tcgen05_cluster_n": 1}),
            # Only N,M fuses two logical K tiles.
            (mn, {FUSED_K: 128}, {FUSED_K: None, WIDTH: 224}),
            # 512 columns are not complete clusters of two 224-wide peers,
            (mn, {"tcgen05_cluster_n": 2}, {"tcgen05_cluster_n": 1, WIDTH: 224}),
            # but they are of two 256-wide ones: the sampled pair survives.
            (
                mn,
                {WIDTH: None, "tcgen05_cluster_n": 2},
                {WIDTH: 256, "tcgen05_cluster_n": 2},
            ),
            # 224 rows are an N,M tile; the nearest M,N tile is seeded here.
            (mn, {ROW_TILE: 224}, {ROW_TILE: 256, WIDTH: 224}),
            (
                nm_fused,
                {ORIENTATION: "mn"},
                {ROW_TILE: 256, FUSED_K: None, "tcgen05_cluster_m": 2, WIDTH: 256},
            ),
            (
                nm_one_cta,
                {ORIENTATION: "mn", WIDTH: 224},
                {ROW_TILE: 128, "tcgen05_cluster_m": 2, WIDTH: 224},
            ),
        ]
        for start, sampled, projected in cases:
            candidate = helion.Config.from_dict(start.config | sampled)
            # An explicit config keeps the strict refusal.
            with pytest.raises((exc.InvalidConfig, exc.BackendUnsupported)):
                bound.to_code(candidate)
            repaired = gen.unflatten(gen.flatten(candidate))
            assert repaired[ORIENTATION] == "mn", sampled
            assert {key: repaired.get(key) for key in projected} == projected, sampled
            assert gen.unflatten(gen.flatten(repaired)) == repaired, sampled
            assert NATIVE_WORKLIST in bound.to_code(repaired), sampled
        # 1-CTA source_m=128 (and 64) with width in (128, 256) is now a valid
        # 1-CTA M,N worklist and names device_layout_dtype.
        one_cta_mn = helion.Config.from_dict(nm_one_cta.config | {ORIENTATION: "mn"})
        one_cta_src = bound.to_code(one_cta_mn)
        assert NATIVE_WORKLIST in one_cta_src
        assert "'device_layout_dtype': 'torch.int32'" in one_cta_src
        one_cta_repaired = gen.unflatten(gen.flatten(one_cta_mn))
        assert one_cta_repaired[ORIENTATION] == "mn"
        assert one_cta_repaired["tcgen05_cluster_m"] == 1
        assert one_cta_repaired[ROW_TILE] == 128
        assert one_cta_repaired[WIDTH] == 256
        assert gen.unflatten(gen.flatten(one_cta_repaired)) == one_cta_repaired
        assert NATIVE_WORKLIST in bound.to_code(one_cta_repaired)
        one_cta_64 = helion.Config.from_dict(
            one_cta_repaired.config | {ROW_TILE: 64, WIDTH: 128}
        )
        one_cta_64_src = bound.to_code(one_cta_64)
        assert NATIVE_WORKLIST in one_cta_64_src
        assert "'device_layout_dtype': 'torch.int32'" in one_cta_64_src
        with pytest.raises(exc.InvalidConfig, match="requires an N,M worklist"):
            spec.normalized_config(helion.Config.from_dict(mn.config | {FUSED_K: 128}))


def test_sampled_n_pair_walks_whole_clusters_of_an_even_tile_count() -> None:
    """Two N peers of an M,N worklist walk complete clusters of the physical
    width over an even count of the worklist's logical 128-column tiles.

    384 columns are one cluster of two 192-wide peers but three logical tiles,
    and codegen refuses the pair (the persistent scheduler would pad a partial
    cluster): the search drops the sampled peer. A width outside the choices
    is left to the validation, which skips the seed, instead of being divided
    by.
    """
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(index_dtype=torch.int32), _args(512, 4, 384, 256))
        spec = bound.config_spec
        gen = spec.create_config_generation()
        single = next(
            seed
            for seed in spec.compiler_seed_configs
            if seed.get(ORIENTATION) == "mn"
            and seed.get(WIDTH) == 192
            and seed.get("tcgen05_cluster_n") == 1
        )
        pair = helion.Config.from_dict(single.config | {"tcgen05_cluster_n": 2})
        # An explicit config keeps the refusal.
        with pytest.raises(exc.BackendUnsupported, match="N tile count"):
            bound.to_code(pair)
        repaired = gen.unflatten(gen.flatten(pair))
        assert repaired == gen.unflatten(gen.flatten(single))
        assert (repaired[WIDTH], repaired["tcgen05_cluster_n"]) == (192, 1)
        assert NATIVE_WORKLIST in bound.to_code(repaired)
        # No seeded width pairs here, so the inactive width keeps no pair.
        crossed = gen.unflatten(
            gen.flatten(helion.Config.from_dict(pair.config | {WIDTH: None}))
        )
        assert crossed["tcgen05_cluster_n"] == 1
        assert gen.unflatten(gen.flatten(crossed)) == crossed
        assert NATIVE_WORKLIST in bound.to_code(crossed)
        assert all(
            config["tcgen05_cluster_n"] == 1
            for _, config in gen.seed_flat_config_pairs()
            if config.get(ORIENTATION) == "mn"
        )
        malformed = helion.Config.from_dict(pair.config | {WIDTH: 0})
        with pytest.raises(exc.InvalidConfig, match=WIDTH):
            gen.unflatten(gen.flatten(malformed))
        assert gen.user_seed_flat_config_pairs([malformed]) == []


def test_two_peer_mn_worklist_drops_its_panel_alternate_on_the_m_fringe() -> None:
    """Two N peers on rows that do not fill the M tile run the M-edge
    scheduler, which refuses a swizzle; the adaptive panel raster is one."""

    def alternates(bound):
        return [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.get(ORIENTATION) == "mn"
            and seed["tcgen05_cluster_n"] == 2
            and seed.get(PANEL_ALTERNATE) is not None
        ]

    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        # Rows that fill the M tile are seeded with both panels and keep them.
        full = cpu_bind(with_index_type(_kernel()), _args(256, 4, 512, 256))
        full_gen = full.config_spec.create_config_generation()
        seeds = alternates(full)
        assert seeds
        for seed in seeds:
            kept = full_gen.unflatten(full_gen.flatten(seed))
            assert kept[PANEL_ALTERNATE] == seed[PANEL_ALTERNATE]
            assert kept[PANEL_RATIO] == seed[PANEL_RATIO]
        assert NATIVE_WORKLIST in full.to_code(
            full_gen.unflatten(full_gen.flatten(seeds[0]))
        )

        # A 128-row buffer is seeded with neither panel. A sample that names
        # them, here each seed of the full bind, is refused as it stands and
        # repaired to its plain pair.
        bound = cpu_bind(with_index_type(_kernel()), _args(128, 4, 512, 256))
        gen = bound.config_spec.create_config_generation()
        assert not alternates(bound)
        with pytest.raises(exc.BackendUnsupported, match="edge/K-tail shapes"):
            bound.to_code(seeds[0])
        for seed in seeds:
            repaired = gen.unflatten(gen.flatten(seed))
            assert repaired["tcgen05_cluster_n"] == 2
            assert repaired[WIDTH] == seed[WIDTH]
            assert repaired.get(PANEL_ALTERNATE) is None
            assert repaired.get(PANEL_RATIO) is None
        assert NATIVE_WORKLIST in bound.to_code(gen.unflatten(gen.flatten(seeds[0])))
        assert not any(
            config.get(PANEL_ALTERNATE) is not None and config["tcgen05_cluster_n"] == 2
            for _, config in gen.seed_flat_config_pairs()
        )


# 2 cases: the two device models (the tiles and the rings of the seeds are a
# model's).
@pytest.mark.parametrize("model", [B200, GB300], ids=["B200", "GB300"])
def test_a_kernel_without_static_shapes_keeps_its_mn_seeds_in_panels(
    model: TargetFacts,
) -> None:
    """The M,N seeds read a bind's rows as a ranking hint and as the extent
    the raster of a panel is bounded at.  For a kernel without static shapes
    they get none (``rows=None``; the kernel is bound here as Inductor binds
    one whose graph holds every size): such a bind keeps every M,N seed it
    had, the seeds in panels among them, and gains none that needs the rows.
    Its seeds are those of the same kernel with static shapes in another
    order (no seed of a tile leads), and its default is that kernel's.
    The counts are this bind's before the seeds read a row count for a
    panel: 163 seeds, 114 of them M,N and 82 of those in panels."""
    specs = {}
    for static in (False, True):
        kernel = helion.kernel(
            _grouped_offsets_k64.fn,
            backend="cute",
            static_shapes=static,
            autotune_effort="none",
        )
        args = _args(512, 4, 256, 256)
        if not static:
            for tensor in args:
                setattr(tensor, HELION_STATIC_DIMS_ATTR, frozenset(range(tensor.ndim)))
        with cpu_render_target(
            model,
            mma_support=default_cute_mma_support(),
            matmul_num_sm=model.num_sm,
            smem_capacity_bytes=model.smem_capacity_bytes,
            reduction_smem_budget_bytes=model.smem_capacity_bytes,
        ):
            spec = kernel._bind_isolated(args).config_spec
        assert spec.target_device_capability == model.capability
        assert spec.num_sm == model.num_sm
        specs[static] = spec
    seeds = [seed.config for seed in specs[False].compiler_seed_configs]
    mn = [seed for seed in seeds if seed.get(ORIENTATION) == "mn"]
    panels = [seed for seed in mn if seed.get("tcgen05_l2_swizzle_size", 1) > 1]
    assert (len(seeds), len(mn), len(panels)) == (163, 114, 82)
    assert not any("tcgen05_grouped_mixed_rows" in seed for seed in seeds)
    assert sorted(repr(sorted(seed.items())) for seed in seeds) == sorted(
        repr(sorted(seed.config.items())) for seed in specs[True].compiler_seed_configs
    )
    assert specs[False].default_config() == specs[True].default_config()


def test_noncanonical_reduction_does_not_receive_immutable_mn_proposals() -> None:
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_unsupported_k_loop, (*_args(512, 4, 256, 256), 1))
        assert not bound.config_spec._cute_tcgen05_config.grouped_d_shift_supported
        assert not any(
            seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            for seed in bound.config_spec.compiler_seed_configs
        )


def test_mn_descriptor_discount_requires_aligned_tma_inputs() -> None:
    rows, groups, columns, reduction = 512, 4, 512, 256
    storage = torch.empty(rows * reduction + 1, dtype=torch.bfloat16)
    other = _args(rows, groups, columns, reduction)[1:]
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        for offset in (0, 1):
            a = storage[offset : offset + rows * reduction].view(rows, reduction)
            bound = cpu_bind(_kernel(), (a, *other))
            facts = bound.config_spec._cute_tcgen05_config
            assert facts.grouped_d_shift_supported
            assert facts.matmul_operands_tma_provable is (offset == 0)
            mn = [
                seed
                for seed in bound.config_spec.compiler_seed_configs
                if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            ]
            assert bool(mn) is (offset == 0)


def test_a_best_available_seed_legal_under_mn_alone_is_timed_as_changed() -> None:
    # 1,552 columns are no multiple of 32, so the compiler seeds no M,N tile
    # for this bind and the orientation is no coordinate of its search. A
    # config that names the orientation is legal all the same, with 13 A/B
    # stages, a ring deeper than the search samples: flattened, it loses the
    # orientation, and its ring is judged on the config that the search
    # projects the row onto, which takes the deepest ring it fits. The best
    # config of an LLM-guided first stage reaches the second stage as a
    # best-available seed; such a seed is timed as the search changed it,
    # and the stage runs. (A seed whose transfer raises is logged and
    # skipped, as a compiler or user seed is: test_best_available.py.)
    args = _args(2048, 16, 1552, 2048)
    orientation = "tcgen05_grouped_worklist_orientation"
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), args)
        spec = bound.config_spec
        seed = spec.normalized_config(
            helion.Config(
                block_sizes=[256, 128, 64],
                tcgen05_cluster_m=2,
                tcgen05_ab_stages=13,
                tcgen05_grouped_mode="worklist_nm",
                tcgen05_grouped_worklist_orientation="mn",
                tcgen05_grouped_worklist_mma_n=128,
                tcgen05_grouped_full_allocation_a=True,
            )
        )
        assert seed[orientation] == "mn"
        assert seed["tcgen05_ab_stages"] == 13
        # The same tile with 7 A/B stages, a ring that the search samples.
        changed = spec.normalized_config(
            helion.Config(**{**seed.config, "tcgen05_ab_stages": 7})
        )
        assert changed[orientation] == "mn"
        search = LFBOTreeSearch(
            bound,
            args,
            **LFBOTreeSearch.get_kwargs_from_profile(
                get_effort_profile("quick"), bound.settings
            ),
        )
        generation = search.config_gen
        assert not any(
            config.get(orientation) == "mn" for config in spec.compiler_seed_configs
        )
        assert orientation not in generation._flat_fields()
        stages = generation.flat_spec[
            list(generation._flat_fields()).index("tcgen05_ab_stages") + 2
        ]
        assert isinstance(stages, IntegerFragment) and stages.high == 12
        # Both transfer, without the orientation, onto one config at the
        # ring that it fits.
        moved = generation.unflatten(generation.flatten(seed))
        assert moved.get(orientation) is None
        assert moved["tcgen05_ab_stages"] == 6
        assert generation.unflatten(generation.flatten(changed)) == moved
        # A config of the search's own space, which transfers as it is.
        kept = generation.unflatten(generation.default_flat())
        assert generation.unflatten(generation.flatten(kept)) == kept
        search.set_best_available_seed_configs([seed, changed, kept])
        search.log = MagicMock()
        with patch.object(search, "_find_similar_cached_configs", return_value=[]):
            population = search._generate_best_available_population_flat()
        configs = [generation.unflatten(row) for row in population]
    assert configs.count(moved) == 1 and kept in configs
    assert all(config.get(orientation, "nm") == "nm" for config in configs)
    assert not any(
        "Failed to transfer" in str(call) for call in search.log.call_args_list
    )
    # The search says which seeds it does not time as they were given, here
    # the two that it changed; the hybrid search that hands a seed over
    # reads that.
    untimed = search.untimed_best_available_seeds
    assert len(untimed) == 2
    assert untimed[0] is seed
    assert untimed[1] is changed


def test_high_group_count_mn_worklist_emits_epi32_ab6_clc4_and_immut_full_d() -> None:
    """High-E M,N device-offset worklists (e.g. E=128) where default (128, 64)
    C-ring pushes 4-stage CLC below ab_stages=6 recover an explicit (128, 32)
    ab_stages=6 CLC seed and emit the full-tile immutable-D TMA store fast path."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        a, w, offs = _args(131072, 128, 2048, 768)
        out = torch.empty((131072, 2048), dtype=torch.bfloat16)
        bound = cpu_bind(
            with_index_type(_grouped_offsets_into_callers_output),
            (a, w, offs, out),
        )
        seeds = [
            cfg
            for _, cfg in bound.config_spec.create_config_generation().seed_flat_config_pairs()
        ]
        ab6_clc = [
            s
            for s in seeds
            if s.config.get(ORIENTATION) == "mn"
            and s.config.get("tcgen05_cluster_m") == 2
            and s.config.get(ROW_TILE) == 256
            and s.config.get(WIDTH) == 256
            and s.config.get("tcgen05_ab_stages") == 6
            and s.config.get("tcgen05_persistence_model") == "clc_persistent"
            and s.config.get("tcgen05_sched_stage_count") == 4
            and s.config.get("tcgen05_layout_overrides_epi_tile_n") == 32
        ]
        assert ab6_clc
        code = bound.to_code(ab6_clc[0])
        assert "tcgen05_grouped_immut_full_d" in code
        assert "cute.domain_offset(" in code
