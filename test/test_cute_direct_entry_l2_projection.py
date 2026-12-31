from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch

from helion._compiler.cute.tcgen05_config import CuteTcgen05Config
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion.autotuner.block_id_sequence import BlockIdSequence
from helion.autotuner.config_spec import L2GroupingSpec

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from helion.autotuner.config_spec import ConfigSpec


def _metadata(
    monkeypatch: pytest.MonkeyPatch, root_ids: tuple[int, ...], matmul_root: int
) -> CuteTcgen05Config:
    sequence: BlockIdSequence[L2GroupingSpec] = BlockIdSequence()
    for root in root_ids:
        sequence.append(L2GroupingSpec([root, root + 1]))
    metadata = CuteTcgen05Config.__new__(CuteTcgen05Config)
    metadata.config_spec = cast(
        "ConfigSpec",
        SimpleNamespace(
            l2_groupings=sequence, indexing=SimpleNamespace(length=6), device=None
        ),
    )
    metadata.matmul_block_ids = (matmul_root, matmul_root + 1, matmul_root + 2)
    metadata.matmul_compile_time_static_extents = (8192, 4096, 1024)
    metadata.matmul_input_dtype = torch.bfloat16
    metadata.pipeline_smem_facts = None
    metadata.prologue_active = False
    monkeypatch.setattr(
        seeds, "full_tile_direct_entry_seed_eligible", lambda state: True
    )
    monkeypatch.setattr(
        seeds, "full_tile_direct_entry_seed_pipeline", lambda state: (128, 3, 2)
    )
    monkeypatch.setattr(
        facts, "_matmul_seed_block_sizes", lambda state, **kwargs: [256, 256, 128]
    )
    return metadata


@pytest.mark.parametrize(
    "roots,matmul_root,values,expected",
    [
        ((11,), 11, [8], [4]),
        ((3, 11), 11, [8, 16], [8, 4]),
        ((3, 11, 29), 11, [8, 16, 32], [8, 4, 32]),
        ((3, 11, 29), 29, [8, 16, 32], [8, 16, 4]),
    ],
)
def test_direct_entry_projection_owns_only_its_mapped_root(
    monkeypatch: pytest.MonkeyPatch,
    roots: tuple[int, ...],
    matmul_root: int,
    values: list[object],
    expected: list[int],
) -> None:
    metadata = _metadata(monkeypatch, roots, matmul_root)
    original = list(values)
    seed = seeds.full_tile_direct_entry_seed_config(metadata, l2_groupings=values)
    assert seed is not None and seed.l2_groupings == expected
    assert values == original and seed.l2_groupings is not values
    config: dict[str, object] = {
        "l2_groupings": values,
        "tcgen05_tvm_ffi_launch": True,
        "unrelated_coordinate": 7,
        # A kernel's own tunable, named like an option of the pipeline.
        "tcgen05_a_scale": 4,
    }
    repair._fix_target1_tvm_ffi_search_config(metadata, config)
    assert config["l2_groupings"] == expected
    assert config["unrelated_coordinate"] == 7
    assert config["tcgen05_a_scale"] == 4
    assert values == original
    first = deepcopy(config)
    repair._fix_target1_tvm_ffi_search_config(metadata, config)
    assert config == first
    default = seeds.full_tile_direct_entry_seed_config(metadata)
    assert default is not None
    expected_default = [1] * len(roots)
    expected_default[roots.index(matmul_root)] = 4
    assert default.l2_groupings == expected_default


def test_one_root_seed_retains_complete_original_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = _metadata(monkeypatch, (11,), 11)
    seed = seeds.full_tile_direct_entry_seed_config(metadata)
    assert seed is not None
    assert seed.config == {
        "block_sizes": [256, 256, 128],
        "l2_groupings": [4],
        "num_warps": 8,
        "num_stages": 4,
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 3,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_l2_swizzle_size": 1,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_layout_strategy": "explicit_epi_tile",
        "tcgen05_layout_overrides_epi_tile_m": 128,
        "tcgen05_layout_overrides_epi_tile_n": 32,
        "tcgen05_layout_overrides_d_store_box_n": 32,
        "tcgen05_flat_role_coordinates": True,
        "tcgen05_tvm_ffi_launch": True,
    }
    monkeypatch.setattr(
        seeds, "full_tile_direct_entry_seed_eligible", lambda state: False
    )
    values: list[object] = [8]
    assert (
        seeds.full_tile_direct_entry_seed_config(metadata, l2_groupings=values) is None
    )
    assert values == [8]


def test_direct_entry_groups_more_m_tiles_on_a_long_n_sweep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At least 32 N tiles (here 125 of 256 columns): the direct-entry seed
    and its projection group the M tiles whose A stays in L2."""
    metadata = _metadata(monkeypatch, (11,), 11)
    metadata.matmul_compile_time_static_extents = (8192, 32000, 1024)
    seed = seeds.full_tile_direct_entry_seed_config(metadata)
    assert seed is not None and seed.l2_groupings == [32]
    config: dict[str, object] = {"l2_groupings": [8], "tcgen05_tvm_ffi_launch": True}
    repair._fix_target1_tvm_ffi_search_config(metadata, config)
    assert config["l2_groupings"] == [32]
