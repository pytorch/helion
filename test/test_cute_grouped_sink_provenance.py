from __future__ import annotations

from copy import deepcopy

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.target_facts import GB300
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_dense_tcgen05 import wrapper_plans
import helion.language as hl

pytestmark = pytest.mark.cpu_only


# Both kernels name 32-bit row indices: what a bind is offered follows its
# index type, and no test takes the environment's (``HELION_INDEX_DTYPE``).
@helion.kernel(backend="cute", static_shapes=True, index_dtype=torch.int32)
def _project(a, weights, ends, sink, unused, select: int, ownership: hl.constexpr):
    lhs = a
    if ownership == "factory":
        out = torch.empty_like(a)
    elif ownership == "two-factories":
        if select > 0:
            out = torch.empty_like(a)
        else:
            out = torch.zeros_like(a)
    elif ownership == "shifted-factory":
        if select > 0:
            out = torch.empty_like(a)
        else:
            backing = torch.empty(a.numel() + 1, dtype=a.dtype, device=a.device)
            out = backing[1:].view_as(a)
    elif ownership == "factory-or-input":
        if select > 0:
            out = torch.empty_like(a)
        else:
            out = a
    elif ownership == "self-read":
        out = torch.full_like(a, 1)
        lhs = out
    elif ownership == "joined-write":
        if select > 0:
            out = sink
        else:
            out = a
    else:
        out = sink
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, m, n in hl.tile(
        [weights.size(0), lhs.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = ends[g]
        rows = start + m.index
        live = m.index < ends[g + 1] - start
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(lhs.size(1), block_size=bk):
            x = hl.load(lhs, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(out, [rows, n], accum.to(out.dtype), extra_mask=live[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True, index_dtype=torch.int32)
def _project_into(a, weights, ends, sink, unused):
    """``_project`` into the caller's ``sink``, without the branches: host
    code that a bind's key holds, so the bind is held and its output is
    given the launch guard. (``_project`` selects its output by a branch of
    the host code, which no key holds: its bind keeps the worklist configs
    it had, and a caller's tensor had none on an immutable descriptor.)"""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = ends[g]
        rows = start + m.index
        live = m.index < ends[g + 1] - start
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(sink, [rows, n], accum.to(sink.dtype), extra_mask=live[:, None])
    return sink


@pytest.mark.parametrize(
    "ownership",
    [
        "factory",
        "argument",
        "held-argument",
        "joined-write",
        "self-read",
        "two-factories",
        "shifted-factory",
        "factory-or-input",
    ],
)
def test_worklist_sink_and_reads_have_distinct_storage(ownership: str) -> None:
    require_cute_codegen()
    a = torch.empty((256, 256), dtype=torch.bfloat16)
    weights = torch.empty((4, 256, 256), dtype=a.dtype)
    ends = torch.tensor([0, 0, 1, 77, 193])
    sink = torch.empty_like(a)
    # A fifth direct tensor has no loads, stores or emitted kernel formal.
    unused = torch.empty(19)
    config = helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_grouped_mode="worklist_nm",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_grouped_worklist_source_m_tile=32,
        tcgen05_ab_stages=5,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
    )
    with cpu_render_target(GB300, mma_support=default_cute_mma_support()):
        if ownership == "held-argument":
            bound = _project_into.bind((a, weights, ends, sink, unused))
        else:
            bound = _project.bind((a, weights, ends, sink, unused, 1, ownership))
        if ownership in (
            # (the caller's tensor in a bind that is not held: no guard)
            "argument",
            "joined-write",
            "self-read",
            "factory-or-input",
            "shifted-factory",
        ):
            with pytest.raises(
                exc.BackendUnsupported, match="full-allocation|worklist_nm"
            ):
                bound.to_code(config)
            return
        plans = wrapper_plans(bound.to_code(config))
        assert any(p["kind"] == "tcgen05_grouped_static_persistent" for p in plans)
        guards = [p for p in plans if p["kind"] == "helion_mma_dag_alias"]
        if ownership in ("factory", "two-factories"):
            assert not guards
        else:
            assert len(guards) == 1
            assert guards[0]["stored"] == [False, False, False, True]
            assert len(set(guards[0]["tensor_idx"])) == 4


def test_search_repairs_a_flat_grid_for_a_grouped_device_worklist() -> None:
    require_cute_codegen()
    a = torch.empty((256, 256), dtype=torch.bfloat16)
    weights = torch.empty((4, 256, 256), dtype=a.dtype).transpose(1, 2)
    offsets = torch.tensor([0, 0, 1, 77, 193])
    args = (a, weights, offsets, torch.empty_like(a), torch.empty(19))
    candidate = helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="flat",
        tcgen05_persistence_model="non_persistent",
        tcgen05_grouped_mode="worklist_nm",
        tcgen05_grouped_worklist_source_m_tile=128,
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=5,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
    )
    with cpu_render_target(GB300, mma_support=default_cute_mma_support()):
        bound = _project_into.bind(args)
        # Only the search repairs configurations: explicit kernels retain
        # their original admission checks.
        with pytest.raises(exc.BackendUnsupported, match="persistent_pid"):
            bound.to_code(candidate)
        repaired = deepcopy(candidate.config)
        with bound.env:
            bound.config_spec.normalize(repaired, _fix_invalid=True)
        plans = wrapper_plans(bound.to_code(helion.Config.from_dict(repaired)))
    assert repaired["pid_type"] == "persistent_interleaved"
    assert repaired["tcgen05_persistence_model"] == "static_persistent"
    (worklist,) = [p for p in plans if p["kind"] == "tcgen05_grouped_static_persistent"]
    assert worklist["source_m_tile"] == 128 and worklist["device_split_sizes"]
    assert any(p["kind"] == "helion_mma_dag_alias" for p in plans)
