"""compiler_seed_configs called while no CompileEnvironment is active.

The bind calls it inside the bound kernel's environment; a direct call, as
tests and tools make, may come with none active. The CuTe fragment knobs'
fact hooks and the CuTe seed post-processing read the current environment,
so such a call has to give the seeds that the call inside the environment
gives.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.autotuner_heuristics import compiler_seed_configs
from helion._compiler.compile_environment import CompileEnvironment
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _exclusive_prefix(x: torch.Tensor) -> torch.Tensor:
    flat = x.view(-1)
    out = torch.empty_like(flat)
    for _ in hl.grid(1):
        values = flat[:]
        out[:] = hl.cumsum(values, 0, dtype=torch.int32) - values
    return out.view_as(x)


@helion.kernel(backend="cute", static_shapes=True)
def _row_sum(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty([x.size(0)])
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].sum(-1)
    return out


def _row_by_index(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = x.new_empty([8])
    for tile in hl.tile(8):
        row = 4096 * tile.index[:, None] + hl.arange(w[:].size(0))[None, :]
        out[tile] = (x[row] * w[None, :]).sum(-1)
    return out


# The int32 prefix reaches the fragment knobs' fact hooks
# (FragmentKnobHeuristic.register_facts) and the row sum the CuTe seed
# post-processing (CuteFullChunkRowHeuristic.get_seed_configs), both of
# which read CompileEnvironment.current(). The row read by an index reaches
# indexed_row_packet_seed_configs, which reads HostFunction.current() as well
# (without static shapes also for the blocks of a seed's rows). The rows always
# have seeds of their own, so their comparison is not one of two empty lists.
@pytest.mark.parametrize(
    ("kernel", "args", "seeded"),
    [
        (_exclusive_prefix, (torch.zeros((4, 352), dtype=torch.int32),), False),
        (_row_sum, (torch.zeros((8, 512), dtype=torch.float32),), True),
        *(
            (
                helion.kernel(_row_by_index, backend="cute", static_shapes=static),
                (torch.zeros(8 * 4096), torch.zeros(4096)),
                True,
            )
            for static in (True, False)
        ),
    ],
    ids=["int32-prefix", "row-sum", "row-by-index", "dynamic-row-by-index"],
)
def test_a_call_outside_an_environment_gives_the_seeds_of_one_inside(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], seeded: bool
) -> None:
    bound = cpu_bind(kernel, args)
    host = bound.host_function
    assert host is not None
    assert not CompileEnvironment.has_current()
    with patch_target_facts(capability=(10, 0), num_sm=148):
        outside = compiler_seed_configs(bound.env, host.device_ir)
        outside_facts = bound.env.compiler_fact_specialization_facts
        assert not CompileEnvironment.has_current()
        with bound.env:
            inside = compiler_seed_configs(bound.env, host.device_ir)
            assert CompileEnvironment.current() is bound.env
        inside_facts = bound.env.compiler_fact_specialization_facts
    assert not CompileEnvironment.has_current()
    assert outside == inside
    assert inside or not seeded
    by_index = "cute_indexed_row_packets" in bound.config_spec.autotuner_heuristics
    assert by_index is (kernel.fn is _row_by_index)
    assert outside_facts == inside_facts
