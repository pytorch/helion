"""Code shape of the ``cute_pdl`` knob (programmatic dependent launch).

When the knob applies, the module tags the kernel with
``_helion_cute_use_pdl = True`` for the launcher and the kernel executes
``cute.arch.griddepcontrol_wait()`` ahead of dependent loads. Later passes
may hoist register allocations above the wait. Loads, stores, atomics
and bulk copies that depend on the preceding grid must follow it. With
the knob off, the generic launcher adds neither the flag nor the wait.
The kernel with the knob on also releases its
own dependents (``cute_pdl_release``): right after the wait (``entry``, so
the next kernel of a sequence launches early too) or after the body's last
statement (``exit``); ``none`` leaves the implicit trigger at grid
completion; ``last_wave`` guards the entry release to the CTAs of the
launch's last wave (plain entry for a one-wave grid); ``launch`` releases
right ahead of the wait (searched only for a kernel timed in back-to-back
cycles behind its predecessor); ``auto`` (the default,
and the only value searched elsewhere) resolves at codegen to ``entry`` while the
launch grid is known to fit in one wave of resident CTAs and to
``last_wave`` past it or when the host sizes the grid at runtime, counting
the CTAs the launcher receives (every root of a multi-root kernel, the
parent grid of an L2-grouped one, the persistent grid, the cluster size)
against the SM count times the CTAs an SM holds (from the launch block, or
``cute_min_blocks_per_mp`` when set).  The kernels that already
take part in dependent launch (the fission producer that releases its
dependents at entry, the tcgen05 consumer with its role-local wait) are
covered in ``test_cute_materialized_pdl.py`` and ``test_cute_tcgen05_pdl.py``.
Single-token rank-1 recurrence schedules, including the split schedule,
keep stream order for their noncoherent loads. Explicit PDL markers
select ordinary lowering instead. The GPU tests are at the end
of this module.
"""

from __future__ import annotations

import ast
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

from test.test_cute_dynamic_vector_reduction import _bind_rms_norm
from test.test_cute_dynamic_vector_reduction import _dynamic_kernel
from test.test_cute_dynamic_vector_reduction import _rms_norm_specialized_n
from test.test_cute_dynamic_vector_reduction import _rolled_config

import helion
from helion import exc
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.passes import pdl
from helion._compiler.cute.pdl_release import ZERO_FILL_KERNEL_PREFIX
from helion._compiler.cute.pdl_release import block_barriers_per_sm
from helion._compiler.cute.pdl_release import generic_release_rendered
from helion._compiler.cute.pdl_release import last_wave_guard
from helion._compiler.cute.pdl_release import padded_grid_is_resident
from helion._compiler.cute.pdl_release import resident_ctas_per_sm
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import onlyBackends
from helion._testing import patch_target_facts
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_dense_tcgen05 import plain_mm_into as _plain_mm_into
from helion._testing.cute_mma_dag import flat_bmm as _flat_bmm
from helion._testing.cute_pdl import _ATTRIBUTE
from helion._testing.cute_pdl import _RELEASE
from helion._testing.cute_pdl import CONTROL_DELAY as _CONTROL_DELAY
from helion._testing.cute_pdl import PRODUCER_BLOCK as _BLOCK
from helion._testing.cute_pdl import PRODUCER_GRID as _PRODUCER_GRID
from helion._testing.cute_pdl import WAIT_CALL as _WAIT
from helion._testing.cute_pdl import _assert_only_the_dependent_launch_differs
from helion._testing.cute_pdl import _fill_kernels
from helion._testing.cute_pdl import _last_wave_guard
from helion._testing.cute_pdl import _on_and_off
from helion._testing.cute_pdl import attribute_only_control as _attribute_only_control
from helion._testing.cute_pdl import kernel_definition as _kernel_def
from helion._testing.cute_pdl import produce as _produce
from helion._testing.cute_pdl import triton_kernels as _tk
from helion._testing.cute_single_token_rank1 import fast_single_rank1
from helion._testing.cute_single_token_rank1 import single_rank1_config
from helion._testing.cute_single_token_rank1 import single_rank1_inputs
from helion._testing.cute_source import transform_kernel
from helion._testing.cute_vloop_sink_kernels import (
    COLUMN_SUM_SINK_CONFIG as _COLUMN_SUM,
)
from helion._testing.cute_vloop_sink_kernels import col_reduce_max_dynamic
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_dynamic
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_from8_static
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_lower_triangle_static
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_pair_dynamic
from helion._testing.cute_vloop_sink_kernels import col_reduce_sum_static
from helion._testing.cute_vloop_sink_kernels import col_weighted_mean_static
from helion._testing.cute_zero_fill import COLUMN_SUM_CONFIG as _ATOMIC_COLUMN_SUM
from helion._testing.cute_zero_fill import atomic_column_sum
from helion.autotuner.benchmark_prelude import BenchmarkPrelude
from helion.autotuner.benchmark_prelude import PreludeStep
from helion.autotuner.benchmark_prelude import timed_behind
from helion.autotuner.benchmarking import _make_cudagraph_replay
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

pytestmark = pytest.mark.cpu_only

rms_norm_batched = import_example("aot_example").rms_norm_batched

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

cutlass = pytest.importorskip("cutlass")


@pytest.fixture
def cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scale_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * w[tile_n][None, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def two_roots(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two top-level loops: one launch whose grid is the sum of both."""
    m, n = x.size()
    out_x = torch.empty_like(x)
    out_y = torch.empty_like(y)
    for tile_m, tile_n in hl.tile([m, n]):
        out_x[tile_m, tile_n] = x[tile_m, tile_n] * 2
    for tile_m, tile_n in hl.tile([m, n]):
        out_y[tile_m, tile_n] = y[tile_m, tile_n] + 1
    return out_x, out_y


def _launch(code: str) -> tuple[str, int]:
    """The kernel's launcher call's grid expression and its CTA's thread
    count (not the launch of a zero-fill kernel, ``_fill_kernels``)."""
    (call,) = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_launcher"
        and not (
            isinstance(node.args[0], ast.Name)
            and node.args[0].id.startswith(ZERO_FILL_KERNEL_PREFIX)
        )
    ]
    (block,) = [keyword.value for keyword in call.keywords if keyword.arg == "block"]
    assert isinstance(block, ast.Tuple)
    threads = 1
    for element in block.elts:
        assert isinstance(element, ast.Constant)
        threads *= int(element.value)
    return ast.unparse(call.args[1]), threads


def _codes(kernel: helion.Kernel, args: tuple, **config: object) -> tuple[str, str]:
    return _on_and_off(cpu_bind(kernel, args), config)


def test_rank1_noncoherent_loads_need_an_ordered_grid() -> None:
    class WaitAtEntry(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
            node.body[:0] = ast.parse("hl.pdl_launch_dependents()\nhl.pdl_wait()").body
            return node

    explicit = transform_kernel(
        fast_single_rank1,
        WaitAtEntry(),
        name="rank1_with_pdl",
        filename="<rank1 with explicit PDL>",
        namespace=fast_single_rank1.fn.__globals__,
        static_shapes=False,
        fast_math=True,
    )
    with cpu_render_target(capability=(10, 3), fake_device_sm_count=152):
        args = (*single_rank1_inputs(), 1.0e-6, True, 1, False)
        config = single_rank1_config()
        config.config["cute_pdl"] = True
        automatic = cpu_bind(fast_single_rank1, args).to_code(config)
        required = cpu_bind(explicit, args).to_code(single_rank1_config())
    assert "_cute_rank1_load_i32_nc(" in automatic
    assert _ATTRIBUTE not in automatic
    assert _WAIT in required and _ATTRIBUTE in required
    assert "_cute_rank1_load_i32_nc(" not in required


def test_the_column_sum_waits_before_its_first_global_access(cpu_only: None) -> None:
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    on, off = _codes(col_reduce_sum_static, (x,), **_COLUMN_SUM)
    ahead = _assert_only_the_dependent_launch_differs(on, off)
    # With a fill kernel ahead of it the kernel waits late (its row loop runs
    # ahead of the wait, which precedes the atomic into ``out``); without one
    # it waits first.
    assert (ahead != []) == bool(_fill_kernels(on))
    assert on.count(_RELEASE) == 1  # 64 CTAs: one wave
    assert "_vsink_vec" in on
    # The attribute is set on the kernel object the host code launches.
    kernel = _kernel_def(on)
    assert f"_launcher({kernel.name}," in on


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def zero_fill_demo(x: torch.Tensor) -> torch.Tensor:
    """Column sums through atomics into a zero-filled accumulator (the fill
    stays), under a name that begins like a fill kernel's."""
    m, n = x.size()
    out = torch.zeros([n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        hl.atomic_add(out, [tile_n], x[tile_m, tile_n].to(torch.float32).sum(0))
    return out


def test_a_kernel_named_like_a_fill_kernel_keeps_its_kernel_proper(
    cpu_only: None,
) -> None:
    """The device kernel of a kernel ``zero_fill_demo`` begins with the fill
    kernels' prefix. It is the kernel proper all the same, its fill kernel
    is the one the generator's rule names for it, and the release check
    reads the former and never the latter."""
    bound = cpu_bind(zero_fill_demo, (torch.empty(1024, 1024, dtype=torch.bfloat16),))
    on, off = _on_and_off(bound, _ATOMIC_COLUMN_SUM)
    assert "zero_fill_demo._helion_cute_launches = 2" in on
    assert "_helion_cute_launches" not in off
    fill = f"{ZERO_FILL_KERNEL_PREFIX}0_helion_zero_fill_demo"

    def kernels(code: str) -> dict[str, ast.FunctionDef]:
        return {
            node.name: node
            for node in ast.parse(code).body
            if isinstance(node, ast.FunctionDef)
            and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
        }

    assert set(kernels(on)) == {fill, "_helion_zero_fill_demo"}
    assert _kernel_def(on).name == "_helion_zero_fill_demo"
    assert f"_launcher({fill}, " in on
    assert generic_release_rendered(on)
    # With the kernel's own release off only the fill kernel releases at
    # entry, which is no early release of the kernel.
    late = bound.to_code(
        bound.config_spec.normalized_config(
            helion.Config.from_dict(
                _ATOMIC_COLUMN_SUM | {"cute_pdl": True, "cute_pdl_release": "none"}
            )
        )
    )
    assert _kernel_def(late).name == "_helion_zero_fill_demo"
    assert [ast.unparse(s) for s in kernels(late)[fill].body[:2]] == [
        _WAIT,
        _RELEASE,
    ]
    assert not generic_release_rendered(late)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def atomic_copy(x: torch.Tensor) -> torch.Tensor:
    """Atomics into a zero-filled output from the kernel's only loop: the
    fill stays, and nothing touches memory ahead of the first mention of the
    filled tensor."""
    out = torch.zeros(x.size(0), dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(out, [tile], x[tile])
    return out


def test_the_launch_release_stays_ahead_of_the_wait_behind_a_fill_kernel(
    cpu_only: None,
) -> None:
    # Behind its fill kernel the kernel's wait is held back
    # (``passes.pdl.place_late_wait``).  With no memory-touching loop ahead
    # of the first mention of the filled tensor it keeps its plain place,
    # and ``launch`` keeps the release ahead of it; ``auto`` (``entry`` on
    # this one-wave grid of 64 CTAs) keeps it after.  The fill kernel's own
    # source waits before it releases.
    bound = cpu_bind(atomic_copy, (torch.empty(1 << 14, dtype=torch.float32),))
    fill = f"{ZERO_FILL_KERNEL_PREFIX}0_helion_atomic_copy"

    def heads(**placement: object) -> dict[str, list[str]]:
        config = helion.Config(
            block_sizes=[256], num_threads=128, cute_pdl=True, **placement
        )
        code = bound.to_code(bound.config_spec.normalized_config(config))
        return {
            node.name: [ast.unparse(s) for s in node.body[:2]]
            for node in ast.parse(code).body
            if isinstance(node, ast.FunctionDef)
            and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
        }

    assert heads(cute_pdl_release="launch") == {
        "_helion_atomic_copy": [_RELEASE, _WAIT],
        fill: [_WAIT, _RELEASE],
    }
    assert heads() == {
        "_helion_atomic_copy": [_WAIT, _RELEASE],
        fill: [_WAIT, _RELEASE],
    }


def test_dynamic_grids_and_pointwise_kernels_follow_the_grid_rule(
    cpu_only: None,
) -> None:
    x = torch.empty(1000, 1008, dtype=torch.bfloat16)
    on, off = _codes(col_reduce_sum_dynamic, (x,), **_COLUMN_SUM)
    ahead = _assert_only_the_dependent_launch_differs(on, off)
    assert (ahead != []) == bool(_fill_kernels(on))
    # A grid the host sizes at runtime releases from its last wave, sized
    # against the launched grid (512-thread CTAs: 4 per SM, 592 slots).
    assert _last_wave_guard(on) == f"if pdl_cta >= {_GRID_CTAS} - 592:"
    w = torch.empty(1008, dtype=torch.bfloat16)
    pointwise = {"block_sizes": [16, 64], "num_threads": [4, 64]}
    on, off = _codes(scale_rows, (x, w), **pointwise)
    assert _assert_only_the_dependent_launch_differs(on, off) == []
    # 63 x 16 = 1008 static CTAs of 256 threads: 8 per SM, one wave of the
    # 148 SMs' 1184 slots, released at plain entry.
    assert _launch(on) == ("(1008,)", 256)
    assert _last_wave_guard(on) is None
    # At the occupancy the config asks ptxas for (4 CTAs per SM, 592
    # slots) the same grid runs in two waves: the last 592 CTAs release.
    on, off = _codes(scale_rows, (x, w), **pointwise, cute_min_blocks_per_mp=4)
    assert _assert_only_the_dependent_launch_differs(on, off) == []
    assert _last_wave_guard(on) == "if pdl_cta >= 416:"


@pytest.mark.parametrize(
    "kernel,shapes",
    [
        (col_reduce_max_dynamic, [(1000, 1008)]),
        (col_reduce_sum_from8_static, [(1024, 1024)]),
        (col_reduce_sum_lower_triangle_static, [(1024, 1024)]),
        (col_reduce_sum_pair_dynamic, [(1000, 1008), (1000, 1008)]),
        (col_weighted_mean_static, [(1024, 1024), (1024,)]),
    ],
)
def test_column_reductions_take_the_knob_under_their_default_config(
    cpu_only: None, kernel: helion.Kernel, shapes: list[tuple[int, ...]]
) -> None:
    args = tuple(torch.empty(*shape, dtype=torch.bfloat16) for shape in shapes)
    bound = cpu_bind(kernel, args)
    on, off = _on_and_off(bound, dict(bound.config_spec.default_config().config))
    ahead = _assert_only_the_dependent_launch_differs(on, off)
    # A zero-filled accumulator launches as a fill kernel and the wait moves
    # below the reduction loop, right before the atomic into the filled
    # tensor; a kernel without one waits first.
    assert (ahead != []) == bool(_fill_kernels(on))


@pytest.mark.parametrize("static_shapes", [False, True])
def test_hoisted_register_allocations_may_precede_the_wait(
    cpu_only: None, static_shapes: bool
) -> None:
    # The two-pass load fuser runs after the wait is spliced in and hoists
    # its register cache to the top of the kernel.  That is no memory
    # access, so it may sit ahead of the wait; the first load still follows.
    fn = rms_norm_batched.fn if static_shapes else _rms_norm_specialized_n
    x = torch.empty((13, 4096), dtype=torch.bfloat16)
    args = (x, 1e-5)
    bound = cpu_bind(_dynamic_kernel(fn, static_shapes=static_shapes), args)
    config = _rolled_config(bound, rows=4, threads=64, vec=8, chunk=1024)
    on, off = _on_and_off(bound, dict(config.config))
    assert _assert_only_the_dependent_launch_differs(on, off) == [
        "_fuse_cache_0 = cute.make_rmem_tensor(64, cutlass.Uint16)"
    ]
    # ``launch`` puts the release right ahead of the wait, below the hoisted
    # allocation, which the final selection still reads as an early release.
    ahead = _on_and_off(bound, dict(config.config) | {"cute_pdl_release": "launch"})[0]
    assert _releases_ahead_of_the_wait(ahead)
    assert _assert_only_the_dependent_launch_differs(ahead, off) == [
        "_fuse_cache_0 = cute.make_rmem_tensor(64, cutlass.Uint16)"
    ]
    assert generic_release_rendered(ahead)


def test_the_knob_is_a_searchable_boolean(cpu_only: None) -> None:
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_static, (x,))
    spec = bound.config_spec
    assert spec.default_config().config.get("cute_pdl", False) is False
    with pytest.raises(exc.InvalidConfig, match="cute_pdl must be a boolean"):
        spec.normalized_config(helion.Config(**_COLUMN_SUM, cute_pdl="yes"))
    assert (
        spec.normalized_config(helion.Config(**_COLUMN_SUM, cute_pdl=False)).config[
            "cute_pdl"
        ]
        is False
    )
    # The search space carries the knob as a boolean fragment and searches
    # both values for this kernel (no GEMM, sm_100 target).
    from helion.autotuner.config_generation import ConfigGeneration

    generation = ConfigGeneration(spec)
    assert "cute_pdl" in {key for key, _count, _seq in spec.flat_key_layout()}
    assert spec._flat_fields()["cute_pdl"].search_choices == (False, True)
    values = {
        generation.unflatten(generation.flatten(config)).config.get("cute_pdl")
        for config in (
            helion.Config(**_COLUMN_SUM, cute_pdl=True),
            helion.Config(**_COLUMN_SUM, cute_pdl=False),
        )
    }
    assert values == {True, False}


def test_pre_hopper_targets_neither_search_nor_apply_the_knob(
    cpu_only: None,
) -> None:
    # ``griddepcontrol`` needs sm_90: below it the fragment offers only the
    # off value and an explicit ``cute_pdl=True`` generates the knob-off code.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_static, (x,))
    spec = bound.config_spec
    with patch.object(spec, "target_device_capability", (8, 0)):
        assert spec._flat_fields()["cute_pdl"].search_choices == (False,)
        on, off = _on_and_off(bound, _COLUMN_SUM)
    assert _WAIT not in on and _ATTRIBUTE not in on
    assert on == off


def _release_code(bound: Any, config: dict[str, object], placement: str) -> str:
    spec = bound.config_spec
    base = {
        key: value
        for key, value in config.items()
        if key not in ("cute_pdl", "cute_pdl_release")
    }
    return bound.to_code(
        spec.normalized_config(
            helion.Config.from_dict(
                base | {"cute_pdl": True, "cute_pdl_release": placement}
            )
        )
    )


def _releases_ahead_of_the_wait(code: str) -> bool:
    """Whether the kernel's only release is the statement right before its
    wait (``launch``)."""
    statements = [ast.unparse(s) for s in _kernel_def(code).body]
    wait = statements.index(_WAIT)
    return (
        wait > 0
        and statements[wait - 1] == _RELEASE
        and _RELEASE not in (statements[wait + 1 :])
    )


def test_the_release_placements_add_one_line_in_the_named_spot(
    cpu_only: None,
) -> None:
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_static, (x,))
    on, _off = _on_and_off(bound, _COLUMN_SUM)
    # ``entry`` is the knob-on code of the tests above; ``none`` is that code
    # without the release.
    assert _release_code(bound, _COLUMN_SUM, "entry") == on
    none = _release_code(bound, _COLUMN_SUM, "none")
    assert _RELEASE not in none
    assert none.splitlines() == [
        line for line in on.splitlines() if _RELEASE not in line
    ]
    for placement in ("exit", "entry", "launch"):
        code = _release_code(bound, _COLUMN_SUM, placement)
        assert code.count(_RELEASE) == 1, placement
        stripped = [line for line in code.splitlines() if _RELEASE not in line]
        assert stripped == none.splitlines(), placement
        statements = [ast.unparse(s) for s in _kernel_def(code).body]
        wait = statements.index(_WAIT)
        if placement == "entry":
            # Right after the wait: the dependents may launch before this
            # kernel's first memory access, their own wait orders them.
            assert statements[wait + 1] == _RELEASE
        elif placement == "launch":
            # Right ahead of the wait: the dependents may launch before this
            # kernel's own predecessor completes.  Among finalists a search
            # cannot tell apart it ranks with the configs that release
            # nothing early, behind ``entry``.
            assert _releases_ahead_of_the_wait(code)
            config = bound.config_spec.normalized_config(
                helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_pdl_release=placement)
            )
            assert CuteBackend.finalist_preference(config, lambda c=code: c) == 2
        else:
            # After the body's last statement, with the body between.
            assert statements[-1] == _RELEASE
            assert len(statements) - 1 > wait + 1


def test_the_release_knob_rides_on_cute_pdl(cpu_only: None) -> None:
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_static, (x,))
    spec = bound.config_spec
    assert "cute_pdl_release" not in spec.default_config().config
    # Without the knob the placement has nothing to act on: the default one
    # (``auto``) is dropped, a non-default one stays (inert, so a flat
    # configuration round-trips through the search) and either way the code
    # is the knob-off code.
    plain = bound.to_code(spec.normalized_config(helion.Config(**_COLUMN_SUM)))
    off = spec.normalized_config(
        helion.Config(**_COLUMN_SUM, cute_pdl=False, cute_pdl_release="auto")
    )
    assert "cute_pdl_release" not in off.config
    assert bound.to_code(off) == plain
    for placement in ("entry", "none", "exit", "last_wave"):
        off_placed = spec.normalized_config(
            helion.Config(**_COLUMN_SUM, cute_pdl=False, cute_pdl_release=placement)
        )
        assert off_placed.config["cute_pdl_release"] == placement
        assert bound.to_code(off_placed) == plain
    on = spec.normalized_config(
        helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_pdl_release="none")
    )
    assert on.config["cute_pdl_release"] == "none"
    # Knob on without a placement: the default (``auto``) is implicit and
    # resolves by the grid; 64 CTAs fit in one wave, so it is ``entry``
    # here, and an explicit ``auto`` renders the same.
    implicit = spec.normalized_config(helion.Config(**_COLUMN_SUM, cute_pdl=True))
    assert "cute_pdl_release" not in implicit.config
    assert bound.to_code(implicit) == _release_code(bound, _COLUMN_SUM, "entry")
    assert _release_code(bound, _COLUMN_SUM, "auto") == bound.to_code(implicit)
    with pytest.raises(exc.InvalidConfig, match="cute_pdl_release must be one of"):
        spec.normalized_config(
            helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_pdl_release="late")
        )
    # ``auto`` is the only searched value: the placement follows the grid,
    # and a kernel whose calls are separated by a plain launch cannot observe
    # its own placement in isolation (a searched placement is a coin flip
    # there, paid by the kernel's dependent in the real call sequence).  The
    # explicit values stay valid for pins and seeds.
    assert spec._flat_fields()["cute_pdl_release"].choices == (
        "auto",
        "entry",
        "none",
        "exit",
        "last_wave",
        "loader_tail",
        "launch",
    )
    assert spec._flat_fields()["cute_pdl_release"].search_choices == ("auto",)
    # The nested-row seeds turn the knob on, leave the placement to its
    # grid-aware default and spread the CTAs to one wave's density.
    from helion._compiler.cute.autotune.heuristics.cute import _dependent_launch

    assert _dependent_launch(spec) == {"cute_pdl": True, "cute_pdl_spread": True}
    # Pre-Hopper targets search neither the knob nor the placement.
    below = cpu_bind(col_reduce_sum_static, (x,)).config_spec
    with patch.object(below, "target_device_capability", (8, 0)):
        assert below._flat_fields()["cute_pdl_release"].search_choices == ("auto",)
        assert _dependent_launch(below) == {}


def test_only_a_search_in_sequence_cycles_samples_the_launch_release(
    cpu_only: None,
) -> None:
    # ``launch`` changes when the next kernel of a sequence launches, which
    # only a search timed in back-to-back cycles behind a prelude reads: a
    # kernel whose settings name that regime samples it
    # (``search_surface.launch_release_observed``), read at bind.  The
    # kernel binds outside the prelude block and searches inside it, as the
    # gfb sequence search does, and its compiler coverage groups (two here)
    # still hold the search space their registration recorded.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    prelude = BenchmarkPrelude((PreludeStep(fn=lambda: None, args=()),), (x,))

    def bind(regime: str) -> Any:
        kernel = helion.kernel(
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            autotune_prelude_regime=regime,
        )(col_reduce_sum_static.fn)
        spec = cpu_bind(kernel, (x,)).config_spec
        assert spec.compiler_coverage_groups
        return spec

    def search_choices(spec: Any) -> tuple[object, ...]:
        with timed_behind(prelude):
            spec.create_config_generation().initial_population_view()
            field = spec._flat_fields()["cute_pdl_release"]
        assert isinstance(field, EnumFragment)
        assert field.search_choices is not None
        return field.search_choices

    cycle = bind("cycle")
    assert search_choices(cycle) == ("auto", "launch")
    assert search_choices(bind("flush")) == ("auto",)

    # A candidate's ``launch`` stays only in such a search behind a prelude;
    # the same kernel searched with none (its harness tuned it alone) reads
    # it as ``auto``, which no isolated timing can tell apart from it.
    def searched_release(behind: bool) -> object:
        config = cycle.normalized_config(
            helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_pdl_release="launch")
        )
        with timed_behind(prelude if behind else None):
            generation = cycle.create_config_generation()
            _flat, searched = generation.canonicalize_flat(generation.flatten(config))
        return searched.config["cute_pdl_release"]

    assert searched_release(True) == "launch"
    assert searched_release(False) == "auto"


def test_a_proposed_launch_release_stays_only_where_the_search_ranks_it(
    cpu_only: None,
) -> None:
    # A proposal (an LLM's reply) reaches the search from outside its flat
    # fields (``ConfigSpec.search_proposal``): its ``launch`` reads as
    # ``auto`` as a decoded candidate's does, unless the search times behind
    # a prelude in cycles or an override of the release keeps it.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    prelude = BenchmarkPrelude((PreludeStep(fn=lambda: None, args=()),), (x,))
    kernel = helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        autotune_prelude_regime="cycle",
    )(col_reduce_sum_static.fn)
    spec = cpu_bind(kernel, (x,)).config_spec
    proposal = spec.normalized_config(
        helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_pdl_release="launch")
    )

    def admitted(behind: bool, overrides: dict[str, object] | None = None) -> object:
        with timed_behind(prelude if behind else None):
            config, _returned = spec.search_proposal(proposal, overrides)
        return config.config["cute_pdl_release"]

    assert admitted(True) == "launch"
    assert admitted(False) == "auto"
    assert admitted(False, {"cute_pdl_release": "launch"}) == "launch"


def test_a_kernel_with_a_deferred_wait_releases_behind_its_entry_wait() -> None:
    # ``launch`` puts the release ahead of the kernel's own wait.  A kernel
    # that ``cute_pdl_defer_wait`` gave a wait mode is an anchor of the
    # capture guard (``runtime.cute.capture_pdl.CaptureGuard``): the guard
    # lets a dependent read ahead of its wait behind this kernel's entry
    # wait only because every CTA of this kernel releases after waiting.
    # Such a kernel takes ``entry`` for ``launch``, as the paged attention
    # plans do; every other placement is the config's.

    def placement(
        release: str,
        *,
        deferred: object = None,
        plans: tuple[dict[str, object], ...] = (),
    ) -> str:
        fn = SimpleNamespace(
            codegen=None,
            config=SimpleNamespace(config={"cute_pdl_release": release}),
            cute_state=SimpleNamespace(
                lanes=SimpleNamespace(
                    pdl_deferred_wait=deferred, pdl_loader_tail_release=False
                ),
                tcgen05=SimpleNamespace(pdl_entry_wait=False),
            ),
        )
        state = SimpleNamespace(wrapper_plans=list(plans))
        with patch.object(pdl, "cute_codegen_state", return_value=state):
            return pdl._pdl_release_placement(cast("Any", fn))

    assert placement("launch") == "launch"
    assert placement("launch", deferred=object()) == "entry"
    assert placement("launch", plans=({"kind": "helion_paged_attention"},)) == "entry"
    for release in ("entry", "exit", "none", "last_wave"):
        assert placement(release, deferred=object()) == release


def test_the_flat_round_trip_keeps_the_grid_rule(cpu_only: None) -> None:
    # The search canonicalizes every compiler seed and pinned finalist
    # through flatten -> unflatten, which fills every field of the flat
    # configuration.  A config with the knob on and no placement (the seeds,
    # every stored record) must render the same code afterwards: the flat
    # default is ``auto`` and the grid rule is applied at codegen, so a
    # multi-wave kernel is not pinned with the entry release it never had.
    from helion.autotuner.config_generation import ConfigGeneration

    x = torch.empty(1000, 1008, dtype=torch.bfloat16)
    w = torch.empty(1008, dtype=torch.bfloat16)
    bound = cpu_bind(scale_rows, (x, w))
    spec = bound.config_spec
    generation = ConfigGeneration(spec)
    pointwise = {"block_sizes": [16, 64], "num_threads": [4, 64], "cute_pdl": True}
    for hint, guard in ((0, None), (4, "if pdl_cta >= 416:")):
        config = dict(pointwise)
        if hint:
            config["cute_min_blocks_per_mp"] = hint
        seed = spec.normalized_config(helion.Config(**config))
        assert "cute_pdl_release" not in seed.config
        code = bound.to_code(seed)
        assert _last_wave_guard(code) == guard
        _flat, canonical = generation.canonicalize_flat(generation.flatten(seed))
        assert canonical.config["cute_pdl_release"] == "auto"
        assert bound.to_code(canonical) == code
        # An explicit placement survives the round trip as given.
        for placement in ("entry", "none", "exit", "last_wave"):
            placed = spec.normalized_config(
                helion.Config(**config, cute_pdl_release=placement)
            )
            _flat, canonical = generation.canonicalize_flat(generation.flatten(placed))
            assert canonical.config["cute_pdl_release"] == placement
            assert bound.to_code(canonical) == bound.to_code(placed)


def test_the_implicit_release_follows_the_grid(cpu_only: None) -> None:
    # 1024 x 1024 under blocks [1024, 16]: a static grid of 64 CTAs of 512
    # threads, four of which fit an SM's 2048 thread slots.  With the
    # placement unnamed the kernel releases at entry while the grid fits in
    # one wave of the machine (SM count times the CTAs an SM holds), and
    # from the CTAs of its last wave once it needs more; an explicit
    # placement is taken as given.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_static, (x,))
    spec = bound.config_spec
    implicit = spec.normalized_config(helion.Config(**_COLUMN_SUM, cute_pdl=True))
    entry = _release_code(bound, _COLUMN_SUM, "entry")
    none = _release_code(bound, _COLUMN_SUM, "none")
    assert _launch(entry) == ("(64,)", 512)
    with patch.object(spec, "num_sm", 16):  # 64 slots
        assert bound.to_code(implicit) == entry
    with patch.object(spec, "num_sm", 15):  # 60 slots
        code = bound.to_code(implicit)
        assert code == _release_code(bound, _COLUMN_SUM, "last_wave")
        assert _last_wave_guard(code) == "if pdl_cta >= 4:"
        assert _release_code(bound, _COLUMN_SUM, "entry") == entry
        assert _release_code(bound, _COLUMN_SUM, "none") == none
        # ``cute_min_blocks_per_mp`` names the occupancy the config asks
        # ptxas for; it cannot raise the estimate above the thread limit.
        eight_per_sm = spec.normalized_config(
            helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_min_blocks_per_mp=8)
        )
        assert _last_wave_guard(bound.to_code(eight_per_sm)) == "if pdl_cta >= 4:"
    with patch.object(spec, "num_sm", 32):  # 128 slots by threads, 32 at 1 CTA/SM
        assert bound.to_code(implicit) == entry
        one_per_sm = spec.normalized_config(
            helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_min_blocks_per_mp=1)
        )
        assert _last_wave_guard(bound.to_code(one_per_sm)) == "if pdl_cta >= 32:"
    # An unknown SM count (CPU targets) keeps the default.
    with patch.object(spec, "num_sm", 1):
        assert bound.to_code(implicit) == entry


def test_the_resident_capacity_follows_the_launch_block() -> None:
    # The CTAs an SM holds: the thread limit (2048 threads, at most 32 CTAs)
    # unless the config asked ptxas for an occupancy, which is then the
    # estimate, bounded by the thread limit; without a launch shape only the
    # hint, or one CTA, is known.
    assert resident_ctas_per_sm(None, 0) == 1
    assert resident_ctas_per_sm(None, 4) == 4
    assert resident_ctas_per_sm(256, 0) == 8
    assert resident_ctas_per_sm(1024, 0) == 2
    assert resident_ctas_per_sm(32, 0) == 32
    assert resident_ctas_per_sm(512, 8) == 4
    assert resident_ctas_per_sm(512, 2) == 2
    assert resident_ctas_per_sm(256, 0, max_threads_per_sm=1536) == 6


def _implicit_code(bound: Any, **config: object) -> str:
    return bound.to_code(
        bound.config_spec.normalized_config(helion.Config(**config, cute_pdl=True))
    )


def test_the_implicit_release_counts_the_launch_grid(cpu_only: None) -> None:
    # The rule sizes the grid the launcher receives, not the program ids of
    # one strategy: 148 SMs, 256-thread CTAs, 8 per SM, 1184 slots.
    x = torch.empty(1000, 1008, dtype=torch.bfloat16)
    w = torch.empty(1008, dtype=torch.bfloat16)
    pointwise = {"block_sizes": [16, 64], "num_threads": [4, 64]}
    # Two top-level loops launch the sum of their grids: 2 x 1008 CTAs need
    # two waves; 2 x 256 fit one.
    bound = cpu_bind(two_roots, (x, x.clone()))
    code = _implicit_code(
        bound, block_sizes=[16, 64, 16, 64], num_threads=[4, 64, 4, 64]
    )
    assert _launch(code) == ("(2016,)", 256)
    assert code.count(_WAIT) == 1 and code.count(_RELEASE) == 1
    assert _last_wave_guard(code) == "if pdl_cta >= 832:"
    code = _implicit_code(
        bound, block_sizes=[64, 64, 64, 64], num_threads=[4, 64, 4, 64]
    )
    assert _launch(code) == ("(512,)", 256)
    assert _last_wave_guard(code) is None
    # L2 grouping reorders the parent grid without resizing it: 1008 CTAs
    # fit at 8 per SM, not at the 4 the hint asks for.
    bound = cpu_bind(scale_rows, (x, w))
    code = _implicit_code(bound, **pointwise, l2_groupings=[4])
    assert _launch(code) == ("(1008,)", 256)
    assert _last_wave_guard(code) is None
    code = _implicit_code(
        bound, **pointwise, l2_groupings=[4], cute_min_blocks_per_mp=4
    )
    assert _last_wave_guard(code) == "if pdl_cta >= 416:"
    # A persistent launch is ``_NUM_SM * num_sm_multiplier`` CTAs however
    # many virtual tiles it walks: one wave at a multiplier the occupancy
    # covers, more past it.
    code = _implicit_code(bound, **pointwise, pid_type="persistent_blocked")
    assert _launch(code) == ("(_NUM_SM,)", 256)
    assert _last_wave_guard(code) is None
    code = _implicit_code(
        bound, **pointwise, pid_type="persistent_interleaved", num_sm_multiplier=8
    )
    assert _launch(code) == ("(_NUM_SM * 8,)", 256)
    assert _last_wave_guard(code) is None
    code = _implicit_code(
        bound, **pointwise, pid_type="persistent_blocked", num_sm_multiplier=16
    )
    assert _launch(code) == ("(_NUM_SM * 16,)", 256)
    assert _last_wave_guard(code) == "if pdl_cta >= 1184:"
    # A cluster launch multiplies the grid by the cluster size: 4 rows on a
    # (1, 2, 1) cluster are 8 CTAs.
    bound, _arguments = _bind_rms_norm(
        torch.empty((4, 8192), dtype=torch.bfloat16), static_shapes=True
    )
    spec = bound.config_spec
    rolled = _rolled_config(bound, threads=128, vec=8, chunk=2048, reload="gmem")
    clustered = spec.normalized_config(
        helion.Config.from_dict(
            {
                **rolled.config,
                "cute_cluster_n": 2,
                "cute_pdl": True,
                "cute_min_blocks_per_mp": 1,
            }
        )
    )
    for num_sm, guard in ((8, None), (7, "if pdl_cta >= 1:")):
        with patch.object(spec, "num_sm", num_sm):
            code = bound.to_code(clustered)
        assert "_helion_cute_cluster_shape = (1, 2, 1)" in code
        assert _launch(code) == ("(*(4,), 2)", 128)
        assert _last_wave_guard(code) == guard, num_sm
    # ``cute_pdl_spread`` settles nothing for a cluster launch, whose CTAs
    # are placed a cluster at a time: the eight CTAs on 7 SMs keep the guard
    # behind the pad, though two 128-thread CTAs per SM are within the
    # bounds of ``padded_grid_is_resident``.  The same rows without clusters
    # (four CTAs on 3 SMs, two per SM) get the plain release from the pad.
    for cluster, num_sm, pad, guard in (
        (2, 7, 76761, "if pdl_cta >= 1:"),
        (1, 3, 76785, None),
    ):
        config = {**clustered.config, "cute_cluster_n": cluster}
        with patch.object(spec, "num_sm", num_sm):
            bare = bound.to_code(
                spec.normalized_config(helion.Config.from_dict(config))
            )
            code = bound.to_code(
                spec.normalized_config(
                    helion.Config.from_dict({**config, "cute_pdl_spread": True})
                )
            )
        assert _last_wave_guard(bare) == "if pdl_cta >= 1:", cluster
        assert _PAD.format(pad) in code
        assert _last_wave_guard(code) == guard, cluster


_GRID_CTAS = (
    "cutlass.Int32(cute.arch.grid_dim()[0]) * cutlass.Int32(cute.arch.grid_dim()[1])"
    " * cutlass.Int32(cute.arch.grid_dim()[2])"
)


def _without_last_wave(code: str) -> str:
    """``code`` with the index and the guard removed, unparsed (comments
    dropped) for comparison with the ``none`` placement's code."""
    module = ast.parse(code)
    kernel = _kernel_def(code)
    (kernel,) = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == kernel.name
    ]
    wait = [ast.unparse(s) for s in kernel.body].index(_WAIT)
    del kernel.body[wait + 1 : wait + 3]
    return ast.unparse(module)


def test_the_last_wave_release_is_plain_entry_for_a_one_wave_grid(
    cpu_only: None,
) -> None:
    # 64 CTAs of 512 threads on 148 SMs (592 slots): one wave, so the last
    # wave is the whole grid and the placement renders the entry code.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_static, (x,))
    assert _release_code(bound, _COLUMN_SUM, "last_wave") == _release_code(
        bound, _COLUMN_SUM, "entry"
    )


def test_the_last_wave_release_guards_the_entry_release_past_one_wave(
    cpu_only: None,
) -> None:
    # 64 CTAs against 60 slots (15 SMs x 4 CTAs of 512 threads): the CTAs
    # whose dispatch-order index is >= 64 - 60 release at entry, the first
    # four count as released when they exit, so the dependents launch as
    # CTA 4, the first of the last wave, starts.  Nothing else changes: the
    # code without the index and the guarded release is the ``none`` code.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_static, (x,))
    spec = bound.config_spec
    with patch.object(spec, "num_sm", 15):
        code = _release_code(bound, _COLUMN_SUM, "last_wave")
        none = _release_code(bound, _COLUMN_SUM, "none")
    assert _launch(code) == ("(64,)", 512)
    assert code.count(_RELEASE) == 1
    assert _last_wave_guard(code) == "if pdl_cta >= 4:"
    assert _without_last_wave(code) == ast.unparse(ast.parse(none))
    # ``auto`` resolves to the same placement past one wave.
    with patch.object(spec, "num_sm", 15):
        implicit = bound.to_code(
            spec.normalized_config(helion.Config(**_COLUMN_SUM, cute_pdl=True))
        )
    assert implicit == code


def test_the_last_wave_release_sizes_a_dynamic_grid_at_runtime(
    cpu_only: None,
) -> None:
    # The grid of a dynamic column count is the host's: the guard compares
    # the CTA's index against ``grid_dim``'s product less the resident
    # capacity (148 SMs x 4 CTAs of 512 threads = 592), a compile-time
    # constant.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_dynamic, (x,))
    code = _release_code(bound, _COLUMN_SUM, "last_wave")
    assert _launch(code)[0] == "((n + _BLOCK_SIZE_1 - 1) // _BLOCK_SIZE_1,)"
    assert _last_wave_guard(code) == f"if pdl_cta >= {_GRID_CTAS} - 592:"
    none = _release_code(bound, _COLUMN_SUM, "none")
    assert _without_last_wave(code) == ast.unparse(ast.parse(none))
    # ``cute_min_blocks_per_mp`` names the occupancy the config asked for and
    # is the capacity estimate then (148 x 1).
    spec = bound.config_spec
    one_per_sm = bound.to_code(
        spec.normalized_config(
            helion.Config(
                **_COLUMN_SUM,
                cute_pdl=True,
                cute_pdl_release="last_wave",
                cute_min_blocks_per_mp=1,
            )
        )
    )
    assert _last_wave_guard(one_per_sm) == f"if pdl_cta >= {_GRID_CTAS} - 148:"


def _last_wave_code(bound: Any, **config: object) -> str:
    return bound.to_code(
        bound.config_spec.normalized_config(
            helion.Config(**config, cute_pdl=True, cute_pdl_release="last_wave")
        )
    )


def test_the_last_wave_release_counts_the_launch_grid(cpu_only: None) -> None:
    # The same launch count as the grid rule (148 SMs, 256-thread CTAs, 8
    # per SM, 1184 slots): two roots of 1008 CTAs each are 2016 CTAs, the
    # last 1184 of which release; 2 x 256 fit one wave and release at plain
    # entry.
    x = torch.empty(1000, 1008, dtype=torch.bfloat16)
    w = torch.empty(1008, dtype=torch.bfloat16)
    bound = cpu_bind(two_roots, (x, x.clone()))
    code = _last_wave_code(
        bound, block_sizes=[16, 64, 16, 64], num_threads=[4, 64, 4, 64]
    )
    assert _launch(code) == ("(2016,)", 256)
    assert _last_wave_guard(code) == "if pdl_cta >= 832:"
    code = _last_wave_code(
        bound, block_sizes=[64, 64, 64, 64], num_threads=[4, 64, 4, 64]
    )
    assert _launch(code) == ("(512,)", 256)
    assert _last_wave_guard(code) is None
    # A persistent launch is ``_NUM_SM * num_sm_multiplier`` CTAs: one wave
    # at a multiplier the occupancy covers (plain entry), guarded past it
    # (16 x 148 = 2368 CTAs, the last 1184 release).
    bound = cpu_bind(scale_rows, (x, w))
    pointwise = {"block_sizes": [16, 64], "num_threads": [4, 64]}
    code = _last_wave_code(bound, **pointwise, pid_type="persistent_blocked")
    assert _launch(code) == ("(_NUM_SM,)", 256)
    assert _last_wave_guard(code) is None
    code = _last_wave_code(
        bound, **pointwise, pid_type="persistent_blocked", num_sm_multiplier=16
    )
    assert _launch(code) == ("(_NUM_SM * 16,)", 256)
    assert _last_wave_guard(code) == "if pdl_cta >= 1184:"
    # An unknown SM count (CPU targets) has no capacity to guard against:
    # plain entry, like ``auto``.
    spec = bound.config_spec
    with patch.object(spec, "num_sm", 1):
        code = _last_wave_code(
            bound, **pointwise, pid_type="persistent_blocked", num_sm_multiplier=16
        )
    assert _last_wave_guard(code) is None


_PAD = "pdl_spread_pad = cute.arch.alloc_smem(cutlass.Uint8, {}, alignment=128)"
_KEEP = "_helion_pdl_spread_keep(pdl_spread_pad.toint())"
_KEEP_IMPORT = (
    "from helion._compiler.cute._pdl_spread_runtime import "
    "keep_smem_live as _helion_pdl_spread_keep"
)


def _without_spread_pad(code: str) -> str:
    """``code`` without the pad of ``cute_pdl_spread`` and its import."""
    module = ast.parse(code)
    module.body = [
        node
        for node in module.body
        if not (
            isinstance(node, ast.ImportFrom)
            and node.module == "helion._compiler.cute._pdl_spread_runtime"
        )
    ]
    kernel = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
    )
    kernel.body = [
        statement
        for statement in kernel.body
        if "pdl_spread_pad" not in ast.unparse(statement)
    ]
    return ast.unparse(module)


def test_the_spread_pad_sizes_the_kernel_to_one_wave() -> None:
    from helion._compiler.cute.pdl_release import DEFAULT_SMEM_PER_SM
    from helion._compiler.cute.pdl_release import SMEM_RESERVED_PER_CTA
    from helion._compiler.cute.pdl_release import spread_pad_bytes

    # 128 CTAs on 148 SMs run one per SM: the pad raises a 25600-byte body to
    # the smallest footprint at which two CTAs, each with the system's
    # reserved slice, no longer fit an SM while one still does.
    pad = spread_pad_bytes(128, 148, 25600, 25600)
    assert pad is not None
    footprint = 25600 + pad
    assert footprint == 115713
    assert 2 * (footprint + SMEM_RESERVED_PER_CTA) > DEFAULT_SMEM_PER_SM
    assert footprint + SMEM_RESERVED_PER_CTA <= DEFAULT_SMEM_PER_SM
    # Two per SM (296 CTAs): three no longer fit, two still do.
    pad = spread_pad_bytes(296, 148, 0, 0)
    assert pad is not None
    assert 3 * (pad + SMEM_RESERVED_PER_CTA) > DEFAULT_SMEM_PER_SM
    assert 2 * (pad + SMEM_RESERVED_PER_CTA) <= DEFAULT_SMEM_PER_SM
    # A body the compiler may keep anywhere between 25600 and 65536 bytes of:
    # at one CTA per SM the pad tops up the least it keeps, so the kernel
    # reaches the footprint whatever is dropped (more costs no CTA up to the
    # per-block maximum, which the most must stay within); at two per SM so
    # large a pad would leave room for one CTA when everything is kept, and
    # it tops up the most instead.
    assert spread_pad_bytes(128, 148, 25600, 65536) == 115713 - 25600
    assert spread_pad_bytes(128, 148, 0, 131072) is None
    assert spread_pad_bytes(296, 148, 0, 25600) == 76801 - 25600
    # A body whose own allocation already holds the CTAs to that density
    # needs no pad (the 164 KB output kernel of the linear attention
    # forward), nor does a kernel dense enough that the footprint drops
    # below what it allocates.
    assert spread_pad_bytes(128, 148, 167936, 167936) is None
    assert spread_pad_bytes(148 * 16, 148, 16384, 16384) is None
    # No grid, no SMs, no ordered bounds, or a footprint past the per-block
    # maximum: no pad.
    assert spread_pad_bytes(0, 148, 0, 0) is None
    assert spread_pad_bytes(128, 0, 0, 0) is None
    assert spread_pad_bytes(128, 148, 1024, 0) is None
    assert spread_pad_bytes(128, 148, 0, 0, max_smem_per_block=65536) is None
    assert spread_pad_bytes(128, 148, 0, 0, smem_per_sm=2000) is None
    # Every resident CTA keeps one 1 KB unit of slack beyond its footprint
    # (rounded up to the 128-byte allocation unit), so the alignment padding
    # of the body's allocations or a helper's own allocation cannot cost a
    # resident CTA: 14 per SM still fit with that slack on a 228 KiB SM, 15
    # do not, and the pad is declined there rather than sized to the edge.
    from helion._compiler.cute.pdl_release import SMEM_ALLOCATION_UNIT
    from helion._compiler.cute.pdl_release import SPREAD_SLACK_PER_CTA

    for cap in range(1, 15):
        pad = spread_pad_bytes(148 * cap, 148, 0, 0)
        assert pad is not None, cap
        allocated = -(-pad // SMEM_ALLOCATION_UNIT) * SMEM_ALLOCATION_UNIT
        per_cta = allocated + SMEM_RESERVED_PER_CTA
        assert (cap + 1) * per_cta > DEFAULT_SMEM_PER_SM
        assert cap * (per_cta + SPREAD_SLACK_PER_CTA) <= DEFAULT_SMEM_PER_SM
    assert spread_pad_bytes(148 * 15, 148, 0, 0) is None
    assert spread_pad_bytes(148 * 32, 148, 0, 0) is None


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def row_max_plus_sum(x: torch.Tensor) -> torch.Tensor:
    """Two block reduces per row block (``torch.amax`` and ``torch.sum``)."""
    n, v = x.size()
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row_max = hl.full([tile_n], float("-inf"), dtype=torch.float32)
        row_sum = hl.zeros([tile_n], dtype=torch.float32)
        for tile_v in hl.tile(v):
            vals = x[tile_n, tile_v].to(torch.float32)
            row_max = torch.maximum(row_max, torch.amax(vals, dim=-1))
            row_sum = row_sum + torch.sum(vals, dim=-1)
        out[tile_n] = row_max + row_sum
    return out


def test_the_spread_pad_counts_the_reduce_buffers_of_every_lane(
    cpu_only: None,
) -> None:
    # One CTA of 256 x 4 threads over 4096 rows: the 4 threads of a row
    # combine its 1024 columns with a shared-memory reduce, and each of the
    # V unrolled row lanes (``cute_vector_widths[0]``) traces its own copy
    # of both reduces, a 5120-byte buffer each (the interleaved block form,
    # ``pre=256, group_span=1024``).
    x = torch.empty(4096, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(row_max_plus_sum, (x,))
    spec = bound.config_spec

    def render(width: int, spread: bool) -> str:
        return bound.to_code(
            spec.normalized_config(
                helion.Config(
                    block_sizes=[4096, 1024],
                    num_threads=[256, 4],
                    cute_vector_widths=[width, 1],
                    cute_pdl=True,
                    cute_pdl_spread=spread,
                )
            )
        )

    # Four lanes hold eight buffers: the pad raises their 40960 bytes to the
    # one-CTA-per-SM footprint.
    code = render(4, True)
    assert code.count("_cute_grouped_reduce_shared_two_stage(") == 2
    assert _PAD.format(115713 - 8 * 5120) in code
    # Sixteen lanes hold 32 buffers, 163840 bytes, which already keep one
    # CTA per SM: no pad.  The pad sized against the body's literal
    # allocations alone (115713 bytes) took this kernel to 279553 bytes,
    # past the 232448-byte per-block maximum, and libNVVM failed.
    assert render(16, True) == render(16, False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def two_row_sums(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two roots, each a block reduce of its rows."""
    m, n = x.size()
    out_x = torch.empty([m], dtype=torch.float32, device=x.device)
    out_y = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        out_x[tile_m] = torch.sum(x[tile_m, :].to(torch.float32), dim=-1)
    for tile_m in hl.tile(m):
        out_y[tile_m] = torch.sum(y[tile_m, :].to(torch.float32), dim=-1)
    return out_x, out_y


def test_the_spread_pad_counts_the_buffers_of_every_root(cpu_only: None) -> None:
    # 2048 CTAs of 1024 threads on 148 SMs (fourteen per SM): a 14541-byte
    # footprint.  The launch dispatches the two roots on the block index
    # (``if pid_shared < 1024``), so the DSL traces both and the pad leaves
    # room for both roots' 132-byte reduce buffers (33 fp32 slots of the
    # two-stage form over 32 warps).
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(two_row_sums, (x, x.clone()))
    spec = bound.config_spec
    base = {
        key: value
        for key, value in spec.default_config().config.items()
        if key != "cute_pdl"
    }
    code = bound.to_code(
        spec.normalized_config(
            helion.Config(**base, cute_pdl=True, cute_pdl_spread=True)
        )
    )
    assert code.count("_cute_grouped_reduce_shared_two_stage(") == 2
    assert _PAD.format(14541 - 2 * 132) in code


def test_the_spread_knob_pads_the_kernel_after_its_release(cpu_only: None) -> None:
    # 64 CTAs of 512 threads on 148 SMs: one per SM.  The body's only shared
    # memory is its column reduce's buffer (the fragment two-stage over 16
    # warps, 4 x 4 slots of partials each plus the results: 1088 bytes), so
    # the pad raises it to the 115713-byte footprint, placed right after the
    # wait and the release and kept live by the helper the module imports;
    # everything else is the knob-on code.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_static, (x,))
    spec = bound.config_spec
    on = bound.to_code(
        spec.normalized_config(helion.Config(**_COLUMN_SUM, cute_pdl=True))
    )
    spread = bound.to_code(
        spec.normalized_config(
            helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_pdl_spread=True)
        )
    )
    assert _KEEP_IMPORT in spread and _KEEP_IMPORT not in on
    statements = [ast.unparse(statement) for statement in _kernel_def(spread).body]
    index = statements.index(_WAIT)
    assert statements[index + 1 : index + 4] == [
        _RELEASE,
        _PAD.format(115713 - 1088),
        _KEEP,
    ]
    assert _without_spread_pad(spread) == ast.unparse(ast.parse(on))
    from helion._compiler.cute.pdl_release import spread_rendered

    assert spread_rendered(spread) and not spread_rendered(on)
    # The final selection ranks the padded kernel ahead of the released one.
    from helion._compiler.cute.backend import CuteBackend

    cfg = spec.normalized_config(
        helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_pdl_spread=True)
    )
    assert CuteBackend.finalist_preference(cfg, lambda: spread) == 0
    assert (
        CuteBackend.finalist_preference(
            spec.normalized_config(helion.Config(**_COLUMN_SUM, cute_pdl=True)),
            lambda: on,
        )
        == 1
    )
    # Past one wave the pad follows the ``last_wave`` guard: 15 SMs hold 64
    # CTAs at five per SM, so six must not fit.
    with patch.object(spec, "num_sm", 15):
        code = bound.to_code(cfg)
        statements = [ast.unparse(statement) for statement in _kernel_def(code).body]
        index = statements.index(_WAIT)
        assert _last_wave_guard(code) == "if pdl_cta >= 4:"
        assert statements[index + 3 : index + 5] == [
            _PAD.format(37889 - 1088),
            _KEEP,
        ]
        assert spread_rendered(code)
    # An unknown SM count (CPU targets) or a device whose shared memory
    # cannot hold the footprint leaves the body alone.
    with patch.object(spec, "num_sm", 1):
        assert bound.to_code(cfg) == on
    with patch("helion._compiler.cute.passes.pdl._smem_per_sm", return_value=2000):
        assert bound.to_code(cfg) == on
    # Nor does a block maximum below the footprint (a modelled 99 KiB part):
    # the pad reads the maximum the per-block check enforces.
    with patch_target_facts(smem_capacity_bytes=101376):
        assert bound.to_code(cfg) == on


def test_the_spread_pad_follows_the_launch_grid(cpu_only: None) -> None:
    # 1008 CTAs of 256 threads on 148 SMs: seven per SM, so the footprint is
    # the smallest at which eight no longer fit.
    x = torch.empty(1000, 1008, dtype=torch.bfloat16)
    w = torch.empty(1008, dtype=torch.bfloat16)
    pointwise = {"block_sizes": [16, 64], "num_threads": [4, 64]}
    bound = cpu_bind(scale_rows, (x, w))
    spec = bound.config_spec
    code = bound.to_code(
        spec.normalized_config(
            helion.Config(**pointwise, cute_pdl=True, cute_pdl_spread=True)
        )
    )
    assert _launch(code) == ("(1008,)", 256)
    assert _PAD.format(28161) in code and _KEEP in code
    # A grid the host sizes at runtime gets no pad: its density is unknown.
    bound = cpu_bind(col_reduce_sum_dynamic, (x,))
    spec = bound.config_spec
    on = bound.to_code(
        spec.normalized_config(helion.Config(**_COLUMN_SUM, cute_pdl=True))
    )
    spread = bound.to_code(
        spec.normalized_config(
            helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_pdl_spread=True)
        )
    )
    assert spread == on


def test_a_padded_grid_is_resident_within_its_registers_and_barriers() -> None:
    # The pad admits ``ceil(CTAs / SMs)`` CTAs per SM by shared memory.  The
    # launch proves that many resident where the SM's 65536 registers hold
    # them at 256 a thread, the most a thread can own (eight warps), and its
    # block barriers hold them at the sixteen a CTA can name.
    # CUDA's occupancy model: 64 barriers where an SM holds 32 CTAs, the 24
    # of the parts that hold 24; nothing for a part it does not list.
    for capability, barriers in (
        ((9, 0), 64),
        ((10, 0), 64),
        ((10, 3), 64),
        ((11, 1), 64),
        ((10, 1), 24),
        ((11, 0), 24),
        ((12, 0), 24),
        ((8, 9), 0),
        ((13, 0), 0),
        (None, 0),
    ):
        assert block_barriers_per_sm(capability) == barriers, capability
    # 64 barriers: four CTAs per SM, within eight warps.
    assert padded_grid_is_resident(352, 152, 32, 64)  # three one-warp CTAs
    assert padded_grid_is_resident(1008, 252, 32, 64)  # four
    assert not padded_grid_is_resident(1008, 251, 32, 64)  # five: 80 barriers
    assert padded_grid_is_resident(1008, 252, 64, 64)  # four of two warps
    assert not padded_grid_is_resident(1008, 252, 96, 64)  # four of three
    assert padded_grid_is_resident(1008, 504, 128, 64)  # two of four warps
    # The registers alone: eight warps, counted in whole warps per CTA.
    assert padded_grid_is_resident(1008, 126, 32, 128)  # eight one-warp CTAs
    assert not padded_grid_is_resident(1008, 125, 32, 128)  # nine
    assert padded_grid_is_resident(148, 148, 225, 64)
    assert not padded_grid_is_resident(148, 148, 257, 64)
    # 24 barriers hold one CTA that names sixteen; none are none.
    assert padded_grid_is_resident(148, 148, 32, 24)
    assert not padded_grid_is_resident(149, 148, 32, 24)
    assert not padded_grid_is_resident(148, 148, 32, 0)
    # No grid, no SM count, no launch shape: nothing is proved.
    assert not padded_grid_is_resident(0, 148, 32, 64)
    assert not padded_grid_is_resident(352, 0, 32, 64)
    assert not padded_grid_is_resident(352, 152, 0, 64)


def test_the_padded_grid_proof_reads_the_launch_of_the_kernel() -> None:
    # What the pass asks of the kernel before the bound: a static grid and a
    # launch block, no cluster launch, and nothing that may hold tensor
    # memory, whose pool the bound does not count (the tcgen05 entry-wait
    # path, a lowering with an occupancy of its own, a matmul lowered
    # through tcgen05, a wrapper plan).

    def proved(
        ctas: int | None = 352,
        capability: tuple[int, int] | None = (10, 3),
        wrapper_plans: tuple[object, ...] = (),
        **state: object,
    ) -> bool:
        lanes = {"launch_block": (8, 4, 1), "simt_cluster_n": 1, "grid_cluster_n": 1}
        tcgen05 = {
            "pdl_entry_wait": False,
            "min_blocks_per_mp": None,
            "matmul_fx_nodes": set(),
        }
        for key, value in state.items():
            (lanes if key in lanes else tcgen05)[key] = value
        fn = SimpleNamespace(
            codegen=None,
            cute_state=SimpleNamespace(
                lanes=SimpleNamespace(**lanes), tcgen05=SimpleNamespace(**tcgen05)
            ),
        )
        env = SimpleNamespace(
            config_spec=SimpleNamespace(num_sm=152, target_device_capability=capability)
        )
        plans = SimpleNamespace(wrapper_plans=list(wrapper_plans))
        with (
            patch.object(pdl, "pdl_launch_ctas", return_value=ctas),
            patch.object(pdl, "cute_codegen_state", return_value=plans),
            patch.object(pdl.CompileEnvironment, "current", return_value=env),
        ):
            return pdl._padded_grid_is_resident(cast("Any", fn))

    assert proved()
    assert not proved(ctas=None)
    assert not proved(launch_block=None)
    assert not proved(launch_block=(128, 4, 1))
    assert not proved(simt_cluster_n=2)
    assert not proved(grid_cluster_n=2)
    assert not proved(pdl_entry_wait=True)
    assert not proved(min_blocks_per_mp=1)
    assert not proved(matmul_fx_nodes={object()})
    assert not proved(wrapper_plans=({"use_pdl": True},))
    # Three CTAs that name sixteen barriers each need 48: a 24-barrier part
    # and a part the occupancy model does not list keep the estimate.
    assert not proved(capability=(12, 0))
    assert not proved(capability=None)


def _statements(*sources: str) -> list[ast.stmt]:
    return [ast.parse(source).body[0] for source in sources]


_GUARD_INDEX = (
    "pdl_cta = cutlass.Int32(cute.arch.block_idx()[0]) + "
    "cutlass.Int32(cute.arch.grid_dim()[0]) * cutlass.Int32(cute.arch.block_idx()[1])"
)
_GUARD = f"if pdl_cta >= 48:\n    {_RELEASE}\nelse:\n    pass"


def test_only_the_rendered_guard_gives_way_to_the_release() -> None:
    # The rewrite takes the two statements ``last_wave`` renders and nothing
    # that resembles them: a kernel's own statements keep the user's names,
    # so an assignment to ``pdl_cta_flag`` and an ``if`` behind the wait are
    # the kernel's code (``none`` and ``exit`` leave them right there).
    def rewritten(*sources: str) -> tuple[int, list[str]]:
        body = _statements(*sources)
        removed = pdl._release_at_entry(body)
        return removed, [ast.unparse(statement) for statement in body]

    tail = "out[0] = x[0]"
    # Right behind the wait, and leading the body ahead of a late wait.
    assert rewritten(_WAIT, _GUARD_INDEX, _GUARD, tail) == (1, [_WAIT, _RELEASE, tail])
    late = _GUARD.replace("pdl_cta", "pdl_cta_1")
    assert rewritten(
        _GUARD_INDEX.replace("pdl_cta", "pdl_cta_1"), late, "acc = 0", _WAIT, tail
    ) == (1, [_RELEASE, "acc = 0", _WAIT, tail])
    assert last_wave_guard(_statements(_GUARD_INDEX, _GUARD)) is not None
    # Look-alikes stay as they are, in either position.
    for index, guard in (
        ("pdl_cta_flag = n > 4", "if pdl_cta_flag:\n    out[0] = 1"),
        (
            "pdl_cta_flag = n > 4",
            "if pdl_cta_flag >= 4:\n    out[0] = 1\nelse:\n    pass",
        ),
        (_GUARD_INDEX, f"if pdl_cta >= 48:\n    {_RELEASE}"),
        (_GUARD_INDEX, f"if pdl_cta >= 48:\n    {_RELEASE}\nelse:\n    out[0] = 1"),
        (_GUARD_INDEX, f"if pdl_cta > 48:\n    {_RELEASE}\nelse:\n    pass"),
        (_GUARD_INDEX, f"if other >= 48:\n    {_RELEASE}\nelse:\n    pass"),
        (
            _GUARD_INDEX,
            f"if pdl_cta >= 48:\n    {_RELEASE}\n    out[0] = 1\nelse:\n    pass",
        ),
        ("cta = 0", _GUARD.replace("pdl_cta", "cta")),
    ):
        assert last_wave_guard(_statements(index, guard)) is None, guard
        for sources in (
            (_WAIT, index, guard, tail),
            (index, guard, "acc = 0", _WAIT, tail),
        ):
            expected = [ast.unparse(statement) for statement in _statements(*sources)]
            assert rewritten(*sources) == (0, expected), guard
    assert last_wave_guard(_statements(_GUARD_INDEX)) is None
    assert rewritten(_WAIT, tail) == (0, [_WAIT, tail])


def test_a_padded_grid_the_launch_proves_resident_releases_at_entry(
    cpu_only: None,
) -> None:
    # 1008 CTAs on 336 SMs under ``cute_min_blocks_per_mp`` 2.  The release
    # placement reads the hint as the kernel's occupancy (672 slots) and
    # guards the last wave.  The hint is a floor on what ptxas leaves room
    # for; the pad sets the density, three CTAs per SM, and three one-warp
    # CTAs are resident whatever their code.  The padded kernel therefore
    # has no last wave: behind the guard its first 336 CTAs would release
    # only at their exit and hold the dependents back to the kernel's end.
    x = torch.empty(1000, 1008, dtype=torch.bfloat16)
    w = torch.empty(1008, dtype=torch.bfloat16)
    bound = cpu_bind(scale_rows, (x, w))
    spec = bound.config_spec
    assert spec.target_device_capability == (10, 0)  # 64 barriers per SM

    def code(threads: list[int], num_sm: int = 336, **config: object) -> str:
        normalized = spec.normalized_config(
            helion.Config(
                block_sizes=[16, 64], num_threads=threads, cute_pdl=True, **config
            )
        )
        with patch.object(spec, "num_sm", num_sm):
            return bound.to_code(normalized)

    def release(text: str) -> list[str]:
        statements = [ast.unparse(statement) for statement in _kernel_def(text).body]
        index = statements.index(_WAIT)
        return statements[index + 1 : index + 4]

    hinted = {"cute_min_blocks_per_mp": 2}
    unpadded = code([1, 32], **hinted)
    assert _launch(unpadded) == ("(1008,)", 32)
    assert _last_wave_guard(unpadded) == "if pdl_cta >= 336:"
    padded = code([1, 32], **hinted, cute_pdl_spread=True)
    assert release(padded) == [_RELEASE, _PAD.format(57345), _KEEP]
    assert "pdl_cta" not in padded
    # The code ``entry`` names, and what the guard's explicit name renders
    # on a grid without a last wave.
    for placement in ("entry", "last_wave"):
        assert padded == code(
            [1, 32], **hinted, cute_pdl_spread=True, cute_pdl_release=placement
        )
    # A hint at or above the pad's density, or none, already rendered it.
    for hint in (0, 3):
        assert release(
            code([1, 32], cute_min_blocks_per_mp=hint, cute_pdl_spread=True)
        ) == [_RELEASE, _PAD.format(57345), _KEEP]
    # ``none`` and ``exit`` release nowhere early and keep their placement.
    for placement in ("none", "exit"):
        late = code([1, 32], **hinted, cute_pdl_spread=True, cute_pdl_release=placement)
        assert release(late)[:2] == [_PAD.format(57345), _KEEP]
    # Past the bounds the guard stays, ahead of the pad: five one-warp CTAs
    # per SM name up to 80 barriers of 64, four two-warp ones are eight
    # warps and four of four warps sixteen.  On a part with 24 barriers
    # three CTAs are past them as well.
    for threads, num_sm, hint, capability, guard in (
        ([1, 32], 252, 3, (10, 0), None),
        ([1, 32], 251, 4, (10, 0), "if pdl_cta >= 4:"),
        ([2, 32], 252, 3, (10, 0), None),
        ([2, 64], 252, 3, (10, 0), "if pdl_cta >= 252:"),
        ([2, 64], 504, 1, (10, 0), None),
        ([1, 32], 336, 2, (10, 1), "if pdl_cta >= 336:"),
    ):
        with patch.object(spec, "target_device_capability", capability):
            text = code(
                threads, num_sm, cute_min_blocks_per_mp=hint, cute_pdl_spread=True
            )
        assert _last_wave_guard(text) == guard, (threads, num_sm, capability)
        assert _KEEP in text
        assert (release(text)[0] == _RELEASE) is (guard is None)


def test_a_padded_grid_behind_a_late_wait_releases_at_entry(cpu_only: None) -> None:
    # Behind its fill kernel the accumulator's kernel waits late and its
    # release leads the body.  256 CTAs of four warps on 148 SMs are two per
    # SM: at ``cute_min_blocks_per_mp`` 1 the release is guarded, and the
    # pad proves the grid resident, so the leading guard gives way too.  The
    # wait stays where it was, the pad behind it.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(atomic_column_sum, (x,))
    spec = bound.config_spec

    def body(**config: object) -> list[str]:
        text = bound.to_code(
            spec.normalized_config(
                helion.Config(
                    block_sizes=[64, 64],
                    num_threads=[2, 64],
                    cute_pdl=True,
                    cute_min_blocks_per_mp=1,
                    **config,
                )
            )
        )
        assert _launch(text) == ("(256,)", 128)
        return [ast.unparse(statement) for statement in _kernel_def(text).body]

    guarded = body()
    assert guarded[0].startswith("pdl_cta = ")
    assert guarded[1].startswith("if pdl_cta >= 108:")
    wait = guarded.index(_WAIT)
    assert wait > 2
    padded = body(cute_pdl_spread=True)
    assert padded[0] == _RELEASE
    assert padded.count(_RELEASE) == 1 and not any("pdl_cta" in s for s in padded)
    assert padded.index(_WAIT) == wait - 1
    assert padded[wait : wait + 2] == [_PAD.format(76801), _KEEP]
    # The statements between the release and the wait are the guarded
    # kernel's, and so is everything behind the pad.
    assert padded[1 : wait - 1] == guarded[2:wait]
    assert padded[wait + 2 :] == guarded[wait + 1 :]


def test_the_spread_knob_rides_on_cute_pdl(cpu_only: None) -> None:
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(col_reduce_sum_static, (x,))
    spec = bound.config_spec
    assert "cute_pdl_spread" not in spec.default_config().config
    plain = bound.to_code(spec.normalized_config(helion.Config(**_COLUMN_SUM)))
    # Knob off: the default is dropped, a set value stays (inert, so a flat
    # configuration round-trips) and the code is the knob-off code.
    off = spec.normalized_config(
        helion.Config(**_COLUMN_SUM, cute_pdl=False, cute_pdl_spread=False)
    )
    assert "cute_pdl_spread" not in off.config
    assert bound.to_code(off) == plain
    off_spread = spec.normalized_config(
        helion.Config(**_COLUMN_SUM, cute_pdl=False, cute_pdl_spread=True)
    )
    assert off_spread.config["cute_pdl_spread"] is True
    assert bound.to_code(off_spread) == plain
    with pytest.raises(exc.InvalidConfig, match="cute_pdl_spread must be a boolean"):
        spec.normalized_config(
            helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_pdl_spread="yes")
        )
    # Searched with the knob where ``griddepcontrol`` exists, and kept by the
    # flat round trip the search canonicalizes every seed through.
    assert spec._flat_fields()["cute_pdl_spread"].search_choices == (False, True)
    from helion.autotuner.config_generation import ConfigGeneration

    generation = ConfigGeneration(spec)
    for value in (False, True):
        config = spec.normalized_config(
            helion.Config(**_COLUMN_SUM, cute_pdl=True, cute_pdl_spread=value)
        )
        round_trip = generation.unflatten(generation.flatten(config))
        assert round_trip.config.get("cute_pdl_spread", False) is value
        assert bound.to_code(round_trip) == bound.to_code(config)
    with patch.object(spec, "target_device_capability", (8, 0)):
        assert spec._flat_fields()["cute_pdl_spread"].search_choices == (False,)


# GPU semantics of ``cute_pdl`` (programmatic dependent launch).
#
# A programmatic dependent launch starts as soon as the kernel ahead of it in
# the stream releases its dependents (``griddepcontrol.launch_dependents``), so
# a producer that releases them at entry and writes late exposes every read a
# dependent issues ahead of its ``griddepcontrol.wait``.  Such a producer (a
# Triton kernel) runs ahead of the knob-on kernels here, which must match the
# knob-off kernels bit for bit, in the stream and inside a CUDA graph, where
# the launch attribute becomes a programmatic edge.  A control that launches
# the knob-on module without its wait has to read stale data: that proves the
# producer really overlaps the launch and the wait is load-bearing.  The
# controls run inside a CUDA graph (``_stale_graph_runs``), and so do the
# zero-stale checks they back up, at the same producer delay: launched
# eagerly, the host's launch latency can let the producer finish before the
# dependent starts, and the race is then never lost.  The pure-launch chain at
# the end shows why a kernel that releases its dependents at entry has to stay
# an ordinary launch (the materialized-fission producer, which
# ``_stage_config`` keeps away from the knob).  The release placements
# (``cute_pdl_release``) are told apart by a dependent that does not wait: it
# reaches the kernel's input while the kernel still reads it only when the
# kernel released at entry.


_COLUMN = {
    "block_sizes": [1024, 16],
    "num_threads": [128, 4],
    "cute_vector_widths": [1, 4],
    "cute_lane_layouts": ["strided", "blocked"],
    "cute_vloop_sink": True,
    "cute_lane_unroll": 8,
}


def _build(
    kernel: helion.Kernel, x: torch.Tensor, **config: object
) -> tuple[helion.runtime.kernel.BoundKernel, Callable[..., torch.Tensor], str]:
    bound = kernel.bind((x,))
    normalized = bound.config_spec.normalized_config(helion.Config(**config))
    return bound, bound.compile_config(normalized), bound.to_code(normalized)


def _stale_runs(
    fn: Callable[..., torch.Tensor],
    x: torch.Tensor,
    sources: list[torch.Tensor],
    references: list[torch.Tensor],
    iterations: int,
    *,
    delay: int = 64,
) -> int:
    """Runs producer -> ``fn`` back to back and counts runs whose output
    differs (bitwise) from the reference of the source just produced.

    ``delay`` is the producer's spin count ahead of every store.  The
    zero-stale assertions hold at any delay; a positive control (a
    programmatic launch without the wait) uses ``_stale_graph_runs``."""
    stale = torch.zeros((), dtype=torch.int64, device=DEVICE)
    for i in range(iterations):
        j = i & 1
        _produce(sources[j], x, delay=delay)
        stale += (fn(x) != references[j]).any()
    torch.cuda.synchronize()
    return int(stale)


def _stale_graph_runs(
    fn: Callable[..., torch.Tensor],
    x: torch.Tensor,
    sources: list[torch.Tensor],
    references: list[torch.Tensor],
    replays: int,
    *,
    delay: int = _CONTROL_DELAY,
) -> int:
    """``_stale_runs`` inside one CUDA graph: producer -> ``fn`` for each
    source, captured once and replayed ``replays`` times; counts the outputs
    that differ (bitwise) from their references.  The graph starts ``fn``
    behind its producer with no host launch in between, so a programmatic
    launch without its wait loses the race whatever the host's launch
    latency is.  ``delay`` defaults to the controls' ``CONTROL_DELAY``."""

    def chain() -> list[torch.Tensor]:
        outputs = []
        for source in sources:
            _produce(source, x, delay=delay)
            outputs.append(fn(x))
        return outputs

    replay = _make_cudagraph_replay(chain)
    stale = torch.zeros((), dtype=torch.int64, device=DEVICE)
    for _ in range(replays):
        for out, reference in zip(replay(), references, strict=True):
            stale += (out != reference).any()
    torch.cuda.synchronize()
    return int(stale)


@pytest.mark.cuda
@skipIfNotCUDA()
@onlyBackends(["cute"])
@skipIfCudaCapabilityLessThan((9, 0), reason="PDL needs sm90")
class TestCutePdl(TestCase):
    def test_explicit_api_chain_eager_and_graph_replay(self) -> None:
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def entry_release(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            hl.pdl_launch_dependents()
            hl.pdl_wait()
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def exit_release(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            hl.pdl_wait()
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            hl.pdl_launch_dependents()
            return out

        x = torch.empty(1 << 18, dtype=torch.float32, device=DEVICE)
        sources = [torch.full_like(x, value) for value in (3, 17)]
        references = [source + 1 for source in sources]
        bound, entry, code = _build(
            entry_release, x, block_sizes=[256], num_threads=128
        )
        _bound, finish, _code = _build(
            exit_release,
            x,
            block_sizes=[256],
            num_threads=128,
            cute_pdl=True,
            cute_pdl_release="entry",
        )
        self.assertEqual(
            _stale_runs(entry, x, sources, references, 8, delay=_CONTROL_DELAY), 0
        )
        self.assertEqual(_stale_graph_runs(entry, x, sources, references, 4), 0)
        standalone_code = bound.to_code(
            helion.Config(block_sizes=[256], num_threads=128),
            options=helion.OutputCodeOptions(allow_helion_deps=False),
        )
        self.assertIn("use_pdl=True", standalone_code)
        standalone = PyCodeCache.load(standalone_code).entry_release
        self.assertEqual(
            _stale_runs(standalone, x, sources, references, 8, delay=_CONTROL_DELAY),
            0,
        )
        self.assertEqual(_stale_graph_runs(standalone, x, sources, references, 4), 0)
        # The same programmatic launch without its wait must see stale input:
        # this proves the delayed producer exercises the dependency edge.
        control = _attribute_only_control(bound, code)
        self.assertGreater(_stale_graph_runs(control, x, sources, references, 4), 0)
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            _produce(sources[0], x, delay=_CONTROL_DELAY)
            finish(standalone(x))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _produce(sources[0], x, delay=_CONTROL_DELAY)
            out = finish(standalone(x))
        for value in (5, 29, -11):
            sources[0].fill_(value)
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, torch.full_like(out, value + 2)))

    def test_knob_on_matches_knob_off_behind_a_producer_that_releases_at_entry(
        self,
    ) -> None:
        iterations = 100
        # The max kernel writes into ``torch.empty``: nothing sits between
        # the producer and the reduction, so a missing wait reads stale
        # data (the control proves it).  The sum zero-fills its output first;
        # that fill node is what the knob's launch overlaps.
        for kernel, shape, control in (
            (col_reduce_max_dynamic, (2000, 1008), True),
            (col_reduce_sum_static, (1024, 1024), False),
        ):
            x = torch.empty(*shape, dtype=torch.bfloat16, device=DEVICE)
            sources = [
                torch.randn(*shape, dtype=torch.bfloat16, device=DEVICE),
                torch.randn(*shape, dtype=torch.bfloat16, device=DEVICE) * 7,
            ]
            bound, off, off_code = _build(kernel, x, **_COLUMN)
            self.assertNotIn(_WAIT, off_code)
            self.assertNotIn(_ATTRIBUTE, off_code)
            references = []
            for source in sources:
                _produce(source, x)
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(x, source))
                references.append(off(x).clone())
            self.assertEqual(_stale_runs(off, x, sources, references, iterations), 0)
            # The knob with each placement of its own release: ``entry``
            # lets the next kernel (here the producer of the next source)
            # launch while this one runs; every placement must still read
            # the source just produced.
            for release in (
                {},
                {"cute_pdl_release": "none"},
                {"cute_pdl_release": "exit"},
                {"cute_pdl_release": "entry"},
                {"cute_pdl_release": "last_wave"},
                {"cute_pdl_spread": True},
            ):
                _bound, on, on_code = _build(
                    kernel, x, **_COLUMN, cute_pdl=True, **release
                )
                self.assertEqual(on_code.count(_WAIT), 1)
                self.assertEqual(on_code.count(_ATTRIBUTE), 1)
                self.assertEqual(
                    on_code.count(_RELEASE),
                    int(release.get("cute_pdl_release", "entry") != "none"),
                )
                # ``cute_pdl_spread`` pads the static grid's kernel to one
                # wave's density (one CTA of 512 threads per SM at 64 CTAs);
                # the pad is a live allocation the kernel never reads.
                self.assertEqual(
                    on_code.count("_helion_pdl_spread_keep(pdl_spread_pad.toint())"),
                    int(bool(release.get("cute_pdl_spread")) and not control),
                )
                self.assertEqual(_stale_runs(on, x, sources, references, iterations), 0)
                # Producer -> kernel -> producer -> kernel in one graph, where the
                # launch attribute becomes a programmatic edge: the conditions of
                # the control below.
                self.assertEqual(
                    _stale_graph_runs(on, x, sources, references, iterations // 4), 0
                )
            _bound, on, on_code = _build(kernel, x, **_COLUMN, cute_pdl=True)
            if control:
                attribute_only = _attribute_only_control(bound, on_code)
                self.assertGreater(
                    _stale_graph_runs(
                        attribute_only, x, sources, references, iterations // 2
                    ),
                    0,
                )

    def test_only_the_entry_release_lets_a_dependent_run_during_the_kernel(
        self,
    ) -> None:
        # One CTA sums 2^18 rows of zeros serially (hundreds of microseconds)
        # leaving room for a dependent kernel. A dependent launched behind
        # it with ``launch_pdl`` and no wait of its own writes ones over the
        # last rows the moment it is released: at ``entry`` that is while the
        # sum still has those rows ahead of it, so the sum reads them (the
        # output is no longer zero); released after the body (``exit``) or
        # at grid completion (``none``) the sum has finished reading first.
        rows, cols, tail = 1 << 18, 16, 4096
        x = torch.zeros(rows, cols, dtype=torch.bfloat16, device=DEVICE)
        bound = col_reduce_sum_static.bind((x,))
        iterations = 8

        def dirty_runs(placement: str) -> int:
            config = bound.config_spec.normalized_config(
                helion.Config(**_COLUMN, cute_pdl=True, cute_pdl_release=placement)
            )
            code = bound.to_code(config)
            self.assertEqual(code.count(_RELEASE), int(placement != "none"))
            fn = bound.compile_config(config)

            def run() -> torch.Tensor:
                x.zero_()
                out = fn(x)
                _tk()._poison_tail_without_wait[(tail * cols // _BLOCK,)](
                    x.view(-1),
                    (rows - tail) * cols,
                    rows * cols,
                    BLOCK=_BLOCK,
                    launch_pdl=True,
                )
                return out

            # Even warm eager calls can be separated by CPU scheduling long
            # enough for the reduction to finish before the dependent launches.
            # Capture both launches so the GPU observes the release ordering
            # without an intervening host launch gap.
            replay = _make_cudagraph_replay(run)
            return sum(int(bool((replay() != 0).any())) for _ in range(iterations))

        self.assertEqual(dirty_runs("none"), 0)
        self.assertEqual(dirty_runs("exit"), 0)
        self.assertEqual(dirty_runs("entry"), iterations)
        # One CTA is one wave: ``last_wave`` is the entry release.
        self.assertEqual(dirty_runs("last_wave"), iterations)

    def test_graph_replay_sees_the_fill_before_the_kernel(self) -> None:
        x = torch.randn(1024, 1024, dtype=torch.bfloat16, device=DEVICE)
        bound = col_reduce_sum_static.bind((x,))
        config = bound.config_spec.normalized_config(
            helion.Config(**_COLUMN, cute_pdl=True)
        )
        fn = bound.compile_config(config)
        # ``col_reduce_sum`` zero-fills its output in a kernel that precedes
        # the reduction inside the captured graph; the reduction's launch
        # overlaps that fill and its wait orders the two.
        replay = _make_cudagraph_replay(lambda: fn(x))
        expected = x.float().sum(0).to(torch.bfloat16)
        for _ in range(3):
            torch.testing.assert_close(replay(), expected, atol=2e-2, rtol=2e-2)

    def test_a_kernel_that_releases_its_dependents_at_entry_must_be_an_ordinary_launch(
        self,
    ) -> None:
        # Producer (releases at entry, writes x late) -> middle kernel ->
        # copy of x launched as a dependent with no wait of its own, the
        # shape of the tcgen05 consumer's ordinary-operand loads ahead of
        # its wait.
        n = 512 * 1024
        x = torch.empty(n, dtype=torch.bfloat16, device=DEVICE)
        flag = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        sources = [
            torch.randn(n, dtype=torch.bfloat16, device=DEVICE),
            torch.randn(n, dtype=torch.bfloat16, device=DEVICE),
        ]
        iterations = 50

        def stale_runs(*, middle_is_dependent: bool, release_first: bool) -> int:
            # The middle kernel and the copy behind each producer, in one graph.
            def middle_then_copy(x: torch.Tensor) -> torch.Tensor:
                _tk()._middle[(_PRODUCER_GRID,)](
                    flag, RELEASE_FIRST=release_first, launch_pdl=middle_is_dependent
                )
                out = torch.empty_like(x)
                _tk()._copy_without_wait[(n // _BLOCK,)](
                    x, out, n, BLOCK=_BLOCK, launch_pdl=True
                )
                return out

            return _stale_graph_runs(
                middle_then_copy, x, sources, sources, iterations // 2, delay=256
            )

        # The fission producer's shape: an ordinary launch that releases at
        # entry.  It starts after the producer completes, so its dependents
        # cannot start earlier either.
        self.assertEqual(stale_runs(middle_is_dependent=False, release_first=True), 0)
        # The shape ``cute_pdl`` gave it before ``_stage_config`` kept the
        # knob away: launched as a dependent it starts while the producer
        # still runs, releases at once, and the copy reads x unwritten.
        self.assertGreater(stale_runs(middle_is_dependent=True, release_first=True), 0)
        # A dependent launch that waits before it releases is safe.
        self.assertEqual(stale_runs(middle_is_dependent=True, release_first=False), 0)

    def test_a_release_ahead_of_the_wait_keeps_the_kernels_behind_it_ordered(
        self,
    ) -> None:
        # ``launch`` releases the dependents ahead of the kernel's own wait.
        # Producer (releases at entry, writes x late) -> middle kernel under
        # ``launch`` -> reader of x launched as a dependent: the reader may
        # start while the producer still runs, and its own wait, which waits
        # for the middle kernel and so for the producer, orders its loads.
        # A copy of x launched behind the middle kernel without a wait of its
        # own reads x unwritten: the middle kernel did release before its
        # wait.
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        n = 1 << 18
        x = torch.empty(n, dtype=torch.float32, device=DEVICE)
        y = torch.zeros(1 << 14, dtype=torch.float32, device=DEVICE)
        sources = [torch.full_like(x, value) for value in (3, 17)]
        references = [source + 1 for source in sources]
        config = {"block_sizes": [256], "num_threads": 128, "cute_pdl": True}
        _bound, middle, middle_code = _build(
            add_one, y, **config, cute_pdl_release="launch"
        )
        self.assertTrue(_releases_ahead_of_the_wait(middle_code))
        _bound, reader, _code = _build(add_one, x, **config)

        def middle_then_reader(x: torch.Tensor) -> torch.Tensor:
            middle(y)
            return reader(x)

        self.assertEqual(
            _stale_runs(
                middle_then_reader, x, sources, references, 8, delay=_CONTROL_DELAY
            ),
            0,
        )
        self.assertEqual(
            _stale_graph_runs(middle_then_reader, x, sources, references, 4), 0
        )

        def middle_then_copy(x: torch.Tensor) -> torch.Tensor:
            middle(y)
            out = torch.empty_like(x)
            _tk()._copy_without_wait[(n // _BLOCK,)](
                x, out, n, BLOCK=_BLOCK, launch_pdl=True
            )
            return out

        self.assertGreater(
            _stale_graph_runs(middle_then_copy, x, sources, sources, 4), 0
        )

    def test_flat_two_cta_per_sm_pdl_waits_before_tmem_alloc_orders_bmm(
        self,
    ) -> None:
        # tcgen05 TMEM exists on SM10x (not SM120/SM121); 2 CTAs/SM at
        # 128x64x64 ab=4 c=2 needs >= 227 KiB per-CTA opt-in SMEM.
        props = torch.cuda.get_device_properties(DEVICE)
        if props.major != 10:
            pytest.skip("tcgen05 requires SM10x")
        if props.shared_memory_per_block_optin < 232448:
            pytest.skip("requires >= 232448 B opt-in SMEM for 2 CTAs/SM")
        num_sm = props.multi_processor_count
        if num_sm <= 16:
            pytest.skip("requires >16 SMs for partial 2-CTA/SM wave")
        # 8 tiles per batch (m=1024, bm=128, n=64, bn=64); pick batch so
        # num_sm < batch * 8 < 2 * num_sm on any SM10x GPU (B200/GB200/GB300).
        batch = max(1, (3 * num_sm // 2) // 8)
        assert num_sm < batch * 8 < 2 * num_sm
        a = torch.empty(batch, 1024, 512, dtype=torch.bfloat16, device=DEVICE)
        b = torch.ones(batch, 64, 512, dtype=torch.bfloat16, device=DEVICE).transpose(
            1, 2
        )
        cfg = helion.Config(
            block_sizes=[128, 64, 64],
            pid_type="flat",
            tcgen05_ab_stages=4,
            tcgen05_acc_stages=1,
            cute_pdl=True,
        )
        bound = _flat_bmm.bind((a, b))
        code = bound.to_code(cfg)
        self.assertEqual(code.count(_WAIT), 1)
        self.assertLess(
            code.index(_WAIT), code.index("tcgen05_tmem_allocator.allocate(")
        )
        fn = bound.compile_config(cfg)
        control = _attribute_only_control(bound, code)
        sources = [torch.full_like(a, value) for value in (1.0, 2.0)]
        references = [
            torch.full(
                (batch, 1024, 64), value * 512.0, dtype=torch.bfloat16, device=DEVICE
            )
            for value in (1.0, 2.0)
        ]
        # Moved wait orders reads behind a late-writing releasing producer in a
        # CUDA graph; stripping the wait exposes stale reads.
        self.assertEqual(
            _stale_graph_runs(lambda x: fn(x, b), a, sources, references, 4), 0
        )
        self.assertGreater(
            _stale_graph_runs(lambda x: control(x, b), a, sources, references, 4), 0
        )

    def test_direct_multicast_clc_matches_and_orders_behind_producer(self) -> None:
        props = torch.cuda.get_device_properties(DEVICE)
        if props.major != 10:
            pytest.skip("tcgen05 CLC requires SM10x")

        gen = torch.Generator(device=DEVICE).manual_seed(0)
        a_rand = torch.randn(
            1000, 512, dtype=torch.bfloat16, device=DEVICE, generator=gen
        ) / (512**0.5)
        b_rand = torch.randn(
            2048, 512, dtype=torch.bfloat16, device=DEVICE, generator=gen
        ).t()
        ref_rand = torch.mm(a_rand, b_rand)
        a = torch.empty_like(a_rand)
        b_ones = torch.ones_like(b_rand)
        out = torch.empty(1000, 2048, dtype=torch.bfloat16, device=DEVICE)

        # Verify non-uniform tile mapping on 2x1 and 2x2 fallback-cluster CLC.
        for cluster_n, fallback in ((1, False), (2, True)):
            kw: dict[str, object] = {
                "block_sizes": [256, 128, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": cluster_n,
                "tcgen05_persistence_model": "clc_persistent",
                "tcgen05_strategy": "role_local_with_scheduler",
                "tcgen05_warp_spec_scheduler_warps": 1,
                "tcgen05_ab_stages": 4,
                "tcgen05_acc_stages": 2,
                "tcgen05_c_stages": 2,
                "cute_pdl": True,
            }
            if fallback:
                kw["tcgen05_fallback_cluster"] = True
            bound = helion.kernel(
                _plain_mm_into.fn,
                static_shapes=True,
                backend="cute",
                autotune_effort="none",
            ).bind((a_rand, b_rand, out))
            cfg = bound.config_spec.normalized_config(helion.Config(**kw))
            code = bound.to_code(cfg)
            self.assertIn("cutlass.pipeline.PipelineClcFetchAsync.create(", code)
            self.assertIn("multicast=True)", code)
            self.assertNotIn("_cute_store_shared_remote_x4", code)
            fn = bound.compile_config(cfg)
            out.zero_()
            fn(a_rand, b_rand, out)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                out.float(), ref_rand.float(), atol=5e-2, rtol=2e-2
            )

            if fallback:
                sources = [torch.full_like(a, value) for value in (1.0, 2.0)]
                references = [
                    torch.full(
                        (1000, 2048), value * 512.0, dtype=torch.bfloat16, device=DEVICE
                    )
                    for value in (1.0, 2.0)
                ]

                def run_into(
                    x: torch.Tensor, f: Callable[..., object] = fn
                ) -> torch.Tensor:
                    dst = torch.empty_like(out)
                    f(x, b_ones, dst)
                    return dst

                self.assertEqual(
                    _stale_graph_runs(run_into, a, sources, references, 4), 0
                )
                # Negative control: strip TMA's wait (the first occurrence,
                # keeping the scheduler warp's wait so CLC queries remain valid)
                # and confirm the CUDA graph exposes stale reads.
                control_fn = _attribute_only_control(
                    bound, code, expected_waits=3, strip_count=1
                )
                self.assertGreater(
                    _stale_graph_runs(
                        lambda x, cf=control_fn: run_into(x, cf),
                        a,
                        sources,
                        references,
                        4,
                    ),
                    0,
                )
