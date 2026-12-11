"""The key a Metal launch finds its plan under: from one pass over the
arguments (``metal_jit._launch_facts``), and from the walks of the arguments
that the pass stands in for (``_MetalKernel._plan_key``,
``buffer_overlap.lane_arg_relations`` and what derives from them).  The pass
over MPS buffers PyTorch's allocator owns runs natively in ``test_metal.py``
(``TestMetalWarmCall``)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from helion import exc
from helion._compiler.metal import metal_jit
from helion._testing import pairwise
from helion._testing import skipUnlessBackends
from helion._testing.metal import LAUNCH_KEY_BY_VALUE
from helion._testing.metal import LAUNCH_KEY_DIMS
from helion._testing.metal import flagged_launch_kernel
from helion._testing.metal import launch_key_cases
from helion._testing.metal import walked_launch_key

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

_NO_FLAGS = dict.fromkeys(
    ("relations", "atomic", "overlaps", "visible_max", "tiles", "spans"), False
)


# Each flag adds the facts of one kind to the key and the pass derives each
# kind its own way, so every flag pairs with every other: all pairs of the
# seven flags in 8 rows, not the 128 of the product.
@pytest.mark.parametrize(
    "relations,atomic,overlaps,visible_max,tiles,spans,keys_runs",
    pairwise(
        relations=(False, True),
        atomic=(False, True),
        overlaps=(False, True),
        visible_max=(False, True),
        tiles=(False, True),
        spans=(False, True),
        keys_runs=(False, True),
    ),
)
def test_one_pass_key_matches_the_walks(
    relations: bool,
    atomic: bool,
    overlaps: bool,
    visible_max: bool,
    tiles: bool,
    spans: bool,
    keys_runs: bool,
) -> None:
    kernel = flagged_launch_kernel(
        relations=relations,
        atomic=atomic,
        overlaps=overlaps,
        visible_max=visible_max,
        tiles=tiles,
        spans=spans,
    )
    cases = launch_key_cases("cpu")
    cases["meta"] = (
        torch.empty(8, device=torch.device("meta")),
        *cases["distinct"][1:],
    )
    for name, args in cases.items():
        key = kernel._launch_key(
            LAUNCH_KEY_DIMS, args, LAUNCH_KEY_BY_VALUE, keys_runs=keys_runs
        )
        assert key == walked_launch_key(kernel, args, keys_runs=keys_runs), name


def test_pass_covers_plain_tensors_and_leaves_the_rest_to_the_walks() -> None:
    cases = launch_key_cases("cpu")
    facts = metal_jit._launch_facts
    by_value = LAUNCH_KEY_BY_VALUE
    # Storage-relative facts need no owner: tensors on any device.
    assert facts(cases["distinct"], by_value, owned=False) == (
        [
            (torch.float32, 1, True),
            (torch.float32, 2, True),
            (torch.float32, 1, False),
            float,
            (int, 3),
        ],
        (),
    )
    assert facts(cases["overlapping views"], by_value, owned=False)[1] == ((0, 1),)
    assert facts(cases["disjoint views"], by_value, owned=False)[1] == ((0, 1, 2),)
    # A tensor subclass such as a fake tensor, and a storage without an
    # address, take the walks.
    with FakeTensorMode():
        fake = torch.empty(8)
    assert facts((fake, torch.empty(8)), (), owned=False) is None
    assert (
        facts((torch.empty(8, device=torch.device("meta")),), (), owned=False) is None
    )
    # So do overlap relations over host memory, where two storages can
    # address one allocation (``buffer_overlap._span``).
    assert facts(cases["distinct"], by_value, owned=True) is None


class _Recorder:
    """A plan's kernel function: records each dispatch."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def __call__(self, *args: object, **kwargs: object) -> None:
        self.calls.append((args, kwargs))


def test_launch_rechecks_a_new_grid_and_dispatches_its_arguments() -> None:
    kernel = flagged_launch_kernel(**_NO_FLAGS)
    dims = LAUNCH_KEY_DIMS
    x, out = torch.empty(8), torch.empty(8)
    recorder = _Recorder()
    fresh = torch.empty(8), torch.empty(8)
    with patch.object(kernel, "_plan", return_value=(recorder, (0, 1, 3), "")) as plan:
        kernel.launch((4,), dims, (x, out, "baked", 2.0, 5), (3,))
        kernel.launch((4,), dims, (*fresh, "baked", 1.0, 5), (3,))
        kernel.launch((2, 3), (32, 4, 1), (x, out, "baked", 2.0, 5), (3,))
        with pytest.raises(exc.BackendUnsupported, match="threadgroups along x"):
            kernel.launch((2**31,), dims, (x, out, "baked", 2.0, 5), (3,))
    # Fresh tensors and a new scalar value keep the plan; new block dims make
    # another.
    assert plan.call_count == 2
    assert [kwargs for _, kwargs in recorder.calls] == [
        {"threads": (256, 1, 1), "group_size": dims},
        {"threads": (256, 1, 1), "group_size": dims},
        {"threads": (64, 12, 1), "group_size": (32, 4, 1)},
    ]
    # Only the dispatched positions reach the kernel function.
    assert recorder.calls[1][0] == (*fresh, 1.0)
    every = _Recorder()
    with patch.object(kernel, "_plan", return_value=(every, (0, 1), "")):
        kernel.launch((1,), (16, 1, 1), (x, out), ())
    assert every.calls[0][0] == (x, out)


def test_launch_reads_byte_ranges_only_for_a_key_that_holds_them() -> None:
    """Views of one storage key their sharing; their overlaps only where the
    shader depends on them (``_overlaps_matter``) or on relations."""
    buf = torch.empty(16)
    args = (buf[:12], buf[4:], torch.empty(8), 2.0, 3)
    plain = flagged_launch_kernel(**_NO_FLAGS)
    overlapping = flagged_launch_kernel(**{**_NO_FLAGS, "overlaps": True})
    by_value = LAUNCH_KEY_BY_VALUE
    with patch.object(metal_jit, "_overlapping", side_effect=AssertionError):
        key = plain._launch_key(LAUNCH_KEY_DIMS, args, by_value, keys_runs=False)
    assert key[-2:] == (((0, 1),), ())
    key = overlapping._launch_key(LAUNCH_KEY_DIMS, args, by_value, keys_runs=False)
    assert key[-2:] == (((0, 1),), ((0, 1),))
