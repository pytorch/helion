from __future__ import annotations

from contextlib import nullcontext
import inspect
import os
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._utils import triton_is_available
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("cached_arch", [None, "sm_90a"])
@pytest.mark.parametrize("body_fails", [False, True])
def test_offline_target_preserves_sdk_architecture_without_probing(
    monkeypatch, cached_arch: str | None, body_fails: bool
) -> None:
    from cutlass._mlir import ir
    from cutlass.base_dsl.env_manager import EnvironmentVarManager
    from cutlass.cutlass_dsl import CuTeDSL

    dsl = CuTeDSL._get_dsl()
    environment = dsl.envar
    monkeypatch.setitem(vars(environment), "_arch", cached_arch)
    before = vars(environment).copy()
    descriptor = inspect.getattr_static(EnvironmentVarManager, "arch")
    expected = (
        pytest.raises(RuntimeError, match="context exit")
        if body_fails
        else nullcontext()
    )
    with (
        ir.Context(),
        ir.Location.unknown(),
        patch(
            "cutlass.base_dsl.env_manager.detect_gpu_arch",
            side_effect=AssertionError("device probe forbidden"),
        ) as probe,
    ):
        module = ir.Module.create()
        # CuTe 4.8 resolves the lazy architecture when hashing. Only compare
        # keys outside cpu_target when an architecture was already cached;
        # the uncached case must preserve None without triggering that probe.
        original_key = (
            dsl.get_module_hash(module, "offline_target_probe")
            if cached_arch is not None
            else None
        )
        with expected, cpu_target(forbid_native=False):
            assert environment.arch == "sm_100a"
            assert vars(environment)["_arch"] == "sm_100a"
            target_key = dsl.get_module_hash(module, "offline_target_probe")
            if original_key is not None:
                assert target_key != original_key
            with cpu_target(forbid_native=False):
                assert environment.arch == "sm_100a"
                assert dsl.get_module_hash(module, "offline_target_probe") == target_key
            assert environment.arch == "sm_100a"
            if body_fails:
                raise RuntimeError("context exit")
        if original_key is not None:
            assert dsl.get_module_hash(module, "offline_target_probe") == original_key
        probe.assert_not_called()
    assert vars(environment) == before
    assert inspect.getattr_static(EnvironmentVarManager, "arch") is descriptor


def test_a_process_without_a_visible_device_asks_no_driver() -> None:
    """With ``CUDA_VISIBLE_DEVICES`` empty no device can tell the SDK its
    architecture, which the SDK would ask the CUDA driver for on first use.
    The suite names one through ``CUTE_DSL_ARCH`` before the SDK is imported
    (test/conftest.py): the SDK's settings have it, as have settings a test
    builds, and neither asks the driver.

    The lanes scripts/run_tests.py runs without a GPU are such processes.
    CI's CPU lane leaves the variable unset, so this test is skipped there."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        pytest.skip('CUDA_VISIBLE_DEVICES is not "": this process may see a device')
    from cutlass.base_dsl.env_manager import EnvironmentVarManager
    from cutlass.cutlass_dsl import CuTeDSL

    named = os.environ.get("CUTE_DSL_ARCH")
    assert named
    with patch(
        "cutlass.base_dsl.env_manager.detect_gpu_arch",
        side_effect=AssertionError("device probe forbidden"),
    ) as probe:
        assert CuTeDSL._get_dsl().envar.arch == named
        assert EnvironmentVarManager("CUTE_DSL").arch == named
    probe.assert_not_called()


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("body_fails", [False, True])
def test_cpu_metadata_fixture_preserves_entry_state_and_threads(
    initialized: bool, body_fails: bool
) -> None:
    threads = torch.get_num_threads()
    with patch.object(torch.cuda, "is_initialized", return_value=initialized):
        try:
            with cuda_metadata_trace():
                assert torch.get_num_threads() == 1
                assert torch.cuda.is_initialized() is initialized
                with pytest.raises(AssertionError, match="GPU forbidden"):
                    torch.cuda._lazy_init()
                if body_fails:
                    raise RuntimeError("held body failure")
        except RuntimeError as error:
            assert body_fails and str(error) == "held body failure"
        else:
            assert not body_fails
        assert torch.get_num_threads() == threads
        assert torch.cuda.is_initialized() is initialized


def test_cpu_metadata_fixture_rejects_a_new_initialization() -> None:
    threads = torch.get_num_threads()
    state = [False]
    with (
        patch.object(torch.cuda, "is_initialized", side_effect=lambda: state[0]),
        pytest.raises(AssertionError),
        cuda_metadata_trace(),
    ):
        state[0] = True
    assert torch.get_num_threads() == threads


def _keep_above_a_tenth(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.where(x[tile] > 0.1, x[tile], 0.0)
    return out


def _keep_above_zero(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.where(x[tile] > 0, x[tile], 0.0)
    return out


def _store_a_comparison(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = (x[tile] == 1).to(x.dtype)
    return out


def _branch_on_a_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if x[tile].sum() > 0:
            out[tile] = x[tile] * 2.0
        else:
            out[tile] = x[tile]
    return out


def _branch_on_a_sum_above_a_tenth(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if x[tile].sum() > 0.1:
            out[tile] = x[tile] * 2.0
        else:
            out[tile] = x[tile]
    return out


def _branch_on_a_sum_above_an_argument(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if x[tile].sum() > p:
            out[tile] = x[tile] * 2.0
        else:
            out[tile] = x[tile]
    return out


def _select_by_a_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.where(x[tile].sum() > 0, x[tile], 0.0)
    return out


def _branch_on_a_maximum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if x[tile].amax() >= 1:
            out[tile] = x[tile] * 2.0
        else:
            out[tile] = x[tile]
    return out


def _loop_while_a_sum_is_positive(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        value = x[tile]
        while value.sum() > 0:
            value = value - 1.0
        out[tile] = value
    return out


def _remainder_by_a_number(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] % 0.3
    return out


def _fmod_by_a_number(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.fmod(x[tile], 0.3)
    return out


# A kernel, its scalar arguments, and the number that its code holds rounded
# to the tensor's dtype (None: it holds no such number).
_OPERATIONS_WITH_A_NUMBER = (
    (_keep_above_a_tenth, (), 0.1),
    (_keep_above_zero, (), None),
    (_store_a_comparison, (), None),
    (_branch_on_a_sum, (), None),
    (_branch_on_a_sum_above_a_tenth, (), 0.1),
    (_branch_on_a_sum_above_an_argument, (0.5,), None),
    (_select_by_a_sum, (), None),
    (_branch_on_a_maximum, (), None),
    (_loop_while_a_sum_is_positive, (), None),
    (_remainder_by_a_number, (), 0.3),
    (_fmod_by_a_number, (), 0.3),
)


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cpu_metadata_fixture_binds_a_16_bit_tensor_beside_a_number(
    backend: str, dtype: torch.dtype
) -> None:
    # A lowering rounds a Python number beside a float16 or bfloat16 tensor
    # on the host, ``torch.tensor(number, dtype=dtype).item()``, on the
    # kernel's device: Inductor's ``promote_constants`` for a comparison,
    # Helion's ``create_fp16_to_fp32_fallback_lowering`` for a remainder and
    # ``torch.fmod``.  For this trace's CUDA device, which the process does
    # not initialize, the item was an unbacked symbol (``zuf0``) and the
    # kernel did not bind: an elementwise comparison, one of a tile's sum or
    # maximum, as a value, a branch's condition and a loop's; a remainder
    # and ``torch.fmod``.  A float argument in the number's place is no such
    # number, and bound.
    if backend == "triton" and not triton_is_available():
        pytest.skip("Triton is not installed")
    x = torch.linspace(0.5, 9.0, 64).to(dtype)
    for fn, scalars, number in _OPERATIONS_WITH_A_NUMBER:
        kernel = helion.kernel(
            fn, backend=backend, static_shapes=True, autotune_effort="none"
        )
        with cpu_target(), cuda_metadata_trace():
            bound = cpu_bind(kernel, (x, *scalars))
            code = bound.to_code(bound.config_spec.default_config())
        assert "zuf" not in code, (fn.__name__, code)
        if number is not None:
            rounded = repr(torch.tensor(number, dtype=dtype).item())
            assert rounded in code, (fn.__name__, rounded, code)
