from __future__ import annotations

import ast
import enum
from typing import TYPE_CHECKING
import unittest
from unittest.mock import patch

import numpy as np
import pytest
import torch

import helion
from helion import _compat
from helion import exc
from helion._compiler.compile_environment import CompileEnvironment
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl
from helion.runtime.settings import Settings

if TYPE_CHECKING:
    from helion.runtime.kernel import Kernel


@helion.kernel(static_shapes=True)
def scaled_copy(x: torch.Tensor) -> torch.Tensor:
    """Registers a launch option of a Triton build with the AutoWS patches."""
    hl.register_tunable("_triton_config_maxRegAutoWS", EnumFragment(choices=(152,)))
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2.0
    return out


@onlyBackends(["triton"])
class TestTritonLaunchOptions(TestCase):
    @skipIfRefEager("codegen test")
    def test_unsupported_launch_option_is_dropped(self) -> None:
        # A ``_triton_config_<option>`` key the installed Triton rejects is left
        # out of the launch (with a warning) instead of failing the kernel.
        x = torch.randn([256], device=DEVICE)
        with patch.object(
            _compat, "_supported_launch_options", return_value=frozenset({"num_warps"})
        ):
            code, result = code_and_output(
                scaled_copy, (x,), block_sizes=[64], _triton_config_maxRegAutoWS=152
            )
        self.assertNotIn("maxRegAutoWS", code)
        torch.testing.assert_close(result, x * 2.0)

    @skipIfRefEager("codegen test")
    def test_supported_launch_option_is_emitted(self) -> None:
        x = torch.randn([256], device=DEVICE)
        with patch.object(
            _compat,
            "_supported_launch_options",
            return_value=frozenset({"num_warps", "maxRegAutoWS"}),
        ):
            code = scaled_copy.bind((x,)).to_triton_code(
                helion.Config(block_sizes=[64], _triton_config_maxRegAutoWS=152)
            )
        self.assertIn("maxRegAutoWS=152", code)

    @skipIfRefEager("codegen test")
    def test_unknown_backend_keeps_the_option(self) -> None:
        # Without a probe result the key is passed through as before.
        x = torch.randn([256], device=DEVICE)
        with patch.object(_compat, "_supported_launch_options", return_value=None):
            code = scaled_copy.bind((x,)).to_triton_code(
                helion.Config(block_sizes=[64], _triton_config_maxRegAutoWS=152)
            )
        self.assertIn("maxRegAutoWS=152", code)


def _launch_options(
    config: dict[str, object], *, has_barrier: bool = False, **settings: object
) -> tuple[list[str], set[str]]:
    """The options of a launch behind ``num_warps=4, num_stages=1``, and what the kernel
    was told of the config."""
    settings = Settings(backend="triton", **settings)
    config = {"block_sizes": [32], "num_warps": 4, "num_stages": 1} | config
    with (
        patch.object(_compat, "_supported_launch_options", return_value=_OPTIONS),
        patch.object(_compat, "_supports_maxnreg", return_value=True),
        CompileEnvironment(torch.device("cpu"), settings) as env,
    ):
        args = env.backend.launcher_keyword_args(
            helion.Config(**config), has_barrier=has_barrier
        )
        assert args[:2] == ["num_warps=4", "num_stages=1"]
        return args[2:], env.dropped_requests


_OPTIONS = frozenset(
    {
        "num_warps",
        "num_stages",
        "maxnreg",
        "maxRegAutoWS",
        "launch_cooperative_grid",
        "ptx_options",
        "num_ctas",
        "enable_fp_fusion",
    }
)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("option", "tuned", "config", "launch"),
    [
        ("num_warps", 8, {}, None),
        ("num_stages", 3, {}, None),
        # Helion holds the config's own ones to the device and to the other options.
        ("maxnreg", 128, {"maxnreg": 256}, "maxnreg=256"),
        ("num_ctas", 4, {"num_ctas": 2}, "num_ctas=2"),
        (
            "ptx_options",
            False,
            {"advanced_controls_file": "a.acf"},
            "ptx_options='--apply-controls a.acf'",
        ),
        # The programs of a barrier wait on each other: it hangs without this one.
        ("launch_cooperative_grid", False, {}, "launch_cooperative_grid=True"),
        ("enable_fp_fusion", True, {}, "enable_fp_fusion=False"),
    ],
)
def test_the_launch_takes_an_option_of_helion_once(
    option: str, tuned: object, config: dict[str, object], launch: str | None
) -> None:
    """Twice, as in ``_launcher(.., num_warps=4, num_warps=8)``, it is a SyntaxError of
    the generated module.  The kernel hears of its tunable if that is another value."""
    options = {
        "has_barrier": option == "launch_cooperative_grid",
        "fp_contraction": option != "enable_fp_fusion",
    }
    key = f"_triton_config_{option}"
    args, dropped = _launch_options(config | {key: tuned}, **options)
    assert args == ([] if launch is None else [launch])
    of_helion = launch or {"num_warps": "num_warps=4"}.get(option, "num_stages=1")
    assert dropped == {
        str(exc.ConfigRequestDropped(f"{key}={tuned!r}", f"the launch has {of_helion}"))
    }
    same = ast.literal_eval(of_helion.partition("=")[2])
    assert _launch_options(config | {key: same}, **options) == (args, set())


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_a_tunable_of_the_launch_stands_ahead_of_the_options_of_the_config() -> None:
    """The text of the launch is part of the key of the autotune cache."""
    args, dropped = _launch_options(
        {
            "_triton_config_maxRegAutoWS": 152,
            "_triton_config_launch_cooperative_grid": True,
            "maxnreg": 256,
            "num_ctas": 2,
            "advanced_controls_file": "a.acf",
        },
        fp_contraction=False,
    )
    assert args == [
        "maxRegAutoWS=152",
        "launch_cooperative_grid=True",
        "num_ctas=2",
        "maxnreg=256",
        "ptx_options='--apply-controls a.acf'",
        "enable_fp_fusion=False",
    ]
    assert not dropped


class _Stages(enum.IntEnum):
    TWO = 2


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("stages", [2, _Stages.TWO, np.int64(2)])
def test_the_launch_has_the_number_of_any_integer(stages: int) -> None:
    """Not its ``repr``: ``num_stages=np.int64(2)`` in a module without ``np``."""
    config = helion.Config(block_sizes=[32], num_warps=4, num_stages=stages)
    with CompileEnvironment(torch.device("cpu"), Settings(backend="triton")) as env:
        args = env.backend.launcher_keyword_args(config, has_barrier=False)
    assert args == ["num_warps=4", "num_stages=2"]


@helion.kernel(backend="triton", static_shapes=True)
def _waits_ahead(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_launch_pdl", EnumFragment(choices=(False,)))
    out = torch.empty_like(x)
    hl.pdl_wait()
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _hands_over_behind(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_launch_pdl", EnumFragment(choices=(False,)))
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2.0
    hl.pdl_launch_dependents()
    return out


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("renders generated Triton code")
@pytest.mark.parametrize("kernel", [_waits_ahead, _hands_over_behind])
def test_a_kernel_of_a_handoff_launches_with_pdl(kernel: Kernel[torch.Tensor]) -> None:
    """``build_launcher_args`` passes ``launch_pdl=True`` for it, not the tunable's."""
    options = frozenset({"launch_pdl"})
    with (
        cpu_render_target(capability=(9, 0), num_sm=132),
        patch.object(_compat, "_supported_launch_options", return_value=options),
    ):
        args = (torch.empty(256),)
        bound = cpu_bind(kernel, args, capability=(9, 0), num_sm=132)
        code = bound.to_code(bound.config_spec.default_config())
    # (``ast.parse`` takes a repeated keyword, the compile does not.)
    compile(code, "<kernel>", "exec")
    assert code.count("launch_pdl=") == code.count("launch_pdl=True") == 1


if __name__ == "__main__":
    unittest.main()
