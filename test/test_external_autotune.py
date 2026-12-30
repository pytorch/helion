"""Tests for the external autotuner API (helion.autotuner.external.autotune).

These tests use pure PyTorch -- no Helion DSL, no Triton, no CuTeDSL.
They verify that the search algorithms work correctly with user-defined
tunables and plain Python compile/baseline functions.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion.autotuner import EnumFragment
from helion.autotuner import IntegerFragment
from helion.autotuner import PowerOfTwoFragment
from helion.autotuner.external import UserConfigSpec
from helion.autotuner.external import autotune
from helion.autotuner.external import create_user_config_spec
from helion.exc import InvalidConfig

if TYPE_CHECKING:
    from helion.runtime.config import Config


def _scaled_add_compile(config: Config):
    scale = config["scale"]
    return lambda a, b: a * scale + b


@onlyBackends(["triton", "cute"])
class TestExternalAutotune(TestCase):
    def test_basic_autotune(self):
        a = torch.randn(1024, device=DEVICE)
        b = torch.randn(1024, device=DEVICE)

        best = autotune(
            tunables={
                "scale": IntegerFragment(1, 4, 2),
                "tile": PowerOfTwoFragment(32, 256, 64),
            },
            compile_fn=_scaled_add_compile,
            baseline_fn=lambda a, b: a * 2 + b,
            args=(a, b),
            algorithm="RandomSearch",
            count=5,
        )

        assert "scale" in best
        assert "tile" in best
        assert isinstance(best["scale"], int)
        assert isinstance(best["tile"], int)

    def test_config_only_has_user_keys(self):
        a = torch.randn(256, device=DEVICE)
        b = torch.randn(256, device=DEVICE)

        best = autotune(
            tunables={
                "tile": PowerOfTwoFragment(32, 256, 64),
                "unroll": IntegerFragment(1, 4, 2),
            },
            compile_fn=lambda config: operator.add,
            baseline_fn=operator.add,
            args=(a, b),
            algorithm="RandomSearch",
            count=3,
        )

        config_keys = set(best.config.keys())
        assert config_keys == {"tile", "unroll"}, (
            f"Config should only have user keys, got {config_keys}"
        )

    @pytest.mark.slow
    def test_a_callable_is_tuned_in_a_program_with_torch_distributed(self):
        # The search compiled a config ahead of its launch there, through a
        # ``_launcher`` that the callable does not take, and found none.
        a = torch.randn(256, device=DEVICE)
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
        self.addCleanup(dist.destroy_process_group)
        best = autotune(
            tunables={"tile": PowerOfTwoFragment(32, 256, 64)},
            compile_fn=lambda config: operator.neg,
            baseline_fn=operator.neg,
            args=(a,),
            algorithm="RandomSearch",
            count=2,
        )
        assert set(best.config) == {"tile"}

    def test_user_config_spec_flatten_with_acf_keeps_user_key_layout(self):
        spec = create_user_config_spec(
            {
                "tile": PowerOfTwoFragment(32, 256, 64),
                "unroll": IntegerFragment(1, 4, 2),
            }
        )
        config_gen = spec.create_config_generation(
            advanced_controls_files=["/tmp/helion-test.acf"]
        )
        self.assertEqual(
            spec.structural_fingerprint(),
            spec.structural_fingerprint(
                advanced_controls_files=["/tmp/helion-test.acf"]
            ),
        )

        config = spec.flat_config(
            lambda fragment: fragment.default(),
            advanced_controls_files=["/tmp/helion-test.acf"],
        )
        flat = config_gen.flatten(config)
        roundtripped = config_gen.unflatten(flat)

        self.assertEqual(len(flat), len(config_gen.flat_spec))
        self.assertEqual(set(roundtripped.config), {"tile", "unroll"})
        self.assertNotIn("advanced_controls_file", roundtripped.config)

    def test_pattern_search(self):
        a = torch.randn(512, device=DEVICE)
        b = torch.randn(512, device=DEVICE)

        best = autotune(
            tunables={
                "block": PowerOfTwoFragment(32, 256, 64),
                "unroll": IntegerFragment(1, 4, 1),
            },
            compile_fn=lambda config: operator.add,
            baseline_fn=operator.add,
            args=(a, b),
            algorithm="PatternSearch",
            max_generations=2,
            initial_population=5,
            # Cap the search wall clock; the assertions only need a result.
            autotune_budget_seconds=30,
        )

        assert "block" in best
        assert "unroll" in best

    @pytest.mark.slow
    def test_pattern_search_past_a_default_the_overrides_rule_out(self):
        # (a real search with the real timers: the CPU form of it is
        # test_best_available's TestDefaultTheOverridesRuleOut)
        # ``autotune_config_overrides`` names a value the default's other
        # fields do not go with: the spec accepts rows=True only beside a
        # pool, as a backend refuses a knob without the one it needs, and the
        # default has none. The default is no candidate then, and the search
        # runs over the configs the spec accepts instead of ending in
        # InvalidConfig before its first candidate.
        a = torch.randn(512, device=DEVICE)
        b = torch.randn(512, device=DEVICE)

        def normalize(spec, config, **kwargs):
            values = config if isinstance(config, dict) else config.config
            if values.get("rows") and values.get("pool") == "none":
                raise InvalidConfig("rows=True needs a pool")

        with patch.object(UserConfigSpec, "normalize", normalize):
            best = autotune(
                tunables={
                    "rows": EnumFragment((False, True)),
                    "pool": EnumFragment(("none", "small", "large", "shared")),
                    "unroll": IntegerFragment(1, 4, 1),
                },
                compile_fn=lambda config: operator.add,
                baseline_fn=operator.add,
                args=(a, b),
                algorithm="PatternSearch",
                max_generations=2,
                # (a sample is refused one time in four; the seed fixes
                # which of the nine are)
                initial_population=9,
                autotune_random_seed=20261128,
                autotune_config_overrides={"rows": True},
                # Cap the search wall clock; the assertions only need a result.
                autotune_budget_seconds=30,
            )

        assert best["rows"] is True
        assert best["pool"] != "none"

    def test_invalid_algorithm_raises(self):
        a = torch.randn(64, device=DEVICE)

        with self.assertRaisesRegex(ValueError, "Unknown algorithm"):
            autotune(
                tunables={"x": IntegerFragment(1, 4, 2)},
                compile_fn=lambda config: lambda a: a,
                baseline_fn=lambda a: a,
                args=(a,),
                algorithm="DoesNotExist",
            )

    def test_unknown_search_kwarg_raises(self):
        a = torch.randn(64, device=DEVICE)

        with self.assertRaisesRegex(ValueError, "Unknown search kwargs"):
            autotune(
                tunables={"x": IntegerFragment(1, 4, 2)},
                compile_fn=lambda config: lambda a: a,
                baseline_fn=lambda a: a,
                args=(a,),
                algorithm="PatternSearch",
                max_generation=2,
            )

    def test_no_baseline_fn(self):
        a = torch.randn(256, device=DEVICE)
        b = torch.randn(256, device=DEVICE)

        best = autotune(
            tunables={"scale": IntegerFragment(1, 4, 2)},
            compile_fn=_scaled_add_compile,
            args=(a, b),
            algorithm="RandomSearch",
            count=3,
        )

        assert "scale" in best


if __name__ == "__main__":
    from helion._testing import main

    main()
