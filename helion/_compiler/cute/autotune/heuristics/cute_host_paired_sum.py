"""Orthogonal host-tail choices without replacing producer schedule seeds."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic

if TYPE_CHECKING:
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class CuteHostPairedSumHeuristic(AutotunerHeuristic):
    name = "cute_host_paired_sum"
    backend = "cute"
    priority = 56

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        from ...host_partial_sums import prove_host_partial_sums
        from ...host_sums import host_sums_available

        host = device_ir.host_function
        env.config_spec.cute_host_paired_sum_available = (
            host is not None and host_sums_available(host)
        )
        env.config_spec.cute_host_partial_sum_available = host is not None and bool(
            prove_host_partial_sums(host, env).statements
        )
        # Rank/dtype and constexpr values already participate in binding.
        # Shapes, strides, gradients and pointer alignment are runtime guards.
        return frozenset()

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return (
            env.config_spec.cute_host_paired_sum_available
            or env.config_spec.cute_host_partial_sum_available
        )


def add_host_sum_seeds(env: CompileEnvironment, seeds: list[Config]) -> list[Config]:
    """Place the independent tail choices early in the real initial population.

    Keep every existing seed in its original relative order, the promoted
    default unchanged, and the population budget unchanged. The primary
    producer receives siblings; copying all seeds would crowd out other classes.
    The sum the kernel computes itself (``"epilogue"``) comes first: it takes
    a launch off the host path where the helper layouts shorten one.

    Where the primary producer is of the resident family (``cute_reduction_schedule``
    ``"resident"`` or ``"pipelined"``), the first seed of another one receives siblings
    too, behind ``seeds``, or the default config where there is none: which of the two is
    faster depends on the rows, and each needs the sum that suits it.
    """
    from ...host_partial_sums import EPILOGUE
    from ...host_sums import PAIRED_SUM_CHOICES
    from ...host_sums import PAIRED_SUM_KEY

    layouts: list[str] = []
    if env.config_spec.cute_host_partial_sum_available:
        layouts.append(EPILOGUE)
    if env.config_spec.cute_host_paired_sum_available:
        layouts.extend(PAIRED_SUM_CHOICES[1:])
    if not layouts:
        return seeds

    def siblings(seed: Config) -> list[Config]:
        return [
            Config.from_dict(deepcopy(seed.config) | {PAIRED_SUM_KEY: layout})
            for layout in layouts
        ]

    def is_resident(seed: Config) -> bool:
        return seed.config.get("cute_reduction_schedule") in ("resident", "pipelined")

    spec = env.config_spec
    spec.autotuner_heuristics.append(CuteHostPairedSumHeuristic.name)
    primary = seeds[0] if seeds else spec.default_config()
    ranked = [*seeds[:1], *siblings(primary), *seeds[1:]]
    if is_resident(primary):
        other = next((seed for seed in seeds if not is_resident(seed)), None)
        ranked += siblings(other or spec.default_config())
    return ranked
