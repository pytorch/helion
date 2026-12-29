"""Matrix products beside which a kernel does what no program of the tensor cores renders.

The search of a kernel with a product that Blackwell's tensor cores take (``tcgen05``)
has configs of these programs alone.  A program computes the product for a whole tile,
and renders with it a list of forms of what is done with the result.  A kernel that does
anything else with it, or in the same loop (it scales each row by a factor of its own,
stores the result transposed or under a mask, sets a flag for each row), was refused
under every config.

Which kernels these are is known from the refusals themselves (``BesideAProduct``): a
binding of which code generation refuses every config, one of them for such a reason, is
made again with ``PRODUCTS_HANDED_ON``.  In that one no product is a candidate of the
search of these programs (``cute_mma.analyze_cute_mma_node``), and the kernel has the
lowerings and the search of every other tile loop.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from ...exc import BackendUnsupported
from ...exc import InvalidConfig

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator

    from ...autotuner.config_generation import ConfigGeneration
    from ...runtime.config import Config
    from ...runtime.kernel import BoundKernel

#: One of the ``CompileEnvironment.bind_facts`` of such a binding.
PRODUCTS_HANDED_ON = "cute_products_handed_on"


class BesideAProduct(BackendUnsupported):
    """Refuses what a kernel does with a product, or beside it, where a program computes
    that product for a whole tile."""

    def __init__(self, detail: str) -> None:
        super().__init__("cute", detail)


def every_config_is_refused(bound: BoundKernel[Any], args: tuple[object, ...]) -> bool:
    """Whether code generation refuses ``bound``, a kernel bound to ``args``, under every
    config that it starts with (``_starting_configs``), for what stands beside a
    product."""
    spec = bound.config_spec
    if (
        not spec.tcgen05.search_enabled
        # (One plain product: the programs of that search are written for it.)
        or spec.tcgen05.warp_mma_admitted
        # (Rows of groups: the other lowerings of a tile loop take a tile at a time.)
        or spec.tcgen05.matmul_rhs_is_grouped
        or PRODUCTS_HANDED_ON in bound.env.bind_facts
        or not seeds_can_be_read(bound)
    ):
        return False
    beside = False
    configs = _starting_configs(bound)
    with bound.rendered_on_trial(args):
        while True:
            try:
                # (A refusal to make one of them ends them.)
                if (config := next(configs, None)) is None:
                    return beside
                bound.to_code(config)
            except (BackendUnsupported, InvalidConfig) as refusal:
                beside |= isinstance(refusal, BesideAProduct)
            except Exception:
                # (No refusal: whoever runs the config sees the error.)
                return False
            else:
                return False


def seeds_can_be_read(bound: BoundKernel[Any]) -> bool:
    """Whether the seeds that the user gave the search of the kernel, if it has one, can be
    read ahead of it: a sequence of another class may give them once
    (``structural_config.prepare_structural_policy``)."""
    given = bound.settings.autotune_seed_configs
    return (
        given is None
        or isinstance(given, (Mapping, list, tuple))
        or bound.settings.autotune_effort == "none"
    )


def as_it_runs_unsearched(bound: BoundKernel[Any], config: Config) -> Config:
    """``config``, a default of the compiler, as the kernel runs it without a search."""
    overrides = bound.settings.autotune_config_overrides
    return cast("Config", bound.config_spec.unsearched_config(config, overrides))


def first_of_the_search(
    bound: BoundKernel[Any], generation: ConfigGeneration
) -> Iterator[Config]:
    """What a search of the kernel starts with, ahead of the compiler's seeds: its default,
    which has the overrides that the search holds every config to, and the seeds of the
    user (``seeds_can_be_read``), as it transfers them."""
    # (Both import the compiler, which imports this module.)
    from ...autotuner.base_search import normalize_autotune_seed_configs
    from ...runtime.structural_policy import bound_structural_policy

    seeds = normalize_autotune_seed_configs(
        bound.settings,
        structural_policy=lambda: bound_structural_policy(bound, captured=True),
    )
    if (pair := generation.default_flat_config_pair()) is not None:
        yield pair[1]
    yield from _transferred(generation, seeds)


def generation_of_the_search(bound: BoundKernel[Any]) -> ConfigGeneration | None:
    """What makes the configs of a search of the kernel (None: it never searches)."""
    if bound.settings.autotune_effort == "none":
        return None
    overrides = bound.settings.autotune_config_overrides or None
    return bound.config_spec.create_config_generation(overrides=overrides)


def _transferred(
    generation: ConfigGeneration, seeds: Iterable[Config]
) -> Iterator[Config]:
    for seed in seeds:
        if (pair := generation.transfer_seed(seed)) is not None:
            yield pair[1]


def _starting_configs(bound: BoundKernel[Any]) -> Iterator[Config]:
    """The configs that the kernel has of its own or takes without a search, and those that
    a search starts with, as it transfers them, each made when it is asked for.  In the
    place of the latter, a kernel that never searches has the seeds of the compiler as they
    are: its caller may compile one by hand."""
    yield from bound.kernel.configs
    spec = bound.config_spec
    for own in (spec.default_config, spec.autotune_reference_config):
        try:
            config = own()
        except InvalidConfig:
            # (The default of a kernel whose tiles leave a reduction no thread.)
            continue
        yield as_it_runs_unsearched(bound, config)
    # (Behind the others: a search that cannot start ends them.)
    if (generation := generation_of_the_search(bound)) is None:
        yield from spec.compiler_seed_configs
    else:
        yield from first_of_the_search(bound, generation)
        yield from _transferred(generation, spec.compiler_seed_configs)
