"""The config of a kernel whose top-level loops launch in turn (``loop_launches.py``).

``cute_loop_configs`` lists one config a loop, each a config of the kernel that holds that
loop alone.  It is the only key of such a config: the others are knobs of the launch that
the loops share without it.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import logging
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from ... import exc
from ...autotuner.config_fragment import EnumFragment
from ...exc import InvalidConfig

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ...autotuner.config_fragment import ConfigSpecFragment
    from ...autotuner.config_fragment import FragmentFingerprint
    from ...autotuner.config_spec import ConfigSpec
    from ...runtime.config import Config
    from ...runtime.kernel import BoundKernel

log: logging.Logger = logging.getLogger(__name__)

CONFIGS_KEY = "cute_loop_configs"


@dataclasses.dataclass
class LoopLaunches:
    """The loops of a kernel as bound kernels (``ConfigSpec.cute_loop_launches``)."""

    loops: list[BoundKernel[Any]]
    # What each runs with as a kernel of its own that is not tuned.
    defaults: list[dict[str, object]]
    # Whether the kernel runs with these where it is not tuned.
    starts_apart: bool = True
    # Whether they have so little to compute that a launch more counts.
    few_elements: bool = False
    # Whether each of them is known to compile (``compiled_defaults``), and whether one was
    # refused and has the reference config in its place.
    compile: bool = False
    refused: bool = False


def loop_launches_of(config_spec: ConfigSpec) -> LoopLaunches | None:
    return cast("LoopLaunches | None", config_spec.cute_loop_launches)


def enter_loop_configs(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Before the generic normalization: normalize the config of every loop."""
    given = config.get(CONFIGS_KEY)
    if given is None:
        config.pop(CONFIGS_KEY, None)
        return
    state = loop_launches_of(config_spec)
    if state is None:
        raise InvalidConfig(f"{CONFIGS_KEY}: the loops of this kernel share a launch")
    if not isinstance(given, (list, tuple)) or len(given) != len(state.loops):
        raise InvalidConfig(
            f"{CONFIGS_KEY} must list {len(state.loops)} configs, one a loop"
        )
    others = sorted(config.keys() - {CONFIGS_KEY})
    if others and not fix_invalid:
        raise InvalidConfig(
            f"{CONFIGS_KEY} stands alone: {', '.join(others)} belong to one launch for all "
            "loops, or to the config of a loop"
        )
    configs = [
        _normalized(loop, item, fix_invalid=fix_invalid)
        for loop, item in zip(state.loops, cast("Sequence[object]", given), strict=True)
    ]
    config.clear()
    config[CONFIGS_KEY] = configs


def one_launch_config(config_spec: ConfigSpec) -> Config | None:
    """What the kernel starts from where its loops share a launch, or None where the
    defaults of the loops fit no common block."""
    config = config_spec.default_config()
    return None if CONFIGS_KEY in config.config else config


def separate_config(config_spec: ConfigSpec) -> Config | None:
    """Each loop with its default, where the loops can launch in turn."""
    state = loop_launches_of(config_spec)
    if state is None:
        return None
    return config_spec.normalized_config({CONFIGS_KEY: state.defaults})


def compiled_defaults(state: LoopLaunches) -> list[dict[str, object]]:
    """The defaults of the loops, where a loop whose default is refused has the reference
    config of its search instead, as a kernel of its own would
    (``BoundKernel._set_implicit_config``)."""
    if not state.compile:
        with outside_the_kernel():
            for index, loop in enumerate(state.loops):
                config = loop._unsearched_default_config()
                if not _compiles(loop, config):
                    config = loop.config_spec.autotune_reference_config()
                    state.refused = True
                state.defaults[index] = dict(config.config)
        state.compile = True
    return state.defaults


def _compiles(loop: BoundKernel[Any], config: Config) -> bool:
    facts = loop.env.codegen_facts()
    try:
        loop.to_code(config)
    except exc.Base as error:
        log.debug("%s refuses its default: %s", loop.kernel.name, error)
        return False
    finally:
        loop.env.restore_codegen_facts(facts)
    return True


def runs_over_all_axes(written: BoundKernel[Any], tiled: BoundKernel[Any]) -> bool:
    """Whether a loop of several runs, and is tuned, over tiles of all axes (``tiled``): if
    the kernel that holds it alone as it is ``written`` starts so."""
    from .autotune.pointwise_cost import starts_over_all_axes

    default = tiled._unsearched_default_config()
    return starts_over_all_axes(written, tiled, default.config) and _compiles(
        tiled, default
    )


def unsearched_loop_default(bound: BoundKernel[Any]) -> Config | None:
    """What the kernel runs with untuned, where that is a launch for each loop."""
    from .autotune.pointwise_cost import starts_over_all_axes

    spec = bound.config_spec
    state = loop_launches_of(spec)
    if state is None or not state.starts_apart:
        return None
    if len(state.loops) == 1:
        (loop,), (default,) = state.loops, state.defaults
        if not state.refused and not starts_over_all_axes(bound, loop, default):
            return None
        compiled_defaults(state)
        if state.refused:
            # The loop as it is written has a default of its own.
            return None
    compiled_defaults(state)
    return separate_config(spec)


def _normalized(
    loop: BoundKernel[Any], config: object, *, fix_invalid: bool
) -> dict[str, object]:
    if not isinstance(config, dict):
        raise InvalidConfig(f"{CONFIGS_KEY} must hold dicts, got {config!r}")
    values = copy.deepcopy(config)
    with outside_the_kernel():
        loop.config_spec.normalize(values, _fix_invalid=fix_invalid)
    return values


@contextlib.contextmanager
def outside_the_kernel() -> Iterator[None]:
    """Without the kernel's compile environment, which is active where its defaults and
    seeds are built: a loop is a kernel of its own."""
    from ..compile_environment import CompileEnvironment

    if not CompileEnvironment.has_current():
        yield
        return
    with CompileEnvironment.current().suspend(owned=False):
        yield


@dataclasses.dataclass
class _LaunchesFragment(EnumFragment):
    """One launch for all loops, or a launch for each of them with its default."""

    def fingerprint(self) -> FragmentFingerprint:
        """The same for all shapes of a kernel, whose loops have other defaults: they are
        no part of what makes the flat configs of two bindings interchangeable, as the
        other defaults of the compiler are none."""
        (_together, apart) = self.choices
        return ("loops", len(cast("list[object]", apart)))

    def random(self) -> object:
        """One launch: the other values of a random config say nothing of the loops'
        own, which are a seed of every search."""
        return self.default()


def loop_config_fields(config_spec: ConfigSpec) -> dict[str, ConfigSpecFragment]:
    """The choice between one launch for all loops and a launch for each of them with its
    default.  The configs of the loops are not searched here (``LoopSearch``)."""
    state = loop_launches_of(config_spec)
    if state is None:
        return {}
    return {CONFIGS_KEY: _LaunchesFragment((None, copy.deepcopy(state.defaults)))}
