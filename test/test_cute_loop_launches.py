"""A launch for each top-level loop of a kernel (``cute/loop_launches.py``): which kernels
are split, their configs and the joined host function, without a GPU."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import math
import operator
import re
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import host_metadata
from helion._compiler.cute.loop_launch_config import CONFIGS_KEY
from helion._compiler.cute.loop_launch_config import loop_launches_of
from helion._compiler.cute.loop_launch_config import one_launch_config
from helion._compiler.cute.loop_launches import _plans_of_the_call
from helion._compiler.cute.state import cute_env_state
from helion._testing.cute_codegen import cpu_bind_in_outer_trace
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_loop_kernels import centered_product
from helion._testing.cute_loop_kernels import doubled_product
from helion._testing.cute_loop_kernels import scaled_softmax
from helion._testing.cute_loop_kernels import two_scales
from helion._testing.cute_loop_kernels import wider_above_64
from helion._testing.registered_reduction import partitioned_copy_sum
from helion.autotuner import EnumFragment
from helion.autotuner import LFBOTreeSearch
from helion.autotuner import cache_classes
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.loop_search import LoopSearch
import helion.language as hl
from helion.runtime.kernel import OutputCodeOptions
from helion.runtime.settings import default_autotuner_fn

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


def _bind(
    kernel: helion.Kernel[Any], *args: object, **settings: object
) -> BoundKernel[Any]:
    with gb300_target(), forbid_cuda_work():
        own = helion.kernel(
            kernel.fn, settings=dataclasses.replace(kernel.settings, **settings)
        )
        return own._bind_isolated(args)


def _matrices(*shapes: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(torch.zeros(shape) for shape in shapes)


def _code(bound: BoundKernel[Any], config: object = None) -> str:
    with gb300_target(), forbid_cuda_work():
        return bound.to_code(config or bound._unsearched_default_config())


def _host_function(code: str, name: str) -> ast.FunctionDef:
    (found,) = (
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    return found


@helion.kernel(static_shapes=True)
def _softmax_alone(scaled: torch.Tensor, x: torch.Tensor) -> None:
    m, n = x.shape
    for r in hl.tile(m):
        scaled[r, :] = torch.softmax(scaled[r, :], dim=-1)


def test_a_loop_is_the_kernel_that_holds_it_alone() -> None:
    """Its parameters are the tensors that the host function allocates, then the kernel's
    own, and its code is that of a kernel written with this loop alone."""
    bound = _bind(scaled_softmax, torch.zeros(1024, 512))
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    first, second = state.loops
    assert [list(loop.kernel.signature.parameters) for loop in state.loops] == [
        ["scaled", "x"],
        ["scaled", "x"],
    ]
    alone = _bind(_softmax_alone, torch.zeros(1024, 512), torch.zeros(1024, 512))
    assert second.config_spec.default_config() == alone.config_spec.default_config()

    def body(code: str, name: str) -> str:
        # (The parameter that the kernel does not have is not annotated.)
        code = code.replace("scaled: torch.Tensor", "scaled").replace(name, "kernel")
        return ast.unparse(ast.parse(code))

    with gb300_target(), forbid_cuda_work():
        config = alone.config_spec.default_config()
        assert body(second.to_code(config), second.kernel.name) == body(
            alone.to_code(config), alone.kernel.name
        )
    assert first.kernel.fn.__code__.co_firstlineno == (
        scaled_softmax.fn.__code__.co_firstlineno + 1
    )


def test_the_host_function_allocates_once_and_calls_the_loops_in_order() -> None:
    bound = _bind(scaled_softmax, torch.zeros(1024, 512))
    code = _code(bound)
    host = _host_function(code, bound.kernel.name)
    text = ast.unparse(host)
    assert text.count("torch.empty") == 1
    calls = re.findall(r"scaled_softmax__loop_(\d)\((\w+), x, _launcher=", text)
    assert calls == [("0", "scaled"), ("1", "scaled")]
    assert isinstance(host.body[-1], ast.Return)
    assert ast.unparse(host.body[-1]) == "return scaled"
    # Every launch is one of the kernel's (``_helion_cute_kernels``).
    assert code.count("_helion_cute_launches = ") == 1


def test_a_kernel_that_returns_nothing_ends_with_its_last_loop() -> None:
    bound = _bind(two_scales, *_matrices((2048, 512), (2048, 512), (2048,)), 3.0)
    host = _host_function(_code(bound), bound.kernel.name)
    assert [ast.unparse(statement).split("(")[0] for statement in host.body[1:]] == [
        "_two_scales__loop_0.two_scales__loop_0",
        "_two_scales__loop_1.two_scales__loop_1",
    ]


@helion.kernel(static_shapes=True)
def _one_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.softmax(x[r, :], dim=-1)
    return out


@helion.kernel(static_shapes=True)
def _one_tunable(x: torch.Tensor, out: torch.Tensor) -> None:
    power = hl.register_tunable("power", EnumFragment((1, 2)))
    for i, j in hl.tile(x.shape):
        out[i, j] = x[i, j] * power
    hl.barrier()
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.softmax(out[r, :], dim=-1) * power


@helion.kernel(static_shapes=True)
def _one_block_size(x: torch.Tensor, out: torch.Tensor) -> None:
    rows = hl.register_block_size(x.size(0))
    for i in hl.tile(x.size(0), block_size=rows):
        out[i, :] = x[i, :] * 2
    hl.barrier()
    for r in hl.tile(x.size(0), block_size=rows):
        out[r, :] = torch.softmax(out[r, :], dim=-1)


@helion.kernel(static_shapes=True)
def _markers(x: torch.Tensor, out: torch.Tensor) -> None:
    hl.pdl_wait()
    for i, j in hl.tile(x.shape):
        out[i, j] = x[i, j] * 2
    for r in hl.tile(x.size(0)):
        x[r, :] = torch.softmax(x[r, :], dim=-1)
    hl.pdl_launch_dependents()


@helion.kernel(static_shapes=True)
def _two_block_sizes(x: torch.Tensor, out: torch.Tensor) -> None:
    rows, more = hl.register_block_size(x.size(0)), 2 * hl.register_block_size(16)
    for i in hl.tile(x.size(0), block_size=rows):
        out[i, :] = x[i, :] * 2
    hl.barrier()
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.softmax(out[r, :], dim=-1) * more


@helion.kernel(static_shapes=True)
def _checked_block_size(x: torch.Tensor, out: torch.Tensor) -> None:
    rows = hl.register_block_size(x.size(0))
    assert rows <= x.size(0)
    for i in hl.tile(x.size(0), block_size=rows):
        out[i, :] = x[i, :] * 2
    hl.barrier()
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.softmax(out[r, :], dim=-1)


@helion.kernel(static_shapes=True)
def _returned_block_size(x: torch.Tensor, out: torch.Tensor) -> int:
    for i in hl.tile(x.size(0)):
        out[i, :] = x[i, :] * 2
    hl.barrier()
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.softmax(out[r, :], dim=-1)
    return hl.register_block_size(x.size(0))


@helion.kernel(static_shapes=True)
def _chosen_scale(x: torch.Tensor, out: torch.Tensor, twice: hl.constexpr) -> None:
    if twice:
        scale = 2
    else:
        scale = 3
    for i, j in hl.tile(x.shape):
        out[i, j] = x[i, j] * scale
    hl.barrier()
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.softmax(out[r, :], dim=-1)


@helion.kernel(static_shapes=True)
def _taller_above_64(x: torch.Tensor, n: int) -> torch.Tensor:
    rows, columns = x.shape
    scaled = x.new_zeros((rows + (n > 64), columns))
    for i, j in hl.tile([rows, columns]):
        scaled[i, j] = x[i, j] * 2
    hl.barrier()
    for i, j in hl.tile([rows, columns]):
        scaled[i, j] = torch.exp(scaled[i, j])
    return scaled


@helion.kernel(static_shapes=True)
def _in_64_rows(x: torch.Tensor, n: int) -> torch.Tensor:
    """The number decides how long these rows are."""
    rows, columns = x.shape
    scaled = x.new_ones((rows + 64 * (n > 64)) * columns).view(64, -1)
    for i, j in hl.tile(scaled.shape):
        scaled[i, j] = scaled[i, j] * 2
    hl.barrier()
    for i, j in hl.tile(scaled.shape):
        scaled[i, j] = torch.exp(scaled[i, j])
    return scaled


# What a kernel takes beside its tensors.
_NUMBERS: dict[object, list[object]] = {
    _chosen_scale: [True],
    wider_above_64: [16],
    _taller_above_64: [16],
    _in_64_rows: [16],
}


@pytest.mark.parametrize(
    ("kernel", "settings"),
    [
        (_one_loop, {}),
        # Each loop would have a tunable, or a block size, of its own.
        (_one_tunable, {}),
        (_one_block_size, {}),
        # The host function has no config that says what these are.
        (_two_block_sizes, {}),
        (_checked_block_size, {}),
        (_returned_block_size, {}),
        # The source of a loop has the branch, and not what it chose.
        (_chosen_scale, {}),
        # The config says how large the tensor between the loops is,
        (partitioned_copy_sum, {}),
        # or a number of which the kernel's key holds the type alone.
        (wider_above_64, {}),
        (_taller_above_64, {}),
        (_in_64_rows, {}),
        # What the launches of a kernel wait for and release is the user's.
        (_markers, {}),
        # The code of a loop is that of its exact shapes.
        (scaled_softmax, {"static_shapes": False}),
        # Overrides name the knobs of one launch.
        (scaled_softmax, {"autotune_config_overrides": {"block_sizes": [32, 32, 8]}}),
        # A bundle's modules import no others.
        (scaled_softmax, {"autotune_cache": "AOTAutotuneCache"}),
    ],
    ids=lambda value: getattr(value, "name", None) or next(iter(value), "default"),
)
def test_kernels_whose_loops_share_a_launch(
    kernel: helion.Kernel[Any], settings: dict[str, object]
) -> None:
    numbers = _NUMBERS.get(kernel, [])
    count = len(kernel.signature.parameters) - len(numbers)
    bound = _bind(kernel, *_matrices(*[(1024, 512)] * count), *numbers, **settings)
    assert loop_launches_of(bound.config_spec) is None
    assert CONFIGS_KEY not in bound._unsearched_default_config().config
    with pytest.raises(exc.InvalidConfig, match="share a launch"):
        bound.config_spec.normalized_config({CONFIGS_KEY: [{}, {}]})


@helion.kernel(static_shapes=True)
def _positional(x: torch.Tensor, out: torch.Tensor, /) -> None:
    for i, j in hl.tile(x.shape):
        out[i, j] = x[i, j] * 2
    hl.barrier()
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.softmax(out[r, :], dim=-1)


def test_parameters_without_a_name_are_passed_on() -> None:
    bound = _bind(_positional, *_matrices((1024, 512), (1024, 512)))
    host = ast.unparse(_host_function(_code(bound), bound.kernel.name))
    assert re.findall(r"_positional__loop_\d\((\w+, \w+), _launcher=", host) == [
        "x, out",
        "x, out",
    ]


@helion.kernel(static_shapes=True)
def _partly_positional(x: torch.Tensor, /, out: torch.Tensor) -> None:
    for i, j in hl.tile(x.shape):
        out[i, j] = x[i, j] * 2
    hl.barrier()
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.softmax(out[r, :], dim=-1)


def test_a_plan_counts_the_arguments_of_a_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Those without a name stand first."""
    bound = _bind(_partly_positional, *_matrices((1024, 512), (1024, 512)))
    state = loop_launches_of(bound.config_spec)
    assert state is not None and bound.host_function is not None
    loop = state.loops[1]
    assert loop.host_function is not None
    monkeypatch.setattr(
        host_metadata, "_launcher_arg_positions", lambda _cg: {"x": 0, "out": 1}
    )
    for host in (bound.host_function, loop.host_function):
        (plan,) = host_metadata._resolve_plan_arg_positions(
            cast("Any", None), host, [{"layout_name": "out"}]
        )
        assert plan == {"layout_idx": 1, "layout_bind_idx": 1}
    cute_env_state(loop.env).resolved_wrapper_plans = [plan]
    assert list(_plans_of_the_call(loop, bound.host_function)) == [plan]


def test_a_loop_whose_module_lists_its_kernels() -> None:
    """The product sums parts of K in a workspace, in a module that has no kernel of the
    loop's name."""
    args = (torch.zeros(256, 8192), torch.zeros(8192, 256), torch.zeros(256, 256))
    bound = _bind(doubled_product, *(x.to(torch.bfloat16) for x in args))
    start = bound._unsearched_default_config().config[CONFIGS_KEY]
    _product, double = cast("list[dict[str, object]]", start)
    split = {
        "block_sizes": [128, 128, 64],
        "cute_split_k_workspace": True,
        "cute_split_k_partitions": 4,
        "cute_split_k_stages": 4,
    }
    code = _code(bound, {CONFIGS_KEY: [split, double]})
    own = "_doubled_product__loop_1._helion_doubled_product__loop_1"
    (kernels,) = re.findall(
        r"^doubled_product\._helion_cute_kernels = (.*)", code, re.MULTILINE
    )
    listed = "_doubled_product__loop_0.doubled_product__loop_0._helion_cute_kernels"
    assert kernels == f"(*{listed}, {own})"
    # It gives them their hashes as well.
    hashed = re.findall(r"^(\S+)\._helion_cute_source_hash = ", code, re.MULTILINE)
    assert hashed == [own]


@helion.kernel(static_shapes=True)
def _integers_of_the_bind(x: torch.Tensor, out: torch.Tensor) -> None:
    rows = hl.specialize(x.size(0))
    steps = (rows - 1).bit_length()
    for i, j in hl.tile(x.shape):
        out[i, j] = x[i, j] * steps
    hl.barrier()
    for r in hl.tile(rows):
        out[r, :] = torch.softmax(out[r, :], dim=-1)


def test_integers_that_the_bind_knows_are_host_metadata() -> None:
    bound = _bind(_integers_of_the_bind, *_matrices((1024, 512), (1024, 512)))
    assert loop_launches_of(bound.config_spec) is not None
    assert "(rows - 1).bit_length()" in _code(bound)


@helion.kernel(static_shapes=True)
def _tile_sums(x: torch.Tensor) -> torch.Tensor:
    sums = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    for t in hl.tile(x.size(0)):
        sums[t.id] = x[t].sum()
    hl.barrier()
    for i in hl.tile(x.size(0)):
        sums[i] = sums[i] * 2
    return sums


def test_zeros_that_a_loop_fills_by_the_number_of_its_tile() -> None:
    """Whether a fill can go depends on the tile of the loop behind it."""
    bound = _bind(_tile_sums, torch.zeros(4096))
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    code = _code(bound, {CONFIGS_KEY: state.defaults})
    host = ast.unparse(_host_function(code, bound.kernel.name))
    assert "torch.zeros([x.size(0)]" in host


def test_the_plans_of_a_loop_count_the_arguments_of_the_kernel() -> None:
    """The code of a loop is called with the allocations as well."""
    bound = _bind(scaled_softmax, torch.zeros(1024, 512))
    state = loop_launches_of(bound.config_spec)
    assert state is not None and bound.host_function is not None
    plan = {"kind": "grouped", "layout_bind_idx": 1, "n_sizes_bind_idx": 0}
    cute_env_state(state.loops[0].env).resolved_wrapper_plans = [plan]
    moved = list(_plans_of_the_call(state.loops[0], bound.host_function))
    assert moved == [{"kind": "grouped", "layout_bind_idx": 0}]
    assert plan["layout_bind_idx"] == 1


def test_a_graph_keeps_one_launch() -> None:
    """Code for a ``torch.compile`` graph, whose calls do not go through the binding."""
    with gb300_target():
        bound = cpu_bind_in_outer_trace(scaled_softmax, (torch.zeros(1024, 512),))
    assert loop_launches_of(bound.config_spec) is None


def test_a_module_without_helion_has_one_launch() -> None:
    bound = _bind(scaled_softmax, torch.zeros(1024, 512))
    with gb300_target(), forbid_cuda_work():
        code = bound.to_code(
            bound._unsearched_default_config(),
            options=OutputCodeOptions(allow_helion_deps=False),
        )
    assert "__loop_0" not in code
    assert "import helion" not in code


@helion.kernel(static_shapes=True)
def _product_and_scale(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, twice: torch.Tensor
) -> None:
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc
    for r, c in hl.tile(a.shape):
        twice[r, c] = a[r, c] * 2


@pytest.mark.parametrize(
    ("kernel", "shapes", "apart"),
    [
        # Two small loops that do not wait for each other share a launch.
        (two_scales, [(256, 128), (256, 128), (256,)], False),
        (two_scales, [(2048, 512), (2048, 512), (2048,)], True),
        # A product wants the block to itself, and a barrier costs a launch as well.
        (_product_and_scale, [(64, 64)] * 4, True),
        (centered_product, [(64, 64), (64, 64), (64, 64)], True),
        (scaled_softmax, [(64, 64)], True),
    ],
)
def test_what_a_kernel_starts_from(
    kernel: helion.Kernel[Any], shapes: list[tuple[int, ...]], apart: bool
) -> None:
    scale = [3.0] if kernel is two_scales else []
    bound = _bind(kernel, *_matrices(*shapes), *scale)
    assert (CONFIGS_KEY in bound._unsearched_default_config().config) == apart
    # The reference of a search is one launch: seeds and coverage read its tiles.
    assert CONFIGS_KEY not in bound.config_spec.default_config().config
    # Both forms compile, whichever comes first.
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    code = _code(bound, {CONFIGS_KEY: state.defaults})
    assert "__loop_1" in code


def test_the_configs_of_the_loops_stand_alone() -> None:
    bound = _bind(scaled_softmax, torch.zeros(1024, 512))
    spec, config = bound.config_spec, bound._unsearched_default_config()
    assert list(config.config) == [CONFIGS_KEY]
    first, second = cast("list[dict[str, object]]", config.config[CONFIGS_KEY])
    # It is the same after a round through text, and each loop's part is normalized.
    assert helion.Config.from_json(config.to_json()) == config
    partial = spec.normalized_config({CONFIGS_KEY: [first, {"block_sizes": [4]}]})
    _, own = cast("list[dict[str, object]]", partial.config[CONFIGS_KEY])
    assert own["block_sizes"] == [4]
    assert own.keys() >= {"reduction_loops", "cute_vector_widths"}
    # A knob of one launch for all loops says nothing here, and is refused.
    with pytest.raises(exc.InvalidConfig, match="block_sizes belong to one launch"):
        spec.normalized_config({**config.config, "block_sizes": [32, 32, 8]})
    for bad in ([first], [first, second, second], "each"):
        with pytest.raises(exc.InvalidConfig, match="must list 2 configs"):
            spec.normalized_config({CONFIGS_KEY: bad})
    with pytest.raises(exc.InvalidConfig, match="must hold dicts"):
        spec.normalized_config({CONFIGS_KEY: [first, 32]})
    # A config without the key has one launch, as configs from before it have.
    shared = one_launch_config(spec)
    assert shared is not None
    assert CONFIGS_KEY not in spec.normalized_config(shared).config
    assert config.minimize(spec) == config


def test_the_key_of_the_kernel_holds_what_its_loops_rest_on() -> None:
    bound = _bind(centered_product, *_matrices((512, 512), (512, 512), (512, 512)))
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    asked = set().union(
        *(loop.env.runtime_input_specializations for loop in state.loops)
    )
    assert asked
    assert asked <= bound.env.runtime_input_specializations.keys()


@helion.kernel(static_shapes=True)
def _negated_twice(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    for i, j in hl.tile(x.shape):
        x[i, j] = -x[i, j] * w[i, j]
    hl.barrier()
    for j in hl.tile(x.size(1)):
        x[:, j] = -x[:, j]
    return x


class _Timed:
    """Stands in for the benchmarks and the searches that ``LoopSearch`` runs."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        search: LoopSearch,
        times: list[float],
        tiles: list[list[int]],
        seconds: float = 120.0,
    ) -> None:
        self.tiles = tiles
        self.budgets: list[int | None] = []
        self.batches: list[list[helion.Config]] = []
        # Whether each batch takes new readings of what an earlier one timed.
        self.fresh: list[bool] = []
        self.reads_again = False
        self.search = search
        self.times = times
        self.seconds = seconds
        # What the launches of the loops before it take, for each loop.
        self.launches = 0.0
        parts = search._parts
        for index, loop in enumerate(parts.loops):
            monkeypatch.setattr(loop, "autotune", self.tuned(loop, index))
        monkeypatch.setattr(parts, "arguments", self.arguments)
        monkeypatch.setattr(search, "benchmark_batch", self.benchmark)
        provider = types.SimpleNamespace(
            fresh_source_timings=self.reading_again, mutated_arg_indices=()
        )
        monkeypatch.setattr(search, "benchmark_provider", provider, raising=False)
        monkeypatch.setattr(
            search, "_autotune_budget_left_seconds", lambda: self.seconds
        )
        monkeypatch.setattr(
            LFBOTreeSearch, "autotune", lambda search: self.together(search)
        )

    @contextlib.contextmanager
    def reading_again(self) -> Iterator[None]:
        self.reads_again = True
        yield
        self.reads_again = False

    def arguments(
        self, configs: object, index: int, args: Sequence[object]
    ) -> Sequence[object]:
        self.seconds -= self.launches * index
        return args

    def tuned(self, loop: BoundKernel[Any], index: int) -> Callable[..., helion.Config]:
        def autotune(args: Sequence[object], **options: object) -> helion.Config:
            assert options == {"max_generations": 2}
            self.budgets.append(loop.settings.autotune_budget_seconds)
            tiles = self.tiles[index]
            return loop.config_spec.normalized_config({"block_sizes": tiles})

        return autotune

    def together(self, search: LFBOTreeSearch) -> helion.Config:
        self.budgets.append(search.settings.autotune_budget_seconds)
        assert search.settings.autotune_config_overrides == {CONFIGS_KEY: None}
        config = one_launch_config(search.config_spec)
        assert config is not None
        return config

    def benchmark(self, configs: list[helion.Config], **_options: object) -> list[Any]:
        passed, places = self.search._apply_config_filter(configs)
        timed = dict(zip(places, passed, strict=True))
        self.batches.append(passed)
        self.fresh.append(self.reads_again)
        return [
            types.SimpleNamespace(
                config=timed.get(place, config),
                perf=perf if place in timed else math.inf,
            )
            for place, (config, perf) in enumerate(
                zip(configs, self.times, strict=False)
            )
        ]


def test_a_random_config_is_one_launch() -> None:
    """Beside the configs of the loops its other values would mean nothing."""
    bound = _bind(scaled_softmax, torch.zeros(1024, 512))
    with bound.env:
        generation = ConfigGeneration(bound.config_spec)
        drawn = [generation.unflatten(generation.random_flat()) for _ in range(16)]
    assert not any(CONFIGS_KEY in config.config for config in drawn)


def _loop_search(
    monkeypatch: pytest.MonkeyPatch,
    times: list[float],
    seconds: float = 120.0,
    rows: int = 1024,
) -> tuple[_Timed, helion.Config, LoopSearch]:
    args = (torch.zeros(rows, 512),)
    bound = _bind(scaled_softmax, *args)
    with gb300_target(), forbid_cuda_work():
        search = LoopSearch(bound, args, max_generations=2)
        timed = _Timed(monkeypatch, search, times, [[2, 4], [4]], seconds)
        return timed, search._autotune(), search


def test_each_loop_is_tuned_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """One launch takes ten times as long untuned: the loops share the time alone."""
    timed, best, search = _loop_search(monkeypatch, [1.0, 10.0])
    apart, together = timed.batches[0]
    assert apart == cast("Any", search.kernel)._unsearched_default_config()
    assert CONFIGS_KEY not in together.config
    # (120 - 8) / 2 - 6 seconds for the first, and what is left for the second.
    assert timed.budgets == [50, 106]
    configs = cast("list[dict[str, object]]", best.config[CONFIGS_KEY])
    assert [config["block_sizes"] for config in configs] == [[2, 4], [4]]
    # It is timed beside the faster one of the two that the kernel starts from.
    assert timed.batches[-1] == [best, apart]
    assert timed.fresh == [False, True]
    assert search.settings.autotune_budget_seconds is None


@pytest.mark.parametrize(("launches", "budgets"), [(20.0, [50, 86]), (102.0, [50])])
def test_the_launches_ahead_of_a_loop_take_of_its_time(
    monkeypatch: pytest.MonkeyPatch, launches: float, budgets: list[int]
) -> None:
    """The second loop is searched in what is left, if that is enough for a search."""
    args = (torch.zeros(1024, 512),)
    bound = _bind(scaled_softmax, *args)
    with gb300_target(), forbid_cuda_work():
        search = LoopSearch(bound, args, max_generations=2)
        timed = _Timed(monkeypatch, search, [1.0, 10.0], [[2, 4], [4]])
        timed.launches = launches
        best = search._autotune()
    assert timed.budgets == budgets
    first, second = cast("list[dict[str, object]]", best.config[CONFIGS_KEY])
    default = search._defaults[1].config["block_sizes"]
    assert first["block_sizes"] == [2, 4]
    assert second["block_sizes"] == ([4] if len(budgets) == 2 else default)


def test_one_launch_that_is_not_far_behind_is_tuned_as_well(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timed, _best, search = _loop_search(monkeypatch, [1.0, 1.9])
    assert timed.budgets == [31, 50, 106]
    tuned, one_launch, start = timed.batches[-1]
    assert CONFIGS_KEY in tuned.config
    assert one_launch == one_launch_config(search.config_spec)
    assert start == timed.batches[0][0]
    # What the search was held to, the kernel is not.
    assert search.settings.autotune_config_overrides == {}


@pytest.mark.parametrize(
    ("times", "budgets"), [([1.0, 1.9], [20, 46]), ([1.9, 1.0], [46])]
)
def test_a_short_budget_tunes_what_is_faster_untuned(
    monkeypatch: pytest.MonkeyPatch, times: list[float], budgets: list[int]
) -> None:
    """Three searches would get 11 of 60 seconds each: the two of the loops, or the one of
    their joint launch."""
    timed, _best, _search = _loop_search(monkeypatch, times, 60.0)
    assert timed.budgets == budgets


@pytest.mark.parametrize(("seconds", "budgets"), [(120.0, [31, 50, 106]), (60.0, [46])])
def test_one_launch_for_few_elements_is_tuned_whatever_it_takes_untuned(
    monkeypatch: pytest.MonkeyPatch, seconds: float, budgets: list[int]
) -> None:
    """Alone, where the time does not suffice for the loops as well."""
    timed, _best, _search = _loop_search(monkeypatch, [1.0, 10.0], seconds, rows=128)
    assert timed.budgets == budgets
    one_launch = timed.batches[-1][-2]
    assert CONFIGS_KEY not in one_launch.config


@pytest.mark.parametrize("times", [[1.9, 1.0], [1.0, 1.9], [1.0, 10.0]])
def test_no_search_starts_without_time(
    monkeypatch: pytest.MonkeyPatch, times: list[float]
) -> None:
    """Then the faster one of the two starting configs is left, as it was timed."""
    timed, best, _search = _loop_search(monkeypatch, times, 12.0)
    assert timed.budgets == []
    assert len(timed.batches) == 1
    assert best == timed.batches[0][times.index(1.0)]


def test_a_config_that_was_not_tuned_is_the_one_that_was_timed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A filter of the user's can return another config than it was given."""
    changed = helion.Config(block_sizes=[2, 16, 4])
    args = (torch.zeros(1024, 512),)
    bound = _bind(scaled_softmax, *args, autotune_config_filter=lambda config: changed)
    with gb300_target(), forbid_cuda_work():
        search = LoopSearch(bound, args, max_generations=2)
        _Timed(monkeypatch, search, [1.9, 1.0], [[2, 4], [4]], 12.0)
        assert search._autotune() is changed


def test_a_config_meets_the_users_filter_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """This one makes a config of each, and would take none of those back."""
    made: list[helion.Config] = []

    def once(config: helion.Config) -> helion.Config | None:
        if any(config is other for other in made):
            return None
        made.append(helion.Config.from_dict({**config.config}))
        return made[-1]

    args = (torch.zeros(1024, 512),)
    bound = _bind(scaled_softmax, *args, autotune_config_filter=once)
    with gb300_target(), forbid_cuda_work():
        search = LoopSearch(bound, args, max_generations=2)
        timed = _Timed(monkeypatch, search, [1.0, 10.0], [[2, 4], [4]])
        search._autotune()
    # The one of the loops that were tuned, and the faster one of those at the start
    apart, _together, tuned = made
    assert all(map(operator.is_, timed.batches[-1], (tuned, apart)))
    assert len(timed.batches[-1]) == 2
    assert search.settings.autotune_config_filter is once


def test_a_loop_gets_copies_of_what_the_loops_ahead_of_it_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Also of an argument that the user's baseline leaves alone: the search of a loop
    would leave it half done for the measurements behind it."""
    args = _matrices((1024, 512), (1024, 512))
    bound = _bind(_negated_twice, *args, autotune_baseline_fn=lambda x, w: x)
    with gb300_target(), forbid_cuda_work():
        search = LoopSearch(bound, args, max_generations=2)
        _Timed(monkeypatch, search, [1.0, 10.0], [[2, 4], [4]])
        x, w = search._candidate_args()
    assert x is not args[0]
    assert w is args[1]


def test_the_users_seeds_are_timed_with_the_starting_configs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One that does not fit the kernel is left out, as by any other search."""
    bad, good = (helion.Config(block_sizes=sizes) for sizes in (["bad"], [2, 16, 4]))
    args = (torch.zeros(1024, 512),)
    bound = _bind(scaled_softmax, *args, autotune_seed_configs=(bad, good))
    with gb300_target(), forbid_cuda_work():
        search = LoopSearch(bound, args, max_generations=2)
        timed = _Timed(monkeypatch, search, [5.0, 5.0, 1.0], [[2, 4], [4]])
        search._autotune()
    _apart, _together, seed = timed.batches[0]
    assert seed.config["block_sizes"] == [2, 16, 4]
    assert timed.batches[-1][-1] == seed


def _search_whose_first_loop_fails(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> tuple[_Timed, helion.Config]:
    def fails(args: Sequence[object], **options: object) -> helion.Config:
        raise error

    args = (torch.zeros(1024, 512),)
    bound = _bind(scaled_softmax, *args)
    with gb300_target(), forbid_cuda_work():
        search = LoopSearch(bound, args, max_generations=2)
        timed = _Timed(monkeypatch, search, [float("inf"), 1.0], [[2, 4], [4]])
        monkeypatch.setattr(search._parts.loops[0], "autotune", fails)
        return timed, search._autotune()


@pytest.mark.parametrize(
    "error",
    [exc.NoConfigFound(), exc.InvalidConfig("failed while computing baseline")],
    ids=["no config", "no baseline"],
)
def test_loops_of_which_one_runs_with_no_config(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """What one launch for all of them found is not lost."""
    timed, best = _search_whose_first_loop_fails(monkeypatch, error)
    # (The search of one launch: what ran untuned is the only form that is tuned.)
    assert timed.batches[-1] == [best, timed.batches[0][1]]
    assert CONFIGS_KEY not in best.config


def test_a_loop_that_breaks_the_device_ends_the_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = exc.InvalidConfig("failed while computing baseline")
    error.__cause__ = RuntimeError("CUDA error: an illegal memory access was met")
    with pytest.raises(exc.InvalidConfig) as raised:
        _search_whose_first_loop_fails(monkeypatch, error)
    assert raised.value is error


def test_a_kernel_with_one_launch_has_no_such_search() -> None:
    args = _matrices((1024, 512))
    with pytest.raises(exc.BackendUnsupported, match="each top-level loop"):
        LoopSearch(_bind(_one_loop, *args), args)


def test_the_search_of_a_kernel_follows_its_loops() -> None:
    def name(bound: BoundKernel[Any]) -> object:
        return bound.env.backend.default_autotuner(bound)

    assert name(_bind(scaled_softmax, torch.zeros(1024, 512))) == ("LoopSearch", {})
    assert name(_bind(_one_loop, torch.zeros(1024, 512))) is None


def test_a_loop_has_the_default_search_where_the_user_names_this_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Uncached:
        _supports_fresh_bindings = True

        def __init__(self, search: object, **_options: object) -> None:
            searches.append(type(search))

    searches: list[type] = []
    monkeypatch.setenv("HELION_AUTOTUNER", "LoopSearch")
    monkeypatch.setitem(cast("Any", cache_classes), "LocalAutotuneCache", Uncached)
    args = (torch.zeros(1024, 512),)
    bound = _bind(scaled_softmax, *args)
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    with gb300_target(), forbid_cuda_work():
        default_autotuner_fn(bound, args)
        default_autotuner_fn(state.loops[1], (*args, *args))
    assert searches == [LoopSearch, LFBOTreeSearch]


def test_what_the_user_says_of_a_kernel_is_not_said_of_its_loops() -> None:
    def fast(config: helion.Config) -> helion.Config | None:
        return config

    bound = _bind(
        scaled_softmax,
        torch.zeros(1024, 512),
        autotune_config_filter=fast,
        autotune_baseline_fn=torch.softmax,
        autotune_best_of_k=2,
        autotune_budget_seconds=7,
    )
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    for loop in state.loops:
        assert loop.settings.autotune_config_filter is None
        assert loop.settings.autotune_baseline_fn is None
        # (Each trial of the kernel's search has one of every loop.)
        assert loop.settings.autotune_best_of_k == 1
        assert loop.settings.autotune_budget_seconds == 7
    assert bound.settings.autotune_config_filter is fast


def test_a_loop_whose_default_is_refused_runs_with_its_reference() -> None:
    """As a kernel of its own would: the other loops keep their defaults."""
    bound = _bind(scaled_softmax, torch.zeros(1024, 512))
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    first, second = state.loops
    refused = exc.BackendUnsupported("cute", "this config")
    with patch.object(type(first), "to_code", autospec=True, side_effect=[refused, ""]):
        config = bound._unsearched_default_config()
    assert config.config[CONFIGS_KEY] == [
        first.config_spec.autotune_reference_config().config,
        second._unsearched_default_config().config,
    ]


def test_loops_whose_defaults_fit_no_common_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """They compile and are tuned without a config of one launch for all of them."""
    shapes = ((384, 256), (256, 320), (384, 320))
    args = tuple(torch.zeros(shape, dtype=torch.bfloat16) for shape in shapes)
    bound = _bind(centered_product, *args)
    assert one_launch_config(bound.config_spec) is None
    assert "__loop_1" in _code(bound)
    with gb300_target(), forbid_cuda_work():
        search = LoopSearch(bound, args, max_generations=2)
        timed = _Timed(monkeypatch, search, [1.0, 1.0], [[128, 128, 64], [32]])
        best = search._autotune()
    assert timed.batches[0] == [bound._unsearched_default_config()] * 2
    assert timed.batches[-1] == [best, bound._unsearched_default_config()]
    assert timed.budgets == [50, 106]
    configs = cast("list[dict[str, object]]", best.config[CONFIGS_KEY])
    assert [config["block_sizes"] for config in configs] == [[128, 128, 64], [32]]
