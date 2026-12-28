"""``cute_scalar_store_policy``: an L2 cache policy for the CuTe stores of
single elements to global tensors, for the whole kernel.

``cute_store_policy`` reaches the 16-byte packet flushes, not a store that
codegen writes as one element, which keeps the default policy under it.
This key rewrites those stores on the finished kernel into the helper of its
policy (``scalar_store_policy``), after every pass that reads a plain
``.store``.  No search samples it, so a kernel that does not name it keeps
its source, its search space and its config-spec fingerprint.  The tests:
the rewrite on sources and the stores it leaves alone, normalization, the
search, renders of a producer of the form that motivated it (two
literal-index 64-bit words per element and a per-thread fp32 partial)
beside the knobs whose passes and installers read stores, the helpers' IR,
an offline sm_103a compile, and, marked ``cuda``, the numerics on a device.
"""

from __future__ import annotations

import ast
import enum
import functools
import re
import textwrap
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.packet_flush_names import SCALAR_STORE_BY_POLICY
from helion._compiler.cute.scalar_store_policy import SCALAR_STORE_POLICIES
from helion._compiler.cute.scalar_store_policy import lower_scalar_store_policy
from helion._compiler.cute.target_facts import GB300
from helion._compiler.triton.backend import TritonBackend
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_sass import cute_launcher_cubins
from helion._testing.cute_selection_handoff import repeated_selections
from helion._testing.guarded_lane_kernels import padded_sum
from helion._testing.unfold_kernels import register_tile_config
from helion._testing.unfold_kernels import sliding_windows
from helion.autotuner.config_spec import ConfigSpec
import helion.language as hl
from helion.runtime.cute import sass_check

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

# Source checks, in the CPU lane; the device numerics at the end are marked
# ``cuda``.
pytestmark = pytest.mark.cpu_only

KEY = "cute_scalar_store_policy"
POLICIES = ("l2_evict_last", "l2_evict_first", "streaming")
DESCRIPTORS = {
    "l2_evict_last": 0x14F0000000000000,
    "l2_evict_first": 0x12F0000000000000,
}


def _cuda13() -> Any:
    # The descriptor policies are validated for SM103 with CUDA 13 only; the
    # renders below model that toolchain whatever the CPU lane's torch is.
    return patch.object(torch.version, "cuda", "13.0")


# -- the rewrite, on sources ---------------------------------------------------


def _lower(
    source: str,
    *,
    policy: str = "l2_evict_last",
    tensors: tuple[str, ...] = ("out", "total"),
    capability: tuple[int, int] | None = (10, 3),
    cuda_version: str | None = "13.0",
) -> tuple[list[ast.stmt], list[ast.stmt]]:
    body = ast.parse(textwrap.dedent(source)).body
    result = lower_scalar_store_policy(
        body,
        policy=policy,
        global_tensor_names=frozenset(tensors),
        target_device_capability=capability,
        cuda_version=cuda_version,
    )
    return body, result


def _text(statements: list[ast.stmt]) -> str:
    return ast.unparse(ast.Module(body=statements, type_ignores=[]))


def _same(source: str, **kwargs: Any) -> None:
    """The rewrite leaves ``source`` as it is."""
    _, result = _lower(source, **kwargs)
    assert _text(result) == ast.unparse(ast.parse(textwrap.dedent(source)))


@pytest.mark.parametrize("policy", POLICIES)
def test_each_plain_store_to_a_tensor_parameter_takes_the_policy(policy: str) -> None:
    _, result = _lower(
        """
        (out.iterator + i * 4 + 1).store(cutlass.Float32(v))
        (total.iterator - k).store(cutlass.Float64(w))
        total.iterator.store(cutlass.Int64(w))
        (cute.recast_ptr(out.iterator + i, dtype=cutlass.Uint32) + 2).store(cutlass.Uint32(u))
        if valid:
            (out.iterator + i).store(cutlass.BFloat16(v))
        else:
            (total.iterator + i).store(cutlass.Int16(v))
        for lane in cutlass.range_constexpr(4):
            (out.iterator + lane).store(cutlass.Float8E4M3FN(v))
        while busy:
            with scope:
                try:
                    (out.iterator + i).store(cutlass.Int8(v))
                except Exception:
                    (out.iterator + i).store(cutlass.Uint16(v))
                finally:
                    (out.iterator + i).store(cutlass.Float16(v))
        """,
        policy=policy,
    )
    helper = SCALAR_STORE_BY_POLICY[policy]
    assert _text(result) == ast.unparse(
        ast.parse(
            textwrap.dedent(
                f"""
                {helper}(out.iterator + i * 4 + 1, cutlass.Float32(v))
                {helper}(total.iterator - k, cutlass.Float64(w))
                {helper}(total.iterator, cutlass.Int64(w))
                {helper}(cute.recast_ptr(out.iterator + i, dtype=cutlass.Uint32) + 2, cutlass.Uint32(u))
                if valid:
                    {helper}(out.iterator + i, cutlass.BFloat16(v))
                else:
                    {helper}(total.iterator + i, cutlass.Int16(v))
                for lane in cutlass.range_constexpr(4):
                    {helper}(out.iterator + lane, cutlass.Float8E4M3FN(v))
                while busy:
                    with scope:
                        try:
                            {helper}(out.iterator + i, cutlass.Int8(v))
                        except Exception:
                            {helper}(out.iterator + i, cutlass.Uint16(v))
                        finally:
                            {helper}(out.iterator + i, cutlass.Float16(v))
                """
            )
        )
    )


# One axis, one case per form the rewrite must leave alone (each a separate
# condition of ``_scalar_store`` / ``_pointer_tensor``); every case parses
# one statement and renders nothing.
@pytest.mark.parametrize(
    "statement",
    [
        # No explicit width: the value is not a cutlass scalar constructor.
        "(out.iterator + i).store(v)",
        "(out.iterator + i).store(v.to(cutlass.Float32))",
        # A boolean is stored as one bit, not as a byte of its own.
        "(out.iterator + i).store(cutlass.Boolean(v))",
        # Not the plain form: more arguments, keywords, a spread value.
        "(out.iterator + i).store(cutlass.Float32(v), mask)",
        "(out.iterator + i).store(cutlass.Float32(v), loc=here)",
        "(out.iterator + i).store(cutlass.Float32(v, loc=here))",
        "(out.iterator + i).store(cutlass.Float32(*v))",
        "kept = (out.iterator + i).store(cutlass.Float32(v))",
        "cute.arch.store(out.iterator + i, cutlass.Float32(v))",
        "out.__setitem__((i, j), cutlass.Float32(v))",
        "_cute_store_u32_vec(out.iterator + i, values)",
        "out.store(cutlass.Float32(v))",
        # Shared, register and device pointers.
        "(_cta_stage + (i - _cta_stage_base)).store(cutlass.BFloat16(v))",
        "(smem.iterator + i).store(cutlass.Float32(v))",
        "(cute.make_ptr(cutlass.Float32, address, cute.AddressSpace.gmem) + i).store(cutlass.Float32(v))",
        # A pointer whose offset names another pointer, or that is not the
        # leftmost operand of the sum.
        "(out.iterator + total.iterator.toint()).store(cutlass.Float32(v))",
        "(i + out.iterator).store(cutlass.Float32(v))",
        "(out.iterator * 2).store(cutlass.Float32(v))",
        # A recast to a type the helpers do not store, or with options.
        "cute.recast_ptr(out.iterator, dtype=cutlass.Boolean).store(cutlass.Uint8(v))",
        "cute.recast_ptr(out.iterator, swizzle_=s, dtype=cutlass.Uint32).store(cutlass.Uint32(v))",
    ],
)
def test_the_stores_the_rewrite_leaves_alone(statement: str) -> None:
    _same(statement)


# One axis, one case per form that binds a name (each a separate branch of
# ``_bound_names``); every case parses a few statements and renders nothing.
@pytest.mark.parametrize(
    "binding",
    [
        "out = total",
        "for out in rows:\n    pass",
        "with scope as out:\n    pass",
        "if (out := pick()):\n    pass",
        "def helper(out):\n    return out",
        "fold = lambda out: out",
        "del out",
        "def out():\n    pass",
        "class out:\n    pass",
        "match pick():\n    case [0, out]:\n        pass",
        "match pick():\n    case [*out]:\n        pass",
        "match pick():\n    case {0: _, **out}:\n        pass",
    ],
)
def test_a_rebound_parameter_names_no_global_tensor(binding: str) -> None:
    # Wherever the body binds ``out``, a store through it may not reach the
    # argument; the other parameter's stores still take the policy.
    _, result = _lower(
        f"""
        (out.iterator + i).store(cutlass.Float32(v))
        {textwrap.indent(binding, "        ").strip()}
        (total.iterator + i).store(cutlass.Float64(w))
        """
    )
    text = _text(result)
    assert "(out.iterator + i).store(cutlass.Float32(v))" in text
    assert "_cute_store_scalar_l2_evict_last(total.iterator + i" in text


def test_a_generated_loop_target_rebinds_a_parameter() -> None:
    # Code generation builds some loop targets without a Store context.
    source = textwrap.dedent(
        """
        (out.iterator + i).store(cutlass.Float32(v))
        for _ in rows:
            pass
        (total.iterator + i).store(cutlass.Float64(w))
        """
    )
    body = ast.parse(source).body
    loop = body[1]
    assert isinstance(loop, ast.For)
    loop.target = ast.Name(id="out", ctx=ast.Load())
    result = lower_scalar_store_policy(
        body,
        policy="l2_evict_last",
        global_tensor_names=frozenset({"out", "total"}),
        target_device_capability=(10, 3),
        cuda_version="13.0",
    )
    text = _text(result)
    assert "(out.iterator + i).store(cutlass.Float32(v))" in text
    assert "_cute_store_scalar_l2_evict_last(total.iterator + i" in text


def test_nested_functions_and_classes_keep_their_stores() -> None:
    _same(
        """
        def helper(i):
            (out.iterator + i).store(cutlass.Float32(v))

        class Holder:
            (out.iterator + i).store(cutlass.Float32(v))
        """
    )


@pytest.mark.parametrize(
    ("policy", "capability", "cuda_version"),
    [
        ("default", (10, 3), "13.0"),
        ("evict", (10, 3), "13.0"),
        ("l2_evict_last", (10, 0), "13.0"),
        ("l2_evict_first", (10, 3), "12.8"),
        ("l2_evict_last", None, "13.0"),
    ],
)
def test_a_policy_that_changes_nothing_for_the_target_returns_the_body(
    policy: str, capability: tuple[int, int] | None, cuda_version: str
) -> None:
    source = "(out.iterator + i).store(cutlass.Float32(v))"
    body, result = _lower(
        source, policy=policy, capability=capability, cuda_version=cuda_version
    )
    assert result is body
    assert _text(result) == source


@pytest.mark.parametrize(
    ("capability", "cuda_version"), [((10, 0), "12.8"), ((9, 0), None), (None, None)]
)
def test_streaming_needs_no_validated_descriptor(
    capability: tuple[int, int] | None, cuda_version: str | None
) -> None:
    _, result = _lower(
        "(out.iterator + i).store(cutlass.Float32(v))",
        policy="streaming",
        capability=capability,
        cuda_version=cuda_version,
    )
    assert (
        _text(result)
        == "_cute_store_scalar_streaming(out.iterator + i, cutlass.Float32(v))"
    )


def test_helper_names_are_library_imports_from_the_policy_module() -> None:
    imports = CuteBackend().library_imports
    assert set(SCALAR_STORE_BY_POLICY) == set(POLICIES)
    for policy, name in SCALAR_STORE_BY_POLICY.items():
        assert imports[name] == (
            "from helion._compiler.cute.l2_policy import "
            f"store_scalar_{policy} as {name}"
        )


# -- the config key ------------------------------------------------------------


def test_the_key_is_a_cute_config_option() -> None:
    config = helion.Config(cute_scalar_store_policy="l2_evict_first")
    assert config.config == {KEY: "l2_evict_first"}
    assert config.cute_scalar_store_policy == "l2_evict_first"
    assert helion.Config.from_json(config.to_json()).cute_scalar_store_policy == (
        "l2_evict_first"
    )
    # A config saved before the key existed reads as the default and keeps
    # no entry for it.
    old = helion.Config.from_json(
        '{"block_sizes": [32, 32], "cute_store_policy": "l2_evict_last"}'
    )
    assert old.cute_scalar_store_policy == "default"
    assert KEY not in old.config
    assert helion.Config().cute_scalar_store_policy == "default"
    with pytest.raises(exc.InvalidConfig, match="Unsupported config keys"):
        ConfigSpec(backend=TritonBackend()).normalize({KEY: "streaming"})


@pytest.mark.parametrize(
    "value", ["evict_last", "L2_EVICT_LAST", True, 1, None, ["streaming"]]
)
def test_other_values_are_refused_or_repaired(value: object) -> None:
    spec = ConfigSpec(backend=CuteBackend())
    with pytest.raises(exc.InvalidConfig, match=KEY):
        spec.normalize({KEY: value})
    repaired = {KEY: value}
    spec.normalize(repaired, _fix_invalid=True)
    assert repaired[KEY] == "default"


def test_a_value_equal_to_a_policy_normalizes_to_its_name() -> None:
    class Policy(str, enum.Enum):
        STREAMING = "streaming"

    config: dict[str, object] = {KEY: Policy.STREAMING}
    ConfigSpec(backend=CuteBackend()).normalize(config)
    assert type(config[KEY]) is str
    assert config[KEY] == "streaming"


@pytest.mark.parametrize(
    ("capability", "cuda_version", "validated"),
    [
        ((10, 3), "13.0", True),
        ((10, 3), "13.1", True),
        ((10, 0), "13.0", False),
        ((10, 3), "12.8", False),
        (None, "13.0", False),
    ],
)
def test_the_descriptor_policies_need_the_validated_target(
    capability: tuple[int, int] | None, cuda_version: str, validated: bool
) -> None:
    with patch.object(torch.version, "cuda", cuda_version):
        spec = ConfigSpec(backend=CuteBackend(), target_device_capability=capability)
        for policy in SCALAR_STORE_POLICIES:
            config: dict[str, object] = {KEY: policy}
            spec.normalize(config)
            kept = policy in ("default", "streaming") or validated
            assert config[KEY] == (policy if kept else "default")


# -- kernels -------------------------------------------------------------------


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def producer(x: torch.Tensor, total: torch.Tensor, partial: torch.Tensor) -> None:
    # The stores of the producer that asked for the key: each element's two
    # 64-bit words at literal last indices, which take no packet, and a
    # per-thread fp32 partial.
    n, m = x.shape
    for tile_n, tile_m in hl.tile([n, m]):
        v = x[tile_n, tile_m]
        total[tile_n, tile_m, 0] = v.to(torch.float64)
        total[tile_n, tile_m, 1] = (v * 2).to(torch.float64)
        partial[tile_n, tile_m] = v + 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def accumulate(x: torch.Tensor, out: torch.Tensor) -> None:
    # Loads and an atomic: no store to a global tensor.
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(out, [tile], x[tile])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def count(out: torch.Tensor) -> None:
    # An atomic alone: no memory-op fact at all.
    for tile in hl.tile(out.size(0)):
        hl.atomic_add(out, [tile], 1.0)


def _producer_args(device: object = None) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(64, 32, device=device),
        torch.empty(64, 32, 2, dtype=torch.float64, device=device),
        torch.empty(64, 32, device=device),
    )


@functools.cache
def _producer() -> BoundKernel[Any]:
    with _cuda13(), cpu_render_target(GB300):
        return cpu_bind(producer, _producer_args(), capability=(10, 3), num_sm=152)


@functools.cache
def _accumulate() -> BoundKernel[Any]:
    with cpu_render_target(GB300):
        return cpu_bind(
            accumulate,
            (torch.empty(64), torch.empty(64)),
            capability=(10, 3),
            num_sm=152,
        )


@functools.cache
def _count() -> BoundKernel[Any]:
    with cpu_render_target(GB300):
        return cpu_bind(count, (torch.empty(64),), capability=(10, 3), num_sm=152)


def _config(bound: BoundKernel[Any], **values: object) -> helion.Config:
    # Normalized under the toolchain the renders model: the descriptor
    # policies read as "default" without CUDA 13.
    base = dict(bound.config_spec.default_config())
    with _cuda13():
        return bound.config_spec.normalized_config(helion.Config(**{**base, **values}))


def _render(bound: BoundKernel[Any], config: helion.Config) -> str:
    with _cuda13(), cpu_render_target(GB300, reduction_smem_budget_bytes=232448):
        return bound.to_code(config)


def _unhinted(code: str) -> str:
    """``code`` with each policy helper call written back as the plain store
    it replaced and the helpers' import dropped, as an AST dump."""
    module = ast.parse(code)
    names = set(SCALAR_STORE_BY_POLICY.values())
    module.body = [
        node
        for node in module.body
        if not (
            isinstance(node, ast.ImportFrom)
            and any(alias.asname in names for alias in node.names)
        )
    ]

    class Undo(ast.NodeTransformer):
        def visit_Expr(self, node: ast.Expr) -> ast.Expr:
            call = node.value
            if isinstance(call, ast.Call) and ast.unparse(call.func) in names:
                pointer, value = call.args
                return ast.Expr(
                    value=ast.Call(
                        func=ast.Attribute(value=pointer, attr="store", ctx=ast.Load()),
                        args=[value],
                        keywords=[],
                    )
                )
            return node

    return ast.dump(Undo().visit(module))


def _scalar_global_stores(code: str) -> int:
    return len(
        re.findall(
            r"\b(?:total|partial|out)\.iterator\b[^\n]*\)\.store\(cutlass\.", code
        )
    )


# -- normalization and the search ----------------------------------------------


def test_no_search_samples_the_key() -> None:
    spec = _producer().config_spec
    assert KEY not in spec._flat_fields()
    assert all(row[0] != KEY for row in spec.structural_fingerprint())
    assert KEY not in spec.default_config().config
    assert not any(KEY in seed.config for seed in spec.compiler_seed_configs)
    generation = spec.create_config_generation()
    assert KEY not in generation.unflatten(generation.default_flat()).config
    assert all(KEY not in generation.random_config().config for _ in range(16))
    # A config without the key normalizes without it.
    assert KEY not in _config(_producer()).config


def test_a_pin_rides_every_candidate_into_the_selection() -> None:
    bound = _producer()
    spec = bound.config_spec
    with _cuda13():
        generation = spec.create_config_generation(overrides={KEY: "l2_evict_last"})
        candidates = [generation.unflatten(generation.default_flat())]
        candidates += [generation.random_config() for _ in range(16)]
        # A seed with packets beside its element stores and a policy on its
        # load, which the selection's simplification asks about.
        donor = _config(
            bound,
            num_threads=[32, 8],
            cute_vector_widths=[1, 4],
            load_eviction_policies=["last"],
        )
        transferred = generation.transfer_seed(donor)
        assert transferred is not None
        candidates.append(transferred[1])
        for config in candidates:
            assert config.config[KEY] == "l2_evict_last"
            # A normalized candidate normalizes to itself.
            assert spec.normalized_config(config) == config
    selected = candidates[-1]
    code = _render(bound, selected)
    stores = _scalar_global_stores(_render(bound, donor))
    assert stores > 0
    assert code.count("_cute_store_scalar_l2_evict_last(") == stores
    # The selection's simplification and a compile without a search keep it.
    asked: list[helion.Config] = []

    def same_source(candidate: helion.Config) -> bool:
        asked.append(candidate)
        return _render(bound, candidate) == code

    simplified = CuteBackend().simplified_selected_config(spec, selected, same_source)
    assert asked
    assert simplified.config[KEY] == "l2_evict_last"
    assert bound._unsearched_config(selected).config[KEY] == "l2_evict_last"


def test_a_seed_carries_no_value_into_a_search() -> None:
    # The flat search layout has no slot for the key: a seed that names it
    # reaches the candidates without it (``Config`` documents this).
    spec = _producer().config_spec
    with _cuda13():
        transferred = spec.create_config_generation().transfer_seed(
            _config(_producer(), **{KEY: "streaming"})
        )
    assert transferred is not None
    assert KEY not in transferred[1].config


@pytest.mark.parametrize("kernel", ["accumulate", "count"])
def test_a_kernel_without_global_stores_reads_every_policy_as_the_default(
    kernel: str,
) -> None:
    # Loads beside an atomic, and an atomic alone, whose memory-op facts are
    # empty (they leave atomics out).
    bound = {"accumulate": _accumulate, "count": _count}[kernel]()
    spec = bound.config_spec
    assert bool(spec.memory_op_facts) == (kernel == "accumulate")
    assert spec.kernel_grid_fact is not None
    assert not any(fact.kind == "store" for fact in spec.memory_op_facts)
    with _cuda13():
        for policy in POLICIES:
            # The value the config named is reset, and the normalized config
            # says so: it names the default.
            assert _config(bound, **{KEY: policy}).config[KEY] == "default"
        generation = spec.create_config_generation(overrides={KEY: "streaming"})
        candidates = [generation.unflatten(generation.default_flat())]
        candidates += [generation.random_config() for _ in range(8)]
    assert {config.config[KEY] for config in candidates} == {"default"}
    assert "_cute_store_scalar" not in _render(bound, candidates[0])


def test_a_spec_no_kernel_filled_in_keeps_the_policy() -> None:
    unbound: dict[str, object] = {KEY: "streaming"}
    ConfigSpec(backend=CuteBackend()).normalize(unbound)
    assert unbound[KEY] == "streaming"


# One axis, one case per option kept out of every search, each with a value
# normalization keeps on this kernel.
@pytest.mark.parametrize(
    ("option", "value"), [(KEY, "streaming"), ("cute_narrow_load_hints", True)]
)
def test_a_proposal_goes_without_the_options_no_search_proposes(
    option: str, value: object
) -> None:
    # An LLM's reply reaches the search from outside its flat fields
    # (``ConfigSpec.search_proposal``): it is held to what a decoded
    # candidate holds, so it loses the option unless the overrides name it,
    # and the search's finalists all share its value.
    bound = _producer()
    spec = bound.config_spec
    proposal = _config(bound, **{option: value})
    assert proposal.config[option] == value
    with _cuda13():
        admitted, returned = spec.search_proposal(proposal, {})
        assert returned == (option,)
        assert option not in admitted.config
        assert admitted == _config(bound)
        kept, returned = spec.search_proposal(proposal, {option: value})
    assert returned == ()
    assert kept.config[option] == value


# -- renders -------------------------------------------------------------------


def test_the_default_renders_the_source_without_the_key() -> None:
    bound = _producer()
    code = _render(bound, _config(bound))
    assert code == _render(bound, _config(bound, **{KEY: "default"}))
    assert "_cute_store_scalar" not in code
    assert _scalar_global_stores(code) == 3


@pytest.mark.parametrize("policy", POLICIES)
def test_every_global_scalar_store_of_the_producer_takes_the_policy(
    policy: str,
) -> None:
    bound = _producer()
    plain = _render(bound, _config(bound))
    code = _render(bound, _config(bound, **{KEY: policy}))
    helper = SCALAR_STORE_BY_POLICY[policy]
    # The two words and the partial: every store, and nothing else changed.
    assert code.count(f"{helper}(total.iterator") == 2
    assert code.count(f"{helper}(partial.iterator") == 1
    assert _scalar_global_stores(code) == 0
    assert _unhinted(code) == _unhinted(plain)


def _knob_cases() -> Iterator[
    tuple[str, BoundKernel[Any], dict[str, object], str, object]
]:
    """``(name, bound, config, knob, off value)``: a config on which the knob's
    pass changes the render."""
    # Four elements a thread: lanes the pairing pairs, and a packet.
    lanes = {
        **_producer().config_spec.default_config().config,
        "num_threads": [32, 8],
        "cute_vector_widths": [1, 4],
    }
    yield (
        "pair_lane_math",
        _producer(),
        {**lanes, "cute_pair_lane_math": True},
        "cute_pair_lane_math",
        False,
    )
    yield (
        "store_policy",
        _producer(),
        {**lanes, "cute_store_policy": "l2_evict_last"},
        "cute_store_policy",
        "default",
    )
    with cpu_render_target(GB300, reduction_smem_budget_bytes=232448):
        windows = cpu_bind(
            helion.kernel(sliding_windows.fn, backend="cute", static_shapes=True),
            (torch.empty(2, 8, 16, dtype=torch.bfloat16), 3, 1),
            capability=(10, 3),
            num_sm=152,
        )
        padded = cpu_bind(
            padded_sum,
            (torch.zeros([9, 7, 48], dtype=torch.bfloat16),),
            capability=(10, 3),
            num_sm=152,
        )
    yield (
        "staged_store",
        windows,
        {**register_tile_config(threads=8, window_block=4), "cute_staged_store": True},
        "cute_staged_store",
        False,
    )
    yield (
        "guarded_lanes",
        padded,
        {
            "block_sizes": [4, 4, 32],
            "num_threads": [4, 4, 2],
            "cute_vector_widths": [1, 1, 16],
            "cute_guarded_lanes": True,
        },
        "cute_guarded_lanes",
        False,
    )


def test_the_passes_that_read_stores_decide_as_without_the_key() -> None:
    """Each knob whose pass recognizes or rewrites plain stores (the lane
    pairing, the packet policy, the staged store, the guarded lanes) renders
    under every policy what it renders without the key, but for the stores
    the policy takes: the rewrite runs after all of them."""
    for name, bound, values, knob, off in _knob_cases():
        spec = bound.config_spec
        with _cuda13():
            on = spec.normalized_config(helion.Config.from_dict(values))
            assert on.config[knob] == values[knob], name
        plain = _render(bound, on)
        assert plain != _render(bound, helion.Config(**{**on.config, knob: off})), name
        for policy in POLICIES:
            hinted = _render(bound, helion.Config(**{**on.config, KEY: policy}))
            assert _unhinted(hinted) == _unhinted(plain), (name, policy)
            assert _scalar_global_stores(hinted) == 0, (name, policy)
            assert hinted.count(f"{SCALAR_STORE_BY_POLICY[policy]}(") == (
                _scalar_global_stores(plain)
            ), (name, policy)
            if name == "store_policy":
                # The packet keeps its own policy's flush beside the scalar
                # helpers.
                assert "_cute_store_u32x4_l2_evict_last(partial.iterator" in hinted
            if name == "staged_store":
                # Every store goes to the shared image and stays plain.
                assert "_cta_stage_base)).store(cutlass.BFloat16(" in hinted
        if name in ("pair_lane_math", "store_policy"):
            assert _scalar_global_stores(plain) > 0, name


def test_the_installers_that_read_stores_run_before_the_rewrite() -> None:
    # The cooperative selection installer proves its producer's effects from
    # the plain stores of the finished kernel (``selection_handoff``), after
    # ``KERNEL_DEF_PASSES``: a helper call in a store's place would refuse
    # the config.  Streaming applies on the CPU lane's default target.
    with cpu_render_target(fake_device_sm_count=148):
        kernel = helion.kernel(backend="cute", static_shapes=True)(repeated_selections)
        bound = cpu_bind(kernel, (torch.empty(1, 128), torch.empty(1, 117), False))
        values = {
            "pid_type": "persistent_interleaved",
            "cross_loop_pipeline": "barrier",
            "cute_fragment_topk_network": True,
            "num_threads": [128, 1],
            "cute_cooperative_selection_merge": True,
        }
        plain = bound.to_code(helion.Config(**values))
        hinted = bound.to_code(helion.Config(**values, **{KEY: "streaming"}))
    assert "selection_slot =" in plain
    assert _unhinted(hinted) == _unhinted(plain)
    # The producer's stores the installer read take the policy.
    for tensor in ("values", "ids"):
        assert f"_cute_store_scalar_streaming({tensor}.iterator + (" in hinted


def test_a_target_without_the_descriptor_renders_the_default() -> None:
    with cpu_render_target(), _cuda13():
        bound = cpu_bind(producer, _producer_args(), capability=(10, 0))
        base = dict(bound.config_spec.default_config())
        plain = bound.to_code(helion.Config(**base))
        for policy in ("l2_evict_last", "l2_evict_first"):
            assert bound.to_code(helion.Config(**{**base, KEY: policy})) == plain
        streaming = bound.to_code(helion.Config(**{**base, KEY: "streaming"}))
    assert _scalar_global_stores(plain) == 3
    assert streaming.count("_cute_store_scalar_streaming(") == 3
    assert _unhinted(streaming) == _unhinted(plain)


# -- the helpers ---------------------------------------------------------------

# Every element type the helpers store, by width, with each policy (the
# helpers dispatch on the width and the policy, and the floats and bytes
# convert to the stored word on paths of their own).
_HELPER_CASES = [
    ("Float64", "l2_evict_last", 64),
    ("Int64", "streaming", 64),
    ("Float32", "l2_evict_first", 32),
    ("Uint32", "l2_evict_last", 32),
    ("BFloat16", "streaming", 16),
    ("Int16", "l2_evict_first", 16),
    ("Float8E4M3FN", "l2_evict_last", 8),
    ("Uint8", "streaming", 8),
]


class _Operand(NamedTuple):
    """An operand of the helper's assembly: the operation that defines it
    (``argument`` for the function's argument), the one that defines that
    operation's first operand, and the value of a constant."""

    defined_by: str
    source: str | None
    constant: int | None


def _helper_assembly(
    pointer_type: str, value_type: str, policy: str, memspace: str = "gmem"
) -> tuple[list[tuple[str, str, list[_Operand]]], list[object]]:
    """``(assembly, constraints, operands)`` of each inline assembly the
    helper of ``policy`` emits, after canonicalization, for a value of
    ``value_type`` (a function argument) stored through a pointer to
    ``pointer_type`` elements in ``memspace``; and the values the helper
    handed to the pointer's own ``store``."""
    cutlass = pytest.importorskip("cutlass")
    from cutlass._mlir import passmanager
    from cutlass._mlir.dialects import func
    import cutlass.cute as cute

    from helion._compiler.cute import l2_policy
    from helion._compiler.cute._mlir_compat import ir

    plain: list[object] = []
    element = getattr(cutlass, pointer_type)
    space = getattr(cute.AddressSpace, memspace)

    class Pointer:
        dtype = element
        memspace = space
        alignment = 8

        def toint(self, **kwargs: object) -> object:
            return cutlass.Int64(0x10000)

        def store(self, value: object, **kwargs: object) -> None:
            plain.append(value)

    source = getattr(cutlass, value_type)
    helper = getattr(l2_policy, f"store_scalar_{policy}")
    mlir: Any = ir

    def defining(value: Any) -> Any:
        # The function's argument has no defining operation.
        if value.get_name().startswith("%arg"):
            return None
        return mlir.OpResult(value).owner

    def describe(value: Any) -> _Operand:
        operation = defining(value)
        if operation is None:
            return _Operand("argument", None, None)
        name = operation.operation.name
        if name == "arith.constant":
            return _Operand(name, None, operation.attributes["value"].value)
        inner = defining(operation.operands[0])
        return _Operand(
            name, "argument" if inner is None else inner.operation.name, None
        )

    with mlir.Context(), mlir.Location.unknown():
        module = mlir.Module.create()
        with mlir.InsertionPoint(module.body):
            function = func.FuncOp("store", ([source.mlir_type], []))
            block = function.add_entry_block()
        with mlir.InsertionPoint(block):
            helper(Pointer(), source(block.arguments[0]))
            func.ReturnOp([])
        module.operation.verify()
        manager: Any = passmanager
        manager.PassManager.parse("builtin.module(canonicalize)").run(module.operation)
        return [
            (
                mlir.StringAttr(op.attributes["asm_string"]).value,
                mlir.StringAttr(op.attributes["constraints"]).value,
                [describe(operand) for operand in op.operands],
            )
            for op in block.operations
            if op.operation.name == "llvm.inline_asm"
        ], plain


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.parametrize(("dtype", "policy", "width"), _HELPER_CASES)
def test_the_helper_stores_the_elements_bits_with_its_policy(
    dtype: str, policy: str, width: int
) -> None:
    ((text, constraints, operands),), plain = _helper_assembly(dtype, dtype, policy)
    assert not plain
    register = {8: "h", 16: "h", 32: "r", 64: "l"}[width]
    assert operands[0] == _Operand("arith.constant", None, 0x10000)
    if policy == "streaming":
        assert text == f"st.global.cs.b{width} [$0], $1;"
        assert constraints == f"l,{register}"
        assert len(operands) == 2
    else:
        assert text == f"st.global.L2::cache_hint.b{width} [$0], $1, $2;"
        assert constraints == f"l,{register},l"
        assert operands[2] == _Operand("arith.constant", None, DESCRIPTORS[policy])
    # The stored word is the value's own bits: the argument itself for an
    # integer of the width, its bitcast for a float, and a byte widened to
    # the 16-bit register (an fp8 byte bitcast first); nothing converts it
    # numerically.
    bits = operands[1]
    if width == 8:
        expected = "arith.bitcast" if dtype.startswith("Float") else "argument"
        assert bits == _Operand("arith.extui", expected, None)
    elif dtype.startswith(("Int", "Uint")):
        assert bits == _Operand("argument", None, None)
    else:
        assert bits == _Operand("arith.bitcast", "argument", None)


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
def test_the_helper_converts_a_value_as_the_plain_store_does() -> None:
    # A float32 value stored through a float64 pointer is widened first, as
    # ``Pointer.store`` widens it, and then stored as the 64-bit word.
    ((text, _constraints, operands),), plain = _helper_assembly(
        "Float64", "Float32", "l2_evict_last"
    )
    assert not plain
    assert text.startswith("st.global.L2::cache_hint.b64 ")
    assert operands[1] == _Operand("arith.bitcast", "arith.extf", None)


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.parametrize(
    ("pointer_type", "memspace"), [("Boolean", "gmem"), ("Float32", "smem")]
)
def test_other_pointers_take_the_plain_store(pointer_type: str, memspace: str) -> None:
    value_type = "Uint8" if pointer_type == "Boolean" else pointer_type
    assembly, plain = _helper_assembly(
        pointer_type, value_type, "l2_evict_last", memspace
    )
    assert assembly == []
    assert len(plain) == 1


# -- an offline sm_103a compile ------------------------------------------------


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
def test_the_stores_assemble_with_the_policy(tmp_path: Path) -> None:
    from helion._testing import cute_offline
    from helion._testing.cute_epilogue import gb300_render_target

    bound = _producer()
    ptx = {}
    sass = {}
    nvdisasm = sass_check.cutedsl_compat.nvdisasm_path() is not None
    for policy in ("default", *POLICIES):
        source = tmp_path / f"producer_{policy}.py"
        source.write_text(_render(bound, _config(bound, **{KEY: policy})))
        dump = tmp_path / policy
        with _cuda13():
            (cubin,) = cute_offline.offline_cubins(
                source,
                "producer",
                _producer_args(),
                target=gb300_render_target,
                arch="sm_103a",
                num_sm=152,
                ptx_dir=dump,
            )
        ptx[policy] = "\n".join(path.read_text() for path in dump.glob("*.ptx"))
        if nvdisasm:
            sass[policy] = sass_check.disassemble(cubin)
    stores = {
        policy: sorted(re.findall(r"\bst\.global[^\s;]*", text))
        for policy, text in ptx.items()
    }
    assert stores["default"] == ["st.global.b32", "st.global.b64", "st.global.b64"]
    assert stores["streaming"] == [
        "st.global.cs.b32",
        "st.global.cs.b64",
        "st.global.cs.b64",
    ]
    for policy in DESCRIPTORS:
        assert stores[policy] == [
            "st.global.L2::cache_hint.b32",
            "st.global.L2::cache_hint.b64",
            "st.global.L2::cache_hint.b64",
        ]
    if not nvdisasm:
        return
    # The same three stores in SASS: the L2 policies through the fixed
    # descriptor (its high word in a uniform register), streaming as the
    # evict-first form.
    for policy, text in sass.items():
        opcodes = sorted(re.findall(r"\bSTG\.[\w.]*", text))
        if policy == "streaming":
            assert opcodes == ["STG.E.EF", "STG.E.EF.64", "STG.E.EF.64"]
        else:
            assert opcodes == ["STG.E", "STG.E.64", "STG.E.64"]
        for hinted, descriptor in DESCRIPTORS.items():
            assert (f"{descriptor >> 32:#x}" in text) == (policy == hinted)


# -- on a device ---------------------------------------------------------------


@pytest.mark.cuda
@skipIfNotCUDA()
def test_every_policy_stores_the_same_bits() -> None:
    # Ordinary values, both zeros, both infinities and a NaN.
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    x, total, partial = _producer_args(DEVICE)
    x.copy_(torch.randn(x.shape, device=DEVICE, generator=generator))
    x[0, :5] = torch.tensor(
        [0.0, -0.0, float("inf"), -float("inf"), float("nan")], device=DEVICE
    )
    bound = producer.bind((x, total, partial))
    spec = bound.config_spec
    base = dict(spec.default_config())
    # The descriptor policies stay where their descriptor is validated.
    validated = torch.cuda.get_device_capability() == (10, 3) and str(
        torch.version.cuda
    ).startswith("13.")
    results = {}
    sass = {}
    for policy in ("default", *POLICIES):
        config = spec.normalized_config(helion.Config(**{**base, KEY: policy}))
        kept = policy in ("default", "streaming") or validated
        assert config.config[KEY] == (policy if kept else "default")
        total.fill_(7.0)
        partial.fill_(7.0)
        compiled = bound.compile_config(config)
        compiled(x, total, partial)
        torch.cuda.synchronize()
        results[policy] = (
            total.view(torch.int64).clone(),
            partial.view(torch.int32).clone(),
        )
        if sass_check.cutedsl_compat.nvdisasm_path() is not None:
            sass[policy] = "\n".join(
                sass_check.disassemble(cubin)
                for cubin in cute_launcher_cubins(compiled)
            )
    expected = torch.stack([x.double(), (x * 2).double()], dim=-1)
    torch.testing.assert_close(
        results["default"][0].view(torch.float64),
        expected,
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    torch.testing.assert_close(
        results["default"][1].view(torch.float32), x + 1, rtol=0, atol=0, equal_nan=True
    )
    for policy in POLICIES:
        assert torch.equal(results[policy][0], results["default"][0]), policy
        assert torch.equal(results[policy][1], results["default"][1]), policy
    # Where a disassembler runs: the launched kernel stores through the
    # policy's descriptor, or in the evict-first form for streaming.
    for policy, text in sass.items():
        stores = re.findall(r"\bSTG\.[\w.]*", text)
        assert stores
        assert all((".EF" in store) == (policy == "streaming") for store in stores)
        for hinted, descriptor in DESCRIPTORS.items():
            applied = policy == hinted and validated
            assert (f"{descriptor >> 32:#x}" in text) == applied, (policy, hinted)
