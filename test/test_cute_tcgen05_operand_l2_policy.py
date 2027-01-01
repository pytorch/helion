"""``tcgen05_l2_policy_a`` / ``tcgen05_l2_policy_b``: the L2 cache policy of an
operand's TMA loads in the tcgen05 AB pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import cutedsl_compat
from helion._compiler.cute.cute_mma import _InitialPrefetchTmaArgs
from helion._compiler.cute.cute_mma import _tma_copy_ab_src
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_config.seeds import streamed_operand_l2_policies
from helion._compiler.cute.tcgen05_config.seeds import streamed_operand_seed_configs
from helion._compiler.cute.tcgen05_constants import TCGEN05_L2_POLICIES
from helion._compiler.cute.tcgen05_constants import TCGEN05_L2_POLICY_A_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_L2_POLICY_B_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_L2_POLICY_SEARCH_CHOICES
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import batched_gemm
from helion._testing.cute_dense_tcgen05 import bind_bmm
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_dense_tcgen05 import plain_mm
from helion._testing.cute_dense_tcgen05 import scaled_bmm_into
from helion._testing.cute_operand_prologue_kernels import k_gelu_a
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

A = TCGEN05_L2_POLICY_A_CONFIG_KEY
B = TCGEN05_L2_POLICY_B_CONFIG_KEY
FIRST = "_helion_tc_pro.l2_policy_evict_first()"
LAST = "_helion_tc_pro.l2_policy_evict_last()"

# One-CTA tiles launched flat, the static-persistent role-local producer, and
# the 2x2 cluster of CTA pairs whose copies multicast.
FLAT = {
    "block_sizes": [64, 128, 128],
    "pid_type": "flat",
    "tcgen05_ab_stages": 4,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
}
PERSISTENT = {
    "block_sizes": [64, 64, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_ab_stages": 12,
    "tcgen05_acc_stages": 1,
    "tcgen05_c_stages": 2,
    "tcgen05_warp_spec_ab_load_warps": 2,
}
CLUSTER = {
    "block_sizes": [256, 256, 64],
    "pid_type": "persistent_blocked",
    "tcgen05_cta_group": "two",
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 2,
    "tcgen05_ab_stages": 6,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
}


@pytest.fixture
def cpu_codegen() -> Iterator[None]:
    with cpu_codegen_target((10, 3)), forbid_cuda_work():
        yield


def _bind(m: int, n: int, k: int) -> BoundKernel:
    """``plain_mm`` over bf16 operands with an N-major B."""
    return plain_mm._bind_isolated(
        (
            torch.empty((m, k), dtype=torch.bfloat16),
            torch.empty((k, n), dtype=torch.bfloat16),
        )
    )


def _copies(source: str, operand: str) -> list[str]:
    return [
        line.strip()
        for line in source.splitlines()
        if line.strip().startswith(f"cute.copy(tma_atom_{operand},")
    ]


@pytest.mark.usefixtures("cpu_codegen")
@pytest.mark.parametrize(
    "shape,base", [((16, 14336, 4096), FLAT), ((64, 8192, 8192), PERSISTENT)]
)
def test_a_policy_rides_every_tma_copy_of_its_operand(
    shape: tuple[int, int, int], base: dict[str, object]
) -> None:
    bound = _bind(*shape)
    plain = bound.to_code(helion.Config(**base))
    assert "cache_policy" not in plain
    a_copies, b_copies = _copies(plain, "a"), _copies(plain, "b")
    assert a_copies and b_copies
    for key, operand, value, word in (
        (B, "b", "evict_first", FIRST),
        (A, "a", "evict_last", LAST),
        (A, "a", "evict_first", FIRST),
    ):
        source = bound.to_code(helion.Config(**base, **{key: value}))
        other = "a" if operand == "b" else "b"
        # the other operand's copies, and every other line, are the plain ones
        assert _copies(source, other) == _copies(plain, other)
        hinted = _copies(source, operand)
        assert hinted == [
            copy[:-1] + f", cache_policy={word})" for copy in _copies(plain, operand)
        ]
        assert source.replace(f", cache_policy={word}", "") == plain


@pytest.mark.usefixtures("cpu_codegen")
def test_the_policy_follows_the_multicast_mask_of_a_cluster_copy() -> None:
    bound = _bind(256, 32768, 4096)
    plain = bound.to_code(helion.Config(**CLUSTER))
    source = bound.to_code(
        helion.Config(**CLUSTER, **{A: "evict_last", B: "evict_first"})
    )
    a_copies, b_copies = _copies(source, "a"), _copies(source, "b")
    assert a_copies and b_copies
    assert all(
        copy.endswith(f"mcast_mask=tcgen05_a_mcast_mask, cache_policy={LAST})")
        for copy in a_copies
    )
    assert all(
        copy.endswith(f"mcast_mask=tcgen05_b_mcast_mask, cache_policy={FIRST})")
        for copy in b_copies
    )
    stripped = source.replace(f", cache_policy={LAST}", "")
    assert stripped.replace(f", cache_policy={FIRST}", "") == plain


def test_every_tma_copy_form_of_an_operand_carries_its_policy() -> None:
    # (``_tma_copy_a_src`` / ``_tma_copy_b_src``.) The copy forms of the AB
    # pipeline: the plain copies, the paired subtiles' second copies, a
    # members loop's (stacked and member-major), the two-CTA dual-B copies
    # and the second descriptor of a one-CTA dual-B. A config's policy word
    # rides each TMA copy, so none of them ignores it; a ``cp.async`` or
    # ``gather4`` source issues no TMA copy and takes none.
    common = {
        "tma_warp": "tma_warp",
        "tma_producer_state": "ab_prod",
        "tma_pipeline": "ab_pipe",
        "tma_barrier_ptr": "bar",
        "tma_atom_a": "atom_a",
        "tma_gA": "gA",
        "tma_sA": "sA",
        "tma_atom_b": "atom_b",
        "tma_gB": "gB",
        "tma_sB": "sB",
        "tma_a_mcast_mask": "a_mask",
        "tma_b_mcast_mask": "b_mask",
        "is_two_cta": True,
        "use_tma_b_mcast_mask": True,
        "tma_a_cache_policy": "policy_a()",
        "tma_b_cache_policy": "policy_b()",
    }
    members = (("atom_m0", "g_m0", "s_m0"), ("atom_m1", "g_m1", "s_m1"))
    for form, copies_a, copies_b in (
        ({}, 1, 1),
        ({"tma_gA2": "gA2", "tma_sA2": "sA2"}, 2, 1),
        ({"tma_gB2": "gB2", "tma_sB2": "sB2"}, 1, 2),
        ({"member_b": members}, 1, 2),
        ({"member_b": members, "member_select": "member"}, 1, 2),
        ({"member_a": members}, 2, 1),
        ({"member_a": members, "member_select": "member"}, 2, 1),
        (
            {
                "dual_b": True,
                "tma_atom_b2": "atom_b2",
                "tma_gB2": "gB2",
                "tma_sB2": "sB2",
                "dual_b_cta_v": "cta_v",
            },
            1,
            2,
        ),
        ({"tma_desc_ptr_b2": "desc_b2", "tma_gB2": "gB2", "tma_sB2": "sB2"}, 1, 2),
    ):
        source = _tma_copy_ab_src(
            _InitialPrefetchTmaArgs(**common, **form), k_offset="k"
        )
        assert source.count("cute.copy(") == copies_a + copies_b, form
        assert source.count("cache_policy=policy_a())") == copies_a, form
        assert source.count("cache_policy=policy_b())") == copies_b, form
    plain = _tma_copy_ab_src(
        _InitialPrefetchTmaArgs(
            **{**common, "tma_a_cache_policy": None, "tma_b_cache_policy": None}
        ),
        k_offset="k",
    )
    assert "cache_policy" not in plain
    staged = _tma_copy_ab_src(
        _InitialPrefetchTmaArgs(**common, cp_async_a=True, cp_async_b=True),
        k_offset="k",
    )
    assert staged == ""


@pytest.mark.usefixtures("cpu_codegen")
def test_plain_loads_are_the_implicit_default() -> None:
    bound = _bind(16, 14336, 4096)
    config = helion.Config(**FLAT)
    normalized = dict(config.config)
    bound.config_spec.normalize(normalized)
    assert normalized[A] == normalized[B] == "none"
    explicit = helion.Config(**FLAT, **{A: "none", B: "none"})
    assert bound.to_code(explicit) == bound.to_code(config)
    with pytest.raises(InvalidConfig, match=B):
        bound.to_code(helion.Config(**FLAT, **{B: "streaming"}))


@pytest.mark.usefixtures("cpu_codegen")
def test_the_search_draws_the_stream_policy_only() -> None:
    bound = _bind(16, 14336, 4096)
    fields = bound.config_spec._flat_fields()
    for key in (A, B):
        fragment = fields[key]
        assert isinstance(fragment, EnumFragment)
        assert fragment.choices == TCGEN05_L2_POLICIES
        assert fragment.search_choices == TCGEN05_L2_POLICY_SEARCH_CHOICES
        assert fragment.default() == "none"
        assert "evict_last" not in fragment.search_choices
    # an explicit ``evict_last`` survives the flat round trip
    config = helion.Config(**FLAT, **{A: "evict_last", B: "evict_first"})
    with bound.env:
        generator = ConfigGeneration(bound.config_spec)
        flat, canonical = generator.canonicalize_flat(generator.flatten(config))
        assert generator.unflatten(flat) == canonical
    assert canonical.config[A] == "evict_last"
    assert canonical.config[B] == "evict_first"


def _policies(seed: helion.Config) -> tuple[object, object]:
    return seed.config.get(A, "none"), seed.config.get(B, "none")


@pytest.mark.usefixtures("cpu_codegen")
@pytest.mark.parametrize(
    "shape,expected",
    [
        # one tile tall: every panel of B has one reader. The swapped tiles
        # (``tcgen05_swap_ab``) load B as their A: the 16-row one streams it,
        # the 8-row one reads every panel twice.
        (
            (16, 14336, 4096),
            {("none", "evict_first"), ("evict_first", "none"), ("none", "none")},
        ),
        # M = 256: the 256-row pairs stream B, 128-row tiles read it twice
        ((256, 32768, 4096), {("none", "evict_first"), ("none", "none")}),
        # N = 64: the 64-wide tiles stream A, narrower ones read it again
        ((16384, 64, 4096), {("evict_first", "none"), ("none", "none")}),
        # tiles read every panel again
        ((2048, 2048, 4096), {("none", "none")}),
    ],
    ids=["m16", "m256", "n64", "square"],
)
def test_search_seeds_hint_the_operand_their_launch_streams(
    shape: tuple[int, int, int], expected: set[tuple[str, str]]
) -> None:
    bound = _bind(*shape)
    spec = bound.config_spec
    m, n, _ = shape
    seeds = [
        seed
        for seed in (*spec.compiler_seed_configs, *spec.autotune_seed_configs())
        if seed.config.get("tcgen05_ab_stages") is not None
    ]
    assert seeds
    default = spec.compiler_default_config
    for seed in seeds:
        if seed == default:
            # the kernel that runs without autotuning keeps its plain loads
            # (``test_the_promoted_default_stays_a_seed_beside_its_twin``)
            assert _policies(seed) == ("none", "none")
            continue
        bm, bn = seed.block_sizes[0], seed.block_sizes[1]
        width = seed.config.get("tcgen05_tile_n") or bn
        want = (
            "evict_first" if n <= width else "none",
            "evict_first" if m <= bm else "none",
        )
        if seed.config.get("tcgen05_swap_ab"):
            # the kernel's A is the GEMM's B, walked by the N tiles: the
            # policies change places with the operands
            want = want[::-1]
        assert _policies(seed) == want, seed
    assert {_policies(seed) for seed in seeds if seed != default} == expected
    assert _policies(spec.default_config()) == ("none", "none")


@pytest.mark.usefixtures("cpu_codegen")
def test_a_seed_that_names_a_policy_keeps_it() -> None:
    bound = _bind(16, 14336, 4096)
    state = bound.config_spec.tcgen05
    named = helion.Config(**FLAT, **{B: "evict_last"})
    plain = helion.Config(**FLAT)
    out = streamed_operand_seed_configs(state, [named, plain])
    assert out[0] is named
    assert [_policies(seed) for seed in out] == [
        ("none", "evict_last"),
        ("none", "evict_first"),
    ]


@pytest.mark.usefixtures("cpu_codegen")
def test_the_promoted_default_stays_a_seed_beside_its_twin() -> None:
    # The kernel that runs without autotuning loads plainly; the search
    # times that kernel (it defends its title in the final selection) and
    # its twin with the policy.
    bound = _bind(16, 14336, 4096)
    spec = bound.config_spec
    default = spec.compiler_default_config
    assert default is not None
    assert _policies(default) == ("none", "none")
    # (The default swaps the operands: it loads B as its A.)
    assert default.config["tcgen05_swap_ab"] is True
    assert streamed_operand_l2_policies(spec.tcgen05, default.config) == {
        A: "evict_first"
    }
    seeds = spec.compiler_seed_configs
    index = seeds.index(default)
    # (Every seed but the default has the even grid, too.)
    even = {"tcgen05_persistent_grid_rounds": "even"}
    twin = helion.Config.from_dict({**default.config, A: "evict_first", **even})
    assert seeds[index + 1] == twin
    # no other seed that streams B is left plain (a swapped seed loads B as
    # its A, and its 8-row tile, two tiles along M, reads every panel twice)
    for seed in seeds[:index] + seeds[index + 1 :]:
        if seed.config.get("tcgen05_ab_stages") is None:
            continue
        if not seed.config.get("tcgen05_swap_ab"):
            assert _policies(seed) == ("none", "evict_first"), seed
        elif seed.block_sizes[0] >= 16:
            assert _policies(seed) == ("evict_first", "none"), seed
        else:
            assert _policies(seed) == ("none", "none"), seed
    # where the default's tile streams nothing, the list is as it was
    square = _bind(2048, 2048, 4096).config_spec
    assert {_policies(seed) for seed in square.compiler_seed_configs} == {
        ("none", "none")
    }


@pytest.mark.usefixtures("cpu_codegen")
def test_configs_without_a_policy_carrying_copy_are_not_seeded() -> None:
    bound = _bind(16, 14336, 4096)
    state = bound.config_spec.tcgen05
    assert streamed_operand_l2_policies(state, FLAT) == {B: "evict_first"}
    for staging in (
        {"cute_split_k_workspace": True},
        {"tcgen05_grouped_mode": "static"},
    ):
        assert streamed_operand_l2_policies(state, {**FLAT, **staging}) == {}
    # The register-MMA family's packets carry the policy as hinted cp.async,
    # which the launcher's SASS check has to verify: seeded where a
    # disassembler runs, plain where none does.
    register = {
        **FLAT,
        "cute_matmul_family": "warp_mma",
        "block_sizes": [16, 32, 128],
        "cute_warp_mma_stages": 12,
    }
    for disassembler, policies in (("nvdisasm", {B: "evict_first"}), (None, {})):
        with patch.object(cutedsl_compat, "nvdisasm_path", return_value=disassembler):
            assert streamed_operand_l2_policies(state, register) == policies
    # a grouped mode refuses the policy, whatever the kernel's facts
    config = {**FLAT, "tcgen05_grouped_mode": "static", B: "evict_first"}
    with pytest.raises(InvalidConfig, match="requires a dense"):
        bound.config_spec.normalize(dict(config))


@pytest.mark.usefixtures("cpu_codegen")
def test_a_kernel_with_an_operand_prologue_takes_no_policy() -> None:
    # An operand prologue stages its raw operand through copies of its own
    # (``cute_mma._tma_copy_prologue_src``; a TMEM-A ring's take
    # ``tmem_a_evict_first``), which carry no policy word: the policies are
    # no coordinates of such a kernel, no seed of a launch that reads B once
    # names one, and a config that does is refused.
    bound = cpu_bind(
        k_gelu_a,
        (
            torch.empty((256, 4096), dtype=torch.bfloat16),
            torch.empty((4096, 32768), dtype=torch.bfloat16),
        ),
    )
    spec = bound.config_spec
    state = spec.tcgen05
    assert state.prologue_active and state.search_enabled
    assert not surface.operand_l2_policy_admitted(state)
    assert not surface.operand_l2_policy_search_enabled(state)
    seeds = spec.compiler_seed_configs
    assert seeds and {_policies(seed) for seed in seeds} == {("none", "none")}
    with pytest.raises(InvalidConfig, match="requires a dense"):
        spec.normalize({**seeds[0].config, B: "evict_first"})
    state.prologue_active = False
    assert surface.operand_l2_policy_admitted(state)


@pytest.mark.usefixtures("cpu_codegen")
def test_a_proposal_from_outside_the_search_draws_no_evict_last() -> None:
    # An LLM's reply may name whatever normalization accepts; the policy no
    # search draws goes back to the plain loads unless the overrides name it.
    bound = _bind(16, 14336, 4096)
    spec = bound.config_spec
    proposal = helion.Config(**FLAT, **{A: "evict_last", B: "evict_first"})
    with bound.env:
        repaired, returned = spec.search_proposal(proposal)
        kept, unreturned = spec.search_proposal(proposal, {A: "evict_last"})
        searched = helion.Config(**FLAT, **{B: "evict_first"})
        same, nothing = spec.search_proposal(searched)
    assert returned == (A,)
    assert _policies(repaired) == ("none", "evict_first")
    assert unreturned == () and kept is proposal
    assert nothing == () and same is searched
    # An M-major A with 2036-byte K rows fails the TensorMap proof: the
    # search of that GEMM has no policy coordinate, and a proposal's policy
    # on B, whose TMA loads would carry it, goes back to the plain loads.
    unaligned = plain_mm._bind_isolated(
        (
            torch.empty((512, 1018), dtype=torch.bfloat16).T,
            torch.empty((512, 128), dtype=torch.bfloat16),
        )
    )
    spec = unaligned.config_spec
    assert spec.tcgen05.search_enabled
    assert not spec.tcgen05.matmul_inputs_tma_provable
    assert B not in spec._flat_fields()
    proposal = helion.Config.from_dict(
        {**spec.default_config().config, B: "evict_first"}
    )
    with unaligned.env:
        repaired, returned = spec.search_proposal(proposal)
        kept, unreturned = spec.search_proposal(proposal, {B: "evict_first"})
    assert returned == (B,)
    assert _policies(repaired) == ("none", "none")
    assert unreturned == () and kept is proposal


@pytest.mark.usefixtures("cpu_codegen")
def test_the_direct_entry_projection_keeps_a_sampled_policy() -> None:
    # A sample that asks for the FFI direct entry is projected onto that
    # family's one validated seed; the policies it drew survive.
    bound = _bind(256, 32768, 4096)
    spec = bound.config_spec
    (entry,) = [
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("tcgen05_tvm_ffi_launch") is True
    ]
    assert _policies(entry) == ("none", "evict_first")
    with bound.env:
        generator = ConfigGeneration(spec)
        _flat, canonical = generator.canonicalize_flat(generator.flatten(entry))
        sampled = helion.Config.from_dict({**entry.config, A: "evict_first"})
        _flat, both = generator.canonicalize_flat(generator.flatten(sampled))
    assert canonical.config["tcgen05_tvm_ffi_launch"] is True
    assert _policies(canonical) == ("none", "evict_first")
    assert _policies(both) == ("evict_first", "evict_first")
    source = bound.to_code(canonical)
    a_copies, b_copies = _copies(source, "a"), _copies(source, "b")
    assert a_copies and b_copies
    assert all(copy.endswith(f"cache_policy={FIRST})") for copy in b_copies)
    assert not any("cache_policy" in copy for copy in a_copies)


@pytest.mark.usefixtures("cpu_codegen")
def test_the_register_mma_family_keeps_the_policies_its_packets_carry() -> None:
    # The family stages its operands with cp.async: a policy rides the
    # packets as hinted cp.async where the launcher's SASS check can verify
    # them, and is inert without a disassembler, where it returns to the
    # default so equal kernels share one autotune identity.
    bound = _bind(256, 256, 256)
    spec = bound.config_spec
    register = [
        seed
        for seed in spec.autotune_seed_configs()
        if seed.config.get("cute_matmul_family") == "warp_mma"
    ]
    assert register
    for disassembler, kept in (("nvdisasm", "evict_first"), (None, "none")):
        with (
            bound.env,
            patch.object(cutedsl_compat, "nvdisasm_path", return_value=disassembler),
        ):
            generator = ConfigGeneration(spec)
            for seed in register:
                # 256 rows in 16- to 64-row tiles: no operand is a stream
                assert _policies(seed) == ("none", "none")
                sampled = helion.Config.from_dict(
                    {**seed.config, A: "evict_first", B: "evict_first"}
                )
                _flat, canonical = generator.canonicalize_flat(
                    generator.flatten(sampled)
                )
                assert _policies(canonical) == (kept, kept)
    with patch.object(cutedsl_compat, "nvdisasm_path", return_value="nvdisasm"):
        hinted = bound.to_code(
            helion.Config.from_dict({**register[0].config, B: "evict_last"})
        )
    assert "wm_pol_b = _helion_warp_mma.l2_policy_evict_last()" in hinted
    assert "wm_pol_a" not in hinted
    assert hinted.count("cp_async_16_l2(") and hinted.count("cp_async_16(")
    assert "._helion_cute_sass_checks = ('hinted_cp_async',)" in hinted
    with patch.object(cutedsl_compat, "nvdisasm_path", return_value=None):
        plain = bound.to_code(
            helion.Config.from_dict({**register[0].config, B: "evict_last"})
        )
    assert "cp_async_16_l2(" not in plain and "_helion_cute_sass_checks" not in plain
    assert plain == bound.to_code(register[0])


HINTS = "load_eviction_policies"
HINT = "cache_policy=_cute_tma_l2_evict_first()"


@pytest.mark.usefixtures("cpu_codegen")
def test_a_batched_gemm_names_a_policy_or_a_hint() -> None:
    # A batch's TMA copies also take the cache hint that
    # ``load_eviction_policies`` names (``cute_mma._tma_cache_keywords``),
    # and one copy takes one ``cache_policy``: a config names a policy or
    # such a hint, and the search of a batch draws the hint alone.
    bound = bind_bmm((16, 512, 768, 1024), torch.bfloat16)
    spec = bound.config_spec
    assert surface.batched_tma_hints(spec.tcgen05)
    fields = spec._flat_fields()
    assert A not in fields and B not in fields
    assert HINTS in fields
    seeds = [*spec.compiler_seed_configs, *spec.autotune_seed_configs()]
    assert seeds
    assert {_policies(seed) for seed in seeds} == {("none", "none")}
    base: dict[str, object] = {
        "block_sizes": [1, 128, 128, 64],
        "pid_type": "persistent_blocked",
        "tcgen05_cta_group": "two",
        "tcgen05_cluster_m": 2,
        "tcgen05_ab_stages": 13,
    }
    # A policy rides the copies of its operand, beside no hint and beside
    # one that no TMA copy takes (an L1 priority).
    for hinted in ({}, {HINTS: ["first", "first"]}):
        source = bound.to_code(helion.Config(**base, **{A: "evict_last"}, **hinted))
        a_copies, b_copies = _copies(source, "a"), _copies(source, "b")
        assert a_copies and b_copies
        assert all(copy.endswith(f"cache_policy={LAST})") for copy in a_copies)
        assert not any("cache_policy" in copy for copy in b_copies)
    # So does a hint.
    source = bound.to_code(helion.Config(**base, **{HINTS: ["streaming", ""]}))
    a_copies, b_copies = _copies(source, "a"), _copies(source, "b")
    assert a_copies and b_copies
    assert all(HINT in copy for copy in a_copies)
    assert not any("cache_policy" in copy for copy in b_copies)
    # Both, on one operand or on two, are refused, and the fix pass keeps
    # the hint.
    for key in (A, B):
        for hinted in (["streaming", ""], ["", "streaming"], ["l2_last", ""]):
            config = {**base, key: "evict_first", HINTS: list(hinted)}
            with pytest.raises(InvalidConfig, match="load_eviction_policies hint"):
                spec.normalize(dict(config))
            spec.normalize(config, _fix_invalid=True)
            assert config[key] == "none"
            assert config[HINTS] == hinted
    with bound.env:
        generator = ConfigGeneration(spec)
        # No draw of the search names a policy.
        for _ in range(50):
            drawn = generator.unflatten(generator.random_flat())
            assert _policies(drawn) == ("none", "none")
        # A proposal's policy goes back to the plain loads.
        proposal = helion.Config.from_dict(
            {**spec.default_config().config, B: "evict_first"}
        )
        repaired, returned = spec.search_proposal(proposal)
    assert returned == (B,)
    assert _policies(repaired) == ("none", "none")


@helion.kernel(backend="cute", static_shapes=True)
def _shared_matrix_bmm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, m, k = x.size()
    n = w.size(1)
    out = torch.empty([batch, m, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_b, tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _two_batched_gemms(
    a: torch.Tensor, b0: torch.Tensor, b1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, m, k = a.size()
    n = b0.size(2)
    c0 = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    c1 = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b0[tile_b, tile_k, tile_n]
            )
        c0[tile_b, tile_m, tile_n] = acc.to(a.dtype)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b1[tile_b, tile_k, tile_n]
            )
        c1[tile_b, tile_m, tile_n] = acc.to(a.dtype)
    return c0, c1


def _bf16(*shape: int) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.bfloat16)


@pytest.mark.usefixtures("cpu_codegen")
@pytest.mark.parametrize(
    "bind,hinted",
    [
        # two batched GEMMs in two tile loops: the launches' copies take the
        # hint, and the search does not draw it
        (
            lambda: _two_batched_gemms.bind(
                (_bf16(2, 1024, 8192), _bf16(2, 8192, 1024), _bf16(2, 8192, 1024))
            ),
            True,
        ),
        # one shared matrix: no copy takes a hint
        (
            lambda: _shared_matrix_bmm.bind((_bf16(16, 512, 1024), _bf16(1024, 768))),
            False,
        ),
    ],
    ids=["two-gemms", "shared-matrix"],
)
def test_a_batch_whose_search_draws_no_hint_keeps_the_policies(
    bind: Callable[[], BoundKernel], hinted: bool
) -> None:
    # The policies stay coordinates of the search and legal in a config; a
    # config that names one beside a hint is refused exactly where a TMA
    # copy of the kernel takes the hint.
    bound = bind()
    spec = bound.config_spec
    assert surface.batched_tma_hints(spec.tcgen05) is hinted
    fields = spec._flat_fields()
    assert A in fields and B in fields
    assert HINTS not in fields
    base = dict(spec.default_config().config)
    slots = spec.load_eviction_policies.length
    assert f"cache_policy={FIRST}" in bound.to_code(
        helion.Config.from_dict({**base, A: "evict_first"})
    )
    streaming = bound.to_code(
        helion.Config.from_dict({**base, HINTS: ["streaming"] * slots})
    )
    assert (HINT in streaming) is hinted
    for key in (A, B):
        for slot in range(slots):
            hints = ["streaming" if i == slot else "" for i in range(slots)]
            config = {**base, key: "evict_first", HINTS: list(hints)}
            if not hinted:
                spec.normalize(dict(config))
                source = bound.to_code(helion.Config.from_dict(config))
                assert f"cache_policy={FIRST}" in source and HINT not in source
                continue
            with pytest.raises(InvalidConfig, match="load_eviction_policies hint"):
                spec.normalize(dict(config))
            spec.normalize(config, _fix_invalid=True)
            assert config[key] == "none"
            assert config[HINTS] == hints


@pytest.mark.usefixtures("cpu_codegen")
def test_a_batch_with_a_third_load_draws_the_hint_of_its_matrices() -> None:
    # Two rank-3 operands and a third load (a mask, a residual): the search
    # draws the hint for the matrices' two slots, so the policies leave the
    # surface as beside any drawn hint; a row keeps its hint on those slots,
    # and a policy the overrides name takes it off the copies.
    bound = helion.kernel(scaled_bmm_into.fn, backend="cute", static_shapes=True).bind(
        (_bf16(32, 512, 512), _bf16(32, 512, 512), _bf16(512, 512), _bf16(32, 512, 512))
    )
    spec = bound.config_spec
    assert surface.batched_tma_hints(spec.tcgen05)
    fields = spec._flat_fields()
    assert A not in fields and B not in fields and HINTS in fields
    assert spec.load_eviction_policies.length == 3
    row = helion.Config.from_dict(
        {**spec.default_config().config, HINTS: ["streaming"] * 3}
    )
    with (
        bound.env,
        patch.object(cutedsl_compat, "nvdisasm_path", return_value="nvdisasm"),
    ):
        flat = ConfigGeneration(spec).flatten(row)
        drawn = ConfigGeneration(spec).unflatten(list(flat)).config
        pinned = ConfigGeneration(spec, overrides={B: "evict_first"}).unflatten(flat)
        spec.normalize(dict(pinned.config))
    assert drawn[HINTS] == ["streaming", "streaming", ""]
    assert not any(pinned.config.get(HINTS, ()))
    assert _policies(pinned) == ("none", "evict_first")
    # An explicit config: a policy alone renders on the copies; beside a
    # hint in any slot, the third load's among them, which is no operand's,
    # it is refused, and the fix pass resets the policy and keeps the hint.
    base = dict(spec.default_config().config)
    assert f"cache_policy={FIRST}" in bound.to_code(
        helion.Config.from_dict({**base, A: "evict_first"})
    )
    for key in (A, B):
        for slot in range(3):
            hints = ["streaming" if i == slot else "" for i in range(3)]
            config = {**base, key: "evict_first", HINTS: list(hints)}
            with pytest.raises(InvalidConfig, match="load_eviction_policies hint"):
                spec.normalize(dict(config))
            spec.normalize(config, _fix_invalid=True)
            assert config[key] == "none"
            assert config[HINTS] == hints


@pytest.mark.usefixtures("cpu_codegen")
def test_the_register_mma_family_takes_a_policy_beside_a_batch_hint() -> None:
    # The family's packets of a batch carry the policy and take no hint of
    # ``load_eviction_policies``: its config may name both, where the
    # tcgen05 family's config of the same kernel may not.
    bound = bind_bmm((2, 256, 256, 256), torch.bfloat16)
    spec = bound.config_spec
    assert surface.batched_tma_hints(spec.tcgen05)
    register = [
        seed
        for seed in spec.autotune_seed_configs()
        if seed.config.get("cute_matmul_family") == "warp_mma"
    ]
    assert register
    both = {B: "evict_first", HINTS: ["streaming", "streaming"]}
    with patch.object(cutedsl_compat, "nvdisasm_path", return_value="nvdisasm"):
        config = helion.Config.from_dict({**register[0].config, **both})
        spec.normalize(config)
        assert _policies(config) == ("none", "evict_first")
        source = bound.to_code(config)
        assert "wm_pol_b = _helion_warp_mma.l2_policy_evict_first()" in source
        assert "cache_policy" not in source
        with pytest.raises(InvalidConfig, match="load_eviction_policies hint"):
            spec.normalize({**spec.default_config().config, **both})


FAMILY = "cute_matmul_family"
REGISTER_KNOBS = "cute_warp_mma_"


@pytest.mark.usefixtures("cpu_codegen")
def test_a_small_batch_searches_the_policies_of_the_register_mma_family() -> None:
    # A batch small enough for the register-MMA family draws both words:
    # the hint that the tcgen05 family's TMA copies take, and the policies
    # that the register family's packets carry, which take no hint. Each
    # row of the search names the one its loads take.
    bound = bind_bmm((2, 256, 256, 256), torch.bfloat16)
    spec = bound.config_spec
    seeds = spec.autotune_seed_configs()
    register = next(s for s in seeds if s.config.get(FAMILY) == "warp_mma")
    tcgen05 = next(s for s in seeds if s.config.get(FAMILY, "tcgen05") == "tcgen05")
    with patch.object(cutedsl_compat, "nvdisasm_path", return_value=None):
        # Packets that cannot be verified carry no policy: no coordinate.
        fields = spec._flat_fields()
        assert A not in fields and B not in fields and HINTS in fields
    with (
        bound.env,
        patch.object(cutedsl_compat, "nvdisasm_path", return_value="nvdisasm"),
    ):
        fields = spec._flat_fields()
        assert A in fields and B in fields and HINTS in fields
        family = fields[FAMILY]
        assert isinstance(family, EnumFragment) and "warp_mma" in family.choices
        generator = ConfigGeneration(spec)

        def start(seed: helion.Config, **named: object) -> helion.Config:
            flat, row = generator.canonicalize_flat(
                generator.flatten(helion.Config.from_dict({**seed.config, **named}))
            )
            assert generator.unflatten(flat) == row
            return row

        # A seed of the register family keeps its policies and no hint.
        both = {A: "evict_first", B: "evict_first"}
        winner = start(register, **both, **{HINTS: ["streaming", "streaming"]})
        assert winner.config[FAMILY] == "warp_mma"
        assert _policies(winner) == ("evict_first", "evict_first")
        assert not winner.config.get(HINTS)
        assert winner == start(register, **both)
        # A seed of the tcgen05 family keeps its hint and no policy.
        for hint in ([], ["streaming", ""], ["", "streaming"]):
            row = start(tcgen05, **both, **{HINTS: list(hint)})
            assert row.config.get(FAMILY, "tcgen05") == "tcgen05"
            assert _policies(row) == ("none", "none")
            assert row.config.get(HINTS, []) == hint
            assert row == start(tcgen05, **{HINTS: list(hint)})
        for _ in range(50):
            drawn = generator.unflatten(generator.random_flat())
            if drawn.config.get(FAMILY) == "warp_mma":
                assert not any(drawn.config.get(HINTS, ()))
            else:
                assert _policies(drawn) == ("none", "none")
        # A proposal is held to the same rows, unless the overrides name
        # the policy.
        proposal = helion.Config.from_dict({**tcgen05.config, B: "evict_first"})
        repaired, returned = spec.search_proposal(proposal)
        assert returned == (B,)
        assert _policies(repaired) == ("none", "none")
        kept, unreturned = spec.search_proposal(proposal, {B: "evict_first"})
        assert unreturned == () and kept is proposal
        ours = helion.Config.from_dict({**register.config, B: "evict_first"})
        same, nothing = spec.search_proposal(ours)
        assert nothing == () and same is ours
        # Under an overridden hint the family's row keeps its policies:
        # its packets carry them beside a hint they do not take.
        pinned = ConfigGeneration(spec, overrides={HINTS: ["streaming", ""]})
        held = pinned.unflatten(generator.flatten(winner))
        assert _policies(held) == ("evict_first", "evict_first")
        assert held.config[HINTS] == ["streaming", ""]
        unhinted = start(register)
    with patch.object(cutedsl_compat, "nvdisasm_path", return_value="nvdisasm"):
        source = bound.to_code(winner)
        plain = bound.to_code(unhinted)
    assert "wm_pol_a = _helion_warp_mma.l2_policy_evict_first()" in source
    assert "wm_pol_b = _helion_warp_mma.l2_policy_evict_first()" in source
    assert "cache_policy" not in source
    assert "wm_pol_" not in plain


@pytest.mark.usefixtures("cpu_codegen")
@pytest.mark.parametrize(
    "bind,overrides",
    [
        (lambda: bind_bmm((16, 512, 768, 1024), torch.bfloat16), {B: "evict_first"}),
        (lambda: bind_bmm((2, 256, 256, 256), torch.bfloat16), {B: "evict_first"}),
        # two batched GEMMs in two tile loops: the search draws the policies
        (
            lambda: _two_batched_gemms.bind(
                (_bf16(2, 1024, 8192), _bf16(2, 8192, 1024), _bf16(2, 8192, 1024))
            ),
            {HINTS: ["streaming", "", "", ""]},
        ),
    ],
    ids=["policy-beside-the-menu", "policy-beside-both", "hint-beside-the-policies"],
)
def test_an_overridden_cache_policy_holds_for_every_row_of_a_batch(
    bind: Callable[[], BoundKernel], overrides: dict[str, object]
) -> None:
    # One copy takes one cache policy: a row that drew the other spelling
    # beside the override's gives it up, where it would be refused.
    bound = bind()
    spec = bound.config_spec
    other: dict[str, object] = (
        {A: "evict_first", B: "evict_first"}
        if HINTS in overrides
        else {HINTS: ["streaming"] * spec.load_eviction_policies.length}
    )
    row = helion.Config.from_dict({**spec.default_config().config, **other})
    with (
        bound.env,
        patch.object(cutedsl_compat, "nvdisasm_path", return_value="nvdisasm"),
    ):
        unpinned = ConfigGeneration(spec)
        flat = unpinned.flatten(row)
        drawn = unpinned.unflatten(list(flat)).config
        assert all(drawn[key] == value for key, value in other.items())
        config = ConfigGeneration(spec, overrides=overrides).unflatten(flat).config
        spec.normalize(dict(config))
    assert all(config[key] == value for key, value in overrides.items())
    if HINTS in overrides:
        assert (config[A], config[B]) == ("none", "none")
        return
    assert not any(config.get(HINTS, ()))
    assert config.get(A, "none") == "none"
    # The hint as one string for every load, as a config from outside the
    # flat fields may spell it (an LLM's proposal).
    spelled = helion.Config.from_dict(
        {**spec.default_config().config, HINTS: "streaming"}
    )
    with (
        bound.env,
        patch.object(cutedsl_compat, "nvdisasm_path", return_value="nvdisasm"),
    ):
        with pytest.raises(InvalidConfig, match="one copy takes one cache policy"):
            spec.normalize({**spelled.config, **overrides})
        layered = ConfigGeneration(spec, overrides=overrides).layer_overrides(spelled)
        # (an L1 priority is no hint of the copies and stays)
        first = ConfigGeneration(spec, overrides=overrides).layer_overrides(
            helion.Config.from_dict({**spelled.config, HINTS: "first"})
        )
    assert all(layered.config[key] == value for key, value in overrides.items())
    assert not repair._names_staged_load_hint(layered.config)
    assert all(first.config[key] == value for key, value in overrides.items())
    assert first.config[HINTS] == "first"


@pytest.mark.usefixtures("cpu_codegen")
@pytest.mark.parametrize("family", ["tcgen05", "warp_mma"])
def test_an_overridden_family_leaves_each_row_its_one_cache_word(family: str) -> None:
    # Overrides settle a row's family behind the fix pass. A register-MMA
    # row that they hand to the tcgen05 family gives up its policies, and a
    # tcgen05 row that they hand to the register-MMA family its hint: the
    # row names the word its family's loads take and is a fixed point.
    bound = bind_bmm((4, 64, 64, 64), torch.bfloat16)
    spec = bound.config_spec
    seeds = spec.autotune_seed_configs()
    register = next(s for s in seeds if s.config.get(FAMILY) == "warp_mma")
    tcgen05 = next(s for s in seeds if s.config.get(FAMILY, "tcgen05") == "tcgen05")
    both = {A: "evict_first", B: "evict_first"}
    hints = ["streaming", "streaming"]
    with (
        bound.env,
        patch.object(cutedsl_compat, "nvdisasm_path", return_value="nvdisasm"),
    ):
        unpinned = ConfigGeneration(spec)
        pinned = ConfigGeneration(spec, overrides={FAMILY: family})
        ours = unpinned.flatten(helion.Config.from_dict({**register.config, **both}))
        theirs = unpinned.flatten(
            helion.Config.from_dict({**tcgen05.config, HINTS: hints})
        )
        assert _policies(unpinned.unflatten(list(ours))) == tuple(both.values())
        assert unpinned.unflatten(list(theirs)).config[HINTS] == hints
        held = 0
        for flat in (ours, theirs, *(unpinned.random_flat() for _ in range(60))):
            try:
                again, row = pinned.canonicalize_flat(list(flat))
            except InvalidConfig:
                # (a tile or schedule the other family cannot run)
                continue
            held += 1
            assert row.config[FAMILY] == family
            if family == "warp_mma":
                assert not any(row.config.get(HINTS, ()))
            else:
                assert _policies(row) == ("none", "none")
            # A fixed point, but for the register family's own knobs
            # (``cute_warp_mma_*``) on a tcgen05 row: they are inert there
            # (one source) and pinned when the row's flat form is decoded,
            # as on origin/main.
            back = pinned.unflatten(again).config
            own = REGISTER_KNOBS if family == "tcgen05" else "\0"
            assert {k: v for k, v in back.items() if not k.startswith(own)} == {
                k: v for k, v in row.config.items() if not k.startswith(own)
            }
        assert held >= 10
        # A policy or a hint that the overrides name beside the family stays.
        word = both if family == "tcgen05" else {HINTS: hints}
        named = ConfigGeneration(spec, overrides={FAMILY: family, **word})
        flat, row = named.canonicalize_flat(list(ours))
        assert all(row.config[key] == value for key, value in word.items())
        if family == "tcgen05":
            assert not any(row.config.get(HINTS, ()))
        else:
            assert _policies(row) == tuple(both.values())
            assert named.unflatten(flat) == row
        # A proposal is judged by the family the overrides name.
        proposal = helion.Config.from_dict({**register.config, **both})
        repaired, returned = spec.search_proposal(proposal, {FAMILY: family})
        if family == "tcgen05":
            assert {A, B} <= set(returned)
            assert _policies(repaired) == ("none", "none")
        else:
            assert not {A, B} & set(returned)
            assert _policies(repaired) == tuple(both.values())


@pytest.mark.usefixtures("cpu_codegen")
def test_the_lowering_refuses_a_policy_beside_a_hint_on_its_copies() -> None:
    # Normalization judges by a count of the kernel's loads of rank 3 or
    # more (``batched_tma_hints``), not by the copies that a config's
    # lowering issues; where the count misses a batch, the lowering refuses
    # the pair by the copies' own condition.
    bound = bind_bmm((16, 512, 768, 1024), torch.bfloat16)
    spec = bound.config_spec
    config = helion.Config(
        block_sizes=[1, 128, 128, 64],
        pid_type="persistent_blocked",
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_ab_stages=13,
        **{B: "evict_first", HINTS: ["streaming", ""]},
    )
    with patch.object(surface, "batched_tma_hints", return_value=False):
        spec.normalize(helion.Config.from_dict(dict(config.config)))
        with pytest.raises(InvalidConfig, match="one copy takes one cache policy"):
            bound.to_code(config)


@pytest.mark.usefixtures("cpu_codegen")
def test_a_grouped_gemm_takes_no_policy() -> None:
    grouped = import_example("grouped_gemm").grouped_gemm_jagged
    kernel = helion.kernel(
        grouped.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
    )
    bound = kernel._bind_isolated(
        (
            torch.empty(640, 256, dtype=torch.bfloat16),
            torch.empty(256, 128, dtype=torch.bfloat16),
            torch.tensor([0, 64, 192, 384, 640], dtype=torch.int32),
        )
    )
    spec = bound.config_spec
    assert spec.tcgen05.search_enabled
    assert spec.tcgen05.grouped_worklist_smem_facts is not None
    fields = spec._flat_fields()
    assert A not in fields and B not in fields
    for seed in (*spec.compiler_seed_configs, *spec.autotune_seed_configs()):
        assert _policies(seed) == ("none", "none")
    config = dict(spec.default_config().config)
    config[B] = "evict_first"
    with pytest.raises(InvalidConfig, match="requires a dense"):
        spec.normalize(dict(config))
    spec.normalize(config, _fix_invalid=True)
    assert config[B] == "none"


@pytest.mark.usefixtures("cpu_codegen")
def test_a_kernel_without_tcgen05_refuses_the_policy() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.shape):
            out[tile] = x[tile] + y[tile]
        return out

    bound = add._bind_isolated((torch.empty(64, 64), torch.empty(64, 64)))
    spec = bound.config_spec
    assert A not in spec._flat_fields()
    config = dict(spec.default_config().config)
    with pytest.raises(InvalidConfig, match="tcgen05-enabled"):
        spec.normalize({**config, B: "evict_first"})
    # the inert default a config carries over from a GEMM is dropped
    carried = {**config, B: "none"}
    spec.normalize(carried)
    assert B not in carried


def _require_tcgen05_bf16() -> None:
    if not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("tcgen05 F16/BF16 MMA is not supported on this machine")


def _run(
    bound: BoundKernel, args: tuple[torch.Tensor, ...], **values: object
) -> torch.Tensor:
    config = helion.Config(**values)
    bound.config_spec.normalize(config)
    out = bound.compile_config(config, allow_print=False)(*args)
    torch.cuda.synchronize()
    return out


@skipIfNotCUDA()
@pytest.mark.cuda
@pytest.mark.parametrize(
    "shape,base",
    [
        ((16, 1536, 1024), FLAT),
        ((64, 1024, 2048), PERSISTENT),
        ((256, 2048, 1024), CLUSTER),
    ],
    ids=["flat", "persistent", "cluster"],
)
def test_hinted_loads_store_the_bits_of_the_plain_ones(
    shape: tuple[int, int, int], base: dict[str, object]
) -> None:
    _require_tcgen05_bf16()
    m, n, k = shape
    generator = torch.Generator().manual_seed(20261206)
    a = torch.randn((m, k), generator=generator, dtype=torch.bfloat16).to(DEVICE)
    b = torch.randn((k, n), generator=generator, dtype=torch.bfloat16).to(DEVICE)
    kernel = helion.kernel(
        plain_mm.fn, backend="cute", static_shapes=True, autotune_effort="full"
    )
    bound = kernel._bind_isolated((a, b))
    plain = _run(bound, (a, b), **base)
    reference = (a.float() @ b.float()).to(torch.bfloat16)
    torch.testing.assert_close(plain, reference, rtol=1e-2, atol=1e-1)
    for policies in (
        {B: "evict_first"},
        {A: "evict_first"},
        {A: "evict_last", B: "evict_first"},
        {A: "evict_last", B: "evict_last"},
    ):
        assert torch.equal(_run(bound, (a, b), **base, **policies), plain), policies


@skipIfNotCUDA()
@pytest.mark.cuda
def test_hinted_batched_loads_store_the_bits_of_the_plain_ones() -> None:
    _require_tcgen05_bf16()
    generator = torch.Generator().manual_seed(20261206)
    a = torch.randn((4, 256, 512), generator=generator, dtype=torch.bfloat16).to(DEVICE)
    b = torch.randn((4, 512, 384), generator=generator, dtype=torch.bfloat16).to(DEVICE)
    kernel = helion.kernel(
        batched_gemm, backend="cute", static_shapes=True, autotune_effort="full"
    )
    bound = kernel._bind_isolated((a, b))
    base: dict[str, object] = {
        "block_sizes": [1, 128, 128, 64],
        "pid_type": "persistent_blocked",
        "tcgen05_cta_group": "two",
        "tcgen05_cluster_m": 2,
        "tcgen05_ab_stages": 8,
    }
    plain = _run(bound, (a, b), **base)
    reference = torch.bmm(a.float(), b.float()).to(torch.bfloat16)
    torch.testing.assert_close(plain, reference, rtol=1e-2, atol=1e-1)
    hinted = _run(bound, (a, b), **base, **{A: "evict_last", B: "evict_first"})
    assert torch.equal(hinted, plain)


@skipIfNotCUDA()
@pytest.mark.cuda
@pytest.mark.parametrize("shared", [False, True], ids=["scaled", "shared-matrix"])
def test_hinted_loads_of_a_batch_without_a_searched_hint_store_the_plain_bits(
    shared: bool,
) -> None:
    # Batches whose config names a policy and no hint: two rank-3 operands
    # beside a mask (its search draws the hint in the policies' place) and
    # one shared matrix (its search draws the policies). Each kernel's own
    # default config is the plain launch.
    _require_tcgen05_bf16()
    generator = torch.Generator().manual_seed(20261223)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16).to(DEVICE)

    a = randn(4, 256, 512)
    if shared:
        w = randn(512, 384)
        args: tuple[torch.Tensor, ...] = (a, w)
        reference = torch.matmul(a.float(), w.float())
        fn = _shared_matrix_bmm.fn
    else:
        b, mask = randn(4, 512, 384), randn(256, 384)
        out = torch.empty((4, 256, 384), dtype=torch.bfloat16, device=DEVICE)
        args = (a, b, mask, out)
        reference = torch.bmm(a.float(), b.float()) * 0.125 + mask.float()
        fn = scaled_bmm_into.fn
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    bound = kernel._bind_isolated(args)
    base = dict(bound.config_spec.default_config().config)

    def run(**policies: object) -> torch.Tensor:
        if not shared:
            # A launch that stored nothing must not pass on the last one's
            # values.
            args[-1].fill_(float("nan"))
        result = _run(bound, args, **{**base, **policies})
        return result if shared else args[-1].clone()

    plain = run()
    torch.testing.assert_close(
        plain, reference.to(torch.bfloat16), rtol=1e-2, atol=1e-1
    )
    for policies in (
        {B: "evict_first"},
        {A: "evict_first"},
        {A: "evict_last", B: "evict_first"},
    ):
        source = bound.to_code(helion.Config.from_dict({**base, **policies}))
        assert "cache_policy=" in source
        assert torch.equal(run(**policies), plain), policies
