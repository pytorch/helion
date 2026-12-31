"""Cache hints on the packets that replace 2-byte element loads after lowering.

A bf16, fp16 or int16 element load has no ``cute.arch.load`` placeholder to
carry the ``load_eviction_policies`` value of its slot: its scalar load
lowers to ``nvvm.load.ext``, which rejects cache modifiers.  The passes that
load such element loads' values as packets after lowering (the lane
vectorizer of ``affine_vector_io``, the literal-offset merge, the staged-load
image fill) give the packet the hint every load of its tensor names, as the
packets of the load lowering carry their slot's: an L1 priority or the
streaming operator as a ``cute.arch.load`` keyword, an L2 policy through its
helper, a predicated packet's as its priority argument.  A tensor whose
loads name different hints, or none, keeps plain packets.  CPU code
generation.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_element_load_hints import bound_components
from helion._testing.cute_element_load_hints import policy_config
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _scale_bias(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    # A flat tile over [rows, C]: the per-channel w and b are read at
    # ``flat % C``, element loads the lane vectorizer loads as packets.
    for tile_y, tile_x in hl.tile([x.size(0), x.size(1)]):
        v = x[tile_y, tile_x].to(torch.float32)
        out[tile_y, tile_x] = (v * w[tile_x] + b[tile_x]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _spelled_scale_bias(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    # ``w``'s load spells out its policy (it owns no load slot).
    for tile_y, tile_x in hl.tile([x.size(0), x.size(1)]):
        v = x[tile_y, tile_x].to(torch.float32)
        scale = hl.load(w, [tile_x], eviction_policy="evict_last")
        out[tile_y, tile_x] = (v * scale + b[tile_x]).to(out.dtype)


def _cat_channel_sums(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    c0: hl.constexpr,
    c1: hl.constexpr,
    hw: hl.constexpr,
) -> None:
    # The channel sums of cat([a, b], 1) of two NCHW parts: each part's
    # packet loads predicated, under its part's mask.
    for tile_x in hl.tile(c0 + c1):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(a.size(0) // c0):
            first = (tile_x.index < c0).reshape([tile_x, 1])
            run = (tile_r.index // hw) * hw
            va = hl.load(
                a,
                [hw * tile_x.index.reshape([tile_x, 1]) + c0 * run + tile_r.index % hw],
                extra_mask=first,
            )
            vb = hl.load(
                b,
                [
                    hw * (tile_x.index.reshape([tile_x, 1]) - c0)
                    + c1 * run
                    + tile_r.index % hw
                ],
                extra_mask=~first,
            )
            acc = acc + torch.sum(torch.where(first, va, vb).to(torch.float32), -1)
        out[tile_x] = acc


_CAT_SUMS = helion.kernel(_cat_channel_sums, backend="cute", static_shapes=True)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy3d(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = x[tile_z, tile_y, tile_x]


# A flat tile of 4096 elements: 128 threads of four 8-element vectors.
_FLAT = {
    "block_sizes": [128, 32],
    "flatten_loops": [True],
    "num_threads": [8, 16],
    "cute_vector_widths": [1, 8],
}
# The store side of a transposing copy's [1, 64, 64] tile, its x tile staged.
_STAGED = {
    "block_sizes": [1, 64, 64],
    "num_threads": [1, 16, 8],
    "cute_vector_widths": [1, 1, 8],
    "cute_staged_load": True,
}
_BOUND: dict[tuple[str, torch.dtype], BoundKernel[object]] = {}


@pytest.fixture(autouse=True)
def _gb300_shared_memory() -> Iterator[None]:
    with (
        cpu_render_target(reduction_smem_budget_bytes=232448),
        patch(
            "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
            return_value=232448,
        ),
    ):
        yield


def _bound(name: str, dtype: torch.dtype) -> BoundKernel[object]:
    """Each kernel bound on CPU once per module run, its 2-byte tensors of
    ``dtype``."""
    key = (name, dtype)
    if key not in _BOUND:
        if name == "cat":
            c0, c1, hw = 4, 2, 196
            a = torch.empty(3 * c0 * hw, dtype=dtype)
            b = torch.empty(3 * c1 * hw, dtype=dtype)
            _BOUND[key] = cpu_bind(_CAT_SUMS, (a, b, torch.empty(c0 + c1), c0, c1, hw))
        elif name == "copy":
            x = torch.empty(2, 192, 128, dtype=dtype).transpose(1, 2)
            _BOUND[key] = cpu_bind(_copy3d, (x, torch.empty(2, 128, 192, dtype=dtype)))
        else:
            x = torch.empty(4096, 32, dtype=torch.bfloat16)
            kernel = _spelled_scale_bias if name == "spelled" else _scale_bias
            operands = (torch.empty(32, dtype=dtype), torch.empty(32, dtype=dtype))
            _BOUND[key] = cpu_bind(kernel, (x, *operands, torch.empty_like(x)))
    return _BOUND[key]


def _code(name: str, dtype: torch.dtype, config: dict[str, object]) -> str:
    bound = _bound(name, dtype)
    return bound.to_code(
        bound.config_spec.normalized_config(helion.Config.from_dict(config))
    )


def _packets(code: str, prefix: str) -> dict[str, list[str]]:
    """Tensor name -> the right-hand sides of the ``prefix*`` packet loads of
    its elements."""
    found: dict[str, list[str]] = {}
    for value in re.findall(rf"^\s*{prefix}\w* = (.*)$", code, re.MULTILINE):
        tensor = re.search(r"\((\w+)\.iterator", value)
        assert tensor is not None, value
        found.setdefault(tensor.group(1), []).append(value)
    return found


def _without(code: str, prefix: str) -> list[str]:
    """The lines of ``code`` but its ``prefix*`` packet loads and the imports
    of the load helpers."""
    return [
        line
        for line in code.splitlines()
        if not re.match(rf"\s*{prefix}\w* = ", line) and "import load_v" not in line
    ]


_VECTOR = "ir.VectorType.get([8], cutlass.Uint16.mlir_type)"
# The same packet of bf16 lanes that packed fp32 pairs alone read, which
# ``widen_lane_words`` loads as words: the load keeps its form and its hint.
_WORDS = "ir.VectorType.get([4], cutlass.Uint32.mlir_type)"


@pytest.mark.parametrize(
    ("policy", "head", "tail"),
    [
        ("first", "cute.arch.load(", ", level1_eviction_priority='evict_first')"),
        ("last", "cute.arch.load(", ", level1_eviction_priority='evict_last')"),
        ("streaming", "cute.arch.load(", ", cop='cs')"),
        ("l1_l2_first", "_cute_load_l1_l2_evict_first(", ")"),
    ],
)
def test_a_lane_packet_takes_its_slots_hint(policy: str, head: str, tail: str) -> None:
    plain = _code("flat", torch.bfloat16, _FLAT)
    hinted = _code(
        "flat", torch.bfloat16, {**_FLAT, "load_eviction_policies": ["", policy, ""]}
    )
    packets = _packets(hinted, "_helion_affine_load")
    # w's slot names the policy: its packet takes the form; b's slot names
    # none, nor does any slot under the default config: plain packets.
    assert len(packets["w"]) == 1, packets
    assert packets["w"][0].startswith(f"{head}w.iterator + "), packets
    assert packets["w"][0].endswith(f"{_WORDS}{tail}"), packets
    for value in (*packets["b"], *_packets(plain, "_helion_affine_load")["w"]):
        assert value.startswith("cute.arch.load(") and value.endswith(f"{_WORDS})")
    # Nothing else changes.
    prefix = "_helion_affine_load"
    assert _without(hinted, prefix) == _without(plain, prefix)


def test_an_fp16_packet_takes_an_l2_policy() -> None:
    code = _code(
        "flat", torch.float16, {**_FLAT, "load_eviction_policies": ["", "", "l2_last"]}
    )
    packets = _packets(code, "_helion_affine_load")
    assert len(packets["b"]) == 1, packets
    assert packets["b"][0].startswith("_cute_load_l2_evict_last(b.iterator + ")
    assert packets["b"][0].endswith(f"{_VECTOR})"), packets
    assert packets["w"][0].startswith("cute.arch.load("), packets
    assert packets["w"][0].endswith(f"{_VECTOR})"), packets
    assert "import load_v16b_l2_evict_last as _cute_load_l2_evict_last\n" in code


def test_a_spelled_hint_reaches_the_packet() -> None:
    code = _code("spelled", torch.bfloat16, _FLAT)
    packets = _packets(code, "_helion_affine_load")
    assert packets["w"][0].endswith(
        f"{_WORDS}, level1_eviction_priority='evict_last')"
    ), packets
    assert packets["b"][0].endswith(f"{_WORDS})"), packets


@pytest.mark.parametrize(
    ("policies", "priorities"),
    [
        (["", ""], ("", "")),
        (["first", "l1_l2_last"], (", 'evict_first'", ", 'l1_l2_last'")),
    ],
)
def test_a_predicated_packet_takes_the_hint_as_its_priority(
    policies: list[str], priorities: tuple[str, str]
) -> None:
    config = {
        "block_sizes": [1, 256],
        "num_threads": [1, 64],
        "cute_vector_widths": [1, 4],
        "load_eviction_policies": policies,
    }
    packets = _packets(_code("cat", torch.bfloat16, config), "_helion_affine_load")
    vector = "ir.VectorType.get([4], cutlass.Uint16.mlir_type)"
    for tensor, priority in zip(("a", "b"), priorities, strict=True):
        assert len(packets[tensor]) == 1, packets
        assert packets[tensor][0].startswith(f"_cute_load_v8b_if({tensor}.iterator")
        assert packets[tensor][0].endswith(f"{vector}{priority})"), packets


@pytest.mark.parametrize(
    ("policies", "head", "tail"),
    [
        (
            ["last", "last"],
            "cute.arch.load(",
            ", level1_eviction_priority='evict_last')",
        ),
        (["l1_l2_first", "l1_l2_first"], "_cute_load_l1_l2_evict_first_4b(", ")"),
        # Both slots read the one tensor of the merged packet, which takes a
        # hint only when they name the same one.
        (["last", ""], "cute.arch.load(", ")"),
        (["last", "l2_last"], "cute.arch.load(", ")"),
    ],
)
def test_a_literal_offset_packet_takes_the_hint_its_slots_agree_on(
    policies: list[str], head: str, tail: str
) -> None:
    # ``pairs[tile, 0]`` and ``pairs[tile, 1]``: one 4-byte packet.
    bound = bound_components(torch.bfloat16, 1024)
    code = bound.to_code(policy_config(bound, policies))
    (value,) = _packets(code, "_helion_literal_vec")["pairs"]
    assert value.startswith(f"{head}pairs.iterator + "), value
    assert value.endswith(f"ir.VectorType.get([2], cutlass.Uint16.mlir_type){tail}")


@pytest.mark.parametrize(
    ("policy", "tail"),
    [("", ")"), ("first", ", level1_eviction_priority='evict_first')")],
)
def test_the_staged_image_fill_takes_the_hint(policy: str, tail: str) -> None:
    code = _code(
        "copy", torch.bfloat16, {**_STAGED, "load_eviction_policies": [policy]}
    )
    fill = _packets(code, "_cta_image_packet")["x"]
    assert len(fill) == 4, fill
    assert all(value.endswith(f"{_VECTOR}{tail}") for value in fill), fill
