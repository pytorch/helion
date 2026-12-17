"""Exact Metal word-0 lowering for explicit uniform RNG.

The module defines its op as well as the op's codegen, as ``fragment_lines``
does, so it is no leaf of ``_codegen_modules``: the codegen repair reloads
those, and a reload would define a second ``_philox_uniform``, which the
passes that know the op by identity (``repeated_blocks``, ``literal_dims``,
``mpp_matmul``) would not recognize.  Only ``rewrite_explicit_rand`` here
makes the op, so its codegen is registered before any node uses it.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import torch

from ...language import _decorators
from ...language import random_ops
from ..rng_utils import PHILOX_KEY_A
from ..rng_utils import PHILOX_KEY_B
from ..rng_utils import PHILOX_ROUND_A
from ..rng_utils import PHILOX_ROUND_B
from ..rng_utils import PHILOX_ROUNDS
from ..rng_utils import UINT32_TO_UNIFORM_SCALE
from .msl_expr import PHILOX_UNIFORM

if TYPE_CHECKING:
    from ..inductor_lowering import CodegenState


PHILOX_UNIFORM_PREAMBLE = f"""\
inline float {PHILOX_UNIFORM}(long seed, long counter) {{
    const ulong seed_bits = static_cast<ulong>(seed);
    const ulong offset = static_cast<ulong>(counter);
    uint k0 = static_cast<uint>(seed_bits), k1 = static_cast<uint>(seed_bits >> 32);
    uint a = static_cast<uint>(offset), b = static_cast<uint>(offset >> 32);
    uint c = 0u, d = 0u;
    constexpr uint A = 0x{PHILOX_ROUND_A:08x}u, B = 0x{PHILOX_ROUND_B:08x}u;
    for (uint round = 0; round < {PHILOX_ROUNDS}u; ++round) {{
        const ulong product_c = static_cast<ulong>(c) * B;
        const ulong product_a = static_cast<ulong>(a) * A;
        const uint next_a = static_cast<uint>(product_c >> 32) ^ b ^ k0;
        const uint next_c = static_cast<uint>(product_a >> 32) ^ d ^ k1;
        b = static_cast<uint>(product_c);
        d = static_cast<uint>(product_a);
        a = next_a;
        c = next_c;
        k0 += 0x{PHILOX_KEY_A:08x}u;
        k1 += 0x{PHILOX_KEY_B:08x}u;
    }}
    const uint magnitude = (a & 0x80000000u) ? ~a : a;
    return static_cast<float>(magnitude) * {UINT32_TO_UNIFORM_SCALE}f;
}}
"""

_SIGNED_INTEGRAL = frozenset((torch.int8, torch.int16, torch.int32, torch.int64))


@_decorators.api()
def _philox_uniform(seed: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Word 0 of Philox at each of ``offset``'s counters under the 0-d
    ``seed``, as a uniform float: element-wise over ``offset``, so the
    Metal passes take it as the pointwise ops it replaces."""
    raise AssertionError("only used during Metal RNG lowering")


@_decorators.register_fake(_philox_uniform)
def _(seed: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(offset, dtype=torch.float32)


@_decorators.codegen(_philox_uniform, "metal")
def _(state: CodegenState) -> ast.AST:
    seed, offset = state.ast_arg(0), state.ast_arg(1)
    assert isinstance(seed, ast.expr) and isinstance(offset, ast.expr)
    return ast.Call(
        func=ast.Name(id=PHILOX_UNIFORM, ctx=ast.Load()),
        args=[seed, offset],
        keywords=[],
    )


def _sample(
    seed: int | torch.SymInt | torch.Tensor, offset: torch.Tensor
) -> torch.Tensor:
    return _philox_uniform(
        random_ops._as_int64_scalar(seed, device=offset.device),
        random_ops._convert_element_type(offset, torch.int64),
    )


def _value(arg: object) -> object:
    return arg.meta.get("val") if isinstance(arg, torch.fx.Node) else arg


def rewrite_explicit_rand(graph: torch.fx.Graph) -> None:
    """Draw each ``hl.rand`` with an int, SymInt or signed 0-d integer seed
    and signed integer offsets (or none) through ``helion_philox_uniform``:
    the form ``helion.inductor`` emits for ``ops.rand``.  The other seeds and
    offsets, the other families (``hl.randint``, ``hl.rand4x``, normal draws)
    and the runtime-seeded ``torch.rand`` / ``rand_like``, which could take
    the same sampler through ``_implicit_random`` but are neither measured
    nor tested with it, keep the generic lowering of
    ``rewrite_implicit_random_ops``."""
    for node in graph.find_nodes(op="call_function", target=random_ops.rand):
        seed = _value(node.args[1])
        if not (
            (type(seed) is int and -(1 << 63) <= seed < (1 << 63))
            # A SymInt (a kernel's int argument, a size under dynamic
            # shapes), which binds as a ``long``.
            or isinstance(seed, torch.SymInt)
            or (
                isinstance(seed, torch.Tensor)
                and seed.ndim == 0
                and seed.dtype in _SIGNED_INTEGRAL
            )
        ):
            continue
        if node.args[3] is not None:
            offset = _value(node.args[3])
            if (
                not isinstance(offset, torch.Tensor)
                or offset.dtype not in _SIGNED_INTEGRAL
            ):
                continue
        replacement = random_ops._trace_explicit_rand(graph, node, _sample)
        node.replace_all_uses_with(replacement)
        graph.erase_node(node)
