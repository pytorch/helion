"""The ``cute_asm_packets`` knob: packet loads and stores in a lane loop
whose arithmetic has inline assembly (``hl.inline_asm_elementwise``).

The affine lane vectorizer (``affine_vector_io``) leaves a loop with a call
it does not know to be free of effects alone, and inline assembly was such a
call whatever its text: one explicitly rounded sum in a lane's arithmetic
kept every load and store of a loop that reaches it to one element (every
loop but those the plain packet staging takes first: in a kernel of
pointwise facts, some loops of 4, 8 or 16 lanes with one store and no packed
call).  Under the knob a
call whose assembly is declared pure and proven scalar arithmetic on
registers (``pure_lane_packets.is_pure_inline_asm_call``) is one more pure
call, and the loop takes its packets; the call itself stays as written, once
per lane.  The knob is off by default, so a saved config renders the code it
was tuned with; the search sets it on the configs it decodes
(``open_asm_packets``).  The compiler's own rounded products (``mul.rn``,
``scalar_recipe.is_rounded_multiply``) need no knob.  The GPU numerics are at the
end of the module.
"""

from __future__ import annotations

import ast
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.asm_packets import has_scalar_arithmetic_assembly
from helion._compiler.cute.autotune.search_surface import open_asm_packets
from helion._compiler.cute.philox_stream import SCALAR_ASM
from helion._compiler.cute.philox_stream import SCALAR_CONSTRAINTS
from helion._compiler.cute.pure_lane_packets import is_lane_assembly
from helion._compiler.cute.pure_lane_packets import is_pure_inline_asm_call
from helion._compiler.cute.pure_lane_packets import is_pure_scalar_assembly
from helion._compiler.cute.target_facts import TargetFacts
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_affine_vector_model import SOURCE
from helion._testing.cute_affine_vector_model import Float32
from helion._testing.cute_affine_vector_model import execute
from helion._testing.cute_affine_vector_model import rewrite
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

# Source checks, in the CPU lane: CUDA hidden and native compilation
# forbidden.  The GPU numerics at the end of the module are marked ``cuda``.
pytestmark = [pytest.mark.cpu_only, pytest.mark.cpu_render(TargetFacts())]

_KNOB = "cute_asm_packets"

# -- the vectorizer, on a pointer model ------------------------------------

_ROUNDED_SUM = "add.rn.f32 $0, $1, $2;"
_ROUNDED_PRODUCT = "mul.rn.f32 $0, $1, $2;"


def _call(
    asm: str = _ROUNDED_SUM,
    constraints: str = "=f,f,f",
    *,
    pure: bool = True,
    pack: int | None = None,
) -> str:
    packed = "" if pack is None else f", pack={pack}"
    return (
        f"_cute_inline_asm_elementwise((value, value), asm={asm!r}, "
        f"constraints={constraints!r}, dtype=cutlass.Float32, is_pure={pure}{packed})"
    )


def _kernel(call: str) -> str:
    """The model's lane loop (four fp32 lanes loaded, scaled and stored under
    a tail mask) with ``value`` doubled by ``call`` first."""
    plain = "result = value * 1.25 + 2"
    assert SOURCE.count(plain) == 1
    return SOURCE.replace(
        plain, f"doubled = {call}\n                {plain[:9]}doubled * 1.25 + 2"
    )


def _assembly(operands: tuple[float, ...], **keywords: object) -> Float32:
    # What every call of these tests computes on the model's values, whatever
    # its text: the tests are about the memory around the call.
    assert set(keywords) <= {"asm", "constraints", "dtype", "is_pure", "pack"}
    return Float32(operands[0] + operands[1])


_GLOBALS: dict[str, object] = {"_cute_inline_asm_elementwise": _assembly}


def _packets(source_text: str) -> ast.Module:
    tree, changed = rewrite(source_text, inline_asm=True)
    assert changed == 1
    return tree


def test_the_knob_decides_whether_a_loop_with_assembly_takes_packets() -> None:
    kernel = _kernel(_call())
    tree, changed = rewrite(kernel)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.fix_missing_locations(ast.parse(kernel)))
    text = ast.unparse(_packets(kernel))
    assert "cute.arch.load(" in text and "_cute_store_u32_vec(" in text
    # The call is as written, once in the packet arm and once in the scalar one.
    assert text.count(_call()) == 2


def test_a_rounded_product_takes_packets_without_the_knob() -> None:
    # The arm of complete fragments has a copy of the call and one of the loaded value's
    # select: a folded mask would hand the assembly a Python constant.
    call = _call(_ROUNDED_PRODUCT)
    kernel = _kernel(call)
    assert rewrite(kernel)[1] == 0
    tree, changed = rewrite(kernel, rounded_products=True)
    assert changed == 1
    text = ast.unparse(tree)
    assert "cute.arch.load(" in text and "_cute_store_u32_vec(" in text
    assert text.count(call) == text.count(_SELECT) == 2
    for length in (0, 3, 16, 37):
        expected, _ = execute(ast.parse(kernel), 0, length, extra_globals=_GLOBALS)
        actual, stats = execute(tree, 0, length, extra_globals=_GLOBALS)
        assert actual == expected
        assert stats["vector_stores"] == length // 4


# No fragment, a tail alone, whole tiles, and fragments with a tail.
@pytest.mark.parametrize("length", [0, 3, 16, 37])
def test_packets_around_assembly_store_what_the_element_loop_stores(
    length: int,
) -> None:
    kernel = _kernel(_call())
    expected, before = execute(ast.parse(kernel), 0, length, extra_globals=_GLOBALS)
    actual, after = execute(_packets(kernel), 0, length, extra_globals=_GLOBALS)
    assert actual == expected
    assert expected[:length] == [2 * value * 1.25 + 2 for value in range(length)]
    assert before["scalar_loads"] == before["scalar_stores"] == length
    full, tail = divmod(length, 4)
    assert after["vector_loads"] == after["vector_stores"] == full
    assert after["scalar_loads"] == after["scalar_stores"] == tail


@pytest.mark.parametrize(
    "call",
    [
        # Not declared pure.
        _call(pure=False),
        # Declared pure, but a memory operand: the declaration proves nothing.
        _call("ld.global.f32 $0, [$1];", "=f,l"),
        # ... or an instruction that is no arithmetic on registers.
        _call("bar.sync 0; add.rn.f32 $0, $1, $2;"),
        # ... or a special register.
        _call("mov.u32 $0, %tid.x;", "=r"),
    ],
)
def test_assembly_that_is_not_proven_arithmetic_keeps_the_element_loop(
    call: str,
) -> None:
    kernel = _kernel(call)
    tree, changed = rewrite(kernel, inline_asm=True)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.fix_missing_locations(ast.parse(kernel)))


def test_a_packed_call_is_arithmetic_of_its_lane_too() -> None:
    # With ``is_pure`` the lowering runs the same asm once per element
    # whatever the pack; the memory around it moves in packets all the same.
    # (two results and two registers an operand: the signature of ``pack=2``)
    pair = _call(
        "add.rn.f32 $0, $2, $4; add.rn.f32 $1, $3, $5;", "=f,=f,f,f,f,f", pack=2
    )
    text = ast.unparse(_packets(_kernel(pair)))
    assert "_cute_store_u32_vec(" in text and text.count("pack=2") == 2


# The model's kernel with a second predicate in reach, and its store.
_OTHER = "def kernel(src, out, start, length, other=True):"
_STORE = (
    "(out.iterator + cutlass.Int32(address) * "
    "cutlass.Int32(out.layout.stride[0])).store(cutlass.Float32(result))"
)
_MASK_OPERAND = _call("cvt.rn.f32.u32 $0, $2; add.rn.f32 $0, $0, $1;", "=f,f,r")


def _with_operand(operand: str) -> str:
    assert _MASK_OPERAND.count("(value, value)") == 1
    kernel = _kernel(_MASK_OPERAND.replace("(value, value)", f"(value, {operand})"))
    return kernel.replace("def kernel(src, out, start, length):", _OTHER)


_LANE_LOOP = "            for vec_lane_1 in cutlass.range_constexpr(4):"
_SELECT = "if mask_1 else cutlass.Float32(0)"
# One kernel per way a mask can come to the assembly: as the operand, in a
# value computed from it, behind a select whose branches are constants (the
# select's fold would leave a constant), bound to a name first, and bound in
# one lane for the next (``carry`` is read ahead of its binding).
_MASK_USES = {
    "operand": _with_operand("mask_1"),
    "computed": _with_operand("not mask_1"),
    "selected constant": _with_operand(
        "not (cutlass.Boolean(True) if mask_1 else cutlass.Boolean(False))"
    ),
    "selected literal": _with_operand("True if mask_1 else other"),
    "named": _with_operand("flag").replace(
        "doubled = ", "flag = mask_1 == other\n                doubled = "
    ),
    "carried": _with_operand("carry")
    .replace(_LANE_LOOP, f"            carry = cutlass.Boolean(False)\n{_LANE_LOOP}")
    .replace(_STORE, f"{_STORE}\n                carry = not mask_1"),
}


@pytest.mark.parametrize("use", list(_MASK_USES))
def test_a_loop_with_assembly_keeps_its_masks_as_values(use: str) -> None:
    # The arm of complete fragments folds the masks it has proven to Python
    # constants, and assembly asks every operand for its IR value, which a
    # constant does not have; nor does what the kernel computes from one
    # (``not`` of a constant Boolean is a Python bool).  Under the knob a
    # loop with assembly takes its packets and folds nothing: each line that
    # reads the mask stands in the arm as it stands in the element loop
    # (but for the load, which reads its packet's element there, and the
    # store's ``if``, which the packet store replaces).
    kernel = _MASK_USES[use]
    packets = _packets(kernel)
    text = ast.unparse(packets)
    reads = [
        line.strip()
        for line in ast.unparse(ast.parse(kernel)).splitlines()
        if "mask_1" in line and ".load()" not in line and line.strip() != "if mask_1:"
    ]
    assert len(reads) >= 2
    for line in reads:
        assert text.count(line) == 2, line
    assert text.count(_SELECT) == 2
    assert "_cute_store_u32_vec(" in text
    for length in (3, 16, 37):
        expected, _ = execute(ast.parse(kernel), 0, length, extra_globals=_GLOBALS)
        actual, stats = execute(packets, 0, length, extra_globals=_GLOBALS)
        assert actual == expected
        assert stats["vector_stores"] == length // 4


def test_no_fold_makes_the_match_of_another() -> None:
    # Two masks: the load's and the store's.  Folded one after the other,
    # the first fold would turn the operand's select into the second mask's
    # own text and the second fold that into a Python constant.
    second = "indices_1 < cutlass.Int32(length) - 1"
    operand = "(indices_1 if mask_1 else cutlass.Int32(0)) < cutlass.Int32(length) - 1"
    kernel = _with_operand(operand)
    assert kernel.count("                if mask_1:\n") == 1
    kernel = kernel.replace(
        "                if mask_1:\n", f"                if {second}:\n"
    )
    packets = _packets(kernel)
    assert ast.unparse(packets).count(f"(value, {operand})") == 2
    for length in (3, 16, 37):
        expected, _ = execute(ast.parse(kernel), 0, length, extra_globals=_GLOBALS)
        actual, _ = execute(packets, 0, length, extra_globals=_GLOBALS)
        assert actual == expected


def test_only_a_loop_with_assembly_keeps_its_masks() -> None:
    # The select of the masked load: folded away in the arm of a loop
    # without assembly (one copy left, the element loop's), kept in the arm
    # of a loop with assembly.
    assert ast.unparse(rewrite(SOURCE, inline_asm=True)[0]).count(_SELECT) == 1
    assert ast.unparse(_packets(_kernel(_call()))).count(_SELECT) == 2


def test_a_fragment_proven_inactive_keeps_its_masks_as_values() -> None:
    # A bound that is a multiple of the lanes: a fragment that fails the
    # arm's guard has no active lane, and a loop without assembly folds the
    # mask to False on that path (no load and no store are left there).
    # With assembly the path is the lane loop as written, so the assembly
    # takes the mask as the run-time value it is there too.
    aligned = {
        "for tile_offset_1 in range(0, cutlass.Int32(length), 16):": (
            "for tile_offset_1 in range(0, 32, 16):"
        ),
        "indices_1 < cutlass.Int32(length)": "indices_1 < cutlass.Int32(length) * 4",
        "address = cutlass.Int32(start) + indices_1": "address = indices_1",
    }
    plain, kernel = SOURCE, _MASK_USES["operand"]
    for before, after in aligned.items():
        assert plain.count(before) == kernel.count(before) == 1
        plain, kernel = plain.replace(before, after), kernel.replace(before, after)

    def inactive(tree: ast.Module) -> str:
        """The path of a fragment that fails the guard of the packet arm."""
        guards = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and "_helion_affine_load"
            in ast.unparse(ast.Module(body=node.body, type_ignores=[]))
        ]
        assert len(guards) == 1
        return ast.unparse(ast.Module(body=guards[0].orelse, type_ignores=[]))

    folded = inactive(rewrite(plain, inline_asm=True)[0])
    assert ".load()" not in folded and ".store(" not in folded
    packets = _packets(kernel)
    kept = inactive(packets)
    assert "(value, mask_1)" in kept
    assert f".load() {_SELECT}" in kept and "if mask_1:" in kept
    for length in (0, 1, 3, 4, 8):
        expected, _ = execute(ast.parse(kernel), 0, length, extra_globals=_GLOBALS)
        actual, _ = execute(packets, 0, length, extra_globals=_GLOBALS)
        assert actual == expected


def test_a_loop_without_assembly_does_not_see_the_knob() -> None:
    plain, changed = rewrite(SOURCE)
    knob, changed_with_knob = rewrite(SOURCE, inline_asm=True)
    assert changed == changed_with_knob == 1
    assert ast.dump(plain) == ast.dump(knob)


# -- kernels -------------------------------------------------------------------


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    index_dtype=torch.int32,
)
def _rounded_rows(
    x: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
    count: torch.Tensor,
    pure: hl.constexpr,
) -> None:
    # ``(x + y) / 2`` of the rows before ``count``, the sum rounded before it
    # is halved: the assembler may contract neither into the other.
    for r, d in hl.tile([x.size(0), x.size(1)]):
        live = r.index < count[0]
        total = hl.inline_asm_elementwise(
            _ROUNDED_SUM,
            "=f,f,f",
            [x[r, d].float(), y[r, d].float()],
            torch.float32,
            pure,
            1,
        )
        half = (total * 0.5).to(torch.bfloat16)
        hl.store(out, [r, d], half, extra_mask=live[:, None])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for r, d in hl.tile([x.size(0), x.size(1)]):
        out[r, d] = x[r, d] + y[r, d]


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_rng_stream="auto",
)
def _uniform_rows(x: torch.Tensor, out: torch.Tensor, seed: int) -> None:
    # ``hl.rand`` alone: its stream is assembly of the compiler's making,
    # whose lane loop another pass owns.
    for r, d in hl.tile([x.size(0), x.size(1)]):
        out[r, d] = x[r, d] + hl.rand([r, d], seed=seed)


_ROWS, _WIDTH = 8, 1000
# One row per block, 64 threads of two eight-lane fragments each.
_LANES = {
    "block_sizes": [1, 1024],
    "num_threads": [0, 64],
    "cute_vector_widths": [1, 8],
}


def _args(pure: bool = True, *, device: str = "cpu") -> tuple[Any, ...]:
    x = torch.zeros(_ROWS, _WIDTH, dtype=torch.bfloat16, device=device)
    count = torch.full([1], _ROWS, dtype=torch.int32, device=device)
    return (x, torch.zeros_like(x), torch.zeros_like(x), count, pure)


def _code(pure: bool = True, **extra: object) -> str:
    bound = cpu_bind(_rounded_rows, _args(pure))
    return bound.to_code(
        bound.config_spec.normalized_config(helion.Config.from_dict(_LANES | extra))
    )


_PACKET_STORE = "_cute_store_u16_vec(out.iterator"


def test_a_loop_with_assembly_stores_packets_under_the_knob() -> None:
    code = _code(**{_KNOB: True})
    # One 16-byte packet per fragment; the scalar loop is the other arm.
    assert code.count(_PACKET_STORE) == 1
    assert code.count("_cute_inline_asm_elementwise(") == 2
    assert f"asm='{_ROUNDED_SUM}'" in code


def test_a_config_without_the_knob_renders_element_stores() -> None:
    code = _code()
    assert _PACKET_STORE not in code
    assert code.count("_cute_inline_asm_elementwise(") == 1
    assert code == _code(**{_KNOB: False})


def test_an_unversioned_aot_bundle_keeps_the_element_stores() -> None:
    # The packets stand on a base address the binding proved aligned, and an
    # AOT bundle without versions runs a binding's code for inputs at any
    # address: there the knob moves nothing, as before it existed.
    bound = cpu_bind(_rounded_rows, _args())
    spec = bound.config_spec
    config = spec.normalized_config(helion.Config.from_dict(_LANES | {_KNOB: True}))
    assert _PACKET_STORE in bound.to_code(config)
    spec.unversioned_aot_owner = True
    assert spec.unversioned_aot_code
    code = bound.to_code(config)
    assert _PACKET_STORE not in code
    assert code == bound.to_code(
        spec.normalized_config(helion.Config.from_dict(_LANES))
    )
    # A stage of that kernel is a binding of its own, rendered while the
    # kernel's environment waits: its config spec does not carry the flag,
    # the kernel's does, and its code is part of the kernel's.
    stage = cpu_bind(_rounded_rows, _args())
    assert not stage.config_spec.unversioned_aot_code
    with bound.env, bound.env.suspend():
        assert stage.to_code(config) == code
    assert _PACKET_STORE in stage.to_code(config)


def _rounded_lists(
    a: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    squares: torch.Tensor,
    products: torch.Tensor,
) -> None:
    # Two loops over one block, as helion.inductor writes a list of updates.
    block = hl.register_block_size(a.size(0))
    for i in hl.tile(a.size(0), block_size=block):
        # The cast rounds each product ahead of the add.
        squares[i] = (a[i].float() * a[i].float()).to(a.dtype) + a[i]
    for i in hl.tile(x.size(0), block_size=block):
        products[i] = (x[i].float() * y[i].float()).to(x.dtype) + x[i]


_LISTS = {"block_sizes": [64], "num_threads": [8], "cute_vector_widths": [8]}


def test_each_loop_of_a_list_stores_its_rounded_products_in_packets() -> None:
    a, x, y = (torch.empty(n, dtype=torch.bfloat16) for n in (4096, 1000, 1000))
    kernel = helion.kernel(_rounded_lists, backend="cute", static_shapes=True)
    bound = cpu_bind(kernel, (a, x, y, torch.empty_like(a), torch.empty_like(x)))
    code = bound.to_code(helion.Config.from_dict(_LISTS))
    assert "asm='mul.rn." in code, code
    for tensor in ("squares", "products"):
        assert f"_cute_store_u16_vec({tensor}.iterator" in code, code
    # An AOT bundle without versions runs the code for inputs at any address.
    bound.config_spec.unversioned_aot_owner = True
    code = bound.to_code(helion.Config.from_dict(_LISTS))
    assert "asm='mul.rn." in code, code
    assert "cute.arch.load(" not in code and "_vec(" not in code, code


@helion.kernel(
    backend="cute",
    static_shapes=True,
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _placed_products(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    a = x.clone().as_strided((1000,), (1,), x.storage_offset())
    b = y.clone().as_strided((200,), (1,), y.storage_offset())
    squares, products = torch.empty_like(a), torch.empty_like(b)
    block = hl.register_block_size(1000)
    for i in hl.tile(1000, block_size=block):
        squares[i] = (a[i].float() * a[i].float()).to(a.dtype) + a[i]
    for i in hl.tile(200, block_size=block):
        products[i] = (b[i].float() * b[i].float()).to(b.dtype) + b[i]
    return squares, products


def test_products_of_a_tensor_that_the_wrapper_places_keep_single_elements() -> None:
    # The trace has a and b at the storage offset 0, and a call can have another one.
    args = (torch.empty(n, dtype=torch.bfloat16) for n in (1100, 300))
    code = cpu_bind(_placed_products, tuple(args)).to_code(
        helion.Config.from_dict(_LISTS)
    )
    assert "asm='mul.rn." in code, code
    assert "cute.arch.load(" not in code and "_vec(" not in code, code


@helion.kernel(
    backend="cute",
    static_shapes=False,
    autotune_effort="none",
    index_dtype=torch.int32,
)
def _doubled(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # A pointwise kernel of one unpacked pure call: the plain packet staging
    # takes its lane loop ahead of the pass the knob belongs to.
    for tile in hl.tile(x.numel()):
        out[tile] = hl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $1;",
            "=f,f",
            [x[tile]],
            dtype=torch.float32,
            is_pure=True,
            pack=1,
        )
    return out


@pytest.mark.parametrize("width", [4, 8])
def test_what_the_plain_staging_takes_does_not_see_the_knob(width: int) -> None:
    # The staging keeps the element loop for the fragments its guard turns
    # away, assembly included.  That loop is the staging's: the knob leaves
    # it its single elements, and the kernel the code it had.
    x = torch.zeros(4096)
    bound = cpu_bind(_doubled, (x, torch.zeros_like(x)))
    spec = bound.config_spec
    assert spec.pointwise_facts and spec.cute_asm_packet_sites
    lanes = {
        "block_sizes": [256 * width],
        "num_threads": [128],
        "cute_vector_widths": [width],
    }
    off = bound.to_code(spec.normalized_config(helion.Config.from_dict(lanes)))
    named = spec.normalized_config(helion.Config.from_dict(lanes | {_KNOB: True}))
    assert named.config[_KNOB] is True
    assert "_helion_affine_load" in off
    assert bound.to_code(named) == off


def test_a_config_that_loses_its_lanes_loses_the_knob() -> None:
    bound = cpu_bind(_rounded_rows, _args())
    spec = bound.config_spec
    # Turned on without vector lanes it moves nothing: the config that names
    # it so is the config that does not.
    scalar = _LANES | {"cute_vector_widths": [1, 1]}
    plain = spec.normalized_config(helion.Config.from_dict(scalar))
    named = spec.normalized_config(helion.Config.from_dict(scalar | {_KNOB: True}))
    assert _KNOB not in named.config and named == plain
    with bound.env:
        generation = ConfigGeneration(spec)
        flat = generation.flatten(
            spec.normalized_config(
                helion.Config.from_dict(_LANES | {"num_threads": [0, 1]})
            )
        )
        assert generation.unflatten(flat).config[_KNOB] is True
        # ``normalize`` takes the vector width of a register-run axis on one
        # thread away, behind the decode that read it: the decoded config
        # has no lanes, so no knob, and decodes to itself again.
        spec.cute_register_run_blocks[1] = 1
        decoded = generation.unflatten(flat)
        assert decoded.config["cute_vector_widths"] == [1, 1]
        assert _KNOB not in decoded.config
        assert generation.unflatten(generation.flatten(decoded)) == decoded


def test_assembly_not_declared_pure_keeps_its_element_stores() -> None:
    code = _code(False, **{_KNOB: True})
    assert _PACKET_STORE not in code
    assert code == _code(False)


def test_the_knob_is_a_boolean() -> None:
    bound = cpu_bind(_rounded_rows, _args())
    spec = bound.config_spec
    base = spec.default_config().config | _LANES
    with pytest.raises(exc.InvalidConfig, match=f"{_KNOB} must be a boolean"):
        spec.normalize(helion.Config.from_dict(base | {_KNOB: 1}))
    for value in (False, True):
        normalized = spec.normalized_config(
            helion.Config.from_dict(base | {_KNOB: value})
        )
        assert normalized.config[_KNOB] is value
    assert _KNOB not in spec.normalized_config(helion.Config.from_dict(base)).config


@pytest.mark.parametrize(
    "sites,widths,expected",
    [
        (True, [1, 8], True),
        (True, [4], True),
        (True, [1, 1], False),
        (True, None, False),
        (False, [1, 8], False),
    ],
)
def test_decoded_configs_take_the_knob_with_lanes_to_move(
    sites: bool, widths: object, expected: bool
) -> None:
    spec = SimpleNamespace(cute_asm_packet_sites=sites)
    config: dict[str, object] = {}
    if widths is not None:
        config["cute_vector_widths"] = widths
    before = dict(config)
    open_asm_packets(spec, config)  # type: ignore[arg-type]
    assert config == before | ({_KNOB: True} if expected else {})


def test_search_configs_open_asm_packets() -> None:
    bound = cpu_bind(_rounded_rows, _args())
    spec = bound.config_spec
    assert spec.cute_asm_packet_sites
    with bound.env:
        generation = ConfigGeneration(spec)
        saved = spec.normalized_config(helion.Config.from_dict(_LANES))
        # A saved config normalizes to itself: no knob appears.
        assert _KNOB not in saved.config
        # Through the search's flat layout it takes the packets.
        flat = generation.flatten(saved)
        decoded = generation.unflatten(flat)
        assert decoded.config[_KNOB] is True
        # The flat layout does not hold the knob, and the round trip is stable.
        assert _KNOB not in spec._flat_fields()
        assert generation.flatten(decoded) == flat
        # A config without vector lanes decodes without it.
        scalar = spec.normalized_config(
            helion.Config.from_dict(_LANES | {"cute_vector_widths": [1, 1]})
        )
        assert _KNOB not in generation.unflatten(generation.flatten(scalar)).config
    # The search times the packets; the saved config keeps its code.
    assert _PACKET_STORE in bound.to_code(decoded)
    assert _PACKET_STORE not in bound.to_code(saved)


def test_width_overrides_decide_the_knob_of_a_decoded_config() -> None:
    """A search whose lanes an override fixes (``autotune_config_overrides``
    names ``cute_vector_widths``) decodes every candidate with the knob of
    the lanes it runs with: the sampled widths, which the override replaces
    after the decode, say nothing.  The default candidate has no lanes."""
    bound = cpu_bind(_rounded_rows, _args())
    spec = bound.config_spec
    lanes = _LANES["cute_vector_widths"]
    with bound.env:
        plain = ConfigGeneration(spec)
        scalar_flat = plain.default_flat()
        assert _KNOB not in plain.unflatten(scalar_flat).config
        laned_flat = plain.flatten(
            spec.normalized_config(helion.Config.from_dict(_LANES))
        )
        # An override keeps its spelling until the config is normalized: a
        # list, a tuple, a nesting and a scalar (one entry: the first block's
        # lanes) that name vector lanes all decide the knob, and each
        # decodes to the config of the list it normalizes to.
        for spelling, widths in (
            (lanes, lanes),
            (tuple(lanes), lanes),
            ([1, [8]], lanes),
            (8, [8, 1]),
        ):
            fixed = ConfigGeneration(spec, overrides={"cute_vector_widths": spelling})
            listed = ConfigGeneration(spec, overrides={"cute_vector_widths": widths})
            for flat in (scalar_flat, laned_flat):
                decoded = fixed.unflatten(flat)
                assert decoded.config["cute_vector_widths"] == widths
                assert decoded.config[_KNOB] is True
                assert decoded == listed.unflatten(flat)
        for spelling in ([1] * len(lanes), 1):
            scalar = ConfigGeneration(spec, overrides={"cute_vector_widths": spelling})
            for flat in (scalar_flat, laned_flat):
                assert _KNOB not in scalar.unflatten(flat).config
        # Overrides that name the knob keep it as they set it.
        off = ConfigGeneration(
            spec, overrides={"cute_vector_widths": lanes, _KNOB: False}
        )
        assert off.unflatten(laned_flat).config[_KNOB] is False


def test_the_search_and_the_pass_ask_one_predicate() -> None:
    # The compiler's uniform stream is pure scalar arithmetic, and the lane
    # passes leave it to the pass that owns its loop: what the pass turns
    # down, the search does not count as a site.
    assert is_pure_scalar_assembly(SCALAR_ASM, SCALAR_CONSTRAINTS, True)
    assert not is_lane_assembly(SCALAR_ASM, SCALAR_CONSTRAINTS, True)
    assert is_lane_assembly(_ROUNDED_SUM, "=f,f,f", True)
    assert not is_lane_assembly(_ROUNDED_SUM, "=f,f,f", False)
    for asm, constraints in (
        (SCALAR_ASM, SCALAR_CONSTRAINTS),
        (_ROUNDED_SUM, "=f,f,f"),
    ):
        call = ast.parse(_call(asm, constraints), mode="eval").body
        assert isinstance(call, ast.Call)
        assert is_pure_inline_asm_call(call) is is_lane_assembly(asm, constraints, True)


@pytest.mark.parametrize("kernel", ["impure", "plain", "uniform"])
def test_a_kernel_without_arithmetic_assembly_has_no_sites(kernel: str) -> None:
    # Assembly that is not declared pure, no assembly at all, and no assembly
    # but the compiler's uniform stream (``hl.rand``, CuTe's default stream).
    x = torch.zeros(_ROWS, _WIDTH)
    bound = {
        "impure": lambda: cpu_bind(_rounded_rows, _args(False)),
        "plain": lambda: cpu_bind(_add_rows, (x, x, x)),
        "uniform": lambda: cpu_bind(_uniform_rows, (x, torch.zeros_like(x), 7)),
    }[kernel]()
    spec = bound.config_spec
    assert not spec.cute_asm_packet_sites
    device_ir = bound.host_function.device_ir
    assert not has_scalar_arithmetic_assembly(device_ir)
    if kernel == "uniform":
        (stream,) = [
            node
            for info in device_ir.graphs
            for node in info.graph.find_nodes(
                op="call_function", target=hl.inline_asm_elementwise
            )
        ]
        assert stream.args[0] == SCALAR_ASM
    with bound.env:
        generation = ConfigGeneration(spec)
        config = spec.normalized_config(helion.Config.from_dict(_LANES))
        decoded = generation.unflatten(generation.flatten(config))
    assert _KNOB not in decoded.config
    # ... and the knob, named by hand, says nothing there: the config that
    # names it is the config that does not, so a kernel whose assembly depends
    # on its arguments may name it for all of them and stay a candidate of
    # its search.  (An explicit False is a value like any other and stays.)
    named = spec.normalized_config(helion.Config.from_dict(_LANES | {_KNOB: True}))
    assert _KNOB not in named.config and named == config
    assert bound.to_code(config) == bound.to_code(named)
    off = spec.normalized_config(helion.Config.from_dict(_LANES | {_KNOB: False}))
    assert off.config[_KNOB] is False


# -- GPU numerics --------------------------------------------------------------


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_list_of_rounded_products_matches_eager() -> None:
    # 1,003: the last packet is a partial one, and single elements stand in for it.
    a, x, y = (
        torch.randn(n, device=DEVICE).to(torch.bfloat16) for n in (4096, 1003, 1003)
    )
    args = (a, x, y, torch.empty_like(a), torch.empty_like(x))
    bound = helion.kernel(_rounded_lists, backend="cute", static_shapes=True).bind(args)
    bound.compile_config(helion.Config.from_dict(_LISTS))(*args)
    for out, factors in zip(args[3:], ((a, a), (x, y)), strict=True):
        product = (factors[0].float() * factors[1].float()).to(torch.bfloat16)
        assert torch.equal(out, product + factors[0])


@pytest.mark.cuda
@skipIfNotCUDA()
def test_packets_around_assembly_match_the_element_loop() -> None:
    # The same rows through the element stores and through the packets: bit
    # for bit the same, the separately rounded sum of the reference in the
    # rows before the count and nothing in the row past it.
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    x, y = (
        torch.randn(_ROWS, _WIDTH, device=DEVICE, generator=generator).to(
            torch.bfloat16
        )
        for _ in range(2)
    )
    count = torch.full([1], _ROWS - 1, dtype=torch.int32, device=DEVICE)
    expected = ((x.float() + y.float()) * 0.5).to(torch.bfloat16)
    expected[_ROWS - 1] = -7.0
    results = []
    for knob in (False, True):
        out = torch.full_like(x, -7.0)
        bound = _rounded_rows.bind((x, y, out, count, True))
        config = bound.config_spec.normalized_config(
            helion.Config.from_dict(_LANES | {_KNOB: knob})
        )
        bound.compile_config(config)(x, y, out, count, True)
        torch.cuda.synchronize()
        assert torch.equal(out, expected)
        results.append(out)
    assert torch.equal(results[0], results[1])
