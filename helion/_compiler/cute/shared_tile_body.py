"""One body for the tiles of the roots of a merged launch that run the same code.

``merged_roots`` lets each warp role of one kernel walk the tiles of every root. With a
body for each root the code grows with them, and the launch takes longer for it, from
about four roots with a silu or twelve without one. Two matmuls of 308 and 640 rows with
a silu load their tiles so::

    if tcgen05_merged_tile < cutlass.Int32(3):
        virtual_pid = tcgen05_merged_tile
        pid_0 = virtual_pid % num_blocks_0_r0
        ...
        tcgen05_tma_initial_full_tile = tile_offset_0 < cutlass.Int32(308) and ...
        cute.copy(tma_atom_a_r0, tma_gA_all_r0[None, tile_offset_0 // 128, ...], ...)
    else:
        virtual_pid = tcgen05_merged_tile - cutlass.Int32(3)
        ...  # the same with 640, tma_atom_a_r1 and tma_gA_all_r1

Here a tile picks what is its root's own, and one body follows::

    virtual_pid = tcgen05_merged_tile
    pid_0 = cutlass.Int32(virtual_pid % num_blocks_0_r0)
    ...
    tcgen05_root_end = cutlass.Int32(308)
    tma_atom_a_at = _helion_tc_pro.descriptor_address(tma_atom_a_r0, tma_atom_a_r0)
    if tcgen05_merged_tile >= cutlass.Int32(3):
        virtual_pid = tcgen05_merged_tile - cutlass.Int32(3)
        ...
        tcgen05_root_end = cutlass.Int32(640)
        tma_atom_a_at = _helion_tc_pro.descriptor_address(tma_atom_a_r1, tma_atom_a_r0)
    tcgen05_tma_initial_full_tile = tile_offset_0 < tcgen05_root_end and ...
    cute.copy(
        tma_atom_a_r0,
        tma_gA_all_r0[None, tile_offset_0 // 128, ...],
        ...,
        tma_desc_ptr=_helion_tc_pro.descriptor_at(tma_atom_a_at),
    )

Only the end of a comparison or of a K loop becomes a variable. Any other integer may
have to be a constant expression (a tile, a stage count), so it has to be the same.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import re
from typing import TYPE_CHECKING
from typing import cast

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

# What decodes a tile makes numbers of numbers.
_SCALAR = re.compile(r"virtual_pid|_BLOCK_SIZE_\d+|num_blocks_\d+(_r\d+)?")
_SCALAR_CALL = re.compile(r"cutlass\.Int32|\w+\.(floordiv|mod)_nonneg")
# What a root has of its own in the code of a tile, by the name that all roots give it:
# its TMA atoms, whose descriptors a tile picks, and the coordinate tensors of these
# and their tiles, which differ in the number of tiles alone.
_ATOM = re.compile(r"tma_atom_[ab]|tcgen05_tma_store_atom")
_COORDINATES = re.compile(
    r"tma_tensor_[ab]|tcgen05_tma_store_tensor|tma_[gs][AB](_all|_tiles|_tiles_part)?"
)


@dataclasses.dataclass(frozen=True)
class TileRoot:
    """What the code of a root's tiles follows from beside its statements.

    ``own``: the names of the merged kernel that stand for a value of this root, each with
    the name that all roots give it (``tma_atom_a_r1``: ``tma_atom_a``)."""

    own: Mapping[str, str]
    # (rows, columns, K, matrices), and those of a tile.
    extents: tuple[int, int, int, int]
    tile: tuple[int, int, int, int]
    # What else the TMA atoms follow from.
    plans: str

    @property
    def tiled(self) -> frozenset[int]:
        """The axes with more than one tile. The coordinate of any other one is 0, and
        its stride in the coordinate tensors is 0 as well."""
        return frozenset(
            axis
            for axis, (size, step) in enumerate(
                zip(self.extents, self.tile, strict=True)
            )
            if size > step
        )

    @property
    def atoms(self) -> tuple[object, ...]:
        """What the types of the TMA atoms follow from. An axis of one element has no
        stride."""
        return (self.plans, self.tile, *(size == 1 for size in self.extents[:3]))


@dataclasses.dataclass
class _Body:
    """The code of a root's tile: how it decodes its coordinates, and the rest. ``names``
    has a number for each name that it assigns, ``ends`` the integers that a variable
    can replace, and ``text`` the rest without either. ``reads``: the root's own names in
    the rest (``TileRoot.own``)."""

    names: dict[str, str]
    decode: list[ast.stmt]
    rest: list[ast.stmt]
    text: str
    ends: list[int]
    reads: dict[str, str]


class _Rewrite(ast.NodeTransformer):
    """Rename names, and give ``end`` each integer that bounds a comparison or a loop:
    the 308 of ``tile_offset_0 < cutlass.Int32(308)``."""

    def __init__(
        self, names: Mapping[str, str], end: Callable[[int], str] | None = None
    ) -> None:
        self.names = names
        self.end = end

    def visit_Name(self, node: ast.Name) -> ast.Name:
        return ast.Name(id=self.names.get(node.id, node.id), ctx=node.ctx)

    def _visit_end(self, node: ast.expr) -> ast.expr:
        if (
            self.end is not None
            and isinstance(node, ast.Call)
            and ast.unparse(node.func) == "cutlass.Int32"
            and isinstance(node.args[0], ast.Constant)
            and type(node.args[0].value) is int
        ):
            return ast.parse(self.end(node.args[0].value), mode="eval").body
        return cast("ast.expr", self.visit(node))

    def visit_Compare(self, node: ast.Compare) -> ast.Compare:
        node.left = self._visit_end(node.left)
        node.comparators = [self._visit_end(item) for item in node.comparators]
        return node

    def visit_For(self, node: ast.For) -> ast.For:
        if (
            isinstance(node.iter, ast.Call)
            and ast.unparse(node.iter.func) == "range"
            and len(node.iter.args) == 3
        ):
            node.iter.args[1] = self._visit_end(node.iter.args[1])
        return cast("ast.For", self.generic_visit(node))


def _is_scalar(node: ast.AST, scalars: set[str]) -> bool:
    if isinstance(node, ast.Constant):
        return type(node.value) is int
    if isinstance(node, ast.Name):
        return node.id in scalars or _SCALAR.fullmatch(node.id) is not None
    if isinstance(node, ast.BinOp):
        return _is_scalar(node.left, scalars) and _is_scalar(node.right, scalars)
    return (
        isinstance(node, ast.Call)
        and not node.keywords
        and _SCALAR_CALL.fullmatch(ast.unparse(node.func)) is not None
        and all(_is_scalar(arg, scalars) for arg in node.args)
    )


def _decode_length(body: Sequence[ast.stmt], carried: set[str]) -> int:
    """How many statements at the start of ``body`` turn the number of the tile into its
    coordinates: ``pid_0 = virtual_pid % num_blocks_0``."""
    scalars: set[str] = set()
    for at, stmt in enumerate(body):
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id not in carried
            and _is_scalar(stmt.value, scalars)
        ):
            return at
        scalars.add(stmt.targets[0].id)
    return len(body)


def _own_names(body: Sequence[ast.stmt], root: TileRoot) -> dict[str, str]:
    """The names of ``root.own`` that ``body`` reads."""
    return {
        node.id: root.own[node.id]
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name) and node.id in root.own
    }


def _only_copy(body: Sequence[ast.stmt], atoms: set[str]) -> bool:
    """Whether ``body`` reads the TMA atoms to copy with them, by no descriptor of
    another, and to cut a tile into their boxes, which their types tell."""
    nodes = [node for stmt in body for node in ast.walk(stmt)]
    first = [
        node.args[0]
        for node in nodes
        if isinstance(node, ast.Call)
        and node.args
        and ast.unparse(node.func) in ("cute.copy", "cute.nvgpu.cpasync.tma_partition")
        and all(keyword.arg != "tma_desc_ptr" for keyword in node.keywords)
    ]
    return all(
        any(node is arg for arg in first)
        for node in nodes
        if isinstance(node, ast.Name) and node.id in atoms
    )


def _parse_body(
    body: Sequence[ast.stmt], root: TileRoot, carried: set[str]
) -> _Body | None:
    """None where the root has more of its own in it than TMA atoms, their coordinates
    and bounds."""
    at = _decode_length(body, carried)
    decode, rest = list(body[:at]), list(body[at:])
    reads = _own_names(rest, root)
    atoms = {name for name, common in reads.items() if _ATOM.fullmatch(common)}
    if not all(
        name in atoms or _COORDINATES.fullmatch(common)
        for name, common in reads.items()
    ) or not _only_copy(rest, atoms):
        return None
    # What an iteration leaves to the next one is one variable for all roots.
    names: dict[str, str] = {}
    for stmt in body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Store)
                and node.id not in carried
            ):
                names.setdefault(node.id, f"_{len(names)}")
    ends: list[int] = []

    def end(value: int) -> str:
        ends.append(value)
        return "_end"

    alike = _Rewrite({**root.own, **names}, end)
    text = [ast.dump(alike.visit(copy.deepcopy(stmt))) for stmt in rest]
    decoded = [
        names[cast("ast.Name", cast("ast.Assign", s).targets[0]).id] for s in decode
    ]
    return _Body(names, decode, rest, "\n".join([*decoded, *text]), ends, reads)


def shared_bodies(
    unit: str,
    starts: Sequence[int],
    bodies: Sequence[Sequence[ast.stmt]],
    roots: Sequence[TileRoot],
    carried: set[str],
    fresh: Callable[[str], str],
    runtime: str,
) -> dict[tuple[int, ...], list[ast.stmt]]:
    """The code of the tiles of every root that shares it with another, by the roots that
    do. ``unit`` counts the tiles of all roots, those of a root from its ``starts`` on.
    ``carried``: the names that a tile finds as the one before it left them. ``fresh``
    makes a name that no root uses, and ``runtime`` is ``_tcgen05_prologue_runtime``."""
    parsed = [
        _parse_body(body, root, carried)
        for body, root in zip(bodies, roots, strict=True)
    ]
    # First the root whose coordinate tensors have a stride along the most axes: its code
    # reads those of the others as well.
    groups: list[list[int]] = []
    for at in sorted(range(len(roots)), key=lambda at: -len(roots[at].tiled)):
        mine, root = parsed[at], roots[at]
        if mine is None:
            continue
        for group in groups:
            first, other = cast("_Body", parsed[group[0]]), roots[group[0]]
            if mine.text == first.text and (
                not mine.reads
                or (root.atoms == other.atoms and root.tiled <= other.tiled)
            ):
                group.append(at)
                break
        else:
            groups.append([at])
    return {
        tuple(group): _shared_body(
            unit,
            {at: starts[at] for at in group},
            {at: cast("_Body", parsed[at]) for at in group},
            roots,
            fresh,
            runtime,
        )
        for group in groups
        if len(group) > 1
    }


def _shared_body(
    unit: str,
    starts: Mapping[int, int],
    parsed: Mapping[int, _Body],
    roots: Sequence[TileRoot],
    fresh: Callable[[str], str],
    runtime: str,
) -> list[ast.stmt]:
    """What is a root's own first, then the code of the first root of ``parsed``."""
    first = next(iter(parsed))
    code = parsed[first]
    reads = code.reads
    # Where the descriptor of a tile is, by the atom that the code copies with.
    picked = {
        name: fresh(f"{common}_at")
        for name, common in reads.items()
        if _ATOM.fullmatch(common)
    }
    # One variable for the integers that are the same in every root.
    variables: dict[tuple[int, ...], str] = {}
    ends = []
    for values in zip(*(body.ends for body in parsed.values()), strict=True):
        if len({*values}) == 1:
            ends.append(f"cutlass.Int32({values[0]})")
        else:
            if values not in variables:
                variables[values] = fresh("tcgen05_root_end")
            ends.append(variables[values])

    def own(at: int, root: int) -> list[ast.stmt]:
        """The assignments of a tile of ``root``, the ``at``-th of ``parsed``."""
        names = {number: name for name, number in code.names.items()}
        names = {name: names[number] for name, number in parsed[root].names.items()}
        mine = {common: name for name, common in roots[root].own.items()}
        start = f" - cutlass.Int32({starts[root]})" if starts[root] else ""
        lines = [f"virtual_pid = {unit}{start}"]
        for stmt in parsed[root].decode:
            decode = cast("ast.Assign", _Rewrite(names).visit(copy.deepcopy(stmt)))
            # An integer of Python in one root can be a register in another.
            lines.append(
                f"{ast.unparse(decode.targets[0])} = "
                f"cutlass.Int32({ast.unparse(decode.value)})"
            )
        lines += [
            f"{name} = cutlass.Int32({values[at]})"
            for values, name in variables.items()
        ]
        lines += [
            f"{address} = {runtime}.descriptor_address({mine[reads[name]]}, {name})"
            for name, address in picked.items()
        ]
        return ast.parse("\n".join(lines)).body

    checks = [
        ast.parse(f"{runtime}.same_coordinates({name}, {', '.join(others)})").body[0]
        for name, common in reads.items()
        if name not in picked
        and (
            others := [
                other
                for root in parsed
                if root != first
                for other, theirs in roots[root].own.items()
                if theirs == common
            ]
        )
    ]

    # CuTe wants a name bound ahead of the branches that assign it.
    lowest, *others = sorted(starts, key=lambda root: starts[root])
    at = {root: at for at, root in enumerate(parsed)}
    chain: list[ast.stmt] = []
    for root in others:
        chain = [
            ast.If(
                test=ast.parse(
                    f"{unit} >= cutlass.Int32({starts[root]})", mode="eval"
                ).body,
                body=own(at[root], root),
                orelse=chain,
            )
        ]
    remaining = iter(ends)
    shared = _Rewrite({}, lambda _value: next(remaining))
    rest = [shared.visit(copy.deepcopy(stmt)) for stmt in code.rest]
    for stmt in rest:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and ast.unparse(node.func) == "cute.copy"
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in picked
            ):
                value = f"{runtime}.descriptor_at({picked[node.args[0].id]})"
                node.keywords.append(
                    ast.keyword("tma_desc_ptr", ast.parse(value, mode="eval").body)
                )
    return [*checks, *own(at[lowest], lowest), *chain, *rest]
