"""Host helpers for dependent-launch correctness tests.

Triton stays lazy so CPU source tests can import these helpers without it.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from torch._inductor.codecache import PyCodeCache

import helion
from helion._compiler.cute.host_zero_fill_launches import MAX_FILL_NUMEL
from helion._compiler.cute.pdl_release import ZERO_FILL_KERNEL_PREFIX
from helion._compiler.cute.pdl_release import device_kernels

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    import torch

    from helion.runtime.kernel import BoundKernel


WAIT_CALL = "cute.arch.griddepcontrol_wait()"

PRODUCER_GRID = 128
PRODUCER_BLOCK = 1024
# The producer's spin count ahead of its stores in the missing-wait controls.
# Launched eagerly, the producer must outlive the host's launch latency for a
# control to expose its race; in a CUDA graph it keeps the stores well after
# the dependent's start.
CONTROL_DELAY = 4096


def triton_kernels() -> ModuleType:
    """Import the native producer/consumer kernels only when executed."""
    import helion._testing.cute_pdl_kernels as kernels

    return kernels


def produce(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    delay: int = 64,
    release: bool = True,
    grid: int = PRODUCER_GRID,
    block: int = PRODUCER_BLOCK,
) -> None:
    """Copy through an optionally releasing, delayed Triton producer."""
    n = dst.numel()
    elements = (n + grid - 1) // grid
    per_program = (elements + block - 1) // block * block
    triton_kernels()._late_writer[(grid,)](
        src.view(-1),
        dst.view(-1),
        n,
        per_program,
        delay,
        RELEASE=release,
        BLOCK=block,
    )


def attribute_only_control(
    bound: BoundKernel,
    source: str,
    *,
    expected_waits: int = 1,
    strip_count: int | None = None,
) -> Callable[..., object]:
    """Keep the real dependent-launch attribute but remove wait(s).

    By default expects a single wait and replaces it. Multi-role kernels that
    need to keep a later role's wait (e.g. a CLC scheduler warp) can pass
    ``expected_waits`` and ``strip_count`` to strip only the leading wait(s).
    """
    lines = source.splitlines()
    assert sum(WAIT_CALL in line for line in lines) == expected_waits
    # A guarded wait may be the only statement in an if-body. Preserve that
    # empty control arm while removing the synchronization being tested.
    remaining = expected_waits if strip_count is None else strip_count
    kept = []
    for line in lines:
        if remaining > 0 and WAIT_CALL in line:
            kept.append(line.replace(WAIT_CALL, "pass"))
            remaining -= 1
        else:
            kept.append(line)
    control_source = "\n".join(kept) + "\n"
    module = PyCodeCache.load(control_source)
    bound.env.backend.annotate_compiled_module(
        module, control_source, bound.kernel.name
    )
    return getattr(module, bound.kernel.name)


def kernel_definition(code: str) -> ast.FunctionDef:
    """Select the kernel proper, excluding auxiliary zero-fill kernels."""
    (kernel,) = device_kernels(ast.parse(code))
    return kernel


_RELEASE = "cute.arch.griddepcontrol_launch_dependents()"


_ATTRIBUTE = "._helion_cute_use_pdl = True"


# Attribute names of calls that touch memory or take part in dependent launch.
_MEMORY_TOKENS = (
    "load",
    "store",
    "copy",
    "atomic",
    "cp_async",
    "tma",
    "mbarrier",
    "fence",
    "griddepcontrol",
)


def _fill_kernels(code: str) -> list[ast.FunctionDef]:
    """The zero-fill kernels a ``cute_pdl`` kernel's host zero fills launch
    as (``host_zero_fill_launches``): one per surviving ``torch.zeros``."""
    return [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef)
        and node.name.startswith(ZERO_FILL_KERNEL_PREFIX)
    ]


def _on_and_off(bound: BoundKernel, config: dict[str, object]) -> tuple[str, str]:
    spec = bound.config_spec
    base = {key: value for key, value in config.items() if key != "cute_pdl"}
    on = bound.to_code(
        spec.normalized_config(helion.Config.from_dict(base | {"cute_pdl": True}))
    )
    off = bound.to_code(spec.normalized_config(helion.Config.from_dict(base)))
    return on, off


def _release_block(kernel: ast.FunctionDef, start: int) -> int:
    """The number of statements of the entry release at ``start``: the plain
    release, or ``last_wave``'s CTA index and guard; 0 when none is there."""
    statements = [ast.unparse(s) for s in kernel.body[start : start + 2]]
    if statements[:1] == [_RELEASE]:
        return 1
    if len(statements) == 2 and statements[0] == _CTA_INDEX:
        return 2
    return 0


def _late_wait_names(code: str) -> set[str]:
    """The host names of the zero fills launched as fill kernels: behind
    them a kernel's wait moves down to the first touch of a filled tensor
    (``passes.pdl.place_late_wait``)."""
    fills = {fill.name for fill in _fill_kernels(code)}
    names: set[str] = set()
    for node in ast.walk(ast.parse(code)):
        # ``_launcher(fill, (grid,), out.view(-1), block=...)``
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and len(node.value.args) >= 3
            and isinstance(node.value.args[0], ast.Name)
            and node.value.args[0].id in fills
        ):
            continue
        view = node.value.args[2]
        if (
            isinstance(view, ast.Call)
            and isinstance(view.func, ast.Attribute)
            and isinstance(view.func.value, ast.Name)
        ):
            names.add(view.func.value.id)
    return names


def _statements_ahead_of_the_wait(
    kernel: ast.FunctionDef, filled: set[str] | frozenset[str] = frozenset()
) -> list[str]:
    """The wait is a top-level statement of the kernel body and nothing ahead
    of it touches memory, at any nesting depth: no tensor indexing and no
    call that loads, stores, copies, syncs a barrier or speaks
    ``griddepcontrol``.  Returns what does precede it.

    A kernel whose zero fills launch as fill kernels (``filled`` names them)
    may wait late, below a memory-touching loop, right before the first
    touch of a filled tensor; its entry release then leads the body.  Such
    a kernel's statements ahead of the wait may touch memory but never a
    filled tensor; the release block is left out of the returned list.  So
    is the plain release right before the wait (``launch``)."""
    waits = [
        index
        for index, statement in enumerate(kernel.body)
        if ast.unparse(statement) == WAIT_CALL
    ]
    assert len(waits) == 1, ast.unparse(kernel)[:600]
    ahead = kernel.body[: waits[0]]
    if (
        waits[0] > 0
        and _release_block(kernel, 0)
        and any(isinstance(statement, (ast.For, ast.While)) for statement in ahead)
    ):
        # The late form: the entry release leads, a memory-touching loop
        # runs ahead of the wait and no statement ahead touches a filled
        # tensor.
        ahead = ahead[_release_block(kernel, 0) :]
        for statement in ahead:
            assert not any(
                isinstance(node, ast.Name) and node.id in filled
                for node in ast.walk(statement)
            ), ast.unparse(statement)
        return [ast.unparse(statement) for statement in ahead]
    if ahead and ast.unparse(ahead[-1]) == _RELEASE:
        ahead = ahead[:-1]
    for statement in ahead:
        for node in ast.walk(statement):
            assert not isinstance(node, ast.Subscript), ast.unparse(statement)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert not any(token in node.func.attr for token in _MEMORY_TOKENS), (
                    ast.unparse(statement)
                )
    return [ast.unparse(statement) for statement in ahead]


def _assert_only_the_dependent_launch_differs(on: str, off: str) -> list[str]:
    kernel = kernel_definition(on)
    ahead = _statements_ahead_of_the_wait(kernel, _late_wait_names(on))
    main = ast.unparse(kernel)
    assert main.count(WAIT_CALL) == 1
    attributes = [
        ast.unparse(node)
        for node in ast.parse(on).body
        if isinstance(node, ast.Assign) and ast.unparse(node).endswith(_ATTRIBUTE)
    ]
    assert attributes.count(f"{kernel.name}{_ATTRIBUTE}") == 1
    # The default placement (``auto``) releases the dependents right after
    # the wait while the grid fits in one wave (``_implicit_pdl_release``);
    # a grid that needs more waves, or one sized at runtime, releases from
    # the CTAs of its last wave (``_last_wave_guard``).
    assert main.count(_RELEASE) == 1
    _last_wave_guard(on)
    # A host zero fill the kernel keeps launches as a fill kernel of the
    # module, itself waiting and releasing at entry, ahead of the kernel.
    for fill in _fill_kernels(on):
        assert [ast.unparse(s) for s in fill.body[:2]] == [WAIT_CALL, _RELEASE]
        assert attributes.count(f"{fill.name}{_ATTRIBUTE}") == 1
    assert WAIT_CALL not in off and _ATTRIBUTE not in off and _RELEASE not in off
    assert ZERO_FILL_KERNEL_PREFIX not in off
    assert _without_dependent_launch(on) == ast.unparse(ast.parse(off))
    return ahead


_ZEROS_OF_EMPTY = {
    "empty": "zeros",
    "empty_like": "zeros_like",
    "new_empty": "new_zeros",
}


def _is_fill_launch(statement: ast.stmt, fills: set[str]) -> bool:
    """Whether ``statement`` launches one of the ``fills`` kernels: the plain
    launch, or, for a tensor the host sizes at runtime, the launch behind the
    host bound on the element count with the memset (``zero_()``) past it
    (the fill kernel counts in Int32: ``MAX_FILL_NUMEL``)."""
    if isinstance(statement, ast.If):
        if len(statement.body) != 1 or not _is_fill_launch(statement.body[0], fills):
            return False
        assert ast.unparse(statement.test).endswith(f".numel() < {MAX_FILL_NUMEL}")
        assert [ast.unparse(s) for s in statement.orelse] == [
            f"{ast.unparse(statement.test).split('.numel()')[0]}.zero_()"
        ]
        return True
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.args[0], ast.Name)
        and statement.value.args[0].id in fills
    )


def _without_dependent_launch(code: str) -> str:
    """``code`` without the launch attribute, the wait and the release (the
    plain one or the index and guard of ``last_wave``), and without the
    zero-fill kernels (their definitions, attributes and launches; the
    ``empty`` each launch follows reads ``zeros`` again), unparsed (comments
    dropped) for comparison with the knob-off code."""
    module = ast.parse(code)
    name = kernel_definition(code).name
    fills = {fill.name for fill in _fill_kernels(code)}
    attributes = {f"{owner}{_ATTRIBUTE}" for owner in (name, *fills)}
    module.body = [
        node
        for node in module.body
        if not (isinstance(node, ast.Assign) and ast.unparse(node) in attributes)
        and not (isinstance(node, ast.FunctionDef) and node.name in fills)
    ]
    (kernel,) = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    statements = [ast.unparse(s) for s in kernel.body]
    wait = statements.index(WAIT_CALL)
    if wait > 0 and statements[wait - 1] == _RELEASE:
        # The release right ahead of the wait (``launch``), below whatever
        # the passes hoisted above both.
        del kernel.body[wait - 1 : wait + 1]
    elif wait > 0 and _release_block(kernel, 0):
        # The late wait: the release block leads the body, the wait follows
        # the loop ahead of the first touch of a filled tensor.
        del kernel.body[wait]
        del kernel.body[: _release_block(kernel, 0)]
    else:
        del kernel.body[wait : wait + 1 + _release_block(kernel, wait + 1)]
    if fills:
        (host,) = [
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name != name
        ]
        # The timer treats the dependent fills and their consumer as
        # one sequence. The count is the only extra host attribute.
        count = f"{host.name}._helion_cute_launches = {1 + len(fills)}"
        (attribute,) = [
            node
            for node in module.body
            if isinstance(node, ast.Assign) and ast.unparse(node) == count
        ]
        module.body.remove(attribute)
        body: list[ast.stmt] = []
        for statement in host.body:
            if not _is_fill_launch(statement, fills):
                body.append(statement)
                continue
            allocation = body[-1]
            assert isinstance(allocation, ast.Assign)
            factory = allocation.value
            assert isinstance(factory, ast.Call) and isinstance(
                factory.func, ast.Attribute
            )
            factory.func.attr = _ZEROS_OF_EMPTY[factory.func.attr]
        host.body = body
    return ast.unparse(module)


_CTA_INDEX = (
    "pdl_cta = cutlass.Int32(cute.arch.block_idx()[0]) + "
    "cutlass.Int32(cute.arch.grid_dim()[0]) * "
    "(cutlass.Int32(cute.arch.block_idx()[1]) + "
    "cutlass.Int32(cute.arch.grid_dim()[1]) * cutlass.Int32(cute.arch.block_idx()[2]))"
)


def _last_wave_guard(code: str) -> str | None:
    """The condition of the guard ``last_wave`` adds after the wait when the
    grid needs more than one wave (preceded by the CTA's dispatch-order
    index; the release is the guard's only statement, the else branch is
    empty); ``None`` when the kernel releases at plain entry (the release is
    the statement right after the wait) or right ahead of the wait
    (``launch``)."""
    kernel = kernel_definition(code)
    statements = [ast.unparse(s) for s in kernel.body]
    wait = statements.index(WAIT_CALL)
    if wait > 0 and statements[wait - 1] == _RELEASE:
        return None
    # The release block follows the wait, or leads the body ahead of a late
    # wait (a kernel whose zero fills launch as fill kernels).
    start = 0 if wait > 0 and _release_block(kernel, 0) else wait + 1
    if statements[start] == _RELEASE:
        return None
    assert statements[start] == _CTA_INDEX
    condition, body, orelse, nothing = statements[start + 1].split("\n")
    assert (body, orelse, nothing) == (f"    {_RELEASE}", "else:", "    pass")
    return condition
