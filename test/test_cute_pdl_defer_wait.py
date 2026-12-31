"""A ``cute_pdl`` kernel that can run ahead of its dependency wait
(``cute_pdl_defer_wait``).

``helion/_compiler/cute/pdl_defer_wait.py`` (the wait-mode argument, the two
waits and the kernel's contract) and ``helion/runtime/cute/capture_pdl_launch.py``
(the launcher's side: the effects of a captured launch and its mode).

CPU: the knob on the config surface, renders of kernels it shapes and of
kernels it leaves alone, and the launcher's reading of the contract. GPU
(``cuda``): captured sequences whose launches the guard lets run ahead, or
holds at entry, with the results of the same launches run eagerly.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.passes import pdl
from helion._compiler.cute.pdl_defer_wait import DEFER_WAIT_ATTRIBUTE
from helion._compiler.cute.pdl_release import CUTE_PDL_RELEASE_DEFAULT
from helion._compiler.cute.pdl_release import generic_release_rendered
from helion._compiler.cute.pdl_release import spread_rendered
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_capture_replay import observed_wait_modes
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_render_target
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.scratch_kernels import unread_workspace
import helion.language as hl
from helion.runtime import cute_cuda_graph
from helion.runtime.cute import capture_pdl_launch
from helion.runtime.cute.capture_pdl import WaitMode

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_WAIT = "cute.arch.griddepcontrol_wait()"
_ROWS, _COLUMNS = 96, 256


@helion.kernel(static_shapes=True)
def _column_sums(x: torch.Tensor) -> torch.Tensor:
    """Reads one tensor, writes another: everything but the stores can run
    ahead of the wait."""
    rows, columns = x.shape
    out = torch.empty([columns], dtype=torch.float32, device=x.device)
    for tile in hl.tile(columns):
        out[tile] = torch.sum(x[:, tile], dim=0)
    return out


@helion.kernel(static_shapes=True)
def _accumulate(x: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    """Reads the tensor it writes: that read is behind the wait too."""
    rows, columns = x.shape
    for tile in hl.tile(columns):
        total[tile] = total[tile] + torch.sum(x[:, tile], dim=0)
    return total


@helion.kernel(static_shapes=True)
def _double(src: torch.Tensor) -> torch.Tensor:
    (columns,) = src.shape
    out = torch.empty_like(src)
    for tile in hl.tile(columns):
        out[tile] = src[tile] * 2.0
    return out


@helion.kernel(static_shapes=True)
def _noisy(x: torch.Tensor) -> torch.Tensor:
    """A kernel with a random number stream, which the knob leaves alone."""
    (columns,) = x.shape
    out = torch.empty_like(x)
    for tile in hl.tile(columns):
        out[tile] = x[tile] + torch.rand_like(x[tile])
    return out


@helion.kernel(static_shapes=True)
def _stacked(dev_ptrs: torch.Tensor, example: torch.Tensor) -> torch.Tensor:
    """Loads through a stack tensor: the buffers its pointer table names
    are no arguments of the kernel, so the launcher cannot know them."""
    count = hl.specialize(dev_ptrs.size(0))
    rows, columns = example.shape
    out = torch.empty(
        [count, rows, columns], dtype=example.dtype, device=example.device
    )
    for tile_r, tile_c in hl.tile([rows, columns]):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        out[:, tile_r, tile_c] = hl.load(tensors, [tile_r, tile_c])
    return out


def _larger(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.where(left >= right, left, right)


def _larger_key(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Declared pure, yet it loads through its operands: an access to
    global memory that no tensor argument of the kernel names. For renders
    only: a fold also evaluates its combine on values that are no elements
    (a lane without one), which this would load through."""
    keys = [
        hl.inline_asm_elementwise(
            "ld.global.f32 $0, [$1];",
            "=f,l",
            [address],
            dtype=torch.float32,
            is_pure=True,
            pack=1,
        )
        for address in (left, right)
    ]
    return torch.where(keys[0] >= keys[1], left, right)


@helion.kernel(static_shapes=True)
def _largest(addresses: torch.Tensor) -> torch.Tensor:
    """A custom combine of its operands alone."""
    out = torch.empty([addresses.size(0)], dtype=torch.int64, device=addresses.device)
    for tile in hl.tile(addresses.size(0)):
        out[tile] = hl.reduce(_larger, addresses[tile, :], dim=1)
    return out


def _below_the_count(
    starts: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Lists of unequal length: a block past the end of its list would
    store nothing (``cute_end_idle_blocks``)."""
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = i.index < starts[c + 1] - starts[c]
        hl.store(out, [c, i], x[i], extra_mask=mine)
    return out


@helion.kernel(static_shapes=True)
def _largest_key(addresses: torch.Tensor) -> torch.Tensor:
    """The same reduction with ``_larger_key``: the combine's statements
    are inlined into the kernel, its load among them."""
    out = torch.empty([addresses.size(0)], dtype=torch.int64, device=addresses.device)
    for tile in hl.tile(addresses.size(0)):
        out[tile] = hl.reduce(_larger_key, addresses[tile, :], dim=1)
    return out


def _matrix(device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.empty(_ROWS, _COLUMNS, dtype=torch.float32, device=device)


def _vector(device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.empty(_COLUMNS, dtype=torch.float32, device=device)


_ARGS: dict[str, Callable[[Any], tuple[torch.Tensor, ...]]] = {
    "column_sums": lambda device: (_matrix(device),),
    "accumulate": lambda device: (_matrix(device), _vector(device)),
    "double": lambda device: (_vector(device),),
    "noisy": lambda device: (_vector(device),),
    "stacked": lambda device: (
        torch.empty(3, dtype=torch.uint64, device=device),
        torch.empty(64, 64, device=device),
    ),
    "largest": lambda device: (torch.empty(64, 16, dtype=torch.int64, device=device),),
    "largest_key": lambda device: (
        torch.empty(64, 16, dtype=torch.int64, device=device),
    ),
    "below_the_count": lambda device: (
        torch.zeros(8, dtype=torch.int64, device=device),
        torch.empty(40, device=device),
        torch.empty(7, 40, device=device),
    ),
}
_KERNELS = {
    "column_sums": _column_sums,
    "accumulate": _accumulate,
    "double": _double,
    "noisy": _noisy,
    "stacked": _stacked,
    "largest": _largest,
    "largest_key": _largest_key,
    "below_the_count": helion.kernel(static_shapes=True)(_below_the_count),
}


def _config(bound: Any, **keys: object) -> helion.Config:
    """The kernel's default config with ``keys`` (``cute_pdl`` on unless
    they say otherwise)."""
    base = dict(bound.config_spec.default_config().config)
    return helion.Config.from_dict({**base, "cute_pdl": True, **keys})


# One render per kernel and config for the module.
_RENDERED: dict[tuple[str, str], str] = {}


def _render(name: str, *, cached: bool = True, **keys: object) -> str:
    """The module of ``_KERNELS[name]`` at ``_config``'s config; ``cached``
    is False for a test that patches the compiler."""
    key = (name, repr(sorted(keys.items())))
    if cached and key in _RENDERED:
        return _RENDERED[key]
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_KERNELS[name], _ARGS[name]("cpu"))
        code = bound.to_code(_config(bound, **keys))
    if cached:
        _RENDERED[key] = code
    return code


def _kernel(code: str) -> ast.FunctionDef:
    return next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )


def _contract(code: str) -> dict[str, Any] | None:
    for node in ast.parse(code).body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == DEFER_WAIT_ATTRIBUTE
        ):
            return cast("dict[str, Any]", ast.literal_eval(node.value))
    return None


def _waits(kernel: ast.FunctionDef, mode: str) -> tuple[int, int]:
    """The positions of the mode-0 wait and of the deferred wait among the
    kernel's top-level statements."""
    texts = [ast.unparse(statement) for statement in kernel.body]
    return (
        texts.index(f"if {mode} == 0:\n    {_WAIT}"),
        texts.index(f"if {mode} != 0:\n    {_WAIT}"),
    )


def _names(statements: list[ast.stmt]) -> set[str]:
    return {
        node.id
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Name)
    }


# --------------------------------------------------------------------------
# The knob
# --------------------------------------------------------------------------


def test_the_knob_is_a_boolean_that_no_search_samples() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_column_sums, (_matrix(),))
        spec = bound.config_spec
        assert "cute_pdl_defer_wait" not in spec._flat_fields()
        assert "cute_pdl_defer_wait" not in spec.default_config().config
        base = dict(spec.default_config().config)
        with pytest.raises(
            exc.InvalidConfig, match="cute_pdl_defer_wait must be a boolean"
        ):
            spec.normalize(helion.Config.from_dict(base | {"cute_pdl_defer_wait": 1}))
        # It rides on ``cute_pdl``: a config that names it keeps it there,
        # and an off value without the launch is dropped like the pad's.
        for pdl, value, kept in (
            (True, True, True),
            (True, False, True),
            (False, True, True),
            (False, False, False),
        ):
            config = helion.Config.from_dict(
                base | {"cute_pdl": pdl, "cute_pdl_defer_wait": value}
            )
            spec.normalize(config)
            assert ("cute_pdl_defer_wait" in config.config) is kept, (pdl, value)
            if kept:
                assert config.config["cute_pdl_defer_wait"] is value


def test_a_proposal_goes_without_the_knob_unless_the_overrides_name_it() -> None:
    # An LLM's reply reaches the search from outside its flat fields
    # (``ConfigSpec.search_proposal``): it is held to what a decoded
    # candidate holds, so it loses the knob, which no search proposes,
    # unless the search's overrides name it.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_column_sums, (_matrix(),))
        spec = bound.config_spec
        proposal = _config(bound, cute_pdl_defer_wait=True)
        assert proposal.config["cute_pdl_defer_wait"] is True
        admitted, returned = spec.search_proposal(proposal, {})
        assert returned == ("cute_pdl_defer_wait",)
        assert "cute_pdl_defer_wait" not in admitted.config
        assert admitted == _config(bound)
        kept, returned = spec.search_proposal(proposal, {"cute_pdl_defer_wait": True})
        assert returned == ()
        assert kept.config["cute_pdl_defer_wait"] is True


# --------------------------------------------------------------------------
# Renders
# --------------------------------------------------------------------------


def test_the_kernel_waits_at_entry_or_ahead_of_its_first_written_tensor() -> None:
    code = _render("column_sums", cute_pdl_defer_wait=True)
    contract = _contract(code)
    assert contract is not None
    kernel = _kernel(code)
    parameters = [argument.arg for argument in kernel.args.args]
    mode = contract["mode_param"]
    # The mode is the kernel's last runtime parameter (Constexpr ones, which
    # the wrapper bakes, may follow it).
    assert mode in parameters
    assert all(
        ast.unparse(cast("ast.expr", argument.annotation)) == "cutlass.Constexpr"
        for argument in kernel.args.args[parameters.index(mode) + 1 :]
    )
    entry, deferred = _waits(kernel, mode)
    assert entry < deferred
    # What runs between the two reads ``x`` and never names ``out``; the
    # statement behind the deferred wait is the first that does.
    between = kernel.body[entry + 1 : deferred]
    assert "x" in _names(between) and "out" not in _names(between)
    assert "out" in _names([kernel.body[deferred + 1]])
    # Both waits are the kernel's only ones.
    assert code.count(_WAIT) == 2
    # The launch passes mode 0, and the contract names the arguments.
    launch = next(
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_launcher"
    )
    arguments = [ast.unparse(argument) for argument in launch.args[2:]]
    assert arguments[contract["mode_idx"]] == "0"
    assert [arguments[index] for index in contract["tensor_idx"]] == ["x", "out"]
    assert contract["stored"] == [False, True]


def test_a_block_that_would_store_nothing_waits_before_it_ends() -> None:
    """``cute_end_idle_blocks`` ends a block past the end of its list ahead
    of its loads, and names no tensor the kernel writes.  The deferred wait
    stands ahead of that test: a launch whose blocks all ended without a
    wait would be complete while the kernel ahead of it still runs, and
    the kernel behind it waits for this launch alone."""
    code = _render("below_the_count", cute_pdl_defer_wait=True)
    contract = _contract(code)
    assert contract is not None
    kernel = _kernel(code)
    entry, deferred = _waits(kernel, contract["mode_param"])
    ends = [
        index
        for index, statement in enumerate(kernel.body)
        if "_cute_end_block(" in ast.unparse(statement)
    ]
    assert ends and entry < deferred < ends[0]
    assert code.count(_WAIT) == 2


def test_the_rest_of_the_kernel_is_the_cute_pdl_kernel() -> None:
    plain = _render("column_sums")
    assert _contract(plain) is None and plain.count(_WAIT) == 1
    code = _render("column_sums", cute_pdl_defer_wait=True)
    contract = cast("dict[str, Any]", _contract(code))
    mode = contract["mode_param"]
    module = ast.parse(code)
    kernel = _kernel(code)
    kernel = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == kernel.name
    )
    # Without the mode: its parameter, the deferred wait, the test around
    # the entry wait, the launch's 0 and the contract.
    entry, deferred = _waits(kernel, mode)
    kernel.body[entry] = cast("ast.If", kernel.body[entry]).body[0]
    del kernel.body[deferred]
    kernel.args.args = [
        argument for argument in kernel.args.args if argument.arg != mode
    ]
    for node in ast.walk(module):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_launcher"
        ):
            del node.args[2 + contract["mode_idx"]]
    module.body = [
        node
        for node in module.body
        if not (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == DEFER_WAIT_ATTRIBUTE
        )
    ]
    assert ast.unparse(module) == ast.unparse(ast.parse(plain))


def test_a_tensor_the_kernel_reads_and_writes_is_touched_behind_the_wait() -> None:
    code = _render("accumulate", cute_pdl_defer_wait=True)
    contract = cast("dict[str, Any]", _contract(code))
    kernel = _kernel(code)
    parameters = [argument.arg for argument in kernel.args.args]
    assert {
        parameters[index]: stored
        for index, stored in zip(
            contract["tensor_idx"], contract["stored"], strict=True
        )
    } == {"x": False, "total": True}
    # The kernel loads ``total`` before it sums ``x``: the deferred wait
    # precedes that load, the first statement that names the tensor.
    entry, deferred = _waits(kernel, contract["mode_param"])
    assert "total" not in _names(kernel.body[entry + 1 : deferred])
    assert ".load()" in ast.unparse(kernel.body[deferred + 1])
    assert "total" in _names([kernel.body[deferred + 1]])


def test_the_pad_and_the_release_are_those_of_cute_pdl() -> None:
    code = _render("column_sums", cute_pdl_defer_wait=True, cute_pdl_spread=True)
    plain = _render("column_sums", cute_pdl_spread=True)
    assert spread_rendered(code) is spread_rendered(plain)
    # The final selection's reader knows the mode-0 wait for the entry wait.
    assert generic_release_rendered(plain)
    assert generic_release_rendered(code)


def test_a_release_ahead_of_the_wait_gives_way_to_the_entry_release() -> None:
    # ``cute_pdl_release="launch"`` puts the release ahead of the kernel's
    # own wait.  A kernel with the contract is an anchor of the capture
    # guard, whose proof needs every CTA's trigger behind the mode-0 wait
    # (``capture_pdl.LaunchEffects``): it takes ``entry`` for ``launch``.
    release = "cute.arch.griddepcontrol_launch_dependents()"
    code = _render("column_sums", cute_pdl_defer_wait=True, cute_pdl_release="launch")
    contract = cast("dict[str, Any]", _contract(code))
    kernel = _kernel(code)
    entry, _deferred = _waits(kernel, contract["mode_param"])
    texts = [ast.unparse(statement) for statement in kernel.body]
    assert release not in texts[:entry]
    assert texts[entry + 1] == release
    # Without the contract the release stays ahead of the wait.
    plain = [
        ast.unparse(statement)
        for statement in _kernel(_render("column_sums", cute_pdl_release="launch")).body
    ]
    assert plain.index(release) < plain.index(_WAIT)


@pytest.mark.parametrize(
    ("name", "keys"),
    [
        # Without the dependent launch there is no wait to defer.
        ("column_sums", {"cute_pdl": False, "cute_pdl_defer_wait": True}),
        # A random number stream adds a kernel argument behind the mode.
        ("noisy", {"cute_pdl_defer_wait": True}),
        # A load through a stack tensor reads buffers the launch's effects
        # cannot name: ahead of the wait it could meet a pending write.
        ("stacked", {"cute_pdl_defer_wait": True}),
        # So could the load that a custom combine's inline assembly hides:
        # the combine's graph is no control-flow child of the kernel's, and
        # its statements are inlined where the reduction is lowered.
        ("largest_key", {"cute_pdl_defer_wait": True}),
    ],
)
def test_kernels_the_knob_leaves_alone(name: str, keys: dict[str, object]) -> None:
    code = _render(name, **keys)
    assert _contract(code) is None
    assert code == _render(name, **{**keys, "cute_pdl_defer_wait": False})


def test_a_custom_combine_of_its_operands_alone_keeps_the_contract() -> None:
    # ``_largest_key``'s kernel without the hidden load.
    assert _contract(_render("largest", cute_pdl_defer_wait=True)) is not None


@pytest.mark.parametrize("added", ["wrapper_only", "definition"])
def test_a_parameter_added_behind_the_reservation_drops_the_contract(
    monkeypatch: pytest.MonkeyPatch, added: str
) -> None:
    """``reserve`` runs ahead of the device-body passes, and a lowering of
    theirs can give the kernel parameters of its own, which follow the mode
    in its signature (the gathered pipeline's TMA descriptors; that kernel's
    host zero fill, a fill kernel, keeps it out of ``reserve`` today). The
    launcher patches the mode as the last device parameter of the launch it
    was given, so ``finalize`` reads the finished kernel again: with a
    wrapper-only parameter on the device function, or with a parameter
    behind the mode that is no Constexpr, the kernel keeps its entry wait
    and has no contract."""
    insert_spread_pad = pdl.insert_spread_pad

    def late_pass(fn: Any, definition: ast.FunctionDef, constexprs: Any) -> None:
        insert_spread_pad(fn, definition, constexprs)
        if added == "wrapper_only":
            fn.wrapper_only_params.append("late_descriptor")
        else:
            definition.args.args.append(ast.arg(arg="late_descriptor"))

    monkeypatch.setattr(pdl, "insert_spread_pad", late_pass)
    code = _render("column_sums", cached=False, cute_pdl_defer_wait=True)
    assert _contract(code) is None
    # The one wait, unconditional, as the ``cute_pdl`` kernel has it.
    kernel = _kernel(code)
    assert [ast.unparse(s) for s in kernel.body].count(_WAIT) == 1
    assert code.count(_WAIT) == 1


@helion.kernel(backend="cute", static_shapes=True)
def _two_phases(x: torch.Tensor) -> torch.Tensor:
    """Two phases with a grid barrier between them: as a persistent kernel
    it takes the barrier's semaphore, a tensor no graph names."""
    a = torch.empty_like(x)
    b = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        a[tile] = x[tile] + 1
    hl.barrier()
    for tile in hl.tile(x.numel()):
        b[tile] = a[tile] * 3
    return b


def test_a_tensor_argument_no_graph_names_keeps_the_entry_wait() -> None:
    # The persistent kernel adds into its grid barrier's semaphore, an
    # argument the lowering appends on its own: the writes of the kernel
    # are no longer the writes its graphs name, so it gets no wait mode
    # (a contract would count the semaphore among the tensors it only
    # reads).
    with (
        mock_cuda_unavailable(),
        forbid_native_compile(),
        cpu_render_target(fake_device_sm_count=148),
    ):
        bound = cpu_bind(_two_phases, (torch.empty(513),))
        code = bound.to_code(
            _config(bound, pid_type="persistent_blocked", cute_pdl_defer_wait=True)
        )
    kernel = _kernel(code)
    parameters = [argument.arg for argument in kernel.args.args]
    assert "x_grid_sem" in parameters and "pdl_wait_mode" not in parameters
    assert _contract(code) is None
    assert [ast.unparse(s) for s in kernel.body].count(_WAIT) == 1
    assert code.count(_WAIT) == 1


def test_the_contract_names_the_launch_a_dropped_scratch_argument_left() -> None:
    # ``cute_scratch_forwarding`` leaves the workspace unread, and its
    # parameter and launch argument go once the kernel is finished: the
    # arguments behind it move up, and the contract's positions are those
    # of the launch as it is called.
    kernel = helion.kernel(unread_workspace, backend="cute", static_shapes=True)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, (torch.empty(8, 256, dtype=torch.bfloat16),))
        spec = bound.config_spec
        code = bound.to_code(
            spec.normalized_config(
                _config(bound, cute_scratch_forwarding=True, cute_pdl_defer_wait=True)
            )
        )
    definition = _kernel(code)
    parameters = [argument.arg for argument in definition.args.args]
    assert parameters[:3] == ["x", "out", "pdl_wait_mode"]
    assert _contract(code) == {
        "mode_param": "pdl_wait_mode",
        "mode_idx": 2,
        "tensor_idx": [0, 1],
        "stored": [False, True],
    }
    (launch,) = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call)
        and node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == definition.name
    ]
    # (the kernel and its grid come first)
    assert [ast.unparse(argument) for argument in launch.args[2:5]] == ["x", "out", "0"]


# --------------------------------------------------------------------------
# The launcher's reading of the contract
# --------------------------------------------------------------------------


class _Kernel:
    """A stand-in for a compiled kernel: only its attributes are read."""


def _stand_in(contract: object) -> _Kernel:
    kernel = _Kernel()
    setattr(kernel, DEFER_WAIT_ATTRIBUTE, contract)
    return kernel


def test_a_contract_of_another_form_is_no_contract() -> None:
    good = {
        "mode_param": "m",
        "mode_idx": 2,
        "tensor_idx": [0, 1],
        "stored": [False, True],
    }
    assert capture_pdl_launch.has_capture_contract(_stand_in(good))
    assert not capture_pdl_launch.has_capture_contract(_Kernel())
    for broken in (
        None,
        [],
        {**good, "mode_idx": "2"},
        {**good, "mode_idx": 1},
        {**good, "tensor_idx": []},
        {**good, "tensor_idx": [0]},
        {**good, "stored": [0, 1]},
        {**good, "tensor_idx": (0, 1)},
    ):
        assert not capture_pdl_launch.has_capture_contract(_stand_in(broken)), broken


def test_a_launch_that_is_not_the_contracts_keeps_the_entry_wait() -> None:
    kernel = _stand_in(
        {
            "mode_param": "m",
            "mode_idx": 2,
            "tensor_idx": [0, 1],
            "stored": [False, True],
        }
    )
    x, out = torch.zeros(4), torch.zeros(4)
    prepare = capture_pdl_launch.prepare_capture_launch
    # Fewer arguments than the contract names, a mode that is not the
    # integer 0, and tensors that are not on a CUDA device.
    assert prepare(kernel, (x, out), (1,)) is None
    assert prepare(kernel, (x, out, 1), (1,)) is None
    assert prepare(kernel, (x, out, False), (1,)) is None
    assert prepare(kernel, (x, out, 0), (1,)) is None


# --------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------

_NEEDS_NODES = "capture dependency proof needs native CUDA graph nodes"
# ``pdl_applies``: below sm_90 a kernel has no dependent launch to defer a
# wait of, and no contract.
_NEEDS_SM90 = "programmatic dependent launch needs sm_90"


# One compile per kernel and config for the module: every test warms the
# kernels it launches before it captures them.
_COMPILED: dict[tuple[object, ...], Callable[..., torch.Tensor]] = {}


def _compiled(name: str, **keys: object) -> Callable[..., torch.Tensor]:
    # (a config that names no release has the default one)
    keys = {"cute_pdl_release": CUTE_PDL_RELEASE_DEFAULT, **keys}
    key = (name, *sorted(keys.items()))
    if key not in _COMPILED:
        bound = _KERNELS[name]._bind_isolated(_ARGS[name](DEVICE))
        _COMPILED[key] = bound.compile_config(
            _config(bound, cute_pdl_defer_wait=True, **keys)
        )
    return _COMPILED[key]


def _integers(seed: int, *shape: int) -> torch.Tensor:
    """Small integers: every sum of them is exact in fp32, in any order."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-8, 9, shape, generator=generator).to(torch.float32).to(DEVICE)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0), reason=_NEEDS_SM90)
@skipIfRefEager(_NEEDS_NODES)
@pytest.mark.parametrize("release", ["auto", "exit"])
def test_cuda_a_launch_runs_ahead_of_a_kernel_that_writes_none_of_its_operands(
    release: str,
) -> None:
    sums = _compiled("column_sums", cute_pdl_release=release)
    double = _compiled("double", cute_pdl_release=release)
    x0, x1 = _integers(1, _ROWS, _COLUMNS), _integers(2, _ROWS, _COLUMNS)
    # Warm launches: the launcher reads the argument layout of the last one.
    double(sums(x0))
    torch.cuda.synchronize()
    with observed_wait_modes() as modes, cute_cuda_graph() as graph:
        a = sums(x0)
        b = sums(x1)
        c = double(a)
        d = sums(x0)
        e = double(c)
    torch.cuda.synchronize()
    assert modes == [
        # Nothing the guard knows precedes the first launch.
        WaitMode.EARLY,
        # ``a`` is all the launch ahead writes, and this one reads ``x1``.
        WaitMode.BEFORE_WRITES,
        # ``a`` may still be written: the launch ahead ran beside its writer.
        WaitMode.EARLY,
        # Behind a launch that waited at entry only ``c`` is pending.
        WaitMode.BEFORE_WRITES,
        # ... which this launch reads.
        WaitMode.EARLY,
    ]
    for trial in range(3):
        # The captured addresses stay; their contents may change.
        x0.copy_(_integers(10 + trial, _ROWS, _COLUMNS))
        x1.copy_(_integers(20 + trial, _ROWS, _COLUMNS))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(a, x0.sum(dim=0)) and torch.equal(d, a)
        assert torch.equal(b, x1.sum(dim=0))
        assert torch.equal(c, a * 2.0) and torch.equal(e, a * 4.0)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0), reason=_NEEDS_SM90)
@skipIfRefEager(_NEEDS_NODES)
def test_cuda_a_tensor_read_and_written_waits_for_the_launch_that_wrote_it() -> None:
    # Every launch adds its column sums to one total. Each reads its own
    # matrix ahead of the wait and the total behind it, so the launches
    # overlap and the adds still happen in launch order: a launch that read
    # the total early would lose the adds of the launches still running.
    accumulate = _compiled("accumulate")
    matrices = [_integers(seed, _ROWS, _COLUMNS) for seed in range(6)]
    total = torch.zeros(_COLUMNS, device=DEVICE)
    accumulate(matrices[0], total)
    torch.cuda.synchronize()
    with observed_wait_modes() as modes, cute_cuda_graph() as graph:
        for matrix in matrices:
            accumulate(matrix, total)
    assert modes == [WaitMode.EARLY] + [WaitMode.BEFORE_WRITES] * 5
    expected = sum(matrix.sum(dim=0) for matrix in matrices)
    for _ in range(20):
        total.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(total, expected)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0), reason=_NEEDS_SM90)
@skipIfRefEager(_NEEDS_NODES)
def test_cuda_an_operand_inside_a_pending_output_holds_the_entry_wait() -> None:
    sums = _compiled("column_sums")
    double = _compiled("double")
    x = _integers(3, _ROWS, _COLUMNS)
    held = torch.zeros(2 * _COLUMNS, device=DEVICE)
    double(sums(x))
    double(held[_COLUMNS:])
    torch.cuda.synchronize()
    with observed_wait_modes() as modes, cute_cuda_graph() as graph:
        a = sums(x)
        # A view of another storage: nothing pending overlaps it.
        b = double(held[_COLUMNS:])
        # ``a`` itself: the launch that writes it may still run.
        c = double(a)
    assert modes == [WaitMode.EARLY, WaitMode.BEFORE_WRITES, WaitMode.EARLY]
    held.copy_(torch.arange(2.0 * _COLUMNS, device=DEVICE))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(b, held[_COLUMNS:] * 2.0)
    assert torch.equal(c, x.sum(dim=0) * 2.0)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0), reason=_NEEDS_SM90)
@skipIfRefEager(_NEEDS_NODES)
def test_cuda_eager_launches_and_kernels_without_the_knob_wait_at_entry() -> None:
    sums = _compiled("column_sums")
    plain_bound = _column_sums._bind_isolated((_matrix(DEVICE),))
    plain = plain_bound.compile_config(_config(plain_bound))
    x0, x1 = _integers(4, _ROWS, _COLUMNS), _integers(5, _ROWS, _COLUMNS)
    with observed_wait_modes() as modes:
        # Eager: no captured node to prove anything about.
        a, b = sums(x0), sums(x1)
        torch.cuda.synchronize()
        assert modes == []
        assert torch.equal(a, x0.sum(dim=0)) and torch.equal(b, x1.sum(dim=0))
        plain(x0)
        torch.cuda.synchronize()
        with cute_cuda_graph() as graph:
            # Behind a kernel without the contract the guard knows nothing.
            c = plain(x0)
            d = sums(x1)
            e = sums(x0)
    assert modes == [WaitMode.EARLY, WaitMode.BEFORE_WRITES]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(c, x0.sum(dim=0)) and torch.equal(e, c)
    assert torch.equal(d, x1.sum(dim=0))
