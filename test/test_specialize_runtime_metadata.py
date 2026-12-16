from __future__ import annotations

import ast
import contextlib
import dataclasses
import inspect
from types import ModuleType
from types import SimpleNamespace

import pytest
import torch
from torch._higher_order_ops.effects import _EffectType
from torch._higher_order_ops.effects import _register_effectful_op
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.schema_check_mode import SchemaCheckMode
from torch.overrides import TorchFunctionMode
from torch.utils._device import DeviceContext
from torch.utils._python_dispatch import TorchDispatchMode

import helion
from helion._compiler import type_info
from helion._compiler.tensor_utils import HOST_DISPATCH_MODES
from helion._compiler.tensor_utils import call_modes_held
from helion._compiler.tensor_utils import exact_tensor
from helion._compiler.tensor_utils import function_modes_trusted
from helion._compiler.tensor_utils import host_modes_trusted
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.binding_observation import observe_compiled_binding
from helion._testing.binding_observation import scalar_additions
from helion._testing.tunable_fragments import load_host_function
from helion.exc import TypeInferenceError
import helion.language as hl
from helion.runtime.kernel import BoundKernel
from helion.runtime.kernel import _HostModesTrustedExtractor

pytestmark = pytest.mark.cpu_only


def _post_mutation(x, flag: int):
    if flag > 0:
        x.t_()
    width = hl.specialize(x.size(1))
    out = torch.empty((x.size(0),), dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        out[row] = x[row, :].sum(-1) + width
    return x, out


@pytest.mark.parametrize("flag", [0, 1])
@skipIfRefEager("checks a compile-time error, which ref mode does not raise")
def test_post_mutation_specialization_requires_an_entry_input_source(flag):
    kernel = helion.kernel(_post_mutation, static_shapes=True)
    x = torch.arange(35, dtype=torch.float32).reshape(5, 7)
    with (
        cpu_render_target(),
        pytest.raises(TypeInferenceError, match="entry input.*before.*mutation"),
    ):
        kernel.bind((x, flag))
    assert x.shape == (5, 7)
    assert not kernel._bound_kernels


def _before_mutation(x, flag: hl.constexpr):
    width = hl.specialize(x.size(0) if flag > 0 else x.size(1))
    output_size = hl.specialize(x.size(1) if flag > 0 else x.size(0))
    if flag > 0:
        x.t_()
    out = torch.empty((output_size,), dtype=x.dtype, device=x.device)
    for row in hl.tile(output_size):
        out[row] = width
    return x, out


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_specializing_input_metadata_before_mutation_preserves_valid_replay():
    kernel = helion.kernel(_before_mutation, static_shapes=True)
    with cpu_render_target():
        bindings = []
        for flag in (1, 0, 1):
            x = torch.arange(35, dtype=torch.float32).reshape(5, 7)
            bound = kernel.bind((x, flag))
            bindings.append(bound)
            entry = load_host_function(
                bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
            )
            value, out = entry(x, flag)
            assert value.shape == ((7, 5) if flag else (5, 7))
            assert out.shape == (value.size(0),)
        assert bindings[0] is bindings[2]
        assert bindings[0] is not bindings[1]


def _input_backed(x, scalar: int):
    width = hl.specialize(x.size(1))
    pitch = hl.specialize(x.stride(0))
    value = hl.specialize(scalar)
    out = torch.empty((x.size(0),), dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        out[row] = width + pitch + value
    return out


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_input_backed_size_stride_and_scalar_specialization_still_bind():
    kernel = helion.kernel(_input_backed, static_shapes=False)
    x = torch.empty(5, 7)
    padded = torch.empty_strided((5, 7), (8, 1))
    with cpu_render_target():
        original = kernel.bind((x, 3))
        assert kernel.bind((torch.empty_like(x), 3)) is original
        changed_stride = kernel.bind((padded, 3))
        changed_scalar = kernel.bind((x, 4))
        assert changed_stride is not original
        assert changed_scalar is not original
        for bound in (original, changed_stride, changed_scalar):
            ast.parse(bound.to_code(bound.config_spec.default_config()))


@torch.library.custom_op("helion_test::passthrough", mutates_args=())
def _passthrough(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@_passthrough.register_fake
def _(x):
    return torch.empty_like(x)


# An operator whose non-default overload alone has a registered effect: a
# packet call's effect lookup follows the overload the dispatcher picks.
_LIB = torch.library.Library("helion_test", "FRAGMENT")
_LIB.define("tagged(Tensor x) -> Tensor")
_LIB.define("tagged.note(str s) -> ()")
_LIB.impl("tagged", lambda x: x.clone(), "CompositeExplicitAutograd")
_LIB.impl("tagged.note", lambda s: None, "CompositeExplicitAutograd")
_register_effectful_op(torch.ops.helion_test.tagged.note, _EffectType.ORDERED)


# An operator of another namespace named like aten.clone.
@torch.library.custom_op("helion_test_ns::clone", mutates_args=())
def _other_clone(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@_other_clone.register_fake
def _(x):
    return torch.empty_like(x)


# A module attribute holding an operator, reached without a torch.ops lookup.
_ALIASES = ModuleType("helion_test_aliases")
_ALIASES.clone = torch.ops.aten.clone


def _after_operator(x, mode: hl.constexpr):
    hl.specialize(x.size())
    hl.specialize(x.stride())
    flat = x.view(-1)
    if mode == "packet":
        torch.ops.aten.clone(x)
    elif mode == "method":
        x.clone()
    elif mode == "module":
        _ALIASES.clone(x)
    elif mode == "permute":
        # Changes a fresh tensor's metadata, not flat's: checked like t_() on
        # it. Not x: torch nightly's meta check rejects restriding an input
        # whose storage offset is symbolic, x.t_() included.
        torch.ops.aten.t_.default(torch.empty_like(x))
    elif mode == "custom":
        # A torch.library operator with a Python fake kernel.
        torch.ops.helion_test.passthrough(x)
    elif mode == "custom_overload":
        # Its overload, which dispatches through its PyObject dispatcher
        # record on torch 2.14+.
        torch.ops.helion_test.passthrough.default(x)
    elif mode == "resolved":
        # A packet call resolving to tagged.default, which has no effect.
        torch.ops.helion_test.tagged(x)
    elif mode == "resolved_effect":
        # A packet call resolving to tagged.note, which has one.
        torch.ops.helion_test.tagged("")
    elif mode == "restride":
        # Changes flat's own metadata, which the tracker sees.
        torch.ops.aten.as_strided_.default(flat, (flat.size(0) // 2,), (2,), 0)
    elif mode == "overload_effect":
        # A registered effect may reach any tensor.
        torch.ops.aten._print.default("")
    elif mode == "packet_effect":
        torch.ops.aten._print("")
    else:
        raise AssertionError(mode)
    out = torch.empty_like(flat)
    for tile in hl.tile(flat.size(0)):
        out[tile] = flat[tile]
    return out


# Triton passes a non-literal stride as a kernel argument; CuTe always reads
# strides from the tensor layout, so its code shows no difference.
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "mode",
    [
        "packet",
        "method",
        "module",
        "permute",
        "custom",
        "custom_overload",
        "resolved",
        "restride",
        "overload_effect",
        "packet_effect",
        "resolved_effect",
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_torch_ops_calls_keep_view_strides_unless_they_change(mode):
    # Looking up and calling a torch.ops operator keeps the exact layout of a
    # specialized input's view unless the call restrides it or the operator
    # has a registered effect.
    # Before torch 2.14 nothing links an overload to its entry: opaque there.
    linked = hasattr(torch.ops.aten.clone.default, "_cpp_dispatch_handle")
    opaque = mode in ("restride", "overload_effect", "packet_effect", "resolved_effect")
    opaque = opaque or (mode in ("permute", "custom_overload") and not linked)
    if type_info._get_effect is None and not opaque:
        pytest.skip("this torch has no effect query: every torch.ops call is opaque")
    kernel = helion.kernel(_after_operator, static_shapes=False)
    with cpu_render_target():
        bound = kernel.bind((torch.empty(4, 8), mode))
        code = bound.to_code(bound.config_spec.default_config())
    assert ("flat_stride_0" in code) == opaque


def _patched_operator(x, call: hl.constexpr):
    hl.specialize(x.size())
    hl.specialize(x.stride())
    flat = x.view(-1)
    if call == "alias":
        torch.ops.aten.helion_test_alias(x)
    elif call == "overload":
        torch.ops.aten.clone.default(x)
    elif call == "custom":
        torch.ops.helion_test.passthrough.default(x)
    elif call == "print":
        torch.ops.aten._print.default("")
    elif call == "module":
        _ALIASES.clone(x)
    else:
        torch.ops.aten.clone(x)
    out = torch.empty_like(flat)
    for tile in hl.tile(flat.size(0)):
        out[tile] = flat[tile]
    return out


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "patch",
    [
        "descriptor",
        "call",
        "init",
        "dispatch",
        "builtin_dispatch",
        "dispatcher_record",
        "packet_swap",
        "namespace_swap",
        "overload_swap",
        "fake_dispatch_type",
        "foreign_dispatch_type",
        "reschema_overload",
        "no_effect_query",
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_patched_operator_hooks_stay_opaque(monkeypatch, patch):
    # A Python hook on the registry may run anything on lookup or call; a torch
    # without the effect query cannot prove a call free of effects.
    packet = torch._ops.OpOverloadPacket
    if patch == "no_effect_query":
        monkeypatch.setattr(type_info, "_get_effect", None)
    elif patch == "descriptor":
        monkeypatch.setattr(
            type(torch.ops.aten),
            "helion_test_alias",
            property(lambda self: torch.ops.aten.alias),
            raising=False,
        )
    elif patch == "call":
        call = packet.__call__
        monkeypatch.setattr(
            packet,
            "__call__",
            lambda self, *args, **kwargs: call(self, *args, **kwargs),
        )
    elif patch == "init":
        init = packet.__init__
        monkeypatch.setattr(
            packet,
            "__init__",
            lambda self, *args, **kwargs: init(self, *args, **kwargs),
        )
    elif patch == "builtin_dispatch":
        # Another builtin as the entry (not the operator's native one).
        monkeypatch.setattr(torch.ops.aten.clone, "_op", id)
    elif patch == "packet_swap":
        # Another operator's native entries, which an effect lookup by this
        # operator's name would not cover.
        monkeypatch.setattr(torch.ops.aten.clone, "_op", torch.ops.aten.alias._op)
    elif patch == "namespace_swap":
        # The same name in another namespace.
        other = torch.ops.helion_test_ns.clone._op
        monkeypatch.setattr(torch.ops.aten.clone, "_op", other)
    elif patch == "overload_swap":
        alias = torch.ops.aten.alias.default._op
        monkeypatch.setattr(torch.ops.aten.clone.default, "_op", alias)
    elif patch == "fake_dispatch_type":
        # A Python class posing as torch.library's dispatch callable.
        overload = torch.ops.helion_test.passthrough.default
        if getattr(overload, "_pyobj_dispatcher", None) is None:
            pytest.skip("this torch has no PyObject dispatcher records")

        class _PyObjectDispatchFunc:
            # Named like the static type: only being a heap type gives it away.
            __module__ = "torch._C"
            __qualname__ = "_PyObjectDispatchFunc"

            def __call__(self, *args, **kwargs):
                return overload._cpp_dispatch_handle(*args, **kwargs)

        fake = _PyObjectDispatchFunc()
        monkeypatch.setattr(overload, "_op", fake)
        monkeypatch.setattr(
            overload,
            "_pyobj_dispatcher",
            dataclasses.replace(overload._pyobj_dispatcher, dispatch=fake),
        )
    elif patch == "foreign_dispatch_type":
        # A static type from elsewhere (a builtin) as the dispatch callable.
        overload = torch.ops.helion_test.passthrough.default
        if getattr(overload, "_pyobj_dispatcher", None) is None:
            pytest.skip("this torch has no PyObject dispatcher records")
        monkeypatch.setattr(overload, "_op", id)
        monkeypatch.setattr(
            overload,
            "_pyobj_dispatcher",
            dataclasses.replace(overload._pyobj_dispatcher, dispatch=id),
        )
    elif patch == "reschema_overload":
        # An effectful overload's schema naming an operator without one.
        schema = torch.ops.aten.clone.default._schema
        monkeypatch.setattr(torch.ops.aten._print.default, "_schema", schema)
    elif patch == "dispatch":
        op = torch.ops.aten.clone._op
        shim = lambda *args, **kwargs: op(*args, **kwargs)  # noqa: E731
        monkeypatch.setattr(torch.ops.aten.clone, "_op", shim)
    elif patch == "dispatcher_record":
        # A stand-in for a torch.library overload's dispatcher record, around
        # its real dispatch callable.
        overload = torch.ops.helion_test.passthrough.default
        if getattr(overload, "_pyobj_dispatcher", None) is None:
            pytest.skip("this torch has no PyObject dispatcher records")
        real = overload._pyobj_dispatcher
        stand_in = SimpleNamespace(dispatch=real.dispatch, redispatch=real.redispatch)
        monkeypatch.setattr(overload, "_pyobj_dispatcher", stand_in)
    else:
        raise AssertionError(patch)
    kernel = helion.kernel(_patched_operator, static_shapes=False)
    with cpu_render_target():
        entry = {
            "descriptor": "alias",
            # Also reached through a module attribute, past the lookup check.
            "call": "module",
            "init": "module",
            "overload_swap": "overload",
            "fake_dispatch_type": "custom",
            "foreign_dispatch_type": "custom",
            "dispatcher_record": "custom",
            "reschema_overload": "print",
        }.get(patch, "packet")
        bound = kernel.bind((torch.empty(4, 8), entry))
        code = bound.to_code(bound.config_spec.default_config())
    assert "flat_stride_0" in code


class _PassthroughFunctionMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


class _PassthroughDispatchMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


class _PassthroughPreDispatchMode(SchemaCheckMode):
    # Pushed on the pre-dispatch stack, which only a few mode classes may use.
    def __init__(self):
        super().__init__()
        self._dispatch_key = torch._C.DispatchKey.PreDispatch

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("user_mode", ["function", "dispatch", "pre_dispatch"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_user_torch_modes_make_torch_ops_calls_opaque(user_mode):
    # A user's torch mode runs Python inside every torch.ops call, which may
    # restride tensors the call does not take. Whether one is active is part
    # of the binding's cache key, in both directions.
    if type_info._get_effect is None:
        pytest.skip("this torch has no effect query: every torch.ops call is opaque")
    kernel = helion.kernel(_after_operator, static_shapes=False)
    args = (torch.empty(4, 8), "packet")
    active = {
        "function": _PassthroughFunctionMode,
        "dispatch": _PassthroughDispatchMode,
        "pre_dispatch": _PassthroughPreDispatchMode,
    }[user_mode]()
    with cpu_render_target():
        with active:
            under_mode = kernel.bind(args)
        outside = kernel.bind(args)
        with active:
            assert kernel.bind(args) is under_mode
        assert kernel.bind(args) is outside
        codes = [
            bound.to_code(bound.config_spec.default_config())
            for bound in (under_mode, outside)
        ]
    assert ["flat_stride_0" in code for code in codes] == [True, False]


class _IntCloneMode(TorchFunctionMode):
    # Answers aten.clone on an int, which no schema of it matches.
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.clone and type(args[0]) is int:
            return torch.zeros(())
        return func(*args, **(kwargs or {}))


def _mode_answered(x):
    torch.ops.aten.clone(3)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]
    return out


@skipUnlessBackends(["triton"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_torch_ops_call_a_mode_answers_binds_opaque():
    # Under a torch mode the call is opaque before its schemas are matched: the
    # mode may answer arguments no schema takes.
    kernel = helion.kernel(_mode_answered, static_shapes=False)
    with cpu_render_target(), _IntCloneMode():
        bound = kernel.bind((torch.empty(8),))
    assert bound.env.torch_mode_sensitive


def test_function_modes_trusted_matches_under_dynamo(monkeypatch):
    # The cache key's mode check under capture reads Dynamo's symbolic function
    # mode stack, with the same torch.device exemption as in eager, which holds
    # only while torch.device keeps its own __torch_function__.
    def pick(x):
        return x + 1 if function_modes_trusted() else x - 1

    x = torch.zeros(())
    results = []
    for active in (
        contextlib.nullcontext(),
        torch.device("cpu"),
        _PassthroughFunctionMode(),
    ):
        with active:
            compiled = torch.compile(pick, fullgraph=True, backend="eager")
            results.append((compiled(x).item(), host_modes_trusted()))
    hook = DeviceContext.__torch_function__
    monkeypatch.setattr(
        DeviceContext,
        "__torch_function__",
        lambda self, func, types, args=(), kwargs=None: hook(
            self, func, types, args, kwargs
        ),
    )
    for active in (contextlib.nullcontext(), torch.device("cpu")):
        torch._dynamo.reset()
        with active:
            compiled = torch.compile(pick, fullgraph=True, backend="eager")
            results.append((compiled(x).item(), host_modes_trusted()))
    assert results == [
        (1.0, True),
        (1.0, True),
        (-1.0, False),
        (-1.0, False),
        (-1.0, False),
    ]


def test_mode_instances_with_their_own_hooks_are_not_trusted(monkeypatch):
    # Torch looks a mode's hook up on the instance, so one stored there runs
    # inside every call even when the class is trusted. The cache key's check
    # outside Dynamo's trace (torch.compile sessions and torch.export set
    # is_compiling there too) reads the real stacks.
    def forward(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))

    device = DeviceContext("cpu")
    device.__torch_function__ = forward.__get__(device)
    fake = FakeTensorMode()
    fake.__torch_dispatch__ = forward.__get__(fake)
    extractor = _HostModesTrustedExtractor()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    answers = []
    for active in (FakeTensorMode(), device, fake, _PassthroughDispatchMode()):
        with active:
            answers.append((host_modes_trusted(), extractor(())))
    assert answers == [(True, True), (False, False), (False, False), (False, False)]


def test_registered_dispatch_mode_with_a_replaced_class_hook_is_not_trusted(
    monkeypatch,
):
    # A registered mode is trusted for the __torch_dispatch__ it had when
    # registered; a replacement on its class runs inside every host call.
    hook = FakeTensorMode.__dict__["__torch_dispatch__"]

    def forward(self, func, types, args=(), kwargs=None):
        return hook(self, func, types, args, kwargs)

    with FakeTensorMode():
        assert host_modes_trusted()
    monkeypatch.setattr(FakeTensorMode, "__torch_dispatch__", forward)
    with FakeTensorMode():
        assert not host_modes_trusted()


def _says_it_is(known):
    """A metaclass whose classes answer ``==`` and a hash as ``known`` does:
    a lookup or a membership test among classes takes such a class for it."""

    class Same(type(known)):
        def __eq__(cls, other):
            return other is known or type.__eq__(cls, other)

        def __hash__(cls):
            return hash(known)

    return Same


class _PosingFakeMode(FakeTensorMode, metaclass=_says_it_is(FakeTensorMode)):
    pass


class _DenyingDict(dict):
    # Says that it holds nothing.
    def __contains__(self, name):
        return False


class _RaisingDict(dict):
    # Refuses to say what it holds.
    def __contains__(self, name):
        raise RuntimeError("asked what it holds")


class _TwoFacedName(str):
    # A key that hashes as the name it is and answers ``==`` as it is told.
    __slots__ = ()
    equal = True
    __hash__ = str.__hash__

    def __eq__(self, other):
        return type(self).equal and str.__eq__(self, other)


def test_the_proofs_mode_question_asks_builtin_objects_alone(monkeypatch):
    # call_modes_held, which a proof asks of the caller of its bind, takes a
    # mode's class by identity and its __dict__ by its type before it asks
    # anything else of either. A membership test among classes is answered
    # by a class's metaclass, which can say that a subclass is a registered
    # mode, and a __dict__ of a subclass answers what it holds by its own
    # __contains__, which can deny a hook that torch finds on the instance,
    # or raise. Every key of an exact __dict__ is exactly a str as well: a
    # key of a subclass answers the lookup's == itself, and can show the
    # hook to torch and deny it to the check. The question of a host call
    # and of its key (host_modes_trusted) asks those objects and is taken in
    # by each (KNOWN_GAPS.md, untrusted-torch-modes-share-one-binding).
    def forward(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))

    device = DeviceContext("cpu")
    device.__dict__ = _DenyingDict(
        vars(device), __torch_function__=forward.__get__(device)
    )
    assert "__torch_function__" not in vars(device)
    named = DeviceContext("cpu")
    vars(named)[_TwoFacedName("__torch_function__")] = forward.__get__(named)
    assert type(vars(named)) is dict and "__torch_function__" in vars(named)
    assert named.__torch_function__.__func__ is forward
    posing = _PosingFakeMode()
    assert type(posing) in HOST_DISPATCH_MODES
    stock = DeviceContext("cpu")
    extractor = _HostModesTrustedExtractor()
    answers = []
    for active in (FakeTensorMode(), device, posing, named, named, stock):
        if len(answers) == 4:
            # The key denies its name from here on.
            monkeypatch.setattr(_TwoFacedName, "equal", False)
            assert "__torch_function__" not in vars(named)
        with active:
            answers.append((host_modes_trusted(), extractor(()), call_modes_held()))
    # The question of a host call and of its key takes the answers that a
    # class and a __dict__ give of themselves; the question of a proof
    # holds none of these modes but the stock context.
    assert answers == [
        (True, True, False),
        (True, True, False),
        (True, True, False),
        (False, False, False),
        (True, True, False),
        (True, True, True),
    ]
    # A fake mode whose __dict__ holds a key that is no str, and one whose
    # __dict__ raises when it is asked what it holds: the proof's question
    # refuses both, and runs nothing of either.
    keyed = FakeTensorMode()
    vars(keyed)[0] = None
    raising = FakeTensorMode()
    raising.__dict__ = _RaisingDict(vars(raising))
    for active in (keyed, raising):
        with active:
            assert not call_modes_held()
    # A dispatch mode outside the fake tensor mode's slot: the proof's
    # question takes it by its class's identity.
    monkeypatch.setitem(
        HOST_DISPATCH_MODES,
        _PassthroughDispatchMode,
        inspect.getattr_static(_PassthroughDispatchMode, "__torch_dispatch__"),
    )

    class Posing(
        _PassthroughDispatchMode, metaclass=_says_it_is(_PassthroughDispatchMode)
    ):
        pass

    assert Posing in HOST_DISPATCH_MODES
    with _PassthroughDispatchMode():
        assert host_modes_trusted() and call_modes_held()
    with Posing():
        assert host_modes_trusted() and not call_modes_held()
    # Under no mode at all it holds.
    assert call_modes_held()


class _Wrapped(torch.Tensor):
    pass


class _PosingTensor(torch.Tensor, metaclass=_says_it_is(torch.Tensor)):
    # A subclass whose class says that it is torch.Tensor.
    pass


def test_a_plain_tensor_is_one_by_its_class_identity():
    # exact_tensor, which a proof asks of the tensors of its bind's call: a
    # membership test among classes takes a subclass that says it is
    # torch.Tensor for it; the question does not.
    plain = torch.zeros(2)
    assert {torch.Tensor: True}.get(_PosingTensor)
    assert exact_tensor(plain) and exact_tensor(torch.nn.Parameter(plain))
    assert not exact_tensor(plain.as_subclass(_Wrapped))
    assert not exact_tensor(plain.as_subclass(_PosingTensor))
    assert not exact_tensor(3)


class _CompileIgnoredMode(_PassthroughDispatchMode):
    @classmethod
    def ignore_compile_internals(cls):
        return True


def test_the_modes_key_under_capture_misses_a_compile_ignored_mode():
    # KNOWN_GAPS.md, capture-trusts-a-dispatch-mode-that-stays-on: Dynamo
    # traces a frame under a dispatch mode that says it ignores compile
    # internals, and the captured answer of the key reads the function
    # modes alone.
    extractor = _HostModesTrustedExtractor()

    def pick(x):
        return x + 1 if extractor(()) else x - 1

    x = torch.zeros(())
    with _CompileIgnoredMode():
        assert not host_modes_trusted()
        assert pick(x).item() == -1.0
        torch._dynamo.reset()
        compiled = torch.compile(pick, fullgraph=True, backend="eager")
        assert compiled(x).item() == 1.0


def test_a_fake_mode_of_the_callers_is_trusted_for_host_calls():
    # KNOWN_GAPS.md, host-call-trusts-a-fake-mode-with-state-of-the-callers:
    # the registered hook of a FakeTensorMode hands every call to the
    # instance's ``dispatch``, which reads the instance's state, its
    # converter among it. host_modes_trusted reads neither; the question
    # that a proof asks trusts no fake mode.
    replaced = FakeTensorMode()
    replaced.dispatch = lambda *args, **kwargs: None  # type: ignore[method-assign]
    with_state = FakeTensorMode()
    with_state.fake_tensor_converter = SimpleNamespace()  # type: ignore[assignment]
    for mode in (replaced, with_state):
        with mode:
            assert host_modes_trusted()
            assert not call_modes_held()


def _cloned_on_the_host(x):
    y = torch.ops.aten.clone(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = y[tile]
    return out


@skipUnlessBackends(["triton"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_host_call_is_known_under_a_fake_mode_of_the_callers(monkeypatch):
    # KNOWN_GAPS.md, host-call-trusts-a-fake-mode-with-state-of-the-callers:
    # the compiler traces under a fake mode of its own, which takes the
    # caller's off the dispatch stack for the trace, so the question that
    # classifies a host torch.ops call never sees the caller's fake mode. A
    # bind under one whose ``dispatch`` is the caller's takes the call as
    # known, as a bind under no mode does, and that ``dispatch`` runs in no
    # call of the trace.
    if type_info._get_effect is None:
        pytest.skip("this torch has no effect query: every torch.ops call is opaque")
    answers = []
    known = type_info._is_known_host_call

    def recorded(*args, **kwargs):
        answers.append(known(*args, **kwargs))
        return answers[-1]

    monkeypatch.setattr(type_info, "_is_known_host_call", recorded)
    dispatched = []
    mode = FakeTensorMode()
    stock = mode.dispatch

    def forwarding(*args, **kwargs):
        dispatched.append(args[0])
        return stock(*args, **kwargs)

    mode.dispatch = forwarding  # type: ignore[method-assign]
    x = torch.empty(8)
    with cpu_render_target():
        kernel = helion.kernel(_cloned_on_the_host, static_shapes=False)
        with mode:
            bound = kernel.bind((x,))
    assert bound.env.torch_mode_sensitive
    assert answers and all(answers)
    assert not dispatched


_TENSOR_DEFAULT = torch.zeros(8)
_LIST_DEFAULT = [torch.zeros(8)]


def _plus_a_tensor_default(x, y=_TENSOR_DEFAULT):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile]
    return out


def _plus_a_list_default(x, more=_LIST_DEFAULT):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]
        for extra in more:
            out[tile] = out[tile] + extra[tile]
    return out


# The two tests below read which tensor arguments overlap out of a key. A
# key holds that for a backend that orders overlapping inputs
# (``Backend.orders_overlapping_inputs``), which TileIR does not.
_NO_OVERLAP_IN_THE_KEY = "TileIR keys no overlap of tensor arguments"


@skipUnlessBackends(["triton"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
@skipIfTileIR(_NO_OVERLAP_IN_THE_KEY)
def test_a_call_that_leaves_a_default_out_is_keyed_with_a_default_that_changes():
    # A call that leaves out a default whose part of the key is not the
    # same in every call is keyed as the call that passes it
    # (``Kernel._keyed_default_args``), so it gets what the key of all the
    # arguments holds of the default.
    with cpu_render_target():
        # Whether a passed tensor overlaps a tensor default (the Triton
        # backend orders the accesses of inputs that overlap): the two calls
        # get two binds, with the default passed and with it left out.
        kernel = helion.kernel(_plus_a_tensor_default, static_shapes=True)
        apart, overlapping = _TENSOR_DEFAULT.clone(), _TENSOR_DEFAULT[:]
        assert kernel._base_specialization_key(
            (apart, _TENSOR_DEFAULT)
        ) != kernel._base_specialization_key((overlapping, _TENSOR_DEFAULT))
        bound = kernel.bind((apart,))
        overlapped = kernel.bind((overlapping,))
        assert overlapped is not bound
        assert kernel.bind((overlapping, _TENSOR_DEFAULT)) is overlapped
        # A list default that grows in place between two calls: the second
        # call gets a bind that is traced over the longer list.
        kernel = helion.kernel(_plus_a_list_default, static_shapes=True)
        x = torch.zeros(8)
        bound = kernel.bind((x,))
        _LIST_DEFAULT.append(torch.zeros(8))
        try:
            grown = kernel.bind((x,))
            assert grown is not bound
            assert kernel.bind((x, _LIST_DEFAULT)) is grown
        finally:
            _LIST_DEFAULT.pop()


class _Moving:
    """What a caller can leave under a tensor's ``_dynamo_static_indices``,
    which the key of a call iterates: the second time it is iterated it
    moves another argument onto storage of its own and takes itself off
    its tensor again."""

    def __init__(self, marked, other):
        self.marked = marked
        self.other = other
        self.iterated = 0

    def __iter__(self):
        self.iterated += 1
        if self.iterated == 2:
            other = self.other
            fresh = torch.empty(other.numel()).untyped_storage()
            other.set_(fresh, 0, other.size(), other.stride())
            del self.marked._dynamo_static_indices
        return iter(())


def _plus_with_a_constant_default(x, y, flag: hl.constexpr = False):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile]
    return out


@skipUnlessBackends(["triton"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
@skipIfTileIR(_NO_OVERLAP_IN_THE_KEY)
def test_a_bind_is_kept_under_a_shorter_key_that_its_own_key_disagrees_with():
    # KNOWN_GAPS.md, bind-kept-under-a-shorter-key-that-disagrees-with-its-own:
    # a call that leaves out a default that keys the same in every call, as
    # the constant here, is keyed twice, before the default is applied and
    # after, and reading a key runs code of the caller's. Here the second
    # reading moves one of two overlapping views onto storage of its own:
    # the bind is traced for tensors that lie apart and kept under the
    # shorter key as well, which holds the overlap. A later call with
    # overlapping views gets it; the same call with the default passed gets
    # a bind of its own.
    def views():
        base = torch.empty(16)
        return base[:8], base[4:12]

    with cpu_render_target():
        kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
        x, y = views()
        x._dynamo_static_indices = _Moving(x, y)
        apart = kernel.bind((x, y))
        assert vars(x) == {}
        assert y.untyped_storage()._cdata != x.untyped_storage()._cdata
        assert kernel._specialization_aliases
        assert kernel.bind(views()) is apart
        assert kernel.bind((*views(), False)) is not apart


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("default", ["function", "tuple"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_call_that_leaves_a_function_default_out_follows_its_code(
    monkeypatch, default
):
    # A function default without cells and without defaults of its own
    # counts among the defaults that key the same in every call, so a call
    # that leaves it out is looked up by the key of the arguments it
    # passes. That key holds nothing of the function, where the key of all
    # the arguments holds its code object, which an assignment to
    # ``__code__`` replaces. The shorter key is held to the code object
    # that it was made for (``Kernel._default_codes``): while the function
    # has it the call keeps its bind, and with another it gets the bind of
    # the call that passes the function, which is traced over the new code.
    # So it is for a function in a tuple default, through the tuples that
    # the default holds.
    def add(value):
        return value + 1

    def add_two(value):
        return value + 2

    def add_three(value):
        return value + 3

    if default == "tuple":

        def plus(x, adds=(2.0, (add,))):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = adds[1][0](x[tile])
            return out

    else:

        def plus(x, add=add):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = add(x[tile])
            return out

    # A call returns its bind in place of a launch.
    monkeypatch.setattr(BoundKernel, "ensure_config_exists", observe_compiled_binding)
    kernel = helion.kernel(plus, static_shapes=True, autotune_effort="none")
    x = torch.zeros(8)
    (value,) = plus.__defaults__
    code = add.__code__
    with cpu_render_target():
        bound = kernel(x)
        assert scalar_additions(bound) == [1]
        # The code that the bind was made for: the prepared call, the
        # dispatch cache and a bind all give that bind.
        assert kernel(x) is bound
        kernel._prepared_call = None
        assert kernel(x) is bound
        assert kernel._prepared_call is not None
        assert kernel.bind((x,)) is bound
        assert kernel.bind((x, value)) is bound
        (alias,) = kernel._specialization_aliases.values()
        # Another code: the prepared call was made for the first.
        add.__code__ = add_two.__code__
        changed = kernel(x)
        assert changed is not bound
        assert scalar_additions(changed) == [2]
        assert kernel(x) is changed
        assert kernel.bind((x,)) is changed
        assert kernel(x, value) is changed
        assert kernel.bind((x, value)) is changed
        # The alias was made anew, for the bind of the new code, and is
        # what the schema of the shorter key holds. It holds the call to
        # that code in turn: a bind reads the next change.
        (renewed,) = kernel._specialization_aliases.values()
        assert renewed is not alias
        assert renewed.canonical_signature == changed._base_spec_key
        shorter = kernel._base_specialization_key((x,))
        assert all(held is renewed for held in kernel._specialize_extra[shorter])
        add.__code__ = add_three.__code__
        third = kernel.bind((x,))
        assert scalar_additions(third) == [3]
        assert kernel(x) is third
        # The first code again: its bind is in the cache under the key of
        # all the arguments.
        add.__code__ = code
        assert kernel(x) is bound
        assert kernel.bind((x,)) is bound
        assert kernel.bind((x, value)) is bound
        # The comparison is of the code object itself. An equal one that is
        # another object makes the alias anew, for the bind that the key of
        # all the arguments finds, which compares code objects by value.
        (alias,) = kernel._specialization_aliases.values()
        add.__code__ = code.replace()
        assert add.__code__ == code
        assert kernel.bind((x,)) is bound
        (renewed,) = kernel._specialization_aliases.values()
        assert renewed is not alias
    assert len(set(kernel._bound_kernels.values())) == 3
