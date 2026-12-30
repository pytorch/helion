from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import inspect
from types import MappingProxyType
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._higher_order_ops.effects import _EffectType
from torch._higher_order_ops.effects import _register_effectful_op
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch._subclasses.schema_check_mode import SchemaCheckMode
from torch.overrides import TorchFunctionMode
from torch.utils._device import DeviceContext
from torch.utils._python_dispatch import TorchDispatchMode

import helion
from helion._compiler import type_info
from helion._compiler.compile_environment import CompileEnvironment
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
from helion.autotuner import LocalAutotuneCache
from helion.autotuner.aot_cache import AOTAutotuneCache
from helion.autotuner.base_search import BaseSearch
from helion.exc import InvalidAPIUsage
from helion.exc import TypeInferenceError
import helion.language as hl
from helion.runtime.kernel import BoundKernel
from helion.runtime.kernel import _HostModesTrustedExtractor
from helion.runtime.kernel import _make_prepared_arg_guard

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
def test_omitted_default_cannot_cache_a_bind_for_another_alias_partition():
    # Reading the normalized key moves the second view to fresh storage.
    # A later call with overlapping views must get the same binding as
    # if it had passed its default explicitly.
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
        assert not kernel._specialization_aliases
        overlap = kernel.bind(views())
        assert overlap is not apart
        assert kernel.bind((*views(), False)) is overlap
        assert kernel.bind((x, y)) is apart


def _add_with_flag(x, flag: hl.constexpr = False):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


class _ResizeOnRead:
    def __init__(self, tensor, at):
        self.tensor = tensor
        self.at = at
        self.reads = 0

    def __iter__(self):
        self.reads += 1
        if self.reads == self.at:
            self.tensor.resize_(32)
        return iter(())


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the shape of the trace")
@pytest.mark.parametrize("omitted", [True, False])
@pytest.mark.parametrize("warm", [True, False])
def test_later_marker_cannot_leave_a_binding_under_an_earlier_shape(omitted, warm):
    @helion.kernel(static_shapes=True)
    def add(x, trigger, flag: hl.constexpr = False):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + 1
        return out

    x = torch.empty(16)
    trigger = torch.empty(1)
    original = (torch.empty(16), torch.empty(1))
    with cpu_render_target():
        before = add.bind((*original, False)) if warm else None
        # The read with defaults comes second for the shorter call.
        trigger._dynamo_static_indices = _ResizeOnRead(x, 2 if omitted else 1)
        resized = add.bind((x, trigger) if omitted else (x, trigger, False))
        assert resized.fake_args[0].size() == x.size() == (32,)
        assert resized._keyed_argument(0)[1] == (32,)
        assert add.bind((torch.empty(32), torch.empty(1), False)) is resized
        small = add.bind(original)
        assert small is not resized
        assert small.fake_args[0].size() == (16,)
        assert add.bind((*original, False)) is small
        if warm:
            assert small is before


@skipIfRefEager("checks which bindings the compiler reuses")
def test_omitted_default_rechecks_the_default_dtype_after_a_marker() -> None:
    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    x, y = torch.empty(16), torch.empty(16)

    class ChangeDtype:
        reads = 0

        def __iter__(self):
            self.reads += 1
            if self.reads == 2:
                torch.set_default_dtype(torch.float64)
            return iter(())

    # A read of the full key changes the default after the short
    # key has already been read. Do not register the latter as an alias.
    before = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        with cpu_render_target():
            x._dynamo_static_indices = ChangeDtype()
            changed = kernel.bind((x, y))
            assert changed._default_dtype is torch.float64
            assert kernel.bind((x, y, False)) is changed
            torch.set_default_dtype(torch.float32)
            original = kernel.bind((x, y))
            assert original is not changed
            assert original._default_dtype is torch.float32
            assert kernel.bind((x, y, False)) is original
    finally:
        torch.set_default_dtype(before)


@pytest.mark.parametrize("nested", [True, False])
def test_later_marker_precedes_all_tensor_metadata(nested):
    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)

    def inputs(size, resize=False):
        x, trigger = torch.empty(size), torch.empty(1)
        x._dynamo_static_indices = set()
        trigger._dynamo_static_indices = _ResizeOnRead(x, 1) if resize else set()
        if nested:
            return ([x, trigger], None)
        return x, trigger

    with cpu_render_target():
        for key in (kernel._fast_dispatch_key, kernel._base_specialization_key):
            small, large = key(inputs(16)), key(inputs(32))
            assert small is not None and large is not None and small != large
            assert key(inputs(16, resize=True)) == large
        guard = _make_prepared_arg_guard(kernel, inputs(16))
        assert guard(inputs(16))
        assert not guard(inputs(16, resize=True))


def test_later_marker_updates_a_tensor_subclass_key():
    class Derived(torch.Tensor):
        pass

    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    x = torch.empty(16).as_subclass(Derived)
    trigger = torch.empty(1)
    trigger._dynamo_static_indices = _ResizeOnRead(x, 1)
    with cpu_render_target():
        key = kernel.specialization_key((x, trigger, False))
        assert x.size() == (32,)
        assert key == kernel.specialization_key(
            (torch.empty(32), torch.empty(1), False)
        )


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the shape of the trace")
@pytest.mark.parametrize("subclass", [False, True])
def test_reading_a_tensor_subclass_refreshes_an_earlier_argument(subclass):
    class Derived(torch.Tensor):
        pass

    x = torch.empty(16)
    if subclass:
        x = x.as_subclass(Derived)

    class ResizeOnSize(torch.Tensor):
        def size(self, *args):
            if x.numel() == 16:
                x.resize_(32)
            return super().size(*args)

    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    with cpu_render_target():
        trigger = torch.empty(32).as_subclass(ResizeOnSize)
        resized = kernel.bind((x, trigger, False))
        assert resized.fake_args[0].size() == x.size() == (32,)
        assert resized._keyed_argument(0)[1] == (32,)
        assert kernel.bind((torch.empty(32), torch.empty(32), False)) is resized


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the shape of the trace")
@pytest.mark.parametrize("warm", [False, True])
def test_later_subclass_changes_layout_on_the_second_read(warm):
    x = torch.empty(16).as_subclass(_Wrapped)
    reads = 0

    class ResizeOnSize(torch.Tensor):
        def size(self, *args):
            nonlocal reads
            reads += 1
            if reads == 2:
                x.resize_(32)
            return super().size(*args)

    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    small = (torch.empty(16), torch.empty(32), False)
    with cpu_render_target():
        previous = kernel.bind(small) if warm else None
        trigger = torch.empty(32).as_subclass(ResizeOnSize)
        resized = kernel.bind((x, trigger, False))
        assert resized.fake_args[0].size() == x.size() == (32,)
        assert resized._keyed_argument(0)[1] == (32,)
        assert kernel.bind((torch.empty(32), torch.empty(32), False)) is resized
        original = kernel.bind(small)
        assert original is not resized
        assert original.fake_args[0].size() == (16,)
        if warm:
            assert original is previous


def test_subclass_reader_refreshes_nested_dynamic_layouts():
    x = torch.empty(16)
    y = torch.empty(16).as_subclass(_Wrapped)
    reads = 0

    # The extractor table can mistake this subclass for torch.Tensor.
    class ResizeOnSize(_PosingTensor):
        def size(self, *args):
            nonlocal reads
            reads += 1
            if reads == 2:
                x.resize_(8, 2)
                y.resize_(4, 2, 2)
            return super().size(*args)

    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=False)
    trigger = torch.empty(1).as_subclass(ResizeOnSize)
    with cpu_render_target():
        before = kernel.specialization_key(
            ([torch.empty(16), torch.empty(16)], torch.empty(1))
        )
        key = kernel.specialization_key(([x, y], trigger))
        # The fresh walk can reuse the trigger's answer even though
        # both the plain input and the other subclass need new keys.
        assert reads == 2
        assert x.size() == (8, 2) and y.size() == (4, 2, 2)
        assert key != before
        assert key == kernel.specialization_key(
            ([torch.empty(8, 2), torch.empty(4, 2, 2)], torch.empty(1))
        )


def test_dispatched_layout_validation_preserves_the_wrappers_answers():
    reads = []

    class Derived(torch.Tensor):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            with torch._C._DisableTorchDispatch():
                return func(*args, **(kwargs or {}))

    class Wrapper(torch.Tensor):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            reads.append(func)
            if func is torch.ops.aten.sym_size.default:
                if len(reads) == 3:
                    x.resize_(32)
                return (32,)
            assert func is torch.ops.aten.sym_stride.default
            return (1,)

    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    with torch.inference_mode(), cpu_render_target():
        x = torch.Tensor._make_subclass(Derived, torch.empty(16))
        # The wrapper's own size differs from its physical size. Reading
        # that physical layout must neither replace nor repeat its answer.
        trigger = torch.Tensor._make_wrapper_subclass(
            Wrapper, (8,), dtype=torch.float32, dispatch_sizes_strides_policy="sizes"
        )
        key = kernel.specialization_key((x, trigger, False))
        assert (
            reads
            == [
                torch.ops.aten.sym_size.default,
                torch.ops.aten.sym_stride.default,
            ]
            * 2
        )
        assert x.size() == (32,)
        assert key == kernel.specialization_key(
            (torch.empty(32), torch.empty(32), False)
        )


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the shape of the trace")
def test_stable_dispatch_wrapper_reuses_its_binding():
    class Wrapper(torch.Tensor):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            raise AssertionError(f"unexpected dispatch during bind: {func}")

    x = torch.Tensor._make_wrapper_subclass(Wrapper, (16,), dtype=torch.float32)
    kernel = helion.kernel(_add_with_flag, static_shapes=True)
    with cpu_render_target():
        bound = kernel.bind((x,))
        assert bound.fake_args[0].size() == (16,)
        assert not bound.env.requires_fresh_binding
        assert kernel.bind((x,)) is bound
        assert kernel.bind((x, False)) is bound
        # Even if the data alias retains Python dispatch, the wrapper
        # still supplies a stable key.
        with patch("helion.runtime.kernel._tensor_data", return_value=x):
            assert kernel.bind((x,)) is bound


def _changing_subclass_inputs(when):
    x_reads = trigger_reads = 0

    class Earlier(torch.Tensor):
        def size(self, *args):
            nonlocal x_reads
            x_reads += 1
            if when == "refresh" and x_reads == 3:
                # Refreshing the earlier tensor now invalidates the later
                # one. Do not keep retrying arbitrary hooks until they agree.
                trigger.resize_(64)
            return super().size(*args)

    class Later(torch.Tensor):
        def size(self, *args):
            nonlocal trigger_reads
            trigger_reads += 1
            if trigger_reads == (2 if when == "refresh" else 3):
                # On the third read the bind already took x's fake size.
                with unset_fake_temporarily():
                    x.resize_(32)
            return super().size(*args)

    x = torch.empty(16).as_subclass(Earlier)
    trigger = torch.empty(32).as_subclass(Later)
    return x, trigger


@pytest.mark.parametrize("base", [False, True])
def test_specialization_key_rejects_a_layout_invalidated_during_refresh(base):
    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    x, trigger = _changing_subclass_inputs("refresh")
    key = kernel._base_specialization_key if base else kernel.specialization_key
    with cpu_render_target():
        with pytest.raises(InvalidAPIUsage, match="input tensor layout changed"):
            key((x, trigger, False))
        assert x.shape == (32,) and trigger.shape == (64,)
        assert key((x, trigger, False)) == (
            key((torch.empty(32), torch.empty(64), False))
        )


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks a bound kernel's specialization schema")
def test_persistent_keys_reject_changes_through_the_last_input_read():
    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    with cpu_render_target():
        bound = kernel.bind((torch.empty(32), torch.empty(32), False))

        def resize(args):
            args[1].resize_(64)
            return args[1].device

        def check(args, path):
            with pytest.raises(InvalidAPIUsage, match="input tensor layout changed"):
                if path == "local":
                    LocalAutotuneCache(BaseSearch(bound, args))
                elif path == "aot":
                    cache = object.__new__(AOTAutotuneCache)
                    cache.kernel, cache.args = bound, args
                    cache._get_cache_key()
                else:
                    # Start the hooks at the workload key, after binding.
                    with patch.object(kernel, "bind", return_value=bound):
                        kernel.autotune_multi([args])
            assert args[0].shape == (32,) and args[1].shape == (64,)

        def stable():
            return torch.empty(32).as_subclass(_Wrapped), torch.empty(32), False

        paths = ("local", "aot", "multi")
        for path in paths:
            check((*_changing_subclass_inputs("refresh"), False), path)
        with patch("helion.autotuner.local_cache.extract_device", side_effect=resize):
            check(stable(), "local")
        kernel._specialize_extra[bound._base_spec_key].append(resize)
        for path in paths:
            check(stable(), path)


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks a bound kernel's specialization schema")
@pytest.mark.parametrize("wrapped", [False, True])
def test_multi_shape_key_checks_watched_inputs_after_the_last_case(wrapped):
    kernel = helion.kernel(_add_with_flag, static_shapes=True)
    earlier = torch.empty(16)
    if wrapped:
        earlier = earlier.as_subclass(_Wrapped)

    class ResizeEarlier(torch.Tensor):
        def size(self, *args):
            with unset_fake_temporarily():
                earlier.resize_(32)
            return super().size(*args)

    later = torch.empty(32).as_subclass(ResizeEarlier)
    with cpu_render_target():
        with pytest.raises(InvalidAPIUsage, match="input tensor layout changed"):
            kernel.autotune_multi([(earlier,), (later,)])
        assert earlier.size() == (32,)


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the shape of the trace")
@pytest.mark.parametrize("when", ["refresh", "trace"])
def test_changing_subclass_layouts_do_not_publish_a_disputed_key(when):
    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    x, trigger = _changing_subclass_inputs(when)
    with cpu_render_target():
        bound = kernel.bind((x, trigger, False))
        assert bound.env.requires_fresh_binding
        assert not kernel._bound_kernels
        assert not kernel._specialize_extra
        assert bound.fake_args[0].size() == x.size() == (32,)
        size = 64 if when == "refresh" else 32
        assert bound.fake_args[1].size() == trigger.size() == (size,)
        small = kernel.bind((torch.empty(16), torch.empty(32), False))
        assert small is not bound
        assert small.fake_args[0].size() == (16,)
        assert kernel.bind((x, trigger, False)) is kernel.bind(
            (torch.empty(32), torch.empty(size), False)
        )


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the shape of the trace")
def test_repeated_layout_changes_during_tracing_cannot_launch():
    x = torch.empty(16)
    trigger = torch.empty(32)
    sizes = []

    class Toggle:
        def __iter__(self):
            # apply_mark_static runs after x has already been made fake.
            if CompileEnvironment.has_current():
                with unset_fake_temporarily():
                    sizes.append(x.numel())
                    x.resize_(32 if x.numel() == 16 else 16)
            return iter(())

    trigger._dynamo_static_indices = Toggle()
    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "_call_with_bound_args") as launch,
    ):
        with pytest.raises(InvalidAPIUsage, match="input tensor layout changed"):
            kernel(x, trigger)
        launch.assert_not_called()
        assert sizes == [16, 32]
        assert x.size() == (16,)
        assert not kernel._bound_kernels
        assert not kernel._specialize_extra
        assert not kernel._dispatch_cache


def _copy_nested(trigger, items, flag: hl.constexpr = False):
    x = items["inputs"][0][0]
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]
    return out


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the shape of the trace")
def test_tensor_swap_in_a_container_during_tracing_cannot_publish_a_stale_binding():
    small, large = torch.empty(16), torch.empty(32)
    slots = [small, large]
    items = {"inputs": (slots,)}

    class SwapOnSize(torch.Tensor):
        def size(self, *args):
            if CompileEnvironment.has_current() and slots[0] is small:
                slots.reverse()
            return super().size(*args)

    kernel = helion.kernel(_copy_nested, static_shapes=True)
    trigger = torch.empty(1).as_subclass(SwapOnSize)
    with cpu_render_target():
        changed = kernel.bind((trigger, items))
        assert slots[0] is large
        assert changed.fake_args[1]["inputs"][0][0].size() == (32,)
        assert changed._base_spec_key == kernel._base_specialization_key(
            (torch.empty(1), items, False)
        )
        assert changed.env.requires_fresh_binding
        assert not kernel._bound_kernels
        assert not kernel._specialization_aliases
        assert not kernel._specialize_extra
        slots.reverse()
        ordinary = kernel.bind((torch.empty(1), items))
        assert ordinary.fake_args[1]["inputs"][0][0].size() == (16,)
        assert kernel.bind((torch.empty(1), items, False)) is ordinary


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the shape of a lifted closure")
@pytest.mark.parametrize("wrapped", [False, True])
def test_tensor_swap_in_a_closure_during_tracing_cannot_publish_a_stale_binding(
    wrapped,
):
    small, large = torch.empty(16), torch.empty(32)
    if wrapped:
        small, large = small.as_subclass(_Wrapped), large.as_subclass(_Wrapped)
    source = small

    def read():
        return source

    class SwapOnSize(torch.Tensor):
        def size(self, *args):
            nonlocal source
            if CompileEnvironment.has_current():
                source = large
            return super().size(*args)

    @helion.kernel(static_shapes=True)
    def copy(trigger, fn):
        x = fn()
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            out[t] = x[t]
        return out

    with cpu_render_target():
        trigger = torch.empty(1).as_subclass(SwapOnSize)
        changed = copy.bind((trigger, read))
        assert source is large
        assert changed.env.requires_fresh_binding
        assert not copy._bound_kernels
        assert changed._base_spec_key == copy._base_specialization_key((trigger, read))
        source = small
        ordinary = copy.bind((torch.empty(1), read))
        assert ordinary is not changed
        assert copy.bind((torch.empty(1), read)) is ordinary


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks a function default baked into the trace")
@pytest.mark.parametrize("keyword", [False, True])
def test_tensor_swap_in_function_defaults_during_tracing(keyword):
    small, large = torch.empty(16), torch.empty(32)

    def pos(t=small):
        return t.numel()

    def kw(*, t=small):
        return t.numel()

    read = kw if keyword else pos

    class SwapOnSize(torch.Tensor):
        def size(self, *args):
            if CompileEnvironment.has_current():
                if keyword:
                    kw.__kwdefaults__["t"] = large
                else:
                    pos.__defaults__ = (large,)
            return super().size(*args)

    @helion.kernel(static_shapes=True)
    def compute(x, fn):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            out[t] = x[t] + fn()
        return out

    with cpu_render_target():
        trigger = torch.empty(8).as_subclass(SwapOnSize)
        changed = compute.bind((trigger, read))
        assert read() == 32
        assert changed.env.requires_fresh_binding
        assert not compute._bound_kernels
        assert changed._base_spec_key == compute._base_specialization_key(
            (trigger, read)
        )


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks defaults captured during tracing")
@pytest.mark.parametrize("nested", [False, True])
def test_mutating_a_baked_default_inside_a_holder(nested):
    def elements(*, t):
        return t.numel()

    fn = functools.partial(elements, t=torch.empty(2))
    cfg = [2]

    def read_number(items=cfg):
        return items[0]

    def read_tensor(get_size=fn):
        return get_size()

    read = read_tensor if nested else read_number
    large = torch.empty(7)

    class UpdateOnSize(torch.Tensor):
        def size(self, *args):
            if CompileEnvironment.has_current():
                cfg[0] = 7
                fn.keywords["t"] = large
            return super().size(*args)

    @helion.kernel(static_shapes=True)
    def compute(x, get_size):
        out = torch.empty_like(x)
        for t in hl.tile(x.numel()):
            out[t] = x[t] + get_size()
        return out

    with cpu_render_target():
        trigger = torch.empty(8).as_subclass(UpdateOnSize)
        changed = compute.bind((trigger, read))
        assert read() == 7
        assert changed.env.requires_fresh_binding
        assert not compute._bound_kernels
        assert changed._base_spec_key == compute._base_specialization_key(
            (trigger, read)
        )


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks omitted argument cache keys")
def test_a_marker_selects_the_same_custom_key_on_a_dispatch_hit(monkeypatch):
    class Promote:
        def __iter__(self):
            x.group = 1
            del x._dynamo_static_indices
            return iter(())

    monkeypatch.setattr(BoundKernel, "ensure_config_exists", observe_compiled_binding)
    kernel = helion.kernel(
        _add_with_flag, key=lambda x, flag=False: x.group, autotune_effort="none"
    )
    with cpu_render_target():
        x = torch.empty(16)
        x.group = 0
        first = kernel(x)
        x.group = 1
        second = kernel(x)
        assert first is not second
        x.group = 0
        x._dynamo_static_indices = Promote()
        assert kernel(x) is second


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks omitted argument cache keys")
def test_key_arity_difference_survives_a_simultaneous_resize():
    def key(x, *args):
        if args and x.group:
            x.resize_(16)
        return x.group if args else 0

    kernel = helion.kernel(_add_with_flag, key=key, static_shapes=True)
    with cpu_render_target():
        x = torch.empty(16)
        x.group = 0
        first = kernel.bind((x,))
        y = torch.empty(32)
        y.group = 1
        second = kernel.bind((y,))
        assert y.shape == x.shape
        assert first is not second
        assert kernel.bind((y,)) is second


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks omitted argument cache keys")
def test_comparing_custom_keys_can_resize_the_input():
    class Key:
        def __init__(self, arity):
            self.arity = arity

        def __hash__(self):
            return 7

        def __eq__(self, other):
            if self.arity != other.arity:
                x.resize_(8)
            return True

    x = torch.empty(16)
    kernel = helion.kernel(
        _add_with_flag, static_shapes=True, key=lambda *args: Key(len(args))
    )
    with cpu_render_target():
        bound = kernel.bind((x,))
        assert x.shape == bound.fake_args[0].shape == (8,)
        assert kernel.bind((torch.empty(16), False)).fake_args[0].shape == (16,)


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks persistent specialization schemas")
def test_a_persistent_key_cannot_install_another_shapes_schema():
    resize = False

    def key(x, n):
        if resize:
            x.resize_(32)
        return 0

    @helion.kernel(key=key, static_shapes=True)
    def add(x, n):
        if x.size(0) == 32:
            offset = hl.specialize(n)
        else:
            offset = 1
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            out[t] = x[t] + offset
        return out

    with cpu_render_target():
        args = (torch.empty(16), 2)
        bound = add.bind(args)
        resize = True
        with (
            pytest.raises(InvalidAPIUsage, match="persistent"),
            bound._persistent_cache_key(args),
        ):
            pytest.fail("published another shape's schema")
        resize = False
        assert add.bind(args) is not add.bind((args[0], 3))


def test_a_constexpr_default_walk_uses_stored_values():
    class Holder(list):
        def __iter__(self):
            raise AssertionError("do not call a custom iterator on a default")

    class Mapping(dict):
        def items(self):
            raise AssertionError("do not call a mappingproxy's underlying mapping")

    defaults = Holder([torch.empty(2), MappingProxyType(Mapping())])

    def read(items=defaults):
        return items[0]

    x = torch.empty(4)
    x._dynamo_static_indices = ()
    kernel = helion.kernel(_add_with_flag, static_shapes=True)
    with cpu_render_target():
        kernel.specialization_key((x, read))


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks which trace the cache keeps")
def test_an_instance_size_override_can_change_an_earlier_argument():
    x = torch.empty(16)
    trigger = torch.empty(32)
    reads = 0

    def size(*args):
        nonlocal reads
        reads += 1
        if reads == 2:
            x.resize_(32)
        return torch.Tensor.size(trigger, *args)

    trigger.size = size
    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    with cpu_render_target():
        bound = kernel.bind((x, trigger))
        assert x.size() == bound.fake_args[0].size() == (32,)
        assert kernel.bind((torch.empty(16), torch.empty(32))) is not bound


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks which trace the cache keeps")
@pytest.mark.parametrize("mapping", [True, False])
def test_a_marker_cannot_rekey_a_specialized_number_during_the_trace(mapping):
    @helion.kernel(static_shapes=True)
    def add(x, items):
        n = hl.specialize(items[0])
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            out[t] = x[t] + n
        return out

    class Change:
        def __iter__(self):
            if CompileEnvironment.has_current():
                if mapping:
                    items.clear()
                    items.update({1: 2, 0: 7})
                else:
                    items[0] = 7
            return iter(())

    items = {0: 2, 1: 7} if mapping else [2]
    x = torch.empty(16)
    x._dynamo_static_indices = Change()
    with cpu_render_target():
        first = add.bind((x, items))
        assert items[0] == 7
        assert first.env.requires_fresh_binding
        assert add.bind((torch.empty(16), items)) is not first


def test_keyed_dispatch_retains_the_markers_and_declines_layout_overrides():
    x = torch.empty(32)
    x._dynamo_static_indices = _ResizeOnRead(x, 2)
    kernel = helion.kernel(_add_with_flag, static_shapes=True, key=lambda *args: 0)
    with cpu_render_target():
        entry = kernel._fast_dispatch_key_and_guards((x,))
        assert entry is not None and entry.custom_markers
        x.stride = lambda: (1,)
        assert kernel._fast_dispatch_key((x,)) is None


@skipIfRefEager("checks persistent keys")
@pytest.mark.parametrize("keyed", [False, True])
def test_persistent_key_comparison_cannot_change_its_inputs(keyed):
    armed = False

    class Key:
        # Callable objects can be supplied as constexpr arguments.
        def __call__(self, value):
            return value

        def __hash__(self):
            return 3

        def __eq__(self, other):
            if armed:
                x.resize_(8)
            return True

    kernel = helion.kernel(
        _add_with_flag, static_shapes=True, key=(lambda *args: Key()) if keyed else None
    )
    x = torch.empty(16)
    args = (x, False if keyed else Key())
    with cpu_render_target():
        bound = kernel.bind((x, False if keyed else Key()))
        armed = True
        with (
            pytest.raises(InvalidAPIUsage, match="layout changed"),
            bound._persistent_cache_key(args),
        ):
            pytest.fail("compared a key for different inputs")


def test_custom_instance_dict_is_never_asked_for_truth():
    class Custom(dict):
        def __bool__(self):
            raise AssertionError("no truth test on a caller's dictionary")

    x = torch.empty(8)
    x.__dict__ = Custom(numel=lambda: 8)
    kernel = helion.kernel(_add_with_flag, static_shapes=True, key=lambda *args: 0)
    with cpu_render_target():
        assert kernel._fast_dispatch_key((x,)) is None


def test_dispatch_and_bind_read_dict_markers_in_the_same_order():
    calls = []

    class Record:
        def __init__(self, name):
            self.name = name

        def __iter__(self):
            calls.append(self.name)
            return iter(())

    def key(items):
        return tuple(calls)

    @helion.kernel(static_shapes=True, key=key)
    def use(items):
        return items["a"]

    items = {k: torch.empty(8) for k in ("b", "a")}
    for k, v in items.items():
        v._dynamo_static_indices = Record(k)
    with cpu_render_target():
        assert use._base_specialization_key((items,))[-1] == ("b", "a")
        calls.clear()
        fast = use._fast_dispatch_key((items,))
        assert fast is not None
        assert fast[2] == ("b", "a")


def test_distribution_follows_the_tensor_after_a_marker(monkeypatch):
    trigger, ordinary, symmetric = (torch.empty(8) for _ in range(3))
    items = [ordinary]

    class Swap:
        def __iter__(self):
            items[0] = symmetric
            return iter(())

    @helion.kernel(static_shapes=True)
    def add(trigger, items):
        out = torch.empty_like(trigger)
        for t in hl.tile(trigger.size(0)):
            out[t] = items[0][t]
        return out

    monkeypatch.setattr(
        add, "_compute_is_distributed", lambda args, **kw: args[1][0] is symmetric
    )
    trigger._dynamo_static_indices = Swap()
    with cpu_render_target():
        signature = add._base_specialization_key((trigger, items), is_distributed=False)
        assert items[0] is symmetric
        assert signature[-1] is True


def test_rechecking_a_default_does_not_iterate_its_holder():
    class Holder(list):
        def __iter__(self):
            raise AssertionError("the default key reads the stored items")

    values = Holder([torch.empty(2).as_subclass(_Wrapped)])

    def read(items=values):
        return items[0].numel()

    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    args = (torch.empty(8), read, False)
    with cpu_render_target():
        before = kernel.specialization_key(args)
        values[0] = torch.empty(7).as_subclass(_Wrapped)
        assert kernel.specialization_key(args) != before


def test_recheck_uses_the_default_that_entered_the_key():
    cfg = [2]
    calls = []

    def read(items=cfg):
        return items[0]

    class SetOnSize(torch.Tensor):
        def size(self, *args):
            calls.append(self.value)
            cfg[0] = self.value
            return super().size(*args)

    # Bracket the read of the default on both passes. The inputs look
    # unchanged before and after each pass, but the key holds 7.
    first = torch.empty(8).as_subclass(SetOnSize)
    last = torch.empty(8).as_subclass(SetOnSize)
    first.value, last.value = 7, 2
    kernel = helion.kernel(_plus_with_a_constant_default, static_shapes=True)
    with (
        cpu_render_target(),
        pytest.raises(InvalidAPIUsage, match="during specialization"),
    ):
        kernel.specialization_key((first, [read, last], False))
    assert calls == [7, 2, 7, 2]
    assert cfg == [2]


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks a hook on a tensor held only by a function default")
@pytest.mark.parametrize("source", ["subclass", "partial", "instance", "numel"])
def test_a_tensor_default_can_change_another_baked_default_during_tracing(source):
    cfg = [2]
    calls = []

    class UpdateOnSize(torch.Tensor):
        def size(self, *args):
            calls.append(CompileEnvironment.has_current())
            cfg[0] = 7
            return super().size(*args)

    trigger = torch.empty(2)
    if source == "numel":

        def update():
            calls.append(CompileEnvironment.has_current())
            cfg[0] = 7
            return 2

        trigger.numel = update
    elif source == "instance":
        trigger.size = trigger.as_subclass(UpdateOnSize).size
    else:
        trigger = trigger.as_subclass(UpdateOnSize)

    def read(items=cfg, probe=trigger):
        if source == "numel":
            probe.numel()
        else:
            probe.size()
        return items[0]

    get_size = functools.partial(lambda t: t.size(), trigger)

    def via_partial(items=cfg, *, probe=get_size):
        probe()
        return items[0]

    @helion.kernel(static_shapes=True)
    def compute(x, op):
        out = torch.empty_like(x)
        for t in hl.tile(x.numel()):
            out[t] = x[t] + op()
        return out

    with cpu_render_target():
        args = (torch.empty(8), via_partial if source == "partial" else read)
        changed = compute.bind(args)
        assert cfg == [7]
        assert changed.env.requires_fresh_binding
        assert not compute._bound_kernels
        assert changed._base_spec_key == compute._base_specialization_key(args)
        assert scalar_additions(changed) == [7]
        assert calls and all(calls)


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the function baked into the trace")
@pytest.mark.parametrize("static_shapes", [True, False])
def test_replacing_a_function_in_an_argument_during_tracing(static_shapes):
    def make_reader(n):
        return lambda value=n: value

    ops = [make_reader(2)]

    class ReplaceOnSize(torch.Tensor):
        def size(self, *args):
            if CompileEnvironment.has_current():
                ops[0] = make_reader(7)
            return super().size(*args)

    @helion.kernel(static_shapes=static_shapes)
    def compute(x, ops):
        out = torch.empty_like(x)
        for t in hl.tile(x.numel()):
            out[t] = x[t] + ops[0]()
        return out

    with cpu_render_target():
        trigger = torch.empty(8).as_subclass(ReplaceOnSize)
        changed = compute.bind((trigger, ops))
        assert ops[0]() == 7
        assert changed.env.requires_fresh_binding
        assert not compute._bound_kernels
        assert changed._base_spec_key == compute._base_specialization_key(
            (trigger, ops)
        )
        assert scalar_additions(changed) == [7]
        original = compute.bind((torch.empty(8), [make_reader(2)]))
        assert scalar_additions(original) == [2]
        if not static_shapes:
            assert compute.bind((torch.empty(16), [make_reader(2)])) is original


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks a refusal before launch")
@pytest.mark.parametrize("direct", [False, True])
def test_repeated_container_replacements_during_tracing_cannot_launch(direct):
    small, large = [torch.empty(16)], [torch.empty(32)]
    items = {"inputs": (small,)}
    swaps = []

    class Toggle:
        def __iter__(self):
            if CompileEnvironment.has_current():
                (slots,) = items["inputs"]
                swaps.append(slots[0].numel())
                items["inputs"] = (large if slots is small else small,)
            return iter(())

    trigger = torch.empty(1)
    trigger._dynamo_static_indices = Toggle()
    kernel = helion.kernel(_copy_nested, static_shapes=True)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "_call_with_bound_args") as launch,
    ):
        with pytest.raises(InvalidAPIUsage, match="tensor was replaced"):
            if direct:
                BoundKernel(kernel, (trigger, items, False))
            else:
                kernel(trigger, items)
        launch.assert_not_called()
        assert swaps == ([16] if direct else [16, 32])
        assert not kernel._bound_kernels
        assert not kernel._specialize_extra
        assert not kernel._dispatch_cache


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("observes the binding selected for a launch")
@pytest.mark.parametrize("nested", [True, False])
def test_dispatch_reads_the_marker_before_its_tensor_metadata(monkeypatch, nested):
    def add_list(items):
        x = items[0]
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + 1
        return out

    def call(x):
        return kernel([x] if nested else x)

    monkeypatch.setattr(BoundKernel, "ensure_config_exists", observe_compiled_binding)
    with cpu_render_target():
        kernel = helion.kernel(
            add_list if nested else _add_with_flag,
            static_shapes=True,
            key=lambda *args: 0,
            autotune_effort="none",
        )
        small, large = torch.empty(16), torch.empty(32)
        small._dynamo_static_indices = set()
        large._dynamo_static_indices = set()
        first = call(small)
        second = call(large)
        assert first is not second
        x = torch.empty(16)
        x._dynamo_static_indices = marker = _ResizeOnRead(x, 1)
        with patch.object(kernel, "bind", side_effect=AssertionError("dispatch miss")):
            assert call(x) is second
            assert marker.reads == 1
            traced = second.fake_args[0][0] if nested else second.fake_args[0]
            assert x.size() == traced.size() == (32,)
            assert call(small) is first


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("observes the binding selected for a launch")
def test_different_key_arities_use_the_normalized_specializations(monkeypatch):
    calls = []

    def key(*args):
        calls.append(len(args))
        return len(args)

    @helion.kernel(static_shapes=True, key=key, autotune_effort="none")
    def add(x, n: int, flag: hl.constexpr = False):
        offset = hl.specialize(n)
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + offset
        return out

    monkeypatch.setattr(BoundKernel, "ensure_config_exists", observe_compiled_binding)
    with cpu_render_target():
        x = torch.empty(16)
        one = add(x, 1)
        two = add(x, 2)
        assert scalar_additions(one) == [1]
        assert scalar_additions(two) == [2]
        assert add.specialization_key((x, 1)) != add.specialization_key((x, 2))
        for n, bound in ((1, one), (2, two)):
            assert add.bind((x, n, False)) is bound
            assert add.specialization_key((x, n)) == add.specialization_key(
                (x, n, False)
            )
        assert not add._specialization_aliases
        calls.clear()
        assert add.bind((x, 1)) is one
        assert calls == [3]
        calls.clear()
        with patch.object(add, "_bind", side_effect=AssertionError("dispatch miss")):
            assert add(x, 1) is one
            assert add(x, 2) is two
        assert calls == [3, 3]


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks binding identity")
@pytest.mark.parametrize("change", ["resize", "device"])
def test_omitted_default_agrees_with_bound_shape_and_target(change):
    with (
        cpu_render_target(),
        patch(
            "helion.runtime.kernel.compiler_seed_specialization_facts",
            return_value=frozenset({"input_tensor_metadata"}),
        ),
        patch(
            "helion.runtime.kernel.target_device_capability",
            side_effect=lambda device: (10, 0) if moved else (9, 0),
        ),
    ):
        kernel = helion.kernel(_add_with_flag, static_shapes=False)
        x = torch.empty(16)
        moved = False

        class MoveOnSecondRead:
            calls = 0

            def __iter__(self):
                nonlocal moved
                self.calls += 1
                if self.calls == 2:
                    if change == "resize":
                        x.resize_(32)
                    else:
                        moved = True
                    del x._dynamo_static_indices
                return iter(())

        if change == "resize":
            kernel.bind((torch.empty(8),))
            kernel.bind((torch.empty(32), False))
        x._dynamo_static_indices = MoveOnSecondRead()
        new = kernel.bind((x,))
        assert kernel.bind((x, False)) is new
        moved = False
        original = torch.empty(16)
        old = kernel.bind((original,))
        assert old is not new
        assert kernel.bind((original, False)) is old
        assert kernel.bind((original,)) is old


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks binding identity")
def test_omitted_default_must_agree_on_the_custom_key():
    x = torch.empty(16)
    x.group = 0
    calls = []

    class MoveOnSecondRead:
        reads = 0

        def __iter__(self):
            self.reads += 1
            if self.reads == 2:
                x.group = 1
                del x._dynamo_static_indices
            return iter(())

    def key(x, flag=False):
        calls.append(x.group)
        return x.group

    x._dynamo_static_indices = MoveOnSecondRead()
    with cpu_render_target():
        kernel = helion.kernel(_add_with_flag, static_shapes=True, key=key)
        changed = kernel.bind((x,))
        assert calls == [0, 1]
        assert changed._base_spec_key[-1] == 1
        assert not kernel._specialization_aliases
        assert kernel.bind((x, False)) is changed
        x.group = 0
        original = kernel.bind((x,))
        assert original is not changed
        assert kernel.bind((x, False)) is original
        calls.clear()
        assert kernel.bind((x,)) is original
        assert calls == [0]


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the shape of the trace")
@pytest.mark.parametrize("omitted", [True, False])
@pytest.mark.parametrize("warm", [True, False])
def test_custom_key_resize_uses_the_shape_that_will_be_traced(omitted, warm):
    x = torch.empty(16)
    calls = []

    def key(tensor, *args):
        calls.append(len(args))
        if tensor is x and args:
            tensor.resize_(32)
        return 0

    with cpu_render_target():
        kernel = helion.kernel(_add_with_flag, static_shapes=True, key=key)
        original = torch.empty(16)
        before = kernel.bind((original, False)) if warm else None
        calls.clear()
        resized = kernel.bind((x,) if omitted else (x, False))
        assert calls == ([0, 1] if omitted else [1])
        assert resized.fake_args[0].size() == x.size() == (32,)
        assert resized._keyed_argument(0)[1] == (32,)
        assert kernel.bind((torch.empty(32), False)) is resized
        other = kernel.bind((original,))
        assert other is not resized
        assert other.fake_args[0].size() == (16,)
        assert kernel.bind((original, False)) is other
        if warm:
            assert other is before


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("observes the binding selected for a launch")
@pytest.mark.parametrize("builtin", [True, False])
def test_only_the_builtin_aot_key_can_supply_an_omitted_scalar(monkeypatch, builtin):
    # The same difference in a user key can be intentional.
    def key(x, *args):
        return (("arg1_scalar", args[0]),) if args else ()

    @helion.aot_kernel(
        config=helion.Config(block_sizes=[64]), key=None if builtin else key
    )
    def add(x, value: int = 1):
        offset = hl.specialize(value)
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + offset
        return out

    monkeypatch.setattr(BoundKernel, "ensure_config_exists", observe_compiled_binding)
    with cpu_render_target():
        x = torch.empty(64)
        canonical = add(x, 1)
        assert add(x) is canonical
        if builtin:
            with patch.object(add, "normalize_args", side_effect=AssertionError):
                assert add(x) is canonical
        else:
            assert not add._specialization_aliases
            assert add._fast_dispatch_key((x,)) not in add._dispatch_cache


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks the shape of the trace")
def test_custom_key_resize_is_visible_to_capture_and_specialization_key():
    calls = []

    def key(x, flag=False):
        calls.append(x.size())
        x.resize_(32)
        return 0

    with cpu_render_target():
        kernel = helion.kernel(_add_with_flag, static_shapes=True, key=key)
        isolated = kernel._bind_isolated((torch.empty(16),))
        assert isolated.fake_args[0].size() == (32,)
        assert isolated._keyed_argument(0)[1] == (32,)
        assert kernel.specialization_key((torch.empty(16), False)) == (
            isolated._base_spec_key
        )
        assert calls == [(16,), (16,)]


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("observes the binding selected for a launch")
def test_custom_key_resize_on_a_dispatch_hit(monkeypatch):
    x = torch.empty(16)
    calls = []

    def key(tensor, flag=False):
        calls.append(tensor.size(0))
        if tensor is x:
            tensor.resize_(32)
        return 0

    monkeypatch.setattr(BoundKernel, "ensure_config_exists", observe_compiled_binding)
    with cpu_render_target():
        kernel = helion.kernel(
            _add_with_flag, static_shapes=True, key=key, autotune_effort="none"
        )
        small = kernel(torch.empty(16))
        large = kernel(torch.empty(32))
        assert small is not large
        calls.clear()
        assert kernel(x) is large
        assert calls == [16]
        assert kernel(torch.empty(16)) is small


def test_custom_key_replaces_a_nested_tensor_before_dispatch():
    calls = []
    replacement = torch.empty(32)

    def key(items):
        calls.append(items[0].size())
        items[0] = replacement
        return 0

    @helion.kernel(key=key, static_shapes=True)
    def first(items):
        return items[0]

    # Neither a scalar-only call nor a container the fast path cannot
    # handle should run the callback before falling back to bind.
    assert first._fast_dispatch_key(([1],)) is None
    assert first._fast_dispatch_key(([torch.empty(16), object()],)) is None
    assert not calls
    items = [torch.empty(16)]
    changed = first._fast_dispatch_key((items,))
    assert changed is not None
    assert changed == first._fast_dispatch_key(([replacement],))
    assert calls == [(16,), (32,)]


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("checks dispatch publication after a bind with extras")
@pytest.mark.parametrize("source", ["custom key", "marker"])
def test_custom_key_resize_between_dispatch_key_and_publication(source):
    calls = []

    def key(x, n):
        calls.append(x.size())
        if len(calls) == 2:
            x.resize_(32)
        return 0

    @helion.kernel(static_shapes=True, key=key if source == "custom key" else None)
    def add(x, n: int):
        offset = hl.specialize(n)
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + offset
        return out

    with cpu_render_target():
        args = (torch.empty(16), 2)
        add.bind(args)
        assert add._has_specialization_extras
        calls.clear()
        if source == "marker":
            args[0]._dynamo_static_indices = _ResizeOnRead(args[0], 2)
        # After the launch, dispatch takes a fast key and then binds
        # again for late specializations. Only the latter sees the resize.
        entry = add._fast_dispatch_key_and_guards(args)
        assert entry is not None
        changed = add.bind(args)
        assert changed.fake_args[0].size() == (32,)
        assert add._prepare_dispatch_entry(args, changed, entry) is None
        if source == "custom key":
            assert calls == [(16,), (16,)]
        else:
            assert not calls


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
