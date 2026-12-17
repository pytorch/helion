"""CPU stand-ins for the CuTe launcher's pointer/schema tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

from helion import exc
from helion.runtime.cute import launcher

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    import pytest


def mock_cute_launcher_runtime(
    monkeypatch: pytest.MonkeyPatch,
    make_ptr: Callable[..., object],
    *,
    constexpr: tuple[bool, ...] = (),
) -> None:
    """Keep real tensor metadata while replacing the CUDA pointer adapter."""
    monkeypatch.setattr(
        launcher, "_get_cute_launcher_imports", lambda: (None, make_ptr, None)
    )
    monkeypatch.setattr(launcher, "_validate_cute_launcher_tensor", lambda tensor: None)
    monkeypatch.setattr(launcher, "_torch_dtype_to_cutlass", str)
    monkeypatch.setattr(
        launcher, "_cute_kernel_param_is_constexpr", lambda kernel: constexpr
    )


# The steps of a launch that ``marshalled_launch`` takes, in their order.
MARSHALLED_STEPS = [
    "signature",
    "arguments",
    "compiled",
    "owned",
    "issued",
    "last",
    "fast",
]


def marshalled_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[Sequence[dict[str, object]], tuple[object, ...]], list[str]]:
    """A launch on a CPU through ``launcher._launch_cute_marshalled``, the
    path of a launch that no cache serves.

    What the launcher builds and issues there is stubbed out, each stub
    noting its step; what it asks ahead of them runs as it is. The function
    that is returned launches a kernel of the wrapper plans it is given on
    the arguments and returns the steps that ran: ``MARSHALLED_STEPS`` for a
    launch that is taken. A launch that is refused raises
    ``BackendUnsupported`` before any step: one refused after a step fails
    here."""
    done: list[str] = []

    def step(name: str, result: object = None) -> Callable[..., object]:
        def stub(*args: object, **kwargs: object) -> object:
            done.append(name)
            return result

        return stub

    built = SimpleNamespace(schema=(), launch_args=(), owned_tensors=())
    for name, stub in (
        ("_cute_arg_signature", step("signature")),
        ("_build_cached_cute_schema_and_args", step("arguments", built)),
        ("_get_compiled_cute_launcher", step("compiled", step("issued"))),
        ("_record_cute_owned_launch_tensors", step("owned")),
        ("_cute_current_stream", lambda: None),
        ("_set_cute_last_launch_cache_entry", step("last")),
        ("_cute_maybe_build_fastpath", step("fast")),
    ):
        monkeypatch.setattr(launcher, name, stub)

    def launch(
        plans: Sequence[dict[str, object]],
        args: tuple[object, ...],
        **stated: object,
    ) -> list[str]:
        """``stated``: what else the kernel object states for the launcher
        (``_helion_cute_index_reach=...``)."""
        done.clear()
        kernel = SimpleNamespace(_helion_cute_wrapper_plans=list(plans), **stated)
        try:
            launcher._launch_cute_marshalled(kernel, args, (1, 1, 1), (128, 1, 1), None)
        except exc.BackendUnsupported:
            assert not done, done
            raise
        return list(done)

    return launch
