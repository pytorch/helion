"""``helion.exc`` errors survive pickling with their type, text and attributes.

The autotuner's benchmark worker sends the error a candidate raised to the
parent pickled (``benchmark_worker._WorkerFailure``); an error that does not
unpickle arrives there as a ``BenchmarkSubprocessError`` instead, which the
parent counts as a worker failure rather than a compile failure.
"""

from __future__ import annotations

from multiprocessing.reduction import ForkingPickler
import string

import pytest

from helion import exc
from helion._compiler.cross_loop_dsmem import DsmemRefusal
from helion._compiler.source_location import SourceLocation
from helion.autotuner.benchmark_worker import PHASE_COMPILED
from helion.autotuner.benchmark_worker import _set_job_phase
from helion.autotuner.benchmark_worker import job_phase

pytestmark = pytest.mark.cpu_only

# The arguments of the classes whose constructor is not ``_FixedMessage``'s
# (which takes the fields of the class's ``message``).
_CONSTRUCTOR_ARGS: dict[type[exc._FixedMessage], tuple[object, ...]] = {
    exc.BackendImplementationMissing: ("cute", "no lowering"),
    exc.BackendUnsupported: ("cute", "no lowering"),
    exc.RankMismatch: (2, 3, "shape [4, 4]"),
    exc.NoConfigFound: (": every config failed",),
    exc.CantCombineTypesInControlFlow: ("acc", "int", "float", "cast first"),
    exc.InternalError: (ValueError("worker detail"),),
    exc.TorchOpTracingError: (ValueError("worker detail"),),
    # Defined outside ``helion.exc``, with an attribute of its own.
    DsmemRefusal: ((2, 0), "the cluster is too small"),
}


def _message_args(
    error_type: type[exc._FixedMessage],
) -> tuple[tuple[object, ...], dict[str, object]]:
    """Distinct values for the fields of ``error_type.message``."""
    args: list[object] = []
    kwargs: dict[str, object] = {}
    automatic = 0
    for _, field, _, _ in string.Formatter().parse(error_type.message):
        if field is None:
            continue
        if field == "":
            field = str(automatic)
            automatic += 1
        if field.isdigit():
            while len(args) <= int(field):
                args.append(f"<argument {len(args)}>")
        else:
            kwargs[field] = f"<{field}>"
    return tuple(args), kwargs


def _make(error_type: type[exc._FixedMessage]) -> exc._FixedMessage:
    if error_type in _CONSTRUCTOR_ARGS:
        return error_type(*_CONSTRUCTOR_ARGS[error_type])
    # A class with a constructor of its own needs an entry above.
    assert error_type.__init__ is exc._FixedMessage.__init__, error_type
    args, kwargs = _message_args(error_type)
    return error_type(*args, **kwargs)


# Every public error and warning class of ``helion.exc``, plus one subclass
# defined elsewhere with a constructor and an attribute of its own.
_ERROR_TYPES = [
    value
    for name, value in vars(exc).items()
    if isinstance(value, type)
    and issubclass(value, exc._FixedMessage)
    and value.__module__ == exc.__name__
    and not name.startswith("_")
] + [DsmemRefusal]


# One case per class: what each one pickles differently is its
# message template and constructor, which is what the test checks, and a
# case costs a few microseconds (no kernel is compiled or launched).
@pytest.mark.parametrize("error_type", _ERROR_TYPES, ids=lambda t: t.__name__)
def test_error_round_trips_with_type_text_and_attributes(
    error_type: type[exc._FixedMessage],
) -> None:
    worker = SourceLocation(1, 0, 1, 4, "worker", __file__)
    with worker:
        error = _make(error_type)
    # What the benchmark worker's parent notes on an error it restored.
    _set_job_phase(error, PHASE_COMPILED)
    text = str(error)
    assert "While processing:" in text
    # The parent is elsewhere: a restored error keeps the worker's location
    # and text rather than formatting a new one.
    with SourceLocation(2, 0, 2, 4, "parent", __file__):
        restored = error
        for _ in range(2):
            restored = ForkingPickler.loads(ForkingPickler.dumps(restored))
            assert type(restored) is error_type
            assert str(restored) == text
            assert restored.args == error.args
            assert restored.location.name == "worker"
            assert restored.base_msg_len == error.base_msg_len
            assert job_phase(restored) == PHASE_COMPILED
            assert vars(restored) == vars(error)
    if error_type is DsmemRefusal:
        assert restored.indices == (0, 2)  # pyrefly: ignore[missing-attribute]


def test_chained_error_round_trips_without_its_cause() -> None:
    """``raise ... from`` does not stop an error from pickling, whatever the
    cause: like any exception's, its cause and traceback stay behind (its
    text names the cause where the code put it there), and notes travel."""

    class LocalCause(Exception):
        """Not importable by name, so it does not pickle."""

    try:
        try:
            raise LocalCause("walk")
        except LocalCause as cause:
            raise exc.CuteSassCheckFailed(
                "kernel", "hinted_cp_async", f"could not read the cubin: {cause}"
            ) from cause
    except exc.CuteSassCheckFailed as raised:
        error = raised
    # What ``add_note`` (Python 3.11+) stores, in the instance dict as well.
    error.__notes__ = ["a note"]
    assert isinstance(error.__cause__, LocalCause)

    restored = ForkingPickler.loads(ForkingPickler.dumps(error))

    assert type(restored) is exc.CuteSassCheckFailed
    assert str(restored) == str(error)
    assert "could not read the cubin: walk" in str(restored)
    assert restored.__cause__ is None
    assert restored.__traceback__ is None
    assert restored.__notes__ == ["a note"]
