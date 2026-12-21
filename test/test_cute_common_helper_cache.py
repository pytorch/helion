"""Ordinary device helper edits invalidate persisted CuTe machine code."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from helion.runtime.cute import launcher
from helion.runtime.cute import source_dependencies

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def common_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for relative in source_dependencies._COMMON_DEPENDENCIES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {relative}\ndef helper():\n    return 1\n")
    monkeypatch.setattr(source_dependencies, "_PACKAGE_ROOT", tmp_path)
    return tmp_path


def _ordinary_key() -> str | None:
    kernel = SimpleNamespace(
        __name__="cute_kernel",
        _helion_cute_source_hash="unchanged generated import",
    )
    return launcher._cute_disk_cache_key(kernel, (), (128, 1, 1), (), None, None)


@pytest.mark.parametrize("relative", source_dependencies._COMMON_DEPENDENCIES)
def test_helper_edit_changes_ordinary_kernel_key(
    common_sources: Path, relative: str
) -> None:
    before = _ordinary_key()
    assert before is not None
    (common_sources / relative).write_text("def helper():\n    return 2\n")
    after = _ordinary_key()
    assert after is not None and after != before


@pytest.mark.parametrize("relative", source_dependencies._COMMON_DEPENDENCIES)
def test_missing_common_helper_disables_persisted_reuse(
    common_sources: Path, relative: str
) -> None:
    assert _ordinary_key() is not None
    (common_sources / relative).unlink()
    assert _ordinary_key() is None


def test_unrelated_helper_does_not_change_ordinary_kernel_key(
    common_sources: Path,
) -> None:
    before = _ordinary_key()
    assert before is not None
    (common_sources / "unrelated.py").write_text("def helper():\n    return 7\n")
    assert _ordinary_key() == before


def test_the_module_that_applies_the_compile_options_is_keyed() -> None:
    # The key holds a launch's options as a string. The launcher compiles
    # through the standalone launcher, which decides what the string means
    # to the DSL: an edit there compiles an unchanged string to another
    # module, so its source is in every key (the parametrized tests above
    # cover the edit).
    pytest.importorskip("cutlass")  # the standalone launcher imports cutlass
    from helion.runtime.cute import compile_cache
    from helion.runtime.cute import standalone_launcher

    with patch.object(
        standalone_launcher, "_standalone_compile", return_value="compiled"
    ) as compile_under_options:
        compiled = compile_cache.compile_with_options("jit", ("a",), "--opt-level 3")
    assert compiled == "compiled"
    compile_under_options.assert_called_once_with(
        "jit", ("a",), "--opt-level 3", tvm_ffi=True
    )
    relative = "runtime/cute/standalone_launcher.py"
    assert Path(standalone_launcher.__file__).as_posix().endswith(f"/helion/{relative}")
    assert relative in source_dependencies._COMMON_DEPENDENCIES


def _called_helper_key(namespace: dict[str, object]) -> str | None:
    kernel = SimpleNamespace(
        __name__="cute_kernel",
        _helion_cute_source_hash="unchanged generated source",
        __wrapped__=SimpleNamespace(__globals__=namespace),
    )
    return launcher._cute_disk_cache_key(kernel, (), (128, 1, 1), (), None, None)


def test_called_helper_edit_changes_kernel_key(common_sources: Path) -> None:
    # The generated text names the helper; only its module source changes.
    pytest.importorskip("cutlass")  # reduce_helpers imports cutlass
    from helion._compiler.cute import reduce_helpers

    relative = "_compiler/cute/reduce_helpers.py"
    (common_sources / relative).write_text("def helper():\n    return 1\n")
    # reduce_helpers' own helper imports (the DSM stores of ``device/sync.py``)
    # are part of its closure; the fixture wrote that file with the other
    # common dependencies.
    namespace = {"_cute_grouped_reduce_warp": reduce_helpers._cute_grouped_reduce_warp}
    before = _called_helper_key(namespace)
    assert before is not None
    assert _called_helper_key({}) != before
    (common_sources / relative).write_text("def helper():\n    return 2\n")
    after = _called_helper_key(namespace)
    assert after is not None and after != before
    (common_sources / relative).unlink()
    assert _called_helper_key(namespace) is None


def test_cluster_reductions_key_on_device_sync() -> None:
    # The cluster reductions store to peer CTAs through the DSM helpers of
    # ``device/sync.py``; the helper closure follows module globals, so it
    # sees the defining module only through reduce_helpers' module-level
    # imports.
    pytest.importorskip("cutlass")
    from helion._compiler.cute import reduce_helpers

    for helper in (
        reduce_helpers._cute_grouped_reduce_cluster,
        reduce_helpers._cute_grouped_reduce_cluster_online_pair,
    ):
        sources = source_dependencies.referenced_helper_sources({"helper": helper})
        assert sources is not None
        assert "_compiler/cute/device/sync.py" in dict(sources)


def test_reduce_helpers_key_on_their_routing_alone() -> None:
    # The shared reduces dispatch on ``reduce_routing``, which keys them;
    # ``reduce_call``, the passes' vocabulary, stays out of every key, so an
    # edit to it leaves compiled kernels cached.
    pytest.importorskip("cutlass")
    from helion._compiler.cute import reduce_helpers

    sources = source_dependencies.referenced_helper_sources(
        {"helper": reduce_helpers._cute_grouped_reduce_shared_two_stage}
    )
    assert sources is not None
    assert "_compiler/cute/reduce_routing.py" in dict(sources)
    assert "_compiler/cute/reduce_call.py" not in dict(sources)
    common = source_dependencies._COMMON_DEPENDENCIES
    assert "_compiler/cute/reduce_routing.py" in common
    assert "_compiler/cute/reduce_call.py" not in common
