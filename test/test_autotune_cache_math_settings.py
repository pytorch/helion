from __future__ import annotations

import os
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Callable
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.backend_registry import get_backend_class
from helion._testing import skipIfRefEager
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.local_cache import LocalAutotuneCache
import helion.language as hl
from helion.runtime.kernel import BoundKernel
from helion.runtime.settings import Settings
from helion.runtime.settings import default_dot_precision

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _clear_math_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("HELION_FAST_MATH", "HELION_FP_CONTRACTION", "TRITON_F32_DEFAULT"):
        monkeypatch.delenv(var, raising=False)


def _tanh_kernel_fn(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.tanh(x[tile])
    return out


class _RecordingSearch(BaseSearch):
    def __init__(
        self,
        kernel: BoundKernel[object],
        args: tuple[object, ...],
        *,
        config: helion.Config,
    ) -> None:
        super().__init__(kernel, args)
        self._config = config
        self.calls = 0

    def autotune(self, *, skip_cache: bool = False) -> helion.Config:
        self.calls += 1
        return self._config


def _bind_cpu(
    fn: Callable[[torch.Tensor], torch.Tensor], **settings: object
) -> tuple[BoundKernel[object], tuple[torch.Tensor]]:
    kernel = helion.kernel(
        autotune_effort="none",
        **settings,
    )(fn)
    x = torch.empty((64,), dtype=torch.float32)
    return kernel.bind((x,)), (x,)


def _stub_key(
    backend_name: str,
    settings: Settings,
    *,
    device: torch.device | None = None,
) -> str:
    """Exercise ``BoundKernel.extra_cache_key`` without requiring external
    backend toolchains (Triton or JAX) to be installed in the test venv."""
    bound = SimpleNamespace(
        kernel=SimpleNamespace(cute_structural_policy=None),
        env=SimpleNamespace(
            backend=get_backend_class(backend_name)(),
            device=device if device is not None else torch.device("cpu"),
            input_alignment_limit=None,
            dispatch_guards_enforced=True,
            symbolic_stride_sources=(),
            settings=settings,
        ),
    )
    return BoundKernel.extra_cache_key(bound)  # type: ignore[arg-type]


def _stub_extra_cache_key(backend_name: str, **settings: object) -> str:
    return _stub_key(
        backend_name,
        Settings(
            backend=backend_name,
            autotune_effort="none",
            **settings,  # type: ignore[arg-type]
        ),
    )


def _make_cache(search: BaseSearch) -> LocalAutotuneCache:
    with (
        patch(
            "helion.autotuner.local_cache.extract_device",
            return_value=torch.device("cuda:0"),
        ),
        patch(
            "helion.autotuner.local_cache.get_device_name",
            return_value="cpu-test-gpu",
        ),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.version.cuda", "12.8"),
    ):
        return LocalAutotuneCache(search)


def test_default_math_settings_keep_extra_cache_key_empty() -> None:
    bound, _ = _bind_cpu(_tanh_kernel_fn)
    assert bound.extra_cache_key() == ""


def test_default_dot_precision_matches_backend_static_defaults() -> None:
    assert default_dot_precision("pallas") == "default"
    with patch("helion.runtime.settings.is_hip", return_value=False):
        assert default_dot_precision("triton") == "tf32"
        assert default_dot_precision("cute") == "tf32"
    with (
        patch("helion.runtime.settings.is_hip", return_value=True),
        patch(
            "helion.runtime.settings.supports_tf32_precision_on_amd",
            return_value=False,
        ),
    ):
        assert default_dot_precision("triton") == "ieee"


def test_fast_math_and_fp_contraction_change_extra_cache_key() -> None:
    base, _ = _bind_cpu(_tanh_kernel_fn)
    fast, _ = _bind_cpu(_tanh_kernel_fn, fast_math=True)

    assert base.extra_cache_key() == ""
    assert fast.extra_cache_key() == "math_settings:fast_math=1"

    if base.env.backend.controls_fp_contraction:
        no_fma, _ = _bind_cpu(_tanh_kernel_fn, fp_contraction=False)
        both, _ = _bind_cpu(_tanh_kernel_fn, fast_math=True, fp_contraction=False)
        assert no_fma.extra_cache_key() == "math_settings:fp_contraction=0"
        assert both.extra_cache_key() == "math_settings:fast_math=1,fp_contraction=0"


def test_dot_precision_changes_extra_cache_key_even_with_env_override() -> None:
    with (
        patch("helion.runtime.settings.is_hip", return_value=False),
        patch.dict(os.environ, {"HELION_BACKEND": "triton"}, clear=False),
    ):
        assert _stub_extra_cache_key("triton") == ""
        assert (
            _stub_extra_cache_key("triton", dot_precision="tf32x3")
            == "math_settings:dot_precision=tf32x3"
        )
        # Aliases that lower to the same backend precision share one key.
        assert (
            _stub_extra_cache_key("triton", dot_precision="high")
            == "math_settings:dot_precision=tf32x3"
        )
        assert (
            _stub_extra_cache_key("triton", dot_precision="highest")
            == "math_settings:dot_precision=ieee"
        )
        with patch.dict(os.environ, {"TRITON_F32_DEFAULT": "tf32x3"}):
            assert (
                _stub_extra_cache_key("triton") == "math_settings:dot_precision=tf32x3"
            )


def test_cross_backend_dot_precision_keying() -> None:
    # Explicit backend="pallas" under default HELION_BACKEND (triton) gets
    # dot_precision="tf32", which Pallas lowers to "default": no spurious suffix.
    with (
        patch("helion.runtime.settings.is_hip", return_value=False),
        patch.dict(os.environ, {"HELION_BACKEND": "triton"}, clear=False),
    ):
        assert _stub_extra_cache_key("pallas") == ""

    # Explicit backend="triton" under HELION_BACKEND="pallas" gets
    # dot_precision="default", which Triton lowers to "tf32": matches the
    # non-HIP host default ("tf32") so no suffix is added...
    with (
        patch("helion.runtime.settings.is_hip", return_value=False),
        patch.dict(os.environ, {"HELION_BACKEND": "pallas"}, clear=False),
    ):
        assert _stub_extra_cache_key("triton") == ""

    # ...whereas on a non-TF32 ROCm host whose static default is "ieee", the
    # emitted "tf32" genuinely differs from "ieee" and must be keyed.
    with (
        patch("helion.runtime.settings.is_hip", return_value=True),
        patch(
            "helion.runtime.settings.supports_tf32_precision_on_amd",
            return_value=False,
        ),
        patch.dict(os.environ, {"HELION_BACKEND": "pallas"}, clear=False),
    ):
        assert _stub_extra_cache_key("triton") == "math_settings:dot_precision=tf32"


def test_env_fast_math_changes_extra_cache_key() -> None:
    with patch.dict(os.environ, {"HELION_FAST_MATH": "1"}):
        env_fast, _ = _bind_cpu(_tanh_kernel_fn)
    assert env_fast.extra_cache_key() == "math_settings:fast_math=1"


@skipIfRefEager("Ref eager mode skips tracing and has no autotune config spec")
def test_local_autotune_cache_separates_fast_math_entries(tmp_path: Path) -> None:
    exact_bound, args = _bind_cpu(_tanh_kernel_fn, fast_math=False)
    fast_bound, _ = _bind_cpu(_tanh_kernel_fn, fast_math=True)

    exact_cfg = exact_bound.config_spec.default_config()
    fast_cfg = helion.Config(**{**exact_cfg.config, "block_sizes": [32]})

    with patch.dict(os.environ, {"HELION_CACHE_DIR": str(tmp_path)}):
        exact_search = _RecordingSearch(exact_bound, args, config=exact_cfg)
        exact_cache = _make_cache(exact_search)
        assert exact_cache.autotune() == exact_cfg
        assert exact_search.calls == 1

        # Re-running with the same fast_math=False setting hits the cache.
        exact_search_2 = _RecordingSearch(exact_bound, args, config=fast_cfg)
        exact_cache_2 = _make_cache(exact_search_2)
        assert exact_cache_2.autotune() == exact_cfg
        assert exact_search_2.calls == 0

        # Switching to fast_math=True must miss the fast_math=False entry and
        # run its own search rather than returning exact_cfg.
        fast_search = _RecordingSearch(fast_bound, args, config=fast_cfg)
        fast_cache = _make_cache(fast_search)
        assert fast_cache.key.stable_hash() != exact_cache.key.stable_hash()
        assert fast_cache.autotune() == fast_cfg
        assert fast_search.calls == 1


def test_rocm_default_dot_precision_survives_cpu_render_target() -> None:
    """A kernel decorated on a non-TF32 ROCm host (e.g. MI350X/gfx950, where
    ``Settings()`` captures ``dot_precision="ieee"``) keeps an empty
    ``extra_cache_key()`` when later bound under a CPU render target where
    ``is_hip()`` returns False, while an explicit non-default precision still
    keys the cache."""
    with (
        patch("helion.runtime.settings.is_hip", return_value=True),
        patch(
            "helion.runtime.settings.supports_tf32_precision_on_amd",
            return_value=False,
        ),
        patch.dict(os.environ, {"HELION_BACKEND": "triton"}, clear=False),
    ):
        rocm_default_settings = Settings(backend="triton", autotune_effort="none")
        rocm_explicit_tf32 = Settings(
            backend="triton", autotune_effort="none", dot_precision="tf32"
        )
    assert rocm_default_settings.dot_precision == "ieee"
    assert rocm_default_settings._host_default_dot_precision == "ieee"
    with patch("helion.runtime.settings.is_hip", return_value=False):
        assert _stub_key("triton", rocm_default_settings) == ""
        assert _stub_key("triton", rocm_default_settings.copy()) == ""
        assert (
            _stub_key("triton", rocm_explicit_tf32)
            == "math_settings:dot_precision=tf32"
        )


def test_mixed_amd_gpus_distinguish_ieee_and_tf32_on_same_target_device() -> None:
    """On a mixed-GPU AMD host, a Settings built while current_device is
    gfx950 (capturing ``"ieee"``) and one built while current_device is gfx942
    (capturing ``"tf32"``) must produce distinct cache keys when both bind on a
    gfx942 target device (``cuda:1``)."""
    arch_by_idx = {0: "gfx950", 1: "gfx942"}

    def _fake_arch_for_index(idx: int) -> str | None:
        return arch_by_idx.get(idx)

    with (
        patch("helion.runtime.settings.is_hip", return_value=True),
        patch("helion._compat.is_hip", return_value=True),
        patch(
            "helion._compat._amd_base_arch_for_index",
            side_effect=_fake_arch_for_index,
        ),
        patch.dict(os.environ, {"HELION_BACKEND": "triton"}, clear=False),
    ):
        with patch("helion._compat._amd_base_arch", return_value="gfx950"):
            settings_from_950 = Settings(backend="triton", autotune_effort="none")
        with patch("helion._compat._amd_base_arch", return_value="gfx942"):
            settings_from_942 = Settings(backend="triton", autotune_effort="none")
        assert settings_from_950.dot_precision == "ieee"
        assert settings_from_942.dot_precision == "tf32"
        target_942 = torch.device("cuda", 1)
        assert (
            _stub_key("triton", settings_from_950, device=target_942)
            == "math_settings:dot_precision=ieee"
        )
        assert _stub_key("triton", settings_from_942, device=target_942) == ""
        target_950 = torch.device("cuda", 0)
        assert _stub_key("triton", settings_from_950, device=target_950) == ""
        assert (
            _stub_key("triton", settings_from_942, device=target_950)
            == "math_settings:dot_precision=tf32"
        )
