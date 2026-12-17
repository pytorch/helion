"""A config model: predicts how much slower than a kernel's best config a
config will run, from features alone (``features``), without running it.

``ConfigModel.fit`` trains on the timed configs of searched kernels
(``dataset.KernelSamples``) and ``ConfigModel.score`` scores configs of any
kernel: lower is faster, 0 is "as fast as the best config". The scores rank
the configs of one kernel; they do not compare kernels.

The regressor is scikit-learn's: a histogram gradient-boosted tree ensemble
by default (``"gbt"``), or one decision tree (``"tree"``), which can be read.
Missing features are NaN, which both handle natively. A trained model is
saved with ``save`` and read back with ``load`` (pickle: load only models you
wrote).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
import pickle
from typing import TYPE_CHECKING
from typing import ContextManager
from typing import Protocol

import numpy as np

from .dataset import feature_rows
from .features import FEATURES_VERSION
from .features import config_features

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..search_surface import BackendSearchSurface
    from .dataset import KernelSamples
    from .features import KernelFeatures


def _one_thread() -> ContextManager[object]:
    """Run scikit-learn's OpenMP code on one thread: the data are small, and
    on a many-core host the default pool spends far longer spinning its
    threads than computing (minutes for a few hundred rows)."""
    from threadpoolctl import threadpool_limits

    return threadpool_limits(limits=1)


class Regressor(Protocol):
    """What ``ConfigModel`` needs of a scikit-learn regressor."""

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Sequence[float] | None = None,
    ) -> object: ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...


def _regressor(kind: str, seed: int) -> Regressor:
    if kind == "gbt":
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=5,
            # Every row trains: a held-out slice would drop whole kernels'
            # worth of configs from a few hundred.
            early_stopping=False,
            random_state=seed,
        )
    if kind == "tree":
        from sklearn.tree import DecisionTreeRegressor

        return DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=seed)
    raise ValueError(f"unknown config model kind {kind!r}; expected 'gbt' or 'tree'")


@dataclasses.dataclass
class ConfigModel:
    """A trained regressor and the feature names it reads, in order."""

    feature_names: list[str]
    regressor: Regressor
    kind: str
    # The backend of the kernels it trained on, and whether their rows held
    # the backend's own features (``BackendSearchSurface.config_features``):
    # scoring has to compute the same features (``check_compatible``).
    backend: str
    uses_surface: bool
    features_version: int = FEATURES_VERSION
    # Targets above this many doublings are clipped: a config 30x slower
    # than the best is as useless as one 300x slower, and the clip keeps
    # those from dominating the squared loss.
    clip_log2: float = 4.0

    @classmethod
    def fit(
        cls,
        kernels: Sequence[KernelSamples],
        *,
        kind: str = "gbt",
        surface: BackendSearchSurface | None = None,
        seed: int = 0,
        clip_log2: float = 4.0,
    ) -> ConfigModel:
        backends = {kernel.features["backend"] for kernel in kernels}
        if len(backends) != 1:
            raise ValueError(
                f"a config model trains on the kernels of one backend, got {backends}"
            )
        rows: list[dict[str, float]] = []
        targets: list[float] = []
        weights: list[float] = []
        for kernel in kernels:
            kernel_rows, kernel_targets = feature_rows(kernel, surface)
            rows.extend(kernel_rows)
            targets.extend(min(t, clip_log2) for t in kernel_targets)
            # Every kernel weighs the same however many configs it timed.
            weights.extend([1.0 / len(kernel_rows)] * len(kernel_rows))
        # A feature no training row has a value for carries nothing to learn
        # (and an all-NaN column trips the histogram binning).
        names = sorted(
            {
                name
                for row in rows
                for name, value in row.items()
                if math.isfinite(value)
            }
        )
        model = cls(
            names,
            _regressor(kind, seed),
            kind,
            backend=backends.pop(),
            uses_surface=surface is not None,
            clip_log2=clip_log2,
        )
        with _one_thread():
            model.regressor.fit(
                model.matrix(rows), np.asarray(targets), sample_weight=weights
            )
        return model

    def check_compatible(
        self, kernel: KernelFeatures, surface: BackendSearchSurface | None
    ) -> None:
        """Raise ``ValueError`` unless this model can score configs of the
        kernel of ``kernel`` with ``surface``: features of its version, of
        the backend it trained on, with the backend's own features exactly
        when it trained with them."""
        if kernel["version"] != self.features_version:
            raise ValueError(
                f"the config model reads features version {self.features_version}, "
                f"the kernel's are version {kernel['version']}"
            )
        if kernel["backend"] != self.backend:
            raise ValueError(
                f"the config model trained on {self.backend} kernels, "
                f"not {kernel['backend']} ones"
            )
        if (surface is not None) != self.uses_surface:
            raise ValueError(
                "the config model trained "
                + ("with" if self.uses_surface else "without")
                + " the backend's config features"
            )

    def matrix(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        """``rows`` as a matrix of this model's features, NaN where missing."""
        out = np.full((len(rows), len(self.feature_names)), np.nan)
        index = {name: i for i, name in enumerate(self.feature_names)}
        for r, row in enumerate(rows):
            for name, value in row.items():
                i = index.get(name)
                if i is not None and math.isfinite(value):
                    out[r, i] = value
        return out

    def score_rows(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        if not rows:
            return np.zeros(0)
        with _one_thread():
            return self.regressor.predict(self.matrix(rows))

    def score(
        self,
        kernel: KernelFeatures,
        configs: Sequence[Mapping[str, object]],
        surface: BackendSearchSurface | None = None,
    ) -> np.ndarray:
        """Predicted log2 slowdown of each of ``configs`` over the kernel's best."""
        return self.score_rows([config_features(kernel, c, surface) for c in configs])

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: str | Path) -> ConfigModel:
        model = pickle.loads(Path(path).read_bytes())
        if not isinstance(model, ConfigModel):
            raise TypeError(f"{path} holds no ConfigModel")
        if model.features_version != FEATURES_VERSION:
            raise ValueError(
                f"{path} was trained on features version {model.features_version}; "
                f"this Helion computes version {FEATURES_VERSION}"
            )
        return model
