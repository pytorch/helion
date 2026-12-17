"""A config model: predicts how much slower than a kernel's best config a
config will run, from features alone (``features``), without running it.

``ConfigModel.fit`` trains on the timed configs of searched kernels
(``dataset.KernelSamples``) and ``ConfigModel.score`` scores configs of any
kernel: lower is faster, 0 is "as fast as the best config". The scores rank
the configs of one kernel; they do not compare kernels.

Training uses scikit-learn: a histogram gradient-boosted tree ensemble by
default (``"gbt"``), or one decision tree (``"tree"``), which can be read.
Missing features are NaN, which both handle natively. The trained trees are
then copied out of scikit-learn into a ``TreeEnsemble``, plain arrays that
this module evaluates with NumPy, so scoring needs no scikit-learn and a
model is data: ``save`` writes it as JSON, which ``load`` reads back
(checking that it reads this Helion's features), and Helion can ship models
in its package (``shipped``).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import ContextManager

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

# The ``format`` and ``format_version`` of a saved model: the version changes
# when the file's layout does.
_FORMAT = "helion.config_model"
_FORMAT_VERSION = 1
# The arrays of a tree in the file (``Tree.to_json``).
_TREE_KEYS = frozenset(
    ("feature", "threshold", "missing_left", "left", "right", "leaf_value")
)


def _one_thread() -> ContextManager[object]:
    """Run scikit-learn's OpenMP code on one thread: the data are small, and
    on a many-core host the default pool spends far longer spinning its
    threads than computing (minutes for a few hundred rows)."""
    from threadpoolctl import threadpool_limits

    return threadpool_limits(limits=1)


@dataclasses.dataclass(frozen=True)
class Tree:
    """One regression tree: its inner nodes as parallel arrays, node 0 the
    root, and the values of its leaves. Inner node ``n`` sends a row to
    child ``left[n]`` when its feature ``feature[n]`` is at most
    ``threshold[n]``, or is missing (NaN) and ``missing_left[n]``; to
    ``right[n]`` otherwise. A child ``c >= 0`` is inner node ``c``, and
    ``c < 0`` is leaf ``-1 - c``, which predicts ``leaf_value[-1 - c]``. A
    tree of one leaf has no inner nodes."""

    feature: np.ndarray
    threshold: np.ndarray
    missing_left: np.ndarray
    left: np.ndarray
    right: np.ndarray
    leaf_value: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The leaf value each row of ``x`` (rows by features) reaches."""
        rows = np.arange(len(x))
        node = np.full(len(x), 0 if len(self.feature) else -1, dtype=np.int64)
        while True:
            inner = node >= 0
            if not inner.any():
                return self.leaf_value[-1 - node]
            at = np.where(inner, node, 0)
            value = x[rows, self.feature[at]]
            go_left = np.where(
                np.isnan(value), self.missing_left[at], value <= self.threshold[at]
            )
            node = np.where(
                inner, np.where(go_left, self.left[at], self.right[at]), node
            )

    @classmethod
    def from_nodes(
        cls,
        is_leaf: np.ndarray,
        feature: np.ndarray,
        threshold: np.ndarray,
        missing_left: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
        value: np.ndarray,
    ) -> Tree:
        """The tree of arrays over all of its nodes, inner and leaf (as
        scikit-learn keeps them), children indexing that array."""
        inner = np.flatnonzero(~is_leaf)
        leaves = np.flatnonzero(is_leaf)
        # Each node's index among the inner nodes, or among the leaves as
        # ``-1 - k``.
        index = np.empty(len(is_leaf), dtype=np.int64)
        index[inner] = np.arange(len(inner))
        index[leaves] = -1 - np.arange(len(leaves))
        return cls(
            feature=feature[inner].astype(np.int64),
            # A split that only separates missing values has an infinite
            # threshold; the largest float compares the same with the
            # finite features it reads (``matrix`` turns others into NaN)
            # and keeps the file standard JSON.
            threshold=np.nan_to_num(
                threshold[inner].astype(np.float64),
                posinf=np.finfo(np.float64).max,
                neginf=-np.finfo(np.float64).max,
            ),
            missing_left=missing_left[inner].astype(bool),
            left=index[left[inner]],
            right=index[right[inner]],
            leaf_value=value[leaves].astype(np.float64),
        )

    def to_json(self) -> dict[str, list[int] | list[float]]:
        return {
            "feature": self.feature.tolist(),
            "threshold": self.threshold.tolist(),
            "missing_left": self.missing_left.astype(np.int64).tolist(),
            "left": self.left.tolist(),
            "right": self.right.tolist(),
            "leaf_value": self.leaf_value.tolist(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, object]) -> Tree:
        """The tree ``to_json`` wrote. Raises ``ValueError`` for any other
        value: an array that is not a list of numbers of its kind, arrays of
        lengths that do not fit, a child out of order, a split on a negative
        feature or a threshold or leaf value that is not finite."""
        tree = cls(
            feature=_json_array(data, "feature", np.int64),
            threshold=_json_array(data, "threshold", np.float64),
            missing_left=_json_array(data, "missing_left", bool),
            left=_json_array(data, "left", np.int64),
            right=_json_array(data, "right", np.int64),
            leaf_value=_json_array(data, "leaf_value", np.float64),
        )
        size = len(tree.feature)
        arrays = (tree.threshold, tree.missing_left, tree.left, tree.right)
        if any(len(a) != size for a in arrays):
            raise ValueError("a config model tree has arrays of different lengths")
        if len(tree.leaf_value) != size + 1:
            raise ValueError(
                "a config model tree has not one leaf more than inner nodes"
            )
        children = np.concatenate([tree.left, tree.right])
        parents = np.concatenate([np.arange(size)] * 2)
        # An inner child comes after its parent, so a walk from the root
        # ends; a leaf child is one of the leaves.
        inner = children >= 0
        if ((children[inner] <= parents[inner]) | (children[inner] >= size)).any() or (
            -1 - children[~inner] >= size + 1
        ).any():
            raise ValueError("a config model tree has a child out of order")
        if (tree.feature < 0).any():
            raise ValueError("a config model tree splits on a negative feature")
        if not (
            np.isfinite(tree.threshold).all() and np.isfinite(tree.leaf_value).all()
        ):
            raise ValueError("a config model tree has a value that is not finite")
        return tree


def _is_number(value: object) -> bool:
    """Whether a JSON value is a number a float holds: a float, or an int
    no larger than a float represents exactly (JSON ints have any size)."""
    return type(value) is float or (type(value) is int and abs(value) <= 1 << 53)


def _json_array(data: Mapping[str, object], key: str, kind: type) -> np.ndarray:
    """``data[key]`` as an array of ``kind``: a list of ints (no bools) for
    np.int64, of 0 and 1 (or bools) for bool, of numbers (no bools) for
    np.float64; ``ValueError`` for anything else."""
    values = data[key]
    if kind is bool:
        ok = isinstance(values, list) and all(v in (0, 1) for v in values)
    elif kind is np.int64:
        ok = isinstance(values, list) and all(
            type(v) is int and abs(v) < 1 << 62 for v in values
        )
    else:
        ok = isinstance(values, list) and all(map(_is_number, values))
    if not ok:
        raise ValueError(f"a config model tree's {key!r} is no list of its numbers")
    return np.asarray(values, dtype=kind)


@dataclasses.dataclass(frozen=True)
class TreeEnsemble:
    """Regression trees whose predictions add up, on top of ``baseline``: a
    gradient-boosted ensemble, or one decision tree (baseline 0).
    ``float32_inputs``: the trees compare features rounded to float32, as a
    scikit-learn decision tree does."""

    baseline: float
    trees: tuple[Tree, ...]
    float32_inputs: bool = False

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.float32_inputs:
            x = x.astype(np.float32).astype(np.float64)
        out = np.full(len(x), self.baseline)
        for tree in self.trees:
            out += tree.predict(x)
        return out

    @classmethod
    def from_sklearn(cls, regressor: object) -> TreeEnsemble:
        """The trees of a fitted ``HistGradientBoostingRegressor`` or
        ``DecisionTreeRegressor``, which predict what it predicts (squared
        error: the ensemble's prediction is its baseline plus its trees')."""
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.tree import DecisionTreeRegressor

        # The fitted trees are attributes scikit-learn keeps to itself
        # (``test_trees_predict_what_scikit_learn_predicts`` checks the copy).
        fitted: Any = regressor
        if isinstance(regressor, HistGradientBoostingRegressor):
            trees = []
            for (predictor,) in fitted._predictors:
                nodes = predictor.nodes
                if nodes["is_categorical"].any():
                    raise ValueError("config models have no categorical splits")
                trees.append(
                    Tree.from_nodes(
                        is_leaf=nodes["is_leaf"].astype(bool),
                        feature=nodes["feature_idx"],
                        threshold=nodes["num_threshold"],
                        missing_left=nodes["missing_go_to_left"],
                        left=nodes["left"],
                        right=nodes["right"],
                        value=nodes["value"],
                    )
                )
            baseline = float(np.ravel(fitted._baseline_prediction)[0])
            return cls(baseline, tuple(trees))
        if isinstance(regressor, DecisionTreeRegressor):
            tree = fitted.tree_
            return cls(
                0.0,
                (
                    Tree.from_nodes(
                        is_leaf=tree.children_left < 0,
                        feature=tree.feature,
                        threshold=tree.threshold,
                        missing_left=tree.missing_go_to_left,
                        left=tree.children_left,
                        right=tree.children_right,
                        value=tree.value.reshape(-1),
                    ),
                ),
                float32_inputs=True,
            )
        raise TypeError(f"no trees to copy from a {type(regressor).__name__}")


def _regressor(kind: str, seed: int) -> object:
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
    """A trained tree ensemble and the feature names it reads, in order."""

    feature_names: list[str]
    ensemble: TreeEnsemble
    # The backend of the kernels it trained on, and whether their rows held
    # the backend's own features (``BackendSearchSurface.config_features``):
    # scoring has to compute the same features (``check_compatible``).
    backend: str
    uses_surface: bool
    features_version: int = FEATURES_VERSION
    # What it was trained on and how (the regressor's kind and parameters,
    # the number of kernels and configs, anything its trainer adds), for a
    # reader of the file; scoring does not read it.
    training: dict[str, object] = dataclasses.field(default_factory=dict)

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
        """Train on ``kernels``, each config's target its log2 slowdown over
        its kernel's best, clipped at ``clip_log2`` doublings: a config 30x
        slower than the best is as useless as one 300x slower, and the clip
        keeps those from dominating the squared loss."""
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
        regressor = _regressor(kind, seed)
        with _one_thread():
            regressor.fit(  # pyrefly: ignore [missing-attribute]
                _matrix(names, rows), np.asarray(targets), sample_weight=weights
            )
        return cls(
            names,
            TreeEnsemble.from_sklearn(regressor),
            backend=backends.pop(),
            uses_surface=surface is not None,
            training={
                "kind": kind,
                "seed": seed,
                "clip_log2": clip_log2,
                "kernels": len(kernels),
                "configs": len(rows),
            },
        )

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
        return _matrix(self.feature_names, rows)

    def score_rows(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        if not rows:
            return np.zeros(0)
        return self.ensemble.predict(self.matrix(rows))

    def score(
        self,
        kernel: KernelFeatures,
        configs: Sequence[Mapping[str, object]],
        surface: BackendSearchSurface | None = None,
    ) -> np.ndarray:
        """Predicted log2 slowdown of each of ``configs`` over the kernel's best."""
        return self.score_rows([config_features(kernel, c, surface) for c in configs])

    @functools.cached_property
    def digest(self) -> str:
        """The sha256 of the model's JSON, which names the model in the
        autotune cache; computed once per model, which must not change once
        a search has used it (nothing in Helion changes a model it built or
        read)."""
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    def to_json(self) -> str:
        """The model as the text of a JSON file: its fields first, then its
        trees, one per line."""
        header = {
            "format": _FORMAT,
            "format_version": _FORMAT_VERSION,
            "features_version": self.features_version,
            "backend": self.backend,
            "uses_surface": self.uses_surface,
            "training": self.training,
            "feature_names": self.feature_names,
            "baseline": self.ensemble.baseline,
            "float32_inputs": self.ensemble.float32_inputs,
        }
        fields = [
            f"  {json.dumps(key)}: {json.dumps(value, sort_keys=True, allow_nan=False)}"
            for key, value in header.items()
        ]
        trees = ",\n".join(
            "    " + json.dumps(tree.to_json(), separators=(",", ":"), allow_nan=False)
            for tree in self.ensemble.trees
        )
        return "{\n" + ",\n".join(fields) + ',\n  "trees": [\n' + trees + "\n  ]\n}\n"

    @classmethod
    def from_json(cls, text: str, *, source: str = "the config model") -> ConfigModel:
        """The model ``to_json`` wrote. Raises ``ValueError`` for a file of
        another format or version, or one that reads features of another
        version than this Helion computes."""
        data = json.loads(text)
        if not isinstance(data, dict) or data.get("format") != _FORMAT:
            raise ValueError(f"{source} is not a Helion config model")
        if data.get("format_version") != _FORMAT_VERSION:
            raise ValueError(
                f"{source} has format version {data.get('format_version')}; "
                f"this Helion reads version {_FORMAT_VERSION}"
            )
        if data.get("features_version") != FEATURES_VERSION:
            raise ValueError(
                f"{source} was trained on features version "
                f"{data.get('features_version')}; this Helion computes version "
                f"{FEATURES_VERSION}"
            )

        def field(key: str, kind: type | tuple[type, ...]) -> Any:  # noqa: ANN401
            value = data.get(key)
            if not isinstance(value, kind) or (
                kind is not bool and isinstance(value, bool)
            ):
                raise ValueError(f"{source} has no valid {key!r}")
            return value

        names = field("feature_names", list)
        if not all(isinstance(name, str) for name in names):
            raise ValueError(f"{source} has no valid 'feature_names'")
        if not _is_number(data.get("baseline")):
            raise ValueError(f"{source} has no valid 'baseline'")
        baseline = float(data["baseline"])
        trees = []
        for tree in field("trees", list):
            if not isinstance(tree, dict) or set(tree) != _TREE_KEYS:
                raise ValueError(f"{source} has a tree without the arrays {_TREE_KEYS}")
            trees.append(Tree.from_json(tree))
        if any(
            len(tree.feature) and int(tree.feature.max()) >= len(names)
            for tree in trees
        ):
            raise ValueError(f"{source} splits on a feature it does not name")
        if not math.isfinite(baseline):
            raise ValueError(f"{source} predicts a value that is not finite")
        return cls(
            names,
            TreeEnsemble(baseline, tuple(trees), field("float32_inputs", bool)),
            backend=field("backend", str),
            uses_surface=field("uses_surface", bool),
            features_version=FEATURES_VERSION,
            training=field("training", dict),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ConfigModel:
        return cls.from_json(Path(path).read_text(encoding="utf-8"), source=str(path))


def _matrix(names: Sequence[str], rows: Sequence[Mapping[str, float]]) -> np.ndarray:
    """``rows`` as a matrix of the features ``names``, NaN where missing."""
    out = np.full((len(rows), len(names)), np.nan)
    index = {name: i for i, name in enumerate(names)}
    for r, row in enumerate(rows):
        for name, value in row.items():
            i = index.get(name)
            if i is not None and math.isfinite(value):
                out[r, i] = value
    return out
