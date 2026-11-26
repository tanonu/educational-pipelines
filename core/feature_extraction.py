"""feature_extraction.py module"""

from typing import Optional, Sequence

import numpy as np

import config.load_config
from core.classification_metrics import roc_auc_score
from core.preprocessing import Transformer, as_2d_float

config = config.load_config.config


class RocFeatureSelector(Transformer):
    """Keeps the ``n_features`` columns that are best *single-feature classifiers*.

    Each column on its own is used as a classifier score; its ROC-AUC measures
    how well it separates the classes. Columns are ranked by ``|AUC - 0.5|``,
    so a feature that is *lower* for positives counts just as much as one that
    is higher. Limitation (nice discussion point): features that only differ in
    their *spread* between classes have an AUC near 0.5 and are missed.

    Args:
        n_features: Number of columns to keep.
    """

    _param_names = ("n_features",)
    _state_names = ("auc_scores_", "selected_indices_")

    def __init__(self, n_features: int = 20) -> None:
        self.n_features = n_features
        self.auc_scores_: Optional[np.ndarray] = None
        self.selected_indices_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "RocFeatureSelector":
        if y is None:
            raise ValueError("RocFeatureSelector is supervised: pass the labels y")
        X = as_2d_float(X)
        if self.n_features > X.shape[1]:
            raise ValueError(f"cannot select {self.n_features} of {X.shape[1]} features")
        self.auc_scores_ = np.array([roc_auc_score(y, X[:, j]) for j in range(X.shape[1])])
        strength = np.abs(self.auc_scores_ - 0.5)
        self.selected_indices_ = np.argsort(-strength, kind="mergesort")[: self.n_features]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = as_2d_float(X)
        return X[:, self.selected_indices_]

    def feature_names_out(self, input_names: Sequence[str]) -> list[str]:
        return [input_names[j] for j in self.selected_indices_]


class _SvdProjection(Transformer):
    """Shared implementation of PCA and truncated SVD (projection on top singular vectors).

    Both are computed with a thin SVD of the (optionally centred) training
    matrix and then truncated to ``n_components``. For 100 features this is
    exact and cheap; a refinement exercise is replacing it by power iteration
    with deflation, which only ever computes the components that are kept.
    """

    _param_names = ("n_components",)
    _state_names = ("mean_", "components_", "explained_variance_", "total_variance_")
    _center: bool = True
    _prefix: str = "comp"

    def __init__(self, n_components: int = 10) -> None:
        self.n_components = n_components
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None  # (n_components, n_features)
        self.explained_variance_: Optional[np.ndarray] = None
        self.total_variance_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "_SvdProjection":
        X = as_2d_float(X)
        if self.n_components > min(X.shape):
            raise ValueError(f"n_components={self.n_components} exceeds min{X.shape}")
        self.mean_ = X.mean(axis=0) if self._center else np.zeros(X.shape[1])
        _, singular_values, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        variances = singular_values**2 / max(len(X) - 1, 1)
        self.components_ = self._deterministic_signs(vt[: self.n_components])
        self.explained_variance_ = variances[: self.n_components]
        self.total_variance_ = np.asarray(variances.sum())
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = as_2d_float(X)
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Map component scores back to the original space (a rank-k reconstruction)."""
        return as_2d_float(Z) @ self.components_ + self.mean_

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        return self.explained_variance_ / float(self.total_variance_)

    def feature_names_out(self, input_names: Sequence[str]) -> list[str]:
        return [f"{self._prefix}{i}" for i in range(self.n_components)]

    @staticmethod
    def _deterministic_signs(components: np.ndarray) -> np.ndarray:
        """SVD signs are arbitrary; make the largest entry of each component positive."""
        rows = np.arange(len(components))
        signs = np.sign(components[rows, np.argmax(np.abs(components), axis=1)])
        signs[signs == 0] = 1.0
        return components * signs[:, None]


class PCA(_SvdProjection):
    """Truncated principal component analysis: SVD of the *mean-centred* data."""

    _center = True
    _prefix = "pc"


class TruncatedSVD(_SvdProjection):
    """Truncated SVD: like PCA but without centring (keeps non-negativity of the data intact)."""

    _center = False
    _prefix = "svd"


class NMF(Transformer):
    """
    This is arguably not a standard data science technique to extract features.
    It is a common technique to find a good and meaningful low-rank approximation to
    high-dimensional non-negative data, so it can act in a similar style as truncated
    PCA if the data is non-negative.

    Adding penalty terms and developing special algorithms has been part of my
    own research back in university times.

    This is not the point here, so we will use the most simple version,
    finding a pair of non-negative matrices (W,H) such that X ~ W @ H,
    with multiplicative update rules as proposed by
    Lee & Seung (2001)
    for the squared Frobenius error:

        H <- H * (W^T X) / (W^T W H)        W <- W * (X H^T) / (W H H^T)

    Here ``fit`` learns the *parts* ``H`` (rows = components, unit L2 norm). ``transform``
    keeps ``H`` fixed and iterates only the ``W`` update, so unseen samples are
    expressed in the learned parts; the returned ``W`` are the new features.

    Requires non-negative input.
    One can use ``Normaliser("minmax", clip=True)`` upstream to ensure this,
    but this approach is arguably most useful when the observed data
    is the result of a mixing process, superposing signals linearly, of
    truly non-negative parts.

    Args:
        n_components: Rank of the factorisation (number of output features),
        max_iter: Maximum number of full (H then W) update sweeps while fitting,
        tol: Stop once the relative error improves by less than ``tol`` per sweep,
        seed: Seed of the random initialisation,
        transform_iter: Number of W-updates used for each ``transform`` call.
    """

    _param_names = ("n_components", "max_iter", "tol", "seed", "transform_iter")
    _state_names = ("components_",)

    def __init__(
        self,
        n_components: int = 10,
        max_iter: int = 300,
        tol: float = 1e-5,
        seed: int = 0,
        transform_iter: int = 100,
    ) -> None:
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.transform_iter = transform_iter
        self.components_: Optional[np.ndarray] = None
        self.reconstruction_errors_: list[float] = []
        self.n_iter_: int = 0

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "NMF":
        W, H = self._random_init(X)
        self.reconstruction_errors_ = []
        for iteration in range(1, self.max_iter + 1):
            H = self._multiplicative_update(H, W.T @ X, (W.T @ W) @ H)
            W = self._multiplicative_update(W, X @ H.T, W @ (H @ H.T))
            self.reconstruction_errors_.append(self._relative_error(X, W, H))
            if self._has_converged():
                break
        self.n_iter_ = iteration
        self.components_ = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), config.EPS)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        H = self.components_
        XHt, HHt = X @ H.T, H @ H.T
        W = np.maximum(XHt, config.EPS)
        for _ in range(self.transform_iter):
            W = self._multiplicative_update(W, XHt, W @ HHt)
        return W

    def feature_names_out(self, input_names: Sequence[str]) -> list[str]:
        return [f"nmf{i}" for i in range(self.n_components)]

    def _random_init(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Uniform random factors scaled so that mean(W @ H) ~ mean(X)"""
        rng = np.random.default_rng(self.seed)
        scale = np.sqrt(max(X.mean(), config.EPS) / self.n_components)
        W = rng.uniform(0.0, 2.0 * scale, size=(X.shape[0], self.n_components)) + config.EPS
        H = rng.uniform(0.0, 2.0 * scale, size=(self.n_components, X.shape[1])) + config.EPS
        return W, H

    @staticmethod
    def _multiplicative_update(
        factor: np.ndarray, numerator: np.ndarray, denominator: np.ndarray
    ) -> np.ndarray:
        """One Lee-Seung step,
        non-negative factors stay non-negative by construction"""
        return factor * numerator / (denominator + config.EPS)

    @staticmethod
    def _relative_error(X: np.ndarray, W: np.ndarray, H: np.ndarray) -> float:
        return float(np.linalg.norm(X - W @ H) / max(np.linalg.norm(X), config.EPS))

    def _has_converged(self) -> bool:
        if len(self.reconstruction_errors_) < 2:
            return False
        previous, current = self.reconstruction_errors_[-2:]
        return (previous - current) < self.tol * max(previous, config.EPS)
