"""Data Container Module. This module provides a simple data class, and thus a format for in-memory handling,
as well as small inspection utility functions for any such objects.
"""

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

import config.load_config

config = config.load_config.config


@dataclass(frozen=True)
class Dataset:
    """Immutable bundle of a feature matrix, integer labels and descriptive names.

    Attributes:
        X: Feature matrix of shape (n_samples, n_features); may contain NaN,
        y: Integer labels of shape (n_samples,); index into ``class_names``,
        feature_names: One name per column of X,
        class_names: Human readable class names (index 0 = negative class),
        metadata: Free-form key-value-pairs found in the source file.
    """

    X: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...] = tuple(config.CLASS_NAMES)
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    def __len__(self) -> int:
        return self.n_samples

    def subset(self, indices: np.ndarray) -> "Dataset":
        return replace(self, X=self.X[indices], y=self.y[indices])

    def class_counts(self) -> dict[str, int]:
        """Number of samples per class name"""
        counts = np.bincount(self.y, minlength=len(self.class_names))
        return dict(zip(self.class_names, counts.tolist()))

    def known_informative_indices(self) -> Optional[np.ndarray]:
        """Ground-truth informative columns, if the generator stored them"""
        raw = self.metadata.get("informative_features")
        return np.array([int(v) for v in raw.split(",")]) if raw else None
