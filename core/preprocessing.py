"""Preprocessing module. Provides the backbone of preprocessing steps (Transformer, Pipeline),
as well as Imputer and Normaliser as special children."""

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

import config.load_config

config = config.load_config.config


def as_2d_float(X) -> np.ndarray:
    """Convert X to a 2-D float array"""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"Expected a 2-D array, got shape {X.shape}")
    return X


class Transformer(ABC):
    """Base class for every preprocessor children"""

    _param_names: tuple[str, ...] = ()
    _state_names: tuple[str, ...] = ()

    _registry: dict[str, type["Transformer"]] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        Transformer._registry[cls.__name__] = cls

    @abstractmethod
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "Transformer":
        """Learn transformer parameters from training data, return self"""

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply learned parameters to array X"""

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def save(self, path: str | Path) -> Path:
        """Save constructor parameters and learned arrays to a .npz file"""
        path = Path(path).with_suffix(".npz")
        params = {name: getattr(self, name) for name in self._param_names}
        state = {name: np.asarray(getattr(self, name)) for name in self._state_names}
        np.savez(path, __params__=json.dumps(params), **state)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Transformer":
        """Re-create a fitted transformer from a .npz file"""
        with np.load(Path(path).with_suffix(".npz"), allow_pickle=False) as archive:
            params = json.loads(str(archive["__params__"]))
            instance = cls(**params)
            for name in instance._state_names:
                setattr(instance, name, np.asarray(archive[name]))
        return instance


class Pipeline:
    """An ordered chain of named Transformer steps."""

    MANIFEST_NAME = "pipeline.json"

    def __init__(self, steps: Sequence[tuple[str, Transformer]]) -> None:
        self.steps: list[tuple[str, Transformer]] = list(steps)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "Pipeline":
        self.fit_transform(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        for _, step in self.steps:
            X = step.transform(X)
        return X

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        for _, step in self.steps:
            X = step.fit_transform(X, y)
        return X

    def save(self, directory: str | Path) -> None:
        """Save each step as a .npz file along with a JSON manifest"""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        manifest = []

        for index, (name, step) in enumerate(self.steps):
            filename = f"{index:02d}_{name}.npz"
            step.save(directory / filename)
            manifest.append({"name": name, "class": type(step).__name__, "file": filename})

        manifest_path = directory / self.MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "Pipeline":
        """Re-create a fitted pipeline from a saved directory."""
        directory = Path(directory)
        manifest_path = directory / cls.MANIFEST_NAME
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        steps = []
        for entry in manifest:
            transformer_cls = Transformer._registry[entry["class"]]
            step = transformer_cls.load(directory / entry["file"])
            steps.append((entry["name"], step))

        return cls(steps)


class Imputer(Transformer):
    """Replaces missing entries with a column median or mean"""

    _param_names = ("strategy",)
    _state_names = ("fill_values_",)

    def __init__(self, strategy: str = "median") -> None:
        self.strategy = strategy
        self.fill_values_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "Imputer":
        X = self._replace_inf_with_nan(as_2d_float(X))
        if self.strategy == "median":
            statistic = np.nanmedian(X, axis=0)
        else:
            statistic = np.nanmean(X, axis=0)

        # Fallback to 0.0 if an entire column is NaN
        self.fill_values_ = np.where(np.isnan(statistic), 0.0, statistic)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        # Left out for readability:
        # This and other transform() methods could check if the object has been fitted yet,
        # and if the returned X in the next line is of the expected dimension
        X = self._replace_inf_with_nan(as_2d_float(X))
        return np.where(np.isnan(X), self.fill_values_, X)

    @staticmethod
    def _replace_inf_with_nan(X: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(X), X, np.nan)


class Normaliser(Transformer):
    """Scales each feature using (x - offset) / scale learned on training data."""

    _param_names = ("method", "clip")
    _state_names = ("offset_", "scale_")

    def __init__(self, method: str = "mean_std_standard", clip: bool = False) -> None:
        self.method = method
        self.clip = clip
        self.offset_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "Normaliser":
        X = as_2d_float(X)
        if self.method == "standard":
            self.offset_ = X.mean(axis=0)
            spread = X.std(axis=0)
        else:
            self.offset_ = X.min(axis=0)
            spread = X.max(axis=0) - self.offset_

        # Avoid division by zero for constant columns
        self.scale_ = np.where(spread > config.EPS, spread, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = as_2d_float(X)
        scaled = (X - self.offset_) / self.scale_
        if self.clip and self.method == "minimax":
            return np.clip(scaled, 0.0, 1.0)
        return scaled

    def inspect_coefficients(self) -> dict[str, np.ndarray]:
        return {"offset": self.offset_.copy(), "scale": self.scale_.copy()}
