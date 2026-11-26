"""Generate a synthetic two-class dataset and store it as a plain text file.

This is deliberately a small, throw-away helper: it only exists so that the
real pipeline (``ml_pipeline.py``) has something realistic to parse.

Data model
----------
* ``n_features`` non-negative float columns per sample (default 100).
* Only ``n_informative`` randomly chosen columns (default 10) carry class
  information. Together they form a 10-dimensional "informative subspace" in
  which the two classes differ geometrically:

  - the *positive* cloud is **shifted** along a random direction (mean shift),
  - and it is **wider** than the healthy cloud (larger spread -> a ball vs. a
    bigger ball), so a purely linear boundary is not optimal.

* Every informative column also gets additive measurement noise.
* All remaining columns are pure, skewed (gamma) noise.
* Columns live on very different scales, and ~1 % of all entries are missing
  so that the cleaning/imputing step has work to do.

File format (CSV-like, one sample per line)
-------------------------------------------
::

    # informative_features: 3,17,...        <- optional "# key: value" metadata
    label,f000,f001,...,f099                <- header
    healthy,12.40312,nan,0.51234,...        <- "nan" marks a missing value
    positive,...

Usage::

    python synthetic_data.py --out data/synthetic.txt --n-samples 3000 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CLASS_NAMES = ("healthy", "positive")
INFORMATIVE_OFFSET = 5.0  # keeps the latent Gaussian blob safely above zero


def make_dataset(
    n_samples: int = 3000,
    n_features: int = 100,
    n_informative: int = 10,
    positive_fraction: float = 0.4,
    mean_shift: float = 2.0,
    std_ratio: float = 1.8,
    noise_std: float = 0.5,
    missing_fraction: float = 0.01,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create ``(X, y, informative_idx)``; ``y`` holds 0 (healthy) / 1 (positive)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n_samples) < positive_fraction).astype(int)
    informative_idx = np.sort(rng.choice(n_features, n_informative, replace=False))

    X = _noise_columns(rng, n_samples, n_features)
    X[:, informative_idx] = _informative_block(
        rng, y, n_informative, mean_shift, std_ratio, noise_std
    )
    X *= _random_column_scales(rng, n_features)
    X[rng.random(X.shape) < missing_fraction] = np.nan
    return X, y, informative_idx


def _noise_columns(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """Skewed, non-negative noise with a different shape parameter per column."""
    shapes = rng.uniform(1.0, 4.0, size=d)
    return rng.gamma(shapes, 1.0, size=(n, d))


def _informative_block(
    rng: np.random.Generator,
    y: np.ndarray,
    n_informative: int,
    mean_shift: float,
    std_ratio: float,
    noise_std: float,
) -> np.ndarray:
    """Two overlapping Gaussian clouds: shifted mean and larger spread for positives."""
    signs = rng.choice([-1.0, 1.0], size=n_informative)
    direction = signs * (0.5 + rng.random(n_informative))
    direction /= np.linalg.norm(direction)

    latent = rng.standard_normal((len(y), n_informative))
    positives = y == 1
    latent[positives] *= std_ratio
    latent[positives] += mean_shift * direction
    latent += noise_std * rng.standard_normal(latent.shape)
    return np.clip(INFORMATIVE_OFFSET + latent, 0.0, None)


def _random_column_scales(rng: np.random.Generator, d: int) -> np.ndarray:
    """Log-uniform scales in [0.5, 50] so that normalisation is actually needed."""
    return np.exp(rng.uniform(np.log(0.5), np.log(50.0), size=d))


def write_dataset(
    path: Path, X: np.ndarray, y: np.ndarray, informative_idx: np.ndarray, seed: int
) -> None:
    """Write the dataset in the text format described in the module docstring."""
    header = "label," + ",".join(f"f{j:03d}" for j in range(X.shape[1]))
    lines = [
        f"# informative_features: {','.join(map(str, informative_idx))}",
        f"# generator_seed: {seed}",
        header,
    ]
    lines += [_format_row(label, row) for label, row in zip(y, X)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_row(label: int, row: np.ndarray) -> str:
    values = ("nan" if np.isnan(v) else f"{v:.5f}" for v in row)
    return CLASS_NAMES[label] + "," + ",".join(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/synthetic.txt"))
    parser.add_argument("--n-samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X, y, idx = make_dataset(n_samples=args.n_samples, seed=args.seed)
    write_dataset(args.out, X, y, idx, args.seed)
    print(f"wrote {len(y)} samples ({y.sum()} positive) to {args.out}")


if __name__ == "__main__":
    main()
