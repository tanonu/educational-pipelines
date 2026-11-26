"""main.py module

Orchestrates the pipeline blocks from before,
running the synthetic test example."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

import matplotlib
import numpy as np

from core.classification_metrics import (
    ClassificationReport,
    format_report_table,
    roc_curve,
)
from core.data_container import Dataset
from core.data_parser import DatasetParser
from core.data_splitter import DataSplitter
from core.feature_extraction import NMF, PCA, RocFeatureSelector, TruncatedSVD
from core.neural_network import FeedForwardNetwork
from core.preprocessing import Imputer, Normaliser, Pipeline, Transformer
from core.training import Trainer, TrainingConfig
from utils.visualisation import ResultVisualizer

EXTRACTORS = ("none", "roc", "pca", "svd", "nmf", "roc+pca", "roc+nmf")


def build_preprocessing_pipeline(
    extractor: str = "roc+pca", n_select: int = 20, n_components: int = 10, seed: int = 0
) -> Pipeline:
    """Assemble impute -> normalise -> (optional) feature extraction.

    Args:
        extractor: One of `EXTRACTORS`; "roc+pca" first keeps the
            n_select best single-feature classifiers and then runs PCA on them.
        n_select: Columns kept by the ROC selector.
        n_components: Output size of PCA / SVD / NMF.
        seed: Seed for NMF's random initialisation.
    """
    if extractor not in EXTRACTORS:
        raise ValueError(f"extractor must be one of {EXTRACTORS}")
    # NMF needs non-negative input; SVD is only distinct from PCA on un-centred data.
    # (After z-scoring the training mean is 0, so SVD would reproduce PCA exactly)
    keep_non_negative = "nmf" in extractor or "svd" in extractor
    normaliser = Normaliser("minmax", clip=True) if keep_non_negative else Normaliser("standard")
    steps: list[tuple[str, Transformer]] = [
        ("imputer", Imputer("median")),
        ("normaliser", normaliser),
    ]
    if "roc" in extractor:
        steps.append(("roc", RocFeatureSelector(n_select)))
    if "pca" in extractor:
        steps.append(("pca", PCA(n_components)))
    if "svd" in extractor:
        steps.append(("svd", TruncatedSVD(n_components)))
    if "nmf" in extractor:
        steps.append(("nmf", NMF(n_components, seed=seed)))
    return Pipeline(steps)


def _report_feature_recovery(pipeline: Pipeline, dataset: Dataset) -> None:
    """Print how many truly informative columns the ROC selector found"""
    truth = dataset.known_informative_indices()
    steps_by_name = dict(pipeline.steps)
    if "roc" not in steps_by_name or truth is None:
        return
    selected = steps_by_name["roc"].selected_indices_
    hits = np.intersect1d(selected, truth)
    print(
        f"ROC selector kept {len(selected)} columns, {len(hits)} of the {len(truth)} truly informative ones."
    )


def _save_figures(viz, figures_dir, pipeline, history, curves, val_data, dataset):
    """Write the standard figure set as PNG files"""
    steps = dict(pipeline.steps)

    figures = {
        "training_history": viz.plot_training_history(history),
        "roc_curves": viz.plot_roc_curves(curves),
        "val_scores": viz.plot_score_distributions(*val_data, title="validation set"),
    }
    if "roc" in steps:
        figures["feature_auc"] = viz.plot_feature_auc(
            steps["roc"], dataset.known_informative_indices()
        )
    for name in ("pca", "svd"):
        if name in steps:
            figures["explained_variance"] = viz.plot_explained_variance(steps[name])
    if "nmf" in steps:
        figures["nmf_convergence"] = viz.plot_nmf_convergence(steps["nmf"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(figures_dir / f"{name}.png", dpi=120, bbox_inches="tight")


def run_demo(
    data_path: Path,
    extractor: str = "roc+pca",
    n_select: int = 20,
    n_components: int = 10,
    epochs: int = 100,
    seed: int = 0,
    artifacts_dir: Path = Path("artifacts"),
    figures_dir: Optional[Path] = None,
) -> dict[str, ClassificationReport]:
    """Run the complete workflow once; this is what the notebook will condense later.

    Steps: parse -> split -> fit preprocessing on TRAIN only -> train network ->
    persist preprocessing -> reload it -> evaluate train / validation / test.
    """
    dataset = DatasetParser().parse(data_path)
    split = DataSplitter(validation_fraction=0.2, test_fraction=0.2, seed=seed).split(dataset)
    print(f"sizes: {split.sizes()} | class counts (train): {split.train.class_counts()}")

    pipeline = build_preprocessing_pipeline(extractor, n_select, n_components, seed)
    X_train = pipeline.fit_transform(split.train.X, split.train.y)  # coefficients learned here only
    X_val = pipeline.transform(split.validation.X)
    _report_feature_recovery(pipeline, dataset)

    network = FeedForwardNetwork(n_inputs=X_train.shape[1], hidden_sizes=(32, 16), seed=seed)
    trainer = Trainer(network, TrainingConfig(epochs=epochs, seed=seed))
    history = trainer.fit(X_train, split.train.y, X_val, split.validation.y)
    print(f"trained {history.n_epochs} epochs; best validation epoch: {history.best_epoch}")

    pipeline.save(artifacts_dir / "preprocessing")
    network.save(artifacts_dir / "network")
    stored_pipeline = Pipeline.load(
        artifacts_dir / "preprocessing"
    )  # proves the stored coefficients work
    X_test = stored_pipeline.transform(split.test.X)

    inputs = {
        "train": (X_train, split.train.y),
        "validation": (X_val, split.validation.y),
        "test": (X_test, split.test.y),
    }
    probabilities = {name: network.predict_proba(X) for name, (X, _) in inputs.items()}
    reports = {
        name: ClassificationReport.from_scores(y, probabilities[name])
        for name, (_, y) in inputs.items()
    }
    print("\n" + format_report_table(reports))
    print("\nTest-set explanation:\n" + reports["test"].explain())

    if figures_dir is not None:
        curves = {name: roc_curve(y, probabilities[name]) for name, (_, y) in inputs.items()}
        viz = ResultVisualizer(dataset.class_names)
        _save_figures(
            viz,
            figures_dir,
            pipeline,
            history,
            curves,
            (split.validation.y, probabilities["validation"]),
            dataset,
        )
    return reports


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run the educational ML pipeline end to end.")
    parser.add_argument("--data", type=Path, default=Path("data/synthetic.txt"))
    parser.add_argument("--extractor", choices=EXTRACTORS, default="roc+pca")
    parser.add_argument("--n-select", type=int, default=20)
    parser.add_argument("--n-components", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--figures-dir", type=Path, default=None, help="save PNG figures here")
    args = parser.parse_args(argv)
    if args.figures_dir is not None:
        matplotlib.use("Agg")

    run_demo(
        args.data,
        args.extractor,
        args.n_select,
        args.n_components,
        args.epochs,
        args.seed,
        args.artifacts_dir,
        args.figures_dir,
    )


if __name__ == "__main__":
    main()
