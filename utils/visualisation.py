"""visualisation.py module"""

from typing import Optional, Sequence

import numpy as np

import config.load_config
from core.classification_metrics import ClassificationReport, RocCurve
from core.data_container import Dataset
from core.feature_extraction import NMF, RocFeatureSelector, _SvdProjection
from core.training import TrainingHistory

config = config.load_config.config


class ResultVisualizer:
    """Draws diagnostic figures with one consistent, dark-themed, presentation-friendly look.

    * Every ``plot_*`` method returns the matplotlib ``Figure``.
    * Single-panel methods accept an optional ``ax`` so that panels can be
      combined freely; the composite methods (``plot_feature_space``,
      ``plot_dashboard``) do exactly that.
    * Colour language: dark green = healthy, light red = positive,
      golden orange = primary accent / validation / highlights,
      and shades of grey for secondary or structural elements
      (4th+ category, noise, inactive tracks, baselines).
    * The constructor applies a dark-mode serif matplotlib theme to the whole session.
      The preferred font is Newsreader (install it locally for the exact look);
      Georgia / Times New Roman / DejaVu Serif are used as fallbacks.
    """

    COLORS = {
        "bg": "#141517",  # very dark gray canvas
        "surface": "#1F2124",  # elevated dark gray: subtle fills, legend boxes, confusion cells
        "text": "#F2F2F0",  # crisp off-white primary text
        "muted": "#9A9EA6",  # mid-light gray: secondary labels, ticks, spines
        "grid": "#2B2E33",  # subtle gridlines
        "orange": "#F29F38",  # golden orange: primary accent, validation, emphasis
        "green": "#2D6A4F",  # dark green: healthy / baseline / with feature picking
        "green_text": "#5FAE8A",  # lighter tint of the green, ONLY for thin text/lines on the dark canvas
        "red": "#E87A7A",  # light red: positive / errors / signal
        "gray_light": "#C4C7CC",  # 4th+ category shade
        "gray_mid": "#767B85",  # 5th+ category shade
        "gray_dark": "#454952",  # inactive / noise / background gauge track
    }
    SPLIT_COLORS = {
        "train": COLORS["gray_light"],
        "validation": COLORS["orange"],
        "test": COLORS["red"],
    }
    RECIPE_LABELS = {"none": "all 100 raw columns", "pca": "PCA on all columns", "svd": "SVD on all columns",
                     "nmf": "NMF on all columns", "roc": "pick the best features", "roc+pca": "pick, then PCA",
                     "roc+nmf": "pick, then NMF"}  # fmt: skip

    def __init__(self, class_names: Sequence[str] = config.CLASS_NAMES) -> None:
        import matplotlib.pyplot as plt  # lazy: the core library needs only NumPy

        self._plt = plt
        self.class_names = tuple(class_names)
        self.class_colors = (self.COLORS["green"], self.COLORS["red"])
        self._apply_theme()

    def _apply_theme(self) -> None:
        c = self.COLORS
        self._plt.rcParams.update({
            "figure.dpi": 220, "figure.facecolor": c["bg"], "savefig.facecolor": c["bg"],
            "axes.facecolor": c["bg"],
            # Newsreader-like serif, with graceful fallbacks
            "font.family": "serif",
            "font.serif": ["Newsreader", "Georgia", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 10, "text.color": c["text"], "axes.labelcolor": c["text"],
            "axes.edgecolor": c["muted"], "axes.titlesize": 12, "axes.titleweight": "bold",
            "axes.titlecolor": c["text"],
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": True, "grid.color": c["grid"], "grid.alpha": 0.8,
            "xtick.color": c["muted"], "ytick.color": c["muted"],
            "legend.frameon": False, "legend.labelcolor": c["text"],
            "legend.facecolor": c["surface"], "legend.edgecolor": "none",
        })  # fmt: skip

    def _canvas(self, ax, figsize: tuple[float, float]):
        """Return ``(figure, axes)``: reuse ``ax`` if given, otherwise create a new figure."""
        if ax is not None:
            return ax.figure, ax
        fig, ax = self._plt.subplots(figsize=figsize)
        return fig, ax

    @staticmethod
    def _tidy_heatmap_axes(ax) -> None:
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    # ------------------------------------------------------------------ data
    def plot_data_overview(self, dataset: Dataset, n_rows: int = 70, seed: int = 0):
        """Heat-map of a random sample of rows (grouped by class) plus a class-balance donut."""
        from matplotlib.colors import LinearSegmentedColormap, ListedColormap
        from matplotlib.patches import Patch

        rng = np.random.default_rng(seed)
        rows = rng.choice(dataset.n_samples, min(n_rows, dataset.n_samples), replace=False)
        rows = rows[np.argsort(dataset.y[rows], kind="stable")]
        mean, std = np.nanmean(dataset.X, axis=0), np.nanstd(dataset.X, axis=0)
        z = (dataset.X[rows] - mean) / np.where(std > 0, std, 1.0)

        fig = self._plt.figure(figsize=(13, 5.4))
        grid = fig.add_gridspec(1, 3, width_ratios=[0.22, 8, 2.8], wspace=0.07)
        ax_strip, ax_heat, ax_info = (fig.add_subplot(grid[0, i]) for i in range(3))

        ax_strip.imshow(
            dataset.y[rows][:, None], cmap=ListedColormap(self.class_colors), aspect="auto"
        )
        # Monochrome dark gray -> off-white -> golden orange; missing values blend into the canvas
        cmap = LinearSegmentedColormap.from_list(
            "dark_orange_mono", ["#23262B", "#6C7078", "#E6E6E3", self.COLORS["orange"]]
        )
        cmap.set_bad(self.COLORS["bg"])
        ax_heat.imshow(
            np.ma.masked_invalid(z),
            cmap=cmap,
            vmin=-2.5,
            vmax=2.5,
            aspect="auto",
            interpolation="nearest",
        )
        ax_heat.set(xlabel=f"{dataset.n_features} measurements (one column each)", yticks=[])
        ax_strip.set(xticks=[], yticks=[], ylabel=f"{len(rows)} randomly chosen samples")
        for axis in (ax_strip, ax_heat):
            self._tidy_heatmap_axes(axis)

        counts = np.bincount(dataset.y, minlength=len(self.class_names))
        ax_info.pie(counts, colors=self.class_colors, startangle=90, counterclock=False,
                    wedgeprops={"width": 0.36, "edgecolor": self.COLORS["bg"]})  # fmt: skip
        ax_info.text(
            0,
            0.06,
            f"{dataset.n_samples:,}",
            ha="center",
            va="center",
            fontsize=22,
            weight="bold",
            color=self.COLORS["orange"],
        )
        ax_info.text(0, -0.2, "samples", ha="center", va="center")
        missing = 100 * np.isnan(dataset.X).mean()
        ax_info.set_title(
            f"{missing:.1f} % of all values are missing\n(the blank gaps)",
            fontsize=10,
            pad=14,
            color=self.COLORS["orange"],
        )
        handles = [
            Patch(color=c, label=f"{n}  ({k:,})")
            for c, n, k in zip(self.class_colors, self.class_names, counts)
        ]
        ax_info.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=1)
        fig.suptitle(
            "The raw data at a glance: bright orange = high for that column, dark = low, blank = missing",
            y=0.99,
            weight="bold",
        )
        return fig

    def plot_scale_effect(self, X_before: np.ndarray, X_after: np.ndarray):
        """Per-feature spread before vs. after normalisation (log axis on the left)."""
        from matplotlib.lines import Line2D

        fig, axes = self._plt.subplots(1, 2, figsize=(13, 3.9), sharex=True)
        index = np.arange(X_before.shape[1])
        views = ((axes[0], X_before, "log", "Before: every column lives on its own scale (log axis)"),
                 (axes[1], X_after, "linear", "After: all columns on the same footing"))  # fmt: skip
        for ax, X, scale, title in views:
            low, mid, high = np.percentile(X, [5, 50, 95], axis=0)
            if scale == "log":
                low = np.maximum(low, 1e-2)
            ax.vlines(index, low, high, color=self.COLORS["gray_mid"], lw=3, alpha=0.8)
            ax.scatter(index, mid, s=11, color=self.COLORS["orange"], zorder=3)
            ax.set(title=title, xlabel="feature index", yscale=scale)
        handles = [Line2D([0], [0], color=self.COLORS["gray_mid"], lw=3, alpha=0.8, label="middle 90 % of the values"),
                   Line2D([0], [0], marker="o", color=self.COLORS["orange"], lw=0, label="median")]  # fmt: skip
        fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
        fig.tight_layout()
        return fig

    # ----------------------------------------------------- feature extraction
    def plot_feature_auc(
        self, selector: RocFeatureSelector, informative: Optional[np.ndarray] = None, ax=None
    ):
        """Single-feature strength of every column, ranked; the kept columns sit left of the cut."""
        fig, ax = self._canvas(ax, (12, 4))
        auc = selector.auc_scores_
        strength = np.abs(auc - 0.5) + 0.5  # orientation-free AUC
        order = np.argsort(-strength, kind="mergesort")
        ranks = np.arange(len(order))
        if informative is not None:
            is_signal = np.isin(order, informative)
            colors = np.where(is_signal, self.COLORS["red"], self.COLORS["gray_mid"])
        else:
            colors = np.where(
                ranks < selector.n_features, self.COLORS["orange"], self.COLORS["gray_mid"]
            )
        ax.vlines(ranks, 0.5, strength[order], colors=list(colors), lw=2.2)
        ax.scatter(ranks, strength[order], c=list(colors), s=30, zorder=3)
        ax.axhline(0.5, color=self.COLORS["muted"], lw=0.8)
        ax.axvspan(-0.5, selector.n_features - 0.5, color=self.COLORS["orange"], alpha=0.10)
        ax.axvline(selector.n_features - 0.5, color=self.COLORS["orange"], ls="--", lw=1.6)
        ax.text(
            selector.n_features + 0.5,
            strength.max(),
            f"  ← the {selector.n_features} kept features",
            va="top",
            color=self.COLORS["orange"],
            weight="bold",
        )
        ax.set(xlabel="measurements, ranked from most to least useful", ylabel="single-feature AUC",
               title="Which measurements carry signal?  (0.5 = coin flip, 1.0 = perfect)")  # fmt: skip
        if informative is not None:
            ax.scatter(
                [], [], c=self.COLORS["red"], label="truly informative (known from the generator)"
            )
            ax.scatter([], [], c=self.COLORS["gray_mid"], label="pure noise")
            ax.legend(loc="center right")
        return fig

    def plot_explained_variance(self, projection: "_SvdProjection", ax=None):
        """Per-component and cumulative share of the variance kept by a PCA / SVD."""
        fig, ax = self._canvas(ax, (6, 4))
        ratio = projection.explained_variance_ratio_
        position = np.arange(1, len(ratio) + 1)
        ax.bar(position, ratio, color=self.COLORS["gray_mid"], label="each component")
        ax.plot(
            position,
            np.cumsum(ratio),
            "o-",
            color=self.COLORS["orange"],
            lw=2,
            label="running total",
        )
        ax.annotate(f"{np.cumsum(ratio)[-1]:.0%} kept", (position[-1], np.cumsum(ratio)[-1]),
                    textcoords="offset points", xytext=(-8, 8), ha="right", color=self.COLORS["orange"], weight="bold")  # fmt: skip
        ax.set(xlabel="component", ylabel="share of total variance", title="How much information survives?",
               xticks=position, ylim=(0, 1.05))  # fmt: skip
        ax.legend(loc="center right")
        return fig

    def plot_embedding(self, Z: np.ndarray, y: np.ndarray, title: str = "", ax=None):
        """Scatter plot of the first two extracted features, coloured by class."""
        fig, ax = self._canvas(ax, (5.5, 5))
        for label, name in enumerate(self.class_names):
            ax.scatter(Z[y == label, 0], Z[y == label, 1], s=14, alpha=0.7, color=self.class_colors[label],
                       edgecolors=self.COLORS["gray_light"], linewidths=0.3, label=name)  # fmt: skip
        ax.set(xlabel="new feature 1", ylabel="new feature 2", title=title)
        ax.legend(markerscale=2)
        return fig

    def plot_feature_space(self, projection: "_SvdProjection", Z: np.ndarray, y: np.ndarray):
        """Two panels: information kept per component, and the samples seen through component 1 and 2."""
        fig, axes = self._plt.subplots(
            1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.15]}
        )
        self.plot_explained_variance(projection, ax=axes[0])
        self.plot_embedding(
            Z, y, ax=axes[1], title="Training samples through the first two components"
        )
        fig.tight_layout()
        return fig

    def plot_component_loadings(
        self, components: np.ndarray, column_names: Sequence[str], row_prefix: str = "comp", ax=None
    ):
        """Heat-map: how much of each input column goes into each extracted feature."""
        from matplotlib.colors import LinearSegmentedColormap

        fig, ax = self._canvas(ax, (11, 3.6))
        limit = np.max(np.abs(components))
        # diverging: dark green (negative) -> canvas-like dark gray (zero) -> golden orange (positive)
        cmap = LinearSegmentedColormap.from_list(
            "green_orange_div",
            [
                self.COLORS["green_text"],
                self.COLORS["green"],
                self.COLORS["surface"],
                "#B9741F",
                self.COLORS["orange"],
            ],
        )
        image = ax.imshow(components, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        ax.set(yticks=range(len(components)), yticklabels=[f"{row_prefix}{i + 1}" for i in range(len(components))],
               xticks=range(len(column_names)), title="What is each new feature made of?")  # fmt: skip
        ax.set_xticklabels(column_names, rotation=90, fontsize=8)
        self._tidy_heatmap_axes(ax)
        cbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01, label="weight")
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(colors=self.COLORS["muted"])
        return fig

    def plot_nmf_convergence(self, nmf: NMF, ax=None):
        """Relative reconstruction error per multiplicative-update sweep."""
        fig, ax = self._canvas(ax, (5.5, 4))
        ax.plot(nmf.reconstruction_errors_, color=self.COLORS["orange"], lw=2)
        ax.set(xlabel="sweep", ylabel="relative error ||X - WH|| / ||X||", title="NMF convergence")
        return fig

    # ---------------------------------------------------------------- model
    def plot_network_architecture(
        self, n_inputs: int, hidden_sizes: Sequence[int], max_nodes: int = 8, ax=None
    ):
        """Schematic of the fully connected network (large layers are drawn truncated)."""
        fig, ax = self._canvas(ax, (11, 4.4))
        sizes = [n_inputs, *hidden_sizes, 1]
        captions = [f"Input\n{n_inputs} features"]
        captions += [f"Hidden layer {i + 1}\n{n} neurons" for i, n in enumerate(hidden_sizes)]
        captions += ["Output\nP(positive)"]
        colors = (
            [self.COLORS["gray_light"]]
            + [self.COLORS["orange"]] * len(hidden_sizes)
            + [self.COLORS["red"]]
        )
        xs = np.linspace(0.08, 0.92, len(sizes))
        layers = []
        for x, size in zip(xs, sizes):
            shown = min(size, max_nodes)
            layers.append(
                np.column_stack(
                    [
                        np.full(shown, x),
                        np.linspace(0.5 + 0.052 * (shown - 1), 0.5 - 0.052 * (shown - 1), shown),
                    ]
                )
            )
        for left, right in zip(layers[:-1], layers[1:]):
            for a in left:
                for b in right:
                    ax.plot(
                        [a[0], b[0]],
                        [a[1], b[1]],
                        color=self.COLORS["gray_dark"],
                        alpha=0.6,
                        lw=0.6,
                        zorder=1,
                    )
        for points, color, caption, size in zip(layers, colors, captions, sizes):
            ax.scatter(
                points[:, 0],
                points[:, 1],
                s=330,
                color=color,
                edgecolors=self.COLORS["bg"],
                linewidths=1.5,
                zorder=3,
            )
            ax.text(points[0, 0], 0.95, caption, ha="center", va="bottom", weight="bold")
            if size > len(points):
                ax.text(
                    points[0, 0],
                    0.5 - 0.052 * len(points) - 0.02,
                    f"+ {size - len(points)} more",
                    ha="center",
                    va="top",
                    fontsize=9,
                    color=self.COLORS["muted"],
                )
        for x, label in zip((xs[:-1] + xs[1:]) / 2, ["ReLU"] * len(hidden_sizes) + ["sigmoid"]):
            ax.text(x, 0.08, label, ha="center", color=self.COLORS["muted"], style="italic")
        ax.set(xlim=(0, 1), ylim=(0.02, 1.12), title="")
        ax.axis("off")
        return fig

    def plot_training_history(self, history: TrainingHistory):
        """Loss and accuracy per epoch for training vs. validation data, with the best epoch marked."""
        fig, axes = self._plt.subplots(1, 2, figsize=(12, 4.2))
        panels = (
            ("loss", "Error (loss) - lower is better"),
            ("accuracy", "Accuracy - higher is better"),
        )
        epochs = np.arange(1, history.n_epochs + 1)
        for ax, (key, title) in zip(axes, panels):
            train = np.asarray(getattr(history, f"train_{key}"))
            val = np.asarray(getattr(history, f"val_{key}"))
            ax.fill_between(
                epochs,
                train,
                val,
                color=self.COLORS["orange"],
                alpha=0.15,
                label="gap = memorising",
            )
            ax.plot(epochs, train, color=self.COLORS["gray_light"], lw=2.2, label="training data")
            ax.plot(
                epochs,
                val,
                color=self.COLORS["orange"],
                lw=2.2,
                label="validation data (never learned from)",
            )
            if history.best_epoch >= 0:
                best = history.best_epoch
                ax.scatter(
                    [best + 1],
                    [val[best]],
                    s=130,
                    marker="*",
                    color=self.COLORS["text"],
                    zorder=4,
                    label=f"best model (epoch {best + 1})",
                )
            ax.set(xlabel="epoch (one full pass over the training data)", title=title)
            ax.legend()
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------ evaluation
    def plot_roc_curves(
        self,
        curves: dict[str, RocCurve],
        title: str = "ROC curve - closer to the top-left is better",
        ax=None,
    ):
        """One ROC curve per named split (e.g. train / validation / test); the last one is shaded."""
        fig, ax = self._canvas(ax, (5.2, 5))
        last = list(curves)[-1]
        for name, curve in curves.items():
            color = self.SPLIT_COLORS.get(name, self.COLORS["gray_mid"])
            if name == last:
                ax.fill_between(curve.fpr, curve.tpr, alpha=0.12, color=color)
            ax.plot(
                curve.fpr, curve.tpr, lw=2.2, color=color, label=f"{name}  (AUC {curve.auc:.3f})"
            )
        ax.plot([0, 1], [0, 1], ls=":", color=self.COLORS["muted"], label="pure guessing")
        ax.set(xlabel="false alarms (healthy flagged positive)", ylabel="detected (positives found)",
               title=title, xlim=(0, 1), ylim=(0, 1.02))  # fmt: skip
        ax.legend(loc="lower right")
        return fig

    def plot_score_distributions(
        self, y_true: np.ndarray, proba: np.ndarray, title: str = "", ax=None
    ):
        """How sure is the model? Predicted probabilities, split by what the sample truly is."""
        fig, ax = self._canvas(ax, (6.5, 4.2))
        bins = np.linspace(0, 1, 26)
        for label, name in enumerate(self.class_names):
            color = self.class_colors[label]
            ax.hist(proba[y_true == label], bins=bins, color=color, edgecolor=color, alpha=0.7, lw=1.4,
                    histtype="stepfilled", label=f"truly {name}")  # fmt: skip
        ax.axvline(0.5, color=self.COLORS["muted"], ls="--", lw=1.2)
        ax.text(
            0.02,
            1.02,
            "← model says healthy",
            transform=ax.transAxes,
            color=self.COLORS["green_text"],
            weight="bold",
            va="bottom",
        )
        ax.text(
            0.98,
            1.02,
            "model says positive →",
            transform=ax.transAxes,
            color=self.COLORS["red"],
            weight="bold",
            va="bottom",
            ha="right",
        )
        ax.set(
            xlabel="model's predicted probability of 'positive'",
            ylabel="number of samples",
            yticks=[],
            xlim=(0, 1),
        )
        ax.set_title(title, pad=22)
        ax.legend(loc="upper center", frameon=True, framealpha=0.92, edgecolor="none")
        return fig

    def plot_confusion_matrix(self, report: ClassificationReport, title: str = "", ax=None):
        """The four possible outcomes in plain language, with counts and shares."""
        from matplotlib.patches import Rectangle

        fig, ax = self._canvas(ax, (4.8, 4.4))
        tn, fp, fn, tp = report.confusion.ravel()
        totals = report.confusion.sum(axis=1)
        text, dark = self.COLORS["text"], self.COLORS["bg"]
        cells = [(0, 0, tn, "correctly cleared", self.class_colors[0], text),
                 (0, 1, fp, "false alarm", self.COLORS["surface"], text),
                 (1, 0, fn, "missed case", self.COLORS["surface"], text),
                 (1, 1, tp, "correctly detected", self.class_colors[1], dark)]  # fmt: skip
        for row, col, count, label, face, ink in cells:
            ax.add_patch(
                Rectangle((col, row), 1, 1, facecolor=face, edgecolor=self.COLORS["bg"], lw=4)
            )
            ax.text(
                col + 0.5,
                row + 0.40,
                f"{count}",
                ha="center",
                va="center",
                fontsize=24,
                weight="bold",
                color=ink,
            )
            ax.text(col + 0.5, row + 0.68, f"{label}\n{count / max(totals[row], 1):.0%} of {self.class_names[row]}",
                    ha="center", va="center", fontsize=8.5, color=ink)  # fmt: skip
        ax.set(xlim=(0, 2), ylim=(2, 0), xticks=[0.5, 1.5], yticks=[0.5, 1.5],
               xticklabels=[f"called {n}" for n in self.class_names], yticklabels=[f"truly {n}" for n in self.class_names],
               title=title)  # fmt: skip
        ax.tick_params(length=0)
        self._tidy_heatmap_axes(ax)
        return fig

    def plot_split_comparison(self, reports: dict[str, ClassificationReport], ax=None):
        """Grouped bars: do the scores on unseen data match the scores on the training data?"""
        fig, ax = self._canvas(ax, (11, 4.2))
        metrics = ("accuracy", "sensitivity", "specificity", "precision", "auc")
        width = 0.8 / len(reports)
        for i, (name, report) in enumerate(reports.items()):
            values = [report.as_row()[m] for m in metrics]
            positions = np.arange(len(metrics)) + (i - (len(reports) - 1) / 2) * width
            bars = ax.bar(
                positions,
                values,
                width * 0.92,
                color=self.SPLIT_COLORS.get(name, self.COLORS["gray_mid"]),
                label=name,
            )
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.01,
                    f"{value:.2f}",
                    ha="center",
                    fontsize=8,
                )
        ax.set(xticks=range(len(metrics)), xticklabels=["accuracy", "sensitivity\n(positives found)", "specificity\n(healthy cleared)",
                                                        "precision\n(alarms that were right)", "ROC-AUC"],
               ylim=(0, 1.18), ylabel="score (1.0 = perfect)", title="Does the model hold up on data it has never seen?")  # fmt: skip
        ax.legend(ncol=len(reports), loc="upper right")
        return fig

    def _draw_gauge(
        self, ax, value: float, title: str, subtitle: str, color: str, percent: bool = True
    ) -> None:
        ax.pie([value, 1 - value], colors=[color, self.COLORS["gray_dark"]], startangle=90, counterclock=False,
               wedgeprops={"width": 0.28, "edgecolor": self.COLORS["bg"]})  # fmt: skip
        ax.text(
            0,
            0,
            f"{value:.0%}" if percent else f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=27,
            weight="bold",
            color=self.COLORS["text"],
        )
        ax.text(0, -1.3, subtitle, ha="center", va="top", fontsize=9.5, color=self.COLORS["muted"])
        ax.set_title(title, fontsize=13, pad=4)
        ax.set_aspect("equal")

    def plot_dashboard(self, reports: dict[str, ClassificationReport], curves: dict[str, RocCurve],
                       y_test: np.ndarray, proba_test: np.ndarray, title: str = "Report card - results on the untouched test set"):  # fmt: skip
        """One-figure summary: four headline gauges, the four outcomes, ROC curves and score histogram."""
        test = reports["test"]
        fig = self._plt.figure(figsize=(14, 9.4))
        outer = fig.add_gridspec(
            2, 1, height_ratios=[1, 1.75], hspace=0.32, top=0.89, bottom=0.07, left=0.05, right=0.97
        )
        top = outer[0].subgridspec(1, 4, wspace=0.12)
        bottom = outer[1].subgridspec(1, 3, width_ratios=[1.15, 1, 1.55], wspace=0.3)
        gauges = [("Accuracy", test.accuracy, "of all cases judged correctly", self.COLORS["gray_light"], True),
                  ("Sensitivity", test.sensitivity, "of positive cases found", self.class_colors[1], True),
                  ("Specificity", test.specificity, "of healthy cases cleared", self.class_colors[0], True),
                  ("ROC-AUC", test.auc, "ranking quality (1.0 = perfect)", self.COLORS["orange"], False)]  # fmt: skip
        for column, (name, value, subtitle, color, percent) in enumerate(gauges):
            self._draw_gauge(fig.add_subplot(top[0, column]), value, name, subtitle, color, percent)
        self.plot_confusion_matrix(
            test, ax=fig.add_subplot(bottom[0, 0]), title="The four possible outcomes"
        )
        self.plot_roc_curves(curves, title="ROC curve", ax=fig.add_subplot(bottom[0, 1]))
        self.plot_score_distributions(
            y_test, proba_test, ax=fig.add_subplot(bottom[0, 2]), title="How sure is the model?"
        )
        fig.suptitle(title, fontsize=17, weight="bold", y=0.975)
        return fig

    def plot_extractor_comparison(self, scores: dict[str, float], ax=None):
        """Horizontal bars: validation AUC per preprocessing recipe; recipes with feature picking in green."""
        from matplotlib.patches import Patch

        fig, ax = self._canvas(ax, (9.5, 4.2))
        names = sorted(scores, key=scores.get)
        values = [scores[n] for n in names]
        colors = [self.COLORS["green"] if "roc" in n else self.COLORS["gray_mid"] for n in names]
        ax.barh([self.RECIPE_LABELS.get(n, n) for n in names], values, color=colors, height=0.62)
        for position, value in enumerate(values):
            is_best = position == len(values) - 1
            ax.text(value + 0.004, position, f"{value:.3f}" + ("  ★ best" if is_best else ""),
                    va="center", weight="bold", color=self.COLORS["orange"] if is_best else self.COLORS["text"])  # fmt: skip
        ax.set(xlim=(0.5, max(values) + 0.09), xlabel="validation ROC-AUC  (0.5 = guessing, 1.0 = perfect)",
               title="Same network, different preprocessing recipes")  # fmt: skip
        ax.grid(axis="y", visible=False)
        ax.legend(handles=[Patch(color=self.COLORS["green"], label="with feature picking"),
                           Patch(color=self.COLORS["gray_mid"], label="without feature picking")], loc="lower right")  # fmt: skip
        return fig
