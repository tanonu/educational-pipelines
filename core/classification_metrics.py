from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class RocCurve:
    """True positive rate (y-axis) over false positive rate (x-axis)
    at decreasing score thresholds"""

    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray

    @property
    def auc(self) -> float:
        """Trapezoidal area under the curve"""
        # Each segment between two points on the ROC curve forms a trapezoid
        widths = np.diff(self.fpr)
        average_heights = (self.tpr[1:] + self.tpr[:-1]) / 2.0
        trapezoid_areas = widths * average_heights
        auc = float(np.sum(trapezoid_areas))
        return auc


def roc_curve(y_true: np.ndarray, scores: np.ndarray) -> RocCurve:
    """Compute the ROC curve with one point per unique score threshold"""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)

    total_positives = np.sum(y_true == 1)
    total_negatives = np.sum(y_true == 0)

    # Start at the origin (threshold = infinity, so nothing is predicted positive)
    fpr_list = [0.0]
    tpr_list = [0.0]
    threshold_list = [np.inf]

    # Sort unique score thresholds from highest to lowest
    unique_thresholds = np.sort(np.unique(scores))[::-1]

    # Evaluate true positive and false positive rates at each threshold
    for threshold in unique_thresholds:
        predicted_positive = scores >= threshold

        true_positives = np.sum(predicted_positive & (y_true == 1))
        false_positives = np.sum(predicted_positive & (y_true == 0))

        tpr_list.append(true_positives / total_positives)
        fpr_list.append(false_positives / total_negatives)
        threshold_list.append(threshold)

    return RocCurve(
        fpr=np.array(fpr_list),
        tpr=np.array(tpr_list),
        thresholds=np.array(threshold_list),
    )


def roc_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    return roc_curve(y_true, scores).auc


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """2x2 matrix,
            [[TN, FP],
             [FN, TP]],
    rows = truth,
    columns = prediction"""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    true_negatives = np.sum((y_true == 0) & (y_pred == 0))
    false_positives = np.sum((y_true == 0) & (y_pred == 1))
    false_negatives = np.sum((y_true == 1) & (y_pred == 0))
    true_positives = np.sum((y_true == 1) & (y_pred == 1))

    return np.array(
        [
            [true_negatives, false_positives],
            [false_negatives, true_positives],
        ]
    )


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


@dataclass(frozen=True, eq=False)
class ClassificationReport:
    """Statistics from the confusion matrix, plus the ROC-AUC"""

    confusion: np.ndarray
    auc: float
    threshold: float = 0.5

    @classmethod
    def from_scores(
        cls, y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5
    ) -> "ClassificationReport":
        """Build a report from predicted probabilities of the positive class."""
        y_pred = (np.asarray(proba) >= threshold).astype(int)
        return cls(confusion_matrix(y_true, y_pred), roc_auc_score(y_true, proba), threshold)

    @property
    def _cells(self) -> tuple[int, int, int, int]:
        tn, fp, fn, tp = self.confusion.ravel()
        return int(tn), int(fp), int(fn), int(tp)

    @property
    def n_samples(self) -> int:
        return int(self.confusion.sum())

    @property
    def accuracy(self) -> float:
        tn, fp, fn, tp = self._cells
        return _safe_divide(tn + tp, self.n_samples)

    @property
    def sensitivity(self) -> float:
        """Recall of the positive class: TP / (TP + FN)."""
        tn, fp, fn, tp = self._cells
        return _safe_divide(tp, tp + fn)

    @property
    def specificity(self) -> float:
        """Recall of the healthy class: TN / (TN + FP)."""
        tn, fp, fn, tp = self._cells
        return _safe_divide(tn, tn + fp)

    @property
    def precision(self) -> float:
        tn, fp, fn, tp = self._cells
        return _safe_divide(tp, tp + fp)

    @property
    def f1(self) -> float:
        return _safe_divide(
            2 * self.precision * self.sensitivity, self.precision + self.sensitivity
        )

    def as_row(self) -> dict[str, float]:
        return {
            "n": self.n_samples,
            "accuracy": self.accuracy,
            "sensitivity": self.sensitivity,
            "specificity": self.specificity,
            "precision": self.precision,
            "f1": self.f1,
            "auc": self.auc,
        }

    def explain(self) -> str:
        """Plain-language description of every number in this report."""
        tn, fp, fn, tp = self._cells
        return "\n".join(
            [
                "Confusion matrix summary:",
                f"    {tp} true positives, {tn} true negatives, ",
                f"    {fp} false alarms (healthy called positive), ",
                f"    {fn} misses (positive called healthy).",
                f"Accuracy {self.accuracy:.3f}:               share of all {self.n_samples} samples classified "
                "correctly (can look good on imbalanced data).",
                f"Sensitivity {self.sensitivity:.3f}:            share of truly positive samples that were detected.",
                f"Specificity {self.specificity:.3f}:            share of truly healthy samples correctly cleared.",
                f"Precision {self.precision:.3f}:              share of 'positive' calls that really are positive.",
                f"F1 {self.f1:.3f}:                     harmonic mean of precision and sensitivity.",
                f"ROC-AUC {self.auc:.3f}:                chance that a random positive scores higher than a random healthy sample",
                f"                              (0.5 = coin flip, 1.0 = perfect); independent of the {self.threshold} threshold.",
            ]
        )


def format_report_table(reports: dict[str, ClassificationReport]) -> str:
    """Render several reports, e.g. train / validation / test, as an aligned text table"""
    columns = ("n", "accuracy", "sensitivity", "specificity", "precision", "f1", "auc")
    lines = [f"{'split':<12}" + "".join(f"{c:>13}" for c in columns)]
    for name, report in reports.items():
        row = report.as_row()
        cells = f"{row['n']:>13d}" + "".join(f"{row[c]:>13.3f}" for c in columns[1:])
        lines.append(f"{name:<12}{cells}")
    return "\n".join(lines)
