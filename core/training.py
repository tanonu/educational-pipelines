"""training.py module"""

from dataclasses import dataclass, field
from typing import Iterator, NamedTuple, Optional

import numpy as np

from core.classification_metrics import roc_auc_score
from core.neural_network import OPTIMIZERS, BinaryCrossEntropyWithLogits, FeedForwardNetwork


@dataclass(frozen=True)
class TrainingConfig:
    """Hyper-parameters of the training loop."""

    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 1e-3
    optimizer: str = "adam"
    patience: int = 15  # epochs without validation improvement; 0 disables early stopping
    seed: int = 0
    log_every: int = 10


class EpochMetrics(NamedTuple):
    loss: float
    accuracy: float
    auc: float


@dataclass
class TrainingHistory:
    """Per-epoch metrics for the training and the validation set."""

    train_loss: list[float] = field(default_factory=list)
    train_accuracy: list[float] = field(default_factory=list)
    train_auc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_accuracy: list[float] = field(default_factory=list)
    val_auc: list[float] = field(default_factory=list)
    best_epoch: int = -1

    @property
    def n_epochs(self) -> int:
        return len(self.train_loss)

    def record(self, prefix: str, metrics: EpochMetrics) -> None:
        """Append ``metrics`` to the ``train_*`` or ``val_*`` series."""
        for name in EpochMetrics._fields:
            getattr(self, f"{prefix}_{name}").append(getattr(metrics, name))


class EarlyStopping:
    """Remembers the best weights and signals when validation loss stops improving."""

    def __init__(self, patience: int, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = np.inf
        self.best_epoch = -1
        self._best_weights: Optional[list[np.ndarray]] = None
        self._bad_epochs = 0

    def update(self, epoch: int, val_loss: float, network: FeedForwardNetwork) -> bool:
        """Register an epoch; return True if training should stop now."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss, self.best_epoch = val_loss, epoch
            self._best_weights = network.get_weights()
            self._bad_epochs = 0
        else:
            self._bad_epochs += 1
        return self.patience > 0 and self._bad_epochs >= self.patience

    def restore_best(self, network: FeedForwardNetwork) -> None:
        if self._best_weights is not None:
            network.set_weights(self._best_weights)


class Trainer:
    """Mini-batch training loop with validation monitoring and early stopping."""

    def __init__(
        self, network: FeedForwardNetwork, config: TrainingConfig = TrainingConfig()
    ) -> None:
        self.network = network
        self.config = config
        self.loss_fn = BinaryCrossEntropyWithLogits()
        self.optimizer = OPTIMIZERS[config.optimizer](network.parameters(), config.learning_rate)
        self._rng = np.random.default_rng(config.seed)

    def fit(
        self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
    ) -> TrainingHistory:
        """Train and return the history; the best-validation weights are restored at the end."""
        history = TrainingHistory()
        stopper = EarlyStopping(self.config.patience)
        for epoch in range(self.config.epochs):
            self._run_epoch(X_train, y_train)
            history.record("train", self.evaluate(X_train, y_train))
            history.record("val", self.evaluate(X_val, y_val))
            self._log_progress(epoch, history)
            if stopper.update(epoch, history.val_loss[-1], self.network):
                break
        stopper.restore_best(self.network)
        history.best_epoch = stopper.best_epoch
        return history

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> EpochMetrics:
        """Loss, accuracy and ROC-AUC of the current network on ``(X, y)``."""
        logits = self.network.forward(X)
        return EpochMetrics(
            loss=self.loss_fn.forward(logits, y),
            accuracy=float(np.mean((logits >= 0) == (y == 1))),
            auc=roc_auc_score(y, logits),
        )

    def _run_epoch(self, X: np.ndarray, y: np.ndarray) -> None:
        for batch in self._minibatches(len(X)):
            self._train_step(X[batch], y[batch])

    def _minibatches(self, n_samples: int) -> Iterator[np.ndarray]:
        order = self._rng.permutation(n_samples)
        for start in range(0, n_samples, self.config.batch_size):
            yield order[start : start + self.config.batch_size]

    def _train_step(self, X_batch: np.ndarray, y_batch: np.ndarray) -> None:
        logits = self.network.forward(X_batch)
        self.loss_fn.forward(logits, y_batch)
        self.network.backward(self.loss_fn.backward())
        self.optimizer.step()

    def _log_progress(self, epoch: int, history: TrainingHistory) -> None:
        pass
