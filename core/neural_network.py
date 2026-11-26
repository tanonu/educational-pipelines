"""neural_network.py module"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function,
    when overflow is no risk one could use
    1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))"""
    z = np.asarray(z, dtype=float)
    positive_branch = 1.0 / (1.0 + np.exp(-np.abs(z)))
    negative_branch = np.exp(z) / (1.0 + np.exp(z))
    return np.where(z >= 0, positive_branch, negative_branch)


@dataclass
class Parameter:
    """A trainable array together with the gradient of the loss with respect to it"""

    value: np.ndarray
    grad: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.grad = np.zeros_like(self.value)


class Layer(ABC):
    """A differentiable building block: forward caches what backward needs"""

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute the layer output for a batch x"""

    @abstractmethod
    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """Given dLoss/dOutput return dLoss/dInput (and store parameter gradients)"""

    def parameters(self) -> list[Parameter]:
        return []


class DenseLayer(Layer):
    """Fully connected layer y = x @ W + b with optional L2 weight decay

    Args:
        n_in, n_out: Input / output width,
        rng: Random generator used for the weight initialisation,
        init_gain: Weights ~ N(0, gain / n_in); 2.0 = He init (ReLU), 1.0 = LeCun (tanh/linear),
        l2: Weight-decay strength; adds ``l2 * W`` to the weight gradient.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        rng: np.random.Generator,
        init_gain: float = 2.0,
        l2: float = 0.0,
    ) -> None:
        self.weights = Parameter(rng.standard_normal((n_in, n_out)) * np.sqrt(init_gain / n_in))
        self.bias = Parameter(np.zeros(n_out))
        self.l2 = l2
        self._input: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input = x
        return x @ self.weights.value + self.bias.value

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        self.weights.grad = self._input.T @ grad_out + self.l2 * self.weights.value
        self.bias.grad = grad_out.sum(axis=0)
        return grad_out @ self.weights.value.T

    def parameters(self) -> list[Parameter]:
        return [self.weights, self.bias]


class ReLU(Layer):
    """Rectified linear unit max(0, x)"""

    init_gain = 2.0

    def __init__(self) -> None:
        self._mask: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        return grad_out * self._mask


class Tanh(Layer):
    """Hyperbolic tangent activation"""

    init_gain = 1.0

    def __init__(self) -> None:
        self._output: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._output = np.tanh(x)
        return self._output

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        return grad_out * (1.0 - self._output**2)


ACTIVATIONS = {"relu": ReLU, "tanh": Tanh}


class BinaryCrossEntropyWithLogits:
    """Mean binary cross-entropy computed from logits,

    loss = mean( max(z, 0) - z * t + log(1 + exp(-|z|)) ),
    gradient with respect to logits: (sigmoid(z) - t) / n.
    """

    def __init__(self) -> None:
        self._logits: Optional[np.ndarray] = None
        self._targets: Optional[np.ndarray] = None

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        self._logits = logits
        self._targets = np.asarray(targets, dtype=float)

        # Numerically stable formula: max(z, 0) - z * target + log(1 + exp(-|z|))
        positive_part = np.maximum(logits, 0.0)
        target_term = logits * self._targets
        log_term = np.log1p(np.exp(-np.abs(logits)))

        per_sample_loss = positive_part - target_term + log_term
        return float(per_sample_loss.mean())

    def backward(self) -> np.ndarray:
        probabilities = sigmoid(self._logits)
        num_samples = self._logits.size
        return (probabilities - self._targets) / num_samples


class Optimizer(ABC):
    """Updates parameters in place from their stored gradients"""

    def __init__(self, parameters: Sequence[Parameter], learning_rate: float) -> None:
        self.parameters = list(parameters)
        self.learning_rate = learning_rate

    @abstractmethod
    def step(self) -> None:
        """Apply one update using parameter.grad"""


class SGD(Optimizer):
    """Stochastic gradient descent with heavy-ball momentum"""

    def __init__(
        self, parameters: Sequence[Parameter], learning_rate: float = 0.01, momentum: float = 0.9
    ) -> None:
        super().__init__(parameters, learning_rate)
        self.momentum = momentum
        self._velocity = [np.zeros_like(p.value) for p in self.parameters]

    def step(self) -> None:
        for parameter, velocity in zip(self.parameters, self._velocity):
            velocity *= self.momentum
            velocity -= self.learning_rate * parameter.grad
            parameter.value += velocity


class Adam(Optimizer):
    """Adam: momentum plus per-parameter step sizes from running gradient statistics"""

    def __init__(
        self,
        parameters: Sequence[Parameter],
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(parameters, learning_rate)
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
        self._first_moment = [np.zeros_like(p.value) for p in self.parameters]
        self._second_moment = [np.zeros_like(p.value) for p in self.parameters]
        self._t = 0

    def step(self) -> None:
        self._t += 1
        for parameter, m, v in zip(self.parameters, self._first_moment, self._second_moment):
            m *= self.beta1
            m += (1 - self.beta1) * parameter.grad
            v *= self.beta2
            v += (1 - self.beta2) * parameter.grad**2
            m_hat = m / (1 - self.beta1**self._t)
            v_hat = v / (1 - self.beta2**self._t)
            parameter.value -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)


OPTIMIZERS = {"sgd": SGD, "adam": Adam}


class FeedForwardNetwork:
    """Fully connected feed-forward binary classifier.

    Architecture for hidden_sizes=(h1, h2):

        input -> Dense(h1) -> act -> Dense(h2) -> act -> Dense(1) = logit

    The sigmoid of the logit is the predicted probability of the positive class.

    Args:
        n_inputs: Number of input features,
        hidden_sizes: Widths of the hidden layers,
        activation: "relu" or "tanh",
        l2: Weight-decay strength shared by all dense layers,
        seed: Seed of the weight initialisation.
    """

    def __init__(
        self,
        n_inputs: int,
        hidden_sizes: Sequence[int] = (32, 16),
        activation: str = "relu",
        l2: float = 1e-4,
        seed: int = 0,
    ) -> None:
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
        self.config = {
            "n_inputs": n_inputs,
            "hidden_sizes": list(hidden_sizes),
            "activation": activation,
            "l2": l2,
            "seed": seed,
        }
        self.layers = self._build_layers(
            n_inputs, hidden_sizes, activation, l2, np.random.default_rng(seed)
        )

    @staticmethod
    def _build_layers(
        n_inputs: int,
        hidden_sizes: Sequence[int],
        activation: str,
        l2: float,
        rng: np.random.Generator,
    ) -> list[Layer]:
        activation_class = ACTIVATIONS[activation]
        layers: list[Layer] = []
        current_in = n_inputs

        # Hidden layers
        for hidden_width in hidden_sizes:
            layers.append(DenseLayer(current_in, hidden_width, rng, activation_class.init_gain, l2))
            layers.append(activation_class())
            current_in = hidden_width

        # Final output layer (1 logit for binary classification)
        layers.append(DenseLayer(current_in, 1, rng, init_gain=1.0, l2=l2))
        return layers

    # -- forward / backward ---------------------------------------------
    def forward(self, X: np.ndarray) -> np.ndarray:
        """Return the logits, shape (n_samples,)"""
        out = np.asarray(X, dtype=float)
        for layer in self.layers:
            out = layer.forward(out)
        return out[:, 0]

    def backward(self, grad_logits: np.ndarray) -> None:
        """Back-propagate dLoss/dLogits through all layers, fills Parameter.grad"""
        grad = grad_logits[:, None]
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    # -- inference --------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.forward(X))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    # -- parameters and persistence ---------------------------------------
    def parameters(self) -> list[Parameter]:
        return [p for layer in self.layers for p in layer.parameters()]

    def get_weights(self) -> list[np.ndarray]:
        return [p.value.copy() for p in self.parameters()]

    def set_weights(self, weights: Sequence[np.ndarray]) -> None:
        for parameter, value in zip(self.parameters(), weights):
            parameter.value[...] = value

    def save(self, path: str | Path) -> Path:
        path = Path(path).with_suffix(".npz")
        arrays = {f"param_{i}": value for i, value in enumerate(self.get_weights())}
        np.savez(path, __config__=json.dumps(self.config), **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "FeedForwardNetwork":
        with np.load(Path(path).with_suffix(".npz"), allow_pickle=False) as archive:
            network = cls(**json.loads(str(archive["__config__"])))
            network.set_weights([archive[f"param_{i}"] for i in range(len(network.parameters()))])
        return network
