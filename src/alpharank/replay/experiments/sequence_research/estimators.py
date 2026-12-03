"""Fixed-budget classifiers on the same chronological sequence tensor.

Each float32 input has axes (instrument-decision row, oldest-to-newest step,
channel). The caller supplies train-only scaling and chronological folds with
mature binary labels. Prediction accepts features alone and returns raw logits.
Only the optional CNN and LSTM arms require PyTorch, and both train on CPU.
"""

from __future__ import annotations

import hashlib
import math
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

# scikit-learn does not provide complete type information.
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from torch import Tensor, nn

RIDGE_C = 1.0
RIDGE_MAX_ITERATIONS = 1000
NETWORK_WIDTH = 16
CNN_KERNEL_SIZE = 3
CNN_POOL_BINS = 4
LEARNING_RATE = 0.001
BATCH_SIZE = 256
MAX_EPOCHS = 8
PATIENCE = 2


@dataclass(frozen=True, slots=True)
class FittedSequenceModel:
    kind: str
    estimator: LogisticRegression | nn.Module
    input_shape: tuple[int, int]
    validation_losses: tuple[float, ...] = ()
    selected_epoch: int | None = None
    optimizer_iterations: int | None = None


def fit_sequence_model(
    kind: str,
    X_train: NDArray[np.float32],
    y_train: np.ndarray,
    X_validation: NDArray[np.float32],
    y_validation: np.ndarray,
    *,
    seed: int = 42,
) -> FittedSequenceModel:
    """Fit on training labels and use validation BCE only to select neural epochs."""
    if kind not in {"ridge", "cnn", "lstm"}:
        raise ValueError(f"Unknown sequence classifier: {kind!r}.")
    input_shape = _sequence_shape(X_train)
    if _sequence_shape(X_validation) != input_shape:
        raise ValueError("Training and validation must use the same time steps and channels.")
    train_labels = _binary_labels(y_train, len(X_train))
    validation_labels = _binary_labels(y_validation, len(X_validation))
    if train_labels.min() == train_labels.max():
        raise ValueError("Training requires both binary classes.")

    if kind == "ridge":
        estimator = LogisticRegression(
            C=RIDGE_C, solver="lbfgs", max_iter=RIDGE_MAX_ITERATIONS, random_state=seed
        )
        estimator.fit(X_train.reshape(len(X_train), -1), train_labels)
        iterations = int(estimator.n_iter_.max())
        if iterations >= RIDGE_MAX_ITERATIONS:
            raise RuntimeError("The fixed Ridge objective did not converge.")
        return FittedSequenceModel(kind, estimator, input_shape, optimizer_iterations=iterations)
    return _fit_neural(kind, X_train, train_labels, X_validation, validation_labels, seed)


def predict_scores(model: FittedSequenceModel, X: NDArray[np.float32]) -> NDArray[np.float64]:
    """Return a raw, descending-rankable logit in the order of the input rows."""
    if _sequence_shape(X) != model.input_shape:
        raise ValueError("Prediction must use the fitted number of time steps and channels.")
    if isinstance(model.estimator, LogisticRegression):
        logits = model.estimator.decision_function(X.reshape(len(X), -1))
    else:
        import torch

        with torch.inference_mode():
            features = torch.from_numpy(np.ascontiguousarray(X))
            logits = torch.cat(
                [model.estimator(chunk) for chunk in torch.split(features, BATCH_SIZE)]
            ).numpy()
    scores = np.asarray(logits, dtype=np.float64)
    if scores.shape != (len(X),) or not np.isfinite(scores).all():
        raise ValueError("Sequence classifier produced invalid prediction scores.")
    return scores


def model_parameters_sha256(model: FittedSequenceModel) -> str:
    """Hash learned tensors in stable order for a repeatability check."""
    estimator = model.estimator
    if isinstance(estimator, LogisticRegression):
        parameters = [("coef", estimator.coef_), ("intercept", estimator.intercept_)]
    else:
        parameters = [
            (name, tensor.detach().cpu().numpy())
            for name, tensor in sorted(estimator.state_dict().items())
        ]
    digest = hashlib.sha256()
    for name, values in parameters:
        digest.update(f"{name}:{values.dtype}:{values.shape}\n".encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _sequence_shape(values: NDArray[np.float32]) -> tuple[int, int]:
    if values.ndim != 3 or not all(values.shape):
        raise ValueError("Sequence features must be a nonempty three-dimensional tensor.")
    if values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("Sequence features must contain finite float32 values.")
    return values.shape[1], values.shape[2]


def _binary_labels(values: np.ndarray, row_count: int) -> NDArray[np.float32]:
    if values.shape != (row_count,) or not np.isin(values, (0, 1)).all():
        raise ValueError("Provide one binary label (0 or 1) per sequence.")
    return values.astype(np.float32, copy=False)


def _make_network(kind: str, channels: int) -> nn.Module:
    from torch import nn

    if kind == "cnn":

        class TemporalCNN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.Sequential(
                    nn.Conv1d(
                        channels, NETWORK_WIDTH, CNN_KERNEL_SIZE, padding=CNN_KERNEL_SIZE // 2
                    ),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(CNN_POOL_BINS),
                    nn.Flatten(),
                    nn.Linear(NETWORK_WIDTH * CNN_POOL_BINS, 1),
                )

            def forward(self, sequence: Tensor) -> Tensor:
                return cast("Tensor", self.layers(sequence.transpose(1, 2))).squeeze(-1)

        return TemporalCNN()

    class TemporalLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.recurrent = nn.LSTM(channels, NETWORK_WIDTH, num_layers=1, batch_first=True)
            self.output = nn.Linear(NETWORK_WIDTH, 1)

        def forward(self, sequence: Tensor) -> Tensor:
            _, (hidden, _) = self.recurrent(sequence)
            return cast("Tensor", self.output(hidden[-1])).squeeze(-1)

    return TemporalLSTM()


def _fit_neural(
    kind: str,
    X_train: NDArray[np.float32],
    y_train: NDArray[np.float32],
    X_validation: NDArray[np.float32],
    y_validation: NDArray[np.float32],
    seed: int,
) -> FittedSequenceModel:
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise RuntimeError("The CNN and LSTM sequence classifiers require PyTorch.") from error

    input_shape = X_train.shape[1], X_train.shape[2]
    initial_state = torch.Generator(device="cpu").manual_seed(seed).get_state()
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.set_rng_state(initial_state)
        network = _make_network(kind, input_shape[1]).float()
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    batches = torch.Generator(device="cpu").manual_seed(seed)
    train_features, train_labels, validation_features, validation_labels = (
        torch.from_numpy(np.ascontiguousarray(values))
        for values in (X_train, y_train, X_validation, y_validation)
    )
    loss = torch.nn.BCEWithLogitsLoss(reduction="sum")
    validation_losses: list[float] = []
    best_loss, best_epoch = math.inf, 0
    best_state = deepcopy(network.state_dict())
    for epoch in range(1, MAX_EPOCHS + 1):
        network.train()
        row_order = torch.randperm(len(train_features), generator=batches, device="cpu")
        for rows in torch.split(row_order, BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            train_loss = loss(network(train_features[rows]), train_labels[rows]) / len(rows)
            train_loss.backward()
            optimizer.step()

        network.eval()
        with torch.inference_mode():
            validation_loss = sum(
                loss(network(features), labels).item()
                for features, labels in zip(
                    torch.split(validation_features, BATCH_SIZE),
                    torch.split(validation_labels, BATCH_SIZE),
                )
            ) / len(validation_labels)
        if not math.isfinite(validation_loss):
            raise ValueError("Sequence classifier produced nonfinite validation loss.")
        validation_losses.append(validation_loss)
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = deepcopy(network.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break

    network.load_state_dict(best_state)
    return FittedSequenceModel(kind, network, input_shape, tuple(validation_losses), best_epoch)
