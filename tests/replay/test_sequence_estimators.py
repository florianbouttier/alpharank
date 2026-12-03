from __future__ import annotations

import numpy as np
import pytest

from alpharank.replay.experiments.sequence_research.estimators import (
    MAX_EPOCHS,
    fit_sequence_model,
    predict_scores,
)


@pytest.fixture
def sequence_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    train = rng.normal(size=(64, 8, 3)).astype(np.float32)
    validation = rng.normal(size=(24, 8, 3)).astype(np.float32)
    test = rng.normal(size=(7, 8, 3)).astype(np.float32)
    train_labels = (train[:, -1, 0] > train[:, -3, 0]).astype(np.int8)
    validation_labels = (validation[:, -1, 0] > validation[:, -3, 0]).astype(np.int8)
    return train, train_labels, validation, validation_labels, test


@pytest.mark.parametrize("kind", ["ridge", "cnn", "lstm"])
def test_sequence_models_score_each_row_and_preserve_requested_architecture(
    kind: str,
    sequence_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    torch = pytest.importorskip("torch") if kind != "ridge" else None
    train, labels, validation, validation_labels, test = sequence_data

    model = fit_sequence_model(kind, train, labels, validation, validation_labels, seed=7)
    scores = predict_scores(model, test)

    assert model.input_shape == train.shape[1:]
    assert scores.shape == (test.shape[0],)
    assert scores.dtype == np.float64
    assert np.isfinite(scores).all()
    assert np.ptp(scores) > 0
    if kind == "ridge":
        assert model.estimator.n_features_in_ == train.shape[1] * train.shape[2]
        assert model.validation_losses == ()
        assert model.selected_epoch is None
    else:
        assert torch is not None
        assert 1 <= len(model.validation_losses) <= MAX_EPOCHS
        assert model.selected_epoch == np.argmin(model.validation_losses) + 1
        validation_scores = predict_scores(model, validation)
        validation_loss = np.mean(
            np.logaddexp(0.0, validation_scores) - validation_labels * validation_scores
        )
        assert validation_loss == pytest.approx(min(model.validation_losses), abs=1e-6)
        assert all(parameter.device.type == "cpu" for parameter in model.estimator.parameters())
        layer_type = torch.nn.LSTM if kind == "lstm" else torch.nn.Conv1d
        (layer,) = [
            module for module in model.estimator.modules() if isinstance(module, layer_type)
        ]
        if kind == "lstm":
            assert layer.num_layers == 1
            assert layer.input_size == train.shape[2]
            assert layer.batch_first and not layer.bidirectional
        else:
            assert layer.in_channels == train.shape[2]


@pytest.mark.parametrize("kind", ["ridge", "cnn", "lstm"])
def test_prediction_inputs_do_not_change_fitting_or_other_rows(
    kind: str,
    sequence_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    if kind != "ridge":
        pytest.importorskip("torch")
    train, labels, validation, validation_labels, test = sequence_data
    model = fit_sequence_model(kind, train, labels, validation, validation_labels, seed=7)
    scores = predict_scores(model, test)
    altered_test = test.copy()
    altered_test[-1] += 10.0

    altered_scores = predict_scores(model, altered_test)
    repeated = fit_sequence_model(kind, train, labels, validation, validation_labels, seed=7)

    np.testing.assert_array_equal(altered_scores[:-1], scores[:-1])
    np.testing.assert_array_equal(predict_scores(repeated, test), scores)
    assert repeated.validation_losses == model.validation_losses


def test_sequence_models_validate_shape_and_binary_labels(
    sequence_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    train, labels, validation, validation_labels, test = sequence_data
    with pytest.raises(ValueError, match="time steps and channels"):
        fit_sequence_model("ridge", train, labels, validation[:, 1:], validation_labels)
    with pytest.raises(ValueError, match="binary"):
        fit_sequence_model("ridge", train, labels + 1, validation, validation_labels)

    model = fit_sequence_model("ridge", train, labels, validation, validation_labels)
    with pytest.raises(ValueError, match="three-dimensional"):
        predict_scores(model, test.reshape(len(test), -1))
