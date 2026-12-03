"""Fit identical information sets for three fixed sequence model families."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import cast

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score  # type: ignore[import-untyped]

from alpharank.multihorizon.splits import HorizonWindow, horizon_walk_forward_windows
from alpharank.observability import get_run_logger
from alpharank.replay.experiments.sequence_research.estimators import (
    fit_sequence_model,
    model_parameters_sha256,
    predict_scores,
)
from alpharank.replay.experiments.sequence_research.panel import (
    HORIZON,
    KEY,
    PRICE_FEATURES,
    SequencePanel,
)

FIRST_TRAIN_MONTH = date(2005, 5, 1)
FIRST_OOS_MONTH = date(2011, 7, 1)
MODELS = ("ridge", "cnn", "lstm")
SEED = 42
LOGGER = get_run_logger(__name__)


@dataclass(frozen=True, slots=True)
class SequenceFitResult:
    """OOS logits, sample audit by fold and labeled predictive diagnostics."""

    scores: pl.DataFrame
    folds: pl.DataFrame
    metrics: pl.DataFrame


def sequence_windows(months: list[date]) -> list[HorizonWindow]:
    """Use the archived test start with a 63-session warmup and purged H6 folds."""
    calendar = pl.date_range(FIRST_TRAIN_MONTH, months[-1], interval="1mo", eager=True).to_list()
    if months != calendar:
        raise ValueError("The monthly calendar must be continuous from the fixed training start.")
    windows = horizon_walk_forward_windows(
        months,
        horizon=HORIZON,
        min_train_months=58,
        validation_months=6,
        test_months=12,
        step_months=12,
        include_partial_test_window=True,
    )
    if windows[0].test_months[0] != FIRST_OOS_MONTH:
        raise ValueError("The predefined out-of-sample start changed.")
    return windows


def train_walk_forward(
    panel: SequencePanel,
    targets: pl.DataFrame,
) -> SequenceFitResult:
    """Fit on mature identified labels and score every held-out candidate key."""
    rows = panel.metadata.join(targets, on=KEY, how="left", validate="1:1").sort("row_id")
    if rows["target_status_h6"].null_count():
        raise ValueError("The H6 target ledger must account for every candidate.")
    windows = sequence_windows(rows["decision_month"].unique().sort().to_list())
    scores, audits = [], []
    for window in windows:
        LOGGER.info(
            "Sequence fold %s/%s, %s–%s",
            window.fold,
            len(windows),
            window.test_months[0],
            window.test_months[-1],
        )
        fold_scores, fold_audit = _fit_fold(panel.inputs, rows, window)
        scores.extend(fold_scores)
        audits.extend(fold_audit)
    oos = pl.concat(scores).sort(["model", *KEY])
    return SequenceFitResult(oos, pl.DataFrame(audits), _evaluate_identified(oos, targets))


def _fit_fold(
    inputs: NDArray[np.float32],
    rows: pl.DataFrame,
    window: HorizonWindow,
) -> tuple[list[pl.DataFrame], list[dict[str, object]]]:
    train = rows.filter(pl.col("decision_month").is_in(window.train_months))
    validation = rows.filter(pl.col("decision_month").is_in(window.validation_months))
    test = rows.filter(pl.col("decision_month").is_in(window.test_months))
    learning = _identified_until(train, cast(date, validation["feature_max_session"].min()))
    assessment = _identified_until(validation, cast(date, test["feature_max_session"].min()))
    indexes = [frame["row_id"].to_numpy() for frame in (learning, assessment, test)]
    x_train, x_val, x_test = _scaled_fold(inputs, indexes)
    y_train = learning["label_h6"].to_numpy()
    y_val = assessment["label_h6"].to_numpy()
    scores, audits = [], []
    for kind in MODELS:
        model = fit_sequence_model(kind, x_train, y_train, x_val, y_val, seed=SEED + window.fold)
        scores.append(
            test.select(*KEY, "decision_at", "feature_max_session").with_columns(
                pl.lit(kind).alias("model"),
                pl.lit(window.fold).alias("fold"),
                pl.Series("score", predict_scores(model, x_test)),
            )
        )
        audits.append(
            {
                "model": kind,
                "fold": window.fold,
                "seed": SEED + window.fold,
                "train_start": window.train_months[0],
                "train_end": window.train_months[-1],
                "validation_start": window.validation_months[0],
                "validation_end": window.validation_months[-1],
                "test_start": window.test_months[0],
                "test_end": window.test_months[-1],
                "train_rows": train.height,
                "train_labeled": learning.height,
                "train_target_max_session": learning["target_end_session"].max(),
                "validation_rows": validation.height,
                "validation_labeled": assessment.height,
                "validation_target_max_session": assessment["target_end_session"].max(),
                "test_rows": test.height,
                "selected_epoch": model.selected_epoch,
                "validation_losses": list(model.validation_losses),
                "model_parameters_sha256": model_parameters_sha256(model),
                "optimizer_iterations": model.optimizer_iterations,
            }
        )
    return scores, audits


def _identified_until(frame: pl.DataFrame, cutoff: date) -> pl.DataFrame:
    known = frame.filter(pl.col("label_h6").is_not_null())
    if known.filter(
        pl.col("target_end_session").is_null() | (pl.col("target_end_session") > cutoff)
    ).height:
        raise ValueError("H6 labels were unavailable at the next fold boundary.")
    if known["label_h6"].n_unique() != 2:
        raise ValueError("Each train/validation block needs identified labels in both classes.")
    return known


def _scaled_fold(
    inputs: NDArray[np.float32],
    indexes: list[NDArray[np.integer]],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    train, validation, test = (inputs[index] for index in indexes)
    width = len(PRICE_FEATURES)
    observed = train[:, :, width:] == 1
    counts = observed.sum(axis=(0, 1)).clip(min=1)
    measures = train[:, :, :width]
    means = (measures * observed).sum(axis=(0, 1), dtype=np.float64) / counts
    stds = np.sqrt(
        (np.square(measures - means) * observed).sum(axis=(0, 1), dtype=np.float64) / counts
    ).clip(min=1e-8)
    for data in (train, validation, test):
        data[:, :, :width] = np.where(
            data[:, :, width:] == 1,
            ((data[:, :, :width] - means) / stds).clip(-8, 8),
            0.0,
        )
    return train, validation, test


def _evaluate_identified(scores: pl.DataFrame, targets: pl.DataFrame) -> pl.DataFrame:
    evaluations = scores.join(targets.select(*KEY, "label_h6"), on=KEY, how="left", validate="m:1")
    results = []
    for model in evaluations.partition_by("model", maintain_order=True):
        known = model.filter(pl.col("label_h6").is_not_null())
        y = known["label_h6"].to_numpy()
        prediction = known["score"].to_numpy()
        if known["label_h6"].n_unique() != 2:
            raise ValueError("The scored archive needs identified cases in both classes.")
        results.append(
            {
                "model": model["model"][0],
                "scored_rows": model.height,
                "identified_rows": known.height,
                "positive_rate": float(y.mean()),
                "roc_auc": roc_auc_score(y, prediction),
                "average_precision": average_precision_score(y, prediction),
            }
        )
    return pl.DataFrame(results)
