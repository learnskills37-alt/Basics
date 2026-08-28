"""Evaluation metrics for both tasks:
- prediction: RMSE / MAE / Pearson correlation on the forecast ONI value.
- detection: accuracy / macro-F1 on the 3-way ENSO phase classification
  derived from thresholding the ONI value at +-0.5C.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .data.preprocessing import EL_NINO_THRESHOLD, LA_NINA_THRESHOLD


def prediction_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else float("nan")
    return {"rmse": rmse, "mae": mae, "correlation": corr}


def _phase_from_value(values: np.ndarray) -> np.ndarray:
    labels = np.full(values.shape, "Neutral", dtype=object)
    labels[values >= EL_NINO_THRESHOLD] = "El Nino"
    labels[values <= LA_NINA_THRESHOLD] = "La Nina"
    return labels


def detection_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Treat the regressor's numeric output as an implicit phase
    classifier by thresholding both truth and prediction the same way.
    """
    true_labels = _phase_from_value(y_true)
    pred_labels = _phase_from_value(y_pred)
    return {
        "accuracy": float(accuracy_score(true_labels, pred_labels)),
        "macro_f1": float(f1_score(true_labels, pred_labels, average="macro")),
    }
