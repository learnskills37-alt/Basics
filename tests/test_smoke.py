"""End-to-end smoke tests using the synthetic fallback series (no
network required), covering the models that don't need optional heavy
dependencies (xgboost / torch).
"""
import numpy as np
import pytest

from src.data.download import _synthetic_oni_series
from src.data.preprocessing import chronological_split, label_enso_phase, make_supervised_dataset
from src.evaluate import detection_metrics, prediction_metrics
from src.models.hybrid import StackingEnsembleModel, WaveletHybridModel
from src.models.individual import ARIMAModel, MLPModel, RandomForestModel, SVRModel

CORE_MODELS = [RandomForestModel, SVRModel, MLPModel, ARIMAModel,
               WaveletHybridModel, StackingEnsembleModel]


@pytest.fixture(scope="module")
def dataset():
    data = _synthetic_oni_series(n_months=240)
    X, y, dates = make_supervised_dataset(data, n_lags=12, horizon=6)
    return chronological_split(X, y, test_size=0.2)


@pytest.mark.parametrize("model_cls", CORE_MODELS)
def test_model_fits_and_predicts(dataset, model_cls):
    X_train, X_test, y_train, y_test = dataset
    model = model_cls() if model_cls is not ARIMAModel else model_cls(horizon=6)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    assert preds.shape == y_test.shape
    assert np.all(np.isfinite(preds))

    pmetrics = prediction_metrics(y_test, preds)
    assert pmetrics["rmse"] >= 0
    dmetrics = detection_metrics(y_test, preds)
    assert 0.0 <= dmetrics["accuracy"] <= 1.0


def test_label_enso_phase():
    data = _synthetic_oni_series(n_months=120)
    labels = label_enso_phase(data["oni"])
    assert set(labels.unique()) <= {"El Nino", "La Nina", "Neutral"}
