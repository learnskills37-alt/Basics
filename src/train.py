"""CLI entry point: train and evaluate one algorithm on the ONI dataset.

Examples
--------
python -m src.train --model random_forest --horizon 6
python -m src.train --model wavelet_hybrid --horizon 3 --n-lags 18
python -m src.train --model stacking_ensemble --horizon 9
"""
from __future__ import annotations

import argparse
import logging

from .data.download import fetch_oni
from .data.preprocessing import chronological_split, make_supervised_dataset
from .evaluate import detection_metrics, prediction_metrics
from .models.base import Regressor
from .models.hybrid import CNNLSTMModel, StackingEnsembleModel, WaveletHybridModel
from .models.individual import (
    ARIMAModel,
    LSTMModel,
    MLPModel,
    RandomForestModel,
    SVRModel,
    XGBoostModel,
)

MODEL_REGISTRY = {
    # individual
    "sarima": ARIMAModel,
    "random_forest": RandomForestModel,
    "svr": SVRModel,
    "mlp": MLPModel,
    "xgboost": XGBoostModel,
    "lstm": LSTMModel,
    # hybrid
    "wavelet_hybrid": WaveletHybridModel,
    "stacking_ensemble": StackingEnsembleModel,
    "cnn_lstm": CNNLSTMModel,
}


def build_model(name: str, horizon: int) -> Regressor:
    cls = MODEL_REGISTRY[name]
    if name == "sarima":
        return cls(horizon=horizon)
    return cls()


def run(model_name: str, n_lags: int, horizon: int, test_size: float) -> dict:
    data = fetch_oni()
    X, y, dates = make_supervised_dataset(data, n_lags=n_lags, horizon=horizon)
    X_train, X_test, y_train, y_test = chronological_split(X, y, test_size=test_size)

    model = build_model(model_name, horizon=horizon)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    results = {
        "model": model_name,
        "n_train": len(X_train),
        "n_test": len(X_test),
        **{f"pred_{k}": v for k, v in prediction_metrics(y_test, y_pred).items()},
        **{f"det_{k}": v for k, v in detection_metrics(y_test, y_pred).items()},
    }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY), default="random_forest")
    parser.add_argument("--n-lags", type=int, default=12, help="months of history used as input")
    parser.add_argument("--horizon", type=int, default=6, help="months ahead to forecast")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    results = run(args.model, args.n_lags, args.horizon, args.test_size)
    for key, value in results.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
