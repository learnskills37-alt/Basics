"""Individual (non-hybrid) algorithms for ONI forecasting.

Each class exposes the shared fit(X, y) / predict(X) interface from
base.Regressor, where X is a [n_samples, n_lags] matrix of lag features
(lag_1 = most recent month) and y is the target ONI value `horizon`
months ahead (see src/data/preprocessing.make_supervised_dataset).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler

from .base import Regressor


class RandomForestModel(Regressor):
    name = "random_forest"

    def __init__(self, n_estimators: int = 300, max_depth: int | None = None,
                 random_state: int = 0):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=random_state, n_jobs=-1,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class SVRModel(Regressor):
    name = "svr"

    def __init__(self, kernel: str = "rbf", C: float = 10.0, epsilon: float = 0.05):
        self.scaler = StandardScaler()
        self.model = SVR(kernel=kernel, C=C, epsilon=epsilon)

    def fit(self, X, y):
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        return self

    def predict(self, X):
        Xs = self.scaler.transform(X)
        return self.model.predict(Xs)


class MLPModel(Regressor):
    name = "mlp"

    def __init__(self, hidden_layer_sizes=(64, 32), max_iter: int = 2000,
                 random_state: int = 0):
        self.scaler = StandardScaler()
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes, max_iter=max_iter,
            random_state=random_state, early_stopping=True,
        )

    def fit(self, X, y):
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        return self

    def predict(self, X):
        Xs = self.scaler.transform(X)
        return self.model.predict(Xs)


class XGBoostModel(Regressor):
    name = "xgboost"

    def __init__(self, n_estimators: int = 400, max_depth: int = 4,
                 learning_rate: float = 0.05, random_state: int = 0):
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "XGBoostModel requires the 'xgboost' package: pip install xgboost"
            ) from exc
        self.model = XGBRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, random_state=random_state,
            objective="reg:squarederror",
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class ARIMAModel(Regressor):
    """SARIMA baseline. Reconstructs the underlying monthly series from
    the lag_1 feature column (chronologically ordered rows), fits once,
    then walks forward through the test rows appending each newly
    observed lag_1 value (refit=False, i.e. no parameter re-estimation)
    and forecasting `horizon` steps ahead for each row.
    """
    name = "sarima"

    def __init__(self, order=(2, 1, 2), horizon: int = 6):
        self.order = order
        self.horizon = horizon
        self._fitted = None

    def fit(self, X, y):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        history = list(X[:, 0])
        self._fitted = SARIMAX(
            history, order=self.order,
            enforce_stationarity=False, enforce_invertibility=False,
        ).fit(disp=False)
        return self

    def predict(self, X):
        if self._fitted is None:
            raise RuntimeError("Call fit() before predict().")
        res = self._fitted
        preds = []
        for row in X:
            res = res.append([row[0]], refit=False)
            forecast = res.get_forecast(steps=self.horizon)
            preds.append(forecast.predicted_mean[-1])
        return np.array(preds)


class LSTMModel(Regressor):
    """Sequence-to-one LSTM. Optional: requires PyTorch."""
    name = "lstm"

    def __init__(self, hidden_size: int = 32, num_layers: int = 1,
                 epochs: int = 100, lr: float = 1e-3, random_state: int = 0):
        try:
            import torch  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "LSTMModel requires PyTorch: pip install torch"
            ) from exc
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state
        self.scaler = StandardScaler()
        self._net = None

    def _build_net(self, n_lags: int):
        import torch.nn as nn

        class _LSTMNet(nn.Module):
            def __init__(self, hidden_size, num_layers):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=1, hidden_size=hidden_size,
                    num_layers=num_layers, batch_first=True,
                )
                self.head = nn.Linear(hidden_size, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :]).squeeze(-1)

        return _LSTMNet(self.hidden_size, self.num_layers)

    def fit(self, X, y):
        import torch
        import torch.nn as nn

        torch.manual_seed(self.random_state)
        Xs = self.scaler.fit_transform(X)
        # lag_1 is most recent; the LSTM should read oldest -> newest.
        seq = Xs[:, ::-1].copy()
        X_t = torch.tensor(seq, dtype=torch.float32).unsqueeze(-1)
        y_t = torch.tensor(y, dtype=torch.float32)

        self._net = self._build_net(n_lags=X.shape[1])
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        self._net.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            pred = self._net(X_t)
            loss = loss_fn(pred, y_t)
            loss.backward()
            optimizer.step()
        return self

    def predict(self, X):
        import torch

        Xs = self.scaler.transform(X)
        seq = Xs[:, ::-1].copy()
        X_t = torch.tensor(seq, dtype=torch.float32).unsqueeze(-1)
        self._net.eval()
        with torch.no_grad():
            pred = self._net(X_t)
        return pred.numpy()
