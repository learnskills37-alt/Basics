"""Hybrid algorithms: combine two techniques so each offsets the other's
weakness (see docs/ALGORITHMS.md for the rationale behind each one).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .base import Regressor


class WaveletHybridModel(Regressor):
    """Wavelet-transform + ML hybrid.

    Each sample's lag-feature window is decomposed with a discrete
    wavelet transform (PyWavelets) into approximation (low-frequency /
    trend) and detail (high-frequency / noise) coefficients. The base
    regressor is trained on these coefficients instead of the raw lags,
    so it sees the ENSO cycle's dominant frequency band separated from
    short-term noise.
    """
    name = "wavelet_hybrid"

    def __init__(self, wavelet: str = "db2", level: int = 2,
                 base_estimator=None, random_state: int = 0):
        try:
            import pywt  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "WaveletHybridModel requires PyWavelets: pip install PyWavelets"
            ) from exc
        self.wavelet = wavelet
        self.level = level
        self.base_estimator = base_estimator or RandomForestRegressor(
            n_estimators=300, random_state=random_state
        )

    def _transform(self, X: np.ndarray) -> np.ndarray:
        import pywt

        feats = []
        max_level = pywt.dwt_max_level(X.shape[1], pywt.Wavelet(self.wavelet).dec_len)
        level = min(self.level, max_level) if max_level > 0 else 1
        for row in X:
            coeffs = pywt.wavedec(row, self.wavelet, level=level)
            feats.append(np.concatenate(coeffs))
        return np.array(feats)

    def fit(self, X, y):
        Xw = self._transform(X)
        self.base_estimator.fit(Xw, y)
        return self

    def predict(self, X):
        Xw = self._transform(X)
        return self.base_estimator.predict(Xw)


class StackingEnsembleModel(Regressor):
    """Stacks Random Forest + SVR + Gradient Boosting with a Ridge
    meta-learner. Diverse base learners tend to make decorrelated
    errors, so the blended prediction is usually more robust than any
    single model.
    """
    name = "stacking_ensemble"

    def __init__(self, random_state: int = 0):
        base_learners = [
            ("random_forest", RandomForestRegressor(
                n_estimators=300, random_state=random_state)),
            ("svr", make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, epsilon=0.05))),
            ("gbr", GradientBoostingRegressor(random_state=random_state)),
        ]
        self.model = StackingRegressor(
            estimators=base_learners,
            final_estimator=Ridge(alpha=1.0),
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class CNNLSTMModel(Regressor):
    """1D-CNN front end (extracts local temporal patterns) feeding an
    LSTM (captures longer-range dependence). Optional: requires
    PyTorch.
    """
    name = "cnn_lstm"

    def __init__(self, conv_channels: int = 16, hidden_size: int = 32,
                 epochs: int = 150, lr: float = 1e-3, random_state: int = 0):
        try:
            import torch  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "CNNLSTMModel requires PyTorch: pip install torch"
            ) from exc
        self.conv_channels = conv_channels
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state
        self.scaler = StandardScaler()
        self._net = None

    def _build_net(self):
        import torch.nn as nn

        class _CNNLSTMNet(nn.Module):
            def __init__(self, conv_channels, hidden_size):
                super().__init__()
                self.conv = nn.Conv1d(
                    in_channels=1, out_channels=conv_channels,
                    kernel_size=3, padding=1,
                )
                self.act = nn.ReLU()
                self.lstm = nn.LSTM(
                    input_size=conv_channels, hidden_size=hidden_size,
                    batch_first=True,
                )
                self.head = nn.Linear(hidden_size, 1)

            def forward(self, x):
                # x: [batch, seq_len, 1] -> conv wants [batch, channels, seq_len]
                z = self.conv(x.transpose(1, 2))
                z = self.act(z).transpose(1, 2)  # back to [batch, seq_len, channels]
                out, _ = self.lstm(z)
                return self.head(out[:, -1, :]).squeeze(-1)

        return _CNNLSTMNet(self.conv_channels, self.hidden_size)

    def fit(self, X, y):
        import torch
        import torch.nn as nn

        torch.manual_seed(self.random_state)
        Xs = self.scaler.fit_transform(X)
        seq = Xs[:, ::-1].copy()  # oldest -> newest
        X_t = torch.tensor(seq, dtype=torch.float32).unsqueeze(-1)
        y_t = torch.tensor(y, dtype=torch.float32)

        self._net = self._build_net()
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
