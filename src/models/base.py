"""Common interface all regressors in this project follow, so
train.py / evaluate.py can treat individual and hybrid models
interchangeably.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Regressor(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Regressor":
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        ...
