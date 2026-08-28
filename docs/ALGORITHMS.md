# Algorithm Guide: El Niño Detection & Prediction

This project implements both **individual** algorithms and **hybrid**
(combined) algorithms, and separates two distinct tasks:

- **Detection** — classify the *current* ENSO phase (El Niño / La Niña /
  Neutral) from recent/contemporaneous data. A classification problem.
- **Prediction** — forecast the ONI value *N* months ahead. A regression /
  time-series forecasting problem, harder because skill drops sharply past
  the northern-hemisphere spring ("spring predictability barrier").

## Individual algorithms (`src/models/individual.py`)

| Algorithm | Type | Good for | Trade-offs |
|---|---|---|---|
| **SARIMA** (`ARIMAModel`) | Classical time-series | Strong, interpretable baseline for short-lead prediction; captures seasonality | Assumes linear dynamics; weak beyond ~3-6 month lead |
| **Random Forest** (`RandomForestModel`) | Ensemble of trees | Nonlinear relationships, robust to noise/outliers, gives feature importance | No temporal memory beyond engineered lag features |
| **Support Vector Regression** (`SVRModel`) | Kernel method | Small/medium datasets, smooth nonlinear mappings | Sensitive to feature scaling & kernel/hyperparameter choice |
| **Gradient Boosting / XGBoost** (`XGBoostModel`) | Boosted trees | Often best raw accuracy on tabular lag-feature data | Prone to overfitting without careful regularization/CV |
| **MLP (feed-forward ANN)** (`MLPModel`) | Neural net | Nonlinear mapping from engineered features | No explicit sequence modeling |
| **LSTM** (`LSTMModel`, optional, needs PyTorch) | Recurrent neural net | Learns long-range temporal dependence directly from the raw sequence | Needs more data & tuning; less interpretable |

All individual regressors share the same `fit(X, y)` / `predict(X)` interface
(`src/models/base.py`) so they're interchangeable in `train.py`.

## Hybrid algorithms (`src/models/hybrid.py`)

Hybrids combine two techniques to offset each one's weakness:

1. **Wavelet–ML hybrid** (`WaveletHybridModel`)
   Decomposes the ONI series into multi-resolution wavelet coefficients
   (via PyWavelets), fits a separate regressor per coefficient band, then
   reconstructs the forecast. Isolates low-frequency (trend/ENSO cycle) from
   high-frequency (noise) components, which plain regressors conflate.

2. **Stacking ensemble** (`StackingEnsembleModel`)
   Trains several diverse base learners (Random Forest, SVR, Gradient
   Boosting) and combines their out-of-fold predictions with a linear
   meta-learner (Ridge regression). Typically more robust than any single
   base model because errors are decorrelated across model families.

3. **CNN-LSTM** (`CNNLSTMModel`, optional, needs PyTorch)
   A 1D convolutional front-end extracts local temporal patterns (e.g.
   short-term SST anomaly shape) which then feed an LSTM to capture
   longer-range dependence — the architecture family used in published
   ENSO deep-learning forecasters (e.g. CNN-based approaches from
   Ham et al., 2019, extended here with a recurrent layer).

4. **Model-analog / reanalysis-correction hybrid** (documented pattern, see
   `docs/DATASETS.md` §3): use a dynamical-model or reanalysis-derived
   feature (e.g. ORAS5 subsurface heat content, or CPC/IRI plume mean) as an
   *additional input feature* to any of the above ML models — a lightweight
   way to fold physical-model skill into a statistical/ML predictor without
   building a full coupled model.

## Choosing an algorithm

- **Fast baseline / interpretability needed** → SARIMA or Random Forest.
- **Best raw short-to-medium lead accuracy on tabular features** → XGBoost or
  the Stacking ensemble.
- **Longer sequences / want the model to learn temporal structure itself**
  → LSTM or CNN-LSTM (needs more historical data and PyTorch).
- **Noisy series, want to separate trend from short-term noise** → Wavelet
  hybrid.
- **Detection (phase classification) rather than a numeric forecast** → any
  of the regressors above wrapped as a classifier (`--task detection` in
  `train.py` thresholds the predicted/actual ONI at ±0.5°C), or swap in
  `RandomForestClassifier` / `GradientBoostingClassifier` directly.

## Evaluation (`src/evaluate.py`)

- **Prediction**: RMSE, MAE, and Pearson correlation between predicted and
  actual ONI.
- **Detection**: accuracy and macro-F1 over the 3-way {El Niño, La Niña,
  Neutral} classification derived from the ±0.5°C ONI threshold.
