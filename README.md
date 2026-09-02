# El Niño (ENSO) Detection & Prediction

A small, runnable ML project for two tasks on the Oceanic Niño Index (ONI):

- **Detection** — classify the current ENSO phase (El Niño / La Niña / Neutral).
- **Prediction** — forecast the ONI value N months ahead.

It includes a curated dataset catalog and working implementations of both
**individual** algorithms (SARIMA, Random Forest, SVR, XGBoost, MLP, LSTM)
and **hybrid** algorithms (Wavelet+ML, Stacking Ensemble, CNN-LSTM).

- Dataset sources & how to use them → [`docs/DATASETS.md`](docs/DATASETS.md)
- Algorithm descriptions, trade-offs, and which to pick → [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md)

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # xgboost/torch lines are optional; comment out to skip

# Fetch the ONI index (falls back to a synthetic ENSO-like series if offline)
python -m src.data.download

# Train + evaluate one model, forecasting 6 months ahead from 12 months of history
python -m src.train --model random_forest --n-lags 12 --horizon 6
python -m src.train --model wavelet_hybrid --n-lags 18 --horizon 3
python -m src.train --model stacking_ensemble --horizon 9
python -m src.train --model sarima --horizon 6
```

Available `--model` values: `sarima`, `random_forest`, `svr`, `mlp`, `xgboost`,
`lstm` (individual) and `wavelet_hybrid`, `stacking_ensemble`, `cnn_lstm`
(hybrid). `xgboost`/`lstm`/`cnn_lstm` require the optional dependencies in
`requirements.txt`.

Each run prints regression metrics (RMSE, MAE, correlation) for the
**prediction** task and accuracy/macro-F1 for the derived **detection**
task (phases from thresholding ONI at ±0.5°C).

## Project layout

```
docs/                  dataset catalog + algorithm guide
src/data/download.py   fetch & cache the NOAA ONI index (with offline fallback)
src/data/preprocessing.py  lag-feature engineering, ENSO phase labeling, splitting
src/models/individual.py  SARIMA, Random Forest, SVR, XGBoost, MLP, LSTM
src/models/hybrid.py      Wavelet+ML, Stacking Ensemble, CNN-LSTM
src/evaluate.py        prediction & detection metrics
src/train.py            CLI: train + evaluate one model end to end
tests/test_smoke.py     end-to-end tests on a synthetic series (no network needed)
```

## Running tests

```bash
pip install pytest
pytest tests/
```

## Other projects in this repo

- **Lung region segmentation** (classical CT-slice segmentation, built
  against the Kaggle
  [Lung Nodule Dataset](https://www.kaggle.com/datasets/ucimachinelearning/lung-nodule-dataset))
  → [`lung_segmentation/README.md`](lung_segmentation/README.md)
