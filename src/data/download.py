"""Fetch the NOAA Oceanic Nino Index (ONI) and reshape it into a tidy
monthly time series. Falls back to a seeded synthetic ENSO-like series
when network access is unavailable, so the rest of the pipeline can
still be exercised offline.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"

# NOAA's ONI table uses 3-month "season" labels centered on each month.
_SEASON_TO_MONTH = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
    "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
}


def fetch_oni(cache_path: str | Path = "data/raw/oni.csv",
              force_download: bool = False,
              timeout: float = 15.0) -> pd.DataFrame:
    """Return a DataFrame with columns [date, oni] indexed by month.

    Tries the NOAA CPC ONI table first; caches it locally. If the
    request fails (offline sandbox, proxy blocked, etc.) and no cache
    exists, generates a synthetic but ENSO-like series instead so
    downstream code (feature engineering, models, tests) still runs.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_download:
        df = pd.read_csv(cache_path, parse_dates=["date"])
        return df

    try:
        resp = requests.get(ONI_URL, timeout=timeout)
        resp.raise_for_status()
        df = _parse_oni_table(resp.text)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        return df
    except Exception as exc:  # noqa: BLE001 - network can fail many ways
        logger.warning("ONI download failed (%s); using synthetic fallback series.", exc)
        df = _synthetic_oni_series()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        return df


def _parse_oni_table(text: str) -> pd.DataFrame:
    raw = pd.read_csv(io.StringIO(text), sep=r"\s+")
    raw.columns = [c.strip().upper() for c in raw.columns]
    months = raw["SEAS"].map(_SEASON_TO_MONTH)
    dates = pd.to_datetime(dict(year=raw["YR"], month=months, day=1))
    out = pd.DataFrame({"date": dates, "oni": raw["ANOM"].astype(float)})
    out = out.sort_values("date").reset_index(drop=True)
    return out


def _synthetic_oni_series(n_months: int = 12 * 60, seed: int = 42) -> pd.DataFrame:
    """A deterministic, ENSO-like synthetic series: a slow ~3.5 year
    quasi-periodic oscillation plus red noise, roughly matching the
    amplitude (~+-2.5C) and irregularity of the real ONI index.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_months)
    period_months = 42.0  # ~3.5 years, typical ENSO period
    phase_drift = rng.normal(0, 0.15, size=n_months).cumsum() * 0.02
    signal = 1.1 * np.sin(2 * np.pi * t / period_months + phase_drift)

    noise = np.zeros(n_months)
    for i in range(1, n_months):
        noise[i] = 0.85 * noise[i - 1] + rng.normal(0, 0.25)

    oni = signal + noise
    oni = np.clip(oni, -3.0, 3.0)

    dates = pd.date_range("1975-01-01", periods=n_months, freq="MS")
    return pd.DataFrame({"date": dates, "oni": oni})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    data = fetch_oni(force_download=True)
    print(data.tail())
