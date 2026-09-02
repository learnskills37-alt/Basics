"""Fetch the "Lung Nodule Dataset" CT slice images from Kaggle
(ucimachinelearning/lung-nodule-dataset) via kagglehub. Falls back to a
handful of synthetically generated chest-CT-like slices when kagglehub
isn't installed or Kaggle credentials / network access aren't available,
so the rest of the pipeline can still be exercised offline.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

KAGGLE_DATASET = "ucimachinelearning/lung-nodule-dataset"


def download_dataset(cache_dir: str | Path = "data/raw/lung_nodule_dataset") -> Path:
    """Download the Kaggle dataset and return the local directory it was
    extracted to.

    Requires the `kagglehub` package and Kaggle API credentials (either
    ~/.kaggle/kaggle.json or the KAGGLE_USERNAME / KAGGLE_KEY env vars —
    see https://www.kaggle.com/docs/api). On any failure (package
    missing, no credentials, offline sandbox, ...) this falls back to
    `generate_synthetic_dataset` so downstream code still has images to
    run against.
    """
    try:
        import kagglehub
        path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
        logger.info("Downloaded %s to %s", KAGGLE_DATASET, path)
        return path
    except Exception as exc:  # noqa: BLE001 - kagglehub missing, no creds, offline, ...
        logger.warning(
            "Kaggle download failed (%s); generating synthetic CT slices instead.", exc
        )
        return generate_synthetic_dataset(cache_dir)


def generate_synthetic_dataset(out_dir: str | Path = "data/raw/synthetic_ct",
                                n_slices: int = 8, size: int = 256,
                                seed: int = 42) -> Path:
    """Write `n_slices` synthetic chest-CT-like PNG slices to `out_dir`
    and return that directory. Each slice has a round body-shaped
    background, two lung-shaped dark regions, and a handful of small
    bright "nodules" scattered inside them, roughly mimicking the shape
    (if not the exact appearance) of a real axial chest CT slice.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    for i in range(n_slices):
        img = _synthetic_ct_slice(size, rng)
        Image.fromarray(img).save(out_dir / f"slice_{i:03d}.png")

    logger.info("Wrote %d synthetic CT slices to %s", n_slices, out_dir)
    return out_dir


def _synthetic_ct_slice(size: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2, size / 2

    body_r = size * 0.42
    body = ((yy - cy) ** 2 + (xx - cx) ** 2) <= body_r ** 2

    img = np.zeros((size, size), dtype=np.float64)
    img[body] = 180 + rng.normal(0, 5, size=int(body.sum()))  # soft tissue / bone

    for sign in (-1, 1):
        lcy = cy
        lcx = cx + sign * size * 0.19
        a = size * 0.16
        b = size * 0.28
        lung = (((yy - lcy) / b) ** 2 + ((xx - lcx) / a) ** 2) <= 1.0
        lung &= body
        img[lung] = 40 + rng.normal(0, 8, size=int(lung.sum()))

        for _ in range(rng.integers(1, 4)):  # a couple of small bright nodules
            ncy = lcy + rng.uniform(-b * 0.5, b * 0.5)
            ncx = lcx + rng.uniform(-a * 0.5, a * 0.5)
            nr = rng.uniform(3, 7)
            nodule = ((yy - ncy) ** 2 + (xx - ncx) ** 2) <= nr ** 2
            nodule &= lung
            img[nodule] = 190 + rng.normal(0, 5, size=int(nodule.sum()))

    return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_dataset()
