"""Synthetic lung-CT phantom generator.

Real public lung-CT segmentation datasets (LIDC-IDRI, LUNA16, the Zenodo
COVID-19-CT-Seg set, the Medical Segmentation Decathlon Task06_Lung, the
TCIA LCTSC challenge, ...) are all hosted on domains this sandbox cannot
reach (see ``docs/DATASETS.md``). To still have paired (CT slice, ground
truth lung mask) data to train and validate the segmentation pipeline on,
this module builds axial-slice phantoms that mimic the coarse anatomy a
thresholding/CNN lung segmenter has to deal with:

- an elliptical torso of soft-tissue density,
- two lung fields (low density / low Hounsfield-Unit air-filled regions)
  of randomised size, position and rotation,
- a bright spine/rib cage fragment and a few vessel-like bright specks
  inside the lungs (so the task isn't trivial thresholding),
- Gaussian scanner noise.

Values are expressed in Hounsfield Units (HU), the same unit real CT
pixel data is converted to via ``(pixel * RescaleSlope) + RescaleIntercept``
(see ``src/data/dicom_io.py``), so everything downstream (thresholding,
windowing, the U-Net) operates on the same physical quantity it would see
on a real scan.
"""
from __future__ import annotations

import dataclasses
from typing import Tuple

import numpy as np

AIR_HU = -1000.0
LUNG_HU_MEAN = -800.0
SOFT_TISSUE_HU_MEAN = 40.0
BONE_HU_MEAN = 700.0


@dataclasses.dataclass
class Phantom:
    image: np.ndarray  # float32 HU values, shape (H, W)
    mask: np.ndarray  # bool ground-truth lung mask, shape (H, W)


def _ellipse_mask(shape: Tuple[int, int], cy: float, cx: float, ry: float, rx: float,
                   angle: float) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy = yy - cy
    xx = xx - cx
    ca, sa = np.cos(angle), np.sin(angle)
    yr = yy * ca - xx * sa
    xr = yy * sa + xx * ca
    return (yr / ry) ** 2 + (xr / rx) ** 2 <= 1.0


def generate_phantom(size: int = 128, rng: np.random.Generator | None = None) -> Phantom:
    """Generate a single synthetic axial CT slice + ground-truth lung mask."""
    rng = rng or np.random.default_rng()
    img = np.full((size, size), AIR_HU, dtype=np.float32)

    cy, cx = size / 2 + rng.uniform(-4, 4), size / 2 + rng.uniform(-4, 4)
    torso_ry = size * rng.uniform(0.36, 0.44)
    torso_rx = size * rng.uniform(0.30, 0.40)
    torso = _ellipse_mask(img.shape, cy, cx, torso_ry, torso_rx, angle=0.0)
    img[torso] = SOFT_TISSUE_HU_MEAN

    lung_mask = np.zeros_like(torso)
    for side in (-1, 1):
        lung_cx = cx + side * torso_rx * rng.uniform(0.42, 0.52)
        lung_cy = cy + rng.uniform(-0.05, 0.10) * torso_ry
        lung_ry = torso_ry * rng.uniform(0.62, 0.80)
        lung_rx = torso_rx * rng.uniform(0.30, 0.40)
        angle = side * rng.uniform(0.02, 0.12)
        lung = _ellipse_mask(img.shape, lung_cy, lung_cx, lung_ry, lung_rx, angle)
        lung &= torso
        lung_mask |= lung

    img[lung_mask] = LUNG_HU_MEAN

    # spine: small bright ellipse at the posterior midline
    spine = _ellipse_mask(img.shape, cy + torso_ry * 0.55, cx, torso_ry * 0.09, torso_rx * 0.10, 0.0)
    spine &= torso
    img[spine & ~lung_mask] = BONE_HU_MEAN

    # a handful of vessel-like bright specks inside each lung (keeps thresholding non-trivial
    # since simple hole-filling has to recover them as part of the lung region)
    n_vessels = rng.integers(4, 9)
    for _ in range(n_vessels):
        ys, xs = np.nonzero(lung_mask)
        if len(ys) == 0:
            break
        idx = rng.integers(0, len(ys))
        vy, vx = ys[idx], xs[idx]
        r = rng.uniform(1.0, 2.5)
        vessel = _ellipse_mask(img.shape, vy, vx, r, r, 0.0)
        img[vessel & lung_mask] = rng.uniform(-200, 100)

    # Gaussian scanner noise + smooth field inhomogeneity
    img += rng.normal(0.0, 25.0, size=img.shape).astype(np.float32)

    return Phantom(image=img.astype(np.float32), mask=lung_mask)


def generate_dataset(n: int, size: int = 128, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Generate ``n`` phantoms. Returns (images[N,H,W] float32 HU, masks[N,H,W] bool)."""
    rng = np.random.default_rng(seed)
    images = np.empty((n, size, size), dtype=np.float32)
    masks = np.empty((n, size, size), dtype=bool)
    for i in range(n):
        p = generate_phantom(size=size, rng=rng)
        images[i] = p.image
        masks[i] = p.mask
    return images, masks
