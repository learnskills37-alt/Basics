"""Save CT slice / mask overlays as PNGs, with no matplotlib dependency."""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.models.hybrid import normalize_hu


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi

    eroded = ndi.binary_erosion(mask)
    return mask & ~eroded


def save_overlay(hu_slice: np.ndarray, mask: np.ndarray, path: str, color=(255, 60, 60)) -> None:
    """Render ``hu_slice`` windowed to grayscale with ``mask``'s boundary
    drawn on top in ``color``, and save it as a PNG at ``path``."""
    gray = (normalize_hu(hu_slice) * 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)

    boundary = _mask_boundary(mask)
    rgb[boundary] = color

    Image.fromarray(rgb, mode="RGB").save(path)


def save_side_by_side(hu_slice: np.ndarray, gt_mask: np.ndarray, pred_mask: np.ndarray, path: str) -> None:
    """Three panels: windowed CT, CT + ground-truth boundary (green),
    CT + predicted boundary (red)."""
    gray = (normalize_hu(hu_slice) * 255).astype(np.uint8)
    base = np.stack([gray, gray, gray], axis=-1)

    gt_panel = base.copy()
    gt_panel[_mask_boundary(gt_mask)] = (60, 220, 60)

    pred_panel = base.copy()
    pred_panel[_mask_boundary(pred_mask)] = (255, 60, 60)

    combined = np.concatenate([base, gt_panel, pred_panel], axis=1)
    Image.fromarray(combined, mode="RGB").save(path)
