"""Stage 1 of the hybrid pipeline: classical, rule-based lung segmentation.

This is the textbook approach used in most published lung-CT pipelines
before deep learning: threshold on Hounsfield Units to isolate air, discard
the air that surrounds the body (scanner background / couch), keep the
remaining air pockets inside the body (the lungs), fill in the vessels and
small nodules that thresholding punches holes through, and smooth the
result. It needs no training data and no GPU, but it is easily fooled by
noise, pleural effusion, or lungs that touch the body/table boundary.

Stage 2 (``src/models/unet.py``) is a CNN that is given this mask as an
extra input channel and learns to correct exactly those failure modes —
that fusion is what makes ``src/models/hybrid.py`` a *hybrid* (classical +
deep-learning) segmenter rather than either one alone.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

DEFAULT_AIR_THRESHOLD_HU = -320.0


def _clear_border_component(air_mask: np.ndarray) -> np.ndarray:
    """Remove the air region connected to the image border (scanner
    background / couch), keeping only air pockets fully inside the body."""
    labeled, n = ndi.label(air_mask, structure=np.ones((3, 3)))
    if n == 0:
        return air_mask
    border_labels = set(labeled[0, :]) | set(labeled[-1, :]) | set(labeled[:, 0]) | set(labeled[:, -1])
    border_labels.discard(0)
    keep = np.isin(labeled, list(border_labels), invert=True)
    return air_mask & keep


def _keep_largest_components(mask: np.ndarray, k: int = 2, min_area: int = 30) -> np.ndarray:
    labeled, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = ndi.sum(mask, labeled, index=np.arange(1, n + 1))
    order = np.argsort(sizes)[::-1]
    keep_labels = [i + 1 for i in order[:k] if sizes[i] >= min_area]
    return np.isin(labeled, keep_labels)


def threshold_lung_mask(
    hu_slice: np.ndarray,
    air_threshold: float = DEFAULT_AIR_THRESHOLD_HU,
    closing_iterations: int = 2,
) -> np.ndarray:
    """Segment lung fields from a single HU-valued axial CT slice.

    Returns a boolean mask, same shape as ``hu_slice``.
    """
    air = hu_slice <= air_threshold
    body_air = _clear_border_component(air)
    lungs = _keep_largest_components(body_air, k=2)
    lungs = ndi.binary_fill_holes(lungs)
    if closing_iterations:
        lungs = ndi.binary_closing(lungs, structure=np.ones((3, 3)), iterations=closing_iterations)
        lungs = ndi.binary_fill_holes(lungs)
    return lungs
