"""Classical (non-deep-learning) segmentation of lung regions from a
single chest CT slice, using the well-known threshold + connected-
component pipeline: Otsu threshold to isolate air-filled tissue, drop
whatever touches the image border, keep the largest interior regions,
fill holes (nodules/vessels), then smooth the boundary with morphology.

Works on either raw Hounsfield-unit slices or already-windowed 8/16-bit
images, such as the PNG/JPEG slices in the Kaggle "Lung Nodule Dataset".
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import closing, disk, opening, remove_small_objects
from skimage.segmentation import clear_border


@dataclass
class LungSegmentationResult:
    mask: np.ndarray        # bool array, same shape as the input image
    lung_image: np.ndarray  # input image with everything outside the mask zeroed out
    n_regions_found: int    # how many lung regions were kept (0, 1 or 2)


def segment_lungs(
    image: np.ndarray,
    *,
    closing_radius: int = 5,
    opening_radius: int = 2,
    min_region_area: int = 100,
    n_lungs: int = 2,
) -> LungSegmentationResult:
    """Segment lung regions in a single 2D CT slice.

    image: 2D grayscale array.
    closing_radius / opening_radius: structuring-element radii (pixels)
        used to smooth the mask boundary after thresholding.
    min_region_area: connected components smaller than this (in pixels)
        are discarded as noise before ranking regions by size.
    n_lungs: number of largest interior regions to keep (2 for a normal
        two-lung slice; use 1 for slices where only one lung is visible).

    Returns a LungSegmentationResult with a boolean mask the same shape
    as `image`.
    """
    if image.ndim != 2:
        raise ValueError(f"expected a 2D grayscale image, got shape {image.shape}")

    img = image.astype(np.float64)

    if img.max() == img.min():
        binary = np.zeros_like(img, dtype=bool)
    else:
        # Air / lung parenchyma is darker than soft tissue and bone, so
        # thresholding below the Otsu split isolates it.
        threshold = threshold_otsu(img)
        binary = img < threshold

    # The body's exterior (scanner bed, surrounding air) is dark too but
    # always touches the border, unlike the lungs themselves.
    binary = clear_border(binary)
    with warnings.catch_warnings():
        # `min_size` is the name accepted across both older and current
        # scikit-image releases; newer ones warn in favor of `max_size`,
        # which isn't available in older ones.
        warnings.simplefilter("ignore", FutureWarning)
        binary = remove_small_objects(binary, min_size=min_region_area)

    labeled = label(binary)
    regions = sorted(regionprops(labeled), key=lambda r: r.area, reverse=True)
    keep_labels = [r.label for r in regions[:n_lungs]]

    mask = np.isin(labeled, keep_labels) if keep_labels else np.zeros_like(binary)

    # Nodules, vessels and bronchi inside the lung are brighter than air
    # and would otherwise punch holes in the mask.
    mask = ndi.binary_fill_holes(mask)
    if mask.any():
        mask = closing(mask, disk(closing_radius))
        mask = opening(mask, disk(opening_radius))

    lung_image = np.where(mask, image, 0)

    return LungSegmentationResult(
        mask=mask,
        lung_image=lung_image,
        n_regions_found=len(keep_labels),
    )
