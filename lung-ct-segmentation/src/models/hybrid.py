r"""The hybrid lung segmenter: classical thresholding (stage 1) feeding a
CNN refinement stage (stage 2), fused with the classical prior and cleaned
up with morphological post-processing.

    HU slice --> [threshold_lung_mask]  ---------------\
              \                                          v
               --> [normalize / window] --> concat(2ch) --> [U-Net] --> sigmoid
                                                                     \
                                          fuse with classical mask --+--> post-process --> final mask

Why hybrid instead of either half alone:

- Thresholding alone (``src/models/classical.py``) needs no training data
  but leaks into the scanner couch/background air, and fails whenever a
  lung touches the body boundary or contains dense pathology (effusion,
  consolidation) that isn't air-density.
- A CNN trained from scratch on very little data can overfit or drift into
  anatomically implausible shapes.
- Feeding the CNN the classical mask as an extra input channel gives it a
  strong shape prior to correct rather than a segmentation task to solve
  from raw pixels alone, which is exactly what lets a small model trained
  on a small dataset (like the synthetic one this repo ships with)
  converge quickly and generalize.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

from src.models.classical import threshold_lung_mask
from src.models.unet import UNet

# "Lung window" used to normalize CT intensities before they hit the CNN.
WINDOW_LEVEL = -600.0
WINDOW_WIDTH = 1500.0


def normalize_hu(hu_slice: np.ndarray, level: float = WINDOW_LEVEL, width: float = WINDOW_WIDTH) -> np.ndarray:
    """Apply a radiological CT window and rescale to [0, 1] float32."""
    lo, hi = level - width / 2, level + width / 2
    clipped = np.clip(hu_slice, lo, hi)
    return ((clipped - lo) / (hi - lo)).astype(np.float32)


def _keep_largest_components_and_fill(mask: np.ndarray, k: int = 2, min_area: int = 30) -> np.ndarray:
    from scipy import ndimage as ndi

    labeled, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = ndi.sum(mask, labeled, index=np.arange(1, n + 1))
    order = np.argsort(sizes)[::-1]
    keep_labels = [i + 1 for i in order[:k] if sizes[i] >= min_area]
    kept = np.isin(labeled, keep_labels)
    return ndi.binary_fill_holes(kept)


@dataclasses.dataclass
class SegmentationResult:
    classical_mask: np.ndarray
    cnn_probability: np.ndarray
    fused_probability: np.ndarray
    final_mask: np.ndarray


class HybridLungSegmenter:
    def __init__(self, unet: UNet | None = None, fusion_weight: float = 0.7, device: str = "cpu"):
        """``fusion_weight`` in [0, 1] is how much the final probability map
        trusts the CNN output vs. the classical mask (1.0 = CNN only).

        The U-Net is already trained with the classical mask as an input
        channel, so it has learned to override that mask internally when
        the mask is wrong (e.g. a lung touching the body boundary makes
        thresholding fail completely, see ``classical.py``'s docstring).
        Fusing the two probability maps 50/50 at inference time can still
        drag a confident-but-correct CNN prediction below the decision
        threshold whenever the classical mask is empty at that pixel, which
        defeats the point of using a CNN at all in exactly the cases it's
        needed most. Defaulting to 0.7 keeps the classical mask as a mild,
        genuine second opinion (useful on real/out-of-distribution inputs
        the CNN wasn't trained on) without letting it veto the CNN."""
        self.device = torch.device(device)
        self.unet = (unet or UNet(in_channels=2, base_channels=16)).to(self.device)
        self.fusion_weight = fusion_weight

    def make_input(self, hu_slice: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
        classical_mask = threshold_lung_mask(hu_slice)
        norm = normalize_hu(hu_slice)
        stacked = np.stack([norm, classical_mask.astype(np.float32)], axis=0)
        tensor = torch.from_numpy(stacked).unsqueeze(0).to(self.device)  # (1, 2, H, W)
        return classical_mask, tensor

    @torch.no_grad()
    def segment(self, hu_slice: np.ndarray, threshold: float = 0.5) -> SegmentationResult:
        self.unet.eval()
        classical_mask, tensor = self.make_input(hu_slice)
        logits = self.unet(tensor)
        cnn_prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

        w = self.fusion_weight
        fused = w * cnn_prob + (1 - w) * classical_mask.astype(np.float32)
        raw_mask = fused >= threshold
        final_mask = _keep_largest_components_and_fill(raw_mask)

        return SegmentationResult(
            classical_mask=classical_mask,
            cnn_probability=cnn_prob,
            fused_probability=fused,
            final_mask=final_mask,
        )
