"""PyTorch Dataset wrapping the synthetic phantoms for training stage 2
(the U-Net) of the hybrid segmenter.

Each sample's input already includes the classical threshold mask as a
second channel (see ``src/models/hybrid.py::HybridLungSegmenter.make_input``),
so the CNN is trained on exactly the same 2-channel representation it sees
at inference time.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.synthetic import generate_dataset
from src.models.classical import threshold_lung_mask
from src.models.hybrid import normalize_hu


class LungPhantomDataset(Dataset):
    def __init__(self, n_samples: int, size: int = 128, seed: int = 0):
        images, masks = generate_dataset(n_samples, size=size, seed=seed)
        self.images = images
        self.masks = masks

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        hu_slice = self.images[idx]
        gt_mask = self.masks[idx]

        classical_mask = threshold_lung_mask(hu_slice)
        norm = normalize_hu(hu_slice)
        x = np.stack([norm, classical_mask.astype(np.float32)], axis=0)
        y = gt_mask.astype(np.float32)[None, ...]

        return torch.from_numpy(x), torch.from_numpy(y)
