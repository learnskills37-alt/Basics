"""Fast, offline end-to-end sanity tests (no training, no network)."""
from __future__ import annotations

import numpy as np
import torch

from src.data.synthetic import generate_phantom, generate_dataset
from src.evaluate import dice_coefficient, iou_score, precision_recall
from src.models.classical import threshold_lung_mask
from src.models.hybrid import HybridLungSegmenter, normalize_hu
from src.models.unet import UNet


def test_phantom_has_two_plausible_lung_regions():
    p = generate_phantom(size=96, rng=np.random.default_rng(0))
    assert p.image.shape == (96, 96)
    assert p.mask.shape == (96, 96)
    # lungs should cover a physiologically plausible fraction of the slice
    frac = p.mask.mean()
    assert 0.05 < frac < 0.35


def test_generate_dataset_shapes():
    images, masks = generate_dataset(5, size=64, seed=1)
    assert images.shape == (5, 64, 64)
    assert masks.shape == (5, 64, 64)
    assert masks.dtype == bool


def test_classical_threshold_achieves_reasonable_dice_on_synthetic_data():
    images, masks = generate_dataset(10, size=128, seed=2)
    dices = [dice_coefficient(threshold_lung_mask(images[i]), masks[i]) for i in range(10)]
    assert np.mean(dices) > 0.7


def test_normalize_hu_range():
    hu = np.array([-2000.0, -600.0, 2000.0], dtype=np.float32)
    norm = normalize_hu(hu)
    assert norm.min() >= 0.0 and norm.max() <= 1.0
    assert np.isclose(norm[1], 0.5, atol=0.05)  # window level maps to ~0.5


def test_unet_forward_pass_shape():
    model = UNet(in_channels=2, base_channels=8)
    x = torch.zeros((2, 2, 64, 64))
    y = model(x)
    assert y.shape == (2, 1, 64, 64)


def test_hybrid_segmenter_end_to_end_shape_and_metrics():
    images, masks = generate_dataset(1, size=128, seed=3)
    hu, gt = images[0], masks[0]

    segmenter = HybridLungSegmenter(unet=UNet(in_channels=2, base_channels=8))
    result = segmenter.segment(hu)

    assert result.final_mask.shape == hu.shape
    assert result.cnn_probability.shape == hu.shape

    dice = dice_coefficient(result.final_mask, gt)
    iou = iou_score(result.final_mask, gt)
    precision, recall = precision_recall(result.final_mask, gt)
    for metric in (dice, iou, precision, recall):
        assert 0.0 <= metric <= 1.0


def test_hybrid_overrides_a_fully_failed_classical_stage():
    """Regression test: seed=1, sample index 2 is a phantom where both
    lungs happen to touch the body/border boundary, which makes the
    classical threshold stage return an empty mask entirely (a documented,
    realistic failure mode - see classical.py's docstring). A hybrid
    segmenter whose fusion trusts a confident CNN more than an empty
    classical mask should still recover the lungs; fusion_weight=0.5 would
    cap the fused probability at ~0.5 and fail exactly like the classical
    stage alone, which is the bug this test guards against.
    """
    images, masks = generate_dataset(3, size=128, seed=1)
    hu, gt = images[2], masks[2]

    classical_mask = threshold_lung_mask(hu)
    assert classical_mask.sum() == 0  # confirms this fixture is the failure case

    unet = UNet(in_channels=2, base_channels=16)
    # a few overfit steps on this single sample stand in for a trained checkpoint
    x = torch.from_numpy(np.stack([normalize_hu(hu), classical_mask.astype(np.float32)])).unsqueeze(0)
    y = torch.from_numpy(gt.astype(np.float32))[None, None]
    optimizer = torch.optim.Adam(unet.parameters(), lr=1e-2)
    bce = torch.nn.BCEWithLogitsLoss()
    for _ in range(60):
        optimizer.zero_grad()
        loss = bce(unet(x), y)
        loss.backward()
        optimizer.step()

    segmenter = HybridLungSegmenter(unet=unet, fusion_weight=0.7)
    result = segmenter.segment(hu)
    assert dice_coefficient(result.final_mask, gt) > 0.9


def test_one_training_step_reduces_loss():
    """Sanity-check the training loop actually learns (mini overfit test)."""
    from src.data.dataset import LungPhantomDataset
    from src.train import soft_dice_loss
    import torch.nn as nn

    ds = LungPhantomDataset(4, size=64, seed=4)
    x = torch.stack([ds[i][0] for i in range(4)])
    y = torch.stack([ds[i][1] for i in range(4)])

    model = UNet(in_channels=2, base_channels=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    bce = nn.BCEWithLogitsLoss()

    def step_loss():
        logits = model(x)
        return (bce(logits, y) + soft_dice_loss(logits, y)).item()

    before = step_loss()
    for _ in range(15):
        optimizer.zero_grad()
        logits = model(x)
        loss = bce(logits, y) + soft_dice_loss(logits, y)
        loss.backward()
        optimizer.step()
    after = step_loss()

    assert after < before
