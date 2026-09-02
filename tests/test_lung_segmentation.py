"""Tests for the lung segmentation pipeline, using deterministic
synthetic CT slices so no dataset download / Kaggle credentials are
needed.
"""
import numpy as np
import pytest

from lung_segmentation.data.download import _synthetic_ct_slice, generate_synthetic_dataset
from lung_segmentation.segmentation import segment_lungs


@pytest.fixture
def synthetic_slice():
    rng = np.random.default_rng(0)
    return _synthetic_ct_slice(256, rng)


def test_segment_lungs_finds_two_regions(synthetic_slice):
    result = segment_lungs(synthetic_slice)
    assert result.n_regions_found == 2
    assert result.mask.shape == synthetic_slice.shape
    assert result.mask.dtype == bool


def test_segment_lungs_mask_covers_dark_regions(synthetic_slice):
    result = segment_lungs(synthetic_slice)
    assert result.mask.sum() > 0
    assert synthetic_slice[result.mask].mean() < 100


def test_segment_lungs_ignores_body_and_background(synthetic_slice):
    result = segment_lungs(synthetic_slice)
    corner = result.mask[:20, :20]  # outside the body entirely
    assert not corner.any()
    center = result.mask[123:133, 123:133]  # mediastinum, between the two lungs
    assert not center.any()


def test_segment_lungs_lung_image_zeroes_outside_mask(synthetic_slice):
    result = segment_lungs(synthetic_slice)
    assert np.all(result.lung_image[~result.mask] == 0)
    assert np.array_equal(result.lung_image[result.mask], synthetic_slice[result.mask])


def test_segment_lungs_handles_blank_image():
    blank = np.zeros((64, 64), dtype=np.uint8)
    result = segment_lungs(blank)
    assert result.mask.sum() == 0
    assert result.n_regions_found == 0


def test_segment_lungs_rejects_non_2d_input():
    with pytest.raises(ValueError):
        segment_lungs(np.zeros((8, 8, 3)))


def test_generate_synthetic_dataset(tmp_path):
    out = generate_synthetic_dataset(tmp_path / "ct", n_slices=3, size=64)
    files = sorted(out.glob("*.png"))
    assert len(files) == 3
