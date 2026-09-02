"""Run the trained hybrid segmenter on one CT slice and save an overlay.

Examples
--------
Segment a synthetic validation phantom (index 0) and compare against its
known ground truth::

    python -m src.segment --synthetic-index 0 --checkpoint outputs/unet.pt

Segment a real single-slice DICOM file (e.g. any file from a downloaded
LIDC-IDRI/LUNA16 case, or pydicom's bundled sample CT — see
``docs/DATASETS.md``)::

    python -m src.segment --dicom path/to/slice.dcm --checkpoint outputs/unet.pt

Segment every slice of a downloaded DICOM series directory::

    python -m src.segment --dicom-series path/to/series_dir --checkpoint outputs/unet.pt

All paths above (and the defaults below) are relative to this project's
root — run these commands from inside ``lung-ct-segmentation/``.
"""
from __future__ import annotations

import argparse
import os

import torch

from src.data.dicom_io import load_dicom_series, load_dicom_slice
from src.data.synthetic import generate_dataset
from src.evaluate import dice_coefficient
from src.models.hybrid import HybridLungSegmenter
from src.models.unet import UNet
from src.visualize import save_overlay, save_side_by_side


def load_segmenter(checkpoint: str | None) -> HybridLungSegmenter:
    unet = UNet(in_channels=2, base_channels=16)
    if checkpoint and os.path.exists(checkpoint):
        unet.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        print(f"loaded checkpoint from {checkpoint}")
    else:
        print("no checkpoint found - using an untrained U-Net "
              "(final mask will fall back mostly on the classical stage)")
    return HybridLungSegmenter(unet=unet)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=str, default="outputs/unet.pt")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--dicom", type=str, help="path to a single .dcm slice")
    parser.add_argument("--dicom-series", type=str, help="path to a directory of .dcm slices")
    parser.add_argument("--synthetic-index", type=int, help="index into a fresh synthetic validation set")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    segmenter = load_segmenter(args.checkpoint)

    if args.dicom:
        hu = load_dicom_slice(args.dicom)
        result = segmenter.segment(hu)
        out_path = os.path.join(args.out_dir, "dicom_overlay.png")
        save_overlay(hu, result.final_mask, out_path)
        print(f"lung area: {result.final_mask.sum()} px -> saved {out_path}")

    elif args.dicom_series:
        volume = load_dicom_series(args.dicom_series)
        mid = volume.shape[0] // 2
        hu = volume[mid]
        result = segmenter.segment(hu)
        out_path = os.path.join(args.out_dir, "dicom_series_overlay.png")
        save_overlay(hu, result.final_mask, out_path)
        print(f"segmented mid-series slice {mid}/{volume.shape[0]}, "
              f"lung area: {result.final_mask.sum()} px -> saved {out_path}")

    else:
        idx = args.synthetic_index or 0
        images, masks = generate_dataset(idx + 1, seed=1)  # seed=1 -> disjoint from training seed 0
        hu, gt = images[idx], masks[idx]
        result = segmenter.segment(hu)
        dice = dice_coefficient(result.final_mask, gt)
        out_path = os.path.join(args.out_dir, f"synthetic_{idx}_comparison.png")
        save_side_by_side(hu, gt, result.final_mask, out_path)
        print(f"synthetic sample {idx}: dice={dice:.4f} -> saved {out_path}")


if __name__ == "__main__":
    main()
