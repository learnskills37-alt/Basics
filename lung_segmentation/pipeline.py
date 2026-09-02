"""Batch pipeline: run lung segmentation over a directory of CT slice
images (png/jpg/...) and save a binary mask - and, optionally, an
overlay figure - per slice.

CLI usage:
    python -m lung_segmentation.pipeline --input data/raw/lung_nodule_dataset \\
        --output data/processed/lung_masks
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from lung_segmentation.segmentation import segment_lungs

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def segment_directory(input_dir: str | Path, output_dir: str | Path,
                       save_overlays: bool = True) -> list[dict[str, Any]]:
    """Segment every image found (recursively) under `input_dir`, saving
    a binary mask into `<output_dir>/masks/` (and, if `save_overlays`,
    an overlay PNG into `<output_dir>/overlays/`) per slice.

    Returns a list of per-file summary dicts (file, mask path,
    n_regions_found, lung_area_px).
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    (output_dir / "masks").mkdir(parents=True, exist_ok=True)
    if save_overlays:
        (output_dir / "overlays").mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in input_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        logger.warning("No images found under %s", input_dir)

    results = []
    for path in files:
        image = np.array(Image.open(path).convert("L"))
        result = segment_lungs(image)

        mask_path = output_dir / "masks" / f"{path.stem}_mask.png"
        Image.fromarray((result.mask * 255).astype(np.uint8)).save(mask_path)

        results.append({
            "file": str(path),
            "mask": str(mask_path),
            "n_regions_found": result.n_regions_found,
            "lung_area_px": int(result.mask.sum()),
        })

        if save_overlays:
            _save_overlay(image, result.mask, output_dir / "overlays" / f"{path.stem}_overlay.png")

    logger.info("Segmented %d slice(s); results written to %s", len(results), output_dir)
    return results


def _save_overlay(image: np.ndarray, mask: np.ndarray, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(image, cmap="gray")
    if mask.any():
        ax.contour(mask, colors="red", linewidths=1)
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Segment lung regions in CT slice images.")
    parser.add_argument("--input", required=True, help="Directory of CT slice images (png/jpg/...).")
    parser.add_argument("--output", required=True, help="Directory to write masks/overlays to.")
    parser.add_argument("--no-overlays", action="store_true", help="Skip saving overlay PNGs.")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = _build_arg_parser().parse_args()
    segment_directory(args.input, args.output, save_overlays=not args.no_overlays)


if __name__ == "__main__":
    main()
