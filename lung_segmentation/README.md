# Lung Region Segmentation

Segments the lung fields out of chest CT slice images, using a classical
(non-deep-learning) image-processing pipeline: Otsu thresholding to
isolate air-filled tissue, border-clearing to drop the surrounding air,
connected-component analysis to keep the two largest interior regions,
hole-filling (to keep nodules/vessels inside the lungs), and morphological
smoothing of the boundary.

## Dataset

Built against the Kaggle **Lung Nodule Dataset**:
https://www.kaggle.com/datasets/ucimachinelearning/lung-nodule-dataset

To download it you'll need a Kaggle account and API credentials (see
https://www.kaggle.com/docs/api) — either a `~/.kaggle/kaggle.json` file
or the `KAGGLE_USERNAME` / `KAGGLE_KEY` environment variables — plus the
`kagglehub` package (in `requirements.txt`):

```bash
python -m lung_segmentation.data.download
```

This downloads the dataset via `kagglehub` into the local kagglehub
cache and prints the path it was extracted to. If credentials/network
access aren't available, it automatically falls back to writing a small
set of synthetic, chest-CT-like PNG slices to `data/raw/synthetic_ct/` so
the rest of the pipeline can still be run and tested offline.

## Usage

```python
import numpy as np
from PIL import Image
from lung_segmentation.segmentation import segment_lungs

image = np.array(Image.open("path/to/slice.png").convert("L"))
result = segment_lungs(image)

result.mask          # bool array, True inside the segmented lung regions
result.lung_image     # original image with everything outside the mask zeroed out
result.n_regions_found  # 0, 1, or 2
```

To batch-process a whole directory of slice images and write out masks
and overlay figures:

```bash
python -m lung_segmentation.pipeline --input data/raw/lung_nodule_dataset \
    --output data/processed/lung_masks
```

This writes `<output>/masks/<name>_mask.png` (binary mask) and
`<output>/overlays/<name>_overlay.png` (original slice with the lung
boundary outlined in red) for every image found under `--input`. Pass
`--no-overlays` to skip the overlay figures.

## How it works

See [`segmentation.py`](segmentation.py) for the full algorithm; in short,
per 2D slice:

1. **Threshold** — Otsu's method finds a split between low-intensity
   (air / lung parenchyma) and high-intensity (soft tissue, bone)
   pixels; keep the low-intensity ones.
2. **Clear border** — drop any region touching the image edge (the
   surrounding air and scanner bed are dark too, but always touch the
   border, unlike the lungs).
3. **Remove small objects** — discard tiny speckle regions before
   ranking by size.
4. **Keep the largest regions** — label connected components and keep
   the `n_lungs` (default 2) largest ones.
5. **Fill holes** — nodules, vessels and bronchi inside a lung are
   brighter than air and would otherwise appear as holes in the mask.
6. **Morphological closing/opening** — smooths the mask boundary.

This threshold-based approach is fast, needs no training data or GPU,
and works well on the roughly-windowed 8-bit slice images that datasets
like this one ship as PNG/JPEG. It won't handle pathology that fills the
whole lung with tissue-density opacity (e.g. severe consolidation) as
well as a trained deep model would — for that, this same
`LungSegmentationResult` interface could be swapped out for a U-Net or
similar without touching `pipeline.py`.

## Tests

```bash
pytest tests/test_lung_segmentation.py
```

Tests run against deterministic synthetic slices (see
`lung_segmentation/data/download.py:_synthetic_ct_slice`), so they need
no dataset download or Kaggle credentials.
