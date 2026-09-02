# Datasets

## Why this project ships with a synthetic phantom dataset

This code runs in a sandboxed environment whose outbound network access is
limited to an allow-list (PyPI/npm/GitHub and a few infra domains). None of
the real public lung-CT hosts below are reachable from it — direct requests
to `zenodo.org`, `kaggle.com`, `physionet.org`,
`services.cancerimagingarchive.net`, `data.mendeley.com`, and `figshare.com`
all fail at the network layer (`CONNECT tunnel failed, response 403`)
regardless of authentication. There is no dataset that can be auto-downloaded
here; guessing at direct file URLs for a blocked host wouldn't fix that.

So `src/data/synthetic.py` generates paired (CT slice, ground-truth lung
mask) phantoms instead: an elliptical torso, two randomised lung fields at
the correct air-range Hounsfield Units, a spine fragment, vessel-like bright
specks inside the lungs, and scanner noise (see that file's docstring for
the exact generative model). This is what the model in this repo is trained
and evaluated on. It is clearly **not** a substitute for validating on real
patient data — it exists so the pipeline (thresholding stage, U-Net stage,
fusion, metrics, training loop) has something concrete to run against inside
this sandbox and so its correctness can be checked quantitatively (Dice/IoU
against known ground truth).

Everything in `src/` is written against real data formats (DICOM via
`pydicom`, NIfTI via `nibabel`) and takes a `--dicom` / `--dicom-series`
path, so once you have real data on a machine with normal internet access,
you point the same code at it — nothing about the model or the pipeline
needs to change. See "Using a real dataset" below.

## Public lung-CT datasets with segmentation ground truth

| Dataset | Format | Size | Access | Notes |
|---|---|---|---|---|
| **LIDC-IDRI** | DICOM | ~125 GB, 1,018 patients | Free, via [NBIA Data Retriever](https://www.cancerimagingarchive.net/collection/lidc-idri/) | Nodule annotations (4 radiologists), not full lung masks out of the box — pair with automatic lung segmentation (e.g. LUNA16's masks) or run this repo's classical stage first. |
| **LUNA16** | MHD/RAW (derived from a 888-scan LIDC-IDRI subset) | ~60 GB | Free, [luna16.grand-challenge.org](https://luna16.grand-challenge.org/Data/) | Ships pre-computed lung segmentation masks (`seg-lungs-LUNA16/`) — the most direct drop-in for this project's task. |
| **COVID-19-CT-Seg (Zenodo, Ma et al.)** | NIfTI | ~1.5 GB, 20 volumes | Free, no login, [zenodo.org/record/3757476](https://zenodo.org/record/3757476) | Left lung / right lung / infection masks included directly — no separate lung-mask source needed. |
| **Medical Segmentation Decathlon — Task06_Lung** | NIfTI | ~2 GB, 96 volumes | Free, [medicaldecathlon.com](http://medicaldecathlon.com/) | Tumor masks, not full lung parenchyma masks; useful once you already have a lung mask and want a harder nodule/tumor task. |
| **TCIA LCTSC (Lung CT Segmentation Challenge 2017)** | DICOM + RTSTRUCT | ~4 GB, 60 patients | Free, [TCIA collection page](https://www.cancerimagingarchive.net/collection/lctsc/) | Full organ contours: lung (L/R), heart, esophagus, spinal cord. |

All of the above require downloading from outside this sandbox; do that on
your own machine, then run this repo's `src/segment.py` or a training run
against the local files.

## Using a real dataset with this pipeline

```bash
cd lung-ct-segmentation

# a single DICOM slice (e.g. one file out of a LIDC-IDRI/LUNA16 case)
python -m src.segment --dicom /path/to/slice.dcm --checkpoint outputs/unet.pt

# an entire DICOM series directory (one patient scan)
python -m src.segment --dicom-series /path/to/series_dir --checkpoint outputs/unet.pt
```

For NIfTI volumes (COVID-19-CT-Seg, MSD, LCTSC-derived), load with
`src.data.dicom_io.load_nifti(path)` — it returns a `(n_slices, H, W)`
Hounsfield-Unit array; feed any slice through
`HybridLungSegmenter.segment(...)` the same way `src/segment.py` does for
DICOM.

To actually **train** on a real dataset instead of the synthetic phantoms,
replace `LungPhantomDataset` in `src/data/dataset.py` with a Dataset that
reads (image, mask) pairs from the downloaded files (LUNA16's
`seg-lungs-LUNA16/` masks or the Zenodo set's `Lung_Mask/` masks are already
segmentation-ready) — `src/train.py`'s training loop, loss, and checkpoint
logic need no changes since they only depend on `(x, y)` batches of the
same `(2, H, W)` / `(1, H, W)` shape the phantom dataset produces.

## A real (if not lung-labeled) CT slice for a quick sanity check

`pydicom` ships a small real, anonymized CT DICOM file as test data (no
network access needed beyond `pip install pydicom`, which already happened
when you installed `requirements.txt`):

```python
import pydicom
print(pydicom.data.get_testdata_file("CT_small.dcm"))
```

`src/segment.py --dicom <that path>` will run the full hybrid pipeline on
it end-to-end (real DICOM → HU conversion → thresholding → U-Net → fused
mask → overlay PNG) as a smoke check that the DICOM I/O path decodes real
scanner pixel data and tags correctly. Treat this as an **I/O check only**,
not a segmentation-quality check: this file carries no `BodyPartExamined`
tag, is not confirmed to be a lung-level axial slice, and the model was
trained only on the synthetic phantoms, so it's out-of-distribution either
way. Running it produces a boundary traced around the outer body/couch
region rather than lungs (see `outputs/dicom_overlay.png`) — a good,
honest illustration of how a hybrid segmenter trained on one distribution
degrades on another, and exactly why the Dice numbers in the README are
scoped to the synthetic validation set rather than claimed as general
accuracy. Use a real chest CT slice from `docs/DATASETS.md`'s dataset list
(or retrain on one, per "Using a real dataset" above) to evaluate this
pipeline the way it's meant to be evaluated.
