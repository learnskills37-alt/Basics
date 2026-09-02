# Lung CT Segmentation (Hybrid Classical + Deep Learning)

Segments lung regions from axial CT slices with a **hybrid** pipeline:
classical Hounsfield-Unit thresholding + morphology (stage 1) feeds a
compact **U-Net** (stage 2) as an extra input channel, and the two
probability maps are fused and cleaned up morphologically at inference
time. Works with real DICOM/NIfTI CT files (`src/data/dicom_io.py`) and
ships with a synthetic phantom dataset so the whole pipeline is trainable
and testable offline — see **"On the dataset"** below for why.

```
HU slice --> [threshold + morphology]  (stage 1: classical, no training) ---\
          \                                                                  v
           --> [HU windowing/normalize] --> concat(2ch) --> [U-Net] --> sigmoid  (stage 2: CNN)
                                                                              \
                                              fuse with classical mask (0.7/0.3) --> post-process --> final mask
```

Why hybrid: pure thresholding needs no training data but fails whenever a
lung touches the body/table boundary or contains non-air-density pathology.
A CNN trained from scratch on little data can drift into implausible
shapes. Feeding the CNN the classical mask as a shape prior — and cleaning
its output with the same morphological rules — lets a small model trained
on a small dataset converge fast and stay anatomically sane. See
`src/models/hybrid.py`'s docstring for the full rationale, including a
real bug this design surfaced and fixed (a naive 50/50 fusion silently
losing to an empty classical mask on lungs that touch the body boundary —
now a regression test in `tests/test_smoke.py`).

## On the dataset

This code runs in a sandboxed environment whose outbound network access is
restricted to an allow-list; direct connections to the real public lung-CT
hosts (Zenodo, Kaggle, TCIA, PhysioNet, Mendeley) are all blocked at the
network layer here. So this repo ships a **synthetic phantom generator**
(`src/data/synthetic.py`) that produces paired (CT slice, ground-truth lung
mask) axial slices in real Hounsfield Units, and the pipeline is trained
and evaluated on that. Every I/O path is written against real formats
(DICOM via `pydicom`, NIfTI via `nibabel`), so pointing this at a real
downloaded dataset needs no code changes — see
[`docs/DATASETS.md`](docs/DATASETS.md) for the dataset catalog (LIDC-IDRI,
LUNA16, the Zenodo COVID-19-CT-Seg set, the Medical Segmentation
Decathlon, TCIA LCTSC) and exact instructions for plugging one in once you
have it locally.

## Quickstart

```bash
cd lung-ct-segmentation
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# train stage 2 (U-Net) on the synthetic phantom dataset
python -m src.train --epochs 25 --n-train 160 --n-val 40

# run the trained hybrid pipeline on a fresh synthetic validation sample
# (saves outputs/synthetic_0_comparison.png: CT | ground truth | prediction)
python -m src.segment --synthetic-index 0

# run it on a real DICOM slice (any file from a downloaded LIDC-IDRI/LUNA16
# case, or the tiny real CT slice pydicom ships as test data — see
# docs/DATASETS.md)
python -m src.segment --dicom path/to/slice.dcm
```

## Results (synthetic validation set, 25 epochs, 160 train / 40 val phantoms)

```
epoch   1/25  train_loss=1.0874  val_dice=0.3577
epoch   5/25  train_loss=0.6876  val_dice=0.9949
epoch  10/25  train_loss=0.3920  val_dice=0.9988
epoch  25/25  train_loss=0.0629  val_dice=0.9997
```

Stage 1 (classical thresholding) alone already gets ~0.7+ mean Dice on
this synthetic set (see `tests/test_smoke.py`); the U-Net stage pushes
that to ~0.9997 and, per the regression test above, recovers cases where
stage 1 fails completely. Synthetic phantoms are considerably cleaner than
real chest CT (no pleural effusion, motion artifact, or pathology density
overlapping air), so these numbers should be read as "the pipeline is
correctly wired and learns" rather than as a claim about real-world
accuracy — validate on a real dataset (`docs/DATASETS.md`) before drawing
any clinical conclusion.

## Project layout

```
docs/DATASETS.md            real public lung-CT dataset catalog + how to plug one in
src/data/synthetic.py       synthetic CT phantom + ground-truth mask generator
src/data/dicom_io.py        DICOM (pydicom) / NIfTI (nibabel) loaders -> Hounsfield Units
src/data/dataset.py         PyTorch Dataset wrapping the phantoms for training
src/models/classical.py     stage 1: HU thresholding + morphology
src/models/unet.py          stage 2: compact 2D U-Net
src/models/hybrid.py        HybridLungSegmenter: fuses stage 1 + stage 2, post-processes
src/train.py                CLI: train the U-Net on the synthetic dataset
src/evaluate.py             Dice / IoU / precision / recall
src/segment.py               CLI: run the trained pipeline on one image, save an overlay
src/visualize.py            overlay / side-by-side PNG rendering (no matplotlib needed)
tests/test_smoke.py         offline end-to-end tests, incl. a fusion-bug regression test
```

## Running tests

```bash
cd lung-ct-segmentation
pytest tests/
```
