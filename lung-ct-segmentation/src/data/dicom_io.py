"""Loaders that turn real-world CT files into Hounsfield-Unit numpy arrays.

Two formats cover essentially every public lung-CT dataset:

- DICOM (``*.dcm``): the format LIDC-IDRI, LUNA16 and most TCIA collections
  ship in. Read with :mod:`pydicom`.
- NIfTI (``*.nii`` / ``*.nii.gz``): the format the Zenodo COVID-19-CT-Seg
  set, the Medical Segmentation Decathlon and the TCIA LCTSC challenge ship
  in. Read with :mod:`nibabel` (optional dependency).

Both loaders return a 2D or 3D ``float32`` array already converted to
Hounsfield Units, so downstream code (``src/models/classical.py``,
``src/models/hybrid.py``) never has to know which format an image came
from.
"""
from __future__ import annotations

import glob
import os
from typing import List

import numpy as np


def load_dicom_slice(path: str) -> np.ndarray:
    """Load a single DICOM file and return its pixel data in Hounsfield Units."""
    import pydicom

    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return arr * slope + intercept


def load_dicom_series(directory: str) -> np.ndarray:
    """Load every ``*.dcm`` file in ``directory`` as a stack, sorted by
    ``InstanceNumber`` (falls back to filename order if that tag is absent).

    Returns a float32 volume of shape ``(n_slices, H, W)`` in Hounsfield Units.
    """
    import pydicom

    files = sorted(glob.glob(os.path.join(directory, "*.dcm")))
    if not files:
        raise FileNotFoundError(f"No .dcm files found under {directory!r}")

    datasets = [pydicom.dcmread(f) for f in files]
    try:
        order = np.argsort([float(ds.InstanceNumber) for ds in datasets])
        datasets = [datasets[i] for i in order]
    except AttributeError:
        pass  # keep filename order

    slices = []
    for ds in datasets:
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        slices.append(arr * slope + intercept)
    return np.stack(slices, axis=0)


def load_nifti(path: str) -> np.ndarray:
    """Load a NIfTI CT volume (already in Hounsfield Units by convention)."""
    import nibabel as nib

    img = nib.load(path)
    data = np.asarray(img.dataobj, dtype=np.float32)
    # nibabel returns (H, W, n_slices) for most lung-CT NIfTI files; move the
    # slice axis to the front so callers always get (n_slices, H, W).
    if data.ndim == 3:
        data = np.moveaxis(data, -1, 0)
    return data


def list_dicom_series_dirs(root: str) -> List[str]:
    """Find directories under ``root`` that directly contain .dcm files."""
    return sorted(
        {os.path.dirname(p) for p in glob.glob(os.path.join(root, "**", "*.dcm"), recursive=True)}
    )
