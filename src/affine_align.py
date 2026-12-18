"""Affine pre-alignment of every preprocessed scan to the atlas (run once, after preprocess.py).

VoxelMorph-style networks refine local deformations and assume the scans are already roughly
aligned (Learn2Reg data is distributed affinely pre-aligned for the same reason). Each case is
registered to the atlas with an affine transform (Mattes MI, bone-mask restricted metric) and
resampled onto the atlas grid; labels are resampled with nearest-neighbour interpolation.
The transform is saved as <case>_affine.tfm (used by evaluate_fullres.py).

Usage (from the repo root): python src/affine_align.py data/preprocessed data/preprocessed_affine [--subsets test]
Resumable: cases that already exist in the output folder are skipped.
"""
import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registration import bone_mask, initial_transform, _method  # noqa: E402


def affine_to_atlas(fixed, moving):
    init = initial_transform(fixed, moving, "fourier")
    aff = sitk.AffineTransform(3)
    aff.SetCenter(init.GetCenter())
    aff.SetTranslation(init.GetTranslation())
    R = _method(bone_mask(fixed))
    R.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 200)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetInitialTransform(aff, inPlace=True)
    R.Execute(fixed, moving)
    return aff


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--subsets", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"],
                    help="splits to align (default: all)")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = json.load(open("splits.json"))
    atlas = splits["atlas"]
    fi = sitk.ReadImage(str(src / f"{atlas}_img.nii.gz"), sitk.sitkFloat32)
    fl = sitk.ReadImage(str(src / f"{atlas}_lab.nii.gz"), sitk.sitkUInt8)
    for suffix in ("img", "lab"):
        shutil.copy(src / f"{atlas}_{suffix}.nii.gz", out / f"{atlas}_{suffix}.nii.gz")
    F = sitk.GetArrayFromImage(fl) == 1

    log_path = out / "affine_log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["case", "dice_mandible_before", "dice_mandible_after", "seconds"])

    cases = [c for name in args.subsets for c in splits[name]]
    for i, cid in enumerate(cases, 1):
        if (out / f"{cid}_lab.nii.gz").exists():
            continue
        t0 = time.time()
        mi = sitk.ReadImage(str(src / f"{cid}_img.nii.gz"), sitk.sitkFloat32)
        ml = sitk.ReadImage(str(src / f"{cid}_lab.nii.gz"), sitk.sitkUInt8)
        aff = affine_to_atlas(fi, mi)
        mi_a = sitk.Resample(mi, fi, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        ml_a = sitk.Resample(ml, fl, aff, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        before = dice(F, sitk.GetArrayFromImage(sitk.Resample(ml, fl, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) == 1)
        after = dice(F, sitk.GetArrayFromImage(ml_a) == 1)
        sitk.WriteImage(mi_a, str(out / f"{cid}_img.nii.gz"))
        sitk.WriteImage(ml_a, str(out / f"{cid}_lab.nii.gz"))
        sitk.WriteTransform(aff, str(out / f"{cid}_affine.tfm"))   # kept for full-resolution evaluation
        writer.writerow([cid, round(before, 4), round(after, 4), round(time.time() - t0, 1)])
        log.flush()
        print(f"[{i}/{len(cases)}] {cid}: mandible Dice with atlas {before:.3f} -> {after:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    print("done")
