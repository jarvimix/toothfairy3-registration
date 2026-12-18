"""Heavy preprocessing, run once: every case in splits.json is resampled to a common grid and saved.

Steps (the same for every case):
  1. contrast  - clip to the HU window [-1000, 2500] and rescale to [0, 1]
  2. filter    - Gaussian anti-aliasing (sigma = half the target spacing) before downsampling
  3. resample  - 0.9 mm isotropic voxels on a fixed 128 x 128 x 64 grid centred on the volume
                 (crops or pads; no labels are used, so the same step works on unseen patients)
  4. labels    - merged to 1 = mandible, 2 = left IAN canal, 3 = right IAN canal,
                 resampled with nearest-neighbour interpolation

Usage: python src/preprocess.py <dataset_dir> <out_dir> [--spacing 0.9] [--size 128 128 64] [--subsets test]
(--subsets limits the work to some splits, e.g. only the atlas and the 10 test patients; the atlas is always included)
(e.g. 0.6 mm: --spacing 0.6 --size 192 192 96, which covers the same ~115 x 115 x 58 mm region)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HU_MIN, HU_MAX = -1000.0, 2500.0
SPACING = 0.9
SIZE = (128, 128, 64)          # x, y, z
LABEL_MAP = {1: 1, 3: 2, 4: 3}  # original ToothFairy3 label -> merged label


def target_grid(img):
    """Reference image of SIZE voxels at SPACING mm, centred on the input volume."""
    centre = np.array(img.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in img.GetSize()]))
    direction = np.array(img.GetDirection()).reshape(3, 3)
    half = (np.array(SIZE) - 1) / 2 * SPACING
    origin = centre - direction @ half
    ref = sitk.Image(SIZE, sitk.sitkFloat32)
    ref.SetSpacing([SPACING] * 3)
    ref.SetOrigin(origin.tolist())
    ref.SetDirection(img.GetDirection())
    return ref


def preprocess_case(data, cid, out):
    img = sitk.ReadImage(str(data / "imagesTr" / f"{cid}_0000.nii.gz"), sitk.sitkFloat32)
    lab = sitk.ReadImage(str(data / "labelsTr" / f"{cid}.nii.gz"), sitk.sitkUInt8)
    lab.CopyInformation(img)

    img = sitk.Clamp(img, lowerBound=HU_MIN, upperBound=HU_MAX)
    img = (img - HU_MIN) / (HU_MAX - HU_MIN)
    img = sitk.SmoothingRecursiveGaussian(img, SPACING / 2)

    ref = target_grid(img)
    img_r = sitk.Resample(img, ref, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)

    lab_arr = sitk.GetArrayFromImage(lab)
    merged = np.zeros_like(lab_arr)
    for src, dst in LABEL_MAP.items():
        merged[lab_arr == src] = dst
    merged_img = sitk.GetImageFromArray(merged)
    merged_img.CopyInformation(lab)
    lab_r = sitk.Resample(merged_img, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)

    sitk.WriteImage(img_r, str(out / f"{cid}_img.nii.gz"))
    sitk.WriteImage(lab_r, str(out / f"{cid}_lab.nii.gz"))
    counts = np.bincount(sitk.GetArrayFromImage(lab_r).ravel(), minlength=4)[1:]
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--spacing", type=float, default=0.9, help="target isotropic voxel size in mm")
    ap.add_argument("--size", type=int, nargs=3, default=[128, 128, 64], help="grid size x y z (multiples of 16)")
    ap.add_argument("--subsets", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"],
                    help="splits to preprocess besides the atlas (default: all)")
    args = ap.parse_args()
    SPACING, SIZE = args.spacing, tuple(args.size)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = json.load(open("splits.json"))
    cases = [splits["atlas"]] + [c for name in args.subsets for c in splits[name]]
    for i, cid in enumerate(cases, 1):
        if (out / f"{cid}_lab.nii.gz").exists():
            continue
        counts = preprocess_case(data, cid, out)
        print(f"[{i}/{len(cases)}] {cid}  voxels mandible/L canal/R canal = {counts.tolist()}", flush=True)
    print("done")
