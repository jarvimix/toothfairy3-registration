"""Evaluate the trained network on the atlas -> patient pairs of a split (default: test).

Usage (from the repo root):
  python src/evaluate.py --model models/best_06_dice.pt --data data/preprocessed_06_affine --split test \
      --out results/voxelmorph_06mm_40/dice_test.csv
The volume size is read from the data, so the same script evaluates the 0.9 mm and the 0.6 mm models.

Metrics per pair: Dice and HD95 (mm) for mandible, left and right IAN canal, % folding
(voxels with Jacobian determinant <= 0) and runtime. HD95 and folding use SimpleITK, like the classical method.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from dataset import load_case
from model import VoxelMorph
from train import STRUCTURES, pick_device


def hd95(fixed_mask, warped_mask, spacing):
    if not fixed_mask.any() or not warped_mask.any():
        return float("nan")
    a, b = sitk.GetImageFromArray(fixed_mask.astype(np.uint8)), sitk.GetImageFromArray(warped_mask.astype(np.uint8))
    a.SetSpacing(spacing)
    b.SetSpacing(spacing)
    da = sitk.GetArrayFromImage(sitk.Abs(sitk.SignedMaurerDistanceMap(a, False, False, True)))
    db = sitk.GetArrayFromImage(sitk.Abs(sitk.SignedMaurerDistanceMap(b, False, False, True)))
    sa = sitk.GetArrayFromImage(sitk.LabelContour(a)).astype(bool)
    sb = sitk.GetArrayFromImage(sitk.LabelContour(b)).astype(bool)
    return float(np.percentile(np.concatenate([db[sa], da[sb]]), 95))


def folding_percent(u, spacing):
    """u: displacement (3, D, H, W) in voxels, channel order z, y, x -> % voxels with det(J) <= 0."""
    disp_mm = np.stack([u[2] * spacing[0], u[1] * spacing[1], u[0] * spacing[2]], axis=-1)  # (D,H,W,3) x,y,z
    field = sitk.GetImageFromArray(disp_mm.astype(np.float64), isVector=True)
    field.SetSpacing(spacing)
    jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field))
    return float(100 * (jac <= 0).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/best.pt")
    p.add_argument("--data", default="data/preprocessed_affine")
    p.add_argument("--splits", default="splits.json")
    p.add_argument("--split", default="test")
    p.add_argument("--int-steps", type=int, default=7)
    p.add_argument("--out", default="results/test_dl.csv")
    args = p.parse_args()

    device = pick_device()
    splits = json.load(open(args.splits))
    atlas = splits["atlas"]
    spacing = sitk.ReadImage(f"{args.data}/{atlas}_img.nii.gz").GetSpacing()

    mi, ml = load_case(args.data, atlas)
    model = VoxelMorph(mi.shape, args.int_steps).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()
    m = torch.from_numpy(mi)[None, None].to(device)
    mlab = torch.from_numpy(ml)[None, None].to(device)

    rows = []
    for cid in splits[args.split]:
        fi, fl = load_case(args.data, cid)
        f = torch.from_numpy(fi)[None, None].to(device)
        with torch.no_grad():
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            _, u = model(m, f)
            warped = model.warp_labels(mlab, u)
            if device.type == "cuda":
                torch.cuda.synchronize()
            runtime = time.time() - t0
        w = warped[0, 0].cpu().numpy()
        row = {"fixed": cid, "moving": atlas, "runtime_s": runtime,
               "folding_pct": folding_percent(u[0].cpu().numpy(), spacing)}
        for k, name in STRUCTURES.items():
            a, b = fl == k, w == k
            s = a.sum() + b.sum()
            row[f"dice_{name}"] = float(2 * (a & b).sum() / s) if s else float("nan")
            row[f"hd95_{name}"] = hd95(a, b, spacing)
        rows.append(row)
        print(f"{cid}: mandible {row['dice_mandible']:.3f} L {row['dice_L_canal']:.3f} R {row['dice_R_canal']:.3f} "
              f"fold {row['folding_pct']:.2f}% {runtime:.2f}s", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\nmean ± std:")
    for key in rows[0]:
        if key in ("fixed", "moving"):
            continue
        v = np.array([r[key] for r in rows], dtype=float)
        print(f"  {key:18s} {np.nanmean(v):.3f} ± {np.nanstd(v):.3f}")


if __name__ == "__main__":
    main()
