"""Additional metrics on the common 0.3 mm grid, for the paper: what kind of error each method makes.

For every test patient and method (same transforms and same scoring region as evaluate_fullres.py):
  - per structure (mandible, left canal, right canal):
      precision = |pred ∩ gt| / |pred|   (how much of the transferred label is correct)
      recall    = |pred ∩ gt| / |gt|     (how much of the true structure is found)
      ASSD      = average symmetric surface distance in mm (typical boundary error; HD95 is the worst 5 %)
      volume ratio = |pred| / |gt|       (< 1: structure too thin or partly missing)
  - deformation quality of the whole transform (patient -> atlas), on the patient's 0.9 mm grid inside
    the scoring region:
      folding % = voxels with Jacobian determinant <= 0 (physically impossible folding)
      SDlogJ    = standard deviation of log(Jacobian determinant), the Learn2Reg smoothness measure
                  (0 for an affine transform; larger = more irregular local expansion/compression)

Usage (from the repo root):
  python src/extra_metrics.py --raw <dataset_dir> --out results/common_grid_03mm/test_extra_metrics.csv
Rerunning only computes the (patient, method) pairs missing from the output file.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_fullres import RES, STRUCTURES, build_transforms, crop_to_mask, load_models  # noqa: E402


def surface_distances(a, b, spacing):
    """Distances (mm) from the surface of a to b and from the surface of b to a."""
    out = []
    for x, y in ((a, b), (b, a)):
        xi, yi = sitk.GetImageFromArray(x.astype(np.uint8)), sitk.GetImageFromArray(y.astype(np.uint8))
        xi.SetSpacing(spacing), yi.SetSpacing(spacing)
        dist = sitk.GetArrayFromImage(sitk.Abs(sitk.SignedMaurerDistanceMap(yi, False, False, True)))
        out.append(dist[sitk.GetArrayFromImage(sitk.LabelContour(xi)).astype(bool)])
    return np.concatenate(out)


def overlap_metrics(pred, gt, mask, spacing):
    row = {}
    for k, name in STRUCTURES.items():
        a, b = (gt == k) & mask, (pred == k) & mask
        inter, n_gt, n_pred = (a & b).sum(), a.sum(), b.sum()
        row[f"dice_{name}"] = 2 * inter / (n_gt + n_pred) if n_gt + n_pred else np.nan
        row[f"precision_{name}"] = inter / n_pred if n_pred else np.nan
        row[f"recall_{name}"] = inter / n_gt if n_gt else np.nan
        row[f"volratio_{name}"] = n_pred / n_gt if n_gt else np.nan
        row[f"assd_{name}"] = float(surface_distances(a, b, spacing).mean()) if n_gt and n_pred else np.nan
    return row


def jacobian_determinant(field):
    """det(I + du/dp) of a SimpleITK displacement field, in physical coordinates.

    (SimpleITK's DisplacementFieldJacobianDeterminant differentiates along the index axes and ignores the
    image direction, which is wrong for our grids with a flipped y axis.)"""
    d = sitk.GetArrayFromImage(field)                                     # (z, y, x, 3), components x y z
    grads = np.gradient(d, axis=(2, 1, 0))                                # d/d index x, y, z
    g_idx = np.stack(grads, axis=-1)                                      # (..., component, index axis)
    to_idx = np.linalg.inv(np.array(field.GetDirection()).reshape(3, 3) @ np.diag(field.GetSpacing()))
    g = g_idx @ to_idx                                                    # du/dp (chain rule)
    return np.linalg.det(g + np.eye(3))


def jacobian_metrics(tx, grid, region):
    """Folding % and SDlogJ of transform tx sampled on the image grid `grid`, inside the boolean `region`."""
    field = sitk.TransformToDisplacementField(tx, sitk.sitkVectorFloat64, grid.GetSize(), grid.GetOrigin(),
                                              grid.GetSpacing(), grid.GetDirection())
    jac = jacobian_determinant(field)[region]
    return {"folding_pct": 100.0 * float((jac <= 0).mean()),
            "sdlogj": float(np.log(np.clip(jac, 1e-9, None)).std())}


def summarize(csv_path):
    """Mean ± standard deviation per method -> summary_extra_metrics.csv next to the per-patient file."""
    import pandas as pd
    d = pd.read_csv(csv_path)
    order = list(dict.fromkeys(d["method"]))
    cols = [c for c in d.columns if c not in ("fixed", "method")]
    rows = []
    for m in order:
        g = d[d["method"] == m]
        rows.append({"method": m, **{c: f"{g[c].mean():.3f} ± {g[c].std(ddof=1):.3f}" for c in cols}})
    pd.DataFrame(rows).to_csv(Path(csv_path).parent / "summary_extra_metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, help="ToothFairy3 folder with labelsTr/")
    p.add_argument("--splits", default="splits.json")
    p.add_argument("--out", default="results/common_grid_03mm/test_extra_metrics.csv")
    args = p.parse_args()
    torch.set_num_threads(2)
    splits = json.load(open(args.splits))
    atlas = splits["atlas"]
    models = load_models(atlas)
    methods = {"Affine pre-alignment", "Classical (B-spline)"} | {n for r in models.values() for n in r}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for r in csv.DictReader(open(out)):
            done.setdefault(r["fixed"], set()).add(r["method"])
    for cid in splits["test"]:
        need = methods - done.get(cid, set())
        if not need:
            continue
        t0 = time.time()
        P, AL, transforms, mask_img = build_transforms(cid, atlas, args.raw, models, need)
        crop = crop_to_mask(mask_img)
        P_c, mask = crop(P), sitk.GetArrayFromImage(crop(mask_img)).astype(bool)
        gt = sitk.GetArrayFromImage(P_c)
        # Jacobians on the patient's 0.9 mm grid, inside the scoring region shrunk by 2 voxels (no edge effects)
        grid = sitk.ReadImage(f"{RES['0.9'][0]}/{cid}_img.nii.gz", sitk.sitkFloat32)
        region = sitk.BinaryErode(sitk.Resample(mask_img, grid, sitk.Transform(), sitk.sitkNearestNeighbor, 0),
                                  [2, 2, 2])
        region = sitk.GetArrayFromImage(region).astype(bool)
        rows = []
        for name, tx in transforms.items():
            pred = sitk.GetArrayFromImage(sitk.Resample(AL, P_c, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8))
            row = {"fixed": cid, "method": name}
            row.update(overlap_metrics(pred, gt, mask, P.GetSpacing()))
            row.update(jacobian_metrics(tx, grid, region))
            rows.append(row)
        new = not out.exists()
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"{cid} done ({time.time() - t0:.0f}s)", flush=True)
    summarize(out)
