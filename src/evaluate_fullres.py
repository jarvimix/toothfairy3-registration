"""Evaluate every method on the ORIGINAL 0.3 mm grid of the test patients (common-grid comparison).

Why: Dice of thin structures depends on the voxel size, so Dice at 0.9 mm and at 0.6 mm are not directly
comparable. Here every method's transform is applied to the full-resolution (0.3 mm) atlas labels and the
result is compared with each patient's full-resolution labels, on the same grid and the same region.

Transform chain for a network (all in physical coordinates, mm):
  patient point p --A^-1--> atlas grid point x --(x + u(x))--> atlas point   (labels sampled there)
  A  = affine pre-alignment (affine_align.py: atlas grid -> patient). Read from <case>_affine.tfm if
       affine_align.py saved it; otherwise recomputed and refined (mean squares) against the stored
       affine-aligned image (the original multi-threaded MI run is not bit-for-bit repeatable)
  u  = network displacement on the atlas grid, voxels (z, y, x) -> mm via spacing and direction
Classical method: its affine + B-spline transform already maps patient points to atlas points.

Only voxels inside the region all methods saw (the preprocessing crop of the patient and of the atlas
grid after the affine mapping, at 0.6 and 0.9 mm) are scored, the same mask for every method.

Usage (from the repo root):
  python src/evaluate_fullres.py --raw <dataset_dir> --out results/common_grid_03mm/test_fullres.csv
Running it again only computes the (patient, method) pairs missing from the output file.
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
from ablation import CONFIGS  # noqa: E402
from model import VoxelMorph  # noqa: E402
from registration import initial_transform, register  # noqa: E402

LABEL_MAP = {1: 1, 3: 2, 4: 3}      # original ToothFairy3 label -> merged label (as in preprocess.py)
STRUCTURES = {1: "mandible", 2: "L_canal", 3: "R_canal"}
RES = {  # resolution -> (preprocessed dir, affine-aligned dir, {method name: model file})
    "0.9": ("data/preprocessed", "data/preprocessed_affine",
            {"VM 0.9 mm NCC": "models/best_09_ncc.pt", "VM 0.9 mm NCC+Dice": "models/best_09_dice.pt"}),
    "0.6": ("data/preprocessed_06", "data/preprocessed_06_affine",
            {"VM 0.6 mm NCC": "models/best_06_ncc.pt", "VM 0.6 mm NCC+Dice": "models/best_06_dice.pt"}),
}
# Models trained on all 391 Set A training cases (prepare_full_seta.py), evaluated when the file exists
FULL = {"0.9": ("VM 0.9 mm NCC+Dice (391 train)", "models/best_full_09_dice.pt"),
        "0.6": ("VM 0.6 mm NCC+Dice (391 train)", "models/best_full_06_dice.pt")}
for _res, (_name, _file) in FULL.items():
    if Path(_file).exists():
        RES[_res][2][_name] = _file


def raw_labels(raw_dir, cid):
    lab = sitk.ReadImage(f"{raw_dir}/labelsTr/{cid}.nii.gz", sitk.sitkUInt8)
    a = sitk.GetArrayFromImage(lab)
    merged = np.zeros_like(a)
    for src, dst in LABEL_MAP.items():
        merged[a == src] = dst
    out = sitk.GetImageFromArray(merged)
    out.CopyInformation(lab)
    return out


def recover_affine(fi_atlas, mi_case, stored, tfm_path):
    """The affine A (atlas grid -> patient) that produced the stored affine-aligned image.

    Read from tfm_path if affine_align.py saved it. Otherwise A is found again by registering the patient
    to its own stored affine-aligned version: the same image on both sides, so mean squares with tight
    tolerances converges to the original transform (residual ~1e-4 intensity, i.e. a negligible error).
    Fourier initialisation + mean squares on all voxels is deterministic."""
    if Path(tfm_path).exists():
        return sitk.AffineTransform(sitk.ReadTransform(str(tfm_path)))
    init = initial_transform(stored, mi_case, "fourier")
    A = sitk.AffineTransform(3)
    A.SetCenter(init.GetCenter())
    A.SetTranslation(init.GetTranslation())
    for lr, shrink in [(1.0, [4, 2, 1]), (0.1, [1])]:     # coarse-to-fine, then a fine polish
        R = sitk.ImageRegistrationMethod()
        R.SetMetricAsMeanSquares()
        R.SetInterpolator(sitk.sitkLinear)
        R.SetShrinkFactorsPerLevel(shrink)
        R.SetSmoothingSigmasPerLevel([s / 2 for s in shrink])
        R.SetOptimizerAsRegularStepGradientDescent(lr, 1e-8, 1000, relaxationFactor=0.7,
                                                   gradientMagnitudeTolerance=1e-10)
        R.SetOptimizerScalesFromPhysicalShift()
        R.SetInitialTransform(A, inPlace=True)
        R.Execute(stored, mi_case)
    return A


def displacement_transform(u, grid):
    """Network displacement (3, D, H, W) in voxels, channels (z, y, x) -> SimpleITK transform in mm."""
    d = u[::-1].transpose(1, 2, 3, 0) * np.array(grid.GetSpacing())       # (D, H, W, 3), x y z, mm (index axes)
    d = d @ np.array(grid.GetDirection()).reshape(3, 3).T                 # index axes -> physical axes
    field = sitk.GetImageFromArray(d.astype(np.float64), isVector=True)
    field.CopyInformation(grid)
    return sitk.DisplacementFieldTransform(field)


def fov_mask(ref, grid, tx):
    """1 where a point of `ref` maps (through tx) inside the image grid `grid`."""
    ones = sitk.Image(grid.GetSize(), sitk.sitkUInt8) + 1
    ones.CopyInformation(grid)
    return sitk.Resample(ones, ref, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


def hd95(a, b, spacing):
    """95th percentile symmetric surface distance (mm) between two boolean arrays."""
    if not a.any() or not b.any():
        return float("nan")
    out = []
    for x, y in ((a, b), (b, a)):
        xi, yi = sitk.GetImageFromArray(x.astype(np.uint8)), sitk.GetImageFromArray(y.astype(np.uint8))
        xi.SetSpacing(spacing), yi.SetSpacing(spacing)
        dist = sitk.GetArrayFromImage(sitk.Abs(sitk.SignedMaurerDistanceMap(yi, False, False, True)))
        surf = sitk.GetArrayFromImage(sitk.LabelContour(xi)).astype(bool)
        out.append(dist[surf])
    return float(np.percentile(np.concatenate(out), 95))


def score(pred, gt, mask, spacing):
    row = {}
    for k, name in STRUCTURES.items():
        a, b = (gt == k) & mask, (pred == k) & mask
        s = a.sum() + b.sum()
        row[f"dice_{name}"] = float(2 * (a & b).sum() / s) if s else float("nan")
        row[f"hd95_{name}"] = hd95(a, b, spacing)
    return row


def build_transforms(cid, atlas, raw_dir, models, need=None):
    """Every method's transform (patient point -> atlas point) for one patient, and the scoring region.

    Returns the patient's 0.3 mm labels P, the atlas's 0.3 mm labels AL, {method: transform} for the
    methods in `need` (all if None) and the mask of the region all methods saw (on P's grid)."""
    want = lambda name: need is None or name in need                     # noqa: E731
    P, AL = raw_labels(raw_dir, cid), raw_labels(raw_dir, atlas)
    transforms = {"No registration": sitk.Transform()}
    masks = []
    for res, (pre, pre_aff, _) in RES.items():
        fi_atlas = sitk.ReadImage(f"{pre}/{atlas}_img.nii.gz", sitk.sitkFloat32)
        mi_case = sitk.ReadImage(f"{pre}/{cid}_img.nii.gz", sitk.sitkFloat32)
        stored_img = sitk.ReadImage(f"{pre_aff}/{cid}_img.nii.gz", sitk.sitkFloat32)
        A = recover_affine(fi_atlas, mi_case, stored_img, f"{pre_aff}/{cid}_affine.tfm")  # atlas grid -> patient
        stored = sitk.GetArrayFromImage(stored_img)
        redone = sitk.GetArrayFromImage(sitk.Resample(mi_case, fi_atlas, A, sitk.sitkLinear, 0.0))
        resid = float(np.abs(stored - redone).mean())
        print(f"  {cid} {res} mm affine recovered, mean |stored - recomputed| = {resid:.5f}", flush=True)
        if resid > 1e-3:
            print(f"  WARNING {cid} {res} mm: affine recovery did not converge", flush=True)
        A_inv = A.GetInverse()                                            # patient -> atlas grid
        masks += [fov_mask(P, fi_atlas, A_inv), fov_mask(P, mi_case, sitk.Transform())]
        if res == "0.6":
            transforms["Affine pre-alignment"] = A_inv
        f = torch.from_numpy(stored)[None, None]
        m = torch.from_numpy(sitk.GetArrayFromImage(fi_atlas))[None, None]
        for name, model in models[res].items():
            if not want(name):
                continue
            with torch.no_grad():
                _, u = model(m, f)
            D = displacement_transform(u[0].numpy(), fi_atlas)
            transforms[name] = sitk.CompositeTransform([D, A_inv])     # applied right to left: A_inv, then D
    # classical: affine + B-spline on the 0.9 mm grid, fixed = patient, moving = atlas
    pre = RES["0.9"][0]
    fixed = sitk.ReadImage(f"{pre}/{cid}_img.nii.gz", sitk.sitkFloat32)
    moving = sitk.ReadImage(f"{pre}/{atlas}_img.nii.gz", sitk.sitkFloat32)
    # one thread: the random metric sampling (seed 0) is then repeatable on a given machine, as in test_classical.py
    if want("Classical (B-spline)"):
        threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        transforms["Classical (B-spline)"] = register(fixed, moving, **CONFIGS["F gauss+mask+fourier"])[3]
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    mask_img = masks[0]
    for mk in masks[1:]:
        mask_img = sitk.And(mask_img, mk)
    return P, AL, {k: t for k, t in transforms.items() if want(k)}, mask_img


def crop_to_mask(mask_img):
    """Function that crops an image to the bounding box of the scored region (faster distance maps)."""
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(mask_img)
    bb = stats.GetBoundingBox(1)
    return lambda im: sitk.RegionOfInterest(im, bb[3:], bb[:3])


def evaluate_case(cid, atlas, raw_dir, models, need=None):
    """Scores of the methods in `need` (all methods if None) for one patient."""
    t0 = time.time()
    P, AL, transforms, mask_img = build_transforms(cid, atlas, raw_dir, models, need)
    crop = crop_to_mask(mask_img)
    P_c, mask = crop(P), sitk.GetArrayFromImage(crop(mask_img)).astype(bool)
    gt = sitk.GetArrayFromImage(P_c)
    spacing = P.GetSpacing()
    rows = []
    for name, tx in transforms.items():
        pred = sitk.GetArrayFromImage(sitk.Resample(AL, P_c, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8))
        row = {"fixed": cid, "method": name, "scored_voxels": int(mask.sum())}
        row.update(score(pred, gt, mask, spacing))
        rows.append(row)
        print(f"  {cid} {name:22s} mandible {row['dice_mandible']:.3f} L {row['dice_L_canal']:.3f} "
              f"R {row['dice_R_canal']:.3f}", flush=True)
    print(f"{cid} done ({time.time() - t0:.0f}s)", flush=True)
    return rows


def load_models(atlas):
    """{resolution: {method name: VoxelMorph network}} for the model files listed in RES."""
    models = {}
    for res, (pre, _, files) in RES.items():
        size = sitk.GetArrayFromImage(sitk.ReadImage(f"{pre}/{atlas}_img.nii.gz")).shape
        models[res] = {}
        for name, f in files.items():
            net = VoxelMorph(size)
            net.load_state_dict(torch.load(f, map_location="cpu"))
            models[res][name] = net.eval()
    return models


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, help="ToothFairy3 folder with labelsTr/")
    p.add_argument("--splits", default="splits.json")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="results/common_grid_03mm/test_fullres.csv")
    p.add_argument("--cases", nargs="*", help="only these cases (default: the whole split)")
    args = p.parse_args()
    torch.set_num_threads(2)
    splits = json.load(open(args.splits))
    atlas = splits["atlas"]
    models = load_models(atlas)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # rerunning only adds the (patient, method) rows that are missing, e.g. after a new model was added
    methods = {"No registration", "Affine pre-alignment", "Classical (B-spline)"}
    methods |= {name for res in models.values() for name in res}
    done = {}
    if out.exists():
        for r in csv.DictReader(open(out)):
            done.setdefault(r["fixed"], set()).add(r["method"])
    for cid in args.cases or splits[args.split]:
        need = methods - done.get(cid, set())
        if not need:
            continue
        rows = evaluate_case(cid, atlas, args.raw, models, need)
        new = not out.exists()
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
