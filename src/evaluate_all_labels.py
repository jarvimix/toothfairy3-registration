"""Registration-based segmentation of ALL 46 ToothFairy3 structures, compared with the supervised U-Net.

The registration methods are run exactly as before (nothing is retrained): each method's transform is
applied to the atlas's full 46-class label map instead of only the three merged structures, on the
original 0.3 mm grid. Fanni's segmentation U-Net predicts the same 46 classes. Dice per class, in the
region that both the patient crop and the 0.9 mm atlas grid cover (the region the networks see).

Pulp labels 111-148 are merged into 150, as in the official ToothFairy3 evaluation. A class absent from
both the prediction and the ground truth is left out of the mean (not counted as Dice 1).

Usage (from the repo root):
  python src/evaluate_all_labels.py --raw <dataset_dir> --out results/all_46_structures/test_all_labels.csv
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
from evaluate_fullres import FULL, displacement_transform, fov_mask, recover_affine  # noqa: E402
from evaluate_segmentation import LABEL_VALUES, NUM_CLASSES, UNet3D, predict_case  # noqa: E402
from model import VoxelMorph  # noqa: E402
from registration import register  # noqa: E402

NAMES = ["Lower jawbone", "Upper jawbone", "Left IAC", "Right IAC", "Left maxillary sinus",
         "Right maxillary sinus", "Pharynx", "Bridge", "Crown", "Implant"] + \
        [f"Tooth {t}" for t in LABEL_VALUES[10:42]] + \
        ["Left incisive canal", "Right incisive canal", "Lingual canal", "Pulp"]


def read_labels(path):
    lab = sitk.ReadImage(path, sitk.sitkUInt8)
    a = sitk.GetArrayFromImage(lab)
    a[(a >= 111) & (a <= 148)] = 150                     # all pulps -> one class, as officially
    out = sitk.GetImageFromArray(a)
    out.CopyInformation(lab)
    return out


def dice_per_class(pred, gt, mask):
    p, g = pred[mask].astype(np.int64), gt[mask].astype(np.int64)
    both = np.bincount(g * 256 + p, minlength=256 * 256).reshape(256, 256)
    row = {}
    for v, name in zip(LABEL_VALUES, NAMES):
        n_g, n_p, inter = both[v].sum(), both[:, v].sum(), both[v, v]
        row[name] = float(2 * inter / (n_g + n_p)) if n_g + n_p else float("nan")
    return row


GROUPS = {"Jaws": NAMES[0:2], "Canals (IAC)": NAMES[2:4], "Sinuses + pharynx": NAMES[4:7],
          "Teeth (32)": NAMES[10:42], "Dental work": NAMES[7:10], "Small canals + pulp": NAMES[42:46]}


def summarize(csv_path):
    """per_class_dice.csv (mean over patients) and summary_all_labels.csv (all 46: mean of the per-patient
    means; groups: mean over all patient-class values of the group), next to the per-patient file."""
    import pandas as pd
    d = pd.read_csv(csv_path)
    order = list(dict.fromkeys(d["method"]))
    d.groupby("method", sort=False)[NAMES].mean().T[order].to_csv(Path(csv_path).parent / "per_class_dice.csv", float_format="%.3f")
    rows = []
    for m in order:
        g = d[d["method"] == m]
        row = {"method": m, "All 46 (mean)": np.nanmean(g[NAMES].values, axis=1).mean()}
        row.update({k: np.nanmean(g[cols].values) for k, cols in GROUPS.items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(Path(csv_path).parent / "summary_all_labels.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--seg-model", default="models/unet3d_46_best.pt")
    ap.add_argument("--out", default="results/all_46_structures/test_all_labels.csv")
    args = ap.parse_args()
    torch.set_num_threads(2)
    splits = json.load(open("splits.json"))
    atlas = splits["atlas"]
    pre, pre_aff = "data/preprocessed", "data/preprocessed_affine"
    fi_atlas = sitk.ReadImage(f"{pre}/{atlas}_img.nii.gz", sitk.sitkFloat32)
    nets = {}
    files = {"VM 0.9 mm NCC": "models/best_09_ncc.pt", "VM 0.9 mm NCC+Dice": "models/best_09_dice.pt"}
    if Path(FULL["0.9"][1]).exists():                     # model trained on all 391 Set A cases
        files[FULL["0.9"][0]] = FULL["0.9"][1]
    for name, f in files.items():
        net = VoxelMorph(sitk.GetArrayFromImage(fi_atlas).shape)
        net.load_state_dict(torch.load(f, map_location="cpu"))
        nets[name] = net.eval()
    seg = UNet3D(num_classes=NUM_CLASSES)
    seg.load_state_dict(torch.load(args.seg_model, map_location="cpu", weights_only=True))
    seg.eval()
    AL = read_labels(f"{args.raw}/labelsTr/{atlas}.nii.gz")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    first = not out.exists()
    methods = {"Affine pre-alignment", "Classical (B-spline)", "Segmentation U-Net (supervised)"} | set(nets)
    done = {}
    if out.exists():
        for r in csv.DictReader(open(out)):
            done.setdefault(r["fixed"], set()).add(r["method"])
    for cid in splits["test"]:
        need = methods - done.get(cid, set())
        if not need:
            continue
        t0 = time.time()
        P = read_labels(f"{args.raw}/labelsTr/{cid}.nii.gz")
        gt = sitk.GetArrayFromImage(P)
        mi_case = sitk.ReadImage(f"{pre}/{cid}_img.nii.gz", sitk.sitkFloat32)
        stored = sitk.ReadImage(f"{pre_aff}/{cid}_img.nii.gz", sitk.sitkFloat32)
        A_inv = recover_affine(fi_atlas, mi_case, stored, f"{pre_aff}/{cid}_affine.tfm").GetInverse()
        mask = sitk.GetArrayFromImage(sitk.And(fov_mask(P, fi_atlas, A_inv),
                                               fov_mask(P, mi_case, sitk.Transform()))).astype(bool)
        tx = {"Affine pre-alignment": A_inv}
        if "Classical (B-spline)" in need:
            threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
            sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
            tx["Classical (B-spline)"] = register(mi_case, fi_atlas, **CONFIGS["F gauss+mask+fourier"])[3]
            sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
        m = torch.from_numpy(sitk.GetArrayFromImage(fi_atlas))[None, None]
        f = torch.from_numpy(sitk.GetArrayFromImage(stored))[None, None]
        for name, net in nets.items():
            if name not in need:
                continue
            with torch.no_grad():
                _, u = net(m, f)
            tx[name] = sitk.CompositeTransform([displacement_transform(u[0].numpy(), fi_atlas), A_inv])
        preds = {k: sitk.GetArrayFromImage(sitk.Resample(AL, P, t, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8))
                 for k, t in tx.items() if k in need}
        if "Segmentation U-Net (supervised)" in need:
            img = sitk.ReadImage(f"{args.raw}/imagesTr/{cid}_0000.nii.gz", sitk.sitkFloat32)
            preds["Segmentation U-Net (supervised)"] = sitk.GetArrayFromImage(predict_case(seg, img))
        rows = [{"fixed": cid, "method": k, **dice_per_class(p, gt, mask)} for k, p in preds.items()]
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            if first:
                w.writeheader()
                first = False
            w.writerows(rows)
        print(cid, " | ".join(f"{r['method']}: {np.nanmean([r[n] for n in NAMES]):.3f}" for r in rows),
              f"({time.time() - t0:.0f}s)", flush=True)
    summarize(out)
