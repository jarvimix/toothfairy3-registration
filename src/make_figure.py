"""Qualitative figure: the atlas labels transferred onto one test patient by each method, on the 0.3 mm grid.

Columns: ground truth, affine pre-alignment, classical (affine + B-spline), VoxelMorph 0.9 mm NCC + Dice,
and the supervised segmentation U-Net as a reference. Rows: an axial slice at the level of the canals
and a sagittal slice through the left canal. Filled colours = prediction, white line = ground truth.

Usage (from the repo root, after evaluate_segmentation.py --save-pred results/segmentation_reference/pred):
  python src/make_figure.py --raw <dataset_dir> --case ToothFairy3P_195 --out results/figures/qualitative_P195.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
import torch
from matplotlib.colors import ListedColormap
from skimage import measure

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablation import CONFIGS  # noqa: E402
from evaluate_fullres import RES, displacement_transform, raw_labels, recover_affine  # noqa: E402
from model import VoxelMorph  # noqa: E402
from registration import register  # noqa: E402

COLORS = {1: "#257de0", 2: "#f47230", 3: "#00b894"}      # mandible, left canal, right canal
NAMES = {1: "Mandible", 2: "Left canal", 3: "Right canal"}


def transfer(AL, P, tx):
    return sitk.GetArrayFromImage(sitk.Resample(AL, P, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8))


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else float("nan")


def predictions(raw, cid, atlas, seg_dir):
    P, AL = raw_labels(raw, cid), raw_labels(raw, atlas)
    out = {}
    pre, pre_aff, _ = RES["0.9"]
    fi_atlas = sitk.ReadImage(f"{pre}/{atlas}_img.nii.gz", sitk.sitkFloat32)
    mi_case = sitk.ReadImage(f"{pre}/{cid}_img.nii.gz", sitk.sitkFloat32)
    stored = sitk.ReadImage(f"{pre_aff}/{cid}_img.nii.gz", sitk.sitkFloat32)
    A_inv = recover_affine(fi_atlas, mi_case, stored, f"{pre_aff}/{cid}_affine.tfm").GetInverse()
    out["Affine pre-alignment"] = transfer(AL, P, A_inv)
    threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)            # repeatable, as in test_classical.py
    out["Classical (B-spline)"] = transfer(AL, P, register(mi_case, fi_atlas, **CONFIGS["F gauss+mask+fourier"])[3])
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    net = VoxelMorph(sitk.GetArrayFromImage(fi_atlas).shape)
    net.load_state_dict(torch.load("models/best_09_dice.pt", map_location="cpu"))
    with torch.no_grad():
        _, u = net.eval()(torch.from_numpy(sitk.GetArrayFromImage(fi_atlas))[None, None],
                          torch.from_numpy(sitk.GetArrayFromImage(stored))[None, None])
    D = displacement_transform(u[0].numpy(), fi_atlas)
    out["VoxelMorph 0.9 mm\nNCC + Dice"] = transfer(AL, P, sitk.CompositeTransform([D, A_inv]))
    seg = Path(seg_dir) / f"{cid}_seg.nii.gz"
    if seg.exists():
        out["Segmentation U-Net\n(supervised reference)"] = sitk.GetArrayFromImage(sitk.ReadImage(str(seg)))
    return P, out


def draw(ax, img, gt, pred, title):
    ax.imshow(img, cmap="gray", interpolation="nearest")
    if pred is not None:
        for k, c in COLORS.items():
            m = np.ma.masked_where(pred != k, pred)
            ax.imshow(m, cmap=ListedColormap([c]), alpha=0.55, interpolation="nearest")
        for k in COLORS:
            for cnt in measure.find_contours((gt == k).astype(float), 0.5):
                ax.plot(cnt[:, 1], cnt[:, 0], color="white", linewidth=0.8)
    else:
        for k, c in COLORS.items():
            m = np.ma.masked_where(gt != k, gt)
            ax.imshow(m, cmap=ListedColormap([c]), alpha=0.55, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--case", default="ToothFairy3P_195")
    p.add_argument("--seg-dir", default="results/segmentation_reference/pred")
    p.add_argument("--out", default="results/figures/qualitative.png")
    args = p.parse_args()
    atlas = json.load(open("splits.json"))["atlas"]
    P, preds = predictions(args.raw, args.case, atlas, args.seg_dir)
    gt = sitk.GetArrayFromImage(P)
    img = sitk.GetArrayFromImage(sitk.ReadImage(f"{args.raw}/imagesTr/{args.case}_0000.nii.gz", sitk.sitkFloat32))
    lo, hi = np.percentile(img, [1, 99.7])
    img = np.clip((img - lo) / (hi - lo), 0, 1)

    z = int(np.argmax(((gt == 2) | (gt == 3)).sum(axis=(1, 2))))          # axial slice with most canal
    x = int(np.round(np.argwhere(gt == 2)[:, 2].mean()))                   # sagittal slice through left canal
    mand = np.argwhere(gt == 1)
    lo_b, hi_b = np.maximum(mand.min(0) - 15, 0), mand.max(0) + 15
    views = [("Axial", lambda a: a[z, lo_b[1]:hi_b[1], lo_b[2]:hi_b[2]]),
             ("Sagittal", lambda a: a[lo_b[0]:hi_b[0], lo_b[1]:hi_b[1], x][::-1])]

    cols = [("Ground truth", None)] + list(preds.items())
    fig, axes = plt.subplots(2, len(cols), figsize=(2.6 * len(cols), 5.6))
    for r, (view, cut) in enumerate(views):
        for c, (name, pred) in enumerate(cols):
            title = name
            if r == 0 and pred is not None:
                d = [dice(pred == k, gt == k) for k in COLORS]
                title = f"{name}\nDice {d[0]:.2f} / {d[1]:.2f} / {d[2]:.2f}"
            draw(axes[r, c], cut(img), cut(gt), None if pred is None else cut(pred), title if r == 0 else "")
        axes[r, 0].set_ylabel(view, fontsize=10)
    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=9, color=c, label=NAMES[k])
               for k, c in COLORS.items()] + [plt.Line2D([], [], color="black", linewidth=1, label="Ground truth outline (white)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"Test patient {args.case}: atlas labels transferred onto the patient (0.3 mm grid). "
                 "Dice = mandible / left / right canal", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print("saved", args.out)
