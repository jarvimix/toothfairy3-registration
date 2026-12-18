"""Supervised reference: Fanni's 46-class 3D U-Net (segmentation branch) scored like the registration methods.

The registration methods transfer the labels of ONE annotated atlas; a segmentation network is trained on
the labels of all 41 training scans. Its result is therefore an upper reference, not a competitor.

Only the three structures of this project are scored (lower jawbone = mandible, left and right inferior
alveolar canal), on the original 0.3 mm grid and in the same region as evaluate_fullres.py, so the numbers
can be put in the same table. The whole-volume scores are written as well.

The network and its preprocessing (percentile normalisation, Gaussian filter, 0.6 mm resampling,
sliding-window prediction with 50 % overlap) are copied unchanged from
notebooks/segmentation_unet_46class_training.ipynb.

Usage (from the repo root):
  python src/evaluate_segmentation.py --raw <dataset_dir> --model models/unet3d_46_best.pt \
      --out results/segmentation_reference/test_segmentation.csv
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_fullres import RES, fov_mask, raw_labels, recover_affine, score  # noqa: E402

# ---------------------------------------------------------------- copied from the segmentation branch
LABEL_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27,
                28, 31, 32, 33, 34, 35, 36, 37, 38, 41, 42, 43, 44, 45, 46, 47, 48, 103, 104, 105, 150]
CLASS_TO_RAW = np.array([0] + LABEL_VALUES, dtype=np.uint16)   # network class index -> ToothFairy3 label
NUM_CLASSES = len(CLASS_TO_RAW)                                 # 47 = background + 46
SPACING = 0.6
PATCH = (96, 96, 96)


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1)

    def forward(self, x):
        x = F.leaky_relu(F.instance_norm(self.conv1(x)), 0.01)
        return F.leaky_relu(F.instance_norm(self.conv2(x)), 0.01)


class UNet3D(nn.Module):
    def __init__(self, in_channels=1, num_classes=47, features=(32, 64, 128, 256)):
        super().__init__()
        self.down = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.down.append(DoubleConv(ch, f))
            ch = f
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for f in reversed(features[:-1]):
            self.up.append(nn.ConvTranspose3d(ch, f, 2, stride=2))
            self.dec.append(DoubleConv(2 * f, f))
            ch = f
        self.head = nn.Conv3d(ch, num_classes, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = F.max_pool3d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)


def resample(img, spacing, interp):
    size = [int(round(sz * sp / spacing)) for sz, sp in zip(img.GetSize(), img.GetSpacing())]
    return sitk.Resample(img, size, sitk.Transform(), interp, img.GetOrigin(), [spacing] * 3,
                         img.GetDirection(), 0, img.GetPixelID())


def preprocess_image(img):
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    norm = sitk.GetImageFromArray(np.clip((arr - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32))
    norm.CopyInformation(img)
    norm = sitk.SmoothingRecursiveGaussian(norm, SPACING / 2)
    return sitk.GetArrayFromImage(resample(norm, SPACING, sitk.sitkLinear))      # (z, y, x)


def pad_to(arr, shape):
    pads = [(0, max(0, s - a)) for a, s in zip(arr.shape, shape)]
    return np.pad(arr, pads) if any(p[1] for p in pads) else arr


def positions(size, patch, step):
    pos = list(range(0, max(size - patch, 0) + 1, step))
    if pos[-1] != max(size - patch, 0):
        pos.append(max(size - patch, 0))
    return pos


@torch.no_grad()
def sliding_window_predict(model, volume, patch=PATCH, overlap=0.5):
    orig = volume.shape
    vol = pad_to(volume.astype(np.float32), patch)
    x = torch.from_numpy(vol)[None, None]
    acc = torch.zeros((NUM_CLASSES,) + vol.shape, dtype=torch.float32)
    cnt = torch.zeros(vol.shape, dtype=torch.float32)
    steps = [max(1, int(p * (1 - overlap))) for p in patch]
    for z in positions(vol.shape[0], patch[0], steps[0]):
        for yy in positions(vol.shape[1], patch[1], steps[1]):
            for xx in positions(vol.shape[2], patch[2], steps[2]):
                sl = (slice(z, z + patch[0]), slice(yy, yy + patch[1]), slice(xx, xx + patch[2]))
                acc[(slice(None),) + sl] += torch.softmax(model(x[(0, 0) + sl][None, None]), 1)[0]
                cnt[sl] += 1
    return (acc / cnt).argmax(0).byte().numpy()[:orig[0], :orig[1], :orig[2]]


def predict_case(model, img):
    """Raw image -> ToothFairy3 label values on the original grid."""
    pred_small = sliding_window_predict(model, preprocess_image(img))
    small = sitk.GetImageFromArray(CLASS_TO_RAW[pred_small].astype(np.uint8))
    small.SetSpacing([SPACING] * 3)
    small.SetOrigin(img.GetOrigin())
    small.SetDirection(img.GetDirection())
    return sitk.Resample(small, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
# ---------------------------------------------------------------- end of copied code


def merged(label_values):
    """ToothFairy3 labels -> 1 = mandible, 2 = left canal, 3 = right canal (as in preprocess.py)."""
    out = np.zeros(label_values.shape, np.uint8)
    for src, dst in {1: 1, 3: 2, 4: 3}.items():
        out[label_values == src] = dst
    return out


def scoring_region(P, cid, atlas):
    """The region scored by evaluate_fullres.py: the patient crop and the atlas grid at both resolutions."""
    mask = None
    for pre, pre_aff, _ in RES.values():
        fi_atlas = sitk.ReadImage(f"{pre}/{atlas}_img.nii.gz", sitk.sitkFloat32)
        mi_case = sitk.ReadImage(f"{pre}/{cid}_img.nii.gz", sitk.sitkFloat32)
        stored = sitk.ReadImage(f"{pre_aff}/{cid}_img.nii.gz", sitk.sitkFloat32)
        A_inv = recover_affine(fi_atlas, mi_case, stored, f"{pre_aff}/{cid}_affine.tfm").GetInverse()
        for m in (fov_mask(P, fi_atlas, A_inv), fov_mask(P, mi_case, sitk.Transform())):
            mask = m if mask is None else sitk.And(mask, m)
    return sitk.GetArrayFromImage(mask).astype(bool)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, help="ToothFairy3 folder with imagesTr/ and labelsTr/")
    p.add_argument("--model", default="models/unet3d_46_best.pt")
    p.add_argument("--splits", default="splits.json")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="results/segmentation_reference/test_segmentation.csv")
    p.add_argument("--save-pred", default="", help="folder for the merged 0.3 mm predictions (optional)")
    args = p.parse_args()
    torch.set_num_threads(2)
    splits = json.load(open(args.splits))
    net = UNet3D(num_classes=NUM_CLASSES)
    net.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    net.eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["fixed"] for r in csv.DictReader(open(out))} if out.exists() else set()
    for cid in splits[args.split]:
        if cid in done:
            continue
        img = sitk.ReadImage(f"{args.raw}/imagesTr/{cid}_0000.nii.gz", sitk.sitkFloat32)
        t0 = time.time()
        pred_img = predict_case(net, img)
        runtime = time.time() - t0
        P = raw_labels(args.raw, cid)                       # merged ground truth on the 0.3 mm grid
        gt = sitk.GetArrayFromImage(P)
        pred = merged(sitk.GetArrayFromImage(pred_img))
        if args.save_pred:
            Path(args.save_pred).mkdir(parents=True, exist_ok=True)
            pi = sitk.GetImageFromArray(pred)
            pi.CopyInformation(P)
            sitk.WriteImage(pi, f"{args.save_pred}/{cid}_seg.nii.gz")
        region = scoring_region(P, cid, splits["atlas"])
        rows = []
        for name, mask in (("common region", region), ("whole volume", np.ones_like(region))):
            row = {"fixed": cid, "method": "Segmentation U-Net (46 classes)", "scored_on": name,
                   "runtime_s": round(runtime, 1)}
            row.update(score(pred, gt, mask, P.GetSpacing()))
            rows.append(row)
        new = not out.exists()
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        r = rows[0]
        print(f"{cid}: mandible {r['dice_mandible']:.3f} L {r['dice_L_canal']:.3f} R {r['dice_R_canal']:.3f} "
              f"(inference {runtime:.0f} s)", flush=True)
