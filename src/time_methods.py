"""Runtime of one atlas -> patient registration for every method on the SAME machine (CPU).

The runtimes in the other result files come from different machines (laptop CPU, Colab or Kaggle GPU).
This script times the classical method and the four networks on one CPU, for the 10 test patients,
so the methods can be compared fairly. Only the registration itself is timed (data already loaded).

Usage (from the repo root): python src/time_methods.py --out results/runtime_cpu.csv [--threads 2]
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
from registration import register  # noqa: E402

NETS = {"VM 0.9 mm NCC": ("data/preprocessed_affine", "models/best_09_ncc.pt"),
        "VM 0.9 mm NCC+Dice": ("data/preprocessed_affine", "models/best_09_dice.pt"),
        "VM 0.6 mm NCC": ("data/preprocessed_06_affine", "models/best_06_ncc.pt"),
        "VM 0.6 mm NCC+Dice": ("data/preprocessed_06_affine", "models/best_06_dice.pt")}


def read(path):
    return sitk.ReadImage(path, sitk.sitkFloat32)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/runtime_cpu.csv")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    splits = json.load(open("splits.json"))
    atlas, cases = splits["atlas"], splits["test"]
    rows = []
    for cid in cases:                                   # classical: affine + B-spline on the 0.9 mm grid
        f, m = read(f"data/preprocessed/{cid}_img.nii.gz"), read(f"data/preprocessed/{atlas}_img.nii.gz")
        t0 = time.perf_counter()
        register(f, m, **CONFIGS["F gauss+mask+fourier"])
        rows.append({"method": "Classical (B-spline)", "fixed": cid, "seconds": time.perf_counter() - t0})
    for name, (data, ckpt) in NETS.items():
        mov = torch.from_numpy(sitk.GetArrayFromImage(read(f"{data}/{atlas}_img.nii.gz")))[None, None]
        net = VoxelMorph(tuple(mov.shape[2:]))
        net.load_state_dict(torch.load(ckpt, map_location="cpu"))
        net.eval()
        with torch.no_grad():
            net(mov, mov)                               # warm-up
            for cid in cases:
                fix = torch.from_numpy(sitk.GetArrayFromImage(read(f"{data}/{cid}_img.nii.gz")))[None, None]
                t0 = time.perf_counter()
                net(mov, fix)
                rows.append({"method": name, "fixed": cid, "seconds": time.perf_counter() - t0})
        print(name, "done", flush=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["method", "fixed", "seconds"])
        w.writeheader()
        w.writerows(rows)
    for name in dict.fromkeys(r["method"] for r in rows):
        s = np.array([r["seconds"] for r in rows if r["method"] == name])
        print(f"{name:22s} {s.mean():6.2f} ± {s.std(ddof=1):.2f} s")
