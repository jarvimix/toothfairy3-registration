"""Final test of the classical method (Part 1): atlas -> each test patient with the configuration
chosen in the ablation (F: Gaussian denoising + bone mask + Fourier cross-correlation init).

Run once, after the ablation; the test split is used only here and in evaluate.py.
Usage (from the repo root): python src/test_classical.py data/preprocessed results/classical/test_classical.csv [n_workers]
Columns: Dice after the initial translation (init_*), after the affine stage (affine_*) and after the
full affine + B-spline registration, plus HD95 (mm), % folding and runtime per pair.
"""
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make registration.py importable in workers
from ablation import CONFIGS  # noqa: E402

CONFIG = CONFIGS["F gauss+mask+fourier"]


def job(args):
    from registration import run_pair
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)  # one thread per worker, workers run in parallel
    pre_dir, fixed_id, moving_id = args
    res = run_pair(pre_dir, fixed_id, moving_id, CONFIG)
    print(f"{fixed_id}: mandible {res['dice_mandible']:.3f} L {res['dice_L_canal']:.3f} "
          f"R {res['dice_R_canal']:.3f} fold {res['folding_pct']:.3f}% ({res['runtime_s']:.1f}s)", flush=True)
    return res


if __name__ == "__main__":
    pre_dir, out = sys.argv[1], Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    splits = json.load(open("splits.json"))
    jobs = [(pre_dir, fixed, splits["atlas"]) for fixed in splits["test"]]
    with Pool(workers) as p:
        rows = p.map(job, jobs)  # map keeps the order of splits["test"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
