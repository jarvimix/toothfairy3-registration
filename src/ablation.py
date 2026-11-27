"""Ablation of the light preprocessing steps on the validation pairs (atlas -> each val case).

Resumable: every finished registration is appended to <results_dir>/ablation_pairs.jsonl and
skipped on the next run, so the ablation can be run in several shorter sessions.

Usage (from the repo root):
  python src/ablation.py run <preprocessed_dir> <results_dir> [n_workers] [max_jobs]
  python src/ablation.py summary <results_dir>
The test split is NOT used here.
"""
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make registration.py importable in workers

CONFIGS = {
    "A baseline":             dict(denoise_mode=None,     mask=False, init="moments"),
    "B +gauss":               dict(denoise_mode="gauss",  mask=False, init="moments"),
    "C +median":              dict(denoise_mode="median", mask=False, init="moments"),
    "D +bone mask":           dict(denoise_mode=None,     mask=True,  init="moments"),
    "E1 +fourier xcorr init": dict(denoise_mode=None,     mask=False, init="fourier"),
    "E2 +phase-corr init":    dict(denoise_mode=None,     mask=False, init="phase"),
    "F gauss+mask+fourier":   dict(denoise_mode="gauss",  mask=True,  init="fourier"),
    "G median+mask+fourier":  dict(denoise_mode="median", mask=True,  init="fourier"),
}
METRICS = ["init_dice_mandible", "affine_dice_mandible", "dice_mandible", "dice_L_canal", "dice_R_canal",
           "hd95_mandible", "hd95_L_canal", "hd95_R_canal", "folding_pct", "runtime_s"]


def job(args):
    from registration import run_pair
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    pre_dir, name, fixed_id, moving_id = args
    res = run_pair(pre_dir, fixed_id, moving_id, CONFIGS[name])
    res["config"] = name
    print(f"{name:24s} {fixed_id}: mandible {res['dice_mandible']:.3f} L {res['dice_L_canal']:.3f} "
          f"R {res['dice_R_canal']:.3f} fold {res['folding_pct']:.2f}% ({res['runtime_s']:.0f}s)", flush=True)
    return res


def run(pre_dir, out, workers, max_jobs):
    out.mkdir(parents=True, exist_ok=True)
    log = out / "ablation_pairs.jsonl"
    done = set()
    if log.exists():
        done = {(r["config"], r["fixed"]) for r in map(json.loads, log.read_text().splitlines())}
    splits = json.load(open("splits.json"))
    todo = [(pre_dir, name, fixed, splits["atlas"]) for name in CONFIGS for fixed in splits["val"]
            if (name, fixed) not in done][:max_jobs]
    print(f"{len(done)} done, running {len(todo)}", flush=True)
    with Pool(workers) as p:
        for res in p.imap_unordered(job, todo):
            with open(log, "a") as f:
                f.write(json.dumps(res) + "\n")


def summary(out):
    rows = [json.loads(l) for l in (out / "ablation_pairs.jsonl").read_text().splitlines()]
    table = []
    for name in CONFIGS:
        r = [x for x in rows if x["config"] == name]
        if not r:
            continue
        row = {"config": name, "n": len(r)}
        for m in METRICS:
            v = np.array([x[m] for x in r], dtype=float)
            row[m] = f"{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}"
        table.append(row)
    with open(out / "ablation_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["config", "n"] + METRICS)
        w.writeheader()
        w.writerows(table)
    for row in table:
        print(row["config"], f"(n={row['n']})", "|", " | ".join(f"{m}={row[m]}" for m in METRICS))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4,
            int(sys.argv[5]) if len(sys.argv) > 5 else 10**6)
    else:
        summary(Path(sys.argv[2]))
