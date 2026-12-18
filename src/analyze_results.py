"""Collect all test results, run Wilcoxon signed-rank tests and plot learning curves.

Usage (from the repo root): python src/analyze_results.py --results results
Expects:
  data/preprocessed_affine/affine_log.csv          (mandible Dice before/after the affine pre-alignment)
  results/classical/test_classical.csv                       (written by test_classical.py)
  results/voxelmorph_09mm_40/{ncc,dice}_{test,log}.csv   (0.9 mm VoxelMorph)
  results/voxelmorph_06mm_40/{ncc,dice}_{test,log}.csv  (0.6 mm VoxelMorph)
Writes results/native_grid/summary_test.csv and wilcoxon_test.csv, results/figures/learning_curves.png
If results/common_grid_03mm/test_fullres.csv exists (evaluate_fullres.py), also results/common_grid_03mm/summary_fullres.csv
and results/common_grid_03mm/wilcoxon_fullres.csv: the same comparison on the common 0.3 mm grid.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon

STRUCT = ["mandible", "L_canal", "R_canal"]


def load_methods(r: Path, affine_log: Path) -> dict:
    cl = pd.read_csv(r / "classical" / "test_classical.csv").set_index("fixed")
    m = {}
    # Baselines (mandible only): the scans before and after the affine pre-alignment that is the DL input
    if affine_log.exists():
        al = pd.read_csv(affine_log).set_index("case")
        m["No registration"] = al[["dice_mandible_before"]].set_axis(["dice_mandible"], axis=1)
        m["Affine pre-alignment"] = al[["dice_mandible_after"]].set_axis(["dice_mandible"], axis=1)
    m["Classical (B-spline)"] = cl
    files = {
        "VM 0.9 mm NCC": r / "voxelmorph_09mm_40/ncc_test.csv",
        "VM 0.9 mm NCC+Dice": r / "voxelmorph_09mm_40/dice_test.csv",
        "VM 0.6 mm NCC": r / "voxelmorph_06mm_40/ncc_test.csv",
        "VM 0.6 mm NCC+Dice": r / "voxelmorph_06mm_40/dice_test.csv",
    }
    for k, f in files.items():
        m[k] = pd.read_csv(f).set_index("fixed")
    # models trained on all 391 Set A training cases, when their results have been downloaded
    full = {"VM 0.9 mm NCC+Dice (391 train)": r / "voxelmorph_09mm_391/dice_test.csv",
            "VM 0.6 mm NCC+Dice (391 train)": r / "voxelmorph_06mm_391/dice_test.csv"}
    for k, f in full.items():
        if f.exists():
            m[k] = pd.read_csv(f).set_index("fixed")
    order = m["Classical (B-spline)"].index
    return {k: v.loc[order] for k, v in m.items()}


def summary(methods: dict) -> pd.DataFrame:
    rows = []
    for name, df in methods.items():
        row = {"method": name}
        # note: the 0.6 mm runtimes were measured on a GPU (Kaggle), all others on a CPU
        for c in [f"dice_{s}" for s in STRUCT] + [f"hd95_{s}" for s in STRUCT] + ["folding_pct", "runtime_s"]:
            if c in df:
                row[c] = f"{df[c].mean():.3f} ± {df[c].std(ddof=1):.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


PAIRS = [
    ("VM 0.9 mm NCC", "VM 0.9 mm NCC+Dice", "Dice loss @0.9 mm"),
    ("VM 0.6 mm NCC", "VM 0.6 mm NCC+Dice", "Dice loss @0.6 mm"),
    ("VM 0.9 mm NCC", "VM 0.6 mm NCC", "Resolution (NCC)"),
    ("VM 0.9 mm NCC+Dice", "VM 0.6 mm NCC+Dice", "Resolution (NCC+Dice)"),
    ("Classical (B-spline)", "VM 0.9 mm NCC", "DL vs classical"),
    ("Classical (B-spline)", "VM 0.9 mm NCC+Dice", "DL vs classical"),
    ("Classical (B-spline)", "VM 0.6 mm NCC+Dice", "DL vs classical"),
    ("VM 0.9 mm NCC+Dice", "VM 0.9 mm NCC+Dice (391 train)", "Training cases 40 -> 391 @0.9 mm"),
    ("VM 0.6 mm NCC+Dice", "VM 0.6 mm NCC+Dice (391 train)", "Training cases 40 -> 391 @0.6 mm"),
]


def load_fullres(f: Path) -> dict:
    d = pd.read_csv(f)
    order = ["No registration", "Affine pre-alignment", "Classical (B-spline)", "VM 0.9 mm NCC",
             "VM 0.9 mm NCC+Dice", "VM 0.6 mm NCC", "VM 0.6 mm NCC+Dice",
             "VM 0.9 mm NCC+Dice (391 train)", "VM 0.6 mm NCC+Dice (391 train)"]
    return {m: d[d.method == m].set_index("fixed").sort_index() for m in order if (d.method == m).any()}


def tests(methods: dict) -> pd.DataFrame:
    rows = []
    for a, b, q in PAIRS:
        if a not in methods or b not in methods:
            continue
        for metric in [f"dice_{s}" for s in STRUCT] + ["hd95_mandible"]:
            x, y = methods[a][metric], methods[b][metric]
            better = (y < x) if metric.startswith("hd95") else (y > x)
            p = wilcoxon(x, y).pvalue if (x != y).any() else 1.0
            rows.append({"question": q, "A": a, "B": b, "metric": metric,
                         "mean_A": round(x.mean(), 3), "mean_B": round(y.mean(), 3),
                         "B_better_in": f"{int(better.sum())}/{len(x)}", "p": round(p, 4)})
    return pd.DataFrame(rows)


def curves(r: Path, out: Path):
    logs = {  # color = loss (and training-set size), line style = resolution
        "0.9 mm NCC": (r / "voxelmorph_09mm_40/ncc_log.csv", "#257de0", (0, (5, 3))),
        "0.9 mm NCC+Dice": (r / "voxelmorph_09mm_40/dice_log.csv", "#f47230", (0, (5, 3))),
        "0.6 mm NCC": (r / "voxelmorph_06mm_40/ncc_log.csv", "#257de0", "-"),
        "0.6 mm NCC+Dice": (r / "voxelmorph_06mm_40/dice_log.csv", "#f47230", "-"),
        "0.9 mm NCC+Dice, 391 patients": (r / "voxelmorph_09mm_391/dice_log.csv", "#00a383", (0, (5, 3))),
        "0.6 mm NCC+Dice, 391 patients": (r / "voxelmorph_06mm_391/dice_log.csv", "#00a383", "-"),
    }
    logs = {k: v for k, v in logs.items() if v[0].exists()}
    titles = {"val_mandible": "Mandible", "val_L_canal": "Left canal", "val_R_canal": "Right canal"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
    for ax, (col, t) in zip(axes, titles.items()):
        for name, (f, c, ls) in logs.items():
            d = pd.read_csv(f)
            ax.plot(d["epoch"], d[col], color=c, linestyle=ls, linewidth=2, label=name)
        ax.set_title(t, fontsize=11, loc="left")
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_color("#c2c2c2")
        ax.tick_params(colors="#555555")
    axes[0].set_ylabel("Validation Dice")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--affine-log", default="data/preprocessed_affine/affine_log.csv")
    args = ap.parse_args()
    r = Path(args.results)
    m = load_methods(r, Path(args.affine_log))
    s = summary(m); (r / "native_grid").mkdir(exist_ok=True); s.to_csv(r / "native_grid" / "summary_test.csv", index=False)
    w = tests(m); w.to_csv(r / "native_grid" / "wilcoxon_test.csv", index=False)
    (r / "figures").mkdir(exist_ok=True); curves(r, r / "figures" / "learning_curves.png")
    fr = r / "common_grid_03mm" / "test_fullres.csv"
    if fr.exists():
        mf = load_fullres(fr)
        summary(mf).to_csv(r / "common_grid_03mm" / "summary_fullres.csv", index=False)
        tests(mf).to_csv(r / "common_grid_03mm" / "wilcoxon_fullres.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(s.to_string(index=False)); print(); print(w.to_string(index=False))
