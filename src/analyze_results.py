"""Collect all test results, run Wilcoxon signed-rank tests and plot learning curves.

Usage: python src/analyze_results.py --results results
Expects:
  results/test_classical.csv                       (also holds no-registration and affine Dice)
  results/colab_09/test_run{1,2}.csv, log_run{1,2}.csv   (0.9 mm VoxelMorph)
  results/kaggle_06/test_06_{ncc,dice}.csv, log_06_{ncc,dice}.csv  (0.6 mm VoxelMorph)
Writes results/summary_test.csv, results/wilcoxon_test.csv, results/learning_curves.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon

STRUCT = ["mandible", "L_canal", "R_canal"]


def load_methods(r: Path) -> dict:
    cl = pd.read_csv(r / "test_classical.csv").set_index("fixed")
    m = {}
    m["Initial (Fourier translation)"] = cl[[f"init_dice_{s}" for s in STRUCT]].set_axis([f"dice_{s}" for s in STRUCT], axis=1)
    m["Affine (MI, bone mask)"] = cl[[f"affine_dice_{s}" for s in STRUCT]].set_axis([f"dice_{s}" for s in STRUCT], axis=1)
    m["Classical (B-spline)"] = cl
    files = {
        "VM 0.9 mm NCC": r / "colab_09/test_run1.csv",
        "VM 0.9 mm NCC+Dice": r / "colab_09/test_run2.csv",
        "VM 0.6 mm NCC": r / "kaggle_06/test_06_ncc.csv",
        "VM 0.6 mm NCC+Dice": r / "kaggle_06/test_06_dice.csv",
    }
    for k, f in files.items():
        m[k] = pd.read_csv(f).set_index("fixed")
    order = m["Classical (B-spline)"].index
    return {k: v.loc[order] for k, v in m.items()}


def summary(methods: dict) -> pd.DataFrame:
    rows = []
    for name, df in methods.items():
        row = {"method": name}
        for c in [f"dice_{s}" for s in STRUCT] + [f"hd95_{s}" for s in STRUCT] + ["folding_pct", "runtime_s"]:  # 0.6 mm runtimes were measured on GPU (Kaggle), the rest on CPU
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
]


def tests(methods: dict) -> pd.DataFrame:
    rows = []
    for a, b, q in PAIRS:
        for metric in [f"dice_{s}" for s in STRUCT] + ["hd95_mandible"]:
            x, y = methods[a][metric], methods[b][metric]
            better = (y < x) if metric.startswith("hd95") else (y > x)
            p = wilcoxon(x, y).pvalue if (x != y).any() else 1.0
            rows.append({"question": q, "A": a, "B": b, "metric": metric,
                         "mean_A": round(x.mean(), 3), "mean_B": round(y.mean(), 3),
                         "B_better_in": f"{int(better.sum())}/{len(x)}", "p": round(p, 4)})
    return pd.DataFrame(rows)


def curves(r: Path, out: Path):
    logs = {  # color = loss, line style = resolution
        "0.9 mm NCC": (r / "colab_09/log_run1.csv", "#257de0", (0, (5, 3))),
        "0.9 mm NCC+Dice": (r / "colab_09/log_run2.csv", "#f47230", (0, (5, 3))),
        "0.6 mm NCC": (r / "kaggle_06/log_06_ncc.csv", "#257de0", "-"),
        "0.6 mm NCC+Dice": (r / "kaggle_06/log_06_dice.csv", "#f47230", "-"),
    }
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
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    r = Path(ap.parse_args().results)
    m = load_methods(r)
    s = summary(m); s.to_csv(r / "summary_test.csv", index=False)
    w = tests(m); w.to_csv(r / "wilcoxon_test.csv", index=False)
    curves(r, r / "learning_curves.png")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(s.to_string(index=False)); print(); print(w.to_string(index=False))
