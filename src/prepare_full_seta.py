"""Prepare all ToothFairy3 Set A cases using the repository preprocessing pipeline.

The repository's existing atlas, validation cases, and test cases are preserved. Every other
Set A case is added to training. The official preprocess.py and affine_align.py scripts are
run for 0.9 mm, 0.6 mm, or both, then Kaggle-ready ZIPs are created.

Example (from the repository root):
  python src/prepare_full_seta.py /path/to/ToothFairy3_v02 \
      --out-root /path/to/ToothFairy3_SetA_full --resolution both

This prepares data only. It does not train a model.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

EXPECTED_SET_A_CASES = 412
PACKAGE_SOURCE_FILES = (
    "src/model.py",
    "src/dataset.py",
    "src/train.py",
    "src/evaluate.py",
    "requirements.txt",
)


def collect_set_a_cases(dataset_dir: Path) -> list[str]:
    images = dataset_dir / "imagesTr"
    labels = dataset_dir / "labelsTr"
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(
            f"Expected imagesTr/ and labelsTr/ under {dataset_dir}. "
            "Extract the ToothFairy3 v02 dataset first."
        )

    cases = sorted(
        p.name.removesuffix("_0000.nii.gz")
        for p in images.glob("ToothFairy3P_*_0000.nii.gz")
    )
    missing = [cid for cid in cases if not (labels / f"{cid}.nii.gz").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Set A labels for: {missing[:5]}")
    if len(cases) != EXPECTED_SET_A_CASES:
        raise ValueError(
            f"Expected {EXPECTED_SET_A_CASES} Set A cases in the v02 release, found {len(cases)}. "
            "Check the dataset version and extraction."
        )
    return cases


def expand_training_split(cases: list[str], base_splits_path: Path) -> dict:
    """Preserve the repo's atlas/val/test IDs and add all remaining cases to training."""
    base = json.loads(base_splits_path.read_text())
    atlas = base["atlas"]
    validation = list(base.get("val", base.get("validation", [])))
    test = list(base["test"])
    original_train = list(base["train"])

    fixed_partition = [atlas, *validation, *test]
    if len(set(fixed_partition)) != len(fixed_partition):
        raise ValueError("Base split has duplicate atlas, validation, or test IDs")
    absent = sorted(set(fixed_partition + original_train) - set(cases))
    if absent:
        raise ValueError(f"Base split contains cases absent from this dataset: {absent[:5]}")

    assigned = set(fixed_partition + original_train)
    added_train = [cid for cid in cases if cid not in assigned]
    train = original_train + added_train
    if set([atlas, *train, *validation, *test]) != set(cases):
        raise ValueError("Expanded split does not assign every Set A case exactly once")

    return {
        "seed": base.get("seed", 42),
        "atlas": atlas,
        "train": train,
        "val": validation,
        "test": test,
        "note": (
            "Expanded Set A split: original atlas, validation, and test cases preserved; "
            "all remaining P cases added to training."
        ),
    }


def run_official_script(script: Path, args: list[str], work_dir: Path) -> None:
    command = [sys.executable, str(script), *args]
    print("\n$", " ".join(command), "(cwd:", work_dir, ")", flush=True)
    subprocess.run(command, cwd=work_dir, check=True)


def make_kaggle_zip(work_dir: Path, repo_root: Path, aligned_rel: Path, zip_path: Path) -> None:
    """Package affine-aligned data, its split, and the code needed to train/evaluate."""
    data_dir = work_dir / aligned_rel
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as archive:
        archive.write(work_dir / "splits.json", "splits.json")
        for path in sorted(data_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(work_dir).as_posix())
        for rel_name in PACKAGE_SOURCE_FILES:
            source = repo_root / rel_name
            if source.is_file():
                archive.write(source, rel_name)
        resolution = "0.6 mm" if "06" in aligned_rel.name else "0.9 mm"
        archive.writestr(
            "KAGGLE_README.txt",
            f"ToothFairy3 Set A registration package ({resolution}).\n"
            "Contains affine-aligned NIfTI images and labels, splits.json, and repository model code.\n"
            "The atlas and validation/test IDs match the repository split; remaining P cases are training cases.\n",
        )
    print(f"Created Kaggle package: {zip_path} ({zip_path.stat().st_size / 1024**3:.2f} GiB)", flush=True)


def prepare_resolution(
    dataset_dir: Path,
    repo_root: Path,
    output_dir: Path,
    splits: dict,
    tag: str,
    spacing: float,
    size_xyz: tuple[int, int, int],
    preprocessed_name: str,
    affine_name: str,
) -> None:
    work_dir = output_dir / f"work_{tag}"
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "splits.json").write_text(json.dumps(splits, indent=2))

    preprocess_script = repo_root / "src" / "preprocess.py"
    affine_script = repo_root / "src" / "affine_align.py"
    if not preprocess_script.is_file() or not affine_script.is_file():
        raise FileNotFoundError("Expected official src/preprocess.py and src/affine_align.py in this repo")

    preprocessed_rel = Path("data") / preprocessed_name
    affine_rel = Path("data") / affine_name

    # The official scripts are resumable and read splits.json from the working directory.
    run_official_script(
        preprocess_script,
        [str(dataset_dir), str(preprocessed_rel), "--spacing", str(spacing),
         "--size", *map(str, size_xyz)],
        work_dir,
    )
    run_official_script(
        affine_script,
        [str(preprocessed_rel), str(affine_rel)],
        work_dir,
    )

    suffix = "06" if tag == "06" else "09"
    zip_path = output_dir / f"toothfairy3_setA_full_{suffix}_affine.zip"
    make_kaggle_zip(work_dir, repo_root, affine_rel, zip_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset_dir", type=Path,
        help="Extracted ToothFairy3 v02 folder containing imagesTr/ and labelsTr/",
    )
    parser.add_argument(
        "--out-root", type=Path, default=Path("data/seta_full"),
        help="Output directory for preprocessed workspaces and Kaggle ZIPs",
    )
    parser.add_argument(
        "--resolution", choices=("09", "06", "both"), default="both",
        help="Prepare 0.9 mm, 0.6 mm, or both resolutions",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    dataset_dir = args.dataset_dir.expanduser().resolve()
    output_dir = args.out_root.expanduser().resolve()
    base_splits_path = repo_root / "splits.json"

    cases = collect_set_a_cases(dataset_dir)
    splits = expand_training_split(cases, base_splits_path)
    print(
        f"Set A cases={len(cases)} | atlas={splits['atlas']} | "
        f"train={len(splits['train'])} | val={len(splits['val'])} | test={len(splits['test'])}",
        flush=True,
    )
    print("Original repository validation and test IDs are preserved.", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "expanded_splits.json").write_text(json.dumps(splits, indent=2))

    if args.resolution in ("09", "both"):
        prepare_resolution(
            dataset_dir, repo_root, output_dir, splits, "09", 0.9, (128, 128, 64),
            "preprocessed", "preprocessed_affine",
        )
    if args.resolution in ("06", "both"):
        prepare_resolution(
            dataset_dir, repo_root, output_dir, splits, "06", 0.6, (192, 192, 96),
            "preprocessed_06", "preprocessed_06_affine",
        )

    print(f"\nFinished. Kaggle upload ZIPs are in {output_dir}", flush=True)


if __name__ == "__main__":
    main()
