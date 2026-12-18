# Atlas-based registration of dental CBCT scans (ToothFairy3)

**SIP2 group project, INSA Lyon – Team 7:** Fanni Matus, Miro Järvinen, Guilherme Peruci

One labelled **atlas** CBCT scan is deformably registered onto each new patient, and its labels of the
**mandible** and the **left and right inferior alveolar canals** are transferred with the deformation.
We compare a classical SimpleITK affine + B-spline registration with a VoxelMorph-style network trained with
PyTorch, on the same 10 test patients of ToothFairy3 (Set A). The full write-up is the IEEE paper:
[final PDF](Atlas_Based_Registration_of_Dental_CBCT__Classical_B_Spline_versus_Learned_Registration_for_the_Mandible_and_Inferior_Alveol.pdf).

The link of the challenge:
https://toothfairy3.grand-challenge.org/toothfairy3/

## Main results (test set, 10 patients, common 0.3 mm grid, mean Dice)

| Method | Mandible | Left canal | Right canal | Time / patient (CPU) |
|---|---|---|---|---|
| Affine pre-alignment only | 0.612 | 0.049 | 0.074 | – |
| Classical (affine + B-spline, mutual information) | 0.806 | 0.194 | 0.133 | 8.1 s |
| VoxelMorph 0.9 mm, NCC (no labels) | 0.818 | 0.051 | 0.098 | 1.8 s |
| **VoxelMorph 0.9 mm, NCC + Dice loss** (`models/best_09_dice.pt`) | **0.839** | **0.343** | **0.330** | 1.8 s |
| VoxelMorph 0.9 mm, NCC + Dice, 391 training patients | 0.848 | 0.357 | 0.341 | 1.8 s |
| VoxelMorph 0.6 mm, NCC + Dice, 391 training patients | 0.854 | 0.290 | 0.289 | 6.2 s |
| *Reference: supervised segmentation U-Net* | *0.955* | *0.745* | *0.758* | 26 s |

The Dice loss on the atlas labels is what makes the canals work; 0.6 mm voxels, ten times more training data
and multi-atlas majority voting give smaller or no gains. All numbers, statistics (Wilcoxon) and the other
experiments are in [`results/`](results/) and in the paper.

## Quick test of the trained models (≈ 15 min on a laptop CPU, no GPU)

1. Install the requirements: `pip install -r requirements.txt` (Python ≥ 3.10).
2. Download ToothFairy3 from <https://ditto.ing.unimore.it/toothfairy3/> (free sign-up). Only the folders
   `imagesTr/` and `labelsTr/` are needed.
3. Open [`notebooks/test_trained_models.ipynb`](notebooks/test_trained_models.ipynb), set `DATA` in the first
   cell to the ToothFairy3 folder, and run all cells.

The notebook preprocesses only the atlas and the 10 test patients, registers them with the trained models, compares
the Dice scores with the stored results (they agree to about ±0.01 in the mean) and shows one patient. The same
steps from a terminal, run from the repository root:

```bash
python src/preprocess.py <ToothFairy3 folder> data/preprocessed --subsets test
python src/affine_align.py data/preprocessed data/preprocessed_affine --subsets test
python src/evaluate.py --model models/best_09_dice.pt --data data/preprocessed_affine --split test --out out/test_09_dice.csv
```

## Repository structure

```
README.md, requirements.txt
splits.json                  fixed split (seed 42): atlas P_203, 40 train, 10 validation, 10 test patients
run_pipeline.sh              CPU part of the full pipeline (preprocessing, classical method, affine pre-alignment)
notebooks/
  test_trained_models.ipynb             quick test of the trained models (start here)
  multiatlas_09mm.ipynb, multiatlas_06mm.ipynb   multi-atlas fusion K = 1, 3, 5 (Kaggle)
  segmentation_unet_46class_training.ipynb       training of the supervised 46-class U-Net (reference)
src/
  make_splits.py, preprocess.py, affine_align.py, prepare_full_seta.py      data preparation
  registration.py, ablation.py, test_classical.py                             classical registration
  model.py, dataset.py, train.py, evaluate.py                                 VoxelMorph network
  evaluate_fullres.py, extra_metrics.py, evaluate_all_labels.py,
  evaluate_segmentation.py, analyze_results.py, make_figure.py, time_methods.py   evaluation and figures
models/
  best_09_ncc.pt, best_09_dice.pt, best_06_ncc.pt, best_06_dice.pt   VoxelMorph, 40 training patients
  best_full_09_dice.pt, best_full_06_dice.pt                         VoxelMorph, 391 training patients
  unet3d_46_best.pt                                                  supervised segmentation reference
results/
  classical/                 ablation of the preprocessing (validation) and test results
  voxelmorph_09mm_40/, voxelmorph_06mm_40/, voxelmorph_09mm_391/, voxelmorph_06mm_391/
                             per run: training log (validation Dice per epoch) and test results
  native_grid/               all methods on their own grid: summary and Wilcoxon tests
  common_grid_03mm/          all methods on the original 0.3 mm grid: Dice/HD95, extra metrics
                             (precision, recall, ASSD, folding, SDlogJ), summaries and Wilcoxon tests
  multiatlas_09mm/, multiatlas_06mm/    multi-atlas fusion, validation and test
  segmentation_reference/    supervised U-Net on the test set
  all_46_structures/         all 46 ToothFairy3 classes transferred by registration vs. the U-Net
  figures/                   qualitative example and learning curves
  runtime_cpu.csv            runtime of all methods on one CPU
paper/                       LaTeX source of the paper (the final PDF is in the repository root)
```

The dataset and the preprocessed data (`data/`) are not in the repository because of their size and the
dataset licence (CC BY-NC-SA).

## Reproducing everything from scratch

1. **CPU pipeline** (splits, preprocessing at 0.9 and 0.6 mm, classical method, affine pre-alignment):
   `bash run_pipeline.sh <ToothFairy3 folder>`
2. **Training** (GPU; we used free Colab/Kaggle T4 GPUs, 2.5–14 h per run, `--resume` continues a run):
   ```bash
   python src/train.py --data data/preprocessed_affine --out checkpoints/09_ncc  --epochs 60 --pairs-per-epoch 200
   python src/train.py --data data/preprocessed_affine --out checkpoints/09_dice --epochs 60 --pairs-per-epoch 200 --lambda-dice 0.5
   ```
   (0.6 mm: `--data data/preprocessed_06_affine`; 391 patients: data from `src/prepare_full_seta.py`.)
3. **Evaluation:** `src/evaluate.py` (own grid), `src/evaluate_fullres.py` and `src/extra_metrics.py` (0.3 mm
   grid, need `--raw <ToothFairy3 folder>`), then `python src/analyze_results.py` for the tables and tests.
   Each script explains its arguments at the top of the file.

GPU training is not bit-for-bit reproducible, and the classical method and the affine pre-alignment use random
metric sampling, so re-runs differ slightly from the stored numbers.

## References

Balakrishnan et al., *VoxelMorph*, IEEE TMI 2019 · Rueckert et al., *Free-form deformations*, IEEE TMI 1999 ·
Mattes et al., *PET-CT registration*, IEEE TMI 2003 · ToothFairy3 dataset, <https://ditto.ing.unimore.it/toothfairy3/>
