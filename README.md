# Atlas-based registration of dental CBCT scans (ToothFairy3)

**SIP2 group project, INSA Lyon – Team 7:** Fanni Matus, Miro Järvinen, Guilherme Peruci

We register a labelled **atlas** CBCT scan onto unseen patients and use the resulting deformation to
transfer the atlas labels of the **mandible** and the **left and right inferior alveolar (IAN) canals**.
The registration is evaluated through the overlap of the transferred labels with the patients' own
labels (Dice, HD95) and the plausibility of the deformation (% folding).

The project compares two approaches on exactly the same 10 test patients:

- **Part 1, classical:** SimpleITK affine + B-spline registration with mutual information.
- **Part 2, deep learning:** a VoxelMorph-style 3D U-Net in PyTorch, unsupervised (NCC) and
  semi-supervised (NCC + Dice on the labels), at 0.9 mm and 0.6 mm voxel size.

## Results (test set, 10 patients, atlas → patient)

| Method | Mandible Dice | L canal Dice | R canal Dice | Mandible HD95 (mm) | Folding (%) |
|---|---|---|---|---|---|
| No registration | 0.396 ± 0.211 | – | – | – | – |
| Affine pre-alignment | 0.609 ± 0.124 | – | – | – | – |
| Classical (affine + B-spline) | 0.801 ± 0.053 | 0.164 ± 0.134 | 0.142 ± 0.100 | **2.73 ± 1.80** | 0.002 |
| VoxelMorph 0.9 mm, NCC | 0.804 ± 0.069 | 0.057 ± 0.088 | 0.091 ± 0.117 | 3.64 ± 2.43 | 0 |
| VoxelMorph 0.9 mm, NCC + Dice | 0.811 ± 0.067 | 0.300 ± 0.098 | **0.282 ± 0.160** | 3.01 ± 2.03 | 0 |
| VoxelMorph 0.6 mm, NCC | 0.774 ± 0.100 | 0.079 ± 0.108 | 0.089 ± 0.140 | 4.56 ± 2.82 | 0 |
| **VoxelMorph 0.6 mm, NCC + Dice** | **0.830 ± 0.055** | **0.301 ± 0.132** | 0.249 ± 0.192 | 3.41 ± 2.15 | 0 |

Mean ± standard deviation. Full table: `results/summary_test.csv`. Paired Wilcoxon signed-rank
tests: `results/wilcoxon_test.csv`.

**Main findings (Wilcoxon, n = 10):**

- The Dice loss is what makes the canals work. It improves both canals at both resolutions
  (p = 0.002–0.049), and at 0.6 mm it also improves mandible Dice and HD95 for every patient (p = 0.002).
- A finer resolution alone does not help. With NCC only, 0.6 mm is worse than 0.9 mm in HD95
  (p = 0.037). With the Dice loss, the mandible improves slightly (0.811 → 0.830, p = 0.084).
- The best model (0.6 mm, NCC + Dice) beats the classical method on mandible Dice (p = 0.049).
  The classical method still has the lowest HD95.
- None of the learned deformations fold (0 % voxels with a Jacobian determinant ≤ 0).

### Common-grid check at the original 0.3 mm resolution

Dice of thin structures depends on the voxel size, so the table above (each method on its own grid)
does not compare 0.9 mm and 0.6 mm fairly. `src/evaluate_fullres.py` therefore applies every method's
transform to the original 0.3 mm atlas labels and scores them against each patient's original 0.3 mm
labels, on the same grid and the same region for all methods:

| Method (0.3 mm grid) | Mandible Dice | L canal Dice | R canal Dice | Mandible HD95 (mm) |
|---|---|---|---|---|
| No registration | 0.402 ± 0.206 | 0.017 ± 0.026 | 0.047 ± 0.067 | 9.55 ± 5.04 |
| Affine pre-alignment | 0.612 ± 0.130 | 0.049 ± 0.074 | 0.074 ± 0.114 | 6.10 ± 2.97 |
| Classical (affine + B-spline) | 0.798 ± 0.056 | 0.146 ± 0.131 | 0.133 ± 0.104 | **3.11 ± 1.78** |
| VoxelMorph 0.9 mm, NCC | 0.818 ± 0.069 | 0.051 ± 0.089 | 0.098 ± 0.130 | 4.26 ± 3.68 |
| VoxelMorph 0.9 mm, NCC + Dice | 0.824 ± 0.067 | **0.328 ± 0.104** | **0.282 ± 0.162** | 3.56 ± 3.29 |
| VoxelMorph 0.6 mm, NCC | 0.787 ± 0.102 | 0.085 ± 0.119 | 0.086 ± 0.137 | 4.62 ± 2.84 |
| VoxelMorph 0.6 mm, NCC + Dice | **0.839 ± 0.059** | 0.284 ± 0.131 | 0.247 ± 0.207 | 3.50 ± 2.23 |

On the common grid, **0.6 mm is not significantly better than 0.9 mm** for any structure (NCC + Dice:
mandible 0.824 → 0.839, p = 0.11; canals slightly lower, p ≥ 0.16), while it costs about 5× more
training time per epoch. The best DL model still beats the classical method on mandible Dice
(0.6 mm: 9/10 patients, p = 0.014). Files: `results/fullres/` (per patient, summary, Wilcoxon).

![Validation Dice per epoch](results/learning_curves.png)

## Repository structure

```
splits.json               fixed split: atlas, 40 train, 10 validation, 10 test patients (seed 42)
requirements.txt
run_pipeline.sh           CPU part of the pipeline in one command (steps 1–3 below)
src/
  make_splits.py          choose the atlas and create splits.json
  preprocess.py           contrast (HU window), Gaussian anti-aliasing filter, resampling, label merging
  registration.py         Part 1: classical registration (filters, bone mask = morphology,
                          Fourier cross-correlation init, affine + B-spline) and the metrics
  ablation.py             Part 1: which light preprocessing helps (validation set only)
  test_classical.py       Part 1: final test of the chosen configuration
  affine_align.py         affine pre-alignment of every scan to the atlas = input of Part 2
  dataset.py              Part 2: PyTorch Dataset of (moving, fixed) image pairs
  model.py                Part 2: VoxelMorph-style network, spatial transformer and losses
  train.py                Part 2: training loop (validation Dice after every epoch, best model saved)
  evaluate.py             Part 2: test evaluation (Dice, HD95, folding, runtime)
  evaluate_fullres.py     all methods re-scored on the original 0.3 mm grid (common-grid comparison)
  analyze_results.py      results table, Wilcoxon tests and learning curves
  classical.py            first proof-of-concept on two scans (kept for reference, not used for results)
models/                   trained weights (best validation epoch) of the four networks
results/
  ablation/               Part 1 ablation on the validation set
  test_classical.csv      Part 1 test results
  colab_09/               0.9 mm networks: training logs, configs, test results
  kaggle_06/              0.6 mm networks: training logs, test results
  fullres/                common-grid (0.3 mm) evaluation: per patient, summary, Wilcoxon
  summary_test.csv, wilcoxon_test.csv, learning_curves.png
```

The data (`data/`, `*.zip`) is not in the repository, because of its size and the dataset licence.

## Setup

Python 3.10+:

```bash
git clone git@github.com:jarvimix/toothfairy3-registration.git
cd toothfairy3-registration
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Part 1 and the evaluation run on a CPU. Training needs a GPU: we used a T4 on Google Colab for 0.9 mm
and on Kaggle for 0.6 mm.

## Data

Download **ToothFairy3** from https://ditto.ing.unimore.it/toothfairy3/ (licence:
https://ditto.ing.unimore.it/toothfairy3/license/). The scripts expect the nnU-Net layout of the release:

```
<dataset_dir>/imagesTr/ToothFairy3P_xxx_0000.nii.gz
<dataset_dir>/labelsTr/ToothFairy3P_xxx.nii.gz
```

Only **Set A** (`ToothFairy3P_*`: one scanner, mandible-centred field of view) is used. Labels 1 (lower
jawbone), 3 and 4 (left and right IAN canal) are merged to 1 = mandible, 2 = left canal, 3 = right canal.

## Reproducing the results

All commands are run from the repository root. `splits.json` is part of the repository, so step 1
reproduces exactly our split.

### 1–3. Preprocessing, classical method, affine pre-alignment (CPU)

```bash
bash run_pipeline.sh <dataset_dir> 4     # 4 = number of parallel workers
```

This runs, in order:

| Step | Command | Output |
|---|---|---|
| Split (skipped if `splits.json` exists) | `python src/make_splits.py <dataset_dir> 40 10 10 42` | `splits.json` |
| Preprocessing 0.9 mm, 128×128×64 | `python src/preprocess.py <dataset_dir> data/preprocessed` | `data/preprocessed/` |
| Preprocessing 0.6 mm, 192×192×96 | `python src/preprocess.py <dataset_dir> data/preprocessed_06 --spacing 0.6 --size 192 192 96` | `data/preprocessed_06/` |
| Part 1 ablation (validation only) | `python src/ablation.py run data/preprocessed results/ablation 4` and `... summary results/ablation` | `results/ablation/ablation_summary.csv` |
| Part 1 test (config F) | `python src/test_classical.py data/preprocessed results/test_classical.csv 4` | `results/test_classical.csv` |
| Affine pre-alignment | `python src/affine_align.py data/preprocessed data/preprocessed_affine` (and the same for `_06`) | `data/preprocessed_affine/`, `data/preprocessed_06_affine/` |

The ablation compares 8 configurations of the light preprocessing (no filter / Gaussian / median,
with or without a bone mask, centre-of-mass / Fourier cross-correlation / phase-correlation
initialisation) on the 10 validation pairs. Configuration **F** (Gaussian + bone mask + Fourier
cross-correlation) was chosen and then run once on the test set. One registration takes about 10 s on
a laptop CPU.

### 4. Training the networks (GPU)

```bash
# 0.9 mm (Colab T4, ~155 s/epoch, ~2.5 h)
python src/train.py --data data/preprocessed_affine --out checkpoints/run_09_ncc  --epochs 60 --pairs-per-epoch 200
python src/train.py --data data/preprocessed_affine --out checkpoints/run_09_dice --epochs 60 --pairs-per-epoch 200 --lambda-dice 0.5

# 0.6 mm (Kaggle T4 ×2, one run per GPU, ~13 min/epoch)
CUDA_VISIBLE_DEVICES=0 python src/train.py --data data/preprocessed_06_affine --out checkpoints/run_06_ncc  --epochs 60 --pairs-per-epoch 200 &
CUDA_VISIBLE_DEVICES=1 python src/train.py --data data/preprocessed_06_affine --out checkpoints/run_06_dice --epochs 60 --pairs-per-epoch 200 --lambda-dice 0.5 &
wait
```

Shared settings: Adam, lr 1e-4, batch size 1, λ_smooth = 1, NCC window 9, 7 scaling-and-squaring
steps, 200 pairs per epoch, half of them atlas → patient and half patient → patient
(`--atlas-prob 0.5`), seed 0. Each output folder gets `log.csv` (loss and validation Dice per epoch),
`config.json`, `last.pt` and `best.pt` (the epoch with the highest mean validation Dice).
An interrupted run continues with `--resume`.

Because of the Colab and Kaggle session limits, not every run reached 60 epochs:

| Model in `models/` | Run | Epochs trained | Best epoch |
|---|---|---|---|
| `best_09_ncc.pt` | 0.9 mm, NCC | 60 | 59 |
| `best_09_dice.pt` | 0.9 mm, NCC + Dice | 46 | 46 |
| `best_06_ncc.pt` | 0.6 mm, NCC | 52 | 46 |
| `best_06_dice.pt` | 0.6 mm, NCC + Dice | 48 | 44 |

The validation curves of the Dice models are flat after ~35 epochs (see the figure above).

### 5. Test evaluation

Steps 1–4 can be skipped by using the trained models in `models/`:

```bash
python src/evaluate.py --model models/best_09_ncc.pt  --data data/preprocessed_affine    --split test --out results/colab_09/test_run1.csv
python src/evaluate.py --model models/best_09_dice.pt --data data/preprocessed_affine    --split test --out results/colab_09/test_run2.csv
python src/evaluate.py --model models/best_06_ncc.pt  --data data/preprocessed_06_affine --split test --out results/kaggle_06/test_06_ncc.csv
python src/evaluate.py --model models/best_06_dice.pt --data data/preprocessed_06_affine --split test --out results/kaggle_06/test_06_dice.csv
```

A model only works with data of its own resolution (`best_09_*` with `preprocessed_affine`,
`best_06_*` with `preprocessed_06_affine`).

### 6. Common-grid evaluation at 0.3 mm (CPU, ~2.5 min per patient)

```bash
python src/evaluate_fullres.py --raw <dataset_dir> --out results/fullres/test_fullres.csv
```

It needs the original labels (`<dataset_dir>/labelsTr`), the preprocessed and affine-aligned data at both
resolutions and the four models. The chain for a network is: patient point → inverse affine
pre-alignment → atlas grid point → + network displacement (converted from voxels to mm) → atlas point,
where the 0.3 mm atlas labels are sampled. The classical transform already maps patient points to atlas
points. `affine_align.py` now saves each affine as `<case>_affine.tfm`; for data aligned before that
change, `evaluate_fullres.py` recovers the affine by registering each patient to its own stored
affine-aligned image (mean squares, residual ~2·10⁻⁴, deterministic).

### 7. Tables, statistics and figure

```bash
python src/analyze_results.py --results results
```

This writes `results/summary_test.csv`, `results/wilcoxon_test.csv`, `results/learning_curves.png` and,
if step 6 was run, `results/fullres/summary_fullres.csv` and `results/fullres/wilcoxon_fullres.csv`.

## Methods in short

- **Preprocessing:** HU window [−1000, 2500] → [0, 1] (contrast), Gaussian filter with σ = half the
  target spacing before downsampling (anti-aliasing), resampling to an isotropic grid centred on the
  volume. No labels are used, so the same steps apply to unseen patients.
- **Classical (Part 1):** a bone mask (threshold + morphological closing + dilation) restricts the
  Mattes mutual-information metric; the translation is initialised by FFT cross-correlation (Fourier);
  then affine (regular step gradient descent) and B-spline (L-BFGS-B, 4×4×3 control grid) registration
  in a multi-resolution pyramid.
- **Deep learning (Part 2):** a VoxelMorph-style 3D U-Net (~301 k parameters) predicts a stationary
  velocity field. Scaling and squaring integrates it into a diffeomorphic displacement field, and a
  spatial transformer warps the moving image. Loss = local NCC + λ_smooth · gradient smoothness
  (+ λ_dice · soft Dice between the warped atlas labels and the fixed labels in the semi-supervised
  variant). The scans are affinely pre-aligned to the atlas first, as in the Learn2Reg benchmarks.
- **Metrics:** Dice and HD95 (mm) per structure, % folding (Jacobian determinant ≤ 0) and runtime.
  Methods are compared with paired Wilcoxon signed-rank tests on the same test patients.

## Limitations

- 10 test patients: only large differences reach significance.
- One atlas (P_203). A patient whose anatomy or field of view differs from it (e.g. P_042) is
  difficult for every method. Multi-atlas label fusion is evaluated separately.
- The canals are thin (a few voxels wide), so their Dice is low for every method. Dice values in the
  first table are computed on each method's own grid; the 0.3 mm table is the fair comparison.
- The DL runtimes in the table were measured on a GPU for the 0.6 mm models and on a CPU for the rest,
  so they are not directly comparable.
- GPU training is not bit-for-bit deterministic, so retraining gives slightly different numbers.

## References

- G. Balakrishnan et al., "VoxelMorph: A Learning Framework for Deformable Medical Image
  Registration," *IEEE TMI*, 2019.
- A. Hering et al., "Learn2Reg: comprehensive multi-task medical image registration challenge,"
  *IEEE TMI*, 2023.
- ToothFairy3 challenge and dataset, https://ditto.ing.unimore.it/toothfairy3/
- SimpleITK, https://simpleitk.org
