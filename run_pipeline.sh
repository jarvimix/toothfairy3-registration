#!/bin/bash
# CPU part of the pipeline: splits -> preprocessing -> classical method (ablation + test) -> affine
# pre-alignment for the deep-learning part. GPU training is run separately (see README, step 4).
# Usage (from the repo root): bash run_pipeline.sh <dataset_dir> [n_workers]
set -e
DATA="$1"; W="${2:-4}"

# 1. fixed split + atlas (skipped if splits.json exists, so the published split is reused)
[ -f splits.json ] || python3 src/make_splits.py "$DATA" 40 10 10 42

# 2. preprocessing at 0.9 mm (default) and 0.6 mm
python3 src/preprocess.py "$DATA" data/preprocessed
python3 src/preprocess.py "$DATA" data/preprocessed_06 --spacing 0.6 --size 192 192 96

# 3. Part 1, classical: ablation of the light preprocessing on validation pairs, then the test run
python3 src/ablation.py run data/preprocessed results/classical/ablation "$W"
python3 src/ablation.py summary results/classical/ablation
python3 src/test_classical.py data/preprocessed results/classical/test_classical.csv "$W"

# 4. affine pre-alignment to the atlas = input of the deep-learning part
python3 src/affine_align.py data/preprocessed data/preprocessed_affine
python3 src/affine_align.py data/preprocessed_06 data/preprocessed_06_affine
