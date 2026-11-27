#!/bin/bash
# Splits -> heavy preprocessing -> ablation of light preprocessing on validation pairs.
# Usage (from the repo root): bash run_pipeline.sh <dataset_dir> [n_workers]
set -e
DATA="$1"; W="${2:-4}"
[ -f splits.json ] || python3 src/make_splits.py "$DATA" 40 10 10 42
python3 src/preprocess.py "$DATA" data/preprocessed
python3 src/ablation.py run data/preprocessed results/ablation "$W"
python3 src/ablation.py summary results/ablation
