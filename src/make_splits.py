"""Create a fixed train/val/test split of ToothFairy3 Set A (P) cases and choose an atlas.

Usage: python src/make_splits.py <dataset_dir> [n_train n_val n_test] [seed]
Writes splits.json in the current directory. Run once; never change the split afterwards.
"""
import json
import random
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

data = Path(sys.argv[1])
n_train, n_val, n_test = (int(x) for x in sys.argv[2:5]) if len(sys.argv) >= 5 else (40, 10, 10)
seed = int(sys.argv[5]) if len(sys.argv) >= 6 else 42

# Set A only: file names start with "ToothFairy3P_" (single scanner, mandible-centred field of view)
cases = sorted(p.name.replace(".nii.gz", "") for p in (data / "labelsTr").glob("ToothFairy3P_*.nii.gz"))
random.Random(seed).shuffle(cases)

# Atlas: first shuffled case containing mandible (1) and both inferior alveolar canals (3, 4)
# and no dental work (8 bridge, 9 crown, 10 implant), so it represents normal anatomy.
atlas = None
for cid in cases:
    labels = set(np.unique(np.asarray(nib.load(data / "labelsTr" / f"{cid}.nii.gz").dataobj)).tolist())
    if {1, 3, 4} <= labels and not ({8, 9, 10} & labels):
        atlas = cid
        break
rest = [c for c in cases if c != atlas]

splits = {
    "seed": seed,
    "atlas": atlas,
    "train": rest[:n_train],
    "val": rest[n_train:n_train + n_val],
    "test": rest[n_train + n_val:n_train + n_val + n_test],
}
json.dump(splits, open("splits.json", "w"), indent=2)
print(f"atlas {atlas}; train {len(splits['train'])}, val {len(splits['val'])}, test {len(splits['test'])}")
