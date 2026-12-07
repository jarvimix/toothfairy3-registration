"""PyTorch Dataset of image pairs for learning-based registration (Part 2).

Each item is a (moving, fixed) pair of preprocessed CBCT volumes (see preprocess.py):
  train   : with probability atlas_prob the atlas -> a random train patient (the evaluation task),
            otherwise two different random train patients (more variety for unsupervised training)
  val/test: atlas (moving) -> patient i (fixed), the same pairs used for evaluation
Tensors are (1, D, H, W) = (1, 64, 128, 128), array order z, y, x as returned by SimpleITK.
"""
import json
import random

import numpy as np
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset


def load_case(data_dir, cid):
    """Returns image (float32, [0, 1]) and label (int64: 0 bg, 1 mandible, 2 L canal, 3 R canal) as numpy."""
    img = sitk.GetArrayFromImage(sitk.ReadImage(f"{data_dir}/{cid}_img.nii.gz", sitk.sitkFloat32))
    lab = sitk.GetArrayFromImage(sitk.ReadImage(f"{data_dir}/{cid}_lab.nii.gz", sitk.sitkUInt8))
    return img.astype(np.float32), lab.astype(np.int64)


class CBCTPairDataset(Dataset):
    def __init__(self, data_dir, split_file, split="train", pairs_per_epoch=200, cache=True, atlas_prob=0.5):
        splits = json.load(open(split_file))
        self.data_dir = data_dir
        self.split = split
        self.atlas = splits["atlas"]
        self.cases = splits[split]
        self.pairs_per_epoch = pairs_per_epoch
        self.atlas_prob = atlas_prob
        # volumes are small (128x128x64), so keep them in memory instead of re-reading files every step
        self.cache = {}
        if cache:
            for cid in set(self.cases + [self.atlas]):
                self.cache[cid] = load_case(data_dir, cid)

    def __len__(self):
        return self.pairs_per_epoch if self.split == "train" else len(self.cases)

    def _get(self, cid):
        return self.cache[cid] if cid in self.cache else load_case(self.data_dir, cid)

    def __getitem__(self, idx):
        if self.split == "train" and random.random() < self.atlas_prob:
            moving_id, fixed_id = self.atlas, random.choice(self.cases)
        elif self.split == "train":
            moving_id, fixed_id = random.sample(self.cases, 2)
        else:
            moving_id, fixed_id = self.atlas, self.cases[idx]
        mi, ml = self._get(moving_id)
        fi, fl = self._get(fixed_id)
        return {
            "moving": torch.from_numpy(mi)[None],        # (1, D, H, W)
            "fixed": torch.from_numpy(fi)[None],
            "moving_label": torch.from_numpy(ml)[None],
            "fixed_label": torch.from_numpy(fl)[None],
            "moving_id": moving_id,
            "fixed_id": fixed_id,
        }
