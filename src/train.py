"""Train the VoxelMorph-style network (Part 2).

Usage (from the repo root):
  python src/train.py --data data/preprocessed_affine --out checkpoints/run_09_dice \
      --epochs 60 --pairs-per-epoch 200 --lambda-dice 0.5      [--resume to continue an interrupted run]
  (--lambda-dice 0 gives the purely unsupervised NCC model; 0.6 mm: --data data/preprocessed_06_affine)

Loss = NCC(warped, fixed) + lambda_smooth * smoothness(u) [+ lambda_dice * Dice(warped atlas labels, fixed labels)]
After every epoch: mean Dice on the validation pairs (atlas -> val patient); the best model is saved.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import CBCTPairDataset
from model import VoxelMorph, dice_loss, ncc_loss, smoothness_loss

STRUCTURES = {1: "mandible", 2: "L_canal", 3: "R_canal"}


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def hard_dice(a, b, k):
    a, b = (a == k), (b == k)
    s = a.sum() + b.sum()
    return (2 * (a & b).sum() / s).item() if s > 0 else float("nan")


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    scores = {name: [] for name in STRUCTURES.values()}
    for batch in loader:
        m, f = batch["moving"].to(device), batch["fixed"].to(device)
        _, u = model(m, f)
        warped = model.warp_labels(batch["moving_label"].to(device), u)
        fl = batch["fixed_label"].to(device)
        for k, name in STRUCTURES.items():
            scores[name].append(hard_dice(warped, fl, k))
    model.train()
    return {name: sum(v) / len(v) for name, v in scores.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/preprocessed_affine")
    p.add_argument("--splits", default="splits.json")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--pairs-per-epoch", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lambda-smooth", type=float, default=1.0)
    p.add_argument("--lambda-dice", type=float, default=0.0)
    p.add_argument("--int-steps", type=int, default=7)
    p.add_argument("--atlas-prob", type=float, default=0.5, help="share of training pairs that are atlas -> patient")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from <out>/last.pt and log.csv")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        json.dump(vars(args), open(out / "config.json", "w"), indent=2)
    print("device:", device, flush=True)

    train_ds = CBCTPairDataset(args.data, args.splits, "train", args.pairs_per_epoch, atlas_prob=args.atlas_prob)
    val_ds = CBCTPairDataset(args.data, args.splits, "val")
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    size = tuple(train_ds[0]["fixed"].shape[1:])
    model = VoxelMorph(size, args.int_steps).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"volume size {size}, parameters {sum(p.numel() for p in model.parameters()):,}", flush=True)

    best, start = -1.0, 1
    if args.resume and (out / "last.pt").exists():
        ckpt = torch.load(out / "last.pt", map_location=device)
        if "model" in ckpt:                                  # full checkpoint: weights + optimizer + epoch
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
        else:                                                # older weights-only checkpoint
            model.load_state_dict(ckpt)
        rows = list(csv.reader(open(out / "log.csv")))[1:]
        if rows:
            start = int(rows[-1][0]) + 1
            best = max(sum(float(x) for x in r[5:8]) / 3 for r in rows)
        print(f"resuming from epoch {start}, best mean val Dice so far {best:.3f}", flush=True)
        log = open(out / "log.csv", "a", newline="")
        writer = csv.writer(log)
    else:
        log = open(out / "log.csv", "w", newline="")
        writer = csv.writer(log)
        writer.writerow(["epoch", "loss", "ncc", "smooth", "dice_loss", "val_mandible", "val_L_canal", "val_R_canal", "seconds"])

    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        sums = {"loss": 0.0, "ncc": 0.0, "smooth": 0.0, "dice": 0.0}
        for batch in train_loader:
            m, f = batch["moving"].to(device), batch["fixed"].to(device)
            warped, u = model(m, f)
            l_ncc = ncc_loss(warped, f)
            l_smooth = smoothness_loss(u)
            loss = l_ncc + args.lambda_smooth * l_smooth
            l_dice = torch.zeros((), device=device)
            if args.lambda_dice > 0:
                ml = F.one_hot(batch["moving_label"][:, 0].to(device), 4).permute(0, 4, 1, 2, 3).float()
                fl = F.one_hot(batch["fixed_label"][:, 0].to(device), 4).permute(0, 4, 1, 2, 3).float()
                l_dice = dice_loss(model.transformer(ml, u), fl)   # soft (linear) warp keeps it differentiable
                loss = loss + args.lambda_dice * l_dice
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in zip(sums, (loss, l_ncc, l_smooth, l_dice)):
                sums[k] += v.item()

        n = len(train_loader)
        val = validate(model, val_loader, device)
        mean_val = sum(val.values()) / len(val)
        secs = time.time() - t0
        writer.writerow([epoch] + [round(sums[k] / n, 5) for k in sums] +
                        [round(val[s], 4) for s in STRUCTURES.values()] + [round(secs, 1)])
        log.flush()
        print(f"epoch {epoch:3d} loss {sums['loss']/n:.4f} | val Dice mandible {val['mandible']:.3f} "
              f"L {val['L_canal']:.3f} R {val['R_canal']:.3f} | {secs:.0f}s", flush=True)

        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch}, out / "last.pt")
        if mean_val > best:
            best = mean_val
            torch.save(model.state_dict(), out / "best.pt")


if __name__ == "__main__":
    main()
