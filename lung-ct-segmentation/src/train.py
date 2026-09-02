"""Train stage 2 (U-Net) of the hybrid lung segmenter on the synthetic
phantom dataset.

    python -m src.train --epochs 25 --n-train 160 --n-val 40
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import LungPhantomDataset
from src.evaluate import dice_coefficient
from src.models.unet import UNet


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    intersection = (prob * target).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


def run_validation(model: UNet, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    dices = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            prob = torch.sigmoid(logits)
            pred = (prob >= 0.5).cpu().numpy()
            gt = (y >= 0.5).cpu().numpy()
            for i in range(pred.shape[0]):
                dices.append(dice_coefficient(pred[i, 0], gt[i, 0]))
    return float(np.mean(dices))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-train", type=int, default=160)
    parser.add_argument("--n-val", type=int, default=40)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default="outputs/unet.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = LungPhantomDataset(args.n_train, size=args.image_size, seed=args.seed)
    val_ds = LungPhantomDataset(args.n_val, size=args.image_size, seed=args.seed + 1)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = UNet(in_channels=2, base_channels=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = bce(logits, y) + soft_dice_loss(logits, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * x.size(0)
        epoch_loss /= len(train_ds)

        val_dice = run_validation(model, val_loader, device)
        print(f"epoch {epoch:3d}/{args.epochs}  train_loss={epoch_loss:.4f}  val_dice={val_dice:.4f}")

    import os

    os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
    torch.save(model.state_dict(), args.checkpoint)
    print(f"saved checkpoint to {args.checkpoint}")


if __name__ == "__main__":
    main()
