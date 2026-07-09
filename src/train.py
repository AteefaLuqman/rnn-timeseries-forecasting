"""
Train the from-scratch RNN/LSTM/GRU forecaster on daily minimum temperatures.

Usage:
    python -m src.train --cell lstm --epochs 30
    python -m src.train --cell rnn  --epochs 30
    python -m src.train --cell gru  --epochs 30
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from src.data import make_datasets
from src.model import ForecastModel

ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: str) -> float:
    model.eval()
    total_loss, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
    return total_loss / n


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds, test_ds, scaler, _ = make_datasets(
        ROOT / "data" / "daily-min-temperatures.csv", window=args.window
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = ForecastModel(
        input_size=1,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        output_size=1,
        cell_type=args.cell,
        dropout=args.dropout,
    ).to(device)

    loss_fn = nn.MSELoss()
    opt = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)

    history = {"train_loss": [], "test_loss": []}
    best_test_loss = float("inf")
    best_state = None
    patience_left = args.early_stop_patience

    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, n = 0.0, 0
        t0 = time.time()

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

            running_loss += loss.item() * x.size(0)
            n += x.size(0)

        train_loss = running_loss / n
        test_loss = evaluate(model, test_loader, loss_fn, device)
        scheduler.step(test_loss)

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)

        print(
            f"[{args.cell}] epoch {epoch:03d}/{args.epochs} "
            f"train_mse={train_loss:.4f} test_mse={test_loss:.4f} "
            f"({time.time() - t0:.1f}s)"
        )

        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_left = args.early_stop_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping at epoch {epoch} (best test_mse={best_test_loss:.4f})")
                break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_dir / f"{args.cell}_best.pt")

    with open(out_dir / f"{args.cell}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # De-standardized RMSE for an interpretable number (degrees C)
    rmse_c = (best_test_loss ** 0.5) * scaler.std_
    print(f"Best test MSE (scaled): {best_test_loss:.4f} -> RMSE: {rmse_c:.3f} C")

    return {"cell": args.cell, "best_test_mse": best_test_loss, "rmse_celsius": rmse_c}


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train an RNN/LSTM/GRU time-series forecaster")
    p.add_argument("--cell", choices=["rnn", "lstm", "gru"], default="lstm")
    p.add_argument("--window", type=int, default=30, help="lookback window length")
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--early-stop-patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    train(args)
