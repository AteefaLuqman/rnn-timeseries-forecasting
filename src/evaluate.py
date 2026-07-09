"""
Evaluate trained models and produce comparison plots:
  - loss curves (train/test) per cell type
  - predicted vs actual temperature on the test set
  - bar chart comparing final RMSE across RNN / LSTM / GRU

Usage:
    python -m src.evaluate
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import make_datasets
from src.model import ForecastModel

ROOT = Path(__file__).resolve().parent.parent
CELL_TYPES = ["rnn", "lstm", "gru"]


def load_model(cell_type: str, window: int = 30) -> torch.nn.Module:
    model = ForecastModel(input_size=1, hidden_size=64, num_layers=2, cell_type=cell_type)
    state = torch.load(ROOT / "outputs" / f"{cell_type}_best.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def predict_series(model: torch.nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    preds, actuals = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x).numpy())
            actuals.append(y.numpy())
    return np.concatenate(preds).ravel(), np.concatenate(actuals).ravel()


def plot_loss_curves() -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for cell in CELL_TYPES:
        hist_path = ROOT / "outputs" / f"{cell}_history.json"
        if not hist_path.exists():
            continue
        history = json.loads(hist_path.read_text())
        ax.plot(history["test_loss"], label=f"{cell.upper()} (test)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (scaled)")
    ax.set_title("Test loss by recurrent cell type")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "loss_curves.png", dpi=150)
    plt.close(fig)


def plot_predictions(window: int = 30) -> dict:
    _, test_ds, scaler, df = make_datasets(ROOT / "data" / "daily-min-temperatures.csv", window=window)
    loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    rmse_by_cell = {}

    actuals_c = None
    for cell in CELL_TYPES:
        model_path = ROOT / "outputs" / f"{cell}_best.pt"
        if not model_path.exists():
            continue
        model = load_model(cell, window)
        preds, actuals = predict_series(model, loader)

        preds_c = scaler.inverse_transform(preds)
        actuals_c = scaler.inverse_transform(actuals)
        rmse = float(np.sqrt(np.mean((preds_c - actuals_c) ** 2)))
        rmse_by_cell[cell] = rmse

        ax.plot(preds_c, label=f"{cell.upper()} prediction (RMSE={rmse:.2f}C)", alpha=0.85, linewidth=1.2)

    if actuals_c is not None:
        ax.plot(actuals_c, label="Actual", color="black", linewidth=1.5, alpha=0.6)

    ax.set_xlabel("Test-set day index")
    ax.set_ylabel("Min temperature (C)")
    ax.set_title("Melbourne daily minimum temperature: predicted vs actual")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "predictions_vs_actual.png", dpi=150)
    plt.close(fig)

    return rmse_by_cell


def plot_rmse_comparison(rmse_by_cell: dict) -> None:
    if not rmse_by_cell:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    cells = list(rmse_by_cell.keys())
    values = [rmse_by_cell[c] for c in cells]
    bars = ax.bar([c.upper() for c in cells], values, color=["#7c9cbf", "#4c7a9c", "#2c5a7c"])
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
    ax.set_ylabel("Test RMSE (C)")
    ax.set_title("Forecast error by recurrent cell type")
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "rmse_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot_loss_curves()
    rmse_by_cell = plot_predictions()
    plot_rmse_comparison(rmse_by_cell)
    print(json.dumps(rmse_by_cell, indent=2))
