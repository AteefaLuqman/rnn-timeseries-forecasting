"""
Data loading and windowing for the daily-minimum-temperature forecasting task.

Dataset: Melbourne daily minimum temperatures, 1981-1990 (3650 observations).
Source: jbrownlee/Datasets (public domain, Australian Bureau of Meteorology).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class WindowedTimeSeries(Dataset):
    """Wraps a 1-D series into (window, next_value) supervised pairs."""

    def __init__(self, series: np.ndarray, window: int):
        self.window = window
        self.series = series.astype(np.float32)

    def __len__(self) -> int:
        return len(self.series) - self.window

    def __getitem__(self, idx: int):
        x = self.series[idx: idx + self.window]
        y = self.series[idx + self.window]
        return torch.from_numpy(x).unsqueeze(-1), torch.tensor([y], dtype=torch.float32)


class Standardizer:
    """Fit-once mean/std scaler; avoids leaking test statistics into train."""

    def __init__(self):
        self.mean_: float | None = None
        self.std_: float | None = None

    def fit(self, values: np.ndarray) -> "Standardizer":
        self.mean_ = float(values.mean())
        self.std_ = float(values.std())
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean_) / self.std_

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.std_ + self.mean_


def load_raw_series(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def make_datasets(
    csv_path: str | Path,
    window: int = 30,
    train_frac: float = 0.8,
) -> tuple[WindowedTimeSeries, WindowedTimeSeries, Standardizer, pd.DataFrame]:
    """
    Chronological train/test split (no shuffling — this is a time series),
    scaler fit on train only, then windowed into supervised pairs.
    """
    df = load_raw_series(csv_path)
    values = df["Temp"].to_numpy()

    split_idx = int(len(values) * train_frac)
    train_raw, test_raw = values[:split_idx], values[split_idx:]

    scaler = Standardizer().fit(train_raw)
    train_scaled = scaler.transform(train_raw)
    # include the tail of train in test so the first test windows have context
    test_scaled = scaler.transform(np.concatenate([train_raw[-window:], test_raw]))

    train_ds = WindowedTimeSeries(train_scaled, window)
    test_ds = WindowedTimeSeries(test_scaled, window)
    return train_ds, test_ds, scaler, df
