import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import Standardizer, WindowedTimeSeries, make_datasets

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "daily-min-temperatures.csv"


def test_standardizer_roundtrip():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    scaler = Standardizer().fit(values)
    scaled = scaler.transform(values)
    assert np.isclose(scaled.mean(), 0.0, atol=1e-6)
    assert np.isclose(scaled.std(), 1.0, atol=1e-6)
    restored = scaler.inverse_transform(scaled)
    assert np.allclose(restored, values, atol=1e-6)


def test_windowed_series_length_and_shapes():
    series = np.arange(20, dtype=np.float32)
    ds = WindowedTimeSeries(series, window=5)
    assert len(ds) == 15
    x, y = ds[0]
    assert x.shape == (5, 1)
    assert y.shape == (1,)
    assert float(y[0]) == 5.0  # next value after [0,1,2,3,4]


def test_make_datasets_no_leakage():
    """Test-set scaling must use train statistics only."""
    train_ds, test_ds, scaler, df = make_datasets(CSV_PATH, window=30, train_frac=0.8)
    n = len(df)
    split_idx = int(n * 0.8)
    train_raw = df["Temp"].to_numpy()[:split_idx]
    assert np.isclose(scaler.mean_, train_raw.mean())
    assert np.isclose(scaler.std_, train_raw.std())
    assert len(train_ds) > 0
    assert len(test_ds) > 0


def test_make_datasets_chronological_split():
    train_ds, test_ds, scaler, df = make_datasets(CSV_PATH, window=30, train_frac=0.8)
    total_expected = len(df) - 30  # only one window's worth of context lost, at the train/test boundary
    assert len(train_ds) + len(test_ds) == total_expected
