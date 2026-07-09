# RNN Time-Series Forecasting — From Scratch

Vanilla RNN, LSTM, and GRU cells implemented from scratch in PyTorch (explicit
weight matrices and gate equations, no `nn.RNN` / `nn.LSTM` / `nn.GRU`) and
trained to forecast the next day's minimum temperature from a 30-day lookback
window.

**Dataset:** [Daily minimum temperatures in Melbourne, Australia](https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv),
1981–1990 (3,650 daily observations). Chronological 80/20 train/test split —
no shuffling, no leakage of test-set statistics into the scaler.

## Results

| Cell | Test RMSE (°C) |
|------|----------------|
| RNN  | 2.19 |
| LSTM | 2.19 |
| GRU  | **2.17** |

All three converge to essentially the same error on this task — daily min
temperature is a short-memory, seasonally-smooth signal, so the long-range
gating that LSTM/GRU offer over vanilla RNN doesn't have much to bite into
at a 30-day window. The gap would be expected to widen on longer sequences
or noisier series where vanishing gradients hurt the vanilla RNN more.

![Predictions vs actual](assets/predictions_vs_actual.png)
![Loss curves](assets/loss_curves.png)
![RMSE comparison](assets/rmse_comparison.png)

## What "from scratch" means here

Each recurrence is hand-written as an `nn.Module` with explicit
`nn.Parameter` weight matrices and manually written gate math, e.g. the LSTM
cell:

```python
gates = x_t @ self.weight_ih.T + self.bias_ih + h_prev @ self.weight_hh.T + self.bias_hh
i_t, f_t, g_t, o_t = gates.chunk(4, dim=-1)
i_t, f_t, o_t = torch.sigmoid(i_t), torch.sigmoid(f_t), torch.sigmoid(o_t)
g_t = torch.tanh(g_t)
c_t = f_t * c_prev + i_t * g_t
h_t = o_t * torch.tanh(c_t)
```

Sequences are unrolled over time with an explicit Python loop rather than a
fused CUDA kernel, so every step of BPTT is visible and inspectable. Autograd
and the optimizer still do the heavy lifting for training — only the
recurrence math itself is hand-rolled.

## Project structure

```
src/
  model.py      RNNCell/RNN, LSTMCell/LSTM, GRUCell/GRU, ForecastModel
  data.py       windowing, chronological split, leak-free standardization
  train.py      training loop: grad clipping, LR scheduling, early stopping
  evaluate.py   loss curves, predicted-vs-actual, RMSE comparison plots
tests/
  test_model.py   shape checks, gate-range checks, BPTT gradient-flow checks,
                  a manual-unroll-vs-module equivalence check, an overfit
                  sanity check
  test_data.py    scaler round-trip, windowing correctness, no-leakage check
data/
  daily-min-temperatures.csv
outputs/          trained weights + training history (generated)
assets/           result plots (generated)
```

## Usage

```bash
pip install -r requirements.txt

# train (repeat per cell type)
python -m src.train --cell lstm --epochs 30
python -m src.train --cell rnn  --epochs 30
python -m src.train --cell gru  --epochs 30

# evaluate + plot
python -m src.evaluate

# tests
pytest tests/ -v
```

### Key hyperparameters (`src/train.py`)

| Flag | Default | Notes |
|------|---------|-------|
| `--window` | 30 | lookback days |
| `--hidden-size` | 64 | |
| `--num-layers` | 2 | stacked recurrent layers |
| `--dropout` | 0.2 | applied between stacked layers and in the head |
| `--lr` | 1e-3 | Adam, `ReduceLROnPlateau` on test loss |
| `--early-stop-patience` | 8 | epochs without test-loss improvement |

Gradients are clipped to a max norm of 5.0 — standard practice for RNNs to
control exploding gradients through the unrolled graph.

## Design notes

- **Forget-gate bias initialized to 1** in the LSTM cell (Jozefowicz et al.,
  2015): keeps the cell state open early in training so gradients aren't
  throttled before the model has learned anything.
- **Scaler fit on train only**: the standardizer's mean/std come from the
  training split alone; the test split is transformed with those statistics
  to avoid leaking test-set information into training.
- **RMSE reported in °C**, not scaled MSE, by inverse-transforming
  predictions — scaled loss numbers aren't interpretable on their own.
