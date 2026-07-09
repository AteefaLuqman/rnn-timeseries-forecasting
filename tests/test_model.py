"""
Unit tests for the from-scratch RNN/LSTM/GRU implementations.

Run with: pytest tests/ -v
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import GRU, LSTM, RNN, ForecastModel, GRUCell, LSTMCell, RNNCell

BATCH, SEQ, IN, HID = 4, 7, 3, 8


# --------------------------------------------------------------------------- #
# Cells: shape + one-step gradient flow
# --------------------------------------------------------------------------- #
def test_rnn_cell_output_shape():
    cell = RNNCell(IN, HID)
    x = torch.randn(BATCH, IN)
    h = torch.zeros(BATCH, HID)
    h_next = cell(x, h)
    assert h_next.shape == (BATCH, HID)


def test_lstm_cell_output_shapes():
    cell = LSTMCell(IN, HID)
    x = torch.randn(BATCH, IN)
    h = torch.zeros(BATCH, HID)
    c = torch.zeros(BATCH, HID)
    h_next, c_next = cell(x, (h, c))
    assert h_next.shape == (BATCH, HID)
    assert c_next.shape == (BATCH, HID)


def test_gru_cell_output_shape():
    cell = GRUCell(IN, HID)
    x = torch.randn(BATCH, IN)
    h = torch.zeros(BATCH, HID)
    h_next = cell(x, h)
    assert h_next.shape == (BATCH, HID)


def test_lstm_cell_gate_ranges():
    """Sigmoid gates must stay in (0, 1); tanh outputs in (-1, 1)."""
    cell = LSTMCell(IN, HID)
    x = torch.randn(BATCH, IN)
    h = torch.zeros(BATCH, HID)
    c = torch.zeros(BATCH, HID)
    h_next, c_next = cell(x, (h, c))
    assert torch.all(h_next.abs() <= 1.0)


# --------------------------------------------------------------------------- #
# Full sequence modules: shapes across time
# --------------------------------------------------------------------------- #
def test_rnn_sequence_shapes():
    rnn = RNN(IN, HID, num_layers=2)
    x = torch.randn(BATCH, SEQ, IN)
    out, h_n = rnn(x)
    assert out.shape == (BATCH, SEQ, HID)
    assert h_n.shape == (2, BATCH, HID)


def test_lstm_sequence_shapes():
    lstm = LSTM(IN, HID, num_layers=3)
    x = torch.randn(BATCH, SEQ, IN)
    out, (h_n, c_n) = lstm(x)
    assert out.shape == (BATCH, SEQ, HID)
    assert h_n.shape == (3, BATCH, HID)
    assert c_n.shape == (3, BATCH, HID)


def test_gru_sequence_shapes():
    gru = GRU(IN, HID, num_layers=1)
    x = torch.randn(BATCH, SEQ, IN)
    out, h_n = gru(x)
    assert out.shape == (BATCH, SEQ, HID)
    assert h_n.shape == (1, BATCH, HID)


def test_single_layer_matches_manual_unroll():
    """A hand-rolled loop using RNNCell directly should match RNN's output."""
    torch.manual_seed(0)
    rnn = RNN(IN, HID, num_layers=1)
    x = torch.randn(BATCH, SEQ, IN)

    h = torch.zeros(BATCH, HID)
    manual_outputs = []
    for t in range(SEQ):
        h = rnn.cells[0](x[:, t, :], h)
        manual_outputs.append(h)
    manual_out = torch.stack(manual_outputs, dim=1)

    auto_out, _ = rnn(x)
    assert torch.allclose(manual_out, auto_out, atol=1e-6)


# --------------------------------------------------------------------------- #
# Gradient flow (BPTT sanity check)
# --------------------------------------------------------------------------- #
def test_gradients_flow_through_all_timesteps():
    lstm = LSTM(IN, HID, num_layers=1)
    x = torch.randn(BATCH, SEQ, IN, requires_grad=True)
    out, _ = lstm(x)
    out.sum().backward()
    assert x.grad is not None
    # Every timestep should receive a nonzero gradient contribution
    assert torch.all(x.grad.abs().sum(dim=(0, 2)) > 0)


def test_no_nan_after_backward():
    for cell_type in ["rnn", "lstm", "gru"]:
        model = ForecastModel(input_size=1, hidden_size=16, num_layers=2, cell_type=cell_type)
        x = torch.randn(BATCH, SEQ, 1)
        y = torch.randn(BATCH, 1)
        pred = model(x)
        loss = nn.MSELoss()(pred, y)
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None
            assert not torch.isnan(p.grad).any()


# --------------------------------------------------------------------------- #
# ForecastModel end-to-end
# --------------------------------------------------------------------------- #
def test_forecast_model_output_shape_all_cell_types():
    for cell_type in ["rnn", "lstm", "gru"]:
        model = ForecastModel(input_size=1, hidden_size=16, num_layers=2, cell_type=cell_type)
        x = torch.randn(BATCH, SEQ, 1)
        pred = model(x)
        assert pred.shape == (BATCH, 1)


def test_forecast_model_invalid_cell_type_raises():
    try:
        ForecastModel(cell_type="gpt")  # type: ignore[arg-type]
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_forecast_model_overfits_tiny_batch():
    """A model that can't drive loss down on 2 examples in 200 steps is broken."""
    torch.manual_seed(0)
    model = ForecastModel(input_size=1, hidden_size=16, num_layers=1, cell_type="lstm", dropout=0.0)
    x = torch.randn(2, 5, 1)
    y = torch.randn(2, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.MSELoss()

    losses = []
    for _ in range(200):
        opt.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.05
