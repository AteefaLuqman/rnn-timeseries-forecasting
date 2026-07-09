"""
Recurrent models implemented from scratch (no nn.RNN / nn.LSTM / nn.GRU).

Every recurrence is hand-written with explicit weight matrices and gate
equations so the mechanics of BPTT and gating are fully visible, then wrapped
in a small nn.Module so it trains normally with autograd + optimizers.

Implements:
  - RNNCell / RNN            (vanilla Elman recurrence)
  - LSTMCell / LSTM          (Hochreiter & Schmidhuber, 1997)
  - GRUCell / GRU            (Cho et al., 2014)
  - ForecastModel            recurrent encoder -> linear head, for
                              many-to-one sequence forecasting
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Vanilla RNN
# --------------------------------------------------------------------------- #
class RNNCell(nn.Module):
    """Single Elman RNN step: h_t = tanh(x_t W_ih^T + b_ih + h_{t-1} W_hh^T + b_hh)."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.weight_ih = nn.Parameter(torch.empty(hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.bias_ih = nn.Parameter(torch.zeros(hidden_size))
        self.bias_hh = nn.Parameter(torch.zeros(hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Standard PyTorch-style init: U(-1/sqrt(H), 1/sqrt(H))
        k = 1.0 / math.sqrt(self.hidden_size)
        for w in self.parameters():
            nn.init.uniform_(w, -k, k)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        h_t = torch.tanh(
            x_t @ self.weight_ih.T + self.bias_ih + h_prev @ self.weight_hh.T + self.bias_hh
        )
        return h_t


class RNN(nn.Module):
    """Multi-layer vanilla RNN built by unrolling RNNCell over time."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cells = nn.ModuleList(
            [RNNCell(input_size if i == 0 else hidden_size, hidden_size) for i in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, seq_len, input_size)
        batch, seq_len, _ = x.shape
        device = x.device
        if h0 is None:
            h0 = torch.zeros(self.num_layers, batch, self.hidden_size, device=device)

        h_t = [h0[layer] for layer in range(self.num_layers)]
        outputs = []

        for t in range(seq_len):
            layer_input = x[:, t, :]
            for layer, cell in enumerate(self.cells):
                h_t[layer] = cell(layer_input, h_t[layer])
                layer_input = self.dropout(h_t[layer]) if layer < self.num_layers - 1 else h_t[layer]
            outputs.append(h_t[-1])

        output = torch.stack(outputs, dim=1)          # (batch, seq_len, hidden_size)
        h_n = torch.stack(h_t, dim=0)                  # (num_layers, batch, hidden_size)
        return output, h_n


# --------------------------------------------------------------------------- #
# LSTM
# --------------------------------------------------------------------------- #
class LSTMCell(nn.Module):
    """
    Single LSTM step with the 4 gates fused into one matmul each, split after:
        i_t = sigma(W_ii x_t + b_ii + W_hi h_{t-1} + b_hi)   input gate
        f_t = sigma(W_if x_t + b_if + W_hf h_{t-1} + b_hf)   forget gate
        g_t = tanh (W_ig x_t + b_ig + W_hg h_{t-1} + b_hg)   candidate cell
        o_t = sigma(W_io x_t + b_io + W_ho h_{t-1} + b_ho)   output gate
        c_t = f_t * c_{t-1} + i_t * g_t
        h_t = o_t * tanh(c_t)
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.weight_ih = nn.Parameter(torch.empty(4 * hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(4 * hidden_size, hidden_size))
        self.bias_ih = nn.Parameter(torch.zeros(4 * hidden_size))
        self.bias_hh = nn.Parameter(torch.zeros(4 * hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        k = 1.0 / math.sqrt(self.hidden_size)
        for w in self.parameters():
            nn.init.uniform_(w, -k, k)
        # Forget-gate bias initialised to 1 (Jozefowicz et al., 2015) — helps
        # gradients flow early in training by keeping the cell state open.
        with torch.no_grad():
            H = self.hidden_size
            self.bias_ih[H:2 * H].fill_(1.0)

    def forward(
        self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = state
        gates = x_t @ self.weight_ih.T + self.bias_ih + h_prev @ self.weight_hh.T + self.bias_hh
        i_t, f_t, g_t, o_t = gates.chunk(4, dim=-1)

        i_t = torch.sigmoid(i_t)
        f_t = torch.sigmoid(f_t)
        g_t = torch.tanh(g_t)
        o_t = torch.sigmoid(o_t)

        c_t = f_t * c_prev + i_t * g_t
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t


class LSTM(nn.Module):
    """Multi-layer LSTM built by unrolling LSTMCell over time."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cells = nn.ModuleList(
            [LSTMCell(input_size if i == 0 else hidden_size, hidden_size) for i in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, seq_len, _ = x.shape
        device = x.device
        if state is None:
            h0 = torch.zeros(self.num_layers, batch, self.hidden_size, device=device)
            c0 = torch.zeros(self.num_layers, batch, self.hidden_size, device=device)
        else:
            h0, c0 = state

        h_t = [h0[layer] for layer in range(self.num_layers)]
        c_t = [c0[layer] for layer in range(self.num_layers)]
        outputs = []

        for t in range(seq_len):
            layer_input = x[:, t, :]
            for layer, cell in enumerate(self.cells):
                h_t[layer], c_t[layer] = cell(layer_input, (h_t[layer], c_t[layer]))
                layer_input = self.dropout(h_t[layer]) if layer < self.num_layers - 1 else h_t[layer]
            outputs.append(h_t[-1])

        output = torch.stack(outputs, dim=1)
        h_n = torch.stack(h_t, dim=0)
        c_n = torch.stack(c_t, dim=0)
        return output, (h_n, c_n)


# --------------------------------------------------------------------------- #
# GRU
# --------------------------------------------------------------------------- #
class GRUCell(nn.Module):
    """
    Single GRU step:
        r_t = sigma(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr)     reset gate
        z_t = sigma(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz)     update gate
        n_t = tanh (W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn))  candidate
        h_t = (1 - z_t) * n_t + z_t * h_{t-1}
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.weight_ih = nn.Parameter(torch.empty(3 * hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(3 * hidden_size, hidden_size))
        self.bias_ih = nn.Parameter(torch.zeros(3 * hidden_size))
        self.bias_hh = nn.Parameter(torch.zeros(3 * hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        k = 1.0 / math.sqrt(self.hidden_size)
        for w in self.parameters():
            nn.init.uniform_(w, -k, k)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        gi = x_t @ self.weight_ih.T + self.bias_ih
        gh = h_prev @ self.weight_hh.T + self.bias_hh
        i_r, i_z, i_n = gi.chunk(3, dim=-1)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)

        r_t = torch.sigmoid(i_r + h_r)
        z_t = torch.sigmoid(i_z + h_z)
        n_t = torch.tanh(i_n + r_t * h_n)
        h_t = (1 - z_t) * n_t + z_t * h_prev
        return h_t


class GRU(nn.Module):
    """Multi-layer GRU built by unrolling GRUCell over time."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cells = nn.ModuleList(
            [GRUCell(input_size if i == 0 else hidden_size, hidden_size) for i in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = x.shape
        device = x.device
        if h0 is None:
            h0 = torch.zeros(self.num_layers, batch, self.hidden_size, device=device)

        h_t = [h0[layer] for layer in range(self.num_layers)]
        outputs = []

        for t in range(seq_len):
            layer_input = x[:, t, :]
            for layer, cell in enumerate(self.cells):
                h_t[layer] = cell(layer_input, h_t[layer])
                layer_input = self.dropout(h_t[layer]) if layer < self.num_layers - 1 else h_t[layer]
            outputs.append(h_t[-1])

        output = torch.stack(outputs, dim=1)
        h_n = torch.stack(h_t, dim=0)
        return output, h_n


# --------------------------------------------------------------------------- #
# Forecasting head
# --------------------------------------------------------------------------- #
RecurrentType = Literal["rnn", "lstm", "gru"]


class ForecastModel(nn.Module):
    """
    Sequence -> single-step-ahead forecaster.

    Feeds a window of `input_size`-dim observations through a recurrent
    encoder (from-scratch RNN/LSTM/GRU above) and reads out the final
    hidden state through a small MLP head to predict the next value(s).
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 1,
        cell_type: RecurrentType = "lstm",
        dropout: float = 0.2,
    ):
        super().__init__()
        self.cell_type = cell_type

        if cell_type == "rnn":
            self.encoder = RNN(input_size, hidden_size, num_layers, dropout)
        elif cell_type == "lstm":
            self.encoder = LSTM(input_size, hidden_size, num_layers, dropout)
        elif cell_type == "gru":
            self.encoder = GRU(input_size, hidden_size, num_layers, dropout)
        else:
            raise ValueError(f"Unknown cell_type: {cell_type!r}")

        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        output, _ = self.encoder(x)
        last_hidden = output[:, -1, :]     # (batch, hidden_size)
        return self.head(last_hidden)      # (batch, output_size)
