from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RecurrentCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        """
        A simple GRU cell implemented from scratch.

        Args:
            input_dim: Dimension of input at each time step.
            hidden_dim: Hidden state dimension.
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.x2h = nn.Linear(input_dim, 3 * hidden_dim, bias=True)
        self.h2h = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, input_dim)
            h_prev: (B, hidden_dim)
        Returns:
            h_new: (B, hidden_dim)
        """
        gates = self.x2h(x) + self.h2h(h_prev)
        r, z, n = gates.chunk(3, dim=-1)

        r = torch.sigmoid(r)
        z = torch.sigmoid(z)
        n = torch.tanh(n + r * 0.0)

        x_g = self.x2h(x)
        h_g = self.h2h(h_prev)
        xr, xz, xn = x_g.chunk(3, dim=-1)
        hr, hz, hn = h_g.chunk(3, dim=-1)

        r = torch.sigmoid(xr + hr)
        z = torch.sigmoid(xz + hz)
        n = torch.tanh(xn + r * hn)

        h_new = (1.0 - z) * n + z * h_prev
        return h_new


def _run_rnn_direction(
    cell: RecurrentCell,
    x_seq: torch.Tensor,
    lengths: torch.Tensor,
    reverse: bool = False
) -> torch.Tensor:
    """
    Run one GRU direction over a sequence.

    Args:
        cell: RecurrentCell
        x_seq: (B, T, Din)
        lengths: (B,)
        reverse: if True, run from T-1 -> 0

    Returns:
        outputs: (B, T, H) with zeros on padded positions
    """
    B, T, _ = x_seq.shape
    H = cell.hidden_dim
    device = x_seq.device

    h = torch.zeros(B, H, device=device, dtype=x_seq.dtype)
    out = torch.zeros(B, T, H, device=device, dtype=x_seq.dtype)

    time_indices = range(T-1, -1, -1) if reverse else range(T)

    for t in time_indices:
        active = (lengths > t) 
        if active.any():
            x_t = x_seq[active, t]
            h_prev = h[active]
            h_new = cell(x_t, h_prev)
            h[active] = h_new
            out[active, t] = h_new

    return out


class RecurrentEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        pad_token: int,
        bidirectional: bool = False,
        dropout: float = 0.0
    ):
        """
        Recurrent encoder built from scratch GRU cells.

        Outputs per timestep hidden states (zeros on padded positions).
        """
        super().__init__()
        self.pad_token = pad_token
        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=pad_token)
        self.dropout = nn.Dropout(dropout)

        self.fwd_cells = nn.ModuleList()
        self.bwd_cells = nn.ModuleList() if bidirectional else None

        in_dim = embed_dim
        for layer in range(num_layers):
            self.fwd_cells.append(RecurrentCell(in_dim, hidden_dim))
            if bidirectional:
                self.bwd_cells.append(RecurrentCell(in_dim, hidden_dim))
                in_dim = 2 * hidden_dim
            else:
                in_dim = hidden_dim

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T)
            lengths: (B,)
        Returns:
            (B, T, H) or (B, T, 2H)
        """
        x_emb = self.embedding(x)

        h_seq = x_emb
        for layer_idx in range(self.num_layers):
            fwd_out = _run_rnn_direction(self.fwd_cells[layer_idx], h_seq, lengths, reverse=False)

            if self.bidirectional:
                bwd_out = _run_rnn_direction(self.bwd_cells[layer_idx], h_seq, lengths, reverse=True)
                h_seq = torch.cat([fwd_out, bwd_out], dim=-1)
            else:
                h_seq = fwd_out

            if layer_idx < self.num_layers - 1:
                h_seq = self.dropout(h_seq)

        return h_seq


class RecurrentClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        pad_token: int,
        bidirectional: bool = False,
        dropout: float = 0.0
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim

        self.encoder = RecurrentEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            pad_token=pad_token,
            bidirectional=bidirectional,
            dropout=dropout
        )

        out_dim = 2 * hidden_dim if bidirectional else hidden_dim
        self.head = nn.Linear(out_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        return_last_step_only: bool = True
    ) -> torch.Tensor:
        """
        If return_last_step_only:
            returns (B, C)
        else:
            returns (B, T, C)
        """
        h = self.encoder(x, lengths)
        if not return_last_step_only:
            return self.head(h)

        B, T, D = h.shape
        idx = (lengths - 1).clamp(min=0)
        batch_idx = torch.arange(B, device=h.device)

        if not self.bidirectional:
            last = h[batch_idx, idx, :]
        else:
            fwd_last = h[batch_idx, idx, :self.hidden_dim]
            bwd_first = h[:, 0, self.hidden_dim:]
            last = torch.cat([fwd_last, bwd_first], dim=-1)

        logits = self.head(last)
        return logits
