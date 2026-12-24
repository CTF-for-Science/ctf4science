"""Generalized Transformer: a Transformer encoder pretrained on all source buildings."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from ctf4science.windowed_training import (
    LEVEL_FEATURE,
    LOOKBACK,
    N_FUTURE_FEATURES,
    N_PAST_FEATURES,
    WindowedNeuralModel,
)


def sinusoidal_positions(length: int, dim: int) -> torch.Tensor:
    """Return the (length, dim) positional encoding of Vaswani et al."""
    position = torch.arange(length).float()[:, None]
    rate = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    table = torch.zeros(length, dim)
    table[:, 0::2] = torch.sin(position * rate)
    table[:, 1::2] = torch.cos(position * rate)
    return table


class EncoderLayer(nn.Module):
    """Pre-norm self-attention and feed-forward block."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.project = nn.Linear(d_model, d_model)
        self.expand = nn.Linear(d_model, 4 * d_model)
        self.contract = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        batch, steps, width = x.shape
        heads = self.qkv(self.norm1(x)).view(batch, steps, 3, self.n_heads, width // self.n_heads)
        query, key, value = heads.permute(2, 0, 3, 1, 4).unbind(0)  # each (batch, head, step, width per head)
        attended = F.scaled_dot_product_attention(query, key, value)
        x = x + self.project(attended.transpose(1, 2).reshape(batch, steps, width))
        return x + self.contract(F.gelu(self.expand(self.norm2(x))))


class TransformerNetwork(nn.Module):
    r"""Encoder over one token per time step: the lookback and, for horizon 96, the forecast period.

    Lookback tokens embed the 6 past features, forecast tokens the 4 covariates and the last seen
    temperature. Every token attends to every other, since all covariates are known in advance. A
    linear layer reads the temperature change from each forecast token. For horizon 1, which has
    no covariates, it reads the last lookback token.
    """

    def __init__(self, d_model: int, num_layers: int, n_heads: int, horizon: int):
        super().__init__()
        self.horizon = horizon
        self.embed_past = nn.Linear(N_PAST_FEATURES, d_model)
        if horizon > 1:
            self.embed_future = nn.Linear(N_FUTURE_FEATURES + 1, d_model)
        self.layers = nn.ModuleList(EncoderLayer(d_model, n_heads) for _ in range(num_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head.weight)  # the untrained network is the persistence forecast
        nn.init.zeros_(self.head.bias)
        self.register_buffer("positions", sinusoidal_positions(LOOKBACK + horizon, d_model), persistent=False)

    def forward(self, past, future):
        x = self.embed_past(past)
        steps = 1
        if future is not None:
            steps = future.shape[1]
            last_level = past[:, -1:, [LEVEL_FEATURE]].expand(-1, steps, -1)
            future_tokens = self.embed_future(torch.cat([future, last_level], dim=-1))
            x = torch.cat([x, future_tokens], dim=1)
        x = x + self.positions[: x.shape[1]]
        for layer in self.layers:
            x = layer(x)
        return self.head(self.norm(x[:, -steps:])).squeeze(-1)


class GeneralizedTransformer(WindowedNeuralModel):
    """See `WindowedNeuralModel` for training and prediction."""

    architecture_keys = ("d_model", "num_layers", "n_heads")

    def build_network(self, architecture, horizon):
        a = {k: int(v) for k, v in architecture.items()}
        return TransformerNetwork(a["d_model"], a["num_layers"], a["n_heads"], horizon)

    @staticmethod
    def bytes_per_window(architecture, horizon):
        """Proportional to steps and width; measured with 1 to 4 layers of width 64 to 384."""
        steps = LOOKBACK + (horizon if horizon > 1 else 0)
        return steps * int(architecture["d_model"]) * (72 * int(architecture["num_layers"]) + 21)
