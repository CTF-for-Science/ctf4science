"""Generalized TiDE: the Time-series Dense Encoder (Das et al., 2023) pretrained on all source buildings."""

import torch
import torch.nn.functional as F
from torch import nn

from ctf4science.windowed_training import (
    LOOKBACK,
    N_FUTURE_FEATURES,
    N_PAST_FEATURES,
    WindowedNeuralModel,
)


class ResidualBlock(nn.Module):
    """The paper's block: one hidden ReLU layer plus a linear skip, then layer norm."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int, layer_norm: bool = True):
        super().__init__()
        self.hidden, self.out = nn.Linear(n_in, n_hidden), nn.Linear(n_hidden, n_out)
        self.skip = nn.Linear(n_in, n_out)
        self.norm = nn.LayerNorm(n_out) if layer_norm else nn.Identity()

    def forward(self, x):
        return self.norm(self.out(F.relu(self.hidden(x))) + self.skip(x))


class TiDENetwork(nn.Module):
    r"""TiDE with the lookback covariates, the last seen temperature level and, for horizon 96, future covariates.

    A feature projection reduces each step's covariates to `temporal_width` numbers. The dense
    encoder reads them flattened, with the lookback temperatures (relative to the last one) and the
    temperature level. The dense decoder returns `decoder_output_dim` numbers per forecast step,
    and the temporal decoder combines them with that step's projected covariates. A linear map from
    the lookback temperatures to the forecast is added at the end.
    """

    def __init__(self, hidden_size, num_layers, temporal_width, decoder_output_dim, temporal_hidden, horizon):
        super().__init__()
        self.horizon, self.decoder_output_dim = horizon, decoder_output_dim
        covariate_steps = LOOKBACK + (horizon if horizon > 1 else 0)
        self.project = ResidualBlock(N_FUTURE_FEATURES, hidden_size, temporal_width)
        sizes = [LOOKBACK + 1 + covariate_steps * temporal_width] + [hidden_size] * num_layers
        self.encoder = nn.Sequential(*(ResidualBlock(a, hidden_size, b) for a, b in zip(sizes, sizes[1:])))
        sizes = [hidden_size] * num_layers + [decoder_output_dim * horizon]
        self.decoder = nn.Sequential(*(ResidualBlock(a, hidden_size, b) for a, b in zip(sizes, sizes[1:])))
        # No layer norm here: over a single output it would return a constant.
        width = decoder_output_dim + (temporal_width if horizon > 1 else 0)
        self.temporal = ResidualBlock(width, temporal_hidden, 1, layer_norm=False)
        self.linear = nn.Linear(LOOKBACK, horizon)
        # The untrained network is the persistence forecast.
        for layer in (self.temporal.out, self.temporal.skip, self.linear):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, past, future):
        covariates, level, change = past[..., :N_FUTURE_FEATURES], past[:, -1, N_PAST_FEATURES - 2], past[..., -1]
        if future is not None:
            covariates = torch.cat([covariates, future], dim=1)
        projected = self.project(covariates)
        code = self.encoder(torch.cat([change, level[:, None], projected.flatten(1)], dim=1))
        steps = self.decoder(code).reshape(past.shape[0], self.horizon, self.decoder_output_dim)
        if future is not None:
            steps = torch.cat([steps, projected[:, LOOKBACK:]], dim=-1)
        return self.temporal(steps).squeeze(-1) + self.linear(change)


class TiDE(WindowedNeuralModel):
    """See `WindowedNeuralModel` for training and prediction."""

    architecture_keys = ("hidden_size", "num_layers", "temporal_width", "decoder_output_dim", "temporal_hidden")

    def build_network(self, architecture, horizon):
        return TiDENetwork(**{k: int(v) for k, v in architecture.items()}, horizon=horizon)
