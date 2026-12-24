"""Generalized TiDE: the Time-series Dense Encoder (Das et al., 2023) pretrained on all source buildings."""

import torch
import torch.nn.functional as F
from torch import nn

from ctf4science.windowed_training import (
    LEVEL_FEATURE,
    LOOKBACK,
    N_FUTURE_FEATURES,
    WindowedNeuralModel,
)


class ResidualBlock(nn.Module):
    """The paper's block: one hidden ReLU layer plus a linear skip, then layer norm."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int, layer_norm: bool = True):
        super().__init__()
        self.hidden = nn.Linear(n_in, n_hidden)
        self.out = nn.Linear(n_hidden, n_out)
        self.skip = nn.Linear(n_in, n_out)
        self.norm = nn.LayerNorm(n_out) if layer_norm else nn.Identity()

    def forward(self, x):
        return self.norm(self.out(F.relu(self.hidden(x))) + self.skip(x))


def residual_stack(sizes: list[int], n_hidden: int) -> nn.Sequential:
    """Chain residual blocks that map sizes[0] to sizes[1], sizes[1] to sizes[2], and so on."""
    blocks = [ResidualBlock(n_in, n_hidden, n_out) for n_in, n_out in zip(sizes, sizes[1:])]
    return nn.Sequential(*blocks)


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
        self.horizon = horizon
        self.decoder_output_dim = decoder_output_dim
        covariate_steps = LOOKBACK + (horizon if horizon > 1 else 0)
        self.project = ResidualBlock(N_FUTURE_FEATURES, hidden_size, temporal_width)
        n_encoder_inputs = LOOKBACK + 1 + covariate_steps * temporal_width
        self.encoder = residual_stack([n_encoder_inputs] + [hidden_size] * num_layers, hidden_size)
        self.decoder = residual_stack([hidden_size] * num_layers + [decoder_output_dim * horizon], hidden_size)
        # No layer norm here: over a single output it would return a constant.
        width = decoder_output_dim + (temporal_width if horizon > 1 else 0)
        self.temporal = ResidualBlock(width, temporal_hidden, 1, layer_norm=False)
        self.linear = nn.Linear(LOOKBACK, horizon)
        # The untrained network is the persistence forecast.
        for layer in (self.temporal.out, self.temporal.skip, self.linear):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, past, future):
        covariates = past[..., :N_FUTURE_FEATURES]
        last_level = past[:, -1, [LEVEL_FEATURE]]
        change = past[..., -1]
        if future is not None:
            covariates = torch.cat([covariates, future], dim=1)
        projected = self.project(covariates)
        code = self.encoder(torch.cat([change, last_level, projected.flatten(1)], dim=1))
        steps = self.decoder(code).reshape(past.shape[0], self.horizon, self.decoder_output_dim)
        if future is not None:
            steps = torch.cat([steps, projected[:, LOOKBACK:]], dim=-1)
        return self.temporal(steps).squeeze(-1) + self.linear(change)


class TiDE(WindowedNeuralModel):
    """See `WindowedNeuralModel` for training and prediction."""

    architecture_keys = ("hidden_size", "num_layers", "temporal_width", "decoder_output_dim", "temporal_hidden")

    def build_network(self, architecture, horizon):
        return TiDENetwork(**{k: int(v) for k, v in architecture.items()}, horizon=horizon)

    @staticmethod
    def bytes_per_window(architecture, horizon):
        """Proportional to steps and width, because the projection of each step's covariates needs almost all of it."""
        steps = LOOKBACK + (horizon if horizon > 1 else 0)
        return 12 * steps * int(architecture["hidden_size"])
