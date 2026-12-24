"""Generalized LSTM: one LSTM pretrained on all source buildings (after Koch et al. and Raisch et al.)."""

import torch
from torch import nn

from ctf4science.windowed_training import LEVEL_FEATURE, LOOKBACK, N_PAST_FEATURES, WindowedNeuralModel


class LSTMNetwork(nn.Module):
    r"""Stacked LSTM over the lookback and, for horizon 96, on through the forecast period.

    Every step's input is the 6 past features and a flag that is 1 in the forecast period. There,
    the indoor temperature is unknown, so its two features hold the last seen value and 0. A linear
    layer reads the temperature change from the hidden state of each forecast step. For horizon 1,
    which has no covariates, it reads the state after the lookback.
    """

    vmap_supported = False  # see `ctf4science.windowed_training.stacked_forward`

    def __init__(self, hidden_size: int, num_layers: int):
        super().__init__()
        self.lstm = nn.LSTM(N_PAST_FEATURES + 1, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.head.weight)  # the untrained network is the persistence forecast
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def sequence(past, future):
        """Join (..., 96, 6) past and (..., horizon, 4) future features into one input sequence."""
        past_flag = torch.zeros_like(past[..., :1])
        past_steps = torch.cat([past, past_flag], dim=-1)
        if future is None:
            return past_steps
        last_level = past[..., -1:, [LEVEL_FEATURE]].expand(*future.shape[:-1], 1)
        no_change = torch.zeros_like(last_level)
        future_flag = torch.ones_like(last_level)
        future_steps = torch.cat([future, last_level, no_change, future_flag], dim=-1)
        return torch.cat([past_steps, future_steps], dim=-2)

    def forward(self, past, future):
        steps = 1 if future is None else future.shape[-2]
        hidden, _ = self.lstm(self.sequence(past, future))
        return self.head(hidden[:, -steps:]).squeeze(-1)


class GeneralizedLSTM(WindowedNeuralModel):
    """See `WindowedNeuralModel` for training and prediction."""

    architecture_keys = ("hidden_size", "num_layers")

    def build_network(self, architecture, horizon):
        return LSTMNetwork(int(architecture["hidden_size"]), int(architecture["num_layers"]))

    @staticmethod
    def bytes_per_window(architecture, horizon):
        """Proportional to steps, layers and width; measured with 1 to 4 layers of 64 to 512 units."""
        steps = LOOKBACK + (horizon if horizon > 1 else 0)
        return 27 * steps * int(architecture["num_layers"]) * int(architecture["hidden_size"])
