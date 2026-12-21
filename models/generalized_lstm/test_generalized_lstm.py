"""Architecture tests; training is tested in test/test_windowed_training.py."""

import torch
from generalized_lstm import LSTMNetwork


def test_forecast_steps_depend_only_on_earlier_covariates():
    network = LSTMNetwork(8, 3)
    torch.nn.init.normal_(network.head.weight)
    past, future = torch.randn(2, 96, 6), torch.randn(2, 96, 4)
    changed = future.clone()
    changed[:, 50:] += 1
    a, b = network(past, future), network(past, changed)
    torch.testing.assert_close(a[:, :50], b[:, :50])
    assert not torch.allclose(a[:, 50:], b[:, 50:])


def test_one_step_has_no_covariates():
    assert LSTMNetwork(8, 3)(torch.randn(2, 96, 6), None).shape == (2, 1)
