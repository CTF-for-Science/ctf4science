"""Architecture tests; training is tested in test/test_windowed_training.py."""

import torch
from tide import TiDENetwork


def test_linear_residual_reaches_the_output():
    network = TiDENetwork(16, 1, 4, 4, 8, 96)
    torch.nn.init.ones_(network.linear.weight)
    past, future = torch.randn(2, 96, 6), torch.randn(2, 96, 4)
    expected = past[..., -1].sum(1, keepdim=True).expand(-1, 96)
    torch.testing.assert_close(network(past, future), expected)


def test_one_step_has_no_covariates():
    assert TiDENetwork(16, 2, 4, 4, 8, 1)(torch.randn(2, 96, 6), None).shape == (2, 1)
