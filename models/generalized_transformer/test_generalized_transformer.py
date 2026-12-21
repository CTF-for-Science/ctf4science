"""Architecture tests; training is tested in test/test_windowed_training.py."""

import torch
from generalized_transformer import TransformerNetwork


def test_order_of_the_lookback_matters():
    network = TransformerNetwork(16, 1, 4, 96)
    torch.nn.init.normal_(network.head.weight)
    past, future = torch.randn(2, 96, 6), torch.randn(2, 96, 4)
    swapped = past.clone()
    swapped[:, [3, 40]] = past[:, [40, 3]]
    assert not torch.allclose(network(past, future), network(swapped, future))


def test_one_step_has_no_covariates():
    assert TransformerNetwork(16, 2, 4, 1)(torch.randn(2, 96, 6), None).shape == (2, 1)
