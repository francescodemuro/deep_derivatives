from __future__ import annotations

import torch
import torch.nn.functional as F

from deep_derivatives.data.normalization import MinMaxNormalizer


def terminal_loss_call(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
) -> torch.Tensor:
    """
    Compute the terminal condition loss for a European call option.

    The input ordering is assumed to be:
        [S, K, r, sigma, tau]

    At maturity (tau = 0), the option price must satisfy:
        V(S, K, r, sigma, 0) = max(S - K, 0)

    Args:
        model: Neural network model representing the option price.
        inputs: Input tensor of shape [batch_size, 5].
            These inputs are fed to the model. If a normalizer is used,
            then inputs are assumed to already be normalized.
        normalizer: Optional MinMaxNormalizer used to recover original scales.

    Returns:
        Scalar tensor containing the terminal MSE loss.
    """
    # Forward pass through the model
    pred = model(inputs)

    # Recover original variables if normalization is used
    if normalizer is not None:
        inputs_original = normalizer.inverse_transform(inputs)
    else:
        inputs_original = inputs

    # Extract the original S and K values
    S = inputs_original[:, 0:1]
    K = inputs_original[:, 1:2]

    # European call payoff at maturity
    payoff = torch.maximum(S - K, torch.zeros_like(S))

    # Mean squared error between model prediction and exact terminal payoff
    return F.mse_loss(pred, payoff)