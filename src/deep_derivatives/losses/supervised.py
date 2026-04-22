from __future__ import annotations

import torch
import torch.nn.functional as F


def mse_price_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the mean squared error between predicted prices
    and target prices.

    This is the standard supervised regression loss used for the
    Black-Scholes baseline model.

    Args:
        pred: Predicted prices.
        target: Ground-truth prices.

    Returns:
        Scalar tensor representing the MSE loss.
    """
    return F.mse_loss(pred, target)