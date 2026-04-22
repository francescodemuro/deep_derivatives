from __future__ import annotations

import torch


def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute the mean absolute error.

    Args:
        pred: Predicted values.
        target: Ground-truth values.

    Returns:
        Mean absolute error as a Python float.
    """
    return torch.mean(torch.abs(pred - target)).item()


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute the root mean squared error.

    Args:
        pred: Predicted values.
        target: Ground-truth values.

    Returns:
        Root mean squared error as a Python float.
    """
    return torch.sqrt(torch.mean((pred - target) ** 2)).item()


def mape(
    pred: torch.Tensor,
    target: torch.Tensor,
    min_target: float = 1e-2,
) -> float:
    """
    Compute a robust mean absolute percentage error.

    The metric is computed only on targets larger than min_target.
    This avoids unstable percentage errors when option prices are
    extremely close to zero.

    Args:
        pred: Predicted values.
        target: Ground-truth values.
        min_target: Minimum target value required to include a sample.

    Returns:
        Mean absolute percentage error as a percentage.
    """
    mask = torch.abs(target) > min_target

    if mask.sum() == 0:
        return float("nan")

    pred_filtered = pred[mask]
    target_filtered = target[mask]

    return (
        100.0 * torch.mean(torch.abs((pred_filtered - target_filtered) / target_filtered))
    ).item()