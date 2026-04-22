from __future__ import annotations

import math

import torch


def normal_cdf(x: torch.Tensor) -> torch.Tensor:
    """
    Compute the standard normal cumulative distribution function.

    This implementation uses the error function available in PyTorch:
        Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))

    Args:
        x: Input tensor.

    Returns:
        Tensor containing the CDF values.
    """
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def bs_call_price(
    s: torch.Tensor,
    k: torch.Tensor,
    r: torch.Tensor,
    sigma: torch.Tensor,
    tau: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute the Black-Scholes price of a European call option.

    The formula is:
        C = S * N(d1) - K * exp(-r * tau) * N(d2)

    where:
        d1 = [ln(S / K) + (r + 0.5 * sigma^2) * tau] / [sigma * sqrt(tau)]
        d2 = d1 - sigma * sqrt(tau)

    Args:
        s: Spot price tensor.
        k: Strike tensor.
        r: Risk-free rate tensor.
        sigma: Volatility tensor.
        tau: Time to maturity tensor.
        eps: Small positive constant used for numerical stability.

    Returns:
        Tensor containing the Black-Scholes call prices.
    """
    # Clamp inputs to avoid numerical issues such as division by zero
    # or log of zero when working with tensors.
    s = torch.clamp(s, min=eps)
    k = torch.clamp(k, min=eps)
    sigma = torch.clamp(sigma, min=eps)
    tau = torch.clamp(tau, min=eps)

    sqrt_tau = torch.sqrt(tau)

    d1 = (torch.log(s / k) + (r + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau

    return s * normal_cdf(d1) - k * torch.exp(-r * tau) * normal_cdf(d2)