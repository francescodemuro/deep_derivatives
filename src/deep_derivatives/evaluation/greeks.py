from __future__ import annotations

import torch


def compute_delta_gamma(
    model: torch.nn.Module,
    s: float,
    k: float,
    r: float,
    sigma: float,
    tau: float,
    device: str = "cpu",
) -> tuple[float, float, float]:
    """
    Compute the model price, Delta, and Gamma for a single input point.

    The input is interpreted as:
        x = [S, K, r, sigma, tau]

    Delta is the derivative of the model output with respect to S.
    Gamma is the second derivative of the model output with respect to S.

    Args:
        model: Trained PyTorch model.
        s: Spot price.
        k: Strike.
        r: Risk-free rate.
        sigma: Volatility.
        tau: Time to maturity.
        device: Device on which the computation is performed.

    Returns:
        A tuple (price, delta, gamma) as Python floats.
    """
    model.eval()

    # Create a single input point with shape [1, 5]
    x = torch.tensor(
        [[s, k, r, sigma, tau]],
        dtype=torch.float32,
        device=device,
    )

    # We need gradients with respect to the input
    x.requires_grad_(True)

    # Forward pass: compute the model price
    value = model(x)

    # First derivative with respect to the full input vector
    # The output has shape [1, 1], so we sum it to obtain a scalar
    first_grad = torch.autograd.grad(
        value.sum(),
        x,
        create_graph=True,
    )[0]

    # Delta is the derivative with respect to the first input: S
    delta = first_grad[0, 0]

    # Second derivative: differentiate Delta with respect to x again
    second_grad = torch.autograd.grad(
        delta,
        x,
        retain_graph=False,
    )[0]

    # Gamma is the second derivative with respect to S
    gamma = second_grad[0, 0]

    return value.item(), delta.item(), gamma.item()