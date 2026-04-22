from __future__ import annotations

import torch

from deep_derivatives.data.normalization import MinMaxNormalizer
from deep_derivatives.pinn.derivatives import first_derivative, second_derivative


def black_scholes_pde_residual(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
) -> torch.Tensor:
    """
    Compute the Black-Scholes PDE residual using time-to-maturity tau.

    The input ordering is assumed to be:
        [S, K, r, sigma, tau]

    The PDE written in terms of tau = T - t is:
        dV/dtau
        - 0.5 * sigma^2 * S^2 * d2V/dS2
        - r * S * dV/dS
        + r * V
        = 0

    Args:
        model: Neural network model representing the option price.
        inputs: Input tensor of shape [batch_size, 5].
            These are the inputs fed to the model. If a normalizer is used,
            then inputs are assumed to already be normalized.
        normalizer: Optional MinMaxNormalizer used to recover original scales.

    Returns:
        Tensor of shape [batch_size, 1] containing the PDE residual.
    """
    # Ensure the inputs are differentiable
    inputs = inputs.clone().detach().requires_grad_(True)

    # Forward pass through the model
    value = model(inputs)

    # Input column indices
    s_idx = 0
    k_idx = 1
    r_idx = 2
    sigma_idx = 3
    tau_idx = 4

    # Extract the model-side derivatives with respect to the current input space
    dV_dS_model = first_derivative(value, inputs, s_idx)
    d2V_dS2_model = second_derivative(value, inputs, s_idx)
    dV_dtau_model = first_derivative(value, inputs, tau_idx)

    # Recover the original physical variables S, r, sigma, tau
    # These are needed inside the Black-Scholes PDE coefficients.
    if normalizer is not None:
        inputs_original = normalizer.inverse_transform(inputs)

        # Scale factors for chain-rule correction
        s_scale = normalizer.x_max[s_idx] - normalizer.x_min[s_idx]
        tau_scale = normalizer.x_max[tau_idx] - normalizer.x_min[tau_idx]

        # Convert derivatives back to the original variable scale
        dV_dS = dV_dS_model / s_scale
        d2V_dS2 = d2V_dS2_model / (s_scale ** 2)
        dV_dtau = dV_dtau_model / tau_scale
    else:
        inputs_original = inputs
        dV_dS = dV_dS_model
        d2V_dS2 = d2V_dS2_model
        dV_dtau = dV_dtau_model

    # Extract the original variables needed in the PDE
    S = inputs_original[:, s_idx : s_idx + 1]
    r = inputs_original[:, r_idx : r_idx + 1]
    sigma = inputs_original[:, sigma_idx : sigma_idx + 1]

    # Black-Scholes residual in time-to-maturity form
    residual = (
        dV_dtau
        - 0.5 * sigma**2 * S**2 * d2V_dS2
        - r * S * dV_dS
        + r * value
    )

    return residual