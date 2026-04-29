from __future__ import annotations

"""Heston PDE residual utilities for PINNs.

Input ordering used throughout this module:
    [S, v, K, r, kappa, theta_v, xi, rho, tau]

The model output is interpreted as the option value, or as a scaled option value
when ``output_scale`` is provided.
"""

import torch

from deep_derivatives.data.normalization import MinMaxNormalizer
from deep_derivatives.pinn.derivatives import first_derivative, second_derivative


def heston_pde_residual(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
    output_scale: float = 1.0,
) -> torch.Tensor:
    """Compute the Heston PDE residual in time-to-maturity coordinates.

    The Heston equation in tau coordinates is

        -u_tau + r S u_S + kappa(theta-v)u_v
        + 0.5 v S^2 u_SS + rho xi v S u_Sv
        + 0.5 xi^2 v u_vv - r u = 0.

    This function returns the negative of the left-hand side, which is equivalent
    for squared residual minimization:

        u_tau - r S u_S - ... + r u.
    """
    x = inputs.clone().detach().requires_grad_(True)
    value = model(x) * output_scale

    s_idx = 0
    v_idx = 1
    r_idx = 3
    kappa_idx = 4
    theta_idx = 5
    xi_idx = 6
    rho_idx = 7
    tau_idx = 8

    dV_dS_model = first_derivative(value, x, s_idx)
    dV_dv_model = first_derivative(value, x, v_idx)
    dV_dtau_model = first_derivative(value, x, tau_idx)
    d2V_dS2_model = second_derivative(value, x, s_idx)
    d2V_dv2_model = second_derivative(value, x, v_idx)
    d2V_dSdv_model = first_derivative(dV_dS_model, x, v_idx)

    if normalizer is not None:
        x_original = normalizer.inverse_transform(x)
        scales = normalizer.x_max - normalizer.x_min
        s_scale = scales[s_idx]
        v_scale = scales[v_idx]
        tau_scale = scales[tau_idx]

        dV_dS = dV_dS_model / s_scale
        dV_dv = dV_dv_model / v_scale
        dV_dtau = dV_dtau_model / tau_scale
        d2V_dS2 = d2V_dS2_model / (s_scale**2)
        d2V_dv2 = d2V_dv2_model / (v_scale**2)
        d2V_dSdv = d2V_dSdv_model / (s_scale * v_scale)
    else:
        x_original = x
        dV_dS = dV_dS_model
        dV_dv = dV_dv_model
        dV_dtau = dV_dtau_model
        d2V_dS2 = d2V_dS2_model
        d2V_dv2 = d2V_dv2_model
        d2V_dSdv = d2V_dSdv_model

    S = x_original[:, s_idx : s_idx + 1]
    v = torch.clamp(x_original[:, v_idx : v_idx + 1], min=1e-8)
    r = x_original[:, r_idx : r_idx + 1]
    kappa = x_original[:, kappa_idx : kappa_idx + 1]
    theta_v = x_original[:, theta_idx : theta_idx + 1]
    xi = x_original[:, xi_idx : xi_idx + 1]
    rho = x_original[:, rho_idx : rho_idx + 1]

    residual = (
        dV_dtau
        - r * S * dV_dS
        - kappa * (theta_v - v) * dV_dv
        - 0.5 * v * S**2 * d2V_dS2
        - rho * xi * v * S * d2V_dSdv
        - 0.5 * xi**2 * v * d2V_dv2
        + r * value
    )
    return residual
