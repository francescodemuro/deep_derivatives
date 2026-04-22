from __future__ import annotations

import torch
import torch.nn.functional as F

from deep_derivatives.data.normalization import MinMaxNormalizer
from deep_derivatives.losses.boundary import terminal_loss_call
from deep_derivatives.pinn.bs_residual import black_scholes_pde_residual


def black_scholes_pinn_loss(
    model: torch.nn.Module,
    interior_inputs: torch.Tensor,
    terminal_inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
    lambda_pde: float = 1.0,
    lambda_terminal: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute the total PINN loss for the Black-Scholes equation.

    The total loss is a weighted sum of:
        - PDE residual loss on interior collocation points
        - terminal condition loss on tau = 0 points

    Args:
        model: Neural network model representing the option price.
        interior_inputs: Interior collocation points of shape [N_interior, 5].
        terminal_inputs: Terminal points of shape [N_terminal, 5].
        normalizer: Optional normalizer used to recover original variable scales.
        lambda_pde: Weight applied to the PDE loss term.
        lambda_terminal: Weight applied to the terminal loss term.

    Returns:
        A tuple:
            - total_loss: scalar tensor used for backpropagation
            - metrics: dictionary containing detached scalar values for logging
    """
    # Compute the PDE residual on interior points
    residual = black_scholes_pde_residual(
        model=model,
        inputs=interior_inputs,
        normalizer=normalizer,
    )

    # PDE loss: mean squared residual
    pde_loss = torch.mean(residual**2)

    # Terminal condition loss
    terminal_loss = terminal_loss_call(
        model=model,
        inputs=terminal_inputs,
        normalizer=normalizer,
    )

    # Weighted total loss
    total_loss = lambda_pde * pde_loss + lambda_terminal * terminal_loss

    # Detached logging values
    metrics = {
        "total_loss": total_loss.item(),
        "pde_loss": pde_loss.item(),
        "terminal_loss": terminal_loss.item(),
    }

    return total_loss, metrics