from __future__ import annotations

import torch


def first_derivative(
    output: torch.Tensor,
    inputs: torch.Tensor,
    input_index: int,
) -> torch.Tensor:
    """
    Compute the first derivative of the model output with respect to one
    input feature.

    Args:
        output: Model output tensor of shape [batch_size, 1] or compatible.
        inputs: Input tensor of shape [batch_size, num_features] with
            requires_grad=True.
        input_index: Index of the input feature with respect to which the
            derivative is taken.

    Returns:
        Tensor of shape [batch_size, 1] containing the first derivative.
    """
    # Compute the gradient of the scalarized output with respect to inputs
    grad = torch.autograd.grad(
        outputs=output.sum(),
        inputs=inputs,
        create_graph=True,
    )[0]

    # Select the derivative with respect to the requested input dimension
    return grad[:, input_index : input_index + 1]


def second_derivative(
    output: torch.Tensor,
    inputs: torch.Tensor,
    input_index: int,
) -> torch.Tensor:
    """
    Compute the second derivative of the model output with respect to one
    input feature.

    Args:
        output: Model output tensor of shape [batch_size, 1] or compatible.
        inputs: Input tensor of shape [batch_size, num_features] with
            requires_grad=True.
        input_index: Index of the input feature with respect to which the
            second derivative is taken.

    Returns:
        Tensor of shape [batch_size, 1] containing the second derivative.
    """
    first = first_derivative(output, inputs, input_index)

    second_grad = torch.autograd.grad(
        outputs=first.sum(),
        inputs=inputs,
        create_graph=True,
    )[0]

    return second_grad[:, input_index : input_index + 1]


def mixed_second_derivative(
    output: torch.Tensor,
    inputs: torch.Tensor,
    first_index: int,
    second_index: int,
) -> torch.Tensor:
    """
    Compute the mixed second derivative of the model output with respect to
    two input features.

    For example, if first_index=0 and second_index=1, this returns:
        d^2 output / (d x_0 d x_1)

    Args:
        output: Model output tensor of shape [batch_size, 1] or compatible.
        inputs: Input tensor of shape [batch_size, num_features] with
            requires_grad=True.
        first_index: Index of the first differentiation variable.
        second_index: Index of the second differentiation variable.

    Returns:
        Tensor of shape [batch_size, 1] containing the mixed second derivative.
    """
    first = first_derivative(output, inputs, first_index)

    second_grad = torch.autograd.grad(
        outputs=first.sum(),
        inputs=inputs,
        create_graph=True,
    )[0]

    return second_grad[:, second_index : second_index + 1]