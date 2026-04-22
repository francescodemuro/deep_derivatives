from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


def get_activation(name: str) -> nn.Module:
    """
    Return the PyTorch activation module associated with the given name.

    This helper makes the network configuration more flexible, since
    we can switch activation functions without modifying the model code.
    """
    name = name.lower()

    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "softplus":
        return nn.Softplus()
    if name == "sigmoid":
        return nn.Sigmoid()

    raise ValueError(f"Unsupported activation: {name}")


@dataclass
class MLPConfig:
    """
    Configuration object for the multilayer perceptron.

    Attributes:
        input_dim: Number of input features.
        output_dim: Number of output features.
        hidden_dim: Width of each hidden layer.
        num_hidden_layers: Number of hidden layers.
        activation: Name of the activation function.
    """
    input_dim: int
    output_dim: int = 1
    hidden_dim: int = 128
    num_hidden_layers: int = 4
    activation: str = "tanh"


class MLP(nn.Module):
    """
    Fully-connected multilayer perceptron.

    Architecture:
        input -> hidden layers with activations -> output

    This class is intentionally simple and reusable. It will serve as the
    base model for both supervised learning and physics-informed training.
    """

    def __init__(self, config: MLPConfig) -> None:
        super().__init__()

        layers: list[nn.Module] = []

        # First layer: maps the input features to the hidden dimension
        layers.append(nn.Linear(config.input_dim, config.hidden_dim))
        layers.append(get_activation(config.activation))

        # Hidden layers: keep the same hidden dimension throughout
        for _ in range(config.num_hidden_layers - 1):
            layers.append(nn.Linear(config.hidden_dim, config.hidden_dim))
            layers.append(get_activation(config.activation))

        # Output layer: maps the last hidden representation to the output
        # No activation is used here because pricing is a regression task
        layers.append(nn.Linear(config.hidden_dim, config.output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the forward pass of the model.

        Args:
            x: Input tensor of shape [batch_size, input_dim].

        Returns:
            Output tensor of shape [batch_size, output_dim].
        """
        return self.network(x)