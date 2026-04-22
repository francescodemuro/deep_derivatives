from __future__ import annotations

from pathlib import Path

import torch

from deep_derivatives.data.datasets import BSDomain
from deep_derivatives.data.normalization import build_bs_input_normalizer
from deep_derivatives.data.samplers import (
    sample_bs_interior_points,
    sample_bs_terminal_points,
)
from deep_derivatives.evaluation.plots import plot_training_history
from deep_derivatives.losses.total_loss import black_scholes_pinn_loss
from deep_derivatives.models.mlp import MLP, MLPConfig


def main() -> None:
    """
    Train a Physics-Informed Neural Network (PINN) for the Black-Scholes PDE.
    """
    # Select the training device automatically
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Output paths
    best_checkpoint_path = "outputs/checkpoints/bs_pinn_best.pt"
    last_checkpoint_path = "outputs/checkpoints/bs_pinn_last.pt"
    figure_path = "outputs/figures/bs_pinn_training_history.png"

    # Problem domain
    domain = BSDomain()

    # Build the input normalizer
    # Since the PINN inputs are sampled directly in this script,
    # we place the normalizer tensors on the same device used for training.
    normalizer = build_bs_input_normalizer(domain, device=device)

    # Define the neural network architecture
    model = MLP(
        MLPConfig(
            input_dim=5,
            output_dim=1,
            hidden_dim=128,
            num_hidden_layers=4,
            activation="tanh",
        )
    ).to(device)

    # ---------------------------------------------------------
    # Load pretrained supervised model (warm start for PINN)
    # ---------------------------------------------------------
    supervised_checkpoint_path = "outputs/checkpoints/bs_supervised_best.pt"

    try:
        model.load_state_dict(
            torch.load(supervised_checkpoint_path, map_location=device)
        )
        print(f"Loaded supervised initialization from: {supervised_checkpoint_path}")
    except FileNotFoundError:
        print("WARNING: Supervised checkpoint not found. Training PINN from scratch.")

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # PINN training configuration
    epochs = 100
    n_interior = 4096
    n_terminal = 1024

    lambda_pde = 1.0
    lambda_terminal = 10.0

    # History containers
    total_losses: list[float] = []
    pde_losses: list[float] = []
    terminal_losses: list[float] = []

    # Best checkpoint tracking
    best_total_loss = float("inf")

    for epoch in range(epochs):
        model.train()

        # Dynamically resample collocation points at every epoch
        interior_inputs = sample_bs_interior_points(
            n_samples=n_interior,
            domain=domain,
            device=device,
            normalizer=normalizer,
        )

        terminal_inputs = sample_bs_terminal_points(
            n_samples=n_terminal,
            domain=domain,
            device=device,
            normalizer=normalizer,
        )

        # Reset gradients
        optimizer.zero_grad()

        # Compute the total PINN loss and its components
        total_loss, metrics = black_scholes_pinn_loss(
            model=model,
            interior_inputs=interior_inputs,
            terminal_inputs=terminal_inputs,
            normalizer=normalizer,
            lambda_pde=lambda_pde,
            lambda_terminal=lambda_terminal,
        )

        # Backpropagation
        total_loss.backward()
        optimizer.step()

        # Store training history
        total_losses.append(metrics["total_loss"])
        pde_losses.append(metrics["pde_loss"])
        terminal_losses.append(metrics["terminal_loss"])

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"total_loss: {metrics['total_loss']:.8f} - "
            f"pde_loss: {metrics['pde_loss']:.8f} - "
            f"terminal_loss: {metrics['terminal_loss']:.8f}"
        )

        # Save the best checkpoint according to the total PINN loss
        if metrics["total_loss"] < best_total_loss:
            best_total_loss = metrics["total_loss"]

            best_output_path = Path(best_checkpoint_path)
            best_output_path.parent.mkdir(parents=True, exist_ok=True)

            torch.save(model.state_dict(), best_output_path)

            print(
                f"New best PINN checkpoint saved at epoch {epoch + 1} "
                f"with total_loss: {best_total_loss:.8f}"
            )

    # Save the final model state as the last checkpoint
    last_output_path = Path(last_checkpoint_path)
    last_output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), last_output_path)

    print("PINN training completed.")
    print(f"Final total loss:    {total_losses[-1]:.8f}")
    print(f"Final PDE loss:      {pde_losses[-1]:.8f}")
    print(f"Final terminal loss: {terminal_losses[-1]:.8f}")
    print(f"Best checkpoint saved to: {best_checkpoint_path}")
    print(f"Last checkpoint saved to: {last_checkpoint_path}")

    # Plot the total loss history
    plot_training_history(
        train_losses=total_losses,
        val_losses=None,
        title="Black-Scholes PINN Training History",
        save_path=figure_path,
        show=True,
    )
    print(f"Training curve saved to: {figure_path}")


if __name__ == "__main__":
    main()