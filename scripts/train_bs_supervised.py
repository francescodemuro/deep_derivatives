from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from deep_derivatives.data.datasets import BSDomain, BlackScholesSupervisedDataset
from deep_derivatives.data.normalization import build_bs_input_normalizer
from deep_derivatives.evaluation.plots import plot_training_history
from deep_derivatives.losses.supervised import mse_price_loss
from deep_derivatives.models.mlp import MLP, MLPConfig
from deep_derivatives.training.early_stopping import EarlyStopping
from deep_derivatives.training.trainer import SupervisedTrainer


def main() -> None:
    """
    Train a supervised neural network to approximate Black-Scholes call prices.
    """
    # Select the training device automatically
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Define output paths
    best_checkpoint_path = "outputs/checkpoints/bs_supervised_best.pt"
    last_checkpoint_path = "outputs/checkpoints/bs_supervised_last.pt"
    figure_path = "outputs/figures/bs_supervised_training_history.png"

    # Define the sampling domain for the synthetic data
    domain = BSDomain()

    # Build the input normalizer from the domain bounds
    normalizer = build_bs_input_normalizer(domain, device="cpu")

    # Generate the full supervised dataset
    full_dataset = BlackScholesSupervisedDataset(
        n_samples=20_000,
        domain=domain,
        device="cpu",
        normalizer=normalizer,
    )

    # Split the dataset into training and validation subsets
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
    )

    print(f"Training samples:   {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Create the DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=256,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=256,
        shuffle=False,
    )

    # Define the neural network architecture
    model = MLP(
        MLPConfig(
            input_dim=5,
            output_dim=1,
            hidden_dim=128,
            num_hidden_layers=4,
            activation="tanh",
        )
    )

    # Use Adam as the optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Create the trainer object
    trainer = SupervisedTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
    )

    # Create the early stopping controller
    early_stopper = EarlyStopping(
        patience=8,
        min_delta=1e-4,
    )

    # Launch training with validation, early stopping, and best checkpointing
    history = trainer.train(
        dataloader=train_loader,
        loss_fn=mse_price_loss,
        epochs=100,
        val_dataloader=val_loader,
        early_stopper=early_stopper,
        checkpoint_path=best_checkpoint_path,
    )

    # Save the final model state as a separate "last checkpoint"
    last_output_path = Path(last_checkpoint_path)
    last_output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), last_output_path)

    print("Training completed.")
    print(f"Final training loss:   {history.train_losses[-1]:.8f}")

    if history.val_losses:
        print(f"Final validation loss: {history.val_losses[-1]:.8f}")

    print(f"Best checkpoint saved to: {best_checkpoint_path}")
    print(f"Last checkpoint saved to: {last_checkpoint_path}")

    # Plot and save the learning curves
    plot_training_history(
        train_losses=history.train_losses,
        val_losses=history.val_losses,
        title="Black-Scholes Supervised Training History",
        save_path=figure_path,
        show=True,
    )
    print(f"Training curve saved to: {figure_path}")


if __name__ == "__main__":
    main()