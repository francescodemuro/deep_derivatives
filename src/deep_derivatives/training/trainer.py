from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from deep_derivatives.training.early_stopping import EarlyStopping


@dataclass
class TrainingHistory:
    """
    Store the training history across epochs.

    Attributes:
        train_losses: List of average training losses, one value per epoch.
        val_losses: List of average validation losses, one value per epoch.
    """
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)


class SupervisedTrainer:
    """
    Trainer class for supervised learning.

    This class encapsulates:
        - forward pass
        - loss computation
        - backward pass
        - optimizer step
        - optional validation evaluation
        - optional early stopping
        - optional best model checkpointing

    It is designed to remain generic and reusable.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str = "cpu",
    ) -> None:
        """
        Initialize the trainer.

        Args:
            model: Neural network model to train.
            optimizer: PyTorch optimizer.
            device: Device used for training ("cpu" or "cuda").
        """
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device

    def _evaluate(
        self,
        dataloader: DataLoader,
        loss_fn,
    ) -> float:
        """
        Evaluate the model on a validation dataloader.

        Args:
            dataloader: Validation DataLoader.
            loss_fn: Loss function used for evaluation.

        Returns:
            Average validation loss as a float.
        """
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for x_batch, y_batch in dataloader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                pred = self.model(x_batch)
                loss = loss_fn(pred, y_batch)

                total_loss += loss.item() * x_batch.size(0)

        avg_loss = total_loss / len(dataloader.dataset)
        return avg_loss

    def train(
        self,
        dataloader: DataLoader,
        loss_fn,
        epochs: int,
        val_dataloader: DataLoader | None = None,
        early_stopper: EarlyStopping | None = None,
        checkpoint_path: str | None = None,
    ) -> TrainingHistory:
        """
        Train the model for a given number of epochs.

        Args:
            dataloader: PyTorch DataLoader providing training batches.
            loss_fn: Loss function used during training.
            epochs: Number of training epochs.
            val_dataloader: Optional validation DataLoader.
            early_stopper: Optional early stopping controller.
            checkpoint_path: Optional path where the best model checkpoint is saved.

        Returns:
            TrainingHistory object containing train and validation losses.
        """
        history = TrainingHistory()
        best_val_loss = float("inf")

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0

            progress = tqdm(
                dataloader,
                desc=f"Epoch {epoch + 1}/{epochs}",
                leave=False,
            )

            for x_batch, y_batch in progress:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                # Reset gradients from the previous iteration
                self.optimizer.zero_grad()

                # Forward pass
                pred = self.model(x_batch)

                # Compute the training loss
                loss = loss_fn(pred, y_batch)

                # Backward pass
                loss.backward()

                # Parameter update
                self.optimizer.step()

                # Accumulate the batch contribution to epoch loss
                epoch_loss += loss.item() * x_batch.size(0)

                progress.set_postfix(loss=f"{loss.item():.6f}")

            train_loss = epoch_loss / len(dataloader.dataset)
            history.train_losses.append(train_loss)

            if val_dataloader is not None:
                val_loss = self._evaluate(val_dataloader, loss_fn)
                history.val_losses.append(val_loss)

                print(
                    f"Epoch {epoch + 1}/{epochs} - "
                    f"train_loss: {train_loss:.8f} - "
                    f"val_loss: {val_loss:.8f}"
                )

                # Save the best model checkpoint whenever validation improves
                if checkpoint_path is not None and val_loss < best_val_loss:
                    best_val_loss = val_loss

                    output_path = Path(checkpoint_path)
                    output_path.parent.mkdir(parents=True, exist_ok=True)

                    torch.save(self.model.state_dict(), output_path)

                    print(
                        f"New best model saved at epoch {epoch + 1} "
                        f"with val_loss: {val_loss:.8f}"
                    )

                # Apply early stopping only if a validation loader exists
                # and an early stopper has been provided.
                if early_stopper is not None:
                    should_stop = early_stopper.step(val_loss)

                    if should_stop:
                        print(
                            f"Early stopping triggered at epoch {epoch + 1}. "
                            f"Best validation loss: {early_stopper.best_loss:.8f}"
                        )
                        break
            else:
                print(f"Epoch {epoch + 1}/{epochs} - train_loss: {train_loss:.8f}")

        return history