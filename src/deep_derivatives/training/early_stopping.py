from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EarlyStopping:
    """
    Early stopping utility for validation-based training control.

    The training process should stop when the validation loss does not
    improve by at least min_delta for a number of consecutive epochs
    equal to patience.
    """
    patience: int = 5
    min_delta: float = 1e-4

    def __post_init__(self) -> None:
        """
        Initialize internal state after dataclass creation.
        """
        self.best_loss = float("inf")
        self.num_bad_epochs = 0
        self.should_stop = False

    def step(self, current_val_loss: float) -> bool:
        """
        Update the early stopping state using the current validation loss.

        Args:
            current_val_loss: Validation loss of the current epoch.

        Returns:
            True if training should stop, False otherwise.
        """
        # Check whether the new validation loss is a meaningful improvement
        if current_val_loss < self.best_loss - self.min_delta:
            self.best_loss = current_val_loss
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        # Stop training if the number of bad epochs reaches patience
        if self.num_bad_epochs >= self.patience:
            self.should_stop = True

        return self.should_stop