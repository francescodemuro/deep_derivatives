from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def plot_training_history(
    train_losses: list[float],
    val_losses: list[float] | None = None,
    title: str = "Training History",
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """
    Plot training and optional validation losses over epochs.

    Args:
        train_losses: List of training losses, one per epoch.
        val_losses: Optional list of validation losses, one per epoch.
        title: Title of the plot.
        save_path: Optional path where the figure should be saved.
        show: Whether to display the figure on screen.

    Returns:
        None
    """
    # Epoch indices start from 1 to make the plot more readable
    epochs = list(range(1, len(train_losses) + 1))

    plt.figure(figsize=(10, 6))

    # Plot the training loss curve
    plt.plot(epochs, train_losses, label="Train Loss", linewidth=2)

    # Plot the validation loss curve if provided
    if val_losses is not None and len(val_losses) > 0:
        plt.plot(epochs, val_losses, label="Validation Loss", linewidth=2)

    # Add labels, title, legend, and grid for readability
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Save the figure if a path is provided
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")

    # Show the figure if requested
    if show:
        plt.show()

    # Close the figure to free memory
    plt.close()


def plot_predicted_vs_exact(
    y_true,
    y_pred,
    title: str = "Predicted vs Exact Prices",
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """
    Plot predicted prices against exact prices.

    A perfectly accurate model would place all points on the diagonal y = x.

    Args:
        y_true: Ground-truth target values (tensor or numpy array).
        y_pred: Model predictions (tensor or numpy array).
        title: Title of the plot.
        save_path: Optional path where the figure should be saved.
        show: Whether to display the figure on screen.

    Returns:
        None
    """
    # Convert tensors to NumPy if needed
    if hasattr(y_true, "detach"):
        y_true = y_true.detach().cpu().numpy()
    if hasattr(y_pred, "detach"):
        y_pred = y_pred.detach().cpu().numpy()

    plt.figure(figsize=(8, 8))

    # Scatter plot of predicted vs exact prices
    plt.scatter(y_true, y_pred, alpha=0.5, s=12)

    # Plot the ideal diagonal line y = x
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--",
        linewidth=2,
        label="Ideal (y = x)",
    )

    # Labels and styling
    plt.xlabel("Exact Price")
    plt.ylabel("Predicted Price")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Save the figure if a path is provided
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")

    # Show the figure if requested
    if show:
        plt.show()

    # Close the figure to free memory
    plt.close()

def plot_error_heatmap(
    x_values,
    y_values,
    error_values,
    title: str = "Absolute Error Heatmap",
    xlabel: str = "S",
    ylabel: str = "Tau",
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """
    Plot a 2D heatmap of model errors over a structured grid.

    Args:
        x_values: 1D array-like values for the horizontal axis.
        y_values: 1D array-like values for the vertical axis.
        error_values: 2D array-like of shape [len(y_values), len(x_values)].
        title: Title of the plot.
        xlabel: Label for the x-axis.
        ylabel: Label for the y-axis.
        save_path: Optional path where the figure should be saved.
        show: Whether to display the figure on screen.

    Returns:
        None
    """
    # Convert tensors to NumPy if needed
    if hasattr(x_values, "detach"):
        x_values = x_values.detach().cpu().numpy()
    if hasattr(y_values, "detach"):
        y_values = y_values.detach().cpu().numpy()
    if hasattr(error_values, "detach"):
        error_values = error_values.detach().cpu().numpy()

    plt.figure(figsize=(9, 6))

    # Display the heatmap over the rectangular domain
    plt.imshow(
        error_values,
        origin="lower",
        aspect="auto",
        extent=[x_values.min(), x_values.max(), y_values.min(), y_values.max()],
    )

    plt.colorbar(label="Absolute Error")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()

    # Save the figure if a path is provided
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")

    # Show the figure if requested
    if show:
        plt.show()

    # Close the figure to free memory
    plt.close()