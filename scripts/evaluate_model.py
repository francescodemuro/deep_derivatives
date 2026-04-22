from __future__ import annotations

import torch

from deep_derivatives.data.datasets import BSDomain, BlackScholesSupervisedDataset
from deep_derivatives.data.normalization import build_bs_input_normalizer
from deep_derivatives.evaluation.metrics import mae, mape, rmse
from deep_derivatives.evaluation.plots import (
    plot_error_heatmap,
    plot_predicted_vs_exact,
)
from deep_derivatives.finance.black_scholes import bs_call_price
from deep_derivatives.models.mlp import MLP, MLPConfig


def main() -> None:
    """
    Evaluate the trained supervised Black-Scholes model on a fresh test set
    using the best validation checkpoint.
    """
    # Select the available device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Paths
    checkpoint_path = "outputs/checkpoints/bs_supervised_best.pt"
    pred_vs_exact_figure_path = "outputs/figures/bs_supervised_predicted_vs_exact.png"
    heatmap_figure_path = "outputs/figures/bs_supervised_error_heatmap.png"

    print(f"Loading checkpoint from: {checkpoint_path}")

    # Rebuild the model architecture exactly as in training
    model = MLP(
        MLPConfig(
            input_dim=5,
            output_dim=1,
            hidden_dim=128,
            num_hidden_layers=4,
            activation="tanh",
        )
    ).to(device)

    # Load the saved best model weights
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # Recreate the same domain and normalizer used during training
    domain = BSDomain()
    normalizer = build_bs_input_normalizer(domain, device="cpu")

    # Create a fresh normalized test dataset
    test_dataset = BlackScholesSupervisedDataset(
        n_samples=5_000,
        domain=domain,
        device="cpu",
        normalizer=normalizer,
    )

    x_test = test_dataset.x.to(device)
    y_true = test_dataset.y.to(device)

    # Run the model on the test set
    with torch.no_grad():
        y_pred = model(x_test)

    # Compute standard regression metrics
    print("\nEvaluation metrics on test set:")
    print(f"MAE  = {mae(y_pred, y_true):.8f}")
    print(f"RMSE = {rmse(y_pred, y_true):.8f}")
    print(f"MAPE = {mape(y_pred, y_true):.4f}%")

    # Save and display the predicted-vs-exact plot
    plot_predicted_vs_exact(
        y_true=y_true,
        y_pred=y_pred,
        title="Black-Scholes Supervised: Predicted vs Exact Prices",
        save_path=pred_vs_exact_figure_path,
        show=True,
    )
    print(f"Predicted-vs-exact plot saved to: {pred_vs_exact_figure_path}")

    # ---------------------------------------------------------
    # Error heatmap over a structured (S, tau) grid
    # ---------------------------------------------------------
    # Fix K, r, sigma and study the model error over the (S, tau) plane.
    k_fixed = 100.0
    r_fixed = 0.03
    sigma_fixed = 0.20

    s_values = torch.linspace(domain.s_min, domain.s_max, 120, device=device)
    tau_values = torch.linspace(domain.tau_min, domain.tau_max, 120, device=device)

    # Create a structured meshgrid
    tau_grid, s_grid = torch.meshgrid(tau_values, s_values, indexing="ij")

    # Build the corresponding full input tensor:
    # x = [S, K, r, sigma, tau]
    k_grid = torch.full_like(s_grid, k_fixed)
    r_grid = torch.full_like(s_grid, r_fixed)
    sigma_grid = torch.full_like(s_grid, sigma_fixed)

    x_raw_grid = torch.stack(
        [s_grid, k_grid, r_grid, sigma_grid, tau_grid],
        dim=-1,
    )  # shape: [n_tau, n_s, 5]

    # Flatten to feed the model
    x_raw_flat = x_raw_grid.reshape(-1, 5)

    # Normalize exactly as in training
    x_norm_flat = normalizer.transform(x_raw_flat.cpu()).to(device)

    with torch.no_grad():
        y_pred_grid = model(x_norm_flat).reshape(tau_grid.shape)

    # Exact analytical Black-Scholes prices on the same grid
    y_true_grid = bs_call_price(
        s_grid.reshape(-1, 1),
        k_grid.reshape(-1, 1),
        r_grid.reshape(-1, 1),
        sigma_grid.reshape(-1, 1),
        tau_grid.reshape(-1, 1),
    ).reshape(tau_grid.shape)

    # Absolute error heatmap
    error_grid = torch.abs(y_pred_grid - y_true_grid)

    plot_error_heatmap(
        x_values=s_values,
        y_values=tau_values,
        error_values=error_grid,
        title="Black-Scholes Supervised: Absolute Error Heatmap",
        xlabel="S",
        ylabel="Tau",
        save_path=heatmap_figure_path,
        show=True,
    )
    print(f"Error heatmap saved to: {heatmap_figure_path}")

    # ---------------------------------------------------------
    # Single-point check
    # ---------------------------------------------------------
    s = 100.0
    k = 100.0
    r = 0.03
    sigma = 0.20
    tau = 1.0

    # Build the raw input point
    x_raw = torch.tensor(
        [[s, k, r, sigma, tau]],
        dtype=torch.float32,
        device="cpu",
    )

    # Normalize the input exactly as in training
    x_norm = normalizer.transform(x_raw).to(device)
    x_norm.requires_grad_(True)

    # Forward pass on the normalized input
    value = model(x_norm)

    # First derivative with respect to normalized inputs
    first_grad = torch.autograd.grad(
        value.sum(),
        x_norm,
        create_graph=True,
    )[0]

    # Second derivative with respect to normalized inputs
    second_grad = torch.autograd.grad(
        first_grad[0, 0],
        x_norm,
        retain_graph=False,
    )[0]

    # Extract derivatives with respect to normalized S
    delta_norm = first_grad[0, 0]
    gamma_norm = second_grad[0, 0]

    # Convert derivatives back to the original S scale
    s_scale = domain.s_max - domain.s_min
    model_delta = (delta_norm / s_scale).item()
    model_gamma = (gamma_norm / (s_scale ** 2)).item()
    model_price = value.item()

    # Compute the analytical Black-Scholes reference price
    s_t = torch.tensor([[s]], dtype=torch.float32, device=device)
    k_t = torch.tensor([[k]], dtype=torch.float32, device=device)
    r_t = torch.tensor([[r]], dtype=torch.float32, device=device)
    sigma_t = torch.tensor([[sigma]], dtype=torch.float32, device=device)
    tau_t = torch.tensor([[tau]], dtype=torch.float32, device=device)

    exact_price = bs_call_price(s_t, k_t, r_t, sigma_t, tau_t).item()

    print("\nSingle-point check:")
    print(f"Model price    = {model_price:.8f}")
    print(f"Exact BS price = {exact_price:.8f}")
    print(f"Model Delta    = {model_delta:.8f}")
    print(f"Model Gamma    = {model_gamma:.8f}")


if __name__ == "__main__":
    main()