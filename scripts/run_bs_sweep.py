from __future__ import annotations

"""Run the Black--Scholes PINN sweep used in the paper.

This script trains multiple Black--Scholes PINNs across architectures, random seeds,
loss-weighting schemes, and scaling choices. It saves:

    outputs/results/bs_sweep_results.csv
    outputs/results/bs_diagnostic_correlations.csv
    outputs/results/bs_sweep_aggregate.csv

The default settings mirror the paper. Use --quick for a fast smoke test.
"""

import argparse
import csv
import itertools
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import torch

from deep_derivatives.data.datasets import BSDomain
from deep_derivatives.data.normalization import build_bs_input_normalizer, MinMaxNormalizer
from deep_derivatives.data.samplers import sample_bs_interior_points, sample_bs_terminal_points
from deep_derivatives.evaluation.reliability import (
    composite_score,
    correlation_table,
    diagnostic_scales,
    greeks_from_model,
    no_arbitrage_violations,
    price_error_metrics,
    terminal_condition_error,
)
from deep_derivatives.finance.black_scholes import bs_call_price
from deep_derivatives.models.mlp import MLP, MLPConfig
from deep_derivatives.pinn.derivatives import first_derivative, second_derivative


DIAGNOSTIC_KEYS = [
    "mean_residual",
    "residual_variance",
    "terminal_error",
    "delta_violation",
    "gamma_violation",
    "greek_instability",
]


def set_seed(seed: int) -> None:
    """Set deterministic random seeds for reproducible experiments."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_evaluation_grid(
    n_grid: int,
    device: str,
    normalizer: MinMaxNormalizer | None = None,
) -> torch.Tensor:
    """Create the fixed Black--Scholes evaluation grid used in the paper figures."""
    s_values = torch.linspace(50.0, 150.0, n_grid, device=device)
    tau_values = torch.linspace(0.01, 2.0, n_grid, device=device)
    S, Tau = torch.meshgrid(s_values, tau_values, indexing="ij")

    K = torch.full_like(S, 100.0)
    r = torch.full_like(S, 0.03)
    sigma = torch.full_like(S, 0.20)

    x = torch.stack(
        [S.reshape(-1), K.reshape(-1), r.reshape(-1), sigma.reshape(-1), Tau.reshape(-1)],
        dim=1,
    )
    if normalizer is not None:
        x = normalizer.transform(x)
    return x


def bs_residual_with_output_scale(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None,
    output_scale: float,
) -> torch.Tensor:
    """Black--Scholes PDE residual for models that may output scaled prices.

    The model may return either V directly or V/output_scale. This function always
    computes the residual of the physical price V.
    """
    x = inputs.clone().detach().requires_grad_(True)
    value = model(x) * output_scale

    s_idx = 0
    r_idx = 2
    sigma_idx = 3
    tau_idx = 4

    dV_dS_model = first_derivative(value, x, s_idx)
    d2V_dS2_model = second_derivative(value, x, s_idx)
    dV_dtau_model = first_derivative(value, x, tau_idx)

    if normalizer is not None:
        x_original = normalizer.inverse_transform(x)
        s_scale = normalizer.x_max[s_idx] - normalizer.x_min[s_idx]
        tau_scale = normalizer.x_max[tau_idx] - normalizer.x_min[tau_idx]
        dV_dS = dV_dS_model / s_scale
        d2V_dS2 = d2V_dS2_model / (s_scale**2)
        dV_dtau = dV_dtau_model / tau_scale
    else:
        x_original = x
        dV_dS = dV_dS_model
        d2V_dS2 = d2V_dS2_model
        dV_dtau = dV_dtau_model

    S = x_original[:, s_idx : s_idx + 1]
    r = x_original[:, r_idx : r_idx + 1]
    sigma = x_original[:, sigma_idx : sigma_idx + 1]

    return dV_dtau - 0.5 * sigma**2 * S**2 * d2V_dS2 - r * S * dV_dS + r * value


def terminal_loss_with_output_scale(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None,
    output_scale: float,
) -> torch.Tensor:
    """Terminal-condition MSE for a call payoff with optional output scaling."""
    pred = model(inputs) * output_scale
    x_original = normalizer.inverse_transform(inputs) if normalizer is not None else inputs
    payoff = torch.maximum(x_original[:, 0:1] - x_original[:, 1:2], torch.zeros_like(pred))
    return torch.mean((pred - payoff) ** 2)


def train_single_pinn(
    *,
    seed: int,
    hidden_layers: int,
    hidden_dim: int,
    lambda_pde: float,
    lambda_terminal: float,
    input_scaling: bool,
    output_scaling: bool,
    domain: BSDomain,
    device: str,
    epochs: int,
    n_interior: int,
    n_terminal: int,
    lr: float,
) -> tuple[torch.nn.Module, MinMaxNormalizer | None, float, dict[str, float]]:
    """Train one PINN configuration and return the trained model plus logs."""
    set_seed(seed)

    normalizer = build_bs_input_normalizer(domain, device=device) if input_scaling else None
    output_scale = 100.0 if output_scaling else 1.0

    model = MLP(
        MLPConfig(
            input_dim=5,
            output_dim=1,
            hidden_dim=hidden_dim,
            num_hidden_layers=hidden_layers,
            activation="tanh",
        )
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Fixed collocation samples per run. This keeps the sweep reproducible and
    # makes correlations easier to interpret.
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

    final_pde_loss = float("nan")
    final_terminal_loss = float("nan")
    final_total_loss = float("nan")

    for _ in range(epochs):
        optimizer.zero_grad()
        residual = bs_residual_with_output_scale(model, interior_inputs, normalizer, output_scale)
        pde_loss = torch.mean(residual**2)
        terminal_loss = terminal_loss_with_output_scale(model, terminal_inputs, normalizer, output_scale)
        total_loss = lambda_pde * pde_loss + lambda_terminal * terminal_loss
        total_loss.backward()
        optimizer.step()

        final_pde_loss = float(pde_loss.detach().cpu().item())
        final_terminal_loss = float(terminal_loss.detach().cpu().item())
        final_total_loss = float(total_loss.detach().cpu().item())

    logs = {
        "train_loss": final_total_loss,
        "pde_loss": final_pde_loss,
        "terminal_loss_train": final_terminal_loss,
    }
    return model, normalizer, output_scale, logs


def evaluate_run(
    *,
    model: torch.nn.Module,
    normalizer: MinMaxNormalizer | None,
    output_scale: float,
    domain: BSDomain,
    device: str,
    n_eval_grid: int,
    n_residual_eval: int,
    n_terminal_eval: int,
) -> dict[str, float]:
    """Evaluate one trained PINN configuration."""
    eval_inputs = make_evaluation_grid(n_eval_grid, device=device, normalizer=normalizer)
    residual_inputs = sample_bs_interior_points(
        n_samples=n_residual_eval,
        domain=domain,
        device=device,
        normalizer=normalizer,
    )
    terminal_inputs = sample_bs_terminal_points(
        n_samples=n_terminal_eval,
        domain=domain,
        device=device,
        normalizer=normalizer,
    )

    errors = price_error_metrics(
        model=model,
        inputs=eval_inputs,
        normalizer=normalizer,
        output_scale=output_scale,
    )

    residual = bs_residual_with_output_scale(model, residual_inputs, normalizer, output_scale)
    residual_flat = residual.detach().reshape(-1)
    mean_residual = float(torch.mean(torch.abs(residual_flat)).cpu().item())
    residual_variance = float(torch.var(residual_flat, unbiased=False).cpu().item())

    terminal_error = terminal_condition_error(
        model=model,
        terminal_inputs=terminal_inputs,
        normalizer=normalizer,
        output_scale=output_scale,
    )
    delta_violation, gamma_violation = no_arbitrage_violations(
        model=model,
        inputs=eval_inputs,
        normalizer=normalizer,
        output_scale=output_scale,
    )

    delta, gamma = greeks_from_model(model, eval_inputs, normalizer, output_scale)
    x_original = normalizer.inverse_transform(eval_inputs) if normalizer is not None else eval_inputs
    s_over_k = x_original[:, 0:1] / torch.clamp(x_original[:, 1:2], min=1e-8)
    atm_mask = (s_over_k >= 0.9) & (s_over_k <= 1.1)
    if int(atm_mask.sum().item()) > 1:
        delta_local = delta[atm_mask]
        gamma_local = gamma[atm_mask]
    else:
        delta_local = delta.reshape(-1)
        gamma_local = gamma.reshape(-1)
    greek_instability = float(
        (torch.var(delta_local, unbiased=False) + torch.var(gamma_local, unbiased=False))
        .detach()
        .cpu()
        .item()
    )

    result = errors.to_dict()
    result.update(
        {
            "mean_residual": mean_residual,
            "residual_variance": residual_variance,
            "residual_plus_variance": mean_residual + residual_variance,
            "terminal_error": terminal_error,
            "delta_violation": delta_violation,
            "gamma_violation": gamma_violation,
            "greek_instability": greek_instability,
        }
    )
    return result


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: Iterable[str] | None = None) -> None:
    """Write a list of dictionaries to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Create a small baseline/improved aggregate table.

    For this script, configurations with output scaling and lambda_terminal >= 10
    are classified as improved. This classification mirrors the paper narrative while
    remaining transparent and reproducible.
    """
    groups = {
        "Baseline PINN": [],
        "Improved PINN": [],
    }
    for row in rows:
        is_improved = bool(row["output_scaling"]) and float(row["lambda_terminal"]) >= 10.0
        groups["Improved PINN" if is_improved else "Baseline PINN"].append(row)

    aggregate: list[dict[str, object]] = []
    for name, group_rows in groups.items():
        if not group_rows:
            continue
        aggregate.append(
            {
                "model": name,
                "n_runs": len(group_rows),
                "mae_mean": sum(float(r["mae"]) for r in group_rows) / len(group_rows),
                "rmse_mean": sum(float(r["rmse"]) for r in group_rows) / len(group_rows),
                "score_mean": sum(float(r["score"]) for r in group_rows) / len(group_rows),
            }
        )
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Black--Scholes PINN sweep.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--n-interior", type=int, default=4096)
    parser.add_argument("--n-terminal", type=int, default=2048)
    parser.add_argument("--n-residual-eval", type=int, default=4096)
    parser.add_argument("--n-terminal-eval", type=int, default=2048)
    parser.add_argument("--n-eval-grid", type=int, default=80)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/results"))
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a tiny smoke test instead of the full paper sweep.",
    )
    args = parser.parse_args()

    if args.quick:
        architectures = [(2, 32)]
        seeds = [0]
        loss_weights = [(1.0, 1.0)]
        scaling_choices = [(False, False), (True, True)]
        args.epochs = min(args.epochs, 5)
        args.n_interior = min(args.n_interior, 256)
        args.n_terminal = min(args.n_terminal, 128)
        args.n_residual_eval = min(args.n_residual_eval, 256)
        args.n_terminal_eval = min(args.n_terminal_eval, 128)
        args.n_eval_grid = min(args.n_eval_grid, 20)
    else:
        architectures = [(3, 64), (4, 64), (4, 96)]
        seeds = [0, 1, 2, 3, 4]
        loss_weights = [(1.0, 1.0), (1.0, 10.0)]  # 3*5*2*2 = 60 total runs
        scaling_choices = [(False, False), (True, True)]

    # Domain intentionally allows variation in K, r, sigma during training.
    # The fixed-parameter grid used in the paper figures is created separately.
    domain = BSDomain(
        s_min=50.0,
        s_max=150.0,
        k_min=80.0,
        k_max=120.0,
        r_min=0.00,
        r_max=0.08,
        sigma_min=0.10,
        sigma_max=0.50,
        tau_min=0.0,
        tau_max=2.0,
    )

    rows: list[dict[str, object]] = []
    run_id = 0
    configs = list(itertools.product(architectures, seeds, loss_weights, scaling_choices))

    print(f"Running {len(configs)} Black--Scholes PINN configurations on {args.device}.")
    for (hidden_layers, hidden_dim), seed, (lambda_pde, lambda_terminal), (input_scaling, output_scaling) in configs:
        run_id += 1
        print(
            f"[{run_id}/{len(configs)}] layers={hidden_layers}, width={hidden_dim}, "
            f"seed={seed}, lambda=({lambda_pde},{lambda_terminal}), "
            f"input_scaling={input_scaling}, output_scaling={output_scaling}"
        )

        model, normalizer, output_scale, logs = train_single_pinn(
            seed=seed,
            hidden_layers=hidden_layers,
            hidden_dim=hidden_dim,
            lambda_pde=lambda_pde,
            lambda_terminal=lambda_terminal,
            input_scaling=input_scaling,
            output_scaling=output_scaling,
            domain=domain,
            device=args.device,
            epochs=args.epochs,
            n_interior=args.n_interior,
            n_terminal=args.n_terminal,
            lr=args.lr,
        )

        metrics = evaluate_run(
            model=model,
            normalizer=normalizer,
            output_scale=output_scale,
            domain=domain,
            device=args.device,
            n_eval_grid=args.n_eval_grid,
            n_residual_eval=args.n_residual_eval,
            n_terminal_eval=args.n_terminal_eval,
        )

        row: dict[str, object] = {
            "run_id": run_id,
            "seed": seed,
            "hidden_layers": hidden_layers,
            "hidden_dim": hidden_dim,
            "lambda_pde": lambda_pde,
            "lambda_terminal": lambda_terminal,
            "input_scaling": input_scaling,
            "output_scaling": output_scaling,
            **logs,
            **metrics,
        }
        rows.append(row)

    # Compute max-normalized equal-weight composite score after all diagnostics exist.
    scales = diagnostic_scales(rows, DIAGNOSTIC_KEYS)
    for row in rows:
        components = {key: float(row[key]) for key in DIAGNOSTIC_KEYS}
        row["score"] = composite_score(components, scales=scales)

    result_path = args.output_dir / "bs_sweep_results.csv"
    write_csv(result_path, rows)

    corr_rows = [
        asdict(r)
        for r in correlation_table(
            rows,
            diagnostic_keys={
                "Training loss": "train_loss",
                "Mean residual": "mean_residual",
                "Residual + variance": "residual_plus_variance",
                "Full score": "score",
            },
        )
    ]
    write_csv(args.output_dir / "bs_diagnostic_correlations.csv", corr_rows)

    aggregate = aggregate_rows(rows)
    write_csv(args.output_dir / "bs_sweep_aggregate.csv", aggregate)

    print(f"Saved sweep results to {result_path}")
    print(f"Saved diagnostic correlations to {args.output_dir / 'bs_diagnostic_correlations.csv'}")
    print(f"Saved aggregate table to {args.output_dir / 'bs_sweep_aggregate.csv'}")


if __name__ == "__main__":
    main()
