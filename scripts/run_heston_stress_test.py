from __future__ import annotations

"""Run the Heston PINN stress test used in the paper.

This script adds the missing Heston component to the repository. It trains a
family of Heston PINNs and evaluates them against a semi-analytical Heston
Fourier-inversion reference.

Outputs:
    outputs/results/heston_stress_results.csv
    outputs/results/heston_correlations.csv
    outputs/results/heston_stress_aggregate.csv

Use --quick for a fast smoke test. The full stress test is intentionally more
expensive because it includes repeated PINN training and Heston reference pricing.
"""

import argparse
import csv
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from deep_derivatives.data.normalization import MinMaxNormalizer
from deep_derivatives.evaluation.reliability import correlation_table, diagnostic_scales
from deep_derivatives.finance.heston import HestonParams, heston_call_price_array
from deep_derivatives.models.mlp import MLP, MLPConfig
from deep_derivatives.pinn.derivatives import first_derivative, second_derivative
from deep_derivatives.pinn.heston_residual import heston_pde_residual


DIAGNOSTIC_KEYS = [
    "mean_residual",
    "residual_variance",
    "terminal_error",
    "delta_violation",
    "gamma_violation",
    "greek_instability",
]


@dataclass(frozen=True)
class HestonDomain:
    """Sampling domain for Heston PINN experiments."""

    s_min: float = 50.0
    s_max: float = 150.0
    v_min: float = 0.005
    v_max: float = 0.16
    k_min: float = 100.0
    k_max: float = 100.0
    r_min: float = 0.03
    r_max: float = 0.03
    kappa_min: float = 2.0
    kappa_max: float = 2.0
    theta_min: float = 0.04
    theta_max: float = 0.04
    xi_min: float = 0.50
    xi_max: float = 0.50
    rho_min: float = -0.70
    rho_max: float = -0.70
    tau_min: float = 0.01
    tau_max: float = 1.0


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_heston_normalizer(domain: HestonDomain, device: str = "cpu") -> MinMaxNormalizer:
    """Create a min-max normalizer for Heston input ordering.

    Input ordering: [S, v, K, r, kappa, theta_v, xi, rho, tau]
    """
    x_min = torch.tensor(
        [
            domain.s_min,
            domain.v_min,
            domain.k_min,
            domain.r_min,
            domain.kappa_min,
            domain.theta_min,
            domain.xi_min,
            domain.rho_min,
            domain.tau_min,
        ],
        dtype=torch.float32,
        device=device,
    )
    x_max = torch.tensor(
        [
            domain.s_max,
            domain.v_max,
            domain.k_max,
            domain.r_max,
            domain.kappa_max,
            domain.theta_max,
            domain.xi_max,
            domain.rho_max,
            domain.tau_max,
        ],
        dtype=torch.float32,
        device=device,
    )
    # Avoid zero denominators for fixed parameters.
    x_max = torch.where(torch.abs(x_max - x_min) < 1e-12, x_min + 1.0, x_max)
    return MinMaxNormalizer(x_min=x_min, x_max=x_max)


def _uniform(low: float, high: float, n: int, device: str) -> torch.Tensor:
    if abs(high - low) < 1e-12:
        return torch.full((n, 1), float(low), dtype=torch.float32, device=device)
    return low + (high - low) * torch.rand((n, 1), dtype=torch.float32, device=device)


def sample_heston_points(
    n: int,
    domain: HestonDomain,
    device: str,
    normalizer: MinMaxNormalizer | None = None,
    terminal: bool = False,
) -> torch.Tensor:
    """Sample Heston points in input ordering [S, v, K, r, kappa, theta, xi, rho, tau]."""
    S = _uniform(domain.s_min, domain.s_max, n, device)
    v = _uniform(domain.v_min, domain.v_max, n, device)
    K = _uniform(domain.k_min, domain.k_max, n, device)
    r = _uniform(domain.r_min, domain.r_max, n, device)
    kappa = _uniform(domain.kappa_min, domain.kappa_max, n, device)
    theta_v = _uniform(domain.theta_min, domain.theta_max, n, device)
    xi = _uniform(domain.xi_min, domain.xi_max, n, device)
    rho = _uniform(domain.rho_min, domain.rho_max, n, device)
    if terminal:
        tau = torch.zeros((n, 1), dtype=torch.float32, device=device)
    else:
        tau = _uniform(domain.tau_min, domain.tau_max, n, device)

    x = torch.cat([S, v, K, r, kappa, theta_v, xi, rho, tau], dim=1)
    if normalizer is not None:
        x = normalizer.transform(x)
    return x


def make_heston_evaluation_grid(
    n_grid: int,
    domain: HestonDomain,
    device: str,
    normalizer: MinMaxNormalizer | None = None,
) -> torch.Tensor:
    """Create a 2D Heston evaluation grid over S and tau with fixed v0."""
    s_values = torch.linspace(domain.s_min, domain.s_max, n_grid, dtype=torch.float32, device=device)
    tau_values = torch.linspace(domain.tau_min, domain.tau_max, n_grid, dtype=torch.float32, device=device)
    S, Tau = torch.meshgrid(s_values, tau_values, indexing="ij")
    n = S.numel()
    v0 = torch.full((n, 1), domain.theta_min, dtype=torch.float32, device=device)
    x = torch.cat(
        [
            S.reshape(-1, 1),
            v0,
            torch.full((n, 1), domain.k_min, dtype=torch.float32, device=device),
            torch.full((n, 1), domain.r_min, dtype=torch.float32, device=device),
            torch.full((n, 1), domain.kappa_min, dtype=torch.float32, device=device),
            torch.full((n, 1), domain.theta_min, dtype=torch.float32, device=device),
            torch.full((n, 1), domain.xi_min, dtype=torch.float32, device=device),
            torch.full((n, 1), domain.rho_min, dtype=torch.float32, device=device),
            Tau.reshape(-1, 1),
        ],
        dim=1,
    )
    if normalizer is not None:
        x = normalizer.transform(x)
    return x


def heston_reference_prices(
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None,
    integration_points: int,
    integration_upper: float,
) -> torch.Tensor:
    """Compute semi-analytical Heston reference prices for a batch of inputs."""
    x = normalizer.inverse_transform(inputs) if normalizer is not None else inputs
    x_np = x.detach().cpu().numpy()
    params = HestonParams(
        r=float(x_np[0, 3]),
        kappa=float(x_np[0, 4]),
        theta_v=float(x_np[0, 5]),
        xi=float(x_np[0, 6]),
        rho=float(x_np[0, 7]),
    )
    prices = heston_call_price_array(
        spots=x_np[:, 0],
        strikes=x_np[:, 2],
        variances=x_np[:, 1],
        taus=x_np[:, 8],
        params=params,
        integration_upper=integration_upper,
        integration_points=integration_points,
    )
    return torch.tensor(prices, dtype=torch.float32, device=inputs.device).reshape(-1, 1)


def terminal_loss(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None,
    output_scale: float,
) -> torch.Tensor:
    pred = model(inputs) * output_scale
    x = normalizer.inverse_transform(inputs) if normalizer is not None else inputs
    payoff = torch.maximum(x[:, 0:1] - x[:, 2:3], torch.zeros_like(pred))
    return torch.mean((pred - payoff) ** 2)


def train_single_heston_pinn(
    *,
    seed: int,
    hidden_layers: int,
    hidden_dim: int,
    lambda_pde: float,
    lambda_terminal: float,
    input_scaling: bool,
    output_scaling: bool,
    domain: HestonDomain,
    device: str,
    epochs: int,
    n_interior: int,
    n_terminal: int,
    lr: float,
) -> tuple[torch.nn.Module, MinMaxNormalizer | None, float, dict[str, float]]:
    """Train one Heston PINN configuration."""
    set_seed(seed)
    normalizer = build_heston_normalizer(domain, device=device) if input_scaling else None
    output_scale = 100.0 if output_scaling else 1.0

    model = MLP(
        MLPConfig(
            input_dim=9,
            output_dim=1,
            hidden_dim=hidden_dim,
            num_hidden_layers=hidden_layers,
            activation="tanh",
        )
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    interior = sample_heston_points(n_interior, domain, device, normalizer, terminal=False)
    terminal = sample_heston_points(n_terminal, domain, device, normalizer, terminal=True)

    final_pde_loss = float("nan")
    final_terminal_loss = float("nan")
    final_total_loss = float("nan")

    for _ in range(epochs):
        optimizer.zero_grad()
        residual = heston_pde_residual(model, interior, normalizer, output_scale)
        pde_loss = torch.mean(residual**2)
        t_loss = terminal_loss(model, terminal, normalizer, output_scale)
        total = lambda_pde * pde_loss + lambda_terminal * t_loss
        total.backward()
        optimizer.step()

        final_pde_loss = float(pde_loss.detach().cpu().item())
        final_terminal_loss = float(t_loss.detach().cpu().item())
        final_total_loss = float(total.detach().cpu().item())

    return model, normalizer, output_scale, {
        "train_loss": final_total_loss,
        "pde_loss": final_pde_loss,
        "terminal_loss_train": final_terminal_loss,
    }


def price_error_metrics(model: torch.nn.Module, inputs: torch.Tensor, targets: torch.Tensor, output_scale: float) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        pred = model(inputs) * output_scale
        err = torch.abs(pred - targets)
        return {
            "mae": float(torch.mean(err).cpu().item()),
            "rmse": float(torch.sqrt(torch.mean(err**2)).cpu().item()),
            "max_error": float(torch.max(err).cpu().item()),
        }


def heston_greeks(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None,
    output_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = inputs.clone().detach().requires_grad_(True)
    value = model(x) * output_scale
    delta_model = first_derivative(value, x, input_index=0)
    gamma_model = second_derivative(value, x, input_index=0)
    if normalizer is None:
        return delta_model, gamma_model
    s_scale = normalizer.x_max[0] - normalizer.x_min[0]
    return delta_model / s_scale, gamma_model / (s_scale**2)


def diagnostic_components(
    model: torch.nn.Module,
    *,
    interior_inputs: torch.Tensor,
    terminal_inputs: torch.Tensor,
    evaluation_inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None,
    output_scale: float,
) -> dict[str, float]:
    model.eval()
    residual = heston_pde_residual(model, interior_inputs, normalizer, output_scale).detach().reshape(-1)
    mean_residual = float(torch.mean(torch.abs(residual)).cpu().item())
    residual_variance = float(torch.var(residual, unbiased=False).cpu().item())
    terminal_error = float(torch.sqrt(terminal_loss(model, terminal_inputs, normalizer, output_scale)).detach().cpu().item())

    delta, gamma = heston_greeks(model, evaluation_inputs, normalizer, output_scale)
    delta_violation = float(torch.mean(torch.clamp(-delta, min=0.0)).detach().cpu().item())
    gamma_violation = float(torch.mean(torch.clamp(-gamma, min=0.0)).detach().cpu().item())

    x_original = normalizer.inverse_transform(evaluation_inputs) if normalizer is not None else evaluation_inputs
    s_over_k = x_original[:, 0:1] / torch.clamp(x_original[:, 2:3], min=1e-8)
    mask = (s_over_k >= 0.9) & (s_over_k <= 1.1)
    if int(mask.sum().item()) > 1:
        delta_local = delta[mask]
        gamma_local = gamma[mask]
    else:
        delta_local = delta.reshape(-1)
        gamma_local = gamma.reshape(-1)
    greek_instability = float((torch.var(delta_local, unbiased=False) + torch.var(gamma_local, unbiased=False)).detach().cpu().item())

    return {
        "mean_residual": mean_residual,
        "residual_variance": residual_variance,
        "terminal_error": terminal_error,
        "delta_violation": delta_violation,
        "gamma_violation": gamma_violation,
        "greek_instability": greek_instability,
    }


def normalized_score(components: Mapping[str, float], scales: Mapping[str, float]) -> float:
    return float(sum(float(components[k]) / (float(scales[k]) + 1e-12) for k in DIAGNOSTIC_KEYS))


def write_rows(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows: list[dict[str, float | str | int]]) -> list[dict[str, float | str]]:
    groups = sorted(set(str(row["profile"]) for row in rows))
    result = []
    for group in groups:
        subset = [row for row in rows if str(row["profile"]) == group]
        agg: dict[str, float | str] = {"profile": group, "n_runs": len(subset)}
        for key in ["mae", "rmse", "max_error", "score"]:
            vals = np.asarray([float(row[key]) for row in subset], dtype=float)
            agg[f"{key}_mean"] = float(np.mean(vals))
            agg[f"{key}_std"] = float(np.std(vals))
        result.append(agg)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Heston PINN stress test.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test with very small settings.")
    parser.add_argument("--output-dir", default="outputs/results")
    parser.add_argument("--integration-points", type=int, default=768)
    parser.add_argument("--integration-upper", type=float, default=60.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device
    domain = HestonDomain()
    output_dir = Path(args.output_dir)

    if args.quick:
        seeds = [0]
        profiles = ["baseline", "improved"]
        epochs = 5
        n_interior = 64
        n_terminal = 32
        n_eval_grid = 4
        n_diag = 64
        integration_points = 128
    else:
        seeds = [0, 1, 2, 3, 4]
        profiles = ["baseline", "improved"]
        epochs = 800
        n_interior = 4096
        n_terminal = 2048
        n_eval_grid = 16
        n_diag = 1024
        integration_points = args.integration_points

    profile_configs = {
        "baseline": {
            "hidden_layers": 3,
            "hidden_dim": 64,
            "lambda_pde": 1.0,
            "lambda_terminal": 1.0,
            "input_scaling": False,
            "output_scaling": False,
            "lr": 1e-3,
        },
        "improved": {
            "hidden_layers": 4,
            "hidden_dim": 96,
            "lambda_pde": 1.0,
            "lambda_terminal": 10.0,
            "input_scaling": True,
            "output_scaling": True,
            "lr": 5e-4,
        },
    }

    rows: list[dict[str, float | int | str]] = []
    raw_component_rows: list[dict[str, float | int | str]] = []

    # Precompute reference targets for normalized and raw evaluation inputs separately.
    # This keeps the logic simple and avoids mixing normalizer conventions.
    for profile, seed in itertools.product(profiles, seeds):
        config = profile_configs[profile]
        print(f"[Heston] profile={profile} seed={seed}")
        model, normalizer, output_scale, logs = train_single_heston_pinn(
            seed=seed,
            hidden_layers=int(config["hidden_layers"]),
            hidden_dim=int(config["hidden_dim"]),
            lambda_pde=float(config["lambda_pde"]),
            lambda_terminal=float(config["lambda_terminal"]),
            input_scaling=bool(config["input_scaling"]),
            output_scaling=bool(config["output_scaling"]),
            domain=domain,
            device=device,
            epochs=epochs,
            n_interior=n_interior,
            n_terminal=n_terminal,
            lr=float(config["lr"]),
        )

        eval_inputs = make_heston_evaluation_grid(n_eval_grid, domain, device, normalizer)
        targets = heston_reference_prices(
            eval_inputs,
            normalizer,
            integration_points=integration_points,
            integration_upper=args.integration_upper,
        )
        errors = price_error_metrics(model, eval_inputs, targets, output_scale)

        diag_interior = sample_heston_points(n_diag, domain, device, normalizer, terminal=False)
        diag_terminal = sample_heston_points(max(n_diag // 2, 16), domain, device, normalizer, terminal=True)
        components = diagnostic_components(
            model,
            interior_inputs=diag_interior,
            terminal_inputs=diag_terminal,
            evaluation_inputs=eval_inputs,
            normalizer=normalizer,
            output_scale=output_scale,
        )

        raw_row: dict[str, float | int | str] = {
            "profile": profile,
            "seed": seed,
            **config,
            **logs,
            **components,
            **errors,
        }
        raw_component_rows.append(raw_row)

    scales = diagnostic_scales(raw_component_rows, DIAGNOSTIC_KEYS)

    for row in raw_component_rows:
        components = {key: float(row[key]) for key in DIAGNOSTIC_KEYS}
        row_with_score = dict(row)
        row_with_score["score"] = normalized_score(components, scales)
        rows.append(row_with_score)

    write_rows(output_dir / "heston_stress_results.csv", rows)
    write_rows(output_dir / "heston_stress_aggregate.csv", aggregate_rows(rows))

    diagnostic_mapping = {
        "Training loss": "train_loss",
        "Mean residual": "mean_residual",
        "Residual + variance": "residual_variance",
        "Terminal error": "terminal_error",
        "Full score": "score",
    }
    correlations = [row.to_dict() for row in correlation_table(rows, diagnostic_mapping)]
    write_rows(output_dir / "heston_correlations.csv", correlations)

    print(f"Saved Heston stress-test results to {output_dir}")
    print("Generated files:")
    print(f"  - {output_dir / 'heston_stress_results.csv'}")
    print(f"  - {output_dir / 'heston_stress_aggregate.csv'}")
    print(f"  - {output_dir / 'heston_correlations.csv'}")


if __name__ == "__main__":
    main()
