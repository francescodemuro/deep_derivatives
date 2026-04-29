from __future__ import annotations

"""Evaluate the Crank--Nicolson Black--Scholes reference used in the paper.

Outputs:
    outputs/results/crank_nicolson_reference.csv
    outputs/results/crank_nicolson_pointwise.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from deep_derivatives.finance.crank_nicolson import (
    black_scholes_call_np,
    interpolate_surface,
    solve_black_scholes_crank_nicolson,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Crank--Nicolson Black--Scholes reference.")
    parser.add_argument("--strike", type=float, default=100.0)
    parser.add_argument("--rate", type=float, default=0.03)
    parser.add_argument("--sigma", type=float, default=0.20)
    parser.add_argument("--s-max", type=float, default=300.0)
    parser.add_argument("--tau-max", type=float, default=1.0)
    parser.add_argument("--n-s", type=int, default=400)
    parser.add_argument("--n-tau", type=int, default=400)
    parser.add_argument("--eval-grid", type=int, default=80)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/results"))
    parser.add_argument("--quick", action="store_true", help="Use a smaller grid for a fast smoke test.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.n_s = 200
        args.n_tau = 200
        args.eval_grid = 30

    args.output_dir.mkdir(parents=True, exist_ok=True)

    result = solve_black_scholes_crank_nicolson(
        strike=args.strike,
        rate=args.rate,
        sigma=args.sigma,
        s_max=args.s_max,
        tau_max=args.tau_max,
        n_s=args.n_s,
        n_tau=args.n_tau,
    )

    s_values = np.linspace(50.0, 150.0, args.eval_grid)
    tau_values = np.linspace(0.01, args.tau_max, args.eval_grid)
    S, Tau = np.meshgrid(s_values, tau_values, indexing="ij")

    cn_prices = interpolate_surface(result, S, Tau)
    exact_prices = black_scholes_call_np(
        S,
        k=args.strike,
        r=args.rate,
        sigma=args.sigma,
        tau=Tau,
    )
    abs_error = np.abs(cn_prices - exact_prices)

    mae = float(np.mean(abs_error))
    rmse = float(np.sqrt(np.mean(abs_error**2)))
    max_error = float(np.max(abs_error))

    summary_path = args.output_dir / "crank_nicolson_reference.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "mae",
                "rmse",
                "max_error",
                "strike",
                "rate",
                "sigma",
                "s_max",
                "tau_max",
                "n_s",
                "n_tau",
                "eval_grid",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "method": "Crank-Nicolson finite difference",
                "mae": mae,
                "rmse": rmse,
                "max_error": max_error,
                "strike": args.strike,
                "rate": args.rate,
                "sigma": args.sigma,
                "s_max": args.s_max,
                "tau_max": args.tau_max,
                "n_s": args.n_s,
                "n_tau": args.n_tau,
                "eval_grid": args.eval_grid,
            }
        )

    pointwise_path = args.output_dir / "crank_nicolson_pointwise.csv"
    with pointwise_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["S", "tau", "cn_price", "exact_price", "absolute_error"],
        )
        writer.writeheader()
        for s, tau, cn, exact, err in zip(
            S.reshape(-1),
            Tau.reshape(-1),
            cn_prices.reshape(-1),
            exact_prices.reshape(-1),
            abs_error.reshape(-1),
        ):
            writer.writerow(
                {
                    "S": float(s),
                    "tau": float(tau),
                    "cn_price": float(cn),
                    "exact_price": float(exact),
                    "absolute_error": float(err),
                }
            )

    print("Crank--Nicolson reference complete.")
    print(f"MAE       : {mae:.8f}")
    print(f"RMSE      : {rmse:.8f}")
    print(f"Max error : {max_error:.8f}")
    print(f"Saved summary to  : {summary_path}")
    print(f"Saved pointwise to: {pointwise_path}")


if __name__ == "__main__":
    main()
