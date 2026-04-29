from __future__ import annotations

"""Crank--Nicolson finite-difference reference for the Black--Scholes PDE.

The solver works in time-to-maturity ``tau`` for a European call option:

    dV/dtau = 0.5 sigma^2 S^2 V_SS + r S V_S - r V,
    V(S, 0) = max(S - K, 0).

It is intended as a reproducible classical benchmark for the neural pricing
experiments, not as a production derivatives library.
"""

from dataclasses import dataclass

import math

import numpy as np


@dataclass(frozen=True)
class CrankNicolsonResult:
    """Container for a Black--Scholes Crank--Nicolson pricing surface."""

    s_grid: np.ndarray
    tau_grid: np.ndarray
    values: np.ndarray  # shape: (n_tau + 1, n_s + 1), values[n, i] = V(S_i, tau_n)
    strike: float
    rate: float
    sigma: float
    s_max: float


def black_scholes_call_np(
    s: np.ndarray | float,
    k: float = 100.0,
    r: float = 0.03,
    sigma: float = 0.20,
    tau: np.ndarray | float = 1.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Vectorized Black--Scholes European call price in NumPy."""
    s_arr = np.asarray(s, dtype=float)
    tau_arr = np.asarray(tau, dtype=float)

    s_safe = np.maximum(s_arr, eps)
    tau_safe = np.maximum(tau_arr, eps)
    sigma_safe = max(float(sigma), eps)
    k_safe = max(float(k), eps)

    sqrt_tau = np.sqrt(tau_safe)
    d1 = (np.log(s_safe / k_safe) + (r + 0.5 * sigma_safe**2) * tau_safe) / (
        sigma_safe * sqrt_tau
    )
    d2 = d1 - sigma_safe * sqrt_tau
    normal_cdf = np.vectorize(lambda x: 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0))))
    price = s_safe * normal_cdf(d1) - k_safe * np.exp(-r * tau_safe) * normal_cdf(d2)

    # At tau=0, return the payoff exactly.
    return np.where(tau_arr <= eps, np.maximum(s_arr - k_safe, 0.0), price)


def _thomas_solve(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve a tridiagonal system using the Thomas algorithm.

    Args:
        lower: subdiagonal of length n-1.
        diag: diagonal of length n.
        upper: superdiagonal of length n-1.
        rhs: right-hand side of length n.
    """
    n = diag.size
    if n == 1:
        return rhs / diag

    c_prime = np.empty(n - 1, dtype=float)
    d_prime = np.empty(n, dtype=float)

    denom = diag[0]
    c_prime[0] = upper[0] / denom
    d_prime[0] = rhs[0] / denom

    for i in range(1, n - 1):
        denom = diag[i] - lower[i - 1] * c_prime[i - 1]
        c_prime[i] = upper[i] / denom
        d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom

    denom = diag[-1] - lower[-1] * c_prime[-1]
    d_prime[-1] = (rhs[-1] - lower[-1] * d_prime[-2]) / denom

    x = np.empty(n, dtype=float)
    x[-1] = d_prime[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


def solve_black_scholes_crank_nicolson(
    *,
    strike: float = 100.0,
    rate: float = 0.03,
    sigma: float = 0.20,
    s_max: float = 300.0,
    tau_max: float = 1.0,
    n_s: int = 800,
    n_tau: int = 800,
) -> CrankNicolsonResult:
    """Compute a Crank--Nicolson finite-difference surface for a European call."""
    if n_s < 3:
        raise ValueError("n_s must be at least 3.")
    if n_tau < 1:
        raise ValueError("n_tau must be positive.")
    if s_max <= strike:
        raise ValueError("s_max should be larger than the strike.")

    s_grid = np.linspace(0.0, s_max, n_s + 1)
    tau_grid = np.linspace(0.0, tau_max, n_tau + 1)
    d_s = s_grid[1] - s_grid[0]
    d_tau = tau_grid[1] - tau_grid[0]

    values = np.zeros((n_tau + 1, n_s + 1), dtype=float)
    values[0, :] = np.maximum(s_grid - strike, 0.0)

    # Interior grid points S_1, ..., S_{M-1}.
    s_inner = s_grid[1:-1]
    diffusion = 0.5 * sigma**2 * s_inner**2 / d_s**2
    convection = 0.5 * rate * s_inner / d_s

    # A V = a V_{i-1} + b V_i + c V_{i+1}
    a = diffusion - convection
    b = -2.0 * diffusion - rate
    c = diffusion + convection

    # CN matrices: left = I - 0.5 dt A, right = I + 0.5 dt A.
    lower_left = -0.5 * d_tau * a[1:]
    diag_left = 1.0 - 0.5 * d_tau * b
    upper_left = -0.5 * d_tau * c[:-1]

    lower_right = 0.5 * d_tau * a[1:]
    diag_right = 1.0 + 0.5 * d_tau * b
    upper_right = 0.5 * d_tau * c[:-1]

    for n in range(n_tau):
        tau_n = tau_grid[n]
        tau_np1 = tau_grid[n + 1]

        # Boundary conditions for a European call in tau-time.
        values[n, 0] = 0.0
        values[n, -1] = s_max - strike * np.exp(-rate * tau_n)
        values[n + 1, 0] = 0.0
        values[n + 1, -1] = s_max - strike * np.exp(-rate * tau_np1)

        v_old = values[n, 1:-1]
        rhs = diag_right * v_old
        rhs[1:] += lower_right * v_old[:-1]
        rhs[:-1] += upper_right * v_old[1:]

        # Add CN boundary contributions.
        rhs[0] += 0.5 * d_tau * a[0] * (values[n, 0] + values[n + 1, 0])
        rhs[-1] += 0.5 * d_tau * c[-1] * (values[n, -1] + values[n + 1, -1])

        values[n + 1, 1:-1] = _thomas_solve(lower_left, diag_left, upper_left, rhs)

    return CrankNicolsonResult(
        s_grid=s_grid,
        tau_grid=tau_grid,
        values=values,
        strike=strike,
        rate=rate,
        sigma=sigma,
        s_max=s_max,
    )


def interpolate_surface(result: CrankNicolsonResult, s: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate a Crank--Nicolson surface at arbitrary points."""
    s_arr = np.asarray(s, dtype=float)
    tau_arr = np.asarray(tau, dtype=float)
    if s_arr.shape != tau_arr.shape:
        raise ValueError("s and tau must have the same shape.")

    s_grid = result.s_grid
    tau_grid = result.tau_grid
    values = result.values

    s_clipped = np.clip(s_arr, s_grid[0], s_grid[-1])
    tau_clipped = np.clip(tau_arr, tau_grid[0], tau_grid[-1])

    i = np.searchsorted(s_grid, s_clipped, side="right") - 1
    j = np.searchsorted(tau_grid, tau_clipped, side="right") - 1
    i = np.clip(i, 0, len(s_grid) - 2)
    j = np.clip(j, 0, len(tau_grid) - 2)

    s0 = s_grid[i]
    s1 = s_grid[i + 1]
    t0 = tau_grid[j]
    t1 = tau_grid[j + 1]

    ws = np.divide(s_clipped - s0, s1 - s0, out=np.zeros_like(s_clipped), where=(s1 != s0))
    wt = np.divide(tau_clipped - t0, t1 - t0, out=np.zeros_like(tau_clipped), where=(t1 != t0))

    v00 = values[j, i]
    v10 = values[j, i + 1]
    v01 = values[j + 1, i]
    v11 = values[j + 1, i + 1]

    return (1 - ws) * (1 - wt) * v00 + ws * (1 - wt) * v10 + (1 - ws) * wt * v01 + ws * wt * v11
