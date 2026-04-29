from __future__ import annotations

"""Semi-analytical Heston pricing utilities.

The functions in this module are intentionally written with a small number of
external dependencies and are used by the Heston stress-test script. Prices are
computed from the standard Heston characteristic-function representation using
Fourier inversion and a trapezoidal integration grid.

The implementation is designed for reproducible research experiments rather than
ultra-low-latency production pricing. For large surfaces, cache/reference prices
should be saved to disk and reused.
"""

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class HestonParams:
    """Parameter set for the Heston stochastic-volatility model."""

    r: float = 0.03
    kappa: float = 2.0
    theta_v: float = 0.04
    xi: float = 0.50
    rho: float = -0.70


def _heston_characteristic_function(
    phi: np.ndarray,
    *,
    spot: float,
    variance: float,
    tau: float,
    params: HestonParams,
    probability_index: int,
) -> np.ndarray:
    """Heston characteristic function component used in P1/P2 probabilities.

    This uses the common ``little Heston trap'' formulation, which is more stable
    than the original exponential form for many parameter sets.
    """
    if probability_index not in (1, 2):
        raise ValueError("probability_index must be either 1 or 2")

    r = params.r
    kappa = params.kappa
    theta_v = params.theta_v
    xi = params.xi
    rho = params.rho

    i = 1j
    u_j = 0.5 if probability_index == 1 else -0.5
    b_j = kappa - rho * xi if probability_index == 1 else kappa
    a = kappa * theta_v

    phi = np.asarray(phi, dtype=np.complex128)
    d = np.sqrt((rho * xi * i * phi - b_j) ** 2 - xi**2 * (2.0 * u_j * i * phi - phi**2))
    g = (b_j - rho * xi * i * phi - d) / (b_j - rho * xi * i * phi + d)
    exp_dt = np.exp(-d * tau)

    log_term = np.log((1.0 - g * exp_dt) / (1.0 - g))
    C = r * i * phi * tau + (a / xi**2) * ((b_j - rho * xi * i * phi - d) * tau - 2.0 * log_term)
    D = ((b_j - rho * xi * i * phi - d) / xi**2) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))

    return np.exp(C + D * variance + i * phi * math.log(max(spot, 1e-12)))


def _risk_neutral_probability(
    *,
    probability_index: int,
    spot: float,
    strike: float,
    variance: float,
    tau: float,
    params: HestonParams,
    integration_upper: float,
    integration_points: int,
) -> float:
    """Compute Heston probability P1 or P2 by Fourier inversion."""
    phi = np.linspace(1e-8, integration_upper, integration_points, dtype=np.float64)
    cf = _heston_characteristic_function(
        phi,
        spot=spot,
        variance=variance,
        tau=tau,
        params=params,
        probability_index=probability_index,
    )
    integrand = np.real(np.exp(-1j * phi * math.log(max(strike, 1e-12))) * cf / (1j * phi))
    integral = np.trapz(integrand, phi)
    probability = 0.5 + integral / math.pi
    return float(np.clip(probability, 0.0, 1.0))


def heston_call_price(
    spot: float,
    strike: float,
    variance: float,
    tau: float,
    params: HestonParams | None = None,
    *,
    integration_upper: float = 80.0,
    integration_points: int = 2048,
) -> float:
    """Price a European call under Heston using Fourier inversion.

    Args:
        spot: Current underlying price S.
        strike: Option strike K.
        variance: Initial variance v0.
        tau: Time to maturity.
        params: Heston parameter object.
        integration_upper: Upper integration limit for Fourier inversion.
        integration_points: Number of trapezoidal integration points.

    Returns:
        Semi-analytical Heston call price.
    """
    params = params or HestonParams()
    spot = float(max(spot, 1e-12))
    strike = float(max(strike, 1e-12))
    variance = float(max(variance, 1e-12))
    tau = float(max(tau, 0.0))

    if tau <= 1e-12:
        return max(spot - strike, 0.0)

    p1 = _risk_neutral_probability(
        probability_index=1,
        spot=spot,
        strike=strike,
        variance=variance,
        tau=tau,
        params=params,
        integration_upper=integration_upper,
        integration_points=integration_points,
    )
    p2 = _risk_neutral_probability(
        probability_index=2,
        spot=spot,
        strike=strike,
        variance=variance,
        tau=tau,
        params=params,
        integration_upper=integration_upper,
        integration_points=integration_points,
    )
    price = spot * p1 - strike * math.exp(-params.r * tau) * p2
    return float(max(price, 0.0))


def heston_call_price_array(
    spots: Iterable[float] | np.ndarray,
    strikes: Iterable[float] | np.ndarray,
    variances: Iterable[float] | np.ndarray,
    taus: Iterable[float] | np.ndarray,
    params: HestonParams | None = None,
    *,
    integration_upper: float = 80.0,
    integration_points: int = 2048,
) -> np.ndarray:
    """Vector-like wrapper around :func:`heston_call_price`.

    Inputs are broadcast to a common shape, then priced point-by-point. This is
    deliberately transparent and reproducible, even if not the fastest possible
    implementation.
    """
    spots_arr, strikes_arr, variances_arr, taus_arr = np.broadcast_arrays(
        np.asarray(spots, dtype=float),
        np.asarray(strikes, dtype=float),
        np.asarray(variances, dtype=float),
        np.asarray(taus, dtype=float),
    )
    flat_prices = [
        heston_call_price(
            float(s),
            float(k),
            float(v),
            float(t),
            params=params,
            integration_upper=integration_upper,
            integration_points=integration_points,
        )
        for s, k, v, t in zip(
            spots_arr.reshape(-1),
            strikes_arr.reshape(-1),
            variances_arr.reshape(-1),
            taus_arr.reshape(-1),
        )
    ]
    return np.asarray(flat_prices, dtype=float).reshape(spots_arr.shape)
