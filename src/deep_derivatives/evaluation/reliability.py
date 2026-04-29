from __future__ import annotations

"""Reliability diagnostics for neural option-pricing models.

This module implements the diagnostic quantities used in the paper:
- PDE residual statistics,
- terminal-condition consistency,
- no-arbitrage violations,
- Greek instability,
- normalized composite reliability score,
- diagnostic/error correlation tables.

The functions are intentionally model-agnostic whenever possible. They assume the
Black-Scholes input ordering used throughout the repository:
    [S, K, r, sigma, tau]

If a MinMaxNormalizer is supplied, inputs passed to the model are assumed to be
normalized, while diagnostics are computed on the original financial scale via the
chain rule.
"""

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np
import torch

from deep_derivatives.data.normalization import MinMaxNormalizer
from deep_derivatives.finance.black_scholes import bs_call_price
from deep_derivatives.pinn.bs_residual import black_scholes_pde_residual
from deep_derivatives.pinn.derivatives import first_derivative, second_derivative


@dataclass(frozen=True)
class PriceErrorMetrics:
    """Pointwise pricing-error metrics."""

    mae: float
    rmse: float
    max_error: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class ReliabilityDiagnostics:
    """A posteriori reliability diagnostics for a trained pricing model."""

    mean_residual: float
    residual_variance: float
    terminal_error: float
    delta_violation: float
    gamma_violation: float
    greek_instability: float
    score: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class CorrelationRow:
    """Correlation row used to reproduce paper-style diagnostic tables."""

    diagnostic: str
    pearson_mae: float
    spearman_mae: float
    pearson_rmse: float
    spearman_rmse: float

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def _to_numpy(values: torch.Tensor | np.ndarray | list[float]) -> np.ndarray:
    """Convert tensors/lists to a flattened NumPy array."""
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy().reshape(-1)
    return np.asarray(values, dtype=float).reshape(-1)


def _safe_float(value: torch.Tensor | float) -> float:
    """Convert scalar tensors to Python floats."""
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def original_inputs(
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
) -> torch.Tensor:
    """Return inputs on the original financial scale."""
    if normalizer is None:
        return inputs
    return normalizer.inverse_transform(inputs)


def black_scholes_targets(
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
) -> torch.Tensor:
    """Compute exact Black-Scholes call prices for a batch of inputs."""
    x = original_inputs(inputs, normalizer)
    s = x[:, 0:1]
    k = x[:, 1:2]
    r = x[:, 2:3]
    sigma = x[:, 3:4]
    tau = x[:, 4:5]
    return bs_call_price(s, k, r, sigma, tau)


@torch.no_grad()
def price_error_metrics(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
    targets: torch.Tensor | None = None,
    output_scale: float = 1.0,
) -> PriceErrorMetrics:
    """Compute MAE, RMSE, and max absolute pricing error.

    Args:
        model: Trained neural pricing model.
        inputs: Model inputs, normalized if ``normalizer`` is supplied.
        normalizer: Optional input normalizer.
        targets: Optional target prices. If omitted, exact Black-Scholes prices
            are computed from the inputs.
        output_scale: Multiplicative factor used when the model predicts scaled
            prices. For example, if the model predicts V/K and K=100, use 100.

    Returns:
        PriceErrorMetrics dataclass.
    """
    model.eval()
    pred = model(inputs) * output_scale
    true = targets if targets is not None else black_scholes_targets(inputs, normalizer)
    error = torch.abs(pred - true)
    return PriceErrorMetrics(
        mae=_safe_float(torch.mean(error)),
        rmse=_safe_float(torch.sqrt(torch.mean(error**2))),
        max_error=_safe_float(torch.max(error)),
    )


def residual_statistics(
    model: torch.nn.Module,
    interior_inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
) -> tuple[float, float]:
    """Compute mean absolute residual and residual variance."""
    model.eval()
    residual = black_scholes_pde_residual(model, interior_inputs, normalizer)
    residual_flat = residual.detach().reshape(-1)
    return (
        _safe_float(torch.mean(torch.abs(residual_flat))),
        _safe_float(torch.var(residual_flat, unbiased=False)),
    )


def terminal_condition_error(
    model: torch.nn.Module,
    terminal_inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
    output_scale: float = 1.0,
) -> float:
    """Compute mean absolute terminal-condition error for a call payoff."""
    model.eval()
    with torch.no_grad():
        pred = model(terminal_inputs) * output_scale
        x = original_inputs(terminal_inputs, normalizer)
        payoff = torch.maximum(x[:, 0:1] - x[:, 1:2], torch.zeros_like(x[:, 0:1]))
        return _safe_float(torch.mean(torch.abs(pred - payoff)))


def greeks_from_model(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
    output_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Delta and Gamma with respect to the original S variable."""
    model.eval()
    x = inputs.clone().detach().requires_grad_(True)
    value = model(x) * output_scale

    delta_model = first_derivative(value, x, input_index=0)
    gamma_model = second_derivative(value, x, input_index=0)

    if normalizer is None:
        return delta_model, gamma_model

    s_scale = normalizer.x_max[0] - normalizer.x_min[0]
    delta = delta_model / s_scale
    gamma = gamma_model / (s_scale**2)
    return delta, gamma


def no_arbitrage_violations(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
    output_scale: float = 1.0,
) -> tuple[float, float]:
    """Compute monotonicity and convexity violation diagnostics.

    For a European call, no-arbitrage implies Delta >= 0 and Gamma >= 0.
    The returned values are E[max(-Delta, 0)] and E[max(-Gamma, 0)].
    """
    delta, gamma = greeks_from_model(model, inputs, normalizer, output_scale)
    delta_violation = torch.mean(torch.clamp(-delta, min=0.0))
    gamma_violation = torch.mean(torch.clamp(-gamma, min=0.0))
    return _safe_float(delta_violation), _safe_float(gamma_violation)


def greek_instability(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
    output_scale: float = 1.0,
    atm_lower: float = 0.9,
    atm_upper: float = 1.1,
) -> float:
    """Compute local Greek-instability in the at-the-money region.

    The ATM region is defined by S/K in [atm_lower, atm_upper]. The diagnostic
    is Var(Delta) + Var(Gamma) within this region. If no point falls in the ATM
    region, the full input batch is used as a safe fallback.
    """
    delta, gamma = greeks_from_model(model, inputs, normalizer, output_scale)
    x_original = original_inputs(inputs, normalizer)
    s_over_k = x_original[:, 0:1] / torch.clamp(x_original[:, 1:2], min=1e-8)
    mask = (s_over_k >= atm_lower) & (s_over_k <= atm_upper)

    if int(mask.sum().item()) > 1:
        delta_local = delta[mask]
        gamma_local = gamma[mask]
    else:
        delta_local = delta.reshape(-1)
        gamma_local = gamma.reshape(-1)

    return _safe_float(
        torch.var(delta_local, unbiased=False) + torch.var(gamma_local, unbiased=False)
    )


def normalize_components(
    components: Mapping[str, float],
    scales: Mapping[str, float] | None = None,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Normalize diagnostic components by provided positive scales.

    If scales are omitted, the raw components are returned. For paper sweeps,
    scales should usually be the maximum value of each diagnostic component
    across the corresponding run family.
    """
    if scales is None:
        return {key: float(value) for key, value in components.items()}

    return {
        key: float(value) / (float(scales.get(key, 1.0)) + eps)
        for key, value in components.items()
    }


def composite_score(
    components: Mapping[str, float],
    scales: Mapping[str, float] | None = None,
    weights: Mapping[str, float] | None = None,
    eps: float = 1e-12,
) -> float:
    """Compute the normalized composite reliability score.

    By default, all normalized components receive equal weight.
    """
    normalized = normalize_components(components, scales=scales, eps=eps)

    if weights is None:
        weights = {key: 1.0 for key in normalized}

    return float(
        sum(float(weights.get(key, 0.0)) * value for key, value in normalized.items())
    )


def reliability_diagnostics(
    model: torch.nn.Module,
    interior_inputs: torch.Tensor,
    terminal_inputs: torch.Tensor,
    evaluation_inputs: torch.Tensor,
    normalizer: MinMaxNormalizer | None = None,
    scales: Mapping[str, float] | None = None,
    weights: Mapping[str, float] | None = None,
    output_scale: float = 1.0,
) -> ReliabilityDiagnostics:
    """Compute the full diagnostic set and composite score."""
    mean_residual, residual_variance = residual_statistics(
        model=model,
        interior_inputs=interior_inputs,
        normalizer=normalizer,
    )
    terminal_error = terminal_condition_error(
        model=model,
        terminal_inputs=terminal_inputs,
        normalizer=normalizer,
        output_scale=output_scale,
    )
    delta_violation, gamma_violation = no_arbitrage_violations(
        model=model,
        inputs=evaluation_inputs,
        normalizer=normalizer,
        output_scale=output_scale,
    )
    instability = greek_instability(
        model=model,
        inputs=evaluation_inputs,
        normalizer=normalizer,
        output_scale=output_scale,
    )

    components = {
        "mean_residual": mean_residual,
        "residual_variance": residual_variance,
        "terminal_error": terminal_error,
        "delta_violation": delta_violation,
        "gamma_violation": gamma_violation,
        "greek_instability": instability,
    }
    score = composite_score(components, scales=scales, weights=weights)

    return ReliabilityDiagnostics(
        mean_residual=mean_residual,
        residual_variance=residual_variance,
        terminal_error=terminal_error,
        delta_violation=delta_violation,
        gamma_violation=gamma_violation,
        greek_instability=instability,
        score=score,
    )


def diagnostic_scales(rows: list[Mapping[str, float]], keys: list[str]) -> dict[str, float]:
    """Compute max-value normalization constants across a run sweep."""
    scales: dict[str, float] = {}
    for key in keys:
        max_value = max(abs(float(row.get(key, 0.0))) for row in rows)
        scales[key] = max(max_value, 1e-12)
    return scales


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation with safe handling of constant vectors."""
    if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Simple average-rank implementation for Spearman correlation."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation without requiring SciPy."""
    if len(x) < 2:
        return float("nan")
    return _pearson(_rankdata(x), _rankdata(y))


def correlation_table(
    rows: list[Mapping[str, float]],
    diagnostic_keys: Mapping[str, str],
    mae_key: str = "mae",
    rmse_key: str = "rmse",
) -> list[CorrelationRow]:
    """Build paper-style correlation rows for diagnostics vs pricing errors.

    Args:
        rows: List of experiment result dictionaries.
        diagnostic_keys: Mapping from display name to key in each row.
        mae_key: Key containing MAE values.
        rmse_key: Key containing RMSE values.

    Returns:
        List of CorrelationRow objects.
    """
    mae_values = _to_numpy([float(row[mae_key]) for row in rows])
    rmse_values = _to_numpy([float(row[rmse_key]) for row in rows])

    result: list[CorrelationRow] = []
    for display_name, key in diagnostic_keys.items():
        values = _to_numpy([float(row[key]) for row in rows])
        result.append(
            CorrelationRow(
                diagnostic=display_name,
                pearson_mae=_pearson(values, mae_values),
                spearman_mae=_spearman(values, mae_values),
                pearson_rmse=_pearson(values, rmse_values),
                spearman_rmse=_spearman(values, rmse_values),
            )
        )
    return result
