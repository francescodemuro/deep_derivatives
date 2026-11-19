# Deep Derivatives: Neural Option Pricing and Hedging Risk

## Residual-to-hedging extension (22 October 2026)

The executed programming package supporting **From PDE Residuals to Hedging Risk: A Posteriori Diagnostics for Neural Option Pricing with Trading Costs and Volatility Misspecification** is available in [`hedging_risk/`](hedging_risk/README.md).

It adds discounted delta-hedging accounts with opening and liquidation costs, a five-term P&L decomposition, volatility-misspecification stress tests, occupation-based residual validation, and an equal-budget comparison of ten saved PINNs across five training seeds. Analytical Black–Scholes and Crank–Nicolson baselines, raw results, paired path errors, and independent accounting checks are included.

```bash
cd hedging_risk
python -m pip install -r requirements.txt
python verify.py
python report_results.py
```

The shipped results use 12,000 shared test paths. The five-seed interval for the occupation-minus-uniform net hedge RMSE difference includes zero; these experiments do not establish a universal occupation-training advantage. See the package README for the full protocol and [`SOURCE.md`](hedging_risk/SOURCE.md) for recovery provenance.

## Earlier reliability-diagnostics implementation

This repository contains the reproducible Python implementation supporting the manuscript:

**Reliability Diagnostics for Physics-Informed Neural Option-Pricing Models: Residual-Error Geometry, Greek Stability, and No-Arbitrage Structure**

The project studies neural approaches for derivative pricing, with a focus on the reliability of Physics-Informed Neural Networks (PINNs). In particular, it investigates why low PDE residual loss is not, by itself, a sufficient certificate of pricing accuracy, Greek stability, or economic consistency.

---

## Overview

The repository combines:

- Black-Scholes European option pricing
- Supervised neural pricing models
- Physics-Informed Neural Networks
- PDE residual diagnostics
- Automatic differentiation for Greeks
- No-arbitrage violation diagnostics
- Crank-Nicolson finite-difference benchmarking
- A preliminary Heston stochastic-volatility pilot study

The main goal is not simply to train neural networks for option pricing, but to evaluate whether learned pricing functions are reliable from a quantitative finance perspective.

---

## Key Research Question

A PINN can achieve a low PDE residual on sampled collocation points while still producing:

- localized pricing errors;
- unstable Delta or Gamma;
- poor terminal-condition consistency;
- violations of monotonicity or convexity;
- unreliable behavior outside well-sampled regions.

This repository implements diagnostics designed to detect these issues.

---

## Key Results

### Supervised Neural Network vs Exact Black-Scholes

![Supervised vs Exact](assets/bs_supervised_predicted_vs_exact.png)

The supervised neural network closely matches the analytical Black-Scholes formula across most of the evaluation domain.

---

### PINN vs Exact Black-Scholes

![PINN vs Exact](assets/bs_pinn_predicted_vs_exact.png)

The representative PINN captures the qualitative structure of the pricing function but exhibits larger dispersion, especially in high-price regions.

---

### Error Heatmap: Supervised Model

![Supervised Heatmap](assets/bs_supervised_error_heatmap.png)

The supervised model concentrates most of its error near the at-the-money region close to maturity, where the terminal payoff is non-smooth.

---

### Error Heatmap: PINN

![PINN Heatmap](assets/bs_pinn_error_heatmap.png)

The representative PINN displays broader approximation errors, especially in deep in-the-money regions and for longer maturities.

---

## Experimental Components

The repository includes the following reproducible experiments:

### 1. Black-Scholes Supervised Benchmark

A neural network is trained on analytical Black-Scholes prices and evaluated against the exact closed-form solution.

### 2. Black-Scholes PINN Benchmark

A PINN is trained using the Black-Scholes PDE residual and terminal-condition loss.

### 3. Black-Scholes PINN Sweep

The main sweep evaluates **60 PINN configurations** across:

- architectures;
- random seeds;
- loss-weighting schemes;
- raw vs scaled input/output configurations.

### 4. Crank-Nicolson Reference

A finite-difference Crank-Nicolson solver is used as a classical numerical benchmark for the Black-Scholes PDE.

### 5. Heston Pilot Study

The repository includes a preliminary two-configuration Heston stochastic-volatility pilot study. This is used as an illustrative stress test for extending the diagnostic framework to a richer two-factor pricing operator.

The Heston pilot should not be interpreted as a full statistical benchmark. A larger Heston benchmark is left for future work.

---

## Reliability Diagnostics

The implemented diagnostics include:

- mean PDE residual;
- residual variance;
- terminal-condition error;
- Delta violation;
- Gamma violation;
- Greek instability;
- composite reliability score;
- Pearson and Spearman diagnostic correlations with pricing errors.

The composite score combines residual, boundary, no-arbitrage, and sensitivity information. It is intended as an **a posteriori reliability diagnostic**, not as a formal mathematical error bound.

---

## Project Structure

```text
deep_derivatives/
├── src/deep_derivatives/
│   ├── models/          # Neural network architectures
│   ├── losses/          # Supervised and PDE-based losses
│   ├── training/        # Training loops
│   ├── finance/         # Black-Scholes, Crank-Nicolson, Heston pilot reference
│   ├── pinn/            # PINN-specific residual modules
│   ├── evaluation/      # Reliability diagnostics, metrics, correlations
│   └── utils/           # Seeds, device handling, logging utilities
│
├── scripts/             # Training, evaluation, sweep, and reproducibility scripts
├── configs/             # Experiment configurations
├── assets/              # Figures used in README and manuscript
├── outputs/             # Results, figures, and generated outputs
├── requirements.txt
├── pyproject.toml
└── README.md
