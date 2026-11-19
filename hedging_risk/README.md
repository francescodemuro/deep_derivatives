# From PDE Residuals to Hedging Risk — programming package

Recovered from the executed reproducibility archive prepared on 22 October 2026. This directory extends the earlier reliability-diagnostics code with hedging accounts, transaction costs, volatility misspecification and occupation-based residual evaluation. See [SOURCE.md](SOURCE.md) for provenance and the exact import scope.

## Contents

- `experiments.py`: PINN training, analytical Black–Scholes and Crank–Nicolson baselines, controlled perturbations, hedging, volatility stress tests, decomposition audits and figures.
- `verify.py`: independent cash-account recursion, analytic/autodiff derivative checks, call-put parity, residual-sign checks and analytical moment constants.
- `report_results.py`: generate numerical summaries and LaTeX tables from the saved results.
- `checkpoints/`: ten trained states, including metadata, training histories, seeds and timings.
- `results/`: executed CSV/JSON results, paired path errors, tables, environment metadata and verification logs.
- `figures/`: vector PDF figures produced by the experiments.
- `requirements.txt`: dependency versions used in the original execution.
- `MANIFEST.sha256`: checksums for the imported package and its documentation.

## Run

Use a separate Python 3.12 environment for this study. The requirements include the official PyTorch CPU wheel index. Run from this directory:

```bash
python -m pip install -r requirements.txt
sha256sum -c MANIFEST.sha256
python verify.py
python report_results.py
```

The first command after installation checks the imported files. Verification and report generation write into `results/`; the manifest describes the committed snapshot before rerunning these commands.

Full reproduction, reusing the shipped trained states:

```bash
python experiments.py all
python verify.py
python report_results.py
```

Individual experiment commands:

```bash
python experiments.py train
python experiments.py evaluate --paths 12000
python experiments.py audit --audit-paths 3000
python experiments.py figures
```

`train` reuses checkpoints with matching budgets. To retrain all ten networks, work in a copy with an empty `checkpoints/` directory. The shipped study uses 4,000 optimization steps and batch size 512; a different requested budget is rejected when existing checkpoint metadata do not match. Changing the budget or path count defines a different experiment. Evaluation overwrites its saved outputs, so use a separate copy to retain the original results.

## Protocol

The contract is a non-dividend-paying European call with S0=K=100, maturity 0.25 years, r=0.02 and pricing volatility 0.20. Put approximations are derived by parity. The architecture is a three-hidden-layer, width-32 tanh network with float64 arithmetic. Training seeds are 11, 23, 37, 51 and 71 for each of the uniform and occupation objectives. Both objectives use the same architecture, initialization seeds, training budget, terminal and boundary penalties, optimizer and learning-rate schedule. No analytical price or Greek labels are used for training.

Uniform collocation stocks are sampled on [0,300]. Occupation collocation stocks follow exact GBM time marginals. Main evaluation uses 12,000 shared paths with seed 20261022 and 1,008 time steps. Diagnostic states use seed 311003. Pricing/Greek comparisons exclude the last 1/252 year, while the full-horizon residual scores use a separate time sample. Model selection uses discounted residual RMS; displayed residual RMS columns are undiscounted.

The decomposition audit uses 3,000 separate paths with seed 878821 and a 4,032-step fine reference. Stress regimes include matched volatility, constant volatility 0.16 or 0.24, and state-dependent volatility. Constant-volatility paths use exact GBM transitions; the state-dependent stress uses log Euler and includes SDE discretization error.

## Account and statistical conventions

Initial wealth equals the approximation's quoted price before paying the opening stock cost. All trades, including opening and liquidation, incur proportional costs. Cash borrows or earns at r. P&L and stock-dollar turnover are discounted; positive P&L is a surplus for the short-option hedger and reported loss is its negative. Common-price comparisons instead use the analytical initial quote with the same trading strategy. The five identity terms are terminal mismatch, PDE residual, volatility misspecification, discrete rebalancing and trading costs.

The saved five-seed occupation-minus-uniform net hedge RMSE difference is approximately −1.483 dollars, with a paired 95% Student interval of [−4.182, 1.216]. It includes zero. Own-price and common-initial-capital comparisons answer different questions. The limited-budget networks are less accurate than the classical one-dimensional solver.

Mean and RMSE intervals are conditional Monte Carlo diagnostics; tail intervals use 250 path-bootstrap resamples. Training-objective comparisons use five independent seed pairs, conditional on shared test paths. Numerical residual scores and component estimates are not certified total-risk bounds or physical-market tail guarantees. Stochastic-integral quadrature gaps are retained rather than forced to zero. Moment bounds based on tanh weight norms are explicit but very conservative.

The original execution environment and timings are recorded in `results/`. Outputs can vary across hardware and numerical-library versions. Writing, derivations and code in the recovered project were prepared with AI assistance.
