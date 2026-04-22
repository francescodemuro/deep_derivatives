# Deep Learning for Derivative Pricing

This project implements neural network approaches for pricing financial derivatives, with a focus on:

- Black–Scholes European options
- Physics-Informed Neural Networks (PINNs)
- PDE-constrained learning
- Automatic differentiation for Greeks

The repository is designed as a research-oriented framework combining:
- quantitative finance
- stochastic calculus
- numerical methods
- deep learning

---

## Key Results

### Supervised Neural Network vs Exact Black–Scholes

![Supervised vs Exact](assets/bs_supervised_predicted_vs_exact.png)

The supervised model closely matches the analytical Black–Scholes formula across the domain.

---

### PINN vs Exact Black–Scholes

![PINN vs Exact](assets/bs_pinn_predicted_vs_exact.png)

The PINN captures the qualitative structure of the pricing function but exhibits larger dispersion, especially in high-price regions.

---

### Error Heatmap (Supervised Model)

![Supervised Heatmap](assets/bs_supervised_error_heatmap.png)

Errors concentrate near the at-the-money region close to maturity, where the payoff is non-smooth.

---

### Error Heatmap (PINN)

![PINN Heatmap](assets/bs_pinn_error_heatmap.png)

The PINN shows larger global errors, especially in deep in-the-money regions and long maturities.

---

## Project Structure

deep_derivatives/
├── src/deep_derivatives/
│ ├── models/ # neural architectures
│ ├── losses/ # PDE and training losses
│ ├── training/ # training loops
│ ├── finance/ # pricing logic (BS, Heston planned)
│ ├── pinn/ # PINN-specific modules
│ ├── utils/ # utilities (seeds, device, logging)
│
├── scripts/ # training scripts
├── configs/ # experiment configurations
├── assets/ # figures used in README
└── outputs/ # training outputs (ignored in git)

---

## Methods

### Supervised Learning
- Trained on exact Black–Scholes labels
- Achieves high pricing accuracy
- Provides stable Delta and Gamma via autograd

### Physics-Informed Neural Networks (PINNs)
- Trained using PDE residual minimization
- Enforces the Black–Scholes equation directly
- Does not require labeled data

---

## Metrics

Evaluation includes:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)
- Greeks accuracy (Delta, Gamma)

---

## Technologies

- Python
- PyTorch
- NumPy
- Matplotlib

---
## How to Run

### Install dependencies

```bash
pip install -r requirements.txt

python scripts/train_bs_supervised.py
python scripts/evaluate_model.py
python scripts/train_bs_pinn.py
python scripts/evaluate_bs_pinn.py

## Future Work

- Heston stochastic volatility PINN
- Deep BSDE methods
- High-dimensional basket options
- Calibration to market data
- No-arbitrage regularization

---

## Author

Francesco Demuro  
Bsc in Mathematical Engineering — Politecnico di Milano

---

## Notes

This project is part of a broader research effort on combining:

- stochastic calculus
- PDE-based pricing
- machine learning

for scalable and high-dimensional derivative pricing.