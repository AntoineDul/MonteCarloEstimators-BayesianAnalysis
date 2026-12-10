# MATH 559 Final Project : Monte Carlo & Bayesian Nonlinear Regression

This repository contains the Python implementations and diagnostic plotting scripts for the MATH 559 Final Project:

- **Part 1 (Monte Carlo Integration):** Estimates $\mathbb{E}_f[X]$ for a non-standard univariate density $f(x) \propto x^3 \exp\{-x/2 - \sqrt{x}\}$ ($x > 0$) using **Rejection Sampling** across multiple Gamma proposal distributions and a **Log-Normal Random Walk Metropolis–Hastings** sampler, comparing estimator variances across replicated runs.
- **Part 2 (Bayesian Nonlinear Regression):** Performs posterior inference on a bi-exponential decay model ($Y_i = \beta_1 e^{-\beta_2 x_i} + \beta_3 e^{-(\beta_2 + \beta_4)x_i} + \epsilon_i$) using an **Adaptive Metropolis-within-Gibbs** MCMC sampler (4D block random-walk MH in log-space with exact conjugate Inverse-Gamma Gibbs updates for $\sigma^2$), complete with multi-chain convergence diagnostics ($\hat{R}$, ESS) and posterior predictive intervals.

## Requirements
- Python 3.9+
- `numpy`, `scipy`, `pandas`, `matplotlib`