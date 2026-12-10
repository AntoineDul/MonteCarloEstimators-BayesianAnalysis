import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, optimize


# ----- Model & Analysis Functions -----

def mu_model(x, beta):
    """mu function given in the problem statement, with beta = [beta_1, beta_2, beta_3, beta_4]."""
    b1, b2, b3, b4 = beta
    return b1 * np.exp(-b2 * x) + b3 * np.exp(-(b2 + b4) * x)


def get_log_likelihood(theta, data):
    """
    Log-likelihood for Y_i ~ Normal(mu(x_i; beta), sigma^2).
    theta = [beta_1, beta_2, beta_3, beta_4, sigma2]
    """
    beta = theta[:4]
    sigma2 = theta[4]

    if np.any(beta <= 0) or sigma2 <= 0:
        return -np.inf

    x = data['x'].values
    y = data['y'].values
    n = len(y)

    rss = np.sum((y - mu_model(x, beta)) ** 2)
    return -0.5 * n * np.log(2.0 * np.pi * sigma2) - (0.5 / sigma2) * rss


def get_likelihood(theta, data):
    """Likelihood L(theta | data) = exp(log_likelihood)."""
    ll = get_log_likelihood(theta, data)
    return 0.0 if np.isneginf(ll) else np.exp(ll)


def _log_target_phi(phi, sigma2, prior_beta, x, y):
    """
    Unnormalized log conditional posterior for phi = log(beta) given sigma^2:
    log L(exp(phi), sigma^2) + sum log p(beta_j) + sum(phi_j) [Jacobian]
    """
    # Guard against extreme overflow in exp(phi)
    if np.any(phi < -25.0) or np.any(phi > 25.0):
        return -np.inf

    beta = np.exp(phi)
    rss = np.sum((y - mu_model(x, beta)) ** 2)
    ll = -0.5 * len(y) * np.log(2.0 * np.pi * sigma2) - (0.5 / sigma2) * rss
    log_prior = np.sum(prior_beta.logpdf(beta))
    log_jacobian = np.sum(phi)

    return ll + log_prior + log_jacobian


def _compute_diagnostics(chains):
    """
    Computes split-Rhat (Gelman-Rubin) and Effective Sample Size (ESS)
    across chains of shape (n_chains, n_samples, n_params).
    """
    n_chains, n_samples, n_params = chains.shape
    rhat = np.zeros(n_params)
    ess = np.zeros(n_params)

    for j in range(n_params):
        draws = chains[:, :, j]
        chain_means = np.mean(draws, axis=1)
        chain_vars = np.var(draws, axis=1, ddof=1)

        W = np.mean(chain_vars)
        B = n_samples * np.var(chain_means, ddof=1)
        var_hat = ((n_samples - 1) / n_samples) * W + (1.0 / n_samples) * B
        rhat[j] = np.sqrt(var_hat / W)

        # Estimate ESS via initial positive sequence of pooled autocorrelation
        centered = draws - chain_means[:, None]
        max_lag = min(n_samples // 2, 500)
        rho_sum = 0.0
        for lag in range(1, max_lag):
            cov_lag = np.mean(centered[:, :-lag] * centered[:, lag:])
            rho = cov_lag / var_hat
            if rho < 0.05:
                break
            rho_sum += rho
        ess[j] = (n_chains * n_samples) / (1.0 + 2.0 * rho_sum)

    return rhat, ess


def get_posterior(prior_beta, prior_sigma2, data,
                  n_chains=4, n_iter=15000, burn_in=5000, seed=559):
    """
    Samples from the joint posterior pi(beta_1..4, sigma^2 | y) using
    Adaptive Metropolis-within-Gibbs MCMC:
      - Block Random-Walk MH on phi = log(beta) in R^4 (with Robbins-Monro covariance adaptation)
      - Exact Conjugate Gibbs update on sigma^2 | beta, y ~ Inv-Gamma(a_n, b_n)
    """
    rng = np.random.default_rng(seed)
    x = data['x'].values
    y = data['y'].values
    n = len(y)

    # Extract Inverse-Gamma hyperparameters (scipy uses a=shape, scale=rate/scale)
    a0 = prior_sigma2.args[0] if prior_sigma2.args else prior_sigma2.kwds['a']
    b0 = prior_sigma2.args[1] if len(prior_sigma2.args) > 1 else prior_sigma2.kwds.get('scale', 1.0)

    # Get NLS starting anchor so chains initialize near high-density region
    p0_beta, _ = optimize.curve_fit(
        lambda x_in, b1, b2, b3, b4: mu_model(x_in, [b1, b2, b3, b4]),
        x, y,
        p0=[1.0, 0.1, 1.0, 0.5],
        bounds=(1e-5, np.inf),
        maxfev=10000
    )
    rss_init = np.sum((y - mu_model(x, p0_beta)) ** 2)
    p0_sigma2 = max(rss_init / max(n - 4, 1), 1e-4)

    all_chains = np.zeros((n_chains, n_iter - burn_in, 5))
    acc_rates = np.zeros(n_chains)

    for c in range(n_chains):
        # Overdispersed initialization around NLS anchor for R-hat validity
        phi_curr = np.log(p0_beta) + rng.normal(0.0, 0.25, size=4)
        sigma2_curr = p0_sigma2 * np.exp(rng.normal(0.0, 0.25))

        # Proposal covariance for 4D block MH (optimal scaling 2.38^2 / d)
        scale_factor = (2.38 ** 2) / 4.0
        prop_cov = 0.02 * np.eye(4)
        phi_history = np.zeros((burn_in, 4))

        log_post_curr = _log_target_phi(phi_curr, sigma2_curr, prior_beta, x, y)
        accepted_post_burn = 0

        for t in range(n_iter):
            # 1. Metropolis-Hastings step for phi = log(beta)
            phi_prop = rng.multivariate_normal(phi_curr, prop_cov)
            log_post_prop = _log_target_phi(phi_prop, sigma2_curr, prior_beta, x, y)

            if np.log(rng.uniform()) < (log_post_prop - log_post_curr):
                phi_curr = phi_prop
                log_post_curr = log_post_prop
                if t >= burn_in:
                    accepted_post_burn += 1

            # 2. Exact Gibbs step for sigma^2 | beta, y
            beta_curr = np.exp(phi_curr)
            rss = np.sum((y - mu_model(x, beta_curr)) ** 2)
            a_post = a0 + 0.5 * n
            b_post = b0 + 0.5 * rss
            sigma2_curr = stats.invgamma.rvs(a=a_post, scale=b_post, random_state=rng)

            # Re-evaluate log_post_curr at updated sigma^2 for next MH step
            log_post_curr = _log_target_phi(phi_curr, sigma2_curr, prior_beta, x, y)

            # Adapt proposal covariance during burn-in only (vanishing adaptation)
            if t < burn_in:
                phi_history[t] = phi_curr
                if t >= 500 and t % 100 == 0:
                    emp_cov = np.cov(phi_history[:t + 1], rowvar=False)
                    prop_cov = scale_factor * (emp_cov + 1e-6 * np.eye(4))
            else:
                all_chains[c, t - burn_in, :4] = beta_curr
                all_chains[c, t - burn_in, 4] = sigma2_curr

        acc_rates[c] = accepted_post_burn / (n_iter - burn_in)

    rhat, ess = _compute_diagnostics(all_chains)
    pooled_samples = all_chains.reshape(-1, 5)

    return {
        'param_names': ['beta_1', 'beta_2', 'beta_3', 'beta_4', 'sigma^2'],
        'chains': all_chains,          # shape: (n_chains, n_post_samples, 5)
        'samples': pooled_samples,     # shape: (n_chains * n_post_samples, 5)
        'acc_rates': acc_rates,
        'rhat': rhat,
        'ess': ess
    }


# ----- Plotting Functions -----

def plot_x_vs_y(data, posterior=None):
    plt.figure(figsize=(10, 6))
    plt.scatter(data['x'], data['y'], color='blue', alpha=0.5, label='Observed Data')

    if posterior is not None:
        x_grid = np.linspace(data['x'].min(), data['x'].max(), 200)
        samples = posterior['samples']
        # Subsample 1,000 posterior draws for smooth credible & predictive bands
        idx = np.linspace(0, len(samples) - 1, 1000, dtype=int)
        sub = samples[idx]

        mu_curves = np.array([mu_model(x_grid, th[:4]) for th in sub])
        y_pred = mu_curves + np.random.default_rng(42).normal(
            0.0, np.sqrt(sub[:, 4])[:, None], size=mu_curves.shape
        )

        mean_curve = np.mean(mu_curves, axis=0)
        ci_low, ci_high = np.percentile(mu_curves, [2.5, 97.5], axis=0)
        pi_low, pi_high = np.percentile(y_pred, [2.5, 97.5], axis=0)

        plt.plot(x_grid, mean_curve, color='red', linewidth=2, label='Posterior Mean Fit')
        plt.fill_between(x_grid, ci_low, ci_high, color='red', alpha=0.25, label='95% Credible Band (Mean)')
        plt.fill_between(x_grid, pi_low, pi_high, color='orange', alpha=0.15, label='95% Posterior Predictive Band')

    plt.title('Scatter plot of x vs y')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True)
    plt.savefig('Q2/results/scatter_plot_x_vs_y.png', dpi=300)
    plt.show()


def plot_posterior(prior, posterior, prior_name, posterior_name):
    """
    Plots prior PDF vs empirical MCMC posterior histogram/KDE for each parameter.
    """
    if "Gamma" in prior_name and "Inverse" not in prior_name:
        indices = [0, 1, 2, 3]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()
    else:
        indices = [4]
        fig, axes = plt.subplots(1, 1, figsize=(7, 5))
        axes = [axes]

    samples = posterior['samples']

    for ax, idx in zip(axes, indices):
        name = posterior['param_names'][idx]
        s = samples[:, idx]
        post_mean = np.mean(s)
        ci_low, ci_high = np.percentile(s, [2.5, 97.5])

        # Histogram + KDE of posterior draws
        ax.hist(s, bins=50, density=True, color='steelblue', alpha=0.45, label=f'{posterior_name} (MCMC)')
        kde = stats.gaussian_kde(s)
        grid = np.linspace(max(1e-6, s.min()), s.max(), 400)
        ax.plot(grid, kde(grid), color='navy', linewidth=2, label='Posterior KDE')

        # Prior density overlay
        ax.plot(grid, prior.pdf(grid), '--', color='darkred', linewidth=1.8, label=prior_name)
        ax.axvline(post_mean, color='black', linestyle=':', label=f'Mean = {post_mean:.4f}')
        ax.axvspan(ci_low, ci_high, color='steelblue', alpha=0.12, label='95% Credible Interval')

        ax.set_title(f'Prior vs. MCMC Posterior for {name}')
        ax.set_xlabel(name)
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    filename = posterior_name.lower().replace(" ", "_")
    plt.savefig(f'Q2/results/{filename}.png', dpi=300)
    plt.show()


def plot_mcmc_diagnostics(posterior):
    """Generates multi-chain trace plots for Part (c) convergence diagnostics."""
    chains = posterior['chains']
    names = posterior['param_names']
    fig, axes = plt.subplots(5, 1, figsize=(11, 12), sharex=True)

    for j, ax in enumerate(axes):
        for c in range(chains.shape[0]):
            ax.plot(chains[c, :, j], alpha=0.6, linewidth=0.7, label=f'Chain {c+1}' if j == 0 else None)
        ax.set_ylabel(names[j])
        ax.set_title(f"Trace Plot: {names[j]} (R-hat = {posterior['rhat'][j]:.4f}, ESS = {posterior['ess'][j]:.0f})")
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(loc='upper right', ncol=4)

    axes[-1].set_xlabel('Post-Burn-in Iteration')
    plt.tight_layout()
    plt.savefig('Q2/results/mcmc_trace_diagnostics.png', dpi=300)
    plt.show()



# ----- Main function -----

def main():

    # Read data from CSV file
    data = pd.read_csv("Q2/NLR1.csv")

    # Plot initial x vs y
    plot_x_vs_y(data)

    # Define prior distributions:
    # prior1 applies independently to beta_1, beta_2, beta_3, beta_4 > 0
    # prior2 applies to residual variance sigma^2 > 0
    # Shape a=1.0 (Exponential) or a=0.5 allows values near 0 without boundary repulsion,
    # while scale=10.0 keeps the tail flat across wide parameter scales.
    prior1 = stats.gamma(a=1.0, scale=10.0)      # Mean = 10, SD = 10, positive density at 0+
    prior2 = stats.invgamma(a=0.1, scale=0.1)    # Weakly informative (adds only 0.2 pseudo-df)

    # Run Metropolis-within-Gibbs MCMC
    posterior = get_posterior(prior1, prior2, data)

    # Print MCMC diagnostics & numerical summary for Part (c) & (d)
    print(f"\nBlock MH Acceptance Rates per Chain: {np.round(posterior['acc_rates'], 3)}")
    print("\n--- MCMC Posterior Parameter Summary ---")
    for j, name in enumerate(posterior['param_names']):
        s = posterior['samples'][:, j]
        ci_low, ci_high = np.percentile(s, [2.5, 97.5])
        print(f"{name:8s} | Mean: {np.mean(s):8.4f} | Median: {np.median(s):8.4f} | "
              f"SD: {np.std(s):8.4f} | 95% CI: [{ci_low:8.4f}, {ci_high:8.4f}] | "
              f"R-hat: {posterior['rhat'][j]:.4f} | ESS: {posterior['ess'][j]:6.0f}")

    # Plot fitted curve with 95% credible & posterior predictive bands
    plot_x_vs_y(data, posterior=posterior)

    # Plot prior and posterior distributions
    plot_posterior(prior1, posterior, "Gamma Prior", "Gamma Posterior")
    plot_posterior(prior2, posterior, "Inverse Gamma Prior", "Inverse Gamma Posterior")

    # Plot MCMC trace diagnostics
    plot_mcmc_diagnostics(posterior)



if __name__ == "__main__":
    main()