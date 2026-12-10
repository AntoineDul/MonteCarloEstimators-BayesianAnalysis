import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate

plt.style.use('seaborn-v0_8-whitegrid')

# ----- Target Density & Normalization -----

def f_unnorm(x):
    """Unnormalized target density f_tilde(x) for x > 0."""
    x = np.asarray(x)
    res = np.zeros_like(x, dtype=float)
    mask = x > 0
    res[mask] = (x[mask] ** 3) * np.exp(-x[mask] / 2.0 - np.sqrt(x[mask]))
    return res if res.ndim > 0 else float(res)

# Compute exact normalizing constant c and theoretical E_f[X]
Z, _ = integrate.quad(f_unnorm, 0, np.inf)
C_NORM = 1.0 / Z
EXACT_MEAN, _ = integrate.quad(lambda x: x * C_NORM * f_unnorm(x), 0, np.inf)

def f_target(x):
    """Normalized target pdf f(x)."""
    return C_NORM * f_unnorm(x)

def log_f_target(x):
    """Log normalized target pdf log f(x) to prevent numerical underflow."""
    if x <= 0:
        return -np.inf
    return np.log(C_NORM) + 3.0 * np.log(x) - x / 2.0 - np.sqrt(x)


# ----- Metropolis-Hastings Functions -----

def get_alpha(x_t, z, log_pi):
    """Compute acceptance probability alpha(x_t, z) safely on the log scale."""
    log_ratio = (log_pi(z) - log_pi(x_t)) + (np.log(z) - np.log(x_t))
    return 1.0 if log_ratio >= 0.0 else np.exp(log_ratio)

def propose_x(x_t, rng, sigma=1.0):
    """Propose a new sample z from LogNormal(log(x_t), sigma^2)."""
    epsilon = rng.normal(loc=0.0, scale=sigma)
    return x_t * np.exp(epsilon)

def metropolis_hastings(log_pi, x0, n_samples, rng, sigma=1.0):
    """Run the Metropolis-Hastings algorithm and return samples + acceptance rate."""
    samples = np.zeros(n_samples)
    samples[0] = x0
    accepted = 0

    for t in range(1, n_samples):
        x_t = samples[t - 1]
        z = propose_x(x_t, rng, sigma=sigma)
        alpha = get_alpha(x_t, z, log_pi)
        u = rng.uniform(0.0, 1.0)

        if u <= alpha:
            samples[t] = z
            accepted += 1
        else:
            samples[t] = x_t

    acc_rate = accepted / (n_samples - 1)
    return samples, acc_rate

def run_metropolis_hastings(log_pi, x0, rng, n_samples=10_000, sigma=1.0):
    """Wrapper to run Metropolis-Hastings and return samples and acceptance rate."""
    return metropolis_hastings(log_pi, x0, n_samples, rng, sigma=sigma)


# ----- Plot Functions -----

def plot_mh_sample(samples, pi, name="Log-Normal RW MH", burn_in=1_000, max_lag=40):
    """
    Plots 3 diagnostics for a single Metropolis-Hastings run:
      1. Trace plot of the chain (highlighting burn-in)
      2. Histogram of post-burn-in sampled values overlaid with f(x)
      3. Autocorrelation function (ACF) up to max_lag
    """
    post_samples = samples[burn_in:]
    x_grid = np.linspace(1e-3, max(22, np.percentile(post_samples, 99.8)), 1000)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. Trace plot (showing first 3,000 steps so mixing is clearly visible)
    display_len = min(len(samples), 3_000)
    axes[0].plot(np.arange(display_len), samples[:display_len], color='teal', lw=0.7, alpha=0.85)
    axes[0].axvline(burn_in, color='orange', linestyle=':', lw=1.5, label=f'Burn-in ({burn_in})')
    axes[0].axhline(EXACT_MEAN, color='crimson', linestyle='--', lw=1.5, label=rf'True Mean ({EXACT_MEAN:.2f})')
    axes[0].set_title(f'1. Trace Plot ({name})', fontweight='bold')
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel(r'State $x_t$')
    axes[0].legend()

    # 2. Histogram of sampled values vs f(x)
    axes[1].hist(
        post_samples, bins=50, density=True, color='teal',
        alpha=0.65, edgecolor='white', label='MH Samples (Post Burn-in)'
    )
    axes[1].plot(x_grid, pi(x_grid), 'k-', lw=2.2, label=r'Target PDF $f(x)$')
    axes[1].set_title(f'2. Sample Histogram vs. $f(x)$', fontweight='bold')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('Density')
    axes[1].legend()

    # 3. Autocorrelation Function (ACF)
    centered = post_samples - np.mean(post_samples)
    var0 = np.dot(centered, centered)
    acf_vals = [1.0] + [
        np.dot(centered[:-lag], centered[lag:]) / var0 for lag in range(1, max_lag + 1)
    ]
    lags = np.arange(max_lag + 1)
    conf_bound = 1.96 / np.sqrt(len(post_samples))

    axes[2].bar(lags, acf_vals, width=0.45, color='teal', alpha=0.85)
    axes[2].axhline(conf_bound, color='gray', linestyle='--', lw=1.0, label='95% White Noise Bound')
    axes[2].axhline(-conf_bound, color='gray', linestyle='--', lw=1.0)
    axes[2].axhline(0, color='black', lw=0.8)
    axes[2].set_title('3. Sampler Autocorrelation (ACF)', fontweight='bold')
    axes[2].set_xlabel('Lag')
    axes[2].set_ylabel('Autocorrelation')
    axes[2].legend()

    plt.tight_layout()
    plt.show()
    plt.savefig(f'results/MH/diagnostics_{name.replace(" ", "_")}.png', dpi=300)


def plot_mh_variance(replicated_means, name="Log-Normal RW MH"):
    """
    Plots how the empirical variance of the MH Monte Carlo estimator changes
    across replicated runs (running variance curve + distribution boxplot).
    """
    replicated_means = np.asarray(replicated_means)
    n_reps = len(replicated_means)
    rep_indices = np.arange(2, n_reps + 1)

    # Cumulative sample variance of the estimator mean across 2, 3, ..., R replications
    running_vars = [np.var(replicated_means[:r], ddof=1) for r in rep_indices]
    final_var = running_vars[-1]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={'width_ratios': [2.2, 1]})

    # Left panel: Running variance trajectory across replications
    axes[0].plot(rep_indices, running_vars, color='teal', lw=2.0, label='Cumulative Estimator Variance')
    axes[0].axhline(
        final_var, color='crimson', linestyle='--', lw=1.5,
        label=rf'Final Variance at R={n_reps}: {final_var:.6f}'
    )
    axes[0].set_title(f'Estimator Variance Convergence Across Replications ({name})', fontweight='bold')
    axes[0].set_xlabel('Number of Replications (R)')
    axes[0].set_ylabel(r'Empirical Variance $\widehat{\mathrm{Var}}(\hat{\mathbb{E}}_f[X])$')
    axes[0].legend()

    # Right panel: Boxplot of the replicated mean estimates
    bp = axes[1].boxplot(replicated_means, tick_labels=[name], patch_artist=True, widths=0.4)
    bp['boxes'][0].set_facecolor('teal')
    bp['boxes'][0].set_alpha(0.7)
    axes[1].axhline(
        EXACT_MEAN, color='black', linestyle='--', lw=1.5,
        label=rf'Exact $\mathbb{{E}}_f[X] = {EXACT_MEAN:.4f}$'
    )
    axes[1].set_title(f'Spread Across {n_reps} Runs', fontweight='bold')
    axes[1].set_ylabel(r'Estimated Mean $\hat{\mathbb{E}}_f[X]$')
    axes[1].legend()

    plt.tight_layout()
    plt.show()
    plt.savefig(f'results/MH/variance_comparison_{name.replace(" ", "_")}.png', dpi=300)


# ----- Main Function -----

def main():
    rng = np.random.default_rng(seed=42)

    x0 = 1.0
    n_samples = 10_000
    burn_in = 1_000
    nb_replications = 500
    sigma = 1.0

    print(f"Normalizing constant c = {C_NORM:.6f}")
    print(f"Exact E_f[X]           = {EXACT_MEAN:.6f}\n")

    # 1. Single diagnostic run
    first_samples, acc_rate = run_metropolis_hastings(log_f_target, x0, rng, n_samples, sigma=sigma)
    print(f"Diagnostic MH Run | Acceptance Rate: {acc_rate * 100:.1f}% | Mean (post burn-in): {np.mean(first_samples[burn_in:]):.6f}")
    plot_mh_sample(first_samples, f_target, name=f"MH (sigma={sigma})", burn_in=burn_in)

    # 2. Replicated runs to evaluate Monte Carlo estimator variance
    replicated_means = [np.mean(first_samples[burn_in:])]
    for _ in range(1, nb_replications):
        mh_samples, _ = run_metropolis_hastings(log_f_target, x0, rng, n_samples, sigma=sigma)
        replicated_means.append(np.mean(mh_samples[burn_in:]))

    replicated_means = np.array(replicated_means)
    print(
        f"Over {nb_replications} replications (N={n_samples}, burn-in={burn_in}): "
        f"Grand Mean = {np.mean(replicated_means):.6f}, "
        f"Estimator Variance = {np.var(replicated_means, ddof=1):.6f}"
    )

    plot_mh_variance(replicated_means, name=f"MH (sigma={sigma})")


if __name__ == "__main__":
    main()