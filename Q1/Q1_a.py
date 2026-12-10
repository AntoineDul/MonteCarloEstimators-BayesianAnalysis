import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, integrate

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


# ----- Rejection Sampling Functions -----

def find_M(f, f0, x_grid):
    """Finds M = sup_x f(x) / f0(x) over a fine grid covering (0, 50]."""
    ratios = f(x_grid) / f0.pdf(x_grid)
    return np.max(ratios)

def rejection_sampling(f, f0, M, n_proposals, rng):
    """Vectorized rejection sampling for a fixed budget of n_proposals."""
    x = f0.rvs(size=n_proposals, random_state=rng)
    u = rng.uniform(0.0, 1.0, size=n_proposals)
    accepted = x[u <= f(x) / (M * f0.pdf(x))]
    return accepted

def run_rejection_sampling(f, f0, rng, n_proposals=10_000):
    """Finds envelope M and generates accepted samples from a proposal budget."""
    x_grid = np.linspace(1e-6, 50, 10_000)
    M = find_M(f, f0, x_grid)
    samples = rejection_sampling(f, f0, M, n_proposals, rng)
    return samples, M


# ----- Plot Functions -----

def display_results(samples, f, f0, M, name):
    """
    Plots for a given proposal f0:
      1. f(x) and f_0(x)
      2. Normalized histogram of accepted values alongside f(x) and M * f_0(x)
    """
    x_grid = np.linspace(1e-3, 22, 1000)
    f_vals = f(x_grid)
    f0_vals = f0.pdf(x_grid)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Subplot 1: Target f(x) vs Proposal f_0(x)
    axes[0].plot(x_grid, f_vals, 'k-', lw=2.2, label=r'Target $f(x)$')
    axes[0].plot(x_grid, f0_vals, 'b--', lw=2.0, label=rf'Proposal $f_0(x)$: {name}')
    axes[0].set_title(rf'Target $f(x)$ vs. Proposal $f_0(x)$ ({name})', fontweight='bold')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('Density')
    axes[0].legend()

    # Subplot 2: Histogram of accepted points, f(x), and M * f_0(x)
    axes[1].hist(
        samples, bins=45, density=True, color='steelblue',
        alpha=0.65, edgecolor='white',
        label=f'Accepted Samples (n={len(samples):,})'
    )
    axes[1].plot(x_grid, f_vals, 'k-', lw=2.2, label=r'Target $f(x)$')
    axes[1].plot(x_grid, M * f0_vals, 'r--', lw=2.0, label=rf'Envelope $M f_0(x)$ ($M={M:.2f}$)')
    axes[1].fill_between(x_grid, f_vals, M * f0_vals, color='red', alpha=0.10, label='Rejection Region')
    axes[1].set_title(rf'Accepted Histogram, $f(x)$, and $M f_0(x)$ ({name})', fontweight='bold')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('Density')
    axes[1].set_ylim(0, max(np.max(M * f0_vals) * 1.1, 0.25))
    axes[1].legend()

    plt.tight_layout()
    plt.show()
    plt.savefig(f'results/rejection_sampling/diagnostics_{name.replace(" ", "_")}.png', dpi=300)


def display_variance_comparison(replicated_means, M_values):
    """
    Plots a boxplot of replicated Monte Carlo mean estimates across different
    choices of f_0(x) to compare estimator variance.
    """
    names = list(replicated_means.keys())
    data = [replicated_means[name] for name in names]
    labels = [f"{name}\n(M = {M_values[name]:.2f})" for name in names]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.45)

    colors = ['#4C72B0', '#55A868', '#DD8452', '#C44E52']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.axhline(
        EXACT_MEAN, color='black', linestyle='--', lw=1.5,
        label=rf'Exact $\mathbb{{E}}_f[X] = {EXACT_MEAN:.4f}$'
    )
    ax.set_title('Monte Carlo Estimator Variance Across Proposal Choices (200 Replications)', fontweight='bold')
    ax.set_ylabel(r'Estimated Mean $\hat{\mathbb{E}}_f[X]$')
    ax.legend()

    plt.tight_layout()
    plt.show()
    plt.savefig('results/rejection_sampling/variance_comparison.png', dpi=300)


# ----- Main Function -----

def main():
    rng = np.random.default_rng(559)
    print(f"Normalizing constant c = {C_NORM:.6f}")
    print(f"Exact E_f[X]           = {EXACT_MEAN:.6f}")

    # Valid Gamma(k, theta) proposals satisfying k <= 4 and theta >= 2
    f0_dict = {
        "Gamma(2.5, 2.5)": stats.gamma(a=2.5, scale=2.5),
        "Gamma(3.5, 2.0)": stats.gamma(a=3.5, scale=2.0),
        "Gamma(3.0, 3.0)": stats.gamma(a=3.0, scale=3.0),
        "Gamma(4.0, 2.0)": stats.gamma(a=4.0, scale=2.0),
    }

    n_replications = 200
    n_proposals_per_run = 5_000

    replicated_means = {}
    M_values = {}

    for name, f0 in f0_dict.items():
        print(f"\n--- Proposal: {name} ---")

        # Single large run for diagnostic plots
        samples, M = run_rejection_sampling(f_target, f0, rng, n_proposals=20_000)
        M_values[name] = M
        print(f"Envelope M = {M:.4f} | Theoretical Acceptance Rate = {100 / M:.1f}%")
        print(f"Diagnostic run accepted samples: {len(samples):,} | Sample Mean: {np.mean(samples):.6f}")

        display_results(samples, f_target, f0, M, name)

        # Replicated runs to measure estimator variance
        run_means = []
        for _ in range(n_replications):
            rep_samples = rejection_sampling(f_target, f0, M, n_proposals_per_run, rng)
            run_means.append(np.mean(rep_samples))

        replicated_means[name] = np.array(run_means)
        print(
            f"Over {n_replications} runs (N_prop={n_proposals_per_run}): "
            f"Mean of Est = {np.mean(run_means):.5f}, "
            f"Variance of Est = {np.var(run_means, ddof=1):.6f}"
        )

    # Compare estimator variances across all f_0 choices
    display_variance_comparison(replicated_means, M_values)


if __name__ == "__main__":
    main()