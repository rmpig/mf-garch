"""
Weighting Schemes for GARCH-MIDAS Models

This module contains functions for calculating and visualizing the weighting
schemes used in the long-term (MIDAS) component of GARCH-MIDAS models.

Conventions
-----------
The long-term component is

    tau_t = exp( m + theta * sum_{k=1}^{K} phi_k * (X_{p(t)-k} - Xbar_t) )

where ``X`` is the covariate observed on the **low-frequency grid** (one value
per low-frequency period ``p``), ``Xbar_t`` is the mean of the ``K`` lagged
values and ``phi`` are the Beta weights.  ``K`` counts low-frequency periods
(weeks, months, ...), *not* high-frequency observations.  ``tau_t`` is
constant within a low-frequency period and only uses periods that are already
completed, so no information from the current period leaks into ``tau``.
This mirrors the specification of Engle, Ghysels & Sohn (2013) and of the R
package ``mfGARCH``.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, Tuple

# exp() argument is clipped to avoid overflow while remaining monotone
_EXP_CLIP = 700.0


def calculate_phi(w1: float, w2: float, K: int) -> np.ndarray:
    """
    Calculate the (normalized) Beta weighting scheme.

    phi_k = f(k/K; w1, w2) / sum_j f(j/K; w1, w2)

    Parameters:
        w1: First parameter of the Beta distribution
        w2: Second parameter of the Beta distribution
        K: Number of lags (in low-frequency periods)

    Returns:
        Array of weights phi_k for k = 1, ..., K (summing to one)
    """
    if K <= 0:
        raise ValueError("K must be positive")
    if w1 <= 0 or w2 <= 0:
        raise ValueError("w1 and w2 must be positive")

    k = np.arange(1, K + 1, dtype=float)
    x = k / K

    # Beta density without the (irrelevant) normalizing constant, evaluated in
    # log space so that parameters near zero (where the density diverges at one
    # of the end points) cannot produce inf / nan.
    x = np.clip(x, 1e-12, 1.0 - 1e-12)
    log_weights = (w1 - 1.0) * np.log(x) + (w2 - 1.0) * np.log1p(-x)
    log_weights -= np.max(log_weights)
    weights = np.exp(log_weights)

    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        # Degenerate case: fall back to a point mass on lag 1
        weights = np.zeros(K)
        weights[0] = 1.0
        return weights

    return weights / total


def calculate_phi_unrestricted(w1: float, w2: float, K: int) -> np.ndarray:
    """
    Calculate the unrestricted Beta weighting scheme (kept for convenience).

    Parameters:
        w1: First parameter of the Beta distribution (unrestricted)
        w2: Second parameter of the Beta distribution
        K: Number of lags

    Returns:
        Array of weights phi_k for k = 1, ..., K
    """
    return calculate_phi(w1, w2, K)


def _phi_from_scheme(weighting: str, w1: float, w2: float, K: int) -> np.ndarray:
    """Resolve the weighting scheme into a vector of weights."""
    if weighting == "beta.restricted":
        return calculate_phi(1.0, w2, K)
    if weighting == "beta.unrestricted":
        return calculate_phi(w1, w2, K)
    raise ValueError(
        "Incorrect weighting scheme specified - options are "
        "'beta.restricted' and 'beta.unrestricted'."
    )


def _midas_filter(x_period: np.ndarray,
                  m: float,
                  theta: float,
                  phi: np.ndarray,
                  K: int) -> np.ndarray:
    """
    Apply the MIDAS filter on the low-frequency grid.

    Parameters:
        x_period: Covariate values, one per low-frequency period
        m: Intercept
        theta: Slope
        phi: Weights of length K
        K: Number of lags (in low-frequency periods)

    Returns:
        Array of tau values, one per low-frequency period
    """
    n_periods = len(x_period)
    if K >= n_periods:
        raise ValueError(
            "K (%d) must be smaller than the number of low-frequency periods "
            "(%d). Increase the sample or decrease K." % (K, n_periods)
        )

    tau = np.empty(n_periods, dtype=float)
    # The first K periods have no complete history: use the unconditional value
    tau[:K] = np.exp(np.clip(m, -_EXP_CLIP, _EXP_CLIP))

    for i in range(K, n_periods):
        # Only the K most recent *completed* periods enter; the window is
        # demeaned with its own mean so that tau_t never uses information from
        # period t or later.
        window = x_period[i - K:i]
        lagged = (window - window.mean())[::-1]
        weighted_sum = float(np.dot(phi, lagged))
        tau[i] = np.exp(np.clip(m + theta * weighted_sum, -_EXP_CLIP, _EXP_CLIP))

    return tau


def _period_covariate(covariate: np.ndarray,
                      low_freq) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collapse a high-frequency covariate onto the low-frequency grid.

    Parameters:
        covariate: High-frequency covariate values
        low_freq: Low-frequency identifier (one label per high-frequency obs)

    Returns:
        Tuple (x_period, codes) where x_period holds one covariate value per
        low-frequency period and codes maps each observation to its period.
    """
    labels = pd.Series(np.asarray(low_freq).ravel())
    if labels.isna().any():
        raise ValueError("The low-frequency identifier contains missing values.")

    codes, _ = pd.factorize(labels, sort=False)
    first_idx = np.unique(codes, return_index=True)[1]
    x_period = np.asarray(covariate, dtype=float)[first_idx]

    return x_period, codes


def calculate_tau(covariate: np.ndarray,
                  m: float,
                  theta: float,
                  w1: float,
                  w2: float,
                  K: int,
                  weighting: str = "beta.restricted",
                  low_freq=None) -> np.ndarray:
    """
    Calculate the long-term component tau_t.

    The model is log(tau_t) = m + theta * sum_k phi_k * (X_{p(t)-k} - mean(X)),
    where p(t) is the low-frequency period that observation t belongs to and
    the sum runs over the K most recent *completed* periods.

    Parameters:
        covariate: Covariate values on the high-frequency grid (daily)
        m: Intercept parameter
        theta: Slope parameter
        w1: First Beta parameter (only used by beta.unrestricted)
        w2: Second Beta parameter
        K: Number of lags, counted in low-frequency periods
        weighting: "beta.restricted" or "beta.unrestricted"
        low_freq: Low-frequency identifier with one label per observation. If
            None, ``covariate`` is assumed to already live on the low-frequency
            grid (one value per period) and the returned array has the same
            length, one tau per period.

    Returns:
        Array of tau values, one per observation (or per period if
        ``low_freq`` is None).
    """
    covariate = np.asarray(covariate, dtype=float)

    if low_freq is not None and len(low_freq) != len(covariate):
        raise ValueError(
            "`low_freq` must have one entry per observation (%d), got %d."
            % (len(covariate), len(low_freq))
        )

    if K == 0:
        return np.full(len(covariate), np.exp(np.clip(m, -_EXP_CLIP, _EXP_CLIP)))

    if not np.all(np.isfinite(covariate)):
        raise ValueError("The covariate contains non-finite values.")

    phi = _phi_from_scheme(weighting, w1, w2, K)

    if low_freq is None:
        return _midas_filter(covariate, m, theta, phi, K)

    x_period, codes = _period_covariate(covariate, low_freq)
    tau_period = _midas_filter(x_period, m, theta, phi, K)

    return tau_period[codes]


def plot_weighting_scheme(w1: float,
                          w2: float,
                          K: int,
                          weighting: str = "beta.restricted",
                          figsize: Tuple[int, int] = (10, 6),
                          save_path: Optional[str] = None) -> None:
    """
    Plot the weighting scheme.

    Parameters:
        w1: First Beta parameter
        w2: Second Beta parameter
        K: Number of lags
        weighting: Weighting scheme type
        figsize: Figure size
        save_path: Path to save plot (optional)
    """
    if weighting == "beta.restricted":
        weights = calculate_phi(1.0, w2, K)
        title = f"Beta-Restricted Weighting Scheme (w2={w2:.3f}, K={K})"
    else:
        weights = calculate_phi(w1, w2, K)
        title = f"Beta-Unrestricted Weighting Scheme (w1={w1:.3f}, w2={w2:.3f}, K={K})"

    fig, ax = plt.subplots(figsize=figsize)

    lags = np.arange(1, K + 1)
    ax.bar(lags, weights, alpha=0.7, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Lag (k)')
    ax.set_ylabel('Weight (phi_k)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    if K <= 20:
        for lag, weight in zip(lags, weights):
            ax.text(lag, weight + 0.001, f'{weight:.3f}',
                    ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def compare_weighting_schemes(w2_values: list,
                              K: int = 52,
                              figsize: Tuple[int, int] = (12, 8)) -> None:
    """
    Compare different weighting schemes.

    Parameters:
        w2_values: List of w2 values to compare
        K: Number of lags
        figsize: Figure size
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()

    colors = ['blue', 'red', 'green', 'orange', 'purple']

    for i, w2 in enumerate(w2_values[:4]):
        weights = calculate_phi(1.0, w2, K)
        lags = np.arange(1, K + 1)

        ax = axes[i]
        ax.plot(lags, weights, color=colors[i % len(colors)], linewidth=2)
        ax.fill_between(lags, weights, alpha=0.3, color=colors[i % len(colors)])
        ax.set_title(f'w2 = {w2}')
        ax.set_xlabel('Lag')
        ax.set_ylabel('Weight')
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Comparison of Beta Weighting Schemes (K={K})')
    plt.tight_layout()
    plt.show()


def optimal_weighting_analysis(covariate: np.ndarray,
                               returns: np.ndarray,
                               K_range: range = range(1, 53),
                               w2_range: np.ndarray = np.linspace(1.1, 10, 20)) -> dict:
    """
    Grid search over K and w2 that maximizes the correlation between the
    long-term component and realized volatility.

    Parameters:
        covariate: Covariate time series (one value per period if K is large)
        returns: Return time series
        K_range: Range of K values to test
        w2_range: Range of w2 values to test

    Returns:
        Dictionary with results including optimal parameters
    """
    results = {
        'K_values': list(K_range),
        'w2_values': w2_range,
        'correlations': np.zeros((len(K_range), len(w2_range))),
        'optimal_K': None,
        'optimal_w2': None,
        'max_correlation': -np.inf
    }

    realized_vol = pd.Series(returns ** 2).rolling(window=22).mean().values

    for i, K in enumerate(K_range):
        for j, w2 in enumerate(w2_range):
            try:
                tau = calculate_tau(covariate, m=0, theta=1, w1=1, w2=w2, K=K)

                valid_idx = ~(np.isnan(tau) | np.isnan(realized_vol))
                if np.sum(valid_idx) > 50:
                    corr = np.corrcoef(tau[valid_idx], realized_vol[valid_idx])[0, 1]
                    results['correlations'][i, j] = corr

                    if corr > results['max_correlation']:
                        results['max_correlation'] = corr
                        results['optimal_K'] = K
                        results['optimal_w2'] = w2

            except Exception:
                results['correlations'][i, j] = np.nan

    return results


def plot_weighting_heatmap(analysis_results: dict,
                           figsize: Tuple[int, int] = (12, 8)) -> None:
    """
    Plot a heatmap of the weighting parameter analysis.

    Parameters:
        analysis_results: Results from optimal_weighting_analysis
        figsize: Figure size
    """
    import seaborn as sns

    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(analysis_results['correlations'],
                xticklabels=[f'{w2:.1f}' for w2 in analysis_results['w2_values'][::2]],
                yticklabels=[f'{K}' for K in analysis_results['K_values'][::5]],
                cmap='viridis',
                center=0,
                ax=ax)

    ax.set_xlabel('w2 Parameter')
    ax.set_ylabel('K (Lag Length)')
    ax.set_title('Correlation between tau and Realized Volatility')

    if analysis_results['optimal_K'] and analysis_results['optimal_w2']:
        opt_i = analysis_results['K_values'].index(analysis_results['optimal_K'])
        opt_j = np.argmin(np.abs(analysis_results['w2_values'] - analysis_results['optimal_w2']))
        ax.plot(opt_j, opt_i, 'r*', markersize=15,
                label=f"Optimal: K={analysis_results['optimal_K']}, "
                      f"w2={analysis_results['optimal_w2']:.2f}")
        ax.legend()

    plt.tight_layout()
    plt.show()
