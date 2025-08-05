"""
Weighting Schemes for GARCH-MIDAS Models

This module contains functions for calculating and visualizing
different weighting schemes used in GARCH-MIDAS models.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple
from scipy.special import beta as beta_func


def calculate_phi(w1: float, w2: float, K: int) -> np.ndarray:
    """
    Calculate Beta weighting scheme
    
    The Beta weighting scheme is defined as:
    φ_k = f(k/K; w1, w2) / Σ f(j/K; w1, w2)
    
    where f(x; w1, w2) is the Beta density function.
    
    Parameters:
        w1: First parameter of Beta distribution
        w2: Second parameter of Beta distribution  
        K: Number of lags
        
    Returns:
        Array of weights φ_k for k=1,...,K
    """
    if K <= 0:
        raise ValueError("K must be positive")
    if w1 <= 0 or w2 <= 0:
        raise ValueError("w1 and w2 must be positive")
    
    # Create lag indices
    k = np.arange(1, K + 1)
    
    # Calculate normalized positions
    x = k / K
    
    # Calculate Beta density
    weights = x**(w1 - 1) * (1 - x)**(w2 - 1)
    
    # Normalize to sum to 1
    weights = weights / np.sum(weights)
    
    return weights


def calculate_phi_unrestricted(w1: float, w2: float, K: int) -> np.ndarray:
    """
    Calculate unrestricted Beta weighting scheme
    
    This is the same as calculate_phi but allows w1 to be different from 1.
    
    Parameters:
        w1: First parameter of Beta distribution (unrestricted)
        w2: Second parameter of Beta distribution
        K: Number of lags
        
    Returns:
        Array of weights φ_k for k=1,...,K
    """
    return calculate_phi(w1, w2, K)


def calculate_tau(covariate: np.ndarray, 
                  m: float, 
                  theta: float, 
                  w1: float, 
                  w2: float, 
                  K: int,
                  weighting: str = "beta.restricted") -> np.ndarray:
    """
    Calculate long-term component τ_t
    
    The long-term component is calculated as:
    log(τ_t) = m + θ * Σ φ_k * (X_{t-k} - μ_X)
    
    Parameters:
        covariate: Array of covariate values
        m: Intercept parameter
        theta: Slope parameter
        w1: First Beta parameter
        w2: Second Beta parameter
        K: Number of lags
        weighting: Weighting scheme ("beta.restricted" or "beta.unrestricted")
        
    Returns:
        Array of τ_t values
    """
    n = len(covariate)
    
    if K == 0:
        # No covariate case
        return np.exp(m) * np.ones(n)
    
    if K >= n:
        raise ValueError("K must be smaller than length of covariate")
    
    # Calculate weights
    if weighting == "beta.restricted":
        phi = calculate_phi(1.0, w2, K)  # w1 restricted to 1
    else:
        phi = calculate_phi(w1, w2, K)
    
    # Center the covariate
    covariate_centered = covariate - np.mean(covariate)
    
    # Calculate weighted sum for each time period
    tau = np.zeros(n)
    
    for t in range(K, n):
        # Get lagged values
        lagged_values = covariate_centered[t-K:t][::-1]  # Reverse to get correct order
        
        # Calculate weighted sum
        weighted_sum = np.sum(phi * lagged_values)
        
        # Calculate τ_t
        tau[t] = np.exp(m + theta * weighted_sum)
    
    # For initial periods, use unconditional value
    tau[:K] = np.exp(m)
    
    return tau


def plot_weighting_scheme(w1: float, 
                         w2: float, 
                         K: int,
                         weighting: str = "beta.restricted",
                         figsize: Tuple[int, int] = (10, 6),
                         save_path: Optional[str] = None) -> None:
    """
    Plot the weighting scheme
    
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
    
    # Plot weights
    lags = np.arange(1, K + 1)
    ax.bar(lags, weights, alpha=0.7, edgecolor='black', linewidth=0.5)
    
    # Formatting
    ax.set_xlabel('Lag (k)')
    ax.set_ylabel('Weight (φ_k)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    # Add weight values as text on bars for small K
    if K <= 20:
        for i, (lag, weight) in enumerate(zip(lags, weights)):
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
    Compare different weighting schemes
    
    Parameters:
        w2_values: List of w2 values to compare
        K: Number of lags
        figsize: Figure size
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for i, w2 in enumerate(w2_values[:4]):  # Limit to 4 plots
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
    Analyze optimal weighting parameters
    
    This function performs a grid search over K and w2 values
    to find the combination that maximizes the correlation between
    the long-term component and realized volatility.
    
    Parameters:
        covariate: Covariate time series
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
    
    # Calculate realized volatility (rolling window)
    realized_vol = pd.Series(returns**2).rolling(window=22).mean().values
    
    for i, K in enumerate(K_range):
        for j, w2 in enumerate(w2_range):
            try:
                # Calculate tau with current parameters
                tau = calculate_tau(covariate, m=0, theta=1, w1=1, w2=w2, K=K)
                
                # Calculate correlation with realized volatility
                valid_idx = ~(np.isnan(tau) | np.isnan(realized_vol))
                if np.sum(valid_idx) > 50:  # Need sufficient observations
                    corr = np.corrcoef(tau[valid_idx], realized_vol[valid_idx])[0, 1]
                    results['correlations'][i, j] = corr
                    
                    # Update optimal parameters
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
    Plot heatmap of weighting parameter analysis
    
    Parameters:
        analysis_results: Results from optimal_weighting_analysis
        figsize: Figure size
    """
    import seaborn as sns
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    sns.heatmap(analysis_results['correlations'], 
                xticklabels=[f'{w2:.1f}' for w2 in analysis_results['w2_values'][::2]],
                yticklabels=[f'{K}' for K in analysis_results['K_values'][::5]],
                cmap='viridis', 
                center=0,
                ax=ax)
    
    ax.set_xlabel('w2 Parameter')
    ax.set_ylabel('K (Lag Length)')
    ax.set_title('Correlation between τ and Realized Volatility')
    
    # Mark optimal point
    if analysis_results['optimal_K'] and analysis_results['optimal_w2']:
        opt_i = analysis_results['K_values'].index(analysis_results['optimal_K'])
        opt_j = np.argmin(np.abs(analysis_results['w2_values'] - analysis_results['optimal_w2']))
        ax.plot(opt_j, opt_i, 'r*', markersize=15, 
                label=f"Optimal: K={analysis_results['optimal_K']}, w2={analysis_results['optimal_w2']:.2f}")
        ax.legend()
    
    plt.tight_layout()
    plt.show() 