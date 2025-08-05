"""
Simulation Functions for GARCH-MIDAS Models

This module contains functions for simulating GARCH-MIDAS processes
and related volatility models.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Tuple
from scipy.stats import t as t_dist, norm

from ..utils.weighting import calculate_phi, calculate_tau


def simulate_mfgarch(n_days: int,
                    mu: float = 0.0,
                    alpha: float = 0.06,
                    beta: float = 0.92,
                    gamma: float = 0.0,
                    m: float = 0.0,
                    theta: float = 0.1,
                    w1: float = 1.0,
                    w2: float = 3.0,
                    K: int = 12,
                    psi: float = 0.98,
                    sigma_psi: float = 0.1,
                    low_freq: int = 1,
                    student_t: Optional[float] = None,
                    seed: Optional[int] = None) -> pd.DataFrame:
    """
    Simulate a GARCH-MIDAS model
    
    This function simulates a multiplicative GARCH-MIDAS process where
    the conditional variance is decomposed into short-term (GARCH) and
    long-term (MIDAS) components.
    
    Parameters:
        n_days: Number of days to simulate
        mu: Mean return parameter
        alpha: GARCH alpha parameter
        beta: GARCH beta parameter  
        gamma: GJR-GARCH asymmetry parameter
        m: MIDAS intercept parameter
        theta: MIDAS slope parameter
        w1: First Beta weighting parameter
        w2: Second Beta weighting parameter
        K: Number of lags in MIDAS component
        psi: AR(1) parameter for covariate process
        sigma_psi: Standard deviation of covariate innovations
        low_freq: Number of days per low-frequency period
        student_t: Degrees of freedom for Student-t innovations (None for normal)
        seed: Random seed for reproducibility
    
    Returns:
        DataFrame with simulated data
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Extend sample for burn-in
    n_total = n_days + low_freq * K * 3
    
    if n_total % low_freq != 0:
        n_total = n_total + (low_freq - n_total % low_freq)
    
    # Generate covariate process (AR(1))
    n_low_freq = n_total // low_freq
    x = np.zeros(n_low_freq)
    x_innov = np.random.normal(0, sigma_psi, n_low_freq)
    
    for i in range(1, n_low_freq):
        x[i] = psi * x[i-1] + x_innov[i]
    
    # Calculate long-term component
    tau_low_freq = calculate_tau(
        covariate=x,
        m=m,
        theta=theta,
        w1=w1,
        w2=w2,
        K=K,
        weighting="beta.restricted" if w1 == 1.0 else "beta.unrestricted"
    )
    
    # Replicate to daily frequency
    tau = np.repeat(tau_low_freq, low_freq)[:n_total]
    
    # Generate GARCH component and returns
    g, returns = _simulate_garch_component(
        n_obs=n_total,
        mu=mu,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        tau=tau,
        student_t=student_t
    )
    
    # Create result DataFrame
    covariate_daily = np.repeat(x, low_freq)[:n_total]
    low_freq_daily = np.repeat(range(n_low_freq), low_freq)[:n_total]
    
    result = pd.DataFrame({
        'date': range(n_total),
        'return': returns,
        'covariate': covariate_daily,
        'low_freq': low_freq_daily,
        'tau': tau,
        'g': g,
        'fitted_var': tau * g
    })
    
    # Remove burn-in period
    burn_in = low_freq * K * 3
    result = result.iloc[burn_in:burn_in + n_days].reset_index(drop=True)
    
    return result


def simulate_mfgarch_rv_dependent(n_days: int,
                                 mu: float = 0.0,
                                 alpha: float = 0.06,
                                 beta: float = 0.92,
                                 gamma: float = 0.0,
                                 m: float = 0.0,
                                 theta: float = 0.1,
                                 w1: float = 1.0,
                                 w2: float = 3.0,
                                 K: int = 3,
                                 low_freq: int = 22,
                                 rvol: bool = False,
                                 seed: Optional[int] = None) -> pd.DataFrame:
    """
    Simulate GARCH-MIDAS with realized volatility as covariate
    
    This function simulates a GARCH-MIDAS model where the long-term component
    depends on lagged realized volatility measures.
    
    Parameters:
        n_days: Number of days to simulate
        mu: Mean return parameter
        alpha: GARCH alpha parameter
        beta: GARCH beta parameter
        gamma: GJR-GARCH asymmetry parameter
        m: MIDAS intercept parameter
        theta: MIDAS slope parameter
        w1: First Beta weighting parameter
        w2: Second Beta weighting parameter
        K: Number of lags in MIDAS component
        low_freq: Number of days per low-frequency period
        rvol: If True, use square root of realized variance
        seed: Random seed for reproducibility
    
    Returns:
        DataFrame with simulated data
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Extend sample for burn-in
    n_total = n_days + low_freq * K * 10
    
    # Initialize arrays
    returns = np.zeros(n_total)
    g = np.zeros(n_total)
    tau = np.ones(n_total)
    rv = np.zeros(n_total)
    
    # GARCH parameters
    omega = 1 - alpha - beta - gamma/2
    g[0] = omega / (1 - alpha - beta - gamma/2)
    
    # Calculate Beta weights
    weights = calculate_phi(w1, w2, K)
    
    # Simulation loop
    for t in range(n_total):
        # Generate innovation
        z = np.random.normal(0, 1)
        
        # Generate return
        returns[t] = mu + np.sqrt(tau[t] * g[t]) * z
        
        # Calculate realized variance (simplified as squared return)
        rv[t] = returns[t]**2
        
        # Update GARCH component
        if t < n_total - 1:
            std_return = returns[t] / np.sqrt(tau[t])
            
            if gamma > 0 and std_return < 0:
                g[t+1] = omega + alpha * std_return**2 + gamma * std_return**2 + beta * g[t]
            else:
                g[t+1] = omega + alpha * std_return**2 + beta * g[t]
            
            g[t+1] = max(g[t+1], 1e-8)  # Ensure positive variance
        
        # Update long-term component
        if t >= K * low_freq and (t + 1) % low_freq == 0:
            # Calculate MIDAS component every low_freq periods
            rv_lags = []
            for k in range(K):
                start_idx = max(0, t - (k + 1) * low_freq)
                end_idx = max(0, t - k * low_freq)
                if end_idx > start_idx:
                    if rvol:
                        rv_period = np.sqrt(np.mean(rv[start_idx:end_idx]))
                    else:
                        rv_period = np.mean(rv[start_idx:end_idx])
                    rv_lags.append(rv_period)
            
            if len(rv_lags) == K:
                rv_lags = np.array(rv_lags)
                rv_centered = rv_lags - np.mean(rv_lags)
                weighted_sum = np.sum(weights * rv_centered)
                new_tau = np.exp(m + theta * weighted_sum)
                
                # Update tau for next low_freq periods
                for j in range(min(low_freq, n_total - t - 1)):
                    tau[t + 1 + j] = new_tau
    
    # Create result DataFrame
    low_freq_periods = np.repeat(range(n_total // low_freq + 1), low_freq)[:n_total]
    
    result = pd.DataFrame({
        'date': range(n_total),
        'return': returns,
        'low_freq': low_freq_periods,
        'tau': tau,
        'g': g,
        'covariate': rv,  # Use RV as covariate
        'fitted_var': tau * g
    })
    
    # Remove burn-in period
    burn_in = low_freq * K * 10
    result = result.iloc[burn_in:burn_in + n_days].reset_index(drop=True)
    
    return result


def _simulate_garch_component(n_obs: int,
                             mu: float,
                             alpha: float,
                             beta: float,
                             gamma: float,
                             tau: np.ndarray,
                             student_t: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate GARCH component and returns
    
    Parameters:
        n_obs: Number of observations
        mu: Mean parameter
        alpha: GARCH alpha parameter
        beta: GARCH beta parameter
        gamma: GJR-GARCH gamma parameter
        tau: Long-term component
        student_t: Degrees of freedom for Student-t (None for normal)
    
    Returns:
        Tuple of (g, returns) arrays
    """
    # Initialize
    g = np.zeros(n_obs)
    returns = np.zeros(n_obs)
    
    # GARCH parameters
    omega = 1 - alpha - beta - gamma/2
    g[0] = omega / (1 - alpha - beta - gamma/2)
    
    for t in range(n_obs):
        # Generate innovation
        if student_t is not None:
            z = t_dist.rvs(df=student_t) / np.sqrt(student_t / (student_t - 2))
        else:
            z = np.random.normal(0, 1)
        
        # Generate return
        returns[t] = mu + np.sqrt(tau[t] * g[t]) * z
        
        # Update GARCH component
        if t < n_obs - 1:
            # Standardized return for GARCH updating
            std_return = returns[t] / np.sqrt(tau[t])
            
            if gamma > 0 and std_return < 0:
                g[t+1] = omega + alpha * std_return**2 + gamma * std_return**2 + beta * g[t]
            else:
                g[t+1] = omega + alpha * std_return**2 + beta * g[t]
            
            # Ensure positive variance
            g[t+1] = max(g[t+1], 1e-8)
    
    return g, returns


def simulate_simple_garch(n_obs: int,
                         mu: float = 0.0,
                         alpha: float = 0.05,
                         beta: float = 0.90,
                         gamma: float = 0.05,
                         student_t: Optional[float] = None,
                         seed: Optional[int] = None) -> pd.DataFrame:
    """
    Simulate a simple GARCH process
    
    Parameters:
        n_obs: Number of observations
        mu: Mean parameter
        alpha: GARCH alpha parameter
        beta: GARCH beta parameter
        gamma: GJR-GARCH gamma parameter
        student_t: Degrees of freedom for Student-t (None for normal)
        seed: Random seed
    
    Returns:
        DataFrame with simulated GARCH data
    """
    if seed is not None:
        np.random.seed(seed)
    
    tau = np.ones(n_obs)  # No long-term component
    g, returns = _simulate_garch_component(n_obs, mu, alpha, beta, gamma, tau, student_t)
    
    return pd.DataFrame({
        'date': range(n_obs),
        'return': returns,
        'g': g,
        'fitted_var': g
    })


def simulate_two_component_model(n_days: int,
                               component1_params: Dict[str, Any],
                               component2_params: Dict[str, Any],
                               garch_params: Dict[str, Any],
                               seed: Optional[int] = None) -> pd.DataFrame:
    """
    Simulate GARCH-MIDAS with two covariates
    
    Parameters:
        n_days: Number of days to simulate
        component1_params: Parameters for first MIDAS component
        component2_params: Parameters for second MIDAS component  
        garch_params: GARCH parameters
        seed: Random seed
    
    Returns:
        DataFrame with simulated data
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Extract parameters
    mu = garch_params.get('mu', 0.0)
    alpha = garch_params.get('alpha', 0.06)
    beta = garch_params.get('beta', 0.92)
    gamma = garch_params.get('gamma', 0.0)
    
    # Simulate first component
    result1 = simulate_mfgarch(
        n_days=n_days,
        mu=0,  # Will add mu later
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        **component1_params,
        seed=seed
    )
    
    # Simulate second component (independent covariate)
    np.random.seed(seed + 1 if seed is not None else None)
    
    # Generate second covariate
    n_low_freq2 = n_days // component2_params.get('low_freq', 1)
    x2 = np.zeros(n_low_freq2)
    psi2 = component2_params.get('psi', 0.95)
    sigma2 = component2_params.get('sigma_psi', 0.1)
    
    for i in range(1, n_low_freq2):
        x2[i] = psi2 * x2[i-1] + np.random.normal(0, sigma2)
    
    # Calculate second tau component
    tau2_low_freq = calculate_tau(
        covariate=x2,
        m=0,  # No intercept for second component
        theta=component2_params['theta'],
        w1=component2_params.get('w1', 1.0),
        w2=component2_params['w2'],
        K=component2_params['K']
    )
    
    # Combine components
    tau2_daily = np.repeat(tau2_low_freq, component2_params.get('low_freq', 1))[:n_days]
    combined_tau = result1['tau'].values * tau2_daily
    
    # Generate final returns with combined tau
    g, returns = _simulate_garch_component(
        n_obs=n_days,
        mu=mu,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        tau=combined_tau
    )
    
    # Create result DataFrame
    result = result1.copy()
    result['return'] = returns
    result['tau'] = combined_tau
    result['g'] = g
    result['tau_component2'] = tau2_daily
    result['covariate2'] = np.repeat(x2, component2_params.get('low_freq', 1))[:n_days]
    
    return result


def monte_carlo_study(n_simulations: int,
                     n_obs: int,
                     true_params: Dict[str, float],
                     estimation_func,
                     seed: Optional[int] = None) -> pd.DataFrame:
    """
    Conduct Monte Carlo study
    
    Parameters:
        n_simulations: Number of Monte Carlo replications
        n_obs: Number of observations per simulation
        true_params: True parameter values
        estimation_func: Function to estimate model
        seed: Random seed
    
    Returns:
        DataFrame with Monte Carlo results
    """
    results = []
    
    for i in range(n_simulations):
        sim_seed = seed + i if seed is not None else None
        
        try:
            # Simulate data
            data = simulate_mfgarch(n_days=n_obs, seed=sim_seed, **true_params)
            
            # Estimate model
            estimated_params = estimation_func(data)
            
            # Store results
            result_row = {'simulation': i}
            result_row.update(estimated_params)
            results.append(result_row)
            
        except Exception as e:
            print(f"Simulation {i} failed: {str(e)}")
            continue
    
    if not results:
        raise RuntimeError("All simulations failed")
    
    return pd.DataFrame(results) 