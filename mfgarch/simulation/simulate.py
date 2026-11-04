"""
Simulation Functions for GARCH-MIDAS Models

This module contains functions for simulating GARCH-MIDAS processes
and related volatility models.

The returned DataFrames are ready to be passed to `fit_mfgarch`:

    sim = simulate_mfgarch(2000, K=8, low_freq=5)
    fit_mfgarch(sim, y="return", x="covariate",
                K=8, low_freq="period_start")

The simulated components are stored as ``tau_true`` and ``g_true`` so that
they cannot be confused with the fitted columns ``tau`` and ``g`` (and do not
trip the reserved-column check of the estimator).
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Tuple
from scipy.stats import t as t_dist

from ..utils.weighting import calculate_phi, calculate_tau

#: First simulated business day
_START_DATE = "2000-01-03"


def _business_dates(n_obs: int) -> pd.DatetimeIndex:
    """Business-day index used as the high-frequency time axis."""
    return pd.bdate_range(start=_START_DATE, periods=n_obs)


def _period_start(dates: pd.DatetimeIndex, low_freq: int) -> np.ndarray:
    """Date of the first observation of each low-frequency period."""
    n_obs = len(dates)
    n_periods = int(np.ceil(n_obs / low_freq))
    first_idx = np.minimum(np.arange(n_periods) * low_freq, n_obs - 1)
    return dates[first_idx].values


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
        K: Number of lags in the MIDAS component (low-frequency periods)
        psi: AR(1) parameter for the covariate process
        sigma_psi: Standard deviation of the covariate innovations
        low_freq: Number of days per low-frequency period
        student_t: Degrees of freedom for Student-t innovations (None = normal)
        seed: Random seed for reproducibility

    Returns:
        DataFrame with columns date, return, covariate, period_start,
        tau_true and g_true
    """
    if seed is not None:
        np.random.seed(seed)

    if low_freq < 1:
        raise ValueError("low_freq must be at least 1 day.")
    if K < 0:
        raise ValueError("K must be non-negative.")

    # Extend the sample for burn-in
    burn_in = low_freq * max(K, 1) * 3
    n_total = n_days + burn_in

    if n_total % low_freq != 0:
        n_total = n_total + (low_freq - n_total % low_freq)

    # Generate covariate process (AR(1) on the low-frequency grid)
    n_low_freq = n_total // low_freq
    x = np.zeros(n_low_freq)
    x_innov = np.random.normal(0, sigma_psi, n_low_freq)

    for i in range(1, n_low_freq):
        x[i] = psi * x[i - 1] + x_innov[i]

    # Long-term component on the low-frequency grid
    if K > 0:
        tau_low_freq = calculate_tau(
            covariate=x,
            m=m,
            theta=theta,
            w1=w1,
            w2=w2,
            K=K,
            weighting="beta.restricted" if w1 == 1.0 else "beta.unrestricted",
        )
    else:
        tau_low_freq = np.full(n_low_freq, np.exp(m))

    # Replicate to the daily frequency
    tau = np.repeat(tau_low_freq, low_freq)[:n_total]

    # Generate the GARCH component and the returns
    g, returns = _simulate_garch_component(
        n_obs=n_total,
        mu=mu,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        tau=tau,
        student_t=student_t,
    )

    dates = _business_dates(n_total)
    covariate_daily = np.repeat(x, low_freq)[:n_total]

    result = pd.DataFrame({
        'date': dates,
        'return': returns,
        'covariate': covariate_daily,
        'period_start': np.repeat(_period_start(dates, low_freq), low_freq)[:n_total],
        'tau_true': tau,
        'g_true': g,
    })

    # Remove the burn-in period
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
        K: Number of lags in the MIDAS component (low-frequency periods)
        low_freq: Number of days per low-frequency period
        rvol: If True, use the square root of realized variance
        seed: Random seed for reproducibility

    Returns:
        DataFrame with columns date, return, covariate, period_start,
        tau_true and g_true
    """
    if seed is not None:
        np.random.seed(seed)

    burn_in = low_freq * max(K, 1) * 10
    n_total = n_days + burn_in

    returns = np.zeros(n_total)
    g = np.zeros(n_total)
    tau = np.ones(n_total)
    rv = np.zeros(n_total)

    persistence = alpha + beta + gamma / 2.0
    omega = 1.0 - persistence
    if omega <= 0:
        raise ValueError("alpha + beta + gamma/2 must be smaller than one.")
    g[0] = 1.0

    weights = calculate_phi(w1, w2, K)

    for t in range(n_total):
        z = np.random.normal(0, 1)
        returns[t] = mu + np.sqrt(tau[t] * g[t]) * z
        rv[t] = returns[t] ** 2

        if t < n_total - 1:
            std_return = returns[t] / np.sqrt(tau[t])

            if gamma > 0 and std_return < 0:
                g[t + 1] = omega + alpha * std_return ** 2 + gamma * std_return ** 2 + beta * g[t]
            else:
                g[t + 1] = omega + alpha * std_return ** 2 + beta * g[t]

            g[t + 1] = max(g[t + 1], 1e-8)

        # Update the MIDAS component at the end of each period
        if t >= K * low_freq and (t + 1) % low_freq == 0:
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

                for j in range(min(low_freq, n_total - t - 1)):
                    tau[t + 1 + j] = new_tau

    dates = _business_dates(n_total)

    result = pd.DataFrame({
        'date': dates,
        'return': returns,
        'covariate': rv,
        'period_start': np.repeat(_period_start(dates, low_freq), low_freq)[:n_total],
        'tau_true': tau,
        'g_true': g,
    })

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
    Simulate the GARCH component and the returns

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
    persistence = alpha + beta + gamma / 2.0
    omega = 1.0 - persistence
    if omega <= 0:
        raise ValueError("alpha + beta + gamma/2 must be smaller than one.")

    g = np.zeros(n_obs)
    returns = np.zeros(n_obs)
    g[0] = 1.0

    for t in range(n_obs):
        if student_t is not None:
            z = t_dist.rvs(df=student_t) / np.sqrt(student_t / (student_t - 2))
        else:
            z = np.random.normal(0, 1)

        returns[t] = mu + np.sqrt(tau[t] * g[t]) * z

        if t < n_obs - 1:
            std_return = returns[t] / np.sqrt(tau[t])

            if gamma > 0 and std_return < 0:
                g[t + 1] = omega + alpha * std_return ** 2 + gamma * std_return ** 2 + beta * g[t]
            else:
                g[t + 1] = omega + alpha * std_return ** 2 + beta * g[t]

            g[t + 1] = max(g[t + 1], 1e-8)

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
        DataFrame with columns date, return and g_true
    """
    if seed is not None:
        np.random.seed(seed)

    tau = np.ones(n_obs)  # No long-term component
    g, returns = _simulate_garch_component(n_obs, mu, alpha, beta, gamma, tau, student_t)

    return pd.DataFrame({
        'date': _business_dates(n_obs),
        'return': returns,
        'g_true': g,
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
        component1_params: Parameters for the first MIDAS component
        component2_params: Parameters for the second MIDAS component
        garch_params: GARCH parameters
        seed: Random seed

    Returns:
        DataFrame with simulated data
    """
    if seed is not None:
        np.random.seed(seed)

    mu = garch_params.get('mu', 0.0)
    alpha = garch_params.get('alpha', 0.06)
    beta = garch_params.get('beta', 0.92)
    gamma = garch_params.get('gamma', 0.0)

    component1_params = dict(component1_params)
    for key in ("mu", "alpha", "beta", "gamma", "seed"):
        component1_params.pop(key, None)

    result1 = simulate_mfgarch(
        n_days=n_days,
        mu=0.0,  # mu is added below
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        **component1_params,
        seed=seed,
    )

    np.random.seed(seed + 1 if seed is not None else None)

    low_freq_two = component2_params.get('low_freq', 1)
    n_low_freq2 = n_days // low_freq_two
    x2 = np.zeros(n_low_freq2)
    psi2 = component2_params.get('psi', 0.95)
    sigma2 = component2_params.get('sigma_psi', 0.1)

    for i in range(1, n_low_freq2):
        x2[i] = psi2 * x2[i - 1] + np.random.normal(0, sigma2)

    tau2_low_freq = calculate_tau(
        covariate=x2,
        m=0.0,  # No intercept for the second component
        theta=component2_params['theta'],
        w1=component2_params.get('w1', 1.0),
        w2=component2_params['w2'],
        K=component2_params['K'],
    )

    tau2_daily = np.repeat(tau2_low_freq, low_freq_two)[:n_days]
    if len(tau2_daily) < n_days:  # the last block may be cut short
        tau2_daily = np.concatenate([
            tau2_daily,
            np.full(n_days - len(tau2_daily), tau2_daily[-1]),
        ])
    combined_tau = result1['tau_true'].values * tau2_daily

    g, returns = _simulate_garch_component(
        n_obs=n_days,
        mu=mu,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        tau=combined_tau,
    )

    result = result1.copy()
    result['return'] = returns
    result['tau_true'] = combined_tau
    result['g_true'] = g
    result['tau_component2'] = tau2_daily
    covariate2 = np.repeat(x2, low_freq_two)[:n_days]
    if len(covariate2) < n_days:
        covariate2 = np.concatenate([
            covariate2,
            np.full(n_days - len(covariate2), covariate2[-1]),
        ])
    result['covariate2'] = covariate2
    result['period_start_two'] = np.repeat(
        _period_start(pd.DatetimeIndex(result['date']), low_freq_two),
        low_freq_two,
    )[:n_days]

    return result


def monte_carlo_study(n_simulations: int,
                      n_obs: int,
                      true_params: Dict[str, float],
                      estimation_func,
                      seed: Optional[int] = None) -> pd.DataFrame:
    """
    Conduct a Monte Carlo study

    Parameters:
        n_simulations: Number of Monte Carlo replications
        n_obs: Number of observations per simulation
        true_params: True parameter values
        estimation_func: Function that takes a DataFrame and returns a dict
        seed: Random seed

    Returns:
        DataFrame with Monte Carlo results
    """
    results = []

    for i in range(n_simulations):
        sim_seed = seed + i if seed is not None else None

        try:
            data = simulate_mfgarch(n_days=n_obs, seed=sim_seed, **true_params)
            estimated_params = estimation_func(data)

            result_row = {'simulation': i}
            result_row.update(estimated_params)
            results.append(result_row)

        except Exception as exc:  # pragma: no cover - defensive
            warnings_message = "Simulation %d failed: %s" % (i, exc)
            import warnings
            warnings.warn(warnings_message)
            continue

    if not results:
        raise RuntimeError("All simulations failed")

    return pd.DataFrame(results)
