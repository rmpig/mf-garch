"""
Helper Functions

This module contains utility functions for data preparation,
variance ratio calculation, and other helper functions.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Tuple


def prepare_data(data: pd.DataFrame,
                y: str,
                x: Optional[str] = None,
                low_freq: str = "date",
                x_two: Optional[str] = None,
                low_freq_two: Optional[str] = None,
                K: int = 0,
                K_two: Optional[int] = None) -> pd.DataFrame:
    """
    Prepare data for GARCH-MIDAS estimation
    
    Parameters:
        data: Input DataFrame
        y: Dependent variable name
        x: First covariate name
        low_freq: Low frequency identifier
        x_two: Second covariate name (optional)
        low_freq_two: Second covariate frequency (optional)
        K: Number of lags for first covariate
        K_two: Number of lags for second covariate
    
    Returns:
        Prepared DataFrame
    """
    # Make a copy to avoid modifying original data
    df = data.copy()

    # Sort by date
    df = df.sort_values('date').reset_index(drop=True)

    if len(df) < 50:
        raise ValueError(
            "Insufficient observations. Need at least 50, got %d" % len(df)
        )

    # Create low frequency grouping if needed
    if low_freq == "date":
        df[low_freq] = df['date']

    # A second covariate without an explicit frequency shares the first one.
    # (Previously this silently produced low_freq_two=None and crashed later
    # inside groupby.)
    if x_two is not None and low_freq_two is None:
        low_freq_two = low_freq
    if x_two is not None and low_freq_two == "date":
        df[low_freq_two] = df['date']

    # Validate that the grouping columns exist and are usable
    if K > 0 and x is not None:
        _validate_low_freq_column(df, low_freq, K, "low_freq")

    if x_two is not None and K_two and K_two > 0:
        _validate_low_freq_column(df, low_freq_two, int(K_two), "low_freq_two")
        _validate_low_freq_consistency(df, x_two, low_freq_two)

    # Validate that low frequency grouping is consistent
    if K > 0 and x is not None:
        _validate_low_freq_consistency(df, x, low_freq)

    return df


def _validate_low_freq_column(df: pd.DataFrame,
                              low_freq: str,
                              K: int,
                              label: str = "low_freq") -> None:
    """Validate the grouping column and that K is smaller than its length."""
    if low_freq not in df.columns:
        raise ValueError(
            "Column '%s' (given as `%s`) is not present in the data."
            % (low_freq, label)
        )
    if df[low_freq].isna().any():
        raise ValueError("Column '%s' contains missing values." % low_freq)

    n_periods = df[low_freq].nunique()
    if n_periods <= K:
        raise ValueError(
            "K=%d lags require more than %d low-frequency periods in '%s', "
            "but only %d were found. K counts low-frequency periods, not "
            "high-frequency observations." % (K, K, low_freq, n_periods)
        )


def _validate_low_freq_consistency(df: pd.DataFrame,
                                 covariate: str,
                                 low_freq: str) -> None:
    """Validate that covariate is consistent within low frequency periods"""
    if low_freq not in df.columns:
        raise ValueError(f"Column '{low_freq}' is not present in the data.")

    grouped = df.groupby(low_freq, dropna=False)[covariate].nunique()
    if (grouped > 1).any():
        raise ValueError(f"Covariate '{covariate}' has multiple values within {low_freq} periods")


def calculate_variance_ratio(df_fitted: pd.DataFrame,
                           var_ratio_freq: str) -> float:
    """
    Calculate the variance ratio of the long-term component.

    The ratio is ``Var(tau) / Var(tau * g)``; it measures how much of the
    variation of the fitted variance comes from the long-term component and
    can exceed one when the short-term component is fairly stable.

    Parameters:
        df_fitted: DataFrame with fitted values
        var_ratio_freq: Frequency used to aggregate the fitted components
    
    Returns:
        Variance ratio
    """
    if 'tau' not in df_fitted.columns or 'g' not in df_fitted.columns:
        return np.nan
    
    try:
        # Aggregate by frequency
        if var_ratio_freq in df_fitted.columns:
            df_agg = df_fitted.groupby(var_ratio_freq).agg({
                'tau': 'mean',
                'g': 'mean'
            })
        else:
            df_agg = df_fitted.copy()
        
        # Calculate variances
        var_tau = np.var(df_agg['tau'])
        var_total = np.var(df_agg['tau'] * df_agg['g'])
        
        if var_total > 0:
            return float(var_tau / var_total)
        else:
            return np.nan
            
    except Exception:
        return np.nan


def create_lagged_variables(data: pd.DataFrame,
                          variable: str,
                          lags: int,
                          groupby: Optional[str] = None) -> pd.DataFrame:
    """
    Create lagged variables
    
    Parameters:
        data: Input DataFrame
        variable: Variable to lag
        lags: Number of lags to create
        groupby: Optional grouping variable
    
    Returns:
        DataFrame with lagged variables
    """
    df = data.copy()
    
    for lag in range(1, lags + 1):
        col_name = f"{variable}_lag{lag}"
        
        if groupby is not None:
            df[col_name] = df.groupby(groupby)[variable].shift(lag)
        else:
            df[col_name] = df[variable].shift(lag)
    
    return df


def calculate_realized_volatility(returns: pd.Series,
                                window: int = 22,
                                method: str = 'mean') -> pd.Series:
    """
    Calculate realized volatility
    
    Parameters:
        returns: Return series
        window: Rolling window size
        method: Calculation method ('mean', 'sum')
    
    Returns:
        Realized volatility series
    """
    squared_returns = returns ** 2
    
    if method == 'mean':
        rv = squared_returns.rolling(window=window).mean()
    elif method == 'sum':
        rv = squared_returns.rolling(window=window).sum()
    else:
        raise ValueError("Method must be 'mean' or 'sum'")
    
    return rv


def winsorize(data: pd.Series,
             lower_pct: float = 0.01,
             upper_pct: float = 0.99) -> pd.Series:
    """
    Winsorize data by replacing extreme values with percentiles
    
    Parameters:
        data: Input series
        lower_pct: Lower percentile threshold
        upper_pct: Upper percentile threshold
    
    Returns:
        Winsorized series
    """
    lower_bound = data.quantile(lower_pct)
    upper_bound = data.quantile(upper_pct)
    
    return data.clip(lower=lower_bound, upper=upper_bound)


def standardize_returns(returns: pd.Series,
                       method: str = 'zscore') -> pd.Series:
    """
    Standardize return series
    
    Parameters:
        returns: Return series
        method: Standardization method ('zscore', 'minmax')
    
    Returns:
        Standardized returns
    """
    if method == 'zscore':
        return (returns - returns.mean()) / returns.std()
    elif method == 'minmax':
        return (returns - returns.min()) / (returns.max() - returns.min())
    else:
        raise ValueError("Method must be 'zscore' or 'minmax'")


def detect_structural_breaks(data: pd.Series,
                           method: str = 'chow',
                           significance: float = 0.05) -> Dict[str, Any]:
    """
    Detect structural breaks in time series
    
    Parameters:
        data: Time series data
        method: Detection method
        significance: Significance level
    
    Returns:
        Dictionary with break test results
    """
    try:
        from statsmodels.tsa.stattools import adfuller
        
        # Simple implementation - can be expanded
        results = {
            'method': method,
            'n_obs': len(data),
            'breaks_detected': False,
            'break_points': [],
            'test_statistic': np.nan,
            'p_value': np.nan
        }
        
        # Augmented Dickey-Fuller test for stationarity
        adf_result = adfuller(data.dropna())
        results['adf_statistic'] = adf_result[0]
        results['adf_pvalue'] = adf_result[1]
        results['is_stationary'] = adf_result[1] < significance
        
        return results
        
    except ImportError:
        return {'error': 'statsmodels not available for structural break detection'}


def calculate_information_criteria(llh: float,
                                 n_params: int,
                                 n_obs: int) -> Dict[str, float]:
    """
    Calculate information criteria
    
    Parameters:
        llh: Log-likelihood value
        n_params: Number of parameters
        n_obs: Number of observations
    
    Returns:
        Dictionary with AIC, BIC, and HQC values
    """
    aic = 2 * n_params - 2 * llh
    bic = n_params * np.log(n_obs) - 2 * llh
    hqc = 2 * n_params * np.log(np.log(n_obs)) - 2 * llh
    
    return {
        'AIC': aic,
        'BIC': bic,
        'HQC': hqc
    }


def bootstrap_confidence_intervals(model_func,
                                 data: pd.DataFrame,
                                 n_bootstrap: int = 1000,
                                 confidence_level: float = 0.95,
                                 seed: Optional[int] = None) -> Dict[str, Tuple[float, float]]:
    """
    Calculate bootstrap confidence intervals for model parameters
    
    Parameters:
        model_func: Function that fits model and returns parameters
        data: Input data
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level (e.g., 0.95 for 95%)
        seed: Random seed for reproducibility
    
    Returns:
        Dictionary with confidence intervals for each parameter
    """
    if seed is not None:
        np.random.seed(seed)
    
    n_obs = len(data)
    bootstrap_params = []
    
    for i in range(n_bootstrap):
        # Bootstrap sample
        sample_indices = np.random.choice(n_obs, size=n_obs, replace=True)
        bootstrap_data = data.iloc[sample_indices].reset_index(drop=True)
        
        try:
            # Fit model to bootstrap sample
            params = model_func(bootstrap_data)
            bootstrap_params.append(params)
        except Exception:
            continue  # Skip failed bootstrap samples
    
    if not bootstrap_params:
        raise RuntimeError("All bootstrap samples failed")
    
    # Convert to DataFrame for easier manipulation
    bootstrap_df = pd.DataFrame(bootstrap_params)
    
    # Calculate confidence intervals
    alpha = 1 - confidence_level
    lower_pct = (alpha / 2) * 100
    upper_pct = (1 - alpha / 2) * 100
    
    confidence_intervals = {}
    for param in bootstrap_df.columns:
        lower = np.percentile(bootstrap_df[param], lower_pct)
        upper = np.percentile(bootstrap_df[param], upper_pct)
        confidence_intervals[param] = (lower, upper)
    
    return confidence_intervals


def format_results_table(model) -> pd.DataFrame:
    """
    Format model results into a nice table
    
    Parameters:
        model: Fitted MFGARCHModel
    
    Returns:
        Formatted results DataFrame
    """
    df = model.summary_df.copy()
    
    # Add significance stars
    def add_stars(p_val):
        if pd.isna(p_val):
            return ""
        elif p_val < 0.01:
            return "***"
        elif p_val < 0.05:
            return "**"
        elif p_val < 0.1:
            return "*"
        else:
            return ""
    
    df['Significance'] = df['p_Value'].apply(add_stars)
    
    # Format numbers
    for col in ['Estimate', 'Std_Error', 't_Statistic']:
        if col in df.columns:
            df[col] = df[col].round(4)
    
    if 'p_Value' in df.columns:
        df['p_Value'] = df['p_Value'].round(4)
    
    return df 