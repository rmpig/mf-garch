"""
Data Validation Functions

This module contains functions for validating data and parameters
used in GARCH-MIDAS models.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any


def validate_data(data: pd.DataFrame,
                 y: str,
                 x: Optional[str] = None,
                 low_freq: str = "date") -> None:
    """
    Validate input data for GARCH-MIDAS estimation
    
    Parameters:
        data: Input DataFrame
        y: Dependent variable name
        x: Covariate name (optional)
        low_freq: Low frequency identifier
    
    Raises:
        ValueError: If data validation fails
    """
    if not isinstance(data, pd.DataFrame):
        raise ValueError("Data must be a pandas DataFrame")
    
    if data.empty:
        raise ValueError("Data cannot be empty")
    
    # Check required columns
    required_cols = ['date', y]
    if x is not None and x != 'date':
        required_cols.append(x)
    if low_freq != 'date':
        required_cols.append(low_freq)
    
    missing_cols = [col for col in required_cols if col not in data.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Check data types
    if not pd.api.types.is_datetime64_any_dtype(data['date']):
        raise ValueError("Date column must be datetime type")
    
    if not pd.api.types.is_numeric_dtype(data[y]):
        raise ValueError(f"Dependent variable '{y}' must be numeric")
    
    if x is not None and x != 'date' and not pd.api.types.is_numeric_dtype(data[x]):
        raise ValueError(f"Covariate '{x}' must be numeric")
    
    # Check for missing values in key variables
    if data[y].isna().sum() > 0:
        raise ValueError(f"Dependent variable '{y}' contains missing values")
    
    if x is not None and x != 'date' and data[x].isna().sum() > 0:
        raise ValueError(f"Covariate '{x}' contains missing values")
    
    # Check for duplicate dates
    if data['date'].duplicated().sum() > 0:
        raise ValueError("Duplicate dates found in data")
    
    # Check for sufficient observations
    if len(data) < 50:
        raise ValueError("Insufficient observations (minimum 50 required)")


def validate_parameters(params: Dict[str, Any],
                       gamma: bool = True,
                       student_t: bool = False) -> None:
    """
    Validate parameter constraints
    
    Parameters:
        params: Parameter dictionary
        gamma: Whether asymmetric GARCH is used
        student_t: Whether Student-t distribution is used
    
    Raises:
        ValueError: If parameter constraints are violated
    """
    # Check required parameters
    required_params = ['alpha', 'beta']
    if gamma:
        required_params.append('gamma')
    if student_t:
        required_params.append('nu')
    
    missing_params = [p for p in required_params if p not in params]
    if missing_params:
        raise ValueError(f"Missing required parameters: {missing_params}")
    
    # Check parameter bounds
    alpha = params['alpha']
    beta = params['beta']
    gamma_val = params.get('gamma', 0.0)
    
    if alpha <= 0 or alpha >= 1:
        raise ValueError("Alpha must be in (0, 1)")
    
    if beta <= 0 or beta >= 1:
        raise ValueError("Beta must be in (0, 1)")
    
    if gamma and (gamma_val < 0 or gamma_val >= 1):
        raise ValueError("Gamma must be in [0, 1)")
    
    # GARCH stationarity condition
    if alpha + beta + gamma_val/2 >= 1:
        raise ValueError("GARCH stationarity condition violated: alpha + beta + gamma/2 >= 1")
    
    # Student-t degrees of freedom
    if student_t:
        nu = params['nu']
        if nu <= 2:
            raise ValueError("Student-t degrees of freedom must be > 2")


def check_data_quality(data: pd.DataFrame,
                      y: str,
                      x: Optional[str] = None) -> Dict[str, Any]:
    """
    Check data quality and return diagnostics
    
    Parameters:
        data: Input DataFrame
        y: Dependent variable name
        x: Covariate name (optional)
    
    Returns:
        Dictionary with data quality metrics
    """
    diagnostics = {}
    
    # Basic statistics
    diagnostics['n_obs'] = len(data)
    diagnostics['date_range'] = (data['date'].min(), data['date'].max())
    
    # Return series diagnostics
    returns = data[y]
    diagnostics['return_stats'] = {
        'mean': returns.mean(),
        'std': returns.std(),
        'skewness': returns.skew(),
        'kurtosis': returns.kurtosis(),
        'min': returns.min(),
        'max': returns.max()
    }
    
    # Check for outliers (> 5 standard deviations)
    outlier_threshold = 5 * returns.std()
    outliers = np.abs(returns - returns.mean()) > outlier_threshold
    diagnostics['n_outliers'] = outliers.sum()
    diagnostics['outlier_pct'] = outliers.mean() * 100
    
    # Covariate diagnostics
    if x is not None and x != 'date':
        covariate = data[x]
        diagnostics['covariate_stats'] = {
            'mean': covariate.mean(),
            'std': covariate.std(),
            'min': covariate.min(),
            'max': covariate.max()
        }
        
        # Correlation with returns
        diagnostics['return_covariate_corr'] = returns.corr(covariate)
    
    # Time series properties
    diagnostics['time_gaps'] = _check_time_gaps(data['date'])
    
    return diagnostics


def _check_time_gaps(dates: pd.Series) -> Dict[str, Any]:
    """Check for gaps in time series"""
    dates_sorted = dates.sort_values()
    gaps = dates_sorted.diff().dropna()
    
    # Most common gap (mode)
    mode_gap = gaps.mode().iloc[0] if len(gaps.mode()) > 0 else None
    
    # Unusual gaps (more than 2x the mode)
    if mode_gap is not None:
        unusual_gaps = gaps[gaps > 2 * mode_gap]
    else:
        unusual_gaps = pd.Series(dtype='timedelta64[ns]')
    
    return {
        'mode_gap': mode_gap,
        'n_unusual_gaps': len(unusual_gaps),
        'max_gap': gaps.max(),
        'min_gap': gaps.min()
    }


def suggest_data_transformations(data: pd.DataFrame,
                               y: str) -> Dict[str, str]:
    """
    Suggest data transformations based on data characteristics
    
    Parameters:
        data: Input DataFrame
        y: Dependent variable name
    
    Returns:
        Dictionary with transformation suggestions
    """
    suggestions = {}
    returns = data[y]
    
    # Check if returns are already scaled
    if returns.std() < 0.1:
        suggestions['scaling'] = "Consider multiplying returns by 100 for numerical stability"
    
    # Check for extreme outliers
    outlier_threshold = 5 * returns.std()
    n_outliers = (np.abs(returns - returns.mean()) > outlier_threshold).sum()
    
    if n_outliers > len(returns) * 0.01:  # More than 1% outliers
        suggestions['outliers'] = f"Consider winsorizing or removing {n_outliers} extreme outliers"
    
    # Check distribution
    if abs(returns.skew()) > 2:
        suggestions['skewness'] = "Returns are highly skewed - consider using Student-t distribution"
    
    if returns.kurtosis() > 10:
        suggestions['kurtosis'] = "Returns show excess kurtosis - consider using Student-t distribution"
    
    return suggestions 