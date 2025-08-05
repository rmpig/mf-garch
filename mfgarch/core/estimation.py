"""
GARCH-MIDAS Estimation Module

This module contains the main estimation function for GARCH-MIDAS models.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Union
from scipy.optimize import minimize, differential_evolution
from scipy.stats import t as t_dist
import warnings

from .model import MFGARCHModel
from .optimizer import MFGARCHOptimizer
from ..utils.validation import validate_data, validate_parameters
from ..utils.helpers import prepare_data, calculate_variance_ratio
from ..utils.weighting import calculate_tau


def fit_mfgarch(data: pd.DataFrame,
                y: str,
                x: Optional[str] = None,
                K: Optional[int] = None,
                low_freq: str = "date",
                var_ratio_freq: Optional[str] = None,
                gamma: bool = True,
                weighting: str = "beta.restricted",
                x_two: Optional[str] = None,
                K_two: Optional[int] = None,
                low_freq_two: Optional[str] = None,
                weighting_two: Optional[str] = None,
                multi_start: bool = False,
                student_t: bool = False,
                control: Optional[Dict[str, Any]] = None) -> MFGARCHModel:
    """
    Fit a GARCH-MIDAS model
    
    This function estimates a multiplicative mixed-frequency GARCH model.
    For numerical stability, it is recommended to multiply log returns by 100.
    
    Parameters:
        data: DataFrame containing date column and variables
        y: Name of high frequency dependent variable
        x: Covariate employed in GARCH-MIDAS (optional)
        K: Lag length K in the long-term component (optional)
        low_freq: Low frequency variable name in the DataFrame
        var_ratio_freq: Frequency column for variance ratio calculation
        gamma: If True, use asymmetric GJR-GARCH; if False, use simple GARCH(1,1)
        weighting: Weighting scheme ("beta.restricted" or "beta.unrestricted")
        x_two: Optional second covariate
        K_two: Lag length of optional second covariate
        low_freq_two: Low frequency of optional second covariate
        weighting_two: Weighting scheme for second covariate
        multi_start: If True, use multiple starting values for optimization
        student_t: If True, use Student-t distribution for innovations
        control: Dictionary of control parameters
        
    Returns:
        MFGARCHModel object with estimation results
    """
    print("For ensuring numerical stability of the parameter optimization and inversion of the Hessian, it is best to multiply log returns by 100.")
    
    # Set default control parameters
    if control is None:
        control = {}
    
    # Validate inputs
    _validate_inputs(data, y, x, K, low_freq, gamma, weighting, 
                    x_two, K_two, low_freq_two, weighting_two)
    
    # Handle simple GARCH case
    if x is None or K == 0:
        warnings.warn("No external covariate x is specified or K=0 - simple GARCH is estimated.")
        x = "date"
        K = 0
    
    if K is None:
        warnings.warn("No K is specified - simple GARCH is estimated (K = 0).")
        x = "date" 
        K = 0
    
    # Validate and prepare data
    validate_data(data, y, x, low_freq)
    df_prepared = prepare_data(data, y, x, low_freq, x_two, low_freq_two, K, K_two)
    
    # Set variance ratio frequency
    if var_ratio_freq is None:
        var_ratio_freq = low_freq
        print(f"No frequency specified for calculating the variance ratio - default: low_freq = {low_freq}")
    
    # Initialize optimizer
    optimizer = MFGARCHOptimizer(
        data=df_prepared,
        y=y,
        x=x,
        K=K,
        low_freq=low_freq,
        gamma=gamma,
        weighting=weighting,
        x_two=x_two,
        K_two=K_two,
        low_freq_two=low_freq_two,
        weighting_two=weighting_two,
        student_t=student_t
    )
    
    # Perform estimation
    if multi_start:
        result = optimizer.fit_multistart()
    else:
        result = optimizer.fit()
    
    # Calculate fitted components
    tau, g = optimizer.calculate_components(result.x)
    
    # Create fitted values DataFrame
    df_fitted = df_prepared.copy()
    df_fitted['tau'] = tau
    df_fitted['g'] = g
    df_fitted['fitted_var'] = tau * g
    
    # Get parameters
    param_names = optimizer.get_parameter_names()
    params = dict(zip(param_names, result.x))
    mu = params.get('mu', 0)
    
    df_fitted['residuals'] = df_fitted[y] - mu
    df_fitted['std_residuals'] = df_fitted['residuals'] / np.sqrt(df_fitted['fitted_var'])
    
    # Calculate additional statistics
    variance_ratio = calculate_variance_ratio(df_fitted, var_ratio_freq)
    
    # Calculate robust standard errors
    rob_std_err = optimizer.calculate_robust_standard_errors(result.x)
    
    # Calculate BIC
    n_obs = len(df_fitted)
    n_params = len(result.x)
    bic = -2 * result.fun + n_params * np.log(n_obs)
    
    # Create and return model object
    model = MFGARCHModel(
        params=params,
        tau=tau,
        g=g,
        df_fitted=df_fitted,
        K=K,
        weighting_scheme=weighting,
        llh=-result.fun,
        bic=bic,
        y=y,
        x=x,
        low_freq=low_freq,
        gamma=gamma,
        variance_ratio=variance_ratio,
        rob_std_err=rob_std_err,
        K_two=K_two,
        weighting_scheme_two=weighting_two,
        optimization_result=result
    )
    
    return model


def _validate_inputs(data: pd.DataFrame,
                    y: str,
                    x: Optional[str],
                    K: Optional[int],
                    low_freq: str,
                    gamma: bool,
                    weighting: str,
                    x_two: Optional[str],
                    K_two: Optional[int],
                    low_freq_two: Optional[str],
                    weighting_two: Optional[str]) -> None:
    """Validate input parameters"""
    
    # Check weighting schemes
    if weighting_two is not None and weighting_two != "beta.restricted":
        raise ValueError("Right now, only beta.restricted weighting scheme is employed for the second covariate.")
    
    if x_two is not None:
        weighting_two = "beta.restricted"
    
    if x_two is not None and not gamma:
        raise ValueError("Regarding two covariates, only asymmetric GJR-GARCH component is implemented.")
    
    if K_two is not None and K == 1 and K_two > 1:
        raise ValueError("Regarding two covariates with one of them being equal to one, only K_two = 1 is implemented.")
    
    if x_two is not None:
        print("Specifying two covariates may lead to long estimation times.")
    
    if weighting not in ["beta.restricted", "beta.unrestricted"]:
        raise ValueError("Incorrect weighting scheme specified - options are 'beta.restricted' and 'beta.unrestricted'.")
    
    if not isinstance(gamma, bool):
        raise ValueError("Gamma must be True or False.")
    
    # Check data structure
    if "date" not in data.columns:
        raise ValueError("No date column found in data.")
    
    if not pd.api.types.is_datetime64_any_dtype(data['date']):
        raise ValueError(f"Date column is not of datetime type. It is of type '{data['date'].dtype}'.")
    
    if low_freq in data.columns and not pd.api.types.is_datetime64_any_dtype(data[low_freq]):
        raise ValueError(f"Low frequency column '{low_freq}' is not of datetime type. It is of type '{data[low_freq].dtype}'.")
    
    # Check for missing variables
    if y not in data.columns:
        raise ValueError(f"There is no variable in your data frame with name '{y}'.")
    
    if x is not None and x not in data.columns and x != "date":
        raise ValueError(f"There is no variable in your data frame with name '{x}'.")
    
    if low_freq not in data.columns:
        raise ValueError(f"There is no low freq. variable in your data frame with name '{low_freq}'.")
    
    # Check for reserved column names
    if "tau" in data.columns:
        raise ValueError("There may not be a column named 'tau' - it will be part of df_fitted.")
    
    if "g" in data.columns:
        raise ValueError("There may not be a column named 'g' - it will be part of df_fitted.")
    
    # Check for missing values
    if x is None:
        if data[y].isna().sum() > 0:
            raise ValueError(f"Column '{y}' contains NAs.")
    else:
        if data[y].isna().sum() > 0 or (x != "date" and data[x].isna().sum() > 0):
            raise ValueError(f"Either column '{y}' or column '{x}' includes NAs.")
    
    # Check for duplicate dates
    if data['date'].duplicated().sum() > 0:
        raise ValueError("There is more than one observation per high frequency (presumably date).")
    
    # Validate K
    if K is not None:
        if K < 0 or not isinstance(K, int):
            raise ValueError("K can't be smaller than 0 and has to be an integer.")


def fit_simple_garch(data: pd.DataFrame,
                    y: str,
                    gamma: bool = True,
                    student_t: bool = False) -> MFGARCHModel:
    """
    Fit a simple GARCH model (K=0 case)
    
    Parameters:
        data: DataFrame with returns
        y: Return variable name
        gamma: Whether to use GJR-GARCH
        student_t: Whether to use Student-t innovations
        
    Returns:
        MFGARCHModel object
    """
    return fit_mfgarch(
        data=data,
        y=y,
        x=None,
        K=0,
        gamma=gamma,
        student_t=student_t
    ) 