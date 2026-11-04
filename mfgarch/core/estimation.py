"""
GARCH-MIDAS Estimation Module

This module contains the main estimation function for GARCH-MIDAS models.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any
import warnings

from .model import MFGARCHModel
from .optimizer import MFGARCHOptimizer
from ..utils.validation import validate_data
from ..utils.helpers import prepare_data, calculate_variance_ratio

#: Column names that `fit_mfgarch` writes into `df_fitted`
_RESERVED_COLUMNS = ("tau", "g", "fitted_var", "residuals", "std_residuals")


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

    This function estimates a multiplicative mixed-frequency GARCH model:

        r_t     = mu + sqrt(tau_t * g_t) * z_t
        tau_t   = exp(m + theta * sum_k phi_k(w1, w2) * X_{p(t)-k})
        g_t     = omega + (alpha + gamma * 1[z_{t-1} < 0]) * z_{t-1}^2
                  + beta * g_{t-1}

    `K` counts **low-frequency periods** (weeks, months, ...), not
    high-frequency observations, and `tau_t` only uses periods that are
    already completed.

    Parameters:
        data: DataFrame containing a date column and the variables
        y: Name of the high-frequency dependent variable
        x: Covariate employed in GARCH-MIDAS (optional)
        K: Lag length K in the long-term component, in low-frequency periods
        low_freq: Column giving the low-frequency period of each observation
        var_ratio_freq: Column used for the variance ratio (default: low_freq)
        gamma: If True, use asymmetric GJR-GARCH; if False, simple GARCH(1,1)
        weighting: "beta.restricted" or "beta.unrestricted"
        x_two: Optional second covariate
        K_two: Lag length of the optional second covariate
        low_freq_two: Low frequency of the optional second covariate
        weighting_two: Weighting scheme for the second covariate (restricted)
        multi_start: If True, use multiple starting values
        student_t: If True, use Student-t innovations
        control: Optional dict with 'par.start', 'maxiter', 'n_starts' and
            'random_state'

    Returns:
        MFGARCHModel object with estimation results
    """
    control = {} if control is None else dict(control)

    # ------------------------------------------------------------------
    # Normalise the arguments before validating them
    # ------------------------------------------------------------------
    if K is None:
        if x is not None:
            warnings.warn("No K is specified - simple GARCH is estimated (K = 0).")
        K = 0

    if K < 0:
        raise ValueError("K must be non-negative.")

    if x is not None and x == "date" and K > 0:
        raise ValueError(
            "'date' cannot be used as the covariate x. Provide the name of a "
            "column holding the low-frequency covariate (or set K=0)."
        )

    if x is None or K == 0:
        if x is not None:
            warnings.warn(
                "K=0 - the covariate is ignored and a simple GARCH is estimated."
            )
        x = "date"
        K = 0

    if x_two is not None:
        if K_two is None:
            K_two = K
            warnings.warn(
                "No K_two specified - using K_two = K = %d." % K
            )
        if low_freq_two is None:
            low_freq_two = low_freq
        if weighting_two is not None and weighting_two != "beta.restricted":
            raise ValueError(
                "Only the 'beta.restricted' weighting scheme is implemented "
                "for the second covariate."
            )
        weighting_two = "beta.restricted"
    else:
        K_two = 0

    if var_ratio_freq is None:
        var_ratio_freq = low_freq

    # ------------------------------------------------------------------
    # Validation and data preparation
    # ------------------------------------------------------------------
    _validate_inputs(data, y, x, K, low_freq, gamma, weighting,
                     x_two, K_two, low_freq_two, weighting_two)

    validate_data(data, y, x, low_freq)

    df_prepared = prepare_data(data, y, x, low_freq, x_two, low_freq_two, K, K_two)

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------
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
        student_t=student_t,
        start_values=control.get('par.start'),
        maxiter=int(control.get('maxiter', 1000)),
    )

    if multi_start or control.get('n_starts'):
        result = optimizer.fit_multistart(
            n_starts=int(control.get('n_starts', 5)),
            random_state=control.get('random_state'),
        )
    else:
        result = optimizer.fit()

    # ------------------------------------------------------------------
    # Fitted components
    # ------------------------------------------------------------------
    tau, g = optimizer.calculate_components(result.x)

    df_fitted = df_prepared.copy()
    df_fitted['tau'] = tau
    df_fitted['g'] = g
    df_fitted['fitted_var'] = tau * g

    param_names = optimizer.get_parameter_names()
    params = dict(zip(param_names, np.asarray(result.x, dtype=float)))
    mu = params.get('mu', 0.0)

    df_fitted['residuals'] = df_fitted[y] - mu
    df_fitted['std_residuals'] = df_fitted['residuals'] / np.sqrt(df_fitted['fitted_var'])

    variance_ratio = None if K == 0 else calculate_variance_ratio(df_fitted, var_ratio_freq)

    # ------------------------------------------------------------------
    # Standard errors and information criteria
    # ------------------------------------------------------------------
    std_errors = optimizer.calculate_standard_errors(result.x)
    rob_std_err = std_errors['robust']
    opg_std_err = std_errors['opg']

    n_obs = len(df_fitted)
    n_params = len(result.x)
    llh = -float(result.fun)
    # result.fun is the *negative* log-likelihood, so BIC = -2*llh + k*log(n)
    bic = 2.0 * float(result.fun) + n_params * np.log(n_obs)

    model = MFGARCHModel(
        params=params,
        tau=tau,
        g=g,
        df_fitted=df_fitted,
        K=K,
        weighting_scheme=weighting,
        llh=llh,
        bic=bic,
        y=y,
        x=x,
        low_freq=low_freq,
        gamma=gamma,
        variance_ratio=variance_ratio,
        rob_std_err=rob_std_err,
        opg_std_err=opg_std_err,
        K_two=K_two,
        weighting_scheme_two=weighting_two,
        optimization_result=result,
        variance_scale=float(optimizer.variance_scale),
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

    if weighting not in ("beta.restricted", "beta.unrestricted"):
        raise ValueError(
            "Incorrect weighting scheme specified - options are "
            "'beta.restricted' and 'beta.unrestricted'."
        )

    if not isinstance(gamma, bool):
        raise ValueError("Gamma must be True or False.")

    if x_two is not None and not gamma:
        raise ValueError(
            "Regarding two covariates, only the asymmetric GJR-GARCH "
            "component is implemented."
        )

    if x_two is not None and K_two is not None and K is not None:
        if K == 1 and K_two > 1:
            raise ValueError(
                "Regarding two covariates with one of them being equal to "
                "one, only K_two = 1 is implemented."
            )

    # Check data structure
    if "date" not in data.columns:
        raise ValueError("No date column found in data.")

    if not pd.api.types.is_datetime64_any_dtype(data['date']):
        raise ValueError(
            "Date column is not of datetime type. It is of type '%s'."
            % data['date'].dtype
        )

    if y not in data.columns:
        raise ValueError("There is no variable in your data frame with name '%s'." % y)

    if x is not None and x != "date" and x not in data.columns:
        raise ValueError("There is no variable in your data frame with name '%s'." % x)

    if low_freq not in data.columns:
        raise ValueError(
            "There is no low freq. variable in your data frame with name '%s'."
            % low_freq
        )

    if x_two is not None and low_freq_two not in data.columns:
        raise ValueError(
            "There is no low freq. variable in your data frame with name '%s'."
            % low_freq_two
        )

    # The grouping column may be a datetime, an integer period id or a string;
    # any hashable label works, so only its usability is checked here.
    if low_freq in data.columns and data[low_freq].isna().any():
        raise ValueError("Column '%s' contains missing values." % low_freq)

    # Columns written by the estimator must not be present in the input
    for column in _RESERVED_COLUMNS:
        if column in data.columns:
            raise ValueError(
                "There may not be a column named '%s' - it will be part of "
                "df_fitted." % column
            )

    # Missing / non-finite values
    if data[y].isna().any():
        raise ValueError("Column '%s' contains NAs." % y)
    if not np.all(np.isfinite(data[y].values)):
        raise ValueError("Column '%s' contains non-finite values." % y)

    if x is not None and x != "date":
        if data[x].isna().any():
            raise ValueError("Column '%s' includes NAs." % x)
        if not np.all(np.isfinite(data[x].values)):
            raise ValueError("Column '%s' contains non-finite values." % x)

    if x_two is not None:
        if data[x_two].isna().any():
            raise ValueError("Column '%s' includes NAs." % x_two)
        if not np.all(np.isfinite(data[x_two].values)):
            raise ValueError("Column '%s' contains non-finite values." % x_two)

    # Duplicate dates
    if data['date'].duplicated().sum() > 0:
        raise ValueError(
            "There is more than one observation per high frequency "
            "(presumably date)."
        )

    # K
    if K is not None:
        if not isinstance(K, (int, np.integer)) or isinstance(K, bool):
            raise ValueError("K has to be an integer.")
        if K < 0:
            raise ValueError("K can't be smaller than 0.")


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
        student_t=student_t,
    )
