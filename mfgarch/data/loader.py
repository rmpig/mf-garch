"""
Sample data for the mfGARCH package

The package does not ship binary data files. Instead, all datasets are
generated deterministically from the simulation routines, which keeps the
repository small and makes every example reproducible.

Available datasets
------------------
``basic``
    A plain GJR-GARCH return series (no MIDAS covariate).
``with_covariate``
    A GARCH-MIDAS series with one weekly covariate (``covariate``/``week``).
``financial``
    A longer GARCH-MIDAS series with a monthly macro-financial covariate
    (``nfci``), inspired by the NFCI used in the mfGARCH literature.
``two_component``
    A GARCH-MIDAS series whose long-term component has two covariates.

Examples
--------
>>> from mfgarch.data import load_sample_data
>>> df = load_sample_data("financial", n_obs=2000)
>>> df.columns.tolist()[:5]
['date', 'return', 'nfci', 'month', 'period_start']
"""

from typing import Optional

import numpy as np
import pandas as pd

from ..simulation.simulate import (
    simulate_mfgarch,
    simulate_simple_garch,
    simulate_two_component_model,
)

__all__ = ["create_sample_data", "load_sample_data", "list_datasets"]

#: Datasets understood by :func:`create_sample_data`
_DATASETS = ("basic", "with_covariate", "financial", "two_component")


def list_datasets():
    """Return the names of the available sample datasets."""
    return list(_DATASETS)


def _period_labels(period_start: pd.Series) -> np.ndarray:
    """Integer label identifying each low-frequency period (0, 1, 2, ...)."""
    codes, _ = pd.factorize(period_start, sort=True)
    return codes


def create_sample_data(kind: str = "financial",
                       n_obs: int = 1000,
                       seed: int = 42) -> pd.DataFrame:
    """
    Generate one of the sample datasets.

    Parameters
    ----------
    kind : str
        One of ``"basic"``, ``"with_covariate"``, ``"financial"`` or
        ``"two_component"``.
    n_obs : int
        Number of high-frequency (daily) observations to generate.
    seed : int
        Seed for the random number generator; the output is deterministic.

    Returns
    -------
    pandas.DataFrame
        Columns always include ``date`` (datetime64) and ``return`` (float).
        Dataset specific columns are documented in the module docstring.
    """
    if kind not in _DATASETS:
        raise ValueError(
            "Unknown dataset %r. Available datasets: %s."
            % (kind, ", ".join(_DATASETS))
        )
    if not isinstance(n_obs, (int, np.integer)) or isinstance(n_obs, bool):
        raise TypeError("n_obs must be an integer.")
    if n_obs < 50:
        raise ValueError("n_obs must be at least 50, got %d." % n_obs)

    n_obs = int(n_obs)

    if kind == "basic":
        df = simulate_simple_garch(
            n_obs=n_obs,
            mu=0.02,
            alpha=0.06,
            beta=0.90,
            gamma=0.04,
            seed=seed,
        )
        df = df[["date", "return"]].copy()

    elif kind == "with_covariate":
        df = simulate_mfgarch(
            n_days=n_obs,
            mu=0.02,
            alpha=0.06,
            beta=0.90,
            gamma=0.04,
            m=np.log(1.0),
            theta=0.20,
            w2=3.0,
            K=8,
            low_freq=5,
            psi=0.95,
            sigma_psi=0.10,
            seed=seed,
        )
        df = df[["date", "return", "covariate", "period_start",
                 "tau_true", "g_true"]].copy()
        df["week"] = _period_labels(df["period_start"])
        df = df[["date", "return", "covariate", "week", "period_start",
                 "tau_true", "g_true"]]

    elif kind == "financial":
        df = simulate_mfgarch(
            n_days=n_obs,
            mu=0.03,
            alpha=0.07,
            beta=0.89,
            gamma=0.04,
            m=0.0,
            theta=0.15,
            w2=4.0,
            K=12,
            low_freq=21,
            psi=0.98,
            sigma_psi=0.08,
            seed=seed,
        )
        df = df[["date", "return", "covariate", "period_start",
                 "tau_true", "g_true"]].copy()
        df = df.rename(columns={"covariate": "nfci"})
        df["month"] = _period_labels(df["period_start"])
        df = df[["date", "return", "nfci", "month", "period_start",
                 "tau_true", "g_true"]]

    else:  # two_component
        df = simulate_two_component_model(
            n_days=n_obs,
            component1_params={
                "m": 0.0,
                "theta": 0.15,
                "w2": 3.0,
                "K": 6,
                "low_freq": 22,
                "seed": seed,
            },
            component2_params={
                "theta": 0.10,
                "w2": 2.0,
                "K": 4,
                "low_freq": 66,
                "psi": 0.95,
                "sigma_psi": 0.08,
            },
            garch_params={
                "mu": 0.02,
                "alpha": 0.06,
                "beta": 0.90,
                "gamma": 0.04,
            },
            seed=seed,
        )
        df = df.rename(columns={"covariate": "nfci"})
        df["month"] = _period_labels(df["period_start"])
        df["quarter"] = _period_labels(df["period_start_two"])
        df = df[["date", "return", "nfci", "covariate2", "month", "quarter",
                 "period_start", "period_start_two", "tau_true", "g_true"]]

    return df.reset_index(drop=True)


def load_sample_data(kind: str = "financial",
                     n_obs: Optional[int] = None,
                     seed: int = 2013) -> pd.DataFrame:
    """
    Load one of the sample datasets.

    This is a thin, deterministic wrapper around :func:`create_sample_data`
    with defaults sized for the examples and the test-suite.

    Parameters
    ----------
    kind : str
        One of ``"basic"``, ``"with_covariate"``, ``"financial"`` or
        ``"two_component"``.
    n_obs : int, optional
        Number of observations. Defaults to 500 for ``"basic"`` and 2000 for
        the other datasets.
    seed : int
        Seed for the random number generator.

    Returns
    -------
    pandas.DataFrame
    """
    if n_obs is None:
        n_obs = 500 if kind == "basic" else 2000
    return create_sample_data(kind=kind, n_obs=n_obs, seed=seed)
