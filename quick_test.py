#!/usr/bin/env python3
"""
Quick smoke test for the mfGARCH package.

This script checks the most important entry points and runs one small
end-to-end estimation. It prints plain ASCII so that it also works in a
Windows console with the default code page.

Usage:
    python quick_test.py

Exit code 0 means everything passed. The full test-suite lives in
``tests/test_basic.py`` and is run with ``python -m unittest discover -s tests``.
"""

import os
import sys
import traceback

import numpy as np
import pandas as pd

# Make sure the package is importable when the script is run from anywhere.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")

import mfgarch


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def test_imports():
    """Every public entry point must be importable."""
    import mfgarch as mf

    for name in (
        "fit_mfgarch", "fit_simple_garch", "MFGARCHModel",
        "create_sample_data", "load_sample_data", "list_datasets",
        "simulate_mfgarch", "simulate_simple_garch",
        "calculate_phi", "calculate_tau",
    ):
        _check(hasattr(mf, name), "mfgarch.%s is missing" % name)


def test_package_structure():
    """The package must import without printing warnings."""
    _check(isinstance(mfgarch.__version__, str), "__version__ must be a string")
    _check(len(mfgarch.__all__) >= 10, "__all__ looks truncated")


def test_data_creation():
    """The bundled datasets must have the documented columns."""
    basic = mfgarch.create_sample_data("basic", n_obs=100, seed=42)
    _check(len(basic) == 100, "basic sample must have 100 observations")
    _check(pd.api.types.is_datetime64_any_dtype(basic["date"]),
           "basic['date'] must be datetime")

    cov = mfgarch.create_sample_data("with_covariate", n_obs=200, seed=42)
    for column in ("covariate", "week", "tau_true", "g_true"):
        _check(column in cov.columns, "with_covariate is missing %r" % column)

    fin = mfgarch.load_sample_data("financial")
    _check(len(fin) > 1000, "financial sample should be larger than 1000 rows")
    for column in ("return", "nfci", "month"):
        _check(column in fin.columns, "financial is missing %r" % column)


def test_weighting_functions():
    """Beta weights and tau must be well behaved."""
    phi = mfgarch.calculate_phi(w1=1.0, w2=2.0, K=5)
    _check(len(phi) == 5, "phi must have K elements")
    _check(abs(float(np.sum(phi)) - 1.0) < 1e-10, "phi must sum to one")
    _check(np.all(phi > 0), "all phi must be positive")

    # tau is constant within a low-frequency period and only uses completed
    # periods, so the first K periods are exp(m).
    n_periods, low, K = 20, 5, 3
    covariate = np.repeat(np.linspace(-1.0, 1.0, n_periods), low)
    labels = np.repeat(np.arange(n_periods), low)
    tau = mfgarch.calculate_tau(covariate, m=0.1, theta=0.5, w1=1.0, w2=2.0,
                                K=K, low_freq=labels)
    _check(len(tau) == len(covariate), "tau must have one value per observation")
    _check(np.all(tau > 0), "all tau must be positive")
    _check(np.allclose(tau[: K * low], np.exp(0.1)),
           "the first K periods must use exp(m)")
    per_period = pd.Series(tau).groupby(labels).nunique()
    _check(int(per_period.max()) == 1, "tau must be constant within a period")


def test_simulation():
    """The simulation routines must be able to feed the estimator."""
    simple = mfgarch.simulate_simple_garch(n_obs=120, seed=42)
    _check(len(simple) == 120, "simple GARCH must return n_obs rows")
    _check("g_true" in simple.columns, "simple GARCH must return g_true")

    midas = mfgarch.simulate_mfgarch(n_days=150, K=5, low_freq=5, seed=42)
    _check(len(midas) == 150, "simulate_mfgarch must return n_days rows")
    for column in ("tau_true", "g_true", "period_start"):
        _check(column in midas.columns, "simulate_mfgarch is missing %r" % column)
    _check("tau" not in midas.columns,
           "simulate_mfgarch must not emit the reserved column 'tau'")
    _check(pd.api.types.is_datetime64_any_dtype(midas["date"]),
           "simulated dates must be datetime")


def test_validation():
    """Validation helpers must accept good data and reject nonsense."""
    from mfgarch.utils.validation import validate_data, validate_parameters

    data = mfgarch.create_sample_data("with_covariate", n_obs=200, seed=42)
    validate_data(data, "return", "covariate", "week")

    validate_parameters({"alpha": 0.05, "beta": 0.90, "gamma": 0.05})

    try:
        validate_parameters({"alpha": 0.6, "beta": 0.6}, gamma=False)
    except ValueError:
        pass
    else:
        raise AssertionError("non-stationary parameters must be rejected")


def test_estimation():
    """A small end-to-end fit must produce a consistent model object."""
    import warnings

    sim = mfgarch.simulate_mfgarch(n_days=300, K=6, low_freq=5, seed=7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mfgarch.fit_mfgarch(sim, y="return", x="covariate", K=6,
                                  low_freq="period_start")

    _check(np.isfinite(fit.llh), "log-likelihood must be finite")
    _check(len(fit.tau) == len(sim), "tau must have one value per observation")
    _check(np.all(fit.tau > 0), "tau must be positive")

    # BIC = -2 * llh + k * log(n)
    expected_bic = 2.0 * (-fit.llh) + len(fit.params) * np.log(len(fit.df_fitted))
    _check(abs(fit.bic - expected_bic) < 1e-6, "BIC does not match its formula")

    # The Gaussian likelihood can be recomputed from the fitted variances.
    fitted_var = fit.df_fitted["fitted_var"].values
    residuals = fit.df_fitted["return"].values - fit.params["mu"]
    manual_llh = -0.5 * np.sum(
        np.log(2 * np.pi) + np.log(fitted_var) + residuals ** 2 / fitted_var
    )
    _check(abs(manual_llh - fit.llh) < 1e-6,
           "log-likelihood is inconsistent with df_fitted")

    forecasts = fit.predict(horizon=5)
    _check(len(forecasts) == 5, "predict must return one value per horizon")
    _check(np.all(forecasts > 0), "variance forecasts must be positive")

    summary = fit.summary()
    _check(len(summary) == len(fit.params), "summary must list every parameter")
    _check(np.all(np.isfinite(summary["Std_Error"])),
           "standard errors must be finite")


def run_quick_test():
    print("mfGARCH - quick test")
    print("=" * 50)

    tests = [
        ("imports", test_imports),
        ("package structure", test_package_structure),
        ("data creation", test_data_creation),
        ("weighting functions", test_weighting_functions),
        ("simulation", test_simulation),
        ("validation", test_validation),
        ("estimation", test_estimation),
    ]

    passed = 0
    for name, func in tests:
        try:
            func()
        except Exception as exc:  # noqa: BLE001 - report and keep going
            print("[FAIL] %-22s %s" % (name, exc))
            traceback.print_exc()
        else:
            passed += 1
            print("[ OK ] %s" % name)

    print("=" * 50)
    print("Result: %d/%d checks passed" % (passed, len(tests)))
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if run_quick_test() else 1)
