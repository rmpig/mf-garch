"""
Basic example: GARCH-MIDAS model estimation with the mfgarch package.

The example has two parts:

1. estimate a simple GARCH and a GARCH-MIDAS model on the bundled
   ``financial`` sample and compare them;
2. simulate a GARCH-MIDAS process and estimate the model back on the
   simulated data (a closed loop that the test-suite also checks).

Run it with::

    python examples/basic_example.py

Pass ``--no-plots`` to skip the figures (useful on a headless machine).
"""

import os
import sys

import numpy as np
import matplotlib

if "--no-plots" in sys.argv or not os.environ.get("DISPLAY"):
    # A backend that can render without a display; plt.show() then does
    # nothing and the figures are only saved when --save is given.
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mfgarch import fit_mfgarch, simulate_mfgarch
from mfgarch.data import load_sample_data
from mfgarch.utils.weighting import plot_weighting_scheme


def load_data():
    """Load the bundled financial sample and print a short summary."""
    print("1. Loading the bundled financial sample")
    data = load_sample_data("financial")
    print("   rows: %d, columns: %s" % (len(data), ", ".join(data.columns)))
    print("   date range: %s to %s"
          % (data["date"].min().date(), data["date"].max().date()))

    returns = data["return"]
    print("   return mean %.4f, std %.4f, skew %.3f, kurtosis %.3f"
          % (returns.mean(), returns.std(), returns.skew(), returns.kurtosis()))
    print("   first rows:")
    print(data.head().to_string(index=False))
    return data


def plot_data(data, path=None):
    """Plot returns together with the macro covariate."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax1.plot(data["date"], data["return"], linewidth=0.7)
    ax1.set_title("Daily returns")
    ax1.set_ylabel("Return")
    ax1.grid(alpha=0.3)

    ax2.plot(data["date"], data["nfci"], color="tab:orange", linewidth=0.9)
    ax2.set_title("NFCI (monthly)")
    ax2.set_ylabel("NFCI")
    ax2.set_xlabel("Date")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        print("   figure saved to %s" % path)
    return fig


def fit_models(data):
    """Estimate a simple GARCH and a GARCH-MIDAS model."""
    print("\n2. Simple GARCH (K=0)")
    garch = fit_mfgarch(data, y="return", K=0, gamma=True)
    print(garch)

    print("\n3. GARCH-MIDAS with the NFCI covariate")
    midas = fit_mfgarch(
        data,
        y="return",
        x="nfci",
        low_freq="month",  # K counts months, not days
        K=12,              # one year of monthly lags
        gamma=True,
        weighting="beta.restricted",
    )
    print(midas)
    return garch, midas


def compare_models(garch, midas):
    """Print the information criteria of both models."""
    print("\n4. Model comparison")
    header = "%-14s %12s %12s %12s %12s" % ("model", "loglik", "AIC", "BIC", "k")
    print(header)
    print("-" * len(header))
    for name, model in (("GARCH", garch), ("GARCH-MIDAS", midas)):
        print("%-14s %12.3f %12.3f %12.3f %12d"
              % (name, model.llh, model.aic(), model.bic, len(model.params)))

    ratio = midas.variance_ratio
    if ratio is not None and np.isfinite(ratio):
        print("\n   variance ratio Var(tau)/Var(tau*g) = %.4f" % ratio)
        print("   (how much of the variance comes from the long-term component)")

    print("\n   estimated parameters:")
    for name, value in midas.params.items():
        print("   %-6s %10.5f" % (name, value))


def plot_fit(midas, path=None):
    """Plot the fitted variance components and the weighting scheme."""
    midas.plot()
    if path:
        plt.gcf().savefig(path, dpi=150)
        print("   fitted components saved to %s" % path)

    w2 = midas.params.get("w2", 2.0)
    plot_weighting_scheme(w1=1.0, w2=w2, K=midas.K)
    print("   beta weights with w2=%.3f over K=%d lags" % (w2, midas.K))


def forecast(midas, horizon=10):
    """Print out-of-sample variance forecasts."""
    print("\n6. Variance forecasts")
    values = midas.predict(horizon=horizon)
    for step, value in enumerate(values, start=1):
        print("   horizon %2d: %.6f" % (step, value))
    print("   last fitted variance: %.6f" % midas.df_fitted["fitted_var"].iloc[-1])


def simulation_example():
    """Simulate a GARCH-MIDAS process and estimate it back."""
    print("\n" + "=" * 60)
    print("Simulation example")
    print("=" * 60)

    truth = dict(mu=0.02, alpha=0.06, beta=0.90, gamma=0.04,
                 m=0.0, theta=0.60, w2=3.0, K=8, low_freq=5)
    sim = simulate_mfgarch(n_days=2000, psi=0.90, sigma_psi=0.20, seed=42, **truth)
    print("simulated rows: %d, columns: %s" % (len(sim), ", ".join(sim.columns)))

    # The estimator derives tau and g itself, so only the observed columns
    # are used.  ``period_start`` is the datetime label of each period.
    fit = fit_mfgarch(sim, y="return", x="covariate", low_freq="period_start",
                      K=truth["K"])
    print(fit)

    recovered = [(name, truth[name], fit.params[name])
                 for name in ("alpha", "beta", "gamma")]
    print("\n   parameter recovery (true vs estimated):")
    for name, true_value, estimate in recovered:
        print("   %-6s %8.4f %10.4f" % (name, true_value, estimate))

    tau_true = sim["tau_true"].values
    tau_hat = fit.tau
    print("   corr(tau_true, tau_hat) = %.4f" % np.corrcoef(tau_true, tau_hat)[0, 1])
    print("   note: theta and w2 are only weakly identified when the covariate")
    print("   carries little signal; the fitted tau, which forecasts use, is")
    print("   much more stable than the individual weights.")


def main():
    print("GARCH-MIDAS basic example")
    print("=" * 60)
    data = load_data()

    plot_data(data)

    garch, midas = fit_models(data)
    compare_models(garch, midas)
    plot_fit(midas)
    forecast(midas, horizon=10)

    print("\n7. Diagnostics")
    midas.diagnostic_plots()
    print("   diagnostic figure created")

    simulation_example()

    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    print("\nExample finished.")


if __name__ == "__main__":
    main()
