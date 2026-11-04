"""
Unit and integration tests for the mfGARCH package.

Run with:

    python -m unittest discover -s tests -v
"""

import unittest
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import mfgarch as mf
from mfgarch.core.optimizer import MFGARCHOptimizer
from mfgarch.utils.helpers import calculate_information_criteria, prepare_data
from mfgarch.utils.validation import validate_data, validate_parameters
from mfgarch.utils.weighting import (
    calculate_phi,
    calculate_phi_unrestricted,
    calculate_tau,
)


# ----------------------------------------------------------------------
# Shared fixtures (fitted once, reused by the integration tests)
# ----------------------------------------------------------------------
class _Fixtures:
    midas_data = None
    midas_fit = None
    garch_data = None
    garch_fit = None
    two_data = None

    @classmethod
    def build(cls):
        if cls.midas_data is not None:
            return

        cls.midas_data = mf.simulate_mfgarch(
            n_days=600,
            mu=0.02,
            alpha=0.06,
            beta=0.90,
            gamma=0.04,
            m=0.0,
            theta=0.20,
            w2=3.0,
            K=8,
            low_freq=5,
            psi=0.95,
            sigma_psi=0.10,
            seed=11,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.midas_fit = mf.fit_mfgarch(
                cls.midas_data, y="return", x="covariate",
                K=8, low_freq="period_start",
            )

            cls.garch_data = mf.simulate_simple_garch(
                1000, alpha=0.06, beta=0.90, gamma=0.04, seed=7
            )
            cls.garch_fit = mf.fit_mfgarch(cls.garch_data, y="return", K=0)

        cls.two_data = mf.create_sample_data("two_component", n_obs=400, seed=5)


class TestWeightingScheme(unittest.TestCase):
    """Tests for the Beta weighting scheme."""

    def test_phi_sums_to_one(self):
        for K in (1, 2, 8, 52):
            phi = calculate_phi(1.0, 3.0, K)
            self.assertEqual(len(phi), K)
            self.assertAlmostEqual(float(np.sum(phi)), 1.0, places=10)
            self.assertTrue(np.all(phi > 0))

    def test_phi_known_values(self):
        # w1 = 1 puts more weight on recent lags for larger w2.
        phi = calculate_phi(1.0, 2.0, 5)
        self.assertTrue(np.all(np.diff(phi) < 0))

        # w2 = 1 does the opposite: the weights increase with the lag.
        phi = calculate_phi(2.0, 1.0, 5)
        self.assertTrue(np.all(np.diff(phi) > 0))

        # A single lag receives the whole weight.
        self.assertEqual(list(calculate_phi(1.0, 2.0, 1)), [1.0])

    def test_phi_is_scale_free(self):
        self.assertTrue(np.allclose(
            calculate_phi(1.0, 3.0, 10),
            calculate_phi_unrestricted(1.0, 3.0, 10),
        ))

    def test_phi_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            calculate_phi(1.0, 3.0, 0)
        with self.assertRaises(ValueError):
            calculate_phi(0.0, 3.0, 5)
        with self.assertRaises(ValueError):
            calculate_phi(1.0, -1.0, 5)

    def test_phi_extreme_w2_is_finite(self):
        # w2 near zero used to produce inf/nan through 0 ** (w2 - 1)
        with np.errstate(all="raise"):
            phi = calculate_phi(1.0, 1e-6, 8)
        self.assertTrue(np.all(np.isfinite(phi)))
        self.assertAlmostEqual(float(np.sum(phi)), 1.0, places=10)


class TestTau(unittest.TestCase):
    """Tests for the long-term component."""

    def setUp(self):
        self.low = 4
        self.K = 3
        self.n_periods = 30
        self.period = np.repeat(np.arange(self.n_periods), self.low)
        self.cov = np.repeat(np.linspace(-1.0, 1.0, self.n_periods), self.low)

    def _tau(self, cov):
        return calculate_tau(
            cov, m=0.1, theta=0.5, w1=1.0, w2=3.0, K=self.K,
            low_freq=self.period,
        )

    def test_length_matches_observations(self):
        tau = self._tau(self.cov)
        self.assertEqual(len(tau), len(self.cov))

    def test_tau_is_constant_within_periods(self):
        tau = self._tau(self.cov)
        grouped = pd.Series(tau).groupby(self.period).nunique()
        self.assertEqual(int(grouped.max()), 1)

    def test_first_k_periods_are_exp_m(self):
        tau = self._tau(self.cov)
        self.assertTrue(np.allclose(tau[: self.K * self.low], np.exp(0.1)))

    def test_tau_uses_only_completed_periods(self):
        tau0 = self._tau(self.cov)

        # Changing the covariate of the *current* (last) period must not move
        # any tau, because the period is not finished yet.
        cov = self.cov.copy()
        cov[-self.low:] += 5.0
        self.assertTrue(np.array_equal(tau0, self._tau(cov)))

        # Changing the previous period must move only the last period.
        cov = self.cov.copy()
        cov[-2 * self.low: -self.low] += 5.0
        tau1 = self._tau(cov)
        self.assertTrue(np.allclose(tau1[: -self.low], tau0[: -self.low]))
        self.assertFalse(np.allclose(tau1[-self.low:], tau0[-self.low:]))

    def test_low_freq_none_means_period_grid(self):
        period_cov = np.linspace(-1.0, 1.0, self.n_periods)
        tau = calculate_tau(period_cov, m=0.0, theta=0.5, w1=1.0, w2=3.0,
                            K=self.K)
        self.assertEqual(len(tau), self.n_periods)
        self.assertTrue(np.allclose(tau[: self.K], 1.0))

    def test_k_must_be_smaller_than_periods(self):
        with self.assertRaises(ValueError):
            calculate_tau(np.zeros(12), m=0.0, theta=0.5, w1=1.0, w2=3.0,
                          K=3, low_freq=np.repeat(np.arange(3), 4))

    def test_k_zero_gives_constant_tau(self):
        tau = calculate_tau(self.cov, m=0.2, theta=0.5, w1=1.0, w2=3.0, K=0)
        self.assertTrue(np.allclose(tau, np.exp(0.2)))


class TestDataLoader(unittest.TestCase):
    """Tests for the bundled sample datasets."""

    def test_basic(self):
        df = mf.create_sample_data("basic", n_obs=100, seed=42)
        self.assertEqual(len(df), 100)
        self.assertIn("date", df.columns)
        self.assertIn("return", df.columns)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["date"]))
        self.assertTrue(np.issubdtype(df["return"].dtype, np.floating))

    def test_with_covariate(self):
        df = mf.create_sample_data("with_covariate", n_obs=200, seed=42)
        for column in ("covariate", "week"):
            self.assertIn(column, df.columns)
        self.assertGreater(df["week"].nunique(), 1)

    def test_financial(self):
        df = mf.load_sample_data("financial")
        self.assertGreater(len(df), 1000)
        self.assertIn("return", df.columns)
        self.assertIn("nfci", df.columns)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["date"]))

    def test_two_component(self):
        df = mf.create_sample_data("two_component", n_obs=600, seed=1)
        for column in ("nfci", "covariate2", "quarter"):
            self.assertIn(column, df.columns)

    def test_deterministic(self):
        a = mf.load_sample_data("financial", n_obs=600)
        b = mf.load_sample_data("financial", n_obs=600)
        pd.testing.assert_frame_equal(a, b)

    def test_unknown_dataset(self):
        with self.assertRaises(ValueError):
            mf.create_sample_data("does-not-exist", n_obs=100)

    def test_list_datasets(self):
        self.assertIn("financial", mf.list_datasets())


class TestValidationAndHelpers(unittest.TestCase):
    """Tests for input validation and helper functions."""

    def setUp(self):
        self.df = mf.create_sample_data("with_covariate", n_obs=100, seed=3)

    def test_prepare_data_sorts_and_keeps_rows(self):
        shuffled = self.df.sample(frac=1.0, random_state=0)
        prepared = prepare_data(shuffled, "return", "covariate", "week",
                                None, None, 4, 0)
        self.assertEqual(len(prepared), len(self.df))
        self.assertTrue(prepared["date"].is_monotonic_increasing)

    def test_prepare_data_fills_low_freq_two(self):
        prepared = prepare_data(self.df, "return", "covariate", "week",
                                "covariate", None, 4, 4)
        self.assertEqual(prepared["week"].tolist(), self.df["week"].tolist())

    def test_prepare_data_rejects_short_sample(self):
        with self.assertRaises(ValueError):
            prepare_data(self.df.head(20), "return", "covariate", "week",
                         None, None, 2, 0)

    def test_k_larger_than_periods(self):
        with self.assertRaises(ValueError) as ctx:
            mf.fit_mfgarch(self.df, y="return", x="covariate", K=500,
                           low_freq="week")
        self.assertIn("low-frequency periods", str(ctx.exception))

    def test_reserved_column(self):
        df = self.df.copy()
        df["tau"] = 1.0
        with self.assertRaises(ValueError) as ctx:
            mf.fit_mfgarch(df, y="return", x="covariate", K=4, low_freq="week")
        self.assertIn("There may not be a column named 'tau'", str(ctx.exception))

    def test_date_must_be_datetime(self):
        df = self.df.copy()
        df["date"] = np.arange(len(df))
        with self.assertRaises(ValueError):
            mf.fit_mfgarch(df, y="return", x="covariate", K=4, low_freq="week")

    def test_missing_values(self):
        df = self.df.copy()
        df.loc[3, "return"] = np.nan
        with self.assertRaises(ValueError):
            mf.fit_mfgarch(df, y="return", x="covariate", K=4, low_freq="week")

    def test_date_cannot_be_the_covariate(self):
        with self.assertRaises(ValueError):
            mf.fit_mfgarch(self.df, y="return", x="date", K=4, low_freq="week")

    def test_validate_data(self):
        validate_data(self.df, "return", "covariate", "week")
        with self.assertRaises(ValueError):
            validate_data(self.df, "not-a-column", "covariate", "week")

    def test_validate_parameters(self):
        params = {"alpha": 0.05, "beta": 0.90, "gamma": 0.05}
        validate_parameters(params, gamma=True)
        with self.assertRaises(ValueError):
            validate_parameters({"alpha": 0.6, "beta": 0.6}, gamma=False)

    def test_information_criteria(self):
        llh, k, n = -100.0, 5, 250
        criteria = calculate_information_criteria(llh, k, n)
        self.assertAlmostEqual(criteria["AIC"], 2 * k - 2 * llh)
        self.assertAlmostEqual(criteria["BIC"], k * np.log(n) - 2 * llh)


class TestSimulation(unittest.TestCase):
    """Tests for the simulation routines."""

    def test_mfgarch_output(self):
        sim = mf.simulate_mfgarch(n_days=200, K=4, low_freq=5, seed=1)
        self.assertEqual(len(sim), 200)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(sim["date"]))
        for column in ("tau_true", "g_true", "period_start"):
            self.assertIn(column, sim.columns)
        # Reserved columns must not be emitted (fit_mfgarch rejects them)
        self.assertNotIn("tau", sim.columns)
        self.assertNotIn("g", sim.columns)
        self.assertTrue(np.all(sim["tau_true"] > 0))
        self.assertTrue(np.all(sim["g_true"] > 0))

    def test_simulation_is_reproducible(self):
        a = mf.simulate_mfgarch(n_days=100, K=4, low_freq=5, seed=123)
        b = mf.simulate_mfgarch(n_days=100, K=4, low_freq=5, seed=123)
        pd.testing.assert_frame_equal(a, b)

    def test_simple_garch(self):
        sim = mf.simulate_simple_garch(150, seed=2)
        self.assertEqual(len(sim), 150)
        self.assertIn("g_true", sim.columns)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(sim["date"]))

    def test_simulated_data_can_be_fitted(self):
        sim = mf.simulate_mfgarch(n_days=200, K=6, low_freq=5, seed=4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = mf.fit_mfgarch(sim, y="return", x="covariate", K=6,
                                 low_freq="period_start")
        self.assertTrue(np.isfinite(fit.llh))
        self.assertEqual(len(fit.tau), len(sim))


class TestEstimation(unittest.TestCase):
    """Integration tests on the fitted models."""

    @classmethod
    def setUpClass(cls):
        _Fixtures.build()
        for name in ("midas_data", "midas_fit", "garch_data", "garch_fit",
                     "two_data"):
            setattr(cls, name, getattr(_Fixtures, name))

    def test_parameter_set(self):
        self.assertEqual(
            list(self.midas_fit.params),
            ["mu", "alpha", "beta", "gamma", "m", "theta", "w2"],
        )
        for value in self.midas_fit.params.values():
            self.assertTrue(np.isfinite(value))

    def test_garch_parameters_are_recovered(self):
        fit = self.garch_fit
        self.assertLess(abs(fit.params["alpha"] - 0.06), 0.12)
        self.assertLess(abs(fit.params["beta"] - 0.90), 0.15)
        persistence = (fit.params["alpha"] + fit.params["beta"]
                       + fit.params["gamma"] / 2.0)
        self.assertLess(persistence, 1.0)
        self.assertGreater(persistence, 0.5)

    def test_log_likelihood_is_consistent(self):
        fit = self.midas_fit
        fitted_var = fit.df_fitted["fitted_var"].values
        residuals = fit.df_fitted["return"].values - fit.params["mu"]
        manual = -0.5 * np.sum(
            np.log(2 * np.pi) + np.log(fitted_var) + residuals ** 2 / fitted_var
        )
        self.assertAlmostEqual(manual, fit.llh, places=6)

    def test_bic_formula(self):
        fit = self.midas_fit
        expected = 2.0 * (-fit.llh) + len(fit.params) * np.log(len(fit.df_fitted))
        self.assertAlmostEqual(fit.bic, expected, places=8)
        self.assertAlmostEqual(fit.aic(), 2 * len(fit.params) - 2 * fit.llh)

    def test_fitted_frame(self):
        fit = self.midas_fit
        for column in ("tau", "g", "fitted_var", "residuals", "std_residuals"):
            self.assertIn(column, fit.df_fitted.columns)
        self.assertTrue(np.allclose(fit.df_fitted["fitted_var"],
                                    fit.tau * fit.g))
        self.assertEqual(len(fit.tau), len(fit.df_fitted))

    def test_standard_errors(self):
        summary = self.midas_fit.summary()
        self.assertEqual(
            list(summary.columns),
            ["Parameter", "Estimate", "Std_Error", "t_Statistic", "p_Value",
             "OPG_Std_Error", "OPG_t_Statistic", "OPG_p_Value"],
        )
        self.assertTrue(np.all(np.isfinite(summary["Std_Error"])))
        self.assertTrue(np.all(summary["Std_Error"] > 0))

    def test_predict_matches_recursion(self):
        fit = self.midas_fit
        params = fit.params
        tau_last = fit.tau[-1]
        g_last = fit.g[-1]
        y_last = fit.df_fitted["return"].iloc[-1]

        persistence = params["alpha"] + params["beta"] + params["gamma"] / 2.0
        omega = fit.variance_scale * (1.0 - persistence)
        z = (y_last - params["mu"]) / np.sqrt(tau_last)
        if z < 0:
            g_next = (omega + (params["alpha"] + params["gamma"]) * z ** 2
                      + params["beta"] * g_last)
        else:
            g_next = omega + params["alpha"] * z ** 2 + params["beta"] * g_last

        expected = [tau_last * g_next]
        for h in (2, 3):
            expected.append(
                tau_last * (omega + persistence ** (h - 1) * (g_next - omega))
            )

        got = fit.predict(horizon=[1, 2, 3])
        self.assertTrue(np.allclose(got, expected, rtol=1e-8, atol=1e-12))

    def test_predict_horizon_argument(self):
        fit = self.midas_fit
        self.assertEqual(len(fit.predict(horizon=5)), 5)
        self.assertEqual(len(fit.predict(horizon=[1, 10])), 2)
        with self.assertRaises(ValueError):
            fit.predict(horizon=0)
        with self.assertRaises(ValueError):
            fit.predict(horizon=[3], fcts_tau=np.array([1.0]))

    def test_variance_ratio(self):
        ratio = self.midas_fit.variance_ratio
        self.assertIsNotNone(ratio)
        self.assertTrue(np.isfinite(ratio))
        self.assertGreater(ratio, 0.0)

    def test_fit_is_deterministic(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            again = mf.fit_mfgarch(self.garch_data, y="return", K=0)
        self.assertEqual(again.params, self.garch_fit.params)

    def test_par_start_and_maxiter(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = mf.fit_mfgarch(
                self.garch_data, y="return", K=0,
                control={"par.start": [0.0, 0.05, 0.90, 0.05], "maxiter": 50},
            )
        self.assertEqual(len(fit.params), 4)
        self.assertTrue(np.isfinite(fit.llh))

    def test_multistart_is_reproducible(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = mf.fit_mfgarch(self.garch_data, y="return", K=0,
                               multi_start=True,
                               control={"n_starts": 2, "random_state": 3})
            b = mf.fit_mfgarch(self.garch_data, y="return", K=0,
                               multi_start=True,
                               control={"n_starts": 2, "random_state": 3})
        self.assertEqual(a.params, b.params)

    def test_two_covariates(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = mf.fit_mfgarch(
                self.two_data, y="return", x="nfci", K=6, low_freq="month",
                x_two="covariate2", K_two=4, low_freq_two="quarter",
            )
        for name in ("theta", "theta_two", "w2_two"):
            self.assertIn(name, fit.params)
            self.assertTrue(np.isfinite(fit.params[name]))

    def test_k_zero_ignores_covariate_with_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = mf.fit_mfgarch(self.midas_data, y="return", x="covariate",
                                 K=0, low_freq="period_start")
        self.assertIsNotNone(fit)
        self.assertTrue(any("K=0" in str(w.message) for w in caught))
        self.assertNotIn("theta", fit.params)


class TestOptimizer(unittest.TestCase):
    """Low level checks on the optimizer."""

    def test_penalty_is_graded(self):
        df = mf.simulate_simple_garch(200, seed=0)
        opt = MFGARCHOptimizer(df, "return", x="date", K=0, low_freq="date")
        feasible = np.array([0.0, 0.05, 0.90, 0.05])
        infeasible = np.array([0.0, 0.60, 0.60, 0.05])
        self.assertLess(opt.log_likelihood(feasible), 1e7)
        self.assertGreater(opt.log_likelihood(infeasible), 1e7)

    def test_standard_errors_are_finite(self):
        df = mf.simulate_simple_garch(300, seed=1)
        opt = MFGARCHOptimizer(df, "return", x="date", K=0, low_freq="date")
        params = np.array([0.0, 0.06, 0.90, 0.04])
        errors = opt.calculate_standard_errors(params)
        self.assertIn("robust", errors)
        self.assertIn("opg", errors)
        for name in ("alpha", "beta"):
            self.assertTrue(np.isfinite(errors["robust"][name]))
            self.assertTrue(np.isfinite(errors["opg"][name]))

    def test_scale_equivariance(self):
        # Multiplying the returns by 100 must not break the likelihood.
        df = mf.simulate_simple_garch(400, seed=2)
        df["return"] = df["return"] * 100.0
        opt = MFGARCHOptimizer(df, "return", x="date", K=0, low_freq="date")
        contrib = opt._loglik_contributions(np.array([0.0, 0.06, 0.90, 0.04]))
        self.assertIsNotNone(contrib)
        self.assertTrue(np.all(np.isfinite(contrib)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
