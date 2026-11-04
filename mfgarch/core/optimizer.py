"""
GARCH-MIDAS Optimizer

This module contains the optimization routines for GARCH-MIDAS models.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, List, Tuple
from scipy.optimize import minimize, OptimizeResult
from scipy.stats import t as t_dist
import warnings

from ..utils.weighting import calculate_tau

# Value returned by the objective when the parameters leave the feasible set.
# It is graded (not flat) so that L-BFGS-B still sees a descent direction.
_PENALTY_BASE = 1e8


class MFGARCHOptimizer:
    """
    Optimizer for GARCH-MIDAS models

    This class handles the numerical optimization of GARCH-MIDAS model
    parameters using maximum likelihood estimation.
    """

    def __init__(self,
                 data: pd.DataFrame,
                 y: str,
                 x: Optional[str] = None,
                 K: int = 0,
                 low_freq: str = "date",
                 gamma: bool = True,
                 weighting: str = "beta.restricted",
                 x_two: Optional[str] = None,
                 K_two: Optional[int] = None,
                 low_freq_two: Optional[str] = None,
                 weighting_two: Optional[str] = None,
                 student_t: bool = False,
                 start_values: Optional[Any] = None,
                 maxiter: int = 1000):
        """
        Initialize optimizer

        Parameters:
            data: Prepared data DataFrame
            y: Dependent variable name
            x: Covariate name
            K: Number of lags (in low-frequency periods)
            low_freq: Column identifying the low-frequency period of each row
            gamma: Whether to use asymmetric GARCH
            weighting: Weighting scheme
            x_two: Second covariate name
            K_two: Second covariate lags
            low_freq_two: Second covariate frequency
            weighting_two: Second covariate weighting
            student_t: Whether to use Student-t innovations
            start_values: Optional dict or array of starting values
            maxiter: Maximum number of optimizer iterations
        """
        self.data = data.copy()
        self.y = y
        self.x = x
        self.K = int(K)
        self.low_freq = low_freq
        self.gamma = gamma
        self.weighting = weighting
        self.x_two = x_two
        self.K_two = int(K_two) if K_two else 0
        self.low_freq_two = low_freq_two
        self.weighting_two = weighting_two or "beta.restricted"
        self.student_t = student_t
        self.maxiter = maxiter
        self._user_start = start_values

        # Prepare data arrays
        self.returns = np.asarray(self.data[y].values, dtype=float)
        self.n_obs = len(self.returns)

        # Long-term component: the covariate lives on the high-frequency grid
        # while `periods` gives the low-frequency period of every observation.
        if self.K > 0:
            if x is None or x == "date":
                raise ValueError(
                    "A covariate column is required when K > 0; 'date' is not "
                    "a valid covariate."
                )
            self.covariate = np.asarray(self.data[x].values, dtype=float)
            self.periods = self.data[low_freq].values
        else:
            self.covariate = None
            self.periods = None

        if self.x_two is not None:
            self.covariate_two = np.asarray(self.data[x_two].values, dtype=float)
            self.periods_two = self.data[low_freq_two].values
        else:
            self.covariate_two = None
            self.periods_two = None

        # Level of g: for K = 0 there is no tau, so g carries the unconditional
        # variance directly. Anchoring it to the sample variance makes the
        # model scale-equivariant instead of silently assuming unit variance.
        self.variance_scale = float(np.var(self.returns)) if self.K == 0 else 1.0
        if not np.isfinite(self.variance_scale) or self.variance_scale <= 0:
            self.variance_scale = 1.0

        # Initialize parameter bounds and names
        self._setup_parameters()

    # ------------------------------------------------------------------
    # Parameter bookkeeping
    # ------------------------------------------------------------------
    def _setup_parameters(self):
        """Setup parameter names and bounds"""
        self.param_names = []
        self.bounds = []

        # Mean parameter
        self.param_names.append('mu')
        self.bounds.append((-10, 10))

        # GARCH parameters
        self.param_names.append('alpha')
        self.bounds.append((1e-6, 0.999))

        self.param_names.append('beta')
        self.bounds.append((1e-6, 0.999))

        if self.gamma:
            self.param_names.append('gamma')
            self.bounds.append((1e-6, 0.999))

        # MIDAS parameters
        if self.K > 0:
            self.param_names.append('m')
            self.bounds.append((-10, 10))

            self.param_names.append('theta')
            self.bounds.append((-10, 10))

            if self.weighting == "beta.unrestricted":
                self.param_names.append('w1')
                self.bounds.append((1e-3, 50))

            self.param_names.append('w2')
            self.bounds.append((1e-3, 50))

        # Second covariate parameters
        if self.x_two is not None:
            self.param_names.append('theta_two')
            self.bounds.append((-10, 10))

            self.param_names.append('w2_two')
            self.bounds.append((1e-3, 50))

        # Student-t parameter
        if self.student_t:
            self.param_names.append('nu')
            self.bounds.append((2.1, 50))

    def get_parameter_names(self) -> List[str]:
        """Get list of parameter names"""
        return self.param_names.copy()

    def _unpack_parameters(self, params: np.ndarray) -> Dict[str, float]:
        """Unpack parameter vector into dictionary"""
        return dict(zip(self.param_names, np.asarray(params, dtype=float)))

    # ------------------------------------------------------------------
    # Model components
    # ------------------------------------------------------------------
    def calculate_components(self,
                             params: np.ndarray,
                             tau: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate tau and g components

        Parameters:
            params: Parameter vector
            tau: Pre-computed long-term component (optional, avoids recomputation)

        Returns:
            Tuple of (tau, g) arrays
        """
        if tau is None:
            tau = self._calculate_tau_only(params)

        g = self._calculate_garch_component(params, tau=tau)

        return tau, g

    def _calculate_tau_only(self, params: np.ndarray) -> np.ndarray:
        """Calculate only the long-term component tau"""
        param_dict = self._unpack_parameters(params)

        if self.K == 0:
            return np.ones(self.n_obs)

        tau = calculate_tau(
            covariate=self.covariate,
            m=param_dict['m'],
            theta=param_dict['theta'],
            w1=param_dict.get('w1', 1.0),
            w2=param_dict['w2'],
            K=self.K,
            weighting=self.weighting,
            low_freq=self.periods,
        )

        if self.x_two is not None:
            tau_two = calculate_tau(
                covariate=self.covariate_two,
                m=0.0,  # No intercept for the second component
                theta=param_dict['theta_two'],
                w1=1.0,  # Always restricted for the second covariate
                w2=param_dict['w2_two'],
                K=self.K_two,
                weighting=self.weighting_two,
                low_freq=self.periods_two,
            )
            tau = tau * tau_two

        return tau

    def _calculate_garch_component(self,
                                   params: np.ndarray,
                                   tau: Optional[np.ndarray] = None) -> np.ndarray:
        """Calculate the short-term component g_t"""
        param_dict = self._unpack_parameters(params)

        alpha = param_dict['alpha']
        beta = param_dict['beta']
        gamma = param_dict.get('gamma', 0.0)

        # The recursion is written for a component with unit unconditional
        # mean; `omega` is scaled so that E[g] equals the level of the series.
        persistence = alpha + beta + gamma / 2.0
        omega = self.variance_scale * (1.0 - persistence)

        if omega <= 0:
            return np.full(self.n_obs, 1e-8)

        mu = param_dict['mu']
        centered_returns = self.returns - mu

        if tau is None:
            tau = self._calculate_tau_only(params)
        standardized_returns = centered_returns / np.sqrt(tau)

        g = np.empty(self.n_obs, dtype=float)
        g[0] = self.variance_scale

        for t in range(1, self.n_obs):
            prev = standardized_returns[t - 1]
            prev_sq = prev * prev

            if self.gamma and prev < 0:
                g[t] = omega + (alpha + gamma) * prev_sq + beta * g[t - 1]
            else:
                g[t] = omega + alpha * prev_sq + beta * g[t - 1]

            if g[t] < 1e-10:
                g[t] = 1e-10

        return g

    # ------------------------------------------------------------------
    # Likelihood
    # ------------------------------------------------------------------
    def _loglik_contributions(self, params: np.ndarray) -> Optional[np.ndarray]:
        """
        Per-observation log-likelihood contributions.

        Returns None when the parameter vector is infeasible or the recursion
        produced non-finite values.
        """
        param_dict = self._unpack_parameters(params)

        if not self._check_constraints(param_dict):
            return None

        try:
            tau, g = self.calculate_components(params)
            sigma2 = tau * g
        except (ValueError, FloatingPointError):
            return None

        if not np.all(np.isfinite(sigma2)) or np.any(sigma2 <= 0):
            return None

        residuals = (self.returns - param_dict['mu']) / np.sqrt(sigma2)

        if self.student_t:
            nu = param_dict['nu']
            contrib = t_dist.logpdf(residuals, df=nu) - 0.5 * np.log(sigma2)
        else:
            contrib = -0.5 * (np.log(2 * np.pi) + np.log(sigma2) + residuals ** 2)

        if not np.all(np.isfinite(contrib)):
            return None

        return contrib

    def _stationarity_violation(self, params: np.ndarray) -> float:
        """How far the GARCH stationarity constraint is violated (0 if ok)."""
        param_dict = self._unpack_parameters(params)
        persistence = (param_dict['alpha'] + param_dict['beta']
                       + param_dict.get('gamma', 0.0) / 2.0)
        return max(0.0, persistence - 0.999)

    def _penalty(self, params: np.ndarray) -> float:
        """Graded penalty for infeasible parameter vectors."""
        scale = 1.0 + float(np.sum(np.abs(params)))
        return _PENALTY_BASE * (1.0 + 100.0 * self._stationarity_violation(params)) * scale

    def log_likelihood(self, params: np.ndarray) -> float:
        """
        Negative log-likelihood (the objective minimised by `fit`).

        Parameters:
            params: Parameter vector

        Returns:
            Negative log-likelihood value
        """
        contrib = self._loglik_contributions(params)
        if contrib is None:
            return self._penalty(params)
        return -float(np.sum(contrib))

    def _check_constraints(self, param_dict: Dict[str, float]) -> bool:
        """Check parameter constraints"""
        values = np.asarray(list(param_dict.values()), dtype=float)
        if not np.all(np.isfinite(values)):
            return False

        alpha = param_dict['alpha']
        beta = param_dict['beta']
        gamma = param_dict.get('gamma', 0.0)

        if alpha + beta + gamma / 2 >= 1:
            return False

        if self.student_t and param_dict.get('nu', 3) <= 2:
            return False

        return True

    # ------------------------------------------------------------------
    # Starting values
    # ------------------------------------------------------------------
    def _get_starting_values(self) -> np.ndarray:
        """Get starting values for optimization"""
        if self._user_start is not None:
            if isinstance(self._user_start, dict):
                start = [self._user_start.get(name, 0.0) for name in self.param_names]
                start = np.asarray(start, dtype=float)
            else:
                start = np.asarray(self._user_start, dtype=float)
            if len(start) != len(self.param_names):
                raise ValueError(
                    "par.start has %d entries but the model has %d parameters."
                    % (len(start), len(self.param_names))
                )
            return np.clip(start, [b[0] for b in self.bounds], [b[1] for b in self.bounds])

        start = []

        # Mean
        start.append(float(np.mean(self.returns)))

        # GARCH parameters
        start.append(0.05)   # alpha
        start.append(0.90)   # beta

        if self.gamma:
            start.append(0.05)  # gamma

        # MIDAS parameters: the intercept pins down the level of tau, so start
        # it at the log of the sample variance (clipped to the parameter box).
        if self.K > 0:
            var_y = float(np.var(self.returns))
            if not np.isfinite(var_y) or var_y <= 0:
                var_y = 1.0
            m0 = float(np.clip(np.log(var_y), -9.5, 9.5))
            start.append(m0)     # m
            start.append(0.1)    # theta

            if self.weighting == "beta.unrestricted":
                start.append(1.0)  # w1

            start.append(2.0)    # w2

        # Second covariate
        if self.x_two is not None:
            start.append(0.05)   # theta_two
            start.append(2.0)    # w2_two

        # Student-t
        if self.student_t:
            start.append(5.0)    # nu

        return np.asarray(start, dtype=float)

    def _generate_random_start(self,
                               rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Generate a random, feasible starting vector."""
        rng = rng if rng is not None else np.random.default_rng()

        values = {}

        values['mu'] = float(np.mean(self.returns)
                             + rng.normal(0.0, 0.1 * (np.std(self.returns) + 1e-8)))

        alpha = rng.uniform(0.01, 0.15)
        beta = rng.uniform(0.70, 0.98)
        gamma = rng.uniform(1e-3, 0.20) if self.gamma else 0.0

        persistence = alpha + beta + gamma / 2.0
        if persistence > 0.99:
            shrink = 0.99 / persistence
            alpha *= shrink
            beta *= shrink
            gamma *= shrink

        values['alpha'] = alpha
        values['beta'] = beta
        if self.gamma:
            values['gamma'] = max(gamma, 1e-6)

        if self.K > 0:
            var_y = float(np.var(self.returns))
            m0 = np.log(var_y) if (np.isfinite(var_y) and var_y > 0) else 0.0
            values['m'] = float(np.clip(m0 + rng.normal(0, 0.5), -9.5, 9.5))
            values['theta'] = float(rng.uniform(-0.5, 0.5))
            if self.weighting == "beta.unrestricted":
                values['w1'] = float(rng.uniform(1.0, 3.0))
            values['w2'] = float(rng.uniform(1.1, 5.0))

        if self.x_two is not None:
            values['theta_two'] = float(rng.uniform(-0.3, 0.3))
            values['w2_two'] = float(rng.uniform(1.1, 5.0))

        if self.student_t:
            values['nu'] = float(rng.uniform(3.0, 15.0))

        vec = np.array([values[name] for name in self.param_names], dtype=float)
        lower = np.array([b[0] for b in self.bounds], dtype=float)
        upper = np.array([b[1] for b in self.bounds], dtype=float)
        return np.clip(vec, lower, upper)

    # ------------------------------------------------------------------
    # Optimization
    # ------------------------------------------------------------------
    def _minimize(self, x0: np.ndarray) -> OptimizeResult:
        """Run L-BFGS-B, falling back to SLSQP."""
        result = minimize(
            fun=self.log_likelihood,
            x0=x0,
            method='L-BFGS-B',
            bounds=self.bounds,
            options={
                'maxiter': self.maxiter,
                'ftol': 1e-12,
                'gtol': 1e-8,
                'maxls': 50,
            },
        )

        if (not result.success) or (not np.isfinite(result.fun)) or result.fun >= _PENALTY_BASE:
            alt = minimize(
                fun=self.log_likelihood,
                x0=x0,
                method='SLSQP',
                bounds=self.bounds,
                options={'maxiter': self.maxiter, 'ftol': 1e-9},
            )
            if np.isfinite(alt.fun) and alt.fun < result.fun:
                result = alt

        # Numerical optimisers may overshoot the box by a hair
        result.x = np.clip(result.x,
                           [b[0] for b in self.bounds],
                           [b[1] for b in self.bounds])
        return result

    def fit(self) -> OptimizeResult:
        """
        Fit the model using a single optimization run

        Returns:
            Optimization result
        """
        result = self._minimize(self._get_starting_values())
        self._warn_if_bad(result)
        return result

    def fit_multistart(self,
                       n_starts: int = 5,
                       random_state: Optional[int] = None) -> OptimizeResult:
        """
        Fit the model using multiple starting values

        Parameters:
            n_starts: Number of different starting values to try
            random_state: Seed for the random starting values (reproducible)

        Returns:
            Best optimization result
        """
        rng = np.random.default_rng(random_state)

        best_result = None
        best_fun = np.inf

        for i in range(max(1, n_starts)):
            if i == 0:
                start_vals = self._get_starting_values()
            else:
                start_vals = self._generate_random_start(rng)

            try:
                result = self._minimize(start_vals)
            except Exception as exc:  # pragma: no cover - defensive
                warnings.warn("Optimization %d failed: %s" % (i + 1, exc))
                continue

            if np.isfinite(result.fun) and result.fun < best_fun:
                best_fun = result.fun
                best_result = result

        if best_result is None:
            raise RuntimeError("All optimization attempts failed")

        self._warn_if_bad(best_result)
        return best_result

    def _warn_if_bad(self, result: OptimizeResult) -> None:
        """Warn when the optimizer did not find a usable optimum."""
        if not np.isfinite(result.fun) or result.fun >= _PENALTY_BASE:
            warnings.warn(
                "The optimizer did not find a feasible optimum. Check the "
                "scaling of the returns and the MIDAS parameters."
            )
        elif not result.success:
            warnings.warn(
                "The optimizer stopped early: %s" % getattr(result, 'message', '')
            )

    # ------------------------------------------------------------------
    # Standard errors
    # ------------------------------------------------------------------
    def _step_sizes(self, params: np.ndarray) -> np.ndarray:
        """Relative finite-difference steps (scale-free)."""
        return 1e-5 * np.maximum(1.0, np.abs(params))

    def _nll(self, params: np.ndarray) -> Optional[float]:
        """Negative log-likelihood without the penalty, None if infeasible."""
        contrib = self._loglik_contributions(params)
        if contrib is None:
            return None
        return -float(np.sum(contrib))

    def _scores(self, params: np.ndarray) -> Optional[np.ndarray]:
        """
        Score matrix: s[t, j] = d loglik_t / d theta_j (n_obs x n_params).
        """
        base = self._loglik_contributions(params)
        if base is None:
            return None

        p = len(params)
        steps = self._step_sizes(params)
        scores = np.zeros((self.n_obs, p), dtype=float)

        for j in range(p):
            h = steps[j]
            plus = params.copy()
            minus = params.copy()
            plus[j] += h
            minus[j] -= h

            c_plus = self._loglik_contributions(plus)
            c_minus = self._loglik_contributions(minus)

            if c_plus is not None and c_minus is not None:
                scores[:, j] = (c_plus - c_minus) / (2.0 * h)
                continue

            # One-sided fallback near a boundary
            if c_minus is not None:
                scores[:, j] = (base - c_minus) / h
            elif c_plus is not None:
                scores[:, j] = (c_plus - base) / h
            else:
                return None

        if not np.all(np.isfinite(scores)):
            return None

        return scores

    def _hessian(self, params: np.ndarray) -> Optional[np.ndarray]:
        """Central finite-difference Hessian of the negative log-likelihood."""
        p = len(params)
        steps = self._step_sizes(params)
        f0 = self._nll(params)
        if f0 is None:
            return None

        hessian = np.zeros((p, p), dtype=float)

        for i in range(p):
            hi = steps[i]
            for j in range(i, p):
                hj = steps[j]

                if i == j:
                    plus = params.copy()
                    minus = params.copy()
                    plus[i] += hi
                    minus[i] -= hi
                    f_plus = self._nll(plus)
                    f_minus = self._nll(minus)
                    if f_plus is None or f_minus is None:
                        return None
                    hessian[i, i] = (f_plus - 2.0 * f0 + f_minus) / (hi ** 2)
                    continue

                pp = params.copy()
                pm = params.copy()
                mp = params.copy()
                mm = params.copy()
                pp[i] += hi
                pp[j] += hj
                pm[i] += hi
                pm[j] -= hj
                mp[i] -= hi
                mp[j] += hj
                mm[i] -= hi
                mm[j] -= hj

                f_pp = self._nll(pp)
                f_pm = self._nll(pm)
                f_mp = self._nll(mp)
                f_mm = self._nll(mm)

                if None in (f_pp, f_pm, f_mp, f_mm):
                    return None

                value = (f_pp - f_pm - f_mp + f_mm) / (4.0 * hi * hj)
                hessian[i, j] = value
                hessian[j, i] = value

        return hessian

    @staticmethod
    def _hac_meat(scores: np.ndarray,
                  lag: Optional[int] = None) -> np.ndarray:
        """
        Newey-West (Bartlett) HAC estimator of the outer product of scores.
        """
        n_obs = scores.shape[0]

        if lag is None:
            lag = int(np.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))
        lag = int(max(0, min(lag, n_obs - 1)))

        meat = scores.T @ scores
        for ell in range(1, lag + 1):
            weight = 1.0 - ell / (lag + 1.0)
            gamma = scores[ell:].T @ scores[:-ell]
            meat += weight * (gamma + gamma.T)

        return meat

    def calculate_standard_errors(self, params: np.ndarray) -> Dict[str, Dict[str, float]]:
        """
        Calculate standard errors.

        Returns a dictionary with two sets of errors:

        * ``robust``: sandwich estimator A^-1 B A^-1 where A is the Hessian of
          the negative log-likelihood and B is the Newey-West HAC estimator of
          the outer product of the per-observation scores.
        * ``opg``: Bollerslev-Wooldridge estimator (S'S)^-1, which needs no
          second derivatives.

        Parameters:
            params: Estimated parameters

        Returns:
            Dictionary with 'robust' and 'opg' mappings param -> standard error
        """
        params = np.asarray(params, dtype=float)
        empty = {'robust': {name: np.nan for name in self.param_names},
                 'opg': {name: np.nan for name in self.param_names}}

        scores = self._scores(params)
        if scores is None:
            warnings.warn("Could not compute the score matrix; standard errors are NaN.")
            return empty

        meat_opg = scores.T @ scores

        # OPG / Bollerslev-Wooldridge
        try:
            opg_cov = np.linalg.pinv(meat_opg)
            opg_se = np.sqrt(np.clip(np.diag(opg_cov), 0.0, None))
            if not np.all(np.isfinite(opg_se)):
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            opg_se = np.full(len(params), np.nan)
            warnings.warn("OPG covariance matrix is singular; OPG standard errors are NaN.")

        # Sandwich with HAC meat
        hessian = self._hessian(params)
        if hessian is None:
            warnings.warn("Could not compute the Hessian; robust standard errors are NaN.")
            robust_se = np.full(len(params), np.nan)
        else:
            try:
                eigenvalues = np.linalg.eigvalsh(hessian)
                if eigenvalues.min() <= 0:
                    warnings.warn(
                        "The Hessian is not positive definite; using a "
                        "pseudo-inverse for the robust standard errors."
                    )
                bread = np.linalg.pinv(hessian)
                meat = self._hac_meat(scores)
                cov = bread @ meat @ bread
                robust_se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
                if not np.all(np.isfinite(robust_se)):
                    raise np.linalg.LinAlgError
            except np.linalg.LinAlgError:
                robust_se = np.full(len(params), np.nan)
                warnings.warn("Robust covariance matrix is singular; standard errors are NaN.")

        return {
            'robust': dict(zip(self.param_names, robust_se)),
            'opg': dict(zip(self.param_names, opg_se)),
        }

    def calculate_robust_standard_errors(self, params: np.ndarray) -> Dict[str, float]:
        """
        Backwards-compatible wrapper returning the robust (sandwich) errors.
        """
        return self.calculate_standard_errors(params)['robust']
