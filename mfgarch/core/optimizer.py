"""
GARCH-MIDAS Optimizer

This module contains the optimization routines for GARCH-MIDAS models.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, List, Tuple
from scipy.optimize import minimize, differential_evolution, OptimizeResult
from scipy.stats import t as t_dist, norm
import warnings

from ..utils.weighting import calculate_phi, calculate_tau


class MFGARCHOptimizer:
    """
    Optimizer for GARCH-MIDAS models
    
    This class handles the numerical optimization of GARCH-MIDAS model parameters
    using maximum likelihood estimation.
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
                 student_t: bool = False):
        """
        Initialize optimizer
        
        Parameters:
            data: Prepared data DataFrame
            y: Dependent variable name
            x: Covariate name
            K: Number of lags
            low_freq: Low frequency identifier
            gamma: Whether to use asymmetric GARCH
            weighting: Weighting scheme
            x_two: Second covariate name
            K_two: Second covariate lags
            low_freq_two: Second covariate frequency
            weighting_two: Second covariate weighting
            student_t: Whether to use Student-t innovations
        """
        self.data = data.copy()
        self.y = y
        self.x = x
        self.K = K
        self.low_freq = low_freq
        self.gamma = gamma
        self.weighting = weighting
        self.x_two = x_two
        self.K_two = K_two
        self.low_freq_two = low_freq_two
        self.weighting_two = weighting_two
        self.student_t = student_t
        
        # Prepare data arrays
        self.returns = self.data[y].values
        self.n_obs = len(self.returns)
        
        if K > 0 and x != "date":
            self.covariate = self.data[x].values
        else:
            self.covariate = None
            
        if self.x_two is not None:
            self.covariate_two = self.data[x_two].values
        else:
            self.covariate_two = None
        
        # Initialize parameter bounds and names
        self._setup_parameters()
    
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
        return dict(zip(self.param_names, params))
    
    def calculate_components(self, params: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate tau and g components
        
        Parameters:
            params: Parameter vector
            
        Returns:
            Tuple of (tau, g) arrays
        """
        param_dict = self._unpack_parameters(params)
        
        # Calculate long-term component
        if self.K == 0:
            tau = np.ones(self.n_obs)
        else:
            m = param_dict['m']
            theta = param_dict['theta']
            w1 = param_dict.get('w1', 1.0)
            w2 = param_dict['w2']
            
            tau = calculate_tau(
                covariate=self.covariate,
                m=m,
                theta=theta,
                w1=w1,
                w2=w2,
                K=self.K,
                weighting=self.weighting
            )
            
            # Add second covariate if present
            if self.x_two is not None:
                theta_two = param_dict['theta_two']
                w2_two = param_dict['w2_two']
                
                tau_two = calculate_tau(
                    covariate=self.covariate_two,
                    m=0,  # No intercept for second component
                    theta=theta_two,
                    w1=1.0,  # Always restricted for second covariate
                    w2=w2_two,
                    K=self.K_two,
                    weighting="beta.restricted"
                )
                
                # Multiply components
                tau = tau * tau_two
        
        # Calculate short-term component
        g = self._calculate_garch_component(params)
        
        return tau, g
    
    def _calculate_tau_only(self, params: np.ndarray) -> np.ndarray:
        """Calculate only the long-term component tau (avoid recursion)"""
        param_dict = self._unpack_parameters(params)
        
        # Calculate long-term component
        if self.K == 0:
            tau = np.ones(self.n_obs)
        else:
            m = param_dict['m']
            theta = param_dict['theta']
            w1 = param_dict.get('w1', 1.0)
            w2 = param_dict['w2']
            
            tau = calculate_tau(
                covariate=self.covariate,
                m=m,
                theta=theta,
                w1=w1,
                w2=w2,
                K=self.K,
                weighting=self.weighting
            )
            
            # Add second covariate if present
            if self.x_two is not None:
                theta_two = param_dict['theta_two']
                w2_two = param_dict['w2_two']
                
                tau_two = calculate_tau(
                    covariate=self.covariate_two,
                    m=0,  # No intercept for second component
                    theta=theta_two,
                    w1=1.0,  # Always restricted for second covariate
                    w2=w2_two,
                    K=self.K_two,
                    weighting="beta.restricted"
                )
                
                # Multiply components
                tau = tau * tau_two
        
        return tau
    
    def _calculate_garch_component(self, params: np.ndarray) -> np.ndarray:
        """Calculate GARCH component g_t"""
        param_dict = self._unpack_parameters(params)
        
        alpha = param_dict['alpha']
        beta = param_dict['beta']
        gamma = param_dict.get('gamma', 0.0)
        
        # Calculate omega (unconditional variance parameter)
        omega = 1 - alpha - beta - gamma/2
        
        if omega <= 0:
            return np.full(self.n_obs, 1e-6)  # Avoid negative variance
        
        # Initialize g
        g = np.zeros(self.n_obs)
        g[0] = omega / (1 - alpha - beta - gamma/2)  # Unconditional variance
        
        # Get centered returns for GARCH component
        mu = param_dict['mu']
        centered_returns = self.returns - mu
        
        # Calculate tau for standardization (avoid recursion)
        tau = self._calculate_tau_only(params)
        standardized_returns = centered_returns / np.sqrt(tau)
        
        # Calculate GARCH recursion
        for t in range(1, self.n_obs):
            prev_return = standardized_returns[t-1]
            
            if self.gamma and prev_return < 0:
                g[t] = omega + alpha * prev_return**2 + gamma * prev_return**2 + beta * g[t-1]
            else:
                g[t] = omega + alpha * prev_return**2 + beta * g[t-1]
            
            # Ensure positive variance
            g[t] = max(g[t], 1e-8)
        
        return g
    
    def log_likelihood(self, params: np.ndarray) -> float:
        """
        Calculate log-likelihood
        
        Parameters:
            params: Parameter vector
            
        Returns:
            Negative log-likelihood value
        """
        try:
            param_dict = self._unpack_parameters(params)
            
            # Check parameter constraints
            if not self._check_constraints(param_dict):
                return 1e10
            
            # Calculate components
            tau, g = self.calculate_components(params)
            
            # Calculate conditional variance
            sigma2 = tau * g
            
            # Avoid numerical issues
            sigma2 = np.maximum(sigma2, 1e-8)
            
            # Calculate standardized residuals
            mu = param_dict['mu']
            residuals = (self.returns - mu) / np.sqrt(sigma2)
            
            # Calculate log-likelihood
            if self.student_t:
                nu = param_dict['nu']
                llh = np.sum(
                    t_dist.logpdf(residuals, df=nu) - 0.5 * np.log(sigma2)
                )
            else:
                llh = -0.5 * np.sum(
                    np.log(2 * np.pi) + np.log(sigma2) + residuals**2
                )
            
            # Return negative log-likelihood for minimization
            return -llh
            
        except Exception as e:
            warnings.warn(f"Error in log-likelihood calculation: {str(e)}")
            return 1e10
    
    def _check_constraints(self, param_dict: Dict[str, float]) -> bool:
        """Check parameter constraints"""
        # GARCH stationarity constraint
        alpha = param_dict['alpha']
        beta = param_dict['beta']
        gamma = param_dict.get('gamma', 0.0)
        
        if alpha + beta + gamma/2 >= 1:
            return False
        
        # All parameters should be positive (except mu, m, theta)
        for name, value in param_dict.items():
            if name not in ['mu', 'm', 'theta', 'theta_two'] and value <= 0:
                return False
        
        # Student-t degrees of freedom
        if self.student_t and param_dict.get('nu', 3) <= 2:
            return False
        
        return True
    
    def _get_starting_values(self) -> np.ndarray:
        """Get starting values for optimization"""
        start_vals = []
        
        # Mean
        start_vals.append(np.mean(self.returns))
        
        # GARCH parameters
        start_vals.append(0.05)  # alpha
        start_vals.append(0.90)  # beta
        
        if self.gamma:
            start_vals.append(0.05)  # gamma
        
        # MIDAS parameters
        if self.K > 0:
            start_vals.append(0.0)   # m
            start_vals.append(0.1)   # theta
            
            if self.weighting == "beta.unrestricted":
                start_vals.append(1.0)  # w1
            
            start_vals.append(2.0)   # w2
        
        # Second covariate
        if self.x_two is not None:
            start_vals.append(0.05)  # theta_two
            start_vals.append(2.0)   # w2_two
        
        # Student-t
        if self.student_t:
            start_vals.append(5.0)   # nu
        
        return np.array(start_vals)
    
    def fit(self) -> OptimizeResult:
        """
        Fit the model using single optimization
        
        Returns:
            Optimization result
        """
        start_vals = self._get_starting_values()
        
        # Use L-BFGS-B with bounds
        result = minimize(
            fun=self.log_likelihood,
            x0=start_vals,
            method='L-BFGS-B',
            bounds=self.bounds,
            options={
                'maxiter': 1000,
                'ftol': 1e-9,
                'gtol': 1e-6
            }
        )
        
        # If optimization failed, try different method
        if not result.success:
            warnings.warn("L-BFGS-B optimization failed, trying SLSQP")
            result = minimize(
                fun=self.log_likelihood,
                x0=start_vals,
                method='SLSQP',
                bounds=self.bounds,
                options={'maxiter': 1000}
            )
        
        return result
    
    def fit_multistart(self, n_starts: int = 5) -> OptimizeResult:
        """
        Fit the model using multiple starting values
        
        Parameters:
            n_starts: Number of different starting values to try
            
        Returns:
            Best optimization result
        """
        best_result = None
        best_llh = np.inf
        
        for i in range(n_starts):
            # Generate random starting values
            if i == 0:
                start_vals = self._get_starting_values()
            else:
                start_vals = self._generate_random_start()
            
            try:
                result = minimize(
                    fun=self.log_likelihood,
                    x0=start_vals,
                    method='L-BFGS-B',
                    bounds=self.bounds,
                    options={
                        'maxiter': 1000,
                        'ftol': 1e-9,
                        'gtol': 1e-6
                    }
                )
                
                if result.fun < best_llh:
                    best_llh = result.fun
                    best_result = result
                    
            except Exception as e:
                warnings.warn(f"Optimization {i+1} failed: {str(e)}")
                continue
        
        if best_result is None:
            raise RuntimeError("All optimization attempts failed")
        
        return best_result
    
    def _generate_random_start(self) -> np.ndarray:
        """Generate random starting values within bounds"""
        start_vals = []
        
        for (lower, upper) in self.bounds:
            if lower == -np.inf:
                lower = -10
            if upper == np.inf:
                upper = 10
            
            val = np.random.uniform(lower, upper)
            start_vals.append(val)
        
        return np.array(start_vals)
    
    def calculate_robust_standard_errors(self, params: np.ndarray) -> Dict[str, float]:
        """
        Calculate robust (sandwich) standard errors
        
        Parameters:
            params: Estimated parameters
            
        Returns:
            Dictionary of robust standard errors
        """
        try:
            from scipy.optimize import approx_fprime
            
            # Calculate numerical Hessian
            eps = 1e-5
            hessian = np.zeros((len(params), len(params)))
            
            for i in range(len(params)):
                for j in range(len(params)):
                    params_ij = params.copy()
                    params_ij[i] += eps
                    params_ij[j] += eps
                    
                    params_i = params.copy()
                    params_i[i] += eps
                    
                    params_j = params.copy()
                    params_j[j] += eps
                    
                    hessian[i, j] = (
                        self.log_likelihood(params_ij) -
                        self.log_likelihood(params_i) -
                        self.log_likelihood(params_j) +
                        self.log_likelihood(params)
                    ) / (eps**2)
            
            # Calculate robust covariance matrix
            try:
                inv_hessian = np.linalg.inv(hessian)
                std_errors = np.sqrt(np.diag(inv_hessian))
                
                return dict(zip(self.param_names, std_errors))
                
            except np.linalg.LinAlgError:
                warnings.warn("Could not calculate robust standard errors - Hessian is singular")
                return {name: np.nan for name in self.param_names}
                
        except Exception as e:
            warnings.warn(f"Error calculating robust standard errors: {str(e)}")
            return {name: np.nan for name in self.param_names} 