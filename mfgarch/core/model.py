"""
GARCH-MIDAS Model Class

This module contains the main MFGARCHModel class that represents
a fitted GARCH-MIDAS model with methods for prediction and visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, Dict, List, Union
from scipy import stats


class MFGARCHModel:
    """
    GARCH-MIDAS Model Class
    
    A fitted GARCH-MIDAS model with methods for prediction, 
    summary statistics, and visualization.
    
    Attributes:
        params (Dict[str, float]): Estimated parameters
        tau (np.ndarray): Fitted long-term component
        g (np.ndarray): Fitted short-term component  
        df_fitted (pd.DataFrame): DataFrame with fitted values and residuals
        K (int): Lag length in long-term component
        weighting_scheme (str): Weighting scheme used
        llh (float): Log-likelihood value
        bic (float): BIC value
        y (str): Name of dependent variable
        x (str): Name of covariate
        low_freq (str): Low frequency identifier
        gamma (bool): Whether asymmetric GARCH is used
        variance_ratio (float): Calculated variance ratio
        rob_std_err (Dict[str, float]): Robust standard errors
        summary_df (pd.DataFrame): Summary statistics table
    """
    
    def __init__(self, 
                 params: Dict[str, float],
                 tau: np.ndarray,
                 g: np.ndarray,
                 df_fitted: pd.DataFrame,
                 K: int,
                 weighting_scheme: str,
                 llh: float,
                 bic: float,
                 y: str,
                 x: Optional[str] = None,
                 low_freq: str = 'date',
                 gamma: bool = True,
                 variance_ratio: Optional[float] = None,
                 rob_std_err: Optional[Dict[str, float]] = None,
                 **kwargs):
        """
        Initialize MFGARCHModel
        
        Parameters:
            params: Dictionary of estimated parameters
            tau: Long-term component values
            g: Short-term component values
            df_fitted: DataFrame with fitted values
            K: Lag length
            weighting_scheme: Weighting scheme used
            llh: Log-likelihood value
            bic: BIC value
            y: Dependent variable name
            x: Covariate name
            low_freq: Low frequency identifier
            gamma: Whether asymmetric GARCH is used
            variance_ratio: Variance ratio
            rob_std_err: Robust standard errors
        """
        self.params = params
        self.tau = tau
        self.g = g
        self.df_fitted = df_fitted
        self.K = K
        self.weighting_scheme = weighting_scheme
        self.llh = llh
        self.bic = bic
        self.y = y
        self.x = x
        self.low_freq = low_freq
        self.gamma = gamma
        self.variance_ratio = variance_ratio
        self.rob_std_err = rob_std_err or {}
        self.opg_std_err = {}

        # Store additional attributes
        for key, value in kwargs.items():
            setattr(self, key, value)
            
        # Create summary DataFrame
        self._create_summary()
    
    def _create_summary(self):
        """Create summary statistics DataFrame"""
        param_names = list(self.params.keys())
        estimates = list(self.params.values())

        # Standard errors (use robust sandwich errors if available)
        std_errors = [self.rob_std_err.get(name, np.nan) for name in param_names]
        opg_errors = [self.opg_std_err.get(name, np.nan) for name in param_names]

        dof = max(len(self.df_fitted) - len(param_names), 1)

        def t_and_p(est, se):
            if se is not None and np.isfinite(se) and se > 0:
                t_stat = est / se
                p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=dof))
                return t_stat, p_val
            return np.nan, np.nan

        t_stats, p_values = [], []
        opg_t, opg_p = [], []
        for est, se, se_opg in zip(estimates, std_errors, opg_errors):
            t_stat, p_val = t_and_p(est, se)
            t_stats.append(t_stat)
            p_values.append(p_val)
            t_opg, p_opg = t_and_p(est, se_opg)
            opg_t.append(t_opg)
            opg_p.append(p_opg)

        self.summary_df = pd.DataFrame({
            'Parameter': param_names,
            'Estimate': estimates,
            'Std_Error': std_errors,
            't_Statistic': t_stats,
            'p_Value': p_values,
            'OPG_Std_Error': opg_errors,
            'OPG_t_Statistic': opg_t,
            'OPG_p_Value': opg_p,
        })
    
    def __repr__(self) -> str:
        """String representation of the model"""
        return f"MFGARCHModel(K={self.K}, weighting='{self.weighting_scheme}', llh={self.llh:.4f})"
    
    def __str__(self) -> str:
        """Detailed string representation"""
        output = []
        output.append("GARCH-MIDAS Model Results")
        output.append("=" * 40)
        output.append(f"Dependent variable: {self.y}")
        if self.x:
            output.append(f"Covariate: {self.x}")
        output.append(f"Low frequency: {self.low_freq}")
        output.append(f"Lag length (K): {self.K}")
        output.append(f"Weighting scheme: {self.weighting_scheme}")
        output.append(f"Asymmetric GARCH: {self.gamma}")
        output.append(f"Log-likelihood: {self.llh:.4f}")
        output.append(f"BIC: {self.bic:.4f}")
        if self.variance_ratio is not None and np.isfinite(self.variance_ratio):
            output.append(f"Variance ratio: {self.variance_ratio:.4f}")
        output.append("")
        output.append("Parameter Estimates:")
        output.append(str(self.summary_df.round(4)))
        
        return "\n".join(output)
    
    def summary(self) -> pd.DataFrame:
        """Return summary statistics table"""
        return self.summary_df.copy()
    
    def plot(self, figsize: tuple = (12, 8), save_path: Optional[str] = None):
        """
        Plot fitted components
        
        Parameters:
            figsize: Figure size tuple
            save_path: Path to save plot (optional)
        """
        if self.K == 0:
            # Simple GARCH plot
            fig, ax = plt.subplots(figsize=figsize)
            dates = (self.df_fitted['date'] if 'date' in self.df_fitted.columns
                     else range(len(self.df_fitted)))
            ax.plot(dates, np.sqrt(self.g), 'b-', label='sqrt(g)')
            ax.set_xlabel('Time')
            ax.set_ylabel('Volatility')
            ax.set_title('GARCH Volatility')
            ax.legend()
        else:
            # GARCH-MIDAS plot
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
            
            # Aggregate by low frequency for cleaner plotting
            if self.low_freq in self.df_fitted.columns:
                df_agg = self.df_fitted.groupby(self.low_freq).agg({
                    'tau': 'mean',
                    'g': 'mean'
                }).reset_index()
                x_vals = df_agg[self.low_freq]
            else:
                df_agg = self.df_fitted.copy()
                x_vals = range(len(df_agg))
            
            # Plot combined volatility
            ax1.plot(x_vals, np.sqrt(df_agg['tau'] * df_agg['g']), 'b-', 
                    label='sqrt(τ × g)', linewidth=1.5)
            ax1.plot(x_vals, np.sqrt(df_agg['tau']), 'r-', 
                    label='sqrt(τ)', linewidth=1.5)
            ax1.set_ylabel('Volatility')
            ax1.set_title('GARCH-MIDAS Components')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot short-term component
            ax2.plot(x_vals, np.sqrt(df_agg['g']), 'g-', 
                    label='sqrt(g)', linewidth=1.5)
            ax2.set_xlabel('Time')
            ax2.set_ylabel('Short-term Vol')
            ax2.set_title('Short-term GARCH Component')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def predict(self,
                horizon: Union[int, List[int]] = 10,
                fcts_tau: Optional[np.ndarray] = None,
                y_last: Optional[float] = None,
                cond_var: Optional[float] = None,
                cond_tau: Optional[float] = None) -> np.ndarray:
        """
        Generate multi-step ahead variance forecasts

        The short-term component follows

            g_{t+1} = omega + (alpha + gamma * 1[z_t < 0]) * z_t^2 + beta * g_t
            g_{t+h} = omega + phi^(h-1) * (g_{t+1} - omega),  phi = alpha + beta + gamma/2

        and the variance forecast is tau_{t+h} * g_{t+h}.

        Parameters:
            horizon: Forecast horizon(s), starting at 1
            fcts_tau: Forecasts of the long-term component tau (optional). If
                not supplied, tau is held at its last observed value.
            y_last: Last observed return (optional)
            cond_var: Last observed short-term component g (optional)
            cond_tau: Last observed long-term component tau (optional)

        Returns:
            Array of variance forecasts
        """
        if isinstance(horizon, (int, np.integer)):
            if int(horizon) < 1:
                raise ValueError("Forecast horizons start at 1.")
            horizon = list(range(1, int(horizon) + 1))
        else:
            horizon = [int(h) for h in horizon]

        if len(horizon) == 0:
            raise ValueError("Forecast horizons start at 1.")
        if min(horizon) < 1:
            raise ValueError("Forecast horizons start at 1.")

        max_h = max(horizon)

        if cond_var is None:
            cond_var = float(self.g[-1])

        if cond_tau is None:
            cond_tau = float(self.tau[-1])

        if fcts_tau is None:
            fcts_tau = np.full(max_h, cond_tau)
        else:
            fcts_tau = np.asarray(fcts_tau, dtype=float).ravel()
            if len(fcts_tau) < max_h:
                raise ValueError(
                    "fcts_tau has %d entries but horizon %d was requested."
                    % (len(fcts_tau), max_h)
                )

        if y_last is None:
            y_last = float(self.df_fitted[self.y].iloc[-1])

        mu = self.params.get('mu', 0.0)
        alpha = self.params['alpha']
        beta = self.params['beta']
        gamma = self.params.get('gamma', 0.0)

        persistence = alpha + beta + gamma / 2.0

        # Level of g: 1 when tau carries the variance level (K > 0), the
        # sample variance for a plain GARCH (K = 0).
        level = getattr(self, 'variance_scale', None)
        if level is None:
            level = 1.0 if self.K > 0 else float(np.mean(self.g))
        omega = level * (1.0 - persistence)

        # Standardized last return and the one-step ahead g
        z_last = (y_last - mu) / np.sqrt(cond_tau)
        z_sq = z_last ** 2

        if z_last < 0:
            g_next = omega + (alpha + gamma) * z_sq + beta * cond_var
        else:
            g_next = omega + alpha * z_sq + beta * cond_var

        forecasts = []
        for h in horizon:
            if h == 1:
                g_h = g_next
            else:
                g_h = omega + persistence ** (h - 1) * (g_next - omega)

            forecasts.append(fcts_tau[h - 1] * g_h)

        return np.array(forecasts)
    
    def residuals(self, standardized: bool = True) -> np.ndarray:
        """
        Calculate model residuals
        
        Parameters:
            standardized: Whether to return standardized residuals
            
        Returns:
            Array of residuals
        """
        if 'residuals' in self.df_fitted.columns:
            residuals = self.df_fitted['residuals'].values
        else:
            # Calculate residuals
            mu = self.params.get('mu', 0)
            returns = self.df_fitted[self.y].values
            residuals = returns - mu
        
        if standardized:
            # Standardize by fitted volatility
            fitted_vol = np.sqrt(self.tau * self.g)
            residuals = residuals / fitted_vol
        
        return residuals
    
    def aic(self) -> float:
        """Calculate Akaike Information Criterion"""
        k = len(self.params)  # Number of parameters
        return 2 * k - 2 * self.llh
    
    def diagnostic_plots(self, figsize: tuple = (15, 10)):
        """
        Generate diagnostic plots for model validation
        
        Parameters:
            figsize: Figure size tuple
        """
        residuals = self.residuals(standardized=True)
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        # Standardized residuals
        axes[0, 0].plot(residuals)
        axes[0, 0].set_title('Standardized Residuals')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Squared standardized residuals
        axes[0, 1].plot(residuals**2)
        axes[0, 1].set_title('Squared Standardized Residuals')
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Q-Q plot
        stats.probplot(residuals, dist="norm", plot=axes[0, 2])
        axes[0, 2].set_title('Q-Q Plot')
        
        # Histogram of residuals
        axes[1, 0].hist(residuals, bins=50, density=True, alpha=0.7)
        x_norm = np.linspace(residuals.min(), residuals.max(), 100)
        axes[1, 0].plot(x_norm, stats.norm.pdf(x_norm), 'r-', label='Normal')
        axes[1, 0].set_title('Residuals Distribution')
        axes[1, 0].legend()
        
        # ACF of residuals
        from statsmodels.tsa.stattools import acf
        lags = min(40, len(residuals)//4)
        acf_res = acf(residuals, nlags=lags, fft=True)
        axes[1, 1].plot(range(lags+1), acf_res)
        axes[1, 1].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[1, 1].axhline(y=1.96/np.sqrt(len(residuals)), color='r', linestyle='--', alpha=0.5)
        axes[1, 1].axhline(y=-1.96/np.sqrt(len(residuals)), color='r', linestyle='--', alpha=0.5)
        axes[1, 1].set_title('ACF of Residuals')
        axes[1, 1].set_xlabel('Lag')
        
        # ACF of squared residuals
        acf_sq = acf(residuals**2, nlags=lags, fft=True)
        axes[1, 2].plot(range(lags+1), acf_sq)
        axes[1, 2].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[1, 2].axhline(y=1.96/np.sqrt(len(residuals)), color='r', linestyle='--', alpha=0.5)
        axes[1, 2].axhline(y=-1.96/np.sqrt(len(residuals)), color='r', linestyle='--', alpha=0.5)
        axes[1, 2].set_title('ACF of Squared Residuals')
        axes[1, 2].set_xlabel('Lag')
        
        plt.tight_layout()
        plt.show() 