"""
GARCH-MIDAS Model Class

This module contains the main MFGARCHModel class that represents
a fitted GARCH-MIDAS model with methods for prediction and visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any, List, Union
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
        
        # Store additional attributes
        for key, value in kwargs.items():
            setattr(self, key, value)
            
        # Create summary DataFrame
        self._create_summary()
    
    def _create_summary(self):
        """Create summary statistics DataFrame"""
        param_names = list(self.params.keys())
        estimates = list(self.params.values())
        
        # Standard errors (use robust if available, otherwise use NaN)
        std_errors = [self.rob_std_err.get(name, np.nan) for name in param_names]
        
        # t-statistics and p-values
        t_stats = []
        p_values = []
        
        for est, se in zip(estimates, std_errors):
            if not np.isnan(se) and se > 0:
                t_stat = est / se
                p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=len(self.df_fitted) - len(param_names)))
            else:
                t_stat = np.nan
                p_val = np.nan
            t_stats.append(t_stat)
            p_values.append(p_val)
        
        self.summary_df = pd.DataFrame({
            'Parameter': param_names,
            'Estimate': estimates,
            'Std_Error': std_errors,
            't_Statistic': t_stats,
            'p_Value': p_values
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
        if self.variance_ratio:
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
            dates = self.df_fitted.index if hasattr(self.df_fitted.index, 'date') else range(len(self.df_fitted))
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
        Generate multi-step ahead forecasts
        
        Parameters:
            horizon: Forecast horizon(s)
            fcts_tau: Forecasts of long-term component (optional)
            y_last: Last observed return (optional)
            cond_var: Conditional variance for initialization (optional)
            cond_tau: Conditional tau for initialization (optional)
            
        Returns:
            Array of variance forecasts
        """
        if isinstance(horizon, int):
            horizon = list(range(1, horizon + 1))
        
        # Initialize values
        if cond_var is None:
            cond_var = self.g[-1]
        
        if cond_tau is None:
            cond_tau = self.tau[-1]
            
        if fcts_tau is None:
            # Use last tau value as forecast (can be improved)
            fcts_tau = np.full(max(horizon), cond_tau)
        
        if y_last is None:
            y_last = self.df_fitted[self.y].iloc[-1]
        
        # Get parameters
        mu = self.params.get('mu', 0)
        alpha = self.params['alpha']
        beta = self.params['beta'] 
        gamma = self.params.get('gamma', 0)
        
        # Calculate omega (unconditional variance parameter)
        omega = 1 - alpha - beta - gamma/2
        
        # Generate forecasts
        forecasts = []
        current_g = cond_var
        current_ret = (y_last - mu) / np.sqrt(cond_tau)
        
        for h in horizon:
            if h == 1:
                # One-step ahead forecast
                if current_ret >= 0:
                    next_g = omega + alpha * current_ret**2 + beta * current_g
                else:
                    next_g = omega + alpha * current_ret**2 + gamma * current_ret**2 + beta * current_g
            else:
                # Multi-step ahead: converges to unconditional variance
                next_g = omega + (alpha + gamma/2 + beta)**(h-1) * (current_g - omega) + omega
            
            forecast_var = fcts_tau[h-1] * next_g
            forecasts.append(forecast_var)
            
            # Update for next iteration
            current_g = next_g
            current_ret = 0  # Expected return is zero
        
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