"""
Basic Example: GARCH-MIDAS Model Estimation

This example demonstrates how to use the mfgarch package to estimate
a basic GARCH-MIDAS model with sample data.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import mfgarch package
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mfgarch import fit_mfgarch, simulate_mfgarch
from mfgarch.data import load_sample_data
from mfgarch.utils.weighting import plot_weighting_scheme


def main():
    print("GARCH-MIDAS Basic Example")
    print("=" * 40)
    
    # 1. Load sample data
    print("\n1. Loading sample data...")
    data = load_sample_data('financial')
    print(f"Data shape: {data.shape}")
    print(f"Date range: {data['date'].min()} to {data['date'].max()}")
    print("\nFirst few rows:")
    print(data.head())
    
    # 2. Data exploration
    print("\n2. Data exploration...")
    print(f"Return statistics:")
    print(f"  Mean: {data['return'].mean():.4f}")
    print(f"  Std:  {data['return'].std():.4f}")
    print(f"  Skew: {data['return'].skew():.4f}")
    print(f"  Kurt: {data['return'].kurtosis():.4f}")
    
    # Plot returns
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    ax1.plot(data['date'], data['return'])
    ax1.set_title('Daily Returns')
    ax1.set_ylabel('Return (%)')
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(data['date'], data['nfci'])
    ax2.set_title('NFCI (Weekly)')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('NFCI')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 3. Fit simple GARCH model (K=0)
    print("\n3. Fitting simple GARCH model...")
    model_garch = fit_mfgarch(
        data=data,
        y='return',
        K=0,  # Simple GARCH
        gamma=True
    )
    
    print("Simple GARCH Results:")
    print(model_garch)
    
    # 4. Fit GARCH-MIDAS model
    print("\n4. Fitting GARCH-MIDAS model...")
    model_midas = fit_mfgarch(
        data=data,
        y='return',
        x='nfci',
        low_freq='week',
        K=12,  # 12 lags
        gamma=True,
        weighting='beta.restricted'
    )
    
    print("GARCH-MIDAS Results:")
    print(model_midas)
    
    # 5. Compare models
    print("\n5. Model comparison:")
    print(f"Simple GARCH - Log-likelihood: {model_garch.llh:.4f}, BIC: {model_garch.bic:.4f}")
    print(f"GARCH-MIDAS - Log-likelihood: {model_midas.llh:.4f}, BIC: {model_midas.bic:.4f}")
    
    if hasattr(model_midas, 'variance_ratio') and model_midas.variance_ratio:
        print(f"Variance ratio: {model_midas.variance_ratio:.2f}%")
    
    # 6. Plot fitted components
    print("\n6. Plotting fitted components...")
    model_midas.plot()
    
    # 7. Plot weighting scheme
    print("\n7. Plotting weighting scheme...")
    if model_midas.K > 0:
        w2 = model_midas.params.get('w2', 2.0)
        plot_weighting_scheme(w1=1.0, w2=w2, K=model_midas.K)
    
    # 8. Generate forecasts
    print("\n8. Generating forecasts...")
    forecasts = model_midas.predict(horizon=10)
    print(f"10-step ahead variance forecasts:")
    for i, forecast in enumerate(forecasts, 1):
        print(f"  Step {i}: {forecast:.6f}")
    
    # 9. Diagnostic plots
    print("\n9. Model diagnostics...")
    model_midas.diagnostic_plots()
    
    print("\nExample completed successfully!")


def simulation_example():
    """Demonstrate simulation functionality"""
    print("\n" + "=" * 40)
    print("SIMULATION EXAMPLE")
    print("=" * 40)
    
    # Simulate GARCH-MIDAS data
    print("\nSimulating GARCH-MIDAS data...")
    sim_data = simulate_mfgarch(
        n_days=1000,
        mu=0.05,
        alpha=0.06,
        beta=0.92,
        gamma=0.05,
        m=0.0,
        theta=0.1,
        w2=3.0,
        K=12,
        psi=0.95,
        sigma_psi=0.2,
        low_freq=5,  # Weekly (5 days)
        seed=42
    )
    
    print(f"Simulated data shape: {sim_data.shape}")
    print("\nFirst few rows:")
    print(sim_data.head())
    
    # Plot simulated data
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    axes[0, 0].plot(sim_data['return'])
    axes[0, 0].set_title('Simulated Returns')
    axes[0, 0].set_ylabel('Return')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(sim_data['covariate'])
    axes[0, 1].set_title('Simulated Covariate')
    axes[0, 1].set_ylabel('Covariate')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(sim_data['tau'])
    axes[1, 0].set_title('Long-term Component (τ)')
    axes[1, 0].set_ylabel('τ')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(sim_data['g'])
    axes[1, 1].set_title('Short-term Component (g)')
    axes[1, 1].set_ylabel('g')
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Estimate model on simulated data
    print("\nEstimating model on simulated data...")
    
    # Prepare data for estimation
    sim_data_est = sim_data.copy()
    sim_data_est['date'] = pd.date_range(start='2020-01-01', periods=len(sim_data), freq='B')
    sim_data_est['week'] = sim_data_est['date'] - pd.Timedelta(days=sim_data_est['date'].dt.dayofweek)
    
    try:
        estimated_model = fit_mfgarch(
            data=sim_data_est,
            y='return',
            x='covariate',
            low_freq='week',
            K=12,
            gamma=True
        )
        
        print("Estimation successful!")
        print(estimated_model)
        
    except Exception as e:
        print(f"Estimation failed: {str(e)}")
        print("This is normal for simulated data - optimization can be challenging")


if __name__ == "__main__":
    main()
    simulation_example() 