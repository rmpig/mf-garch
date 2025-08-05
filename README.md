# mfGARCH Python

A Python implementation of Mixed-Frequency GARCH (GARCH-MIDAS) models, inspired by the R package `mfGARCH`.

## Overview

This package provides tools for estimating and forecasting with GARCH-MIDAS models, which decompose the conditional variance of (daily) returns into short- and long-term components. The long-term component can depend on exogenous covariates sampled at lower frequencies.

## Features

- **GARCH-MIDAS Estimation**: Fit multiplicative mixed-frequency GARCH models
- **Multiple Weighting Schemes**: Support for beta-restricted and beta-unrestricted weighting
- **Asymmetric Models**: GJR-GARCH and standard GARCH short-term components
- **Multiple Covariates**: Support for up to two external covariates
- **Simulation Tools**: Generate synthetic GARCH-MIDAS processes
- **Forecasting**: Multi-step ahead variance forecasting
- **Visualization**: Plot fitted components and weighting schemes

## Installation

```bash
pip install -e .
```

For development installation:
```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import pandas as pd
from mfgarch import fit_mfgarch, simulate_mfgarch
from mfgarch.data import load_sample_data

# Load sample data
data = load_sample_data('financial')

# Fit GARCH-MIDAS model
model = fit_mfgarch(
    data=data,
    y='return',
    x='nfci',
    low_freq='week',
    K=52,
    gamma=True
)

# Print results
print(model)

# Plot fitted components
model.plot()

# Generate forecasts
forecasts = model.predict(horizon=10)
```

## Model Specification

The GARCH-MIDAS model decomposes conditional variance as:

σ²ₜ = τₜ × gₜ

Where:
- τₜ is the long-term component driven by low-frequency covariates
- gₜ is the short-term GARCH component

## Requirements

- Python >= 3.8
- NumPy >= 1.21.0
- SciPy >= 1.7.0
- Pandas >= 1.3.0
- Matplotlib >= 3.4.0

## License

MIT License

## References

- Engle, R. F., Ghysels, E., & Sohn, B. (2013). Stock market volatility and macroeconomic fundamentals. Review of Economics and Statistics, 95(3), 776-797.
- Conrad, C., & Kleen, O. (2020). Two are better than one: Volatility forecasting using multiplicative component GARCH models. Journal of Applied Econometrics, 35(1), 19-45. 