# mfGARCH Python Package - Installation Guide

## Overview

This package provides a Python implementation of Mixed-Frequency GARCH (GARCH-MIDAS) models, inspired by the R package `mfGARCH`. It allows for estimation and simulation of volatility models that decompose conditional variance into short-term and long-term components.

## System Requirements

- **Python**: 3.8 or higher (recommended: 3.11.2)
- **Operating System**: Windows, macOS, or Linux
- **Memory**: At least 4GB RAM (8GB recommended for large datasets)

## Installation

### Method 1: Development Installation (Recommended)

1. **Clone or download the package**:
   ```bash
   # If you have the package folder, navigate to it
   cd mfgarch_python
   ```

2. **Install in development mode**:
   ```bash
   pip install -e .
   ```

3. **Install development dependencies** (optional):
   ```bash
   pip install -e ".[dev]"
   ```

### Method 2: Direct Installation

```bash
pip install -e /path/to/mfgarch_python
```

### Method 3: Install Dependencies Manually

If you prefer to install dependencies manually:

```bash
pip install numpy>=1.21.0
pip install scipy>=1.7.0
pip install pandas>=1.3.0
pip install matplotlib>=3.4.0
pip install seaborn>=0.11.0
pip install scikit-learn>=1.0.0
pip install statsmodels>=0.13.0
pip install arch>=5.0.0
```

Then add the package directory to your Python path or install it:
```bash
cd mfgarch_python
pip install -e .
```

## Verification

### Quick Test

Run the built-in test script to verify installation:

```bash
cd mfgarch_python
python quick_test.py
```

You should see output like:
```
mfGARCH Python Package - Quick Test
==================================================
Testing imports...
✓ Data loader import successful
✓ Weighting functions import successful
✓ Simulation functions import successful
✓ Validation functions import successful

Testing package structure...
✓ Package version: 0.1.0
✓ Available functions: X

...

==================================================
Test Results: 6/6 tests passed
🎉 All tests passed! The package is working correctly.
```

### Python Test

Test the package in Python:

```python
import mfgarch
from mfgarch.data import load_sample_data
from mfgarch.utils.weighting import calculate_phi

# Test data loading
data = load_sample_data('financial')
print(f"Sample data shape: {data.shape}")

# Test weighting functions
weights = calculate_phi(1.0, 2.0, 12)
print(f"Beta weights sum to: {weights.sum():.6f}")

print("✓ Package is working correctly!")
```

## Optional Dependencies

### For Advanced Features

Some advanced features require additional packages:

```bash
# For enhanced optimization (optional)
pip install numba>=0.56.0

# For documentation generation
pip install sphinx sphinx-rtd-theme

# For testing
pip install pytest pytest-cov
```

### For Jupyter Notebooks

If you want to use the package in Jupyter notebooks:

```bash
pip install jupyter ipykernel
```

## Troubleshooting

### Common Issues

1. **Import Errors**:
   - Make sure all dependencies are installed
   - Check that you're using Python 3.8+
   - Try reinstalling with `pip install -e . --force-reinstall`

2. **Missing Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Permission Errors**:
   - Use `pip install --user -e .` for user-only installation
   - Or use a virtual environment (recommended)

4. **Virtual Environment Setup**:
   ```bash
   python -m venv mfgarch_env
   # On Windows:
   mfgarch_env\Scripts\activate
   # On macOS/Linux:
   source mfgarch_env/bin/activate
   
   pip install -e .
   ```

### Platform-Specific Notes

#### Windows
- Use Command Prompt or PowerShell
- If you encounter path issues, use forward slashes or raw strings

#### macOS
- You may need to install Xcode command line tools:
  ```bash
  xcode-select --install
  ```

#### Linux
- Make sure you have development packages installed:
  ```bash
  # Ubuntu/Debian
  sudo apt-get install python3-dev build-essential
  
  # CentOS/RHEL
  sudo yum install python3-devel gcc
  ```

## Performance Optimization

### For Large Datasets

1. **Use optimized BLAS libraries**:
   ```bash
   # Intel MKL (recommended)
   pip install mkl
   
   # Or OpenBLAS
   pip install openblas
   ```

2. **Consider using numba** (optional):
   ```bash
   pip install numba
   ```

3. **Memory management**:
   - For very large datasets, consider processing in chunks
   - Monitor memory usage during estimation

## Development Setup

If you plan to contribute or modify the package:

1. **Install development dependencies**:
   ```bash
   pip install -e ".[dev]"
   ```

2. **Run tests**:
   ```bash
   python -m pytest tests/
   ```

3. **Code formatting**:
   ```bash
   black mfgarch/
   flake8 mfgarch/
   ```

## Getting Help

### Documentation
- Check the `examples/` folder for usage examples
- Read the docstrings in the code
- See `README.md` for an overview

### Common Use Cases

1. **Basic GARCH-MIDAS estimation**:
   ```python
   from mfgarch import fit_mfgarch
   from mfgarch.data import load_sample_data
   
   data = load_sample_data('financial')
   model = fit_mfgarch(data, y='return', x='nfci', K=12)
   ```

2. **Simulation**:
   ```python
   from mfgarch import simulate_mfgarch
   
   sim_data = simulate_mfgarch(n_days=1000, K=12, seed=42)
   ```

3. **Plotting**:
   ```python
   from mfgarch.utils.weighting import plot_weighting_scheme
   
   plot_weighting_scheme(w1=1.0, w2=3.0, K=12)
   ```

## Version Information

- **Current Version**: 0.1.0
- **Python Compatibility**: 3.8+
- **Last Updated**: 2024

## License

This package is released under the MIT License. See `LICENSE` file for details.

## Acknowledgments

This Python implementation is inspired by the R package `mfGARCH` by Onno Kleen. The theoretical foundation is based on the work of Engle, Ghysels, and Sohn (2013). 