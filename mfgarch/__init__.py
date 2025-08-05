"""
mfGARCH: Mixed-Frequency GARCH Models for Python

A Python implementation of GARCH-MIDAS models for volatility modeling
with mixed-frequency data.
"""

__version__ = "0.1.0"
__author__ = "Python MF-GARCH Implementation"

# Core functionality
try:
    from .core.estimation import fit_mfgarch
    from .core.model import MFGARCHModel
except ImportError as e:
    print(f"Warning: Could not import core modules: {e}")
    fit_mfgarch = None
    MFGARCHModel = None

# Simulation functionality
try:
    from .simulation.simulate import simulate_mfgarch, simulate_mfgarch_rv_dependent
except ImportError as e:
    print(f"Warning: Could not import simulation modules: {e}")
    simulate_mfgarch = None
    simulate_mfgarch_rv_dependent = None

# Utility functions
try:
    from .utils.weighting import plot_weighting_scheme
except ImportError as e:
    print(f"Warning: Could not import weighting module: {e}")
    plot_weighting_scheme = None

# Data loading
try:
    from .data.loader import load_sample_data
except ImportError as e:
    print(f"Warning: Could not import data loader: {e}")
    load_sample_data = None

# Define what's available for import
__all__ = []

if fit_mfgarch is not None:
    __all__.append('fit_mfgarch')
if MFGARCHModel is not None:
    __all__.append('MFGARCHModel')
if simulate_mfgarch is not None:
    __all__.append('simulate_mfgarch')
if simulate_mfgarch_rv_dependent is not None:
    __all__.append('simulate_mfgarch_rv_dependent')
if plot_weighting_scheme is not None:
    __all__.append('plot_weighting_scheme')
if load_sample_data is not None:
    __all__.append('load_sample_data') 