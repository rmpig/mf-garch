"""
mfGARCH: Mixed-Frequency GARCH Models for Python

A Python implementation of the GARCH-MIDAS model of Engle, Ghysels and Sohn
(2013) for volatility modelling with mixed-frequency data.

Example
-------
>>> import mfgarch as mf
>>> data = mf.load_sample_data("financial")
>>> res = mf.fit_mfgarch(data, y="return", x="nfci", K=12, low_freq="month")
>>> print(res.summary())
"""

__version__ = "0.2.0"
__author__ = "Python MF-GARCH Implementation"

from .core.estimation import fit_mfgarch, fit_simple_garch
from .core.model import MFGARCHModel
from .data.loader import create_sample_data, load_sample_data, list_datasets
from .simulation.simulate import (
    simulate_mfgarch,
    simulate_mfgarch_rv_dependent,
    simulate_simple_garch,
    simulate_two_component_model,
)
from .utils.weighting import (
    calculate_phi,
    calculate_tau,
    compare_weighting_schemes,
    optimal_weighting_analysis,
    plot_weighting_scheme,
)

__all__ = [
    "fit_mfgarch",
    "fit_simple_garch",
    "MFGARCHModel",
    "create_sample_data",
    "load_sample_data",
    "list_datasets",
    "simulate_mfgarch",
    "simulate_mfgarch_rv_dependent",
    "simulate_simple_garch",
    "simulate_two_component_model",
    "calculate_phi",
    "calculate_tau",
    "compare_weighting_schemes",
    "optimal_weighting_analysis",
    "plot_weighting_scheme",
    "__version__",
]
