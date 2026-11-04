"""
Utility functions for GARCH-MIDAS models.
"""

from .weighting import (
    calculate_phi,
    calculate_phi_unrestricted,
    calculate_tau,
    compare_weighting_schemes,
    optimal_weighting_analysis,
    plot_weighting_heatmap,
    plot_weighting_scheme,
)
from .validation import validate_data, validate_parameters
from .helpers import (
    calculate_information_criteria,
    calculate_variance_ratio,
    prepare_data,
)

__all__ = [
    'calculate_phi',
    'calculate_phi_unrestricted',
    'calculate_tau',
    'compare_weighting_schemes',
    'optimal_weighting_analysis',
    'plot_weighting_heatmap',
    'plot_weighting_scheme',
    'validate_data',
    'validate_parameters',
    'prepare_data',
    'calculate_variance_ratio',
    'calculate_information_criteria',
]
