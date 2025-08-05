"""
Core functionality for GARCH-MIDAS estimation and modeling.
"""

from .estimation import fit_mfgarch
from .model import MFGARCHModel
from .optimizer import MFGARCHOptimizer

__all__ = ['fit_mfgarch', 'MFGARCHModel', 'MFGARCHOptimizer'] 