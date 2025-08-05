"""
Simulation functions for GARCH-MIDAS models.
"""

from .simulate import simulate_mfgarch, simulate_mfgarch_rv_dependent

__all__ = [
    'simulate_mfgarch',
    'simulate_mfgarch_rv_dependent'
] 