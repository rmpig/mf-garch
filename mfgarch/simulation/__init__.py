"""
Simulation functions for GARCH-MIDAS models.
"""

from .simulate import (
    simulate_mfgarch,
    simulate_mfgarch_rv_dependent,
    simulate_simple_garch,
    simulate_two_component_model,
)

__all__ = [
    "simulate_mfgarch",
    "simulate_mfgarch_rv_dependent",
    "simulate_simple_garch",
    "simulate_two_component_model",
]
