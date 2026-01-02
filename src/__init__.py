"""
Control Theory Course Work
Комп'ютерна Теорія - Курсова робота

A Python package for digital control system analysis including:
- Jury stability analysis
- Direct synthesis method
- Resonance method optimization
- LQR controller design
"""

from .config import SystemParameters
from .frequency import (
    calculate_phase,
    calculate_amplitude,
    calculate_amplitude_no_dac,
    find_resonant_frequency,
)
from .stability import JuryStabilityAnalyzer
from .controller import PIController, LQRController
from .simulation import SystemSimulator
from .optimization import ResonanceOptimizer, calculate_optimal_parameters

__version__ = "1.0.0"
__all__ = [
    "SystemParameters",
    "calculate_phase",
    "calculate_amplitude",
    "calculate_amplitude_no_dac",
    "find_resonant_frequency",
    "JuryStabilityAnalyzer",
    "PIController",
    "LQRController",
    "SystemSimulator",
    "ResonanceOptimizer",
    "calculate_optimal_parameters",
]
