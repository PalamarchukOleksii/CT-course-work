"""
System configuration and parameters.
Параметри системи.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SystemParameters:
    """
    Parameters for control system analysis.

    Attributes:
        k: System gain (коефіцієнт підсилення)
        T1: First time constant (стала часу)
        T2: Second time constant (optional)
        T3: Third time constant (optional)
        tau: Transport delay (час запізнення)
        T0: Sampling period (період квантування)
    """

    k: float
    T1: float
    T2: float = 0.0
    T3: float = 0.0
    tau: float = 0.0
    T0: float = 0.001

    @property
    def T_list(self) -> List[float]:
        """Return list of non-zero time constants."""
        return [T for T in [self.T1, self.T2, self.T3] if T > 0]

    @property
    def order(self) -> int:
        """Return system order based on time constants."""
        return len(self.T_list)

    def __post_init__(self):
        """Validate parameters."""
        if self.k <= 0:
            raise ValueError("Gain k must be positive")
        if self.T1 <= 0:
            raise ValueError("Time constant T1 must be positive")
        if self.T0 <= 0:
            raise ValueError("Sampling period T0 must be positive")


# Predefined system configurations
SYSTEM_CONFIGS = {
    "system_3rd_order": SystemParameters(k=8.29, T1=95, T2=41, T3=21, tau=52),
    "system_2nd_order": SystemParameters(k=8.29, T1=95, T2=41, T3=0, tau=52),
    "system_1st_order": SystemParameters(k=8.29, T1=95, T2=0, T3=0, tau=52),
}


def get_default_system() -> SystemParameters:
    """Return the default system configuration."""
    return SYSTEM_CONFIGS["system_3rd_order"]
