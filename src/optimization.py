"""
Controller optimization functions.
Оптимізація регуляторів.
"""

import numpy as np
from scipy.optimize import fsolve, brentq
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

from .config import SystemParameters
from .frequency import (
    calculate_phase,
    calculate_amplitude,
    calculate_amplitude_no_dac,
    find_resonant_frequency,
)


@dataclass
class OptimizationResults:
    """Results from resonance optimization."""

    w_phi_n: float  # Resonant frequency (continuous)
    A_phi_n: float  # Amplitude at resonant frequency
    Phi_A_n: float  # Amplitude ratio
    Phi_phase_n: float  # Phase difference
    T0_opt: float  # Optimal sampling period
    TI_opt: float  # Optimal integration time
    Kp_opt: float  # Optimal proportional gain

    # Digital system parameters
    w_phi: float = 0.0
    A_phi: float = 0.0
    Phi_A: float = 0.0
    Phi_phase: float = 0.0


class ResonanceOptimizer:
    """
    Resonance method optimizer for PI controller.
    Оптимізація ПІ-регулятора методом резонансу.
    """

    def __init__(self, params: SystemParameters):
        """
        Initialize optimizer.

        Args:
            params: System parameters
        """
        self.params = params

    def optimize(self) -> OptimizationResults:
        """
        Perform resonance optimization.
        Виконує оптимізацію методом резонансу.

        Returns:
            Optimization results
        """
        k = self.params.k
        T_list = self.params.T_list
        tau = self.params.tau

        # 1. Find resonant frequency for continuous system
        w_phi_n = find_resonant_frequency(k, T_list, tau, T0=0)

        # 2. Calculate frequencies
        w_H = w_phi_n / np.sqrt(2)
        w_B = w_phi_n * np.sqrt(2)

        # 3. Amplitude at resonant frequency
        A_phi_n = calculate_amplitude_no_dac(w_phi_n, k, T_list)

        # 4. Phase characteristics
        phase_B = calculate_phase(w_B, T_list, tau, T0=0)
        phase_H = calculate_phase(w_H, T_list, tau, T0=0)
        Phi_phase_n = phase_B - phase_H

        # 5. Amplitude ratio
        A_B = calculate_amplitude_no_dac(w_B, k, T_list)
        A_H = calculate_amplitude_no_dac(w_H, k, T_list)
        Phi_A_n = A_B / A_H

        # 6. Calculate optimal sampling period
        T0_opt = (0.5742 * (Phi_A_n**0.5742) * (Phi_phase_n**0.9394)) / w_phi_n

        # 7. Calculate optimal controller parameters (continuous)
        TI_opt = (4.061 * (Phi_A_n**-0.3387) * (Phi_phase_n**0.2075)) / w_phi_n

        Kp_opt = (1 / (2 * A_phi_n)) * (
            1 + 1.189 * (Phi_A_n**0.7139) * ((1.852 - Phi_phase_n) ** 0.8643)
        )

        # 8. Calculate digital system parameters
        w_phi = find_resonant_frequency(k, T_list, tau, T0=T0_opt)
        w_H_dig = w_phi / np.sqrt(2)
        w_B_dig = w_phi * np.sqrt(2)

        A_phi = calculate_amplitude(w_phi, k, T_list, T0_opt)

        phase_B_dig = calculate_phase(w_B_dig, T_list, tau, T0_opt)
        phase_H_dig = calculate_phase(w_H_dig, T_list, tau, T0_opt)
        Phi_phase = phase_B_dig - phase_H_dig

        A_B_dig = calculate_amplitude(w_B_dig, k, T_list, T0_opt)
        A_H_dig = calculate_amplitude(w_H_dig, k, T_list, T0_opt)
        Phi_A = A_B_dig / A_H_dig

        return OptimizationResults(
            w_phi_n=w_phi_n,
            A_phi_n=A_phi_n,
            Phi_A_n=Phi_A_n,
            Phi_phase_n=Phi_phase_n,
            T0_opt=T0_opt,
            TI_opt=TI_opt,
            Kp_opt=Kp_opt,
            w_phi=w_phi,
            A_phi=A_phi,
            Phi_A=Phi_A,
            Phi_phase=Phi_phase,
        )


def calculate_optimal_parameters(
    k: float, T_list: list, tau: float
) -> Dict[str, float]:
    """
    Calculate optimal PI controller parameters.
    Розраховує оптимальні параметри ПІ-регулятора.

    Args:
        k: System gain
        T_list: List of time constants
        tau: Transport delay

    Returns:
        Dictionary with optimal parameters
    """
    params = SystemParameters(
        k=k,
        T1=T_list[0],
        T2=T_list[1] if len(T_list) > 1 else 0,
        T3=T_list[2] if len(T_list) > 2 else 0,
        tau=tau,
    )

    optimizer = ResonanceOptimizer(params)
    results = optimizer.optimize()

    return {
        "w_phi_n": results.w_phi_n,
        "A_phi_n": results.A_phi_n,
        "Phi_A_n": results.Phi_A_n,
        "Phi_phase_n": results.Phi_phase_n,
        "T0_opt": results.T0_opt,
        "TI_opt_nepr": results.TI_opt,
        "Kp_opt_nepr": results.Kp_opt,
    }


def direct_synthesis_lambda(
    params: SystemParameters, lambda_val: float
) -> Tuple[float, float]:
    """
    Calculate controller parameters using direct synthesis.
    Розрахунок параметрів регулятора методом прямого синтезу.

    Args:
        params: System parameters
        lambda_val: Lambda parameter

    Returns:
        Tuple of (Kp, Ti)
    """
    T0 = params.T0
    d = int(params.tau / T0)

    term_exp = np.exp(T0 / params.T1)

    Kp = (1 - np.exp(-lambda_val * T0)) / (
        params.k * (term_exp - 1) * (1 + d * (1 - np.exp(-lambda_val * T0)))
    )
    Ti = T0 / (term_exp - 1)

    return Kp, Ti


def calculate_lambda_variants(
    params: SystemParameters,
) -> Dict[str, Tuple[float, float, float]]:
    """
    Calculate parameters for different lambda values.
    Розрахунок параметрів для різних значень λ.

    Args:
        params: System parameters

    Returns:
        Dictionary with lambda value -> (lambda, Kp, Ti)
    """
    lambdas = {
        "λ = 1/T₁": 1 / params.T1,
        "λ = 1/1.5T₁": 1 / (1.5 * params.T1),
        "λ = 1/2T₁": 1 / (2 * params.T1),
        "λ = 1/3T₁": 1 / (3 * params.T1),
    }

    results = {}
    for name, lam in lambdas.items():
        Kp, Ti = direct_synthesis_lambda(params, lam)
        results[name] = (lam, Kp, Ti)

    return results
