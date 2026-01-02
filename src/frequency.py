"""
Frequency domain analysis functions.
Частотний аналіз системи.
"""

import numpy as np
from scipy.optimize import fsolve, brentq
from typing import List, Tuple, Optional


def calculate_phase(w: float, T_list: List[float], tau: float, T0: float = 0) -> float:
    """
    Calculate phase-frequency characteristic.
    Розраховує фазочастотну характеристику.

    φ(w) = arctan(wT1) + arctan(wT2) + ... + arctan(wTn) + wτ + wT0/2

    Args:
        w: Angular frequency (кутова частота)
        T_list: List of time constants (сталі часу)
        tau: Transport delay (час запізнення)
        T0: Sampling period (період квантування)

    Returns:
        Phase angle in radians
    """
    phase = sum(np.arctan(w * T) for T in T_list) + w * tau + w * T0 / 2
    return phase


def calculate_amplitude(w: float, k: float, T_list: List[float], T0: float) -> float:
    """
    Calculate amplitude-frequency characteristic with DAC.
    Розраховує амплітудно-частотну характеристику з врахуванням ЦАП.

    A(w) = k * sin(wT0/2) / (wT0/2) / sqrt((1+(wT1)^2)...(1+(wTn)^2))

    Args:
        w: Angular frequency
        k: System gain
        T_list: List of time constants
        T0: Sampling period

    Returns:
        Amplitude value
    """
    if w == 0:
        dac_factor = 1
    else:
        dac_factor = np.sin(w * T0 / 2) / (w * T0 / 2)

    denominator = np.sqrt(np.prod([1 + (w * T) ** 2 for T in T_list]))
    return k * dac_factor / denominator


def calculate_amplitude_no_dac(w: float, k: float, T_list: List[float]) -> float:
    """
    Calculate amplitude without DAC consideration.
    Розраховує амплітуду без врахування ЦАП.

    A(w) = k / sqrt((1+(wT1)^2)...(1+(wTn)^2))

    Args:
        w: Angular frequency
        k: System gain
        T_list: List of time constants

    Returns:
        Amplitude value
    """
    denominator = np.sqrt(np.prod([1 + (w * T) ** 2 for T in T_list]))
    return k / denominator


def find_resonant_frequency(
    k: float,
    T_list: List[float],
    tau: float,
    T0: float = 0.001,
    phase_target: float = 2.62,
) -> float:
    """
    Find resonant frequency for continuous system.
    Знаходить резонансну частоту для неперервної системи.

    Args:
        k: System gain
        T_list: List of time constants
        tau: Transport delay
        T0: Sampling period
        phase_target: Target phase angle (default: π - 0.52 ≈ 2.62)

    Returns:
        Resonant frequency w_phi
    """

    def equation(w):
        return calculate_phase(w, T_list, tau, T0) - phase_target

    try:
        w_result = brentq(equation, 0.001, 100)
    except ValueError:
        w_result = fsolve(equation, 0.05)[0]

    return w_result


def calculate_frequency_response(
    w_range: np.ndarray, k: float, T_list: List[float], tau: float, T0: float = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate frequency response over a range.
    Розраховує частотну характеристику в діапазоні частот.

    Args:
        w_range: Array of frequencies
        k: System gain
        T_list: List of time constants
        tau: Transport delay
        T0: Sampling period (0 for continuous)

    Returns:
        Tuple of (amplitudes, phases)
    """
    amplitudes = np.zeros_like(w_range)
    phases = np.zeros_like(w_range)

    for i, w in enumerate(w_range):
        if T0 > 0:
            amplitudes[i] = calculate_amplitude(w, k, T_list, T0)
        else:
            amplitudes[i] = calculate_amplitude_no_dac(w, k, T_list)
        phases[i] = calculate_phase(w, T_list, tau, T0)

    return amplitudes, phases


def bode_plot_data(
    k: float,
    T_list: List[float],
    tau: float,
    T0: float = 0,
    w_min: float = 0.001,
    w_max: float = 10,
    n_points: int = 500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate data for Bode plot.
    Генерує дані для діаграми Боде.

    Args:
        k: System gain
        T_list: List of time constants
        tau: Transport delay
        T0: Sampling period
        w_min: Minimum frequency
        w_max: Maximum frequency
        n_points: Number of points

    Returns:
        Tuple of (frequencies, magnitudes_dB, phases_deg)
    """
    w = np.logspace(np.log10(w_min), np.log10(w_max), n_points)
    amplitudes, phases = calculate_frequency_response(w, k, T_list, tau, T0)

    magnitudes_dB = 20 * np.log10(amplitudes)
    phases_deg = np.degrees(phases)

    return w, magnitudes_dB, phases_deg
