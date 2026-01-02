"""
Stability analysis functions.
Аналіз стійкості системи.
"""

import numpy as np
from scipy import optimize
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt

from .config import SystemParameters


class JuryStabilityAnalyzer:
    """
    Jury stability criterion analyzer.
    Аналізатор за критерієм Джурі.
    """

    def __init__(self, params: SystemParameters):
        """
        Initialize analyzer with system parameters.

        Args:
            params: System parameters
        """
        self.params = params

    def _djuri_func(self, w: float, eps: float, include_tau: bool = True) -> float:
        """
        Frequency domain function for stability check.

        Args:
            w: Frequency
            eps: Accuracy parameter
            include_tau: Whether to include transport delay

        Returns:
            Stability criterion value
        """
        j = 1j
        tau_val = self.params.tau if include_tau else 0

        W0 = self.params.k * np.exp(-j * w * tau_val) / (1 + j * w * self.params.T1)
        W_r = (1 + 1 / (self.params.T1 * j * w)) / (
            self.params.k * (1 + tau_val / self.params.T1)
        )

        y1 = W0 * W_r / (1 + W0 * W_r)
        return abs(y1) - eps

    def find_sampling_period(
        self, eps_values: np.ndarray, include_tau: bool = True
    ) -> np.ndarray:
        """
        Calculate sampling period for given accuracy values.
        Розраховує період квантування для заданих значень точності.

        Args:
            eps_values: Array of accuracy values
            include_tau: Whether to include transport delay

        Returns:
            Array of sampling periods T0
        """
        T0_results = []

        for eps in eps_values:
            try:
                sol = optimize.root(
                    lambda w: self._djuri_func(w, eps, include_tau), 1.0
                )
                w_res = sol.x[0]
                if w_res == 0:
                    w_res = 1e-6
                T0_results.append(np.pi / abs(w_res))
            except Exception:
                T0_results.append(np.nan)

        return np.array(T0_results)

    def plot_stability_regions(
        self,
        eps_range: Optional[np.ndarray] = None,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Plot stability regions.
        Побудова областей стійкості.

        Args:
            eps_range: Array of epsilon values
            ax: Matplotlib axes (optional)
            show: Whether to show the plot

        Returns:
            Tuple of (eps_values, T0_no_tau, T0_with_tau)
        """
        if eps_range is None:
            eps_range = np.arange(0.01, 0.06, 0.01)

        T0_no_tau = self.find_sampling_period(eps_range, include_tau=False)
        T0_with_tau = self.find_sampling_period(eps_range, include_tau=True)

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(eps_range, T0_no_tau, "m-o", label=r"$W_0 = k/(1 + T_1s)$")
        ax.plot(eps_range, T0_with_tau, "r-o", label=r"$W_0 = ke^{-\tau s}/(1 + T_1s)$")

        ax.grid(True)
        ax.set_xlabel(r"$\epsilon$", fontsize=12)
        ax.set_ylabel(r"$T_0$", fontsize=12)
        ax.set_title("Залежність періоду квантування від точності", fontsize=14)
        ax.legend(fontsize=10)

        if show:
            plt.tight_layout()
            plt.show()

        return eps_range, T0_no_tau, T0_with_tau


def check_stability_roots(
    coefficients: np.ndarray, ax: Optional[plt.Axes] = None, show: bool = True
) -> Tuple[np.ndarray, bool]:
    """
    Check stability using root locus.
    Перевірка стійкості методом кореневого годографа.

    Args:
        coefficients: Polynomial coefficients
        ax: Matplotlib axes (optional)
        show: Whether to show the plot

    Returns:
        Tuple of (roots, is_stable)
    """
    roots = np.roots(coefficients)
    is_stable = np.all(np.abs(roots) < 1)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))

    # Unit circle
    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(np.cos(theta), np.sin(theta), "b-", linewidth=2, label="Одиничне коло")

    # Roots
    ax.plot(
        np.real(roots),
        np.imag(roots),
        "rx",
        markersize=10,
        markeredgewidth=2,
        label="Корені",
    )

    ax.grid(True)
    ax.axis("equal")
    ax.set_xlabel("Re", fontsize=12)
    ax.set_ylabel("Im", fontsize=12)
    ax.set_title(
        f"Кореневий годограф. Max |z| = {np.max(np.abs(roots)):.4f}", fontsize=14
    )
    ax.legend()

    if show:
        plt.tight_layout()
        plt.show()

    return roots, is_stable


def mikhailov_criterion(
    coefficients: np.ndarray,
    T0: float,
    ax: Optional[plt.Axes] = None,
    show: bool = True,
) -> Tuple[np.ndarray, float]:
    """
    Plot Mikhailov criterion hodograph.
    Побудова годографа критерію Михайлова.

    Args:
        coefficients: Polynomial coefficients
        T0: Sampling period
        ax: Matplotlib axes (optional)
        show: Whether to show the plot

    Returns:
        Tuple of (hodograph_values, quadrants_passed)
    """
    w = np.linspace(0, np.pi * 5 / T0, 1000)
    j = 1j
    z_vals = np.exp(j * w * T0 * 0.2)
    hodograph = np.polyval(coefficients, z_vals)

    # Calculate quadrants passed
    angles = np.angle(hodograph)
    d_angles = np.diff(angles)
    d_angles = (d_angles + np.pi) % (2 * np.pi) - np.pi
    total_rotation = np.sum(d_angles)
    quadrants_passed = total_rotation / (np.pi / 2)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    lim = np.max(np.abs(hodograph)) * 1.1

    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.axvline(x=0, color="k", linewidth=0.5)

    ax.plot(
        np.real(hodograph),
        np.imag(hodograph),
        "b-",
        label=r"Годограф $F(e^{j\omega T_0})$",
    )
    ax.plot(
        np.real(hodograph[0]),
        np.imag(hodograph[0]),
        "go",
        markersize=8,
        label=r"$\omega = 0$",
    )
    ax.plot(
        np.real(hodograph[-1]),
        np.imag(hodograph[-1]),
        "ro",
        markersize=8,
        label=r"$\omega = \pi/T_0$",
    )

    ax.grid(True)
    ax.set_xlabel(r"$Re\,F(z)$", fontsize=12)
    ax.set_ylabel(r"$Im\,F(z)$", fontsize=12)
    ax.set_title("Годограф аналога критерію Михайлова", fontsize=14)
    ax.legend()
    ax.axis("equal")

    if show:
        plt.tight_layout()
        plt.show()

    return hodograph, quadrants_passed
