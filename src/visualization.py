"""
Visualization utilities.
Утиліти візуалізації.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from matplotlib.figure import Figure
from matplotlib.axes import Axes

from .config import SystemParameters
from .frequency import bode_plot_data


def setup_plot_style():
    """Configure matplotlib style for consistent plots."""
    plt.rcParams.update(
        {
            "figure.figsize": (12, 6),
            "font.size": 12,
            "axes.grid": True,
            "axes.labelsize": 12,
            "axes.titlesize": 14,
            "legend.fontsize": 10,
            "lines.linewidth": 1.5,
        }
    )


def plot_bode(
    params: SystemParameters, T0: float = 0, figsize: Tuple[int, int] = (12, 8)
) -> Tuple[Figure, Tuple[Axes, Axes]]:
    """
    Plot Bode diagram.
    Побудова діаграми Боде.

    Args:
        params: System parameters
        T0: Sampling period (0 for continuous)
        figsize: Figure size

    Returns:
        Figure and axes tuple
    """
    w, mag_dB, phase_deg = bode_plot_data(params.k, params.T_list, params.tau, T0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)

    # Magnitude plot
    ax1.semilogx(w, mag_dB, "b-")
    ax1.set_xlabel(r"Частота $\omega$, рад/с")
    ax1.set_ylabel(r"Амплітуда, дБ")
    ax1.set_title("Амплітудно-частотна характеристика")
    ax1.grid(True, which="both")

    # Phase plot
    ax2.semilogx(w, phase_deg, "r-")
    ax2.set_xlabel(r"Частота $\omega$, рад/с")
    ax2.set_ylabel(r"Фаза, градуси")
    ax2.set_title("Фазо-частотна характеристика")
    ax2.grid(True, which="both")

    plt.tight_layout()
    return fig, (ax1, ax2)


def plot_nyquist(
    params: SystemParameters,
    w_range: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (8, 8),
) -> Tuple[Figure, Axes]:
    """
    Plot Nyquist diagram.
    Побудова діаграми Найквіста.

    Args:
        params: System parameters
        w_range: Frequency range
        figsize: Figure size

    Returns:
        Figure and axes
    """
    if w_range is None:
        w_range = np.linspace(0.001, 10, 1000)

    k = params.k
    T_list = params.T_list
    tau = params.tau

    j = 1j
    W = np.zeros(len(w_range), dtype=complex)

    for i, w in enumerate(w_range):
        # Transfer function
        num = k * np.exp(-j * w * tau)
        den = np.prod([1 + j * w * T for T in T_list])
        W[i] = num / den

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(np.real(W), np.imag(W), "b-", label="Годограф")
    ax.plot(np.real(W[0]), np.imag(W[0]), "go", markersize=8, label="ω=0")
    ax.plot(np.real(W[-1]), np.imag(W[-1]), "ro", markersize=8, label="ω→∞")
    ax.plot(
        -1, 0, "kx", markersize=10, markeredgewidth=2, label="Критична точка (-1, 0)"
    )

    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.axvline(x=0, color="k", linewidth=0.5)

    ax.set_xlabel(r"$Re\,W(j\omega)$")
    ax.set_ylabel(r"$Im\,W(j\omega)$")
    ax.set_title("Діаграма Найквіста")
    ax.legend()
    ax.grid(True)
    ax.axis("equal")

    plt.tight_layout()
    return fig, ax


def plot_step_response(
    t: np.ndarray,
    y: np.ndarray,
    setpoint: float = 1.0,
    title: str = "Перехідний процес",
    figsize: Tuple[int, int] = (12, 6),
) -> Tuple[Figure, Axes]:
    """
    Plot step response.
    Побудова перехідного процесу.

    Args:
        t: Time array
        y: Output array
        setpoint: Reference value
        title: Plot title
        figsize: Figure size

    Returns:
        Figure and axes
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(t, y, "b-", linewidth=1.5, label="Вихід y(t)")
    ax.axhline(
        y=setpoint,
        color="r",
        linestyle="--",
        linewidth=1,
        label=f"Уставка = {setpoint}",
    )

    # Performance metrics
    if len(y) > 0 and np.max(y) > 0:
        overshoot = (np.max(y) - setpoint) / setpoint * 100

        # Find settling time (2% criterion)
        settled = np.abs(y - setpoint) < 0.02 * setpoint
        if np.any(settled):
            settling_idx = np.where(settled)[0]
            if len(settling_idx) > 0:
                # Find last index where signal leaves 2% band
                for i in range(len(settled) - 1, -1, -1):
                    if not settled[i]:
                        settling_time = t[min(i + 1, len(t) - 1)]
                        break
                else:
                    settling_time = t[-1]

                ax.axvline(
                    x=settling_time,
                    color="g",
                    linestyle=":",
                    linewidth=1,
                    label=f"Час встановлення = {settling_time:.2f}",
                )

        if overshoot > 0:
            ax.annotate(
                f"Перерегулювання: {overshoot:.1f}%",
                xy=(t[np.argmax(y)], np.max(y)),
                xytext=(t[np.argmax(y)] + 10, np.max(y) + 0.05),
                arrowprops=dict(arrowstyle="->", color="gray"),
                fontsize=10,
            )

    ax.set_xlabel(r"Час $t$, с", fontsize=12)
    ax.set_ylabel(r"$y(t)$", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True)

    plt.tight_layout()
    return fig, ax


def plot_comparison(
    data: List[Tuple[np.ndarray, np.ndarray, str]],
    xlabel: str = "t",
    ylabel: str = "y",
    title: str = "Порівняння",
    figsize: Tuple[int, int] = (12, 6),
) -> Tuple[Figure, Axes]:
    """
    Plot multiple curves for comparison.
    Порівняльний графік кількох кривих.

    Args:
        data: List of (x, y, label) tuples
        xlabel: X-axis label
        ylabel: Y-axis label
        title: Plot title
        figsize: Figure size

    Returns:
        Figure and axes
    """
    fig, ax = plt.subplots(figsize=figsize)

    colors = ["b", "g", "r", "m", "c", "y", "k"]

    for i, (x, y, label) in enumerate(data):
        ax.plot(x, y, color=colors[i % len(colors)], linewidth=1.5, label=label)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True)

    plt.tight_layout()
    return fig, ax


def create_results_table(results: dict, title: str = "Результати") -> str:
    """
    Create formatted results table.
    Створення форматованої таблиці результатів.

    Args:
        results: Dictionary of results
        title: Table title

    Returns:
        Formatted string
    """
    lines = [
        "=" * 60,
        title.center(60),
        "=" * 60,
    ]

    max_key_len = max(len(str(k)) for k in results.keys())

    for key, value in results.items():
        if isinstance(value, float):
            lines.append(f"{key:<{max_key_len}} : {value:>15.6f}")
        else:
            lines.append(f"{key:<{max_key_len}} : {value:>15}")

    lines.append("=" * 60)

    return "\n".join(lines)
