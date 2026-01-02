#!/usr/bin/env python3
"""
Jury stability analysis script.
Аналіз стійкості за критерієм Джурі.
"""

import sys

sys.path.insert(0, "..")

import numpy as np
import matplotlib.pyplot as plt

from src.config import SystemParameters
from src.stability import JuryStabilityAnalyzer


def main():
    """Run Jury stability analysis."""
    # System parameters
    params = SystemParameters(k=8.29, T1=95, T2=41, T3=21, tau=52, T0=0.001)

    print("=" * 60)
    print("Аналіз стійкості за критерієм Джурі")
    print("Jury Stability Analysis")
    print("=" * 60)

    print(f"\nПараметри системи:")
    print(f"  k = {params.k}")
    print(f"  T1 = {params.T1}")
    print(f"  tau = {params.tau}")

    # Create analyzer
    analyzer = JuryStabilityAnalyzer(params)

    # Epsilon range
    eps_range = np.arange(0.01, 0.06, 0.01)

    # Calculate T0 for both cases
    T0_no_tau = analyzer.find_sampling_period(eps_range, include_tau=False)
    T0_with_tau = analyzer.find_sampling_period(eps_range, include_tau=True)

    # Print results
    print("\n" + "-" * 50)
    print("Результати:")
    print("-" * 50)
    print(f"{'ε':>10} | {'T0 (без τ)':>15} | {'T0 (з τ)':>15}")
    print("-" * 50)

    for eps, t1, t2 in zip(eps_range, T0_no_tau, T0_with_tau):
        print(f"{eps:10.4f} | {t1:15.6f} | {t2:15.6f}")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 8))

    ax.plot(
        eps_range,
        T0_no_tau,
        "m-o",
        linewidth=2,
        markersize=8,
        label=r"$W_0(s) = \frac{k}{T_1 s + 1}$",
    )
    ax.plot(
        eps_range,
        T0_with_tau,
        "r-o",
        linewidth=2,
        markersize=8,
        label=r"$W_0(s) = \frac{k e^{-\tau s}}{T_1 s + 1}$",
    )

    ax.set_xlabel(r"Точність $\epsilon$", fontsize=14)
    ax.set_ylabel(r"Період квантування $T_0$", fontsize=14)
    ax.set_title(
        "Залежність періоду квантування від точності\n(Критерій Джурі)", fontsize=16
    )
    ax.legend(fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout()
    plt.savefig("../output/jury_analysis.png", dpi=150)
    print("\nГрафік збережено: output/jury_analysis.png")
    plt.show()


if __name__ == "__main__":
    main()
