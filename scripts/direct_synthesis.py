#!/usr/bin/env python3
"""
Direct synthesis method script.
Метод прямого синтезу.
"""

import sys

sys.path.insert(0, "..")

import numpy as np
import matplotlib.pyplot as plt

from src.config import SystemParameters
from src.controller import PIController
from src.simulation import SystemSimulator
from src.optimization import calculate_lambda_variants


def main():
    """Run direct synthesis analysis."""
    # System parameters
    T0 = 0.343788  # Calculated sampling period

    params = SystemParameters(k=8.29, T1=95, T2=41, T3=21, tau=52, T0=T0)

    print("=" * 60)
    print("Метод прямого синтезу")
    print("Direct Synthesis Method")
    print("=" * 60)

    print(f"\nПараметри системи:")
    print(f"  k = {params.k}")
    print(f"  T1 = {params.T1}")
    print(f"  tau = {params.tau}")
    print(f"  T0 = {params.T0}")

    # Calculate for different lambdas
    variants = calculate_lambda_variants(params)

    print("\n" + "-" * 60)
    print("Параметри регулятора для різних λ:")
    print("-" * 60)
    print(f"{'Варіант':>15} | {'λ':>12} | {'Kp':>12} | {'Ti':>12}")
    print("-" * 60)

    controllers = []
    labels = []

    for name, (lam, Kp, Ti) in variants.items():
        print(f"{name:>15} | {lam:12.6f} | {Kp:12.6f} | {Ti:12.6f}")
        controllers.append(PIController(Kp, Ti, T0))
        labels.append(name)

    # Simulate
    simulator = SystemSimulator(params)
    n_steps = 500

    fig, ax = plt.subplots(figsize=(14, 8))
    colors = ["g", "c", "r", "m"]

    for i, (controller, label) in enumerate(zip(controllers, labels)):
        t, y, _, _ = simulator.simulate_step_response(controller, n_steps)
        ax.plot(t, y, color=colors[i], linewidth=1.5, label=label)

    ax.set_xlabel(r"Час $t$, с", fontsize=14)
    ax.set_ylabel(r"Вихід $y(t)$", fontsize=14)
    ax.set_title(
        "Перехідні процеси для різних значень λ\n(Метод прямого синтезу)", fontsize=16
    )
    ax.legend(fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.axhline(y=1, color="k", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("../output/direct_synthesis.png", dpi=150)
    print("\nГрафік збережено: output/direct_synthesis.png")
    plt.show()


if __name__ == "__main__":
    main()
