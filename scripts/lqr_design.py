#!/usr/bin/env python3
"""
LQR controller design script.
Проектування LQR регулятора.
"""

import sys

sys.path.insert(0, "..")

import numpy as np
import matplotlib.pyplot as plt

from src.config import SystemParameters
from src.controller import LQRController
from src.optimization import ResonanceOptimizer


def main():
    """Run LQR controller design."""
    # System parameters
    params = SystemParameters(k=8.29, T1=95, T2=41, T3=21, tau=52, T0=0.001)

    print("=" * 60)
    print("LQR регулятор")
    print("Linear Quadratic Regulator")
    print("=" * 60)

    # Get optimal T0 from resonance method
    optimizer = ResonanceOptimizer(params)
    results = optimizer.optimize()
    params.T0 = results.T0_opt

    print(f"\nПараметри системи:")
    print(f"  k = {params.k}")
    print(f"  T1 = {params.T1}, T2 = {params.T2}, T3 = {params.T3}")
    print(f"  tau = {params.tau}")
    print(f"  T0 = {params.T0:.4f} (оптимальний)")

    # Create LQR controller
    print("\nОбчислення LQR регулятора...")
    lqr = LQRController(params, n_iterations=10000)

    print("\n" + "-" * 60)
    print("Матриця коефіцієнтів K:")
    print("-" * 60)
    np.set_printoptions(precision=6, suppress=True)
    print(lqr.K)

    # Simulate for different initial conditions
    initial_conditions = [
        np.array([1, 0, 0]),
        np.array([0, 1, 0]),
        np.array([0, 0, 1]),
        np.array([1, 1, 1]),
    ]

    n_steps = 100

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, x0 in enumerate(initial_conditions):
        X, U = lqr.simulate(x0, n_steps)

        ax = axes[idx]
        ax.plot(range(n_steps + 1), X[0, :], "r-o", markersize=3, label=r"$x_1$")
        ax.plot(range(n_steps + 1), X[1, :], "g-o", markersize=3, label=r"$x_2$")
        ax.plot(range(n_steps + 1), X[2, :], "b-o", markersize=3, label=r"$x_3$")

        ax.set_xlabel("Крок N", fontsize=11)
        ax.set_ylabel("Стан", fontsize=11)
        ax.set_title(f"x(0) = [{x0[0]}, {x0[1]}, {x0[2]}]", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.7)
        ax.axhline(y=0, color="k", linestyle="-", alpha=0.3)

    plt.suptitle("LQR регулятор: відгук на різні початкові умови", fontsize=14)
    plt.tight_layout()
    plt.savefig("../output/lqr_design.png", dpi=150)
    print("\nГрафік збережено: output/lqr_design.png")
    plt.show()


if __name__ == "__main__":
    main()
