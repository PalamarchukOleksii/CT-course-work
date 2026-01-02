#!/usr/bin/env python3
"""
Resonance method optimization script.
Оптимізація методом резонансу.
"""

import sys

sys.path.insert(0, "..")

import numpy as np
import matplotlib.pyplot as plt

from src.config import SystemParameters
from src.controller import PIController
from src.simulation import SystemSimulator
from src.optimization import ResonanceOptimizer
from src.visualization import plot_step_response


def main():
    """Run resonance method optimization."""
    # System parameters
    params = SystemParameters(
        k=8.29,
        T1=95,
        T2=41,
        T3=21,
        tau=52,
        T0=0.001,  # Initial value, will be optimized
    )

    print("=" * 60)
    print("Оптимізація методом резонансу")
    print("Resonance Method Optimization")
    print("=" * 60)

    print(f"\nПараметри системи:")
    print(f"  k = {params.k}")
    print(f"  T1 = {params.T1}, T2 = {params.T2}, T3 = {params.T3}")
    print(f"  tau = {params.tau}")

    # Optimize
    optimizer = ResonanceOptimizer(params)
    results = optimizer.optimize()

    print("\n" + "-" * 60)
    print("Результати оптимізації (неперервна система):")
    print("-" * 60)
    print(f"  Резонансна частота ω_φ_н = {results.w_phi_n:.6f} рад/с")
    print(f"  Амплітуда A(ω_φ_н) = {results.A_phi_n:.6f}")
    print(f"  Відношення амплітуд Φ_A_н = {results.Phi_A_n:.6f}")
    print(f"  Різниця фаз Φ_φ_н = {results.Phi_phase_n:.6f} рад")

    print("\n" + "-" * 60)
    print("Оптимальні параметри регулятора:")
    print("-" * 60)
    print(f"  T0_опт = {results.T0_opt:.4f} с")
    print(f"  TI_опт = {results.TI_opt:.4f} с")
    print(f"  Kp_опт = {results.Kp_opt:.6f}")

    print("\n" + "-" * 60)
    print("Параметри цифрової системи:")
    print("-" * 60)
    print(f"  Резонансна частота ω_φ = {results.w_phi:.6f} рад/с")
    print(f"  Амплітуда A(ω_φ) = {results.A_phi:.6f}")
    print(f"  Відношення амплітуд Φ_A = {results.Phi_A:.6f}")
    print(f"  Різниця фаз Φ_φ = {results.Phi_phase:.6f} рад")

    # Simulate with optimal parameters
    params.T0 = results.T0_opt
    controller = PIController(results.Kp_opt, results.TI_opt, results.T0_opt)
    simulator = SystemSimulator(params)

    n_steps = 500
    t, y, u, e = simulator.simulate_step_response(controller, n_steps)

    # Calculate performance metrics
    steady_state = y[-50:].mean()
    overshoot = (np.max(y) - 1) * 100 if np.max(y) > 1 else 0

    # Find settling time (2% criterion)
    settled = np.abs(y - 1) < 0.02
    settling_time = t[np.where(settled)[0][0]] if np.any(settled) else t[-1]

    print("\n" + "-" * 60)
    print("Показники якості перехідного процесу:")
    print("-" * 60)
    print(f"  Сталий стан = {steady_state:.4f}")
    print(f"  Перерегулювання = {overshoot:.2f}%")
    print(f"  Час встановлення (2%) ≈ {settling_time:.2f} с")

    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Response plot
    axes[0].plot(t, y, "b-", linewidth=1.5, label="Вихід y(t)")
    axes[0].axhline(y=1, color="r", linestyle="--", alpha=0.7, label="Уставка")
    axes[0].axhline(y=1.02, color="g", linestyle=":", alpha=0.5)
    axes[0].axhline(y=0.98, color="g", linestyle=":", alpha=0.5)
    axes[0].set_xlabel(r"Час $t$, с", fontsize=12)
    axes[0].set_ylabel(r"$y(t)$", fontsize=12)
    axes[0].set_title(
        f"Перехідний процес (Kp={results.Kp_opt:.4f}, Ti={results.TI_opt:.2f}, T0={results.T0_opt:.2f})",
        fontsize=14,
    )
    axes[0].legend(fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.7)

    # Control signal plot
    axes[1].plot(t, u, "g-", linewidth=1.5)
    axes[1].set_xlabel(r"Час $t$, с", fontsize=12)
    axes[1].set_ylabel(r"Керування $u(t)$", fontsize=12)
    axes[1].set_title("Керуючий вплив", fontsize=14)
    axes[1].grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout()
    plt.savefig("../output/resonance_optimization.png", dpi=150)
    print("\nГрафік збережено: output/resonance_optimization.png")
    plt.show()


if __name__ == "__main__":
    main()
