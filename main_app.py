#!/usr/bin/env python3
"""
Control Theory Course Work - Main Entry Point
Комп'ютерна Теорія - Курсова робота

Interactive CLI for digital control system analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

from src.config import SystemParameters, SYSTEM_CONFIGS, get_default_system
from src.frequency import bode_plot_data, find_resonant_frequency
from src.stability import (
    JuryStabilityAnalyzer,
    check_stability_roots,
    mikhailov_criterion,
)
from src.controller import PIController, LQRController
from src.simulation import SystemSimulator, compare_responses
from src.optimization import ResonanceOptimizer, calculate_lambda_variants
from src.visualization import (
    setup_plot_style,
    plot_bode,
    plot_nyquist,
    plot_step_response,
    create_results_table,
)


class ControlSystemAnalyzer:
    """Main application class for control system analysis."""

    def __init__(self, params: Optional[SystemParameters] = None):
        """Initialize analyzer with system parameters."""
        self.params = params or get_default_system()
        setup_plot_style()

        print("\n" + "=" * 60)
        print("Аналізатор систем автоматичного керування".center(60))
        print("Control System Analyzer".center(60))
        print("=" * 60)
        self._print_params()

    def _print_params(self):
        """Print current system parameters."""
        print(f"\nПоточні параметри системи:")
        print(f"  k   = {self.params.k}")
        print(f"  T1  = {self.params.T1}")
        print(f"  T2  = {self.params.T2}")
        print(f"  T3  = {self.params.T3}")
        print(f"  tau = {self.params.tau}")
        print(f"  T0  = {self.params.T0}")
        print(f"  Порядок системи: {self.params.order}")

    def run(self):
        """Run interactive menu."""
        while True:
            print("\n" + "-" * 40)
            print("Оберіть опцію:")
            print("-" * 40)
            print("1. Аналіз стійкості за Джурі")
            print("2. Метод прямого синтезу")
            print("3. Метод резонансу (оптимізація)")
            print("4. Перевірка стійкості (корені/Михайлов)")
            print("5. LQR регулятор")
            print("6. Діаграма Боде")
            print("7. Діаграма Найквіста")
            print("8. Змінити параметри системи")
            print("9. Розрахунок параметрів регулятора")
            print("0. Вихід")
            print("-" * 40)

            try:
                choice = input("Ваш вибір: ").strip()

                if choice == "1":
                    self._jury_analysis()
                elif choice == "2":
                    self._direct_synthesis()
                elif choice == "3":
                    self._resonance_optimization()
                elif choice == "4":
                    self._stability_check()
                elif choice == "5":
                    self._lqr_controller()
                elif choice == "6":
                    self._bode_plot()
                elif choice == "7":
                    self._nyquist_plot()
                elif choice == "8":
                    self._change_params()
                elif choice == "9":
                    self._calculate_controller()
                elif choice == "0":
                    print("\nДо побачення!")
                    break
                else:
                    print("Невірний вибір. Спробуйте ще раз.")

            except KeyboardInterrupt:
                print("\n\nПерервано користувачем.")
                break
            except Exception as e:
                print(f"\nПомилка: {e}")

    def _jury_analysis(self):
        """Jury stability analysis."""
        print("\n--- Аналіз стійкості за критерієм Джурі ---")

        analyzer = JuryStabilityAnalyzer(self.params)
        eps_range = np.arange(0.01, 0.06, 0.01)

        eps_vals, T0_no_tau, T0_with_tau = analyzer.plot_stability_regions(
            eps_range, show=False
        )

        print("\nРезультати:")
        print(f"{'ε':>8} | {'T0 (без τ)':>12} | {'T0 (з τ)':>12}")
        print("-" * 38)
        for e, t1, t2 in zip(eps_vals, T0_no_tau, T0_with_tau):
            print(f"{e:8.4f} | {t1:12.4f} | {t2:12.4f}")

        plt.show()

    def _direct_synthesis(self):
        """Direct synthesis method."""
        print("\n--- Метод прямого синтезу ---")

        # Get T0 from input or calculate
        T0_input = input(f"T0 [{self.params.T0}]: ").strip()
        T0 = float(T0_input) if T0_input else self.params.T0

        self.params.T0 = T0

        # Calculate for different lambdas
        variants = calculate_lambda_variants(self.params)

        print("\nПараметри регулятора:")
        print(f"{'Варіант':>15} | {'λ':>10} | {'Kp':>12} | {'Ti':>12}")
        print("-" * 56)

        controllers = []
        labels = []

        for name, (lam, Kp, Ti) in variants.items():
            print(f"{name:>15} | {lam:10.6f} | {Kp:12.6f} | {Ti:12.6f}")
            controllers.append(PIController(Kp, Ti, T0))
            labels.append(name)

        # Simulate
        n_steps = int(input("Кількість кроків симуляції [500]: ").strip() or "500")
        compare_responses(self.params, controllers, labels, n_steps)

    def _resonance_optimization(self):
        """Resonance method optimization."""
        print("\n--- Оптимізація методом резонансу ---")

        optimizer = ResonanceOptimizer(self.params)
        results = optimizer.optimize()

        print("\nРезультати оптимізації:")
        print(f"  Резонансна частота (неперервна): ω_φ_н = {results.w_phi_n:.6f}")
        print(f"  Амплітуда A(ω_φ_н) = {results.A_phi_n:.6f}")
        print(f"  Φ_A = {results.Phi_A_n:.6f}")
        print(f"  Φ_φ = {results.Phi_phase_n:.6f}")
        print(f"\nОптимальні параметри:")
        print(f"  T0_опт = {results.T0_opt:.4f}")
        print(f"  TI_опт = {results.TI_opt:.4f}")
        print(f"  Kp_опт = {results.Kp_opt:.6f}")
        print(f"\nПараметри цифрової системи:")
        print(f"  ω_φ = {results.w_phi:.6f}")
        print(f"  A(ω_φ) = {results.A_phi:.6f}")
        print(f"  Φ_A = {results.Phi_A:.6f}")
        print(f"  Φ_φ = {results.Phi_phase:.6f}")

        # Update and simulate
        self.params.T0 = results.T0_opt
        controller = PIController(results.Kp_opt, results.TI_opt, results.T0_opt)
        simulator = SystemSimulator(self.params)

        n_steps = int(input("\nКількість кроків симуляції [500]: ").strip() or "500")
        t, y, u, e = simulator.simulate_step_response(controller, n_steps)

        fig, ax = plot_step_response(
            t,
            y,
            title=f"Перехідний процес (Kp={results.Kp_opt:.4f}, Ti={results.TI_opt:.2f})",
        )
        plt.show()

    def _stability_check(self):
        """Stability check using roots or Mikhailov."""
        print("\n--- Перевірка стійкості ---")
        print("1. Кореневий годограф")
        print("2. Критерій Михайлова")

        method = input("Метод [1]: ").strip() or "1"

        # Build characteristic equation
        T0 = self.params.T0
        d = int(self.params.tau / T0)

        # Get controller parameters
        optimizer = ResonanceOptimizer(self.params)
        results = optimizer.optimize()
        Kp = results.Kp_opt
        Ti = results.TI_opt

        # Build polynomial coefficients
        a_coef = 1 - (self.params.tau - d * T0) / T0
        C1 = 1 - np.exp(-a_coef * T0 / self.params.T1)
        C2 = np.exp(-a_coef * T0 / self.params.T1) - np.exp(-T0 / self.params.T1)
        C3 = np.exp(-T0 / self.params.T1)

        deg = d + 3
        p = np.zeros(deg + 1)
        p[0] = Ti
        p[1] = Ti * (-1 - C3)
        p[2] = Ti * C3
        p[-1] = -self.params.k * C2 * Ti * Kp
        p[-2] += self.params.k * Kp * (C2 * (T0 + Ti) - C1 * Ti)
        p[-3] += self.params.k * Kp * C1 * (T0 + Ti)

        if method == "1":
            roots, is_stable = check_stability_roots(p)
            print(f"\nСистема {'стійка' if is_stable else 'нестійка'}")
            print(f"Максимальний модуль кореня: {np.max(np.abs(roots)):.6f}")
        else:
            p_norm = p / Ti
            hodograph, quadrants = mikhailov_criterion(p_norm, T0)
            print(f"\nПройдено квадрантів: {quadrants:.2f}")

        plt.show()

    def _lqr_controller(self):
        """LQR controller design and simulation."""
        print("\n--- LQR регулятор ---")

        # Get initial conditions
        x1 = float(input("x0[1] [1]: ").strip() or "1")
        x2 = float(input("x0[2] [0]: ").strip() or "0")
        x3 = float(input("x0[3] [0]: ").strip() or "0")
        x0 = np.array([x1, x2, x3])

        # Get optimal T0
        optimizer = ResonanceOptimizer(self.params)
        results = optimizer.optimize()
        self.params.T0 = results.T0_opt

        # Create LQR controller
        lqr = LQRController(self.params)

        print(f"\nМатриця коефіцієнтів K:")
        print(lqr.K)

        n_steps = int(input("Кількість кроків [100]: ").strip() or "100")
        X, U = lqr.simulate(x0, n_steps)

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(range(n_steps + 1), X[0, :], "r-o", markersize=3, label="x₁")
        ax.plot(range(n_steps + 1), X[1, :], "g-o", markersize=3, label="x₂")
        ax.plot(range(n_steps + 1), X[2, :], "b-o", markersize=3, label="x₃")
        ax.set_xlabel("N")
        ax.set_ylabel("Стан")
        ax.set_title(f"LQR: x(0) = [{x1}, {x2}, {x3}]")
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        plt.show()

    def _bode_plot(self):
        """Plot Bode diagram."""
        print("\n--- Діаграма Боде ---")
        fig, _ = plot_bode(self.params, self.params.T0)
        plt.show()

    def _nyquist_plot(self):
        """Plot Nyquist diagram."""
        print("\n--- Діаграма Найквіста ---")
        fig, _ = plot_nyquist(self.params)
        plt.show()

    def _change_params(self):
        """Change system parameters."""
        print("\n--- Зміна параметрів ---")

        k = input(f"k [{self.params.k}]: ").strip()
        T1 = input(f"T1 [{self.params.T1}]: ").strip()
        T2 = input(f"T2 [{self.params.T2}]: ").strip()
        T3 = input(f"T3 [{self.params.T3}]: ").strip()
        tau = input(f"tau [{self.params.tau}]: ").strip()
        T0 = input(f"T0 [{self.params.T0}]: ").strip()

        self.params = SystemParameters(
            k=float(k) if k else self.params.k,
            T1=float(T1) if T1 else self.params.T1,
            T2=float(T2) if T2 else self.params.T2,
            T3=float(T3) if T3 else self.params.T3,
            tau=float(tau) if tau else self.params.tau,
            T0=float(T0) if T0 else self.params.T0,
        )

        self._print_params()

    def _calculate_controller(self):
        """Calculate and display controller parameters."""
        print("\n--- Розрахунок параметрів регулятора ---")

        optimizer = ResonanceOptimizer(self.params)
        results = optimizer.optimize()

        table = {
            "k": self.params.k,
            "T1": self.params.T1,
            "T2": self.params.T2,
            "T3": self.params.T3,
            "τ": self.params.tau,
            "ω_φ_н": results.w_phi_n,
            "A(ω_φ_н)": results.A_phi_n,
            "Φ_A_н": results.Phi_A_n,
            "Φ_φ_н": results.Phi_phase_n,
            "T0_опт": results.T0_opt,
            "TI_опт": results.TI_opt,
            "Kp_опт": results.Kp_opt,
            "ω_φ": results.w_phi,
            "A(ω_φ)": results.A_phi,
            "Φ_A": results.Phi_A,
            "Φ_φ": results.Phi_phase,
        }

        print(create_results_table(table, "Параметри ПІ-регулятора"))


def main():
    """Main entry point."""
    # Default parameters
    params = SystemParameters(k=8.29, T1=95, T2=41, T3=21, tau=52, T0=33.8088)

    analyzer = ControlSystemAnalyzer(params)
    analyzer.run()


if __name__ == "__main__":
    main()
