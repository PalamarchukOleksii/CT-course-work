#!/usr/bin/env python3
"""
Comprehensive parameter calculation script.
Повний розрахунок параметрів системи.

Equivalent to the original calc.py with organized output.
"""

import sys

sys.path.insert(0, "..")

import numpy as np
import pandas as pd

from src.config import SystemParameters
from src.optimization import ResonanceOptimizer, calculate_optimal_parameters
from src.frequency import (
    calculate_phase,
    calculate_amplitude,
    calculate_amplitude_no_dac,
    find_resonant_frequency,
)


def calculate_all_parameters(params: SystemParameters) -> dict:
    """Calculate all system parameters."""
    k = params.k
    T_list = params.T_list
    tau = params.tau

    # Continuous system analysis
    w_phi_n = find_resonant_frequency(k, T_list, tau, T0=0)
    w_H_n = w_phi_n / np.sqrt(2)
    w_B_n = w_phi_n * np.sqrt(2)

    A_phi_n = calculate_amplitude_no_dac(w_phi_n, k, T_list)
    A_H_n = calculate_amplitude_no_dac(w_H_n, k, T_list)
    A_B_n = calculate_amplitude_no_dac(w_B_n, k, T_list)

    Phi_A_n = A_B_n / A_H_n

    phase_H_n = calculate_phase(w_H_n, T_list, tau, T0=0)
    phase_B_n = calculate_phase(w_B_n, T_list, tau, T0=0)
    Phi_phase_n = phase_B_n - phase_H_n

    # Optimal parameters
    T0_opt = (0.5742 * (Phi_A_n**0.5742) * (Phi_phase_n**0.9394)) / w_phi_n
    TI_opt = (4.061 * (Phi_A_n**-0.3387) * (Phi_phase_n**0.2075)) / w_phi_n
    Kp_opt = (1 / (2 * A_phi_n)) * (
        1 + 1.189 * (Phi_A_n**0.7139) * ((1.852 - Phi_phase_n) ** 0.8643)
    )

    # Digital system with optimal T0
    w_phi = find_resonant_frequency(k, T_list, tau, T0=T0_opt)
    w_H = w_phi / np.sqrt(2)
    w_B = w_phi * np.sqrt(2)

    A_phi = calculate_amplitude(w_phi, k, T_list, T0_opt)
    A_H = calculate_amplitude(w_H, k, T_list, T0_opt)
    A_B = calculate_amplitude(w_B, k, T_list, T0_opt)

    Phi_A = A_B / A_H

    phase_H = calculate_phase(w_H, T_list, tau, T0_opt)
    phase_B = calculate_phase(w_B, T_list, tau, T0_opt)
    Phi_phase = phase_B - phase_H

    return {
        # System parameters
        "k": k,
        "T1": T_list[0],
        "T2": T_list[1] if len(T_list) > 1 else "-",
        "T3": T_list[2] if len(T_list) > 2 else "-",
        "tau": tau,
        # Continuous system
        "w_phi_n": round(w_phi_n, 6),
        "w_H_n": round(w_H_n, 6),
        "w_B_n": round(w_B_n, 6),
        "A(w_phi_n)": round(A_phi_n, 6),
        "Phi_A_n": round(Phi_A_n, 6),
        "Phi_phase_n": round(Phi_phase_n, 6),
        # Optimal parameters
        "T0_opt": round(T0_opt, 4),
        "TI_opt": round(TI_opt, 4),
        "Kp_opt": round(Kp_opt, 6),
        # Digital system
        "w_phi": round(w_phi, 6),
        "w_H": round(w_H, 6),
        "w_B": round(w_B, 6),
        "A(w_phi)": round(A_phi, 6),
        "Phi_A": round(Phi_A, 6),
        "Phi_phase": round(Phi_phase, 6),
    }


def main():
    """Main calculation routine."""

    # Define systems to analyze
    systems = {
        "Система 3-го порядку": SystemParameters(k=8.29, T1=95, T2=41, T3=21, tau=52),
        "Система 2-го порядку": SystemParameters(k=8.29, T1=95, T2=41, T3=0, tau=52),
    }

    print("=" * 80)
    print("РОЗРАХУНОК ПАРАМЕТРІВ ПІ-РЕГУЛЯТОРА".center(80))
    print("=" * 80)

    all_results = {}

    for name, params in systems.items():
        print(f"\n{'=' * 60}")
        print(f"  {name}")
        print(f"{'=' * 60}")

        results = calculate_all_parameters(params)
        all_results[name] = results

        print(f"\nВхідні параметри:")
        print(f"  k = {results['k']}")
        print(f"  T1 = {results['T1']}, T2 = {results['T2']}, T3 = {results['T3']}")
        print(f"  τ = {results['tau']}")

        print(f"\nНеперервна система:")
        print(f"  ω_φ_н = {results['w_phi_n']} рад/с")
        print(f"  ω_H_н = {results['w_H_n']} рад/с")
        print(f"  ω_B_н = {results['w_B_n']} рад/с")
        print(f"  A(ω_φ_н) = {results['A(w_phi_n)']}")
        print(f"  Φ_A_н = {results['Phi_A_n']}")
        print(f"  Φ_φ_н = {results['Phi_phase_n']} рад")

        print(f"\nОптимальні параметри:")
        print(f"  T0_опт = {results['T0_opt']} с")
        print(f"  TI_опт = {results['TI_opt']} с")
        print(f"  Kp_опт = {results['Kp_opt']}")

        print(f"\nЦифрова система:")
        print(f"  ω_φ = {results['w_phi']} рад/с")
        print(f"  A(ω_φ) = {results['A(w_phi)']}")
        print(f"  Φ_A = {results['Phi_A']}")
        print(f"  Φ_φ = {results['Phi_phase']} рад")

    # Create and save DataFrame
    df = pd.DataFrame(all_results).T

    print("\n" + "=" * 80)
    print("ЗВЕДЕНА ТАБЛИЦЯ".center(80))
    print("=" * 80)
    print(df.T.to_string())

    # Save results
    output_file = "../output/pi_regulator_results.csv"
    df.T.to_csv(output_file, encoding="utf-8-sig")
    print(f"\n✓ Результати збережені: {output_file}")


if __name__ == "__main__":
    main()
