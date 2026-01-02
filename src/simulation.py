"""
System simulation functions.
Симуляція системи.
"""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Callable, Tuple, Optional, List
import matplotlib.pyplot as plt

from .config import SystemParameters
from .controller import PIController


class SystemSimulator:
    """
    Digital control system simulator.
    Симулятор цифрової системи керування.
    """

    def __init__(self, params: SystemParameters):
        """
        Initialize simulator.

        Args:
            params: System parameters
        """
        self.params = params
        self.delay_steps = int(params.tau / params.T0) if params.T0 > 0 else 0

    def _object_dynamics(self, t: float, y: np.ndarray, u: float) -> List[float]:
        """
        Object differential equations.
        Диференціальні рівняння об'єкта.
        """
        k = self.params.k
        T1, T2, T3 = self.params.T1, self.params.T2, self.params.T3

        if T3 > 0:
            # Third order
            y1, y2, y3 = y
            dy1 = y2
            dy2 = y3
            dy3 = (
                k * u - (T1 + T2 + T3) * y3 - (T1 * T2 + T1 * T3 + T2 * T3) * y2 - y1
            ) / (T1 * T2 * T3)
            return [dy1, dy2, dy3]
        elif T2 > 0:
            # Second order
            y1, y2 = y
            dy1 = y2
            dy2 = (k * u - (T1 + T2) * y2 - y1) / (T1 * T2)
            return [dy1, dy2]
        else:
            # First order
            return [(k * u - y[0]) / T1]

    def simulate_step_response(
        self, controller: PIController, n_steps: int = 500, setpoint: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Simulate step response with PI controller.
        Симуляція перехідного процесу з ПІ-регулятором.

        Args:
            controller: PI controller instance
            n_steps: Number of simulation steps
            setpoint: Reference value

        Returns:
            Tuple of (time, output, control, error)
        """
        T0 = self.params.T0
        order = self.params.order

        # Initialize arrays
        t = np.arange(0, n_steps * T0, T0)
        y = np.zeros(n_steps)
        u = np.zeros(n_steps)
        e = np.zeros(n_steps)

        # Initial state
        Y = np.zeros(order)
        u_delayed = np.zeros(n_steps)

        controller.reset()

        for n in range(2, n_steps):
            # Calculate error
            e[n] = setpoint - y[n - 1]

            # Controller output
            u[n] = controller.compute(e[n])

            # Apply delay
            if n > self.delay_steps:
                u_delayed[n] = u[n - self.delay_steps]

            # Simulate object
            sol = solve_ivp(
                lambda t, y_state: self._object_dynamics(t, y_state, u_delayed[n]),
                [0, T0],
                Y,
                method="RK45",
            )

            Y = sol.y[:, -1]
            y[n] = Y[0]

        return t, y, u, e

    def simulate_impulse_response(
        self, controller: PIController, n_steps: int = 500
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Simulate impulse response.
        Симуляція імпульсної перехідної характеристики.

        Args:
            controller: PI controller instance
            n_steps: Number of simulation steps

        Returns:
            Tuple of (time, output, control)
        """
        T0 = self.params.T0
        order = self.params.order

        t = np.arange(0, n_steps * T0, T0)
        y = np.zeros(n_steps)
        u = np.zeros(n_steps)

        # Impulse input
        G = np.zeros(n_steps)
        G[5] = 1

        Y = np.zeros(order)
        u_delayed = np.zeros(n_steps)

        controller.reset()

        for n in range(2, n_steps):
            e = G[n] - y[n - 1]
            u[n] = controller.compute(e)

            if n > self.delay_steps:
                u_delayed[n] = u[n - self.delay_steps]

            sol = solve_ivp(
                lambda t, y_state: self._object_dynamics(t, y_state, u_delayed[n]),
                [0, T0],
                Y,
                method="RK45",
            )

            Y = sol.y[:, -1]
            y[n] = Y[0]

        return t, y, u

    def plot_response(
        self,
        t: np.ndarray,
        y: np.ndarray,
        title: str = "Перехідний процес",
        ax: Optional[plt.Axes] = None,
        show: bool = True,
    ) -> plt.Axes:
        """
        Plot system response.
        Побудова графіка перехідного процесу.
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(t, y, "b-", linewidth=1.5)
        ax.set_xlabel(r"Час $t$, с", fontsize=12)
        ax.set_ylabel(r"$y(t)$", fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.grid(True)

        if show:
            plt.tight_layout()
            plt.show()

        return ax


def compare_responses(
    params: SystemParameters,
    controllers: List[PIController],
    labels: List[str],
    n_steps: int = 500,
    figsize: Tuple[int, int] = (12, 6),
) -> None:
    """
    Compare responses with different controllers.
    Порівняння перехідних процесів з різними регуляторами.

    Args:
        params: System parameters
        controllers: List of controllers
        labels: Labels for each controller
        n_steps: Number of simulation steps
        figsize: Figure size
    """
    simulator = SystemSimulator(params)

    fig, ax = plt.subplots(figsize=figsize)
    colors = ["b", "g", "r", "m", "c", "y"]

    for i, (controller, label) in enumerate(zip(controllers, labels)):
        t, y, _, _ = simulator.simulate_step_response(controller, n_steps)
        ax.plot(t, y, color=colors[i % len(colors)], linewidth=1.5, label=label)

    ax.set_xlabel(r"Час $t$, с", fontsize=12)
    ax.set_ylabel(r"$y(t)$", fontsize=12)
    ax.set_title("Порівняння перехідних процесів", fontsize=14)
    ax.grid(True)
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.show()
