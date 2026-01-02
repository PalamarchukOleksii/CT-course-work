"""
Controller design and implementation.
Проектування та реалізація регуляторів.
"""

import numpy as np
from scipy import linalg
from typing import Tuple, List, Optional
from dataclasses import dataclass

from .config import SystemParameters


@dataclass
class PICoefficients:
    """PI controller coefficients."""

    Kp: float  # Proportional gain
    Ti: float  # Integration time
    T0: float  # Sampling period

    @property
    def A0(self) -> float:
        """First difference equation coefficient."""
        return self.Kp * (1 + self.T0 / (2 * self.Ti))

    @property
    def A1(self) -> float:
        """Second difference equation coefficient."""
        return -self.Kp * (1 - self.T0 / (2 * self.Ti))


class PIController:
    """
    Digital PI controller.
    Цифровий ПІ-регулятор.
    """

    def __init__(self, Kp: float, Ti: float, T0: float, Td: float = 0):
        """
        Initialize PI(D) controller.

        Args:
            Kp: Proportional gain
            Ti: Integration time constant
            T0: Sampling period
            Td: Derivative time constant (0 for PI)
        """
        self.Kp = Kp
        self.Ti = Ti
        self.T0 = T0
        self.Td = Td

        # Difference equation coefficients
        self.A0 = Kp * (1 + T0 / (2 * Ti))
        self.A1 = -Kp * (1 - T0 / (2 * Ti))
        self.A2 = 0  # For PI controller

        # State
        self.u_prev = 0.0
        self.e_prev = 0.0
        self.e_prev2 = 0.0

    def reset(self):
        """Reset controller state."""
        self.u_prev = 0.0
        self.e_prev = 0.0
        self.e_prev2 = 0.0

    def compute(self, error: float) -> float:
        """
        Compute control signal.
        Розрахунок керуючого впливу.

        Args:
            error: Current error signal

        Returns:
            Control signal u
        """
        u = (
            self.u_prev
            + self.A0 * error
            + self.A1 * self.e_prev
            + self.A2 * self.e_prev2
        )

        # Update state
        self.e_prev2 = self.e_prev
        self.e_prev = error
        self.u_prev = u

        return u

    @classmethod
    def from_direct_synthesis(
        cls, params: SystemParameters, lambda_factor: float = 1.0
    ) -> "PIController":
        """
        Create PI controller using direct synthesis method.
        Створення ПІ-регулятора методом прямого синтезу.

        Args:
            params: System parameters
            lambda_factor: Lambda coefficient (1/T1 * factor)

        Returns:
            PIController instance
        """
        T0 = params.T0
        d = int(params.tau / T0)
        lam = 1 / (lambda_factor * params.T1)

        term_exp = np.exp(T0 / params.T1)
        Kp = (1 - np.exp(-lam * T0)) / (
            params.k * (term_exp - 1) * (1 + d * (1 - np.exp(-lam * T0)))
        )
        Ti = T0 / (term_exp - 1)

        return cls(Kp, Ti, T0)


class LQRController:
    """
    Linear Quadratic Regulator for discrete systems.
    Лінійно-квадратичний регулятор для дискретних систем.
    """

    def __init__(
        self,
        params: SystemParameters,
        Q: Optional[np.ndarray] = None,
        R: float = 1.0,
        n_iterations: int = 10000,
    ):
        """
        Initialize LQR controller.

        Args:
            params: System parameters
            Q: State weighting matrix
            R: Control weighting scalar
            n_iterations: Number of Riccati iterations
        """
        self.params = params
        self.n_iterations = n_iterations

        # Build state-space matrices
        self._build_state_space()

        # Discretize
        self._discretize()

        # Default weights
        n = self.A.shape[0]
        self.Q = Q if Q is not None else np.eye(n)
        self.R = R

        # Compute gain
        self.K = self._compute_gain()

    def _build_state_space(self):
        """Build continuous state-space matrices."""
        T1, T2, T3 = self.params.T1, self.params.T2, self.params.T3

        if T3 > 0:
            # Third order system
            a0 = 1 / (T1 * T2 * T3)
            a1 = (T1 + T2 + T3) / (T1 * T2 * T3)
            a2 = (T1 * T2 + T2 * T3 + T1 * T3) / (T1 * T2 * T3)

            self.A = np.array([[0, 1, 0], [0, 0, 1], [-a0, -a1, -a2]])
            self.b = np.array([[0], [0], [1]])
        elif T2 > 0:
            # Second order system
            self.A = np.array([[0, 1], [-1 / (T1 * T2), -(T1 + T2) / (T1 * T2)]])
            self.b = np.array([[0], [self.params.k / (T1 * T2)]])
        else:
            # First order system
            self.A = np.array([[-1 / T1]])
            self.b = np.array([[self.params.k / T1]])

    def _discretize(self):
        """Discretize the system using matrix exponential."""
        T0 = self.params.T0
        n = self.A.shape[0]

        # F = e^(AT0)
        self.F = linalg.expm(self.A * T0)

        # g = A^(-1)(F - I)b
        try:
            A_inv = linalg.inv(self.A)
            self.g = A_inv @ (self.F - np.eye(n)) @ self.b
        except np.linalg.LinAlgError:
            # Use numerical integration for singular A
            dt = T0 / 100
            self.g = np.zeros_like(self.b)
            for t in np.arange(0, T0, dt):
                self.g += linalg.expm(self.A * t) @ self.b * dt

    def _compute_gain(self) -> np.ndarray:
        """
        Compute LQR gain using backward Riccati recursion.
        Розрахунок коефіцієнтів LQR зворотною рекурсією Ріккаті.
        """
        n = self.A.shape[0]
        L = self.Q.copy()

        for _ in range(self.n_iterations):
            term1 = self.F.T @ L @ self.F + self.Q
            term2_num = self.F.T @ L @ self.g
            term2_den = (self.g.T @ L @ self.g + self.R)[0, 0]
            term2_right = self.g.T @ L @ self.F

            L = term1 - (term2_num / term2_den) @ term2_right

        # Final gain
        denom = (self.g.T @ L @ self.g + self.R)[0, 0]
        K = (1.0 / denom) * (self.g.T @ L @ self.F)

        return K

    def compute(self, state: np.ndarray) -> float:
        """
        Compute control signal.

        Args:
            state: Current state vector

        Returns:
            Control signal u
        """
        return -float(self.K @ state.reshape(-1, 1))

    def simulate(self, x0: np.ndarray, n_steps: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate closed-loop response.
        Симуляція замкненої системи.

        Args:
            x0: Initial state
            n_steps: Number of simulation steps

        Returns:
            Tuple of (states, controls)
        """
        n = len(x0)
        X = np.zeros((n, n_steps + 1))
        U = np.zeros(n_steps)

        X[:, 0] = x0

        for k in range(n_steps):
            state = X[:, k].reshape(-1, 1)
            u = -float(self.K @ state)
            U[k] = u
            X[:, k + 1] = ((self.F - self.g @ self.K) @ state).flatten()

        return X, U
