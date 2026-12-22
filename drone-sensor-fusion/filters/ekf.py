"""Extended Kalman Filter (docs/DESIGN.md 6.4~6.6절)."""

import numpy as np

from config.parameters import GRAVITY, FilterConfig
from filters import model
from filters.common import accel_to_angles, wrap_angle


def transition_jacobian(x: np.ndarray, gyro: np.ndarray, dt: float) -> np.ndarray:
    """F = df/dx."""
    roll, pitch, _, bias_y = x
    q, r = gyro[1] - bias_y, gyro[2]
    s, c, t = np.sin(roll), np.cos(roll), np.tan(pitch)
    a, b = q * s + r * c, q * c - r * s
    return np.array([
        [1 + dt * b * t, dt * a * (1 + t**2), -dt, -dt * s * t],
        [-dt * a, 1, 0, -dt * c],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])


def measurement_jacobian(x: np.ndarray) -> np.ndarray:
    """H = dh/dx."""
    sr, cr, sp, cp = np.sin(x[0]), np.cos(x[0]), np.sin(x[1]), np.cos(x[1])
    return GRAVITY * np.array([
        [0, cp, 0, 0],
        [-cr * cp, sr * sp, 0, 0],
        [sr * cp, cr * sp, 0, 0],
    ])


class ExtendedKalmanFilter:
    """결합 비선형 모델을 매 스텝 현재 추정값에서 선형화한다."""

    def __init__(self, config: FilterConfig) -> None:
        self.config = config
        self.R = model.measurement_noise(config)
        self.x = np.zeros(4)
        self.P = model.initial_covariance(config)

    @property
    def angles(self) -> np.ndarray:
        return self.x[:2].copy()

    @property
    def gyro_bias(self) -> np.ndarray:
        return self.x[2:].copy()

    def initialize(self, accel: np.ndarray) -> None:
        self.x = np.concatenate([accel_to_angles(accel), np.zeros(2)])
        self.P = model.initial_covariance(self.config)

    def predict(self, gyro: np.ndarray, dt: float) -> None:
        F = transition_jacobian(self.x, gyro, dt)
        Q = model.process_noise(self.x[1], dt, self.config)
        self.x = model.transition(self.x, gyro, dt)
        self.P = F @ self.P @ F.T + Q

    def update(self, accel: np.ndarray) -> None:
        H = measurement_jacobian(self.x)
        innovation = model.normalize_accel(accel) - model.measurement(self.x)
        S = H @ self.P @ H.T + self.R
        K = np.linalg.solve(S, H @ self.P).T  # P H^T S^-1, S 와 P 는 대칭
        self.x = self.x + K @ innovation
        self.x[:2] = wrap_angle(self.x[:2])
        I_KH = np.eye(4) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

    def step(self, gyro: np.ndarray, accel: np.ndarray, dt: float) -> None:
        self.predict(gyro, dt)
        self.update(accel)
