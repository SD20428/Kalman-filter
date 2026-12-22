"""EKF, UKF, PF 가 공유하는 결합 비선형 모델 (docs/DESIGN.md 6.4~6.6절).

상태 x = [roll, pitch, b_x, b_y]. 함수는 (..., 4) 배열을 받아 sigma point 나 입자를 한 번에 처리한다.
"""

import numpy as np

from config.parameters import GRAVITY, FilterConfig
from filters.kalman import axis_process_noise


def transition(x: np.ndarray, gyro: np.ndarray, dt: float) -> np.ndarray:
    """상태 전이 f(x, u). 바이어스는 일정하다고 본다. 각도는 감싸지 않는다."""
    roll, pitch, bias_x, bias_y = np.moveaxis(x, -1, 0)
    p, q, r = gyro[0] - bias_x, gyro[1] - bias_y, gyro[2]
    s, c = np.sin(roll), np.cos(roll)
    return np.stack([
        roll + dt * (p + (q * s + r * c) * np.tan(pitch)),
        pitch + dt * (q * c - r * s),
        bias_x,
        bias_y,
    ], axis=-1)


def measurement(x: np.ndarray) -> np.ndarray:
    """관측 h(x): 선형 가속도가 없을 때의 비력."""
    roll, pitch = x[..., 0], x[..., 1]
    return GRAVITY * np.stack([
        np.sin(pitch), -np.sin(roll) * np.cos(pitch), -np.cos(roll) * np.cos(pitch)], axis=-1)


def normalize_accel(accel: np.ndarray) -> np.ndarray:
    """비력의 방향은 유지하고 크기를 g 로 맞춘 관측값 z 를 만든다.

    h(x) 의 크기는 항상 g 이므로 크기 차이는 자세 정보가 아니다. 0 벡터는 0 으로 남는다.
    """
    norm = np.linalg.norm(accel, axis=-1, keepdims=True)
    return GRAVITY * accel / np.maximum(norm, 1e-9)


def process_noise(pitch: float, dt: float, config: FilterConfig) -> np.ndarray:
    """프로세스 노이즈 Q. 상태 순서에 맞춰 축별 블록을 배치한다."""
    axis = axis_process_noise(dt, config.gyro_noise_std_rad, config.gyro_bias_walk_rad)
    Q = np.zeros((4, 4))
    Q[0::2, 0::2] = Q[1::2, 1::2] = axis
    Q[0, 0] += (config.gyro_noise_std_rad * dt * np.tan(pitch)) ** 2  # 1/cos^2 = 1 + tan^2
    return Q


def measurement_noise(config: FilterConfig) -> np.ndarray:
    return config.accel_noise_std**2 * np.eye(3)


def initial_covariance(config: FilterConfig) -> np.ndarray:
    return np.diag([config.initial_angle_std_rad] * 2 + [config.initial_bias_std_rad] * 2) ** 2
