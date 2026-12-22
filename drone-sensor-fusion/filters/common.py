"""모든 필터가 공유하는 자세 계산, 인터페이스, 실행 루프."""

from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import numpy as np


def wrap_angle(angle):
    """각도를 [-pi, pi) 로 감싼다."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def accel_to_angles(accel: np.ndarray) -> np.ndarray:
    """비력 (..., 3) 에서 roll, pitch (..., 2) 를 계산한다. 선형 가속도가 없다고 가정한다."""
    fx, fy, fz = accel[..., 0], accel[..., 1], accel[..., 2]
    return np.stack([np.arctan2(-fy, -fz), np.arctan2(fx, np.hypot(fy, fz))], axis=-1)


def euler_rates(angles: np.ndarray, gyro: np.ndarray) -> np.ndarray:
    """기체 각속도 [p, q, r] 를 roll, pitch 변화율로 변환한다."""
    s, c = np.sin(angles[0]), np.cos(angles[0])
    p, q, r = gyro
    return np.array([p + (q * s + r * c) * np.tan(angles[1]), q * c - r * s])


class AttitudeFilter(Protocol):
    """필터 공통 인터페이스. 각도는 rad, 각속도는 rad/s, 비력은 m/s^2."""

    angles: np.ndarray  # (2,) roll, pitch
    gyro_bias: np.ndarray  # (2,) x, y 축 바이어스. 추정하지 않는 필터는 NaN

    def initialize(self, accel: np.ndarray) -> None: ...

    def step(self, gyro: np.ndarray, accel: np.ndarray, dt: float) -> None: ...


@dataclass(frozen=True)
class Estimate:
    angles: np.ndarray  # (N, 2) rad
    gyro_bias: np.ndarray  # (N, 2) rad/s
    step_time: float  # s, 필터 한 스텝의 평균 실행 시간


def run_filter(attitude_filter: AttitudeFilter, time: np.ndarray,
               gyro: np.ndarray, accel: np.ndarray) -> Estimate:
    """필터를 처음부터 끝까지 실행한다. Ground Truth 는 받지 않는다.

    스텝 k 의 자이로 입력은 k-1, k 번째 샘플의 평균이다 (docs/DESIGN.md 6.1절).
    """
    n = time.size
    mean_gyro = 0.5 * (gyro[1:] + gyro[:-1])
    intervals = np.diff(time)
    angles, bias = np.empty((n, 2)), np.empty((n, 2))

    attitude_filter.initialize(accel[0])
    angles[0], bias[0] = attitude_filter.angles, attitude_filter.gyro_bias
    elapsed = 0.0
    for k in range(1, n):
        start = perf_counter()
        attitude_filter.step(mean_gyro[k - 1], accel[k], intervals[k - 1])
        elapsed += perf_counter() - start
        angles[k], bias[k] = attitude_filter.angles, attitude_filter.gyro_bias
    return Estimate(angles, bias, elapsed / (n - 1))
