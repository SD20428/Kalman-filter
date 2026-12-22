"""선형 Kalman Filter (docs/DESIGN.md 6.3절)."""

import numpy as np

from config.parameters import GRAVITY, FilterConfig
from filters.common import accel_to_angles, euler_rates, wrap_angle


def axis_process_noise(dt: float, gyro_noise_std: float, bias_walk: float) -> np.ndarray:
    """한 축 [각도, 바이어스] 의 프로세스 노이즈 (docs/DESIGN.md 6.6절)."""
    q = bias_walk**2 * np.array([[dt**3 / 3, -(dt**2) / 2], [-(dt**2) / 2, dt]])
    q[0, 0] += (gyro_noise_std * dt) ** 2
    return q


class AxisKalmanFilter:
    """한 축의 각도와 자이로 바이어스를 추정하는 2상태 필터."""

    H = np.array([[1.0, 0.0]])

    def __init__(self, config: FilterConfig) -> None:
        self.gyro_noise_std = config.gyro_noise_std_rad
        self.bias_walk = config.gyro_bias_walk_rad
        self.R = np.array([[(config.accel_noise_std / GRAVITY) ** 2]])
        self.P0 = np.diag([config.initial_angle_std_rad**2, config.initial_bias_std_rad**2])
        self.initialize(0.0)

    def initialize(self, angle: float) -> None:
        self.x = np.array([angle, 0.0])
        self.P = self.P0.copy()

    def predict(self, rate: float, dt: float) -> None:
        """x = F x + B u, P = F P F^T + Q. rate 는 바이어스를 빼지 않은 각도 변화율이다."""
        F = np.array([[1.0, -dt], [0.0, 1.0]])
        B = np.array([dt, 0.0])
        self.x = F @ self.x + B * rate
        self.P = F @ self.P @ F.T + axis_process_noise(dt, self.gyro_noise_std, self.bias_walk)

    def update(self, measured_angle: float) -> None:
        innovation = wrap_angle(measured_angle - self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T / S  # S 가 1x1 이므로 역행렬 대신 나눈다
        self.x = self.x + K @ innovation
        self.x[0] = wrap_angle(self.x[0])
        # Joseph 형태: 반올림 오차가 있어도 P 의 대칭성과 양의 정부호성이 유지된다.
        I_KH = np.eye(2) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T


class KalmanFilter:
    """roll 과 pitch 에 독립된 2상태 필터를 하나씩 쓴다.

    coupled=True 이면 예측 입력만 결합 운동학으로 바꾼다. 공분산 전파는 축별 선형 모델 그대로다.
    """

    def __init__(self, config: FilterConfig, coupled: bool = False) -> None:
        self.axes = (AxisKalmanFilter(config), AxisKalmanFilter(config))
        self.coupled = coupled

    @property
    def angles(self) -> np.ndarray:
        return np.array([axis.x[0] for axis in self.axes])

    @property
    def gyro_bias(self) -> np.ndarray:
        return np.array([axis.x[1] for axis in self.axes])

    def initialize(self, accel: np.ndarray) -> None:
        for axis, angle in zip(self.axes, accel_to_angles(accel)):
            axis.initialize(angle)

    def step(self, gyro: np.ndarray, accel: np.ndarray, dt: float) -> None:
        rates = gyro[:2]
        if self.coupled:
            bias = self.gyro_bias
            # predict 가 바이어스를 빼므로 그만큼 더해 둔다.
            rates = euler_rates(self.angles, gyro - np.append(bias, 0.0)) + bias
        for axis, rate, measured in zip(self.axes, rates, accel_to_angles(accel)):
            axis.predict(rate, dt)
            axis.update(measured)
