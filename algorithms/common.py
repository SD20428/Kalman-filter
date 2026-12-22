"""다섯 알고리즘이 공유하는 모델.

상태는 [값, 변화율 센서의 바이어스] 이다.
  예측: 값 += dt * (u - 바이어스)
  측정: z = h(값) + 노이즈
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Model:
    """필터가 알고 있는 정보. 실제값이나 실제 노이즈 설정은 들어 있지 않다."""

    dt: float
    h: Callable
    h_inverse: Callable
    h_derivative: Callable
    measurement_std: float  # 측정 센서 단위
    value_std: float  # 값 단위로 환산한 측정 노이즈. 기준점에서 선형화한 고정값
    initial_value_std: float
    rate_std: float
    bias_std: float
    bias_walk: float

    @property
    def F(self) -> np.ndarray:
        return np.array([[1.0, -self.dt], [0.0, 1.0]])

    @property
    def B(self) -> np.ndarray:
        return np.array([self.dt, 0.0])

    @property
    def Q(self) -> np.ndarray:
        dt = self.dt
        walk = self.bias_walk**2 * np.array([[dt**3 / 3, -(dt**2) / 2], [-(dt**2) / 2, dt]])
        return walk + np.diag([(self.rate_std * dt) ** 2, 0.0])

    @property
    def P0(self) -> np.ndarray:
        return np.diag([self.initial_value_std, self.bias_std]) ** 2


def make_model(scenario, noise_scale: float = 1.0) -> Model:
    value_std = scenario.assumed_measurement_std / abs(float(scenario.h_derivative(scenario.nominal)))
    return Model(
        dt=scenario.dt, h=scenario.h, h_inverse=scenario.h_inverse,
        h_derivative=scenario.h_derivative,
        measurement_std=scenario.assumed_measurement_std * noise_scale,
        value_std=value_std * noise_scale, initial_value_std=2 * value_std,
        rate_std=scenario.assumed_rate_std, bias_std=scenario.assumed_bias_std,
        bias_walk=scenario.assumed_bias_walk)
