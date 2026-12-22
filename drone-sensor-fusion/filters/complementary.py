"""Complementary Filter (docs/DESIGN.md 6.2절)."""

import numpy as np

from config.parameters import FilterConfig
from filters.common import accel_to_angles, euler_rates, wrap_angle


class ComplementaryFilter:
    """자이로 적분의 고주파와 가속도계 자세의 저주파를 고정 가중치 alpha 로 합친다.

    coupled=False: p, q 를 그대로 roll, pitch 변화율로 쓰는 표준 형태.
    coupled=True: 결합 운동학으로 변화율을 구한다. 운동 모델의 효과를 분리하는 비교에 쓴다.
    """

    def __init__(self, config: FilterConfig, coupled: bool = False) -> None:
        self.alpha = config.complementary_alpha
        self.coupled = coupled
        self.angles = np.zeros(2)
        self.gyro_bias = np.full(2, np.nan)  # 바이어스를 추정하지 않는다

    def initialize(self, accel: np.ndarray) -> None:
        self.angles = accel_to_angles(accel)

    def step(self, gyro: np.ndarray, accel: np.ndarray, dt: float) -> None:
        rates = euler_rates(self.angles, gyro) if self.coupled else gyro[:2]
        predicted = self.angles + rates * dt
        # alpha * 예측 + (1 - alpha) * 측정 과 같다. +-180 도 경계를 넘어도 맞도록 차이를 감싼다.
        innovation = wrap_angle(accel_to_angles(accel) - predicted)
        self.angles = wrap_angle(predicted + (1 - self.alpha) * innovation)
