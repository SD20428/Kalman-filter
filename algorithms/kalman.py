"""Kalman Filter: 선형 모델만 다룬다.

측정값을 h 의 역함수로 먼저 환산하고, 환산한 값의 노이즈 크기는 어디서나 같다고 가정한다.
"""

import numpy as np


class KalmanFilter:
    H = np.array([1.0, 0.0])

    def __init__(self, model) -> None:
        self.model = model
        self.F, self.B, self.Q, self.R = model.F, model.B, model.Q, model.value_std**2

    @property
    def value(self) -> float:
        return float(self.x[0])

    def initialize(self, z: float) -> None:
        self.x = np.array([float(self.model.h_inverse(z)), 0.0])
        self.P = self.model.P0

    def measurement_variance(self) -> float:
        """이번 측정의 노이즈 분산. 표준 KF 는 항상 같은 값을 쓴다. 개선형은 이 함수를 바꾼다.

        예측을 마친 self.x, self.P 와 잔차 self.innovation 을 참고할 수 있다.
        """
        return self.R

    def step(self, u: float, z: float) -> None:
        # 예측
        self.x = self.F @ self.x + self.B * u
        self.P = self.F @ self.P @ self.F.T + self.Q
        # 갱신
        self.innovation = float(self.model.h_inverse(z)) - self.H @ self.x
        self.expected_std = np.sqrt(self.H @ self.P @ self.H + self.R)  # 표준 KF 가 예상한 잔차 크기
        R = self.measurement_variance()
        K = self.P @ self.H / (self.H @ self.P @ self.H + R)
        self.x = self.x + K * self.innovation
        I_KH = np.eye(2) - np.outer(K, self.H)
        self.P = I_KH @ self.P @ I_KH.T + R * np.outer(K, K)
