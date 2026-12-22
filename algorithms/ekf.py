"""Extended Kalman Filter: 측정 함수 h 를 현재 추정값에서 직선으로 근사한다."""

import numpy as np


class ExtendedKalmanFilter:
    def __init__(self, model) -> None:
        self.model = model
        self.F, self.B, self.Q, self.R = model.F, model.B, model.Q, model.measurement_std**2

    @property
    def value(self) -> float:
        return float(self.x[0])

    def initialize(self, z: float) -> None:
        self.x = np.array([float(self.model.h_inverse(z)), 0.0])
        self.P = self.model.P0

    def step(self, u: float, z: float) -> None:
        # 예측 (상태 전이는 선형이므로 F 가 곧 Jacobian 이다)
        self.x = self.F @ self.x + self.B * u
        self.P = self.F @ self.P @ self.F.T + self.Q
        # 갱신: H = dh/dx 를 매번 다시 계산한다
        H = np.array([float(self.model.h_derivative(self.x[0])), 0.0])
        innovation = z - float(self.model.h(self.x[0]))
        S = H @ self.P @ H + self.R
        K = self.P @ H / S
        self.x = self.x + K * innovation
        I_KH = np.eye(2) - np.outer(K, H)
        self.P = I_KH @ self.P @ I_KH.T + self.R * np.outer(K, K)
