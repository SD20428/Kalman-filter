"""Unscented Kalman Filter: 미분 대신 sigma point 를 h 에 직접 통과시킨다."""

import numpy as np


class UnscentedKalmanFilter:
    N = 2

    def __init__(self, model, alpha: float = 1.0, beta: float = 2.0, kappa: float = 1.0) -> None:
        self.model = model
        self.F, self.B, self.Q, self.R = model.F, model.B, model.Q, model.measurement_std**2
        scale = alpha**2 * (self.N + kappa)  # n + lambda
        self.spread = np.sqrt(scale)
        self.Wm = np.full(2 * self.N + 1, 1 / (2 * scale))
        self.Wm[0] = 1 - self.N / scale
        self.Wc = self.Wm.copy()
        self.Wc[0] += 1 - alpha**2 + beta

    @property
    def value(self) -> float:
        return float(self.x[0])

    def initialize(self, z: float) -> None:
        self.x = np.array([float(self.model.h_inverse(z)), 0.0])
        self.P = self.model.P0

    def sigma_points(self) -> np.ndarray:
        """(5, 2). 평균과, 평균에서 공분산 제곱근의 각 열만큼 떨어진 점."""
        offset = self.spread * np.linalg.cholesky(self.P).T
        return np.vstack([self.x, self.x + offset, self.x - offset])

    def step(self, u: float, z: float) -> None:
        # 예측
        points = self.sigma_points() @ self.F.T + self.B * u
        self.x = self.Wm @ points
        deviation = points - self.x
        self.P = (self.Wc[:, None] * deviation).T @ deviation + self.Q
        # 갱신: Q 를 반영한 분포에서 sigma point 를 다시 뽑는다
        points = self.sigma_points()
        predicted = self.model.h(points[:, 0])
        z_mean = self.Wm @ predicted
        dz, dx = predicted - z_mean, points - self.x
        S = self.Wc @ dz**2 + self.R
        K = (self.Wc * dz) @ dx / S
        self.x = self.x + K * (z - z_mean)
        self.P = self.P - S * np.outer(K, K)
        self.P = 0.5 * (self.P + self.P.T)
