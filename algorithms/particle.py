"""Particle Filter: 가능한 상태를 많은 입자로 흩뿌리고, 측정값과 맞는 입자를 남긴다.

표준 재표본화만 쓰면 이상치 하나에 극단적인 입자 하나만 살아남아 추정이 굳는다(입자 고갈).
그래서 재표본화한 입자를 측정 갱신 전 분포의 크기에 비례해 흩뜨린다(정규화 재표본화).
"""

import numpy as np


class ParticleFilter:
    STUDENT_T_DOF = 3.0

    def __init__(self, model, count: int = 500, robust: bool = False,
                 resample_ratio: float = 0.5, seed: int = 0) -> None:
        self.model, self.count, self.robust = model, count, robust
        self.resample_ratio = resample_ratio
        self.rng = np.random.default_rng(seed)
        self.value = 0.0

    def initialize(self, z: float) -> None:
        model = self.model
        self.value = float(model.h_inverse(z))
        noise = self.rng.standard_normal((2, self.count))
        self.values = self.value + model.initial_value_std * noise[0]
        self.biases = model.bias_std * noise[1]
        self.weights = np.full(self.count, 1 / self.count)

    def _log_likelihood(self, z: float) -> np.ndarray:
        squared = ((z - self.model.h(self.values)) / self.model.measurement_std) ** 2
        if self.robust:
            dof = self.STUDENT_T_DOF
            return -0.5 * (dof + 1) * np.log1p(squared / dof)
        return -0.5 * squared

    def _covariance_root(self) -> np.ndarray:
        """가중 공분산의 2x2 Cholesky 인자."""
        dv = self.values - self.weights @ self.values
        db = self.biases - self.weights @ self.biases
        vv, vb, bb = (self.weights @ product for product in (dv * dv, dv * db, db * db))
        a = np.sqrt(vv)
        b = vb / a if a > 0 else 0.0
        return np.array([[a, 0.0], [b, np.sqrt(max(bb - b * b, 0.0))]])

    def effective_sample_size(self) -> float:
        return 1 / float(self.weights @ self.weights)

    def _resample(self) -> None:
        """Systematic 재표본화 뒤에 입자를 흩뜨린다."""
        positions = (self.rng.random() + np.arange(self.count)) / self.count
        index = np.searchsorted(np.cumsum(self.weights), positions)
        index = np.minimum(index, self.count - 1)
        jitter = self.prior_root @ self.rng.standard_normal((2, self.count))
        jitter *= self.count ** (-1 / 6)  # 2차원 가우시안 커널의 최적 폭
        self.values = self.values[index] + jitter[0]
        self.biases = self.biases[index] + jitter[1]
        self.weights = np.full(self.count, 1 / self.count)

    def step(self, u: float, z: float) -> None:
        model = self.model
        noise = self.rng.standard_normal((2, self.count))
        self.values = self.values + model.dt * (u - self.biases + model.rate_std * noise[0])
        self.biases = self.biases + model.bias_walk * np.sqrt(model.dt) * noise[1]
        self.prior_root = self._covariance_root()
        # 로그로 계산해 모든 우도가 0 이 되는 것을 막는다
        log_weights = np.log(self.weights + 1e-300) + self._log_likelihood(z)
        weights = np.exp(log_weights - log_weights.max())
        self.weights = weights / weights.sum()
        self.value = float(self.weights @ self.values)
        if self.effective_sample_size() < self.resample_ratio * self.count:
            self._resample()
