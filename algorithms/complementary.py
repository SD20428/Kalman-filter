"""Complementary Filter: 변화율 적분과 측정값을 고정 비율 alpha 로 섞는다."""


class ComplementaryFilter:
    def __init__(self, model, alpha: float) -> None:
        self.model, self.alpha = model, alpha
        self.value = 0.0

    def initialize(self, z: float) -> None:
        self.value = float(self.model.h_inverse(z))

    def step(self, u: float, z: float) -> None:
        predicted = self.value + u * self.model.dt
        self.value = self.alpha * predicted + (1 - self.alpha) * float(self.model.h_inverse(z))
