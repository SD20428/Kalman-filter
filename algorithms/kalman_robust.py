"""이상치에 강한 KF: 예상에서 크게 벗어난 측정은 덜 믿는다."""

from algorithms.kalman import KalmanFilter


class RobustKalmanFilter(KalmanFilter):
    """잔차가 예상 크기의 gate 배를 넘으면 그 측정의 R 을 키운다.

    초과한 정도의 네제곱에 비례해 키우므로, 멀리 튄 값일수록 추정에 거의 반영되지 않는다.
    """

    def __init__(self, model, gate: float = 3.0) -> None:
        super().__init__(model)
        self.gate = gate

    def measurement_variance(self) -> float:
        excess = abs(self.innovation) / (self.gate * self.expected_std)
        return self.R * max(1.0, excess) ** 4
