"""비선형 센서에 맞춘 KF: 현재 값에서의 센서 민감도로 R 을 다시 계산한다."""

from algorithms.kalman import KalmanFilter


class LocalNoiseKalmanFilter(KalmanFilter):
    """같은 센서 잡음도 특성 곡선이 완만한 곳에서는 큰 값 오차가 된다. R = (sigma / |h'(x)|)^2"""

    def measurement_variance(self) -> float:
        slope = float(self.model.h_derivative(self.x[0]))
        return (self.model.measurement_std / slope) ** 2
