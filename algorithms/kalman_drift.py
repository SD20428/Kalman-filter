"""드리프트에 강한 KF: 바이어스가 빨리 변할 수 있다고 가정한다."""

from dataclasses import replace

from algorithms.kalman import KalmanFilter


class DriftKalmanFilter(KalmanFilter):
    """바이어스 랜덤워크를 scale 배로 키운 Q 를 쓴다. 바이어스를 빨리 따라가는 대신 노이즈에 민감해진다."""

    def __init__(self, model, scale: float = 10.0) -> None:
        super().__init__(replace(model, bias_walk=model.bias_walk * scale))
