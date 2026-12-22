"""KF 의 잔차만 보고 성능 저하 원인을 추정한다. 실제값은 쓰지 않는다.

모델이 맞으면 표준화 잔차(잔차 / 예상 크기)는 평균 0, 표준편차 1 이고 어디서나 고르다.
"""

from dataclasses import dataclass

import numpy as np

OUTLIER_LEVEL = 4.0  # 정규분포라면 약 16,000 번에 한 번만 넘는 크기
BINS = 4

# 시드 0~59 의 분포를 보고 정한 기준값 (평가에는 다른 시드를 쓴다)
THRESHOLDS = {"outlier": 0.01, "nonlinear": 2.0, "drift": 0.25}


@dataclass(frozen=True)
class Diagnosis:
    outlier: float  # 예상의 4배를 넘은 잔차의 비율
    nonlinear: float  # 값의 구간별 잔차 크기의 최대/최소 비
    drift: float  # 잔차가 한쪽으로 치우친 정도 (중앙값의 크기)

    @property
    def cause(self) -> str | None:
        """기준을 넘은 원인. 비선형은 큰 잔차도 만들므로 이상치보다 먼저 본다."""
        for key in ("nonlinear", "outlier", "drift"):
            if getattr(self, key) > THRESHOLDS[key]:
                return key
        return None


def _spread(values: np.ndarray) -> float:
    """이상치에 흔들리지 않는 표준편차 (중앙값 절대 편차)."""
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def diagnose(residual: np.ndarray, estimate: np.ndarray) -> Diagnosis:
    """residual: 표준화 잔차, estimate: 같은 시점의 KF 추정값."""
    order = np.argsort(estimate)
    spreads = [_spread(residual[part]) for part in np.array_split(order, BINS)]
    return Diagnosis(
        outlier=float(np.mean(np.abs(residual) > OUTLIER_LEVEL)),
        nonlinear=max(spreads) / max(min(spreads), 1e-9),
        drift=abs(float(np.median(residual))),
    )
