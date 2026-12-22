"""추정 정확도 지표. 입력은 rad, 출력은 deg."""

import numpy as np

from filters.common import wrap_angle


def attitude_error_deg(estimated: np.ndarray, actual: np.ndarray) -> np.ndarray:
    return np.degrees(wrap_angle(estimated - actual))


def rmse(error: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(error), axis=0))


def mae(error: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(error), axis=0)


def max_absolute_error(error: np.ndarray) -> np.ndarray:
    return np.max(np.abs(error), axis=0)
