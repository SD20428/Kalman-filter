"""한 상황의 센서 데이터를 만들고 다섯 알고리즘을 실행해 비교한다."""

import os
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from algorithms.common import make_model
from algorithms.complementary import ComplementaryFilter
from algorithms.ekf import ExtendedKalmanFilter
from algorithms.kalman import KalmanFilter
from algorithms.particle import ParticleFilter
from algorithms.ukf import UnscentedKalmanFilter
from sensors import SCENARIOS, record

ALGORITHMS = {
    "complementary": "Complementary",
    "kalman": "KF",
    "ekf": "EKF",
    "ukf": "UKF",
    "particle": "Particle",
}
START_SAMPLES = 5  # 첫 값이 이상치여도 안전하도록 처음 몇 샘플의 중앙값에서 출발한다
WARMUP = 0.1  # 처음 10% 는 수렴 구간으로 보고 지표에서 뺀다


def make_filters(scenario, params, seed) -> dict:
    model = make_model(scenario, params["noise_scale"])
    return {
        "complementary": ComplementaryFilter(model, params["alpha"]),
        "kalman": KalmanFilter(model),
        "ekf": ExtendedKalmanFilter(model),
        "ukf": UnscentedKalmanFilter(model),
        "particle": ParticleFilter(model, int(params["particles"]), params["robust"] >= 0.5, seed=seed),
    }


def run_filter(sensor_filter, recording, observe=None) -> tuple[np.ndarray, float]:
    """(추정값, 한 스텝의 평균 연산 시간 µs). 실제값은 필터에 전달하지 않는다.

    observe(k) 를 주면 매 스텝 뒤에 부른다. 연산 시간에는 들어가지 않는다.
    """
    rates = (0.5 * (recording.rate[1:] + recording.rate[:-1])).tolist()
    measurements = recording.measurement.tolist()
    estimate = np.empty(len(measurements))
    sensor_filter.initialize(float(np.median(measurements[:START_SAMPLES])))
    estimate[:START_SAMPLES] = sensor_filter.value
    elapsed = 0.0
    for k in range(START_SAMPLES, len(measurements)):
        start = perf_counter()
        sensor_filter.step(rates[k - 1], measurements[k])
        elapsed += perf_counter() - start
        estimate[k] = sensor_filter.value
        if observe:
            observe(k)
    return estimate, 1e6 * elapsed / (len(measurements) - START_SAMPLES)


def metrics(estimate, truth) -> dict[str, float]:
    error = (estimate - truth)[int(WARMUP * truth.size):]
    return {"rmse": float(np.sqrt(np.mean(error**2))), "mae": float(np.mean(np.abs(error))),
            "max": float(np.max(np.abs(error)))}


def run(scenario_key: str, params: dict, seed: int) -> dict:
    scenario = SCENARIOS[scenario_key]
    recording = record(scenario, params, seed)
    sensor_value = scenario.h_inverse(recording.measurement)
    results = {}
    for key, sensor_filter in make_filters(scenario, params, seed).items():
        estimate, step_time = run_filter(sensor_filter, recording)
        results[key] = {"estimate": estimate, "step_time_us": step_time,
                        **metrics(estimate, recording.truth)}
    return {
        "time": recording.time, "truth": recording.truth, "noise": recording.noise,
        "sensor_value": sensor_value, "sensor_metrics": metrics(sensor_value, recording.truth),
        "warmup": float(recording.time[int(WARMUP * recording.time.size)]), "results": results,
    }


def _rmse_only(task) -> list[float]:
    result = run(*task)
    return [result["sensor_metrics"]["rmse"]] + [result["results"][k]["rmse"] for k in ALGORITHMS]


def make_pool() -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2))


def run_repeated(scenario_key: str, params: dict, runs: int, pool: ProcessPoolExecutor) -> dict:
    """시드 1000 부터 바꿔 가며 반복한 RMSE 의 평균과 표준편차."""
    tasks = [(scenario_key, params, seed) for seed in range(1000, 1000 + runs)]
    rmse = np.array(list(pool.map(_rmse_only, tasks)))
    std = rmse.std(axis=0, ddof=1) if runs > 1 else np.zeros(rmse.shape[1])
    return {key: {"mean": float(m), "std": float(s)}
            for key, m, s in zip(("sensor", *ALGORITHMS), rmse.mean(axis=0), std)}
