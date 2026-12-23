"""KF 성능 저하 원인과 개선 방법을 짝지어 검증한다.

실행: python study.py   표를 출력하고 results/ 에 CSV 로 저장한다.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from algorithms.common import make_model
from algorithms.ekf import ExtendedKalmanFilter
from algorithms.kalman import KalmanFilter
from algorithms.kalman_drift import DriftKalmanFilter
from algorithms.kalman_local import LocalNoiseKalmanFilter
from algorithms.kalman_robust import RobustKalmanFilter
from algorithms.particle import ParticleFilter
from algorithms.ukf import UnscentedKalmanFilter
from compare import START_SAMPLES, WARMUP, make_pool, metrics, run_filter
from diagnosis import THRESHOLDS, diagnose
from sensors import SCENARIOS, Scenario, record, thermistor

EVALUATION_SEED = 2000  # 기준값과 튜닝에 쓴 시드(0~99)와 겹치지 않는다
RUNS = 30


@dataclass(frozen=True)
class Case:
    """저하 원인 하나. severity 로 그 원인의 크기만 바꾸고 나머지 조건은 고정한다."""

    key: str
    name: str
    scenario: str
    sensor: str
    assumption: str  # 깨지는 KF 의 가정
    effect: str
    fix: str  # 짝이 되는 개선형 KF
    severity_label: str
    severity_unit: str
    clean: float  # 원인이 없는 상태의 severity
    maximum: float
    step: float
    default: float
    error_limit: float  # 화면의 오차 축 범위. 원인이 최대일 때의 표준 KF 오차에 맞춘다
    rmse_limit: float  # 화면의 RMSE 막대가 끝까지 차는 값
    build: Callable[[float], tuple[Scenario, dict]]


def _base(scenario: Scenario) -> dict:
    """필터의 가정과 정확히 맞는 조건. 일정한 바이어스는 KF 가 추정할 수 있으므로 남겨 둔다."""
    params = {c.key: c.default if c.group == "filter" else 0.0 for c in scenario.controls}
    return params | {"white": scenario.assumed_measurement_std, "rate_noise": scenario.assumed_rate_std,
                     "bias": scenario.defaults()["bias"]}


def _outlier(severity):
    scenario = SCENARIOS["ultrasonic"]
    return scenario, _base(scenario) | {"outlier_rate": severity, "outlier_size": 5.0}


def _drift(severity):
    scenario = SCENARIOS["tilt"]
    return scenario, _base(scenario) | {"drift": severity}


def _nonlinear(severity):
    scenario = thermistor(severity)
    return scenario, _base(scenario)


CASES = {case.key: case for case in (
    Case("outlier", "이상치", "ultrasonic", "초음파 거리 센서", "측정 노이즈는 가우시안이라 크게 튀는 값이 거의 없다",
         "반사파가 다른 물체를 거쳐 돌아와 거리가 갑자기 멀게 측정된다.", "robust",
         "이상치 빈도", "%", 0, 20, 1, 6, 40, 18, _outlier),
    Case("drift", "빠른 드리프트", "tilt", "기울기 센서", "자이로 바이어스는 아주 천천히 변한다",
         "자이로의 바이어스가 KF의 예상보다 빨리 변해 추정이 뒤처진다.", "drift",
         "드리프트 속도", "°/s/분", 0, 40, 1, 20, 8, 6, _drift),
    Case("nonlinear", "비선형 센서", "thermistor", "온도 센서", "측정 노이즈의 크기는 어디서나 같다",
         "서미스터는 뜨거울수록 둔해져, 같은 전압 잡음이 더 큰 온도 오차가 된다.", "local",
         "온도가 변하는 폭", "°C", 4, 56, 4, 52, 3.5, 1.2, _nonlinear),
)}


def value_range(case: Case) -> tuple[float, float]:
    """원인이 최대일 때 실제값의 범위. 화면의 추정 그래프 축에 쓴다."""
    scenario, params = case.build(case.maximum)
    truth = record(scenario, params, 0).truth
    return float(truth.min()), float(truth.max())


VARIANTS = {"kalman": "표준 KF", "robust": "이상치 대응 KF", "drift": "드리프트 대응 KF", "local": "비선형 대응 KF"}
SETTINGS = (
    {"key": "gate", "label": "이상치 기준", "unit": "배", "minimum": 1.5, "maximum": 6, "step": 0.5, "default": 3,
     "hint": "이상치 대응 KF: 잔차가 예상 크기의 몇 배를 넘으면 덜 믿을지"},
    {"key": "q_scale", "label": "바이어스 Q 배율", "unit": "배", "minimum": 1, "maximum": 50, "step": 1, "default": 10,
     "hint": "드리프트 대응 KF: 바이어스가 몇 배 빨리 변한다고 가정할지"},
)
REFERENCES = {"ekf": "EKF", "ukf": "UKF", "particle": "Particle"}


def make_variants(model, gate: float = 3.0, q_scale: float = 10.0) -> dict:
    return {"kalman": KalmanFilter(model), "robust": RobustKalmanFilter(model, gate),
            "drift": DriftKalmanFilter(model, q_scale), "local": LocalNoiseKalmanFilter(model)}


def _diagnose_run(kalman, recording):
    """(추정값, 연산 시간, 표준화 잔차, 진단)."""
    residual = np.zeros(recording.time.size)

    def observe(k):
        residual[k] = kalman.innovation / kalman.expected_std

    estimate, step_time = run_filter(kalman, recording, observe)
    start = max(START_SAMPLES, int(WARMUP * residual.size))
    return estimate, step_time, residual, diagnose(residual[start:], estimate[start:])


def run(case_key: str, severity: float, seed: int, gate: float = 3.0, q_scale: float = 10.0) -> dict:
    """한 시드의 자세한 결과."""
    case = CASES[case_key]
    scenario, params = case.build(severity)
    recording = record(scenario, params, seed)
    model = make_model(scenario)
    filters = make_variants(model, gate, q_scale) | {
        "ekf": ExtendedKalmanFilter(model), "ukf": UnscentedKalmanFilter(model),
        "particle": ParticleFilter(model, seed=seed)}
    results = {}
    for key, sensor_filter in filters.items():
        if key == "kalman":
            estimate, step_time, residual, diagnosis = _diagnose_run(sensor_filter, recording)
        else:
            estimate, step_time = run_filter(sensor_filter, recording)
        results[key] = {"estimate": estimate, "step_time_us": step_time,
                        **metrics(estimate, recording.truth)}
    return {
        "time": recording.time, "truth": recording.truth, "residual": residual,
        "sensor_value": scenario.h_inverse(recording.measurement),
        "warmup": float(recording.time[int(WARMUP * recording.time.size)]),
        "diagnosis": {**{key: getattr(diagnosis, key) for key in THRESHOLDS}, "cause": diagnosis.cause},
        "results": results,
    }


def _variant_rmse(task) -> tuple[list[float], str | None]:
    case_key, severity, seed, gate, q_scale = task
    scenario, params = CASES[case_key].build(severity)
    recording = record(scenario, params, seed)
    filters = make_variants(make_model(scenario), gate, q_scale)
    estimate, _, _, diagnosis = _diagnose_run(filters.pop("kalman"), recording)
    estimates = [estimate] + [run_filter(f, recording)[0] for f in filters.values()]
    return [metrics(e, recording.truth)["rmse"] for e in estimates], diagnosis.cause


def evaluate(conditions, pool, gate=3.0, q_scale=10.0, runs=RUNS, first_seed=EVALUATION_SEED) -> list[dict]:
    """(원인, 크기) 조건마다 시드를 바꿔 반복한 RMSE 와 진단 결과."""
    seeds = range(first_seed, first_seed + runs)
    tasks = [(key, severity, seed, gate, q_scale) for key, severity in conditions for seed in seeds]
    outcomes = list(pool.map(_variant_rmse, tasks, chunksize=5))
    rows = []
    for i, (key, severity) in enumerate(conditions):
        part = outcomes[i * runs:(i + 1) * runs]
        rmse = np.array([values for values, _ in part])
        causes = [cause for _, cause in part]
        rows.append({
            "case": key, "severity": severity,
            "mean": dict(zip(VARIANTS, rmse.mean(axis=0).tolist())),
            "std": dict(zip(VARIANTS, rmse.std(axis=0, ddof=1).tolist())),
            "diagnosed": {name: causes.count(name) / runs for name in (*CASES, None)
                          if name is not None} | {"none": causes.count(None) / runs},
        })
    return rows


def sweep(case_key: str, pool, gate=3.0, q_scale=10.0, points: int = 7) -> list[dict]:
    """원인의 크기를 키우며 측정한다."""
    case = CASES[case_key]
    severities = np.linspace(case.clean, case.maximum, points)
    return evaluate([(case_key, float(s)) for s in severities], pool, gate, q_scale)


def matrix(pool, gate=3.0, q_scale=10.0) -> list[dict]:
    """모든 원인(없음/있음) x 모든 개선. 개선의 효과와 부작용을 함께 본다."""
    conditions = [(c.key, float(s)) for c in CASES.values() for s in (c.clean, c.default)]
    return evaluate(conditions, pool, gate, q_scale)


def save(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:  # Excel 에서 한글이 깨지지 않는다
        writer = csv.writer(file)
        writer.writerow(["원인", "크기", "단위", *(f"{name} {kind}" for name in VARIANTS.values()
                                             for kind in ("RMSE 평균", "RMSE 표준편차")),
                         *(f"진단: {c.name}" for c in CASES.values()), "진단: 정상"])
        for row in rows:
            case = CASES[row["case"]]
            writer.writerow([case.name, row["severity"], case.severity_unit,
                             *(row[kind][key] for key in VARIANTS for kind in ("mean", "std")),
                             *(row["diagnosed"][key] for key in (*CASES, "none"))])


def main() -> None:
    folder = Path(__file__).resolve().parent / "results"
    with make_pool() as pool:
        table = matrix(pool)
        save(table, folder / "matrix.csv")
        save([row for key in CASES for row in sweep(key, pool)], folder / "sweep.csv")
    print(f"시드 {RUNS}개 평균 RMSE\n")
    for row in table:
        case = CASES[row["case"]]
        values = "  ".join(f"{VARIANTS[k]} {v:6.3f}" for k, v in row["mean"].items())
        print(f"{case.name} ({case.severity_label} {row['severity']:g} {case.severity_unit}): {values}")
    print(f"\n저장: {folder}")


if __name__ == "__main__":
    main()
