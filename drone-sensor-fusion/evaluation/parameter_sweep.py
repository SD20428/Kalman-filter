"""튜닝용 시드로 필터 파라미터에 따른 성능 변화를 측정한다.

실행: python -m evaluation.parameter_sweep [complementary] [kalman] [ekf]   (생략하면 전체)
여기의 조건은 파라미터의 영향을 보기 위한 것이며 실험 A~E 의 결과로 쓰지 않는다.
"""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from config.parameters import (
    BenchmarkConfig, FilterConfig, ImuConfig, MotionConfig, SimulationConfig)
from evaluation import visualization
from evaluation.metrics import attitude_error_deg, rmse
from filters.common import run_filter
from filters.complementary import ComplementaryFilter
from filters.ekf import ExtendedKalmanFilter
from filters.kalman import KalmanFilter
from simulation.dynamics import simulate_dynamics
from simulation.imu_simulator import simulate_imu
from simulation.motion_generator import generate_attitude

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "parameter_sweep"
FILTERS = {  # (config, coupled) -> 필터. EKF 는 항상 결합 모델이다.
    "complementary": ComplementaryFilter,
    "kalman": KalmanFilter,
    "ekf": lambda config, coupled: ExtendedKalmanFilter(config),
}

BIASED = ImuConfig(gyro_bias_deg=(0.5, -0.3, 0.0))
CONDITIONS = {  # 이름: (운동, 병진 모드, 센서)
    "Slow motion, no bias": ("sinusoidal", "quasi_static", ImuConfig()),
    "Slow motion, gyro bias": ("sinusoidal", "quasi_static", BIASED),
    "Rapid flight, gyro bias": ("rapid", "flight", BIASED),
}


@dataclass(frozen=True)
class Sweep:
    """한 필터의 FilterConfig 필드 하나를 바꾸며 측정한다. 나머지는 기본값이다."""

    filter_name: str
    parameter: str
    values: tuple
    coupled: bool = False


ALPHAS = (0.7, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.997, 0.998, 0.999, 0.9995)


def _noise_sweeps(filter_name: str, coupled: bool) -> tuple[Sweep, ...]:
    return (
        Sweep(filter_name, "accel_noise_std",
              (0.02, 0.06, 0.2, 0.6, 2.0, 6.0, 20.0, 60.0, 200.0), coupled),
        Sweep(filter_name, "gyro_noise_std_deg", (0.03, 0.1, 0.3, 1.0, 3.0, 10.0), coupled),
        Sweep(filter_name, "gyro_bias_walk_deg", (0.0002, 0.002, 0.02, 0.2, 2.0), coupled),
    )


SWEEPS = {
    "complementary": (
        Sweep("complementary", "complementary_alpha", ALPHAS),
        Sweep("complementary", "complementary_alpha", ALPHAS, coupled=True),
    ),
    "kalman": (
        *_noise_sweeps("kalman", coupled=False),
        Sweep("kalman", "accel_noise_std", (0.2,), coupled=True),
    ),
    "ekf": _noise_sweeps("ekf", coupled=True),
}
PLOTS = {
    "complementary": visualization.plot_alpha_sweep,
    "kalman": partial(visualization.plot_noise_sweep, kinematics="independent",
                      title="Kalman filter: effect of Q and R"),
    "ekf": partial(visualization.plot_noise_sweep, kinematics="coupled",
                   title="Extended Kalman filter: effect of Q and R"),
}


def make_dataset(condition: str, seeds) -> tuple:
    """(실제 운동, 시드별 IMU 데이터 목록)."""
    kind, mode, imu_config = CONDITIONS[condition]
    config = SimulationConfig(translation_mode=mode)
    truth = simulate_dynamics(generate_attitude(MotionConfig(kind=kind), config), config)
    return truth, [simulate_imu(truth, imu_config, seed) for seed in seeds]


def evaluate(make_filter, truth, recordings, eval_start_s) -> np.ndarray:
    """시드별 roll, pitch RMSE [deg]. 반환: (시드 수, 2)."""
    window = truth.time >= eval_start_s
    results = []
    for imu in recordings:
        estimate = run_filter(make_filter(), imu.time, imu.gyro, imu.accel)
        results.append(rmse(attitude_error_deg(
            estimate.angles[window], truth.angles[window, :2])))
    return np.array(results)


def _sweep_rows(sweep: Sweep, condition: str, benchmark: BenchmarkConfig) -> list[dict]:
    truth, recordings = make_dataset(condition, benchmark.tuning_seeds)
    rows = []
    for value in sweep.values:
        config = replace(FilterConfig(), **{sweep.parameter: value})
        per_seed = evaluate(lambda: FILTERS[sweep.filter_name](config, sweep.coupled),
                            truth, recordings, benchmark.eval_start_s)
        combined = np.sqrt((per_seed**2).mean(axis=1))  # 두 축을 합친 RMSE
        rows.append({
            "filter": sweep.filter_name,
            "kinematics": "coupled" if sweep.coupled else "independent",
            "condition": condition,
            "parameter": sweep.parameter,
            "value": value,
            "rmse_roll_deg": per_seed[:, 0].mean(),
            "rmse_pitch_deg": per_seed[:, 1].mean(),
            "rmse_deg": combined.mean(),
            "rmse_std_deg": combined.std(ddof=1) if len(combined) > 1 else 0.0,
        })
    return rows


def run_sweeps(sweeps, benchmark: BenchmarkConfig = BenchmarkConfig()) -> list[dict]:
    """조건별로 프로세스를 나눠 실행한다. 정확도만 재므로 병렬 실행이 결과에 영향을 주지 않는다."""
    tasks = [(sweep, condition) for sweep in sweeps for condition in CONDITIONS]
    workers = min(len(tasks), max(1, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_sweep_rows, *task, benchmark) for task in tasks]
        return [row for future in futures for row in future.result()]


def save_rows(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_summary(sweeps, rows) -> None:
    default_config = FilterConfig()
    for sweep in sweeps:
        kinematics = "coupled" if sweep.coupled else "independent"
        default = getattr(default_config, sweep.parameter)
        print(f"\n{sweep.filter_name} ({kinematics}), {sweep.parameter}")
        for condition in CONDITIONS:
            group = {r["value"]: r["rmse_deg"] for r in rows
                     if (r["condition"], r["parameter"], r["kinematics"])
                     == (condition, sweep.parameter, kinematics)}
            best = min(group, key=group.get)
            found = f"   최적 {best:<7g} {group[best]:7.3f}" if len(group) > 1 else ""
            print(f"  {condition:<24} 기본 {default:<7g} {group[default]:7.3f}{found}")


def main(names=tuple(SWEEPS), output_dir: Path = OUTPUT_DIR) -> None:
    print("RMSE [deg], 튜닝 시드 평균")
    for name in names:
        rows = run_sweeps(SWEEPS[name])
        _print_summary(SWEEPS[name], rows)
        for path in (save_rows(rows, output_dir / f"{name}.csv"),
                     PLOTS[name](rows, FilterConfig(), output_dir / f"{name}.png")):
            print(f"  저장: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="필터 파라미터 스윕")
    parser.add_argument("filters", nargs="*", help=f"{', '.join(SWEEPS)} (기본: 전체)")
    selected = parser.parse_args().filters or list(SWEEPS)
    if unknown := set(selected) - set(SWEEPS):
        parser.error(f"알 수 없는 필터: {', '.join(sorted(unknown))}")
    main(selected)
