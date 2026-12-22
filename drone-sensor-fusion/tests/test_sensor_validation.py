"""센서 검증 도구 자체의 검증과, 리포트 생성 확인."""

import csv

import numpy as np
import pytest

from evaluation import sensor_validation as sv
from simulation.imu_simulator import simulate_imu


def test_check_detects_failure():
    assert sv.Check("ok", 1.05, 1.0, 0.1, "-").passed
    assert not sv.Check("bad", 1.2, 1.0, 0.1, "-").passed
    assert not sv.Check("nan", float("nan"), 1.0, 0.1, "-").passed


def test_allan_deviation_of_linear_drift():
    """기울기 k 인 드리프트의 Allan 편차는 k * tau / sqrt(2) 이다."""
    dt, slope = 0.01, 0.3
    rate = slope * np.arange(5000)[:, None] * dt
    sizes = np.array([1, 10, 100])
    np.testing.assert_allclose(sv.allan_deviation(rate, dt, sizes)[:, 0],
                               slope * sizes * dt / np.sqrt(2), rtol=1e-6)


@pytest.mark.parametrize("method, order", [("euler", 1), ("midpoint", 2)])
def test_gyro_integration_converges_with_expected_order(method, order):
    errors = []
    for dt in (0.01, 0.005):
        truth = sv.make_truth("rapid", dt=dt)
        imu = simulate_imu(truth, sv.IDEAL, seed=0)
        errors.append(np.abs(sv.gyro_attitude_error(truth, imu, method)).max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.1)


def test_report_passes_and_writes_files(tmp_path):
    assert sv.main(tmp_path)
    names = {path.name for path in tmp_path.iterdir()}
    assert names == {"checks.csv", "imu_overview.png", "single_sensor_errors.png",
                     "noise_distributions.png", "noise_characteristics.png"}
    assert all(path.stat().st_size > 0 for path in tmp_path.iterdir())
    with (tmp_path / "checks.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 27
    assert all(row["passed"] == "True" for row in rows)
