"""개선형 KF, 잔차 진단, 원인별 실험 검증."""

import numpy as np
import pytest

import study
from algorithms.common import make_model
from algorithms.kalman import KalmanFilter
from algorithms.kalman_drift import DriftKalmanFilter
from algorithms.kalman_local import LocalNoiseKalmanFilter
from algorithms.kalman_robust import RobustKalmanFilter
from compare import make_pool, run_filter
from diagnosis import diagnose
from sensors import SCENARIOS, record


@pytest.fixture(scope="module")
def table():
    with make_pool() as pool:
        return {(row["case"], row["severity"]): row for row in study.matrix(pool)}


def setup(case_key, severity, seed=0):
    scenario, params = study.CASES[case_key].build(severity)
    return make_model(scenario), record(scenario, params, seed)


def test_only_the_cause_changes():
    """원인의 크기를 바꿔도 다른 노이즈와 실제값은 그대로다."""
    _, clean = setup("outlier", 0)
    _, bad = setup("outlier", 10)
    np.testing.assert_array_equal(clean.truth, bad.truth)
    np.testing.assert_array_equal(clean.rate, bad.rate)
    same = clean.measurement == bad.measurement
    assert 0.85 < same.mean() < 0.95


def test_robust_filter_equals_kalman_inside_the_gate():
    model, recording = setup("outlier", 0)
    expected, _ = run_filter(KalmanFilter(model), recording)
    actual, _ = run_filter(RobustKalmanFilter(model, gate=100), recording)
    np.testing.assert_array_equal(actual, expected)


def test_robust_filter_barely_moves_for_an_outlier():
    model, _ = setup("outlier", 0)
    moves = {}
    for cls in (KalmanFilter, RobustKalmanFilter):
        f = cls(model)
        f.initialize(model.h(200.0))
        for _ in range(100):
            f.step(0.0, model.h(200.0))
        f.step(0.0, model.h(300.0))
        moves[cls] = abs(f.value - 200.0)
    assert moves[RobustKalmanFilter] < 0.02 * moves[KalmanFilter]


def test_drift_filter_equals_kalman_at_scale_one():
    model, recording = setup("drift", 20)
    expected, _ = run_filter(KalmanFilter(model), recording)
    actual, _ = run_filter(DriftKalmanFilter(model, scale=1), recording)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("key", ["ultrasonic", "gps"])
def test_local_filter_equals_kalman_for_linear_sensors(key):
    scenario = SCENARIOS[key]
    model, recording = make_model(scenario), record(scenario, scenario.defaults(), 0)
    expected, _ = run_filter(KalmanFilter(model), recording)
    actual, _ = run_filter(LocalNoiseKalmanFilter(model), recording)
    np.testing.assert_allclose(actual, expected, rtol=1e-9)


@pytest.mark.parametrize("cls", [RobustKalmanFilter, DriftKalmanFilter, LocalNoiseKalmanFilter])
def test_covariance_stays_valid(cls):
    for case in study.CASES.values():
        model, recording = setup(case.key, case.maximum)
        f = cls(model)
        run_filter(f, recording)
        assert np.allclose(f.P, f.P.T) and np.linalg.eigvalsh(f.P).min() > 0


def test_diagnosis_of_synthetic_residuals():
    rng = np.random.default_rng(0)
    clean, estimate = rng.standard_normal(4000), rng.uniform(0, 100, 4000)
    assert diagnose(clean, estimate).cause is None
    assert diagnose(clean + 0.5, estimate).cause == "drift"
    assert diagnose(clean * (0.5 + estimate / 50), estimate).cause == "nonlinear"
    spikes = np.where(rng.random(4000) < 0.05, 10.0, clean)
    assert diagnose(spikes, estimate).cause == "outlier"


@pytest.mark.parametrize("case", study.CASES.values(), ids=lambda c: c.key)
def test_cause_degrades_kalman_and_paired_fix_helps_most(table, case):
    clean, bad = table[case.key, case.clean]["mean"], table[case.key, case.default]["mean"]
    assert bad["kalman"] > 2 * clean["kalman"]
    assert min(bad, key=bad.get) == case.fix


@pytest.mark.parametrize("case", study.CASES.values(), ids=lambda c: c.key)
def test_diagnosis_finds_the_cause(table, case):
    assert table[case.key, case.clean]["diagnosed"]["none"] >= 0.9
    assert table[case.key, case.default]["diagnosed"][case.key] >= 0.9


def test_run_is_reproducible_and_does_not_change_the_kalman_filter():
    first, second = study.run("outlier", 6, 3), study.run("outlier", 6, 3)
    np.testing.assert_array_equal(first["results"]["robust"]["estimate"], second["results"]["robust"]["estimate"])
    model, recording = setup("outlier", 6, 3)
    np.testing.assert_array_equal(first["results"]["kalman"]["estimate"], run_filter(KalmanFilter(model), recording)[0])


@pytest.mark.parametrize("case", study.CASES.values(), ids=lambda c: c.key)
def test_fixed_axes_fit_the_strongest_cause(case):
    """원인이 최대일 때 표준 KF 의 오차가 고정한 축을 채우면서 넘치지 않는다."""
    result = study.run(case.key, case.maximum, 0)["results"]["kalman"]
    assert 0.4 * case.error_limit < result["max"] < case.error_limit
    assert 0.4 * case.rmse_limit < result["rmse"] < case.rmse_limit
