"""파라미터 스윕이 모든 조합을 계산하고 파일로 저장하는지 확인한다."""

import csv
from dataclasses import replace

import numpy as np
import pytest

from config.parameters import BenchmarkConfig, FilterConfig
from evaluation import parameter_sweep as ps


@pytest.mark.parametrize("name", list(ps.SWEEPS))
def test_sweep_covers_all_combinations(name, tmp_path):
    default = FilterConfig()
    # 실행 시간을 줄이기 위해 스윕마다 기본값 하나만 계산한다.
    sweeps = [replace(s, values=(getattr(default, s.parameter),)) for s in ps.SWEEPS[name]]
    rows = ps.run_sweeps(sweeps, BenchmarkConfig(tuning_seeds=(0,)))
    combinations = {(r["condition"], r["kinematics"], r["parameter"], r["value"]) for r in rows}
    assert len(rows) == len(combinations) == len(ps.CONDITIONS) * len(sweeps)
    for r in rows:
        expected = np.sqrt((r["rmse_roll_deg"] ** 2 + r["rmse_pitch_deg"] ** 2) / 2)
        np.testing.assert_allclose(r["rmse_deg"], expected)
        assert 0 < r["rmse_deg"] < 90

    with ps.save_rows(rows, tmp_path / "sweep.csv").open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == len(rows)
    assert ps.PLOTS[name](rows, default, tmp_path / "sweep.png").stat().st_size > 0


@pytest.mark.parametrize("name", list(ps.SWEEPS))
def test_sweeps_include_default_value(name):
    for sweep in ps.SWEEPS[name]:
        assert getattr(FilterConfig(), sweep.parameter) in sweep.values
