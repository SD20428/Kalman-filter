"""Matplotlib 그래프. 계산은 하지 않고 받은 데이터를 PNG 로 저장한다.

한글 글꼴이 없는 환경에서도 깨지지 않도록 그래프 안의 글자는 영어로 쓴다.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")  # 색각 이상을 고려한 고정 순서

STYLE = {
    "figure.dpi": 100, "savefig.dpi": 150, "figure.constrained_layout.use": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "lines.linewidth": 1.5, "legend.frameon": False,
}
REFERENCE = {"color": MUTED, "linewidth": 1.5, "linestyle": (0, (4, 2.7))}


def _save(figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    return path


def _figure_legend(figure, axis, title):
    """제목 아래에 모든 패널이 공유하는 범례를 둔다."""
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(labels))


def plot_imu_overview(time, gyro_deg, true_rate_deg, accel, true_force, path):
    """축별 측정값과 이상적인 센서 출력."""
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(3, 2, figsize=(12, 7.5), sharex=True)
        columns = ((gyro_deg, true_rate_deg, "Gyro", "deg/s"),
                   (accel, true_force, "Accelerometer", "m/s²"))
        for column, (measured, ideal, sensor, unit) in enumerate(columns):
            for row, name in enumerate("xyz"):
                axis = axes[row, column]
                axis.plot(time, measured[:, row], color=SERIES[0], linewidth=0.6, label="Measured")
                axis.plot(time, ideal[:, row], color=INK, linewidth=1.2, label="Ideal sensor")
                axis.set_title(f"{sensor} {name}")
                axis.set_ylabel(unit)
            axes[-1, column].set_xlabel("Time [s]")
        axes[0, 0].set_xlim(time[0], time[-1])
        _figure_legend(figure, axes[0, 0], "IMU measurements vs ideal sensor output")
        return _save(figure, path)


def plot_single_sensor_errors(cases, path):
    """cases: (제목, time, 가속도계 자세 오차 deg, 자이로 적분 오차 deg) 목록. 오차는 (N, 2)."""
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, len(cases), figsize=(12, 6), sharex=True, sharey="col",
                                    squeeze=False)
        for column, (title, time, accel_error, gyro_error) in enumerate(cases):
            for row, name in enumerate(("Roll", "Pitch")):
                axis = axes[row, column]
                axis.plot(time, accel_error[:, row], color=SERIES[0], linewidth=0.8,
                          label="Accelerometer only")
                axis.plot(time, gyro_error[:, row], color=SERIES[1], linewidth=2,
                          label="Gyro integration only")
                axis.set_title(f"{name}: {title}")
                axis.set_ylabel("Error [deg]")
            axes[-1, column].set_xlabel("Time [s]")
            axes[0, column].set_xlim(time[0], time[-1])
        _figure_legend(figure, axes[0, 0], "Attitude error when using a single sensor")
        return _save(figure, path)


def plot_noise_distributions(cases, path):
    """cases: (제목, 기본 노이즈 표준편차로 나눈 오차) 목록."""
    bins = np.linspace(-10, 10, 101)
    centers = 0.5 * (bins[1:] + bins[:-1])
    normal = np.exp(-0.5 * centers**2) / np.sqrt(2 * np.pi)
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, len(cases), figsize=(12, 4), sharex=True, sharey=True)
        for axis, (title, samples) in zip(axes, cases):
            density = np.histogram(samples, bins)[0] / (samples.size * np.diff(bins))
            axis.stairs(density, bins, fill=True, color=SERIES[0], label="Simulated")
            axis.plot(centers, normal, **REFERENCE, label="N(0, 1)")
            axis.set(title=title, yscale="log", ylim=(1e-6, 2), xlim=(-10, 10),
                     xlabel="Error / nominal std", xticks=(-10, -5, 0, 5, 10))
        axes[0].set_ylabel("Probability density (log)")
        _figure_legend(figure, axes[0], "Accelerometer noise distributions")
        return _save(figure, path)


def plot_noise_characteristics(allan, spectrum, path):
    """allan: (tau, 측정, 이론) deg/s. spectrum: (주파수, 측정 PSD, 이론 백색 노이즈 준위)."""
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        tau, measured, theory = allan
        axes[0].loglog(tau, theory, **REFERENCE, label="Theory")
        axes[0].loglog(tau, measured, "o", color=SERIES[0], markersize=6,
                       markeredgecolor="white", label="Simulated")
        axes[0].set(title="Gyro Allan deviation (white noise + bias random walk)",
                    xlabel="Averaging time [s]", ylabel="Allan deviation [deg/s]")
        frequency, density, level = spectrum
        axes[1].semilogy(frequency, density, color=SERIES[0], linewidth=1.2, label="Simulated")
        axes[1].axhline(level, **(REFERENCE | {"color": INK}), zorder=3)
        axes[1].annotate(f"Theory: {level:.1e}", (1, level), xytext=(0, 10),
                         textcoords="offset points", color=INK)
        axes[1].set(title="Accelerometer spectrum (white noise + vibration)",
                    xlabel="Frequency [Hz]", ylabel="PSD [(m/s²)²/Hz]",
                    xlim=(0, frequency[-1]))
        _figure_legend(figure, axes[0], "Noise characteristics vs theory")
        return _save(figure, path)


def plot_alpha_sweep(rows, default_config, path):
    """rows: evaluation.parameter_sweep 의 결과."""
    default_alpha = default_config.complementary_alpha
    conditions = list(dict.fromkeys(row["condition"] for row in rows))
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
        panels = (("independent", "Independent axes (standard)"),
                  ("coupled", "Coupled kinematics"))
        for axis, (kinematics, title) in zip(axes, panels):
            for color, condition in zip(SERIES, conditions):
                group = [row for row in rows
                         if row["condition"] == condition and row["kinematics"] == kinematics]
                axis.plot([1 - row["value"] for row in group],
                          [row["rmse_deg"] for row in group], "o-", color=color, linewidth=2,
                          markersize=6, markeredgecolor="white", label=condition)
            axis.axvline(1 - default_alpha, **REFERENCE, zorder=1)
            axis.annotate(f"Default α = {default_alpha:g}", (1 - default_alpha, 0),
                          xycoords=("data", "axes fraction"), xytext=(-6, 8),
                          textcoords="offset points", ha="right", color=MUTED)
            ticks = (0.7, 0.9, 0.97, 0.99, 0.997, 0.999)
            axis.set(xscale="log", yscale="log", title=title, xlabel="α (more gyro →)")
            axis.set_xticks([1 - tick for tick in ticks], [f"{tick:g}" for tick in ticks])
            axis.minorticks_off()
            axis.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
        axes[0].invert_xaxis()
        axes[0].set_ylabel("Attitude RMSE [deg]")
        _figure_legend(figure, axes[0], "Complementary filter: effect of α")
        return _save(figure, path)


def plot_noise_sweep(rows, default_config, path, *, kinematics, title):
    """필터가 가정하는 노이즈 크기에 따른 RMSE. 파라미터마다 패널 하나."""
    labels = {
        "accel_noise_std": "Assumed accel noise [m/s²]  (R)",
        "gyro_noise_std_deg": "Assumed gyro noise [deg/s]  (Q, angle)",
        "gyro_bias_walk_deg": "Assumed bias walk [deg/s/√s]  (Q, bias)",
    }
    rows = [row for row in rows if row["kinematics"] == kinematics]
    conditions = list(dict.fromkeys(row["condition"] for row in rows))
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, len(labels), figsize=(13, 4.8), sharey=True)
        for axis, (parameter, label) in zip(axes, labels.items()):
            # 거의 겹치는 두 조건이 모두 보이도록 먼저 그리는 선을 굵게 한다.
            for color, condition, width in zip(SERIES, conditions, (6, 2, 2)):
                group = [row for row in rows
                         if row["condition"] == condition and row["parameter"] == parameter]
                axis.plot([row["value"] for row in group], [row["rmse_deg"] for row in group],
                          "o-", color=color, linewidth=width, markersize=width + 4,
                          markeredgecolor="white", label=condition)
            default = getattr(default_config, parameter)
            axis.axvline(default, **REFERENCE, zorder=1)
            axis.annotate(f"Default {default:g}", (default, 0.55),
                          xycoords=("data", "axes fraction"), xytext=(6, 8),
                          textcoords="offset points", color=MUTED)
            axis.set(xscale="log", yscale="log", xlabel=label)
            axis.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10],
                            ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
            axis.minorticks_off()
        axes[0].set_ylabel("Attitude RMSE [deg]")
        _figure_legend(figure, axes[0], title)
        return _save(figure, path)
