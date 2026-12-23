import { TimeChart, color, drawSweep, sweepIndexAt } from "./chart.js";
import { $, api, cell, format, largest, legendItem, placeTooltip, rowHeader, showError, tooltipLine } from "./common.js";

const RESIDUAL_RANGE = 8;
const SIGNALS = {
  outlier: { name: "예상의 4배를 넘은 잔차의 비율", show: (v) => `${(100 * v).toFixed(2)} %` },
  drift: { name: "잔차가 한쪽으로 치우친 정도", show: (v) => v.toFixed(2) },
  nonlinear: { name: "값의 구간에 따른 잔차 크기 차이", show: (v) => `${v.toFixed(2)} 배` },
};

const charts = {
  estimate: new TimeChart($("estimate")), error: new TimeChart($("error")), residual: new TimeChart($("residual")),
};
const state = {
  meta: null, case: null, severity: 0, settings: {}, seed: 0, data: null, visible: {},
  sweep: null, hover: null, request: 0,
};

const variant = (key) => state.meta.variants.find((v) => v.key === key);
const caseName = (key) => state.meta.cases.find((c) => c.key === key).name;
const shown = () => state.meta.variants.filter((v) => state.visible[v.key]);
const width = (key) => (key === "kalman" ? 4 : 2); // 선이 겹쳐도 표준 KF 가 보이게 한다

function changeText(value, base) {
  const change = Math.round(100 * (value / base - 1));
  return change === 0 ? "같음" : `${change > 0 ? "+" : "−"}${Math.abs(change)}%`;
}

async function compute() {
  const id = ++state.request;
  try {
    const data = await api("/api/study/run",
      { case: state.case.key, severity: state.severity, seed: state.seed, ...state.settings });
    if (id !== state.request) return;
    state.data = data;
    showError("");
    renderAll();
  } catch (error) {
    if (id === state.request) showError(error.message);
  }
}

let timer;
function computeSoon() {
  clearTimeout(timer);
  timer = setTimeout(compute, 120);
}

function renderAll() {
  if (!state.data) return;
  updateSeries();
  draw();
  renderDiagnosis();
  renderResults();
}

// ---------- 그래프 ----------

function updateSeries() {
  const { time, truth, sensor_value, residual, results, warmup } = state.data;
  $("legend").replaceChildren(legendItem("실제값", "var(--ink)"), legendItem("센서값", "var(--dot)", "dot"),
    ...shown().map((v) => legendItem(v.name, `var(--${v.key})`)));

  // 축은 원인별로 고정한다. 슬라이더를 움직일 때 커지고 작아지는 것이 그대로 보인다
  const [low, high] = state.case.value_range, pad = (high - low) * 0.2;
  charts.estimate.setData({
    time, min: low - pad, max: high + pad,
    series: [
      { values: sensor_value, color: color("dot"), dots: true },
      ...shown().map((v) => ({ values: results[v.key].estimate, color: color(v.key), width: width(v.key) })),
      { values: truth, color: color("ink"), width: 1.5 },
    ],
  });

  const from = time.findIndex((t) => t >= warmup);
  const errors = shown().map((v) => ({
    values: results[v.key].estimate.map((e, i) => e - truth[i]), color: color(v.key), width: width(v.key),
  }));
  // 고정 범위를 넘는 오차는 잘리지 않도록 그때만 축을 넓힌다
  const range = Math.max(state.case.error_limit, ...errors.map((e) => largest(e.values, from) * 1.05));
  charts.error.setData({ time, min: -range, max: range, series: errors });

  charts.residual.setData({
    time, min: -RESIDUAL_RANGE, max: RESIDUAL_RANGE, guides: [-4, 4],
    series: [{ values: residual, color: color("kalman"), dots: true }],
  });
}

function draw() {
  if (!state.data) return;
  for (const chart of Object.values(charts)) chart.draw(state.data.time.length - 1, state.hover);
}

function drawSweepChart(hover = null) {
  if (!state.sweep) return;
  drawSweep($("sweep"), state.sweep.map((row) => row.severity),
    state.meta.variants.map((v) => ({ values: state.sweep.map((row) => row.mean[v.key]), color: color(v.key), width: width(v.key) })), hover);
}

// ---------- 표 ----------

function renderDiagnosis() {
  const { diagnosis } = state.data;
  $("diagnosis").textContent = diagnosis.cause
    ? `진단: ${caseName(diagnosis.cause)} → ${variant(state.meta.cases.find((c) => c.key === diagnosis.cause).fix).name} 추천`
    : "진단: 뚜렷한 이상 없음 → 표준 KF 유지";
  $("signals").replaceChildren();
  for (const [key, signal] of Object.entries(SIGNALS)) {
    const row = $("signals").insertRow();
    const over = diagnosis[key] > state.meta.thresholds[key];
    rowHeader(row, signal.name);
    cell(row, signal.show(diagnosis[key]), over ? "best" : "");
    cell(row, signal.show(state.meta.thresholds[key]));
    cell(row, over ? caseName(key) : "정상 범위");
  }
}

function renderResults() {
  const { results } = state.data, { unit, fix } = state.case;
  const base = results.kalman.rmse;
  $("summary").textContent =
    `${variant(fix).name}를 쓰면 RMSE가 ${format(base)} ${unit}에서 ${format(results[fix].rmse)} ${unit}로 바뀝니다.`;
  $("rows").replaceChildren();
  $("bar-note").textContent = `막대는 ${state.case.rmse_limit} ${unit}에서 끝까지 찹니다. 그보다 큰 값은 숫자로 확인하세요.`;
  for (const { key, name } of [...state.meta.variants, ...state.meta.references]) {
    const row = $("rows").insertRow();
    const isVariant = Boolean(variant(key));
    if (key === fix) row.className = "paired";
    if (isVariant) {
      const label = document.createElement("label"), box = document.createElement("input");
      const swatch = document.createElement("span");
      label.className = "series";
      box.type = "checkbox";
      box.checked = state.visible[key];
      box.addEventListener("change", () => {
        state.visible[key] = box.checked;
        updateSeries();
        draw();
      });
      swatch.className = "swatch";
      swatch.style.background = `var(--${key})`;
      label.append(box, swatch, name);
      rowHeader(row, label);
    } else {
      rowHeader(row, `${name} (비교용)`);
    }
    cell(row, `${format(results[key].rmse)} ${unit}`);
    const bar = document.createElement("i");
    bar.style.width = `${Math.min(100, (100 * results[key].rmse) / state.case.rmse_limit)}%`;
    bar.style.background = isVariant ? `var(--${key})` : "var(--dot)";
    cell(row, "", "bar").append(bar);
    cell(row, key === "kalman" ? "기준" : changeText(results[key].rmse, base));
    cell(row, format(results[key].max));
    cell(row, `${results[key].step_time_us.toFixed(1)} µs`);
  }
}

function renderMatrix(rows) {
  const head = $("matrix-head");
  head.replaceChildren();
  for (const text of ["조건", ...state.meta.variants.map((v) => v.name), "진단이 맞은 비율"]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = text;
    head.append(th);
  }
  $("matrix").replaceChildren();
  for (const item of rows) {
    const info = state.meta.cases.find((c) => c.key === item.case);
    const clean = item.severity === info.clean;
    const row = $("matrix").insertRow();
    rowHeader(row, `${info.sensor}, ${clean ? "원인 없음" : info.name} (${info.unit})`);
    const best = Math.min(...Object.values(item.mean));
    for (const { key } of state.meta.variants) {
      const td = cell(row, format(item.mean[key]), item.mean[key] <= best * 1.0001 ? "best" : "");
      if (key !== "kalman") {
        const change = document.createElement("span");
        change.className = "change";
        change.textContent = ` ${changeText(item.mean[key], item.mean.kalman)}`;
        td.append(change);
      }
    }
    cell(row, `${Math.round(100 * item.diagnosed[clean ? "none" : item.case])}%`);
  }
}

// ---------- 30회 반복 ----------

const runLabel = () => `${state.meta.runs}회 반복해서 확인`;

async function repeat(button, path, body, done) {
  const caseKey = state.case.key;
  const settings = JSON.stringify(state.settings);
  button.disabled = true;
  button.textContent = "계산 중";
  try {
    const rows = await api(path, body);
    // 그 사이 설정이 바뀌었으면 옛 결과를 보여주지 않는다
    if (settings === JSON.stringify(state.settings) && (!body.case || caseKey === state.case.key)) done(rows);
    showError("");
  } catch (error) {
    showError(error.message);
  } finally {
    button.disabled = false;
    button.textContent = runLabel();
  }
}

function runSweep() {
  return repeat($("sweep-run"), "/api/study/sweep", { case: state.case.key, ...state.settings }, (rows) => {
    state.sweep = rows;
    $("sweep-legend").replaceChildren(...state.meta.variants.map((v) => legendItem(v.name, `var(--${v.key})`)));
    $("sweep-axis").textContent =
      `가로: ${state.case.severity_label} (${state.case.severity_unit}), 세로: RMSE ${state.meta.runs}회 평균 (${state.case.unit})`;
    $("sweep-area").hidden = false;
    drawSweepChart();
  });
}

function runMatrix() {
  return repeat($("matrix-run"), "/api/study/matrix", { ...state.settings }, (rows) => {
    renderMatrix(rows);
    $("matrix-area").hidden = false;
  });
}

function clearSweep() {
  state.sweep = null;
  $("sweep-area").hidden = true;
}

// ---------- 설정 ----------

function slider({ label, unit, minimum, maximum, step, hint }, value, onInput) {
  const wrapper = document.createElement("label"), input = document.createElement("input");
  const output = document.createElement("output"), small = document.createElement("small");
  wrapper.className = "control";
  Object.assign(input, { type: "range", min: minimum, max: maximum, step });
  input.value = value;
  const show = () => { output.textContent = `${Number(input.value)} ${unit}`; };
  input.addEventListener("input", () => {
    onInput(Number(input.value));
    show();
    computeSoon();
  });
  show();
  small.textContent = hint;
  wrapper.append(label, output, input, small);
  return wrapper;
}

function group(title, ...children) {
  const fieldset = document.createElement("fieldset"), legend = document.createElement("legend");
  legend.textContent = title;
  fieldset.append(legend, ...children);
  return fieldset;
}

function buildControls() {
  const c = state.case;
  $("controls").replaceChildren(
    group("저하 원인", slider({
      label: c.severity_label, unit: c.severity_unit, minimum: c.clean, maximum: c.maximum, step: c.step,
      hint: "맨 왼쪽이 원인이 거의 없는 상태",
    }, state.severity, (value) => { state.severity = value; })),
    group("개선형 KF 설정", ...state.meta.settings.map((s) => slider(s, state.settings[s.key], (value) => {
      state.settings[s.key] = value;
      clearSweep(); // 옛 설정으로 구한 결과를 남겨 두지 않는다
      $("matrix-area").hidden = true;
    }))));
}

function resetSettings() {
  state.severity = state.case.default;
  state.settings = Object.fromEntries(state.meta.settings.map((s) => [s.key, s.default]));
  clearSweep();
  $("matrix-area").hidden = true;
  buildControls();
  return compute();
}

function selectCase(key) {
  const c = state.case = state.meta.cases.find((item) => item.key === key);
  state.severity = c.default;
  state.hover = null;
  state.data = null;
  for (const v of state.meta.variants) state.visible[v.key] = v.key === "kalman" || v.key === c.fix;
  for (const button of $("cases").children) button.setAttribute("aria-pressed", String(button.dataset.key === key));
  $("title").textContent = `${c.name}: ${c.sensor}`;
  $("effect").textContent = c.effect;
  $("assumption").textContent = c.assumption;
  $("estimate-title").textContent = `1. 성능 저하 확인: ${c.value_label} 추정 (${c.unit})`;
  $("error-title").textContent = `추정 오차 (${c.unit})`;
  $("sweep-title").textContent = `4. ${c.severity_label}에 따른 오차 변화`;
  clearSweep();
  buildControls();
  return compute();
}

// ---------- 마우스를 올렸을 때 ----------

function showTooltip(event, chart) {
  if (!state.data) return;
  const index = chart.indexAt(event.clientX);
  state.hover = index;
  $("tooltip").hidden = index === null;
  draw();
  if (index === null) return;
  const { time, truth, sensor_value, residual, results } = state.data;
  const heading = document.createElement("div");
  heading.textContent = `${time[index].toFixed(2)}초`;
  const line = (name, value, swatch) => tooltipLine(name, `${format(value)} ${state.case.unit}`, swatch);
  $("tooltip").replaceChildren(heading, ...(chart === charts.residual
    ? [tooltipLine("잔차", `예상의 ${residual[index].toFixed(2)}배`, "var(--kalman)")]
    : [line("실제값", truth[index], "var(--ink)"), line("센서값", sensor_value[index], "var(--dot)"),
      ...shown().map((v) => line(v.name, results[v.key].estimate[index], `var(--${v.key})`))]));
  placeTooltip(event);
}

function showSweepTooltip(event) {
  if (!state.sweep) return;
  const index = sweepIndexAt($("sweep"), state.sweep.length, event.clientX), row = state.sweep[index];
  const heading = document.createElement("div");
  heading.textContent = `${state.case.severity_label} ${row.severity.toFixed(1)} ${state.case.severity_unit}`;
  $("tooltip").replaceChildren(heading, ...state.meta.variants.map((v) =>
    tooltipLine(v.name, `${format(row.mean[v.key])} ± ${format(row.std[v.key])} ${state.case.unit}`, `var(--${v.key})`)));
  $("tooltip").hidden = false;
  drawSweepChart(index);
  placeTooltip(event);
}

function hideTooltip() {
  state.hover = null;
  $("tooltip").hidden = true;
  draw();
  drawSweepChart();
}

// ---------- 시작 ----------

async function start() {
  try {
    state.meta = await api("/api/study");
  } catch (error) {
    return showError(error.message);
  }
  state.settings = Object.fromEntries(state.meta.settings.map((s) => [s.key, s.default]));
  for (const { key, name } of state.meta.cases) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.key = key;
    button.textContent = name;
    button.addEventListener("click", () => selectCase(key));
    $("cases").append(button);
  }
  $("sweep-run").textContent = $("matrix-run").textContent = runLabel();
  $("sweep-run").addEventListener("click", runSweep);
  $("matrix-run").addEventListener("click", runMatrix);
  $("reset").addEventListener("click", resetSettings);
  $("reseed").addEventListener("click", () => {
    state.seed = Math.floor(Math.random() * 1e6);
    compute();
  });
  for (const chart of Object.values(charts)) {
    chart.canvas.addEventListener("pointermove", (event) => showTooltip(event, chart));
    chart.canvas.addEventListener("pointerleave", hideTooltip);
  }
  $("sweep").addEventListener("pointermove", showSweepTooltip);
  $("sweep").addEventListener("pointerleave", hideTooltip);
  new ResizeObserver(() => { draw(); drawSweepChart(); }).observe($("estimate"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (state.data) updateSeries();
    draw();
    drawSweepChart();
  });
  await selectCase(state.meta.cases[0].key);
}

start();
