import { TimeChart, color, drawHistogram } from "./chart.js";

const $ = (id) => document.getElementById(id);
const GROUPS = { measurement: "측정 센서 노이즈", rate: "변화율 센서 노이즈", filter: "알고리즘 설정" };
// 결과가 같은 필터의 선이 겹쳐도 모두 보이도록 먼저 그리는 선을 굵게 한다
const WIDTHS = { complementary: 2, kalman: 6, ekf: 4, ukf: 2, particle: 2 };
const PLAY_SECONDS = 8;

const charts = {
  noise: new TimeChart($("noise")), estimate: new TimeChart($("estimate")), error: new TimeChart($("error")),
};
const state = {
  meta: null, scenario: null, params: {}, seed: 0, data: null, visible: {}, repeated: null,
  playhead: 1, playing: false, hover: null, request: 0, noiseRange: 1,
};

function format(value) {
  const size = Math.abs(value);
  return value.toFixed(size >= 100 ? 1 : size >= 1 ? 2 : size >= 0.1 ? 3 : 4);
}

function showError(text) {
  $("message").textContent = text;
  $("message").hidden = !text;
}

async function api(path, body) {
  let response;
  try {
    response = await fetch(path, body && { method: "POST", body: JSON.stringify(body) });
  } catch {
    throw new Error("Python 서버에 연결할 수 없습니다. server.py가 실행 중인지 확인하세요.");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

const requestBody = () => ({ scenario: state.scenario.key, params: state.params, seed: state.seed });

async function compute() {
  const id = ++state.request;
  state.repeated = null;
  try {
    const data = await api("/api/run", requestBody());
    if (id !== state.request) return; // 더 새로운 요청이 있으면 버린다
    state.data = data;
    showError("");
    updateSeries();
    renderTable();
    render();
  } catch (error) {
    if (id === state.request) showError(error.message);
  }
}

let timer;
function computeSoon() {
  clearTimeout(timer);
  timer = setTimeout(compute, 120);
}

// ---------- 그래프 ----------

const largest = (values, from = 0) => {
  let result = 0;
  for (let i = from; i < values.length; i++) result = Math.max(result, Math.abs(values[i]));
  return result;
};

const errorOf = (key) => state.data.results[key].estimate.map((v, i) => v - state.data.truth[i]);

function renderLegend(shown) {
  const item = (name, background, className = "") => {
    const span = document.createElement("span"), key = document.createElement("i");
    key.className = className;
    key.style.background = background;
    span.append(key, name);
    return span;
  };
  $("legend").replaceChildren(item("실제값", "var(--ink)"), item("센서값", "var(--dot)", "dot"),
    ...shown.map((a) => item(a.name, `var(--${a.key})`)));
}

function updateSeries() {
  const { time, truth, noise, sensor_value, results, warmup } = state.data;
  const shown = state.meta.algorithms.filter((a) => state.visible[a.key]);
  renderLegend(shown);
  state.noiseRange = largest(noise) * 1.05 || 1;
  charts.noise.setData({
    time, min: -state.noiseRange, max: state.noiseRange,
    series: [{ values: noise, color: color("muted"), width: 1 }],
  });

  const low = Math.min(...truth), high = Math.max(...truth), pad = (high - low) * 0.2;
  charts.estimate.setData({
    time, min: low - pad, max: high + pad,
    series: [
      { values: sensor_value, color: color("dot"), dots: true },
      ...shown.map((a) => ({ values: results[a.key].estimate, color: color(a.key), width: WIDTHS[a.key] })),
      { values: truth, color: color("ink"), width: 1.5 },
    ],
  });

  const from = time.findIndex((t) => t >= warmup);
  const errors = shown.map((a) => ({ values: errorOf(a.key), color: color(a.key), width: WIDTHS[a.key] }));
  const range = Math.max(...errors.map((e) => largest(e.values, from)), 0) * 1.1 || 1;
  charts.error.setData({ time, min: -range, max: range, series: errors });
}

function render() {
  if (!state.data) return;
  const { time, noise } = state.data;
  const last = Math.round(state.playhead * (time.length - 1));
  for (const chart of Object.values(charts)) chart.draw(last, state.hover);
  drawHistogram($("histogram"), noise, last, -state.noiseRange, state.noiseRange);
  $("playhead").value = state.playhead;
  $("clock").textContent = `${time[last].toFixed(1)}초`;
  $("play").textContent = state.playing ? "일시정지" : "재생";
}

let previous;
function tick(now) {
  if (!state.playing) return;
  previous ??= now;
  state.playhead = Math.min(1, state.playhead + (now - previous) / 1000 / PLAY_SECONDS);
  previous = now;
  if (state.playhead >= 1) state.playing = false;
  render();
  if (state.playing) requestAnimationFrame(tick);
}

function play() {
  if (state.playhead >= 1) state.playhead = 0;
  state.playing = true;
  previous = null; // 첫 프레임의 시각을 기준으로 삼는다
  requestAnimationFrame(tick);
}

// ---------- 표 ----------

function cell(row, text, className) {
  const td = row.insertCell();
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

function rowHeader(row, content) {
  const th = document.createElement("th");
  th.scope = "row";
  th.append(content);
  row.append(th);
}

function repeatedText(key) {
  const value = state.repeated?.[key];
  return value ? `${format(value.mean)} ± ${format(value.std)}` : "";
}

function renderTable() {
  const { results, sensor_metrics } = state.data;
  const unit = state.scenario.value_unit;
  const algorithms = state.meta.algorithms;
  const rmse = algorithms.map((a) => results[a.key].rmse);
  const worst = Math.max(...rmse), best = Math.min(...rmse);
  const body = $("rows");
  body.replaceChildren();

  const raw = body.insertRow();
  rowHeader(raw, "센서값 그대로");
  cell(raw, `${format(sensor_metrics.rmse)} ${unit}`);
  cell(raw, "", "bar");
  cell(raw, format(sensor_metrics.mae));
  cell(raw, format(sensor_metrics.max));
  cell(raw, "");
  cell(raw, repeatedText("sensor"));

  for (const { key, name } of algorithms) {
    const result = results[key];
    const row = body.insertRow();
    const label = document.createElement("label");
    label.className = "series";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = state.visible[key];
    box.addEventListener("change", () => {
      state.visible[key] = box.checked;
      updateSeries();
      render();
    });
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = `var(--${key})`;
    label.append(box, swatch, name);
    rowHeader(row, label);
    cell(row, `${format(result.rmse)} ${unit}`, result.rmse <= best * 1.0001 ? "best" : "");
    const bar = document.createElement("i");
    bar.style.width = `${worst ? (100 * result.rmse) / worst : 0}%`;
    bar.style.background = `var(--${key})`;
    cell(row, "", "bar").append(bar);
    cell(row, format(result.mae));
    cell(row, format(result.max));
    cell(row, `${result.step_time_us.toFixed(1)} µs`);
    cell(row, repeatedText(key));
  }
  $("repeat-head").textContent = state.repeated ? `RMSE ${state.meta.repeats}회 평균 ± 표준편차` : "";

  const { kalman, ekf, ukf, particle } = results;
  const same = (a, b) => Math.abs(a.rmse - b.rmse) <= 1e-6 * Math.max(a.rmse, 1e-9);
  const notes = [];
  if (same(kalman, ekf) && same(ekf, ukf)) {
    notes.push("이 센서는 측정값이 실제값에 정비례하므로 KF, EKF, UKF의 결과가 같습니다. 그래프의 선도 겹칩니다.");
  }
  const pulled = particle.rmse > 2 * ekf.rmse
    || state.repeated?.particle.mean > 2 * state.repeated?.ekf.mean;
  if (state.params.outlier_rate > 0 && state.params.robust < 0.5 && pulled) {
    notes.push("Particle Filter는 튀는 값에 크게 끌려갈 때가 있습니다. 설정에서 ‘PF 이상치 대비’를 켜 보세요.");
  }
  $("note").textContent = notes.join(" ");
}

async function repeat() {
  const button = $("repeat"), id = state.request;
  button.disabled = true;
  button.textContent = "계산 중";
  try {
    const result = await api("/api/repeat", requestBody());
    if (id === state.request) {
      state.repeated = result;
      showError("");
      renderTable();
    }
  } catch (error) {
    showError(error.message);
  } finally {
    button.disabled = false;
    button.textContent = `${state.meta.repeats}회 반복해서 비교`;
  }
}

// ---------- 설정 ----------

function buildControls() {
  const form = $("controls");
  form.replaceChildren();
  for (const [group, title] of Object.entries(GROUPS)) {
    const fieldset = document.createElement("fieldset");
    const legend = document.createElement("legend");
    const { measurement_label, rate_label } = state.scenario;
    legend.textContent = group === "measurement" ? `${measurement_label} 노이즈`
      : group === "rate" ? `${rate_label} 노이즈` : title;
    fieldset.append(legend);
    for (const control of state.scenario.controls.filter((c) => c.group === group)) {
      fieldset.append(buildControl(control));
    }
    form.append(fieldset);
  }
}

function buildControl(control) {
  const label = document.createElement("label");
  label.className = "control";
  const isSwitch = control.key === "robust";
  const digits = (String(Number(control.step.toPrecision(3))).split(".")[1] ?? "").length;
  const input = document.createElement("input");
  const output = document.createElement("output");
  if (isSwitch) {
    input.type = "checkbox";
    input.checked = state.params[control.key] >= 0.5;
  } else {
    input.type = "range";
    input.min = control.minimum;
    input.max = control.maximum;
    input.step = control.step;
    input.value = state.params[control.key];
  }
  const show = () => {
    if (!isSwitch) output.textContent = `${state.params[control.key].toFixed(digits)} ${control.unit}`;
  };
  input.addEventListener("input", () => {
    state.params[control.key] = isSwitch ? Number(input.checked) : Number(input.value);
    show();
    computeSoon();
  });
  show();
  label.append(control.label, isSwitch ? input : output);
  if (!isSwitch) label.append(input);
  if (control.hint) {
    const hint = document.createElement("small");
    hint.textContent = control.hint;
    label.append(hint);
  }
  return label;
}

function selectScenario(key) {
  const scenario = state.meta.scenarios.find((s) => s.key === key);
  state.scenario = scenario;
  state.params = Object.fromEntries(scenario.controls.map((c) => [c.key, c.default]));
  state.hover = null;
  for (const button of $("scenarios").children) {
    button.setAttribute("aria-pressed", String(button.dataset.key === key));
  }
  $("situation").textContent = scenario.situation;
  $("story").textContent = scenario.noise_story;
  $("noise-title").textContent = `${scenario.measurement_label}에 섞인 노이즈 (${scenario.measurement_unit})`;
  $("estimate-title").textContent = `${scenario.value_label} 추정 (${scenario.value_unit})`;
  $("error-title").textContent = `추정 오차 (${scenario.value_unit})`;
  $("noise").setAttribute("aria-label", `시간에 따른 ${scenario.measurement_label} 노이즈`);
  $("histogram").setAttribute("aria-label", "노이즈 값의 분포");
  $("estimate").setAttribute("aria-label", "실제값, 센서값, 알고리즘별 추정값. 수치는 아래 표에 있습니다");
  $("error").setAttribute("aria-label", "시간에 따른 알고리즘별 추정 오차. 수치는 아래 표에 있습니다");
  buildControls();
  return compute();
}

function setNoise(pick) {
  for (const control of state.scenario.controls) {
    const value = pick(control);
    if (value !== undefined) state.params[control.key] = value;
  }
  buildControls();
  compute();
}

// ---------- 마우스를 올렸을 때 ----------

function showTooltip(event, chart) {
  const index = state.data && chart.indexAt(event.clientX);
  const last = state.data ? Math.round(state.playhead * (state.data.time.length - 1)) : 0;
  const tooltip = $("tooltip");
  state.hover = index === null || index > last ? null : index;
  tooltip.hidden = state.hover === null;
  render();
  if (tooltip.hidden) return;

  const { time, truth, sensor_value, results } = state.data;
  const line = (name, value, swatchColor) => {
    const row = document.createElement("div");
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = swatchColor;
    const number = document.createElement("b");
    number.textContent = `${format(value)} ${state.scenario.value_unit}`;
    row.append(swatch, name, number);
    return row;
  };
  const heading = document.createElement("div");
  heading.textContent = `${time[index].toFixed(2)}초`;
  tooltip.replaceChildren(
    heading, line("실제값", truth[index], "var(--ink)"), line("센서값", sensor_value[index], "var(--dot)"),
    ...state.meta.algorithms.filter((a) => state.visible[a.key])
      .map((a) => line(a.name, results[a.key].estimate[index], `var(--${a.key})`)));
  const left = event.clientX + 16 + tooltip.offsetWidth > window.innerWidth
    ? event.clientX - 16 - tooltip.offsetWidth : event.clientX + 16;
  tooltip.style.left = `${Math.max(4, left)}px`;
  tooltip.style.top = `${Math.min(event.clientY + 12, window.innerHeight - tooltip.offsetHeight - 4)}px`;
}

function hideTooltip() {
  state.hover = null;
  $("tooltip").hidden = true;
  render();
}

// ---------- 시작 ----------

async function start() {
  try {
    state.meta = await api("/api/scenarios");
  } catch (error) {
    return showError(error.message);
  }
  for (const { key } of state.meta.algorithms) state.visible[key] = true;
  for (const { key, name } of state.meta.scenarios) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.key = key;
    button.textContent = name;
    button.addEventListener("click", () => selectScenario(key));
    $("scenarios").append(button);
  }
  $("repeat").textContent = `${state.meta.repeats}회 반복해서 비교`;
  $("repeat").addEventListener("click", repeat);
  $("reset").addEventListener("click", () => setNoise((c) => c.default));
  $("quiet").addEventListener("click", () => setNoise((c) => (c.group === "filter" ? undefined : 0)));
  $("reseed").addEventListener("click", () => {
    state.seed = Math.floor(Math.random() * 1e6);
    compute();
  });
  $("play").addEventListener("click", () => {
    if (state.playing) state.playing = false;
    else if (state.data) play();
    render();
  });
  $("playhead").addEventListener("input", (event) => {
    state.playing = false;
    state.playhead = Number(event.target.value);
    render();
  });
  for (const chart of Object.values(charts)) {
    chart.canvas.addEventListener("pointermove", (event) => showTooltip(event, chart));
    chart.canvas.addEventListener("pointerleave", hideTooltip);
  }
  new ResizeObserver(render).observe($("estimate"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (state.data) updateSeries();
    render();
  });
  await selectScenario(state.meta.scenarios[0].key);
  if (state.data && !matchMedia("(prefers-reduced-motion: reduce)").matches) play();
}

start();
