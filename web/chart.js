// 캔버스 그래프. 데이터 계산은 하지 않고 받은 배열을 그리기만 한다.

const MARGIN = { left: 52, right: 12, top: 10, bottom: 24 };

export const color = (name) =>
  getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();

function prepare(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  context.font = `12px ${getComputedStyle(document.body).fontFamily}`;
  return { context, width, height };
}

export function ticks(min, max, count) {
  const raw = (max - min) / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw);
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const result = [];
  for (let i = Math.ceil(min / step); i * step <= max; i++) {
    result.push({ value: i * step, label: (i * step || 0).toFixed(digits) });
  }
  return result;
}

export class TimeChart {
  constructor(canvas) {
    this.canvas = canvas;
    this.data = null;
  }

  // series: [{ values, color, width }] 또는 점으로 그릴 { values, color, dots: true }
  setData({ time, series, min, max, guides = [] }) {
    this.data = { time, series, min, max, guides };
  }

  indexAt(clientX) {
    const box = this.canvas.getBoundingClientRect();
    const inner = box.width - MARGIN.left - MARGIN.right;
    const share = (clientX - box.left - MARGIN.left) / inner;
    if (!this.data || share < 0 || share > 1) return null;
    return Math.round(share * (this.data.time.length - 1));
  }

  draw(last, hover) {
    if (!this.data) return;
    const { time, series, min, max, guides } = this.data;
    const { context: c, width, height } = prepare(this.canvas);
    const bottom = height - MARGIN.bottom, right = width - MARGIN.right;
    const end = time[time.length - 1];
    const x = (t) => MARGIN.left + (t / end) * (right - MARGIN.left);
    const y = (v) => bottom - ((v - min) / (max - min)) * (bottom - MARGIN.top);

    c.lineWidth = 1;
    c.strokeStyle = color("line");
    c.fillStyle = color("muted");
    c.textBaseline = "middle";
    c.textAlign = "right";
    for (const tick of ticks(min, max, height > 250 ? 6 : 4)) {
      c.beginPath();
      c.moveTo(MARGIN.left, y(tick.value));
      c.lineTo(right, y(tick.value));
      c.stroke();
      c.fillText(tick.label, MARGIN.left - 8, y(tick.value));
    }
    c.textAlign = "center";
    for (const tick of ticks(0, end, 6)) {
      c.fillText(tick.value === 0 ? "0초" : tick.label, x(tick.value), height - 9);
    }

    c.strokeStyle = color("muted");
    c.setLineDash([4, 4]);
    for (const guide of guides) {
      c.beginPath();
      c.moveTo(MARGIN.left, y(guide));
      c.lineTo(right, y(guide));
      c.stroke();
    }
    c.setLineDash([]);

    c.save();
    c.beginPath();
    c.rect(MARGIN.left, MARGIN.top - 3, right - MARGIN.left, bottom - MARGIN.top + 6);
    c.clip();
    for (const item of series) {
      if (item.dots) {
        c.fillStyle = item.color;
        for (let i = 0; i <= last; i++) {
          // 범위를 벗어난 점은 가장자리에 붙여 이상치가 있다는 것을 알린다
          const value = Math.min(max, Math.max(min, item.values[i]));
          c.fillRect(x(time[i]) - 1, y(value) - 1, 2.5, 2.5);
        }
        continue;
      }
      c.strokeStyle = item.color;
      c.lineWidth = item.width;
      c.lineJoin = "round";
      c.beginPath();
      for (let i = 0; i <= last; i++) c.lineTo(x(time[i]), y(item.values[i]));
      c.stroke();
    }
    c.restore();

    if (hover !== null && hover <= last) {
      c.strokeStyle = color("muted");
      c.lineWidth = 1;
      c.beginPath();
      c.moveTo(x(time[hover]), MARGIN.top);
      c.lineTo(x(time[hover]), bottom);
      c.stroke();
    }
  }
}

// 원인의 크기(x)에 따른 평균 오차. lines: [{ values, color, width }]
export function drawSweep(canvas, xs, lines, hover) {
  const { context: c, width, height } = prepare(canvas);
  const bottom = height - MARGIN.bottom, right = width - MARGIN.right;
  const max = Math.max(...lines.flatMap((l) => l.values)) * 1.08;
  const first = xs[0], end = xs[xs.length - 1];
  const x = (v) => MARGIN.left + 6 + ((v - first) / (end - first)) * (right - MARGIN.left - 12);
  const y = (v) => bottom - (v / max) * (bottom - MARGIN.top);
  c.strokeStyle = color("line");
  c.fillStyle = color("muted");
  c.textBaseline = "middle";
  c.textAlign = "right";
  for (const tick of ticks(0, max, 5)) {
    c.beginPath();
    c.moveTo(MARGIN.left, y(tick.value));
    c.lineTo(right, y(tick.value));
    c.stroke();
    c.fillText(tick.label, MARGIN.left - 8, y(tick.value));
  }
  c.textAlign = "center";
  for (const tick of ticks(first, end, 6)) c.fillText(tick.label, x(tick.value), height - 9);
  for (const line of lines) {
    c.strokeStyle = c.fillStyle = line.color;
    c.lineWidth = line.width;
    c.beginPath();
    line.values.forEach((v, i) => c.lineTo(x(xs[i]), y(v)));
    c.stroke();
    line.values.forEach((v, i) => {
      c.beginPath();
      c.arc(x(xs[i]), y(v), line.width + (i === hover ? 4 : 2), 0, 2 * Math.PI);
      c.fill();
    });
  }
}

export function sweepIndexAt(canvas, count, clientX) {
  const box = canvas.getBoundingClientRect();
  const share = (clientX - box.left - MARGIN.left) / (box.width - MARGIN.left - MARGIN.right);
  return Math.min(count - 1, Math.max(0, Math.round(share * (count - 1))));
}

// 지금까지 나온 노이즈의 분포. 세로축은 노이즈 그래프와 같다.
export function drawHistogram(canvas, values, last, min, max) {
  const { context: c, width, height } = prepare(canvas);
  const bins = 31, counts = new Array(bins).fill(0);
  for (let i = 0; i <= last; i++) {
    const bin = Math.floor(((values[i] - min) / (max - min)) * bins);
    counts[Math.min(bins - 1, Math.max(0, bin))]++;
  }
  const peak = Math.max(...counts);
  const span = height - MARGIN.top - MARGIN.bottom, size = span / bins;
  c.fillStyle = color("muted");
  counts.forEach((count, i) => {
    if (!count) return;
    c.fillRect(0, MARGIN.top + span - (i + 1) * size, Math.max(1, (count / peak) * (width - 4)), size - 1);
  });
  c.textAlign = "left";
  c.textBaseline = "middle";
  c.fillText("값의 분포", 0, height - 9);
}
