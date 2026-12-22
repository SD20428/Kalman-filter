// 두 화면이 함께 쓰는 함수

export const $ = (id) => document.getElementById(id);
export function format(value) {
  const size = Math.abs(value);
  return value.toFixed(size >= 100 ? 1 : size >= 1 ? 2 : size >= 0.1 ? 3 : 4);
}

export function showError(text) {
  $("message").textContent = text;
  $("message").hidden = !text;
}

export async function api(path, body) {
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

export const largest = (values, from = 0) => {
  let result = 0;
  for (let i = from; i < values.length; i++) result = Math.max(result, Math.abs(values[i]));
  return result;
};

export function cell(row, text, className) {
  const td = row.insertCell();
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

export function rowHeader(row, content) {
  const th = document.createElement("th");
  th.scope = "row";
  th.append(content);
  row.append(th);
}

export function legendItem(name, background, className = "") {
  const span = document.createElement("span"), key = document.createElement("i");
  key.className = className;
  key.style.background = background;
  span.append(key, name);
  return span;
}

export function tooltipLine(name, text, background) {
  const row = document.createElement("div");
  const swatch = document.createElement("span");
  swatch.className = "swatch";
  swatch.style.background = background;
  const number = document.createElement("b");
  number.textContent = text;
  row.append(swatch, name, number);
  return row;
}

export function placeTooltip(event) {
  const tooltip = $("tooltip");
  const left = event.clientX + 16 + tooltip.offsetWidth > window.innerWidth
    ? event.clientX - 16 - tooltip.offsetWidth : event.clientX + 16;
  tooltip.style.left = `${Math.max(4, left)}px`;
  tooltip.style.top = `${Math.min(event.clientY + 12, window.innerHeight - tooltip.offsetHeight - 4)}px`;
}
