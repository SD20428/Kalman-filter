"""브라우저 화면과 Python 알고리즘을 잇는 로컬 서버.

실행: python server.py [--port 8000] [--open]   이 컴퓨터에서만 접속할 수 있다.
"""

import argparse
import json
import math
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import compare
import study
from sensors import SCENARIOS

WEB = Path(__file__).resolve().parent / "web"
FILES = {  # 여기 적힌 파일만 내보낸다
    "/": ("index.html", "text/html"),
    "/study.js": ("study.js", "text/javascript"),
    "/compare.html": ("compare.html", "text/html"),
    "/compare.js": ("compare.js", "text/javascript"),
    "/common.js": ("common.js", "text/javascript"),
    "/chart.js": ("chart.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
MAX_BODY = 10_000
REPEATS = 30
DEFAULT_PORTS = range(8000, 8020)


class BadRequest(ValueError):
    pass


def describe() -> dict:
    fields = ("key", "name", "situation", "noise_story", "value_label", "value_unit",
              "measurement_label", "measurement_unit", "rate_label")
    return {
        "scenarios": [{**{f: getattr(s, f) for f in fields},
                       "controls": [asdict(c) for c in s.controls]} for s in SCENARIOS.values()],
        "algorithms": [{"key": k, "name": n} for k, n in compare.ALGORITHMS.items()],
        "repeats": REPEATS,
    }


def describe_study() -> dict:
    cases = [{k: v for k, v in vars(case).items() if k != "build"}
             | {"unit": SCENARIOS[case.scenario].value_unit, "value_label": SCENARIOS[case.scenario].value_label,
                "value_range": study.value_range(case)}
             for case in study.CASES.values()]
    named = lambda items: [{"key": k, "name": n} for k, n in items.items()]
    return {"cases": cases, "variants": named(study.VARIANTS), "references": named(study.REFERENCES),
            "settings": study.SETTINGS, "thresholds": study.THRESHOLDS, "runs": study.RUNS}


def _number(given: dict, key: str, default: float, minimum: float, maximum: float) -> float:
    value = float(given.get(key, default))
    if not math.isfinite(value):
        raise ValueError(key)
    return min(max(value, minimum), maximum)


def _seed(data: dict) -> int:
    seed = int(data.get("seed", 0))
    if not 0 <= seed < 2**32:
        raise ValueError("seed")
    return seed


def parse_study(body: bytes) -> tuple[str, float, int, dict[str, float]]:
    """(원인, 크기, 시드, 개선형 KF 설정)."""
    try:
        data = json.loads(body)
        case = study.CASES[data.get("case", "outlier")]
        severity = _number(data, "severity", case.default, case.clean, case.maximum)
        settings = {s["key"]: _number(data, s["key"], s["default"], s["minimum"], s["maximum"])
                    for s in study.SETTINGS}
        return case.key, severity, _seed(data), settings
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        raise BadRequest("요청 형식이 올바르지 않습니다") from error


def parse(body: bytes) -> tuple[str, dict[str, float], int]:
    """요청을 검증하고 슬라이더 범위로 자른다. 빠진 값은 기본값을 쓴다."""
    try:
        data = json.loads(body)
        scenario = SCENARIOS[data["scenario"]]
        given = data.get("params", {})
        params = {c.key: _number(given, c.key, c.default, c.minimum, c.maximum) for c in scenario.controls}
        return scenario.key, params, _seed(data)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        raise BadRequest("요청 형식이 올바르지 않습니다") from error


def to_json(value):
    if isinstance(value, np.ndarray):
        return [float(f"{v:.6g}") for v in value.tolist()]
    raise TypeError(type(value))


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, content: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, data, status: int = 200) -> None:
        text = json.dumps(data, default=to_json, ensure_ascii=False, allow_nan=False)
        self._send(status, text.encode(), "application/json")

    def do_GET(self) -> None:
        if self.path == "/api/scenarios":
            self._json(describe())
        elif self.path == "/api/study":
            self._json(describe_study())
        elif self.path in FILES:
            name, content_type = FILES[self.path]
            self._send(200, (WEB / name).read_bytes(), content_type)
        else:
            self._json({"error": "없는 주소입니다"}, 404)

    def do_POST(self) -> None:
        handler = {"/api/run": self._run, "/api/repeat": self._repeat, "/api/study/run": self._study_run,
                   "/api/study/sweep": self._study_sweep, "/api/study/matrix": self._study_matrix}.get(self.path)
        if handler is None:
            return self._json({"error": "없는 주소입니다"}, 404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                raise BadRequest("요청 크기가 올바르지 않습니다")
            result = handler(self.rfile.read(length))
        except BadRequest as error:
            return self._json({"error": str(error)}, 400)
        self._json(result)

    def _run(self, body: bytes) -> dict:
        return compare.run(*parse(body))

    def _repeat(self, body: bytes) -> dict:
        key, params, _ = parse(body)
        return compare.run_repeated(key, params, REPEATS, self.server.pool)

    def _study_run(self, body: bytes) -> dict:
        case, severity, seed, settings = parse_study(body)
        return study.run(case, severity, seed, **settings)

    def _study_sweep(self, body: bytes) -> list[dict]:
        case, _, _, settings = parse_study(body)
        return study.sweep(case, self.server.pool, **settings)

    def _study_matrix(self, body: bytes) -> list[dict]:
        return study.matrix(self.server.pool, **parse_study(body)[3])

    def log_message(self, *args) -> None:
        """요청마다 로그를 남기지 않는다. 오류는 표준 오류로 나온다."""


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # Windows 에서 같은 포트를 두 서버가 여는 것을 막는다

    def __init__(self, port: int) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.pool = compare.make_pool()

    def server_close(self) -> None:
        super().server_close()
        if hasattr(self, "pool"):
            self.pool.shutdown(cancel_futures=True)


def open_server(ports) -> Server:
    """앞에서부터 비어 있는 첫 포트로 서버를 연다."""
    for port in ports:
        try:
            return Server(port)
        except OSError as error:
            reason = error
    raise SystemExit(f"포트를 열 수 없습니다 ({reason}). --port 로 다른 번호를 지정하세요.")


def main() -> None:
    parser = argparse.ArgumentParser(description="센서 노이즈 비교 서버")
    parser.add_argument("--port", type=int, help="생략하면 8000 부터 비어 있는 번호를 쓴다")
    parser.add_argument("--open", action="store_true", help="브라우저를 자동으로 연다")
    args = parser.parse_args()
    server = open_server(DEFAULT_PORTS if args.port is None else [args.port])
    url = f"http://localhost:{server.server_port}"
    print(f"주소: {url}\n끝내려면 이 창을 닫거나 Ctrl+C 를 누르세요.", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
