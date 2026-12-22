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
from sensors import SCENARIOS

WEB = Path(__file__).resolve().parent / "web"
FILES = {  # 여기 적힌 파일만 내보낸다
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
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


def parse(body: bytes) -> tuple[str, dict[str, float], int]:
    """요청을 검증하고 슬라이더 범위로 자른다. 빠진 값은 기본값을 쓴다."""
    try:
        data = json.loads(body)
        scenario = SCENARIOS[data["scenario"]]
        given, seed = data.get("params", {}), int(data.get("seed", 0))
        params = {}
        for control in scenario.controls:
            value = float(given.get(control.key, control.default))
            if not math.isfinite(value):
                raise ValueError(control.key)
            params[control.key] = min(max(value, control.minimum), control.maximum)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        raise BadRequest("요청 형식이 올바르지 않습니다") from error
    if not 0 <= seed < 2**32:
        raise BadRequest("시드는 0 이상 2^32 미만이어야 합니다")
    return scenario.key, params, seed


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
        elif self.path in FILES:
            name, content_type = FILES[self.path]
            self._send(200, (WEB / name).read_bytes(), content_type)
        else:
            self._json({"error": "없는 주소입니다"}, 404)

    def do_POST(self) -> None:
        if self.path not in ("/api/run", "/api/repeat"):
            return self._json({"error": "없는 주소입니다"}, 404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY:
                raise BadRequest("요청 크기가 올바르지 않습니다")
            key, params, seed = parse(self.rfile.read(length))
        except ValueError as error:  # BadRequest 포함
            return self._json({"error": str(error)}, 400)
        if self.path == "/api/run":
            self._json(compare.run(key, params, seed))
        else:
            self._json(compare.run_repeated(key, params, REPEATS, self.server.pool))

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
