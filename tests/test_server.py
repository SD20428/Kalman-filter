"""서버 API 검증. 실제로 서버를 띄워 요청한다."""

import json
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

import compare
import study
import server as app
from sensors import SCENARIOS


@pytest.fixture(scope="module")
def base():
    instance = app.Server(0)
    threading.Thread(target=instance.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{instance.server_port}"
    instance.shutdown()
    instance.server_close()


def post(url, body):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    with urlopen(url, data, timeout=30) as response:
        return json.load(response)


def test_pages(base):
    for path in app.FILES:
        with urlopen(base + path) as response:
            assert response.status == 200 and response.read()


@pytest.mark.parametrize("path", ["/server.py", "/../server.py", "/web/index.html", "/api/none"])
def test_other_paths_are_not_served(base, path):
    with pytest.raises(HTTPError) as error:
        urlopen(base + path)
    assert error.value.code == 404


def test_scenarios(base):
    with urlopen(base + "/api/scenarios") as response:
        data = json.load(response)
    assert [s["key"] for s in data["scenarios"]] == list(SCENARIOS)
    assert [a["key"] for a in data["algorithms"]] == list(compare.ALGORITHMS)


@pytest.mark.parametrize("key", list(SCENARIOS))
def test_run(base, key):
    data = post(base + "/api/run", {"scenario": key, "seed": 1})
    n = SCENARIOS[key].time.size
    assert len(data["time"]) == len(data["noise"]) == n
    assert all(len(r["estimate"]) == n for r in data["results"].values())


def test_repeat(base):
    data = post(base + "/api/repeat", {"scenario": "gps"})
    assert set(data) == {"sensor", *compare.ALGORITHMS}
    assert all(v["mean"] > 0 and v["std"] > 0 for v in data.values())


@pytest.mark.parametrize("body", [
    b"not json", b"[]", {"scenario": "none"}, {"scenario": "gps", "params": {"white": "x"}},
    b'{"scenario": "gps", "params": {"white": NaN}}', {"scenario": "gps", "seed": -1}, b" " * 20_000])
def test_bad_requests(base, body):
    with pytest.raises(HTTPError) as error:
        post(base + "/api/run", body)
    assert error.value.code == 400


def test_params_are_clamped():
    _, params, _ = app.parse(json.dumps({"scenario": "gps", "params": {"white": 1e9, "particles": -5}}).encode())
    assert params["white"] == 10 and params["particles"] == 50


def test_busy_port_is_skipped(base):
    busy = int(base.rsplit(":", 1)[1])
    with pytest.raises(SystemExit):
        app.open_server([busy])
    second = app.open_server([busy, 0])
    assert second.server_port != busy
    second.server_close()


def test_study_description(base):
    with urlopen(base + "/api/study") as response:
        data = json.load(response)
    assert [c["key"] for c in data["cases"]] == list(study.CASES)
    assert {c["fix"] for c in data["cases"]} < {v["key"] for v in data["variants"]}


@pytest.mark.parametrize("key", list(study.CASES))
def test_study_run(base, key):
    data = post(base + "/api/study/run", {"case": key, "severity": study.CASES[key].default})
    assert set(data["results"]) == {*study.VARIANTS, *study.REFERENCES}
    assert len(data["residual"]) == len(data["time"])


def test_study_repeats(base):
    sweep = post(base + "/api/study/sweep", {"case": "outlier"})
    assert [r["severity"] for r in sweep] == sorted(r["severity"] for r in sweep) and len(sweep) == 7
    assert len(post(base + "/api/study/matrix", {"gate": 3})) == 2 * len(study.CASES)


@pytest.mark.parametrize("body", [b"[]", {"case": "none"}, {"case": "drift", "severity": "x"},
                                  b'{"gate": Infinity}', {"seed": -1}])
def test_bad_study_requests(base, body):
    with pytest.raises(HTTPError) as error:
        post(base + "/api/study/run", body)
    assert error.value.code == 400
