"""호스트 갱신 도구(``scripts/refresh_feeds.py``) — 바깥(WAMIS·기상청)은 가짜로, 설치본 API 는 실제 앱(TestClient)으로 돌린다.

도구는 표준 라이브러리만 쓰는 단독 스크립트라 모듈로 읽어 들여 검사한다. 토이 지역의 수위 자료 끝은 2023-12-30 이고
'오늘'은 2024-01-11 로 고정한다(받을 수 있는 가장 늦은 날 = 2024-01-10).
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import re
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.screens import feeds as feeds_module
from backend.tests.test_feeds_api import _seed_scene, _weather
from backend.tests.test_scene_pipeline import REGION_ID, _app

TOOL_PATH = Path(__file__).resolve().parents[2] / "scripts" / "refresh_feeds.py"
TODAY = dt.date(2024, 1, 11)
CODE_A = "2022680"
DAM_CODE = "3008110"


@pytest.fixture()
def tool(monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location("watercast_refresh_feeds_tool", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "time", types.SimpleNamespace(sleep=lambda _s: None))  # 재시도 대기 없이
    monkeypatch.setattr(module, "today_kst", lambda: TODAY)
    monkeypatch.setattr(module, "acquire_lock", lambda _name: object())
    monkeypatch.delenv("KMA_API_KEY", raising=False)
    monkeypatch.delenv("WATERCAST_API", raising=False)
    monkeypatch.delenv("WATERCAST_API_PORT", raising=False)
    return module


class ScriptedWamis:
    """``Wamis.get`` 자리에 끼우는 대본 — 요청 경로를 적고, 미리 정한 (본문, 완전한 응답인가, 오류)를 차례로 돌려준다."""

    def __init__(self, replies: list[tuple[str | None, bool, str]]) -> None:
        self.replies, self.paths = list(replies), []

    def get(self, path: str):
        self.paths.append(path)
        return self.replies.pop(0)


def _day_rows(first: str, n: int, base: float = 2.0) -> str:
    start = dt.date.fromisoformat(first)
    return ",".join('{"ymd":"%s","wl":"%.2f"}' % ((start + dt.timedelta(days=i)).strftime("%Y%m%d"), base + 0.01 * i) for i in range(n))


# ── 낱개 함수 ─────────────────────────────────────────────────────────────────────


def test_small_parsers(tool) -> None:
    assert tool.to_float("1.25") == 1.25 and tool.to_float(" 3 ") == 3.0 and tool.to_float(0) == 0.0
    assert [tool.to_float(v) for v in ("", "-", None, "abc", "nan", "inf")] == [None] * 6
    assert tool.parse_day("2024-01-05") == dt.date(2024, 1, 5) and tool.parse_day("2024-01-05T10:00:00") == dt.date(2024, 1, 5)
    assert tool.parse_day(None) is None and tool.parse_day("") is None and tool.parse_day("어제") is None
    assert tool.year_chunks(dt.date(2023, 12, 23), dt.date(2025, 1, 2)) == [
        (dt.date(2023, 12, 23), dt.date(2023, 12, 31)), (dt.date(2024, 1, 1), dt.date(2024, 12, 31)), (dt.date(2025, 1, 1), dt.date(2025, 1, 2)),
    ]
    assert tool.year_chunks(dt.date(2024, 1, 2), dt.date(2024, 1, 1)) == [(dt.date(2024, 1, 2), dt.date(2024, 1, 1))]
    assert tool.month_chunks(dt.date(2024, 1, 30), dt.date(2024, 3, 2)) == [
        (dt.date(2024, 1, 30), dt.date(2024, 1, 31)), (dt.date(2024, 2, 1), dt.date(2024, 2, 29)), (dt.date(2024, 3, 1), dt.date(2024, 3, 2)),
    ]
    assert tool.api_error({"error": {"message_ko": "지역이 없습니다"}, "detail": "x"}) == "지역이 없습니다"
    assert tool.api_error({"detail": "값이 틀림"}) == "값이 틀림" and tool.api_error(["a"]) == "['a']"
    assert tool.quote("구포대교/1") == "%EA%B5%AC%ED%8F%AC%EB%8C%80%EA%B5%90%2F1"


def test_env_file_reading_and_search_order(tool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / "site.env"
    env.write_text('﻿# 주석\nKMA_API_KEY="abc%2Bdef=="\nWATERCAST_API_PORT = 18001\nEMPTY=\nQUOTED=\'x y\'\n줄에 등호 없음\n', encoding="utf-8")
    values, used = tool.read_env_file([tmp_path / "missing.env", env])
    assert used == env
    assert values == {"KMA_API_KEY": "abc%2Bdef==", "WATERCAST_API_PORT": "18001", "EMPTY": "", "QUOTED": "x y"}
    assert tool.read_env_file([tmp_path / "missing.env"]) == ({}, None)
    monkeypatch.chdir(tmp_path)
    candidates = tool.env_candidates(str(env))
    assert candidates[0] == env and candidates[-1] == tmp_path / ".env" and len(set(map(str, candidates))) == len(candidates)
    assert TOOL_PATH.parents[1] / ".env" in candidates, "저장소에서 돌릴 때는 저장소의 .env"
    assert tool.env_candidates(None)[0] != env


def test_wamis_daily_resumes_after_a_cut_response_and_reports_failures(tool) -> None:
    # 2023년 조각: 처음 3일만 오고 끊김 → 받은 마지막 날 다음부터 다시 물어 나머지를 받는다. 2024년 조각: 한 번에 온다('-' 는 결측)
    wamis = ScriptedWamis([
        ('{"list":[' + _day_rows("2023-12-23", 3), False, "응답이 중간에 끊김"),
        ('{"list":[' + _day_rows("2023-12-26", 6, base=2.5) + "]}", True, ""),
        ('{"list":[{"ymd":"20240101","wl":"3.00"},{"ymd":"20240102","wl":"-"},{"ymd":"20240103","wl":"3.02"}]}', True, ""),
    ])
    rows, failures = tool.wamis_daily(wamis, CODE_A, dt.date(2023, 12, 23), dt.date(2024, 1, 3))
    assert failures == [] and len(rows) == 11 and "2024-01-02" not in rows
    assert rows["2023-12-23"] == 2.0 and rows["2023-12-26"] == 2.5 and rows["2023-12-31"] == 2.55 and rows["2024-01-03"] == 3.02
    assert wamis.paths == [
        f"/wkw/wl_dtdata?obscd={CODE_A}&startdt=20231223&enddt=20231231&output=json",
        f"/wkw/wl_dtdata?obscd={CODE_A}&startdt=20231226&enddt=20231231&output=json",
        f"/wkw/wl_dtdata?obscd={CODE_A}&startdt=20240101&enddt=20240103&output=json",
    ]
    # 아무것도 못 받은 조각·끊긴 채 0행인 조각은 실패로 적고 다음 조각으로 넘어간다
    wamis = ScriptedWamis([(None, False, "timed out"), ('{"list":[', False, "응답이 중간에 끊김")])
    rows, failures = tool.wamis_daily(wamis, CODE_A, dt.date(2023, 12, 30), dt.date(2024, 1, 2))
    assert rows == {} and failures == ["2023-12-30~2023-12-31: timed out", "2024-01-01~2024-01-02: 응답이 중간에 끊김"]
    # 계속 끊기면 여섯 번 묻고 그만둔다(받은 만큼은 돌려준다)
    cut = [('{"list":[' + _day_rows((dt.date(2024, 1, 1) + dt.timedelta(days=i)).isoformat(), 1), False, "응답이 중간에 끊김") for i in range(6)]
    wamis = ScriptedWamis(cut)
    rows, failures = tool.wamis_daily(wamis, CODE_A, dt.date(2024, 1, 1), dt.date(2024, 1, 31))
    assert len(rows) == 6 and failures == ["2024-01-07~2024-01-31: 응답이 계속 끊김"] and len(wamis.paths) == 6


def test_wamis_hourly_dam_and_zero_elevation_parsing(tool) -> None:
    wamis = ScriptedWamis([
        ('{"list":[{"ymdh":"2024010101","wl":"1.10"},{"ymdh":"2024010102","wl":"-"},{"ymdh":"2024010124","wl":"1.30"}]}', True, ""),
        (None, False, "HTTP 500"),
    ])
    rows, failures = tool.wamis_hourly(wamis, CODE_A, dt.date(2024, 1, 1), dt.date(2024, 2, 2))
    assert rows == {"2024010101": 1.1, "2024010124": 1.3} and failures == ["2024-02: HTTP 500"]
    assert wamis.paths[0] == f"/wkw/wl_hrdata?obscd={CODE_A}&startdt=20240101&enddt=20240131&output=json"

    wamis = ScriptedWamis([(
        '{"list":[{"obsymd":"20240102","rwl":"70.12","iqty":"12.5","tdqty":"30.0","edqty":"28.0","spdqty":"0.0","otltdqty":"-0.4","itqty":"1.2","rf":"0.0"},'
        '{"obsymd":"20240101","rwl":"70.10","iqty":"-","tdqty":"29.0"}]}', True, "")])
    dam_rows, failures = tool.wamis_dam(wamis, DAM_CODE, dt.date(2024, 1, 1), dt.date(2024, 1, 2))
    assert failures == [] and [r["date"] for r in dam_rows] == ["2024-01-01", "2024-01-02"], "날짜순으로 돌려준다"
    assert dam_rows[0] == {"date": "2024-01-01", "dam_level_m": 70.1, "inflow_cms": None, "outflow_cms": 29.0, "power_cms": None,
                           "spillway_cms": None, "other_cms": None, "intake_cms": None, "rain_mm": None}
    assert dam_rows[1]["other_cms"] == -0.4 and dam_rows[1]["dam_level_m"] == 70.12 and dam_rows[1]["rain_mm"] == 0.0
    assert wamis.paths == [f"/wkd/mn_dtdata?damcd={DAM_CODE}&startdt=20240101&enddt=20240102&output=json"]

    assert tool.wamis_zero_elevation(ScriptedWamis([('{"list":[{"obsnm":"구포대교","gdt":"-11.979"}]}', True, "")]), CODE_A) == (-11.979, "")
    assert tool.wamis_zero_elevation(ScriptedWamis([('{"list":[{"obsnm":"x","gdt":""}]}', True, "")]), CODE_A) == (None, "제원에 영점표고가 없음")
    assert tool.wamis_zero_elevation(ScriptedWamis([(None, False, "timed out")]), CODE_A) == (None, "timed out")


def test_wamis_gives_up_after_three_connect_failures_in_a_row(tool, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int]] = []
    replies = [("{}", True, ""), (None, False, "timed out"), ("{}", True, ""), (None, False, "timed out"), (None, False, "timed out"), (None, False, "Network is unreachable")]

    def fake_fetch(url: str, attempts: int = 4, timeout: float = 45.0):
        calls.append((url, attempts))
        return replies.pop(0)

    monkeypatch.setattr(tool, "fetch_text", fake_fetch)
    wamis = tool.Wamis()
    assert wamis.get("/a")[0] == "{}" and wamis.get("/b")[0] is None and wamis.connect_failures == 1
    assert wamis.get("/c")[0] == "{}" and wamis.connect_failures == 0, "한 번 닿으면 다시 센다"
    assert wamis.get("/d")[0] is None and wamis.get("/e")[0] is None
    with pytest.raises(tool.WamisDown, match="Network is unreachable"):
        wamis.get("/f")
    with pytest.raises(tool.WamisDown):
        wamis.get("/g")
    assert len(calls) == 6 and wamis.n_requests == 6, "닿지 않는다고 판단한 뒤로는 더 묻지 않는다"
    assert calls[0] == (tool.WAMIS + "/a", 4) and [n for _, n in calls] == [4, 4, 2, 4, 2, 2], "실패가 이어지는 동안은 재시도를 줄인다"


def test_fetch_text_keeps_the_longest_partial_answer(tool, monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        def __init__(self, pieces):
            self.pieces = list(pieces)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, _n):
            piece = self.pieces.pop(0)
            if isinstance(piece, Exception):
                raise piece
            return piece

    answers = [
        Response([b'{"list":[{"ymd":"20240101","wl":"1.0"},', ConnectionResetError("reset")]),
        Response([b'{"list":[', ConnectionResetError("reset")]),
        Response([b'{"list":[{"ymd":"20240101","wl":"1.0"}]}', b""]),
    ]
    monkeypatch.setattr(tool.urllib.request, "urlopen", lambda _request, timeout=0: answers.pop(0))
    assert tool.fetch_text("http://x/y", attempts=2) == ('{"list":[{"ymd":"20240101","wl":"1.0"},', False, "응답이 중간에 끊김")
    assert tool.fetch_text("http://x/y", attempts=1) == ('{"list":[{"ymd":"20240101","wl":"1.0"}]}', True, "")

    def refuse(_request, timeout=0):
        raise tool.urllib.error.URLError("Network is unreachable")

    monkeypatch.setattr(tool.urllib.request, "urlopen", refuse)
    assert tool.fetch_text("http://x/y", attempts=3) == (None, False, "Network is unreachable")


def test_kma_asos_parses_rows_and_never_leaks_the_key(tool, monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []

    class Response:
        def __init__(self, text):
            self.text = text

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return self.text.encode("utf-8")

    def page(items, total):
        return json.dumps({"response": {"header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"}, "body": {"items": {"item": items}, "totalCount": total}}})

    answers = [
        page([{"tm": "2023-12-30", "stnId": "159", "sumRn": "", "avgTa": "3.1", "minTa": "-1.0", "maxTa": "8.2", "avgRhm": "55.5"},
              {"tm": "2023-12-31", "stnId": "159", "sumRn": "12.5", "avgTa": "4.0", "minTa": "1.0", "maxTa": "7.0", "avgRhm": "80"},
              {"tm": "2023-12-31", "stnId": "133", "sumRn": "99", "avgTa": "0"}], 3),
        json.dumps({"response": {"header": {"resultCode": "03", "resultMsg": "NO_DATA"}}}),
    ]

    def fake_open(request, timeout=0):
        urls.append(request.full_url)
        return Response(answers.pop(0))

    monkeypatch.setattr(tool.urllib.request, "urlopen", fake_open)
    rows = tool.kma_asos("abc%2Bdef%3D%3D", "159", dt.date(2023, 12, 30), dt.date(2024, 1, 2))
    assert rows == [
        {"date": "2023-12-30", "precipitation_mm": None, "avg_temperature_c": 3.1, "min_temperature_c": -1.0, "max_temperature_c": 8.2, "humidity_pct": 55.5},
        {"date": "2023-12-31", "precipitation_mm": 12.5, "avg_temperature_c": 4.0, "min_temperature_c": 1.0, "max_temperature_c": 7.0, "humidity_pct": 80.0},
    ], "다른 지점 행은 버리고, 무강수일의 빈 강수량은 None 으로 넘긴다(서버가 0 으로 저장)"
    assert len(urls) == 2 and "startDt=20231230&endDt=20231231" in urls[0] and "startDt=20240101&endDt=20240102" in urls[1]
    assert "ServiceKey=abc%2Bdef%3D%3D" in urls[0], "포털이 준 인코딩 키는 한 번 풀어 다시 인코딩한다(이중 인코딩 금지)"

    # 실패 사유에 인증키·주소가 실리지 않는다
    def forbidden(request, timeout=0):
        raise tool.urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(tool.urllib.request, "urlopen", forbidden)
    with pytest.raises(tool.WeatherError) as caught:
        tool.kma_asos("SECRETKEY", "159", dt.date(2024, 1, 1), dt.date(2024, 1, 2))
    assert "HTTP 403" in str(caught.value) and "활용신청" in str(caught.value)
    assert "SECRETKEY" not in str(caught.value) and "apis.data.go.kr" not in str(caught.value)
    monkeypatch.setattr(tool.urllib.request, "urlopen", lambda request, timeout=0: Response("<OpenAPI_ServiceResponse><returnAuthMsg>SERVICE_KEY_IS_NOT_REGISTERED_ERROR</returnAuthMsg></OpenAPI_ServiceResponse>"))
    with pytest.raises(tool.WeatherError, match="SERVICE_KEY_IS_NOT_REGISTERED_ERROR"):
        tool.kma_asos("SECRETKEY", "159", dt.date(2024, 1, 1), dt.date(2024, 1, 2))
    monkeypatch.setattr(tool.urllib.request, "urlopen", lambda request, timeout=0: Response(json.dumps({"response": {"header": {"resultCode": "22", "resultMsg": "LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS_ERROR"}}})))
    with pytest.raises(tool.WeatherError, match="기상청 오류 22"):
        tool.kma_asos("SECRETKEY", "159", dt.date(2024, 1, 1), dt.date(2024, 1, 2))


def test_relay_only_accepts_real_observations(tool, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, dict]] = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps(self.payload).encode("utf-8")

    answers = [{"source": "asos", "rows": [{"date": "2024-01-01", "precipitation_mm": 0.0, "temperature_c": 2.5, "avg_humidity_percent": 60}, {"date": "bad"}]}]

    def fake_open(request, timeout=0):
        sent.append((request.full_url, json.loads(request.data.decode("utf-8"))))
        return Response(answers.pop(0))

    monkeypatch.setattr(tool.urllib.request, "urlopen", fake_open)
    rows = tool.relay_asos("https://relay.example/", "159", dt.date(2024, 1, 1), dt.date(2024, 1, 2))
    assert rows == [{"date": "2024-01-01", "precipitation_mm": 0.0, "avg_temperature_c": 2.5, "min_temperature_c": None, "max_temperature_c": None, "humidity_pct": 60.0}]
    assert sent == [("https://relay.example/api/v1/weather/observations", {"station_id": "159", "start_date": "2024-01-01", "end_date": "2024-01-02", "source": "asos"})]
    answers.append({"source": "sample", "rows": [{"date": "2024-01-01", "precipitation_mm": 5.0}]})
    with pytest.raises(tool.WeatherError, match="실측이 아닌 자료"):
        tool.relay_asos("https://relay.example", "159", dt.date(2024, 1, 1), dt.date(2024, 1, 2))


# ── 설치본 API 와 맞물려 끝까지 ──────────────────────────────────────────────────


class FakeApi:
    """도구의 ``Api`` 자리 — 같은 프로세스의 실제 앱으로 보낸다."""

    client: TestClient
    down = False
    calls: list[tuple[str, str]] = []

    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")

    def call(self, method: str, path: str, body=None, timeout: float = 180.0):
        if type(self).down:
            raise ApiDownMarker("Connection refused")
        type(self).calls.append((method, path))
        response = type(self).client.request(method, path, json=body)
        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, {"detail": response.text[:300]}


class ApiDownMarker(Exception):
    pass


class FakeWamis:
    """WAMIS 흉내 — 물은 구간의 하루 뒤까지 돌려줘(오늘 값) 도구가 어제에서 자르는지 본다."""

    down = False
    zero_elevation = "-1.000"
    paths: list[str] = []

    def __init__(self) -> None:
        self.connect_failures, self.n_requests = 0, 0

    def get(self, path: str):
        cls = type(self)
        if cls.down:
            raise cls.error("이 호스트에서 WAMIS(www.wamis.go.kr:8080)에 닿지 않습니다: timed out")
        self.n_requests += 1
        cls.paths.append(path)
        query = dict(re.findall(r"[?&](\w+)=([^&]*)", path))
        if path.startswith("/wkw/wl_obsinfo"):
            return '{"list":[{"obscd":"%s","gdt":"%s"}]}' % (query["obscd"], cls.zero_elevation), True, ""
        lo, hi = dt.datetime.strptime(query["startdt"], "%Y%m%d").date(), dt.datetime.strptime(query["enddt"], "%Y%m%d").date()
        days = [lo + dt.timedelta(days=i) for i in range((hi - lo).days + 2)]
        if path.startswith("/wkw/wl_dtdata"):
            return '{"list":[%s]}' % ",".join('{"ymd":"%s","wl":"%.2f"}' % (d.strftime("%Y%m%d"), 2.0 + 0.01 * d.day) for d in days), True, ""
        if path.startswith("/wkw/wl_hrdata"):
            return '{"list":[%s]}' % ",".join('{"ymdh":"%s%02d","wl":"%.2f"}' % (d.strftime("%Y%m%d"), h, 2.0 + 0.001 * h) for d in days for h in range(1, 25)), True, ""
        if path.startswith("/wkd/mn_dtdata"):
            return '{"list":[%s]}' % ",".join('{"obsymd":"%s","rwl":"70.%02d","iqty":"12.0","tdqty":"30.0"}' % (d.strftime("%Y%m%d"), d.day) for d in days), True, ""
        raise AssertionError("모르는 WAMIS 경로: " + path)


@pytest.fixture()
def site(tool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """설치본 흉내: 장면 3개 + 학습된 지점 A(WAMIS 코드 있음) + 기상(부산 159)·댐 자료가 2023-12-30 까지."""

    _seed_scene(tmp_path, "20230601_ICEYE", "2023-06-01")
    edge = _seed_scene(tmp_path, "20231229_ICEYE", "2023-12-29")
    beyond = _seed_scene(tmp_path, "20240105_ICEYE", "2024-01-05")
    # 기준면 설정: 변경 없음, 지금 WAMIS 영점표고는 -1.0 이어야 한다
    client, _runner, _settings, _wbms = _app(tmp_path)
    (tmp_path / "builtin" / REGION_ID / "gauge" / "datum.json").write_text(json.dumps({
        "schema": "watercast.gauge.datum/1",
        "stations": {"A": {"reference": {"kind": "staff_gauge", "zero_elevation_el_m": -1.0, "zero_elevation_current_el_m": -1.0}, "shifts": []}},
    }), encoding="utf-8")
    monkeypatch.setattr(feeds_module, "_today_kst", lambda: TODAY)
    base = f"/api/v1/regions/{REGION_ID}"
    last = client.get(f"{base}/gauge/A/series", params={"start": "2023-12-30"}).json()["rows"][-1]
    tagged = client.post(f"{base}/gauge/A/series", json={"rows": [last], "replace": False, "station": {"source": "WAMIS", "source_code": CODE_A}})
    assert tagged.status_code == 200 and tagged.json()["source_code"] == CODE_A and tagged.json()["period"][1] == "2023-12-30"
    assert client.post(f"{base}/weather/daily", json={"station_id": "159", "station_name": "부산", "rows": _weather("2023-12-01", 30)}).status_code == 200
    dam_rows = [{"date": f"2023-12-{d:02d}", "dam_level_m": 70.0, "inflow_cms": 12.0, "outflow_cms": 30.0} for d in range(1, 31)]
    assert client.post(f"{base}/dam/daily", json={"dam_code": DAM_CODE, "dam_name": "대청댐", "rows": dam_rows}).status_code == 200
    trained = client.post(f"{base}/gauge/train", json={"stations": ["A"], "forecasters": ["mean_reversion", "ridge_ar"], "horizon_max": 3})
    assert trained.status_code == 200, trained.text

    FakeApi.client, FakeApi.down, FakeApi.calls = client, False, []
    FakeWamis.down, FakeWamis.zero_elevation, FakeWamis.paths, FakeWamis.error = False, "-1.000", [], tool.WamisDown
    monkeypatch.setattr(tool, "Api", FakeApi)
    monkeypatch.setattr(tool, "Wamis", FakeWamis)
    monkeypatch.setattr(tool, "ApiDown", ApiDownMarker)
    env = tmp_path / "site.env"
    env.write_text("WATERCAST_API_PORT=18000\nKMA_API_KEY=key-from-env-file\n", encoding="utf-8")
    weather_calls: list[tuple] = []

    def fake_kma(key, station_id, start, end):
        weather_calls.append((key, station_id, start, end))
        return [r for r in _weather(start.isoformat(), (end - start).days + 1, rain=4.0)]

    monkeypatch.setattr(tool, "kma_asos", fake_kma)
    return types.SimpleNamespace(
        client=client, tmp=tmp_path, env=env, base=base, edge=edge, beyond=beyond, weather_calls=weather_calls,
        argv=["--regions", REGION_ID, "--env-file", str(env), "--api", "http://127.0.0.1:18000"],
    )


def _region(site) -> dict:
    return site.client.get(f"{site.base}/feeds").json()


def _station_a(site) -> dict:
    return next(s for s in _region(site)["gauge"]["stations"] if s["id"] == "A")


def test_check_reports_stale_before_and_ok_after_a_full_run(tool, site, capsys: pytest.CaptureFixture) -> None:
    assert tool.main(site.argv + ["--check"]) == 1
    out = capsys.readouterr().out
    assert "확인 필요" in out and "수위 자료가 뒤처졌습니다" in out and "기상 자료가 2023-12-30 까지" in out and "level_forecast.json 3개" in out
    assert "컨테이너 → www.wamis.go.kr:8080" in out, "--check 는 컨테이너에서 바깥이 닿는지도 같이 보여 준다"
    assert FakeWamis.paths == [] and _station_a(site)["last_observed"] == "2023-12-30", "--check 는 아무것도 받지 않는다"

    summary_path = site.tmp / "run.json"
    assert tool.main(site.argv + ["--hourly-init", "2", "--json-out", str(summary_path)]) == 0
    out = capsys.readouterr().out
    assert "[완료]" in out and "정상" in out and "남은 확인 사항" not in out
    assert "key-from-env-file" not in out, "인증키는 찍지 않는다(있음/없음만)"

    # 수위: 자료 끝 - 7일부터 어제까지 — WAMIS 가 오늘 값을 줘도 어제에서 자른다
    a = _station_a(site)
    assert a["last_observed"] == "2024-01-10" and a["behind_days"] == 0 and a["stale"] is False and a["source_code"] == CODE_A
    stored = {r["date"]: r["water_level_m"] for r in site.client.get(f"{site.base}/gauge/A/series", params={"start": "2023-12-20"}).json()["rows"]}
    assert "2024-01-11" not in stored and stored["2024-01-10"] == 2.10 and stored["2023-12-23"] == 2.23, "겹친 날은 새 발표값으로 바뀐다"
    daily = [p for p in FakeWamis.paths if p.startswith("/wkw/wl_dtdata")]
    assert daily == [f"/wkw/wl_dtdata?obscd={CODE_A}&startdt=20231223&enddt=20231231&output=json", f"/wkw/wl_dtdata?obscd={CODE_A}&startdt=20240101&enddt=20240110&output=json"]
    # 기상: .env 의 키로 자료 끝 - 5일부터 어제까지
    assert site.weather_calls == [("key-from-env-file", "159", dt.date(2023, 12, 25), dt.date(2024, 1, 10))]
    weather = _region(site)["weather"]
    assert weather["last_observed"] == "2024-01-10" and weather["stale"] is False and weather["station_name"] == "부산"
    document = json.loads((site.tmp / "user" / REGION_ID / "weather" / "asos_daily.json").read_text(encoding="utf-8"))
    assert document["source"] == "host:kma_asos" and document["rows"][-1] == {"date": "2024-01-10", "precipitation_mm": 4.0, "avg_temperature_c": 3.0, "min_temperature_c": -1.0, "max_temperature_c": 8.0, "humidity_pct": 55.0}
    # 댐: 이미 받아 둔 지역만 이어 받는다
    dam = _region(site)["dam"]
    assert dam["last_observed"] == "2024-01-10" and dam["dam_code"] == DAM_CODE
    # 시 자료: --hourly-init 으로 전망 지점(A)만 새로 시작 — 그제부터 오늘까지(오늘 24시 뒤 시각은 버린다)
    assert a["hourly"]["available"] is True and a["hourly"]["period"] == ["2024010901", "2024011124"] and a["hourly"]["n_hours"] == 72
    assert next(s for s in _region(site)["gauge"]["stations"] if s["id"] == "B")["hourly"]["available"] is False
    # 기준면: 설정과 같은지 견줬다
    assert f"/wkw/wl_obsinfo?obscd={CODE_A}&output=json" in FakeWamis.paths
    # 장면 전망 파일: 세 개 모두 새로 만들고, 촬영일이 자료 밖이던 장면도 촬영일에서 출발한다
    beyond = json.loads((site.beyond / "level_forecast.json").read_text(encoding="utf-8"))
    assert beyond["as_of_requested"] == "2024-01-05" and beyond["stations"][0]["status"] == "ok"
    assert beyond["stations"][0]["inputs"]["data_end"] == "2024-01-10" and [s["observed_m"] is not None for s in beyond["stations"][0]["steps"]] == [True, True, True]
    assert _region(site)["scenes"] == {"n": 3, "n_fresh": 3, "n_need_refresh": 0, "n_skipped": 0, "items": []}

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["api"] == "http://127.0.0.1:18000" and summary["until"] == "2024-01-10" and summary["dry_run"] is False
    assert summary["failures"] == [] and summary["remaining_problems"] == [] and summary["wamis_requests"] >= 5
    block = summary["regions"][REGION_ID]
    assert block["gauge"] == [{"station": "A", "code": CODE_A, "before": "2023-12-30", "requested": ["2023-12-23", "2024-01-10"], "action": "uploaded", "n_rows": 19, "after": "2024-01-10"}]
    assert block["datum"] == [{"station": "A", "code": CODE_A, "expected_el_m": -1.0, "current_el_m": -1.0, "check": "same"}]
    assert block["weather"]["action"] == "uploaded" and block["weather"]["source"] == "kma" and block["weather"]["n_rows"] == 17 and block["weather"]["after"] == "2024-01-10"
    assert block["dam"]["action"] == "uploaded" and block["dam"]["after"] == "2024-01-10"
    assert block["hourly"] == [{"station": "A", "code": CODE_A, "before": None, "action": "uploaded", "n_rows": 72, "after": "2024011124"}]
    assert summary["scenes"]["n_created"] == 3 and summary["scenes"]["n_failed"] == 0
    assert {i["scene_id"]: i["as_of_clamped"] for i in summary["scenes"]["items"]} == {"20230601_ICEYE": False, "20231229_ICEYE": False, "20240105_ICEYE": False}
    assert summary["status"] == [{"region_id": REGION_ID, "ok": True, "gauge_last_min": "2023-12-30", "weather_last": "2024-01-10", "scenes_need_refresh": 0}]
    assert "key-from-env-file" not in summary_path.read_text(encoding="utf-8")

    assert tool.main(site.argv + ["--check"]) == 0
    assert "정상" in capsys.readouterr().out

    # 다시 돌려도 같은 결과(겹침 구간만 다시 받고 장면 파일은 그대로)
    generated = beyond["generated_at"]
    FakeWamis.paths.clear()
    assert tool.main(site.argv + ["--quiet"]) == 0
    quiet = capsys.readouterr().out
    assert "받을 예정" not in quiet and "[완료]" in quiet and "■ 결과" in quiet
    assert [p for p in FakeWamis.paths if p.startswith("/wkw/wl_dtdata")] == [f"/wkw/wl_dtdata?obscd={CODE_A}&startdt=20240103&enddt=20240110&output=json"]
    assert json.loads((site.beyond / "level_forecast.json").read_text(encoding="utf-8"))["generated_at"] == generated

    # 시 자료가 짧게 시작했으면 --hourly-init 을 더 크게 줘서 앞쪽을 채운다(값을 안 주면 끝에서만 이어 받는다)
    assert tool.main(site.argv + ["--feeds", "hourly", "--hourly-init", "5", "--quiet"]) == 0
    capsys.readouterr()
    assert _station_a(site)["hourly"]["period"][0] == "2024010601" and _station_a(site)["hourly"]["n_hours"] == 144
    FakeWamis.paths.clear()
    assert tool.main(site.argv + ["--feeds", "hourly", "--hourly-init", "5", "--quiet"]) == 0
    capsys.readouterr()
    assert [p for p in FakeWamis.paths if p.startswith("/wkw/wl_hrdata")] == [f"/wkw/wl_hrdata?obscd={CODE_A}&startdt=20240109&enddt=20240111&output=json"], "이미 닿았으면 끝에서만 이어 받는다"


def test_dry_run_changes_nothing_and_feeds_option_limits_the_work(tool, site, capsys: pytest.CaptureFixture) -> None:
    assert tool.main(site.argv + ["--dry-run", "--json-out", str(site.tmp / "dry.json")]) == 0
    out = capsys.readouterr().out
    assert "받을 예정" in out and "새로 만들 예정" in out and "미리 보기" in out
    assert FakeWamis.paths == [] and site.weather_calls == [], "미리 보기는 바깥에 묻지 않는다"
    assert [c for c in FakeApi.calls if c[0] == "POST"] == [("POST", "/api/v1/scenes/level-forecast/refresh")], "올리기 요청이 없다(장면은 dry_run 으로만)"
    assert _station_a(site)["last_observed"] == "2023-12-30" and not (site.edge / "level_forecast.json").exists()
    dry = json.loads((site.tmp / "dry.json").read_text(encoding="utf-8"))
    assert dry["dry_run"] is True and dry["regions"][REGION_ID]["gauge"][0]["action"] == "would_fetch"
    assert dry["regions"][REGION_ID]["weather"]["action"] == "would_fetch" and dry["scenes"]["n_would_change"] == 3

    # 수위만: 기상·댐·장면은 손대지 않는다 → 끝나도 남은 확인 사항으로 알려 준다(실패는 아니므로 0)
    assert tool.main(site.argv + ["--feeds", "gauge"]) == 0
    out = capsys.readouterr().out
    assert "남은 확인 사항" in out and "기상 자료가 2023-12-30 까지" in out and "level_forecast.json 3개" in out
    assert _station_a(site)["last_observed"] == "2024-01-10" and site.weather_calls == [] and not (site.edge / "level_forecast.json").exists()
    assert not any(p.startswith(("/wkw/wl_obsinfo", "/wkd/", "/wkw/wl_hrdata")) for p in FakeWamis.paths)
    # --since / --until 로 구간을 정한다. --until 이 오늘 이후여도 어제까지만
    FakeWamis.paths.clear()
    assert tool.main(site.argv + ["--feeds", "gauge", "--since", "2024-01-08", "--until", "2024-02-01"]) == 0
    assert FakeWamis.paths == [f"/wkw/wl_dtdata?obscd={CODE_A}&startdt=20240108&enddt=20240110&output=json"]
    capsys.readouterr()
    with pytest.raises(SystemExit):
        tool.main(site.argv + ["--feeds", "gauge,nope"])


def test_weather_is_skipped_without_a_key_and_the_run_says_what_happens(tool, site, capsys: pytest.CaptureFixture) -> None:
    site.env.write_text("WATERCAST_API_PORT=18000\nKMA_API_KEY=\n", encoding="utf-8")
    assert tool.main(site.argv + ["--json-out", str(site.tmp / "nokey.json")]) == 0
    out = capsys.readouterr().out
    assert "기상청 키 없음" in out and "기상 자료는 받지 않았습니다(KMA_API_KEY 가 없음" in out and "weather_stale" in out
    assert site.weather_calls == [] and _region(site)["weather"]["last_observed"] == "2023-12-30"
    summary = json.loads((site.tmp / "nokey.json").read_text(encoding="utf-8"))
    assert summary["regions"][REGION_ID]["weather"]["action"] == "skipped" and summary["regions"][REGION_ID]["weather"]["source"] == "skip"
    assert len(summary["warnings"]) == 1 and any("기상 자료가 2023-12-30 까지" in p for p in summary["remaining_problems"])
    assert _station_a(site)["last_observed"] == "2024-01-10", "기상 없이도 수위·장면은 끝까지 간다"
    assert json.loads((site.beyond / "level_forecast.json").read_text(encoding="utf-8"))["stations"][0]["status"] == "ok"
    assert tool.main(site.argv + ["--check"]) == 1, "기상이 뒤처진 채면 --check 는 1 로 알린다"
    capsys.readouterr()


def test_exit_codes_for_api_down_old_app_lock_wamis_down_and_datum_change(tool, site, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    # 2: 설치본 API 에 닿지 못함
    FakeApi.down = True
    assert tool.main(site.argv) == 2
    err = capsys.readouterr().err
    assert "API(http://127.0.0.1:18000)에 닿지 못했습니다" in err and "status.sh" in err
    FakeApi.down = False
    # 2: 앱이 도구보다 오래됨(/api/v1/feeds 없음)
    real_call = FakeApi.call

    def old_app(self, method, path, body=None, timeout=180.0):
        if path.startswith("/api/v1/feeds"):
            return 404, {"detail": "Not Found"}
        return real_call(self, method, path, body, timeout)

    monkeypatch.setattr(FakeApi, "call", old_app)
    assert tool.main(site.argv) == 2
    assert "update_app.sh" in capsys.readouterr().err
    monkeypatch.setattr(FakeApi, "call", real_call)
    # 2: 모르는 지역
    assert tool.main(["--regions", "nope", "--env-file", str(site.env)]) == 2
    assert "모르는 지역" in capsys.readouterr().err
    # 4: 다른 실행이 진행 중
    monkeypatch.setattr(tool, "acquire_lock", lambda _name: None)
    assert tool.main(site.argv) == 4
    assert "다른 갱신 실행이 진행 중" in capsys.readouterr().err
    monkeypatch.setattr(tool, "acquire_lock", lambda _name: object())
    assert FakeWamis.paths == [] and _station_a(site)["last_observed"] == "2023-12-30"

    # 1: 호스트에서도 WAMIS 에 닿지 않음 — 한 번만 알리고 수위·댐·시 자료를 멈춘다. 기상·장면은 계속한다
    FakeWamis.down = True
    assert tool.main(site.argv + ["--json-out", str(site.tmp / "down.json")]) == 1
    captured = capsys.readouterr()
    assert captured.err.count("WAMIS(www.wamis.go.kr:8080)에 닿지 않습니다") == 1 and "일부 실패 1건" in captured.out
    down = json.loads((site.tmp / "down.json").read_text(encoding="utf-8"))
    assert down["regions"][REGION_ID]["gauge"][0]["action"] == "failed" and down["regions"][REGION_ID]["weather"]["action"] == "uploaded"
    assert "dam" not in down["regions"][REGION_ID] and down["regions"][REGION_ID]["hourly"] == [] and down["scenes"]["n_created"] == 3
    assert _station_a(site)["last_observed"] == "2023-12-30"
    FakeWamis.down = False

    # 1: 기준면이 또 바뀜(WAMIS 영점표고가 설정과 다름) — 수위는 올리되 크게 알린다
    FakeWamis.zero_elevation = "-3.500"
    assert tool.main(site.argv + ["--json-out", str(site.tmp / "datum.json")]) == 1
    captured = capsys.readouterr()
    assert "기준면이 바뀐 것으로 보입니다" in captured.err and "WAMIS 영점표고 -3.500, 설정 -1.000 (차 +2.500 m)" in captured.err and "datum.json" in captured.err
    changed = json.loads((site.tmp / "datum.json").read_text(encoding="utf-8"))
    assert changed["regions"][REGION_ID]["datum"][0]["check"] == "changed" and changed["regions"][REGION_ID]["gauge"][0]["action"] == "uploaded"
    assert _station_a(site)["last_observed"] == "2024-01-10"


def test_print_cron_gives_two_daily_lines_for_this_install(tool, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert tool.main(["--print-cron", "--env-file", str(tmp_path / "none.env")]) == 0
    lines = capsys.readouterr().out.splitlines()
    jobs = [line for line in lines if not line.startswith("#")]
    assert len(jobs) == 2 and jobs[0].startswith("10 7 * * *") and jobs[1].startswith("40 11 * * *")
    assert "scripts/refresh_feeds.py" in jobs[0] and "--feeds weather,scenes" in jobs[1] and "--feeds" not in jobs[0]
    assert all(">> " in job and "2>&1" in job for job in jobs) and any("UTC" in line for line in lines)
