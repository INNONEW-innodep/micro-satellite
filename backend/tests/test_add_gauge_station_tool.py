"""지점 추가 도구(``scripts/add_gauge_station.py``) — 바깥(WAMIS)은 가짜로, 설치본 API 는 실제 앱(TestClient)으로 돌린다.

도구는 같은 폴더의 ``refresh_feeds.py`` 를 읽어 쓰는 단독 스크립트라 모듈로 읽어 들여 검사한다. 토이 지역에는 지점 A·B 가
2023-12-30 까지 있고, '오늘'은 2024-01-11 로 고정한다(받을 수 있는 가장 늦은 날 = 2024-01-10).
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import math
import re
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.screens import feeds as feeds_module
from backend.tests.test_scene_pipeline import REGION_ID, _app

TOOL_PATH = Path(__file__).resolve().parents[2] / "scripts" / "add_gauge_station.py"
TODAY = dt.date(2024, 1, 11)
CODE = "3008695"
BASE = f"/api/v1/regions/{REGION_ID}"
OBSINFO = (
    '{"result":{"code":"success","msg":"완료되었습니다!"},"count":1,"list":[{"obsnm":"대전시(금강1교)","wlobscd":"3008695","rivnm":"금강","rvwdt":null,'
    '"addr":"대전광역시 대덕구 석봉동 금강1교","lon":"127-25-00","lat":"36-27-17 ","tmx":"237351","tmy":"328583","gdt":"22.26"}]}'
)


class FakeApi:
    """도구의 ``Api`` 자리 — 같은 프로세스의 실제 앱으로 보낸다. 학습 요청은 시험이 빨리 끝나게 후보·예측일수를 줄여 보낸다."""

    client: TestClient
    down = False
    calls: list[tuple[str, str]] = []
    train_bodies: list[dict] = []

    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")

    def call(self, method: str, path: str, body=None, timeout: float = 180.0):
        cls = type(self)
        if cls.down:
            raise ApiDownMarker("Connection refused")
        cls.calls.append((method, path))
        if method == "POST" and path.endswith("/gauge/train"):
            cls.train_bodies.append(dict(body))
            body = dict(body) | {"forecasters": ["mean_reversion", "ridge_ar"], "horizon_max": 3}
        response = cls.client.request(method, path, json=body)
        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, {"detail": response.text[:300]}


class ApiDownMarker(Exception):
    pass


def _level(day: dt.date) -> float:
    return round(2.0 + 0.3 * math.sin(2 * math.pi * day.timetuple().tm_yday / 365.25) + 0.01 * day.day, 4)


def _hour_level(day: dt.date, hour: int) -> float:
    return round(_level(day) + 0.02 * math.sin(2 * math.pi * hour / 24), 4)


class FakeWamis:
    """WAMIS 흉내 — 제원 한 건과, 물은 구간의 하루 뒤까지의 일 수위(오늘 값까지 줘서 도구가 어제에서 자르는지 본다).

    시 수위도 물은 구간의 하루 뒤까지 준다(01..24시). ``hourly_fail`` 에 든 달(YYYYMM)은 받지 못한 것으로 답한다.
    """

    down = False
    obsinfo = OBSINFO
    paths: list[str] = []
    error: type = Exception
    hourly_fail: set[str] = set()
    hourly_empty = False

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
            return cls.obsinfo, True, ""
        lo, hi = dt.datetime.strptime(query["startdt"], "%Y%m%d").date(), dt.datetime.strptime(query["enddt"], "%Y%m%d").date()
        days = [lo + dt.timedelta(days=i) for i in range((hi - lo).days + 2)]
        if path.startswith("/wkw/wl_hrdata"):
            if query["startdt"][:6] in cls.hourly_fail:
                return None, False, "HTTP 500"
            if cls.hourly_empty:
                return '{"result":{"code":"success"},"count":0}', True, ""
            return '{"list":[%s]}' % ",".join('{"ymdh":"%s%02d","wl":"%.4f"}' % (d.strftime("%Y%m%d"), h, _hour_level(d, h)) for d in days for h in range(1, 25)), True, ""
        assert path.startswith("/wkw/wl_dtdata"), "모르는 WAMIS 경로: " + path
        return '{"list":[%s]}' % ",".join('{"ymd":"%s","wl":"%.4f"}' % (d.strftime("%Y%m%d"), _level(d)) for d in days), True, ""


@pytest.fixture()
def tool(monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location("watercast_add_gauge_station_tool", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.rf, "time", types.SimpleNamespace(sleep=lambda _s: None))
    monkeypatch.setattr(module.rf, "today_kst", lambda: TODAY)
    monkeypatch.setattr(module.rf, "acquire_lock", lambda _name: object())
    monkeypatch.delenv("WATERCAST_API", raising=False)
    monkeypatch.delenv("WATERCAST_API_PORT", raising=False)
    return module


@pytest.fixture()
def site(tool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """설치본 흉내: 토이 지역(지점 A·B, 2023-12-30 까지), A 는 학습돼 있다."""

    client, _runner, _settings, _wbms = _app(tmp_path)
    monkeypatch.setattr(feeds_module, "_today_kst", lambda: TODAY)
    trained = client.post(f"{BASE}/gauge/train", json={"stations": ["A"], "forecasters": ["mean_reversion", "ridge_ar"], "horizon_max": 3})
    assert trained.status_code == 200, trained.text
    FakeApi.client, FakeApi.down, FakeApi.calls, FakeApi.train_bodies = client, False, [], []
    FakeWamis.down, FakeWamis.obsinfo, FakeWamis.paths, FakeWamis.error = False, OBSINFO, [], tool.rf.WamisDown
    FakeWamis.hourly_fail, FakeWamis.hourly_empty = set(), False
    monkeypatch.setattr(tool.rf, "Api", FakeApi)
    monkeypatch.setattr(tool.rf, "Wamis", FakeWamis)
    monkeypatch.setattr(tool.rf, "ApiDown", ApiDownMarker)
    env = tmp_path / "site.env"
    env.write_text("WATERCAST_API_PORT=18000\n", encoding="utf-8")
    return types.SimpleNamespace(
        client=client, tmp=tmp_path, argv=["--region", REGION_ID, "--env-file", str(env), "--api", "http://127.0.0.1:18000"],
        add=["--code", CODE, "--id", "금강1교", "--start", "2018-01-01", "--terrain", "dam_downstream", "--terrain-note", "조정지댐 하류"],
    )


def _stations(site) -> dict:
    return {s["id"]: s for s in site.client.get(f"{BASE}/gauge/stations").json()}


def _posts() -> list[str]:
    return [path for method, path in FakeApi.calls if method == "POST"]


# ── 낱개 함수 ─────────────────────────────────────────────────────────────────────


def test_coordinates_and_station_info_parsing(tool) -> None:
    assert tool.dms_to_deg("127-25-00") == 127.416667 and tool.dms_to_deg("36-27-17 ") == 36.454722
    assert tool.dms_to_deg("127.416667") == 127.416667 and tool.dms_to_deg("") is None and tool.dms_to_deg(None) is None

    class One:
        def __init__(self, reply):
            self.reply, self.paths = reply, []

        def get(self, path):
            self.paths.append(path)
            return self.reply

    wamis = One((OBSINFO, True, ""))
    info, error = tool.wamis_station_info(wamis, CODE)
    assert error == "" and wamis.paths == [f"/wkw/wl_obsinfo?obscd={CODE}&output=json"]
    assert info == {"wamis_name": "대전시(금강1교)", "address": "대전광역시 대덕구 석봉동 금강1교", "river": "금강", "lat": 36.454722, "lon": 127.416667,
                    "tm_xy": [237351.0, 328583.0], "zero_elevation_el_m": 22.26}
    assert tool.wamis_station_info(One(('{"result":{"code":"success"},"count":0}', True, "")), "9999999") == ({}, "WAMIS 에 코드 9999999 인 수위관측소가 없음")
    assert tool.wamis_station_info(One((None, False, "timed out")), CODE) == ({}, "timed out")
    bare, _ = tool.wamis_station_info(One(('{"list":[{"obsnm":"x","gdt":""}]}', True, "")), CODE)
    assert bare["zero_elevation_el_m"] is None and bare["tm_xy"] is None and bare["lat"] is None and bare["address"] is None


def test_rows_are_read_from_every_supported_file_shape(tool, tmp_path: Path) -> None:
    assert tool.normalize_rows([
        {"date": "2024-01-02", "water_level_m": "1.5"}, {"ymd": "20240103", "wl": 1.6}, {"obs_date": "2024-01-04T00:00:00", "level": 1.7},
        {" Date ": "2024-01-05", "VALUE": "1.8"}, {"date": "2024-01-06", "water_level_m": "-"}, {"date": "어제", "water_level_m": 1.0},
        {"date": "2024-01-07", "water_level_m": None}, "행이 아님",
    ]) == {"2024-01-02": 1.5, "2024-01-03": 1.6, "2024-01-04": 1.7, "2024-01-05": 1.8}

    series = tmp_path / "series.json"
    series.write_text(json.dumps({
        "stations": [{"id": "가", "name": "가 지점", "source": "WAMIS", "source_code": "1111111", "terrain": "mainstem", "lat": 36.1, "n_days": 2, "unit": "m"},
                     {"id": "나", "source_code": CODE}],
        "series": {"가": [{"date": "2024-01-01", "water_level_m": 1.0}, {"date": "2024-01-02", "water_level_m": 1.1}], "나": [{"date": "2024-01-01", "water_level_m": 5.0}]},
    }, ensure_ascii=False), encoding="utf-8")
    rows, meta = tool.read_rows_file(series, "가", "")
    assert rows == {"2024-01-01": 1.0, "2024-01-02": 1.1}
    assert meta == {"name": "가 지점", "source": "WAMIS", "source_code": "1111111", "terrain": "mainstem", "lat": 36.1}, "지점 메타만 가져온다(n_days·unit 은 서버가 다시 센다)"
    assert tool.read_rows_file(series, "새 이름", CODE)[0] == {"2024-01-01": 5.0}, "id 가 달라도 WAMIS 코드가 같으면 그 지점"
    with pytest.raises(ValueError, match="없습니다.*가, 나"):
        tool.read_rows_file(series, "다", "")

    payload = tmp_path / "upload.json"
    payload.write_text(json.dumps({"rows": [{"date": "2024-01-01", "water_level_m": 2.0}], "replace": True, "station": {"name": "올리기", "source_code": CODE, "qc": "x"}}), encoding="utf-8")
    assert tool.read_rows_file(payload, "가", "") == ({"2024-01-01": 2.0}, {"name": "올리기", "source_code": CODE})
    listing = tmp_path / "rows.json"
    listing.write_text('[{"ymd":"20240101","wl":"3.0"}]', encoding="utf-8")
    assert tool.read_rows_file(listing, "가", "") == ({"2024-01-01": 3.0}, {})
    sheet = tmp_path / "rows.csv"
    sheet.write_text("﻿date,water_level_m\n2024-01-01,4.0\n2024-01-02,\n2024-01-03,4.2\n", encoding="utf-8")
    assert tool.read_rows_file(sheet, "가", "") == ({"2024-01-01": 4.0, "2024-01-03": 4.2}, {})
    odd = tmp_path / "odd.json"
    odd.write_text('{"무엇": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="알 수 없는 JSON"):
        tool.read_rows_file(odd, "가", "")

    cover = tool.coverage({"2024-01-01": 1.0, "2024-01-02": 1.0, "2024-01-06": 1.0, "2024-01-08": 1.0})
    assert cover == {"first": dt.date(2024, 1, 1), "last": dt.date(2024, 1, 8), "n": 4, "missing": 4, "longest_gap": 3, "longest_gap_from": dt.date(2024, 1, 3)}


# ── 설치본 API 와 맞물려 끝까지 ──────────────────────────────────────────────────


def test_a_new_station_is_uploaded_trained_and_forecast_without_touching_the_others(tool, site, capsys: pytest.CaptureFixture) -> None:
    before = _stations(site)
    a_series = site.client.get(f"{BASE}/gauge/A/series").json()["rows"]
    a_forecast = site.client.get(f"{BASE}/gauge/A/forecast").json()["steps"]
    assert set(before) == {"A", "B"}

    assert tool.main(site.argv + site.add) == 0
    out = capsys.readouterr().out
    after = _stations(site)
    new = after["금강1교"]
    assert set(after) == {"A", "B", "금강1교"}
    assert new["period"] == ["2018-01-01", "2024-01-10"], "WAMIS 가 오늘 값을 줘도 어제에서 자른다"
    assert new["n_days"] == (dt.date(2024, 1, 10) - dt.date(2018, 1, 1)).days + 1 and new["model_trained"] is True
    assert (new["source"], new["source_code"], new["name"], new["terrain"], new["terrain_note"]) == ("WAMIS", CODE, "금강1교", "dam_downstream", "조정지댐 하류")
    assert (new["lat"], new["lon"], new["address"], new["river"]) == (36.454722, 127.416667, "대전광역시 대덕구 석봉동 금강1교", "금강")
    stored = json.loads((site.tmp / "user" / REGION_ID / "gauge" / "series.json").read_text(encoding="utf-8"))
    assert next(s for s in stored["stations"] if s["id"] == "금강1교")["tm_xy"] == [237351.0, 328583.0]
    assert stored["series"]["금강1교"][-1] == {"date": "2024-01-10", "water_level_m": tool.rf.to_float("%.4f" % _level(dt.date(2024, 1, 10)))}

    # 학습은 이 지점만 요청하고, 평가표에는 이 지점의 행이 생긴다
    assert FakeApi.train_bodies == [{"stations": ["금강1교"]}]
    evaluation = site.client.get(f"{BASE}/gauge/evaluation").json()
    assert {r["station_id"] for r in evaluation["rows"]} == {"A", "금강1교"} and evaluation["trained_now"] == ["금강1교"]
    assert site.client.get(f"{BASE}/gauge/{CODE}/forecast").json()["station"]["id"] == "금강1교", "WAMIS 코드로 불러도 같은 지점"
    # 다른 지점의 자료·전망은 그대로
    assert site.client.get(f"{BASE}/gauge/A/series").json()["rows"] == a_series and after["B"] == before["B"]
    assert site.client.get(f"{BASE}/gauge/A/forecast").json()["steps"] == a_forecast

    assert "지금 지점 2개: " in out and "WAMIS 제원: 대전시(금강1교)" in out and "영점표고 EL.22.26 m" in out
    assert "받은 수위: 2018-01-01 ~ 2024-01-10" in out and "빠진 날 0일" in out and "학습 끝" in out and "D+1 " in out
    assert "level_reference 가 unknown" in out and "해발 = 값 + 22.26" in out, "기준면 설정이 없는 설치본에서는 환산값을 알려 준다"
    assert "refresh_feeds.py 가 이 지점도 함께 받습니다(지금 자료 끝 2024-01-10)" in out
    assert f"[완료] 조회: GET http://127.0.0.1:18000{BASE}/gauge/{CODE}/forecast" in out
    daily = [p for p in FakeWamis.paths if p.startswith("/wkw/wl_dtdata")]
    assert len(daily) == 7 and daily[0] == f"/wkw/wl_dtdata?obscd={CODE}&startdt=20180101&enddt=20181231&output=json" and daily[-1].endswith("startdt=20240101&enddt=20240110&output=json")

    # 두 번째 실행: 겹침 구간만 다시 받고, 모델이 있으니 학습하지 않는다. 결과는 같다
    FakeApi.calls, FakeApi.train_bodies, FakeWamis.paths = [], [], []
    assert tool.main(site.argv + ["--code", CODE, "--id", "금강1교"]) == 0
    out = capsys.readouterr().out
    assert "'금강1교' 는 이미 있습니다(2018-01-01 ~ 2024-01-10" in out and "이어 붙입니다" in out and "학습은 건너뜁니다" in out
    assert [p for p in FakeWamis.paths if p.startswith("/wkw/wl_dtdata")] == [f"/wkw/wl_dtdata?obscd={CODE}&startdt=20240103&enddt=20240110&output=json"]
    assert FakeApi.train_bodies == [] and _posts() == [f"{BASE}/gauge/%EA%B8%88%EA%B0%951%EA%B5%90/series"]
    again = _stations(site)["금강1교"]
    assert (again["period"], again["n_days"], again["terrain"], again["terrain_note"]) == (new["period"], new["n_days"], "dam_downstream", "조정지댐 하류"), "인자를 안 줘도 메타는 남는다"

    # --train always 는 다시 학습한다
    assert tool.main(site.argv + ["--code", CODE, "--id", "금강1교", "--train", "always"]) == 0
    assert FakeApi.train_bodies == [{"stations": ["금강1교"]}] and "학습 끝" in capsys.readouterr().out


def test_dry_run_fetches_but_changes_nothing(tool, site, capsys: pytest.CaptureFixture) -> None:
    before = _stations(site)
    assert tool.main(site.argv + site.add + ["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "[미리 보기] 올리지 않았습니다" in out and "새 지점으로 올림" in out and '"source_code": "3008695"' in out
    assert any(p.startswith("/wkw/wl_dtdata") for p in FakeWamis.paths), "받을 양은 실제로 받아서 보여 준다"
    assert _posts() == [] and _stations(site) == before


def test_the_same_observatory_is_not_added_under_a_second_name(tool, site, capsys: pytest.CaptureFixture) -> None:
    tagged = site.client.post(f"{BASE}/gauge/A/series", json={"rows": [{"date": "2023-12-30", "water_level_m": 2.0}], "station": {"source": "WAMIS", "source_code": CODE}})
    assert tagged.status_code == 200
    FakeApi.calls = []
    assert tool.main(site.argv + site.add) == 2
    err = capsys.readouterr().err
    assert f"WAMIS {CODE} 는 이 지역에 이미 'A' 지점으로 있습니다" in err and "--id A" in err
    assert _posts() == [] and FakeWamis.paths == [] and set(_stations(site)) == {"A", "B"}
    # 같은 id 인데 코드가 다르면 그것도 막는다
    assert tool.main(site.argv + ["--code", "1234567", "--id", "A"]) == 2
    assert "원천 코드가 다릅니다(지금 3008695, 요청 1234567)" in capsys.readouterr().err and _posts() == []


def test_unknown_region_api_down_and_bad_arguments(tool, site, capsys: pytest.CaptureFixture) -> None:
    assert tool.main(["--region", "no_such", "--api", "http://127.0.0.1:18000", "--code", CODE, "--id", "금강1교"]) == 2
    err = capsys.readouterr().err
    assert "모르는 지역: no_such" in err and REGION_ID in err
    FakeApi.down = True
    assert tool.main(site.argv + site.add) == 2
    assert "설치본 API(http://127.0.0.1:18000)에 닿지 못했습니다" in capsys.readouterr().err
    FakeApi.down = False
    for bad in (["--id", "금강1교"], ["--id", "금강1교", "--code", "30086"], ["--id", "a/b", "--code", CODE], ["--id", " ", "--code", CODE]):
        with pytest.raises(SystemExit) as stop:
            tool.main(["--region", REGION_ID] + bad)
        assert stop.value.code == 2
    capsys.readouterr()
    assert _posts() == []


def test_wamis_trouble_stops_before_anything_is_uploaded(tool, site, capsys: pytest.CaptureFixture) -> None:
    FakeWamis.down = True
    assert tool.main(site.argv + site.add) == 3
    err = capsys.readouterr().err
    assert "WAMIS(www.wamis.go.kr:8080)에 닿지 않습니다" in err and "--from-file" in err
    FakeWamis.down, FakeWamis.obsinfo = False, '{"result":{"code":"success"},"count":0}'
    assert tool.main(site.argv + site.add) == 3
    assert "WAMIS 에 코드 3008695 인 수위관측소가 없음" in capsys.readouterr().err
    assert _posts() == [] and set(_stations(site)) == {"A", "B"}


def test_offline_file_source_with_and_without_training(tool, site, capsys: pytest.CaptureFixture) -> None:
    days = [dt.date(2018, 1, 1) + dt.timedelta(days=i) for i in range((dt.date(2023, 12, 30) - dt.date(2018, 1, 1)).days + 1)]
    bundle = site.tmp / "bundle_series.json"
    bundle.write_text(json.dumps({
        "stations": [{"id": "금강1교", "name": "금강1교", "source": "WAMIS", "source_code": CODE, "terrain": "dam_downstream", "lat": 36.454722, "lon": 127.416667, "tm_xy": [237351.0, 328583.0]}],
        "series": {"금강1교": [{"date": d.isoformat(), "water_level_m": _level(d)} for d in days]},
    }, ensure_ascii=False), encoding="utf-8")

    assert tool.main(site.argv + ["--id", "금강1교", "--from-file", str(bundle), "--train", "never"]) == 0
    out = capsys.readouterr().out
    station = _stations(site)["금강1교"]
    assert FakeWamis.paths == [], "파일로 넣을 때는 WAMIS 에 묻지 않는다"
    assert (station["period"], station["source_code"], station["terrain"], station["lat"], station["model_trained"]) == (["2018-01-01", "2023-12-30"], CODE, "dam_downstream", 36.454722, False)
    assert "학습하지 않았습니다(--train never)" in out and FakeApi.train_bodies == [] and "[완료]" in out
    assert f"gauge/{CODE}/forecast" in out, "파일의 지점 메타에서 WAMIS 코드를 읽는다"

    # 같은 파일로 다시 — 이번에는 모델이 없으니 학습한다
    assert tool.main(site.argv + ["--id", "금강1교", "--from-file", str(bundle)]) == 0
    out = capsys.readouterr().out
    assert FakeApi.train_bodies == [{"stations": ["금강1교"]}] and "학습 끝" in out and "전망: 기준일 2023-12-30" in out
    assert _stations(site)["금강1교"]["model_trained"] is True and _stations(site)["금강1교"]["n_days"] == len(days)

    # 없는 파일·지점이 없는 파일은 올리기 전에 멈춘다
    FakeApi.calls = []
    assert tool.main(site.argv + ["--id", "없는지점", "--from-file", str(bundle)]) == 3
    assert tool.main(site.argv + ["--id", "금강1교", "--from-file", str(site.tmp / "missing.json")]) == 3
    assert "파일을 읽지 못했습니다" in capsys.readouterr().err and _posts() == []


def test_training_failure_is_reported_but_the_series_stays(tool, site, capsys: pytest.CaptureFixture) -> None:
    short = site.tmp / "short.csv"
    short.write_text("date,water_level_m\n" + "".join("2023-%02d-01,%.2f\n" % (m, 1.0 + 0.1 * m) for m in range(1, 13)), encoding="utf-8")
    assert tool.main(site.argv + ["--id", "짧은지점", "--from-file", str(short)]) == 1
    captured = capsys.readouterr()
    assert "자료가 12일뿐입니다" in captured.out and "[실패] 학습 실패" in captured.err and "[일부 실패] 일 수위는 올라갔습니다" in captured.out
    station = _stations(site)["짧은지점"]
    assert station["n_days"] == 12 and station["source"] == "user_upload" and station["model_trained"] is False
    assert {r["station_id"] for r in site.client.get(f"{BASE}/gauge/evaluation").json()["rows"]} == {"A"}, "다른 지점의 평가는 그대로"


def test_it_waits_for_a_running_refresh(tool, site, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    names: list[str] = []

    def busy(name: str):
        names.append(name)
        return None

    monkeypatch.setattr(tool.rf, "acquire_lock", busy)
    assert tool.main(site.argv + site.add) == 4
    assert "자료 갱신(refresh_feeds.py)이 진행 중" in capsys.readouterr().err and _posts() == []
    assert names == ["watercast_refresh_feeds_http_127_0_0_1_18000.lock"], "갱신 도구와 같은 잠금을 쓴다"


# ── 시 자료(--hourly-init) ─────────────────────────────────────────────────────────

HOURLY = f"{BASE}/gauge/%EA%B8%88%EA%B0%951%EA%B5%90/hourly"


def _hourly_paths() -> list[str]:
    return [p for p in FakeWamis.paths if p.startswith("/wkw/wl_hrdata")]


def test_hourly_levels_are_started_on_request_and_topped_up_afterwards(tool, site, capsys: pytest.CaptureFixture) -> None:
    assert tool.main(site.argv + site.add) == 0
    assert _hourly_paths() == [] and HOURLY not in _posts(), "달라고 하지 않으면 시 자료는 받지 않는다"
    assert site.client.get(f"{BASE}/gauge/{CODE}/forecast-hourly").status_code == 404
    capsys.readouterr()

    # 최근 60일: 2023-11-12 ~ 오늘. WAMIS 가 내일 시각까지 줘도 오늘 24시에서 자른다
    FakeApi.calls, FakeWamis.paths = [], []
    assert tool.main(site.argv + ["--code", CODE, "--id", "금강1교", "--hourly-init", "60"]) == 0
    out = capsys.readouterr().out
    assert _hourly_paths() == [f"/wkw/wl_hrdata?obscd={CODE}&startdt={lo}&enddt={hi}&output=json" for lo, hi in (("20231112", "20231130"), ("20231201", "20231231"), ("20240101", "20240111"))]
    assert _posts().count(HOURLY) == 1
    status = site.client.get(f"{BASE}/gauge/{CODE}/hourly?with_eval=false").json()
    assert status["available"] is True and status["period"] == ["2023111201", "2024011124"] and status["n_hours"] == 61 * 24
    assert status["source_code"] == CODE
    forecast = site.client.get(f"{BASE}/gauge/{CODE}/forecast-hourly?horizon_hours=24").json()
    assert len(forecast["steps"]) == 24 and forecast["steps"][0]["method"] == "ridge_ar_hourly"
    assert "시 자료 올림: 2023111201 ~ 2024011124, 이번에 1464시간" in out and "시 단위 전망: 원점 " in out and "+24시간 " in out
    assert "직전값 유지로 나옵니다" not in out and "[완료]" in out

    # 다시 실행: 이미 그만큼 있으니 끝의 이틀만 다시 받는다. 자료는 그대로
    FakeApi.calls, FakeWamis.paths = [], []
    assert tool.main(site.argv + ["--code", CODE, "--id", "금강1교", "--hourly-init", "60"]) == 0
    out = capsys.readouterr().out
    assert "시 자료가 이미 있습니다(2023111201 ~ 2024011124, 1464시간)" in out
    assert _hourly_paths() == [f"/wkw/wl_hrdata?obscd={CODE}&startdt=20240109&enddt=20240111&output=json"]
    again = site.client.get(f"{BASE}/gauge/{CODE}/hourly?with_eval=false").json()
    assert (again["period"], again["n_hours"]) == (status["period"], status["n_hours"])

    # 더 긴 기간을 달라고 하면 앞쪽도 채운다
    FakeWamis.paths = []
    assert tool.main(site.argv + ["--code", CODE, "--id", "금강1교", "--hourly-init", "90"]) == 0
    assert _hourly_paths()[0] == f"/wkw/wl_hrdata?obscd={CODE}&startdt=20231013&enddt=20231031&output=json"
    assert site.client.get(f"{BASE}/gauge/{CODE}/hourly?with_eval=false").json()["period"] == ["2023101301", "2024011124"]


def test_short_hourly_history_is_uploaded_with_a_warning(tool, site, capsys: pytest.CaptureFixture) -> None:
    assert tool.main(site.argv + site.add + ["--hourly-init", "10"]) == 0
    out = capsys.readouterr().out
    assert "시 자료 올림: 2024010101 ~ 2024011124" in out and "직전값 유지로 나옵니다" in out and "37일" in out
    assert site.client.get(f"{BASE}/gauge/{CODE}/forecast-hourly").json()["steps"][0]["method"] == "persistence"


def test_hourly_trouble_is_reported_and_nothing_partial_is_uploaded(tool, site, capsys: pytest.CaptureFixture) -> None:
    # 한 달을 못 받으면 올리지 않는다 — 일 수위·학습은 끝났으므로 종료 코드 1
    FakeWamis.hourly_fail = {"202312"}
    assert tool.main(site.argv + site.add + ["--hourly-init", "60"]) == 1
    captured = capsys.readouterr()
    assert "시 자료 1개 달을 받지 못해 올리지 않았습니다(2023-12: HTTP 500)" in captured.err and "[일부 실패] 일 수위는 올라갔습니다" in captured.out
    assert HOURLY not in _posts() and _stations(site)["금강1교"]["model_trained"] is True
    assert site.client.get(f"{BASE}/gauge/{CODE}/hourly?with_eval=false").status_code == 404

    # 같은 명령을 다시 실행하면 처음부터 받아 채운다
    FakeWamis.hourly_fail, FakeApi.calls = set(), []
    assert tool.main(site.argv + site.add + ["--hourly-init", "60"]) == 0
    assert _posts().count(HOURLY) == 1 and site.client.get(f"{BASE}/gauge/{CODE}/hourly?with_eval=false").json()["n_hours"] == 61 * 24
    capsys.readouterr()

    # 시 자료를 내지 않는 관측소
    FakeWamis.hourly_empty, FakeApi.calls = True, []
    assert tool.main(site.argv + ["--code", "3008699", "--id", "새지점", "--start", "2018-01-01", "--hourly-init", "60"]) == 1
    assert "받은 시 자료가 없습니다(WAMIS 3008699" in capsys.readouterr().err and not any(p.endswith("/hourly") for p in _posts())

    # WAMIS 코드가 없는 지점(파일로 넣은 지점)은 시 자료를 받을 수 없다
    rows = site.tmp / "rows.csv"
    rows.write_text("date,water_level_m\n" + "".join("%s,%.4f\n" % (dt.date(2018, 1, 1) + dt.timedelta(days=i), 1.0 + 0.001 * (i % 50)) for i in range(2000)), encoding="utf-8")
    assert tool.main(site.argv + ["--id", "파일지점", "--from-file", str(rows), "--train", "never", "--hourly-init", "60"]) == 1
    assert "시 자료는 WAMIS 코드가 있어야 받습니다" in capsys.readouterr().err

    with pytest.raises(SystemExit) as stop:
        tool.main(site.argv + site.add + ["--hourly-init", "-1"])
    assert stop.value.code == 2
    assert "--hourly-init 은 0 ~ 2196 일입니다" in capsys.readouterr().err


def test_dry_run_mentions_the_hourly_plan_without_fetching_it(tool, site, capsys: pytest.CaptureFixture) -> None:
    assert tool.main(site.argv + site.add + ["--hourly-init", "60", "--dry-run"]) == 0
    assert "시 자료: WAMIS 시 수위 최근 60일을 받아 올림" in capsys.readouterr().out
    assert _hourly_paths() == [] and _posts() == []

