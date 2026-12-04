"""바깥 연결 점검과 "밖으로 못 나가는 설치"의 수집 경로(2026-12-04).

현장 운영서버는 호스트만 인터넷이 되고 docker bridge 컨테이너는 밖으로 못 나간다. 그 조건에서
수집 잡이 긴 재시도 없이 몇 초 안에 이유(error_kind)와 대안(hint_ko)을 남기고 끝나는지,
호스트가 받아 올리는 경로(시 자료 올리기)가 수집 잡과 같은 결과를 만드는지 본다.

소켓 연결(``outbound._connect``)만 바꿔 끼우므로 테스트는 네트워크를 타지 않는다.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import pytest

from backend.app import outbound
from backend.app.screens import wamis as wamis_module
from backend.tests.test_gauge_hourly import _rows as _hourly_rows
from backend.tests.test_screens_api import _screens_client, _wamis_rows

BLOCKED = "TimeoutError: timed out"


@pytest.fixture(autouse=True)
def _clean_probe_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("WATERCAST_OUTBOUND_PROBE", raising=False)
    monkeypatch.delenv("WATERCAST_OUTBOUND_PROBE_TIMEOUT_S", raising=False)
    outbound.reset_cache()
    yield
    outbound.reset_cache()


def _block(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """컨테이너에서 밖으로 나가는 연결이 전부 막힌 상태를 흉내 낸다 → 시도한 (host, port) 기록."""

    calls: list[tuple[str, int]] = []

    def connect(host: str, port: int, timeout: float) -> str | None:
        calls.append((host, port))
        return BLOCKED

    monkeypatch.setattr(outbound, "_connect", connect)
    return calls


def _assert_no_outbound(job: dict, target: str = "wamis") -> None:
    assert job["status"] == "failed" and job["error_kind"] == "no_outbound", job
    assert "바깥 연결 불가" in job["error"] and BLOCKED in job["error"]
    assert "refresh_feeds.py" in job["hint_ko"] and "/api/v1/feeds/outbound" in job["hint_ko"]
    assert job["outbound"]["target"] == target and job["outbound"]["reachable"] is False and job["outbound"]["error"] == BLOCKED


# ── 점검 함수 ─────────────────────────────────────────────────────────────────────


def test_probe_reports_reachability_and_caches_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int, float]] = []
    answer: dict[str, str | None] = {"error": None}

    def connect(host: str, port: int, timeout: float) -> str | None:
        calls.append((host, port, timeout))
        return answer["error"]

    monkeypatch.setattr(outbound, "_connect", connect)
    first = outbound.probe("wamis")
    assert set(first) == {"target", "label", "host", "port", "reachable", "elapsed_ms", "error", "checked_at", "cached"}
    assert first["reachable"] is True and first["error"] is None and first["cached"] is False
    assert (first["host"], first["port"]) == ("www.wamis.go.kr", 8080) and calls == [("www.wamis.go.kr", 8080, 5.0)]
    assert outbound.probe("wamis")["cached"] is True and len(calls) == 1          # 2분 안에는 다시 붙지 않는다
    assert outbound.probe("kma")["host"] == "apis.data.go.kr" and len(calls) == 2  # 대상별로 따로 기억

    answer["error"] = BLOCKED
    assert outbound.probe("wamis")["reachable"] is True                            # 기억한 답
    fresh = outbound.probe("wamis", use_cache=False, timeout=2)
    assert fresh["reachable"] is False and fresh["error"] == BLOCKED and fresh["cached"] is False and calls[-1][2] == 2.0
    assert outbound.probe("wamis")["reachable"] is False and outbound.probe("wamis")["cached"] is True
    outbound.reset_cache()
    answer["error"] = None
    again = outbound.probe("wamis")
    assert again["reachable"] is True and again["cached"] is False  # 기억을 지우면 다시 붙어 본다
    assert outbound._FAIL_TTL_S < outbound._OK_TTL_S  # 막힌 답은 짧게만 기억한다(복구를 빨리 알아챈다)
    with pytest.raises(KeyError):
        outbound.probe("nope")


def test_probe_timeout_comes_from_env_and_is_clamped(monkeypatch: pytest.MonkeyPatch) -> None:
    assert outbound._timeout_s() == 5.0
    for raw, expected in (("0.1", 1.0), ("12", 12.0), ("999", 30.0), ("abc", 5.0)):
        monkeypatch.setenv("WATERCAST_OUTBOUND_PROBE_TIMEOUT_S", raw)
        assert outbound._timeout_s() == expected


def test_require_outbound_raises_with_hint_and_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _block(monkeypatch)
    with pytest.raises(outbound.OutboundUnavailable) as caught:
        outbound.require_outbound("wamis")
    exc = caught.value
    assert exc.error_kind == "no_outbound" and exc.hint_ko == outbound.HINT_KO and exc.probe["reachable"] is False
    assert "www.wamis.go.kr:8080" in str(exc) and BLOCKED in str(exc) and "refresh_feeds.py" in str(exc)
    assert calls == [("www.wamis.go.kr", 8080)]
    with pytest.raises(outbound.OutboundUnavailable):
        outbound.require_outbound("wamis")
    assert len(calls) == 1  # 막힌 답도 잠깐 기억해, 지점마다 다시 기다리지 않는다
    for off in ("0", "false", "No", " OFF "):
        monkeypatch.setenv("WATERCAST_OUTBOUND_PROBE", off)
        outbound.require_outbound("wamis")  # 점검을 끄면 그냥 지나간다(수집 함수가 직접 시도)
    monkeypatch.setenv("WATERCAST_OUTBOUND_PROBE", "1")
    with pytest.raises(outbound.OutboundUnavailable):
        outbound.require_outbound("kma")


# ── 밖으로 못 나가는 서버에서의 수집 잡 ─────────────────────────────────────────────────


def test_gauge_collect_fails_in_seconds_with_reason_and_hint_when_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _block(monkeypatch)
    client = _screens_client(tmp_path)
    before = client.get("/api/v1/regions/toy/gauge/A/series").json()["n"]
    started = time.monotonic()
    response = client.post(
        "/api/v1/regions/toy/gauge/collect",
        json={"stations": [{"id": "A", "code": "2022680"}, {"id": "B", "code": "2022670"}, {"id": "새지점", "code": "2022685"}],
              "start": "2025-01-01", "end": "2026-12-02", "async_run": False},
    )
    elapsed = time.monotonic() - started
    assert response.status_code == 200, response.text
    job = response.json()
    _assert_no_outbound(job)
    assert elapsed < 5.0 and calls == [("www.wamis.go.kr", 8080)]  # 지점·연도마다 60초씩 기다리지 않는다
    assert job["n_stations"] == 3 and job["n_merged"] == 0 and job["n_failed"] == 3 and job["current"] is None
    assert [s["status"] for s in job["stations"]] == ["failed"] * 3
    assert all("WAMIS 로 나가는 연결이 되지 않습니다" in s["note"] for s in job["stations"])
    # 아무것도 바뀌지 않았다 — 새 지점도 생기지 않는다
    assert client.get("/api/v1/regions/toy/gauge/A/series").json()["n"] == before
    assert {s["id"] for s in client.get("/api/v1/regions/toy/gauge/stations").json()} == {"A", "B"}
    polled = client.get(f"/api/v1/regions/toy/gauge/collect/jobs/{job['job_id']}").json()
    assert polled["error_kind"] == "no_outbound" and polled["hint_ko"] == job["hint_ko"]


def test_hourly_dam_and_weather_collect_fail_the_same_way_when_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _block(monkeypatch)
    monkeypatch.setenv("KMA_API_KEY", "test-key")
    client = _screens_client(tmp_path)

    hourly = client.post("/api/v1/regions/toy/gauge/collect-hourly", json={
        "stations": [{"id": "A", "code": "2022680"}, {"id": "B", "code": "2022670"}], "start": "2026-11-01", "end": "2026-12-02", "async_run": False})
    assert hourly.status_code == 200, hourly.text
    _assert_no_outbound(hourly.json())
    assert hourly.json()["n_done"] == 0 and hourly.json()["n_failed"] == 2
    assert [s["status"] for s in hourly.json()["stations"]] == ["failed", "failed"]
    assert client.get("/api/v1/regions/toy/gauge/hourly").json()["n_available"] == 0

    dam = client.post("/api/v1/regions/toy/dam/collect", json={"dam_code": "3008110", "dam_name": "대청댐", "start": "2025-01-01", "end": "2026-12-02", "async_run": False})
    assert dam.status_code == 200, dam.text
    _assert_no_outbound(dam.json())
    assert client.get("/api/v1/regions/toy/dam").json()["available"] is False

    weather = client.post("/api/v1/regions/toy/weather/collect", json={"station_id": "159", "start": "2025-01-01", "end": "2026-12-02", "source": "asos", "async_run": False})
    assert weather.status_code == 200, weather.text
    _assert_no_outbound(weather.json(), target="kma")
    assert weather.json()["years"] == [] and not (tmp_path / "user" / "toy" / "weather" / "asos_daily.json").exists()

    # 기상청 단기예보(동기 호출)는 502 로 같은 이유를 알린다
    forecast = client.post("/api/v1/regions/toy/weather/forecast-collect", json={"station_id": "A"})
    assert forecast.status_code == 502 and "바깥 연결 불가" in forecast.json()["detail"] and "refresh_feeds.py" in forecast.json()["detail"]
    assert sorted(set(calls)) == [("apis.data.go.kr", 443), ("www.wamis.go.kr", 8080)] and len(calls) == 2  # 대상마다 한 번씩만


def test_wamis_station_list_falls_back_to_the_shipped_copy_when_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _block(monkeypatch)
    client = _screens_client(tmp_path)
    started = time.monotonic()
    response = client.get("/api/v1/wamis/stations", params={"basin": 2, "match": "구포"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert time.monotonic() - started < 5.0
    assert body["source"] == "cache" and "저장소 사본" in body["note_ko"] and any(i["code"] == "2022680" for i in body["items"])


def test_collect_by_source_code_or_location_id_appends_to_the_existing_station(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []

    def fake_collect(stations: dict[str, str], start: str, end: str):
        seen.append(dict(stations))
        return {name: [dict(r, obscd=code) for r in _wamis_rows(2024, 60)] for name, code in stations.items()}, []

    monkeypatch.setattr(wamis_module, "wamis_collect", fake_collect)
    monkeypatch.setattr(wamis_module, "today_kst", lambda: dt.date(2024, 6, 1))
    client = _screens_client(tmp_path)
    body = {"start": "2024-01-01", "end": "2024-02-29", "async_run": False}

    # 1) 처음에는 지점 id 로, 표시 이름과 코드를 붙여 받는다
    first = client.post("/api/v1/regions/toy/gauge/collect", json={**body, "stations": [{"id": "A", "name": "에이 관측소", "code": "2022680"}]}).json()
    assert first["status"] == "done" and first["stations"][0]["id"] == "A" and "requested_id" not in first["stations"][0]
    # 2) 연계 모듈이 위성 위치 id 로 부른다 → 같은 지점에 이어 붙고, 무엇으로 불렀는지 남는다
    by_loc = client.post("/api/v1/regions/toy/gauge/collect", json={**body, "stations": [{"id": "gupo", "code": "2022680"}]}).json()
    entry = by_loc["stations"][0]
    assert by_loc["status"] == "done" and entry["id"] == "A" and entry["requested_id"] == "gupo" and entry["status"] == "done"
    # 3) 원천 코드를 id 로 부른다 → 같은 코드가 이미 있는 지점으로
    by_code = client.post("/api/v1/regions/toy/gauge/collect", json={**body, "stations": [{"id": "2022680", "code": "2022680"}]}).json()
    assert by_code["stations"][0]["id"] == "A" and by_code["stations"][0]["requested_id"] == "2022680"
    assert seen == [{"A": "2022680"}, {"gupo": "2022680"}, {"2022680": "2022680"}]

    stations = {s["id"]: s for s in client.get("/api/v1/regions/toy/gauge/stations").json()}
    assert set(stations) == {"A", "B"}                        # 별칭 이름의 새 지점이 따로 생기지 않는다
    assert stations["A"]["name"] == "에이 관측소"            # 이름 없이 부른 수집이 표시 이름을 지우지 않는다
    assert stations["A"]["source_code"] == "2022680" and stations["A"]["period"][1] == "2024-02-29"


def test_daily_collect_never_stores_today_because_the_daily_mean_is_still_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_collect(stations: dict[str, str], start: str, end: str):
        return {name: [dict(r, obscd=code) for r in _wamis_rows(2024, 62)] for name, code in stations.items()}, []  # 2024-01-01 ~ 03-02

    monkeypatch.setattr(wamis_module, "wamis_collect", fake_collect)
    monkeypatch.setattr(wamis_module, "today_kst", lambda: dt.date(2024, 3, 1))
    client = _screens_client(tmp_path)
    job = client.post("/api/v1/regions/toy/gauge/collect", json={
        "stations": [{"id": "A", "code": "2022680"}], "start": "2024-01-01", "end": "2024-03-02", "min_coverage": 0.0, "async_run": False}).json()
    entry = job["stations"][0]
    assert job["status"] == "done" and entry["status"] == "done" and entry["n_days"] == 60
    assert entry["period"] == ["2024-01-01", "2024-02-29"] and "오늘(2024-03-01) 이후 2행" in entry["note"]
    rows = client.get("/api/v1/regions/toy/gauge/A/series").json()["rows"]
    assert rows[-1]["date"] == "2024-02-29"


# ── 호스트가 받은 시 자료 올리기 ────────────────────────────────────────────────────────


def _as_upload(rows: list[tuple[str, float | None]]) -> list[list]:
    return [[key, value] for key, value in rows]


def test_hourly_upload_stores_what_the_collect_job_would_and_feeds_the_hourly_forecast(tmp_path: Path) -> None:
    client = _screens_client(tmp_path)
    rows = _as_upload(_hourly_rows(dt.datetime(2024, 1, 1, 1), 24 * 60))
    # 연계 모듈 표기(위성 위치 id)로 올려도 실제 지점 파일에 들어간다
    first = client.post("/api/v1/regions/toy/gauge/gupo/hourly", json={"rows": rows[: 24 * 40], "code": "2022680"})
    assert first.status_code == 200, first.text
    assert first.json() == {"region_id": "toy", "station_id": "A", "n_rows": 24 * 40, "n_new": 24 * 40, "n_total": 24 * 40,
                            "period": first.json()["period"], "source_code": "2022680"}
    # 겹쳐서 다시 올리면 새 시각만 늘어난다(같은 시각은 새 값, 빈 값은 기존 유지)
    second = client.post("/api/v1/regions/toy/gauge/A/hourly", json={"rows": rows[24 * 30:] + [[rows[0][0], None]]}).json()
    assert second["n_new"] == 24 * 20 and second["n_total"] == 24 * 60 and second["source_code"] == "2022680"
    stored = json.loads((tmp_path / "user" / "toy" / "gauge" / "hourly" / "A.json").read_text(encoding="utf-8"))
    assert stored["n"] == 24 * 60 and stored["rows"][0][1] == rows[0][1]

    status = client.get("/api/v1/regions/toy/gauge/hourly").json()
    item = {i["station_id"]: i for i in status["stations"]}["A"]
    assert item["available"] and item["n_hours"] == 24 * 60 and item["enough_to_forecast"] and item["datum"] is None
    forecast = client.get("/api/v1/regions/toy/gauge/gupo/forecast-hourly", params={"as_of": "2024-02-20T12:00", "horizon_hours": 6})
    assert forecast.status_code == 200, forecast.text
    f = forecast.json()
    assert f["station_id"] == "A" and f["station_alias"] == {"requested": "gupo", "resolved": "A"} and len(f["steps"]) == 6
    assert f["level_reference"]["kind"] == "unknown" and f["level_reference"]["published_offset_m"] == 0.0  # 기준 설정이 없어도 블록은 있다
    assert client.get("/api/v1/regions/toy/gauge/A/forecast-hourly", params={"horizon_hours": 3}).json()["station_alias"] is None


def test_hourly_upload_rejects_malformed_rows_with_the_row_number(tmp_path: Path) -> None:
    client = _screens_client(tmp_path)
    url = "/api/v1/regions/toy/gauge/A/hourly"
    cases = [
        ([["2024010101"]], "rows[0]"),                      # 값이 없다
        ([["2024010101", 1.0], ["20240101", 1.0]], "rows[1]"),  # 시각 자리수
        ([["2024010100", 1.0]], "HH 01..24"),               # 0시는 전날 24 로 쓴다
        ([["2024010125", 1.0]], "HH 01..24"),
        ([["2024023001", 1.0]], "달력에 없습니다"),
        ([["2024010101", "높음"]], "숫자가 아닙니다"),
    ]
    for rows, needle in cases:
        response = client.post(url, json={"rows": rows})
        assert response.status_code == 422 and needle in response.json()["detail"], (rows, response.text)
    empty = client.post(url, json={"rows": [["2024010101", None], ["2024010102", ""]]})
    assert empty.status_code == 422 and "유효한 수위가 하나도 없습니다" in empty.json()["detail"]
    assert client.post(url, json={"rows": []}).status_code == 422
    assert client.post(url, json={"rows": [["2024010101", 1.0]], "code": "12"}).status_code == 422
    assert client.post("/api/v1/regions/nope/gauge/A/hourly", json={"rows": [["2024010101", 1.0]]}).status_code == 404
    assert not (tmp_path / "user" / "toy" / "gauge" / "hourly" / "A.json").exists()


def test_hourly_upload_keeps_published_values_and_corrects_the_datum_change_on_read(tmp_path: Path) -> None:
    client = _screens_client(tmp_path)
    (tmp_path / "builtin" / "toy" / "gauge" / "datum.json").write_text(json.dumps({
        "schema": "watercast.gauge.datum/1",
        "stations": {"A": {"reference": {"kind": "staff_gauge", "zero_elevation_el_m": -1.0, "zero_elevation_current_el_m": -6.0},
                           "shifts": [{"effective_from": "2024-02-01T00:00", "offset_m": 5.0}]}},
    }), encoding="utf-8")
    change = dt.datetime(2024, 2, 1)
    published: list[list] = []
    for key, value in _hourly_rows(dt.datetime(2024, 1, 1, 1), 24 * 60):
        stamp = dt.datetime.strptime(key[:8], "%Y%m%d") + dt.timedelta(hours=int(key[8:10]))
        published.append([key, round(value + (5.0 if stamp >= change else 0.0), 3)])
    assert client.post("/api/v1/regions/toy/gauge/A/hourly", json={"rows": published, "code": "2022680"}).status_code == 200
    stored = json.loads((tmp_path / "user" / "toy" / "gauge" / "hourly" / "A.json").read_text(encoding="utf-8"))
    assert max(v for _, v in stored["rows"]) > 7.0  # 파일에는 발표값 그대로

    item = client.get("/api/v1/regions/toy/gauge/A/hourly", params={"with_eval": "false"}).json()
    assert item["datum"]["shifts"][0]["check"] == "confirmed" and item["datum"]["n_corrected"] == sum(1 for _, v in published if v > 7.0)
    f = client.get("/api/v1/regions/toy/gauge/A/forecast-hourly", params={"horizon_hours": 12}).json()
    assert all(2.0 < step["forecast_m"] < 5.0 for step in f["steps"])  # 전망은 모델 기준(변경 전 기준면)으로 이어진다
    ref = f["level_reference"]
    assert ref["kind"] == "staff_gauge" and ref["to_el_offset_m"] == -1.0
    assert ref["published_offset_m"] == 5.0 and ref["applied_offset_latest_m"] == 5.0 and "현재 발표값" in ref["note_ko"]
