"""자료 최신 상태·호스트 수집분 올리기·장면 전망 파일 다시 만들기(``backend/app/screens/feeds.py``, 2026-12-04).

토이 지역(수위 2018-01-01 ~ 2023-12-30)으로 배선을 검사한다 — '오늘'은 ``_today_kst`` 를 바꿔 끼워 고정한다.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import outbound
from backend.app.pipeline.jobs import level_forecast_refresh_reason
from backend.app.pipeline.steps import LEVEL_FORECAST_WRITER, STEP_LABELS, STEP_ORDER
from backend.app.screens import feeds as feeds_module
from backend.app.screens.weather_collect import PROVIDER_ASOS, PROVIDER_SAMPLE
from backend.tests.test_scene_pipeline import REGION_ID, _app
from backend.tests.test_screens_api import _screens_client


def _fix_today(monkeypatch: pytest.MonkeyPatch, day: str) -> None:
    monkeypatch.setattr(feeds_module, "_today_kst", lambda: dt.date.fromisoformat(day))


def _weather(first: str, n: int, *, rain: float | None = 1.5) -> list[dict]:
    start = dt.date.fromisoformat(first)
    return [
        {"date": (start + dt.timedelta(days=i)).isoformat(), "precipitation_mm": rain, "avg_temperature_c": 3.0,
         "min_temperature_c": -1.0, "max_temperature_c": 8.0, "humidity_pct": 55.0}
        for i in range(n)
    ]


# ── 자료 상태 ─────────────────────────────────────────────────────────────────────


def test_feed_status_is_ok_while_data_is_recent_and_flags_stale_gauge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KMA_API_KEY", raising=False)
    client = _screens_client(tmp_path)
    _fix_today(monkeypatch, "2024-01-01")
    fresh = client.get("/api/v1/regions/toy/feeds").json()
    assert fresh["today_kst"] == "2024-01-01" and fresh["expected_latest"] == "2023-12-31" and fresh["detail"] is True
    assert fresh["ok"] is True and fresh["problems_ko"] == [] and fresh["actions_ko"] == [] and fresh["notes_ko"] == []
    gauge = fresh["gauge"]
    assert gauge["available"] and gauge["n_stations"] == 2 and gauge["stale"] is False and gauge["stale_after_days"] == 3
    assert gauge["n_forecast_stations"] == 1 and gauge["stale_scope"] == "forecast_stations" and gauge["n_with_model"] == 0
    a = next(s for s in gauge["stations"] if s["id"] == "A")
    assert a["last_observed"] == "2023-12-30" and a["age_days"] == 2 and a["behind_days"] == 1 and a["stale"] is False
    assert a["forecast_station"] is True and a["satellite_location"] == "gupo" and a["has_model"] is False
    assert a["datum"] is None and a["selected_models"] is None and a["suspect_steps"] == []
    assert a["hourly"] == {"available": False, "n_hours": 0, "period": None, "updated_at": None}
    assert fresh["weather"]["available"] is False and fresh["weather"]["stale"] is False and fresh["weather"]["kma_key_configured"] is False
    assert fresh["dam"]["available"] is False and fresh["scenes"]["n"] == 0

    _fix_today(monkeypatch, "2024-03-01")
    stale = client.get("/api/v1/regions/toy/feeds").json()
    assert stale["ok"] is False and stale["gauge"]["stale"] is True and stale["gauge"]["n_stale"] == 1  # 전망 지점(A)만 센다
    a = next(s for s in stale["gauge"]["stations"] if s["id"] == "A")
    assert a["age_days"] == 62 and a["behind_days"] == 61 and a["stale"] is True
    assert any("수위 자료가 뒤처졌습니다" in p and "2023-12-30" in p and "as_of_clamped" in p for p in stale["problems_ko"])
    assert any("refresh_feeds.py" in s and "/regions/toy/gauge/collect" in s for s in stale["actions_ko"])
    # 뒤처짐 기준은 환경변수로 바꾼다(전망 응답 data_freshness 와 같은 값)
    monkeypatch.setenv("GAUGE_DATA_STALE_DAYS", "90")
    relaxed = client.get("/api/v1/regions/toy/feeds").json()
    assert relaxed["ok"] is True and relaxed["gauge"]["stale_after_days"] == 90
    assert client.get("/api/v1/regions/nope/feeds").status_code == 404


def test_feeds_list_is_light_and_counts_ok_regions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KMA_API_KEY", "test-key")
    client = _screens_client(tmp_path)
    _fix_today(monkeypatch, "2024-03-01")
    body = client.get("/api/v1/feeds").json()
    assert body["today_kst"] == "2024-03-01" and body["expected_latest"] == "2024-02-29"
    assert body["n_regions"] == 1 and body["n_ok"] == 0 and body["kma_key_configured"] is True
    assert "refresh_feeds.py" in body["refresh_tool_ko"]
    region = body["regions"][0]
    assert region["region_id"] == "toy" and region["detail"] is False and region["weather"]["used_by"] is None
    assert "selected_models" not in region["gauge"]["stations"][0] and "suspect_steps" not in region["gauge"]["stations"][0]
    assert client.get("/api/v1/feeds", params={"gauge_only": True}).json()["n_regions"] == 1
    detailed = client.get("/api/v1/feeds", params={"detail": True}).json()["regions"][0]
    assert detailed["detail"] is True and "suspect_steps" in detailed["gauge"]["stations"][0]


def test_feed_status_reports_unlisted_level_step_as_a_problem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _screens_client(tmp_path)
    # 지점 B 에 2024년 자료를 +5 m 올려 붙인다 — 설정(datum.json)에 없는 기준면 이동
    first = dt.date(2023, 12, 31)
    rows = [{"date": (first + dt.timedelta(days=i)).isoformat(), "water_level_m": 7.0 + 0.01 * (i % 5)} for i in range(60)]
    assert client.post("/api/v1/regions/toy/gauge/B/series", json={"rows": rows, "replace": False, "station": {}}).status_code == 200
    _fix_today(monkeypatch, "2024-03-01")
    status = client.get("/api/v1/regions/toy/feeds").json()
    b = next(s for s in status["gauge"]["stations"] if s["id"] == "B")
    assert len(b["suspect_steps"]) == 1 and b["suspect_steps"][0]["date"] == "2023-12-31" and b["suspect_steps"][0]["step_m"] > 4.0
    assert any("B: 설정에 없는 수준 이동 의심" in p and "gauge/datum.json" in p for p in status["problems_ko"])
    # 가벼운 판은 이 탐색을 하지 않는다
    assert not any("수준 이동" in p for p in client.get("/api/v1/feeds").json()["regions"][0]["problems_ko"])


def test_feed_status_notes_unverified_datum_shift_without_failing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _screens_client(tmp_path)
    # 변경 시각이 자료 끝 하루 전 — 뒤쪽 자료가 3일이 못 돼 자료로 확인하지 못한다(unverified) → 설정대로 보정하고 알려만 준다
    (tmp_path / "builtin" / "toy" / "gauge" / "datum.json").write_text(json.dumps({
        "schema": "watercast.gauge.datum/1",
        "stations": {"A": {"reference": {"kind": "staff_gauge", "zero_elevation_el_m": -1.0, "zero_elevation_current_el_m": -3.0},
                           "shifts": [{"effective_from": "2023-12-29T00:00", "offset_m": 2.0}]}},
    }), encoding="utf-8")
    _fix_today(monkeypatch, "2024-01-01")
    status = client.get("/api/v1/regions/toy/feeds").json()
    a = next(s for s in status["gauge"]["stations"] if s["id"] == "A")
    assert a["datum"]["kind"] == "staff_gauge" and a["datum"]["expected_zero_elevation_el_m"] == -3.0
    assert a["datum"]["shifts"][0]["check"] == "unverified" and a["datum"]["shifts"][0]["applied"] is True
    assert status["ok"] is True and status["problems_ko"] == []
    assert len(status["notes_ko"]) == 1 and "설정대로 보정했습니다" in status["notes_ko"][0] and "발표값 그대로" in status["notes_ko"][0]


# ── 바깥 연결 ─────────────────────────────────────────────────────────────────────


def test_outbound_endpoint_reports_each_target_and_hint_when_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KMA_API_KEY", raising=False)
    client = _screens_client(tmp_path)
    seen: list[tuple[str, bool]] = []

    def fake_probe(target: str, *, timeout=None, use_cache=True):
        seen.append((target, use_cache))
        host, port, label = outbound.TARGETS[target]
        return {"target": target, "label": label, "host": host, "port": port, "reachable": target == "kma",
                "elapsed_ms": 5, "error": None if target == "kma" else "TimeoutError: timed out", "checked_at": "now", "cached": False}

    monkeypatch.setattr(outbound, "probe", fake_probe)
    blocked = client.get("/api/v1/feeds/outbound").json()
    assert seen == [("wamis", False), ("kma", False)]  # 캐시 없이 새로 본다
    assert blocked["all_reachable"] is False and blocked["kma_key_configured"] is False
    assert blocked["hint_ko"] == outbound.HINT_KO and "refresh_feeds.py" in blocked["hint_ko"]
    assert [t["reachable"] for t in blocked["targets"]] == [False, True]
    monkeypatch.setattr(outbound, "probe", lambda target, **_: {"target": target, "reachable": True})
    assert client.get("/api/v1/feeds/outbound").json() == {
        "all_reachable": True, "targets": [{"target": "wamis", "reachable": True}, {"target": "kma", "reachable": True}],
        "kma_key_configured": False, "hint_ko": None, "note_ko": "reachable 은 TCP 연결 성공 여부다(응답 내용·인증키 유효성은 보지 않는다).",
    }


# ── 기상 올리기 ───────────────────────────────────────────────────────────────────


def test_weather_upload_merges_like_the_collect_job_and_feeds_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KMA_API_KEY", raising=False)
    client = _screens_client(tmp_path)
    _fix_today(monkeypatch, "2024-01-01")
    rows = _weather("2023-12-01", 30)
    rows[3]["precipitation_mm"] = None  # 기상청 무강수일 표기 → 0 으로 저장
    first = client.post("/api/v1/regions/toy/weather/daily", json={"station_id": "159", "station_name": "부산", "source": "host:kma_asos", "rows": rows})
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["provider"] == PROVIDER_ASOS and body["station_id"] == "159" and body["station_name"] == "부산"
    assert body["n_rows"] == 30 and body["n_new"] == 30 and body["n_total"] == 30 and body["period"] == ["2023-12-01", "2023-12-30"]
    assert body["uploaded_range"] == ["2023-12-01", "2023-12-30"] and body["n_missing"] == 0 and body["warnings"] == []
    assert "level-forecast/refresh" in body["next_ko"]
    document = json.loads((tmp_path / "user" / "toy" / "weather" / "asos_daily.json").read_text(encoding="utf-8"))
    assert document["provider"] == PROVIDER_ASOS and document["source"] == "host:kma_asos" and document["uploaded_at"]
    assert document["rows"][3]["precipitation_mm"] == 0.0 and document["rows"][0]["avg_temperature_c"] == 3.0
    manifest = json.loads((tmp_path / "user" / "toy" / "region.json").read_text(encoding="utf-8"))
    assert manifest["weather"]["provider"] == PROVIDER_ASOS and manifest["weather"]["station_id"] == "159"
    # 겹치는 날짜는 새 값으로, 새 날짜만 n_new — 이름을 안 주면 기존 이름 유지
    more = client.post("/api/v1/regions/toy/weather/daily", json={"station_id": "159", "rows": _weather("2023-12-25", 7, rain=9.0)}).json()
    assert more["n_rows"] == 7 and more["n_new"] == 1 and more["n_total"] == 31 and more["period"] == ["2023-12-01", "2023-12-31"]
    assert more["station_name"] == "부산"
    stored = client.get("/api/v1/regions/toy/weather").json()
    assert stored["n"] == 31 and stored["range"] == ["2023-12-01", "2023-12-31"]
    weather = client.get("/api/v1/regions/toy/feeds").json()["weather"]
    assert weather["available"] and weather["provider"] == PROVIDER_ASOS and weather["synthetic"] is False
    assert weather["station_id"] == "159" and weather["last_observed"] == "2023-12-31" and weather["age_days"] == 1 and weather["stale"] is False

    # 기상이 뒤처지면 문제·조치로 알린다(기준: 어제에서 3일 넘게)
    _fix_today(monkeypatch, "2024-01-10")
    behind = client.get("/api/v1/regions/toy/feeds").json()
    assert behind["weather"]["stale"] is True and behind["weather"]["age_days"] == 10
    assert any("기상 자료가 2023-12-31 까지" in p and "weather_stale" in p for p in behind["problems_ko"])
    assert any("/regions/toy/weather/daily" in s and "KMA_API_KEY" in s for s in behind["actions_ko"])


def test_weather_upload_refuses_mixing_stations_future_dates_and_bad_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _screens_client(tmp_path)
    _fix_today(monkeypatch, "2024-01-01")
    url = "/api/v1/regions/toy/weather/daily"
    assert client.post(url, json={"station_id": "159", "station_name": "부산", "rows": _weather("2023-12-01", 10)}).status_code == 200
    other = client.post(url, json={"station_id": "133", "rows": _weather("2023-12-11", 5)})
    assert other.status_code == 422 and "지점 159(부산)" in other.json()["detail"] and "replace_station=true" in other.json()["detail"]
    future = client.post(url, json={"station_id": "159", "rows": _weather("2023-12-30", 5)})
    assert future.status_code == 422 and "미래 날짜" in future.json()["detail"] and "2024-01-02" in future.json()["detail"]
    assert client.post(url, json={"station_id": "159", "rows": [{"date": "2023-12-20", "precipitation_mm": -1}]}).status_code == 422
    assert client.post(url, json={"station_id": "159", "rows": [{"date": "2023-12-20", "avg_temperature_c": 99}]}).status_code == 422
    assert client.post(url, json={"station_id": "부산", "rows": _weather("2023-12-11", 2)}).status_code == 422
    assert client.post(url, json={"station_id": "159", "rows": []}).status_code == 422
    assert client.post("/api/v1/regions/nope/weather/daily", json={"station_id": "159", "rows": _weather("2023-12-11", 2)}).status_code == 404
    assert client.get("/api/v1/regions/toy/weather").json()["n"] == 10, "거절된 요청은 파일을 건드리지 않는다"
    # 지점을 정말 바꿀 때 — 기존 자료와 섞지 않고 교체하며 경고한다
    replaced = client.post(url, json={"station_id": "133", "station_name": "대전", "rows": _weather("2023-12-11", 5), "replace_station": True})
    assert replaced.status_code == 200 and replaced.json()["n_total"] == 5 and any("교체했습니다" in w for w in replaced.json()["warnings"])


def test_weather_upload_replaces_synthetic_sample_and_auto_collect_never_overwrites_real_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KMA_API_KEY", raising=False)
    client = _screens_client(tmp_path)
    sample = client.post("/api/v1/regions/toy/weather/collect", json={"station_id": "159", "start": "2023-12-01", "end": "2023-12-20", "async_run": False})
    assert sample.status_code == 200 and sample.json()["source"] == "sample"
    _fix_today(monkeypatch, "2024-01-01")
    status = client.get("/api/v1/regions/toy/feeds").json()
    assert status["weather"]["synthetic"] is True and status["weather"]["provider"] == PROVIDER_SAMPLE and status["ok"] is False
    assert any("합성 샘플" in p for p in status["problems_ko"])
    real = client.post("/api/v1/regions/toy/weather/daily", json={"station_id": "159", "rows": _weather("2023-12-10", 21)}).json()
    assert real["n_total"] == 21 and any("SAMPLE_SYNTHETIC" in w and "교체했습니다" in w for w in real["warnings"]), "합성과 실측은 섞지 않는다"
    assert client.get("/api/v1/regions/toy/feeds").json()["weather"]["synthetic"] is False
    # 키가 없는 서버에서 auto 수집은 합성으로 떨어진다 — 실측 파일이 있으면 422 로 막는다
    refused = client.post("/api/v1/regions/toy/weather/collect", json={"station_id": "159", "start": "2023-12-01", "end": "2023-12-20", "async_run": False})
    assert refused.status_code == 422 and "실측 기상 파일" in refused.json()["detail"] and "source=sample" in refused.json()["detail"]
    assert client.get("/api/v1/regions/toy/weather").json()["n"] == 21
    # 합성으로 바꾸겠다고 명시하면 된다
    forced = client.post("/api/v1/regions/toy/weather/collect", json={"station_id": "159", "start": "2023-12-01", "end": "2023-12-05", "async_run": False, "source": "sample"})
    assert forced.status_code == 200 and forced.json()["n_rows"] == 5


# ── 댐 올리기 ─────────────────────────────────────────────────────────────────────


def test_dam_upload_merges_and_refuses_another_dam_code(tmp_path: Path) -> None:
    client = _screens_client(tmp_path)
    url = "/api/v1/regions/toy/dam/daily"
    rows = [{"date": f"2023-12-{d:02d}", "dam_level_m": 70.0 + d / 100, "inflow_cms": 12.0, "outflow_cms": 30.0, "other_cms": -0.4} for d in range(1, 11)]
    first = client.post(url, json={"dam_code": "3008110", "dam_name": "대청댐", "rows": rows})
    assert first.status_code == 200, first.text
    assert first.json() == {"region_id": "toy", "dam_code": "3008110", "dam_name": "대청댐", "n_rows": 10, "n_new": 10, "n_total": 10, "period": ["2023-12-01", "2023-12-10"]}
    more = client.post(url, json={"dam_code": "3008110", "rows": [{"date": "2023-12-10", "outflow_cms": 55.0}, {"date": "2023-12-11", "outflow_cms": 60.0}]}).json()
    assert more["n_new"] == 1 and more["n_total"] == 11 and more["dam_name"] == "대청댐"
    status = client.get("/api/v1/regions/toy/dam").json()
    assert status["available"] and status["dam_code"] == "3008110" and status["n"] == 11
    assert status["last_rows"][-2]["outflow_cms"] == 55.0 and status["last_rows"][0]["other_cms"] == -0.4  # 음수 유량(조정값)도 그대로 받는다
    assert client.post(url, json={"dam_code": "1012110", "rows": rows}).status_code == 422
    assert client.post(url, json={"dam_code": "12", "rows": rows}).status_code == 422
    assert client.post(url, json={"dam_code": "3008110", "rows": []}).status_code == 422
    assert client.post("/api/v1/regions/nope/dam/daily", json={"dam_code": "3008110", "rows": rows}).status_code == 404
    feed = client.get("/api/v1/regions/toy/feeds").json()["dam"]
    assert feed["available"] and feed["dam_code"] == "3008110" and feed["last_observed"] == "2023-12-11"


# ── 장면 전망 파일을 다시 만들지 판단 ─────────────────────────────────────────────


def _lf_doc(**entry) -> dict:
    inputs = {"data_end": "2024-12-31", "weather_last_observed": "2024-12-31", "model_stamp": "builtin:3:100:1", "datum_shifts": []}
    station = {"station_id": "A", "loc_id": "gupo", "status": "ok", "horizon": 30, "inputs": inputs, **entry}
    return {"generated_at": "2026-12-01T00:00:00+00:00", "writer": LEVEL_FORECAST_WRITER, "stations": [station], "n": 1, "n_ok": 1}


def test_refresh_reason_only_fires_when_the_file_would_change() -> None:
    links = {"A": "gupo"}
    base = {"data_end": "2024-12-31", "weather_last_observed": "2024-12-31", "model_stamp": "builtin:3:100:1", "datum_shifts": []}

    def reason(doc, image_date="2024-12-20", **now):
        return level_forecast_refresh_reason(doc, links=links, inputs_now={"A": {**base, **now}}, image_date=image_date)

    assert reason(None) == "missing"
    assert reason({**_lf_doc(), "writer": 1}) == "old_writer"
    assert reason({k: v for k, v in _lf_doc().items() if k != "generated_at"}) == "old_writer"
    assert level_forecast_refresh_reason(_lf_doc(), links={"A": "gupo", "B": "hopo"}, inputs_now={"A": base}, image_date="2024-12-20") == "links_changed"
    assert reason(_lf_doc()) is None
    assert reason(_lf_doc(), model_stamp="user:3:120:2") == "model_changed"
    assert reason(_lf_doc(), datum_shifts=[["2026-01-01T00:00", 10.41, True]]) == "datum_changed"
    # 자료가 늘었을 때 — 옛 자료 끝이 전망 창(촬영일 + 30일 + 여유 7일) 안이었던 장면만 달라진다
    assert reason(_lf_doc(), data_end="2026-12-03") == "new_observations"                      # 창 끝 2025-01-26 > 옛 자료 끝
    assert reason(_lf_doc(), image_date="2024-06-01", data_end="2026-12-03") is None            # 창 끝 2024-07-08 — 이미 다 관측됐다
    assert reason(_lf_doc(), image_date="2026-11-30", data_end="2026-12-03") == "new_observations"  # 촬영일이 자료 밖이던 장면
    assert reason(_lf_doc(), weather_last_observed="2026-12-02") == "new_weather"
    assert reason(_lf_doc(), image_date="2024-06-01", weather_last_observed="2026-12-02") is None
    # 실패했던 지점은 입력이 달라졌을 때만 다시 해 본다(같은 입력이면 같은 실패)
    failed = _lf_doc(status="failed", error="학습 산출물이 없습니다")
    assert reason(failed) is None and reason(failed, model_stamp="user:3:120:2") == "retry_failed"


# ── 장면 전망 파일 다시 만들기 ────────────────────────────────────────────────────


def _seed_scene(tmp_path: Path, scene_id: str, image_date: str, *, delivered: bool = True, status: str = "done") -> Path:
    folder = tmp_path / "scenes" / REGION_ID / scene_id
    folder.mkdir(parents=True)
    record = {
        "scene_id": scene_id, "region_id": REGION_ID, "sensor": "ICEYE", "sensor_key": "iceye", "sensor_type": "SAR",
        "image_date": image_date, "pipeline_id": "pl_20260101T000000Z_deadbeef", "status": status, "progress": 1.0,
        "steps": [{"key": k, "label": STEP_LABELS[k], "status": "done", "started_at": None, "finished_at": None, "elapsed_s": None, "detail": None} for k in STEP_ORDER],
        "outputs": {}, "warnings": [], "error": None, "created_at": "2026-01-01T00:00:00+00:00", "finished_at": "2026-01-01T00:01:00+00:00",
        "liaison": {}, "internal": {"folder": str(folder), "files": ["scene.json", "status.json"]},
    }
    (folder / "status.json").write_text(json.dumps(record), encoding="utf-8")
    if delivered:
        (folder / "scene.json").write_text(json.dumps({"scene_id": scene_id, "image_date": image_date}), encoding="utf-8")
    return folder


@pytest.fixture()
def scenes(tmp_path: Path):
    """납품이 끝난 장면 3개(파일 없음)와 납품 전 장면 1개 + 지점 A 의 학습 모델. 수위 자료 끝은 2023-12-30."""

    folders = {
        "old": _seed_scene(tmp_path, "20230601_ICEYE", "2023-06-01"),       # 전망 창이 자료 안에서 끝난다
        "edge": _seed_scene(tmp_path, "20231229_ICEYE", "2023-12-29"),      # 창이 자료 끝을 넘는다
        "beyond": _seed_scene(tmp_path, "20240105_ICEYE", "2024-01-05"),    # 촬영일이 자료 밖
        "undelivered": _seed_scene(tmp_path, "20230701_ICEYE", "2023-07-01", delivered=False, status="failed"),
    }
    client, _runner, _settings, _wbms = _app(tmp_path)
    trained = client.post(f"/api/v1/regions/{REGION_ID}/gauge/train", json={"stations": ["A"], "forecasters": ["mean_reversion", "ridge_ar"], "horizon_max": 3})
    assert trained.status_code == 200, trained.text
    client.folders, client.tmp = folders, tmp_path  # type: ignore[attr-defined]
    return client


def _refresh(client: TestClient, **body) -> dict:
    response = client.post("/api/v1/scenes/level-forecast/refresh", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _items(result: dict) -> dict[str, dict]:
    return {i["scene_id"]: i for i in result["items"]}


def test_refresh_creates_missing_files_then_leaves_fresh_ones_alone(scenes: TestClient) -> None:
    plan = _refresh(scenes, region_id=REGION_ID, dry_run=True)
    assert plan["dry_run"] is True and plan["n_scenes"] == 4 and plan["n_would_change"] == 3 and plan["n_skipped"] == 1 and plan["n_created"] == 0
    items = _items(plan)
    assert items["20230701_ICEYE"]["action"] == "skipped" and items["20230701_ICEYE"]["reason"] == "not_delivered"
    assert {items[s]["action"] for s in ("20230601_ICEYE", "20231229_ICEYE", "20240105_ICEYE")} == {"would_create"}
    assert items["20230601_ICEYE"]["reason"] == "missing" and "파일이 없음" in items["20230601_ICEYE"]["reason_ko"]
    assert not any((f / "level_forecast.json").exists() for f in scenes.folders.values()), "dry_run 은 쓰지 않는다"

    done = _refresh(scenes, region_id=REGION_ID)
    assert done["mode"] == "needed" and done["n_created"] == 3 and done["n_refreshed"] == 0 and done["n_failed"] == 0 and done["n_skipped"] == 1
    items = _items(done)
    assert items["20230601_ICEYE"]["as_of"] == ["2023-06-01"] and items["20230601_ICEYE"]["as_of_clamped"] is False
    assert items["20231229_ICEYE"]["n"] == 1 and items["20231229_ICEYE"]["n_ok"] == 1 and items["20231229_ICEYE"]["station_errors"] is None
    assert items["20240105_ICEYE"]["as_of"] == ["2023-12-30"] and items["20240105_ICEYE"]["as_of_clamped"] is True  # 자료 끝에서 출발
    doc = json.loads((scenes.folders["edge"] / "level_forecast.json").read_text(encoding="utf-8"))
    assert doc["schema"] == "watercast.level_forecast/1" and doc["writer"] == LEVEL_FORECAST_WRITER and doc["generated_at"]
    assert doc["as_of_requested"] == "2023-12-29" and "level-forecast/refresh" in doc["note_ko"]
    station = doc["stations"][0]
    assert station["station_id"] == "A" and station["loc_id"] == "gupo" and station["status"] == "ok" and len(station["steps"]) == 3
    assert station["inputs"]["data_end"] == "2023-12-30" and station["inputs"]["model_stamp"].startswith("user:") and station["inputs"]["datum_shifts"] == []
    assert [s["observed_m"] is not None for s in station["steps"]] == [True, False, False]  # 12-30 까지만 관측이 있다
    assert not (scenes.folders["undelivered"] / "level_forecast.json").exists()
    # 파일 목록에도 올라가 규약 파일 경로로 받을 수 있다
    assert scenes.get("/api/v1/scenes/20231229_ICEYE/files/level_forecast.json").json()["generated_at"] == doc["generated_at"]

    again = _refresh(scenes, region_id=REGION_ID)
    assert again["n_fresh"] == 3 and again["n_created"] == 0 and again["n_refreshed"] == 0
    assert json.loads((scenes.folders["edge"] / "level_forecast.json").read_text(encoding="utf-8"))["generated_at"] == doc["generated_at"]
    status = scenes.get(f"/api/v1/regions/{REGION_ID}/feeds").json()["scenes"]
    assert status == {"n": 4, "n_fresh": 3, "n_need_refresh": 0, "n_skipped": 1, "items": []}


def test_new_observations_move_the_origin_to_the_image_date(scenes: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _refresh(scenes, region_id=REGION_ID)
    before = json.loads((scenes.folders["old"] / "level_forecast.json").read_text(encoding="utf-8"))["generated_at"]
    rows = [{"date": (dt.date(2023, 12, 31) + dt.timedelta(days=i)).isoformat(), "water_level_m": 2.0 + 0.01 * i} for i in range(11)]  # ~ 2024-01-10
    assert scenes.post(f"/api/v1/regions/{REGION_ID}/gauge/A/series", json={"rows": rows, "replace": False, "station": {}}).status_code == 200

    monkeypatch.setattr(feeds_module, "_today_kst", lambda: dt.date(2024, 1, 11))
    status = scenes.get(f"/api/v1/regions/{REGION_ID}/feeds").json()
    assert status["scenes"]["n_need_refresh"] == 2 and status["scenes"]["n_fresh"] == 1 and status["ok"] is False
    assert {i["scene_id"]: i["reason"] for i in status["scenes"]["items"]} == {"20231229_ICEYE": "new_observations", "20240105_ICEYE": "new_observations"}
    assert any("level_forecast.json 2개" in p for p in status["problems_ko"]) and any("/scenes/level-forecast/refresh" in s for s in status["actions_ko"])

    done = _refresh(scenes, region_id=REGION_ID)
    assert done["n_refreshed"] == 2 and done["n_fresh"] == 1 and done["n_created"] == 0
    items = _items(done)
    assert items["20230601_ICEYE"]["action"] == "fresh", "전망 창이 이미 다 관측된 옛 장면은 다시 쓰지 않는다"
    assert items["20240105_ICEYE"]["as_of"] == ["2024-01-05"] and items["20240105_ICEYE"]["as_of_clamped"] is False
    assert items["20240105_ICEYE"]["generated_at_before"] and items["20240105_ICEYE"]["reason"] == "new_observations"
    edge = json.loads((scenes.folders["edge"] / "level_forecast.json").read_text(encoding="utf-8"))["stations"][0]
    assert edge["inputs"]["data_end"] == "2024-01-10" and [s["observed_m"] is not None for s in edge["steps"]] == [True, True, True]
    assert json.loads((scenes.folders["old"] / "level_forecast.json").read_text(encoding="utf-8"))["generated_at"] == before
    assert scenes.get(f"/api/v1/regions/{REGION_ID}/feeds").json()["scenes"]["n_need_refresh"] == 0


def test_refresh_modes_scene_filter_old_files_and_model_change(scenes: TestClient) -> None:
    _refresh(scenes, region_id=REGION_ID)
    # 이 기능 이전 규칙으로 쓴 파일(생성 시각·판 없음) → 다시 만든다
    (scenes.folders["old"] / "level_forecast.json").write_text(json.dumps({"schema": "watercast.level_forecast/1", "stations": [], "n": 0, "n_ok": 0}), encoding="utf-8")
    only = _refresh(scenes, scene_ids=["20230601_ICEYE", "없는장면"])
    assert only["n_scenes"] == 1 and only["n_refreshed"] == 1 and only["items"][0]["reason"] == "old_writer" and only["unknown_scene_ids"] == ["없는장면"]
    assert json.loads((scenes.folders["old"] / "level_forecast.json").read_text(encoding="utf-8"))["n_ok"] == 1
    # 학습 산출물이 바뀌면 전부 대상
    artifact = next((scenes.tmp / "user" / REGION_ID / "models" / "gauge").glob("A*.json"))
    stat = artifact.stat()
    os.utime(artifact, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    plan = _refresh(scenes, region_id=REGION_ID, dry_run=True)
    assert plan["n_would_change"] == 3 and {i["reason"] for i in plan["items"] if i["action"] == "would_refresh"} == {"model_changed"}
    assert _refresh(scenes, region_id=REGION_ID)["n_refreshed"] == 3
    # mode=all 은 달라질 것이 없어도 전부 다시 쓴다
    everything = _refresh(scenes, mode="all")
    assert everything["region_id"] is None and everything["n_refreshed"] == 3 and {i["reason"] for i in everything["items"] if i["action"] == "refreshed"} == {"forced"}
    # 돌고 있는 장면은 건드리지 않는다
    jobs = scenes.app.state.scene_pipeline
    with jobs._lock:
        jobs._records["20231229_ICEYE"]["status"] = "running"
    running = _items(_refresh(scenes, mode="all"))
    assert running["20231229_ICEYE"]["action"] == "skipped" and running["20231229_ICEYE"]["reason"] == "active"
    with jobs._lock:
        jobs._records["20231229_ICEYE"]["status"] = "done"
    assert scenes.post("/api/v1/scenes/level-forecast/refresh", json={"region_id": "nope"}).status_code == 404
    assert scenes.post("/api/v1/scenes/level-forecast/refresh", json={"mode": "sometimes"}).status_code == 422
    assert scenes.post("/api/v1/scenes/level-forecast/refresh").status_code == 200  # 본문 없이도 된다(모든 지역, needed)
