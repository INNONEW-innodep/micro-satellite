"""운영 전망의 조건 — 지점 별칭(위성 위치 id·관측소 코드), 기상 미갱신·모델 고장 때의 대체, 자료 신선도·기준 표기."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app

from .test_gauge import PLUGIN_SPECS, SPLIT, TOY_LOCATION

STATION = "가나교"
N_DAYS = 365 * 6  # 2018-01-01 ~ 2023-12-30


def _rain_driven(seed: int = 3) -> tuple[list[dict], list[dict]]:
    """비가 온 다음 날 수위가 오르는 합성 지점 — 기상을 쓰는 모델(ridge_arx)이 검증에서 확실히 이긴다."""

    rng = np.random.default_rng(seed)
    dates = np.datetime64("2018-01-01", "D") + np.arange(N_DAYS).astype("timedelta64[D]")
    rain = np.where(rng.random(N_DAYS) < 0.3, rng.gamma(0.6, 25.0, N_DAYS), 0.0)
    level = np.empty(N_DAYS)
    level[0] = 2.0
    for t in range(N_DAYS - 1):
        level[t + 1] = 2.0 + 0.8 * (level[t] - 2.0) + 0.12 * np.log1p(rain[t]) + rng.normal(0, 0.005)
    series = [{"date": str(d), "water_level_m": round(float(v), 4)} for d, v in zip(dates, level)]
    weather = [{"date": str(d), "precipitation_mm": round(float(r), 1), "avg_temperature_c": 12.0} for d, r in zip(dates, rain)]
    return series, weather


def _write_weather(root: Path, weather: list[dict], until: str) -> None:
    rows = [r for r in weather if r["date"] <= until]
    doc = {"schema": "watercast.weather.daily/1", "provider": "KMA_ASOS", "station_id": "159", "station_name": "부산", "rows": rows}
    for base in (root / "builtin", root / "user"):
        folder = base / "toy" / "weather"
        if base.name == "user" and not (base / "toy").is_dir():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "asos_daily.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")


@pytest.fixture()
def ops(tmp_path: Path):
    series, weather = _rain_driven()
    region = tmp_path / "builtin" / "toy"
    (region / "gauge").mkdir(parents=True)
    (region / "region.json").write_text(json.dumps({
        "schema": "watercast.region/1", "id": "toy", "name": "장난감 지역",
        "satellite": {"available": False, "locations": {"gana": TOY_LOCATION}},
        "gauge": {"available": True, "series_file": "gauge/series.json", "satellite_location_links": {STATION: "gana"}},
        "weather": {"daily_file": "weather/asos_daily.json", "provider": "KMA_ASOS", "station_id": "159", "station_name": "부산"},
        "forecast": {"artifacts_dir": "models/gauge", "horizons_report": [1, 3], "horizon_max": 3, "split": SPLIT},
    }, ensure_ascii=False), encoding="utf-8")
    (region / "gauge" / "series.json").write_text(json.dumps({
        "schema": "watercast.gauge.series/1", "unit": "m",
        "stations": [
            {"id": STATION, "name": "가나 수위표", "source": "WAMIS", "source_code": "1234567"},
            {"id": "다라교", "name": "다라교", "source": "WAMIS", "source_code": "7654321"},
        ],
        "series": {STATION: series, "다라교": series[:800]},
    }, ensure_ascii=False), encoding="utf-8")
    _write_weather(tmp_path, weather, "2023-12-30")
    settings = Settings(result_dir=tmp_path / "results", regions_dir=tmp_path / "builtin", regions_user_dir=tmp_path / "user",
                        gauge_forecaster_plugins=PLUGIN_SPECS)
    client = TestClient(create_app(settings))
    trained = client.post("/api/v1/regions/toy/gauge/train",
                          json={"stations": [STATION], "forecasters": ["ridge_arx", "mean_reversion", "ridge_ar"], "horizon_max": 3})
    assert trained.status_code == 200, trained.text
    client.tmp, client.weather = tmp_path, weather  # type: ignore[attr-defined]
    return client


def _forecast(client: TestClient, as_of: str, station: str = STATION, **params) -> dict:
    response = client.get(f"/api/v1/regions/toy/gauge/{station}/forecast", params={"as_of": as_of, "horizon": 3, **params})
    assert response.status_code == 200, response.text
    return response.json()


# --- 지점 별칭 ---------------------------------------------------------------------------


def test_station_can_be_called_by_location_id_source_code_or_name(ops: TestClient) -> None:
    base = _forecast(ops, "2023-11-30")
    assert base["station_alias"] is None and base["station"]["id"] == STATION
    for key in ("gana", "GANA", "1234567", "가나 수위표"):
        payload = _forecast(ops, "2023-11-30", station=key)
        assert payload["station"]["id"] == STATION and payload["station_alias"] == {"requested": key, "resolved": STATION}
        assert [s["forecast_m"] for s in payload["steps"]] == [s["forecast_m"] for s in base["steps"]]
    assert ops.get("/api/v1/regions/toy/gauge/gana/series").json()["station_alias"] == {"requested": "gana", "resolved": STATION}
    assert ops.get("/api/v1/regions/toy/gauge/gana/model").status_code == 200
    assert ops.get("/api/v1/regions/toy/gauge/1234567/backtest", params={"horizon": 1}).status_code == 200
    assert ops.get("/api/v1/regions/toy/gauge/gana/forecast/compare", params={"as_of": "2023-11-30", "horizon": 3}).status_code == 200


def test_unknown_station_404_lists_the_names_that_work(ops: TestClient) -> None:
    for path in ("forecast", "series"):
        response = ops.get(f"/api/v1/regions/toy/gauge/없는지점/{path}")
        assert response.status_code == 404
        detail = json.dumps(response.json(), ensure_ascii=False)
        assert "가나교(=gana)" in detail and "다라교" in detail and "위성 위치 id" in detail


def test_upload_by_alias_appends_to_the_station_instead_of_creating_one(ops: TestClient) -> None:
    rows = [{"date": "2023-12-31", "water_level_m": 2.11}, {"date": "2024-01-01", "water_level_m": 2.12}]
    for key in ("gana", "1234567"):
        response = ops.post(f"/api/v1/regions/toy/gauge/{key}/series", json={"rows": rows, "replace": False, "station": {}})
        assert response.status_code == 200, response.text
    stations = {s["id"]: s for s in ops.get("/api/v1/regions/toy/gauge/stations").json()}
    assert set(stations) == {STATION, "다라교"} and stations[STATION]["period"][1] == "2024-01-01"
    # 어느 이름에도 맞지 않는 id 는 예전처럼 새 지점이 된다
    created = ops.post("/api/v1/regions/toy/gauge/새지점/series", json={"rows": rows, "replace": False, "station": {}})
    assert created.status_code == 200 and "새지점" in {s["id"] for s in ops.get("/api/v1/regions/toy/gauge/stations").json()}


# --- 기상 미갱신 → 기상을 쓰지 않는 검증 차순위 모델 ---------------------------------------------


def test_fresh_weather_uses_the_validation_selected_model(ops: TestClient) -> None:
    payload = _forecast(ops, "2023-11-30")
    assert payload["in_sample"] is False
    assert payload["steps"][0]["forecaster_id"] == payload["steps"][0]["selected_forecaster_id"] == "ridge_arx"
    assert all(s["fallback_reason"] is None for s in payload["steps"])
    assert payload["fallback"] == {"applied": False, "n_steps": 0, "reasons": [], "by_horizon": {}, "note_ko": None}
    feed = payload["weather_feed"]
    assert feed["available"] and feed["last_observed"] == "2023-12-30" and feed["stale"] is False and feed["fallback_applied"] is False
    assert "ridge_arx" in feed["used_by_selected_models"] and feed["stale_after_days"] == 3


def test_stale_weather_falls_back_to_best_validated_model_without_weather(ops: TestClient) -> None:
    fresh = _forecast(ops, "2023-11-30")
    model = ops.get(f"/api/v1/regions/toy/gauge/{STATION}/model").json()
    _write_weather(ops.tmp, ops.weather, "2023-06-30")
    payload = _forecast(ops, "2023-11-30")
    feed = payload["weather_feed"]
    assert feed["last_observed"] == "2023-06-30" and feed["lag_days"] == 153 and feed["stale"] is True and feed["fallback_applied"] is True
    assert "기상을 쓰지 않는" in feed["note_ko"]
    swapped = [s for s in payload["steps"] if s["selected_forecaster_id"] == "ridge_arx"]
    assert swapped and swapped[0]["horizon"] == 1
    for step in swapped:
        assert step["fallback_reason"] == "weather_stale" and step["forecaster_id"] in {"mean_reversion", "ridge_ar"}
        assert step["forecast_m"] is not None and step["q05_m"] < step["forecast_m"] < step["q95_m"]
        # 대체 모델은 검증 성적(persistence 대비 MSE 비율) 순 — 시험 구간 값은 순서에 쓰이지 않는다
        families = model["horizons"][str(step["horizon"])]["families"]
        plain = {fid: fam["val"]["ratio_vs_persistence_mean"] for fid, fam in families.items() if fid in {"mean_reversion", "ridge_ar"}}
        assert step["forecaster_id"] == min(plain, key=plain.get)
    fb = payload["fallback"]
    assert fb["applied"] and fb["reasons"] == ["weather_stale"] and fb["n_steps"] == len(swapped)
    assert fb["by_horizon"]["1"]["selected"] == "ridge_arx" and fb["by_horizon"]["1"]["used"] == swapped[0]["forecaster_id"]
    assert swapped[0]["forecast_m"] != fresh["steps"][0]["forecast_m"]
    # 밴드 폭은 대체 모델의 검증 RMSE 비율만큼 넓어진다(기상을 쓰는 모델보다 오차가 큰 모델로 갔으므로)
    assert swapped[0]["sigma_m"] > fresh["steps"][0]["sigma_m"]
    # 기상을 다시 채우면 원래 모델로 돌아간다
    _write_weather(ops.tmp, ops.weather, "2023-12-30")
    assert _forecast(ops, "2023-11-30")["steps"][0]["forecaster_id"] == "ridge_arx"


def test_weather_stale_threshold_comes_from_env_and_in_sample_origins_are_left_alone(ops: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_weather(ops.tmp, ops.weather, "2021-01-31")
    inside = _forecast(ops, "2021-06-01")  # 검증 구간 안의 출발일: 재현용이므로 예전 그대로 계산
    assert inside["in_sample"] is True and inside["weather_feed"]["stale"] is True
    assert inside["steps"][0]["forecaster_id"] == "ridge_arx" and inside["fallback"]["applied"] is False
    outside = _forecast(ops, "2023-11-30")
    assert outside["steps"][0]["fallback_reason"] == "weather_stale"
    monkeypatch.setenv("GAUGE_WEATHER_STALE_DAYS", "100000")
    relaxed = _forecast(ops, "2023-11-30")
    assert relaxed["weather_feed"]["stale"] is False and relaxed["steps"][0]["forecaster_id"] == "ridge_arx"
    monkeypatch.setenv("GAUGE_WEATHER_STALE_DAYS", "숫자아님")
    assert _forecast(ops, "2023-11-30")["weather_feed"]["stale_after_days"] == 3


def test_forced_forecaster_is_never_swapped(ops: TestClient) -> None:
    _write_weather(ops.tmp, ops.weather, "2023-06-30")
    forced = _forecast(ops, "2023-11-30", forecaster="ridge_arx")
    assert all(s["forecaster_id"] == "ridge_arx" and s["fallback_reason"] is None for s in forced["steps"])
    assert forced["fallback"]["applied"] is False


# --- 고른 모델이 값을 못 낼 때 ---------------------------------------------------------------


def test_model_that_returns_nan_or_raises_is_replaced_by_the_next_validated_one(ops: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    arx = ops.app.state.gauge_forecasters.get("ridge_arx")
    monkeypatch.setattr(type(arx), "predict", lambda self, series, origins, h, params: np.full(len(origins), np.nan))
    payload = _forecast(ops, "2023-11-30")
    step = payload["steps"][0]
    assert step["selected_forecaster_id"] == "ridge_arx" and step["forecaster_id"] != "ridge_arx"
    assert step["fallback_reason"] == "non_finite" and step["forecast_m"] is not None
    assert payload["fallback"]["reasons"] == ["non_finite"] and "값을 내지 못해" in payload["fallback"]["note_ko"]

    def boom(self, series, origins, h, params):
        raise ValueError("입력 열이 없습니다")

    monkeypatch.setattr(type(arx), "predict", boom)
    payload = _forecast(ops, "2023-11-30")
    step = payload["steps"][0]
    assert step["fallback_reason"] == "error" and "입력 열이 없습니다" in step["fallback_detail_ko"] and step["forecast_m"] is not None


def test_when_every_family_fails_the_old_behaviour_is_kept(ops: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    registry = ops.app.state.gauge_forecasters
    for fid in ("ridge_arx", "mean_reversion", "ridge_ar"):
        monkeypatch.setattr(type(registry.get(fid)), "predict", lambda self, series, origins, h, params: np.full(len(origins), np.nan))
    payload = _forecast(ops, "2023-11-30")
    assert all(s["forecast_m"] is None and s["fallback_reason"] is None for s in payload["steps"])
    assert payload["fallback"]["applied"] is False


# --- 자료 신선도 · 기준 ----------------------------------------------------------------------


def test_response_says_how_old_the_data_is_and_how_far_the_request_was_clamped(ops: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import datetime as dt

    from backend.app.gauge import service

    monkeypatch.setattr(service, "_today_kst", lambda: dt.date(2024, 1, 1))
    recent = _forecast(ops, "2023-12-30")
    fresh = recent["data_freshness"]
    assert fresh["last_observed"] == "2023-12-30" and fresh["today_kst"] == "2024-01-01" and fresh["age_days"] == 2
    assert fresh["stale"] is False and fresh["lag_to_requested_days"] == 0 and recent["as_of_clamped"] is False

    monkeypatch.setattr(service, "_today_kst", lambda: dt.date(2024, 3, 2))
    late = _forecast(ops, "2024-03-01")
    fresh = late["data_freshness"]
    assert late["as_of"] == "2023-12-30" and late["as_of_clamped"] is True and late["requested_as_of"] == "2024-03-01"
    assert fresh["age_days"] == 63 and fresh["stale"] is True and fresh["lag_to_requested_days"] == 62
    assert "refresh_feeds.py" in fresh["note_ko"]
    monkeypatch.setenv("GAUGE_DATA_STALE_DAYS", "90")
    assert _forecast(ops, "2024-03-01")["data_freshness"]["stale"] is False


def test_forecast_and_series_carry_level_reference_even_without_datum_config(ops: TestClient) -> None:
    ref = _forecast(ops, "2023-11-30")["level_reference"]
    assert ref["kind"] == "unknown" and ref["to_el_offset_m"] is None and ref["published_offset_m"] == 0.0 and ref["unit"] == "m"
    assert ops.get(f"/api/v1/regions/toy/gauge/{STATION}/series").json()["level_reference"]["kind"] == "unknown"


def test_forecasters_listing_flags_models_that_read_weather(ops: TestClient) -> None:
    listed = {f["id"]: f for f in ops.get("/api/v1/gauge/forecasters").json()}
    assert listed["ridge_arx"]["uses_weather"] is True and listed["ensemble_mean"]["uses_weather"] is True
    assert listed["neural_tcn"]["uses_weather"] is True
    for fid in ("mean_reversion", "ridge_ar", "analog_knn", "climatology", "seasonal_anomaly_ar", "persistence"):
        assert listed[fid]["uses_weather"] is False
